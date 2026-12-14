use anyhow::{anyhow, Result};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};
use wgpu::util::DeviceExt;
use wgpu::*;

/// Polaris (GCN 4.0 / Ellesmere) Hardware Specifications
pub const POLARIS_WAVEFRONT_SIZE: u32 = 64;
pub const POLARIS_COMPUTE_UNITS: u32 = 36;
pub const POLARIS_STREAM_PROCESSORS: u32 = 2304;
pub const POLARIS_LDS_BYTES_PER_CU: u32 = 65536; // 64 KB Local Data Share
pub const POLARIS_VRAM_BUS_WIDTH_BITS: u32 = 256;
pub const POLARIS_PEAK_FP32_TFLOPS: f32 = 6.17; // Peak FP32 for RX 580 @ 1340 MHz

#[derive(Debug, Clone)]
pub struct PolarisDeviceInfo {
    pub name: String,
    pub vendor_id: u32,
    pub device_id: u32,
    pub device_type: DeviceType,
    pub backend: Backend,
    pub driver_info: String,
    pub is_polaris: bool,
    pub compute_units: u32,
    pub wavefront_size: u32,
    pub lds_per_cu_bytes: u32,
    pub peak_fp32_tflops: f32,
}

pub struct VulkanEngine {
    pub instance: Instance,
    pub adapter: Adapter,
    pub device: Arc<Device>,
    pub queue: Arc<Queue>,
    pub info: PolarisDeviceInfo,
    pub total_vram_allocated: Arc<AtomicU64>,
    /// Free list of host-visible staging buffers for `read_buffer`, keyed by capacity, so the
    /// per-log, per-eval-batch and per-parameter checkpoint readbacks reuse one allocation
    /// instead of handing the Vulkan allocator thousands of large alloc/free pairs per run.
    readback_pool: std::sync::Mutex<Vec<(u64, Buffer)>>,
}

/// Readbacks are strictly sequential (one map at a time), so a handful of spare buffers covers
/// every request shape in a run; more than this only pins host memory.
const READBACK_POOL_MAX: usize = 4;

/// Sleep between two `Maintain::Poll` ticks in [`VulkanEngine::wait_with_timeout`]. One millisecond
/// is short enough that a submission which really finished is noticed on the next tick, and long
/// enough that a stalled device does not keep a whole core spinning for the length of the timeout.
const WAIT_POLL_INTERVAL: Duration = Duration::from_millis(1);

#[derive(Clone)]
pub struct GpuBuffer {
    pub buffer: Arc<Buffer>,
    pub size_bytes: u64,
    pub elements: usize,
    pub label: String,
    tracker: Arc<AtomicU64>,
}

impl Drop for GpuBuffer {
    fn drop(&mut self) {
        // If this is the last reference to buffer
        if Arc::strong_count(&self.buffer) == 1 {
            self.tracker.fetch_sub(self.size_bytes, Ordering::Relaxed);
        }
    }
}

impl VulkanEngine {
    pub async fn new() -> Result<Self> {
        let instance = Instance::new(InstanceDescriptor {
            backends: Backends::VULKAN,
            flags: InstanceFlags::empty(),
            ..Default::default()
        });

        let adapters = instance.enumerate_adapters(Backends::VULKAN);
        if adapters.is_empty() {
            return Err(anyhow!("No Vulkan-capable adapters found on system."));
        }

        // Prioritize AMD Radeon RX 580 / Polaris / Ellesmere (Vendor: 0x1002, Device: 0x67df)
        let mut selected_adapter = None;
        let mut fallback_discrete = None;
        let mut fallback_any = None;

        for adapter in adapters {
            let info = adapter.get_info();
            let is_rx580 = info.vendor == 0x1002 && (info.device == 0x67df || info.name.to_lowercase().contains("rx 580") || info.name.to_lowercase().contains("polaris"));
            
            if is_rx580 {
                selected_adapter = Some(adapter);
                break;
            }
            if info.device_type == DeviceType::DiscreteGpu && fallback_discrete.is_none() {
                fallback_discrete = Some(adapter);
            } else if fallback_any.is_none() {
                fallback_any = Some(adapter);
            }
        }

        let adapter = selected_adapter
            .or(fallback_discrete)
            .or(fallback_any)
            .ok_or_else(|| anyhow!("Failed to select Vulkan adapter"))?;

        let adapter_info = adapter.get_info();
        let is_polaris = adapter_info.vendor == 0x1002 && (adapter_info.device == 0x67df || adapter_info.name.to_lowercase().contains("rx 580") || adapter_info.name.to_lowercase().contains("polaris"));

        let device_info = PolarisDeviceInfo {
            name: adapter_info.name.clone(),
            vendor_id: adapter_info.vendor,
            device_id: adapter_info.device,
            device_type: adapter_info.device_type,
            backend: adapter_info.backend,
            driver_info: adapter_info.driver_info.clone(),
            is_polaris,
            compute_units: if is_polaris { POLARIS_COMPUTE_UNITS } else { 36 },
            wavefront_size: POLARIS_WAVEFRONT_SIZE,
            lds_per_cu_bytes: POLARIS_LDS_BYTES_PER_CU,
            peak_fp32_tflops: if is_polaris { POLARIS_PEAK_FP32_TFLOPS } else { 5.0 },
        };

        let mut required_limits = Limits::default();
        // Configure generous limits for large language model matrix allocations
        let adapter_limits = adapter.limits();
        required_limits.max_storage_buffer_binding_size = adapter_limits.max_storage_buffer_binding_size.min(1024 * 1024 * 1024); // 1GB max per buffer
        required_limits.max_buffer_size = adapter_limits.max_buffer_size;
        required_limits.max_compute_workgroup_size_x = 1024;
        required_limits.max_compute_workgroup_size_y = 1024;
        required_limits.max_compute_workgroup_size_z = 64;
        required_limits.max_compute_invocations_per_workgroup = 1024;
        // Flash-attention backward tiles need a bit more than the 16 KB WebGPU default
        required_limits.max_compute_workgroup_storage_size = adapter_limits.max_compute_workgroup_storage_size;
        // The fused depth-mix kernel binds one storage buffer per mixed source on top of its
        // five fixed ones, so the WebGPU default of 8 per stage caps it at three sources; the
        // adapter's own limit is what the kernels are written against.
        required_limits.max_storage_buffers_per_shader_stage = adapter_limits.max_storage_buffers_per_shader_stage;

        let (device, queue) = adapter
            .request_device(
                &DeviceDescriptor {
                    label: Some("PolarisThink Compute Device"),
                    // Timestamp queries power the per-kernel GPU profiler (--profile-step)
                    required_features: adapter.features() & Features::TIMESTAMP_QUERY,
                    required_limits,
                    memory_hints: MemoryHints::Performance,
                },
                None,
            )
            .await?;

        Ok(Self {
            instance,
            adapter,
            device: Arc::new(device),
            queue: Arc::new(queue),
            info: device_info,
            total_vram_allocated: Arc::new(AtomicU64::new(0)),
            readback_pool: std::sync::Mutex::new(Vec::new()),
        })
    }

    pub fn allocated_vram_bytes(&self) -> u64 {
        self.total_vram_allocated.load(Ordering::Relaxed)
    }

    pub fn allocated_vram_mb(&self) -> f64 {
        self.allocated_vram_bytes() as f64 / (1024.0 * 1024.0)
    }

    /// Allocate uninitialized GPU storage buffer
    pub fn create_buffer(&self, label: &str, elements: usize) -> GpuBuffer {
        let size_bytes = (elements * std::mem::size_of::<f32>()) as u64;
        let buffer = self.device.create_buffer(&BufferDescriptor {
            label: Some(label),
            size: size_bytes.max(64), // Ensure non-zero size
            usage: BufferUsages::STORAGE | BufferUsages::COPY_SRC | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });

        self.total_vram_allocated.fetch_add(size_bytes, Ordering::Relaxed);

        GpuBuffer {
            buffer: Arc::new(buffer),
            size_bytes,
            elements,
            label: label.to_string(),
            tracker: self.total_vram_allocated.clone(),
        }
    }

    /// Allocate and initialize GPU storage buffer with float data
    pub fn create_buffer_init(&self, label: &str, data: &[f32]) -> GpuBuffer {
        let size_bytes = std::mem::size_of_val(data) as u64;
        let buffer = self.device.create_buffer_init(&util::BufferInitDescriptor {
            label: Some(label),
            contents: bytemuck::cast_slice(data),
            usage: BufferUsages::STORAGE | BufferUsages::COPY_SRC | BufferUsages::COPY_DST,
        });

        self.total_vram_allocated.fetch_add(size_bytes, Ordering::Relaxed);

        GpuBuffer {
            buffer: Arc::new(buffer),
            size_bytes,
            elements: data.len(),
            label: label.to_string(),
            tracker: self.total_vram_allocated.clone(),
        }
    }

    /// Allocate and initialize GPU storage buffer with integer/token data
    pub fn create_u32_buffer_init(&self, label: &str, data: &[u32]) -> GpuBuffer {
        let size_bytes = std::mem::size_of_val(data) as u64;
        let buffer = self.device.create_buffer_init(&util::BufferInitDescriptor {
            label: Some(label),
            contents: bytemuck::cast_slice(data),
            usage: BufferUsages::STORAGE | BufferUsages::COPY_SRC | BufferUsages::COPY_DST,
        });

        self.total_vram_allocated.fetch_add(size_bytes, Ordering::Relaxed);

        GpuBuffer {
            buffer: Arc::new(buffer),
            size_bytes,
            elements: data.len(),
            label: label.to_string(),
            tracker: self.total_vram_allocated.clone(),
        }
    }

    /// Takes the smallest pooled staging buffer that still covers `size`, or allocates one.
    /// Best fit rather than first fit: a checkpoint reads back every parameter, and reusing the
    /// big buffer left over from `lm_head` for a norm gain would make itself permanent.
    fn take_staging(&self, size: u64) -> Buffer {
        let mut pool = self
            .readback_pool
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());

        let mut best: Option<usize> = None;
        for (i, (capacity, _)) in pool.iter().enumerate() {
            if *capacity >= size && best.map_or(true, |b| *capacity < pool[b].0) {
                best = Some(i);
            }
        }

        if let Some(i) = best {
            return pool.swap_remove(i).1;
        }
        drop(pool);

        self.device.create_buffer(&BufferDescriptor {
            label: Some("Staging Readback Buffer"),
            size,
            usage: BufferUsages::MAP_READ | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        })
    }

    /// Returns an unmapped staging buffer to the free list, or drops it when the pool is full.
    fn recycle_staging(&self, capacity: u64, buffer: Buffer) {
        let mut pool = self
            .readback_pool
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if pool.len() < READBACK_POOL_MAX {
            pool.push((capacity, buffer));
        }
    }

    /// Asynchronously read back float data from GPU buffer to host CPU memory
    pub async fn read_buffer(&self, src: &GpuBuffer) -> Result<Vec<f32>> {
        let readback_size = src.size_bytes.max(64);
        let staging_buffer = self.take_staging(readback_size);
        let capacity = staging_buffer.size();

        let mut encoder = self.device.create_command_encoder(&CommandEncoderDescriptor {
            label: Some("Readback Encoder"),
        });

        encoder.copy_buffer_to_buffer(&src.buffer, 0, &staging_buffer, 0, src.size_bytes);
        self.queue.submit(std::iter::once(encoder.finish()));

        let slice = staging_buffer.slice(0..src.size_bytes);
        let (sender, receiver) = std::sync::mpsc::channel();
        slice.map_async(MapMode::Read, move |res| {
            let _ = sender.send(res);
        });

        self.device.poll(Maintain::Wait);
        receiver.recv()??;

        let mapped_range = slice.get_mapped_range();
        let float_slice: &[f32] = bytemuck::cast_slice(&mapped_range);
        let result = float_slice.to_vec();
        drop(mapped_range);
        staging_buffer.unmap();
        self.recycle_staging(capacity, staging_buffer);

        Ok(result)
    }

    /// Wait for everything submitted so far to finish, but never longer than `timeout`.
    ///
    /// `true` means the queue was empty before the deadline, `false` means it was not. This is the
    /// only place in the crate that polls in a loop, and the reason is the wait everywhere else:
    /// `Maintain::Wait` blocks the thread until the driver interrupts it, and a shader that hangs
    /// on the RX 580 never interrupts it — that wait ends when Windows resets the driver instead
    /// (event 4101, and the desktop goes with it).
    ///
    /// `Maintain::Poll` is non-blocking by definition: it asks the driver what has finished,
    /// reaps those submissions and answers [`MaintainResult::SubmissionQueueEmpty`] exactly when
    /// nothing is still in flight. So one tick costs one driver query, and a caller that gets
    /// `false` still has a live process to report with and exit from.
    ///
    /// A hung submission is *not* cancelled here and cannot be: wgpu 22 has no per-submission
    /// cancel. The queue stays wedged, the device stays unusable, and the caller's reaction is to
    /// stop submitting, say what it knows and exit non-zero. A `timeout` of zero is a single
    /// non-blocking check.
    pub fn wait_with_timeout(&self, timeout: Duration) -> bool {
        let start = Instant::now();
        loop {
            if self.device.poll(Maintain::Poll).is_queue_empty() {
                return true;
            }
            let elapsed = start.elapsed();
            if elapsed >= timeout {
                return false;
            }
            // Never sleep past the deadline: with a 0.5 ms timeout the tick is 0.5 ms, not 1 ms.
            std::thread::sleep(WAIT_POLL_INTERVAL.min(timeout - elapsed));
        }
    }

    /// Fast copy data from host slice to existing GPU buffer
    pub fn write_buffer(&self, dst: &GpuBuffer, data: &[f32]) {
        self.queue.write_buffer(&dst.buffer, 0, bytemuck::cast_slice(data));
    }

    /// Fast copy data from host u32 slice to existing GPU buffer
    pub fn write_u32_buffer(&self, dst: &GpuBuffer, data: &[u32]) {
        self.queue.write_buffer(&dst.buffer, 0, bytemuck::cast_slice(data));
    }

    /// Compile a compute pipeline with Polaris-tailored shader code
    pub fn create_compute_pipeline(&self, label: &str, shader_source: &str, entry_point: &str) -> Result<ComputePipeline> {
        let shader = self.device.create_shader_module(ShaderModuleDescriptor {
            label: Some(label),
            source: ShaderSource::Wgsl(shader_source.into()),
        });

        let pipeline = self.device.create_compute_pipeline(&ComputePipelineDescriptor {
            label: Some(label),
            layout: None, // Auto-generate bind group layout from shader reflection
            module: &shader,
            entry_point,
            compilation_options: PipelineCompilationOptions::default(),
            cache: None,
        });

        Ok(pipeline)
    }
}
