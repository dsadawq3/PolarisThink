//! Pipeline registry: compiles every shader once, keeps the optional GPU profiler and
//! exposes the pre-baked dispatch helpers the model graph calls.

use super::attention::{
    CAUSAL_ATTN_BACKWARD_DK_WGSL, CAUSAL_ATTN_BACKWARD_DQ_WGSL, CAUSAL_ATTN_BACKWARD_DV_WGSL,
    CAUSAL_ATTN_FORWARD_WGSL,
};
use super::common::dispatch_1d_safe;
use super::embed::{EMBEDDING_BACKWARD_WGSL, EMBEDDING_FORWARD_WGSL};
use super::gemm::*;
use super::loss::{CROSS_ENTROPY_WGSL, GRAD_SQNORM_WGSL};
use super::mix::{ADD_TENSORS_WGSL, MIX_AXPBY_WGSL, MIX_DOT_WGSL};
use super::norm::{
    COLUMN_SUM_WGSL, QK_NORM_BACKWARD_WGSL, QK_NORM_FORWARD_WGSL, RMSNORM_BACKWARD_WGSL,
    RMSNORM_FORWARD_WGSL,
};
use super::optim::{
    ADAMW_WGSL, AXPBY_WGSL, MUON_MOMENTUM_WGSL, MUON_UPDATE_WGSL, SCALE_BY_INV_NORM_WGSL,
};
use super::rope::ROPE_WGSL;
use super::swiglu::{SWIGLU_BACKWARD_WGSL, SWIGLU_FORWARD_WGSL};
use crate::vulkan::VulkanEngine;
use anyhow::Result;
use std::cell::RefCell;
use wgpu::*;

pub struct KernelRegistry {
    pub gemm_forward_pipeline: ComputePipeline,
    pub gemm_forward_v3_pipeline: ComputePipeline,
    pub gemm_backward_a_pipeline: ComputePipeline,
    pub gemm_backward_b_pipeline: ComputePipeline,
    pub gemm_backward_a_v3_pipeline: ComputePipeline,
    pub gemm_backward_b_v3_pipeline: ComputePipeline,
    pub embedding_forward_pipeline: ComputePipeline,
    pub embedding_backward_pipeline: ComputePipeline,
    pub rmsnorm_forward_pipeline: ComputePipeline,
    pub rmsnorm_backward_pipeline: ComputePipeline,
    pub rope_pipeline: ComputePipeline,
    pub swiglu_forward_pipeline: ComputePipeline,
    pub swiglu_backward_pipeline: ComputePipeline,
    pub cross_entropy_forward_backward_pipeline: ComputePipeline,
    pub adamw_pipeline: ComputePipeline,
    pub add_tensors_pipeline: ComputePipeline,
    pub attn_forward_pipeline: ComputePipeline,
    pub attn_backward_dq_pipeline: ComputePipeline,
    pub attn_backward_dk_pipeline: ComputePipeline,
    pub attn_backward_dv_pipeline: ComputePipeline,
    pub qk_norm_forward_pipeline: ComputePipeline,
    pub qk_norm_backward_pipeline: ComputePipeline,
    pub grad_sqnorm_pipeline: ComputePipeline,
    pub column_sum_pipeline: ComputePipeline,
    pub muon_momentum_pipeline: ComputePipeline,
    pub scale_by_inv_norm_pipeline: ComputePipeline,
    pub axpby_pipeline: ComputePipeline,
    pub mix_axpby_pipeline: ComputePipeline,
    pub mix_dot_pipeline: ComputePipeline,
    pub muon_update_pipeline: ComputePipeline,
    profiler: RefCell<Option<GpuProfiler>>,
}

/// Per-pass GPU timing with timestamp queries. While enabled, every pass begun through
/// `KernelRegistry::begin_pass` records its start and end time under its label.
struct GpuProfiler {
    query_set: QuerySet,
    resolve: Buffer,
    readback: Buffer,
    labels: Vec<String>,
    capacity: u32,
}

const PROFILER_MAX_PASSES: u32 = 2048;
impl KernelRegistry {
    pub fn gemm_forward_pipeline_for(&self, variant: GemmVariant) -> &ComputePipeline {
        match variant {
            GemmVariant::V1 => &self.gemm_forward_pipeline,
            GemmVariant::V3 => &self.gemm_forward_v3_pipeline,
        }
    }

    /// Dispatch grid for `C[m x n] = A[m x k] * B[k x n]`.
    pub fn gemm_forward_grid(variant: GemmVariant, m: usize, n: usize) -> (u32, u32, u32) {
        (
            n.div_ceil(variant.block_cols()) as u32,
            m.div_ceil(variant.block_rows()) as u32,
            1,
        )
    }

    /// Executes `C[m x n] = A[m x k] * B[k x n]` with the fastest kernel that handles the shape.
    pub fn dispatch_gemm_forward(
        &self,
        encoder: &mut CommandEncoder,
        label: &str,
        bind_group: &BindGroup,
        m: u32,
        k: u32,
        n: u32,
    ) {
        let variant = GemmVariant::select(k as usize, n as usize);
        self.dispatch_prebaked(
            encoder,
            label,
            self.gemm_forward_pipeline_for(variant),
            bind_group,
            Self::gemm_forward_grid(variant, m as usize, n as usize),
        );
    }

    /// Bind group layout of the forward GEMM kernel that `dispatch_gemm_forward` will pick.
    pub fn gemm_forward_layout(&self, k: usize, n: usize) -> BindGroupLayout {
        self.gemm_forward_pipeline_for(GemmVariant::select(k, n)).get_bind_group_layout(0)
    }

    pub fn gemm_backward_a_pipeline_for(&self, variant: GemmVariant) -> &ComputePipeline {
        match variant {
            GemmVariant::V3 => &self.gemm_backward_a_v3_pipeline,
            GemmVariant::V1 => &self.gemm_backward_a_pipeline,
        }
    }

    pub fn gemm_backward_b_pipeline_for(&self, variant: GemmVariant) -> &ComputePipeline {
        match variant {
            GemmVariant::V3 => &self.gemm_backward_b_v3_pipeline,
            GemmVariant::V1 => &self.gemm_backward_b_pipeline,
        }
    }

    /// Bind group layout of the dA kernel that `dispatch_gemm_backward_a` will pick.
    pub fn gemm_backward_a_layout(&self, k: usize, n: usize) -> BindGroupLayout {
        self.gemm_backward_a_pipeline_for(GemmVariant::select_backward_a(k, n)).get_bind_group_layout(0)
    }

    /// Bind group layout of the dB kernel that `dispatch_gemm_backward_b` will pick.
    pub fn gemm_backward_b_layout(&self, k: usize, n: usize) -> BindGroupLayout {
        self.gemm_backward_b_pipeline_for(GemmVariant::select_backward_b(k, n)).get_bind_group_layout(0)
    }

    /// Dispatch grid for a `rows x cols` output.
    pub fn gemm_backward_grid(variant: GemmVariant, rows: usize, cols: usize) -> (u32, u32, u32) {
        (
            cols.div_ceil(variant.block_cols()) as u32,
            rows.div_ceil(variant.block_rows()) as u32,
            1,
        )
    }

    /// Dispatches `dA[m x k] = dC[m x n] * B[k x n]^T`.
    pub fn dispatch_gemm_backward_a(
        &self,
        encoder: &mut CommandEncoder,
        label: &str,
        bind_group: &BindGroup,
        m: u32,
        k: u32,
        n: u32,
    ) {
        let variant = GemmVariant::select_backward_a(k as usize, n as usize);
        self.dispatch_prebaked(
            encoder,
            label,
            self.gemm_backward_a_pipeline_for(variant),
            bind_group,
            Self::gemm_backward_grid(variant, m as usize, k as usize),
        );
    }

    /// Dispatches `dB[k x n] = A[m x k]^T * dC[m x n]`. `m` is the reduction length and does not
    /// affect the dispatch grid.
    pub fn dispatch_gemm_backward_b(
        &self,
        encoder: &mut CommandEncoder,
        label: &str,
        bind_group: &BindGroup,
        _m: u32,
        k: u32,
        n: u32,
    ) {
        let variant = GemmVariant::select_backward_b(k as usize, n as usize);
        self.dispatch_prebaked(
            encoder,
            label,
            self.gemm_backward_b_pipeline_for(variant),
            bind_group,
            Self::gemm_backward_grid(variant, k as usize, n as usize),
        );
    }
}

impl KernelRegistry {
    pub fn new(engine: &VulkanEngine) -> Result<Self> {
        let gemm_forward_pipeline = engine.create_compute_pipeline("GEMM Forward", GEMM_FORWARD_WGSL, "main")?;
        let gemm_forward_v3_pipeline = engine.create_compute_pipeline("GEMM Forward v3", GEMM_FORWARD_V3_WGSL, "main")?;
        let gemm_backward_a_pipeline = engine.create_compute_pipeline("GEMM Backward A", GEMM_BACKWARD_A_WGSL, "main")?;
        let gemm_backward_b_pipeline = engine.create_compute_pipeline("GEMM Backward B", GEMM_BACKWARD_B_WGSL, "main")?;
        let gemm_backward_a_v3_pipeline = engine.create_compute_pipeline("GEMM Backward A v3", GEMM_BACKWARD_A_V3_WGSL, "main")?;
        let gemm_backward_b_v3_pipeline = engine.create_compute_pipeline("GEMM Backward B v3", GEMM_BACKWARD_B_V3_WGSL, "main")?;
        let embedding_forward_pipeline = engine.create_compute_pipeline("Embedding Forward", EMBEDDING_FORWARD_WGSL, "main")?;
        let embedding_backward_pipeline = engine.create_compute_pipeline("Embedding Backward", EMBEDDING_BACKWARD_WGSL, "main")?;
        let rmsnorm_forward_pipeline = engine.create_compute_pipeline("RMSNorm Forward", RMSNORM_FORWARD_WGSL, "main")?;
        let rmsnorm_backward_pipeline = engine.create_compute_pipeline("RMSNorm Backward", RMSNORM_BACKWARD_WGSL, "main")?;
        let rope_pipeline = engine.create_compute_pipeline("RoPE", ROPE_WGSL, "main")?;
        let swiglu_forward_pipeline = engine.create_compute_pipeline("SwiGLU Forward", SWIGLU_FORWARD_WGSL, "main")?;
        let swiglu_backward_pipeline = engine.create_compute_pipeline("SwiGLU Backward", SWIGLU_BACKWARD_WGSL, "main")?;
        let cross_entropy_forward_backward_pipeline = engine.create_compute_pipeline("CrossEntropy", CROSS_ENTROPY_WGSL, "main")?;
        let adamw_pipeline = engine.create_compute_pipeline("AdamW", ADAMW_WGSL, "main")?;
        let add_tensors_pipeline = engine.create_compute_pipeline("Add Tensors", ADD_TENSORS_WGSL, "main")?;
        let attn_forward_pipeline = engine.create_compute_pipeline("Attn Forward", CAUSAL_ATTN_FORWARD_WGSL, "main")?;
        let attn_backward_dq_pipeline = engine.create_compute_pipeline("Attn Backward dQ", CAUSAL_ATTN_BACKWARD_DQ_WGSL, "main")?;
        let attn_backward_dk_pipeline = engine.create_compute_pipeline("Attn Backward dK", CAUSAL_ATTN_BACKWARD_DK_WGSL, "main")?;
        let attn_backward_dv_pipeline = engine.create_compute_pipeline("Attn Backward dV", CAUSAL_ATTN_BACKWARD_DV_WGSL, "main")?;
        let qk_norm_forward_pipeline = engine.create_compute_pipeline("QK-Norm Forward", QK_NORM_FORWARD_WGSL, "main")?;
        let qk_norm_backward_pipeline = engine.create_compute_pipeline("QK-Norm Backward", QK_NORM_BACKWARD_WGSL, "main")?;
        let grad_sqnorm_pipeline = engine.create_compute_pipeline("Grad SqNorm", GRAD_SQNORM_WGSL, "main")?;
        let column_sum_pipeline = engine.create_compute_pipeline("Column Sum", COLUMN_SUM_WGSL, "main")?;
        let muon_momentum_pipeline = engine.create_compute_pipeline("Muon Momentum", MUON_MOMENTUM_WGSL, "main")?;
        let scale_by_inv_norm_pipeline = engine.create_compute_pipeline("Scale By Inv Norm", SCALE_BY_INV_NORM_WGSL, "main")?;
        let axpby_pipeline = engine.create_compute_pipeline("AXPBY", AXPBY_WGSL, "main")?;
        let mix_axpby_pipeline = engine.create_compute_pipeline("Mix AXPBY", MIX_AXPBY_WGSL, "main")?;
        let mix_dot_pipeline = engine.create_compute_pipeline("Mix Dot", MIX_DOT_WGSL, "main")?;
        let muon_update_pipeline = engine.create_compute_pipeline("Muon Update", MUON_UPDATE_WGSL, "main")?;

        Ok(Self {
            gemm_forward_pipeline,
            gemm_forward_v3_pipeline,
            gemm_backward_a_pipeline,
            gemm_backward_b_pipeline,
            gemm_backward_a_v3_pipeline,
            gemm_backward_b_v3_pipeline,
            embedding_forward_pipeline,
            embedding_backward_pipeline,
            rmsnorm_forward_pipeline,
            rmsnorm_backward_pipeline,
            rope_pipeline,
            swiglu_forward_pipeline,
            swiglu_backward_pipeline,
            cross_entropy_forward_backward_pipeline,
            adamw_pipeline,
            add_tensors_pipeline,
            attn_forward_pipeline,
            attn_backward_dq_pipeline,
            attn_backward_dk_pipeline,
            attn_backward_dv_pipeline,
            qk_norm_forward_pipeline,
            qk_norm_backward_pipeline,
            grad_sqnorm_pipeline,
            column_sum_pipeline,
            muon_momentum_pipeline,
            scale_by_inv_norm_pipeline,
            axpby_pipeline,
            mix_axpby_pipeline,
            mix_dot_pipeline,
            muon_update_pipeline,
            profiler: RefCell::new(None),
        })
    }

    /// Starts recording per-pass GPU times. Returns false when the device has no timestamp queries.
    pub fn enable_profiler(&self, engine: &VulkanEngine) -> bool {
        if !engine.device.features().contains(Features::TIMESTAMP_QUERY) {
            return false;
        }
        let count = PROFILER_MAX_PASSES * 2;
        let bytes = count as u64 * 8;
        *self.profiler.borrow_mut() = Some(GpuProfiler {
            query_set: engine.device.create_query_set(&QuerySetDescriptor {
                label: Some("Profiler Timestamps"),
                ty: QueryType::Timestamp,
                count,
            }),
            resolve: engine.device.create_buffer(&BufferDescriptor {
                label: Some("Profiler Resolve"),
                size: bytes,
                usage: BufferUsages::QUERY_RESOLVE | BufferUsages::COPY_SRC,
                mapped_at_creation: false,
            }),
            readback: engine.device.create_buffer(&BufferDescriptor {
                label: Some("Profiler Readback"),
                size: bytes,
                usage: BufferUsages::MAP_READ | BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }),
            labels: Vec::new(),
            capacity: PROFILER_MAX_PASSES,
        });
        true
    }

    /// Records the timestamp resolve into `encoder`; submit it, then call `read_profiler`.
    pub fn resolve_profiler(&self, encoder: &mut CommandEncoder) {
        if let Some(p) = self.profiler.borrow().as_ref() {
            let n = p.labels.len() as u32 * 2;
            if n > 0 {
                encoder.resolve_query_set(&p.query_set, 0..n, &p.resolve, 0);
                encoder.copy_buffer_to_buffer(&p.resolve, 0, &p.readback, 0, n as u64 * 8);
            }
        }
    }

    /// Disables the profiler and returns (label, total ms, pass count), slowest first.
    pub fn read_profiler(&self, engine: &VulkanEngine) -> Vec<(String, f64, usize)> {
        let Some(p) = self.profiler.borrow_mut().take() else {
            return Vec::new();
        };
        let n = p.labels.len() * 2;
        if n == 0 {
            return Vec::new();
        }
        let slice = p.readback.slice(0..n as u64 * 8);
        slice.map_async(MapMode::Read, |_| {});
        engine.device.poll(Maintain::Wait);
        let ticks: Vec<u64> = bytemuck::cast_slice(&slice.get_mapped_range()).to_vec();
        let ns_per_tick = engine.queue.get_timestamp_period() as f64;

        let mut totals: Vec<(String, f64, usize)> = Vec::new();
        for (i, label) in p.labels.iter().enumerate() {
            let ms = ticks[2 * i + 1].saturating_sub(ticks[2 * i]) as f64 * ns_per_tick / 1e6;
            match totals.iter_mut().find(|(l, _, _)| l == label) {
                Some(entry) => {
                    entry.1 += ms;
                    entry.2 += 1;
                }
                None => totals.push((label.clone(), ms, 1)),
            }
        }
        totals.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
        totals
    }

    /// Begins a compute pass, timestamped when the profiler is on
    pub fn begin_pass<'e>(&self, encoder: &'e mut CommandEncoder, label: &str) -> ComputePass<'e> {
        let mut prof = self.profiler.borrow_mut();
        let timestamp_writes = match prof.as_mut() {
            Some(p) if (p.labels.len() as u32) < p.capacity => {
                let i = p.labels.len() as u32;
                p.labels.push(label.to_string());
                Some(ComputePassTimestampWrites {
                    query_set: &p.query_set,
                    beginning_of_pass_write_index: Some(2 * i),
                    end_of_pass_write_index: Some(2 * i + 1),
                })
            }
            _ => None,
        };
        encoder.begin_compute_pass(&ComputePassDescriptor {
            label: Some(label),
            timestamp_writes,
        })
    }

    /// Fast pre-baked compute pass dispatch with ZERO CPU memory allocation
    #[inline(always)]
    pub fn dispatch_prebaked(
        &self,
        encoder: &mut CommandEncoder,
        label: &str,
        pipeline: &ComputePipeline,
        bind_group: &BindGroup,
        workgroups: (u32, u32, u32),
    ) {
        let mut pass = self.begin_pass(encoder, label);
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, bind_group, &[]);
        pass.dispatch_workgroups(workgroups.0, workgroups.1, workgroups.2);
    }

    /// Fast pre-baked 1D virtual grid compute pass dispatch
    #[inline(always)]
    pub fn dispatch_prebaked_1d(
        &self,
        encoder: &mut CommandEncoder,
        label: &str,
        pipeline: &ComputePipeline,
        bind_group: &BindGroup,
        total_elements: usize,
    ) {
        let mut pass = self.begin_pass(encoder, label);
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, bind_group, &[]);
        dispatch_1d_safe(&mut pass, total_elements);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vulkan::VulkanEngine;
    use rand::Rng;
    use wgpu::util::DeviceExt;

    #[repr(C)]
    #[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
    struct TestUniforms {
        m: u32,
        k: u32,
        n: u32,
        _pad: u32,
    }

    fn cpu_gemm(m: usize, k: usize, n: usize, a: &[f32], b: &[f32]) -> Vec<f64> {
        let mut c = vec![0.0f64; m * n];
        for row in 0..m {
            for col in 0..n {
                let mut acc = 0.0f64;
                for t in 0..k {
                    acc += a[row * k + t] as f64 * b[t * n + col] as f64;
                }
                c[row * n + col] = acc;
            }
        }
        c
    }

    fn run_gemm(
        engine: &VulkanEngine,
        kernels: &KernelRegistry,
        variant: GemmVariant,
        m: usize,
        k: usize,
        n: usize,
        a: &[f32],
        b: &[f32],
    ) -> Vec<f32> {
        let a_buf = engine.create_buffer_init("test_a", a);
        let b_buf = engine.create_buffer_init("test_b", b);
        let c_buf = engine.create_buffer("test_c", m * n);
        let uniforms = TestUniforms { m: m as u32, k: k as u32, n: n as u32, _pad: 0 };
        let u_buf = engine.device.create_buffer_init(&util::BufferInitDescriptor {
            label: Some("test_gemm_uniforms"),
            contents: bytemuck::bytes_of(&uniforms),
            usage: BufferUsages::UNIFORM,
        });
        let pipeline = kernels.gemm_forward_pipeline_for(variant);
        let bind_group = engine.device.create_bind_group(&BindGroupDescriptor {
            label: Some("test_gemm_bg"),
            layout: &pipeline.get_bind_group_layout(0),
            entries: &[
                BindGroupEntry { binding: 0, resource: u_buf.as_entire_binding() },
                BindGroupEntry { binding: 1, resource: a_buf.buffer.as_entire_binding() },
                BindGroupEntry { binding: 2, resource: b_buf.buffer.as_entire_binding() },
                BindGroupEntry { binding: 3, resource: c_buf.buffer.as_entire_binding() },
            ],
        });

        let mut encoder = engine.device.create_command_encoder(&CommandEncoderDescriptor { label: None });
        kernels.dispatch_prebaked(
            &mut encoder,
            "test_gemm",
            pipeline,
            &bind_group,
            KernelRegistry::gemm_forward_grid(variant, m, n),
        );
        engine.queue.submit(std::iter::once(encoder.finish()));
        pollster::block_on(engine.read_buffer(&c_buf)).expect("read back GEMM result")
    }

    fn run_backward(
        engine: &VulkanEngine,
        kernels: &KernelRegistry,
        variant: GemmVariant,
        direction: Backward,
        m: usize,
        k: usize,
        n: usize,
        first: &[f32],
        second: &[f32],
    ) -> Vec<f32> {
        let (pipeline, out_len, rows, cols) = match direction {
            Backward::A => (kernels.gemm_backward_a_pipeline_for(variant), m * k, m, k),
            Backward::B => (kernels.gemm_backward_b_pipeline_for(variant), k * n, k, n),
        };
        let a_buf = engine.create_buffer_init("test_first", first);
        let b_buf = engine.create_buffer_init("test_second", second);
        let out_buf = engine.create_buffer("test_out", out_len);
        let uniforms = TestUniforms { m: m as u32, k: k as u32, n: n as u32, _pad: 0 };
        let u_buf = engine.device.create_buffer_init(&util::BufferInitDescriptor {
            label: Some("test_backward_uniforms"),
            contents: bytemuck::bytes_of(&uniforms),
            usage: BufferUsages::UNIFORM,
        });
        let bind_group = engine.device.create_bind_group(&BindGroupDescriptor {
            label: Some("test_backward_bg"),
            layout: &pipeline.get_bind_group_layout(0),
            entries: &[
                BindGroupEntry { binding: 0, resource: u_buf.as_entire_binding() },
                BindGroupEntry { binding: 1, resource: a_buf.buffer.as_entire_binding() },
                BindGroupEntry { binding: 2, resource: b_buf.buffer.as_entire_binding() },
                BindGroupEntry { binding: 3, resource: out_buf.buffer.as_entire_binding() },
            ],
        });
        let mut encoder = engine.device.create_command_encoder(&CommandEncoderDescriptor { label: None });
        kernels.dispatch_prebaked(
            &mut encoder,
            "test_backward",
            pipeline,
            &bind_group,
            KernelRegistry::gemm_backward_grid(variant, rows, cols),
        );
        engine.queue.submit(std::iter::once(encoder.finish()));
        pollster::block_on(engine.read_buffer(&out_buf)).expect("read back backward result")
    }

    #[derive(Clone, Copy)]
    enum Backward {
        A,
        B,
    }

    fn cpu_backward_a(m: usize, k: usize, n: usize, dc: &[f32], b: &[f32]) -> Vec<f64> {
        let mut out = vec![0.0f64; m * k];
        for i in 0..m {
            for j in 0..k {
                let mut acc = 0.0f64;
                for t in 0..n {
                    acc += dc[i * n + t] as f64 * b[j * n + t] as f64;
                }
                out[i * k + j] = acc;
            }
        }
        out
    }

    fn cpu_backward_b(m: usize, k: usize, n: usize, a: &[f32], dc: &[f32]) -> Vec<f64> {
        let mut out = vec![0.0f64; k * n];
        for j in 0..k {
            for i in 0..n {
                let mut acc = 0.0f64;
                for t in 0..m {
                    acc += a[t * k + j] as f64 * dc[t * n + i] as f64;
                }
                out[j * n + i] = acc;
            }
        }
        out
    }

    #[test]
    fn gemm_backward_variants_match_cpu() {
        let engine = pollster::block_on(VulkanEngine::new()).unwrap();
        let kernels = KernelRegistry::new(&engine).unwrap();
        let mut rng = rand::thread_rng();

        let shapes = [
            (64usize, 256usize, 128usize),
            (37, 64, 96),
            (16, 16, 16),
            (100, 32, 64),
            (48, 40, 40),
        ];

        for (m, k, n) in shapes {
            let dc: Vec<f32> = (0..m * n).map(|_| rng.gen_range(-1.0f32..1.0)).collect();
            let b: Vec<f32> = (0..k * n).map(|_| rng.gen_range(-1.0f32..1.0)).collect();
            let a: Vec<f32> = (0..m * k).map(|_| rng.gen_range(-1.0f32..1.0)).collect();

            let ref_a = cpu_backward_a(m, k, n, &dc, &b);
            let ref_b = cpu_backward_b(m, k, n, &a, &dc);

            for variant in [GemmVariant::V1, GemmVariant::V3] {
                if variant.supports_backward_a(k, n) {
                    let got = run_backward(&engine, &kernels, variant, Backward::A, m, k, n, &dc, &b);
                    let scale = ref_a.iter().fold(0.0f64, |acc, v| acc.max(v.abs())).max(1.0);
                    let worst = got.iter().zip(&ref_a).map(|(&g, &e)| (e - g as f64).abs()).fold(0.0f64, f64::max) / scale;
                    if worst >= 3e-5 {
                        println!("dA {} {}x{}x{} sample got {:?} want {:?}", variant.label(), m, k, n, &got[..4], &ref_a[..4]);
                        println!("   row0 cols 60..68 got {:?} want {:?}", &got[60..68], &ref_a[60..68]);
                    }
                    assert!(worst < 3e-5, "dA {} {}x{}x{}: rel err {:.3e}", variant.label(), m, k, n, worst);
                }
                if variant.supports_backward_b(k, n) {
                    let got = run_backward(&engine, &kernels, variant, Backward::B, m, k, n, &a, &dc);
                    let scale = ref_b.iter().fold(0.0f64, |acc, v| acc.max(v.abs())).max(1.0);
                    let worst = got.iter().zip(&ref_b).map(|(&g, &e)| (e - g as f64).abs()).fold(0.0f64, f64::max) / scale;
                    assert!(worst < 3e-5, "dB {} {}x{}x{}: rel err {:.3e}", variant.label(), m, k, n, worst);
                }
            }
        }
    }

    #[test]
    fn gemm_variants_match_cpu() {
        let engine = pollster::block_on(VulkanEngine::new()).unwrap();
        let kernels = KernelRegistry::new(&engine).unwrap();
        let mut rng = rand::thread_rng();

        // Rows that are not multiples of the 64/128 blocks, odd column counts, tiny matrices.
        let shapes = [
            (37usize, 64usize, 128usize),
            (129, 96, 68),
            (64, 256, 512),
            (1, 16, 4),
            (300, 80, 96),
        ];

        for (m, k, n) in shapes {
            let a: Vec<f32> = (0..m * k).map(|_| rng.gen_range(-1.0f32..1.0)).collect();
            let b: Vec<f32> = (0..k * n).map(|_| rng.gen_range(-1.0f32..1.0)).collect();
            let reference = cpu_gemm(m, k, n, &a, &b);
            let scale = reference.iter().fold(0.0f64, |acc, v| acc.max(v.abs())).max(1.0);

            for variant in [GemmVariant::V1, GemmVariant::V3] {
                if !variant.supports(k, n) {
                    continue;
                }
                let got = run_gemm(&engine, &kernels, variant, m, k, n, &a, &b);
                let (worst_idx, worst) = got
                    .iter()
                    .zip(&reference)
                    .enumerate()
                    .map(|(i, (&g, &e))| (i, (e - g as f64).abs()))
                    .fold((0usize, 0.0f64), |acc, cur| if cur.1 > acc.1 { cur } else { acc });
                let rel = worst / scale;
                println!(
                    "  {} {:>4}x{:>4}x{:>4}  rel err {:.3e}{}",
                    variant.label(),
                    m,
                    k,
                    n,
                    rel,
                    if rel >= 3e-5 {
                        format!(
                            "  (worst at row {}, col {}, got {}, want {})",
                            worst_idx / n,
                            worst_idx % n,
                            got[worst_idx],
                            reference[worst_idx]
                        )
                    } else {
                        String::new()
                    }
                );
                assert!(
                    rel < 3e-5,
                    "{} on {}x{}x{}: relative max abs err {:.3e}",
                    variant.label(),
                    m,
                    k,
                    n,
                    rel
                );
            }
        }
    }
}
