use anyhow::Result;
use wgpu::BindGroup;
use super::uniforms::{make_bind_group, make_uniform_buf, AddTensorsUniforms, AdamWUniforms};
use crate::kernels::KernelRegistry;
use crate::vulkan::{GpuBuffer, VulkanEngine};


pub struct Parameter {
    pub val: GpuBuffer,
    pub grad: GpuBuffer,
    pub m: GpuBuffer,
    pub v: GpuBuffer,
    pub elements: usize,
    pub adamw_uniform_buf: wgpu::Buffer,
    pub adamw_bind_group: BindGroup,
    pub sqnorm_bind_group: BindGroup,
}

impl Parameter {
    /// `grad_sq` is the model-wide scalar that collects the sum of squared gradients
    /// for global-norm clipping; every parameter adds into it and AdamW reads it back.
    pub fn new(
        engine: &VulkanEngine,
        kernels: &KernelRegistry,
        grad_sq: &GpuBuffer,
        label: &str,
        elements: usize,
        initial_data: &[f32],
    ) -> Self {
        let val = engine.create_buffer_init(&format!("{}_val", label), initial_data);
        let zeros = vec![0.0f32; elements];
        let grad = engine.create_buffer_init(&format!("{}_grad", label), &zeros);
        let m = engine.create_buffer_init(&format!("{}_m", label), &zeros);
        let v = engine.create_buffer_init(&format!("{}_v", label), &zeros);

        let dummy_adamw = AdamWUniforms {
            count_vec4: (elements / 4) as u32,
            lr: 1e-4,
            beta1: 0.9,
            beta2: 0.95,
            eps: 1e-8,
            weight_decay: 0.01,
            step: 1.0,
            max_grad_norm: 0.0,
        };
        let adamw_uniform_buf = make_uniform_buf(&engine.device, &format!("{}_adamw_u", label), &dummy_adamw);

        let adamw_bind_group = make_bind_group(
            &engine.device,
            &kernels.adamw_pipeline.get_bind_group_layout(0),
            &format!("{}_adamw_bg", label),
            &[
                &adamw_uniform_buf,
                &val.buffer,
                &grad.buffer,
                &m.buffer,
                &v.buffer,
                &grad_sq.buffer,
            ],
        );

        let sqnorm_uniform_buf = make_uniform_buf(&engine.device, &format!("{}_sqnorm_u", label), &AddTensorsUniforms {
            count_vec4: (elements / 4) as u32,
            _pad0: 0,
            _pad1: 0,
            _pad2: 0,
        });
        let sqnorm_bind_group = make_bind_group(
            &engine.device,
            &kernels.grad_sqnorm_pipeline.get_bind_group_layout(0),
            &format!("{}_sqnorm_bg", label),
            &[&sqnorm_uniform_buf, &grad.buffer, &grad_sq.buffer],
        );

        Self {
            val,
            grad,
            m,
            v,
            elements,
            adamw_uniform_buf,
            adamw_bind_group,
            sqnorm_bind_group,
        }
    }

    pub fn rand_normal(
        engine: &VulkanEngine,
        kernels: &KernelRegistry,
        grad_sq: &GpuBuffer,
        label: &str,
        rows: usize,
        cols: usize,
        std: f32,
    ) -> Self {
        let elements = rows * cols;
        // Box-Muller over the shared deterministic stream: same seed, same init
        let data: Vec<f32> = (0..elements)
            .map(|_| {
                let u1: f32 = crate::rng::next_f32().max(f32::EPSILON);
                let u2: f32 = crate::rng::next_f32();
                (-2.0 * u1.ln()).sqrt() * (std::f32::consts::TAU * u2).cos() * std
            })
            .collect();
        Self::new(engine, kernels, grad_sq, label, elements, &data)
    }

    pub fn zeros(
        engine: &VulkanEngine,
        kernels: &KernelRegistry,
        grad_sq: &GpuBuffer,
        label: &str,
        elements: usize,
    ) -> Self {
        let data = vec![0.0f32; elements];
        Self::new(engine, kernels, grad_sq, label, elements, &data)
    }

    pub fn ones(
        engine: &VulkanEngine,
        kernels: &KernelRegistry,
        grad_sq: &GpuBuffer,
        label: &str,
        elements: usize,
    ) -> Self {
        let data = vec![1.0f32; elements];
        Self::new(engine, kernels, grad_sq, label, elements, &data)
    }

    /// AdamW's first and second moment, in that order, for the checkpoint writer. Both are
    /// read in full: a checkpoint that saved one and not the other is not a resumable state.
    pub async fn moments_to_host(&self, engine: &VulkanEngine) -> Result<(Vec<f32>, Vec<f32>)> {
        let m = engine.read_buffer(&self.m).await?;
        let v = engine.read_buffer(&self.v).await?;
        anyhow::ensure!(
            m.len() == self.elements && v.len() == self.elements,
            "read back {} and {} first/second moments for {} which has {} elements",
            m.len(),
            v.len(),
            self.val.label,
            self.elements
        );
        Ok((m, v))
    }

    /// Restores both moments of a resumed run. Both lengths are checked before either buffer
    /// is written: a parameter half-restored from one file and half from another is a state
    /// nothing downstream can reason about, so a mismatch is refused outright.
    pub fn load_moments(&self, engine: &VulkanEngine, m: &[f32], v: &[f32]) -> Result<()> {
        anyhow::ensure!(
            m.len() == self.elements,
            "optimizer state holds {} first moments for {} which has {} elements: the file was \
             written by a different model",
            m.len(),
            self.val.label,
            self.elements
        );
        anyhow::ensure!(
            v.len() == self.elements,
            "optimizer state holds {} second moments for {} which has {} elements: the file was \
             written by a different model",
            v.len(),
            self.val.label,
            self.elements
        );
        engine.write_buffer(&self.m, m);
        engine.write_buffer(&self.v, v);
        Ok(())
    }
}
