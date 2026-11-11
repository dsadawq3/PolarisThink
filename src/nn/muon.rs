//! Muon optimizer (Keller Jordan, used in the modded-nanogpt speedruns) for the 2D hidden
//! matrices: Nesterov momentum, then the update is orthogonalized with a quintic
//! Newton-Schulz iteration built from the existing GEMM kernels.

use super::{make_bind_group, make_uniform_buf, AddTensorsUniforms, GemmUniforms, Parameter};
use crate::kernels::KernelRegistry;
use crate::vulkan::{GpuBuffer, VulkanEngine};
use anyhow::Result;
use wgpu::*;

// Quintic Newton-Schulz coefficients from the reference Muon implementation
const NS_A: f32 = 3.4445;
const NS_B: f32 = -4.7750;
const NS_C: f32 = 2.0315;
const NS_STEPS: usize = 5;

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct MomentumUniforms {
    count_vec4: u32,
    beta: f32,
    max_grad_norm: f32,
    _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct AxpbyUniforms {
    count_vec4: u32,
    alpha: f32,
    beta: f32,
    _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct UpdateUniforms {
    count_vec4: u32,
    lr: f32,
    weight_decay: f32,
    _pad: u32,
}

/// Newton-Schulz scratch shared by all matrices (they are processed one after another)
pub struct MuonScratch {
    x: [GpuBuffer; 2],
    gram: GpuBuffer,
    gram_sq: GpuBuffer,
}

impl MuonScratch {
    /// `shapes` are the (rows, cols) of every matrix that will use this scratch
    pub fn new(engine: &VulkanEngine, shapes: &[(usize, usize)]) -> Self {
        let max_elems = shapes.iter().map(|&(r, c)| r * c).max().unwrap_or(1);
        let max_gram = shapes.iter().map(|&(r, c)| r.min(c).pow(2)).max().unwrap_or(1);
        Self {
            x: [
                engine.create_buffer("muon_x0", max_elems),
                engine.create_buffer("muon_x1", max_elems),
            ],
            gram: engine.create_buffer("muon_gram", max_gram),
            gram_sq: engine.create_buffer("muon_gram_sq", max_gram),
        }
    }
}

/// One Newton-Schulz iteration reading scratch.x[src] and writing scratch.x[1 - src]
struct NsIteration {
    gram: BindGroup,
    gram_sq: BindGroup,
    poly: BindGroup,
    apply: BindGroup,
    mix: BindGroup,
}

pub struct MuonParam {
    /// Name of the matrix, for messages about its saved momentum
    label: String,
    rows: usize,
    cols: usize,
    mom: GpuBuffer,
    sq: GpuBuffer,
    momentum: f32,
    momentum_u: Buffer,
    momentum_bg: BindGroup,
    sqnorm_bg: BindGroup,
    scale_bg: BindGroup,
    iters: [NsIteration; 2],
    update_u: Buffer,
    update_bg: BindGroup,
}

impl MuonParam {
    /// `param` is stored row-major as [rows, cols] = [in, out] (forward is x @ W)
    pub fn new(
        engine: &VulkanEngine,
        kernels: &KernelRegistry,
        scratch: &MuonScratch,
        grad_sq: &GpuBuffer,
        param: &Parameter,
        rows: usize,
        cols: usize,
        momentum: f32,
    ) -> Self {
        assert_eq!(rows * cols, param.elements);
        let dev = &engine.device;
        let count_vec4 = (rows * cols / 4) as u32;
        let k = rows.min(cols);
        let mom = engine.create_buffer_init("muon_mom", &vec![0.0f32; rows * cols]);
        let sq = engine.create_buffer("muon_sq", 1);

        let momentum_u = make_uniform_buf(dev, "muon_mom_u", &MomentumUniforms {
            count_vec4,
            beta: momentum,
            max_grad_norm: 0.0,
            _pad: 0,
        });
        let momentum_bg = make_bind_group(
            dev,
            &kernels.muon_momentum_pipeline.get_bind_group_layout(0),
            "muon_mom_bg",
            &[&momentum_u, &param.grad.buffer, &grad_sq.buffer, &mom.buffer, &scratch.x[0].buffer],
        );

        let count_u = make_uniform_buf(dev, "muon_count_u", &AddTensorsUniforms {
            count_vec4,
            _pad0: 0,
            _pad1: 0,
            _pad2: 0,
        });
        let sqnorm_bg = make_bind_group(
            dev,
            &kernels.grad_sqnorm_pipeline.get_bind_group_layout(0),
            "muon_sqnorm_bg",
            &[&count_u, &scratch.x[0].buffer, &sq.buffer],
        );
        let scale_bg = make_bind_group(
            dev,
            &kernels.scale_by_inv_norm_pipeline.get_bind_group_layout(0),
            "muon_scale_bg",
            &[&count_u, &sq.buffer, &scratch.x[0].buffer],
        );

        // Gram matrix over the smaller side: X X^T when rows <= cols, else X^T X
        let gram_u = make_uniform_buf(dev, "muon_gram_u", &if rows <= cols {
            GemmUniforms { m: rows as u32, k: rows as u32, n: cols as u32, _pad: 0 }
        } else {
            GemmUniforms { m: rows as u32, k: cols as u32, n: cols as u32, _pad: 0 }
        });
        let gram_sq_u = make_uniform_buf(dev, "muon_gram_sq_u", &GemmUniforms {
            m: k as u32,
            k: k as u32,
            n: k as u32,
            _pad: 0,
        });
        let poly_u = make_uniform_buf(dev, "muon_poly_u", &AxpbyUniforms {
            count_vec4: (k * k / 4) as u32,
            alpha: NS_B,
            beta: NS_C,
            _pad: 0,
        });
        // (b A + c A^2) applied from the gram side: on the left of X or on the right
        let apply_u = make_uniform_buf(dev, "muon_apply_u", &if rows <= cols {
            GemmUniforms { m: rows as u32, k: rows as u32, n: cols as u32, _pad: 0 }
        } else {
            GemmUniforms { m: rows as u32, k: cols as u32, n: cols as u32, _pad: 0 }
        });
        let mix_u = make_uniform_buf(dev, "muon_mix_u", &AxpbyUniforms {
            count_vec4,
            alpha: NS_A,
            beta: 1.0,
            _pad: 0,
        });

        let make_iter = |src: usize| {
            let x = &scratch.x[src].buffer;
            let x_next = &scratch.x[1 - src].buffer;
            let gram = if rows <= cols {
                make_bind_group(dev, &kernels.gemm_backward_a_pipeline.get_bind_group_layout(0), "muon_gram_bg", &[&gram_u, x, x, &scratch.gram.buffer])
            } else {
                make_bind_group(dev, &kernels.gemm_backward_b_pipeline.get_bind_group_layout(0), "muon_gram_bg", &[&gram_u, x, x, &scratch.gram.buffer])
            };
            let gram_sq = make_bind_group(
                dev,
                &kernels.gemm_forward_pipeline.get_bind_group_layout(0),
                "muon_gram_sq_bg",
                &[&gram_sq_u, &scratch.gram.buffer, &scratch.gram.buffer, &scratch.gram_sq.buffer],
            );
            let poly = make_bind_group(
                dev,
                &kernels.axpby_pipeline.get_bind_group_layout(0),
                "muon_poly_bg",
                &[&poly_u, &scratch.gram.buffer, &scratch.gram_sq.buffer],
            );
            let apply = if rows <= cols {
                make_bind_group(dev, &kernels.gemm_forward_pipeline.get_bind_group_layout(0), "muon_apply_bg", &[&apply_u, &scratch.gram_sq.buffer, x, x_next])
            } else {
                make_bind_group(dev, &kernels.gemm_forward_pipeline.get_bind_group_layout(0), "muon_apply_bg", &[&apply_u, x, &scratch.gram_sq.buffer, x_next])
            };
            let mix = make_bind_group(dev, &kernels.axpby_pipeline.get_bind_group_layout(0), "muon_mix_bg", &[&mix_u, x, x_next]);
            NsIteration { gram, gram_sq, poly, apply, mix }
        };
        let iters = [make_iter(0), make_iter(1)];

        let update_u = make_uniform_buf(dev, "muon_update_u", &UpdateUniforms {
            count_vec4,
            lr: 0.0,
            weight_decay: 0.0,
            _pad: 0,
        });
        let update_bg = make_bind_group(
            dev,
            &kernels.muon_update_pipeline.get_bind_group_layout(0),
            "muon_update_bg",
            &[&update_u, &scratch.x[NS_STEPS % 2].buffer, &param.val.buffer],
        );

        Self { label: param.val.label.clone(), rows, cols, mom, sq, momentum, momentum_u, momentum_bg, sqnorm_bg, scale_bg, iters, update_u, update_bg }
    }

    /// Muon's momentum is a training hyperparameter, but the CLI only writes `OptimConfig`
    /// after the model (and therefore every `MuonParam`) exists. The momentum uniform is
    /// rewritten at the head of every `step` anyway, so pushing the live value here is
    /// enough: no uniform or bind group has to be re-baked.
    pub fn set_momentum(&mut self, momentum: f32) {
        self.momentum = momentum;
    }

    /// Shape of the matrix, as the weights file and the moments file both count it.
    pub fn elements(&self) -> usize {
        self.rows * self.cols
    }

    /// The Nesterov momentum buffer: the only optimizer state Muon carries between steps.
    /// `sq` is deliberately absent — every `step` clears it and refills it with the norm of the
    /// momentum before anything reads it, so a saved copy would be overwritten unseen.
    pub async fn momentum_to_host(&self, engine: &VulkanEngine) -> Result<Vec<f32>> {
        let momentum = engine.read_buffer(&self.mom).await?;
        anyhow::ensure!(
            momentum.len() == self.rows * self.cols,
            "read back {} momentum values for {} which is {}x{}",
            momentum.len(),
            self.label,
            self.rows,
            self.cols
        );
        Ok(momentum)
    }

    /// Restores the momentum of a resumed run, refusing a buffer that belongs to another shape.
    pub fn load_momentum(&self, engine: &VulkanEngine, momentum: &[f32]) -> Result<()> {
        anyhow::ensure!(
            momentum.len() == self.rows * self.cols,
            "Muon momentum holds {} values for {} which is {}x{} ({} elements): the file was \
             written by a different model",
            momentum.len(),
            self.label,
            self.rows,
            self.cols,
            self.rows * self.cols
        );
        engine.write_buffer(&self.mom, momentum);
        Ok(())
    }

    /// Records the whole Muon update for this matrix into `encoder`.
    /// Needs the model's global grad_sq already computed when clipping is on.
    pub fn step(
        &self,
        engine: &VulkanEngine,
        kernels: &KernelRegistry,
        encoder: &mut CommandEncoder,
        lr: f32,
        weight_decay: f32,
        max_grad_norm: f32,
    ) {
        let (rows, cols) = (self.rows as u32, self.cols as u32);
        let k = rows.min(cols);
        let count_vec4 = (self.rows * self.cols / 4) as usize;

        engine.queue.write_buffer(&self.momentum_u, 0, bytemuck::bytes_of(&MomentumUniforms {
            count_vec4: count_vec4 as u32,
            beta: self.momentum,
            max_grad_norm,
            _pad: 0,
        }));

        encoder.clear_buffer(&self.sq.buffer, 0, None);
        kernels.dispatch_prebaked_1d(encoder, "Muon Momentum", &kernels.muon_momentum_pipeline, &self.momentum_bg, count_vec4);
        kernels.dispatch_prebaked(encoder, "Muon Norm", &kernels.grad_sqnorm_pipeline, &self.sqnorm_bg, (crate::kernels::SQNORM_GROUPS, 1, 1));
        kernels.dispatch_prebaked_1d(encoder, "Muon Normalize", &kernels.scale_by_inv_norm_pipeline, &self.scale_bg, count_vec4);

        for i in 0..NS_STEPS {
            let it = &self.iters[i % 2];
            if rows <= cols {
                kernels.dispatch_prebaked(encoder, "NS Gram", &kernels.gemm_backward_a_pipeline, &it.gram, (k.div_ceil(64), rows.div_ceil(64), 1));
            } else {
                kernels.dispatch_prebaked(encoder, "NS Gram", &kernels.gemm_backward_b_pipeline, &it.gram, (cols.div_ceil(64), cols.div_ceil(64), 1));
            }
            kernels.dispatch_prebaked(encoder, "NS Gram^2", &kernels.gemm_forward_pipeline, &it.gram_sq, (k.div_ceil(64), k.div_ceil(64), 1));
            kernels.dispatch_prebaked_1d(encoder, "NS Poly", &kernels.axpby_pipeline, &it.poly, (k * k / 4) as usize);
            kernels.dispatch_prebaked(encoder, "NS Apply", &kernels.gemm_forward_pipeline, &it.apply, (cols.div_ceil(64), rows.div_ceil(64), 1));
            kernels.dispatch_prebaked_1d(encoder, "NS Mix", &kernels.axpby_pipeline, &it.mix, count_vec4);
        }

        // Scale so the update RMS does not shrink for wide matrices (stored as [in, out])
        let shape_scale = (self.cols as f32 / self.rows as f32).max(1.0).sqrt();
        let u = UpdateUniforms {
            count_vec4: count_vec4 as u32,
            lr: lr * shape_scale,
            weight_decay,
            _pad: 0,
        };
        engine.queue.write_buffer(&self.update_u, 0, bytemuck::bytes_of(&u));
        kernels.dispatch_prebaked_1d(encoder, "Muon Update", &kernels.muon_update_pipeline, &self.update_bg, count_vec4);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rand::Rng;

    fn matmul(a: &[f64], b: &[f64], m: usize, k: usize, n: usize) -> Vec<f64> {
        let mut c = vec![0.0; m * n];
        for i in 0..m {
            for p in 0..k {
                let av = a[i * k + p];
                for j in 0..n {
                    c[i * n + j] += av * b[p * n + j];
                }
            }
        }
        c
    }

    fn transpose(a: &[f64], m: usize, n: usize) -> Vec<f64> {
        let mut t = vec![0.0; m * n];
        for i in 0..m {
            for j in 0..n {
                t[j * m + i] = a[i * n + j];
            }
        }
        t
    }

    /// Reference Newton-Schulz in f64, always via X X^T on the (transposed if needed) wide side
    fn cpu_newton_schulz(g: &[f32], rows: usize, cols: usize) -> Vec<f64> {
        let mut x: Vec<f64> = g.iter().map(|&v| v as f64).collect();
        let norm = x.iter().map(|v| v * v).sum::<f64>().sqrt() + 1e-7;
        x.iter_mut().for_each(|v| *v /= norm);
        let (mut m, mut n) = (rows, cols);
        let tall = rows > cols;
        if tall {
            x = transpose(&x, rows, cols);
            std::mem::swap(&mut m, &mut n);
        }
        for _ in 0..NS_STEPS {
            let a = matmul(&x, &transpose(&x, m, n), m, n, m);
            let a2 = matmul(&a, &a, m, m, m);
            let poly: Vec<f64> = a.iter().zip(&a2).map(|(p, q)| NS_B as f64 * p + NS_C as f64 * q).collect();
            let px = matmul(&poly, &x, m, m, n);
            x = x.iter().zip(&px).map(|(xv, pv)| NS_A as f64 * xv + pv).collect();
        }
        if tall {
            x = transpose(&x, m, n);
        }
        x
    }

    #[test]
    fn newton_schulz_matches_cpu_for_wide_and_tall() {
        let engine = pollster::block_on(VulkanEngine::new()).unwrap();
        let kernels = KernelRegistry::new(&engine).unwrap();
        let shapes = [(40usize, 100usize), (100, 40), (64, 64)];
        let scratch = MuonScratch::new(&engine, &shapes);
        let grad_sq = engine.create_buffer_init("grad_sq", &[0.0]);
        let mut rng = rand::thread_rng();

        for &(rows, cols) in &shapes {
            let param = Parameter::zeros(&engine, &kernels, &grad_sq, "p", rows * cols);
            let g: Vec<f32> = (0..rows * cols).map(|_| rng.gen_range(-1.0..1.0)).collect();
            engine.write_buffer(&param.grad, &g);
            // momentum 0 and no clipping: the update is exactly NS(g / |g|)
            let muon = MuonParam::new(&engine, &kernels, &scratch, &grad_sq, &param, rows, cols, 0.0);

            let mut encoder = engine.device.create_command_encoder(&CommandEncoderDescriptor { label: None });
            muon.step(&engine, &kernels, &mut encoder, 1.0, 0.0, 0.0);
            engine.queue.submit(std::iter::once(encoder.finish()));
            let w = pollster::block_on(engine.read_buffer(&param.val)).unwrap();

            let shape_scale = (cols as f64 / rows as f64).max(1.0).sqrt();
            let expected = cpu_newton_schulz(&g, rows, cols);
            let max_err = w
                .iter()
                .zip(&expected)
                .map(|(&got, &e)| (got as f64 + shape_scale * e).abs())
                .fold(0.0f64, f64::max);
            assert!(max_err < 1e-3, "{rows}x{cols}: Newton-Schulz mismatch, max abs err {max_err}");
        }
    }
}
