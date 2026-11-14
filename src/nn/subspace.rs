//! The subspace constraint on the hidden matrices: one fixed random basis of a matrix's row
//! space, and the two GEMMs that push every gradient through it.
//!
//! For each 2-D hidden weight of a block (`w_qkv [d, 3d]`, `w_o [d, d]`, `w_gate_up [d, 2i]`,
//! `w_down [i, d]`) the optimizer is not allowed to follow an arbitrary gradient. A rank-`r`
//! basis `P [r, rows]` with orthonormal rows is drawn once, and every step replaces the gradient
//! with its projection onto the span of those rows before anything reads it:
//!
//! ```text
//! g_proj[r, cols]    = P  · g[rows, cols]     (forward GEMM, m = r,    k = rows, n = cols)
//! g[rows, cols]      = Pᵀ · g_proj[r, cols]   (forward GEMM, m = rows, k = r,    n = cols)
//! ```
//!
//! The lift writes back over the gradient buffer, so clipping, AdamW and Muon all read the
//! projected tensor through the bind groups they already had: no node downstream needs a second
//! bind group, and the constraint composes with Muon for free (Muon orthogonalises the projected
//! gradient). The only state this adds is `P`, `Pᵀ`, the `[r, cols]` intermediate, and one pair
//! of bind groups per matrix.
//!
//! `P` is drawn from `crate::rng`, i.e. from the same seeded stream as the weights, but *after*
//! the model exists: a run with the same `--seed` and the same rank gets the same basis, and
//! two runs with different ranks start from identical weights, which is what makes an A/B of
//! this feature paired. It is orthogonalised on the host with two passes of modified
//! Gram-Schmidt, because a float32 draw loses orthogonality fast enough to matter at `rows`
//! in the hundreds.
//!
//! # What the constraint does and does not pin
//!
//! It pins the tensor the optimizer reads, exactly: `g = P Pᵀ g` after that pair of GEMMs, so
//! every weight column can only be pushed by a vector from one `r`-dimensional subspace of
//! `R^rows`. It does not make the *step* a vector from that subspace: AdamW divides the
//! first moment element by element by `sqrt(v̂)`, and that diagonal rescaling takes the update
//! out of the span again (see the test in `optim.rs`, which asserts the gradient property
//! because the update-level one is false for any non-uniform second moment).

use super::model::PolarisTransformer;
use super::{make_bind_group, make_uniform_buf, GemmUniforms, Parameter};
use crate::kernels::KernelRegistry;
use crate::vulkan::{GpuBuffer, VulkanEngine};
use wgpu::{BindGroup, CommandEncoder};

/// `[rank, rows]` with orthonormal rows, drawn from the shared stream and orthogonalised on the
/// host.
///
/// Two Gram-Schmidt passes: the first removes the projection onto every earlier row, the second
/// re-removes the components the first pass's own rounding reintroduced. A row that comes out
/// almost zero (it was numerically inside the span of the others) is drawn again rather than
/// normalised, because normalising it would amplify rounding into a direction the rank does not
/// have.
fn orthonormal_rows(rank: usize, rows: usize) -> Vec<f32> {
    let mut basis = vec![0.0f32; rank * rows];
    for i in 0..rank {
        loop {
            for j in 0..rows {
                let u1: f32 = crate::rng::next_f32().max(f32::EPSILON);
                let u2: f32 = crate::rng::next_f32();
                basis[i * rows + j] =
                    (-2.0 * u1.ln()).sqrt() * (std::f32::consts::TAU * u2).cos();
            }
            for _ in 0..2 {
                for k in 0..i {
                    let dot: f32 = (0..rows)
                        .map(|j| basis[i * rows + j] * basis[k * rows + j])
                        .sum();
                    for j in 0..rows {
                        basis[i * rows + j] -= dot * basis[k * rows + j];
                    }
                }
            }
            let norm = (0..rows)
                .map(|j| basis[i * rows + j] * basis[i * rows + j])
                .sum::<f32>()
                .sqrt();
            if norm > 1e-3 {
                for j in 0..rows {
                    basis[i * rows + j] /= norm;
                }
                break;
            }
        }
    }
    basis
}

/// One constrained matrix: its basis in both layouts, the `[rank, cols]` intermediate of the
/// projection, and the two pre-baked products that apply it to the matrix's own gradient.
pub struct SubspaceParam {
    pub rows: usize,
    pub cols: usize,
    pub rank: usize,
    /// `P [rank, rows]`, `Pᵀ [rows, rank]` and the `[rank, cols]` intermediate, in that order.
    /// Held for the allocator accounting: a bind group keeps the device resource alive, but not
    /// the `GpuBuffer` counter behind `vram_mb`, so letting these drop would under-report VRAM
    /// for as long as the bind groups exist.
    buffers: [GpuBuffer; 3],
    /// `P · g`: `m = rank`, `k = rows`
    to_subspace: BindGroup,
    /// `Pᵀ · g_proj`, written over the gradient: `m = rows`, `k = rank`
    from_subspace: BindGroup,
    /// Profiler labels, baked once so the hot path allocates nothing
    project_label: String,
    lift_label: String,
    /// Host copy of the basis, `[rank, rows]`. The span test reads it; the device reads the same
    /// numbers through `to_subspace`, so a release build carries neither the copy nor a reader.
    #[cfg(test)]
    basis_host: Vec<f32>,
}

impl SubspaceParam {
    /// `grad` is the gradient buffer of the matrix, `[rows, cols]` row-major, and is both the
    /// input of the projection and where the lift writes its result back.
    pub fn new(
        engine: &VulkanEngine,
        kernels: &KernelRegistry,
        label: &str,
        grad: &GpuBuffer,
        rows: usize,
        cols: usize,
        rank: usize,
    ) -> Self {
        assert!(rank > 0 && rank <= rows, "{label}: rank {rank} of a {rows}x{cols} matrix");
        assert_eq!(rows * cols, grad.elements, "{label}: gradient length does not match {rows}x{cols}");

        let basis = orthonormal_rows(rank, rows);
        let mut basis_t = vec![0.0f32; rows * rank];
        for i in 0..rank {
            for j in 0..rows {
                basis_t[j * rank + i] = basis[i * rows + j];
            }
        }

        let basis_buf = engine.create_buffer_init(&format!("{label}_basis"), &basis);
        let basis_t_buf = engine.create_buffer_init(&format!("{label}_basis_t"), &basis_t);
        let projected = engine.create_buffer(&format!("{label}_projected"), rank * cols);

        let to_subspace_u = make_uniform_buf(
            &engine.device,
            &format!("{label}_to_subspace_u"),
            &GemmUniforms { m: rank as u32, k: rows as u32, n: cols as u32, _pad: 0 },
        );
        let from_subspace_u = make_uniform_buf(
            &engine.device,
            &format!("{label}_from_subspace_u"),
            &GemmUniforms { m: rows as u32, k: rank as u32, n: cols as u32, _pad: 0 },
        );

        let to_subspace = make_bind_group(
            &engine.device,
            &kernels.gemm_forward_layout(rows, cols),
            &format!("{label}_to_subspace_bg"),
            &[&to_subspace_u, &basis_buf.buffer, &grad.buffer, &projected.buffer],
        );
        // The lift's output is the projection's input buffer, not the gradient: the two passes
        // are separate dispatches, so writing the gradient here cannot race the read above.
        let from_subspace = make_bind_group(
            &engine.device,
            &kernels.gemm_forward_layout(rank, cols),
            &format!("{label}_from_subspace_bg"),
            &[&from_subspace_u, &basis_t_buf.buffer, &projected.buffer, &grad.buffer],
        );

        Self {
            rows,
            cols,
            rank,
            buffers: [basis_buf, basis_t_buf, projected],
            to_subspace,
            from_subspace,
            project_label: format!("{label} Project"),
            lift_label: format!("{label} Lift"),
            #[cfg(test)]
            basis_host: basis,
        }
    }

    /// Bytes this matrix's basis and scratch occupy, as allocated.
    fn device_bytes(&self) -> u64 {
        self.buffers.iter().map(|b| b.size_bytes).sum()
    }

    /// The basis rows, `[rank, rows]`. Test-only: the device reads the same numbers through
    /// `to_subspace`, which is why a release build carries neither this copy nor a caller.
    #[cfg(test)]
    pub fn basis_host(&self) -> &[f32] {
        &self.basis_host
    }

    /// Records the projection of this matrix's gradient into `encoder`.
    pub fn apply(&self, kernels: &KernelRegistry, encoder: &mut CommandEncoder) {
        kernels.dispatch_gemm_forward(
            encoder,
            &self.project_label,
            &self.to_subspace,
            self.rank as u32,
            self.rows as u32,
            self.cols as u32,
        );
        kernels.dispatch_gemm_forward(
            encoder,
            &self.lift_label,
            &self.from_subspace,
            self.rows as u32,
            self.rank as u32,
            self.cols as u32,
        );
    }
}

/// The constraint of a whole model: one [`SubspaceParam`] per hidden matrix of every block, in
/// the order `params_with_decay` lists them (qkv, o, gate_up, down, layer by layer), so the
/// profiler rows and the trainer's parameter order agree.
pub struct SubspaceState {
    /// The rank every matrix got; 0 never reaches this struct, the feature is `None` instead.
    pub rank: usize,
    pub params: Vec<SubspaceParam>,
}

impl SubspaceState {
    /// Records every matrix's projection, in block order. Must run before the gradient norm is
    /// reduced, or clipping would scale a gradient that is not the one the optimizer steps on.
    pub fn apply(&self, kernels: &KernelRegistry, encoder: &mut CommandEncoder) {
        for p in &self.params {
            p.apply(kernels, encoder);
        }
    }

    /// Bytes of basis and scratch for the whole model, for the startup line.
    pub fn device_bytes(&self) -> u64 {
        self.params.iter().map(SubspaceParam::device_bytes).sum()
    }

    /// One constrained matrix, by build order. The span test in `optim.rs` reads the basis back
    /// through this; nothing on the training path does.
    #[cfg(test)]
    pub fn param(&self, index: usize) -> &SubspaceParam {
        &self.params[index]
    }
}

impl PolarisTransformer {
    /// Bake the subspace constraint for every hidden matrix of every block, and return the rank
    /// they got (0 keeps the feature off and allocates nothing).
    ///
    /// The rank is clamped to half of the narrowest row count among the four shapes: `P` must
    /// still be a proper subspace of the row space it lives in, and at `rank == rows` the
    /// projection is the identity and the model pays two GEMMs per matrix for no constraint.
    /// The basis is drawn here, after the weights, so the rank changes the subspace and not the
    /// initial weights: two runs that differ only in this value start from the same model.
    pub fn configure_subspace(
        &mut self,
        engine: &VulkanEngine,
        kernels: &KernelRegistry,
        requested: usize,
    ) -> usize {
        let d = self.config.hidden_dim;
        let inter = self.config.intermediate_dim;
        let rank = requested.min(d.min(inter) / 2);
        if rank == 0 {
            self.subspace = None;
            return 0;
        }

        // Same order as `params_with_decay`, and the same (rows, cols) as `build_muon` uses:
        // forward stores the weight row-major as [in, out].
        let mut params = Vec::with_capacity(4 * self.layers.len());
        for (l, layer) in self.layers.iter().enumerate() {
            let shapes: [(&str, &Parameter, usize, usize); 4] = [
                ("wqkv", &layer.w_qkv, d, 3 * d),
                ("wo", &layer.w_o, d, d),
                ("wgate_up", &layer.w_gate_up, d, 2 * inter),
                ("wdown", &layer.w_down, inter, d),
            ];
            for (name, param, rows, cols) in shapes {
                params.push(SubspaceParam::new(
                    engine,
                    kernels,
                    &format!("l{l}_{name}_subspace"),
                    &param.grad,
                    rows,
                    cols,
                    rank,
                ));
            }
        }

        self.subspace = Some(SubspaceState { rank, params });
        rank
    }
}
