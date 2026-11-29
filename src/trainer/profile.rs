use super::Trainer;
use std::time::Instant;
use wgpu::CommandEncoderDescriptor;

impl<'a> Trainer<'a> {
    /// Prints the per-pass GPU table and answers with `(pass sum in ms, pass count)`, so the
    /// wall-clock budget can be printed against the very step this table measured.
    ///
    /// The dispatch graph of one optimizer step is ~215 passes, one row per distinct label; the
    /// count line at the bottom is the total the budget divides the inter-pass time by.
    pub(crate) fn print_profile(&self, step: usize) -> (f64, usize) {
        let rows = self.kernels.read_profiler(self.engine);
        let total: f64 = rows.iter().map(|r| r.1).sum();
        let passes: usize = rows.iter().map(|r| r.2).sum();
        // The profiler is enabled for the whole step, so with --accum the timestamps cover every
        // micro-batch of the group. Label the sum, otherwise the totals of an accumulated step
        // read as a single forward+backward that suddenly got slower.
        let accum = self.args.accum.max(1);
        println!();
        if accum > 1 {
            println!("  ┌─── GPU PROFILE, step {step} (sum of pass times: {total:.2} ms over {passes} passes, {accum} micro-batches) ───");
        } else {
            println!("  ┌─── GPU PROFILE, step {step} (sum of pass times: {total:.2} ms over {passes} passes) ───");
        }
        for (label, ms, count) in rows.iter() {
            println!("  │ {label:<34} {ms:>8.2} ms  {:>5.1}%  x{count}", ms / total * 100.0);
        }
        // Every label of the step belongs to one of three stages, and a pass costs its own
        // boundary whatever it computes: the split says how much of the graph is optimizer
        // bookkeeping and how many boundaries the step's 79 ms is spread over.
        let (mut forward, mut backward, mut optimizer) = (0usize, 0usize, 0usize);
        for (label, _, count) in rows.iter() {
            if label.ends_with("Pass") {
                optimizer += count;
            } else if label.ends_with("Forward") {
                forward += count;
            } else {
                backward += count;
            }
        }
        println!(
            "  └─── {passes} passes: {forward} forward, {backward} backward, {optimizer} optimizer ───"
        );
        (total, passes)
    }

    /// Step-0 hardware diagnostic: PCIe, forward, GEMM-only, attention-only, full
    /// forward+backward and optimizer, each timed with a device wait.
    pub(crate) fn micro_profile(&mut self) {
            println!("  🔍 Running Hardware Micro-Profiler on RX 580...");
            let (inputs, targets) = self.dataloader.next_batch();
            
            // 1. PCIe upload
            let t0 = Instant::now();
            self.engine.write_u32_buffer(&self.model.input_buf, &inputs);
            self.engine.write_u32_buffer(&self.model.target_buf, &targets);
            let pcie_ms = t0.elapsed().as_secs_f64() * 1000.0;

            // 2. Forward-Only GPU
            let t0 = Instant::now();
            let mut enc_fwd = self.engine.device.create_command_encoder(&CommandEncoderDescriptor {
                label: Some("Profile Forward"),
            });
            self.model.forward_only(self.kernels, &mut enc_fwd);
            self.engine.queue.submit(std::iter::once(enc_fwd.finish()));
            self.engine.device.poll(wgpu::Maintain::Wait);
            let fwd_gpu_ms = t0.elapsed().as_secs_f64() * 1000.0;

            // 2a. Time only 6 layers of GEMM Forward:
            let t0 = Instant::now();
            let mut enc_gemm = self.engine.device.create_command_encoder(&CommandEncoderDescriptor { label: None });
            let b_s = (self.model.batch_size * self.model.config.seq_len) as u32;
            let d = self.model.config.hidden_dim as u32;
            let inter = self.model.config.intermediate_dim as u32;
            for l in 0..self.model.config.num_layers {
                // The first pass of the block: the timing is about the GEMM shapes, which every
                // pass of a loop shares.
                let bg = &self.model.layer_bind_groups[l][0].block;
                self.kernels.dispatch_gemm_forward(&mut enc_gemm, "QKV", &bg.qkv_fwd, b_s, d, 3 * d);
                self.kernels.dispatch_gemm_forward(&mut enc_gemm, "Out", &bg.out_fwd, b_s, d, d);
                self.kernels.dispatch_gemm_forward(&mut enc_gemm, "GateUp", &bg.gate_up_fwd, b_s, d, 2 * inter);
                self.kernels.dispatch_gemm_forward(&mut enc_gemm, "Down", &bg.down_fwd, b_s, inter, d);
            }
            self.engine.queue.submit(std::iter::once(enc_gemm.finish()));
            self.engine.device.poll(wgpu::Maintain::Wait);
            let gemm_fwd_ms = t0.elapsed().as_secs_f64() * 1000.0;

            // 2b. Time only 6 layers of Attention Forward:
            let t0 = Instant::now();
            let mut enc_attn = self.engine.device.create_command_encoder(&CommandEncoderDescriptor { label: None });
            let seq = self.model.config.seq_len as u32;
            for l in 0..self.model.config.num_layers {
                let bg = &self.model.layer_bind_groups[l][0].block;
                self.kernels.dispatch_prebaked(&mut enc_attn, "Attn", self.kernels.attn_forward_pipeline_for(self.model.config.head_dim), &bg.attn_fwd, (seq.div_ceil(64), (self.model.batch_size * self.model.config.num_heads) as u32, 1));
            }
            self.engine.queue.submit(std::iter::once(enc_attn.finish()));
            self.engine.device.poll(wgpu::Maintain::Wait);
            let attn_fwd_ms = t0.elapsed().as_secs_f64() * 1000.0;

            // 3. Full Forward+Backward GPU
            let t0 = Instant::now();
            let mut enc_fb = self.engine.device.create_command_encoder(&CommandEncoderDescriptor {
                label: Some("Profile Forward Backward"),
            });
            self.model.forward_backward(self.kernels, &mut enc_fb);
            self.engine.queue.submit(std::iter::once(enc_fb.finish()));
            self.engine.device.poll(wgpu::Maintain::Wait);
            let fb_gpu_ms = t0.elapsed().as_secs_f64() * 1000.0;
            let bwd_gpu_ms = fb_gpu_ms - fwd_gpu_ms;

            // 4. Optimizer GPU
            let t0 = Instant::now();
            let mut enc_opt = self.engine.device.create_command_encoder(&CommandEncoderDescriptor {
                label: Some("Profile Optimizer"),
            });
            self.model.step_optimizer(self.engine, self.kernels, &mut enc_opt, 1e-4, 0.01, self.args.max_grad_norm, self.args.muon_lr.map(|_| 1e-4), 1);
            self.engine.queue.submit(std::iter::once(enc_opt.finish()));
            self.engine.device.poll(wgpu::Maintain::Wait);
            let opt_gpu_ms = t0.elapsed().as_secs_f64() * 1000.0;

            println!("  ┌─── 🔬 STEP TIME BREAKDOWN (Batch: {}) ──────────────────────────", self.args.batch_size);
            println!("  │ • PCIe Batch Upload  : {:>7.2} ms", pcie_ms);
            println!("  │ • Forward Pass GPU   : {:>7.2} ms (GEMMs: {:>5.2} ms | Attn: {:>5.2} ms)", fwd_gpu_ms, gemm_fwd_ms, attn_fwd_ms);
            println!("  │ • Backward Pass GPU  : {:>7.2} ms", bwd_gpu_ms);
            println!("  │ • AdamW Optimizer GPU: {:>7.2} ms", opt_gpu_ms);
            // Everything above is one micro-batch: --accum runs the same work N times before the
            // single optimizer step, so the group's GPU time is that many times the total below.
            let accum = self.args.accum.max(1);
            if accum > 1 {
                println!(
                    "  │ • Total GPU Step     : {:>7.2} ms x{} micro-batches (optimizer runs once)",
                    pcie_ms + fb_gpu_ms + opt_gpu_ms,
                    accum
                );
            } else {
                println!("  │ • Total GPU Step     : {:>7.2} ms", pcie_ms + fb_gpu_ms + opt_gpu_ms);
            }
            println!("  └─────────────────────────────────────────────────────────────");
    }
}
