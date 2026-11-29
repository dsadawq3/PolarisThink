use super::Trainer;

impl<'a> Trainer<'a> {
    /// Muon learning rate following the same schedule as the AdamW one
    pub(crate) fn muon_lr(&self, adam_lr: f32) -> Option<f32> {
        self.args.muon_lr.map(|m| m * adam_lr / self.args.lr_max)
    }

    /// Warmup-Stable-Decay: linear warmup, flat lr_max, then a linear cooldown to lr_min
    /// over the last COOLDOWN_FRACTION of training. Beats cosine at a fixed step budget.
    pub(crate) fn get_lr(&self, step: usize) -> f32 {
        self.scheduled_lr(step) * self.loop_lr_multiplier()
    }

    /// `[optim] loop_lr_scale` applied to a looped model, `1.0` (exactly) to a dense one: the
    /// multiplier is gated by the model, not by the value, so a dense arm never inherits a scale
    /// it did not ask for even when its config carries the key.
    pub(crate) fn loop_lr_multiplier(&self) -> f32 {
        if self.model.config.loop_spec().enabled() {
            self.args.loop_lr_scale
        } else {
            1.0
        }
    }

    fn scheduled_lr(&self, step: usize) -> f32 {
        const COOLDOWN_FRACTION: f32 = 0.3;
        let cooldown_start = ((1.0 - COOLDOWN_FRACTION) * self.args.max_steps as f32) as usize;
        if step < self.args.warmup_steps {
            self.args.lr_max * (step as f32 / self.args.warmup_steps.max(1) as f32)
        } else if step < cooldown_start {
            self.args.lr_max
        } else {
            let progress = (step - cooldown_start) as f32
                / (self.args.max_steps - cooldown_start).max(1) as f32;
            self.args.lr_max + (self.args.lr_min - self.args.lr_max) * progress
        }
    }
}
