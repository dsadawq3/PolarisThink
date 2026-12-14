# Withdrawn (no registry change is needed)

This file previously carried a patch to `every_attention_template_carries_the_head_width` for a
four-lanes-per-row rewrite of `src/kernels/attention.rs` that changed the row and tile shapes.

That rewrite was measured and rejected (`bench/attn-report.md`, "Rejected and deleted"), and the
code is out of the tree. The shipped change is five `const TILE` values in `src/kernels/attention.rs`
plus one comment per staging loop — no entry point, pipeline, bind group, layout, grid or template
shape changed. `every_attention_template_carries_the_head_width` passes unmodified, together with
the rest of the attention tests (`bench/attn-tests.log`).

Nothing to apply here.
