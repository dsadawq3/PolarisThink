//! Device layer: adapter, buffers, dispatch helpers and the WGSL kernel set.
//!
//! Same hardware rules as the trainer (wave64, LDS tiling, no fp16 ALU on this card), but a
//! separate implementation: inference reads weights in their stored quantised form and never
//! needs a backward pass, so the kernels and the layouts are different.

// The wgpu engine lands here.
