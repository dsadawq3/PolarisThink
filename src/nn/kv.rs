//! The key/value cache of incremental decoding.
//!
//! One K and one V buffer per block, laid out `[num_heads][capacity][head_dim]`, f32. The
//! layout is head-major so a single head's history is contiguous: the decode attention kernel
//! hands one head to one lane and walks `0 ..= pos` without ever touching another head's rows,
//! which is what keeps its key order identical to the batched causal kernel's.
//!
//! The cache is written by `KV_APPEND_WGSL` and read by `CAUSAL_ATTN_DECODE_WGSL`; nothing on
//! the host moves data. `len()` is the number of positions written so far, `clear()` only resets
//! that counter on the host: position `p` is read only after it was written in the same run, so
//! the stale bytes behind it are never visible.
//!
//! `capacity` is the model's `seq_len`: the checkpoints have no position embeddings trained
//! beyond it, and RoPE at position `seq_len` would be reading angles the model never saw.

use crate::vulkan::{GpuBuffer, VulkanEngine};

pub struct KvCache {
    k: Vec<GpuBuffer>,
    v: Vec<GpuBuffer>,
    num_heads: usize,
    head_dim: usize,
    capacity: usize,
    len: usize,
}

impl KvCache {
    /// Allocate one K and one V buffer per layer, `num_heads * capacity * head_dim` floats each.
    pub fn new(
        engine: &VulkanEngine,
        num_layers: usize,
        num_heads: usize,
        head_dim: usize,
        capacity: usize,
    ) -> Self {
        let elements = num_heads * capacity * head_dim;
        let mut k = Vec::with_capacity(num_layers);
        let mut v = Vec::with_capacity(num_layers);
        for l in 0..num_layers {
            k.push(engine.create_buffer(&format!("kv_k_layer{}", l), elements));
            v.push(engine.create_buffer(&format!("kv_v_layer{}", l), elements));
        }
        Self {
            k,
            v,
            num_heads,
            head_dim,
            capacity,
            len: 0,
        }
    }

    /// Positions the cache can hold before the context has to slide.
    pub fn capacity(&self) -> usize {
        self.capacity
    }

    /// Positions written so far; position `len - 1` is the last token the decoder consumed.
    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    pub fn num_heads(&self) -> usize {
        self.num_heads
    }

    pub fn head_dim(&self) -> usize {
        self.head_dim
    }

    pub fn num_layers(&self) -> usize {
        self.k.len()
    }

    /// Drop every cached position. The device buffers are left alone: the next append overwrites
    /// from position 0 and the attention kernel never reads past the position it was given.
    pub fn clear(&mut self) {
        self.len = 0;
    }

    /// Record that `pos` was just appended, after the append dispatch was encoded.
    pub fn advance(&mut self, pos: usize) {
        debug_assert_eq!(pos, self.len, "KV cache positions must be appended in order");
        debug_assert!(pos < self.capacity, "KV cache position {pos} past capacity {}", self.capacity);
        self.len = pos + 1;
    }

    pub(crate) fn k(&self, layer: usize) -> &GpuBuffer {
        &self.k[layer]
    }

    pub(crate) fn v(&self, layer: usize) -> &GpuBuffer {
        &self.v[layer]
    }
}
