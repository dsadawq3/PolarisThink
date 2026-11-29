//! Inference session: KV cache, prefill, one-token decode and sampling.
//!
//! The cache is indexed by absolute position, so a full window slides instead of being thrown
//! away and re-prefilled: that is the difference between 8 ms and 113 ms per generated token
//! measured in the training engine's decoder.

// The session lands here.
