//! Weight formats as plugins: one file per format, nothing else to edit.
//!
//! The rule this module exists for: adding `Q4_K` must be *one new file plus one line in the
//! registry*, not a pass over the kernels. A format knows two things and nothing else — how to
//! turn its bytes into `f32` on the host, and what WGSL text does the same on the device.
//!
//! # The device side contract
//!
//! `wgsl_dequant()` returns the body of a function with this exact signature:
//!
//! ```wgsl
//! fn dq_<name>(byte_off: u32) -> array<f32, BLOCK> { ... }
//! ```
//!
//! `byte_off` is where the block starts, in **bytes** from the start of the weight buffer. The
//! function may call two helpers that every matvec kernel provides:
//!
//! - `b32(byte_off + i) -> u32` — the 32-bit word at that byte offset (little-endian, the word
//!   may start before or after `byte_off`; the helper does the shift and the second read),
//! - `h16(byte_off + i) -> f32` — the IEEE half at that byte offset, widened to f32.
//!
//! Byte addressing is what makes Q4_0 fit at all: its block is 18 bytes, so a `array<u32>` view
//! would misalign every second block. A format that happens to be word-aligned is free to use
//! `b32` for everything.

use std::fmt::Debug;

/// One quantised (or plain) weight format.
pub trait WeightFormat: Debug + Send + Sync {
    /// Stable name; also the WGSL suffix in `dq_<name>`.
    fn name(&self) -> &'static str;
    /// The ggml type id stored in the GGUF tensor table.
    fn ggml_type(&self) -> u32;
    /// Weights per block (`1` for unquantised formats).
    fn block_elems(&self) -> usize;
    /// Bytes per block (`4` for f32, `18` for q4_0, ...).
    fn block_bytes(&self) -> usize;
    /// Dequantise `raw` into `out`. `raw.len()` must be a whole number of blocks and
    /// `out.len()` must be `raw.len() / block_bytes * block_elems`; the implementation asserts
    /// both rather than guessing, because a silent short read produces plausible-looking noise.
    fn dequant_host(&self, raw: &[u8], out: &mut [f32]);
    /// WGSL body of `fn dq_<name>(byte_off: u32) -> array<f32, BLOCK>`; see the module docs.
    fn wgsl_dequant(&self) -> &'static str;

    /// `wgsl_dequant` with `BLOCK` substituted: the substring `BLOCK` is replaced by the block
    /// element count, so a format does not repeat its own constant in two places.
    fn wgsl_specialised(&self) -> String {
        self.wgsl_dequant()
            .replace("BLOCK", &self.block_elems().to_string())
    }
}

/// Every format this build can read. Registering one is adding it here.
pub static FORMATS: &[&dyn WeightFormat] = &[];

/// The format for a GGUF type id, or `None` when this build cannot read it. The error the caller
/// prints must name the id: "unknown type 12" is a bug report, "cannot read this model" is not.
pub fn by_ggml_type(ggml_type: u32) -> Option<&'static dyn WeightFormat> {
    FORMATS.iter().copied().find(|f| f.ggml_type() == ggml_type)
}

/// The format by name, for tests and for `--format` overrides.
pub fn by_name(name: &str) -> Option<&'static dyn WeightFormat> {
    FORMATS.iter().copied().find(|f| f.name() == name)
}
