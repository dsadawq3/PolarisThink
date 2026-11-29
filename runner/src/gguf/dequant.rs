//! Tensor types, block sizes and dequantisation.
//!
//! All integers little-endian. `d` (scale) and `m` (minimum) are fp16. `QK` = 32 weights per
//! block, the legacy ggml quantisation block size.
//!
//! | type | code | bytes per block | layout | weight |
//! |------|------|-----------------|--------|--------|
//! | F32  | 0 | 4 | one f32 | as stored |
//! | F16  | 1 | 2 | one fp16 | half -> f32 |
//! | Q4_0 | 2 | 18 | `d`(2) `qs`(16) | `d * (nibble - 8)` |
//! | Q4_1 | 3 | 20 | `d`(2) `m`(2) `qs`(16) | `d * nibble + m` |
//! | Q5_0 | 6 | 22 | `d`(2) `qh`(4) `qs`(16) | `d * ((nibble \| highbit<<4) - 16)` |
//! | Q5_1 | 7 | 24 | `d`(2) `m`(2) `qh`(4) `qs`(16) | `d * (nibble \| highbit<<4) + m` |
//! | Q8_0 | 8 | 34 | `d`(2) `qs`(32 x int8) | `d * q` |
//!
//! Nibble order inside `qs` (16 bytes): byte `j` carries weight `j` in its **low** nibble and
//! weight `j + 16` in its **high** nibble. The fifth bit of Q5 comes from the 32-bit `qh` word:
//! bit `j` is the high bit of weight `j`, bit `j + 16` the high bit of weight `j + 16`, and the
//! result is `(nibble | bit << 4)`. Getting either order wrong still yields finite numbers and
//! garbage text, so the tests pin hand-computed values per position.
//!
//! Types the file may contain but this reader does not implement (the k-quants 10..=15, IQ*,
//! BF16, ...) are rejected by code at parse time with the number in the message rather than
//! being guessed at.

use anyhow::{anyhow, bail, Result};

/// The ggml tensor types this reader can dequantise.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum GgmlType {
    F32,
    F16,
    Q4_0,
    Q4_1,
    Q5_0,
    Q5_1,
    Q8_0,
}

impl GgmlType {
    pub fn from_code(code: u32) -> Result<Self> {
        Ok(match code {
            0 => GgmlType::F32,
            1 => GgmlType::F16,
            2 => GgmlType::Q4_0,
            3 => GgmlType::Q4_1,
            6 => GgmlType::Q5_0,
            7 => GgmlType::Q5_1,
            8 => GgmlType::Q8_0,
            other => bail!(
                "unknown ggml tensor type {other}: this reader implements F32 (0), F16 (1), \
                 Q4_0 (2), Q4_1 (3), Q5_0 (6), Q5_1 (7) and Q8_0 (8)"
            ),
        })
    }

    pub fn code(self) -> u32 {
        match self {
            GgmlType::F32 => 0,
            GgmlType::F16 => 1,
            GgmlType::Q4_0 => 2,
            GgmlType::Q4_1 => 3,
            GgmlType::Q5_0 => 6,
            GgmlType::Q5_1 => 7,
            GgmlType::Q8_0 => 8,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            GgmlType::F32 => "F32",
            GgmlType::F16 => "F16",
            GgmlType::Q4_0 => "Q4_0",
            GgmlType::Q4_1 => "Q4_1",
            GgmlType::Q5_0 => "Q5_0",
            GgmlType::Q5_1 => "Q5_1",
            GgmlType::Q8_0 => "Q8_0",
        }
    }

    /// Weights per block (1 for the unquantised types).
    pub fn block_len(self) -> u64 {
        match self {
            GgmlType::F32 | GgmlType::F16 => 1,
            GgmlType::Q4_0 | GgmlType::Q4_1 | GgmlType::Q5_0 | GgmlType::Q5_1 | GgmlType::Q8_0 => 32,
        }
    }

    /// Bytes per block, from the table above.
    pub fn type_size(self) -> u64 {
        match self {
            GgmlType::F32 => 4,
            GgmlType::F16 => 2,
            GgmlType::Q4_0 => 18,
            GgmlType::Q4_1 => 20,
            GgmlType::Q5_0 => 22,
            GgmlType::Q5_1 => 24,
            GgmlType::Q8_0 => 34,
        }
    }

    /// Bytes a tensor of `n_elements` weights occupies on disk.
    pub fn byte_size(self, n_elements: u64) -> Result<u64> {
        let block_len = self.block_len();
        if n_elements % block_len != 0 {
            bail!(
                "{} tensor of {n_elements} elements is not a multiple of the block size {block_len}",
                self.name()
            );
        }
        (n_elements / block_len)
            .checked_mul(self.type_size())
            .ok_or_else(|| anyhow!("{} tensor of {n_elements} elements overflows u64 bytes", self.name()))
    }

    /// Whether the weights need dequantisation (everything except F32).
    pub fn is_quantised(self) -> bool {
        !matches!(self, GgmlType::F32 | GgmlType::F16)
    }
}

/// IEEE 754 binary16 -> binary32, including subnormals, infinities and NaN.
pub fn f16_to_f32(h: u16) -> f32 {
    let sign = ((h as u32) & 0x8000) << 16;
    let exponent = (h as u32 >> 10) & 0x1F;
    let mantissa = (h as u32) & 0x3FF;

    let bits = if exponent == 0 {
        if mantissa == 0 {
            sign // +0.0 / -0.0
        } else {
            // Subnormal half: value = mantissa * 2^-24. Normalise the mantissa into the f32 range.
            let mut m = mantissa;
            let mut e: i32 = 127 - 15 + 1;
            while (m & 0x400) == 0 {
                m <<= 1;
                e -= 1;
            }
            sign | ((e as u32) << 23) | ((m & 0x3FF) << 13)
        }
    } else if exponent == 0x1F {
        // Infinity (mantissa 0) or NaN: keep the mantissa so a NaN payload stays a NaN.
        sign | 0x7F80_0000 | (mantissa << 13)
    } else {
        sign | ((exponent + 127 - 15) << 23) | (mantissa << 13)
    };

    f32::from_bits(bits)
}

/// Dequantise `bytes` (exactly the tensor's byte range) into `n_elements` f32 weights.
pub fn dequantise(ty: GgmlType, bytes: &[u8], n_elements: u64) -> Result<Vec<f32>> {
    let expected = ty.byte_size(n_elements)?;
    if bytes.len() as u64 != expected {
        bail!(
            "{} tensor of {n_elements} elements needs {expected} bytes, got {}",
            ty.name(),
            bytes.len()
        );
    }

    match ty {
        GgmlType::F32 => Ok(dequantise_f32(bytes, n_elements)?),
        GgmlType::F16 => Ok(dequantise_f16(bytes, n_elements)?),
        GgmlType::Q4_0 => Ok(dequantise_q4_0(bytes)),
        GgmlType::Q4_1 => Ok(dequantise_q4_1(bytes)),
        GgmlType::Q5_0 => Ok(dequantise_q5_0(bytes)),
        GgmlType::Q5_1 => Ok(dequantise_q5_1(bytes)),
        GgmlType::Q8_0 => Ok(dequantise_q8_0(bytes)),
    }
}

fn vec_for(n_elements: u64) -> Result<Vec<f32>> {
    let n = usize::try_from(n_elements)
        .map_err(|_| anyhow!("{n_elements} elements do not fit in the address space"))?;
    let mut out = Vec::new();
    out.try_reserve_exact(n)
        .map_err(|e| anyhow!("cannot allocate {n} f32 values for dequantisation: {e}"))?;
    Ok(out)
}

fn dequantise_f32(bytes: &[u8], n_elements: u64) -> Result<Vec<f32>> {
    let mut out = vec_for(n_elements)?;
    for chunk in bytes.chunks_exact(4) {
        out.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
    }
    Ok(out)
}

fn dequantise_f16(bytes: &[u8], n_elements: u64) -> Result<Vec<f32>> {
    let mut out = vec_for(n_elements)?;
    for chunk in bytes.chunks_exact(2) {
        out.push(f16_to_f32(u16::from_le_bytes([chunk[0], chunk[1]])));
    }
    Ok(out)
}

#[inline]
fn half_at(block: &[u8], at: usize) -> f32 {
    f16_to_f32(u16::from_le_bytes([block[at], block[at + 1]]))
}

#[inline]
fn word_at(block: &[u8], at: usize) -> u32 {
    u32::from_le_bytes([block[at], block[at + 1], block[at + 2], block[at + 3]])
}

fn dequantise_q4_0(bytes: &[u8]) -> Vec<f32> {
    let mut out = Vec::with_capacity(bytes.len() / 18 * 32);
    for block in bytes.chunks_exact(18) {
        let d = half_at(block, 0);
        let qs = &block[2..18];
        for &q in qs {
            out.push(d * ((q & 0x0F) as f32 - 8.0));
        }
        for &q in qs {
            out.push(d * ((q >> 4) as f32 - 8.0));
        }
    }
    out
}

fn dequantise_q4_1(bytes: &[u8]) -> Vec<f32> {
    let mut out = Vec::with_capacity(bytes.len() / 20 * 32);
    for block in bytes.chunks_exact(20) {
        let d = half_at(block, 0);
        let m = half_at(block, 2);
        let qs = &block[4..20];
        for &q in qs {
            out.push(d * (q & 0x0F) as f32 + m);
        }
        for &q in qs {
            out.push(d * (q >> 4) as f32 + m);
        }
    }
    out
}

fn dequantise_q5_0(bytes: &[u8]) -> Vec<f32> {
    let mut out = Vec::with_capacity(bytes.len() / 22 * 32);
    for block in bytes.chunks_exact(22) {
        let d = half_at(block, 0);
        let qh = word_at(block, 2);
        let qs = &block[6..22];
        for (j, &q) in qs.iter().enumerate() {
            let high = ((qh >> j) & 1) as u8;
            out.push(d * (((q & 0x0F) | (high << 4)) as f32 - 16.0));
        }
        for (j, &q) in qs.iter().enumerate() {
            let high = ((qh >> (j + 16)) & 1) as u8;
            out.push(d * (((q >> 4) | (high << 4)) as f32 - 16.0));
        }
    }
    out
}

fn dequantise_q5_1(bytes: &[u8]) -> Vec<f32> {
    let mut out = Vec::with_capacity(bytes.len() / 24 * 32);
    for block in bytes.chunks_exact(24) {
        let d = half_at(block, 0);
        let m = half_at(block, 2);
        let qh = word_at(block, 4);
        let qs = &block[8..24];
        for (j, &q) in qs.iter().enumerate() {
            let high = ((qh >> j) & 1) as u8;
            out.push(d * ((q & 0x0F) | (high << 4)) as f32 + m);
        }
        for (j, &q) in qs.iter().enumerate() {
            let high = ((qh >> (j + 16)) & 1) as u8;
            out.push(d * ((q >> 4) | (high << 4)) as f32 + m);
        }
    }
    out
}

fn dequantise_q8_0(bytes: &[u8]) -> Vec<f32> {
    let mut out = Vec::with_capacity(bytes.len() / 34 * 32);
    for block in bytes.chunks_exact(34) {
        let d = half_at(block, 0);
        for &q in &block[2..34] {
            out.push(d * (q as i8) as f32);
        }
    }
    out
}
