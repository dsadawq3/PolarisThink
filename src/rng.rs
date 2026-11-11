//! Deterministic, seedable RNG shared by every random draw in the process.
//!
//! Weight init and batch sampling both pull from this stream, so two runs started with
//! the same `--seed` see the same initial weights and the same batch order. That is what
//! makes an A/B comparison paired instead of two independent samples, which is the whole
//! difference between resolving a 0.5% loss difference and drowning in seed noise.
//!
//! xorshift64* with a thread-local state: no global lock, no borrow held across a call.

use std::cell::Cell;

thread_local! {
    static STATE: Cell<u64> = const { Cell::new(0x853c49e6748fea9b) };
}

/// Reseed the stream. Any non-zero derivation works; zero would freeze xorshift.
pub fn seed(seed: u64) {
    let mixed = seed
        .wrapping_mul(0x9E37_79B9_7F4A_7C15)
        .rotate_left(31)
        .wrapping_add(0xD1B5_4A32_D192_ED03);
    STATE.with(|c| c.set(mixed | 1));
}

pub fn next_u64() -> u64 {
    STATE.with(|c| {
        let mut x = c.get();
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        c.set(x);
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    })
}

/// Uniform in [0, 1).
pub fn next_f32() -> f32 {
    (next_u64() >> 40) as f32 / (1u64 << 24) as f32
}

/// Uniform in [0, n). Returns 0 for an empty range.
pub fn next_below(n: usize) -> usize {
    if n == 0 {
        0
    } else {
        (next_u64() % n as u64) as usize
    }
}
