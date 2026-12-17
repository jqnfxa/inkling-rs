//! CPU kernels of the engine: the products of the routed experts that the GPU's cache does not hold. Each is a safe
//! kernel of kernite's: kernite proves at compile time that it reaches only inside the slices it is given, and the
//! kernel checks, each time it is called, that the CPU has AVX2, FMA and F16C, and panics where it has not.
//!
//! The experts' products follow `ik_model::numerics` bit for bit: a token's activations are quantized as the
//! checkpoint's training quantized them, by [`quantize`], and a product of a row and a token is the sum of its blocks'
//! terms, exact or in a fixed order. A matrix is laid out once, when it is loaded, 8 rows at a time, so that a product
//! reads each block of the 8 rows once and gives the 8 rows' sums at once; [`nvfp4`] and [`mxfp8`] say how each
//! format's block is kept, and how a token's quantized activations are.
//!
//! [`Experts`] are a layer's experts at one NUMA node, which has a part of each expert's pairs of gate and up rows and
//! a part of its rows of down: [`Experts::up`] gives the activations of the node's pairs, and [`Experts::down`], of all
//! the nodes' activations, the node's rows of each pick's output.

mod dense;
mod experts;
pub mod far;
pub mod mxfp8;
pub mod nvfp4;
pub mod quantize;
mod situ;

pub use dense::Matrix;
pub use experts::{Experts, Room, Source};
pub use situ::situ;

/// The format of a layer's experts, as the checkpoint has them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Format {
    /// E2M1 codes, an E4M3 scale for each 16, and a factor for each expert.
    Nvfp4,
    /// E4M3 codes and a UE8M0 scale for each 32.
    Mxfp8,
}

impl Format {
    /// The bytes of the checkpoint's codes and scales of a row of `k` values.
    pub fn row(self, k: usize) -> [usize; 2] {
        match self {
            Format::Nvfp4 => [k / 2, k / 16],
            Format::Mxfp8 => [k, k / 32],
        }
    }

    /// The values of a block, which a scale is of.
    pub fn block(self) -> usize {
        match self {
            Format::Nvfp4 => 16,
            Format::Mxfp8 => 32,
        }
    }

    /// The bytes of 8 rows of `k` values in the layout.
    pub fn laid(self, k: usize) -> usize {
        match self {
            Format::Nvfp4 => k / 16 * nvfp4::LAID,
            Format::Mxfp8 => k / 32 * mxfp8::LAID,
        }
    }

    /// The bytes of a token's `k` activations, quantized, in the layout.
    pub fn input(self, k: usize) -> usize {
        match self {
            Format::Nvfp4 => k / 16 * nvfp4::INPUT,
            Format::Mxfp8 => k / 32 * mxfp8::INPUT,
        }
    }

    /// Rows of `k` values, 8 at a time, in the layout, into `out`, of [`Format::laid`] bytes each 8, from the
    /// checkpoint's codes and scales of them: `k` a multiple of 64 of NVFP4, of 128 of MXFP8.
    pub fn lay(self, codes: &[u8], scales: &[u8], k: usize, out: &mut [u8]) {
        match self {
            Format::Nvfp4 => nvfp4::lay(codes, scales, k, out),
            Format::Mxfp8 => mxfp8::lay(codes, scales, k, out),
        }
    }

    /// The global scale of a token's activations `x`, as `ik_model::numerics` gives it, of NVFP4; 1 of MXFP8.
    pub fn global(self, x: &[f32]) -> f32 {
        match self {
            Format::Nvfp4 => quantize::global(x),
            Format::Mxfp8 => 1.0,
        }
    }

    /// Whole blocks of a token's activations `x`, of global scale `g`, of [`Format::global`] of all of them, quantized
    /// as `ik_model::numerics` quantizes them, in the layout, into `out`, of [`Format::input`] bytes.
    pub fn quantize(self, x: &[f32], g: f32, out: &mut [u8]) {
        match self {
            Format::Nvfp4 => quantize::nvfp4(x, g, out),
            Format::Mxfp8 => quantize::mxfp8(x, out),
        }
    }

    /// The products of rows in the layout, `w`, and `np` tokens, 1, 2 or 4, quantized, as [`interleave`] puts them in
    /// `x`, into `y` `[rows / 8][np][8]`, as `ik_model::numerics` gives them: of NVFP4, of the tokens' `scales`, each
    /// its global scale times the factor; as many rows as `y` has room for, while `w` has them.
    pub fn rows(self, w: &[u8], x: &[u8], y: &mut [f32], np: usize, scales: &[f32]) {
        match self {
            Format::Nvfp4 => {
                assert!(scales.len() == np, "{} scales of {np} tokens", scales.len());
                // Of as many rows at a time as 256 sums are: the sums wait on the stack.
                let mut sums = [0i64; 256];
                let laid = x.len() / (np * nvfp4::INPUT) * nvfp4::LAID;
                for (i, y) in y.chunks_mut(256).enumerate() {
                    let sums = &mut sums[..y.len()];
                    nvfp4::rows(&w[(i * 256 / (8 * np) * laid).min(w.len())..], x, sums, np);
                    for (k, (y, &sum)) in y.iter_mut().zip(sums.iter()).enumerate() {
                        *y = nvfp4::value(sum, scales[k / 8 % np]);
                    }
                }
            }
            Format::Mxfp8 => mxfp8::rows(w, x, y, np),
        }
    }
}

/// The activations of `tokens.len()` tokens, 1, 2 or 4, each in its format's layout of blocks of `block` bytes, as a
/// product of them all takes them, into `out`: block `b` of token `t` at `(b np + t) block`.
pub fn interleave(tokens: &[&[u8]], block: usize, out: &mut [u8]) {
    let np = tokens.len();
    assert!(matches!(np, 1 | 2 | 4) && tokens.iter().all(|t| t.len() * np == out.len()), "{np} tokens");
    for (t, x) in tokens.iter().enumerate() {
        for (b, x) in x.chunks_exact(block).enumerate() {
            out[(b * np + t) * block..][..block].copy_from_slice(x);
        }
    }
}

#[cfg(test)]
mod tests {
    /// Bytes from a seed, the same on every machine: xorshift64*.
    pub(crate) fn bytes(seed: u64, n: usize) -> Vec<u8> {
        let mut s = seed;
        (0..n)
            .map(|_| {
                s ^= s >> 12;
                s ^= s << 25;
                s ^= s >> 27;
                (s.wrapping_mul(0x2545_f491_4f6c_dd1d) >> 56) as u8
            })
            .collect()
    }

    /// Floats in -2 to 2 from a seed.
    pub(crate) fn floats(seed: u64, n: usize) -> Vec<f32> {
        bytes(seed, n).iter().map(|&b| f32::from(b) / 64.0 - 2.0).collect()
    }
}
