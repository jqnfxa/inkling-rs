//! GPU kernels of the engine. Each is a safe kernel of kernite's: kernite proves at compile time that its threads reach
//! only the memory their launch lends them, and that no thread writes what another reaches; the launch checks what the
//! proof leaves to it before any thread runs.
//!
//! The experts' products are what the tensor cores of `sm_120`'s family give in NVFP4 and MXFP8, which the nodes give
//! too, bit for bit (`ik_model::numerics`). Built with the feature `ampere`, for the GPUs from `sm_80` on, whose tensor
//! cores have neither format, the crate's kernels give the same bits by whole numbers, as [`cores`] says.

/// What the tensor cores of the GPUs that the kernels are built for multiply.
#[cfg(not(feature = "ampere"))]
#[kernite_macros::consts]
pub mod cores {
    /// Whether they multiply FP4 and FP8 with a scale of each block.
    pub const SCALED: bool = true;
}

/// What the tensor cores of the GPUs that the kernels are built for multiply.
#[cfg(feature = "ampere")]
#[kernite_macros::consts]
pub mod cores {
    /// Whether they multiply FP4 and FP8 with a scale of each block.
    pub const SCALED: bool = false;
}

pub mod attention;
pub mod coarse;
pub mod dense;
pub mod draft;
pub mod experts;
pub mod packed;
pub mod prefill;
pub mod sample;
pub mod vector;
pub mod vision;
