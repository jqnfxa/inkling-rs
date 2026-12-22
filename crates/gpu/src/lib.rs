//! GPU kernels of the engine. Each is a safe kernel of kernite's: kernite proves at compile time that its threads reach
//! only the memory their launch lends them, and that no thread writes what another reaches; the launch checks what the
//! proof leaves to it before any thread runs.
//!
//! The crate is built for the family of `sm_120`, by the feature `blackwell`, the default: the experts' products are what
//! its tensor cores give in NVFP4 and MXFP8, which the nodes give too, bit for bit (`ik_model::numerics`). Ampere's GPUs
//! have neither format, and no kernels here give those bits by arithmetic, so the feature `ampere` is refused.

#[cfg(feature = "ampere")]
compile_error!(
    "ik-gpu has no kernels for Ampere: its experts' products are the tensor cores' of sm_120, which every route of the \
     engine gives bit for bit; build it with the feature `blackwell`"
);
#[cfg(not(any(feature = "ampere", feature = "blackwell")))]
compile_error!("ik-gpu is built for one set of GPUs: the feature `blackwell`");

pub mod attention;
pub mod dense;
pub mod draft;
pub mod experts;
pub mod packed;
pub mod prefill;
pub mod sample;
pub mod vector;
pub mod vision;
