//! Canvas, surface, and recording for skia-rs.
//!
//! This crate provides the drawing surface abstraction:
//! - Canvas (the main drawing interface)
//! - Surface (backing store for canvas)
//! - Picture (recorded drawing commands)
//! - Rasterizer (software rendering)
//! - SIMD-optimized blitting (SSE4.2, AVX2, NEON)
//! - Advanced clipping (anti-aliased, region-based)
//! - Save/restore layer stack

#![warn(missing_docs)]
#![warn(clippy::all)]

pub mod canvas;
pub mod clip;
pub mod picture;
pub mod raster;
pub mod simd;
pub mod surface;

pub use canvas::*;
pub use clip::{ClipMask, ClipStack, ClipState};
pub use picture::*;
pub use raster::*;
pub use simd::{SimdCapabilities, simd_capabilities};
#[allow(deprecated)]
pub use surface::{RasterCanvas, Surface};

// Re-export Image for drawing
#[cfg(feature = "codec")]
pub use skia_rs_codec::Image;

/// The wall-clock bound of a test whose only observable is time: a test
/// that takes about `base_secs` at worst on an idle machine may take
/// `time_bound(base_secs)`.
///
/// The base is multiplied by 5; by 60 when the environment variable
/// `SKIA_RS_SLOW_TESTS` is set (loaded CI machines, emulators); and by
/// 600 in an instrumented build (`cargo llvm-cov` sets `cfg(coverage)`),
/// where the shaping and rasterizing loops measured 35 to 40 times slower
/// than normal and the coverage job's own timeout is the practical guard
/// against a hang. These checks tell "bounded" from "hung or exponential"
/// without failing on a slow run. Prefer asserting work counters or
/// output sizes where there are any.
#[cfg(test)]
pub(crate) fn time_bound(base_secs: u64) -> std::time::Duration {
    let factor = if cfg!(coverage) {
        600
    } else if std::env::var_os("SKIA_RS_SLOW_TESTS").is_some() {
        60
    } else {
        5
    };
    std::time::Duration::from_secs(base_secs.max(1).saturating_mul(factor))
}
