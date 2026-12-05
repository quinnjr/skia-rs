//! Paint, shaders, and effects for skia-rs.
//!
//! This crate provides drawing style configuration:
//! - Paint (stroke/fill settings, anti-aliasing)
//! - Shaders (gradients, images, blend modes)
//! - Color filters
//! - Mask filters (blur)
//! - Image filters
//! - Runtime effects (`SkSL` custom shaders)

#![warn(missing_docs)]
#![warn(clippy::all)]

pub mod blend;
pub mod filter;
pub mod paint;
pub mod runtime_effect;
pub mod shader;
pub mod sksl;
mod sksl_emit;
pub(crate) mod sksl_interp;
pub mod sksl_validate;

pub use blend::*;
pub use filter::*;
pub use paint::*;
pub use runtime_effect::*;
pub use shader::*;
pub use sksl::{SkslProgram, SkslType};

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
