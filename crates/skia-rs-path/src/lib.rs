//! Path geometry and operations for skia-rs.
//!
//! This crate provides path-related functionality:
//! - Path construction and manipulation
//! - Path effects (dash, corner, etc.)
//! - Path operations (union, intersect, difference)
//! - Path measurement and traversal
//! - SVG path parsing
//! - Stroke-to-fill conversion

#![warn(missing_docs)]
#![warn(clippy::all)]

pub mod builder;
pub mod effects;
pub mod flatten;
pub mod measure;
pub mod ops;
pub mod path;
pub mod path_utils;
pub mod svg;

pub use builder::*;
pub use effects::*;
pub use measure::*;
pub use ops::*;
pub use path::{FillType, Path, PathConvexity, PathDirection, PathElement, PathIter, Verb};
pub use path_utils::{
    StrokeCap, StrokeError, StrokeJoin, StrokeParams, stroke_to_fill, stroke_to_fill_bounded,
    stroke_to_fill_culled,
};
pub use svg::{SvgPathError, parse_svg_path};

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
