//! Lottie animation support for skia-rs (Skottie).
//!
//! This crate provides Lottie/Bodymovin animation playback capabilities,
//! compatible with Skia's Skottie library.
//!
//! ## Features
//!
//! - **JSON Parsing**: Full Lottie JSON format support
//! - **Animation Playback**: Timeline-based animation with frame interpolation
//! - **Shape Layers**: Paths, fills, strokes, gradients
//! - **Transform Animations**: Position, scale, rotation, opacity
//! - **Masks & Mattes**: Alpha masks, track mattes
//!
//! ## Example
//!
//! ```ignore
//! use skia_rs_skottie::Animation;
//!
//! let animation = Animation::from_json(json_string)?;
//! animation.seek_frame(30.0);
//! animation.render(&mut canvas);
//! ```

#![warn(missing_docs)]
#![warn(clippy::all)]

pub mod animation;
pub mod expression;
pub mod keyframe;
pub mod layers;
pub mod mask;
pub mod model;
pub mod render;
pub mod shapes;
pub mod transform;

pub use animation::{Animation, AnimationBuilder, AnimationStats};
pub use keyframe::{Easing, Keyframe, KeyframeValue};
pub use layers::{Layer, LayerType};
pub use mask::{Mask, MaskMode, MatteMode};
pub use model::LottieModel;
pub use render::RenderContext;
pub use shapes::{Shape, ShapeGroup};
pub use transform::Transform;

use thiserror::Error;

/// Errors that can occur when working with Lottie animations.
#[derive(Debug, Error)]
pub enum SkottieError {
    /// JSON parsing error.
    #[error("JSON parsing error: {0}")]
    JsonError(#[from] serde_json::Error),
    /// Invalid animation data.
    #[error("Invalid animation data: {0}")]
    InvalidData(String),
    /// Unsupported feature.
    #[error("Unsupported Lottie feature: {0}")]
    UnsupportedFeature(String),
    /// IO error.
    #[error("IO error: {0}")]
    IoError(#[from] std::io::Error),
}

/// Result type for Skottie operations.
pub type Result<T> = std::result::Result<T, SkottieError>;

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
