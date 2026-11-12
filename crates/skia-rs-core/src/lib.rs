//! # skia-rs-core
//!
//! Core types for the skia-rs graphics library.
//!
//! This crate provides fundamental types used throughout skia-rs:
//! - **Geometry**: Points, sizes, rectangles, matrices
//! - **Color**: Color types, color spaces, alpha handling
//! - **Pixels**: Image info, pixel storage, format conversion
//! - **Region**: Complex clip regions composed of rectangles
//!
//! ## Skia API Compatibility
//!
//! Types in this crate mirror Skia's core types:
//! - [`Scalar`] ↔ `SkScalar`
//! - [`Point`] ↔ `SkPoint`
//! - [`Rect`] ↔ `SkRect`
//! - [`Matrix`] ↔ `SkMatrix`
//! - [`Color`] ↔ `SkColor`
//! - [`ColorSpace`] ↔ `SkColorSpace`
//! - [`Region`] ↔ `SkRegion`

#![warn(missing_docs)]
#![warn(clippy::all)]
#![warn(clippy::pedantic)]
#![allow(clippy::module_name_repetitions)]

pub mod cast;
pub mod color;
pub mod geometry;
pub mod matrix44;
pub mod pixel;
pub mod region;

// Re-exports for convenience
pub use color::{
    AlphaType, Color, Color4f, ColorFilterFlags, ColorGamut, ColorSpace, ColorType, IccColorSpace,
    IccPcs, IccProfile, IccProfileClass, TransferFunction, color_to_linear, color4f_linear_to_srgb,
    color4f_srgb_to_linear, contrast_ratio, hsl_to_rgb, hsv_to_rgb, lab_to_rgb, linear_to_color,
    linear_to_srgb, luminance, mix_colors, mul_div_255_round, premultiply_color, rgb_to_hsl,
    rgb_to_hsv, rgb_to_lab, rgb_to_xyz, srgb_to_linear, unpremultiply_color, xyz_to_rgb,
};
pub use geometry::{Corner, IPoint, IRect, ISize, Matrix, Point, Point3, RRect, Rect, Size};
pub use matrix44::Matrix44;
pub use pixel::{
    Bitmap, ImageInfo, PixelError, PixelGeometry, Pixmap, SurfaceProps, SurfacePropsFlags,
    convert_pixels, premultiply_in_place, swizzle_rb_in_place, unpremultiply_in_place,
};
pub use region::{Region, RegionOp};

/// Scalar type used for all floating-point geometry.
///
/// This is `f32` by default, matching Skia's standard configuration.
/// Skia can be built with `f64` scalars, but this is rare.
pub type Scalar = f32;

/// A trait for types that can be converted to/from Skia scalar values.
pub trait AsScalar {
    /// Convert to scalar.
    #[expect(
        clippy::wrong_self_convention,
        reason = "AsScalar is implemented only for Copy primitives; by-value self avoids a needless borrow"
    )]
    fn as_scalar(self) -> Scalar;
}

impl AsScalar for f32 {
    #[inline]
    fn as_scalar(self) -> Scalar {
        self
    }
}

impl AsScalar for f64 {
    #[inline]
    #[expect(
        clippy::cast_possible_truncation,
        reason = "f64→f32 is inherently lossy; std offers no non-truncating conversion"
    )]
    fn as_scalar(self) -> Scalar {
        self as Scalar
    }
}

impl AsScalar for i32 {
    #[inline]
    #[expect(
        clippy::cast_precision_loss,
        reason = "i32→f32 loses precision above 2^24; std offers no non-lossy conversion"
    )]
    fn as_scalar(self) -> Scalar {
        self as Scalar
    }
}

/// Prelude module for convenient imports.
pub mod prelude {
    pub use crate::color::{
        AlphaType, Color, Color4f, ColorSpace, ColorType, hsl_to_rgb, hsv_to_rgb, linear_to_srgb,
        luminance, mix_colors, premultiply_color, rgb_to_hsl, rgb_to_hsv, srgb_to_linear,
        unpremultiply_color,
    };
    pub use crate::geometry::{
        Corner, IPoint, IRect, ISize, Matrix, Point, Point3, RRect, Rect, Size,
    };
    pub use crate::matrix44::Matrix44;
    pub use crate::pixel::{Bitmap, ImageInfo, PixelGeometry, Pixmap, SurfaceProps};
    pub use crate::region::{Region, RegionOp};
    pub use crate::{AsScalar, Scalar};
}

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
