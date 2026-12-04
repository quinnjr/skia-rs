//! Shader types for gradients, images, and patterns.
//!
//! This module provides Skia-compatible shader implementations for:
//! - Solid colors
//! - Linear gradients
//! - Radial gradients
//! - Sweep (angular) gradients
//! - Two-point conical gradients
//! - Image shaders
//! - Blend shaders

use bitflags::bitflags;
use skia_rs_core::cast::{floor_to_i32, saturate_to_i32, scalar_from_i32};
use skia_rs_core::{Color4f, Matrix, Point, Rect, Scalar};
use std::sync::Arc;

// =============================================================================
// Shader Kind Discriminants (for serialization)
// =============================================================================

pub(crate) const SHADER_KIND_COLOR: u8 = 1;
pub(crate) const SHADER_KIND_LINEAR_GRADIENT: u8 = 2;
pub(crate) const SHADER_KIND_RADIAL_GRADIENT: u8 = 3;
pub(crate) const SHADER_KIND_SWEEP_GRADIENT: u8 = 4;
pub(crate) const SHADER_KIND_TWO_POINT_CONICAL: u8 = 5;
pub(crate) const SHADER_KIND_IMAGE: u8 = 6;
pub(crate) const SHADER_KIND_PERLIN_NOISE: u8 = 7;
pub(crate) const SHADER_KIND_BLEND: u8 = 8;
pub(crate) const SHADER_KIND_LOCAL_MATRIX: u8 = 9;
pub(crate) const SHADER_KIND_COMPOSE: u8 = 10;
pub(crate) const SHADER_KIND_EMPTY: u8 = 11;

// =============================================================================
// Helper Functions for Serialization
// =============================================================================

thread_local! {
    /// Nesting level of the shader being serialized on this thread.
    static SHADER_SERIALIZE_DEPTH: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// Run `serialize` for a nested shader or filter, one level below the one
/// being serialized, or return `None` without running it if that level is
/// deeper than [`MAX_DESERIALIZE_DEPTH`].
///
/// The reader refuses anything nested deeper than that, so writing it would
/// only produce bytes that can never be read back; refusing here keeps
/// `serialize` and `deserialize` in agreement (and bounds the recursion of
/// `serialize` over a very deep, host-built tree). `depth` is the
/// thread-local counter of the kind of object being nested.
pub(crate) fn serialize_nested(
    depth: &'static std::thread::LocalKey<std::cell::Cell<usize>>,
    serialize: impl FnOnce() -> Option<Vec<u8>>,
) -> Option<Vec<u8>> {
    /// Restores the level on the way out, also on unwind.
    struct Restore(
        &'static std::thread::LocalKey<std::cell::Cell<usize>>,
        usize,
    );
    impl Drop for Restore {
        fn drop(&mut self) {
            self.0.set(self.1);
        }
    }

    let level = depth.get();
    if level >= MAX_DESERIALIZE_DEPTH {
        return None;
    }
    depth.set(level + 1);
    let _restore = Restore(depth, level);
    serialize()
}

/// Serialize a child shader (recursively).
///
/// Format: [1 byte present] [4 bytes length] [data]
///
/// Returns `None` if the child cannot be serialized (or is too large for the
/// 32-bit length prefix, or nested deeper than [`MAX_DESERIALIZE_DEPTH`]). A composite shader with such a child is itself not
/// serializable: writing an "absent" marker instead would produce bytes that
/// [`deserialize_shader`] can never read back.
fn serialize_child_shader(buf: &mut Vec<u8>, shader: &ShaderRef) -> Option<()> {
    let child_data = serialize_nested(&SHADER_SERIALIZE_DEPTH, || shader.serialize())?;
    let len = u32::try_from(child_data.len()).ok()?;
    buf.push(1);
    buf.extend_from_slice(&len.to_le_bytes());
    buf.extend_from_slice(&child_data);
    Some(())
}

/// Serialize common gradient data (colors, positions, `tile_mode`, flags, `local_matrix`).
/// `None` if the color count does not fit the format's u32 prefix.
fn serialize_gradient_common(
    buf: &mut Vec<u8>,
    colors: &[Color4f],
    positions: Option<&[Scalar]>,
    tile_mode: TileMode,
    flags: GradientFlags,
    local_matrix: Option<&Matrix>,
) -> Option<()> {
    // Tile mode (1 byte)
    buf.push(tile_mode as u8);

    // Flags (4 bytes)
    buf.extend_from_slice(&flags.bits().to_le_bytes());

    // Colors count (4 bytes)
    // A count that does not fit the u32 prefix cannot be written.
    let colors_len = u32::try_from(colors.len()).ok()?;
    buf.extend_from_slice(&colors_len.to_le_bytes());
    for color in colors {
        buf.extend_from_slice(&color.r.to_le_bytes());
        buf.extend_from_slice(&color.g.to_le_bytes());
        buf.extend_from_slice(&color.b.to_le_bytes());
        buf.extend_from_slice(&color.a.to_le_bytes());
    }

    // Positions (1 byte present flag + data if present). The reader expects
    // exactly one position per color, so a mismatched list — which sampling
    // ignores in favor of uniform stops — is written as absent.
    if let Some(positions) = positions.filter(|p| p.len() == colors.len()) {
        buf.push(1);
        for pos in positions {
            buf.extend_from_slice(&pos.to_le_bytes());
        }
    } else {
        buf.push(0);
    }

    // Local matrix (1 byte present flag + 36 bytes if present)
    if let Some(matrix) = local_matrix {
        buf.push(1);
        for v in &matrix.values {
            buf.extend_from_slice(&v.to_le_bytes());
        }
    } else {
        buf.push(0);
    }
    Some(())
}

// =============================================================================
// Helper Functions for Gradient Sampling
// =============================================================================

/// `kDegenerateThreshold` of `SkGradientShader.cpp`: a radial gradient
/// whose radius is not above this is degenerate.
const DEGENERATE_GRADIENT_THRESHOLD: Scalar = 1.0 / 32768.0;

/// Apply tile mode to a t value (typically 0-1 range).
#[inline]
fn apply_tile_mode(t: Scalar, mode: TileMode) -> Scalar {
    match mode {
        TileMode::Clamp => t.clamp(0.0, 1.0),
        TileMode::Repeat => t.rem_euclid(1.0),
        TileMode::Mirror => {
            let t = t.rem_euclid(2.0);
            if t > 1.0 { 2.0 - t } else { t }
        }
        TileMode::Decal => t, // Colors outside 0-1 handled separately
    }
}

/// Color stops of a gradient, prepared once for sampling.
///
/// Positions are handled like `SkGradientBaseShader`: each explicit stop is
/// pinned monotonic into `[prev, 1]` (`SkTPin`), a first stop greater than 0
/// implies an extra stop at t=0 carrying the first color
/// (`fFirstStopIsImplicit`), and a last stop below 1 implies an extra stop at
/// t=1 carrying the last color (`fLastStopIsImplicit`).
///
/// Pinning the positions and premultiplying the colors used to be redone for
/// every sample, which made the cost of one sample proportional to the
/// number of stops (a number serialized data can choose). Prepared stops are
/// looked up by binary search instead.
#[derive(Debug, Clone)]
struct GradientStops {
    /// The stop colors, premultiplied (for `INTERPOLATE_PREMUL`).
    premul: Vec<Color4f>,
    /// Pinned positions, one per color; `None` for uniformly spaced stops
    /// (no positions given, or a list whose length does not match).
    pinned: Option<Vec<Scalar>>,
    /// Mean of the gradient over `t` in `[0, 1]`, interpolating the
    /// straight colors (not premultiplied).
    average: Color4f,
}

/// Mean over `t` in `[0, 1]` of the piecewise-linear gradient through
/// `colors` at `pinned` positions (uniformly spaced if `None`), like
/// `average_gradient_color` in `SkGradientShader.cpp`: each segment weighs
/// its width, and the implicit stops at 0 and 1 extend the end colors.
fn average_gradient_color(colors: &[Color4f], pinned: Option<&[Scalar]>) -> Color4f {
    let (Some(&first), Some(&last)) = (colors.first(), colors.last()) else {
        return Color4f::transparent();
    };
    if colors.len() == 1 {
        return first;
    }
    let mut sum = [0.0f32; 4];
    let mut add = |color: Color4f, weight: Scalar| {
        sum[0] = color.r.mul_add(weight, sum[0]);
        sum[1] = color.g.mul_add(weight, sum[1]);
        sum[2] = color.b.mul_add(weight, sum[2]);
        sum[3] = color.a.mul_add(weight, sum[3]);
    };
    let uniform = 1.0 / scalar_from_i32(i32::try_from(colors.len() - 1).unwrap_or(i32::MAX));
    let pinned = pinned.filter(|p| p.len() == colors.len());
    if let Some(pinned) = pinned {
        add(first, pinned[0]);
        add(last, 1.0 - pinned[pinned.len() - 1]);
    }
    for (i, pair) in colors.windows(2).enumerate() {
        let width = pinned.map_or(uniform, |p| p[i + 1] - p[i]);
        add(pair[0], width * 0.5);
        add(pair[1], width * 0.5);
    }
    Color4f::new(sum[0], sum[1], sum[2], sum[3])
}

impl GradientStops {
    fn new(colors: &[Color4f], positions: Option<&[Scalar]>) -> Self {
        let pinned = positions
            .filter(|p| p.len() == colors.len())
            .map(|positions| {
                // Pin positions monotonic into [0, 1] (SkTPin semantics).
                let mut prev: Scalar = 0.0;
                positions
                    .iter()
                    .map(|&p| {
                        let cur = if p.is_nan() { prev } else { p.clamp(prev, 1.0) };
                        prev = cur;
                        cur
                    })
                    .collect()
            });
        let premul: Vec<Color4f> = colors.iter().map(Color4f::premul).collect();
        Self {
            average: average_gradient_color(colors, pinned.as_deref()),
            premul,
            pinned,
        }
    }

    /// Interpolate `colors` (the gradient's own colors or [`Self::premul`])
    /// at position `t`, in the space the colors are given in.
    fn interpolate(&self, colors: &[Color4f], t: Scalar) -> Color4f {
        let Some(&last) = colors.last() else {
            return Color4f::transparent();
        };
        // Handle out-of-bounds for decal mode (the other modes have
        // brought `t` into range), whatever the number of colors.
        if !(0.0..=1.0).contains(&t) {
            return Color4f::transparent();
        }
        if colors.len() == 1 {
            return last;
        }

        if let Some(pinned) = self.pinned.as_deref().filter(|p| p.len() == colors.len()) {
            // Implicit stop at t=0: everything below the first explicit stop
            // takes the first color.
            if t < pinned[0] {
                return colors[0];
            }
            // The segment containing t is the last one that starts at or
            // before t, as in Skia's stop search (`t >= ts[i]`): at a hard
            // stop (two equal positions) t takes the later color. The
            // positions are sorted, so count the stops after the first
            // that are not above t.
            let i = pinned[1..].partition_point(|&p| p <= t);
            if i + 1 >= pinned.len() {
                // Implicit stop at t=1: everything past the last explicit
                // stop takes the last color.
                return last;
            }
            // pinned[i] <= t < pinned[i + 1], so the segment is not empty.
            let segment_t = (t - pinned[i]) / (pinned[i + 1] - pinned[i]);
            return colors[i].lerp(&colors[i + 1], segment_t);
        }

        // Uniform positions
        let stops = i32::try_from(colors.len() - 1).unwrap_or(i32::MAX);
        let scaled = t * scalar_from_i32(stops);
        let idx_i32 = saturate_to_i32(scaled.floor());
        let idx = usize::try_from(idx_i32).unwrap_or(0);
        let frac = scaled - scalar_from_i32(idx_i32);

        if idx >= colors.len() - 1 {
            last
        } else {
            colors[idx].lerp(&colors[idx + 1], frac)
        }
    }
}

/// Interpolate a gradient color at position t, honoring flags.
///
/// Returns a **premultiplied** color, per the `Shader::sample` contract.
/// With `INTERPOLATE_PREMUL` the stops are premultiplied before
/// interpolation (Skia's `kInterpolateColorsInPremul`); otherwise stops are
/// interpolated in straight (unpremultiplied) space — Skia's default — and
/// the result is premultiplied on output.
///
/// `prepared` caches the [`GradientStops`] of `colors` and `positions`,
/// which a gradient never changes after construction.
#[inline]
fn interpolate_gradient_color_with_flags(
    prepared: &std::sync::OnceLock<GradientStops>,
    colors: &[Color4f],
    positions: Option<&[Scalar]>,
    t: Scalar,
    flags: GradientFlags,
) -> Color4f {
    let stops = prepared.get_or_init(|| GradientStops::new(colors, positions));
    if flags.contains(GradientFlags::INTERPOLATE_PREMUL) {
        // Already premultiplied — return as-is.
        stops.interpolate(&stops.premul, t)
    } else {
        stops.interpolate(colors, t).premul()
    }
}

/// The color of a gradient made from a single color: every
/// `SkGradientShader::Make*` returns `SkShaders::Color(colors[0])` for one
/// color, so no tiling (and no conical cone) applies. Premultiplied.
fn single_color(colors: &[Color4f]) -> Option<Color4f> {
    match colors {
        [only] => Some(only.premul()),
        _ => None,
    }
}

/// `is_opaque` of a linear, radial or sweep gradient: Decal tiling is
/// transparent outside [0, 1] (`SkGradientBaseShader`), but a single color
/// is a solid color shader.
fn gradient_is_opaque(colors: &[Color4f], tile_mode: TileMode) -> bool {
    if let [only] = colors {
        return only.a >= 1.0;
    }
    tile_mode != TileMode::Decal && colors.iter().all(|c| c.a >= 1.0)
}

/// The one color of a degenerate gradient (`MakeDegenerateGradient` in
/// `SkGradientShader.cpp`): Clamp shows the last color, Repeat and Mirror
/// the average of the colors as given (whatever the interpolation flags),
/// Decal nothing. Premultiplied.
fn degenerate_gradient_color(
    prepared: &std::sync::OnceLock<GradientStops>,
    colors: &[Color4f],
    positions: Option<&[Scalar]>,
    tile_mode: TileMode,
) -> Color4f {
    let stops = prepared.get_or_init(|| GradientStops::new(colors, positions));
    match tile_mode {
        TileMode::Decal => Color4f::transparent(),
        TileMode::Clamp => stops
            .premul
            .last()
            .copied()
            .unwrap_or(Color4f::transparent()),
        TileMode::Repeat | TileMode::Mirror => stops.average.premul(),
    }
}

/// Whether two scalars are within `DEGENERATE_GRADIENT_THRESHOLD` of each
/// other (`SkScalarNearlyEqual(a, b, kDegenerateThreshold)`); false for NaN.
fn nearly_equal_for_gradient(a: Scalar, b: Scalar) -> bool {
    (a - b).abs() <= DEGENERATE_GRADIENT_THRESHOLD
}

// =============================================================================
// Helper Functions for Image Sampling
// =============================================================================

/// Map a coordinate into the image range [0, size) using the given tile mode.
///
/// Returns NaN if the coordinate is outside the range under Decal mode —
/// callers should treat NaN results as transparent pixels.
fn apply_image_tile(coord: Scalar, size: Scalar, mode: TileMode) -> Scalar {
    if size <= 0.0 {
        return Scalar::NAN;
    }
    match mode {
        TileMode::Clamp => coord.clamp(0.0, size - 1e-4),
        TileMode::Repeat => {
            let m = coord.rem_euclid(size);
            if m < 0.0 { m + size } else { m }
        }
        TileMode::Mirror => {
            let n = coord.rem_euclid(2.0 * size);
            if n < size {
                n
            } else {
                // Stay inside [0, size): `n` just below `2 * size` would
                // otherwise come out slightly negative and read as "outside".
                (2.0f32.mul_add(size, -n) - 1e-4).max(0.0)
            }
        }
        TileMode::Decal => {
            if coord < 0.0 || coord >= size {
                Scalar::NAN
            } else {
                coord
            }
        }
    }
}

/// Read one texel at integer coordinates as a `Color4f`.
///
/// Returns the texel as stored (premultiplied or not, per `info`'s alpha
/// type) as a Color4f; see `premultiply_sampled`. Every color type is
/// decoded; alpha-only texels read as black with alpha, as this shader has
/// no paint. Skia's `SkImageShader` takes their RGB from the paint color;
/// the raster canvas does so when it draws with such a shader.
#[allow(
    clippy::many_single_char_names,
    reason = "r/g/b/a are the conventional names for color channel components"
)]
fn read_pixel_rgba8(
    pixels: &[u8],
    info: &skia_rs_core::pixel::ImageInfo,
    x: i32,
    y: i32,
) -> Color4f {
    use skia_rs_core::color::ColorType;
    let bpp = info.bytes_per_pixel();
    let row_bytes = info.min_row_bytes();
    // The dimensions in `info` are not tied to the buffer length (they can
    // come straight from serialized data), so the offset arithmetic must not
    // be allowed to overflow: an unaddressable pixel is transparent.
    let in_bounds_offset = usize::try_from(x)
        .ok()
        .zip(usize::try_from(y).ok())
        .and_then(|(x, y)| y.checked_mul(row_bytes)?.checked_add(x.checked_mul(bpp)?))
        .filter(|offset| {
            offset
                .checked_add(bpp)
                .is_some_and(|end| end <= pixels.len())
        });
    let Some(offset) = in_bounds_offset else {
        return Color4f::new(0.0, 0.0, 0.0, 0.0);
    };

    match info.color_type {
        ColorType::Rgba8888 => {
            let r = f32::from(pixels[offset]) / 255.0;
            let g = f32::from(pixels[offset + 1]) / 255.0;
            let b = f32::from(pixels[offset + 2]) / 255.0;
            let a = f32::from(pixels[offset + 3]) / 255.0;
            Color4f::new(r, g, b, a)
        }
        ColorType::Bgra8888 => {
            let b = f32::from(pixels[offset]) / 255.0;
            let g = f32::from(pixels[offset + 1]) / 255.0;
            let r = f32::from(pixels[offset + 2]) / 255.0;
            let a = f32::from(pixels[offset + 3]) / 255.0;
            Color4f::new(r, g, b, a)
        }
        ColorType::Rgb888x | ColorType::Rgb888 => {
            let r = f32::from(pixels[offset]) / 255.0;
            let g = f32::from(pixels[offset + 1]) / 255.0;
            let b = f32::from(pixels[offset + 2]) / 255.0;
            Color4f::new(r, g, b, 1.0)
        }
        ColorType::Alpha8 => {
            // Alpha-only sources decode as black with alpha (0,0,0,a); the
            // drawing canvas sets their RGB from the paint color.
            let a = f32::from(pixels[offset]) / 255.0;
            Color4f::new(0.0, 0.0, 0.0, a)
        }
        ColorType::Gray8 => {
            let g = f32::from(pixels[offset]) / 255.0;
            Color4f::new(g, g, g, 1.0)
        }
        // Every other color type converts its one texel through
        // `convert_pixels`, as `Image::read_pixel` does.
        color_type => {
            let one = |ct| skia_rs_core::pixel::ImageInfo::new(1, 1, ct, info.alpha_type).ok();
            let (Some(src_info), Some(dst_info)) = (one(color_type), one(ColorType::RgbaF32))
            else {
                return Color4f::new(0.0, 0.0, 0.0, 0.0);
            };
            let mut dst = [0u8; 16];
            if skia_rs_core::convert_pixels(
                &pixels[offset..offset + bpp],
                &src_info,
                bpp,
                &mut dst,
                &dst_info,
                16,
            )
            .is_err()
            {
                return Color4f::new(0.0, 0.0, 0.0, 0.0);
            }
            let chunks = dst.as_chunks::<4>().0;
            let [r, g, b, a] = [0, 1, 2, 3].map(|c| f32::from_le_bytes(chunks[c]));
            Color4f::new(r, g, b, a)
        }
    }
}

/// `color` premultiplied if `info` stores unpremultiplied texels: as
/// `SkImageShader`, filtering mixes the stored values and the result is
/// premultiplied after, since `Shader::sample` returns premultiplied color.
fn premultiply_sampled(info: &skia_rs_core::pixel::ImageInfo, color: Color4f) -> Color4f {
    if info.alpha_type == skia_rs_core::color::AlphaType::Unpremul {
        Color4f::new(
            color.r * color.a,
            color.g * color.a,
            color.b * color.a,
            color.a,
        )
    } else {
        color
    }
}

/// Tile mode for shaders.
///
/// Determines how a shader handles coordinates outside its bounds.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[repr(u8)]
pub enum TileMode {
    /// Clamp to edge color.
    #[default]
    Clamp = 0,
    /// Repeat the pattern.
    Repeat,
    /// Mirror the pattern.
    Mirror,
    /// Extend with transparent (coordinates outside bounds are transparent).
    Decal,
}

bitflags! {
    /// Flags controlling gradient behavior.
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
    pub struct GradientFlags: u32 {
        /// Interpolate colors in premultiplied space.
        const INTERPOLATE_PREMUL = 1 << 0;
    }
}

/// A shader that generates colors for drawing.
///
/// Corresponds to Skia's `SkShader`.
pub trait Shader: Send + Sync + std::fmt::Debug {
    /// Get the local matrix.
    fn local_matrix(&self) -> Option<&Matrix>;

    /// Check if this shader is opaque.
    fn is_opaque(&self) -> bool;

    /// Returns the kind of shader for debugging.
    fn shader_kind(&self) -> ShaderKind;

    /// Sample the shader at a given point.
    ///
    /// The point is in the shader's local coordinate space (after applying
    /// any local matrix).
    ///
    /// **Contract: the returned color is premultiplied.** This matches
    /// Skia's raster pipeline, where shader stages emit premultiplied
    /// colors that feed directly into blend stages
    /// (`skia/src/opts/SkRasterPipeline_opts.h`). All shaders in this crate
    /// (solid colors, gradients, images, blends, runtime effects) follow
    /// this convention, and `BlendMode::apply` expects premultiplied
    /// inputs. Consumers that need straight alpha must unpremultiply.
    fn sample(&self, x: Scalar, y: Scalar) -> Color4f {
        // Default implementation returns transparent
        let _ = (x, y);
        Color4f::transparent()
    }

    /// Serialize this shader to bytes.
    ///
    /// Returns `None` for shader types that do not support serialization
    /// (e.g., runtime shaders with `SkSL` source). Built-in shaders override
    /// this to return `Some(bytes)`. A composite shader also returns `None`
    /// if any shader inside it cannot be serialized, or if it nests shaders
    /// more than 32 levels deep — deserialization refuses such nesting, so
    /// the bytes could not be read back.
    fn serialize(&self) -> Option<Vec<u8>> {
        None
    }

    /// Concrete-type downcast hook.
    ///
    /// Returns `Some(self as &dyn Any)` for shaders that support exact
    /// parameter extraction, enabling consumers such as the GPU paint bridge
    /// to read real parameters — endpoints, radius, angles, color stops,
    /// tile modes, flags, pixels, children — through the concrete type's
    /// accessors rather than probing via [`Shader::sample`] or decoding
    /// [`Shader::serialize`]. Every shader type of this crate answers
    /// `Some`, including the composite ones and
    /// [`RuntimeShader`](crate::RuntimeShader). The default is `None` (for
    /// shader types defined elsewhere); a `None` result means the caller
    /// must fall back to sampling. Kept as an explicit accessor (rather than an `Any`
    /// supertrait) to stay within the crate's MSRV, which predates trait
    /// upcasting.
    fn as_any(&self) -> Option<&dyn std::any::Any> {
        None
    }
}

/// Sample `shader` at a point given in the space *outside* its local matrix.
///
/// [`Shader::sample`] expects coordinates that already had the shader's
/// [`Shader::local_matrix`] removed. This helper performs that step: it maps
/// `(x, y)` through the inverse of the shader's local matrix (if any) and then
/// samples. Composite shaders use it for their children, and it is the right
/// entry point for any caller holding coordinates in the parent's space.
///
/// A non-invertible local matrix draws nothing (transparent), matching Skia.
/// The returned color is premultiplied.
///
/// Every call that is in progress on the current thread counts as one level
/// of sampling depth, shared with the evaluation depth of runtime (`SkSL`)
/// shaders. Shaders nested more than 192 levels deep in total — composite
/// shaders inside composite shaders, runtime shaders sampling runtime
/// shaders — sample as transparent beyond that point instead of overflowing
/// the stack.
#[must_use]
pub fn sample_with_local_matrix(shader: &dyn Shader, x: Scalar, y: Scalar) -> Color4f {
    let Some(_depth) = crate::sksl_interp::enter_child_sample() else {
        return Color4f::transparent();
    };
    shader.local_matrix().map_or_else(
        || shader.sample(x, y),
        |matrix| {
            matrix.invert().map_or_else(Color4f::transparent, |inv| {
                let p = inv.map_point(Point::new(x, y));
                shader.sample(p.x, p.y)
            })
        },
    )
}

thread_local! {
    /// The opaque RGB of the paint whose draw is sampling shaders on this
    /// thread, if any (see [`enter_paint_color`]).
    static PAINT_COLOR: std::cell::Cell<Option<[Scalar; 3]>> =
        const { std::cell::Cell::new(None) };
}

/// Restores the paint color in context before [`enter_paint_color`] when
/// dropped (also on unwind).
#[derive(Debug)]
#[must_use = "the paint color is in context only while the guard is alive"]
pub struct PaintColorGuard {
    previous: Option<[Scalar; 3]>,
    /// Tied to the thread whose context it restores.
    _not_send: std::marker::PhantomData<*const ()>,
}

impl Drop for PaintColorGuard {
    fn drop(&mut self) {
        PAINT_COLOR.set(self.previous);
    }
}

/// Put the color of the paint being drawn in context for shader sampling on
/// this thread, until the returned guard is dropped.
///
/// `None` takes any color out of context (for a draw that has no paint
/// color, so an outer draw's color cannot leak into it).
///
/// This is the `fPaintColor` of Skia's `SkStageRec`, which every shader in a
/// paint's shader tree sees: [`ImageShader`] uses it as the color of an
/// alpha-only image, wherever the image shader is nested (blend, compose,
/// local-matrix and runtime-effect children). Only the RGB is kept, clamped
/// to `[0, 1]`: the paint's alpha is the drawer's to apply. Renderers set it
/// around each draw's sampling; with no color in context alpha-only images
/// sample as black.
pub fn enter_paint_color(color: Option<Color4f>) -> PaintColorGuard {
    let clamp = |v: Scalar| if v.is_nan() { 0.0 } else { v.clamp(0.0, 1.0) };
    let rgb = color.map(|c| [clamp(c.r), clamp(c.g), clamp(c.b)]);
    PaintColorGuard {
        previous: PAINT_COLOR.replace(rgb),
        _not_send: std::marker::PhantomData,
    }
}

/// The paint color in context on this thread (see [`enter_paint_color`]):
/// opaque RGB clamped to `[0, 1]`, or `None` outside a draw.
#[must_use]
pub fn paint_color() -> Option<[Scalar; 3]> {
    PAINT_COLOR.get()
}

/// Kind of shader (for debugging/inspection).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum ShaderKind {
    /// Solid color shader.
    Color,
    /// Linear gradient shader.
    LinearGradient,
    /// Radial gradient shader.
    RadialGradient,
    /// Sweep/angular gradient shader.
    SweepGradient,
    /// Two-point conical gradient shader.
    TwoPointConicalGradient,
    /// Image shader.
    Image,
    /// Blend shader (combines two shaders).
    Blend,
    /// Perlin noise shader.
    PerlinNoise,
    /// Local matrix wrapper shader.
    LocalMatrix,
    /// Composed shader (chain of shaders).
    Compose,
    /// Empty/null shader.
    Empty,
}

/// A solid color shader.
///
/// Corresponds to Skia's `SkColorShader`.
#[derive(Debug, Clone)]
pub struct ColorShader {
    color: Color4f,
}

impl ColorShader {
    /// Create a new solid color shader.
    #[inline]
    #[must_use]
    pub const fn new(color: Color4f) -> Self {
        Self { color }
    }

    /// Get the color.
    #[inline]
    #[must_use]
    pub const fn color(&self) -> Color4f {
        self.color
    }
}

impl Shader for ColorShader {
    fn local_matrix(&self) -> Option<&Matrix> {
        None
    }

    fn is_opaque(&self) -> bool {
        self.color.a >= 1.0
    }

    fn shader_kind(&self) -> ShaderKind {
        ShaderKind::Color
    }

    fn as_any(&self) -> Option<&dyn std::any::Any> {
        Some(self)
    }

    fn sample(&self, _x: Scalar, _y: Scalar) -> Color4f {
        // sample() returns premultiplied color; the stored color is straight.
        self.color.premul()
    }

    fn serialize(&self) -> Option<Vec<u8>> {
        let mut buf = Vec::new();
        buf.push(SHADER_KIND_COLOR);
        buf.extend_from_slice(&self.color.r.to_le_bytes());
        buf.extend_from_slice(&self.color.g.to_le_bytes());
        buf.extend_from_slice(&self.color.b.to_le_bytes());
        buf.extend_from_slice(&self.color.a.to_le_bytes());
        Some(buf)
    }
}

/// Linear gradient shader.
///
/// Corresponds to Skia's `SkGradientShader::MakeLinear`.
#[derive(Debug, Clone)]
pub struct LinearGradient {
    start: Point,
    end: Point,
    colors: Vec<Color4f>,
    positions: Option<Vec<Scalar>>,
    tile_mode: TileMode,
    flags: GradientFlags,
    local_matrix: Option<Matrix>,
    /// Stops prepared for sampling on first use.
    stops: std::sync::OnceLock<GradientStops>,
}

impl LinearGradient {
    /// Create a new linear gradient.
    #[must_use]
    pub const fn new(
        start: Point,
        end: Point,
        colors: Vec<Color4f>,
        positions: Option<Vec<Scalar>>,
        tile_mode: TileMode,
    ) -> Self {
        Self {
            start,
            end,
            colors,
            positions,
            tile_mode,
            flags: GradientFlags::empty(),
            local_matrix: None,
            stops: std::sync::OnceLock::new(),
        }
    }

    /// Set the local matrix.
    #[must_use]
    pub const fn with_local_matrix(mut self, matrix: Matrix) -> Self {
        self.local_matrix = Some(matrix);
        self
    }

    /// Set gradient flags.
    #[must_use]
    pub const fn with_flags(mut self, flags: GradientFlags) -> Self {
        self.flags = flags;
        self
    }

    /// Get the start point.
    #[inline]
    #[must_use]
    pub const fn start(&self) -> Point {
        self.start
    }

    /// Get the end point.
    #[inline]
    #[must_use]
    pub const fn end(&self) -> Point {
        self.end
    }

    /// Get the colors.
    #[inline]
    #[must_use]
    pub fn colors(&self) -> &[Color4f] {
        &self.colors
    }

    /// Get the positions.
    #[inline]
    #[must_use]
    pub fn positions(&self) -> Option<&[Scalar]> {
        self.positions.as_deref()
    }

    /// Get the tile mode.
    #[inline]
    #[must_use]
    pub const fn tile_mode(&self) -> TileMode {
        self.tile_mode
    }

    /// Get the gradient flags (e.g. whether colors are interpolated in
    /// premultiplied space, [`GradientFlags::INTERPOLATE_PREMUL`]).
    #[inline]
    #[must_use]
    pub const fn flags(&self) -> GradientFlags {
        self.flags
    }
}

impl Shader for LinearGradient {
    fn local_matrix(&self) -> Option<&Matrix> {
        self.local_matrix.as_ref()
    }

    fn is_opaque(&self) -> bool {
        gradient_is_opaque(&self.colors, self.tile_mode)
    }

    fn shader_kind(&self) -> ShaderKind {
        ShaderKind::LinearGradient
    }

    fn as_any(&self) -> Option<&dyn std::any::Any> {
        Some(self)
    }

    fn sample(&self, x: Scalar, y: Scalar) -> Color4f {
        if let Some(color) = single_color(&self.colors) {
            return color;
        }
        // Calculate the projection of the point onto the gradient line
        let dx = self.end.x - self.start.x;
        let dy = self.end.y - self.start.y;
        let len_sq = dx.mul_add(dx, dy * dy);

        // Start and end (nearly) the same point: `SkGradientShader::MakeLinear`
        // makes a degenerate gradient. Non-finite points, for which Skia
        // makes no shader at all, are treated the same way.
        let length = dx.hypot(dy);
        if !length.is_finite() || length <= DEGENERATE_GRADIENT_THRESHOLD {
            return degenerate_gradient_color(
                &self.stops,
                &self.colors,
                self.positions.as_deref(),
                self.tile_mode,
            );
        }

        // Project point onto gradient line
        let px = x - self.start.x;
        let py = y - self.start.y;
        let mut t = px.mul_add(dx, py * dy) / len_sq;

        // Apply tile mode
        t = apply_tile_mode(t, self.tile_mode);

        // Interpolate color
        interpolate_gradient_color_with_flags(
            &self.stops,
            &self.colors,
            self.positions.as_deref(),
            t,
            self.flags,
        )
    }

    fn serialize(&self) -> Option<Vec<u8>> {
        let mut buf = Vec::new();
        buf.push(SHADER_KIND_LINEAR_GRADIENT);

        // Start point (8 bytes)
        buf.extend_from_slice(&self.start.x.to_le_bytes());
        buf.extend_from_slice(&self.start.y.to_le_bytes());

        // End point (8 bytes)
        buf.extend_from_slice(&self.end.x.to_le_bytes());
        buf.extend_from_slice(&self.end.y.to_le_bytes());

        // Common gradient data
        serialize_gradient_common(
            &mut buf,
            &self.colors,
            self.positions.as_deref(),
            self.tile_mode,
            self.flags,
            self.local_matrix.as_ref(),
        )?;

        Some(buf)
    }
}

/// Radial gradient shader.
///
/// Corresponds to Skia's `SkGradientShader::MakeRadial`.
#[derive(Debug, Clone)]
pub struct RadialGradient {
    center: Point,
    radius: Scalar,
    colors: Vec<Color4f>,
    positions: Option<Vec<Scalar>>,
    tile_mode: TileMode,
    flags: GradientFlags,
    local_matrix: Option<Matrix>,
    /// Stops prepared for sampling on first use.
    stops: std::sync::OnceLock<GradientStops>,
}

impl RadialGradient {
    /// Create a new radial gradient.
    #[must_use]
    pub const fn new(
        center: Point,
        radius: Scalar,
        colors: Vec<Color4f>,
        positions: Option<Vec<Scalar>>,
        tile_mode: TileMode,
    ) -> Self {
        Self {
            center,
            radius,
            colors,
            positions,
            tile_mode,
            flags: GradientFlags::empty(),
            local_matrix: None,
            stops: std::sync::OnceLock::new(),
        }
    }

    /// Set the local matrix.
    #[must_use]
    pub const fn with_local_matrix(mut self, matrix: Matrix) -> Self {
        self.local_matrix = Some(matrix);
        self
    }

    /// Set gradient flags.
    #[must_use]
    pub const fn with_flags(mut self, flags: GradientFlags) -> Self {
        self.flags = flags;
        self
    }

    /// Get the center point.
    #[inline]
    #[must_use]
    pub const fn center(&self) -> Point {
        self.center
    }

    /// Get the radius.
    #[inline]
    #[must_use]
    pub const fn radius(&self) -> Scalar {
        self.radius
    }

    /// Get the colors.
    #[inline]
    #[must_use]
    pub fn colors(&self) -> &[Color4f] {
        &self.colors
    }

    /// Get the positions.
    #[inline]
    #[must_use]
    pub fn positions(&self) -> Option<&[Scalar]> {
        self.positions.as_deref()
    }

    /// Get the tile mode.
    #[inline]
    #[must_use]
    pub const fn tile_mode(&self) -> TileMode {
        self.tile_mode
    }

    /// Get the gradient flags (e.g. whether colors are interpolated in
    /// premultiplied space, [`GradientFlags::INTERPOLATE_PREMUL`]).
    #[inline]
    #[must_use]
    pub const fn flags(&self) -> GradientFlags {
        self.flags
    }
}

impl Shader for RadialGradient {
    fn local_matrix(&self) -> Option<&Matrix> {
        self.local_matrix.as_ref()
    }

    fn is_opaque(&self) -> bool {
        gradient_is_opaque(&self.colors, self.tile_mode)
    }

    fn shader_kind(&self) -> ShaderKind {
        ShaderKind::RadialGradient
    }

    fn as_any(&self) -> Option<&dyn std::any::Any> {
        Some(self)
    }

    fn sample(&self, x: Scalar, y: Scalar) -> Color4f {
        // A degenerate radius (`SkGradientShader::MakeRadial` with a radius
        // of nearly zero, `MakeDegenerateGradient`): every point is
        // infinitely many radii out. Clamp shows the last color, Repeat and
        // Mirror the average color of the gradient, Decal nothing. A
        // negative or NaN radius, for which Skia makes no shader at all, is
        // treated the same way.
        if let Some(color) = single_color(&self.colors) {
            return color;
        }
        let degenerate = self.radius.is_nan() || self.radius <= DEGENERATE_GRADIENT_THRESHOLD;
        if degenerate {
            return degenerate_gradient_color(
                &self.stops,
                &self.colors,
                self.positions.as_deref(),
                self.tile_mode,
            );
        }

        // Calculate distance from center
        let dx = x - self.center.x;
        let dy = y - self.center.y;
        let dist = dx.hypot(dy);
        let mut t = dist / self.radius;

        // Apply tile mode
        t = apply_tile_mode(t, self.tile_mode);

        // Interpolate color
        interpolate_gradient_color_with_flags(
            &self.stops,
            &self.colors,
            self.positions.as_deref(),
            t,
            self.flags,
        )
    }

    fn serialize(&self) -> Option<Vec<u8>> {
        let mut buf = Vec::new();
        buf.push(SHADER_KIND_RADIAL_GRADIENT);

        // Center point (8 bytes)
        buf.extend_from_slice(&self.center.x.to_le_bytes());
        buf.extend_from_slice(&self.center.y.to_le_bytes());

        // Radius (4 bytes)
        buf.extend_from_slice(&self.radius.to_le_bytes());

        // Common gradient data
        serialize_gradient_common(
            &mut buf,
            &self.colors,
            self.positions.as_deref(),
            self.tile_mode,
            self.flags,
            self.local_matrix.as_ref(),
        )?;

        Some(buf)
    }
}

/// Sweep (angular) gradient shader.
///
/// Corresponds to Skia's `SkGradientShader::MakeSweep`.
#[derive(Debug, Clone)]
pub struct SweepGradient {
    center: Point,
    start_angle: Scalar,
    end_angle: Scalar,
    colors: Vec<Color4f>,
    positions: Option<Vec<Scalar>>,
    tile_mode: TileMode,
    flags: GradientFlags,
    local_matrix: Option<Matrix>,
    /// Stops prepared for sampling on first use.
    stops: std::sync::OnceLock<GradientStops>,
}

impl SweepGradient {
    /// Create a new sweep gradient.
    ///
    /// Angles are in degrees, with 0 pointing right and increasing clockwise.
    #[must_use]
    pub const fn new(
        center: Point,
        start_angle: Scalar,
        end_angle: Scalar,
        colors: Vec<Color4f>,
        positions: Option<Vec<Scalar>>,
        tile_mode: TileMode,
    ) -> Self {
        Self {
            center,
            start_angle,
            end_angle,
            colors,
            positions,
            tile_mode,
            flags: GradientFlags::empty(),
            local_matrix: None,
            stops: std::sync::OnceLock::new(),
        }
    }

    /// Create a full sweep gradient (0-360 degrees).
    #[must_use]
    pub const fn new_full(
        center: Point,
        colors: Vec<Color4f>,
        positions: Option<Vec<Scalar>>,
    ) -> Self {
        Self::new(center, 0.0, 360.0, colors, positions, TileMode::Clamp)
    }

    /// Whether `SkGradientShader::MakeSweep` accepts the angles: both
    /// finite, and the start not after the end.
    fn angles_are_valid(&self) -> bool {
        self.start_angle.is_finite()
            && self.end_angle.is_finite()
            && self.start_angle <= self.end_angle
    }

    /// Set the local matrix.
    #[must_use]
    pub const fn with_local_matrix(mut self, matrix: Matrix) -> Self {
        self.local_matrix = Some(matrix);
        self
    }

    /// Set gradient flags.
    #[must_use]
    pub const fn with_flags(mut self, flags: GradientFlags) -> Self {
        self.flags = flags;
        self
    }

    /// Get the center point.
    #[inline]
    #[must_use]
    pub const fn center(&self) -> Point {
        self.center
    }

    /// Get the start angle in degrees.
    #[inline]
    #[must_use]
    pub const fn start_angle(&self) -> Scalar {
        self.start_angle
    }

    /// Get the end angle in degrees.
    #[inline]
    #[must_use]
    pub const fn end_angle(&self) -> Scalar {
        self.end_angle
    }

    /// Get the colors.
    #[inline]
    #[must_use]
    pub fn colors(&self) -> &[Color4f] {
        &self.colors
    }

    /// Get the positions.
    #[inline]
    #[must_use]
    pub fn positions(&self) -> Option<&[Scalar]> {
        self.positions.as_deref()
    }

    /// Get the tile mode.
    #[inline]
    #[must_use]
    pub const fn tile_mode(&self) -> TileMode {
        self.tile_mode
    }

    /// Get the gradient flags (e.g. whether colors are interpolated in
    /// premultiplied space, [`GradientFlags::INTERPOLATE_PREMUL`]).
    #[inline]
    #[must_use]
    pub const fn flags(&self) -> GradientFlags {
        self.flags
    }
}

impl Shader for SweepGradient {
    fn local_matrix(&self) -> Option<&Matrix> {
        self.local_matrix.as_ref()
    }

    fn is_opaque(&self) -> bool {
        // A reversed or non-finite sweep draws nothing (see `sample`).
        gradient_is_opaque(&self.colors, self.tile_mode)
            && (self.colors.len() == 1 || self.angles_are_valid())
    }

    fn shader_kind(&self) -> ShaderKind {
        ShaderKind::SweepGradient
    }

    fn as_any(&self) -> Option<&dyn std::any::Any> {
        Some(self)
    }

    fn sample(&self, x: Scalar, y: Scalar) -> Color4f {
        if let Some(color) = single_color(&self.colors) {
            return color;
        }
        // `SkGradientShader::MakeSweep` makes no shader for non-finite
        // angles or a start after the end: nothing is drawn.
        if !self.angles_are_valid() {
            return Color4f::transparent();
        }

        // Calculate angle from center
        let dx = x - self.center.x;
        let dy = y - self.center.y;

        // atan2 returns [-PI, PI], convert to [0, 360]
        let mut angle = dy.atan2(dx).to_degrees();
        if angle < 0.0 {
            angle += 360.0;
        }

        if nearly_equal_for_gradient(self.start_angle, self.end_angle) {
            // Degenerate sweep. Clamped with a positive angle, Skia makes
            // the sweep from 0 to that angle with stops {c0, c0, cLast} at
            // {0, 1, 1}: the first color up to the angle, then the last.
            if self.tile_mode == TileMode::Clamp && self.end_angle > DEGENERATE_GRADIENT_THRESHOLD {
                let first = self.colors.first();
                let color = if angle < self.end_angle {
                    first
                } else {
                    self.colors.last()
                };
                // Premultiplying a stop gives the same color whether or
                // not the gradient interpolates in premul.
                return color.map_or(Color4f::transparent(), Color4f::premul);
            }
            return degenerate_gradient_color(
                &self.stops,
                &self.colors,
                self.positions.as_deref(),
                self.tile_mode,
            );
        }

        // Map angle to t value
        let mut t = (angle - self.start_angle) / (self.end_angle - self.start_angle);

        // Apply tile mode
        t = apply_tile_mode(t, self.tile_mode);

        // Interpolate color
        interpolate_gradient_color_with_flags(
            &self.stops,
            &self.colors,
            self.positions.as_deref(),
            t,
            self.flags,
        )
    }

    fn serialize(&self) -> Option<Vec<u8>> {
        let mut buf = Vec::new();
        buf.push(SHADER_KIND_SWEEP_GRADIENT);

        // Center point (8 bytes)
        buf.extend_from_slice(&self.center.x.to_le_bytes());
        buf.extend_from_slice(&self.center.y.to_le_bytes());

        // Start and end angles (8 bytes)
        buf.extend_from_slice(&self.start_angle.to_le_bytes());
        buf.extend_from_slice(&self.end_angle.to_le_bytes());

        // Common gradient data
        serialize_gradient_common(
            &mut buf,
            &self.colors,
            self.positions.as_deref(),
            self.tile_mode,
            self.flags,
            self.local_matrix.as_ref(),
        )?;

        Some(buf)
    }
}

/// Two-point conical gradient shader.
///
/// Creates a gradient between two circles defined by center and radius.
/// Corresponds to Skia's `SkGradientShader::MakeTwoPointConical`.
#[derive(Debug, Clone)]
pub struct TwoPointConicalGradient {
    start_center: Point,
    start_radius: Scalar,
    end_center: Point,
    end_radius: Scalar,
    colors: Vec<Color4f>,
    positions: Option<Vec<Scalar>>,
    tile_mode: TileMode,
    flags: GradientFlags,
    local_matrix: Option<Matrix>,
    /// Stops prepared for sampling on first use.
    stops: std::sync::OnceLock<GradientStops>,
}

impl TwoPointConicalGradient {
    /// Create a new two-point conical gradient.
    #[must_use]
    pub const fn new(
        start_center: Point,
        start_radius: Scalar,
        end_center: Point,
        end_radius: Scalar,
        colors: Vec<Color4f>,
        positions: Option<Vec<Scalar>>,
        tile_mode: TileMode,
    ) -> Self {
        Self {
            start_center,
            start_radius,
            end_center,
            end_radius,
            colors,
            positions,
            tile_mode,
            flags: GradientFlags::empty(),
            local_matrix: None,
            stops: std::sync::OnceLock::new(),
        }
    }

    /// Set the local matrix.
    #[must_use]
    pub const fn with_local_matrix(mut self, matrix: Matrix) -> Self {
        self.local_matrix = Some(matrix);
        self
    }

    /// Set gradient flags.
    #[must_use]
    pub const fn with_flags(mut self, flags: GradientFlags) -> Self {
        self.flags = flags;
        self
    }

    /// Get the start center.
    #[inline]
    #[must_use]
    pub const fn start_center(&self) -> Point {
        self.start_center
    }

    /// Get the start radius.
    #[inline]
    #[must_use]
    pub const fn start_radius(&self) -> Scalar {
        self.start_radius
    }

    /// Get the end center.
    #[inline]
    #[must_use]
    pub const fn end_center(&self) -> Point {
        self.end_center
    }

    /// Get the end radius.
    #[inline]
    #[must_use]
    pub const fn end_radius(&self) -> Scalar {
        self.end_radius
    }

    /// Get the colors.
    #[inline]
    #[must_use]
    pub fn colors(&self) -> &[Color4f] {
        &self.colors
    }

    /// Get the positions.
    #[inline]
    #[must_use]
    pub fn positions(&self) -> Option<&[Scalar]> {
        self.positions.as_deref()
    }

    /// Get the tile mode.
    #[inline]
    #[must_use]
    pub const fn tile_mode(&self) -> TileMode {
        self.tile_mode
    }

    /// Get the gradient flags (e.g. whether colors are interpolated in
    /// premultiplied space, [`GradientFlags::INTERPOLATE_PREMUL`]).
    #[inline]
    #[must_use]
    pub const fn flags(&self) -> GradientFlags {
        self.flags
    }
}

impl Shader for TwoPointConicalGradient {
    fn local_matrix(&self) -> Option<&Matrix> {
        self.local_matrix.as_ref()
    }

    fn is_opaque(&self) -> bool {
        // Areas outside the cone are left transparent, so a conical gradient
        // is never opaque even with opaque stops (`SkConicalGradient`),
        // unless its single color makes it a solid color shader.
        matches!(self.colors.as_slice(), [only] if only.a >= 1.0)
    }

    fn shader_kind(&self) -> ShaderKind {
        ShaderKind::TwoPointConicalGradient
    }

    fn as_any(&self) -> Option<&dyn std::any::Any> {
        Some(self)
    }

    #[allow(
        clippy::many_single_char_names,
        reason = "faithful port of Skia's two-point-conical quadratic solve; a/b/c/d/dr/e/t0/t1 mirror the derivation in the comment above"
    )]
    fn sample(&self, x: Scalar, y: Scalar) -> Color4f {
        // Two-point conical gradient: solve quadratic for parameter t.
        // Point P at (x, y). Circles C0 = start_center (radius r0) and
        // C1 = end_center (radius r1).
        //
        // We need t such that P lies on the interpolated circle:
        //   center(t) = C0 + t * (C1 - C0)
        //   radius(t) = r0 + t * (r1 - r0)
        //   |P - center(t)| = radius(t)
        //
        // Let d = C1 - C0, dr = r1 - r0, e = P - C0.
        // Expanding: |e - t*d|^2 = (r0 + t*dr)^2
        //   e.e - 2t(e.d) + t^2(d.d) = r0^2 + 2t*r0*dr + t^2*dr^2
        //   t^2(d.d - dr^2) - 2t(e.d + r0*dr) + (e.e - r0^2) = 0
        //
        // Quadratic: A*t^2 + B*t + C = 0 with
        //   A = d.d - dr^2
        //   B = -2*(e.d + r0*dr)
        //   C = e.e - r0^2
        //
        // Pick the larger root (Skia convention for non-degenerate case).

        if let Some(color) = single_color(&self.colors) {
            return color;
        }

        let dx = self.end_center.x - self.start_center.x;
        let dy = self.end_center.y - self.start_center.y;
        let dr = self.end_radius - self.start_radius;

        let ex = x - self.start_center.x;
        let ey = y - self.start_center.y;

        // `SkGradientShader::MakeTwoPointConical` with (nearly) the same
        // circle twice: the area between them vanishes.
        if dx.hypot(dy) <= DEGENERATE_GRADIENT_THRESHOLD
            && nearly_equal_for_gradient(self.start_radius, self.end_radius)
        {
            if self.tile_mode == TileMode::Clamp && self.end_radius > DEGENERATE_GRADIENT_THRESHOLD
            {
                // An infinitely thin ring at the radius: Skia makes a
                // radial gradient with stops {c0, c0, cLast} at {0, 1, 1},
                // the first color inside the circle and the last outside.
                // (Premultiplying a stop gives the same color whether or
                // not the gradient interpolates in premul.)
                let color = if ex.hypot(ey) < self.end_radius {
                    self.colors.first()
                } else {
                    self.colors.last()
                };
                return color.map_or(Color4f::transparent(), Color4f::premul);
            }
            return degenerate_gradient_color(
                &self.stops,
                &self.colors,
                self.positions.as_deref(),
                self.tile_mode,
            );
        }

        let a = dr.mul_add(-dr, dx.mul_add(dx, dy * dy));
        let b = -2.0 * self.start_radius.mul_add(dr, ex.mul_add(dx, ey * dy));
        let c = self
            .start_radius
            .mul_add(-self.start_radius, ex.mul_add(ex, ey * ey));

        // The focal point lies on the end circle when d.d == dr^2. Both
        // terms are rounded, so the test is relative to their size (an
        // absolute epsilon misses it for ordinary coordinates, and the
        // quadratic then divides by a tiny, meaningless `a`). The GPU
        // backend uses the same expression.
        let t_opt = if a.abs() <= 1e-5 * dx.mul_add(dx, dy * dy).max(dr * dr) {
            // Linear case (d.d == dr^2): B*t + C = 0
            // The single root is only valid where the interpolated radius is
            // non-negative; elsewhere the point is outside the cone.
            if b.abs() < 1e-7 {
                None
            } else {
                Some(-c / b).filter(|&t| t.mul_add(dr, self.start_radius) >= 0.0)
            }
        } else {
            let disc = (4.0 * a).mul_add(-c, b * b);
            if disc < 0.0 {
                None
            } else {
                let sqrt_disc = disc.sqrt();
                // Two roots represent two circles the point could lie on.
                // Skia's well-behaved (non-swapped) case takes the +sqrt,
                // i.e. the LARGER t; the smaller root is only used when the
                // larger one yields a negative interpolated radius (the
                // swapped/negative-focal case).
                let t0 = (-b + sqrt_disc) / (2.0 * a);
                let t1 = (-b - sqrt_disc) / (2.0 * a);
                let t_larger = t0.max(t1);
                let t_smaller = t0.min(t1);
                let r_at = |t: Scalar| t.mul_add(dr, self.start_radius);
                if r_at(t_larger) >= 0.0 {
                    Some(t_larger)
                } else if r_at(t_smaller) >= 0.0 {
                    Some(t_smaller)
                } else {
                    None
                }
            }
        };

        let Some(t) = t_opt else {
            return Color4f::transparent();
        };

        // Apply tile mode to t, then interpolate colors (honoring flags,
        // e.g. INTERPOLATE_PREMUL, like the other gradient kinds).
        let t_tiled = apply_tile_mode(t, self.tile_mode);
        interpolate_gradient_color_with_flags(
            &self.stops,
            &self.colors,
            self.positions.as_deref(),
            t_tiled,
            self.flags,
        )
    }

    fn serialize(&self) -> Option<Vec<u8>> {
        let mut buf = Vec::new();
        buf.push(SHADER_KIND_TWO_POINT_CONICAL);

        // Start center and radius (12 bytes)
        buf.extend_from_slice(&self.start_center.x.to_le_bytes());
        buf.extend_from_slice(&self.start_center.y.to_le_bytes());
        buf.extend_from_slice(&self.start_radius.to_le_bytes());

        // End center and radius (12 bytes)
        buf.extend_from_slice(&self.end_center.x.to_le_bytes());
        buf.extend_from_slice(&self.end_center.y.to_le_bytes());
        buf.extend_from_slice(&self.end_radius.to_le_bytes());

        // Common gradient data
        serialize_gradient_common(
            &mut buf,
            &self.colors,
            self.positions.as_deref(),
            self.tile_mode,
            self.flags,
            self.local_matrix.as_ref(),
        )?;

        Some(buf)
    }
}

/// Image shader that tiles an image.
///
/// Corresponds to Skia's `SkImageShader`.
#[derive(Debug, Clone)]
pub struct ImageShader {
    /// Image bounds (width, height).
    bounds: Rect,
    /// Tile mode for X axis.
    tile_mode_x: TileMode,
    /// Tile mode for Y axis.
    tile_mode_y: TileMode,
    /// Sampling options.
    sampling: SamplingOptions,
    /// Local matrix.
    local_matrix: Option<Matrix>,
    /// Owned pixel data, tightly packed rows in `image_info`'s color type
    /// (see [`ImageShader::with_pixels`]).
    /// None if the shader was created without pixels (metadata-only).
    pixels: Option<Arc<Vec<u8>>>,
    /// Image info describing pixel layout.
    image_info: Option<skia_rs_core::pixel::ImageInfo>,
}

/// Sampling options for image shaders.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct SamplingOptions {
    /// Filter mode.
    pub filter: FilterMode,
    /// Mipmap mode.
    pub mipmap: MipmapMode,
}

/// Filter mode for image sampling.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[repr(u8)]
pub enum FilterMode {
    /// Nearest neighbor sampling.
    #[default]
    Nearest = 0,
    /// Bilinear interpolation.
    Linear,
}

/// Mipmap mode for image sampling.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[repr(u8)]
pub enum MipmapMode {
    /// No mipmapping.
    #[default]
    None = 0,
    /// Nearest mipmap level.
    Nearest,
    /// Linear interpolation between mipmap levels.
    Linear,
}

impl SamplingOptions {
    /// Nearest neighbor sampling (no filtering).
    pub const NEAREST: Self = Self {
        filter: FilterMode::Nearest,
        mipmap: MipmapMode::None,
    };

    /// Bilinear filtering.
    pub const LINEAR: Self = Self {
        filter: FilterMode::Linear,
        mipmap: MipmapMode::None,
    };

    /// Trilinear filtering (linear with linear mipmap).
    pub const TRILINEAR: Self = Self {
        filter: FilterMode::Linear,
        mipmap: MipmapMode::Linear,
    };
}

impl ImageShader {
    /// Create a new image shader.
    #[must_use]
    pub const fn new(
        bounds: Rect,
        tile_mode_x: TileMode,
        tile_mode_y: TileMode,
        sampling: SamplingOptions,
    ) -> Self {
        Self {
            bounds,
            tile_mode_x,
            tile_mode_y,
            sampling,
            local_matrix: None,
            pixels: None,
            image_info: None,
        }
    }

    /// Create an image shader with the same tile mode for both axes.
    #[must_use]
    pub const fn with_tile_mode(
        bounds: Rect,
        tile_mode: TileMode,
        sampling: SamplingOptions,
    ) -> Self {
        Self::new(bounds, tile_mode, tile_mode, sampling)
    }

    /// Create an `ImageShader` with owned pixel data.
    ///
    /// Pixels are read in the sRGB color space as `image_info`'s color type
    /// (every color type is decoded), premultiplied (texels of an `Unpremul`
    /// image are premultiplied when sampled). As in Skia's
    /// `SkImageShader`, [`Shader::sample`] returns an alpha-only image's
    /// texels in the color of the paint being drawn (see
    /// [`enter_paint_color`]) scaled by their alpha, or black with alpha when
    /// no paint color is in context.
    /// Rows must be tightly packed: row `y` starts at
    /// `y * width * bytes_per_pixel` (`ImageInfo` has no row stride).
    #[must_use]
    pub const fn with_pixels(
        pixels: Arc<Vec<u8>>,
        image_info: skia_rs_core::pixel::ImageInfo,
        tile_mode_x: TileMode,
        tile_mode_y: TileMode,
        sampling: SamplingOptions,
    ) -> Self {
        let bounds = Rect::from_xywh(
            0.0,
            0.0,
            scalar_from_i32(image_info.width()),
            scalar_from_i32(image_info.height()),
        );
        Self {
            bounds,
            tile_mode_x,
            tile_mode_y,
            sampling,
            local_matrix: None,
            pixels: Some(pixels),
            image_info: Some(image_info),
        }
    }

    /// Set the local matrix.
    #[must_use]
    pub const fn with_local_matrix(mut self, matrix: Matrix) -> Self {
        self.local_matrix = Some(matrix);
        self
    }

    /// Get the image bounds.
    #[inline]
    #[must_use]
    pub const fn bounds(&self) -> Rect {
        self.bounds
    }

    /// Get the X tile mode.
    #[inline]
    #[must_use]
    pub const fn tile_mode_x(&self) -> TileMode {
        self.tile_mode_x
    }

    /// Get the Y tile mode.
    #[inline]
    #[must_use]
    pub const fn tile_mode_y(&self) -> TileMode {
        self.tile_mode_y
    }

    /// Get the sampling options.
    #[inline]
    #[must_use]
    pub const fn sampling(&self) -> SamplingOptions {
        self.sampling
    }

    /// Get the layout of the pixel data (dimensions, color type, alpha
    /// type), or `None` for a shader created without pixels.
    #[inline]
    #[must_use]
    pub const fn image_info(&self) -> Option<&skia_rs_core::pixel::ImageInfo> {
        self.image_info.as_ref()
    }

    /// Borrow the pixel data (row-major, rows `image_info().min_row_bytes()`
    /// apart), or `None` for a shader created without pixels. Nothing is
    /// copied.
    #[inline]
    #[must_use]
    pub fn pixels(&self) -> Option<&[u8]> {
        self.pixels.as_deref().map(Vec::as_slice)
    }

    /// Get the shared pixel buffer itself, for consumers that want to keep
    /// it alive without copying (e.g. a texture upload queue).
    #[inline]
    #[must_use]
    pub const fn shared_pixels(&self) -> Option<&Arc<Vec<u8>>> {
        self.pixels.as_ref()
    }
}

impl ImageShader {
    /// The texel color at `(x, y)` (alpha-only images as black with
    /// alpha), premultiplied.
    fn sample_texels(&self, x: Scalar, y: Scalar) -> Color4f {
        let (pixels, info) = match (&self.pixels, &self.image_info) {
            (Some(p), Some(i)) => (p.as_ref(), i),
            _ => return Color4f::new(0.0, 0.0, 0.0, 0.0),
        };

        let width = info.width();
        let height = info.height();
        if width <= 0 || height <= 0 {
            return Color4f::new(0.0, 0.0, 0.0, 0.0);
        }

        // Non-finite coordinates (e.g. from a degenerate matrix) sample
        // nothing in either filter mode.
        if !x.is_finite() || !y.is_finite() {
            return Color4f::new(0.0, 0.0, 0.0, 0.0);
        }

        match self.sampling.filter {
            FilterMode::Nearest => {
                // Apply tile mode to map (x, y) into [0, width) x [0, height).
                let sx = apply_image_tile(x, scalar_from_i32(width), self.tile_mode_x);
                let sy = apply_image_tile(y, scalar_from_i32(height), self.tile_mode_y);

                if !sx.is_finite() || !sy.is_finite() || sx < 0.0 || sy < 0.0 {
                    return Color4f::new(0.0, 0.0, 0.0, 0.0);
                }

                // Nearest-neighbor sampling: round down to integer pixel.
                let ix = floor_to_i32(sx).clamp(0, width - 1);
                let iy = floor_to_i32(sy).clamp(0, height - 1);

                premultiply_sampled(info, read_pixel_rgba8(pixels, info, ix, iy))
            }
            FilterMode::Linear => {
                // Bilinear filtering: texel centers sit at integer + 0.5, so
                // shift by 0.5 and blend the four surrounding texels. Each
                // neighbor coordinate is mapped through the tile mode; Decal
                // neighbors outside the image contribute transparent.
                let fx = x - 0.5;
                let fy = y - 0.5;
                let x0 = fx.floor();
                let y0 = fy.floor();
                let wx = fx - x0;
                let wy = fy - y0;

                let texel = |tx: Scalar, ty: Scalar| -> Color4f {
                    let sx = apply_image_tile(tx, scalar_from_i32(width), self.tile_mode_x);
                    let sy = apply_image_tile(ty, scalar_from_i32(height), self.tile_mode_y);
                    if !sx.is_finite() || !sy.is_finite() || sx < 0.0 || sy < 0.0 {
                        return Color4f::new(0.0, 0.0, 0.0, 0.0);
                    }
                    let ix = floor_to_i32(sx).clamp(0, width - 1);
                    let iy = floor_to_i32(sy).clamp(0, height - 1);
                    read_pixel_rgba8(pixels, info, ix, iy)
                };

                let c00 = texel(x0, y0);
                let c10 = texel(x0 + 1.0, y0);
                let c01 = texel(x0, y0 + 1.0);
                let c11 = texel(x0 + 1.0, y0 + 1.0);

                let lerp = |a: f32, b: f32, t: f32| (b - a).mul_add(t, a);
                let bilerp = |c00: f32, c10: f32, c01: f32, c11: f32| {
                    lerp(lerp(c00, c10, wx), lerp(c01, c11, wx), wy)
                };
                let mixed = Color4f::new(
                    bilerp(c00.r, c10.r, c01.r, c11.r),
                    bilerp(c00.g, c10.g, c01.g, c11.g),
                    bilerp(c00.b, c10.b, c01.b, c11.b),
                    bilerp(c00.a, c10.a, c01.a, c11.a),
                );
                premultiply_sampled(info, mixed)
            }
        }
    }
}

impl Shader for ImageShader {
    fn local_matrix(&self) -> Option<&Matrix> {
        self.local_matrix.as_ref()
    }

    fn sample(&self, x: Scalar, y: Scalar) -> Color4f {
        let texel = self.sample_texels(x, y);
        if !self
            .image_info
            .as_ref()
            .is_some_and(|info| info.color_type.is_alpha_only())
        {
            return texel;
        }
        // SkImageShader: an alpha-only image takes its color from the
        // paint (append_set_rgb(rec.fPaintColor), then premul).
        let alpha = texel.a;
        let [red, green, blue] = paint_color().unwrap_or([0.0; 3]);
        Color4f::new(red * alpha, green * alpha, blue * alpha, alpha)
    }

    fn is_opaque(&self) -> bool {
        // Image shaders are generally not assumed to be opaque
        // without analyzing the actual image data
        false
    }

    fn shader_kind(&self) -> ShaderKind {
        ShaderKind::Image
    }

    fn as_any(&self) -> Option<&dyn std::any::Any> {
        Some(self)
    }

    fn serialize(&self) -> Option<Vec<u8>> {
        let mut buf = Vec::new();
        buf.push(SHADER_KIND_IMAGE);

        // Bounds (16 bytes)
        buf.extend_from_slice(&self.bounds.left.to_le_bytes());
        buf.extend_from_slice(&self.bounds.top.to_le_bytes());
        buf.extend_from_slice(&self.bounds.right.to_le_bytes());
        buf.extend_from_slice(&self.bounds.bottom.to_le_bytes());

        // Tile modes (2 bytes)
        buf.push(self.tile_mode_x as u8);
        buf.push(self.tile_mode_y as u8);

        // Sampling options (2 bytes: filter + mipmap)
        buf.push(self.sampling.filter as u8);
        buf.push(self.sampling.mipmap as u8);

        // Local matrix (1 byte present flag + 36 bytes if present)
        if let Some(matrix) = &self.local_matrix {
            buf.push(1);
            for v in &matrix.values {
                buf.extend_from_slice(&v.to_le_bytes());
            }
        } else {
            buf.push(0);
        }

        // Image info and pixel data (if present)
        if let (Some(pixels), Some(info)) = (&self.pixels, &self.image_info) {
            buf.push(1); // present

            // ImageInfo fields
            let img_w = u32::try_from(info.width()).unwrap_or(0);
            let img_h = u32::try_from(info.height()).unwrap_or(0);
            buf.extend_from_slice(&img_w.to_le_bytes());
            buf.extend_from_slice(&img_h.to_le_bytes());
            buf.push(color_type_tag(info.color_type));
            buf.push(info.alpha_type as u8);

            // Pixel data length + data
            // The format's length prefix is a u32: a larger buffer cannot be
            // written faithfully.
            let pixels_len = u32::try_from(pixels.len()).ok()?;
            buf.extend_from_slice(&pixels_len.to_le_bytes());
            buf.extend_from_slice(pixels);
        } else {
            buf.push(0); // absent
        }

        Some(buf)
    }
}

/// Blend shader that combines two shaders.
///
/// Corresponds to Skia's `SkShaders::Blend`.
#[derive(Debug)]
pub struct BlendShader {
    blend_mode: crate::BlendMode,
    dst: ShaderRef,
    src: ShaderRef,
}

impl BlendShader {
    /// Create a new blend shader.
    pub fn new(blend_mode: crate::BlendMode, dst: ShaderRef, src: ShaderRef) -> Self {
        Self {
            blend_mode,
            dst,
            src,
        }
    }

    /// Get the blend mode.
    #[inline]
    #[must_use]
    pub const fn blend_mode(&self) -> crate::BlendMode {
        self.blend_mode
    }

    /// Get the destination shader.
    #[inline]
    #[must_use]
    pub fn dst(&self) -> &ShaderRef {
        &self.dst
    }

    /// Get the source shader.
    #[inline]
    #[must_use]
    pub fn src(&self) -> &ShaderRef {
        &self.src
    }
}

impl Shader for BlendShader {
    fn local_matrix(&self) -> Option<&Matrix> {
        None
    }

    fn is_opaque(&self) -> bool {
        // Blend shader opacity depends on the blend mode and child shaders
        false
    }

    fn shader_kind(&self) -> ShaderKind {
        ShaderKind::Blend
    }

    fn as_any(&self) -> Option<&dyn std::any::Any> {
        Some(self)
    }

    fn sample(&self, x: Scalar, y: Scalar) -> Color4f {
        // Children are sampled through their own local matrices.
        let src = sample_with_local_matrix(self.src.as_ref(), x, y);
        let dst = sample_with_local_matrix(self.dst.as_ref(), x, y);
        self.blend_mode.apply(src, dst)
    }

    fn serialize(&self) -> Option<Vec<u8>> {
        let mut buf = Vec::new();
        buf.push(SHADER_KIND_BLEND);

        // Blend mode (1 byte)
        buf.push(self.blend_mode as u8);

        // Src shader (recursive)
        serialize_child_shader(&mut buf, &self.src)?;

        // Dst shader (recursive)
        serialize_child_shader(&mut buf, &self.dst)?;

        Some(buf)
    }
}

/// Perlin noise generator based on Ken Perlin's classic algorithm.
///
/// Produces smoothly-varying pseudo-random values in the range roughly [-1, 1]
/// for noise, or [0, 1] for turbulence (which uses `abs()`). The classic Perlin
/// noise uses a 256-entry permutation table and interpolates gradients at
/// integer lattice points.
#[derive(Debug, Clone)]
struct PerlinNoiseGenerator {
    /// Permutation table seeded from the shader seed.
    perm: [u16; 512],
    /// Gradient lookup table. Each gradient is an 8-valued direction on a
    /// unit square (Skia style: simpler than classic Perlin gradients).
    grad_x: [f32; 256],
    grad_y: [f32; 256],
}

impl PerlinNoiseGenerator {
    fn new(seed: u32) -> Self {
        // Linear-congruential generator for reproducibility.
        let mut state = if seed == 0 { 0xdead_beef } else { seed };
        let mut rand_u8 = || -> u8 {
            state = state.wrapping_mul(1_103_515_245).wrapping_add(12_345);
            ((state >> 16) & 0xff) as u8
        };

        let mut perm_table = [0u16; 256];
        for (i, slot) in perm_table.iter_mut().enumerate() {
            *slot = u16::try_from(i).unwrap_or(u16::MAX);
        }
        // Fisher-Yates shuffle
        for i in (1..256).rev() {
            let j = (rand_u8() as usize) % (i + 1);
            perm_table.swap(i, j);
        }

        let mut perm = [0u16; 512];
        for i in 0..512 {
            perm[i] = perm_table[i & 255];
        }

        // Gradient table: unit vectors at 8 directions
        let mut grad_x = [0.0f32; 256];
        let mut grad_y = [0.0f32; 256];
        for (i, (gx, gy)) in grad_x.iter_mut().zip(grad_y.iter_mut()).enumerate() {
            let angle =
                scalar_from_i32(i32::try_from(i).unwrap_or(0)) * std::f32::consts::TAU / 256.0;
            *gx = angle.cos();
            *gy = angle.sin();
        }

        Self {
            perm,
            grad_x,
            grad_y,
        }
    }

    /// Evaluate classic 2D Perlin noise at (x, y). Returns approximately [-1, 1].
    fn noise_2d(&self, x: f32, y: f32) -> f32 {
        if !(x.is_finite() && y.is_finite()) {
            return 0.0;
        }
        // The fraction comes from the coordinate itself; only the integer
        // cell is reduced mod 256 (the lattice repeats every 256 cells).
        // Results are unchanged for coordinates within i32 range, and the
        // cell index (and cell + 1) stays small beyond it, where a saturated
        // cast used to give garbage.
        let (cell_x, cell_y) = (x.floor(), y.floor());
        let xf = x - cell_x;
        let yf = y - cell_y;
        // Within i32 range the integer mask is exact and cheaper; beyond it
        // reduce in floating point first.
        let wrap = |cell: f32| {
            if cell.abs() < 2_147_483_520.0 {
                floor_to_i32(cell) & 255
            } else {
                floor_to_i32(cell.rem_euclid(256.0))
            }
        };
        let (xi, yi) = (wrap(cell_x), wrap(cell_y));

        let u = fade(xf);
        let v = fade(yf);

        let xi0 = usize::try_from(xi & 255).unwrap_or(0);
        let yi0 = usize::try_from(yi & 255).unwrap_or(0);
        let xi1 = usize::try_from((xi + 1) & 255).unwrap_or(0);
        let yi1 = usize::try_from((yi + 1) & 255).unwrap_or(0);

        let g00 = self.perm[(self.perm[xi0] as usize + yi0) & 511] as usize;
        let g10 = self.perm[(self.perm[xi1] as usize + yi0) & 511] as usize;
        let g01 = self.perm[(self.perm[xi0] as usize + yi1) & 511] as usize;
        let g11 = self.perm[(self.perm[xi1] as usize + yi1) & 511] as usize;

        let d00 = self.grad_x[g00].mul_add(xf, self.grad_y[g00] * yf);
        let d10 = self.grad_x[g10].mul_add(xf - 1.0, self.grad_y[g10] * yf);
        let d01 = self.grad_x[g01].mul_add(xf, self.grad_y[g01] * (yf - 1.0));
        let d11 = self.grad_x[g11].mul_add(xf - 1.0, self.grad_y[g11] * (yf - 1.0));

        let ix0 = lerp(d00, d10, u);
        let ix1 = lerp(d01, d11, u);
        lerp(ix0, ix1, v)
    }

    /// Fractal (summed octaves with decreasing amplitude).
    fn fractal_2d(&self, x: f32, y: f32, octaves: u32) -> f32 {
        let mut total = 0.0_f32;
        let mut freq = 1.0_f32;
        let mut amp = 1.0_f32;
        let mut max_val = 0.0_f32;
        for _ in 0..octaves {
            let (sx, sy) = (x * freq, y * freq);
            if !sx.is_finite() || !sy.is_finite() || octave_is_negligible(amp, max_val) {
                break;
            }
            total = self.noise_2d(sx, sy).mul_add(amp, total);
            max_val += amp;
            freq *= 2.0;
            amp *= 0.5;
        }
        if max_val > 0.0 { total / max_val } else { 0.0 }
    }

    /// Turbulence (absolute value of octave sum).
    fn turbulence_2d(&self, x: f32, y: f32, octaves: u32) -> f32 {
        let mut total = 0.0_f32;
        let mut freq = 1.0_f32;
        let mut amp = 1.0_f32;
        let mut max_val = 0.0_f32;
        for _ in 0..octaves {
            let (sx, sy) = (x * freq, y * freq);
            if !sx.is_finite() || !sy.is_finite() || octave_is_negligible(amp, max_val) {
                break;
            }
            total = self.noise_2d(sx, sy).abs().mul_add(amp, total);
            max_val += amp;
            freq *= 2.0;
            amp *= 0.5;
        }
        if max_val > 0.0 {
            (total / max_val).clamp(0.0, 1.0)
        } else {
            0.0
        }
    }
}

/// Whether an octave of amplitude `amp` can no longer change a sum whose
/// weights so far add up to `max_val`.
///
/// Amplitudes halve per octave, so after about 25 octaves a further one is
/// below the resolution of an `f32` sum (and the octaves after it together
/// add less than it does). Stopping there bounds the work per sample
/// however many octaves were requested — up to 255 are accepted — while
/// changing the result by less than one part in ten million.
#[inline]
fn octave_is_negligible(amp: f32, max_val: f32) -> bool {
    amp < max_val * (f32::EPSILON / 2.0)
}

#[inline]
fn fade(t: f32) -> f32 {
    // Ken Perlin's improved fade: 6t^5 - 15t^4 + 10t^3
    t * t * t * t.mul_add(t.mul_add(6.0, -15.0), 10.0)
}

#[inline]
fn lerp(a: f32, b: f32, t: f32) -> f32 {
    (b - a).mul_add(t, a)
}

/// Largest octave count accepted (Skia's `kMaxOctaves`). Fewer are
/// evaluated per sample once they stop contributing (see
/// [`octave_is_negligible`]).
const MAX_PERLIN_OCTAVES: i32 = 255;

/// Perlin noise shader.
///
/// Corresponds to Skia's `SkPerlinNoiseShader`.
#[derive(Debug, Clone)]
pub struct PerlinNoiseShader {
    noise_type: NoiseType,
    base_frequency_x: Scalar,
    base_frequency_y: Scalar,
    num_octaves: i32,
    seed: Scalar,
    tile_size: Option<(i32, i32)>,
    #[cfg_attr(test, allow(dead_code))]
    generator: std::sync::OnceLock<PerlinNoiseGenerator>,
}

/// Type of Perlin noise.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum NoiseType {
    /// Fractal noise (smoother).
    FractalNoise,
    /// Turbulence (more chaotic).
    Turbulence,
}

/// An octave count kept to 0..=255 (`SkPerlinNoiseShader`'s `kMaxOctaves`),
/// which bounds the noise work per pixel.
const fn clamp_octaves(num_octaves: i32) -> i32 {
    if num_octaves < 0 {
        0
    } else if num_octaves > 255 {
        255
    } else {
        num_octaves
    }
}

impl PerlinNoiseShader {
    /// Create a fractal noise shader. `num_octaves` is kept to 0..=255
    /// (`SkPerlinNoiseShader`'s `kMaxOctaves`).
    #[must_use]
    pub const fn fractal_noise(
        base_frequency_x: Scalar,
        base_frequency_y: Scalar,
        num_octaves: i32,
        seed: Scalar,
    ) -> Self {
        Self {
            noise_type: NoiseType::FractalNoise,
            base_frequency_x,
            base_frequency_y,
            num_octaves: clamp_octaves(num_octaves),
            seed,
            tile_size: None,
            generator: std::sync::OnceLock::new(),
        }
    }

    /// Create a turbulence shader. `num_octaves` is kept to 0..=255
    /// (`SkPerlinNoiseShader`'s `kMaxOctaves`).
    #[must_use]
    pub const fn turbulence(
        base_frequency_x: Scalar,
        base_frequency_y: Scalar,
        num_octaves: i32,
        seed: Scalar,
    ) -> Self {
        Self {
            noise_type: NoiseType::Turbulence,
            base_frequency_x,
            base_frequency_y,
            num_octaves: clamp_octaves(num_octaves),
            seed,
            tile_size: None,
            generator: std::sync::OnceLock::new(),
        }
    }

    /// Set the tile size for seamless tiling (Skia's `stitchTiles`).
    ///
    /// The size is stored and serialized, but stitching is not implemented:
    /// noise is drawn unstitched, so tiles can show seams.
    #[must_use]
    pub const fn with_tile_size(mut self, width: i32, height: i32) -> Self {
        self.tile_size = Some((width, height));
        self
    }

    /// Get the noise type.
    #[inline]
    pub const fn noise_type(&self) -> NoiseType {
        self.noise_type
    }

    /// Get the base frequency X.
    #[inline]
    pub const fn base_frequency_x(&self) -> Scalar {
        self.base_frequency_x
    }

    /// Get the base frequency Y.
    #[inline]
    pub const fn base_frequency_y(&self) -> Scalar {
        self.base_frequency_y
    }

    /// Get the number of octaves.
    #[inline]
    pub const fn num_octaves(&self) -> i32 {
        self.num_octaves
    }

    /// Get the seed.
    #[inline]
    pub const fn seed(&self) -> Scalar {
        self.seed
    }

    /// Get the tile size set with [`Self::with_tile_size`], if any.
    #[inline]
    pub const fn tile_size(&self) -> Option<(i32, i32)> {
        self.tile_size
    }
}

impl Shader for PerlinNoiseShader {
    fn local_matrix(&self) -> Option<&Matrix> {
        None
    }

    fn is_opaque(&self) -> bool {
        // As SkPerlinNoiseShader, never: Skia's noise has an alpha channel
        // (the grayscale baseline here does not, but callers must not treat
        // src-over as src for it), and with no octaves it is transparent.
        false
    }

    fn shader_kind(&self) -> ShaderKind {
        ShaderKind::PerlinNoise
    }

    fn as_any(&self) -> Option<&dyn std::any::Any> {
        Some(self)
    }

    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "seed is only used to deterministically initialize the noise LCG; the float bit pattern is saturated into u32, no core cast helper covers f32->u32 and the exact numeric value carries no meaning beyond reproducibility"
    )]
    fn sample(&self, x: Scalar, y: Scalar) -> Color4f {
        // SkPerlinNoiseShader::MakeFractalNoise / MakeTurbulence with no
        // octaves: fractal noise collapses to transparent gray, turbulence
        // to transparent.
        if self.num_octaves <= 0 {
            return match self.noise_type {
                // kTransparentGray (0.5, 0.5, 0.5, 0.5) unpremultiplied;
                // sample returns premultiplied color.
                NoiseType::FractalNoise => Color4f::new(0.25, 0.25, 0.25, 0.5),
                NoiseType::Turbulence => Color4f::new(0.0, 0.0, 0.0, 0.0),
            };
        }
        let generator = self
            .generator
            .get_or_init(|| PerlinNoiseGenerator::new(self.seed as u32));
        let fx = x * self.base_frequency_x;
        let fy = y * self.base_frequency_y;
        // Bound the per-sample work: Skia rejects more than 255 octaves
        // (`SkPerlinNoiseShader::kMaxOctaves`); out-of-range counts clamp.
        let octaves = u32::try_from(self.num_octaves.clamp(1, MAX_PERLIN_OCTAVES)).unwrap_or(1);

        let value = match self.noise_type {
            NoiseType::FractalNoise => {
                // Map fractal noise from [-1, 1] to [0, 1]
                generator
                    .fractal_2d(fx, fy, octaves)
                    .mul_add(0.5, 0.5)
                    .clamp(0.0, 1.0)
            }
            NoiseType::Turbulence => generator.turbulence_2d(fx, fy, octaves),
        };

        // Return grayscale with full alpha. Skia uses separate per-channel noise
        // in production, but grayscale is an acceptable baseline.
        Color4f::new(value, value, value, 1.0)
    }

    fn serialize(&self) -> Option<Vec<u8>> {
        let mut buf = Vec::new();
        buf.push(SHADER_KIND_PERLIN_NOISE);

        // Noise type (1 byte)
        buf.push(match self.noise_type {
            NoiseType::FractalNoise => 0,
            NoiseType::Turbulence => 1,
        });

        // Base frequencies (8 bytes)
        buf.extend_from_slice(&self.base_frequency_x.to_le_bytes());
        buf.extend_from_slice(&self.base_frequency_y.to_le_bytes());

        // Number of octaves (4 bytes)
        buf.extend_from_slice(&self.num_octaves.to_le_bytes());

        // Seed (4 bytes)
        buf.extend_from_slice(&self.seed.to_le_bytes());

        // Tile size (1 byte present flag + 8 bytes if present)
        if let Some((width, height)) = self.tile_size {
            buf.push(1);
            buf.extend_from_slice(&width.to_le_bytes());
            buf.extend_from_slice(&height.to_le_bytes());
        } else {
            buf.push(0);
        }

        Some(buf)
    }
}

/// A boxed shader type.
pub type ShaderRef = Arc<dyn Shader>;

/// Whether every shader of the tree of [`LocalMatrixShader`]s and
/// [`ComposeShader`]s rooted at `root` lets the whole be opaque.
///
/// Walks the wrappers with an explicit stack instead of recursion: a host
/// can chain any number of them, and `is_opaque` must not overflow the
/// stack on a chain that sampling handles (by its depth limit).
fn tree_is_opaque(root: &dyn Shader) -> bool {
    let mut pending: Vec<&dyn Shader> = vec![root];
    while let Some(shader) = pending.pop() {
        let any = shader.as_any();
        if let Some(wrapper) = any.and_then(|a| a.downcast_ref::<LocalMatrixShader>()) {
            pending.push(wrapper.inner.as_ref());
        } else if let Some(compose) = any.and_then(|a| a.downcast_ref::<ComposeShader>()) {
            // With both children opaque the result alpha is 1 for every
            // mode except the ones that keep only what the other layer
            // does not cover, which come out fully transparent.
            if matches!(
                compose.blend_mode,
                crate::BlendMode::Clear
                    | crate::BlendMode::SrcOut
                    | crate::BlendMode::DstOut
                    | crate::BlendMode::Xor
            ) {
                return false;
            }
            pending.push(compose.outer.as_ref());
            pending.push(compose.inner.as_ref());
        } else if !shader.is_opaque() {
            return false;
        }
    }
    true
}

/// Local matrix wrapper shader.
///
/// Wraps another shader with a local transformation matrix.
/// Corresponds to Skia's `SkLocalMatrixShader`.
#[derive(Debug)]
pub struct LocalMatrixShader {
    inner: ShaderRef,
    matrix: Matrix,
}

impl LocalMatrixShader {
    /// Create a new local matrix shader.
    pub fn new(inner: ShaderRef, matrix: Matrix) -> Self {
        Self { inner, matrix }
    }

    /// Get the inner shader.
    #[inline]
    #[must_use]
    pub fn inner(&self) -> &ShaderRef {
        &self.inner
    }

    /// Get the matrix.
    #[inline]
    #[must_use]
    pub const fn matrix(&self) -> &Matrix {
        &self.matrix
    }
}

impl Shader for LocalMatrixShader {
    fn local_matrix(&self) -> Option<&Matrix> {
        Some(&self.matrix)
    }

    fn is_opaque(&self) -> bool {
        tree_is_opaque(self)
    }

    fn shader_kind(&self) -> ShaderKind {
        ShaderKind::LocalMatrix
    }

    fn as_any(&self) -> Option<&dyn std::any::Any> {
        Some(self)
    }

    fn sample(&self, x: Scalar, y: Scalar) -> Color4f {
        // Per the `Shader::sample` contract the caller has already removed
        // this shader's matrix (it is reported by `local_matrix()`), so it
        // must not be applied again here. Only the inner shader's own local
        // matrix, which no caller can see, remains to be applied.
        sample_with_local_matrix(self.inner.as_ref(), x, y)
    }

    fn serialize(&self) -> Option<Vec<u8>> {
        let mut buf = Vec::new();
        buf.push(SHADER_KIND_LOCAL_MATRIX);

        // Matrix (36 bytes)
        for v in &self.matrix.values {
            buf.extend_from_slice(&v.to_le_bytes());
        }

        // Inner shader (recursive)
        serialize_child_shader(&mut buf, &self.inner)?;

        Some(buf)
    }
}

/// Compose shader that chains two shaders together.
///
/// The compose shader applies the inner shader, then the outer shader.
#[derive(Debug)]
pub struct ComposeShader {
    outer: ShaderRef,
    inner: ShaderRef,
    blend_mode: crate::BlendMode,
}

impl ComposeShader {
    /// Create a new compose shader.
    pub fn new(outer: ShaderRef, inner: ShaderRef, blend_mode: crate::BlendMode) -> Self {
        Self {
            outer,
            inner,
            blend_mode,
        }
    }

    /// Get the outer shader.
    #[inline]
    #[must_use]
    pub fn outer(&self) -> &ShaderRef {
        &self.outer
    }

    /// Get the inner shader.
    #[inline]
    #[must_use]
    pub fn inner(&self) -> &ShaderRef {
        &self.inner
    }

    /// Get the blend mode.
    #[inline]
    #[must_use]
    pub const fn blend_mode(&self) -> crate::BlendMode {
        self.blend_mode
    }
}

impl Shader for ComposeShader {
    fn local_matrix(&self) -> Option<&Matrix> {
        None
    }

    fn is_opaque(&self) -> bool {
        tree_is_opaque(self)
    }

    fn shader_kind(&self) -> ShaderKind {
        ShaderKind::Compose
    }

    fn as_any(&self) -> Option<&dyn std::any::Any> {
        Some(self)
    }

    fn sample(&self, x: Scalar, y: Scalar) -> Color4f {
        // Children are sampled through their own local matrices.
        let dst = sample_with_local_matrix(self.inner.as_ref(), x, y);
        let src = sample_with_local_matrix(self.outer.as_ref(), x, y);
        self.blend_mode.apply(src, dst)
    }

    fn serialize(&self) -> Option<Vec<u8>> {
        let mut buf = Vec::new();
        buf.push(SHADER_KIND_COMPOSE);

        // Blend mode (1 byte)
        buf.push(self.blend_mode as u8);

        // Outer shader (recursive)
        serialize_child_shader(&mut buf, &self.outer)?;

        // Inner shader (recursive)
        serialize_child_shader(&mut buf, &self.inner)?;

        Some(buf)
    }
}

/// Empty shader that produces transparent pixels.
#[derive(Debug, Clone, Default)]
pub struct EmptyShader;

impl EmptyShader {
    /// Create an empty shader.
    #[must_use]
    pub const fn new() -> Self {
        Self
    }
}

impl Shader for EmptyShader {
    fn local_matrix(&self) -> Option<&Matrix> {
        None
    }

    fn is_opaque(&self) -> bool {
        false
    }

    fn shader_kind(&self) -> ShaderKind {
        ShaderKind::Empty
    }

    fn as_any(&self) -> Option<&dyn std::any::Any> {
        Some(self)
    }

    fn serialize(&self) -> Option<Vec<u8>> {
        Some(vec![SHADER_KIND_EMPTY])
    }
}

// =============================================================================
// Deserialization
// =============================================================================

/// Every [`ColorType`](skia_rs_core::color::ColorType) variant, for the
/// serialized-tag mapping below.
///
/// Must list each variant once: [`color_type_tag`] matches exhaustively, so
/// adding a variant upstream fails to compile there, and the variant then
/// has to be added here too for it to round-trip.
const ALL_COLOR_TYPES: [skia_rs_core::color::ColorType; 24] = {
    use skia_rs_core::color::ColorType as C;
    [
        C::Unknown,
        C::Alpha8,
        C::Rgb565,
        C::Argb4444,
        C::Rgba8888,
        C::Rgb888x,
        C::Bgra8888,
        C::Rgba1010102,
        C::Bgra1010102,
        C::Rgb101010x,
        C::Bgr101010x,
        C::Gray8,
        C::RgbaF16,
        C::RgbaF16Norm,
        C::RgbaF32,
        C::R8Unorm,
        C::A16Float,
        C::R16G16Float,
        C::A16Unorm,
        C::R16G16Unorm,
        C::R16G16B16A16Unorm,
        C::Srgba8888,
        C::R8Unorm2,
        C::Rgb888,
    ]
};

/// Byte written for a color type in serialized image shaders.
///
/// The tags are part of the serialized format and therefore spelled out
/// here rather than taken from the enum's discriminants.
const fn color_type_tag(color_type: skia_rs_core::color::ColorType) -> u8 {
    use skia_rs_core::color::ColorType as C;
    match color_type {
        C::Unknown => 0,
        C::Alpha8 => 1,
        C::Rgb565 => 2,
        C::Argb4444 => 3,
        C::Rgba8888 => 4,
        C::Rgb888x => 5,
        C::Bgra8888 => 6,
        C::Rgba1010102 => 7,
        C::Bgra1010102 => 8,
        C::Rgb101010x => 9,
        C::Bgr101010x => 10,
        C::Gray8 => 11,
        C::RgbaF16 => 12,
        C::RgbaF16Norm => 13,
        C::RgbaF32 => 14,
        C::R8Unorm => 15,
        C::A16Float => 16,
        C::R16G16Float => 17,
        C::A16Unorm => 18,
        C::R16G16Unorm => 19,
        C::R16G16B16A16Unorm => 20,
        C::Srgba8888 => 21,
        C::R8Unorm2 => 22,
        C::Rgb888 => 23,
    }
}

/// Inverse of [`color_type_tag`]: `None` for a byte that is no color type.
fn color_type_from_tag(tag: u8) -> Option<skia_rs_core::color::ColorType> {
    ALL_COLOR_TYPES
        .iter()
        .copied()
        .find(|&color_type| color_type_tag(color_type) == tag)
}

/// Deserialize a shader from bytes.
///
/// Returns `None` if the data is invalid, the shader type is unsupported,
/// or child shaders nest deeper than `MAX_SHADER_DEPTH`.
pub(crate) fn deserialize_shader(bytes: &[u8], offset: &mut usize) -> Option<ShaderRef> {
    deserialize_shader_at_depth(bytes, offset, 0)
}

/// The longest chain of nested shaders [`deserialize_shader`] reads; longer
/// input is rejected rather than risking stack overflow.
const MAX_SHADER_DEPTH: usize = 64;

/// Maximum nesting of serialized shaders/filters accepted on read: the
/// levels below the outermost object of a [`MAX_SHADER_DEPTH`]-long chain.
///
/// Decoding is recursive, so untrusted input must not be able to choose the
/// recursion depth. `serialize` refuses anything nested deeper (see
/// [`serialize_nested`]), so what is written can always be read back.
pub(crate) const MAX_DESERIALIZE_DEPTH: usize = MAX_SHADER_DEPTH - 1;

/// Overflow-safe check that `len` bytes are available at `offset`.
#[inline]
pub(crate) fn has_bytes(bytes: &[u8], offset: usize, len: usize) -> bool {
    bytes
        .len()
        .checked_sub(offset)
        .is_some_and(|remaining| len <= remaining)
}

/// [`deserialize_shader`] with an explicit nesting depth.
fn deserialize_shader_at_depth(
    bytes: &[u8],
    offset: &mut usize,
    depth: usize,
) -> Option<ShaderRef> {
    if depth > MAX_DESERIALIZE_DEPTH || *offset >= bytes.len() {
        return None;
    }
    let kind = bytes[*offset];
    *offset += 1;

    match kind {
        SHADER_KIND_COLOR => deserialize_color_shader(bytes, offset),
        SHADER_KIND_LINEAR_GRADIENT => deserialize_linear_gradient(bytes, offset),
        SHADER_KIND_RADIAL_GRADIENT => deserialize_radial_gradient(bytes, offset),
        SHADER_KIND_SWEEP_GRADIENT => deserialize_sweep_gradient(bytes, offset),
        SHADER_KIND_TWO_POINT_CONICAL => deserialize_two_point_conical(bytes, offset),
        SHADER_KIND_IMAGE => deserialize_image_shader(bytes, offset),
        SHADER_KIND_PERLIN_NOISE => deserialize_perlin_noise(bytes, offset),
        SHADER_KIND_BLEND => deserialize_blend_shader(bytes, offset, depth),
        SHADER_KIND_LOCAL_MATRIX => deserialize_local_matrix_shader(bytes, offset, depth),
        SHADER_KIND_COMPOSE => deserialize_compose_shader(bytes, offset, depth),
        SHADER_KIND_EMPTY => Some(Arc::new(EmptyShader::new())),
        _ => None, // Unknown shader kind
    }
}

/// Helper to read a child shader (recursively), one level below `depth`.
fn deserialize_child_shader(bytes: &[u8], offset: &mut usize, depth: usize) -> Option<ShaderRef> {
    if *offset >= bytes.len() {
        return None;
    }
    let present = bytes[*offset];
    *offset += 1;

    // 0 is absent; anything but 1 is malformed (not a present child).
    if present != 1 {
        return None;
    }

    // Read length
    if *offset + 4 > bytes.len() {
        return None;
    }
    let len = u32::from_le_bytes([
        bytes[*offset],
        bytes[*offset + 1],
        bytes[*offset + 2],
        bytes[*offset + 3],
    ]) as usize;
    *offset += 4;

    if !has_bytes(bytes, *offset, len) {
        return None;
    }

    let child_bytes = &bytes[*offset..*offset + len];
    *offset += len;

    let mut child_offset = 0;
    deserialize_shader_at_depth(child_bytes, &mut child_offset, depth + 1)
}

/// Helper to deserialize common gradient data.
/// Colors, optional explicit positions, tile mode, flags, and optional
/// local matrix, as decoded from common gradient serialization data.
type GradientCommonData = (
    Vec<Color4f>,
    Option<Vec<Scalar>>,
    TileMode,
    GradientFlags,
    Option<Matrix>,
);

#[allow(
    clippy::too_many_lines,
    reason = "sequentially decodes each serialized gradient field in the same order serialize_gradient_common wrote them; splitting would obscure that pairing"
)]
fn deserialize_gradient_common(bytes: &[u8], offset: &mut usize) -> Option<GradientCommonData> {
    // Tile mode (1 byte)
    if *offset >= bytes.len() {
        return None;
    }
    let tile_mode = match bytes[*offset] {
        0 => TileMode::Clamp,
        1 => TileMode::Repeat,
        2 => TileMode::Mirror,
        3 => TileMode::Decal,
        _ => return None,
    };
    *offset += 1;

    // Flags (4 bytes)
    if *offset + 4 > bytes.len() {
        return None;
    }
    let flags = GradientFlags::from_bits_truncate(u32::from_le_bytes([
        bytes[*offset],
        bytes[*offset + 1],
        bytes[*offset + 2],
        bytes[*offset + 3],
    ]));
    *offset += 4;

    // Colors count (4 bytes)
    if *offset + 4 > bytes.len() {
        return None;
    }
    let color_count = u32::from_le_bytes([
        bytes[*offset],
        bytes[*offset + 1],
        bytes[*offset + 2],
        bytes[*offset + 3],
    ]) as usize;
    *offset += 4;

    // Colors (16 bytes each)
    if !color_count
        .checked_mul(16)
        .is_some_and(|n| has_bytes(bytes, *offset, n))
    {
        return None;
    }
    let mut colors = Vec::with_capacity(color_count);
    for _ in 0..color_count {
        let r = f32::from_le_bytes([
            bytes[*offset],
            bytes[*offset + 1],
            bytes[*offset + 2],
            bytes[*offset + 3],
        ]);
        let g = f32::from_le_bytes([
            bytes[*offset + 4],
            bytes[*offset + 5],
            bytes[*offset + 6],
            bytes[*offset + 7],
        ]);
        let b = f32::from_le_bytes([
            bytes[*offset + 8],
            bytes[*offset + 9],
            bytes[*offset + 10],
            bytes[*offset + 11],
        ]);
        let a = f32::from_le_bytes([
            bytes[*offset + 12],
            bytes[*offset + 13],
            bytes[*offset + 14],
            bytes[*offset + 15],
        ]);
        colors.push(Color4f::new(r, g, b, a));
        *offset += 16;
    }

    // Positions (1 byte present flag + data)
    if *offset >= bytes.len() {
        return None;
    }
    let positions_present = bytes[*offset];
    *offset += 1;
    if positions_present > 1 {
        return None;
    }
    let positions = if positions_present == 1 {
        if !color_count
            .checked_mul(4)
            .is_some_and(|n| has_bytes(bytes, *offset, n))
        {
            return None;
        }
        let mut pos_vec = Vec::with_capacity(color_count);
        for _ in 0..color_count {
            let pos = f32::from_le_bytes([
                bytes[*offset],
                bytes[*offset + 1],
                bytes[*offset + 2],
                bytes[*offset + 3],
            ]);
            pos_vec.push(pos);
            *offset += 4;
        }
        Some(pos_vec)
    } else {
        None
    };

    // Local matrix (1 byte present flag + 36 bytes)
    if *offset >= bytes.len() {
        return None;
    }
    let matrix_present = bytes[*offset];
    *offset += 1;
    if matrix_present > 1 {
        return None;
    }
    let local_matrix = if matrix_present == 1 {
        if *offset + 36 > bytes.len() {
            return None;
        }
        let mut m = Matrix::identity();
        for v in &mut m.values {
            *v = f32::from_le_bytes([
                bytes[*offset],
                bytes[*offset + 1],
                bytes[*offset + 2],
                bytes[*offset + 3],
            ]);
            *offset += 4;
        }
        Some(m)
    } else {
        None
    };

    Some((colors, positions, tile_mode, flags, local_matrix))
}

fn deserialize_color_shader(bytes: &[u8], offset: &mut usize) -> Option<ShaderRef> {
    if *offset + 16 > bytes.len() {
        return None;
    }
    let r = f32::from_le_bytes([
        bytes[*offset],
        bytes[*offset + 1],
        bytes[*offset + 2],
        bytes[*offset + 3],
    ]);
    let g = f32::from_le_bytes([
        bytes[*offset + 4],
        bytes[*offset + 5],
        bytes[*offset + 6],
        bytes[*offset + 7],
    ]);
    let b = f32::from_le_bytes([
        bytes[*offset + 8],
        bytes[*offset + 9],
        bytes[*offset + 10],
        bytes[*offset + 11],
    ]);
    let a = f32::from_le_bytes([
        bytes[*offset + 12],
        bytes[*offset + 13],
        bytes[*offset + 14],
        bytes[*offset + 15],
    ]);
    *offset += 16;
    Some(Arc::new(ColorShader::new(Color4f::new(r, g, b, a))))
}

fn deserialize_linear_gradient(bytes: &[u8], offset: &mut usize) -> Option<ShaderRef> {
    // Start point (8 bytes)
    if *offset + 8 > bytes.len() {
        return None;
    }
    let start_x = f32::from_le_bytes([
        bytes[*offset],
        bytes[*offset + 1],
        bytes[*offset + 2],
        bytes[*offset + 3],
    ]);
    let start_y = f32::from_le_bytes([
        bytes[*offset + 4],
        bytes[*offset + 5],
        bytes[*offset + 6],
        bytes[*offset + 7],
    ]);
    *offset += 8;

    // End point (8 bytes)
    if *offset + 8 > bytes.len() {
        return None;
    }
    let end_x = f32::from_le_bytes([
        bytes[*offset],
        bytes[*offset + 1],
        bytes[*offset + 2],
        bytes[*offset + 3],
    ]);
    let end_y = f32::from_le_bytes([
        bytes[*offset + 4],
        bytes[*offset + 5],
        bytes[*offset + 6],
        bytes[*offset + 7],
    ]);
    *offset += 8;

    // Common gradient data
    let (colors, positions, tile_mode, flags, local_matrix) =
        deserialize_gradient_common(bytes, offset)?;

    let mut gradient = LinearGradient::new(
        Point::new(start_x, start_y),
        Point::new(end_x, end_y),
        colors,
        positions,
        tile_mode,
    )
    .with_flags(flags);

    if let Some(matrix) = local_matrix {
        gradient = gradient.with_local_matrix(matrix);
    }

    Some(Arc::new(gradient))
}

fn deserialize_radial_gradient(bytes: &[u8], offset: &mut usize) -> Option<ShaderRef> {
    // Center point (8 bytes)
    if *offset + 8 > bytes.len() {
        return None;
    }
    let center_x = f32::from_le_bytes([
        bytes[*offset],
        bytes[*offset + 1],
        bytes[*offset + 2],
        bytes[*offset + 3],
    ]);
    let center_y = f32::from_le_bytes([
        bytes[*offset + 4],
        bytes[*offset + 5],
        bytes[*offset + 6],
        bytes[*offset + 7],
    ]);
    *offset += 8;

    // Radius (4 bytes)
    if *offset + 4 > bytes.len() {
        return None;
    }
    let radius = f32::from_le_bytes([
        bytes[*offset],
        bytes[*offset + 1],
        bytes[*offset + 2],
        bytes[*offset + 3],
    ]);
    *offset += 4;

    // Common gradient data
    let (colors, positions, tile_mode, flags, local_matrix) =
        deserialize_gradient_common(bytes, offset)?;

    let mut gradient = RadialGradient::new(
        Point::new(center_x, center_y),
        radius,
        colors,
        positions,
        tile_mode,
    )
    .with_flags(flags);

    if let Some(matrix) = local_matrix {
        gradient = gradient.with_local_matrix(matrix);
    }

    Some(Arc::new(gradient))
}

fn deserialize_sweep_gradient(bytes: &[u8], offset: &mut usize) -> Option<ShaderRef> {
    // Center point (8 bytes)
    if *offset + 8 > bytes.len() {
        return None;
    }
    let center_x = f32::from_le_bytes([
        bytes[*offset],
        bytes[*offset + 1],
        bytes[*offset + 2],
        bytes[*offset + 3],
    ]);
    let center_y = f32::from_le_bytes([
        bytes[*offset + 4],
        bytes[*offset + 5],
        bytes[*offset + 6],
        bytes[*offset + 7],
    ]);
    *offset += 8;

    // Start and end angles (8 bytes)
    if *offset + 8 > bytes.len() {
        return None;
    }
    let start_angle = f32::from_le_bytes([
        bytes[*offset],
        bytes[*offset + 1],
        bytes[*offset + 2],
        bytes[*offset + 3],
    ]);
    let end_angle = f32::from_le_bytes([
        bytes[*offset + 4],
        bytes[*offset + 5],
        bytes[*offset + 6],
        bytes[*offset + 7],
    ]);
    *offset += 8;

    // Common gradient data
    let (colors, positions, tile_mode, flags, local_matrix) =
        deserialize_gradient_common(bytes, offset)?;

    let mut gradient = SweepGradient::new(
        Point::new(center_x, center_y),
        start_angle,
        end_angle,
        colors,
        positions,
        tile_mode,
    )
    .with_flags(flags);

    if let Some(matrix) = local_matrix {
        gradient = gradient.with_local_matrix(matrix);
    }

    Some(Arc::new(gradient))
}

fn deserialize_two_point_conical(bytes: &[u8], offset: &mut usize) -> Option<ShaderRef> {
    // Start center and radius (12 bytes)
    if *offset + 12 > bytes.len() {
        return None;
    }
    let start_x = f32::from_le_bytes([
        bytes[*offset],
        bytes[*offset + 1],
        bytes[*offset + 2],
        bytes[*offset + 3],
    ]);
    let start_y = f32::from_le_bytes([
        bytes[*offset + 4],
        bytes[*offset + 5],
        bytes[*offset + 6],
        bytes[*offset + 7],
    ]);
    let start_radius = f32::from_le_bytes([
        bytes[*offset + 8],
        bytes[*offset + 9],
        bytes[*offset + 10],
        bytes[*offset + 11],
    ]);
    *offset += 12;

    // End center and radius (12 bytes)
    if *offset + 12 > bytes.len() {
        return None;
    }
    let end_x = f32::from_le_bytes([
        bytes[*offset],
        bytes[*offset + 1],
        bytes[*offset + 2],
        bytes[*offset + 3],
    ]);
    let end_y = f32::from_le_bytes([
        bytes[*offset + 4],
        bytes[*offset + 5],
        bytes[*offset + 6],
        bytes[*offset + 7],
    ]);
    let end_radius = f32::from_le_bytes([
        bytes[*offset + 8],
        bytes[*offset + 9],
        bytes[*offset + 10],
        bytes[*offset + 11],
    ]);
    *offset += 12;

    // Common gradient data
    let (colors, positions, tile_mode, flags, local_matrix) =
        deserialize_gradient_common(bytes, offset)?;

    let mut gradient = TwoPointConicalGradient::new(
        Point::new(start_x, start_y),
        start_radius,
        Point::new(end_x, end_y),
        end_radius,
        colors,
        positions,
        tile_mode,
    )
    .with_flags(flags);

    if let Some(matrix) = local_matrix {
        gradient = gradient.with_local_matrix(matrix);
    }

    Some(Arc::new(gradient))
}

#[allow(
    clippy::too_many_lines,
    reason = "sequentially decodes each serialized ImageShader field in wire order; splitting would obscure that pairing with serialize()"
)]
fn deserialize_image_shader(bytes: &[u8], offset: &mut usize) -> Option<ShaderRef> {
    // Bounds (16 bytes)
    if *offset + 16 > bytes.len() {
        return None;
    }
    let left = f32::from_le_bytes([
        bytes[*offset],
        bytes[*offset + 1],
        bytes[*offset + 2],
        bytes[*offset + 3],
    ]);
    let top = f32::from_le_bytes([
        bytes[*offset + 4],
        bytes[*offset + 5],
        bytes[*offset + 6],
        bytes[*offset + 7],
    ]);
    let right = f32::from_le_bytes([
        bytes[*offset + 8],
        bytes[*offset + 9],
        bytes[*offset + 10],
        bytes[*offset + 11],
    ]);
    let bottom = f32::from_le_bytes([
        bytes[*offset + 12],
        bytes[*offset + 13],
        bytes[*offset + 14],
        bytes[*offset + 15],
    ]);
    *offset += 16;

    // Tile modes (2 bytes)
    if *offset + 2 > bytes.len() {
        return None;
    }
    let tile_mode_x = match bytes[*offset] {
        0 => TileMode::Clamp,
        1 => TileMode::Repeat,
        2 => TileMode::Mirror,
        3 => TileMode::Decal,
        _ => return None,
    };
    let tile_mode_y = match bytes[*offset + 1] {
        0 => TileMode::Clamp,
        1 => TileMode::Repeat,
        2 => TileMode::Mirror,
        3 => TileMode::Decal,
        _ => return None,
    };
    *offset += 2;

    // Sampling options (2 bytes)
    if *offset + 2 > bytes.len() {
        return None;
    }
    let filter = match bytes[*offset] {
        0 => FilterMode::Nearest,
        1 => FilterMode::Linear,
        _ => return None,
    };
    let mipmap = match bytes[*offset + 1] {
        0 => MipmapMode::None,
        1 => MipmapMode::Nearest,
        2 => MipmapMode::Linear,
        _ => return None,
    };
    *offset += 2;

    // Local matrix (1 byte present flag + 36 bytes)
    if *offset >= bytes.len() {
        return None;
    }
    let matrix_present = bytes[*offset];
    *offset += 1;
    if matrix_present > 1 {
        return None;
    }
    let local_matrix = if matrix_present == 1 {
        if *offset + 36 > bytes.len() {
            return None;
        }
        let mut m = Matrix::identity();
        for v in &mut m.values {
            *v = f32::from_le_bytes([
                bytes[*offset],
                bytes[*offset + 1],
                bytes[*offset + 2],
                bytes[*offset + 3],
            ]);
            *offset += 4;
        }
        Some(m)
    } else {
        None
    };

    // Image info and pixel data (if present)
    if *offset >= bytes.len() {
        return None;
    }
    let image_present = bytes[*offset];
    *offset += 1;

    if image_present > 1 {
        return None;
    }

    let (pixels, image_info) = if image_present == 1 {
        // ImageInfo fields: width (4) + height (4) + color type (1) +
        // alpha type (1).
        if !has_bytes(bytes, *offset, 10) {
            return None;
        }
        let width = i32::from_le_bytes([
            bytes[*offset],
            bytes[*offset + 1],
            bytes[*offset + 2],
            bytes[*offset + 3],
        ]);
        let height = i32::from_le_bytes([
            bytes[*offset + 4],
            bytes[*offset + 5],
            bytes[*offset + 6],
            bytes[*offset + 7],
        ]);
        let color_type = color_type_from_tag(bytes[*offset + 8])?;
        let alpha_type = match bytes[*offset + 9] {
            0 => skia_rs_core::color::AlphaType::Unknown,
            1 => skia_rs_core::color::AlphaType::Opaque,
            2 => skia_rs_core::color::AlphaType::Premul,
            3 => skia_rs_core::color::AlphaType::Unpremul,
            _ => return None,
        };
        *offset += 10;

        // Pixel data length + data
        if *offset + 4 > bytes.len() {
            return None;
        }
        let pixel_len = u32::from_le_bytes([
            bytes[*offset],
            bytes[*offset + 1],
            bytes[*offset + 2],
            bytes[*offset + 3],
        ]) as usize;
        *offset += 4;

        if !has_bytes(bytes, *offset, pixel_len) {
            return None;
        }
        let pixel_data = bytes[*offset..*offset + pixel_len].to_vec();
        *offset += pixel_len;

        let info =
            skia_rs_core::pixel::ImageInfo::new(width, height, color_type, alpha_type).ok()?;
        (Some(Arc::new(pixel_data)), Some(info))
    } else {
        (None, None)
    };

    Some(Arc::new(ImageShader {
        bounds: Rect::from_xywh(left, top, right - left, bottom - top),
        tile_mode_x,
        tile_mode_y,
        sampling: SamplingOptions { filter, mipmap },
        local_matrix,
        pixels,
        image_info,
    }))
}

fn deserialize_perlin_noise(bytes: &[u8], offset: &mut usize) -> Option<ShaderRef> {
    // Noise type (1 byte)
    if *offset >= bytes.len() {
        return None;
    }
    let noise_type = match bytes[*offset] {
        0 => NoiseType::FractalNoise,
        1 => NoiseType::Turbulence,
        _ => return None,
    };
    *offset += 1;

    // Base frequencies (8 bytes)
    if *offset + 8 > bytes.len() {
        return None;
    }
    let base_frequency_x = f32::from_le_bytes([
        bytes[*offset],
        bytes[*offset + 1],
        bytes[*offset + 2],
        bytes[*offset + 3],
    ]);
    let base_frequency_y = f32::from_le_bytes([
        bytes[*offset + 4],
        bytes[*offset + 5],
        bytes[*offset + 6],
        bytes[*offset + 7],
    ]);
    *offset += 8;

    // Number of octaves (4 bytes)
    if *offset + 4 > bytes.len() {
        return None;
    }
    let num_octaves = i32::from_le_bytes([
        bytes[*offset],
        bytes[*offset + 1],
        bytes[*offset + 2],
        bytes[*offset + 3],
    ]);
    *offset += 4;
    // Bounded to SkPerlinNoiseShader's 0..=kMaxOctaves (255), as drawing
    // clamps it, so a crafted count cannot run unbounded work.
    let num_octaves = clamp_octaves(num_octaves);

    // Seed (4 bytes)
    if *offset + 4 > bytes.len() {
        return None;
    }
    let seed = f32::from_le_bytes([
        bytes[*offset],
        bytes[*offset + 1],
        bytes[*offset + 2],
        bytes[*offset + 3],
    ]);
    *offset += 4;

    // Tile size (1 byte present flag + 8 bytes)
    if *offset >= bytes.len() {
        return None;
    }
    let tile_present = bytes[*offset];
    *offset += 1;
    if tile_present > 1 {
        return None;
    }
    let tile_size = if tile_present == 1 {
        if *offset + 8 > bytes.len() {
            return None;
        }
        let width = i32::from_le_bytes([
            bytes[*offset],
            bytes[*offset + 1],
            bytes[*offset + 2],
            bytes[*offset + 3],
        ]);
        let height = i32::from_le_bytes([
            bytes[*offset + 4],
            bytes[*offset + 5],
            bytes[*offset + 6],
            bytes[*offset + 7],
        ]);
        *offset += 8;
        Some((width, height))
    } else {
        None
    };

    let mut shader = PerlinNoiseShader {
        noise_type,
        base_frequency_x,
        base_frequency_y,
        num_octaves,
        seed,
        tile_size: None,
        generator: std::sync::OnceLock::new(),
    };

    if let Some((w, h)) = tile_size {
        shader = shader.with_tile_size(w, h);
    }

    Some(Arc::new(shader))
}

fn deserialize_blend_shader(bytes: &[u8], offset: &mut usize, depth: usize) -> Option<ShaderRef> {
    // Blend mode (1 byte)
    if *offset >= bytes.len() {
        return None;
    }
    let blend_mode = crate::BlendMode::from_u8(bytes[*offset])?;
    *offset += 1;

    // Src shader (recursive)
    let src = deserialize_child_shader(bytes, offset, depth)?;

    // Dst shader (recursive)
    let dst = deserialize_child_shader(bytes, offset, depth)?;

    Some(Arc::new(BlendShader::new(blend_mode, dst, src)))
}

fn deserialize_local_matrix_shader(
    bytes: &[u8],
    offset: &mut usize,
    depth: usize,
) -> Option<ShaderRef> {
    // Matrix (36 bytes)
    if *offset + 36 > bytes.len() {
        return None;
    }
    let mut matrix = Matrix::identity();
    for v in &mut matrix.values {
        *v = f32::from_le_bytes([
            bytes[*offset],
            bytes[*offset + 1],
            bytes[*offset + 2],
            bytes[*offset + 3],
        ]);
        *offset += 4;
    }

    // Inner shader (recursive)
    let inner = deserialize_child_shader(bytes, offset, depth)?;

    Some(Arc::new(LocalMatrixShader::new(inner, matrix)))
}

fn deserialize_compose_shader(bytes: &[u8], offset: &mut usize, depth: usize) -> Option<ShaderRef> {
    // Blend mode (1 byte)
    if *offset >= bytes.len() {
        return None;
    }
    let blend_mode = crate::BlendMode::from_u8(bytes[*offset])?;
    *offset += 1;

    // Outer shader (recursive)
    let outer = deserialize_child_shader(bytes, offset, depth)?;

    // Inner shader (recursive)
    let inner = deserialize_child_shader(bytes, offset, depth)?;

    Some(Arc::new(ComposeShader::new(outer, inner, blend_mode)))
}

/// Convenience functions for creating shaders.
pub mod shaders {
    use super::{
        Arc, BlendShader, Color4f, ColorShader, ComposeShader, EmptyShader, LinearGradient,
        LocalMatrixShader, Matrix, PerlinNoiseShader, Point, RadialGradient, Scalar, ShaderRef,
        SweepGradient, TileMode, TwoPointConicalGradient,
    };

    /// Create a solid color shader.
    #[must_use]
    pub fn color(color: Color4f) -> ShaderRef {
        Arc::new(ColorShader::new(color))
    }

    /// Create a linear gradient shader.
    #[must_use]
    pub fn linear_gradient(
        start: Point,
        end: Point,
        colors: Vec<Color4f>,
        positions: Option<Vec<Scalar>>,
        tile_mode: TileMode,
    ) -> ShaderRef {
        Arc::new(LinearGradient::new(
            start, end, colors, positions, tile_mode,
        ))
    }

    /// Create a radial gradient shader.
    #[must_use]
    pub fn radial_gradient(
        center: Point,
        radius: Scalar,
        colors: Vec<Color4f>,
        positions: Option<Vec<Scalar>>,
        tile_mode: TileMode,
    ) -> ShaderRef {
        Arc::new(RadialGradient::new(
            center, radius, colors, positions, tile_mode,
        ))
    }

    /// Create a sweep gradient shader.
    #[must_use]
    pub fn sweep_gradient(
        center: Point,
        start_angle: Scalar,
        end_angle: Scalar,
        colors: Vec<Color4f>,
        positions: Option<Vec<Scalar>>,
        tile_mode: TileMode,
    ) -> ShaderRef {
        Arc::new(SweepGradient::new(
            center,
            start_angle,
            end_angle,
            colors,
            positions,
            tile_mode,
        ))
    }

    /// Create a two-point conical gradient shader.
    #[must_use]
    pub fn two_point_conical_gradient(
        start_center: Point,
        start_radius: Scalar,
        end_center: Point,
        end_radius: Scalar,
        colors: Vec<Color4f>,
        positions: Option<Vec<Scalar>>,
        tile_mode: TileMode,
    ) -> ShaderRef {
        Arc::new(TwoPointConicalGradient::new(
            start_center,
            start_radius,
            end_center,
            end_radius,
            colors,
            positions,
            tile_mode,
        ))
    }

    /// Create a blend shader.
    pub fn blend(blend_mode: crate::BlendMode, dst: ShaderRef, src: ShaderRef) -> ShaderRef {
        Arc::new(BlendShader::new(blend_mode, dst, src))
    }

    /// Create a fractal noise shader.
    #[must_use]
    pub fn fractal_noise(
        base_frequency_x: Scalar,
        base_frequency_y: Scalar,
        num_octaves: i32,
        seed: Scalar,
    ) -> ShaderRef {
        Arc::new(PerlinNoiseShader::fractal_noise(
            base_frequency_x,
            base_frequency_y,
            num_octaves,
            seed,
        ))
    }

    /// Create a turbulence shader.
    #[must_use]
    pub fn turbulence(
        base_frequency_x: Scalar,
        base_frequency_y: Scalar,
        num_octaves: i32,
        seed: Scalar,
    ) -> ShaderRef {
        Arc::new(PerlinNoiseShader::turbulence(
            base_frequency_x,
            base_frequency_y,
            num_octaves,
            seed,
        ))
    }

    /// Wrap a shader with a local matrix transformation.
    pub fn with_local_matrix(shader: ShaderRef, matrix: Matrix) -> ShaderRef {
        Arc::new(LocalMatrixShader::new(shader, matrix))
    }

    /// Compose two shaders together.
    pub fn compose(outer: ShaderRef, inner: ShaderRef, blend_mode: crate::BlendMode) -> ShaderRef {
        Arc::new(ComposeShader::new(outer, inner, blend_mode))
    }

    /// Create an empty (transparent) shader.
    #[must_use]
    pub fn empty() -> ShaderRef {
        Arc::new(EmptyShader::new())
    }
}

#[cfg(test)]
#[allow(
    clippy::float_cmp,
    reason = "tests assert exact expected values (e.g. transparent alpha == 0.0), not tolerance comparisons"
)]
mod tests {
    use super::*;

    #[test]
    fn image_pixel_reads_never_overflow() {
        // Huge dimensions, a tiny buffer and negative coordinates read as
        // transparent instead of overflowing.
        // i32::MAX squared times 4 bytes overflows usize on 32-bit targets
        // and runs past the buffer everywhere.
        let info = skia_rs_core::pixel::ImageInfo::new(
            i32::MAX,
            i32::MAX,
            skia_rs_core::color::ColorType::Rgba8888,
            skia_rs_core::color::AlphaType::Premul,
        )
        .unwrap();
        let clear = Color4f::new(0.0, 0.0, 0.0, 0.0);
        assert_eq!(
            read_pixel_rgba8(&[0; 16], &info, i32::MAX - 1, i32::MAX - 1),
            clear
        );
        assert_eq!(read_pixel_rgba8(&[0; 16], &info, -1, 0), clear);
        // An in-bounds read still lands on the right texel: (1, 0) of a
        // 2-wide image is bytes 4..8.
        let small = skia_rs_core::pixel::ImageInfo::new(
            2,
            1,
            skia_rs_core::color::ColorType::Rgba8888,
            skia_rs_core::color::AlphaType::Premul,
        )
        .unwrap();
        let texel = read_pixel_rgba8(&[0, 0, 0, 0, 255, 0, 0, 255], &small, 1, 0);
        assert_eq!(texel, Color4f::new(1.0, 0.0, 0.0, 1.0));
    }

    #[test]
    fn rgb888_texels_are_read() {
        let info = skia_rs_core::pixel::ImageInfo::new(
            2,
            1,
            skia_rs_core::color::ColorType::Rgb888,
            skia_rs_core::color::AlphaType::Opaque,
        )
        .unwrap();
        // Three bytes per pixel: the second pixel starts at byte 3.
        let c = read_pixel_rgba8(&[0, 0, 0, 255, 0, 0], &info, 1, 0);
        assert_eq!(c, Color4f::new(1.0, 0.0, 0.0, 1.0));
    }

    #[test]
    fn unpremultiplied_image_texels_are_premultiplied() {
        let info = skia_rs_core::pixel::ImageInfo::new(
            1,
            1,
            skia_rs_core::color::ColorType::Rgba8888,
            skia_rs_core::color::AlphaType::Unpremul,
        )
        .unwrap();
        let c = premultiply_sampled(&info, read_pixel_rgba8(&[255, 0, 0, 128], &info, 0, 0));
        let half = 128.0 / 255.0;
        assert!(
            (c.r - half).abs() < 1e-6 && c.g == 0.0 && (c.a - half).abs() < 1e-6,
            "{c:?}"
        );
        // Linear filtering mixes the stored texels, then premultiplies (as
        // SkImageShader): transparent red and opaque blue halfway give
        // (0.5, 0, 0.5, 0.5) premultiplied to (0.25, 0, 0.25, 0.5).
        let info = skia_rs_core::pixel::ImageInfo::new(
            2,
            1,
            skia_rs_core::color::ColorType::Rgba8888,
            skia_rs_core::color::AlphaType::Unpremul,
        )
        .unwrap();
        let shader = ImageShader::with_pixels(
            Arc::new(vec![255, 0, 0, 0, 0, 0, 255, 255]),
            info,
            TileMode::Clamp,
            TileMode::Clamp,
            SamplingOptions::LINEAR,
        );
        let c = shader.sample(1.0, 0.5);
        let close = |a: f32, b: f32| (a - b).abs() < 1e-6;
        assert!(
            close(c.r, 0.25) && c.g == 0.0 && close(c.b, 0.25) && close(c.a, 0.5),
            "{c:?}"
        );
    }

    #[test]
    fn perlin_noise_with_many_octaves_stays_finite() {
        let noise = PerlinNoiseShader::fractal_noise(0.05, 0.05, 255, 0.0);
        let c = noise.sample(100.0, 100.0);
        assert!(c.r.is_finite() && (0.0..=1.0).contains(&c.r), "{c:?}");
        assert!(!noise.is_opaque());
        assert!(!PerlinNoiseShader::turbulence(0.05, 0.05, 0, 0.0).is_opaque());
        // The constructors keep the count as a round trip does.
        assert_eq!(
            PerlinNoiseShader::turbulence(0.05, 0.05, 300, 0.0).num_octaves(),
            255
        );
        assert_eq!(
            PerlinNoiseShader::fractal_noise(0.05, 0.05, -1, 0.0).num_octaves(),
            0
        );
    }

    #[test]
    fn perlin_noise_without_octaves_collapses_like_skia() {
        let fractal = PerlinNoiseShader::fractal_noise(0.05, 0.05, 0, 0.0);
        assert_eq!(
            fractal.sample(3.0, 4.0),
            Color4f::new(0.25, 0.25, 0.25, 0.5)
        );
        let turbulence = PerlinNoiseShader::turbulence(0.05, 0.05, 0, 0.0);
        assert_eq!(
            turbulence.sample(3.0, 4.0),
            Color4f::new(0.0, 0.0, 0.0, 0.0)
        );
    }

    #[test]
    fn shader_deserialization_bounds_nesting() {
        let nest = |depth: usize| {
            let mut shader: ShaderRef = Arc::new(EmptyShader::new());
            for _ in 0..depth {
                shader = Arc::new(LocalMatrixShader::new(shader, Matrix::identity()));
            }
            shader.serialize()
        };
        let mut offset = 0;
        assert!(deserialize_shader(&nest(5).expect("serializes"), &mut offset).is_some());
        // The longest chain the reader accepts is written and read back.
        let mut offset = 0;
        let longest = nest(MAX_SHADER_DEPTH - 1).expect("serializes");
        assert!(deserialize_shader(&longest, &mut offset).is_some());
        // A longer one is not written at all (the reader would reject it;
        // see `test_deserialize_shader_limits_nesting_depth` for the bytes).
        assert!(nest(MAX_SHADER_DEPTH).is_none());
        assert!(nest(MAX_SHADER_DEPTH + 5).is_none());
    }

    #[test]
    fn test_color_shader() {
        let shader = ColorShader::new(Color4f::new(1.0, 0.0, 0.0, 1.0));
        assert!(shader.is_opaque());
        assert_eq!(shader.shader_kind(), ShaderKind::Color);
    }

    #[test]
    fn test_linear_gradient() {
        let colors = vec![
            Color4f::new(1.0, 0.0, 0.0, 1.0),
            Color4f::new(0.0, 0.0, 1.0, 1.0),
        ];
        let shader = LinearGradient::new(
            Point::new(0.0, 0.0),
            Point::new(100.0, 0.0),
            colors,
            None,
            TileMode::Clamp,
        );
        assert!(shader.is_opaque());
        assert_eq!(shader.shader_kind(), ShaderKind::LinearGradient);
    }

    #[test]
    fn test_gradient_with_transparency() {
        let colors = vec![
            Color4f::new(1.0, 0.0, 0.0, 0.5),
            Color4f::new(0.0, 0.0, 1.0, 1.0),
        ];
        let shader = LinearGradient::new(
            Point::new(0.0, 0.0),
            Point::new(100.0, 0.0),
            colors,
            None,
            TileMode::Clamp,
        );
        assert!(!shader.is_opaque());
    }

    #[test]
    fn test_shader_convenience_functions() {
        let color = shaders::color(Color4f::new(1.0, 0.0, 0.0, 1.0));
        assert_eq!(color.shader_kind(), ShaderKind::Color);

        let linear = shaders::linear_gradient(
            Point::new(0.0, 0.0),
            Point::new(100.0, 0.0),
            vec![Color4f::new(1.0, 0.0, 0.0, 1.0)],
            None,
            TileMode::Clamp,
        );
        assert_eq!(linear.shader_kind(), ShaderKind::LinearGradient);
    }

    /// Red -> blue horizontal gradient over x in [0, 100].
    fn red_blue_gradient() -> LinearGradient {
        LinearGradient::new(
            Point::new(0.0, 0.0),
            Point::new(100.0, 0.0),
            vec![
                Color4f::new(1.0, 0.0, 0.0, 1.0),
                Color4f::new(0.0, 0.0, 1.0, 1.0),
            ],
            None,
            TileMode::Clamp,
        )
    }

    /// A shader with no serialized form (like a runtime shader).
    #[derive(Debug)]
    struct UnserializableShader;

    impl Shader for UnserializableShader {
        fn local_matrix(&self) -> Option<&Matrix> {
            None
        }
        fn is_opaque(&self) -> bool {
            false
        }
        fn shader_kind(&self) -> ShaderKind {
            ShaderKind::Empty
        }
    }

    #[test]
    fn test_local_matrix_shader_applies_matrix_exactly_once() {
        // Regression: LocalMatrixShader reported its matrix via
        // `local_matrix()` AND applied the inverse inside `sample()`, so the
        // raster path (which removes `local_matrix()` before sampling)
        // transformed twice.
        let base: ShaderRef = Arc::new(red_blue_gradient());
        let wrapped = LocalMatrixShader::new(base, Matrix::translate(50.0, 0.0));

        // Caller-side contract (what the rasterizer does): remove the
        // reported local matrix, then sample. x = 100 -> local 50 -> t = 0.5.
        let c = sample_with_local_matrix(&wrapped, 100.0, 0.0);
        assert!(
            (c.r - 0.5).abs() < 1e-4 && (c.b - 0.5).abs() < 1e-4,
            "translate(50) must shift the gradient by 50 exactly once, got {c:?}"
        );

        // `sample` itself takes coordinates with the matrix already removed.
        let c = wrapped.sample(25.0, 0.0);
        assert!(
            (c.r - 0.75).abs() < 1e-4,
            "sample() must not re-apply the matrix, got {c:?}"
        );
    }

    #[test]
    fn test_local_matrix_shader_honors_inner_local_matrix() {
        // Inner gradient carries its own scale(2, 1); the wrapper translates.
        let inner: ShaderRef =
            Arc::new(red_blue_gradient().with_local_matrix(Matrix::scale(2.0, 1.0)));
        let wrapped = LocalMatrixShader::new(inner, Matrix::translate(50.0, 0.0));
        // x = 150 -> minus translate -> 100 -> inverse scale -> 50 -> t = 0.5.
        let c = sample_with_local_matrix(&wrapped, 150.0, 0.0);
        assert!(
            (c.r - 0.5).abs() < 1e-4 && (c.b - 0.5).abs() < 1e-4,
            "inner local matrix must be applied, got {c:?}"
        );
    }

    #[test]
    fn test_composite_shaders_honor_child_local_matrix() {
        let scaled: ShaderRef =
            Arc::new(red_blue_gradient().with_local_matrix(Matrix::scale(2.0, 1.0)));
        let black: ShaderRef = Arc::new(ColorShader::new(Color4f::new(0.0, 0.0, 0.0, 1.0)));

        // x = 100 in the parent's space is x = 50 in the scaled gradient.
        let blend = BlendShader::new(crate::BlendMode::Src, black.clone(), scaled.clone());
        let c = blend.sample(100.0, 0.0);
        assert!(
            (c.r - 0.5).abs() < 1e-4 && (c.b - 0.5).abs() < 1e-4,
            "BlendShader dropped the child's local matrix, got {c:?}"
        );

        let compose = ComposeShader::new(scaled, black, crate::BlendMode::Src);
        let c = compose.sample(100.0, 0.0);
        assert!(
            (c.r - 0.5).abs() < 1e-4 && (c.b - 0.5).abs() < 1e-4,
            "ComposeShader dropped the child's local matrix, got {c:?}"
        );
    }

    #[test]
    fn test_sample_with_non_invertible_local_matrix_is_transparent() {
        let degenerate: ShaderRef =
            Arc::new(red_blue_gradient().with_local_matrix(Matrix::scale(0.0, 0.0)));
        let c = sample_with_local_matrix(degenerate.as_ref(), 10.0, 0.0);
        assert_eq!(c.a, 0.0, "non-invertible local matrix draws nothing");
    }

    #[test]
    fn test_two_point_conical_linear_case_rejects_negative_radius() {
        // Focal point on the end circle: d.d == dr^2, so the quadratic
        // degenerates to a linear equation. At P = (-5, 0) the root is
        // t = -0.25 with radius -2.5: outside the cone, so transparent
        // (previously Clamp pinned t to 0 and painted the first color).
        let grad = TwoPointConicalGradient::new(
            Point::new(0.0, 0.0),
            0.0,
            Point::new(10.0, 0.0),
            10.0,
            vec![
                Color4f::new(1.0, 0.0, 0.0, 1.0),
                Color4f::new(0.0, 0.0, 1.0, 1.0),
            ],
            None,
            TileMode::Clamp,
        );
        let outside = grad.sample(-5.0, 0.0);
        assert_eq!(outside.a, 0.0, "behind the focal point must be transparent");
        // Inside the cone the linear root still works: (5, 0) -> t = 0.25.
        let inside = grad.sample(5.0, 0.0);
        assert!(
            (inside.r - 0.75).abs() < 1e-3 && (inside.b - 0.25).abs() < 1e-3,
            "inside the cone t = 0.25, got {inside:?}"
        );
    }

    #[test]
    fn test_gradient_is_opaque_accounts_for_decal_and_cone() {
        let opaque = vec![
            Color4f::new(1.0, 0.0, 0.0, 1.0),
            Color4f::new(0.0, 0.0, 1.0, 1.0),
        ];
        let clamp = LinearGradient::new(
            Point::new(0.0, 0.0),
            Point::new(1.0, 0.0),
            opaque.clone(),
            None,
            TileMode::Clamp,
        );
        assert!(clamp.is_opaque());
        let decal = LinearGradient::new(
            Point::new(0.0, 0.0),
            Point::new(1.0, 0.0),
            opaque.clone(),
            None,
            TileMode::Decal,
        );
        assert!(!decal.is_opaque(), "decal is transparent outside [0, 1]");
        assert_eq!(decal.sample(5.0, 0.0).a, 0.0);
        let radial_decal = RadialGradient::new(
            Point::new(0.0, 0.0),
            1.0,
            opaque.clone(),
            None,
            TileMode::Decal,
        );
        assert!(!radial_decal.is_opaque());
        let conical = TwoPointConicalGradient::new(
            Point::new(0.0, 0.0),
            1.0,
            Point::new(5.0, 0.0),
            2.0,
            opaque,
            None,
            TileMode::Clamp,
        );
        assert!(!conical.is_opaque(), "outside the cone is transparent");
    }

    #[test]
    fn test_perlin_octave_count_is_bounded() {
        // Regression: num_octaves was used unclamped, so i32::MAX octaves
        // looped ~2^31 times per sample.
        let shader = PerlinNoiseShader::fractal_noise(0.1, 0.1, i32::MAX, 7.0);
        let c = shader.sample(3.0, 4.0);
        assert!((0.0..=1.0).contains(&c.r), "r out of range: {}", c.r);
        let shader = PerlinNoiseShader::turbulence(0.1, 0.1, i32::MAX, 7.0);
        let c = shader.sample(3.0, 4.0);
        assert!((0.0..=1.0).contains(&c.r), "r out of range: {}", c.r);
    }

    #[test]
    fn test_perlin_large_and_non_finite_coordinates_stay_in_range() {
        let shader = PerlinNoiseShader::fractal_noise(1.0, 1.0, 64, 3.0);
        for &(x, y) in &[
            (1.0e12_f32, 1.0e12_f32),
            (-3.0e9, 2.5e9),
            (f32::INFINITY, 0.0),
            (f32::NAN, f32::NAN),
        ] {
            let c = shader.sample(x, y);
            assert!(
                (0.0..=1.0).contains(&c.r),
                "noise at ({x}, {y}) out of range: {}",
                c.r
            );
        }
        // Wrapping must not change values inside the first lattice period.
        let generator = PerlinNoiseGenerator::new(3);
        let a = generator.noise_2d(10.25, 20.75);
        let b = generator.noise_2d(10.25 + 256.0, 20.75 - 256.0);
        assert!(
            (a - b).abs() < 1e-4,
            "noise must be 256-periodic: {a} vs {b}"
        );
    }

    #[test]
    fn test_image_shader_non_finite_coordinates_are_transparent() {
        use skia_rs_core::color::{AlphaType, ColorType};
        use skia_rs_core::pixel::ImageInfo;
        let info = ImageInfo::new(1, 1, ColorType::Rgba8888, AlphaType::Premul).unwrap();
        for sampling in [SamplingOptions::NEAREST, SamplingOptions::LINEAR] {
            let shader = ImageShader::with_pixels(
                Arc::new(vec![255u8, 255, 255, 255]),
                info.clone(),
                TileMode::Clamp,
                TileMode::Clamp,
                sampling,
            );
            for &(x, y) in &[(f32::NAN, 0.5_f32), (0.5, f32::INFINITY)] {
                let c = shader.sample(x, y);
                assert!(
                    c.r == 0.0 && c.g == 0.0 && c.b == 0.0 && c.a == 0.0,
                    "non-finite coords must sample transparent, got {c:?}"
                );
            }
        }
    }

    #[test]
    fn test_image_shader_premultiplies_unpremul_pixels() {
        use skia_rs_core::color::{AlphaType, ColorType};
        use skia_rs_core::pixel::ImageInfo;
        // Straight-alpha 50% red must come out premultiplied.
        let info = ImageInfo::new(1, 1, ColorType::Rgba8888, AlphaType::Unpremul).unwrap();
        let shader = ImageShader::with_pixels(
            Arc::new(vec![255u8, 0, 0, 128]),
            info,
            TileMode::Clamp,
            TileMode::Clamp,
            SamplingOptions::NEAREST,
        );
        let c = shader.sample(0.5, 0.5);
        let a = 128.0 / 255.0;
        assert!((c.a - a).abs() < 1e-4);
        assert!(
            (c.r - a).abs() < 1e-4,
            "r must be premultiplied, got {}",
            c.r
        );
    }

    #[test]
    fn test_image_shader_deserialize_truncated_never_panics() {
        use skia_rs_core::color::{AlphaType, ColorType};
        use skia_rs_core::pixel::ImageInfo;
        // Regression: the ImageInfo header guard checked 6 bytes but read 10.
        let info = ImageInfo::new(2, 1, ColorType::Rgba8888, AlphaType::Premul).unwrap();
        let shader = ImageShader::with_pixels(
            Arc::new(vec![255u8, 0, 0, 255, 0, 255, 0, 255]),
            info,
            TileMode::Repeat,
            TileMode::Clamp,
            SamplingOptions::LINEAR,
        );
        let bytes = shader.serialize().unwrap();
        for cut in 0..bytes.len() {
            let mut offset = 0;
            assert!(
                deserialize_shader(&bytes[..cut], &mut offset).is_none(),
                "truncated at {cut} of {} must be rejected",
                bytes.len()
            );
        }
        let mut offset = 0;
        let restored = deserialize_shader(&bytes, &mut offset).expect("full buffer round-trips");
        assert_eq!(offset, bytes.len());
        let c = restored.sample(0.5, 0.5);
        assert!((c.r - 1.0).abs() < 1e-3 && c.g.abs() < 1e-3);
    }

    #[test]
    fn test_deserialize_shader_limits_nesting_depth() {
        // Hand-built bytes: `serialize` itself refuses such nesting.
        fn nested_bytes(levels: usize) -> Vec<u8> {
            let mut bytes = vec![SHADER_KIND_EMPTY];
            for _ in 0..levels {
                let mut outer = vec![SHADER_KIND_LOCAL_MATRIX];
                for value in Matrix::identity().values {
                    outer.extend_from_slice(&value.to_le_bytes());
                }
                outer.push(1);
                outer.extend_from_slice(&u32::try_from(bytes.len()).unwrap().to_le_bytes());
                outer.extend_from_slice(&bytes);
                bytes = outer;
            }
            bytes
        }
        let mut offset = 0;
        assert!(deserialize_shader(&nested_bytes(8), &mut offset).is_some());
        let mut offset = 0;
        assert!(deserialize_shader(&nested_bytes(MAX_DESERIALIZE_DEPTH), &mut offset).is_some());
        let mut offset = 0;
        assert!(
            deserialize_shader(&nested_bytes(MAX_DESERIALIZE_DEPTH + 1), &mut offset).is_none(),
            "nesting beyond the depth cap must be rejected"
        );
    }

    #[test]
    fn test_serialize_refuses_nesting_the_reader_rejects() {
        fn nested(levels: usize) -> ShaderRef {
            let mut shader: ShaderRef = Arc::new(EmptyShader::new());
            for i in 0..levels {
                shader = match i % 3 {
                    0 => Arc::new(LocalMatrixShader::new(shader, Matrix::identity())),
                    1 => Arc::new(BlendShader::new(
                        crate::BlendMode::SrcOver,
                        Arc::new(EmptyShader::new()),
                        shader,
                    )),
                    _ => Arc::new(ComposeShader::new(
                        shader,
                        Arc::new(EmptyShader::new()),
                        crate::BlendMode::SrcOver,
                    )),
                };
            }
            shader
        }
        // The deepest nesting the reader accepts is written and read back.
        let bytes = nested(MAX_DESERIALIZE_DEPTH).serialize().unwrap();
        let mut offset = 0;
        let restored = deserialize_shader(&bytes, &mut offset).unwrap();
        assert_eq!(restored.serialize().unwrap(), bytes);
        // One level more could not be read back, so it is not written.
        assert!(nested(MAX_DESERIALIZE_DEPTH + 1).serialize().is_none());
        assert!(nested(MAX_DESERIALIZE_DEPTH + 5000).serialize().is_none());
        // The refusal leaves no state behind on this thread.
        assert!(nested(MAX_DESERIALIZE_DEPTH).serialize().is_some());
    }

    #[test]
    fn test_gradient_with_many_stops_matches_a_linear_scan() {
        // The prepared stops are searched by bisection; compare with the
        // definition (Skia's stop search, `t >= ts[i]`: the last segment
        // that starts at or before t).
        let n = 257usize;
        let colors: Vec<Color4f> = (0..n)
            .map(|i| {
                let v = scalar_from_i32(i32::try_from(i % 7).unwrap()) / 7.0;
                Color4f::new(v, 1.0 - v, 0.5, 1.0)
            })
            .collect();
        // Non-monotonic, repeated and out-of-range positions get pinned.
        let positions: Vec<Scalar> = (0..n)
            .map(|i| {
                let base = scalar_from_i32(i32::try_from(i).unwrap()) / 300.0;
                match i % 5 {
                    0 => base - 0.01,
                    1 | 2 => base,
                    3 => Scalar::NAN,
                    _ => base + 0.002,
                }
            })
            .collect();
        let mut pinned = Vec::new();
        let mut prev = 0.0f32;
        for &p in &positions {
            let cur = if p.is_nan() { prev } else { p.clamp(prev, 1.0) };
            pinned.push(cur);
            prev = cur;
        }
        let reference = |t: Scalar| -> Color4f {
            if t < pinned[0] {
                return colors[0];
            }
            for i in (0..n - 1).rev() {
                if pinned[i] <= t && t < pinned[i + 1] {
                    let f = (t - pinned[i]) / (pinned[i + 1] - pinned[i]);
                    return colors[i].lerp(&colors[i + 1], f);
                }
            }
            colors[n - 1]
        };
        let gradient = LinearGradient::new(
            Point::new(0.0, 0.0),
            Point::new(1000.0, 0.0),
            colors.clone(),
            Some(positions),
            TileMode::Clamp,
        );
        for step in 0..=4000 {
            let t = scalar_from_i32(step) / 4000.0;
            let got = gradient.sample(t * 1000.0, 0.0);
            let want = reference(t).premul();
            assert!(
                (got.r - want.r).abs() < 1e-5
                    && (got.g - want.g).abs() < 1e-5
                    && (got.b - want.b).abs() < 1e-5
                    && (got.a - want.a).abs() < 1e-5,
                "t = {t}: {got:?} vs {want:?}"
            );
        }
        // Flags set after a first sample still take effect (the cache
        // does not depend on them): premultiplied interpolation of opaque
        // stops gives the same colors.
        let premul = gradient.with_flags(GradientFlags::INTERPOLATE_PREMUL);
        let got = premul.sample(500.0, 0.0);
        let want = reference(0.5);
        assert!((got.r - want.r).abs() < 1e-5 && (got.g - want.g).abs() < 1e-5);
    }

    #[test]
    fn test_has_bytes_is_overflow_safe() {
        let buf = [0u8; 4];
        assert!(has_bytes(&buf, 0, 4));
        assert!(has_bytes(&buf, 4, 0));
        assert!(!has_bytes(&buf, 2, 3));
        assert!(!has_bytes(&buf, 5, 0));
        assert!(!has_bytes(&buf, 2, usize::MAX));
    }

    #[test]
    fn test_gradient_with_mismatched_positions_round_trips() {
        // Three colors but two positions: sampling falls back to uniform
        // stops, and serialization must stay readable (it used to write two
        // floats that the reader consumed as three).
        let grad = LinearGradient::new(
            Point::new(0.0, 0.0),
            Point::new(100.0, 0.0),
            vec![
                Color4f::new(1.0, 0.0, 0.0, 1.0),
                Color4f::new(0.0, 1.0, 0.0, 1.0),
                Color4f::new(0.0, 0.0, 1.0, 1.0),
            ],
            Some(vec![0.0, 1.0]),
            TileMode::Clamp,
        )
        .with_local_matrix(Matrix::translate(1.0, 2.0));
        let bytes = grad.serialize().unwrap();
        let mut offset = 0;
        let restored = deserialize_shader(&bytes, &mut offset).expect("must round-trip");
        assert_eq!(offset, bytes.len());
        assert!(restored.local_matrix().is_some(), "matrix must survive");
        for x in [0.0, 25.0, 50.0, 75.0, 100.0] {
            let (a, b) = (grad.sample(x, 0.0), restored.sample(x, 0.0));
            assert!(
                (a.r - b.r).abs() < 1e-5 && (a.g - b.g).abs() < 1e-5 && (a.b - b.b).abs() < 1e-5,
                "round-trip changed the gradient at x = {x}: {a:?} vs {b:?}"
            );
        }
    }

    #[test]
    fn test_composite_with_unserializable_child_is_unserializable() {
        // Writing an "absent" child produced bytes the reader always rejects;
        // the composite must report that it cannot be serialized instead.
        let good: ShaderRef = Arc::new(ColorShader::new(Color4f::new(1.0, 0.0, 0.0, 1.0)));
        let bad: ShaderRef = Arc::new(UnserializableShader);
        assert!(
            BlendShader::new(crate::BlendMode::SrcOver, good.clone(), bad.clone())
                .serialize()
                .is_none()
        );
        assert!(
            ComposeShader::new(bad.clone(), good.clone(), crate::BlendMode::SrcOver)
                .serialize()
                .is_none()
        );
        assert!(
            LocalMatrixShader::new(bad, Matrix::identity())
                .serialize()
                .is_none()
        );
        // A fully serializable composite still round-trips.
        let blend = BlendShader::new(crate::BlendMode::SrcOver, good.clone(), good);
        let bytes = blend.serialize().unwrap();
        let mut offset = 0;
        assert!(deserialize_shader(&bytes, &mut offset).is_some());
    }

    #[test]
    fn test_blend_shader_uses_blend_mode() {
        let red: Arc<dyn Shader> = Arc::new(ColorShader::new(Color4f::new(1.0, 0.0, 0.0, 1.0)));
        let green: Arc<dyn Shader> = Arc::new(ColorShader::new(Color4f::new(0.0, 1.0, 0.0, 1.0)));
        let blend = BlendShader::new(crate::BlendMode::Src, red.clone(), green.clone());
        let c = blend.sample(0.0, 0.0);
        // Src mode returns src; with BlendShader(mode, dst, src), src is green
        assert!((c.g - 1.0).abs() < 1e-5, "Expected green component = 1.0");
        assert!((c.r - 0.0).abs() < 1e-5, "Expected red component = 0.0");
    }

    #[test]
    fn test_compose_shader_blends_children() {
        let solid: Arc<dyn Shader> = Arc::new(ColorShader::new(Color4f::new(1.0, 1.0, 1.0, 1.0)));
        let half: Arc<dyn Shader> = Arc::new(ColorShader::new(Color4f::new(0.5, 0.5, 0.5, 1.0)));
        // ComposeShader(outer, inner, mode) blends them
        let compose = ComposeShader::new(solid.clone(), half.clone(), crate::BlendMode::SrcOver);
        let c = compose.sample(0.0, 0.0);
        assert!(
            c.a > 0.5,
            "ComposeShader should not produce transparent output"
        );
    }

    #[test]
    fn test_two_point_conical_gradient_interpolates() {
        // Two circles: inner at origin (r=10), outer at (100, 0) (r=30).
        // Interpolate red -> blue.
        let gradient = TwoPointConicalGradient::new(
            Point::new(0.0, 0.0),
            10.0,
            Point::new(100.0, 0.0),
            30.0,
            vec![
                Color4f::new(1.0, 0.0, 0.0, 1.0), // red at t=0 (inner circle)
                Color4f::new(0.0, 0.0, 1.0, 1.0), // blue at t=1 (outer circle)
            ],
            None, // positions default
            TileMode::Clamp,
        );

        // The point (10, 0) lies on two interpolated circles: t=0 (the inner
        // circle) and t=0.25 (center (25,0), radius 15). Per the gradient
        // spec (and Skia), the LARGEST t with r(t) >= 0 wins, so the color is
        // lerp(red, blue, 0.25).
        let c_inner = gradient.sample(10.0, 0.0);
        assert!(
            (c_inner.r - 0.75).abs() < 1e-3,
            "point on both cones takes the larger t (0.25), got r={}",
            c_inner.r
        );

        // A point on the outer circle (at end_center + end_radius in x direction)
        // should be blue (t=1).
        let c_outer = gradient.sample(130.0, 0.0);
        assert!(
            c_outer.b > 0.9,
            "outer circle point should be blue, got b={}",
            c_outer.b
        );

        // Midpoint should show a mix (purple-ish)
        let c_mid = gradient.sample(50.0, 0.0);
        assert!(
            c_mid.r > 0.1 && c_mid.b > 0.1,
            "midpoint should mix red and blue, got r={} b={}",
            c_mid.r,
            c_mid.b
        );
    }

    #[test]
    fn test_two_point_conical_gradient_outside_returns_clamped() {
        // Outside both circles with TileMode::Clamp should clamp to edge color
        let gradient = TwoPointConicalGradient::new(
            Point::new(0.0, 0.0),
            10.0,
            Point::new(50.0, 0.0),
            20.0,
            vec![
                Color4f::new(1.0, 0.0, 0.0, 1.0),
                Color4f::new(0.0, 1.0, 0.0, 1.0),
            ],
            None,
            TileMode::Clamp,
        );

        // (200, 200) lies on no interpolated circle (negative discriminant:
        // a = 2400, b = -20200, c = 79900), so it is outside the cone and
        // transparent regardless of the tile mode.
        let c = gradient.sample(200.0, 200.0);
        assert!(
            c.r == 0.0 && c.g == 0.0 && c.b == 0.0 && c.a == 0.0,
            "outside the cone must be transparent, got {c:?}"
        );

        // On the axis beyond the end circle the roots are t = 4.75 and
        // t = 7.625 (center 381.25, radius 86.25 reaches back to x = 295);
        // the larger one is taken and Clamp pins it to the last color (green).
        let c = gradient.sample(295.0, 0.0);
        assert!(
            c.r.abs() < 1e-4 && (c.g - 1.0).abs() < 1e-4 && (c.a - 1.0).abs() < 1e-4,
            "beyond the end circle clamps to the last color, got {c:?}"
        );
    }

    #[test]
    fn test_perlin_fractal_noise_in_range() {
        let shader = PerlinNoiseShader::fractal_noise(0.1, 0.1, 4, 42.0);
        for x in 0..10 {
            for y in 0..10 {
                let c = shader.sample(scalar_from_i32(x), scalar_from_i32(y));
                assert!(c.r >= 0.0 && c.r <= 1.0, "r out of range: {}", c.r);
                assert!(c.a >= 0.99, "alpha should be 1: {}", c.a);
            }
        }
    }

    #[test]
    fn test_perlin_turbulence_in_range() {
        let shader = PerlinNoiseShader::turbulence(0.1, 0.1, 4, 42.0);
        for x in 0..10 {
            for y in 0..10 {
                let c = shader.sample(scalar_from_i32(x), scalar_from_i32(y));
                assert!(c.r >= 0.0 && c.r <= 1.0);
            }
        }
    }

    #[test]
    fn test_perlin_different_seeds_produce_different_noise() {
        let a = PerlinNoiseShader::fractal_noise(0.5, 0.5, 2, 1.0);
        let b = PerlinNoiseShader::fractal_noise(0.5, 0.5, 2, 999.0);
        // At least one of a few sample points should differ
        let mut differ = false;
        for k in 0..10 {
            let ra = a.sample(scalar_from_i32(k), scalar_from_i32(k)).r;
            let rb = b.sample(scalar_from_i32(k), scalar_from_i32(k)).r;
            if (ra - rb).abs() > 1e-4 {
                differ = true;
                break;
            }
        }
        assert!(differ, "Different seeds should produce different output");
    }

    #[test]
    fn test_perlin_deterministic_per_seed() {
        let shader = PerlinNoiseShader::fractal_noise(0.3, 0.3, 3, 12345.0);
        let c1 = shader.sample(10.0, 10.0);
        let c2 = shader.sample(10.0, 10.0);
        assert!((c1.r - c2.r).abs() < 1e-5);
    }

    #[test]
    fn test_image_shader_samples_rgba8_pixel() {
        use skia_rs_core::color::AlphaType;
        use skia_rs_core::color::ColorType;
        use skia_rs_core::pixel::ImageInfo;
        // 2x2 image: red, green, blue, white
        let pixels: Arc<Vec<u8>> = Arc::new(vec![
            255, 0, 0, 255, // (0,0) red
            0, 255, 0, 255, // (1,0) green
            0, 0, 255, 255, // (0,1) blue
            255, 255, 255, 255, // (1,1) white
        ]);
        let info = ImageInfo::new(2, 2, ColorType::Rgba8888, AlphaType::Premul).unwrap();
        let shader = ImageShader::with_pixels(
            pixels,
            info,
            TileMode::Clamp,
            TileMode::Clamp,
            SamplingOptions::default(),
        );

        // Sample exact pixel positions
        let c_00 = shader.sample(0.5, 0.5);
        assert!(
            (c_00.r - 1.0).abs() < 1e-3,
            "expected red at (0.5, 0.5), got {c_00:?}"
        );

        let c_11 = shader.sample(1.5, 1.5);
        assert!(
            (c_11.r - 1.0).abs() < 1e-3 && (c_11.g - 1.0).abs() < 1e-3,
            "expected white at (1.5, 1.5), got {c_11:?}"
        );
    }

    #[test]
    fn test_image_shader_samples_every_color_type() {
        use skia_rs_core::color::AlphaType;
        use skia_rs_core::color::ColorType;
        use skia_rs_core::pixel::ImageInfo;
        // Opaque red in formats the shader used to read as transparent.
        let cases: [(ColorType, AlphaType, Vec<u8>); 5] = [
            (
                ColorType::RgbaF16,
                AlphaType::Premul,
                vec![0x00, 0x3C, 0, 0, 0, 0, 0x00, 0x3C],
            ),
            (ColorType::Rgb565, AlphaType::Opaque, vec![0x00, 0xF8]),
            (
                ColorType::Srgba8888,
                AlphaType::Premul,
                vec![255, 0, 0, 255],
            ),
            (ColorType::Argb4444, AlphaType::Premul, vec![0x0F, 0xF0]),
            (
                ColorType::Rgba1010102,
                AlphaType::Premul,
                0xC000_03FF_u32.to_le_bytes().to_vec(),
            ),
        ];
        for (color_type, alpha_type, pixels) in cases {
            let info = ImageInfo::new(1, 1, color_type, alpha_type).unwrap();
            let shader = ImageShader::with_pixels(
                Arc::new(pixels),
                info,
                TileMode::Clamp,
                TileMode::Clamp,
                SamplingOptions::default(),
            );
            let c = shader.sample(0.5, 0.5);
            let close = |v: f32, want: f32| (v - want).abs() < 1e-3;
            assert!(
                close(c.r, 1.0) && close(c.g, 0.0) && close(c.b, 0.0) && close(c.a, 1.0),
                "{color_type:?}: {c:?}"
            );
        }
    }

    #[test]
    fn test_image_shader_without_pixels_returns_transparent() {
        // Using the existing constructor (no pixels), sample should return transparent
        let shader = ImageShader::new(
            Rect::from_xywh(0.0, 0.0, 100.0, 100.0),
            TileMode::Clamp,
            TileMode::Clamp,
            SamplingOptions::default(),
        );
        let c = shader.sample(50.0, 50.0);
        assert_eq!(c.a, 0.0, "expected transparent for shader without pixels");
    }

    #[test]
    fn test_image_shader_clamp_tile_mode() {
        use skia_rs_core::color::AlphaType;
        use skia_rs_core::color::ColorType;
        use skia_rs_core::pixel::ImageInfo;
        let pixels: Arc<Vec<u8>> = Arc::new(vec![0, 0, 0, 255, 255, 255, 255, 255]);
        let info = ImageInfo::new(2, 1, ColorType::Rgba8888, AlphaType::Premul).unwrap();
        let shader = ImageShader::with_pixels(
            pixels,
            info,
            TileMode::Clamp,
            TileMode::Clamp,
            SamplingOptions::default(),
        );

        // Sampling far outside should clamp to nearest edge pixel
        let c_right = shader.sample(100.0, 0.5);
        assert!(
            (c_right.r - 1.0).abs() < 1e-3,
            "clamp should return white from right edge, got {c_right:?}"
        );
    }

    #[test]
    fn test_image_shader_repeat_tile_mode() {
        use skia_rs_core::color::AlphaType;
        use skia_rs_core::color::ColorType;
        use skia_rs_core::pixel::ImageInfo;
        let pixels: Arc<Vec<u8>> = Arc::new(vec![
            255, 0, 0, 255, // red
            0, 255, 0, 255, // green
        ]);
        let info = ImageInfo::new(2, 1, ColorType::Rgba8888, AlphaType::Premul).unwrap();
        let shader = ImageShader::with_pixels(
            pixels,
            info,
            TileMode::Repeat,
            TileMode::Repeat,
            SamplingOptions::default(),
        );

        // Sampling beyond width should wrap
        let c = shader.sample(2.5, 0.5); // Should wrap to 0.5
        assert!(
            (c.r - 1.0).abs() < 1e-3,
            "repeat should wrap to red pixel, got {c:?}"
        );
    }

    #[test]
    fn test_image_shader_decal_tile_mode() {
        use skia_rs_core::color::AlphaType;
        use skia_rs_core::color::ColorType;
        use skia_rs_core::pixel::ImageInfo;
        let pixels: Arc<Vec<u8>> = Arc::new(vec![255, 0, 0, 255]);
        let info = ImageInfo::new(1, 1, ColorType::Rgba8888, AlphaType::Premul).unwrap();
        let shader = ImageShader::with_pixels(
            pixels,
            info,
            TileMode::Decal,
            TileMode::Decal,
            SamplingOptions::default(),
        );

        // Inside bounds should return color
        let c_in = shader.sample(0.5, 0.5);
        assert!((c_in.r - 1.0).abs() < 1e-3, "inside should return red");

        // Outside bounds should return transparent
        let c_out = shader.sample(2.0, 0.5);
        assert_eq!(c_out.a, 0.0, "decal outside bounds should be transparent");
    }

    #[test]
    fn test_gradient_flags_interpolate_premul() {
        // Create a gradient from opaque red to transparent
        let colors = vec![
            Color4f::new(1.0, 0.0, 0.0, 1.0),
            Color4f::new(0.0, 0.0, 0.0, 0.0),
        ];

        // Without premul flag
        let grad_normal = LinearGradient::new(
            Point::new(0.0, 0.0),
            Point::new(10.0, 0.0),
            colors.clone(),
            None,
            TileMode::Clamp,
        );

        // With premul flag
        let grad_premul = LinearGradient::new(
            Point::new(0.0, 0.0),
            Point::new(10.0, 0.0),
            colors,
            None,
            TileMode::Clamp,
        )
        .with_flags(GradientFlags::INTERPOLATE_PREMUL);

        // Sample at midpoint (t=0.5). sample() returns premultiplied color.
        let c_normal = grad_normal.sample(5.0, 0.0);
        let c_premul = grad_premul.sample(5.0, 0.0);

        // Without the flag, interpolation happens in unpremul space:
        // straight (0.5, 0, 0, 0.5), premultiplied on output -> r = 0.25.
        assert!(
            (c_normal.r - 0.25).abs() < 1e-4,
            "unpremul interpolation midpoint premul r, got {}",
            c_normal.r
        );
        assert!((c_normal.a - 0.5).abs() < 1e-4);

        // With the flag, stops are premultiplied before interpolation:
        // lerp((1,0,0,1), (0,0,0,0)) = (0.5, 0, 0, 0.5), already premul.
        assert!(
            (c_premul.r - 0.5).abs() < 1e-4,
            "premul interpolation midpoint r, got {}",
            c_premul.r
        );
        assert!((c_premul.a - 0.5).abs() < 1e-4);
    }

    // --- Conformance regression tests (Task 3) ---

    #[test]
    fn test_gradient_t_below_first_stop_returns_first_color() {
        // SkGradientBaseShader: pos[0] > 0 means an implicit stop at t=0
        // carrying the first color (fFirstStopIsImplicit).
        let colors = vec![
            Color4f::new(1.0, 0.0, 0.0, 1.0),
            Color4f::new(0.0, 0.0, 1.0, 1.0),
        ];
        let grad = LinearGradient::new(
            Point::new(0.0, 0.0),
            Point::new(100.0, 0.0),
            colors,
            Some(vec![0.5, 1.0]),
            TileMode::Clamp,
        );
        let c = grad.sample(25.0, 0.0); // t = 0.25 < first stop 0.5
        assert!(
            (c.r - 1.0).abs() < 1e-4 && c.b.abs() < 1e-4,
            "t below first explicit stop must return the first color, got {c:?}"
        );
    }

    #[test]
    fn test_gradient_positions_pinned_monotonic() {
        // Non-monotonic positions are pinned per SkTPin(pos[i], prev, 1):
        // [0.0, 0.8, 0.5] becomes [0.0, 0.8, 0.8].
        let colors = vec![
            Color4f::new(1.0, 0.0, 0.0, 1.0),
            Color4f::new(0.0, 1.0, 0.0, 1.0),
            Color4f::new(0.0, 0.0, 1.0, 1.0),
        ];
        let grad = LinearGradient::new(
            Point::new(0.0, 0.0),
            Point::new(100.0, 0.0),
            colors,
            Some(vec![0.0, 0.8, 0.5]),
            TileMode::Clamp,
        );
        // t = 0.9 is past the pinned last stop (0.8) -> last color.
        let c = grad.sample(90.0, 0.0);
        assert!(
            (c.b - 1.0).abs() < 1e-4,
            "t past pinned last stop must return last color, got {c:?}"
        );
        // t = 0.4 lies mid-segment [0.0, 0.8] -> lerp(red, green, 0.5).
        let c = grad.sample(40.0, 0.0);
        assert!(
            (c.r - 0.5).abs() < 1e-4 && (c.g - 0.5).abs() < 1e-4,
            "pinned positions should keep first segment intact, got {c:?}"
        );
    }

    #[test]
    fn test_gradient_position_above_one_pinned() {
        // Position 2.0 pins to 1.0.
        let colors = vec![
            Color4f::new(1.0, 0.0, 0.0, 1.0),
            Color4f::new(0.0, 0.0, 1.0, 1.0),
        ];
        let grad = LinearGradient::new(
            Point::new(0.0, 0.0),
            Point::new(100.0, 0.0),
            colors,
            Some(vec![0.0, 2.0]),
            TileMode::Clamp,
        );
        let c = grad.sample(50.0, 0.0); // t = 0.5 -> halfway
        assert!(
            (c.r - 0.5).abs() < 1e-4 && (c.b - 0.5).abs() < 1e-4,
            "position above 1 must be pinned to 1, got {c:?}"
        );
    }

    #[test]
    fn test_two_point_conical_picks_larger_root() {
        // C0 = (0,0) r0 = 0.1, C1 = (1,0) r1 = 0.2, P = (0.5, 0).
        // Quadratic roots: t = 2/3 and t = 4/11; both have r(t) >= 0.
        // Upstream well-behaved case takes the larger t (== +sqrt root).
        let grad = TwoPointConicalGradient::new(
            Point::new(0.0, 0.0),
            0.1,
            Point::new(1.0, 0.0),
            0.2,
            vec![
                Color4f::new(0.0, 0.0, 0.0, 1.0),
                Color4f::new(1.0, 1.0, 1.0, 1.0),
            ],
            None,
            TileMode::Clamp,
        );
        let c = grad.sample(0.5, 0.0);
        assert!(
            (c.r - 2.0 / 3.0).abs() < 1e-3,
            "conical must pick the larger valid root (t = 2/3), got r = {}",
            c.r
        );
    }

    #[test]
    fn test_two_point_conical_honors_premul_flag() {
        let grad = TwoPointConicalGradient::new(
            Point::new(0.0, 0.0),
            0.0,
            Point::new(10.0, 0.0),
            10.0,
            vec![
                Color4f::new(1.0, 0.0, 0.0, 1.0),
                Color4f::new(0.0, 0.0, 1.0, 0.0),
            ],
            None,
            TileMode::Clamp,
        )
        .with_flags(GradientFlags::INTERPOLATE_PREMUL);
        // Point (5, 0) -> t = 0.25 (focal gradient: |5 - 10t| = 10t).
        // Premul stops: (1,0,0,1) and (0,0,0,0); lerp at 0.25 gives
        // (0.75, 0, 0, 0.75). Blue must not leak in premul interpolation
        // (without the flag the straight-space lerp would leak b = 0.1875).
        let c = grad.sample(5.0, 0.0);
        assert!(
            (c.r - 0.75).abs() < 1e-3 && c.b.abs() < 1e-3 && (c.a - 0.75).abs() < 1e-3,
            "conical must interpolate premultiplied stops with the flag, got {c:?}"
        );
    }

    #[test]
    fn test_color_shader_sample_is_premultiplied() {
        let shader = ColorShader::new(Color4f::new(1.0, 0.5, 0.0, 0.5));
        let c = shader.sample(0.0, 0.0);
        assert!((c.r - 0.5).abs() < 1e-5, "premul r, got {}", c.r);
        assert!((c.g - 0.25).abs() < 1e-5, "premul g, got {}", c.g);
        assert!((c.a - 0.5).abs() < 1e-5);
    }

    #[test]
    fn test_blend_shader_children_are_premul_for_blend() {
        // src: red at 50% alpha; dst: opaque green. SrcOver on premul values:
        // r = 0.5, g = 1*(1-0.5) = 0.5, a = 1.
        let src: ShaderRef = Arc::new(ColorShader::new(Color4f::new(1.0, 0.0, 0.0, 0.5)));
        let dst: ShaderRef = Arc::new(ColorShader::new(Color4f::new(0.0, 1.0, 0.0, 1.0)));
        let blend = BlendShader::new(crate::BlendMode::SrcOver, dst, src);
        let c = blend.sample(0.0, 0.0);
        assert!((c.r - 0.5).abs() < 1e-4, "premul srcover r, got {}", c.r);
        assert!((c.g - 0.5).abs() < 1e-4, "premul srcover g, got {}", c.g);
        assert!((c.a - 1.0).abs() < 1e-4);
    }

    #[test]
    fn test_compose_shader_children_are_premul_for_blend() {
        let outer: ShaderRef = Arc::new(ColorShader::new(Color4f::new(1.0, 0.0, 0.0, 0.5)));
        let inner: ShaderRef = Arc::new(ColorShader::new(Color4f::new(0.0, 1.0, 0.0, 1.0)));
        let compose = ComposeShader::new(outer, inner, crate::BlendMode::SrcOver);
        let c = compose.sample(0.0, 0.0);
        assert!((c.r - 0.5).abs() < 1e-4, "premul srcover r, got {}", c.r);
        assert!((c.g - 0.5).abs() < 1e-4, "premul srcover g, got {}", c.g);
    }

    #[test]
    fn test_alpha8_samples_as_black_with_alpha() {
        // Alpha-only sources decode as (0,0,0,a) — black, not white.
        use skia_rs_core::color::{AlphaType, ColorType};
        use skia_rs_core::pixel::ImageInfo;

        let info = ImageInfo::new(1, 1, ColorType::Alpha8, AlphaType::Premul).unwrap();
        let pixels = Arc::new(vec![128u8]);
        let shader = ImageShader::with_pixels(
            pixels,
            info,
            TileMode::Clamp,
            TileMode::Clamp,
            SamplingOptions::NEAREST,
        );
        let c = shader.sample(0.5, 0.5);
        assert!(c.r.abs() < 1e-4, "alpha8 r must be 0, got {}", c.r);
        assert!(c.g.abs() < 1e-4, "alpha8 g must be 0, got {}", c.g);
        assert!(c.b.abs() < 1e-4, "alpha8 b must be 0, got {}", c.b);
        assert!((c.a - 128.0 / 255.0).abs() < 1e-4, "alpha8 a, got {}", c.a);
    }

    #[test]
    fn test_image_shader_bilinear_filtering() {
        use skia_rs_core::color::{AlphaType, ColorType};
        use skia_rs_core::pixel::ImageInfo;

        // 2x1 image: black texel then white texel.
        let info = ImageInfo::new(2, 1, ColorType::Rgba8888, AlphaType::Premul).unwrap();
        let pixels = Arc::new(vec![
            0u8, 0, 0, 255, // black
            255, 255, 255, 255, // white
        ]);
        let shader = ImageShader::with_pixels(
            pixels,
            info,
            TileMode::Clamp,
            TileMode::Clamp,
            SamplingOptions::LINEAR,
        );
        // x = 1.0 is exactly between the two texel centers (0.5 and 1.5):
        // bilinear result is 50% gray.
        let c = shader.sample(1.0, 0.5);
        assert!(
            (c.r - 0.5).abs() < 2.0 / 255.0,
            "bilinear midpoint should be 0.5 gray, got {}",
            c.r
        );
        // At a texel center filtering must return the texel itself.
        let c0 = shader.sample(0.5, 0.5);
        assert!(c0.r < 1e-3, "texel center must be exact, got {}", c0.r);
    }

    // --- Second-pass review regression tests ---

    #[test]
    fn test_color_type_tags_round_trip_for_every_variant() {
        use skia_rs_core::color::{AlphaType, ColorType};
        use skia_rs_core::pixel::ImageInfo;

        // The tag table covers each variant exactly once, with the tags the
        // format has always used (the enum's discriminants).
        let mut seen = std::collections::HashSet::new();
        for color_type in ALL_COLOR_TYPES {
            let tag = color_type_tag(color_type);
            assert_eq!(tag, color_type as u8, "{color_type:?}");
            assert!(seen.insert(tag), "{color_type:?} listed twice");
            assert_eq!(color_type_from_tag(tag), Some(color_type));
        }
        assert_eq!(seen.len(), ALL_COLOR_TYPES.len());
        for tag in 0..=u8::MAX {
            assert_eq!(color_type_from_tag(tag).is_some(), seen.contains(&tag));
        }
        // Regression: Rgb888 (tag 23) was written but not readable.
        assert_eq!(color_type_from_tag(23), Some(ColorType::Rgb888));

        // Every color type survives a serialized image shader.
        for color_type in ALL_COLOR_TYPES {
            let info = ImageInfo::new(2, 1, color_type, AlphaType::Premul).unwrap();
            let pixels = vec![200u8; 2 * info.bytes_per_pixel()];
            let shader = ImageShader::with_pixels(
                Arc::new(pixels),
                info,
                TileMode::Clamp,
                TileMode::Clamp,
                SamplingOptions::NEAREST,
            );
            let bytes = shader.serialize().unwrap();
            let mut offset = 0;
            let restored = deserialize_shader(&bytes, &mut offset)
                .unwrap_or_else(|| panic!("{color_type:?} image shader must deserialize"));
            assert_eq!(offset, bytes.len());
            assert_eq!(
                restored.serialize().as_deref(),
                Some(bytes.as_slice()),
                "{color_type:?} changed across the round trip"
            );
        }
    }

    #[test]
    fn test_image_shader_huge_dimensions_do_not_overflow_offsets() {
        use skia_rs_core::color::{AlphaType, ColorType};
        use skia_rs_core::pixel::ImageInfo;
        // Dimensions as an untrusted serialized shader can declare them:
        // `y * row_bytes` exceeds usize for the far rows (an arithmetic
        // overflow panic in builds with overflow checks).
        for color_type in [ColorType::RgbaF32, ColorType::RgbaF16, ColorType::Rgba8888] {
            let info = ImageInfo::new(i32::MAX, i32::MAX, color_type, AlphaType::Premul).unwrap();
            for sampling in [SamplingOptions::NEAREST, SamplingOptions::LINEAR] {
                let shader = ImageShader::with_pixels(
                    Arc::new(vec![255u8; 16]),
                    info.clone(),
                    TileMode::Clamp,
                    TileMode::Clamp,
                    sampling,
                );
                for &(x, y) in &[(0.5f32, 1.0e9f32), (3.0e9, 3.0e9), (1.0e9, 0.5)] {
                    let c = shader.sample(x, y);
                    assert_eq!(
                        [c.r, c.g, c.b, c.a],
                        [0.0; 4],
                        "{color_type:?} at ({x}, {y}) is outside the pixel buffer"
                    );
                }
            }
        }
        // The first pixel of the (short) buffer is still readable.
        let info =
            ImageInfo::new(i32::MAX, i32::MAX, ColorType::Rgba8888, AlphaType::Premul).unwrap();
        let shader = ImageShader::with_pixels(
            Arc::new(vec![255u8, 0, 0, 255]),
            info,
            TileMode::Clamp,
            TileMode::Clamp,
            SamplingOptions::NEAREST,
        );
        let c = shader.sample(0.5, 0.5);
        assert_eq!([c.r, c.g, c.b, c.a], [1.0, 0.0, 0.0, 1.0]);
    }

    #[test]
    fn test_image_shader_mirror_has_no_transparent_seam() {
        use skia_rs_core::color::{AlphaType, ColorType};
        use skia_rs_core::pixel::ImageInfo;
        // Red | green, mirrored. Just left of x = 0 (and of every even
        // multiple of the width) is the mirror image of pixel 0; the
        // reflected coordinate used to come out slightly negative there and
        // sample as transparent.
        let info = ImageInfo::new(2, 1, ColorType::Rgba8888, AlphaType::Premul).unwrap();
        let shader = ImageShader::with_pixels(
            Arc::new(vec![255u8, 0, 0, 255, 0, 255, 0, 255]),
            info,
            TileMode::Mirror,
            TileMode::Mirror,
            SamplingOptions::NEAREST,
        );
        for x in [-0.000_05f32, 3.999_95, -4.000_05, 7.999_95] {
            let c = shader.sample(x, 0.5);
            assert_eq!(
                [c.r, c.g, c.b, c.a],
                [1.0, 0.0, 0.0, 1.0],
                "x = {x} mirrors onto the red pixel"
            );
        }
        assert_eq!(apply_image_tile(-0.000_05, 2.0, TileMode::Mirror), 0.0);
        // The rest of the mirror pattern is unchanged: red green green red.
        let reds: Vec<f32> = [0.5f32, 1.5, 2.5, 3.5, 4.5, -0.5, -1.5]
            .iter()
            .map(|&x| shader.sample(x, 0.5).r)
            .collect();
        assert_eq!(reds, [1.0, 0.0, 0.0, 1.0, 1.0, 1.0, 0.0]);
    }

    #[test]
    fn test_compose_shader_is_opaque_accounts_for_blend_mode() {
        let a: ShaderRef = Arc::new(ColorShader::new(Color4f::new(1.0, 0.0, 0.0, 1.0)));
        let b: ShaderRef = Arc::new(ColorShader::new(Color4f::new(0.0, 0.0, 1.0, 1.0)));
        let translucent: ShaderRef = Arc::new(ColorShader::new(Color4f::new(0.0, 1.0, 0.0, 0.5)));
        for tag in 0..29u8 {
            let mode = crate::BlendMode::from_u8(tag).unwrap();
            let compose = ComposeShader::new(a.clone(), b.clone(), mode);
            let alpha = compose.sample(0.0, 0.0).a;
            // Two opaque layers: the claim must match what is sampled.
            assert_eq!(
                compose.is_opaque(),
                alpha >= 1.0,
                "{mode:?} samples alpha {alpha}"
            );
            let transparent_result = matches!(
                mode,
                crate::BlendMode::Clear
                    | crate::BlendMode::SrcOut
                    | crate::BlendMode::DstOut
                    | crate::BlendMode::Xor
            );
            assert_eq!(compose.is_opaque(), !transparent_result, "{mode:?}");
            // A translucent child is never reported opaque.
            assert!(!ComposeShader::new(a.clone(), translucent.clone(), mode).is_opaque());
        }
    }

    #[test]
    fn test_perlin_octaves_beyond_f32_resolution_are_skipped() {
        // 255 octaves give the same picture as 32: the extra ones are
        // below the resolution of the sum and are not evaluated.
        for turbulence in [false, true] {
            let make = |octaves: i32| {
                if turbulence {
                    PerlinNoiseShader::turbulence(0.013, 0.021, octaves, 5.0)
                } else {
                    PerlinNoiseShader::fractal_noise(0.013, 0.021, octaves, 5.0)
                }
            };
            let (few, many, most) = (make(32), make(255), make(i32::MAX));
            // Fewer octaves than the cut-off are all evaluated.
            let (three, four) = (make(3), make(4));
            let mut differs = false;
            for i in 0..2000 {
                let (x, y) = (scalar_from_i32(i) * 0.37, scalar_from_i32(i) * 1.13);
                let a = few.sample(x, y).r;
                assert!((a - many.sample(x, y).r).abs() < 1e-6);
                assert!((a - most.sample(x, y).r).abs() < 1e-6);
                differs |= (three.sample(x, y).r - four.sample(x, y).r).abs() > 1e-4;
            }
            assert!(differs, "the fourth octave must still contribute");
        }
    }
    /// Cursor over serialized shader bytes, for comparing with accessors.
    struct Wire<'a>(&'a [u8]);

    impl Wire<'_> {
        fn u8(&mut self) -> u8 {
            let (head, rest) = self.0.split_at(1);
            self.0 = rest;
            head[0]
        }
        fn u32(&mut self) -> u32 {
            let (head, rest) = self.0.split_at(4);
            self.0 = rest;
            u32::from_le_bytes(head.try_into().unwrap())
        }
        fn i32(&mut self) -> i32 {
            i32::from_ne_bytes(self.u32().to_ne_bytes())
        }
        fn f32(&mut self) -> f32 {
            f32::from_bits(self.u32())
        }
        fn point(&mut self) -> Point {
            Point::new(self.f32(), self.f32())
        }
        fn matrix(&mut self) -> [f32; 9] {
            std::array::from_fn(|_| self.f32())
        }
        /// A length-prefixed child shader block.
        fn child(&mut self) -> Vec<u8> {
            assert_eq!(self.u8(), 1);
            let len = usize::try_from(self.u32()).unwrap();
            let (head, rest) = self.0.split_at(len);
            self.0 = rest;
            head.to_vec()
        }
        /// The gradient fields every gradient kind ends with, compared with
        /// what the accessors report.
        fn expect_gradient_common(
            &mut self,
            tile_mode: TileMode,
            flags: GradientFlags,
            colors: &[Color4f],
            positions: Option<&[Scalar]>,
            local_matrix: Option<&Matrix>,
        ) {
            assert_eq!(self.u8(), tile_mode as u8);
            assert_eq!(self.u32(), flags.bits());
            assert_eq!(usize::try_from(self.u32()).unwrap(), colors.len());
            for c in colors {
                assert_eq!(
                    [self.f32(), self.f32(), self.f32(), self.f32()],
                    [c.r, c.g, c.b, c.a]
                );
            }
            match positions {
                Some(positions) => {
                    assert_eq!(self.u8(), 1);
                    for p in positions {
                        assert_eq!(self.f32().to_bits(), p.to_bits());
                    }
                }
                None => assert_eq!(self.u8(), 0),
            }
            match local_matrix {
                Some(m) => {
                    assert_eq!(self.u8(), 1);
                    assert_eq!(self.matrix(), m.values);
                }
                None => assert_eq!(self.u8(), 0),
            }
            assert!(self.0.is_empty(), "trailing bytes");
        }
    }

    /// Downcast through the trait object, the way a consumer holding a
    /// `ShaderRef` does.
    fn concrete<T: 'static>(shader: &ShaderRef) -> &T {
        shader
            .as_any()
            .expect("every shader of this crate answers as_any")
            .downcast_ref::<T>()
            .expect("as_any returns the shader itself")
    }

    fn stops() -> (Vec<Color4f>, Option<Vec<Scalar>>) {
        (
            vec![
                Color4f::new(1.0, 0.0, 0.0, 1.0),
                Color4f::new(0.0, 1.0, 0.0, 0.5),
                Color4f::new(0.0, 0.0, 1.0, 0.25),
            ],
            Some(vec![0.0, 0.3, 1.0]),
        )
    }

    #[test]
    fn test_color_shader_accessors_agree_with_serialize() {
        let shader: ShaderRef = Arc::new(ColorShader::new(Color4f::new(0.1, 0.2, 0.3, 0.4)));
        let s = concrete::<ColorShader>(&shader);
        let bytes = shader.serialize().unwrap();
        let mut w = Wire(&bytes);
        assert_eq!(w.u8(), SHADER_KIND_COLOR);
        let c = s.color();
        assert_eq!([w.f32(), w.f32(), w.f32(), w.f32()], [c.r, c.g, c.b, c.a]);
        assert_eq!(w.0, [0u8; 0]);
    }

    #[test]
    fn test_linear_gradient_accessors_agree_with_serialize() {
        let (colors, positions) = stops();
        let shader: ShaderRef = Arc::new(
            LinearGradient::new(
                Point::new(1.0, 2.0),
                Point::new(30.0, 40.0),
                colors,
                positions,
                TileMode::Mirror,
            )
            .with_flags(GradientFlags::INTERPOLATE_PREMUL)
            .with_local_matrix(Matrix::scale(2.0, 3.0)),
        );
        let s = concrete::<LinearGradient>(&shader);
        assert_eq!(s.flags(), GradientFlags::INTERPOLATE_PREMUL);
        assert_eq!(s.tile_mode(), TileMode::Mirror);
        let bytes = shader.serialize().unwrap();
        let mut w = Wire(&bytes);
        assert_eq!(w.u8(), SHADER_KIND_LINEAR_GRADIENT);
        assert_eq!(w.point(), s.start());
        assert_eq!(w.point(), s.end());
        w.expect_gradient_common(
            s.tile_mode(),
            s.flags(),
            s.colors(),
            s.positions(),
            s.local_matrix(),
        );
    }

    #[test]
    fn test_radial_gradient_accessors_agree_with_serialize() {
        let (colors, positions) = stops();
        let shader: ShaderRef = Arc::new(
            RadialGradient::new(
                Point::new(5.0, 6.0),
                7.0,
                colors,
                positions,
                TileMode::Repeat,
            )
            .with_flags(GradientFlags::INTERPOLATE_PREMUL),
        );
        let s = concrete::<RadialGradient>(&shader);
        assert!(s.flags().contains(GradientFlags::INTERPOLATE_PREMUL));
        let bytes = shader.serialize().unwrap();
        let mut w = Wire(&bytes);
        assert_eq!(w.u8(), SHADER_KIND_RADIAL_GRADIENT);
        assert_eq!(w.point(), s.center());
        assert_eq!(w.f32(), s.radius());
        w.expect_gradient_common(
            s.tile_mode(),
            s.flags(),
            s.colors(),
            s.positions(),
            s.local_matrix(),
        );
    }

    #[test]
    fn test_sweep_gradient_accessors_agree_with_serialize() {
        let (colors, positions) = stops();
        let shader: ShaderRef = Arc::new(
            SweepGradient::new(
                Point::new(5.0, 6.0),
                15.0,
                270.0,
                colors,
                positions,
                TileMode::Decal,
            )
            .with_flags(GradientFlags::INTERPOLATE_PREMUL)
            .with_local_matrix(Matrix::translate(1.0, 2.0)),
        );
        let s = concrete::<SweepGradient>(&shader);
        assert_eq!(s.tile_mode(), TileMode::Decal);
        assert_eq!(s.flags(), GradientFlags::INTERPOLATE_PREMUL);
        let bytes = shader.serialize().unwrap();
        let mut w = Wire(&bytes);
        assert_eq!(w.u8(), SHADER_KIND_SWEEP_GRADIENT);
        assert_eq!(w.point(), s.center());
        assert_eq!(w.f32(), s.start_angle());
        assert_eq!(w.f32(), s.end_angle());
        w.expect_gradient_common(
            s.tile_mode(),
            s.flags(),
            s.colors(),
            s.positions(),
            s.local_matrix(),
        );
        // The default flags are reported as empty.
        let plain = SweepGradient::new_full(Point::new(0.0, 0.0), vec![], None);
        assert_eq!(plain.flags(), GradientFlags::empty());
        assert_eq!(plain.tile_mode(), TileMode::Clamp);
    }

    #[test]
    fn test_two_point_conical_accessors_agree_with_serialize() {
        let (colors, positions) = stops();
        let shader: ShaderRef = Arc::new(
            TwoPointConicalGradient::new(
                Point::new(1.0, 2.0),
                3.0,
                Point::new(4.0, 5.0),
                6.0,
                colors,
                positions,
                TileMode::Repeat,
            )
            .with_flags(GradientFlags::INTERPOLATE_PREMUL)
            .with_local_matrix(Matrix::scale(0.5, 0.25)),
        );
        let s = concrete::<TwoPointConicalGradient>(&shader);
        assert_eq!(s.flags(), GradientFlags::INTERPOLATE_PREMUL);
        let bytes = shader.serialize().unwrap();
        let mut w = Wire(&bytes);
        assert_eq!(w.u8(), SHADER_KIND_TWO_POINT_CONICAL);
        assert_eq!(w.point(), s.start_center());
        assert_eq!(w.f32(), s.start_radius());
        assert_eq!(w.point(), s.end_center());
        assert_eq!(w.f32(), s.end_radius());
        w.expect_gradient_common(
            s.tile_mode(),
            s.flags(),
            s.colors(),
            s.positions(),
            s.local_matrix(),
        );
    }

    #[test]
    fn test_image_shader_accessors_agree_with_serialize() {
        use skia_rs_core::color::{AlphaType, ColorType};
        let pixels = Arc::new((0..24u8).collect::<Vec<u8>>());
        let info =
            skia_rs_core::pixel::ImageInfo::new(3, 2, ColorType::Bgra8888, AlphaType::Unpremul)
                .unwrap();
        let shader: ShaderRef = Arc::new(
            ImageShader::with_pixels(
                Arc::clone(&pixels),
                info,
                TileMode::Mirror,
                TileMode::Decal,
                SamplingOptions::TRILINEAR,
            )
            .with_local_matrix(Matrix::scale(2.0, 2.0)),
        );
        let s = concrete::<ImageShader>(&shader);
        // The view borrows the shader's buffer: same allocation, no copy.
        assert!(std::ptr::eq(s.pixels().unwrap().as_ptr(), pixels.as_ptr()));
        assert!(Arc::ptr_eq(s.shared_pixels().unwrap(), &pixels));
        let bytes = shader.serialize().unwrap();
        let mut w = Wire(&bytes);
        assert_eq!(w.u8(), SHADER_KIND_IMAGE);
        let b = s.bounds();
        assert_eq!(
            [w.f32(), w.f32(), w.f32(), w.f32()],
            [b.left, b.top, b.right, b.bottom]
        );
        assert_eq!(w.u8(), s.tile_mode_x() as u8);
        assert_eq!(w.u8(), s.tile_mode_y() as u8);
        assert_eq!(w.u8(), s.sampling().filter as u8);
        assert_eq!(w.u8(), s.sampling().mipmap as u8);
        assert_eq!(w.u8(), 1);
        assert_eq!(w.matrix(), s.local_matrix().unwrap().values);
        let info = s.image_info().unwrap();
        assert_eq!(w.u8(), 1);
        assert_eq!(w.i32(), info.width());
        assert_eq!(w.i32(), info.height());
        assert_eq!(w.u8(), color_type_tag(info.color_type));
        assert_eq!(w.u8(), info.alpha_type as u8);
        assert_eq!(usize::try_from(w.u32()).unwrap(), s.pixels().unwrap().len());
        assert_eq!(w.0, s.pixels().unwrap());

        // Without pixels both views are absent, as in the serialized form.
        let bare: ShaderRef = Arc::new(ImageShader::with_tile_mode(
            Rect::from_xywh(0.0, 0.0, 4.0, 4.0),
            TileMode::Repeat,
            SamplingOptions::NEAREST,
        ));
        let s = concrete::<ImageShader>(&bare);
        assert!(s.pixels().is_none() && s.image_info().is_none() && s.shared_pixels().is_none());
        assert_eq!(bare.serialize().unwrap().last(), Some(&0));
    }

    #[test]
    fn test_perlin_noise_accessors_agree_with_serialize() {
        let shader: ShaderRef =
            Arc::new(PerlinNoiseShader::turbulence(0.1, 0.2, 5, 9.0).with_tile_size(64, 32));
        let s = concrete::<PerlinNoiseShader>(&shader);
        let bytes = shader.serialize().unwrap();
        let mut w = Wire(&bytes);
        assert_eq!(w.u8(), SHADER_KIND_PERLIN_NOISE);
        assert_eq!(w.u8(), u8::from(s.noise_type() == NoiseType::Turbulence));
        assert_eq!(w.f32(), s.base_frequency_x());
        assert_eq!(w.f32(), s.base_frequency_y());
        assert_eq!(w.i32(), s.num_octaves());
        assert_eq!(w.f32(), s.seed());
        assert_eq!(w.u8(), 1);
        assert_eq!(Some((w.i32(), w.i32())), s.tile_size());
        assert_eq!(w.0, [0u8; 0]);
        assert_eq!(
            PerlinNoiseShader::fractal_noise(0.1, 0.1, 1, 0.0).tile_size(),
            None
        );
    }

    #[test]
    fn test_composite_shader_accessors_agree_with_serialize() {
        let red: ShaderRef = Arc::new(ColorShader::new(Color4f::new(1.0, 0.0, 0.0, 1.0)));
        let empty: ShaderRef = Arc::new(EmptyShader::new());

        let blend: ShaderRef = Arc::new(BlendShader::new(
            crate::BlendMode::Multiply,
            Arc::clone(&empty),
            Arc::clone(&red),
        ));
        let s = concrete::<BlendShader>(&blend);
        let bytes = blend.serialize().unwrap();
        let mut w = Wire(&bytes);
        assert_eq!(w.u8(), SHADER_KIND_BLEND);
        assert_eq!(w.u8(), s.blend_mode() as u8);
        assert_eq!(w.child(), s.src().serialize().unwrap());
        assert_eq!(w.child(), s.dst().serialize().unwrap());
        assert_eq!(w.0, [0u8; 0]);
        assert!(Arc::ptr_eq(s.src(), &red) && Arc::ptr_eq(s.dst(), &empty));

        let compose: ShaderRef = Arc::new(ComposeShader::new(
            Arc::clone(&red),
            Arc::clone(&empty),
            crate::BlendMode::Screen,
        ));
        let s = concrete::<ComposeShader>(&compose);
        let bytes = compose.serialize().unwrap();
        let mut w = Wire(&bytes);
        assert_eq!(w.u8(), SHADER_KIND_COMPOSE);
        assert_eq!(w.u8(), s.blend_mode() as u8);
        assert_eq!(w.child(), s.outer().serialize().unwrap());
        assert_eq!(w.child(), s.inner().serialize().unwrap());
        assert_eq!(w.0, [0u8; 0]);

        let local: ShaderRef = Arc::new(LocalMatrixShader::new(
            Arc::clone(&red),
            Matrix::translate(3.0, 4.0),
        ));
        let s = concrete::<LocalMatrixShader>(&local);
        let bytes = local.serialize().unwrap();
        let mut w = Wire(&bytes);
        assert_eq!(w.u8(), SHADER_KIND_LOCAL_MATRIX);
        assert_eq!(w.matrix(), s.matrix().values);
        assert_eq!(w.child(), s.inner().serialize().unwrap());
        assert_eq!(w.0, [0u8; 0]);
        assert!(Arc::ptr_eq(s.inner(), &red));
        // The nested shader is reachable the same way.
        assert_eq!(concrete::<ColorShader>(s.inner()).color().r, 1.0);

        assert!(empty.as_any().unwrap().is::<EmptyShader>());
        assert_eq!(empty.serialize().unwrap(), [SHADER_KIND_EMPTY]);
    }
    #[test]
    fn test_conical_focal_on_edge_uses_a_relative_threshold() {
        // |c1 - c0| equals r1 - r0 up to rounding: the quadratic term `a`
        // is noise (about 1e-5 here), far above an absolute epsilon.
        let c0 = Point::new(8.115_165, 21.664_95);
        let c1 = Point::new(18.209_087, 13.681_476);
        let gradient = TwoPointConicalGradient::new(
            c0,
            0.0,
            c1,
            12.869_465,
            vec![
                Color4f::new(0.0, 0.0, 0.0, 1.0),
                Color4f::new(1.0, 1.0, 1.0, 1.0),
            ],
            None,
            TileMode::Clamp,
        );
        // On the axis, c0 + s * (c1 - c0) lies on the circle of t = s / 2.
        for s in [0.2f32, 0.5, 1.0, 1.5, 1.9] {
            let x = s.mul_add(c1.x - c0.x, c0.x);
            let y = s.mul_add(c1.y - c0.y, c0.y);
            let got = gradient.sample(x, y);
            assert!((got.r - s / 2.0).abs() < 2e-3, "s = {s}: {got:?}");
            assert!((got.a - 1.0).abs() < 1e-6);
        }
        // Behind the focal point there is no circle.
        let behind = gradient.sample(2.0f32.mul_add(c0.x, -c1.x), 2.0f32.mul_add(c0.y, -c1.y));
        assert_eq!(behind, Color4f::transparent());
    }

    #[test]
    fn test_degenerate_radial_gradient_follows_skia() {
        let colors = vec![
            Color4f::new(1.0, 0.0, 0.0, 1.0),
            Color4f::new(0.0, 1.0, 0.0, 1.0),
            Color4f::new(0.0, 0.0, 1.0, 0.5),
        ];
        let make = |radius: Scalar, positions: Option<Vec<Scalar>>, mode: TileMode| {
            RadialGradient::new(
                Point::new(4.0, 4.0),
                radius,
                colors.clone(),
                positions,
                mode,
            )
        };
        for radius in [0.0, 1.0 / 65536.0, -3.0, Scalar::NAN] {
            for (x, y) in [(4.0, 4.0), (9.0, -2.0)] {
                // Clamp: the last color (premultiplied), the centre included.
                let clamp = make(radius, None, TileMode::Clamp).sample(x, y);
                assert_eq!(clamp, Color4f::new(0.0, 0.0, 0.5, 0.5));
                // Decal: nothing.
                let decal = make(radius, None, TileMode::Decal).sample(x, y);
                assert_eq!(decal, Color4f::transparent());
                // Repeat and Mirror: the average color, weighted by the
                // stop positions, then premultiplied.
                for mode in [TileMode::Repeat, TileMode::Mirror] {
                    let even = make(radius, None, mode).sample(x, y);
                    let want = Color4f::new(0.25, 0.5, 0.25, 0.875).premul();
                    assert!((even.r - want.r).abs() < 1e-6 && (even.g - want.g).abs() < 1e-6);
                    assert!((even.b - want.b).abs() < 1e-6 && (even.a - want.a).abs() < 1e-6);
                    // Stops at 0.5, 0.5, 0.75: red up to 0.5, green to blue
                    // over a quarter, blue for the last quarter.
                    let stops = Some(vec![0.5, 0.5, 0.75]);
                    let uneven = make(radius, stops, mode).sample(x, y);
                    let want = Color4f::new(0.5, 0.125, 0.375, 0.8125).premul();
                    assert!((uneven.r - want.r).abs() < 1e-6 && (uneven.g - want.g).abs() < 1e-6);
                    assert!((uneven.b - want.b).abs() < 1e-6 && (uneven.a - want.a).abs() < 1e-6);
                }
            }
        }
        // A small but real radius is an ordinary gradient.
        let real = make(0.01, None, TileMode::Clamp);
        assert_eq!(real.sample(4.0, 4.0), Color4f::new(1.0, 0.0, 0.0, 1.0));
    }

    #[test]
    fn test_single_color_decal_gradient_is_the_color_everywhere() {
        let red = Color4f::new(1.0, 0.0, 0.0, 1.0);
        let decal = LinearGradient::new(
            Point::new(0.0, 0.0),
            Point::new(10.0, 0.0),
            vec![red],
            None,
            TileMode::Decal,
        );
        // `SkGradientShader::Make*` with one color is
        // `SkShaders::Color(colors[0])`: no tiling applies.
        assert_eq!(decal.sample(5.0, 0.0), red);
        assert_eq!(decal.sample(-1.0, 0.0), red);
        assert_eq!(decal.sample(11.0, 0.0), red);
        assert!(decal.is_opaque());
        let clamp = LinearGradient::new(
            Point::new(0.0, 0.0),
            Point::new(10.0, 0.0),
            vec![red],
            None,
            TileMode::Clamp,
        );
        assert_eq!(clamp.sample(-1.0, 0.0), red);
    }

    #[test]
    fn test_is_opaque_of_a_long_wrapper_chain_does_not_recurse() {
        let mut shader: ShaderRef = Arc::new(ColorShader::new(Color4f::new(0.0, 0.0, 0.0, 1.0)));
        for i in 0..200_000 {
            shader = if i % 2 == 0 {
                Arc::new(LocalMatrixShader::new(shader, Matrix::identity()))
            } else {
                let solid: ShaderRef = Arc::new(ColorShader::new(Color4f::new(1.0, 1.0, 1.0, 1.0)));
                Arc::new(ComposeShader::new(solid, shader, crate::BlendMode::SrcOver))
            };
        }
        assert!(shader.is_opaque());
        let clear: ShaderRef = Arc::new(ComposeShader::new(
            Arc::new(EmptyShader::new()),
            Arc::clone(&shader),
            crate::BlendMode::SrcOver,
        ));
        assert!(!clear.is_opaque());
        // Dropping an `Arc` chain this long recurses once per link; the
        // test is about `is_opaque`, so the chain is leaked instead.
        drop(clear);
        std::mem::forget(shader);
    }

    fn rgb3() -> Vec<Color4f> {
        vec![
            Color4f::new(1.0, 0.0, 0.0, 1.0),
            Color4f::new(0.0, 1.0, 0.0, 1.0),
            Color4f::new(0.0, 0.0, 1.0, 1.0),
        ]
    }

    #[test]
    fn test_gradient_hard_stop_takes_the_later_color_at_the_stop() {
        let [red, green, blue] = [rgb3()[0], rgb3()[1], rgb3()[2]];
        // [0, 1, 1]: clamped past the end is t = 1, which Skia's stop
        // search (`t >= ts[i]`) puts in the last interval.
        let g = LinearGradient::new(
            Point::new(0.0, 0.0),
            Point::new(10.0, 0.0),
            rgb3(),
            Some(vec![0.0, 1.0, 1.0]),
            TileMode::Clamp,
        );
        assert_eq!(g.sample(15.0, 0.0), blue);
        assert_eq!(g.sample(10.0, 0.0), blue);
        assert_eq!(g.sample(0.0, 0.0), red);
        // A hard stop in the middle: t = 0.5 is already the later color.
        let g = LinearGradient::new(
            Point::new(0.0, 0.0),
            Point::new(10.0, 0.0),
            vec![red, green, blue, blue],
            Some(vec![0.0, 0.5, 0.5, 1.0]),
            TileMode::Clamp,
        );
        assert_eq!(g.sample(5.0, 0.0), blue);
        // A hard stop at 0: t = 0 is the second color.
        let g = LinearGradient::new(
            Point::new(0.0, 0.0),
            Point::new(10.0, 0.0),
            rgb3(),
            Some(vec![0.0, 0.0, 1.0]),
            TileMode::Clamp,
        );
        assert_eq!(g.sample(0.0, 0.0), green);
        assert_eq!(g.sample(-5.0, 0.0), green);
    }

    #[test]
    fn test_degenerate_linear_gradient_follows_make_degenerate_gradient() {
        let make =
            |tile, end: Point| LinearGradient::new(Point::new(5.0, 5.0), end, rgb3(), None, tile);
        let same = Point::new(5.0, 5.0);
        assert_eq!(make(TileMode::Clamp, same).sample(0.0, 0.0), rgb3()[2]);
        assert_eq!(
            make(TileMode::Decal, same).sample(5.0, 5.0),
            Color4f::transparent()
        );
        let average = Color4f::new(0.25, 0.5, 0.25, 1.0);
        assert_eq!(make(TileMode::Repeat, same).sample(0.0, 0.0), average);
        assert_eq!(make(TileMode::Mirror, same).sample(9.0, 1.0), average);
        // Within 1/32768 counts as the same point.
        let near = Point::new(5.0 + 1.0 / 65536.0, 5.0);
        assert_eq!(make(TileMode::Clamp, near).sample(0.0, 0.0), rgb3()[2]);
        let nan = Point::new(Scalar::NAN, 5.0);
        assert_eq!(make(TileMode::Clamp, nan).sample(0.0, 0.0), rgb3()[2]);
    }

    #[test]
    fn test_degenerate_gradient_averages_unpremultiplied_colors() {
        // `MakeDegenerateGradient` averages the colors as given, whatever
        // the interpolation flags: (0.5, 0, 0, 0.5) unpremultiplied.
        let colors = vec![Color4f::new(1.0, 0.0, 0.0, 1.0), Color4f::transparent()];
        let same = Point::new(5.0, 5.0);
        let expected = Color4f::new(0.5, 0.0, 0.0, 0.5).premul();
        for flags in [GradientFlags::empty(), GradientFlags::INTERPOLATE_PREMUL] {
            let g = LinearGradient::new(same, same, colors.clone(), None, TileMode::Repeat)
                .with_flags(flags);
            assert_eq!(g.sample(0.0, 0.0), expected, "{flags:?}");
        }
    }

    #[test]
    fn test_conical_gradient_with_equal_circles_is_degenerate() {
        let make = |tile, r: Scalar| {
            TwoPointConicalGradient::new(
                Point::new(50.0, 50.0),
                r,
                Point::new(50.0, 50.0),
                r,
                rgb3(),
                None,
                tile,
            )
        };
        // Clamp, r > 0: the first color inside the circle, the last outside.
        let clamp = make(TileMode::Clamp, 20.0);
        assert_eq!(clamp.sample(50.0, 50.0), rgb3()[0]);
        assert_eq!(clamp.sample(60.0, 50.0), rgb3()[0]);
        assert_eq!(clamp.sample(80.0, 50.0), rgb3()[2]);
        // Otherwise the default degenerate gradient.
        let average = Color4f::new(0.25, 0.5, 0.25, 1.0);
        assert_eq!(make(TileMode::Repeat, 20.0).sample(60.0, 50.0), average);
        assert_eq!(
            make(TileMode::Decal, 20.0).sample(60.0, 50.0),
            Color4f::transparent()
        );
        assert_eq!(make(TileMode::Clamp, 0.0).sample(60.0, 50.0), rgb3()[2]);
    }

    #[test]
    fn test_sweep_gradient_follows_make_sweep() {
        let make = |start: Scalar, end: Scalar, tile| {
            SweepGradient::new(Point::new(0.0, 0.0), start, end, rgb3(), None, tile)
        };
        // Equal angles, Clamp: the first color from 0 up to the angle,
        // the last color past it.
        let g = make(90.0, 90.0, TileMode::Clamp);
        assert_eq!(g.sample(-10.0, 0.0), rgb3()[2]); // 180 degrees
        assert_eq!(g.sample(10.0, 10.0), rgb3()[0]); // 45 degrees
        // Equal angles otherwise: the default degenerate gradient.
        let average = Color4f::new(0.25, 0.5, 0.25, 1.0);
        assert_eq!(
            make(90.0, 90.0, TileMode::Repeat).sample(-10.0, 0.0),
            average
        );
        assert_eq!(
            make(0.0, 0.0, TileMode::Clamp).sample(-10.0, 0.0),
            rgb3()[2]
        );
        assert_eq!(
            make(90.0, 90.0, TileMode::Decal).sample(-10.0, 0.0),
            Color4f::transparent()
        );
        // A reversed or non-finite sweep makes no shader in Skia.
        for (start, end) in [(270.0, 90.0), (Scalar::NAN, 90.0), (0.0, Scalar::INFINITY)] {
            let g = make(start, end, TileMode::Clamp);
            assert_eq!(g.sample(-10.0, 0.0), Color4f::transparent());
            assert!(!g.is_opaque());
        }
    }

    #[test]
    fn test_single_color_gradients_are_solid_colors() {
        let red = Color4f::new(1.0, 0.0, 0.0, 1.0);
        let shaders: Vec<ShaderRef> = vec![
            Arc::new(RadialGradient::new(
                Point::new(0.0, 0.0),
                10.0,
                vec![red],
                None,
                TileMode::Decal,
            )),
            Arc::new(SweepGradient::new(
                Point::new(0.0, 0.0),
                0.0,
                90.0,
                vec![red],
                None,
                TileMode::Decal,
            )),
            Arc::new(TwoPointConicalGradient::new(
                Point::new(0.0, 0.0),
                1.0,
                Point::new(10.0, 0.0),
                2.0,
                vec![red],
                None,
                TileMode::Decal,
            )),
        ];
        for shader in shaders {
            // Far outside, and outside the cone of the conical gradient.
            assert_eq!(shader.sample(-100.0, 37.0), red);
            assert!(shader.is_opaque());
        }
    }

    #[test]
    fn alpha_only_image_takes_the_paint_color_in_context() {
        let info = skia_rs_core::pixel::ImageInfo::new(
            1,
            1,
            skia_rs_core::ColorType::Alpha8,
            skia_rs_core::AlphaType::Premul,
        )
        .unwrap();
        let shader = ImageShader::with_pixels(
            Arc::new(vec![128]),
            info,
            TileMode::Repeat,
            TileMode::Repeat,
            SamplingOptions::default(),
        );
        let rgba = |c: Color4f| [c.r, c.g, c.b, c.a];
        let a = 128.0 / 255.0;
        assert_eq!(rgba(shader.sample(0.5, 0.5)), [0.0, 0.0, 0.0, a]);
        {
            // Clamped, opaque: the paint alpha is not the shader's to apply.
            let _red = enter_paint_color(Some(Color4f::new(2.0, 0.0, -1.0, 0.25)));
            assert_eq!(rgba(shader.sample(0.5, 0.5)), [a, 0.0, 0.0, a]);
            {
                // A nested draw without a paint color sees none.
                let _none = enter_paint_color(None);
                assert_eq!(rgba(shader.sample(0.5, 0.5)), [0.0, 0.0, 0.0, a]);
            }
            assert_eq!(rgba(shader.sample(0.5, 0.5)), [a, 0.0, 0.0, a]);
        }
        assert_eq!(paint_color(), None);
        assert_eq!(rgba(shader.sample(0.5, 0.5)), [0.0, 0.0, 0.0, a]);
    }
}
