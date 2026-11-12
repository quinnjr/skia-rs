//! Color, mask, and image filters.

use crate::shader::{
    MAX_DESERIALIZE_DEPTH, TileMode, has_bytes, sample_with_local_matrix, serialize_nested,
};
use skia_rs_core::cast::{
    f32_to_u8_sat, floor_to_i32, round_to_i32, saturate_to_i32, scalar_from_i32,
};
use skia_rs_core::{Color4f, Rect, Scalar, mul_div_255_round};
use std::collections::VecDeque;
use std::sync::Arc;

/// Truncating (non-rounding), saturating `f32` -> `u8` cast.
///
/// Matches the `f32_to_u8_trunc(x)` idiom used throughout this
/// file's pixel math, which truncates toward zero rather than rounding.
/// Differs from [`f32_to_u8_sat`], which additionally rounds to the
/// nearest integer; that rounding would change these filters' output by
/// up to one LSB per channel, so it is not used here.
#[inline]
fn f32_to_u8_trunc(x: f32) -> u8 {
    u8::try_from(saturate_to_i32(x).clamp(0, 255)).unwrap_or(0)
}

/// Validate a pixel buffer against its dimensions.
///
/// Returns the `width * height * channels` prefix of `buf`, or `None` when a
/// dimension is zero, the size overflows, or the buffer is too short. Filters
/// treat `None` as "nothing to do" instead of indexing out of bounds.
fn checked_buffer(
    buf: &mut [u8],
    width: usize,
    height: usize,
    channels: usize,
) -> Option<&mut [u8]> {
    let len = width.checked_mul(height)?.checked_mul(channels)?;
    if len == 0 {
        return None;
    }
    buf.get_mut(..len)
}

/// Coordinate of the center of pixel `index` along one axis.
#[inline]
fn pixel_center(index: usize) -> Scalar {
    scalar_from_i32(i32::try_from(index).unwrap_or(i32::MAX)) + 0.5
}

/// Source index read by destination `pos` after a shift by `offset` pixels.
///
/// Returns `None` when the source falls outside `0..size`; such taps are
/// transparent (Skia's offset and drop-shadow filters do not extend edges).
#[inline]
fn shifted_index(pos: usize, offset: i64, size: usize) -> Option<usize> {
    let src = i64::try_from(pos).ok()?.checked_sub(offset)?;
    usize::try_from(src).ok().filter(|&s| s < size)
}

// =============================================================================
// Serialization Kind Constants
// =============================================================================

// MaskFilter kinds
pub(crate) const MASK_FILTER_KIND_BLUR: u8 = 1;
pub(crate) const MASK_FILTER_KIND_SHADER: u8 = 2;
pub(crate) const MASK_FILTER_KIND_TABLE: u8 = 3;

// ColorFilter kinds
pub(crate) const COLOR_FILTER_KIND_MATRIX: u8 = 1;

// ImageFilter kinds
pub(crate) const IMAGE_FILTER_KIND_BLUR: u8 = 1;
pub(crate) const IMAGE_FILTER_KIND_DROP_SHADOW: u8 = 2;
pub(crate) const IMAGE_FILTER_KIND_MORPHOLOGY: u8 = 3;
pub(crate) const IMAGE_FILTER_KIND_COLOR_FILTER: u8 = 4;
pub(crate) const IMAGE_FILTER_KIND_DISPLACEMENT_MAP: u8 = 5;
pub(crate) const IMAGE_FILTER_KIND_LIGHTING: u8 = 6;
pub(crate) const IMAGE_FILTER_KIND_COMPOSE: u8 = 7;
pub(crate) const IMAGE_FILTER_KIND_MERGE: u8 = 8;
pub(crate) const IMAGE_FILTER_KIND_OFFSET: u8 = 9;
pub(crate) const IMAGE_FILTER_KIND_MATRIX_CONVOLUTION: u8 = 10;
pub(crate) const IMAGE_FILTER_KIND_TILE: u8 = 11;
pub(crate) const IMAGE_FILTER_KIND_BLEND: u8 = 12;
pub(crate) const IMAGE_FILTER_KIND_ARITHMETIC: u8 = 13;

thread_local! {
    /// Nesting level of the image filter being serialized on this thread.
    static IMAGE_FILTER_SERIALIZE_DEPTH: std::cell::Cell<usize> =
        const { std::cell::Cell::new(0) };
}

/// Serialize an input of an image filter, or `None` if it cannot be
/// serialized or sits deeper than the reader accepts
/// ([`MAX_DESERIALIZE_DEPTH`]).
fn serialize_nested_filter(filter: &ImageFilterRef) -> Option<Vec<u8>> {
    serialize_nested(&IMAGE_FILTER_SERIALIZE_DEPTH, || filter.serialize())
}

/// A color filter that transforms colors.
pub trait ColorFilter: Send + Sync + std::fmt::Debug {
    /// Filter a color.
    fn filter_color(&self, color: Color4f) -> Color4f;

    /// Serialize this filter for persistence. Returns None if the filter
    /// is not serializable (e.g., user-provided types).
    fn serialize(&self) -> Option<Vec<u8>> {
        None
    }
}

/// A matrix color filter.
#[derive(Debug, Clone)]
pub struct ColorMatrixFilter {
    /// 5x4 color matrix (row-major, last column is translation).
    matrix: [Scalar; 20],
}

impl ColorMatrixFilter {
    /// Create a new color matrix filter.
    #[must_use]
    pub const fn new(matrix: [Scalar; 20]) -> Self {
        Self { matrix }
    }

    /// Create an identity color matrix.
    #[must_use]
    pub const fn identity() -> Self {
        Self::new([
            1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0,
            0.0, 1.0, 0.0,
        ])
    }

    /// Create a saturation filter.
    #[must_use]
    pub fn saturation(sat: Scalar) -> Self {
        let s = sat;
        let ms = 1.0 - s;
        // SkColorMatrix::setSaturation weights (kHueR/kHueG/kHueB).
        let r = 0.213 * ms;
        let g = 0.715 * ms;
        let b = 0.072 * ms;

        Self::new([
            r + s,
            g,
            b,
            0.0,
            0.0,
            r,
            g + s,
            b,
            0.0,
            0.0,
            r,
            g,
            b + s,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            1.0,
            0.0,
        ])
    }

    /// Create a color matrix filter that adjusts brightness.
    ///
    /// A value of 0.0 is no change; positive values brighten, negative darken.
    /// Implemented as adding `amount` to the RGB bias (translation column).
    #[must_use]
    pub const fn brightness(amount: Scalar) -> Self {
        let mut m = [0.0f32; 20];
        m[0] = 1.0;
        m[6] = 1.0;
        m[12] = 1.0;
        m[18] = 1.0;
        m[4] = amount;
        m[9] = amount;
        m[14] = amount;
        Self::new(m)
    }

    /// Create a color matrix filter that adjusts contrast.
    ///
    /// A value of 1.0 is no change; values > 1 increase contrast, < 1 decrease.
    #[must_use]
    pub fn contrast(amount: Scalar) -> Self {
        // result = (src - 0.5) * amount + 0.5
        //        = src * amount + (0.5 - 0.5 * amount)
        let bias = 0.5f32.mul_add(-amount, 0.5);
        let mut m = [0.0f32; 20];
        m[0] = amount;
        m[6] = amount;
        m[12] = amount;
        m[18] = 1.0;
        m[4] = bias;
        m[9] = bias;
        m[14] = bias;
        Self::new(m)
    }

    /// Create a color matrix filter that rotates hue by `degrees`.
    #[must_use]
    pub fn hue_rotate(degrees: Scalar) -> Self {
        let r = degrees.to_radians();
        let cos_a = r.cos();
        let sin_a = r.sin();
        // Reference: W3C feColorMatrix hueRotate
        let m = [
            sin_a.mul_add(-0.213, cos_a.mul_add(0.787, 0.213)),
            sin_a.mul_add(-0.715, cos_a.mul_add(-0.715, 0.715)),
            sin_a.mul_add(0.928, cos_a.mul_add(-0.072, 0.072)),
            0.0,
            0.0,
            sin_a.mul_add(0.143, cos_a.mul_add(-0.213, 0.213)),
            sin_a.mul_add(0.140, cos_a.mul_add(0.285, 0.715)),
            sin_a.mul_add(-0.283, cos_a.mul_add(-0.072, 0.072)),
            0.0,
            0.0,
            sin_a.mul_add(-0.787, cos_a.mul_add(-0.213, 0.213)),
            sin_a.mul_add(0.715, cos_a.mul_add(-0.715, 0.715)),
            sin_a.mul_add(0.072, cos_a.mul_add(0.928, 0.072)),
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            1.0,
            0.0,
        ];
        Self::new(m)
    }

    /// Create a color matrix filter that inverts RGB channels.
    #[must_use]
    pub const fn invert() -> Self {
        let m = [
            -1.0, 0.0, 0.0, 0.0, 1.0, 0.0, -1.0, 0.0, 0.0, 1.0, 0.0, 0.0, -1.0, 0.0, 1.0, 0.0, 0.0,
            0.0, 1.0, 0.0,
        ];
        Self::new(m)
    }

    /// Create a color matrix filter that applies a sepia tone.
    #[must_use]
    pub const fn sepia() -> Self {
        let m = [
            0.393, 0.769, 0.189, 0.0, 0.0, 0.349, 0.686, 0.168, 0.0, 0.0, 0.272, 0.534, 0.131, 0.0,
            0.0, 0.0, 0.0, 0.0, 1.0, 0.0,
        ];
        Self::new(m)
    }

    /// Create a color matrix filter that converts to grayscale using
    /// luminance weights (Rec. 601).
    #[must_use]
    pub const fn grayscale() -> Self {
        let r = 0.299;
        let g = 0.587;
        let b = 0.114;
        let m = [
            r, g, b, 0.0, 0.0, r, g, b, 0.0, 0.0, r, g, b, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0,
        ];
        Self::new(m)
    }
}

impl ColorFilter for ColorMatrixFilter {
    fn filter_color(&self, color: Color4f) -> Color4f {
        let m = &self.matrix;
        Color4f {
            r: m[3].mul_add(
                color.a,
                m[2].mul_add(color.b, m[0].mul_add(color.r, m[1] * color.g)),
            ) + m[4],
            g: m[8].mul_add(
                color.a,
                m[7].mul_add(color.b, m[5].mul_add(color.r, m[6] * color.g)),
            ) + m[9],
            b: m[13].mul_add(
                color.a,
                m[12].mul_add(color.b, m[10].mul_add(color.r, m[11] * color.g)),
            ) + m[14],
            a: m[18].mul_add(
                color.a,
                m[17].mul_add(color.b, m[15].mul_add(color.r, m[16] * color.g)),
            ) + m[19],
        }
    }

    fn serialize(&self) -> Option<Vec<u8>> {
        let mut buf = vec![COLOR_FILTER_KIND_MATRIX];
        for v in &self.matrix {
            buf.extend_from_slice(&v.to_le_bytes());
        }
        Some(buf)
    }
}

/// Blur style for mask filters.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[repr(u8)]
pub enum BlurStyle {
    /// Normal blur.
    #[default]
    Normal = 0,
    /// Solid blur (inner visible).
    Solid,
    /// Outer blur only.
    Outer,
    /// Inner blur only.
    Inner,
}

/// A mask filter (blur, emboss, etc.).
pub trait MaskFilter: Send + Sync + std::fmt::Debug {
    /// Get the blur radius if this is a blur filter.
    fn blur_radius(&self) -> Option<Scalar>;

    /// Apply the filter to an alpha mask in place.
    ///
    /// `mask` is a row-major `width * height` bytes of alpha values.
    /// Default implementation is a no-op — concrete filters override.
    fn apply_mask(&self, mask: &mut [u8], width: usize, height: usize) {
        let _ = (mask, width, height);
    }

    /// Serialize this filter for persistence. Returns None if the filter
    /// is not serializable (e.g., user-provided types).
    fn serialize(&self) -> Option<Vec<u8>> {
        None
    }
}

/// A blur mask filter.
#[derive(Debug, Clone)]
pub struct BlurMaskFilter {
    style: BlurStyle,
    sigma: Scalar,
}

impl BlurMaskFilter {
    /// Create a new blur mask filter.
    #[must_use]
    pub const fn new(style: BlurStyle, sigma: Scalar) -> Self {
        Self { style, sigma }
    }

    /// Get the blur style.
    #[must_use]
    pub const fn style(&self) -> BlurStyle {
        self.style
    }

    /// Get the sigma value.
    #[must_use]
    pub const fn sigma(&self) -> Scalar {
        self.sigma
    }
}

impl MaskFilter for BlurMaskFilter {
    fn blur_radius(&self) -> Option<Scalar> {
        Some(self.sigma)
    }

    fn apply_mask(&self, mask: &mut [u8], width: usize, height: usize) {
        let Some(mask) = checked_buffer(mask, width, height, 1) else {
            return;
        };
        let window = gaussian_box_window(self.sigma);
        if window <= 1 {
            // No effective blur. Per SkBlurMask::BoxBlur, Outer style then
            // produces an empty mask; other styles keep the original.
            if self.style == BlurStyle::Outer {
                mask.fill(0);
            }
            return;
        }

        // Keep the source mask for style composition.
        let src: Vec<u8> = mask.to_vec();

        // Separable three-pass box approximation of the Gaussian.
        gaussian_blur_axis(mask, width, height, 1, true, window, TileMode::Clamp);
        gaussian_blur_axis(mask, width, height, 1, false, window, TileMode::Clamp);

        // Compose the blur with the source per SkBlurMask's style handling.
        match self.style {
            BlurStyle::Normal => {}
            BlurStyle::Solid => {
                // src UNION blur: d = s + d - s*d (clamp_solid_with_orig).
                for (d, &s) in mask.iter_mut().zip(src.iter()) {
                    let blur = u32::from(*d);
                    let s = u32::from(s);
                    let combined = (s + blur - u32::from(mul_div_255_round(s, blur))).min(255);
                    *d = u8::try_from(combined).unwrap_or(u8::MAX);
                }
            }
            BlurStyle::Outer => {
                // blur MINUS src: d = d * (1 - s) (clamp_outer_with_orig).
                for (d, &s) in mask.iter_mut().zip(src.iter()) {
                    *d = mul_div_255_round(u32::from(*d), 255 - u32::from(s));
                }
            }
            BlurStyle::Inner => {
                // blur INTERSECT src: d = d * s (merge_src_with_blur).
                for (d, &s) in mask.iter_mut().zip(src.iter()) {
                    *d = mul_div_255_round(u32::from(*d), u32::from(s));
                }
            }
        }
    }

    fn serialize(&self) -> Option<Vec<u8>> {
        let mut buf = vec![MASK_FILTER_KIND_BLUR];
        buf.push(self.style as u8);
        buf.extend_from_slice(&self.sigma.to_le_bytes());
        Some(buf)
    }
}

/// An image filter.
pub trait ImageFilter: Send + Sync + std::fmt::Debug {
    /// Get the bounds that this filter affects.
    fn filter_bounds(&self, src: &Rect) -> Rect;

    /// Apply the filter to an RGBA8 image buffer in place.
    ///
    /// `pixels` is a row-major `width * height * 4` byte buffer.
    /// Default implementation is a no-op — concrete filters override.
    fn apply(&self, pixels: &mut [u8], width: usize, height: usize) {
        let _ = (pixels, width, height);
    }

    /// Serialize this filter for persistence. Returns None if the filter
    /// is not serializable (e.g., user-provided types).
    fn serialize(&self) -> Option<Vec<u8>> {
        None
    }
}

/// A blur image filter.
#[derive(Debug, Clone)]
pub struct BlurImageFilter {
    sigma_x: Scalar,
    sigma_y: Scalar,
    tile_mode: crate::shader::TileMode,
}

impl BlurImageFilter {
    /// Create a new blur image filter.
    #[must_use]
    pub const fn new(sigma_x: Scalar, sigma_y: Scalar, tile_mode: crate::shader::TileMode) -> Self {
        Self {
            sigma_x,
            sigma_y,
            tile_mode,
        }
    }
}

impl ImageFilter for BlurImageFilter {
    fn filter_bounds(&self, src: &Rect) -> Rect {
        // Blur expands bounds by ~3 sigma
        let dx = self.sigma_x * 3.0;
        let dy = self.sigma_y * 3.0;
        Rect::new(src.left - dx, src.top - dy, src.right + dx, src.bottom + dy)
    }

    fn apply(&self, pixels: &mut [u8], width: usize, height: usize) {
        let Some(pixels) = checked_buffer(pixels, width, height, 4) else {
            return;
        };
        // Three-box approximation of a Gaussian per axis, sampling beyond the
        // image edges according to the filter's tile mode.
        let window_x = gaussian_box_window(self.sigma_x);
        let window_y = gaussian_box_window(self.sigma_y);
        gaussian_blur_axis(pixels, width, height, 4, true, window_x, self.tile_mode);
        gaussian_blur_axis(pixels, width, height, 4, false, window_y, self.tile_mode);
    }

    fn serialize(&self) -> Option<Vec<u8>> {
        let mut buf = vec![IMAGE_FILTER_KIND_BLUR];
        buf.extend_from_slice(&self.sigma_x.to_le_bytes());
        buf.extend_from_slice(&self.sigma_y.to_le_bytes());
        buf.push(self.tile_mode as u8);
        Some(buf)
    }
}

/// A drop shadow image filter.
#[derive(Debug, Clone)]
pub struct DropShadowImageFilter {
    dx: Scalar,
    dy: Scalar,
    sigma_x: Scalar,
    sigma_y: Scalar,
    color: Color4f,
    shadow_only: bool,
}

impl DropShadowImageFilter {
    /// Create a new drop shadow filter.
    #[must_use]
    pub const fn new(
        dx: Scalar,
        dy: Scalar,
        sigma_x: Scalar,
        sigma_y: Scalar,
        color: Color4f,
        shadow_only: bool,
    ) -> Self {
        Self {
            dx,
            dy,
            sigma_x,
            sigma_y,
            color,
            shadow_only,
        }
    }
}

impl ImageFilter for DropShadowImageFilter {
    #[allow(
        clippy::similar_names,
        reason = "blur_dx/blur_dy are the conventional x/y-axis pair for this offset+blur computation"
    )]
    fn filter_bounds(&self, src: &Rect) -> Rect {
        let blur_dx = self.sigma_x * 3.0;
        let blur_dy = self.sigma_y * 3.0;

        if self.shadow_only {
            Rect::new(
                src.left + self.dx - blur_dx,
                src.top + self.dy - blur_dy,
                src.right + self.dx + blur_dx,
                src.bottom + self.dy + blur_dy,
            )
        } else {
            Rect::new(
                src.left.min(src.left + self.dx - blur_dx),
                src.top.min(src.top + self.dy - blur_dy),
                src.right.max(src.right + self.dx + blur_dx),
                src.bottom.max(src.bottom + self.dy + blur_dy),
            )
        }
    }

    fn serialize(&self) -> Option<Vec<u8>> {
        let mut buf = vec![IMAGE_FILTER_KIND_DROP_SHADOW];
        buf.extend_from_slice(&self.dx.to_le_bytes());
        buf.extend_from_slice(&self.dy.to_le_bytes());
        buf.extend_from_slice(&self.sigma_x.to_le_bytes());
        buf.extend_from_slice(&self.sigma_y.to_le_bytes());
        buf.extend_from_slice(&self.color.r.to_le_bytes());
        buf.extend_from_slice(&self.color.g.to_le_bytes());
        buf.extend_from_slice(&self.color.b.to_le_bytes());
        buf.extend_from_slice(&self.color.a.to_le_bytes());
        buf.push(u8::from(self.shadow_only));
        Some(buf)
    }

    fn apply(&self, pixels: &mut [u8], width: usize, height: usize) {
        let Some(pixels) = checked_buffer(pixels, width, height, 4) else {
            return;
        };
        // 1. Extract alpha channel into shadow buffer
        let mut shadow: Vec<u8> = pixels.as_chunks::<4>().0.iter().map(|px| px[3]).collect();
        // 2. Blur the shadow. The source is transparent outside its bounds,
        //    so the blur uses decal edges.
        let window_x = gaussian_box_window(self.sigma_x);
        let window_y = gaussian_box_window(self.sigma_y);
        gaussian_blur_axis(
            &mut shadow,
            width,
            height,
            1,
            true,
            window_x,
            TileMode::Decal,
        );
        gaussian_blur_axis(
            &mut shadow,
            width,
            height,
            1,
            false,
            window_y,
            TileMode::Decal,
        );
        // 3. Colorize and offset the shadow, then composite
        let dx = i64::from(saturate_to_i32(self.dx.round()));
        let dy = i64::from(saturate_to_i32(self.dy.round()));
        let sr = f32_to_u8_trunc(self.color.r * 255.0);
        let sg = f32_to_u8_trunc(self.color.g * 255.0);
        let sb = f32_to_u8_trunc(self.color.b * 255.0);
        let sa_mul = self.color.a.clamp(0.0, 1.0);
        let original = pixels.to_vec();
        for y in 0..height {
            for x in 0..width {
                // Read the shadow from the offset position; positions that
                // map outside the image carry no shadow.
                let coverage = shifted_index(x, dx, width)
                    .zip(shifted_index(y, dy, height))
                    .map_or(0, |(sx, sy)| shadow[sy * width + sx]);
                let shadow_alpha = (f32::from(coverage) / 255.0) * sa_mul;
                let shadow_rgba = [
                    f32_to_u8_trunc(f32::from(sr) * shadow_alpha),
                    f32_to_u8_trunc(f32::from(sg) * shadow_alpha),
                    f32_to_u8_trunc(f32::from(sb) * shadow_alpha),
                    f32_to_u8_trunc(shadow_alpha * 255.0),
                ];
                // Src-over: result = src + dst * (1 - src.a)
                let idx = (y * width + x) * 4;
                if self.shadow_only {
                    // Only shadow, no source
                    pixels[idx..idx + 4].copy_from_slice(&shadow_rgba);
                } else {
                    // Composite source over shadow
                    let src_a = f32::from(original[idx + 3]) / 255.0;
                    let inv_a = 1.0 - src_a;
                    for (c, &shadow_c) in shadow_rgba.iter().enumerate() {
                        pixels[idx + c] = f32_to_u8_trunc(
                            f32::from(shadow_c).mul_add(inv_a, f32::from(original[idx + c])),
                        );
                    }
                }
            }
        }
    }
}

// =============================================================================
// Additional Mask Filters
// =============================================================================

/// A shader-based mask filter.
///
/// Corresponds to Skia's `SkShaderMaskFilter`.
#[derive(Debug)]
pub struct ShaderMaskFilter {
    shader: crate::shader::ShaderRef,
}

impl ShaderMaskFilter {
    /// Create a new shader mask filter.
    pub fn new(shader: crate::shader::ShaderRef) -> Self {
        Self { shader }
    }

    /// Get the shader.
    #[must_use]
    pub fn shader(&self) -> &crate::shader::ShaderRef {
        &self.shader
    }
}

impl MaskFilter for ShaderMaskFilter {
    fn blur_radius(&self) -> Option<Scalar> {
        None
    }

    /// Modulate the mask by the shader's alpha, sampled at pixel centers
    /// (`SkShaderMaskFilter`).
    fn apply_mask(&self, mask: &mut [u8], width: usize, height: usize) {
        let Some(mask) = checked_buffer(mask, width, height, 1) else {
            return;
        };
        for (y, row) in mask.chunks_exact_mut(width).enumerate() {
            for (x, coverage) in row.iter_mut().enumerate() {
                let color = sample_with_local_matrix(
                    self.shader.as_ref(),
                    pixel_center(x),
                    pixel_center(y),
                );
                let alpha = f32_to_u8_sat(color.a.clamp(0.0, 1.0) * 255.0);
                *coverage = mul_div_255_round(u32::from(*coverage), u32::from(alpha));
            }
        }
    }

    fn serialize(&self) -> Option<Vec<u8>> {
        let mut buf = vec![MASK_FILTER_KIND_SHADER];
        let shader_data = self.shader.serialize()?;
        let len = u32::try_from(shader_data.len()).unwrap_or(u32::MAX);
        buf.extend_from_slice(&len.to_le_bytes());
        buf.extend_from_slice(&shader_data);
        Some(buf)
    }
}

/// A table-based mask filter using a lookup table.
///
/// Corresponds to Skia's `SkTableMaskFilter`.
#[derive(Debug, Clone)]
pub struct TableMaskFilter {
    table: [u8; 256],
}

impl TableMaskFilter {
    /// Create a new table mask filter.
    #[must_use]
    pub const fn new(table: [u8; 256]) -> Self {
        Self { table }
    }

    /// Create a gamma correction table.
    #[must_use]
    pub fn gamma(gamma: Scalar) -> Self {
        let mut table = [0u8; 256];
        for (i, v) in table.iter_mut().enumerate() {
            let normalized = scalar_from_i32(i32::try_from(i).unwrap_or(0)) / 255.0;
            *v = f32_to_u8_sat(normalized.powf(gamma) * 255.0);
        }
        Self { table }
    }

    /// Create a clipping table.
    #[must_use]
    pub fn clip(min: u8, max: u8) -> Self {
        // SkTableMaskFilter::MakeClipTable: keep the ramp non-degenerate.
        let max = max.max(1);
        let min = if min >= max { max - 1 } else { min };
        let mut table = [0u8; 256];
        for (i, v) in table.iter_mut().enumerate() {
            let i = u8::try_from(i).unwrap_or(u8::MAX);
            *v = if i < min {
                0
            } else if i > max {
                255
            } else {
                f32_to_u8_trunc(f32::from(i - min) / f32::from(max - min) * 255.0)
            };
        }
        Self { table }
    }

    /// Get the lookup table.
    #[must_use]
    pub const fn table(&self) -> &[u8; 256] {
        &self.table
    }
}

impl MaskFilter for TableMaskFilter {
    fn blur_radius(&self) -> Option<Scalar> {
        None
    }

    /// Map every coverage value through the lookup table.
    fn apply_mask(&self, mask: &mut [u8], width: usize, height: usize) {
        let Some(mask) = checked_buffer(mask, width, height, 1) else {
            return;
        };
        for coverage in mask {
            *coverage = self.table[usize::from(*coverage)];
        }
    }

    fn serialize(&self) -> Option<Vec<u8>> {
        let mut buf = vec![MASK_FILTER_KIND_TABLE];
        buf.extend_from_slice(&self.table);
        Some(buf)
    }
}

// =============================================================================
// Additional Image Filters
// =============================================================================

/// Morphology filter type.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum MorphologyType {
    /// Dilate (expand bright regions).
    Dilate,
    /// Erode (shrink bright regions).
    Erode,
}

/// A morphology image filter (dilate or erode).
///
/// Corresponds to Skia's `SkMorphologyImageFilter`.
#[derive(Debug, Clone)]
pub struct MorphologyImageFilter {
    morph_type: MorphologyType,
    radius_x: Scalar,
    radius_y: Scalar,
    input: Option<ImageFilterRef>,
}

impl MorphologyImageFilter {
    /// Create a dilate filter.
    #[must_use]
    pub fn dilate(radius_x: Scalar, radius_y: Scalar, input: Option<ImageFilterRef>) -> Self {
        Self {
            morph_type: MorphologyType::Dilate,
            radius_x,
            radius_y,
            input,
        }
    }

    /// Create an erode filter.
    #[must_use]
    pub fn erode(radius_x: Scalar, radius_y: Scalar, input: Option<ImageFilterRef>) -> Self {
        Self {
            morph_type: MorphologyType::Erode,
            radius_x,
            radius_y,
            input,
        }
    }

    /// Get the morphology type.
    #[must_use]
    pub const fn morph_type(&self) -> MorphologyType {
        self.morph_type
    }

    /// Get the X radius.
    #[must_use]
    pub const fn radius_x(&self) -> Scalar {
        self.radius_x
    }

    /// Get the Y radius.
    #[must_use]
    pub const fn radius_y(&self) -> Scalar {
        self.radius_y
    }
}

impl ImageFilter for MorphologyImageFilter {
    fn filter_bounds(&self, src: &Rect) -> Rect {
        Rect::new(
            src.left - self.radius_x,
            src.top - self.radius_y,
            src.right + self.radius_x,
            src.bottom + self.radius_y,
        )
    }

    fn serialize(&self) -> Option<Vec<u8>> {
        let mut buf = vec![IMAGE_FILTER_KIND_MORPHOLOGY];
        buf.push(match self.morph_type {
            MorphologyType::Dilate => 0,
            MorphologyType::Erode => 1,
        });
        buf.extend_from_slice(&self.radius_x.to_le_bytes());
        buf.extend_from_slice(&self.radius_y.to_le_bytes());
        // Serialize input filter if present
        match &self.input {
            Some(input) => {
                let input_data = serialize_nested_filter(input)?;
                buf.push(1);
                let len = u32::try_from(input_data.len()).unwrap_or(u32::MAX);
                buf.extend_from_slice(&len.to_le_bytes());
                buf.extend_from_slice(&input_data);
            }
            None => buf.push(0),
        }
        Some(buf)
    }

    fn apply(&self, pixels: &mut [u8], width: usize, height: usize) {
        let Some(pixels) = checked_buffer(pixels, width, height, 4) else {
            return;
        };
        // Apply input filter first if present
        if let Some(ref input) = self.input {
            input.apply(pixels, width, height);
        }
        // A radius beyond the image covers the whole line, so clamp it.
        let rx = usize::try_from(round_to_i32(self.radius_x.max(0.0)))
            .unwrap_or(0)
            .min(width);
        let ry = usize::try_from(round_to_i32(self.radius_y.max(0.0)))
            .unwrap_or(0)
            .min(height);
        let is_dilate = matches!(self.morph_type, MorphologyType::Dilate);
        // Min/max over a rectangle is separable: rows first, then columns.
        if rx > 0 {
            morphology_axis(pixels, width, height, true, rx, is_dilate);
        }
        if ry > 0 {
            morphology_axis(pixels, width, height, false, ry, is_dilate);
        }
    }
}

/// A color filter wrapped as an image filter.
///
/// Corresponds to Skia's `SkColorFilterImageFilter`.
#[derive(Debug)]
pub struct ColorFilterImageFilter {
    color_filter: ColorFilterRef,
    input: Option<ImageFilterRef>,
}

impl ColorFilterImageFilter {
    /// Create a new color filter image filter.
    pub fn new(color_filter: ColorFilterRef, input: Option<ImageFilterRef>) -> Self {
        Self {
            color_filter,
            input,
        }
    }

    /// Get the color filter.
    #[must_use]
    pub fn color_filter(&self) -> &ColorFilterRef {
        &self.color_filter
    }
}

impl ImageFilter for ColorFilterImageFilter {
    fn filter_bounds(&self, src: &Rect) -> Rect {
        // Color filters don't change bounds
        *src
    }

    fn serialize(&self) -> Option<Vec<u8>> {
        let mut buf = vec![IMAGE_FILTER_KIND_COLOR_FILTER];
        // Serialize the wrapped color filter
        let color_filter_data = self.color_filter.serialize()?;
        let len = u32::try_from(color_filter_data.len()).unwrap_or(u32::MAX);
        buf.extend_from_slice(&len.to_le_bytes());
        buf.extend_from_slice(&color_filter_data);
        // Serialize input filter if present
        match &self.input {
            Some(input) => {
                let input_data = serialize_nested_filter(input)?;
                buf.push(1);
                let len = u32::try_from(input_data.len()).unwrap_or(u32::MAX);
                buf.extend_from_slice(&len.to_le_bytes());
                buf.extend_from_slice(&input_data);
            }
            None => buf.push(0),
        }
        Some(buf)
    }

    fn apply(&self, pixels: &mut [u8], width: usize, height: usize) {
        let Some(pixels) = checked_buffer(pixels, width, height, 4) else {
            return;
        };
        // Apply inner filter first if present
        if let Some(ref input) = self.input {
            input.apply(pixels, width, height);
        }
        // Apply the color filter per pixel. The buffer holds premultiplied
        // RGBA8; SkColorFilters::Matrix runs in unpremul space by default
        // (unpremul -> matrix -> clamp -> premul).
        for px in pixels.as_chunks_mut::<4>().0 {
            let a = f32::from(px[3]) / 255.0;
            let unpremul = if a > 0.0 {
                Color4f {
                    r: (f32::from(px[0]) / 255.0) / a,
                    g: (f32::from(px[1]) / 255.0) / a,
                    b: (f32::from(px[2]) / 255.0) / a,
                    a,
                }
            } else {
                Color4f::new(0.0, 0.0, 0.0, 0.0)
            };
            let filtered = self.color_filter.filter_color(unpremul);
            // Clamp in unpremul space, then re-premultiply.
            let fa = filtered.a.clamp(0.0, 1.0);
            let fr = filtered.r.clamp(0.0, 1.0) * fa;
            let fg = filtered.g.clamp(0.0, 1.0) * fa;
            let fb = filtered.b.clamp(0.0, 1.0) * fa;
            px[0] = f32_to_u8_sat(fr * 255.0);
            px[1] = f32_to_u8_sat(fg * 255.0);
            px[2] = f32_to_u8_sat(fb * 255.0);
            px[3] = f32_to_u8_sat(fa * 255.0);
        }
    }
}

/// A displacement map image filter.
///
/// Corresponds to Skia's `SkDisplacementMapEffect`.
#[derive(Debug)]
pub struct DisplacementMapImageFilter {
    x_channel: ColorChannel,
    y_channel: ColorChannel,
    scale: Scalar,
    displacement: ImageFilterRef,
    color: Option<ImageFilterRef>,
}

/// Color channel selector for displacement map.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ColorChannel {
    /// Red channel.
    R,
    /// Green channel.
    G,
    /// Blue channel.
    B,
    /// Alpha channel.
    A,
}

impl DisplacementMapImageFilter {
    /// Create a new displacement map filter.
    pub fn new(
        x_channel: ColorChannel,
        y_channel: ColorChannel,
        scale: Scalar,
        displacement: ImageFilterRef,
        color: Option<ImageFilterRef>,
    ) -> Self {
        Self {
            x_channel,
            y_channel,
            scale,
            displacement,
            color,
        }
    }
}

impl ImageFilter for DisplacementMapImageFilter {
    fn filter_bounds(&self, src: &Rect) -> Rect {
        // Displacement can move pixels by up to scale/2 in each direction
        let offset = self.scale / 2.0;
        Rect::new(
            src.left - offset,
            src.top - offset,
            src.right + offset,
            src.bottom + offset,
        )
    }

    fn serialize(&self) -> Option<Vec<u8>> {
        let mut buf = vec![IMAGE_FILTER_KIND_DISPLACEMENT_MAP];
        buf.push(match self.x_channel {
            ColorChannel::R => 0,
            ColorChannel::G => 1,
            ColorChannel::B => 2,
            ColorChannel::A => 3,
        });
        buf.push(match self.y_channel {
            ColorChannel::R => 0,
            ColorChannel::G => 1,
            ColorChannel::B => 2,
            ColorChannel::A => 3,
        });
        buf.extend_from_slice(&self.scale.to_le_bytes());
        // Serialize displacement filter
        let displacement_data = serialize_nested_filter(&self.displacement)?;
        let len = u32::try_from(displacement_data.len()).unwrap_or(u32::MAX);
        buf.extend_from_slice(&len.to_le_bytes());
        buf.extend_from_slice(&displacement_data);
        // Serialize color filter if present
        match &self.color {
            Some(color) => {
                let color_data = serialize_nested_filter(color)?;
                buf.push(1);
                let len = u32::try_from(color_data.len()).unwrap_or(u32::MAX);
                buf.extend_from_slice(&len.to_le_bytes());
                buf.extend_from_slice(&color_data);
            }
            None => buf.push(0),
        }
        Some(buf)
    }

    fn apply(&self, pixels: &mut [u8], width: usize, height: usize) {
        let Some(pixels) = checked_buffer(pixels, width, height, 4) else {
            return;
        };
        // The displacement map is the source run through the displacement
        // input; the displaced colors are the source run through the optional
        // color input.
        let mut map = pixels.to_vec();
        self.displacement.apply(&mut map, width, height);
        if let Some(ref color) = self.color {
            color.apply(pixels, width, height);
        }
        let scale = self.scale;
        let src = pixels.to_vec();
        let x_channel_idx = match self.x_channel {
            ColorChannel::R => 0,
            ColorChannel::G => 1,
            ColorChannel::B => 2,
            ColorChannel::A => 3,
        };
        let y_channel_idx = match self.y_channel {
            ColorChannel::R => 0,
            ColorChannel::G => 1,
            ColorChannel::B => 2,
            ColorChannel::A => 3,
        };
        let width_i32 = i32::try_from(width).unwrap_or(i32::MAX);
        let height_i32 = i32::try_from(height).unwrap_or(i32::MAX);
        for y in 0..height {
            for x in 0..width {
                let idx = (y * width + x) * 4;
                // SkDisplacementMapEffect: offset = scale * (channel - 0.5),
                // i.e. at most scale / 2 in either direction.
                let disp_x = (f32::from(map[idx + x_channel_idx]) / 255.0 - 0.5) * scale;
                let disp_y = (f32::from(map[idx + y_channel_idx]) / 255.0 - 0.5) * scale;
                let x_i32 = i32::try_from(x).unwrap_or(i32::MAX);
                let y_i32 = i32::try_from(y).unwrap_or(i32::MAX);
                let sample_x = saturate_to_i32(scalar_from_i32(x_i32) + disp_x);
                let sample_y = saturate_to_i32(scalar_from_i32(y_i32) + disp_y);
                let sx = usize::try_from(sample_x.clamp(0, width_i32 - 1)).unwrap_or(0);
                let sy = usize::try_from(sample_y.clamp(0, height_i32 - 1)).unwrap_or(0);
                let src_idx = (sy * width + sx) * 4;
                pixels[idx..idx + 4].copy_from_slice(&src[src_idx..src_idx + 4]);
            }
        }
    }
}

/// Light type for lighting filters.
#[derive(Debug, Clone)]
pub enum LightType {
    /// Distant light (parallel rays).
    Distant {
        /// Direction vector (towards light source).
        direction: (Scalar, Scalar, Scalar),
    },
    /// Point light (emanates from a single point).
    Point {
        /// Light position.
        location: (Scalar, Scalar, Scalar),
    },
    /// Spot light (cone of light from a point).
    Spot {
        /// Light position.
        location: (Scalar, Scalar, Scalar),
        /// Target point.
        target: (Scalar, Scalar, Scalar),
        /// Specular exponent.
        specular_exponent: Scalar,
        /// Cutoff angle.
        cutoff_angle: Scalar,
    },
}

/// A lighting image filter.
///
/// Corresponds to Skia's lighting image filters.
#[derive(Debug)]
pub struct LightingImageFilter {
    light: LightType,
    surface_scale: Scalar,
    diffuse_constant: Option<Scalar>,
    specular_constant: Option<Scalar>,
    specular_exponent: Option<Scalar>,
    light_color: Color4f,
    input: Option<ImageFilterRef>,
}

impl LightingImageFilter {
    /// Create a diffuse lighting filter.
    #[must_use]
    pub fn diffuse(
        light: LightType,
        surface_scale: Scalar,
        kd: Scalar,
        light_color: Color4f,
        input: Option<ImageFilterRef>,
    ) -> Self {
        Self {
            light,
            surface_scale,
            diffuse_constant: Some(kd),
            specular_constant: None,
            specular_exponent: None,
            light_color,
            input,
        }
    }

    /// Create a specular lighting filter.
    #[must_use]
    pub fn specular(
        light: LightType,
        surface_scale: Scalar,
        ks: Scalar,
        shininess: Scalar,
        light_color: Color4f,
        input: Option<ImageFilterRef>,
    ) -> Self {
        Self {
            light,
            surface_scale,
            diffuse_constant: None,
            specular_constant: Some(ks),
            specular_exponent: Some(shininess),
            light_color,
            input,
        }
    }
}

impl ImageFilter for LightingImageFilter {
    fn filter_bounds(&self, src: &Rect) -> Rect {
        // Lighting doesn't change bounds
        *src
    }

    fn serialize(&self) -> Option<Vec<u8>> {
        let mut buf = vec![IMAGE_FILTER_KIND_LIGHTING];
        // Serialize light type
        match &self.light {
            LightType::Distant { direction } => {
                buf.push(0);
                buf.extend_from_slice(&direction.0.to_le_bytes());
                buf.extend_from_slice(&direction.1.to_le_bytes());
                buf.extend_from_slice(&direction.2.to_le_bytes());
            }
            LightType::Point { location } => {
                buf.push(1);
                buf.extend_from_slice(&location.0.to_le_bytes());
                buf.extend_from_slice(&location.1.to_le_bytes());
                buf.extend_from_slice(&location.2.to_le_bytes());
            }
            LightType::Spot {
                location,
                target,
                specular_exponent,
                cutoff_angle,
            } => {
                buf.push(2);
                buf.extend_from_slice(&location.0.to_le_bytes());
                buf.extend_from_slice(&location.1.to_le_bytes());
                buf.extend_from_slice(&location.2.to_le_bytes());
                buf.extend_from_slice(&target.0.to_le_bytes());
                buf.extend_from_slice(&target.1.to_le_bytes());
                buf.extend_from_slice(&target.2.to_le_bytes());
                buf.extend_from_slice(&specular_exponent.to_le_bytes());
                buf.extend_from_slice(&cutoff_angle.to_le_bytes());
            }
        }
        buf.extend_from_slice(&self.surface_scale.to_le_bytes());
        // Serialize optional diffuse/specular constants
        buf.push(u8::from(self.diffuse_constant.is_some()));
        if let Some(kd) = self.diffuse_constant {
            buf.extend_from_slice(&kd.to_le_bytes());
        }
        buf.push(u8::from(self.specular_constant.is_some()));
        if let Some(ks) = self.specular_constant {
            buf.extend_from_slice(&ks.to_le_bytes());
        }
        buf.push(u8::from(self.specular_exponent.is_some()));
        if let Some(exp) = self.specular_exponent {
            buf.extend_from_slice(&exp.to_le_bytes());
        }
        buf.extend_from_slice(&self.light_color.r.to_le_bytes());
        buf.extend_from_slice(&self.light_color.g.to_le_bytes());
        buf.extend_from_slice(&self.light_color.b.to_le_bytes());
        buf.extend_from_slice(&self.light_color.a.to_le_bytes());
        // Serialize input filter if present
        match &self.input {
            Some(input) => {
                let input_data = serialize_nested_filter(input)?;
                buf.push(1);
                let len = u32::try_from(input_data.len()).unwrap_or(u32::MAX);
                buf.extend_from_slice(&len.to_le_bytes());
                buf.extend_from_slice(&input_data);
            }
            None => buf.push(0),
        }
        Some(buf)
    }

    fn apply(&self, pixels: &mut [u8], width: usize, height: usize) {
        let Some(pixels) = checked_buffer(pixels, width, height, 4) else {
            return;
        };
        // Apply input filter first if present
        if let Some(ref input) = self.input {
            input.apply(pixels, width, height);
        }
        // Baseline lighting: modulate intensity by surface_scale factor.
        // A full implementation would compute per-pixel normals from the alpha
        // channel (height field) and evaluate the lighting model (Phong, diffuse).
        // This simplified version applies uniform lighting based on surface_scale.
        let scale = self.surface_scale.clamp(0.0, 10.0);
        let factor = scale.mul_add(0.1, 1.0).min(2.0);
        let lr = (self.light_color.r * 255.0).clamp(0.0, 255.0);
        let lg = (self.light_color.g * 255.0).clamp(0.0, 255.0);
        let lb = (self.light_color.b * 255.0).clamp(0.0, 255.0);
        for px in pixels.as_chunks_mut::<4>().0 {
            px[0] = f32_to_u8_trunc(f32::from(px[0]) * factor * lr / 255.0);
            px[1] = f32_to_u8_trunc(f32::from(px[1]) * factor * lg / 255.0);
            px[2] = f32_to_u8_trunc(f32::from(px[2]) * factor * lb / 255.0);
        }
    }
}

/// A compose image filter that chains two filters.
///
/// Corresponds to Skia's `SkComposeImageFilter`.
#[derive(Debug)]
pub struct ComposeImageFilter {
    outer: ImageFilterRef,
    inner: ImageFilterRef,
}

impl ComposeImageFilter {
    /// Create a compose filter (outer applied after inner).
    pub fn new(outer: ImageFilterRef, inner: ImageFilterRef) -> Self {
        Self { outer, inner }
    }
}

impl ImageFilter for ComposeImageFilter {
    fn filter_bounds(&self, src: &Rect) -> Rect {
        let inner_bounds = self.inner.filter_bounds(src);
        self.outer.filter_bounds(&inner_bounds)
    }

    fn serialize(&self) -> Option<Vec<u8>> {
        let mut buf = vec![IMAGE_FILTER_KIND_COMPOSE];
        let outer_data = serialize_nested_filter(&self.outer)?;
        let inner_data = serialize_nested_filter(&self.inner)?;
        let len = u32::try_from(outer_data.len()).unwrap_or(u32::MAX);
        buf.extend_from_slice(&len.to_le_bytes());
        buf.extend_from_slice(&outer_data);
        let len = u32::try_from(inner_data.len()).unwrap_or(u32::MAX);
        buf.extend_from_slice(&len.to_le_bytes());
        buf.extend_from_slice(&inner_data);
        Some(buf)
    }

    fn apply(&self, pixels: &mut [u8], width: usize, height: usize) {
        // Apply inner filter first, then outer
        self.inner.apply(pixels, width, height);
        self.outer.apply(pixels, width, height);
    }
}

/// A merge image filter that combines multiple inputs.
///
/// Corresponds to Skia's `SkMergeImageFilter`.
#[derive(Debug)]
pub struct MergeImageFilter {
    inputs: Vec<Option<ImageFilterRef>>,
}

impl MergeImageFilter {
    /// Create a merge filter with the given inputs.
    #[must_use]
    pub fn new(inputs: Vec<Option<ImageFilterRef>>) -> Self {
        Self { inputs }
    }
}

impl ImageFilter for MergeImageFilter {
    fn filter_bounds(&self, src: &Rect) -> Rect {
        let mut result = *src;
        for filter in self.inputs.iter().flatten() {
            let bounds = filter.filter_bounds(src);
            result = result.union(&bounds);
        }
        result
    }

    fn serialize(&self) -> Option<Vec<u8>> {
        let mut buf = vec![IMAGE_FILTER_KIND_MERGE];
        let len = u32::try_from(self.inputs.len()).unwrap_or(u32::MAX);
        buf.extend_from_slice(&len.to_le_bytes());
        for input in &self.inputs {
            match input {
                Some(filter) => {
                    let filter_data = serialize_nested_filter(filter)?;
                    buf.push(1);
                    let len = u32::try_from(filter_data.len()).unwrap_or(u32::MAX);
                    buf.extend_from_slice(&len.to_le_bytes());
                    buf.extend_from_slice(&filter_data);
                }
                None => buf.push(0),
            }
        }
        Some(buf)
    }

    /// Apply is a no-op for this filter in the single-buffer `apply()` API.
    ///
    /// `MergeImageFilter` requires multiple independent input pixel buffers,
    /// which the current single-buffer signature cannot provide. A future
    /// revision will introduce a multi-input apply variant.
    fn apply(&self, _pixels: &mut [u8], _width: usize, _height: usize) {
        // Documented limitation: multi-input filter requires extended API.
    }
}

/// An offset image filter.
///
/// Corresponds to Skia's `SkOffsetImageFilter`.
#[derive(Debug)]
pub struct OffsetImageFilter {
    dx: Scalar,
    dy: Scalar,
    input: Option<ImageFilterRef>,
}

impl OffsetImageFilter {
    /// Create an offset filter.
    #[must_use]
    pub fn new(dx: Scalar, dy: Scalar, input: Option<ImageFilterRef>) -> Self {
        Self { dx, dy, input }
    }
}

impl ImageFilter for OffsetImageFilter {
    fn filter_bounds(&self, src: &Rect) -> Rect {
        Rect::new(
            src.left + self.dx,
            src.top + self.dy,
            src.right + self.dx,
            src.bottom + self.dy,
        )
    }

    fn serialize(&self) -> Option<Vec<u8>> {
        let mut buf = vec![IMAGE_FILTER_KIND_OFFSET];
        buf.extend_from_slice(&self.dx.to_le_bytes());
        buf.extend_from_slice(&self.dy.to_le_bytes());
        match &self.input {
            Some(input) => {
                let input_data = serialize_nested_filter(input)?;
                buf.push(1);
                let len = u32::try_from(input_data.len()).unwrap_or(u32::MAX);
                buf.extend_from_slice(&len.to_le_bytes());
                buf.extend_from_slice(&input_data);
            }
            None => buf.push(0),
        }
        Some(buf)
    }

    fn apply(&self, pixels: &mut [u8], width: usize, height: usize) {
        let Some(pixels) = checked_buffer(pixels, width, height, 4) else {
            return;
        };
        // Apply input filter first if present
        if let Some(ref input) = self.input {
            input.apply(pixels, width, height);
        }
        let offset_x = i64::from(saturate_to_i32(self.dx.round()));
        let offset_y = i64::from(saturate_to_i32(self.dy.round()));
        if offset_x == 0 && offset_y == 0 {
            return;
        }

        // Shift the pixels; the vacated region becomes transparent
        // (SkOffsetImageFilter does not extend the edge pixels).
        let copy = pixels.to_vec();
        for y in 0..height {
            for x in 0..width {
                let dst_idx = (y * width + x) * 4;
                let src = shifted_index(x, offset_x, width).zip(shifted_index(y, offset_y, height));
                if let Some((src_x, src_y)) = src {
                    let src_idx = (src_y * width + src_x) * 4;
                    pixels[dst_idx..dst_idx + 4].copy_from_slice(&copy[src_idx..src_idx + 4]);
                } else {
                    pixels[dst_idx..dst_idx + 4].fill(0);
                }
            }
        }
    }
}

/// Largest kernel area (`width * height`) a
/// [`MatrixConvolutionImageFilter`] applies.
///
/// Every output pixel reads the whole kernel, so the kernel area multiplies
/// the cost of the filter. Skia caps it too (`kMaxKernelSize` in
/// `SkMatrixConvolutionImageFilter`), returning no filter for a larger
/// kernel.
pub const MAX_CONVOLUTION_KERNEL_AREA: usize = 256;

/// A matrix convolution image filter.
///
/// Corresponds to Skia's `SkMatrixConvolutionImageFilter`.
///
/// Like `SkImageFilters::MatrixConvolution`, which returns no filter for
/// them, a filter with invalid parameters does nothing: a kernel whose
/// length is not `width * height`, an empty kernel, a kernel offset outside
/// the kernel, or a kernel of more than [`MAX_CONVOLUTION_KERNEL_AREA`]
/// taps. Its input filter (if any) is still applied.
#[derive(Debug, Clone)]
pub struct MatrixConvolutionImageFilter {
    kernel_size: (i32, i32),
    kernel: Vec<Scalar>,
    gain: Scalar,
    bias: Scalar,
    kernel_offset: (i32, i32),
    tile_mode: crate::shader::TileMode,
    convolve_alpha: bool,
    input: Option<ImageFilterRef>,
}

impl MatrixConvolutionImageFilter {
    /// Create a matrix convolution filter.
    ///
    /// Invalid parameters — including a kernel larger than
    /// [`MAX_CONVOLUTION_KERNEL_AREA`] — are accepted here and make the
    /// filter a no-op (see the type's documentation).
    #[must_use]
    #[allow(
        clippy::too_many_arguments,
        reason = "mirrors upstream SkMatrixConvolutionImageFilter::Make's parameter list one-to-one"
    )]
    pub fn new(
        kernel_size: (i32, i32),
        kernel: Vec<Scalar>,
        gain: Scalar,
        bias: Scalar,
        kernel_offset: (i32, i32),
        tile_mode: crate::shader::TileMode,
        convolve_alpha: bool,
        input: Option<ImageFilterRef>,
    ) -> Self {
        Self {
            kernel_size,
            kernel,
            gain,
            bias,
            kernel_offset,
            tile_mode,
            convolve_alpha,
            input,
        }
    }
}

impl ImageFilter for MatrixConvolutionImageFilter {
    fn filter_bounds(&self, src: &Rect) -> Rect {
        let (kw, kh) = self.kernel_size;
        let (ox, oy) = self.kernel_offset;
        Rect::new(
            src.left - scalar_from_i32(kw.saturating_sub(ox).saturating_sub(1)),
            src.top - scalar_from_i32(kh.saturating_sub(oy).saturating_sub(1)),
            src.right + scalar_from_i32(ox),
            src.bottom + scalar_from_i32(oy),
        )
    }

    fn serialize(&self) -> Option<Vec<u8>> {
        let mut buf = vec![IMAGE_FILTER_KIND_MATRIX_CONVOLUTION];
        buf.extend_from_slice(&self.kernel_size.0.to_le_bytes());
        buf.extend_from_slice(&self.kernel_size.1.to_le_bytes());
        let len = u32::try_from(self.kernel.len()).unwrap_or(u32::MAX);
        buf.extend_from_slice(&len.to_le_bytes());
        for v in &self.kernel {
            buf.extend_from_slice(&v.to_le_bytes());
        }
        buf.extend_from_slice(&self.gain.to_le_bytes());
        buf.extend_from_slice(&self.bias.to_le_bytes());
        buf.extend_from_slice(&self.kernel_offset.0.to_le_bytes());
        buf.extend_from_slice(&self.kernel_offset.1.to_le_bytes());
        buf.push(self.tile_mode as u8);
        buf.push(u8::from(self.convolve_alpha));
        match &self.input {
            Some(input) => {
                let input_data = serialize_nested_filter(input)?;
                buf.push(1);
                let len = u32::try_from(input_data.len()).unwrap_or(u32::MAX);
                buf.extend_from_slice(&len.to_le_bytes());
                buf.extend_from_slice(&input_data);
            }
            None => buf.push(0),
        }
        Some(buf)
    }

    fn apply(&self, pixels: &mut [u8], width: usize, height: usize) {
        let Some(pixels) = checked_buffer(pixels, width, height, 4) else {
            return;
        };
        // Apply input filter first if present
        if let Some(ref input) = self.input {
            input.apply(pixels, width, height);
        }
        let (kw, kh) = self.kernel_size;
        let (ox, oy) = self.kernel_offset;
        // SkImageFilters::MatrixConvolution rejects (returns no filter for) a
        // kernel whose size does not match its dimensions, whose offset
        // lies outside it or which is larger than the cap; such a filter
        // leaves the image untouched.
        let kernel_len = usize::try_from(kw)
            .ok()
            .zip(usize::try_from(kh).ok())
            .and_then(|(w, h)| w.checked_mul(h));
        if kernel_len.is_none_or(|len| {
            len == 0 || len != self.kernel.len() || len > MAX_CONVOLUTION_KERNEL_AREA
        }) || !(0..kw).contains(&ox)
            || !(0..kh).contains(&oy)
        {
            return;
        }
        let src = pixels.to_vec();
        let gain = self.gain;
        // Bias is specified in normalized [0, 1] units; the accumulators
        // below are in byte units.
        let bias = self.bias * 255.0;

        // Map a source coordinate through the tile mode. Returns None for
        // out-of-bounds Decal taps (which contribute transparent black).
        let tile = |v: i32, size: i32| -> Option<i32> {
            if (0..size).contains(&v) {
                return Some(v);
            }
            match self.tile_mode {
                crate::shader::TileMode::Clamp => Some(v.clamp(0, size - 1)),
                crate::shader::TileMode::Repeat => Some(v.rem_euclid(size)),
                crate::shader::TileMode::Mirror => {
                    let period = size.saturating_mul(2);
                    let m = v.rem_euclid(period);
                    Some(if m < size { m } else { period - m - 1 })
                }
                crate::shader::TileMode::Decal => None,
            }
        };

        let width_i32 = i32::try_from(width).unwrap_or(i32::MAX);
        let height_i32 = i32::try_from(height).unwrap_or(i32::MAX);
        for y in 0..height {
            for x in 0..width {
                let x_i32 = i32::try_from(x).unwrap_or(i32::MAX);
                let y_i32 = i32::try_from(y).unwrap_or(i32::MAX);
                let mut acc = [0.0f32; 4];
                for ky in 0..kh {
                    for kx in 0..kw {
                        let sx = tile(x_i32.saturating_add(kx - ox), width_i32);
                        let sy = tile(y_i32.saturating_add(ky - oy), height_i32);
                        let (sx, sy) = match (sx, sy) {
                            (Some(sx), Some(sy)) => (
                                usize::try_from(sx).unwrap_or(0),
                                usize::try_from(sy).unwrap_or(0),
                            ),
                            _ => continue, // Decal: transparent contribution
                        };
                        let sidx = (sy * width + sx) * 4;
                        let kidx = usize::try_from(ky).unwrap_or(0)
                            * usize::try_from(kw).unwrap_or(0)
                            + usize::try_from(kx).unwrap_or(0);
                        let k = self.kernel.get(kidx).copied().unwrap_or(0.0);
                        if self.convolve_alpha {
                            // Convolve the premultiplied channels directly.
                            for c in 0..4 {
                                acc[c] = f32::from(src[sidx + c]).mul_add(k, acc[c]);
                            }
                        } else {
                            // Upstream (SkKnownRuntimeEffects convolution):
                            // convolve UNPREMULTIPLIED RGB, keep alpha.
                            let sa = f32::from(src[sidx + 3]) / 255.0;
                            if sa > 0.0 {
                                for c in 0..3 {
                                    acc[c] = (f32::from(src[sidx + c]) / sa).mul_add(k, acc[c]);
                                }
                            }
                        }
                    }
                }
                let idx = (y * width + x) * 4;
                if self.convolve_alpha {
                    // Keep the result a valid premultiplied color: alpha is
                    // pinned to [0, 255] and each channel to [0, alpha].
                    // A NaN alpha (NaN gain/bias/kernel) is treated as 0 so
                    // it can serve as a clamp bound.
                    let a = acc[3].mul_add(gain, bias).clamp(0.0, 255.0);
                    let a = if a.is_nan() { 0.0 } else { a };
                    for c in 0..3 {
                        let v = acc[c].mul_add(gain, bias).clamp(0.0, a);
                        pixels[idx + c] = f32_to_u8_sat(v);
                    }
                    pixels[idx + 3] = f32_to_u8_sat(a);
                } else {
                    // Re-premultiply the convolved RGB with the pixel's
                    // original (unchanged) alpha.
                    let a = f32::from(src[idx + 3]) / 255.0;
                    for c in 0..3 {
                        let v = acc[c].mul_add(gain, bias).clamp(0.0, 255.0) * a;
                        pixels[idx + c] = f32_to_u8_sat(v);
                    }
                    pixels[idx + 3] = src[idx + 3];
                }
            }
        }
    }
}

/// A tile image filter.
///
/// Corresponds to Skia's `SkTileImageFilter`.
#[derive(Debug)]
pub struct TileImageFilter {
    src_rect: Rect,
    dst_rect: Rect,
    input: Option<ImageFilterRef>,
}

impl TileImageFilter {
    /// Create a tile filter.
    #[must_use]
    pub fn new(src_rect: Rect, dst_rect: Rect, input: Option<ImageFilterRef>) -> Self {
        Self {
            src_rect,
            dst_rect,
            input,
        }
    }
}

impl ImageFilter for TileImageFilter {
    fn filter_bounds(&self, _src: &Rect) -> Rect {
        self.dst_rect
    }

    fn serialize(&self) -> Option<Vec<u8>> {
        let mut buf = vec![IMAGE_FILTER_KIND_TILE];
        buf.extend_from_slice(&self.src_rect.left.to_le_bytes());
        buf.extend_from_slice(&self.src_rect.top.to_le_bytes());
        buf.extend_from_slice(&self.src_rect.right.to_le_bytes());
        buf.extend_from_slice(&self.src_rect.bottom.to_le_bytes());
        buf.extend_from_slice(&self.dst_rect.left.to_le_bytes());
        buf.extend_from_slice(&self.dst_rect.top.to_le_bytes());
        buf.extend_from_slice(&self.dst_rect.right.to_le_bytes());
        buf.extend_from_slice(&self.dst_rect.bottom.to_le_bytes());
        match &self.input {
            Some(input) => {
                let input_data = serialize_nested_filter(input)?;
                buf.push(1);
                let len = u32::try_from(input_data.len()).unwrap_or(u32::MAX);
                buf.extend_from_slice(&len.to_le_bytes());
                buf.extend_from_slice(&input_data);
            }
            None => buf.push(0),
        }
        Some(buf)
    }

    fn apply(&self, pixels: &mut [u8], width: usize, height: usize) {
        let Some(pixels) = checked_buffer(pixels, width, height, 4) else {
            return;
        };
        // Apply input filter first if present
        if let Some(ref input) = self.input {
            input.apply(pixels, width, height);
        }
        // Tile the src_rect region across dst_rect only (SkTileImageFilter
        // fills its destination rect, not the whole buffer).
        let to_usize = |v: Scalar| usize::try_from(saturate_to_i32(v.max(0.0))).unwrap_or(0);
        let sx0 = to_usize(self.src_rect.left).min(width);
        let sy0 = to_usize(self.src_rect.top).min(height);
        let sx1 = to_usize(self.src_rect.right).min(width);
        let sy1 = to_usize(self.src_rect.bottom).min(height);
        if sx1 <= sx0 || sy1 <= sy0 {
            return;
        }
        let sw = sx1 - sx0;
        let sh = sy1 - sy0;

        let dx0 = to_usize(self.dst_rect.left).min(width);
        let dy0 = to_usize(self.dst_rect.top).min(height);
        let dx1 = to_usize(self.dst_rect.right).min(width);
        let dy1 = to_usize(self.dst_rect.bottom).min(height);
        if dx1 <= dx0 || dy1 <= dy0 {
            return;
        }

        let src = pixels.to_vec();
        for y in dy0..dy1 {
            for x in dx0..dx1 {
                // The pattern is anchored at the source rect's origin, so the
                // source tile itself stays in place.
                let tx = sx0 + tile_phase(x, sx0, sw);
                let ty = sy0 + tile_phase(y, sy0, sh);
                let src_idx = (ty * width + tx) * 4;
                let dst_idx = (y * width + x) * 4;
                pixels[dst_idx..dst_idx + 4].copy_from_slice(&src[src_idx..src_idx + 4]);
            }
        }
    }
}

/// A blend image filter.
///
/// Corresponds to Skia's `SkBlendImageFilter`.
#[derive(Debug)]
pub struct BlendImageFilter {
    mode: crate::BlendMode,
    background: Option<ImageFilterRef>,
    foreground: Option<ImageFilterRef>,
}

impl BlendImageFilter {
    /// Create a blend filter.
    #[must_use]
    pub fn new(
        mode: crate::BlendMode,
        background: Option<ImageFilterRef>,
        foreground: Option<ImageFilterRef>,
    ) -> Self {
        Self {
            mode,
            background,
            foreground,
        }
    }
}

impl ImageFilter for BlendImageFilter {
    fn filter_bounds(&self, src: &Rect) -> Rect {
        let bg = self
            .background
            .as_ref()
            .map_or(*src, |f| f.filter_bounds(src));
        let fg = self
            .foreground
            .as_ref()
            .map_or(*src, |f| f.filter_bounds(src));
        bg.union(&fg)
    }

    fn serialize(&self) -> Option<Vec<u8>> {
        let mut buf = vec![IMAGE_FILTER_KIND_BLEND];
        buf.push(self.mode as u8);
        match &self.background {
            Some(bg) => {
                let bg_data = serialize_nested_filter(bg)?;
                buf.push(1);
                let len = u32::try_from(bg_data.len()).unwrap_or(u32::MAX);
                buf.extend_from_slice(&len.to_le_bytes());
                buf.extend_from_slice(&bg_data);
            }
            None => buf.push(0),
        }
        match &self.foreground {
            Some(fg) => {
                let fg_data = serialize_nested_filter(fg)?;
                buf.push(1);
                let len = u32::try_from(fg_data.len()).unwrap_or(u32::MAX);
                buf.extend_from_slice(&len.to_le_bytes());
                buf.extend_from_slice(&fg_data);
            }
            None => buf.push(0),
        }
        Some(buf)
    }

    /// Apply is a no-op for this filter in the single-buffer `apply()` API.
    ///
    /// `BlendImageFilter` requires separate background and foreground pixel
    /// buffers, which the current single-buffer signature cannot provide.
    /// A future revision will introduce a multi-input apply variant.
    fn apply(&self, _pixels: &mut [u8], _width: usize, _height: usize) {
        // Documented limitation: multi-input filter requires extended API.
    }
}

/// An arithmetic blend image filter.
///
/// Result = k1 * src * dst + k2 * src + k3 * dst + k4
#[derive(Debug)]
pub struct ArithmeticImageFilter {
    k1: Scalar,
    k2: Scalar,
    k3: Scalar,
    k4: Scalar,
    enforce_pm_color: bool,
    background: Option<ImageFilterRef>,
    foreground: Option<ImageFilterRef>,
}

impl ArithmeticImageFilter {
    /// Create an arithmetic blend filter.
    #[must_use]
    pub fn new(
        k1: Scalar,
        k2: Scalar,
        k3: Scalar,
        k4: Scalar,
        enforce_pm_color: bool,
        background: Option<ImageFilterRef>,
        foreground: Option<ImageFilterRef>,
    ) -> Self {
        Self {
            k1,
            k2,
            k3,
            k4,
            enforce_pm_color,
            background,
            foreground,
        }
    }
}

impl ImageFilter for ArithmeticImageFilter {
    fn filter_bounds(&self, src: &Rect) -> Rect {
        let bg = self
            .background
            .as_ref()
            .map_or(*src, |f| f.filter_bounds(src));
        let fg = self
            .foreground
            .as_ref()
            .map_or(*src, |f| f.filter_bounds(src));
        bg.union(&fg)
    }

    fn serialize(&self) -> Option<Vec<u8>> {
        let mut buf = vec![IMAGE_FILTER_KIND_ARITHMETIC];
        buf.extend_from_slice(&self.k1.to_le_bytes());
        buf.extend_from_slice(&self.k2.to_le_bytes());
        buf.extend_from_slice(&self.k3.to_le_bytes());
        buf.extend_from_slice(&self.k4.to_le_bytes());
        buf.push(u8::from(self.enforce_pm_color));
        match &self.background {
            Some(bg) => {
                let bg_data = serialize_nested_filter(bg)?;
                buf.push(1);
                let len = u32::try_from(bg_data.len()).unwrap_or(u32::MAX);
                buf.extend_from_slice(&len.to_le_bytes());
                buf.extend_from_slice(&bg_data);
            }
            None => buf.push(0),
        }
        match &self.foreground {
            Some(fg) => {
                let fg_data = serialize_nested_filter(fg)?;
                buf.push(1);
                let len = u32::try_from(fg_data.len()).unwrap_or(u32::MAX);
                buf.extend_from_slice(&len.to_le_bytes());
                buf.extend_from_slice(&fg_data);
            }
            None => buf.push(0),
        }
        Some(buf)
    }

    /// Apply is a no-op for this filter in the single-buffer `apply()` API.
    ///
    /// `ArithmeticImageFilter` requires separate background and foreground pixel
    /// buffers, which the current single-buffer signature cannot provide.
    /// A future revision will introduce a multi-input apply variant.
    fn apply(&self, _pixels: &mut [u8], _width: usize, _height: usize) {
        // Documented limitation: multi-input filter requires extended API.
    }
}

// =============================================================================
// Boxed Filter Types
// =============================================================================

/// Boxed filter types.
pub type ColorFilterRef = Arc<dyn ColorFilter + Send + Sync>;
/// Boxed mask filter type.
pub type MaskFilterRef = Arc<dyn MaskFilter + Send + Sync>;
/// Boxed image filter type.
pub type ImageFilterRef = Arc<dyn ImageFilter + Send + Sync>;

// =============================================================================
// Box Blur Helpers
// =============================================================================

/// Width in pixels of the box filter whose three successive passes
/// approximate a Gaussian of standard deviation `sigma`.
///
/// This is the `feGaussianBlur` formula from the SVG specification, which is
/// also what Skia's box-blur plan uses (`SkMaskBlurFilter`):
/// `d = floor(sigma * 3 * sqrt(2 * pi) / 4 + 0.5)`, roughly `1.88 * sigma`.
/// Three boxes of width `d` have a combined variance of about `sigma^2`.
///
/// A result of 0 or 1 means "no blur". Non-positive and NaN sigmas give 0;
/// huge sigmas saturate (the passes run in time independent of the window).
fn gaussian_box_window(sigma: Scalar) -> usize {
    if sigma.is_nan() || sigma <= 0.0 {
        return 0;
    }
    let window = (sigma * 0.75).mul_add(std::f32::consts::TAU.sqrt(), 0.5);
    usize::try_from(floor_to_i32(window)).unwrap_or(0)
}

/// `(left, right)` tap extents of the three box passes for a window `window`
/// (at least 2).
///
/// An odd window uses three centered boxes. An even window uses two boxes of
/// that width, offset half a pixel to either side, and one centered box of
/// width `window + 1` — the SVG / Skia construction that keeps the result
/// centered.
const fn box_passes(window: usize) -> [(usize, usize); 3] {
    let half = window / 2;
    if window % 2 == 1 {
        [(half, half); 3]
    } else {
        [(half, half - 1), (half - 1, half), (half, half)]
    }
}

/// Lossless-in-practice `usize` -> `u64` widening for the blur sums.
#[inline]
fn widen(value: usize) -> u64 {
    u64::try_from(value).unwrap_or(u64::MAX)
}

/// Scratch buffers reused across the lines of one blur pass.
#[derive(Default)]
struct BlurScratch {
    line: Vec<u8>,
    out: Vec<u8>,
    prefix: Vec<u64>,
}

/// Box-blur `scratch.line` into `scratch.out`: output `i` is the rounded mean
/// of taps `i - left ..= i + right`, with out-of-range taps resolved by
/// `tile`.
///
/// Runs in `O(line length)` regardless of the tap extents (prefix sums), with
/// 64-bit sums, so arbitrarily large radii neither loop nor overflow.
fn box_blur_line(scratch: &mut BlurScratch, left: usize, right: usize, tile: TileMode) {
    let BlurScratch { line, out, prefix } = scratch;
    let n = line.len();
    out.clear();
    if n == 0 {
        return;
    }
    let window = widen(left) + widen(right) + 1;
    let rounded_mean = |sum: u64| u8::try_from((sum + window / 2) / window).unwrap_or(u8::MAX);

    prefix.clear();
    prefix.push(0);
    match tile {
        TileMode::Clamp | TileMode::Decal => {
            let mut acc = 0u64;
            for &v in line.iter() {
                acc += u64::from(v);
                prefix.push(acc);
            }
            let (first, last) = (u64::from(line[0]), u64::from(line[n - 1]));
            for i in 0..n {
                let lo = i.saturating_sub(left);
                let hi = i.saturating_add(right);
                let mut sum = prefix[hi.min(n - 1) + 1] - prefix[lo];
                if tile == TileMode::Clamp {
                    // Taps beyond either end repeat the edge sample.
                    sum += widen(left.saturating_sub(i)) * first;
                    sum += widen(hi.saturating_sub(n - 1)) * last;
                }
                out.push(rounded_mean(sum));
            }
        }
        TileMode::Repeat | TileMode::Mirror => {
            // One period of the infinitely tiled line: the line itself, or
            // the line followed by its reflection.
            let mut acc = 0u64;
            for &v in line.iter() {
                acc += u64::from(v);
                prefix.push(acc);
            }
            if tile == TileMode::Mirror {
                for &v in line.iter().rev() {
                    acc += u64::from(v);
                    prefix.push(acc);
                }
            }
            let period = widen(prefix.len() - 1);
            let total = acc;
            // Sum of the first `count` samples of the tiled line.
            let head_sum = |count: u64| {
                let partial = usize::try_from(count % period).unwrap_or(0);
                (count / period) * total + prefix[partial]
            };
            // Shift by whole periods so the first tap index is non-negative.
            let shift = widen(left).div_ceil(period) * period;
            for i in 0..n {
                let start = widen(i) + shift - widen(left);
                let end = widen(i) + shift + widen(right) + 1;
                out.push(rounded_mean(head_sum(end) - head_sum(start)));
            }
        }
    }
}

/// Box-blur every row (`horizontal`) or column of an interleaved
/// `channels`-per-pixel buffer in place.
#[allow(
    clippy::too_many_arguments,
    reason = "plain buffer geometry plus the pass parameters; a struct would only be built to be destructured here"
)]
fn box_blur_axis(
    buf: &mut [u8],
    width: usize,
    height: usize,
    channels: usize,
    horizontal: bool,
    left: usize,
    right: usize,
    tile: TileMode,
) {
    let (lines, len) = if horizontal {
        (height, width)
    } else {
        (width, height)
    };
    let index = |line: usize, k: usize| {
        if horizontal {
            line * width + k
        } else {
            k * width + line
        }
    };
    let mut scratch = BlurScratch::default();
    for line in 0..lines {
        for c in 0..channels {
            scratch.line.clear();
            scratch
                .line
                .extend((0..len).map(|k| buf[index(line, k) * channels + c]));
            box_blur_line(&mut scratch, left, right, tile);
            for (k, &v) in scratch.out.iter().enumerate() {
                buf[index(line, k) * channels + c] = v;
            }
        }
    }
}

/// Three-pass box approximation of a 1D Gaussian along one axis.
///
/// `window` comes from [`gaussian_box_window`]; windows of 0 or 1 are a no-op.
fn gaussian_blur_axis(
    buf: &mut [u8],
    width: usize,
    height: usize,
    channels: usize,
    horizontal: bool,
    window: usize,
    tile: TileMode,
) {
    if window <= 1 {
        return;
    }
    for (left, right) in box_passes(window) {
        box_blur_axis(buf, width, height, channels, horizontal, left, right, tile);
    }
}

// =============================================================================
// Morphology / Tile Helpers
// =============================================================================

/// Sliding-window maximum (`dilate`) or minimum of `line` into `out`, over
/// the window `i - radius ..= i + radius` clipped to the line.
///
/// Uses a monotonic deque, so the cost is `O(line length)` for any radius.
/// `radius` must not exceed `line.len()`.
fn sliding_extreme(
    line: &[u8],
    out: &mut [u8],
    radius: usize,
    dilate: bool,
    deque: &mut VecDeque<usize>,
) {
    let n = line.len();
    deque.clear();
    let dominates = |a: u8, b: u8| if dilate { a >= b } else { a <= b };
    for j in 0..n + radius {
        if j < n {
            while deque.back().is_some_and(|&k| dominates(line[j], line[k])) {
                deque.pop_back();
            }
            deque.push_back(j);
        }
        if j >= radius {
            let i = j - radius;
            while deque.front().is_some_and(|&k| k + radius < i) {
                deque.pop_front();
            }
            if let Some(&k) = deque.front() {
                out[i] = line[k];
            }
        }
    }
}

/// Dilate or erode every row (`horizontal`) or column of an RGBA8 buffer in
/// place with a window of `radius` pixels to either side.
fn morphology_axis(
    pixels: &mut [u8],
    width: usize,
    height: usize,
    horizontal: bool,
    radius: usize,
    dilate: bool,
) {
    let (lines, len) = if horizontal {
        (height, width)
    } else {
        (width, height)
    };
    let index = |line: usize, k: usize| {
        if horizontal {
            line * width + k
        } else {
            k * width + line
        }
    };
    let mut line_buf = vec![0u8; len];
    let mut out = vec![0u8; len];
    let mut deque = VecDeque::new();
    for line in 0..lines {
        for c in 0..4 {
            for (k, v) in line_buf.iter_mut().enumerate() {
                *v = pixels[index(line, k) * 4 + c];
            }
            sliding_extreme(&line_buf, &mut out, radius.min(len), dilate, &mut deque);
            for (k, &v) in out.iter().enumerate() {
                pixels[index(line, k) * 4 + c] = v;
            }
        }
    }
}

/// Offset into a tile of `period` pixels anchored at `origin` for coordinate
/// `pos` (a Euclidean remainder that also works left of / above the origin).
#[inline]
const fn tile_phase(pos: usize, origin: usize, period: usize) -> usize {
    if pos >= origin {
        (pos - origin) % period
    } else {
        let back = (origin - pos) % period;
        if back == 0 { 0 } else { period - back }
    }
}

// =============================================================================
// Deserialization Functions
// =============================================================================

/// Marker error for malformed serialized filter data.
struct Malformed;

/// Bounds-checked cursor over serialized filter bytes.
///
/// Every read returns `None` instead of indexing past the end, and length
/// arithmetic cannot overflow.
struct Reader<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    const fn new(bytes: &'a [u8], pos: usize) -> Self {
        Self { bytes, pos }
    }

    const fn remaining(&self) -> usize {
        self.bytes.len().saturating_sub(self.pos)
    }

    fn take(&mut self, len: usize) -> Option<&'a [u8]> {
        if !has_bytes(self.bytes, self.pos, len) {
            return None;
        }
        let out = &self.bytes[self.pos..self.pos + len];
        self.pos += len;
        Some(out)
    }

    fn u8(&mut self) -> Option<u8> {
        self.take(1).map(|b| b[0])
    }

    fn u32(&mut self) -> Option<u32> {
        Some(u32::from_le_bytes(self.take(4)?.try_into().ok()?))
    }

    fn i32(&mut self) -> Option<i32> {
        Some(i32::from_le_bytes(self.take(4)?.try_into().ok()?))
    }

    fn f32(&mut self) -> Option<f32> {
        Some(f32::from_le_bytes(self.take(4)?.try_into().ok()?))
    }

    fn triple(&mut self) -> Option<(Scalar, Scalar, Scalar)> {
        Some((self.f32()?, self.f32()?, self.f32()?))
    }

    fn color(&mut self) -> Option<Color4f> {
        Some(Color4f::new(
            self.f32()?,
            self.f32()?,
            self.f32()?,
            self.f32()?,
        ))
    }

    fn rect(&mut self) -> Option<Rect> {
        Some(Rect::new(
            self.f32()?,
            self.f32()?,
            self.f32()?,
            self.f32()?,
        ))
    }

    /// A flag byte followed by an `f32` when the flag is non-zero.
    fn optional_f32(&mut self) -> Result<Option<f32>, Malformed> {
        if self.u8().ok_or(Malformed)? == 0 {
            Ok(None)
        } else {
            self.f32().map(Some).ok_or(Malformed)
        }
    }

    fn tile_mode(&mut self) -> Option<TileMode> {
        match self.u8()? {
            0 => Some(TileMode::Clamp),
            1 => Some(TileMode::Repeat),
            2 => Some(TileMode::Mirror),
            3 => Some(TileMode::Decal),
            _ => None,
        }
    }

    fn color_channel(&mut self) -> Option<ColorChannel> {
        match self.u8()? {
            0 => Some(ColorChannel::R),
            1 => Some(ColorChannel::G),
            2 => Some(ColorChannel::B),
            3 => Some(ColorChannel::A),
            _ => None,
        }
    }

    /// A `u32` length prefix followed by that many bytes.
    fn block(&mut self) -> Option<&'a [u8]> {
        let len = usize::try_from(self.u32()?).ok()?;
        self.take(len)
    }

    /// A length-prefixed nested image filter.
    fn image_filter(&mut self, depth: usize) -> Option<ImageFilterRef> {
        let block = self.block()?;
        decode_image_filter(&mut Reader::new(block, 0), depth + 1)
    }

    /// A presence flag (1 = present) followed by a nested image filter.
    ///
    /// `Ok(None)` is an empty slot; `Err` is malformed data.
    fn image_filter_slot(&mut self, depth: usize) -> Result<Option<ImageFilterRef>, Malformed> {
        if self.u8().ok_or(Malformed)? == 1 {
            self.image_filter(depth).map(Some).ok_or(Malformed)
        } else {
            Ok(None)
        }
    }

    /// Like [`Self::image_filter_slot`], but a slot missing entirely at the
    /// end of the data reads as absent (accepted by earlier readers).
    fn trailing_image_filter_slot(
        &mut self,
        depth: usize,
    ) -> Result<Option<ImageFilterRef>, Malformed> {
        if self.remaining() == 0 {
            Ok(None)
        } else {
            self.image_filter_slot(depth)
        }
    }
}

/// Deserialize a `MaskFilter` from bytes.
pub(crate) fn deserialize_mask_filter(bytes: &[u8], offset: &mut usize) -> Option<MaskFilterRef> {
    let mut r = Reader::new(bytes, *offset);
    let filter = decode_mask_filter(&mut r);
    *offset = r.pos;
    filter
}

fn decode_mask_filter(r: &mut Reader<'_>) -> Option<MaskFilterRef> {
    match r.u8()? {
        MASK_FILTER_KIND_BLUR => {
            let style = match r.u8()? {
                0 => BlurStyle::Normal,
                1 => BlurStyle::Solid,
                2 => BlurStyle::Outer,
                3 => BlurStyle::Inner,
                _ => return None,
            };
            let sigma = r.f32()?;
            Some(Arc::new(BlurMaskFilter::new(style, sigma)))
        }
        MASK_FILTER_KIND_SHADER => {
            let shader_bytes = r.block()?;
            let mut shader_offset = 0;
            let shader = crate::shader::deserialize_shader(shader_bytes, &mut shader_offset)?;
            Some(Arc::new(ShaderMaskFilter::new(shader)))
        }
        MASK_FILTER_KIND_TABLE => {
            let mut table = [0u8; 256];
            table.copy_from_slice(r.take(256)?);
            Some(Arc::new(TableMaskFilter::new(table)))
        }
        _ => None,
    }
}

/// Deserialize a `ColorFilter` from bytes.
pub(crate) fn deserialize_color_filter(bytes: &[u8], offset: &mut usize) -> Option<ColorFilterRef> {
    let mut r = Reader::new(bytes, *offset);
    let filter = decode_color_filter(&mut r);
    *offset = r.pos;
    filter
}

fn decode_color_filter(r: &mut Reader<'_>) -> Option<ColorFilterRef> {
    match r.u8()? {
        COLOR_FILTER_KIND_MATRIX => {
            let mut matrix = [0.0f32; 20];
            for v in &mut matrix {
                *v = r.f32()?;
            }
            Some(Arc::new(ColorMatrixFilter::new(matrix)))
        }
        _ => None,
    }
}

/// Deserialize an `ImageFilter` from bytes.
///
/// Nested filters are accepted up to [`MAX_DESERIALIZE_DEPTH`] levels.
pub(crate) fn deserialize_image_filter(bytes: &[u8], offset: &mut usize) -> Option<ImageFilterRef> {
    let mut r = Reader::new(bytes, *offset);
    let filter = decode_image_filter(&mut r, 0);
    *offset = r.pos;
    filter
}

#[allow(
    clippy::too_many_lines,
    reason = "one match arm per serialized image-filter kind tag; splitting would obscure the pairing with each filter's serialize()"
)]
fn decode_image_filter(r: &mut Reader<'_>, depth: usize) -> Option<ImageFilterRef> {
    if depth > MAX_DESERIALIZE_DEPTH {
        return None;
    }
    match r.u8()? {
        IMAGE_FILTER_KIND_BLUR => {
            let sigma_x = r.f32()?;
            let sigma_y = r.f32()?;
            let tile_mode = r.tile_mode()?;
            Some(Arc::new(BlurImageFilter::new(sigma_x, sigma_y, tile_mode)))
        }
        IMAGE_FILTER_KIND_DROP_SHADOW => {
            let dx = r.f32()?;
            let dy = r.f32()?;
            let sigma_x = r.f32()?;
            let sigma_y = r.f32()?;
            let color = r.color()?;
            let shadow_only = r.u8()? != 0;
            Some(Arc::new(DropShadowImageFilter::new(
                dx,
                dy,
                sigma_x,
                sigma_y,
                color,
                shadow_only,
            )))
        }
        IMAGE_FILTER_KIND_MORPHOLOGY => {
            let morph_type = match r.u8()? {
                0 => MorphologyType::Dilate,
                1 => MorphologyType::Erode,
                _ => return None,
            };
            let radius_x = r.f32()?;
            let radius_y = r.f32()?;
            let input = r.trailing_image_filter_slot(depth).ok()?;
            Some(Arc::new(match morph_type {
                MorphologyType::Dilate => MorphologyImageFilter::dilate(radius_x, radius_y, input),
                MorphologyType::Erode => MorphologyImageFilter::erode(radius_x, radius_y, input),
            }))
        }
        IMAGE_FILTER_KIND_COLOR_FILTER => {
            let color_filter = decode_color_filter(&mut Reader::new(r.block()?, 0))?;
            let input = r.image_filter_slot(depth).ok()?;
            Some(Arc::new(ColorFilterImageFilter::new(color_filter, input)))
        }
        IMAGE_FILTER_KIND_DISPLACEMENT_MAP => {
            let x_channel = r.color_channel()?;
            let y_channel = r.color_channel()?;
            let scale = r.f32()?;
            let displacement = r.image_filter(depth)?;
            let color = r.image_filter_slot(depth).ok()?;
            Some(Arc::new(DisplacementMapImageFilter::new(
                x_channel,
                y_channel,
                scale,
                displacement,
                color,
            )))
        }
        IMAGE_FILTER_KIND_LIGHTING => {
            let light = match r.u8()? {
                0 => LightType::Distant {
                    direction: r.triple()?,
                },
                1 => LightType::Point {
                    location: r.triple()?,
                },
                2 => LightType::Spot {
                    location: r.triple()?,
                    target: r.triple()?,
                    specular_exponent: r.f32()?,
                    cutoff_angle: r.f32()?,
                },
                _ => return None,
            };
            Some(Arc::new(LightingImageFilter {
                light,
                surface_scale: r.f32()?,
                diffuse_constant: r.optional_f32().ok()?,
                specular_constant: r.optional_f32().ok()?,
                specular_exponent: r.optional_f32().ok()?,
                light_color: r.color()?,
                input: r.image_filter_slot(depth).ok()?,
            }))
        }
        IMAGE_FILTER_KIND_COMPOSE => {
            let outer = r.image_filter(depth)?;
            let inner = r.image_filter(depth)?;
            Some(Arc::new(ComposeImageFilter::new(outer, inner)))
        }
        IMAGE_FILTER_KIND_MERGE => {
            let count = usize::try_from(r.u32()?).ok()?;
            // Every input occupies at least its presence byte, so a count
            // larger than the remaining data is malformed. Checking first
            // keeps the allocation bounded by the input size.
            if count > r.remaining() {
                return None;
            }
            let mut inputs = Vec::with_capacity(count);
            for _ in 0..count {
                inputs.push(r.image_filter_slot(depth).ok()?);
            }
            Some(Arc::new(MergeImageFilter::new(inputs)))
        }
        IMAGE_FILTER_KIND_OFFSET => {
            let dx = r.f32()?;
            let dy = r.f32()?;
            let input = r.trailing_image_filter_slot(depth).ok()?;
            Some(Arc::new(OffsetImageFilter::new(dx, dy, input)))
        }
        IMAGE_FILTER_KIND_MATRIX_CONVOLUTION => {
            let kernel_size = (r.i32()?, r.i32()?);
            let count = usize::try_from(r.u32()?).ok()?;
            // A kernel above the cap is never applied; refuse it instead
            // of carrying it around.
            if count > MAX_CONVOLUTION_KERNEL_AREA
                || count.checked_mul(4).is_none_or(|n| n > r.remaining())
            {
                return None;
            }
            let mut kernel = Vec::with_capacity(count);
            for _ in 0..count {
                kernel.push(r.f32()?);
            }
            let gain = r.f32()?;
            let bias = r.f32()?;
            let kernel_offset = (r.i32()?, r.i32()?);
            let tile_mode = r.tile_mode()?;
            let convolve_alpha = r.u8()? != 0;
            let input = r.image_filter_slot(depth).ok()?;
            Some(Arc::new(MatrixConvolutionImageFilter::new(
                kernel_size,
                kernel,
                gain,
                bias,
                kernel_offset,
                tile_mode,
                convolve_alpha,
                input,
            )))
        }
        IMAGE_FILTER_KIND_TILE => {
            let src_rect = r.rect()?;
            let dst_rect = r.rect()?;
            let input = r.image_filter_slot(depth).ok()?;
            Some(Arc::new(TileImageFilter::new(src_rect, dst_rect, input)))
        }
        IMAGE_FILTER_KIND_BLEND => {
            let mode = crate::BlendMode::from_u8(r.u8()?)?;
            let background = r.image_filter_slot(depth).ok()?;
            let foreground = r.image_filter_slot(depth).ok()?;
            Some(Arc::new(BlendImageFilter::new(
                mode, background, foreground,
            )))
        }
        IMAGE_FILTER_KIND_ARITHMETIC => {
            let (k1, k2, k3, k4) = (r.f32()?, r.f32()?, r.f32()?, r.f32()?);
            let enforce_pm_color = r.u8()? != 0;
            let background = r.image_filter_slot(depth).ok()?;
            let foreground = r.image_filter_slot(depth).ok()?;
            Some(Arc::new(ArithmeticImageFilter::new(
                k1,
                k2,
                k3,
                k4,
                enforce_pm_color,
                background,
                foreground,
            )))
        }
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_blur_mask_filter_blurs() {
        let filter = BlurMaskFilter::new(BlurStyle::Normal, 3.0);
        // 5x5 mask with a single bright pixel in the center
        let mut mask = vec![0u8; 25];
        mask[12] = 255;
        filter.apply_mask(&mut mask, 5, 5);
        // Center should be less than 255 (blurred)
        assert!(
            mask[12] < 255,
            "center should be blurred lower, got {}",
            mask[12]
        );
        // Should have spread to neighbors
        let has_spread = mask.iter().any(|&v| v > 0 && v < 255);
        assert!(has_spread, "blur should produce intermediate values");
    }

    #[test]
    fn test_blur_image_filter_blurs_rgba() {
        let filter = BlurImageFilter::new(3.0, 3.0, crate::shader::TileMode::Clamp);
        // 5x5 RGBA image, white pixel in center, rest black
        let mut pixels = vec![0u8; 25 * 4];
        pixels[12 * 4] = 255;
        pixels[12 * 4 + 1] = 255;
        pixels[12 * 4 + 2] = 255;
        pixels[12 * 4 + 3] = 255;
        filter.apply(&mut pixels, 5, 5);
        // Center should dim
        assert!(pixels[12 * 4] < 255);
        // Neighbor should brighten
        let neighbor_r = pixels[11 * 4];
        assert!(neighbor_r > 0);
    }

    // --- Conformance regression tests (Task 3) ---

    #[test]
    fn test_blur_mask_filter_small_sigma_blurs() {
        // SkBlurMask::ConvertSigmaToRadius: radius = (sigma - 0.5) / 0.57735.
        // sigma = 0.9 gives radius ~0.69, which must blur (the old code
        // truncated sigma to 0 and did nothing).
        let filter = BlurMaskFilter::new(BlurStyle::Normal, 0.9);
        let mut mask = vec![0u8; 25];
        mask[12] = 255;
        filter.apply_mask(&mut mask, 5, 5);
        assert!(
            mask[12] < 255,
            "sigma 0.9 must blur, center still {}",
            mask[12]
        );
        assert!(mask[11] > 0, "sigma 0.9 must spread to neighbors");
    }

    #[test]
    fn test_blur_image_filter_small_sigma_blurs() {
        let filter = BlurImageFilter::new(0.9, 0.9, crate::shader::TileMode::Clamp);
        let mut pixels = vec![0u8; 25 * 4];
        for c in 0..4 {
            pixels[12 * 4 + c] = 255;
        }
        filter.apply(&mut pixels, 5, 5);
        assert!(pixels[12 * 4] < 255, "sigma 0.9 must blur the image");
        assert!(pixels[11 * 4] > 0, "sigma 0.9 must spread to neighbors");
    }

    #[test]
    fn test_blur_mask_filter_solid_style() {
        // Solid = src UNION blur: the original geometry stays fully opaque,
        // the halo spreads outward.
        let filter = BlurMaskFilter::new(BlurStyle::Solid, 2.0);
        let mut mask = vec![0u8; 49];
        mask[24] = 255; // center of 7x7
        filter.apply_mask(&mut mask, 7, 7);
        assert_eq!(mask[24], 255, "solid keeps the source opaque");
        assert!(mask[23] > 0, "solid still has a blur halo");
    }

    #[test]
    fn test_blur_mask_filter_outer_style() {
        // Outer = blur MINUS src: zero where the source was opaque, halo
        // outside.
        let filter = BlurMaskFilter::new(BlurStyle::Outer, 2.0);
        let mut mask = vec![0u8; 49];
        mask[24] = 255;
        filter.apply_mask(&mut mask, 7, 7);
        assert_eq!(mask[24], 0, "outer clears the source region");
        assert!(mask[23] > 0, "outer keeps the halo outside the source");
    }

    #[test]
    fn test_blur_mask_filter_inner_style() {
        // Inner = blur INTERSECT src: nonzero only inside the source.
        let filter = BlurMaskFilter::new(BlurStyle::Inner, 2.0);
        let mut mask = vec![0u8; 49];
        mask[24] = 255;
        filter.apply_mask(&mut mask, 7, 7);
        assert!(mask[24] > 0, "inner keeps blur inside the source");
        assert!(mask[24] < 255, "inner is the blurred value, not the source");
        assert_eq!(mask[23], 0, "inner is empty outside the source");
    }

    #[test]
    fn test_color_filter_image_filter_unpremul_roundtrip() {
        // Premul pixel: 50%-alpha red = (128, 0, 0, 128). The matrix runs in
        // unpremul space (SkColorFilters::Matrix default): unpremul (1,0,0),
        // invert -> (0,1,1), clamp, re-premul with a=0.5 -> (0,128,128,128).
        let color_filter = Arc::new(ColorMatrixFilter::invert()) as ColorFilterRef;
        let filter = ColorFilterImageFilter::new(color_filter, None);
        let mut pixels = vec![128u8, 0, 0, 128];
        filter.apply(&mut pixels, 1, 1);
        assert_eq!(pixels[3], 128, "alpha untouched by invert");
        assert!(pixels[0] <= 1, "r must be ~0, got {}", pixels[0]);
        assert!(
            (i32::from(pixels[1]) - 128).abs() <= 1,
            "g must be re-premultiplied (~128), got {}",
            pixels[1]
        );
        assert!(
            (i32::from(pixels[2]) - 128).abs() <= 1,
            "b must be re-premultiplied (~128), got {}",
            pixels[2]
        );
    }

    #[test]
    fn test_matrix_convolution_unpremul_when_not_convolving_alpha() {
        // 2x1 image: premul 50%-alpha red, opaque blue. 1x2 averaging kernel.
        // With convolve_alpha = false the RGB convolution runs on
        // unpremultiplied colors and is re-premultiplied with the original
        // alpha: pixel 0 -> avg((1,0,0),(0,0,1)) = (.5,0,.5), a=0.5 ->
        // premul bytes (64, 0, 64, 128).
        let filter = MatrixConvolutionImageFilter::new(
            (2, 1),
            vec![0.5, 0.5],
            1.0,
            0.0,
            (0, 0),
            crate::shader::TileMode::Clamp,
            false,
            None,
        );
        let mut pixels = vec![
            128u8, 0, 0, 128, // premul 50% red
            0, 0, 255, 255, // opaque blue
        ];
        filter.apply(&mut pixels, 2, 1);
        assert_eq!(pixels[3], 128, "alpha unchanged");
        assert!(
            (i32::from(pixels[0]) - 64).abs() <= 1,
            "r must be premul(0.5 * a), got {}",
            pixels[0]
        );
        assert!(
            (i32::from(pixels[2]) - 64).abs() <= 1,
            "b must be premul(0.5 * a) (unpremul convolve), got {}",
            pixels[2]
        );
    }

    #[test]
    fn test_matrix_convolution_honors_decal_tile_mode() {
        // 1x1 white image with a 3x1 averaging kernel centered on the pixel.
        // Decal: out-of-bounds taps contribute transparent -> ~255/3.
        let filter = MatrixConvolutionImageFilter::new(
            (3, 1),
            vec![1.0 / 3.0; 3],
            1.0,
            0.0,
            (1, 0),
            crate::shader::TileMode::Decal,
            true,
            None,
        );
        let mut pixels = vec![255u8, 255, 255, 255];
        filter.apply(&mut pixels, 1, 1);
        assert!(
            pixels[0] < 100,
            "decal tile mode must not clamp-extend the edge, got {}",
            pixels[0]
        );
        // Clamp, by contrast, keeps the pixel at ~255.
        let filter_clamp = MatrixConvolutionImageFilter::new(
            (3, 1),
            vec![1.0 / 3.0; 3],
            1.0,
            0.0,
            (1, 0),
            crate::shader::TileMode::Clamp,
            true,
            None,
        );
        let mut pixels = vec![255u8, 255, 255, 255];
        filter_clamp.apply(&mut pixels, 1, 1);
        assert!(pixels[0] > 250, "clamp extends the edge pixel");
    }

    #[test]
    fn test_tile_image_filter_fills_only_dst_rect() {
        // 4x4 blue buffer with a red pixel at (0,0). src_rect = unit square at
        // origin, dst_rect = 2x2 at origin. Only dst_rect gets tiled red;
        // pixels outside dst_rect are untouched.
        let filter = TileImageFilter::new(
            Rect::from_xywh(0.0, 0.0, 1.0, 1.0),
            Rect::from_xywh(0.0, 0.0, 2.0, 2.0),
            None,
        );
        let mut pixels = Vec::new();
        for i in 0..16 {
            if i == 0 {
                pixels.extend_from_slice(&[255u8, 0, 0, 255]); // red
            } else {
                pixels.extend_from_slice(&[0u8, 0, 255, 255]); // blue
            }
        }
        filter.apply(&mut pixels, 4, 4);
        // Inside dst_rect: tiled red.
        for (x, y) in [(0usize, 0usize), (1, 0), (0, 1), (1, 1)] {
            let idx = (y * 4 + x) * 4;
            assert_eq!(pixels[idx], 255, "({x}, {y}) inside dst_rect is red");
        }
        // Outside dst_rect: untouched blue.
        for (x, y) in [(2usize, 0usize), (3, 3), (0, 2), (2, 2)] {
            let idx = (y * 4 + x) * 4;
            assert_eq!(
                pixels[idx + 2],
                255,
                "({x}, {y}) outside dst_rect stays blue"
            );
        }
    }

    #[test]
    fn test_color_filter_image_filter() {
        let color_filter = Arc::new(ColorMatrixFilter::saturation(0.0)) as ColorFilterRef;
        let filter = ColorFilterImageFilter::new(color_filter, None);
        // 2x2 RGBA image with various colors
        let mut pixels = vec![
            255, 0, 0, 255, // red
            0, 255, 0, 255, // green
            0, 0, 255, 255, // blue
            128, 128, 128, 255, // gray
        ];
        filter.apply(&mut pixels, 2, 2);
        // Saturation 0.0 should produce grayscale
        // Red pixel should have equal RGB
        let r = pixels[0];
        let g = pixels[1];
        let b = pixels[2];
        assert!(
            (i32::from(r) - i32::from(g)).abs() < 5,
            "red pixel should be grayscale"
        );
        assert!(
            (i32::from(g) - i32::from(b)).abs() < 5,
            "red pixel should be grayscale"
        );
    }

    #[test]
    fn test_compose_image_filter() {
        let inner = Arc::new(BlurImageFilter::new(
            2.0,
            2.0,
            crate::shader::TileMode::Clamp,
        )) as ImageFilterRef;
        let outer_color = Arc::new(ColorMatrixFilter::saturation(0.0)) as ColorFilterRef;
        let outer = Arc::new(ColorFilterImageFilter::new(outer_color, None)) as ImageFilterRef;
        let compose = ComposeImageFilter::new(outer, inner);

        let mut pixels = vec![0u8; 25 * 4];
        pixels[12 * 4] = 255; // red center
        pixels[12 * 4 + 3] = 255;
        compose.apply(&mut pixels, 5, 5);
        // Should be blurred and grayscale
        assert!(pixels[12 * 4] < 255, "should be blurred");
        // Check a neighbor got some color
        assert!(pixels[11 * 4] > 0, "should have spread");
    }

    #[test]
    fn test_drop_shadow_image_filter_applies_shadow() {
        let filter =
            DropShadowImageFilter::new(2.0, 2.0, 1.0, 1.0, Color4f::new(0.0, 0.0, 0.0, 1.0), false);
        // 5x5 image with single white pixel at center
        let mut pixels = vec![0u8; 25 * 4];
        pixels[12 * 4] = 255;
        pixels[12 * 4 + 1] = 255;
        pixels[12 * 4 + 2] = 255;
        pixels[12 * 4 + 3] = 255;
        filter.apply(&mut pixels, 5, 5);
        // Shadow should now be present at some offset positions
        // The original white pixel should still be bright
        assert!(pixels[12 * 4 + 3] > 200, "source should remain bright");
        // Check that some shadow spread occurred (non-zero alpha in neighbors)
        let mut has_shadow = false;
        for i in 0..25 {
            if i != 12 && pixels[i * 4 + 3] > 0 {
                has_shadow = true;
                break;
            }
        }
        assert!(has_shadow, "shadow should spread to other pixels");
    }

    #[test]
    fn test_morphology_dilate_expands_bright_pixel() {
        let filter = MorphologyImageFilter::dilate(1.0, 1.0, None);
        // Single bright white pixel in center
        let mut pixels = vec![0u8; 25 * 4];
        for c in 0..4 {
            pixels[12 * 4 + c] = 255;
        }
        filter.apply(&mut pixels, 5, 5);
        // Neighbors should now be bright (dilated)
        assert_eq!(
            pixels[7 * 4],
            255,
            "neighbor above (7) should be dilated to 255"
        );
        assert_eq!(
            pixels[11 * 4],
            255,
            "neighbor left (11) should be dilated to 255"
        );
        assert_eq!(
            pixels[13 * 4],
            255,
            "neighbor right (13) should be dilated to 255"
        );
        assert_eq!(
            pixels[17 * 4],
            255,
            "neighbor below (17) should be dilated to 255"
        );
    }

    #[test]
    fn test_morphology_erode_shrinks_bright_region() {
        let filter = MorphologyImageFilter::erode(1.0, 1.0, None);
        // 3x3 bright region in center of 5x5
        let mut pixels = vec![0u8; 25 * 4];
        for y in 1..4 {
            for x in 1..4 {
                let idx = (y * 5 + x) * 4;
                pixels[idx] = 255;
                pixels[idx + 1] = 255;
                pixels[idx + 2] = 255;
                pixels[idx + 3] = 255;
            }
        }
        filter.apply(&mut pixels, 5, 5);
        // Center should still be bright
        assert_eq!(pixels[12 * 4], 255, "center should remain bright");
        // Edges should erode (neighbor of black = become black)
        assert_eq!(
            pixels[6 * 4],
            0,
            "top-left of bright region (6) should erode to 0"
        );
    }

    #[test]
    fn test_displacement_map_displaces_pixels() {
        let filter = DisplacementMapImageFilter::new(
            ColorChannel::R,
            ColorChannel::G,
            10.0,
            Arc::new(BlurImageFilter::new(
                0.0,
                0.0,
                crate::shader::TileMode::Clamp,
            )),
            None,
        );
        // Create a gradient image for displacement
        let mut pixels = vec![0u8; 25 * 4];
        for y in 0..5 {
            for x in 0..5 {
                let idx = (y * 5 + x) * 4;
                pixels[idx] = u8::try_from(x * 50).unwrap_or(u8::MAX); // R gradient horizontal
                pixels[idx + 1] = u8::try_from(y * 50).unwrap_or(u8::MAX); // G gradient vertical
                pixels[idx + 2] = 128;
                pixels[idx + 3] = 255;
            }
        }
        let original = pixels.clone();
        filter.apply(&mut pixels, 5, 5);
        // Pixels should have moved based on R and G channels
        // At least some pixels should differ from original
        let mut changed = false;
        for i in 0..25 {
            if pixels[i * 4] != original[i * 4]
                || pixels[i * 4 + 1] != original[i * 4 + 1]
                || pixels[i * 4 + 2] != original[i * 4 + 2]
            {
                changed = true;
                break;
            }
        }
        assert!(changed, "displacement should change pixel positions");
    }

    #[test]
    fn test_matrix_convolution_identity() {
        // Identity kernel: center=1, rest=0
        let kernel = vec![0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0];
        let filter = MatrixConvolutionImageFilter::new(
            (3, 3),
            kernel,
            1.0,
            0.0,
            (1, 1),
            crate::shader::TileMode::Clamp,
            true,
            None,
        );
        let mut pixels = vec![
            255, 0, 0, 255, // red
            0, 255, 0, 255, // green
            0, 0, 255, 255, // blue
            128, 128, 128, 255, // gray
        ];
        let original = pixels.clone();
        filter.apply(&mut pixels, 2, 2);
        // Identity kernel should preserve pixels (within rounding)
        for i in 0..16 {
            assert!(
                (i32::from(pixels[i]) - i32::from(original[i])).abs() <= 1,
                "identity kernel should preserve pixel values"
            );
        }
    }

    #[test]
    fn test_tile_image_filter() {
        let filter = TileImageFilter::new(
            Rect::new(0.0, 0.0, 2.0, 2.0),
            Rect::new(0.0, 0.0, 4.0, 4.0),
            None,
        );
        let mut pixels = vec![0u8; 16 * 4]; // 4x4
        // Set top-left 2x2 to distinct colors
        pixels[0] = 255; // (0,0) red
        pixels[4] = 0;
        pixels[4 + 1] = 255; // (1,0) green
        pixels[8] = 0;
        pixels[8 + 2] = 255; // (0,1) blue
        pixels[12] = 255;
        pixels[12 + 1] = 255; // (1,1) yellow
        filter.apply(&mut pixels, 4, 4);
        // The 2x2 tile should repeat across the 4x4 image
        // (2,0) should match (0,0) = red
        assert_eq!(pixels[2 * 4], 255, "tile should repeat horizontally");
        // (0,2) should match (0,0) = red
        assert_eq!(pixels[8 * 4], 255, "tile should repeat vertically");
    }

    #[test]
    fn test_color_matrix_invert() {
        let filter = ColorMatrixFilter::invert();
        let result = filter.filter_color(Color4f::new(0.2, 0.4, 0.8, 1.0));
        assert!((result.r - 0.8).abs() < 1e-3);
        assert!((result.g - 0.6).abs() < 1e-3);
        assert!((result.b - 0.2).abs() < 1e-3);
        assert!((result.a - 1.0).abs() < 1e-3);
    }

    #[test]
    fn test_color_matrix_grayscale() {
        let filter = ColorMatrixFilter::grayscale();
        let result = filter.filter_color(Color4f::new(1.0, 0.0, 0.0, 1.0));
        // R -> 0.299, G -> 0.299, B -> 0.299 (all channels become luminance)
        assert!((result.r - 0.299).abs() < 1e-3);
        assert!((result.g - 0.299).abs() < 1e-3);
        assert!((result.b - 0.299).abs() < 1e-3);
        assert!((result.a - 1.0).abs() < 1e-3);
    }

    #[test]
    fn test_color_matrix_brightness_zero_is_identity() {
        let filter = ColorMatrixFilter::brightness(0.0);
        let input = Color4f::new(0.3, 0.4, 0.5, 0.7);
        let result = filter.filter_color(input);
        assert!((result.r - 0.3).abs() < 1e-3);
        assert!((result.g - 0.4).abs() < 1e-3);
        assert!((result.b - 0.5).abs() < 1e-3);
        assert!((result.a - 0.7).abs() < 1e-3);
    }

    #[test]
    fn test_color_matrix_sepia() {
        let filter = ColorMatrixFilter::sepia();
        let result = filter.filter_color(Color4f::new(1.0, 0.0, 0.0, 1.0));
        // Red through sepia matrix
        assert!(result.r > 0.3);
        assert!(result.g > 0.3);
        assert!(result.b > 0.1);
        assert!((result.a - 1.0).abs() < 1e-3);
    }

    #[test]
    fn test_color_matrix_contrast() {
        let filter = ColorMatrixFilter::contrast(2.0);
        let result = filter.filter_color(Color4f::new(0.75, 0.25, 0.5, 1.0));
        // (0.75 - 0.5) * 2.0 + 0.5 = 1.0
        assert!((result.r - 1.0).abs() < 1e-3);
        // (0.25 - 0.5) * 2.0 + 0.5 = 0.0
        assert!((result.g - 0.0).abs() < 1e-3);
        // (0.5 - 0.5) * 2.0 + 0.5 = 0.5
        assert!((result.b - 0.5).abs() < 1e-3);
    }

    #[test]
    fn test_color_matrix_hue_rotate() {
        let filter = ColorMatrixFilter::hue_rotate(180.0);
        let result = filter.filter_color(Color4f::new(1.0, 0.0, 0.0, 1.0));
        // Red rotated 180 degrees should be cyan-ish (low R, high G/B)
        assert!(result.r < 0.5);
        assert!((result.a - 1.0).abs() < 1e-3);
    }

    // --- Regression tests for the full-code-review fixes ---

    const RED: [u8; 4] = [255, 0, 0, 255];
    const BLUE: [u8; 4] = [0, 0, 255, 255];
    const CLEAR: [u8; 4] = [0, 0, 0, 0];

    fn blur_none() -> ImageFilterRef {
        Arc::new(BlurImageFilter::new(0.0, 0.0, TileMode::Clamp))
    }

    /// Shift-right-by-one filter, used to observe whether a filter applies
    /// its `input`.
    fn shift_right() -> ImageFilterRef {
        Arc::new(OffsetImageFilter::new(1.0, 0.0, None))
    }

    /// Deterministic pseudo-random bytes.
    fn noise_bytes(len: usize, seed: u32) -> Vec<u8> {
        let mut state = seed;
        (0..len)
            .map(|_| {
                state = state.wrapping_mul(1_103_515_245).wrapping_add(12_345);
                state.to_be_bytes()[1]
            })
            .collect()
    }

    /// Brute-force reference for `box_blur_line`.
    fn reference_box_blur(line: &[u8], left: usize, right: usize, tile: TileMode) -> Vec<u8> {
        let n = i64::try_from(line.len()).unwrap();
        let at = |j: i64| u64::from(line[usize::try_from(j).unwrap()]);
        let tap = |j: i64| -> u64 {
            match tile {
                TileMode::Clamp => at(j.clamp(0, n - 1)),
                TileMode::Decal => {
                    if (0..n).contains(&j) {
                        at(j)
                    } else {
                        0
                    }
                }
                TileMode::Repeat => at(j.rem_euclid(n)),
                TileMode::Mirror => {
                    let m = j.rem_euclid(2 * n);
                    if m < n { at(m) } else { at(2 * n - 1 - m) }
                }
            }
        };
        let window = u64::try_from(left + right + 1).unwrap();
        (0..n)
            .map(|i| {
                let lo = i - i64::try_from(left).unwrap();
                let hi = i + i64::try_from(right).unwrap();
                let sum: u64 = (lo..=hi).map(tap).sum();
                u8::try_from((sum + window / 2) / window).unwrap()
            })
            .collect()
    }

    #[test]
    fn test_box_blur_line_matches_reference_for_every_tile_mode() {
        for len in [1usize, 2, 5, 9] {
            let line = noise_bytes(len, 7 + u32::try_from(len).unwrap());
            for tile in [
                TileMode::Clamp,
                TileMode::Decal,
                TileMode::Repeat,
                TileMode::Mirror,
            ] {
                for (left, right) in [(0, 0), (1, 0), (0, 1), (2, 2), (3, 7), (20, 19), (40, 40)] {
                    let mut scratch = BlurScratch {
                        line: line.clone(),
                        ..BlurScratch::default()
                    };
                    box_blur_line(&mut scratch, left, right, tile);
                    assert_eq!(
                        scratch.out,
                        reference_box_blur(&line, left, right, tile),
                        "len {len} taps ({left}, {right}) {tile:?}"
                    );
                }
            }
        }
    }

    #[test]
    fn test_gaussian_box_window_follows_svg_formula() {
        // d = floor(sigma * 3 * sqrt(2 * pi) / 4 + 0.5)
        assert_eq!(gaussian_box_window(10.0), 19);
        assert_eq!(gaussian_box_window(2.0), 4);
        assert_eq!(gaussian_box_window(0.9), 2);
        assert_eq!(gaussian_box_window(0.5), 1);
        assert_eq!(gaussian_box_window(0.0), 0);
        assert_eq!(gaussian_box_window(-3.0), 0);
        assert_eq!(gaussian_box_window(f32::NAN), 0);
        assert!(gaussian_box_window(f32::INFINITY) > 1_000_000);
        assert_eq!(box_passes(5), [(2, 2); 3]);
        assert_eq!(box_passes(4), [(2, 1), (1, 2), (2, 2)]);
    }

    /// Standard deviation of the point-spread function recovered from the
    /// blurred response to a step edge.
    fn edge_response_sigma(profile: &[u8]) -> f32 {
        let mut total = 0.0f32;
        let mut mean = 0.0f32;
        let weights: Vec<(f32, f32)> = profile
            .windows(2)
            .enumerate()
            .map(|(i, w)| {
                let x = scalar_from_i32(i32::try_from(i).unwrap()) + 0.5;
                (x, f32::from(w[1]) - f32::from(w[0]))
            })
            .collect();
        for &(x, w) in &weights {
            total += w;
            mean = x.mul_add(w, mean);
        }
        mean /= total;
        let variance: f32 = weights
            .iter()
            .map(|&(x, w)| w * (x - mean) * (x - mean))
            .sum::<f32>()
            / total;
        variance.sqrt()
    }

    #[test]
    fn test_blur_strength_matches_requested_sigma() {
        // Regression: the per-pass box half-width was the legacy Gaussian
        // *radius* ((sigma - 0.5) / 0.57735), which made every blur about
        // 1.7x too strong (sigma 10 measured ~16.5). The effective sigma of
        // the three-box approximation must be close to the requested one.
        for sigma in [4.0f32, 10.0, 25.0] {
            let width = 401usize;
            let mut mask = vec![0u8; width];
            mask[width / 2..].fill(255);
            BlurMaskFilter::new(BlurStyle::Normal, sigma).apply_mask(&mut mask, width, 1);
            let measured = edge_response_sigma(&mask);
            assert!(
                (measured / sigma - 1.0).abs() < 0.15,
                "mask blur sigma {sigma} measured {measured}"
            );

            let mut pixels = vec![0u8; width * 4];
            pixels[(width / 2) * 4..].fill(255);
            BlurImageFilter::new(sigma, 0.0, TileMode::Clamp).apply(&mut pixels, width, 1);
            let alpha: Vec<u8> = pixels.as_chunks::<4>().0.iter().map(|px| px[3]).collect();
            let measured = edge_response_sigma(&alpha);
            assert!(
                (measured / sigma - 1.0).abs() < 0.15,
                "image blur sigma {sigma} measured {measured}"
            );
        }
    }

    #[test]
    fn test_blur_huge_sigma_terminates_without_overflow() {
        // Regression: the window sum was accumulated in u32 with an
        // O(radius) loop per row; sigma >= ~5e6 overflowed (debug panic) and
        // large sigmas effectively hung.
        for sigma in [1.0e7f32, 1.0e9, 1.0e30, f32::INFINITY] {
            let mut mask = vec![255u8; 64 * 64];
            BlurMaskFilter::new(BlurStyle::Normal, sigma).apply_mask(&mut mask, 64, 64);
            assert!(
                mask.iter().all(|&v| v == 255),
                "clamped blur of a constant mask stays constant (sigma {sigma})"
            );

            let mut pixels = vec![255u8; 16 * 16 * 4];
            BlurImageFilter::new(sigma, sigma, TileMode::Decal).apply(&mut pixels, 16, 16);
            assert!(
                pixels.iter().all(|&v| v == 0),
                "a decal blur far wider than the image fades to nothing (sigma {sigma})"
            );
        }
        // NaN sigma is "no blur", not a saturated window.
        let mut mask = vec![7u8, 200, 13, 90];
        BlurMaskFilter::new(BlurStyle::Normal, f32::NAN).apply_mask(&mut mask, 4, 1);
        assert_eq!(mask, [7, 200, 13, 90]);
    }

    #[test]
    fn test_blur_image_filter_honors_tile_mode() {
        // Regression: tile_mode was stored but every blur clamped.
        let opaque = vec![255u8; 8 * 4];

        let mut clamp = opaque.clone();
        BlurImageFilter::new(2.0, 0.0, TileMode::Clamp).apply(&mut clamp, 8, 1);
        assert_eq!(clamp, opaque, "clamp extends the opaque edge");

        let mut decal = opaque.clone();
        BlurImageFilter::new(2.0, 0.0, TileMode::Decal).apply(&mut decal, 8, 1);
        assert!(decal[3] < 200, "decal fades the edge, got {}", decal[3]);
        assert!(decal[4 * 4 + 3] > decal[3], "decal interior stays brighter");

        for mode in [TileMode::Repeat, TileMode::Mirror] {
            let mut tiled = opaque.clone();
            BlurImageFilter::new(2.0, 0.0, mode).apply(&mut tiled, 8, 1);
            assert_eq!(tiled, opaque, "{mode:?} of a constant image is constant");
        }

        // Repeat wraps: a pixel at the left edge bleeds into the right edge.
        let mut wrapped = vec![0u8; 8 * 4];
        wrapped[..4].fill(255);
        let mut clamped = wrapped.clone();
        BlurImageFilter::new(1.0, 0.0, TileMode::Repeat).apply(&mut wrapped, 8, 1);
        BlurImageFilter::new(1.0, 0.0, TileMode::Decal).apply(&mut clamped, 8, 1);
        assert!(wrapped[7 * 4 + 3] > 0, "repeat wraps around the edge");
        assert_eq!(clamped[7 * 4 + 3], 0, "decal does not");
    }

    #[test]
    fn test_drop_shadow_does_not_smear_edges() {
        // 6x1 image, only the right-most pixel opaque. Shadow shifted left
        // by 2 lands on x = 3 only; x = 4 and 5 would read beyond the image
        // and must stay clear (they used to repeat the edge pixel).
        let mut pixels = vec![0u8; 6 * 4];
        pixels[5 * 4..].fill(255);
        let filter =
            DropShadowImageFilter::new(-2.0, 0.0, 0.0, 0.0, Color4f::new(0.0, 0.0, 0.0, 1.0), true);
        filter.apply(&mut pixels, 6, 1);
        let alpha: Vec<u8> = pixels.as_chunks::<4>().0.iter().map(|px| px[3]).collect();
        assert_eq!(alpha, [0, 0, 0, 255, 0, 0]);
    }

    #[test]
    fn test_offset_image_filter() {
        // 4x4 with a red pixel at the top-left, shifted by (1, 1).
        let filter = OffsetImageFilter::new(1.0, 1.0, None);
        let mut pixels = vec![0u8; 16 * 4];
        pixels[..4].copy_from_slice(&RED);
        filter.apply(&mut pixels, 4, 4);
        let px = |x: usize, y: usize| &pixels[(y * 4 + x) * 4..(y * 4 + x) * 4 + 4];
        assert_eq!(px(1, 1), RED, "the pixel moved to (1, 1)");
        assert_eq!(px(0, 0), CLEAR, "the vacated corner is transparent");
        assert_eq!(
            pixels.iter().filter(|&&v| v != 0).count(),
            2,
            "nothing else was written (no edge smear)"
        );
    }

    #[test]
    fn test_offset_and_drop_shadow_extreme_offsets_do_not_overflow() {
        // Regression: `x - offset` was computed in i32 and overflowed for
        // offsets near i32::MIN once x >= 128.
        for offset in [-3.0e9f32, 3.0e9, f32::NEG_INFINITY, f32::INFINITY, f32::NAN] {
            let mut pixels = vec![255u8; 200 * 4];
            OffsetImageFilter::new(offset, offset, None).apply(&mut pixels, 200, 1);
            assert!(
                pixels.iter().all(|&v| v == 0),
                "offset {offset} moves everything out of the image"
            );

            let mut pixels = vec![255u8; 200 * 4];
            let shadow = DropShadowImageFilter::new(
                offset,
                0.0,
                0.0,
                0.0,
                Color4f::new(0.0, 0.0, 0.0, 1.0),
                true,
            );
            shadow.apply(&mut pixels, 200, 1);
            assert!(
                pixels.iter().all(|&v| v == 0),
                "shadow offset {offset} leaves no shadow in the image"
            );
        }
    }

    #[test]
    fn test_matrix_convolution_bias_is_normalized() {
        // Zero kernel, bias 0.5: Skia's bias is in [0, 1] units -> mid gray.
        // (It used to be added in byte units, yielding 1.)
        let filter = MatrixConvolutionImageFilter::new(
            (1, 1),
            vec![0.0],
            1.0,
            0.5,
            (0, 0),
            TileMode::Clamp,
            true,
            None,
        );
        let mut pixels = vec![10u8, 20, 30, 255];
        filter.apply(&mut pixels, 1, 1);
        assert_eq!(pixels, [128, 128, 128, 128]);

        let unpremul_path = MatrixConvolutionImageFilter::new(
            (1, 1),
            vec![0.0],
            1.0,
            0.5,
            (0, 0),
            TileMode::Clamp,
            false,
            None,
        );
        let mut pixels = vec![10u8, 20, 30, 255];
        unpremul_path.apply(&mut pixels, 1, 1);
        assert_eq!(pixels, [128, 128, 128, 255]);
    }

    #[test]
    fn test_matrix_convolution_keeps_premultiplied_invariant() {
        // Kernel [1, -1]: at x = 0 alpha is 100 - 100 = 0 while red would be
        // 100 - 0 = 100. Color channels are pinned to the resulting alpha.
        let filter = MatrixConvolutionImageFilter::new(
            (2, 1),
            vec![1.0, -1.0],
            1.0,
            0.0,
            (0, 0),
            TileMode::Clamp,
            true,
            None,
        );
        let mut pixels = vec![100u8, 0, 0, 100, 0, 0, 0, 100];
        filter.apply(&mut pixels, 2, 1);
        assert_eq!(&pixels[..4], CLEAR);
    }

    #[test]
    fn test_matrix_convolution_rejects_invalid_kernels() {
        let original = vec![10u8, 20, 30, 255, 40, 50, 60, 255];
        let cases = [
            // Size does not match the kernel length (used to loop over the
            // declared size reading zeros).
            ((3, 3), vec![1.0], (1, 1)),
            ((i32::MAX, i32::MAX), vec![1.0], (0, 0)),
            ((0, 1), vec![], (0, 0)),
            ((-1, 1), vec![1.0], (0, 0)),
            // Offset outside the kernel (used to overflow i32 arithmetic).
            ((1, 1), vec![1.0], (5, 0)),
            ((1, 1), vec![1.0], (i32::MIN, 0)),
            ((1, 1), vec![1.0], (0, i32::MAX)),
        ];
        for (size, kernel, offset) in cases {
            let filter = MatrixConvolutionImageFilter::new(
                size,
                kernel,
                2.0,
                0.0,
                offset,
                TileMode::Mirror,
                true,
                None,
            );
            let mut pixels = original.clone();
            filter.apply(&mut pixels, 2, 1);
            assert_eq!(
                pixels, original,
                "invalid kernel {size:?} offset {offset:?} must leave the image untouched"
            );
            // Bounds computation must not overflow either.
            let bounds = filter.filter_bounds(&Rect::new(0.0, 0.0, 2.0, 1.0));
            assert!(!bounds.left.is_nan() && !bounds.right.is_nan());
        }
    }

    #[test]
    fn test_filters_apply_their_input_first() {
        // Each of these accepted an `input` but ignored it. With an input
        // that shifts right by one pixel and an otherwise identity
        // configuration, [red, blue] must become [clear, red].
        let filters: Vec<(&str, ImageFilterRef)> = vec![
            (
                "morphology",
                Arc::new(MorphologyImageFilter::dilate(0.0, 0.0, Some(shift_right()))),
            ),
            (
                "lighting",
                Arc::new(LightingImageFilter::diffuse(
                    LightType::Distant {
                        direction: (0.0, 0.0, 1.0),
                    },
                    0.0,
                    1.0,
                    Color4f::new(1.0, 1.0, 1.0, 1.0),
                    Some(shift_right()),
                )),
            ),
            (
                "matrix convolution",
                Arc::new(MatrixConvolutionImageFilter::new(
                    (1, 1),
                    vec![1.0],
                    1.0,
                    0.0,
                    (0, 0),
                    TileMode::Clamp,
                    true,
                    Some(shift_right()),
                )),
            ),
            (
                "tile",
                Arc::new(TileImageFilter::new(
                    Rect::new(0.0, 0.0, 2.0, 1.0),
                    Rect::new(0.0, 0.0, 2.0, 1.0),
                    Some(shift_right()),
                )),
            ),
            (
                "displacement color input",
                Arc::new(DisplacementMapImageFilter::new(
                    ColorChannel::R,
                    ColorChannel::G,
                    0.0,
                    blur_none(),
                    Some(shift_right()),
                )),
            ),
        ];
        for (name, filter) in filters {
            let mut pixels = [RED, BLUE].concat();
            filter.apply(&mut pixels, 2, 1);
            assert_eq!(pixels, [CLEAR, RED].concat(), "{name} ignored its input");
        }
    }

    #[test]
    fn test_tile_image_filter_phase_is_anchored_at_src_rect() {
        // src = columns 0..2, dst = columns 1..4. The pattern is anchored at
        // the source rect, so column 1 keeps source column 1 (it used to
        // restart the tile at the dst origin and show column 0 there).
        let filter = TileImageFilter::new(
            Rect::new(0.0, 0.0, 2.0, 1.0),
            Rect::new(1.0, 0.0, 4.0, 1.0),
            None,
        );
        let p: [[u8; 4]; 4] = [
            [1, 1, 1, 255],
            [2, 2, 2, 255],
            [3, 3, 3, 255],
            [4, 4, 4, 255],
        ];
        let mut pixels = p.concat();
        filter.apply(&mut pixels, 4, 1);
        assert_eq!(pixels, [p[0], p[1], p[0], p[1]].concat());

        // dst starting left of src exercises the negative phase.
        let filter = TileImageFilter::new(
            Rect::new(2.0, 0.0, 4.0, 1.0),
            Rect::new(0.0, 0.0, 4.0, 1.0),
            None,
        );
        let mut pixels = p.concat();
        filter.apply(&mut pixels, 4, 1);
        assert_eq!(pixels, [p[2], p[3], p[2], p[3]].concat());

        assert_eq!(tile_phase(5, 2, 3), 0);
        assert_eq!(tile_phase(1, 2, 3), 2);
        assert_eq!(tile_phase(0, 6, 3), 0);
    }

    #[test]
    fn test_displacement_map_scale_and_map_input() {
        // The displacement input forces the map's red channel to 1.0, so
        // every pixel is displaced by scale * (1.0 - 0.5) = 2 px in x (it
        // used to be scale * 1.0 = 4 px, and the displacement input was
        // ignored in favor of the source's own red channel, here 0).
        let mut force_red = [0.0f32; 20];
        force_red[4] = 1.0; // R' = 1
        force_red[6] = 1.0;
        force_red[12] = 1.0;
        force_red[18] = 1.0;
        let map: ImageFilterRef = Arc::new(ColorFilterImageFilter::new(
            Arc::new(ColorMatrixFilter::new(force_red)),
            None,
        ));
        // y channel: blue is constant 128 -> (128/255 - 0.5) * 4 ~ 0.008 px.
        let filter =
            DisplacementMapImageFilter::new(ColorChannel::R, ColorChannel::B, 4.0, map, None);
        let width = 9usize;
        let mut pixels = Vec::new();
        for x in 0..width {
            pixels.extend_from_slice(&[0, u8::try_from(x * 10).unwrap(), 128, 255]);
        }
        filter.apply(&mut pixels, width, 1);
        let green: Vec<u8> = pixels.as_chunks::<4>().0.iter().map(|px| px[1]).collect();
        assert_eq!(green, [20, 30, 40, 50, 60, 70, 80, 80, 80]);
        assert!(
            pixels.as_chunks::<4>().0.iter().all(|px| px[0] == 0),
            "colors come from the source, not from the displacement map"
        );
    }

    #[test]
    fn test_morphology_matches_brute_force() {
        let (width, height, rx, ry) = (7usize, 5usize, 2usize, 1usize);
        let src = noise_bytes(width * height * 4, 99);
        for dilate in [true, false] {
            let mut expected = vec![0u8; src.len()];
            for y in 0..height {
                for x in 0..width {
                    for c in 0..4 {
                        let mut best = if dilate { 0u8 } else { 255u8 };
                        for ny in y.saturating_sub(ry)..=(y + ry).min(height - 1) {
                            for nx in x.saturating_sub(rx)..=(x + rx).min(width - 1) {
                                let v = src[(ny * width + nx) * 4 + c];
                                best = if dilate { best.max(v) } else { best.min(v) };
                            }
                        }
                        expected[(y * width + x) * 4 + c] = best;
                    }
                }
            }
            let filter = if dilate {
                MorphologyImageFilter::dilate(2.0, 1.0, None)
            } else {
                MorphologyImageFilter::erode(2.0, 1.0, None)
            };
            let mut pixels = src.clone();
            filter.apply(&mut pixels, width, height);
            assert_eq!(pixels, expected, "dilate = {dilate}");
        }
    }

    #[test]
    fn test_morphology_huge_radius_is_linear_time() {
        // Regression: the 2D window loop was O(w * h * rx * ry); a radius
        // larger than the image scanned the whole image per pixel.
        let size = 256usize;
        for radius in [1.0e9f32, f32::INFINITY] {
            let mut pixels = vec![0u8; size * size * 4];
            pixels[(100 * size + 37) * 4..(100 * size + 37) * 4 + 4].fill(200);
            MorphologyImageFilter::dilate(radius, radius, None).apply(&mut pixels, size, size);
            assert!(pixels.iter().all(|&v| v == 200), "dilate floods the image");

            let mut pixels = vec![255u8; size * size * 4];
            pixels[..4].fill(9);
            MorphologyImageFilter::erode(radius, radius, None).apply(&mut pixels, size, size);
            assert!(pixels.iter().all(|&v| v == 9), "erode floods the minimum");
        }
        // NaN radius is no morphology at all.
        let mut pixels = vec![1u8, 2, 3, 4, 5, 6, 7, 8];
        MorphologyImageFilter::dilate(f32::NAN, f32::NAN, None).apply(&mut pixels, 2, 1);
        assert_eq!(pixels, [1, 2, 3, 4, 5, 6, 7, 8]);
    }

    #[test]
    fn test_table_mask_filter_applies_table() {
        // Regression: TableMaskFilter never overrode apply_mask (no-op).
        let mut table = [0u8; 256];
        for (i, v) in table.iter_mut().enumerate() {
            *v = 255 - u8::try_from(i).unwrap();
        }
        let mut mask = vec![0u8, 10, 255, 128];
        TableMaskFilter::new(table).apply_mask(&mut mask, 2, 2);
        assert_eq!(mask, [255, 245, 0, 127]);
    }

    #[test]
    fn test_table_mask_filter_clip_degenerate_range() {
        // min == max used to divide 0 by 0; SkTableMaskFilter::MakeClipTable
        // widens the range instead.
        let table = *TableMaskFilter::clip(100, 100).table();
        assert_eq!(table[50], 0);
        assert_eq!(table[99], 0);
        assert_eq!(table[100], 255);
        assert_eq!(table[200], 255);
        let table = *TableMaskFilter::clip(0, 0).table();
        assert_eq!((table[0], table[1], table[255]), (0, 255, 255));
        // A regular range still ramps linearly.
        let table = *TableMaskFilter::clip(100, 200).table();
        assert_eq!((table[100], table[150], table[200]), (0, 127, 255));
    }

    #[test]
    fn test_shader_mask_filter_modulates_by_shader_alpha() {
        // Regression: ShaderMaskFilter never overrode apply_mask (no-op).
        let half: crate::shader::ShaderRef = Arc::new(crate::shader::ColorShader::new(
            Color4f::new(1.0, 1.0, 1.0, 0.5),
        ));
        let mut mask = vec![255u8, 100];
        ShaderMaskFilter::new(half).apply_mask(&mut mask, 2, 1);
        assert_eq!(mask, [128, 50]);

        // Alpha ramp 0 -> 1 over x in [0, 4], sampled at pixel centers.
        let ramp: crate::shader::ShaderRef = Arc::new(crate::shader::LinearGradient::new(
            skia_rs_core::Point::new(0.0, 0.0),
            skia_rs_core::Point::new(4.0, 0.0),
            vec![
                Color4f::new(0.0, 0.0, 0.0, 0.0),
                Color4f::new(0.0, 0.0, 0.0, 1.0),
            ],
            None,
            TileMode::Clamp,
        ));
        let mut mask = vec![255u8; 4];
        ShaderMaskFilter::new(ramp).apply_mask(&mut mask, 4, 1);
        assert_eq!(mask, [32, 96, 159, 223]);
    }

    #[test]
    fn test_filters_tolerate_mismatched_buffers() {
        // Regression: every apply() indexed `width * height * 4` bytes
        // without checking the buffer, and OffsetImageFilter panicked even
        // on a buffer that was too long.
        let color: ColorFilterRef = Arc::new(ColorMatrixFilter::invert());
        let image_filters: Vec<ImageFilterRef> = vec![
            Arc::new(BlurImageFilter::new(2.0, 2.0, TileMode::Clamp)),
            Arc::new(DropShadowImageFilter::new(
                1.0,
                1.0,
                1.0,
                1.0,
                Color4f::new(0.0, 0.0, 0.0, 1.0),
                false,
            )),
            Arc::new(MorphologyImageFilter::dilate(1.0, 1.0, None)),
            Arc::new(ColorFilterImageFilter::new(color, None)),
            Arc::new(DisplacementMapImageFilter::new(
                ColorChannel::R,
                ColorChannel::G,
                3.0,
                blur_none(),
                None,
            )),
            Arc::new(LightingImageFilter::diffuse(
                LightType::Distant {
                    direction: (0.0, 0.0, 1.0),
                },
                1.0,
                1.0,
                Color4f::new(1.0, 1.0, 1.0, 1.0),
                None,
            )),
            Arc::new(OffsetImageFilter::new(1.0, 0.0, None)),
            Arc::new(MatrixConvolutionImageFilter::new(
                (1, 1),
                vec![1.0],
                1.0,
                0.0,
                (0, 0),
                TileMode::Clamp,
                true,
                None,
            )),
            Arc::new(TileImageFilter::new(
                Rect::new(0.0, 0.0, 1.0, 1.0),
                Rect::new(0.0, 0.0, 2.0, 2.0),
                None,
            )),
        ];
        for filter in &image_filters {
            // Too short for 2x2: left untouched.
            let mut short = vec![9u8; 15];
            filter.apply(&mut short, 2, 2);
            assert_eq!(short, [9u8; 15], "{filter:?} wrote to a short buffer");
            // Overflowing dimensions and empty images.
            filter.apply(&mut short, usize::MAX, usize::MAX);
            filter.apply(&mut short, 0, 7);
            // Longer than needed: the excess is never touched.
            let mut long = vec![9u8; 2 * 2 * 4 + 5];
            filter.apply(&mut long, 2, 2);
            assert_eq!(&long[16..], [9u8; 5], "{filter:?} wrote past the image");
        }

        let half: crate::shader::ShaderRef = Arc::new(crate::shader::ColorShader::new(
            Color4f::new(0.0, 0.0, 0.0, 0.5),
        ));
        let mask_filters: Vec<MaskFilterRef> = vec![
            Arc::new(BlurMaskFilter::new(BlurStyle::Outer, 2.0)),
            Arc::new(BlurMaskFilter::new(BlurStyle::Outer, 0.0)),
            Arc::new(TableMaskFilter::gamma(2.0)),
            Arc::new(ShaderMaskFilter::new(half)),
        ];
        for filter in &mask_filters {
            let mut short = vec![9u8; 3];
            filter.apply_mask(&mut short, 2, 2);
            assert_eq!(short, [9u8; 3], "{filter:?} wrote to a short mask");
            filter.apply_mask(&mut short, usize::MAX, 2);
            let mut long = vec![9u8; 4 + 3];
            filter.apply_mask(&mut long, 2, 2);
            assert_eq!(&long[4..], [9u8; 3], "{filter:?} wrote past the mask");
        }
    }

    #[test]
    fn test_deserialize_merge_rejects_oversized_count() {
        // Regression: the input count was passed straight to
        // Vec::with_capacity (4 billion slots from a 5-byte input).
        let mut offset = 0;
        let bytes = [IMAGE_FILTER_KIND_MERGE, 0xFF, 0xFF, 0xFF, 0xFF];
        assert!(deserialize_image_filter(&bytes, &mut offset).is_none());
        let mut offset = 0;
        let bytes = [IMAGE_FILTER_KIND_MERGE, 3, 0, 0, 0, 0, 0];
        assert!(deserialize_image_filter(&bytes, &mut offset).is_none());
        // A well-formed merge of two absent inputs still decodes.
        let mut offset = 0;
        let bytes = [IMAGE_FILTER_KIND_MERGE, 2, 0, 0, 0, 0, 0];
        assert!(deserialize_image_filter(&bytes, &mut offset).is_some());
        assert_eq!(offset, bytes.len());
    }

    #[test]
    fn test_deserialize_image_filter_limits_nesting_depth() {
        // Hand-built bytes: `serialize` itself refuses such nesting.
        fn nested_bytes(levels: usize) -> Vec<u8> {
            let leaf = blur_none().serialize().unwrap();
            let mut bytes = leaf.clone();
            for _ in 0..levels {
                let mut outer = vec![IMAGE_FILTER_KIND_COMPOSE];
                outer.extend_from_slice(&u32::try_from(bytes.len()).unwrap().to_le_bytes());
                outer.extend_from_slice(&bytes);
                outer.extend_from_slice(&u32::try_from(leaf.len()).unwrap().to_le_bytes());
                outer.extend_from_slice(&leaf);
                bytes = outer;
            }
            bytes
        }
        let mut offset = 0;
        assert!(deserialize_image_filter(&nested_bytes(8), &mut offset).is_some());
        let mut offset = 0;
        assert!(
            deserialize_image_filter(&nested_bytes(MAX_DESERIALIZE_DEPTH), &mut offset).is_some()
        );
        let mut offset = 0;
        assert!(
            deserialize_image_filter(&nested_bytes(MAX_DESERIALIZE_DEPTH + 1), &mut offset)
                .is_none(),
            "nesting beyond the depth cap must be rejected"
        );
    }

    #[test]
    fn test_serialize_refuses_nesting_the_reader_rejects() {
        fn nested(levels: usize) -> ImageFilterRef {
            let mut filter = blur_none();
            for _ in 0..levels {
                filter = Arc::new(ComposeImageFilter::new(filter, blur_none()));
            }
            filter
        }
        // The deepest nesting the reader accepts is written and read back.
        let bytes = nested(MAX_DESERIALIZE_DEPTH).serialize().unwrap();
        let mut offset = 0;
        let restored = deserialize_image_filter(&bytes, &mut offset).unwrap();
        assert_eq!(restored.serialize().unwrap(), bytes);
        // One level more could not be read back, so it is not written.
        assert!(nested(MAX_DESERIALIZE_DEPTH + 1).serialize().is_none());
        assert!(nested(MAX_DESERIALIZE_DEPTH + 500).serialize().is_none());
        // The refusal leaves no state behind on this thread.
        assert!(nested(MAX_DESERIALIZE_DEPTH).serialize().is_some());
        // Every other kind of input slot is counted the same way.
        let mut chain: ImageFilterRef = blur_none();
        for i in 0..=MAX_DESERIALIZE_DEPTH {
            chain = match i % 4 {
                0 => Arc::new(OffsetImageFilter::new(1.0, 0.0, Some(chain))),
                1 => Arc::new(MorphologyImageFilter::dilate(1.0, 1.0, Some(chain))),
                2 => Arc::new(MergeImageFilter::new(vec![None, Some(chain)])),
                _ => Arc::new(BlendImageFilter::new(
                    crate::BlendMode::SrcOver,
                    None,
                    Some(chain),
                )),
            };
        }
        assert!(chain.serialize().is_none());
    }

    #[test]
    fn test_deserialize_filters_never_panic_on_truncation() {
        let half: crate::shader::ShaderRef = Arc::new(crate::shader::ColorShader::new(
            Color4f::new(0.0, 0.0, 0.0, 0.5),
        ));
        let masks: Vec<MaskFilterRef> = vec![
            Arc::new(BlurMaskFilter::new(BlurStyle::Solid, 2.0)),
            Arc::new(TableMaskFilter::gamma(2.0)),
            Arc::new(ShaderMaskFilter::new(half)),
        ];
        for mask in masks {
            let bytes = mask.serialize().unwrap();
            for cut in 0..bytes.len() {
                let mut offset = 0;
                assert!(
                    deserialize_mask_filter(&bytes[..cut], &mut offset).is_none(),
                    "{mask:?} truncated at {cut}"
                );
            }
            let mut offset = 0;
            assert!(deserialize_mask_filter(&bytes, &mut offset).is_some());
            assert_eq!(offset, bytes.len());
        }

        let color = ColorMatrixFilter::sepia().serialize().unwrap();
        for cut in 0..color.len() {
            let mut offset = 0;
            assert!(deserialize_color_filter(&color[..cut], &mut offset).is_none());
        }

        // A graph touching every nested-slot shape. No prefix may panic, and
        // a prefix shorter than the full encoding never decodes to the same
        // bytes.
        let graph: ImageFilterRef = Arc::new(ComposeImageFilter::new(
            Arc::new(MergeImageFilter::new(vec![
                Some(Arc::new(MorphologyImageFilter::erode(
                    1.0,
                    2.0,
                    Some(blur_none()),
                ))),
                None,
                Some(Arc::new(MatrixConvolutionImageFilter::new(
                    (2, 1),
                    vec![0.5, 0.5],
                    1.0,
                    0.0,
                    (0, 0),
                    TileMode::Repeat,
                    false,
                    Some(shift_right()),
                ))),
            ])),
            Arc::new(DisplacementMapImageFilter::new(
                ColorChannel::B,
                ColorChannel::A,
                2.0,
                blur_none(),
                Some(Arc::new(TileImageFilter::new(
                    Rect::new(0.0, 0.0, 1.0, 1.0),
                    Rect::new(0.0, 0.0, 2.0, 2.0),
                    None,
                ))),
            )),
        ));
        let bytes = graph.serialize().unwrap();
        for cut in 0..bytes.len() {
            let mut offset = 0;
            let partial = deserialize_image_filter(&bytes[..cut], &mut offset);
            assert!(
                partial.is_none(),
                "compose graph truncated at {cut} of {} must be rejected",
                bytes.len()
            );
        }
        let mut offset = 0;
        let restored = deserialize_image_filter(&bytes, &mut offset).expect("full graph decodes");
        assert_eq!(offset, bytes.len());
        assert_eq!(restored.serialize().as_deref(), Some(bytes.as_slice()));
    }

    #[test]
    fn test_color_matrix_saturation_uses_skia_luma_weights() {
        // SkColorMatrix::setSaturation: 0.213 / 0.715 / 0.072.
        let gray = ColorMatrixFilter::saturation(0.0);
        let r = gray.filter_color(Color4f::new(1.0, 0.0, 0.0, 1.0));
        let g = gray.filter_color(Color4f::new(0.0, 1.0, 0.0, 1.0));
        let b = gray.filter_color(Color4f::new(0.0, 0.0, 1.0, 1.0));
        assert!((r.r - 0.213).abs() < 1e-6 && (r.g - 0.213).abs() < 1e-6);
        assert!((g.b - 0.715).abs() < 1e-6);
        assert!((b.r - 0.072).abs() < 1e-6);
        // Saturation 1 is the identity.
        let same =
            ColorMatrixFilter::saturation(1.0).filter_color(Color4f::new(0.2, 0.4, 0.6, 1.0));
        assert!((same.r - 0.2).abs() < 1e-6 && (same.g - 0.4).abs() < 1e-6);
    }

    #[test]
    fn test_lighting_image_filter() {
        // Baseline model: rgb *= min(1 + 0.1 * surface_scale, 2) * light.
        let light = || LightType::Distant {
            direction: (0.0, 0.0, 1.0),
        };
        let mut pixels = vec![128u8; 2 * 4];
        LightingImageFilter::diffuse(light(), 1.0, 1.0, Color4f::new(1.0, 1.0, 1.0, 1.0), None)
            .apply(&mut pixels, 2, 1);
        // 128 * 1.1 = 140.8 -> 140; alpha is untouched.
        assert_eq!(pixels, [140, 140, 140, 128, 140, 140, 140, 128]);

        let mut pixels = vec![128u8; 4];
        LightingImageFilter::diffuse(light(), 1.0, 1.0, Color4f::new(1.0, 0.5, 0.0, 1.0), None)
            .apply(&mut pixels, 1, 1);
        // Green is halved by the light color (70.4 -> 70), blue removed.
        assert_eq!(pixels, [140, 70, 0, 128]);

        // The brightening factor saturates at 2x.
        let mut pixels = vec![100u8, 100, 100, 255];
        LightingImageFilter::diffuse(light(), 50.0, 1.0, Color4f::new(1.0, 1.0, 1.0, 1.0), None)
            .apply(&mut pixels, 1, 1);
        assert_eq!(pixels, [200, 200, 200, 255]);
    }
    #[test]
    fn test_matrix_convolution_kernel_area_is_capped() {
        let shifted = |filter: &MatrixConvolutionImageFilter| {
            let mut px: Vec<u8> = (0..32u8 * 4).collect();
            let before = px.clone();
            filter.apply(&mut px, 32, 1);
            px != before
        };
        // A kernel of exactly the cap applies (a 256x1 kernel whose only
        // non-zero tap reads the pixel to the right).
        let mut kernel = vec![0.0; MAX_CONVOLUTION_KERNEL_AREA];
        kernel[1] = 1.0;
        let at_cap = MatrixConvolutionImageFilter::new(
            (256, 1),
            kernel,
            1.0,
            0.0,
            (0, 0),
            TileMode::Clamp,
            true,
            None,
        );
        assert!(shifted(&at_cap));
        let bytes = at_cap.serialize().unwrap();
        let mut offset = 0;
        assert!(deserialize_image_filter(&bytes, &mut offset).is_some());

        // One tap more is a no-op, like every other invalid kernel, and is
        // refused by the reader.
        let mut kernel = vec![0.0; MAX_CONVOLUTION_KERNEL_AREA + 1];
        kernel[1] = 1.0;
        let over = MatrixConvolutionImageFilter::new(
            (257, 1),
            kernel,
            1.0,
            0.0,
            (0, 0),
            TileMode::Clamp,
            true,
            None,
        );
        assert!(!shifted(&over));
        let bytes = over.serialize().unwrap();
        let mut offset = 0;
        assert!(deserialize_image_filter(&bytes, &mut offset).is_none());

        // A large kernel costs nothing: 128x128 on 256x256 took over 30 s.
        let big = MatrixConvolutionImageFilter::new(
            (128, 128),
            vec![0.0001; 128 * 128],
            1.0,
            0.0,
            (0, 0),
            TileMode::Clamp,
            false,
            None,
        );
        let mut px = vec![128u8; 256 * 256 * 4];
        let start = std::time::Instant::now();
        big.apply(&mut px, 256, 256);
        assert!(px.iter().all(|&v| v == 128));
        assert!(start.elapsed() < std::time::Duration::from_secs(2));
        // Its input filter is still applied.
        let with_input = MatrixConvolutionImageFilter::new(
            (128, 128),
            vec![0.0001; 128 * 128],
            1.0,
            0.0,
            (0, 0),
            TileMode::Clamp,
            false,
            Some(Arc::new(OffsetImageFilter::new(1.0, 0.0, None))),
        );
        assert!(shifted(&with_input));
    }
}
