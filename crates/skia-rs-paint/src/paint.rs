//! Paint structure for drawing configuration.

use crate::blend::BlendMode;
use crate::filter::{ColorFilterRef, ImageFilterRef, MaskFilterRef};
use crate::shader::ShaderRef;
use skia_rs_core::cast::f32_to_u8_sat;
use skia_rs_core::{Color, Color4f, Scalar};
use skia_rs_path::PathEffectRef;

/// Convert a float color component in [0, 1] to a byte, rounding to
/// nearest (Skia's `SkColor4f::toSkColor` semantics — 0.5 maps to 128).
#[inline]
fn color_component_to_byte(v: Scalar) -> u8 {
    f32_to_u8_sat(v * 255.0)
}

/// Paint style (fill, stroke, or both).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[repr(u8)]
pub enum Style {
    /// Fill the shape.
    #[default]
    Fill = 0,
    /// Stroke the outline.
    Stroke,
    /// Both fill and stroke.
    StrokeAndFill,
}

/// Stroke cap style.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[repr(u8)]
pub enum StrokeCap {
    /// Flat cap.
    #[default]
    Butt = 0,
    /// Round cap.
    Round,
    /// Square cap (extends by half stroke width).
    Square,
}

/// Stroke join style.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[repr(u8)]
pub enum StrokeJoin {
    /// Miter join.
    #[default]
    Miter = 0,
    /// Round join.
    Round,
    /// Bevel join.
    Bevel,
}

/// Paint configuration for drawing operations.
#[derive(Debug, Clone)]
pub struct Paint {
    /// Fill color.
    color: Color4f,
    /// Shader for complex fills (gradients, images, etc.).
    shader: Option<ShaderRef>,
    /// Mask filter for blur, emboss, etc.
    mask_filter: Option<MaskFilterRef>,
    /// Color filter for color transformations.
    color_filter: Option<ColorFilterRef>,
    /// Image filter for effects like blur, drop shadow, etc.
    image_filter: Option<ImageFilterRef>,
    /// Path effect (dash, trim, corner, etc.).
    path_effect: Option<PathEffectRef>,
    /// Blend mode.
    blend_mode: BlendMode,
    /// Style (fill/stroke).
    style: Style,
    /// Stroke width.
    stroke_width: Scalar,
    /// Stroke miter limit.
    stroke_miter: Scalar,
    /// Stroke cap.
    stroke_cap: StrokeCap,
    /// Stroke join.
    stroke_join: StrokeJoin,
    /// Anti-aliasing enabled.
    anti_alias: bool,
    /// Dithering enabled.
    dither: bool,
}

impl Default for Paint {
    fn default() -> Self {
        Self {
            color: Color4f::new(0.0, 0.0, 0.0, 1.0),
            shader: None,
            mask_filter: None,
            color_filter: None,
            image_filter: None,
            path_effect: None,
            blend_mode: BlendMode::SrcOver,
            style: Style::Fill,
            // SkPaint.cpp: fWidth{0} — a zero stroke width means hairline.
            stroke_width: 0.0,
            stroke_miter: 4.0,
            stroke_cap: StrokeCap::Butt,
            stroke_join: StrokeJoin::Miter,
            // SkPaint defaults to no anti-aliasing.
            anti_alias: false,
            dither: false,
        }
    }
}

impl Paint {
    /// Create a new paint with default settings.
    #[inline]
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Get the color as Color4f.
    #[inline]
    #[must_use]
    pub const fn color(&self) -> Color4f {
        self.color
    }

    /// Get the color as 32-bit Color.
    ///
    /// Float components are rounded to the nearest byte (Skia's
    /// `SkColor4f::toSkColor` rounding), not truncated.
    #[inline]
    #[must_use]
    pub fn color32(&self) -> Color {
        Color::from_argb(
            color_component_to_byte(self.color.a),
            color_component_to_byte(self.color.r),
            color_component_to_byte(self.color.g),
            color_component_to_byte(self.color.b),
        )
    }

    /// Set the color from Color4f.
    #[inline]
    pub const fn set_color(&mut self, color: Color4f) -> &mut Self {
        self.color = color;
        self
    }

    /// Set the color from 32-bit Color.
    #[inline]
    pub fn set_color32(&mut self, color: Color) -> &mut Self {
        self.color = color.to_color4f();
        self
    }

    /// Set ARGB components.
    #[inline]
    pub fn set_argb(&mut self, a: u8, r: u8, g: u8, b: u8) -> &mut Self {
        self.set_color32(Color::from_argb(a, r, g, b))
    }

    /// Get the alpha value (0.0-1.0).
    #[inline]
    #[must_use]
    pub const fn alpha(&self) -> Scalar {
        self.color.a
    }

    /// Set the alpha value (0.0-1.0).
    #[inline]
    pub const fn set_alpha(&mut self, alpha: Scalar) -> &mut Self {
        self.color.a = alpha;
        self
    }

    /// Get the blend mode.
    #[inline]
    #[must_use]
    pub const fn blend_mode(&self) -> BlendMode {
        self.blend_mode
    }

    /// Set the blend mode.
    #[inline]
    pub const fn set_blend_mode(&mut self, mode: BlendMode) -> &mut Self {
        self.blend_mode = mode;
        self
    }

    /// Get the style.
    #[inline]
    #[must_use]
    pub const fn style(&self) -> Style {
        self.style
    }

    /// Set the style.
    #[inline]
    pub const fn set_style(&mut self, style: Style) -> &mut Self {
        self.style = style;
        self
    }

    /// Get the stroke width.
    #[inline]
    #[must_use]
    pub const fn stroke_width(&self) -> Scalar {
        self.stroke_width
    }

    /// Set the stroke width.
    ///
    /// Like `SkPaint::setStrokeWidth`, a negative (or NaN) width is ignored
    /// and leaves the current width unchanged.
    #[inline]
    pub const fn set_stroke_width(&mut self, width: Scalar) -> &mut Self {
        if width >= 0.0 {
            self.stroke_width = width;
        }
        self
    }

    /// Get the stroke miter limit.
    #[inline]
    #[must_use]
    pub const fn stroke_miter(&self) -> Scalar {
        self.stroke_miter
    }

    /// Set the stroke miter limit.
    ///
    /// Like `SkPaint::setStrokeMiter`, a negative (or NaN) limit is ignored
    /// and leaves the current limit unchanged.
    #[inline]
    pub const fn set_stroke_miter(&mut self, miter: Scalar) -> &mut Self {
        if miter >= 0.0 {
            self.stroke_miter = miter;
        }
        self
    }

    /// Get the stroke cap.
    #[inline]
    #[must_use]
    pub const fn stroke_cap(&self) -> StrokeCap {
        self.stroke_cap
    }

    /// Set the stroke cap.
    #[inline]
    pub const fn set_stroke_cap(&mut self, cap: StrokeCap) -> &mut Self {
        self.stroke_cap = cap;
        self
    }

    /// Get the stroke join.
    #[inline]
    #[must_use]
    pub const fn stroke_join(&self) -> StrokeJoin {
        self.stroke_join
    }

    /// Set the stroke join.
    #[inline]
    pub const fn set_stroke_join(&mut self, join: StrokeJoin) -> &mut Self {
        self.stroke_join = join;
        self
    }

    /// Get the shader.
    #[inline]
    #[must_use]
    pub fn shader(&self) -> Option<&ShaderRef> {
        self.shader.as_ref()
    }

    /// Set the shader.
    #[inline]
    pub fn set_shader(&mut self, shader: Option<ShaderRef>) -> &mut Self {
        self.shader = shader;
        self
    }

    /// Check if the paint has a shader.
    #[inline]
    #[must_use]
    pub fn has_shader(&self) -> bool {
        self.shader.is_some()
    }

    /// Get the mask filter.
    #[inline]
    #[must_use]
    pub fn mask_filter(&self) -> Option<&MaskFilterRef> {
        self.mask_filter.as_ref()
    }

    /// Set the mask filter.
    #[inline]
    pub fn set_mask_filter(&mut self, filter: Option<MaskFilterRef>) -> &mut Self {
        self.mask_filter = filter;
        self
    }

    /// Check if the paint has a mask filter.
    #[inline]
    #[must_use]
    pub fn has_mask_filter(&self) -> bool {
        self.mask_filter.is_some()
    }

    /// Get the color filter.
    #[inline]
    #[must_use]
    pub fn color_filter(&self) -> Option<&ColorFilterRef> {
        self.color_filter.as_ref()
    }

    /// Set the color filter.
    #[inline]
    pub fn set_color_filter(&mut self, filter: Option<ColorFilterRef>) -> &mut Self {
        self.color_filter = filter;
        self
    }

    /// Check if the paint has a color filter.
    #[inline]
    #[must_use]
    pub fn has_color_filter(&self) -> bool {
        self.color_filter.is_some()
    }

    /// Get the image filter.
    #[inline]
    #[must_use]
    pub fn image_filter(&self) -> Option<&ImageFilterRef> {
        self.image_filter.as_ref()
    }

    /// Set the image filter.
    #[inline]
    pub fn set_image_filter(&mut self, filter: Option<ImageFilterRef>) -> &mut Self {
        self.image_filter = filter;
        self
    }

    /// Check if the paint has an image filter.
    #[inline]
    #[must_use]
    pub fn has_image_filter(&self) -> bool {
        self.image_filter.is_some()
    }

    /// Get the path effect.
    #[inline]
    #[must_use]
    pub fn path_effect(&self) -> Option<&PathEffectRef> {
        self.path_effect.as_ref()
    }

    /// Set the path effect.
    #[inline]
    pub fn set_path_effect(&mut self, effect: Option<PathEffectRef>) -> &mut Self {
        self.path_effect = effect;
        self
    }

    /// Check if the paint has a path effect.
    #[inline]
    #[must_use]
    pub fn has_path_effect(&self) -> bool {
        self.path_effect.is_some()
    }

    /// Check if anti-aliasing is enabled.
    #[inline]
    #[must_use]
    pub const fn is_anti_alias(&self) -> bool {
        self.anti_alias
    }

    /// Set anti-aliasing.
    #[inline]
    pub const fn set_anti_alias(&mut self, aa: bool) -> &mut Self {
        self.anti_alias = aa;
        self
    }

    /// Check if dithering is enabled.
    #[inline]
    #[must_use]
    pub const fn is_dither(&self) -> bool {
        self.dither
    }

    /// Set dithering.
    #[inline]
    pub const fn set_dither(&mut self, dither: bool) -> &mut Self {
        self.dither = dither;
        self
    }

    /// Alias for `is_anti_alias` (Skia compatibility).
    #[inline]
    #[must_use]
    pub const fn anti_alias(&self) -> bool {
        self.anti_alias
    }

    // =========================================================================
    // Serialization
    // =========================================================================

    /// Serialize the paint to bytes.
    ///
    /// Format:
    /// - 4 bytes: RGBA color (each component 0-255)
    /// - 1 byte: blend mode
    /// - 1 byte: style
    /// - 4 bytes: stroke width (f32 little-endian)
    /// - 4 bytes: stroke miter (f32 little-endian)
    /// - 1 byte: stroke cap
    /// - 1 byte: stroke join
    /// - 1 byte: flags (bit 0: `anti_alias`, bit 1: dither)
    /// - \[optional trailing sections for shader, `mask_filter`, `color_filter`, `image_filter`\]
    ///
    /// Each optional section is: \[1 byte present flag\] \[4 bytes length\] \[data\].
    /// If a shader/filter does not support serialization (e.g., runtime shaders), the
    /// present flag is 0 and that field is omitted from deserialization.
    #[must_use]
    pub fn serialize(&self) -> Vec<u8> {
        let mut data = Vec::with_capacity(17);

        // Color (4 bytes, rounded to nearest)
        data.push(color_component_to_byte(self.color.r));
        data.push(color_component_to_byte(self.color.g));
        data.push(color_component_to_byte(self.color.b));
        data.push(color_component_to_byte(self.color.a));

        // Blend mode (1 byte)
        data.push(self.blend_mode as u8);

        // Style (1 byte)
        data.push(self.style as u8);

        // Stroke width (4 bytes)
        data.extend_from_slice(&self.stroke_width.to_le_bytes());

        // Stroke miter (4 bytes)
        data.extend_from_slice(&self.stroke_miter.to_le_bytes());

        // Stroke cap (1 byte)
        data.push(self.stroke_cap as u8);

        // Stroke join (1 byte)
        data.push(self.stroke_join as u8);

        // Flags (1 byte)
        let mut flags = 0u8;
        if self.anti_alias {
            flags |= 0x01;
        }
        if self.dither {
            flags |= 0x02;
        }
        data.push(flags);

        // Shader section
        // A section whose length does not fit the u32 prefix is absent.
        match self
            .shader
            .as_ref()
            .and_then(|s| s.serialize())
            .and_then(|d| Some((u32::try_from(d.len()).ok()?, d)))
        {
            Some((len, shader_data)) => {
                data.push(1); // present
                data.extend_from_slice(&len.to_le_bytes());
                data.extend_from_slice(&shader_data);
            }
            None => data.push(0), // absent
        }

        // MaskFilter section
        // A section whose length does not fit the u32 prefix is absent.
        match self
            .mask_filter
            .as_ref()
            .and_then(|f| f.serialize())
            .and_then(|d| Some((u32::try_from(d.len()).ok()?, d)))
        {
            Some((len, filter_data)) => {
                data.push(1);
                data.extend_from_slice(&len.to_le_bytes());
                data.extend_from_slice(&filter_data);
            }
            None => data.push(0),
        }

        // ColorFilter section
        // A section whose length does not fit the u32 prefix is absent.
        match self
            .color_filter
            .as_ref()
            .and_then(|f| f.serialize())
            .and_then(|d| Some((u32::try_from(d.len()).ok()?, d)))
        {
            Some((len, filter_data)) => {
                data.push(1);
                data.extend_from_slice(&len.to_le_bytes());
                data.extend_from_slice(&filter_data);
            }
            None => data.push(0),
        }

        // ImageFilter section
        // A section whose length does not fit the u32 prefix is absent.
        match self
            .image_filter
            .as_ref()
            .and_then(|f| f.serialize())
            .and_then(|d| Some((u32::try_from(d.len()).ok()?, d)))
        {
            Some((len, filter_data)) => {
                data.push(1);
                data.extend_from_slice(&len.to_le_bytes());
                data.extend_from_slice(&filter_data);
            }
            None => data.push(0),
        }

        data
    }

    /// Read an optional length-prefixed byte section at `*offset`, advancing
    /// `*offset` past it.
    ///
    /// Returns `Ok(None)` if the section is absent (present-flag is 0 or
    /// there is no more data), `Ok(Some(bytes))` if present and well formed,
    /// and `Err(())` if the data is truncated/malformed.
    fn read_optional_section<'a>(
        data: &'a [u8],
        offset: &mut usize,
    ) -> Result<Option<&'a [u8]>, ()> {
        if *offset >= data.len() {
            return Ok(None);
        }
        // 0 is absent and 1 present; any other flag is malformed (reading
        // on would misalign every later section).
        let present = match data[*offset] {
            0 => false,
            1 => true,
            _ => return Err(()),
        };
        *offset += 1;
        if !present {
            return Ok(None);
        }
        if !crate::shader::has_bytes(data, *offset, 4) {
            return Err(());
        }
        let len = u32::from_le_bytes([
            data[*offset],
            data[*offset + 1],
            data[*offset + 2],
            data[*offset + 3],
        ]) as usize;
        *offset += 4;
        if !crate::shader::has_bytes(data, *offset, len) {
            return Err(());
        }
        let bytes = &data[*offset..*offset + len];
        *offset += len;
        Ok(Some(bytes))
    }

    /// Deserialize a paint from bytes.
    ///
    /// Returns `None` if the data is invalid or too short. That includes a
    /// negative or NaN stroke width / miter limit (values the setters never
    /// store) and any shader or filter section that is marked present but
    /// cannot be decoded — a malformed effect is an error, not a silently
    /// dropped effect.
    ///
    /// Shaders and filters are deserialized from optional trailing sections.
    /// Runtime shaders/filters (SkSL-based) do not serialize and will be `None`
    /// after deserialization.
    #[must_use]
    pub fn deserialize(data: &[u8]) -> Option<Self> {
        if data.len() < 17 {
            return None;
        }

        let mut offset = 0;

        // Color
        let r = f32::from(data[offset]) / 255.0;
        let g = f32::from(data[offset + 1]) / 255.0;
        let b = f32::from(data[offset + 2]) / 255.0;
        let a = f32::from(data[offset + 3]) / 255.0;
        let color = Color4f::new(r, g, b, a);
        offset += 4;

        // Blend mode
        let blend_mode = BlendMode::from_u8(data[offset])?;
        offset += 1;

        // Style
        let style = match data[offset] {
            0 => Style::Fill,
            1 => Style::Stroke,
            2 => Style::StrokeAndFill,
            _ => return None,
        };
        offset += 1;

        // Stroke width
        let stroke_width = f32::from_le_bytes([
            data[offset],
            data[offset + 1],
            data[offset + 2],
            data[offset + 3],
        ]);
        offset += 4;

        // Stroke miter
        let stroke_miter = f32::from_le_bytes([
            data[offset],
            data[offset + 1],
            data[offset + 2],
            data[offset + 3],
        ]);
        offset += 4;

        // The setters never store a negative or NaN width / miter limit.
        if stroke_width.is_nan()
            || stroke_width < 0.0
            || stroke_miter.is_nan()
            || stroke_miter < 0.0
        {
            return None;
        }

        // Stroke cap
        let stroke_cap = match data[offset] {
            0 => StrokeCap::Butt,
            1 => StrokeCap::Round,
            2 => StrokeCap::Square,
            _ => return None,
        };
        offset += 1;

        // Stroke join
        let stroke_join = match data[offset] {
            0 => StrokeJoin::Miter,
            1 => StrokeJoin::Round,
            2 => StrokeJoin::Bevel,
            _ => return None,
        };
        offset += 1;

        // Flags
        let flags = data[offset];
        let anti_alias = (flags & 0x01) != 0;
        let dither = (flags & 0x02) != 0;
        offset += 1;

        // Optional trailing sections (shader, mask_filter, color_filter,
        // image_filter). A section that is present must decode.
        let shader = match Self::read_optional_section(data, &mut offset).ok()? {
            Some(bytes) => Some(crate::shader::deserialize_shader(bytes, &mut 0)?),
            None => None,
        };

        let mask_filter = match Self::read_optional_section(data, &mut offset).ok()? {
            Some(bytes) => Some(crate::filter::deserialize_mask_filter(bytes, &mut 0)?),
            None => None,
        };

        let color_filter = match Self::read_optional_section(data, &mut offset).ok()? {
            Some(bytes) => Some(crate::filter::deserialize_color_filter(bytes, &mut 0)?),
            None => None,
        };

        let image_filter = match Self::read_optional_section(data, &mut offset).ok()? {
            Some(bytes) => Some(crate::filter::deserialize_image_filter(bytes, &mut 0)?),
            None => None,
        };

        Some(Self {
            color,
            shader,
            mask_filter,
            color_filter,
            image_filter,
            path_effect: None,
            blend_mode,
            style,
            stroke_width,
            stroke_miter,
            stroke_cap,
            stroke_join,
            anti_alias,
            dither,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[allow(
        clippy::float_cmp,
        reason = "exact default value check (hairline stroke width is exactly 0.0), not a computed comparison"
    )]
    fn test_paint_defaults_match_skpaint() {
        // SkPaint.cpp: fWidth{0} (hairline) and fAntiAlias false by default.
        let paint = Paint::new();
        assert_eq!(
            paint.stroke_width(),
            0.0,
            "default stroke width is hairline (0)"
        );
        assert!(!paint.is_anti_alias(), "anti-aliasing is off by default");
    }

    #[test]
    fn test_color32_rounds_float_components() {
        // Float->byte conversion must round to nearest, not truncate:
        // 0.5 * 255 = 127.5 -> 128.
        let mut paint = Paint::new();
        paint.set_color(Color4f::new(0.5, 0.5, 0.5, 0.5));
        let c = paint.color32();
        assert_eq!(c.red(), 128, "r was {}", c.red());
        assert_eq!(c.green(), 128);
        assert_eq!(c.blue(), 128);
        assert_eq!(c.alpha(), 128);
    }

    #[test]
    fn test_serialize_rounds_color_bytes() {
        let mut paint = Paint::new();
        paint.set_color(Color4f::new(0.5, 0.5, 0.5, 0.5));
        let data = paint.serialize();
        // First four bytes are RGBA.
        assert_eq!(&data[0..4], &[128, 128, 128, 128]);
    }

    #[test]
    fn test_paint_serialization() {
        let mut paint = Paint::new();
        paint
            .set_color(Color4f::new(1.0, 0.5, 0.25, 0.75))
            .set_blend_mode(BlendMode::Multiply)
            .set_style(Style::Stroke)
            .set_stroke_width(2.5)
            .set_stroke_miter(8.0)
            .set_stroke_cap(StrokeCap::Round)
            .set_stroke_join(StrokeJoin::Bevel)
            .set_anti_alias(false)
            .set_dither(true);

        let serialized = paint.serialize();
        let deserialized = Paint::deserialize(&serialized).unwrap();

        // Check round-trip
        assert!((deserialized.color().r - paint.color().r).abs() < 0.01);
        assert!((deserialized.color().g - paint.color().g).abs() < 0.01);
        assert!((deserialized.color().b - paint.color().b).abs() < 0.01);
        assert!((deserialized.color().a - paint.color().a).abs() < 0.01);
        assert_eq!(deserialized.blend_mode(), paint.blend_mode());
        assert_eq!(deserialized.style(), paint.style());
        assert!((deserialized.stroke_width() - paint.stroke_width()).abs() < 0.001);
        assert!((deserialized.stroke_miter() - paint.stroke_miter()).abs() < 0.001);
        assert_eq!(deserialized.stroke_cap(), paint.stroke_cap());
        assert_eq!(deserialized.stroke_join(), paint.stroke_join());
        assert_eq!(deserialized.is_anti_alias(), paint.is_anti_alias());
        assert_eq!(deserialized.is_dither(), paint.is_dither());
    }

    #[test]
    fn test_paint_deserialize_invalid() {
        // Too short
        assert!(Paint::deserialize(&[0; 10]).is_none());

        // Invalid blend mode
        let mut data = Paint::new().serialize();
        data[4] = 255;
        assert!(Paint::deserialize(&data).is_none());
    }

    #[test]
    fn test_paint_mask_filter() {
        use crate::filter::{BlurMaskFilter, BlurStyle};
        use std::sync::Arc;

        let mut paint = Paint::new();
        assert!(paint.mask_filter().is_none());
        assert!(!paint.has_mask_filter());

        let filter: MaskFilterRef = Arc::new(BlurMaskFilter::new(BlurStyle::Normal, 5.0));
        paint.set_mask_filter(Some(filter));
        assert!(paint.mask_filter().is_some());
        assert!(paint.has_mask_filter());

        paint.set_mask_filter(None);
        assert!(paint.mask_filter().is_none());
        assert!(!paint.has_mask_filter());
    }

    #[test]
    fn test_paint_color_filter() {
        use crate::filter::ColorMatrixFilter;
        use std::sync::Arc;

        let mut paint = Paint::new();
        assert!(paint.color_filter().is_none());
        assert!(!paint.has_color_filter());

        let filter: ColorFilterRef = Arc::new(ColorMatrixFilter::identity());
        paint.set_color_filter(Some(filter));
        assert!(paint.color_filter().is_some());
        assert!(paint.has_color_filter());

        paint.set_color_filter(None);
        assert!(paint.color_filter().is_none());
        assert!(!paint.has_color_filter());
    }

    #[test]
    fn test_paint_image_filter() {
        use crate::filter::BlurImageFilter;
        use crate::shader::TileMode;
        use std::sync::Arc;

        let mut paint = Paint::new();
        assert!(paint.image_filter().is_none());
        assert!(!paint.has_image_filter());

        let filter: ImageFilterRef = Arc::new(BlurImageFilter::new(5.0, 5.0, TileMode::Clamp));
        paint.set_image_filter(Some(filter));
        assert!(paint.image_filter().is_some());
        assert!(paint.has_image_filter());

        paint.set_image_filter(None);
        assert!(paint.image_filter().is_none());
        assert!(!paint.has_image_filter());
    }

    #[test]
    fn test_paint_serialize_preserves_color_shader() {
        use crate::shader::ColorShader;
        use std::sync::Arc;

        let mut paint = Paint::new();
        paint.set_shader(Some(Arc::new(ColorShader::new(Color4f::new(
            0.5, 0.25, 0.75, 1.0,
        )))));

        let bytes = paint.serialize();
        let restored = Paint::deserialize(&bytes).unwrap();

        assert!(restored.shader().is_some());
        // Verify by sampling - should be the color we set
        let c = restored.shader().unwrap().sample(0.0, 0.0);
        assert!((c.r - 0.5).abs() < 1e-3);
        assert!((c.g - 0.25).abs() < 1e-3);
        assert!((c.b - 0.75).abs() < 1e-3);
        assert!((c.a - 1.0).abs() < 1e-3);
    }

    #[test]
    fn test_paint_serialize_preserves_linear_gradient() {
        use crate::shader::{LinearGradient, TileMode};
        use skia_rs_core::Point;
        use std::sync::Arc;

        let mut paint = Paint::new();
        let gradient = LinearGradient::new(
            Point::new(0.0, 0.0),
            Point::new(100.0, 0.0),
            vec![
                Color4f::new(1.0, 0.0, 0.0, 1.0),
                Color4f::new(0.0, 0.0, 1.0, 1.0),
            ],
            None,
            TileMode::Clamp,
        );
        paint.set_shader(Some(Arc::new(gradient)));

        let bytes = paint.serialize();
        let restored = Paint::deserialize(&bytes).unwrap();

        assert!(restored.shader().is_some());
        // Sample at start and end to verify gradient
        let c_start = restored.shader().unwrap().sample(0.0, 0.0);
        assert!((c_start.r - 1.0).abs() < 1e-3);
        assert!((c_start.b - 0.0).abs() < 1e-3);

        let c_end = restored.shader().unwrap().sample(100.0, 0.0);
        assert!((c_end.r - 0.0).abs() < 1e-3);
        assert!((c_end.b - 1.0).abs() < 1e-3);
    }

    #[test]
    fn test_paint_serialize_no_shader_backward_compat() {
        // A Paint without a shader should still round-trip
        let paint = Paint::new();
        let bytes = paint.serialize();
        let restored = Paint::deserialize(&bytes).unwrap();
        assert!(restored.shader().is_none());
    }

    #[test]
    fn test_paint_serialize_old_format_still_deserializes() {
        // Old format (17 bytes) should deserialize correctly
        let mut paint = Paint::new();
        paint.set_color(Color4f::new(0.8, 0.6, 0.4, 1.0));

        let bytes = paint.serialize();
        // Take only the first 17 bytes (original format)
        let old_bytes = &bytes[0..17];
        let restored = Paint::deserialize(old_bytes).unwrap();

        // Should deserialize but shader will be None
        assert!(restored.shader().is_none());
        assert!((restored.color().r - 0.8).abs() < 0.01);
        assert!((restored.color().g - 0.6).abs() < 0.01);
        assert!((restored.color().b - 0.4).abs() < 0.01);
    }

    #[test]
    fn test_paint_serialize_preserves_mask_filter() {
        use crate::filter::{BlurMaskFilter, BlurStyle};
        use std::sync::Arc;

        let mut paint = Paint::new();
        paint.set_mask_filter(Some(Arc::new(BlurMaskFilter::new(BlurStyle::Normal, 4.5))));
        let bytes = paint.serialize();
        let restored = Paint::deserialize(&bytes).unwrap();
        assert!(restored.mask_filter().is_some());
        assert_eq!(restored.mask_filter().unwrap().blur_radius(), Some(4.5));
    }

    #[test]
    fn test_paint_serialize_preserves_color_filter() {
        use crate::filter::ColorMatrixFilter;
        use std::sync::Arc;

        let mut paint = Paint::new();
        let matrix = ColorMatrixFilter::identity();
        paint.set_color_filter(Some(Arc::new(matrix)));
        let bytes = paint.serialize();
        let restored = Paint::deserialize(&bytes).unwrap();
        assert!(restored.color_filter().is_some());
    }

    #[test]
    fn test_paint_serialize_preserves_image_filter() {
        use crate::filter::BlurImageFilter;
        use std::sync::Arc;

        let mut paint = Paint::new();
        let filter = BlurImageFilter::new(3.0, 3.0, crate::shader::TileMode::Clamp);
        paint.set_image_filter(Some(Arc::new(filter)));
        let bytes = paint.serialize();
        let restored = Paint::deserialize(&bytes).unwrap();
        assert!(restored.image_filter().is_some());
    }

    #[test]
    fn test_paint_serialize_all_effects_round_trip() {
        use crate::filter::{BlurImageFilter, BlurMaskFilter, BlurStyle, ColorMatrixFilter};
        use crate::shader::ColorShader;
        use std::sync::Arc;

        let mut paint = Paint::new();
        paint.set_shader(Some(Arc::new(ColorShader::new(Color4f::new(
            0.1, 0.2, 0.3, 1.0,
        )))));
        paint.set_mask_filter(Some(Arc::new(BlurMaskFilter::new(BlurStyle::Normal, 2.0))));
        paint.set_color_filter(Some(Arc::new(ColorMatrixFilter::identity())));
        paint.set_image_filter(Some(Arc::new(BlurImageFilter::new(
            1.5,
            1.5,
            crate::shader::TileMode::Clamp,
        ))));

        let bytes = paint.serialize();
        let restored = Paint::deserialize(&bytes).unwrap();
        assert!(restored.shader().is_some());
        assert!(restored.mask_filter().is_some());
        assert!(restored.color_filter().is_some());
        assert!(restored.image_filter().is_some());
    }

    #[test]
    fn test_paint_serialize_all_blend_modes() {
        use crate::blend::BlendMode;
        for i in 0..29u8 {
            if let Some(mode) = BlendMode::from_u8(i) {
                let mut paint = Paint::new();
                paint.set_blend_mode(mode);
                let bytes = paint.serialize();
                let restored = Paint::deserialize(&bytes).unwrap();
                assert_eq!(
                    restored.blend_mode(),
                    mode,
                    "round-trip failed for {mode:?}"
                );
            }
        }
    }

    #[test]
    #[allow(
        clippy::float_cmp,
        reason = "exact byte round-trip check for serialize/deserialize, not a computed comparison"
    )]
    fn test_paint_serialize_extreme_stroke_widths() {
        let mut paint = Paint::new();
        for w in &[0.0, 0.001, 100.0, 10_000.0, f32::MIN_POSITIVE, f32::EPSILON] {
            paint.set_stroke_width(*w);
            let bytes = paint.serialize();
            let restored = Paint::deserialize(&bytes).unwrap();
            assert_eq!(
                restored.stroke_width(),
                *w,
                "stroke width {w} failed round-trip"
            );
        }
    }

    /// A paint carrying every serializable effect, including an image
    /// shader with pixels and a nested image-filter graph.
    fn paint_with_all_effects() -> Paint {
        use crate::filter::{
            BlurImageFilter, BlurMaskFilter, BlurStyle, ColorFilterImageFilter, ColorMatrixFilter,
            ComposeImageFilter, MergeImageFilter, OffsetImageFilter,
        };
        use crate::shader::{ImageShader, SamplingOptions, TileMode};
        use skia_rs_core::color::{AlphaType, ColorType};
        use skia_rs_core::pixel::ImageInfo;
        use std::sync::Arc;

        let info = ImageInfo::new(2, 1, ColorType::Rgba8888, AlphaType::Premul).unwrap();
        let shader = ImageShader::with_pixels(
            Arc::new(vec![255u8, 0, 0, 255, 0, 255, 0, 255]),
            info,
            TileMode::Repeat,
            TileMode::Clamp,
            SamplingOptions::NEAREST,
        );
        let blur: ImageFilterRef = Arc::new(BlurImageFilter::new(1.5, 1.5, TileMode::Clamp));
        let tint: ImageFilterRef = Arc::new(ColorFilterImageFilter::new(
            Arc::new(ColorMatrixFilter::invert()),
            None,
        ));
        let offset: ImageFilterRef = Arc::new(OffsetImageFilter::new(1.0, 2.0, Some(blur)));
        let merge: ImageFilterRef = Arc::new(MergeImageFilter::new(vec![Some(tint), None]));

        let mut paint = Paint::new();
        paint.set_shader(Some(Arc::new(shader)));
        paint.set_mask_filter(Some(Arc::new(BlurMaskFilter::new(BlurStyle::Normal, 2.0))));
        paint.set_color_filter(Some(Arc::new(ColorMatrixFilter::identity())));
        paint.set_image_filter(Some(Arc::new(ComposeImageFilter::new(offset, merge))));
        paint
    }

    #[test]
    fn test_paint_deserialize_truncated_buffer_is_safe() {
        // Every prefix of a paint with shader + filters must be handled
        // without panicking. A prefix decodes only when it ends exactly on a
        // section boundary (the fixed header, or after a complete section —
        // later sections then read as absent); a prefix that cuts into a
        // section announced as present must be rejected.
        let bytes = paint_with_all_effects().serialize();
        let mut boundaries = vec![17usize];
        let mut pos = 17;
        for _ in 0..4 {
            assert_eq!(bytes[pos], 1, "every section is present");
            let len = u32::from_le_bytes(bytes[pos + 1..pos + 5].try_into().unwrap());
            pos += 5 + usize::try_from(len).unwrap();
            boundaries.push(pos);
        }
        assert_eq!(pos, bytes.len(), "sections cover the whole buffer");

        for cutoff in 0..=bytes.len() {
            let restored = Paint::deserialize(&bytes[..cutoff]);
            assert_eq!(
                restored.is_some(),
                boundaries.contains(&cutoff),
                "prefix {cutoff} of {}",
                bytes.len()
            );
        }
    }

    #[test]
    fn test_paint_deserialize_truncated_image_shader_header() {
        // Regression: an image shader whose ImageInfo header was cut after
        // 6..=9 bytes indexed past the end of the section and panicked.
        let mut bytes = Paint::new().serialize();
        bytes.truncate(17);
        let mut shader = vec![crate::shader::SHADER_KIND_IMAGE];
        shader.extend_from_slice(&[0u8; 16]); // bounds
        shader.extend_from_slice(&[0, 0, 0, 0]); // tile modes + sampling
        shader.push(0); // no local matrix
        shader.push(1); // image present
        for header_len in 0..10 {
            let mut section = shader.clone();
            section.extend(std::iter::repeat_n(1u8, header_len));
            let mut data = bytes.clone();
            data.push(1);
            data.extend_from_slice(&u32::try_from(section.len()).unwrap().to_le_bytes());
            data.extend_from_slice(&section);
            assert!(
                Paint::deserialize(&data).is_none(),
                "{header_len}-byte image header must be rejected"
            );
        }
    }

    #[test]
    fn test_paint_deserialize_rejects_undecodable_present_section() {
        // A section flagged present whose payload is not a known shader used
        // to yield `Some(paint)` with the shader silently dropped.
        let mut data = Paint::new().serialize();
        data.truncate(17);
        data.push(1);
        data.extend_from_slice(&1u32.to_le_bytes());
        data.push(0xEE); // unknown shader kind
        assert!(Paint::deserialize(&data).is_none());
    }

    #[test]
    fn test_paint_deserialize_rejects_huge_section_length() {
        // Length prefix far beyond the data (and, on 32-bit targets, enough
        // to overflow `offset + len`).
        let mut data = Paint::new().serialize();
        data.truncate(17);
        data.push(1);
        data.extend_from_slice(&u32::MAX.to_le_bytes());
        data.extend_from_slice(&[0u8; 8]);
        assert!(Paint::deserialize(&data).is_none());
    }

    #[test]
    fn test_paint_deserialize_rejects_invalid_stroke_values() {
        for bad in [-5.0_f32, f32::NAN, f32::NEG_INFINITY] {
            let mut data = Paint::new().serialize();
            data[6..10].copy_from_slice(&bad.to_le_bytes());
            assert!(
                Paint::deserialize(&data).is_none(),
                "stroke width {bad} must be rejected"
            );
            let mut data = Paint::new().serialize();
            data[10..14].copy_from_slice(&bad.to_le_bytes());
            assert!(
                Paint::deserialize(&data).is_none(),
                "stroke miter {bad} must be rejected"
            );
        }
    }

    #[test]
    #[allow(
        clippy::float_cmp,
        reason = "setters store the value verbatim or not at all; exact comparison is the point"
    )]
    fn test_paint_stroke_setters_ignore_negative_and_nan() {
        // SkPaint::setStrokeWidth / setStrokeMiter ignore invalid values.
        let mut paint = Paint::new();
        paint.set_stroke_width(3.0).set_stroke_miter(7.0);
        paint.set_stroke_width(-1.0).set_stroke_miter(-1.0);
        assert_eq!(paint.stroke_width(), 3.0);
        assert_eq!(paint.stroke_miter(), 7.0);
        paint.set_stroke_width(f32::NAN).set_stroke_miter(f32::NAN);
        assert_eq!(paint.stroke_width(), 3.0);
        assert_eq!(paint.stroke_miter(), 7.0);
        paint.set_stroke_width(0.0);
        assert_eq!(paint.stroke_width(), 0.0);
    }

    #[test]
    fn test_paint_deserialize_trailing_garbage_is_ignored() {
        // Bytes after the four effect sections are not part of the format
        // and are left unread: the paint still decodes, unchanged.
        let mut paint = Paint::new();
        paint
            .set_stroke_width(2.5)
            .set_blend_mode(BlendMode::Screen);
        let mut bytes = paint.serialize();
        bytes.extend_from_slice(&[0xde, 0xad, 0xbe, 0xef]);
        let restored = Paint::deserialize(&bytes).expect("trailing bytes are ignored");
        assert_eq!(restored.blend_mode(), BlendMode::Screen);
        assert!((restored.stroke_width() - 2.5).abs() < f32::EPSILON);
        assert!(restored.shader().is_none() && restored.image_filter().is_none());
    }

    #[test]
    fn test_paint_serialize_round_trips_every_image_filter_kind() {
        use crate::filter::{
            ArithmeticImageFilter, BlendImageFilter, BlurImageFilter, ColorChannel,
            ColorFilterImageFilter, ColorMatrixFilter, DisplacementMapImageFilter, LightType,
            LightingImageFilter, MatrixConvolutionImageFilter, TileImageFilter,
        };
        use crate::shader::TileMode;
        use skia_rs_core::Rect;
        use std::sync::Arc;

        // These kinds serialized fine but had no deserialization arm, so the
        // filter vanished on a round trip.
        let blur =
            || -> ImageFilterRef { Arc::new(BlurImageFilter::new(1.0, 2.0, TileMode::Decal)) };
        let filters: Vec<ImageFilterRef> = vec![
            Arc::new(ColorFilterImageFilter::new(
                Arc::new(ColorMatrixFilter::sepia()),
                Some(blur()),
            )),
            Arc::new(DisplacementMapImageFilter::new(
                ColorChannel::G,
                ColorChannel::A,
                12.5,
                blur(),
                Some(blur()),
            )),
            Arc::new(LightingImageFilter::diffuse(
                LightType::Distant {
                    direction: (0.0, 0.5, 1.0),
                },
                2.0,
                0.75,
                Color4f::new(1.0, 0.5, 0.25, 1.0),
                Some(blur()),
            )),
            Arc::new(LightingImageFilter::specular(
                LightType::Spot {
                    location: (1.0, 2.0, 3.0),
                    target: (4.0, 5.0, 6.0),
                    specular_exponent: 2.0,
                    cutoff_angle: 30.0,
                },
                1.0,
                0.5,
                8.0,
                Color4f::new(1.0, 1.0, 1.0, 1.0),
                None,
            )),
            Arc::new(LightingImageFilter::diffuse(
                LightType::Point {
                    location: (1.0, 2.0, 3.0),
                },
                1.0,
                1.0,
                Color4f::new(1.0, 1.0, 1.0, 1.0),
                None,
            )),
            Arc::new(MatrixConvolutionImageFilter::new(
                (3, 1),
                vec![0.25, 0.5, 0.25],
                1.5,
                0.125,
                (1, 0),
                TileMode::Mirror,
                true,
                Some(blur()),
            )),
            Arc::new(TileImageFilter::new(
                Rect::new(0.0, 0.0, 2.0, 2.0),
                Rect::new(1.0, 1.0, 9.0, 9.0),
                Some(blur()),
            )),
            Arc::new(BlendImageFilter::new(
                BlendMode::Multiply,
                Some(blur()),
                None,
            )),
            Arc::new(ArithmeticImageFilter::new(
                0.1,
                0.2,
                0.3,
                0.4,
                true,
                None,
                Some(blur()),
            )),
        ];
        for filter in filters {
            let expected = filter.serialize().expect("built-in filters serialize");
            let mut paint = Paint::new();
            paint.set_image_filter(Some(filter));
            let restored = Paint::deserialize(&paint.serialize()).expect("paint round-trips");
            let restored_filter = restored
                .image_filter()
                .unwrap_or_else(|| panic!("image filter kind {} was dropped", expected[0]));
            assert_eq!(
                restored_filter.serialize().as_deref(),
                Some(expected.as_slice()),
                "image filter kind {} changed across the round trip",
                expected[0]
            );
        }
    }

    #[test]
    fn test_paint_round_trips_image_shaders_of_every_color_type() {
        use crate::shader::{ImageShader, SamplingOptions, TileMode};
        use skia_rs_core::color::{AlphaType, ColorType};
        use skia_rs_core::pixel::ImageInfo;
        use std::sync::Arc;

        // Regression: an Rgb888 image shader serialized with a color-type
        // tag the reader did not know, so the whole paint failed to load.
        let all = [
            ColorType::Unknown,
            ColorType::Alpha8,
            ColorType::Rgb565,
            ColorType::Argb4444,
            ColorType::Rgba8888,
            ColorType::Rgb888x,
            ColorType::Bgra8888,
            ColorType::Rgba1010102,
            ColorType::Bgra1010102,
            ColorType::Rgb101010x,
            ColorType::Bgr101010x,
            ColorType::Gray8,
            ColorType::RgbaF16,
            ColorType::RgbaF16Norm,
            ColorType::RgbaF32,
            ColorType::R8Unorm,
            ColorType::A16Float,
            ColorType::R16G16Float,
            ColorType::A16Unorm,
            ColorType::R16G16Unorm,
            ColorType::R16G16B16A16Unorm,
            ColorType::Srgba8888,
            ColorType::R8Unorm2,
            ColorType::Rgb888,
        ];
        for color_type in all {
            // Exhaustive on purpose: a new variant must be added to `all`.
            match color_type {
                ColorType::Unknown
                | ColorType::Alpha8
                | ColorType::Rgb565
                | ColorType::Argb4444
                | ColorType::Rgba8888
                | ColorType::Rgb888x
                | ColorType::Bgra8888
                | ColorType::Rgba1010102
                | ColorType::Bgra1010102
                | ColorType::Rgb101010x
                | ColorType::Bgr101010x
                | ColorType::Gray8
                | ColorType::RgbaF16
                | ColorType::RgbaF16Norm
                | ColorType::RgbaF32
                | ColorType::R8Unorm
                | ColorType::A16Float
                | ColorType::R16G16Float
                | ColorType::A16Unorm
                | ColorType::R16G16Unorm
                | ColorType::R16G16B16A16Unorm
                | ColorType::Srgba8888
                | ColorType::R8Unorm2
                | ColorType::Rgb888 => {}
            }
            let info = ImageInfo::new(1, 1, color_type, AlphaType::Opaque).unwrap();
            let pixels = vec![77u8; info.bytes_per_pixel()];
            let mut paint = Paint::new();
            paint.set_shader(Some(Arc::new(ImageShader::with_pixels(
                Arc::new(pixels),
                info,
                TileMode::Repeat,
                TileMode::Mirror,
                SamplingOptions::LINEAR,
            ))));
            let bytes = paint.serialize();
            let restored = Paint::deserialize(&bytes)
                .unwrap_or_else(|| panic!("paint with a {color_type:?} image must deserialize"));
            assert_eq!(restored.serialize(), bytes, "{color_type:?}");
        }
    }
}

// Property-based tests for T-7
#[cfg(test)]
mod proptests {
    use super::*;
    use proptest::prelude::*;

    proptest! {
        #[test]
        #[allow(
            clippy::float_cmp,
            reason = "exact byte round-trip check for serialize/deserialize, not a computed comparison"
        )]
        fn test_paint_stroke_width_round_trip(width in 0.0_f32..1e6) {
            let mut paint = Paint::new();
            paint.set_stroke_width(width);
            let bytes = paint.serialize();
            let restored = Paint::deserialize(&bytes).unwrap();
            prop_assert_eq!(restored.stroke_width(), width);
        }

        #[test]
        fn test_blend_mode_apply_stays_in_gamut(
            sr in 0.0_f32..=1.0, sg in 0.0_f32..=1.0, sb in 0.0_f32..=1.0, sa in 0.0_f32..=1.0,
            dr in 0.0_f32..=1.0, dg in 0.0_f32..=1.0, db in 0.0_f32..=1.0, da in 0.0_f32..=1.0,
            mode_u8 in 0u8..29
        ) {
            use crate::blend::BlendMode;
            let mode = BlendMode::from_u8(mode_u8).expect("0..29 are all valid blend modes");
            // `apply` takes premultiplied colors: scale the straight
            // components by alpha so every channel is <= alpha.
            let src = Color4f::new(sr * sa, sg * sa, sb * sa, sa);
            let dst = Color4f::new(dr * da, dg * da, db * da, da);
            let result = mode.apply(src, dst);
            for (name, v) in [("r", result.r), ("g", result.g), ("b", result.b), ("a", result.a)] {
                prop_assert!(
                    (0.0..=1.0).contains(&v),
                    "{:?} produced {} = {} for src {:?} dst {:?}", mode, name, v, src, dst
                );
            }
            // Alpha never depends on the color channels' blend function:
            // every mode's alpha is one of a few closed forms.
            let src_over_a = sa.mul_add(-da, sa + da);
            let expected_a = match mode {
                BlendMode::Clear => 0.0,
                BlendMode::Src | BlendMode::DstATop => sa,
                BlendMode::Dst | BlendMode::SrcATop => da,
                BlendMode::SrcIn | BlendMode::DstIn | BlendMode::Modulate => sa * da,
                BlendMode::SrcOut => sa * (1.0 - da),
                BlendMode::DstOut => da * (1.0 - sa),
                BlendMode::Xor => (2.0 * sa).mul_add(-da, sa + da),
                BlendMode::Plus => (sa + da).min(1.0),
                _ => src_over_a,
            };
            prop_assert!(
                (result.a - expected_a).abs() < 1e-4,
                "{:?} alpha {} != expected {}", mode, result.a, expected_a
            );
        }
    }
}
