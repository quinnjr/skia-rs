//! Image type for immutable pixel data.
//!
//! Images represent immutable pixel data that can be drawn to a canvas.

use skia_rs_core::cast::{floor_to_i32, scalar_from_i32};
use skia_rs_core::{AlphaType, ColorSpace, ColorType, Rect, Scalar};
use std::sync::Arc;

/// Convert a pixel-loop index to a [`Scalar`] for resampling math.
///
/// Routes through [`scalar_from_i32`] (Skia's documented lossy `i32->f32`
/// widening) rather than a bare `as` cast; saturates to `i32::MAX` for the
/// (practically unreachable, since a buffer that large could not have been
/// allocated) case of an index beyond `i32::MAX`.
#[inline]
fn usize_to_scalar(v: usize) -> Scalar {
    scalar_from_i32(i32::try_from(v).unwrap_or(i32::MAX))
}

/// Round a non-negative [`Scalar`] pixel coordinate down to a `usize` index,
/// saturating (never panicking) on out-of-range input.
#[inline]
fn scalar_to_usize_floor(v: Scalar) -> usize {
    usize::try_from(floor_to_i32(v)).unwrap_or(0)
}

/// Sampling mode for image resampling operations.
///
/// Corresponds to a subset of Skia's `SkSamplingOptions`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SamplingOptions {
    /// Nearest-neighbor sampling: copy the closest source pixel. Fast,
    /// blocky, correct for pixel art and thumbnails.
    #[default]
    Nearest,
    /// Bilinear filtering: blend the four surrounding source pixels. Good
    /// for photographs and gradient-heavy content.
    Linear,
    /// Mitchell-Netravali cubic filter (B=C=1/3). Matches Skia's
    /// `SkMitchellSampling`. Sharper than bilinear with modest ringing.
    Mitchell,
    /// Catmull-Rom cubic filter (B=0, C=1/2). Matches Skia's
    /// `SkCubicSampling` with the Catmull-Rom preset. Sharper than Mitchell
    /// with more ringing.
    CatmullRom,
    /// Lanczos-3 windowed sinc filter (a=3). Highest quality for photo
    /// downscaling; 6-tap per axis.
    Lanczos3,
}

/// Simplified image info for codec use (avoids Result-based construction).
#[derive(Debug, Clone, PartialEq)]
pub struct ImageInfo {
    /// Width.
    pub width: i32,
    /// Height.
    pub height: i32,
    /// Color type.
    pub color_type: ColorType,
    /// Alpha type.
    pub alpha_type: AlphaType,
    /// Color space.
    pub color_space: Option<ColorSpace>,
}

impl ImageInfo {
    /// Create a new image info.
    #[must_use]
    pub const fn new(
        width: i32,
        height: i32,
        color_type: ColorType,
        alpha_type: AlphaType,
    ) -> Self {
        Self {
            width,
            height,
            color_type,
            alpha_type,
            color_space: None,
        }
    }

    /// Get the width.
    #[inline]
    #[must_use]
    pub const fn width(&self) -> i32 {
        self.width
    }

    /// Get the height.
    #[inline]
    #[must_use]
    pub const fn height(&self) -> i32 {
        self.height
    }

    /// Get the color type.
    #[inline]
    #[must_use]
    pub const fn color_type(&self) -> ColorType {
        self.color_type
    }

    /// Get the alpha type.
    #[inline]
    #[must_use]
    pub const fn alpha_type(&self) -> AlphaType {
        self.alpha_type
    }

    /// Get the color space.
    #[inline]
    #[must_use]
    pub const fn color_space(&self) -> Option<&ColorSpace> {
        self.color_space.as_ref()
    }

    /// Returns true if dimensions are zero or negative.
    #[inline]
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.width <= 0 || self.height <= 0
    }

    /// Returns true if alpha is opaque.
    #[inline]
    #[must_use]
    pub fn is_opaque(&self) -> bool {
        self.alpha_type == AlphaType::Opaque
    }

    /// Bytes per pixel.
    #[inline]
    #[must_use]
    pub const fn bytes_per_pixel(&self) -> usize {
        self.color_type.bytes_per_pixel()
    }

    /// Minimum row bytes.
    #[inline]
    #[must_use]
    pub fn min_row_bytes(&self) -> usize {
        let Ok(width) = usize::try_from(self.width) else {
            return 0;
        };
        width.saturating_mul(self.bytes_per_pixel())
    }

    /// Compute byte size for given row bytes.
    ///
    /// Saturates to `usize::MAX` instead of overflowing, so a size that
    /// cannot be represented never passes a `buffer.len() >= size` check.
    #[inline]
    #[must_use]
    pub fn compute_byte_size(&self, row_bytes: usize) -> usize {
        let Ok(height) = usize::try_from(self.height) else {
            return 0;
        };
        if height == 0 {
            return 0;
        }
        let last_row = self.min_row_bytes();
        let other_rows = row_bytes.saturating_mul(height - 1);
        other_rows.saturating_add(last_row)
    }

    /// Copy of this info with new dimensions, keeping the color type, alpha
    /// type and color space. Used by the derived-image constructors
    /// (subset, scale) so a tagged color space is not silently dropped.
    #[must_use]
    pub fn with_dimensions(&self, width: i32, height: i32) -> Self {
        Self {
            width,
            height,
            color_type: self.color_type,
            alpha_type: self.alpha_type,
            color_space: self.color_space.clone(),
        }
    }
}

/// Allocate a zero-filled buffer, returning `None` instead of aborting the
/// process when the allocation cannot be satisfied.
pub(crate) fn try_zeroed_vec(len: usize) -> Option<Vec<u8>> {
    let mut v = Vec::new();
    v.try_reserve_exact(len).ok()?;
    v.resize(len, 0);
    Some(v)
}

/// Shared validation for the raster constructors: non-empty dimensions, a
/// row stride that can hold a full row, and a buffer long enough for every
/// row. Returns the required byte size.
pub(crate) fn validate_raster_layout(
    info: &ImageInfo,
    pixels_len: usize,
    row_bytes: usize,
) -> Option<usize> {
    if info.is_empty() || row_bytes < info.min_row_bytes() {
        return None;
    }
    let expected_size = info.compute_byte_size(row_bytes);
    (pixels_len >= expected_size).then_some(expected_size)
}

/// An immutable image.
///
/// Images are the immutable counterpart to Bitmap. Once created, an Image's
/// pixels cannot be changed. Images can be created from:
/// - Pixel data (raster images)
/// - GPU textures
/// - Other images (subsets, scaling)
/// - Encoded data (PNG, JPEG, etc.)
///
/// Corresponds to Skia's `SkImage`.
#[derive(Clone)]
pub struct Image {
    inner: Arc<ImageData>,
}

struct ImageData {
    info: ImageInfo,
    pixels: Vec<u8>,
    row_bytes: usize,
    unique_id: u64,
}

/// Allocate the next process-wide unique image ID.
///
/// Skia's `SkImage::uniqueID()` is a stable value drawn from a monotonic
/// counter, never a pointer address: pointer reuse after free would collide
/// two logically distinct images, breaking caches keyed on the ID.
fn next_image_id() -> u64 {
    static ID_COUNTER: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
    ID_COUNTER.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
}

impl std::fmt::Debug for Image {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Image")
            .field("width", &self.width())
            .field("height", &self.height())
            .field("color_type", &self.color_type())
            .field("alpha_type", &self.alpha_type())
            .finish()
    }
}

impl Image {
    /// Create an image from raw pixel data.
    ///
    /// The pixels are copied into the image.
    #[must_use]
    pub fn from_raster_data(info: &ImageInfo, pixels: &[u8], row_bytes: usize) -> Option<Self> {
        let expected_size = validate_raster_layout(info, pixels.len(), row_bytes)?;

        Some(Self {
            inner: Arc::new(ImageData {
                info: info.clone(),
                pixels: pixels[..expected_size].to_vec(),
                row_bytes,
                unique_id: next_image_id(),
            }),
        })
    }

    /// Create an image from owned pixel data.
    #[must_use]
    pub fn from_raster_data_owned(
        info: ImageInfo,
        pixels: Vec<u8>,
        row_bytes: usize,
    ) -> Option<Self> {
        validate_raster_layout(&info, pixels.len(), row_bytes)?;

        Some(Self {
            inner: Arc::new(ImageData {
                info,
                pixels,
                row_bytes,
                unique_id: next_image_id(),
            }),
        })
    }

    /// Create a new RGBA image filled with a color.
    #[must_use]
    pub fn from_color(width: i32, height: i32, color: u32) -> Option<Self> {
        if width <= 0 || height <= 0 {
            return None;
        }

        let info = ImageInfo::new(width, height, ColorType::Rgba8888, AlphaType::Premul);
        let width_usize = usize::try_from(width).ok()?;
        let height_usize = usize::try_from(height).ok()?;
        // Checked size + fallible allocation: an absurd width/height must
        // yield `None`, not an arithmetic overflow or an allocator abort.
        let row_bytes = width_usize.checked_mul(4)?;
        let mut pixels = try_zeroed_vec(height_usize.checked_mul(row_bytes)?)?;

        // Split the (unpremultiplied, ARGB) color into RGBA bytes, then
        // premultiply so the stored pixel matches the `Premul` alpha type
        // this image advertises.
        let mut rgba = [
            u8::try_from((color >> 16) & 0xFF).unwrap_or(0),
            u8::try_from((color >> 8) & 0xFF).unwrap_or(0),
            u8::try_from(color & 0xFF).unwrap_or(0),
            u8::try_from((color >> 24) & 0xFF).unwrap_or(0),
        ];
        skia_rs_core::premultiply_in_place(&mut rgba);

        for px in pixels.as_chunks_mut::<4>().0 {
            px.copy_from_slice(&rgba);
        }

        Self::from_raster_data_owned(info, pixels, row_bytes)
    }

    /// Get the image width.
    #[inline]
    #[must_use]
    pub fn width(&self) -> i32 {
        self.inner.info.width()
    }

    /// Get the image height.
    #[inline]
    #[must_use]
    pub fn height(&self) -> i32 {
        self.inner.info.height()
    }

    /// Get the image dimensions as (width, height).
    #[inline]
    #[must_use]
    pub fn dimensions(&self) -> (i32, i32) {
        (self.width(), self.height())
    }

    /// Get the image bounds as a rectangle.
    #[inline]
    #[must_use]
    pub fn bounds(&self) -> Rect {
        Rect::from_xywh(
            0.0,
            0.0,
            skia_rs_core::cast::scalar_from_i32(self.width()),
            skia_rs_core::cast::scalar_from_i32(self.height()),
        )
    }

    /// Get the image info.
    #[inline]
    #[must_use]
    pub fn info(&self) -> &ImageInfo {
        &self.inner.info
    }

    /// Get the color type.
    #[inline]
    #[must_use]
    pub fn color_type(&self) -> ColorType {
        self.inner.info.color_type()
    }

    /// Get the alpha type.
    #[inline]
    #[must_use]
    pub fn alpha_type(&self) -> AlphaType {
        self.inner.info.alpha_type()
    }

    /// Get the color space.
    #[inline]
    #[must_use]
    pub fn color_space(&self) -> Option<&ColorSpace> {
        self.inner.info.color_space()
    }

    /// Returns true if the image is opaque.
    #[inline]
    #[must_use]
    pub fn is_opaque(&self) -> bool {
        self.inner.info.is_opaque()
    }

    /// Get the row bytes (stride).
    #[inline]
    #[must_use]
    pub fn row_bytes(&self) -> usize {
        self.inner.row_bytes
    }

    /// Get the unique ID for this image.
    ///
    /// The ID comes from a process-wide monotonic counter assigned at
    /// construction (mirroring `SkImage::uniqueID()`), so distinct images
    /// always compare unequal even if a later allocation reuses a freed
    /// image's memory. Cloning an `Image` shares the same ID.
    #[inline]
    #[must_use]
    pub fn unique_id(&self) -> usize {
        usize::try_from(self.inner.unique_id).unwrap_or(usize::MAX)
    }

    /// Read pixels from the image into a buffer.
    pub fn read_pixels(
        &self,
        dst_info: &ImageInfo,
        dst_pixels: &mut [u8],
        dst_row_bytes: usize,
        src_x: i32,
        src_y: i32,
    ) -> bool {
        // Validate bounds
        if src_x < 0 || src_y < 0 || dst_info.is_empty() {
            return false;
        }
        // Checked adds: `src_x + width` can exceed `i32::MAX` for hostile
        // arguments, and a wrapped sum would slip past the bounds test.
        if src_x
            .checked_add(dst_info.width())
            .is_none_or(|right| right > self.width())
        {
            return false;
        }
        if src_y
            .checked_add(dst_info.height())
            .is_none_or(|bottom| bottom > self.height())
        {
            return false;
        }
        // A destination stride narrower than a row would make rows overlap.
        if dst_row_bytes < dst_info.min_row_bytes() {
            return false;
        }
        let (Ok(src_x), Ok(src_y)) = (usize::try_from(src_x), usize::try_from(src_y)) else {
            return false;
        };
        let (Ok(dst_width), Ok(dst_height)) = (
            usize::try_from(dst_info.width()),
            usize::try_from(dst_info.height()),
        ) else {
            return false;
        };

        let dst_size = dst_info.compute_byte_size(dst_row_bytes);
        if dst_pixels.len() < dst_size {
            return false;
        }

        // Simple copy for matching formats
        if dst_info.color_type() == self.color_type() && dst_info.alpha_type() == self.alpha_type()
        {
            let bytes_per_pixel = self.color_type().bytes_per_pixel();
            let src_row_bytes = self.inner.row_bytes;

            for y in 0..dst_height {
                let src_offset = (src_y + y) * src_row_bytes + src_x * bytes_per_pixel;
                let dst_offset = y * dst_row_bytes;
                let copy_len = dst_width * bytes_per_pixel;

                dst_pixels[dst_offset..dst_offset + copy_len]
                    .copy_from_slice(&self.inner.pixels[src_offset..src_offset + copy_len]);
            }

            return true;
        }

        // Format conversion: delegate to skia_rs_core::convert_pixels, which handles
        // color-type and alpha-type conversion in one pass. To support sub-region
        // reads, we point the source slice at the subset's first byte and keep the
        // original row stride — convert_pixels walks rows at `src_row_bytes` each.
        let src_bpp = self.color_type().bytes_per_pixel();
        let src_row_bytes = self.inner.row_bytes;
        let src_start = src_y * src_row_bytes + src_x * src_bpp;

        // Build source info describing the subset (same color/alpha type as self).
        let Ok(src_core_info) = skia_rs_core::ImageInfo::new(
            dst_info.width(),
            dst_info.height(),
            self.color_type(),
            self.alpha_type(),
        ) else {
            return false;
        };
        let Ok(dst_core_info) = skia_rs_core::ImageInfo::new(
            dst_info.width(),
            dst_info.height(),
            dst_info.color_type(),
            dst_info.alpha_type(),
        ) else {
            return false;
        };

        // Bounds-check the source slice: we need src_start + (height-1)*row_bytes + min_row_bytes.
        let src_required = src_core_info.compute_byte_size(src_row_bytes);
        if src_start + src_required > self.inner.pixels.len() {
            return false;
        }

        skia_rs_core::convert_pixels(
            &self.inner.pixels[src_start..],
            &src_core_info,
            src_row_bytes,
            dst_pixels,
            &dst_core_info,
            dst_row_bytes,
        )
        .is_ok()
    }

    /// Read a single pixel at (x, y).
    ///
    /// The color is returned as stored: premultiplied or not per the
    /// image's alpha type. Every color type is decoded; alpha-only images
    /// read as black with their alpha (drawing colors them with the paint).
    /// `None` outside the image or for [`ColorType::Unknown`].
    #[must_use]
    pub fn read_pixel(&self, x: i32, y: i32) -> Option<skia_rs_core::Color4f> {
        if x < 0 || x >= self.width() || y < 0 || y >= self.height() {
            return None;
        }
        let (Ok(x), Ok(y)) = (usize::try_from(x), usize::try_from(y)) else {
            return None;
        };

        let bytes_per_pixel = self.color_type().bytes_per_pixel();
        let offset = y * self.inner.row_bytes + x * bytes_per_pixel;

        match self.color_type() {
            ColorType::Rgba8888 => {
                let red = f32::from(self.inner.pixels[offset]) / 255.0;
                let green = f32::from(self.inner.pixels[offset + 1]) / 255.0;
                let blue = f32::from(self.inner.pixels[offset + 2]) / 255.0;
                let alpha = f32::from(self.inner.pixels[offset + 3]) / 255.0;
                Some(skia_rs_core::Color4f::new(red, green, blue, alpha))
            }
            ColorType::Bgra8888 => {
                let blue = f32::from(self.inner.pixels[offset]) / 255.0;
                let green = f32::from(self.inner.pixels[offset + 1]) / 255.0;
                let red = f32::from(self.inner.pixels[offset + 2]) / 255.0;
                let alpha = f32::from(self.inner.pixels[offset + 3]) / 255.0;
                Some(skia_rs_core::Color4f::new(red, green, blue, alpha))
            }
            ColorType::Alpha8 => {
                let alpha = f32::from(self.inner.pixels[offset]) / 255.0;
                Some(skia_rs_core::Color4f::new(0.0, 0.0, 0.0, alpha))
            }
            ColorType::Gray8 => {
                let gray = f32::from(self.inner.pixels[offset]) / 255.0;
                Some(skia_rs_core::Color4f::new(gray, gray, gray, 1.0))
            }
            // Every other color type converts its one pixel through
            // `convert_pixels`, so drawing and `read_pixels` decode alike.
            color_type => {
                let alpha_type = self.alpha_type();
                let src_info = skia_rs_core::ImageInfo::new(1, 1, color_type, alpha_type).ok()?;
                let dst_info =
                    skia_rs_core::ImageInfo::new(1, 1, ColorType::RgbaF32, alpha_type).ok()?;
                let src = self.inner.pixels.get(offset..offset + bytes_per_pixel)?;
                let mut dst = [0u8; 16];
                skia_rs_core::convert_pixels(
                    src,
                    &src_info,
                    bytes_per_pixel,
                    &mut dst,
                    &dst_info,
                    16,
                )
                .ok()?;
                let chunks = dst.as_chunks::<4>().0;
                let rgba = [0, 1, 2, 3].map(|c| f32::from_le_bytes(chunks[c]));
                Some(skia_rs_core::Color4f::new(
                    rgba[0], rgba[1], rgba[2], rgba[3],
                ))
            }
        }
    }

    /// Get direct access to the pixel data (if available).
    #[must_use]
    pub fn peek_pixels(&self) -> Option<&[u8]> {
        Some(&self.inner.pixels)
    }

    /// Create a subset of this image.
    #[must_use]
    pub fn make_subset(&self, subset: &Rect) -> Option<Self> {
        use skia_rs_core::cast::saturate_to_i32;
        let x = saturate_to_i32(subset.left);
        let y = saturate_to_i32(subset.top);
        let w = saturate_to_i32(subset.width());
        let h = saturate_to_i32(subset.height());

        if x < 0 || y < 0 || w <= 0 || h <= 0 {
            return None;
        }
        // Checked adds: the saturated coordinates can sum past `i32::MAX`
        // (huge or NaN rects), and a wrapped sum would pass the test.
        if x.checked_add(w).is_none_or(|right| right > self.width())
            || y.checked_add(h).is_none_or(|bottom| bottom > self.height())
        {
            return None;
        }
        let (Ok(x), Ok(y), Ok(w_usize), Ok(h_usize)) = (
            usize::try_from(x),
            usize::try_from(y),
            usize::try_from(w),
            usize::try_from(h),
        ) else {
            return None;
        };

        let new_info = self.inner.info.with_dimensions(w, h);
        let bytes_per_pixel = self.color_type().bytes_per_pixel();
        let new_row_bytes = w_usize * bytes_per_pixel;
        let mut new_pixels = try_zeroed_vec(h_usize * new_row_bytes)?;

        for row in 0..h_usize {
            let src_offset = (y + row) * self.inner.row_bytes + x * bytes_per_pixel;
            let dst_offset = row * new_row_bytes;

            new_pixels[dst_offset..dst_offset + new_row_bytes]
                .copy_from_slice(&self.inner.pixels[src_offset..src_offset + new_row_bytes]);
        }

        Self::from_raster_data_owned(new_info, new_pixels, new_row_bytes)
    }

    /// Create a scaled version of this image using nearest-neighbor
    /// sampling.
    ///
    /// For quality-sensitive scaling (photographs, downscaling), prefer
    /// [`Image::make_scaled_with`] with [`SamplingOptions::Linear`].
    #[must_use]
    pub fn make_scaled(&self, width: i32, height: i32) -> Option<Self> {
        self.make_scaled_with(width, height, SamplingOptions::Nearest)
    }

    /// Create a scaled version of this image with explicit sampling
    /// options.
    ///
    /// - [`SamplingOptions::Nearest`]: fastest, appropriate for pixel art
    ///   and thumbnails, visibly blocky when upscaled.
    /// - [`SamplingOptions::Linear`]: bilinear filtering, adequate for
    ///   photographs.
    /// - [`SamplingOptions::Mitchell`] / [`SamplingOptions::CatmullRom`]:
    ///   cubic (4-tap per axis) filters; sharper than linear with a small
    ///   cost bump.
    /// - [`SamplingOptions::Lanczos3`]: 6-tap per axis windowed sinc, best
    ///   quality for photographic downscaling.
    ///
    /// Returns `None` for non-positive dimensions or when the output or
    /// the resampler's working buffers cannot be allocated.
    #[must_use]
    pub fn make_scaled_with(
        &self,
        width: i32,
        height: i32,
        sampling: SamplingOptions,
    ) -> Option<Self> {
        if width <= 0 || height <= 0 {
            return None;
        }
        let (Ok(width_usize), Ok(height_usize)) = (usize::try_from(width), usize::try_from(height))
        else {
            return None;
        };
        // Any live `Image` has positive dimensions (enforced at construction
        // by `ImageInfo::is_empty()`), so these never hit the fallback.
        let src_w = usize::try_from(self.width()).unwrap_or(0);
        let src_h = usize::try_from(self.height()).unwrap_or(0);
        if src_w == 0 || src_h == 0 {
            return None;
        }

        let new_info = self.inner.info.with_dimensions(width, height);
        let bytes_per_pixel = self.color_type().bytes_per_pixel();
        let new_row_bytes = width_usize.checked_mul(bytes_per_pixel)?;
        let mut new_pixels = try_zeroed_vec(height_usize.checked_mul(new_row_bytes)?)?;

        // The filtering resamplers blend each *byte* independently, which is
        // only meaningful when every byte is one 8-bit channel. Packed
        // (`Rgb565`, `Argb4444`, 10-10-10-2), 16-bit and float formats
        // would interpolate bit-fields / half-floats into garbage (and the
        // 4-channel accumulators cannot even hold an 8- or 16-byte pixel),
        // so those formats are resampled with nearest-neighbor, which
        // copies whole pixels and is valid for every layout.
        let sampling = if is_byte_per_channel(self.color_type()) {
            sampling
        } else {
            SamplingOptions::Nearest
        };

        // Filtered resampling (Linear / cubic / Lanczos) blends neighboring
        // pixels, which is only correct in *premultiplied* space — otherwise
        // color bleeds out of fully transparent texels. If the source is
        // unpremultiplied RGBA/BGRA, premultiply a working copy, filter it,
        // then unpremultiply the result. Opaque and already-premultiplied
        // sources filter in place. Nearest-neighbor copies whole pixels and
        // needs no premultiplication.
        let filters = !matches!(sampling, SamplingOptions::Nearest);
        let needs_premul = filters
            && bytes_per_pixel == 4
            && self.alpha_type() == AlphaType::Unpremul
            && matches!(self.color_type(), ColorType::Rgba8888 | ColorType::Bgra8888);
        let premul_storage;
        let (src_pixels, src_row_bytes): (&[u8], usize) = if needs_premul {
            // Build a tightly packed copy: `premultiply_in_place` walks the
            // buffer in 4-byte steps, which would fall out of phase with the
            // pixels on any row whose padding is not a multiple of 4.
            let tight_row_bytes = src_w * 4;
            let mut v = Vec::with_capacity(src_h * tight_row_bytes);
            for row in 0..src_h {
                let start = row * self.inner.row_bytes;
                v.extend_from_slice(&self.inner.pixels[start..start + tight_row_bytes]);
            }
            skia_rs_core::premultiply_in_place(&mut v);
            premul_storage = v;
            (&premul_storage, tight_row_bytes)
        } else {
            (&self.inner.pixels, self.inner.row_bytes)
        };

        match sampling {
            SamplingOptions::Nearest => {
                resample_nearest(
                    src_pixels,
                    self.width(),
                    self.height(),
                    src_row_bytes,
                    bytes_per_pixel,
                    &mut new_pixels,
                    width,
                    height,
                    new_row_bytes,
                );
            }
            SamplingOptions::Linear => {
                resample_linear(
                    src_pixels,
                    src_w,
                    src_h,
                    src_row_bytes,
                    bytes_per_pixel,
                    &mut new_pixels,
                    width_usize,
                    height_usize,
                    new_row_bytes,
                );
            }
            SamplingOptions::Mitchell | SamplingOptions::CatmullRom | SamplingOptions::Lanczos3 => {
                resample_separable(
                    src_pixels,
                    src_w,
                    src_h,
                    src_row_bytes,
                    bytes_per_pixel,
                    &mut new_pixels,
                    width_usize,
                    height_usize,
                    new_row_bytes,
                    sampling,
                )?;
            }
        }

        // Cubic and Lanczos kernels have negative lobes, so on an edge where
        // color changes but alpha doesn't they overshoot color past alpha,
        // which is not a valid premultiplied pixel. Clamp color to alpha, as
        // Skia's raster pipeline does after cubic sampling (`clamp_gamut`).
        let premultiplied = needs_premul || self.alpha_type() == AlphaType::Premul;
        if premultiplied
            && matches!(
                sampling,
                SamplingOptions::Mitchell | SamplingOptions::CatmullRom | SamplingOptions::Lanczos3
            )
            && matches!(
                self.color_type(),
                ColorType::Rgba8888 | ColorType::Bgra8888 | ColorType::Srgba8888
            )
        {
            clamp_premul_color_to_alpha(&mut new_pixels);
        }

        // Undo the premultiplication applied above so the result keeps the
        // source's unpremultiplied alpha type.
        if needs_premul {
            skia_rs_core::unpremultiply_in_place(&mut new_pixels);
        }

        Self::from_raster_data_owned(new_info, new_pixels, new_row_bytes)
    }

    /// Apply an image filter to this image and return a new filtered image.
    ///
    /// The filter is applied in-place on an RGBA8 copy of the image. If the
    /// source image is not already `Rgba8888/Premul`, the pixels are
    /// converted via [`skia_rs_core::convert_pixels`] before filtering and
    /// the returned image reports `Rgba8888/Premul`.
    ///
    /// Filters with several inputs (such as
    /// [`skia_rs_paint::MergeImageFilter`] or
    /// [`skia_rs_paint::DisplacementMapImageFilter`]) run each input on a copy
    /// of the image and combine the results.
    ///
    /// Returns `None` if pixel extraction or conversion fails.
    pub fn make_with_filter(&self, filter: &dyn skia_rs_paint::ImageFilter) -> Option<Self> {
        let width = self.width();
        let height = self.height();
        if width <= 0 || height <= 0 {
            return None;
        }
        let (Ok(width_usize), Ok(height_usize)) = (usize::try_from(width), usize::try_from(height))
        else {
            return None;
        };

        // Build a fresh RGBA8 Premul buffer, converting if necessary.
        let rgba_row_bytes = width_usize.checked_mul(4)?;
        let mut rgba = try_zeroed_vec(height_usize.checked_mul(rgba_row_bytes)?)?;
        let mut dst_info = ImageInfo::new(width, height, ColorType::Rgba8888, AlphaType::Premul);
        dst_info
            .color_space
            .clone_from(&self.inner.info.color_space);
        if !self.read_pixels(&dst_info, &mut rgba, rgba_row_bytes, 0, 0) {
            return None;
        }

        // Apply the filter in place.
        filter.apply(&mut rgba, width_usize, height_usize);

        Self::from_raster_data_owned(dst_info, rgba, rgba_row_bytes)
    }
}

/// Clamp each color channel of tightly packed 4-byte pixels (alpha last) to
/// the pixel's alpha, so filtered output stays validly premultiplied.
fn clamp_premul_color_to_alpha(pixels: &mut [u8]) {
    for px in pixels.as_chunks_mut::<4>().0 {
        let a = px[3];
        for c in &mut px[..3] {
            *c = (*c).min(a);
        }
    }
}

/// Returns true if every byte of a pixel of `color_type` is one independent
/// 8-bit channel, i.e. the format can be filtered byte-by-byte.
const fn is_byte_per_channel(color_type: ColorType) -> bool {
    matches!(
        color_type,
        ColorType::Alpha8
            | ColorType::Gray8
            | ColorType::R8Unorm
            | ColorType::R8Unorm2
            | ColorType::Rgb888
            | ColorType::Rgba8888
            | ColorType::Rgb888x
            | ColorType::Bgra8888
            | ColorType::Srgba8888
    )
}

// =============================================================================
// Separable resamplers (Mitchell, Catmull-Rom, Lanczos3)
//
// Two-pass approach: horizontal then vertical. Each pass builds per-destination
// pixel (src-index, weight) lists once and reuses them across every row/column,
// which is dramatically cheaper than recomputing per output pixel.
// =============================================================================

#[inline]
fn cubic_bc(t: f32, b: f32, c: f32) -> f32 {
    // Mitchell-Netravali family:
    //   f(t) = 1/6 * [ (12-9B-6C)|t|^3 + (-18+12B+6C)|t|^2 + (6-2B) ] for |t|<1
    //          1/6 * [ (-B-6C)|t|^3 + (6B+30C)|t|^2 + (-12B-48C)|t| + (8B+24C) ]
    //          for 1<=|t|<2
    //          0 otherwise.
    let t = t.abs();
    if t < 1.0 {
        let t2 = t * t;
        let t3 = t2 * t;
        (6.0f32
            .mul_add(-c, 9.0f32.mul_add(-b, 12.0))
            .mul_add(t3, 6.0f32.mul_add(c, 12.0f32.mul_add(b, -18.0)) * t2)
            + 2.0f32.mul_add(-b, 6.0))
            / 6.0
    } else if t < 2.0 {
        let t2 = t * t;
        let t3 = t2 * t;
        ((-12.0f32).mul_add(b, -(48.0 * c)).mul_add(
            t,
            6.0f32
                .mul_add(-c, -b)
                .mul_add(t3, 6.0f32.mul_add(b, 30.0 * c) * t2),
        ) + 8.0f32.mul_add(b, 24.0 * c))
            / 6.0
    } else {
        0.0
    }
}

#[inline]
fn sinc_pi(x: f32) -> f32 {
    if x.abs() < 1e-8 {
        1.0
    } else {
        let px = std::f32::consts::PI * x;
        px.sin() / px
    }
}

#[inline]
fn lanczos3(t: f32) -> f32 {
    let t = t.abs();
    if t >= 3.0 {
        0.0
    } else {
        sinc_pi(t) * sinc_pi(t / 3.0)
    }
}

/// Kernel radius in source units. For upscales the kernel is evaluated at
/// unit spacing; for downscales the kernel is stretched to `scale` to avoid
/// aliasing (standard box-widening trick).
#[inline]
fn kernel_weight(sampling: SamplingOptions, t: f32) -> f32 {
    match sampling {
        SamplingOptions::Mitchell => cubic_bc(t, 1.0 / 3.0, 1.0 / 3.0),
        SamplingOptions::CatmullRom => cubic_bc(t, 0.0, 0.5),
        SamplingOptions::Lanczos3 => lanczos3(t),
        // Handled elsewhere.
        SamplingOptions::Nearest | SamplingOptions::Linear => 0.0,
    }
}

#[inline]
const fn kernel_radius(sampling: SamplingOptions) -> f32 {
    match sampling {
        SamplingOptions::Mitchell | SamplingOptions::CatmullRom => 2.0,
        SamplingOptions::Lanczos3 => 3.0,
        SamplingOptions::Nearest | SamplingOptions::Linear => 1.0,
    }
}

/// Per-output-pixel list of (src-sample-index, weight) pairs.
struct Taps {
    // Flattened: for output i, tap_count indices start at i*max_taps.
    indices: Vec<i32>,
    weights: Vec<f32>,
    tap_count: usize,
}

/// Allocate a `len`-element vector filled with `value`, returning `None`
/// (instead of aborting the process) when the allocation fails.
fn try_filled_vec<T: Clone>(len: usize, value: T) -> Option<Vec<T>> {
    let mut v = Vec::new();
    v.try_reserve_exact(len).ok()?;
    v.resize(len, value);
    Some(v)
}

/// Build the tap table for resampling `src_len` samples to `dst_len`.
///
/// Returns `None` when the table size overflows or cannot be allocated.
fn build_taps(src_len: usize, dst_len: usize, sampling: SamplingOptions) -> Option<Taps> {
    let scale = usize_to_scalar(src_len) / usize_to_scalar(dst_len);
    // When downscaling, stretch the kernel by `scale` so the anti-aliasing
    // footprint matches the reduction ratio. When upscaling, leave it alone.
    let filter_scale = if scale > 1.0 { scale } else { 1.0 };
    let support = kernel_radius(sampling) * filter_scale;
    let tap_count = usize::try_from(skia_rs_core::cast::ceil_to_i32(support))
        .unwrap_or(0)
        .checked_mul(2)?;
    let max_idx = i32::try_from(src_len).unwrap_or(i32::MAX) - 1;

    let table_len = dst_len.checked_mul(tap_count)?;
    let mut indices = try_filled_vec(table_len, 0i32)?;
    let mut weights = try_filled_vec(table_len, 0f32)?;

    for i in 0..dst_len {
        let center = (usize_to_scalar(i) + 0.5).mul_add(scale, -0.5);
        let left = floor_to_i32(center - support + 0.5);
        let mut sum = 0.0f32;
        for k in 0..tap_count {
            let sx = left.saturating_add(i32::try_from(k).unwrap_or(i32::MAX));
            let t = (scalar_from_i32(sx) - center) / filter_scale;
            let w = kernel_weight(sampling, t);
            let clamped = sx.clamp(0, max_idx);
            indices[i * tap_count + k] = clamped;
            weights[i * tap_count + k] = w;
            sum += w;
        }
        if sum > 0.0 {
            let inv = 1.0 / sum;
            for w in &mut weights[i * tap_count..(i + 1) * tap_count] {
                *w *= inv;
            }
        }
    }

    Some(Taps {
        indices,
        weights,
        tap_count,
    })
}

/// Nearest-neighbor resampling: sample pixel centers via `src =
/// floor((dst + 0.5) * scale)`. This aligns sample points with Skia's
/// nearest-neighbor mapping so a 1:1 scale reproduces the source exactly
/// and up/downscaling stays centered.
#[allow(clippy::too_many_arguments)]
fn resample_nearest(
    src_pixels: &[u8],
    src_w: i32,
    src_h: i32,
    src_row_bytes: usize,
    bytes_per_pixel: usize,
    new_pixels: &mut [u8],
    width: i32,
    height: i32,
    new_row_bytes: usize,
) {
    let x_scale = scalar_from_i32(src_w) / scalar_from_i32(width);
    let y_scale = scalar_from_i32(src_h) / scalar_from_i32(height);
    let src_w = usize::try_from(src_w).unwrap_or(0);
    let src_h = usize::try_from(src_h).unwrap_or(0);
    let width = usize::try_from(width).unwrap_or(0);
    let height = usize::try_from(height).unwrap_or(0);
    if src_w == 0 || src_h == 0 {
        return;
    }

    for dst_y in 0..height {
        let src_y = scalar_to_usize_floor((usize_to_scalar(dst_y) + 0.5) * y_scale).min(src_h - 1);
        for dst_x in 0..width {
            let src_x =
                scalar_to_usize_floor((usize_to_scalar(dst_x) + 0.5) * x_scale).min(src_w - 1);

            let src_offset = src_y * src_row_bytes + src_x * bytes_per_pixel;
            let dst_offset = dst_y * new_row_bytes + dst_x * bytes_per_pixel;

            new_pixels[dst_offset..dst_offset + bytes_per_pixel]
                .copy_from_slice(&src_pixels[src_offset..src_offset + bytes_per_pixel]);
        }
    }
}

/// Bilinear resampling: sample at pixel centers via
/// `src_x = (dst_x + 0.5) * src_w/dst_w - 0.5`. The `-0.5` aligns pixel
/// centers so a 1:1 scale reproduces the source exactly.
#[allow(clippy::too_many_arguments)]
fn resample_linear(
    src_pixels: &[u8],
    src_w: usize,
    src_h: usize,
    src_row_bytes: usize,
    bytes_per_pixel: usize,
    new_pixels: &mut [u8],
    width: usize,
    height: usize,
    new_row_bytes: usize,
) {
    let x_scale = usize_to_scalar(src_w) / usize_to_scalar(width);
    let y_scale = usize_to_scalar(src_h) / usize_to_scalar(height);
    let max_x = src_w.saturating_sub(1);
    let max_y = src_h.saturating_sub(1);

    for dst_y in 0..height {
        let fy = (usize_to_scalar(dst_y) + 0.5)
            .mul_add(y_scale, -0.5)
            .max(0.0);
        let y0 = scalar_to_usize_floor(fy).min(max_y);
        let y1 = (y0 + 1).min(max_y);
        let ty = fy - usize_to_scalar(y0);

        for dst_x in 0..width {
            let fx = (usize_to_scalar(dst_x) + 0.5)
                .mul_add(x_scale, -0.5)
                .max(0.0);
            let x0 = scalar_to_usize_floor(fx).min(max_x);
            let x1 = (x0 + 1).min(max_x);
            let tx = fx - usize_to_scalar(x0);

            let p00 = y0 * src_row_bytes + x0 * bytes_per_pixel;
            let p01 = y0 * src_row_bytes + x1 * bytes_per_pixel;
            let p10 = y1 * src_row_bytes + x0 * bytes_per_pixel;
            let p11 = y1 * src_row_bytes + x1 * bytes_per_pixel;
            let dst_offset = dst_y * new_row_bytes + dst_x * bytes_per_pixel;

            for i in 0..bytes_per_pixel {
                let c00 = f32::from(src_pixels[p00 + i]);
                let c01 = f32::from(src_pixels[p01 + i]);
                let c10 = f32::from(src_pixels[p10 + i]);
                let c11 = f32::from(src_pixels[p11 + i]);

                let top = c00.mul_add(1.0 - tx, c01 * tx);
                let bot = c10.mul_add(1.0 - tx, c11 * tx);
                #[allow(
                    clippy::suboptimal_flops,
                    reason = "the vertical lerp as originally written (unfused)"
                )]
                let v = top * (1.0 - ty) + bot * ty;

                new_pixels[dst_offset + i] = skia_rs_core::cast::f32_to_u8_sat(v);
            }
        }
    }
}

/// A sample of a resampling buffer: `u8` for source/destination pixels,
/// `f32` for the unclamped intermediate between the two passes.
trait Sample: Copy {
    fn to_f32(self) -> f32;
    fn from_f32(v: f32) -> Self;
}

impl Sample for u8 {
    #[inline]
    fn to_f32(self) -> f32 {
        f32::from(self)
    }
    #[inline]
    fn from_f32(v: f32) -> Self {
        skia_rs_core::cast::f32_to_u8_sat(v)
    }
}

impl Sample for f32 {
    #[inline]
    fn to_f32(self) -> f32 {
        self
    }
    #[inline]
    fn from_f32(v: f32) -> Self {
        v
    }
}

/// Which axis a separable resample filters first.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PassOrder {
    /// Horizontal then vertical: intermediate is `src_h x dst_w`.
    HorizontalFirst,
    /// Vertical then horizontal: intermediate is `dst_h x src_w`.
    VerticalFirst,
}

/// Choose the pass order with the smaller intermediate buffer and return
/// it with that buffer's length in samples. `None` when neither size is
/// representable.
///
/// The intermediate mixes one source and one destination dimension, so
/// the wrong order can be enormous even when both images are modest: a
/// 1 x 16M source scaled to 4096 x 4096 needs 16M x 4096 samples one way
/// and 4096 x 1 the other.
const fn separable_plan(
    src_w: usize,
    src_h: usize,
    dst_w: usize,
    dst_h: usize,
    bpp: usize,
) -> Option<(PassOrder, usize)> {
    let horizontal = match src_h.checked_mul(dst_w) {
        Some(n) => n.checked_mul(bpp),
        None => None,
    };
    let vertical = match dst_h.checked_mul(src_w) {
        Some(n) => n.checked_mul(bpp),
        None => None,
    };
    match (horizontal, vertical) {
        (Some(h), Some(v)) => {
            if v < h {
                Some((PassOrder::VerticalFirst, v))
            } else {
                Some((PassOrder::HorizontalFirst, h))
            }
        }
        (Some(h), None) => Some((PassOrder::HorizontalFirst, h)),
        (None, Some(v)) => Some((PassOrder::VerticalFirst, v)),
        (None, None) => None,
    }
}

/// Filter every row of `src` horizontally into `dst` (`taps` maps each
/// destination column to its source columns). Strides are in samples.
#[allow(clippy::too_many_arguments)]
fn resample_rows<S: Sample, D: Sample>(
    src: &[S],
    src_stride: usize,
    rows: usize,
    bpp: usize,
    taps: &Taps,
    dst_w: usize,
    dst: &mut [D],
    dst_stride: usize,
) {
    for y in 0..rows {
        let src_row = &src[y * src_stride..];
        let dst_row = &mut dst[y * dst_stride..];
        for x in 0..dst_w {
            let base = x * taps.tap_count;
            let mut acc = [0f32; 4];
            for k in 0..taps.tap_count {
                let sx = usize::try_from(taps.indices[base + k]).unwrap_or(0);
                let w = taps.weights[base + k];
                let p = &src_row[sx * bpp..sx * bpp + bpp];
                for c in 0..bpp {
                    acc[c] = p[c].to_f32().mul_add(w, acc[c]);
                }
            }
            for c in 0..bpp {
                dst_row[x * bpp + c] = D::from_f32(acc[c]);
            }
        }
    }
}

/// Filter every column of `src` vertically into `dst` (`taps` maps each
/// destination row to its source rows). Strides are in samples.
#[allow(clippy::too_many_arguments)]
fn resample_columns<S: Sample, D: Sample>(
    src: &[S],
    src_stride: usize,
    cols: usize,
    bpp: usize,
    taps: &Taps,
    dst_h: usize,
    dst: &mut [D],
    dst_stride: usize,
) {
    for y in 0..dst_h {
        let base = y * taps.tap_count;
        let dst_row = &mut dst[y * dst_stride..];
        for x in 0..cols {
            let mut acc = [0f32; 4];
            for k in 0..taps.tap_count {
                let sy = usize::try_from(taps.indices[base + k]).unwrap_or(0);
                let w = taps.weights[base + k];
                let at = sy * src_stride + x * bpp;
                let p = &src[at..at + bpp];
                for c in 0..bpp {
                    acc[c] = p[c].to_f32().mul_add(w, acc[c]);
                }
            }
            for c in 0..bpp {
                dst_row[x * bpp + c] = D::from_f32(acc[c]);
            }
        }
    }
}

/// Two-pass separable resample. Returns `None` — leaving `dst` in an
/// unspecified state — when the tap tables or the intermediate buffer
/// cannot be sized or allocated.
#[allow(clippy::too_many_arguments)]
fn resample_separable(
    src: &[u8],
    src_w: usize,
    src_h: usize,
    src_row_bytes: usize,
    bpp: usize,
    dst: &mut [u8],
    dst_w: usize,
    dst_h: usize,
    dst_row_bytes: usize,
    sampling: SamplingOptions,
) -> Option<()> {
    let (order, intermediate_len) = separable_plan(src_w, src_h, dst_w, dst_h, bpp)?;
    let h_taps = build_taps(src_w, dst_w, sampling)?;
    let v_taps = build_taps(src_h, dst_h, sampling)?;
    // The intermediate stays in unclamped f32 so ringing in the first
    // pass is not clipped before the second.
    let mut intermediate = try_filled_vec(intermediate_len, 0f32)?;

    match order {
        PassOrder::HorizontalFirst => {
            // src_w x src_h -> dst_w x src_h -> dst_w x dst_h.
            let stride = dst_w * bpp;
            resample_rows(
                src,
                src_row_bytes,
                src_h,
                bpp,
                &h_taps,
                dst_w,
                &mut intermediate,
                stride,
            );
            resample_columns(
                &intermediate,
                stride,
                dst_w,
                bpp,
                &v_taps,
                dst_h,
                dst,
                dst_row_bytes,
            );
        }
        PassOrder::VerticalFirst => {
            // src_w x src_h -> src_w x dst_h -> dst_w x dst_h.
            let stride = src_w * bpp;
            resample_columns(
                src,
                src_row_bytes,
                src_w,
                bpp,
                &v_taps,
                dst_h,
                &mut intermediate,
                stride,
            );
            resample_rows(
                &intermediate,
                stride,
                dst_h,
                bpp,
                &h_taps,
                dst_w,
                dst,
                dst_row_bytes,
            );
        }
    }
    Some(())
}

/// A reference to an image (shared ownership).
pub type ImageRef = Arc<Image>;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_image_from_color() {
        let image = Image::from_color(100, 100, 0xFF_FF0000).unwrap();
        assert_eq!(image.width(), 100);
        assert_eq!(image.height(), 100);
        assert_eq!(image.color_type(), ColorType::Rgba8888);
    }

    #[test]
    fn test_image_from_raster() {
        let info = ImageInfo::new(10, 10, ColorType::Rgba8888, AlphaType::Premul);
        let pixels = vec![0u8; 10 * 10 * 4];
        let image = Image::from_raster_data(&info, &pixels, 10 * 4).unwrap();
        assert_eq!(image.dimensions(), (10, 10));
    }

    #[test]
    fn test_image_subset() {
        let image = Image::from_color(100, 100, 0xFF_FF0000).unwrap();
        let subset = image
            .make_subset(&Rect::from_xywh(25.0, 25.0, 50.0, 50.0))
            .unwrap();
        assert_eq!(subset.dimensions(), (50, 50));
    }

    #[test]
    fn test_image_scaled() {
        let image = Image::from_color(100, 100, 0xFF_FF0000).unwrap();
        let scaled = image.make_scaled(50, 50).unwrap();
        assert_eq!(scaled.dimensions(), (50, 50));
    }

    #[test]
    fn test_image_scaled_linear_blends_neighbors() {
        // 2x1 source: black / white. Scale up 4x wide with linear sampling
        // and expect intermediate gray values in the middle.
        let info = ImageInfo::new(2, 1, ColorType::Rgba8888, AlphaType::Premul);
        let src = vec![
            0, 0, 0, 255, // black
            255, 255, 255, 255, // white
        ];
        let image = Image::from_raster_data(&info, &src, 8).unwrap();

        let up = image
            .make_scaled_with(4, 1, SamplingOptions::Linear)
            .unwrap();
        assert_eq!(up.dimensions(), (4, 1));

        // Nearest sampling would produce [black, black, white, white].
        // Linear sampling should give [black, ~blend, ~blend, white].
        let p0 = up.read_pixel(0, 0).unwrap();
        let p1 = up.read_pixel(1, 0).unwrap();
        let p2 = up.read_pixel(2, 0).unwrap();
        let p3 = up.read_pixel(3, 0).unwrap();

        // End points remain (approximately) black and white.
        assert!(p0.r < 0.1);
        assert!(p3.r > 0.9);
        // Interior samples are non-extreme greys.
        assert!(p1.r > 0.0 && p1.r < 1.0);
        assert!(p2.r > 0.0 && p2.r < 1.0);
        // Monotonic: p1.r < p2.r (brightness increases left-to-right).
        assert!(p1.r < p2.r);
    }

    #[test]
    fn test_image_scaled_nearest_preserves_pixels() {
        // 2x1 source: black / white. Double the width with nearest
        // sampling — each source pixel should appear exactly twice.
        let info = ImageInfo::new(2, 1, ColorType::Rgba8888, AlphaType::Premul);
        let src = vec![0, 0, 0, 255, 255, 255, 255, 255];
        let image = Image::from_raster_data(&info, &src, 8).unwrap();

        let up = image
            .make_scaled_with(4, 1, SamplingOptions::Nearest)
            .unwrap();
        let p0 = up.read_pixel(0, 0).unwrap();
        let p1 = up.read_pixel(1, 0).unwrap();
        let p2 = up.read_pixel(2, 0).unwrap();
        let p3 = up.read_pixel(3, 0).unwrap();
        assert!(p0.r < 0.01 && p1.r < 0.01);
        assert!(p2.r > 0.99 && p3.r > 0.99);
    }

    #[test]
    fn test_image_scaled_cubic_keeps_premul_valid() {
        // An edge where color changes and alpha doesn't: the negative lobes
        // overshoot color, which must still not exceed alpha.
        let info = ImageInfo::new(8, 1, ColorType::Rgba8888, AlphaType::Premul);
        let mut src = Vec::with_capacity(32);
        for x in 0..8 {
            let c = if x < 4 { 0 } else { 128 };
            src.extend_from_slice(&[c, c, c, 128]);
        }
        let image = Image::from_raster_data(&info, &src, 32).unwrap();
        for sampling in [
            SamplingOptions::Mitchell,
            SamplingOptions::CatmullRom,
            SamplingOptions::Lanczos3,
        ] {
            let up = image.make_scaled_with(32, 1, sampling).unwrap();
            for px in up.peek_pixels().unwrap().as_chunks::<4>().0 {
                assert!(
                    px[..3].iter().all(|&c| c <= px[3]),
                    "{sampling:?}: {px:?} is not premultiplied"
                );
            }
        }
    }

    #[test]
    fn test_image_scaled_mitchell_monotone_upscale() {
        // Ramp 4x1 -> 16x1. Mitchell should remain monotonic across the
        // ramp (no reversals) and preserve endpoints approximately.
        let info = ImageInfo::new(4, 1, ColorType::Rgba8888, AlphaType::Premul);
        let mut src = Vec::with_capacity(16);
        for &g in &[0u8, 85, 170, 255] {
            src.extend_from_slice(&[g, g, g, 255]);
        }
        let image = Image::from_raster_data(&info, &src, 16).unwrap();
        let up = image
            .make_scaled_with(16, 1, SamplingOptions::Mitchell)
            .unwrap();
        assert_eq!(up.dimensions(), (16, 1));

        let mut last = -1.0f32;
        let mut strictly_increasing = 0;
        for x in 0..16 {
            let p = up.read_pixel(x, 0).unwrap();
            // Allow small ringing tolerance below 0 / above 1 still monotone.
            if p.r > last {
                strictly_increasing += 1;
            }
            last = p.r;
        }
        // Mitchell rings mildly; require at least mostly-increasing behavior.
        assert!(
            strictly_increasing >= 13,
            "got {strictly_increasing} monotone steps"
        );
    }

    #[test]
    fn test_image_scaled_catmullrom_preserves_endpoints() {
        // A uniform image downscaled with Catmull-Rom should stay uniform.
        let info = ImageInfo::new(8, 8, ColorType::Rgba8888, AlphaType::Premul);
        let src = vec![200u8; 8 * 8 * 4];
        let image = Image::from_raster_data(&info, &src, 32).unwrap();
        let down = image
            .make_scaled_with(4, 4, SamplingOptions::CatmullRom)
            .unwrap();
        for y in 0..4 {
            for x in 0..4 {
                let p = down.read_pixel(x, y).unwrap();
                // Uniform source => uniform output (within rounding).
                assert!((p.r - 200.0 / 255.0).abs() < 0.02, "{},{} = {}", x, y, p.r);
            }
        }
    }

    #[test]
    fn test_image_scaled_lanczos3_downscale_reduces_aliasing() {
        // High-frequency source (1-pixel stripes). Lanczos should produce
        // a much more uniform grey than nearest-neighbor when downscaled
        // to a single row where stripes vanish.
        let info = ImageInfo::new(16, 1, ColorType::Rgba8888, AlphaType::Premul);
        let mut src = Vec::with_capacity(64);
        for x in 0..16 {
            let g = if x & 1 == 0 { 0u8 } else { 255 };
            src.extend_from_slice(&[g, g, g, 255]);
        }
        let image = Image::from_raster_data(&info, &src, 64).unwrap();
        let down = image
            .make_scaled_with(4, 1, SamplingOptions::Lanczos3)
            .unwrap();
        // Each 4-pixel group contains 2 black + 2 white so the average is 127.5.
        // Lanczos should land near grey (with some kernel asymmetry tolerance).
        for x in 0..4 {
            let p = down.read_pixel(x, 0).unwrap();
            let grey = p.r * 255.0;
            assert!(
                (grey - 127.5).abs() < 35.0,
                "Lanczos downscale x={x} got {grey}",
            );
        }
    }

    #[test]
    #[allow(
        clippy::float_cmp,
        reason = "exact integer-valued dimensions round-trip exactly through f32; comparison is intentionally exact"
    )]
    fn test_image_bounds() {
        let image = Image::from_color(100, 200, 0xFF_000000).unwrap();
        let bounds = image.bounds();
        assert_eq!(bounds.width(), 100.0);
        assert_eq!(bounds.height(), 200.0);
    }

    #[test]
    fn test_read_pixel_decodes_every_color_type() {
        // Opaque red; read_pixel used to return None for these.
        let cases: [(ColorType, AlphaType, Vec<u8>); 4] = [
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
            (ColorType::Rgb888x, AlphaType::Opaque, vec![255, 0, 0, 0]),
        ];
        for (color_type, alpha_type, px) in cases {
            let info = ImageInfo::new(1, 1, color_type, alpha_type);
            let image = Image::from_raster_data(&info, &px, px.len()).unwrap();
            let c = image.read_pixel(0, 0).unwrap();
            assert_eq!((c.r, c.g, c.b, c.a), (1.0, 0.0, 0.0, 1.0), "{color_type:?}");
        }
    }

    #[test]
    fn test_read_pixels_rgba_to_bgra_converts() {
        // Source image: 2x2 RGBA, each pixel a distinct R,G,B,A tuple.
        let info = ImageInfo::new(2, 2, ColorType::Rgba8888, AlphaType::Premul);
        let src = vec![
            10, 20, 30, 255, 40, 50, 60, 255, // row 0
            70, 80, 90, 255, 100, 110, 120, 255, // row 1
        ];
        let image = Image::from_raster_data(&info, &src, 8).unwrap();

        let dst_info = ImageInfo::new(2, 2, ColorType::Bgra8888, AlphaType::Premul);
        let mut dst = vec![0u8; 16];
        assert!(image.read_pixels(&dst_info, &mut dst, 8, 0, 0));

        // Pixel 0 should be (B=30, G=20, R=10, A=255).
        assert_eq!(dst[0..4], [30, 20, 10, 255]);
        assert_eq!(dst[4..8], [60, 50, 40, 255]);
        assert_eq!(dst[8..12], [90, 80, 70, 255]);
        assert_eq!(dst[12..16], [120, 110, 100, 255]);
    }

    #[test]
    fn test_read_pixels_subset_with_conversion() {
        // 4x4 RGBA with unique values per pixel.
        let info = ImageInfo::new(4, 4, ColorType::Rgba8888, AlphaType::Premul);
        let mut src = vec![0u8; 4 * 4 * 4];
        for y in 0..4 {
            for x in 0..4 {
                let off = (y * 4 + x) * 4;
                src[off] = u8::try_from(x * 10 + y).unwrap();
                src[off + 1] = u8::try_from(x * 10 + y + 1).unwrap();
                src[off + 2] = u8::try_from(x * 10 + y + 2).unwrap();
                src[off + 3] = 255;
            }
        }
        let image = Image::from_raster_data(&info, &src, 16).unwrap();

        // Read a 2x2 subset at offset (1, 1) as BGRA.
        let dst_info = ImageInfo::new(2, 2, ColorType::Bgra8888, AlphaType::Premul);
        let mut dst = vec![0u8; 16];
        assert!(image.read_pixels(&dst_info, &mut dst, 8, 1, 1));

        // Expected: subset(1,1) = src pixel (1,1) = (r=11, g=12, b=13, a=255)
        // BGRA form = (13, 12, 11, 255).
        assert_eq!(dst[0..4], [13, 12, 11, 255]);
        // subset(1,2) = src (2,1) = (r=21, g=22, b=23) => BGRA (23, 22, 21, 255).
        assert_eq!(dst[4..8], [23, 22, 21, 255]);
        // subset(2,1) = src (1,2) = (r=12, g=13, b=14) => BGRA (14, 13, 12, 255).
        assert_eq!(dst[8..12], [14, 13, 12, 255]);
        assert_eq!(dst[12..16], [24, 23, 22, 255]);
    }

    #[test]
    fn test_read_pixels_alpha_type_conversion() {
        // Source image: RGBA Unpremul (50, 100, 150, 128).
        // After premultiplication: c * a/255 = 25, 50, 75.
        let info = ImageInfo::new(1, 1, ColorType::Rgba8888, AlphaType::Unpremul);
        let src = vec![50, 100, 150, 128];
        let image = Image::from_raster_data(&info, &src, 4).unwrap();

        let dst_info = ImageInfo::new(1, 1, ColorType::Rgba8888, AlphaType::Premul);
        let mut dst = vec![0u8; 4];
        assert!(image.read_pixels(&dst_info, &mut dst, 4, 0, 0));

        assert_eq!(dst[0], 25);
        assert_eq!(dst[1], 50);
        assert_eq!(dst[2], 75);
        assert_eq!(dst[3], 128);
    }

    #[test]
    fn test_make_with_filter_offset_shifts_pixels() {
        // A red pixel in a 3x3 black field.
        let info = ImageInfo::new(3, 3, ColorType::Rgba8888, AlphaType::Premul);
        let mut pixels = vec![0u8; 3 * 3 * 4];
        // Set center pixel (1,1) to red.
        let center_off = (3 + 1) * 4;
        pixels[center_off] = 255;
        pixels[center_off + 3] = 255;
        let image = Image::from_raster_data(&info, &pixels, 12).unwrap();

        // Offset by +1 in both axes: red should land at (2, 2).
        let filter = skia_rs_paint::OffsetImageFilter::new(1.0, 1.0, None);
        let filtered = image.make_with_filter(&filter).unwrap();
        assert_eq!(filtered.dimensions(), (3, 3));

        let color = filtered.read_pixel(2, 2).unwrap();
        assert!((color.r - 1.0).abs() < 1e-3);

        // Original center (1, 1) should now be black (clamp-to-edge fill
        // comes from outside the left/top edge, which is also black).
        let center = filtered.read_pixel(1, 1).unwrap();
        assert!(center.r < 0.01);
    }

    #[test]
    fn test_read_pixels_rejects_out_of_bounds() {
        let image = Image::from_color(4, 4, 0xFF_FF0000).unwrap();
        let dst_info = ImageInfo::new(4, 4, ColorType::Bgra8888, AlphaType::Premul);
        let mut dst = vec![0u8; 64];
        // Negative src_x.
        assert!(!image.read_pixels(&dst_info, &mut dst, 16, -1, 0));
        // Subset exceeds image width.
        assert!(!image.read_pixels(&dst_info, &mut dst, 16, 1, 0));
    }

    /// Unique IDs come from a monotonic counter, not a pointer: two distinct
    /// images always differ, and a clone shares the source's ID.
    #[test]
    fn test_unique_id_is_monotonic_not_pointer() {
        let a = Image::from_color(2, 2, 0xFF_FF0000).unwrap();
        let b = Image::from_color(2, 2, 0xFF_FF0000).unwrap();
        assert_ne!(a.unique_id(), b.unique_id(), "distinct images differ");
        assert_eq!(a.clone().unique_id(), a.unique_id(), "clone shares ID");

        // Drop an image and allocate another; a pointer-based ID could
        // recycle the freed address and collide. A monotonic counter cannot.
        let id_a = a.unique_id();
        drop(a);
        let c = Image::from_color(2, 2, 0xFF_FF0000).unwrap();
        assert_ne!(c.unique_id(), id_a);
    }

    /// Nearest-neighbor sampling uses pixel centers
    /// (`floor((dst + 0.5) * scale)`). Downscaling a 4x1 source
    /// [10,20,30,40] to 2x1 must pick the *center* source pixels: column 0
    /// maps to `floor(0.5 * 2) = 1` (value 20) and column 1 to
    /// `floor(1.5 * 2) = 3` (value 40). The old top-left mapping
    /// (`floor(dst * scale)`) would instead pick indices 0 and 2 (10 and 30).
    #[test]
    fn test_nearest_samples_pixel_centers() {
        let info = ImageInfo::new(4, 1, ColorType::Rgba8888, AlphaType::Opaque);
        let pixels = vec![
            10, 10, 10, 255, //
            20, 20, 20, 255, //
            30, 30, 30, 255, //
            40, 40, 40, 255,
        ];
        let src = Image::from_raster_data_owned(info, pixels, 16).unwrap();
        let scaled = src
            .make_scaled_with(2, 1, SamplingOptions::Nearest)
            .unwrap();
        let px = scaled.peek_pixels().unwrap();
        assert_eq!(px[0], 20, "col 0 -> src index 1");
        assert_eq!(px[4], 40, "col 1 -> src index 3");
    }

    /// Filtered scaling must operate in premultiplied space: a fully
    /// transparent texel's (arbitrary) color must not bleed into an adjacent
    /// opaque texel. Source: [opaque red | transparent green(garbage)].
    /// Bilinear downscale-to-average must keep the surviving color pure red,
    /// not a red/green mix.
    #[test]
    fn test_linear_filters_in_premul_space() {
        let info = ImageInfo::new(2, 1, ColorType::Rgba8888, AlphaType::Unpremul);
        // Left: opaque red. Right: transparent but with green stored in RGB
        // (as could occur from an unpremultiplied source).
        let pixels = vec![255, 0, 0, 255, 0, 255, 0, 0];
        let src = Image::from_raster_data_owned(info, pixels, 8).unwrap();
        // Downscale to 1x1: the single output blends both texels. In premul
        // space the transparent texel contributes no color, so the result is
        // red at half alpha; unpremultiplied that is pure red.
        let scaled = src.make_scaled_with(1, 1, SamplingOptions::Linear).unwrap();
        let px = scaled.peek_pixels().unwrap();
        assert_eq!(px[1], 0, "no green bleed from transparent texel");
        assert_eq!(px[2], 0, "blue stays zero");
        assert!(px[0] > 200, "red survives, got {}", px[0]);
    }

    // ---- Separable resampler working memory -----------------------------

    #[test]
    fn test_separable_plan_picks_the_smaller_intermediate() {
        // Tall source, square target: vertical first (dst_h * src_w).
        assert_eq!(
            separable_plan(1, 16_000_000, 4096, 4096, 4),
            Some((PassOrder::VerticalFirst, 4096 * 4))
        );
        // Wide source: horizontal first (src_h * dst_w).
        assert_eq!(
            separable_plan(16_000_000, 1, 4096, 4096, 4),
            Some((PassOrder::HorizontalFirst, 4096 * 4))
        );
        // Ties keep the historical horizontal-first order.
        assert_eq!(
            separable_plan(8, 8, 4, 4, 4),
            Some((PassOrder::HorizontalFirst, 8 * 4 * 4))
        );
        // One order overflows: the other is used. Both overflow: None.
        assert_eq!(
            separable_plan(1, usize::MAX, 2, 2, 4),
            Some((PassOrder::VerticalFirst, 8))
        );
        assert_eq!(separable_plan(usize::MAX, usize::MAX, 2, 2, 4), None);
    }

    /// Regression: the intermediate was always `src_h * dst_w` f32s from an
    /// infallible `vec!`, so a 1 x 200000 strip scaled to 512 x 512 asked
    /// for ~400 MB (and a 16M-tall strip for a terabyte, aborting the
    /// process). Vertical-first needs 512 samples.
    #[test]
    fn test_cubic_scale_of_tall_strip_uses_small_intermediate() {
        // Pin the pass order this test is about: the vertical-first plan
        // needs a 512-sample intermediate; horizontal-first would need
        // 200000 * 512 samples and must not be chosen.
        assert_eq!(
            separable_plan(1, 200_000, 512, 512, 1),
            Some((PassOrder::VerticalFirst, 512))
        );
        let info = ImageInfo::new(1, 200_000, ColorType::Alpha8, AlphaType::Premul);
        let image = Image::from_raster_data_owned(info, vec![200u8; 200_000], 1).unwrap();
        for sampling in [SamplingOptions::Mitchell, SamplingOptions::Lanczos3] {
            let scaled = image.make_scaled_with(512, 512, sampling).unwrap();
            assert_eq!(scaled.dimensions(), (512, 512));
            let px = scaled.peek_pixels().unwrap();
            assert_eq!(px.len(), 512 * 512);
            assert!(px.iter().all(|&v| v.abs_diff(200) <= 1), "{sampling:?}");
        }
    }

    /// The vertical-first code path is checked against the long-standing
    /// horizontal-first one: resampling the transposed image vertical-first
    /// must give the transpose of the horizontal-first result.
    #[test]
    fn test_separable_pass_orders_agree() {
        let (w, h) = (6usize, 5usize);
        let src: Vec<u8> = (0..w * h * 4)
            .map(|i| u8::try_from((i * 37 + 11) % 256).unwrap())
            .collect();
        let run = |src_w: usize, src_h: usize, dst_w: usize, dst_h: usize, data: &[u8]| {
            let mut out = vec![0u8; dst_w * dst_h * 4];
            resample_separable(
                data,
                src_w,
                src_h,
                src_w * 4,
                4,
                &mut out,
                dst_w,
                dst_h,
                dst_w * 4,
                SamplingOptions::CatmullRom,
            )
            .unwrap();
            out
        };
        // 6x5 -> 3x9 is horizontal-first (5*3 < 9*6).
        assert_eq!(
            separable_plan(w, h, 3, 9, 4).unwrap().0,
            PassOrder::HorizontalFirst
        );
        let direct = run(w, h, 3, 9, &src);
        // Transposed problem (5x6 -> 9x3) is vertical-first and must give
        // the transposed result.
        let mut transposed = vec![0u8; w * h * 4];
        for y in 0..h {
            for x in 0..w {
                let (from, to) = ((y * w + x) * 4, (x * h + y) * 4);
                transposed[to..to + 4].copy_from_slice(&src[from..from + 4]);
            }
        }
        assert_eq!(
            separable_plan(h, w, 9, 3, 4).unwrap().0,
            PassOrder::VerticalFirst
        );
        let swapped = run(h, w, 9, 3, &transposed);
        for y in 0..9usize {
            for x in 0..3usize {
                for c in 0..4usize {
                    let a = direct[(y * 3 + x) * 4 + c];
                    let b = swapped[(x * 9 + y) * 4 + c];
                    assert!(a.abs_diff(b) <= 1, "({x},{y}) c{c}: {a} vs {b}");
                }
            }
        }
    }

    /// Tap tables are allocated fallibly too.
    #[test]
    fn test_build_taps_reports_unallocatable_tables() {
        assert!(build_taps(4, usize::MAX / 2, SamplingOptions::Lanczos3).is_none());
        let taps = build_taps(4, 8, SamplingOptions::Mitchell).unwrap();
        assert_eq!(taps.tap_count, 4);
        assert_eq!(taps.indices.len(), 32);
    }

    // ---- Layout validation ----------------------------------------------

    /// A row stride narrower than one row makes rows alias each other;
    /// Skia rejects it and so must the raster constructors.
    #[test]
    fn test_from_raster_rejects_row_bytes_below_minimum() {
        let info = ImageInfo::new(4, 4, ColorType::Rgba8888, AlphaType::Premul);
        let pixels = vec![0u8; 4 * 4 * 4];
        assert!(Image::from_raster_data(&info, &pixels, 15).is_none());
        assert!(Image::from_raster_data(&info, &pixels, 0).is_none());
        assert!(Image::from_raster_data_owned(info.clone(), pixels.clone(), 15).is_none());
        assert!(Image::from_raster_data(&info, &pixels, 16).is_some());
    }

    /// A hostile row stride must not overflow the size computation and
    /// thereby pass the buffer-length check.
    #[test]
    fn test_compute_byte_size_saturates() {
        let info = ImageInfo::new(4, 3, ColorType::Rgba8888, AlphaType::Premul);
        assert_eq!(info.compute_byte_size(16), 48);
        assert_eq!(info.compute_byte_size(usize::MAX), usize::MAX);
        assert_eq!(info.compute_byte_size(usize::MAX / 2 + 1), usize::MAX);
        assert!(Image::from_raster_data(&info, &[0u8; 48], usize::MAX).is_none());
        assert!(Image::from_raster_data(&info, &[0u8; 48], usize::MAX / 2 + 1).is_none());

        let huge = ImageInfo::new(i32::MAX, i32::MAX, ColorType::RgbaF32, AlphaType::Premul);
        assert_eq!(huge.compute_byte_size(huge.min_row_bytes()), usize::MAX);
    }

    /// `from_color` with dimensions whose byte size cannot be represented
    /// or allocated returns `None` rather than overflowing or aborting.
    #[test]
    fn test_from_color_huge_dimensions_returns_none() {
        assert!(Image::from_color(i32::MAX, i32::MAX, 0xFF_FF0000).is_none());
        assert!(Image::from_color(i32::MAX, 1 << 30, 0xFF_FF0000).is_none());
        assert!(Image::from_color(0, 10, 0xFF_FF0000).is_none());
    }

    /// `from_color` advertises `Premul`, so a translucent color must be
    /// stored premultiplied (r <= a), not as raw unpremultiplied bytes.
    #[test]
    fn test_from_color_premultiplies() {
        let image = Image::from_color(2, 1, 0x80_FF0000).unwrap();
        assert_eq!(image.alpha_type(), AlphaType::Premul);
        assert_eq!(
            image.peek_pixels().unwrap(),
            &[128, 0, 0, 128, 128, 0, 0, 128]
        );

        // Opaque colors are unchanged: ARGB 0xFF112233 -> R, G, B, A bytes.
        let opaque = Image::from_color(1, 1, 0xFF_112233).unwrap();
        assert_eq!(opaque.peek_pixels().unwrap(), &[0x11, 0x22, 0x33, 0xFF]);
    }

    // ---- Overflowing coordinates ----------------------------------------

    #[test]
    fn test_read_pixels_rejects_overflowing_offsets() {
        let image = Image::from_color(4, 4, 0xFF_FF0000).unwrap();
        let mut dst = vec![0u8; 4 * 4 * 4];
        for dst_type in [ColorType::Rgba8888, ColorType::Bgra8888] {
            let dst_info = ImageInfo::new(1, 1, dst_type, AlphaType::Premul);
            assert!(!image.read_pixels(&dst_info, &mut dst, 4, i32::MAX, 0));
            assert!(!image.read_pixels(&dst_info, &mut dst, 4, 0, i32::MAX));
            let wide = ImageInfo::new(i32::MAX, 1, dst_type, AlphaType::Premul);
            assert!(!image.read_pixels(&wide, &mut dst, 4, 1, 0));
        }
        assert!(dst.iter().all(|&b| b == 0), "nothing written on failure");
    }

    #[test]
    fn test_make_subset_rejects_overflowing_rect() {
        let image = Image::from_color(300, 4, 0xFF_FF0000).unwrap();
        // x = 200, w saturates near i32::MAX: x + w overflows i32.
        assert!(
            image
                .make_subset(&Rect::from_xywh(200.0, 0.0, 3.0e9, 1.0))
                .is_none()
        );
        assert!(
            image
                .make_subset(&Rect::from_xywh(0.0, 200.0, 1.0, 3.0e9))
                .is_none()
        );
        assert!(
            image
                .make_subset(&Rect::new(f32::NAN, f32::NAN, f32::NAN, f32::NAN))
                .is_none()
        );
        // An in-range subset still works and copies the right pixels.
        let ok = image
            .make_subset(&Rect::from_xywh(298.0, 2.0, 2.0, 2.0))
            .unwrap();
        assert_eq!(ok.dimensions(), (2, 2));
        assert_eq!(&ok.peek_pixels().unwrap()[0..4], &[255, 0, 0, 255]);
    }

    // ---- Color space propagation ----------------------------------------

    /// Derived images keep the source's color space instead of silently
    /// becoming untagged.
    #[test]
    fn test_derived_images_keep_color_space() {
        let mut info = ImageInfo::new(4, 4, ColorType::Rgba8888, AlphaType::Premul);
        info.color_space = Some(ColorSpace::display_p3());
        let image = Image::from_raster_data_owned(info, vec![255u8; 64], 16).unwrap();
        let expected = image.color_space().cloned();
        assert!(expected.is_some());

        let subset = image
            .make_subset(&Rect::from_xywh(1.0, 1.0, 2.0, 2.0))
            .unwrap();
        assert_eq!(subset.color_space().cloned(), expected);

        for sampling in [SamplingOptions::Nearest, SamplingOptions::Linear] {
            let scaled = image.make_scaled_with(2, 2, sampling).unwrap();
            assert_eq!(scaled.color_space().cloned(), expected);
        }

        let filter = skia_rs_paint::OffsetImageFilter::new(0.0, 0.0, None);
        let filtered = image.make_with_filter(&filter).unwrap();
        assert_eq!(filtered.color_space().cloned(), expected);
    }

    // ---- Filtered scaling of non-byte-per-channel formats ---------------

    /// The cubic resampler's 4-channel accumulator cannot hold an 8-byte
    /// `RgbaF16` pixel (it used to index out of bounds); such formats fall
    /// back to nearest-neighbor, which copies whole pixels intact.
    #[test]
    fn test_scaled_f16_does_not_panic_and_keeps_pixels_whole() {
        let info = ImageInfo::new(2, 1, ColorType::RgbaF16, AlphaType::Premul);
        let a = [1u8, 2, 3, 4, 5, 6, 7, 8];
        let b = [11u8, 12, 13, 14, 15, 16, 17, 18];
        let mut pixels = a.to_vec();
        pixels.extend_from_slice(&b);
        let image = Image::from_raster_data_owned(info, pixels, 16).unwrap();

        for sampling in [
            SamplingOptions::Linear,
            SamplingOptions::Mitchell,
            SamplingOptions::CatmullRom,
            SamplingOptions::Lanczos3,
        ] {
            let scaled = image.make_scaled_with(4, 2, sampling).unwrap();
            assert_eq!(scaled.dimensions(), (4, 2));
            for px in scaled.peek_pixels().unwrap().as_chunks::<8>().0 {
                assert!(
                    *px == a || *px == b,
                    "{sampling:?} produced a blended pixel {px:?}"
                );
            }
        }
    }

    /// Packed 16-bit pixels must never be blended byte-wise: every output
    /// pixel of a filtered `Rgb565` scale is one of the source pixels.
    #[test]
    fn test_scaled_rgb565_is_not_blended_bytewise() {
        let info = ImageInfo::new(2, 1, ColorType::Rgb565, AlphaType::Opaque);
        let red = [0x00u8, 0xF8];
        let green_blue = [0xFFu8, 0x07];
        let image = Image::from_raster_data_owned(info, vec![0x00, 0xF8, 0xFF, 0x07], 4).unwrap();
        let scaled = image
            .make_scaled_with(4, 1, SamplingOptions::Linear)
            .unwrap();
        for px in scaled.peek_pixels().unwrap().as_chunks::<2>().0 {
            assert!(*px == red || *px == green_blue, "blended pixel {px:?}");
        }
    }

    /// Premultiplying the working copy for a filtered scale must respect
    /// the row stride: with padded rows the 4-byte premultiply walk used to
    /// fall out of phase, leaving later rows unpremultiplied (and then
    /// "unpremultiplied" a second time on the way out).
    #[test]
    fn test_linear_scale_honors_padded_row_bytes() {
        let info = ImageInfo::new(1, 2, ColorType::Rgba8888, AlphaType::Unpremul);
        // row_bytes = 6: two bytes of padding after each 4-byte pixel.
        let pixels = vec![
            255, 0, 0, 255, 9, 9, // row 0: opaque red + padding
            0, 100, 0, 128, 9, 9, // row 1: half-transparent green + padding
        ];
        let image = Image::from_raster_data_owned(info, pixels, 6).unwrap();
        // Identity-size linear scale: output must match the source pixels.
        let scaled = image
            .make_scaled_with(1, 2, SamplingOptions::Linear)
            .unwrap();
        let px = scaled.peek_pixels().unwrap();
        assert_eq!(&px[0..4], &[255, 0, 0, 255]);
        assert!(px[5].abs_diff(100) <= 2, "green stays ~100, got {}", px[5]);
        assert_eq!(px[7], 128);
    }
}
