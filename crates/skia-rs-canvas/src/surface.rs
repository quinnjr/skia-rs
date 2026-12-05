//! Surface backing store for canvas.

use crate::Canvas;
use crate::raster::PixelBuffer;
#[cfg(feature = "codec")]
use skia_rs_codec::Image;
use skia_rs_core::pixel::{ImageInfo, SurfaceProps};
#[cfg(feature = "codec")]
use skia_rs_core::{AlphaType, IRect};

/// A surface is a backing store for a canvas.
pub struct Surface {
    info: ImageInfo,
    #[allow(dead_code)]
    props: SurfaceProps,
    buffer: PixelBuffer,
}

impl Surface {
    /// Create a raster surface.
    ///
    /// The backing [`PixelBuffer`] always stores premultiplied pixels in
    /// RGBA byte order, regardless of the surface's declared color type.
    /// `Bgra8888` is accepted (needed for `ColorType::n32()` on Windows,
    /// which resolves to `Bgra8888`): the buffer stays RGBA internally, and
    /// R/B are swapped when copying out via
    /// [`make_image_snapshot`](Self::make_image_snapshot) or
    /// [`make_image_snapshot_subset`](Self::make_image_snapshot_subset), so
    /// those snapshots observe the declared BGRA byte order. [`pixels`]
    /// stays a zero-copy view of the physical (RGBA) buffer regardless of
    /// declared color type — see its docs. Other color types are rejected
    /// (returns `None`) rather than silently mislabeled, matching
    /// `SkSurface::MakeRaster` returning null for an unsupported
    /// [`ImageInfo`].
    ///
    /// [`pixels`]: Self::pixels
    #[must_use]
    pub fn new_raster(info: &ImageInfo, props: Option<&SurfaceProps>) -> Option<Self> {
        use skia_rs_core::ColorType;

        if info.is_empty() {
            return None;
        }

        // 8888 formats only (the buffer is 4 bytes/pixel). Rgba8888 and
        // Srgba8888 match the buffer's native RGBA byte order exactly;
        // Bgra8888 is accepted too, with R/B swapped when snapshotting (see
        // `make_image_snapshot`). Narrower/wider formats are not backed by
        // this buffer.
        if !matches!(
            info.color_type,
            ColorType::Rgba8888 | ColorType::Srgba8888 | ColorType::Bgra8888
        ) {
            return None;
        }

        // Fails cleanly (None) when the byte size overflows or the
        // allocation cannot be satisfied, instead of aborting.
        let buffer = PixelBuffer::try_new(info.width(), info.height())?;

        Some(Self {
            info: info.clone(),
            props: props.copied().unwrap_or_default(),
            buffer,
        })
    }

    /// Create a raster surface with specified dimensions using RGBA8888 format.
    #[must_use]
    pub fn new_raster_n32_premul(width: i32, height: i32) -> Option<Self> {
        use skia_rs_core::{AlphaType, ColorType};

        let info = ImageInfo::new(width, height, ColorType::Rgba8888, AlphaType::Premul).ok()?;
        Self::new_raster(&info, None)
    }

    /// Get the image info.
    #[inline]
    #[must_use]
    pub const fn info(&self) -> &ImageInfo {
        &self.info
    }

    /// Get the width.
    #[inline]
    #[must_use]
    pub const fn width(&self) -> i32 {
        self.info.width()
    }

    /// Get the height.
    #[inline]
    #[must_use]
    pub const fn height(&self) -> i32 {
        self.info.height()
    }

    /// Get a canvas for drawing.
    ///
    /// The returned canvas renders directly into this surface's pixel
    /// buffer. Borrowing is mutable because every draw mutates pixels.
    pub fn canvas(&mut self) -> Canvas<'_> {
        Canvas::new_raster(&mut self.buffer)
    }

    /// Get a raster canvas that can actually draw pixels.
    ///
    /// Historically this was the only working canvas on `Surface`. It now
    /// returns the same [`Canvas`] as [`canvas`](Self::canvas); the alias is
    /// kept for source compatibility.
    #[allow(deprecated)]
    pub fn raster_canvas(&mut self) -> RasterCanvas<'_> {
        Canvas::new_raster(&mut self.buffer)
    }

    /// Get access to the pixel data.
    ///
    /// This is a zero-copy view of the *physical* backing buffer, which is
    /// always laid out in RGBA byte order (see [`new_raster`](Self::new_raster)),
    /// regardless of the surface's declared [`ColorType`](skia_rs_core::ColorType).
    /// For a `Bgra8888` surface, callers that need bytes in the *declared*
    /// byte order should use [`make_image_snapshot`](Self::make_image_snapshot)
    /// or [`make_image_snapshot_subset`](Self::make_image_snapshot_subset),
    /// which perform the R/B swap on the copied-out bytes.
    #[must_use]
    pub fn pixels(&self) -> &[u8] {
        &self.buffer.pixels
    }

    /// Get mutable access to the pixel data.
    ///
    /// Physical RGBA byte order; see [`pixels`](Self::pixels).
    pub fn pixels_mut(&mut self) -> &mut [u8] {
        &mut self.buffer.pixels
    }

    /// Consume the surface and return its pixel data without copying it.
    ///
    /// Physical RGBA byte order with [`row_bytes`](Self::row_bytes) bytes per
    /// row; see [`pixels`](Self::pixels).
    #[must_use]
    pub fn into_pixels(self) -> Vec<u8> {
        self.buffer.pixels
    }

    /// Get the row bytes.
    #[must_use]
    pub const fn row_bytes(&self) -> usize {
        self.buffer.stride
    }

    /// Get the pixel buffer.
    #[must_use]
    pub const fn pixel_buffer(&self) -> &PixelBuffer {
        &self.buffer
    }

    /// Get mutable pixel buffer.
    pub const fn pixel_buffer_mut(&mut self) -> &mut PixelBuffer {
        &mut self.buffer
    }

    /// Create a snapshot of the surface as an immutable image.
    ///
    /// The returned image shares pixel data with the surface when possible.
    #[cfg(feature = "codec")]
    #[must_use]
    pub fn make_image_snapshot(&self) -> Option<Image> {
        use skia_rs_core::AlphaType;

        let mut pixels = self.buffer.pixels.clone();
        let row_bytes = self.buffer.stride;

        // The buffer stores premultiplied pixels. If the surface's declared
        // alpha type is Unpremul, deliver unpremultiplied bytes on snapshot.
        if self.info.alpha_type == AlphaType::Unpremul {
            skia_rs_core::unpremultiply_in_place(&mut pixels);
        }

        // The buffer is always physically RGBA order; if the surface is
        // declared Bgra8888, swap R/B so the snapshot's bytes match its
        // declared color type. Swap is order-only (it only touches bytes 0
        // and 2 of each pixel), so it composes independently of the
        // premul/unpremul conversion above.
        if self.info.color_type == skia_rs_core::ColorType::Bgra8888 {
            skia_rs_core::swizzle_rb_in_place(&mut pixels);
        }

        // Carry the surface's true color/alpha type into the snapshot.
        let codec_info = skia_rs_codec::ImageInfo::new(
            self.info.width(),
            self.info.height(),
            self.info.color_type,
            self.info.alpha_type,
        );

        Image::from_raster_data_owned(codec_info, pixels, row_bytes)
    }

    /// Create a snapshot of a subset of the surface.
    #[cfg(feature = "codec")]
    #[must_use]
    pub fn make_image_snapshot_subset(&self, subset: &IRect) -> Option<Image> {
        // Validate subset bounds
        if subset.is_empty()
            || subset.left < 0
            || subset.top < 0
            || subset.right > self.width()
            || subset.bottom > self.height()
        {
            return None;
        }

        // The subset lies inside the surface, so every quantity below is
        // non-negative and bounded by the (already allocated) surface size;
        // all index math is done in `usize`.
        let width = subset.width();
        let height = subset.height();
        let width_usize = usize::try_from(width).ok()?;
        let height_usize = usize::try_from(height).ok()?;
        let left = usize::try_from(subset.left).ok()?;
        let top = usize::try_from(subset.top).ok()?;
        let row_bytes = width_usize.checked_mul(4)?;
        let mut pixels = vec![0u8; height_usize.checked_mul(row_bytes)?];

        // Copy subset rows (premultiplied, RGBA order).
        if row_bytes > 0 {
            for (y, dst_row) in pixels.chunks_exact_mut(row_bytes).enumerate() {
                let src_start = (top + y) * self.buffer.stride + left * 4;
                let src_row = self.buffer.pixels.get(src_start..src_start + row_bytes)?;
                dst_row.copy_from_slice(src_row);
            }
        }

        // Deliver unpremultiplied bytes when the surface is Unpremul.
        if self.info.alpha_type == AlphaType::Unpremul {
            skia_rs_core::unpremultiply_in_place(&mut pixels);
        }

        // Swap R/B for a Bgra8888-declared surface; see the equivalent step
        // in `make_image_snapshot` for why order doesn't matter here.
        if self.info.color_type == skia_rs_core::ColorType::Bgra8888 {
            skia_rs_core::swizzle_rb_in_place(&mut pixels);
        }

        // Carry the surface's true color/alpha type into the snapshot.
        let info = skia_rs_codec::ImageInfo::new(
            width,
            height,
            self.info.color_type,
            self.info.alpha_type,
        );
        Image::from_raster_data_owned(info, pixels, row_bytes)
    }
}

// =============================================================================
// GPU Surface Abstraction
// =============================================================================

/// Backend type for GPU surfaces.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum GpuBackendType {
    /// OpenGL backend.
    OpenGL,
    /// Vulkan backend.
    Vulkan,
    /// Metal backend (macOS/iOS).
    Metal,
    /// Direct3D 11 backend (Windows).
    Direct3D11,
    /// Direct3D 12 backend (Windows).
    Direct3D12,
    /// Dawn/WebGPU backend.
    Dawn,
}

/// GPU surface capabilities.
#[derive(Debug, Clone, Default)]
pub struct GpuSurfaceCapabilities {
    /// Maximum texture size.
    pub max_texture_size: u32,
    /// Whether MSAA is supported.
    pub msaa_supported: bool,
    /// Maximum MSAA sample count.
    pub max_msaa_samples: u32,
    /// Whether sRGB framebuffers are supported.
    pub srgb_framebuffer: bool,
    /// Whether floating-point framebuffers are supported.
    pub float_framebuffer: bool,
}

/// GPU context for creating GPU surfaces.
pub trait GpuContext: Send + Sync {
    /// Get the backend type.
    fn backend_type(&self) -> GpuBackendType;

    /// Get surface capabilities.
    fn capabilities(&self) -> GpuSurfaceCapabilities;

    /// Create a GPU surface with the given dimensions.
    fn create_surface(
        &self,
        width: i32,
        height: i32,
        info: &ImageInfo,
    ) -> Option<Box<dyn GpuSurface>>;

    /// Flush all pending GPU operations.
    fn flush(&self);

    /// Finish all pending GPU operations (blocking).
    fn finish(&self);

    /// Reset the context state.
    fn reset(&self);
}

/// A GPU-backed surface.
pub trait GpuSurface: Send + Sync {
    /// Get the image info.
    fn info(&self) -> &ImageInfo;

    /// Get the width.
    fn width(&self) -> i32;

    /// Get the height.
    fn height(&self) -> i32;

    /// Read pixels from the GPU surface into a buffer.
    fn read_pixels(&self, dst: &mut [u8], dst_row_bytes: usize, src_x: i32, src_y: i32) -> bool;

    /// Write pixels to the GPU surface from a buffer.
    fn write_pixels(&mut self, src: &[u8], src_row_bytes: usize, dst_x: i32, dst_y: i32) -> bool;

    /// Flush pending drawing operations.
    fn flush(&mut self);

    /// Create an image snapshot.
    #[cfg(feature = "codec")]
    fn make_image_snapshot(&self) -> Option<Image>;
}

// =============================================================================
// Back-compat RasterCanvas alias.
//
// The old split between `Canvas` (stub) and `RasterCanvas` (real) has been
// unified into `Canvas<'a>` with a `Backing` enum. `RasterCanvas` is kept as
// an alias so existing callers keep building. Prefer `Canvas` in new code.
// =============================================================================

/// A raster-backed canvas.
///
/// Alias for [`Canvas`] with a raster [`Backing`](crate::Backing). Prefer
/// using [`Canvas`] directly.
///
/// [`Canvas`]: crate::Canvas
#[deprecated(
    since = "0.2.4",
    note = "Use `skia_rs_canvas::Canvas` directly; obtain one via `Surface::canvas` or `Canvas::new_raster`"
)]
pub type RasterCanvas<'a> = crate::Canvas<'a>;

#[cfg(test)]
mod tests {
    use super::*;
    use skia_rs_core::{AlphaType, Color, ColorType, IRect, Point, Rect};
    use skia_rs_paint::{BlendMode, Paint, Style};

    #[test]
    fn test_surface_new_raster() {
        let info = ImageInfo::new(100, 100, ColorType::Rgba8888, AlphaType::Premul).unwrap();
        let surface = Surface::new_raster(&info, None).unwrap();
        assert_eq!(surface.width(), 100);
        assert_eq!(surface.height(), 100);
    }

    #[test]
    fn test_into_pixels_returns_the_drawn_buffer() {
        let mut surface = Surface::new_raster_n32_premul(3, 2).unwrap();
        surface.pixels_mut()[4..8].copy_from_slice(&[1, 2, 3, 4]);
        let expected = surface.pixels().to_vec();
        let pixels = surface.into_pixels();
        assert_eq!(pixels.len(), 3 * 2 * 4);
        assert_eq!(pixels, expected);
    }

    #[test]
    fn test_new_raster_rejects_unsupported_color_type() {
        // The RGBA-ordered PixelBuffer can only represent RGBA-order 8888.
        // Unsupported color types must be rejected explicitly (not silently
        // mislabeled), per SkSurface::MakeRaster returning null.
        let bad = ImageInfo::new(4, 4, ColorType::Rgb565, AlphaType::Premul).unwrap();
        assert!(Surface::new_raster(&bad, None).is_none());
        let ok = ImageInfo::new(4, 4, ColorType::Rgba8888, AlphaType::Premul).unwrap();
        assert!(Surface::new_raster(&ok, None).is_some());
    }

    #[cfg(feature = "codec")]
    #[test]
    fn test_snapshot_carries_true_alpha_type() {
        // A snapshot must carry the surface's declared color/alpha type, not a
        // hardcoded Premul.
        let info = ImageInfo::new(4, 4, ColorType::Rgba8888, AlphaType::Unpremul).unwrap();
        let mut surface = Surface::new_raster(&info, None).unwrap();
        surface.canvas().clear(Color::from_argb(255, 10, 20, 30));
        let img = surface.make_image_snapshot().unwrap();
        assert_eq!(img.info().alpha_type, AlphaType::Unpremul);
        let sub = surface
            .make_image_snapshot_subset(&IRect::new(0, 0, 2, 2))
            .unwrap();
        assert_eq!(sub.info().color_type, ColorType::Rgba8888);
        assert_eq!(sub.info().alpha_type, AlphaType::Unpremul);
    }

    #[test]
    fn test_huge_surface_fails_cleanly() {
        // i32::MAX x i32::MAX cannot be allocated: both constructors must
        // report failure instead of panicking or aborting the process.
        assert!(PixelBuffer::try_new(i32::MAX, i32::MAX).is_none());
        assert!(Surface::new_raster_n32_premul(i32::MAX, i32::MAX).is_none());
        // The infallible constructor degrades to an empty buffer.
        let empty = PixelBuffer::new(i32::MAX, i32::MAX);
        assert_eq!((empty.width, empty.height), (0, 0));
        assert_eq!(empty.pixels.len(), 0);
        assert!(empty.get_pixel(0, 0).is_none());
    }

    #[cfg(feature = "codec")]
    #[test]
    fn test_snapshot_subset_copies_the_right_pixels() {
        let mut surface = Surface::new_raster_n32_premul(8, 8).unwrap();
        {
            let mut canvas = surface.canvas();
            canvas.clear(Color::from_argb(255, 0, 0, 0));
            let mut paint = Paint::new();
            paint.set_color32(Color::from_argb(255, 10, 20, 30));
            canvas.draw_rect(&Rect::from_xywh(4.0, 2.0, 2.0, 2.0), &paint);
        }
        let sub = surface
            .make_image_snapshot_subset(&IRect::new(4, 2, 7, 5))
            .unwrap();
        let px = sub.peek_pixels().unwrap();
        assert_eq!(px.len(), 3 * 3 * 4);
        // (0, 0) of the subset is surface (4, 2): inside the rect.
        assert_eq!(&px[0..4], &[10, 20, 30, 255]);
        // (2, 0) of the subset is surface (6, 2): outside the rect (black).
        assert_eq!(&px[8..12], &[0, 0, 0, 255]);
        // (1, 2) of the subset is surface (5, 4): below the rect.
        assert_eq!(&px[(2 * 3 + 1) * 4..(2 * 3 + 1) * 4 + 4], &[0, 0, 0, 255]);
        // Empty / inverted subsets are rejected.
        assert!(
            surface
                .make_image_snapshot_subset(&IRect::new(5, 5, 2, 2))
                .is_none()
        );
    }

    #[test]
    fn test_surface_new_raster_n32() {
        let surface = Surface::new_raster_n32_premul(200, 150).unwrap();
        assert_eq!(surface.width(), 200);
        assert_eq!(surface.height(), 150);
    }

    #[test]
    fn test_raster_canvas_clear() {
        let mut surface = Surface::new_raster_n32_premul(100, 100).unwrap();
        {
            let mut canvas = surface.canvas();
            canvas.clear(Color::from_argb(255, 255, 0, 0));
        }

        let pixels = surface.pixels();
        assert_eq!(pixels[0], 255);
        assert_eq!(pixels[1], 0);
        assert_eq!(pixels[2], 0);
        assert_eq!(pixels[3], 255);
    }

    #[test]
    fn test_raster_canvas_draw_rect() {
        let mut surface = Surface::new_raster_n32_premul(100, 100).unwrap();
        {
            let mut canvas = surface.canvas();
            canvas.clear(Color::from_argb(255, 255, 255, 255));

            let mut paint = Paint::new();
            paint.set_color32(Color::from_argb(255, 0, 0, 255));
            paint.set_style(Style::Fill);

            canvas.draw_rect(&Rect::from_xywh(10.0, 10.0, 30.0, 30.0), &paint);
        }

        let buffer = surface.pixel_buffer();
        let pixel = buffer.get_pixel(20, 20).unwrap();
        assert_eq!(pixel.blue(), 255);
    }

    #[test]
    fn test_raster_canvas_draw_circle() {
        let mut surface = Surface::new_raster_n32_premul(100, 100).unwrap();
        {
            let mut canvas = surface.canvas();
            canvas.clear(Color::from_argb(255, 255, 255, 255));

            let mut paint = Paint::new();
            paint.set_color32(Color::from_argb(255, 0, 255, 0));
            paint.set_style(Style::Fill);

            canvas.draw_circle(Point::new(50.0, 50.0), 20.0, &paint);
        }

        let buffer = surface.pixel_buffer();
        let pixel = buffer.get_pixel(50, 50).unwrap();
        assert_eq!(pixel.green(), 255);
    }

    #[test]
    fn test_new_raster_accepts_bgra8888() {
        // `ColorType::n32()` resolves to `Bgra8888` on Windows; the raster
        // backend must accept it (composed via `new_raster_n32_premul`).
        let info = ImageInfo::new(4, 4, ColorType::Bgra8888, AlphaType::Premul).unwrap();
        assert!(Surface::new_raster(&info, None).is_some());
    }

    #[test]
    fn test_bgra8888_pixels_are_raw_rgba_order() {
        // `pixels()` is documented as a zero-copy view of the *physical*
        // buffer, which always stores RGBA order regardless of the
        // surface's declared color type. Drawing opaque red therefore
        // yields [255, 0, 0, 255] in `pixels()` for both Rgba8888 and
        // Bgra8888 surfaces; the declared-order (swapped) bytes are only
        // available via `make_image_snapshot`.
        let rgba_info = ImageInfo::new(4, 4, ColorType::Rgba8888, AlphaType::Premul).unwrap();
        let mut rgba = Surface::new_raster(&rgba_info, None).unwrap();
        rgba.canvas().clear(Color::from_argb(255, 255, 0, 0));
        assert_eq!(&rgba.pixels()[0..4], &[255, 0, 0, 255]);

        let bgra_info = ImageInfo::new(4, 4, ColorType::Bgra8888, AlphaType::Premul).unwrap();
        let mut bgra = Surface::new_raster(&bgra_info, None).unwrap();
        bgra.canvas().clear(Color::from_argb(255, 255, 0, 0));
        assert_eq!(&bgra.pixels()[0..4], &[255, 0, 0, 255]);
    }

    #[cfg(feature = "codec")]
    #[test]
    fn test_bgra8888_snapshot_swaps_r_and_b() {
        // The snapshot must present bytes in the surface's declared byte
        // order. Use three distinct channel values (10, 20, 30) so that
        // only an exact R/B swap (not e.g. a wrong-pair swap(1,2)) can
        // satisfy the assertion: physical RGBA is [10, 20, 30, 255], and a
        // correct swap of bytes 0/2 yields [30, 20, 10, 255].
        let bgra_info = ImageInfo::new(4, 4, ColorType::Bgra8888, AlphaType::Premul).unwrap();
        let mut bgra = Surface::new_raster(&bgra_info, None).unwrap();
        bgra.canvas().clear(Color::from_argb(255, 10, 20, 30));
        let img = bgra.make_image_snapshot().unwrap();
        assert_eq!(img.info().color_type, ColorType::Bgra8888);
        assert_eq!(&img.peek_pixels().unwrap()[0..4], &[30, 20, 10, 255]);

        // The equivalent Rgba8888 surface stays byte-for-byte unchanged.
        let rgba_info = ImageInfo::new(4, 4, ColorType::Rgba8888, AlphaType::Premul).unwrap();
        let mut rgba = Surface::new_raster(&rgba_info, None).unwrap();
        rgba.canvas().clear(Color::from_argb(255, 10, 20, 30));
        let rgba_img = rgba.make_image_snapshot().unwrap();
        assert_eq!(&rgba_img.peek_pixels().unwrap()[0..4], &[10, 20, 30, 255]);
    }

    #[cfg(feature = "codec")]
    #[test]
    fn test_bgra8888_snapshot_subset_swaps_r_and_b() {
        // `make_image_snapshot_subset` must apply the same R/B swap as
        // `make_image_snapshot` for a Bgra8888 surface. Same distinct
        // channel values as `test_bgra8888_snapshot_swaps_r_and_b`.
        let bgra_info = ImageInfo::new(4, 4, ColorType::Bgra8888, AlphaType::Premul).unwrap();
        let mut bgra = Surface::new_raster(&bgra_info, None).unwrap();
        bgra.canvas().clear(Color::from_argb(255, 10, 20, 30));
        let sub = bgra
            .make_image_snapshot_subset(&IRect::new(0, 0, 2, 2))
            .unwrap();
        assert_eq!(sub.info().color_type, ColorType::Bgra8888);
        assert_eq!(&sub.peek_pixels().unwrap()[0..4], &[30, 20, 10, 255]);
    }

    #[cfg(feature = "codec")]
    #[test]
    fn test_bgra8888_unpremul_snapshot_swaps_and_unpremultiplies() {
        // A translucent draw on an Unpremul Bgra8888 surface must come back
        // both unpremultiplied and with R/B swapped. Use three distinct
        // channel values (R=100, G=150, B=200) at 50% alpha (128) so only an
        // exact R/B swap can satisfy the assertion.
        //
        // Expected bytes are derived from the spec (not the implementation):
        // `premultiply_color` uses `SkMulDiv255Round`
        // (`(c*a + 128 + ((c*a + 128) >> 8)) >> 8`), and
        // `unpremultiply_in_place` uses rounded scale-by-`255/a`. For a=128:
        //   R=100 -> premul 50 -> unpremul round(50 * 255/128) = 100
        //   G=150 -> premul 75 -> unpremul round(75 * 255/128) = 149
        //   B=200 -> premul 100 -> unpremul round(100 * 255/128) = 199
        // The lossy round-trip (150->149, 200->199) is expected: premultiply
        // followed by unpremultiply at fractional alpha is not always exact.
        // After R/B swap: [199, 149, 100, 128].
        let info = ImageInfo::new(4, 4, ColorType::Bgra8888, AlphaType::Unpremul).unwrap();
        let mut surface = Surface::new_raster(&info, None).unwrap();
        // 50% alpha source drawn with Src blend so the stored (premultiplied)
        // pixel is exactly half of each channel (rounded).
        let mut paint = Paint::new();
        paint.set_color32(Color::from_argb(128, 100, 150, 200));
        paint.set_style(Style::Fill);
        paint.set_blend_mode(BlendMode::Src);
        surface
            .canvas()
            .draw_rect(&Rect::from_xywh(0.0, 0.0, 4.0, 4.0), &paint);

        let img = surface.make_image_snapshot().unwrap();
        assert_eq!(img.info().alpha_type, AlphaType::Unpremul);
        assert_eq!(img.info().color_type, ColorType::Bgra8888);
        let px = &img.peek_pixels().unwrap()[0..4];
        assert_eq!(px[0], 199);
        assert_eq!(px[1], 149);
        assert_eq!(px[2], 100);
        assert_eq!(px[3], 128);
    }

    #[test]
    fn test_raster_canvas_transform() {
        let mut surface = Surface::new_raster_n32_premul(100, 100).unwrap();
        {
            let mut canvas = surface.canvas();
            canvas.clear(Color::from_argb(255, 0, 0, 0));

            canvas.translate(50.0, 50.0);

            let mut paint = Paint::new();
            paint.set_color32(Color::from_argb(255, 255, 0, 0));
            paint.set_style(Style::Fill);

            canvas.draw_rect(&Rect::from_xywh(0.0, 0.0, 10.0, 10.0), &paint);
        }

        let buffer = surface.pixel_buffer();
        let pixel = buffer.get_pixel(55, 55).unwrap();
        assert_eq!(pixel.red(), 255);
    }

    #[test]
    fn test_surface_canvas_returns_functional_raster() {
        // `Surface::canvas` must return a canvas that actually writes pixels.
        let mut surface = Surface::new_raster_n32_premul(10, 10).unwrap();
        {
            let mut canvas = surface.canvas();
            canvas.clear(Color::from_argb(255, 0, 255, 255));
        }
        let pixel = surface.pixel_buffer().get_pixel(5, 5).unwrap();
        assert_eq!(pixel.green(), 255);
        assert_eq!(pixel.blue(), 255);
    }

    #[test]
    fn test_raster_canvas_alias_clip_rect_full_signature() {
        // Verify that the deprecated RasterCanvas alias still accepts the full
        // Canvas::clip_rect signature (op, anti_alias) after P5-1 unification
        use crate::ClipOp;

        let mut surface = Surface::new_raster_n32_premul(10, 10).unwrap();
        {
            #[allow(deprecated)]
            let mut canvas: RasterCanvas = surface.canvas();
            canvas.clip_rect(
                &Rect::from_xywh(0.0, 0.0, 5.0, 5.0),
                ClipOp::Intersect,
                false,
            );
            canvas.clip_rect(
                &Rect::from_xywh(2.0, 2.0, 8.0, 8.0),
                ClipOp::Intersect,
                true,
            );
            // Both clips must actually take effect through the alias:
            // only [2, 5) x [2, 5) remains drawable.
            let mut paint = Paint::new();
            paint.set_color32(Color::from_argb(255, 255, 0, 0));
            canvas.draw_rect(&Rect::from_xywh(0.0, 0.0, 10.0, 10.0), &paint);
        }
        let buffer = surface.pixel_buffer();
        assert_eq!(buffer.get_pixel(3, 3).unwrap().red(), 255);
        assert_eq!(buffer.get_pixel(1, 1).unwrap().alpha(), 0);
        assert_eq!(buffer.get_pixel(6, 3).unwrap().alpha(), 0);
        assert_eq!(buffer.get_pixel(3, 6).unwrap().alpha(), 0);
    }
}
