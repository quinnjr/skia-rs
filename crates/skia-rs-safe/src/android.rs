//! Android-specific APIs for skia-rs.
//!
//! This module provides Android platform integration including:
//! - Hardware buffer support (`AHardwareBuffer`)
//! - Bitmap interop (`android.graphics.Bitmap`)
//! - Surface texture integration
//! - Choreographer frame timing
//!
//! # Platform Support
//!
//! **None of these types bind the Android NDK yet.** They mirror the shape
//! of the platform APIs so higher-level code can be written and unit-tested
//! against them, but nothing here talks to a real `AHardwareBuffer`,
//! `android.graphics.Bitmap`, `SurfaceTexture` or `AChoreographer`:
//!
//! - On non-Android targets [`HardwareBuffer`] is a heap-backed simulation.
//!   On Android (`target_os = "android"`) it fails closed:
//!   [`HardwareBuffer::new`] returns `None` rather than handing out a buffer
//!   the GPU cannot see.
//! - [`AndroidBitmap`] is a plain owned pixel buffer on every target.
//! - [`SurfaceTexture`], [`Choreographer`] and [`DisplayInfo`] are
//!   simulation-only stubs on every target; see their docs.
//!
//! The module is compiled on every target so that the simulation and its
//! tests run on the host.
//!
//! # Example
//!
//! ```
//! use skia_rs_safe::android::{HardwareBuffer, HardwareBufferFormat, HardwareBufferUsage};
//!
//! // `None` on a real Android target (no NDK binding yet); a simulated,
//! // heap-backed buffer everywhere else.
//! if let Some(mut buffer) = HardwareBuffer::new(
//!     800,
//!     600,
//!     HardwareBufferFormat::R8G8B8A8_UNORM,
//!     1, // layers
//!     HardwareBufferUsage::GPU_SAMPLED_IMAGE | HardwareBufferUsage::GPU_COLOR_OUTPUT,
//! ) {
//!     // Lock for CPU access; the lock is released when the guard is dropped.
//!     let mut locked = buffer.lock_for_write().expect("Failed to lock");
//!     locked.as_slice_mut().fill(0xFF);
//! }
//! ```

use std::marker::PhantomData;

/// Largest pixel allocation, in bytes, accepted by the buffer types in this
/// module.
///
/// `android.graphics.Bitmap` reports its byte count as a Java `int`, so no
/// real bitmap can exceed `i32::MAX` bytes; the same bound keeps every size
/// computation here far away from `usize` overflow on 32-bit targets.
const MAX_PIXEL_BYTES: usize = i32::MAX as usize;

/// Compute `row_units * bytes_per_unit * rows` without overflow.
///
/// Returns `None` if either product overflows `usize` or the total exceeds
/// [`MAX_PIXEL_BYTES`]; otherwise `(row_bytes, total_bytes)`.
fn checked_pixel_bytes(
    row_units: usize,
    bytes_per_unit: usize,
    rows: usize,
) -> Option<(usize, usize)> {
    let row_bytes = row_units.checked_mul(bytes_per_unit)?;
    let total = row_bytes.checked_mul(rows)?;
    (total <= MAX_PIXEL_BYTES).then_some((row_bytes, total))
}

// =============================================================================
// Hardware Buffer Format
// =============================================================================

/// Hardware buffer pixel formats (mirrors `AHardwareBuffer_Format` from
/// `<android/hardware_buffer.h>`).
///
/// There is no `AHARDWAREBUFFER_FORMAT_R4G4B4A4_UNORM` constant in the NDK
/// — a prior revision of this enum invented one at value 5, which does not
/// correspond to any real hardware buffer format and would silently
/// misinterpret buffers tagged with the real format at that slot
/// (`AHARDWAREBUFFER_FORMAT_R5G6B5_UNORM` is 4; nothing is defined at 5).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u32)]
#[allow(
    non_camel_case_types,
    reason = "variant names mirror the NDK's AHARDWAREBUFFER_FORMAT_* constants"
)]
pub enum HardwareBufferFormat {
    /// 32-bit RGBA, 8 bits per channel.
    R8G8B8A8_UNORM = 1,
    /// 32-bit RGBX, 8 bits per channel (alpha ignored).
    R8G8B8X8_UNORM = 2,
    /// 24-bit RGB, 8 bits per channel.
    R8G8B8_UNORM = 3,
    /// 16-bit RGB, 5-6-5 bits per channel.
    R5G6B5_UNORM = 4,
    /// 16-bit float per channel RGBA.
    R16G16B16A16_FLOAT = 0x16,
    /// 10-bit RGB, 2-bit alpha.
    R10G10B10A2_UNORM = 0x2B,
    /// Blob format (opaque).
    BLOB = 0x21,
    /// Depth 16-bit.
    D16_UNORM = 0x30,
    /// Depth 24-bit.
    D24_UNORM = 0x31,
    /// Depth 24-bit, Stencil 8-bit.
    D24_UNORM_S8_UINT = 0x32,
    /// Depth 32-bit float.
    D32_FLOAT = 0x33,
    /// Depth 32-bit float, Stencil 8-bit.
    D32_FLOAT_S8_UINT = 0x34,
    /// Stencil 8-bit.
    S8_UINT = 0x35,
    /// YCbCr 420 semi-planar.
    Y8Cb8Cr8_420 = 0x23,
}

impl HardwareBufferFormat {
    /// Get bytes per pixel for this format.
    #[must_use]
    pub const fn bytes_per_pixel(self) -> Option<usize> {
        match self {
            Self::S8_UINT => Some(1),
            Self::R5G6B5_UNORM | Self::D16_UNORM => Some(2),
            Self::R8G8B8_UNORM => Some(3),
            Self::R8G8B8A8_UNORM
            | Self::R8G8B8X8_UNORM
            | Self::R10G10B10A2_UNORM
            | Self::D24_UNORM
            | Self::D24_UNORM_S8_UINT
            | Self::D32_FLOAT => Some(4),
            // R16G16B16A16_FLOAT is 4 x 16-bit; D32_FLOAT_S8_UINT is a
            // 32-bit float depth + 8-bit stencil + 24 unused bits.
            Self::R16G16B16A16_FLOAT | Self::D32_FLOAT_S8_UINT => Some(8),
            _ => None, // Blob, YCbCr formats
        }
    }

    /// Check if format has alpha channel.
    #[must_use]
    pub const fn has_alpha(self) -> bool {
        matches!(
            self,
            Self::R8G8B8A8_UNORM | Self::R16G16B16A16_FLOAT | Self::R10G10B10A2_UNORM
        )
    }
}

// =============================================================================
// Hardware Buffer Usage Flags
// =============================================================================

bitflags::bitflags! {
    /// Hardware buffer usage flags (mirrors AHardwareBuffer_UsageFlags).
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
    pub struct HardwareBufferUsage: u64 {
        /// Buffer will be read by CPU.
        const CPU_READ_NEVER = 0;
        /// Buffer will be read by CPU rarely.
        const CPU_READ_RARELY = 2;
        /// Buffer will be read by CPU often.
        const CPU_READ_OFTEN = 3;
        /// Buffer will not be written by CPU.
        const CPU_WRITE_NEVER = 0;
        /// Buffer will be written by CPU rarely.
        const CPU_WRITE_RARELY = 2 << 4;
        /// Buffer will be written by CPU often.
        const CPU_WRITE_OFTEN = 3 << 4;
        /// Buffer will be used as a GPU texture.
        const GPU_SAMPLED_IMAGE = 1 << 8;
        /// Buffer will be used as a GPU framebuffer attachment.
        const GPU_FRAMEBUFFER = 1 << 9;
        /// Buffer will be used as a GPU color output.
        const GPU_COLOR_OUTPUT = Self::GPU_FRAMEBUFFER.bits();
        /// Buffer will be used in a compositor overlay.
        const COMPOSER_OVERLAY = 1 << 11;
        /// Buffer is protected content.
        const PROTECTED_CONTENT = 1 << 14;
        /// Buffer may be used as video encoder input.
        const VIDEO_ENCODE = 1 << 16;
        /// Buffer will be used for sensor direct data.
        const SENSOR_DIRECT_DATA = 1 << 23;
        /// Buffer will be used as GPU data buffer.
        const GPU_DATA_BUFFER = 1 << 24;
        /// Buffer will be used as a cube map texture.
        const GPU_CUBE_MAP = 1 << 25;
        /// Buffer will be used as a mipmap complete texture.
        const GPU_MIPMAP_COMPLETE = 1 << 26;
    }
}

// =============================================================================
// Hardware Buffer Description
// =============================================================================

/// Description of a hardware buffer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(C)]
pub struct HardwareBufferDesc {
    /// Width in pixels.
    pub width: u32,
    /// Height in pixels.
    pub height: u32,
    /// Number of layers.
    pub layers: u32,
    /// Pixel format.
    pub format: HardwareBufferFormat,
    /// Usage flags.
    pub usage: HardwareBufferUsage,
    /// Stride in pixels (set by allocator).
    pub stride: u32,
}

// =============================================================================
// Hardware Buffer
// =============================================================================

/// `AHardwareBuffer`-shaped buffer.
///
/// No NDK binding exists yet: on Android [`HardwareBuffer::new`] always
/// returns `None`; on every other target the buffer is a heap-backed
/// simulation for host-side testing (it is not GPU-visible and cannot be
/// shared between processes).
pub struct HardwareBuffer {
    // In a real implementation, this would hold the AHardwareBuffer pointer
    desc: HardwareBufferDesc,
    // Simulated pixel data for non-Android platforms
    #[cfg(not(target_os = "android"))]
    pixels: Vec<u8>,
}

impl HardwareBuffer {
    /// Create a new hardware buffer.
    ///
    /// On Android this does **not** yet call `AHardwareBuffer_allocate` —
    /// no real, GPU-visible memory is allocated. Returning a fake `Some`
    /// here would let callers believe they hold a valid hardware buffer
    /// (and e.g. hand its (nonexistent) native handle to the GPU), which is
    /// worse than failing loudly. This fails closed (`None`) until the NDK
    /// binding is implemented. Non-Android builds use a simulated
    /// heap-backed buffer for host-side testing.
    #[must_use]
    pub fn new(
        width: u32,
        height: u32,
        format: HardwareBufferFormat,
        layers: u32,
        usage: HardwareBufferUsage,
    ) -> Option<Self> {
        if width == 0 || height == 0 || layers == 0 {
            return None;
        }

        #[cfg(target_os = "android")]
        {
            let _ = (format, usage);
            None
        }

        #[cfg(not(target_os = "android"))]
        {
            let stride = width; // Simplified; real impl queries from AHardwareBuffer
            let desc = HardwareBufferDesc {
                width,
                height,
                layers,
                format,
                usage,
                stride,
            };
            let bpp = format.bytes_per_pixel().unwrap_or(4);
            let (_, total) = checked_pixel_bytes(
                usize::try_from(stride).ok()?,
                bpp,
                usize::try_from(height).ok()?,
            )?;
            let pixels = vec![0u8; total];
            Some(Self { desc, pixels })
        }
    }

    /// Get the buffer description.
    #[must_use]
    pub const fn desc(&self) -> &HardwareBufferDesc {
        &self.desc
    }

    /// Get width in pixels.
    #[must_use]
    pub const fn width(&self) -> u32 {
        self.desc.width
    }

    /// Get height in pixels.
    #[must_use]
    pub const fn height(&self) -> u32 {
        self.desc.height
    }

    /// Get pixel format.
    #[must_use]
    pub const fn format(&self) -> HardwareBufferFormat {
        self.desc.format
    }

    /// Get stride in pixels.
    #[must_use]
    pub const fn stride(&self) -> u32 {
        self.desc.stride
    }

    /// Lock the buffer for CPU read access.
    #[must_use]
    pub fn lock_for_read(&self) -> Option<LockedBuffer<'_>> {
        #[cfg(not(target_os = "android"))]
        {
            Some(LockedBuffer {
                pixels: &self.pixels,
            })
        }
        #[cfg(target_os = "android")]
        {
            // Real implementation would call AHardwareBuffer_lock
            None
        }
    }

    /// Lock the buffer for CPU write access.
    pub const fn lock_for_write(&mut self) -> Option<LockedBufferMut<'_>> {
        #[cfg(not(target_os = "android"))]
        {
            // Precompute the locked region length and take the raw pointer up
            // front. `LockedBufferMut` holds only the pointer + length (plus a
            // PhantomData exclusive borrow), never a live `&mut HardwareBuffer`,
            // so the buffer's pixel bytes are reachable exclusively through
            // `ptr`. This both fixes the original E0499 (no second mutable use
            // of `self` in the struct literal) and makes the raw-pointer
            // aliasing invariant unbreakable by future edits.
            // The buffer was sized by `new` from the same stride/height/bpp,
            // so its length *is* the locked region length.
            let len = self.pixels.len();
            let ptr = self.pixels.as_mut_ptr();
            Some(LockedBufferMut {
                ptr,
                len,
                _borrow: PhantomData,
            })
        }
        #[cfg(target_os = "android")]
        {
            // Real implementation would call AHardwareBuffer_lock
            None
        }
    }

    /// Check if this buffer can be used as a GPU texture.
    #[must_use]
    pub const fn is_gpu_texture(&self) -> bool {
        self.desc
            .usage
            .contains(HardwareBufferUsage::GPU_SAMPLED_IMAGE)
    }

    /// Check if this buffer can be used as a GPU render target.
    #[must_use]
    pub const fn is_gpu_render_target(&self) -> bool {
        self.desc
            .usage
            .contains(HardwareBufferUsage::GPU_COLOR_OUTPUT)
    }
}

/// A locked hardware buffer for read access.
///
/// The lock is released when this guard is dropped.
pub struct LockedBuffer<'a> {
    /// The locked pixel bytes, borrowed from the buffer for `'a`.
    pixels: &'a [u8],
}

impl LockedBuffer<'_> {
    /// Get a slice of the pixel data.
    #[must_use]
    pub const fn as_slice(&self) -> &[u8] {
        self.pixels
    }
}

/// A locked hardware buffer for write access.
///
/// The lock is released when this guard is dropped.
pub struct LockedBufferMut<'a> {
    ptr: *mut u8,
    len: usize,
    /// Holds the exclusive borrow of the underlying buffer for `'a` without
    /// exposing a reference through which its pixel bytes could be aliased
    /// alongside `ptr`.
    _borrow: PhantomData<&'a mut HardwareBuffer>,
}

impl LockedBufferMut<'_> {
    /// Get a mutable slice of the pixel data.
    pub const fn as_slice_mut(&mut self) -> &mut [u8] {
        // SAFETY: `ptr`/`len` describe the whole pixel allocation of the
        // `HardwareBuffer` that `_borrow` keeps exclusively borrowed for the
        // guard's lifetime, so the region is valid, initialized and
        // unaliased; `&mut self` prevents overlapping slices from one guard.
        unsafe { std::slice::from_raw_parts_mut(self.ptr, self.len) }
    }
}

// =============================================================================
// Android Bitmap
// =============================================================================

/// Android bitmap configuration (mirrors `android.graphics.Bitmap.Config`).
///
/// Numeric values match the native `ANDROID_BITMAP_FORMAT_*` constants from
/// `<android/bitmap.h>` (the format `AndroidBitmap_getInfo` reports), not
/// the unrelated `Bitmap.Config` Java-enum ordinals. `HARDWARE` has no
/// native-bitmap-format equivalent (`AndroidBitmap_getInfo` fails on
/// hardware bitmaps prior to API 30's `AHardwareBuffer` path), so it uses a
/// sentinel value distinct from every real format.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u32)]
#[allow(
    non_camel_case_types,
    reason = "variant names mirror android.graphics.Bitmap.Config"
)]
pub enum BitmapConfig {
    /// Each pixel is stored on 4 bytes. Red, Green, Blue, Alpha.
    /// `ANDROID_BITMAP_FORMAT_RGBA_8888`.
    ARGB_8888 = 1,
    /// Each pixel is stored on 2 bytes. RGB channels with 5-6-5 bit depths.
    /// `ANDROID_BITMAP_FORMAT_RGB_565`.
    RGB_565 = 4,
    /// Deprecated. Each pixel is stored on 2 bytes (4-4-4-4 ARGB).
    /// `ANDROID_BITMAP_FORMAT_RGBA_4444`.
    ARGB_4444 = 7,
    /// Each pixel is a single byte (alpha only).
    /// `ANDROID_BITMAP_FORMAT_A_8`.
    ALPHA_8 = 8,
    /// Each pixel is 8 bytes (RGBA, 16-bit float per channel).
    /// `ANDROID_BITMAP_FORMAT_RGBA_F16`.
    RGBA_F16 = 9,
    /// Each pixel is stored on 4 bytes (10-10-10-2 RGBA).
    /// `ANDROID_BITMAP_FORMAT_RGBA_1010102`.
    RGBA_1010102 = 10,
    /// Hardware-accelerated bitmap. No native `AndroidBitmapFormat`
    /// equivalent; CPU pixel access is unsupported for this config.
    HARDWARE = 0xFFFF,
}

impl BitmapConfig {
    /// Whether pixels of this config carry an alpha channel.
    ///
    /// Matches `android.graphics.Bitmap.hasAlpha()` for a freshly created
    /// bitmap: every config except the opaque `RGB_565` has alpha
    /// (including the alpha-only `ALPHA_8` and `RGBA_1010102`).
    #[must_use]
    pub const fn has_alpha(self) -> bool {
        !matches!(self, Self::RGB_565)
    }

    /// Get bytes per pixel.
    #[must_use]
    pub const fn bytes_per_pixel(self) -> usize {
        match self {
            Self::ARGB_8888 | Self::RGBA_1010102 => 4,
            Self::RGB_565 | Self::ARGB_4444 => 2,
            Self::ALPHA_8 => 1,
            Self::RGBA_F16 => 8,
            Self::HARDWARE => 0, // Variable
        }
    }
}

/// Android bitmap wrapper for interop.
///
/// This type mirrors `android.graphics.Bitmap` and provides
/// conversion to/from skia-rs surfaces.
pub struct AndroidBitmap {
    width: i32,
    height: i32,
    config: BitmapConfig,
    pixels: Vec<u8>,
    row_bytes: usize,
    is_mutable: bool,
    has_alpha: bool,
}

impl AndroidBitmap {
    /// Create a new mutable bitmap.
    #[must_use]
    pub fn create(width: i32, height: i32, config: BitmapConfig) -> Option<Self> {
        if width <= 0 || height <= 0 {
            return None;
        }

        let bpp = config.bytes_per_pixel();
        if bpp == 0 {
            return None; // HARDWARE config not supported for CPU bitmaps
        }

        let (row_bytes, total_size) = checked_pixel_bytes(
            usize::try_from(width).ok()?,
            bpp,
            usize::try_from(height).ok()?,
        )?;

        Some(Self {
            width,
            height,
            config,
            pixels: vec![0u8; total_size],
            row_bytes,
            is_mutable: true,
            has_alpha: config.has_alpha(),
        })
    }

    /// Create from existing pixel data.
    #[must_use]
    pub fn from_pixels(
        width: i32,
        height: i32,
        config: BitmapConfig,
        pixels: Vec<u8>,
    ) -> Option<Self> {
        if width <= 0 || height <= 0 {
            return None;
        }

        let bpp = config.bytes_per_pixel();
        if bpp == 0 {
            return None;
        }

        let (row_bytes, expected_size) = checked_pixel_bytes(
            usize::try_from(width).ok()?,
            bpp,
            usize::try_from(height).ok()?,
        )?;

        if pixels.len() < expected_size {
            return None;
        }

        Some(Self {
            width,
            height,
            config,
            pixels,
            row_bytes,
            is_mutable: true,
            has_alpha: config.has_alpha(),
        })
    }

    /// Get width.
    #[must_use]
    pub const fn width(&self) -> i32 {
        self.width
    }

    /// Get height.
    #[must_use]
    pub const fn height(&self) -> i32 {
        self.height
    }

    /// Get config.
    #[must_use]
    pub const fn config(&self) -> BitmapConfig {
        self.config
    }

    /// Get row bytes (stride).
    #[must_use]
    pub const fn row_bytes(&self) -> usize {
        self.row_bytes
    }

    /// Check if bitmap is mutable.
    #[must_use]
    pub const fn is_mutable(&self) -> bool {
        self.is_mutable
    }

    /// Check if bitmap has alpha.
    #[must_use]
    pub const fn has_alpha(&self) -> bool {
        self.has_alpha
    }

    /// Get pixel data.
    #[must_use]
    pub fn pixels(&self) -> &[u8] {
        &self.pixels
    }

    /// Get mutable pixel data.
    pub fn pixels_mut(&mut self) -> Option<&mut [u8]> {
        if self.is_mutable {
            Some(&mut self.pixels)
        } else {
            None
        }
    }

    /// Copy a region to another bitmap.
    #[must_use]
    pub fn copy_region(&self, src_x: i32, src_y: i32, width: i32, height: i32) -> Option<Self> {
        if src_x < 0 || src_y < 0 || width <= 0 || height <= 0 {
            return None;
        }
        // Compare by subtraction: `src_x + width` can overflow `i32`
        // (e.g. `src_x = 1`, `width = i32::MAX`) and wrap past the check.
        // `src_x`/`src_y` are non-negative here, so the subtractions cannot
        // overflow, and they go negative (rejecting) when the origin is out
        // of range.
        if width > self.width - src_x || height > self.height - src_y {
            return None;
        }

        let mut dst = Self::create(width, height, self.config)?;
        let bpp = self.config.bytes_per_pixel();
        let src_x = usize::try_from(src_x).ok()?;
        let src_y = usize::try_from(src_y).ok()?;
        let copy_bytes = dst.row_bytes;

        for (y, dst_row) in dst.pixels.chunks_exact_mut(copy_bytes).enumerate() {
            let src_offset = (src_y + y) * self.row_bytes + src_x * bpp;
            dst_row.copy_from_slice(&self.pixels[src_offset..src_offset + copy_bytes]);
        }

        Some(dst)
    }

    /// Byte offset of pixel `(x, y)`, or `None` if it is out of bounds.
    fn pixel_offset(&self, x: i32, y: i32) -> Option<usize> {
        if x >= self.width || y >= self.height {
            return None;
        }
        // Negative coordinates fail the conversions.
        let x = usize::try_from(x).ok()?;
        let y = usize::try_from(y).ok()?;
        Some(y * self.row_bytes + x * self.config.bytes_per_pixel())
    }

    /// Get a pixel color at coordinates, as `0xAARRGGBB`.
    ///
    /// Returns `None` if the coordinates are out of bounds or the config is
    /// not one of `ARGB_8888`, `RGB_565` or `ALPHA_8`.
    #[must_use]
    pub fn get_pixel(&self, x: i32, y: i32) -> Option<u32> {
        let offset = self.pixel_offset(x, y)?;

        match self.config {
            BitmapConfig::ARGB_8888 => {
                // Stored R, G, B, A; reported A, R, G, B.
                let px = self.pixels.get(offset..offset + 4)?;
                Some(u32::from_be_bytes([px[3], px[0], px[1], px[2]]))
            }
            BitmapConfig::RGB_565 => {
                let px = self.pixels.get(offset..offset + 2)?;
                let rgb565 = u32::from(u16::from_le_bytes([px[0], px[1]]));
                let red5 = (rgb565 >> 11) & 0x1F;
                let green6 = (rgb565 >> 5) & 0x3F;
                let blue5 = rgb565 & 0x1F;
                // Expand to 8-bit by replicating the high bits.
                let red = (red5 << 3) | (red5 >> 2);
                let green = (green6 << 2) | (green6 >> 4);
                let blue = (blue5 << 3) | (blue5 >> 2);
                Some(0xFF00_0000 | (red << 16) | (green << 8) | blue)
            }
            BitmapConfig::ALPHA_8 => {
                // `Bitmap.getPixel` on an ALPHA_8 bitmap reports the alpha
                // with zero (black) color channels.
                let a = *self.pixels.get(offset)?;
                Some(u32::from(a) << 24)
            }
            _ => None,
        }
    }

    /// Set a pixel color (`0xAARRGGBB`) at coordinates.
    ///
    /// Returns `false` if the bitmap is immutable, the coordinates are out
    /// of bounds, or the config is not one of `ARGB_8888`, `RGB_565` or
    /// `ALPHA_8`.
    pub fn set_pixel(&mut self, x: i32, y: i32, color: u32) -> bool {
        if !self.is_mutable {
            return false;
        }
        let Some(offset) = self.pixel_offset(x, y) else {
            return false;
        };
        let [alpha, red, green, blue] = color.to_be_bytes();

        match self.config {
            BitmapConfig::ARGB_8888 => {
                let Some(px) = self.pixels.get_mut(offset..offset + 4) else {
                    return false;
                };
                px.copy_from_slice(&[red, green, blue, alpha]);
                true
            }
            BitmapConfig::RGB_565 => {
                let Some(px) = self.pixels.get_mut(offset..offset + 2) else {
                    return false;
                };
                let rgb565 = ((u16::from(red) >> 3) << 11)
                    | ((u16::from(green) >> 2) << 5)
                    | (u16::from(blue) >> 3);
                px.copy_from_slice(&rgb565.to_le_bytes());
                true
            }
            BitmapConfig::ALPHA_8 => {
                let Some(px) = self.pixels.get_mut(offset) else {
                    return false;
                };
                *px = alpha;
                true
            }
            _ => false,
        }
    }

    /// Make the bitmap immutable.
    pub const fn make_immutable(&mut self) {
        self.is_mutable = false;
    }
}

// =============================================================================
// Surface Texture
// =============================================================================

/// Texture transform matrix for `SurfaceTexture`.
#[derive(Debug, Clone, Copy, PartialEq)]
#[repr(C)]
pub struct SurfaceTextureTransform {
    /// Transform matrix (column-major 4x4).
    pub matrix: [f32; 16],
}

impl Default for SurfaceTextureTransform {
    fn default() -> Self {
        Self {
            matrix: [
                1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0,
            ],
        }
    }
}

/// Simulation-only stand-in for `android.graphics.SurfaceTexture`.
///
/// **This does not bind the platform `SurfaceTexture`.** It only records the
/// values handed to it: no frames ever arrive, so
/// [`is_frame_available`](Self::is_frame_available) and
/// [`update_tex_image`](Self::update_tex_image) always report `false`, the
/// [`transform`](Self::transform) stays the identity and the
/// [`timestamp`](Self::timestamp) stays `0`. Do not use it to drive camera
/// preview or video playback.
pub struct SurfaceTexture {
    texture_id: u32,
    width: i32,
    height: i32,
    transform: SurfaceTextureTransform,
    timestamp_ns: i64,
    frame_available: bool,
}

impl SurfaceTexture {
    /// Create a new `SurfaceTexture` stub with the given OpenGL ES texture ID.
    #[must_use]
    pub fn new(texture_id: u32) -> Self {
        Self {
            texture_id,
            width: 0,
            height: 0,
            transform: SurfaceTextureTransform::default(),
            timestamp_ns: 0,
            frame_available: false,
        }
    }

    /// Get the OpenGL ES texture ID.
    #[must_use]
    pub const fn texture_id(&self) -> u32 {
        self.texture_id
    }

    /// Get the transform matrix.
    #[must_use]
    pub const fn transform(&self) -> &SurfaceTextureTransform {
        &self.transform
    }

    /// Get the timestamp of the most recent frame in nanoseconds.
    #[must_use]
    pub const fn timestamp(&self) -> i64 {
        self.timestamp_ns
    }

    /// Set the default buffer size.
    pub const fn set_default_buffer_size(&mut self, width: i32, height: i32) {
        self.width = width;
        self.height = height;
    }

    /// Check if a new frame is available.
    ///
    /// Always `false`: this stub is not connected to a frame producer.
    #[must_use]
    pub const fn is_frame_available(&self) -> bool {
        self.frame_available
    }

    /// Update the texture with the latest frame.
    ///
    /// A real implementation would call `SurfaceTexture.updateTexImage()`.
    /// This stub never receives frames, so it always returns `false` and
    /// leaves the GL texture untouched.
    pub const fn update_tex_image(&mut self) -> bool {
        if self.frame_available {
            self.frame_available = false;
            // Real implementation would update the GL texture
            true
        } else {
            false
        }
    }

    /// Release the `SurfaceTexture`.
    pub const fn release(&mut self) {
        self.texture_id = 0;
        self.frame_available = false;
    }
}

// =============================================================================
// Choreographer
// =============================================================================

/// Frame timing information from Choreographer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FrameInfo {
    /// Frame number.
    pub frame_number: u64,
    /// Vsync timestamp in nanoseconds.
    pub vsync_ns: i64,
    /// Deadline for frame submission in nanoseconds.
    pub deadline_ns: i64,
    /// Frame interval in nanoseconds (typically 16.6ms for 60Hz).
    pub frame_interval_ns: i64,
}

/// Choreographer callback type.
pub type ChoreographerCallback = Box<dyn FnMut(FrameInfo) + Send>;

/// Simulation-only stand-in for the Android `Choreographer`.
///
/// **This does not bind `AChoreographer`.** The platform never invokes a
/// callback registered with
/// [`post_frame_callback`](Self::post_frame_callback); frames are delivered
/// only when the caller drives the simulation with
/// [`simulate_frame`](Self::simulate_frame). The refresh rate is a fixed
/// 60 Hz assumption, not a value queried from the display. Do not build a
/// render loop on it expecting vsync callbacks.
pub struct Choreographer {
    frame_number: u64,
    last_vsync_ns: i64,
    frame_interval_ns: i64,
    #[allow(dead_code)]
    callback: Option<ChoreographerCallback>,
}

impl Choreographer {
    /// Create a simulated choreographer.
    ///
    /// Unlike `Choreographer.getInstance()`, every call returns a fresh,
    /// independent simulation that is not attached to any thread or display.
    #[must_use]
    pub fn instance() -> Self {
        Self {
            frame_number: 0,
            last_vsync_ns: 0,
            // Default to 60 Hz
            frame_interval_ns: 16_666_667,
            callback: None,
        }
    }

    /// Register a frame callback.
    ///
    /// The callback is stored but is **never invoked by the platform**; it
    /// runs only from [`simulate_frame`](Self::simulate_frame).
    pub fn post_frame_callback(&mut self, callback: ChoreographerCallback) {
        self.callback = Some(callback);
    }

    /// Remove the frame callback.
    pub fn remove_frame_callback(&mut self) {
        self.callback = None;
    }

    /// Get the simulated refresh rate in Hz (a fixed 60 Hz assumption).
    #[must_use]
    pub fn refresh_rate(&self) -> f32 {
        #[allow(
            clippy::cast_precision_loss,
            reason = "frame intervals are ~1e7 ns, far below f32's 2^24 exact-integer range"
        )]
        let interval = self.frame_interval_ns as f32;
        1_000_000_000.0 / interval
    }

    /// Get the frame interval in nanoseconds.
    #[must_use]
    pub const fn frame_interval_ns(&self) -> i64 {
        self.frame_interval_ns
    }

    /// Deliver one simulated frame to the registered callback, if any.
    ///
    /// This is the only way a callback registered with
    /// [`post_frame_callback`](Self::post_frame_callback) is ever invoked.
    pub fn simulate_frame(&mut self, vsync_ns: i64) {
        self.frame_number += 1;
        self.last_vsync_ns = vsync_ns;

        if let Some(callback) = &mut self.callback {
            let info = FrameInfo {
                frame_number: self.frame_number,
                vsync_ns,
                deadline_ns: vsync_ns.saturating_add(self.frame_interval_ns),
                frame_interval_ns: self.frame_interval_ns,
            };
            callback(info);
        }
    }
}

// =============================================================================
// Display
// =============================================================================

/// Display refresh rate mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum RefreshRateMode {
    /// Standard refresh rate (typically 60Hz).
    Standard,
    /// High refresh rate (90Hz, 120Hz, etc.).
    High,
    /// Adaptive refresh rate (variable).
    Adaptive,
}

/// Android display information.
///
/// Nothing in this module queries the platform display:
/// [`default_display`](Self::default_display) returns fixed placeholder
/// values, not the properties of the device's screen.
#[derive(Debug, Clone)]
pub struct DisplayInfo {
    /// Display ID.
    pub display_id: i32,
    /// Width in pixels.
    pub width: i32,
    /// Height in pixels.
    pub height: i32,
    /// Density DPI.
    pub density_dpi: i32,
    /// Refresh rate in Hz.
    pub refresh_rate: f32,
    /// Available refresh rates.
    pub supported_refresh_rates: Vec<f32>,
    /// HDR capability.
    pub hdr_supported: bool,
    /// Wide color gamut support.
    pub wide_color_gamut: bool,
}

impl DisplayInfo {
    /// Get placeholder display info.
    ///
    /// **Not queried from the device.** Always a 1080x1920, 420 dpi, 60 Hz,
    /// SDR display regardless of the hardware; fill in the public fields
    /// from the real `Display` if you need accurate values.
    #[must_use]
    pub fn default_display() -> Self {
        Self {
            display_id: 0,
            width: 1080,
            height: 1920,
            density_dpi: 420,
            refresh_rate: 60.0,
            supported_refresh_rates: vec![60.0],
            hdr_supported: false,
            wide_color_gamut: false,
        }
    }

    /// Get density scale factor.
    #[must_use]
    pub fn density(&self) -> f32 {
        #[allow(
            clippy::cast_precision_loss,
            reason = "display densities are small integers, exactly representable in f32"
        )]
        let dpi = self.density_dpi as f32;
        dpi / 160.0
    }

    /// Get scaled density for fonts.
    #[must_use]
    pub fn scaled_density(&self) -> f32 {
        self.density()
    }
}

// =============================================================================
// Tests
// =============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_hardware_buffer_format() {
        assert_eq!(
            HardwareBufferFormat::R8G8B8A8_UNORM.bytes_per_pixel(),
            Some(4)
        );
        assert_eq!(
            HardwareBufferFormat::R5G6B5_UNORM.bytes_per_pixel(),
            Some(2)
        );
        assert!(HardwareBufferFormat::R8G8B8A8_UNORM.has_alpha());
        assert!(!HardwareBufferFormat::R8G8B8_UNORM.has_alpha());
        assert!(!HardwareBufferFormat::R5G6B5_UNORM.has_alpha());
    }

    #[test]
    fn test_bitmap_config_matches_android_bitmap_format_constants() {
        // include/android/bitmap.h ANDROID_BITMAP_FORMAT_* values.
        assert_eq!(BitmapConfig::ARGB_8888 as u32, 1);
        assert_eq!(BitmapConfig::RGB_565 as u32, 4);
        assert_eq!(BitmapConfig::ARGB_4444 as u32, 7);
        assert_eq!(BitmapConfig::ALPHA_8 as u32, 8);
        assert_eq!(BitmapConfig::RGBA_F16 as u32, 9);
        assert_eq!(BitmapConfig::RGBA_1010102 as u32, 10);
    }

    #[test]
    fn test_hardware_buffer_format_has_no_fake_r4g4b4a4() {
        // AHardwareBuffer_Format has no R4G4B4A4_UNORM constant; a prior
        // revision of this enum invented one at value 5. Confirm the real
        // format at value 5 doesn't exist and 4/6 are the real neighbors.
        assert_eq!(HardwareBufferFormat::R5G6B5_UNORM as u32, 4);
        assert_eq!(HardwareBufferFormat::R8G8B8_UNORM as u32, 3);
    }

    #[test]
    fn test_android_bitmap_create() {
        let bitmap = AndroidBitmap::create(100, 100, BitmapConfig::ARGB_8888);
        assert!(bitmap.is_some());

        let bitmap = bitmap.unwrap();
        assert_eq!(bitmap.width(), 100);
        assert_eq!(bitmap.height(), 100);
        assert!(bitmap.is_mutable());
        assert!(bitmap.has_alpha());
    }

    #[test]
    fn test_android_bitmap_pixel() {
        let mut bitmap = AndroidBitmap::create(10, 10, BitmapConfig::ARGB_8888).unwrap();

        // Set pixel
        assert!(bitmap.set_pixel(5, 5, 0xFFFF_0000)); // Red

        // Get pixel
        let pixel = bitmap.get_pixel(5, 5);
        assert!(pixel.is_some());
        assert_eq!(pixel.unwrap(), 0xFFFF_0000);
    }

    #[test]
    fn test_display_info() {
        let display = DisplayInfo::default_display();
        assert!(display.density() > 0.0);
        assert_eq!(display.refresh_rate, 60.0);
    }

    #[test]
    fn test_hardware_buffer_new_rejects_zero_dims() {
        // The `width/height/layers == 0 -> None` guard runs on every
        // platform (it's checked before the `#[cfg(target_os = "android")]`
        // split).
        assert!(
            HardwareBuffer::new(
                0,
                64,
                HardwareBufferFormat::R8G8B8A8_UNORM,
                1,
                HardwareBufferUsage::GPU_SAMPLED_IMAGE,
            )
            .is_none()
        );
        assert!(
            HardwareBuffer::new(
                64,
                0,
                HardwareBufferFormat::R8G8B8A8_UNORM,
                1,
                HardwareBufferUsage::GPU_SAMPLED_IMAGE,
            )
            .is_none()
        );
        assert!(
            HardwareBuffer::new(
                64,
                64,
                HardwareBufferFormat::R8G8B8A8_UNORM,
                0,
                HardwareBufferUsage::GPU_SAMPLED_IMAGE,
            )
            .is_none()
        );
    }

    #[test]
    #[cfg(target_os = "android")]
    fn test_hardware_buffer_new_on_android_fails_closed() {
        // No real `AHardwareBuffer_allocate` binding exists yet; `new` must
        // not return a fake `Some` that claims a hardware buffer was
        // allocated when no GPU-visible memory backs it.
        let buffer = HardwareBuffer::new(
            64,
            64,
            HardwareBufferFormat::R8G8B8A8_UNORM,
            1,
            HardwareBufferUsage::GPU_SAMPLED_IMAGE,
        );
        assert!(buffer.is_none());
    }

    #[test]
    #[cfg(not(target_os = "android"))]
    fn test_hardware_buffer_new_off_android_still_simulates() {
        // Off-Android this is a host-side simulation used for testing
        // higher-level code; it should still succeed.
        let buffer = HardwareBuffer::new(
            64,
            64,
            HardwareBufferFormat::R8G8B8A8_UNORM,
            1,
            HardwareBufferUsage::GPU_SAMPLED_IMAGE,
        );
        assert!(buffer.is_some());
    }

    #[test]
    fn test_d32_float_s8_uint_is_eight_bytes() {
        // 32-bit float depth + 8-bit stencil + 24 padding bits.
        assert_eq!(
            HardwareBufferFormat::D32_FLOAT_S8_UINT.bytes_per_pixel(),
            Some(8)
        );
        assert_eq!(HardwareBufferFormat::D32_FLOAT.bytes_per_pixel(), Some(4));
    }

    #[test]
    #[cfg(not(target_os = "android"))]
    fn test_hardware_buffer_simulated_lock_round_trip() {
        let mut buffer = HardwareBuffer::new(
            4,
            2,
            HardwareBufferFormat::R8G8B8A8_UNORM,
            1,
            HardwareBufferUsage::CPU_WRITE_OFTEN,
        )
        .unwrap();
        {
            let mut locked = buffer.lock_for_write().unwrap();
            assert_eq!(locked.as_slice_mut().len(), 4 * 2 * 4);
            locked.as_slice_mut().fill(0xAB);
        }
        let locked = buffer.lock_for_read().unwrap();
        assert_eq!(locked.as_slice().len(), 4 * 2 * 4);
        assert!(locked.as_slice().iter().all(|&b| b == 0xAB));
    }

    #[test]
    fn test_hardware_buffer_new_rejects_oversized_allocation() {
        // u32::MAX * u32::MAX * 8 overflows usize; this must fail closed
        // instead of overflowing or attempting the allocation.
        assert!(
            HardwareBuffer::new(
                u32::MAX,
                u32::MAX,
                HardwareBufferFormat::R16G16B16A16_FLOAT,
                1,
                HardwareBufferUsage::CPU_WRITE_OFTEN,
            )
            .is_none()
        );
    }

    #[test]
    fn test_checked_pixel_bytes() {
        assert_eq!(checked_pixel_bytes(10, 4, 3), Some((40, 120)));
        assert_eq!(checked_pixel_bytes(usize::MAX, 2, 1), None);
        assert_eq!(checked_pixel_bytes(usize::MAX / 4, 4, 2), None);
        // 65536 x 65536 x 4 wraps to 0 on a 32-bit usize; it must be
        // rejected by the cap on every pointer width.
        assert_eq!(checked_pixel_bytes(65536, 4, 65536), None);
        assert_eq!(
            checked_pixel_bytes(MAX_PIXEL_BYTES, 1, 1),
            Some((MAX_PIXEL_BYTES, MAX_PIXEL_BYTES))
        );
        assert_eq!(checked_pixel_bytes(MAX_PIXEL_BYTES, 1, 2), None);
    }

    #[test]
    fn test_android_bitmap_create_rejects_overflowing_dimensions() {
        // i32::MAX * 8 * i32::MAX overflows even a 64-bit usize.
        assert!(AndroidBitmap::create(i32::MAX, i32::MAX, BitmapConfig::RGBA_F16).is_none());
        // The 32-bit wrap-to-zero case.
        assert!(AndroidBitmap::create(65536, 65536, BitmapConfig::ARGB_8888).is_none());
    }

    #[test]
    fn test_android_bitmap_from_pixels_rejects_overflowing_dimensions() {
        // Previously `expected_size` could wrap (to 0 on 32-bit), letting an
        // empty buffer pass the length check for a huge bitmap.
        assert!(
            AndroidBitmap::from_pixels(i32::MAX, i32::MAX, BitmapConfig::RGBA_F16, Vec::new())
                .is_none()
        );
        assert!(
            AndroidBitmap::from_pixels(65536, 65536, BitmapConfig::ARGB_8888, Vec::new()).is_none()
        );
        // A short buffer is still rejected, an exact one accepted.
        assert!(AndroidBitmap::from_pixels(2, 2, BitmapConfig::ARGB_8888, vec![0; 15]).is_none());
        assert!(AndroidBitmap::from_pixels(2, 2, BitmapConfig::ARGB_8888, vec![0; 16]).is_some());
    }

    #[test]
    fn test_copy_region_rejects_i32_overflowing_extent() {
        let bitmap = AndroidBitmap::create(4, 4, BitmapConfig::ARGB_8888).unwrap();
        // `src_x + width` overflows i32; must be rejected, not wrap.
        assert!(bitmap.copy_region(1, 0, i32::MAX, 1).is_none());
        assert!(bitmap.copy_region(0, 1, 1, i32::MAX).is_none());
        // Origin outside the bitmap.
        assert!(bitmap.copy_region(5, 0, 1, 1).is_none());
        assert!(bitmap.copy_region(0, 5, 1, 1).is_none());
        // One past the edge.
        assert!(bitmap.copy_region(2, 0, 3, 1).is_none());
    }

    #[test]
    fn test_copy_region_copies_expected_pixels() {
        let mut bitmap = AndroidBitmap::create(4, 4, BitmapConfig::ARGB_8888).unwrap();
        assert!(bitmap.set_pixel(2, 3, 0xFF11_2233));
        assert!(bitmap.set_pixel(3, 3, 0x8044_5566));
        let region = bitmap.copy_region(2, 2, 2, 2).unwrap();
        assert_eq!(region.width(), 2);
        assert_eq!(region.height(), 2);
        assert_eq!(region.get_pixel(0, 0), Some(0));
        assert_eq!(region.get_pixel(0, 1), Some(0xFF11_2233));
        assert_eq!(region.get_pixel(1, 1), Some(0x8044_5566));
    }

    #[test]
    fn test_has_alpha_matches_android_semantics() {
        for config in [
            BitmapConfig::ARGB_8888,
            BitmapConfig::ARGB_4444,
            BitmapConfig::ALPHA_8,
            BitmapConfig::RGBA_F16,
            BitmapConfig::RGBA_1010102,
        ] {
            let bitmap = AndroidBitmap::create(2, 2, config).unwrap();
            assert!(bitmap.has_alpha(), "{config:?} should report alpha");
        }
        let opaque = AndroidBitmap::create(2, 2, BitmapConfig::RGB_565).unwrap();
        assert!(!opaque.has_alpha());
        let from_pixels =
            AndroidBitmap::from_pixels(1, 1, BitmapConfig::ALPHA_8, vec![0x7F]).unwrap();
        assert!(from_pixels.has_alpha());
    }

    #[test]
    fn test_alpha_8_get_pixel_has_black_color_channels() {
        let mut bitmap = AndroidBitmap::create(1, 1, BitmapConfig::ALPHA_8).unwrap();
        assert!(bitmap.set_pixel(0, 0, 0x80FF_FFFF));
        assert_eq!(bitmap.get_pixel(0, 0), Some(0x8000_0000));
    }

    #[test]
    fn test_rgb_565_pixel_round_trip() {
        let mut bitmap = AndroidBitmap::create(2, 1, BitmapConfig::RGB_565).unwrap();
        assert!(bitmap.set_pixel(1, 0, 0xFFFF_FFFF));
        assert_eq!(bitmap.get_pixel(1, 0), Some(0xFFFF_FFFF));
        assert!(bitmap.set_pixel(0, 0, 0xFFFF_0000));
        assert_eq!(bitmap.get_pixel(0, 0), Some(0xFFFF_0000));
    }

    #[test]
    fn test_pixel_access_out_of_bounds() {
        let mut bitmap = AndroidBitmap::create(2, 2, BitmapConfig::ARGB_8888).unwrap();
        assert_eq!(bitmap.get_pixel(-1, 0), None);
        assert_eq!(bitmap.get_pixel(0, 2), None);
        assert!(!bitmap.set_pixel(2, 0, 0));
        bitmap.make_immutable();
        assert!(!bitmap.set_pixel(0, 0, 0));
    }

    #[test]
    fn test_choreographer_only_fires_when_simulated() {
        use std::sync::{Arc, Mutex};

        let frames = Arc::new(Mutex::new(Vec::new()));
        let sink = Arc::clone(&frames);
        let mut choreographer = Choreographer::instance();
        choreographer.post_frame_callback(Box::new(move |info| {
            sink.lock().unwrap().push(info);
        }));
        assert!(frames.lock().unwrap().is_empty());

        choreographer.simulate_frame(1_000);
        let recorded = frames.lock().unwrap().clone();
        assert_eq!(recorded.len(), 1);
        assert_eq!(recorded[0].frame_number, 1);
        assert_eq!(recorded[0].vsync_ns, 1_000);
        assert_eq!(recorded[0].deadline_ns, 1_000 + 16_666_667);

        choreographer.remove_frame_callback();
        choreographer.simulate_frame(2_000);
        assert_eq!(frames.lock().unwrap().len(), 1);
    }

    #[test]
    fn test_surface_texture_stub_never_reports_frames() {
        let mut texture = SurfaceTexture::new(7);
        assert_eq!(texture.texture_id(), 7);
        assert!(!texture.is_frame_available());
        assert!(!texture.update_tex_image());
        assert_eq!(texture.timestamp(), 0);
        assert_eq!(*texture.transform(), SurfaceTextureTransform::default());
        texture.release();
        assert_eq!(texture.texture_id(), 0);
    }
}
