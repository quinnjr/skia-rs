//! Pixel-buffer conversion helpers shared by platform-specific bindings.
//!
//! Not gated to any particular target so the pure conversion logic can be
//! unit-tested on the host, even though today it is only consumed by the
//! `wasm32` bindings (see `wasm.rs`).

/// Largest raster surface, in bytes, the bindings will allocate.
///
/// Same bound as Skia's `SkSurfaceValidateRasterInfo` (`kMaxTotalSize =
/// SK_MaxS32`). It also equals `isize::MAX` on `wasm32`, the largest
/// allocation Rust permits there.
#[cfg_attr(
    not(target_arch = "wasm32"),
    allow(
        dead_code,
        reason = "only consumed by the wasm32-gated bindings in wasm.rs"
    )
)]
pub const MAX_SURFACE_BYTES: u64 = i32::MAX as u64;

/// Validate JS-supplied surface dimensions for an RGBA8888 raster surface.
///
/// Returns the dimensions as the `i32` pair `Surface` expects, or `None` if
/// either is zero, does not fit in `i32`, or `width * height * 4` exceeds
/// [`MAX_SURFACE_BYTES`]. The size is computed in `u64` so it cannot wrap
/// even where `usize` is 32 bits: on `wasm32`, `32768 * 32768 * 4` wraps to
/// 0 in `usize` arithmetic, which used to yield a "successfully created"
/// surface with no backing pixels.
#[cfg_attr(
    not(target_arch = "wasm32"),
    allow(
        dead_code,
        reason = "only consumed by the wasm32-gated bindings in wasm.rs"
    )
)]
pub fn checked_surface_dimensions(width: u32, height: u32) -> Option<(i32, i32)> {
    if width == 0 || height == 0 {
        return None;
    }
    let w = i32::try_from(width).ok()?;
    let h = i32::try_from(height).ok()?;
    let bytes = u64::from(width)
        .checked_mul(u64::from(height))?
        .checked_mul(4)?;
    (bytes <= MAX_SURFACE_BYTES).then_some((w, h))
}

/// Convert premultiplied RGBA8888 bytes — as stored by
/// [`skia_rs_canvas::Surface`] (surfaces created via
/// `Surface::new_raster_n32_premul` hold **premultiplied** pixels in
/// **RGBA** byte order) — into the byte layout the web `ImageData`
/// constructor expects: **unpremultiplied**, straight-alpha RGBA.
///
/// No channel reordering is performed. `ImageData` and skia-rs surfaces
/// both use RGBA byte order; a prior revision of the WASM binding swapped
/// bytes 0 and 2 under the mistaken assumption the surface was BGRA, which
/// silently swapped the red and blue channels of every pixel handed to the
/// browser.
#[cfg_attr(
    not(target_arch = "wasm32"),
    allow(
        dead_code,
        reason = "only consumed by the wasm32-gated bindings in wasm.rs"
    )
)]
pub fn premul_rgba_to_image_data(pixels: &[u8]) -> Vec<u8> {
    let mut out = pixels.to_vec();
    skia_rs_canvas::simd::unpremultiply_span(&mut out);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn surface_dimensions_accepts_ordinary_sizes() {
        assert_eq!(checked_surface_dimensions(800, 600), Some((800, 600)));
        assert_eq!(checked_surface_dimensions(1, 1), Some((1, 1)));
        // 16384 x 16384 x 4 = 1 GiB: under the cap.
        assert_eq!(
            checked_surface_dimensions(16384, 16384),
            Some((16384, 16384))
        );
    }

    #[test]
    fn surface_dimensions_rejects_zero() {
        assert_eq!(checked_surface_dimensions(0, 10), None);
        assert_eq!(checked_surface_dimensions(10, 0), None);
    }

    #[test]
    fn surface_dimensions_rejects_sizes_that_wrap_a_32_bit_usize() {
        // 32768 * 32768 * 4 == 2^32 wraps to 0 on wasm32.
        assert_eq!(checked_surface_dimensions(32768, 32768), None);
        // 65536 * 65536 * 4 == 2^34.
        assert_eq!(checked_surface_dimensions(65536, 65536), None);
    }

    #[test]
    fn surface_dimensions_rejects_values_outside_i32_and_the_byte_cap() {
        assert_eq!(checked_surface_dimensions(u32::MAX, 1), None);
        assert_eq!(checked_surface_dimensions(1, u32::MAX), None);
        assert_eq!(checked_surface_dimensions(u32::MAX, u32::MAX), None);
        // Just over the cap: 2^29 pixels * 4 = 2^31 bytes > i32::MAX.
        assert_eq!(checked_surface_dimensions(1 << 29, 1), None);
        // Largest single row under the cap.
        let w = (1 << 29) - 1;
        assert!(checked_surface_dimensions(w, 1).is_some());
    }

    #[test]
    fn no_channel_swap_opaque_pixel() {
        // Opaque red (alpha = 255): premultiplication is a no-op, so this
        // also exercises "no R/B swap" — if the old BGRA-swap logic were
        // still present, byte 0 (R) and byte 2 (B) would be exchanged.
        let px = [0xFF, 0x00, 0x00, 0xFF]; // R=255 G=0 B=0 A=255
        let out = premul_rgba_to_image_data(&px);
        assert_eq!(out, vec![0xFF, 0x00, 0x00, 0xFF]);
    }

    #[test]
    fn unpremultiplies_semi_transparent_pixel() {
        // Premultiplied 50%-alpha red: stored R is halved (128), full
        // alpha would be 255 unpremultiplied.
        let px = [128, 0, 0, 128];
        let out = premul_rgba_to_image_data(&px);
        // unpremultiply_span: r = (128 * 255) / 128 = 255
        assert_eq!(out[0], 255);
        assert_eq!(out[1], 0);
        assert_eq!(out[2], 0);
        assert_eq!(out[3], 128); // alpha unchanged
    }

    #[test]
    fn fully_transparent_pixel_passes_through_zeroed() {
        let px = [0, 0, 0, 0];
        let out = premul_rgba_to_image_data(&px);
        assert_eq!(out, vec![0, 0, 0, 0]);
    }

    #[test]
    fn preserves_pixel_count_for_multi_pixel_buffer() {
        // R, G, B, W (opaque) laid out RGBA — verifies ordering is
        // preserved across multiple pixels, not just swapped within one.
        let px = [
            0xFF, 0x00, 0x00, 0xFF, // red
            0x00, 0xFF, 0x00, 0xFF, // green
            0x00, 0x00, 0xFF, 0xFF, // blue
        ];
        let out = premul_rgba_to_image_data(&px);
        assert_eq!(out, px.to_vec());
    }
}
