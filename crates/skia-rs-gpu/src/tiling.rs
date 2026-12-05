//! Image tiling for GPU rendering.
//!
//! This module provides utilities for tiling images across surfaces,
//! handling different tile modes and transformations.

use crate::cast_util::scalar_from_u32;
use skia_rs_core::cast::{saturate_to_i32, scalar_from_i32};
use skia_rs_core::{Matrix, Point, Rect};

/// Tile mode for image edges.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum TileMode {
    /// Clamp to edge pixels.
    #[default]
    Clamp,
    /// Repeat the image.
    Repeat,
    /// Mirror the image.
    Mirror,
    /// Transparent outside bounds.
    Decal,
}

/// Image tiling configuration.
#[derive(Debug, Clone)]
pub struct TileConfig {
    /// Horizontal tile mode.
    pub tile_x: TileMode,
    /// Vertical tile mode.
    pub tile_y: TileMode,
    /// Source rect within the image (normalized 0-1).
    pub source_rect: Rect,
    /// Destination rect.
    pub dest_rect: Rect,
    /// Transform to apply.
    pub transform: Matrix,
}

impl Default for TileConfig {
    fn default() -> Self {
        Self {
            tile_x: TileMode::Clamp,
            tile_y: TileMode::Clamp,
            source_rect: Rect::new(0.0, 0.0, 1.0, 1.0),
            dest_rect: Rect::EMPTY,
            transform: Matrix::IDENTITY,
        }
    }
}

/// A single tile instance for batched rendering.
#[derive(Debug, Clone, Copy)]
pub struct TileInstance {
    /// Position of the tile.
    pub position: Point,
    /// UV coordinates [u0, v0, u1, v1].
    pub uv: [f32; 4],
    /// Size of the tile.
    pub size: [f32; 2],
    /// Tile index (for debugging).
    pub tile_index: [i32; 2],
}

/// Generate tile instances for a given area.
///
/// Returns an empty list when nothing can be drawn (empty destination or
/// source) **and** when the tiling cannot be expressed as tile instances at
/// all: a `Repeat`/`Mirror` axis whose source is a sub-rect of the image and
/// that needs more than [`MAX_TILES_PER_AXIS`] repetitions. Use
/// [`generate_tiles_checked`] to tell those two cases apart.
///
/// Each tile maps its `uv` span (normalized image coordinates; `u0 > u1`
/// for a mirrored tile) onto the destination box `position .. position +
/// size`. The source is always drawn at its native size from the
/// destination origin, as `SkImageShader` with an identity local matrix
/// does: `Repeat`/`Mirror` repeat it, `Clamp` stretches its edge texels over
/// the rest of the destination (strips whose UV span is a single texel
/// centre) and `Decal` leaves the rest empty. UVs leave `[0, 1]` only for
/// the over-limit whole-image `Repeat`/`Mirror` quad, which must be sampled
/// with a repeat / mirror-repeat address mode; every other tile reads
/// inside its source span whatever the sampler's address mode.
#[must_use]
pub fn generate_tiles(
    image_width: u32,
    image_height: u32,
    config: &TileConfig,
) -> Vec<TileInstance> {
    generate_tiles_checked(image_width, image_height, config).unwrap_or_default()
}

/// Generate tile instances for a given area, reporting the case that tile
/// instances cannot represent.
///
/// `Some(tiles)` is the complete tiling (empty for an empty destination or
/// source). `None` means a `Repeat`/`Mirror` axis needs more than
/// [`MAX_TILES_PER_AXIS`] repetitions of a source that is only *part* of the
/// image. Past that limit an axis is normally drawn as one quad sampled with
/// a repeating sampler, but a sampler wraps over the whole texture, not over
/// a sub-rect, so that shortcut would show texels outside `source_rect`.
/// The caller must then wrap the coordinate in the shader (or copy the
/// sub-rect into its own texture) instead.
#[must_use]
pub fn generate_tiles_checked(
    image_width: u32,
    image_height: u32,
    config: &TileConfig,
) -> Option<Vec<TileInstance>> {
    let mut tiles = Vec::new();

    if config.dest_rect.is_empty() || image_width == 0 || image_height == 0 {
        return Some(tiles);
    }

    let src_width = config.source_rect.width() * scalar_from_u32(image_width);
    let src_height = config.source_rect.height() * scalar_from_u32(image_height);

    if src_width <= 0.0 || src_height <= 0.0 {
        return Some(tiles);
    }

    // Tile modes are handled *per axis*, always at the source's native size
    // from the destination origin: Repeat/Mirror axes repeat it, a Clamp
    // axis extends its edge texel, a Decal axis leaves the rest empty.
    let x_slots = axis_slots(
        config.tile_x,
        config.dest_rect.left,
        config.dest_rect.width(),
        src_width,
        config.source_rect.left,
        config.source_rect.width(),
    )?;
    let y_slots = axis_slots(
        config.tile_y,
        config.dest_rect.top,
        config.dest_rect.height(),
        src_height,
        config.source_rect.top,
        config.source_rect.height(),
    )?;

    for ys in &y_slots {
        for xs in &x_slots {
            // Mirror flips swap the UV endpoints on the affected axis.
            let (u0, u1) = if xs.flip {
                (xs.uv1, xs.uv0)
            } else {
                (xs.uv0, xs.uv1)
            };
            let (v0, v1) = if ys.flip {
                (ys.uv1, ys.uv0)
            } else {
                (ys.uv0, ys.uv1)
            };

            tiles.push(TileInstance {
                position: Point::new(xs.pos, ys.pos),
                uv: [u0, v0, u1, v1],
                size: [xs.size, ys.size],
                tile_index: [xs.index, ys.index],
            });
        }
    }

    Some(tiles)
}

/// One slot along a single axis: its destination position/size and the UV
/// span (plus a mirror flip flag) to draw there.
struct AxisSlot {
    index: i32,
    pos: f32,
    size: f32,
    uv0: f32,
    uv1: f32,
    flip: bool,
}

/// Upper bound on the number of discrete tiles generated along one axis.
///
/// Beyond this an axis whose source is the whole image is emitted as a single
/// slot whose UV range extends past the source span (to be sampled with a
/// repeating sampler), so the instance count stays bounded however small the
/// image is relative to the destination. A sub-rect source cannot be drawn
/// that way; see [`generate_tiles_checked`].
pub const MAX_TILES_PER_AXIS: u32 = 256;

/// How far `source_rect` may deviate from `[0, 1]` on an axis and still be
/// treated as the whole image (one part in a million: far below a texel for
/// any texture size a GPU supports).
const WHOLE_AXIS_EPSILON: f32 = 1e-6;

/// Compute the per-axis slots for a tile mode.
///
/// * `Clamp` / `Decal`: the source at its native size from the destination
///   origin (clipped to the destination), as `SkImageShader` draws it. Past
///   the image `Decal` emits nothing (transparent) and `Clamp` emits one
///   edge strip whose UV span is the centre of the last source texel, so the
///   edge texel is stretched over the rest of the destination. Neither needs
///   a particular sampler address mode, and a sub-rect source stays inside
///   its span.
/// * `Repeat` / `Mirror`: native-sized slots stepped across the destination
///   starting at its origin. Slots never extend outside the destination: the
///   final slot is clipped to the destination edge and its UV span shrunk to
///   match. `Mirror` flips alternate slots.
///
/// If the destination needs more than [`MAX_TILES_PER_AXIS`] slots and the
/// source span is the *whole* axis (`uv_min == 0`, `uv_size == 1`), a single
/// slot spanning the whole destination is returned instead, with a UV span
/// of `dest_extent / src_extent`. Sampling it with a repeat (or
/// mirror-repeat) sampler address mode reproduces the tiling without
/// materialising one instance per repetition.
///
/// That shortcut is only valid for a whole-axis source: a sampler wraps at
/// the texture edge, not at the edge of a sub-rect. For a sub-rect source
/// over the limit there is no faithful slot list and `None` is returned.
fn axis_slots(
    mode: TileMode,
    dest_start: f32,
    dest_extent: f32,
    src_extent: f32,
    uv_min: f32,
    uv_size: f32,
) -> Option<Vec<AxisSlot>> {
    match mode {
        TileMode::Clamp | TileMode::Decal => {
            if !(dest_extent.is_finite() && dest_extent > 0.0 && dest_start.is_finite()) {
                return Some(Vec::new());
            }
            // The image at its native size from the destination origin,
            // clipped to the destination like the first `Repeat` slot.
            let size = src_extent.min(dest_extent);
            let visible = size / src_extent;
            let uv_max = uv_min + uv_size;
            let mut slots = vec![AxisSlot {
                index: 0,
                pos: dest_start,
                size,
                uv0: uv_min,
                uv1: uv_size.mul_add(visible, uv_min),
                flip: false,
            }];
            // Beyond the image `Decal` is transparent (nothing to draw);
            // `Clamp` repeats the edge texel, drawn as a strip whose UV span
            // collapses onto that texel's centre (so any sampler address mode
            // and filter reads exactly the edge texel).
            let rest = dest_extent - size;
            if mode == TileMode::Clamp && rest > 0.0 {
                let image_px = src_extent / uv_size;
                let half_texel = (0.5 / image_px).min(uv_size * 0.5);
                let edge = uv_max - half_texel;
                slots.push(AxisSlot {
                    index: 1,
                    pos: dest_start + size,
                    size: rest,
                    uv0: edge,
                    uv1: edge,
                    flip: false,
                });
            }
            Some(slots)
        }
        TileMode::Repeat | TileMode::Mirror => {
            let ratio = dest_extent / src_extent;
            if !(ratio.is_finite() && ratio > 0.0 && dest_start.is_finite()) {
                return Some(Vec::new());
            }
            if ratio > scalar_from_u32(MAX_TILES_PER_AXIS) {
                let whole_axis = uv_min.abs() <= WHOLE_AXIS_EPSILON
                    && (uv_size - 1.0).abs() <= WHOLE_AXIS_EPSILON;
                if !whole_axis {
                    return None;
                }
                return Some(vec![AxisSlot {
                    index: 0,
                    pos: dest_start,
                    size: dest_extent,
                    uv0: 0.0,
                    uv1: ratio,
                    flip: false,
                }]);
            }
            // `ratio` is in (0, MAX_TILES_PER_AXIS], so this is 1..=256.
            let count = saturate_to_i32(ratio.ceil()).clamp(1, 256);
            let mut slots = Vec::with_capacity(usize::try_from(count).unwrap_or(0));
            for i in 0..count {
                let flip = mode == TileMode::Mirror && i % 2 != 0;
                let offset = scalar_from_i32(i) * src_extent;
                // Clip the slot to the destination edge; `visible` is the
                // fraction of the tile that remains.
                let size = src_extent.min(dest_extent - offset);
                if size <= 0.0 {
                    break;
                }
                let visible = size / src_extent;
                // A flipped tile shows the source reversed, so its visible
                // leading part is the *end* of the source span. `uv0`/`uv1`
                // are swapped by the caller when `flip` is set.
                let (uv0, uv1) = if flip {
                    (uv_size.mul_add(1.0 - visible, uv_min), uv_min + uv_size)
                } else {
                    (uv_min, uv_size.mul_add(visible, uv_min))
                };
                slots.push(AxisSlot {
                    index: i,
                    pos: dest_start + offset,
                    size,
                    uv0,
                    uv1,
                    flip,
                });
            }
            Some(slots)
        }
    }
}

/// Calculate UV transform matrix for tiled rendering.
#[must_use]
pub fn calculate_uv_transform(image_width: u32, image_height: u32, config: &TileConfig) -> Matrix {
    let scale_x =
        config.dest_rect.width() / (config.source_rect.width() * scalar_from_u32(image_width));
    let scale_y =
        config.dest_rect.height() / (config.source_rect.height() * scalar_from_u32(image_height));

    let offset_x = config.source_rect.left;
    let offset_y = config.source_rect.top;

    Matrix::scale(1.0 / scale_x, 1.0 / scale_y).concat(&Matrix::translate(offset_x, offset_y))
}

/// Nine-patch image configuration.
#[derive(Debug, Clone)]
pub struct NinePatch {
    /// Left inset.
    pub left: f32,
    /// Top inset.
    pub top: f32,
    /// Right inset.
    pub right: f32,
    /// Bottom inset.
    pub bottom: f32,
}

impl NinePatch {
    /// Create a new nine-patch configuration.
    #[must_use]
    pub const fn new(left: f32, top: f32, right: f32, bottom: f32) -> Self {
        Self {
            left,
            top,
            right,
            bottom,
        }
    }

    /// Create a uniform nine-patch (same inset on all sides).
    #[must_use]
    pub const fn uniform(inset: f32) -> Self {
        Self::new(inset, inset, inset, inset)
    }
}

/// Destination sizes of the two fixed insets of one nine-patch axis.
///
/// They are the source insets `near` / `far` unless together they exceed the
/// destination `extent`; then both are scaled by `extent / (near + far)`, so
/// they share the destination in proportion and never overlap. Matches
/// `SkLatticeIter`, which scales the fixed cells down when the destination is
/// smaller than the fixed part of the source.
fn fit_insets(near: f32, far: f32, extent: f32) -> (f32, f32) {
    let fixed = near + far;
    if near >= 0.0 && far >= 0.0 && extent >= 0.0 && fixed > extent {
        let near_fitted = (near * (extent / fixed)).min(extent);
        (near_fitted, extent - near_fitted)
    } else {
        (near, far)
    }
}

/// Generate nine-patch tile instances.
///
/// The four corners keep the size of the source insets, the edges stretch
/// along one axis and the centre along both. If `dest_rect` is narrower
/// (or shorter) than the two insets of that axis combined, the insets are
/// scaled down proportionally so the tiles still partition `dest_rect`
/// without overlapping, as Skia does. Insets that together exceed the image
/// are fitted to the image the same way, so every UV stays within `[0, 1]`.
#[must_use]
#[allow(
    clippy::too_many_lines,
    reason = "the nine-patch layout is a single cohesive table of 9 regions; splitting it up would obscure the geometry"
)]
pub fn generate_nine_patch(
    image_width: u32,
    image_height: u32,
    patch: &NinePatch,
    dest_rect: &Rect,
) -> Vec<TileInstance> {
    let mut tiles = Vec::with_capacity(9);

    // A zero-sized image has no texels to address: the UV conversion below
    // would divide by zero and emit NaN coordinates.
    if image_width == 0 || image_height == 0 {
        return tiles;
    }

    let img_w = scalar_from_u32(image_width);
    let img_h = scalar_from_u32(image_height);

    // Source regions (in pixels). Insets that together exceed the image
    // are shrunk proportionally, as on the destination side: unfitted they
    // put the inner edges outside the image (UVs above 1) and in reverse
    // order (a centre sampled backwards).
    let (src_inset_left, src_inset_right) = fit_insets(patch.left, patch.right, img_w);
    let (src_inset_top, src_inset_bottom) = fit_insets(patch.top, patch.bottom, img_h);
    let src_left = src_inset_left;
    let src_top = src_inset_top;
    let src_right = (img_w - src_inset_right).max(src_left);
    let src_bottom = (img_h - src_inset_bottom).max(src_top);

    // Destination regions
    let dst_left = dest_rect.left;
    let dst_top = dest_rect.top;
    let dst_right = dest_rect.right;
    let dst_bottom = dest_rect.bottom;

    // The insets keep their size in the destination unless it is too small
    // to hold both of an axis' insets, in which case they shrink
    // proportionally and the stretchable centre collapses to nothing
    // (`SkLatticeIter`). The source regions are unchanged.
    let (inset_left, inset_right) = fit_insets(patch.left, patch.right, dest_rect.width());
    let (inset_top, inset_bottom) = fit_insets(patch.top, patch.bottom, dest_rect.height());

    let dst_inner_left = dst_left + inset_left;
    let dst_inner_top = dst_top + inset_top;
    // When the insets were shrunk the two inner edges are the same line;
    // derive the far one from the near one so rounding cannot make the two
    // corner tiles overlap or leave a gap.
    let dst_inner_right = (dst_right - inset_right).max(dst_inner_left);
    let dst_inner_bottom = (dst_bottom - inset_bottom).max(dst_inner_top);

    // UV conversion
    let to_uv_x = |x: f32| x / img_w;
    let to_uv_y = |y: f32| y / img_h;

    // Generate 9 patches
    let patches = [
        // Top row
        (
            Rect::new(dst_left, dst_top, dst_inner_left, dst_inner_top),
            [0.0, 0.0, to_uv_x(src_left), to_uv_y(src_top)],
            [-1, -1],
        ),
        (
            Rect::new(dst_inner_left, dst_top, dst_inner_right, dst_inner_top),
            [to_uv_x(src_left), 0.0, to_uv_x(src_right), to_uv_y(src_top)],
            [0, -1],
        ),
        (
            Rect::new(dst_inner_right, dst_top, dst_right, dst_inner_top),
            [to_uv_x(src_right), 0.0, 1.0, to_uv_y(src_top)],
            [1, -1],
        ),
        // Middle row
        (
            Rect::new(dst_left, dst_inner_top, dst_inner_left, dst_inner_bottom),
            [
                0.0,
                to_uv_y(src_top),
                to_uv_x(src_left),
                to_uv_y(src_bottom),
            ],
            [-1, 0],
        ),
        (
            Rect::new(
                dst_inner_left,
                dst_inner_top,
                dst_inner_right,
                dst_inner_bottom,
            ),
            [
                to_uv_x(src_left),
                to_uv_y(src_top),
                to_uv_x(src_right),
                to_uv_y(src_bottom),
            ],
            [0, 0],
        ),
        (
            Rect::new(dst_inner_right, dst_inner_top, dst_right, dst_inner_bottom),
            [
                to_uv_x(src_right),
                to_uv_y(src_top),
                1.0,
                to_uv_y(src_bottom),
            ],
            [1, 0],
        ),
        // Bottom row
        (
            Rect::new(dst_left, dst_inner_bottom, dst_inner_left, dst_bottom),
            [0.0, to_uv_y(src_bottom), to_uv_x(src_left), 1.0],
            [-1, 1],
        ),
        (
            Rect::new(
                dst_inner_left,
                dst_inner_bottom,
                dst_inner_right,
                dst_bottom,
            ),
            [
                to_uv_x(src_left),
                to_uv_y(src_bottom),
                to_uv_x(src_right),
                1.0,
            ],
            [0, 1],
        ),
        (
            Rect::new(dst_inner_right, dst_inner_bottom, dst_right, dst_bottom),
            [to_uv_x(src_right), to_uv_y(src_bottom), 1.0, 1.0],
            [1, 1],
        ),
    ];

    for (rect, uv, idx) in patches {
        if rect.width() > 0.0 && rect.height() > 0.0 {
            tiles.push(TileInstance {
                position: Point::new(rect.left, rect.top),
                uv,
                size: [rect.width(), rect.height()],
                tile_index: idx,
            });
        }
    }

    tiles
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_nine_patch_insets_larger_than_image_stay_inside_it() {
        // Regression: insets wider than the image put the inner source
        // edges outside it (u = 1.04) and in reverse order.
        let patch = NinePatch::new(22.845_856, 14.475_615, 23.824_87, 13.298_053);
        let dest = Rect::new(-23.0, -16.0, 43.0, 74.0);
        let tiles = generate_nine_patch(22, 17, &patch, &dest);
        assert!(!tiles.is_empty());
        for tile in &tiles {
            let [u0, v0, u1, v1] = tile.uv;
            for c in tile.uv {
                assert!((0.0..=1.0).contains(&c), "{tile:?}");
            }
            assert!(u0 <= u1 && v0 <= v1, "{tile:?}");
        }
        // Insets that fit are used exactly.
        let exact = generate_nine_patch(20, 20, &NinePatch::uniform(5.0), &dest);
        assert!(exact.iter().any(|t| (t.uv[2] - 0.25).abs() < 1e-6));
    }

    #[test]
    fn test_tile_mode() {
        assert_eq!(TileMode::default(), TileMode::Clamp);
    }

    #[test]
    fn test_generate_tiles_clamp() {
        let config = TileConfig {
            tile_x: TileMode::Clamp,
            tile_y: TileMode::Clamp,
            dest_rect: Rect::from_xywh(0.0, 0.0, 100.0, 100.0),
            ..Default::default()
        };

        // The 64px image at native size plus right, bottom and corner
        // edge strips; a destination no larger than the image is one tile.
        let tiles = generate_tiles(64, 64, &config);
        assert_eq!(tiles.len(), 4);
        let fits = TileConfig {
            dest_rect: Rect::from_xywh(0.0, 0.0, 64.0, 32.0),
            ..config
        };
        assert_eq!(generate_tiles(64, 64, &fits).len(), 1);
    }

    #[test]
    fn test_generate_tiles_repeat() {
        let config = TileConfig {
            tile_x: TileMode::Repeat,
            tile_y: TileMode::Repeat,
            dest_rect: Rect::from_xywh(0.0, 0.0, 200.0, 200.0),
            source_rect: Rect::new(0.0, 0.0, 1.0, 1.0),
            ..Default::default()
        };

        let tiles = generate_tiles(64, 64, &config);
        assert!(tiles.len() > 1);
    }

    /// Distinct values of `f` over `tiles`, compared by bit pattern.
    fn distinct(tiles: &[TileInstance], f: impl Fn(&TileInstance) -> f32) -> Vec<f32> {
        let mut v: Vec<f32> = tiles.iter().map(f).collect();
        v.sort_by(f32::total_cmp);
        v.dedup_by(|a, b| a.to_bits() == b.to_bits());
        v
    }

    #[test]
    #[allow(
        clippy::float_cmp,
        reason = "exact literal values, no accumulated error"
    )]
    fn test_mixed_tile_modes_repeat_x_clamp_y() {
        // A Clamp axis must not repeat the image. With Repeat in X and Clamp
        // in Y over a 64px image and a 100px-high destination, every column
        // has the image row at native height (0..64) and one edge strip
        // (64..100) that samples only the bottom texel row.
        let config = TileConfig {
            tile_x: TileMode::Repeat,
            tile_y: TileMode::Clamp,
            dest_rect: Rect::from_xywh(0.0, 0.0, 200.0, 100.0),
            source_rect: Rect::new(0.0, 0.0, 1.0, 1.0),
            ..Default::default()
        };
        let tiles = generate_tiles(64, 64, &config);
        assert_eq!(tiles.len(), 4 * 2, "ceil(200/64) columns x (image + strip)");
        assert_eq!(distinct(&tiles, |t| t.position.y), vec![0.0, 64.0]);
        for t in &tiles {
            if t.position.y == 0.0 {
                assert_eq!(t.size[1], 64.0, "native height, not stretched");
                assert_eq!((t.uv[1], t.uv[3]), (0.0, 1.0));
            } else {
                assert_eq!(t.size[1], 36.0);
                let edge = 1.0 - 0.5 / 64.0;
                assert_eq!((t.uv[1], t.uv[3]), (edge, edge), "bottom texel centre");
            }
        }
    }

    #[test]
    #[allow(
        clippy::float_cmp,
        reason = "exact literal values, no accumulated error"
    )]
    fn test_mixed_tile_modes_clamp_x_repeat_y() {
        let config = TileConfig {
            tile_x: TileMode::Clamp,
            tile_y: TileMode::Repeat,
            dest_rect: Rect::from_xywh(0.0, 0.0, 100.0, 200.0),
            source_rect: Rect::new(0.0, 0.0, 1.0, 1.0),
            ..Default::default()
        };
        let tiles = generate_tiles(64, 64, &config);
        // Two columns (image + right edge strip), repeated rows.
        assert_eq!(distinct(&tiles, |t| t.position.x), vec![0.0, 64.0]);
        assert_eq!(distinct(&tiles, |t| t.size[0]), vec![36.0, 64.0]);
        assert_eq!(tiles.len(), 2 * 4);
    }

    #[test]
    #[allow(
        clippy::float_cmp,
        reason = "exact literal values, no accumulated error"
    )]
    fn test_clamp_and_decal_draw_the_image_at_native_size() {
        // Regression (G4): a 64x64 image with Decal on both axes over a
        // 200x200 destination was one tile with UV [0,0,1,1] stretched over
        // the whole destination. Skia draws it at 64x64 and leaves the rest
        // transparent.
        let decal = TileConfig {
            tile_x: TileMode::Decal,
            tile_y: TileMode::Decal,
            dest_rect: Rect::from_xywh(10.0, 20.0, 200.0, 200.0),
            ..Default::default()
        };
        let tiles = generate_tiles(64, 64, &decal);
        assert_eq!(tiles.len(), 1);
        assert_eq!(tiles[0].position, Point::new(10.0, 20.0));
        assert_eq!(tiles[0].size, [64.0, 64.0]);
        assert_eq!(tiles[0].uv, [0.0, 0.0, 1.0, 1.0]);

        // Clamp: the image, a right strip, a bottom strip and the corner,
        // which samples the bottom-right texel only.
        let clamp = TileConfig {
            tile_x: TileMode::Clamp,
            tile_y: TileMode::Clamp,
            ..decal
        };
        let tiles = generate_tiles(64, 64, &clamp);
        assert_eq!(tiles.len(), 4);
        let edge = 1.0 - 0.5 / 64.0;
        let corner = tiles
            .iter()
            .find(|t| t.tile_index == [1, 1])
            .expect("corner tile");
        assert_eq!(corner.position, Point::new(74.0, 84.0));
        assert_eq!(corner.size, [136.0, 136.0]);
        assert_eq!(corner.uv, [edge, edge, edge, edge]);
        let total: f32 = tiles.iter().map(|t| t.size[0] * t.size[1]).sum();
        assert_eq!(total, 200.0 * 200.0, "the tiles cover the destination");

        // A sub-rect source never samples outside its span, and a
        // destination smaller than the image clips it.
        let sub = TileConfig {
            source_rect: Rect::new(0.25, 0.25, 0.75, 0.75),
            dest_rect: Rect::from_xywh(0.0, 0.0, 16.0, 100.0),
            ..clamp
        };
        let tiles = generate_tiles(64, 64, &sub);
        for t in &tiles {
            for uv in t.uv {
                assert!((0.25..=0.75).contains(&uv), "{:?}", t.uv);
            }
        }
        let first = tiles.iter().find(|t| t.tile_index == [0, 0]).unwrap();
        assert_eq!(first.size, [16.0, 32.0]);
        assert_eq!(first.uv, [0.25, 0.25, 0.5, 0.75]);
    }

    #[test]
    fn test_nine_patch() {
        let patch = NinePatch::uniform(10.0);
        let dest = Rect::from_xywh(0.0, 0.0, 100.0, 100.0);

        let tiles = generate_nine_patch(64, 64, &patch, &dest);
        assert_eq!(tiles.len(), 9);
    }

    #[test]
    #[allow(
        clippy::float_cmp,
        reason = "exact literal values, no accumulated error"
    )]
    fn test_tile_instance() {
        let tile = TileInstance {
            position: Point::new(10.0, 20.0),
            uv: [0.0, 0.0, 1.0, 1.0],
            size: [64.0, 64.0],
            tile_index: [0, 0],
        };

        assert_eq!(tile.position.x, 10.0);
        assert_eq!(tile.size[0], 64.0);
    }

    fn repeat_config(dest: Rect, mode: TileMode) -> TileConfig {
        TileConfig {
            tile_x: mode,
            tile_y: mode,
            dest_rect: dest,
            source_rect: Rect::new(0.0, 0.0, 1.0, 1.0),
            ..Default::default()
        }
    }

    #[test]
    fn test_repeat_tiles_stay_inside_dest_and_cover_it() {
        // Regression: a one-slot overscan on each side emitted tiles wholly
        // outside the destination (-64..0 and 256..384 for a 200-wide dest)
        // and never clipped the partial edge tile.
        let dest = Rect::from_xywh(10.0, 20.0, 200.0, 100.0);
        let tiles = generate_tiles(64, 64, &repeat_config(dest, TileMode::Repeat));
        // ceil(200/64) = 4 columns, ceil(100/64) = 2 rows.
        assert_eq!(tiles.len(), 8);

        let mut area = 0.0;
        for t in &tiles {
            assert!(t.position.x >= dest.left - 1e-3 && t.position.y >= dest.top - 1e-3);
            assert!(t.position.x + t.size[0] <= dest.right + 1e-3);
            assert!(t.position.y + t.size[1] <= dest.bottom + 1e-3);
            area = t.size[0].mul_add(t.size[1], area);
        }
        assert!(
            (area - 20_000.0).abs() < 1e-2,
            "tiles must cover dest exactly"
        );

        // The clipped last column is 200 - 3*64 = 8 wide and shows 8/64 of
        // the image; the clipped last row is 36 tall showing 36/64.
        let last = tiles
            .iter()
            .find(|t| t.tile_index == [3, 1])
            .expect("bottom-right tile");
        assert!((last.size[0] - 8.0).abs() < 1e-3);
        assert!((last.size[1] - 36.0).abs() < 1e-3);
        assert!((last.uv[0] - 0.0).abs() < 1e-6 && (last.uv[2] - 0.125).abs() < 1e-6);
        assert!((last.uv[1] - 0.0).abs() < 1e-6 && (last.uv[3] - 0.5625).abs() < 1e-6);
        // A full interior tile keeps the whole UV range.
        let first = tiles.iter().find(|t| t.tile_index == [0, 0]).unwrap();
        assert!((first.uv[2] - 1.0).abs() < 1e-6 && (first.uv[3] - 1.0).abs() < 1e-6);
    }

    #[test]
    fn test_mirror_flips_odd_tiles_and_clips_from_the_far_end() {
        let dest = Rect::from_xywh(0.0, 0.0, 80.0, 64.0);
        let tiles = generate_tiles(64, 64, &repeat_config(dest, TileMode::Mirror));
        assert_eq!(tiles.len(), 2);
        let even = tiles.iter().find(|t| t.tile_index == [0, 0]).unwrap();
        assert!((even.uv[0] - 0.0).abs() < 1e-6 && (even.uv[2] - 1.0).abs() < 1e-6);
        // Tile 1 is mirrored: it starts at u = 1 and runs backwards. Only
        // 16/64 of it is visible, so it ends at u = 0.75.
        let odd = tiles.iter().find(|t| t.tile_index == [1, 0]).unwrap();
        assert!((odd.size[0] - 16.0).abs() < 1e-3);
        assert!(
            (odd.uv[0] - 1.0).abs() < 1e-6,
            "mirrored tile starts at u=1"
        );
        assert!(
            (odd.uv[2] - 0.75).abs() < 1e-6,
            "and shows the last quarter"
        );
    }

    #[test]
    fn test_repeat_tile_count_is_bounded() {
        // Regression: a 1x1 image over a large destination allocated one
        // instance per repetition (millions), and a huge ratio overflowed
        // the i32 slot count.
        let dest = Rect::from_xywh(0.0, 0.0, 4096.0, 4096.0);
        let tiles = generate_tiles(1, 1, &repeat_config(dest, TileMode::Repeat));
        assert_eq!(tiles.len(), 1, "falls back to one repeat-sampled quad");
        let t = &tiles[0];
        assert!((t.size[0] - 4096.0).abs() < 1e-3 && (t.size[1] - 4096.0).abs() < 1e-3);
        assert!(
            (t.uv[2] - 4096.0).abs() < 1e-2,
            "UV span encodes the repeat count"
        );

        let huge = Rect::new(0.0, 0.0, f32::MAX, f32::MAX);
        let tiles = generate_tiles(1, 1, &repeat_config(huge, TileMode::Repeat));
        assert!(tiles.len() <= 1);

        let at_cap = Rect::from_xywh(0.0, 0.0, 256.0, 1.0);
        let tiles = generate_tiles(1, 1, &repeat_config(at_cap, TileMode::Repeat));
        assert_eq!(tiles.len(), MAX_TILES_PER_AXIS as usize);
    }

    #[test]
    fn test_nine_patch_zero_sized_image_emits_nothing() {
        // Regression: UVs were NaN (0/0) for a zero-sized image.
        let patch = NinePatch::uniform(10.0);
        let dest = Rect::from_xywh(0.0, 0.0, 100.0, 100.0);
        assert!(generate_nine_patch(0, 64, &patch, &dest).is_empty());
        assert!(generate_nine_patch(64, 0, &patch, &dest).is_empty());
        for t in generate_nine_patch(64, 64, &patch, &dest) {
            assert!(t.uv.iter().all(|u| u.is_finite()));
        }
    }

    #[test]
    fn test_sub_rect_source_over_tile_limit_is_not_faked_with_a_sampler() {
        // Regression: past MAX_TILES_PER_AXIS a sub-rect source was emitted
        // as one quad with u in [0.25, 250.25]. A repeat sampler wraps over
        // the whole texture, so that showed the full 4px image every 4px
        // instead of the 2px sub-rect every 2px.
        let config = TileConfig {
            tile_x: TileMode::Repeat,
            tile_y: TileMode::Clamp,
            source_rect: Rect::new(0.25, 0.0, 0.75, 1.0),
            dest_rect: Rect::from_xywh(0.0, 0.0, 1000.0, 4.0),
            ..Default::default()
        };
        assert!(generate_tiles_checked(4, 4, &config).is_none());
        assert!(generate_tiles(4, 4, &config).is_empty());
        let mirrored = TileConfig {
            tile_x: TileMode::Mirror,
            ..config
        };
        assert!(generate_tiles_checked(4, 4, &mirrored).is_none());

        // The same sub-rect below the limit is tiled discretely, every tile
        // staying inside the source span.
        let small = TileConfig {
            dest_rect: Rect::from_xywh(0.0, 0.0, 5.0, 4.0),
            ..config
        };
        let tiles = generate_tiles_checked(4, 4, &small).expect("representable");
        assert_eq!(tiles.len(), 3, "ceil(5 / 2) columns");
        for t in &tiles {
            assert!(
                t.uv[0] >= 0.25 - 1e-6 && t.uv[2] <= 0.75 + 1e-6,
                "{:?}",
                t.uv
            );
        }
        assert!((tiles[2].size[0] - 1.0).abs() < 1e-5);
        assert!((tiles[2].uv[2] - 0.5).abs() < 1e-6, "half of the 2px span");

        // A whole-image source over the limit still uses the single
        // repeat-sampled quad, with the repeat count as its UV span.
        let whole = TileConfig {
            source_rect: Rect::new(0.0, 0.0, 1.0, 1.0),
            ..config
        };
        let tiles = generate_tiles_checked(1, 4, &whole).expect("representable");
        assert_eq!(tiles.len(), 1);
        assert!(tiles[0].uv[0].abs() < 1e-6);
        assert!((tiles[0].uv[2] - 1000.0).abs() < 1e-2);
        // An empty destination is `Some(empty)`, not `None`.
        let empty = TileConfig::default();
        assert_eq!(
            generate_tiles_checked(4, 4, &empty).map(|t| t.len()),
            Some(0)
        );
    }

    /// Deterministic pseudo-random values in `[0, 1)`.
    fn lcg(state: &mut u64) -> f32 {
        *state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        #[allow(clippy::cast_precision_loss, reason = "24 random bits fit in f32")]
        let unit = (*state >> 40) as f32 / (1u64 << 24) as f32;
        unit
    }

    #[test]
    fn test_nine_patch_small_destination_scales_insets() {
        // 30x30 image with 10px insets into a 15x15 destination: the fixed
        // insets (20px per axis) do not fit, so each shrinks to 7.5px and
        // the four corners partition the destination. Previously the
        // corners kept their 10px size and overlapped each other.
        let tiles = generate_nine_patch(
            30,
            30,
            &NinePatch::uniform(10.0),
            &Rect::new(0.0, 0.0, 15.0, 15.0),
        );
        assert_eq!(tiles.len(), 4);
        for tile in &tiles {
            assert_eq!(tile.size, [7.5, 7.5]);
        }
        let corner = |index: [i32; 2]| tiles.iter().find(|t| t.tile_index == index).unwrap();
        assert_eq!(corner([-1, -1]).position, Point::new(0.0, 0.0));
        assert_eq!(corner([1, -1]).position, Point::new(7.5, 0.0));
        assert_eq!(corner([-1, 1]).position, Point::new(0.0, 7.5));
        assert_eq!(corner([1, 1]).position, Point::new(7.5, 7.5));
        // Each corner still shows its whole source inset.
        let third = 10.0 / 30.0;
        assert_eq!(corner([-1, -1]).uv, [0.0, 0.0, third, third]);

        // Unequal insets share the destination in proportion (3 : 1).
        let tiles = generate_nine_patch(
            40,
            40,
            &NinePatch::new(30.0, 0.0, 10.0, 0.0),
            &Rect::new(100.0, 0.0, 120.0, 8.0),
        );
        let widths: Vec<f32> = tiles.iter().map(|t| t.size[0]).collect();
        assert_eq!(widths, vec![15.0, 5.0]);

        // A destination that does fit is unchanged.
        let tiles = generate_nine_patch(
            30,
            30,
            &NinePatch::uniform(10.0),
            &Rect::new(0.0, 0.0, 50.0, 20.0),
        );
        assert_eq!(corner_width(&tiles, [-1, -1]), 10.0);
        assert_eq!(corner_width(&tiles, [0, -1]), 30.0);
    }

    fn corner_width(tiles: &[TileInstance], index: [i32; 2]) -> f32 {
        tiles
            .iter()
            .find(|t| t.tile_index == index)
            .map_or(0.0, |t| t.size[0])
    }

    #[test]
    fn test_nine_patch_tiles_never_overlap_and_cover_destination() {
        let mut state = 0x9e37_79b9_7f4a_7c15_u64;
        for _ in 0..2000 {
            let image_w = 1 + crate::cast_util::u32_from_scalar_sat(lcg(&mut state) * 200.0);
            let image_h = 1 + crate::cast_util::u32_from_scalar_sat(lcg(&mut state) * 200.0);
            let (width, height) = (scalar_from_u32(image_w), scalar_from_u32(image_h));
            let patch = NinePatch::new(
                lcg(&mut state) * width * 0.6,
                lcg(&mut state) * height * 0.6,
                lcg(&mut state) * width * 0.6,
                lcg(&mut state) * height * 0.6,
            );
            let left = lcg(&mut state).mul_add(100.0, -50.0);
            let top = lcg(&mut state).mul_add(100.0, -50.0);
            let dest = Rect::new(
                left,
                top,
                lcg(&mut state).mul_add(300.0, left + 0.25),
                lcg(&mut state).mul_add(300.0, top + 0.25),
            );
            let tiles = generate_nine_patch(image_w, image_h, &patch, &dest);
            let context = format!("{image_w}x{image_h} {patch:?} {dest:?}");

            let tolerance = 1e-3;
            let mut area = 0.0f64;
            for (i, a) in tiles.iter().enumerate() {
                assert!(
                    a.position.x >= dest.left - tolerance
                        && a.position.y >= dest.top - tolerance
                        && a.position.x + a.size[0] <= dest.right + tolerance
                        && a.position.y + a.size[1] <= dest.bottom + tolerance,
                    "tile outside destination: {a:?} ({context})"
                );
                area = f64::from(a.size[0]).mul_add(f64::from(a.size[1]), area);
                for b in &tiles[..i] {
                    let overlap_x = (a.position.x + a.size[0]).min(b.position.x + b.size[0])
                        - a.position.x.max(b.position.x);
                    let overlap_y = (a.position.y + a.size[1]).min(b.position.y + b.size[1])
                        - a.position.y.max(b.position.y);
                    assert!(
                        overlap_x <= tolerance || overlap_y <= tolerance,
                        "tiles overlap: {a:?} / {b:?} ({context})"
                    );
                }
            }
            let expected = f64::from(dest.width()) * f64::from(dest.height());
            assert!(
                (area - expected).abs() <= 1e-3 * expected.max(1.0),
                "tiles cover {area} of {expected} ({context})"
            );
        }
    }
}
