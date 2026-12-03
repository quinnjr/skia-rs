//! Mask and matte support for Lottie animations.
//!
//! This module handles:
//! - Mask shapes (Add, Subtract, Intersect, Difference)
//! - Track mattes (Alpha, Luma)
//! - Mask expansion and feathering

use crate::keyframe::{AnimatedProperty, KeyframeValue, PathData};
use crate::model::MaskModel;
use skia_rs_core::{Rect, Scalar};
use skia_rs_path::ops::{PathOp, op};
use skia_rs_path::{FillType, Path, PathBuilder};

/// Mask mode (boolean operation).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MaskMode {
    /// No mask.
    None,
    /// Add to mask (union).
    Add,
    /// Subtract from mask.
    Subtract,
    /// Intersect with mask.
    Intersect,
    /// Lighten (max). Not supported by Skottie: a mask in this mode is
    /// ignored, like one in [`MaskMode::None`].
    Lighten,
    /// Darken (min). Not supported by Skottie: a mask in this mode is
    /// ignored, like one in [`MaskMode::None`].
    Darken,
    /// Difference.
    Difference,
}

impl From<&str> for MaskMode {
    /// Parse a Lottie mask mode. An unrecognised mode is
    /// [`MaskMode::None`]: upstream Skottie (`GetMaskInfo`, `Layer.cpp`)
    /// ignores masks whose mode it does not support.
    fn from(s: &str) -> Self {
        match s.to_lowercase().as_str() {
            "a" | "add" => Self::Add,
            "s" | "subtract" => Self::Subtract,
            "i" | "intersect" => Self::Intersect,
            "l" | "lighten" => Self::Lighten,
            "d" | "darken" => Self::Darken,
            "f" | "difference" => Self::Difference,
            _ => Self::None,
        }
    }
}

/// Track matte mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MatteMode {
    /// No matte.
    None,
    /// Alpha matte (use alpha channel).
    Alpha,
    /// Inverted alpha matte.
    AlphaInverted,
    /// Luma matte (use luminance).
    Luma,
    /// Inverted luma matte.
    LumaInverted,
}

impl From<i32> for MatteMode {
    fn from(value: i32) -> Self {
        match value {
            1 => Self::Alpha,
            2 => Self::AlphaInverted,
            3 => Self::Luma,
            4 => Self::LumaInverted,
            _ => Self::None,
        }
    }
}

/// A mask on a layer.
#[derive(Debug, Clone)]
pub struct Mask {
    /// Mask name.
    pub name: String,
    /// Mask mode.
    pub mode: MaskMode,
    /// Mask path.
    pub path: AnimatedProperty,
    /// Mask opacity (0-100).
    pub opacity: AnimatedProperty,
    /// Inverted mask.
    pub inverted: bool,
    /// Mask expansion (pixels).
    pub expansion: AnimatedProperty,
}

impl Mask {
    /// Create a new mask.
    #[must_use]
    pub fn new(mode: MaskMode) -> Self {
        Self {
            name: String::new(),
            mode,
            path: AnimatedProperty::default(),
            opacity: AnimatedProperty::static_value(KeyframeValue::Scalar(100.0)),
            inverted: false,
            expansion: AnimatedProperty::static_value(KeyframeValue::Scalar(0.0)),
        }
    }

    /// Parse from Lottie mask model.
    pub fn from_lottie(model: &MaskModel) -> Self {
        Self {
            name: String::new(),
            mode: MaskMode::from(model.mode.as_str()),
            path: AnimatedProperty::from_lottie(&model.path),
            opacity: AnimatedProperty::from_lottie(&model.opacity),
            inverted: model.inverted,
            expansion: model.expansion.as_ref().map_or_else(
                || AnimatedProperty::static_value(KeyframeValue::Scalar(0.0)),
                AnimatedProperty::from_lottie,
            ),
        }
    }

    /// Get the mask path at a specific frame.
    #[must_use]
    pub fn path_at(&self, frame: Scalar) -> Option<Path> {
        let value = self.path.value_at(frame);

        match value {
            KeyframeValue::Path(path_data) => Some(path_data_to_path(&path_data)),
            _ => None,
        }
    }

    /// Get the opacity at a specific frame (0.0 - 1.0).
    #[must_use]
    pub fn opacity_at(&self, frame: Scalar) -> Scalar {
        let opacity = self.opacity.value_at(frame).as_scalar().unwrap_or(100.0);
        (opacity / 100.0).clamp(0.0, 1.0)
    }

    /// Get the expansion at a specific frame.
    #[must_use]
    pub fn expansion_at(&self, frame: Scalar) -> Scalar {
        self.expansion.value_at(frame).as_scalar().unwrap_or(0.0)
    }

    /// Check if this mask takes part in rendering: every mask in Add,
    /// Subtract, Intersect or Difference mode does, at any opacity. Masks
    /// in None, Lighten or Darken mode are ignored, as upstream Skottie
    /// ignores modes it does not support: they neither seed the mask
    /// region nor count towards [`MAX_MASKS_PER_LAYER`].
    ///
    /// A mask at 0% opacity is not the same as no mask. It contributes zero
    /// coverage, so a layer whose only mask is an Add at 0% is hidden, and
    /// an Intersect at 0% hides whatever the masks before it let through.
    /// Only a Subtract (or Difference) at 0% leaves the result unchanged.
    #[must_use]
    pub const fn is_active(&self, _frame: Scalar) -> bool {
        matches!(
            self.mode,
            MaskMode::Add | MaskMode::Subtract | MaskMode::Intersect | MaskMode::Difference
        )
    }
}

/// Convert `PathData` to skia Path.
fn path_data_to_path(data: &PathData) -> Path {
    let mut builder = PathBuilder::new();

    if data.vertices.is_empty() {
        return builder.build();
    }

    let n = data.vertices.len();
    builder.move_to(data.vertices[0][0], data.vertices[0][1]);

    for i in 1..n {
        let prev = i - 1;
        let out_t = data.out_tangents.get(prev).copied().unwrap_or([0.0, 0.0]);
        let in_t = data.in_tangents.get(i).copied().unwrap_or([0.0, 0.0]);

        let c1 = [
            data.vertices[prev][0] + out_t[0],
            data.vertices[prev][1] + out_t[1],
        ];
        let c2 = [data.vertices[i][0] + in_t[0], data.vertices[i][1] + in_t[1]];

        if out_t == [0.0, 0.0] && in_t == [0.0, 0.0] {
            builder.line_to(data.vertices[i][0], data.vertices[i][1]);
        } else {
            builder.cubic_to(
                c1[0],
                c1[1],
                c2[0],
                c2[1],
                data.vertices[i][0],
                data.vertices[i][1],
            );
        }
    }

    if data.closed && n > 1 {
        let last = n - 1;
        let out_t = data.out_tangents.get(last).copied().unwrap_or([0.0, 0.0]);
        let in_t = data.in_tangents.first().copied().unwrap_or([0.0, 0.0]);

        let c1 = [
            data.vertices[last][0] + out_t[0],
            data.vertices[last][1] + out_t[1],
        ];
        let c2 = [data.vertices[0][0] + in_t[0], data.vertices[0][1] + in_t[1]];

        if !(out_t == [0.0, 0.0] && in_t == [0.0, 0.0]) {
            builder.cubic_to(
                c1[0],
                c1[1],
                c2[0],
                c2[1],
                data.vertices[0][0],
                data.vertices[0][1],
            );
        }
        builder.close();
    }

    builder.build()
}

/// Mask group for a layer (combines multiple masks).
#[derive(Debug, Clone, Default)]
pub struct MaskGroup {
    /// Individual masks.
    pub masks: Vec<Mask>,
}

impl MaskGroup {
    /// Create a new empty mask group.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Add a mask.
    pub fn add(&mut self, mask: Mask) {
        self.masks.push(mask);
    }

    /// Check if the group has any active masks.
    #[must_use]
    pub fn has_active_masks(&self, frame: Scalar) -> bool {
        self.masks.iter().any(|m| m.is_active(frame))
    }
}

/// Maximum number of (active) masks combined per layer.
///
/// Further masks are ignored. Each mask the renderer combines costs an
/// offscreen layer (or a clip), so the count must not grow without bound
/// with the document. Real layers carry a handful of masks.
pub const MAX_MASKS_PER_LAYER: usize = 32;

/// The masks of a layer that take part in rendering at `frame`: active,
/// with geometry, and within [`MAX_MASKS_PER_LAYER`].
fn effective_masks(masks: &[Mask], frame: Scalar) -> impl Iterator<Item = (&Mask, Path)> {
    masks
        .iter()
        .filter(move |m| m.is_active(frame))
        .take(MAX_MASKS_PER_LAYER)
        .filter_map(move |m| m.path_at(frame).map(|path| (m, path)))
}

/// The expansion of a mask at `frame`; a non-finite value reads as none.
fn finite_expansion(mask: &Mask, frame: Scalar) -> Scalar {
    let expansion = mask.expansion_at(frame);
    if expansion.is_finite() {
        expansion
    } else {
        0.0
    }
}

/// A layer's masks as a list of clips to intersect, made without
/// combining any two mask outlines (see [`clip_chain`]).
#[derive(Debug, Clone)]
pub(crate) struct ClipChain {
    /// Clips to apply in turn (each intersects the previous ones); an
    /// inverse fill type clips to everything outside the outline. No clips
    /// at all leaves everything visible.
    pub clips: Vec<Path>,
    /// Whether the clips are exactly the coverage of the masks. When
    /// `false` the clips are an approximation and the masks must be
    /// rendered as coverage (see [`coverage_steps`]) to be exact.
    pub exact: bool,
}

/// `path` with its fill type inverted: everything outside the outline.
const fn inverse(mut path: Path) -> Path {
    let fill = path.fill_type().inverse();
    path.set_fill_type(fill);
    path
}

/// Express a layer's masks as clips to intersect, without boolean
/// operations on their outlines (whose cost grows with how many edges
/// cross, which cannot be known before doing them).
///
/// The region is tracked as an intersection of clips, following the rules
/// of [`coverage_steps`]: the first mask is the seed (inverted when its
/// mode is Subtract, flipped again by its own `inv`); a later Intersect
/// adds its outline as a clip, a Subtract adds its complement (an inverse
/// fill). An Add or Difference is exact only while the region is
/// everything or nothing (Add to everything changes nothing; Difference
/// with everything is the complement; either with nothing is the mask
/// itself).
///
/// The result is `exact` when every mask is fully opaque (or at exactly
/// 0%, whose contribution is known), has no expansion, and every Add and
/// Difference fell into one of those cases. Otherwise it approximates:
/// partial opacity reads as opaque, expansion is ignored, a non-inverted
/// Add while the region is a single outline is merged into that outline
/// (a union where the outlines wind the same way) and any other Add or
/// Difference is ignored. The approximation is for canvases without
/// offscreen layers, which cannot composite coverage.
///
/// Returns `None` when no mask takes part (nothing to clip to).
pub(crate) fn clip_chain(masks: &[Mask], frame: Scalar) -> Option<ClipChain> {
    let nothing = || vec![Path::default()];
    let mut clips: Option<Vec<Path>> = None;
    let mut exact = true;
    for (mask, path) in effective_masks(masks, frame) {
        let opacity = mask.opacity_at(frame);
        let zero = opacity <= 0.0;
        if !zero && (opacity < 1.0 || finite_expansion(mask, frame) != 0.0) {
            exact = false;
        }
        let Some(region) = clips.as_mut() else {
            // The first mask seeds the region in "source" mode.
            let subtract = mask.mode == MaskMode::Subtract;
            clips = Some(if zero {
                // No coverage: nothing, or everything for a Subtract,
                // which then removes nothing.
                if subtract { Vec::new() } else { nothing() }
            } else if mask.inverted == subtract {
                vec![path]
            } else {
                vec![inverse(path)]
            });
            continue;
        };
        let is_nothing = matches!(region.as_slice(), [only] if only.is_empty() && !only.fill_type().is_inverse());
        match mask.mode {
            MaskMode::Intersect if zero => *region = nothing(),
            MaskMode::Intersect => {
                region.push(if mask.inverted { inverse(path) } else { path });
            }
            MaskMode::Subtract | MaskMode::Add | MaskMode::Difference if zero => {}
            MaskMode::Subtract => {
                region.push(if mask.inverted { path } else { inverse(path) });
            }
            MaskMode::Add | MaskMode::Difference if is_nothing => {
                *region = vec![if mask.inverted { inverse(path) } else { path }];
            }
            MaskMode::Add if region.is_empty() => {}
            MaskMode::Difference if region.is_empty() => {
                region.push(if mask.inverted { path } else { inverse(path) });
            }
            MaskMode::Add => {
                exact = false;
                if let [only] = region.as_mut_slice()
                    && !mask.inverted
                    && !only.fill_type().is_inverse()
                {
                    let mut merged = PathBuilder::new();
                    merged.add_path(only);
                    merged.add_path(&path);
                    *only = merged.build();
                }
            }
            MaskMode::Difference => exact = false,
            MaskMode::None | MaskMode::Lighten | MaskMode::Darken => {}
        }
    }
    clips.map(|clips| ClipChain { clips, exact })
}

/// Most line segments the two operands of one boolean operation on mask
/// outlines may flatten to together (see [`combined_clip`]). Past it the
/// masks are not combined. It keeps the operation in the range the costs
/// below were measured on: past about a thousand segments the sweep slows
/// down several times more than they grow.
pub(crate) const MAX_COMBINED_SEGMENTS: u64 = 512;

/// Most line segments one curve flattens to (the flattener's subdivision
/// depth limit, `2^12`).
const MAX_SEGMENTS_PER_CURVE: u64 = 4096;

/// Geometry units charged per pair of flattened segments of one boolean
/// operation's operands (together), for testing whether the two touch
/// (about 3.5 ns each in an optimized build).
const UNITS_PER_SEGMENT_TEST: u64 = 1;

/// Geometry units charged for one boolean operation per segment of its
/// flattened operands (together), per pair of those segments that touch.
///
/// The sweep resolves every crossing, and each costs up to about the
/// segment count: a self-intersecting star polygon of n segments crosses
/// itself about n^2 / 4 times, and the operation takes about 11 ns per
/// segment and crossing in an optimized build (0.75 s at 511 segments), so
/// the cost grows with the cube of the segment count. Charged as 4 units
/// (20 ns), the boolean operations of a frame stay under about a second.
/// Segments that only share an endpoint count as touching, so outlines
/// that cross nothing are still charged the square of their size.
const UNITS_PER_SEGMENT_CROSSING: u64 = 4;

/// Geometry units reserved for flattening both operands of one boolean
/// operation: up to [`MAX_COMBINED_SEGMENTS`] for each, plus the curve
/// that crosses the limit.
const FLATTEN_UNITS: u64 = 2 * (MAX_COMBINED_SEGMENTS + MAX_SEGMENTS_PER_CURVE);

/// One straight edge of a flattened outline.
type Segment = (skia_rs_core::Point, skia_rs_core::Point);

/// Flatten `path` into line segments at the tolerance the boolean
/// operations use, keeping its fill type, and append every edge it fills
/// along to `edges`: its lines and each contour's closing edge, implicit or
/// not. `None` once that is more than `max_segments` edges (or for a conic,
/// which mask outlines never have).
fn flatten_for_op(path: &Path, max_segments: u64, edges: &mut Vec<Segment>) -> Option<Path> {
    use skia_rs_core::Point;
    use skia_rs_path::PathElement;
    use skia_rs_path::flatten::{flatten_cubic_adaptive, flatten_quad_adaptive};

    // As `skia_rs_path::ops` does: a thousandth of the outline's extent,
    // at most half a unit.
    let bounds = path.bounds();
    let extent = bounds.width().max(bounds.height());
    let tolerance = if extent > 0.0 {
        (extent * 1e-3).min(0.5)
    } else {
        0.5
    };

    let first = edges.len();
    let max_edges = first.saturating_add(usize::try_from(max_segments).unwrap_or(usize::MAX));
    let mut builder = PathBuilder::with_fill_type(path.fill_type());
    let mut points = Vec::new();
    let mut start = Point::new(0.0, 0.0);
    let mut current = start;
    // Close the contour that ends at `current` back to `start`.
    let close = |edges: &mut Vec<Segment>, start: Point, current: Point| {
        if current != start {
            edges.push((current, start));
        }
    };
    for element in path {
        points.clear();
        match element {
            PathElement::Move(p) => {
                close(edges, start, current);
                builder.move_to(p.x, p.y);
                start = p;
                current = p;
            }
            PathElement::Close => {
                close(edges, start, current);
                builder.close();
                current = start;
            }
            PathElement::Line(p) => points.push(p),
            PathElement::Quad(c, p) => flatten_quad_adaptive(&mut points, current, c, p, tolerance),
            PathElement::Cubic(c1, c2, p) => {
                flatten_cubic_adaptive(&mut points, current, c1, c2, p, tolerance);
            }
            PathElement::Conic(..) => return None,
        }
        for &p in &points {
            edges.push((current, p));
            builder.line_to(p.x, p.y);
            current = p;
        }
        if edges.len() > max_edges {
            return None;
        }
    }
    close(edges, start, current);
    (edges.len() <= max_edges).then(|| builder.build())
}

/// Whether two segments share at least one point (end points included).
fn segments_touch(a: Segment, b: Segment) -> bool {
    let (ax0, ax1) = (a.0.x.min(a.1.x), a.0.x.max(a.1.x));
    let (ay0, ay1) = (a.0.y.min(a.1.y), a.0.y.max(a.1.y));
    let (bx0, bx1) = (b.0.x.min(b.1.x), b.0.x.max(b.1.x));
    let (by0, by1) = (b.0.y.min(b.1.y), b.0.y.max(b.1.y));
    if ax1 < bx0 || bx1 < ax0 || ay1 < by0 || by1 < ay0 {
        return false;
    }
    // The sign of the turn from `p -> q` to `p -> r`, in f64 (the count
    // only sets a charge, so a near miss read as a touch is harmless).
    let side = |p: skia_rs_core::Point, q: skia_rs_core::Point, r: skia_rs_core::Point| {
        let (qx, qy) = (
            f64::from(q.x) - f64::from(p.x),
            f64::from(q.y) - f64::from(p.y),
        );
        let (rx, ry) = (
            f64::from(r.x) - f64::from(p.x),
            f64::from(r.y) - f64::from(p.y),
        );
        let cross = qx.mul_add(ry, -(qy * rx));
        if cross > 0.0 {
            1
        } else if cross < 0.0 {
            -1
        } else {
            0
        }
    };
    // Apart when both ends of one lie strictly on the same side of the
    // other; touching (or collinear and overlapping, which the boxes
    // checked) otherwise.
    let apart = |s: Segment, t: Segment| {
        let (d0, d1) = (side(s.0, s.1, t.0), side(s.0, s.1, t.1));
        d0 * d1 > 0
    };
    !apart(a, b) && !apart(b, a)
}

/// Number of pairs of `edges` that touch (see [`segments_touch`]).
fn touching_pairs(edges: &[Segment]) -> u64 {
    let mut count = 0;
    for (i, &a) in edges.iter().enumerate() {
        count += units(
            edges[i + 1..]
                .iter()
                .filter(|&&b| segments_touch(a, b))
                .count(),
        );
    }
    count
}

/// `count` as a charge.
fn units(count: usize) -> u64 {
    u64::try_from(count).unwrap_or(u64::MAX)
}

/// Charge `cost` to `spent` if it fits in what is left of `limit`.
const fn charge(cost: u64, limit: u64, spent: &mut u64) -> Option<()> {
    if limit.saturating_sub(*spent) < cost {
        return None;
    }
    *spent += cost;
    Some(())
}

/// `a` combined with `b` by `operation`, if that fits in `limit` geometry
/// units. Both are flattened first, so the sweep's input is known, and the
/// operation is refused when its operands have more than
/// [`MAX_COMBINED_SEGMENTS`] segments together. Their segments are then
/// tested pairwise for contact ([`UNITS_PER_SEGMENT_TEST`] per pair), and
/// the operation is charged by the segment count times the touching pairs
/// ([`UNITS_PER_SEGMENT_CROSSING`]). Adds what each step spends to `spent`,
/// before doing it; `None` as soon as a step does not fit.
fn bounded_op(a: &Path, b: &Path, operation: PathOp, limit: u64, spent: &mut u64) -> Option<Path> {
    charge(FLATTEN_UNITS, limit, spent)?;
    let mut edges = Vec::new();
    let a = flatten_for_op(a, MAX_COMBINED_SEGMENTS, &mut edges)?;
    let left = MAX_COMBINED_SEGMENTS - units(edges.len());
    let b = flatten_for_op(b, left, &mut edges)?;
    let segments = units(edges.len());
    charge(
        segments * segments.saturating_sub(1) / 2 * UNITS_PER_SEGMENT_TEST,
        limit,
        spent,
    )?;
    let touching = touching_pairs(&edges);
    charge(
        segments * touching * UNITS_PER_SEGMENT_CROSSING,
        limit,
        spent,
    )?;
    op(&a, &b, operation)
}

/// Combine a layer's masks into one clip with path boolean operations,
/// exactly as upstream `AttachMask` (`Layer.cpp`) merges opaque masks
/// (Add is a union, Subtract a difference, Intersect an intersection and
/// Difference an exclusive or; `inv` and a first Subtract complement the
/// outline, here as an inverse fill type).
///
/// Only for masks that are all fully opaque (or at exactly 0%, see
/// [`build_clip`]) with no expansion: otherwise `None` straight away.
/// Every operation is bounded and charged before it runs (see
/// [`bounded_op`]); `None` when one does not fit in `limit` geometry units
/// or cannot be computed. Returns the clip and the geometry units spent,
/// which are never more than `limit`.
pub(crate) fn combined_clip(masks: &[Mask], frame: Scalar, limit: u64) -> (Option<Path>, u64) {
    let translucent = masks
        .iter()
        .filter(|m| m.is_active(frame))
        .take(MAX_MASKS_PER_LAYER)
        .any(|m| {
            let opacity = m.opacity_at(frame);
            opacity > 0.0 && (opacity < 1.0 || finite_expansion(m, frame) != 0.0)
        });
    if translucent {
        return (None, 0);
    }

    let mut spent = 0;
    let mut region: Option<Path> = None;
    for (mask, path) in effective_masks(masks, frame) {
        let zero = mask.opacity_at(frame) <= 0.0;
        let Some(current) = region.take() else {
            // The first mask seeds the region in "source" mode.
            let subtract = mask.mode == MaskMode::Subtract;
            region = Some(if zero {
                // Nothing, or everything for a Subtract (which then
                // removes nothing).
                if subtract {
                    inverse(Path::default())
                } else {
                    Path::default()
                }
            } else if mask.inverted == subtract {
                path
            } else {
                inverse(path)
            });
            continue;
        };
        let operation = match mask.mode {
            MaskMode::Intersect if zero => {
                region = Some(Path::default());
                continue;
            }
            MaskMode::Add => PathOp::Union,
            MaskMode::Subtract => PathOp::Difference,
            MaskMode::Intersect => PathOp::Intersect,
            MaskMode::Difference => PathOp::Xor,
            MaskMode::None | MaskMode::Lighten | MaskMode::Darken => {
                region = Some(current);
                continue;
            }
        };
        if zero {
            region = Some(current);
            continue;
        }
        let operand = if mask.inverted { inverse(path) } else { path };
        let Some(combined) = bounded_op(&current, &operand, operation, limit, &mut spent) else {
            return (None, spent);
        };
        region = Some(combined);
    }
    (region, spent)
}

/// One mask of a layer, resolved for coverage rendering: its outline is
/// drawn (grown or shrunk by `expansion`, complemented within `bounds` when
/// `inverted`) and composited onto the coverage accumulated by the previous
/// steps at `opacity` with `blend`.
#[derive(Debug, Clone)]
pub(crate) struct CoverageStep {
    /// Mask outline in layer space.
    pub path: Path,
    /// Whether the mask covers everything *but* its outline.
    pub inverted: bool,
    /// Region an inverted mask is complemented within.
    pub bounds: Rect,
    /// Outward (positive) or inward (negative) offset of the outline.
    pub expansion: Scalar,
    /// Mask opacity, `0.0..=1.0`.
    pub opacity: Scalar,
    /// Blend mode that combines this mask with the previous ones.
    pub blend: skia_rs_paint::BlendMode,
}

/// Resolve a layer's masks into coverage steps, in order.
///
/// The combination rules are those of [`build_clip`] (upstream
/// `AttachMask`, `Layer.cpp`), expressed as blend modes so that each mask's
/// opacity scales its contribution: the first mask draws as source, Add is
/// source-over, Subtract destination-out, Intersect destination-in and
/// Difference xor.
///
/// A first mask whose mode is Subtract removes its outline from the whole
/// of `bounds`: the coverage is seeded with `bounds` and the mask is then
/// applied as destination-out like any later Subtract. At full opacity that
/// is the inverted outline `build_clip` uses; at partial opacity the mask
/// removes only that fraction, down to nothing at 0%, so an opacity
/// animated to zero fades the mask out instead of hiding the layer.
pub(crate) fn coverage_steps(masks: &[Mask], frame: Scalar, bounds: Rect) -> Vec<CoverageStep> {
    use skia_rs_paint::BlendMode;

    let mut steps: Vec<CoverageStep> = Vec::new();
    for (mask, path) in effective_masks(masks, frame) {
        if steps.is_empty() && mask.mode == MaskMode::Subtract {
            let mut everything = PathBuilder::new();
            everything.add_rect(&bounds);
            steps.push(CoverageStep {
                path: everything.build(),
                inverted: false,
                bounds,
                expansion: 0.0,
                opacity: 1.0,
                blend: BlendMode::SrcOver,
            });
        }
        let (inverted, blend) = if steps.is_empty() {
            (mask.inverted, BlendMode::SrcOver)
        } else {
            let blend = match mask.mode {
                MaskMode::Add => BlendMode::SrcOver,
                MaskMode::Subtract => BlendMode::DstOut,
                MaskMode::Intersect => BlendMode::DstIn,
                MaskMode::Difference => BlendMode::Xor,
                MaskMode::None | MaskMode::Lighten | MaskMode::Darken => continue,
            };
            (mask.inverted, blend)
        };
        steps.push(CoverageStep {
            path,
            inverted,
            bounds,
            expansion: finite_expansion(mask, frame),
            opacity: mask.opacity_at(frame),
            blend,
        });
    }
    steps
}

/// Build the combined clip path for a set of masks at a frame.
///
/// Matches upstream `AttachMask` (`Layer.cpp`): Add unions, Subtract
/// subtracts (`kDstOut`), Intersect intersects, Difference xors; `inv`
/// inverts an individual mask's geometry (relative to `bounds`); the
/// *first* mask in the stack always draws in "source" mode, with its
/// effective inversion flipped when its own mode is Subtract.
///
/// The clip treats every active mask as fully opaque, except one at
/// exactly 0% opacity, and ignores mask expansion; the renderer uses it
/// when no mask needs more than that. A mask at 0% contributes zero
/// coverage: as the first mask it leaves nothing (everything, for a
/// Subtract, which then removes nothing); later, an Add, Subtract or
/// Difference changes nothing and an Intersect leaves nothing. At most
/// [`MAX_MASKS_PER_LAYER`] active masks are combined.
///
/// Returns `None` when there is nothing to clip to (no active mask with
/// geometry); an empty path means the layer is masked out entirely.
///
/// This combines the outlines with path boolean operations, whose cost
/// grows with how many edges cross each other and so cannot be bounded
/// from the size of the masks. The renderer does not use it: it draws the
/// masks as coverage, or as a chain of clips, instead.
#[must_use]
pub fn build_clip(masks: &[Mask], frame: Scalar, bounds: Rect) -> Option<Path> {
    let mut result: Option<Path> = None;

    for (mask, path) in effective_masks(masks, frame) {
        if mask.opacity_at(frame) <= 0.0 {
            result = Some(match (result, mask.mode) {
                (None, MaskMode::Subtract) => {
                    let mut everything = PathBuilder::new();
                    everything.add_rect(&bounds);
                    everything.build()
                }
                (None, _) | (Some(_), MaskMode::Intersect) => Path::default(),
                (Some(acc), _) => acc,
            });
            continue;
        }
        // "First" means the mask that seeds the accumulated clip, i.e. the
        // first active mask that actually has geometry — not merely the
        // first active entry.
        let effective_inverted = if result.is_none() {
            // First mask: always "source" mode; Subtract's geometry is
            // implicitly inverted, so an explicit `inv` flag flips it back.
            mask.inverted != (mask.mode == MaskMode::Subtract)
        } else {
            mask.inverted
        };

        let path = if effective_inverted {
            invert_path(&path, bounds)
        } else {
            path
        };

        result = Some(match result {
            None => path,
            Some(acc) => {
                let combined = match mask.mode {
                    MaskMode::Add => op(&acc, &path, PathOp::Union),
                    MaskMode::Subtract => op(&acc, &path, PathOp::Difference),
                    MaskMode::Intersect => op(&acc, &path, PathOp::Intersect),
                    MaskMode::Difference => op(&acc, &path, PathOp::Xor),
                    _ => Some(acc.clone()),
                };
                combined.unwrap_or(acc)
            }
        });
    }

    result
}

/// Invert a path's geometry relative to `bounds` (i.e. "everywhere in
/// `bounds` except `path`"), used to resolve Lottie's `inv` mask flag.
fn invert_path(path: &Path, bounds: Rect) -> Path {
    let mut universe = PathBuilder::new();
    universe.add_rect(&bounds);
    let universe = universe.build();
    op(&universe, path, PathOp::Difference).unwrap_or_else(|| {
        let mut p = path.clone();
        p.set_fill_type(FillType::InverseWinding);
        p
    })
}

#[cfg(test)]
#[allow(
    clippy::float_cmp,
    reason = "tests assert exact keyframe/interpolation output values, not tolerances"
)]
mod tests {
    use super::*;

    #[test]
    fn test_mask_mode_from_string() {
        assert_eq!(MaskMode::from("a"), MaskMode::Add);
        assert_eq!(MaskMode::from("s"), MaskMode::Subtract);
        assert_eq!(MaskMode::from("i"), MaskMode::Intersect);
        assert_eq!(MaskMode::from("n"), MaskMode::None);
        assert_eq!(MaskMode::from("f"), MaskMode::Difference);
        // Modes Skottie does not support are ignored, not read as Add.
        assert_eq!(MaskMode::from("x"), MaskMode::None);
        assert_eq!(MaskMode::from(""), MaskMode::None);
    }

    /// Lighten, Darken and unknown modes are ignored everywhere: they do
    /// not seed the region (a lone one leaves the layer unmasked), add no
    /// coverage and do not count towards the per-layer cap.
    #[test]
    fn test_unsupported_mask_modes_are_ignored() {
        let bounds = Rect::from_xywh(0.0, 0.0, 100.0, 100.0);
        for mode in [MaskMode::Lighten, MaskMode::Darken, MaskMode::from("?")] {
            let ignored = rect_mask(mode, 0.0, 0.0, 10.0, 10.0, false);
            assert!(!ignored.is_active(0.0));
            assert!(clip_chain(std::slice::from_ref(&ignored), 0.0).is_none());
            assert!(build_clip(std::slice::from_ref(&ignored), 0.0, bounds).is_none());
            assert!(coverage_steps(std::slice::from_ref(&ignored), 0.0, bounds).is_empty());

            // Ahead of a Subtract, the Subtract still seeds the region.
            let masks = [
                ignored.clone(),
                rect_mask(MaskMode::Subtract, 25.0, 25.0, 50.0, 50.0, false),
            ];
            let chain = clip_chain(&masks, 0.0).unwrap();
            assert!(chain.exact);
            assert!(chain.clips[0].contains(skia_rs_core::Point::new(5.0, 5.0)));
            assert_eq!(coverage_steps(&masks, 0.0, bounds).len(), 2);

            // They do not use up the cap.
            let mut many = vec![ignored; MAX_MASKS_PER_LAYER];
            many.push(rect_mask(MaskMode::Add, 0.0, 0.0, 10.0, 10.0, false));
            assert_eq!(coverage_steps(&many, 0.0, bounds).len(), 1);
        }
    }

    #[test]
    fn test_matte_mode_from_int() {
        assert_eq!(MatteMode::from(1), MatteMode::Alpha);
        assert_eq!(MatteMode::from(3), MatteMode::Luma);
        assert_eq!(MatteMode::from(0), MatteMode::None);
    }

    #[test]
    fn test_mask_opacity() {
        let mask = Mask::new(MaskMode::Add);
        assert_eq!(mask.opacity_at(0.0), 1.0); // Default 100%
    }

    #[test]
    fn test_mask_group() {
        let mut group = MaskGroup::new();
        group.add(Mask::new(MaskMode::Add));
        group.add(Mask::new(MaskMode::Subtract));

        assert_eq!(group.masks.len(), 2);
    }

    fn rect_mask(mode: MaskMode, x: Scalar, y: Scalar, w: Scalar, h: Scalar, inv: bool) -> Mask {
        let path_data = PathData {
            vertices: vec![[x, y], [x + w, y], [x + w, y + h], [x, y + h]],
            in_tangents: vec![[0.0, 0.0]; 4],
            out_tangents: vec![[0.0, 0.0]; 4],
            closed: true,
        };

        Mask {
            name: String::new(),
            mode,
            path: AnimatedProperty::static_value(KeyframeValue::Path(path_data)),
            opacity: AnimatedProperty::static_value(KeyframeValue::Scalar(100.0)),
            inverted: inv,
            expansion: AnimatedProperty::static_value(KeyframeValue::Scalar(0.0)),
        }
    }

    #[test]
    fn test_build_clip_subtract_removes_geometry() {
        let masks = vec![
            rect_mask(MaskMode::Add, 0.0, 0.0, 100.0, 100.0, false),
            rect_mask(MaskMode::Subtract, 25.0, 25.0, 50.0, 50.0, false),
        ];
        let bounds = skia_rs_core::Rect::from_xywh(0.0, 0.0, 100.0, 100.0);
        let clip = build_clip(&masks, 0.0, bounds).unwrap();

        // The subtracted center should no longer be inside the clip region.
        assert!(!clip.contains(skia_rs_core::Point::new(50.0, 50.0)));
        // A corner still inside the outer rect (but outside the hole) should remain.
        assert!(clip.contains(skia_rs_core::Point::new(5.0, 5.0)));
    }

    #[test]
    fn test_build_clip_seeding_skips_pathless_first_mask() {
        // The first active mask has no path geometry at all; the Subtract
        // mask that follows therefore seeds the clip and must be treated as
        // the first mask (implicitly inverted), not as a plain region.
        let pathless = Mask::new(MaskMode::Add);
        let masks = vec![
            pathless,
            rect_mask(MaskMode::Subtract, 25.0, 25.0, 50.0, 50.0, false),
        ];
        let bounds = skia_rs_core::Rect::from_xywh(0.0, 0.0, 100.0, 100.0);
        let clip = build_clip(&masks, 0.0, bounds).unwrap();

        assert!(!clip.contains(skia_rs_core::Point::new(50.0, 50.0)));
        assert!(clip.contains(skia_rs_core::Point::new(5.0, 5.0)));
    }

    #[test]
    fn test_build_clip_intersect_shrinks_geometry() {
        let masks = vec![
            rect_mask(MaskMode::Add, 0.0, 0.0, 100.0, 100.0, false),
            rect_mask(MaskMode::Intersect, 25.0, 25.0, 50.0, 50.0, false),
        ];
        let bounds = skia_rs_core::Rect::from_xywh(0.0, 0.0, 100.0, 100.0);
        let clip = build_clip(&masks, 0.0, bounds).unwrap();

        assert!(clip.contains(skia_rs_core::Point::new(50.0, 50.0)));
        // Outside the intersected (smaller) region.
        assert!(!clip.contains(skia_rs_core::Point::new(5.0, 5.0)));
    }

    #[test]
    fn test_build_clip_add_unions_geometry() {
        let masks = vec![
            rect_mask(MaskMode::Add, 0.0, 0.0, 40.0, 40.0, false),
            rect_mask(MaskMode::Add, 60.0, 60.0, 40.0, 40.0, false),
        ];
        let bounds = skia_rs_core::Rect::from_xywh(0.0, 0.0, 100.0, 100.0);
        let clip = build_clip(&masks, 0.0, bounds).unwrap();

        assert!(clip.contains(skia_rs_core::Point::new(20.0, 20.0)));
        assert!(clip.contains(skia_rs_core::Point::new(80.0, 80.0)));
        assert!(!clip.contains(skia_rs_core::Point::new(50.0, 50.0)));
    }

    /// Combining masks is bounded per layer: masks past the cap are ignored.
    #[test]
    fn test_mask_count_is_bounded_per_layer() {
        let bounds = Rect::from_xywh(0.0, 0.0, 10_000.0, 100.0);
        // Disjoint 10x10 squares, 20 apart.
        let masks: Vec<Mask> = (0..MAX_MASKS_PER_LAYER + 20)
            .map(|i| {
                let x = Scalar::from(u16::try_from(i).unwrap()) * 20.0;
                rect_mask(MaskMode::Add, x, 0.0, 10.0, 10.0, false)
            })
            .collect();
        let clip = build_clip(&masks, 0.0, bounds).unwrap();
        let last = Scalar::from(u16::try_from(MAX_MASKS_PER_LAYER - 1).unwrap()) * 20.0;
        assert_eq!(clip.bounds().right, last + 10.0);
        assert_eq!(
            coverage_steps(&masks, 0.0, bounds).len(),
            MAX_MASKS_PER_LAYER
        );
        // Opaque Adds of disjoint outlines are not a chain of clips.
        assert!(!clip_chain(&masks, 0.0).unwrap().exact);
    }

    #[test]
    fn test_coverage_steps_follow_the_clip_rules() {
        use skia_rs_paint::BlendMode;

        let bounds = Rect::from_xywh(0.0, 0.0, 100.0, 100.0);
        let mut half = rect_mask(MaskMode::Subtract, 0.0, 0.0, 50.0, 50.0, false);
        half.opacity = AnimatedProperty::static_value(KeyframeValue::Scalar(50.0));
        let mut grown = rect_mask(MaskMode::Intersect, 0.0, 0.0, 50.0, 50.0, true);
        grown.expansion = AnimatedProperty::static_value(KeyframeValue::Scalar(4.0));
        let masks = vec![
            half.clone(),
            rect_mask(MaskMode::Add, 0.0, 0.0, 10.0, 10.0, false),
            half,
            grown.clone(),
            rect_mask(MaskMode::Difference, 0.0, 0.0, 10.0, 10.0, false),
            rect_mask(MaskMode::Lighten, 0.0, 0.0, 10.0, 10.0, false),
        ];
        assert!(!clip_chain(&masks, 0.0).unwrap().exact);
        assert!(!clip_chain(&[grown], 0.0).unwrap().exact);
        let steps = coverage_steps(&masks, 0.0, bounds);
        let summary: Vec<(BlendMode, bool, Scalar, Scalar)> = steps
            .iter()
            .map(|s| (s.blend, s.inverted, s.opacity, s.expansion))
            .collect();
        assert_eq!(
            summary,
            vec![
                // First mask is a Subtract: the bounds as source, then the
                // mask removed from them at its opacity.
                (BlendMode::SrcOver, false, 1.0, 0.0),
                (BlendMode::DstOut, false, 0.5, 0.0),
                (BlendMode::SrcOver, false, 1.0, 0.0),
                (BlendMode::DstOut, false, 0.5, 0.0),
                (BlendMode::DstIn, true, 1.0, 4.0),
                (BlendMode::Xor, false, 1.0, 0.0),
            ]
        );
    }

    /// `rect_mask` with its outline wound the other way.
    fn reversed_rect_mask(mode: MaskMode, x: Scalar, y: Scalar, w: Scalar, h: Scalar) -> Mask {
        let mut mask = rect_mask(mode, x, y, w, h, false);
        if let KeyframeValue::Path(data) = mask.path.value_at(0.0) {
            mask.path = AnimatedProperty::static_value(KeyframeValue::Path(data.reversed()));
        }
        mask
    }

    /// Opaque masks that add or take a difference combine exactly into one
    /// clip, whatever way their outlines wind.
    #[test]
    fn test_combined_clip_is_exact_for_opaque_masks() {
        let at = |clip: &Path, x: Scalar, y: Scalar| clip.contains(skia_rs_core::Point::new(x, y));
        let combine = |masks: &[Mask]| {
            let (clip, spent) = combined_clip(masks, 0.0, u64::MAX);
            assert!(spent > 0);
            clip.unwrap()
        };
        let a = rect_mask(MaskMode::Add, 0.0, 0.0, 100.0, 100.0, false);

        // Opposite windings: the overlap is not a hole.
        let b = reversed_rect_mask(MaskMode::Add, 50.0, 50.0, 100.0, 100.0);
        let clip = combine(&[a.clone(), b]);
        assert!(at(&clip, 75.0, 75.0) && at(&clip, 25.0, 25.0) && at(&clip, 125.0, 125.0));
        assert!(!at(&clip, 125.0, 25.0));

        // Add A, Subtract C, Add B: B's own part is kept, C's hole in A
        // stays where B does not cover it.
        let clip = combine(&[
            a.clone(),
            rect_mask(MaskMode::Subtract, 10.0, 10.0, 30.0, 30.0, false),
            rect_mask(MaskMode::Add, 30.0, 30.0, 100.0, 100.0, false),
        ]);
        assert!(at(&clip, 120.0, 120.0) && at(&clip, 35.0, 35.0));
        assert!(!at(&clip, 20.0, 20.0) && at(&clip, 5.0, 5.0));

        // Add A, Difference B: the overlap is removed.
        let clip = combine(&[
            a.clone(),
            rect_mask(MaskMode::Difference, 50.0, 50.0, 100.0, 100.0, false),
        ]);
        assert!(at(&clip, 25.0, 25.0) && at(&clip, 125.0, 125.0));
        assert!(!at(&clip, 75.0, 75.0));

        // A first Subtract and an inverted Add complement their outlines.
        let clip = combine(&[
            rect_mask(MaskMode::Subtract, 0.0, 0.0, 100.0, 100.0, false),
            rect_mask(MaskMode::Add, 50.0, 50.0, 100.0, 100.0, true),
        ]);
        assert!(at(&clip, 500.0, 500.0) && at(&clip, 125.0, 25.0));
        assert!(!at(&clip, 75.0, 75.0));

        // Translucent or expanded masks are coverage, not a clip.
        let mut half = rect_mask(MaskMode::Add, 50.0, 50.0, 100.0, 100.0, false);
        half.opacity = AnimatedProperty::static_value(KeyframeValue::Scalar(50.0));
        assert!(matches!(
            combined_clip(&[a, half], 0.0, u64::MAX),
            (None, 0)
        ));
    }

    /// Every boolean operation is charged by the worst case of its
    /// flattened operands before it runs, and refused past the limit or
    /// past `MAX_COMBINED_SEGMENTS`.
    #[test]
    fn test_combined_clip_is_bounded() {
        let a = rect_mask(MaskMode::Add, 0.0, 0.0, 100.0, 100.0, false);
        let b = rect_mask(MaskMode::Add, 50.0, 50.0, 100.0, 100.0, false);
        let masks = [a.clone(), b];
        let (_, needed) = combined_clip(&masks, 0.0, u64::MAX);
        // Two closed squares, four segments each: 28 pairs tested, of
        // which 10 touch (each edge its two neighbours, and two crossings).
        assert_eq!(
            needed,
            FLATTEN_UNITS + 28 * UNITS_PER_SEGMENT_TEST + 8 * 10 * UNITS_PER_SEGMENT_CROSSING
        );
        let (clip, spent) = combined_clip(&masks, 0.0, needed - 1);
        assert!(clip.is_none() && spent < needed);

        // An outline with more segments than the cap is never combined.
        let vertices: Vec<[Scalar; 2]> = (0..u16::try_from(MAX_COMBINED_SEGMENTS).unwrap())
            .map(|i| {
                let x = Scalar::from(i);
                [x, if i % 2 == 0 { 0.0 } else { 100.0 }]
            })
            .collect();
        let zig = PathData {
            in_tangents: vec![[0.0, 0.0]; vertices.len()],
            out_tangents: vec![[0.0, 0.0]; vertices.len()],
            vertices,
            closed: true,
        };
        let mut zigzag = Mask::new(MaskMode::Add);
        zigzag.path = AnimatedProperty::static_value(KeyframeValue::Path(zig));
        let (clip, spent) = combined_clip(&[a, zigzag], 0.0, u64::MAX);
        assert!(clip.is_none());
        assert_eq!(spent, FLATTEN_UNITS);
    }

    /// A frame's whole budget in geometry units (`MAX_WORK_PER_FRAME`
    /// times `GEOMETRY_UNITS_PER_WORK` in `render`).
    const FRAME_UNITS: u64 = 3_000_000 * 64;

    /// A closed polygon mask through `vertices`.
    fn polygon_mask(mode: MaskMode, vertices: Vec<[Scalar; 2]>) -> Mask {
        let data = PathData {
            in_tangents: vec![[0.0, 0.0]; vertices.len()],
            out_tangents: vec![[0.0, 0.0]; vertices.len()],
            vertices,
            closed: true,
        };
        let mut mask = Mask::new(mode);
        mask.path = AnimatedProperty::static_value(KeyframeValue::Path(data));
        mask
    }

    /// A star polygon of `n` vertices joining every `step`-th of `n`
    /// points on a circle of radius 250 about (250, 250).
    fn star_polygon_mask(mode: MaskMode, n: u32, step: u32) -> Mask {
        let vertices = (0..n)
            .map(|i| {
                #[allow(clippy::cast_precision_loss, reason = "small test counts")]
                let angle = f64::from(i * step % n) / f64::from(n) * std::f64::consts::TAU;
                #[allow(clippy::cast_possible_truncation, reason = "test geometry")]
                let at = |v: f64| 250.0_f64.mul_add(v, 250.0) as Scalar;
                [at(angle.cos()), at(angle.sin())]
            })
            .collect();
        polygon_mask(mode, vertices)
    }

    /// A circle mask of radius `r` about (`cx`, `cy`), as four cubics.
    fn circle_mask(mode: MaskMode, cx: Scalar, cy: Scalar, r: Scalar) -> Mask {
        let k = r * 0.552_284_8;
        let mut mask = Mask::new(mode);
        mask.path = AnimatedProperty::static_value(KeyframeValue::Path(PathData {
            vertices: vec![[cx + r, cy], [cx, cy + r], [cx - r, cy], [cx, cy - r]],
            in_tangents: vec![[0.0, -k], [k, 0.0], [0.0, k], [-k, 0.0]],
            out_tangents: vec![[0.0, k], [-k, 0.0], [0.0, -k], [k, 0.0]],
            closed: true,
        }));
        mask
    }

    /// Contact between segments counts shared end points, crossings and
    /// collinear overlaps, and nothing else.
    #[test]
    fn test_touching_pairs() {
        let p = skia_rs_core::Point::new;
        let square = |x: Scalar, y: Scalar, s: Scalar| {
            let mut edges = Vec::new();
            let path = rect_mask(MaskMode::Add, x, y, s, s, false)
                .path_at(0.0)
                .unwrap();
            flatten_for_op(&path, MAX_COMBINED_SEGMENTS, &mut edges).unwrap();
            edges
        };
        // A closed square: four edges, each touching its two neighbours.
        let mut edges = square(0.0, 0.0, 100.0);
        assert_eq!((edges.len(), touching_pairs(&edges)), (4, 4));
        // A second square across its corner crosses it twice.
        edges.extend(square(50.0, 50.0, 100.0));
        assert_eq!((edges.len(), touching_pairs(&edges)), (8, 10));
        // Collinear: overlapping touches, disjoint does not.
        let line = (p(0.0, 0.0), p(10.0, 0.0));
        assert!(segments_touch(line, (p(5.0, 0.0), p(20.0, 0.0))));
        assert!(!segments_touch(line, (p(11.0, 0.0), p(20.0, 0.0))));
        assert!(!segments_touch(line, (p(0.0, 1.0), p(10.0, 1.0))));
        assert!(segments_touch(line, (p(5.0, -5.0), p(5.0, 5.0))));
        assert!(!segments_touch(line, (p(5.0, 1.0), p(6.0, 5.0))));

        // An open outline is filled along its implicit closing edge.
        let mut edges = Vec::new();
        let mut open = PathBuilder::new();
        open.move_to(0.0, 0.0)
            .line_to(10.0, 0.0)
            .line_to(10.0, 10.0);
        flatten_for_op(&open.build(), MAX_COMBINED_SEGMENTS, &mut edges).unwrap();
        assert_eq!(edges.len(), 3);
    }

    /// Combining a self-intersecting outline costs about the cube of its
    /// segment count (each of its ~n^2 / 4 crossings costs ~n), and is
    /// charged so: a 501-point star polygon intersected with a small
    /// square is refused within a whole frame's budget, after the contact
    /// tests and before the operation runs. Ordinary outlines stay cheap.
    #[test]
    fn test_combined_clip_charges_crossings() {
        let square = rect_mask(MaskMode::Add, 245.0, 245.0, 5.0, 5.0, false);
        let star = star_polygon_mask(MaskMode::Intersect, 501, 250);
        let masks = [square.clone(), star, square];
        let (clip, spent) = combined_clip(&masks, 0.0, FRAME_UNITS);
        assert!(clip.is_none());
        let segments = 4 + 501;
        assert_eq!(
            spent,
            FLATTEN_UNITS + segments * (segments - 1) / 2 * UNITS_PER_SEGMENT_TEST
        );

        // A smaller star still combines, charged by its crossings.
        let star = star_polygon_mask(MaskMode::Intersect, 101, 50);
        let (clip, spent) = combined_clip(&[masks[0].clone(), star], 0.0, FRAME_UNITS);
        assert!(clip.is_some());
        // About 101^2 / 4 crossings, each charged for 105 segments.
        assert!(
            spent > 105 * 101 * 101 / 4 * UNITS_PER_SEGMENT_CROSSING,
            "{spent}"
        );

        // Two overlapping circles: a few hundred segments that cross
        // twice cost a small fraction of a frame.
        let circles = [
            circle_mask(MaskMode::Add, 200.0, 250.0, 150.0),
            circle_mask(MaskMode::Add, 300.0, 250.0, 150.0),
        ];
        let (clip, spent) = combined_clip(&circles, 0.0, FRAME_UNITS);
        assert!(
            clip.unwrap()
                .contains(skia_rs_core::Point::new(420.0, 250.0))
        );
        assert!(spent < FRAME_UNITS / 500, "{spent}");
    }

    /// Which mask stacks are exactly a chain of clips, and what the clips
    /// are: no outline is ever combined with another.
    #[test]
    fn test_clip_chain_never_combines_outlines() {
        let inside = |chain: &ClipChain, x: Scalar, y: Scalar| {
            chain
                .clips
                .iter()
                .all(|clip| clip.contains(skia_rs_core::Point::new(x, y)))
        };
        let a = |mode| rect_mask(mode, 0.0, 0.0, 100.0, 100.0, false);
        let b = |mode, inv| rect_mask(mode, 25.0, 25.0, 50.0, 50.0, inv);

        assert!(clip_chain(&[], 0.0).is_none());

        // Add then Subtract: the outline and the hole's complement.
        let chain = clip_chain(&[a(MaskMode::Add), b(MaskMode::Subtract, false)], 0.0).unwrap();
        assert!(chain.exact);
        assert_eq!(chain.clips.len(), 2);
        assert!(inside(&chain, 5.0, 5.0) && !inside(&chain, 50.0, 50.0));
        assert!(!inside(&chain, 150.0, 150.0));

        // A lone Subtract, a lone inverted Add: everything but the outline.
        for chain in [
            clip_chain(&[b(MaskMode::Subtract, false)], 0.0).unwrap(),
            clip_chain(&[b(MaskMode::Add, true)], 0.0).unwrap(),
        ] {
            assert!(chain.exact);
            assert!(inside(&chain, 5.0, 5.0) && !inside(&chain, 50.0, 50.0));
        }

        // Intersect, inverted Intersect and inverted Subtract.
        let chain = clip_chain(&[a(MaskMode::Add), b(MaskMode::Intersect, false)], 0.0).unwrap();
        assert!(chain.exact && inside(&chain, 50.0, 50.0) && !inside(&chain, 5.0, 5.0));
        let chain = clip_chain(&[a(MaskMode::Add), b(MaskMode::Intersect, true)], 0.0).unwrap();
        assert!(chain.exact && !inside(&chain, 50.0, 50.0) && inside(&chain, 5.0, 5.0));
        let chain = clip_chain(&[a(MaskMode::Add), b(MaskMode::Subtract, true)], 0.0).unwrap();
        assert!(chain.exact && inside(&chain, 50.0, 50.0) && !inside(&chain, 5.0, 5.0));

        // A Subtract at 0% leaves everything; a Difference with everything
        // is the complement of its outline.
        let mut nothing_removed = a(MaskMode::Subtract);
        nothing_removed.opacity = AnimatedProperty::static_value(KeyframeValue::Scalar(0.0));
        let chain = clip_chain(&[nothing_removed, b(MaskMode::Difference, false)], 0.0).unwrap();
        assert!(chain.exact && inside(&chain, 5.0, 5.0) && !inside(&chain, 50.0, 50.0));

        // An Add or Difference of two outlines is coverage; without layers
        // an Add merges the outlines and a Difference is left out.
        let chain = clip_chain(&[a(MaskMode::Add), b(MaskMode::Add, false)], 0.0).unwrap();
        assert!(!chain.exact);
        assert_eq!(chain.clips.len(), 1);
        assert_eq!(chain.clips[0].verb_count(), 10);
        let chain = clip_chain(&[a(MaskMode::Add), b(MaskMode::Difference, false)], 0.0).unwrap();
        assert!(!chain.exact);
        assert!(inside(&chain, 50.0, 50.0));

        // After an Intersect at 0% (nothing), an Add is the new outline.
        let mut none = b(MaskMode::Intersect, false);
        none.opacity = AnimatedProperty::static_value(KeyframeValue::Scalar(0.0));
        let chain = clip_chain(&[a(MaskMode::Add), none, b(MaskMode::Add, false)], 0.0).unwrap();
        assert!(chain.exact && inside(&chain, 50.0, 50.0) && !inside(&chain, 5.0, 5.0));
    }
}
