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
    /// Lighten (max).
    Lighten,
    /// Darken (min).
    Darken,
    /// Difference.
    Difference,
}

impl From<&str> for MaskMode {
    fn from(s: &str) -> Self {
        match s.to_lowercase().as_str() {
            "n" | "none" => Self::None,
            "s" | "subtract" => Self::Subtract,
            "i" | "intersect" => Self::Intersect,
            "l" | "lighten" => Self::Lighten,
            "d" | "darken" => Self::Darken,
            "f" | "difference" => Self::Difference,
            _ => Self::Add,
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

    /// Check if this mask takes part in rendering: every mask whose mode
    /// is not None does, at any opacity.
    ///
    /// A mask at 0% opacity is not the same as no mask. It contributes zero
    /// coverage, so a layer whose only mask is an Add at 0% is hidden, and
    /// an Intersect at 0% hides whatever the masks before it let through.
    /// Only a Subtract (or Difference) at 0% leaves the result unchanged.
    #[must_use]
    pub fn is_active(&self, _frame: Scalar) -> bool {
        self.mode != MaskMode::None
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
/// Further masks are ignored. Combining masks costs a path boolean
/// operation (or an offscreen layer) each, on an accumulated outline that
/// keeps growing, so the count must not grow without bound with the
/// document. Real layers carry a handful of masks.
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

/// Whether a layer's masks cannot be expressed as a clip path at `frame`
/// because one of them is partially opaque or has an expansion, and so
/// must be rendered as coverage (see [`coverage_steps`]).
///
/// A mask at exactly 0% is not partially opaque: its contribution is known
/// without rendering it (see [`build_clip`]).
pub(crate) fn needs_coverage(masks: &[Mask], frame: Scalar) -> bool {
    effective_masks(masks, frame).any(|(mask, _)| {
        let opacity = mask.opacity_at(frame);
        opacity > 0.0 && (opacity < 1.0 || finite_expansion(mask, frame) != 0.0)
    })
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
        assert!(!needs_coverage(&masks, 0.0));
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
        assert!(needs_coverage(&masks, 0.0));
        assert!(needs_coverage(&[grown], 0.0));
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
}
