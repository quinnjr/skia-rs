//! Stencil-then-cover algorithm for complex path rendering.
//!
//! This module implements the stencil-then-cover technique for GPU rendering
//! of complex paths with correct winding rule handling.

#![allow(
    clippy::suboptimal_flops,
    reason = "faithful port of Skia's fma-free reference arithmetic; mul_add's fused rounding diverges from Skia"
)]

use crate::cast_util::scalar_from_u32;
use crate::tessellation::{PathTessellator, TessIndex, TessMesh, TessVertex, curve_segment_count};
use skia_rs_core::{Point, Rect, Scalar};
use skia_rs_path::{FillType, Path, PathElement};

/// Fill rule for stencil operations.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum StencilFillRule {
    /// Non-zero winding rule.
    #[default]
    NonZero,
    /// Even-odd (parity) rule.
    EvenOdd,
}

impl From<FillType> for StencilFillRule {
    fn from(fill_type: FillType) -> Self {
        match fill_type {
            FillType::Winding | FillType::InverseWinding => Self::NonZero,
            FillType::EvenOdd | FillType::InverseEvenOdd => Self::EvenOdd,
        }
    }
}

/// Stencil operation for path rendering.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StencilOp {
    /// Keep current value.
    Keep,
    /// Set to zero.
    Zero,
    /// Replace with reference value.
    Replace,
    /// Increment (saturate).
    IncrSat,
    /// Decrement (saturate).
    DecrSat,
    /// Increment (wrap).
    IncrWrap,
    /// Decrement (wrap).
    DecrWrap,
    /// Invert bits.
    Invert,
}

/// Stencil state configuration.
#[derive(Debug, Clone)]
pub struct StencilState {
    /// Stencil test enabled.
    pub enabled: bool,
    /// Stencil function for front faces.
    pub front_func: StencilFunc,
    /// Stencil operations for front faces.
    pub front_ops: StencilOps,
    /// Stencil function for back faces.
    pub back_func: StencilFunc,
    /// Stencil operations for back faces.
    pub back_ops: StencilOps,
    /// Reference value.
    pub reference: u32,
    /// Read mask.
    pub read_mask: u32,
    /// Write mask.
    pub write_mask: u32,
}

impl Default for StencilState {
    fn default() -> Self {
        Self {
            enabled: false,
            front_func: StencilFunc::Always,
            front_ops: StencilOps::default(),
            back_func: StencilFunc::Always,
            back_ops: StencilOps::default(),
            reference: 0,
            read_mask: 0xFF,
            write_mask: 0xFF,
        }
    }
}

/// Stencil comparison function.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum StencilFunc {
    /// Never pass.
    Never,
    /// Always pass.
    #[default]
    Always,
    /// Pass if equal.
    Equal,
    /// Pass if not equal.
    NotEqual,
    /// Pass if less.
    Less,
    /// Pass if less or equal.
    LessEqual,
    /// Pass if greater.
    Greater,
    /// Pass if greater or equal.
    GreaterEqual,
}

/// Stencil operations for fail/pass conditions.
#[derive(Debug, Clone, Copy)]
pub struct StencilOps {
    /// Operation when stencil test fails.
    pub stencil_fail: StencilOp,
    /// Operation when stencil passes but depth fails.
    pub depth_fail: StencilOp,
    /// Operation when both stencil and depth pass.
    pub pass: StencilOp,
}

impl Default for StencilOps {
    fn default() -> Self {
        Self {
            stencil_fail: StencilOp::Keep,
            depth_fail: StencilOp::Keep,
            pass: StencilOp::Keep,
        }
    }
}

/// Configuration for stencil-then-cover rendering.
#[derive(Debug, Clone)]
pub struct StencilCoverConfig {
    /// Fill rule to use.
    pub fill_rule: StencilFillRule,
    /// Whether to use two-sided stencil (for non-zero winding).
    ///
    /// Retained for API compatibility; the non-zero rule **always** uses
    /// two-sided stencil ops (front faces increment, back faces decrement).
    /// A single pass that increments for both faces counts *coverage*, not
    /// winding, so triangles of opposite orientation that should cancel add
    /// up instead and the cover pass paints outside concave paths. Setting
    /// this to `false` therefore no longer selects that (incorrect) state.
    pub two_sided: bool,
    /// Inverse fill: cover the region *outside* the path (stencil == 0)
    /// rather than inside. Corresponds to `FillType::InverseWinding` /
    /// `FillType::InverseEvenOdd`.
    pub inverse: bool,
    /// Clip/device bounds used to size the cover pass for inverse fills.
    /// An inverse fill paints everything outside the path within these
    /// bounds; when `None` the path bounds are used (degenerate for a true
    /// inverse fill, but keeps behavior defined).
    ///
    /// For an inverse fill the stencil mesh is clipped to the same rectangle
    /// as the cover quad (these bounds plus the one-unit cover padding), so
    /// the stencil pass never writes a pixel the cover pass does not reset.
    /// A path that extends beyond the clip would otherwise leave its winding
    /// counts in the stencil buffer out there, where they corrupt the next
    /// path drawn in the same render pass.
    pub clip_bounds: Option<Rect>,
}

impl Default for StencilCoverConfig {
    fn default() -> Self {
        Self {
            fill_rule: StencilFillRule::NonZero,
            two_sided: true,
            inverse: false,
            clip_bounds: None,
        }
    }
}

impl StencilCoverConfig {
    /// Build a config from a path's [`FillType`], carrying the inverse bit
    /// that [`StencilFillRule::from`] discards. `clip_bounds` bounds the
    /// cover pass for inverse fills (typically the device/clip rect).
    #[must_use]
    pub fn from_fill_type(fill_type: FillType, clip_bounds: Option<Rect>) -> Self {
        Self {
            fill_rule: StencilFillRule::from(fill_type),
            two_sided: true,
            inverse: matches!(
                fill_type,
                FillType::InverseWinding | FillType::InverseEvenOdd
            ),
            clip_bounds,
        }
    }
}

/// Stencil pass data for GPU rendering.
#[derive(Debug, Clone)]
pub struct StencilPass {
    /// Mesh to render for stencil filling.
    pub mesh: TessMesh,
    /// Stencil state for this pass.
    pub stencil_state: StencilState,
    /// Whether color writes should be disabled.
    pub color_write_disabled: bool,
}

/// Cover pass data for GPU rendering.
#[derive(Debug, Clone)]
pub struct CoverPass {
    /// Mesh to render for covering.
    pub mesh: TessMesh,
    /// Stencil state for this pass.
    pub stencil_state: StencilState,
    /// Bounding rect of the path.
    pub bounds: Rect,
}

/// Result of stencil-then-cover preparation.
#[derive(Debug, Clone)]
pub struct StencilCoverResult {
    /// Stencil pass.
    pub stencil_pass: StencilPass,
    /// Cover pass.
    pub cover_pass: CoverPass,
}

/// Default curve-flattening tolerance (in path units) used by
/// [`prepare_stencil_cover`]; matches [`crate::tessellation::TessQuality`]'s
/// default.
pub const DEFAULT_STENCIL_TOLERANCE: Scalar = 0.25;

/// Prepare stencil-then-cover data for a path.
///
/// Curves are flattened to [`DEFAULT_STENCIL_TOLERANCE`] path units. When the
/// path is drawn magnified, use [`prepare_stencil_cover_with_tolerance`] and
/// divide the tolerance by the view scale.
pub fn prepare_stencil_cover(path: &Path, config: &StencilCoverConfig) -> StencilCoverResult {
    prepare_stencil_cover_with_tolerance(path, config, DEFAULT_STENCIL_TOLERANCE)
}

/// Prepare stencil-then-cover data for a path, flattening curves so they stay
/// within `tolerance` path units of the true curve.
///
/// For device-space accuracy pass `device_tolerance / max_scale`, where
/// `max_scale` is [`crate::tessellation::matrix_max_scale`] of the view
/// matrix. Non-positive or NaN tolerances fall back to a small positive
/// minimum.
pub fn prepare_stencil_cover_with_tolerance(
    path: &Path,
    config: &StencilCoverConfig,
    tolerance: Scalar,
) -> StencilCoverResult {
    // Create stencil mesh from path triangulation
    let mut stencil_mesh = tessellate_path_for_stencil(path, tolerance);

    // Cover mesh: for a normal fill the path bounds suffice; an inverse fill
    // paints outside the path, so it must cover the clip/device bounds.
    let bounds = path.bounds();
    let cover_mesh = match config.clip_bounds {
        // An inverse fill paints wherever the stencil is zero, so its cover
        // quad must be exactly the clip: padding it would paint a ring
        // outside the clip.
        Some(clip) if config.inverse => {
            // The cover pass is what returns the stencil buffer to zero, and
            // it only touches the cover quad. The fan of a normal fill lies
            // inside the path bounds, hence inside its cover quad; with an
            // explicit clip the path may reach beyond it, so cut the fan
            // down to the cover quad.
            stencil_mesh = clip_mesh_to_rect(&stencil_mesh, clip);
            crate::tessellation::tessellate_rect(clip)
        }
        // A normal fill only paints where the stencil is non-zero, so a
        // padded quad around the path bounds is safe and covers every
        // partially touched pixel. (An inverse fill without clip bounds
        // falls back to the path bounds.)
        _ => create_cover_mesh(bounds),
    };

    // Configure stencil states based on fill rule.
    let (stencil_state, cover_stencil_state) = match config.fill_rule {
        StencilFillRule::NonZero => create_nonzero_stencil_states(config.two_sided, config.inverse),
        StencilFillRule::EvenOdd => create_evenodd_stencil_states(config.inverse),
    };

    StencilCoverResult {
        stencil_pass: StencilPass {
            mesh: stencil_mesh,
            stencil_state,
            color_write_disabled: true,
        },
        cover_pass: CoverPass {
            mesh: cover_mesh,
            stencil_state: cover_stencil_state,
            bounds,
        },
    }
}

/// Tessellate a path for stencil rendering.
#[allow(
    clippy::too_many_lines,
    reason = "one arm per path verb; splitting it up would obscure the fan bookkeeping"
)]
fn tessellate_path_for_stencil(path: &Path, tolerance: Scalar) -> TessMesh {
    let mut mesh = TessMesh::new();

    // Use centroid as fan origin
    let bounds = path.bounds();
    let center = bounds.center();
    let fan_origin = Point::new(center.x, center.y);
    let origin_idx = mesh.add_vertex(TessVertex::from_point(fan_origin));

    let mut current_point = Point::zero();
    // Start point of the most recent contour (the last `Move`). Per `SkPath`,
    // a drawing verb that follows `Close` without a `Move` starts a new
    // contour here.
    let mut last_move = Point::zero();
    let mut prev_vertex: Option<TessIndex> = None;
    // First vertex of the current contour, so we can emit the closing fan
    // triangle (origin, last_point, first_point) on Close / contour end.
    let mut contour_start: Option<TessIndex> = None;

    // Emit the closing fan triangle for a contour, implicitly closing it.
    // Every fill contour is closed in Skia (`SkPath` fills implicitly close
    // open contours), so the edge from the last point back to the first
    // must contribute to the stencil winding count.
    let close_contour =
        |mesh: &mut TessMesh, prev: &mut Option<TessIndex>, start: &mut Option<TessIndex>| {
            if let (Some(last), Some(first)) = (*prev, *start)
                && last != first
            {
                mesh.add_triangle(origin_idx, last, first);
            }
            *prev = None;
            *start = None;
        };

    // Seed a contour at the last move point when a drawing verb arrives with
    // no open contour (after `Close`, or a path that starts without `Move`).
    // Without this the first edge and the closing edge of that contour were
    // never emitted, corrupting its winding contribution.
    let ensure_contour = |mesh: &mut TessMesh,
                          prev: &mut Option<TessIndex>,
                          start: &mut Option<TessIndex>,
                          at: Point| {
        if prev.is_none() {
            let v = mesh.add_vertex(TessVertex::from_point(at));
            *prev = Some(v);
            *start = Some(v);
        }
    };

    for element in path {
        match element {
            PathElement::Move(p) => {
                // A new contour begins; implicitly close the previous one.
                close_contour(&mut mesh, &mut prev_vertex, &mut contour_start);
                current_point = p;
                last_move = p;
                let v = mesh.add_vertex(TessVertex::from_point(p));
                prev_vertex = Some(v);
                contour_start = Some(v);
            }
            PathElement::Line(p) => {
                ensure_contour(&mut mesh, &mut prev_vertex, &mut contour_start, last_move);
                let curr_vertex = mesh.add_vertex(TessVertex::from_point(p));
                if let Some(prev) = prev_vertex {
                    mesh.add_triangle(origin_idx, prev, curr_vertex);
                }
                prev_vertex = Some(curr_vertex);
                current_point = p;
            }
            PathElement::Quad(ctrl, end) => {
                ensure_contour(&mut mesh, &mut prev_vertex, &mut contour_start, last_move);
                let deviation = PathTessellator::point_to_line_distance(ctrl, current_point, end);
                let steps = curve_segment_count(deviation, tolerance, 1);
                for i in 1..=steps {
                    let t = scalar_from_u32(i) / scalar_from_u32(steps);
                    let p = eval_quad(current_point, ctrl, end, t);
                    let curr_vertex = mesh.add_vertex(TessVertex::from_point(p));
                    if let Some(prev) = prev_vertex {
                        mesh.add_triangle(origin_idx, prev, curr_vertex);
                    }
                    prev_vertex = Some(curr_vertex);
                }
                current_point = end;
            }
            PathElement::Conic(ctrl, end, weight) => {
                ensure_contour(&mut mesh, &mut prev_vertex, &mut contour_start, last_move);
                // Same heuristic as `PathTessellator::flatten_conic`: the
                // control-point deviation, amplified as the weight departs
                // from 1, with at least two segments.
                let base = PathTessellator::point_to_line_distance(ctrl, current_point, end);
                let deviation = base * (1.0 + (weight - 1.0).abs().min(4.0));
                let steps = curve_segment_count(deviation, tolerance, 2);
                for i in 1..=steps {
                    let t = scalar_from_u32(i) / scalar_from_u32(steps);
                    let p = eval_conic(current_point, ctrl, end, weight, t);
                    let curr_vertex = mesh.add_vertex(TessVertex::from_point(p));
                    if let Some(prev) = prev_vertex {
                        mesh.add_triangle(origin_idx, prev, curr_vertex);
                    }
                    prev_vertex = Some(curr_vertex);
                }
                current_point = end;
            }
            PathElement::Cubic(ctrl1, ctrl2, end) => {
                ensure_contour(&mut mesh, &mut prev_vertex, &mut contour_start, last_move);
                let d1 = PathTessellator::point_to_line_distance(ctrl1, current_point, end);
                let d2 = PathTessellator::point_to_line_distance(ctrl2, current_point, end);
                let steps = curve_segment_count(d1.max(d2), tolerance, 1);
                for i in 1..=steps {
                    let t = scalar_from_u32(i) / scalar_from_u32(steps);
                    let p = eval_cubic(current_point, ctrl1, ctrl2, end, t);
                    let curr_vertex = mesh.add_vertex(TessVertex::from_point(p));
                    if let Some(prev) = prev_vertex {
                        mesh.add_triangle(origin_idx, prev, curr_vertex);
                    }
                    prev_vertex = Some(curr_vertex);
                }
                current_point = end;
            }
            PathElement::Close => {
                close_contour(&mut mesh, &mut prev_vertex, &mut contour_start);
                current_point = last_move;
            }
        }
    }

    // Implicitly close the final contour if the path did not end with Close.
    close_contour(&mut mesh, &mut prev_vertex, &mut contour_start);

    mesh
}

/// The rectangle the cover pass draws for `bounds`: padded by one unit on
/// every side to ensure full coverage.
fn padded_cover_rect(bounds: Rect) -> Rect {
    let padding = 1.0;
    Rect::new(
        bounds.left - padding,
        bounds.top - padding,
        bounds.right + padding,
        bounds.bottom + padding,
    )
}

/// Create a cover mesh from bounding rect.
fn create_cover_mesh(bounds: Rect) -> TessMesh {
    crate::tessellation::tessellate_rect(padded_cover_rect(bounds))
}

/// One side of an axis-aligned clip rectangle.
#[derive(Clone, Copy)]
struct ClipEdge {
    /// 0 clips on x, 1 on y.
    axis: usize,
    /// The coordinate of the edge.
    bound: f32,
    /// True if the kept side is `coordinate >= bound`, false for `<=`.
    keep_greater: bool,
}

impl ClipEdge {
    fn keeps(self, p: [f32; 2]) -> bool {
        if self.keep_greater {
            p[self.axis] >= self.bound
        } else {
            p[self.axis] <= self.bound
        }
    }

    /// Where segment `a`-`b` crosses the edge.
    ///
    /// The two endpoints are put in a canonical order first, so two
    /// triangles sharing the segment (in opposite directions) compute the
    /// bit-identical point and stay watertight after clipping.
    fn crossing(self, a: [f32; 2], b: [f32; 2]) -> [f32; 2] {
        // Arrays compare lexicographically (x, then y).
        let (a, b) = if a <= b { (a, b) } else { (b, a) };
        let other = 1 - self.axis;
        let t = (self.bound - a[self.axis]) / (b[self.axis] - a[self.axis]);
        let mut point = [0.0; 2];
        point[self.axis] = self.bound;
        point[other] = (b[other] - a[other]).mul_add(t, a[other]);
        point
    }
}

/// Clip a triangle mesh to `rect` (Sutherland-Hodgman, per triangle).
///
/// Each triangle is replaced by a fan over its intersection with the
/// rectangle, wound the same way, so the signed coverage (the stencil
/// winding count) of every point inside the rectangle is unchanged and no
/// triangle reaches outside it. Triangles entirely inside keep their shared
/// vertices; triangles with a non-finite vertex are dropped. A rectangle
/// with a NaN edge clips everything away.
fn clip_mesh_to_rect(mesh: &TessMesh, rect: Rect) -> TessMesh {
    let mut clipped = TessMesh::with_capacity(mesh.vertices.len(), mesh.indices.len());
    // Checked before `min` / `max`, which would silently drop a NaN.
    if [rect.left, rect.top, rect.right, rect.bottom]
        .iter()
        .any(|edge| edge.is_nan())
    {
        return clipped;
    }
    let (left, right) = (rect.left.min(rect.right), rect.left.max(rect.right));
    let (top, bottom) = (rect.top.min(rect.bottom), rect.top.max(rect.bottom));
    let edges = [
        ClipEdge {
            axis: 0,
            bound: left,
            keep_greater: true,
        },
        ClipEdge {
            axis: 0,
            bound: right,
            keep_greater: false,
        },
        ClipEdge {
            axis: 1,
            bound: top,
            keep_greater: true,
        },
        ClipEdge {
            axis: 1,
            bound: bottom,
            keep_greater: false,
        },
    ];

    clipped.vertices.extend_from_slice(&mesh.vertices);
    // A triangle cut by four half-planes has at most seven corners.
    let mut polygon: Vec<[f32; 2]> = Vec::with_capacity(8);
    let mut scratch: Vec<[f32; 2]> = Vec::with_capacity(8);

    for triangle in mesh.indices.as_chunks::<3>().0 {
        let corner = |index: TessIndex| mesh.vertices.get(index as usize).map(|v| v.position);
        let (Some(a), Some(b), Some(c)) = (
            corner(triangle[0]),
            corner(triangle[1]),
            corner(triangle[2]),
        ) else {
            continue;
        };
        if ![a, b, c].iter().flatten().all(|v| v.is_finite()) {
            continue;
        }
        if [a, b, c]
            .iter()
            .all(|p| edges.iter().all(|edge| edge.keeps(*p)))
        {
            clipped.indices.extend_from_slice(triangle);
            continue;
        }

        polygon.clear();
        polygon.extend_from_slice(&[a, b, c]);
        for edge in edges {
            scratch.clear();
            for (i, &current) in polygon.iter().enumerate() {
                let next = polygon[(i + 1) % polygon.len()];
                match (edge.keeps(current), edge.keeps(next)) {
                    (true, true) => scratch.push(current),
                    (true, false) => {
                        scratch.push(current);
                        scratch.push(edge.crossing(current, next));
                    }
                    (false, true) => scratch.push(edge.crossing(current, next)),
                    (false, false) => {}
                }
            }
            std::mem::swap(&mut polygon, &mut scratch);
            if polygon.len() < 3 {
                break;
            }
        }
        if polygon.len() < 3 {
            continue;
        }

        let first = clipped.add_vertex(TessVertex::new(polygon[0][0], polygon[0][1], 0.0, 0.0));
        let mut previous =
            clipped.add_vertex(TessVertex::new(polygon[1][0], polygon[1][1], 0.0, 0.0));
        for point in &polygon[2..] {
            let current = clipped.add_vertex(TessVertex::new(point[0], point[1], 0.0, 0.0));
            clipped.add_triangle(first, previous, current);
            previous = current;
        }
    }
    clipped
}

/// Cover-pass operation when the stencil test *fails*.
///
/// A normal fill tests `NotEqual 0`, so a failing pixel already holds 0 and
/// is left alone. An inverse fill tests `Equal 0`: the pixels that fail are
/// exactly the path interior, which still holds the winding count written by
/// the stencil pass. They must be zeroed here, otherwise the count leaks
/// into the next path drawn in the same render pass and its cover pass
/// paints this path's interior too (Skia's inverse cover passes zero on both
/// pass and fail for the same reason).
const fn cover_fail_op(inverse: bool) -> StencilOp {
    if inverse {
        StencilOp::Zero
    } else {
        StencilOp::Keep
    }
}

/// Cover-pass test function for the fill: `NotEqual 0` paints where the
/// stencil winding count is non-zero (normal fill); `Equal 0` paints where
/// it is zero (inverse fill — the region outside the path).
const fn cover_func(inverse: bool) -> StencilFunc {
    if inverse {
        StencilFunc::Equal
    } else {
        StencilFunc::NotEqual
    }
}

/// Create stencil states for non-zero winding rule.
///
/// Always two-sided: front faces increment, back faces decrement (both
/// wrapping), so fan triangles of opposite orientation cancel and the stencil
/// holds the winding number. `_two_sided` is accepted for compatibility with
/// [`StencilCoverConfig::two_sided`] but no longer selects the old
/// increment-on-both-faces state, which counted coverage instead of winding
/// and painted outside concave paths.
const fn create_nonzero_stencil_states(
    _two_sided: bool,
    inverse: bool,
) -> (StencilState, StencilState) {
    let cover_test = cover_func(inverse);
    let cover_fail = cover_fail_op(inverse);
    let stencil = StencilState {
        enabled: true,
        front_func: StencilFunc::Always,
        front_ops: StencilOps {
            stencil_fail: StencilOp::Keep,
            depth_fail: StencilOp::Keep,
            pass: StencilOp::IncrWrap,
        },
        back_func: StencilFunc::Always,
        back_ops: StencilOps {
            stencil_fail: StencilOp::Keep,
            depth_fail: StencilOp::Keep,
            pass: StencilOp::DecrWrap,
        },
        reference: 0,
        read_mask: 0xFF,
        write_mask: 0xFF,
    };

    let cover = StencilState {
        enabled: true,
        front_func: cover_test,
        front_ops: StencilOps {
            stencil_fail: cover_fail,
            depth_fail: StencilOp::Keep,
            pass: StencilOp::Zero,
        },
        back_func: cover_test,
        back_ops: StencilOps {
            stencil_fail: cover_fail,
            depth_fail: StencilOp::Keep,
            pass: StencilOp::Zero,
        },
        reference: 0,
        read_mask: 0xFF,
        write_mask: 0xFF,
    };

    (stencil, cover)
}

/// Create stencil states for even-odd rule.
const fn create_evenodd_stencil_states(inverse: bool) -> (StencilState, StencilState) {
    let cover_test = cover_func(inverse);
    let cover_fail = cover_fail_op(inverse);
    let stencil = StencilState {
        enabled: true,
        front_func: StencilFunc::Always,
        front_ops: StencilOps {
            stencil_fail: StencilOp::Keep,
            depth_fail: StencilOp::Keep,
            pass: StencilOp::Invert,
        },
        back_func: StencilFunc::Always,
        back_ops: StencilOps {
            stencil_fail: StencilOp::Keep,
            depth_fail: StencilOp::Keep,
            pass: StencilOp::Invert,
        },
        reference: 0,
        read_mask: 0xFF,
        write_mask: 0x01,
    };

    let cover = StencilState {
        enabled: true,
        front_func: cover_test,
        front_ops: StencilOps {
            stencil_fail: cover_fail,
            depth_fail: StencilOp::Keep,
            pass: StencilOp::Zero,
        },
        back_func: cover_test,
        back_ops: StencilOps {
            stencil_fail: cover_fail,
            depth_fail: StencilOp::Keep,
            pass: StencilOp::Zero,
        },
        reference: 0,
        read_mask: 0x01,
        write_mask: 0xFF,
    };

    (stencil, cover)
}

// Curve evaluation helpers

fn eval_quad(p0: Point, p1: Point, p2: Point, t: Scalar) -> Point {
    let mt = 1.0 - t;
    let mt2 = mt * mt;
    let t2 = t * t;
    Point::new(
        t2.mul_add(p2.x, (2.0 * mt * t).mul_add(p1.x, mt2 * p0.x)),
        t2.mul_add(p2.y, (2.0 * mt * t).mul_add(p1.y, mt2 * p0.y)),
    )
}

fn eval_conic(p0: Point, p1: Point, p2: Point, w: Scalar, t: Scalar) -> Point {
    let mt = 1.0 - t;
    let mt2 = mt * mt;
    let t2 = t * t;
    let wt = 2.0 * w * mt * t;
    let denom = mt2 + wt + t2;
    Point::new(
        t2.mul_add(p2.x, wt.mul_add(p1.x, mt2 * p0.x)) / denom,
        t2.mul_add(p2.y, wt.mul_add(p1.y, mt2 * p0.y)) / denom,
    )
}

fn eval_cubic(p0: Point, p1: Point, p2: Point, p3: Point, t: Scalar) -> Point {
    let mt = 1.0 - t;
    let mt2 = mt * mt;
    let mt3 = mt2 * mt;
    let t2 = t * t;
    let t3 = t2 * t;
    Point::new(
        t3.mul_add(
            p3.x,
            (3.0 * mt * t2).mul_add(p2.x, (3.0 * mt2 * t).mul_add(p1.x, mt3 * p0.x)),
        ),
        t3.mul_add(
            p3.y,
            (3.0 * mt * t2).mul_add(p2.y, (3.0 * mt2 * t).mul_add(p1.y, mt3 * p0.y)),
        ),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use skia_rs_path::PathBuilder;

    #[test]
    fn test_stencil_fill_rule_conversion() {
        assert_eq!(
            StencilFillRule::from(FillType::Winding),
            StencilFillRule::NonZero
        );
        assert_eq!(
            StencilFillRule::from(FillType::EvenOdd),
            StencilFillRule::EvenOdd
        );
    }

    #[test]
    fn test_stencil_state_default() {
        let state = StencilState::default();
        assert!(!state.enabled);
        assert_eq!(state.reference, 0);
        assert_eq!(state.read_mask, 0xFF);
    }

    #[test]
    fn test_prepare_stencil_cover() {
        let mut builder = PathBuilder::new();
        builder
            .move_to(0.0, 0.0)
            .line_to(100.0, 0.0)
            .line_to(100.0, 100.0)
            .line_to(0.0, 100.0)
            .close();
        let path = builder.build();

        let result = prepare_stencil_cover(&path, &StencilCoverConfig::default());

        assert!(!result.stencil_pass.mesh.is_empty());
        assert!(result.stencil_pass.color_write_disabled);
        assert!(result.stencil_pass.stencil_state.enabled);

        assert!(!result.cover_pass.mesh.is_empty());
        assert!(result.cover_pass.stencil_state.enabled);
    }

    #[test]
    fn test_nonzero_stencil_states() {
        let (stencil, cover) = create_nonzero_stencil_states(true, false);

        assert!(stencil.enabled);
        assert_eq!(stencil.front_ops.pass, StencilOp::IncrWrap);
        assert_eq!(stencil.back_ops.pass, StencilOp::DecrWrap);

        assert!(cover.enabled);
        assert_eq!(cover.front_func, StencilFunc::NotEqual);
    }

    #[test]
    fn test_evenodd_stencil_states() {
        let (stencil, cover) = create_evenodd_stencil_states(false);

        assert!(stencil.enabled);
        assert_eq!(stencil.front_ops.pass, StencilOp::Invert);
        assert_eq!(stencil.write_mask, 0x01);

        assert!(cover.enabled);
        assert_eq!(cover.read_mask, 0x01);
    }

    #[test]
    fn test_stencil_fan_emits_closing_triangle() {
        // Regression: the fan tessellation must emit the closing triangle
        // (origin, last, first) so the implicit closing edge contributes to
        // the winding count. A closed quad has 4 edges -> 4 fan triangles.
        let mut builder = PathBuilder::new();
        builder
            .move_to(0.0, 0.0)
            .line_to(100.0, 0.0)
            .line_to(100.0, 100.0)
            .line_to(0.0, 100.0)
            .close();
        let path = builder.build();

        let mesh = tessellate_path_for_stencil(&path, DEFAULT_STENCIL_TOLERANCE);
        assert_eq!(
            mesh.triangle_count(),
            4,
            "closed quad must yield one fan triangle per edge including the close"
        );
    }

    #[test]
    fn test_open_contour_implicitly_closed() {
        // A fill contour with no explicit Close is still closed implicitly,
        // so it also yields the closing triangle (4 edges -> 4 triangles).
        let mut builder = PathBuilder::new();
        builder
            .move_to(0.0, 0.0)
            .line_to(100.0, 0.0)
            .line_to(100.0, 100.0)
            .line_to(0.0, 100.0);
        let path = builder.build();

        let mesh = tessellate_path_for_stencil(&path, DEFAULT_STENCIL_TOLERANCE);
        assert_eq!(mesh.triangle_count(), 4);
    }

    #[test]
    fn test_inverse_fill_cover_tests_equal_zero() {
        // Regression: inverse fills paint the region *outside* the path, so
        // the cover pass must test Equal(0), not NotEqual(0), and cover the
        // clip bounds.
        let mut builder = PathBuilder::new();
        builder
            .move_to(10.0, 10.0)
            .line_to(20.0, 10.0)
            .line_to(20.0, 20.0)
            .close();
        let path = builder.build();

        let clip = Rect::new(0.0, 0.0, 200.0, 200.0);
        let config = StencilCoverConfig::from_fill_type(FillType::InverseWinding, Some(clip));
        assert!(config.inverse);

        let result = prepare_stencil_cover(&path, &config);
        assert_eq!(
            result.cover_pass.stencil_state.front_func,
            StencilFunc::Equal
        );
        assert_eq!(
            result.cover_pass.stencil_state.back_func,
            StencilFunc::Equal
        );

        // Cover mesh must span the clip bounds, not the tiny path bounds.
        let xs: Vec<f32> = result
            .cover_pass
            .mesh
            .vertices
            .iter()
            .map(|v| v.position[0])
            .collect();
        let max_x = xs.iter().copied().fold(f32::MIN, f32::max);
        assert!(
            max_x >= 200.0,
            "inverse cover must span clip bounds, got max_x={max_x}"
        );
    }

    #[test]
    fn test_even_odd_inverse_cover_tests_equal() {
        let config = StencilCoverConfig::from_fill_type(FillType::InverseEvenOdd, None);
        assert_eq!(config.fill_rule, StencilFillRule::EvenOdd);
        assert!(config.inverse);
        let (_stencil, cover) = create_evenodd_stencil_states(true);
        assert_eq!(cover.front_func, StencilFunc::Equal);
    }

    /// Winding number at `p` as the stencil buffer would compute it with
    /// two-sided increment/decrement: +1 for each covering fan triangle of
    /// one orientation, -1 for the other.
    fn stencil_winding(mesh: &TessMesh, p: Point) -> i32 {
        let cross = |a: [f32; 2], b: [f32; 2], c: Point| {
            (b[0] - a[0]).mul_add(c.y - a[1], -((b[1] - a[1]) * (c.x - a[0])))
        };
        let mut winding = 0;
        for tri in mesh.indices.chunks(3) {
            let a = mesh.vertices[tri[0] as usize].position;
            let b = mesh.vertices[tri[1] as usize].position;
            let c = mesh.vertices[tri[2] as usize].position;
            let (d1, d2, d3) = (cross(a, b, p), cross(b, c, p), cross(c, a, p));
            if d1 > 0.0 && d2 > 0.0 && d3 > 0.0 {
                winding += 1;
            } else if d1 < 0.0 && d2 < 0.0 && d3 < 0.0 {
                winding -= 1;
            }
        }
        winding
    }

    #[test]
    fn test_line_after_close_starts_contour_at_last_move() {
        // Regression: `Close` followed by drawing verbs with no `Move` starts
        // a new contour at the last move point (0,0). The second contour here
        // is the triangle (0,0) (0,20) (-20,20); its first and closing edges
        // used to be dropped, leaving its interior with winding 0.
        let mut builder = PathBuilder::new();
        builder
            .move_to(0.0, 0.0)
            .line_to(10.0, 0.0)
            .line_to(10.0, 10.0)
            .close()
            .line_to(0.0, 20.0)
            .line_to(-20.0, 20.0);
        let path = builder.build();
        let mesh = tessellate_path_for_stencil(&path, DEFAULT_STENCIL_TOLERANCE);

        // 3 edges per triangle contour -> 6 fan triangles.
        assert_eq!(mesh.triangle_count(), 6);
        // Inside the first triangle.
        assert_ne!(stencil_winding(&mesh, Point::new(8.0, 3.0)), 0);
        // Inside the second (implicit-start) triangle.
        assert_ne!(stencil_winding(&mesh, Point::new(-4.0, 17.0)), 0);
        // Outside both.
        assert_eq!(stencil_winding(&mesh, Point::new(5.0, 15.0)), 0);
        assert_eq!(stencil_winding(&mesh, Point::new(-15.0, 5.0)), 0);
    }

    #[test]
    fn test_concave_path_winding_is_zero_outside() {
        // L-shape whose bounds centre (15,15) -- the fan origin -- lies
        // outside the path. (14.5,14) is outside the L but covered by two
        // fan triangles of opposite orientation, which must cancel.
        let mut builder = PathBuilder::new();
        builder
            .move_to(0.0, 0.0)
            .line_to(30.0, 0.0)
            .line_to(30.0, 10.0)
            .line_to(10.0, 10.0)
            .line_to(10.0, 30.0)
            .line_to(0.0, 30.0)
            .close();
        let path = builder.build();
        let mesh = tessellate_path_for_stencil(&path, DEFAULT_STENCIL_TOLERANCE);
        assert_eq!(stencil_winding(&mesh, Point::new(14.5, 14.0)), 0);
        assert_eq!(stencil_winding(&mesh, Point::new(20.0, 20.0)), 0);
        // Inside points, chosen off the fan edges (which run from (15,15) to
        // each vertex) so the strict point-in-triangle test is unambiguous.
        assert_eq!(stencil_winding(&mesh, Point::new(5.0, 3.0)).abs(), 1);
        assert_eq!(stencil_winding(&mesh, Point::new(22.0, 4.0)).abs(), 1);
        assert_eq!(stencil_winding(&mesh, Point::new(4.0, 22.0)).abs(), 1);
    }

    #[test]
    fn test_single_sided_request_still_uses_winding_ops() {
        // Regression: `two_sided: false` used to increment on both faces,
        // which counts coverage (2 at the point above) instead of winding (0).
        for two_sided in [true, false] {
            let (stencil, _cover) = create_nonzero_stencil_states(two_sided, false);
            assert_eq!(stencil.front_ops.pass, StencilOp::IncrWrap);
            assert_eq!(stencil.back_ops.pass, StencilOp::DecrWrap);
        }
        let config = StencilCoverConfig {
            two_sided: false,
            ..Default::default()
        };
        let mut builder = PathBuilder::new();
        builder
            .move_to(0.0, 0.0)
            .line_to(10.0, 0.0)
            .line_to(0.0, 10.0);
        let result = prepare_stencil_cover(&builder.build(), &config);
        assert_eq!(
            result.stencil_pass.stencil_state.back_ops.pass,
            StencilOp::DecrWrap
        );
    }

    #[test]
    fn test_curve_flattening_scales_with_size_and_tolerance() {
        // Regression: curves used a fixed 8/12 segments whatever their size.
        // A quarter-circle-like quad of radius 500 must stay within the
        // tolerance of the true curve, so it needs far more than 8 segments;
        // a tiny one needs very few.
        let quad = |r: f32| {
            let mut b = PathBuilder::new();
            b.move_to(r, 0.0).quad_to(r, r, 0.0, r);
            b.build()
        };
        let big = tessellate_path_for_stencil(&quad(500.0), 0.25);
        let small = tessellate_path_for_stencil(&quad(1.0), 0.25);
        // Vertices: origin + move + one per segment.
        let big_segments = big.vertices.len() - 2;
        let small_segments = small.vertices.len() - 2;
        assert!(big_segments > 20, "big curve got {big_segments} segments");
        assert!(
            small_segments <= 4,
            "small curve got {small_segments} segments"
        );

        // Every chord midpoint of the big curve is within tolerance of the
        // true quad (checked against a dense sampling of it).
        let (p0, p1, p2) = (
            Point::new(500.0, 0.0),
            Point::new(500.0, 500.0),
            Point::new(0.0, 500.0),
        );
        for pair in big.vertices[1..].windows(2) {
            let mid = Point::new(
                f32::midpoint(pair[0].position[0], pair[1].position[0]),
                f32::midpoint(pair[0].position[1], pair[1].position[1]),
            );
            let mut best = f32::MAX;
            for k in 0..=4000u32 {
                let q = eval_quad(p0, p1, p2, scalar_from_u32(k) / 4000.0);
                best = best.min((q.x - mid.x).hypot(q.y - mid.y));
            }
            assert!(best <= 0.3, "chord midpoint {best} away from the curve");
        }

        // A tighter tolerance yields more segments.
        let finer = prepare_stencil_cover_with_tolerance(
            &quad(500.0),
            &StencilCoverConfig::default(),
            0.01,
        );
        assert!(finer.stencil_pass.mesh.vertices.len() > big.vertices.len());
    }

    /// Apply a cover-pass face state to one stencil value, as the GPU would.
    fn cover_result(state: &StencilState, value: u32) -> (bool, u32) {
        let masked = value & state.read_mask;
        let passes = match state.front_func {
            StencilFunc::Equal => masked == (state.reference & state.read_mask),
            StencilFunc::NotEqual => masked != (state.reference & state.read_mask),
            other => panic!("unexpected cover func {other:?}"),
        };
        let op = if passes {
            state.front_ops.pass
        } else {
            state.front_ops.stencil_fail
        };
        let written = match op {
            StencilOp::Keep => value,
            StencilOp::Zero => value & !state.write_mask,
            other => panic!("unexpected cover op {other:?}"),
        };
        (passes, written)
    }

    #[test]
    fn test_cover_pass_always_leaves_stencil_clear() {
        // Regression: the inverse cover pass kept the stencil where its
        // `Equal 0` test failed -- i.e. inside the path -- so the winding
        // count leaked into the next path drawn in the same render pass.
        // Whatever the stencil pass wrote, the cover pass must leave 0.
        for inverse in [false, true] {
            let (_, nonzero_cover) = create_nonzero_stencil_states(true, inverse);
            let (evenodd_stencil, evenodd_cover) = create_evenodd_stencil_states(inverse);
            assert_eq!(
                (
                    nonzero_cover.front_ops.stencil_fail,
                    nonzero_cover.back_ops.stencil_fail
                ),
                if inverse {
                    (StencilOp::Zero, StencilOp::Zero)
                } else {
                    (StencilOp::Keep, StencilOp::Keep)
                }
            );
            // Non-zero rule: any 8-bit winding count.
            for value in [0u32, 1, 2, 0x7F, 0xFF] {
                let (painted, after) = cover_result(&nonzero_cover, value);
                assert_eq!(painted, (value != 0) != inverse, "value {value}");
                assert_eq!(after, 0, "inverse={inverse} value={value} leaks");
            }
            // Even-odd rule: the stencil pass only ever toggles bit 0.
            for value in [0u32, evenodd_stencil.write_mask] {
                let (painted, after) = cover_result(&evenodd_cover, value);
                assert_eq!(painted, (value != 0) != inverse);
                assert_eq!(after, 0, "inverse={inverse} value={value} leaks");
            }
        }

        let config = StencilCoverConfig::from_fill_type(FillType::InverseWinding, None);
        let mut builder = PathBuilder::new();
        builder
            .move_to(0.0, 0.0)
            .line_to(10.0, 0.0)
            .line_to(0.0, 10.0)
            .close();
        let result = prepare_stencil_cover(&builder.build(), &config);
        assert_eq!(
            result.cover_pass.stencil_state.front_ops.stencil_fail,
            StencilOp::Zero
        );
        assert_eq!(
            result.cover_pass.stencil_state.back_ops.stencil_fail,
            StencilOp::Zero
        );
    }

    /// Signed coverage (the stencil winding count a two-sided
    /// increment/decrement pass would leave) of `(x, y)` under `mesh`.
    #[allow(
        clippy::many_single_char_names,
        reason = "x/y are the sample point and a/b/c the triangle corners"
    )]
    fn signed_coverage(mesh: &TessMesh, x: f32, y: f32) -> i32 {
        let cross = |a: [f32; 2], b: [f32; 2], c: [f32; 2]| {
            f64::from(b[0] - a[0]).mul_add(
                f64::from(c[1] - a[1]),
                -(f64::from(b[1] - a[1]) * f64::from(c[0] - a[0])),
            )
        };
        let point = [x, y];
        let mut winding = 0;
        for tri in mesh.indices.as_chunks::<3>().0 {
            let corner = |i: u32| mesh.vertices[i as usize].position;
            let (a, b, c) = (corner(tri[0]), corner(tri[1]), corner(tri[2]));
            let area = cross(a, b, c);
            let (d1, d2, d3) = (cross(point, a, b), cross(point, b, c), cross(point, c, a));
            let inside = (d1 > 0.0 && d2 > 0.0 && d3 > 0.0) || (d1 < 0.0 && d2 < 0.0 && d3 < 0.0);
            if inside && area != 0.0 {
                winding += if area > 0.0 { 1 } else { -1 };
            }
        }
        winding
    }

    #[test]
    fn test_inverse_fill_stencil_mesh_stays_inside_the_cover_quad() {
        // A path much larger than the clip: its fan used to write winding
        // counts all over the path bounds, but the inverse cover quad only
        // resets the clip, so the counts leaked into the next path drawn in
        // the same render pass.
        let mut builder = PathBuilder::new();
        builder
            .move_to(4.0, 4.0)
            .line_to(60.0, 4.0)
            .line_to(60.0, 60.0)
            .line_to(30.0, 20.0)
            .line_to(4.0, 60.0)
            .close()
            .move_to(100.0, 100.0)
            .quad_to(140.0, 60.0, 180.0, 100.0)
            .close();
        let path = builder.build();
        let clip = Rect::new(20.0, 20.0, 44.0, 44.0);

        for fill_rule in [StencilFillRule::NonZero, StencilFillRule::EvenOdd] {
            let config = StencilCoverConfig {
                fill_rule,
                two_sided: true,
                inverse: true,
                clip_bounds: Some(clip),
            };
            let clipped = prepare_stencil_cover(&path, &config);
            let unclipped = tessellate_path_for_stencil(&path, DEFAULT_STENCIL_TOLERANCE);

            // The cover quad is exactly the clip: padding it (as a normal
            // fill's quad is) painted a one-unit ring outside the clip,
            // where the stencil is zero and so "outside the path"...
            let cover = &clipped.cover_pass.mesh.vertices;
            let (min_x, max_x) = (cover[0].position[0], cover[2].position[0]);
            let (min_y, max_y) = (cover[0].position[1], cover[2].position[1]);
            assert_eq!((min_x, min_y, max_x, max_y), (20.0, 20.0, 44.0, 44.0));
            // ...and every stencil vertex lies inside it...
            let stencil = &clipped.stencil_pass.mesh;
            assert!(!stencil.is_empty());
            for &index in &stencil.indices {
                let [x, y] = stencil.vertices[index as usize].position;
                assert!(
                    (min_x..=max_x).contains(&x) && (min_y..=max_y).contains(&y),
                    "stencil vertex ({x}, {y}) outside the cover quad"
                );
            }
            // ...and inside it the winding count is what it was.
            let mut interior = 0;
            for iy in 0..24u8 {
                for ix in 0..24u8 {
                    let (x, y) = (20.25 + f32::from(ix), 20.25 + f32::from(iy));
                    let expected = signed_coverage(&unclipped, x, y);
                    assert_eq!(signed_coverage(stencil, x, y), expected, "({x}, {y})");
                    interior += i32::from(expected != 0);
                }
            }
            assert!(interior > 50, "the clip must see part of the path");
        }

        // A normal fill, and an inverse fill without clip bounds, are not
        // clipped (their fan already lies inside their cover quad).
        let unclipped = tessellate_path_for_stencil(&path, DEFAULT_STENCIL_TOLERANCE);
        for config in [
            StencilCoverConfig {
                clip_bounds: Some(clip),
                ..Default::default()
            },
            StencilCoverConfig {
                inverse: true,
                ..Default::default()
            },
        ] {
            let result = prepare_stencil_cover(&path, &config);
            assert_eq!(result.stencil_pass.mesh.indices, unclipped.indices);
            assert_eq!(result.stencil_pass.mesh.vertices, unclipped.vertices);
        }
    }

    #[test]
    fn test_clip_mesh_to_rect_edge_cases() {
        let mut builder = PathBuilder::new();
        builder
            .move_to(0.0, 0.0)
            .line_to(10.0, 0.0)
            .line_to(10.0, 10.0)
            .line_to(0.0, 10.0)
            .close();
        let mesh = tessellate_path_for_stencil(&builder.build(), 0.25);

        // Fully inside: untouched, shared vertices kept.
        let same = clip_mesh_to_rect(&mesh, Rect::new(-5.0, -5.0, 15.0, 15.0));
        assert_eq!(same.indices, mesh.indices);
        assert_eq!(same.vertices, mesh.vertices);
        // Fully outside, or an unusable rectangle: nothing left to draw.
        assert!(clip_mesh_to_rect(&mesh, Rect::new(50.0, 50.0, 60.0, 60.0)).is_empty());
        assert!(clip_mesh_to_rect(&mesh, Rect::new(f32::NAN, 0.0, 5.0, 5.0)).is_empty());
        // An inverted rectangle is the same region.
        let inverted = clip_mesh_to_rect(&mesh, Rect::new(8.0, 8.0, 2.0, 2.0));
        assert_eq!(signed_coverage(&inverted, 5.0, 4.0).abs(), 1);
        assert_eq!(signed_coverage(&inverted, 1.0, 5.0), 0);
        assert_eq!(signed_coverage(&inverted, 9.0, 5.0), 0);

        // Non-finite triangles are dropped rather than clipped into NaN.
        let mut broken = mesh;
        broken.vertices[1].position[0] = f32::INFINITY;
        let cleaned = clip_mesh_to_rect(&broken, Rect::new(2.0, 2.0, 8.0, 8.0));
        for &index in &cleaned.indices {
            let [x, y] = cleaned.vertices[index as usize].position;
            assert!(x.is_finite() && y.is_finite());
        }
    }
}
