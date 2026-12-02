//! Path utility functions.
//!
//! This module provides utility functions for path manipulation,
//! including stroke-to-fill conversion.

use crate::flatten::{
    flatten_conic_adaptive, flatten_conic_adaptive_culled, flatten_cubic_adaptive,
    flatten_cubic_adaptive_culled, flatten_quad_adaptive, flatten_quad_adaptive_culled,
};
use crate::{Path, PathBuilder, PathElement};
use skia_rs_core::cast::{ceil_to_i32, scalar_from_i32};
use skia_rs_core::{Point, Rect, Scalar};

/// Tolerance for flattening curves to polylines before stroking.
const STROKE_FLATTEN_TOLERANCE: Scalar = 0.25;

/// Maximum distance between a round join or cap and the polygon that
/// approximates it.
const STROKE_ARC_TOLERANCE: Scalar = 0.1;

/// Largest angle (radians) one line segment of a round join or cap spans,
/// however small the stroke is.
const MAX_ARC_STEP: Scalar = std::f32::consts::FRAC_PI_8;

/// Upper bound on the number of line segments used for one round join or
/// cap (at most half a turn).
const MAX_ARC_SEGMENTS: i32 = 1024;

/// Range the resolution scale of a stroke is clamped to: the tolerances
/// divide by it, and the flatteners cap their own subdivision anyway.
const RES_SCALE_RANGE: (Scalar, Scalar) = (1.0 / 1024.0, 1e5);

/// Why [`stroke_to_fill_bounded`] produced no outline.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum StrokeError {
    /// There is nothing to stroke: the path is empty, the stroke width is
    /// not a positive finite number, the miter limit is NaN, or the path has
    /// a non-finite coordinate. [`stroke_to_fill`] returns `None` for these.
    NothingToStroke,
    /// The stroke needs more line segments than the caller allowed. The
    /// stroker stopped as soon as the allowance ran out.
    LimitExceeded,
}

impl std::fmt::Display for StrokeError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::NothingToStroke => "nothing to stroke",
            Self::LimitExceeded => "stroke exceeds the segment limit",
        })
    }
}

impl std::error::Error for StrokeError {}

/// The outline being built, with the tolerance its arcs are held to and the
/// line segments the stroke may still spend.
struct StrokeSink {
    builder: PathBuilder,
    /// Maximum distance between a round join or cap and its polygon.
    arc_tolerance: Scalar,
    /// Line segments left before the stroke is abandoned.
    remaining: usize,
    /// The allowance ran out: nothing more is emitted.
    exceeded: bool,
    /// The area that can be seen, if the stroke is culled: a piece of the
    /// outline wholly on one side of it is not emitted.
    visible: Option<Rect>,
}

/// True when every point is on one side of `rect` (left, right, above or
/// below, edges included). A NaN coordinate is never "on one side".
fn all_on_one_side(points: &[Point], rect: &Rect) -> bool {
    points.iter().all(|p| p.x <= rect.left)
        || points.iter().all(|p| p.x >= rect.right)
        || points.iter().all(|p| p.y <= rect.top)
        || points.iter().all(|p| p.y >= rect.bottom)
}

impl StrokeSink {
    /// Spend `segments` of the allowance; `false` once it has run out.
    const fn charge(&mut self, segments: usize) -> bool {
        if self.exceeded || segments > self.remaining {
            self.exceeded = true;
            return false;
        }
        self.remaining -= segments;
        true
    }
}

/// Stroke cap style for stroke-to-fill conversion.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[repr(u8)]
pub enum StrokeCap {
    /// Flat cap - no extension beyond the endpoint.
    #[default]
    Butt = 0,
    /// Round cap - semicircle at each endpoint.
    Round,
    /// Square cap - extends by half the stroke width.
    Square,
}

/// Stroke join style for stroke-to-fill conversion.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[repr(u8)]
pub enum StrokeJoin {
    /// Miter join - sharp corners.
    #[default]
    Miter = 0,
    /// Round join - rounded corners.
    Round,
    /// Bevel join - flat corners.
    Bevel,
}

/// Parameters for stroke-to-fill conversion.
#[derive(Debug, Clone)]
pub struct StrokeParams {
    /// Stroke width.
    pub width: Scalar,
    /// Stroke cap style.
    pub cap: StrokeCap,
    /// Stroke join style.
    pub join: StrokeJoin,
    /// Miter limit (for miter joins).
    pub miter_limit: Scalar,
}

impl Default for StrokeParams {
    fn default() -> Self {
        Self {
            width: 1.0,
            cap: StrokeCap::Butt,
            join: StrokeJoin::Miter,
            miter_limit: 4.0,
        }
    }
}

impl StrokeParams {
    /// Create new stroke parameters.
    #[must_use]
    pub fn new(width: Scalar) -> Self {
        Self {
            width,
            ..Default::default()
        }
    }

    /// Set the stroke cap.
    #[must_use]
    pub const fn with_cap(mut self, cap: StrokeCap) -> Self {
        self.cap = cap;
        self
    }

    /// Set the stroke join.
    #[must_use]
    pub const fn with_join(mut self, join: StrokeJoin) -> Self {
        self.join = join;
        self
    }

    /// Set the miter limit.
    #[must_use]
    pub const fn with_miter_limit(mut self, limit: Scalar) -> Self {
        self.miter_limit = limit;
        self
    }
}

/// Convert a stroked path to a filled path.
///
/// This creates an outline around the input path that, when filled,
/// would produce the same visual result as stroking the original path.
/// Curves, round joins and round caps are approximated for a path drawn at
/// its own scale; use [`stroke_to_fill_bounded`] to stroke for a path that
/// will be drawn magnified, or to limit the work.
///
/// The outline is built from pieces that all wind the same way — one
/// quadrilateral per (flattened) segment, one wedge on the outer side of
/// every join, and the caps — and uses [`crate::FillType::Winding`], so the
/// filled area is the union of the pieces. Pieces overlap freely; that is
/// what makes a stroke wider than the shape it follows (or one that folds
/// back over itself) come out solid instead of cancelling in the middle.
/// Fill it with the non-zero rule, or pass it through [`crate::simplify`]
/// for non-overlapping contours.
///
/// A contour made of a lone `move_to` draws nothing, whatever the cap; a
/// zero-length segment or a `move_to` followed by `close` draws a round or
/// square dot (upstream `SkStroke::strokePath`).
///
/// # Arguments
/// * `path` - The input path to stroke.
/// * `params` - Stroke parameters (width, cap, join, miter limit).
///
/// # Returns
/// The stroked path as a fillable outline, or `None` if the path is empty,
/// the stroke width is not a positive finite number, the miter limit is NaN,
/// or the path contains a non-finite coordinate.
pub fn stroke_to_fill(path: &Path, params: &StrokeParams) -> Option<Path> {
    stroke_to_fill_bounded(path, params, 1.0, usize::MAX).ok()
}

/// [`stroke_to_fill`] for a given resolution, within a segment allowance.
///
/// `res_scale` is the scale the outline will be drawn at (Skia's
/// `SkStrokeRec` "resScale", the larger axis scale of the matrix): the
/// outline stays within a quarter of a *device* pixel of the true stroke on
/// curves, and a tenth on round joins and caps, instead of the same
/// distances in the path's own units. `1.0` is [`stroke_to_fill`]. It is
/// clamped to `1/1024..=1e5`, and a value that is not a positive finite
/// number counts as `1.0`.
///
/// `max_segments` bounds the work: the stroker counts every line segment it
/// flattens the path into and every edge of the outline it emits, and stops
/// with [`StrokeError::LimitExceeded`] as soon as the count would pass
/// `max_segments`. So a refused stroke costs at most `max_segments` segments
/// of work (plus the flattening of the one curve that crossed the limit, at
/// most a few thousand points), however large the path, the width or the
/// scale. The outline of an accepted stroke has at most `max_segments`
/// verbs. Pass `usize::MAX` for no limit.
///
/// # Errors
/// [`StrokeError::NothingToStroke`] where [`stroke_to_fill`] returns `None`;
/// [`StrokeError::LimitExceeded`] when the allowance runs out.
pub fn stroke_to_fill_bounded(
    path: &Path,
    params: &StrokeParams,
    res_scale: Scalar,
    max_segments: usize,
) -> Result<Path, StrokeError> {
    stroke_outline(path, params, res_scale, max_segments, None)
}

/// [`stroke_to_fill_bounded`] for a stroke of which only `visible` (a
/// rectangle in the path's coordinates) will be seen.
///
/// Inside `visible` the outline fills exactly what the unculled one does.
/// Outside it the stroker does as little as it can: curves that cannot
/// reach `visible` (allowing for the stroke's width and miter limit) are
/// followed by their chords instead of being flattened, and pieces of the
/// outline that lie wholly beside `visible` are left out. So a huge curve,
/// or a path of very many contours (a long dashed line), costs about what
/// is seen of it, and only the pieces emitted count against
/// `max_segments` (with the segments the path is flattened into). With
/// miter joins the reach allowed for is the miter limit times half the
/// width, so a very large miter limit leaves little to cull. The result
/// may be an empty path. Include in `visible` any margin the caller
/// needs for anti-aliasing. A `visible` that is not finite is ignored.
///
/// # Errors
/// As [`stroke_to_fill_bounded`].
pub fn stroke_to_fill_culled(
    path: &Path,
    params: &StrokeParams,
    res_scale: Scalar,
    max_segments: usize,
    visible: &Rect,
) -> Result<Path, StrokeError> {
    stroke_outline(path, params, res_scale, max_segments, Some(visible))
}

/// The stroker behind [`stroke_to_fill`], [`stroke_to_fill_bounded`] and
/// [`stroke_to_fill_culled`].
#[allow(
    clippy::too_many_lines,
    reason = "one pass over the path's verbs; each arm flattens one curve type, culled or not"
)]
fn stroke_outline(
    path: &Path,
    params: &StrokeParams,
    res_scale: Scalar,
    max_segments: usize,
    visible: Option<&Rect>,
) -> Result<Path, StrokeError> {
    if path.is_empty() || params.width <= 0.0 {
        return Err(StrokeError::NothingToStroke);
    }
    // Non-finite geometry cannot be offset: the segment normals degenerate to
    // NaN and every derived quantity (join angles, segment counts) with them.
    if !params.width.is_finite() || params.miter_limit.is_nan() {
        return Err(StrokeError::NothingToStroke);
    }
    if !path.points().iter().all(Point::is_finite) {
        return Err(StrokeError::NothingToStroke);
    }
    let res_scale = if res_scale.is_finite() && res_scale > 0.0 {
        res_scale.clamp(RES_SCALE_RANGE.0, RES_SCALE_RANGE.1)
    } else {
        1.0
    };
    let flatten_tolerance = STROKE_FLATTEN_TOLERANCE / res_scale;

    let half_width = params.width / 2.0;
    let visible = visible.copied().filter(Rect::is_finite);
    // Where the path itself matters: the visible area grown by how far the
    // stroke reaches from the path (miter tips, square caps) and by the
    // flattening error.
    // (Only miter joins reach further than a square cap's corner.)
    let reach_factor = if params.join == StrokeJoin::Miter {
        params.miter_limit.max(1.5)
    } else {
        1.5
    };
    let reach = half_width.mul_add(reach_factor, flatten_tolerance);
    let near = visible
        .map(|v| v.inset(-reach, -reach))
        .filter(Rect::is_finite);
    let mut out = StrokeSink {
        builder: PathBuilder::new(),
        arc_tolerance: STROKE_ARC_TOLERANCE / res_scale,
        remaining: max_segments,
        exceeded: false,
        // (Pieces are tested against the view itself, whatever the reach.)
        visible,
    };

    // Collect path elements into contours, tracking per contour whether it
    // was closed and whether it has any segment at all.
    let mut contours: Vec<Contour> = Vec::new();
    let mut current = Contour::default();

    for element in path {
        let before = current.points.len();
        match element {
            PathElement::Move(p) => {
                if !current.points.is_empty() {
                    contours.push(std::mem::take(&mut current));
                }
                current = Contour::default();
                current.points.push(p);
            }
            PathElement::Line(p) => {
                current.points.push(p);
                current.has_segment = true;
            }
            PathElement::Quad(ctrl, end) => {
                // Flatten quadratic to lines with error-driven subdivision.
                if let Some(&start) = current.points.last() {
                    let points = &mut current.points;
                    if let Some(near) = &near {
                        flatten_quad_adaptive_culled(
                            points,
                            start,
                            ctrl,
                            end,
                            flatten_tolerance,
                            near,
                        );
                    } else {
                        flatten_quad_adaptive(points, start, ctrl, end, flatten_tolerance);
                    }
                }
                current.has_segment = true;
            }
            PathElement::Cubic(ctrl1, ctrl2, end) => {
                // Flatten cubic to lines with error-driven subdivision.
                if let Some(&start) = current.points.last() {
                    let points = &mut current.points;
                    if let Some(near) = &near {
                        flatten_cubic_adaptive_culled(
                            points,
                            start,
                            ctrl1,
                            ctrl2,
                            end,
                            flatten_tolerance,
                            near,
                        );
                    } else {
                        flatten_cubic_adaptive(points, start, ctrl1, ctrl2, end, flatten_tolerance);
                    }
                }
                current.has_segment = true;
            }
            PathElement::Conic(ctrl, end, weight) => {
                // Flatten conic via its exact rational form (not a broken
                // single-quad approximation), with error-driven subdivision.
                if let Some(&start) = current.points.last() {
                    let points = &mut current.points;
                    if let Some(near) = &near {
                        flatten_conic_adaptive_culled(
                            points,
                            start,
                            ctrl,
                            end,
                            weight,
                            flatten_tolerance,
                            near,
                        );
                    } else {
                        flatten_conic_adaptive(points, start, ctrl, end, weight, flatten_tolerance);
                    }
                }
                current.has_segment = true;
            }
            PathElement::Close => {
                current.closed = true;
                current.has_segment = true;
            }
        }
        // Flattened segments are charged as they are made, so a path that
        // flattens past the allowance is refused before any of it is offset.
        if !out.charge(current.points.len().saturating_sub(before)) {
            return Err(StrokeError::LimitExceeded);
        }
    }

    if !current.points.is_empty() {
        contours.push(current);
    }

    // Process each contour using its own closed state
    for contour in &contours {
        stroke_contour(&mut out, contour, half_width, params);
        if out.exceeded {
            return Err(StrokeError::LimitExceeded);
        }
    }

    Ok(out.builder.build())
}

/// One flattened contour of the path being stroked.
#[derive(Debug, Default)]
struct Contour {
    points: Vec<Point>,
    /// The contour ended with a `Close`.
    closed: bool,
    /// The contour has a verb besides its `Move`. A lone `move_to` strokes
    /// to nothing; a zero-length segment (or `move_to` + `close`) still
    /// gets a cap dot.
    has_segment: bool,
}

/// Unit direction of the segment `a -> b`, or `None` when it has no length
/// (or one that is not finite).
#[inline]
fn seg_direction(a: Point, b: Point) -> Option<Point> {
    let dx = b.x - a.x;
    let dy = b.y - a.y;
    let len = dx.hypot(dy);
    if len > 0.0 && len.is_finite() {
        Some(Point::new(dx / len, dy / len))
    } else {
        None
    }
}

/// Left-hand normal of a unit direction (the direction turned by +90
/// degrees).
#[inline]
const fn left_normal(d: Point) -> Point {
    Point::new(-d.y, d.x)
}

/// `center + v * scale`.
#[inline]
const fn offset_point(center: Point, v: Point, scale: Scalar) -> Point {
    Point::new(v.x.mul_add(scale, center.x), v.y.mul_add(scale, center.y))
}

/// Emit `points` as one closed contour, always wound the same way (positive
/// shoelace area), so that every piece of a stroke adds to the non-zero
/// winding of the area it covers. Degenerate (zero-area) and non-finite
/// polygons cover nothing and are dropped.
fn emit_polygon(out: &mut StrokeSink, points: &[Point]) {
    if points.len() < 3 {
        return;
    }
    // A convex piece (or a join's fan) with every vertex on one side of
    // the visible area covers nothing of it.
    if out
        .visible
        .as_ref()
        .is_some_and(|v| all_on_one_side(points, v))
    {
        return;
    }
    if !out.charge(points.len()) {
        return;
    }
    let builder = &mut out.builder;
    let mut doubled_area = 0.0f64;
    for (i, p) in points.iter().enumerate() {
        let q = points[(i + 1) % points.len()];
        doubled_area += f64::from(p.x).mul_add(f64::from(q.y), -(f64::from(q.x) * f64::from(p.y)));
    }
    if !doubled_area.is_finite() || doubled_area == 0.0 {
        return;
    }
    let mut emit = |p: &Point, first: bool| {
        if first {
            builder.move_to(p.x, p.y);
        } else {
            builder.line_to(p.x, p.y);
        }
    };
    if doubled_area > 0.0 {
        for (i, p) in points.iter().enumerate() {
            emit(p, i == 0);
        }
    } else {
        for (i, p) in points.iter().rev().enumerate() {
            emit(p, i == 0);
        }
    }
    builder.close();
}

/// Append the points of the arc of radius `radius` around `center` that
/// starts at angle `start` and sweeps `sweep` radians (both end points
/// included), fine enough to stay within `tolerance` of the circle.
fn push_arc(
    points: &mut Vec<Point>,
    tolerance: Scalar,
    center: Point,
    radius: Scalar,
    start: Scalar,
    sweep: Scalar,
) {
    // The sagitta of a chord spanning `step` is `radius * (1 - cos(step / 2))`.
    let step = if radius > tolerance {
        (2.0 * (1.0 - tolerance / radius).acos()).min(MAX_ARC_STEP)
    } else {
        MAX_ARC_STEP
    };
    let segments = if step > 0.0 && sweep.is_finite() {
        ceil_to_i32(sweep.abs() / step).clamp(1, MAX_ARC_SEGMENTS)
    } else {
        1
    };
    for k in 0..=segments {
        let t = scalar_from_i32(k) / scalar_from_i32(segments);
        let angle = sweep.mul_add(t, start);
        points.push(Point::new(
            angle.cos().mul_add(radius, center.x),
            angle.sin().mul_add(radius, center.y),
        ));
    }
}

/// Emit the quadrilateral covering everything within `half_width` of the
/// segment `a -> b` measured across it (direction `d`).
fn emit_segment(out: &mut StrokeSink, a: Point, b: Point, d: Point, half_width: Scalar) {
    let n = left_normal(d);
    emit_polygon(
        out,
        &[
            offset_point(a, n, half_width),
            offset_point(b, n, half_width),
            offset_point(b, n, -half_width),
            offset_point(a, n, -half_width),
        ],
    );
}

/// Emit the join at `vertex` between a segment arriving with direction `d1`
/// and one leaving with direction `d2`.
///
/// The two segment quadrilaterals already overlap on the inner side of the
/// turn; the join fills the gap they leave on the outer side: a triangle
/// (bevel), the triangle extended to the miter point (miter, within the
/// limit), or a circular wedge (round). At a 180-degree turn there is no
/// outer side: miter and bevel leave the tip squared off, round caps it
/// with a half disc.
fn emit_join(
    out: &mut StrokeSink,
    vertex: Point,
    d1: Point,
    d2: Point,
    half_width: Scalar,
    params: &StrokeParams,
    scratch: &mut Vec<Point>,
) {
    let cross = d1.cross(&d2);
    let dot = d1.dot(&d2);
    if !cross.is_finite() || !dot.is_finite() {
        return;
    }
    if cross == 0.0 && dot >= 0.0 {
        // Straight on: the quadrilaterals share their end edge.
        return;
    }
    let (n1, n2) = (left_normal(d1), left_normal(d2));

    if cross == 0.0 {
        // Doubling straight back.
        if params.join == StrokeJoin::Round {
            scratch.clear();
            // From the left offset, round the front, to the right offset.
            push_arc(
                scratch,
                out.arc_tolerance,
                vertex,
                half_width,
                n1.y.atan2(n1.x),
                -std::f32::consts::PI,
            );
            emit_polygon(out, scratch);
        }
        return;
    }

    // Turning towards the left normal (cross > 0) leaves the gap on the
    // right, and vice versa.
    let side = if cross > 0.0 { -half_width } else { half_width };
    let from = offset_point(vertex, n1, side);
    let to = offset_point(vertex, n2, side);

    match params.join {
        StrokeJoin::Bevel => emit_polygon(out, &[vertex, from, to]),
        StrokeJoin::Miter => {
            let avg = Point::new(n1.x + n2.x, n1.y + n2.y);
            let avg_len = avg.length();
            // `avg_len` is `2 * cos(turn / 2)`, so the miter length ratio is
            // `2 / avg_len`; past the limit (or with no miter point at all,
            // near a 180-degree turn) the join falls back to a bevel.
            if avg_len > 0.001 && 2.0 / avg_len <= params.miter_limit {
                let tip = offset_point(vertex, avg, side * 2.0 / (avg_len * avg_len));
                emit_polygon(out, &[vertex, from, tip, to]);
            } else {
                emit_polygon(out, &[vertex, from, to]);
            }
        }
        StrokeJoin::Round => {
            let sign = side.signum();
            let start = (n1.y * sign).atan2(n1.x * sign);
            let end = (n2.y * sign).atan2(n2.x * sign);
            let mut sweep = end - start;
            if sweep > std::f32::consts::PI {
                sweep -= std::f32::consts::TAU;
            } else if sweep < -std::f32::consts::PI {
                sweep += std::f32::consts::TAU;
            }
            scratch.clear();
            scratch.push(vertex);
            push_arc(scratch, out.arc_tolerance, vertex, half_width, start, sweep);
            // Land exactly on the corners of the two quadrilaterals.
            if let [_, first, .., last] = scratch.as_mut_slice() {
                *first = from;
                *last = to;
            }
            emit_polygon(out, scratch);
        }
    }
}

/// Emit the cap at an end of an open contour: `end` is the end point and
/// `outward` the unit direction pointing away from the contour there.
fn emit_cap(
    out: &mut StrokeSink,
    end: Point,
    outward: Point,
    half_width: Scalar,
    cap: StrokeCap,
    scratch: &mut Vec<Point>,
) {
    let n = left_normal(outward);
    match cap {
        StrokeCap::Butt => {}
        StrokeCap::Square => {
            let far = offset_point(end, outward, half_width);
            emit_polygon(
                out,
                &[
                    offset_point(end, n, half_width),
                    offset_point(far, n, half_width),
                    offset_point(far, n, -half_width),
                    offset_point(end, n, -half_width),
                ],
            );
        }
        StrokeCap::Round => {
            scratch.clear();
            // From the left offset, round the outward side, to the right.
            push_arc(
                scratch,
                out.arc_tolerance,
                end,
                half_width,
                n.y.atan2(n.x),
                -std::f32::consts::PI,
            );
            emit_polygon(out, scratch);
        }
    }
}

/// Emit a cap-shaped dot for a zero-length contour (Round -> disc, Square ->
/// square, Butt -> nothing), matching Skia's zero-length-segment handling.
fn emit_cap_dot(
    out: &mut StrokeSink,
    center: Point,
    half_width: Scalar,
    cap: StrokeCap,
    scratch: &mut Vec<Point>,
) {
    match cap {
        StrokeCap::Butt => {}
        StrokeCap::Square => emit_polygon(
            out,
            &[
                Point::new(center.x - half_width, center.y - half_width),
                Point::new(center.x + half_width, center.y - half_width),
                Point::new(center.x + half_width, center.y + half_width),
                Point::new(center.x - half_width, center.y + half_width),
            ],
        ),
        StrokeCap::Round => {
            scratch.clear();
            push_arc(
                scratch,
                out.arc_tolerance,
                center,
                half_width,
                0.0,
                std::f32::consts::PI,
            );
            scratch.pop();
            push_arc(
                scratch,
                out.arc_tolerance,
                center,
                half_width,
                std::f32::consts::PI,
                std::f32::consts::PI,
            );
            scratch.pop();
            emit_polygon(out, scratch);
        }
    }
}

/// Stroke one contour: a quadrilateral per segment, a join at every vertex
/// between two segments (including the start vertex of a closed contour),
/// and a cap at both ends of an open one.
fn stroke_contour(
    out: &mut StrokeSink,
    contour: &Contour,
    half_width: Scalar,
    params: &StrokeParams,
) {
    if !contour.has_segment {
        // A lone `move_to` draws nothing.
        return;
    }

    // Drop consecutive duplicate points so segments are well-defined.
    let mut pts: Vec<Point> = Vec::with_capacity(contour.points.len());
    for &p in &contour.points {
        if pts.last().is_none_or(|q: &Point| *q != p) {
            pts.push(p);
        }
    }
    // For closed contours, a trailing point equal to the start is redundant.
    if contour.closed && pts.len() >= 2 && pts.first() == pts.last() {
        pts.pop();
    }

    let mut scratch: Vec<Point> = Vec::new();
    let n = pts.len();
    if n < 2 {
        // Zero-length contour: round/square caps still paint a dot.
        if let Some(&p) = pts.first() {
            emit_cap_dot(out, p, half_width, params.cap, &mut scratch);
        }
        return;
    }

    // Segment directions; a closed contour also has the closing segment
    // pts[n-1] -> pts[0]. Segments too short to have a direction are
    // skipped (their neighbours are joined across them).
    let segment_count = if contour.closed { n } else { n - 1 };
    let mut first_dir: Option<Point> = None;
    let mut prev_dir: Option<Point> = None;
    for i in 0..segment_count {
        if out.exceeded {
            return;
        }
        let (a, b) = (pts[i], pts[(i + 1) % n]);
        let Some(d) = seg_direction(a, b) else {
            continue;
        };
        emit_segment(out, a, b, d, half_width);
        if let Some(prev) = prev_dir {
            emit_join(out, a, prev, d, half_width, params, &mut scratch);
        } else {
            first_dir = Some(d);
        }
        prev_dir = Some(d);
    }

    let (Some(first), Some(last)) = (first_dir, prev_dir) else {
        // Every segment was degenerate: treat as a zero-length contour.
        emit_cap_dot(out, pts[0], half_width, params.cap, &mut scratch);
        return;
    };

    if contour.closed {
        emit_join(out, pts[0], last, first, half_width, params, &mut scratch);
    } else {
        emit_cap(
            out,
            pts[0],
            Point::new(-first.x, -first.y),
            half_width,
            params.cap,
            &mut scratch,
        );
        emit_cap(out, pts[n - 1], last, half_width, params.cap, &mut scratch);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const CAPS: [StrokeCap; 3] = [StrokeCap::Butt, StrokeCap::Round, StrokeCap::Square];
    const JOINS: [StrokeJoin; 3] = [StrokeJoin::Miter, StrokeJoin::Round, StrokeJoin::Bevel];

    /// Stroke `path` 10 units wide with the given cap and join.
    fn stroke10(path: &Path, cap: StrokeCap, join: StrokeJoin) -> Path {
        let params = StrokeParams::new(10.0).with_cap(cap).with_join(join);
        stroke_to_fill(path, &params).expect("finite path strokes")
    }

    /// Assert which of `probes` the stroked outline covers.
    fn assert_coverage(stroked: &Path, probes: &[((Scalar, Scalar), bool)], what: &str) {
        for &((x, y), expected) in probes {
            assert_eq!(
                stroked.contains(Point::new(x, y)),
                expected,
                "{what}: ({x}, {y}) should be {}",
                if expected { "covered" } else { "uncovered" }
            );
        }
    }

    #[test]
    fn test_stroke_open_contour_cap_join_matrix() {
        // Right 50, then down 50: start cap at (0,0) facing -x, outer corner
        // at (50,0) towards (55,-5), end cap at (50,50) facing +y.
        let mut b = PathBuilder::new();
        b.move_to(0.0, 0.0);
        b.line_to(50.0, 0.0);
        b.line_to(50.0, 50.0);
        let elbow = b.build();

        for cap in CAPS {
            for join in JOINS {
                let stroked = stroke10(&elbow, cap, join);
                let what = format!("{cap:?}/{join:?}");
                let (round_cap, square_cap) = (cap == StrokeCap::Round, cap == StrokeCap::Square);
                let capped = round_cap || square_cap;
                let (miter, bevel) = (join == StrokeJoin::Miter, join == StrokeJoin::Bevel);

                assert_coverage(
                    &stroked,
                    &[
                        // Body of both segments, across the full width.
                        ((25.0, 0.0), true),
                        ((25.0, 4.0), true),
                        ((25.0, -4.0), true),
                        ((50.0, 25.0), true),
                        ((46.0, 25.0), true),
                        ((54.0, 25.0), true),
                        ((48.0, 2.0), true),
                        // Outside the stroke.
                        ((25.0, 8.0), false),
                        ((25.0, -8.0), false),
                        ((30.0, 30.0), false),
                        ((58.0, 25.0), false),
                        // Outer corner: the bevel cuts it, round keeps radius 5,
                        // the miter reaches the tip.
                        ((53.0, -3.0), !bevel),
                        ((54.5, -4.5), miter),
                        ((56.0, -6.0), false),
                        // Start cap, both halves of it.
                        ((-3.0, 0.0), capped),
                        ((-1.0, -3.0), capped),
                        ((-1.0, 3.0), capped),
                        ((-4.0, -4.0), square_cap),
                        ((-4.0, 4.0), square_cap),
                        ((-6.0, 0.0), false),
                        // End cap, both halves of it.
                        ((50.0, 53.0), capped),
                        ((47.0, 51.0), capped),
                        ((53.0, 51.0), capped),
                        ((46.0, 54.0), square_cap),
                        ((54.0, 54.0), square_cap),
                        ((50.0, 56.0), false),
                    ],
                    &what,
                );
            }
        }
    }

    #[test]
    fn test_stroke_closed_contour_cap_join_matrix() {
        // Clockwise 100x100 square closed by `close()` (implicit last edge).
        let mut b = PathBuilder::new();
        b.move_to(0.0, 0.0);
        b.line_to(100.0, 0.0);
        b.line_to(100.0, 100.0);
        b.line_to(0.0, 100.0);
        b.close();
        let square = b.build();

        for cap in CAPS {
            for join in JOINS {
                // Caps do not apply to a closed contour.
                let stroked = stroke10(&square, cap, join);
                let what = format!("closed {cap:?}/{join:?}");
                let (miter, bevel) = (join == StrokeJoin::Miter, join == StrokeJoin::Bevel);
                assert_coverage(
                    &stroked,
                    &[
                        // All four edges, including the closing one at x = 0.
                        ((50.0, 0.0), true),
                        ((50.0, 4.0), true),
                        ((50.0, -4.0), true),
                        ((100.0, 50.0), true),
                        ((50.0, 100.0), true),
                        ((0.0, 50.0), true),
                        ((-4.0, 50.0), true),
                        ((4.0, 50.0), true),
                        // The frame is hollow and bounded.
                        ((50.0, 50.0), false),
                        ((50.0, 10.0), false),
                        ((50.0, -10.0), false),
                        ((-10.0, 50.0), false),
                        // Outer corners, including the start/end vertex.
                        ((103.0, -3.0), !bevel),
                        ((104.5, -4.5), miter),
                        ((-3.0, -3.0), !bevel),
                        ((-4.5, -4.5), miter),
                        ((-3.0, 103.0), !bevel),
                        ((-6.0, -6.0), false),
                        // Inner corners stay filled.
                        ((3.0, 3.0), true),
                        ((97.0, 97.0), true),
                    ],
                    &what,
                );
            }
        }
    }

    #[test]
    fn test_stroke_zero_length_contour_cap_matrix() {
        // A zero-length line and a closed point both stroke as a dot shaped
        // by the cap (nothing for butt), whatever the join. A lone move
        // strokes to nothing (`SkStroke::strokePath` only caps a contour
        // that has a segment or a close).
        let lone_move = {
            let mut b = PathBuilder::new();
            b.move_to(5.0, 5.0);
            b.build()
        };
        let zero_line = {
            let mut b = PathBuilder::new();
            b.move_to(5.0, 5.0);
            b.line_to(5.0, 5.0);
            b.build()
        };
        let closed_point = {
            let mut b = PathBuilder::new();
            b.move_to(5.0, 5.0);
            b.close();
            b.build()
        };

        for cap in CAPS {
            for join in JOINS {
                assert!(
                    stroke10(&lone_move, cap, join).is_empty(),
                    "lone move {cap:?}/{join:?}"
                );
            }
        }
        // A trailing lone move after a real contour adds nothing either.
        let trailing = {
            let mut b = PathBuilder::new();
            b.move_to(0.0, 0.0).line_to(20.0, 0.0).move_to(60.0, 60.0);
            b.build()
        };
        let stroked = stroke10(&trailing, StrokeCap::Round, StrokeJoin::Round);
        assert!(stroked.contains(Point::new(10.0, 0.0)));
        assert!(!stroked.contains(Point::new(60.0, 60.0)));

        for (name, path) in [("line", &zero_line), ("closed", &closed_point)] {
            for cap in CAPS {
                for join in JOINS {
                    let stroked = stroke10(path, cap, join);
                    let what = format!("zero-length {name} {cap:?}/{join:?}");
                    let (round_cap, square_cap) =
                        (cap == StrokeCap::Round, cap == StrokeCap::Square);
                    assert_eq!(stroked.is_empty(), cap == StrokeCap::Butt, "{what}");
                    assert_coverage(
                        &stroked,
                        &[
                            ((5.0, 5.0), round_cap || square_cap),
                            ((8.0, 5.0), round_cap || square_cap),
                            ((5.0, 2.0), round_cap || square_cap),
                            // Corner of the square, outside the radius-5 disc.
                            ((9.0, 9.0), square_cap),
                            ((1.0, 9.0), square_cap),
                            ((11.0, 5.0), false),
                            ((5.0, 11.0), false),
                        ],
                        &what,
                    );
                }
            }
        }
    }

    #[test]
    fn test_stroke_reversal_keeps_the_whole_line() {
        // A 180-degree turn used to offset the vertex by one normal only: the
        // doubled-back line stroked as a bow-tie and a degenerate closed
        // contour stroked to nothing.
        let doubled_back = {
            let mut b = PathBuilder::new();
            b.move_to(0.0, 0.0);
            b.line_to(10.0, 0.0);
            b.line_to(0.0, 0.0);
            b.build()
        };
        let closed_line = {
            let mut b = PathBuilder::new();
            b.move_to(0.0, 0.0);
            b.line_to(10.0, 0.0);
            b.close();
            b.build()
        };
        let flat_rect = {
            let mut b = PathBuilder::new();
            b.add_rect(&skia_rs_core::Rect::new(0.0, 0.0, 10.0, 0.0));
            b.build()
        };

        for (name, path) in [
            ("doubled back", &doubled_back),
            ("closed line", &closed_line),
            ("zero-height rect", &flat_rect),
        ] {
            for join in JOINS {
                let stroked = stroke10(path, StrokeCap::Butt, join);
                let what = format!("{name} {join:?}");
                let round = join == StrokeJoin::Round;
                assert_coverage(
                    &stroked,
                    &[
                        // The full 10 x 10 band around the line.
                        ((1.0, 0.0), true),
                        ((5.0, 0.0), true),
                        ((9.0, 0.0), true),
                        ((9.0, 4.0), true),
                        ((9.0, -4.0), true),
                        ((1.0, 4.0), true),
                        ((1.0, -4.0), true),
                        ((5.0, 7.0), false),
                        ((5.0, -7.0), false),
                        // Past the turn: only a round join wraps the tip.
                        ((12.0, 0.0), round),
                        ((14.0, 4.0), false),
                        ((16.0, 0.0), false),
                    ],
                    &what,
                );
            }
        }

        // The closed degenerate contour turns at both ends.
        for join in JOINS {
            let stroked = stroke10(&closed_line, StrokeCap::Butt, join);
            assert_eq!(
                stroked.contains(Point::new(-2.0, 0.0)),
                join == StrokeJoin::Round,
                "closed line start turn {join:?}"
            );
            assert!(!stroked.contains(Point::new(-6.0, 0.0)));
        }
    }
    use crate::FillType;
    use skia_rs_core::Rect;

    #[test]
    fn test_stroked_rect_is_frame_with_empty_middle() {
        // Stroking a rect and filling the result with the winding rule must
        // yield a frame: the band under the original edges is filled and the
        // interior (and exterior) is empty. Verified via contains().
        let mut b = PathBuilder::new();
        b.add_rect(&Rect::new(0.0, 0.0, 100.0, 100.0));
        let path = b.build();

        let params = StrokeParams::new(2.0); // half-width 1
        let mut stroked = stroke_to_fill(&path, &params).unwrap();
        stroked.set_fill_type(FillType::Winding);

        // A point on the stroked frame (near the left edge at x=0) is filled.
        assert!(
            stroked.contains(Point::new(0.0, 50.0)),
            "point on the stroked edge should be filled"
        );
        // The middle of the rect is empty (inner and outer rings cancel).
        assert!(
            !stroked.contains(Point::new(50.0, 50.0)),
            "the middle of a stroked rect must be empty, not a filled slab"
        );
        // A point well outside the outer ring is empty.
        assert!(
            !stroked.contains(Point::new(200.0, 200.0)),
            "outside the stroke must be empty"
        );
    }

    #[test]
    fn test_stroked_closed_triangle_is_frame() {
        // A closed triangle stroked then winding-filled must be hollow.
        let mut b = PathBuilder::new();
        b.move_to(0.0, 0.0);
        b.line_to(100.0, 0.0);
        b.line_to(50.0, 100.0);
        b.close();
        let path = b.build();

        let params = StrokeParams::new(4.0);
        let mut stroked = stroke_to_fill(&path, &params).unwrap();
        stroked.set_fill_type(FillType::Winding);

        // Centroid is well inside -> must be empty (frame, not filled slab).
        assert!(
            !stroked.contains(Point::new(50.0, 33.0)),
            "interior of stroked closed triangle must be empty"
        );
    }

    #[test]
    fn test_stroke_to_fill_line() {
        let mut builder = PathBuilder::new();
        builder.move_to(0.0, 0.0);
        builder.line_to(100.0, 0.0);
        let path = builder.build();

        let params = StrokeParams::new(10.0);
        let stroked = stroke_to_fill(&path, &params).unwrap();

        assert!(!stroked.is_empty());
    }

    #[test]
    fn test_stroke_to_fill_triangle() {
        let mut builder = PathBuilder::new();
        builder.move_to(0.0, 0.0);
        builder.line_to(100.0, 0.0);
        builder.line_to(50.0, 100.0);
        builder.close();
        let path = builder.build();

        let params = StrokeParams::new(5.0).with_join(StrokeJoin::Round);
        let stroked = stroke_to_fill(&path, &params).unwrap();

        assert!(!stroked.is_empty());
    }

    #[test]
    fn test_stroke_to_fill_multi_contour_mixed_closed_open() {
        // Path with two contours: first closed (triangle), second open (line).
        let mut builder = PathBuilder::new();
        builder.move_to(0.0, 0.0);
        builder.line_to(10.0, 0.0);
        builder.line_to(5.0, 10.0);
        builder.close();
        builder.move_to(20.0, 0.0);
        builder.line_to(30.0, 0.0);
        let path = builder.build();

        let params = StrokeParams::new(2.0);
        let result = stroke_to_fill(&path, &params);
        assert!(
            result.is_some(),
            "stroke_to_fill should succeed for valid input"
        );
        let stroked = result.unwrap();
        assert!(
            stroked.iter().count() > 0,
            "stroked path should not be empty"
        );
    }

    /// An L-shaped open polyline with one interior (join) vertex.
    fn elbow_path() -> Path {
        let mut builder = PathBuilder::new();
        builder.move_to(0.0, 0.0);
        builder.line_to(50.0, 0.0);
        builder.line_to(50.0, 50.0);
        builder.build()
    }

    #[test]
    fn test_stroke_to_fill_rejects_non_finite_width() {
        // An infinite half-width turns the round-join angles into NaN, which
        // used to request ~2^31 join segments.
        for width in [Scalar::INFINITY, Scalar::NAN] {
            let params = StrokeParams::new(width).with_join(StrokeJoin::Round);
            assert!(stroke_to_fill(&elbow_path(), &params).is_none());
        }
        let params = StrokeParams::new(2.0).with_miter_limit(Scalar::NAN);
        assert!(stroke_to_fill(&elbow_path(), &params).is_none());
    }

    #[test]
    fn test_stroke_to_fill_rejects_non_finite_path() {
        for bad in [Scalar::INFINITY, Scalar::NEG_INFINITY, Scalar::NAN] {
            let mut builder = PathBuilder::new();
            builder.move_to(0.0, 0.0);
            builder.line_to(bad, 0.0);
            builder.line_to(5.0, 5.0);
            let path = builder.build();
            for join in [StrokeJoin::Round, StrokeJoin::Miter, StrokeJoin::Bevel] {
                let params = StrokeParams::new(2.0).with_join(join);
                assert!(stroke_to_fill(&path, &params).is_none());
            }
        }
    }

    #[test]
    fn test_round_join_with_overflowing_segment_is_bounded() {
        // Finite endpoints whose difference overflows f32 give a NaN normal;
        // the round join must stay bounded and fall back to a bevel.
        let mut builder = PathBuilder::new();
        builder.move_to(-3e38, 0.0);
        builder.line_to(3e38, 0.0);
        builder.line_to(3e38, 10.0);
        let path = builder.build();
        let params = StrokeParams::new(2.0).with_join(StrokeJoin::Round);
        let stroked = stroke_to_fill(&path, &params).expect("finite input strokes");
        assert!(
            stroked.verb_count() < 64,
            "bounded join output, got {} verbs",
            stroked.verb_count()
        );
    }

    #[test]
    fn test_stroke_to_fill_bounded_matches_unbounded_within_the_limit() {
        let path = elbow_path();
        let params = StrokeParams::new(4.0).with_join(StrokeJoin::Round);
        let plain = stroke_to_fill(&path, &params).unwrap();
        let bounded = stroke_to_fill_bounded(&path, &params, 1.0, usize::MAX).unwrap();
        assert_eq!(plain.points(), bounded.points());
        // The outline of an accepted stroke fits the allowance it was
        // given, and the same allowance is enough again.
        let needed = plain.verb_count() + path.verb_count();
        let again = stroke_to_fill_bounded(&path, &params, 1.0, needed).unwrap();
        assert_eq!(again.points(), plain.points());
        assert!(again.verb_count() <= needed);
    }

    #[test]
    fn test_stroke_to_fill_bounded_refuses_before_doing_the_work() {
        // 100 000 segments with round joins: far more outline than the
        // allowance. The stroker must stop at the allowance, not build the
        // outline and count afterwards.
        let mut b = PathBuilder::new();
        b.move_to(0.0, 0.0);
        for i in 1..100_000 {
            let x = scalar_from_i32(i);
            b.line_to(x, if i % 2 == 0 { 0.0 } else { 5.0 });
        }
        let path = b.build();
        let params = StrokeParams::new(3.0).with_join(StrokeJoin::Round);
        for limit in [0, 1, 100, 10_000] {
            assert_eq!(
                stroke_to_fill_bounded(&path, &params, 1.0, limit),
                Err(StrokeError::LimitExceeded),
                "limit {limit}"
            );
        }
        // A curve that flattens past the allowance is refused while
        // flattening.
        let mut b = PathBuilder::new();
        b.move_to(0.0, 0.0).cubic_to(1e4, 3e4, -2e4, -1e4, 5e3, 0.0);
        assert_eq!(
            stroke_to_fill_bounded(&b.build(), &params, 1.0, 16),
            Err(StrokeError::LimitExceeded)
        );
        // What stroke_to_fill refuses is not a limit failure.
        assert_eq!(
            stroke_to_fill_bounded(&Path::new(), &params, 1.0, 10),
            Err(StrokeError::NothingToStroke)
        );
        assert_eq!(
            stroke_to_fill_bounded(&elbow_path(), &StrokeParams::new(0.0), 1.0, 10),
            Err(StrokeError::NothingToStroke)
        );
    }

    #[test]
    fn test_stroke_res_scale_keeps_curves_accurate_when_magnified() {
        // A circle of radius 1.5 stroked 0.04 wide, to be drawn at 50x. The
        // outline's vertices must stay within a fraction of a *device*
        // pixel of the true stroke edges (radius 1.5 +- 0.02); at scale 1
        // the same stroke is several device pixels off.
        let mut b = PathBuilder::new();
        b.add_circle(0.0, 0.0, 1.5);
        let circle = b.build();
        let params = StrokeParams::new(0.04).with_join(StrokeJoin::Round);
        let worst_device_error = |res_scale: Scalar| {
            let outline = stroke_to_fill_bounded(&circle, &params, res_scale, usize::MAX).unwrap();
            // Midpoints of the outline's edges that run along the stroke
            // edges are where a coarse polyline cuts inside the true curve.
            let pts = outline.points();
            pts.windows(2)
                .map(|w| Point::new(w[0].x.midpoint(w[1].x), w[0].y.midpoint(w[1].y)))
                .map(|m| {
                    let r = m.length();
                    (1.48 - r).max(r - 1.52).max(0.0) * 50.0
                })
                .fold(0.0, Scalar::max)
        };
        let coarse = worst_device_error(1.0);
        let fine = worst_device_error(50.0);
        assert!(coarse > 2.0, "scale-1 stroke error {coarse}px");
        assert!(fine < 0.5, "scale-50 stroke error {fine}px");
        // A bad scale is 1, and a tiny one is clamped, not divided by.
        for bad in [0.0, -3.0, Scalar::NAN, Scalar::INFINITY, 1e-30] {
            assert!(stroke_to_fill_bounded(&circle, &params, bad, usize::MAX).is_ok());
        }
    }

    #[test]
    fn test_culled_stroke_fills_the_same_area_inside_the_view() {
        // Curves and corners that cross, graze and miss a 60x60 view, with
        // wide miters and square caps reaching in from outside.
        let mut b = PathBuilder::new();
        b.move_to(-40.0, 30.0)
            .cubic_to(10.0, -80.0, 50.0, 140.0, 100.0, 30.0)
            .line_to(63.0, -3.0)
            .line_to(66.0, 70.0)
            .quad_to(30.0, 20.0, -6.0, 66.0);
        b.move_to(-30.0, -30.0).line_to(-9.0, -9.0);
        b.move_to(500.0, 500.0)
            .conic_to(900.0, 500.0, 900.0, 900.0, 0.7);
        b.close();
        let path = b.build();
        let view = Rect::new(0.0, 0.0, 60.0, 60.0);
        for (cap, join) in [
            (StrokeCap::Butt, StrokeJoin::Miter),
            (StrokeCap::Square, StrokeJoin::Bevel),
            (StrokeCap::Round, StrokeJoin::Round),
        ] {
            let params = StrokeParams::new(9.0)
                .with_cap(cap)
                .with_join(join)
                .with_miter_limit(10.0);
            let whole = stroke_to_fill(&path, &params).unwrap();
            let culled = stroke_to_fill_culled(&path, &params, 1.0, usize::MAX, &view).unwrap();
            assert!(culled.verb_count() < whole.verb_count(), "{cap:?} {join:?}");
            for iy in 0..120_u8 {
                for ix in 0..120_u8 {
                    let p = Point::new(
                        f32::from(ix).mul_add(0.5, 0.25),
                        f32::from(iy).mul_add(0.5, 0.25),
                    );
                    assert_eq!(
                        culled.contains(p),
                        whole.contains(p),
                        "{cap:?} {join:?} at {p:?}"
                    );
                }
            }
        }
    }

    #[test]
    fn test_culled_stroke_costs_what_is_visible() {
        // An arc a billion units across of which a 48x48 corner is seen,
        // and a million-unit dashed line: the outline is a few pieces, and
        // fits an allowance the whole stroke is far beyond.
        let view = Rect::new(0.0, 0.0, 48.0, 48.0);
        let params = StrokeParams::new(4.0).with_join(StrokeJoin::Round);
        let mut b = PathBuilder::new();
        b.move_to(-1.0e9, 20.0)
            .conic_to(0.0, -1.0e9, 1.0e9, 20.0, 0.5)
            .cubic_to(1.0e9, 1.0e9, -1.0e9, 1.0e9, -1.0e9, 20.0);
        let huge = b.build();
        let whole = stroke_to_fill(&huge, &params).unwrap();
        let culled = stroke_to_fill_culled(&huge, &params, 1.0, 100, &view).unwrap();
        assert!(whole.verb_count() > 1_000, "{}", whole.verb_count());
        assert!(culled.verb_count() < 100, "{}", culled.verb_count());
        assert_eq!(
            stroke_to_fill_bounded(&huge, &params, 1.0, 100),
            Err(StrokeError::LimitExceeded)
        );

        let mut b = PathBuilder::new();
        for dash in 0..50_000_u16 {
            let x = f32::from(dash).mul_add(20.0, -100.0);
            b.move_to(x, 24.0).line_to(x + 10.0, 24.5);
        }
        let dashes = b.build();
        let culled = stroke_to_fill_culled(&dashes, &params, 1.0, usize::MAX, &view).unwrap();
        // Only the dashes near the view are stroked.
        assert!(culled.verb_count() > 0);
        assert!(culled.verb_count() < 500, "{}", culled.verb_count());
        // Nothing in view: an empty outline, not an error.
        let far = Rect::new(-5000.0, -5000.0, -4000.0, -4000.0);
        let none = stroke_to_fill_culled(&dashes, &params, 1.0, usize::MAX, &far).unwrap();
        assert!(none.is_empty());
        // A view that is not finite culls nothing.
        let unbounded = Rect::new(0.0, 0.0, Scalar::INFINITY, 48.0);
        let all = stroke_to_fill_culled(&huge, &params, 1.0, usize::MAX, &unbounded).unwrap();
        assert_eq!(all.verb_count(), whole.verb_count());
    }

    #[test]
    fn test_stroke_params() {
        let params = StrokeParams::new(2.0)
            .with_cap(StrokeCap::Round)
            .with_join(StrokeJoin::Bevel)
            .with_miter_limit(10.0);

        #[allow(
            clippy::float_cmp,
            reason = "exact test assertion, values round-trip literals"
        )]
        {
            assert_eq!(params.width, 2.0);
        }
        assert_eq!(params.cap, StrokeCap::Round);
        assert_eq!(params.join, StrokeJoin::Bevel);
        #[allow(
            clippy::float_cmp,
            reason = "exact test assertion, values round-trip literals"
        )]
        {
            assert_eq!(params.miter_limit, 10.0);
        }
    }

    #[test]
    fn test_stroke_to_fill_round_join_generates_arc() {
        // Two perpendicular lines meeting at right angle.
        let mut builder = PathBuilder::new();
        builder.move_to(0.0, 0.0);
        builder.line_to(50.0, 0.0);
        builder.line_to(50.0, 50.0);
        let path = builder.build();

        let params = StrokeParams::new(10.0).with_join(StrokeJoin::Round);
        let result = stroke_to_fill(&path, &params);
        assert!(result.is_some());

        let stroked = result.unwrap();
        let count = stroked.iter().count();
        // Round join should produce more verbs than a straight-line join.
        // For 90-degree turn with default segment count, expect at least 8+ extra verbs
        // beyond the basic 5-6 a miter would emit.
        assert!(
            count > 10,
            "Round join should generate arc segments, got {count} verbs"
        );
    }

    /// Distance from `p` to the segment `a -> b`.
    fn distance_to_segment(p: Point, a: Point, b: Point) -> Scalar {
        let (dx, dy) = (b.x - a.x, b.y - a.y);
        let len_sq = dx.mul_add(dx, dy * dy);
        let t = if len_sq > 0.0 {
            ((p.x - a.x).mul_add(dx, (p.y - a.y) * dy) / len_sq).clamp(0.0, 1.0)
        } else {
            0.0
        };
        p.distance(&Point::new(t.mul_add(dx, a.x), t.mul_add(dy, a.y)))
    }

    #[test]
    fn test_stroke_wider_than_the_shape_is_solid() {
        // Half-width 10 around a 4x4 rect, a 10x10 rect (half-width 6) and a
        // radius-5 circle: the middle is covered, not a hole.
        for join in JOINS {
            let mut b = PathBuilder::new();
            b.add_rect(&skia_rs_core::Rect::new(48.0, 48.0, 52.0, 52.0));
            let stroked =
                stroke_to_fill(&b.build(), &StrokeParams::new(20.0).with_join(join)).unwrap();
            for probe in [(50.0, 50.0), (44.0, 50.0), (40.0, 50.0), (50.0, 59.0)] {
                assert!(
                    stroked.contains(Point::new(probe.0, probe.1)),
                    "rect {join:?} at {probe:?}"
                );
            }
            assert!(!stroked.contains(Point::new(30.0, 50.0)), "{join:?}");

            let mut b = PathBuilder::new();
            b.add_rect(&skia_rs_core::Rect::new(45.0, 45.0, 55.0, 55.0));
            let stroked =
                stroke_to_fill(&b.build(), &StrokeParams::new(12.0).with_join(join)).unwrap();
            assert!(stroked.contains(Point::new(50.0, 50.0)), "{join:?}");

            let mut b = PathBuilder::new();
            b.add_circle(50.0, 50.0, 5.0);
            let stroked =
                stroke_to_fill(&b.build(), &StrokeParams::new(20.0).with_join(join)).unwrap();
            for probe in [(50.0, 50.0), (42.0, 50.0), (38.0, 50.0), (50.0, 63.0)] {
                assert!(
                    stroked.contains(Point::new(probe.0, probe.1)),
                    "circle {join:?} at {probe:?}"
                );
            }
            assert!(!stroked.contains(Point::new(50.0, 67.0)), "{join:?}");
        }
    }

    /// With round joins and caps the stroke is exactly the set of points
    /// within half the width of the path, for open, closed, concave and
    /// self-crossing polylines at widths from thin to several times the
    /// shape.
    #[test]
    fn test_round_stroke_is_the_distance_set() {
        let mut state = 0x2545_F491_4F6C_DD1Du64;
        let mut next = |bound: u16| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            Scalar::from(u16::try_from(state % u64::from(bound)).unwrap())
        };
        for round in 0..120 {
            let closed = round % 2 == 0;
            let count = 2 + usize::from(u8::try_from(round % 6).unwrap());
            let pts: Vec<Point> = (0..count)
                .map(|_| Point::new(20.0 + next(40), 20.0 + next(40)))
                .collect();
            let half_width = [0.6, 2.0, 7.0, 25.0, 60.0][round % 5];

            let mut b = PathBuilder::new();
            b.add_polygon(&pts, closed);
            let params = StrokeParams::new(half_width * 2.0)
                .with_cap(StrokeCap::Round)
                .with_join(StrokeJoin::Round);
            let stroked = stroke_to_fill(&b.build(), &params).unwrap();

            let segments = if closed { count } else { count - 1 };
            for y in (-50..130).step_by(3) {
                for x in (-50..130).step_by(3) {
                    let p = Point::new(
                        Scalar::from(i16::try_from(x).unwrap()) + 0.37,
                        Scalar::from(i16::try_from(y).unwrap()) + 0.41,
                    );
                    let distance = (0..segments)
                        .map(|i| distance_to_segment(p, pts[i], pts[(i + 1) % count]))
                        .fold(Scalar::INFINITY, Scalar::min);
                    if distance < half_width - 0.25 {
                        assert!(stroked.contains(p), "round {round}: {p:?} must be inside");
                    } else if distance > half_width + 0.25 {
                        assert!(!stroked.contains(p), "round {round}: {p:?} must be outside");
                    }
                }
            }
        }
    }
}
