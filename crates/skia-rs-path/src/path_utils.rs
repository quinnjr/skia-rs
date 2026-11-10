//! Path utility functions.
//!
//! This module provides utility functions for path manipulation,
//! including stroke-to-fill conversion.

use crate::flatten::{flatten_conic_adaptive, flatten_cubic_adaptive, flatten_quad_adaptive};
use crate::{Path, PathBuilder, PathElement};
use skia_rs_core::cast::{ceil_to_i32, scalar_from_i32};
use skia_rs_core::{Point, Scalar};

/// Tolerance for flattening curves to polylines before stroking.
const STROKE_FLATTEN_TOLERANCE: Scalar = 0.25;

/// Upper bound on the number of line segments used for one round join.
const MAX_ROUND_JOIN_SEGMENTS: i32 = 16;

/// Stroke cap style for stroke-to-fill conversion.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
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
    if path.is_empty() || params.width <= 0.0 {
        return None;
    }
    // Non-finite geometry cannot be offset: the segment normals degenerate to
    // NaN and every derived quantity (join angles, segment counts) with them.
    if !params.width.is_finite() || params.miter_limit.is_nan() {
        return None;
    }
    if !path.points().iter().all(Point::is_finite) {
        return None;
    }

    let half_width = params.width / 2.0;
    let mut builder = PathBuilder::new();

    // Collect path elements into contours, tracking closed state per contour
    let mut contours: Vec<(Vec<Point>, bool)> = Vec::new();
    let mut current_contour: Vec<Point> = Vec::new();
    let mut current_closed = false;

    for element in path {
        match element {
            PathElement::Move(p) => {
                if !current_contour.is_empty() {
                    contours.push((std::mem::take(&mut current_contour), current_closed));
                }
                current_contour.push(p);
                current_closed = false;
            }
            PathElement::Line(p) => {
                current_contour.push(p);
            }
            PathElement::Quad(ctrl, end) => {
                // Flatten quadratic to lines with error-driven subdivision.
                if let Some(&start) = current_contour.last() {
                    flatten_quad_adaptive(
                        &mut current_contour,
                        start,
                        ctrl,
                        end,
                        STROKE_FLATTEN_TOLERANCE,
                    );
                }
            }
            PathElement::Cubic(ctrl1, ctrl2, end) => {
                // Flatten cubic to lines with error-driven subdivision.
                if let Some(&start) = current_contour.last() {
                    flatten_cubic_adaptive(
                        &mut current_contour,
                        start,
                        ctrl1,
                        ctrl2,
                        end,
                        STROKE_FLATTEN_TOLERANCE,
                    );
                }
            }
            PathElement::Conic(ctrl, end, weight) => {
                // Flatten conic via its exact rational form (not a broken
                // single-quad approximation), with error-driven subdivision.
                if let Some(&start) = current_contour.last() {
                    flatten_conic_adaptive(
                        &mut current_contour,
                        start,
                        ctrl,
                        end,
                        weight,
                        STROKE_FLATTEN_TOLERANCE,
                    );
                }
            }
            PathElement::Close => {
                current_closed = true;
            }
        }
    }

    if !current_contour.is_empty() {
        contours.push((current_contour, current_closed));
    }

    // Process each contour using its own closed state
    for (contour, is_closed) in &contours {
        stroke_contour(&mut builder, contour, *is_closed, half_width, params);
    }

    Some(builder.build())
}

/// Unit normal (left of travel direction) of the segment `a -> b`.
#[inline]
fn seg_normal(a: Point, b: Point) -> Point {
    let dx = b.x - a.x;
    let dy = b.y - a.y;
    let len = dx.hypot(dy);
    if len > 0.0 {
        Point::new(-dy / len, dx / len)
    } else {
        Point::new(0.0, 1.0)
    }
}

/// Append a bevel join at `vertex`: the incoming-normal offset followed by the
/// outgoing-normal offset, on both the `left` and `right` rings.
fn push_bevel(
    left: &mut Vec<Point>,
    right: &mut Vec<Point>,
    vertex: Point,
    n1: Point,
    n2: Point,
    half_width: Scalar,
) {
    left.push(Point::new(
        n1.x.mul_add(half_width, vertex.x),
        n1.y.mul_add(half_width, vertex.y),
    ));
    left.push(Point::new(
        n2.x.mul_add(half_width, vertex.x),
        n2.y.mul_add(half_width, vertex.y),
    ));
    right.push(Point::new(
        n1.x.mul_add(-half_width, vertex.x),
        n1.y.mul_add(-half_width, vertex.y),
    ));
    right.push(Point::new(
        n2.x.mul_add(-half_width, vertex.x),
        n2.y.mul_add(-half_width, vertex.y),
    ));
}

/// Append the offset points for the join at `vertex` between incoming normal
/// `n1` and outgoing normal `n2` to the `left` (+normal) and `right` (-normal)
/// offset rings.
fn add_join(
    left: &mut Vec<Point>,
    right: &mut Vec<Point>,
    vertex: Point,
    n1: Point,
    n2: Point,
    half_width: Scalar,
    params: &StrokeParams,
) {
    match params.join {
        StrokeJoin::Miter => {
            let avg = Point::new(n1.x + n2.x, n1.y + n2.y);
            let avg_len = avg.length();
            // `avg_len` is `2 * cos(turn / 2)`, so the miter length ratio is
            // `2 / avg_len`. Nearly opposite normals (a 180-degree turn) have
            // no miter point at all; like any miter past the limit they fall
            // back to a bevel, which squares the stroke off around the tip.
            // (Offsetting such a vertex by one normal only would collapse the
            // outline: a doubled-back line would stroke to nothing.)
            if avg_len > 0.001 {
                let miter_len = 2.0 / avg_len;
                if miter_len <= params.miter_limit {
                    let scale = half_width / avg_len * miter_len;
                    left.push(Point::new(
                        avg.x.mul_add(scale, vertex.x),
                        avg.y.mul_add(scale, vertex.y),
                    ));
                    right.push(Point::new(
                        avg.x.mul_add(-scale, vertex.x),
                        avg.y.mul_add(-scale, vertex.y),
                    ));
                    return;
                }
            }
            push_bevel(left, right, vertex, n1, n2, half_width);
        }
        StrokeJoin::Bevel => {
            push_bevel(left, right, vertex, n1, n2, half_width);
        }
        StrokeJoin::Round => {
            let start_angle = (n1.y * half_width).atan2(n1.x * half_width);
            let end_angle = (n2.y * half_width).atan2(n2.x * half_width);
            let mut delta = end_angle - start_angle;
            if delta > std::f32::consts::PI {
                delta -= std::f32::consts::TAU;
            } else if delta < -std::f32::consts::PI {
                delta += std::f32::consts::TAU;
            }
            // At a 180-degree turn the two rings sweep opposite half-circles
            // around the tip, which together cap it with a full disc.
            // The turn between two unit normals is at most pi, so 4 segments
            // always suffice. A non-finite `delta` (normals that overflowed)
            // must not reach `ceil_to_i32`, which saturates NaN to `i32::MAX`.
            if !delta.is_finite() {
                push_bevel(left, right, vertex, n1, n2, half_width);
                return;
            }
            let n_segs = ceil_to_i32(delta.abs() / std::f32::consts::FRAC_PI_4)
                .clamp(4, MAX_ROUND_JOIN_SEGMENTS);
            for k in 0..=n_segs {
                let t = scalar_from_i32(k) / scalar_from_i32(n_segs);
                let a = delta.mul_add(t, start_angle);
                left.push(Point::new(
                    a.cos().mul_add(half_width, vertex.x),
                    a.sin().mul_add(half_width, vertex.y),
                ));
                right.push(Point::new(
                    a.cos().mul_add(-half_width, vertex.x),
                    a.sin().mul_add(-half_width, vertex.y),
                ));
            }
        }
    }
}

/// Emit an offset ring as a closed contour, optionally reversed.
fn emit_ring(builder: &mut PathBuilder, ring: &[Point], reversed: bool) {
    if ring.is_empty() {
        return;
    }
    if reversed {
        let last = ring.len() - 1;
        builder.move_to(ring[last].x, ring[last].y);
        for p in ring[..last].iter().rev() {
            builder.line_to(p.x, p.y);
        }
    } else {
        builder.move_to(ring[0].x, ring[0].y);
        for p in &ring[1..] {
            builder.line_to(p.x, p.y);
        }
    }
    builder.close();
}

fn stroke_contour(
    builder: &mut PathBuilder,
    points: &[Point],
    is_closed: bool,
    half_width: Scalar,
    params: &StrokeParams,
) {
    // Drop consecutive duplicate points so segments are well-defined.
    let mut pts: Vec<Point> = Vec::with_capacity(points.len());
    for &p in points {
        if pts.last().is_none_or(|q: &Point| *q != p) {
            pts.push(p);
        }
    }
    // For closed contours, a trailing point equal to the start is redundant.
    if is_closed && pts.len() >= 2 && pts.first() == pts.last() {
        pts.pop();
    }

    if is_closed {
        stroke_closed(builder, &pts, half_width, params);
    } else {
        stroke_open(builder, &pts, half_width, params);
    }
}

/// Stroke a closed contour: strokes every segment including the closing edge,
/// joins at every vertex (including the start/end vertex), and emits the outer
/// ring forward and the inner ring reversed so winding cancels and the result
/// renders as a frame. Mirrors `SkPathStroker::close` + `reversePathTo`.
fn stroke_closed(
    builder: &mut PathBuilder,
    pts: &[Point],
    half_width: Scalar,
    params: &StrokeParams,
) {
    let n = pts.len();
    if n < 2 {
        // Zero-length closed contour: round/square caps still paint a dot,
        // as for an open one.
        if n == 1 {
            emit_cap_dot(builder, pts[0], half_width, params.cap);
        }
        return;
    }

    // Segment normals, including the closing segment pts[n-1] -> pts[0].
    let normals: Vec<Point> = (0..n)
        .map(|i| seg_normal(pts[i], pts[(i + 1) % n]))
        .collect();

    let mut left: Vec<Point> = Vec::with_capacity(n);
    let mut right: Vec<Point> = Vec::with_capacity(n);

    for i in 0..n {
        let n1 = normals[(i + n - 1) % n]; // incoming segment normal
        let n2 = normals[i]; // outgoing segment normal
        add_join(&mut left, &mut right, pts[i], n1, n2, half_width, params);
    }

    // Outer ring forward, inner ring reversed => opposite winding => frame.
    emit_ring(builder, &left, false);
    emit_ring(builder, &right, true);
}

/// Stroke an open contour into a single filled outline with end caps.
fn stroke_open(
    builder: &mut PathBuilder,
    pts: &[Point],
    half_width: Scalar,
    params: &StrokeParams,
) {
    let n = pts.len();
    if n < 2 {
        // Zero-length contour: round/square caps still paint a dot.
        if n == 1 {
            emit_cap_dot(builder, pts[0], half_width, params.cap);
        }
        return;
    }

    let normals: Vec<Point> = (0..n - 1).map(|i| seg_normal(pts[i], pts[i + 1])).collect();

    let mut left: Vec<Point> = Vec::with_capacity(n);
    let mut right: Vec<Point> = Vec::with_capacity(n);

    // First point.
    let first_normal = normals[0];
    left.push(Point::new(
        first_normal.x.mul_add(half_width, pts[0].x),
        first_normal.y.mul_add(half_width, pts[0].y),
    ));
    right.push(Point::new(
        first_normal.x.mul_add(-half_width, pts[0].x),
        first_normal.y.mul_add(-half_width, pts[0].y),
    ));

    for i in 1..n - 1 {
        add_join(
            &mut left,
            &mut right,
            pts[i],
            normals[i - 1],
            normals[i],
            half_width,
            params,
        );
    }

    // Last point.
    let last_normal = normals[normals.len() - 1];
    left.push(Point::new(
        last_normal.x.mul_add(half_width, pts[n - 1].x),
        last_normal.y.mul_add(half_width, pts[n - 1].y),
    ));
    right.push(Point::new(
        last_normal.x.mul_add(-half_width, pts[n - 1].x),
        last_normal.y.mul_add(-half_width, pts[n - 1].y),
    ));

    // One simple loop: start cap from the right side round the back to the
    // left side, the left ring forward, the end cap from the left side round
    // the front to the right side, then the right ring back to the start.
    builder.move_to(right[0].x, right[0].y);
    add_cap(builder, pts[0], normals[0], half_width, params.cap, true);
    for p in &left {
        builder.line_to(p.x, p.y);
    }
    add_cap(
        builder,
        pts[n - 1],
        last_normal,
        half_width,
        params.cap,
        false,
    );
    for p in right.iter().rev() {
        builder.line_to(p.x, p.y);
    }
    builder.close();
}

/// Emit a cap-shaped dot for a zero-length contour (Round -> disc, Square ->
/// square, Butt -> nothing), matching Skia's zero-length-segment handling.
fn emit_cap_dot(builder: &mut PathBuilder, center: Point, half_width: Scalar, cap: StrokeCap) {
    match cap {
        StrokeCap::Butt => {}
        StrokeCap::Square => {
            builder.move_to(center.x - half_width, center.y - half_width);
            builder.line_to(center.x + half_width, center.y - half_width);
            builder.line_to(center.x + half_width, center.y + half_width);
            builder.line_to(center.x - half_width, center.y + half_width);
            builder.close();
        }
        StrokeCap::Round => {
            let steps: i32 = 16;
            builder.move_to(center.x + half_width, center.y);
            for i in 1..steps {
                let a = (scalar_from_i32(i) / scalar_from_i32(steps)) * std::f32::consts::TAU;
                builder.line_to(
                    a.cos().mul_add(half_width, center.x),
                    a.sin().mul_add(half_width, center.y),
                );
            }
            builder.close();
        }
    }
}

/// Emit the cap at one end of an open contour.
///
/// `normal` is the left-hand unit normal of the end's segment. The points run
/// from the side the outline arrives on to the side it leaves from: right to
/// left around the back for the start cap, left to right around the front for
/// the end cap. The caller supplies the two offset corners themselves.
fn add_cap(
    builder: &mut PathBuilder,
    center: Point,
    normal: Point,
    half_width: Scalar,
    cap: StrokeCap,
    is_start: bool,
) {
    // Side the outline arrives on: the right ring (-normal) at the start,
    // the left ring (+normal) at the end.
    let from = if is_start {
        Point::new(-normal.x, -normal.y)
    } else {
        normal
    };
    match cap {
        StrokeCap::Butt => {
            // No extension
        }
        StrokeCap::Square => {
            // Extend by half_width away from the segment: backwards at the
            // start, forwards at the end.
            let dir = if is_start {
                Point::new(-normal.y, normal.x)
            } else {
                Point::new(normal.y, -normal.x)
            };
            let ext = Point::new(dir.x * half_width, dir.y * half_width);
            builder.line_to(
                from.x.mul_add(half_width, center.x) + ext.x,
                from.y.mul_add(half_width, center.y) + ext.y,
            );
            builder.line_to(
                from.x.mul_add(-half_width, center.x) + ext.x,
                from.y.mul_add(-half_width, center.y) + ext.y,
            );
        }
        StrokeCap::Round => {
            // Approximate the semicircle with line segments. Sweeping the
            // arrival normal by -pi passes through the outward direction at
            // both ends (backwards at the start, forwards at the end).
            let steps: i32 = 8;
            let start_angle = from.y.atan2(from.x);

            for i in 0..=steps {
                let t = scalar_from_i32(i) / scalar_from_i32(steps);
                let angle = t.mul_add(-std::f32::consts::PI, start_angle);
                let x = angle.cos().mul_add(half_width, center.x);
                let y = angle.sin().mul_add(half_width, center.y);
                builder.line_to(x, y);
            }
        }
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
        // A lone move, a zero-length line, and a closed point all stroke as a
        // dot shaped by the cap (nothing for butt), whatever the join.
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

        for (name, path) in [
            ("move", &lone_move),
            ("line", &zero_line),
            ("closed", &closed_point),
        ] {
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
}
