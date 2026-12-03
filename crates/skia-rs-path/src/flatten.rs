//! Adaptive curve flattening utilities.
//!
//! Convert Bezier curves (quadratic, cubic, conic) into polylines with
//! adaptive tolerance based on chord-midpoint deviation. Used by `PathMeasure`,
//! `DashEffect`, `stroke_to_fill`, and boolean ops.

#![allow(
    clippy::suboptimal_flops,
    reason = "faithful port of Skia's fma-free reference arithmetic; mul_add's fused rounding diverges from Skia"
)]
#![allow(
    clippy::manual_midpoint,
    reason = "hot flattening/tessellation loops port Skia's SkScalarAve, (a + b) * 0.5, which stays in f32; f32::midpoint widens to f64 and gives the same result unless a + b overflows f32 (|coords| > ~1.7e38)"
)]

use skia_rs_core::{Point, Rect, Scalar};

const MAX_SUBDIVISION_DEPTH: u32 = 12;

/// `tolerance²`, floored at the smallest normal `f32`.
///
/// Callers scale the tolerance with the path (boolean ops, `contains`), so a
/// tiny path asks for a tolerance whose square underflows to zero; no
/// deviation is then `< 0`, not even a straight curve's, and every curve would
/// subdivide to [`MAX_SUBDIVISION_DEPTH`]. With the floor a curve stops once
/// its squared deviation underflows too, i.e. once it is flat to within `f32`
/// precision.
#[inline]
fn squared_tolerance(tolerance: Scalar) -> Scalar {
    (tolerance * tolerance).max(Scalar::MIN_POSITIVE)
}

/// Flatten a quadratic Bezier curve into line segments with given tolerance.
///
/// Appends points (excluding `start`) to the output vec. Subdivides until
/// the chord-midpoint deviation is below the tolerance.
pub fn flatten_quad_adaptive(
    output: &mut Vec<Point>,
    start: Point,
    ctrl: Point,
    end: Point,
    tolerance: Scalar,
) {
    flatten_quad_recursive(output, start, ctrl, end, tolerance, 0);
}

fn flatten_quad_recursive(
    output: &mut Vec<Point>,
    start: Point,
    ctrl: Point,
    end: Point,
    tolerance: Scalar,
    depth: u32,
) {
    let chord_mid = Point::new(f32::midpoint(start.x, end.x), f32::midpoint(start.y, end.y));
    let dx = ctrl.x - chord_mid.x;
    let dy = ctrl.y - chord_mid.y;
    let dev_sq = dy.mul_add(dy, dx * dx);
    let tol_sq = squared_tolerance(tolerance);

    if depth >= MAX_SUBDIVISION_DEPTH || dev_sq < tol_sq * 4.0 {
        output.push(end);
        return;
    }

    let m1 = Point::new(
        f32::midpoint(start.x, ctrl.x),
        f32::midpoint(start.y, ctrl.y),
    );
    let m2 = Point::new(f32::midpoint(ctrl.x, end.x), f32::midpoint(ctrl.y, end.y));
    let m12 = Point::new(f32::midpoint(m1.x, m2.x), f32::midpoint(m1.y, m2.y));

    flatten_quad_recursive(output, start, m1, m12, tolerance, depth + 1);
    flatten_quad_recursive(output, m12, m2, end, tolerance, depth + 1);
}

/// Flatten a cubic Bezier curve into line segments with given tolerance.
///
/// Appends points (excluding `start`) to the output vec.
pub fn flatten_cubic_adaptive(
    output: &mut Vec<Point>,
    start: Point,
    ctrl1: Point,
    ctrl2: Point,
    end: Point,
    tolerance: Scalar,
) {
    flatten_cubic_recursive(output, start, ctrl1, ctrl2, end, tolerance, 0);
}

fn flatten_cubic_recursive(
    output: &mut Vec<Point>,
    start: Point,
    ctrl1: Point,
    ctrl2: Point,
    end: Point,
    tolerance: Scalar,
    depth: u32,
) {
    let dx = end.x - start.x;
    let dy = end.y - start.y;
    let chord_len_sq = dx.mul_add(dx, dy * dy);

    let dev_of = |c: Point| -> Scalar {
        if chord_len_sq > 1e-9 {
            // Distance to the chord *segment*, not the infinite chord line:
            // a control point collinear with the chord but beyond an endpoint
            // makes the curve overshoot, which a line-distance test reports
            // as perfectly flat.
            let t =
                ((c.x - start.x).mul_add(dx, (c.y - start.y) * dy) / chord_len_sq).clamp(0.0, 1.0);
            let proj_x = t.mul_add(dx, start.x);
            let proj_y = t.mul_add(dy, start.y);
            let pdx = c.x - proj_x;
            let pdy = c.y - proj_y;
            pdx.mul_add(pdx, pdy * pdy)
        } else {
            let pdx = c.x - start.x;
            let pdy = c.y - start.y;
            pdx.mul_add(pdx, pdy * pdy)
        }
    };

    let max_dev = dev_of(ctrl1).max(dev_of(ctrl2));
    let tol_sq = squared_tolerance(tolerance);

    if depth >= MAX_SUBDIVISION_DEPTH || max_dev < tol_sq {
        output.push(end);
        return;
    }

    let m1 = Point::new(
        f32::midpoint(start.x, ctrl1.x),
        f32::midpoint(start.y, ctrl1.y),
    );
    let m2 = Point::new(
        f32::midpoint(ctrl1.x, ctrl2.x),
        f32::midpoint(ctrl1.y, ctrl2.y),
    );
    let m3 = Point::new(f32::midpoint(ctrl2.x, end.x), f32::midpoint(ctrl2.y, end.y));
    let m12 = Point::new(f32::midpoint(m1.x, m2.x), f32::midpoint(m1.y, m2.y));
    let m23 = Point::new(f32::midpoint(m2.x, m3.x), f32::midpoint(m2.y, m3.y));
    let mid = Point::new(f32::midpoint(m12.x, m23.x), f32::midpoint(m12.y, m23.y));

    flatten_cubic_recursive(output, start, m1, m12, mid, tolerance, depth + 1);
    flatten_cubic_recursive(output, mid, m23, m3, end, tolerance, depth + 1);
}

/// Flatten a conic (rational quadratic Bezier) into line segments.
///
/// Uses the rational form:
/// B(t) = (start*(1-t)² + 2*ctrl*w*t*(1-t) + end*t²) /
///        ((1-t)² + 2*w*t*(1-t) + t²)
pub fn flatten_conic_adaptive(
    output: &mut Vec<Point>,
    start: Point,
    ctrl: Point,
    end: Point,
    weight: Scalar,
    tolerance: Scalar,
) {
    // A conic is only defined for a finite, positive weight. The rest is
    // handled like `SkPathBuilder::conicTo` (and `PathBuilder::conic_to`):
    // `w <= 0` or NaN degrades to the chord (a non-positive weight puts a
    // pole on the curve: the rational denominator reaches zero inside
    // `0..1`), and an infinite weight to the curve's limit, the control
    // polygon.
    if weight.is_nan() || weight <= 0.0 {
        output.push(end);
        return;
    }
    if weight.is_infinite() {
        output.push(ctrl);
        output.push(end);
        return;
    }
    flatten_conic_recursive(output, start, ctrl, end, weight, 0.0, 1.0, tolerance, 0);
}

/// Evaluate a conic (rational quadratic Bezier) at `t`.
///
/// The endpoints are returned exactly for `t <= 0` / `t >= 1`, and the
/// rational form is evaluated in `f64`: with an `f32` weight near the top of
/// its range the intermediate products overflow `f32` to infinity and the
/// quotient to NaN, although the point itself (a weighted average of the
/// control points for any positive weight) is always representable.
#[allow(
    clippy::cast_possible_truncation,
    reason = "the f64 result is a weighted average of f32 control points, so narrowing back to Scalar (f32) cannot overflow; f64 is only used to keep the intermediates finite"
)]
pub(crate) fn eval_conic(start: Point, ctrl: Point, end: Point, w: Scalar, t: Scalar) -> Point {
    if t <= 0.0 {
        return start;
    }
    if t >= 1.0 {
        return end;
    }
    let t = f64::from(t);
    let mt = 1.0 - t;
    let b0 = mt * mt;
    let b1 = 2.0 * f64::from(w) * t * mt;
    let b2 = t * t;
    let denom = b0 + b1 + b2;
    let axis = |s: Scalar, c: Scalar, e: Scalar| -> Scalar {
        (b0.mul_add(f64::from(s), b1.mul_add(f64::from(c), b2 * f64::from(e))) / denom) as Scalar
    };
    Point::new(axis(start.x, ctrl.x, end.x), axis(start.y, ctrl.y, end.y))
}

#[allow(
    clippy::too_many_arguments,
    reason = "faithful port of the recursive conic flattening subdivision helper's parameter list (endpoints, weight, t-range, tolerance, depth)"
)]
fn flatten_conic_recursive(
    output: &mut Vec<Point>,
    start: Point,
    ctrl: Point,
    end: Point,
    weight: Scalar,
    t0: Scalar,
    t1: Scalar,
    tolerance: Scalar,
    depth: u32,
) {
    let p0 = eval_conic(start, ctrl, end, weight, t0);
    let p1 = eval_conic(start, ctrl, end, weight, t1);
    let tm = f32::midpoint(t0, t1);
    let pm = eval_conic(start, ctrl, end, weight, tm);
    let chord_mid = Point::new(f32::midpoint(p0.x, p1.x), f32::midpoint(p0.y, p1.y));
    let dx = pm.x - chord_mid.x;
    let dy = pm.y - chord_mid.y;
    let dev_sq = dy.mul_add(dy, dx * dx);
    let tol_sq = squared_tolerance(tolerance);

    if depth >= MAX_SUBDIVISION_DEPTH || dev_sq < tol_sq {
        output.push(p1);
        return;
    }

    flatten_conic_recursive(
        output,
        start,
        ctrl,
        end,
        weight,
        t0,
        tm,
        tolerance,
        depth + 1,
    );
    flatten_conic_recursive(
        output,
        start,
        ctrl,
        end,
        weight,
        tm,
        t1,
        tolerance,
        depth + 1,
    );
}

// =============================================================================
// Culled flattening
// =============================================================================

/// True when every point lies on one side of `visible`: all at or left of its
/// left edge, at or right of its right edge, at or above its top, or at or
/// below its bottom. A NaN coordinate never counts as outside.
fn all_on_one_side(points: &[Point], visible: &Rect) -> bool {
    points.iter().all(|p| p.x <= visible.left)
        || points.iter().all(|p| p.x >= visible.right)
        || points.iter().all(|p| p.y <= visible.top)
        || points.iter().all(|p| p.y >= visible.bottom)
}

/// [`flatten_quad_adaptive`], except that a part of the curve whose control
/// polygon lies wholly on one side of `visible` (left, right, above or
/// below) is not subdivided: it is replaced by its chord.
///
/// The part of the curve that can reach `visible` gets exactly the points
/// [`flatten_quad_adaptive`] produces, and a culled chord stays on the same
/// side of `visible` as the curve it replaces, with the same end points, so
/// filling or stroking the result is unchanged inside `visible`. The work
/// is bounded by what is visible rather than by the size of the curve: a
/// huge curve of which only a small part (or nothing) is in view costs a
/// few points instead of the full subdivision.
pub fn flatten_quad_adaptive_culled(
    output: &mut Vec<Point>,
    start: Point,
    ctrl: Point,
    end: Point,
    tolerance: Scalar,
    visible: &Rect,
) {
    flatten_quad_culled(output, start, ctrl, end, tolerance, visible, 0);
}

fn flatten_quad_culled(
    output: &mut Vec<Point>,
    start: Point,
    ctrl: Point,
    end: Point,
    tolerance: Scalar,
    visible: &Rect,
    depth: u32,
) {
    let chord_mid = Point::new(f32::midpoint(start.x, end.x), f32::midpoint(start.y, end.y));
    let dx = ctrl.x - chord_mid.x;
    let dy = ctrl.y - chord_mid.y;
    let dev_sq = dx.mul_add(dx, dy * dy);
    let tol_sq = squared_tolerance(tolerance);

    if depth >= MAX_SUBDIVISION_DEPTH
        || dev_sq < tol_sq * 4.0
        || all_on_one_side(&[start, ctrl, end], visible)
    {
        output.push(end);
        return;
    }

    let m1 = Point::new(
        f32::midpoint(start.x, ctrl.x),
        f32::midpoint(start.y, ctrl.y),
    );
    let m2 = Point::new(f32::midpoint(ctrl.x, end.x), f32::midpoint(ctrl.y, end.y));
    let m12 = Point::new(f32::midpoint(m1.x, m2.x), f32::midpoint(m1.y, m2.y));

    flatten_quad_culled(output, start, m1, m12, tolerance, visible, depth + 1);
    flatten_quad_culled(output, m12, m2, end, tolerance, visible, depth + 1);
}

/// [`flatten_cubic_adaptive`] with the culling of
/// [`flatten_quad_adaptive_culled`]: parts of the curve whose control
/// polygon lies wholly on one side of `visible` become their chord.
pub fn flatten_cubic_adaptive_culled(
    output: &mut Vec<Point>,
    start: Point,
    ctrl1: Point,
    ctrl2: Point,
    end: Point,
    tolerance: Scalar,
    visible: &Rect,
) {
    flatten_cubic_culled(output, start, ctrl1, ctrl2, end, tolerance, visible, 0);
}

#[allow(
    clippy::too_many_arguments,
    reason = "the recursive helper carries the four control points, the tolerance, the cull rect and the depth"
)]
fn flatten_cubic_culled(
    output: &mut Vec<Point>,
    start: Point,
    ctrl1: Point,
    ctrl2: Point,
    end: Point,
    tolerance: Scalar,
    visible: &Rect,
    depth: u32,
) {
    let dx = end.x - start.x;
    let dy = end.y - start.y;
    let chord_len_sq = dx.mul_add(dx, dy * dy);

    // Identical to the flatness test of `flatten_cubic_recursive`.
    let dev_of = |c: Point| -> Scalar {
        if chord_len_sq > 1e-9 {
            let t =
                ((c.x - start.x).mul_add(dx, (c.y - start.y) * dy) / chord_len_sq).clamp(0.0, 1.0);
            let proj_x = t.mul_add(dx, start.x);
            let proj_y = t.mul_add(dy, start.y);
            let pdx = c.x - proj_x;
            let pdy = c.y - proj_y;
            pdx.mul_add(pdx, pdy * pdy)
        } else {
            let pdx = c.x - start.x;
            let pdy = c.y - start.y;
            pdx.mul_add(pdx, pdy * pdy)
        }
    };

    let max_dev = dev_of(ctrl1).max(dev_of(ctrl2));
    let tol_sq = squared_tolerance(tolerance);

    if depth >= MAX_SUBDIVISION_DEPTH
        || max_dev < tol_sq
        || all_on_one_side(&[start, ctrl1, ctrl2, end], visible)
    {
        output.push(end);
        return;
    }

    let m1 = Point::new(
        f32::midpoint(start.x, ctrl1.x),
        f32::midpoint(start.y, ctrl1.y),
    );
    let m2 = Point::new(
        f32::midpoint(ctrl1.x, ctrl2.x),
        f32::midpoint(ctrl1.y, ctrl2.y),
    );
    let m3 = Point::new(f32::midpoint(ctrl2.x, end.x), f32::midpoint(ctrl2.y, end.y));
    let m12 = Point::new(f32::midpoint(m1.x, m2.x), f32::midpoint(m1.y, m2.y));
    let m23 = Point::new(f32::midpoint(m2.x, m3.x), f32::midpoint(m2.y, m3.y));
    let mid = Point::new(f32::midpoint(m12.x, m23.x), f32::midpoint(m12.y, m23.y));

    flatten_cubic_culled(output, start, m1, m12, mid, tolerance, visible, depth + 1);
    flatten_cubic_culled(output, mid, m23, m3, end, tolerance, visible, depth + 1);
}

/// The parameters in `(0, 1)` at which one coordinate of a conic is
/// stationary, given that coordinate of its three control points.
///
/// The derivative's numerator is the quadratic of `conic_deriv_coeff` in
/// `skia/src/core/SkGeometry.cpp`. A conic with a positive weight has at
/// most one such parameter per axis; both roots are kept anyway, which can
/// only make the bounds built from them larger.
fn conic_stationary_params(p0: Scalar, p1: Scalar, p2: Scalar, w: Scalar) -> [Option<f64>; 2] {
    let p20 = f64::from(p2) - f64::from(p0);
    let wp10 = f64::from(w) * (f64::from(p1) - f64::from(p0));
    let a = f64::from(w).mul_add(p20, -p20);
    let b = 2.0f64.mul_add(-wp10, p20);
    let c = wp10;

    let inside = |t: f64| (t > 0.0 && t < 1.0).then_some(t);
    if a == 0.0 {
        if b == 0.0 {
            return [None, None];
        }
        return [inside(-c / b), None];
    }
    let disc = b.mul_add(b, -4.0 * a * c);
    if disc.is_nan() || disc < 0.0 {
        return [None, None];
    }
    let root = disc.sqrt();
    [
        inside((-b + root) / (2.0 * a)),
        inside((-b - root) / (2.0 * a)),
    ]
}

/// [`flatten_conic_adaptive`] with the culling of
/// [`flatten_quad_adaptive_culled`]: parts of the curve whose bounding box
/// lies wholly on one side of `visible` become their chord.
pub fn flatten_conic_adaptive_culled(
    output: &mut Vec<Point>,
    start: Point,
    ctrl: Point,
    end: Point,
    weight: Scalar,
    tolerance: Scalar,
    visible: &Rect,
) {
    // Degenerate weights: see `flatten_conic_adaptive`.
    if weight.is_nan() || weight <= 0.0 {
        output.push(end);
        return;
    }
    if weight.is_infinite() {
        output.push(ctrl);
        output.push(end);
        return;
    }
    // The points where x or y turns around: with the end points of a
    // parameter range, they bound that part of the curve.
    #[allow(
        clippy::cast_possible_truncation,
        reason = "a parameter in (0, 1) narrows to f32 without overflow"
    )]
    let turn = |t: Option<f64>| {
        t.map(|t| {
            (
                t as Scalar,
                eval_conic(start, ctrl, end, weight, t as Scalar),
            )
        })
    };
    let [x0, x1] = conic_stationary_params(start.x, ctrl.x, end.x, weight);
    let [y0, y1] = conic_stationary_params(start.y, ctrl.y, end.y, weight);
    let turns = [turn(x0), turn(x1), turn(y0), turn(y1)];
    let conic = CulledConic {
        start,
        ctrl,
        end,
        weight,
        tolerance,
        visible,
        turns,
    };
    conic.flatten(output, 0.0, 1.0, 0);
}

/// A conic being flattened with culling, and the recursion's fixed inputs.
struct CulledConic<'a> {
    start: Point,
    ctrl: Point,
    end: Point,
    weight: Scalar,
    tolerance: Scalar,
    visible: &'a Rect,
    /// Parameters and points at which x or y is stationary.
    turns: [Option<(Scalar, Point)>; 4],
}

impl CulledConic<'_> {
    /// Whether the part of the curve over `t0..t1` (from `p0` to `p1`) lies
    /// wholly on one side of the visible rect.
    fn is_culled(&self, t0: Scalar, t1: Scalar, p0: Point, p1: Point) -> bool {
        let mut points = [p0; 6];
        points[1] = p1;
        let mut count = 2;
        for (t, p) in self.turns.iter().flatten() {
            if *t > t0 && *t < t1 {
                points[count] = *p;
                count += 1;
            }
        }
        all_on_one_side(&points[..count], self.visible)
    }

    fn flatten(&self, output: &mut Vec<Point>, t0: Scalar, t1: Scalar, depth: u32) {
        // Identical to the flatness test of `flatten_conic_recursive`.
        let p0 = eval_conic(self.start, self.ctrl, self.end, self.weight, t0);
        let p1 = eval_conic(self.start, self.ctrl, self.end, self.weight, t1);
        let tm = f32::midpoint(t0, t1);
        let pm = eval_conic(self.start, self.ctrl, self.end, self.weight, tm);
        let chord_mid = Point::new(f32::midpoint(p0.x, p1.x), f32::midpoint(p0.y, p1.y));
        let dx = pm.x - chord_mid.x;
        let dy = pm.y - chord_mid.y;
        let dev_sq = dx.mul_add(dx, dy * dy);
        let tol_sq = squared_tolerance(self.tolerance);

        if depth >= MAX_SUBDIVISION_DEPTH || dev_sq < tol_sq || self.is_culled(t0, t1, p0, p1) {
            output.push(p1);
            return;
        }

        self.flatten(output, t0, tm, depth + 1);
        self.flatten(output, tm, t1, depth + 1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_tiny_tolerance_does_not_subdivide_to_max_depth() {
        // A tolerance whose square underflows f32 to zero (boolean ops and
        // `contains` scale it with the path, so a 1e-25 path asks for 1e-28)
        // used to fail every `dev_sq < tol_sq` test, even for straight
        // curves, and split each curve into 2^12 segments.
        let s = 1.0e-25;
        let start = Point::new(0.0, 0.0);
        let ctrl = Point::new(s, s);
        let end = Point::new(2.0 * s, 0.0);
        for tol in [s * 1e-3, 0.0] {
            let mut pts = Vec::new();
            flatten_quad_adaptive(&mut pts, start, ctrl, end, tol);
            assert!(pts.len() <= 16, "quad, tol {tol}: {} points", pts.len());
            assert_eq!(pts.last(), Some(&end));
            let mut pts = Vec::new();
            flatten_cubic_adaptive(&mut pts, start, ctrl, ctrl, end, tol);
            assert!(pts.len() <= 16, "cubic, tol {tol}: {} points", pts.len());
            let mut pts = Vec::new();
            flatten_conic_adaptive(&mut pts, start, ctrl, end, 0.5, tol);
            assert!(pts.len() <= 16, "conic, tol {tol}: {} points", pts.len());
        }
        // Straight (degenerate) curves at ordinary scale with a zero
        // tolerance stop at once as well.
        let (a, m, b) = (
            Point::new(0.0, 0.0),
            Point::new(1.0, 0.0),
            Point::new(2.0, 0.0),
        );
        let mut pts = Vec::new();
        flatten_quad_adaptive(&mut pts, a, m, b, 0.0);
        assert_eq!(pts, vec![b]);
        let mut pts = Vec::new();
        flatten_cubic_adaptive(&mut pts, a, m, m, b, 0.0);
        assert_eq!(pts, vec![b]);
    }

    #[test]
    fn test_conic_with_huge_weight_flattens_to_finite_points() {
        // `2 * ctrl * w` overflows f32 for these weights; the old f32
        // evaluation produced inf/NaN points (and a NaN endpoint).
        let start = Point::new(0.0, 0.0);
        let ctrl = Point::new(10.0, 0.0);
        let end = Point::new(10.0, 10.0);
        for w in [1.0e30, 1.0e38, Scalar::MAX] {
            let mut pts = Vec::new();
            flatten_conic_adaptive(&mut pts, start, ctrl, end, w, 0.25);
            assert!(pts.iter().all(Point::is_finite), "w = {w}: {pts:?}");
            assert_eq!(pts.last(), Some(&end));
            // A huge weight pulls the curve onto its control polygon.
            assert!(
                pts.iter().any(|p| p.distance(&ctrl) < 0.01),
                "w = {w}: curve should pass the control point"
            );
            for p in &pts {
                assert!((0.0..=10.0).contains(&p.x) && (0.0..=10.0).contains(&p.y));
            }
        }
        assert_eq!(eval_conic(start, ctrl, end, 1.0e38, 0.0), start);
        assert_eq!(eval_conic(start, ctrl, end, 1.0e38, 1.0), end);
        // Weight 1 is the plain quadratic: midpoint (7.5, 2.5).
        assert_eq!(eval_conic(start, ctrl, end, 1.0, 0.5), Point::new(7.5, 2.5));
    }

    #[test]
    fn test_conic_with_invalid_weight_flattens_to_its_chord() {
        // w = -1 with the control point at the chord midpoint used to give
        // 0 * inf = NaN at t = 0.5.
        let start = Point::new(0.0, 0.0);
        let ctrl = Point::new(10.0, 5.0);
        let end = Point::new(20.0, 0.0);
        for w in [-1.0, 0.0, -2.5, Scalar::NAN, Scalar::NEG_INFINITY] {
            let mut pts = Vec::new();
            flatten_conic_adaptive(&mut pts, start, ctrl, end, w, 0.25);
            assert_eq!(pts, vec![end], "w = {w}");
        }
        // An infinite weight is the curve's limit, its control polygon,
        // exactly as `PathBuilder::conic_to` stores it.
        let mut pts = Vec::new();
        flatten_conic_adaptive(&mut pts, start, ctrl, end, Scalar::INFINITY, 0.25);
        assert_eq!(pts, vec![ctrl, end]);
    }

    #[test]
    fn test_flatten_quad_simple() {
        let mut output = Vec::new();
        flatten_quad_adaptive(
            &mut output,
            Point::new(0.0, 0.0),
            Point::new(50.0, 50.0),
            Point::new(100.0, 0.0),
            0.5,
        );
        assert_ne!(output, [] as [skia_rs_core::Point; 0]);
        assert_eq!(*output.last().unwrap(), Point::new(100.0, 0.0));
    }

    #[test]
    fn test_flatten_quad_straight_line() {
        let mut output = Vec::new();
        flatten_quad_adaptive(
            &mut output,
            Point::new(0.0, 0.0),
            Point::new(50.0, 0.0),
            Point::new(100.0, 0.0),
            0.5,
        );
        assert_eq!(
            output.len(),
            1,
            "Straight line should produce only endpoint"
        );
    }

    #[test]
    fn test_flatten_cubic_simple() {
        let mut output = Vec::new();
        flatten_cubic_adaptive(
            &mut output,
            Point::new(0.0, 0.0),
            Point::new(33.0, 50.0),
            Point::new(66.0, 50.0),
            Point::new(100.0, 0.0),
            0.5,
        );
        assert_eq!(output.last(), Some(&Point::new(100.0, 0.0)));
    }

    #[test]
    fn test_flatten_cubic_collinear_overshoot_is_subdivided() {
        // All four points lie on y = 0, but the control points sit far outside
        // the chord, so the curve runs well past both endpoints.
        let mut output = Vec::new();
        flatten_cubic_adaptive(
            &mut output,
            Point::new(0.0, 0.0),
            Point::new(-100.0, 0.0),
            Point::new(200.0, 0.0),
            Point::new(10.0, 0.0),
            0.25,
        );
        assert!(
            output.len() > 1,
            "overshooting collinear cubic must not flatten to its chord"
        );
        let min_x = output
            .iter()
            .map(|p| p.x)
            .fold(Scalar::INFINITY, Scalar::min);
        let max_x = output
            .iter()
            .map(|p| p.x)
            .fold(Scalar::NEG_INFINITY, Scalar::max);
        assert!(min_x < -15.0, "curve reaches x ~ -20.6, got min {min_x}");
        assert!(
            max_x > 40.0,
            "curve overshoots past x = 40, got max {max_x}"
        );
        assert_eq!(*output.last().unwrap(), Point::new(10.0, 0.0));
    }

    #[test]
    fn test_flatten_conic_quarter_circle() {
        let mut output = Vec::new();
        flatten_conic_adaptive(
            &mut output,
            Point::new(1.0, 0.0),
            Point::new(1.0, 1.0),
            Point::new(0.0, 1.0),
            std::f32::consts::FRAC_1_SQRT_2,
            0.01,
        );
        for p in &output {
            let r = p.x.hypot(p.y);
            assert!(
                (r - 1.0).abs() < 0.05,
                "Point not on unit circle: ({}, {})",
                p.x,
                p.y
            );
        }
        assert!(
            output.len() >= 4,
            "Expected subdivision, got {} points",
            output.len()
        );
    }

    /// Deterministic xorshift generator.
    struct XorShift(u64);

    impl XorShift {
        fn unit(&mut self) -> Scalar {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            f32::from(u16::try_from(self.0 % 10_000).unwrap()) / 10_000.0
        }

        fn point(&mut self, spread: Scalar) -> Point {
            Point::new(
                (self.unit() - 0.5).mul_add(spread, 50.0),
                (self.unit() - 0.5).mul_add(spread, 50.0),
            )
        }
    }

    /// The points of `culled` are a subsequence of `full`, and every run of
    /// `full` that was skipped lies on one side of `visible`.
    fn assert_culled_matches(full: &[Point], culled: &[Point], visible: &Rect) {
        let mut next = 0;
        for point in culled {
            let skipped = full[next..]
                .iter()
                .position(|p| p == point)
                .expect("culled output must be a subsequence of the full output");
            if skipped > 0 {
                let mut run = full[next..=next + skipped].to_vec();
                if next > 0 {
                    run.push(full[next - 1]);
                }
                assert!(
                    all_on_one_side(&run, visible),
                    "a skipped run reaches into the visible rect"
                );
            }
            next += skipped + 1;
        }
        assert_eq!(next, full.len(), "the end point must be kept");
    }

    #[test]
    fn test_culled_flatteners_keep_the_visible_part() {
        let visible = Rect::new(0.0, 0.0, 100.0, 100.0);
        let mut rng = XorShift(0x1234_5678_9ABC_DEF1);
        for round in 0..600 {
            let spread = [80.0, 400.0, 5000.0][round % 3];
            let (a, b, c, d) = (
                rng.point(spread),
                rng.point(spread),
                rng.point(spread),
                rng.point(spread),
            );
            let weight = rng.unit().mul_add(4.0, 0.05);

            let (mut full, mut culled) = (Vec::new(), Vec::new());
            flatten_quad_adaptive(&mut full, a, b, c, 0.25);
            flatten_quad_adaptive_culled(&mut culled, a, b, c, 0.25, &visible);
            assert_culled_matches(&full, &culled, &visible);

            full.clear();
            culled.clear();
            flatten_cubic_adaptive(&mut full, a, b, c, d, 0.25);
            flatten_cubic_adaptive_culled(&mut culled, a, b, c, d, 0.25, &visible);
            assert_culled_matches(&full, &culled, &visible);

            full.clear();
            culled.clear();
            flatten_conic_adaptive(&mut full, a, b, c, weight, 0.25);
            flatten_conic_adaptive_culled(&mut culled, a, b, c, weight, 0.25, &visible);
            assert_culled_matches(&full, &culled, &visible);
        }
    }

    #[test]
    fn test_culled_flatteners_are_identical_when_everything_is_visible() {
        let visible = Rect::new(-1.0e6, -1.0e6, 1.0e6, 1.0e6);
        let (a, b, c, d) = (
            Point::new(0.0, 0.0),
            Point::new(80.0, -30.0),
            Point::new(120.0, 90.0),
            Point::new(10.0, 60.0),
        );
        let (mut full, mut culled) = (Vec::new(), Vec::new());
        flatten_cubic_adaptive(&mut full, a, b, c, d, 0.25);
        flatten_cubic_adaptive_culled(&mut culled, a, b, c, d, 0.25, &visible);
        assert_eq!(full, culled);
        full.clear();
        culled.clear();
        flatten_conic_adaptive(&mut full, a, b, c, 0.707, 0.25);
        flatten_conic_adaptive_culled(&mut culled, a, b, c, 0.707, 0.25, &visible);
        assert_eq!(full, culled);
    }

    /// A huge curve of which only a corner is in view is not subdivided to
    /// the depth limit (4096 points) outside the view.
    #[test]
    fn test_culled_flatteners_bound_work_by_the_visible_part() {
        let visible = Rect::new(0.0, 0.0, 100.0, 100.0);
        let mut out = Vec::new();
        flatten_cubic_adaptive_culled(
            &mut out,
            Point::new(0.0, 0.0),
            Point::new(1.0e6, 0.0),
            Point::new(1.0e6, 1.0e6),
            Point::new(0.0, 1.0e6),
            0.25,
            &visible,
        );
        assert!(out.len() < 100, "{} points", out.len());

        out.clear();
        flatten_conic_adaptive_culled(
            &mut out,
            Point::new(1.0e6, 50.0),
            Point::new(1.0e6, 1.0e6),
            Point::new(50.0, 1.0e6),
            std::f32::consts::FRAC_1_SQRT_2,
            0.25,
            &visible,
        );
        assert!(out.len() <= 2, "{} points", out.len());

        out.clear();
        flatten_quad_adaptive_culled(
            &mut out,
            Point::new(-1.0e6, 50.0),
            Point::new(50.0, -1.0e6),
            Point::new(1.0e6, 50.0),
            0.25,
            &visible,
        );
        assert!(out.len() < 100, "{} points", out.len());
    }
}
