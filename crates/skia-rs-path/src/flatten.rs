//! Adaptive curve flattening utilities.
//!
//! Convert Bezier curves (quadratic, cubic, conic) into polylines with
//! adaptive tolerance based on chord-midpoint deviation. Used by `PathMeasure`,
//! `DashEffect`, `stroke_to_fill`, and boolean ops.

use skia_rs_core::{Point, Scalar};

const MAX_SUBDIVISION_DEPTH: u32 = 12;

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
    let dev_sq = dx.mul_add(dx, dy * dy);
    let tol_sq = tolerance * tolerance;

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
    let tol_sq = tolerance * tolerance;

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
    let dev_sq = dx.mul_add(dx, dy * dy);
    let tol_sq = tolerance * tolerance;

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

#[cfg(test)]
mod tests {
    use super::*;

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
        assert_eq!(output.last(), Some(&Point::new(100.0, 0.0)));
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
}
