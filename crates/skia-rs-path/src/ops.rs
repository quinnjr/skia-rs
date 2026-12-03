//! Path boolean operations (union, intersect, difference, xor).
//!
//! This module implements boolean operations on paths by linearizing
//! each path into a set of rings and dispatching to the `geo` crate's
//! sweep-line [`BooleanOps`] implementation, which correctly handles
//! concave polygons, holes, partial overlaps, and self-intersecting
//! input.
//!
//! Each operand is first *normalized* by its own fill rule (non-zero winding
//! or even-odd) into a clean region, so the operation acts on the area the
//! path actually fills. Inverse fill types are handled by rewriting the
//! operation on the finite regions (the same remapping as Skia's `gOpInverse`
//! / `gOutInverse` tables).
//!
//! [`BooleanOps`]: geo::BooleanOps

use crate::flatten::{flatten_conic_adaptive, flatten_cubic_adaptive, flatten_quad_adaptive};
use crate::{FillType, Path, PathBuilder, PathElement};
use geo::algorithm::bool_ops::FillRule;
use geo::{BooleanOps, Coord, LineString, MultiPolygon, Polygon as GeoPolygon};
use skia_rs_core::{Point, Rect, Scalar};

/// Largest tolerance (in path units) used when flattening curves for
/// boolean ops.
const OPS_FLATTEN_TOLERANCE: Scalar = 0.5;

/// Curve-flattening tolerance for a boolean-op operand with the given bounds.
///
/// Scales with the operand's size (capped at [`OPS_FLATTEN_TOLERANCE`]): a
/// fixed tolerance in path units collapses the curves of small-coordinate
/// paths (e.g. a unit circle, or a Skottie mask later scaled up) into a few
/// chords.
fn ops_flatten_tolerance(bounds: &Rect) -> Scalar {
    /// Flattening tolerance as a fraction of the operand's larger extent.
    const RELATIVE_TOL: Scalar = 1e-3;

    let extent = bounds.width().max(bounds.height());
    if extent > 0.0 {
        (extent * RELATIVE_TOL).min(OPS_FLATTEN_TOLERANCE)
    } else {
        OPS_FLATTEN_TOLERANCE
    }
}

/// Operation type for path boolean operations.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[repr(u8)]
pub enum PathOp {
    /// Subtract the second path from the first.
    Difference = 0,
    /// Intersect the two paths.
    Intersect,
    /// Union the two paths.
    Union,
    /// XOR the two paths (areas in one but not both).
    Xor,
    /// Reverse difference (subtract first from second).
    ReverseDifference,
}

/// Perform a boolean operation on two paths.
///
/// # Arguments
/// * `path1` - The first path
/// * `path2` - The second path
/// * `op` - The operation to perform
///
/// # Returns
/// The resulting path, or `None` if the operation fails (either path
/// contains a non-finite coordinate or conic weight, or flattens to one).
///
/// # Algorithm
///
/// Both paths are linearized (Bezier and conic curves flattened to
/// polylines at a 0.5-unit tolerance) and resolved against their own fill
/// type ([`FillType::Winding`] or [`FillType::EvenOdd`]) into clean regions.
/// The requested boolean operation is then performed via the [`geo`] crate's
/// [`BooleanOps`] sweep-line implementation and the resulting `MultiPolygon`
/// is converted back to a [`Path`].
///
/// Inverse fill types are honored: the operation is evaluated as if each
/// inverse-filled operand covered everything *outside* its geometry. Like
/// Skia's `Op`, the result uses [`FillType::EvenOdd`], or
/// [`FillType::InverseEvenOdd`] when the result is unbounded.
///
/// Concave polygons, holes, partial overlaps and self-intersecting input all
/// produce correct results.
///
/// The cost grows with the number of intersections between the flattened
/// contours, which can be quadratic in their segment count (thousands of
/// mutually overlapping contours take seconds to minutes): bound the size
/// of untrusted input before calling this.
///
/// Returns `None` if either path contains a non-finite coordinate or conic
/// weight, flattens to a non-finite point, or the operation cannot be
/// computed by the backend (degenerate input it rejects), like Skia's `Op`
/// returning `false`.
///
/// [`BooleanOps`]: geo::BooleanOps
pub fn op(path1: &Path, path2: &Path, op: PathOp) -> Option<Path> {
    if !is_finite_path(path1) || !is_finite_path(path2) {
        return None;
    }
    PathOps::new(path1, path2, op).compute()
}

/// Simplify a path by resolving self-intersections and overlaps.
///
/// The path is resolved against its own fill type, so the result fills
/// exactly the same area with non-overlapping contours. The result uses
/// [`FillType::EvenOdd`] (or [`FillType::InverseEvenOdd`] for an inverse-filled
/// input), like Skia's `Simplify`.
///
/// Returns `None` if the path contains a non-finite coordinate or conic
/// weight, flattens to a non-finite point, or cannot be resolved by the
/// boolean-operation backend (degenerate input it rejects).
pub fn simplify(path: &Path) -> Option<Path> {
    if !is_finite_path(path) {
        return None;
    }
    let inverse = path.fill_type().is_inverse();
    if path.is_empty() {
        let mut result = Path::new();
        result.set_fill_type(result_fill_type(inverse));
        return Some(result);
    }
    Some(region_to_path(&path_to_region(path)?, inverse))
}

/// True if every point and conic weight of the path is finite.
fn is_finite_path(path: &Path) -> bool {
    path.points().iter().all(Point::is_finite) && path.conic_weights.iter().all(|w| w.is_finite())
}

/// The fill type given to boolean-op results (Skia: even-odd, or inverse
/// even-odd when the result is the complement of the emitted geometry).
const fn result_fill_type(inverse: bool) -> FillType {
    if inverse {
        FillType::InverseEvenOdd
    } else {
        FillType::EvenOdd
    }
}

/// Rewrite `op` on two possibly inverse-filled operands as an operation on
/// their finite regions.
///
/// Returns the operation to run on the finite regions and whether its result
/// must be interpreted as inverse-filled. Equivalent to Skia's `gOpInverse`
/// and `gOutInverse` tables; each arm follows from De Morgan's laws with an
/// inverse operand standing for the complement of its region.
#[allow(
    clippy::match_same_arms,
    reason = "one arm per (op, inverse1, inverse2) case mirrors Skia's gOpInverse/gOutInverse tables; merging arms with equal results would hide the per-case derivation"
)]
const fn resolve_inverse(op: PathOp, inverse1: bool, inverse2: bool) -> (PathOp, bool) {
    match (op, inverse1, inverse2) {
        // Neither operand is inverse: nothing to rewrite.
        (_, false, false) => (op, false),

        // A' - B = (A u B)',  A - B' = A n B,  A' - B' = B - A
        (PathOp::Difference, true, false) => (PathOp::Union, true),
        (PathOp::Difference, false, true) => (PathOp::Intersect, false),
        (PathOp::Difference, true, true) => (PathOp::ReverseDifference, false),

        // A' n B = B - A,  A n B' = A - B,  A' n B' = (A u B)'
        (PathOp::Intersect, true, false) => (PathOp::ReverseDifference, false),
        (PathOp::Intersect, false, true) => (PathOp::Difference, false),
        (PathOp::Intersect, true, true) => (PathOp::Union, true),

        // A' u B = (A - B)',  A u B' = (B - A)',  A' u B' = (A n B)'
        (PathOp::Union, true, false) => (PathOp::Difference, true),
        (PathOp::Union, false, true) => (PathOp::ReverseDifference, true),
        (PathOp::Union, true, true) => (PathOp::Intersect, true),

        // A' ^ B = A ^ B' = (A ^ B)',  A' ^ B' = A ^ B
        (PathOp::Xor, true, false) | (PathOp::Xor, false, true) => (PathOp::Xor, true),
        (PathOp::Xor, true, true) => (PathOp::Xor, false),

        // B - A' = A n B,  B' - A = (A u B)',  B' - A' = A - B
        (PathOp::ReverseDifference, true, false) => (PathOp::Intersect, false),
        (PathOp::ReverseDifference, false, true) => (PathOp::Union, true),
        (PathOp::ReverseDifference, true, true) => (PathOp::Difference, false),
    }
}

/// Internal path operations implementation.
struct PathOps<'a> {
    path1: &'a Path,
    path2: &'a Path,
    op: PathOp,
}

impl<'a> PathOps<'a> {
    const fn new(path1: &'a Path, path2: &'a Path, op: PathOp) -> Self {
        Self { path1, path2, op }
    }

    fn compute(&self) -> Option<Path> {
        let fill1 = self.path1.fill_type();
        let fill2 = self.path2.fill_type();

        // The shortcuts below return the operands' own geometry unchanged
        // (keeping their curves), which is only valid when no operand is
        // inverse-filled. Everything else goes through the region pipeline.
        if !fill1.is_inverse()
            && !fill2.is_inverse()
            && let Some(result) = self.compute_trivial(fill1, fill2)
        {
            return Some(result);
        }

        self.compute_polygon_ops()
    }

    /// Fast paths for non-inverse operands: an empty operand, or operands
    /// whose bounds do not overlap. Returns `None` when the general
    /// polygon pipeline is required.
    fn compute_trivial(&self, fill1: FillType, fill2: FillType) -> Option<Path> {
        let empty1 = self.path1.is_empty();
        let empty2 = self.path2.is_empty();

        if empty1 && empty2 {
            return Some(Path::new());
        }

        if empty1 {
            return Some(match self.op {
                PathOp::Union | PathOp::ReverseDifference | PathOp::Xor => self.path2.clone(),
                PathOp::Difference | PathOp::Intersect => Path::new(),
            });
        }

        if empty2 {
            return Some(match self.op {
                PathOp::Union | PathOp::Difference | PathOp::Xor => self.path1.clone(),
                PathOp::Intersect | PathOp::ReverseDifference => Path::new(),
            });
        }

        if bounds_intersect(&self.path1.bounds(), &self.path2.bounds()) {
            return None;
        }

        match self.op {
            PathOp::Intersect => Some(Path::new()),
            PathOp::Difference => Some(self.path1.clone()),
            PathOp::ReverseDifference => Some(self.path2.clone()),
            PathOp::Union | PathOp::Xor => {
                // Concatenating the contours is only the union when both
                // operands are filled by the same rule, which the combined
                // path then keeps.
                if fill1 != fill2 {
                    return None;
                }
                let mut builder = PathBuilder::with_fill_type(fill1);
                builder.add_path(self.path1);
                builder.add_path(self.path2);
                Some(builder.build())
            }
        }
    }

    fn compute_polygon_ops(&self) -> Option<Path> {
        // Resolve each operand's fill rule into a clean region.
        let region1 = path_to_region(self.path1)?;
        let region2 = path_to_region(self.path2)?;

        let (op, inverse) = resolve_inverse(
            self.op,
            self.path1.fill_type().is_inverse(),
            self.path2.fill_type().is_inverse(),
        );

        // Both regions are normalized (non-overlapping rings), so geo's
        // default even-odd evaluation is exact here.
        let result = guard_backend(|| match op {
            PathOp::Union => region1.union(&region2),
            PathOp::Intersect => region1.intersection(&region2),
            PathOp::Difference => region1.difference(&region2),
            PathOp::ReverseDifference => region2.difference(&region1),
            PathOp::Xor => region1.xor(&region2),
        })?;

        Some(region_to_path(&result, inverse))
    }
}

fn bounds_intersect(a: &Rect, b: &Rect) -> bool {
    a.left < b.right && a.right > b.left && a.top < b.bottom && a.bottom > b.top
}

/// A simple polygon (one flattened contour) represented as a list of points.
#[derive(Debug, Clone)]
struct Polygon {
    points: Vec<Point>,
}

impl Polygon {
    const fn new() -> Self {
        Self { points: Vec::new() }
    }

    fn add_point(&mut self, p: Point) {
        self.points.push(p);
    }

    const fn is_empty(&self) -> bool {
        self.points.len() < 3
    }

    #[cfg(test)]
    fn signed_area(&self) -> Scalar {
        if self.points.len() < 3 {
            return 0.0;
        }

        let mut area = 0.0;
        let n = self.points.len();
        for i in 0..n {
            let j = (i + 1) % n;
            area = self.points[i].x.mul_add(self.points[j].y, area);
            area = self.points[j].x.mul_add(-self.points[i].y, area);
        }
        area / 2.0
    }

    #[cfg(test)]
    fn contains_point(&self, p: Point) -> bool {
        if self.points.len() < 3 {
            return false;
        }

        let mut winding = 0;
        let n = self.points.len();

        for i in 0..n {
            let j = (i + 1) % n;
            let p1 = self.points[i];
            let p2 = self.points[j];

            if p1.y <= p.y {
                if p2.y > p.y {
                    // Upward crossing
                    if is_left(p1, p2, p) > 0.0 {
                        winding += 1;
                    }
                }
            } else if p2.y <= p.y {
                // Downward crossing
                if is_left(p1, p2, p) < 0.0 {
                    winding -= 1;
                }
            }
        }

        winding != 0
    }
}

#[cfg(test)]
fn is_left(p0: Point, p1: Point, p2: Point) -> Scalar {
    (p1.x - p0.x).mul_add(p2.y - p0.y, -((p2.x - p0.x) * (p1.y - p0.y)))
}

/// Convert a path to a list of polygons, one per contour with at least three
/// points. Curves are flattened with the bounded-depth adaptive flatteners
/// from [`crate::flatten`]; every contour is treated as closed (as it is for
/// filling).
fn path_to_polygons(path: &Path, tolerance: Scalar) -> Vec<Polygon> {
    let mut polygons = Vec::new();
    let mut current_poly = Polygon::new();
    let mut current_point = Point::new(0.0, 0.0);
    let mut first_point = Point::new(0.0, 0.0);

    for elem in path {
        match elem {
            PathElement::Move(p) => {
                if !current_poly.is_empty() {
                    polygons.push(current_poly);
                }
                current_poly = Polygon::new();
                current_poly.add_point(p);
                current_point = p;
                first_point = p;
            }
            PathElement::Line(p) => {
                current_poly.add_point(p);
                current_point = p;
            }
            PathElement::Quad(c, p) => {
                flatten_quad_adaptive(&mut current_poly.points, current_point, c, p, tolerance);
                current_point = p;
            }
            PathElement::Conic(c, p, w) => {
                flatten_conic_adaptive(&mut current_poly.points, current_point, c, p, w, tolerance);
                current_point = p;
            }
            PathElement::Cubic(c1, c2, p) => {
                flatten_cubic_adaptive(
                    &mut current_poly.points,
                    current_point,
                    c1,
                    c2,
                    p,
                    tolerance,
                );
                current_point = p;
            }
            PathElement::Close => {
                if !current_poly.is_empty() {
                    polygons.push(current_poly);
                }
                current_poly = Polygon::new();
                current_point = first_point;
            }
        }
    }

    if !current_poly.is_empty() {
        polygons.push(current_poly);
    }

    polygons
}

/// Resolve a path into the region it fills, ignoring any inverse flag.
///
/// Every contour becomes one ring, with its drawn orientation preserved, and
/// the rings are resolved together under the path's own fill rule: non-zero
/// winding for [`FillType::Winding`] / [`FillType::InverseWinding`], even-odd
/// for the even-odd types. The returned `MultiPolygon` is clean (its rings do
/// not overlap), so later operations may evaluate it with either rule.
///
/// Returns `None` if flattening produced a non-finite point. The sweep-line
/// backend requires finite coordinates: it asserts on NaN in debug builds and
/// silently collapses the geometry otherwise.
fn path_to_region(path: &Path) -> Option<MultiPolygon<f64>> {
    let polygons = path_to_polygons(path, ops_flatten_tolerance(&path.bounds()));
    if !polygons
        .iter()
        .all(|poly| poly.points.iter().all(Point::is_finite))
    {
        return None;
    }
    let rings: Vec<GeoPolygon<f64>> = polygons
        .iter()
        .map(|poly| {
            let coords: Vec<Coord<f64>> = poly
                .points
                .iter()
                .map(|p| Coord {
                    x: f64::from(p.x),
                    y: f64::from(p.y),
                })
                .collect();
            GeoPolygon::new(LineString::new(coords), Vec::new())
        })
        .collect();

    let fill_rule = match path.fill_type() {
        FillType::Winding | FillType::InverseWinding => FillRule::NonZero,
        FillType::EvenOdd | FillType::InverseEvenOdd => FillRule::EvenOdd,
    };

    // A union with the empty set under the path's fill rule resolves
    // self-intersections and overlapping contours into a clean region.
    guard_backend(|| {
        MultiPolygon(rings).union_with_fill_rule(&MultiPolygon::<f64>(Vec::new()), fill_rule)
    })
}

/// Run a boolean operation of the sweep-line backend, turning a panic
/// inside it into `None`.
///
/// The backend checks its own invariants with assertions, and some
/// degenerate inputs (coordinates near `f32::MAX`, slivers that collapse in
/// its fixed-point grid) trip them. A path operation that cannot be
/// computed must fail like Skia's `Op` (which returns `false`), not unwind
/// through the caller's draw. The closure only reads its captures and its
/// result is discarded on failure, so no broken state can be observed.
fn guard_backend<T>(operation: impl FnOnce() -> T) -> Option<T> {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(operation)).ok()
}

/// Convert a `geo` ring back into path points, dropping the duplicated
/// closing coordinate (the path's `Close` verb supplies that edge).
#[allow(
    clippy::cast_possible_truncation,
    reason = "narrowing f64 (geo crate's coordinate type) back to Scalar (f32); path coordinates are f32 throughout, so this is an unavoidable boundary conversion at the boolean-ops adapter"
)]
fn ring_points(ring: &LineString<f64>) -> Vec<Point> {
    let mut points: Vec<Point> = ring
        .coords()
        .map(|c| Point::new(c.x as f32, c.y as f32))
        .collect();
    if points.len() > 1 && points.first() == points.last() {
        points.pop();
    }
    points
}

/// Convert a resolved region back to a path: each exterior ring followed by
/// its interior rings (holes), one closed contour per ring.
///
/// The rings of a resolved region do not overlap, so the path is filled
/// identically by either rule; it is tagged even-odd (inverse even-odd when
/// `inverse` is set) to match Skia's boolean-op output.
fn region_to_path(region: &MultiPolygon<f64>, inverse: bool) -> Path {
    let mut builder = PathBuilder::with_fill_type(result_fill_type(inverse));

    for poly in region {
        for ring in std::iter::once(poly.exterior()).chain(poly.interiors()) {
            let points = ring_points(ring);
            if points.len() < 3 {
                continue;
            }
            builder.move_to(points[0].x, points[0].y);
            for p in &points[1..] {
                builder.line_to(p.x, p.y);
            }
            builder.close();
        }
    }

    builder.build()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_backend_panic_is_a_failed_operation() {
        // The sweep-line backend asserts on some degenerate inputs; a panic
        // inside it must surface as `None`, not unwind through the caller.
        let hook = std::panic::take_hook();
        std::panic::set_hook(Box::new(|_| {}));
        let failed: Option<u8> = guard_backend(|| panic!("backend invariant"));
        std::panic::set_hook(hook);
        assert_eq!(failed, None);
        assert_eq!(guard_backend(|| 7), Some(7));
    }

    #[test]
    fn test_tiny_curves_do_not_flatten_to_max_depth() {
        // At this scale the relative flattening tolerance squared underflows
        // f32; each quad used to become 4096 segments.
        let s = 1.0e-25;
        let mut b = PathBuilder::new();
        b.move_to(0.0, 0.0);
        for i in 0..8u8 {
            let x = f32::from(i) * 2.0 * s;
            b.quad_to(x + s, s, x + s + s, 0.0);
        }
        b.close();
        let tiny = b.build();
        let polygons = path_to_polygons(&tiny, ops_flatten_tolerance(&tiny.bounds()));
        let points: usize = polygons.iter().map(|p| p.points.len()).sum();
        assert!(points < 200, "{points} points");
    }

    #[test]
    fn test_small_operands_keep_their_curves() {
        // A fixed 0.5-unit tolerance flattened unit circles into diamonds.
        let mut b = PathBuilder::new();
        b.add_circle(0.0, 0.0, 1.0);
        let c1 = b.build();
        let mut b = PathBuilder::new();
        b.add_circle(0.5, 0.0, 1.0);
        let c2 = b.build();
        let u = op(&c1, &c2, PathOp::Union).unwrap();
        assert!(u.contains(Point::new(-0.3, 0.9)), "{:?}", u.points());
        assert!(u.contains(Point::new(1.45, 0.0)));
        assert!(!u.contains(Point::new(-0.75, 0.7)));
        let bounds = u.bounds();
        assert!((bounds.top + 1.0).abs() < 0.01 && (bounds.bottom - 1.0).abs() < 0.01);
    }

    #[test]
    fn test_empty_paths() {
        let empty = Path::new();
        let result = op(&empty, &empty, PathOp::Union);
        assert!(result.is_some());
        assert!(result.unwrap().is_empty());
    }

    #[test]
    fn test_simplify_resolves_self_intersection() {
        // A bowtie/figure-eight self-intersects at (5,5). simplify() must run
        // the ops machinery to resolve it, not short-circuit and return the
        // input unchanged.
        let mut b = PathBuilder::new();
        b.move_to(0.0, 0.0);
        b.line_to(10.0, 10.0);
        b.line_to(10.0, 0.0);
        b.line_to(0.0, 10.0);
        b.close();
        let bowtie = b.build();

        let result = simplify(&bowtie).expect("simplify should succeed");
        assert!(!result.is_empty(), "simplified bowtie must not be empty");
        // The machinery ran: the resolved geometry differs from the raw input.
        assert_ne!(result, bowtie, "simplify must resolve, not clone the input");
        // A point well inside the right lobe stays filled.
        assert!(
            result.contains(Point::new(8.0, 5.0)),
            "interior of a lobe should remain filled after simplify"
        );
    }

    #[test]
    fn test_simplify_empty_is_empty() {
        let result = simplify(&Path::new()).expect("simplify of empty is Some");
        assert!(result.is_empty());
    }

    #[test]
    fn test_union_non_overlapping() {
        let mut builder1 = PathBuilder::new();
        builder1.add_rect(&Rect::from_xywh(0.0, 0.0, 10.0, 10.0));
        let path1 = builder1.build();

        let mut builder2 = PathBuilder::new();
        builder2.add_rect(&Rect::from_xywh(20.0, 0.0, 10.0, 10.0));
        let path2 = builder2.build();

        let result = op(&path1, &path2, PathOp::Union);
        assert!(result.is_some());
        let result = result.unwrap();
        assert!(!result.is_empty());
    }

    #[test]
    fn test_intersect_non_overlapping() {
        let mut builder1 = PathBuilder::new();
        builder1.add_rect(&Rect::from_xywh(0.0, 0.0, 10.0, 10.0));
        let path1 = builder1.build();

        let mut builder2 = PathBuilder::new();
        builder2.add_rect(&Rect::from_xywh(20.0, 0.0, 10.0, 10.0));
        let path2 = builder2.build();

        let result = op(&path1, &path2, PathOp::Intersect);
        assert!(result.is_some());
        let result = result.unwrap();
        assert!(result.is_empty());
    }

    #[test]
    fn test_path_to_polygons_handles_conic_weight() {
        // Quarter circle: M (1,0), conic to (1,1) end (0,1) with weight sqrt(2)/2.
        // Close back through the origin so the polygon has enough points to be kept.
        // Linearized points along the arc should lie on the unit circle.
        let mut builder = PathBuilder::new();
        builder.move_to(1.0, 0.0);
        builder.conic_to(1.0, 1.0, 0.0, 1.0, std::f32::consts::FRAC_1_SQRT_2);
        builder.line_to(0.0, 0.0);
        builder.close();
        let path = builder.build();

        // Use a tight tolerance so the arc gets subdivided finely.
        let polygons = path_to_polygons(&path, 0.01);
        assert!(!polygons.is_empty(), "Should produce at least one polygon");

        // Filter to points on the arc portion (exclude origin and axes endpoints
        // that are trivially correct). Check every point that is NOT (0,0):
        // arc points should be near the unit circle, axis points are at radius 1
        // already, and the origin is at radius 0 — skip it.
        let polygon = &polygons[0];
        let mut arc_point_count = 0;
        for p in &polygon.points {
            let dist_sq = p.x.mul_add(p.x, p.y * p.y);
            if dist_sq < 0.5 {
                // Origin — skip
                continue;
            }
            arc_point_count += 1;
            assert!(
                (dist_sq - 1.0).abs() < 0.05,
                "Point ({}, {}) should be near unit circle (dist² = {})",
                p.x,
                p.y,
                dist_sq
            );
        }
        // Verify we actually got subdivided arc points, not just endpoints.
        assert!(
            arc_point_count >= 4,
            "Expected at least 4 arc points from subdivision, got {arc_point_count}"
        );
    }

    #[test]
    fn test_polygon_contains_point() {
        let mut poly = Polygon::new();
        poly.add_point(Point::new(0.0, 0.0));
        poly.add_point(Point::new(10.0, 0.0));
        poly.add_point(Point::new(10.0, 10.0));
        poly.add_point(Point::new(0.0, 10.0));

        assert!(poly.contains_point(Point::new(5.0, 5.0)));
        assert!(!poly.contains_point(Point::new(15.0, 5.0)));
    }

    /// Walk every shell polygon in `polys` and test whether `probe`
    /// lies inside any of them (ignoring holes). Used by the
    /// correctness tests below to check the output of a boolean op.
    fn polys_contain_probe(polys: &[Polygon], probe: Point) -> bool {
        polys
            .iter()
            .any(|p| p.signed_area() >= 0.0 && p.contains_point(probe))
    }

    /// Build a square subpath from top-left corner + side length.
    fn rect_path(x: f32, y: f32, side: f32) -> Path {
        let mut b = PathBuilder::new();
        b.move_to(x, y);
        b.line_to(x + side, y);
        b.line_to(x + side, y + side);
        b.line_to(x, y + side);
        b.close();
        b.build()
    }

    /// Two overlapping squares drawn in the same direction in ONE path:
    /// (0,0)-(20,20) and (10,10)-(30,30). The overlap has winding number 2.
    fn overlapping_squares(fill: FillType) -> Path {
        let mut b = PathBuilder::with_fill_type(fill);
        b.add_path(&rect_path(0.0, 0.0, 20.0));
        b.add_path(&rect_path(10.0, 10.0, 20.0));
        b.build()
    }

    #[test]
    fn test_simplify_honors_winding_fill() {
        // Non-zero winding fills the overlap; simplify must keep it filled
        // (an even-odd evaluation would punch a hole there).
        let result = simplify(&overlapping_squares(FillType::Winding)).unwrap();
        assert_eq!(result.fill_type(), FillType::EvenOdd);
        assert!(result.contains(Point::new(15.0, 15.0)), "overlap is filled");
        assert!(result.contains(Point::new(5.0, 5.0)));
        assert!(result.contains(Point::new(25.0, 25.0)));
        assert!(!result.contains(Point::new(25.0, 5.0)));
        // The two squares merge into a single outline.
        assert_eq!(result.contour_count(), 1);
    }

    #[test]
    fn test_simplify_honors_even_odd_fill() {
        // Even-odd leaves the doubly-covered overlap empty.
        let result = simplify(&overlapping_squares(FillType::EvenOdd)).unwrap();
        assert!(
            !result.contains(Point::new(15.0, 15.0)),
            "overlap is a hole"
        );
        assert!(result.contains(Point::new(5.0, 5.0)));
        assert!(result.contains(Point::new(25.0, 25.0)));
    }

    #[test]
    fn test_simplify_winding_pentagram_keeps_center() {
        // A pentagram drawn as one self-intersecting contour: the central
        // pentagon has winding number 2 and is filled under non-zero winding.
        let mut b = PathBuilder::new();
        let vertex = |k: i32| {
            let a = scalar(k).mul_add(144.0, -90.0).to_radians();
            (50.0 * a.cos(), 50.0 * a.sin())
        };
        let (x, y) = vertex(0);
        b.move_to(x, y);
        for k in 1..5 {
            let (x, y) = vertex(k);
            b.line_to(x, y);
        }
        b.close();
        let star = b.build();

        let winding = simplify(&star).unwrap();
        assert!(winding.contains(Point::new(0.0, 0.0)), "center is filled");
        assert!(winding.contains(Point::new(0.0, -40.0)), "a tip is filled");

        let mut even_odd_star = star;
        even_odd_star.set_fill_type(FillType::EvenOdd);
        let even_odd = simplify(&even_odd_star).unwrap();
        assert!(!even_odd.contains(Point::new(0.0, 0.0)), "center is a hole");
        assert!(even_odd.contains(Point::new(0.0, -40.0)));
    }

    /// `i32` -> `Scalar` for small test indices.
    fn scalar(k: i32) -> Scalar {
        skia_rs_core::cast::scalar_from_i32(k)
    }

    #[test]
    fn test_op_operand_fill_rule_is_respected() {
        // Subtracting a winding-filled pair of overlapping squares removes
        // their whole union, including the doubly-covered overlap.
        let big = rect_path(-10.0, -10.0, 60.0);
        let result = op(
            &big,
            &overlapping_squares(FillType::Winding),
            PathOp::Difference,
        )
        .unwrap();
        assert!(!result.contains(Point::new(15.0, 15.0)));
        assert!(!result.contains(Point::new(5.0, 5.0)));
        assert!(result.contains(Point::new(-5.0, -5.0)));
        assert!(result.contains(Point::new(25.0, 5.0)));

        // The same subtrahend under even-odd leaves the overlap in place.
        let result = op(
            &big,
            &overlapping_squares(FillType::EvenOdd),
            PathOp::Difference,
        )
        .unwrap();
        assert!(result.contains(Point::new(15.0, 15.0)));
        assert!(!result.contains(Point::new(5.0, 5.0)));
    }

    #[test]
    fn test_resolve_inverse_matches_set_semantics() {
        // Exhaustively check the rewrite against plain boolean algebra: an
        // inverse operand is the complement of its finite region.
        let eval = |op: PathOp, a: bool, b: bool| match op {
            PathOp::Difference => a && !b,
            PathOp::Intersect => a && b,
            PathOp::Union => a || b,
            PathOp::Xor => a != b,
            PathOp::ReverseDifference => b && !a,
        };
        let ops = [
            PathOp::Difference,
            PathOp::Intersect,
            PathOp::Union,
            PathOp::Xor,
            PathOp::ReverseDifference,
        ];
        for op in ops {
            for inv1 in [false, true] {
                for inv2 in [false, true] {
                    let (finite_op, out_inverse) = resolve_inverse(op, inv1, inv2);
                    for in_a in [false, true] {
                        for in_b in [false, true] {
                            let expected = eval(op, in_a != inv1, in_b != inv2);
                            let actual = eval(finite_op, in_a, in_b) != out_inverse;
                            assert_eq!(
                                actual, expected,
                                "{op:?} inv1={inv1} inv2={inv2} in_a={in_a} in_b={in_b}"
                            );
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn test_op_inverse_fill_operands() {
        let mut inverse_a = rect_path(0.0, 0.0, 20.0);
        inverse_a.set_fill_type(FillType::InverseWinding);
        let path_b = rect_path(10.0, 10.0, 20.0);

        // (not A) n B == B - A: bounded result.
        let result = op(&inverse_a, &path_b, PathOp::Intersect).unwrap();
        assert_eq!(result.fill_type(), FillType::EvenOdd);
        assert!(result.contains(Point::new(25.0, 25.0)), "B only");
        assert!(!result.contains(Point::new(15.0, 15.0)), "A n B");
        assert!(!result.contains(Point::new(5.0, 5.0)), "A only");
        assert!(!result.contains(Point::new(100.0, 100.0)), "outside both");

        // (not A) u B == not (A - B): unbounded result.
        let result = op(&inverse_a, &path_b, PathOp::Union).unwrap();
        assert_eq!(result.fill_type(), FillType::InverseEvenOdd);
        assert!(result.contains(Point::new(25.0, 25.0)), "B only");
        assert!(result.contains(Point::new(15.0, 15.0)), "A n B");
        assert!(!result.contains(Point::new(5.0, 5.0)), "A only");
        assert!(result.contains(Point::new(100.0, 100.0)), "outside both");

        // An empty inverse path is the whole plane: intersecting with it
        // returns the other operand's area.
        let mut everything = Path::new();
        everything.set_fill_type(FillType::InverseWinding);
        let result = op(&everything, &path_b, PathOp::Intersect).unwrap();
        assert!(result.contains(Point::new(25.0, 25.0)));
        assert!(!result.contains(Point::new(5.0, 5.0)));
    }

    #[test]
    fn test_simplify_inverse_fill_stays_inverse() {
        let mut inverse = overlapping_squares(FillType::InverseWinding);
        let result = simplify(&inverse).unwrap();
        assert_eq!(result.fill_type(), FillType::InverseEvenOdd);
        assert!(!result.contains(Point::new(15.0, 15.0)));
        assert!(result.contains(Point::new(100.0, 100.0)));

        inverse.reset();
        let result = simplify(&inverse).unwrap();
        assert!(result.is_empty());
        assert_eq!(result.fill_type(), FillType::InverseEvenOdd);
    }

    #[test]
    fn test_union_disjoint_mixed_fill_types_keeps_holes() {
        // Even-odd frame: outer square with a nested same-direction square
        // that even-odd turns into a hole.
        let mut b = PathBuilder::with_fill_type(FillType::EvenOdd);
        b.add_path(&rect_path(0.0, 0.0, 30.0));
        b.add_path(&rect_path(10.0, 10.0, 10.0));
        let frame = b.build();
        assert!(!frame.contains(Point::new(15.0, 15.0)));

        // A winding-filled square far away: bounds do not overlap. The result
        // must not re-fill the frame's hole by relabelling it as winding.
        let far = rect_path(100.0, 100.0, 10.0);
        let result = op(&frame, &far, PathOp::Union).unwrap();
        assert!(!result.contains(Point::new(15.0, 15.0)), "hole survives");
        assert!(result.contains(Point::new(5.0, 5.0)));
        assert!(result.contains(Point::new(105.0, 105.0)));
    }

    #[test]
    fn test_union_disjoint_same_fill_type_keeps_fill_type() {
        let mut b = PathBuilder::with_fill_type(FillType::EvenOdd);
        b.add_path(&rect_path(0.0, 0.0, 30.0));
        b.add_path(&rect_path(10.0, 10.0, 10.0));
        let frame = b.build();
        let mut far = rect_path(100.0, 100.0, 10.0);
        far.set_fill_type(FillType::EvenOdd);

        let result = op(&frame, &far, PathOp::Union).unwrap();
        assert_eq!(result.fill_type(), FillType::EvenOdd);
        assert!(!result.contains(Point::new(15.0, 15.0)), "hole survives");
        assert!(result.contains(Point::new(105.0, 105.0)));
    }

    #[test]
    fn test_non_finite_paths_are_rejected() {
        // Non-finite curves used to recurse without bound while flattening.
        for bad in [Scalar::INFINITY, Scalar::NAN] {
            let mut b = PathBuilder::new();
            b.move_to(0.0, 0.0);
            b.cubic_to(bad, 0.0, 0.0, 0.0, 1.0, 1.0);
            b.close();
            let cubic = b.build();
            assert!(simplify(&cubic).is_none());

            let mut b = PathBuilder::new();
            b.move_to(-5.0, -5.0);
            b.quad_to(bad, 0.0, 5.0, 5.0);
            b.line_to(-5.0, 5.0);
            b.close();
            let quad = b.build();
            let square = rect_path(-10.0, -10.0, 20.0);
            for kind in [PathOp::Union, PathOp::Intersect, PathOp::Difference] {
                assert!(op(&quad, &square, kind).is_none());
                assert!(op(&square, &quad, kind).is_none());
            }
        }
    }

    #[test]
    fn test_conic_with_huge_weight_is_resolved_not_poisoned() {
        // A finite weight this large used to flatten to inf/NaN points, which
        // the sweep-line backend asserts on (debug) or collapses (release).
        let mut b = PathBuilder::new();
        b.move_to(0.0, 0.0);
        b.conic_to(10.0, 0.0, 10.0, 10.0, 1.0e38);
        b.close();
        let wedge = b.build();
        assert_eq!(wedge.verbs()[1], crate::Verb::Conic);

        // The curve hugs its control polygon: the triangle (0,0) (10,0) (10,10).
        let simplified = simplify(&wedge).expect("finite geometry simplifies");
        assert!(simplified.points().iter().all(Point::is_finite));
        assert!(simplified.contains(Point::new(8.0, 2.0)));
        assert!(simplified.contains(Point::new(9.5, 0.5)));
        assert!(!simplified.contains(Point::new(2.0, 8.0)));

        let square = rect_path(5.0, -5.0, 10.0);
        let clipped = op(&wedge, &square, PathOp::Intersect).expect("op succeeds");
        assert!(clipped.contains(Point::new(8.0, 2.0)));
        assert!(!clipped.contains(Point::new(3.0, 1.0)));
        assert!(!clipped.contains(Point::new(12.0, 2.0)));
    }

    #[test]
    fn test_region_is_refused_for_non_finite_flattened_points() {
        let mut b = PathBuilder::new();
        b.move_to(0.0, 0.0);
        b.line_to(10.0, 0.0);
        b.line_to(10.0, 10.0);
        b.close();
        let triangle = b.build();
        assert_eq!(path_to_region(&triangle).map(|r| r.0.len()), Some(1));

        // `op`/`simplify` screen the path's own points first; the region
        // builder must independently refuse whatever flattening hands it.
        for bad in [Scalar::NAN, Scalar::INFINITY, Scalar::NEG_INFINITY] {
            let mut poisoned = triangle.clone();
            poisoned.points[1] = Point::new(bad, 0.0);
            assert!(path_to_region(&poisoned).is_none());
            assert!(simplify(&poisoned).is_none());
            assert!(op(&triangle, &poisoned, PathOp::Union).is_none());
        }
    }

    #[test]
    fn test_curve_flattening_depth_is_bounded() {
        // A huge (but finite) curve would need ~2^50 pieces at a 0.5-unit
        // tolerance; flattening is depth-limited instead.
        let mut b = PathBuilder::new();
        b.move_to(0.0, 0.0);
        b.cubic_to(1.0e30, 0.0, 1.0e30, 1.0e30, 0.0, 1.0e30);
        b.quad_to(-1.0e30, 5.0e29, 0.0, 0.0);
        b.close();
        let polys = path_to_polygons(&b.build(), OPS_FLATTEN_TOLERANCE);
        assert_eq!(polys.len(), 1);
        assert!(
            polys[0].points.len() <= 2 * 4096 + 1,
            "bounded flattening, got {} points",
            polys[0].points.len()
        );
    }

    // GAP-C4 regression: partial-overlap difference must carve out the
    // intersection, not return the unmodified subject.
    #[test]
    fn test_difference_partial_overlap() {
        let path_a = rect_path(0.0, 0.0, 20.0);
        let path_b = rect_path(10.0, 10.0, 20.0);

        let result = op(&path_a, &path_b, PathOp::Difference).expect("op returns Some");
        let polys = path_to_polygons(&result, 0.5);

        assert!(
            !polys.is_empty(),
            "A - B of partially overlapping rects must not be empty"
        );
        // (5, 5) is in A only — belongs in the result.
        assert!(
            polys_contain_probe(&polys, Point::new(5.0, 5.0)),
            "point in A \\ B (A only) should be in result"
        );
        // (15, 15) is in both A and B — must be carved out.
        assert!(
            !polys_contain_probe(&polys, Point::new(15.0, 15.0)),
            "point in A ∩ B should NOT be in A \\ B"
        );
        // (25, 25) is in B only — must not appear in A \ B.
        assert!(
            !polys_contain_probe(&polys, Point::new(25.0, 25.0)),
            "point only in B should not be in A \\ B"
        );
    }

    // GAP-C5 regression: intersection on a concave subject must not
    // degrade to the Sutherland-Hodgman answer.
    #[test]
    fn test_intersect_concave_polygons() {
        // L-shape: width 20, height 20, with a 10x10 corner cut out
        // of the top-right, leaving the horizontal arm y in [0, 10]
        // and the vertical arm x in [0, 10].
        let mut l = PathBuilder::new();
        l.move_to(0.0, 0.0);
        l.line_to(20.0, 0.0);
        l.line_to(20.0, 10.0);
        l.line_to(10.0, 10.0);
        l.line_to(10.0, 20.0);
        l.line_to(0.0, 20.0);
        l.close();
        let path_l = l.build();

        // Rect 5..25 in both axes — overlaps both arms of the L and
        // the cut-out corner.
        let path_r = rect_path(5.0, 5.0, 20.0);

        let result = op(&path_l, &path_r, PathOp::Intersect).expect("op returns Some");
        let polys = path_to_polygons(&result, 0.5);

        assert!(!polys.is_empty(), "L ∩ rect must not be empty");
        // (15, 7) is inside the L (horizontal arm, y<10) and inside
        // the rect (x>5, y>5) — should be in result.
        assert!(
            polys_contain_probe(&polys, Point::new(15.0, 7.0)),
            "point in both L and rect should be in L ∩ rect"
        );
        // (7, 15) is inside the L (vertical arm, x<10) and inside
        // the rect — should be in result.
        assert!(
            polys_contain_probe(&polys, Point::new(7.0, 15.0)),
            "point in vertical arm and rect should be in L ∩ rect"
        );
        // (15, 15) is in the cut-out corner of the L (OUTSIDE L)
        // but inside the rect — must NOT be in result. This is the
        // case Sutherland-Hodgman would get wrong.
        assert!(
            !polys_contain_probe(&polys, Point::new(15.0, 15.0)),
            "point in L's cut-out corner must not appear in L ∩ rect"
        );
    }

    // GAP-C4 regression: partial-overlap xor must produce a ring-
    // like region around the overlap, not the concatenation of the
    // two inputs.
    #[test]
    fn test_xor_partial_overlap() {
        let path_a = rect_path(0.0, 0.0, 20.0);
        let path_b = rect_path(10.0, 10.0, 20.0);

        let result = op(&path_a, &path_b, PathOp::Xor).expect("op returns Some");
        let polys = path_to_polygons(&result, 0.5);

        assert!(!polys.is_empty(), "A XOR B must not be empty");
        // (15, 15) is in both — must be excluded.
        assert!(
            !polys_contain_probe(&polys, Point::new(15.0, 15.0)),
            "A ∩ B region must not be in A XOR B"
        );
        // (5, 5) is in A only.
        assert!(
            polys_contain_probe(&polys, Point::new(5.0, 5.0)),
            "A-only region must be in A XOR B"
        );
        // (25, 25) is in B only.
        assert!(
            polys_contain_probe(&polys, Point::new(25.0, 25.0)),
            "B-only region must be in A XOR B"
        );
    }

    // GAP-C4 regression: ReverseDifference must actually subtract.
    #[test]
    fn test_reverse_difference_partial_overlap() {
        let path_a = rect_path(0.0, 0.0, 20.0);
        let path_b = rect_path(10.0, 10.0, 20.0);

        let result = op(&path_a, &path_b, PathOp::ReverseDifference).expect("op returns Some");
        let polys = path_to_polygons(&result, 0.5);

        // ReverseDifference is B \ A.
        // (25, 25) is in B only — must be in result.
        assert!(
            polys_contain_probe(&polys, Point::new(25.0, 25.0)),
            "point in B only should be in B \\ A"
        );
        // (15, 15) is in both — must be carved out.
        assert!(
            !polys_contain_probe(&polys, Point::new(15.0, 15.0)),
            "overlap region should not appear in B \\ A"
        );
        // (5, 5) is in A only — must be excluded.
        assert!(
            !polys_contain_probe(&polys, Point::new(5.0, 5.0)),
            "point only in A should not be in B \\ A"
        );
    }
}
