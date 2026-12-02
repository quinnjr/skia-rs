# skia-rs-path Gap Analysis

**Date:** 2026-04-23
**Reviewer:** Claude (Opus 4.6)

## Summary

**Phase 3 status: COMPLETE**

- Total public functions reviewed: 106
- Total gaps found: 14
- **Critical gaps resolved: 6/6** (GAP-C4, C5 resolved in P7A via geo crate booleans)
- **Nice-to-have gaps resolved: 8/8** (GAP-N2, N3 resolved in P7B via adaptive flattening)
- **Overall resolution: 14/14, all resolved**

## Files Reviewed

- [x] lib.rs (29 lines) - module re-exports
- [x] path.rs (643 lines) - core Path type and iteration
- [x] builder.rs (523 lines) - PathBuilder for construction
- [x] ops.rs (650 lines) - boolean operations (union, intersect, difference, xor)
- [x] effects.rs (1144 lines) - path effects (dash, corner, discrete, trim, compose, sum, 1D/2D)
- [x] measure.rs (89 lines at the time; a complete stub then, implemented since - see GAP-C1) - arc length parameterization
- [x] svg.rs (472 lines) - SVG path string parsing
- [x] path_utils.rs (484 lines) - stroke to fill conversion

## Critical Gaps

### GAP-C1: PathMeasure (COMPLETE STUB)

**Status:** RESOLVED (Tasks 8-13 - PathMeasure fully implemented with adaptive curve flattening)

**Location:** `src/measure.rs`
**Issue:** Entire module is stubbed -- all methods return `None` or `0.0`
**Description:** PathMeasure provides arc length parameterization for paths, allowing
queries like "give me the point 50% along this path" or "extract a subsegment from
distance A to B". Currently non-functional. The `compute_lengths()` method sets
`total_length` to `0.0` unconditionally, and every query method (`get_point_at`,
`get_tangent_at`, `get_matrix_at`, `get_segment`) returns `None` after a bounds
check against the always-zero total_length (meaning the bounds check itself always
triggers the early return for any positive distance).

**Stubbed functions:**
- `compute_lengths()` - Sets total_length to 0.0, never populates contour_lengths
- `get_point_at(distance)` - Returns None (TODO comment on line 48)
- `get_tangent_at(distance)` - Returns None (TODO comment on line 58)
- `get_matrix_at(distance)` - Returns None (TODO comment on line 68)
- `get_segment(start, end)` - Returns None (TODO comment on line 78)

**Compiler warning:** `field 'path' is never read` on the stored path, confirming
that no method actually accesses the path data.

**Skia reference:**
- `skia/src/core/SkPathMeasure.cpp` (~500 lines)
- `skia/src/core/SkContourMeasure.cpp`
- `skia/src/core/SkGeometry.cpp` (curve evaluation)

**Algorithm required:**
1. Curve flattening: Convert Bezier curves to polylines with adaptive tolerance
2. Length computation: Build cumulative length table per contour
3. Point interpolation: Binary search cumulative table + linear interpolation within segment
4. Tangent calculation: Derivative evaluation at the located parameter
5. Matrix generation: Combine position + tangent into an affine transform
6. Segment extraction: Build new Path from distance range, splitting curves at boundaries

**Estimated effort:** 2-3 weeks (most complex gap in path crate)
**Dependencies:**
- Curve subdivision utilities (de Casteljau splitting at arbitrary t)
- Binary search helpers for cumulative distance table
**Priority:** HIGH - Blocks animation, path following, dashed path rendering
**Downstream impact:** `Path1DEffect::apply()` (line 800-839) calls `PathMeasure::new`,
`measure.length()`, `measure.get_point_at()`, and `measure.get_tangent_at()` -- all
of which silently fail, making Path1DEffect non-functional as well.
**Test data:** skia/tests/PathMeasureTest.cpp has reference test cases

---

### GAP-C2: TrimEffect::apply() is a no-op

**Status:** RESOLVED (Task 14 - TrimEffect uses PathMeasure::get_segment)

**Location:** `src/effects.rs:594-603`
**Issue:** `TrimEffect::apply()` returns `Some(path.clone())` unconditionally -- it
never trims anything.
**Description:** The comment on line 596-597 acknowledges this: "This is a simplified
implementation / A full implementation would use PathMeasure". Since PathMeasure
itself is stubbed (GAP-C1), the trim effect has no way to compute which portion of
the path to keep. The struct correctly stores `start`, `end`, and `mode` fields, and
validation in `new()` is correct, but `apply()` does no actual work.

**Skia reference:** `skia/src/effects/SkTrimPathEffect.cpp`
**Estimated effort:** 1-2 days (once PathMeasure is implemented)
**Dependencies:** GAP-C1 (PathMeasure)
**Priority:** HIGH - Required for path animation workflows (e.g., drawing-on effects)

---

### GAP-C3: Path1DEffect::apply() silently fails due to PathMeasure stub

**Status:** RESOLVED (auto-fixed by GAP-C1 - Path1DEffect already uses PathMeasure)

**Location:** `src/effects.rs:798-845`
**Issue:** The implementation is structurally correct but non-functional because it
depends on PathMeasure (GAP-C1). `measure.length()` always returns `0.0`, so the
`while distance < length` loop (line 815) never executes, and the function returns
an empty path (Some(builder.build()) with nothing added).

**Estimated effort:** 0 (fix falls out of GAP-C1 implementation)
**Dependencies:** GAP-C1 (PathMeasure)
**Priority:** HIGH - stamps/repeating patterns along a path are a core drawing feature

---

### GAP-C4: Boolean ops `subtract_polygon()` is incomplete

**Status:** RESOLVED (P7A — geo crate sweep-line booleans replace hand-rolled polygon clipping)

**Location (historical):** `src/ops.rs:530-552`
**Issue:** The `subtract_polygon()` function only handled the trivial case where the
clip fully contained the subject (returns empty). For partial overlaps, it returned
the unmodified subject polygon. The comments explicitly acknowledged the limitation.

**Impact:** `PathOp::Difference`, `PathOp::ReverseDifference`, and `PathOp::Xor` all
produced incorrect results when shapes partially overlapped.

**Resolution:** `polygon_difference`, `polygon_union`, `polygon_intersect`, and
`polygon_xor` now delegate to the [`geo`](https://docs.rs/geo) crate's
[`BooleanOps`](https://docs.rs/geo/latest/geo/algorithm/bool_ops/trait.BooleanOps.html)
trait, which implements a robust sweep-line algorithm that correctly handles
partial overlaps, concave inputs, holes, and self-intersecting polygons. The
old `subtract_polygon` and `intersect_convex_polygons` helpers have been
deleted. Regression tests in `ops::tests` exercise the previously-broken cases
(partial-overlap Difference / Xor / ReverseDifference, concave Intersect).

---

### GAP-C5: `intersect_convex_polygons()` only works for convex polygons

**Status:** RESOLVED (P7A — resolved together with GAP-C4 by switching to geo crate)

**Location (historical):** `src/ops.rs:476-528`
**Issue:** The Sutherland-Hodgman algorithm only produced correct results when
both input polygons were convex. General paths (circles, bezier shapes, any
concave polygon) produced incorrect intersection results when linearized into
concave polygons.

**Impact:** Any non-trivial `PathOp::Intersect` operation on real-world paths
was incorrect.

**Resolution:** Covered by GAP-C4's fix — `polygon_intersect` now calls
`geo::BooleanOps::intersection` on `MultiPolygon<f64>` representations of the
linearized inputs, which handles concave inputs correctly. The
`intersect_concave_polygons` regression test verifies that a point in an
L-shape's cut-out corner (inside the clip rectangle but outside the concave
subject) is correctly excluded from the result.

---

### GAP-C6: DashEffect does not handle curve segments correctly

**Status:** RESOLVED (Task 15 - DashEffect pre-flattens curves to lines)

**Location:** `src/effects.rs:224-260`
**Issue:** When the DashEffect encounters Quad, Conic, or Cubic path elements, it
subdivides them into fixed-step line approximations (8 steps for quads/conics, 12
for cubics) but does NOT apply the dash interval logic to those subdivided segments.
It only checks `if is_on` and draws all subdivision steps when on, skipping all when
off. This means dashes will never start or end in the middle of a curve segment --
the dash state only transitions at Line segment boundaries.

For short line segments the effect is passable, but for long curves a single dash
interval may need to start or stop partway through the curve.

**Skia reference:** `skia/src/effects/SkDashPathEffect.cpp` flattens curves first,
then applies dash logic to the resulting line segments uniformly.

**Estimated effort:** 3-5 days
**Priority:** MEDIUM-HIGH - Produces visibly incorrect output on curved paths

---

## Nice-to-Have Gaps

### GAP-N1: `Path::tight_bounds()` is identical to `bounds()`

**Status:** RESOLVED (Task 7 - tight_bounds uses quad/cubic extrema)

**Location:** `src/path.rs:513-517`
**Issue:** The comment says "For now, same as bounds (which already considers all
points)" but this is incorrect for curves. The tight bounds of a cubic Bezier curve
should be computed from the curve's extrema (roots of the derivative), not from the
control points. Control point bounds are an overestimate.

**Skia reference:** `SkPath::computeTightBounds()` in `skia/src/core/SkPath.cpp`
**Estimated effort:** 2-3 days (requires solving quadratic/cubic root finding)
**Priority:** LOW - bounds() is always a valid superset; tight_bounds() is an optimization

---

### GAP-N2: `Path::length()` uses control polygon approximation for curves

**Status:** ✅ RESOLVED (P7B)

**Location:** `src/path.rs:767-825`
**Issue:** For Quad/Conic curves, length was approximated as
`distance(start, ctrl) + distance(ctrl, end)` which is the control polygon length --
always an overestimate. For Cubic, it used
`distance(start, c1) + distance(c1, c2) + distance(c2, end)`. A more accurate
approach would use adaptive subdivision or Gauss-Legendre quadrature.

**Resolution:** Now uses `flatten_quad_adaptive`, `flatten_cubic_adaptive`, and
`flatten_conic_adaptive` from `flatten.rs` with a tolerance of 0.25 units. Each
curve is subdivided adaptively until the chord-midpoint deviation is below tolerance,
then the arc length is computed by summing the line segment lengths. For a
quarter-circle conic (radius 1, weight sqrt(2)/2), the computed length is within
0.05 of π/2. For a straight-line cubic (all control points collinear), the computed
length matches the chord length rather than the 3x-overestimate control polygon length.

---

### GAP-N3: `Path::contains()` uses fixed-step curve linearization

**Status:** ✅ RESOLVED (P7B)

**Location:** `src/path.rs:559-643`
**Issue:** Conic containment check (lines 461-476 in old version) ignored the weight parameter,
treating conics as quadratic beziers. The approximation used 8 steps for quads/conics
and 12 for cubics regardless of curve complexity. Adaptive subdivision based on
curvature would be more accurate.

**Resolution:** Now uses `flatten_quad_adaptive`, `flatten_cubic_adaptive`, and
`flatten_conic_adaptive` from `flatten.rs` with a tolerance of 0.1 units. Each
curve is subdivided adaptively, respecting the conic weight parameter, then the
ray-crossing count is computed over the resulting polyline segments. Test case
verifies that a point inside a quarter-circle conic (but outside the control
triangle) is correctly contained, and a point outside the arc is correctly excluded.

---

### GAP-N4: `Path::is_oval()` uses heuristic detection

**Status:** RESOLVED (Task 5 - verifies cardinal-point endpoints)

**Location:** `src/path.rs:278-285`
**Issue:** The check only counts verb types (4 cubics or 4 conics + move + close)
without verifying the control points actually form an ellipse. A path with 4 arbitrary
cubic segments and a close verb would incorrectly return `true`.

**Estimated effort:** 1 day
**Priority:** LOW - Rarely affects correctness in practice

---

### GAP-N5: `Path::convexity()` does not cache its result

**Status:** RESOLVED (Task 6 - cached via AtomicU8)

**Location:** `src/path.rs:288-319`
**Issue:** The method checks `self.convexity != PathConvexity::Unknown` at the start
but never stores the computed result back into `self.convexity`. The struct has the
field, and the method takes `&self` (not `&mut self`), so caching would require
interior mutability (Cell/RefCell) or changing the API. Each call recomputes from
scratch. Also, the convexity check only considers points, not the curve segments
between them.

**Estimated effort:** 1 day
**Priority:** LOW

---

### GAP-N6: Conic handling in `ops.rs` ignores weight

**Status:** RESOLVED (Task 4 - linearize_conic uses weighted rational form)

**Location:** `src/ops.rs:275-278`
**Issue:** When linearizing conics in `path_to_polygons()`, the weight parameter `w`
is captured but unused (compiler warning: `unused variable: w` on line 275). The conic
is treated as an unweighted quadratic. For weights far from 1.0 (e.g., exact circular
arcs with w = sqrt(2)/2), this produces noticeable geometric error.

**Estimated effort:** 1 day
**Priority:** LOW

---

### GAP-N7: `StrokeJoin::Round` in `path_utils.rs` is under-approximated

**Status:** RESOLVED (Task 3 - generates arc segments)

**Location:** `src/path_utils.rs:281-284`
**Issue:** The round join implementation uses a single averaged offset point instead of
generating an arc of line segments (as done for round caps on lines 390-406). This
produces a straight-line join rather than a curved one, defeating the purpose of
round joins.

**Estimated effort:** 1 day
**Priority:** MEDIUM - Round joins are visually common

---

### GAP-N8: `stroke_to_fill()` uses last contour's `is_closed` for all contours

**Status:** RESOLVED (Task 2 - is_closed tracked per contour)

**Location:** `src/path_utils.rs:109, 160-166`
**Issue:** The `is_closed` flag is updated in the iteration loop (line 149) but only
the final value is used when stroking all contours (line 165). If a path has multiple
contours with different open/closed states, only the last contour's state applies to
all of them. Each contour should track its own closed state.

**Estimated effort:** 0.5 days
**Priority:** MEDIUM - Bug for multi-contour paths

---

## Test Coverage Gaps

**Status (re-checked 2026-12):** resolved. The audit found path.rs,
builder.rs and measure.rs without any tests and ops.rs, effects.rs, svg.rs
and path_utils.rs with a handful each (about 14% of the public functions had
a test). Every module now has unit tests in the file itself (`#[cfg(test)]`),
including the cases the audit listed as missing: overlapping/partial boolean
operations, `apply()` of every path effect, smooth SVG commands and malformed
SVG input, caps/joins/miter limit and multi-contour strokes, and
`PathMeasure`.

## Implementation Notes

These notes are from the original audit; each is annotated with the current
state.

### Unused dependencies
Resolved. `arrayvec` and `proptest` were removed from `Cargo.toml`;
`thiserror` is optional and used; `serde` is optional (the feature derives
`Serialize`/`Deserialize` for the path enums and `PathElement`; `Path`
itself is not serializable yet).

### Compiler warnings
Resolved. The crate builds without warnings under the workspace lint set
(clippy pedantic + nursery with `-D warnings` in CI).

### Cascade effect from PathMeasure stub
PathMeasure (GAP-C1) has been implemented (it is no longer the 89-line stub
listed under "Files Reviewed"). The previously blocked downstream effects
are live:
- `TrimEffect::apply()` (GAP-C2) — uses `PathMeasure::get_segment`.
- `Path1DEffect::apply()` (GAP-C3) — iterates along the measured path.
- Path-animation / path-following APIs can now be built on top.

### Pattern: Fixed-step curve approximation
Resolved (GAP-N2/N3, P7B). The fixed 8/12-step subdivision the audit found
in `path.rs`, `effects.rs` and `path_utils.rs` was replaced by the shared
adaptive, tolerance-based flattening in `flatten.rs`
(`flatten_quad_adaptive`, `flatten_cubic_adaptive`,
`flatten_conic_adaptive`).

### Boolean ops architectural limitation
Resolved (GAP-C4/C5, P7A). The polygon-level containment checks and
Sutherland-Hodgman clipping the audit described could not handle concave
polygons or partial overlaps; `ops.rs` now delegates to the `geo` crate's
sweep-line `BooleanOps`. Curves are still flattened to polygons before the
operation, so results are polylines, not curves.

The cost of an operation grows with the number of intersections between
the flattened contours (quadratic in the worst case), and the backend's own
assertions on degenerate input are turned into a failed operation (`op` and
`simplify` return `None`). Callers with untrusted input should bound its
size; the canvas no longer uses a path operation to draw `StrokeAndFill`.

### Resolution scale and work limits of strokes and measures
`stroke_to_fill` and `PathMeasure::new` approximate curves for a path drawn
at its own scale (a quarter of a unit; a tenth for round joins and caps).
For a magnified path use `stroke_to_fill_bounded(path, params, res_scale,
max_segments)` and `PathMeasure::with_res_scale(path, res_scale)`: the
tolerances are divided by `res_scale` (Skia's `resScale`), clamped to
`1/1024..=1e5`. `TrimEffect`, `Path1DEffect` and `DiscreteEffect` do so in
`filter_path_culled`. `stroke_to_fill_bounded` also takes a segment
allowance and returns `Err(StrokeError::LimitExceeded)` as soon as the
flattened input plus the outline would exceed it, so a caller can refuse an
expensive stroke before the work is done.
`stroke_to_fill_culled` additionally takes the visible rectangle (path
coordinates) and builds only the part of the outline that can be seen.

## Recommendations

All six recommendations of the audit are done:

1. ~~**Implement PathMeasure**~~ — `PathMeasure` uses adaptive
   flattening and is consumed by `TrimEffect`, `Path1DEffect`,
   `Path::length`, and `Path::contains`.

2. ~~**Fix TrimEffect**~~ — resolved alongside GAP-C1.

3. ~~**Fix DashEffect curve handling**~~ (GAP-C6) — curves are flattened to
   lines before the dash logic is applied.

4. ~~**Fix stroke_to_fill multi-contour bug**~~ (GAP-N8) — `is_closed` is
   tracked per contour.

5. ~~**Fix round join approximation**~~ (GAP-N7) — round joins generate arc
   segments.

6. ~~**Improve boolean ops**~~ (GAP-C4/C5) — done in P7A. The `geo` crate's
   `BooleanOps` trait backs `polygon_union`, `polygon_intersect`,
   `polygon_difference`, and `polygon_xor`. Evaluated and adopted the
   existing library over reimplementing Bentley-Ottmann from scratch.
