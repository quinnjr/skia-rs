//! Path tessellation for GPU rendering.
//!
//! This module provides algorithms for converting vector paths into triangle meshes
//! suitable for GPU rendering.

#![allow(
    clippy::suboptimal_flops,
    reason = "faithful port of Skia's fma-free reference arithmetic; mul_add's fused rounding diverges from Skia"
)]
#![allow(
    clippy::manual_midpoint,
    reason = "hot flattening/tessellation loops port Skia's SkScalarAve, (a + b) * 0.5, which stays in f32; f32::midpoint widens to f64 and gives the same result unless a + b overflows f32 (|coords| > ~1.7e38)"
)]

use crate::cast_util::{scalar_from_u32, scalar_from_usize, u32_from_usize};
use skia_rs_core::{Matrix, Point, Rect, Scalar};
use skia_rs_path::{Path, PathElement};

/// A vertex in a tessellated mesh.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
#[repr(C)]
pub struct TessVertex {
    /// Position.
    pub position: [f32; 2],
    /// UV coordinates (for texturing/gradients).
    pub uv: [f32; 2],
}

impl TessVertex {
    /// Create a new vertex.
    #[inline]
    #[must_use]
    pub const fn new(x: f32, y: f32, u: f32, v: f32) -> Self {
        Self {
            position: [x, y],
            uv: [u, v],
        }
    }

    /// Create a vertex from a point.
    #[inline]
    #[must_use]
    pub const fn from_point(p: Point) -> Self {
        Self {
            position: [p.x, p.y],
            uv: [0.0, 0.0],
        }
    }
}

/// Index type for tessellated meshes.
pub type TessIndex = u32;

/// A tessellated mesh ready for GPU rendering.
#[derive(Debug, Clone, Default)]
pub struct TessMesh {
    /// Vertices.
    pub vertices: Vec<TessVertex>,
    /// Indices (triangle list).
    pub indices: Vec<TessIndex>,
}

impl TessMesh {
    /// Create a new empty mesh.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Create a mesh with preallocated capacity.
    #[must_use]
    pub fn with_capacity(vertex_capacity: usize, index_capacity: usize) -> Self {
        Self {
            vertices: Vec::with_capacity(vertex_capacity),
            indices: Vec::with_capacity(index_capacity),
        }
    }

    /// Clear the mesh.
    pub fn clear(&mut self) {
        self.vertices.clear();
        self.indices.clear();
    }

    /// Check if empty.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.vertices.is_empty() || self.indices.is_empty()
    }

    /// Number of triangles.
    #[must_use]
    pub const fn triangle_count(&self) -> usize {
        self.indices.len() / 3
    }

    /// Add a vertex and return its index.
    pub fn add_vertex(&mut self, vertex: TessVertex) -> TessIndex {
        let idx = u32_from_usize(self.vertices.len());
        self.vertices.push(vertex);
        idx
    }

    /// Add a triangle by indices.
    pub fn add_triangle(&mut self, a: TessIndex, b: TessIndex, c: TessIndex) {
        self.indices.push(a);
        self.indices.push(b);
        self.indices.push(c);
    }

    /// Merge another mesh into this one.
    pub fn merge(&mut self, other: &Self) {
        let base_index = u32_from_usize(self.vertices.len());
        self.vertices.extend_from_slice(&other.vertices);
        self.indices
            .extend(other.indices.iter().map(|i| i + base_index));
    }
}

/// Tessellation quality settings.
#[derive(Debug, Clone, Copy)]
pub struct TessQuality {
    /// Maximum distance from curve to approximating line segment.
    pub tolerance: Scalar,
    /// Maximum number of subdivisions for curves.
    pub max_subdivisions: u32,
}

impl Default for TessQuality {
    fn default() -> Self {
        Self {
            tolerance: 0.25,
            max_subdivisions: 10,
        }
    }
}

impl TessQuality {
    /// Low quality (fast).
    pub const LOW: Self = Self {
        tolerance: 1.0,
        max_subdivisions: 5,
    };

    /// Medium quality.
    pub const MEDIUM: Self = Self {
        tolerance: 0.5,
        max_subdivisions: 8,
    };

    /// High quality.
    pub const HIGH: Self = Self {
        tolerance: 0.25,
        max_subdivisions: 10,
    };

    /// Very high quality (slow).
    pub const VERY_HIGH: Self = Self {
        tolerance: 0.1,
        max_subdivisions: 15,
    };
}

/// Upper bound on the number of segments a single curve is flattened into.
///
/// Matches Skia's `GrPathUtils::kMaxPointsPerCurve` (`1 << 10`). Curve
/// subdivision is tolerance-driven; this only guards against pathological
/// inputs (huge magnification) rather than being the normal limiter.
pub const MAX_POINTS_PER_CURVE: u32 = 1 << 10;

/// Number of line segments needed to flatten a curve whose control polygon
/// deviates `deviation` from its chord, to within `tolerance` (both in the
/// same space). Shared by fill/stroke tessellation and stencil-then-cover so
/// both flatten curves identically; bounded by [`MAX_POINTS_PER_CURVE`].
pub(crate) fn curve_segment_count(deviation: Scalar, tolerance: Scalar, min_steps: u32) -> u32 {
    let tolerance = tolerance.max(1e-4);
    crate::cast_util::u32_from_scalar_sat((deviation / tolerance).sqrt().ceil())
        .clamp(min_steps.max(1), MAX_POINTS_PER_CURVE)
}

/// Compute the maximum scale factor (largest singular value of the 2x2
/// linear part) of a view matrix — the Skia `SkMatrix::getMaxScale`
/// equivalent used by `GrPathUtils::scaleToleranceToSrc`.
#[must_use]
#[allow(
    clippy::many_single_char_names,
    reason = "a/b/c/d are the 2x2 linear-part matrix entries; single-letter names match the standard matrix notation"
)]
pub fn matrix_max_scale(m: &Matrix) -> Scalar {
    let a = m.scale_x();
    let b = m.skew_y();
    let c = m.skew_x();
    let d = m.scale_y();
    // Largest singular value of [[a, c], [b, d]].
    let aa = d.mul_add(d, c.mul_add(c, a.mul_add(a, b * b)));
    let det = a.mul_add(d, -(b * c));
    let disc = aa.mul_add(aa, -(4.0 * det * det)).max(0.0).sqrt();
    f32::midpoint(aa, disc).max(0.0).sqrt()
}

/// Stroke join style (how consecutive segments meet at a vertex).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum StrokeJoin {
    /// Sharp corner extended to a point, limited by the miter limit.
    #[default]
    Miter,
    /// Flat corner (chamfer).
    Bevel,
    /// Rounded corner (arc of radius half-width).
    Round,
}

/// Stroke cap style (how open contour ends are terminated).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum StrokeCap {
    /// Squared off exactly at the endpoint.
    #[default]
    Butt,
    /// Squared off half a stroke width beyond the endpoint.
    Square,
    /// Rounded (semicircle of radius half-width).
    Round,
}

/// Stroke styling: width, join, cap, and miter limit.
#[derive(Debug, Clone, Copy)]
pub struct StrokeStyle {
    /// Full stroke width.
    pub width: Scalar,
    /// Join style at interior vertices.
    pub join: StrokeJoin,
    /// Cap style at open contour ends.
    pub cap: StrokeCap,
    /// Miter limit: max ratio of miter length to half-width before a miter
    /// join falls back to bevel. Skia's default is 4.
    pub miter_limit: Scalar,
}

impl StrokeStyle {
    /// Create a style with the given width and Skia defaults (miter joins,
    /// butt caps, miter limit 4).
    #[must_use]
    pub const fn new(width: Scalar) -> Self {
        Self {
            width,
            join: StrokeJoin::Miter,
            cap: StrokeCap::Butt,
            miter_limit: 4.0,
        }
    }

    /// Builder: set the join style.
    #[must_use]
    pub const fn with_join(mut self, join: StrokeJoin) -> Self {
        self.join = join;
        self
    }

    /// Builder: set the cap style.
    #[must_use]
    pub const fn with_cap(mut self, cap: StrokeCap) -> Self {
        self.cap = cap;
        self
    }

    /// Builder: set the miter limit.
    #[must_use]
    pub const fn with_miter_limit(mut self, limit: Scalar) -> Self {
        self.miter_limit = limit;
        self
    }
}

/// Path tessellator.
pub struct PathTessellator {
    quality: TessQuality,
    /// Flattened points from current contour.
    contour_points: Vec<Point>,
    /// Max view-matrix scale used to convert the device-space tolerance to
    /// source space (`GrPathUtils::scaleToleranceToSrc`). 1.0 = identity.
    device_scale: Scalar,
}

impl PathTessellator {
    /// Create a new tessellator with default quality.
    #[must_use]
    pub fn new() -> Self {
        Self {
            quality: TessQuality::default(),
            contour_points: Vec::new(),
            device_scale: 1.0,
        }
    }

    /// Create a new tessellator with specified quality.
    #[must_use]
    pub const fn with_quality(quality: TessQuality) -> Self {
        Self {
            quality,
            contour_points: Vec::new(),
            device_scale: 1.0,
        }
    }

    /// Set the view matrix used for device-space flattening. Curves are
    /// flattened to a tolerance measured in *device* pixels: the source-space
    /// tolerance shrinks as the matrix magnifies, so a path drawn 10x larger
    /// gets ~10x finer subdivision (`GrPathUtils::scaleToleranceToSrc`).
    pub fn set_view_matrix(&mut self, matrix: &Matrix) {
        self.device_scale = matrix_max_scale(matrix).max(1e-4);
    }

    /// Source-space flattening tolerance: device tolerance divided by the
    /// view-matrix max scale, clamped to a small positive minimum.
    fn src_tolerance(&self) -> Scalar {
        (self.quality.tolerance / self.device_scale).max(1e-4)
    }

    /// Seed a fresh contour at `start` when the point list is empty.
    ///
    /// Implements `SkPath`'s post-`Close` rule: a drawing verb (line/curve)
    /// that follows a `Close` without an intervening `Move` begins a new
    /// contour at the previous contour's start point (the last move point).
    /// Without this the new contour would silently drop its first vertex.
    fn ensure_contour(&mut self, start: Point) {
        if self.contour_points.is_empty() {
            self.contour_points.push(start);
        }
    }

    /// Tessellate a path for filling.
    pub fn tessellate_fill(&mut self, path: &Path) -> TessMesh {
        let mut mesh = TessMesh::new();
        self.contour_points.clear();

        let mut current_point = Point::zero();
        let mut contour_start = Point::zero();

        for element in path {
            match element {
                PathElement::Move(p) => {
                    self.flush_contour(&mut mesh);
                    current_point = p;
                    contour_start = p;
                    self.contour_points.push(p);
                }
                PathElement::Line(p) => {
                    self.ensure_contour(contour_start);
                    self.contour_points.push(p);
                    current_point = p;
                }
                PathElement::Quad(ctrl, end) => {
                    self.ensure_contour(contour_start);
                    self.flatten_quad(current_point, ctrl, end);
                    current_point = end;
                }
                PathElement::Conic(ctrl, end, weight) => {
                    self.ensure_contour(contour_start);
                    self.flatten_conic(current_point, ctrl, end, weight);
                    current_point = end;
                }
                PathElement::Cubic(ctrl1, ctrl2, end) => {
                    self.ensure_contour(contour_start);
                    self.flatten_cubic(current_point, ctrl1, ctrl2, end);
                    current_point = end;
                }
                PathElement::Close => {
                    if current_point != contour_start {
                        self.contour_points.push(contour_start);
                    }
                    self.flush_contour(&mut mesh);
                    // Per SkPath, the next contour (if any drawing verb
                    // follows without a Move) starts at the close point.
                    current_point = contour_start;
                }
            }
        }

        // Flush any remaining contour
        self.flush_contour(&mut mesh);

        mesh
    }

    /// Flatten a path into a list of contours (each a polyline of points),
    /// applying the same curve flattening and post-`Close` seeding as
    /// [`Self::tessellate_fill`]. Used for fill-strategy classification.
    fn flatten_contours(&mut self, path: &Path) -> Vec<Vec<Point>> {
        let mut contours: Vec<Vec<Point>> = Vec::new();
        self.contour_points.clear();
        let mut current = Point::zero();
        let mut start = Point::zero();

        for element in path {
            match element {
                PathElement::Move(p) => {
                    if self.contour_points.len() >= 3 {
                        contours.push(std::mem::take(&mut self.contour_points));
                    } else {
                        self.contour_points.clear();
                    }
                    current = p;
                    start = p;
                    self.contour_points.push(p);
                }
                PathElement::Line(p) => {
                    self.ensure_contour(start);
                    self.contour_points.push(p);
                    current = p;
                }
                PathElement::Quad(ctrl, end) => {
                    self.ensure_contour(start);
                    self.flatten_quad(current, ctrl, end);
                    current = end;
                }
                PathElement::Conic(ctrl, end, weight) => {
                    self.ensure_contour(start);
                    self.flatten_conic(current, ctrl, end, weight);
                    current = end;
                }
                PathElement::Cubic(ctrl1, ctrl2, end) => {
                    self.ensure_contour(start);
                    self.flatten_cubic(current, ctrl1, ctrl2, end);
                    current = end;
                }
                PathElement::Close => {
                    if self.contour_points.len() >= 3 {
                        contours.push(std::mem::take(&mut self.contour_points));
                    } else {
                        self.contour_points.clear();
                    }
                    current = start;
                }
            }
        }
        if self.contour_points.len() >= 3 {
            contours.push(std::mem::take(&mut self.contour_points));
        }
        self.contour_points.clear();
        contours
    }

    /// Classify how a path's fill should be rasterized.
    ///
    /// Direct triangulation only produces a correct fill for a *single convex
    /// contour*. Multi-contour paths (holes) and non-convex contours require
    /// the winding/even-odd fill rule, which ear-clipping per contour cannot
    /// express (it would fill holes solid). Those must be routed through
    /// stencil-then-cover, so this returns [`FillStrategy::StencilCover`] for
    /// them. Matches the brief's minimum conforming approach.
    ///
    /// Inverse fill types always need stencil-then-cover: they paint the
    /// area *outside* the path, which a triangulation of the inside cannot
    /// express.
    pub fn classify_fill(&mut self, path: &Path) -> FillStrategy {
        if path.fill_type().is_inverse() {
            return FillStrategy::StencilCover;
        }
        let contours = self.flatten_contours(path);
        if contours.len() == 1 && polygon_is_convex(&contours[0]) {
            FillStrategy::DirectConvex
        } else {
            FillStrategy::StencilCover
        }
    }

    /// Tessellate a fill only when it is a single convex contour, for which
    /// direct triangulation is correct. Returns `None` when the path must be
    /// routed through stencil-then-cover (see [`Self::classify_fill`]).
    pub fn tessellate_fill_convex(&mut self, path: &Path) -> Option<TessMesh> {
        match self.classify_fill(path) {
            FillStrategy::DirectConvex => Some(self.tessellate_fill(path)),
            FillStrategy::StencilCover => None,
        }
    }

    /// Tessellate a path for stroking with the default style (miter joins,
    /// butt caps, miter limit 4).
    pub fn tessellate_stroke(&mut self, path: &Path, stroke_width: Scalar) -> TessMesh {
        self.tessellate_stroke_styled(path, &StrokeStyle::new(stroke_width))
    }

    /// Tessellate a path for stroking with an explicit [`StrokeStyle`]
    /// (join, cap, miter limit).
    pub fn tessellate_stroke_styled(&mut self, path: &Path, style: &StrokeStyle) -> TessMesh {
        let mut mesh = TessMesh::new();
        self.contour_points.clear();

        let mut current_point = Point::zero();
        let mut contour_start = Point::zero();

        for element in path {
            match element {
                PathElement::Move(p) => {
                    self.flush_stroke_contour(&mut mesh, style, false);
                    current_point = p;
                    contour_start = p;
                    self.contour_points.push(p);
                }
                PathElement::Line(p) => {
                    self.ensure_contour(contour_start);
                    self.contour_points.push(p);
                    current_point = p;
                }
                PathElement::Quad(ctrl, end) => {
                    self.ensure_contour(contour_start);
                    self.flatten_quad(current_point, ctrl, end);
                    current_point = end;
                }
                PathElement::Conic(ctrl, end, weight) => {
                    self.ensure_contour(contour_start);
                    self.flatten_conic(current_point, ctrl, end, weight);
                    current_point = end;
                }
                PathElement::Cubic(ctrl1, ctrl2, end) => {
                    self.ensure_contour(contour_start);
                    self.flatten_cubic(current_point, ctrl1, ctrl2, end);
                    current_point = end;
                }
                PathElement::Close => {
                    if current_point != contour_start {
                        self.contour_points.push(contour_start);
                    }
                    self.flush_stroke_contour(&mut mesh, style, true);
                    current_point = contour_start;
                }
            }
        }

        // Flush any remaining contour
        self.flush_stroke_contour(&mut mesh, style, false);

        mesh
    }

    /// Flatten a quadratic bezier curve.
    fn flatten_quad(&mut self, p0: Point, p1: Point, p2: Point) {
        let steps = self.quad_subdivisions(p0, p1, p2);
        for i in 1..=steps {
            let t = scalar_from_u32(i) / scalar_from_u32(steps);
            let p = Self::eval_quad(p0, p1, p2, t);
            self.contour_points.push(p);
        }
    }

    /// Flatten a conic curve.
    fn flatten_conic(&mut self, p0: Point, p1: Point, p2: Point, w: Scalar) {
        // For simplicity, treat conics as quadratics when w ≈ 1
        if (w - 1.0).abs() < 0.001 {
            self.flatten_quad(p0, p1, p2);
            return;
        }

        // Adaptively choose step count based on curve deviation.
        //
        // Like the quadratic heuristic, use the max distance from the
        // control point to the chord as a proxy for curvature. Multiply
        // by a weight-dependent factor: conics with large (or small)
        // weights deviate further from the chord than w = 1 quadratics
        // for the same control-point placement, so scale the deviation
        // up as the weight departs from 1.
        let base_d = Self::point_to_line_distance(p1, p0, p2);
        let weight_amp = 1.0 + (w - 1.0).abs().min(4.0);
        let d = base_d * weight_amp;
        let steps = crate::cast_util::u32_from_scalar_sat((d / self.src_tolerance()).sqrt().ceil())
            .clamp(2, MAX_POINTS_PER_CURVE);
        for i in 1..=steps {
            let t = scalar_from_u32(i) / scalar_from_u32(steps);
            let p = Self::eval_conic(p0, p1, p2, w, t);
            self.contour_points.push(p);
        }
    }

    /// Flatten a cubic bezier curve.
    fn flatten_cubic(&mut self, p0: Point, p1: Point, p2: Point, p3: Point) {
        let steps = self.cubic_subdivisions(p0, p1, p2, p3);
        for i in 1..=steps {
            let t = scalar_from_u32(i) / scalar_from_u32(steps);
            let p = Self::eval_cubic(p0, p1, p2, p3, t);
            self.contour_points.push(p);
        }
    }

    /// Calculate number of subdivisions for quadratic curve.
    ///
    /// Tolerance-driven (device-space): the count scales with the square root
    /// of the curve's deviation over the source-space tolerance, bounded only
    /// by `MAX_POINTS_PER_CURVE`. The old fixed `max_subdivisions` cap made
    /// magnified curves visibly faceted; it no longer limits curve flattening.
    fn quad_subdivisions(&self, p0: Point, p1: Point, p2: Point) -> u32 {
        let d = Self::point_to_line_distance(p1, p0, p2);
        crate::cast_util::u32_from_scalar_sat((d / self.src_tolerance()).sqrt().ceil())
            .clamp(1, MAX_POINTS_PER_CURVE)
    }

    /// Calculate number of subdivisions for cubic curve.
    fn cubic_subdivisions(&self, p0: Point, p1: Point, p2: Point, p3: Point) -> u32 {
        let d1 = Self::point_to_line_distance(p1, p0, p3);
        let d2 = Self::point_to_line_distance(p2, p0, p3);
        let d = d1.max(d2);
        crate::cast_util::u32_from_scalar_sat((d / self.src_tolerance()).sqrt().ceil())
            .clamp(1, MAX_POINTS_PER_CURVE)
    }

    /// Evaluate quadratic bezier at t.
    fn eval_quad(p0: Point, p1: Point, p2: Point, t: Scalar) -> Point {
        let mt = 1.0 - t;
        let mt2 = mt * mt;
        let t2 = t * t;
        Point::new(
            t2.mul_add(p2.x, (2.0 * mt * t).mul_add(p1.x, mt2 * p0.x)),
            t2.mul_add(p2.y, (2.0 * mt * t).mul_add(p1.y, mt2 * p0.y)),
        )
    }

    /// Evaluate conic at t.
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

    /// Evaluate cubic bezier at t.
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

    /// Calculate distance from point to line.
    pub(crate) fn point_to_line_distance(p: Point, line_start: Point, line_end: Point) -> Scalar {
        let dx = line_end.x - line_start.x;
        let dy = line_end.y - line_start.y;
        let len_sq = dx.mul_add(dx, dy * dy);
        if len_sq < 1e-10 {
            return (p.x - line_start.x).hypot(p.y - line_start.y);
        }
        let num = (p.x - line_start.x)
            .mul_add(dy, -((p.y - line_start.y) * dx))
            .abs();
        num / len_sq.sqrt()
    }

    /// Flush current contour for fill tessellation.
    ///
    /// Uses a proper ear-clipping triangulation that handles both convex and
    /// concave polygons. The classical O(n²) ear-clip algorithm (Meisters 1975):
    /// repeatedly find a triangle formed by three consecutive vertices that
    /// is (a) wound in the polygon's direction and (b) contains no other
    /// vertex, emit it, remove the middle vertex, and continue. This is
    /// correct for any simple polygon, including concave shapes like letter
    /// outlines. For self-intersecting polygons the output is still a valid
    /// triangulation of the positive-area regions under the winding rule.
    fn flush_contour(&mut self, mesh: &mut TessMesh) {
        if self.contour_points.len() < 3 {
            self.contour_points.clear();
            return;
        }

        // Drop coincident points: consecutive repeats (a zero-length `Line`,
        // a degenerate curve) and trailing copies of the first point (added
        // by `PathElement::Close`, or by a curve that ends on the contour
        // start). A repeated vertex has a different index from the ear's own
        // corners but lies exactly on them, so it used to block every ear
        // touching it; ear clipping then gave up and fan-filled the rest of
        // a concave contour, painting outside the path.
        dedup_ring(&mut self.contour_points);

        if self.contour_points.len() < 3 {
            self.contour_points.clear();
            return;
        }

        // Push vertices into the mesh up front; ear clipping emits indices.
        let base_idx = u32_from_usize(mesh.vertices.len());
        let vertices: Vec<TessVertex> = self
            .contour_points
            .iter()
            .map(|p| TessVertex::from_point(*p))
            .collect();
        mesh.vertices.extend(vertices);

        triangulate_contour(&self.contour_points, base_idx, mesh);
        self.contour_points.clear();
    }

    /// Flush current contour for stroke tessellation.
    ///
    /// Strokes each segment as an offset quad, then fills joins and end caps
    /// per the [`StrokeStyle`]. Miter joins extend the outer corner by
    /// `half_width / cos(theta/2)` and fall back to a bevel when that exceeds
    /// the miter limit; caps honor butt/square/round on open contours. The
    /// triangles are coverage-correct (they may overlap in the join interior,
    /// which is harmless for opaque/stencil rasterization).
    fn flush_stroke_contour(&mut self, mesh: &mut TessMesh, style: &StrokeStyle, closed: bool) {
        let pts = std::mem::take(&mut self.contour_points);
        stroke_contour(&pts, style, closed, self.src_tolerance(), mesh);
    }
}

/// Remove consecutive coincident points from a closed ring, including copies
/// of the first point at the end (the ring is implicitly closed).
fn dedup_ring(points: &mut Vec<Point>) {
    points.dedup_by(|current, previous| dist2(*previous, *current) <= 1e-12);
    while points.len() > 1 && dist2(points[0], points[points.len() - 1]) <= 1e-12 {
        points.pop();
    }
}

/// Stroke a flattened contour into triangles.
///
/// `tolerance` is the source-space flattening tolerance; it sets how finely
/// round joins and caps are subdivided (see [`round_fan_step`]). A width
/// that is not a positive finite number strokes nothing.
fn stroke_contour(
    raw: &[Point],
    style: &StrokeStyle,
    closed: bool,
    tolerance: Scalar,
    mesh: &mut TessMesh,
) {
    let hw = style.width * 0.5;
    // `!(hw > 0.0)` also rejects NaN, which `hw <= 0.0` let through to
    // poison every offset vertex; an infinite half-width has no finite
    // outline either.
    if !(hw > 0.0 && hw.is_finite()) {
        return;
    }
    let step = round_fan_step(hw, tolerance);

    // Drop non-finite points and consecutive duplicates so segment directions
    // are well-defined. A NaN/infinite coordinate (or two finite points whose
    // difference overflows to infinity) would otherwise yield a NaN direction,
    // which poisons every join/cap computed from it.
    let mut pts: Vec<Point> = Vec::with_capacity(raw.len());
    let mut finite_points = 0usize;
    for &p in raw {
        if !(p.x.is_finite() && p.y.is_finite()) {
            continue;
        }
        finite_points += 1;
        if pts.last().is_none_or(|q| {
            let d = dist2(*q, p);
            d.is_finite() && d > 1e-12
        }) {
            pts.push(p);
        }
    }
    // For a closed contour, drop a trailing duplicate of the first point.
    if closed && pts.len() > 1 && dist2(pts[0], *pts.last().unwrap()) <= 1e-12 {
        pts.pop();
    }
    let n = pts.len();
    if n < 2 {
        // A contour with no length. `SkStroke` still draws its caps when it
        // has a segment (`M p L p`, or any run of zero-length verbs) or is
        // closed (`M p Z`): a round cap gives a dot, a square cap a square,
        // both centred on the point, the square axis-aligned because a
        // zero-length segment is given the direction (1, 0). A lone `Move`
        // draws nothing, and neither does a butt cap.
        if let Some(&p) = pts.first()
            && (closed || finite_points >= 2)
        {
            emit_zero_length_caps(mesh, p, hw, style.cap, step);
        }
        return;
    }

    // Unit direction and left-normal for each segment.
    let seg_count = if closed { n } else { n - 1 };
    let mut dirs = Vec::with_capacity(seg_count);
    for s in 0..seg_count {
        let a = pts[s];
        let b = pts[(s + 1) % n];
        dirs.push(unit(sub(b, a)));
    }

    // Body quad for each segment.
    for s in 0..seg_count {
        let a = pts[s];
        let b = pts[(s + 1) % n];
        let nrm = left_normal(dirs[s]);
        emit_quad(
            mesh,
            offset(a, nrm, hw),
            offset(a, nrm, -hw),
            offset(b, nrm, -hw),
            offset(b, nrm, hw),
        );
    }

    // Joins at interior vertices (and the wrap vertex for closed contours).
    let join_start = usize::from(!closed);
    for (v, &p) in pts.iter().enumerate().skip(join_start) {
        // Incoming segment ends at vertex v; outgoing starts at v.
        let in_seg = (v + seg_count - 1) % seg_count;
        let out_seg = v % seg_count;
        if !closed && (v == 0 || v >= seg_count) {
            continue;
        }
        emit_join(mesh, p, dirs[in_seg], dirs[out_seg], hw, style, step);
    }

    // Caps on open contours.
    if !closed {
        // Start cap: outward tangent points backward along the first segment.
        emit_cap(mesh, pts[0], neg(dirs[0]), hw, style.cap, step);
        // End cap: outward tangent points forward along the last segment.
        emit_cap(mesh, pts[n - 1], dirs[seg_count - 1], hw, style.cap, step);
    }
}

#[inline]
fn sub(a: Point, b: Point) -> Point {
    Point::new(a.x - b.x, a.y - b.y)
}
#[inline]
fn neg(a: Point) -> Point {
    Point::new(-a.x, -a.y)
}
#[inline]
fn dist2(a: Point, b: Point) -> Scalar {
    let d = sub(a, b);
    d.x.mul_add(d.x, d.y * d.y)
}
#[inline]
fn unit(v: Point) -> Point {
    let len = v.x.hypot(v.y);
    if len < 1e-10 {
        Point::new(0.0, 0.0)
    } else {
        Point::new(v.x / len, v.y / len)
    }
}
#[inline]
fn left_normal(dir: Point) -> Point {
    Point::new(-dir.y, dir.x)
}
#[inline]
const fn offset(p: Point, dir: Point, amt: Scalar) -> Point {
    Point::new(dir.x.mul_add(amt, p.x), dir.y.mul_add(amt, p.y))
}

/// Wrap an angle (in radians) to `(-PI, PI]` in a single step, avoiding an
/// iterative `while` loop with a float comparison in its condition.
#[inline]
fn wrap_to_pi(angle: Scalar) -> Scalar {
    let two_pi = 2.0 * std::f32::consts::PI;
    two_pi.mul_add(-(angle / two_pi).round(), angle)
}

/// Emit two triangles for quad a-b-c-d (in order).
fn emit_quad(mesh: &mut TessMesh, a: Point, b: Point, c: Point, d: Point) {
    let ia = mesh.add_vertex(TessVertex::from_point(a));
    let ib = mesh.add_vertex(TessVertex::from_point(b));
    let ic = mesh.add_vertex(TessVertex::from_point(c));
    let id = mesh.add_vertex(TessVertex::from_point(d));
    mesh.add_triangle(ia, ib, ic);
    mesh.add_triangle(ia, ic, id);
}

fn emit_tri(mesh: &mut TessMesh, a: Point, b: Point, c: Point) {
    let ia = mesh.add_vertex(TessVertex::from_point(a));
    let ib = mesh.add_vertex(TessVertex::from_point(b));
    let ic = mesh.add_vertex(TessVertex::from_point(c));
    mesh.add_triangle(ia, ib, ic);
}

/// Fill the join at vertex `v` between two segment directions.
fn emit_join(
    mesh: &mut TessMesh,
    v: Point,
    d_in: Point,
    d_out: Point,
    hw: Scalar,
    style: &StrokeStyle,
    step: Scalar,
) {
    let n0 = left_normal(d_in);
    let n1 = left_normal(d_out);
    let turn = d_in.x.mul_add(d_out.y, -(d_in.y * d_out.x)); // z of cross(d_in, d_out)
    if !turn.is_finite() {
        return; // degenerate (non-finite) direction — nothing sensible to join
    }
    if turn.abs() < 1e-9 {
        // Parallel directions. Pointing the same way the segment quads
        // already meet flush. Pointing opposite ways the path doubles back
        // on itself (`M a L b L a`, or a closed two-point contour): the
        // segment quads coincide, a miter is beyond any limit and a bevel
        // has no area, but a round join is half a disc around the turning
        // point, on the far side (`SkStrokerPriv`'s `RoundJoiner` only
        // skips the *nearly straight* case).
        let reverses = d_in.x.mul_add(d_out.x, d_in.y * d_out.y) < 0.0;
        if reverses && style.join == StrokeJoin::Round {
            emit_cap(mesh, v, d_in, hw, StrokeCap::Round, step);
        }
        return;
    }

    // Bevel triangles fill the wedge between the two segment ends on both
    // offset sides (the inner side lies inside the overlap; harmless).
    emit_tri(mesh, v, offset(v, n0, hw), offset(v, n1, hw));
    emit_tri(mesh, v, offset(v, n0, -hw), offset(v, n1, -hw));

    match style.join {
        StrokeJoin::Bevel | StrokeJoin::Round => {
            if style.join == StrokeJoin::Round {
                emit_round_fan(mesh, v, n0, n1, hw, step);
            }
        }
        StrokeJoin::Miter => {
            // Miter length ratio = 1 / cos(theta/2), where the half-angle is
            // between the bisector and a segment normal.
            let m = unit(Point::new(n0.x + n1.x, n0.y + n1.y));
            let cos_half = m.x.mul_add(n0.x, m.y * n0.y);
            if cos_half.abs() > 1e-4 {
                let ratio = 1.0 / cos_half.abs();
                if ratio <= style.miter_limit {
                    // Extend only the *outer* corner to the miter tip. With
                    // `turn < 0` the path bends towards `-normal`, so the
                    // outer side is `+normal` (and vice versa). The inner
                    // tip is not part of the stroke: when the adjoining
                    // segments are shorter than the miter length it lies
                    // outside both segment bodies, so emitting it painted a
                    // spike on the inside of the corner.
                    let side = if turn < 0.0 { hw } else { -hw };
                    let tip = offset(v, m, side * ratio);
                    emit_tri(mesh, offset(v, n0, side), tip, offset(v, n1, side));
                }
                // else: exceeds miter limit -> bevel only (already emitted).
            }
        }
    }
}

/// Coarsest wedge of a round join or cap: 8 wedges per half turn. Narrow
/// strokes, where this is already well within tolerance, keep it.
const MAX_ROUND_FAN_STEP: Scalar = std::f32::consts::PI / 8.0;

/// Upper bound on the number of wedges in one round join or cap (at most
/// half a turn). It bounds the work per join whatever the width and
/// tolerance: beyond it (a half-width of roughly 3,300 tolerances) the
/// outline is as fine as it gets.
const MAX_ROUND_FAN_STEPS: u32 = 256;

/// Angle per wedge for a round join or cap of radius `hw` so that the chord
/// stays within `tolerance` of the arc: the sagitta of a wedge of angle
/// `s` is `hw * (1 - cos(s / 2))`, hence `s = 2 * acos(1 - tolerance / hw)`.
///
/// The result is never coarser than [`MAX_ROUND_FAN_STEP`] and never finer
/// than half a turn divided by [`MAX_ROUND_FAN_STEPS`]. `tolerance` is in
/// source units, i.e. already divided by the view scale, so a magnified
/// stroke is subdivided more finely just like magnified curves are.
fn round_fan_step(hw: Scalar, tolerance: Scalar) -> Scalar {
    let finest = std::f32::consts::PI / scalar_from_u32(MAX_ROUND_FAN_STEPS);
    if !(hw.is_finite() && tolerance.is_finite() && hw > 0.0 && tolerance > 0.0) {
        return MAX_ROUND_FAN_STEP;
    }
    if tolerance >= hw {
        return MAX_ROUND_FAN_STEP;
    }
    let step = 2.0 * (1.0 - tolerance / hw).acos();
    step.clamp(finest, MAX_ROUND_FAN_STEP)
}

/// Number of wedges for a sweep of `sweep` radians at `step` radians each.
fn round_fan_steps(sweep: Scalar, step: Scalar) -> u32 {
    crate::cast_util::u32_from_scalar_sat((sweep.abs() / step).ceil()).clamp(1, MAX_ROUND_FAN_STEPS)
}

/// Fill a round join/cap as a triangle fan from `v` sweeping between the two
/// offset normals at radius `hw`, in wedges of at most `step` radians.
fn emit_round_fan(mesh: &mut TessMesh, v: Point, n0: Point, n1: Point, hw: Scalar, step: Scalar) {
    let a0 = n0.y.atan2(n0.x);
    let a1 = n1.y.atan2(n1.x);
    // Sweep the shorter way around.
    let delta = wrap_to_pi(a1 - a0);
    if !(delta.is_finite() && hw.is_finite()) {
        return;
    }
    // |delta| <= PI; the clamp inside keeps the loop bounded whatever the
    // inputs.
    let steps = round_fan_steps(delta, step);
    for i in 0..steps {
        let t0 = delta.mul_add(scalar_from_u32(i) / scalar_from_u32(steps), a0);
        let t1 = delta.mul_add(scalar_from_u32(i + 1) / scalar_from_u32(steps), a0);
        let p0 = Point::new(t0.cos().mul_add(hw, v.x), t0.sin().mul_add(hw, v.y));
        let p1 = Point::new(t1.cos().mul_add(hw, v.x), t1.sin().mul_add(hw, v.y));
        emit_tri(mesh, v, p0, p1);
        // Mirror the fan to the opposite side for symmetric round joins.
        let p0m = Point::new(t0.cos().mul_add(-hw, v.x), t0.sin().mul_add(-hw, v.y));
        let p1m = Point::new(t1.cos().mul_add(-hw, v.x), t1.sin().mul_add(-hw, v.y));
        emit_tri(mesh, v, p1m, p0m);
    }
}

/// Emit an end cap at endpoint `p` whose outward tangent is `out_dir`. Round
/// caps use wedges of at most `step` radians.
fn emit_cap(
    mesh: &mut TessMesh,
    p: Point,
    out_dir: Point,
    hw: Scalar,
    cap: StrokeCap,
    step: Scalar,
) {
    let nrm = left_normal(out_dir);
    match cap {
        StrokeCap::Butt => {}
        StrokeCap::Square => {
            // Extend the stroke rectangle by half_width along the outward
            // tangent.
            let a = offset(p, nrm, hw);
            let b = offset(p, nrm, -hw);
            let a2 = offset(a, out_dir, hw);
            let b2 = offset(b, out_dir, hw);
            emit_quad(mesh, a, b, b2, a2);
        }
        StrokeCap::Round => {
            // Semicircle of radius half_width around the endpoint, sweeping
            // from +normal to -normal through the outward tangent.
            let start = nrm.y.atan2(nrm.x);
            let out_ang = out_dir.y.atan2(out_dir.x);
            // Sweep 180 degrees toward the outward direction.
            let dir_sign = {
                let d = wrap_to_pi(out_ang - start);
                if d >= 0.0 { 1.0 } else { -1.0 }
            };
            let steps = round_fan_steps(std::f32::consts::PI, step);
            for i in 0..steps {
                let t0 = (dir_sign * std::f32::consts::PI)
                    .mul_add(scalar_from_u32(i) / scalar_from_u32(steps), start);
                let t1 = (dir_sign * std::f32::consts::PI)
                    .mul_add(scalar_from_u32(i + 1) / scalar_from_u32(steps), start);
                let p0 = Point::new(t0.cos().mul_add(hw, p.x), t0.sin().mul_add(hw, p.y));
                let p1 = Point::new(t1.cos().mul_add(hw, p.x), t1.sin().mul_add(hw, p.y));
                emit_tri(mesh, p, p0, p1);
            }
        }
    }
}

/// Caps of a zero-length contour at `p`: a full disc of radius `hw` for a
/// round cap, an axis-aligned square of side `2 * hw` for a square cap and
/// nothing for a butt cap.
fn emit_zero_length_caps(mesh: &mut TessMesh, p: Point, hw: Scalar, cap: StrokeCap, step: Scalar) {
    if !hw.is_finite() {
        return;
    }
    // The two caps of a zero-length segment along +x: one facing each way.
    let forward = Point::new(1.0, 0.0);
    match cap {
        StrokeCap::Butt => {}
        StrokeCap::Square | StrokeCap::Round => {
            emit_cap(mesh, p, forward, hw, cap, step);
            emit_cap(mesh, p, neg(forward), hw, cap, step);
        }
    }
}

impl Default for PathTessellator {
    fn default() -> Self {
        Self::new()
    }
}

/// How a path's fill should be rasterized.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FillStrategy {
    /// A single convex contour: direct triangulation is correct and cheap.
    DirectConvex,
    /// Multiple contours and/or a non-convex contour: must be routed through
    /// stencil-then-cover so the fill rule and holes are honored.
    StencilCover,
}

/// Test whether a polygon (given as a closed point ring) is convex.
///
/// A polygon is convex iff every consecutive turn has the same sign **and**
/// the boundary winds around exactly once. The second condition matters: a
/// self-intersecting star such as a pentagram turns the same way at every
/// vertex but winds twice (total turning `4*PI`), and direct triangulation of
/// it is wrong. Collinear (zero-cross) triples that continue forward are
/// ignored; one that reverses direction (a zero-area spike) is not convex.
/// Fewer than 3 points is not a fillable polygon and returns false.
#[allow(
    clippy::many_single_char_names,
    reason = "a/b/c are triangle vertices in the standard geometry naming convention"
)]
fn polygon_is_convex(raw: &[Point]) -> bool {
    // Work on a ring without repeated consecutive points (a curve that ends
    // on the contour start leaves a duplicate of the first point at the end),
    // so every edge has a direction.
    let mut points: Vec<Point> = Vec::with_capacity(raw.len());
    for &p in raw {
        if !(p.x.is_finite() && p.y.is_finite()) {
            return false;
        }
        if points.last().is_none_or(|q| dist2(*q, p) > 1e-12) {
            points.push(p);
        }
    }
    if points.len() > 1 && dist2(points[0], points[points.len() - 1]) <= 1e-12 {
        points.pop();
    }

    let n = points.len();
    if n < 3 {
        return false;
    }
    let mut sign = 0i32;
    // Sum of signed exterior angles. For a simple closed polygon this is
    // exactly +/-2*PI; a ring that winds k times gives +/-2*PI*k.
    let mut total_turn: Scalar = 0.0;
    for i in 0..n {
        let a = points[i];
        let b = points[(i + 1) % n];
        let c = points[(i + 2) % n];
        let cross = triangle_cross(a, b, c);
        let e0 = sub(b, a);
        let e1 = sub(c, b);
        let dot = e0.x.mul_add(e1.x, e0.y * e1.y);
        total_turn += cross.atan2(dot);
        if cross.abs() < 1e-9 {
            if dot < 0.0 {
                // The boundary doubles back on itself (a zero-area spike).
                // Its +PI/-PI turns can cancel in the sum below, so reject
                // it outright, as Skia's convexity check does for a
                // backwards direction change.
                return false;
            }
            continue; // collinear and forward — does not affect the sign test
        }
        let s = if cross > 0.0 { 1 } else { -1 };
        if sign == 0 {
            sign = s;
        } else if s != sign {
            return false;
        }
    }
    if sign == 0 {
        return false; // every vertex collinear: zero-area, nothing to fill
    }
    // Winds exactly once. The sum is a multiple of 2*PI up to rounding, so a
    // generous tolerance still cleanly separates 2*PI from 0 and 4*PI.
    (total_turn.abs() - std::f32::consts::TAU).abs() < 1.0
}

/// Compute signed area of a polygon (positive = counter-clockwise).
fn polygon_signed_area(points: &[Point]) -> Scalar {
    let n = points.len();
    if n < 3 {
        return 0.0;
    }
    let mut area: Scalar = 0.0;
    for i in 0..n {
        let p = points[i];
        let q = points[(i + 1) % n];
        area += p.x.mul_add(q.y, -(q.x * p.y));
    }
    area * 0.5
}

/// Twice the signed area of triangle abc (sign gives orientation).
#[inline]
fn triangle_cross(a: Point, b: Point, c: Point) -> Scalar {
    (b.x - a.x).mul_add(c.y - a.y, -((b.y - a.y) * (c.x - a.x)))
}

/// Test whether point `p` lies inside triangle `abc` (with a tolerant
/// boundary that excludes the triangle's own vertices).
fn point_in_triangle(p: Point, a: Point, b: Point, c: Point) -> bool {
    let d1 = triangle_cross(p, a, b);
    let d2 = triangle_cross(p, b, c);
    let d3 = triangle_cross(p, c, a);
    let has_neg = d1 < 0.0 || d2 < 0.0 || d3 < 0.0;
    let has_pos = d1 > 0.0 || d2 > 0.0 || d3 > 0.0;
    !(has_neg && has_pos)
}

/// Triangulate one flattened, de-duplicated contour into `mesh`.
///
/// Returns the number of ear tests performed (vertex-in-triangle checks),
/// a work counter used to bound the cost of large inputs in tests.
///
/// A convex contour is fanned from its first vertex in O(n): every fan
/// triangle of a convex polygon turns the polygon's way, so the orientation
/// rule of [`ear_clip_triangulate`] holds. Only non-convex contours pay for
/// ear clipping, which is quadratic in the vertex count; callers that can
/// route those through stencil-then-cover (see
/// [`PathTessellator::classify_fill`]) never ear-clip at all.
fn triangulate_contour(points: &[Point], base_idx: TessIndex, mesh: &mut TessMesh) -> usize {
    if polygon_is_convex(points) {
        fan_triangulate(points, base_idx, mesh);
        return 0;
    }
    ear_clip_triangulate(points, base_idx, mesh)
}

/// Fan-triangulate a convex polygon from its first vertex.
///
/// Zero-area triangles (from collinear runs) are skipped.
fn fan_triangulate(points: &[Point], base_idx: TessIndex, mesh: &mut TessMesh) {
    for i in 1..points.len().saturating_sub(1) {
        if triangle_cross(points[0], points[i], points[i + 1]).abs() <= 1e-12 {
            continue;
        }
        mesh.add_triangle(
            base_idx,
            base_idx + u32_from_usize(i),
            base_idx + u32_from_usize(i + 1),
        );
    }
}

/// Ear-clip triangulation for an arbitrary simple polygon.
///
/// Writes triangles into `mesh` as indices offset by `base_idx`. The
/// algorithm is robust for concave polygons; it degenerates gracefully
/// (emits a fan) when no ear can be found, which only happens for
/// pathological self-intersecting input.
#[allow(
    clippy::many_single_char_names,
    reason = "a/b/c and ia/ib/ic are triangle vertices/indices in the standard geometry naming convention"
)]
#[allow(
    clippy::too_many_lines,
    reason = "ear-clipping is a single cohesive algorithm; splitting it up would obscure the control flow"
)]
fn ear_clip_triangulate(points: &[Point], base_idx: TessIndex, mesh: &mut TessMesh) -> usize {
    let n = points.len();
    let mut work = 0usize;
    if n < 3 {
        return work;
    }

    // Determine polygon orientation. Ears are the convex vertices relative
    // to the polygon's winding, so we flip the sense for clockwise input.
    let ccw = polygon_signed_area(points) >= 0.0;

    // Working list of polygon-index references. We remove indices as we
    // clip ears, but keep `points` untouched.
    let mut remaining: Vec<usize> = (0..n).collect();

    // Safety guard against infinite loops for self-intersecting input:
    // bound total iterations at ~2n² — finite, correct on simple polygons.
    let max_iters = 2 * n * n + 4;
    let mut iters = 0;

    while remaining.len() > 3 {
        iters += 1;
        if iters > max_iters {
            // Fall back to a fan over the remaining vertices. This matches
            // the original behaviour for truly degenerate input and keeps
            // the tessellator total — we never emit nothing.
            break;
        }

        let m = remaining.len();
        let mut ear_pos: Option<usize> = None;

        for i in 0..m {
            let ia = remaining[(i + m - 1) % m];
            let ib = remaining[i];
            let ic = remaining[(i + 1) % m];
            let a = points[ia];
            let b = points[ib];
            let c = points[ic];

            // Reflex check: ear must be convex in the polygon's winding.
            let cross = triangle_cross(a, b, c);
            let is_convex = if ccw { cross > 0.0 } else { cross < 0.0 };
            if !is_convex {
                continue;
            }

            // Ear check: no other polygon vertex lies inside triangle abc.
            let mut is_ear = true;
            for &other in &remaining {
                if other == ia || other == ib || other == ic {
                    continue;
                }
                // A vertex coincident with one of the ear's corners (a
                // repeated point, or a contour that touches itself there)
                // is not *inside* the ear and must not block it.
                let q = points[other];
                if q == a || q == b || q == c {
                    continue;
                }
                work += 1;
                if point_in_triangle(q, a, b, c) {
                    is_ear = false;
                    break;
                }
            }

            if is_ear {
                ear_pos = Some(i);
                break;
            }
        }

        match ear_pos {
            Some(i) => {
                let m = remaining.len();
                let ia = remaining[(i + m - 1) % m];
                let ib = remaining[i];
                let ic = remaining[(i + 1) % m];
                // Emit the triangle in the polygon's own winding order so
                // the front-face rule stays consistent with the source path.
                // An ear is by construction three *consecutive* vertices
                // turning the same way as the polygon, so (a, b, c) already
                // has the polygon's orientation for both CW and CCW input.
                mesh.add_triangle(
                    base_idx + u32_from_usize(ia),
                    base_idx + u32_from_usize(ib),
                    base_idx + u32_from_usize(ic),
                );
                remaining.remove(i);
            }
            None => {
                // No ear found. For a simple polygon this cannot happen, so
                // the input is self-intersecting. Fall back so we still
                // produce *some* triangulation rather than dropping the
                // contour silently.
                break;
            }
        }
    }

    if remaining.len() == 3 {
        let ia = remaining[0];
        let ib = remaining[1];
        let ic = remaining[2];
        let a = points[ia];
        let b = points[ib];
        let c = points[ic];
        let cross = triangle_cross(a, b, c);
        if cross.abs() > 1e-12 {
            // Same rule as the ears above: keep the polygon's orientation.
            // (a, b, c) is used as-is when it already turns the polygon's
            // way and flipped otherwise, so every emitted triangle shares
            // the sign of the polygon's signed area.
            if ccw == (cross > 0.0) {
                mesh.add_triangle(
                    base_idx + u32_from_usize(ia),
                    base_idx + u32_from_usize(ib),
                    base_idx + u32_from_usize(ic),
                );
            } else {
                mesh.add_triangle(
                    base_idx + u32_from_usize(ia),
                    base_idx + u32_from_usize(ic),
                    base_idx + u32_from_usize(ib),
                );
            }
        }
    } else if remaining.len() > 3 {
        // Fan fallback for degenerate input: preserves some coverage rather
        // than yielding an empty mesh.
        let ia = remaining[0];
        for w in remaining.windows(2).skip(1) {
            let ib = w[0];
            let ic = w[1];
            mesh.add_triangle(
                base_idx + u32_from_usize(ia),
                base_idx + u32_from_usize(ib),
                base_idx + u32_from_usize(ic),
            );
        }
    }
    work
}

/// Tessellate a rectangle.
#[must_use]
pub fn tessellate_rect(rect: Rect) -> TessMesh {
    let mut mesh = TessMesh::with_capacity(4, 6);

    let v0 = mesh.add_vertex(TessVertex::new(rect.left, rect.top, 0.0, 0.0));
    let v1 = mesh.add_vertex(TessVertex::new(rect.right, rect.top, 1.0, 0.0));
    let v2 = mesh.add_vertex(TessVertex::new(rect.right, rect.bottom, 1.0, 1.0));
    let v3 = mesh.add_vertex(TessVertex::new(rect.left, rect.bottom, 0.0, 1.0));

    mesh.add_triangle(v0, v1, v2);
    mesh.add_triangle(v0, v2, v3);

    mesh
}

/// Tessellate a rounded rectangle.
#[must_use]
#[allow(
    clippy::many_single_char_names,
    reason = "x/y/u/v are the standard position/UV coordinate names used throughout this module"
)]
pub fn tessellate_rounded_rect(rect: Rect, radius: Scalar, quality: TessQuality) -> TessMesh {
    let mut mesh = TessMesh::new();

    let r = radius.min(rect.width() * 0.5).min(rect.height() * 0.5);
    if r < 0.001 {
        return tessellate_rect(rect);
    }

    // Calculate number of segments for corners
    let segments = crate::cast_util::usize_from_scalar_sat(
        (std::f32::consts::PI * r / quality.tolerance).ceil(),
    )
    .clamp(4, MAX_POINTS_PER_CURVE as usize);

    let center = rect.center();
    let center_idx = mesh.add_vertex(TessVertex::new(center.x, center.y, 0.5, 0.5));

    let mut edge_vertices = Vec::new();

    // Top-left corner
    for i in 0..=segments {
        let angle = (scalar_from_usize(i) / scalar_from_usize(segments))
            .mul_add(std::f32::consts::FRAC_PI_2, std::f32::consts::PI);
        let x = r.mul_add(angle.cos(), rect.left + r);
        let y = r.mul_add(angle.sin(), rect.top + r);
        let u = (x - rect.left) / rect.width();
        let v = (y - rect.top) / rect.height();
        edge_vertices.push(mesh.add_vertex(TessVertex::new(x, y, u, v)));
    }

    // Top-right corner
    for i in 0..=segments {
        let angle = std::f32::consts::PI.mul_add(
            1.5,
            (scalar_from_usize(i) / scalar_from_usize(segments)) * std::f32::consts::FRAC_PI_2,
        );
        let x = r.mul_add(angle.cos(), rect.right - r);
        let y = r.mul_add(angle.sin(), rect.top + r);
        let u = (x - rect.left) / rect.width();
        let v = (y - rect.top) / rect.height();
        edge_vertices.push(mesh.add_vertex(TessVertex::new(x, y, u, v)));
    }

    // Bottom-right corner
    for i in 0..=segments {
        let angle =
            (scalar_from_usize(i) / scalar_from_usize(segments)) * std::f32::consts::FRAC_PI_2;
        let x = r.mul_add(angle.cos(), rect.right - r);
        let y = r.mul_add(angle.sin(), rect.bottom - r);
        let u = (x - rect.left) / rect.width();
        let v = (y - rect.top) / rect.height();
        edge_vertices.push(mesh.add_vertex(TessVertex::new(x, y, u, v)));
    }

    // Bottom-left corner
    for i in 0..=segments {
        let angle = (scalar_from_usize(i) / scalar_from_usize(segments))
            .mul_add(std::f32::consts::FRAC_PI_2, std::f32::consts::FRAC_PI_2);
        let x = r.mul_add(angle.cos(), rect.left + r);
        let y = r.mul_add(angle.sin(), rect.bottom - r);
        let u = (x - rect.left) / rect.width();
        let v = (y - rect.top) / rect.height();
        edge_vertices.push(mesh.add_vertex(TessVertex::new(x, y, u, v)));
    }

    // Create triangles from center to edge
    let n = edge_vertices.len();
    for i in 0..n {
        let next = (i + 1) % n;
        mesh.add_triangle(center_idx, edge_vertices[i], edge_vertices[next]);
    }

    mesh
}

/// Tessellate a circle.
#[must_use]
pub fn tessellate_circle(center: Point, radius: Scalar, quality: TessQuality) -> TessMesh {
    let mut mesh = TessMesh::new();

    let segments = crate::cast_util::usize_from_scalar_sat(
        (2.0 * std::f32::consts::PI * radius / quality.tolerance).ceil(),
    )
    .clamp(8, MAX_POINTS_PER_CURVE as usize);

    let center_idx = mesh.add_vertex(TessVertex::new(center.x, center.y, 0.5, 0.5));

    let mut edge_vertices = Vec::with_capacity(segments);
    for i in 0..segments {
        let angle =
            (scalar_from_usize(i) / scalar_from_usize(segments)) * 2.0 * std::f32::consts::PI;
        let x = radius.mul_add(angle.cos(), center.x);
        let y = radius.mul_add(angle.sin(), center.y);
        let u = 0.5f32.mul_add(angle.cos(), 0.5);
        let v = 0.5f32.mul_add(angle.sin(), 0.5);
        edge_vertices.push(mesh.add_vertex(TessVertex::new(x, y, u, v)));
    }

    for i in 0..segments {
        let next = (i + 1) % segments;
        mesh.add_triangle(center_idx, edge_vertices[i], edge_vertices[next]);
    }

    mesh
}

#[cfg(test)]
mod tests {
    use super::*;
    use skia_rs_path::{FillType, PathBuilder};

    #[test]
    #[allow(
        clippy::float_cmp,
        reason = "exact literal values, no accumulated error"
    )]
    fn test_tess_vertex() {
        let v = TessVertex::new(1.0, 2.0, 0.5, 0.5);
        assert_eq!(v.position, [1.0, 2.0]);
        assert_eq!(v.uv, [0.5, 0.5]);
    }

    #[test]
    fn test_tess_mesh() {
        let mut mesh = TessMesh::new();
        assert!(mesh.is_empty());

        let v0 = mesh.add_vertex(TessVertex::new(0.0, 0.0, 0.0, 0.0));
        let v1 = mesh.add_vertex(TessVertex::new(1.0, 0.0, 1.0, 0.0));
        let v2 = mesh.add_vertex(TessVertex::new(0.5, 1.0, 0.5, 1.0));
        mesh.add_triangle(v0, v1, v2);

        assert!(!mesh.is_empty());
        assert_eq!(mesh.triangle_count(), 1);
        assert_eq!(mesh.vertices.len(), 3);
        assert_eq!(mesh.indices.len(), 3);
    }

    #[test]
    fn test_tessellate_rect() {
        let rect = Rect::from_xywh(0.0, 0.0, 100.0, 50.0);
        let mesh = tessellate_rect(rect);
        assert_eq!(mesh.vertices.len(), 4);
        assert_eq!(mesh.indices.len(), 6);
        assert_eq!(mesh.triangle_count(), 2);
    }

    #[test]
    fn test_tessellate_circle() {
        let mesh = tessellate_circle(Point::new(50.0, 50.0), 25.0, TessQuality::MEDIUM);
        assert!(mesh.vertices.len() > 8);
        assert!(mesh.triangle_count() >= 8);
    }

    #[test]
    fn test_tessellate_rounded_rect() {
        let rect = Rect::from_xywh(0.0, 0.0, 100.0, 50.0);
        let mesh = tessellate_rounded_rect(rect, 10.0, TessQuality::MEDIUM);
        assert!(mesh.vertices.len() > 4);
        assert!(mesh.triangle_count() > 2);
    }

    #[test]
    fn test_path_tessellator_fill() {
        let mut tessellator = PathTessellator::new();
        let mut builder = PathBuilder::new();
        builder
            .move_to(0.0, 0.0)
            .line_to(100.0, 0.0)
            .line_to(100.0, 100.0)
            .line_to(0.0, 100.0)
            .close();
        let path = builder.build();

        let mesh = tessellator.tessellate_fill(&path);
        assert!(!mesh.is_empty());
        // 5 vertices: 4 corners + 1 close point (returns to start)
        assert!(mesh.vertices.len() >= 4);
        assert!(mesh.triangle_count() >= 2);
    }

    #[test]
    fn test_path_tessellator_stroke() {
        let mut tessellator = PathTessellator::new();
        let mut builder = PathBuilder::new();
        builder
            .move_to(0.0, 0.0)
            .line_to(100.0, 0.0)
            .line_to(100.0, 100.0);
        let path = builder.build();

        let mesh = tessellator.tessellate_stroke(&path, 2.0);
        assert!(!mesh.is_empty());
        assert!(mesh.vertices.len() >= 6);
    }

    #[test]
    fn test_quality_presets() {
        const { assert!(TessQuality::LOW.tolerance > TessQuality::HIGH.tolerance) };
        const { assert!(TessQuality::LOW.max_subdivisions < TessQuality::HIGH.max_subdivisions) };
    }

    fn rect_path() -> Path {
        let mut b = PathBuilder::new();
        b.move_to(0.0, 0.0)
            .line_to(10.0, 0.0)
            .line_to(10.0, 10.0)
            .line_to(0.0, 10.0)
            .close();
        b.build()
    }

    #[test]
    fn test_classify_fill_single_convex_direct() {
        let mut t = PathTessellator::new();
        assert_eq!(t.classify_fill(&rect_path()), FillStrategy::DirectConvex);
        assert!(t.tessellate_fill_convex(&rect_path()).is_some());
    }

    #[test]
    fn test_classify_fill_multi_contour_stencil() {
        // Two contours (outer + hole) must route to stencil-cover so the hole
        // stays a hole rather than being filled solid by per-contour ear-clip.
        let mut b = PathBuilder::new();
        b.move_to(0.0, 0.0)
            .line_to(30.0, 0.0)
            .line_to(30.0, 30.0)
            .line_to(0.0, 30.0)
            .close()
            .move_to(10.0, 10.0)
            .line_to(20.0, 10.0)
            .line_to(20.0, 20.0)
            .line_to(10.0, 20.0)
            .close();
        let path = b.build();
        let mut t = PathTessellator::new();
        assert_eq!(t.classify_fill(&path), FillStrategy::StencilCover);
        assert!(t.tessellate_fill_convex(&path).is_none());
    }

    #[test]
    fn test_classify_fill_inverse_convex_is_stencil() {
        // Regression (G1): an inverse fill covers everything *outside* the
        // path. Direct triangulation only covers the inside, so even a
        // single convex contour must go through stencil-then-cover.
        for ft in [FillType::InverseWinding, FillType::InverseEvenOdd] {
            let mut path = rect_path();
            path.set_fill_type(ft);
            let mut t = PathTessellator::new();
            assert_eq!(t.classify_fill(&path), FillStrategy::StencilCover, "{ft:?}");
            assert!(t.tessellate_fill_convex(&path).is_none(), "{ft:?}");
        }
    }

    fn regular_polygon(n: usize, r: Scalar) -> Vec<Point> {
        (0..n)
            .map(|i| {
                #[allow(clippy::cast_precision_loss, reason = "test polygon index")]
                let a = std::f32::consts::TAU * i as Scalar / n as Scalar;
                Point::new(r * a.cos(), r * a.sin())
            })
            .collect()
    }

    #[test]
    fn test_convex_contour_triangulation_is_linear() {
        // Regression (G2): ear clipping re-tests every remaining vertex for
        // every ear, which is quadratic even for a convex contour (a 100k
        // point circle took ~20 s). A convex contour is fanned in O(n).
        let n = 4000;
        let pts = regular_polygon(n, 1000.0);
        let mut mesh = TessMesh::new();
        mesh.vertices
            .extend(pts.iter().map(|p| TessVertex::from_point(*p)));
        let work = triangulate_contour(&pts, 0, &mut mesh);
        assert!(work <= 4 * n, "convex triangulation did {work} ear tests");
        assert_eq!(mesh.indices.len(), 3 * (n - 2));
        // Every triangle keeps the polygon's (CCW) orientation.
        for tri in mesh.indices.chunks(3) {
            let [a, b, c] = [tri[0], tri[1], tri[2]].map(|i| pts[i as usize]);
            assert!(triangle_cross(a, b, c) > 0.0);
        }
    }

    #[test]
    fn test_classify_fill_concave_stencil() {
        // A single non-convex (L-shaped) contour must route to stencil-cover.
        let mut b = PathBuilder::new();
        b.move_to(0.0, 0.0)
            .line_to(30.0, 0.0)
            .line_to(30.0, 10.0)
            .line_to(10.0, 10.0)
            .line_to(10.0, 30.0)
            .line_to(0.0, 30.0)
            .close();
        let path = b.build();
        let mut t = PathTessellator::new();
        assert_eq!(t.classify_fill(&path), FillStrategy::StencilCover);
    }

    #[test]
    fn test_device_scale_increases_curve_subdivision() {
        // Regression: device-space tolerance. Magnifying the view matrix must
        // yield finer curve flattening (more vertices), not a fixed cap.
        let mut b = PathBuilder::new();
        b.move_to(0.0, 0.0)
            .cubic_to(0.0, 100.0, 100.0, 100.0, 100.0, 0.0);
        let path = b.build();

        let mut t1 = PathTessellator::new();
        let n1 = t1.tessellate_fill(&path).vertices.len();

        let mut t10 = PathTessellator::new();
        t10.set_view_matrix(&Matrix::scale(10.0, 10.0));
        let n10 = t10.tessellate_fill(&path).vertices.len();

        assert!(
            n10 > n1,
            "magnified path should subdivide finer: {n1} vs {n10}"
        );
    }

    #[test]
    fn test_line_after_close_starts_at_last_move() {
        // Regression: a Line following Close without a Move begins a new
        // contour at the last move point. The second contour must therefore
        // be a full triangle, not a dropped-first-vertex degenerate.
        let mut b = PathBuilder::new();
        b.move_to(0.0, 0.0)
            .line_to(10.0, 0.0)
            .line_to(10.0, 10.0)
            .close()
            // No move_to here: per SkPath, these lines start a new contour at
            // (0,0) (the last move point).
            .line_to(0.0, 20.0)
            .line_to(20.0, 20.0);
        let path = b.build();

        let mut t = PathTessellator::new();
        let contours = t.flatten_contours(&path);
        assert_eq!(contours.len(), 2, "expected two contours");
        // The second contour must begin at the last move point (0,0), not at
        // its first explicit line vertex.
        assert_eq!(contours[1][0], Point::new(0.0, 0.0));
    }

    #[test]
    fn test_stroke_miter_vs_bevel_geometry() {
        // A sharp right-angle corner: the miter join extends the outer corner
        // beyond the bevel, so the miter mesh reaches farther from the vertex.
        let mut b = PathBuilder::new();
        b.move_to(0.0, 10.0).line_to(10.0, 10.0).line_to(10.0, 0.0);
        let path = b.build();

        let mut t = PathTessellator::new();
        let miter =
            t.tessellate_stroke_styled(&path, &StrokeStyle::new(4.0).with_join(StrokeJoin::Miter));
        let mut t2 = PathTessellator::new();
        let bevel =
            t2.tessellate_stroke_styled(&path, &StrokeStyle::new(4.0).with_join(StrokeJoin::Bevel));

        // Measure how far the outer corner extends along the join's outer
        // bisector ((1,1)/sqrt2) from the corner (10,10). Segment endpoints
        // project negatively, so this isolates the join geometry.
        let corner = Point::new(10.0, 10.0);
        let bx = std::f32::consts::FRAC_1_SQRT_2;
        let reach = |m: &TessMesh| {
            m.vertices
                .iter()
                .map(|v| (v.position[0] - corner.x).mul_add(bx, (v.position[1] - corner.y) * bx))
                .fold(f32::MIN, f32::max)
        };
        assert!(
            reach(&miter) > reach(&bevel) + 1e-3,
            "miter must reach farther than bevel at a sharp corner: {} vs {}",
            reach(&miter),
            reach(&bevel)
        );
    }

    #[test]
    fn test_stroke_square_cap_adds_geometry() {
        // A square cap extends the ends, producing more geometry than butt.
        let mut b = PathBuilder::new();
        b.move_to(0.0, 0.0).line_to(10.0, 0.0);
        let path = b.build();

        let mut t = PathTessellator::new();
        let butt =
            t.tessellate_stroke_styled(&path, &StrokeStyle::new(4.0).with_cap(StrokeCap::Butt));
        let mut t2 = PathTessellator::new();
        let square =
            t2.tessellate_stroke_styled(&path, &StrokeStyle::new(4.0).with_cap(StrokeCap::Square));
        assert!(square.triangle_count() > butt.triangle_count());

        // Square cap reaches at least half_width beyond the end (x = 12).
        let max_x = square
            .vertices
            .iter()
            .map(|v| v.position[0])
            .fold(0.0f32, f32::max);
        assert!(
            max_x >= 11.9,
            "square cap should extend past endpoint, got {max_x}"
        );
    }

    #[test]
    fn test_polygon_signed_area() {
        // CCW square
        let ccw = [
            Point::new(0.0, 0.0),
            Point::new(10.0, 0.0),
            Point::new(10.0, 10.0),
            Point::new(0.0, 10.0),
        ];
        assert!(polygon_signed_area(&ccw) > 0.0);
        // CW square
        let cw = [
            Point::new(0.0, 0.0),
            Point::new(0.0, 10.0),
            Point::new(10.0, 10.0),
            Point::new(10.0, 0.0),
        ];
        assert!(polygon_signed_area(&cw) < 0.0);
    }

    #[test]
    fn test_ear_clip_concave_l_shape() {
        // L-shaped hexagon (classic concave test): one vertex is reflex.
        // Outer contour (CCW): 6 vertices, 1 reflex → ear clip must emit
        // exactly 4 triangles, and no triangle may straddle the notch.
        //
        //  +----+
        //  |    |
        //  |    +--+
        //  |       |
        //  +-------+
        let pts = [
            Point::new(0.0, 0.0),
            Point::new(20.0, 0.0),
            Point::new(20.0, 10.0),
            Point::new(10.0, 10.0),
            Point::new(10.0, 20.0),
            Point::new(0.0, 20.0),
        ];
        let mut mesh = TessMesh::new();
        for p in &pts {
            mesh.add_vertex(TessVertex::from_point(*p));
        }
        ear_clip_triangulate(&pts, 0, &mut mesh);
        assert_eq!(mesh.triangle_count(), 4, "L-shape must emit n-2 triangles");

        // Sanity: none of the emitted triangles should cover the notch.
        // The notch is at x in (10, 20), y in (10, 20) — the point (15, 15)
        // must NOT lie inside any triangle we emitted.
        let notch = Point::new(15.0, 15.0);
        for tri in mesh.indices.chunks(3) {
            let a = pts[tri[0] as usize];
            let b = pts[tri[1] as usize];
            let c = pts[tri[2] as usize];
            assert!(
                !point_in_triangle(notch, a, b, c),
                "triangle ({a:?},{b:?},{c:?}) covers the concave notch"
            );
        }
    }

    #[test]
    fn test_ear_clip_u_shape_concave() {
        // U-shape: classic non-convex. Fan triangulation would emit
        // triangles that cross the opening; ear clipping must not.
        let pts = [
            Point::new(0.0, 0.0),
            Point::new(30.0, 0.0),
            Point::new(30.0, 30.0),
            Point::new(20.0, 30.0),
            Point::new(20.0, 10.0),
            Point::new(10.0, 10.0),
            Point::new(10.0, 30.0),
            Point::new(0.0, 30.0),
        ];
        let mut mesh = TessMesh::new();
        for p in &pts {
            mesh.add_vertex(TessVertex::from_point(*p));
        }
        ear_clip_triangulate(&pts, 0, &mut mesh);
        // 8 vertices → 6 triangles.
        assert_eq!(mesh.triangle_count(), 6);

        // Point in the middle of the opening must NOT be covered.
        let hole = Point::new(15.0, 20.0);
        for tri in mesh.indices.chunks(3) {
            let a = pts[tri[0] as usize];
            let b = pts[tri[1] as usize];
            let c = pts[tri[2] as usize];
            assert!(!point_in_triangle(hole, a, b, c));
        }
    }

    #[test]
    fn test_ear_clip_clockwise_input() {
        // Same L-shape but in CW order — the algorithm must still triangulate
        // it without choking on the flipped orientation.
        let pts = [
            Point::new(0.0, 0.0),
            Point::new(0.0, 20.0),
            Point::new(10.0, 20.0),
            Point::new(10.0, 10.0),
            Point::new(20.0, 10.0),
            Point::new(20.0, 0.0),
        ];
        let mut mesh = TessMesh::new();
        for p in &pts {
            mesh.add_vertex(TessVertex::from_point(*p));
        }
        ear_clip_triangulate(&pts, 0, &mut mesh);
        assert_eq!(mesh.triangle_count(), 4);
    }

    #[test]
    fn test_path_tessellator_concave_fill() {
        // Full integration test: concave L-path through the tessellator.
        let mut tessellator = PathTessellator::new();
        let mut builder = PathBuilder::new();
        builder
            .move_to(0.0, 0.0)
            .line_to(20.0, 0.0)
            .line_to(20.0, 10.0)
            .line_to(10.0, 10.0)
            .line_to(10.0, 20.0)
            .line_to(0.0, 20.0)
            .close();
        let path = builder.build();

        let mesh = tessellator.tessellate_fill(&path);
        // Six polygon vertices → four triangles.
        assert_eq!(mesh.triangle_count(), 4);
    }

    #[test]
    fn test_conic_adaptive_subdivision() {
        // Near-unit weight should degrade to the quadratic path (few steps
        // for a gentle curve). Large-weight conic should emit more steps.
        let mut t = PathTessellator::with_quality(TessQuality {
            tolerance: 0.25,
            max_subdivisions: 64,
        });
        t.contour_points.push(Point::new(0.0, 0.0));
        t.flatten_conic(
            Point::new(0.0, 0.0),
            Point::new(5.0, 5.0),
            Point::new(10.0, 0.0),
            3.0,
        );
        let heavy = t.contour_points.len();
        t.contour_points.clear();

        t.contour_points.push(Point::new(0.0, 0.0));
        t.flatten_conic(
            Point::new(0.0, 0.0),
            Point::new(5.0, 0.01),
            Point::new(10.0, 0.0),
            3.0,
        );
        let gentle = t.contour_points.len();

        assert!(
            heavy > gentle,
            "sharp conic ({heavy} steps) should emit more segments than a gentle one ({gentle} steps)"
        );
    }

    /// Signed area sum and per-triangle orientation of an emitted mesh.
    fn triangle_signs(pts: &[Point], mesh: &TessMesh) -> (usize, usize, f32) {
        let mut pos = 0;
        let mut neg = 0;
        let mut area = 0.0;
        for tri in mesh.indices.chunks(3) {
            let cross = triangle_cross(
                pts[tri[0] as usize],
                pts[tri[1] as usize],
                pts[tri[2] as usize],
            );
            if cross > 0.0 {
                pos += 1;
            } else if cross < 0.0 {
                neg += 1;
            }
            area = cross.mul_add(0.5, area);
        }
        (pos, neg, area)
    }

    #[test]
    fn test_ear_clip_preserves_polygon_winding() {
        // Regression: for clockwise input the ears used to be flipped to CCW
        // while the final triangle stayed CW, giving mixed winding. Every
        // triangle must share the sign of the polygon's signed area, and the
        // triangle areas must add up to the polygon area exactly.
        let ccw = [
            Point::new(0.0, 0.0),
            Point::new(20.0, 0.0),
            Point::new(20.0, 10.0),
            Point::new(10.0, 10.0),
            Point::new(10.0, 20.0),
            Point::new(0.0, 20.0),
        ];
        let mut cw = ccw;
        cw.reverse();

        for (pts, expect_positive) in [(ccw, true), (cw, false)] {
            let poly_area = polygon_signed_area(&pts);
            assert_eq!(poly_area > 0.0, expect_positive);

            let mut mesh = TessMesh::new();
            for p in &pts {
                mesh.add_vertex(TessVertex::from_point(*p));
            }
            ear_clip_triangulate(&pts, 0, &mut mesh);
            assert_eq!(mesh.triangle_count(), 4);

            let (pos, neg, area) = triangle_signs(&pts, &mesh);
            if expect_positive {
                assert_eq!((pos, neg), (4, 0), "CCW polygon -> all CCW triangles");
            } else {
                assert_eq!((pos, neg), (0, 4), "CW polygon -> all CW triangles");
            }
            assert!(
                (area - poly_area).abs() < 1e-3,
                "triangle areas {area} must sum to polygon area {poly_area}"
            );
        }
    }

    #[test]
    fn test_ear_clip_clockwise_quad_winding() {
        // The smallest case that showed the bug: one ear + the final triangle.
        let pts = [
            Point::new(0.0, 0.0),
            Point::new(0.0, 10.0),
            Point::new(10.0, 10.0),
            Point::new(10.0, 0.0),
        ];
        assert!(polygon_signed_area(&pts) < 0.0);
        let mut mesh = TessMesh::new();
        for p in &pts {
            mesh.add_vertex(TessVertex::from_point(*p));
        }
        ear_clip_triangulate(&pts, 0, &mut mesh);
        let (pos, neg, area) = triangle_signs(&pts, &mesh);
        assert_eq!((pos, neg), (0, 2));
        assert!((area + 100.0).abs() < 1e-3);
    }

    fn pentagram_path() -> Path {
        // Visit every second vertex of a regular pentagon: a {5/2} star.
        let mut b = PathBuilder::new();
        for k in 0..5u32 {
            let angle = scalar_from_u32(k * 2) * 2.0 * std::f32::consts::PI / 5.0;
            let (x, y) = (50.0 * angle.cos(), 50.0 * angle.sin());
            if k == 0 {
                b.move_to(x, y);
            } else {
                b.line_to(x, y);
            }
        }
        b.close();
        b.build()
    }

    #[test]
    fn test_classify_fill_pentagram_is_not_convex() {
        // Regression: every turn of a pentagram has the same sign, so the
        // turn-sign-only test called it convex and ear-clipped it. It winds
        // twice and must go through stencil-then-cover.
        let mut t = PathTessellator::new();
        assert_eq!(
            t.classify_fill(&pentagram_path()),
            FillStrategy::StencilCover
        );
        assert!(t.tessellate_fill_convex(&pentagram_path()).is_none());
    }

    #[test]
    fn test_classify_fill_collinear_spike_is_not_convex() {
        // Regression: a zero-area spike that doubles back on itself has two
        // reversal vertices whose +PI/-PI turns cancel, so the turn sum came
        // out at 2*PI and the contour was fanned from the spike tip, painting
        // outside the square. Skia treats a direction reversal as concave.
        let mut b = PathBuilder::new();
        b.move_to(0.0, 15.0)
            .line_to(0.0, 0.0)
            .line_to(10.0, 0.0)
            .line_to(10.0, 10.0)
            .line_to(0.0, 10.0)
            .line_to(0.0, 5.0)
            .close();
        let mut t = PathTessellator::new();
        assert_eq!(t.classify_fill(&b.build()), FillStrategy::StencilCover);
        // A collinear point that continues forward is still convex.
        let mut b = PathBuilder::new();
        b.move_to(0.0, 0.0)
            .line_to(5.0, 0.0)
            .line_to(10.0, 0.0)
            .line_to(10.0, 10.0)
            .line_to(0.0, 10.0)
            .close();
        assert_eq!(t.classify_fill(&b.build()), FillStrategy::DirectConvex);
    }

    #[test]
    fn test_polygon_is_convex_basic_shapes() {
        let square = [
            Point::new(0.0, 0.0),
            Point::new(10.0, 0.0),
            Point::new(10.0, 10.0),
            Point::new(0.0, 10.0),
        ];
        assert!(polygon_is_convex(&square));
        let mut reversed = square;
        reversed.reverse();
        assert!(polygon_is_convex(&reversed), "orientation must not matter");
        // A trailing duplicate of the first point is tolerated.
        let mut closed = square.to_vec();
        closed.push(square[0]);
        assert!(polygon_is_convex(&closed));
        // Collinear points have no area.
        let line = [
            Point::new(0.0, 0.0),
            Point::new(5.0, 0.0),
            Point::new(10.0, 0.0),
        ];
        assert!(!polygon_is_convex(&line));
        // Non-finite input is never "convex".
        let bad = [
            Point::new(0.0, 0.0),
            Point::new(f32::NAN, 0.0),
            Point::new(10.0, 10.0),
        ];
        assert!(!polygon_is_convex(&bad));
    }

    #[test]
    fn test_round_join_geometry_right_angle() {
        // A 90-degree corner sweeps PI/2 = 4 wedges of PI/8, mirrored: the
        // round join adds exactly 8 fan triangles over the bevel join, and
        // every fan vertex sits on the circle of radius half-width.
        let mut b = PathBuilder::new();
        b.move_to(0.0, 10.0).line_to(10.0, 10.0).line_to(10.0, 0.0);
        let path = b.build();

        let mut t = PathTessellator::new();
        let bevel =
            t.tessellate_stroke_styled(&path, &StrokeStyle::new(4.0).with_join(StrokeJoin::Bevel));
        let round =
            t.tessellate_stroke_styled(&path, &StrokeStyle::new(4.0).with_join(StrokeJoin::Round));
        assert_eq!(round.triangle_count(), bevel.triangle_count() + 8);

        let corner = Point::new(10.0, 10.0);
        for v in &round.vertices[bevel.vertices.len()..] {
            let d = (v.position[0] - corner.x).hypot(v.position[1] - corner.y);
            assert!(
                d < 1e-4 || (d - 2.0).abs() < 1e-4,
                "fan vertex must be the corner or on the radius-2 circle, got {d}"
            );
        }
    }

    #[test]
    fn test_round_join_non_finite_input_is_bounded() {
        // Regression: two finite points whose difference overflows to
        // infinity produced a NaN direction; the round-join sweep angle was
        // then NaN and became ~2^31 fan wedges (hang / OOM). The output must
        // be small and entirely finite.
        for coords in [
            [(-3e38, 0.0), (3e38, 0.0), (0.0, 10.0)],
            [(0.0, 0.0), (f32::INFINITY, 0.0), (0.0, 10.0)],
            [(0.0, 0.0), (f32::NAN, 5.0), (0.0, 10.0)],
        ] {
            let mut b = PathBuilder::new();
            b.move_to(coords[0].0, coords[0].1)
                .line_to(coords[1].0, coords[1].1)
                .line_to(coords[2].0, coords[2].1);
            let path = b.build();
            let mut t = PathTessellator::new();
            let style = StrokeStyle::new(4.0)
                .with_join(StrokeJoin::Round)
                .with_cap(StrokeCap::Round);
            let mesh = t.tessellate_stroke_styled(&path, &style);
            assert!(
                mesh.triangle_count() <= 64,
                "stroke of 3 points must stay small, got {}",
                mesh.triangle_count()
            );
            for v in &mesh.vertices {
                assert!(
                    v.position[0].is_finite() && v.position[1].is_finite(),
                    "non-finite vertex {:?}",
                    v.position
                );
            }
        }
    }

    #[test]
    fn test_emit_round_fan_nan_normals_emit_nothing() {
        let mut mesh = TessMesh::new();
        emit_round_fan(
            &mut mesh,
            Point::new(0.0, 0.0),
            Point::new(f32::NAN, 0.0),
            Point::new(0.0, 1.0),
            2.0,
            MAX_ROUND_FAN_STEP,
        );
        assert_eq!(mesh.triangle_count(), 0);
    }

    /// Largest distance by which the round-capped stroke of a horizontal
    /// segment falls short of the true cap circle around its end point.
    fn round_cap_deficit(tess: &mut PathTessellator, width: f32) -> f32 {
        let mut builder = skia_rs_path::PathBuilder::new();
        builder.move_to(0.0, 0.0).line_to(3.0 * width, 0.0);
        let style = StrokeStyle::new(width)
            .with_cap(StrokeCap::Round)
            .with_join(StrokeJoin::Round);
        let mesh = tess.tessellate_stroke_styled(&builder.build(), &style);
        let hw = width / 2.0;
        let end = 3.0 * width;
        // The cap outline is the fan vertices beyond the end point; the
        // polygon through them is closest to the centre at chord midpoints.
        let mut rim: Vec<(f32, f32)> = mesh
            .vertices
            .iter()
            .map(|v| (v.position[0] - end, v.position[1]))
            .filter(|(x, y)| *x >= -1e-3 * hw && (x.hypot(*y) - hw).abs() < 1e-3 * hw)
            .collect();
        rim.sort_by(|a, b| a.1.atan2(a.0).total_cmp(&b.1.atan2(b.0)));
        rim.dedup_by(|a, b| (a.0 - b.0).hypot(a.1 - b.1) < 1e-4 * hw);
        assert!(rim.len() >= 9, "cap rim has {} vertices", rim.len());
        rim.windows(2)
            .map(|w| hw - f32::midpoint(w[0].0, w[1].0).hypot(f32::midpoint(w[0].1, w[1].1)))
            .fold(0.0, f32::max)
    }

    #[test]
    fn test_round_caps_follow_tolerance_at_any_width() {
        // Regression: round caps and joins used 8 wedges per half turn
        // whatever the width, so a 1000-wide stroke was a 16-gon that fell
        // 8.7 units short of the circle with a tolerance of 0.25.
        let tolerance = TessQuality::default().tolerance;
        for width in [1.0f32, 20.0, 100.0, 400.0, 1000.0] {
            let deficit = round_cap_deficit(&mut PathTessellator::new(), width);
            assert!(
                deficit <= tolerance * 1.05,
                "width {width}: cap is {deficit} short of the circle"
            );
        }
        // A magnifying view matrix tightens the source-space tolerance.
        let mut zoomed = PathTessellator::new();
        zoomed.set_view_matrix(&Matrix::scale(10.0, 10.0));
        let deficit = round_cap_deficit(&mut zoomed, 100.0);
        assert!(deficit <= tolerance / 10.0 * 1.05, "zoomed: {deficit}");
    }

    #[test]
    fn test_round_fan_step_is_bounded() {
        // Narrow strokes keep the coarse step; nothing exceeds the cap.
        assert!((round_fan_step(1.0, 0.25) - MAX_ROUND_FAN_STEP).abs() < 1e-6);
        assert!((round_fan_step(0.1, 0.25) - MAX_ROUND_FAN_STEP).abs() < 1e-6);
        for (hw, tolerance) in [
            (1e9f32, 1e-4f32),
            (f32::MAX, 0.25),
            (5.0, 0.0),
            (5.0, f32::NAN),
            (f32::NAN, 0.25),
            (5.0, -1.0),
        ] {
            let step = round_fan_step(hw, tolerance);
            assert!(step.is_finite() && step > 0.0, "{hw} {tolerance}: {step}");
            assert!(round_fan_steps(std::f32::consts::PI, step) <= MAX_ROUND_FAN_STEPS);
        }
        // Per-join work is bounded for an absurd width.
        let mut builder = skia_rs_path::PathBuilder::new();
        builder
            .move_to(0.0, 0.0)
            .line_to(10.0, 0.0)
            .line_to(10.0, 10.0);
        let style = StrokeStyle::new(1e9)
            .with_cap(StrokeCap::Round)
            .with_join(StrokeJoin::Round);
        let mesh = PathTessellator::new().tessellate_stroke_styled(&builder.build(), &style);
        assert!(mesh.triangle_count() <= 4 * MAX_ROUND_FAN_STEPS as usize + 16);
    }

    #[test]
    fn test_non_finite_stroke_width_emits_nothing() {
        // Regression: NaN passed the `hw <= 0.0` test and infinity is not a
        // usable half-width; both produced non-finite vertices.
        let mut builder = skia_rs_path::PathBuilder::new();
        builder
            .move_to(0.0, 0.0)
            .cubic_to(30.0, 80.0, 60.0, -80.0, 90.0, 0.0);
        let path = builder.build();
        for width in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 0.0, -3.0] {
            for cap in [StrokeCap::Butt, StrokeCap::Round, StrokeCap::Square] {
                let style = StrokeStyle::new(width)
                    .with_cap(cap)
                    .with_join(StrokeJoin::Miter);
                let mesh = PathTessellator::new().tessellate_stroke_styled(&path, &style);
                assert!(mesh.is_empty(), "width {width} {cap:?}");
            }
        }
        // A huge but finite width still yields finite vertices.
        let mesh =
            PathTessellator::new().tessellate_stroke_styled(&path, &StrokeStyle::new(f32::MAX));
        assert!(
            mesh.vertices
                .iter()
                .all(|v| v.position.iter().all(|c| c.is_finite()))
        );
    }

    /// True if `p` is strictly inside triangle `tri` of `mesh`.
    fn strictly_inside(mesh: &TessMesh, tri: &[u32], p: Point) -> bool {
        let at = |i: u32| {
            let v = mesh.vertices[i as usize].position;
            Point::new(v[0], v[1])
        };
        let (a, b, c) = (at(tri[0]), at(tri[1]), at(tri[2]));
        let (d1, d2, d3) = (
            triangle_cross(p, a, b),
            triangle_cross(p, b, c),
            triangle_cross(p, c, a),
        );
        (d1 > 0.0 && d2 > 0.0 && d3 > 0.0) || (d1 < 0.0 && d2 < 0.0 && d3 < 0.0)
    }

    fn mesh_area(mesh: &TessMesh) -> f32 {
        let mut area = 0.0;
        for tri in mesh.indices.chunks(3) {
            let at = |i: u32| {
                let v = mesh.vertices[i as usize].position;
                Point::new(v[0], v[1])
            };
            area = triangle_cross(at(tri[0]), at(tri[1]), at(tri[2]))
                .abs()
                .mul_add(0.5, area);
        }
        area
    }

    #[test]
    fn test_concave_fill_with_repeated_point_stays_inside_path() {
        // Regression: an L-shape with a zero-length segment at its reflex
        // corner (1,1). The repeated vertex blocked every ear touching the
        // corner, ear clipping gave up and the fan fallback emitted
        // (2,1) (1,1) (1,2) -- a triangle lying entirely in the notch.
        let mut b = PathBuilder::new();
        b.move_to(2.0, 1.0)
            .line_to(1.0, 1.0)
            .line_to(1.0, 1.0)
            .line_to(1.0, 2.0)
            .line_to(0.0, 2.0)
            .line_to(0.0, 0.0)
            .line_to(2.0, 0.0)
            .close();
        let mesh = PathTessellator::new().tessellate_fill(&b.build());

        assert_eq!(mesh.vertices.len(), 6, "the repeated point is dropped");
        assert_eq!(mesh.triangle_count(), 4, "six vertices -> four triangles");
        assert!(
            (mesh_area(&mesh) - 3.0).abs() < 1e-4,
            "triangles must tile the L exactly (area 3), got {}",
            mesh_area(&mesh)
        );
        for notch in [
            Point::new(1.3, 1.3),
            Point::new(1.6, 1.2),
            Point::new(1.2, 1.6),
        ] {
            for tri in mesh.indices.chunks(3) {
                assert!(
                    !strictly_inside(&mesh, tri, notch),
                    "triangle {tri:?} covers the notch at {notch:?}"
                );
            }
        }
    }

    #[test]
    fn test_ear_clip_ignores_vertices_coincident_with_ear_corners() {
        // The same L with the duplicate left in place (as a contour that
        // touches itself would have): the triangulation must still cover
        // exactly the L and never fan across the notch.
        let pts = [
            Point::new(2.0, 1.0),
            Point::new(1.0, 1.0),
            Point::new(1.0, 1.0),
            Point::new(1.0, 2.0),
            Point::new(0.0, 2.0),
            Point::new(0.0, 0.0),
            Point::new(2.0, 0.0),
        ];
        let mut mesh = TessMesh::new();
        for p in &pts {
            mesh.add_vertex(TessVertex::from_point(*p));
        }
        ear_clip_triangulate(&pts, 0, &mut mesh);
        assert!(
            (mesh_area(&mesh) - 3.0).abs() < 1e-4,
            "area {}",
            mesh_area(&mesh)
        );
        for tri in mesh.indices.chunks(3) {
            assert!(!strictly_inside(&mesh, tri, Point::new(1.3, 1.3)));
        }
    }

    #[test]
    fn test_dedup_ring_drops_repeats_and_closing_copies() {
        let mut ring = vec![
            Point::new(0.0, 0.0),
            Point::new(0.0, 0.0),
            Point::new(4.0, 0.0),
            Point::new(4.0, 3.0),
            Point::new(4.0, 3.0),
            Point::new(0.0, 0.0),
            Point::new(0.0, 0.0),
        ];
        dedup_ring(&mut ring);
        assert_eq!(
            ring,
            vec![
                Point::new(0.0, 0.0),
                Point::new(4.0, 0.0),
                Point::new(4.0, 3.0)
            ]
        );
    }

    #[test]
    fn test_miter_join_extends_only_the_outer_corner() {
        // Regression: the miter tip was emitted on both sides. With segments
        // shorter than the miter length the inner tip (here (5,5) for the
        // corner (10,10)) lies outside both segment bodies.
        let mut b = PathBuilder::new();
        b.move_to(9.0, 10.0).line_to(10.0, 10.0).line_to(10.0, 9.0);
        let path = b.build();
        let stroke = |join| {
            PathTessellator::new()
                .tessellate_stroke_styled(&path, &StrokeStyle::new(10.0).with_join(join))
        };
        let miter = stroke(StrokeJoin::Miter);
        let bevel = stroke(StrokeJoin::Bevel);
        assert_eq!(
            miter.triangle_count(),
            bevel.triangle_count() + 1,
            "exactly one miter triangle (the outer one)"
        );

        // Signed reach along the outer bisector (1,1)/sqrt2 from the corner.
        let bx = std::f32::consts::FRAC_1_SQRT_2;
        let reach = |m: &TessMesh| {
            m.vertices
                .iter()
                .map(|v| (v.position[0] - 10.0).mul_add(bx, (v.position[1] - 10.0) * bx))
                .fold((f32::MAX, f32::MIN), |(lo, hi), d| (lo.min(d), hi.max(d)))
        };
        let (miter_lo, miter_hi) = reach(&miter);
        let (bevel_lo, bevel_hi) = reach(&bevel);
        // Outer tip at half-width * sqrt2 = 5 * 1.4142.
        let outer_tip = 5.0 * std::f32::consts::SQRT_2;
        assert!((miter_hi - outer_tip).abs() < 1e-3);
        assert!(miter_hi > bevel_hi + 1.0);
        assert!(
            (miter_lo - bevel_lo).abs() < 1e-4,
            "no vertex beyond the bevel on the inner side: {miter_lo} vs {bevel_lo}"
        );
        assert!(
            !miter
                .vertices
                .iter()
                .any(|v| (v.position[0] - 5.0).abs() < 1e-3 && (v.position[1] - 5.0).abs() < 1e-3),
            "inner miter tip (5,5) must not be emitted"
        );
    }

    /// True if any (non-degenerate) triangle of `mesh` contains `(x, y)`.
    #[allow(
        clippy::many_single_char_names,
        reason = "x/y are the sample point and a/b/c the triangle corners"
    )]
    fn covers(mesh: &TessMesh, x: f32, y: f32) -> bool {
        mesh.indices.as_chunks::<3>().0.iter().any(|tri| {
            let corner = |i: u32| {
                let v = mesh.vertices[i as usize].position;
                Point::new(v[0], v[1])
            };
            let (a, b, c) = (corner(tri[0]), corner(tri[1]), corner(tri[2]));
            triangle_cross(a, b, c).abs() > 1e-9 && point_in_triangle(Point::new(x, y), a, b, c)
        })
    }

    fn polyline(points: &[(f32, f32)], close: bool) -> Path {
        let mut builder = PathBuilder::new();
        builder.move_to(points[0].0, points[0].1);
        for &(x, y) in &points[1..] {
            builder.line_to(x, y);
        }
        if close {
            builder.close();
        }
        builder.build()
    }

    #[test]
    fn test_round_join_on_reversal_adds_half_disc() {
        // `M0,0 L10,0 L0,0`: the path doubles back at (10, 0). A round join
        // there is half a disc beyond the turning point; it used to be
        // skipped as a "straight" join because the cross product is zero.
        let path = polyline(&[(0.0, 0.0), (10.0, 0.0), (0.0, 0.0)], false);
        let round = StrokeStyle::new(4.0).with_join(StrokeJoin::Round);
        let mesh = PathTessellator::new().tessellate_stroke_styled(&path, &round);
        assert!(covers(&mesh, 11.5, 0.0), "tip of the round join");
        assert!(covers(&mesh, 11.0, 1.0), "inside the half disc");
        assert!(!covers(&mesh, 12.5, 0.0), "beyond the join radius");
        assert!(!covers(&mesh, 11.8, 1.8), "outside the disc corner");
        // The open ends keep their butt caps.
        assert!(!covers(&mesh, -0.5, 0.0));

        // Miter and bevel joins add nothing on a reversal.
        for join in [StrokeJoin::Miter, StrokeJoin::Bevel] {
            let style = StrokeStyle::new(4.0).with_join(join);
            let mesh = PathTessellator::new().tessellate_stroke_styled(&path, &style);
            assert!(!covers(&mesh, 10.5, 0.0), "{join:?}");
            assert!(covers(&mesh, 9.5, 1.5), "{join:?} keeps the body");
        }

        // A straight continuation is still left alone.
        let straight = polyline(&[(0.0, 0.0), (5.0, 0.0), (10.0, 0.0)], false);
        let mesh = PathTessellator::new().tessellate_stroke_styled(&straight, &round);
        assert_eq!(mesh.triangle_count(), 4);
    }

    #[test]
    fn test_closed_two_point_contour_round_join_is_a_capsule() {
        // `M0,0 L10,0 Z` reverses at both points: with round joins the
        // stroke is the capsule of radius 2 around the segment.
        let path = polyline(&[(0.0, 0.0), (10.0, 0.0)], true);
        let style = StrokeStyle::new(4.0).with_join(StrokeJoin::Round);
        let mesh = PathTessellator::new().tessellate_stroke_styled(&path, &style);
        for (x, y) in [
            (11.5, 0.0),
            (-1.5, 0.0),
            (5.0, 1.5),
            (-1.0, 1.0),
            (11.0, -1.0),
        ] {
            assert!(covers(&mesh, x, y), "({x}, {y}) is inside the capsule");
        }
        for (x, y) in [(12.5, 0.0), (-2.5, 0.0), (5.0, 2.5), (-1.8, 1.8)] {
            assert!(!covers(&mesh, x, y), "({x}, {y}) is outside the capsule");
        }
    }

    #[test]
    fn test_zero_length_contour_draws_round_and_square_caps() {
        // `M5,5 L5,5` (the usual way to draw a dot) and `M5,5 Z`.
        let mut segment = PathBuilder::new();
        segment.move_to(5.0, 5.0).line_to(5.0, 5.0);
        let segment = segment.build();
        let mut closed = PathBuilder::new();
        closed.move_to(5.0, 5.0).close();
        let closed = closed.build();

        for path in [&segment, &closed] {
            let round = StrokeStyle::new(4.0).with_cap(StrokeCap::Round);
            let mesh = PathTessellator::new().tessellate_stroke_styled(path, &round);
            for (x, y) in [(5.0, 5.0), (6.8, 5.0), (3.2, 5.0), (5.0, 6.8), (5.0, 3.2)] {
                assert!(covers(&mesh, x, y), "round dot covers ({x}, {y})");
            }
            for (x, y) in [(6.7, 6.7), (3.3, 3.3), (7.5, 5.0), (5.0, 2.5)] {
                assert!(!covers(&mesh, x, y), "round dot excludes ({x}, {y})");
            }

            let square = StrokeStyle::new(4.0).with_cap(StrokeCap::Square);
            let mesh = PathTessellator::new().tessellate_stroke_styled(path, &square);
            for (x, y) in [(5.0, 5.0), (6.8, 6.8), (3.2, 3.2), (6.8, 3.2), (3.2, 6.8)] {
                assert!(covers(&mesh, x, y), "square dot covers ({x}, {y})");
            }
            for (x, y) in [(7.5, 5.0), (5.0, 7.5), (2.5, 5.0), (5.0, 2.5)] {
                assert!(!covers(&mesh, x, y), "square dot excludes ({x}, {y})");
            }

            // A butt cap has no extent.
            let butt = StrokeStyle::new(4.0);
            let mesh = PathTessellator::new().tessellate_stroke_styled(path, &butt);
            assert!(mesh.is_empty());
        }
    }

    #[test]
    fn test_lone_move_and_degenerate_widths_draw_nothing() {
        // A `Move` with no segment and no `Close` is not a contour.
        let mut lone = PathBuilder::new();
        lone.move_to(5.0, 5.0);
        let lone = lone.build();
        // ... also when it trails a real contour.
        let mut trailing = PathBuilder::new();
        trailing
            .move_to(0.0, 0.0)
            .line_to(10.0, 0.0)
            .close()
            .move_to(50.0, 50.0);
        let trailing = trailing.build();
        for cap in [StrokeCap::Round, StrokeCap::Square] {
            let style = StrokeStyle::new(4.0).with_cap(cap);
            let mesh = PathTessellator::new().tessellate_stroke_styled(&lone, &style);
            assert!(mesh.is_empty(), "{cap:?}");
            let mesh = PathTessellator::new().tessellate_stroke_styled(&trailing, &style);
            assert!(!covers(&mesh, 50.0, 50.0), "{cap:?}");
        }

        // No dot for a zero, negative or non-finite width.
        let mut dot = PathBuilder::new();
        dot.move_to(5.0, 5.0).line_to(5.0, 5.0);
        let dot = dot.build();
        for width in [0.0, -4.0, f32::NAN, f32::INFINITY] {
            let style = StrokeStyle::new(width).with_cap(StrokeCap::Round);
            let mesh = PathTessellator::new().tessellate_stroke_styled(&dot, &style);
            assert!(
                mesh.vertices
                    .iter()
                    .all(|v| v.position.iter().all(|c| c.is_finite())),
                "width {width}"
            );
        }
    }
}
