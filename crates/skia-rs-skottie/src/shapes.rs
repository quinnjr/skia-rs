//! Shape layers for Lottie animations.
//!
//! This module handles shape layer elements:
//! - Rectangle
//! - Ellipse
//! - Path
//! - Polystar (star/polygon)
//! - Fill
//! - Stroke
//! - Gradient fill/stroke
//! - Group
//! - Trim paths
//! - Merge paths
//! - Repeater

#![allow(
    clippy::suboptimal_flops,
    reason = "faithful port of Skia's fma-free reference arithmetic; mul_add's fused rounding diverges from Skia"
)]

use crate::keyframe::{AnimatedProperty, KeyframeValue, PathData};
use crate::model::ShapeModel;
use crate::transform::Transform;
use skia_rs_core::{Color4f, Scalar};
use skia_rs_paint::{StrokeCap, StrokeJoin};
use skia_rs_path::{Path, PathBuilder};

/// Shape element types.
#[derive(Debug, Clone)]
pub enum Shape {
    /// Group of shapes.
    Group(ShapeGroup),
    /// Rectangle.
    Rectangle(RectangleShape),
    /// Ellipse.
    Ellipse(EllipseShape),
    /// Path.
    Path(PathShape),
    /// Polystar (star or polygon).
    Polystar(PolystarShape),
    /// Fill.
    Fill(FillShape),
    /// Stroke.
    Stroke(StrokeShape),
    /// Gradient fill.
    GradientFill(GradientFillShape),
    /// Gradient stroke.
    GradientStroke(GradientStrokeShape),
    /// Trim paths.
    TrimPath(TrimPathShape),
    /// Merge paths.
    MergePaths(MergePathsShape),
    /// Round corners.
    RoundCorners(RoundCornersShape),
    /// Repeater.
    Repeater(RepeaterShape),
    /// Transform.
    Transform(ShapeTransform),
}

impl Shape {
    /// Parse from Lottie shape model.
    #[must_use]
    pub fn from_lottie(model: &ShapeModel) -> Option<Self> {
        if model.hidden {
            return None;
        }

        match model.shape_type.as_str() {
            "gr" => Some(Self::Group(ShapeGroup::from_lottie(model))),
            "rc" => Some(Self::Rectangle(RectangleShape::from_lottie(model))),
            "el" => Some(Self::Ellipse(EllipseShape::from_lottie(model))),
            "sh" => Some(Self::Path(PathShape::from_lottie(model))),
            "sr" => Some(Self::Polystar(PolystarShape::from_lottie(model))),
            "fl" => Some(Self::Fill(FillShape::from_lottie(model))),
            "st" => Some(Self::Stroke(StrokeShape::from_lottie(model))),
            "gf" => Some(Self::GradientFill(GradientFillShape::from_lottie(model))),
            "gs" => Some(Self::GradientStroke(GradientStrokeShape::from_lottie(
                model,
            ))),
            "tm" => Some(Self::TrimPath(TrimPathShape::from_lottie(model))),
            "mm" => Some(Self::MergePaths(MergePathsShape::from_lottie(model))),
            "rd" => Some(Self::RoundCorners(RoundCornersShape::from_lottie(model))),
            "rp" => Some(Self::Repeater(RepeaterShape::from_lottie(model))),
            "tr" => Some(Self::Transform(ShapeTransform::from_lottie(model))),
            _ => None, // Unknown shape type
        }
    }
}

/// Group of shapes.
#[derive(Debug, Clone)]
pub struct ShapeGroup {
    /// Group name.
    pub name: String,
    /// Child shapes.
    pub shapes: Vec<Shape>,
    /// Group transform (usually the last "tr" item).
    pub transform: Option<Transform>,
}

impl ShapeGroup {
    /// Create a new empty group.
    #[must_use]
    pub fn new(name: &str) -> Self {
        Self {
            name: name.to_string(),
            shapes: Vec::new(),
            transform: None,
        }
    }

    /// Parse from Lottie model.
    #[must_use]
    pub fn from_lottie(model: &ShapeModel) -> Self {
        let mut group = Self::new(&model.name);

        for item in &model.items {
            if item.shape_type == "tr" {
                group.transform = Some(Transform::from_shape_lottie(item));
            } else if let Some(shape) = Shape::from_lottie(item) {
                group.shapes.push(shape);
            }
        }

        group
    }

    /// Build paths for this group at a specific frame.
    #[must_use]
    pub fn build_paths(&self, frame: Scalar) -> Vec<Path> {
        let mut paths = Vec::new();

        for shape in &self.shapes {
            match shape {
                Shape::Rectangle(rect) => {
                    if let Some(path) = rect.to_path(frame) {
                        paths.push(path);
                    }
                }
                Shape::Ellipse(ellipse) => {
                    if let Some(path) = ellipse.to_path(frame) {
                        paths.push(path);
                    }
                }
                Shape::Path(path_shape) => {
                    if let Some(path) = path_shape.to_path(frame) {
                        paths.push(path);
                    }
                }
                Shape::Polystar(star) => {
                    if let Some(path) = star.to_path(frame) {
                        paths.push(path);
                    }
                }
                Shape::Group(sub_group) => {
                    paths.extend(sub_group.build_paths(frame));
                }
                _ => {}
            }
        }

        paths
    }
}

/// Rectangle shape.
#[derive(Debug, Clone)]
pub struct RectangleShape {
    /// Shape name.
    pub name: String,
    /// Position.
    pub position: AnimatedProperty,
    /// Size.
    pub size: AnimatedProperty,
    /// Corner roundness.
    pub roundness: AnimatedProperty,
    /// Direction (1=clockwise, 3=counter-clockwise).
    pub direction: i32,
}

impl RectangleShape {
    /// Parse from Lottie model.
    pub fn from_lottie(model: &ShapeModel) -> Self {
        Self {
            name: model.name.clone(),
            position: model
                .position
                .as_ref()
                .map(AnimatedProperty::from_lottie)
                .unwrap_or_default(),
            size: model
                .size
                .as_ref()
                .map(AnimatedProperty::from_lottie)
                .unwrap_or_default(),
            roundness: model
                .roundness
                .as_ref()
                .map(AnimatedProperty::from_lottie)
                .unwrap_or_default(),
            direction: model
                .direction
                .as_ref()
                .and_then(super::model::DirectionOrDash::as_direction)
                .unwrap_or(1),
        }
    }

    /// Build a path at a specific frame.
    #[must_use]
    pub fn to_path(&self, frame: Scalar) -> Option<Path> {
        // Circular-arc corner constant (matches SkRRect's cubic-bezier
        // approximation of a quarter circle), not the coarser quadratic
        // approximation.
        const KAPPA: Scalar = 0.552_284_8;

        let pos = self
            .position
            .value_at(frame)
            .as_vec2()
            .unwrap_or([0.0, 0.0]);
        let size = self.size.value_at(frame).as_vec2().unwrap_or([0.0, 0.0]);
        let roundness = self.roundness.value_at(frame).as_scalar().unwrap_or(0.0);

        if size[0] <= 0.0 || size[1] <= 0.0 {
            return None;
        }

        let half_w = size[0] / 2.0;
        let half_h = size[1] / 2.0;
        let left = pos[0] - half_w;
        let top = pos[1] - half_h;

        let mut builder = PathBuilder::new();
        let right = left + size[0];
        let bottom = top + size[1];
        // "d": 3 => CCW, everything else (default 1) => CW, matching
        // upstream `RectangleGeometryAdapter` (Rectangle.cpp).
        let ccw = self.direction == 3;

        // The contour starts at the top-right corner (on the right edge,
        // just below the corner arc when rounded), as AE/lottie-web and
        // upstream's `setInitialPointIndex(2)` do. Trim paths and dashes
        // are measured from this point.
        if roundness > 0.0 {
            let r = roundness.min(half_w).min(half_h);
            let k = r * KAPPA;

            builder.move_to(right, top + r);
            if ccw {
                builder.cubic_to(right, top + r - k, right - r + k, top, right - r, top);
                builder.line_to(left + r, top);
                builder.cubic_to(left + r - k, top, left, top + r - k, left, top + r);
                builder.line_to(left, bottom - r);
                builder.cubic_to(left, bottom - r + k, left + r - k, bottom, left + r, bottom);
                builder.line_to(right - r, bottom);
                builder.cubic_to(
                    right - r + k,
                    bottom,
                    right,
                    bottom - r + k,
                    right,
                    bottom - r,
                );
            } else {
                builder.line_to(right, bottom - r);
                builder.cubic_to(
                    right,
                    bottom - r + k,
                    right - r + k,
                    bottom,
                    right - r,
                    bottom,
                );
                builder.line_to(left + r, bottom);
                builder.cubic_to(left + r - k, bottom, left, bottom - r + k, left, bottom - r);
                builder.line_to(left, top + r);
                builder.cubic_to(left, top + r - k, left + r - k, top, left + r, top);
                builder.line_to(right - r, top);
                builder.cubic_to(right - r + k, top, right, top + r - k, right, top + r);
            }
        } else {
            builder.move_to(right, top);
            if ccw {
                builder.line_to(left, top);
                builder.line_to(left, bottom);
                builder.line_to(right, bottom);
            } else {
                builder.line_to(right, bottom);
                builder.line_to(left, bottom);
                builder.line_to(left, top);
            }
        }

        builder.close();
        Some(builder.build())
    }
}

/// Ellipse shape.
#[derive(Debug, Clone)]
pub struct EllipseShape {
    /// Shape name.
    pub name: String,
    /// Position.
    pub position: AnimatedProperty,
    /// Size.
    pub size: AnimatedProperty,
    /// Direction.
    pub direction: i32,
}

impl EllipseShape {
    /// Parse from Lottie model.
    pub fn from_lottie(model: &ShapeModel) -> Self {
        Self {
            name: model.name.clone(),
            position: model
                .position
                .as_ref()
                .map(AnimatedProperty::from_lottie)
                .unwrap_or_default(),
            size: model
                .size
                .as_ref()
                .map(AnimatedProperty::from_lottie)
                .unwrap_or_default(),
            direction: model
                .direction
                .as_ref()
                .and_then(super::model::DirectionOrDash::as_direction)
                .unwrap_or(1),
        }
    }

    /// Build a path at a specific frame.
    #[must_use]
    pub fn to_path(&self, frame: Scalar) -> Option<Path> {
        let pos = self
            .position
            .value_at(frame)
            .as_vec2()
            .unwrap_or([0.0, 0.0]);
        let size = self.size.value_at(frame).as_vec2().unwrap_or([0.0, 0.0]);

        if size[0] <= 0.0 || size[1] <= 0.0 {
            return None;
        }

        let rx = size[0] / 2.0;
        let ry = size[1] / 2.0;
        let cx = pos[0];
        let cy = pos[1];

        // Approximate ellipse with 4 cubic bezier curves
        let k = 0.552_284_8; // (4/3) * tan(π/8)
        let kx = rx * k;
        let ky = ry * k;

        // The contour starts at the top (12 o'clock) and runs clockwise,
        // or counter-clockwise for "d": 3, as AE/lottie-web do. Trim paths
        // and dashes are measured from this point. `sx` mirrors the
        // horizontal direction of travel.
        let sx: Scalar = if self.direction == 3 { -1.0 } else { 1.0 };
        let (ex, ekx) = (rx * sx, kx * sx);

        let mut builder = PathBuilder::new();
        builder.move_to(cx, cy - ry);
        builder.cubic_to(cx + ekx, cy - ry, cx + ex, cy - ky, cx + ex, cy);
        builder.cubic_to(cx + ex, cy + ky, cx + ekx, cy + ry, cx, cy + ry);
        builder.cubic_to(cx - ekx, cy + ry, cx - ex, cy + ky, cx - ex, cy);
        builder.cubic_to(cx - ex, cy - ky, cx - ekx, cy - ry, cx, cy - ry);
        builder.close();

        Some(builder.build())
    }
}

/// Path shape (bezier path).
#[derive(Debug, Clone)]
pub struct PathShape {
    /// Shape name.
    pub name: String,
    /// Path data.
    pub path: AnimatedProperty,
    /// Direction (1 = as authored, 3 = reversed).
    pub direction: i32,
    /// Legacy (Bodymovin 4.x) `"closed": true` flag on the shape item,
    /// which closes the path even when its value carries no `"c"` flag.
    pub closed: bool,
}

impl PathShape {
    /// Parse from Lottie model.
    pub fn from_lottie(model: &ShapeModel) -> Self {
        Self {
            name: model.name.clone(),
            path: model
                .path
                .as_ref()
                .map(AnimatedProperty::from_lottie)
                .unwrap_or_default(),
            direction: model
                .direction
                .as_ref()
                .and_then(super::model::DirectionOrDash::as_direction)
                .unwrap_or(1),
            closed: model.closed,
        }
    }

    /// Build a path at a specific frame.
    ///
    /// `"d": 3` reverses the direction the outline is traversed in (which
    /// is what trim paths and dashes are measured along).
    #[must_use]
    pub fn to_path(&self, frame: Scalar) -> Option<Path> {
        let value = self.path.value_at(frame);

        match value {
            KeyframeValue::Path(mut path_data) => {
                path_data.closed |= self.closed;
                if self.direction == 3 {
                    path_data = path_data.reversed();
                }
                Some(path_data_to_path(&path_data))
            }
            _ => None,
        }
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

/// Upper bound on a polystar's point count. The count comes straight from
/// (possibly animated, possibly hostile) JSON; without a cap a value such
/// as 1e9 would allocate billions of path vertices.
const MAX_POLYSTAR_POINTS: i32 = 10_000;

/// Polystar shape (star or polygon).
#[derive(Debug, Clone)]
pub struct PolystarShape {
    /// Shape name.
    pub name: String,
    /// Position.
    pub position: AnimatedProperty,
    /// Number of points.
    pub points: AnimatedProperty,
    /// Outer radius.
    pub outer_radius: AnimatedProperty,
    /// Inner radius (for stars).
    pub inner_radius: AnimatedProperty,
    /// Outer roundness.
    pub outer_roundness: AnimatedProperty,
    /// Inner roundness (for stars).
    pub inner_roundness: AnimatedProperty,
    /// Star type (1=star, 2=polygon).
    pub star_type: i32,
    /// Rotation.
    pub rotation: AnimatedProperty,
    /// Direction.
    pub direction: i32,
}

impl PolystarShape {
    /// Parse from Lottie model.
    pub fn from_lottie(model: &ShapeModel) -> Self {
        Self {
            name: model.name.clone(),
            position: model
                .position
                .as_ref()
                .map(AnimatedProperty::from_lottie)
                .unwrap_or_default(),
            points: model
                .points
                .as_ref()
                .map(AnimatedProperty::from_lottie)
                .unwrap_or_default(),
            outer_radius: model
                .outer_radius
                .as_ref()
                .map(AnimatedProperty::from_lottie)
                .unwrap_or_default(),
            inner_radius: model
                .inner_radius
                .as_ref()
                .map(AnimatedProperty::from_lottie)
                .unwrap_or_default(),
            outer_roundness: model
                .outer_roundness
                .as_ref()
                .map(AnimatedProperty::from_lottie)
                .unwrap_or_default(),
            inner_roundness: model
                .inner_roundness
                .as_ref()
                .map(AnimatedProperty::from_lottie)
                .unwrap_or_default(),
            star_type: model.star_type.unwrap_or(1),
            rotation: model
                .roundness
                .as_ref()
                .map(AnimatedProperty::from_lottie)
                .unwrap_or_default(),
            direction: model
                .direction
                .as_ref()
                .and_then(super::model::DirectionOrDash::as_direction)
                .unwrap_or(1),
        }
    }

    /// An upper bound on the number of vertices [`PolystarShape::to_path`]
    /// builds at `frame` (`0` when it builds nothing).
    pub(crate) fn vertex_bound_at(&self, frame: Scalar) -> usize {
        let points = self.points.value_at(frame).as_scalar().unwrap_or(5.0);
        let n = skia_rs_core::cast::round_to_i32(points);
        if n < 3 {
            return 0;
        }
        let n = usize::try_from(n.min(MAX_POLYSTAR_POINTS)).unwrap_or(0);
        if self.star_type == 1 { n * 2 } else { n }
    }

    /// Build a path at a specific frame.
    #[must_use]
    pub fn to_path(&self, frame: Scalar) -> Option<Path> {
        let pos = self
            .position
            .value_at(frame)
            .as_vec2()
            .unwrap_or([0.0, 0.0]);
        let points = self.points.value_at(frame).as_scalar().unwrap_or(5.0);
        let outer_r = self
            .outer_radius
            .value_at(frame)
            .as_scalar()
            .unwrap_or(100.0);
        let inner_r = self
            .inner_radius
            .value_at(frame)
            .as_scalar()
            .unwrap_or(50.0);
        let rotation = self.rotation.value_at(frame).as_scalar().unwrap_or(0.0);

        let n = skia_rs_core::cast::round_to_i32(points);
        if n < 3 {
            return None;
        }
        let n = n.min(MAX_POLYSTAR_POINTS);

        let rot_rad = (rotation - 90.0).to_radians();

        let is_star = self.star_type == 1;
        let step_count = if is_star { n * 2 } else { n };
        let steps = skia_rs_core::cast::scalar_from_i32(step_count);
        // "d": 3 walks the outline counter-clockwise.
        let dir: Scalar = if self.direction == 3 { -1.0 } else { 1.0 };
        let angle_step = std::f32::consts::TAU / steps * dir;

        // Roundness (percent) turns each vertex into a smooth point whose
        // tangents run along the circle through it, as lottie-web's
        // `StarShapeProperty` does: the tangent length is the roundness
        // fraction of the arc between neighbouring vertices (half of it for
        // a star, a quarter for a polygon).
        let roundness = |property: &AnimatedProperty| -> Scalar {
            let percent = property.value_at(frame).as_scalar().unwrap_or(0.0);
            if percent.is_finite() {
                percent / 100.0
            } else {
                0.0
            }
        };
        let outer_round = roundness(&self.outer_roundness);
        let inner_round = if is_star {
            roundness(&self.inner_roundness)
        } else {
            0.0
        };
        let arc_divisor = if is_star { 2.0 } else { 4.0 };
        let tangent_length = |radius: Scalar, round: Scalar| -> Scalar {
            std::f32::consts::TAU * radius / (steps * arc_divisor) * round * dir
        };

        let count = usize::try_from(step_count).unwrap_or(0);
        let mut data = PathData {
            vertices: Vec::with_capacity(count),
            in_tangents: Vec::with_capacity(count),
            out_tangents: Vec::with_capacity(count),
            closed: true,
        };
        for i in 0..step_count {
            let angle = angle_step.mul_add(skia_rs_core::cast::scalar_from_i32(i), rot_rad);
            let inner = is_star && i % 2 == 1;
            let (radius, round) = if inner {
                (inner_r, inner_round)
            } else {
                (outer_r, outer_round)
            };
            let (sin, cos) = angle.sin_cos();
            data.vertices
                .push([cos.mul_add(radius, pos[0]), sin.mul_add(radius, pos[1])]);
            // Unit tangent of the circle at this vertex, pointing against
            // the direction of travel.
            let length = if round == 0.0 || radius == 0.0 {
                0.0
            } else {
                tangent_length(radius, round) * radius.signum()
            };
            data.in_tangents.push([sin * length, -cos * length]);
            data.out_tangents.push([-sin * length, cos * length]);
        }

        Some(path_data_to_path(&data))
    }
}

/// Parse a fill rule. "fl"/"gf" shapes reuse the "r" key (roundness on
/// "rc" shapes) for it: 1 = non-zero (default), 2 = even-odd.
fn parse_fill_rule(model: &ShapeModel) -> i32 {
    model
        .roundness
        .as_ref()
        .map(|v| AnimatedProperty::from_lottie(v).value_at(0.0))
        .and_then(|v| v.as_scalar())
        .map_or(1, skia_rs_core::cast::round_to_i32)
}

/// Map a Lottie fill rule (1 = non-zero, 2 = even-odd) to a path fill type.
const fn fill_type_for_rule(fill_rule: i32) -> skia_rs_path::FillType {
    if fill_rule == 2 {
        skia_rs_path::FillType::EvenOdd
    } else {
        skia_rs_path::FillType::Winding
    }
}

/// Fill shape.
#[derive(Debug, Clone)]
pub struct FillShape {
    /// Shape name.
    pub name: String,
    /// Color.
    pub color: AnimatedProperty,
    /// Opacity (0-100).
    pub opacity: AnimatedProperty,
    /// Fill rule (1=non-zero, 2=even-odd).
    pub fill_rule: i32,
}

impl FillShape {
    /// Parse from Lottie model.
    pub fn from_lottie(model: &ShapeModel) -> Self {
        Self {
            name: model.name.clone(),
            color: model
                .color
                .as_ref()
                .map(AnimatedProperty::from_lottie)
                .unwrap_or_default(),
            opacity: model.opacity.as_ref().map_or_else(
                || AnimatedProperty::static_value(KeyframeValue::Scalar(100.0)),
                AnimatedProperty::from_lottie,
            ),
            fill_rule: parse_fill_rule(model),
        }
    }

    /// Get the color at a specific frame.
    #[must_use]
    pub fn color_at(&self, frame: Scalar) -> Color4f {
        let c = self
            .color
            .value_at(frame)
            .as_color()
            .unwrap_or([0.0, 0.0, 0.0, 1.0]);
        let opacity = opacity_factor(&self.opacity, frame);
        Color4f::new(c[0], c[1], c[2], (c[3] * opacity).clamp(0.0, 1.0))
    }

    /// Get the `skia_rs_path::FillType` for this fill's rule.
    #[must_use]
    pub const fn path_fill_type(&self) -> skia_rs_path::FillType {
        fill_type_for_rule(self.fill_rule)
    }
}

/// Map a Lottie `lc` value to a stroke cap: 1 = butt, 2 = round,
/// 3 = square. An absent value is butt, as in upstream `FillStroke.cpp`.
const fn parse_line_cap(value: Option<i32>) -> StrokeCap {
    match value {
        Some(2) => StrokeCap::Round,
        Some(3) => StrokeCap::Square,
        _ => StrokeCap::Butt,
    }
}

/// Map a Lottie `lj` value to a stroke join: 1 = miter, 2 = round,
/// 3 = bevel. An absent value is miter, as in upstream `FillStroke.cpp`.
const fn parse_line_join(value: Option<i32>) -> StrokeJoin {
    match value {
        Some(2) => StrokeJoin::Round,
        Some(3) => StrokeJoin::Bevel,
        _ => StrokeJoin::Miter,
    }
}

/// Resolve an opacity property (0-100) to a `0.0..=1.0` factor.
pub(crate) fn opacity_factor(opacity: &AnimatedProperty, frame: Scalar) -> Scalar {
    let percent = opacity.value_at(frame).as_scalar().unwrap_or(100.0);
    if percent.is_nan() {
        return 0.0;
    }
    (percent / 100.0).clamp(0.0, 1.0)
}

/// Stroke shape.
#[derive(Debug, Clone)]
pub struct StrokeShape {
    /// Shape name.
    pub name: String,
    /// Color.
    pub color: AnimatedProperty,
    /// Opacity (0-100).
    pub opacity: AnimatedProperty,
    /// Stroke width.
    pub width: AnimatedProperty,
    /// Line cap.
    pub line_cap: StrokeCap,
    /// Line join.
    pub line_join: StrokeJoin,
    /// Miter limit.
    pub miter_limit: Scalar,
    /// Dash pattern.
    pub dashes: Vec<AnimatedProperty>,
    /// Dash offset.
    pub dash_offset: AnimatedProperty,
}

impl StrokeShape {
    /// Parse from Lottie model.
    pub fn from_lottie(model: &ShapeModel) -> Self {
        let line_cap = parse_line_cap(model.line_cap);

        let line_join = parse_line_join(model.line_join);

        Self {
            name: model.name.clone(),
            color: model
                .color
                .as_ref()
                .map(AnimatedProperty::from_lottie)
                .unwrap_or_default(),
            opacity: model.opacity.as_ref().map_or_else(
                || AnimatedProperty::static_value(KeyframeValue::Scalar(100.0)),
                AnimatedProperty::from_lottie,
            ),
            width: model.stroke_width.as_ref().map_or_else(
                || AnimatedProperty::static_value(KeyframeValue::Scalar(1.0)),
                AnimatedProperty::from_lottie,
            ),
            line_cap,
            line_join,
            miter_limit: model.miter_limit.unwrap_or(4.0),
            dashes: parse_dashes(model),
            dash_offset: parse_dash_offset(model),
        }
    }

    /// Get the color at a specific frame.
    #[must_use]
    pub fn color_at(&self, frame: Scalar) -> Color4f {
        let c = self
            .color
            .value_at(frame)
            .as_color()
            .unwrap_or([0.0, 0.0, 0.0, 1.0]);
        let opacity = opacity_factor(&self.opacity, frame);
        Color4f::new(c[0], c[1], c[2], (c[3] * opacity).clamp(0.0, 1.0))
    }

    /// Get the stroke width at a specific frame.
    #[must_use]
    pub fn width_at(&self, frame: Scalar) -> Scalar {
        self.width.value_at(frame).as_scalar().unwrap_or(1.0)
    }

    /// Get the resolved dash intervals (on/off pairs) at a frame, if dashed.
    #[must_use]
    pub fn dash_intervals_at(&self, frame: Scalar) -> Option<Vec<Scalar>> {
        dash_intervals_at(&self.dashes, frame)
    }

    /// Get the dash phase/offset at a frame.
    #[must_use]
    pub fn dash_offset_at(&self, frame: Scalar) -> Scalar {
        self.dash_offset.value_at(frame).as_scalar().unwrap_or(0.0)
    }
}

/// Resolve a dash pattern's intervals at a frame; `None` when undashed.
fn dash_intervals_at(dashes: &[AnimatedProperty], frame: Scalar) -> Option<Vec<Scalar>> {
    if dashes.is_empty() {
        return None;
    }
    Some(
        dashes
            .iter()
            .map(|d| d.value_at(frame).as_scalar().unwrap_or(0.0))
            .collect(),
    )
}

/// Parse the dash intervals from a stroke's (`st`/`gs`) "d" array
/// (excluding the offset element), matching upstream `DashAdapter`
/// (`FillStroke.cpp`): an arbitrary number of on/off intervals and a single
/// offset entry (see [`split_dashes`]).
fn parse_dashes(model: &ShapeModel) -> Vec<AnimatedProperty> {
    split_dashes(model)
        .0
        .iter()
        .map(|e| AnimatedProperty::from_lottie(&e.value))
        .collect()
}

/// Parse the dash offset element of a stroke's "d" array.
fn parse_dash_offset(model: &ShapeModel) -> AnimatedProperty {
    split_dashes(model)
        .1
        .map_or_else(AnimatedProperty::default, |e| {
            AnimatedProperty::from_lottie(&e.value)
        })
}

/// Split a stroke's dash array into its on/off interval elements and its
/// offset element.
///
/// When the elements are tagged (`"n"` is `"d"`, `"g"` or `"o"` for dash,
/// gap and offset, as every exporter writes them), the tags decide: the
/// offset is the element tagged `"o"` and all others are intervals. The
/// pattern then stays correct if a malformed element was skipped while
/// loading — a lost offset must not turn the last gap into the offset.
/// Without any tag the layout is positional, as in upstream `DashAdapter`:
/// the last element is the offset, and a single element is no pattern at
/// all.
fn split_dashes(
    model: &ShapeModel,
) -> (
    Vec<&crate::model::DashElementModel>,
    Option<&crate::model::DashElementModel>,
) {
    let Some(elems) = model.direction.as_ref().and_then(|d| d.as_dashes()) else {
        return (Vec::new(), None);
    };
    if elems
        .iter()
        .any(|e| matches!(e.kind.as_str(), "d" | "g" | "o"))
    {
        let intervals = elems.iter().filter(|e| e.kind != "o").collect();
        let offset = elems.iter().rfind(|e| e.kind == "o");
        return (intervals, offset);
    }
    match elems.split_last() {
        Some((last, intervals)) if !intervals.is_empty() => {
            (intervals.iter().collect(), Some(last))
        }
        _ => (Vec::new(), None),
    }
}

/// Resolve a gradient start/end point. On "gf"/"gs" shapes Lottie stores
/// the start point under `"s"` and the end point under `"e"` — the same
/// JSON keys that mean size and trim end on other shape types. The
/// non-standard `sp`/`ep` spelling is accepted as a fallback.
fn gradient_point(
    standard: Option<&crate::model::AnimatedValue>,
    fallback: Option<&crate::model::AnimatedValue>,
) -> AnimatedProperty {
    standard
        .or(fallback)
        .map(AnimatedProperty::from_lottie)
        .unwrap_or_default()
}

/// Gradient fill shape.
#[derive(Debug, Clone)]
pub struct GradientFillShape {
    /// Shape name.
    pub name: String,
    /// Gradient type (1=linear, 2=radial).
    pub gradient_type: i32,
    /// Start point.
    pub start_point: AnimatedProperty,
    /// End point.
    pub end_point: AnimatedProperty,
    /// Gradient colors and stops.
    pub colors: AnimatedProperty,
    /// Number of colors.
    pub color_count: i32,
    /// Opacity (0-100).
    pub opacity: AnimatedProperty,
    /// Radial gradient highlight length (-100..100, percent of start->end).
    pub highlight_length: AnimatedProperty,
    /// Radial gradient highlight angle (degrees).
    pub highlight_angle: AnimatedProperty,
    /// Fill rule (1=non-zero, 2=even-odd).
    pub fill_rule: i32,
}

impl GradientFillShape {
    /// Parse from Lottie model.
    pub fn from_lottie(model: &ShapeModel) -> Self {
        Self {
            name: model.name.clone(),
            gradient_type: model.gradient_type.unwrap_or(1),
            start_point: gradient_point(model.size.as_ref(), model.gradient_start.as_ref()),
            end_point: gradient_point(model.trim_end.as_ref(), model.gradient_end.as_ref()),
            colors: model
                .gradient_colors
                .as_ref()
                .map(|gc| AnimatedProperty::from_lottie(&gc.colors))
                .unwrap_or_default(),
            color_count: model.gradient_colors.as_ref().map_or(2, |gc| gc.count),
            opacity: model.opacity.as_ref().map_or_else(
                || AnimatedProperty::static_value(KeyframeValue::Scalar(100.0)),
                AnimatedProperty::from_lottie,
            ),
            highlight_length: model
                .gradient_highlight_length
                .as_ref()
                .map(AnimatedProperty::from_lottie)
                .unwrap_or_default(),
            // "a" is reused for group anchor elsewhere; on "gf"/"gs" shapes
            // it's the radial gradient highlight angle.
            highlight_angle: model
                .transform
                .as_ref()
                .map(AnimatedProperty::from_lottie)
                .unwrap_or_default(),
            fill_rule: parse_fill_rule(model),
        }
    }

    /// Resolve the color stops at a frame.
    #[must_use]
    pub fn stops_at(&self, frame: Scalar) -> Vec<(Scalar, Color4f)> {
        resolve_gradient_stops(&self.colors, self.color_count, frame)
    }

    /// Get the `skia_rs_path::FillType` for this fill's rule.
    #[must_use]
    pub const fn path_fill_type(&self) -> skia_rs_path::FillType {
        fill_type_for_rule(self.fill_rule)
    }
}

/// Gradient stroke shape.
#[derive(Debug, Clone)]
pub struct GradientStrokeShape {
    /// Shape name.
    pub name: String,
    /// Gradient type (1=linear, 2=radial).
    pub gradient_type: i32,
    /// Start point.
    pub start_point: AnimatedProperty,
    /// End point.
    pub end_point: AnimatedProperty,
    /// Gradient colors and stops.
    pub colors: AnimatedProperty,
    /// Number of colors.
    pub color_count: i32,
    /// Opacity (0-100).
    pub opacity: AnimatedProperty,
    /// Stroke width.
    pub width: AnimatedProperty,
    /// Line cap.
    pub line_cap: StrokeCap,
    /// Line join.
    pub line_join: StrokeJoin,
    /// Radial gradient highlight length (-100..100, percent of start->end).
    pub highlight_length: AnimatedProperty,
    /// Radial gradient highlight angle (degrees).
    pub highlight_angle: AnimatedProperty,
    /// Miter limit.
    pub miter_limit: Scalar,
    /// Dash pattern.
    pub dashes: Vec<AnimatedProperty>,
    /// Dash offset.
    pub dash_offset: AnimatedProperty,
}

impl GradientStrokeShape {
    /// Parse from Lottie model.
    pub fn from_lottie(model: &ShapeModel) -> Self {
        let line_cap = parse_line_cap(model.line_cap);
        let line_join = parse_line_join(model.line_join);

        Self {
            name: model.name.clone(),
            gradient_type: model.gradient_type.unwrap_or(1),
            start_point: gradient_point(model.size.as_ref(), model.gradient_start.as_ref()),
            end_point: gradient_point(model.trim_end.as_ref(), model.gradient_end.as_ref()),
            colors: model
                .gradient_colors
                .as_ref()
                .map(|gc| AnimatedProperty::from_lottie(&gc.colors))
                .unwrap_or_default(),
            color_count: model.gradient_colors.as_ref().map_or(2, |gc| gc.count),
            opacity: model.opacity.as_ref().map_or_else(
                || AnimatedProperty::static_value(KeyframeValue::Scalar(100.0)),
                AnimatedProperty::from_lottie,
            ),
            width: model.stroke_width.as_ref().map_or_else(
                || AnimatedProperty::static_value(KeyframeValue::Scalar(1.0)),
                AnimatedProperty::from_lottie,
            ),
            line_cap,
            line_join,
            highlight_length: model
                .gradient_highlight_length
                .as_ref()
                .map(AnimatedProperty::from_lottie)
                .unwrap_or_default(),
            highlight_angle: model
                .transform
                .as_ref()
                .map(AnimatedProperty::from_lottie)
                .unwrap_or_default(),
            miter_limit: model.miter_limit.unwrap_or(4.0),
            dashes: parse_dashes(model),
            dash_offset: parse_dash_offset(model),
        }
    }

    /// Resolve the color stops at a frame.
    #[must_use]
    pub fn stops_at(&self, frame: Scalar) -> Vec<(Scalar, Color4f)> {
        resolve_gradient_stops(&self.colors, self.color_count, frame)
    }

    /// Get the stroke width at a specific frame.
    #[must_use]
    pub fn width_at(&self, frame: Scalar) -> Scalar {
        self.width.value_at(frame).as_scalar().unwrap_or(1.0)
    }

    /// Get the resolved dash intervals (on/off pairs) at a frame, if dashed.
    #[must_use]
    pub fn dash_intervals_at(&self, frame: Scalar) -> Option<Vec<Scalar>> {
        dash_intervals_at(&self.dashes, frame)
    }

    /// Get the dash phase/offset at a frame.
    #[must_use]
    pub fn dash_offset_at(&self, frame: Scalar) -> Scalar {
        self.dash_offset.value_at(frame).as_scalar().unwrap_or(0.0)
    }
}

/// Resolve a Lottie gradient's consolidated stop table into `(t, color)`
/// pairs. The raw table holds `color_count` color records (`t,r,g,b`)
/// followed by an implicit number of opacity records (`t,a`); this merges
/// the two channel streams by position, matching (approximately) upstream
/// `GradientAdapter::onSync` (`Gradient.cpp`).
fn resolve_gradient_stops(
    colors: &AnimatedProperty,
    color_count: i32,
    frame: Scalar,
) -> Vec<(Scalar, Color4f)> {
    let value = colors.value_at(frame);
    let raw: Vec<Scalar> = value
        .as_float_array()
        .map(<[f32]>::to_vec)
        .or_else(|| value.as_color().map(|c| c.to_vec()))
        .unwrap_or_default();

    // The declared count is untrusted: bound it by what the table can
    // actually hold so a huge "p" cannot drive a multi-billion-iteration
    // loop (or overflow `c_count * 4` on 32-bit targets).
    let c_count = usize::try_from(color_count).unwrap_or(0).min(raw.len() / 4);
    let c_size = c_count * 4;
    let color_stops: Vec<(Scalar, [Scalar; 3])> = (0..c_count)
        .filter(|i| i * 4 + 3 < c_size)
        .map(|i| {
            let base = i * 4;
            (raw[base], [raw[base + 1], raw[base + 2], raw[base + 3]])
        })
        .collect();

    let opacity_raw = &raw[c_size..];
    let o_count = opacity_raw.len() / 2;
    let opacity_stops: Vec<(Scalar, Scalar)> = (0..o_count)
        .map(|i| (opacity_raw[i * 2], opacity_raw[i * 2 + 1]))
        .collect();

    if color_stops.is_empty() && opacity_stops.is_empty() {
        return Vec::new();
    }

    let mut positions: Vec<Scalar> = color_stops
        .iter()
        .map(|s| s.0)
        .chain(opacity_stops.iter().map(|s| s.0))
        .collect();
    // `total_cmp` (rather than `partial_cmp().unwrap()`) tolerates a NaN
    // offset reachable via degenerate keyframe interpolation instead of
    // panicking.
    positions.sort_by(f32::total_cmp);
    positions.dedup_by(|a, b| (*a - *b).abs() < 1e-6);
    if positions.is_empty() {
        positions = vec![0.0, 1.0];
    }

    // `positions` is ascending, so each channel is sampled with a cursor
    // that only moves forward: linear in the stop count, where a search
    // from the start for every position would be quadratic.
    let mut colors = StopCursor::new(&color_stops);
    let mut opacities = StopCursor::new(&opacity_stops);
    positions
        .into_iter()
        .map(|t| {
            let c = colors
                .sample(t, |a, b, f| {
                    [
                        (b[0] - a[0]).mul_add(f, a[0]),
                        (b[1] - a[1]).mul_add(f, a[1]),
                        (b[2] - a[2]).mul_add(f, a[2]),
                    ]
                })
                .unwrap_or([0.0, 0.0, 0.0]);
            let a = opacities
                .sample(t, |a, b, f| (b - a).mul_add(f, a))
                .unwrap_or(1.0);
            (t, Color4f::new(c[0], c[1], c[2], a))
        })
        .collect()
}

/// Samples one channel of a gradient's stop table (`(position, value)`
/// pairs, in authored order) at ascending positions.
///
/// A sample at `t` interpolates between the first stop whose position is
/// at least `t` and the stop before it; before the first stop it takes the
/// first value and past every stop the last. That first stop's index never
/// decreases as `t` grows (whatever order the stops are in), so the cursor
/// only moves forward and sampling every position costs one pass.
struct StopCursor<'a, V> {
    stops: &'a [(Scalar, V)],
    /// Index of the first stop whose position may be at least the next `t`.
    next: usize,
}

impl<'a, V: Copy> StopCursor<'a, V> {
    const fn new(stops: &'a [(Scalar, V)]) -> Self {
        Self { stops, next: 0 }
    }

    /// The channel's value at `t`, or `None` when it has no stops. `t`
    /// must not be smaller than in the previous call (a NaN `t` is
    /// answered without moving the cursor).
    fn sample(&mut self, t: Scalar, lerp: impl Fn(V, V, Scalar) -> V) -> Option<V> {
        let (first, last) = (self.stops.first()?, self.stops.last()?);
        if t.is_nan() {
            // No position compares as at least NaN.
            return Some(last.1);
        }
        // Skip the stops whose position is not at least `t` (NaN included).
        while self
            .stops
            .get(self.next)
            .is_some_and(|stop| stop.0.is_nan() || stop.0 < t)
        {
            self.next += 1;
        }
        Some(match self.next {
            0 => first.1,
            index if index == self.stops.len() => last.1,
            index => {
                let (before, after) = (self.stops[index - 1], self.stops[index]);
                let fraction = if after.0 > before.0 {
                    (t - before.0) / (after.0 - before.0)
                } else {
                    0.0
                };
                lerp(before.1, after.1, fraction)
            }
        })
    }
}

/// Trim paths shape.
#[derive(Debug, Clone)]
pub struct TrimPathShape {
    /// Shape name.
    pub name: String,
    /// Start (0-100%).
    pub start: AnimatedProperty,
    /// End (0-100%).
    pub end: AnimatedProperty,
    /// Offset (degrees).
    pub offset: AnimatedProperty,
    /// Trim mode (1=simultaneously, 2=individually).
    pub mode: i32,
}

impl TrimPathShape {
    /// Parse from Lottie model.
    ///
    /// "tm" shapes reuse the generic `ShapeModel` fields: `size` ("s") is
    /// trim start, the dedicated `trim_end` ("e") field is trim end, and
    /// `opacity` ("o") is the offset (degrees) — matching how the shared
    /// struct is overloaded by shape type across this module.
    pub fn from_lottie(model: &ShapeModel) -> Self {
        Self {
            name: model.name.clone(),
            start: model
                .size
                .as_ref()
                .map(AnimatedProperty::from_lottie)
                .unwrap_or_default(),
            end: model.trim_end.as_ref().map_or_else(
                || AnimatedProperty::static_value(KeyframeValue::Scalar(100.0)),
                AnimatedProperty::from_lottie,
            ),
            offset: model
                .opacity
                .as_ref()
                .map(AnimatedProperty::from_lottie)
                .unwrap_or_default(),
            mode: model.trim_mode.unwrap_or(1),
        }
    }

    /// Get the resolved `(start, end, inverted)` trim interval at a frame,
    /// both in `0..=1`, matching upstream `TrimEffectAdapter::onSync`
    /// (`modules/skottie/src/layers/shapelayer/TrimPaths.cpp`).
    #[must_use]
    pub fn resolved_at(&self, frame: Scalar) -> (Scalar, Scalar, bool) {
        let start = self.start.value_at(frame).as_scalar().unwrap_or(0.0) / 100.0;
        let end = self.end.value_at(frame).as_scalar().unwrap_or(100.0) / 100.0;
        let offset = self.offset.value_at(frame).as_scalar().unwrap_or(0.0) / 360.0;

        let mut start_t = start.min(end) + offset;
        let mut stop_t = start.max(end) + offset;
        let mut inverted = false;

        if stop_t - start_t < 1.0 {
            start_t -= start_t.floor();
            stop_t -= stop_t.floor();
            if start_t > stop_t {
                std::mem::swap(&mut start_t, &mut stop_t);
                inverted = true;
            }
        } else {
            start_t = 0.0;
            stop_t = 1.0;
        }

        (start_t, stop_t, inverted)
    }
}

/// Merge paths shape.
#[derive(Debug, Clone)]
pub struct MergePathsShape {
    /// Shape name.
    pub name: String,
    /// Merge mode (1=merge, 2=add, 3=subtract, 4=intersect, 5=exclude).
    pub mode: i32,
}

impl MergePathsShape {
    /// Parse from Lottie model.
    #[must_use]
    pub fn from_lottie(model: &ShapeModel) -> Self {
        Self {
            name: model.name.clone(),
            mode: 1,
        }
    }
}

/// Round corners shape.
#[derive(Debug, Clone)]
pub struct RoundCornersShape {
    /// Shape name.
    pub name: String,
    /// Radius.
    pub radius: AnimatedProperty,
}

impl RoundCornersShape {
    /// Parse from Lottie model.
    pub fn from_lottie(model: &ShapeModel) -> Self {
        Self {
            name: model.name.clone(),
            radius: model
                .roundness
                .as_ref()
                .map(AnimatedProperty::from_lottie)
                .unwrap_or_default(),
        }
    }
}

/// Repeater shape.
#[derive(Debug, Clone)]
pub struct RepeaterShape {
    /// Shape name.
    pub name: String,
    /// Number of copies.
    pub copies: AnimatedProperty,
    /// Offset.
    pub offset: AnimatedProperty,
    /// Transform for each copy.
    pub transform: Option<Transform>,
}

impl RepeaterShape {
    /// Parse from Lottie model.
    #[must_use]
    pub fn from_lottie(model: &ShapeModel) -> Self {
        Self {
            name: model.name.clone(),
            copies: AnimatedProperty::static_value(KeyframeValue::Scalar(3.0)),
            offset: AnimatedProperty::default(),
            transform: None,
        }
    }
}

/// Shape transform (at end of group).
#[derive(Debug, Clone)]
pub struct ShapeTransform {
    /// Shape name.
    pub name: String,
    /// Transform.
    pub transform: Transform,
}

impl ShapeTransform {
    /// Parse from Lottie model.
    #[must_use]
    pub fn from_lottie(model: &ShapeModel) -> Self {
        Self {
            name: model.name.clone(),
            transform: Transform::from_shape_lottie(model),
        }
    }
}

#[cfg(test)]
#[allow(
    clippy::float_cmp,
    reason = "tests assert exact keyframe/interpolation output values, not tolerances"
)]
mod tests {
    use super::*;

    #[test]
    fn test_resolve_gradient_stops_with_nan_offset_does_not_panic() {
        // A degenerate stop table with a NaN offset (reachable via
        // degenerate keyframe interpolation) must not panic when the
        // consolidated position list is sorted.
        let colors = AnimatedProperty::static_value(KeyframeValue::FloatArray(vec![
            f32::NAN,
            1.0,
            0.0,
            0.0,
            1.0,
            1.0,
            1.0,
            1.0,
        ]));
        let stops = resolve_gradient_stops(&colors, 2, 0.0);
        assert_eq!(stops.len(), 2);
    }

    fn first_point(path: &Path) -> [Scalar; 2] {
        match path.iter().next() {
            Some(skia_rs_path::PathElement::Move(p)) => [p.x, p.y],
            other => panic!("expected a leading move, got {other:?}"),
        }
    }

    /// Point at `fraction` of the path's length.
    fn point_along(path: &Path, fraction: Scalar) -> [Scalar; 2] {
        let measure = skia_rs_path::PathMeasure::new(path);
        let p = measure.get_point_at(measure.length() * fraction).unwrap();
        [p.x, p.y]
    }

    fn ellipse_from_json(extra: &str) -> EllipseShape {
        let json = format!(
            r#"{{"ty":"el","p":{{"a":0,"k":[100,100]}},"s":{{"a":0,"k":[80,40]}}{extra}}}"#
        );
        let model: ShapeModel = serde_json::from_str(&json).unwrap();
        EllipseShape::from_lottie(&model)
    }

    #[test]
    fn test_ellipse_starts_at_top_and_runs_clockwise() {
        let path = ellipse_from_json("").to_path(0.0).unwrap();
        assert_eq!(first_point(&path), [100.0, 80.0]);

        // A quarter of the way round, clockwise from the top, is the
        // right-hand extreme.
        let quarter = point_along(&path, 0.25);
        assert!((quarter[0] - 140.0).abs() < 0.5, "got {quarter:?}");
        assert!((quarter[1] - 100.0).abs() < 0.5, "got {quarter:?}");
    }

    #[test]
    fn test_ellipse_direction_3_runs_counter_clockwise() {
        let path = ellipse_from_json(r#","d":3"#).to_path(0.0).unwrap();
        assert_eq!(first_point(&path), [100.0, 80.0]);

        let quarter = point_along(&path, 0.25);
        assert!((quarter[0] - 60.0).abs() < 0.5, "got {quarter:?}");
        assert!((quarter[1] - 100.0).abs() < 0.5, "got {quarter:?}");
    }

    #[test]
    fn test_rectangle_starts_at_top_right() {
        let rect = |extra: &str| -> Path {
            let json = format!(
                r#"{{"ty":"rc","p":{{"a":0,"k":[50,50]}},"s":{{"a":0,"k":[100,60]}}{extra}}}"#
            );
            let model: ShapeModel = serde_json::from_str(&json).unwrap();
            RectangleShape::from_lottie(&model).to_path(0.0).unwrap()
        };

        // Clockwise: top-right, then down the right edge.
        let cw = rect("");
        assert_eq!(first_point(&cw), [100.0, 20.0]);
        let p = point_along(&cw, 0.1);
        assert!((p[0] - 100.0).abs() < 0.01 && p[1] > 20.0, "got {p:?}");

        // Counter-clockwise: top-right, then left along the top edge.
        let ccw = rect(r#","d":3"#);
        assert_eq!(first_point(&ccw), [100.0, 20.0]);
        let p = point_along(&ccw, 0.1);
        assert!((p[1] - 20.0).abs() < 0.01 && p[0] < 100.0, "got {p:?}");

        // Rounded: starts on the right edge just below the corner arc.
        let rounded = rect(r#","r":{"a":0,"k":10}"#);
        assert_eq!(first_point(&rounded), [100.0, 30.0]);
        let bounds = rounded.bounds();
        assert_eq!(
            [bounds.left, bounds.top, bounds.right, bounds.bottom],
            [0.0, 20.0, 100.0, 80.0]
        );
    }

    #[test]
    fn test_polystar_point_count_is_capped() {
        for points in ["1000000000", "2000000000", "1e30"] {
            let json = format!(
                r#"{{"ty":"sr","sy":1,"pt":{{"a":0,"k":{points}}},
                    "or":{{"a":0,"k":10}},"ir":{{"a":0,"k":5}}}}"#
            );
            let model: ShapeModel = serde_json::from_str(&json).unwrap();
            let path = PolystarShape::from_lottie(&model).to_path(0.0).unwrap();
            let max_points = usize::try_from(MAX_POLYSTAR_POINTS).unwrap() * 2;
            assert!(
                path.point_count() <= max_points,
                "pt={points} produced {} points",
                path.point_count()
            );
        }
    }

    #[test]
    fn test_gradient_points_parse_from_s_and_e() {
        // Real Lottie: start point under "s", end point under "e".
        let json = r#"{"ty":"gf","t":1,
            "s":{"a":0,"k":[10,20]},"e":{"a":0,"k":[110,20]},
            "g":{"p":2,"k":{"a":0,"k":[0,1,0,0,1,0,0,1]}},
            "o":{"a":0,"k":100}}"#;
        let model: ShapeModel = serde_json::from_str(json).unwrap();

        let fill = GradientFillShape::from_lottie(&model);
        assert_eq!(fill.start_point.value_at(0.0).as_vec2(), Some([10.0, 20.0]));
        assert_eq!(fill.end_point.value_at(0.0).as_vec2(), Some([110.0, 20.0]));

        let stroke = GradientStrokeShape::from_lottie(&model);
        assert_eq!(
            stroke.start_point.value_at(0.0).as_vec2(),
            Some([10.0, 20.0])
        );
        assert_eq!(
            stroke.end_point.value_at(0.0).as_vec2(),
            Some([110.0, 20.0])
        );

        // The previously accepted spelling keeps working.
        let legacy = r#"{"ty":"gf","sp":{"a":0,"k":[1,2]},"ep":{"a":0,"k":[3,4]}}"#;
        let model: ShapeModel = serde_json::from_str(legacy).unwrap();
        let fill = GradientFillShape::from_lottie(&model);
        assert_eq!(fill.start_point.value_at(0.0).as_vec2(), Some([1.0, 2.0]));
        assert_eq!(fill.end_point.value_at(0.0).as_vec2(), Some([3.0, 4.0]));
    }

    #[test]
    fn test_gradient_color_count_is_bounded_by_table_size() {
        // "p" claims i32::MAX stops; only two fit in the table.
        let json = r#"{"ty":"gf","s":{"a":0,"k":[0,0]},"e":{"a":0,"k":[1,0]},
            "g":{"p":2147483647,"k":{"a":0,"k":[0,1,0,0,1,0,0,1]}}}"#;
        let model: ShapeModel = serde_json::from_str(json).unwrap();
        let fill = GradientFillShape::from_lottie(&model);

        let started = std::time::Instant::now();
        let stops = fill.stops_at(0.0);
        assert!(
            started.elapsed() < crate::time_bound(1),
            "stop resolution must not iterate the declared count"
        );
        assert_eq!(stops.len(), 2);
        assert_eq!(stops[0].1.r, 1.0);
        assert_eq!(stops[1].1.b, 1.0);
    }

    #[test]
    fn test_stroke_cap_and_join_default_to_butt_and_miter() {
        let json = r#"{"ty":"st","c":{"a":0,"k":[0,0,0,1]},"w":{"a":0,"k":2}}"#;
        let model: ShapeModel = serde_json::from_str(json).unwrap();
        let stroke = StrokeShape::from_lottie(&model);
        assert_eq!(stroke.line_cap, StrokeCap::Butt);
        assert_eq!(stroke.line_join, StrokeJoin::Miter);
        let gradient = GradientStrokeShape::from_lottie(&model);
        assert_eq!(gradient.line_cap, StrokeCap::Butt);
        assert_eq!(gradient.line_join, StrokeJoin::Miter);

        let json = r#"{"ty":"st","lc":2,"lj":3,"c":{"a":0,"k":[0,0,0,1]}}"#;
        let model: ShapeModel = serde_json::from_str(json).unwrap();
        let stroke = StrokeShape::from_lottie(&model);
        assert_eq!(stroke.line_cap, StrokeCap::Round);
        assert_eq!(stroke.line_join, StrokeJoin::Bevel);
    }

    #[test]
    fn test_fill_and_stroke_opacity_are_clamped() {
        let fill = |opacity: &str| -> Scalar {
            let json =
                format!(r#"{{"ty":"fl","c":{{"a":0,"k":[1,0,0,1]}},"o":{{"a":0,"k":{opacity}}}}}"#);
            let model: ShapeModel = serde_json::from_str(&json).unwrap();
            FillShape::from_lottie(&model).color_at(0.0).a
        };
        assert_eq!(fill("250"), 1.0);
        assert_eq!(fill("-50"), 0.0);
        assert_eq!(fill("50"), 0.5);

        let json = r#"{"ty":"st","c":{"a":0,"k":[1,0,0,1]},"o":{"a":0,"k":250}}"#;
        let model: ShapeModel = serde_json::from_str(json).unwrap();
        assert_eq!(StrokeShape::from_lottie(&model).color_at(0.0).a, 1.0);
    }

    #[test]
    fn test_rectangle_path() {
        let rect = RectangleShape {
            name: "test".to_string(),
            position: AnimatedProperty::static_value(KeyframeValue::Vec2([50.0, 50.0])),
            size: AnimatedProperty::static_value(KeyframeValue::Vec2([100.0, 80.0])),
            roundness: AnimatedProperty::static_value(KeyframeValue::Scalar(0.0)),
            direction: 1,
        };

        let path = rect.to_path(0.0).unwrap();
        assert!(!path.is_empty());
    }

    #[test]
    fn test_ellipse_path() {
        let ellipse = EllipseShape {
            name: "test".to_string(),
            position: AnimatedProperty::static_value(KeyframeValue::Vec2([100.0, 100.0])),
            size: AnimatedProperty::static_value(KeyframeValue::Vec2([50.0, 30.0])),
            direction: 1,
        };

        let path = ellipse.to_path(0.0).unwrap();
        assert!(!path.is_empty());
    }

    #[test]
    fn test_fill_color() {
        let fill = FillShape {
            name: "test".to_string(),
            color: AnimatedProperty::static_value(KeyframeValue::Color([1.0, 0.0, 0.0, 1.0])),
            opacity: AnimatedProperty::static_value(KeyframeValue::Scalar(50.0)),
            fill_rule: 1,
        };

        let color = fill.color_at(0.0);
        assert_eq!(color.r, 1.0);
        assert_eq!(color.g, 0.0);
        assert_eq!(color.b, 0.0);
        assert_eq!(color.a, 0.5); // 50% opacity
    }

    #[test]
    fn test_fill_rule_even_odd_parses_from_r_field() {
        let json = r#"{"ty":"fl","r":2,"c":{"a":0,"k":[1,0,0,1]},"o":{"a":0,"k":100}}"#;
        let model: ShapeModel = serde_json::from_str(json).unwrap();
        let fill = FillShape::from_lottie(&model);
        assert_eq!(fill.fill_rule, 2);
        assert_eq!(fill.path_fill_type(), skia_rs_path::FillType::EvenOdd);
    }

    #[test]
    fn test_stroke_dash_array_parses_intervals_and_offset() {
        // "d": [dash, gap, offset] - two intervals + trailing offset.
        let json = r#"{"ty":"st","c":{"a":0,"k":[0,0,0,1]},"w":{"a":0,"k":2},
            "d":[
                {"n":"d","nm":"dash","v":{"a":0,"k":10}},
                {"n":"g","nm":"gap","v":{"a":0,"k":5}},
                {"n":"o","nm":"offset","v":{"a":0,"k":3}}
            ]}"#;
        let model: ShapeModel = serde_json::from_str(json).unwrap();
        let stroke = StrokeShape::from_lottie(&model);

        let intervals = stroke.dash_intervals_at(0.0).unwrap();
        assert_eq!(intervals, vec![10.0, 5.0]);
        assert_eq!(stroke.dash_offset_at(0.0), 3.0);
    }

    #[test]
    fn test_stroke_dash_array_survives_malformed_elements() {
        let stroke = |d: &str| -> StrokeShape {
            let json = format!(r#"{{"ty":"st","w":{{"a":0,"k":2}},"d":{d}}}"#);
            StrokeShape::from_lottie(&serde_json::from_str(&json).unwrap())
        };

        // A malformed gap is skipped; the rest of the pattern and the
        // offset are kept (the whole array used to be dropped).
        let s = stroke(
            r#"[{"n":"d","v":{"a":0,"k":5}},{"n":"g"},{"n":"g","v":{"a":0,"k":3}},
                {"n":"o","v":{"a":0,"k":1}}]"#,
        );
        assert_eq!(s.dash_intervals_at(0.0), Some(vec![5.0, 3.0]));
        assert_eq!(s.dash_offset_at(0.0), 1.0);

        // A malformed offset must not turn the last gap into the offset.
        let s = stroke(r#"[{"n":"d","v":{"a":0,"k":5}},{"n":"g","v":{"a":0,"k":3}},{"n":"o"}]"#);
        assert_eq!(s.dash_intervals_at(0.0), Some(vec![5.0, 3.0]));
        assert_eq!(s.dash_offset_at(0.0), 0.0);

        // The tags decide wherever the offset is written.
        let s = stroke(
            r#"[{"n":"o","v":{"a":0,"k":2}},{"n":"d","v":{"a":0,"k":5}},
                {"n":"g","v":{"a":0,"k":3}}]"#,
        );
        assert_eq!(s.dash_intervals_at(0.0), Some(vec![5.0, 3.0]));
        assert_eq!(s.dash_offset_at(0.0), 2.0);

        // Untagged elements keep the positional layout: last is the offset.
        let s = stroke(r#"[{"v":{"a":0,"k":5}},{"v":{"a":0,"k":3}},{"v":{"a":0,"k":1}}]"#);
        assert_eq!(s.dash_intervals_at(0.0), Some(vec![5.0, 3.0]));
        assert_eq!(s.dash_offset_at(0.0), 1.0);

        // Nothing usable: an undashed stroke.
        for d in [
            r#"[{"n":"d"},7,null]"#,
            "[]",
            r#"[{"n":"o","v":{"a":0,"k":1}}]"#,
        ] {
            assert_eq!(stroke(d).dash_intervals_at(0.0), None, "{d}");
        }
    }

    #[test]
    fn test_rectangle_direction_field_not_confused_with_dash() {
        // "d": 3 on a rectangle is a direction, not a dash array.
        let json = r#"{"ty":"rc","p":{"a":0,"k":[0,0]},"s":{"a":0,"k":[10,10]},"d":3}"#;
        let model: ShapeModel = serde_json::from_str(json).unwrap();
        let rect = RectangleShape::from_lottie(&model);
        assert_eq!(rect.direction, 3);
    }

    #[test]
    fn test_gradient_stops_resolve_color_and_opacity() {
        // 2 color stops (t,r,g,b) + 1 opacity stop (t,a): red@0, blue@1, alpha 0.5@0.
        let raw = vec![0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.5];
        let colors = AnimatedProperty::static_value(KeyframeValue::FloatArray(raw));
        let stops = resolve_gradient_stops(&colors, 2, 0.0);

        assert!(stops.len() >= 2);
        assert_eq!(stops[0].0, 0.0);
        assert_eq!(stops[0].1.r, 1.0);
        assert_eq!(stops[0].1.a, 0.5);
        assert_eq!(stops.last().unwrap().1.b, 1.0);
    }

    /// The previous (quadratic) sampling of one channel: a search from the
    /// first stop for every position.
    fn sample_by_search(stops: &[(Scalar, Scalar)], t: Scalar) -> Option<Scalar> {
        let first = stops.first()?;
        if t <= first.0 {
            return Some(first.1);
        }
        for w in stops.windows(2) {
            if t <= w[1].0 {
                let f = if w[1].0 > w[0].0 {
                    (t - w[0].0) / (w[1].0 - w[0].0)
                } else {
                    0.0
                };
                return Some((w[1].1 - w[0].1).mul_add(f, w[0].1));
            }
        }
        Some(stops.last()?.1)
    }

    proptest::proptest! {
        /// Sampling ascending positions with the forward-only cursor gives
        /// what a search from the first stop gives, for stops in any order
        /// (including NaN positions).
        #[test]
        fn stop_cursor_matches_search_from_the_start(
            stops in proptest::collection::vec(
                (proptest::prop_oneof![
                    8 => -0.5f32..1.5,
                    1 => proptest::strategy::Just(Scalar::NAN),
                ], -1.0f32..1.0),
                0..12,
            ),
            mut positions in proptest::collection::vec(
                proptest::prop_oneof![
                    8 => -0.5f32..1.5,
                    1 => proptest::strategy::Just(Scalar::NAN),
                    1 => proptest::strategy::Just(-Scalar::NAN),
                ],
                0..12,
            ),
        ) {
            positions.sort_by(f32::total_cmp);
            let mut cursor = StopCursor::new(&stops);
            for t in positions {
                let got = cursor.sample(t, |a, b, f| (b - a).mul_add(f, a));
                let want = sample_by_search(&stops, t);
                proptest::prop_assert_eq!(
                    got.map(f32::to_bits),
                    want.map(f32::to_bits),
                    "t = {}", t
                );
            }
        }
    }

    /// A table of many stops resolves to every position (the sampling is
    /// one pass; a search per position took seconds at this size).
    #[test]
    fn test_gradient_with_many_stops_resolves_every_position() {
        let count = 50_000_u16;
        let mut raw = Vec::new();
        for i in 0..count {
            let t = Scalar::from(i) / Scalar::from(count);
            raw.extend_from_slice(&[t, 1.0, 0.0, 0.0]);
        }
        for i in 0..count {
            let t = (Scalar::from(i) + 0.5) / Scalar::from(count);
            raw.extend_from_slice(&[t, 0.5]);
        }
        let colors = AnimatedProperty::static_value(KeyframeValue::FloatArray(raw));
        let stops = resolve_gradient_stops(&colors, i32::from(count), 0.0);
        assert_eq!(stops.len(), 2 * usize::from(count));
        assert!(stops.iter().all(|(_, c)| c.r == 1.0 && c.a == 0.5));
    }

    #[test]
    fn test_rounded_rect_uses_cubic_arcs() {
        let rect = RectangleShape {
            name: "test".to_string(),
            position: AnimatedProperty::static_value(KeyframeValue::Vec2([50.0, 50.0])),
            size: AnimatedProperty::static_value(KeyframeValue::Vec2([100.0, 80.0])),
            roundness: AnimatedProperty::static_value(KeyframeValue::Scalar(10.0)),
            direction: 1,
        };
        let path = rect.to_path(0.0).unwrap();
        // Corners should be built from cubic curves, not quads.
        let has_cubic = path
            .iter()
            .any(|e| matches!(e, skia_rs_path::PathElement::Cubic(..)));
        let has_quad = path
            .iter()
            .any(|e| matches!(e, skia_rs_path::PathElement::Quad(..)));
        assert!(has_cubic);
        assert!(!has_quad);
    }

    fn shape_from_json(json: &str) -> Shape {
        let model: ShapeModel = serde_json::from_str(json).unwrap();
        Shape::from_lottie(&model).unwrap()
    }

    /// Bodymovin 4.x writes the closed flag on the shape item.
    #[test]
    fn test_legacy_closed_flag_closes_the_path() {
        let open = r#"{"ty":"sh","ks":{"a":0,"k":{"v":[[0,0],[10,0],[10,10]],
            "i":[[0,0],[0,0],[0,0]],"o":[[0,0],[0,0],[0,0]]}}}"#;
        let Shape::Path(shape) = shape_from_json(open) else {
            panic!("not a path");
        };
        assert!(!shape.to_path(0.0).unwrap().is_closed());

        let closed = open.replacen(r#""ty":"sh","#, r#""ty":"sh","closed":true,"#, 1);
        let Shape::Path(shape) = shape_from_json(&closed) else {
            panic!("not a path");
        };
        assert!(shape.closed);
        assert!(shape.to_path(0.0).unwrap().is_closed());

        // The modern in-value flag keeps working, and `closed: false` does
        // not open a path that is closed by its value.
        let modern =
            r#"{"ty":"sh","closed":false,"ks":{"a":0,"k":{"v":[[0,0],[10,0],[10,10]],"c":true}}}"#;
        let Shape::Path(shape) = shape_from_json(modern) else {
            panic!("not a path");
        };
        assert!(shape.to_path(0.0).unwrap().is_closed());
    }

    /// `"d": 3` reverses the direction a path is traversed in.
    #[test]
    fn test_path_direction_reverses_the_outline() {
        let json = |d: i32| {
            format!(
                r#"{{"ty":"sh","d":{d},"ks":{{"a":0,"k":{{"v":[[0,0],[10,0],[10,10]],
                "i":[[0,0],[-2,0],[0,-3]],"o":[[4,0],[0,5],[0,0]],"c":false}}}}}}"#
            )
        };
        let Shape::Path(forward) = shape_from_json(&json(1)) else {
            panic!("not a path");
        };
        let Shape::Path(backward) = shape_from_json(&json(3)) else {
            panic!("not a path");
        };
        let forward = forward.to_path(0.0).unwrap();
        let backward = backward.to_path(0.0).unwrap();
        assert_eq!(first_point(&forward), [0.0, 0.0]);
        assert_eq!(first_point(&backward), [10.0, 10.0]);
        // Same outline: same bounds and length, same control points in
        // reverse order.
        assert_eq!(forward.bounds(), backward.bounds());
        let mut reversed: Vec<_> = backward.points().to_vec();
        reversed.reverse();
        assert_eq!(forward.points(), reversed.as_slice());
    }

    fn polystar(extra: &str) -> PolystarShape {
        let json = format!(
            r#"{{"ty":"sr","pt":{{"a":0,"k":4}},"or":{{"a":0,"k":50}},"ir":{{"a":0,"k":20}},
                "p":{{"a":0,"k":[0,0]}},"r":{{"a":0,"k":0}}{extra}}}"#
        );
        let Shape::Polystar(star) = shape_from_json(&json) else {
            panic!("not a polystar");
        };
        star
    }

    #[test]
    fn test_polystar_roundness_curves_the_corners() {
        use skia_rs_path::Verb;

        // Without roundness a polygon is straight lines.
        let sharp = polystar(r#","sy":2"#).to_path(0.0).unwrap();
        assert!(!sharp.verbs().contains(&Verb::Cubic));
        let starts_at_top = |path: &Path| {
            let [x, y] = first_point(path);
            x.abs() < 1e-3 && (y + 50.0).abs() < 1e-3
        };
        assert!(starts_at_top(&sharp));

        // Outer roundness turns the corners into smooth points: the square
        // (corners at distance 50) bulges towards its circumcircle.
        let round = polystar(r#","sy":2,"os":{"a":0,"k":100}"#)
            .to_path(0.0)
            .unwrap();
        assert!(round.verbs().contains(&Verb::Cubic));
        assert!(starts_at_top(&round));
        assert!(!sharp.contains(skia_rs_core::Point::new(30.0, -30.0)));
        assert!(round.contains(skia_rs_core::Point::new(30.0, -30.0)));
        assert!(!round.contains(skia_rs_core::Point::new(40.0, -40.0)));

        // A polygon has no inner points: "is" changes nothing.
        let inner_only = polystar(r#","sy":2,"is":{"a":0,"k":100}"#)
            .to_path(0.0)
            .unwrap();
        assert_eq!(inner_only.points(), sharp.points());

        // On a star, inner and outer roundness act on their own points.
        let star = polystar(r#","sy":1"#).to_path(0.0).unwrap();
        assert!(!star.verbs().contains(&Verb::Cubic));
        let inner_round = polystar(r#","sy":1,"is":{"a":0,"k":100}"#)
            .to_path(0.0)
            .unwrap();
        assert!(inner_round.verbs().contains(&Verb::Cubic));
        assert!(inner_round.bounds() != star.bounds() || inner_round.points() != star.points());

        // Eight points: a move, seven segments and a close.
        assert_eq!(star.verb_count(), 9);
        assert_eq!(inner_round.verb_count(), 10);
    }

    /// `"d": 3` walks a polystar counter-clockwise from the same start.
    #[test]
    fn test_polystar_direction() {
        let cw = polystar(r#","sy":2"#).to_path(0.0).unwrap();
        let ccw = polystar(r#","sy":2,"d":3"#).to_path(0.0).unwrap();
        let (a, b) = (first_point(&cw), first_point(&ccw));
        assert!((a[0] - b[0]).abs() < 1e-3 && (a[1] - b[1]).abs() < 1e-3);
        let second = |path: &Path| path.points()[1];
        assert!(
            (second(&cw).x - 50.0).abs() < 1e-3,
            "clockwise goes right first"
        );
        assert!(
            (second(&ccw).x + 50.0).abs() < 1e-3,
            "counter-clockwise goes left first"
        );
    }

    #[test]
    fn test_gradient_stroke_parses_dashes_and_miter_like_a_stroke() {
        let members = r#""w":{"a":0,"k":3},"ml":6,"d":[{"n":"d","v":{"a":0,"k":5}},
            {"n":"g","v":{"a":0,"k":2}},{"n":"o","v":{"a":0,"k":1}}]"#;
        let Shape::GradientStroke(gradient) =
            shape_from_json(&format!(r#"{{"ty":"gs",{members}}}"#))
        else {
            panic!("not a gradient stroke");
        };
        let Shape::Stroke(solid) = shape_from_json(&format!(r#"{{"ty":"st",{members}}}"#)) else {
            panic!("not a stroke");
        };
        assert_eq!(gradient.miter_limit, 6.0);
        assert_eq!(gradient.miter_limit, solid.miter_limit);
        assert_eq!(gradient.width_at(0.0), solid.width_at(0.0));
        assert_eq!(gradient.dash_intervals_at(0.0), Some(vec![5.0, 2.0]));
        assert_eq!(
            gradient.dash_intervals_at(0.0),
            solid.dash_intervals_at(0.0)
        );
        assert_eq!(gradient.dash_offset_at(0.0), 1.0);

        let Shape::GradientStroke(plain) = shape_from_json(r#"{"ty":"gs"}"#) else {
            panic!("not a gradient stroke");
        };
        assert_eq!(plain.miter_limit, 4.0);
        assert_eq!(plain.dash_intervals_at(0.0), None);
    }
}
