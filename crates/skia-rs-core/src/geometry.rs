//! Geometric primitives: points, sizes, rectangles, and matrices.
//!
//! This module provides Skia-compatible geometry types.

// The point/vector/matrix/cubic math here is a faithful port of Skia's
// fma-free reference arithmetic; rewriting `a * b + c` as `a.mul_add(b, c)`
// changes the rounding (single fused rounding) and diverges from Skia, so the
// nursery `suboptimal_flops` lint is allowed module-wide.
#![allow(
    clippy::suboptimal_flops,
    reason = "faithful port of Skia's fma-free reference arithmetic; mul_add's fused rounding diverges from Skia"
)]

use crate::Scalar;
use bytemuck::{Pod, Zeroable};

// Saturating float→int conversion helpers now live in `crate::cast`
// (`round_to_i32` / `floor_to_i32` / `ceil_to_i32`), shared across the
// workspace.
use crate::cast::{ceil_to_i32, floor_to_i32, round_to_i32, scalar_from_i32};

/// IEEE float divide that yields ±∞/NaN on divide-by-zero instead of trapping,
/// matching Skia's `sk_ieee_float_divide`.
#[inline]
fn ieee_float_divide(numer: Scalar, denom: Scalar) -> Scalar {
    numer / denom
}

/// Returns a copy of `rect` with left ≤ right and top ≤ bottom, matching Skia's
/// `SkRect::makeSorted`.
#[inline]
const fn sorted_rect(rect: Rect) -> Rect {
    Rect {
        left: rect.left.min(rect.right),
        top: rect.top.min(rect.bottom),
        right: rect.left.max(rect.right),
        bottom: rect.top.max(rect.bottom),
    }
}

// =============================================================================
// Point Types
// =============================================================================

/// A point with integer coordinates.
///
/// Equivalent to Skia's `SkIPoint`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Hash, Pod, Zeroable)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[repr(C)]
pub struct IPoint {
    /// X coordinate.
    pub x: i32,
    /// Y coordinate.
    pub y: i32,
}

impl IPoint {
    /// Creates a new point.
    #[inline]
    #[must_use]
    pub const fn new(x: i32, y: i32) -> Self {
        Self { x, y }
    }

    /// Returns the origin (0, 0).
    #[inline]
    #[must_use]
    pub const fn zero() -> Self {
        Self { x: 0, y: 0 }
    }

    /// Returns true if both coordinates are zero.
    #[inline]
    #[must_use]
    pub const fn is_zero(&self) -> bool {
        self.x == 0 && self.y == 0
    }

    /// Negates both coordinates.
    #[inline]
    #[must_use]
    pub const fn negate(&self) -> Self {
        Self {
            x: self.x.wrapping_neg(),
            y: self.y.wrapping_neg(),
        }
    }

    /// Offsets the point by (dx, dy), saturating at the `i32` limits.
    #[inline]
    #[must_use]
    pub const fn offset(&self, dx: i32, dy: i32) -> Self {
        Self {
            x: self.x.saturating_add(dx),
            y: self.y.saturating_add(dy),
        }
    }
}

/// A point with floating-point coordinates.
///
/// Equivalent to Skia's `SkPoint` / `SkVector`.
#[derive(Debug, Clone, Copy, PartialEq, Default, Pod, Zeroable)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[repr(C)]
pub struct Point {
    /// X coordinate.
    pub x: Scalar,
    /// Y coordinate.
    pub y: Scalar,
}

impl Point {
    /// Creates a new point.
    #[inline]
    #[must_use]
    pub const fn new(x: Scalar, y: Scalar) -> Self {
        Self { x, y }
    }

    /// Returns the origin (0, 0).
    #[inline]
    #[must_use]
    pub const fn zero() -> Self {
        Self { x: 0.0, y: 0.0 }
    }

    /// Returns true if both coordinates are zero.
    #[inline]
    #[must_use]
    pub fn is_zero(&self) -> bool {
        self.x == 0.0 && self.y == 0.0
    }

    /// Returns true if both coordinates are finite (neither NaN nor
    /// infinite).
    #[inline]
    #[must_use]
    pub const fn is_finite(&self) -> bool {
        self.x.is_finite() && self.y.is_finite()
    }

    /// Negates both coordinates.
    #[inline]
    #[must_use]
    pub fn negate(&self) -> Self {
        Self {
            x: -self.x,
            y: -self.y,
        }
    }

    /// Offsets the point by (dx, dy).
    #[inline]
    #[must_use]
    pub fn offset(&self, dx: Scalar, dy: Scalar) -> Self {
        Self {
            x: self.x + dx,
            y: self.y + dy,
        }
    }

    /// Returns the length of the vector from origin to this point.
    #[inline]
    #[must_use]
    pub fn length(&self) -> Scalar {
        self.x.hypot(self.y)
    }

    /// Returns the squared length (avoids sqrt).
    #[inline]
    #[must_use]
    pub fn length_squared(&self) -> Scalar {
        self.x * self.x + self.y * self.y
    }

    /// Returns a normalized (unit length) vector, or zero if length is zero.
    #[inline]
    #[must_use]
    pub fn normalize(&self) -> Self {
        let len = self.length();
        if len > 0.0 {
            Self {
                x: self.x / len,
                y: self.y / len,
            }
        } else {
            Self::zero()
        }
    }

    /// Dot product with another point/vector.
    #[inline]
    #[must_use]
    pub fn dot(&self, other: &Self) -> Scalar {
        self.x * other.x + self.y * other.y
    }

    /// Cross product (returns the z-component of the 3D cross product).
    #[inline]
    #[must_use]
    pub fn cross(&self, other: &Self) -> Scalar {
        self.x * other.y - self.y * other.x
    }

    /// Returns the distance to another point.
    #[inline]
    #[must_use]
    pub fn distance(&self, other: &Self) -> Scalar {
        let dx = self.x - other.x;
        let dy = self.y - other.y;
        dx.hypot(dy)
    }

    /// Scales the point by a factor.
    #[inline]
    #[must_use]
    pub fn scale(&self, factor: Scalar) -> Self {
        Self {
            x: self.x * factor,
            y: self.y * factor,
        }
    }

    /// Linear interpolation between this point and another.
    #[inline]
    #[must_use]
    pub fn lerp(&self, other: Self, t: Scalar) -> Self {
        Self {
            x: self.x + (other.x - self.x) * t,
            y: self.y + (other.y - self.y) * t,
        }
    }
}

impl From<IPoint> for Point {
    #[inline]
    fn from(p: IPoint) -> Self {
        Self {
            x: scalar_from_i32(p.x),
            y: scalar_from_i32(p.y),
        }
    }
}

// Operator implementations for Point
impl std::ops::Add for Point {
    type Output = Self;
    #[inline]
    fn add(self, rhs: Self) -> Self::Output {
        Self {
            x: self.x + rhs.x,
            y: self.y + rhs.y,
        }
    }
}

impl std::ops::AddAssign for Point {
    #[inline]
    fn add_assign(&mut self, rhs: Self) {
        self.x += rhs.x;
        self.y += rhs.y;
    }
}

impl std::ops::Sub for Point {
    type Output = Self;
    #[inline]
    fn sub(self, rhs: Self) -> Self::Output {
        Self {
            x: self.x - rhs.x,
            y: self.y - rhs.y,
        }
    }
}

impl std::ops::SubAssign for Point {
    #[inline]
    fn sub_assign(&mut self, rhs: Self) {
        self.x -= rhs.x;
        self.y -= rhs.y;
    }
}

impl std::ops::Mul<Scalar> for Point {
    type Output = Self;
    #[inline]
    fn mul(self, rhs: Scalar) -> Self::Output {
        Self {
            x: self.x * rhs,
            y: self.y * rhs,
        }
    }
}

impl std::ops::MulAssign<Scalar> for Point {
    #[inline]
    fn mul_assign(&mut self, rhs: Scalar) {
        self.x *= rhs;
        self.y *= rhs;
    }
}

impl std::ops::Div<Scalar> for Point {
    type Output = Self;
    #[inline]
    fn div(self, rhs: Scalar) -> Self::Output {
        Self {
            x: self.x / rhs,
            y: self.y / rhs,
        }
    }
}

impl std::ops::Neg for Point {
    type Output = Self;
    #[inline]
    fn neg(self) -> Self::Output {
        Self {
            x: -self.x,
            y: -self.y,
        }
    }
}

/// A 3D point with floating-point coordinates.
///
/// Equivalent to Skia's `SkPoint3`.
#[derive(Debug, Clone, Copy, PartialEq, Default, Pod, Zeroable)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[repr(C)]
pub struct Point3 {
    /// X coordinate.
    pub x: Scalar,
    /// Y coordinate.
    pub y: Scalar,
    /// Z coordinate.
    pub z: Scalar,
}

impl Point3 {
    /// Creates a new 3D point.
    #[inline]
    #[must_use]
    pub const fn new(x: Scalar, y: Scalar, z: Scalar) -> Self {
        Self { x, y, z }
    }

    /// Returns the origin (0, 0, 0).
    #[inline]
    #[must_use]
    pub const fn zero() -> Self {
        Self {
            x: 0.0,
            y: 0.0,
            z: 0.0,
        }
    }

    /// Returns the length of the vector.
    #[inline]
    #[must_use]
    pub fn length(&self) -> Scalar {
        (self.x * self.x + self.y * self.y + self.z * self.z).sqrt()
    }

    /// Dot product with another 3D point/vector.
    #[inline]
    #[must_use]
    pub fn dot(&self, other: &Self) -> Scalar {
        self.x * other.x + self.y * other.y + self.z * other.z
    }

    /// Cross product.
    #[inline]
    #[must_use]
    pub fn cross(&self, other: &Self) -> Self {
        Self {
            x: self.y * other.z - self.z * other.y,
            y: self.z * other.x - self.x * other.z,
            z: self.x * other.y - self.y * other.x,
        }
    }
}

// =============================================================================
// Size Types
// =============================================================================

/// A size with integer dimensions.
///
/// Equivalent to Skia's `SkISize`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Hash, Pod, Zeroable)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[repr(C)]
pub struct ISize {
    /// Width.
    pub width: i32,
    /// Height.
    pub height: i32,
}

impl ISize {
    /// Creates a new size.
    #[inline]
    #[must_use]
    pub const fn new(width: i32, height: i32) -> Self {
        Self { width, height }
    }

    /// Returns an empty size (0, 0).
    #[inline]
    #[must_use]
    pub const fn empty() -> Self {
        Self {
            width: 0,
            height: 0,
        }
    }

    /// Returns true if width or height is <= 0.
    #[inline]
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.width <= 0 || self.height <= 0
    }

    /// Returns the area (width * height).
    #[inline]
    #[must_use]
    pub const fn area(&self) -> i64 {
        self.width as i64 * self.height as i64
    }
}

/// A size with floating-point dimensions.
///
/// Equivalent to Skia's `SkSize`.
#[derive(Debug, Clone, Copy, PartialEq, Default, Pod, Zeroable)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[repr(C)]
pub struct Size {
    /// Width.
    pub width: Scalar,
    /// Height.
    pub height: Scalar,
}

impl Size {
    /// Creates a new size.
    #[inline]
    #[must_use]
    pub const fn new(width: Scalar, height: Scalar) -> Self {
        Self { width, height }
    }

    /// Returns an empty size (0, 0).
    #[inline]
    #[must_use]
    pub const fn empty() -> Self {
        Self {
            width: 0.0,
            height: 0.0,
        }
    }

    /// Returns true if width or height is <= 0.
    #[inline]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.width <= 0.0 || self.height <= 0.0
    }

    /// Returns the area (width * height).
    #[inline]
    #[must_use]
    pub fn area(&self) -> Scalar {
        self.width * self.height
    }

    /// Converts to integer size by truncating.
    #[inline]
    #[must_use]
    #[allow(
        clippy::cast_possible_truncation,
        reason = "documented truncating Size→ISize conversion; Rust's saturating float cast is the intended behavior"
    )]
    pub const fn to_isize(&self) -> ISize {
        ISize {
            width: self.width as i32,
            height: self.height as i32,
        }
    }

    /// Converts to integer size by rounding.
    ///
    /// Uses Skia's `SkScalarRoundToInt` (round half toward +∞, saturating).
    #[inline]
    #[must_use]
    pub fn to_isize_round(&self) -> ISize {
        ISize {
            width: round_to_i32(self.width),
            height: round_to_i32(self.height),
        }
    }
}

impl From<ISize> for Size {
    #[inline]
    fn from(s: ISize) -> Self {
        Self {
            width: scalar_from_i32(s.width),
            height: scalar_from_i32(s.height),
        }
    }
}

// =============================================================================
// Rectangle Types
// =============================================================================

/// A rectangle with integer coordinates.
///
/// Equivalent to Skia's `SkIRect`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Hash, Pod, Zeroable)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[repr(C)]
pub struct IRect {
    /// Left edge.
    pub left: i32,
    /// Top edge.
    pub top: i32,
    /// Right edge.
    pub right: i32,
    /// Bottom edge.
    pub bottom: i32,
}

impl IRect {
    /// Creates a new rectangle from edges.
    #[inline]
    #[must_use]
    pub const fn new(left: i32, top: i32, right: i32, bottom: i32) -> Self {
        Self {
            left,
            top,
            right,
            bottom,
        }
    }

    /// Creates a rectangle from origin and size.
    ///
    /// Right/bottom edges are computed with saturating addition, matching
    /// Skia's `SkIRect::MakeXYWH` (`Sk32_sat_add`).
    #[inline]
    #[must_use]
    pub const fn from_xywh(x: i32, y: i32, width: i32, height: i32) -> Self {
        Self {
            left: x,
            top: y,
            right: x.saturating_add(width),
            bottom: y.saturating_add(height),
        }
    }

    /// Creates a rectangle from size (origin at 0,0).
    #[inline]
    #[must_use]
    pub const fn from_size(size: ISize) -> Self {
        Self {
            left: 0,
            top: 0,
            right: size.width,
            bottom: size.height,
        }
    }

    /// Returns an empty rectangle.
    #[inline]
    #[must_use]
    pub const fn empty() -> Self {
        Self {
            left: 0,
            top: 0,
            right: 0,
            bottom: 0,
        }
    }

    /// Returns the width.
    #[inline]
    #[must_use]
    pub const fn width(&self) -> i32 {
        // Wrapping, like Skia's `Sk32_can_overflow_sub`: a rect whose span
        // exceeds `i32` reports as empty via `is_empty`.
        self.right.wrapping_sub(self.left)
    }

    /// Returns the height.
    #[inline]
    #[must_use]
    pub const fn height(&self) -> i32 {
        self.bottom.wrapping_sub(self.top)
    }

    /// Returns the size.
    #[inline]
    #[must_use]
    pub const fn size(&self) -> ISize {
        ISize {
            width: self.width(),
            height: self.height(),
        }
    }

    /// Returns true if the rectangle has zero or negative area.
    #[inline]
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        // Matches `SkIRect::isEmpty`: also empty when the width or height
        // does not fit in an `i32`, so `width()`/`height()` are always
        // positive for a non-empty rect.
        let w = self.right as i64 - self.left as i64;
        let h = self.bottom as i64 - self.top as i64;
        w <= 0 || h <= 0 || w > i32::MAX as i64 || h > i32::MAX as i64
    }

    /// Returns true if the point is inside the rectangle.
    #[inline]
    #[must_use]
    pub const fn contains(&self, x: i32, y: i32) -> bool {
        x >= self.left && x < self.right && y >= self.top && y < self.bottom
    }

    /// Returns the intersection of two rectangles, or None if they don't intersect.
    #[inline]
    #[must_use]
    pub fn intersect(&self, other: &Self) -> Option<Self> {
        let left = self.left.max(other.left);
        let top = self.top.max(other.top);
        let right = self.right.min(other.right);
        let bottom = self.bottom.min(other.bottom);

        // Matches `SkIRect::intersect`: the result must itself be non-empty,
        // which also rejects a span that does not fit in an `i32` (only
        // possible when an operand already had such a span).
        let result = Self {
            left,
            top,
            right,
            bottom,
        };
        if result.is_empty() {
            None
        } else {
            Some(result)
        }
    }

    /// Returns the union (bounding box) of two rectangles.
    #[inline]
    #[must_use]
    pub fn union(&self, other: &Self) -> Self {
        if self.is_empty() {
            return *other;
        }
        if other.is_empty() {
            return *self;
        }
        Self {
            left: self.left.min(other.left),
            top: self.top.min(other.top),
            right: self.right.max(other.right),
            bottom: self.bottom.max(other.bottom),
        }
    }

    /// Offsets the rectangle by (dx, dy), saturating at the `i32` limits.
    #[inline]
    #[must_use]
    pub const fn offset(&self, dx: i32, dy: i32) -> Self {
        Self {
            left: self.left.saturating_add(dx),
            top: self.top.saturating_add(dy),
            right: self.right.saturating_add(dx),
            bottom: self.bottom.saturating_add(dy),
        }
    }

    /// Convert to a floating-point Rect.
    #[inline]
    #[must_use]
    pub const fn to_rect(&self) -> Rect {
        Rect::new(
            scalar_from_i32(self.left),
            scalar_from_i32(self.top),
            scalar_from_i32(self.right),
            scalar_from_i32(self.bottom),
        )
    }

    /// Insets the rectangle by (dx, dy) on each side, saturating at the
    /// `i32` limits.
    #[inline]
    #[must_use]
    pub const fn inset(&self, dx: i32, dy: i32) -> Self {
        Self {
            left: self.left.saturating_add(dx),
            top: self.top.saturating_add(dy),
            right: self.right.saturating_sub(dx),
            bottom: self.bottom.saturating_sub(dy),
        }
    }
}

/// A rectangle with floating-point coordinates.
///
/// Equivalent to Skia's `SkRect`.
#[derive(Debug, Clone, Copy, PartialEq, Default, Pod, Zeroable)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[repr(C)]
pub struct Rect {
    /// Left edge.
    pub left: Scalar,
    /// Top edge.
    pub top: Scalar,
    /// Right edge.
    pub right: Scalar,
    /// Bottom edge.
    pub bottom: Scalar,
}

impl Rect {
    /// Empty rectangle constant.
    pub const EMPTY: Self = Self {
        left: 0.0,
        top: 0.0,
        right: 0.0,
        bottom: 0.0,
    };

    /// Creates a new rectangle from edges.
    #[inline]
    #[must_use]
    pub const fn new(left: Scalar, top: Scalar, right: Scalar, bottom: Scalar) -> Self {
        Self {
            left,
            top,
            right,
            bottom,
        }
    }

    /// Creates a rectangle from origin and size.
    #[inline]
    #[must_use]
    pub const fn from_xywh(x: Scalar, y: Scalar, width: Scalar, height: Scalar) -> Self {
        Self {
            left: x,
            top: y,
            right: x + width,
            bottom: y + height,
        }
    }

    /// Creates a rectangle from size (origin at 0,0).
    #[inline]
    #[must_use]
    pub const fn from_size(size: Size) -> Self {
        Self {
            left: 0.0,
            top: 0.0,
            right: size.width,
            bottom: size.height,
        }
    }

    /// Creates a rectangle from center and half-width/half-height.
    #[inline]
    #[must_use]
    pub fn from_center(center: Point, half_width: Scalar, half_height: Scalar) -> Self {
        Self {
            left: center.x - half_width,
            top: center.y - half_height,
            right: center.x + half_width,
            bottom: center.y + half_height,
        }
    }

    /// Returns an empty rectangle.
    #[inline]
    #[must_use]
    pub const fn empty() -> Self {
        Self::EMPTY
    }

    /// Returns the width.
    #[inline]
    #[must_use]
    pub fn width(&self) -> Scalar {
        self.right - self.left
    }

    /// Returns the height.
    #[inline]
    #[must_use]
    pub fn height(&self) -> Scalar {
        self.bottom - self.top
    }

    /// Returns the size.
    #[inline]
    #[must_use]
    pub fn size(&self) -> Size {
        Size {
            width: self.width(),
            height: self.height(),
        }
    }

    /// Returns the center point.
    #[inline]
    #[must_use]
    pub const fn center(&self) -> Point {
        Point {
            x: f32::midpoint(self.left, self.right),
            y: f32::midpoint(self.top, self.bottom),
        }
    }

    /// Returns true if the rectangle has zero or negative area.
    ///
    /// Written as the negation of a non-empty rect (matching Skia's
    /// `SkRect::isEmpty`) so any NaN coordinate reports empty.
    #[inline]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        !(self.left < self.right && self.top < self.bottom)
    }

    /// Returns true if all coordinates are finite.
    #[inline]
    #[must_use]
    pub const fn is_finite(&self) -> bool {
        self.left.is_finite()
            && self.top.is_finite()
            && self.right.is_finite()
            && self.bottom.is_finite()
    }

    /// Returns true if the point (x, y) is inside the rectangle.
    #[inline]
    #[must_use]
    pub fn contains_xy(&self, x: Scalar, y: Scalar) -> bool {
        x >= self.left && x < self.right && y >= self.top && y < self.bottom
    }

    /// Returns true if the point is inside the rectangle.
    #[inline]
    #[must_use]
    pub fn contains(&self, point: Point) -> bool {
        self.contains_xy(point.x, point.y)
    }

    /// Returns true if this rectangle contains the other rectangle.
    ///
    /// Returns false if either rectangle is empty, matching Skia's
    /// `SkRect::contains(const SkRect&)`.
    #[inline]
    #[must_use]
    pub fn contains_rect(&self, other: &Self) -> bool {
        !other.is_empty()
            && !self.is_empty()
            && self.left <= other.left
            && self.top <= other.top
            && self.right >= other.right
            && self.bottom >= other.bottom
    }

    /// Returns the intersection of two rectangles, or None if they don't intersect.
    #[inline]
    #[must_use]
    pub fn intersect(&self, other: &Self) -> Option<Self> {
        let left = self.left.max(other.left);
        let top = self.top.max(other.top);
        let right = self.right.min(other.right);
        let bottom = self.bottom.min(other.bottom);

        if left < right && top < bottom {
            Some(Self {
                left,
                top,
                right,
                bottom,
            })
        } else {
            None
        }
    }

    /// Returns true if this rectangle intersects with another.
    #[inline]
    #[must_use]
    pub fn intersects(&self, other: &Self) -> bool {
        // Matches `SkRect::Intersects`: the intersection itself must have
        // positive area, so an empty rect never intersects anything (the
        // pairwise edge test reports an empty rect lying inside another).
        let left = self.left.max(other.left);
        let right = self.right.min(other.right);
        let top = self.top.max(other.top);
        let bottom = self.bottom.min(other.bottom);
        left < right && top < bottom
    }

    /// Returns the union (bounding box) of two rectangles.
    #[inline]
    #[must_use]
    pub fn union(&self, other: &Self) -> Self {
        if self.is_empty() {
            return *other;
        }
        if other.is_empty() {
            return *self;
        }
        Self {
            left: self.left.min(other.left),
            top: self.top.min(other.top),
            right: self.right.max(other.right),
            bottom: self.bottom.max(other.bottom),
        }
    }

    /// Alias for union - joins two rectangles into their bounding box.
    #[inline]
    #[must_use]
    pub fn join(&self, other: &Self) -> Self {
        self.union(other)
    }

    /// Offsets the rectangle by (dx, dy).
    #[inline]
    #[must_use]
    pub fn offset(&self, dx: Scalar, dy: Scalar) -> Self {
        Self {
            left: self.left + dx,
            top: self.top + dy,
            right: self.right + dx,
            bottom: self.bottom + dy,
        }
    }

    /// Insets the rectangle by (dx, dy) on each side.
    #[inline]
    #[must_use]
    pub fn inset(&self, dx: Scalar, dy: Scalar) -> Self {
        Self {
            left: self.left + dx,
            top: self.top + dy,
            right: self.right - dx,
            bottom: self.bottom - dy,
        }
    }

    /// Rounds to the smallest enclosing integer rectangle.
    ///
    /// Uses Skia's saturating float→int casts (`SkRect::roundOut`).
    #[inline]
    #[must_use]
    pub fn round_out(&self) -> IRect {
        IRect {
            left: floor_to_i32(self.left),
            top: floor_to_i32(self.top),
            right: ceil_to_i32(self.right),
            bottom: ceil_to_i32(self.bottom),
        }
    }

    /// Rounds to the largest enclosed integer rectangle.
    ///
    /// Uses Skia's saturating float→int casts (`SkRect::roundIn`).
    #[inline]
    #[must_use]
    pub fn round_in(&self) -> IRect {
        IRect {
            left: ceil_to_i32(self.left),
            top: ceil_to_i32(self.top),
            right: floor_to_i32(self.right),
            bottom: floor_to_i32(self.bottom),
        }
    }

    /// Rounds to nearest integer rectangle.
    ///
    /// Uses Skia's `round_to_i32` (round half toward +∞, saturating), so
    /// NaN and out-of-range coordinates saturate rather than becoming zero.
    #[inline]
    #[must_use]
    pub fn round(&self) -> IRect {
        IRect {
            left: round_to_i32(self.left),
            top: round_to_i32(self.top),
            right: round_to_i32(self.right),
            bottom: round_to_i32(self.bottom),
        }
    }
}

impl From<IRect> for Rect {
    #[inline]
    fn from(r: IRect) -> Self {
        Self {
            left: scalar_from_i32(r.left),
            top: scalar_from_i32(r.top),
            right: scalar_from_i32(r.right),
            bottom: scalar_from_i32(r.bottom),
        }
    }
}

// =============================================================================
// Rounded Rectangle
// =============================================================================

/// A rectangle with rounded corners.
///
/// Equivalent to Skia's `SkRRect`.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
#[cfg_attr(
    feature = "serde",
    derive(serde::Serialize, serde::Deserialize),
    serde(try_from = "RRectData")
)]
pub struct RRect {
    /// The bounding rectangle.
    pub rect: Rect,
    /// Corner radii: [top-left, top-right, bottom-right, bottom-left].
    /// Each corner has (x-radius, y-radius).
    pub radii: [Point; 4],
}

/// The serialized fields of an [`RRect`], validated like
/// `SkRRect::readFromMemory` (`AreRectAndRadiiValid`) when deserializing.
#[cfg(feature = "serde")]
#[derive(serde::Deserialize)]
struct RRectData {
    rect: Rect,
    radii: [Point; 4],
}

/// A serialized [`RRect`] whose rect is unsorted or non-finite, or whose
/// radius is out of range.
#[cfg(feature = "serde")]
#[derive(Debug, thiserror::Error)]
#[error("invalid RRect: unsorted or non-finite rect, or a radius out of range")]
struct InvalidRRect;

#[cfg(feature = "serde")]
impl TryFrom<RRectData> for RRect {
    type Error = InvalidRRect;

    fn try_from(data: RRectData) -> Result<Self, Self::Error> {
        // SkRRect's are_radius_check_predicates_valid, per axis.
        let valid = |rad: Scalar, min: Scalar, max: Scalar| {
            min <= max && rad <= max - min && min + rad <= max && max - rad >= min && rad >= 0.0
        };
        let r = data.rect;
        let sorted = r.left <= r.right && r.top <= r.bottom;
        let finite = [r.left, r.top, r.right, r.bottom]
            .iter()
            .all(|v| v.is_finite());
        let radii_ok = data
            .radii
            .iter()
            .all(|p| valid(p.x, r.left, r.right) && valid(p.y, r.top, r.bottom));
        if finite && sorted && radii_ok {
            // SkRRect::readFromMemory then normalizes through setRectRadii.
            Ok(Self::from_rect_radii(data.rect, data.radii))
        } else {
            Err(InvalidRRect)
        }
    }
}

/// `SkRRect`'s `clamp_to_zero`: a corner with either radius `<= 0` becomes
/// square. Returns whether every corner is square.
fn clamp_radii_to_zero(radii: &mut [Point; 4]) -> bool {
    let mut all_square = true;
    for r in radii.iter_mut() {
        if r.x <= 0.0 || r.y <= 0.0 {
            *r = Point::zero();
        } else {
            all_square = false;
        }
    }
    all_square
}

/// `SkRRect`'s `compute_min_scale`.
fn compute_min_scale(rad1: Scalar, rad2: Scalar, limit: f64, cur_min: f64) -> f64 {
    let sum = f64::from(rad1) + f64::from(rad2);
    if sum > limit {
        cur_min.min(limit / sum)
    } else {
        cur_min
    }
}

/// `SkRRect`'s `flush_to_zero`: a radius too small to change the sum is
/// zeroed.
#[allow(clippy::float_cmp, reason = "exact absorption test, as in Skia")]
fn flush_to_zero(a: Scalar, b: Scalar) -> (Scalar, Scalar) {
    if a + b == a {
        (a, 0.0)
    } else if a + b == b {
        (0.0, b)
    } else {
        (a, b)
    }
}

/// `nextafterf(x, 0)`.
fn next_toward_zero(x: Scalar) -> Scalar {
    if x == 0.0 || x.is_nan() {
        x
    } else {
        Scalar::from_bits(x.to_bits() - 1)
    }
}

/// `SkScaleToSides::AdjustRadii`: scales the pair, then steps radii down
/// so they fit between `min_coord` and `max_coord` despite float rounding.
#[allow(
    clippy::cast_possible_truncation,
    reason = "f64 -> f32 narrowing, as in SkScaleToSides"
)]
fn adjust_radii(
    scale: f64,
    a: Scalar,
    b: Scalar,
    min_coord: Scalar,
    max_coord: Scalar,
) -> (Scalar, Scalar) {
    let limit = (f64::from(max_coord) - f64::from(min_coord)).min(f64::from(max_coord - min_coord));
    let (mut a, mut b) = (a, b);
    if scale < 1.0 {
        a = (f64::from(a) * scale) as Scalar;
        b = (f64::from(b) * scale) as Scalar;
    }
    if max_coord - b < min_coord {
        b = next_toward_zero(max_coord - min_coord);
    }
    if min_coord + a > max_coord {
        a = next_toward_zero(max_coord - min_coord);
    }
    if f64::from(a + b) > limit {
        let a_is_min = a <= b;
        let new_min = if a_is_min { a } else { b };
        let mut new_max = (limit - f64::from(new_min)) as Scalar;
        loop {
            if !(f64::from(new_max + new_min) > limit && new_max > 0.0) {
                break;
            }
            new_max = next_toward_zero(new_max);
        }
        if a_is_min {
            b = new_max;
        } else {
            a = new_max;
        }
    }
    (a, b)
}

/// Corner indices for `RRect`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[repr(u8)]
pub enum Corner {
    /// Top-left corner.
    TopLeft = 0,
    /// Top-right corner.
    TopRight = 1,
    /// Bottom-right corner.
    BottomRight = 2,
    /// Bottom-left corner.
    BottomLeft = 3,
}

impl RRect {
    /// Creates a rounded rectangle with the same x/y radius for all corners.
    ///
    /// Matches Skia's `SkRRect::setRectXY`:
    /// - the rect is sorted and, if empty or non-finite, yields a square-corner
    ///   (or empty) rect rather than panicking;
    /// - oversized radii are scaled by the single factor
    ///   `min(w / (2·xRad), h / (2·yRad))`, preserving aspect ratio;
    /// - if **either** radius is ≤ 0, both become zero (square corners).
    #[must_use]
    pub fn from_rect_xy(rect: Rect, mut x_rad: Scalar, mut y_rad: Scalar) -> Self {
        // initializeRect: reject non-finite, sort, empty-handle.
        if !rect.is_finite() {
            return Self::default();
        }
        let rect = sorted_rect(rect);
        if rect.is_empty() {
            return Self::from_rect(rect);
        }

        // Devolve into a simple rect if the radii aren't finite.
        if !(x_rad.is_finite() && y_rad.is_finite()) {
            x_rad = 0.0;
            y_rad = 0.0;
        }

        // Proportionally scale down radii that don't fit, preserving aspect.
        let w = rect.width();
        let h = rect.height();
        if w < x_rad + x_rad || h < y_rad + y_rad {
            // At most one divide is by zero, and neither numerator is zero.
            let scale =
                ieee_float_divide(w, x_rad + x_rad).min(ieee_float_divide(h, y_rad + y_rad));
            x_rad *= scale;
            y_rad *= scale;
        }

        // If either radius collapsed to zero (or below), all corners are square.
        if x_rad <= 0.0 || y_rad <= 0.0 {
            return Self::from_rect(rect);
        }

        let radius = Point::new(x_rad, y_rad);
        Self {
            rect,
            radii: [radius, radius, radius, radius],
        }
    }

    /// Creates a rounded rectangle with per-corner radii (upper-left,
    /// upper-right, lower-right, lower-left), like `SkRRect::setRectRadii`.
    ///
    /// A non-finite rect gives the empty rrect, and the rect is sorted. Non-
    /// finite radii give a plain rect. A corner with either radius `<= 0` is
    /// square. Radii that overlap along a side are scaled down together to
    /// fit (`scaleRadii`, CSS "overlapping curves").
    #[must_use]
    pub fn from_rect_radii(rect: Rect, radii: [Point; 4]) -> Self {
        let base = Self::from_rect(rect);
        if !rect.is_finite() || base.rect.is_empty() {
            return base;
        }
        if radii.iter().any(|p| !p.x.is_finite() || !p.y.is_finite()) {
            return base;
        }
        let mut radii = radii;
        if clamp_radii_to_zero(&mut radii) {
            return base;
        }
        let mut rr = Self {
            rect: base.rect,
            radii,
        };
        rr.scale_radii();
        rr
    }

    /// `SkRRect::scaleRadii`: scales all radii by the smallest ratio of a
    /// side to the sum of its two radii (if below 1), then fixes up float
    /// precision so each pair fits its side.
    #[allow(
        clippy::float_cmp,
        reason = "exact comparisons, as in SkRRect::scaleRadii"
    )]
    fn scale_radii(&mut self) {
        let r = &mut self.radii;
        let was_simple = r[0] == r[1] && r[0] == r[2] && r[0] == r[3];
        let was_circular = was_simple && r[0].x == r[0].y;
        let (left, top, right, bottom) = (
            self.rect.left,
            self.rect.top,
            self.rect.right,
            self.rect.bottom,
        );
        let width = f64::from(right) - f64::from(left);
        let height = f64::from(bottom) - f64::from(top);
        let mut scale = 1.0;
        scale = compute_min_scale(r[0].x, r[1].x, width, scale);
        scale = compute_min_scale(r[1].y, r[2].y, height, scale);
        scale = compute_min_scale(r[2].x, r[3].x, width, scale);
        scale = compute_min_scale(r[3].y, r[0].y, height, scale);

        (r[0].x, r[1].x) = flush_to_zero(r[0].x, r[1].x);
        (r[1].y, r[2].y) = flush_to_zero(r[1].y, r[2].y);
        (r[2].x, r[3].x) = flush_to_zero(r[2].x, r[3].x);
        (r[3].y, r[0].y) = flush_to_zero(r[3].y, r[0].y);

        // Argument order exactly as SkRRect::scaleRadii (the bottom edge
        // passes lower-left before lower-right, the left edge upper-left
        // before lower-left); AdjustRadii scales only when scale < 1 but
        // always applies its float fix-ups.
        (r[0].x, r[1].x) = adjust_radii(scale, r[0].x, r[1].x, left, right);
        (r[1].y, r[2].y) = adjust_radii(scale, r[1].y, r[2].y, top, bottom);
        (r[3].x, r[2].x) = adjust_radii(scale, r[3].x, r[2].x, left, right);
        (r[0].y, r[3].y) = adjust_radii(scale, r[0].y, r[3].y, top, bottom);

        // Adjusting may zero one radius of a corner: square it. Keep a
        // simple (and circular) rrect symmetric if 1-ulp fixes broke it.
        if !clamp_radii_to_zero(r) && was_simple {
            let mut min_x = r.iter().map(|p| p.x).fold(Scalar::INFINITY, Scalar::min);
            let mut min_y = r.iter().map(|p| p.y).fold(Scalar::INFINITY, Scalar::min);
            if was_circular {
                min_x = min_x.min(min_y);
                min_y = min_x;
            }
            *r = [Point::new(min_x, min_y); 4];
        }
    }

    /// Creates a rounded rectangle with a uniform radius.
    #[inline]
    #[must_use]
    pub fn from_rect_radius(rect: Rect, radius: Scalar) -> Self {
        Self::from_rect_xy(rect, radius, radius)
    }

    /// Creates a simple (non-rounded) rectangle.
    #[inline]
    #[must_use]
    pub const fn from_rect(rect: Rect) -> Self {
        // SkRRect::setRect (initializeRect): a non-finite rect gives the
        // empty rrect, and the rect is sorted.
        let finite = rect.left.is_finite()
            && rect.top.is_finite()
            && rect.right.is_finite()
            && rect.bottom.is_finite();
        let rect = if finite {
            Rect::new(
                rect.left.min(rect.right),
                rect.top.min(rect.bottom),
                rect.left.max(rect.right),
                rect.top.max(rect.bottom),
            )
        } else {
            Rect::EMPTY
        };
        Self {
            rect,
            radii: [Point::zero(); 4],
        }
    }

    /// Creates an oval inscribed in the rectangle.
    ///
    /// Matches Skia's `SkRRect::setOval`: the rect is sorted first, and the
    /// radii are half of the sorted dimensions (so inverted rects don't
    /// misbehave).
    #[inline]
    #[must_use]
    pub fn from_oval(rect: Rect) -> Self {
        if !rect.is_finite() {
            return Self::default();
        }
        let rect = sorted_rect(rect);
        let x_rad = rect.width() * 0.5;
        let y_rad = rect.height() * 0.5;
        Self::from_rect_xy(rect, x_rad, y_rad)
    }

    /// Returns the bounding rectangle.
    #[inline]
    #[must_use]
    pub const fn rect(&self) -> &Rect {
        &self.rect
    }

    /// Returns the radius for a specific corner.
    #[inline]
    #[must_use]
    pub const fn radius(&self, corner: Corner) -> Point {
        self.radii[corner as usize]
    }

    /// Returns true if all corners have zero radius.
    #[inline]
    #[must_use]
    pub fn is_rect(&self) -> bool {
        self.radii.iter().all(|r| r.x == 0.0 && r.y == 0.0)
    }

    /// Returns true if this is an oval (all corners have the same radius equal to half the dimensions).
    #[inline]
    #[must_use]
    pub fn is_oval(&self) -> bool {
        let x_rad = self.rect.width() * 0.5;
        let y_rad = self.rect.height() * 0.5;
        self.radii
            .iter()
            .all(|r| (r.x - x_rad).abs() < 1e-6 && (r.y - y_rad).abs() < 1e-6)
    }

    /// Returns true if all corners have the same radius.
    #[inline]
    #[must_use]
    pub fn is_simple(&self) -> bool {
        let first = self.radii[0];
        self.radii.iter().all(|r| *r == first)
    }
}

// =============================================================================
// Matrix (3x3)
// =============================================================================

/// A 3x3 transformation matrix.
///
/// Equivalent to Skia's `SkMatrix`.
///
/// The matrix is stored in row-major order:
/// ```text
/// | scale_x  skew_x   trans_x |
/// | skew_y   scale_y  trans_y |
/// | persp_0  persp_1  persp_2 |
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Matrix {
    /// Matrix values in row-major order.
    pub values: [Scalar; 9],
}

impl Default for Matrix {
    fn default() -> Self {
        Self::IDENTITY
    }
}

/// Skia's `SK_ScalarNearlyZero` (`1 / (1 << 12)`): the default tolerance for
/// near-zero scalar comparisons in matrix classification.
const SCALAR_NEARLY_ZERO: Scalar = 1.0 / 4096.0;

/// `SkScalarSinSnapToZero` / `SkScalarCosSnapToZero`: sin and cos with
/// values within `SCALAR_NEARLY_ZERO` of zero snapped to it, as
/// `SkMatrix::setRotate` uses, so multiples of 90 degrees give exact zeros.
fn snapped_sin_cos(radians: Scalar) -> (Scalar, Scalar) {
    let (sin, cos) = radians.sin_cos();
    let snap = |v: Scalar| {
        if v.abs() <= SCALAR_NEARLY_ZERO {
            0.0
        } else {
            v
        }
    };
    (snap(sin), snap(cos))
}

impl Matrix {
    /// The identity matrix constant.
    pub const IDENTITY: Self = Self {
        values: [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
    };

    /// Index constants for matrix elements.
    pub const SCALE_X: usize = 0;
    /// Skew X index.
    pub const SKEW_X: usize = 1;
    /// Translate X index.
    pub const TRANS_X: usize = 2;
    /// Skew Y index.
    pub const SKEW_Y: usize = 3;
    /// Scale Y index.
    pub const SCALE_Y: usize = 4;
    /// Translate Y index.
    pub const TRANS_Y: usize = 5;
    /// Perspective 0 index.
    pub const PERSP_0: usize = 6;
    /// Perspective 1 index.
    pub const PERSP_1: usize = 7;
    /// Perspective 2 index.
    pub const PERSP_2: usize = 8;

    /// Creates the identity matrix.
    #[inline]
    #[must_use]
    pub const fn identity() -> Self {
        Self::IDENTITY
    }

    /// Creates a translation matrix.
    #[inline]
    #[must_use]
    pub const fn translate(dx: Scalar, dy: Scalar) -> Self {
        Self {
            values: [1.0, 0.0, dx, 0.0, 1.0, dy, 0.0, 0.0, 1.0],
        }
    }

    /// Creates a scale matrix.
    #[inline]
    #[must_use]
    pub const fn scale(sx: Scalar, sy: Scalar) -> Self {
        Self {
            values: [sx, 0.0, 0.0, 0.0, sy, 0.0, 0.0, 0.0, 1.0],
        }
    }

    /// Creates a rotation matrix (angle in radians).
    #[inline]
    #[must_use]
    pub fn rotate(radians: Scalar) -> Self {
        let (sin, cos) = snapped_sin_cos(radians);
        Self {
            values: [cos, -sin, 0.0, sin, cos, 0.0, 0.0, 0.0, 1.0],
        }
    }

    /// Creates a rotation matrix around a pivot point.
    #[inline]
    #[must_use]
    pub fn rotate_around(radians: Scalar, pivot: Point) -> Self {
        let (sin, cos) = snapped_sin_cos(radians);
        Self {
            values: [
                cos,
                -sin,
                pivot.x - pivot.x * cos + pivot.y * sin,
                sin,
                cos,
                pivot.y - pivot.x * sin - pivot.y * cos,
                0.0,
                0.0,
                1.0,
            ],
        }
    }

    /// Creates a skew matrix.
    ///
    /// Takes raw skew factors (not angles), matching Skia's `SkMatrix::MakeSkew`.
    /// To skew by an angle, pass `angle.tan()` as the parameter.
    #[inline]
    #[must_use]
    pub const fn skew(kx: Scalar, ky: Scalar) -> Self {
        Self {
            values: [1.0, kx, 0.0, ky, 1.0, 0.0, 0.0, 0.0, 1.0],
        }
    }

    /// Returns true if this is the identity matrix.
    #[inline]
    #[must_use]
    pub fn is_identity(&self) -> bool {
        *self == Self::identity()
    }

    /// Returns true if the matrix only contains translation.
    #[inline]
    #[must_use]
    #[allow(
        clippy::float_cmp,
        reason = "exact comparison is intentional and matches Skia's exact SkScalar comparison"
    )]
    pub fn is_translate(&self) -> bool {
        self.values[Self::SCALE_X] == 1.0
            && self.values[Self::SKEW_X] == 0.0
            && self.values[Self::SKEW_Y] == 0.0
            && self.values[Self::SCALE_Y] == 1.0
            && self.values[Self::PERSP_0] == 0.0
            && self.values[Self::PERSP_1] == 0.0
            && self.values[Self::PERSP_2] == 1.0
    }

    /// Returns true if the matrix maps every rectangle to a rectangle: no
    /// perspective, and either (scale, no skew) or (skew, no scale, i.e. a
    /// 90- or 270-degree rotation), with no zero scale on either axis.
    ///
    /// Corresponds to Skia's `SkMatrix::rectStaysRect`.
    ///
    /// # Examples
    /// ```
    /// use skia_rs_core::Matrix;
    /// assert!(Matrix::scale(2.0, 3.0).rect_stays_rect());
    /// assert!(Matrix::rotate(90.0_f32.to_radians()).rect_stays_rect());
    /// assert!(!Matrix::rotate(45.0_f32.to_radians()).rect_stays_rect());
    /// ```
    #[must_use]
    #[allow(
        clippy::float_cmp,
        reason = "exact comparison is intentional and matches Skia's exact SkScalar comparison"
    )]
    pub fn rect_stays_rect(&self) -> bool {
        if self.has_perspective() {
            return false;
        }
        let v = &self.values;
        let (sx, kx, ky, sy) = (
            v[Self::SCALE_X],
            v[Self::SKEW_X],
            v[Self::SKEW_Y],
            v[Self::SCALE_Y],
        );
        // Exact zero tests, as in Skia (rotate() snaps the sin/cos residue
        // of multiples of 90 degrees to zero, like SkMatrix::setRotate).
        (kx == 0.0 && ky == 0.0 && sx != 0.0 && sy != 0.0)
            || (sx == 0.0 && sy == 0.0 && kx != 0.0 && ky != 0.0)
    }

    /// Returns true if the matrix only contains scale and translation.
    #[inline]
    #[must_use]
    #[allow(
        clippy::float_cmp,
        reason = "exact comparison is intentional and matches Skia's exact SkScalar comparison"
    )]
    pub fn is_scale_translate(&self) -> bool {
        self.values[Self::SKEW_X] == 0.0
            && self.values[Self::SKEW_Y] == 0.0
            && self.values[Self::PERSP_0] == 0.0
            && self.values[Self::PERSP_1] == 0.0
            && self.values[Self::PERSP_2] == 1.0
    }

    /// Returns true if the matrix has a perspective component.
    ///
    /// Corresponds to Skia's `SkMatrix::hasPerspective`.
    #[inline]
    #[must_use]
    #[allow(
        clippy::float_cmp,
        reason = "exact comparison is intentional and matches Skia's exact SkScalar comparison"
    )]
    pub fn has_perspective(&self) -> bool {
        self.values[Self::PERSP_0] != 0.0
            || self.values[Self::PERSP_1] != 0.0
            || self.values[Self::PERSP_2] != 1.0
    }

    /// Returns the largest factor by which the matrix scales any vector (the
    /// larger singular value of its 2x2 linear part), or `None` if the
    /// matrix has perspective or the result is not finite.
    ///
    /// Corresponds to Skia's `SkMatrix::getMaxScale` (which returns `-1`
    /// where this returns `None`).
    ///
    /// # Examples
    /// ```
    /// use skia_rs_core::Matrix;
    /// assert_eq!(Matrix::scale(3.0, 0.5).max_scale(), Some(3.0));
    /// assert!((Matrix::rotate(1.0).max_scale().unwrap() - 1.0).abs() < 1e-6);
    /// ```
    #[must_use]
    pub fn max_scale(&self) -> Option<Scalar> {
        if self.has_perspective() {
            return None;
        }
        let sx = self.values[Self::SCALE_X];
        let kx = self.values[Self::SKEW_X];
        let ky = self.values[Self::SKEW_Y];
        let sy = self.values[Self::SCALE_Y];

        // Eigenvalues of M^T M = [[a, b], [b, c]] are the squared singular
        // values of M (SkMatrix::getMinMaxScaleFactors).
        let a = sx * sx + ky * ky;
        let b = sx * kx + sy * ky;
        let c = kx * kx + sy * sy;
        let b_sq = b * b;
        // SkMatrix::getMinMaxScaleFactors: `bSqd <= SK_ScalarNearlyZero *
        // SK_ScalarNearlyZero` (the square of the tolerance, on b squared).
        let largest_sq = if b_sq <= SCALAR_NEARLY_ZERO * SCALAR_NEARLY_ZERO {
            a.max(c)
        } else {
            let a_minus_c = a - c;
            let half_sum = f32::midpoint(a, c);
            let x = (a_minus_c * a_minus_c + 4.0 * b_sq).sqrt() * 0.5;
            half_sum + x
        };
        let scale = largest_sq.sqrt();
        scale.is_finite().then_some(scale)
    }

    /// Returns true if the matrix contains only translation, rotation,
    /// reflection, and uniform scale, so it preserves angles and maps
    /// circles to circles.
    ///
    /// Corresponds to Skia's `SkMatrix::isSimilarity()` with the default
    /// tolerance (`SK_ScalarNearlyZero`).
    ///
    /// # Examples
    /// ```
    /// use skia_rs_core::Matrix;
    /// assert!(Matrix::scale(2.0, 2.0).is_similarity());
    /// assert!(Matrix::rotate(0.5).is_similarity());
    /// assert!(!Matrix::scale(4.0, 1.0).is_similarity());
    /// ```
    #[inline]
    #[must_use]
    pub fn is_similarity(&self) -> bool {
        self.is_similarity_with_tolerance(SCALAR_NEARLY_ZERO)
    }

    /// [`is_similarity`](Self::is_similarity) with an explicit tolerance
    /// for comparing the 2x2 linear part.
    ///
    /// Corresponds to Skia's `SkMatrix::isSimilarity(SkScalar tol)`. As in
    /// Skia, `tol` only applies to matrices with skew: a scale + translate
    /// matrix compares `|sx|` and `|sy|` with the default near-zero
    /// tolerance.
    #[must_use]
    #[allow(
        clippy::float_cmp,
        reason = "exact zero tests mirror Skia's type-mask classification"
    )]
    pub fn is_similarity_with_tolerance(&self, tol: Scalar) -> bool {
        if self.has_perspective() {
            return false;
        }
        let mx = self.values[Self::SCALE_X];
        let my = self.values[Self::SCALE_Y];
        let sx = self.values[Self::SKEW_X];
        let sy = self.values[Self::SKEW_Y];

        if sx == 0.0 && sy == 0.0 {
            // Scale + translate only: uniform (possibly mirrored) scale.
            return mx.abs() > SCALAR_NEARLY_ZERO
                && (mx.abs() - my.abs()).abs() <= SCALAR_NEARLY_ZERO;
        }

        // A degenerate 2x2 collapses the plane; it is not a similarity.
        let perp_dot = mx * my - sx * sy;
        if perp_dot.abs() <= SCALAR_NEARLY_ZERO * SCALAR_NEARLY_ZERO {
            return false;
        }

        // Rotation (+ uniform scale) or reflection (+ uniform scale): the
        // basis vectors are 90-degree rotations of each other.
        ((mx - my).abs() <= tol && (sx + sy).abs() <= tol)
            || ((mx + my).abs() <= tol && (sx - sy).abs() <= tol)
    }

    /// Returns the translation component.
    #[inline]
    #[must_use]
    pub const fn translation(&self) -> Point {
        Point {
            x: self.values[Self::TRANS_X],
            y: self.values[Self::TRANS_Y],
        }
    }

    /// Returns the X scale factor.
    #[inline]
    #[must_use]
    pub const fn scale_x(&self) -> Scalar {
        self.values[Self::SCALE_X]
    }

    /// Returns the Y scale factor.
    #[inline]
    #[must_use]
    pub const fn scale_y(&self) -> Scalar {
        self.values[Self::SCALE_Y]
    }

    /// Returns the X skew factor.
    #[inline]
    #[must_use]
    pub const fn skew_x(&self) -> Scalar {
        self.values[Self::SKEW_X]
    }

    /// Returns the Y skew factor.
    #[inline]
    #[must_use]
    pub const fn skew_y(&self) -> Scalar {
        self.values[Self::SKEW_Y]
    }

    /// Concatenates this matrix with another (self * other).
    #[inline]
    #[must_use]
    pub fn concat(&self, other: &Self) -> Self {
        let a = &self.values;
        let b = &other.values;
        Self {
            values: [
                a[0] * b[0] + a[1] * b[3] + a[2] * b[6],
                a[0] * b[1] + a[1] * b[4] + a[2] * b[7],
                a[0] * b[2] + a[1] * b[5] + a[2] * b[8],
                a[3] * b[0] + a[4] * b[3] + a[5] * b[6],
                a[3] * b[1] + a[4] * b[4] + a[5] * b[7],
                a[3] * b[2] + a[4] * b[5] + a[5] * b[8],
                a[6] * b[0] + a[7] * b[3] + a[8] * b[6],
                a[6] * b[1] + a[7] * b[4] + a[8] * b[7],
                a[6] * b[2] + a[7] * b[5] + a[8] * b[8],
            ],
        }
    }

    /// Transforms a point by this matrix.
    ///
    /// For perspective transformations (when the bottom row is not [0, 0, 1]),
    /// the result is the projected point. If the perspective division would
    /// produce w == 0, returns (0, 0) to avoid producing NaN or infinity.
    #[inline]
    #[must_use]
    #[allow(
        clippy::float_cmp,
        reason = "exact comparison is intentional and matches Skia's exact SkScalar comparison"
    )]
    pub fn map_point(&self, point: Point) -> Point {
        let m = &self.values;
        let x = m[0] * point.x + m[1] * point.y + m[2];
        let y = m[3] * point.x + m[4] * point.y + m[5];

        // Handle perspective
        if m[6] != 0.0 || m[7] != 0.0 || m[8] != 1.0 {
            let w = m[6] * point.x + m[7] * point.y + m[8];
            if w == 0.0 {
                Point { x: 0.0, y: 0.0 }
            } else {
                let w_inv = 1.0 / w;
                Point {
                    x: x * w_inv,
                    y: y * w_inv,
                }
            }
        } else {
            Point { x, y }
        }
    }

    /// Maps `rect` and returns the bounds of the result, clipping it to the
    /// w > 0 side of the camera first under perspective, as
    /// `SkMatrix::mapRect` does (corners behind the camera would otherwise
    /// project to flipped positions). Without perspective this is
    /// [`map_rect`](Self::map_rect). Returns an empty rect when the whole
    /// rect is behind the camera.
    ///
    /// # Examples
    /// ```
    /// use skia_rs_core::{Matrix, Rect};
    /// let mut m = Matrix::translate(0.0, 100.0);
    /// m.values[Matrix::PERSP_0] = -0.01; // w <= 0 for x >= 100
    /// let r = m.map_rect_clipped(&Rect::new(0.0, 0.0, 200.0, 200.0));
    /// assert!(r.left >= 0.0 && r.right > 100.0);
    /// ```
    #[must_use]
    pub fn map_rect_clipped(&self, rect: &Rect) -> Rect {
        // SkPathPriv's kW0PlaneDistance.
        const W_MIN: Scalar = 1.0 / 16384.0;
        if !self.has_perspective() {
            return self.map_rect(rect);
        }
        let values = &self.values;
        let homogeneous = |px: Scalar, py: Scalar| {
            (
                values[Self::SCALE_X] * px + values[Self::SKEW_X] * py + values[Self::TRANS_X],
                values[Self::SKEW_Y] * px + values[Self::SCALE_Y] * py + values[Self::TRANS_Y],
                values[Self::PERSP_0] * px + values[Self::PERSP_1] * py + values[Self::PERSP_2],
            )
        };
        let corners = [
            homogeneous(rect.left, rect.top),
            homogeneous(rect.right, rect.top),
            homogeneous(rect.right, rect.bottom),
            homogeneous(rect.left, rect.bottom),
        ];
        // Sutherland-Hodgman against w >= W_MIN, in homogeneous coordinates
        // (where the projection is linear).
        let mut kept: [(Scalar, Scalar, Scalar); 8] = [(0.0, 0.0, 0.0); 8];
        let mut count = 0;
        for edge in 0..4 {
            let from = corners[edge];
            let to = corners[(edge + 1) % 4];
            let (from_in, to_in) = (from.2 >= W_MIN, to.2 >= W_MIN);
            if from_in {
                kept[count] = from;
                count += 1;
            }
            if from_in != to_in {
                let along = (W_MIN - from.2) / (to.2 - from.2);
                kept[count] = (
                    (to.0 - from.0) * along + from.0,
                    (to.1 - from.1) * along + from.1,
                    W_MIN,
                );
                count += 1;
            }
        }
        if count == 0 {
            return Rect::EMPTY;
        }
        let (mut min_x, mut min_y) = (Scalar::INFINITY, Scalar::INFINITY);
        let (mut max_x, mut max_y) = (Scalar::NEG_INFINITY, Scalar::NEG_INFINITY);
        for &(hx, hy, hw) in &kept[..count] {
            let (px, py) = (hx / hw, hy / hw);
            min_x = min_x.min(px);
            min_y = min_y.min(py);
            max_x = max_x.max(px);
            max_y = max_y.max(py);
        }
        Rect::new(min_x, min_y, max_x, max_y)
    }
    /// Transforms a rectangle by this matrix (returns bounding box of transformed corners).
    #[inline]
    #[must_use]
    pub fn map_rect(&self, rect: &Rect) -> Rect {
        let corners = [
            self.map_point(Point::new(rect.left, rect.top)),
            self.map_point(Point::new(rect.right, rect.top)),
            self.map_point(Point::new(rect.right, rect.bottom)),
            self.map_point(Point::new(rect.left, rect.bottom)),
        ];

        let mut min_x = corners[0].x;
        let mut min_y = corners[0].y;
        let mut max_x = corners[0].x;
        let mut max_y = corners[0].y;

        for p in &corners[1..] {
            min_x = min_x.min(p.x);
            min_y = min_y.min(p.y);
            max_x = max_x.max(p.x);
            max_y = max_y.max(p.y);
        }

        Rect::new(min_x, min_y, max_x, max_y)
    }

    /// Computes the determinant.
    #[inline]
    #[must_use]
    pub fn determinant(&self) -> Scalar {
        let m = &self.values;
        m[0] * (m[4] * m[8] - m[5] * m[7]) - m[1] * (m[3] * m[8] - m[5] * m[6])
            + m[2] * (m[3] * m[7] - m[4] * m[6])
    }

    /// Computes the inverse matrix, or None if singular.
    ///
    /// Matches Skia's `sk_inv_determinant` (`src/core/SkMatrix.cpp`): the
    /// determinant is computed in double precision and only rejected when it
    /// falls at or below `SK_ScalarNearlyZero` **cubed** (`(1/4096)³ ≈
    /// 1.45e-11`), since the determinant scales with the cube of the matrix
    /// members. The computed inverse is additionally rejected if any element is
    /// non-finite (`SkMatrix::invert` checks `inv.isFinite()`).
    #[must_use]
    #[allow(
        clippy::cast_possible_truncation,
        reason = "deliberate f64→f32 narrowing that mirrors Skia's determinant precision handling"
    )]
    pub fn invert(&self) -> Option<Self> {
        // SK_ScalarNearlyZero == 1/4096; the tolerance is that value cubed.
        const NEARLY_ZERO: f64 = 1.0 / 4096.0;
        const THRESHOLD: f64 = NEARLY_ZERO * NEARLY_ZERO * NEARLY_ZERO;
        let m = &self.values;

        // Skia's `invertNonIdentity` inverts scale+translate matrices directly
        // and only fails when a scale is zero (or the result is non-finite);
        // the determinant tolerance below does not apply to them.
        if self.is_scale_translate() {
            let (sx, sy) = (m[Self::SCALE_X], m[Self::SCALE_Y]);
            if sx == 0.0 || sy == 0.0 {
                return None;
            }
            let (inv_x, inv_y) = (1.0 / sx, 1.0 / sy);
            let inv = Self {
                values: [
                    inv_x,
                    0.0,
                    -m[Self::TRANS_X] * inv_x,
                    0.0,
                    inv_y,
                    -m[Self::TRANS_Y] * inv_y,
                    0.0,
                    0.0,
                    1.0,
                ],
            };
            return if inv.values.iter().all(|v| v.is_finite()) {
                Some(inv)
            } else {
                None
            };
        }

        // Compute the determinant in f64 to match Skia's precision.
        let det = f64::from(m[0])
            * (f64::from(m[4]) * f64::from(m[8]) - f64::from(m[5]) * f64::from(m[7]))
            - f64::from(m[1])
                * (f64::from(m[3]) * f64::from(m[8]) - f64::from(m[5]) * f64::from(m[6]))
            + f64::from(m[2])
                * (f64::from(m[3]) * f64::from(m[7]) - f64::from(m[4]) * f64::from(m[6]));

        // Skia compares the f32-narrowed determinant against the tolerance.
        if f64::from((det as f32).abs()) <= THRESHOLD {
            return None;
        }

        let inv_det = (1.0 / det) as Scalar;

        let mut inv = Self {
            values: [
                (m[4] * m[8] - m[5] * m[7]) * inv_det,
                (m[2] * m[7] - m[1] * m[8]) * inv_det,
                (m[1] * m[5] - m[2] * m[4]) * inv_det,
                (m[5] * m[6] - m[3] * m[8]) * inv_det,
                (m[0] * m[8] - m[2] * m[6]) * inv_det,
                (m[2] * m[3] - m[0] * m[5]) * inv_det,
                (m[3] * m[7] - m[4] * m[6]) * inv_det,
                (m[1] * m[6] - m[0] * m[7]) * inv_det,
                (m[0] * m[4] - m[1] * m[3]) * inv_det,
            ],
        };
        // The inverse of an affine matrix is affine. Like SkMatrix's
        // ComputeInv, write its bottom row exactly instead of from rounded
        // products, which can leave 0.99999994 there and make the inverse
        // read as perspective.
        if !self.has_perspective() {
            inv.values[Self::PERSP_0] = 0.0;
            inv.values[Self::PERSP_1] = 0.0;
            inv.values[Self::PERSP_2] = 1.0;
        }

        // Reject a non-finite inverse, matching SkMatrix::invert's isFinite check.
        if inv.values.iter().all(|v| v.is_finite()) {
            Some(inv)
        } else {
            None
        }
    }
}

#[cfg(test)]
mod tests {
    #![allow(
        clippy::float_cmp,
        reason = "tests assert exact expected f32 results; exact equality is intentional here"
    )]
    use super::*;

    #[test]
    fn test_matrix_max_scale() {
        let close = |a: Option<Scalar>, b: Scalar| (a.unwrap() - b).abs() < 1e-5;
        assert!(close(Matrix::IDENTITY.max_scale(), 1.0));
        assert!(close(Matrix::scale(100.0, 1.0).max_scale(), 100.0));
        assert!(close(Matrix::scale(-3.0, 2.0).max_scale(), 3.0));
        assert!(close(
            Matrix::rotate(0.8)
                .concat(&Matrix::scale(4.0, 2.0))
                .max_scale(),
            4.0
        ));
        // A shear [[1, 1], [0, 1]] stretches by the golden ratio.
        assert!(close(
            Matrix::skew(1.0, 0.0).max_scale(),
            f32::midpoint(1.0, 5.0_f32.sqrt())
        ));
        let mut persp = Matrix::IDENTITY;
        persp.values[Matrix::PERSP_1] = 0.01;
        assert_eq!(persp.max_scale(), None);
    }

    #[test]
    fn test_matrix_is_similarity() {
        // Similarities: translate, uniform scale, mirror, rotation, and
        // combinations of them.
        assert!(Matrix::IDENTITY.is_similarity());
        assert!(Matrix::translate(5.0, -3.0).is_similarity());
        assert!(Matrix::scale(3.0, 3.0).is_similarity());
        assert!(Matrix::scale(-2.0, 2.0).is_similarity());
        assert!(Matrix::rotate(0.7).is_similarity());
        assert!(
            Matrix::rotate(1.1)
                .concat(&Matrix::scale(2.5, 2.5))
                .concat(&Matrix::translate(4.0, 1.0))
                .is_similarity()
        );
        assert!(
            Matrix::rotate(0.4)
                .concat(&Matrix::scale(-1.5, 1.5))
                .is_similarity()
        );

        // Not similarities: non-uniform scale, skew, perspective, degenerate.
        assert!(!Matrix::scale(4.0, 1.0).is_similarity());
        assert!(!Matrix::skew(0.3, 0.0).is_similarity());
        assert!(
            !Matrix::rotate(0.5)
                .concat(&Matrix::scale(2.0, 1.0))
                .is_similarity()
        );
        assert!(!Matrix::scale(0.0, 0.0).is_similarity());
        let mut persp = Matrix::IDENTITY;
        persp.values[Matrix::PERSP_0] = 0.001;
        assert!(persp.has_perspective());
        assert!(!persp.is_similarity());
        assert!(!Matrix::rotate(0.3).has_perspective());
    }

    #[test]
    fn test_point_operations() {
        let p1 = Point::new(3.0, 4.0);
        assert!((p1.length() - 5.0).abs() < 1e-6);

        let p2 = Point::new(1.0, 2.0);
        assert!((p1.dot(&p2) - 11.0).abs() < 1e-6);
    }

    #[test]
    fn test_rect_intersection() {
        let r1 = Rect::new(0.0, 0.0, 10.0, 10.0);
        let r2 = Rect::new(5.0, 5.0, 15.0, 15.0);
        let intersection = r1.intersect(&r2).unwrap();
        assert_eq!(intersection, Rect::new(5.0, 5.0, 10.0, 10.0));
    }

    #[test]
    fn test_matrix_identity() {
        let m = Matrix::identity();
        let p = Point::new(5.0, 7.0);
        let result = m.map_point(p);
        assert_eq!(result, p);
    }

    #[test]
    fn test_matrix_translate() {
        let m = Matrix::translate(10.0, 20.0);
        let p = Point::new(5.0, 7.0);
        let result = m.map_point(p);
        assert_eq!(result, Point::new(15.0, 27.0));
    }

    #[test]
    fn test_matrix_inverse() {
        let m = Matrix::translate(10.0, 20.0);
        let inv = m.invert().unwrap();
        let result = m.concat(&inv);
        assert!((result.values[0] - 1.0).abs() < 1e-6);
        assert!((result.values[4] - 1.0).abs() < 1e-6);
    }

    #[test]
    fn test_matrix_map_point_perspective_zero_w() {
        // Matrix that produces w=0 for the origin point.
        // perspective row: w = x + y + 0 = 0 at (0, 0).
        let matrix = Matrix {
            values: [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0, 1.0, 0.0],
        };
        let point = matrix.map_point(Point::new(0.0, 0.0));
        // Should return (0, 0) instead of NaN/inf
        assert!(point.x.is_finite(), "x should be finite, got {}", point.x);
        assert!(point.y.is_finite(), "y should be finite, got {}", point.y);
        assert_eq!(point.x, 0.0);
        assert_eq!(point.y, 0.0);
    }

    #[test]
    fn test_matrix_skew_raw_factors() {
        // Skew with kx=0.5, ky=0.0 should produce a matrix where
        // a point (0, 1) maps to (0.5, 1) - x is shifted by 0.5*y
        let matrix = Matrix::skew(0.5, 0.0);
        let point = matrix.map_point(Point::new(0.0, 1.0));
        assert!(
            (point.x - 0.5).abs() < 1e-6,
            "Expected x=0.5, got {}",
            point.x
        );
        assert!(
            (point.y - 1.0).abs() < 1e-6,
            "Expected y=1.0, got {}",
            point.y
        );

        // Skew matrix values should match: [1, 0.5, 0, 0, 1, 0, 0, 0, 1]
        let m = matrix.values;
        assert_eq!(m[0], 1.0);
        assert!((m[1] - 0.5).abs() < 1e-6);
        assert_eq!(m[2], 0.0);
        assert_eq!(m[3], 0.0);
        assert_eq!(m[4], 1.0);
        assert_eq!(m[5], 0.0);
    }

    #[test]
    fn test_matrix_map_point_perspective_normal() {
        // Verify normal perspective division still works.
        // w = 2 for all points (persp_2 = 2, persp_0/1 = 0).
        let matrix = Matrix {
            values: [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 2.0],
        };
        let point = matrix.map_point(Point::new(4.0, 6.0));
        // x/w = 4/2 = 2, y/w = 6/2 = 3
        assert_eq!(point.x, 2.0);
        assert_eq!(point.y, 3.0);
    }

    #[test]
    fn test_rrect_from_rect_radii_normalizes_like_set_rect_radii() {
        let rect = Rect::new(0.0, 0.0, 10.0, 10.0);
        // Overlapping radii scale by 10 / 16.
        let rr = RRect::from_rect_radii(rect, [Point::new(8.0, 8.0); 4]);
        assert_eq!(rr.radii, [Point::new(5.0, 5.0); 4]);
        // A half-zero corner is square; the others keep their radii.
        let rr = RRect::from_rect_radii(
            rect,
            [
                Point::new(0.0, 5.0),
                Point::new(2.0, 2.0),
                Point::new(2.0, 2.0),
                Point::new(2.0, 2.0),
            ],
        );
        assert_eq!(rr.radii[0], Point::zero());
        assert_eq!(rr.radii[1], Point::new(2.0, 2.0));
        // Non-finite radii give a plain rect.
        let rr = RRect::from_rect_radii(rect, [Point::new(f32::NAN, 1.0); 4]);
        assert_eq!(rr.radii, [Point::zero(); 4]);
    }

    #[test]
    fn test_rrect_from_rect_xy_clamps_radii() {
        let rect = Rect::new(0.0, 0.0, 100.0, 50.0);

        // Radii larger than half-dimensions should be clamped
        let rounded = RRect::from_rect_xy(rect, 60.0, 30.0);
        assert_eq!(rounded.radii[0].x, 50.0, "rx should clamp to width/2 = 50");
        assert_eq!(rounded.radii[0].y, 25.0, "ry should clamp to height/2 = 25");
    }

    #[test]
    fn test_rrect_from_rect_xy_negative_radii_clamped_to_zero() {
        let rect = Rect::new(0.0, 0.0, 100.0, 50.0);

        let rounded = RRect::from_rect_xy(rect, -5.0, -10.0);
        assert_eq!(rounded.radii[0].x, 0.0);
        assert_eq!(rounded.radii[0].y, 0.0);
    }

    #[test]
    fn test_rrect_from_rect_xy_normal_radii_unchanged() {
        let rect = Rect::new(0.0, 0.0, 100.0, 50.0);

        let rounded = RRect::from_rect_xy(rect, 10.0, 5.0);
        assert_eq!(rounded.radii[0].x, 10.0);
        assert_eq!(rounded.radii[0].y, 5.0);
    }

    #[test]
    fn test_matrix_invert_uses_skia_threshold() {
        // Skia rejects only when |det| <= (1/4096)^3 ≈ 1.45e-11. A det of 1e-6
        // is far above that, so this matrix must invert (the old f32 threshold
        // of EPSILON*256 wrongly rejected it).
        let small = Matrix {
            values: [
                1e-3, 0.0, 0.0, 0.0, 1e-3, 0.0, // det = 1e-6
                0.0, 0.0, 1.0,
            ],
        };
        let inv = small.invert().expect("det 1e-6 is above Skia's threshold");
        assert!((inv.values[0] - 1000.0).abs() < 1.0);

        // A determinant below the cubed nearly-zero constant is singular for
        // a general (skewed) matrix.
        let singular = Matrix {
            values: [
                1e-5, 1e-9, 0.0, 1e-9, 1e-7, 0.0, // det ≈ 1e-12 < 1.45e-11
                0.0, 0.0, 1.0,
            ],
        };
        assert!(
            singular.invert().is_none(),
            "det 1e-12 is below Skia's (1/4096)^3 threshold"
        );

        // Skia inverts scale+translate matrices directly, bypassing the
        // determinant tolerance: only a zero scale is singular.
        let tiny_scale = Matrix {
            values: [1e-6, 0.0, 3.0, 0.0, 1e-6, -2.0, 0.0, 0.0, 1.0],
        };
        let inv = tiny_scale
            .invert()
            .expect("scale+translate inverts unless a scale is zero");
        assert!((inv.values[0] - 1e6).abs() < 1.0);
        assert!((inv.values[2] + 3e6).abs() < 10.0);
        assert!((inv.values[5] - 2e6).abs() < 10.0);
        let zero_scale = Matrix {
            values: [0.0, 0.0, 3.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
        };
        assert!(zero_scale.invert().is_none());
    }

    #[test]
    fn test_irect_intersect_rejects_span_wider_than_i32() {
        // Both operands span more than i32::MAX, and so does their overlap:
        // `intersect` must not hand back a rect `is_empty()` rejects.
        let a = IRect::new(i32::MIN, 0, i32::MAX, 10);
        let b = IRect::new(i32::MIN + 1, 0, i32::MAX - 1, 10);
        assert_eq!(a.intersect(&b), None);
        // A wide operand clipped by a normal rect still intersects.
        let c = IRect::new(0, 0, 10, 10);
        assert_eq!(a.intersect(&c), Some(c));
        assert_eq!(
            c.intersect(&IRect::new(5, 5, 20, 20)),
            Some(IRect::new(5, 5, 10, 10))
        );
        assert_eq!(c.intersect(&IRect::new(10, 0, 20, 10)), None);
    }

    #[test]
    fn test_rect_intersects_is_false_for_empty_rects() {
        let big = Rect::new(0.0, 0.0, 10.0, 10.0);
        // An empty rect inside another does not intersect it (SkRect::intersects).
        assert!(!big.intersects(&Rect::new(5.0, 5.0, 5.0, 5.0)));
        assert!(!Rect::new(5.0, 5.0, 5.0, 5.0).intersects(&big));
        assert!(!big.intersects(&Rect::new(5.0, 2.0, 5.0, 8.0)));
        assert!(big.intersects(&Rect::new(5.0, 5.0, 15.0, 15.0)));
        assert!(!big.intersects(&Rect::new(10.0, 0.0, 20.0, 10.0)));
    }

    #[test]
    fn test_irect_huge_span_is_empty_and_does_not_overflow() {
        // Span exceeds i32: width wraps, and the rect reports empty (SkIRect::isEmpty).
        let r = IRect::new(-2_147_483_520, 0, 2_147_483_520, 10);
        assert!(r.is_empty());
        let _ = r.width();
        // Offsets and insets saturate instead of overflowing.
        let o = IRect::new(0, 0, 10, 10).offset(i32::MAX, i32::MAX);
        assert_eq!(o.right, i32::MAX);
        let i = IRect::new(i32::MIN, i32::MIN, i32::MAX, i32::MAX).inset(-1, -1);
        assert_eq!(i.left, i32::MIN);
        assert_eq!(IPoint::new(i32::MIN, 1).negate(), IPoint::new(i32::MIN, -1));
        assert_eq!(IPoint::new(i32::MAX, 0).offset(1, 0).x, i32::MAX);

        // Well above threshold - should invert successfully.
        let invertible = Matrix {
            values: [
                0.1, 0.0, 0.0, 0.0, 0.1, 0.0, // det = 0.01
                0.0, 0.0, 1.0,
            ],
        };
        assert!(
            invertible.invert().is_some(),
            "Matrix with determinant 0.01 should be invertible"
        );
    }

    // --- Conformance regression tests (Task 1) ---

    #[test]
    fn test_rect_is_empty_nan() {
        // A rect with a NaN coordinate must report empty (Skia SkRect::isEmpty).
        let nan_rect = Rect::new(0.0, 0.0, Scalar::NAN, 10.0);
        assert!(nan_rect.is_empty(), "NaN rect must be empty");
        // ...and must not survive a union with a real rect.
        let real = Rect::new(1.0, 1.0, 5.0, 5.0);
        assert_eq!(nan_rect.union(&real), real);
        assert_eq!(real.union(&nan_rect), real);
        // Ordinary non-empty and empty rects still behave.
        assert!(!Rect::new(0.0, 0.0, 2.0, 2.0).is_empty());
        assert!(Rect::new(2.0, 0.0, 2.0, 2.0).is_empty());
    }

    #[test]
    fn test_rect_contains_rect_empty() {
        let outer = Rect::new(0.0, 0.0, 10.0, 10.0);
        // An empty inner rect is never contained.
        let empty_inner = Rect::new(5.0, 5.0, 5.0, 5.0);
        assert!(!outer.contains_rect(&empty_inner));
        // An empty outer rect contains nothing.
        let empty_outer = Rect::new(5.0, 5.0, 5.0, 5.0);
        assert!(!empty_outer.contains_rect(&Rect::new(5.0, 5.0, 6.0, 6.0)));
        // Genuine containment still works.
        assert!(outer.contains_rect(&Rect::new(1.0, 1.0, 9.0, 9.0)));
    }

    #[test]
    fn test_matrix_invert_of_affine_stays_affine() {
        for i in 1..1000_u16 {
            let a = 0.013 * Scalar::from(i);
            let m = Matrix::rotate(a)
                .concat(&Matrix::scale(1.0 + a, 0.7))
                .concat(&Matrix::translate(3.0, 4.0));
            let inv = m.invert().expect("invertible");
            assert!(!inv.has_perspective(), "i = {i}: {:?}", inv.values);
        }
        let inv = Matrix::rotate(0.013)
            .concat(&Matrix::scale(2.0, 2.0))
            .invert()
            .unwrap();
        assert!(inv.is_similarity());
        assert!(inv.max_scale().is_some());
    }

    #[test]
    fn test_matrix_invert_small_scale() {
        // scale(0.005, 0.005) has determinant 2.5e-5, far above (1/4096)^3.
        let m = Matrix::scale(0.005, 0.005);
        let inv = m.invert().expect("small-scale matrix must invert");
        // Inverse of a 0.005 scale is a 200x scale.
        assert!((inv.values[0] - 200.0).abs() < 1e-2);
        assert!((inv.values[4] - 200.0).abs() < 1e-2);
    }

    #[test]
    fn test_matrix_invert_singular() {
        // A truly singular matrix (zero scale) must not invert.
        let m = Matrix::scale(0.0, 0.0);
        assert!(m.invert().is_none());
    }

    #[test]
    fn test_rect_round_saturates_nan_and_range() {
        // NaN saturates to the max s32-in-float rather than becoming 0.
        let r = Rect::new(Scalar::NAN, 0.5, 2.5, 3.5);
        let ir = r.round();
        assert_eq!(ir.left, 2_147_483_520);
        // 0.5 rounds toward +inf -> 1; 2.5 -> 3; 3.5 -> 4.
        assert_eq!(ir.top, 1);
        assert_eq!(ir.right, 3);
        assert_eq!(ir.bottom, 4);
        // Out-of-range positive saturates.
        let big = Rect::new(0.0, 0.0, 1e30, 1e30);
        assert_eq!(big.round().right, 2_147_483_520);
    }

    #[test]
    fn test_size_to_isize_round_saturates() {
        assert_eq!(Size::new(2.5, 3.5).to_isize_round(), ISize::new(3, 4));
        assert_eq!(
            Size::new(Scalar::NAN, 1.0).to_isize_round().width,
            2_147_483_520
        );
    }

    #[test]
    fn test_irect_from_xywh_saturates() {
        // x + width overflows i32; must saturate, not wrap/panic.
        let r = IRect::from_xywh(i32::MAX - 1, 0, 100, 10);
        assert_eq!(r.right, i32::MAX);
        assert_eq!(r.bottom, 10);
    }

    #[test]
    fn test_rrect_from_rect_xy_inverted_rect() {
        // Inverted rect must be sorted instead of panicking on clamp(max<min).
        let inverted = Rect::new(10.0, 10.0, 0.0, 0.0);
        let rr = RRect::from_rect_xy(inverted, 2.0, 2.0);
        assert_eq!(*rr.rect(), Rect::new(0.0, 0.0, 10.0, 10.0));
        assert_eq!(rr.radius(Corner::TopLeft), Point::new(2.0, 2.0));
    }

    #[test]
    fn test_rrect_from_rect_xy_oversized_radii_preserve_aspect() {
        // rect 40 wide, 20 tall; radii 30x30 don't fit. Scale factor =
        // min(40/60, 20/60) = 1/3, so both radii scale to 10, preserving aspect.
        let rect = Rect::new(0.0, 0.0, 40.0, 20.0);
        let rr = RRect::from_rect_xy(rect, 30.0, 30.0);
        let r = rr.radius(Corner::TopLeft);
        assert!((r.x - 10.0).abs() < 1e-4, "x radius {} != 10", r.x);
        assert!((r.y - 10.0).abs() < 1e-4, "y radius {} != 10", r.y);
    }

    #[test]
    fn test_rrect_from_oval_sorts_inverted_rect() {
        // An inverted oval rect must sort and still produce a proper oval,
        // not a square-cornered rect.
        let inverted = Rect::new(20.0, 10.0, 0.0, 0.0);
        let rr = RRect::from_oval(inverted);
        assert_eq!(*rr.rect(), Rect::new(0.0, 0.0, 20.0, 10.0));
        assert_eq!(rr.radius(Corner::TopLeft), Point::new(10.0, 5.0));
        assert!(rr.is_oval());
    }

    #[test]
    fn test_rrect_from_rect_xy_zero_radius_makes_square() {
        // If either radius <= 0, both corners become square.
        let rect = Rect::new(0.0, 0.0, 40.0, 20.0);
        let rr = RRect::from_rect_xy(rect, 5.0, 0.0);
        assert!(rr.is_rect(), "one zero radius must yield square corners");
    }
}

#[cfg(all(test, feature = "serde"))]
mod serde_tests {
    use super::*;

    #[test]
    fn geometry_round_trips_through_serde() {
        let rect = Rect::new(1.0, 2.5, 30.0, 40.25);
        let json = serde_json::to_string(&rect).unwrap();
        assert_eq!(serde_json::from_str::<Rect>(&json).unwrap(), rect);

        let m = Matrix::translate(3.0, 4.0).concat(&Matrix::scale(2.0, 0.5));
        let json = serde_json::to_string(&m).unwrap();
        assert_eq!(serde_json::from_str::<Matrix>(&json).unwrap(), m);

        let info =
            crate::ImageInfo::new_srgb(4, 3, crate::ColorType::Rgba8888, crate::AlphaType::Premul)
                .unwrap();
        let json = serde_json::to_string(&info).unwrap();
        assert_eq!(
            serde_json::from_str::<crate::ImageInfo>(&json).unwrap(),
            info
        );

        // An unsorted rect is sorted by from_rect (SkRRect::setRect), so it
        // round-trips.
        let unsorted = RRect::from_rect(Rect::new(10.0, 10.0, 0.0, 0.0));
        let json = serde_json::to_string(&unsorted).unwrap();
        assert_eq!(serde_json::from_str::<RRect>(&json).unwrap(), unsorted);

        // RRects validate like SkRRect::readFromMemory.
        let rr = RRect {
            rect: Rect::new(0.0, 0.0, 10.0, 10.0),
            radii: [Point::new(2.0, 3.0); 4],
        };
        let json = serde_json::to_string(&rr).unwrap();
        assert_eq!(serde_json::from_str::<RRect>(&json).unwrap(), rr);
        let bad_rr = RRect {
            radii: [Point::new(-5.0, 50.0); 4],
            ..rr
        };
        let bad = serde_json::to_string(&bad_rr).unwrap();
        assert!(serde_json::from_str::<RRect>(&bad).is_err());
        // ... and normalize like setRectRadii: overlapping radii scale down.
        let overlapping = RRect {
            radii: [Point::new(8.0, 8.0); 4],
            ..rr
        };
        let json = serde_json::to_string(&overlapping).unwrap();
        let back = serde_json::from_str::<RRect>(&json).unwrap();
        assert_eq!(back.radii, [Point::new(5.0, 5.0); 4]);

        // Deserializing validates like ImageInfo::new: no negative sizes.
        let json = serde_json::to_string(&info).unwrap();
        let bad = json.replacen("\"width\":4", "\"width\":-1", 1);
        assert_ne!(bad, json);
        assert!(serde_json::from_str::<crate::ImageInfo>(&bad).is_err());
        // ... nor sizes whose byte count would overflow.
        let huge = json
            .replacen("\"width\":4", "\"width\":2147483647", 1)
            .replacen("\"height\":3", "\"height\":2147483647", 1);
        assert!(serde_json::from_str::<crate::ImageInfo>(&huge).is_err());
    }
}
