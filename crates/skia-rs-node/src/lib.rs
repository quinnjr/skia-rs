//! Node.js bindings for skia-rs.
//!
//! This crate provides Node.js bindings using napi-rs.
//!
//! # Installation
//!
//! ```bash
//! pnpm add @skia-rs/node
//! # or build from source:
//! pnpm build
//! ```
//!
//! # Example
//!
//! ```javascript
//! const skia = require('@skia-rs/node');
//!
//! // Create a surface
//! const surface = new skia.Surface(800, 600);
//!
//! // Create a paint
//! const paint = new skia.Paint();
//! paint.setColor(0xFFFF0000); // Red
//! paint.setAntiAlias(true);
//!
//! // Draw
//! surface.clear(0xFFFFFFFF); // White
//! surface.drawCircle(400, 300, 100, paint);
//!
//! // Get pixel data
//! const pixels = surface.getPixels(); // Buffer
//! ```

#![deny(clippy::all)]

use napi::bindgen_prelude::*;
use napi_derive::napi;
use std::ops::Deref;
use std::ptr::NonNull;

use skia_rs_canvas::Surface as RsSurface;
use skia_rs_core::cast::f32_to_u8_sat;
use skia_rs_core::{Color, Matrix as RsMatrix, Point as RsPoint, Rect as RsRect};
use skia_rs_paint::{Paint as RsPaint, Style as RsStyle};
use skia_rs_path::{Path as RsPath, PathBuilder as RsPathBuilder};

/// Narrow a JS `f64` argument (all JS numbers are `f64`) to Skia's `f32`
/// scalar type at the napi FFI boundary.
///
/// There is no lossless `f64` -> `f32` conversion in std, and every geometry
/// entry point in this crate narrows in exactly this way, so the cast is
/// centralized here instead of being repeated (and re-justified) at each
/// call site.
#[inline]
#[must_use]
const fn to_f32(x: f64) -> f32 {
    #[allow(
        clippy::cast_possible_truncation,
        reason = "f64 (JS number) -> f32 (Skia scalar) narrowing is inherent to the napi <-> Skia boundary; no lossless std conversion exists"
    )]
    {
        x as f32
    }
}

/// Widen a Skia `f32` scalar to the `f64` JS number type returned across the
/// napi FFI boundary.
///
/// This is a lossless widening, but `From<f32> for f64` is not yet
/// const-stable, so the equivalent `as` cast (also lossless here) is
/// centralized in this helper instead of `f64::from`, so callers that need a
/// `const fn` keep compiling.
#[inline]
#[must_use]
const fn to_f64(x: f32) -> f64 {
    #[allow(
        clippy::cast_lossless,
        reason = "f32 -> f64 widening is lossless; `f64::from` is not yet const-stable, so this helper centralizes the equivalent `as` cast"
    )]
    {
        x as f64
    }
}

/// Largest raster surface, in bytes, this binding will allocate.
///
/// Same bound as Skia's `SkSurfaceValidateRasterInfo` (`kMaxTotalSize =
/// SK_MaxS32`). Requests above it are rejected with a JS error up front
/// instead of reaching the allocator, where a failed multi-gigabyte
/// allocation aborts the whole Node process.
const MAX_SURFACE_BYTES: u64 = 0x7FFF_FFFF;

/// Validate JS-supplied dimensions for an RGBA8888 raster surface.
///
/// Returns the dimensions unchanged, or `None` if either is not positive or
/// `width * height * 4` (computed in `u64`, so it cannot wrap) exceeds
/// [`MAX_SURFACE_BYTES`].
fn checked_surface_dimensions(width: i32, height: i32) -> Option<(i32, i32)> {
    let w = u64::try_from(width).ok().filter(|&w| w > 0)?;
    let h = u64::try_from(height).ok().filter(|&h| h > 0)?;
    let bytes = w.checked_mul(h)?.checked_mul(4)?;
    (bytes <= MAX_SURFACE_BYTES).then_some((width, height))
}

/// Map the JS style code (0=fill, 1=stroke, 2=stroke-and-fill) to a
/// [`RsStyle`], or `None` for any other value.
const fn style_from_code(style: u32) -> Option<RsStyle> {
    match style {
        0 => Some(RsStyle::Fill),
        1 => Some(RsStyle::Stroke),
        2 => Some(RsStyle::StrokeAndFill),
        _ => None,
    }
}

// =============================================================================
// Class checks
// =============================================================================
//
// `napi_unwrap` returns the native pointer of *any* object wrapped by a
// native addon, and napi-derive turns it into a `&T` without checking that
// the object is a `T`. A `Point` passed where a `Paint` is expected, or a
// `Rect` getter called on a `Point` (V8 checks the receiver of methods, but
// not of accessors; `Object.setPrototypeOf` defeats `instanceof`), would
// read one class's fields from another class's allocation.
//
// Every class is therefore a `Native` header of the same layout: a tag
// naming the class, then a pointer to its data. A `&Rect` formed from a
// `Point` still points at a valid header, and the data is only reached
// after the tag has been checked ([`NativeClass::data`]). Class arguments
// are taken as [`Instance`], which checks the tag before forming any
// reference.

/// The tag at the start of every object of this binding.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[repr(transparent)]
pub struct ClassTag(u64);

/// The layout of every class: a tag, then the class's boxed data.
///
/// Any two `Native<_>` have the same size, alignment and field layout, and
/// every bit pattern napi-derive can find there is valid for any of them
/// (a `u64` and a non-null raw pointer), so viewing one class's header as
/// another's is sound as long as the pointer is not followed.
#[repr(C)]
pub struct Native<D> {
    tag: ClassTag,
    data: NonNull<D>,
}

impl<D> Native<D> {
    fn new(tag: ClassTag, data: D) -> Self {
        Self {
            tag,
            data: NonNull::from(Box::leak(Box::new(data))),
        }
    }
}

impl<D> Drop for Native<D> {
    fn drop(&mut self) {
        // SAFETY: `data` came from `Box::leak` in `new` and is freed only
        // here. napi runs an object's finalizer with its own type, so the
        // header is never dropped as another class's.
        drop(unsafe { Box::from_raw(self.data.as_ptr()) });
    }
}

/// A class (`#[napi] struct`) of this binding.
///
/// # Safety
///
/// Implementors must be `#[repr(transparent)]` over a `Native<Self::Data>`
/// created with [`Self::TAG`], and `TAG` must differ between implementors.
pub unsafe trait NativeClass: Sized + 'static {
    /// The class's data.
    type Data: 'static;
    /// This class's tag.
    const TAG: ClassTag;
    /// The JavaScript class name, for error messages.
    const NAME: &'static str;

    /// The header.
    fn native(&self) -> &Native<Self::Data>;

    /// The class's data, after checking that `self` really is a `Self`.
    ///
    /// # Errors
    ///
    /// An `InvalidArg` error (thrown in JS) when `self` is an object of
    /// another class.
    fn data(&self) -> Result<&Self::Data> {
        let native = self.native();
        if native.tag != Self::TAG {
            return Err(wrong_class(Self::NAME));
        }
        // SAFETY: the tag says this is a `Self`, whose `data` points at a
        // live `Self::Data` owned by the header.
        Ok(unsafe { native.data.as_ref() })
    }

    /// [`Self::data`], mutably.
    ///
    /// # Errors
    ///
    /// As [`Self::data`].
    fn data_mut(&mut self) -> Result<&mut Self::Data> {
        self.data()?;
        // A copy of the owning pointer (not one derived from the shared
        // reference `data` returned), so it may be written through.
        let mut data = self.native().data;
        // SAFETY: as in `data`; `&mut self` is the only access to the
        // header, and through it to the data it owns.
        Ok(unsafe { data.as_mut() })
    }
}

/// The error for an object that is not an instance of `expected`.
fn wrong_class(expected: &str) -> Error {
    Error::new(Status::InvalidArg, format!("Expected a {expected} object"))
}

/// A class argument, checked to be an instance of `T` before it is read.
///
/// Dereferences to the class's data.
pub struct Instance<T: NativeClass>(&'static T::Data);

impl<T: NativeClass> Clone for Instance<T> {
    fn clone(&self) -> Self {
        *self
    }
}

impl<T: NativeClass> Copy for Instance<T> {}

impl<T: NativeClass> Deref for Instance<T> {
    type Target = T::Data;

    fn deref(&self) -> &T::Data {
        self.0
    }
}

impl<T: NativeClass> TypeName for Instance<T> {
    fn type_name() -> &'static str {
        T::NAME
    }

    fn value_type() -> ValueType {
        ValueType::Object
    }
}

impl<T: NativeClass> FromNapiValue for Instance<T> {
    unsafe fn from_napi_value(env: sys::napi_env, napi_val: sys::napi_value) -> Result<Self> {
        let mut wrapped: *mut std::ffi::c_void = std::ptr::null_mut();
        // SAFETY: `env` and `napi_val` come from napi for this call.
        let status = unsafe { sys::napi_unwrap(env, napi_val, &raw mut wrapped) };
        if status != sys::Status::napi_ok || wrapped.is_null() {
            return Err(wrong_class(T::NAME));
        }
        // SAFETY: this binding wraps only `Native` headers, all of the
        // same layout, so the tag can be read before the class is known.
        // (Objects wrapped by another addon are as far outside this check
        // as they are outside napi-derive's own `&T` arguments.)
        let tag = unsafe { wrapped.cast::<ClassTag>().read() };
        if tag != T::TAG {
            return Err(wrong_class(T::NAME));
        }
        // SAFETY: the tag says `wrapped` is a `T`; the JS object (and with
        // it the data) outlives this call, whose argument it is.
        let instance = unsafe { &*wrapped.cast::<T>() };
        Ok(Self(unsafe { instance.native().data.as_ref() }))
    }
}

/// Declare a class: a `#[napi]` struct over a [`Native`] header for
/// `$data`, and its [`NativeClass`] implementation.
macro_rules! native_class {
    ($(#[$attr:meta])* $ty:ident($data:ty), $tag:expr) => {
        $(#[$attr])*
        #[napi]
        #[repr(transparent)]
        pub struct $ty(Native<$data>);

        // SAFETY: `#[repr(transparent)]` over `Native<$data>`, created only
        // by `from_data` with `TAG`; tags are unique
        // (`class_tags_are_unique`).
        unsafe impl NativeClass for $ty {
            type Data = $data;
            const TAG: ClassTag = ClassTag($tag);
            const NAME: &'static str = stringify!($ty);

            fn native(&self) -> &Native<$data> {
                &self.0
            }
        }

        impl $ty {
            fn from_data(data: $data) -> Self {
                Self(Native::new(<Self as NativeClass>::TAG, data))
            }
        }
    };
}

// =============================================================================
// Point
// =============================================================================

/// The data of a [`Point`].
pub struct PointData {
    x: f64,
    y: f64,
}

// "skia-rs" followed by a class number.
native_class!(
    /// A 2D point with x and y coordinates.
    Point(PointData),
    0x736b_6961_2d72_7301
);

#[napi]
impl Point {
    /// Create a new point.
    #[napi(constructor)]
    #[must_use]
    pub fn new(x: f64, y: f64) -> Self {
        Self::from_data(PointData { x, y })
    }

    /// Get X coordinate.
    ///
    /// # Errors
    ///
    /// When called on an object of another class.
    #[napi(getter)]
    pub fn x(&self) -> Result<f64> {
        Ok(self.data()?.x)
    }

    /// Set X coordinate.
    ///
    /// # Errors
    ///
    /// When called on an object of another class.
    #[napi(setter)]
    pub fn set_x(&mut self, x: f64) -> Result<()> {
        self.data_mut()?.x = x;
        Ok(())
    }

    /// Get Y coordinate.
    ///
    /// # Errors
    ///
    /// When called on an object of another class.
    #[napi(getter)]
    pub fn y(&self) -> Result<f64> {
        Ok(self.data()?.y)
    }

    /// Set Y coordinate.
    ///
    /// # Errors
    ///
    /// When called on an object of another class.
    #[napi(setter)]
    pub fn set_y(&mut self, y: f64) -> Result<()> {
        self.data_mut()?.y = y;
        Ok(())
    }

    /// Calculate the length of the vector from origin.
    ///
    /// # Errors
    ///
    /// When called on an object of another class.
    #[napi]
    pub fn length(&self) -> Result<f64> {
        let p = self.data()?;
        Ok(p.x.hypot(p.y))
    }

    /// Normalize the point (unit vector).
    ///
    /// # Errors
    ///
    /// When called on an object of another class.
    #[napi]
    pub fn normalize(&self) -> Result<Self> {
        let p = self.data()?;
        let len = p.x.hypot(p.y);
        Ok(if len == 0.0 {
            Self::new(0.0, 0.0)
        } else {
            Self::new(p.x / len, p.y / len)
        })
    }

    /// Add two points.
    ///
    /// # Errors
    ///
    /// When called on, or passed, an object of another class.
    #[napi]
    #[allow(
        clippy::use_self,
        reason = "napi-derive's #[napi] macro cannot resolve `Self` in a generic parameter type in the expanded function signature; `Point` must be spelled out here"
    )]
    pub fn add(&self, other: Instance<Point>) -> Result<Self> {
        let p = self.data()?;
        Ok(Self::new(p.x + other.x, p.y + other.y))
    }

    /// Subtract two points.
    ///
    /// # Errors
    ///
    /// When called on, or passed, an object of another class.
    #[napi]
    #[allow(
        clippy::use_self,
        reason = "napi-derive's #[napi] macro cannot resolve `Self` in a generic parameter type in the expanded function signature; `Point` must be spelled out here"
    )]
    pub fn sub(&self, other: Instance<Point>) -> Result<Self> {
        let p = self.data()?;
        Ok(Self::new(p.x - other.x, p.y - other.y))
    }

    /// Multiply by scalar.
    ///
    /// # Errors
    ///
    /// When called on an object of another class.
    #[napi]
    pub fn mul(&self, scalar: f64) -> Result<Self> {
        let p = self.data()?;
        Ok(Self::new(p.x * scalar, p.y * scalar))
    }
}

// =============================================================================
// Rect
// =============================================================================

/// The data of a [`Rect`].
pub struct RectData {
    left: f64,
    top: f64,
    right: f64,
    bottom: f64,
}

native_class!(
    /// A rectangle defined by left, top, right, bottom edges.
    Rect(RectData),
    0x736b_6961_2d72_7302
);

#[napi]
impl Rect {
    /// Create a new rectangle from edges.
    #[napi(constructor)]
    #[must_use]
    pub fn new(left: f64, top: f64, right: f64, bottom: f64) -> Self {
        Self::from_data(RectData {
            left,
            top,
            right,
            bottom,
        })
    }

    /// Create a rectangle from position and size.
    #[napi(factory)]
    #[must_use]
    pub fn from_xywh(x: f64, y: f64, width: f64, height: f64) -> Self {
        Self::new(x, y, x + width, y + height)
    }

    /// Create a rectangle from size (at origin).
    #[napi(factory)]
    #[must_use]
    pub fn from_wh(width: f64, height: f64) -> Self {
        Self::new(0.0, 0.0, width, height)
    }

    /// The left edge.
    ///
    /// # Errors
    ///
    /// When called on an object of another class.
    #[napi(getter)]
    pub fn left(&self) -> Result<f64> {
        Ok(self.data()?.left)
    }

    /// The top edge.
    ///
    /// # Errors
    ///
    /// When called on an object of another class.
    #[napi(getter)]
    pub fn top(&self) -> Result<f64> {
        Ok(self.data()?.top)
    }

    /// The right edge.
    ///
    /// # Errors
    ///
    /// When called on an object of another class.
    #[napi(getter)]
    pub fn right(&self) -> Result<f64> {
        Ok(self.data()?.right)
    }

    /// The bottom edge.
    ///
    /// # Errors
    ///
    /// When called on an object of another class.
    #[napi(getter)]
    pub fn bottom(&self) -> Result<f64> {
        Ok(self.data()?.bottom)
    }

    /// The width (`right - left`).
    ///
    /// # Errors
    ///
    /// When called on an object of another class.
    #[napi(getter)]
    pub fn width(&self) -> Result<f64> {
        let r = self.data()?;
        Ok(r.right - r.left)
    }

    /// The height (`bottom - top`).
    ///
    /// # Errors
    ///
    /// When called on an object of another class.
    #[napi(getter)]
    pub fn height(&self) -> Result<f64> {
        let r = self.data()?;
        Ok(r.bottom - r.top)
    }

    /// Check if the rectangle is empty.
    ///
    /// # Errors
    ///
    /// When called on an object of another class.
    #[napi]
    pub fn is_empty(&self) -> Result<bool> {
        let r = self.data()?;
        Ok(r.left >= r.right || r.top >= r.bottom)
    }

    /// Check if a point is inside the rectangle.
    ///
    /// # Errors
    ///
    /// When called on an object of another class.
    #[napi]
    pub fn contains(&self, x: f64, y: f64) -> Result<bool> {
        let r = self.data()?;
        Ok(x >= r.left && x < r.right && y >= r.top && y < r.bottom)
    }

    /// Get the center of the rectangle.
    ///
    /// # Errors
    ///
    /// When called on an object of another class.
    #[napi]
    pub fn center(&self) -> Result<Point> {
        let r = self.data()?;
        Ok(Point::new(
            f64::midpoint(r.left, r.right),
            f64::midpoint(r.top, r.bottom),
        ))
    }
}

// =============================================================================
// Matrix
// =============================================================================

native_class!(
    /// A 3x3 transformation matrix.
    Matrix(RsMatrix),
    0x736b_6961_2d72_7303
);

impl Default for Matrix {
    fn default() -> Self {
        Self::new()
    }
}

#[napi]
impl Matrix {
    /// Create an identity matrix.
    #[napi(constructor)]
    #[must_use]
    pub fn new() -> Self {
        Self::from_data(RsMatrix::IDENTITY)
    }

    /// Create a translation matrix.
    #[napi(factory)]
    #[must_use]
    pub fn translate(dx: f64, dy: f64) -> Self {
        Self::from_data(RsMatrix::translate(to_f32(dx), to_f32(dy)))
    }

    /// Create a scale matrix.
    #[napi(factory)]
    #[must_use]
    pub fn scale(sx: f64, sy: f64) -> Self {
        Self::from_data(RsMatrix::scale(to_f32(sx), to_f32(sy)))
    }

    /// Create a rotation matrix (radians).
    #[napi(factory)]
    #[must_use]
    pub fn rotate(radians: f64) -> Self {
        Self::from_data(RsMatrix::rotate(to_f32(radians)))
    }

    /// Create a rotation matrix (degrees).
    #[napi(factory)]
    #[must_use]
    pub fn rotate_deg(degrees: f64) -> Self {
        Self::from_data(RsMatrix::rotate(to_f32(degrees.to_radians())))
    }

    /// Concatenate with another matrix.
    ///
    /// # Errors
    ///
    /// When called on, or passed, an object of another class.
    #[napi]
    #[allow(
        clippy::use_self,
        reason = "napi-derive's #[napi] macro cannot resolve `Self` in a generic parameter type in the expanded function signature; `Matrix` must be spelled out here"
    )]
    pub fn concat(&self, other: Instance<Matrix>) -> Result<Self> {
        Ok(Self::from_data(self.data()?.concat(&other)))
    }

    /// Invert the matrix.
    ///
    /// # Errors
    ///
    /// When called on an object of another class.
    #[napi]
    #[allow(
        clippy::use_self,
        reason = "napi-derive's #[napi] macro cannot resolve `Self` inside a generic return type (`Option<Self>`) in the expanded function signature; `Matrix` must be spelled out here"
    )]
    pub fn invert(&self) -> Result<Option<Matrix>> {
        Ok(self.data()?.invert().map(Matrix::from_data))
    }

    /// Transform a point.
    ///
    /// # Errors
    ///
    /// When called on an object of another class.
    #[napi]
    pub fn map_point(&self, x: f64, y: f64) -> Result<Point> {
        let p = self.data()?.map_point(RsPoint::new(to_f32(x), to_f32(y)));
        Ok(Point::new(to_f64(p.x), to_f64(p.y)))
    }

    /// Get matrix values as array.
    ///
    /// # Errors
    ///
    /// When called on an object of another class.
    #[napi]
    pub fn get_values(&self) -> Result<Vec<f64>> {
        Ok(self.data()?.values.iter().map(|&v| to_f64(v)).collect())
    }
}

// =============================================================================
// Paint
// =============================================================================

native_class!(
    /// Paint controls styling for drawing operations.
    Paint(RsPaint),
    0x736b_6961_2d72_7304
);

impl Default for Paint {
    fn default() -> Self {
        Self::new()
    }
}

#[napi]
impl Paint {
    /// Create a new paint with default settings.
    #[napi(constructor)]
    #[must_use]
    pub fn new() -> Self {
        Self::from_data(RsPaint::new())
    }

    /// Get color as ARGB integer.
    ///
    /// # Errors
    ///
    /// When called on an object of another class.
    #[napi]
    pub fn get_color(&self) -> Result<u32> {
        Ok(self.data()?.color32().0)
    }

    /// Set color as ARGB integer.
    ///
    /// # Errors
    ///
    /// When called on an object of another class.
    #[napi]
    pub fn set_color(&mut self, color: u32) -> Result<()> {
        self.data_mut()?.set_color32(Color(color));
        Ok(())
    }

    /// Set color from ARGB components (0-255).
    ///
    /// # Errors
    ///
    /// When called on an object of another class.
    #[napi]
    pub fn set_argb(&mut self, a: u8, r: u8, g: u8, b: u8) -> Result<()> {
        self.data_mut()?.set_color32(Color::from_argb(a, r, g, b));
        Ok(())
    }

    /// Get style: 0=fill, 1=stroke, `2=stroke_and_fill`.
    ///
    /// # Errors
    ///
    /// When called on an object of another class.
    #[napi]
    pub fn get_style(&self) -> Result<u32> {
        Ok(match self.data()?.style() {
            RsStyle::Fill => 0,
            RsStyle::Stroke => 1,
            RsStyle::StrokeAndFill => 2,
        })
    }

    /// Set style: 0=fill, 1=stroke, `2=stroke_and_fill`.
    ///
    /// # Errors
    ///
    /// Returns an `InvalidArg` error (thrown in JS) for any other value;
    /// the paint is left unchanged. Also when called on an object of
    /// another class.
    #[napi]
    pub fn set_style(&mut self, style: u32) -> Result<()> {
        let paint = self.data_mut()?;
        let s = style_from_code(style).ok_or_else(|| {
            Error::new(
                Status::InvalidArg,
                format!(
                    "Invalid style {style}: expected 0 (fill), 1 (stroke) or 2 (stroke and fill)"
                ),
            )
        })?;
        paint.set_style(s);
        Ok(())
    }

    /// Get stroke width.
    ///
    /// # Errors
    ///
    /// When called on an object of another class.
    #[napi]
    pub fn get_stroke_width(&self) -> Result<f64> {
        Ok(to_f64(self.data()?.stroke_width()))
    }

    /// Set stroke width.
    ///
    /// # Errors
    ///
    /// When called on an object of another class.
    #[napi]
    pub fn set_stroke_width(&mut self, width: f64) -> Result<()> {
        self.data_mut()?.set_stroke_width(to_f32(width));
        Ok(())
    }

    /// Get anti-aliasing state.
    ///
    /// # Errors
    ///
    /// When called on an object of another class.
    #[napi]
    pub fn get_anti_alias(&self) -> Result<bool> {
        Ok(self.data()?.is_anti_alias())
    }

    /// Set anti-aliasing.
    ///
    /// # Errors
    ///
    /// When called on an object of another class.
    #[napi]
    pub fn set_anti_alias(&mut self, aa: bool) -> Result<()> {
        self.data_mut()?.set_anti_alias(aa);
        Ok(())
    }

    /// Get alpha (0-255).
    ///
    /// # Errors
    ///
    /// When called on an object of another class.
    #[napi]
    pub fn get_alpha(&self) -> Result<u32> {
        Ok(u32::from(f32_to_u8_sat(self.data()?.alpha() * 255.0)))
    }

    /// Set alpha (0-255).
    ///
    /// # Errors
    ///
    /// When called on an object of another class.
    #[napi]
    pub fn set_alpha(&mut self, alpha: u32) -> Result<()> {
        let clamped = u8::try_from(alpha.min(255)).unwrap_or(u8::MAX);
        self.data_mut()?.set_alpha(f32::from(clamped) / 255.0);
        Ok(())
    }
}

// =============================================================================
// PathBuilder
// =============================================================================

native_class!(
    /// Builder for constructing paths.
    PathBuilder(RsPathBuilder),
    0x736b_6961_2d72_7305
);

impl Default for PathBuilder {
    fn default() -> Self {
        Self::new()
    }
}

#[napi]
impl PathBuilder {
    /// Create a new path builder.
    #[napi(constructor)]
    #[must_use]
    pub fn new() -> Self {
        Self::from_data(RsPathBuilder::new())
    }

    /// Move to a point.
    ///
    /// # Errors
    ///
    /// When called on an object of another class.
    #[napi(catch_unwind)]
    pub fn move_to(&mut self, x: f64, y: f64) -> Result<&Self> {
        self.data_mut()?.move_to(to_f32(x), to_f32(y));
        Ok(self)
    }

    /// Line to a point.
    ///
    /// # Errors
    ///
    /// When called on an object of another class.
    #[napi(catch_unwind)]
    pub fn line_to(&mut self, x: f64, y: f64) -> Result<&Self> {
        self.data_mut()?.line_to(to_f32(x), to_f32(y));
        Ok(self)
    }

    /// Quadratic bezier curve.
    ///
    /// # Errors
    ///
    /// When called on an object of another class.
    #[napi(catch_unwind)]
    pub fn quad_to(&mut self, cx: f64, cy: f64, x: f64, y: f64) -> Result<&Self> {
        self.data_mut()?
            .quad_to(to_f32(cx), to_f32(cy), to_f32(x), to_f32(y));
        Ok(self)
    }

    /// Cubic bezier curve.
    ///
    /// # Errors
    ///
    /// When called on an object of another class.
    #[napi(catch_unwind)]
    pub fn cubic_to(
        &mut self,
        c1x: f64,
        c1y: f64,
        c2x: f64,
        c2y: f64,
        x: f64,
        y: f64,
    ) -> Result<&Self> {
        self.data_mut()?.cubic_to(
            to_f32(c1x),
            to_f32(c1y),
            to_f32(c2x),
            to_f32(c2y),
            to_f32(x),
            to_f32(y),
        );
        Ok(self)
    }

    /// Close the current contour.
    ///
    /// # Errors
    ///
    /// When called on an object of another class.
    #[napi(catch_unwind)]
    pub fn close(&mut self) -> Result<&Self> {
        self.data_mut()?.close();
        Ok(self)
    }

    /// Add a rectangle.
    ///
    /// # Errors
    ///
    /// When called on an object of another class.
    #[napi(catch_unwind)]
    pub fn add_rect(&mut self, left: f64, top: f64, right: f64, bottom: f64) -> Result<&Self> {
        self.data_mut()?.add_rect(&RsRect::new(
            to_f32(left),
            to_f32(top),
            to_f32(right),
            to_f32(bottom),
        ));
        Ok(self)
    }

    /// Add an oval inscribed in a rectangle.
    ///
    /// # Errors
    ///
    /// When called on an object of another class.
    #[napi(catch_unwind)]
    pub fn add_oval(&mut self, left: f64, top: f64, right: f64, bottom: f64) -> Result<&Self> {
        self.data_mut()?.add_oval(&RsRect::new(
            to_f32(left),
            to_f32(top),
            to_f32(right),
            to_f32(bottom),
        ));
        Ok(self)
    }

    /// Add a circle.
    ///
    /// # Errors
    ///
    /// When called on an object of another class.
    #[napi(catch_unwind)]
    pub fn add_circle(&mut self, cx: f64, cy: f64, radius: f64) -> Result<&Self> {
        self.data_mut()?
            .add_circle(to_f32(cx), to_f32(cy), to_f32(radius));
        Ok(self)
    }

    /// Add a rounded rectangle.
    ///
    /// # Errors
    ///
    /// When called on an object of another class.
    #[napi(catch_unwind)]
    pub fn add_round_rect(
        &mut self,
        left: f64,
        top: f64,
        right: f64,
        bottom: f64,
        rx: f64,
        ry: f64,
    ) -> Result<&Self> {
        self.data_mut()?.add_round_rect(
            &RsRect::new(to_f32(left), to_f32(top), to_f32(right), to_f32(bottom)),
            to_f32(rx),
            to_f32(ry),
        );
        Ok(self)
    }

    /// Build the path.
    ///
    /// # Errors
    ///
    /// When called on an object of another class.
    #[napi(catch_unwind)]
    pub fn build(&self) -> Result<Path> {
        Ok(Path::from_data(self.data()?.clone().build()))
    }

    /// Reset the builder.
    ///
    /// # Errors
    ///
    /// When called on an object of another class.
    #[napi(catch_unwind)]
    pub fn reset(&mut self) -> Result<()> {
        *self.data_mut()? = RsPathBuilder::new();
        Ok(())
    }
}

// =============================================================================
// Path
// =============================================================================

native_class!(
    /// An immutable path containing geometry.
    Path(RsPath),
    0x736b_6961_2d72_7306
);

impl Default for Path {
    fn default() -> Self {
        Self::new()
    }
}

#[napi]
impl Path {
    /// Create an empty path.
    #[napi(constructor)]
    #[must_use]
    pub fn new() -> Self {
        Self::from_data(RsPath::new())
    }

    /// Check if the path is empty.
    ///
    /// # Errors
    ///
    /// When called on an object of another class.
    #[napi(catch_unwind)]
    pub fn is_empty(&self) -> Result<bool> {
        Ok(self.data()?.is_empty())
    }

    /// Get the bounding box.
    ///
    /// # Errors
    ///
    /// When called on an object of another class.
    #[napi(catch_unwind)]
    pub fn get_bounds(&self) -> Result<Rect> {
        let b = self.data()?.bounds();
        Ok(Rect::new(
            to_f64(b.left),
            to_f64(b.top),
            to_f64(b.right),
            to_f64(b.bottom),
        ))
    }

    /// Check if a point is inside the path.
    ///
    /// # Errors
    ///
    /// When called on an object of another class.
    #[napi(catch_unwind)]
    pub fn contains(&self, x: f64, y: f64) -> Result<bool> {
        Ok(self.data()?.contains(RsPoint::new(to_f32(x), to_f32(y))))
    }
}

// =============================================================================
// Surface
// =============================================================================

native_class!(
    /// A drawing surface backed by pixels.
    ///
    /// Every method that reaches the rasterizer is declared
    /// `#[napi(catch_unwind)]`: a Rust panic cannot unwind out of the
    /// `extern "C"` napi callback (it would abort the Node process), so it is
    /// caught and rethrown as a JavaScript `Error` instead.
    Surface(RsSurface),
    0x736b_6961_2d72_7307
);

#[napi]
impl Surface {
    /// Create a new raster surface.
    ///
    /// # Errors
    ///
    /// Returns an error if either dimension is not positive, if the surface
    /// would need more than `i32::MAX` bytes of pixels
    /// (`width * height * 4`), or if the underlying raster surface could
    /// not be created.
    #[napi(constructor, catch_unwind)]
    pub fn new(width: i32, height: i32) -> Result<Self> {
        let (width, height) = checked_surface_dimensions(width, height).ok_or_else(|| {
            Error::new(
                Status::InvalidArg,
                format!(
                    "Invalid surface dimensions {width}x{height}: width and height must be positive and width * height * 4 must not exceed {MAX_SURFACE_BYTES} bytes"
                ),
            )
        })?;
        RsSurface::new_raster_n32_premul(width, height)
            .map(Self::from_data)
            .ok_or_else(|| Error::from_reason("Failed to create surface"))
    }

    /// Width in pixels.
    ///
    /// # Errors
    ///
    /// When called on an object of another class.
    #[napi(getter)]
    pub fn width(&self) -> Result<i32> {
        Ok(self.data()?.width())
    }

    /// Height in pixels.
    ///
    /// # Errors
    ///
    /// When called on an object of another class.
    #[napi(getter)]
    pub fn height(&self) -> Result<i32> {
        Ok(self.data()?.height())
    }

    /// Clear the surface with a color.
    ///
    /// # Errors
    ///
    /// When called on an object of another class.
    #[napi(catch_unwind)]
    pub fn clear(&mut self, color: u32) -> Result<()> {
        self.data_mut()?.raster_canvas().clear(Color(color));
        Ok(())
    }

    /// Draw a rectangle.
    ///
    /// # Errors
    ///
    /// When called on, or passed, an object of another class.
    #[napi(catch_unwind)]
    pub fn draw_rect(
        &mut self,
        left: f64,
        top: f64,
        right: f64,
        bottom: f64,
        paint: Instance<Paint>,
    ) -> Result<()> {
        self.data_mut()?.raster_canvas().draw_rect(
            &RsRect::new(to_f32(left), to_f32(top), to_f32(right), to_f32(bottom)),
            &paint,
        );
        Ok(())
    }

    /// Draw a circle.
    ///
    /// # Errors
    ///
    /// When called on, or passed, an object of another class.
    #[napi(catch_unwind)]
    pub fn draw_circle(
        &mut self,
        cx: f64,
        cy: f64,
        radius: f64,
        paint: Instance<Paint>,
    ) -> Result<()> {
        self.data_mut()?.raster_canvas().draw_circle(
            RsPoint::new(to_f32(cx), to_f32(cy)),
            to_f32(radius),
            &paint,
        );
        Ok(())
    }

    /// Draw an oval inscribed in a rectangle.
    ///
    /// # Errors
    ///
    /// When called on, or passed, an object of another class.
    #[napi(catch_unwind)]
    pub fn draw_oval(
        &mut self,
        left: f64,
        top: f64,
        right: f64,
        bottom: f64,
        paint: Instance<Paint>,
    ) -> Result<()> {
        self.data_mut()?.raster_canvas().draw_oval(
            &RsRect::new(to_f32(left), to_f32(top), to_f32(right), to_f32(bottom)),
            &paint,
        );
        Ok(())
    }

    /// Draw a line.
    ///
    /// # Errors
    ///
    /// When called on, or passed, an object of another class.
    #[napi(catch_unwind)]
    pub fn draw_line(
        &mut self,
        x0: f64,
        y0: f64,
        x1: f64,
        y1: f64,
        paint: Instance<Paint>,
    ) -> Result<()> {
        self.data_mut()?.raster_canvas().draw_line(
            RsPoint::new(to_f32(x0), to_f32(y0)),
            RsPoint::new(to_f32(x1), to_f32(y1)),
            &paint,
        );
        Ok(())
    }

    /// Draw a path.
    ///
    /// # Errors
    ///
    /// When called on, or passed, an object of another class.
    #[napi(catch_unwind)]
    pub fn draw_path(&mut self, path: Instance<Path>, paint: Instance<Paint>) -> Result<()> {
        self.data_mut()?.raster_canvas().draw_path(&path, &paint);
        Ok(())
    }

    /// Draw a point.
    ///
    /// # Errors
    ///
    /// When called on, or passed, an object of another class.
    #[napi(catch_unwind)]
    pub fn draw_point(&mut self, x: f64, y: f64, paint: Instance<Paint>) -> Result<()> {
        self.data_mut()?
            .raster_canvas()
            .draw_point(RsPoint::new(to_f32(x), to_f32(y)), &paint);
        Ok(())
    }

    /// Get pixel data as Buffer (RGBA).
    ///
    /// The surface stores premultiplied RGBA8888 pixels internally; this
    /// unpremultiplies before returning so callers see straight-alpha RGBA,
    /// as documented.
    ///
    /// # Errors
    ///
    /// When called on an object of another class.
    #[napi(catch_unwind)]
    pub fn get_pixels(&self) -> Result<Buffer> {
        let mut pixels = self.data()?.pixels().to_vec();
        skia_rs_canvas::simd::unpremultiply_span(&mut pixels);
        Ok(Buffer::from(pixels))
    }

    /// Get row bytes.
    ///
    /// # Errors
    ///
    /// When called on an object of another class.
    #[napi(catch_unwind)]
    pub fn get_row_bytes(&self) -> Result<u32> {
        Ok(u32::try_from(self.data()?.row_bytes()).unwrap_or(u32::MAX))
    }
}

// =============================================================================
// Color utilities
// =============================================================================

/// Create an ARGB color value.
#[napi]
#[must_use]
pub const fn argb(a: u8, r: u8, g: u8, b: u8) -> u32 {
    Color::from_argb(a, r, g, b).0
}

/// Create an RGB color value (fully opaque).
#[napi]
#[must_use]
pub const fn rgb(r: u8, g: u8, b: u8) -> u32 {
    Color::from_rgb(r, g, b).0
}

/// Predefined colors.
pub mod colors {
    use super::napi;

    #[napi]
    pub const BLACK: u32 = 0xFF00_0000;
    #[napi]
    pub const WHITE: u32 = 0xFFFF_FFFF;
    #[napi]
    pub const RED: u32 = 0xFFFF_0000;
    #[napi]
    pub const GREEN: u32 = 0xFF00_FF00;
    #[napi]
    pub const BLUE: u32 = 0xFF00_00FF;
    #[napi]
    pub const YELLOW: u32 = 0xFFFF_FF00;
    #[napi]
    pub const CYAN: u32 = 0xFF00_FFFF;
    #[napi]
    pub const MAGENTA: u32 = 0xFFFF_00FF;
    #[napi]
    pub const TRANSPARENT: u32 = 0x0000_0000;
}

#[cfg(test)]
mod tests {
    use super::{
        Matrix, NativeClass, Paint, Path, PathBuilder, Point, Rect, RsStyle, Surface,
        checked_surface_dimensions, f32_to_u8_sat, style_from_code,
    };

    #[test]
    fn class_tags_are_unique() {
        let tags = [
            Point::TAG,
            Rect::TAG,
            Matrix::TAG,
            Paint::TAG,
            PathBuilder::TAG,
            Path::TAG,
            Surface::TAG,
        ];
        for (i, a) in tags.iter().enumerate() {
            assert!(tags[i + 1..].iter().all(|b| a != b), "tag {i} is reused");
        }
    }

    #[test]
    fn data_rejects_an_object_of_another_class() {
        // What napi-derive hands a `Rect` getter called on a `Point`: the
        // Point's header viewed as a Rect's (same layout).
        let point = Point::new(1.0, 2.0);
        let as_rect = std::ptr::from_ref(&point).cast::<Rect>();
        // SAFETY: every class is a `Native` header of the same layout.
        let err = unsafe { &*as_rect }.data().err().expect("rejected");
        assert_eq!(err.reason, "Expected a Rect object");
        assert_eq!(point.data().map(|p| (p.x, p.y)).ok(), Some((1.0, 2.0)));
    }

    #[test]
    fn classes_share_one_layout() {
        use std::mem::{align_of, size_of};
        let layout = (size_of::<Point>(), align_of::<Point>());
        for other in [
            (size_of::<Rect>(), align_of::<Rect>()),
            (size_of::<Matrix>(), align_of::<Matrix>()),
            (size_of::<Paint>(), align_of::<Paint>()),
            (size_of::<PathBuilder>(), align_of::<PathBuilder>()),
            (size_of::<Path>(), align_of::<Path>()),
            (size_of::<Surface>(), align_of::<Surface>()),
        ] {
            assert_eq!(other, layout);
        }
    }

    /// Mirrors the arithmetic in `Paint::set_alpha` / `Paint::get_alpha`
    /// without requiring a napi runtime.
    fn set_alpha_arith(alpha: u32) -> f32 {
        let clamped = u8::try_from(alpha.min(255)).unwrap_or(u8::MAX);
        f32::from(clamped) / 255.0
    }

    fn get_alpha_arith(a: f32) -> u32 {
        u32::from(f32_to_u8_sat(a * 255.0))
    }

    #[test]
    fn set_alpha_round_trip() {
        assert_eq!(get_alpha_arith(set_alpha_arith(128)), 128);
        assert_eq!(get_alpha_arith(set_alpha_arith(0)), 0);
        assert_eq!(get_alpha_arith(set_alpha_arith(255)), 255);
    }

    #[test]
    #[allow(
        clippy::float_cmp,
        reason = "exact round-trip through a saturating u8 byte is guaranteed to reproduce exactly 1.0; this is the behavior under test, not a tolerance-worthy comparison"
    )]
    fn set_alpha_clamps_above_255() {
        // Without the clamp, 300 / 255.0 ~= 1.176, which is > 1.0.
        let clamped = set_alpha_arith(300);
        assert_eq!(clamped, 1.0);
        assert_eq!(get_alpha_arith(clamped), 255);
    }

    #[test]
    fn surface_dimensions_accepts_ordinary_sizes() {
        assert_eq!(checked_surface_dimensions(800, 600), Some((800, 600)));
        assert_eq!(checked_surface_dimensions(1, 1), Some((1, 1)));
        assert_eq!(
            checked_surface_dimensions(16384, 16384),
            Some((16384, 16384))
        );
    }

    #[test]
    fn surface_dimensions_rejects_non_positive() {
        assert_eq!(checked_surface_dimensions(0, 10), None);
        assert_eq!(checked_surface_dimensions(10, 0), None);
        assert_eq!(checked_surface_dimensions(-1, 10), None);
        assert_eq!(checked_surface_dimensions(10, i32::MIN), None);
    }

    #[test]
    fn surface_dimensions_rejects_allocations_over_the_cap() {
        // Previously reached `vec![0u8; n]`: a capacity-overflow panic
        // (process abort under napi) or a 40 GB allocation attempt.
        assert_eq!(checked_surface_dimensions(i32::MAX, i32::MAX), None);
        assert_eq!(checked_surface_dimensions(100_000, 100_000), None);
        assert_eq!(checked_surface_dimensions(32768, 32768), None);
        // 2^29 pixels * 4 = 2^31 bytes, one past the cap.
        assert_eq!(checked_surface_dimensions(1 << 29, 1), None);
        assert!(checked_surface_dimensions((1 << 29) - 1, 1).is_some());
    }

    #[test]
    fn style_code_mapping_rejects_out_of_range() {
        assert!(matches!(style_from_code(0), Some(RsStyle::Fill)));
        assert!(matches!(style_from_code(1), Some(RsStyle::Stroke)));
        assert!(matches!(style_from_code(2), Some(RsStyle::StrokeAndFill)));
        // Previously every value >= 2 silently meant stroke-and-fill.
        assert!(style_from_code(3).is_none());
        assert!(style_from_code(u32::MAX).is_none());
    }
}
