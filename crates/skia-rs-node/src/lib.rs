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
use napi::{Env, NapiRaw};
use napi_derive::napi;
use std::hash::{BuildHasher, RandomState};
use std::ops::Deref;
use std::ptr::NonNull;
use std::sync::OnceLock;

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
// native addon (this one, another copy of it, or an unrelated addon), and
// napi-derive turns it into a `&T` without checking that the object is a
// `T`. A `Point` passed where a `Paint` is expected, a `Rect` getter called
// on a `Point` (V8 checks the receiver of methods, but not of accessors;
// `Object.setPrototypeOf` defeats `instanceof`), or a `Paint` of another
// copy of the addon passed to this copy would read one allocation as
// another type.
//
// Every object this binding creates is therefore tagged with
// `napi_type_tag_object`, with a tag naming its class *and this loaded copy
// of the addon* ([`class_type_tag`]), right after it is created and before
// any JavaScript can see it. Nothing behind a wrapped pointer is read until
// the object's tag has been checked with `napi_check_object_type_tag`:
//
// - class arguments are taken as [`Instance`], which checks the tag before
//   it unwraps the object;
// - every method, getter and setter takes the JavaScript `this` (`env: Env,
//   this: This`) and reaches its data only through [`NativeClass::data`],
//   which checks the tag of `this` first. (napi-derive forms the `&self`
//   from the unwrapped pointer before the method runs, but does not read
//   through it; neither does the method before the check.)
// - finalizers only ever see objects this copy wrapped itself.
//
// Behind the tag, every class is a `Native` header of the same layout (a
// class tag, then a pointer to its data), whose own tag is checked again
// before the data is reached.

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

/// A Node-API type tag (`napi_type_tag`): 128 bits that an object can be
/// marked with once, and that cannot be read, removed or forged from
/// JavaScript.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[repr(C)]
pub struct TypeTag {
    lower: u64,
    upper: u64,
}

/// `napi_type_tag_object` and `napi_check_object_type_tag` (Node-API 8),
/// which napi-sys 2 does not declare.
#[cfg(not(windows))]
mod type_tag_sys {
    use super::{TypeTag, sys};

    unsafe extern "C" {
        pub fn napi_type_tag_object(
            env: sys::napi_env,
            value: sys::napi_value,
            type_tag: *const TypeTag,
        ) -> sys::napi_status;

        pub fn napi_check_object_type_tag(
            env: sys::napi_env,
            value: sys::napi_value,
            type_tag: *const TypeTag,
            result: *mut bool,
        ) -> sys::napi_status;
    }
}

/// As above. On Windows an addon does not link against the host's Node-API
/// symbols; they are looked up in the host executable at run time, as
/// napi-sys does for its own.
#[cfg(windows)]
mod type_tag_sys {
    use super::{TypeTag, sys};
    use std::sync::OnceLock;

    type TagObject =
        unsafe extern "C" fn(sys::napi_env, sys::napi_value, *const TypeTag) -> sys::napi_status;
    type CheckObjectTypeTag = unsafe extern "C" fn(
        sys::napi_env,
        sys::napi_value,
        *const TypeTag,
        *mut bool,
    ) -> sys::napi_status;

    struct Symbols {
        tag_object: TagObject,
        check_object_type_tag: CheckObjectTypeTag,
    }

    fn symbols() -> Option<&'static Symbols> {
        static SYMBOLS: OnceLock<Option<Symbols>> = OnceLock::new();
        SYMBOLS
            .get_or_init(|| {
                let host = libloading::os::windows::Library::this().ok()?;
                // SAFETY: the host exports these Node-API functions with
                // these signatures. The host executable is never unloaded,
                // so the function pointers stay valid after `host` drops.
                unsafe {
                    Some(Symbols {
                        tag_object: *host.get::<TagObject>(b"napi_type_tag_object\0").ok()?,
                        check_object_type_tag: *host
                            .get::<CheckObjectTypeTag>(b"napi_check_object_type_tag\0")
                            .ok()?,
                    })
                }
            })
            .as_ref()
    }

    pub unsafe fn napi_type_tag_object(
        env: sys::napi_env,
        value: sys::napi_value,
        type_tag: *const TypeTag,
    ) -> sys::napi_status {
        match symbols() {
            // SAFETY: forwarded from the caller.
            Some(s) => unsafe { (s.tag_object)(env, value, type_tag) },
            None => sys::Status::napi_generic_failure,
        }
    }

    pub unsafe fn napi_check_object_type_tag(
        env: sys::napi_env,
        value: sys::napi_value,
        type_tag: *const TypeTag,
        result: *mut bool,
    ) -> sys::napi_status {
        match symbols() {
            // SAFETY: forwarded from the caller.
            Some(s) => unsafe { (s.check_object_type_tag)(env, value, type_tag, result) },
            None => sys::Status::napi_generic_failure,
        }
    }
}

/// 128 bits identifying this loaded copy of the addon.
///
/// Two copies of the addon in one process (two installed versions, or one
/// file loaded from two paths) each have their own statics, at different
/// addresses: the address of this one tells them apart, and a random
/// half (seeded from the OS per copy) keeps the tag unpredictable.
fn copy_seed() -> (u64, u64) {
    static SEED: OnceLock<(u64, u64)> = OnceLock::new();
    *SEED.get_or_init(|| {
        let anchor = u64::try_from((&raw const SEED).addr()).unwrap_or(u64::MAX);
        (anchor, RandomState::new().hash_one(anchor))
    })
}

/// The type tag of class `T` of this loaded copy of the addon.
fn class_type_tag<T: NativeClass>() -> TypeTag {
    let (lower, upper) = copy_seed();
    TypeTag {
        lower,
        upper: upper ^ T::TAG.0,
    }
}

/// Whether `value` is an object tagged as a `T` by this copy of the addon.
///
/// Reads nothing behind the object's wrapped pointer.
///
/// # Safety
///
/// `env` and `value` must be valid for the current napi call.
unsafe fn has_class_type_tag<T: NativeClass>(env: sys::napi_env, value: sys::napi_value) -> bool {
    let tag = class_type_tag::<T>();
    let mut matches = false;
    // SAFETY: per the caller; `tag` and `matches` outlive the call.
    let status = unsafe {
        type_tag_sys::napi_check_object_type_tag(env, value, &raw const tag, &raw mut matches)
    };
    status == sys::Status::napi_ok && matches
}

/// Tag `value`, an object this copy has just wrapped as a `T`.
///
/// # Safety
///
/// `env` and `value` must be valid for the current napi call, and `value`
/// must wrap a `T` created by this copy.
unsafe fn tag_class_object<T: NativeClass>(
    env: sys::napi_env,
    value: sys::napi_value,
) -> Result<()> {
    let tag = class_type_tag::<T>();
    // SAFETY: per the caller; `tag` outlives the call.
    let status = unsafe { type_tag_sys::napi_type_tag_object(env, value, &raw const tag) };
    if status == sys::Status::napi_ok {
        Ok(())
    } else {
        Err(Error::new(
            Status::GenericFailure,
            format!("Failed to tag a {} object", T::NAME),
        ))
    }
}

/// Tag the `this` of a `T` constructor, which napi-derive wraps as a `T`
/// once the constructor returns.
///
/// Refuses an object that is already wrapped (by this or another addon): a
/// constructor called as a function on an existing object
/// (`Point.call(paint)`) would otherwise tag it as a `T` without napi-derive
/// managing to wrap it.
///
/// # Errors
///
/// An `InvalidArg` error when `this` is already wrapped or tagged.
#[allow(
    clippy::needless_pass_by_value,
    reason = "napi-derive hands constructors `this` by value; it is consumed here"
)]
fn tag_constructed<T: NativeClass>(env: Env, this: This) -> Result<()> {
    let refused = || {
        Error::new(
            Status::InvalidArg,
            format!(
                "Class constructor {} cannot be invoked without 'new'",
                T::NAME
            ),
        )
    };
    // SAFETY: `env` and `this` come from napi for this constructor call.
    let value = unsafe { this.raw() };
    let mut wrapped: *mut std::ffi::c_void = std::ptr::null_mut();
    // SAFETY: as above. Only the status is used, never the pointer.
    if unsafe { sys::napi_unwrap(env.raw(), value, &raw mut wrapped) } == sys::Status::napi_ok {
        return Err(refused());
    }
    // SAFETY: as above; napi-derive wraps a `T` into `this` next. Fails
    // if `this` is already tagged.
    unsafe { tag_class_object::<T>(env.raw(), value) }.map_err(|_| refused())
}

/// A class (`#[napi] struct`) of this binding.
///
/// # Safety
///
/// Implementors must be `#[repr(transparent)]` over a `Native<Self::Data>`
/// created with [`Self::TAG`], and `TAG` must differ between implementors.
/// Every JavaScript object wrapping one must be tagged with
/// [`class_type_tag::<Self>`](class_type_tag) (by [`tag_constructed`] or
/// [`Self::into_js`]).
pub unsafe trait NativeClass: Sized + 'static {
    /// The class's data.
    type Data: 'static;
    /// This class's tag.
    const TAG: ClassTag;
    /// The JavaScript class name, for error messages.
    const NAME: &'static str;

    /// The header.
    fn native(&self) -> &Native<Self::Data>;

    /// Wrap `self` in a new JavaScript object of its class, tagged as a
    /// `Self`.
    ///
    /// # Errors
    ///
    /// When the object cannot be created or tagged.
    fn into_js(self, env: Env) -> Result<ClassInstance<Self>>;

    /// The class's data, after checking that `self` really is a `Self`:
    /// that its JavaScript `this` carries this copy's tag for `Self`.
    ///
    /// `self` is not read before that check. `this` must be the
    /// JavaScript object `self` was unwrapped from (napi-derive's `this`).
    ///
    /// # Errors
    ///
    /// An `InvalidArg` error (thrown in JS) when `this` is an object of
    /// another class or of another addon (or another copy of this one).
    fn data(&self, env: Env, this: This) -> Result<&Self::Data> {
        // SAFETY: `env` and `this` come from napi for this call.
        if !unsafe { has_class_type_tag::<Self>(env.raw(), this.raw()) } {
            return Err(wrong_class(Self::NAME));
        }
        self.header_data()
    }

    /// [`Self::data`], mutably.
    ///
    /// # Errors
    ///
    /// As [`Self::data`].
    fn data_mut(&mut self, env: Env, this: This) -> Result<&mut Self::Data> {
        self.data(env, this)?;
        // A copy of the owning pointer (not one derived from the shared
        // reference `data` returned), so it may be written through.
        let mut data = self.native().data;
        // SAFETY: as in `header_data`; `&mut self` is the only access to
        // the header, and through it to the data it owns.
        Ok(unsafe { data.as_mut() })
    }

    /// The class's data, after checking the header's own tag.
    ///
    /// Only for a `self` already known to be one of this copy's objects
    /// (of any class): the header is read.
    ///
    /// # Errors
    ///
    /// As [`Self::data`].
    fn header_data(&self) -> Result<&Self::Data> {
        let native = self.native();
        if native.tag != Self::TAG {
            return Err(wrong_class(Self::NAME));
        }
        // SAFETY: the tag says this is a `Self`, whose `data` points at a
        // live `Self::Data` owned by the header.
        Ok(unsafe { native.data.as_ref() })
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
        // SAFETY: `env` and `napi_val` come from napi for this call. Checks
        // the tag without unwrapping, so an object wrapped by another addon
        // (or another copy of this one) is rejected unread.
        if !unsafe { has_class_type_tag::<T>(env, napi_val) } {
            return Err(wrong_class(T::NAME));
        }
        let mut wrapped: *mut std::ffi::c_void = std::ptr::null_mut();
        // SAFETY: as above.
        let status = unsafe { sys::napi_unwrap(env, napi_val, &raw mut wrapped) };
        if status != sys::Status::napi_ok || wrapped.is_null() {
            return Err(wrong_class(T::NAME));
        }
        // SAFETY: the type tag says this copy wrapped a `T` into the
        // object; the JS object (and with it the data) outlives this call,
        // whose argument it is.
        let instance = unsafe { &*wrapped.cast::<T>() };
        Ok(Self(instance.header_data()?))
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
        // (`class_tags_are_unique`). Objects are tagged by the constructor
        // (`tag_constructed`) or by `into_js`, the only ways one is wrapped.
        unsafe impl NativeClass for $ty {
            type Data = $data;
            const TAG: ClassTag = ClassTag($tag);
            const NAME: &'static str = stringify!($ty);

            fn native(&self) -> &Native<$data> {
                &self.0
            }

            fn into_js(self, env: Env) -> Result<ClassInstance<Self>> {
                let instance = self.into_instance(env)?;
                // SAFETY: `instance` was just created and wrapped as a
                // `Self` by this copy; no JavaScript has seen it yet.
                unsafe { tag_class_object::<Self>(env.raw(), instance.value) }?;
                Ok(instance)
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
    #[must_use]
    pub fn new(x: f64, y: f64) -> Self {
        Self::from_data(PointData { x, y })
    }

    /// The JavaScript constructor: [`Self::new`].
    ///
    /// # Errors
    ///
    /// When called as a function on an existing object.
    #[napi(constructor)]
    pub fn construct(env: Env, this: This, x: f64, y: f64) -> Result<Self> {
        tag_constructed::<Self>(env, this)?;
        Ok(Self::new(x, y))
    }

    /// Get X coordinate.
    ///
    /// # Errors
    ///
    /// When called on an object of another class.
    #[napi(getter)]
    pub fn x(&self, env: Env, this: This) -> Result<f64> {
        Ok(self.data(env, this)?.x)
    }

    /// Set X coordinate.
    ///
    /// # Errors
    ///
    /// When called on an object of another class.
    #[napi(setter)]
    pub fn set_x(&mut self, env: Env, this: This, x: f64) -> Result<()> {
        self.data_mut(env, this)?.x = x;
        Ok(())
    }

    /// Get Y coordinate.
    ///
    /// # Errors
    ///
    /// When called on an object of another class.
    #[napi(getter)]
    pub fn y(&self, env: Env, this: This) -> Result<f64> {
        Ok(self.data(env, this)?.y)
    }

    /// Set Y coordinate.
    ///
    /// # Errors
    ///
    /// When called on an object of another class.
    #[napi(setter)]
    pub fn set_y(&mut self, env: Env, this: This, y: f64) -> Result<()> {
        self.data_mut(env, this)?.y = y;
        Ok(())
    }

    /// Calculate the length of the vector from origin.
    ///
    /// # Errors
    ///
    /// When called on an object of another class.
    #[napi]
    pub fn length(&self, env: Env, this: This) -> Result<f64> {
        let p = self.data(env, this)?;
        Ok(p.x.hypot(p.y))
    }

    /// Normalize the point (unit vector).
    ///
    /// # Errors
    ///
    /// When called on an object of another class.
    #[napi]
    pub fn normalize(&self, env: Env, this: This) -> Result<ClassInstance<Self>> {
        let p = self.data(env, this)?;
        let len = p.x.hypot(p.y);
        if len == 0.0 {
            Self::new(0.0, 0.0)
        } else {
            Self::new(p.x / len, p.y / len)
        }
        .into_js(env)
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
    pub fn add(&self, env: Env, this: This, other: Instance<Point>) -> Result<ClassInstance<Self>> {
        let p = self.data(env, this)?;
        Self::new(p.x + other.x, p.y + other.y).into_js(env)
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
    pub fn sub(&self, env: Env, this: This, other: Instance<Point>) -> Result<ClassInstance<Self>> {
        let p = self.data(env, this)?;
        Self::new(p.x - other.x, p.y - other.y).into_js(env)
    }

    /// Multiply by scalar.
    ///
    /// # Errors
    ///
    /// When called on an object of another class.
    #[napi]
    pub fn mul(&self, env: Env, this: This, scalar: f64) -> Result<ClassInstance<Self>> {
        let p = self.data(env, this)?;
        Self::new(p.x * scalar, p.y * scalar).into_js(env)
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
    #[must_use]
    pub fn new(left: f64, top: f64, right: f64, bottom: f64) -> Self {
        Self::from_data(RectData {
            left,
            top,
            right,
            bottom,
        })
    }

    /// The JavaScript constructor: [`Self::new`].
    ///
    /// # Errors
    ///
    /// When called as a function on an existing object.
    #[napi(constructor)]
    pub fn construct(
        env: Env,
        this: This,
        left: f64,
        top: f64,
        right: f64,
        bottom: f64,
    ) -> Result<Self> {
        tag_constructed::<Self>(env, this)?;
        Ok(Self::new(left, top, right, bottom))
    }

    /// Create a rectangle from position and size.
    ///
    /// # Errors
    ///
    /// When the JavaScript object cannot be created.
    #[napi]
    pub fn from_xywh(
        env: Env,
        x: f64,
        y: f64,
        width: f64,
        height: f64,
    ) -> Result<ClassInstance<Self>> {
        Self::new(x, y, x + width, y + height).into_js(env)
    }

    /// Create a rectangle from size (at origin).
    ///
    /// # Errors
    ///
    /// When the JavaScript object cannot be created.
    #[napi]
    pub fn from_wh(env: Env, width: f64, height: f64) -> Result<ClassInstance<Self>> {
        Self::new(0.0, 0.0, width, height).into_js(env)
    }

    /// The left edge.
    ///
    /// # Errors
    ///
    /// When called on an object of another class.
    #[napi(getter)]
    pub fn left(&self, env: Env, this: This) -> Result<f64> {
        Ok(self.data(env, this)?.left)
    }

    /// The top edge.
    ///
    /// # Errors
    ///
    /// When called on an object of another class.
    #[napi(getter)]
    pub fn top(&self, env: Env, this: This) -> Result<f64> {
        Ok(self.data(env, this)?.top)
    }

    /// The right edge.
    ///
    /// # Errors
    ///
    /// When called on an object of another class.
    #[napi(getter)]
    pub fn right(&self, env: Env, this: This) -> Result<f64> {
        Ok(self.data(env, this)?.right)
    }

    /// The bottom edge.
    ///
    /// # Errors
    ///
    /// When called on an object of another class.
    #[napi(getter)]
    pub fn bottom(&self, env: Env, this: This) -> Result<f64> {
        Ok(self.data(env, this)?.bottom)
    }

    /// The width (`right - left`).
    ///
    /// # Errors
    ///
    /// When called on an object of another class.
    #[napi(getter)]
    pub fn width(&self, env: Env, this: This) -> Result<f64> {
        let r = self.data(env, this)?;
        Ok(r.right - r.left)
    }

    /// The height (`bottom - top`).
    ///
    /// # Errors
    ///
    /// When called on an object of another class.
    #[napi(getter)]
    pub fn height(&self, env: Env, this: This) -> Result<f64> {
        let r = self.data(env, this)?;
        Ok(r.bottom - r.top)
    }

    /// Check if the rectangle is empty.
    ///
    /// # Errors
    ///
    /// When called on an object of another class.
    #[napi]
    pub fn is_empty(&self, env: Env, this: This) -> Result<bool> {
        let r = self.data(env, this)?;
        Ok(r.left >= r.right || r.top >= r.bottom)
    }

    /// Check if a point is inside the rectangle.
    ///
    /// # Errors
    ///
    /// When called on an object of another class.
    #[napi]
    pub fn contains(&self, env: Env, this: This, x: f64, y: f64) -> Result<bool> {
        let r = self.data(env, this)?;
        Ok(x >= r.left && x < r.right && y >= r.top && y < r.bottom)
    }

    /// Get the center of the rectangle.
    ///
    /// # Errors
    ///
    /// When called on an object of another class.
    #[napi]
    pub fn center(&self, env: Env, this: This) -> Result<ClassInstance<Point>> {
        let r = self.data(env, this)?;
        Point::new(
            f64::midpoint(r.left, r.right),
            f64::midpoint(r.top, r.bottom),
        )
        .into_js(env)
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
    #[must_use]
    pub fn new() -> Self {
        Self::from_data(RsMatrix::IDENTITY)
    }

    /// The JavaScript constructor: [`Self::new`].
    ///
    /// # Errors
    ///
    /// When called as a function on an existing object.
    #[napi(constructor)]
    pub fn construct(env: Env, this: This) -> Result<Self> {
        tag_constructed::<Self>(env, this)?;
        Ok(Self::new())
    }

    /// Create a translation matrix.
    ///
    /// # Errors
    ///
    /// When the JavaScript object cannot be created.
    #[napi]
    pub fn translate(env: Env, dx: f64, dy: f64) -> Result<ClassInstance<Self>> {
        Self::from_data(RsMatrix::translate(to_f32(dx), to_f32(dy))).into_js(env)
    }

    /// Create a scale matrix.
    ///
    /// # Errors
    ///
    /// When the JavaScript object cannot be created.
    #[napi]
    pub fn scale(env: Env, sx: f64, sy: f64) -> Result<ClassInstance<Self>> {
        Self::from_data(RsMatrix::scale(to_f32(sx), to_f32(sy))).into_js(env)
    }

    /// Create a rotation matrix (radians).
    ///
    /// # Errors
    ///
    /// When the JavaScript object cannot be created.
    #[napi]
    pub fn rotate(env: Env, radians: f64) -> Result<ClassInstance<Self>> {
        Self::from_data(RsMatrix::rotate(to_f32(radians))).into_js(env)
    }

    /// Create a rotation matrix (degrees).
    ///
    /// # Errors
    ///
    /// When the JavaScript object cannot be created.
    #[napi]
    pub fn rotate_deg(env: Env, degrees: f64) -> Result<ClassInstance<Self>> {
        Self::from_data(RsMatrix::rotate(to_f32(degrees.to_radians()))).into_js(env)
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
    pub fn concat(
        &self,
        env: Env,
        this: This,
        other: Instance<Matrix>,
    ) -> Result<ClassInstance<Self>> {
        Self::from_data(self.data(env, this)?.concat(&other)).into_js(env)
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
    pub fn invert(&self, env: Env, this: This) -> Result<Option<ClassInstance<Matrix>>> {
        self.data(env, this)?
            .invert()
            .map(|m| Matrix::from_data(m).into_js(env))
            .transpose()
    }

    /// Transform a point.
    ///
    /// # Errors
    ///
    /// When called on an object of another class.
    #[napi]
    pub fn map_point(&self, env: Env, this: This, x: f64, y: f64) -> Result<ClassInstance<Point>> {
        let p = self
            .data(env, this)?
            .map_point(RsPoint::new(to_f32(x), to_f32(y)));
        Point::new(to_f64(p.x), to_f64(p.y)).into_js(env)
    }

    /// Get matrix values as array.
    ///
    /// # Errors
    ///
    /// When called on an object of another class.
    #[napi]
    pub fn get_values(&self, env: Env, this: This) -> Result<Vec<f64>> {
        Ok(self
            .data(env, this)?
            .values
            .iter()
            .map(|&v| to_f64(v))
            .collect())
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
    #[must_use]
    pub fn new() -> Self {
        Self::from_data(RsPaint::new())
    }

    /// The JavaScript constructor: [`Self::new`].
    ///
    /// # Errors
    ///
    /// When called as a function on an existing object.
    #[napi(constructor)]
    pub fn construct(env: Env, this: This) -> Result<Self> {
        tag_constructed::<Self>(env, this)?;
        Ok(Self::new())
    }

    /// Get color as ARGB integer.
    ///
    /// # Errors
    ///
    /// When called on an object of another class.
    #[napi]
    pub fn get_color(&self, env: Env, this: This) -> Result<u32> {
        Ok(self.data(env, this)?.color32().0)
    }

    /// Set color as ARGB integer.
    ///
    /// # Errors
    ///
    /// When called on an object of another class.
    #[napi]
    pub fn set_color(&mut self, env: Env, this: This, color: u32) -> Result<()> {
        self.data_mut(env, this)?.set_color32(Color(color));
        Ok(())
    }

    /// Set color from ARGB components (0-255).
    ///
    /// # Errors
    ///
    /// When called on an object of another class.
    #[napi]
    pub fn set_argb(&mut self, env: Env, this: This, a: u8, r: u8, g: u8, b: u8) -> Result<()> {
        self.data_mut(env, this)?
            .set_color32(Color::from_argb(a, r, g, b));
        Ok(())
    }

    /// Get style: 0=fill, 1=stroke, `2=stroke_and_fill`.
    ///
    /// # Errors
    ///
    /// When called on an object of another class.
    #[napi]
    pub fn get_style(&self, env: Env, this: This) -> Result<u32> {
        Ok(match self.data(env, this)?.style() {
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
    pub fn set_style(&mut self, env: Env, this: This, style: u32) -> Result<()> {
        let paint = self.data_mut(env, this)?;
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
    pub fn get_stroke_width(&self, env: Env, this: This) -> Result<f64> {
        Ok(to_f64(self.data(env, this)?.stroke_width()))
    }

    /// Set stroke width.
    ///
    /// # Errors
    ///
    /// When called on an object of another class.
    #[napi]
    pub fn set_stroke_width(&mut self, env: Env, this: This, width: f64) -> Result<()> {
        self.data_mut(env, this)?.set_stroke_width(to_f32(width));
        Ok(())
    }

    /// Get anti-aliasing state.
    ///
    /// # Errors
    ///
    /// When called on an object of another class.
    #[napi]
    pub fn get_anti_alias(&self, env: Env, this: This) -> Result<bool> {
        Ok(self.data(env, this)?.is_anti_alias())
    }

    /// Set anti-aliasing.
    ///
    /// # Errors
    ///
    /// When called on an object of another class.
    #[napi]
    pub fn set_anti_alias(&mut self, env: Env, this: This, aa: bool) -> Result<()> {
        self.data_mut(env, this)?.set_anti_alias(aa);
        Ok(())
    }

    /// Get alpha (0-255).
    ///
    /// # Errors
    ///
    /// When called on an object of another class.
    #[napi]
    pub fn get_alpha(&self, env: Env, this: This) -> Result<u32> {
        Ok(u32::from(f32_to_u8_sat(
            self.data(env, this)?.alpha() * 255.0,
        )))
    }

    /// Set alpha (0-255).
    ///
    /// # Errors
    ///
    /// When called on an object of another class.
    #[napi]
    pub fn set_alpha(&mut self, env: Env, this: This, alpha: u32) -> Result<()> {
        let clamped = u8::try_from(alpha.min(255)).unwrap_or(u8::MAX);
        self.data_mut(env, this)?
            .set_alpha(f32::from(clamped) / 255.0);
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
    #[must_use]
    pub fn new() -> Self {
        Self::from_data(RsPathBuilder::new())
    }

    /// The JavaScript constructor: [`Self::new`].
    ///
    /// # Errors
    ///
    /// When called as a function on an existing object.
    #[napi(constructor)]
    pub fn construct(env: Env, this: This) -> Result<Self> {
        tag_constructed::<Self>(env, this)?;
        Ok(Self::new())
    }

    /// Move to a point.
    ///
    /// # Errors
    ///
    /// When called on an object of another class.
    #[napi(catch_unwind)]
    pub fn move_to(&mut self, env: Env, this: This, x: f64, y: f64) -> Result<&Self> {
        self.data_mut(env, this)?.move_to(to_f32(x), to_f32(y));
        Ok(self)
    }

    /// Line to a point.
    ///
    /// # Errors
    ///
    /// When called on an object of another class.
    #[napi(catch_unwind)]
    pub fn line_to(&mut self, env: Env, this: This, x: f64, y: f64) -> Result<&Self> {
        self.data_mut(env, this)?.line_to(to_f32(x), to_f32(y));
        Ok(self)
    }

    /// Quadratic bezier curve.
    ///
    /// # Errors
    ///
    /// When called on an object of another class.
    #[napi(catch_unwind)]
    pub fn quad_to(
        &mut self,
        env: Env,
        this: This,
        cx: f64,
        cy: f64,
        x: f64,
        y: f64,
    ) -> Result<&Self> {
        self.data_mut(env, this)?
            .quad_to(to_f32(cx), to_f32(cy), to_f32(x), to_f32(y));
        Ok(self)
    }

    /// Cubic bezier curve.
    ///
    /// # Errors
    ///
    /// When called on an object of another class.
    #[napi(catch_unwind)]
    #[allow(
        clippy::too_many_arguments,
        reason = "mirrors the Skia call's parameters, plus the `env` and JS `this` the class check needs"
    )]
    pub fn cubic_to(
        &mut self,
        env: Env,
        this: This,
        c1x: f64,
        c1y: f64,
        c2x: f64,
        c2y: f64,
        x: f64,
        y: f64,
    ) -> Result<&Self> {
        self.data_mut(env, this)?.cubic_to(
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
    pub fn close(&mut self, env: Env, this: This) -> Result<&Self> {
        self.data_mut(env, this)?.close();
        Ok(self)
    }

    /// Add a rectangle.
    ///
    /// # Errors
    ///
    /// When called on an object of another class.
    #[napi(catch_unwind)]
    pub fn add_rect(
        &mut self,
        env: Env,
        this: This,
        left: f64,
        top: f64,
        right: f64,
        bottom: f64,
    ) -> Result<&Self> {
        self.data_mut(env, this)?.add_rect(&RsRect::new(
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
    pub fn add_oval(
        &mut self,
        env: Env,
        this: This,
        left: f64,
        top: f64,
        right: f64,
        bottom: f64,
    ) -> Result<&Self> {
        self.data_mut(env, this)?.add_oval(&RsRect::new(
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
    pub fn add_circle(
        &mut self,
        env: Env,
        this: This,
        cx: f64,
        cy: f64,
        radius: f64,
    ) -> Result<&Self> {
        self.data_mut(env, this)?
            .add_circle(to_f32(cx), to_f32(cy), to_f32(radius));
        Ok(self)
    }

    /// Add a rounded rectangle.
    ///
    /// # Errors
    ///
    /// When called on an object of another class.
    #[napi(catch_unwind)]
    #[allow(
        clippy::too_many_arguments,
        reason = "mirrors the Skia call's parameters, plus the `env` and JS `this` the class check needs"
    )]
    pub fn add_round_rect(
        &mut self,
        env: Env,
        this: This,
        left: f64,
        top: f64,
        right: f64,
        bottom: f64,
        rx: f64,
        ry: f64,
    ) -> Result<&Self> {
        self.data_mut(env, this)?.add_round_rect(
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
    pub fn build(&self, env: Env, this: This) -> Result<ClassInstance<Path>> {
        Path::from_data(self.data(env, this)?.clone().build()).into_js(env)
    }

    /// Reset the builder.
    ///
    /// # Errors
    ///
    /// When called on an object of another class.
    #[napi(catch_unwind)]
    pub fn reset(&mut self, env: Env, this: This) -> Result<()> {
        *self.data_mut(env, this)? = RsPathBuilder::new();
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
    #[must_use]
    pub fn new() -> Self {
        Self::from_data(RsPath::new())
    }

    /// The JavaScript constructor: [`Self::new`].
    ///
    /// # Errors
    ///
    /// When called as a function on an existing object.
    #[napi(constructor)]
    pub fn construct(env: Env, this: This) -> Result<Self> {
        tag_constructed::<Self>(env, this)?;
        Ok(Self::new())
    }

    /// Check if the path is empty.
    ///
    /// # Errors
    ///
    /// When called on an object of another class.
    #[napi(catch_unwind)]
    pub fn is_empty(&self, env: Env, this: This) -> Result<bool> {
        Ok(self.data(env, this)?.is_empty())
    }

    /// Get the bounding box.
    ///
    /// # Errors
    ///
    /// When called on an object of another class.
    #[napi(catch_unwind)]
    pub fn get_bounds(&self, env: Env, this: This) -> Result<ClassInstance<Rect>> {
        let b = self.data(env, this)?.bounds();
        Rect::new(
            to_f64(b.left),
            to_f64(b.top),
            to_f64(b.right),
            to_f64(b.bottom),
        )
        .into_js(env)
    }

    /// Check if a point is inside the path.
    ///
    /// # Errors
    ///
    /// When called on an object of another class.
    #[napi(catch_unwind)]
    pub fn contains(&self, env: Env, this: This, x: f64, y: f64) -> Result<bool> {
        Ok(self
            .data(env, this)?
            .contains(RsPoint::new(to_f32(x), to_f32(y))))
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

    /// The JavaScript constructor: [`Self::new`].
    ///
    /// # Errors
    ///
    /// As [`Self::new`], and when called as a function on an existing
    /// object.
    #[napi(constructor, catch_unwind)]
    pub fn construct(env: Env, this: This, width: i32, height: i32) -> Result<Self> {
        let surface = Self::new(width, height)?;
        tag_constructed::<Self>(env, this)?;
        Ok(surface)
    }

    /// Width in pixels.
    ///
    /// # Errors
    ///
    /// When called on an object of another class.
    #[napi(getter)]
    pub fn width(&self, env: Env, this: This) -> Result<i32> {
        Ok(self.data(env, this)?.width())
    }

    /// Height in pixels.
    ///
    /// # Errors
    ///
    /// When called on an object of another class.
    #[napi(getter)]
    pub fn height(&self, env: Env, this: This) -> Result<i32> {
        Ok(self.data(env, this)?.height())
    }

    /// Clear the surface with a color.
    ///
    /// # Errors
    ///
    /// When called on an object of another class.
    #[napi(catch_unwind)]
    pub fn clear(&mut self, env: Env, this: This, color: u32) -> Result<()> {
        self.data_mut(env, this)?
            .raster_canvas()
            .clear(Color(color));
        Ok(())
    }

    /// Draw a rectangle.
    ///
    /// # Errors
    ///
    /// When called on, or passed, an object of another class.
    #[napi(catch_unwind)]
    #[allow(
        clippy::too_many_arguments,
        reason = "mirrors the Skia call's parameters, plus the `env` and JS `this` the class check needs"
    )]
    pub fn draw_rect(
        &mut self,
        env: Env,
        this: This,
        left: f64,
        top: f64,
        right: f64,
        bottom: f64,
        paint: Instance<Paint>,
    ) -> Result<()> {
        self.data_mut(env, this)?.raster_canvas().draw_rect(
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
        env: Env,
        this: This,
        cx: f64,
        cy: f64,
        radius: f64,
        paint: Instance<Paint>,
    ) -> Result<()> {
        self.data_mut(env, this)?.raster_canvas().draw_circle(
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
    #[allow(
        clippy::too_many_arguments,
        reason = "mirrors the Skia call's parameters, plus the `env` and JS `this` the class check needs"
    )]
    pub fn draw_oval(
        &mut self,
        env: Env,
        this: This,
        left: f64,
        top: f64,
        right: f64,
        bottom: f64,
        paint: Instance<Paint>,
    ) -> Result<()> {
        self.data_mut(env, this)?.raster_canvas().draw_oval(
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
    #[allow(
        clippy::too_many_arguments,
        reason = "mirrors the Skia call's parameters, plus the `env` and JS `this` the class check needs"
    )]
    pub fn draw_line(
        &mut self,
        env: Env,
        this: This,
        x0: f64,
        y0: f64,
        x1: f64,
        y1: f64,
        paint: Instance<Paint>,
    ) -> Result<()> {
        self.data_mut(env, this)?.raster_canvas().draw_line(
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
    pub fn draw_path(
        &mut self,
        env: Env,
        this: This,
        path: Instance<Path>,
        paint: Instance<Paint>,
    ) -> Result<()> {
        self.data_mut(env, this)?
            .raster_canvas()
            .draw_path(&path, &paint);
        Ok(())
    }

    /// Draw a point.
    ///
    /// # Errors
    ///
    /// When called on, or passed, an object of another class.
    #[napi(catch_unwind)]
    pub fn draw_point(
        &mut self,
        env: Env,
        this: This,
        x: f64,
        y: f64,
        paint: Instance<Paint>,
    ) -> Result<()> {
        self.data_mut(env, this)?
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
    pub fn get_pixels(&self, env: Env, this: This) -> Result<Buffer> {
        let mut pixels = self.data(env, this)?.pixels().to_vec();
        skia_rs_canvas::simd::unpremultiply_span(&mut pixels);
        Ok(Buffer::from(pixels))
    }

    /// Get row bytes.
    ///
    /// # Errors
    ///
    /// When called on an object of another class.
    #[napi(catch_unwind)]
    pub fn get_row_bytes(&self, env: Env, this: This) -> Result<u32> {
        Ok(u32::try_from(self.data(env, this)?.row_bytes()).unwrap_or(u32::MAX))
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
        checked_surface_dimensions, class_type_tag, copy_seed, f32_to_u8_sat, style_from_code,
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
    fn class_type_tags_are_unique_and_name_this_copy() {
        let tags = [
            class_type_tag::<Point>(),
            class_type_tag::<Rect>(),
            class_type_tag::<Matrix>(),
            class_type_tag::<Paint>(),
            class_type_tag::<PathBuilder>(),
            class_type_tag::<Path>(),
            class_type_tag::<Surface>(),
        ];
        for (i, a) in tags.iter().enumerate() {
            assert!(
                tags[i + 1..].iter().all(|b| a != b),
                "type tag {i} is reused"
            );
        }
        // Stable within a copy, and derived from this copy's seed (whose
        // address differs between two loaded copies of the addon).
        assert_eq!(class_type_tag::<Point>(), tags[0]);
        assert!(tags.iter().all(|t| t.lower == copy_seed().0));
        assert_ne!(copy_seed().0, 0);
    }

    #[test]
    fn data_rejects_an_object_of_another_class() {
        // What napi-derive hands a `Rect` getter called on a `Point`: the
        // Point's header viewed as a Rect's (same layout).
        let point = Point::new(1.0, 2.0);
        let as_rect = std::ptr::from_ref(&point).cast::<Rect>();
        // SAFETY: every class is a `Native` header of the same layout.
        let err = unsafe { &*as_rect }.header_data().err().expect("rejected");
        assert_eq!(err.reason, "Expected a Rect object");
        assert_eq!(
            point.header_data().map(|p| (p.x, p.y)).ok(),
            Some((1.0, 2.0))
        );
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
