//! C FFI bindings for skia-rs.
//!
//! This crate provides C-compatible bindings for use from other languages.
//! It exposes a C API that mirrors the Skia C API for drop-in compatibility.
//!
//! # Safety
//!
//! All FFI functions are inherently unsafe. Callers must ensure:
//! - Pointers are valid and non-null (unless explicitly documented otherwise)
//! - Proper lifetime management (using the appropriate `_unref` functions)
//! - Thread safety requirements are followed (see below)
//!
//! Every exported `sk_*` function wraps its body in `catch_panic` /
//! `catch_panic_void` so that a Rust panic can never unwind into C. If a
//! panic is caught the function returns a default value (null pointer, zero,
//! `false`, identity matrix, etc.) and sets a **per-thread** flag readable
//! via [`sk_last_call_panicked`] (query it on the same thread that made the
//! call).
//!
//! This guarantee requires the crate to be compiled with `panic = "unwind"`.
//! Building it with `panic = "abort"` is a compile error, because every
//! Rust panic would then kill the host process instead of being caught.
//!
//! # Reference Counting
//!
//! Objects follow Skia's reference counting model:
//! - Objects are created with a reference count of 1
//! - `sk_*_ref()` increments the reference count
//! - `sk_*_unref()` decrements the reference count and frees when it reaches 0
//! - Use `sk_refcnt_get_count()` to query the current count
//!
//! Reference counting operations (`ref`/`unref`) are **thread-safe** and use
//! atomic operations internally. The generic [`sk_refcnt_get_count`] /
//! [`sk_refcnt_is_unique`] entry points perform a magic-tag check *after*
//! reading the first 4 bytes at the pointer, so passing a pointer to a
//! *live, non-refcounted* allocation of at least 4 bytes returns 0 instead
//! of a bogus refcount. This is a best-effort heuristic, not a memory-safety
//! guarantee: `ptr` must still be null or a pointer to a valid allocation of
//! at least `size_of::<RefCountedHeader>()` bytes — passing a dangling,
//! freed, unaligned, or too-short pointer is still undefined behavior, same
//! as any other FFI entry point in this crate.
//!
//! # ABI Initialization
//!
//! Callers **must** invoke [`sk_init`] once at startup, passing the major /
//! minor version the client was compiled against. `sk_init` returns `false`
//! if the versions are incompatible; the caller should then abort rather
//! than calling any other `sk_*` function.

#![warn(missing_docs)]
#![warn(clippy::all)]
#![allow(clippy::missing_safety_doc)]
#![allow(unsafe_op_in_unsafe_fn)]
#![allow(non_camel_case_types)] // FFI types follow C naming conventions

pub mod abi;

// `catch_unwind` cannot catch anything under `panic = "abort"`, which would
// silently turn the documented "a Rust panic never unwinds into (or aborts)
// the C host" guarantee into a process abort. Refuse to build that way.
#[cfg(panic = "abort")]
compile_error!(
    "skia-rs-ffi must be built with `panic = \"unwind\"`: its panic-catching \
     FFI boundary (`catch_panic`) cannot work under `panic = \"abort\"`"
);

use std::cell::Cell;
use std::ffi::{c_char, c_void};
use std::panic::{self, AssertUnwindSafe};
use std::ptr;
use std::slice;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};

// =============================================================================
// Panic Catching Infrastructure
// =============================================================================

thread_local! {
    /// Per-thread flag indicating that an FFI call made on this thread
    /// panicked since the flag was last read.
    ///
    /// The flag is read-and-clear. Callers query it via
    /// [`sk_last_call_panicked`] immediately after an FFI call, on the same
    /// thread, to detect panic recovery. It is thread-local so one thread's
    /// query can never observe (or swallow) another thread's panic.
    static LAST_PANIC: Cell<bool> = const { Cell::new(false) };
}

/// Record that an FFI call on the current thread panicked.
fn note_panic() {
    // `try_with` so a panic during thread teardown cannot itself panic.
    let _ = LAST_PANIC.try_with(|flag| flag.set(true));
}

/// Check if an FFI call made **on the calling thread** panicked since the
/// last time this function was called on that thread.
///
/// Returns true if a panic occurred, false otherwise.
/// Reading this flag clears it.
#[unsafe(no_mangle)]
pub extern "C" fn sk_last_call_panicked() -> bool {
    LAST_PANIC
        .try_with(|flag| flag.replace(false))
        .unwrap_or(false)
}

/// Catch panics and return a default value if one occurs.
#[inline]
fn catch_panic<T: Default, F: FnOnce() -> T>(f: F) -> T {
    panic::catch_unwind(AssertUnwindSafe(f)).unwrap_or_else(|_| {
        note_panic();
        T::default()
    })
}

/// Catch panics in void-returning functions.
#[inline]
fn catch_panic_void<F: FnOnce()>(f: F) {
    if panic::catch_unwind(AssertUnwindSafe(f)).is_err() {
        note_panic();
    }
}

// =============================================================================
// Input validation helpers
// =============================================================================

/// Borrow `len` elements starting at `ptr` as a slice, or `None` if the
/// pointer/length pair can be rejected up front.
///
/// Every caller-supplied `(pointer, count)` pair in this crate goes through
/// this helper instead of calling [`slice::from_raw_parts`] directly, so the
/// cheap-to-detect misuse cases fail cleanly rather than being undefined
/// behavior at slice construction:
///
/// - a null `ptr` (even with `len == 0`),
/// - a `ptr` that is not aligned for `T`,
/// - a `len` whose byte size exceeds `isize::MAX` (e.g. `(size_t)-1` from an
///   unchecked error return, or a negative `int` converted to `size_t`).
///
/// # Safety
/// If the checks above pass, `ptr` must point to `len` consecutive,
/// initialized `T` values that stay valid and unmodified for `'a`.
unsafe fn checked_slice<'a, T>(ptr: *const T, len: usize) -> Option<&'a [T]> {
    if ptr.is_null() || !ptr.is_aligned() {
        return None;
    }
    let max_len = isize::MAX.unsigned_abs() / std::mem::size_of::<T>().max(1);
    if len > max_len {
        return None;
    }
    Some(slice::from_raw_parts(ptr, len))
}

/// Largest pixel-buffer byte size (`width * height * 4`) the FFI will ask
/// the raster backend to allocate.
///
/// The limit is `i32::MAX` bytes (just under 2 GiB), mirroring the 32-bit
/// byte-size limit upstream Skia applies to raster allocations. Requests
/// above it return null instead of attempting an allocation whose failure
/// would abort the host process.
pub const SK_MAX_PIXEL_BYTES: usize = 0x7FFF_FFFF;

/// Return true if a `width` x `height` 32-bit-per-pixel raster allocation is
/// acceptable: both dimensions strictly positive and the total byte size
/// (computed with checked arithmetic) no larger than [`SK_MAX_PIXEL_BYTES`].
fn pixel_dimensions_ok(width: i32, height: i32) -> bool {
    let (Ok(w), Ok(h)) = (usize::try_from(width), usize::try_from(height)) else {
        return false;
    };
    if w == 0 || h == 0 {
        return false;
    }
    w.checked_mul(4)
        .and_then(|row| row.checked_mul(h))
        .is_some_and(|bytes| bytes <= SK_MAX_PIXEL_BYTES)
}

// =============================================================================
// Reference Counting Infrastructure
// =============================================================================

/// Magic tag embedded at the head of every [`RefCounted<T>`] instance.
///
/// The generic [`sk_refcnt_get_count`] / [`sk_refcnt_is_unique`] entry points
/// validate this tag before dereferencing the refcount field. That lets them
/// reject bogus pointers (e.g. a `Box<Paint>` that was created outside the
/// refcount wrapper) without reading arbitrary memory.
const REFCOUNT_TAG: u32 = 0x534B_5231; // "SKR1"

/// Reference counted wrapper for FFI objects.
///
/// This provides Skia-compatible reference counting semantics:
/// - Created with refcount of 1
/// - `ref()` increments
/// - `unref()` decrements and frees when 0
///
/// Layout (fixed, `repr(C)`):
///
/// | offset | bytes | field       |
/// |--------|-------|-------------|
/// | 0      | 4     | `tag`       |
/// | 4      | 4     | `refcnt`    |
/// | 8      | ..    | `value`     |
///
/// The refcount lives at offset 4 (not 0) so that callers who rely on the
/// "all refcounted types start with `AtomicU32`" idiom get a hard type-check
/// via the tag instead of a silent misread.
///
/// cbindgen:no-export
#[repr(C)]
pub struct RefCounted<T> {
    /// Magic tag — must equal [`REFCOUNT_TAG`].
    tag: u32,
    /// Reference count.
    refcnt: AtomicU32,
    /// The wrapped value.
    value: T,
}

impl<T> RefCounted<T> {
    /// Create a new reference counted object with refcount of 1.
    pub fn new(value: T) -> *mut Self {
        Box::into_raw(Box::new(Self {
            tag: REFCOUNT_TAG,
            refcnt: AtomicU32::new(1),
            value,
        }))
    }

    /// Increment the reference count.
    ///
    /// The count saturates at `u32::MAX` instead of wrapping to 0: an object
    /// whose count reaches `u32::MAX` becomes immortal (further `ref`/`unref`
    /// calls leave the count untouched), trading a leak for what would
    /// otherwise be a premature free and use-after-free.
    ///
    /// # Safety
    /// Pointer must be null or point to a live `RefCounted<T>`.
    pub unsafe fn ref_ptr(ptr: *mut Self) {
        let Some(refcnt) = Self::count_of(ptr) else {
            return;
        };
        // A plain compare-exchange loop (rather than `fetch_add`) so a
        // saturated count is left untouched instead of wrapping.
        let mut current = refcnt.load(Ordering::Relaxed);
        while let Some(next) = current.checked_add(1) {
            match refcnt.compare_exchange_weak(current, next, Ordering::Relaxed, Ordering::Relaxed)
            {
                Ok(_) => break,
                Err(observed) => current = observed,
            }
        }
    }

    /// The reference count of the object at `ptr`, or `None` if `ptr` is
    /// null.
    ///
    /// Only the count field is borrowed, through a field projection of the
    /// raw pointer: no reference to the object as a whole, or to its value,
    /// is created. Counting references therefore never conflicts with a
    /// pointer into the value that is held elsewhere (a locked canvas holds
    /// one into its surface's pixels).
    ///
    /// # Safety
    /// Pointer must be null or point to a live `RefCounted<T>`.
    unsafe fn count_of<'a>(ptr: *const Self) -> Option<&'a AtomicU32> {
        if ptr.is_null() {
            return None;
        }
        debug_assert_eq!(
            (&raw const (*ptr).tag).read(),
            REFCOUNT_TAG,
            "sk refcount tag corrupted"
        );
        // A borrow of the one field, through the raw pointer.
        Some(&(*ptr).refcnt)
    }

    /// Decrement the reference count and free if it reaches 0.
    ///
    /// Returns true if the object was freed. A saturated count (see
    /// [`ref_ptr`](Self::ref_ptr)) is left untouched and never frees.
    ///
    /// # Safety
    /// Pointer must be null or point to a live `RefCounted<T>`; the caller
    /// must own one of its references.
    pub unsafe fn unref_ptr(ptr: *mut Self) -> bool {
        let Some(refcnt) = Self::count_of(ptr) else {
            return false;
        };
        // A saturated (immortal) count is never decremented; see `ref_ptr`.
        // AcqRel on success ensures proper synchronization with the free.
        let mut current = refcnt.load(Ordering::Acquire);
        loop {
            if current == u32::MAX || current == 0 {
                return false;
            }
            match refcnt.compare_exchange_weak(
                current,
                current - 1,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => break,
                Err(observed) => current = observed,
            }
        }
        if current == 1 {
            // Last reference, drop the box
            drop(Box::from_raw(ptr));
            true
        } else {
            false
        }
    }

    /// Get the current reference count.
    ///
    /// # Safety
    /// Pointer must be valid and non-null.
    pub unsafe fn get_count(ptr: *const Self) -> u32 {
        Self::count_of(ptr).map_or(0, |refcnt| refcnt.load(Ordering::Relaxed))
    }

    /// Check if this is the only reference.
    ///
    /// # Safety
    /// Pointer must be valid and non-null.
    pub unsafe fn is_unique(ptr: *const Self) -> bool {
        Self::get_count(ptr) == 1
    }

    /// Get a reference to the inner value.
    ///
    /// # Safety
    /// Pointer must be valid and non-null.
    pub unsafe fn get_ref<'a>(ptr: *const Self) -> Option<&'a T> {
        ptr.as_ref().map(|rc| &rc.value)
    }

    /// Get a mutable reference to the inner value.
    ///
    /// # Safety
    /// Pointer must be valid and non-null.
    /// Caller must ensure exclusive access.
    pub unsafe fn get_mut<'a>(ptr: *mut Self) -> Option<&'a mut T> {
        ptr.as_mut().map(|rc| &mut rc.value)
    }
}

// =============================================================================
// Reference Counting C API
// =============================================================================

/// Opaque reference counted object type.
pub type sk_refcnt_t = c_void;

/// Tag-validating view of the shared refcount header.
///
/// Every [`RefCounted<T>`] starts with `{ tag: u32, refcnt: AtomicU32 }`.
/// The generic entry points below match this layout to peek at the refcount
/// without knowing `T`.
#[repr(C)]
struct RefCountedHeader {
    tag: u32,
    refcnt: AtomicU32,
}

/// Get the reference count of an object.
///
/// Returns 0 if the pointer is null or fails the tag check. The tag check
/// is a best-effort heuristic against passing a non-refcounted pointer, not
/// a memory-safety guarantee: `ptr` must still be null or point to a valid
/// allocation of at least `size_of::<RefCountedHeader>()` readable bytes.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sk_refcnt_get_count(ptr: *const sk_refcnt_t) -> u32 {
    catch_panic(|| {
        if ptr.is_null() {
            return 0;
        }
        let header = &*ptr.cast::<RefCountedHeader>();
        if header.tag != REFCOUNT_TAG {
            return 0;
        }
        header.refcnt.load(Ordering::Relaxed)
    })
}

/// Check if an object has only one reference (is unique).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sk_refcnt_is_unique(ptr: *const sk_refcnt_t) -> bool {
    sk_refcnt_get_count(ptr) == 1
}

// Re-export types for FFI
use skia_rs_canvas::{ClipOp, PictureRef, PixelBuffer, Surface};
use skia_rs_core::{
    AlphaType, Color, Color4f, ColorSpace, ColorType, IPoint, IRect, ISize, IccProfile, ImageInfo,
    Matrix, Matrix44, Point, Rect, Region, RegionOp, Scalar, Size,
};
use skia_rs_paint::{
    BlendMode, BlurMaskFilter, BlurStyle, ColorFilterRef, ColorMatrixFilter, ImageFilterRef,
    LinearGradient, MaskFilterRef, Paint, RadialGradient, ShaderRef, Style, SweepGradient,
    TileMode,
};
use skia_rs_path::{
    DashEffect, FillType, Path, PathBuilder, PathEffectRef, TrimEffect, TrimMode, Verb,
};
use skia_rs_text::{Font, TextBlob, Typeface, TypefaceRef};

// =============================================================================
// Type Definitions
// =============================================================================

/// Clip operation for canvas clipping functions.
///
/// Numeric values match upstream `SkClipOp` (`include/core/SkClipOp.h`):
/// `kDifference = 0`, `kIntersect = 1`. These constants are exposed to C as
/// plain `uint32_t` (see [`sk_clip_op_t`]) rather than a Rust-repr enum
/// parameter, because an out-of-range value received directly into a Rust
/// `#[repr(u32)] enum` parameter is undefined behavior; functions that take
/// a clip op decode the raw integer via `decode_clip_op` instead.
#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SkClipOp {
    /// Subtract the new region from the existing clip (difference).
    Difference = 0,
    /// Intersect the existing clip with the new region.
    Intersect = 1,
}

/// C ABI type for [`SkClipOp`].
///
/// Functions taking a clip op accept this raw `uint32_t` and decode it via
/// `decode_clip_op`, rejecting out-of-range values instead of constructing
/// an invalid Rust enum from C.
pub type sk_clip_op_t = u32;

/// Decode a raw `sk_clip_op_t` into [`ClipOp`]. Returns `None` for any value
/// other than the two defined by upstream `SkClipOp`.
const fn decode_clip_op(v: sk_clip_op_t) -> Option<ClipOp> {
    match v {
        0 => Some(ClipOp::Difference),
        1 => Some(ClipOp::Intersect),
        _ => None,
    }
}

/// Region operation for region manipulation functions.
///
/// Numeric values match upstream `SkRegion::Op` (`include/core/SkRegion.h`).
/// Exposed to C as a raw `uint32_t` (see [`sk_region_op_t`]) and decoded via
/// `decode_region_op`, which rejects out-of-range values.
#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SkRegionOp {
    /// Subtract the operand from the target.
    Difference = 0,
    /// Intersect target and operand.
    Intersect = 1,
    /// Union target and operand.
    Union = 2,
    /// Exclusive-or target and operand.
    Xor = 3,
    /// Subtract target from operand (reverse difference).
    ReverseDifference = 4,
    /// Replace target with operand.
    Replace = 5,
}

/// C ABI type for [`SkRegionOp`]; see `decode_region_op`.
pub type sk_region_op_t = u32;

/// Decode a raw `sk_region_op_t` into [`RegionOp`]. Returns `None` for any
/// out-of-range value.
const fn decode_region_op(v: sk_region_op_t) -> Option<RegionOp> {
    match v {
        0 => Some(RegionOp::Difference),
        1 => Some(RegionOp::Intersect),
        2 => Some(RegionOp::Union),
        3 => Some(RegionOp::Xor),
        4 => Some(RegionOp::ReverseDifference),
        5 => Some(RegionOp::Replace),
        _ => None,
    }
}

/// Trim path effect mode.
///
/// Numeric values match upstream `SkTrimPathEffect::Mode`
/// (`include/effects/SkTrimPathEffect.h`): `kNormal = 0`, `kInverted = 1`.
/// Exposed to C as a raw `uint32_t` (see [`sk_trim_mode_t`]) and decoded via
/// `decode_trim_mode`, which rejects out-of-range values.
#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SkTrimMode {
    /// Normal trim: keep segment from start to end.
    Normal = 0,
    /// Inverted trim: discard segment from start to end.
    Inverted = 1,
}

/// C ABI type for [`SkTrimMode`]; see `decode_trim_mode`.
pub type sk_trim_mode_t = u32;

/// Decode a raw `sk_trim_mode_t` into [`TrimMode`]. Returns `None` for any
/// out-of-range value.
const fn decode_trim_mode(v: sk_trim_mode_t) -> Option<TrimMode> {
    match v {
        0 => Some(TrimMode::Normal),
        1 => Some(TrimMode::Inverted),
        _ => None,
    }
}

/// C-compatible point structure.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct sk_point_t {
    /// X coordinate.
    pub x: f32,
    /// Y coordinate.
    pub y: f32,
}

/// C-compatible integer point structure.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct sk_ipoint_t {
    /// X coordinate.
    pub x: i32,
    /// Y coordinate.
    pub y: i32,
}

/// C-compatible size structure.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct sk_size_t {
    /// Width.
    pub width: f32,
    /// Height.
    pub height: f32,
}

/// C-compatible integer size structure.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct sk_isize_t {
    /// Width.
    pub width: i32,
    /// Height.
    pub height: i32,
}

/// C-compatible rectangle structure.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct sk_rect_t {
    /// Left edge.
    pub left: f32,
    /// Top edge.
    pub top: f32,
    /// Right edge.
    pub right: f32,
    /// Bottom edge.
    pub bottom: f32,
}

/// C-compatible integer rectangle structure.
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct sk_irect_t {
    /// Left edge.
    pub left: i32,
    /// Top edge.
    pub top: i32,
    /// Right edge.
    pub right: i32,
    /// Bottom edge.
    pub bottom: i32,
}

/// C-compatible matrix structure.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct sk_matrix_t {
    /// Matrix values (row-major).
    pub values: [f32; 9],
}

impl Default for sk_matrix_t {
    fn default() -> Self {
        Self {
            values: [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
        }
    }
}

/// C-compatible image info structure.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct sk_imageinfo_t {
    /// Width.
    pub width: i32,
    /// Height.
    pub height: i32,
    /// Color type.
    pub color_type: u32,
    /// Alpha type.
    pub alpha_type: u32,
}

/// C-compatible 4-component color (float RGBA).
#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct sk_color4f_t {
    /// Red.
    pub r: f32,
    /// Green.
    pub g: f32,
    /// Blue.
    pub b: f32,
    /// Alpha.
    pub a: f32,
}

/// C-compatible color (ARGB packed).
pub type sk_color_t = u32;

// =============================================================================
// Conversion helpers
// =============================================================================

impl From<Point> for sk_point_t {
    fn from(p: Point) -> Self {
        Self { x: p.x, y: p.y }
    }
}

impl From<sk_point_t> for Point {
    fn from(p: sk_point_t) -> Self {
        Self::new(p.x, p.y)
    }
}

impl From<Rect> for sk_rect_t {
    fn from(r: Rect) -> Self {
        Self {
            left: r.left,
            top: r.top,
            right: r.right,
            bottom: r.bottom,
        }
    }
}

impl From<sk_rect_t> for Rect {
    fn from(r: sk_rect_t) -> Self {
        Self::new(r.left, r.top, r.right, r.bottom)
    }
}

impl From<Matrix> for sk_matrix_t {
    fn from(m: Matrix) -> Self {
        Self { values: m.values }
    }
}

impl From<sk_matrix_t> for Matrix {
    fn from(m: sk_matrix_t) -> Self {
        Self { values: m.values }
    }
}

impl From<Color4f> for sk_color4f_t {
    fn from(c: Color4f) -> Self {
        Self {
            r: c.r,
            g: c.g,
            b: c.b,
            a: c.a,
        }
    }
}

impl From<sk_color4f_t> for Color4f {
    fn from(c: sk_color4f_t) -> Self {
        Self::new(c.r, c.g, c.b, c.a)
    }
}

/// Decode a raw `sk_color_type_t` into [`ColorType`], matching upstream
/// `SkColorType` numbering (`include/core/SkColorType.h`): `kUnknown = 0`,
/// `kAlpha_8 = 1`, `kRGB_565 = 2`, `kARGB_4444 = 3`, `kRGBA_8888 = 4`,
/// `kRGB_888x = 5`, `kBGRA_8888 = 6`, `kRGBA_1010102 = 7`,
/// `kBGRA_1010102 = 8`, `kRGB_101010x = 9`, `kBGR_101010x = 10`,
/// `kGray_8 = 14`, `kRGBA_F16Norm = 15`, `kRGBA_F16 = 16`,
/// `kRGBA_F32 = 18`, `kSRGBA_8888 = 26`, `kR8_unorm = 27`. Any value that
/// upstream defines but this crate's [`ColorType`] has no representation
/// for (and any wholly unknown value) returns `None` — never a silent
/// fallback to RGBA.
const fn decode_color_type(v: u32) -> Option<ColorType> {
    match v {
        0 => Some(ColorType::Unknown),
        1 => Some(ColorType::Alpha8),
        2 => Some(ColorType::Rgb565),
        3 => Some(ColorType::Argb4444),
        4 => Some(ColorType::Rgba8888),
        5 => Some(ColorType::Rgb888x),
        6 => Some(ColorType::Bgra8888),
        7 => Some(ColorType::Rgba1010102),
        8 => Some(ColorType::Bgra1010102),
        9 => Some(ColorType::Rgb101010x),
        10 => Some(ColorType::Bgr101010x),
        14 => Some(ColorType::Gray8),
        15 => Some(ColorType::RgbaF16Norm),
        16 => Some(ColorType::RgbaF16),
        18 => Some(ColorType::RgbaF32),
        26 => Some(ColorType::Srgba8888),
        // `ColorType::R8Unorm` (15) is mislabeled "8-bit palette index" in
        // skia-rs-core; `R8Unorm2` (22) is the true single-red-channel
        // format matching upstream `kR8_unorm`.
        27 => Some(ColorType::R8Unorm2),
        _ => None,
    }
}

/// Decode a raw alpha type value into [`AlphaType`]. Returns `None` for any
/// out-of-range value instead of silently coercing it.
const fn decode_alpha_type(v: u32) -> Option<AlphaType> {
    match v {
        0 => Some(AlphaType::Unknown),
        1 => Some(AlphaType::Opaque),
        2 => Some(AlphaType::Premul),
        3 => Some(AlphaType::Unpremul),
        _ => None,
    }
}

/// Decode a raw tile mode value into [`TileMode`]. Returns `None` for any
/// out-of-range value instead of silently coercing it.
const fn decode_tile_mode(v: u32) -> Option<TileMode> {
    match v {
        0 => Some(TileMode::Clamp),
        1 => Some(TileMode::Repeat),
        2 => Some(TileMode::Mirror),
        3 => Some(TileMode::Decal),
        _ => None,
    }
}

// =============================================================================
// ABI initialization
// =============================================================================

static INIT_OK: AtomicBool = AtomicBool::new(false);

/// Initialize the library and verify ABI compatibility.
///
/// C clients must call this once, before any other `sk_*` function, passing
/// the major/minor version they were compiled against. Returns `true` if the
/// linked library is compatible. If `false`, the caller must not call any
/// other `sk_*` function — behavior is undefined.
///
/// Calling `sk_init` twice with compatible values is a no-op.
#[unsafe(no_mangle)]
pub extern "C" fn sk_init(major: u32, minor: u32) -> bool {
    if abi::sk_abi_is_compatible(major, minor) {
        INIT_OK.store(true, Ordering::SeqCst);
        true
    } else {
        false
    }
}

/// Check whether [`sk_init`] has been called successfully.
#[unsafe(no_mangle)]
pub extern "C" fn sk_is_initialized() -> bool {
    INIT_OK.load(Ordering::SeqCst)
}

// =============================================================================
// Surface API (Reference Counted)
// =============================================================================

/// Reference counted surface type.
pub type sk_surface_t = RefCounted<Surface>;

/// Create a new raster surface.
///
/// Returns a surface with refcount of 1, or null on failure. Fails (returns
/// null) if either dimension is not strictly positive or if
/// `width * height * 4` exceeds [`SK_MAX_PIXEL_BYTES`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sk_surface_new_raster(width: i32, height: i32) -> *mut sk_surface_t {
    catch_panic(|| {
        if !pixel_dimensions_ok(width, height) {
            return ptr::null_mut();
        }
        Surface::new_raster_n32_premul(width, height).map_or(ptr::null_mut(), RefCounted::new)
    })
}

/// Create a raster surface with specific image info.
///
/// Returns a surface with refcount of 1, or null on failure. Fails (returns
/// null) if `info` is null, the color/alpha type is unknown or unsupported,
/// either dimension is not strictly positive, or `width * height * 4`
/// exceeds [`SK_MAX_PIXEL_BYTES`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sk_surface_new_raster_with_info(
    info: *const sk_imageinfo_t,
) -> *mut sk_surface_t {
    catch_panic(|| {
        if info.is_null() {
            return ptr::null_mut();
        }

        let info = &*info;
        if !pixel_dimensions_ok(info.width, info.height) {
            return ptr::null_mut();
        }
        let Some(color_type) = decode_color_type(info.color_type) else {
            return ptr::null_mut();
        };
        let Some(alpha_type) = decode_alpha_type(info.alpha_type) else {
            return ptr::null_mut();
        };
        let Ok(img_info) = ImageInfo::new(info.width, info.height, color_type, alpha_type) else {
            return ptr::null_mut();
        };

        Surface::new_raster(&img_info, None).map_or(ptr::null_mut(), RefCounted::new)
    })
}

/// Increment the reference count of a surface.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sk_surface_ref(surface: *mut sk_surface_t) {
    catch_panic_void(|| RefCounted::ref_ptr(surface));
}

/// Decrement the reference count of a surface.
///
/// Frees the surface when the count reaches 0. A canvas acquired via
/// [`sk_surface_lock_canvas`] holds its own reference on the surface, so
/// unref'ing the surface while a canvas is still outstanding is safe: the
/// surface stays alive until that canvas is released.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sk_surface_unref(surface: *mut sk_surface_t) {
    catch_panic_void(|| {
        if RefCounted::unref_ptr(surface) {
            // The surface was freed — drop any stale lock entry so its
            // address can be safely reused by a future allocation.
            locked_surface_set().remove(&(surface as usize));
        }
    });
}

/// Get the reference count of a surface.
///
/// A canvas locked with [`sk_surface_lock_canvas`] holds one reference
/// until [`sk_canvas_release`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sk_surface_get_refcnt(surface: *const sk_surface_t) -> u32 {
    catch_panic(|| RefCounted::get_count(surface))
}

/// Check if the surface has only one reference.
///
/// A locked canvas holds a reference, so this is false while one is
/// locked.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sk_surface_is_unique(surface: *const sk_surface_t) -> bool {
    catch_panic(|| RefCounted::is_unique(surface))
}

/// What the `sk_surface_*` readers need of a surface: its declared format
/// and its pixels.
struct SurfaceView<'a> {
    /// The surface's declared image info.
    info: ImageInfo,
    /// The surface's pixels (physically premultiplied RGBA).
    pixels: &'a [u8],
    /// Bytes per pixel row.
    row_bytes: usize,
}

/// Run `read` on a view of `surface`; `None` if `surface` is null.
///
/// While the surface is locked by [`sk_surface_lock_canvas`] the canvas
/// owns the only pointer into it. The view is then borrowed from that same
/// pointer (kept in the locked-surfaces registry) instead of from the
/// surface handle, so that reading a locked surface never creates a
/// reference that competes with the canvas's.
///
/// # Safety
/// `surface` must be null or a live surface handle, and no draw on its
/// locked canvas may run concurrently.
unsafe fn with_surface_view<R>(
    surface: *const sk_surface_t,
    read: impl FnOnce(&SurfaceView<'_>) -> R,
) -> Option<R> {
    if surface.is_null() {
        return None;
    }
    let locked = locked_surface_set().get(&(surface as usize)).cloned();
    if let Some(locked) = locked {
        // SAFETY: the entry exists only while the canvas that registered it
        // is alive, and that canvas keeps the surface (and so this buffer)
        // alive. A shared reborrow of the canvas's own pointer leaves the
        // pointer usable afterwards.
        let buffer: &PixelBuffer = &*locked.buffer;
        return Some(read(&SurfaceView {
            info: locked.info,
            pixels: &buffer.pixels,
            row_bytes: buffer.stride,
        }));
    }
    let s = RefCounted::get_ref(surface)?;
    Some(read(&SurfaceView {
        info: s.info().clone(),
        pixels: s.pixels(),
        row_bytes: s.row_bytes(),
    }))
}

/// Get the width of a surface.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sk_surface_get_width(surface: *const sk_surface_t) -> i32 {
    catch_panic(|| with_surface_view(surface, |view| view.info.width()).unwrap_or(0))
}

/// Get the height of a surface.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sk_surface_get_height(surface: *const sk_surface_t) -> i32 {
    catch_panic(|| with_surface_view(surface, |view| view.info.height()).unwrap_or(0))
}

/// Get the pixel data from a surface (unsynchronized borrow).
///
/// The underlying buffer physically stores **premultiplied** pixels in
/// **RGBA byte order**, regardless of the surface's declared alpha/color
/// type, and a borrowed pointer cannot be converted in place without
/// mutating the surface's own storage. Surfaces whose declared format does
/// not match that physical layout — `alpha_type = Unpremul` or
/// `color_type = BGRA_8888` — are therefore rejected (returns `false`); use
/// [`sk_surface_read_pixels`] instead, which copies out and converts as
/// needed.
///
/// **Lifetime:** the pointer returned via `out_pixels` is only valid for as
/// long as `surface` remains allocated AND is not mutated. Any subsequent
/// drawing call on this surface (e.g. [`sk_surface_draw_rect`]) may move
/// or resize the underlying buffer, invalidating the pointer. Callers that
/// need a stable snapshot should copy out via [`sk_surface_read_pixels`].
///
/// May be called while the surface is locked by [`sk_surface_lock_canvas`];
/// the pointer must then not be read during a draw on that canvas.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sk_surface_peek_pixels(
    surface: *const sk_surface_t,
    out_pixels: *mut *const u8,
    out_row_bytes: *mut usize,
) -> bool {
    catch_panic(|| {
        if out_pixels.is_null() || out_row_bytes.is_null() {
            return false;
        }

        with_surface_view(surface, |view| {
            let info = &view.info;
            if info.alpha_type == AlphaType::Unpremul || info.color_type == ColorType::Bgra8888 {
                // The borrowed buffer is physically premultiplied RGBA; we
                // cannot hand back unpremultiplied or BGRA-ordered bytes
                // without copying.
                return false;
            }
            *out_pixels = view.pixels.as_ptr();
            *out_row_bytes = view.row_bytes;
            true
        })
        .unwrap_or(false)
    })
}

/// Copy the pixel data from a surface into a caller-owned buffer.
///
/// Safer than [`sk_surface_peek_pixels`] — the caller owns the destination
/// buffer and does not need to track the surface's lifetime.
///
/// The bytes are converted to match the surface's declared format: for
/// surfaces created with `alpha_type = Unpremul`, the copied pixels are
/// unpremultiplied, and for surfaces created with `color_type = BGRA_8888`
/// the red and blue channels are swapped into BGRA byte order, before being
/// written to `dst`; otherwise the raw premultiplied RGBA bytes are copied
/// as-is.
///
/// Returns the number of bytes written, or 0 on failure (null surface,
/// null/undersized destination buffer).
///
/// May be called while the surface is locked by [`sk_surface_lock_canvas`]:
/// it then copies what the canvas has drawn into the surface so far
/// (content of layers still open is not in the surface yet).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sk_surface_read_pixels(
    surface: *const sk_surface_t,
    dst: *mut u8,
    dst_len: usize,
) -> usize {
    catch_panic(|| {
        if dst.is_null() {
            return 0;
        }
        with_surface_view(surface, |view| {
            let src = view.pixels;
            if dst_len < src.len() {
                return 0;
            }
            let unpremul = view.info.alpha_type == AlphaType::Unpremul;
            let bgra = view.info.color_type == ColorType::Bgra8888;
            if unpremul || bgra {
                // Convert in an owned copy so no `&mut [u8]` is ever formed
                // over the caller's (possibly uninitialized) destination
                // buffer.
                let mut converted = src.to_vec();
                if unpremul {
                    skia_rs_core::unpremultiply_in_place(&mut converted);
                }
                if bgra {
                    skia_rs_core::swizzle_rb_in_place(&mut converted);
                }
                ptr::copy_nonoverlapping(converted.as_ptr(), dst, converted.len());
            } else {
                ptr::copy_nonoverlapping(src.as_ptr(), dst, src.len());
            }
            src.len()
        })
        .unwrap_or(0)
    })
}

// =============================================================================
// Paint API (Reference Counted)
// =============================================================================

/// Reference counted paint type.
pub type sk_paint_t = RefCounted<Paint>;

/// Create a new paint.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sk_paint_new() -> *mut sk_paint_t {
    catch_panic(|| RefCounted::new(Paint::new()))
}

/// Clone a paint.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sk_paint_clone(paint: *const sk_paint_t) -> *mut sk_paint_t {
    catch_panic(|| {
        RefCounted::get_ref(paint).map_or(ptr::null_mut(), |p| RefCounted::new(p.clone()))
    })
}

/// Increment the reference count of a paint.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sk_paint_ref(paint: *mut sk_paint_t) {
    catch_panic_void(|| RefCounted::ref_ptr(paint));
}

/// Decrement the reference count of a paint (alias for unref).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sk_paint_delete(paint: *mut sk_paint_t) {
    catch_panic_void(|| {
        RefCounted::unref_ptr(paint);
    });
}

/// Decrement the reference count of a paint.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sk_paint_unref(paint: *mut sk_paint_t) {
    catch_panic_void(|| {
        RefCounted::unref_ptr(paint);
    });
}

/// Get the reference count of a paint.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sk_paint_get_refcnt(paint: *const sk_paint_t) -> u32 {
    catch_panic(|| RefCounted::get_count(paint))
}

/// Set the paint color.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sk_paint_set_color(paint: *mut sk_paint_t, color: sk_color_t) {
    catch_panic_void(|| {
        if let Some(p) = RefCounted::get_mut(paint) {
            p.set_color32(Color(color));
        }
    });
}

/// Get the paint color.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sk_paint_get_color(paint: *const sk_paint_t) -> sk_color_t {
    catch_panic(|| RefCounted::get_ref(paint).map_or(0, |p| p.color32().0))
}

/// Set the paint color as float RGBA.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sk_paint_set_color4f(paint: *mut sk_paint_t, color: sk_color4f_t) {
    catch_panic_void(|| {
        if let Some(p) = RefCounted::get_mut(paint) {
            p.set_color(color.into());
        }
    });
}

/// Get the paint color as float RGBA.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sk_paint_get_color4f(paint: *const sk_paint_t) -> sk_color4f_t {
    catch_panic(|| {
        RefCounted::get_ref(paint).map_or_else(sk_color4f_t::default, |p| p.color().into())
    })
}

/// Decode a raw paint style value (upstream `SkPaint::Style`: 0 = `Fill`,
/// 1 = `Stroke`, 2 = `StrokeAndFill`). Returns `None` for any out-of-range
/// value.
const fn decode_paint_style(v: u32) -> Option<Style> {
    match v {
        0 => Some(Style::Fill),
        1 => Some(Style::Stroke),
        2 => Some(Style::StrokeAndFill),
        _ => None,
    }
}

/// Set the paint style.
///
/// `style` follows upstream `SkPaint::Style`: 0 = `Fill`, 1 = `Stroke`,
/// 2 = `StrokeAndFill`. An out-of-range value is rejected: the paint's style
/// is left unchanged (it is never silently coerced to `Fill`).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sk_paint_set_style(paint: *mut sk_paint_t, style: u32) {
    catch_panic_void(|| {
        if let (Some(p), Some(style)) = (RefCounted::get_mut(paint), decode_paint_style(style)) {
            p.set_style(style);
        }
    });
}

/// Set the stroke width.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sk_paint_set_stroke_width(paint: *mut sk_paint_t, width: f32) {
    catch_panic_void(|| {
        if let Some(p) = RefCounted::get_mut(paint) {
            p.set_stroke_width(width);
        }
    });
}

/// Get the stroke width.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sk_paint_get_stroke_width(paint: *const sk_paint_t) -> f32 {
    catch_panic(|| RefCounted::get_ref(paint).map_or(0.0, skia_rs_paint::Paint::stroke_width))
}

/// Set anti-alias.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sk_paint_set_antialias(paint: *mut sk_paint_t, aa: bool) {
    catch_panic_void(|| {
        if let Some(p) = RefCounted::get_mut(paint) {
            p.set_anti_alias(aa);
        }
    });
}

/// Check if anti-alias is enabled.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sk_paint_is_antialias(paint: *const sk_paint_t) -> bool {
    catch_panic(|| RefCounted::get_ref(paint).is_some_and(skia_rs_paint::Paint::is_anti_alias))
}

/// C ABI type for the paint's blend mode. Values follow upstream
/// `SkBlendMode` numbering (`include/core/SkBlendMode.h`), all 29 modes
/// (`kClear = 0` .. `kLuminosity = 28`); see [`BlendMode::from_u8`].
pub type sk_blend_mode_t = u32;

/// Set the paint's blend mode.
///
/// `mode` follows upstream `SkBlendMode` (0-28); see [`BlendMode::from_u8`].
/// Returns false (leaving the paint's blend mode unchanged) if `paint` is
/// null or `mode` is out of range.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sk_paint_set_blend_mode(
    paint: *mut sk_paint_t,
    mode: sk_blend_mode_t,
) -> bool {
    catch_panic(|| {
        let Some(p) = RefCounted::get_mut(paint) else {
            return false;
        };
        let Some(mode) = u8::try_from(mode).ok().and_then(BlendMode::from_u8) else {
            return false;
        };
        p.set_blend_mode(mode);
        true
    })
}

/// Get the paint's blend mode as a raw `sk_blend_mode_t` (upstream
/// `SkBlendMode` numbering, 0-28). Returns `SrcOver` (3) if `paint` is null,
/// matching `SkPaint`'s default blend mode.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sk_paint_get_blend_mode(paint: *const sk_paint_t) -> sk_blend_mode_t {
    catch_panic(|| {
        RefCounted::get_ref(paint).map_or(BlendMode::SrcOver as u32, |p| p.blend_mode() as u32)
    })
}

/// Attach a shader to the paint. Passing null clears it.
///
/// The paint takes a new reference to the shader; the caller retains their
/// own reference and must still unref it.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sk_paint_set_shader(paint: *mut sk_paint_t, shader: *const sk_shader_t) {
    catch_panic_void(|| {
        if let Some(p) = RefCounted::get_mut(paint) {
            if shader.is_null() {
                p.set_shader(None);
            } else if let Some(s) = RefCounted::get_ref(shader) {
                p.set_shader(Some(s.clone()));
            }
        }
    });
}

/// Attach a color filter to the paint. Passing null clears it.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sk_paint_set_color_filter(
    paint: *mut sk_paint_t,
    filter: *const sk_colorfilter_t,
) {
    catch_panic_void(|| {
        if let Some(p) = RefCounted::get_mut(paint) {
            if filter.is_null() {
                p.set_color_filter(None);
            } else if let Some(f) = RefCounted::get_ref(filter) {
                p.set_color_filter(Some(f.clone()));
            }
        }
    });
}

/// Attach a mask filter to the paint. Passing null clears it.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sk_paint_set_mask_filter(
    paint: *mut sk_paint_t,
    filter: *const sk_maskfilter_t,
) {
    catch_panic_void(|| {
        if let Some(p) = RefCounted::get_mut(paint) {
            if filter.is_null() {
                p.set_mask_filter(None);
            } else if let Some(f) = RefCounted::get_ref(filter) {
                p.set_mask_filter(Some(f.clone()));
            }
        }
    });
}

/// Attach an image filter to the paint. Passing null clears it.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sk_paint_set_image_filter(
    paint: *mut sk_paint_t,
    filter: *const sk_imagefilter_t,
) {
    catch_panic_void(|| {
        if let Some(p) = RefCounted::get_mut(paint) {
            if filter.is_null() {
                p.set_image_filter(None);
            } else if let Some(f) = RefCounted::get_ref(filter) {
                p.set_image_filter(Some(f.clone()));
            }
        }
    });
}

// =============================================================================
// Path API (Reference Counted)
// =============================================================================

/// Reference counted path type.
pub type sk_path_t = RefCounted<Path>;

/// Create a new path.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sk_path_new() -> *mut sk_path_t {
    catch_panic(|| RefCounted::new(Path::new()))
}

/// Clone a path.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sk_path_clone(path: *const sk_path_t) -> *mut sk_path_t {
    catch_panic(|| {
        RefCounted::get_ref(path).map_or(ptr::null_mut(), |p| RefCounted::new(p.clone()))
    })
}

/// Increment the reference count of a path.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sk_path_ref(path: *mut sk_path_t) {
    catch_panic_void(|| RefCounted::ref_ptr(path));
}

/// Decrement the reference count of a path (alias for unref).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sk_path_delete(path: *mut sk_path_t) {
    catch_panic_void(|| {
        RefCounted::unref_ptr(path);
    });
}

/// Decrement the reference count of a path.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sk_path_unref(path: *mut sk_path_t) {
    catch_panic_void(|| {
        RefCounted::unref_ptr(path);
    });
}

/// Get the reference count of a path.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sk_path_get_refcnt(path: *const sk_path_t) -> u32 {
    catch_panic(|| RefCounted::get_count(path))
}

/// Get the path bounds.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sk_path_get_bounds(path: *const sk_path_t, bounds: *mut sk_rect_t) {
    catch_panic_void(|| {
        if let (Some(p), Some(b)) = (RefCounted::get_ref(path), bounds.as_mut()) {
            let rect = p.bounds();
            *b = rect.into();
        }
    });
}

/// Check if path is empty.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sk_path_is_empty(path: *const sk_path_t) -> bool {
    catch_panic(|| RefCounted::get_ref(path).is_none_or(skia_rs_path::Path::is_empty))
}

/// Get the fill type.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sk_path_get_filltype(path: *const sk_path_t) -> u32 {
    catch_panic(|| {
        RefCounted::get_ref(path).map_or(0, |p| match p.fill_type() {
            FillType::Winding => 0,
            FillType::EvenOdd => 1,
            FillType::InverseWinding => 2,
            FillType::InverseEvenOdd => 3,
        })
    })
}

/// Decode a raw fill type value (upstream `SkPathFillType`: 0 = `Winding`,
/// 1 = `EvenOdd`, 2 = `InverseWinding`, 3 = `InverseEvenOdd`). Returns `None`
/// for any out-of-range value.
const fn decode_fill_type(v: u32) -> Option<FillType> {
    match v {
        0 => Some(FillType::Winding),
        1 => Some(FillType::EvenOdd),
        2 => Some(FillType::InverseWinding),
        3 => Some(FillType::InverseEvenOdd),
        _ => None,
    }
}

/// Set the fill type.
///
/// `fill_type` follows upstream `SkPathFillType`: 0 = `Winding`,
/// 1 = `EvenOdd`, 2 = `InverseWinding`, 3 = `InverseEvenOdd`. An out-of-range
/// value is rejected: the path's fill type is left unchanged (it is never
/// silently coerced to `Winding`).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sk_path_set_filltype(path: *mut sk_path_t, fill_type: u32) {
    catch_panic_void(|| {
        if let (Some(p), Some(ft)) = (RefCounted::get_mut(path), decode_fill_type(fill_type)) {
            p.set_fill_type(ft);
        }
    });
}

/// Check if path contains a point.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sk_path_contains(path: *const sk_path_t, x: f32, y: f32) -> bool {
    catch_panic(|| RefCounted::get_ref(path).is_some_and(|p| p.contains(Point::new(x, y))))
}

// =============================================================================
// Path Iteration API
// =============================================================================

/// Stateful iterator over a path's verbs.
///
/// Create with [`sk_path_iter_new`], advance with [`sk_path_iter_next`],
/// destroy with [`sk_path_iter_delete`]. The iterator holds a clone of the
/// path's verbs/points — the source path can be modified or dropped after
/// iteration begins without invalidating the iterator.
pub struct sk_path_iter_t {
    verbs: Vec<Verb>,
    points: Vec<Point>,
    weights: Vec<Scalar>,
    verb_index: usize,
    point_index: usize,
    weight_index: usize,
}

/// ABI-stable verb codes emitted by [`sk_path_iter_next`].
pub const SK_PATH_VERB_MOVE: u32 = 0;
/// ABI-stable verb code for a line segment.
pub const SK_PATH_VERB_LINE: u32 = 1;
/// ABI-stable verb code for a quadratic bezier.
pub const SK_PATH_VERB_QUAD: u32 = 2;
/// ABI-stable verb code for a conic section.
pub const SK_PATH_VERB_CONIC: u32 = 3;
/// ABI-stable verb code for a cubic bezier.
pub const SK_PATH_VERB_CUBIC: u32 = 4;
/// ABI-stable verb code for a contour close.
pub const SK_PATH_VERB_CLOSE: u32 = 5;
/// Sentinel verb code returned once the iterator is exhausted.
pub const SK_PATH_VERB_DONE: u32 = 6;

/// Create an iterator over a path's verbs.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sk_path_iter_new(path: *const sk_path_t) -> *mut sk_path_iter_t {
    catch_panic(|| {
        let Some(p) = RefCounted::get_ref(path) else {
            return ptr::null_mut();
        };
        // Collect conic weights (if any) via the public iterator — the
        // raw `conic_weights` field isn't publicly exposed on Path.
        let weights: Vec<Scalar> = if p.verbs().contains(&Verb::Conic) {
            p.iter()
                .filter_map(|el| match el {
                    skia_rs_path::PathElement::Conic(_, _, w) => Some(w),
                    _ => None,
                })
                .collect()
        } else {
            Vec::new()
        };

        Box::into_raw(Box::new(sk_path_iter_t {
            verbs: p.verbs().to_vec(),
            points: p.points().to_vec(),
            weights,
            verb_index: 0,
            point_index: 0,
            weight_index: 0,
        }))
    })
}

/// Destroy a path iterator.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sk_path_iter_delete(iter: *mut sk_path_iter_t) {
    catch_panic_void(|| {
        if !iter.is_null() {
            drop(Box::from_raw(iter));
        }
    });
}

/// Advance the iterator.
///
/// Writes the verb's **own** points to `out_points` and returns the verb
/// code; `SK_PATH_VERB_DONE` indicates exhaustion. Unlike upstream
/// `SkPath::Iter::next`, the segment's start point (the previous verb's
/// last point) is **not** repeated in `out_points[0]` — callers that need
/// it must track the current point themselves:
///
/// | verb  | points written                              |
/// |-------|---------------------------------------------|
/// | MOVE  | 1: the new contour start                    |
/// | LINE  | 1: the end point                            |
/// | QUAD  | 2: control point, end point                 |
/// | CONIC | 2: control point, end point (+ `out_weight`) |
/// | CUBIC | 3: control 1, control 2, end point          |
/// | CLOSE | 0                                           |
///
/// At most 3 points are ever written; `out_points` must be null (nothing
/// is written) or have room for at least 3 (4 slots is conventional).
/// `out_weight` may be null; it is only written for CONIC verbs.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sk_path_iter_next(
    iter: *mut sk_path_iter_t,
    out_points: *mut sk_point_t,
    out_weight: *mut f32,
) -> u32 {
    catch_panic(|| {
        let Some(it) = iter.as_mut() else {
            return SK_PATH_VERB_DONE;
        };
        if it.verb_index >= it.verbs.len() {
            return SK_PATH_VERB_DONE;
        }
        let verb = it.verbs[it.verb_index];
        it.verb_index += 1;

        let write = |i: usize, p: Point| {
            if !out_points.is_null() {
                *out_points.add(i) = p.into();
            }
        };

        let consume = verb.point_count();
        if it.point_index + consume > it.points.len() {
            return SK_PATH_VERB_DONE;
        }
        match verb {
            Verb::Move => {
                write(0, it.points[it.point_index]);
                it.point_index += 1;
                SK_PATH_VERB_MOVE
            }
            Verb::Line => {
                write(0, it.points[it.point_index]);
                it.point_index += 1;
                SK_PATH_VERB_LINE
            }
            Verb::Quad => {
                write(0, it.points[it.point_index]);
                write(1, it.points[it.point_index + 1]);
                it.point_index += 2;
                SK_PATH_VERB_QUAD
            }
            Verb::Conic => {
                write(0, it.points[it.point_index]);
                write(1, it.points[it.point_index + 1]);
                let w = it.weights.get(it.weight_index).copied().unwrap_or(1.0);
                if !out_weight.is_null() {
                    *out_weight = w;
                }
                it.point_index += 2;
                it.weight_index += 1;
                SK_PATH_VERB_CONIC
            }
            Verb::Cubic => {
                write(0, it.points[it.point_index]);
                write(1, it.points[it.point_index + 1]);
                write(2, it.points[it.point_index + 2]);
                it.point_index += 3;
                SK_PATH_VERB_CUBIC
            }
            Verb::Close => SK_PATH_VERB_CLOSE,
        }
    })
}

// =============================================================================
// Path Builder API (Reference Counted)
// =============================================================================

/// Reference counted path builder type.
pub type sk_pathbuilder_t = RefCounted<PathBuilder>;

/// Create a new path builder.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sk_pathbuilder_new() -> *mut sk_pathbuilder_t {
    catch_panic(|| RefCounted::new(PathBuilder::new()))
}

/// Increment the reference count of a path builder.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sk_pathbuilder_ref(builder: *mut sk_pathbuilder_t) {
    catch_panic_void(|| RefCounted::ref_ptr(builder));
}

/// Decrement the reference count of a path builder (alias for unref).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sk_pathbuilder_delete(builder: *mut sk_pathbuilder_t) {
    catch_panic_void(|| {
        RefCounted::unref_ptr(builder);
    });
}

/// Decrement the reference count of a path builder.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sk_pathbuilder_unref(builder: *mut sk_pathbuilder_t) {
    catch_panic_void(|| {
        RefCounted::unref_ptr(builder);
    });
}

/// Move to a point.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sk_pathbuilder_move_to(builder: *mut sk_pathbuilder_t, x: f32, y: f32) {
    catch_panic_void(|| {
        if let Some(b) = RefCounted::get_mut(builder) {
            b.move_to(x, y);
        }
    });
}

/// Line to a point.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sk_pathbuilder_line_to(builder: *mut sk_pathbuilder_t, x: f32, y: f32) {
    catch_panic_void(|| {
        if let Some(b) = RefCounted::get_mut(builder) {
            b.line_to(x, y);
        }
    });
}

/// Quadratic bezier to a point.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sk_pathbuilder_quad_to(
    builder: *mut sk_pathbuilder_t,
    cx: f32,
    cy: f32,
    x: f32,
    y: f32,
) {
    catch_panic_void(|| {
        if let Some(b) = RefCounted::get_mut(builder) {
            b.quad_to(cx, cy, x, y);
        }
    });
}

/// Cubic bezier to a point.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sk_pathbuilder_cubic_to(
    builder: *mut sk_pathbuilder_t,
    c1x: f32,
    c1y: f32,
    c2x: f32,
    c2y: f32,
    x: f32,
    y: f32,
) {
    catch_panic_void(|| {
        if let Some(b) = RefCounted::get_mut(builder) {
            b.cubic_to(c1x, c1y, c2x, c2y, x, y);
        }
    });
}

/// Close the path.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sk_pathbuilder_close(builder: *mut sk_pathbuilder_t) {
    catch_panic_void(|| {
        if let Some(b) = RefCounted::get_mut(builder) {
            b.close();
        }
    });
}

/// Add a rectangle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sk_pathbuilder_add_rect(
    builder: *mut sk_pathbuilder_t,
    rect: *const sk_rect_t,
) {
    catch_panic_void(|| {
        if let (Some(b), Some(r)) = (RefCounted::get_mut(builder), rect.as_ref()) {
            b.add_rect(&Rect::from(*r));
        }
    });
}

/// Add an oval.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sk_pathbuilder_add_oval(
    builder: *mut sk_pathbuilder_t,
    rect: *const sk_rect_t,
) {
    catch_panic_void(|| {
        if let (Some(b), Some(r)) = (RefCounted::get_mut(builder), rect.as_ref()) {
            b.add_oval(&Rect::from(*r));
        }
    });
}

/// Add a circle.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sk_pathbuilder_add_circle(
    builder: *mut sk_pathbuilder_t,
    cx: f32,
    cy: f32,
    radius: f32,
) {
    catch_panic_void(|| {
        if let Some(b) = RefCounted::get_mut(builder) {
            b.add_circle(cx, cy, radius);
        }
    });
}

/// Build the path and reset the builder.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sk_pathbuilder_detach(builder: *mut sk_pathbuilder_t) -> *mut sk_path_t {
    catch_panic(|| {
        RefCounted::get_mut(builder).map_or(ptr::null_mut(), |b| {
            let path = std::mem::replace(b, PathBuilder::new()).build();
            RefCounted::new(path)
        })
    })
}

/// Build the path without resetting the builder.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sk_pathbuilder_snapshot(
    builder: *const sk_pathbuilder_t,
) -> *mut sk_path_t {
    catch_panic(|| {
        RefCounted::get_ref(builder).map_or(ptr::null_mut(), |b| RefCounted::new(b.clone().build()))
    })
}

// =============================================================================
// Matrix API
// =============================================================================

/// Set matrix to identity.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sk_matrix_set_identity(matrix: *mut sk_matrix_t) {
    catch_panic_void(|| {
        if let Some(m) = matrix.as_mut() {
            *m = sk_matrix_t::default();
        }
    });
}

/// Set matrix to translate.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sk_matrix_set_translate(matrix: *mut sk_matrix_t, dx: f32, dy: f32) {
    catch_panic_void(|| {
        if let Some(m) = matrix.as_mut() {
            *m = Matrix::translate(dx, dy).into();
        }
    });
}

/// Set matrix to scale.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sk_matrix_set_scale(matrix: *mut sk_matrix_t, sx: f32, sy: f32) {
    catch_panic_void(|| {
        if let Some(m) = matrix.as_mut() {
            *m = Matrix::scale(sx, sy).into();
        }
    });
}

/// Set matrix to rotate (degrees).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sk_matrix_set_rotate(matrix: *mut sk_matrix_t, degrees: f32) {
    catch_panic_void(|| {
        if let Some(m) = matrix.as_mut() {
            let radians = degrees.to_radians();
            *m = Matrix::rotate(radians).into();
        }
    });
}

/// Concatenate two matrices: `*result = a * b`.
///
/// `result` may alias `a` and/or `b` (in-place concat is a supported usage,
/// mirroring `SkMatrix::preConcat`/`postConcat` call patterns). Both inputs
/// are copied into owned locals via [`ptr::read`] *before* anything is
/// written through `result`, so no `&`/`&mut` reference ever aliases the
/// same memory — forming `result.as_mut()` while `a`/`b` were still live
/// `&`-refs into the same allocation would be immediate UB when `result`
/// aliases an input.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sk_matrix_concat(
    result: *mut sk_matrix_t,
    a: *const sk_matrix_t,
    b: *const sk_matrix_t,
) {
    catch_panic_void(|| {
        if result.is_null() || a.is_null() || b.is_null() {
            return;
        }
        let ma: Matrix = ptr::read(a).into();
        let mb: Matrix = ptr::read(b).into();
        let out: sk_matrix_t = ma.concat(&mb).into();
        ptr::write(result, out);
    });
}

/// Map a point through a matrix.
///
/// `result` may alias `point` (in-place mapping). `matrix`/`point` are read
/// via [`ptr::read`] before writing through `result`; see
/// [`sk_matrix_concat`] for why that ordering matters.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sk_matrix_map_point(
    matrix: *const sk_matrix_t,
    point: *const sk_point_t,
    result: *mut sk_point_t,
) {
    catch_panic_void(|| {
        if matrix.is_null() || point.is_null() || result.is_null() {
            return;
        }
        let mat: Matrix = ptr::read(matrix).into();
        let pt: Point = ptr::read(point).into();
        let out: sk_point_t = mat.map_point(pt).into();
        ptr::write(result, out);
    });
}

/// Invert a matrix into `result`. Returns true on success, false if the
/// matrix is singular (non-invertible); on failure `result` is unchanged.
///
/// `result` may alias `matrix` (in-place inversion); `matrix` is read via
/// [`ptr::read`] before writing through `result`; see [`sk_matrix_concat`]
/// for why that ordering matters.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sk_matrix_invert(
    matrix: *const sk_matrix_t,
    result: *mut sk_matrix_t,
) -> bool {
    catch_panic(|| {
        if matrix.is_null() || result.is_null() {
            return false;
        }
        let mat: Matrix = ptr::read(matrix).into();
        mat.invert().is_some_and(|inv| {
            let out: sk_matrix_t = inv.into();
            ptr::write(result, out);
            true
        })
    })
}

/// Return true if the matrix is the identity.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sk_matrix_is_identity(matrix: *const sk_matrix_t) -> bool {
    catch_panic(|| {
        let Some(m) = matrix.as_ref() else {
            return false;
        };
        let mat: Matrix = (*m).into();
        mat.is_identity()
    })
}

/// Return the determinant of the matrix.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sk_matrix_determinant(matrix: *const sk_matrix_t) -> f32 {
    catch_panic(|| {
        let Some(m) = matrix.as_ref() else {
            return 0.0;
        };
        let mat: Matrix = (*m).into();
        mat.determinant()
    })
}

// =============================================================================
// Utility functions
// =============================================================================

/// Get the library version as a NUL-terminated static string.
///
/// Sourced from the crate's `Cargo.toml` version (`CARGO_PKG_VERSION`) at
/// compile time, so it always matches the shipped `skia-rs-ffi` release.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sk_version() -> *const c_char {
    static VERSION: &str = concat!("skia-rs ", env!("CARGO_PKG_VERSION"), "\0");
    VERSION.as_ptr().cast::<c_char>()
}

/// Check if the library is available.
#[unsafe(no_mangle)]
pub const unsafe extern "C" fn sk_is_available() -> bool {
    true
}

// =============================================================================
// Surface drawing helpers (simplified path; prefer sk_canvas_* for parity)
// =============================================================================

/// What the registry keeps for a locked surface: the canvas's pointer to
/// the surface's pixel buffer and the surface's declared format, so that
/// the surface can be read through the canvas's pointer while it is locked
/// (see [`with_surface_view`]).
#[derive(Clone)]
struct LockedSurface {
    /// The locked canvas's pointer to the surface's own pixel buffer.
    buffer: *mut PixelBuffer,
    /// The surface's declared image info.
    info: ImageInfo,
}

// SAFETY: the pointer is only dereferenced by `sk_surface_*` calls on the
// locked surface, whose callers must already serialize them with the draws
// on its canvas (the C API's handles are not thread-safe); the registry
// itself only stores it.
unsafe impl Send for LockedSurface {}

/// Registry of locked surfaces, keyed by surface address.
type LockedSurfaces = std::collections::HashMap<usize, LockedSurface>;

/// The [`locked_surfaces`] registry, usable even if another thread panicked
/// while holding its mutex (it stays consistent: every update is a single
/// insert or remove), so a stale entry can never outlive its surface.
fn locked_surface_set() -> std::sync::MutexGuard<'static, LockedSurfaces> {
    locked_surfaces()
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

/// Global registry of the surfaces (by pointer address) currently locked via
/// [`sk_surface_lock_canvas`]. Backs the documented lock contract: only one
/// canvas may be held per surface at a time, and the `sk_surface_draw_*` /
/// [`sk_surface_clear`] convenience helpers (which draw directly on the
/// surface, bypassing the locked canvas) are rejected while a lock is held.
/// Access it through [`locked_surface_set`].
fn locked_surfaces() -> &'static std::sync::Mutex<LockedSurfaces> {
    static LOCKED: std::sync::OnceLock<std::sync::Mutex<LockedSurfaces>> =
        std::sync::OnceLock::new();
    LOCKED.get_or_init(|| std::sync::Mutex::new(LockedSurfaces::new()))
}

/// Returns true if `surface` currently has an outstanding lock from
/// [`sk_surface_lock_canvas`].
unsafe fn is_surface_locked(surface: *const sk_surface_t) -> bool {
    !surface.is_null() && locked_surface_set().contains_key(&(surface as usize))
}

/// Clear a surface with a color. No-op while the surface is locked (see
/// [`sk_surface_lock_canvas`]).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sk_surface_clear(surface: *mut sk_surface_t, color: sk_color_t) {
    catch_panic_void(|| {
        if is_surface_locked(surface) {
            return;
        }
        if let Some(s) = RefCounted::get_mut(surface) {
            let mut canvas = s.raster_canvas();
            canvas.clear(Color(color));
        }
    });
}

/// Draw a rect on a surface. No-op while the surface is locked (see
/// [`sk_surface_lock_canvas`]).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sk_surface_draw_rect(
    surface: *mut sk_surface_t,
    rect: *const sk_rect_t,
    paint: *const sk_paint_t,
) {
    catch_panic_void(|| {
        if is_surface_locked(surface) {
            return;
        }
        if let (Some(s), Some(r), Some(p)) = (
            RefCounted::get_mut(surface),
            rect.as_ref(),
            RefCounted::get_ref(paint),
        ) {
            let mut canvas = s.raster_canvas();
            canvas.draw_rect(&Rect::from(*r), p);
        }
    });
}

/// Draw a circle on a surface. No-op while the surface is locked (see
/// [`sk_surface_lock_canvas`]).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sk_surface_draw_circle(
    surface: *mut sk_surface_t,
    cx: f32,
    cy: f32,
    radius: f32,
    paint: *const sk_paint_t,
) {
    catch_panic_void(|| {
        if is_surface_locked(surface) {
            return;
        }
        if let (Some(s), Some(p)) = (RefCounted::get_mut(surface), RefCounted::get_ref(paint)) {
            let mut canvas = s.raster_canvas();
            canvas.draw_circle(Point::new(cx, cy), radius, p);
        }
    });
}

/// Draw a path on a surface. No-op while the surface is locked (see
/// [`sk_surface_lock_canvas`]).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sk_surface_draw_path(
    surface: *mut sk_surface_t,
    path: *const sk_path_t,
    paint: *const sk_paint_t,
) {
    catch_panic_void(|| {
        if is_surface_locked(surface) {
            return;
        }
        if let (Some(s), Some(path), Some(p)) = (
            RefCounted::get_mut(surface),
            RefCounted::get_ref(path),
            RefCounted::get_ref(paint),
        ) {
            let mut canvas = s.raster_canvas();
            canvas.draw_path(path, p);
        }
    });
}

/// Draw a line on a surface. No-op while the surface is locked (see
/// [`sk_surface_lock_canvas`]).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sk_surface_draw_line(
    surface: *mut sk_surface_t,
    x0: f32,
    y0: f32,
    x1: f32,
    y1: f32,
    paint: *const sk_paint_t,
) {
    catch_panic_void(|| {
        if is_surface_locked(surface) {
            return;
        }
        if let (Some(s), Some(p)) = (RefCounted::get_mut(surface), RefCounted::get_ref(paint)) {
            let mut canvas = s.raster_canvas();
            canvas.draw_line(Point::new(x0, y0), Point::new(x1, y1), p);
        }
    });
}

// =============================================================================
// Canvas API (borrowed from a surface)
// =============================================================================

/// Opaque canvas handle.
///
/// A canvas is an explicit raster drawing context borrowed from a surface.
/// Call [`sk_surface_lock_canvas`] to acquire one, issue draw/transform/clip
/// calls, then release with [`sk_canvas_release`]. The canvas retains
/// exclusive mutable access to the backing pixel buffer while locked, and
/// holds its own reference on the surface so the buffer cannot be freed
/// underneath it.
pub struct sk_canvas_t {
    /// Points into `surface`'s pixel buffer; valid for the canvas's whole
    /// lifetime because the canvas owns a reference on `surface`.
    buffer: *mut PixelBuffer,
    width: i32,
    height: i32,
    state: CanvasState,
    /// The surface this canvas was locked from. The canvas owns one
    /// reference on it (taken in [`sk_surface_lock_canvas`], dropped in
    /// [`sk_canvas_release`]), which keeps `buffer` alive regardless of the
    /// order in which the caller unrefs the surface and releases the
    /// canvas. Its address is also the key of this canvas's entry in the
    /// locked-surfaces registry.
    surface: *mut sk_surface_t,
}

/// Clip entry retained across the FFI canvas's transient [`Canvas<'_>`] instances.
///
/// The FFI canvas rebuilds a new [`skia_rs_canvas::Canvas`] for every draw call,
/// so any clip state must be persisted here and replayed before each draw.
///
/// Every entry records the canvas transform (`matrix`) that was current
/// **when the clip call was made**. A clip is fixed in device space at that
/// moment (upstream `SkCanvas::clipRect`/`clipPath`), so the replay must map
/// each clip's geometry through its own recorded matrix, not through
/// whatever the transform happens to be at draw time.
#[derive(Clone)]
enum ClipEntry {
    Rect {
        rect: Rect,
        matrix: Matrix,
        op: ClipOp,
        anti_alias: bool,
    },
    Path {
        path: Box<Path>,
        matrix: Matrix,
        op: ClipOp,
        anti_alias: bool,
    },
}

/// Maximum number of clip entries a canvas keeps at once (4,096).
///
/// Clips are popped by [`sk_canvas_restore`], and consecutive hard-edged
/// rectangle intersections are merged, so only clips that cannot be merged
/// and are never restored count towards it. Past the limit
/// [`sk_canvas_clip_rect`] and [`sk_canvas_clip_path`] return false and
/// leave the clip unchanged.
pub const SK_MAX_CLIP_ENTRIES: usize = 4096;

impl ClipEntry {
    /// The device-space rectangle of a clip that can be merged with its
    /// neighbours: a hard-edged (not anti-aliased) rectangle intersection
    /// whose transform keeps rectangles axis-aligned and finite.
    fn as_device_rect(&self) -> Option<Rect> {
        match self {
            Self::Rect {
                rect,
                matrix,
                op: ClipOp::Intersect,
                anti_alias: false,
            } => previous_device_rect(rect, matrix),
            _ => None,
        }
    }
}

/// `rect` mapped by `matrix` when that is still an axis-aligned, finite
/// rectangle (scale and translate only); `None` otherwise.
fn previous_device_rect(rect: &Rect, matrix: &Matrix) -> Option<Rect> {
    if !matrix.is_scale_translate() {
        return None;
    }
    let mapped = matrix.map_rect(rect);
    let finite = mapped.left.is_finite()
        && mapped.top.is_finite()
        && mapped.right.is_finite()
        && mapped.bottom.is_finite();
    finite.then_some(mapped)
}

/// An offscreen layer pushed by [`sk_canvas_save_layer`]: draws go into its
/// pixels until the matching restore composites them onto `parent`.
struct FfiLayer {
    /// The layer's premultiplied pixels (owned; from `Box::into_raw`, null
    /// once taken).
    pixels: *mut PixelBuffer,
    /// The layer's top-left in device space.
    origin: (i32, i32),
    /// The area draws into the layer may cover, in device space (the
    /// `bounds` hint limits content, not the filtered result).
    content: skia_rs_core::IRect,
    /// The draw target to return to on restore.
    parent: *mut PixelBuffer,
    /// The layer paint (alpha, blend mode, color and image filters).
    paint: Option<Paint>,
}

impl FfiLayer {
    /// Takes ownership of the layer's pixels.
    fn take_pixels(&mut self) -> Option<PixelBuffer> {
        let pixels = std::mem::replace(&mut self.pixels, ptr::null_mut());
        // SAFETY: `pixels` came from `Box::into_raw` and is taken only once.
        (!pixels.is_null()).then(|| *unsafe { Box::from_raw(pixels) })
    }
}

impl Drop for FfiLayer {
    fn drop(&mut self) {
        drop(self.take_pixels());
    }
}

/// Snapshot of a [`CanvasState`] pushed by [`sk_canvas_save`] or
/// [`sk_canvas_save_layer`] (which also carries the layer).
struct CanvasSaveFrame {
    matrix: Matrix,
    clip_len: usize,
    layer: Option<FfiLayer>,
}

struct CanvasState {
    matrix: Matrix,
    stack: Vec<CanvasSaveFrame>,
    /// Cumulative clip stack; new entries are pushed on clip calls and
    /// truncated back to [`CanvasSaveFrame::clip_len`] on restore. Every
    /// entry's matrix maps to **device** space (the surface), independent of
    /// any open layer.
    ///
    /// Each entry belongs to exactly one draw target: the innermost layer
    /// that was open when the clip was set (or the surface). A layer frame's
    /// [`CanvasSaveFrame::clip_len`] is therefore the index of the first
    /// clip belonging to that layer; see [`sk_canvas_t::target`].
    clips: Vec<ClipEntry>,
}

impl CanvasState {
    /// A fresh state: identity transform, no saves, no clips.
    const fn new() -> Self {
        Self {
            matrix: Matrix::IDENTITY,
            stack: Vec::new(),
            clips: Vec::new(),
        }
    }

    /// The save count in upstream `SkCanvas::getSaveCount` terms: 1 for a
    /// state with no open saves, plus one per open save.
    const fn save_count(&self) -> usize {
        self.stack.len().saturating_add(1)
    }

    /// Push a save frame capturing the current matrix and clip depth, and
    /// return the save count **before** the push (upstream `SkCanvas::save`),
    /// i.e. the value that restores this save when handed to a
    /// restore-to-count.
    fn push_frame(&mut self, layer: Option<FfiLayer>) -> usize {
        let count = self.save_count();
        self.stack.push(CanvasSaveFrame {
            matrix: self.matrix,
            clip_len: self.clips.len(),
            layer,
        });
        count
    }

    /// Add a clip to the stack. Returns false, leaving the clip unchanged,
    /// when the stack already holds [`SK_MAX_CLIP_ENTRIES`] entries.
    ///
    /// Every entry is replayed before every draw, so the stack must not
    /// grow with the number of clip calls. A hard-edged intersecting
    /// rectangle under a transform that keeps rectangles axis-aligned is
    /// therefore folded into the entry before it when that one is of the
    /// same kind and belongs to the same save (intersecting two such
    /// rectangles in device space is exactly what replaying both does): a
    /// caller that clips to a rectangle before every draw without saving
    /// keeps a single entry.
    fn push_clip(&mut self, entry: ClipEntry) -> bool {
        let floor = self.stack.last().map_or(0, |frame| frame.clip_len);
        if let Some(device) = entry.as_device_rect() {
            let previous = if self.clips.len() > floor {
                self.clips.last_mut()
            } else {
                None
            };
            // Only fold into a hard-edged rectangle *intersection*: a
            // difference or anti-aliased entry must be replayed as is.
            if let Some(ClipEntry::Rect {
                rect,
                matrix,
                op: ClipOp::Intersect,
                anti_alias: false,
            }) = previous
                && let Some(existing) = previous_device_rect(rect, matrix)
            {
                // An empty intersection stays an (empty) rectangle, which
                // clips everything, as the two clips together do.
                let left = existing.left.max(device.left);
                let top = existing.top.max(device.top);
                let merged = Rect::new(
                    left,
                    top,
                    existing.right.min(device.right).max(left),
                    existing.bottom.min(device.bottom).max(top),
                );
                *rect = merged;
                *matrix = Matrix::IDENTITY;
                return true;
            }
        }
        if self.clips.len() >= SK_MAX_CLIP_ENTRIES {
            return false;
        }
        self.clips.push(entry);
        true
    }

    /// Pop the top save frame, restoring matrix and clip, and return it.
    /// If the frame had opened a layer (`frame.layer`), the caller must
    /// composite it. Returns `None` (and changes nothing) when there is
    /// nothing to pop.
    fn pop_frame(&mut self) -> Option<CanvasSaveFrame> {
        let frame = self.stack.pop()?;
        self.matrix = frame.matrix;
        self.clips.truncate(frame.clip_len);
        Some(frame)
    }
}

#[cfg(test)]
thread_local! {
    /// Test hook: while set, [`try_new_layer_buffer`] reports an allocation
    /// failure on this thread, so the out-of-memory path of
    /// [`sk_canvas_save_layer`] can be exercised deterministically.
    static FAIL_LAYER_ALLOCATION: Cell<bool> = const { Cell::new(false) };
}

/// Allocate the transparent pixel buffer of a `width` x `height` layer, or
/// `None` if the allocation cannot be satisfied.
fn try_new_layer_buffer(width: i32, height: i32) -> Option<PixelBuffer> {
    #[cfg(test)]
    {
        if FAIL_LAYER_ALLOCATION.with(Cell::get) {
            return None;
        }
    }
    PixelBuffer::try_new(width, height)
}

/// Releases a locked canvas's hold on its surface when dropped: removes the
/// surface from the locked-surfaces registry and drops the reference the
/// canvas took in [`sk_surface_lock_canvas`].
///
/// [`sk_canvas_release`] holds one of these while it flushes open layers, so
/// the surface is unlocked and unreferenced even if that flush panics;
/// otherwise the surface would stay locked (and leak) forever.
struct SurfaceLockGuard(*mut sk_surface_t);

impl Drop for SurfaceLockGuard {
    fn drop(&mut self) {
        if self.0.is_null() {
            return;
        }
        // Never panic here (this may run during unwinding): a poisoned
        // registry is still a perfectly usable set.
        locked_surface_set().remove(&(self.0 as usize));
        // SAFETY: a guard is only built from the surface pointer of a live
        // locked canvas, which owns one reference on that surface.
        unsafe {
            RefCounted::unref_ptr(self.0);
        }
    }
}

impl sk_canvas_t {
    /// A transient raster canvas over the current draw target's pixels (the
    /// innermost open layer's, or the surface's), with no state applied.
    ///
    /// # Safety
    /// `self.buffer` must point to a live pixel buffer (the locked surface's
    /// or an open layer's) with no other live reference to it.
    unsafe fn canvas(&mut self) -> skia_rs_canvas::Canvas<'_> {
        let buf = &mut *self.buffer;
        skia_rs_canvas::Canvas::new_raster(buf)
    }

    /// Build a fresh [`Canvas<'_>`] over the current draw target with the
    /// FFI state's transform and clip stack pre-applied. All draw functions
    /// go through this to ensure the transient canvas sees the same
    /// clip/matrix the caller has configured.
    ///
    /// Each clip is replayed under the transform that was current when it
    /// was set (stored in its [`ClipEntry`]); only afterwards is the canvas
    /// left at the caller's current transform for the draw itself.
    ///
    /// The clip list is cloned because `self.canvas()` takes `&mut self`
    /// and the transient `Canvas<'_>` returned borrows the pixel buffer
    /// exclusively. Clip-rect entries are cheap; clip-path entries clone
    /// the `Path` (which holds `Vec<Verb>` + `Vec<Point>`) — usually small.
    ///
    /// Inside a layer only the clips set since the layer was pushed apply
    /// (Skia's layer device starts wide open; the outer clip applies when
    /// the layer is composited), and device coordinates are shifted to the
    /// layer's origin.
    ///
    /// # Safety
    /// Same contract as [`canvas`](Self::canvas).
    unsafe fn canvas_with_state(&mut self) -> skia_rs_canvas::Canvas<'_> {
        use skia_rs_core::cast::scalar_from_i32;

        let (clip_base, (ox, oy)) = self.target();
        let base = Matrix::translate(-scalar_from_i32(ox), -scalar_from_i32(oy));
        let transform = base.concat(&self.state.matrix);
        let clips = self.state.clips[clip_base.min(self.state.clips.len())..].to_vec();
        let content = self
            .state
            .stack
            .iter()
            .rev()
            .find_map(|f| f.layer.as_ref().map(|l| l.content));
        let mut c = self.canvas();
        if let Some(content) = content {
            c.set_matrix(&base);
            c.clip_rect(
                &Rect::new(
                    scalar_from_i32(content.left),
                    scalar_from_i32(content.top),
                    scalar_from_i32(content.right),
                    scalar_from_i32(content.bottom),
                ),
                ClipOp::Intersect,
                false,
            );
        }
        for entry in &clips {
            match entry {
                ClipEntry::Rect {
                    rect,
                    matrix,
                    op,
                    anti_alias,
                } => {
                    c.set_matrix(&base.concat(matrix));
                    c.clip_rect(rect, *op, *anti_alias);
                }
                ClipEntry::Path {
                    path,
                    matrix,
                    op,
                    anti_alias,
                } => {
                    c.set_matrix(&base.concat(matrix));
                    c.clip_path(path.as_ref(), *op, *anti_alias);
                }
            }
        }
        c.set_matrix(&transform);
        c
    }

    /// The current draw target: the index of the first clip that applies
    /// to it, and its origin in device space (the innermost layer's, or
    /// the surface's).
    fn target(&self) -> (usize, (i32, i32)) {
        self.state
            .stack
            .iter()
            .rev()
            .find_map(|f| f.layer.as_ref().map(|l| (f.clip_len, l.origin)))
            .unwrap_or((0, (0, 0)))
    }

    /// Pops one save; a layer is composited onto its parent through the
    /// parent's clip, like `SkCanvas::internalRestore`. Returns false if
    /// there was no save to pop.
    ///
    /// # Safety
    /// Same contract as [`canvas`](Self::canvas).
    unsafe fn pop_and_composite(&mut self) -> bool {
        let Some(mut frame) = self.state.pop_frame() else {
            return false;
        };
        if let Some(mut layer) = frame.layer.take() {
            // Back to the parent target before anything else, so the canvas
            // never keeps pointing at the layer's pixels once they are taken.
            self.buffer = layer.parent;
            let Some(pixels) = layer.take_pixels() else {
                return true;
            };
            let (_, (px, py)) = self.target();
            let origin = (layer.origin.0 - px, layer.origin.1 - py);
            self.canvas_with_state()
                .composite_layer_pixels(pixels, origin, layer.paint.as_ref());
        }
        true
    }
}

/// Acquire a canvas borrowed from the given surface.
///
/// The returned canvas is valid until [`sk_canvas_release`] is called. It
/// holds its own reference on `surface`, so the caller may unref the
/// surface before releasing the canvas (in any order) — the surface and its
/// pixels stay alive until the canvas is released. Only one canvas may be
/// held per surface at a time — attempting to lock twice returns null.
///
/// While a surface is locked, the canvas is the only writer of its pixels:
///
/// - the `sk_surface_draw_*`/`sk_surface_clear` convenience helpers (which
///   bypass the locked canvas and draw directly on the surface) are
///   rejected (no-op);
/// - [`sk_surface_get_width`], [`sk_surface_get_height`],
///   [`sk_surface_read_pixels`] and [`sk_surface_peek_pixels`] keep
///   working and see what the canvas has drawn so far (not the content of
///   layers that are still open);
/// - [`sk_surface_ref`], [`sk_surface_unref`], [`sk_surface_get_refcnt`]
///   and [`sk_surface_is_unique`] keep working.
///
/// As with every handle of this API, calls on a surface and on its canvas
/// must not run concurrently on different threads.
///
/// # Safety
/// `surface` must be null or a live surface handle. The returned canvas must
/// be released exactly once with [`sk_canvas_release`] and not used after.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sk_surface_lock_canvas(surface: *mut sk_surface_t) -> *mut sk_canvas_t {
    catch_panic(|| {
        if surface.is_null() {
            return ptr::null_mut();
        }
        let key = surface as usize;
        if locked_surface_set().contains_key(&key) {
            // Already locked.
            return ptr::null_mut();
        }
        let Some(s) = RefCounted::get_mut(surface) else {
            return ptr::null_mut();
        };
        let width = s.width();
        let height = s.height();
        let info = s.info().clone();
        // From here until the release, this pointer is the only way the
        // surface's contents are reached: every `sk_surface_*` call on a
        // locked surface either goes through it (the readers), touches only
        // the reference count, or does nothing (the draw helpers).
        let buffer: *mut PixelBuffer = s.pixel_buffer_mut();
        locked_surface_set().insert(key, LockedSurface { buffer, info });
        // The canvas keeps the surface (and therefore `buffer`) alive until
        // `sk_canvas_release`, whatever order the caller unrefs things in.
        RefCounted::ref_ptr(surface);
        Box::into_raw(Box::new(sk_canvas_t {
            buffer,
            width,
            height,
            state: CanvasState::new(),
            surface,
        }))
    })
}

/// Release a canvas acquired via [`sk_surface_lock_canvas`].
///
/// Any saves still open are restored first, so layers opened with
/// [`sk_canvas_save_layer`] and never restored are composited onto the
/// surface rather than discarded (as when an `SkCanvas` is destroyed). Then
/// the surface is unlocked and the canvas's reference on it is dropped
/// (freeing the surface if the caller already dropped theirs).
///
/// The unlock and the unref happen even if flushing the open layers panics
/// (the panic is caught, see the crate-level docs): the canvas handle is
/// always consumed and the surface is never left locked.
///
/// # Safety
/// `canvas` must be null or a handle returned by [`sk_surface_lock_canvas`]
/// that has not been released yet; it must not be used after this call.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sk_canvas_release(canvas: *mut sk_canvas_t) {
    catch_panic_void(|| {
        if canvas.is_null() {
            return;
        }
        // Declared before the canvas box so it is dropped after it, on the
        // normal path and during unwinding alike: the canvas (whose open
        // layers composite into the surface's pixels) goes first.
        let _surface_lock = SurfaceLockGuard((*canvas).surface);
        let mut c = Box::from_raw(canvas);
        // Like ~SkCanvas: unwind open saves, compositing open layers.
        while c.pop_and_composite() {}
    });
}

/// Get the width of the canvas.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sk_canvas_get_width(canvas: *const sk_canvas_t) -> i32 {
    catch_panic(|| canvas.as_ref().map_or(0, |c| c.width))
}

/// Get the height of the canvas.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sk_canvas_get_height(canvas: *const sk_canvas_t) -> i32 {
    catch_panic(|| canvas.as_ref().map_or(0, |c| c.height))
}

/// Save the current transformation matrix and clip stack.
///
/// Returns the save count **before** the save, exactly like upstream
/// `SkCanvas::save` (1 for the first save on a fresh canvas): passing the
/// returned value to [`sk_canvas_restore_to_count`] undoes this save and
/// everything saved after it. Returns 0 if `canvas` is null.
///
/// # Safety
/// `canvas` must be null or a live handle from [`sk_surface_lock_canvas`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sk_canvas_save(canvas: *mut sk_canvas_t) -> i32 {
    catch_panic(|| {
        let Some(c) = canvas.as_mut() else {
            return 0;
        };
        i32::try_from(c.state.push_frame(None)).unwrap_or(i32::MAX)
    })
}

/// Save a layer, like `SkCanvas::saveLayer`.
///
/// Later draws go into an offscreen layer until the matching
/// [`sk_canvas_restore`] (or [`sk_canvas_release`]), which composites it
/// through the clip in effect here using `paint`'s alpha, blend mode, color
/// filter and image filter. `bounds` (local coordinates), if given, clips
/// what is drawn into the layer, as in Skia; the image filter's result may
/// still spread past it, up to the clip. Both may be null. Inside the layer
/// only clips set after this call (and `bounds`) apply, as in Skia.
///
/// Returns the same value as `SkCanvas::saveLayer()` (and
/// [`sk_canvas_save`]): the save count *before* this call in Skia's
/// 1-based counting (1 for the first save, 2 for a nested one, ...).
/// Returns 0 if `canvas` is null.
///
/// # Safety
/// `canvas` must be null or a live locked canvas; `bounds` must be null or
/// point to a valid `sk_rect_t`; `paint` must be null or a live paint
/// handle. The paint is copied, so it may be released afterwards.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sk_canvas_save_layer(
    canvas: *mut sk_canvas_t,
    bounds: *const sk_rect_t,
    paint: *const sk_paint_t,
) -> i32 {
    catch_panic(|| {
        use skia_rs_core::cast::scalar_from_i32;

        let Some(c) = canvas.as_mut() else {
            return 0;
        };
        let bounds = bounds.as_ref().map(|b| Rect::from(*b));
        let paint = RefCounted::get_ref(paint).cloned();
        let (_, (ox, oy)) = c.target();
        // The surface, in the coordinates of the current target's pixels:
        // bounds nested filtered layers by the real device, not the parent
        // layer.
        let device = Rect::new(
            scalar_from_i32(-ox),
            scalar_from_i32(-oy),
            scalar_from_i32(c.width - ox),
            scalar_from_i32(c.height - oy),
        );
        let (rect, content, paint) = {
            let inner = c.canvas_with_state();
            let rec = skia_rs_canvas::SaveLayerRec {
                bounds: bounds.as_ref(),
                paint: paint.as_ref(),
                flags: skia_rs_canvas::SaveLayerFlags::NONE,
            };
            let (rect, content) = inner.layer_bounds_and_content_within(&rec, &device);
            let paint = inner.layer_paint(paint.as_ref(), &rect);
            (rect, content, paint)
        };
        let (w, h) = (rect.width().max(0), rect.height().max(0));
        // A save is always pushed (`SkCanvas::saveLayer` cannot fail), so the
        // matching restore always balances. If the layer's pixels cannot be
        // allocated the layer is empty instead: draws into it are dropped and
        // the restore composites nothing.
        let buffer = try_new_layer_buffer(w, h).unwrap_or_else(|| PixelBuffer::new(0, 0));
        let pixels = Box::into_raw(Box::new(buffer));
        let layer = FfiLayer {
            pixels,
            origin: (rect.left + ox, rect.top + oy),
            content: skia_rs_core::IRect::new(
                content.left + ox,
                content.top + oy,
                content.right + ox,
                content.bottom + oy,
            ),
            parent: c.buffer,
            paint,
        };
        let count = c.state.push_frame(Some(layer));
        c.buffer = pixels;
        i32::try_from(count).unwrap_or(i32::MAX)
    })
}

/// Restore the most recently saved matrix and clip, like `SkCanvas::restore`.
///
/// If that save was a [`sk_canvas_save_layer`], its
/// offscreen layer is composited into the layer or surface below, through
/// the outer clip, with the layer paint's alpha, blend mode, color filter
/// and image filter. Does nothing when there is no save to restore.
///
/// # Safety
/// `canvas` must be null or a canvas from [`sk_surface_lock_canvas`] that
/// has not been released.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sk_canvas_restore(canvas: *mut sk_canvas_t) {
    catch_panic_void(|| {
        if let Some(c) = canvas.as_mut() {
            c.pop_and_composite();
        }
    });
}

/// Get the canvas's save count, exactly like upstream `SkCanvas::getSaveCount`.
///
/// It is 1 for a freshly locked canvas, plus one for every save
/// ([`sk_canvas_save`] / [`sk_canvas_save_layer`]) that has not been
/// restored yet. Returns 0 if `canvas` is null.
///
/// # Safety
/// `canvas` must be null or a live handle from [`sk_surface_lock_canvas`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sk_canvas_get_save_count(canvas: *const sk_canvas_t) -> i32 {
    catch_panic(|| {
        canvas.as_ref().map_or(0, |c| {
            i32::try_from(c.state.save_count()).unwrap_or(i32::MAX)
        })
    })
}

/// Restore until the save count is back to `save_count`, exactly like
/// upstream `SkCanvas::restoreToCount`.
///
/// `save_count` is a value previously returned by [`sk_canvas_save`],
/// [`sk_canvas_save_layer`] or [`sk_canvas_get_save_count`]; the save that
/// returned it and every save made after it are undone, and afterwards
/// [`sk_canvas_get_save_count`] is `save_count`. In particular
/// `sk_canvas_restore_to_count(c, sk_canvas_get_save_count(c))` is a no-op.
/// Layers opened in between are composited in order, innermost first,
/// exactly as individual [`sk_canvas_restore`] calls would. Values of 1 or
/// less restore everything; a value greater than the current save count is
/// a no-op.
///
/// # Safety
/// `canvas` must be null or a live handle from [`sk_surface_lock_canvas`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sk_canvas_restore_to_count(canvas: *mut sk_canvas_t, save_count: i32) {
    catch_panic_void(|| {
        let Some(c) = canvas.as_mut() else {
            return;
        };
        let target = usize::try_from(save_count).unwrap_or(0).max(1);
        while c.state.save_count() > target {
            if !c.pop_and_composite() {
                break;
            }
        }
    });
}

/// Concatenate a matrix onto the canvas's current transform.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sk_canvas_concat(canvas: *mut sk_canvas_t, matrix: *const sk_matrix_t) {
    catch_panic_void(|| {
        let Some(c) = canvas.as_mut() else { return };
        let Some(m) = matrix.as_ref() else { return };
        let mat: Matrix = (*m).into();
        c.state.matrix = c.state.matrix.concat(&mat);
    });
}

/// Translate the canvas coordinate system.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sk_canvas_translate(canvas: *mut sk_canvas_t, dx: f32, dy: f32) {
    catch_panic_void(|| {
        if let Some(c) = canvas.as_mut() {
            c.state.matrix = c.state.matrix.concat(&Matrix::translate(dx, dy));
        }
    });
}

/// Scale the canvas coordinate system.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sk_canvas_scale(canvas: *mut sk_canvas_t, sx: f32, sy: f32) {
    catch_panic_void(|| {
        if let Some(c) = canvas.as_mut() {
            c.state.matrix = c.state.matrix.concat(&Matrix::scale(sx, sy));
        }
    });
}

/// Rotate the canvas coordinate system (degrees).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sk_canvas_rotate(canvas: *mut sk_canvas_t, degrees: f32) {
    catch_panic_void(|| {
        if let Some(c) = canvas.as_mut() {
            let r = degrees.to_radians();
            c.state.matrix = c.state.matrix.concat(&Matrix::rotate(r));
        }
    });
}

/// Clear the canvas with a color.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sk_canvas_clear(canvas: *mut sk_canvas_t, color: sk_color_t) {
    catch_panic_void(|| {
        let Some(c) = canvas.as_mut() else { return };
        // Route through `canvas_with_state` (not the bare `canvas()`) so
        // `clear` respects the canvas's current clip stack, matching
        // upstream `SkCanvas::clear` semantics.
        let mut inner = c.canvas_with_state();
        inner.clear(Color(color));
    });
}

/// Draw a rect on the canvas, honoring the canvas's current transform and
/// clip stack.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sk_canvas_draw_rect(
    canvas: *mut sk_canvas_t,
    rect: *const sk_rect_t,
    paint: *const sk_paint_t,
) {
    catch_panic_void(|| {
        let Some(c) = canvas.as_mut() else { return };
        let Some(r) = rect.as_ref() else { return };
        // Copy paint out of the ref-counted cell so it doesn't alias `c`
        // while we mutably borrow the canvas.
        let Some(p) = RefCounted::get_ref(paint).cloned() else {
            return;
        };
        let mut inner = c.canvas_with_state();
        inner.draw_rect(&Rect::from(*r), &p);
    });
}

/// Draw a path on the canvas, honoring the canvas's current transform and
/// clip stack.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sk_canvas_draw_path(
    canvas: *mut sk_canvas_t,
    path: *const sk_path_t,
    paint: *const sk_paint_t,
) {
    catch_panic_void(|| {
        let Some(c) = canvas.as_mut() else { return };
        let Some(owned_path) = RefCounted::get_ref(path).cloned() else {
            return;
        };
        let Some(p) = RefCounted::get_ref(paint).cloned() else {
            return;
        };
        let mut inner = c.canvas_with_state();
        inner.draw_path(&owned_path, &p);
    });
}

/// Intersect or subtract a rectangle from the clip.
///
/// `rect` is interpreted in the canvas's **current** coordinate system; the
/// resulting clip is fixed in device space and is unaffected by later
/// transform changes (matching upstream `SkCanvas::clipRect`).
///
/// `op` follows upstream `SkClipOp`: 0 = Difference, 1 = Intersect (see
/// `decode_clip_op`). Returns false if the canvas handle or `rect` is null,
/// `op` is out of range, or the canvas already holds
/// [`SK_MAX_CLIP_ENTRIES`] clips (the clip is then unchanged); otherwise
/// true. Consecutive hard-edged (`anti_alias` false) intersections under a
/// scale/translate transform are merged and count as one.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sk_canvas_clip_rect(
    canvas: *mut sk_canvas_t,
    rect: *const sk_rect_t,
    op: sk_clip_op_t,
    anti_alias: bool,
) -> bool {
    catch_panic(|| {
        let Some(c) = canvas.as_mut() else {
            return false;
        };
        let Some(r) = rect.as_ref() else {
            return false;
        };
        let Some(clip_op) = decode_clip_op(op) else {
            return false;
        };
        c.state.push_clip(ClipEntry::Rect {
            rect: Rect::from(*r),
            matrix: c.state.matrix,
            op: clip_op,
            anti_alias,
        })
    })
}

/// Intersect or subtract a path from the clip.
///
/// `path` is interpreted in the canvas's **current** coordinate system; the
/// resulting clip is fixed in device space and is unaffected by later
/// transform changes (matching upstream `SkCanvas::clipPath`).
///
/// `op` follows upstream `SkClipOp`; see `decode_clip_op`. Returns false
/// if the canvas handle or `path` is null, `op` is out of range, or the
/// canvas already holds [`SK_MAX_CLIP_ENTRIES`] clips (the clip is then
/// unchanged).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sk_canvas_clip_path(
    canvas: *mut sk_canvas_t,
    path: *const sk_path_t,
    op: sk_clip_op_t,
    anti_alias: bool,
) -> bool {
    catch_panic(|| {
        let Some(c) = canvas.as_mut() else {
            return false;
        };
        let Some(p) = RefCounted::get_ref(path) else {
            return false;
        };
        let Some(clip_op) = decode_clip_op(op) else {
            return false;
        };
        c.state.push_clip(ClipEntry::Path {
            path: Box::new(p.clone()),
            matrix: c.state.matrix,
            op: clip_op,
            anti_alias,
        })
    })
}

/// Fill `out` with the device-space integer clip bounds of this canvas.
///
/// Returns true on success. With no clips `out` is the device bounds
/// `[0, 0, width, height]` (inside a layer, the layer's content bounds:
/// its `bounds` hint, if one was given); an empty clip gives
/// `[0, 0, 0, 0]`, as `SkCanvas::getDeviceClipBounds`.
///
/// # Safety
/// `canvas` must be null or a live canvas handle, and `out` must be null or
/// point to writable memory for one `sk_irect_t`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sk_canvas_get_clip_ibounds(
    canvas: *mut sk_canvas_t,
    out: *mut sk_irect_t,
) -> bool {
    catch_panic(|| {
        let Some(c) = canvas.as_mut() else {
            return false;
        };
        let Some(dst) = out.as_mut() else {
            return false;
        };
        // Inside a layer the transient canvas is in the layer's pixels:
        // shift back to device space, as getDeviceClipBounds reports.
        let (_, (ox, oy)) = c.target();
        let inner = c.canvas_with_state();
        let bounds = inner.clip_bounds();
        // An empty clip is (0, 0, 0, 0), as getDeviceClipBounds reports it,
        // not a zero-size rect at the layer origin.
        *dst = if bounds.is_empty() {
            sk_irect_t {
                left: 0,
                top: 0,
                right: 0,
                bottom: 0,
            }
        } else {
            sk_irect_t {
                left: skia_rs_core::cast::floor_to_i32(bounds.left) + ox,
                top: skia_rs_core::cast::floor_to_i32(bounds.top) + oy,
                right: skia_rs_core::cast::ceil_to_i32(bounds.right) + ox,
                bottom: skia_rs_core::cast::ceil_to_i32(bounds.bottom) + oy,
            }
        };
        true
    })
}

// =============================================================================
// Image API (Reference Counted)
// =============================================================================

/// Reference counted image type.
pub type sk_image_t = RefCounted<skia_rs_codec::Image>;

/// Decode an encoded image (PNG/JPEG/…) from a byte buffer.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sk_image_from_encoded(data: *const u8, len: usize) -> *mut sk_image_t {
    catch_panic(|| {
        if len == 0 {
            return ptr::null_mut();
        }
        let Some(bytes) = checked_slice(data, len) else {
            return ptr::null_mut();
        };
        skia_rs_codec::decode_image(bytes).map_or(ptr::null_mut(), RefCounted::new)
    })
}

/// Create an image filled with a single color.
///
/// Returns null if either dimension is not strictly positive or if
/// `width * height * 4` exceeds [`SK_MAX_PIXEL_BYTES`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sk_image_from_color(
    width: i32,
    height: i32,
    color: sk_color_t,
) -> *mut sk_image_t {
    catch_panic(|| {
        if !pixel_dimensions_ok(width, height) {
            return ptr::null_mut();
        }
        skia_rs_codec::Image::from_color(width, height, color)
            .map_or(ptr::null_mut(), RefCounted::new)
    })
}

/// Increment the reference count of an image.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sk_image_ref(image: *mut sk_image_t) {
    catch_panic_void(|| RefCounted::ref_ptr(image));
}

/// Decrement the reference count of an image.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sk_image_unref(image: *mut sk_image_t) {
    catch_panic_void(|| {
        RefCounted::unref_ptr(image);
    });
}

/// Get the reference count of an image.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sk_image_get_refcnt(image: *const sk_image_t) -> u32 {
    catch_panic(|| RefCounted::get_count(image))
}

/// Get the image width.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sk_image_get_width(image: *const sk_image_t) -> i32 {
    catch_panic(|| RefCounted::get_ref(image).map_or(0, skia_rs_canvas::Image::width))
}

/// Get the image height.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sk_image_get_height(image: *const sk_image_t) -> i32 {
    catch_panic(|| RefCounted::get_ref(image).map_or(0, skia_rs_canvas::Image::height))
}

/// Encode an image as PNG into a caller-allocated buffer.
///
/// Returns the number of bytes written. If `dst` is null or `dst_len` is 0,
/// returns the required buffer size without writing. Returns 0 on failure.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sk_image_encode_png(
    image: *const sk_image_t,
    dst: *mut u8,
    dst_len: usize,
) -> usize {
    catch_panic(|| {
        use skia_rs_codec::ImageEncoder;
        let Some(img) = RefCounted::get_ref(image) else {
            return 0;
        };
        let encoder = skia_rs_codec::PngEncoder::new();
        let Ok(bytes) = encoder.encode_bytes(img) else {
            return 0;
        };
        if dst.is_null() || dst_len == 0 {
            return bytes.len();
        }
        if dst_len < bytes.len() {
            return 0;
        }
        ptr::copy_nonoverlapping(bytes.as_ptr(), dst, bytes.len());
        bytes.len()
    })
}

// =============================================================================
// Typeface / Font API (Reference Counted)
// =============================================================================

/// Reference counted typeface type.
pub type sk_typeface_t = RefCounted<TypefaceRef>;

/// Reference counted font type (typeface + size + options).
pub type sk_font_t = RefCounted<Font>;

/// Create the default typeface.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sk_typeface_default() -> *mut sk_typeface_t {
    catch_panic(|| RefCounted::new(Arc::new(Typeface::default_typeface())))
}

/// Load a typeface from raw font file data (TTF/OTF).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sk_typeface_from_data(data: *const u8, len: usize) -> *mut sk_typeface_t {
    catch_panic(|| {
        if len == 0 {
            return ptr::null_mut();
        }
        let Some(bytes) = checked_slice(data, len) else {
            return ptr::null_mut();
        };
        Typeface::from_data(bytes.to_vec())
            .map_or(ptr::null_mut(), |t| RefCounted::new(Arc::new(t)))
    })
}

/// Increment typeface refcount.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sk_typeface_ref(tf: *mut sk_typeface_t) {
    catch_panic_void(|| RefCounted::ref_ptr(tf));
}

/// Decrement typeface refcount.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sk_typeface_unref(tf: *mut sk_typeface_t) {
    catch_panic_void(|| {
        RefCounted::unref_ptr(tf);
    });
}

/// Get typeface refcount.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sk_typeface_get_refcnt(tf: *const sk_typeface_t) -> u32 {
    catch_panic(|| RefCounted::get_count(tf))
}

/// Get the typeface's units-per-em.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sk_typeface_units_per_em(tf: *const sk_typeface_t) -> u16 {
    catch_panic(|| RefCounted::get_ref(tf).map_or(0, |t| t.units_per_em()))
}

/// Get the typeface's glyph count.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sk_typeface_glyph_count(tf: *const sk_typeface_t) -> u16 {
    catch_panic(|| RefCounted::get_ref(tf).map_or(0, |t| t.glyph_count()))
}

/// Create a font from a typeface and size.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sk_font_new(tf: *const sk_typeface_t, size: f32) -> *mut sk_font_t {
    catch_panic(|| {
        let Some(t) = RefCounted::get_ref(tf) else {
            return ptr::null_mut();
        };
        RefCounted::new(Font::new(t.clone(), size))
    })
}

/// Increment font refcount.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sk_font_ref(font: *mut sk_font_t) {
    catch_panic_void(|| RefCounted::ref_ptr(font));
}

/// Decrement font refcount.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sk_font_unref(font: *mut sk_font_t) {
    catch_panic_void(|| {
        RefCounted::unref_ptr(font);
    });
}

/// Get font size.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sk_font_get_size(font: *const sk_font_t) -> f32 {
    catch_panic(|| RefCounted::get_ref(font).map_or(0.0, skia_rs_text::Font::size))
}

/// Measure a UTF-8 text string at the font's current size.
///
/// `text` points to `text_len` bytes of UTF-8; it does not need to be
/// NUL-terminated (the terminator, if any, must not be counted in
/// `text_len`). Returns the advance width in pixels; a negative return
/// indicates a null/invalid font, a null `text`, an impossible `text_len`
/// or invalid UTF-8.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sk_font_measure_text(
    font: *const sk_font_t,
    text: *const c_char,
    text_len: usize,
) -> f32 {
    catch_panic(|| {
        let Some(f) = RefCounted::get_ref(font) else {
            return -1.0;
        };
        let Some(bytes) = checked_slice(text.cast::<u8>(), text_len) else {
            return -1.0;
        };
        let Ok(s) = std::str::from_utf8(bytes) else {
            return -1.0;
        };
        f.measure_text(s)
    })
}

// =============================================================================
// Shader API (Reference Counted)
// =============================================================================

/// Reference counted shader type.
pub type sk_shader_t = RefCounted<ShaderRef>;

/// Increment shader refcount.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sk_shader_ref(shader: *mut sk_shader_t) {
    catch_panic_void(|| RefCounted::ref_ptr(shader));
}

/// Decrement shader refcount.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sk_shader_unref(shader: *mut sk_shader_t) {
    catch_panic_void(|| {
        RefCounted::unref_ptr(shader);
    });
}

/// Get shader refcount.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sk_shader_get_refcnt(shader: *const sk_shader_t) -> u32 {
    catch_panic(|| RefCounted::get_count(shader))
}

/// Copy a gradient's caller-supplied color stops (and optional positions)
/// into owned vectors. Returns `None` if `count` is 0 or either array fails
/// [`checked_slice`] validation (`positions` may be null, meaning "evenly
/// spaced").
///
/// # Safety
/// `colors` must point to `count` readable [`sk_color4f_t`] values, and
/// `positions`, if non-null, to `count` readable `f32` values.
unsafe fn gradient_stops(
    colors: *const sk_color4f_t,
    positions: *const f32,
    count: usize,
) -> Option<(Vec<Color4f>, Option<Vec<Scalar>>)> {
    if count == 0 {
        return None;
    }
    let colors_vec: Vec<Color4f> = checked_slice(colors, count)?
        .iter()
        .copied()
        .map(Into::into)
        .collect();
    let positions_vec = if positions.is_null() {
        None
    } else {
        Some(checked_slice(positions, count)?.to_vec())
    };
    Some((colors_vec, positions_vec))
}

/// Create a linear gradient shader.
///
/// `colors` must point to `count` entries. `positions` is either null
/// (stops are evenly spaced) or points to `count` entries, one per color.
/// `tile_mode` maps to [`TileMode`]: 0=Clamp, 1=Repeat, 2=Mirror, 3=Decal.
/// Returns null if `colors` is null, `count` is 0 or `tile_mode` is out of
/// range.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sk_shader_new_linear_gradient(
    start: sk_point_t,
    end: sk_point_t,
    colors: *const sk_color4f_t,
    positions: *const f32,
    count: usize,
    tile_mode: u32,
) -> *mut sk_shader_t {
    catch_panic(|| {
        let Some((colors_vec, positions_vec)) = gradient_stops(colors, positions, count) else {
            return ptr::null_mut();
        };
        let Some(tile_mode) = decode_tile_mode(tile_mode) else {
            return ptr::null_mut();
        };
        let grad = LinearGradient::new(
            start.into(),
            end.into(),
            colors_vec,
            positions_vec,
            tile_mode,
        );
        let shader: ShaderRef = Arc::new(grad);
        RefCounted::new(shader)
    })
}

/// Create a radial gradient shader.
///
/// `colors`, `positions`, `count` and `tile_mode` follow the same contract
/// as [`sk_shader_new_linear_gradient`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sk_shader_new_radial_gradient(
    center: sk_point_t,
    radius: f32,
    colors: *const sk_color4f_t,
    positions: *const f32,
    count: usize,
    tile_mode: u32,
) -> *mut sk_shader_t {
    catch_panic(|| {
        let Some((colors_vec, positions_vec)) = gradient_stops(colors, positions, count) else {
            return ptr::null_mut();
        };
        let Some(tile_mode) = decode_tile_mode(tile_mode) else {
            return ptr::null_mut();
        };
        let grad = RadialGradient::new(center.into(), radius, colors_vec, positions_vec, tile_mode);
        let shader: ShaderRef = Arc::new(grad);
        RefCounted::new(shader)
    })
}

/// Create a sweep gradient shader (always clamped).
///
/// `colors`, `positions` and `count` follow the same contract as
/// [`sk_shader_new_linear_gradient`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sk_shader_new_sweep_gradient(
    center: sk_point_t,
    start_angle: f32,
    end_angle: f32,
    colors: *const sk_color4f_t,
    positions: *const f32,
    count: usize,
) -> *mut sk_shader_t {
    catch_panic(|| {
        let Some((colors_vec, positions_vec)) = gradient_stops(colors, positions, count) else {
            return ptr::null_mut();
        };
        let grad = SweepGradient::new(
            center.into(),
            start_angle,
            end_angle,
            colors_vec,
            positions_vec,
            TileMode::Clamp,
        );
        let shader: ShaderRef = Arc::new(grad);
        RefCounted::new(shader)
    })
}

// =============================================================================
// Color Filter API (Reference Counted)
// =============================================================================

/// Reference counted color filter.
pub type sk_colorfilter_t = RefCounted<ColorFilterRef>;

/// Increment color filter refcount.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sk_colorfilter_ref(f: *mut sk_colorfilter_t) {
    catch_panic_void(|| RefCounted::ref_ptr(f));
}

/// Decrement color filter refcount.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sk_colorfilter_unref(f: *mut sk_colorfilter_t) {
    catch_panic_void(|| {
        RefCounted::unref_ptr(f);
    });
}

/// Create an identity color-matrix filter.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sk_colorfilter_new_identity() -> *mut sk_colorfilter_t {
    catch_panic(|| {
        let cf: ColorFilterRef = Arc::new(ColorMatrixFilter::identity());
        RefCounted::new(cf)
    })
}

/// Create a saturation color filter (1.0 = identity, 0.0 = grayscale).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sk_colorfilter_new_saturation(amount: f32) -> *mut sk_colorfilter_t {
    catch_panic(|| {
        let cf: ColorFilterRef = Arc::new(ColorMatrixFilter::saturation(amount));
        RefCounted::new(cf)
    })
}

/// Create a color-matrix filter from 20 floats (row-major 4x5).
///
/// `values` must point to 20 readable floats. Returns null if `values` is
/// null or not aligned for `float`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sk_colorfilter_new_matrix(values: *const f32) -> *mut sk_colorfilter_t {
    catch_panic(|| {
        let Some(values) = checked_slice(values, 20) else {
            return ptr::null_mut();
        };
        let mut m = [0.0f32; 20];
        m.copy_from_slice(values);
        let cf: ColorFilterRef = Arc::new(ColorMatrixFilter::new(m));
        RefCounted::new(cf)
    })
}

// =============================================================================
// Mask Filter API (Reference Counted)
// =============================================================================

/// Reference counted mask filter.
pub type sk_maskfilter_t = RefCounted<MaskFilterRef>;

/// Increment mask filter refcount.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sk_maskfilter_ref(f: *mut sk_maskfilter_t) {
    catch_panic_void(|| RefCounted::ref_ptr(f));
}

/// Decrement mask filter refcount.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sk_maskfilter_unref(f: *mut sk_maskfilter_t) {
    catch_panic_void(|| {
        RefCounted::unref_ptr(f);
    });
}

/// Create a blur mask filter with the given sigma (pixels).
///
/// `style` follows [`BlurStyle`]: 0=Normal, 1=Solid, 2=Outer, 3=Inner.
/// Returns null if `style` is out of range (it is never silently coerced to
/// Normal).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sk_maskfilter_new_blur(style: u32, sigma: f32) -> *mut sk_maskfilter_t {
    catch_panic(|| {
        let s = match style {
            0 => BlurStyle::Normal,
            1 => BlurStyle::Solid,
            2 => BlurStyle::Outer,
            3 => BlurStyle::Inner,
            _ => return ptr::null_mut(),
        };
        let mf: MaskFilterRef = Arc::new(BlurMaskFilter::new(s, sigma));
        RefCounted::new(mf)
    })
}

// =============================================================================
// Image Filter API (Reference Counted)
// =============================================================================

/// Reference counted image filter.
pub type sk_imagefilter_t = RefCounted<ImageFilterRef>;

/// Increment image filter refcount.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sk_imagefilter_ref(f: *mut sk_imagefilter_t) {
    catch_panic_void(|| RefCounted::ref_ptr(f));
}

/// Decrement image filter refcount.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sk_imagefilter_unref(f: *mut sk_imagefilter_t) {
    catch_panic_void(|| {
        RefCounted::unref_ptr(f);
    });
}

/// Create a Gaussian blur image filter.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sk_imagefilter_new_blur(
    sigma_x: f32,
    sigma_y: f32,
    tile_mode: u32,
) -> *mut sk_imagefilter_t {
    catch_panic(|| {
        let Some(tile_mode) = decode_tile_mode(tile_mode) else {
            return ptr::null_mut();
        };
        let filter = skia_rs_paint::BlurImageFilter::new(sigma_x, sigma_y, tile_mode);
        let ifref: ImageFilterRef = Arc::new(filter);
        RefCounted::new(ifref)
    })
}

// =============================================================================
// Matrix44 API (4x4 matrix, column-major)
// =============================================================================

/// C-compatible 4x4 matrix structure (column-major).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct sk_matrix44_t {
    /// Matrix values in column-major order (m[col * 4 + row]).
    pub values: [f32; 16],
}

impl Default for sk_matrix44_t {
    fn default() -> Self {
        Self {
            values: Matrix44::IDENTITY.values,
        }
    }
}

impl From<Matrix44> for sk_matrix44_t {
    fn from(m: Matrix44) -> Self {
        Self { values: m.values }
    }
}

impl From<sk_matrix44_t> for Matrix44 {
    fn from(m: sk_matrix44_t) -> Self {
        Self { values: m.values }
    }
}

/// Create an identity [`sk_matrix44_t`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sk_matrix44_new() -> sk_matrix44_t {
    catch_panic(sk_matrix44_t::default)
}

/// Construct a [`sk_matrix44_t`] from 16 column-major floats.
///
/// `values` must point to 16 readable floats. Returns the identity matrix
/// if `values` is null or not aligned for `float`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sk_matrix44_from_array(values: *const f32) -> sk_matrix44_t {
    catch_panic(|| {
        let Some(values) = checked_slice(values, 16) else {
            return sk_matrix44_t::default();
        };
        let mut out = [0.0f32; 16];
        out.copy_from_slice(values);
        sk_matrix44_t { values: out }
    })
}

/// Map a 2D point through a 4x4 matrix (projects through W).
///
/// `result` may alias `point` (in-place mapping); inputs are read via
/// [`ptr::read`] before writing through `result` — see
/// [`sk_matrix_concat`] for why that ordering matters.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sk_matrix44_map_point(
    matrix: *const sk_matrix44_t,
    point: *const sk_point_t,
    result: *mut sk_point_t,
) {
    catch_panic_void(|| {
        if matrix.is_null() || point.is_null() || result.is_null() {
            return;
        }
        let mat: Matrix44 = ptr::read(matrix).into();
        let pt: Point = ptr::read(point).into();
        let out: sk_point_t = mat.map_point(pt).into();
        ptr::write(result, out);
    });
}

/// Invert a 4x4 matrix. Returns true on success; `result` is unchanged if
/// the matrix is singular.
///
/// `result` may alias `matrix` (in-place inversion); `matrix` is read via
/// [`ptr::read`] before writing through `result` — see
/// [`sk_matrix_concat`] for why that ordering matters.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sk_matrix44_invert(
    matrix: *const sk_matrix44_t,
    result: *mut sk_matrix44_t,
) -> bool {
    catch_panic(|| {
        if matrix.is_null() || result.is_null() {
            return false;
        }
        let mat: Matrix44 = ptr::read(matrix).into();
        mat.invert().is_some_and(|inv| {
            let out: sk_matrix44_t = inv.into();
            ptr::write(result, out);
            true
        })
    })
}

/// Return true if the matrix is the identity matrix.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sk_matrix44_is_identity(matrix: *const sk_matrix44_t) -> bool {
    catch_panic(|| {
        let Some(m) = matrix.as_ref() else {
            return false;
        };
        let mat: Matrix44 = (*m).into();
        mat.is_identity()
    })
}

/// Return the determinant of the matrix.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sk_matrix44_determinant(matrix: *const sk_matrix44_t) -> f32 {
    catch_panic(|| {
        let Some(m) = matrix.as_ref() else {
            return 0.0;
        };
        let mat: Matrix44 = (*m).into();
        mat.determinant()
    })
}

/// Concatenate two 4x4 matrices: `*result = a * b`.
///
/// `result` may alias `a` and/or `b` (in-place concat); inputs are read via
/// [`ptr::read`] before writing through `result` — see
/// [`sk_matrix_concat`] for why that ordering matters.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sk_matrix44_concat(
    result: *mut sk_matrix44_t,
    a: *const sk_matrix44_t,
    b: *const sk_matrix44_t,
) {
    catch_panic_void(|| {
        if result.is_null() || a.is_null() || b.is_null() {
            return;
        }
        let ma: Matrix44 = ptr::read(a).into();
        let mb: Matrix44 = ptr::read(b).into();
        let out: sk_matrix44_t = ma.concat(&mb).into();
        ptr::write(result, out);
    });
}

// =============================================================================
// ColorSpace API (Reference Counted)
// =============================================================================

/// Reference counted [`ColorSpace`].
pub type sk_colorspace_t = RefCounted<ColorSpace>;

/// Create a new sRGB color space.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sk_colorspace_new_srgb() -> *mut sk_colorspace_t {
    catch_panic(|| RefCounted::new(ColorSpace::srgb()))
}

/// Create a new linear sRGB color space.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sk_colorspace_new_srgb_linear() -> *mut sk_colorspace_t {
    catch_panic(|| RefCounted::new(ColorSpace::srgb_linear()))
}

/// Create a new Display P3 color space.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sk_colorspace_new_display_p3() -> *mut sk_colorspace_t {
    catch_panic(|| RefCounted::new(ColorSpace::display_p3()))
}

/// Parse a color space from a raw ICC profile byte buffer. Returns null on
/// failure (malformed profile, missing `acsp` magic, etc.).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sk_colorspace_from_icc(
    data: *const u8,
    len: usize,
) -> *mut sk_colorspace_t {
    catch_panic(|| {
        if len == 0 {
            return ptr::null_mut();
        }
        let Some(bytes) = checked_slice(data, len) else {
            return ptr::null_mut();
        };
        let Some(profile) = IccProfile::from_bytes(bytes) else {
            return ptr::null_mut();
        };
        RefCounted::new(profile.color_space().clone())
    })
}

/// Return true if this color space is sRGB.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sk_colorspace_is_srgb(cs: *const sk_colorspace_t) -> bool {
    catch_panic(|| RefCounted::get_ref(cs).is_some_and(skia_rs_core::ColorSpace::is_srgb))
}

/// Return true if this color space has a linear transfer function.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sk_colorspace_is_linear(cs: *const sk_colorspace_t) -> bool {
    catch_panic(|| RefCounted::get_ref(cs).is_some_and(skia_rs_core::ColorSpace::is_linear))
}

/// Increment color space refcount.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sk_colorspace_ref(cs: *mut sk_colorspace_t) {
    catch_panic_void(|| RefCounted::ref_ptr(cs));
}

/// Decrement color space refcount.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sk_colorspace_unref(cs: *mut sk_colorspace_t) {
    catch_panic_void(|| {
        RefCounted::unref_ptr(cs);
    });
}

// =============================================================================
// TextBlob API (Reference Counted)
// =============================================================================

/// Reference counted [`TextBlob`].
pub type sk_textblob_t = RefCounted<TextBlob>;

/// Build a text blob from `text_len` bytes of UTF-8 at `text`.
///
/// The string does not need to be NUL-terminated (the terminator, if any,
/// must not be counted in `text_len`). Returns null if `text` or `font` is
/// null, `text_len` is impossible, or the bytes are not valid UTF-8.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sk_textblob_make_from_text(
    text: *const c_char,
    text_len: usize,
    font: *const sk_font_t,
) -> *mut sk_textblob_t {
    catch_panic(|| {
        let Some(f) = RefCounted::get_ref(font) else {
            return ptr::null_mut();
        };
        let Some(bytes) = checked_slice(text.cast::<u8>(), text_len) else {
            return ptr::null_mut();
        };
        let Ok(s) = std::str::from_utf8(bytes) else {
            return ptr::null_mut();
        };
        let blob = TextBlob::from_text(s, f, Point::new(0.0, 0.0));
        RefCounted::new(blob)
    })
}

/// Increment text blob refcount.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sk_textblob_ref(blob: *mut sk_textblob_t) {
    catch_panic_void(|| RefCounted::ref_ptr(blob));
}

/// Decrement text blob refcount.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sk_textblob_unref(blob: *mut sk_textblob_t) {
    catch_panic_void(|| {
        RefCounted::unref_ptr(blob);
    });
}

/// Get text blob bounds.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sk_textblob_get_bounds(
    blob: *const sk_textblob_t,
    out: *mut sk_rect_t,
) -> bool {
    catch_panic(|| {
        if let (Some(b), Some(dst)) = (RefCounted::get_ref(blob), out.as_mut()) {
            *dst = b.bounds().into();
            true
        } else {
            false
        }
    })
}

/// Draw a text blob on a canvas at `(x, y)`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sk_canvas_draw_text_blob(
    canvas: *mut sk_canvas_t,
    blob: *const sk_textblob_t,
    x: f32,
    y: f32,
    paint: *const sk_paint_t,
) -> bool {
    catch_panic(|| {
        let Some(canvas_ref) = canvas.as_mut() else {
            return false;
        };
        let Some(blob_ref) = RefCounted::get_ref(blob).cloned() else {
            return false;
        };
        let Some(paint_ref) = RefCounted::get_ref(paint).cloned() else {
            return false;
        };
        let mut inner = canvas_ref.canvas_with_state();
        inner.draw_text_blob(&blob_ref, x, y, &paint_ref);
        true
    })
}

// =============================================================================
// Picture / PictureRecorder API
// =============================================================================

/// Reference counted [`Picture`](skia_rs_canvas::Picture).
pub type sk_picture_t = RefCounted<PictureRef>;

/// Opaque picture recorder. Not reference counted — single ownership.
///
/// The FFI recorder does not use the workspace [`PictureRecorder`](skia_rs_canvas::PictureRecorder) directly
/// because that type's recording API returns an unboxed mutable reference
/// that cannot cross the FFI boundary cleanly. Instead we track our own
/// [`DrawCommand`](skia_rs_canvas::DrawCommand) stream and wrap it into a [`Picture`](skia_rs_canvas::Picture) at finish time,
/// calling [`Picture::from_parts`](skia_rs_canvas::Picture::from_parts).
pub struct sk_picture_recorder_t {
    /// Accumulated draw commands while recording. Swapped out on finish.
    commands: Vec<skia_rs_canvas::DrawCommand>,
    /// Cull rect recorded by `begin_recording`.
    cull_rect: Rect,
    /// State of the borrowed recording canvas (if any). Only the save stack
    /// is used (to drop unbalanced restores): transforms are recorded as
    /// commands and geometry stays local, so playback applies them; never
    /// bake the matrix or clips here into recorded geometry.
    state: Option<CanvasState>,
    recording: bool,
    /// Liveness flag shared with every [`sk_recording_canvas_t`] handed out
    /// by [`sk_picture_recorder_begin_recording`]. Cleared *before* the
    /// recorder is freed so outstanding recording-canvas handles can detect
    /// use-after-free without ever dereferencing the (now dangling)
    /// `recorder` pointer — see [`resolve_recording_canvas`].
    alive: Arc<AtomicBool>,
}

/// Create a new picture recorder.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sk_picture_recorder_new() -> *mut sk_picture_recorder_t {
    catch_panic(|| {
        Box::into_raw(Box::new(sk_picture_recorder_t {
            commands: Vec::new(),
            cull_rect: Rect::EMPTY,
            state: None,
            recording: false,
            alive: Arc::new(AtomicBool::new(true)),
        }))
    })
}

/// Destroy a picture recorder.
///
/// Any outstanding [`sk_recording_canvas_t`] handles are left dangling by
/// design (the caller is responsible for releasing them), but every
/// `sk_recording_canvas_*` entry point checks the shared liveness flag
/// before touching the recorder, so calling them after this returns errors
/// out safely instead of dereferencing freed memory.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sk_picture_recorder_delete(r: *mut sk_picture_recorder_t) {
    catch_panic_void(|| {
        if !r.is_null() {
            (*r).alive.store(false, Ordering::Release);
            drop(Box::from_raw(r));
        }
    });
}

/// Recording canvas handle. Returned by
/// [`sk_picture_recorder_begin_recording`] and accepted by
/// `sk_recording_canvas_*` — it is **not** interchangeable with
/// [`sk_canvas_t`] (which is raster-backed).
pub struct sk_recording_canvas_t {
    /// Points back to the owning recorder. The recorder outlives the
    /// recording canvas under normal use, but callers can delete the
    /// recorder early — [`resolve_recording_canvas`] checks `alive` before
    /// ever dereferencing this pointer, so that case is handled safely
    /// rather than relying on caller discipline.
    recorder: *mut sk_picture_recorder_t,
    /// Cloned from the owning recorder's `alive` flag at `begin_recording`
    /// time. Never dereferences `recorder`.
    alive: Arc<AtomicBool>,
}

/// Resolve a recording-canvas handle to its recorder's active
/// `(commands, state)` pair.
///
/// The two returned references borrow **disjoint fields** of the recorder
/// (`commands` and the contents of `state`), each projected straight from
/// the raw recorder pointer. No `&mut` to the recorder as a whole is ever
/// created, so the two exclusive borrows never overlap.
///
/// Returns `None` if the handle is null, the recorder that created it has
/// since been deleted (checked via the shared `alive` flag *before* the
/// `recorder` pointer is ever dereferenced — deleting the recorder frees
/// that memory, so touching it afterwards would be undefined behavior), or
/// the recorder's `state` (only populated between `begin_recording` and
/// `finish_recording`) is absent.
///
/// # Safety
/// `canvas` must be null or a live handle returned by
/// [`sk_picture_recorder_begin_recording`], and the caller must not hold
/// any other reference into the recorder for `'a`.
unsafe fn resolve_recording_canvas<'a>(
    canvas: *mut sk_recording_canvas_t,
) -> Option<(
    &'a mut Vec<skia_rs_canvas::DrawCommand>,
    &'a mut CanvasState,
)> {
    let rc = canvas.as_ref()?;
    if !rc.alive.load(Ordering::Acquire) {
        return None;
    }
    let recorder: *mut sk_picture_recorder_t = rc.recorder;
    if recorder.is_null() {
        return None;
    }
    // Field projections through the raw pointer: `commands` and `state` are
    // disjoint, so these two `&mut` never alias each other.
    let state_ptr: *mut Option<CanvasState> = &raw mut (*recorder).state;
    let commands_ptr: *mut Vec<skia_rs_canvas::DrawCommand> = &raw mut (*recorder).commands;
    let state = (&mut *state_ptr).as_mut()?;
    Some((&mut *commands_ptr, state))
}

/// Begin recording into a fresh picture.
///
/// Returns a recording canvas handle that draw ops append to. The caller
/// drops the handle via [`sk_recording_canvas_release`] but **must** call
/// [`sk_picture_recorder_finish_recording`] to get the recorded picture.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sk_picture_recorder_begin_recording(
    r: *mut sk_picture_recorder_t,
    bounds: *const sk_rect_t,
) -> *mut sk_recording_canvas_t {
    catch_panic(|| {
        let Some(rec) = r.as_mut() else {
            return ptr::null_mut();
        };
        if rec.recording {
            return ptr::null_mut();
        }
        let cull = bounds.as_ref().map_or(Rect::EMPTY, |b| Rect::from(*b));
        rec.commands.clear();
        rec.cull_rect = cull;
        rec.recording = true;
        rec.state = Some(CanvasState::new());
        let alive = rec.alive.clone();
        Box::into_raw(Box::new(sk_recording_canvas_t { recorder: r, alive }))
    })
}

/// Release a recording canvas handle acquired via
/// [`sk_picture_recorder_begin_recording`]. Does *not* finalize the
/// recording — call [`sk_picture_recorder_finish_recording`] for that.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sk_recording_canvas_release(canvas: *mut sk_recording_canvas_t) {
    catch_panic_void(|| {
        if !canvas.is_null() {
            drop(Box::from_raw(canvas));
        }
    });
}

/// Finish recording and return the captured picture. Returns null if the
/// recorder was not recording. After this call the recorder can be reused
/// with another [`sk_picture_recorder_begin_recording`].
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sk_picture_recorder_finish_recording(
    r: *mut sk_picture_recorder_t,
) -> *mut sk_picture_t {
    catch_panic(|| {
        let Some(rec) = r.as_mut() else {
            return ptr::null_mut();
        };
        if !rec.recording {
            return ptr::null_mut();
        }
        rec.recording = false;
        rec.state = None;
        let commands = std::mem::take(&mut rec.commands);
        let picture = Arc::new(skia_rs_canvas::Picture::from_parts(commands, rec.cull_rect));
        RefCounted::new(picture)
    })
}

/// Push a save onto the recording canvas's state.
///
/// Returns the same value as `SkCanvas::save()`: the save count *before*
/// this call in Skia's 1-based counting (1 for the first save). Returns 0
/// if the handle is null or its recorder was deleted.
///
/// Like `SkPicture`, the recording stores the save and later transform ops
/// as commands and keeps geometry in local coordinates, so playback composes
/// with the target canvas's own matrix and path effects see local geometry.
///
/// # Safety
/// `canvas` must be null or a recording canvas handle from
/// `sk_picture_recorder_begin_recording`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sk_recording_canvas_save(canvas: *mut sk_recording_canvas_t) -> i32 {
    catch_panic(|| {
        let Some((commands, state)) = resolve_recording_canvas(canvas) else {
            return 0;
        };
        commands.push(skia_rs_canvas::DrawCommand::Save);
        i32::try_from(state.push_frame(None)).unwrap_or(i32::MAX)
    })
}

/// Pop a save on the recording canvas's state.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sk_recording_canvas_restore(canvas: *mut sk_recording_canvas_t) {
    catch_panic_void(|| {
        let Some((commands, state)) = resolve_recording_canvas(canvas) else {
            return;
        };
        // The recording canvas never opens layers, so the popped frame has
        // nothing to composite.
        if state.pop_frame().is_some() {
            commands.push(skia_rs_canvas::DrawCommand::Restore);
        }
    });
}

/// Translate the recording canvas's current transform.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sk_recording_canvas_translate(
    canvas: *mut sk_recording_canvas_t,
    dx: f32,
    dy: f32,
) {
    catch_panic_void(|| {
        let Some((commands, _)) = resolve_recording_canvas(canvas) else {
            return;
        };
        commands.push(skia_rs_canvas::DrawCommand::Translate { dx, dy });
    });
}

/// Draw a rect into the recording canvas. The rect is recorded in local
/// coordinates; the transform ops recorded before it are replayed on top of
/// the playback canvas's matrix, as with `SkPicture`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sk_recording_canvas_draw_rect(
    canvas: *mut sk_recording_canvas_t,
    rect: *const sk_rect_t,
    paint: *const sk_paint_t,
) {
    catch_panic_void(|| {
        let Some((commands, _)) = resolve_recording_canvas(canvas) else {
            return;
        };
        let Some(r) = rect.as_ref() else { return };
        let Some(p) = RefCounted::get_ref(paint).cloned() else {
            return;
        };
        commands.push(skia_rs_canvas::DrawCommand::DrawRect {
            rect: Rect::from(*r),
            paint: p,
        });
    });
}

/// Draw a path into the recording canvas.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sk_recording_canvas_draw_path(
    canvas: *mut sk_recording_canvas_t,
    path: *const sk_path_t,
    paint: *const sk_paint_t,
) {
    catch_panic_void(|| {
        let Some((commands, _)) = resolve_recording_canvas(canvas) else {
            return;
        };
        let Some(path_ref) = RefCounted::get_ref(path).cloned() else {
            return;
        };
        let Some(p) = RefCounted::get_ref(paint).cloned() else {
            return;
        };
        commands.push(skia_rs_canvas::DrawCommand::DrawPath {
            path: path_ref,
            paint: p,
        });
    });
}

/// Play a recorded picture back onto a raster canvas.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sk_picture_playback(
    picture: *const sk_picture_t,
    canvas: *mut sk_canvas_t,
) -> bool {
    catch_panic(|| {
        let Some(pic) = RefCounted::get_ref(picture) else {
            return false;
        };
        let pic_clone = pic.clone();
        let Some(c) = canvas.as_mut() else {
            return false;
        };
        let mut inner = c.canvas_with_state();
        pic_clone.playback(&mut inner);
        true
    })
}

/// Get the picture's cull rect.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sk_picture_get_cull_rect(
    picture: *const sk_picture_t,
    out: *mut sk_rect_t,
) -> bool {
    catch_panic(|| {
        if let (Some(p), Some(dst)) = (RefCounted::get_ref(picture), out.as_mut()) {
            *dst = p.cull_rect().into();
            true
        } else {
            false
        }
    })
}

/// Get the approximate operation count of a picture.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sk_picture_approximate_op_count(picture: *const sk_picture_t) -> usize {
    catch_panic(|| RefCounted::get_ref(picture).map_or(0, |p| p.approximate_op_count()))
}

/// Increment picture refcount.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sk_picture_ref(picture: *mut sk_picture_t) {
    catch_panic_void(|| RefCounted::ref_ptr(picture));
}

/// Decrement picture refcount.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sk_picture_unref(picture: *mut sk_picture_t) {
    catch_panic_void(|| {
        RefCounted::unref_ptr(picture);
    });
}

// =============================================================================
// Region API (Reference Counted)
// =============================================================================

/// Reference counted [`Region`].
pub type sk_region_t = RefCounted<Region>;

/// Create a new, empty region.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sk_region_new() -> *mut sk_region_t {
    catch_panic(|| RefCounted::new(Region::new()))
}

/// Set the region to a single integer rectangle. Returns true if the rect
/// was non-empty (the region now holds it), false if empty (the region is
/// cleared).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sk_region_set_rect(
    region: *mut sk_region_t,
    rect: *const sk_irect_t,
) -> bool {
    catch_panic(|| {
        let Some(r) = RefCounted::get_mut(region) else {
            return false;
        };
        let Some(src) = rect.as_ref() else {
            return false;
        };
        r.set_rect(IRect::new(src.left, src.top, src.right, src.bottom))
    })
}

/// Apply a rect op on the region.
///
/// `op` follows upstream `SkRegion::Op`; see `decode_region_op`. Returns
/// false if `op` is out of range.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sk_region_op_rect(
    region: *mut sk_region_t,
    rect: *const sk_irect_t,
    op: sk_region_op_t,
) -> bool {
    catch_panic(|| {
        let Some(r) = RefCounted::get_mut(region) else {
            return false;
        };
        let Some(src) = rect.as_ref() else {
            return false;
        };
        let Some(region_op) = decode_region_op(op) else {
            return false;
        };
        r.op_rect(
            IRect::new(src.left, src.top, src.right, src.bottom),
            region_op,
        )
    })
}

/// Get the region's integer bounds.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sk_region_get_bounds(
    region: *const sk_region_t,
    out: *mut sk_irect_t,
) -> bool {
    catch_panic(|| {
        if let (Some(r), Some(dst)) = (RefCounted::get_ref(region), out.as_mut()) {
            let b = r.bounds();
            *dst = sk_irect_t {
                left: b.left,
                top: b.top,
                right: b.right,
                bottom: b.bottom,
            };
            true
        } else {
            false
        }
    })
}

/// Return true if the region is empty.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sk_region_is_empty(region: *const sk_region_t) -> bool {
    catch_panic(|| RefCounted::get_ref(region).is_none_or(skia_rs_core::Region::is_empty))
}

/// Return true if the region contains a point.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sk_region_contains(region: *const sk_region_t, x: i32, y: i32) -> bool {
    catch_panic(|| RefCounted::get_ref(region).is_some_and(|r| r.contains(x, y)))
}

/// Increment region refcount.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sk_region_ref(region: *mut sk_region_t) {
    catch_panic_void(|| RefCounted::ref_ptr(region));
}

/// Decrement region refcount.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sk_region_unref(region: *mut sk_region_t) {
    catch_panic_void(|| {
        RefCounted::unref_ptr(region);
    });
}

// =============================================================================
// PathEffect API (Reference Counted)
// =============================================================================

/// Reference counted [`PathEffectRef`].
pub type sk_patheffect_t = RefCounted<PathEffectRef>;

/// Create a dash path effect.
///
/// `intervals` must be non-null with an even `count` of at least 2
/// non-negative entries; like `SkDashPathEffect::Make`, an odd `count`
/// returns null.
/// `phase` shifts where the pattern starts. Returns null if the intervals
/// are invalid (empty, negative, or sum to 0).
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sk_patheffect_new_dash(
    intervals: *const f32,
    count: usize,
    phase: f32,
) -> *mut sk_patheffect_t {
    catch_panic(|| {
        if count == 0 {
            return ptr::null_mut();
        }
        let Some(src) = checked_slice(intervals, count) else {
            return ptr::null_mut();
        };
        DashEffect::new(src.to_vec(), phase).map_or(ptr::null_mut(), |e| {
            let pe: PathEffectRef = Arc::new(e);
            RefCounted::new(pe)
        })
    })
}

/// Create a trim path effect. `start` and `end` are normalized lengths
/// in [0, 1]. `mode` follows upstream `SkTrimPathEffect::Mode`; see
/// `decode_trim_mode`. Returns null if `mode` is out of range.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sk_patheffect_new_trim(
    start: f32,
    end: f32,
    mode: sk_trim_mode_t,
) -> *mut sk_patheffect_t {
    catch_panic(|| {
        let Some(trim_mode) = decode_trim_mode(mode) else {
            return ptr::null_mut();
        };
        TrimEffect::new(start, end, trim_mode).map_or(ptr::null_mut(), |e| {
            let pe: PathEffectRef = Arc::new(e);
            RefCounted::new(pe)
        })
    })
}

/// Attach a path effect to a paint, or clear it if `effect` is null. The
/// paint takes its own [`Arc`] reference; the caller retains their own.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sk_paint_set_path_effect(
    paint: *mut sk_paint_t,
    effect: *const sk_patheffect_t,
) {
    catch_panic_void(|| {
        if let Some(p) = RefCounted::get_mut(paint) {
            if effect.is_null() {
                p.set_path_effect(None);
            } else if let Some(e) = RefCounted::get_ref(effect) {
                p.set_path_effect(Some(e.clone()));
            }
        }
    });
}

/// Increment path effect refcount.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sk_patheffect_ref(effect: *mut sk_patheffect_t) {
    catch_panic_void(|| RefCounted::ref_ptr(effect));
}

/// Decrement path effect refcount.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn sk_patheffect_unref(effect: *mut sk_patheffect_t) {
    catch_panic_void(|| {
        RefCounted::unref_ptr(effect);
    });
}

// Silence unused import warnings — these types are needed for re-exports and
// conversion glue declared elsewhere in the crate, but rustc can't see them
// used directly.
#[allow(dead_code)]
const fn _unused_deps() {
    let _: Option<IPoint> = None;
    let _: Option<IRect> = None;
    let _: Option<ISize> = None;
    let _: Option<Size> = None;
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    #[test]
    fn test_surface_creation() {
        unsafe {
            let surface = sk_surface_new_raster(100, 100);
            assert!(!surface.is_null());
            assert_eq!(sk_surface_get_width(surface), 100);
            assert_eq!(sk_surface_get_height(surface), 100);
            assert_eq!(sk_surface_get_refcnt(surface), 1);
            sk_surface_unref(surface);
        }
    }

    #[test]
    fn test_surface_refcounting() {
        unsafe {
            let surface = sk_surface_new_raster(100, 100);
            assert_eq!(sk_surface_get_refcnt(surface), 1);
            assert!(sk_surface_is_unique(surface));

            sk_surface_ref(surface);
            assert_eq!(sk_surface_get_refcnt(surface), 2);
            assert!(!sk_surface_is_unique(surface));

            sk_surface_unref(surface);
            assert_eq!(sk_surface_get_refcnt(surface), 1);
            assert!(sk_surface_is_unique(surface));

            sk_surface_unref(surface); // Frees it.
        }
    }

    #[test]
    fn test_paint_operations() {
        unsafe {
            let paint = sk_paint_new();
            assert!(!paint.is_null());
            assert_eq!(sk_paint_get_refcnt(paint), 1);

            sk_paint_set_color(paint, 0xFF00_00FF); // Blue
            assert_eq!(sk_paint_get_color(paint), 0xFF00_00FF);

            sk_paint_set_stroke_width(paint, 2.0);
            assert!((sk_paint_get_stroke_width(paint) - 2.0).abs() < f32::EPSILON);

            sk_paint_delete(paint);
        }
    }

    #[test]
    fn test_paint_refcounting() {
        unsafe {
            let paint = sk_paint_new();
            assert_eq!(sk_paint_get_refcnt(paint), 1);

            sk_paint_ref(paint);
            assert_eq!(sk_paint_get_refcnt(paint), 2);

            sk_paint_unref(paint);
            assert_eq!(sk_paint_get_refcnt(paint), 1);

            let paint2 = sk_paint_clone(paint);
            assert_eq!(sk_paint_get_refcnt(paint), 1);
            assert_eq!(sk_paint_get_refcnt(paint2), 1);

            sk_paint_unref(paint);
            sk_paint_unref(paint2);
        }
    }

    #[test]
    fn test_path_builder() {
        unsafe {
            let builder = sk_pathbuilder_new();
            assert!(!builder.is_null());

            sk_pathbuilder_move_to(builder, 0.0, 0.0);
            sk_pathbuilder_line_to(builder, 100.0, 0.0);
            sk_pathbuilder_line_to(builder, 100.0, 100.0);
            sk_pathbuilder_close(builder);

            let path = sk_pathbuilder_detach(builder);
            assert!(!path.is_null());
            assert!(!sk_path_is_empty(path));
            assert_eq!(sk_path_get_refcnt(path), 1);

            let mut bounds = sk_rect_t::default();
            sk_path_get_bounds(path, &raw mut bounds);
            assert!((bounds.left - 0.0).abs() < f32::EPSILON);
            assert!((bounds.right - 100.0).abs() < f32::EPSILON);

            sk_path_delete(path);
            sk_pathbuilder_delete(builder);
        }
    }

    #[test]
    fn test_path_iteration() {
        unsafe {
            let b = sk_pathbuilder_new();
            sk_pathbuilder_move_to(b, 1.0, 2.0);
            sk_pathbuilder_line_to(b, 10.0, 20.0);
            sk_pathbuilder_close(b);
            let path = sk_pathbuilder_detach(b);
            sk_pathbuilder_delete(b);

            let it = sk_path_iter_new(path);
            assert!(!it.is_null());

            let mut pts = [sk_point_t::default(); 4];
            let mut w: f32 = 0.0;

            let v0 = sk_path_iter_next(it, pts.as_mut_ptr(), &raw mut w);
            assert_eq!(v0, SK_PATH_VERB_MOVE);
            assert!((pts[0].x - 1.0).abs() < f32::EPSILON);
            assert!((pts[0].y - 2.0).abs() < f32::EPSILON);

            let v1 = sk_path_iter_next(it, pts.as_mut_ptr(), &raw mut w);
            assert_eq!(v1, SK_PATH_VERB_LINE);
            assert!((pts[0].x - 10.0).abs() < f32::EPSILON);
            assert!((pts[0].y - 20.0).abs() < f32::EPSILON);

            let v2 = sk_path_iter_next(it, pts.as_mut_ptr(), &raw mut w);
            assert_eq!(v2, SK_PATH_VERB_CLOSE);

            let v3 = sk_path_iter_next(it, pts.as_mut_ptr(), &raw mut w);
            assert_eq!(v3, SK_PATH_VERB_DONE);

            sk_path_iter_delete(it);
            sk_path_unref(path);
        }
    }

    #[test]
    fn test_path_refcounting() {
        unsafe {
            let path = sk_path_new();
            assert_eq!(sk_path_get_refcnt(path), 1);

            sk_path_ref(path);
            assert_eq!(sk_path_get_refcnt(path), 2);

            let path2 = sk_path_clone(path);
            assert_eq!(sk_path_get_refcnt(path), 2);
            assert_eq!(sk_path_get_refcnt(path2), 1);

            sk_path_unref(path);
            assert_eq!(sk_path_get_refcnt(path), 1);

            sk_path_unref(path);
            sk_path_unref(path2);
        }
    }

    #[test]
    fn test_matrix_operations() {
        unsafe {
            let mut matrix = sk_matrix_t::default();
            sk_matrix_set_translate(&raw mut matrix, 10.0, 20.0);

            let point = sk_point_t { x: 0.0, y: 0.0 };
            let mut result = sk_point_t::default();
            sk_matrix_map_point(&raw const matrix, &raw const point, &raw mut result);

            assert!((result.x - 10.0).abs() < f32::EPSILON);
            assert!((result.y - 20.0).abs() < f32::EPSILON);
        }
    }

    #[test]
    fn test_matrix_invert() {
        unsafe {
            let mut matrix = sk_matrix_t::default();
            sk_matrix_set_scale(&raw mut matrix, 2.0, 4.0);
            let mut inv = sk_matrix_t::default();
            assert!(sk_matrix_invert(&raw const matrix, &raw mut inv));
            // (2,4) scaled then halved/quartered should return origin-offset.
            let p = sk_point_t { x: 2.0, y: 4.0 };
            let mut r = sk_point_t::default();
            sk_matrix_map_point(&raw const inv, &raw const p, &raw mut r);
            assert!((r.x - 1.0).abs() < f32::EPSILON);
            assert!((r.y - 1.0).abs() < f32::EPSILON);

            // Singular matrix should fail.
            let zero = sk_matrix_t { values: [0.0; 9] };
            assert!(!sk_matrix_invert(&raw const zero, &raw mut inv));
        }
    }

    #[test]
    fn test_matrix_is_identity_and_determinant() {
        unsafe {
            let m = sk_matrix_t::default();
            assert!(sk_matrix_is_identity(&raw const m));
            assert!((sk_matrix_determinant(&raw const m) - 1.0).abs() < f32::EPSILON);
        }
    }

    #[test]
    fn test_draw_rect() {
        unsafe {
            let surface = sk_surface_new_raster(100, 100);
            let paint = sk_paint_new();
            sk_paint_set_color(paint, 0xFFFF_0000);
            sk_surface_clear(surface, 0xFFFF_FFFF);

            let rect = sk_rect_t {
                left: 10.0,
                top: 10.0,
                right: 50.0,
                bottom: 50.0,
            };
            sk_surface_draw_rect(surface, &raw const rect, paint);

            let mut buf = vec![0u8; 100 * 100 * 4];
            assert_eq!(
                sk_surface_read_pixels(surface, buf.as_mut_ptr(), buf.len()),
                buf.len()
            );
            // (20, 20) is inside the rect: opaque red (RGBA byte order).
            let inside = (20 * 100 + 20) * 4;
            assert_eq!(&buf[inside..inside + 4], &[255, 0, 0, 255]);
            // (5, 5) is outside the rect: still the white clear color.
            let outside = (5 * 100 + 5) * 4;
            assert_eq!(&buf[outside..outside + 4], &[255, 255, 255, 255]);

            sk_paint_delete(paint);
            sk_surface_unref(surface);
            assert!(!sk_last_call_panicked());
        }
    }

    #[test]
    fn test_refcnt_utility() {
        unsafe {
            let surface = sk_surface_new_raster(100, 100);

            let ptr = surface as *const sk_refcnt_t;
            assert_eq!(sk_refcnt_get_count(ptr), 1);
            assert!(sk_refcnt_is_unique(ptr));

            sk_surface_ref(surface);
            assert_eq!(sk_refcnt_get_count(ptr), 2);
            assert!(!sk_refcnt_is_unique(ptr));

            sk_surface_unref(surface);
            sk_surface_unref(surface);
        }
    }

    #[test]
    fn test_refcnt_utility_rejects_untagged_pointer() {
        // Construct a raw AtomicU32 that happens to have the layout of a
        // legacy "refcount at offset 0" but no magic tag. The hardened
        // generic entry points must reject it.
        let fake = Box::into_raw(Box::new([0u32; 4]));
        unsafe {
            let ptr = fake as *const sk_refcnt_t;
            assert_eq!(sk_refcnt_get_count(ptr), 0);
            assert!(!sk_refcnt_is_unique(ptr));
            drop(Box::from_raw(fake));
        }
    }

    #[test]
    fn test_panic_catcher_sets_flag_and_returns_default() {
        // Clear any previous panic state.
        let _ = sk_last_call_panicked();
        assert!(!sk_last_call_panicked());

        // Deliberately trigger a panic inside the wrapper. `catch_panic`
        // returns T::default(), and the flag must come back true.
        let v: u32 = catch_panic(|| panic!("boom"));
        assert_eq!(v, 0);
        assert!(sk_last_call_panicked());

        // Flag auto-clears on read.
        assert!(!sk_last_call_panicked());
    }

    #[test]
    fn test_abi_init() {
        assert!(!abi::sk_abi_is_compatible(99, 0));
        assert!(sk_init(1, 0));
        assert!(sk_is_initialized());
        // A second compatible call still succeeds.
        assert!(sk_init(1, 0));
        // An incompatible call returns false but does not un-initialize.
        assert!(!sk_init(99, 99));
        assert!(sk_is_initialized());
    }

    #[test]
    fn test_cross_thread_refcount_stress() {
        use std::thread;

        unsafe {
            let paint = sk_paint_new();
            // Guard: drops to 1 only after all threads finish.
            sk_paint_ref(paint); // Refcount: 2 (one for us, one for threads)

            let n_threads = 8usize;
            let iters = 1_000usize;

            let ptr = paint as usize;
            let done = Arc::new(AtomicUsize::new(0));

            let handles: Vec<_> = (0..n_threads)
                .map(|_| {
                    let d = done.clone();
                    thread::spawn(move || {
                        let p = ptr as *mut sk_paint_t;
                        for _ in 0..iters {
                            sk_paint_ref(p);
                            sk_paint_unref(p);
                        }
                        d.fetch_add(1, Ordering::SeqCst);
                    })
                })
                .collect();

            for h in handles {
                h.join().unwrap();
            }

            assert_eq!(done.load(Ordering::SeqCst), n_threads);
            // After all ref/unref pairs cancel, refcount is 2.
            assert_eq!(sk_paint_get_refcnt(paint), 2);
            sk_paint_unref(paint);
            sk_paint_unref(paint);
        }
    }

    #[test]
    fn test_shader_linear_gradient() {
        unsafe {
            let colors = [
                sk_color4f_t {
                    r: 1.0,
                    g: 0.0,
                    b: 0.0,
                    a: 1.0,
                },
                sk_color4f_t {
                    r: 0.0,
                    g: 0.0,
                    b: 1.0,
                    a: 1.0,
                },
            ];
            let shader = sk_shader_new_linear_gradient(
                sk_point_t { x: 0.0, y: 0.0 },
                sk_point_t { x: 10.0, y: 10.0 },
                colors.as_ptr(),
                ptr::null(),
                2,
                0, // clamp
            );
            assert!(!shader.is_null());
            assert_eq!(sk_shader_get_refcnt(shader), 1);

            let paint = sk_paint_new();
            sk_paint_set_shader(paint, shader);
            // Paint holds its own Arc to the ShaderRef; the refcount of the
            // *wrapper* is unchanged.
            assert_eq!(sk_shader_get_refcnt(shader), 1);

            sk_paint_set_shader(paint, ptr::null());
            sk_paint_unref(paint);
            sk_shader_unref(shader);
        }
    }

    #[test]
    fn test_colorfilter_and_maskfilter() {
        unsafe {
            let cf = sk_colorfilter_new_saturation(0.5);
            assert!(!cf.is_null());
            let mf = sk_maskfilter_new_blur(0, 2.0);
            assert!(!mf.is_null());
            let imf = sk_imagefilter_new_blur(2.0, 2.0, 0);
            assert!(!imf.is_null());

            let paint = sk_paint_new();
            sk_paint_set_color_filter(paint, cf);
            sk_paint_set_mask_filter(paint, mf);
            sk_paint_set_image_filter(paint, imf);
            sk_paint_set_color_filter(paint, ptr::null());
            sk_paint_set_mask_filter(paint, ptr::null());
            sk_paint_set_image_filter(paint, ptr::null());
            sk_paint_unref(paint);

            sk_colorfilter_unref(cf);
            sk_maskfilter_unref(mf);
            sk_imagefilter_unref(imf);
        }
    }

    #[test]
    fn test_image_from_color_and_encode() {
        unsafe {
            let img = sk_image_from_color(8, 8, 0xFF00_FF00);
            assert!(!img.is_null());
            assert_eq!(sk_image_get_width(img), 8);
            assert_eq!(sk_image_get_height(img), 8);

            // Query size.
            let needed = sk_image_encode_png(img, ptr::null_mut(), 0);
            assert!(needed > 0);

            // Encode into a sized buffer.
            let mut buf = vec![0u8; needed];
            let wrote = sk_image_encode_png(img, buf.as_mut_ptr(), buf.len());
            assert_eq!(wrote, needed);
            // PNG magic.
            assert_eq!(&buf[0..4], b"\x89PNG");

            sk_image_unref(img);
        }
    }

    #[test]
    fn test_typeface_and_font() {
        unsafe {
            let tf = sk_typeface_default();
            assert!(!tf.is_null());
            let font = sk_font_new(tf, 14.0);
            assert!(!font.is_null());
            assert!((sk_font_get_size(font) - 14.0).abs() < f32::EPSILON);
            sk_font_unref(font);
            sk_typeface_unref(tf);
        }
    }

    #[test]
    fn test_canvas_lifecycle() {
        unsafe {
            let surface = sk_surface_new_raster(32, 32);
            let canvas = sk_surface_lock_canvas(surface);
            assert!(!canvas.is_null());
            assert_eq!(sk_canvas_get_width(canvas), 32);
            assert_eq!(sk_canvas_get_height(canvas), 32);

            let n0 = sk_canvas_save(canvas);
            assert_eq!(n0, 1);
            sk_canvas_translate(canvas, 10.0, 5.0);
            sk_canvas_scale(canvas, 2.0, 2.0);

            sk_canvas_clear(canvas, 0xFFFF_FFFF);
            let paint = sk_paint_new();
            sk_paint_set_color(paint, 0xFFFF_0000);
            let rect = sk_rect_t {
                left: 0.0,
                top: 0.0,
                right: 5.0,
                bottom: 5.0,
            };
            sk_canvas_draw_rect(canvas, &raw const rect, paint);
            sk_paint_unref(paint);

            sk_canvas_restore(canvas);
            sk_canvas_release(canvas);

            // Local (0..5) under translate(10, 5) * scale(2, 2) is device
            // x 10..20, y 5..15; everything else keeps the white clear.
            let px = read_rgba(surface, 32, 32);
            let red = [255, 0, 0, 255];
            assert_eq!(px(10, 5), red, "top-left pixel of the rect");
            assert_eq!(px(19, 14), red, "bottom-right pixel of the rect");
            assert_eq!(px(15, 10), red);
            assert_eq!(px(9, 10), WHITE, "left of the rect");
            assert_eq!(px(20, 10), WHITE, "right of the rect");
            assert_eq!(px(15, 4), WHITE, "above the rect");
            assert_eq!(px(15, 15), WHITE, "below the rect");
            assert_eq!(px(2, 2), WHITE, "the rect ignored the transform");

            sk_surface_unref(surface);
            assert!(!sk_last_call_panicked());
        }
    }

    #[test]
    fn test_surface_read_pixels_copies() {
        unsafe {
            let surface = sk_surface_new_raster(4, 4);
            sk_surface_clear(surface, 0xFF11_2233);

            let mut buf = vec![0u8; 4 * 4 * 4];
            let wrote = sk_surface_read_pixels(surface, buf.as_mut_ptr(), buf.len());
            assert_eq!(wrote, buf.len());

            // Too-small buffer fails cleanly.
            let mut small = vec![0u8; 3];
            let wrote_small = sk_surface_read_pixels(surface, small.as_mut_ptr(), small.len());
            assert_eq!(wrote_small, 0);

            sk_surface_unref(surface);
        }
    }

    #[test]
    fn test_surface_read_pixels_unpremultiplies_for_unpremul_surface() {
        unsafe {
            // RGBA8888, Unpremul.
            let info = sk_imageinfo_t {
                width: 2,
                height: 2,
                color_type: 4,
                alpha_type: 3,
            };
            let surface = sk_surface_new_raster_with_info(&raw const info);
            assert!(!surface.is_null());

            // Half-transparent red — the surface's internal buffer stores
            // this premultiplied (~128,0,0,128), but a caller reading an
            // Unpremul-typed surface should see it unpremultiplied back to
            // ~255,0,0,128.
            sk_surface_clear(surface, 0x80FF_0000);

            // `peek_pixels` cannot convert a borrowed buffer — must reject
            // Unpremul surfaces.
            let mut px: *const u8 = ptr::null();
            let mut row_bytes: usize = 0;
            assert!(!sk_surface_peek_pixels(
                surface,
                &raw mut px,
                &raw mut row_bytes
            ));

            let mut buf = vec![0u8; 2 * 2 * 4];
            let wrote = sk_surface_read_pixels(surface, buf.as_mut_ptr(), buf.len());
            assert_eq!(wrote, buf.len());

            // Pixel 0: R close to 255 (unpremultiplied), A close to 128.
            assert!(buf[0] > 250, "expected unpremultiplied red, got {}", buf[0]);
            assert_eq!(buf[1], 0);
            assert_eq!(buf[2], 0);
            assert!((120..=136).contains(&buf[3]), "unexpected alpha {}", buf[3]);

            sk_surface_unref(surface);
            assert!(!sk_last_call_panicked());
        }
    }

    #[test]
    fn test_null_inputs_dont_crash() {
        unsafe {
            // Each of these must either no-op or return a default, never
            // unwind.
            sk_paint_set_color(ptr::null_mut(), 0);
            sk_paint_set_stroke_width(ptr::null_mut(), 1.0);
            sk_paint_unref(ptr::null_mut());
            sk_surface_unref(ptr::null_mut());
            let mut bounds = sk_rect_t::default();
            sk_path_get_bounds(ptr::null(), &raw mut bounds);
            sk_path_unref(ptr::null_mut());
            assert_eq!(
                sk_path_iter_next(ptr::null_mut(), ptr::null_mut(), ptr::null_mut()),
                SK_PATH_VERB_DONE
            );
            assert!(!sk_last_call_panicked());
        }
    }

    // =========================================================================
    // P7I additions — clip / save_layer / Matrix44 / ColorSpace / TextBlob /
    // Picture / Region / PathEffect
    // =========================================================================

    #[test]
    fn test_canvas_clip_rect_intersect_ffi() {
        unsafe {
            let surface = sk_surface_new_raster(10, 10);
            let canvas = sk_surface_lock_canvas(surface);
            sk_canvas_clear(canvas, 0xFF00_0000);

            // Intersect with a 4x4 inner square.
            let clip_rect = sk_rect_t {
                left: 3.0,
                top: 3.0,
                right: 7.0,
                bottom: 7.0,
            };
            assert!(sk_canvas_clip_rect(
                canvas,
                &raw const clip_rect,
                SkClipOp::Intersect as u32,
                false
            ));

            // Draw a full-canvas white rect — only the inner box survives.
            let paint = sk_paint_new();
            sk_paint_set_color(paint, 0xFFFF_FFFF);
            let big = sk_rect_t {
                left: 0.0,
                top: 0.0,
                right: 10.0,
                bottom: 10.0,
            };
            sk_canvas_draw_rect(canvas, &raw const big, paint);
            sk_paint_unref(paint);

            sk_canvas_release(canvas);

            // Check a pixel inside clip and outside clip.
            let mut buf = vec![0u8; 10 * 10 * 4];
            sk_surface_read_pixels(surface, buf.as_mut_ptr(), buf.len());
            // Pixel at (5,5) — inside clip — should be near white.
            let idx_inside = (5 * 10 + 5) * 4;
            assert!(buf[idx_inside] > 200);
            // Pixel at (0,0) — outside clip — should remain black.
            let idx_outside = 0;
            assert!(buf[idx_outside] < 40);

            sk_surface_unref(surface);
            assert!(!sk_last_call_panicked());
        }
    }

    #[test]
    fn test_sk_canvas_clear_respects_clip() {
        unsafe {
            let surface = sk_surface_new_raster(10, 10);
            let canvas = sk_surface_lock_canvas(surface);
            // Known background color (opaque blue).
            sk_canvas_clear(canvas, 0xFF00_00FF);

            // Intersect with a 4x4 inner square.
            let clip_rect = sk_rect_t {
                left: 3.0,
                top: 3.0,
                right: 7.0,
                bottom: 7.0,
            };
            assert!(sk_canvas_clip_rect(
                canvas,
                &raw const clip_rect,
                SkClipOp::Intersect as u32,
                false
            ));

            // `clear` must respect the current clip: only the inner box
            // should turn red.
            sk_canvas_clear(canvas, 0xFFFF_0000);

            sk_canvas_release(canvas);

            let mut buf = vec![0u8; 10 * 10 * 4];
            sk_surface_read_pixels(surface, buf.as_mut_ptr(), buf.len());
            // Pixel at (5,5) — inside clip — should be red.
            let idx_inside = (5 * 10 + 5) * 4;
            assert!(buf[idx_inside] > 200); // R
            assert!(buf[idx_inside + 2] < 40); // B
            // Pixel at (0,0) — outside clip — should remain blue.
            let idx_outside = 0;
            assert!(buf[idx_outside] < 40); // R
            assert!(buf[idx_outside + 2] > 200); // B

            sk_surface_unref(surface);
            assert!(!sk_last_call_panicked());
        }
    }

    #[test]
    fn test_canvas_clip_path_ffi() {
        unsafe {
            let surface = sk_surface_new_raster(10, 10);
            let canvas = sk_surface_lock_canvas(surface);
            sk_canvas_clear(canvas, 0xFF00_0000);

            let b = sk_pathbuilder_new();
            sk_pathbuilder_add_circle(b, 5.0, 5.0, 3.0);
            let path = sk_pathbuilder_detach(b);
            sk_pathbuilder_delete(b);

            assert!(sk_canvas_clip_path(
                canvas,
                path,
                SkClipOp::Intersect as u32,
                true
            ));

            // Fill the whole canvas: only the circle may turn white.
            let white = paint_with_color(0xFFFF_FFFF);
            sk_canvas_draw_rect(canvas, &raw const FULL, white);
            sk_paint_unref(white);

            sk_path_unref(path);
            sk_canvas_release(canvas);

            let px = read_rgba(surface, 10, 10);
            assert_eq!(px(5, 5), WHITE, "center of the clip circle");
            assert_eq!(px(4, 4), WHITE, "well inside the clip circle");
            // The corners and the edge midpoints are outside radius 3.
            for (x, y) in [
                (0, 0),
                (9, 0),
                (0, 9),
                (9, 9),
                (0, 5),
                (9, 5),
                (5, 0),
                (5, 9),
            ] {
                assert_eq!(px(x, y), BLACK, "({x}, {y}) is outside the clip circle");
            }

            sk_surface_unref(surface);
            assert!(!sk_last_call_panicked());
        }
    }

    #[test]
    fn test_canvas_clip_rect_rejects_invalid_op() {
        unsafe {
            let surface = sk_surface_new_raster(10, 10);
            let canvas = sk_surface_lock_canvas(surface);
            let rect = sk_rect_t {
                left: 0.0,
                top: 0.0,
                right: 5.0,
                bottom: 5.0,
            };
            // A valid op (Difference = 0) should work.
            assert!(sk_canvas_clip_rect(
                canvas,
                &raw const rect,
                SkClipOp::Difference as u32,
                false
            ));
            // An out-of-range raw op value must be rejected, not silently
            // coerced into a Rust enum (which would be UB) or defaulted.
            assert!(!sk_canvas_clip_rect(canvas, &raw const rect, 2, false));
            assert!(!sk_canvas_clip_rect(
                canvas,
                &raw const rect,
                u32::MAX,
                false
            ));
            sk_canvas_release(canvas);
            sk_surface_unref(surface);
        }
    }

    #[test]
    fn test_canvas_clip_path_rejects_invalid_op() {
        unsafe {
            let surface = sk_surface_new_raster(10, 10);
            let canvas = sk_surface_lock_canvas(surface);
            let b = sk_pathbuilder_new();
            sk_pathbuilder_add_circle(b, 5.0, 5.0, 3.0);
            let path = sk_pathbuilder_detach(b);
            sk_pathbuilder_delete(b);

            assert!(!sk_canvas_clip_path(canvas, path, 99, true));

            sk_path_unref(path);
            sk_canvas_release(canvas);
            sk_surface_unref(surface);
        }
    }

    #[test]
    fn test_region_op_rect_rejects_invalid_op() {
        unsafe {
            let r = sk_region_new();
            let rect = sk_irect_t {
                left: 0,
                top: 0,
                right: 10,
                bottom: 10,
            };
            assert!(sk_region_set_rect(r, &raw const rect));
            let other = sk_irect_t {
                left: 5,
                top: 5,
                right: 15,
                bottom: 15,
            };
            assert!(!sk_region_op_rect(r, &raw const other, 6));
            assert!(!sk_region_op_rect(r, &raw const other, u32::MAX));
            sk_region_unref(r);
        }
    }

    #[test]
    fn test_patheffect_new_trim_rejects_invalid_mode() {
        unsafe {
            let effect = sk_patheffect_new_trim(0.25, 0.75, 2);
            assert!(effect.is_null());
        }
    }

    #[test]
    fn test_canvas_save_layer_and_restore_ffi() {
        unsafe {
            let surface = sk_surface_new_raster(10, 10);
            let canvas = sk_surface_lock_canvas(surface);
            let n0 = sk_canvas_save(canvas);
            let n1 = sk_canvas_save_layer(canvas, ptr::null(), ptr::null());
            assert_eq!(n1, n0 + 1);
            sk_canvas_restore(canvas);
            sk_canvas_restore(canvas);
            sk_canvas_release(canvas);
            sk_surface_unref(surface);
        }
    }

    #[test]
    fn test_canvas_clip_ibounds_ffi() {
        unsafe {
            let surface = sk_surface_new_raster(10, 10);
            let canvas = sk_surface_lock_canvas(surface);
            let mut bounds = sk_irect_t::default();
            assert!(sk_canvas_get_clip_ibounds(canvas, &raw mut bounds));
            assert_eq!(bounds.right, 10);
            assert_eq!(bounds.bottom, 10);

            let inner = sk_rect_t {
                left: 2.0,
                top: 2.0,
                right: 6.0,
                bottom: 6.0,
            };
            sk_canvas_clip_rect(canvas, &raw const inner, SkClipOp::Intersect as u32, false);
            assert!(sk_canvas_get_clip_ibounds(canvas, &raw mut bounds));
            assert!(bounds.left >= 2 && bounds.right <= 6);

            sk_canvas_release(canvas);
            sk_surface_unref(surface);
        }
    }

    #[test]
    fn test_matrix44_new_is_identity_ffi() {
        unsafe {
            let m = sk_matrix44_new();
            assert!(sk_matrix44_is_identity(&raw const m));
            assert!((sk_matrix44_determinant(&raw const m) - 1.0).abs() < f32::EPSILON);
        }
    }

    #[test]
    fn test_matrix44_from_array_map_invert_ffi() {
        unsafe {
            // scale(2, 2, 2) — column-major.
            let values = [
                2.0, 0.0, 0.0, 0.0, // column 0
                0.0, 2.0, 0.0, 0.0, // column 1
                0.0, 0.0, 2.0, 0.0, // column 2
                0.0, 0.0, 0.0, 1.0, // column 3
            ];
            let m = sk_matrix44_from_array(values.as_ptr());
            assert!(!sk_matrix44_is_identity(&raw const m));

            let pt = sk_point_t { x: 3.0, y: 4.0 };
            let mut out = sk_point_t::default();
            sk_matrix44_map_point(&raw const m, &raw const pt, &raw mut out);
            assert!((out.x - 6.0).abs() < f32::EPSILON);
            assert!((out.y - 8.0).abs() < f32::EPSILON);

            let mut inv = sk_matrix44_new();
            assert!(sk_matrix44_invert(&raw const m, &raw mut inv));
            let mut roundtrip = sk_point_t::default();
            sk_matrix44_map_point(&raw const inv, &raw const out, &raw mut roundtrip);
            assert!((roundtrip.x - pt.x).abs() < 1e-4);
            assert!((roundtrip.y - pt.y).abs() < 1e-4);

            // Singular matrix rejects invert.
            let zero = sk_matrix44_t { values: [0.0; 16] };
            assert!(!sk_matrix44_invert(&raw const zero, &raw mut inv));
        }
    }

    #[test]
    fn test_matrix44_concat_ffi() {
        unsafe {
            // scale(2) * scale(3) = scale(6).
            let s2 = sk_matrix44_from_array(
                [
                    2.0, 0.0, 0.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 0.0, 1.0,
                ]
                .as_ptr(),
            );
            let s3 = sk_matrix44_from_array(
                [
                    3.0, 0.0, 0.0, 0.0, 0.0, 3.0, 0.0, 0.0, 0.0, 0.0, 3.0, 0.0, 0.0, 0.0, 0.0, 1.0,
                ]
                .as_ptr(),
            );
            let mut out = sk_matrix44_new();
            sk_matrix44_concat(&raw mut out, &raw const s2, &raw const s3);
            // map (1,1) -> (6, 6).
            let p = sk_point_t { x: 1.0, y: 1.0 };
            let mut mapped = sk_point_t::default();
            sk_matrix44_map_point(&raw const out, &raw const p, &raw mut mapped);
            assert!((mapped.x - 6.0).abs() < 1e-4);
            assert!((mapped.y - 6.0).abs() < 1e-4);
        }
    }

    #[test]
    fn test_colorspace_srgb_ffi() {
        unsafe {
            let cs = sk_colorspace_new_srgb();
            assert!(!cs.is_null());
            assert!(sk_colorspace_is_srgb(cs));
            assert!(!sk_colorspace_is_linear(cs));

            let linear = sk_colorspace_new_srgb_linear();
            assert!(!sk_colorspace_is_srgb(linear));
            assert!(sk_colorspace_is_linear(linear));
            sk_colorspace_unref(linear);

            let p3 = sk_colorspace_new_display_p3();
            assert!(!p3.is_null());
            assert!(!sk_colorspace_is_srgb(p3));
            sk_colorspace_unref(p3);

            sk_colorspace_ref(cs);
            assert_eq!(sk_refcnt_get_count(cs as *const sk_refcnt_t), 2);
            sk_colorspace_unref(cs);
            sk_colorspace_unref(cs);
        }
    }

    #[test]
    fn test_colorspace_from_icc_rejects_bad_data_ffi() {
        unsafe {
            let bogus = [0u8; 8];
            let cs = sk_colorspace_from_icc(bogus.as_ptr(), bogus.len());
            assert!(cs.is_null());
            assert!(!sk_last_call_panicked());
        }
    }

    #[test]
    fn test_textblob_make_and_draw_ffi() {
        // A tiny outline font with an 'A' glyph (shared with the text
        // crate's tests); the default typeface has no outlines to draw.
        const DEMO_TTF: &[u8] = include_bytes!("../../skia-rs-text/tests/fixtures/demo.ttf");

        unsafe {
            let tf = sk_typeface_from_data(DEMO_TTF.as_ptr(), DEMO_TTF.len());
            assert!(!tf.is_null());
            let font = sk_font_new(tf, 24.0);
            let text = b"A\0";
            let blob = sk_textblob_make_from_text(text.as_ptr().cast::<c_char>(), 1, font);
            assert!(!blob.is_null());

            let mut bounds = sk_rect_t::default();
            assert!(sk_textblob_get_bounds(blob, &raw mut bounds));

            let surface = sk_surface_new_raster(64, 32);
            let canvas = sk_surface_lock_canvas(surface);
            sk_canvas_clear(canvas, 0xFFFF_FFFF);
            let paint = sk_paint_new();
            sk_paint_set_color(paint, 0xFF00_0000);
            assert!(sk_canvas_draw_text_blob(canvas, blob, 4.0, 28.0, paint));
            sk_paint_unref(paint);
            sk_canvas_release(canvas);

            // The glyph must have left ink on the white background, and
            // only near where it was placed (x from 4, baseline 28, 24 px
            // font): the right half of the surface stays white.
            let px = read_rgba(surface, 64, 32);
            let inked = |x0: usize, x1: usize| {
                (0..32)
                    .flat_map(|y| (x0..x1).map(move |x| (x, y)))
                    .filter(|&(x, y)| px(x, y) != WHITE)
                    .count()
            };
            assert!(inked(0, 32) > 0, "drawing the blob left no ink");
            assert_eq!(inked(32, 64), 0, "ink far right of the glyph");

            sk_surface_unref(surface);
            sk_textblob_unref(blob);
            sk_font_unref(font);
            sk_typeface_unref(tf);
            assert!(!sk_last_call_panicked());
        }
    }

    #[test]
    fn test_recording_canvas_records_transforms_and_local_geometry() {
        // Like SkPicture: transform ops are recorded as commands and geometry
        // stays local, so path effects see local coordinates at playback.
        unsafe {
            let rec = sk_picture_recorder_new();
            let cull = sk_rect_t {
                left: 0.0,
                top: 0.0,
                right: 32.0,
                bottom: 32.0,
            };
            let rcanvas = sk_picture_recorder_begin_recording(rec, &raw const cull);
            let paint = sk_paint_new();
            let r = sk_rect_t {
                left: 0.0,
                top: 0.0,
                right: 4.0,
                bottom: 4.0,
            };
            sk_recording_canvas_save(rcanvas);
            sk_recording_canvas_translate(rcanvas, 8.0, 0.0);
            sk_recording_canvas_draw_rect(rcanvas, &raw const r, paint);
            sk_recording_canvas_restore(rcanvas);

            let commands = &(*rec).commands;
            assert!(matches!(commands[0], skia_rs_canvas::DrawCommand::Save));
            match commands[1] {
                skia_rs_canvas::DrawCommand::Translate { dx, dy } => {
                    assert!((dx - 8.0).abs() < f32::EPSILON && dy.abs() < f32::EPSILON);
                }
                ref other => panic!("expected Translate, got {other:?}"),
            }
            match &commands[2] {
                skia_rs_canvas::DrawCommand::DrawRect { rect, .. } => {
                    assert_eq!(
                        *rect,
                        Rect::from_xywh(0.0, 0.0, 4.0, 4.0),
                        "rect stays local"
                    );
                }
                other => panic!("expected DrawRect, got {other:?}"),
            }
            assert!(matches!(commands[3], skia_rs_canvas::DrawCommand::Restore));

            sk_paint_unref(paint);
            sk_recording_canvas_release(rcanvas);

            // Playback still lands the rect at x = 8..12.
            let picture = sk_picture_recorder_finish_recording(rec);
            let surface = sk_surface_new_raster(32, 32);
            let canvas = sk_surface_lock_canvas(surface);
            sk_canvas_clear(canvas, 0xFFFF_FFFF);
            assert!(sk_picture_playback(picture, canvas));
            sk_canvas_release(canvas);
            let mut buf = vec![0u8; 32 * 32 * 4];
            sk_surface_read_pixels(surface, buf.as_mut_ptr(), buf.len());
            let px = |x: usize, y: usize| buf[(y * 32 + x) * 4];
            assert!(px(10, 2) < 100, "rect drawn at its translated position");
            assert!(px(2, 2) > 200, "nothing drawn at the untranslated position");

            sk_surface_unref(surface);
            sk_picture_unref(picture);
            sk_picture_recorder_delete(rec);
        }
    }

    #[test]
    fn test_picture_record_and_playback_ffi() {
        unsafe {
            let rec = sk_picture_recorder_new();
            assert!(!rec.is_null());
            let cull = sk_rect_t {
                left: 0.0,
                top: 0.0,
                right: 16.0,
                bottom: 16.0,
            };
            let rcanvas = sk_picture_recorder_begin_recording(rec, &raw const cull);
            assert!(!rcanvas.is_null());

            let paint = sk_paint_new();
            sk_paint_set_color(paint, 0xFFFF_0000);
            let r = sk_rect_t {
                left: 2.0,
                top: 2.0,
                right: 10.0,
                bottom: 10.0,
            };
            sk_recording_canvas_save(rcanvas);
            sk_recording_canvas_translate(rcanvas, 1.0, 1.0);
            sk_recording_canvas_draw_rect(rcanvas, &raw const r, paint);
            sk_recording_canvas_restore(rcanvas);
            sk_paint_unref(paint);
            sk_recording_canvas_release(rcanvas);

            let picture = sk_picture_recorder_finish_recording(rec);
            assert!(!picture.is_null());
            assert!(sk_picture_approximate_op_count(picture) > 0);

            let mut cull_out = sk_rect_t::default();
            assert!(sk_picture_get_cull_rect(picture, &raw mut cull_out));
            assert!((cull_out.right - 16.0).abs() < f32::EPSILON);

            // Playback onto a fresh canvas cleared to opaque black, so the
            // background cannot be mistaken for the recorded red fill.
            let surface = sk_surface_new_raster(16, 16);
            let canvas = sk_surface_lock_canvas(surface);
            sk_canvas_clear(canvas, 0xFF00_0000);
            assert!(sk_picture_playback(picture, canvas));
            sk_canvas_release(canvas);

            let mut buf = vec![0u8; 16 * 16 * 4];
            assert_eq!(
                sk_surface_read_pixels(surface, buf.as_mut_ptr(), buf.len()),
                buf.len()
            );
            // The rect (2..10) was recorded under translate(1, 1), so it
            // covers device (3..11). (6, 6) is inside: opaque red in RGBA
            // byte order. (13, 13) and (1, 1) are outside: still black.
            let px = |x: usize, y: usize| {
                let i = (y * 16 + x) * 4;
                [buf[i], buf[i + 1], buf[i + 2], buf[i + 3]]
            };
            assert_eq!(px(6, 6), [255, 0, 0, 255], "playback did not draw the rect");
            assert_eq!(px(13, 13), [0, 0, 0, 255], "playback drew outside the rect");
            assert_eq!(px(1, 1), [0, 0, 0, 255], "recorded translate was lost");

            sk_surface_unref(surface);
            sk_picture_unref(picture);
            sk_picture_recorder_delete(rec);
        }
    }

    #[test]
    fn test_picture_playback_null_inputs_ffi() {
        unsafe {
            assert!(!sk_picture_playback(ptr::null(), ptr::null_mut()));
            assert!(!sk_last_call_panicked());
        }
    }

    #[test]
    fn test_region_set_rect_and_ops_ffi() {
        unsafe {
            let r = sk_region_new();
            assert!(sk_region_is_empty(r));

            let rect = sk_irect_t {
                left: 0,
                top: 0,
                right: 10,
                bottom: 10,
            };
            assert!(sk_region_set_rect(r, &raw const rect));
            assert!(!sk_region_is_empty(r));
            assert!(sk_region_contains(r, 5, 5));
            assert!(!sk_region_contains(r, 15, 15));

            let mut bounds = sk_irect_t::default();
            assert!(sk_region_get_bounds(r, &raw mut bounds));
            assert_eq!(bounds.right, 10);
            assert_eq!(bounds.bottom, 10);

            // Union with another rect.
            let other = sk_irect_t {
                left: 8,
                top: 8,
                right: 20,
                bottom: 20,
            };
            assert!(sk_region_op_rect(
                r,
                &raw const other,
                SkRegionOp::Union as u32
            ));
            assert!(sk_region_get_bounds(r, &raw mut bounds));
            assert_eq!(bounds.right, 20);

            // Test intersect op.
            assert!(sk_region_op_rect(
                r,
                &raw const other,
                SkRegionOp::Intersect as u32
            ));

            sk_region_ref(r);
            assert_eq!(sk_refcnt_get_count(r as *const sk_refcnt_t), 2);
            sk_region_unref(r);
            sk_region_unref(r);
        }
    }

    #[test]
    fn test_patheffect_dash_and_trim_ffi() {
        unsafe {
            // Dash effect.
            let intervals = [4.0f32, 2.0];
            let dash = sk_patheffect_new_dash(intervals.as_ptr(), intervals.len(), 0.0);
            assert!(!dash.is_null());

            // Trim effect.
            let trim = sk_patheffect_new_trim(0.25, 0.75, SkTrimMode::Normal as u32);
            assert!(!trim.is_null());

            // Attaching to a paint.
            let paint = sk_paint_new();
            sk_paint_set_path_effect(paint, dash);
            sk_paint_set_path_effect(paint, ptr::null());
            sk_paint_set_path_effect(paint, trim);
            sk_paint_set_path_effect(paint, ptr::null());
            sk_paint_unref(paint);

            // Test inverted trim mode.
            let inverted = sk_patheffect_new_trim(0.0, 1.0, SkTrimMode::Inverted as u32);
            assert!(!inverted.is_null());
            sk_patheffect_unref(inverted);

            // Rejects empty dash.
            let empty = sk_patheffect_new_dash(ptr::null(), 0, 0.0);
            assert!(empty.is_null());

            sk_patheffect_unref(dash);
            sk_patheffect_unref(trim);
        }
    }

    #[test]
    fn test_patheffect_dash_applies_on_draw_ffi() {
        // Verifies that attaching a dash effect to a paint actually changes
        // rasterized output (proof that Paint::set_path_effect is plumbed
        // through to Canvas::draw_path).
        unsafe {
            let surface = sk_surface_new_raster(32, 4);
            let canvas = sk_surface_lock_canvas(surface);
            sk_canvas_clear(canvas, 0xFF00_0000);

            let b = sk_pathbuilder_new();
            sk_pathbuilder_move_to(b, 0.0, 2.0);
            sk_pathbuilder_line_to(b, 32.0, 2.0);
            let path = sk_pathbuilder_detach(b);
            sk_pathbuilder_delete(b);

            let paint = sk_paint_new();
            sk_paint_set_color(paint, 0xFFFF_FFFF);
            sk_paint_set_style(paint, 1); // stroke
            sk_paint_set_stroke_width(paint, 2.0);
            let intervals = [4.0f32, 4.0];
            let dash = sk_patheffect_new_dash(intervals.as_ptr(), intervals.len(), 0.0);
            sk_paint_set_path_effect(paint, dash);

            sk_canvas_draw_path(canvas, path, paint);
            sk_canvas_release(canvas);

            let mut buf = vec![0u8; 32 * 4 * 4];
            sk_surface_read_pixels(surface, buf.as_mut_ptr(), buf.len());
            // Count white-ish pixels on the center row. A solid stroke would
            // produce ~32 * 2 = ~64 filled pixels; a 4-on/4-off dash should
            // produce roughly half.
            let mut filled = 0;
            for x in 0..32 {
                let i = (2 * 32 + x) * 4; // y=2
                if buf[i] > 128 {
                    filled += 1;
                }
            }
            assert!(
                filled > 4 && filled < 28,
                "dash effect produced {filled} filled pixels on center row — expected partial coverage"
            );

            sk_patheffect_unref(dash);
            sk_paint_unref(paint);
            sk_path_unref(path);
            sk_surface_unref(surface);
        }
    }

    // -- Task 11 conformance-audit regression tests --------------------

    #[test]
    fn test_decode_color_type_matches_upstream_numbering() {
        // include/core/SkColorType.h numbering.
        assert_eq!(decode_color_type(0), Some(ColorType::Unknown));
        assert_eq!(decode_color_type(4), Some(ColorType::Rgba8888));
        assert_eq!(decode_color_type(5), Some(ColorType::Rgb888x));
        assert_eq!(decode_color_type(6), Some(ColorType::Bgra8888));
        assert_eq!(decode_color_type(7), Some(ColorType::Rgba1010102));
        // Wholly unknown / unsupported values are errors, never a silent
        // fallback to RGBA.
        assert_eq!(decode_color_type(255), None);
        assert_eq!(decode_color_type(u32::MAX), None);
    }

    #[test]
    fn test_surface_new_raster_with_info_rejects_unknown_color_type() {
        unsafe {
            let info = sk_imageinfo_t {
                width: 4,
                height: 4,
                color_type: u32::MAX,
                alpha_type: 2, // Premul
            };
            let surface = sk_surface_new_raster_with_info(&raw const info);
            assert!(surface.is_null());
        }
    }

    #[test]
    fn test_surface_new_raster_with_info_bgra8888_is_index_6() {
        // Index 5 (kRGB_888x) must NOT be interpreted as BGRA — the decode
        // table must keep it distinct from index 6 (kBGRA_8888), matching
        // upstream SkColorType numbering.
        assert_eq!(decode_color_type(5), Some(ColorType::Rgb888x));
        assert_eq!(decode_color_type(6), Some(ColorType::Bgra8888));

        // The raster backend now supports BGRA-order 8888 surfaces (stored
        // RGBA internally, presented BGRA on snapshot readback), so a BGRA
        // request creates a surface rather than reporting failure. This is
        // what makes N32 raster surfaces work on Windows (where n32 is BGRA).
        unsafe {
            let info_bgra = sk_imageinfo_t {
                width: 2,
                height: 2,
                color_type: 6,
                alpha_type: 2, // Premul
            };
            let s = sk_surface_new_raster_with_info(&raw const info_bgra);
            assert!(!s.is_null());
            sk_surface_unref(s);
        }
    }

    #[test]
    fn test_blend_mode_decodes_all_29_modes() {
        let decode = |v: u32| u8::try_from(v).ok().and_then(BlendMode::from_u8);
        for v in 0..=28u32 {
            assert!(decode(v).is_some(), "mode {v} should decode");
        }
        assert_eq!(decode(29), None);
        assert_eq!(decode(u32::MAX), None);
    }

    #[test]
    fn test_paint_set_blend_mode_round_trips_and_rejects_invalid() {
        unsafe {
            let paint = sk_paint_new();
            // Default is SrcOver (3).
            assert_eq!(sk_paint_get_blend_mode(paint), BlendMode::SrcOver as u32);

            assert!(sk_paint_set_blend_mode(paint, BlendMode::Multiply as u32));
            assert_eq!(sk_paint_get_blend_mode(paint), BlendMode::Multiply as u32);

            assert!(sk_paint_set_blend_mode(paint, BlendMode::Luminosity as u32));
            assert_eq!(sk_paint_get_blend_mode(paint), BlendMode::Luminosity as u32);

            // Out-of-range value is rejected; blend mode is left unchanged.
            assert!(!sk_paint_set_blend_mode(paint, 29));
            assert_eq!(sk_paint_get_blend_mode(paint), BlendMode::Luminosity as u32);

            sk_paint_unref(paint);
        }
    }

    #[test]
    fn test_sk_version_matches_cargo_pkg_version() {
        unsafe {
            let ptr = sk_version();
            let cstr = std::ffi::CStr::from_ptr(ptr);
            let s = cstr.to_str().unwrap();
            assert!(
                s.contains(env!("CARGO_PKG_VERSION")),
                "sk_version() = {s:?} does not contain CARGO_PKG_VERSION"
            );
        }
    }

    #[test]
    fn test_matrix_concat_in_place_aliasing_is_safe() {
        unsafe {
            let mut m: sk_matrix_t = Matrix::translate(2.0, 3.0).into();
            let scale: sk_matrix_t = Matrix::scale(2.0, 2.0).into();
            // result aliases `a` — must not UB and must produce the correct
            // concatenation (m = m * scale).
            let ptr = &raw mut m;
            sk_matrix_concat(ptr, ptr, &raw const scale);
            let expect: sk_matrix_t = Matrix::translate(2.0, 3.0)
                .concat(&Matrix::scale(2.0, 2.0))
                .into();
            for (a, b) in m.values.iter().zip(expect.values.iter()) {
                assert!((a - b).abs() < f32::EPSILON);
            }
        }
    }

    #[test]
    fn test_matrix_invert_in_place_aliasing_is_safe() {
        unsafe {
            let mut m: sk_matrix_t = Matrix::scale(2.0, 4.0).into();
            let ptr = &raw mut m;
            assert!(sk_matrix_invert(ptr, ptr));
            let expect: sk_matrix_t = Matrix::scale(2.0, 4.0).invert().unwrap().into();
            for (a, b) in m.values.iter().zip(expect.values.iter()) {
                assert!((a - b).abs() < f32::EPSILON);
            }
        }
    }

    #[test]
    fn test_matrix_map_point_in_place_aliasing_is_safe() {
        unsafe {
            let m: sk_matrix_t = Matrix::translate(1.0, 1.0).into();
            let mut p = sk_point_t { x: 2.0, y: 3.0 };
            let ptr = &raw mut p;
            sk_matrix_map_point(&raw const m, ptr, ptr);
            assert!((p.x - 3.0).abs() < f32::EPSILON);
            assert!((p.y - 4.0).abs() < f32::EPSILON);
        }
    }

    #[test]
    fn test_surface_lock_canvas_rejects_second_lock() {
        unsafe {
            let surface = sk_surface_new_raster(10, 10);
            let c1 = sk_surface_lock_canvas(surface);
            assert!(!c1.is_null());

            // A second lock while `c1` is outstanding must fail.
            let c2 = sk_surface_lock_canvas(surface);
            assert!(c2.is_null());

            sk_canvas_release(c1);

            // After releasing, locking again succeeds.
            let c3 = sk_surface_lock_canvas(surface);
            assert!(!c3.is_null());
            sk_canvas_release(c3);

            sk_surface_unref(surface);
        }
    }

    /// Alpha of pixel (x, y) of a 20x20 surface.
    unsafe fn surface_alpha(surface: *mut sk_surface_t, x: usize, y: usize) -> u8 {
        let mut buf = vec![0u8; 20 * 20 * 4];
        unsafe { sk_surface_read_pixels(surface, buf.as_mut_ptr(), buf.len()) };
        buf[(y * 20 + x) * 4 + 3]
    }

    fn rect(left: f32, top: f32, right: f32, bottom: f32) -> sk_rect_t {
        sk_rect_t {
            left,
            top,
            right,
            bottom,
        }
    }

    #[test]
    fn test_canvas_clips_keep_the_matrix_they_were_set_under() {
        // SkCanvas fixes a clip in device space when it is set; a later
        // translate must not move it.
        unsafe {
            let surface = sk_surface_new_raster(20, 20);
            let canvas = sk_surface_lock_canvas(surface);
            let r = rect(0.0, 0.0, 5.0, 5.0);
            assert!(sk_canvas_clip_rect(canvas, &raw const r, 1, false));
            sk_canvas_translate(canvas, 10.0, 10.0);
            let paint = sk_paint_new();
            sk_paint_set_color(paint, 0xFFFF_FFFF);
            let all = rect(-10.0, -10.0, 10.0, 10.0);
            sk_canvas_draw_rect(canvas, &raw const all, paint);
            sk_paint_unref(paint);
            sk_canvas_release(canvas);
            assert_eq!(surface_alpha(surface, 2, 2), 255, "inside the clip");
            assert_eq!(surface_alpha(surface, 12, 12), 0, "the clip did not move");
            sk_surface_unref(surface);
        }
    }

    #[test]
    fn test_canvas_save_layer_composites_with_the_layer_paint() {
        unsafe {
            let surface = sk_surface_new_raster(20, 20);
            let canvas = sk_surface_lock_canvas(surface);
            let layer_paint = sk_paint_new();
            sk_paint_set_color(layer_paint, 0x80FF_FFFF);
            sk_canvas_save_layer(canvas, ptr::null(), layer_paint);
            let paint = sk_paint_new();
            sk_paint_set_color(paint, 0xFFFF_FFFF);
            let r = rect(0.0, 0.0, 20.0, 20.0);
            sk_canvas_draw_rect(canvas, &raw const r, paint);
            sk_canvas_restore(canvas);
            sk_paint_unref(paint);
            sk_paint_unref(layer_paint);
            sk_canvas_release(canvas);
            let a = surface_alpha(surface, 5, 5);
            assert!((126..=130).contains(&a), "half-alpha layer: {a}");
            sk_surface_unref(surface);
        }
    }

    #[test]
    fn test_canvas_release_composites_open_layers() {
        // Like ~SkCanvas, releasing with a layer still open composites it
        // instead of dropping its content.
        unsafe {
            let surface = sk_surface_new_raster(20, 20);
            let canvas = sk_surface_lock_canvas(surface);
            let layer_paint = sk_paint_new();
            sk_paint_set_color(layer_paint, 0x80FF_FFFF);
            sk_canvas_save_layer(canvas, ptr::null(), layer_paint);
            let paint = sk_paint_new();
            sk_paint_set_color(paint, 0xFFFF_FFFF);
            let r = rect(0.0, 0.0, 20.0, 20.0);
            sk_canvas_draw_rect(canvas, &raw const r, paint);
            sk_paint_unref(paint);
            sk_paint_unref(layer_paint);
            sk_canvas_release(canvas);
            let a = surface_alpha(surface, 5, 5);
            assert!(
                (126..=130).contains(&a),
                "the open layer was composited: {a}"
            );
            sk_surface_unref(surface);
        }
    }

    #[test]
    fn test_canvas_clip_ibounds_are_in_device_space_inside_a_layer() {
        unsafe {
            let surface = sk_surface_new_raster(20, 20);
            let canvas = sk_surface_lock_canvas(surface);
            let r = rect(2.0, 3.0, 10.0, 12.0);
            assert!(sk_canvas_clip_rect(canvas, &raw const r, 1, false));
            sk_canvas_save_layer(canvas, ptr::null(), ptr::null());
            let mut out = sk_irect_t {
                left: 0,
                top: 0,
                right: 0,
                bottom: 0,
            };
            assert!(sk_canvas_get_clip_ibounds(canvas, &raw mut out));
            assert_eq!((out.left, out.top, out.right, out.bottom), (2, 3, 10, 12));
            sk_canvas_release(canvas);
            sk_surface_unref(surface);
        }
    }

    #[test]
    fn test_locked_canvas_keeps_its_surface_alive() {
        // The lock holds a reference, so unreffing the surface while it is
        // locked cannot free the buffer release composites into.
        unsafe {
            let surface = sk_surface_new_raster(20, 20);
            let canvas = sk_surface_lock_canvas(surface);
            assert_eq!(sk_surface_get_refcnt(surface), 2);
            sk_canvas_release(canvas);
            assert_eq!(sk_surface_get_refcnt(surface), 1);
            // Relocking works: the lock entry was removed.
            let again = sk_surface_lock_canvas(surface);
            assert!(!again.is_null());
            sk_canvas_release(again);
            sk_surface_unref(surface);
        }
    }

    #[test]
    fn test_nested_filtered_layers_stay_bounded_by_the_surface() {
        // Like Skia, each filtered layer covers its parent plus its own
        // filter's reach (here capped at the surface size, 20): growth is
        // linear in depth (-60..80 after three), not geometric as when the
        // cap was taken from the parent layer (27x after three).
        unsafe {
            let surface = sk_surface_new_raster(20, 20);
            let canvas = sk_surface_lock_canvas(surface);
            let blur = sk_imagefilter_new_blur(1000.0, 1000.0, 0);
            let paint = sk_paint_new();
            sk_paint_set_image_filter(paint, blur);
            for _ in 0..3 {
                sk_canvas_save_layer(canvas, ptr::null(), paint);
            }
            let mut out = sk_irect_t {
                left: 0,
                top: 0,
                right: 0,
                bottom: 0,
            };
            assert!(sk_canvas_get_clip_ibounds(canvas, &raw mut out));
            assert!(
                out.left >= -60 && out.top >= -60 && out.right <= 80 && out.bottom <= 80,
                "layer bounds {:?}",
                (out.left, out.top, out.right, out.bottom)
            );
            sk_canvas_release(canvas);
            sk_paint_unref(paint);
            sk_imagefilter_unref(blur);
            sk_surface_unref(surface);
        }
    }

    #[test]
    fn test_canvas_empty_clip_inside_a_layer_is_all_zero() {
        unsafe {
            let surface = sk_surface_new_raster(20, 20);
            let canvas = sk_surface_lock_canvas(surface);
            let outer = rect(5.0, 5.0, 15.0, 15.0);
            assert!(sk_canvas_clip_rect(canvas, &raw const outer, 1, false));
            sk_canvas_save_layer(canvas, ptr::null(), ptr::null());
            let miss = rect(100.0, 100.0, 110.0, 110.0);
            assert!(sk_canvas_clip_rect(canvas, &raw const miss, 1, false));
            let mut out = sk_irect_t {
                left: 1,
                top: 1,
                right: 1,
                bottom: 1,
            };
            sk_canvas_get_clip_ibounds(canvas, &raw mut out);
            assert_eq!((out.left, out.top, out.right, out.bottom), (0, 0, 0, 0));
            sk_canvas_release(canvas);
            sk_surface_unref(surface);
        }
    }

    #[test]
    fn test_canvas_save_layer_hint_limits_content_not_the_filter_output() {
        // Skia's bounds hint clips what is drawn into the layer, but a blur
        // still spreads its result past the hint.
        unsafe {
            let surface = sk_surface_new_raster(20, 20);
            let canvas = sk_surface_lock_canvas(surface);
            let blur = sk_imagefilter_new_blur(1.5, 1.5, 0);
            let layer_paint = sk_paint_new();
            sk_paint_set_image_filter(layer_paint, blur);
            let hint = rect(8.0, 8.0, 12.0, 12.0);
            sk_canvas_save_layer(canvas, &raw const hint, layer_paint);
            let paint = sk_paint_new();
            sk_paint_set_color(paint, 0xFFFF_FFFF);
            sk_canvas_draw_rect(canvas, &raw const hint, paint);
            let outside = rect(0.0, 0.0, 3.0, 3.0);
            sk_canvas_draw_rect(canvas, &raw const outside, paint);
            sk_canvas_restore(canvas);
            sk_paint_unref(paint);
            sk_paint_unref(layer_paint);
            sk_imagefilter_unref(blur);
            sk_canvas_release(canvas);
            assert!(
                surface_alpha(surface, 6, 10) > 0,
                "the blur spreads past the hint"
            );
            assert_eq!(
                surface_alpha(surface, 1, 1),
                0,
                "content outside the hint is dropped"
            );
            sk_surface_unref(surface);
        }
    }

    #[test]
    fn test_surface_draw_rejected_while_locked() {
        unsafe {
            let surface = sk_surface_new_raster(10, 10);
            let canvas = sk_surface_lock_canvas(surface);
            assert!(!canvas.is_null());

            let paint = sk_paint_new();
            sk_paint_set_color(paint, 0xFFFF_FFFF);
            let rect = sk_rect_t {
                left: 0.0,
                top: 0.0,
                right: 5.0,
                bottom: 5.0,
            };
            // Drawing directly on the surface (bypassing the locked canvas)
            // must be a no-op while a canvas lock is outstanding.
            sk_surface_draw_rect(surface, &raw const rect, paint);
            assert!(!sk_last_call_panicked());

            sk_paint_unref(paint);
            sk_canvas_release(canvas);

            // Verify it was actually a no-op: the pixel buffer is still
            // all-zero (the surface was never cleared/drawn on).
            let mut buf = vec![0xAAu8; 10 * 10 * 4];
            sk_surface_read_pixels(surface, buf.as_mut_ptr(), buf.len());
            assert!(
                buf.iter().all(|&b| b == 0),
                "surface was drawn on while locked"
            );

            sk_surface_unref(surface);
        }
    }

    #[test]
    fn test_picture_recorder_delete_then_use_recording_canvas_is_safe() {
        unsafe {
            let recorder = sk_picture_recorder_new();
            let rc = sk_picture_recorder_begin_recording(recorder, ptr::null());
            assert!(!rc.is_null());

            // Delete the recorder while the recording-canvas handle is
            // still outstanding — a naive raw-pointer implementation would
            // leave `rc` dangling. Every subsequent `sk_recording_canvas_*`
            // call must detect this and return an error/no-op rather than
            // dereferencing freed memory.
            sk_picture_recorder_delete(recorder);

            let save_count = sk_recording_canvas_save(rc);
            assert_eq!(save_count, 0);
            sk_recording_canvas_restore(rc); // must not crash
            sk_recording_canvas_draw_rect(
                rc,
                &sk_rect_t {
                    left: 0.0,
                    top: 0.0,
                    right: 1.0,
                    bottom: 1.0,
                },
                ptr::null(),
            ); // must not crash

            assert!(!sk_last_call_panicked());
            sk_recording_canvas_release(rc);
        }
    }

    // -- Full-code-review regression tests -------------------------------

    #[test]
    fn test_last_panic_flag_is_thread_local() {
        // Clear this thread's flag.
        let _ = sk_last_call_panicked();

        // A panic caught on another thread must be visible there...
        let saw_on_other_thread = std::thread::spawn(|| {
            let v: u32 = catch_panic(|| panic!("boom on worker"));
            assert_eq!(v, 0);
            sk_last_call_panicked()
        })
        .join()
        .unwrap();
        assert!(saw_on_other_thread);

        // ...and must not leak into (or be consumable from) this thread.
        assert!(!sk_last_call_panicked());

        // Conversely, a panic here is not cleared by another thread's read.
        catch_panic_void(|| panic!("boom on main"));
        let other_saw = std::thread::spawn(|| sk_last_call_panicked())
            .join()
            .unwrap();
        assert!(!other_saw);
        assert!(sk_last_call_panicked());
    }

    #[test]
    fn test_pixel_dimensions_ok_bounds() {
        assert!(pixel_dimensions_ok(1, 1));
        assert!(pixel_dimensions_ok(16_384, 16_384)); // 1 GiB
        assert!(!pixel_dimensions_ok(0, 10));
        assert!(!pixel_dimensions_ok(10, 0));
        assert!(!pixel_dimensions_ok(-1, 10));
        assert!(!pixel_dimensions_ok(10, -1));
        assert!(!pixel_dimensions_ok(i32::MAX, i32::MAX));
        assert!(!pixel_dimensions_ok(100_000, 100_000)); // 40 GB
        assert!(!pixel_dimensions_ok(32_768, 16_384)); // exactly 2 GiB > cap
    }

    #[test]
    fn test_oversized_dimensions_return_null_without_panicking() {
        unsafe {
            let _ = sk_last_call_panicked();
            for (w, h) in [
                (i32::MAX, i32::MAX),
                (100_000, 100_000),
                (i32::MAX, 1),
                (1, i32::MAX),
                (0, 0),
                (-5, 5),
            ] {
                assert!(sk_surface_new_raster(w, h).is_null(), "{w}x{h}");
                let info = sk_imageinfo_t {
                    width: w,
                    height: h,
                    color_type: 4,
                    alpha_type: 2,
                };
                assert!(
                    sk_surface_new_raster_with_info(&raw const info).is_null(),
                    "{w}x{h}"
                );
                assert!(sk_image_from_color(w, h, 0xFFFF_FFFF).is_null(), "{w}x{h}");
            }
            // Rejected up front, not by catching a capacity-overflow panic.
            assert!(!sk_last_call_panicked());
        }
    }

    #[test]
    fn test_canvas_keeps_surface_alive_after_unref() {
        unsafe {
            let surface = sk_surface_new_raster(8, 8);
            assert_eq!(sk_surface_get_refcnt(surface), 1);
            let canvas = sk_surface_lock_canvas(surface);
            assert!(!canvas.is_null());
            // The canvas holds its own reference on the surface.
            assert_eq!(sk_surface_get_refcnt(surface), 2);

            // Caller drops its reference first: the surface must survive.
            sk_surface_unref(surface);
            assert_eq!(sk_surface_get_refcnt(surface), 1);
            // Still locked — the lock entry was not dropped by the unref.
            assert!(is_surface_locked(surface));

            // Drawing through the canvas still targets live memory.
            sk_canvas_clear(canvas, 0xFF00_FF00);
            let mut buf = vec![0u8; 8 * 8 * 4];
            assert_eq!(
                sk_surface_read_pixels(surface, buf.as_mut_ptr(), buf.len()),
                buf.len()
            );
            assert_eq!(&buf[0..4], &[0, 255, 0, 255]);

            // Releasing the canvas unlocks and frees the surface.
            let key = surface as usize;
            sk_canvas_release(canvas);
            assert!(!locked_surfaces().lock().unwrap().contains_key(&key));
            assert!(!sk_last_call_panicked());
        }
    }

    #[test]
    fn test_canvas_release_drops_only_its_own_surface_reference() {
        unsafe {
            let surface = sk_surface_new_raster(4, 4);
            let canvas = sk_surface_lock_canvas(surface);
            sk_canvas_release(canvas);
            // Back to the caller's single reference, unlocked, still usable.
            assert_eq!(sk_surface_get_refcnt(surface), 1);
            assert!(!is_surface_locked(surface));
            sk_surface_clear(surface, 0xFFFF_FFFF);
            sk_surface_unref(surface);
        }
    }

    #[test]
    fn test_checked_slice_rejects_bad_inputs() {
        unsafe {
            let data = [1u32, 2, 3, 4];
            assert_eq!(checked_slice(data.as_ptr(), 4), Some(&data[..]));
            assert_eq!(checked_slice(data.as_ptr(), 0), Some(&data[..0]));
            // Null is rejected even with len 0.
            assert!(checked_slice::<u32>(ptr::null(), 0).is_none());
            assert!(checked_slice::<u32>(ptr::null(), 4).is_none());
            // Byte size above isize::MAX.
            assert!(checked_slice(data.as_ptr(), usize::MAX).is_none());
            assert!(checked_slice(data.as_ptr(), usize::MAX / 4).is_none());
            assert!(checked_slice(data.as_ptr().cast::<u8>(), usize::MAX).is_none());
            // Misaligned pointer.
            let misaligned = data.as_ptr().wrapping_byte_add(1);
            assert!(checked_slice(misaligned, 1).is_none());
        }
    }

    #[test]
    fn test_ffi_rejects_impossible_lengths() {
        unsafe {
            let _ = sk_last_call_panicked();
            let bytes = [0u8; 8];
            let huge = usize::MAX;

            assert!(sk_image_from_encoded(bytes.as_ptr(), huge).is_null());
            assert!(sk_typeface_from_data(bytes.as_ptr(), huge).is_null());
            assert!(sk_colorspace_from_icc(bytes.as_ptr(), huge).is_null());

            let tf = sk_typeface_default();
            let font = sk_font_new(tf, 12.0);
            let text = bytes.as_ptr().cast::<c_char>();
            assert!(sk_font_measure_text(font, text, huge) < 0.0);
            assert!(sk_font_measure_text(font, ptr::null(), 0) < 0.0);
            assert!(sk_textblob_make_from_text(text, huge, font).is_null());
            assert!(sk_textblob_make_from_text(ptr::null(), 0, font).is_null());
            sk_font_unref(font);
            sk_typeface_unref(tf);

            let colors = [sk_color4f_t::default(); 2];
            let positions = [0.0f32, 1.0];
            let p0 = sk_point_t { x: 0.0, y: 0.0 };
            let p1 = sk_point_t { x: 1.0, y: 1.0 };
            for count in [huge, huge / 16 + 1] {
                assert!(
                    sk_shader_new_linear_gradient(p0, p1, colors.as_ptr(), ptr::null(), count, 0)
                        .is_null()
                );
                assert!(
                    sk_shader_new_radial_gradient(
                        p0,
                        1.0,
                        colors.as_ptr(),
                        positions.as_ptr(),
                        count,
                        0
                    )
                    .is_null()
                );
                assert!(
                    sk_shader_new_sweep_gradient(
                        p0,
                        0.0,
                        360.0,
                        colors.as_ptr(),
                        positions.as_ptr(),
                        count
                    )
                    .is_null()
                );
            }

            assert!(sk_patheffect_new_dash(positions.as_ptr(), huge, 0.0).is_null());

            // All rejected by validation, none by a caught panic.
            assert!(!sk_last_call_panicked());
        }
    }

    /// Read back a `w`-wide RGBA surface and return a pixel accessor.
    unsafe fn read_rgba(
        surface: *mut sk_surface_t,
        w: usize,
        h: usize,
    ) -> impl Fn(usize, usize) -> [u8; 4] {
        let mut buf = vec![0u8; w * h * 4];
        assert_eq!(
            sk_surface_read_pixels(surface, buf.as_mut_ptr(), buf.len()),
            buf.len()
        );
        move |x, y| {
            let i = (y * w + x) * 4;
            [buf[i], buf[i + 1], buf[i + 2], buf[i + 3]]
        }
    }

    const BLACK: [u8; 4] = [0, 0, 0, 255];
    const WHITE: [u8; 4] = [255, 255, 255, 255];

    #[test]
    fn test_clip_rect_set_before_translate_stays_in_device_space() {
        unsafe {
            let surface = sk_surface_new_raster(40, 40);
            let canvas = sk_surface_lock_canvas(surface);
            sk_canvas_clear(canvas, 0xFF00_0000);

            // Clip to device (0..10), THEN translate by (20, 20).
            let ten = sk_rect_t {
                left: 0.0,
                top: 0.0,
                right: 10.0,
                bottom: 10.0,
            };
            assert!(sk_canvas_clip_rect(canvas, &raw const ten, 1, false));
            sk_canvas_translate(canvas, 20.0, 20.0);

            // The rect lands at device (20..30), entirely outside the clip:
            // nothing may be drawn.
            let paint = sk_paint_new();
            sk_paint_set_color(paint, 0xFFFF_FFFF);
            sk_canvas_draw_rect(canvas, &raw const ten, paint);

            // The clip bounds are still the device-space (0..10) box.
            let mut ib = sk_irect_t::default();
            assert!(sk_canvas_get_clip_ibounds(canvas, &raw mut ib));
            assert_eq!((ib.left, ib.top, ib.right, ib.bottom), (0, 0, 10, 10));

            sk_paint_unref(paint);
            sk_canvas_release(canvas);

            let px = read_rgba(surface, 40, 40);
            assert_eq!(px(25, 25), BLACK, "clip moved with the later translate");
            assert_eq!(px(5, 5), BLACK);
            sk_surface_unref(surface);
            assert!(!sk_last_call_panicked());
        }
    }

    #[test]
    fn test_clip_rect_set_under_transform_keeps_that_transform() {
        unsafe {
            let surface = sk_surface_new_raster(40, 40);
            let canvas = sk_surface_lock_canvas(surface);
            sk_canvas_clear(canvas, 0xFF00_0000);

            // Translate, clip local (0..10) => device (20..30), translate
            // back, then fill the whole canvas.
            let ten = sk_rect_t {
                left: 0.0,
                top: 0.0,
                right: 10.0,
                bottom: 10.0,
            };
            sk_canvas_translate(canvas, 20.0, 20.0);
            assert!(sk_canvas_clip_rect(canvas, &raw const ten, 1, false));
            sk_canvas_translate(canvas, -20.0, -20.0);

            let paint = sk_paint_new();
            sk_paint_set_color(paint, 0xFFFF_FFFF);
            let all = sk_rect_t {
                left: 0.0,
                top: 0.0,
                right: 40.0,
                bottom: 40.0,
            };
            sk_canvas_draw_rect(canvas, &raw const all, paint);
            sk_paint_unref(paint);
            sk_canvas_release(canvas);

            let px = read_rgba(surface, 40, 40);
            assert_eq!(
                px(25, 25),
                WHITE,
                "clip lost the transform it was set under"
            );
            assert_eq!(
                px(5, 5),
                BLACK,
                "clip was replayed under the draw-time transform"
            );
            assert_eq!(px(35, 35), BLACK);
            sk_surface_unref(surface);
            assert!(!sk_last_call_panicked());
        }
    }

    #[test]
    fn test_clip_path_set_before_translate_stays_in_device_space() {
        unsafe {
            let surface = sk_surface_new_raster(40, 40);
            let canvas = sk_surface_lock_canvas(surface);
            sk_canvas_clear(canvas, 0xFF00_0000);

            let b = sk_pathbuilder_new();
            let ten = sk_rect_t {
                left: 0.0,
                top: 0.0,
                right: 10.0,
                bottom: 10.0,
            };
            sk_pathbuilder_add_rect(b, &raw const ten);
            let path = sk_pathbuilder_detach(b);
            sk_pathbuilder_delete(b);

            assert!(sk_canvas_clip_path(canvas, path, 1, false));
            sk_canvas_translate(canvas, 20.0, 20.0);

            let paint = sk_paint_new();
            sk_paint_set_color(paint, 0xFFFF_FFFF);
            let all = sk_rect_t {
                left: -20.0,
                top: -20.0,
                right: 20.0,
                bottom: 20.0,
            };
            // Covers the whole device under the translate.
            sk_canvas_draw_rect(canvas, &raw const all, paint);
            sk_paint_unref(paint);
            sk_path_unref(path);
            sk_canvas_release(canvas);

            let px = read_rgba(surface, 40, 40);
            assert_eq!(px(5, 5), WHITE, "path clip did not stay at device (0..10)");
            assert_eq!(
                px(25, 25),
                BLACK,
                "path clip moved with the later translate"
            );
            sk_surface_unref(surface);
            assert!(!sk_last_call_panicked());
        }
    }

    #[test]
    fn test_bgra_surface_read_pixels_returns_bgra_and_peek_is_rejected() {
        unsafe {
            let info = sk_imageinfo_t {
                width: 2,
                height: 2,
                color_type: 6, // kBGRA_8888
                alpha_type: 2, // Premul
            };
            let surface = sk_surface_new_raster_with_info(&raw const info);
            assert!(!surface.is_null());
            sk_surface_clear(surface, 0xFFFF_0000); // opaque red

            // The physical buffer is RGBA; a borrowed pointer cannot honor
            // the declared BGRA order, so peek must refuse.
            let mut px: *const u8 = ptr::null();
            let mut row_bytes: usize = 0;
            assert!(!sk_surface_peek_pixels(
                surface,
                &raw mut px,
                &raw mut row_bytes
            ));
            assert!(px.is_null());

            // The copy-out path delivers the declared byte order: B, G, R, A.
            let mut buf = vec![0u8; 2 * 2 * 4];
            assert_eq!(
                sk_surface_read_pixels(surface, buf.as_mut_ptr(), buf.len()),
                buf.len()
            );
            for chunk in buf.as_chunks::<4>().0 {
                assert_eq!(chunk, &[0, 0, 255, 255], "expected BGRA-ordered red");
            }

            // An RGBA surface is unaffected: R, G, B, A and peek works.
            let rgba = sk_surface_new_raster(2, 2);
            sk_surface_clear(rgba, 0xFFFF_0000);
            assert_eq!(
                sk_surface_read_pixels(rgba, buf.as_mut_ptr(), buf.len()),
                buf.len()
            );
            assert_eq!(&buf[0..4], &[255, 0, 0, 255]);
            assert!(sk_surface_peek_pixels(
                rgba,
                &raw mut px,
                &raw mut row_bytes
            ));
            assert!(!px.is_null());
            assert_eq!(row_bytes, 8);

            sk_surface_unref(rgba);
            sk_surface_unref(surface);
            assert!(!sk_last_call_panicked());
        }
    }

    #[test]
    fn test_recording_canvas_records_rect_and_path_with_transform() {
        unsafe {
            let rec = sk_picture_recorder_new();
            let rc = sk_picture_recorder_begin_recording(rec, ptr::null());
            let paint = sk_paint_new();
            sk_paint_set_color(paint, 0xFFFF_FFFF);

            let b = sk_pathbuilder_new();
            let r = sk_rect_t {
                left: 0.0,
                top: 0.0,
                right: 4.0,
                bottom: 4.0,
            };
            sk_pathbuilder_add_rect(b, &raw const r);
            let path = sk_pathbuilder_detach(b);
            sk_pathbuilder_delete(b);

            // Interleave state changes (touching `state`) with draws
            // (touching `commands`) — the two disjoint recorder fields.
            assert_eq!(sk_recording_canvas_save(rc), 1);
            sk_recording_canvas_translate(rc, 10.0, 0.0);
            sk_recording_canvas_draw_rect(rc, &raw const r, paint);
            sk_recording_canvas_restore(rc);
            sk_recording_canvas_translate(rc, 0.0, 10.0);
            sk_recording_canvas_draw_path(rc, path, paint);
            sk_recording_canvas_release(rc);

            let picture = sk_picture_recorder_finish_recording(rec);
            // Like `SkPicture`, the save, restore and both translates are
            // recorded as ops alongside the two draws (geometry stays local).
            assert_eq!(sk_picture_approximate_op_count(picture), 6);

            let surface = sk_surface_new_raster(20, 20);
            let canvas = sk_surface_lock_canvas(surface);
            sk_canvas_clear(canvas, 0xFF00_0000);
            assert!(sk_picture_playback(picture, canvas));
            sk_canvas_release(canvas);

            let px = read_rgba(surface, 20, 20);
            assert_eq!(px(12, 2), WHITE, "rect recorded under translate(10, 0)");
            assert_eq!(px(2, 12), WHITE, "path recorded under translate(0, 10)");
            assert_eq!(px(2, 2), BLACK);
            assert_eq!(
                px(12, 12),
                BLACK,
                "restore did not undo the first translate"
            );

            sk_surface_unref(surface);
            sk_picture_unref(picture);
            sk_path_unref(path);
            sk_paint_unref(paint);
            sk_picture_recorder_delete(rec);
            assert!(!sk_last_call_panicked());
        }
    }

    #[test]
    fn test_paint_set_style_rejects_out_of_range() {
        unsafe {
            let paint = sk_paint_new();
            let style = |p: *mut sk_paint_t| RefCounted::get_ref(p).unwrap().style();
            assert_eq!(style(paint), Style::Fill);
            sk_paint_set_style(paint, 1);
            assert_eq!(style(paint), Style::Stroke);
            // Out-of-range values leave the style alone instead of silently
            // resetting it to Fill.
            sk_paint_set_style(paint, 3);
            assert_eq!(style(paint), Style::Stroke);
            sk_paint_set_style(paint, u32::MAX);
            assert_eq!(style(paint), Style::Stroke);
            sk_paint_set_style(paint, 2);
            assert_eq!(style(paint), Style::StrokeAndFill);
            sk_paint_set_style(paint, 0);
            assert_eq!(style(paint), Style::Fill);
            sk_paint_unref(paint);
        }
    }

    #[test]
    fn test_path_set_filltype_rejects_out_of_range() {
        unsafe {
            let path = sk_path_new();
            assert_eq!(sk_path_get_filltype(path), 0);
            sk_path_set_filltype(path, 1);
            assert_eq!(sk_path_get_filltype(path), 1);
            // Out-of-range values leave the fill type alone instead of
            // silently resetting it to Winding.
            sk_path_set_filltype(path, 4);
            assert_eq!(sk_path_get_filltype(path), 1);
            sk_path_set_filltype(path, u32::MAX);
            assert_eq!(sk_path_get_filltype(path), 1);
            for v in [0, 2, 3] {
                sk_path_set_filltype(path, v);
                assert_eq!(sk_path_get_filltype(path), v);
            }
            sk_path_unref(path);
        }
    }

    #[test]
    fn test_maskfilter_new_blur_rejects_invalid_style() {
        unsafe {
            for style in 0..=3 {
                let mf = sk_maskfilter_new_blur(style, 1.0);
                assert!(!mf.is_null(), "style {style} should be accepted");
                sk_maskfilter_unref(mf);
            }
            assert!(sk_maskfilter_new_blur(4, 1.0).is_null());
            assert!(sk_maskfilter_new_blur(u32::MAX, 1.0).is_null());
        }
    }

    #[test]
    fn test_refcount_saturates_instead_of_wrapping() {
        unsafe {
            let paint = sk_paint_new();
            // Jump straight to the brink of overflow.
            (*paint).refcnt.store(u32::MAX - 1, Ordering::SeqCst);
            sk_paint_ref(paint);
            assert_eq!(sk_paint_get_refcnt(paint), u32::MAX);
            // A further ref must not wrap the count to 0.
            sk_paint_ref(paint);
            assert_eq!(sk_paint_get_refcnt(paint), u32::MAX);
            // A saturated object is immortal: unref neither decrements nor
            // frees it.
            sk_paint_unref(paint);
            assert_eq!(sk_paint_get_refcnt(paint), u32::MAX);
            sk_paint_set_color(paint, 0xFF12_3456);
            assert_eq!(sk_paint_get_color(paint), 0xFF12_3456);

            // Restore a sane count so the test does not leak.
            (*paint).refcnt.store(1, Ordering::SeqCst);
            sk_paint_unref(paint);
        }
    }

    // -- sk_canvas_save_layer -------------------------------------------

    static FULL: sk_rect_t = sk_rect_t {
        left: 0.0,
        top: 0.0,
        right: 10.0,
        bottom: 10.0,
    };

    /// A new paint with the given ARGB color (alpha doubles as layer alpha).
    unsafe fn paint_with_color(color: sk_color_t) -> *mut sk_paint_t {
        let paint = sk_paint_new();
        sk_paint_set_color(paint, color);
        paint
    }

    /// Assert `px` is an opaque gray whose channels are within 2 of `level`.
    fn assert_gray(px: [u8; 4], level: u8, what: &str) {
        for channel in &px[..3] {
            assert!(
                channel.abs_diff(level) <= 2,
                "{what}: expected gray {level}, got {px:?}"
            );
        }
        assert_eq!(px[3], 255, "{what}: expected opaque, got {px:?}");
    }

    #[test]
    fn test_save_layer_composites_with_paint_alpha_on_restore() {
        unsafe {
            let surface = sk_surface_new_raster(10, 10);
            let canvas = sk_surface_lock_canvas(surface);
            sk_canvas_clear(canvas, 0xFF00_0000);

            let layer_paint = paint_with_color(0x80FF_FFFF); // ~50% alpha
            let white = paint_with_color(0xFFFF_FFFF);
            assert_eq!(sk_canvas_save_layer(canvas, ptr::null(), layer_paint), 1);
            // The layer paint is copied at save time.
            sk_paint_set_color(layer_paint, 0xFFFF_FFFF);
            sk_paint_unref(layer_paint);

            // Two overlapping opaque draws: inside a layer they must not
            // accumulate (group opacity).
            sk_canvas_draw_rect(canvas, &raw const FULL, white);
            sk_canvas_draw_rect(canvas, &raw const FULL, white);

            // While the layer is open the surface itself is untouched.
            let px = read_rgba(surface, 10, 10);
            assert_eq!(px(5, 5), BLACK, "draws must be redirected to the layer");

            sk_canvas_restore(canvas);
            assert_eq!(sk_canvas_get_save_count(canvas), 1);
            let px = read_rgba(surface, 10, 10);
            // Opaque white at ~50% over opaque black => mid gray.
            assert_gray(px(5, 5), 128, "50% layer over black");
            assert_gray(px(0, 0), 128, "50% layer over black");

            sk_paint_unref(white);
            sk_canvas_release(canvas);
            sk_surface_unref(surface);
            assert!(!sk_last_call_panicked());
        }
    }

    #[test]
    fn test_save_layer_null_paint_composites_opaquely() {
        unsafe {
            let surface = sk_surface_new_raster(10, 10);
            let canvas = sk_surface_lock_canvas(surface);
            sk_canvas_clear(canvas, 0xFF00_0000);
            let white = paint_with_color(0xFFFF_FFFF);
            let half = sk_rect_t {
                left: 0.0,
                top: 0.0,
                right: 5.0,
                bottom: 10.0,
            };

            assert_eq!(sk_canvas_save_layer(canvas, ptr::null(), ptr::null()), 1);
            sk_canvas_draw_rect(canvas, &raw const half, white);
            sk_canvas_restore(canvas);

            let px = read_rgba(surface, 10, 10);
            assert_eq!(px(2, 5), WHITE);
            // Untouched (transparent) layer pixels leave the surface alone.
            assert_eq!(px(7, 5), BLACK);

            sk_paint_unref(white);
            sk_canvas_release(canvas);
            sk_surface_unref(surface);
            assert!(!sk_last_call_panicked());
        }
    }

    #[test]
    fn test_save_layer_nested_layers_multiply_alpha() {
        unsafe {
            let surface = sk_surface_new_raster(10, 10);
            let canvas = sk_surface_lock_canvas(surface);
            sk_canvas_clear(canvas, 0xFF00_0000);
            let half_alpha = paint_with_color(0x80FF_FFFF);
            let white = paint_with_color(0xFFFF_FFFF);
            let left = sk_rect_t {
                left: 0.0,
                top: 0.0,
                right: 5.0,
                bottom: 10.0,
            };

            assert_eq!(sk_canvas_save_layer(canvas, ptr::null(), half_alpha), 1);
            // Drawn directly in the outer layer: 50%.
            sk_canvas_draw_rect(canvas, &raw const left, white);
            assert_eq!(sk_canvas_save_layer(canvas, ptr::null(), half_alpha), 2);
            // Drawn in the inner layer: 50% of 50% where it lands on
            // transparent outer-layer pixels.
            sk_canvas_draw_rect(canvas, &raw const FULL, white);

            // Inner restore composites into the OUTER layer, not the surface.
            sk_canvas_restore(canvas);
            assert_eq!(sk_canvas_get_save_count(canvas), 2);
            let px = read_rgba(surface, 10, 10);
            assert_eq!(px(7, 5), BLACK, "inner layer must land in the outer layer");

            sk_canvas_restore(canvas);
            let px = read_rgba(surface, 10, 10);
            // Right half: only the inner layer's white, at 0.5 * 0.5.
            assert_gray(px(7, 5), 64, "nested 50% x 50% over black");
            // Left half: outer white (1.0) under inner white at 50% is still
            // opaque white in the outer layer, then 50% onto black.
            assert_gray(px(2, 5), 128, "outer-layer content at 50%");

            sk_paint_unref(white);
            sk_paint_unref(half_alpha);
            sk_canvas_release(canvas);
            sk_surface_unref(surface);
            assert!(!sk_last_call_panicked());
        }
    }

    #[test]
    fn test_save_layer_bounds_limit_the_layer() {
        unsafe {
            let surface = sk_surface_new_raster(10, 10);
            let canvas = sk_surface_lock_canvas(surface);
            sk_canvas_clear(canvas, 0xFF00_0000);
            let white = paint_with_color(0xFFFF_FFFF);

            // Bounds are in local space: under translate(2, 2) the local
            // rect (0..4) is device (2..6).
            sk_canvas_translate(canvas, 2.0, 2.0);
            let bounds = sk_rect_t {
                left: 0.0,
                top: 0.0,
                right: 4.0,
                bottom: 4.0,
            };
            assert_eq!(
                sk_canvas_save_layer(canvas, &raw const bounds, ptr::null()),
                1
            );
            // Local (-2..8) covers the whole device.
            let everywhere = sk_rect_t {
                left: -2.0,
                top: -2.0,
                right: 8.0,
                bottom: 8.0,
            };
            sk_canvas_draw_rect(canvas, &raw const everywhere, white);
            sk_canvas_restore(canvas);

            let px = read_rgba(surface, 10, 10);
            assert_eq!(px(2, 2), WHITE, "top-left pixel of the layer bounds");
            assert_eq!(px(5, 5), WHITE, "bottom-right pixel of the layer bounds");
            assert_eq!(px(1, 3), BLACK, "left of the layer bounds");
            assert_eq!(px(6, 3), BLACK, "right of the layer bounds");
            assert_eq!(px(3, 1), BLACK, "above the layer bounds");
            assert_eq!(px(3, 6), BLACK, "below the layer bounds");

            // A layer whose bounds miss the surface entirely draws nothing
            // but still balances with its restore.
            let off_surface = sk_rect_t {
                left: 100.0,
                top: 100.0,
                right: 120.0,
                bottom: 120.0,
            };
            sk_canvas_clear(canvas, 0xFF00_0000);
            assert_eq!(
                sk_canvas_save_layer(canvas, &raw const off_surface, ptr::null()),
                1
            );
            sk_canvas_draw_rect(canvas, &raw const everywhere, white);
            sk_canvas_restore(canvas);
            assert_eq!(sk_canvas_get_save_count(canvas), 1);
            let px = read_rgba(surface, 10, 10);
            assert_eq!(px(5, 5), BLACK);
            assert_eq!(px(9, 9), BLACK);

            sk_paint_unref(white);
            sk_canvas_release(canvas);
            sk_surface_unref(surface);
            assert!(!sk_last_call_panicked());
        }
    }

    #[test]
    fn test_save_layer_composites_through_the_enclosing_clip() {
        unsafe {
            let surface = sk_surface_new_raster(10, 10);
            let canvas = sk_surface_lock_canvas(surface);
            sk_canvas_clear(canvas, 0xFF00_0000);
            let half_alpha = paint_with_color(0x80FF_FFFF);
            let white = paint_with_color(0xFFFF_FFFF);

            // Clip set BEFORE the layer limits the composite; a clip set
            // INSIDE the layer limits draws into it and is popped by the
            // restore.
            let left_half = sk_rect_t {
                left: 0.0,
                top: 0.0,
                right: 5.0,
                bottom: 10.0,
            };
            let top_half = sk_rect_t {
                left: 0.0,
                top: 0.0,
                right: 10.0,
                bottom: 5.0,
            };
            assert!(sk_canvas_clip_rect(canvas, &raw const left_half, 1, false));
            assert_eq!(sk_canvas_save_layer(canvas, ptr::null(), half_alpha), 1);
            assert!(sk_canvas_clip_rect(canvas, &raw const top_half, 1, false));
            sk_canvas_draw_rect(canvas, &raw const FULL, white);
            sk_canvas_restore(canvas);

            let px = read_rgba(surface, 10, 10);
            assert_gray(px(2, 2), 128, "inside both clips");
            assert_eq!(px(7, 2), BLACK, "outside the clip set before the layer");
            assert_eq!(px(2, 7), BLACK, "outside the clip set inside the layer");

            // The inner clip is gone after the restore; the outer one stays.
            sk_canvas_draw_rect(canvas, &raw const FULL, white);
            let px = read_rgba(surface, 10, 10);
            assert_eq!(px(2, 7), WHITE);
            assert_eq!(px(7, 7), BLACK);

            sk_paint_unref(white);
            sk_paint_unref(half_alpha);
            sk_canvas_release(canvas);
            sk_surface_unref(surface);
            assert!(!sk_last_call_panicked());
        }
    }

    #[test]
    fn test_restore_to_count_composites_layers_it_crosses() {
        unsafe {
            let surface = sk_surface_new_raster(10, 10);
            let canvas = sk_surface_lock_canvas(surface);
            sk_canvas_clear(canvas, 0xFF00_0000);
            let half_alpha = paint_with_color(0x80FF_FFFF);
            let white = paint_with_color(0xFFFF_FFFF);

            assert_eq!(sk_canvas_get_save_count(canvas), 1);
            let outer = sk_canvas_save(canvas);
            assert_eq!(outer, 1);
            sk_canvas_translate(canvas, 100.0, 100.0);
            assert_eq!(sk_canvas_save_layer(canvas, ptr::null(), half_alpha), 2);
            assert_eq!(sk_canvas_save(canvas), 3);
            assert_eq!(sk_canvas_save_layer(canvas, ptr::null(), half_alpha), 4);
            // Local (-100..-90) is device (0..10) under the translate.
            let device_full = sk_rect_t {
                left: -100.0,
                top: -100.0,
                right: -90.0,
                bottom: -90.0,
            };
            sk_canvas_draw_rect(canvas, &raw const device_full, white);

            // The current count, or one above it, is a no-op.
            assert_eq!(sk_canvas_get_save_count(canvas), 5);
            sk_canvas_restore_to_count(canvas, 5);
            sk_canvas_restore_to_count(canvas, 6);
            sk_canvas_restore_to_count(canvas, i32::MAX);
            assert_eq!(sk_canvas_get_save_count(canvas), 5);

            // Unwind everything back to (and including) the first save,
            // crossing both layers.
            sk_canvas_restore_to_count(canvas, outer);
            assert_eq!(sk_canvas_get_save_count(canvas), 1);
            let px = read_rgba(surface, 10, 10);
            assert_gray(px(5, 5), 64, "both crossed layers composited (0.5 * 0.5)");

            // The translate saved by the first save is gone again.
            sk_canvas_draw_rect(canvas, &raw const FULL, white);
            let px = read_rgba(surface, 10, 10);
            assert_eq!(px(5, 5), WHITE);

            // Nothing left to restore: both forms are no-ops.
            sk_canvas_restore_to_count(canvas, 0);
            sk_canvas_restore(canvas);
            assert_eq!(sk_canvas_get_save_count(canvas), 1);
            assert_eq!(sk_canvas_save(canvas), 1);
            assert_eq!(sk_canvas_get_save_count(canvas), 2);
            sk_canvas_restore_to_count(canvas, -7);
            assert_eq!(sk_canvas_get_save_count(canvas), 1);
            assert_eq!(sk_canvas_get_save_count(ptr::null()), 0);

            sk_paint_unref(white);
            sk_paint_unref(half_alpha);
            sk_canvas_release(canvas);
            sk_surface_unref(surface);
            assert!(!sk_last_call_panicked());
        }
    }

    #[test]
    fn test_canvas_release_flushes_nested_open_layers() {
        unsafe {
            let surface = sk_surface_new_raster(10, 10);
            let canvas = sk_surface_lock_canvas(surface);
            sk_canvas_clear(canvas, 0xFF00_0000);
            let half_alpha = paint_with_color(0x80FF_FFFF);
            let white = paint_with_color(0xFFFF_FFFF);

            sk_canvas_save_layer(canvas, ptr::null(), half_alpha);
            sk_canvas_save(canvas);
            sk_canvas_save_layer(canvas, ptr::null(), ptr::null());
            sk_canvas_draw_rect(canvas, &raw const FULL, white);
            sk_paint_unref(white);
            sk_paint_unref(half_alpha);

            // Released with two layers still open: they are flushed, not
            // dropped, and nothing leaks or dangles.
            sk_canvas_release(canvas);
            let px = read_rgba(surface, 10, 10);
            assert_gray(px(5, 5), 128, "open layers flushed on release");

            sk_surface_unref(surface);
            assert!(!sk_last_call_panicked());
        }
    }

    #[test]
    fn test_save_layer_applies_paint_blend_mode() {
        unsafe {
            let surface = sk_surface_new_raster(10, 10);
            let canvas = sk_surface_lock_canvas(surface);
            sk_canvas_clear(canvas, 0xFFFF_0000); // opaque red

            // DstOver: the layer goes UNDER the opaque surface content, so
            // an opaque blue layer must leave the red untouched.
            let dst_over = paint_with_color(0xFFFF_FFFF);
            assert!(sk_paint_set_blend_mode(dst_over, BlendMode::DstOver as u32));
            let blue = paint_with_color(0xFF00_00FF);
            sk_canvas_save_layer(canvas, ptr::null(), dst_over);
            sk_canvas_draw_rect(canvas, &raw const FULL, blue);
            sk_canvas_restore(canvas);
            let px = read_rgba(surface, 10, 10);
            assert_eq!(px(5, 5), [255, 0, 0, 255], "DstOver layer must stay under");

            // Default SrcOver: the same layer now covers the red.
            sk_canvas_save_layer(canvas, ptr::null(), ptr::null());
            sk_canvas_draw_rect(canvas, &raw const FULL, blue);
            sk_canvas_restore(canvas);
            let px = read_rgba(surface, 10, 10);
            assert_eq!(px(5, 5), [0, 0, 255, 255]);

            sk_paint_unref(blue);
            sk_paint_unref(dst_over);
            sk_canvas_release(canvas);
            sk_surface_unref(surface);
            assert!(!sk_last_call_panicked());
        }
    }

    /// An anti-aliased clip whose edges fall on pixel centers: the outermost
    /// ring of a 10x10 surface gets ~50% coverage (~25% in the corners).
    static AA_CLIP: sk_rect_t = sk_rect_t {
        left: 0.5,
        top: 0.5,
        right: 9.5,
        bottom: 9.5,
    };

    /// Where [`AA_CLIP`] is set relative to the layers opened around a white
    /// fill over black.
    #[derive(Debug, Clone, Copy)]
    enum AaClipCase {
        /// Clip, then draw straight onto the surface (the reference).
        NoLayer,
        /// Clip, open one layer, draw.
        BeforeLayer,
        /// Clip, open two nested layers, draw.
        BeforeTwoLayers,
        /// Open a layer, clip, open a second layer, draw.
        BetweenTwoLayers,
    }

    /// Render `case` on a fresh black 10x10 surface and return its pixels.
    unsafe fn render_aa_clip_case(case: AaClipCase) -> impl Fn(usize, usize) -> [u8; 4] {
        let surface = sk_surface_new_raster(10, 10);
        let canvas = sk_surface_lock_canvas(surface);
        sk_canvas_clear(canvas, 0xFF00_0000);
        let white = paint_with_color(0xFFFF_FFFF);

        match case {
            AaClipCase::NoLayer => {
                assert!(sk_canvas_clip_rect(canvas, &raw const AA_CLIP, 1, true));
            }
            AaClipCase::BeforeLayer => {
                assert!(sk_canvas_clip_rect(canvas, &raw const AA_CLIP, 1, true));
                sk_canvas_save_layer(canvas, ptr::null(), ptr::null());
            }
            AaClipCase::BeforeTwoLayers => {
                assert!(sk_canvas_clip_rect(canvas, &raw const AA_CLIP, 1, true));
                sk_canvas_save_layer(canvas, ptr::null(), ptr::null());
                sk_canvas_save_layer(canvas, ptr::null(), ptr::null());
            }
            AaClipCase::BetweenTwoLayers => {
                sk_canvas_save_layer(canvas, ptr::null(), ptr::null());
                assert!(sk_canvas_clip_rect(canvas, &raw const AA_CLIP, 1, true));
                sk_canvas_save_layer(canvas, ptr::null(), ptr::null());
            }
        }
        sk_canvas_draw_rect(canvas, &raw const FULL, white);
        // Unwind every save, compositing whatever layers were opened.
        sk_canvas_restore_to_count(canvas, 1);

        sk_paint_unref(white);
        sk_canvas_release(canvas);
        let px = read_rgba(surface, 10, 10);
        sk_surface_unref(surface);
        assert!(!sk_last_call_panicked());
        px
    }

    /// Assert that `case` renders the same pixels (within 1 per channel) as
    /// the same clip + draw without any layer.
    unsafe fn assert_aa_clip_case_matches_no_layer(case: AaClipCase) {
        let reference = render_aa_clip_case(AaClipCase::NoLayer);
        // The test is only meaningful if the clip edge is really partial.
        let edge = reference(0, 5);
        assert!(
            (100..=156).contains(&edge[0]),
            "expected a ~50% clip edge in the reference, got {edge:?}"
        );
        assert_eq!(reference(5, 5), WHITE);

        let actual = render_aa_clip_case(case);
        for (x, y) in [(0, 5), (9, 5), (5, 0), (5, 9), (0, 0), (9, 9), (5, 5)] {
            let (want, got) = (reference(x, y), actual(x, y));
            for (w, g) in want.iter().zip(got.iter()) {
                assert!(
                    w.abs_diff(*g) <= 1,
                    "{case:?} at ({x}, {y}): expected {want:?} (no layer), got {got:?}"
                );
            }
        }
    }

    #[test]
    fn test_save_layer_applies_enclosing_aa_clip_once() {
        unsafe {
            assert_aa_clip_case_matches_no_layer(AaClipCase::BeforeLayer);
        }
    }

    #[test]
    fn test_nested_save_layers_apply_enclosing_aa_clip_once() {
        unsafe {
            assert_aa_clip_case_matches_no_layer(AaClipCase::BeforeTwoLayers);
        }
    }

    #[test]
    fn test_nested_save_layers_apply_aa_clip_set_between_them_once() {
        unsafe {
            assert_aa_clip_case_matches_no_layer(AaClipCase::BetweenTwoLayers);
        }
    }

    #[test]
    fn test_get_save_count_restore_to_count_idiom_keeps_outer_state() {
        unsafe {
            let surface = sk_surface_new_raster(40, 40);
            let canvas = sk_surface_lock_canvas(surface);
            sk_canvas_clear(canvas, 0xFF00_0000);
            let white = paint_with_color(0xFFFF_FFFF);
            let ten = sk_rect_t {
                left: 0.0,
                top: 0.0,
                right: 10.0,
                bottom: 10.0,
            };

            // Skia's convention: a fresh canvas has a save count of 1, and
            // save returns the count before the push.
            assert_eq!(sk_canvas_get_save_count(canvas), 1);
            assert_eq!(sk_canvas_save(canvas), 1);
            sk_canvas_translate(canvas, 20.0, 20.0);

            // `int n = getSaveCount(); ...; restoreToCount(n);`
            let n = sk_canvas_get_save_count(canvas);
            assert_eq!(n, 2);
            // Restoring to the current count is a no-op.
            sk_canvas_restore_to_count(canvas, n);
            assert_eq!(sk_canvas_get_save_count(canvas), 2);

            assert_eq!(sk_canvas_save_layer(canvas, ptr::null(), ptr::null()), 2);
            sk_canvas_translate(canvas, 100.0, 100.0);
            assert_eq!(sk_canvas_save(canvas), 3);
            assert_eq!(sk_canvas_get_save_count(canvas), 4);
            sk_canvas_restore_to_count(canvas, n);
            assert_eq!(sk_canvas_get_save_count(canvas), 2);

            // The outer save (and its translate) must still be in effect:
            // local (0..10) lands on device (20..30).
            sk_canvas_draw_rect(canvas, &raw const ten, white);
            let px = read_rgba(surface, 40, 40);
            assert_eq!(px(25, 25), WHITE, "the outer translate was popped");
            assert_eq!(px(5, 5), BLACK, "the outer translate was popped");

            // Restoring to the count `save` returned undoes that save.
            sk_canvas_restore_to_count(canvas, 1);
            assert_eq!(sk_canvas_get_save_count(canvas), 1);
            sk_canvas_draw_rect(canvas, &raw const ten, white);
            let px = read_rgba(surface, 40, 40);
            assert_eq!(px(5, 5), WHITE);

            sk_paint_unref(white);
            sk_canvas_release(canvas);
            sk_surface_unref(surface);
            assert!(!sk_last_call_panicked());
        }
    }

    #[test]
    fn test_save_layer_allocation_failure_still_balances_restore() {
        unsafe {
            let surface = sk_surface_new_raster(10, 10);
            let canvas = sk_surface_lock_canvas(surface);
            sk_canvas_clear(canvas, 0xFF00_0000);
            let white = paint_with_color(0xFFFF_FFFF);

            assert_eq!(sk_canvas_save(canvas), 1);
            sk_canvas_translate(canvas, 2.0, 2.0);

            // The layer buffer cannot be allocated: like upstream
            // `saveLayer`, the call still pushes a save and reports the
            // usual count.
            FAIL_LAYER_ALLOCATION.with(|fail| fail.set(true));
            let count = sk_canvas_save_layer(canvas, ptr::null(), ptr::null());
            FAIL_LAYER_ALLOCATION.with(|fail| fail.set(false));
            assert_eq!(count, 2);
            assert_eq!(sk_canvas_get_save_count(canvas), 3);

            // Draws into the pixel-less layer are dropped...
            sk_canvas_translate(canvas, 100.0, 100.0);
            sk_canvas_draw_rect(canvas, &raw const FULL, white);
            sk_canvas_clear(canvas, 0xFFFF_FFFF);
            let px = read_rgba(surface, 10, 10);
            assert_eq!(px(5, 5), BLACK);

            // ...and the matching restore pops exactly that save: nothing is
            // composited and the enclosing save is still open.
            sk_canvas_restore(canvas);
            assert_eq!(sk_canvas_get_save_count(canvas), 2);
            let px = read_rgba(surface, 10, 10);
            assert_eq!(px(5, 5), BLACK);
            assert_eq!(px(0, 0), BLACK);

            // The enclosing save's translate(2, 2) is still in effect and
            // draws reach the surface again: local (0..4) is device (2..6).
            let four = sk_rect_t {
                left: 0.0,
                top: 0.0,
                right: 4.0,
                bottom: 4.0,
            };
            sk_canvas_draw_rect(canvas, &raw const four, white);
            let px = read_rgba(surface, 10, 10);
            assert_eq!(px(3, 3), WHITE);
            assert_eq!(px(5, 5), WHITE);
            assert_eq!(px(1, 1), BLACK, "the enclosing save was popped too");
            assert_eq!(px(6, 6), BLACK);

            sk_canvas_restore(canvas);
            assert_eq!(sk_canvas_get_save_count(canvas), 1);

            sk_paint_unref(white);
            sk_canvas_release(canvas);
            sk_surface_unref(surface);
            assert!(!sk_last_call_panicked());
        }
    }

    #[test]
    fn test_surface_lock_guard_unlocks_and_unrefs_during_unwind() {
        unsafe {
            let surface = sk_surface_new_raster(4, 4);
            let canvas = sk_surface_lock_canvas(surface);
            assert!(!canvas.is_null());
            assert_eq!(sk_surface_get_refcnt(surface), 2);
            assert!(is_surface_locked(surface));
            let _ = sk_last_call_panicked();

            // What `sk_canvas_release` does, with the layer flush panicking.
            catch_panic_void(|| {
                let _surface_lock = SurfaceLockGuard((*canvas).surface);
                let _canvas = Box::from_raw(canvas);
                panic!("flushing the open layers failed");
            });
            assert!(sk_last_call_panicked());

            // The surface is unlocked and back to the caller's reference.
            assert!(!is_surface_locked(surface));
            assert_eq!(sk_surface_get_refcnt(surface), 1);
            let again = sk_surface_lock_canvas(surface);
            assert!(!again.is_null());
            sk_canvas_release(again);
            assert_eq!(sk_surface_get_refcnt(surface), 1);
            sk_surface_unref(surface);
        }
    }

    #[test]
    fn test_refcnt_get_count_rejects_non_tagged_pointer() {
        unsafe {
            // A live, non-refcounted allocation of sufficient size must
            // fail the tag check and return 0, not a bogus count.
            let junk: [u32; 4] = [0xDEAD_BEEF, 1, 2, 3];
            assert_eq!(sk_refcnt_get_count(junk.as_ptr().cast::<sk_refcnt_t>()), 0);
        }
    }

    /// The fixed-length float-array parameters go through `checked_slice`
    /// like every other array parameter: null and misaligned pointers are
    /// rejected instead of being read.
    #[test]
    fn test_fixed_float_arrays_reject_null_and_misaligned_pointers() {
        unsafe {
            // 21 floats of storage; one byte in is misaligned for `f32`.
            let mut storage = [0.0f32; 21];
            storage[0] = 1.0;
            storage[6] = 1.0;
            storage[12] = 1.0;
            storage[18] = 1.0;
            let aligned = storage.as_ptr();
            let misaligned = aligned.byte_add(1);

            assert!(sk_colorfilter_new_matrix(ptr::null()).is_null());
            assert!(sk_colorfilter_new_matrix(misaligned).is_null());
            let filter = sk_colorfilter_new_matrix(aligned);
            assert!(!filter.is_null());
            sk_colorfilter_unref(filter);

            let identity = sk_matrix44_t::default().values;
            assert_eq!(sk_matrix44_from_array(ptr::null()).values, identity);
            assert_eq!(sk_matrix44_from_array(misaligned).values, identity);
            let values: [f32; 16] = std::array::from_fn(|i| f32::from(u8::try_from(i).unwrap()));
            assert_eq!(sk_matrix44_from_array(values.as_ptr()).values, values);
            assert!(!sk_last_call_panicked());
        }
    }

    #[test]
    fn test_repeated_rect_clips_do_not_accumulate() {
        unsafe {
            let surface = sk_surface_new_raster(20, 20);
            let canvas = sk_surface_lock_canvas(surface);
            sk_canvas_clear(canvas, 0xFF00_0000);
            let white = paint_with_color(0xFFFF_FFFF);

            // A caller that clips before every draw and never saves.
            let clip = |left: f32, right: f32| sk_rect_t {
                left,
                top: 2.0,
                right,
                bottom: 18.0,
            };
            let wide = clip(2.0, 18.0);
            for _ in 0..10_000 {
                assert!(sk_canvas_clip_rect(canvas, &raw const wide, 1, false));
            }
            assert_eq!((*canvas).state.clips.len(), 1);

            // Merged clips intersect exactly as separate ones do, also
            // under a scale and translate.
            sk_canvas_translate(canvas, 4.0, 0.0);
            sk_canvas_scale(canvas, 2.0, 1.0);
            let narrow = clip(1.0, 4.0); // device x 6..12
            assert!(sk_canvas_clip_rect(canvas, &raw const narrow, 1, false));
            assert_eq!((*canvas).state.clips.len(), 1);
            let big = sk_rect_t {
                left: -100.0,
                top: -100.0,
                right: 100.0,
                bottom: 100.0,
            };
            sk_canvas_draw_rect(canvas, &raw const big, white);
            let px = read_rgba(surface, 20, 20);
            assert_eq!(px(8, 10), WHITE);
            assert_eq!(px(11, 10), WHITE);
            assert_eq!(px(5, 10), BLACK, "left of the merged clip");
            assert_eq!(px(12, 10), BLACK, "right of the merged clip");
            assert_eq!(px(8, 1), BLACK, "above the merged clip");
            assert_eq!(px(8, 18), BLACK, "below the merged clip");

            // Clips that cannot be merged are kept apart: anti-aliased,
            // difference, rotated, or made under another save.
            assert!(sk_canvas_clip_rect(canvas, &raw const narrow, 1, true));
            assert!(sk_canvas_clip_rect(canvas, &raw const narrow, 1, true));
            assert_eq!((*canvas).state.clips.len(), 3);
            sk_canvas_save(canvas);
            assert!(sk_canvas_clip_rect(canvas, &raw const narrow, 1, false));
            assert_eq!((*canvas).state.clips.len(), 4, "not merged across a save");
            assert!(sk_canvas_clip_rect(canvas, &raw const narrow, 1, false));
            assert_eq!((*canvas).state.clips.len(), 4);
            sk_canvas_restore(canvas);
            assert_eq!((*canvas).state.clips.len(), 3);

            // Disjoint rectangles merge into an empty clip: nothing draws.
            sk_canvas_restore_to_count(canvas, 1);
            let away = clip(50.0, 60.0);
            assert!(sk_canvas_clip_rect(canvas, &raw const narrow, 1, false));
            assert!(sk_canvas_clip_rect(canvas, &raw const away, 1, false));
            sk_canvas_clear(canvas, 0xFF00_0000);
            let before = read_rgba(surface, 20, 20);
            sk_canvas_draw_rect(canvas, &raw const big, white);
            let after = read_rgba(surface, 20, 20);
            for (x, y) in [(8, 10), (0, 0), (19, 19), (6, 2)] {
                assert_eq!(after(x, y), before(x, y), "drew through an empty clip");
            }

            sk_paint_unref(white);
            sk_canvas_release(canvas);
            sk_surface_unref(surface);
            assert!(!sk_last_call_panicked());
        }
    }

    #[test]
    fn test_rect_clip_is_not_merged_into_difference_or_aa_clip() {
        unsafe {
            let big = sk_rect_t {
                left: 0.0,
                top: 0.0,
                right: 10.0,
                bottom: 10.0,
            };
            let left = sk_rect_t {
                left: 0.0,
                top: 0.0,
                right: 5.0,
                bottom: 10.0,
            };
            let right = sk_rect_t {
                left: 3.0,
                top: 0.0,
                right: 10.0,
                bottom: 10.0,
            };
            for (first_op, first_aa) in [(0, false), (1, true)] {
                let surface = sk_surface_new_raster(10, 10);
                let canvas = sk_surface_lock_canvas(surface);
                sk_canvas_clear(canvas, 0xFF00_0000);
                let white = paint_with_color(0xFFFF_FFFF);
                assert!(sk_canvas_clip_rect(
                    canvas,
                    &raw const left,
                    first_op,
                    first_aa
                ));
                assert!(sk_canvas_clip_rect(canvas, &raw const right, 1, false));
                assert_eq!((*canvas).state.clips.len(), 2);
                sk_canvas_draw_rect(canvas, &raw const big, white);
                let px = read_rgba(surface, 10, 10);
                if first_op == 0 {
                    // Outside [0, 5) and inside [3, 10): x in 5..10.
                    assert_eq!(px(4, 5), BLACK, "difference clip was dropped");
                    assert_eq!(px(6, 5), WHITE);
                } else {
                    // Inside [0, 5) and inside [3, 10): x in 3..5.
                    assert_eq!(px(2, 5), BLACK);
                    assert_eq!(px(4, 5), WHITE);
                    assert_eq!(px(6, 5), BLACK);
                }
                sk_paint_unref(white);
                sk_canvas_release(canvas);
                sk_surface_unref(surface);
            }
            assert!(!sk_last_call_panicked());
        }
    }

    #[test]
    fn test_clip_entries_are_capped() {
        unsafe {
            let surface = sk_surface_new_raster(8, 8);
            let canvas = sk_surface_lock_canvas(surface);
            let r = sk_rect_t {
                left: 0.0,
                top: 0.0,
                right: 8.0,
                bottom: 8.0,
            };
            // Anti-aliased rectangles are never merged.
            for _ in 0..SK_MAX_CLIP_ENTRIES {
                assert!(sk_canvas_clip_rect(canvas, &raw const r, 1, true));
            }
            assert!(!sk_canvas_clip_rect(canvas, &raw const r, 1, true));
            let b = sk_pathbuilder_new();
            sk_pathbuilder_add_rect(b, &raw const r);
            let path = sk_pathbuilder_detach(b);
            sk_pathbuilder_delete(b);
            assert!(!sk_canvas_clip_path(canvas, path, 1, false));
            assert_eq!((*canvas).state.clips.len(), SK_MAX_CLIP_ENTRIES);
            sk_path_unref(path);
            sk_canvas_release(canvas);
            sk_surface_unref(surface);
            assert!(!sk_last_call_panicked());
        }
    }

    #[test]
    fn test_surface_can_be_read_and_counted_while_locked() {
        unsafe {
            let surface = sk_surface_new_raster(6, 4);
            let canvas = sk_surface_lock_canvas(surface);
            sk_canvas_clear(canvas, 0xFFFF_FFFF);

            // Interleave every surface call that stays valid during a lock
            // with draws on the canvas.
            assert_eq!(sk_surface_get_width(surface), 6);
            assert_eq!(sk_surface_get_height(surface), 4);
            sk_surface_ref(surface);
            assert_eq!(sk_surface_get_refcnt(surface), 3);
            assert!(!sk_surface_is_unique(surface));
            sk_surface_unref(surface);

            let mut buf = vec![0_u8; 6 * 4 * 4];
            assert_eq!(
                sk_surface_read_pixels(surface, buf.as_mut_ptr(), buf.len()),
                buf.len()
            );
            assert_eq!(&buf[0..4], &[255, 255, 255, 255]);

            sk_canvas_clear(canvas, 0xFFFF_0000);
            let mut pixels: *const u8 = ptr::null();
            let mut row_bytes = 0_usize;
            assert!(sk_surface_peek_pixels(
                surface,
                &raw mut pixels,
                &raw mut row_bytes
            ));
            assert_eq!(row_bytes, 24);
            assert_eq!(std::slice::from_raw_parts(pixels, 4), &[255, 0, 0, 255]);

            // The draw helpers stay rejected, and the canvas still draws.
            sk_surface_clear(surface, 0xFF00_FF00);
            sk_canvas_save_layer(canvas, ptr::null(), ptr::null());
            sk_canvas_clear(canvas, 0xFF00_00FF);
            assert_eq!(
                sk_surface_read_pixels(surface, buf.as_mut_ptr(), buf.len()),
                buf.len()
            );
            assert_eq!(
                &buf[0..4],
                &[255, 0, 0, 255],
                "the open layer is not in yet"
            );
            sk_canvas_restore(canvas);
            assert_eq!(
                sk_surface_read_pixels(surface, buf.as_mut_ptr(), buf.len()),
                buf.len()
            );
            assert_eq!(&buf[0..4], &[0, 0, 255, 255]);

            sk_canvas_release(canvas);
            assert_eq!(sk_surface_get_refcnt(surface), 1);
            assert_eq!(sk_surface_get_width(surface), 6);
            assert_eq!(
                sk_surface_read_pixels(surface, buf.as_mut_ptr(), buf.len()),
                buf.len()
            );
            assert_eq!(&buf[0..4], &[0, 0, 255, 255]);
            sk_surface_unref(surface);
            assert!(!sk_last_call_panicked());
        }
    }
}
