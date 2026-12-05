//! GPU backends for skia-rs.
//!
//! This crate provides hardware-accelerated rendering:
//! - Vulkan backend (via ash)
//! - OpenGL backend (via glow)
//! - Metal backend (via metal-rs)
//! - WebGPU/cross-platform backend (via wgpu)
//!
//! ## Features
//!
//! - **Pipeline State Management**: Render and compute pipeline configuration
//! - **Shader Compilation**: WGSL shader compilation and caching
//! - **Command Buffer Recording**: Efficient command batching and submission
//! - **Path Tessellation**: Convert paths to GPU-friendly triangle meshes
//! - **Stencil-Then-Cover**: Complex path rendering with correct winding rules
//! - **Atlas Management**: Efficient batching of small elements
//! - **Glyph Cache**: Fast text rendering with cached glyphs
//! - **Gradient Textures**: Generate gradient lookup textures
//! - **Image Tiling**: Tile modes for image rendering
//! - **MSAA Support**: Multi-sample anti-aliasing
//! - **SDF Rendering**: Signed distance field for resolution-independent shapes

#![warn(missing_docs)]
#![warn(clippy::all)]

/// Numeric cast helpers local to `skia-rs-gpu`.
///
/// Mirrors `skia_rs_core::cast`: narrowing/widening-but-lossy casts that have
/// no safe standard-library equivalent get a single, documented home here
/// instead of scattered bare `as` casts. Every value passed through these
/// helpers in this crate is a loop counter, vertex/index count, or pixel
/// dimension — always far below the precision or range limits these guard
/// against, so the theoretical loss they flag never occurs in practice.
pub(crate) mod cast_util {
    /// Convert a `u32` count/index to `f32` (e.g. loop-ratio interpolation).
    #[inline]
    #[must_use]
    pub const fn scalar_from_u32(x: u32) -> f32 {
        #[allow(clippy::cast_precision_loss)]
        {
            x as f32
        }
    }

    /// Convert a `usize` count/index to `f32` (e.g. loop-ratio interpolation).
    #[inline]
    #[must_use]
    pub const fn scalar_from_usize(x: usize) -> f32 {
        #[allow(clippy::cast_precision_loss)]
        {
            x as f32
        }
    }

    /// Convert a `u64` count/hash to `f64`.
    #[inline]
    #[must_use]
    pub const fn f64_from_u64(x: u64) -> f64 {
        #[allow(clippy::cast_precision_loss)]
        {
            x as f64
        }
    }

    /// Narrow a `usize` length/index to `u32`.
    ///
    /// # Panics
    /// Panics if `x` exceeds `u32::MAX`, which never happens for the
    /// vertex/index counts and dimensions this crate deals with.
    #[inline]
    #[must_use]
    pub fn u32_from_usize(x: usize) -> u32 {
        u32::try_from(x).expect("value exceeds u32::MAX")
    }

    /// Saturating `f32` -> `u32` conversion (truncates toward zero, then
    /// saturates via [`skia_rs_core::cast::saturate_to_i32`]; negative inputs
    /// map to 0).
    ///
    /// NaN maps to 0. `saturate_to_i32` follows Skia and sends NaN to
    /// `i32::MAX`, which is the wrong answer for every use in this crate:
    /// the result is a loop bound or an element count, so a NaN coordinate
    /// would otherwise become ~2^31 iterations.
    #[inline]
    #[must_use]
    pub fn u32_from_scalar_sat(x: f32) -> u32 {
        if x.is_nan() {
            return 0;
        }
        u32::try_from(skia_rs_core::cast::saturate_to_i32(x)).unwrap_or(0)
    }

    /// Saturating `f32` -> `usize` conversion (see [`u32_from_scalar_sat`]);
    /// NaN maps to 0.
    #[inline]
    #[must_use]
    pub fn usize_from_scalar_sat(x: f32) -> usize {
        if x.is_nan() {
            return 0;
        }
        usize::try_from(skia_rs_core::cast::saturate_to_i32(x)).unwrap_or(0)
    }

    /// Saturating `f32` -> `u8` conversion (see [`u32_from_scalar_sat`]);
    /// NaN maps to 0.
    #[inline]
    #[must_use]
    pub fn u8_from_scalar_sat(x: f32) -> u8 {
        if x.is_nan() {
            return 0;
        }
        u8::try_from(skia_rs_core::cast::saturate_to_i32(x)).unwrap_or(if x < 0.0 {
            0
        } else {
            u8::MAX
        })
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        #[test]
        fn nan_maps_to_zero_not_i32_max() {
            assert_eq!(u32_from_scalar_sat(f32::NAN), 0);
            assert_eq!(usize_from_scalar_sat(f32::NAN), 0);
            assert_eq!(u8_from_scalar_sat(f32::NAN), 0);
            // Ordinary values are unchanged.
            assert_eq!(u32_from_scalar_sat(7.9), 7);
            assert_eq!(u32_from_scalar_sat(-3.0), 0);
            assert_eq!(usize_from_scalar_sat(f32::INFINITY), 2_147_483_520);
            assert_eq!(u8_from_scalar_sat(300.0), u8::MAX);
        }
    }
}

/// Support for tests that create a real GPU device.
#[cfg(all(
    test,
    not(target_arch = "wasm32"),
    any(feature = "wgpu-backend", feature = "vulkan")
))]
pub(crate) mod device_test {
    use parking_lot::{ReentrantMutex, ReentrantMutexGuard};

    static LOCK: ReentrantMutex<()> = ReentrantMutex::new(());

    /// Hold this for the whole of any test that creates, uses or drops a
    /// Vulkan-backed context (wgpu or native).
    ///
    /// With `wgpu::InstanceFlags::DEBUG` on, wgpu names every Vulkan object
    /// through `vkSetDebugUtilsObjectNameEXT`, and the Vulkan loader's
    /// implementation of that call walks its list of instances without
    /// taking the lock that instance creation and destruction hold. With
    /// the test harness running device tests on several threads, one
    /// test's `create_buffer` / `create_texture` raced another test's
    /// context creation or drop and crashed inside `libvulkan.so` (SIGSEGV
    /// at address 0, in roughly a third of full runs). `WgpuContext` no
    /// longer sets that flag by default (see
    /// `WgpuContextOptions::debug_labels`), which removed the crash on its
    /// own; this lock stays as a second line of defence, e.g. for a run
    /// with `WGPU_DEBUG=1`. It is re-entrant so a test may take it more
    /// than once (helpers that each create a context); declare the guard
    /// before the contexts so it is dropped after them.
    pub fn lock() -> ReentrantMutexGuard<'static, ()> {
        LOCK.lock()
    }

    /// True if `SKIA_RS_REQUIRE_GPU` is set to anything but the empty
    /// string or `0`: the host is meant to have an adapter (CI installs
    /// Mesa's software one), so its absence is a failure, not a skip.
    pub fn gpu_required() -> bool {
        std::env::var_os("SKIA_RS_REQUIRE_GPU").is_some_and(|v| !v.is_empty() && v != "0")
    }

    /// Call where a device test is about to return early because the host
    /// has no adapter or device. Prints `reason` and returns, or panics
    /// with it if [`gpu_required`].
    pub fn skip(reason: &str) {
        assert!(
            !gpu_required(),
            "SKIA_RS_REQUIRE_GPU is set but {reason}; install a (software) adapter or unset the variable"
        );
        eprintln!("{reason}; skipping device test");
    }
}

pub mod atlas;
pub mod command;
pub mod context;
pub mod debug;
pub mod glyph_cache;
pub mod gradient;
pub mod msaa;
pub mod paint_bridge;
pub mod pipeline;
pub mod sdf;
pub mod shader;
pub mod stencil_cover;
pub mod surface;
pub mod tessellation;
pub mod texture;
pub mod tiling;

#[cfg(feature = "wgpu-backend")]
pub mod wgpu_backend;

#[cfg(feature = "vulkan")]
pub mod vulkan_backend;

#[cfg(feature = "opengl")]
pub mod opengl_backend;

// The metal crate only compiles on Apple targets, so gate the backend
// module on both the feature and the target family.
#[cfg(all(feature = "metal", any(target_os = "macos", target_os = "ios")))]
pub mod metal_backend;

pub use atlas::*;
pub use command::*;
pub use context::*;
pub use glyph_cache::*;
pub use gradient::*;
pub use msaa::*;
pub use pipeline::*;
pub use sdf::*;
pub use shader::*;
pub use stencil_cover::*;
pub use surface::*;
pub use tessellation::*;
pub use texture::*;
pub use tiling::*;

#[cfg(feature = "wgpu-backend")]
pub use wgpu_backend::*;

#[cfg(feature = "vulkan")]
pub use vulkan_backend::*;

#[cfg(feature = "opengl")]
pub use opengl_backend::*;

#[cfg(all(feature = "metal", any(target_os = "macos", target_os = "ios")))]
pub use metal_backend::*;
