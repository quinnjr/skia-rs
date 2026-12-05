//! WebAssembly support for skia-rs.
//!
//! This module provides WASM-specific functionality for running
//! skia-rs in web browsers.
//!
//! # Example
//!
//! ```javascript
//! import init, { WasmSurface } from 'skia-rs';
//!
//! async function main() {
//!     await init();
//!
//!     const surface = new WasmSurface(800, 600);
//!     surface.clear(0xFFFFFFFF);
//!     surface.draw_circle(400, 300, 100, 0xFFFF0000);
//!
//!     // Get ImageData for canvas
//!     const imageData = surface.get_image_data();
//!     ctx.putImageData(imageData, 0, 0);
//! }
//! ```

#![cfg(target_arch = "wasm32")]
#![allow(
    clippy::missing_const_for_fn,
    reason = "`#[wasm_bindgen]` exports cannot be `const fn`: the macro generates non-const glue around them"
)]
#![allow(
    clippy::must_use_candidate,
    reason = "these functions are called from JavaScript, where `#[must_use]` has no effect"
)]

use wasm_bindgen::prelude::*;
use web_sys::{CanvasRenderingContext2d, HtmlCanvasElement, ImageData};

use crate::prelude::*;

/// WASM-friendly surface wrapper.
#[wasm_bindgen]
pub struct WasmSurface {
    inner: Surface,
}

#[wasm_bindgen]
impl WasmSurface {
    /// Create a new WASM surface.
    ///
    /// Fails if either dimension is zero or the surface would need more
    /// than `i32::MAX` bytes of pixels (`width * height * 4`).
    ///
    /// # Errors
    ///
    /// Returns a string `JsValue` describing the problem if the dimensions
    /// are invalid or the pixel buffer cannot be allocated.
    #[wasm_bindgen(constructor)]
    pub fn new(width: u32, height: u32) -> Result<Self, JsValue> {
        let (w, h) = crate::pixel_convert::checked_surface_dimensions(width, height)
            .ok_or_else(|| {
                JsValue::from_str(
                    "Invalid surface dimensions: width and height must be non-zero and width * height * 4 must not exceed 2147483647 bytes",
                )
            })?;
        let surface = Surface::new_raster_n32_premul(w, h)
            .ok_or_else(|| JsValue::from_str("Failed to create surface"))?;
        Ok(Self { inner: surface })
    }

    /// Get the width.
    #[wasm_bindgen(getter)]
    pub fn width(&self) -> u32 {
        // Surface dimensions are positive by construction.
        u32::try_from(self.inner.width()).unwrap_or(0)
    }

    /// Get the height.
    #[wasm_bindgen(getter)]
    pub fn height(&self) -> u32 {
        // Surface dimensions are positive by construction.
        u32::try_from(self.inner.height()).unwrap_or(0)
    }

    /// Clear the surface with a color (ARGB).
    pub fn clear(&mut self, color: u32) {
        let mut canvas = self.inner.raster_canvas();
        canvas.clear(Color(color));
    }

    /// Draw a rectangle.
    pub fn draw_rect(&mut self, x: f32, y: f32, width: f32, height: f32, color: u32) {
        let mut canvas = self.inner.raster_canvas();
        let mut paint = Paint::new();
        paint.set_color32(Color(color));
        canvas.draw_rect(&Rect::from_xywh(x, y, width, height), &paint);
    }

    /// Draw a circle.
    pub fn draw_circle(&mut self, cx: f32, cy: f32, radius: f32, color: u32) {
        let mut canvas = self.inner.raster_canvas();
        let mut paint = Paint::new();
        paint.set_color32(Color(color));
        canvas.draw_circle(Point::new(cx, cy), radius, &paint);
    }

    /// Draw a line.
    pub fn draw_line(&mut self, x0: f32, y0: f32, x1: f32, y1: f32, color: u32, width: f32) {
        let mut canvas = self.inner.raster_canvas();
        let mut paint = Paint::new();
        paint.set_color32(Color(color));
        paint.set_style(Style::Stroke);
        paint.set_stroke_width(width);
        canvas.draw_line(Point::new(x0, y0), Point::new(x1, y1), &paint);
    }

    /// Get pixel data as a `Uint8Array` laid out for `ImageData`.
    ///
    /// wasm-bindgen returns `Vec<u8>` as a `Uint8Array`; wrap it in a
    /// `Uint8ClampedArray` (`new Uint8ClampedArray(pixels.buffer)`) to pass
    /// it to the `ImageData` constructor, or use
    /// [`WasmSurface::get_image_data`] directly.
    ///
    /// The surface stores premultiplied RGBA8888 pixels internally; this
    /// converts to unpremultiplied (straight-alpha) RGBA8888 bytes, matching
    /// `ImageData`'s expected format (same conversion as
    /// [`WasmSurface::get_image_data`]).
    pub fn get_pixels(&self) -> Vec<u8> {
        crate::pixel_convert::premul_rgba_to_image_data(self.inner.pixels())
    }

    /// Get as `ImageData` for direct canvas rendering.
    ///
    /// The surface stores premultiplied RGBA8888 pixels; `ImageData`
    /// expects unpremultiplied (straight-alpha) RGBA8888. No channel
    /// reordering is needed — the surface is already RGBA, matching
    /// `ImageData`'s byte order.
    ///
    /// # Errors
    ///
    /// Returns the exception thrown by the `ImageData` constructor, if any.
    pub fn get_image_data(&self) -> Result<ImageData, JsValue> {
        let pixels = self.inner.pixels();
        let width = self.width();
        let height = self.height();

        let rgba = crate::pixel_convert::premul_rgba_to_image_data(pixels);

        ImageData::new_with_u8_clamped_array_and_sh(wasm_bindgen::Clamped(&rgba), width, height)
    }

    /// Draw to an HTML canvas element.
    ///
    /// # Errors
    ///
    /// Returns a `JsValue` if there is no window or document, no element
    /// with id `canvas_id`, the element is not a canvas or has no 2D
    /// context, or the browser rejects the image data.
    pub fn draw_to_canvas(&self, canvas_id: &str) -> Result<(), JsValue> {
        let document = web_sys::window()
            .ok_or_else(|| JsValue::from_str("No window"))?
            .document()
            .ok_or_else(|| JsValue::from_str("No document"))?;

        let canvas = document
            .get_element_by_id(canvas_id)
            .ok_or_else(|| JsValue::from_str("Canvas not found"))?
            .dyn_into::<HtmlCanvasElement>()?;

        let ctx = canvas
            .get_context("2d")?
            .ok_or_else(|| JsValue::from_str("No 2d context"))?
            .dyn_into::<CanvasRenderingContext2d>()?;

        let image_data = self.get_image_data()?;
        ctx.put_image_data(&image_data, 0.0, 0.0)?;

        Ok(())
    }
}

/// WASM-friendly paint wrapper.
#[wasm_bindgen]
pub struct WasmPaint {
    inner: Paint,
}

#[wasm_bindgen]
impl WasmPaint {
    /// Create a paint with default settings (opaque black fill).
    #[wasm_bindgen(constructor)]
    pub fn new() -> Self {
        Self {
            inner: Paint::new(),
        }
    }

    /// Set the color from a packed ARGB value (`0xAARRGGBB`).
    pub fn set_color(&mut self, color: u32) {
        self.inner.set_color32(Color(color));
    }

    /// Set the stroke width in pixels.
    pub fn set_stroke_width(&mut self, width: f32) {
        self.inner.set_stroke_width(width);
    }

    /// Enable or disable anti-aliasing.
    pub fn set_anti_alias(&mut self, aa: bool) {
        self.inner.set_anti_alias(aa);
    }

    /// Fill shapes drawn with this paint.
    pub fn set_style_fill(&mut self) {
        self.inner.set_style(Style::Fill);
    }

    /// Stroke the outline of shapes drawn with this paint.
    pub fn set_style_stroke(&mut self) {
        self.inner.set_style(Style::Stroke);
    }
}

impl Default for WasmPaint {
    fn default() -> Self {
        Self::new()
    }
}

/// WASM-friendly path builder.
#[wasm_bindgen]
pub struct WasmPathBuilder {
    inner: PathBuilder,
}

#[wasm_bindgen]
impl WasmPathBuilder {
    /// Create an empty path builder.
    #[wasm_bindgen(constructor)]
    pub fn new() -> Self {
        Self {
            inner: PathBuilder::new(),
        }
    }

    /// Start a new contour at `(x, y)`.
    pub fn move_to(&mut self, x: f32, y: f32) {
        self.inner.move_to(x, y);
    }

    /// Add a line from the current point to `(x, y)`.
    pub fn line_to(&mut self, x: f32, y: f32) {
        self.inner.line_to(x, y);
    }

    /// Add a quadratic bezier to `(x, y)` with control point `(cx, cy)`.
    pub fn quad_to(&mut self, cx: f32, cy: f32, x: f32, y: f32) {
        self.inner.quad_to(cx, cy, x, y);
    }

    /// Add a cubic bezier to `(x, y)` with control points `(c1x, c1y)` and
    /// `(c2x, c2y)`.
    pub fn cubic_to(&mut self, c1x: f32, c1y: f32, c2x: f32, c2y: f32, x: f32, y: f32) {
        self.inner.cubic_to(c1x, c1y, c2x, c2y, x, y);
    }

    /// Close the current contour.
    pub fn close(&mut self) {
        self.inner.close();
    }

    /// Add an axis-aligned rectangle with its top-left corner at `(x, y)`.
    pub fn add_rect(&mut self, x: f32, y: f32, width: f32, height: f32) {
        self.inner.add_rect(&Rect::from_xywh(x, y, width, height));
    }

    /// Add a circle centred at `(cx, cy)`.
    pub fn add_circle(&mut self, cx: f32, cy: f32, radius: f32) {
        self.inner.add_circle(cx, cy, radius);
    }
}

impl Default for WasmPathBuilder {
    fn default() -> Self {
        Self::new()
    }
}

/// Install a panic hook that reports Rust panics to the browser console.
///
/// Without a hook a panic surfaces in JavaScript only as
/// `RuntimeError: unreachable`. This runs automatically when the module is
/// instantiated and is idempotent, so calling it again is harmless.
#[wasm_bindgen(start)]
pub fn init_panic_hook() {
    static INSTALL: std::sync::Once = std::sync::Once::new();
    INSTALL.call_once(|| {
        std::panic::set_hook(Box::new(|info| {
            web_sys::console::error_1(&JsValue::from_str(&info.to_string()));
        }));
    });
}

/// Color utilities for WASM.
#[wasm_bindgen]
pub fn argb(a: u8, r: u8, g: u8, b: u8) -> u32 {
    Color::from_argb(a, r, g, b).0
}

/// Create an opaque packed ARGB color from 8-bit RGB components.
#[wasm_bindgen]
pub fn rgb(r: u8, g: u8, b: u8) -> u32 {
    Color::from_rgb(r, g, b).0
}

// Re-export common colors
/// Opaque black (`0xFF000000`).
#[wasm_bindgen]
pub fn color_black() -> u32 {
    0xFF00_0000
}
/// Opaque white (`0xFFFFFFFF`).
#[wasm_bindgen]
pub fn color_white() -> u32 {
    0xFFFF_FFFF
}
/// Opaque red (`0xFFFF0000`).
#[wasm_bindgen]
pub fn color_red() -> u32 {
    0xFFFF_0000
}
/// Opaque green (`0xFF00FF00`).
#[wasm_bindgen]
pub fn color_green() -> u32 {
    0xFF00_FF00
}
/// Opaque blue (`0xFF0000FF`).
#[wasm_bindgen]
pub fn color_blue() -> u32 {
    0xFF00_00FF
}
/// Fully transparent black (`0x00000000`).
#[wasm_bindgen]
pub fn color_transparent() -> u32 {
    0x0000_0000
}
