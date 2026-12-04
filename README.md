# skia-rs

<div align="center">

[![Crates.io](https://img.shields.io/crates/v/skia-rs-safe.svg)](https://crates.io/crates/skia-rs-safe)
[![Documentation](https://docs.rs/skia-rs-safe/badge.svg)](https://docs.rs/skia-rs-safe)
[![License](https://img.shields.io/crates/l/skia-rs-safe.svg)](https://github.com/quinnjr/skia-rs#license)
[![Build Status](https://github.com/quinnjr/skia-rs/workflows/CI/badge.svg)](https://github.com/quinnjr/skia-rs/actions)
[![MSRV](https://img.shields.io/badge/MSRV-1.100-blue.svg)](https://releases.rs/docs/1.100.0/)

**A 100% Rust implementation of the Skia 2D graphics library**

[Getting Started](#getting-started) •
[Features](#features) •
[Examples](#examples) •
[Documentation](https://docs.rs/skia-rs-safe) •
[Contributing](#contributing)

</div>

---

## Overview

**skia-rs** is a pure Rust reimplementation of [Google's Skia](https://skia.org/) 2D graphics library. It aims to provide complete API compatibility with the original Skia while leveraging Rust's safety, performance, and ergonomics.

### Why skia-rs?

- **Pure Rust** — No C/C++ dependencies with the default features, easy to build and deploy
- **Memory Safe** — Leverage Rust's ownership system, no use-after-free or buffer overflows
- **Fast** — Optimized software rasterizer, competitive with native Skia
- **Portable** — Works anywhere Rust compiles: desktop, mobile, WASM
- **API Compatible** — Familiar API for Skia users, smooth migration path

## Getting Started

Add the crates you need to your `Cargo.toml`:

```toml
[dependencies]
skia-rs-core = "0.5"    # Core types: Point, Rect, Matrix, Color
skia-rs-path = "0.5"    # Path geometry and operations
skia-rs-paint = "0.5"   # Paint, shaders, filters
skia-rs-canvas = "0.5"  # Canvas and surface
```

Or depend on `skia-rs-safe`, which re-exports them as modules
(`skia_rs_safe::core`, `skia_rs_safe::path`, `skia_rs_safe::paint`,
`skia_rs_safe::canvas`, plus `codec`, `svg`, `text`, ... behind features):

```toml
[dependencies]
skia-rs-safe = "0.5"
```

### Quick Example

```rust
use skia_rs_canvas::Surface;
use skia_rs_core::{Color, Rect};
use skia_rs_paint::{Paint, Style};

fn main() {
    // Create a 800x600 RGBA surface
    let mut surface = Surface::new_raster_n32_premul(800, 600)
        .expect("Failed to create surface");

    // Get a canvas that draws into the surface
    let mut canvas = surface.canvas();

    // Clear with a dark background
    canvas.clear(Color::from_rgb(18, 18, 26));

    // Create a paint with an orange color
    let mut paint = Paint::new();
    paint.set_anti_alias(true);
    paint.set_color32(Color::from_rgb(255, 107, 53));
    paint.set_style(Style::Fill);

    // Draw a rounded rectangle
    let rect = Rect::from_xywh(100.0, 100.0, 600.0, 400.0);
    canvas.draw_round_rect(&rect, 20.0, 20.0, &paint);
}
```

Runnable examples live in [`crates/skia-rs-safe/examples/`](crates/skia-rs-safe/examples/)
and [`examples/`](examples/). From the repository root:

```bash
cargo run --example basic_drawing   # draws shapes and writes target/basic_drawing_output.png
cargo run --example animation --release
```

Examples that produce a file write it under `target/` (git-ignored); pass a
path as the first argument to write somewhere else
(`cargo run --example basic_drawing -- out.png`).

## Features

### Core Graphics
- ✅ **Geometry primitives** — Point, Rect, RRect, Matrix, Matrix44
- ✅ **Color management** — Color, Color4f, ColorSpace, ICC profiles
- ✅ **Path system** — Path construction, boolean operations, effects
- ✅ **Paint & styling** — Stroke, fill, blend modes, shaders

### Drawing Operations
- ✅ **Canvas API** — Full drawing operations with save/restore
- ✅ **Anti-aliased rendering** — High-quality edges
- ✅ **Clipping** — Rect and path-based clipping
- ✅ **Transformations** — Translate, rotate, scale, skew

### Text
- ✅ **Text shaping** — via rustybuzz
- ✅ **Font management** — TrueType/OpenType support
- ✅ **Rich text layout** — Paragraph styling, decorations

### Image Codecs
- ✅ **PNG** — Read/write support
- ✅ **JPEG** — Read/write support
- ✅ **GIF** — Read support (including animation frames)
- ✅ **WebP** — Read/write support (opt-in `codec-webp` feature; links libwebp)

### Effects
- ✅ **Shaders** — Linear, radial, sweep gradients, image shaders
- ✅ **Color filters** — Matrix, lighting, blend mode filters
- ✅ **Mask filters** — Blur, shader-based masks
- ✅ **Image filters** — Blur, drop shadow, morphology, displacement

### GPU Backends
- 🔄 **wgpu** — Cross-platform GPU rendering (in progress)
- 🔄 **Vulkan** — Experimental (`vulkan` feature; native context, drawing via a Vulkan-only wgpu executor)
- 🔄 **OpenGL** — Experimental (`opengl` feature; native context, drawing via a GL-only wgpu executor)
- 🔄 **Metal** — Experimental (`metal` feature, macOS/iOS; native context, drawing via a Metal-only wgpu executor)

## Crate Structure

```
skia-rs/
├── skia-rs-core     # Foundation: types, geometry, color
├── skia-rs-path     # Path geometry and operations
├── skia-rs-paint    # Paint, shaders, effects
├── skia-rs-canvas   # Canvas, surface, recording
├── skia-rs-text     # Text layout and rendering
├── skia-rs-codec    # Image encoding/decoding
├── skia-rs-gpu      # GPU backends
├── skia-rs-svg      # SVG parsing, rendering and export
├── skia-rs-pdf      # PDF generation
├── skia-rs-ffi      # C FFI bindings
└── skia-rs-safe     # High-level unified API
```

## Feature Flags

The `skia-rs-safe` crate supports feature flags:

| Feature | Default | Description |
|---------|---------|-------------|
| `codec` | ✅ | Image codecs: PNG and JPEG read/write, GIF read |
| `codec-webp` | ❌ | WebP read/write (links the libwebp C library) |
| `svg`   | ✅ | SVG parsing, rendering and export |
| `text`  | ❌ | Fonts, shaping and text layout |
| `pdf`   | ❌ | PDF document generation |
| `gpu`   | ❌ | GPU support types only; no backend is enabled |
| `wgpu-backend` | ❌ | The wgpu backend (implies `gpu`) |

```toml
# Defaults plus WebP, PDF and the wgpu backend
skia-rs-safe = { version = "0.5", features = ["codec-webp", "pdf", "wgpu-backend"] }

# Minimal (no codecs or extras)
skia-rs-safe = { version = "0.5", default-features = false }
```

## Performance

skia-rs includes a Criterion benchmark suite covering core types, paths,
paint, rasterization, codecs and text. See [BENCHMARK.md](BENCHMARK.md) for
recorded results and how to reproduce them, or run the suite locally:

```bash
cargo bench -p skia-rs-bench
```

## Examples

### Drawing Shapes

```rust
use skia_rs_canvas::Surface;
use skia_rs_core::{Color, Point};
use skia_rs_paint::{Paint, Style};
use skia_rs_path::PathBuilder;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // `new_raster_n32_premul` returns an `Option`
    let mut surface =
        Surface::new_raster_n32_premul(400, 400).ok_or("failed to create surface")?;
    let mut canvas = surface.canvas();
    canvas.clear(Color::WHITE);

    // Draw a circle
    let mut paint = Paint::new();
    paint.set_color32(Color::from_rgb(66, 133, 244));
    paint.set_anti_alias(true);
    canvas.draw_circle(Point::new(200.0, 200.0), 80.0, &paint);

    // Draw a custom path
    let mut builder = PathBuilder::new();
    builder
        .move_to(100.0, 300.0)
        .quad_to(200.0, 250.0, 300.0, 300.0);
    let path = builder.build();

    paint.set_color32(Color::from_rgb(234, 67, 53));
    paint.set_style(Style::Stroke);
    paint.set_stroke_width(4.0);
    canvas.draw_path(&path, &paint);

    Ok(())
}
```

`Paint::set_color` takes a floating-point `Color4f`; use `set_color32` for a
packed 8-bit `Color`.

### Gradients

```rust
use std::sync::Arc;

use skia_rs_canvas::Surface;
use skia_rs_core::{Color4f, Point, Rect};
use skia_rs_paint::{LinearGradient, Paint, TileMode};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut surface =
        Surface::new_raster_n32_premul(400, 200).ok_or("failed to create surface")?;
    let mut canvas = surface.canvas();

    let gradient = LinearGradient::new(
        Point::new(0.0, 0.0),
        Point::new(400.0, 0.0),
        vec![
            Color4f::new(1.0, 0.0, 0.0, 1.0),
            Color4f::new(0.0, 0.0, 1.0, 1.0),
        ],
        None,
        TileMode::Clamp,
    );

    let mut paint = Paint::new();
    paint.set_shader(Some(Arc::new(gradient)));
    canvas.draw_rect(&Rect::from_xywh(0.0, 0.0, 400.0, 200.0), &paint);

    Ok(())
}
```

### Image I/O

Decoding and encoding live in `skia-rs-codec`:

```rust
use skia_rs_canvas::Surface;
use skia_rs_codec::{Image, ImageDecoder, ImageEncoder, ImageInfo, PngDecoder, PngEncoder};
use skia_rs_core::{AlphaType, Color, ColorType};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // Load an image
    let bytes = std::fs::read("input.png")?;
    let image = PngDecoder::new().decode_bytes(&bytes)?;
    println!("loaded {}x{}", image.width(), image.height());

    // Render something
    let mut surface =
        Surface::new_raster_n32_premul(256, 256).ok_or("failed to create surface")?;
    {
        let mut canvas = surface.canvas();
        canvas.clear(Color::WHITE);
    }

    // Save the surface as a PNG
    let info = ImageInfo::new(
        surface.width(),
        surface.height(),
        ColorType::Rgba8888,
        AlphaType::Premul,
    );
    let row_bytes = usize::try_from(surface.width())? * 4;
    let snapshot = Image::from_raster_data(&info, surface.pixels(), row_bytes)
        .ok_or("surface pixels do not match its dimensions")?;
    std::fs::write("output.png", PngEncoder::new().encode_bytes(&snapshot)?)?;

    Ok(())
}
```

To draw a decoded image onto a canvas, enable the `codec` feature of
`skia-rs-canvas` and call `canvas.draw_image(&image, 0.0, 0.0, None)`.

## C FFI

skia-rs provides C bindings for use from other languages:

```c
#include <stdbool.h>
#include "skia_rs.h"

int main(void) {
    /* Check the ABI before any other sk_* call. */
    if (!sk_init(SK_ABI_VERSION_MAJOR, SK_ABI_VERSION_MINOR)) {
        return 1;
    }

    /* 800x600 premultiplied RGBA surface. */
    sk_surface_t *surface = sk_surface_new_raster(800, 600);
    sk_paint_t *paint = sk_paint_new();
    if (!surface || !paint) {
        sk_paint_unref(paint);
        sk_surface_unref(surface);
        return 1;
    }

    sk_paint_set_color(paint, 0xFFFF6B35);
    sk_paint_set_antialias(paint, true);

    /* Draw through a canvas borrowed from the surface. */
    struct sk_canvas_t *canvas = sk_surface_lock_canvas(surface);
    if (canvas) {
        sk_rect_t rect = { 100.0f, 100.0f, 700.0f, 500.0f };
        sk_canvas_draw_rect(canvas, &rect, paint);
        sk_canvas_release(canvas);
    }

    /* Objects are reference counted; unref accepts NULL. */
    sk_paint_unref(paint);
    sk_surface_unref(surface);
    return 0;
}
```

The header is [`crates/skia-rs-ffi/include/skia_rs.h`](crates/skia-rs-ffi/include/skia_rs.h)
(a copy is kept at `include/skia-rs.h`). Build the library and compile
against it:

```bash
cargo build -p skia-rs-ffi --release
cc -I crates/skia-rs-ffi/include example.c -L target/release -lskia_rs_ffi -lm -lpthread -ldl -o example
# The shared library is not on the default search path:
LD_LIBRARY_PATH=target/release ./example
```

A complete program is in
[`crates/skia-rs-ffi/examples/draw_rect.c`](crates/skia-rs-ffi/examples/draw_rect.c).

## Contributing

We welcome contributions! Please see [CONTRIBUTING.md](CONTRIBUTING.md) for guidelines.

### Development

```bash
# Clone the repository (test fixtures are stored in Git LFS)
git lfs install
git clone https://github.com/quinnjr/skia-rs.git
cd skia-rs

# Build all crates
cargo build --workspace

# Run tests
cargo test --workspace

# Run benchmarks
cargo bench -p skia-rs-bench

# Run fuzzing (requires nightly and cargo-fuzz; see fuzz/README.md for `-O`)
cargo +nightly fuzz run -O fuzz_path
```

## Roadmap

See [TODO.md](TODO.md) for the complete development roadmap.

**Available** (current release line: 0.5):
- Core types and geometry ✅
- Path system with boolean operations ✅
- Full paint/shader/filter stack ✅
- Software rasterizer with AA ✅
- Text shaping ✅
- Image codecs (PNG, JPEG, WebP read/write; GIF read) ✅
- C FFI bindings ✅
- SVG parsing, rendering and export (`export_svg`) ✅

**Planned**:
- GPU-backed `Canvas` (the wgpu backend executes command buffers today; `Canvas` itself rasterizes on the CPU)
- Performance optimizations
- Extended font support

## License

Licensed under either of:

- [Apache License, Version 2.0](LICENSE-APACHE)
- [MIT License](LICENSE-MIT)

at your option.

## Acknowledgments

- [Google Skia](https://skia.org/) — The original inspiration
- [rustybuzz](https://github.com/RazrFalcon/rustybuzz) — Text shaping
- [wgpu](https://github.com/gfx-rs/wgpu) — Cross-platform GPU abstraction

---

<div align="center">
Made with 🦀 by <a href="https://github.com/quinnjr">Joseph R. Quinn</a>
</div>
