# skia-rs-gpu

GPU backends for [skia-rs](https://github.com/quinnjr/skia-rs), a pure Rust implementation of the Skia 2D graphics library.

## Features

- **wgpu backend**: Cross-platform GPU rendering (opt-in via the `wgpu-backend` feature; no backend is enabled by default)
- **Vulkan backend**: Native Vulkan support (planned)
- **OpenGL backend**: OpenGL ES 2.0+ / OpenGL 3.0+ (planned)

## Feature Flags

| Feature | Default | Description |
|---------|---------|-------------|
| `wgpu-backend` | ❌ | wgpu cross-platform backend |
| `vulkan` | ❌ | Native Vulkan backend |
| `opengl` | ❌ | OpenGL/OpenGL ES backend |

## Usage

The wgpu types below need the `wgpu-backend` feature:

```toml
[dependencies]
skia-rs-gpu = { version = "0.4", features = ["wgpu-backend"] }
```

```rust
use skia_rs_core::Color;
use skia_rs_gpu::{GpuContext, GpuSurface, GpuSurfaceProps, TextureFormat, WgpuContext};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // Create a GPU context (`WgpuContext::new` is the async equivalent)
    let context = WgpuContext::new_blocking()?;
    println!("Adapter: {}", context.adapter_info().name);

    // Create an offscreen GPU surface
    let props = GpuSurfaceProps {
        width: 800,
        height: 600,
        format: TextureFormat::Rgba8Unorm,
        sample_count: 1,
        srgb: false,
    };
    let mut surface = context.create_surface(&props)?;

    // Clear it and read the pixels back
    surface.clear(Color::from_rgb(41, 128, 185));
    let row_bytes = 800 * 4;
    let mut pixels = vec![0u8; row_bytes * 600];
    if surface.read_pixels(&mut pixels, row_bytes) {
        println!("First pixel: {:?}", &pixels[..4]);
    }

    Ok(())
}
```

## Status

⚠️ GPU backends are currently in development. The wgpu backend is functional for basic operations.

## License

MIT OR Apache-2.0

See the [main repository](https://github.com/quinnjr/skia-rs) for more information.
