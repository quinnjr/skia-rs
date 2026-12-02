# skia-rs-gpu

GPU backends for [skia-rs](https://github.com/quinnjr/skia-rs), a pure Rust implementation of the Skia 2D graphics library.

## Features

- **wgpu backend**: Cross-platform GPU rendering (opt-in via the `wgpu-backend` feature; no backend is enabled by default)
- **Vulkan backend** (`vulkan` feature, via `ash`): experimental native context; drawing goes through a wgpu executor restricted to Vulkan
- **OpenGL backend** (`opengl` feature, via `glow`): experimental native context for OpenGL ES 2.0+ / OpenGL 3.0+; drawing goes through a wgpu executor restricted to GL
- **Metal backend** (`metal` feature, macOS/iOS only): experimental native context; drawing goes through a wgpu executor restricted to Metal

## Feature Flags

| Feature | Default | Description |
|---------|---------|-------------|
| `wgpu-backend` | ❌ | wgpu cross-platform backend |
| `vulkan` | ❌ | Native Vulkan backend |
| `opengl` | ❌ | OpenGL/OpenGL ES backend |
| `metal` | ❌ | Metal backend (the dependency is only built on macOS/iOS) |
| `webgpu` | ❌ | Alias for `wgpu-backend` |

## Usage

The wgpu types below need the `wgpu-backend` feature:

```toml
[dependencies]
skia-rs-gpu = { version = "0.5", features = ["wgpu-backend"] }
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

## Behaviour notes

- **sRGB targets**: colours are sRGB-encoded everywhere in the API. On `Rgba8UnormSrgb` / `Bgra8UnormSrgb` targets `clear` linearizes its colour, and pipelines built with `paint_bridge::build_pipeline_descriptor_with_target` linearize the built-in shaders' output, so a colour reads back as the bytes it was given on either kind of target.
- **One context per executor**: `WgpuExecutor::execute` returns an error for a surface created by a different `WgpuContext`. Bind groups (and the resources in them) passed to `register_bind_group` must come from the executor's own device; wgpu offers no way to check this and panics on foreign objects.
- **Debug labels are opt-in**: `WgpuContext` creates its wgpu instance without `InstanceFlags::DEBUG` in every build profile (wgpu's own default turns it on in debug builds). With that flag wgpu names every Vulkan object, and the Vulkan loader can crash (a null dereference inside `libvulkan.so`) when one thread does so while another creates or drops a context. Set `WgpuContextOptions::debug_labels` (or `WGPU_DEBUG=1`) to get labels in tools such as RenderDoc, and then keep to one context, or do not create or drop contexts while another thread is using one.
- **Threads**: wgpu keeps one error-scope stack per device, so if several threads use the same context at once a validation error may be reported to the wrong call; serialise per context when you depend on the returned errors.
- **Round stroke caps and joins** are subdivided to the tessellator's tolerance (scaled by the view matrix), with at most 256 wedges per cap or join.
- **Distance fields**: `generate_sdf_from_mask` and `MsdfData::new` refuse fields larger than `sdf::MAX_SDF_TEXELS` (16384 x 16384).

## Status

⚠️ GPU backends are currently in development. The wgpu backend is functional for basic operations and is the only one with tests that run on a real device; the Vulkan, OpenGL and Metal backends are experimental.

## License

MIT OR Apache-2.0

See the [main repository](https://github.com/quinnjr/skia-rs) for more information.
