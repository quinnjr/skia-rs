# skia-rs-paint

Paint, shaders, and effects for [skia-rs](https://github.com/quinnjr/skia-rs), a pure Rust implementation of the Skia 2D graphics library.

## Features

- **Paint**: Color, style, stroke width, anti-aliasing
- **Blend modes**: All Porter-Duff and advanced blend modes
- **Shaders**: Linear, radial, sweep gradients, image shaders
- **Color filters**: Matrix, lighting, blend mode filters
- **Mask filters**: Blur, shader-based masks
- **Image filters**: Blur, drop shadow, morphology, displacement

## Usage

```rust
use std::sync::Arc;

use skia_rs_core::{Color, Color4f, Point};
use skia_rs_paint::{BlendMode, LinearGradient, Paint, Style, TileMode};

fn main() {
    // Create a paint with stroke style
    let mut paint = Paint::new();
    paint.set_color32(Color::from_rgb(255, 107, 53));
    paint.set_style(Style::Stroke);
    paint.set_stroke_width(4.0);
    paint.set_anti_alias(true);
    paint.set_blend_mode(BlendMode::SrcOver);

    // Add a gradient shader
    let gradient = LinearGradient::new(
        Point::new(0.0, 0.0),
        Point::new(100.0, 0.0),
        vec![
            Color4f::new(1.0, 0.0, 0.0, 1.0),
            Color4f::new(0.0, 0.0, 1.0, 1.0),
        ],
        None,
        TileMode::Clamp,
    );
    paint.set_shader(Some(Arc::new(gradient)));
}
```

## License

MIT OR Apache-2.0

See the [main repository](https://github.com/quinnjr/skia-rs) for more information.
