# skia-rs-svg

SVG parsing and rendering for [skia-rs](https://github.com/quinnjr/skia-rs), a pure Rust implementation of the Skia 2D graphics library.

## Features

- **SVG DOM**: Parse SVG documents
- **Elements**: rect, circle, ellipse, path, line, polyline, polygon
- **Attributes**: fill, stroke, transform, opacity
- **Rendering**: Render SVG to canvas

## Usage

```rust
use skia_rs_canvas::Surface;
use skia_rs_svg::{parse_svg, render_svg_to_surface};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // Parse an SVG document
    let source = std::fs::read_to_string("icon.svg")?;
    let dom = parse_svg(&source)?;

    // Get the view box
    let view_box = dom.get_view_box();
    println!("View box: {}x{}", view_box.width(), view_box.height());

    // Render it, scaled to fit, into a raster surface
    let mut surface =
        Surface::new_raster_n32_premul(256, 256).ok_or("failed to create surface")?;
    render_svg_to_surface(&dom, &mut surface);

    Ok(())
}
```

## License

MIT OR Apache-2.0

See the [main repository](https://github.com/quinnjr/skia-rs) for more information.
