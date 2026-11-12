# skia-rs-text

Text layout and rendering for [skia-rs](https://github.com/quinnjr/skia-rs), a pure Rust implementation of the Skia 2D graphics library.

## Features

- **Typeface**: Font face abstraction
- **Font**: Font with size and style properties
- **Text shaping**: via rustybuzz integration
- **TextBlob**: Positioned glyph runs
- **Paragraph**: Rich text layout with styling
- **Font manager**: Font enumeration and matching

## Usage

```rust
use std::sync::Arc;

use skia_rs_core::Point;
use skia_rs_text::{Font, TextBlobBuilder, Typeface};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // Load a font
    let data = std::fs::read("font.ttf")?;
    let typeface = Typeface::from_data(data).ok_or("not a usable font")?;
    let font = Font::new(Arc::new(typeface), 24.0);

    // Map text to glyphs and measure it
    let glyphs = font.text_to_glyphs("Hello, world!");
    let width = font.measure_text("Hello, world!");
    println!("{} glyphs, {width} px wide", glyphs.len());

    // Build a text blob
    let mut builder = TextBlobBuilder::new();
    builder.add_text("Hello, world!", &font, Point::new(0.0, 0.0));
    let blob = builder.build().ok_or("the blob is empty")?;
    println!("blob bounds: {:?}", blob.bounds());

    Ok(())
}
```

To draw text, enable the `text` feature of `skia-rs-canvas` and call
`canvas.draw_text_blob(&blob, 100.0, 100.0, &paint)` or
`canvas.draw_string("Hello, world!", 100.0, 100.0, &font, &paint)`.

## License

MIT OR Apache-2.0

See the [main repository](https://github.com/quinnjr/skia-rs) for more information.
