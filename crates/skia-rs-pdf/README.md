# skia-rs-pdf

PDF generation for [skia-rs](https://github.com/quinnjr/skia-rs), a pure Rust implementation of the Skia 2D graphics library.

## Features

- **PDF documents**: Create multi-page PDFs
- **Drawing**: Same canvas API as raster rendering
- **Text**: Font embedding and text layout
- **Images**: Embed raster images

## Usage

```rust
use skia_rs_core::{Color, Rect};
use skia_rs_paint::Paint;
use skia_rs_pdf::{PdfDocument, StandardFont};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // Create a document
    let mut doc = PdfDocument::new();

    // Begin a page (US Letter, in points) and draw through its canvas
    let mut canvas = doc.begin_page(612.0, 792.0);

    let mut paint = Paint::new();
    paint.set_color32(Color::from_rgb(41, 128, 185));
    canvas.draw_rect(&Rect::from_xywh(72.0, 72.0, 200.0, 100.0), &paint);

    canvas.use_standard_font(StandardFont::Helvetica);
    paint.set_color32(Color::BLACK);
    canvas.draw_text("Hello, PDF!", 72.0, 220.0, 24.0, &paint)?;

    // Finish the page and hand it back to the document
    let page = canvas.finish();
    doc.end_page(page);

    // Serialize and save
    std::fs::write("output.pdf", doc.to_bytes()?)?;

    Ok(())
}
```

## License

MIT OR Apache-2.0

See the [main repository](https://github.com/quinnjr/skia-rs) for more information.
