# skia-rs-skottie

Lottie animation support for skia-rs, providing a Rust implementation of Skia's Skottie library.

## Features

- **JSON Parsing**: Full Lottie JSON format support
- **Animation Playback**: Timeline-based animation with frame interpolation
- **Shape Layers**: Paths, fills, strokes, gradients
- **Transform Animations**: Position, scale, rotation, opacity
- **Masks & Mattes**: Alpha masks, track mattes
- **Expressions**: Subset of Lottie expressions

## Usage

```rust
use skia_rs_canvas::Surface;
use skia_rs_skottie::render::SkiaCanvas;
use skia_rs_skottie::{Animation, RenderContext};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // Load from a JSON string
    let json = std::fs::read_to_string("animation.json")?;
    let mut animation = Animation::from_json(&json)?;

    // Get animation properties
    println!("Duration: {} seconds", animation.duration());
    println!("Frame rate: {} fps", animation.fps());
    println!("Size: {}x{}", animation.width(), animation.height());

    // Rendering goes through a `RenderContext` wrapping a canvas
    let mut surface =
        Surface::new_raster_n32_premul(512, 512).ok_or("failed to create surface")?;
    let mut canvas = surface.canvas();
    let mut adapter = SkiaCanvas::new(&mut canvas);
    let mut ctx = RenderContext::new(&mut adapter);

    // Seek to normalized time (0.0 - 1.0) and render the current frame
    animation.seek(0.5);
    animation.render(&mut ctx);

    // Or render a specific frame directly
    animation.render_frame(&mut ctx, 12.0);

    Ok(())
}
```

## Supported Features

### Layers
- Shape layers
- Solid layers
- Image layers (references)
- Precomposition layers
- Null layers

### Shapes
- Rectangle
- Ellipse
- Path
- Polystar
- Fill
- Stroke
- Gradient fill/stroke
- Group
- Trim paths

### Transforms
- Position
- Anchor point
- Scale
- Rotation
- Opacity
- Skew

### Effects
- Masks (Add, Subtract, Intersect, Difference), with mask opacity and
  expansion
- Track mattes (Alpha, Alpha Inverted, Luma, Luma Inverted)
- Layer blend modes (`bm` 0-16: normal, multiply, screen, overlay, darken,
  lighten, color dodge, color burn, hard light, soft light, difference,
  exclusion, hue, saturation, color, luminosity, add)

### Compositing

Layer opacity, group opacity and layer blend modes apply to the layer's or
group's *composited* content: when it is more than one draw (or a precomp)
it is rendered into an offscreen layer first, so overlapping shapes of one
layer do not show through each other while it fades. Masks with partial
opacity or an expansion are rendered as coverage through offscreen layers;
fully opaque masks are a clip path.

This needs a canvas with real offscreen layers: implement
`Canvas::save_layer` and return `true` from `Canvas::supports_layers`
(`SkiaCanvas` does). On a canvas that reports no layer support, opacity
scales each paint's alpha, a blend mode is set on each paint, and mask
opacity and expansion are ignored.

### Limits

Work that a document could otherwise multiply without bound is capped per
frame; ordinary animations stay far below every cap.

| Limit | Value | Past the limit |
|-------|-------|----------------|
| Precomp instances per frame | 10,000 | further precomps are skipped |
| Precomp nesting depth | 64 | deeper precomps are skipped |
| Path verbs painted by shape layers per frame | 4,000,000 | further shape paints are skipped |
| Offscreen layers for opacity, blend modes and mask coverage per frame | 2,000 | per-paint fallback (see above) |
| Masks combined per layer | 32 | further masks are ignored |
| Polystar points | 10,000 | clamped |
| Dashes per stroke | 1,000,000 | the stroke is drawn undashed |

## Unsupported

These are parsed (so documents using them load) but not rendered, or
rendered without the feature:

- Text layers and image layers (no glyph or image drawing)
- Merge paths (`mm`), repeaters (`rp`), round corners (`rd`) and other shape
  modifiers (offset path, pucker/bloat, twist, zig-zag)
- Layer effects (`ef`) and layer styles
- Expressions: `expression` evaluates a subset on its own, but expressions
  embedded in a document are not applied during playback
- The "hard mix" layer blend mode (`bm` 17), and blend modes on shape items
- Mask modes Lighten and Darken, and mask feather
- 3D layers and cameras (`ddd` layers use their 2D transform)
- Time stretch (`sr`) and time remap (`tm`) on anything but precomp layers
- Audio, video and camera/light layers

## License

MIT OR Apache-2.0
