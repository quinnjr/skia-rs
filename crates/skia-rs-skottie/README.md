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
layer do not show through each other while it fades. Masks are rendered as
coverage through offscreen layers, one per mask, as upstream
`sksg::MaskEffect` does; opaque masks that only intersect and subtract are
a chain of clips instead. Mask outlines are never combined with path
boolean operations.

This needs a canvas with real offscreen layers: implement
`Canvas::save_layer` and return `true` from `Canvas::supports_layers`
(`SkiaCanvas` does). On a canvas that reports no layer support, opacity
scales each paint's alpha, a blend mode is set on each paint, and masks
become clips that approximate them (partial opacity reads as opaque,
expansion is ignored, and an Add or Difference that cannot be expressed as
a clip is merged or ignored).

### Limits

Work that a document could otherwise multiply without bound is capped per
frame; ordinary animations stay far below every cap.

| Limit | Value | Past the limit |
|-------|-------|----------------|
| Rendering work per frame | 3,000,000 work units | what no longer fits is not drawn (see below) |
| Precomp instances per frame | 10,000 | further precomps are skipped |
| Precomp nesting depth | 64 | deeper precomps are skipped |
| Path verbs resolved for shape paints per frame | 4,000,000 | further shape paints are skipped |
| Masks combined per layer | 32 | further masks are ignored |
| Polystar points | 10,000 | clamped |
| Dashes per stroke | 1,000,000 | the stroke is drawn undashed |
| Document size | 256 MiB (`Animation::MAX_JSON_BYTES`) | loading fails with `SkottieError::InvalidData` |

The work budget covers everything a frame renders, in units of roughly a
microsecond of raster time on a 500 x 500 frame, so that the slowest frame a
document can describe takes a few seconds at that size (time grows with the
frame's pixel count):

| Charged | Work units |
|---------|-----------|
| Each rendered layer and precomp instance, of any type | 15 |
| Each offscreen layer (group or layer opacity, blend mode, mask coverage; three per track matte) | 5,500 |
| Each solid, shape paint or mask, by the share of the frame it covers | 20 to 1,300 |
| Each path verb of a shape paint or mask | 1 filled, 5 stroked |
| Each 16 pixel rows crossed by a shape paint's or mask's edges (counted twice for strokes) | 1 |

When the frame cannot afford something, it is left out and cheaper things
after it may still be drawn: layers, solids and shape paints are skipped
(within a shape layer the paints at the top of the list are kept), opacity
and blend modes fall back to the per-paint behaviour described above, and a
layer with masks or a track matte is skipped rather than drawn unmasked or
unmatted. A frame of 200 layers, 50 offscreen layers and
300 paints over 30,000 verbs costs about 500,000 units.

A mask at 0% opacity still takes part: it contributes no coverage, so a
layer whose only mask is an Add at 0% is hidden and an Intersect at 0% hides
the layer, while a Subtract or Difference at 0% changes nothing.

Documents are parsed straight into the model. A document that repeats an
object key is parsed a second time through a generic JSON tree, where the
last occurrence wins; that pass needs roughly two and a half times the
memory.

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
