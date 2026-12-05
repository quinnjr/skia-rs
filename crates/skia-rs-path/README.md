# skia-rs-path

Path geometry and operations for [skia-rs](https://github.com/quinnjr/skia-rs), a pure Rust implementation of the Skia 2D graphics library.

## Features

- **Path construction**: `Path`, `PathBuilder` with fluent API
- **Path operations**: Boolean union, intersect, difference, xor
- **Path effects**: Dash, corner, discrete, trim effects
- **SVG parsing**: Parse SVG path data strings
- **Path measurement**: Length, position along path

## Usage

```rust
use skia_rs_core::Rect;
use skia_rs_path::{PathBuilder, PathOp, op, parse_svg_path};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // Build a path. The builder methods chain; `build` consumes the builder.
    let mut builder = PathBuilder::new();
    builder
        .move_to(0.0, 0.0)
        .line_to(100.0, 0.0)
        .quad_to(150.0, 50.0, 100.0, 100.0)
        .close();
    let path = builder.build();
    println!("bounds: {:?}", path.bounds());

    // Parse SVG path data
    let arc = parse_svg_path("M 10,30 A 20,20 0 0 1 50,30 L 30,60 Z")?;

    // Boolean operations return `None` when the result cannot be computed
    let mut builder = PathBuilder::new();
    builder.add_rect(&Rect::from_xywh(20.0, 20.0, 60.0, 60.0));
    let square = builder.build();
    if let Some(union) = op(&arc, &square, PathOp::Union) {
        println!("union bounds: {:?}", union.bounds());
    }

    Ok(())
}
```

## License

MIT OR Apache-2.0

See the [main repository](https://github.com/quinnjr/skia-rs) for more information.
