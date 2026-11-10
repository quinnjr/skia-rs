# Conformance Image Generation

`examples/conformance_gen.rs` renders a fixed set of drawing test cases with
the software (raster) backend and writes each one as a PNG. The images are
meant to be diffed between two builds, for example before and after a change
to the rasterizer.

> **Scope.** The generator only drives the raster backend. It does not render
> through wgpu, Vulkan, OpenGL or Metal, there are no committed reference
> images, and no CI job compares its output. Treat it as a local regression
> aid, not as a cross-backend conformance suite.

## Generating Images

Run from the repository root:

```bash
cargo run --example conformance_gen -- --output-dir conformance_output
```

`--output-dir` is optional and defaults to `conformance_output/`. One file is
written per test case, named `<test_case>.png` (200x200, RGBA).

## Comparing Two Builds

Generate the images once per build into different directories, then compare
them, for example with ImageMagick:

```bash
# On the baseline commit
cargo run --example conformance_gen -- --output-dir /tmp/conformance_before

# On the commit under test
cargo run --example conformance_gen -- --output-dir /tmp/conformance_after

# RMSE per test case (0 means identical)
for img in /tmp/conformance_before/*.png; do
  name=$(basename "$img")
  printf '%s: ' "$name"
  compare -metric RMSE "$img" "/tmp/conformance_after/$name" null: 2>&1 || true
  echo
done
```

The same build renders the same pixels every time, so any non-zero difference
comes from the code change. As a rough guide for judging a difference:

| Kind of change | Expected RMSE |
|----------------|---------------|
| None intended (refactor) | 0 |
| Anti-aliasing / coverage tweak | small, confined to edges |
| Anything larger | inspect the images |

## Test Cases

### Basic Shapes
- `solid_rect` - Filled rectangle
- `stroked_rect` - Stroked rectangle
- `circle_fill` - Filled circle
- `circle_stroke` - Stroked circle
- `oval` - Filled oval/ellipse

### Lines
- `lines` - Multiple colored lines

### Paths
- `path_triangle` - Simple triangle path
- `path_star` - Star shape
- `path_bezier` - Cubic bezier curve
- `nested_paths` - Rectangle with hole (even-odd fill)
- `rounded_rect` - Rounded rectangle

### Compositing
- `overlapping_shapes` - Overlapping shapes
- `alpha_blending` - Semi-transparent shapes
- `antialiased_shapes` - Anti-aliased rendering

### Stroke Properties
- `stroke_widths` - Various stroke widths

## Adding New Test Cases

1. Add a new drawing function in `examples/conformance_gen.rs`
2. Add it to the list returned by `test_cases()`
3. Add it to the list above

## Related

- `crates/skia-rs-bench/src/dm.rs` has a DM-style runner with a `PngSink`
  (writes PNGs) and a `ComparisonSink` (fails a test whose output is missing
  from, or differs from, a directory of reference PNGs). Its own tests run as
  part of `cargo test -p skia-rs-bench`.
- `tests/conformance/` holds test-case definitions for a planned comparison
  against the original Skia library; see its README for the current status.
