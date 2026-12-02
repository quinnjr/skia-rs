# Skia-RS Fuzzing

This directory contains fuzz targets for testing skia-rs with `cargo-fuzz` and libFuzzer.

## Prerequisites

1. Install the nightly Rust toolchain:
   ```bash
   rustup install nightly
   ```

2. Install cargo-fuzz:
   ```bash
   cargo install cargo-fuzz
   ```

## Available Fuzz Targets

| Target | Description |
|--------|-------------|
| `fuzz_point` | Point operations (add, sub, length, normalize, dot, cross) |
| `fuzz_rect` | Rectangle operations (contains, intersect, join, offset, inset) |
| `fuzz_matrix` | Matrix transformations (translate, scale, rotate, invert, map_point) and arbitrary 3x3 matrices including perspective |
| `fuzz_matrix44` | 4x4 matrix chains (concat, transpose, invert, map_point3) with identity/transpose/translation invariants |
| `fuzz_color` | Color operations (ARGB, Color4f, premultiply, lerp) |
| `fuzz_region` | Region boolean operations (union, intersect, difference, xor), translation, containment |
| `fuzz_path` | Path construction with arbitrary commands |
| `fuzz_path_builder` | PathBuilder shape methods (rect, oval, circle, round_rect) |
| `fuzz_path_ops` | Path boolean operations on arbitrary path pairs |
| `fuzz_svg_path` | SVG path-data (`d` attribute) parser |
| `fuzz_paint` | Paint configuration (colors, styles, stroke settings) |
| `fuzz_paint_deserialize` | `Paint::deserialize` on arbitrary bytes, plus serialize/deserialize round trip |
| `fuzz_sksl` | SkSL runtime-effect compilation, translation and a bounded interpreter sample |
| `fuzz_canvas` | Rasterization: transforms, clipping and draws with varied paints into a bounded raster surface |
| `fuzz_codec_png` | PNG decoder |
| `fuzz_codec_jpeg` | JPEG decoder |
| `fuzz_codec_gif` | GIF decoder |
| `fuzz_codec_webp` | WebP decoder |
| `fuzz_format_detect` | Image format detection from magic bytes |
| `fuzz_svg` | SVG document parser and renderer (64x64 target; rendered once without fonts and once with a default typeface, so `<text>` is laid out and drawn) |
| `fuzz_skottie` | Lottie/Bodymovin JSON loading, timeline seeking and rendering frames into a 64x64 surface |
| `fuzz_pdf_font_subset` | TrueType subsetting and PDF font dictionaries from arbitrary font bytes |
| `fuzz_typeface` | Font loading (`Typeface::from_data`), metrics, glyph outlines, shaping |

## Running Fuzz Tests

All commands below are run from the repository root (`cargo fuzz` finds the
`fuzz/` directory on its own).

Pass `-O` to `cargo fuzz run` / `build`, as CI does. By default cargo-fuzz
turns debug assertions and overflow checks on for every crate, third-party
dependencies included, and libFuzzer aborts on any panic - so arithmetic that
merely wraps inside a dependency in the release builds users run (rustybuzz's
glyph-extent subtraction, for instance) is reported as a crash of ours. With
`-O`, the `[profile.release]` tables in `fuzz/Cargo.toml` decide instead:
checks stay on for the fuzz crate and every skia-rs crate, and dependencies
are compiled as in a release build. Drop `-O` to check the dependencies too.

### Run a specific fuzz target:
```bash
cargo +nightly fuzz run -O fuzz_point
```

### Run with a time limit (e.g., 60 seconds):
```bash
cargo +nightly fuzz run -O fuzz_point -- -max_total_time=60
```

### Run with multiple jobs:
```bash
cargo +nightly fuzz run -O fuzz_point -- -jobs=4 -workers=4
```

### List all available targets:
```bash
cargo +nightly fuzz list
```

## Corpus Management

Fuzz inputs are stored in `fuzz/corpus/<target_name>/`. The targets that parse a file format (fonts, images, SVG, Lottie, SkSL, serialized paints, SVG path data) have small committed seed inputs named `seed-*`: without a valid starting point a fuzzer spends its time being rejected by the first magic-number check and never reaches the parser. New inputs are generated automatically next to them; commit those that reach interesting code so every run starts from them. CI additionally carries each target's corpus from run to run in the Actions cache.

Seed files have no file extension on purpose: `.gitattributes` routes `*.png`, `*.ttf` and similar to Git LFS, and corpus files must stay ordinary small blobs. The image seeds were produced with the workspace's own encoders, and the font seed is `crates/skia-rs-text/tests/fixtures/demo.ttf`.

### Minimize corpus:
```bash
cargo +nightly fuzz cmin -O fuzz_point
```

## Reproducing Crashes

When a crash is found, it's saved to `fuzz/artifacts/<target_name>/`. To reproduce:

```bash
cargo +nightly fuzz run -O fuzz_point fuzz/artifacts/fuzz_point/<crash_file>
```

## Coverage

To generate coverage reports:

```bash
cargo +nightly fuzz coverage -O fuzz_point
```

## Writing New Fuzz Targets

1. Create a new file in `fuzz/fuzz_targets/`:
   ```rust
   #![no_main]

   use arbitrary::Arbitrary;
   use libfuzzer_sys::fuzz_target;

   #[derive(Debug, Arbitrary)]
   struct MyInput {
       // Define structured input
   }

   fuzz_target!(|input: MyInput| {
       // Test code here
   });
   ```

2. Register the target in `fuzz/Cargo.toml` (CI fails if a file in
   `fuzz/fuzz_targets/` has no `[[bin]]` entry). If it fuzzes a skia-rs crate
   that is not yet a dependency, also give that crate a
   `[profile.release.package.<crate>]` table there so it keeps its checks:
   ```toml
   [[bin]]
   name = "fuzz_my_target"
   path = "fuzz_targets/fuzz_my_target.rs"
   test = false
   doc = false
   bench = false
   ```

3. If the target parses a structured format, commit one or two small valid
   inputs as `fuzz/corpus/fuzz_my_target/seed-*`.

4. Add a row for it to the table above and to the list in `AGENTS.md`.

## Best Practices

1. **Use `Arbitrary` derive** for structured fuzzing input
2. **Validate inputs early** - skip invalid/uninteresting inputs
3. **Limit resource usage** - cap iteration counts and sizes
4. **Assert invariants** - verify expected properties hold
5. **Don't assert on expected failures** - only assert on unexpected behavior
6. **Only assert what is true for every input** - an assertion that fires on a legitimate input (for example "the width is finite" for unbounded `f32` coordinates) stops the fuzzer within seconds and hides real bugs

## Continuous Fuzzing

`.github/workflows/fuzz.yml` runs every target in `fuzz/fuzz_targets/` daily and on pushes to `main` and `develop` (60 seconds per target by default). The target list is read from the directory, so a new target is picked up automatically. A crash, failed assertion, timeout or out-of-memory fails the job, and the offending input is uploaded as the `crashes-<target>` artifact; reproduce it locally with the command under "Reproducing Crashes".

A manual run (`workflow_dispatch`) accepts a duration (1 to 3600 seconds per target) and an optional comma-separated list of targets.
