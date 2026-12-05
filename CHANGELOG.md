# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [0.6.0] - 2026-12-05

### Added

- **core**: `ColorType::is_alpha_only` (Skia's `SkColorTypeIsAlphaOnly`).
- `skia-rs-svg`: `<mask>` (luminance and `mask-type="alpha"`), `<pattern>`
  fills and strokes, `<filter>` with `feGaussianBlur`, `feOffset` and
  `feDropShadow`, nested `<svg>` viewports, and `<symbol>` instantiated by
  `<use>`.
- `skia-rs-paint`: `RuntimeEffect::uniform_layout`, `RuntimeEffect::pack_uniforms`,
  `UniformLayout` and `TargetUniform`: the layout of the WGSL / SPIR-V / MSL
  `Uniforms` struct and the uniform data repacked into it.
- `skia-rs-svg`: `SvgFontProvider`, `SvgFontQuery`, `SvgRenderOptions` and
  `render_svg_with_options`, so an embedder can supply the typefaces
  `<text>` is drawn with.
- `skia-rs-paint`: a `spirv` feature for `RuntimeEffect::compile_to_spirv`.
- `skia-rs-text`: `shaping` and `system-fonts` features (both on by default)
  for the `rustybuzz` and `fontdb` dependencies. Without `shaping`,
  `Shaper` maps each character to its glyph.
- `skia-rs-codec`: `jpeg-decode` and `jpeg-encode` features; `jpeg` enables
  both.
- `skia-rs-text`: `Typeface::from_data_with_index` and
  `Typeface::face_index`, for a face other than the first in a font
  collection (`.ttc`/`.otc`).
- `skia-rs-text`: `Typeface::from_shared_data` and `FontBytes`, for a
  typeface that reads font data shared with its supplier (a memory map, an
  embedder's font cache) instead of a copy.
- `skia-rs-canvas`: `Surface::into_pixels`, which returns the pixel buffer
  without copying it.

### Changed

- `skia-rs-svg`: `MAX_RENDER_DASHES` is deprecated and unused; see
  `MAX_DASH_COUNT`. Dash patterns are no longer refused for being fine
  relative to the shape's extent, only for exceeding `MAX_DASH_COUNT`.

- `skia-rs-paint`: `RuntimeEffect::compile_to` for GLSL and MSL emits the
  effect's `main` as `sk_main` (and calls it so): both targets reserve
  `main`, so the output never compiled on its target. The host's stage
  entry point calls `sk_main`. WGSL is unchanged.
- `skia-rs-paint`: `RuntimeEffect::compile_to` for GLSL and MSL emits every
  user name the host never sees (locals, parameters, top-level constants,
  functions other than `main`) as `sk_u_<name>` (`sk_v_<rest>` for
  `_<rest>`), so it can no longer collide with a keyword, type or library
  function of the target, nor with a function the generated code calls
  (`atan`, `fabs`, `sign`, `rsqrt`, `atan2`, `all`, `any`,
  `discard_fragment`). Names that were refused there (`device`, `matrix`,
  `sample`, `uvec2`, `gl_x`, ...) are accepted for these; only `sk_` names,
  names with `__` and (GLSL) names too long once prefixed are refused.
  Uniforms keep their names and the target's rules.
- The minimum supported Rust version is now 1.100 (was 1.94), and CI's
  pinned lint toolchain is 1.100.1. This is a minor-version change under
  `VERSIONING.md`.
- `skia-rs-text`: `ColorGlyphLayer::clip_box` is replaced by `clip_boxes`
  (every active `ClipList` box as a `ColorClipBox` with its transform), and
  `ColorGlyphLayer` gains `groups` (the `PaintComposite` groups the layer is
  drawn into, as `ColorLayerGroup`s).
- `skia-rs-skottie`: when the frame cannot afford the offscreen layers a
  layer's masks take as coverage, the layer is drawn through an
  approximating chain of clips, and skipped only when it cannot afford even
  that. On a canvas without offscreen layers (`Canvas::supports_layers` is
  `false`) translucent or expanded masks, and opaque masks too large to
  combine within their bound, are approximated by clips the same way: an
  Add merges its outline into the region while that is a single outline,
  and an Add or Difference that cannot be expressed as a clip is ignored.
- **Breaking**: `skia-rs-paint` no longer depends on `naga` by default.
  `RuntimeEffect::compile_to_spirv` (and `ShaderTarget::SpirV`) returns an
  error unless the new `spirv` feature is on; `skia-rs-gpu` turns it on.
- **Breaking**: `parse_svg` sizes a document as browsers size an SVG image.
  `SvgDom::width`/`height` come from an absolute `width`/`height`, else the
  `viewBox` (keeping its aspect ratio when one dimension is given), else
  300×150. They were 100 when missing, and a percentage was read as a
  fraction of a pixel.
- `skia-rs-svg`: elements without a typed node (`SvgNodeKind::Unknown`) keep
  all their attributes, and the content of `<mask>`, `<pattern>`,
  `<filter>`, `<symbol>`, `<marker>`, `<title>`, `<desc>`, `<metadata>` and
  `<script>` is no longer drawn where the element appears.
- `skia-rs-svg`: `font-weight="bold"` is read as 700.
- `skia-rs-svg`: an explicit `width="0"` or `height="0"` gives a zero
  natural size instead of being treated as missing, and a size derived from
  an extreme `viewBox` ratio is never infinite.
- `skia-rs-svg`: a mask or pattern used inside its own content is a
  reference cycle, and the element using it is not drawn. Rendering one
  document does at most `SvgRenderOptions::max_pixel_work` pixels of work
  (by default 2^28: each shape's bounds within the clip, each decoded image
  and pattern tile, and the layers and filter passes inside mask and pattern
  content) and skips what no longer fits. `SvgRenderOptions::deadline` stops
  rendering at a given time; set it when rendering untrusted documents. A
  `<filter>` with more than 16 primitives is ignored, and an `<image>` drawn
  many times through `<use>` is decoded once. An `<image>` is only decoded
  when its header declares at most 2^25 pixels, and one document's images
  may decode to 2^26 pixels in all. Layers nested
  inside one another may together cost a quarter of the pixel work, or
  eight times the canvas if that is more; a translucent group past that is
  not drawn. An element with `opacity="0"` is skipped. The deadline is
  checked as elements start, so the layers still open when it passes can
  take a further time that grows with the canvas (about 1.5 s for a release
  build at 5000x5000). Separately, each draw is charged an estimated
  rasterising cost against `SvgRenderOptions::draw_cost_budget` (by default
  `MAX_RENDER_DRAW_COST`); once that is spent the render stops.
  `render_svg_with_options` and `render_svg_to_surface_with_options` return
  an `SvgRenderOutcome` whose `budget_exceeded` reports any of these limits
  being hit. `SvgRenderOptions` now borrows its font provider and is no
  longer `Copy`.
- `skia-rs-svg`: a stylesheet keeps at most 10,000 rules, a selector with
  more than 32 parts is ignored, and applying a stylesheet stops after 20
  million selector-matching steps.
- `skia-rs-svg`: `parse_svg` rejects documents whose elements nest more
  than 256 deep, and rendering stops following references past 320 nested
  nodes, eight nested masks or pattern tiles, or one million rendered
  nodes.
- **Breaking**: `skia-rs-canvas`'s `text` feature and `skia-rs-svg` no
  longer turn on text shaping or `fontdb`, and `skia-rs-svg` no longer pulls
  in the JPEG encoder. Depend on `skia-rs-text` or `skia-rs-codec` with the
  features you need (the `skia-rs` and `skia-rs-safe` crates still enable
  them).
- Dependencies: `roxmltree` 0.21, `png` 0.18, `gif` 0.14, `ttf-parser` 0.25,
  `rustybuzz` 0.20 and `fontdb` 0.23.
- The workspace `[profile.release]` no longer sets `panic = "abort"`:
  `skia-rs-ffi` and the Node/Python bindings rely on unwinding to turn a
  Rust panic into an error at the language boundary instead of killing the
  host process. This affects builds of this workspace (the released C
  library archives and the binding modules), not crates used as
  dependencies.
- The examples write their output under `target/` by default (a path given
  as the first argument overrides it) instead of into the repository root.
  The repository-root examples are attached to `skia-rs-bench`
  (`cargo run --example animation`, `--example basic_drawing_crates`); the
  duplicate root `conformance_gen` is gone in favour of
  `cargo run -p skia-rs-safe --example conformance_gen`.
- CI: an `all-features` job lints and tests every optional feature, a
  `wasm` job checks and lints `skia-rs-safe` for `wasm32-unknown-unknown`,
  rustfmt and clippy run on a pinned toolchain, the MSRV job is blocking and
  uses `--locked`, the dependency audit moved to its own scheduled workflow,
  and the placeholder `conformance.yml` workflow was removed (the
  `Conformance` jobs in `ci.yml` remain).
- Fuzzing: 23 targets with committed seed corpora, built with
  `cargo fuzz run -O` so that debug assertions and overflow checks apply to
  the skia-rs crates only.
- CI: the `test` job also tests `skia-rs-ffi`, `skia-rs-safe`, `skia-rs`
  and the Python and Node bindings each on their own, so a missing
  dependency feature is not hidden by workspace feature unification. The
  GPU legs of the `Conformance` job are named for what they do (build the
  backend and run the raster conformance test); the unused
  `SKIA_RS_BACKEND` variable was removed. The Node binding's `test.js` now
  runs in CI (Linux).

### Fixed

- **codec**: an 8-bit BMP whose `biClrUsed` exceeds 256 reads a 256-color
  palette, as Skia does, instead of rejecting a valid file (or, on 32-bit
  targets such as wasm32, overflowing the palette size and panicking).

- **paint**, **canvas**: an alpha-only image shader takes the paint's color
  wherever it is nested in the paint's shader (blend, compose and
  local-matrix shaders, runtime-effect children), as in Skia; nested ones
  drew black. `ImageShader::sample` now colors alpha-only images with the
  paint color in context, set per draw through the new
  `shader::enter_paint_color` (black when none is set).
- **canvas**: an alpha-only image drawn with a paint whose shader is itself
  an alpha-only image shader takes the paint color again (it drew black
  since the paint shader started coloring alpha-only images).

- **canvas**: an alpha-only image drawn with a paint that has a shader
  (`draw_image`, `draw_image_rect`, nine-patch, lattice and mask-filter
  draws) takes the shader's color scaled by the image alpha, as Skia's
  `SkMakeBitmapShaderForPaint` does, instead of ignoring the shader;
  `draw_atlas` ignores the paint's shader, as Skia does.
- **canvas**: a paint whose shader is an image shader over an alpha-only
  image (`Alpha8`, `A16Unorm`, `A16Float`) fills with the paint's color
  scaled by the image alpha, as Skia's `SkImageShader` does, instead of
  black.
- **canvas**: `draw_image`/`draw_image_rect` (and the nine-patch, lattice
  and atlas draws built on them) color an alpha-only image (`Alpha8`,
  `A16Unorm`, `A16Float`) with the paint's color, as Skia does, instead
  of drawing it black, and draw images of every color type: `RgbaF16`,
  `Rgb565`, `Srgba8888` (so `Srgba8888` surface snapshots), `Rgb888x`
  and the rest used to draw nothing.
- **codec**: `Image::read_pixel` decodes every color type instead of
  returning `None` for all but `Rgba8888`, `Bgra8888`, `Alpha8` and
  `Gray8`.
- **paint**: image shaders sample every color type instead of reading
  transparent for all but the 8-bit RGB(A), `Alpha8` and `Gray8` ones.
- **core**: `convert_pixels` loads every source color type (to `Rgba8888`,
  `Bgra8888` and the float formats) instead of failing with
  `UnsupportedColorType`; `Srgba8888` bytes convert unchanged.
- **core**: converting `RgbaF16Norm` to `RgbaF16Norm` with an alpha
  change clamps to [0, 1] too, as the conversions from other formats do.

- **paint**: WGSL output renames a user function or constant named like a
  word WGSL or naga reserves (`handle`, `sampler`, `filter`, ...) or like
  a child's `<child>_eval` to `_skm_<name>` instead of refusing the
  effect; uniforms, which the host binds by name, are still refused.
- **core**: float conversions into `RgbaF16Norm` clamp to [0, 1] (NaN to
  0), as Skia's SkConvertPixels does for normalized destinations.

- **svg**: a filter over a whole page (a drop shadow on an A4 page at
  300 dpi, a wide blur over a 4K frame) is drawn again: its layer counted
  every pass of the filter against the layers open at once, which on a
  canvas over 8.4 megapixels refused any page-size drop shadow. A filter
  layer may now take the layers open at once eight canvases past their
  cap. Its passes still count there, since they run as the layer closes:
  the filtering that can run after `SvgRenderOptions::deadline` stays
  bounded (about a second on a 1000 x 1000 canvas) instead of up to the
  whole remaining pixel work.
- **svg**: what a page-size filter holds is drawn again: a translucent
  group, a translucent shape with both a fill and a stroke, a mask or a
  nested filter inside a drop shadow on an A4 page at 300 dpi or a
  4096 x 4096 canvas was refused, since only filter layers had an
  allowance past the cap on the layers open at once. The layers open at
  once are now bounded, whatever their kind, by two caps: the memory they
  hold (eight canvases, or a quarter of the pixel work) and the work they
  leave for when they close (that plus twelve canvases), which is what can
  run after `SvgRenderOptions::deadline` (still about a second on a
  1000 x 1000 canvas).
- **svg**: inside a filter layer that extends past the canvas (an offset
  or blur over a huge filter region reads up to 3 x 3 canvases), mask and
  group-opacity layers and the shapes drawn there are charged the area the
  canvas really allocates and draws, not just their part on the canvas:
  ten nested masks in such a filter held 18 M pixels each while charged
  2 M, ran 6.6 s (20 s three times over) uncut and 3-5 s past the
  deadline; they are now refused within a second.
- **svg**: filling a path with many edges crossing one another (a zigzag of
  a million random legs) is charged for the sorting the rasterizer does
  on every scanline, up to about twice as much per crossing, instead of
  rendering for up to 1.6 times its draw-cost budget.
- **paint**: WGSL output never uses a name naga (wgpu's WGSL compiler)
  reserves: such locals are renamed and such uniforms, functions and
  constants are refused, so `compile_to_spirv` and wgpu accept every WGSL
  `compile_to` returns (`f32`, `array`, `bitcast`, `texture_2d`, ...).

- **core**: `convert_pixels` from a float format (`RgbaF16`, `RgbaF16Norm`,
  `RgbaF32`) now premultiplies or unpremultiplies in f32 before quantizing,
  as `SkConvertPixels` does, so low-alpha colours survive the conversion to
  8888 (a premul F16 pixel with straight colour 0.5 and alpha 1.4/255 gave
  255, now 128). Conversions to F16 with an alpha change also round once.
- **pdf**: The PDF/A validator no longer reports `FontMissingCmap` for
  level B (A-1b, A-2b, A-3b); a `ToUnicode` CMap is required only for
  levels A and U.
- **paint**: WGSL output refuses a user function or constant named like a
  child's `<child>_eval` and renames such locals and parameters, so they
  cannot collide with the function the host defines; and WGSL accepts
  uniforms named like predeclared functions (`length`, `step`, ...),
  which are fields of `Uniforms` and never hide them, as GLSL and MSL do.
- **svg**: each draw's fixed draw cost no longer grows with the canvas
  height (the rasterizer's set-up does not), and a filled path point costs
  8 units instead of 24, as measured: a dense A4 page at 300 dpi (400 000
  small glyphs, or 300 000 small shapes), which renders in under a second,
  is no longer cut short by the default budget.

- **svg**: a filtered element's layer is charged the area the canvas
  actually allocates and blurs for it (the clipped filter region plus what
  the filter reads around it, up to nine times the canvas) instead of the
  clipped region alone, so a huge blur over a huge filter region can no
  longer run nine times past the draw-cost budget.

- **svg**: a gradient's shader is built once per gradient (and object
  bounding box) instead of on every draw, and building it is charged to the
  draw-cost budget per stop, so a gradient with hundreds of thousands of
  stops filled many times no longer renders for seconds uncharged.

- **svg**: a dashed text stroke is dashed and charged glyph by glyph from
  the glyph outlines, like Skia: its dashes count against the draw-cost
  budget, a glyph that would produce more than `MAX_DASH_COUNT` dashes is
  stroked solid, and ordinary dashed prose is no longer drawn solid and
  reported as cut short.

- **svg**: shaping text is charged to the draw-cost budget per character
  and glyph each time it is rendered (in masks and patterns, once per
  application), glyphs without an outline included.

- **paint**: a uniform hides a function of its name in constant initializers
  too, so calling it there is rejected as Skia does; GLSL refuses a uniform
  named like the function another call is emitted as even when a local of
  that name shadows the uniform; and GLSL/MSL check each child's
  `<child>_eval` name like a name the host binds (`gl_`/`sk_` prefixes,
  `__`, reserved words), so it cannot be illegal or collide with a
  generated name.
- **canvas**: Emboldened text drawn with an image filter no longer loses
  the tips of sharp glyph corners: the filter layer now grows by the fake
  bold stroke's miter reach (`SkStrokeRec::GetInflationRadius`, miter limit
  4), and by the paint's own join and caps when fake bold widens a stroke.

- **paint**: GLSL output refuses a uniform named `<child>_eval` for a child
  of the effect, which would clash with the function the host supplies to
  evaluate that child.

- `skia-rs-paint`: SkSL calls of a name that a variable in scope (local,
  parameter, uniform, child or constant) hides, like
  `float floor = 1; floor(x)`, are rejected as in Skia ("not a function")
  instead of being accepted and emitted as GLSL and MSL that does not
  compile.
- `skia-rs-paint`: `compile_to` for GLSL and MSL no longer emits code that
  does not compile when a local or parameter hides a function the generated
  code calls (`float all = 1; ... c == c`, a local `atan` with `atan2`) or a
  constant or function is named like a Metal library function (`fabs`,
  `sin`, `saturate`); a GLSL uniform that would hide one is refused.
- `skia-rs-paint`: `compile_to` for GLSL refuses a uniform named
  `sampler3DRect` (reserved in GLSL ES 3.00 and 4.50) or `main` (the
  host's stage entry point), and identifiers longer than 1024 characters.
- **paint**: `compile_to` no longer refuses ordinary names that start like a type: GLSL treats only the real opaque-type spellings (`sampler2D`, `uimageCubeArray`, ...) as type names, so `textureCoord` or `imageSize` are accepted, and MSL accepts locals, parameters and uniforms named `vec`, `matrix` or `array`, which only shadow the `metal` templates (functions and constants of those names are emitted under a prefix since; see Changed).
- `skia-rs-svg`: attribute text re-read every time an element was rendered
  or a resource applied (a `clip-path`, `mask` or `filter` reference, a
  dash array, a resource's units or template `href`, an inherited paint
  reference) was charged nothing outside `<use>`, so `<use>` fan-out or a
  mask or pattern applied 100 000 times to content with megabyte-long
  attributes rendered for over a minute. Every element visit and resource
  application is now charged draw cost by the size of the element's
  attributes; such documents stop within a fraction of a second and report
  `budget_exceeded`.
- `skia-rs-svg`: dashed strokes beyond 50 000 dashes per document were
  silently drawn solid (graph paper of 400 dashed lines lost its last
  lines). Dashing is now bounded per stroke like Skia (`MAX_DASH_COUNT`,
  one million dashes) and each dash is charged draw cost; a stroke drawn
  solid for exceeding it sets `budget_exceeded`.
- **paint**: `compile_to` no longer refuses ordinary names that start like a type: GLSL treats only the real opaque-type spellings (`sampler2D`, `uimageCubeArray`, ...) as type names, so `textureCoord` or `imageSize` are accepted, and MSL accepts locals, parameters and uniforms named `vec`, `matrix` or `array`, which only shadow the `metal` templates (functions and globals of those names are still refused).

- `skia-rs-canvas`: text drawn with an image filter (`draw_string`,
  `draw_glyphs`, `draw_text_blob`, `draw_color_glyph`) on a recording
  canvas opened an unbounded, uncharged filter layer per colour glyph and
  filtered plain glyphs one by one, so playback was slow (one clip-sized
  blur per glyph) and differed from drawing directly under `Src`, `DstIn`
  and other destructive blend modes. Every text call now runs the filter
  once, in one layer around the whole text bounded by its font bounding
  boxes (as Skia's `AutoLayerForImageFilter` around `drawTextBlob`),
  recorded or not; the layer's pixels are charged to the call's glyph
  work budget.
- `skia-rs-canvas`: that one filter layer is no longer charged to the
  call's glyph work budget (like the filter layer of any other draw call),
  so colour glyphs drawn one per call with a large blur under a shared
  budget are all drawn, as without the filter. A font without a bounding
  box bounds the layer by the glyphs' own outlines (as Skia's
  `GlyphRun::sourceBounds`) instead of the clip, and `draw_color_glyph`
  with an image filter returns `false` (drawing nothing) for a colour
  glyph without COLR layers it can draw, so callers fall back.
- `skia-rs-svg`: an inherited `stroke-dasharray` or `url()` fill or stroke
  was copied into the presentation state of every element rendered below
  it, so a megabyte-long value on the root over thousands of (`<use>`-
  instantiated) elements took a minute to render. Inherited values are now
  shared; an element's own dash pattern and keyword attributes are charged
  to the node budget when it is instantiated through `<use>` or as a mask
  or pattern, a dashed stroke is charged the entries of its pattern, and a
  `url()` longer than every id is not looked up.
- `skia-rs-svg`: `MAX_COPIED_STYLE_BYTES` charged a copied declaration only
  its property and value bytes, about a thirtieth of the memory it takes
  for short declarations (`*{x:1;y:1;...}` over a million elements grew
  the heap by about 1.7 GB). Each copied declaration (and inherited font
  family) is now also charged its allocations and map slot.
- `skia-rs-paint`: SkSL `break` and `continue` outside a loop were
  accepted (the interpreter returned nothing and the GLSL, MSL and WGSL did
  not compile). They are now rejected, as in Skia ("break statement must be
  inside a loop").
- `skia-rs-paint`: `RuntimeEffect::compile_to(Msl)` accepted identifiers
  that MSL reserves (Metal address spaces such as `device` and
  `threadgroup`, C++ keywords and alternative tokens such as `and` and
  `requires`, Metal type names such as `bool2` and `float2x3`) and emitted
  code that did not compile; GLSL likewise accepted `uvec2`, `mat2x3`,
  `isampler2D`, `invariant`, `sample` and similar. They are now refused
  with a "reserved" error.
- `skia-rs-paint` tests: the MSL syntax check passed thousands of file
  names on one `clang++` command line, over Windows' 32,767-character
  limit; runs are now sized to fit and a `clang++` that cannot be started
  skips the check.
- `skia-rs-svg`: the bytes of style declarations copied onto elements by
  `apply_stylesheet` (and of an inherited `font-family` copied into `<text>`)
  are capped by the new `MAX_COPIED_STYLE_BYTES` (64 MiB); a megabyte-long
  value in a `*` rule over a thousand elements used to copy (and, for
  `transform`, re-parse) a gigabyte.
- `skia-rs-codec`: RAW decoding accepts linear DNGs (three samples per pixel,
  such as ProRAW): their RGB samples are scaled by the black and white levels
  instead of being rejected as a mismatched mosaic.
- `skia-rs-svg`: CSS tag-name tests were charged one step whatever the
  name's length, and element names come from the document, so selectors
  against very long tag names compared megabytes per step (a 36 MB document
  styled for 22 s). Tag tests are now charged per 64 bytes of name, like
  ids and classes.
- `skia-rs-paint`: the SkSL validator rejects a call of a function that is
  defined further down (as SkSL does); the GLSL and MSL generated for it
  called an undeclared function.
- `skia-rs-canvas`: a line of large colour emoji is drawn whole again: the
  pixels COLR glyphs draw are charged first to a per-call allowance that
  grows with the clip area (capped), then to the text budget, which grows
  only with the number of characters, so it no longer stops after one
  emoji at 256 px; glyphs of thousands of layers stay bounded.
- `skia-rs-canvas`: a COLR glyph drawn with a color filter that affects
  transparent black tints only the glyph's rect, not the whole clip.
- `skia-rs-canvas`: a COLR glyph drawn with an image filter on a recording
  canvas is no longer cut to the glyph's bounds on playback: the filter
  runs in a layer of its own outside the glyph-bounds clip, as when drawn
  directly, so an offset, shadow or blur may reach past the glyph.
- `skia-rs-text`, `skia-rs-canvas`: the COLR pixel allowance now belongs to
  the `GlyphWorkBudget` (`GlyphWorkBudget::grant_pixel_allowance`,
  `charge_pixels`, `pixel_allowance_remaining`): text-drawing calls that
  share one budget share one allowance (the largest any of them granted)
  instead of each getting its own, so a shared budget bounds their total
  work, pixels included. A grid of colour emoji drawn one per call under a
  budget made for all of them is still drawn whole.
- `skia-rs-canvas`: under a perspective matrix, a COLR layer, clip box or
  clip glyph that crosses the w = 0 plane is charged for the device area it
  actually covers.
- `skia-rs-svg`: CSS selector matching could run for seconds despite the
  `MAX_SELECTOR_EVALUATIONS` budget, which charged one step per compound
  selector however many classes it required or the element had: a rule
  `.a.a.a...` with 300,000 classes, or thousands of class rules against
  elements with thousands of classes, cost up to `10^11` comparisons per
  render. A compound selector now has at most
  `MAX_COMPOUND_SIMPLE_SELECTORS` (32) simple selectors (longer ones are
  dropped), and a class test is charged by the length of the element's
  class list.
- `skia-rs-codec`: `Image::make_scaled_with` with `Mitchell`, `CatmullRom` or
  `Lanczos3` left premultiplied pixels whose color exceeded their alpha
  where color changes across an edge of constant alpha (the kernels'
  negative lobes overshoot). Color is now clamped to alpha after filtering,
  as Skia's raster pipeline does.
- `skia-rs-paint`: generated MSL compiles where an `out` / `inout` argument is
  a vector component or element (`f(v.zw, v.x)`, `d.x = map(p, d.y)`,
  `g(m[0][1])`, `g(v[i])`): Metal references cannot bind to those, so the call
  goes through a generated helper that copies the argument in and back, in
  argument order. `out` / `inout` parameters are now `thread` references and
  the uniforms parameter is `constant Uniforms& uniforms` (was
  `const Uniforms&`, which a `constant` buffer cannot bind to), as Metal
  requires an address space on every reference.
- `skia-rs-canvas`: a COLR v1 glyph's `PaintComposite` group layers are
  the glyph's size rather than the device's, their pixels are charged to
  the text call's `GlyphWorkBudget`, and the group layers one glyph keeps
  open at once are capped, so a few kilobytes of `COLR` can no longer
  take minutes or gigabytes to draw.
- `skia-rs-canvas`: a COLR v1 glyph's `ClipList` boxes are applied once
  per run of layers sharing them (as a single rect clip when they stay
  axis-aligned), not once per box per layer, and their masks are charged
  to the text call's budget.
- `skia-rs-canvas`: the pixels every COLR layer fills, and the masks of
  its clip glyphs, are charged to the text call's `GlyphWorkBudget`, and
  composite groups and clip masks are charged what they were measured to
  cost (about ten times more than before), so a glyph of tens of thousands
  of full-size layers can no longer take seconds to draw.
- `skia-rs-canvas`: a COLR glyph drawn with a translucent paint, a blend
  mode or a color filter applies it to the composed glyph as a whole, as
  Skia does, instead of replacing every solid layer's alpha and every
  layer's blend mode (composite groups faded twice, `Dst` or `Clear` drew
  the glyph opaque). The foreground color takes the paint's alpha once.
- `skia-rs-canvas`: COLR glyph layers are always filled: a stroke, path
  effect or mask filter on the text paint grew plain layers but was cut
  off at the bounds of composite groups.
- `skia-rs-text`, `skia-rs-canvas`: a COLR v1 `PaintComposite` whose source
  draws nothing now still erases its backdrop with `Clear`, `Source`,
  `SourceIn`, `DestinationIn`, `SourceOut` and `DestinationAtop`:
  `Font::glyph_color_layers` records the empty group with a transparent
  layer (`GlyphPaint::is_transparent`), which the canvas composites
  without drawing.
- `skia-rs-svg`: every statement at-rule in a `<style>` sheet (`@import x;`)
  scanned the rest of the sheet for a `{`, so a run of them took quadratic
  time: under 600 KB of `@x;` took 1.5 s to parse and a few MB took
  minutes. The prelude scan now stops at the first `{` or `;`.
- `skia-rs-core`: `Matrix::invert` computed the bottom row of an affine
  matrix's inverse from rounded products, so it could come out as
  `0.99999994` and the inverse of a rotation read as perspective
  (`has_perspective`, `is_similarity`, `max_scale`, lattice culling in
  `Path2DEffect`). The row is now written as exactly `0, 0, 1`, as
  `SkMatrix::invert` does.
- `skia-rs-gpu`: `VertexFormat::Unorm8x4.size()` returned 16 bytes for the
  4-byte packed RGBA8 format, so strides and offsets computed from it were
  wrong.
- `skia-rs-canvas`: a blur mask filter drawn over a mask too large for full
  resolution clamps its sigma to 532 in device space, as Skia does, before
  scaling it to the reduced mask; sigmas past 532 came out about 30% wider.
- `skia-rs-svg`: the opacity or mask layer of an element holding text
  reached a fixed 10^7 user units along the baseline, so in large user units
  (CAD or GIS exports, or a far `text-anchor="end"`) a long line was cut at
  the layer's edge. The reach now covers the longest advance any shaping of
  the line could produce (as wide as the clip in practice); bounds the
  canvas matrix cannot map to a finite rectangle fall back to a clip-sized
  layer.
- `skia-rs-canvas`: COLR v1 `PaintComposite` is drawn into isolated
  layers, as in Skia: the backdrop into a group, the source into a nested
  group composited onto it with the composite mode. The source was blended
  straight onto the canvas, so `SourceIn` filled the whole source glyph and
  `Clear` / `Source` / `DestinationOut` / `Xor` erased page content.
- `skia-rs-text`, `skia-rs-canvas`: a COLR v1 `ClipList` box reached through
  a `PaintColrGlyph` under a `PaintTransform` moves with the glyph instead of
  staying put and clipping its layers away, and the base glyph's box still
  clips layers inside a nested glyph with a box of its own.
- `skia-rs-core`: `Color::from_css` (and so SVG color attributes) follows
  CSS Color 4 for `rgb()` / `rgba()` / `hsl()` / `hsla()`: percentage
  channels (`rgb(100%, 0%, 0%)`), fractional channels, the space syntax with
  `/ alpha`, percentage alpha and case-insensitive function names are
  accepted; out-of-range channels clamp (`rgb(300, 0, 0)` is red, where it
  was `None`); hue takes `deg` / `grad` / `rad` / `turn`; and `hsl()`
  saturation / lightness and `hwb()` whiteness / blackness clamp to
  `[0%, 100%]` (`hsl(0, 200%, 25%)` was `#bf0000`, now `#800000`). The
  legacy comma syntax still rejects mixed numbers and percentages.
- `skia-rs-core`: CSS Color 4 percentages in `oklab()` / `oklch()` (a, b,
  C: 100% = 0.4), `lab()` (a, b: 100% = 125) and `lch()` (C: 100% = 150)
  used the wrong reference (`oklch(70% 50% 30)` parsed as pure red), and a
  malformed `/ alpha` in a Level 4 color function gave an opaque color
  instead of `None`. Non-finite components (`inf`, `NaN`) are rejected.
- `skia-rs-path`: boolean ops and `Path::contains` on a very small path
  (extent below ~1e-16) split every curve into 4096 segments: the
  size-relative flattening tolerance squared underflowed `f32` to zero, so
  no curve, not even a straight one, was ever flat enough. The squared
  tolerance is now floored at the smallest normal `f32`.
- `skia-rs-gpu`: `ShaderCompiler::validate_detailed` cached every source it
  ever saw, keyed by a 64-bit hash, so memory grew without bound and a hash
  collision returned another shader's verdict. The cache is now keyed by the
  source text and bounded (256 entries, 4 MiB of source).
- `skia-rs-gpu`: `ShaderCompiler::preprocess` substituted defines one after
  another in `HashMap` order, so a define whose value contained `${...}` was
  expanded or not depending on iteration order. Substitution is now a single
  pass that inserts values verbatim.
- `skia-rs-gpu`: an inverse fill prepared by `prepare_stencil_cover` with
  explicit `clip_bounds` padded its cover quad (and stencil clipping) by one
  unit, painting a one-unit ring outside the clip. The cover quad is now
  exactly the clip.
- `skia-rs-gpu`: `WgpuExecutor::execute` rejected any scissor reaching past
  the surface, so a rounded-out fractional clip such as `(0.5, 0)-(100.5, 100)`
  on a 100x100 target failed the whole command buffer and drew nothing. As in
  Skia, the scissor is now intersected with the surface; only a box whose far
  edge overflows `u32` is an error.
- `skia-rs-gpu`: a contour with a zero-area spike that doubles back on
  itself (e.g. `M0,15 L0,0 L10,0 L10,10 L0,10 L0,5 Z`) was judged convex,
  because the spike's two reversal turns cancelled, and was fanned from the
  spike tip, painting outside the fill. A direction reversal now makes the
  contour non-convex, as in Skia, so it goes through stencil-then-cover.
- `skia-rs-paint`: `TileImageFilter` clamped its source rect to the layer
  before tiling, so a source rect reaching past the layer (or moved there
  by a translating CTM) tiled with a shorter period and a shifted anchor,
  and fractional edges were truncated. As in `SkTileImageFilter`, both
  rects are now rounded out, the source is tiled as given, and source
  pixels outside the layer are transparent.
- `skia-rs-paint`: a degenerate Repeat / Mirror gradient with
  `INTERPOLATE_PREMUL` averaged the premultiplied colors; like Skia's
  `MakeDegenerateGradient` it now averages the colors as given, whatever
  the interpolation flags (`[opaque red, transparent]` is
  `(0.5, 0, 0, 0.5)` unpremultiplied, not premultiplied).
- `skia-rs-paint`: WGSL float literals are now `f32` (`2.5f`) instead of
  abstract floats, which naga refused to convert to integers: `int(2.5)`
  failed `compile_to_spirv` with "abstract floating-point values cannot be
  automatically converted to integers".
- `skia-rs-paint`: the WGSL emitter evaluated an assignment target twice
  when the assignment's value was used (`y = (v[f(i)] = 3.0)`), when a
  compound assignment or increment had to be spelled out, and when an
  `inout` argument was copied back, so side effects in an index ran twice
  and the value was read from a different element. The target is now
  evaluated once, with computed indices held in temporaries.
- `skia-rs-paint`: the GLSL and MSL generators refused an assignment whose
  value calls a function with an `out`/`inout` argument writing the
  assignment's own variable (`d.x = map(p, d.y);`, `x = g(x);`), although
  the argument is written back before the store on every target. Only the
  target's indices, other writes to the target (`x = x++`) and compound
  assignments (`x += g(x)`) are still refused.
- `skia-rs-paint`: `SkSL` comment stripping rescanned the current line at
  every block comment, so one long line of comments took seconds within the
  source size limit; it is now linear.
- `skia-rs-paint`: side effects inside an expression now happen in the same
  order on every target, the interpreter's: operands and arguments left to
  right; an indexed variable is read after its index (the interpreter read
  a vector or matrix before an index with side effects, an array after);
  an assignment evaluates its value before its target's indices, a compound
  assignment reads its target before the value. The WGSL emitter hoisted a
  side effect ahead of the operands to its left (`x + (x = 2.0)` was 4, not
  3; `vec2(x, x++)` read its first `x` after the increment) and, since the
  previous fix, computed `v[i] = float(++i)`'s index before the value; it
  now holds such operands in `let` temporaries. GLSL and MSL, which print the
  expression as it is (C++ leaves the order unspecified), now refuse an
  expression that both changes a variable and uses it elsewhere, or passes
  overlapping `out`/`inout` arguments, with "split the expression into
  statements".
- `skia-rs-canvas`: a mask filter's coverage mask covers the shape's device
  bounds within the clip, each outset by the filter's full reach, as
  Skia's `SkDraw::ComputeMaskBounds`. It used to cover the whole clip (a
  blurred point, glyph or line segment on a large canvas built and blurred
  a canvas-sized mask each) and capped the reach at the canvas size, so a
  wide blur of a shape larger than the canvas came out faint. A mask past
  2^24 pixels (or four times the target's) is filtered at reduced
  resolution and scaled up instead of cut short.
- `skia-rs-canvas`: a draw with an image filter passes its bounds (with the
  stroke and mask-filter blur) to its implicit layer, as Skia's
  `AutoLayerForImageFilter` does, so a destructive blend mode (`DstIn`,
  `Src`, `Clear`, ...) no longer clears the canvas outside the draw, and a
  small filtered draw no longer filters a clip-sized layer. Text and atlas
  draws still use a clip-sized layer. Non-finite rects, ovals, circles,
  arcs and round rects are rejected before the layer.
- `skia-rs-canvas`: `Canvas::clip_rect` ignores a non-finite rect (a NaN
  edge clipped everything away) and sorts the rect first, as
  `SkCanvas::clipRect` does.
- `skia-rs-canvas`: the clip stack's budget for the anti-aliased masks its
  saved states hold now grows with the device (eight device-sized masks,
  at most 2^29 pixels), so one saved device-sized mask no longer turns
  every later anti-aliased clip under it aliased; and the held total is
  kept per save level instead of recounted on every clip, which made deeply
  nested anti-aliased clips quadratic.
- `skia-rs-svg`: the opacity (and mask) layer of an element whose content
  is an instantiated `<symbol>`, a nested `<svg>`, text or a filtered
  element was sized to the whole clip, so a few dozen translucent icons on
  a large canvas exhausted `MAX_LAYER_PIXELS` and the rest were not drawn.
  Such layers are now bounded by the clipping viewport, the filter region
  or a band a few ems high along the line of text. An SVG-in-OpenType
  glyph is clipped to a margin of one em around its cell (two above), so
  its render no longer opens page-sized layers.
- `skia-rs-svg`: pretty-printed export indented every element by its full
  depth, so a deeply nested document grew with the square of its depth
  (a 4 MB input produced 510 MB). Indentation is now capped at 32 levels.
- `skia-rs-svg`: exporting an element without a typed node (`<pattern>`,
  `<mask>`, `<filter>` primitives, `<a>`, `<foreignObject>`) dropped its
  `x`/`y`/`width`/`height`/`href` (a re-imported pattern lost its tile and
  painted nothing), and wrote `xlink:` attributes without declaring the
  namespace, so the output could not be parsed back. Only the attributes
  the exporter writes for that element kind are now left to it, and
  `xlink:` attributes are written under their SVG 2 local name.
- `skia-rs-pdf`: `PdfImage::try_from_jpeg` and PDF/A validation accepted
  any JPEG frame header, so lossless (SOF3), hierarchical, arithmetic-coded
  (SOF9 to SOF15) and 12-bit JPEGs were passed through as `/DCTDecode` with 8
  bits per component, which readers cannot decode. As Skia's
  `SkGetJpegInfo`, only 8-bit SOF0, SOF1 and SOF2 frames are accepted now.
- `skia-rs-skottie`: opaque masks that add or take a difference were drawn
  as coverage (one offscreen layer per mask, plus three), so a few hundred
  layers with two opaque Add masks each exhausted the frame and about half
  of them were not drawn; on a canvas without layers they were approximated,
  so an Add of outlines wound in opposite directions left a hole where they
  overlap and a later Add or Difference could be lost. As upstream
  `AttachMask` does, they are now combined exactly into one clip with path
  boolean operations, each flattened first and charged before it runs by
  its segment count times the pairs of segments that touch (a crossing costs
  the sweep up to about the segment count, so a self-intersecting star
  polygon costs about the cube of its size), and refused past 512 segments
  or when it would cost more than the coverage it replaces. A layer of 30
  self-intersecting 511-point star masks took about 30 s for one frame when
  the operations were charged by the square of their size; the worst frame
  now stays under about a second.
- `skia-rs-skottie`: masks in Lighten or Darken mode, or in a mode that is
  not recognised, took part in rendering (an unknown mode read as Add): they
  seeded the mask region and counted towards the per-layer mask cap. As in
  upstream Skottie, which supports only Add, Subtract, Intersect and
  Difference, they are now ignored, and `MaskMode::from` maps an unknown
  mode to `MaskMode::None`.
- `skia-rs-skottie`: evaluating an animated property scanned every one of
  its keyframes on every frame, so a property with a million keyframes in a
  precomp instanced thousands of times took over a minute per frame. The
  keyframes bracketing a frame are now found by binary search.
- `skia-rs-canvas`: `draw_image` / `draw_image_rect` ignored the paint's mask
  filter. As in Skia's `SkBitmapDevice::drawImageRect`, the destination
  rect is now drawn through the mask filter with a clamped image shader
  mapping `src` onto `dst`, so a blurred image fades out like a blurred
  rect. Nine-patch, lattice and atlas draws ignore the mask filter, as
  `SkCanvas` does (rather than blurring each cell on its own).
- `skia-rs-svg`: the layers of translucent, masked and filtered elements
  are charged to the work budget (`max_pixel_work` and the draw cost)
  wherever they are, not only inside mask and pattern content, and mask
  and filter layers are bounded by the mask or filter region and the
  element instead of covering the whole clip. A thousand 1x1 masked or
  blurred rects reached through `<use>` on a 1000x1000 canvas took a
  minute with no budget reporting it; a group's opacity layer is now also
  sized to content reached through `<use>`.
- `skia-rs-svg`: `render_svg_in_container_with_options` and
  `render_svg_element_in_container_with_options` take render options and
  report the outcome; `draw_glyph_svg` renders a glyph with a work budget
  sized to the glyph.
- `skia-rs-svg`: filters honour their filter region (the blur of a shape is
  cropped to its bounding box plus 10% by default, as in browsers),
  `filterUnits` and `primitiveUnits="objectBoundingBox"`. A primitive that
  reads anything but the previous result (`in="SourceAlpha"`, an earlier
  `result`) leaves the element unfiltered, like an unsupported primitive,
  instead of being applied to the wrong input. Filter graphs remain
  unsupported (see the crate's `GAPS.md`).
- `skia-rs-svg`: a translucent group whose layer does not fit
  `MAX_LAYER_PIXELS`, or that is nested in 16 other translucent groups, is
  not drawn and sets `SvgRenderOutcome::budget_exceeded`; it was drawn at
  full opacity.
- `skia-rs-svg`: percentages in the `x`/`y`/`width`/`height` of a
  `userSpaceOnUse` mask or pattern resolve against the viewport; they were
  read as fractions of a user unit, so the default mask region was
  1.2 units wide and hid the masked element.
- `skia-rs-svg`: the object bounding box of a group (for masks, clip paths
  and filters in `objectBoundingBox` units) includes its descendants'
  transforms and the content of its `<use>` elements.
- `skia-rs-svg`: `clipPathUnits="objectBoundingBox"` is honoured: the clip
  geometry is mapped onto each clipped element's bounding box.
- `skia-rs-svg`: a `<pattern>` inherits the attributes and content it does
  not specify from the pattern its `href` (or `xlink:href`) names, as
  Inkscape writes them; such patterns painted nothing.
- `skia-rs-svg`: a `<symbol>` without a `viewBox` instantiated by `<use>`
  establishes a viewport and clips to it.
- `skia-rs-svg`: applying a stylesheet charges each matching rule's
  declarations to `MAX_SELECTOR_EVALUATIONS`, and CSS properties that are
  not SVG presentation properties are no longer stored in
  `SvgNode::attributes`. A 47 KB document with one universal rule of
  thousands of made-up properties took seconds and gigabytes of memory to
  style, whatever deadline the render had.
- `skia-rs-path`: `PathBuilder::add_circle` with a negative radius added a
  reversed circle; like `SkPathBuilder::addCircle` it now adds nothing.
- `skia-rs-path`: `PathBuilder::add_arc` with a full sweep at a multiple of
  90 degrees always started at 3 o'clock (and drew negative sweeps as real
  arcs); it now starts at the start angle's oval point and follows the
  sweep direction, like `SkPathBuilder::addArc`.
- `skia-rs-path`: SVG arcs with radii above ~1e19 overflowed while finding
  the ellipse centre and drew an arc of the full radius instead of a
  near-flat one. The centre is now computed in f64, and a minor arc too
  flat to resolve in f32 is drawn as its chord.
- `skia-rs-path`: boolean ops (`op`, `simplify`) flattened curves with a
  fixed 0.5-unit tolerance, turning small operands such as unit circles into
  diamonds. The tolerance now scales with each operand's size.
- `skia-rs-core`: a tabulated ICC `curv` tag was reported as sRGB for
  nearly every table, including the linear identity table and gamma 1.8
  tables. Only tables that track the sRGB curve are sRGB now; others become
  a pure power curve estimated from the table (identity is `Linear`).
- `skia-rs-gpu`: `PathTessellator::classify_fill` and
  `tessellate_fill_convex` routed a convex path with an inverse fill type
  (`InverseWinding` / `InverseEvenOdd`) to direct triangulation, which
  filled the inside instead of the outside. Inverse fills now always go
  through stencil-then-cover.
- `skia-rs-gpu`: filling a convex contour ear-clipped it in quadratic time
  (a 100k-point circle took about 20 s). Convex contours are now fanned in
  linear time.
- `skia-rs-gpu`: `paint_to_pipeline` ignored a paint's color filter, mask
  filter, image filter and path effect and reported a supported plan that
  drew without them. Such paints now plan as `BuiltinShader::Unsupported`.
- `skia-rs-gpu`: `ScissorRect::from_rect` truncated the origin and the
  size separately, so a fractional rect could lose a pixel it covers
  (`[0.6, 2.4]` kept only pixel 0). It now rounds out to every touched
  pixel, like `SkRect::roundOut`.
- `skia-rs-gpu` (`vulkan`): `VulkanContext::wait_idle` (and
  `GpuContext::submit_and_wait`) could run `vkDeviceWaitIdle` on two
  threads at once, which Vulkan forbids (queue access must be externally
  synchronized). Calls are now serialized; the new
  `VulkanContext::lock_queues` lets callers using the raw queue handles
  take the same lock.
- `skia-rs-gpu`: `tiling::generate_tiles` stretched the source over the
  whole destination on a `Clamp` or `Decal` axis (a 64px image over 200px
  was drawn 3x too large). Like `SkImageShader`, the source is now drawn at
  its native size from the destination origin; `Decal` leaves the rest
  empty and `Clamp` adds edge strips that sample only the edge texel.
- `skia-rs-text`: `FontMgr::make_from_data` and `make_from_file` ignored
  the collection index and always returned the first face. Glyph lookup,
  outlines, metrics and shaping now read a typeface's own face.
- `skia-rs-svg`: a CSS selector with thousands of parts overflowed the
  stack while parsing, and a `<filter>` with tens of thousands of
  primitives overflowed it while rendering, and masks or patterns that refer to themselves, or
  chain through one another, took exponential time.
- `skia-rs-paint`: `BlurMaskFilter` did not clamp its sigma, so a huge
  sigma made blurring take time proportional to it.
- `skia-rs-svg`: documents with a `<!DOCTYPE>` (including internal entity
  declarations) failed to parse.
- `skia-rs-svg`: a deeply nested document overflowed the stack while
  parsing or rendering (from a few hundred elements deep in an unoptimized
  build; the parser now also fits the deepest accepted document at
  opt-level 0, as a dependent crate's default `dev` profile builds it,
  where 180 nested elements used to abort the process), and `<use>` chains could overflow it or take exponential time
  while rendering.
- `skia-rs-canvas`: anti-aliased path clips with sloped or curved edges were
  misshapen, because the clip mask stepped its edges a full scanline for
  each quarter-scanline sample.
- `skia-rs-paint`: `BlurImageFilter`, `BlurMaskFilter` and
  `DropShadowImageFilter` blurred about 1.7 times wider than their sigma
  (the drop shadow with a box instead of a Gaussian profile).
- `skia-rs-text`: `Typeface::from_shared_data` read the shared bytes again
  for the shaping face and `font_data`, so an `AsRef` that returned
  different bytes later bypassed the admission checks and layout budget.
  The bytes are now read once; the shaping face refuses any other slice.
- `skia-rs-text`: oblique fonts, and upright fonts with a nonzero
  `post.italicAngle`, reported `FontSlant::Italic`. The slant now comes
  from `OS/2.fsSelection` (oblique, then italic) or `head.macStyle`, as in
  Skia.
- `skia-rs-ffi`: a hard-edged rectangle intersection clip that followed a
  difference or anti-aliased rectangle clip in the same save replaced it
  instead of intersecting with it, so `sk_canvas_clip_rect` with
  `Difference` was lost.
- `skia-rs-python`: built on its own (outside the workspace), the `png`
  feature compiled skia-rs-codec without its PNG encoder, so
  `Surface.save_png` and `encode_png` always failed.
- `skia-rs-safe` / `skia-rs`: the `svg` feature (on by default) rendered
  SVG `<text>` without shaping or system font fallback, because only the
  `text` feature turned on `skia-rs-text`'s `shaping` and `system-fonts`
  features. `svg` now turns them on too.
- `skia-rs-node`: passing an object of the wrong class (a `Point` where a
  `Paint` is expected, a `Point` to `Matrix.concat`) or reading a getter
  of one class on an object of another (also after
  `Object.setPrototypeOf`) read memory of the wrong type and could crash
  Node. Every class now carries a type tag that is checked before its
  data is read; a mismatch throws `Expected a <Class> object`.
- `skia-rs-node`: two copies of the addon loaded in one process (two
  installed versions, or one file loaded from two paths) accepted each
  other's objects, and an object wrapped by another native addon had 8
  bytes read behind its native pointer before the class check. Objects are
  now marked with a Node-API type tag (`napi_type_tag_object`) unique to
  the class and to the loaded copy, checked with
  `napi_check_object_type_tag` before anything behind the wrapped pointer
  is read, for class arguments and for the `this` of every method, getter
  and setter. Constructors called as functions on an existing object
  (`Point.call(paint)`) now throw. `Rect.fromXywh`/`fromWh` and the
  `Matrix` factories are static methods returning tagged instances (same
  JavaScript API).
- `skia-rs-paint`: gradients now follow Skia's stop search at hard stops
  (positions `[0, 1, 1]` clamped past the end, or `[0, 0.5, 0.5, 1]` at
  0.5, take the later color), a single-color gradient is that color
  everywhere (no Decal transparency, nothing outside a conical cone), a
  linear gradient whose ends coincide, a sweep with equal angles and a
  two-point conical gradient with the same circle twice are degenerate as
  in `SkGradientShader` (Clamp: last color, or the first color inside the
  circle / up to the angle; Repeat and Mirror: the average; Decal:
  nothing), and a sweep with a start after its end or non-finite angles
  draws nothing, like the null shader `MakeSweep` returns.
- `skia-rs-paint`: `TileImageFilter` kept the input outside its destination
  rect (and everything when a rect was empty); like `SkTileImageFilter`,
  its output is now transparent outside the destination rect.
- `skia-rs-paint`: `BlurMaskFilter::apply_mask` extended the mask's edge
  pixels outward, so a mask filling its buffer did not fall off at the
  edges; outside the mask is now empty, as in `SkBlurMask`. A non-finite
  or non-positive sigma (for which `SkMaskFilter::MakeBlur` makes no
  filter) leaves the mask unchanged instead of erasing it for `Outer`.
- `skia-rs-paint`: `RuntimeEffect::compile_to` emitted WGSL and MSL
  `Uniforms` structs whose members sat at other offsets than the tightly
  packed uniform data (`uniform float a; uniform vec4 b;`, `mat3`, arrays
  of `vec3`), so a shader bound with that data read the wrong bytes, and
  refused WGSL uniform arrays of `float`, `vec2` and `int`. The structs now
  follow each target's own layout rules (WGSL wraps the elements of those
  arrays in a 16-byte struct), and the new
  `RuntimeEffect::uniform_layout(target)` and
  `RuntimeEffect::pack_uniforms(target, data)` give the struct's offsets
  and repack the tightly packed uniform data into it for binding, as
  Skia's GPU backends do. `uniforms()` and `UniformData` keep Skia's
  tightly packed layout.
- `skia-rs-gpu`: gradient plans now draw what the CPU shaders do: at a
  hard stop (two equal positions) the later color, as Skia's stop search
  does; a one-color gradient as a solid color (no tiling, no conical cone);
  a linear gradient whose ends are within 1/32768 (or not finite), a sweep
  with equal angles and a conical gradient with the same circle twice as
  `MakeDegenerateGradient` resolves them (with `MakeSweep` /
  `MakeTwoPointConical`'s Clamp cases); and a sweep with reversed or
  non-finite angles as nothing.
- `skia-rs-paint`: GLSL ES output declares `precision highp int;`, so
  integers are 32-bit like the interpreter's instead of defaulting to
  mediump.
- `skia-rs-paint`: `RuntimeEffect::compile_to` output disagreed with the
  interpreter on integer edge cases: WGSL divided by zero to the dividend
  (the interpreter yields 0), GLSL and MSL left division by zero, shifts
  by 32 or more and negative shift counts undefined, and `2147483647 + 1`
  (also on `int` constants) produced WGSL that fails to compile. Constant
  integer arithmetic is now folded with wrapping, integer `/` and `%` go
  through helpers (`sk_idiv` / `sk_imod` in GLSL and MSL, `select` in
  WGSL), and shift counts are masked to 0..32 on every target. GLSL now
  also refuses user identifiers starting with `sk_`.

- `skia-rs-canvas`: ordinary draws (shapes, paths, text, images, vertices)
  ignored the paint's color, mask and image filters; only layers applied
  them. As in Skia, the color filter now runs on the paint's source color,
  the mask filter on the shape's coverage (before the clip), and an image
  filter on the whole draw through an implicit layer.
  `MaskFilter::map_params` (default: no change) maps a mask filter by the
  CTM: a blur's sigma follows the matrix.
- `skia-rs-canvas`: COLR v1 gradients were placed in canvas space instead of
  the glyph's: they did not move with the glyph's origin or a
  `PaintTransform`. Colour glyph layers' `ClipList` boxes are now applied.
- `skia-rs-canvas`: `Canvas::draw_text_blob` drew colour (COLR) glyphs as
  their plain outlines; it now draws their colour layers like `draw_string`
  and `draw_glyphs`.
- `skia-rs-canvas`: `Canvas::clip_round_rect` did not cut the shape at the
  w plane under perspective (as `clip_path` does), and sized its mask to
  the device instead of the shape and the current layer.
- `skia-rs-canvas`: an oval whose radii differed by less than 0.01 local
  units was drawn as a circle, which a scaling matrix could make pixels
  wrong.
- `skia-rs-canvas`: every saved level of nested anti-aliased clips kept its
  own coverage mask (60 nested circle clips on a 2000 x 2000 canvas held
  about 240 MB). The saved clips' masks now share a 64 Mi-pixel budget past
  which new clips are aliased, masks shrink to the area they cover, and
  aliased clips on top of a mask no longer copy it.
- `skia-rs-canvas`: anti-aliased path fills cleared and scanned the whole
  clip width on every row they crossed, so small shapes on a wide canvas
  were up to 25 times slower; they now visit only the columns they touch.
- `skia-rs-codec`: `WebpEncoder` panicked on an image wider or taller than
  16383 pixels (the WebP maximum); it now returns an encoding error, as it
  does for any other libwebp failure.
- `skia-rs-codec`: GIFs with a frame over 50 MB of RGBA (e.g. 4000x4000)
  failed to decode with "Out of Memory"; GIF frames are now held to the
  same 256 MiB budget as every other format.
- `skia-rs-skottie`: resolving a gradient's stop table searched it from the
  start for every stop, so a gradient with a few hundred thousand stops
  took seconds per frame; the table is now merged in one pass.
- `skia-rs-skottie`: geometry work was not charged to the frame's work
  budget, so a small document could make each frame take tens of seconds
  by dashing a stroke into a million pieces many times over, running
  thousands of trims for every paint, or building huge paths (and mask
  paths) in many precomp instances that draw nothing. Building,
  transforming, merging, trimming and dashing paths, combining masks and
  resolving gradient stops are now charged before they are done; once the
  frame cannot afford a piece of it, the frame resolves no more geometry
  (shape layers draw nothing more and masked layers are skipped).
- `skia-rs-skottie`: loading copied each group's contents once for every
  group enclosing it, so a large path nested in a few dozen groups took
  several times as long to load (up to about a minute for the largest
  documents accepted). Shape item lists are now read as they stream in.
- `skia-rs-skottie`: a layer's masks were combined with path boolean
  operations, whose cost grows with how many of their edges cross and so
  could not be charged before they ran: eight large star masks on one layer
  took over a minute per frame. Masks are now drawn as coverage, one
  offscreen layer per mask composited with the blend mode of its mode, as
  upstream `sksg::MaskEffect` does (opaque masks that only intersect and
  subtract become a chain of clips instead), and each mask draw is charged
  by its verbs, area and edge rows before it is done.
- `skia-rs-text`: `FontMetrics::underline_position` added half the `post`
  underline thickness to the table's position. FreeType already subtracts
  that half-thickness before Skia adds it back, so Skia reports
  `-post.underlinePosition / upem`; underlines now sit where Skia draws them.
- `skia-rs-text`: `Font::glyph_image` reported the bitmap's bottom edge as
  `top` for `sbix`, `CBDT` and `EBDT` glyphs, so emoji bitmaps were placed
  a full image height too low. `top` is now the image's top edge.
- `skia-rs-text`: `ParagraphStyle::default()` aligned text to the left,
  so right-to-left paragraphs started at the wrong edge. It now uses
  `TextAlign::Start`, Skia's default, which is also `TextAlign`'s `Default`.
- `skia-rs-text`: `ParagraphStyle::ellipsis` was never used: text cut off
  by `max_lines` ended without one. As in Skia, the last line now gives up
  grapheme clusters from its end until the ellipsis fits behind it (no
  ellipsis after a hard break or at a non-finite width), and an ellipsis
  with unlimited `max_lines` keeps the paragraph to one line.
  `height_override` and `strut_enabled` are still ignored, and now say so.
- `skia-rs-text`, `skia-rs-canvas`: a COLR v1 `PaintTransform` inside a
  `PaintGlyph` (a rotated or scaled gradient in a glyph) transformed the
  glyph's outline and clip as well as its paint. `ColorGlyphLayer` now has
  `paint_transform` (the paint's geometry) and `clip_transform` (the
  `clip_glyph` outline) beside `transform` (the outline's), each the
  transform active where Skia applies it, and the canvas draws each part
  with its own. Code that builds a `ColorGlyphLayer` literal must set the
  two new fields.

## [0.5.1] - 2026-11-25

### Added

- `Canvas::clip_round_rect`, `ClipStack::clip_round_rect` and
  `RecordingCanvas::clip_round_rect` / `clip_round_rect_op`: round-rect
  clips are recorded as `DrawCommand::ClipRoundRect` and survive picture
  playback (#23).
- Benchmarks for aliased and anti-aliased path clips (#23).

### Changed

- Anti-aliased path clipping builds its coverage mask with the same edge
  table as anti-aliased path fills, which is much faster for repeated
  clips, and `ClipStack::clip_path` takes a fast path for empty paths (#23).

### Fixed

- The release workflow validates on `ubuntu-24.04`: the newer
  `ubuntu-latest` image's nasm failed libaom's assembler check in the
  `--all-features` build.

## [0.5.0] - 2026-11-24

### Changed

- **Breaking**: the minimum supported Rust version is now **1.94** (was
  1.85; `geo` 0.33 and `napi-build` 2.3 already required 1.88, so 1.85 no
  longer built). Per `VERSIONING.md` an MSRV bump is a minor version
  change, so the next release is **0.5.0**. The workspace now uses the
  MSRV-aware `resolver = "3"`.
- `Typeface::system_default()` looks for a system font once per process,
  like Skia's default typeface, and also remembers a miss: if no font was
  found on the first call, later calls return `None` without re-probing,
  even if fonts are installed afterwards. A font that loads is always kept
  (so every call returns the same typeface); a miss after a clearly
  transient read error (too many open files, an interrupted, timed-out or
  busy read, or a Windows sharing or lock violation) is not, and the next
  call tries again.
- `StrokeRec::set_stroke_style` maps a NaN or infinite width to `Fill`
  (Skia keeps an infinite width as a stroke), so a `Stroke` width is
  always finite and positive.
- `Canvas::draw_round_rect` with a radius <= 0 (or NaN) draws, and
  records, a plain rect, like `SkCanvas::drawRoundRect`; a round rect that
  is really a rect or an oval draws as `draw_rect` / `draw_oval`.
  `RecordingCanvas::draw_round_rect` (picture recording) likewise records
  `DrawCommand::DrawRect` for such radii instead of `DrawRoundRect`.
- `RecordingCanvas::restore` drops a restore with no matching save, like
  `SkRecorder`, so it no longer appears in the commands or
  `approximate_op_count`.
- **Breaking**: `DisplacementMapImageFilter` keeps a signed scale per
  device axis, so it maps exactly under non-uniform scales, mirrors,
  quarter turns and axis swaps (ties round as Skia's: in device space for
  scale-translate matrices, and as in its rotated layer otherwise; see
  `ImageFilter::map_params`). Its serialized form (inside
  `Paint::serialize`) now has two scales (x and y) and a flip byte instead
  of one scale, and `Paint::deserialize` reads displacement maps back when
  their inputs are kinds it reads (blur, drop shadow, morphology, offset,
  compose, merge, displacement); others are still dropped. A non-finite
  scale displaces nothing. The filter's `Debug` output shows `axis_scale`
  and `axis_flips` instead of `scale`. `Paint::deserialize` drops an image
  filter or shader chain longer than 64 levels (the rest of the paint
  still loads; crafted input could overflow the stack), and checks lengths
  without overflow.
- `MergeImageFilter`, `BlendImageFilter` and `ArithmeticImageFilter` now
  apply (they were no-ops): each input runs on the source and the results
  are merged (src-over), blended with the mode, or combined arithmetically,
  as in Skia.
- `TrimEffect::new` (and the C API's trim constructor) pins `start` and
  `end` to [0, 1] like `SkTrimPathEffect::Make`; only non-finite values
  give `None` (out-of-range values used to).
- Image shaders premultiply an `Unpremul` image's samples (after linear
  filtering mixes the stored texels, as `SkImageShader`; `Shader::sample`
  returns premultiplied color, and they were returned as stored), decode `Rgb888` and read it back from
  `Paint::deserialize`, and read huge or mismatched dimensions as
  transparent instead of overflowing. Rows must be tightly packed (now
  documented). Image shaders, and paint or filter sections, too large for
  the serialized form's u32 length are written as absent or not at all
  (their lengths used to saturate, misaligning everything after them).
- Image filters' `apply` filters only the `width` x `height` image at
  the start of the buffer (any other length used to panic: now a
  shorter buffer is left alone and a longer one's tail is kept), and huge
  offsets no longer overflow.
- `DisplacementMapImageFilter`'s `filter_bounds` and `input_bounds` round
  the rect out to whole pixels and outset by `ceil(|scale| / 2)`, as
  Skia's `outsetByMaxDisplacement` does in layer space (they outset by
  `|scale| / 2` exactly, which could clip a displaced pixel at a
  fractional edge); bounds are now pixel-aligned even for scale 0.
- Deserialization rejects a present/absent flag other than 0 or 1 in
  paint sections, image-filter inputs and shaders (such a flag used to
  read as absent, or as present, and misalign what followed).
- `PerlinNoiseShader::is_opaque` is always false, as Skia's (it was true
  unconditionally).
- Perlin noise shaders use at most 255 octaves (`SkPerlinNoiseShader`'s
  `kMaxOctaves`), and with 0 draw as Skia does: fractal noise as
  transparent gray, turbulence as transparent (a negative count draws the
  same; Skia gives no shader). The constructors and `Paint::deserialize`
  keep the octave count to 0..=255, so a shader reads back as built
  (Skia's factory gives no shader outside that range). Many octaves no
  longer overflow the noise lattice.
- **Breaking**: the C API's `sk_canvas_save_layer` returns `int32_t`
  (was `uint32_t`), the same type and value as `sk_canvas_save`.
- **Breaking**: the C API's `sk_surface_lock_canvas` now holds a reference
  on the surface until `sk_canvas_release`, so the surface outlives its
  locked canvas. While locked, `sk_surface_get_refcnt` reports one more
  and `sk_surface_is_unique` returns false.
- The C API's `sk_canvas_save_layer` now makes a real offscreen layer
  (it was a plain save): later draws go into it, and `sk_canvas_restore`
  (or `sk_canvas_release`, which like `~SkCanvas` unwinds open saves)
  composites it through the outer clip with the paint's alpha, blend mode,
  color filter and image filter. C API clips now keep the matrix they were
  set under, as in Skia; a later transform no longer moves them.
- Layers implement `SaveLayerFlags::INIT_WITH_PREVIOUS` and apply the
  layer paint's image filter on restore. Like Skia, a filtered layer is
  sized from what the filter reads (new `ImageFilter::input_bounds`: a
  blur's margin, an offset's or shadow's source, a tile's source rect), up
  to 9x the device area (Skia downsamples larger layers; past that the
  layer is cut to the device outset by its size).
  As in Skia, the filter's parameters are mapped from local space into the
  layer (sigmas, offsets and radii scale and rotate with the matrix) via
  the new `ImageFilter::map_params` / `map_image_filter`. Filters run on
  device-space layer pixels; Skia's decomposition of the matrix
  (`decomposeCTM`) is not implemented. `ImageFilter::map_params` lists the
  cases that match Skia exactly: most filters under scale/translate and
  quarter turns; displacement maps also under non-uniform scales and
  mirrors; matrix convolution under quarter turns and mirrors at unit
  scale only; lighting under translate, scale and quarter turns. Blur and
  drop-shadow sigmas are clamped to 532, like `SkBlurImageFilter`'s
  `kMaxSigma`. New `Canvas::layer_bounds`, `layer_bounds_within`,
  `layer_paint` and `composite_layer_pixels`.
- **Breaking**: `DrawCommand::SaveLayer` has a `flags` field, so recorded
  layers keep `INIT_WITH_PREVIOUS` on playback.
- **Breaking**: new `DrawCommand::DrawVertices` variant, so recorded
  `draw_vertices` calls are kept (they were dropped).
- **Breaking**: new `DrawCommand::DrawRegion` variant. Recorded regions
  stay regions, so playback draws them rect by rect or as one outline
  depending on its own matrix and paint.
- The `serde` feature (core, path, paint, and `skia-rs-safe`/`skia-rs`)
  now does something: it derives `Serialize`/`Deserialize` for the plain
  value types (points, sizes, rects, `RRect`, `Matrix`, `Matrix44`,
  colors, `ImageInfo`/`ColorSpace`, surface props, and the enums such as
  `BlendMode`, `FillType`, `Verb`, `TileMode`, stroke caps/joins). Types with
  internal invariants (`Path`, `Region`) or shared handles (`Paint`,
  shaders, filters) are not serializable yet.
- **Breaking**: `DashEffect::new` (and the C API's dash constructor)
  returns `None` for an odd number of intervals, like
  `SkDashPathEffect::Make`, instead of repeating the pattern. The SVG
  renderer still repeats an odd `stroke-dasharray`, as SVG specifies.
- `PathBuilder::conic_to` degrades unusable weights like
  `SkPath::conicTo`: a non-positive or NaN weight adds a line, an infinite
  one two lines, and a weight of exactly 1 a quad, so the verbs built may
  differ from the calls made.
- **Breaking**: `skia-rs-core`'s `libm` feature is a deprecated no-op
  (it only forwarded to the unused, now removed, `glam` dependency).
- Unused dependencies were removed across the workspace; `skia-rs-gpu`
  pulls in `skia-rs-codec` only with `wgpu-backend`.
- `PathBuilder::add_round_rect` is now an exact port of
  `SkPath::addRoundRect` (`SkRRect::setRectXY` + `addRRect`): conic
  corners, uniform radius scaling, Skia's contour start point, oval/rect
  degenerate cases, negative radii add nothing, non-finite input is
  sanitized.
- Path effects now run through `PathEffect::filter_path` with a
  `StrokeRec`, matching `SkPathEffect::filterPath` (dash refuses filled
  geometry, `Path1DEffect` fills its stamps, `Line2DEffect` strokes at its
  own width, compose/sum share the record); several effects return an
  empty path where Skia draws nothing.
- `Path1DEffect::new` cleans up `phase` like `SkPath1DPathEffect` (a
  positive phase starts stamps at `advance - phase mod advance`, a negative
  one at `-phase mod advance`), rejects non-finite `advance`/`phase`, and
  stamps restart at every contour. Callers that relied on the raw phase as
  a start distance will see stamps move.
- Path effects bound their output like Skia: dashes give up past
  `kMaxDashCount` (summed over contours), `Path1DEffect` past 100,000 stamps
  per contour, and the 1D/2D effects past a point budget.

### Added

- `Typeface::system_default()` loads the platform's default sans-serif
  font (the text example now renders real text).
- `Matrix::has_perspective`, `Matrix::is_similarity`, `Matrix::max_scale`.
- `conformance_gen` example, raster reference images, and a `conformance`
  test (the references are skia-rs self-renders, see `conformance/README.md`).

### Fixed

- Windows: `cargo test` no longer prints ~150 napi-sys symbol-load errors.
- macOS: `skia-rs-python` links (extension-module link args); the Metal
  backend builds against metal 0.29, detects Mac GPU families correctly,
  and probes OS-version-dependent `MTLDevice` selectors instead of aborting
  on older systems or iOS.
- Rendering: conics honor their weight and every curve is flattened to a
  0.25 device-px error under any CTM, including perspective; `draw_line`
  honors stroke width and path effects; shapes (rect, oval, circle, round
  rect, arc) apply path effects; fake bold (`Font::set_embolden`) renders;
  hairlines use Skia's pixel centers; open contours fill as implicitly
  closed; picture playback restores canvas state and ignores unbalanced
  restores; text decoration intercepts no longer open false gaps.
- C API: recording canvases record transforms instead of baking them into
  geometry.
- GPU: wgpu readback validates buffer sizes and avoids `u32` overflow.

## [0.4.0] - 2026-08-19

### Changed

- **Breaking**: `skia-rs-codec` no longer enables the `webp` feature by
  default, so `libwebp-sys` (a native C build) is only compiled when WebP
  support is explicitly requested. Enable it with the `webp` feature on
  `skia-rs-codec`, or `codec-webp` / `codec-all` on `skia-rs` /
  `skia-rs-safe`. Without the feature, `WebpDecoder` / `WebpEncoder` remain
  available but return `CodecError::Unsupported`.
- Project metadata now points at the new repository home
  (`github.com/quinnjr/skia-rs`) and author (Joseph R. Quinn) across crate
  manifests, READMEs, licenses, and the generated C headers.

## [0.3.0] - 2026-07-12

This release lands a large conformance audit against upstream C++ Skia. It
contains **breaking** behavior and C-ABI changes across most crates (marked
**Breaking** below); consumers should treat it as a minor-version bump
despite the 0.x line, and C consumers must rebuild against the regenerated
headers.

It also folds the node/python bindings into the workspace, hardens CI
(formatting baseline, Windows N32/BGRA coverage, toolchain setup), and
enforces `clippy::pedantic` + `clippy::nursery` with `-D warnings`
workspace-wide (including the `--all-features` examples).

**Known limitations shipped in this release:**
- **Windows raster surfaces:** `ColorType::n32()` now selects `Bgra8888` on
  Windows (matching Skia's build-config default), but the raster backend
  currently supports only RGBA-order 8888 buffers, so `Surface::new_raster`
  with an N32 info (e.g. `ImageInfo::new_n32_premul`) returns `None` on
  Windows targets. Construct surfaces with an explicit `Rgba8888` color type
  on Windows until BGRA raster buffers are supported.
- **PDF Type0/CID fonts:** the `/DescendantFonts` structure is emitted, but
  drawing text through a Type0 font fails closed rather than producing output
  (see the skia-rs-pdf section).

### Changed (skia-rs-canvas — conformance audit)
- `Surface::new_raster` now accepts `Bgra8888` surfaces (previously it
  returned `None` for anything but RGBA-order 8888). This makes N32 raster
  surfaces work on Windows, where `ColorType::n32()` selects BGRA. The
  backing buffer is still stored in RGBA order (the hot path is unchanged);
  the declared BGRA byte order is produced only on `make_image_snapshot`
  readback (R/B swapped). **Caveat:** `Surface::pixels()`/`pixels_mut()`
  expose the raw physical buffer, so for a BGRA surface they return
  RGBA-ordered bytes — use `make_image_snapshot` to get declared-order
  pixels.
- The raster pixel pipeline now stores **premultiplied** pixels end to end
  (`SkSurface_Raster` with `AlphaType::Premul`). Paint colors are
  premultiplied once at the paint→device boundary; blends operate on
  premultiplied values; `clear` premultiplies its color. Translucent draws
  now store premultiplied bytes (e.g. 50% red stores `r == a`, not
  `r == 255`), a visible byte-level change from the previous straight-alpha
  storage.
- `blend_colors` delegates every non-trivial blend mode to
  `skia-rs-paint`'s `BlendMode::apply` on premultiplied values — the full
  separable/non-separable set (Multiply, Overlay, Darken, …, Luminosity) is
  now correct instead of silently falling back to SrcOver.
- Byte-domain color math uses Skia's rounded `SkMulDiv255Round` everywhere,
  including the AVX2 chunk **and** its scalar remainder, and the
  premultiply/unpremultiply span helpers.
- The SIMD SrcOver span blitters (scalar, AVX2, NEON) now blend
  premultiplied source and agree bit-for-bit with `blend_colors`.
- Fixed an out-of-bounds read/write and double-blending bug in the AArch64
  NEON span blitter (`fill_span_blend_neon`): it now processes 8 px per
  iteration with matched `vld4_u8`/`vst4_u8` (32 B) plus a scalar tail.
- `Surface::new_raster` rejects color types the RGBA buffer cannot represent
  (only RGBA-order 8888 is supported) instead of silently mislabeling them.
  Image snapshots carry the surface's true color/alpha type and deliver
  unpremultiplied bytes when the surface's alpha type is `Unpremul`.
- `Canvas::save`/`save_layer` (and `RecordingCanvas::save`) now return the
  save count **before** the save (`SkCanvas::save` returns
  `getSaveCount() - 1`; initial count is 1), not the post-save count.
- `Canvas::restore_to_count` clamps its argument to 1 like
  `SkCanvas::restoreToCount` (passing 0 previously looped forever).
- `DrawCommand::ClipRect`/`ClipPath` record the `ClipOp` and replay it;
  Difference clips recorded into pictures no longer replay as Intersect.
- Picture playback of `SetMatrix` composes with the CTM at playback start
  (`setMatrix(initialCTM * recorded)`) instead of replacing it.
- `Canvas::draw_picture` (and `DrawCommand::DrawPicture` playback) honor the
  optional paint via an implicit `save_layer`.
- Non-AA `clip_path` scan-converts the actual path into a region
  (`SkRegion::setPath` semantics) instead of clipping to the path bounds.
- AA `ClipOp::Difference` on a rect subtracts only the rect: the existing
  clip is retained and coverage inside the rect is zeroed (previously the
  clip was first intersected with the rect, destroying everything outside).
- `clip_path_with_op` Difference rasterizes the actual path coverage and
  subtracts it from the existing clip in every clip-state combination
  (Rect/Region/Mask/RegionAndMask, AA and non-AA); no silent no-ops.
- Non-AA clip rects round to nearest (Skia `rect.round()`), not round-out,
  and clip containment tests sample pixel centers.
- `fill_rect` under a non-axis-aligned CTM scan-converts the mapped quad as
  a path; only the axis-aligned case uses `map_rect` (previously the quad's
  bounding box was filled).
- Stroke geometry honors `stroke_width`: positive widths build the stroke
  outline via `skia-rs-path`'s `stroke_to_fill` (cap/join/miter from the
  paint) and fill it; width 0 remains a hairline. `StrokeAndFill` fills the
  union of fill and stroke geometry exactly once (no double blend of the
  overlap with translucent paint).
- Circles map through the full CTM: rotation/skew/non-uniform scale convert
  to a conic path and go through the path pipeline (ellipse under
  non-uniform scale); `fill_circle` emits each row exactly once (no double
  blending with translucent paint).
- `fill_path` honors `paint.shader()`; shaders are sampled in **local**
  space (device point through the inverse CTM) and go through the clipped
  blitter. The shader branch of `fill_rect` respects the clip.
- `paint.is_anti_alias()` routes fills through the AA scanline filler,
  which no longer keeps edges past their `y_max` and now applies the clip.
- `InverseWinding`/`InverseEvenOdd` fill the complement of the path within
  the clip (both AA and non-AA).
- `Canvas::clear` only clears within the device clip (`drawColor(color,
  kSrc)` semantics); `draw_color` fills the device clip regardless of the
  CTM; new `Canvas::draw_paint` fills the clip with the full paint (shader
  sampled through the CTM).
- `Canvas::clip_rect` under a rotated/skewed CTM clips to the mapped quad
  (as a path), not the quad's bounding box.
- `save_layer` bounds are a content hint in **local** space: mapped through
  the CTM, intersected with the clip, and rounded to a device-space layer
  with one shared origin convention for drawing and compositing.
- `composite_layer` composites through the current clip (per-pixel
  coverage) and applies the layer paint's color filter in addition to its
  alpha and blend mode.
- `draw_image_rect` applies paint alpha exactly once (was applied twice)
  and goes through the clipped, matrix-aware pipeline (per-pixel inverse
  mapping), so rotation and path/AA/difference clips work.
- `draw_vertices` applies the clip per pixel, uses one coverage rule (pixel
  centers) for both flat and interpolated triangles, applies paint alpha to
  vertex colors, and premultiplies before blending.
- `RSXform::to_matrix` places tx/ty in the translation slots applied last
  (`SkMatrix::setRSXform` layout).
- `draw_round_rect` clamps oversized radii uniformly like
  `SkRRect::setRectXY` and uses conic (circular-arc) corner geometry.
- `draw_arc` with |sweep| >= 360 draws the full oval; arcs use curve
  segments from the path crate instead of 10-degree polylines.
- `draw_points` in `Points` mode draws stroke-width-sized squares
  (butt/square cap) or circles (round cap) per `SkDraw::drawPoints`.
- COLR v1 sweep-gradient angles from `skia-rs-text` are now degrees (no
  extra negation); the color-glyph renderer feeds them straight into
  `SkShaders::SweepGradient` instead of converting from radians.

### Changed (skia-rs-text — conformance audit)
- COLR **v1** color glyphs now render: the paint-graph walker emits a layer
  per painted fill using the active clip glyph, instead of dropping every v1
  layer (`paint` no longer requires a preceding `outline_glyph`). ClipList
  boxes are tracked distinctly (exposed as `ColorGlyphLayer::clip_box`) and
  no longer pushed as a sentinel gid 0.
- COLR v1 sweep angles are converted as degrees (`raw * 180`) with no extra
  sign flip. `GlyphPaint::SweepGradient::start_angle`/`end_angle` are now
  documented and delivered in **degrees**, not radians.
- `TextBlob::from_text` / `TextBlobBuilder::add_text` position glyphs by real
  per-glyph `hmtx` advances; blob width now agrees with `Font::measure_text`
  (was a uniform `size * 0.5` per glyph).
- `TextBlob::unique_id()` returns a monotonic `u32` from a process-wide
  counter (was a pointer-address `usize`).
- `GlyphRun::bounds` uses the font's conservative bbox-based `top`/`bottom`
  extents instead of ascent/descent.
- Font metrics now match the FreeType port: `x_height`/`cap_height` are
  **positive**; `top`/`bottom` come from the font bounding box; `avg_char_width`
  from OS/2 `xAvgCharWidth` (fallback bbox width) and `max_char_width` from the
  bbox width; `underline_position` folds in the half-thickness (distance to the
  top of the stroke); negative line gap is clamped to 0.
- Glyph 0 (`.notdef`) is treated like any glyph: it uses its real `hmtx`
  advance, bounding box, and tofu-box outline (previously advance 0, empty
  bounds, no outline).
- `Font::glyph_path` applies `scale_x` and `skew_x` (Skia's
  `MakeTextMatrix`), consistent with `glyph_advance`.
- Shaper output negates HarfBuzz `y_advance`/`y_offset` (y-up → Skia y-down)
  and multiplies shaped x positions by `Font::scale_x`.
- `GlyphImage::top` is converted to y-down (negated bitmap-top bearing).
- `ParagraphBuilder::push_style`/`pop` maintain a real style stack; `pop`
  restores the previously pushed style rather than the default. Empty lines
  take their height from the paragraph's own style, not `Font::default()`.

### Changed (skia-rs-codec — conformance audit)
- PNG decode enables `EXPAND | STRIP_16`: paletted PNG-8, sub-8-bit
  grayscale, and `tRNS` chunks now decode correctly (to RGB(A)/8-bit gray),
  and 16-bit-per-channel PNGs strip to 8-bit instead of failing.
- Image encoders (PNG, JPEG, WebP, BMP) unpremultiply premultiplied input
  before writing, since every format stores straight alpha. Canvas-backed
  images (now `AlphaType::Premul`) round-trip correctly; a 50%-red pixel
  stored as `r == a == 128` encodes as unpremultiplied `(255,0,0,128)`.
- Standalone 32-bit `BI_RGB` BMPs are treated as **opaque** (`kBGRX`): the
  4th byte is padding and ignored. The alpha byte is only honored for
  BMP-in-ICO (matching `SkBmpCodec`).
- BMP `BI_BITFIELDS` (compression 3) now reads and applies the R/G/B/A
  channel masks (16- and 32-bpp); 16-bpp BMPs decode (default X1R5G5B5).
- GIF single-frame decode returns the **logical-screen** canvas size and
  composites the first frame at its left/top offset over a transparent
  background (was the bare, possibly-smaller first frame). `AnimatedImage`
  gains `canvas_width`/`canvas_height` (and `canvas_dimensions()`).
- Malformed ICO/BMP inputs now error instead of panicking or over-allocating:
  directory-entry offsets and embedded-image bounds are checked, header size
  and dimensions are validated (non-positive/absurd sizes rejected before
  allocation, `i32::MIN` height handled), and truncated pixel arrays are
  reported as incomplete.
- `Image::unique_id` and the default `ImageGenerator::unique_id` (plus
  `SolidColorGenerator`) draw from a monotonic atomic counter instead of a
  pointer address, so freed-then-reused memory cannot alias two images.
- `Image::make_scaled_with` filters in premultiplied space (premultiply →
  filter → unpremultiply) so color no longer bleeds out of transparent
  texels; nearest-neighbor sampling uses pixel centers
  (`floor((dst + 0.5)·scale)`).
- `LazyImage` concurrent generation blocks waiters on a condvar until the
  generating thread publishes its result (no "generation in progress"
  error); `peek_pixels` returns the cached pixmap when pixels are already
  generated (no decode side effect) and `None` otherwise.
- `LazyImage::read_pixels` and `GpuImage::read_pixels` return `false` without
  a partial copy when the destination cannot hold the whole image.
- WBMP format sniffing accepts multibyte width/height integers (dimensions
  larger than 127 pixels).
- JPEG dimension scanning handles all SOF markers (C0–C3, C5–C7, C9–CB,
  CD–CF) and skips standalone RST/SOI/EOI markers that carry no length
  payload.
- `DisposalMethod::Background` is documented as clear-to-**transparent**
  (never the GIF background color), matching `SkGifCodec`.

### Changed (skia-rs-gpu — conformance audit)
- Built-in solid/gradient/cover fragment shaders now output **premultiplied**
  color, and `blend_mode_to_state` derives per-mode **alpha** blend components
  from Ganesh's `gBlendTable` (color→alpha factor substitution) instead of a
  hardwired SrcOver alpha. Together these change the bytes written for
  translucent gradient/solid GPU fills to premultiplied form.
- The paint→GPU bridge reads **real gradient geometry and stops** (endpoints,
  radius, straight-alpha colors) via a new `Shader::as_any` downcast, instead
  of probing premultiplied `sample()` values.
- `PipelineKey` now distinguishes pipelines by every state that affects
  compilation (stencil/depth ops, blend operations + alpha, write mask,
  topology, cull mode, entry points, vertex formats); previously-colliding
  distinct pipelines no longer share a cache slot.
- Stencil-cover emits the closing fan triangle and supports inverse fill types
  (`Equal 0` cover over clip bounds); fill tessellation routes multi-contour
  and non-convex paths through stencil-cover so holes stay holes.
- Curve flattening is device-space (`set_view_matrix` scales tolerance to
  source space); subdivision is tolerance-driven up to `MAX_POINTS_PER_CURVE`
  rather than a small fixed cap, so magnified curves are smoother.
- Stroking honors join (miter with limit + bevel fallback) and cap
  (butt/square/round) styles via `StrokeStyle`.
- Gradient LUTs premultiply **after** sRGB encoding and sample at half-texel
  centers (no Repeat seam); sweep `t=0` is the +x axis (Skia
  `xy_to_unit_angle`).
- SDF textures pack **inside as high** (>128, edge at 128) per
  `SkDistanceFieldGen`, with a half-texel edge-distance correction.
- Image tiling handles tile modes per axis (a Clamp axis no longer tiles).
- Atlas: TooLarge accounts for padding; `uv_rect` insets a half texel;
  `compact` drops unplaceable entries instead of re-placing at stale
  coordinates; glyph eviction frees atlas regions and `GlyphBatch::validate`
  flags stale (bumped-generation) batches.
- wgpu: pipelines build from the shader's real bind-group layouts (auto
  layout); clear colors are linearized for `*UnormSrgb` targets; compute
  dispatches record a real `DispatchCompute` (never replayed as a draw);
  `ScissorRect::from_rect` clamps the box instead of sliding its edges.
- Removed undefined behavior in the Vulkan backend (`CString::from_raw` over a
  borrowed device-name array); Metal gates `Depth24Unorm_Stencil8` on device
  support and reports Tier1 argument buffers as available.

### Changed (skia-rs-svg — conformance audit)
- Presentation attributes (`fill`, `stroke`, `stroke-width`, `color`,
  `fill-opacity`, `stroke-opacity`, `fill-rule`, `stroke-linecap`,
  `stroke-linejoin`, `stroke-dasharray`, `stroke-dashoffset`) now **inherit**
  down the element tree via a presentation-context stack. The `fill: black`
  initial value lives at the render root, not on every node, so an element
  with no `fill` correctly inherits its ancestor's paint instead of drawing
  black. `SvgNode`'s inherited fields are now `Option` (unset = inherit) and
  `SvgPaint` gained `CurrentColor` and a `url(#id) <fallback>` form.
- `currentColor` resolves against the inherited `color` property (default
  black) instead of silently falling back to an unset paint.
- Percentage lengths resolve against the viewport per SVG 1.1 §7.10
  (`x`/width → viewport width, `y`/height → height, `r`/font-size →
  `sqrt(w²+h²)/√2`) rather than collapsing to a raw `0..1` fraction.
- Group/element `opacity` composites through a `saveLayer` (alpha), with the
  Skia leaf-node optimization applying it as paint alpha only for a single
  atomic draw (one of fill/stroke, no descendants). Overlapping content in a
  translucent group is no longer double-composited.
- `<polyline>` and `<polygon>` now **fill** by default (previously polyline
  rendered stroke-only); the fill closes the contour implicitly.
- `preserveAspectRatio` is honored (default `xMidYMid meet` uniform-scale +
  centering; `none` non-uniform; all align/meet/slice combinations), instead
  of an unconditional min-scale fit.
- Parsed `fill-rule` (even-odd), `stroke-dasharray`/`-dashoffset`,
  `stroke-linecap`, and `stroke-linejoin` are applied to the path/paint.
- objectBoundingBox gradients map through the bbox matrix composed as
  `bbox × gradientTransform`; radial OBB gradients are now correctly
  elliptical for non-square bounds.
- `<clipPath>` child transforms are honored for all shape kinds.
- `<use>` applies its `x`/`y` translation, and a depth guard prevents
  malformed reference cycles from overflowing the stack.
- CSS declarations apply in document/cascade order (ordered list, not
  `HashMap` iteration); `fill-opacity`/`stroke-opacity` multiply into the
  paint alpha instead of mutating the fill/stroke color.
- A missing `url(#id)` paint reference uses the grammar's fallback color when
  provided.
- SVG-in-OpenType glyph documents render in font units scaled by `ppem/upem`
  (via `render_svg_in_container`) instead of being stretched to the canvas.
- Path export subdivides conics into a quad spline
  (`SkConic::chopIntoQuadsPOW2`-equivalent) instead of emitting a single
  naive, weight-dropping quad.

### skia-rs-ffi / skia-rs-safe

- **Breaking:** `sk_clip_op_t` values now match upstream `SkClipOp`
  (`kDifference = 0`, `kIntersect = 1`) instead of the reversed mapping
  previously used; `sk_canvas_clip_rect`/`sk_canvas_clip_path` now take a
  raw `uint32_t` (decoded via `decode_clip_op`, rejecting out-of-range
  values) instead of a C enum passed by value, which was undefined
  behavior for any value outside the two valid discriminants.
  `sk_region_op_rect`'s `op` and `sk_patheffect_new_trim`'s `mode` are
  likewise raw `uint32_t` decoded with range checks instead of by-value
  Rust enums.
- **Breaking:** `decode_color_type` (used by `sk_surface_new_raster_with_info`)
  now matches upstream `SkColorType` numbering (`kRGB_888x = 5`,
  `kBGRA_8888 = 6`, …) instead of miscounting from index 5, and returns an
  error for any color type it doesn't recognize instead of silently
  falling back to RGBA8888.
- **Breaking:** `sk_paint_set_blend_mode` now decodes all 29 upstream
  `SkBlendMode` values (0-28) instead of only the first 15, returns `bool`
  (`false`, paint left unchanged) for an out-of-range mode instead of
  silently coercing to `SrcOver`, and gained a `sk_paint_get_blend_mode`
  counterpart.
- Fixed `WasmSurface::get_image_data` (wasm32): stopped swapping the R/B
  channels (the surface is RGBA, not BGRA — the swap silently corrupted
  every pixel's red/blue channels) and now unpremultiplies pixels before
  handing them to `ImageData`, which expects straight (unpremultiplied)
  alpha. `WasmSurface::get_pixels` was given the same unpremultiply
  treatment so it stays consistent with its "for ImageData" contract now
  that surfaces store premultiplied bytes.
- `sk_surface_read_pixels` unpremultiplies its output when the surface's
  declared alpha type is `Unpremul` (surfaces store premultiplied bytes
  internally, so the raw buffer no longer contradicts the declared info);
  `sk_surface_peek_pixels`, which hands back a borrowed premultiplied
  buffer, documents that and refuses `Unpremul`-typed surfaces.
- `sk_surface_lock_canvas` now actually enforces its documented one-lock-
  per-surface contract: a second lock while one is outstanding returns
  null, and `sk_surface_clear`/`sk_surface_draw_*` are no-ops while the
  surface is locked (previously both could run concurrently with a locked
  canvas, giving two independent mutable views of the same pixel buffer).
- Fixed undefined behavior in `sk_matrix_concat`, `sk_matrix_map_point`,
  `sk_matrix_invert`, `sk_matrix44_concat`, `sk_matrix44_map_point`, and
  `sk_matrix44_invert` when `result` aliases an input pointer (a supported,
  documented in-place usage): inputs are now copied out via `ptr::read`
  before anything is written through `result`, instead of forming
  simultaneous `&`/`&mut` references into the same memory.
- Recording-canvas handles (`sk_recording_canvas_t`) now carry a shared
  liveness flag from their owning `sk_picture_recorder_t`; calling any
  `sk_recording_canvas_*` function after the recorder has been deleted now
  returns an error/no-op instead of dereferencing freed memory.
- `sk_canvas_clear` now respects the canvas's current clip stack (routes
  through the same clip-aware canvas construction as the other draw
  calls) instead of clearing the whole buffer regardless of clip.
- `sk_version()` now reports the crate's actual `CARGO_PKG_VERSION`
  instead of a hardcoded `"0.1.0"`.
- `SkImageInfoABI`'s size assertion is now pointer-width aware (24 bytes on
  64-bit targets, 20 bytes on 32-bit) instead of unconditionally asserting
  24, and its docs no longer overclaim byte-for-byte binary compatibility
  with upstream `SkImageInfo` (which embeds a ref-counted `sk_sp` smart
  pointer, not a raw pointer).
- Corrected the `sk_refcnt_get_count`/`sk_refcnt_is_unique` documentation:
  the magic-tag check is a best-effort heuristic against non-refcounted
  pointers, not a memory-safety guarantee — the pointer must still be null
  or point to a valid allocation.
- Regenerated the stale, drifted root `include/skia-rs.h` (previously
  exposed types like `Paint`/`Path` as public opaque structs that
  `cbindgen.toml` excludes, and was missing most `sk_*` functions added
  since it was last hand-refreshed) so it matches the crate's current
  exports and compiles as C; added `crates/skia-rs-ffi/tests/header_up_to_date.rs`
  so `cargo test` catches future drift between the committed headers and
  the crate's actual exports.
- `skia-rs-safe` Android: `HardwareBufferFormat` no longer defines a
  nonexistent `R4G4B4A4_UNORM` variant (there is no
  `AHARDWAREBUFFER_FORMAT_R4G4B4A4_UNORM` in the NDK). `BitmapConfig`
  values now match the real `ANDROID_BITMAP_FORMAT_*` native constants
  instead of arbitrary sequential values. `HardwareBuffer::new` on Android
  now returns `None` (fails closed) instead of returning a fake `Some`
  that claimed a hardware buffer was allocated when no real
  `AHardwareBuffer_allocate` call was ever made.

### Changed (skia-rs-node)

- **Breaking:** `Surface.getPixels()` now returns straight
  (unpremultiplied) RGBA. Raster surfaces switched to premultiplied
  internal storage this release; `getPixels` unpremultiplies before
  returning so its documented straight-alpha contract (feeding
  `node-canvas` `ImageData`, PNG writers, etc.) is preserved. Translucent
  pixels are unaffected in value from a caller's perspective, but any code
  that relied on the transient premultiplied bytes should re-check.

### Changed (skia-rs-python)

- **Breaking:** `Surface.pixels()` now returns straight (unpremultiplied)
  RGBA, matching its documented contract and the parallel `skia-rs-node`
  change. Raster surfaces store premultiplied bytes internally this
  release; `pixels()` unpremultiplies before returning, so consumers
  feeding the buffer into NumPy/PIL/PNG writers keep correct colors for
  translucent pixels.

### Changed (skia-rs-core — conformance audit, Task 1)
- `Rect::is_empty` now reports empty for any NaN coordinate (matching
  `SkRect::isEmpty`), so NaN rects no longer survive `union`/`join`.
- `Rect::contains_rect` returns false when either rectangle is empty.
- `Rect::round`/`round_out`/`round_in` and `Size::to_isize_round` use Skia's
  rounding (half toward +∞) with saturating float→int casts; NaN and
  out-of-range values now saturate instead of becoming 0.
- `IRect::from_xywh` uses saturating addition for the right/bottom edges.
- `Matrix::invert` and `Matrix44::invert` use Skia's determinant thresholds
  (double precision; reject only near-zero/zero determinants and non-finite
  inverses); small-scale matrices such as `scale(0.005)` now invert.
- `Matrix44::pre_translate`/`post_translate`/`pre_scale`/`post_scale` had their
  pre/post semantics corrected to match `SkM44` (`preX` = `self * X`).
- `RRect::from_rect_xy`/`from_oval` sort inverted rects instead of panicking,
  scale oversized radii by a single aspect-preserving factor, and square all
  corners when either radius is ≤ 0.
- RGB565→RGBA8888 conversion replicates low bits, so full-scale channels map to
  255 (e.g. 565 white is now `#FFFFFF`, previously `#F8FCF8`).
- RGBA8888→Gray8 uses BT.709 luma coefficients (previously BT.601).
- Premultiplication (`premultiply_color`, `premultiply_in_place`) rounds via
  `SkMulDiv255Round` instead of truncating.
- Per-format alpha (un)premultiplication for `Argb4444`, `Rgba1010102`,
  `Bgra1010102`, and `R16G16B16A16Unorm` (previously corrupted by a generic
  4-byte-RGBA path); alpha-only formats are left unchanged.
- `ColorType::n32` returns `Rgba8888` on all platforms except Windows (`Bgra8888`),
  matching Skia's build-config selection rather than target endianness.
- `ColorType::has_alpha` returns false for the alpha-less `R16G16Unorm` and
  `R16G16Float` formats.
- `Region` canonicalizes to scanline order after `intersect` and `difference`
  (not just `union`), so equality, `is_rect`, `rect_count`, and iteration order
  match `SkRegion`.
- `ImageInfo::new` accepts zero dimensions as a legal empty info (still rejects
  negatives).

### Changed (skia-rs-path — conformance audit, Task 2)
- `Path::contains` accumulates signed winding (`SkPathPriv::Contains`): the
  Winding rule tests `w != 0`, EvenOdd tests parity, inverse fill types are
  XORed and short-circuit outside the (now inclusive) bounds, and every contour
  is implicitly closed for hit-testing.
- `Path::reverse` produces valid verb streams (`SkPathPriv::ReverseAddPath`) —
  no trailing `Move`, no spurious/doubled `Close`; one `Close` per closed contour.
- `Path::direction` uses the dominant-contour extreme-point cross test
  (`ComputeFirstDirection`); `add_rect`'s CW geometry now reports CW in y-down
  device space (previously reported CCW).
- `Path::is_rect` recognizes the crate's own `add_rect` output (Move + 3 Lines +
  Close) and rejects non-rectangular H/V staircases (`IsRectContour`).
- `Path::convexity` is per-contour and verb-aware (`ComputeConvexity`): any
  second contour is Concave; sign-change tests replace the fixed 0.001 threshold.
- `Path::bounds` returns empty bounds for any non-finite coordinate.
- `stroke_to_fill` strokes the closing segment of closed contours with a join at
  every vertex and emits the inner offset ring reversed, so a stroked rect filled
  with the Winding rule renders as a frame with an empty middle (was a filled
  slab); curves are flattened with error-driven subdivision and the correct conic
  form; zero-length contours emit a Round/Square cap dot.
- `PathBuilder`: after `close()`, a line/curve injects `moveTo(last_move)`;
  `current_point()` returns the subpath start after `close()`; repeated `close()`
  is a no-op; consecutive `move_to` overwrite the pending Move; `add_oval` uses
  four √2/2 conics; `add_arc` derives direction from the sweep sign and only
  takes the oval shortcut when the start angle is a multiple of 90°; SVG `arc_to`
  applies the x-axis-rotation to emitted geometry; zero-sweep arcs no longer
  produce NaN control points.
- SVG parser: smooth `S`/`T` reflection is gated on the previous command kind
  (`S` after C/S, `T` after Q/T); numeric data directly after `Z` is a parse
  error; the current point returns to the subpath start after `Z`.
- `PathMeasure::get_point_at`/`get_tangent_at` pin the distance into `[0, length]`
  (returning `None` only for NaN/empty); `get_segment` pins start/stop.
- `DashEffect` dashes the closing segment of a closed contour continuously.
- `CornerEffect` rounds the joint between the last and first segments of a closed
  contour (`SkCornerPathEffect`).
- `simplify` always runs the boolean-ops machinery so self-intersections and
  overlaps resolve (no Union-with-empty short-circuit).

### Changed (skia-rs-paint — conformance audit, Task 3)
- Blend modes Overlay/HardLight/SoftLight add the Porter-Duff edge terms
  `s·(1−da) + d·(1−sa)` outside the branch; SoftLight's dark-dst polynomial is
  the upstream `16m³ − 12m² + 3m` form; ColorDodge/ColorBurn general branches
  use the upstream `da` normalization (`BLEND_MODE(...)` in
  `SkRasterPipeline_opts.h`).
- `Paint::default()` now matches `SkPaint`: `stroke_width` is `0.0` (hairline,
  was `1.0`) and `anti_alias` is `false` (was `true`).
- `Paint::color32()` and `Paint::serialize()` round float color components to
  the nearest byte (0.5 → 128) instead of truncating.
- **`Shader::sample` now returns premultiplied colors** (Skia raster-pipeline
  convention), uniformly across ColorShader, gradients, image shaders, blend/
  compose shaders and runtime effects; `BlendMode::apply` receives premul
  inputs from BlendShader/ComposeShader as it requires.
- Gradient stop positions are pinned monotonic into [0, 1] (`SkTPin`) and a
  first stop above 0 acts as an implicit stop at t=0 carrying the first color
  (`SkGradientBaseShader::fFirstStopIsImplicit`); t below the first explicit
  stop no longer returns the last color.
- Two-point conical gradients pick the larger quadratic root when both
  interpolated radii are valid (upstream well-behaved case), and now honor
  `GradientFlags::INTERPOLATE_PREMUL`.
- `Alpha8` image sampling decodes as black-with-alpha `(0,0,0,a)`, not white.
- `ImageShader::sample` honors `SamplingOptions`: `FilterMode::Linear` does
  bilinear filtering (was always nearest-neighbor).
- Blur filters convert sigma to box radius via
  `SkBlurMask::ConvertSigmaToRadius` (`(sigma − 0.5)/0.57735`, three-box
  approximation) instead of truncating sigma — sigma 0.9 now blurs.
- `BlurMaskFilter` implements `BlurStyle` Solid (src ∪ blur), Outer
  (blur − src) and Inner (blur ∩ src) per `SkBlurMask`.
- `ColorFilterImageFilter` unpremultiplies, applies the color matrix in
  unpremul space, clamps and re-premultiplies (upstream
  `SkColorFilters::Matrix` default).
- `MatrixConvolutionImageFilter` honors its `tile_mode` (was always clamp)
  and, when `convolve_alpha` is false, convolves unpremultiplied RGB and
  re-premultiplies with the original alpha.
- `TileImageFilter` fills only `dst_rect`, leaving the rest of the buffer
  untouched.
- Runtime effect uniforms pack tightly (offset += size, 4-byte granularity,
  no 16-byte alignment) per `SkRuntimeEffect.cpp`; child declarations
  (`uniform shader s;`) are children only — excluded from `uniforms()` and
  `uniform_size()`.
- SkSL: method-style calls parse on any postfix expression and
  `child.eval(coord)` samples the bound child shader in the interpreter;
  multi-component swizzle assignment (`c.rgb *= 0.5`) works; matrix±matrix,
  matrix·scalar, scalar·matrix, vector·matrix and matrix/scalar arithmetic
  are implemented (previously collapsed to 0); float division/modulo by zero
  follow IEEE (±inf/NaN); `&`, `|`, `^`, `<<`, `>>` are wired into the GLSL
  precedence chain and `half(x)` parses as a constructor.

### skia-rs-pdf
- **Breaking (API):** `PdfCanvas::draw_text` and `draw_text_with_font` now
  return `Result<(), PdfError>` instead of `()`. Conditions that previously
  panicked are now recoverable errors: drawing through a Type0/CID font
  (whose live per-glyph CID emission is not yet implemented) and drawing
  with no font selected both return `Err(PdfError::Unsupported)`. A font
  index out of range remains a `debug_assert!` (programmer error — a valid
  index only ever comes from the canvas's own font manager). Callers must
  now handle or propagate the `Result`.
- **Breaking (visual):** fixed text rendering upside-down — the PDF page
  CTM's `1 0 0 -1 0 height` y-flip was never compensated for glyph runs,
  so every drawn string rendered mirrored. Text now sets the text matrix
  to `1 0 0 -1 x y Tm` per upstream `SkPDFDevice::GlyphPositioner`.
- **Breaking (visual):** fixed images rendering vertically flipped —
  `draw_image` now emits the `setScale(1,-1); postTranslate(0,1)`
  counter-flip (`w 0 0 -h x (y+h) cm`) before placement, matching
  `SkPDFDevice::internalDrawImageRect`.
- **Breaking:** non-ASCII text drawn against a simple (Type1/TrueType)
  font is now encoded as single-byte WinAnsiEncoding bytes instead of an
  (invalid, per PDF 32000-1) UTF-16BE hex string; characters outside
  WinAnsi fall back to `?` until per-run Type0 font switching exists.
- **Breaking:** `Path` fill type is now honored when filling/stroking —
  `EvenOdd`/`InverseEvenOdd` paths emit `f*`/`B*` instead of always
  `f`/`B` (nonzero winding).
- Fixed ToUnicode CMap codespace for simple fonts: declares a 1-byte
  codespace (`<00> <FF>`) with 2-hex-digit `bfchar` source codes instead
  of a 2-byte range with 4-digit codes that didn't match the actual
  content-stream byte.
- Type0 (CID) fonts now emit a proper `/DescendantFonts` array
  (`CIDFontType2` with `/CIDSystemInfo`, `/CIDToGIDMap /Identity`, `/W`)
  per PDF 32000-1 §9.7.6, instead of a Type0 dict with no glyph source.
  New `PdfFont::truetype_cid` / `PdfFontManager::register_truetype_cid`.
  Note: only the `/DescendantFonts` *structure* is emitted; drawing text
  through a Type0 font fails closed (the simple-font 1-byte draw path is
  incompatible with Identity-H CID encoding) until per-glyph CID emission
  lands.
- Symbol/ZapfDingbats standard fonts now omit `/Encoding` so readers use
  the font's built-in symbolic encoding, instead of incorrectly
  declaring `/Encoding /StandardEncoding` (which has no entries for
  their glyph names).
- `ExtGraphicsState::cache_key` now covers `soft_mask`, `alpha_is_shape`,
  `text_knockout`, and both overprint flags, fixing a bug where two
  distinct ExtGStates differing only in those fields were wrongly
  deduplicated into one cached `/ExtGState` object.
- PDF/A OutputIntents now embed a real, valid sRGB ICC v2.1 profile
  (`assets/srgb-v2.icc`) instead of a 9-byte placeholder string that
  wasn't parseable ICC data at all.

### skia-rs-skottie

Conformance-audit fixes for the Lottie player — most real Lottie files
previously rendered blank or static:

- `as_vec2()` now accepts `Vec3` values (Bodymovin exports 3-component
  position/anchor arrays)
- Bezier path keyframes (`{"i","o","v","c"}`) parse into real
  `KeyframeValue::Path` geometry and interpolate point-wise; `"sh"`
  shapes and masks now produce real geometry instead of empty paths
- Group `"tr"` transform items parse into a real `Transform`
  (anchor/position/scale/rotation/skew/opacity, animated) and apply to
  the group's children; group opacity multiplies
- Stroke dash arrays (`"d"`) no longer collide with the shape
  `direction` field (now a `DirectionOrDash` union); dashed strokes
  parse and render via `DashEffect`
- Layer transform/opacity/masks now evaluate at the unadjusted
  composition frame; only precomp **content** gets the `st`/`sr`/`tm`
  remap, matching upstream `Layer.cpp`/`PrecompLayer.cpp` — behavior
  change: non-precomp layers with `st`/`sr` set (previously
  misapplied) no longer shift
- `"sr"` (stretch) and `"tm"` (time remap) parse and apply to precomp
  content: `(t - st) / sr`, with `tm` (seconds) overriding when present
- A trailing `{"t":N}`-only keyframe now inherits the previous
  keyframe's value instead of resetting to 0
- Fill rule `"r"` (2 = even-odd) parses and sets the path's fill type
- Mask modes implemented via real polygon boolean ops: Add unions,
  Subtract subtracts, Intersect intersects; `inv` and the first-mask
  source-mode flip are honored (previously all masks behaved as a
  plain intersect clip regardless of mode)
- Layer parenting composes the parent transform chain (cycle-guarded)
  — previously parent references were ignored entirely
- Precomp layers guard against self-referential/cyclic `refId` nesting
  (bounded recursion depth) instead of overflowing the stack
- Trim paths (`s`/`e`/`o`/`m`) implemented via path measure, matching
  upstream start/stop/offset/inverted resolution (previously a no-op);
  `m:1` ("Simultaneously", upstream `kParallel`) trims each shape
  independently and `m:2` ("Individually", `kSerial`) merges all
  geometry and applies one trim across the combined length, per
  `AttachTrimGeometryEffect`
- Track mattes (`td`/`tt`): `tt` selects alpha (1), alpha-inverted (2),
  luma (3), or luma-inverted (4) masking from the matte source (explicit
  `tp` index, or the immediately preceding layer); `td` hides the source
  from the main render list while still rendering it as the matte input.
  Compositing matches upstream `sksg::MaskEffect::onRender` (outer
  `save_layer` collects coverage — luma via a BT.709 luma-to-alpha color
  filter — then an inner `SrcIn`/`SrcOut` `save_layer` composites the
  consumer's content); an invisible matte source contributes zero
  coverage (consumer fully masked out, or fully shown for inverted modes)
- `ti`/`to` spatial bezier position interpolation: position keyframes
  with spatial tangents interpolate along the cubic motion path
  `(v + to) -> (v_next + ti)` by arc length (via `PathMeasure`), using
  the eased factor as the arc-length fraction, matching upstream
  `Vec2KeyframeAnimator`; also applied to 3-component `Vec3` positions
  (bezier on x/y, z linear)
- Gradient fills/strokes parse `g` (stop count + interleaved
  pos/rgb[+alpha]), `s`/`e`, and `t` (linear/radial with highlight
  focal point) and build a real gradient shader (previously a flat
  gray placeholder)
- Skew is now `Skew(tan(-radians(pin(sk, -85, 85))))` (negated,
  pinned), matching upstream `Transform.cpp`
- Rounded-rect corners use circular-arc cubic beziers instead of a
  quadratic approximation, and respect `"d"` (CW/CCW) winding

Not implemented in this pass (tracked as follow-ups): mask
opacity/feather soft-alpha compositing (masks with opacity < 100% or a
feather currently apply as a hard clip — combining Lottie's multi-mask
per-mode boolean stack in coverage/alpha space is a materially larger
change than the single-source track-matte compositing above).

## [0.2.6] - 2026-04-26

Phase 7 complete: resolved every remaining deferral across the
workspace's 10 crates. The substantial items from earlier phases
(boolean ops, ICC profile parsing, TTF subsetting, CSS Color Level
4, COLR v1, RAW demosaic, multi-backend GPU executors, expanded
FFI surface) all landed with real implementations and tests.

### Added (skia-rs-path — 14/14 now resolved)
- Correct polygon boolean ops via the geo crate's sweep-line
  (Difference/Intersect/Xor/Union) — handles concave shapes, holes,
  partial overlaps correctly (GAP-C4, GAP-C5)
- Path::length uses adaptive curve flattening instead of control-
  polygon approximation (GAP-N2)
- Path::contains honors conic weights and uses adaptive flattening
  (GAP-N3)

### Added (skia-rs-core — 12/12 now resolved)
- IccProfile::from_bytes parses rXYZ/gXYZ/bXYZ + rTRC tag table to
  build a real ColorSpace; falls back to sRGB for unsupported tags.
  Display P3 and Adobe RGB profiles now round-trip correctly (GAP-C1)
- CSS Color Level 4: lab(), lch(), oklab(), oklch(), hwb(), and
  color(space) with srgb/srgb-linear/display-p3 support. Out-of-
  gamut values clamped. Slash-separator alpha per spec.

### Added (skia-rs-pdf)
- Byte-level TrueType subsetting (pure-Rust glyf/loca pruning).
  Measured 14-32% size reduction on Roboto and Noto Serif drawing
  "Hello, World!". Composite glyph dependency resolution, checksum
  preservation, /Length1 invariant. (GAP-C3 follow-up)

### Added (skia-rs-text — 14/14 now resolved, no follow-ups)
- COLR v1 typed paint data on ColorGlyphLayer: GlyphPaint::Solid /
  LinearGradient / RadialGradient / SweepGradient with per-layer
  transform, clip, and composite mode. Canvas integration deferred
  to consumers.
- skia_rs_svg::glyph_svg_to_dom: decompress+parse SVG-in-OpenType
  bytes (gzip magic auto-detection)

### Added (skia-rs-codec — 13/13 now resolved)
- demosaic_bayer_rggb: bilinear Bayer demosaic for 16-bit raw data
- AnimatedImage / AnimationFrame / LoopCount / DisposalMethod /
  BlendMethod types; GifCodec::decode_animated walks multi-frame
  GIF streams with per-frame delays
- PNG and JPEG decoders populate ImageInfo.color_space from iCCP /
  APP2-ICC chunks via IccProfile::from_bytes

### Added (skia-rs-gpu — 14/14 now resolved)
- OpenGlContext / VulkanContext / MetalContext gain new_wgpu_executor
  that delegates to wgpu configured with the specific Backends
  mask. CommandBuffer + RenderPipelineDescriptor flow through the
  same abstraction across all four backends.

### Added (skia-rs-ffi)
- Expanded API surface 126 → 181 functions. New primitives:
  sk_canvas_clip_rect/path, sk_canvas_save_layer,
  sk_canvas_draw_text_blob, sk_matrix44_t, sk_colorspace_t,
  sk_textblob_t, sk_picture_recorder_t, sk_picture_t,
  sk_region_t, sk_patheffect_t (Dash + Trim)
- Regenerated include/skia_rs.h via cbindgen

### Changed (skia-rs-paint)
- Paint gains path_effect field and getters/setters
- Canvas::draw_path applies Paint::path_effect before rasterization
  (required for dashed strokes to work end-to-end in FFI)

### Fixed
- ShaderError gained impl std::error::Error so it integrates with
  the workspace error convention
- sk_path_iter_next guards bounds before indexing — malformed paths
  return SK_PATH_VERB_DONE instead of panicking (still caught by
  catch_panic but now explicitly handled)

### Cumulative workspace status (after v0.2.6)
- skia-rs-core: 12/12 ✅
- skia-rs-path: 14/14 ✅
- skia-rs-paint: 31/31 ✅
- skia-rs-canvas: 22/22 ✅
- skia-rs-text: 14/14 ✅
- skia-rs-codec: 13/13 ✅
- skia-rs-ffi: 12/12 (Priority 1+2 of scope-follow-up resolved;
  RuntimeEffect + GPU + SVG/PDF/Skottie FFI + CI C-link harness
  remain as separate efforts)
- skia-rs-svg: 13/13 ✅
- skia-rs-pdf: 14/14 ✅
- skia-rs-gpu: 14/14 ✅

### Test count
- skia-rs-core: 79 → 90
- skia-rs-path: 50 → 57
- skia-rs-text: 23 + 34 → 33 + 34
- skia-rs-codec: 47 → 56
- skia-rs-svg: 39 → 46
- skia-rs-pdf: 62 → 71
- skia-rs-gpu: 104 → 128 (with all features)
- skia-rs-ffi: 28 → 44
- Workspace total: ~735 → 802+, 0 failures

## [0.2.5] - 2026-04-25

Phase 6 complete: audited and completed the remaining six crates
(text, codec, ffi, svg, pdf, gpu). 80 gaps across six GAPS.md files;
all addressed with explicit resolution or documented deferrals.

### Added (skia-rs-text)
- Real Font::metrics from hhea/OS/2/post tables (replaced hardcoded approximations)
- Paragraph::layout routes through functional rustybuzz Shaper (was ad-hoc glyph mapping)
- Per-span style preservation via LineFragment
- Real glyph intercepts with de Casteljau flattening
- Color font table parsing (COLR v0/v1 layers, CBDT/CBLC/sbix/bdat, SVG-in-OpenType bytes, palette access)
- FontMgr::make_from_data, make_from_file, character-coverage matching
- GlyphRun bounds from real advances

### Added (skia-rs-codec)
- Image::read_pixels format conversion via skia_rs_core::convert_pixels
- Image::make_with_filter applies real ImageFilter from skia-rs-paint
- GpuImageBackend trait defining upload/read_back/release contract
- EncodedImageGenerator caches decoded image and reports real info
- SamplingOptions::{Nearest, Linear} and Image::make_scaled_with bilinear
- Fixed WebP RGB→RGBA decode bug (surfaced by new round-trip tests)

### Added (skia-rs-ffi)
- Panic catching wraps every exported sk_* function (soundness fix)
- Tag-validated RefCounted<T> rejects untagged pointers
- sk_init(major, minor) + sk_is_initialized() for runtime ABI check
- Expanded API: sk_canvas_t, sk_image_t, sk_typeface_t/sk_font_t,
  sk_shader_t, sk_colorfilter_t, sk_maskfilter_t, sk_imagefilter_t,
  gradient constructors, blur/saturation/matrix filters, image I/O,
  PNG encode, surface read_pixels, path iteration, matrix helpers
- cbindgen-driven include/skia_rs.h header and examples/draw_rect.c

### Added (skia-rs-svg)
- <text> element renders real glyph outlines via skia-rs-text
- Gradient url(#id) references resolved through Defs symbol table
- Gradient <stop> parsing from attrs or style; spread + transform
- CSS Stylesheet applied during render tree-walk
- Replaced hand-rolled XML parser with roxmltree (entities, CDATA,
  namespaces, text content all fixed)
- <image> data: base64 decode via skia-rs-codec
- <clipPath> dispatch via canvas.clip_path
- Extended color parsing (3/4/6/8-digit hex, rgb/a, hsl/a, ~140 CSS3 names)
- Extended length units (px/pt/pc/em/rem/ex/ch/vw/vh/vmin/vmax/cm/mm/in/%)

### Added (skia-rs-pdf)
- PdfDocument wires PdfFontManager, PdfImageManager, TransparencyManager
  so the Resources dict actually contains /Font, /XObject, /ExtGState
- Per-page used_fonts/used_images/used_ext_gstates tracking
- Real TrueType metrics from ttf_parser::Face (ascender/descender/
  italic_angle/cap_height/x_height/bbox/per-code widths)
- FNV-1a subset-prefix tag on BaseFont; FontFile2 stream emission
- PDF/A validation wired into write_to with XMP metadata + OutputIntent
- ExtGState registration for alpha < 1 or non-Normal blend mode
- set_alpha/set_blend_mode/draw_image/draw_text_with_font methods
- Conic flattening via skia_rs_path::flatten::flatten_conic_adaptive
- ToUnicode CMap from recorded used_chars (surrogate-pair aware)

### Added (skia-rs-gpu)
- WgpuExecutor + WgpuPipelineCache consume CommandBuffer + RenderPipelineDescriptor
- Paint→pipeline bridge (paint_bridge.rs): PipelineSelection, BlendMode→BlendState, uniform packing
- Ear-clipping triangulator replaces fan (handles concave correctly)
- Adaptive conic flattening in tessellation
- WgpuStencilSurface with full depth/stencil translation (wires stencil-cover algorithm)
- Naga WGSL validation in shader compilation
- Felzenszwalb-Huttenlocher O(n) SDF distance transform
- Atlas compact() + free()
- MSAA resolve path in read_pixels

### Fixed
- All six crates: GAPS.md annotated with per-gap Status lines

### Test counts
- skia-rs-text: 19 → 57
- skia-rs-codec: 26 → 47
- skia-rs-ffi: 13 → 28
- skia-rs-svg: 21 → 39
- skia-rs-pdf: 27 → 62
- skia-rs-gpu: 77 → 104 (default), 78 → 115 (wgpu)
- **Workspace total: 695 → 718+ tests, 0 failures**

### Deferred (documented in per-crate GAPS.md)
- Text: COLR v1 gradients/transforms, SVG-in-OpenType rasterization
- Codec: RAW demosaic (needs color-pipeline library), ICC profile chain
- FFI: full API surface expansion (text blobs, codec streaming, runtime effects, matrix44, picture, GPU FFI, SVG/PDF FFI)
- SVG: CIE-lab/oklch color spaces (upstream color-management)
- PDF: byte-level TTF subsetting, external veraPDF validation in CI
- GPU: OpenGL/Vulkan/Metal executors (wgpu path is fully functional), real-GPU CI setup

## [0.2.4] - 2026-04-25

### Added (skia-rs-canvas)
- **Canvas unified via Backing enum**: `Canvas<'a>` now carries
  `Backing::Raster(&mut PixelBuffer) | Recording(&mut Vec<DrawCommand>) | Null`.
  All 11 critical draw methods now dispatch via match and render correctly.
  Picture playback works end-to-end with pixel-identical round-trip (C-1..C-7)
- **ClipStack-based clip**: Canvas clip is now full `ClipStack` with
  Difference ops, AA, and path clipping (C-8, C-9, N-1)
- **draw_points with PointMode**: Points/Lines/Polygon modes (C-4)
- **save_layer offscreen composition**: allocates per-layer buffer,
  composites back on restore with paint alpha + blend mode, nests (C-10)
- **Barycentric color interpolation in draw_vertices**: per-vertex
  Gouraud shading for Triangles/Strip/Fan (N-5)
- **draw_image_lattice + draw_atlas + draw_patch**: real implementations
  dispatching to draw_image_rect / draw_vertices
- **Coons patch draw_patch**: full bicubic surface with boundary-curve
  evaluation and optional corner color interpolation
- **Real glyph outlines in text rendering** via ttf-parser (N-6):
  - New `Font::glyph_path()` returns a Path with screen-space scaling
  - Real `cmap` and `hmtx` parsing in skia-rs-text Typeface
  - `Canvas::draw_string`, `draw_text_blob`, `draw_glyphs` now render
    actual character shapes, not rectangles

### Changed (skia-rs-canvas)
- `Surface::canvas()` now returns a functional raster Canvas (was a stub)
- `RasterCanvas` is a deprecated type alias for `Canvas<'a>` (migration path)
- SSE4.1 `fill_span_blend` dispatch disabled — fell back to scalar due
  to incorrect per-channel alpha handling. AVX2 and NEON paths unchanged.

### Fixed (skia-rs-canvas)
- `ClipStack::clip_rect_aa` now intersects both region and mask in the
  `RegionAndMask` branch (N-4)
- `draw_vertices` flat-shade fallback preserved when no colors provided

### Tests (skia-rs-canvas)
- Test count grew from 39 to 103 in skia-rs-canvas
- New pixel-level round-trip tests for Picture playback (Circle, Path,
  Oval, Arc, RoundRect, Line, ClipRect, Scale)
- Matrix stack, SaveLayerRec, RSXform, FilterMode, PointMode coverage

## [0.2.3] - 2026-04-25

### Added (skia-rs-paint)

- **Full filter pipeline**: Paint now carries `mask_filter`, `color_filter`,
  and `image_filter` fields with getter/setter pairs (GAP-C1)
- **BlendMode::apply** for all 29 blend modes — Porter-Duff (Clear/Src/Dst/
  SrcOver/DstOver/SrcIn/DstIn/SrcOut/DstOut/SrcATop/DstATop/Xor/Plus/Modulate),
  separable (Screen/Overlay/Darken/Lighten/ColorDodge/ColorBurn/HardLight/
  SoftLight/Difference/Exclusion/Multiply), and non-separable HSL
  (Hue/Saturation/Color/Luminosity) (GAP-C6)
- **All shader sample() implementations**: LocalMatrixShader, BlendShader,
  ComposeShader, TwoPointConicalGradient, PerlinNoiseShader, ImageShader
  (with pixel data) (GAP-C3/C4/C5/C7/C8)
- **MaskFilter::apply_mask** for separable box-blur approximation of
  Gaussian blur (GAP-N3)
- **ImageFilter::apply** for all 14 concrete filter types: Blur, DropShadow,
  Morphology, ColorFilter, DisplacementMap, Lighting, Compose, Merge,
  Offset, MatrixConvolution, Tile (and three multi-input types with
  documented limitations) (GAP-N4/N5/N6)
- **SkSL tree-walking interpreter**: RuntimeShader::sample and
  RuntimeColorFilter::filter_color now evaluate SkSL at runtime with
  full Stmt/Expr coverage and approximately 35 built-in functions (GAP-C9/C10)
- **Full WGSL code generation**: every Stmt and Expr variant now emits
  valid WGSL (GAP-C11)
- **Dedicated MSL code generation**: separate emitters using MSL type
  syntax (float4, discard_fragment, etc.) (GAP-C12)
- **SPIR-V compilation**: compile_to(SpirV) and compile_to_spirv() via
  naga WGSL to SPIR-V path (GAP-N9)
- **SkSL semantic validation**: type checking, scope resolution, arity
  checks, return-type validation, builtin signatures (GAP-N10)
- **SkSL preprocessor**: #define, #undef, #ifdef, #ifndef, #else, #endif
  with whole-identifier text substitution (GAP-N11)
- **SkSL layout qualifier parsing**: layout(color) uniform and similar
  annotations now parse cleanly (GAP-N11)
- **ColorMatrixFilter convenience constructors**: brightness, contrast,
  hue_rotate, invert, sepia, grayscale (GAP-N1)
- **EffectKind entry-point validation**: main(vec2)->vec4 for Shader,
  main(vec4)->vec4 for ColorFilter, main(vec4,vec4)->vec4 for Blender
  (GAP-N8)
- **RuntimeEffect compilation caches**: GLSL/WGSL/MSL/SPIR-V results
  cached via OnceLock (GAP-N7)
- **Paint serialization** now round-trips shader, mask_filter, color_filter,
  and image_filter (GAP-C2)

### Changed (skia-rs-paint)

- GradientFlags now uses the bitflags crate (GAP-N2)
- GradientFlags::INTERPOLATE_PREMUL flag is honored in gradient
  interpolation (GAP-N2)
- RuntimeEffectError now uses thiserror derive (GAP-N12)

### Tests (skia-rs-paint)

- Test count grew from 17 to 145+ across skia-rs-paint
- Added property-based tests via proptest for blend mode finiteness
  and serialization round-trips
- All 31 audit gaps have test coverage

## [0.2.2] - 2026-04-25

### Added (skia-rs-path)

- **PathMeasure fully implemented**: `compute_lengths`, `get_point_at`,
  `get_tangent_at`, `get_matrix_at`, `get_segment`, `contour_count`,
  `contour_length` now functional (GAP-C1)
- Adaptive curve flattening utilities (`flatten_quad_adaptive`,
  `flatten_cubic_adaptive`, `flatten_conic_adaptive`) in internal
  `flatten` module
- `StrokeJoin::Round` now generates actual arc segments instead of a
  straight-line midpoint approximation (GAP-N7)
- `Path::tight_bounds()` now computes from quadratic and cubic curve
  extrema, not control points (GAP-N1)
- `Path::is_oval()` verifies cardinal-point endpoint geometry rather
  than only counting verb types (GAP-N4)
- `Path::convexity()` result is now cached via `AtomicU8` for repeat
  calls — Send+Sync compatible (GAP-N5)

### Fixed (skia-rs-path)

- `TrimEffect::apply` now extracts the actual sub-segment using
  `PathMeasure::get_segment` (GAP-C2). `Path1DEffect` (GAP-C3)
  auto-fixed by the same PathMeasure implementation.
- `DashEffect` now flattens curves before applying dash intervals,
  allowing dash transitions mid-curve (GAP-C6)
- `stroke_to_fill` tracks `is_closed` per contour, fixing multi-contour
  paths with mixed open/closed states (GAP-N8)
- Conic weight is now honored in `path_to_polygons` via the
  rational-quadratic evaluator (GAP-N6)
- Removed unused dependencies (`thiserror`, `arrayvec`, `proptest`)
- Cleaned up compiler warnings (unused `Verb` import, unnecessary `mut`)

### Known Limitations (skia-rs-path)

- Boolean operations (`PathOp::Difference`, `Intersect`, `Xor`) still
  have known correctness issues for non-convex inputs and partial
  overlaps. Tracked as GAP-C4 and GAP-C5. Limitations documented in
  the public rustdoc. Planned for a future release with a proper
  polygon-clipping algorithm (Weiler-Atherton or sweep-line).
- `Path::length()` and `Path::contains()` use control-polygon
  approximations for curves. Acceptable for typical use; tracked for
  incremental improvement.

## [0.2.1] - 2026-04-25

### Fixed - skia-rs-core

- `Matrix::map_point` now guards against divide-by-zero in perspective transforms (GAP-C4)
- `Region::contains_rect` correctly handles rects spanning multiple components (GAP-C2)
- `Region::union` merges overlapping rectangles to prevent unbounded growth (GAP-C3)
- `Matrix::skew` uses raw skew factors matching Skia's API (GAP-N1)
- `Matrix::invert` uses f32-appropriate singularity threshold (GAP-N5)
- `RRect::from_rect_xy` clamps radii to half-dimensions (GAP-N2)

### Added - skia-rs-core

- `Matrix44::ortho_checked` and `perspective_checked` variants returning `Option` (GAP-N4)
- `Matrix44::get`/`set` now have explicit bounds-check messages (GAP-N3)
- `convert_pixels` handles alpha type conversion (Premul ↔ Unpremul) (GAP-N6)
- Documented limitation in `IccProfile::from_bytes` regarding non-sRGB profiles (GAP-C1)

### Removed - skia-rs-core

- Orphan source files `matrix.rs` and `scalar.rs` (dead code) (GAP-C5, GAP-N7)

### Known Limitations - skia-rs-core

- `IccProfile::from_bytes` does not yet parse tag tables; non-sRGB profiles will
  report incorrect color space metadata. Tracked as GAP-C1, deferred to a
  future release for full ICC support.

## [0.1.0] - 2026-01-02

### 🎉 Initial Release

The first public release of skia-rs, a pure Rust implementation of the Skia 2D graphics library.

### Added

#### Core Types (`skia-rs-core`)
- `Point`, `IPoint` - 2D point types with arithmetic operations
- `Rect`, `IRect` - Rectangle types with intersection, union, and containment
- `RRect` - Rounded rectangle with per-corner radii
- `Matrix` - 3x3 transformation matrix with all standard operations
- `Matrix44` - 4x4 transformation matrix for 3D graphics
- `Color`, `Color4f` - 32-bit and floating-point color types
- `ColorSpace` - sRGB and linear color space support
- `ImageInfo`, `Pixmap`, `Bitmap` - Pixel storage and metadata
- `Region` - Complex clipping region with boolean operations
- ICC profile support for color management

#### Path System (`skia-rs-path`)
- `Path` - Complete path representation with all verb types
- `PathBuilder` - Fluent API for path construction
- `PathMeasure` - Path length and position calculations
- `PathOps` - Boolean operations (union, intersect, difference, xor)
- `PathEffect` - Dash, corner, discrete, trim effects
- SVG path parsing with full command support
- Arc approximation using cubic Bézier curves

#### Paint & Effects (`skia-rs-paint`)
- `Paint` - Full paint properties (color, stroke, anti-alias, etc.)
- `BlendMode` - All Porter-Duff and advanced blend modes
- `Style` - Fill, stroke, and stroke-and-fill styles
- Shaders:
  - `ColorShader` - Solid color
  - `LinearGradient`, `RadialGradient`, `SweepGradient` - Gradient fills
  - `TwoPointConicalGradient` - Two-point conical gradients
  - `ImageShader` - Image-based shaders
  - `BlendShader`, `ComposeShader` - Shader composition
  - `PerlinNoiseShader` - Procedural noise
- Color filters: matrix, lighting, blend mode
- Mask filters: blur, shader-based, table/gamma
- Image filters: blur, drop shadow, morphology, displacement, lighting, convolution

#### Canvas & Drawing (`skia-rs-canvas`)
- `Surface` - Drawing target with pixel storage
- `Canvas` - Full drawing API with save/restore stack
- Software rasterizer with anti-aliased rendering
- Drawing operations:
  - Shapes: rect, round rect, oval, circle, arc, path
  - Lines and points
  - Images with various sampling options
  - Text (via text crate integration)
- Clipping: rect and path-based
- Transformations: translate, rotate, scale, skew, concat
- `Picture` and `PictureRecorder` for recording/playback

#### Text (`skia-rs-text`)
- `Typeface` - Font face abstraction
- `Font` - Font with size and style properties
- `FontMetrics` - Font measurement data
- `TextBlob`, `TextBlobBuilder` - Positioned glyph runs
- `FontMgr` - Font enumeration and matching
- `Paragraph`, `ParagraphBuilder` - Rich text layout
- Text shaping via rustybuzz integration

#### Image Codecs (`skia-rs-codec`)
- `Image` - Immutable image with pixel access
- PNG encoding and decoding
- JPEG encoding and decoding
- GIF encoding and decoding
- WebP encoding and decoding
- Automatic format detection

#### GPU (`skia-rs-gpu`)
- wgpu backend foundation (in progress)
- `WgpuContext` - GPU context management
- `WgpuSurface` - GPU-backed surfaces
- `WgpuTexture` - Texture management

#### SVG (`skia-rs-svg`)
- SVG DOM parsing
- Basic element support (rect, circle, ellipse, path, etc.)
- Style attribute parsing

#### PDF (`skia-rs-pdf`)
- `PdfDocument` - PDF document creation
- `PdfPage` - Page management
- `PdfCanvas` - Drawing to PDF

#### FFI (`skia-rs-ffi`)
- C-compatible bindings for core types
- Opaque pointer-based API
- Static and dynamic library outputs

#### Safe API (`skia-rs-safe`)
- Unified re-export of all crates
- Feature flags for optional components
- High-level ergonomic API

### Performance

- Optimized software rasterizer achieving 68x speedup for rectangle fills
- SIMD-friendly memory layouts
- Minimal allocations in hot paths
- Comprehensive benchmark suite

### Testing

- Unit tests for all public APIs
- Property-based testing with proptest
- 17 fuzz targets covering major subsystems
- CI/CD with GitHub Actions

### Documentation

- Rustdoc for all public items
- Example code in documentation
- Benchmark documentation (`BENCHMARK.md`)


[0.1.0]: https://github.com/quinnjr/skia-rs/releases/tag/v0.1.0
[0.3.0]: https://github.com/quinnjr/skia-rs/compare/v0.2.7...v0.3.0
[0.4.0]: https://github.com/quinnjr/skia-rs/compare/v0.3.0...v0.4.0
[0.5.0]: https://github.com/quinnjr/skia-rs/compare/v0.4.0...v0.5.0
[0.5.1]: https://github.com/quinnjr/skia-rs/compare/v0.5.0...v0.5.1
[0.6.0]: https://github.com/quinnjr/skia-rs/compare/v0.5.1...v0.6.0
[Unreleased]: https://github.com/quinnjr/skia-rs/compare/v0.6.0...HEAD

