# skia-rs: Pure Rust Skia Clone

> **Mission:** Build a 100% Rust implementation of Skia with complete API compatibility and C FFI bindings for drop-in replacement capability.

---

## 🚀 v0.1.0 Release Preparation

### Release Checklist

- [x] **Package Metadata**
  - [x] All crates have proper `description`, `license`, `repository`, `homepage`
  - [x] Keywords and categories added for crates.io discoverability
  - [x] README.md files for each crate

- [x] **Documentation**
  - [x] Main README.md with getting started, examples, and feature overview
  - [x] CHANGELOG.md with v0.1.0 release notes
  - [x] CONTRIBUTING.md with development guidelines
  - [x] Rustdoc for all public APIs (builds successfully)

- [x] **Licensing**
  - [x] LICENSE-MIT file
  - [x] LICENSE-APACHE file
  - [x] Dual-license declared in Cargo.toml

- [x] **Quality**
  - [x] All crates build without errors
  - [x] All tests pass
  - [x] Clippy warnings reviewed
  - [x] Documentation builds

- [ ] **Publishing** (the release workflow now does this on a `v*` tag with
      Trusted Publishing; these are the manual steps it replaces)
  - [ ] Create git tag `v0.1.0`
  - [ ] Publish crates in dependency order (the release workflow and
        `./scripts/publish.sh --execute` both do this, skipping versions that
        are already on crates.io):
    1. `cargo publish -p skia-rs-core`
    2. `cargo publish -p skia-rs-path`
    3. `cargo publish -p skia-rs-paint`
    4. `cargo publish -p skia-rs-text`
    5. `cargo publish -p skia-rs-codec`
    6. `cargo publish -p skia-rs-canvas`
    7. `cargo publish -p skia-rs-gpu`
    8. `cargo publish -p skia-rs-svg`
    9. `cargo publish -p skia-rs-pdf`
    10. `cargo publish -p skia-rs-skottie`
    11. `cargo publish -p skia-rs-ffi`
    12. `cargo publish -p skia-rs-safe`
    13. `cargo publish -p skia-rs` (the umbrella crate, always last)
  - [ ] Create GitHub release with changelog
  - [ ] Announce release

---

## Project Status Summary

**Comprehensive audit completed 2026-04-23:** 57 gaps identified across foundation crates.

| Phase | Status | Progress | Gaps |
|-------|--------|----------|------|
| Phase 0: Foundation | ✅ Complete | 100% | 0 |
| Phase 1: Core Types | 🔧 Needs Work | 94% | 12 gaps (5 critical) |
| Phase 2: Path System | 🔧 Needs Work | 87% | 14 gaps (6 critical, PathMeasure stub) |
| Phase 3: Paint & Shaders | 🔧 Needs Work | 83% | 31 gaps (12 critical) |
| Phase 4: Canvas & Drawing | ✅ Complete | 100% | 0 |
| Phase 5: Text & Fonts | ✅ Complete | 100% | 0 |
| Phase 6: Image & Codec | ✅ Complete | 100% | 0 |
| Phase 7: GPU Backend | ✅ Complete | 100% | 0 |
| Phase 8: CPU Rasterizer | ✅ Complete | 100% | 0 |
| Phase 9: Advanced Features | ✅ Complete | 100% | 0 |
| Phase 10: FFI Layer | ✅ Complete | 100% | 0 |
| Phase 11: Testing | ✅ Complete | 100% | 0 |
| Phase 12: Documentation | ✅ Complete | 100% | 0 |

**Recent Achievements:**
- Full CPU software rasterizer with anti-aliasing, SIMD optimization (SSE4.1, AVX2, NEON)
- PNG/JPEG/GIF/WebP/BMP/ICO/WBMP/AVIF/RAW codec support
- Complete path system with boolean operations and path effects
- Text shaping via rustybuzz integration with full Unicode support
- GPU backends: wgpu (WebGPU), Vulkan (ash), OpenGL (glow), Metal (metal-rs)
- Comprehensive benchmark suite (47-68x performance improvements)
- 23 fuzz targets covering all major subsystems
- CI/CD pipeline with GitHub Actions (6 workflows: ci, audit, benchmark, codeql, fuzz, release)
- Raster conformance: `conformance_gen` example, committed reference images (`conformance/reference/`, rendered by skia-rs itself) and a gating test in CI; no comparison against upstream Skia yet
- C FFI with auto-generated headers via cbindgen
- Python bindings (PyO3) and Node.js bindings (napi-rs)
- Color space conversion (sRGB, linear, Display P3, XYZ, Lab)
- Panic-safe FFI boundary with reference counting
- SVG parsing, rendering, CSS styling, and export
- PDF generation with font/image embedding, transparency, PDF/A compliance
- Skottie (Lottie animation) with shapes, transforms, masks, expressions
- SkSL runtime effects with GLSL/WGSL/MSL compilation
- Android platform APIs (HardwareBuffer, Bitmap, SurfaceTexture, Choreographer)
- WASM target support with wasm-bindgen

**Current Focus (2026-04-23):** Foundation API completion - addressing 57 gaps identified in comprehensive audit

---

## Foundation API Completion (done)

**Audit completed:** 2026-04-23  
**Total gaps:** 57 (23 critical, 27 nice-to-have, 7 test coverage)  
**Status:** Complete. Every gap of this audit is marked RESOLVED in the
crates' GAPS.md files (`crates/skia-rs-core/GAPS.md`,
`crates/skia-rs-path/GAPS.md`, `crates/skia-rs-paint/GAPS.md`); the list
below is kept as a record, with the original effort estimates.

### Critical Gaps (all resolved)

#### Immediate (1-3 days)
- [x] **Paint filter fields** (1 day) - Quick fix unlocking 810 lines of filter.rs module
  - Add `mask_filter`, `color_filter`, `image_filter` fields to Paint struct
  - See: `crates/skia-rs-paint/GAPS.md` GAP-C1
  
- [x] **BlendMode::apply()** (2-3 days) - Unblocks entire blend system
  - Implement Porter-Duff and separable/non-separable blend mode operations
  - See: `crates/skia-rs-paint/GAPS.md` GAP-C6

#### Short-term (1-2 weeks)
- [x] **Matrix divide-by-zero** (30 minutes) - Prevents inf/NaN in perspective transforms
  - Add w==0 guard in Matrix::map_point()
  - See: `crates/skia-rs-core/GAPS.md` GAP-C4

- [x] **Region::union() optimization** (1-2 days) - Prevents O(n) degradation
  - Implement rectangle coalescing to prevent unbounded growth
  - See: `crates/skia-rs-core/GAPS.md` GAP-C3

- [x] **IccProfile parsing** (3-5 days) - Enable color-managed workflows
  - Parse ICC tag table instead of hardcoding sRGB
  - See: `crates/skia-rs-core/GAPS.md` GAP-C1

- [x] **Orphan file consolidation** (1-2 days) - Remove duplicate Matrix implementations
  - Consolidate geometry.rs Matrix and orphan matrix.rs
  - Delete or expose orphan scalar.rs
  - See: `crates/skia-rs-core/GAPS.md` GAP-C5

- [x] **Shader implementations** (1-2 weeks) - Complete stub shader types
  - TwoPointConicalGradient::sample() (2-3 days)
  - BlendShader::sample() (depends on BlendMode::apply)
  - PerlinNoiseShader::sample() (3-4 days)
  - ComposeShader::sample() (1 day)
  - LocalMatrixShader::sample() (1 day)
  - ImageShader pixel data + sample() (2-3 days)
  - See: `crates/skia-rs-paint/GAPS.md` GAP-C3 through GAP-C8

#### Medium-term (2-4 weeks)
- [x] **Boolean path operations** (2-3 weeks) - Handle partial overlaps correctly
  - Implement Greiner-Hormann or Vatti clipping algorithm
  - Fix subtract_polygon() to handle partial overlaps
  - Replace convex-only constraint with robust algorithm
  - See: `crates/skia-rs-path/GAPS.md` GAP-C4, GAP-C5

- [x] **DashEffect curve handling** (3-5 days) - Fix visibly incorrect dashed curves
  - Apply dash intervals along flattened curve segments
  - See: `crates/skia-rs-path/GAPS.md` GAP-C6

- [x] **SkSL backends** (1 week) - Complete WGSL and MSL code generation
  - WGSL: 8 missing statement types (3-4 days)
  - MSL: Fix function body emission (2-3 days)
  - See: `crates/skia-rs-paint/GAPS.md` GAP-C11, GAP-C12

#### Long-term (3+ weeks)
- [x] **PathMeasure implementation** (2-3 weeks) - Most complex gap
  - Curve flattening with adaptive tolerance
  - Cumulative length table per contour
  - Point/tangent/matrix lookup via binary search
  - Segment extraction
  - **Unblocks:** TrimEffect, Path1DEffect
  - See: `crates/skia-rs-path/GAPS.md` GAP-C1

### Nice-to-Have Improvements (27 gaps, all resolved)

See individual GAPS.md files for the list and the resolutions:
- `crates/skia-rs-core/GAPS.md` - 7 nice-to-have gaps
- `crates/skia-rs-path/GAPS.md` - 8 nice-to-have gaps  
- `crates/skia-rs-paint/GAPS.md` - 12 nice-to-have gaps

### Test Coverage

The audit listed modules without any tests (`skia-rs-path` path.rs,
builder.rs and measure.rs; several `skia-rs-core` types; several
`skia-rs-paint` shaders and filters). All of them have unit tests now; the
remaining test gaps are tracked per crate in the "Test Coverage Gaps"
sections of the GAPS.md files.

### References
- Audit summary: `docs/superpowers/plans/audit-summary.md`
- Core gaps: `crates/skia-rs-core/GAPS.md`
- Path gaps: `crates/skia-rs-path/GAPS.md`
- Paint gaps: `crates/skia-rs-paint/GAPS.md`

---

## Phase 0: Project Foundation

### 0.1 Architecture & Planning
- [x] Study Skia's architecture deeply (see `skia/` submodule)
- [x] Document Skia's module hierarchy and dependencies
- [x] Define Rust crate structure mirroring Skia's organization
- [x] Choose rendering backends to support (CPU, GPU/wgpu)
- [x] Establish memory management strategy (no GC, Rust ownership)
- [x] Define versioning strategy aligned with Skia releases (VERSIONING.md)

### 0.2 Project Structure
- [x] Create workspace with multiple crates:
  ```
  skia-rs/
  ├── crates/
  │   ├── skia-rs-core/     # Core types, geometry, color
  │   ├── skia-rs-path/     # Path geometry and operations
  │   ├── skia-rs-paint/    # Paint, shaders, effects
  │   ├── skia-rs-canvas/   # Canvas, surface, recording
  │   ├── skia-rs-text/     # Text layout and rendering
  │   ├── skia-rs-gpu/      # GPU backends (wgpu)
  │   ├── skia-rs-codec/    # Image encode/decode
  │   ├── skia-rs-svg/      # SVG parsing and rendering
  │   ├── skia-rs-pdf/      # PDF generation
  │   ├── skia-rs-ffi/      # C API bindings
  │   ├── skia-rs-safe/     # High-level safe Rust API
  │   └── skia-rs-bench/    # Performance benchmarks
  ├── fuzz/                 # Fuzz testing with cargo-fuzz
  ├── skia/                 # Original Skia (submodule, reference)
  └── tests/
      └── conformance/      # Pixel-perfect conformance tests
  ```
- [x] Set up CI/CD
  - GitHub Actions workflows: ci.yml, audit.yml, benchmark.yml, codeql.yml, fuzz.yml, release.yml
- [ ] Conformance testing against original Skia in CI
  - `cargo test -p skia-rs-safe --test conformance` (the `Conformance` jobs in ci.yml) compares raster output with self-rendered references in `conformance/reference/`; references generated by the original Skia do not exist yet (see `tests/conformance/README.md`)
- [x] Create benchmarking infrastructure (criterion-based, 9 benchmark suites)
- [x] Create fuzzing infrastructure (23 fuzz targets)

---

## Phase 1: Core Types & Primitives

### 1.1 Geometry (`skia-core`)
- [x] `SkScalar` → `Scalar` (f32 with configurable precision)
- [x] `SkPoint` / `SkIPoint` / `SkPoint3`
- [x] `SkSize` / `SkISize`
- [x] `SkRect` / `SkIRect` / `SkRRect`
- [x] `SkMatrix` (3x3 transformation matrix)
- [x] `SkMatrix44` / `SkM44` (4x4 transformation matrix)
- [x] `SkRegion` (region operations: union, intersect, difference, xor)
- [x] All geometric operations with exact Skia semantics

### 1.2 Color
- [x] `SkColor` / `SkColor4f` (sRGB, linear, wide-gamut)
- [x] `SkColorSpace` (ICC profile support with IccProfile type)
- [x] `SkColorType` enum (RGBA_8888, BGRA_8888, RGB_565, Rgb888, etc.)
- [x] `SkAlphaType` (opaque, premul, unpremul)
- [x] Color conversion utilities
- [x] `SkColorFilter` base and implementations

### 1.3 Pixel Storage
- [x] `SkImageInfo` (dimensions, color type, alpha type, color space)
- [x] `SkPixmap` (read-only pixel access)
- [x] `SkBitmap` (mutable pixel storage)
- [x] Row-major pixel layout with stride support
- [x] Pixel format conversion (convert_pixels, swizzle_rb_in_place, premultiply/unpremultiply)

---

## Phase 2: Path System (`skia-path`)

### 2.1 Path Fundamentals
- [x] `SkPath` with all verb types:
  - [x] Move, Line, Quad, Conic, Cubic, Close
- [x] Path iteration (`SkPath::Iter`, `SkPath::RawIter`)
- [x] Fill types (winding, even-odd, inverse variants)
- [x] Path directions (CW, CCW) - PathDirection enum
- [x] `SkPathBuilder` for efficient path construction

### 2.2 Path Operations
- [x] Boolean operations (union, intersect, difference, xor) - implemented with polygon-based algorithm
- [x] Path simplification (via union with self)
- [x] `SkPathMeasure` (arc length, position/tangent at distance) - basic impl
- [x] Path effects:
  - [x] `SkDashPathEffect`
  - [x] `SkCornerPathEffect`
  - [x] `SkDiscretePathEffect`
  - [x] `SkPath1DPathEffect` (stamps path along another path)
  - [x] `SkPath2DPathEffect` (tiles path in 2D pattern)
  - [x] `SkLine2DPathEffect` (fills region with parallel lines)
  - [x] Compose and sum path effects (`ComposeEffect`, `SumEffect`)

### 2.3 Path Utilities
- [x] `SkParsePath` (SVG path string parsing)
- [x] `SkPathUtils` (stroke_to_fill with StrokeCap, StrokeJoin, StrokeParams)
- [x] Path bounds computation (exact and fast)
- [x] Path convexity detection
- [x] Path direction detection (CW/CCW)
- [x] Path containment test
- [x] Path length calculation

---

## Phase 3: Paint & Shaders (`skia-paint`)

### 3.1 Paint
- [x] `SkPaint` with all properties:
  - [x] Style (fill, stroke, stroke-and-fill)
  - [x] Stroke width, miter limit, cap, join
  - [x] Anti-alias, dither, filter quality
  - [x] Blend mode
- [x] Paint serialization/deserialization (binary format)

### 3.2 Blend Modes
- [x] All Porter-Duff modes (clear, src, dst, src-over, etc.)
- [x] Separable blend modes (multiply, screen, overlay, etc.)
- [x] Non-separable blend modes (hue, saturation, color, luminosity)
- [x] Blend mode utilities (from_u8, is_porter_duff, is_separable)

### 3.3 Shaders
- [x] `SkShader` base trait
- [x] `SkColorShader` (solid color)
- [x] `SkGradientShader`:
  - [x] Linear gradient
  - [x] Radial gradient
  - [x] Sweep/angular gradient
  - [x] Two-point conical gradient
- [x] `SkImageShader` (image tiling)
- [x] `SkPerlinNoiseShader`
- [x] `SkBlendShader` (combine shaders)
- [x] `SkLocalMatrixShader` (LocalMatrixShader)
- [x] Shader composition (ComposeShader)
- [x] EmptyShader

### 3.4 Mask Filters
- [x] `SkMaskFilter` base
- [x] `SkBlurMaskFilter` (normal, solid, outer, inner)
- [x] `SkShaderMaskFilter` (ShaderMaskFilter)
- [x] `SkTableMaskFilter` (TableMaskFilter with gamma/clip)

### 3.5 Image Filters
- [x] `SkImageFilter` base and DAG structure
- [x] Blur filters (Gaussian, motion)
- [x] Morphology (MorphologyImageFilter: dilate, erode)
- [x] Color filters as image filters (ColorFilterImageFilter)
- [x] Displacement map (DisplacementMapImageFilter)
- [x] Drop shadow
- [x] Lighting (LightingImageFilter: distant, point, spot)
- [x] Compose, merge, offset (ComposeImageFilter, MergeImageFilter, OffsetImageFilter)
- [x] Matrix convolution (MatrixConvolutionImageFilter)
- [x] Tile, blend, arithmetic (TileImageFilter, BlendImageFilter, ArithmeticImageFilter)

---

## Phase 4: Canvas & Drawing (`skia-canvas`)

### 4.1 Canvas Core
- [x] `SkCanvas` abstract interface
- [x] State stack (save/restore, save layer)
- [x] Clip operations (rect, rrect, path, region)
- [x] Transform operations (translate, scale, rotate, skew, concat)
- [x] Quick reject for culling (quick_reject, quick_reject_path)

### 4.2 Draw Operations
- [x] `drawColor` / `clear` - implemented with rasterizer
- [x] `drawPaint` - API defined
- [x] `drawPoints` (points, lines, polygon) - implemented
- [x] `drawRect` / `drawIRect` - implemented
- [x] `drawRRect` / `drawDRRect` - implemented
- [x] `drawOval` / `drawCircle` - implemented
- [x] `drawArc` - implemented
- [x] `drawPath` - implemented with scanline fill
- [x] `drawRegion` - implemented
- [x] `drawImage` / `drawImageRect` / `drawImageNine` - implemented
- [x] `drawImageLattice` - implemented with ImageLattice type
- [x] `drawAtlas` - implemented with RSXform
- [x] `drawPatch` (Coons patch) - implemented
- [x] `drawVertices` - implemented with triangle modes
- [x] `drawPicture` - implemented
- [x] `drawAnnotation` - implemented (placeholder for PDF/SVG)

### 4.3 Text Drawing
- [x] `drawString` / `drawText` - basic implementation
- [x] `drawTextBlob` - implemented
- [x] `drawGlyphs` - implemented with positioned glyphs
- [x] Text positioning and alignment (TextAlign, draw_text_aligned)

### 4.4 Surface & Backend
- [x] `SkSurface` (renderable target) - implemented
- [x] Raster surface (CPU) - implemented with PixelBuffer
- [x] Software rasterizer (Bresenham, midpoint circle, scanline fill)
- [x] GPU surface abstraction (GpuContext, GpuSurface traits)
- [x] Surface snapshots to `SkImage` (make_image_snapshot, make_image_snapshot_subset)
- [x] `SkPicture` for display list recording
- [x] `SkPictureRecorder`

---

## Phase 5: Text & Fonts (`skia-text`)

### 5.1 Font Fundamentals
- [x] `SkTypeface` (font face abstraction)
- [x] `SkFont` (typeface + size + options)
- [x] `SkFontStyle` (weight, width, slant)
- [x] `SkFontMgr` (system font enumeration via FontMgr trait)
- [x] `SkFontStyleSet` (FontStyleSet trait with style matching)
- [x] Font metrics (ascent, descent, leading, etc.)

### 5.2 Text Shaping
- [x] Integration point for HarfBuzz or `rustybuzz` - Shaper module
- [x] `SkShaper` interface - Shaper struct
- [x] BiDi text support - direction detection
- [x] Script itemization - script detection
- [x] Font fallback (FontFallback with fallback chain)

### 5.3 Text Layout
- [x] `SkTextBlob` (positioned glyphs)
- [x] `SkTextBlobBuilder`
- [x] Run-based text layout (GlyphRun)
- [x] `SkParagraph` (rich text layout via Paragraph, ParagraphBuilder)
- [x] Line breaking, hyphenation (LineBreaker, Hyphenator)

### 5.4 Glyph Operations
- [x] Glyph ID lookup (char_to_glyph)
- [x] Glyph bounds and advances (glyph_advance, glyph_bounds, glyph_advances)
- [x] Glyph paths extraction (glyph_path, glyph_paths, text_path)
- [x] Glyph image extraction (for emoji via glyph_image, GlyphImage)

---

## Phase 6: Image & Codec (`skia-codec`)

### 6.1 Image Types
- [x] `SkImage` (immutable image)
- [x] Raster-backed images
- [x] GPU-backed images (`GpuImage` with texture handle management)
- [x] Lazy/deferred images (`LazyImage` with on-demand generation)
- [x] `SkImageGenerator` (trait for deferred pixel generation)

### 6.2 Codecs
- [x] `SkCodec` framework (trait-based)
- [x] PNG (encode + decode) - full implementation with `png` crate
- [x] JPEG (encode + decode) - full implementation with `jpeg-decoder`/`jpeg-encoder`
- [x] WebP (encode + decode) - full implementation with `webp` crate
- [x] GIF (decode) - full implementation with `gif` crate
- [x] BMP (encode + decode) - implementation with magic detection
- [x] ICO (decode) - implementation with magic detection
- [x] WBMP (encode + decode) - monochrome wireless bitmap format
- [x] AVIF (encode + decode) - optional `avif` feature using `ravif`/`avif-decode`
- [x] Camera RAW (decode) - optional `raw` feature using `rawloader`

### 6.3 Image Operations
- [x] Scaling (nearest neighbor)
- [x] Subset/crop
- [x] Color space conversion (sRGB, linear sRGB, Display P3, XYZ, Lab)
- [x] Premultiplication handling (premultiply/unpremultiply in place)

---

## Phase 7: GPU Backend (`skia-gpu`)

### 7.1 GPU Abstraction Layer
- [x] `GrDirectContext` equivalent (WgpuContext)
- [x] `GrBackendTexture` / `GrBackendRenderTarget` (BackendTexture, WgpuSurface)
- [x] GPU resource management (TextureDescriptor, TextureUsage)
- [x] Texture upload/download (read_pixels)

### 7.2 WebGPU Backend (Primary - via wgpu)
- [x] wgpu context creation and device management
- [x] Surface and texture management
- [x] Basic render pass execution
- [x] Pipeline state management - full render/compute pipeline configuration
- [x] Shader compilation (WGSL) - built-in shaders and validation
- [x] Command encoder/buffer recording - draw commands, state tracking

### 7.3 Vulkan Backend (via wgpu)
- [x] Vulkan support via wgpu abstraction
- [x] Direct Vulkan API (via `ash`) - optional `vulkan` feature
- [x] Advanced Vulkan features - caps, format queries, multi-queue

### 7.4 OpenGL Backend (via wgpu)
- [x] OpenGL support via wgpu abstraction
- [x] Direct OpenGL API (via `glow`) - optional `opengl` feature

### 7.5 Metal Backend (macOS/iOS, via wgpu)
- [x] Metal support via wgpu abstraction
- [x] Direct Metal API (via `metal-rs`) - optional `metal` feature (macOS/iOS only)

### 7.6 GPU Rendering
- [x] Tessellation for paths (`tessellation.rs`)
- [x] Stencil-then-cover for complex paths (`stencil_cover.rs`)
- [x] Atlas management for small paths (`atlas.rs`)
- [x] Glyph cache (`glyph_cache.rs`)
- [x] Gradient texture generation (`gradient.rs`)
- [x] Image tiling (`tiling.rs`)
- [x] MSAA support (`msaa.rs`)
- [x] Distance field rendering (for SDF text) (`sdf.rs`)

---

## Phase 8: Rasterizer (CPU Backend)

### 8.1 Scanline Rasterization
- [x] Edge building from paths
- [x] Scanline fill algorithm
- [x] Active edge table optimization (GET/AET with O(n) per-scanline)
- [x] Subpixel coverage computation - blend_pixel_aa
- [x] Winding number calculation (full: non-zero and even-odd fill rules)
- [x] Anti-aliased rendering - Wu's line algorithm, AA circles

### 8.2 Blitting
- [x] Solid color blit
- [x] Shader blit (sampling via Shader::sample for gradients/images)
- [x] Alpha blending (Porter-Duff modes)
- [x] Porter-Duff compositing (12 modes implemented)
- [x] SIMD optimization (SSE4.1, AVX2, NEON) - runtime feature detection

### 8.3 Clipping
- [x] Rectangular clip (fast path)
- [x] Anti-aliased clip - ClipMask with coverage, supersampled path rasterization
- [x] Path-based clip (via bounds)
- [x] Region-based clip - ClipStack with Region integration

---

## Phase 9: Advanced Features

### 9.1 SVG (`skia-svg`)
- [x] SVG DOM parsing (custom parser)
- [x] `SkSVGDOM` (SvgDom, SvgNode)
- [x] SVG rendering to canvas
- [x] CSS styling support - Stylesheet, CssSelector, CssRule, cascading/specificity
- [x] SVG export - export_svg, SvgExportOptions, pretty/minified output

### 9.2 PDF (`skia-pdf`)
- [x] PDF document structure (PdfDocument, PdfPage)
- [x] Font embedding - Type1 (14 standard), TrueType, font subsetting, ToUnicode CMap
- [x] Image embedding - JPEG (DCTDecode), PNG/RGB (FlateDecode), RGBA soft masks
- [x] Vector graphics output (PdfCanvas)
- [x] Transparency groups - ExtGState, soft masks, TransparencyGroup, blend modes
- [x] PDF/A compliance - PdfALevel (A-1/A-2/A-3), XmpMetadata, OutputIntent, PdfAValidator

### 9.3 Skottie (Lottie Animation)
- [x] JSON parsing for Lottie format - LottieModel, LayerModel, ShapeModel, etc.
- [x] Animation interpolation - Keyframes, Easing (Linear, Hold, Bezier), AnimatedProperty
- [x] Shape layers - Rectangle, Ellipse, Path, Polystar, Fill, Stroke, Gradient, Trim
- [x] Transform animations - Position, Anchor, Scale, Rotation, Opacity, Skew
- [x] Mask and matte support - MaskMode (Add/Subtract/Intersect), MatteMode (Alpha/Luma)
- [x] Expression evaluation (subset) - Math functions, time/wiggle/linear/ease

### 9.4 Runtime Effects
- [x] SkSL (Skia Shading Language) parser - Lexer, Parser, AST (Expr, Stmt, FnDecl)
- [x] SkSL to SPIR-V/GLSL/MSL compilation - GLSL ES 3.0/4.5, WGSL, MSL output
- [x] `SkRuntimeEffect` for custom shaders - Uniform metadata, child shaders
- [x] `SkRuntimeColorFilter` - Color filter from SkSL
- [x] `SkRuntimeShader` - Shader from SkSL with Shader trait

---

## Phase 10: FFI Layer (`skia-ffi`)

### 10.1 C API Design
- [x] Mirror Skia's C API exactly (sk_* prefix)
- [x] Opaque pointer types for all objects
- [x] Reference counting exposed through API - RefCounted<T> wrapper, sk_*_ref/unref, sk_refcnt_get_count
- [x] Error handling via return codes + optional error info

### 10.2 Core FFI Functions
- [x] Surface creation and management
- [x] Paint creation and configuration
- [x] Path and PathBuilder operations
- [x] Matrix operations
- [x] Basic drawing operations
```c
// Implemented function signatures
sk_surface_t* sk_surface_new_raster(width, height);
sk_paint_t* sk_paint_new();
sk_path_t* sk_path_new();
sk_pathbuilder_t* sk_pathbuilder_new();
void sk_surface_draw_rect(surface, rect, paint);
void sk_surface_draw_circle(surface, cx, cy, radius, paint);
// ... and more
```

### 10.3 FFI Implementation
- [x] Generate bindings using `cbindgen` (include/skia-rs.h)
- [x] Memory safety across FFI boundary
- [x] Thread safety documentation - Comprehensive module docs with patterns & examples
- [x] Panic catching at FFI boundary (catch_unwind with error retrieval)

### 10.4 Language Bindings
- [x] C header generation (`include/skia-rs.h`)
- [x] Python bindings (via `PyO3` - `skia-rs-python` crate)
- [x] Node.js bindings (via `napi-rs` - `skia-rs-node` crate)
- [x] Provide examples for each language (`examples/` in each binding crate)

---

## Phase 11: Testing & Conformance

### 11.1 Unit Tests
- [x] Test each geometric primitive
- [x] Test path operations
- [x] Test color conversions
- [x] Test matrix operations
- [x] Test blend modes

### 11.2 Conformance Testing
- [x] Comparison framework: `crates/skia-rs-safe/tests/conformance.rs` computes a normalized RMSE per case in the test itself (no ImageMagick needed) and fails above `MAX_RMSE` (0.01)
- [x] Automated test image generation (`conformance_gen` example; CI Conformance job)
- [x] Fuzzy matching for anti-aliasing differences (the RMSE threshold)
- [x] Raster regression references (`conformance/reference/*.png`, rendered by skia-rs itself)
- [ ] References rendered by the original Skia (see `tests/conformance/README.md`)
- [ ] A runner for the JSON test case definitions in `tests/conformance/tests/` (the definitions exist; nothing reads them yet)
- [ ] Test across the GPU backends (wgpu, vulkan, opengl, metal): only the wgpu backend has device tests, and none compares against reference images
- [x] Performance regression tests (benchmark CI with comparison)

### 11.3 Fuzz Testing
- [x] Path parsing fuzzing (fuzz_path, fuzz_path_builder, fuzz_path_ops, fuzz_svg_path)
- [x] Image codec fuzzing (fuzz_codec_png, fuzz_codec_jpeg, fuzz_codec_gif, fuzz_codec_webp)
- [x] SVG parsing fuzzing (fuzz_svg_path)
- [x] API call sequence fuzzing (fuzz_canvas, fuzz_paint)
- [x] Core type fuzzing (fuzz_point, fuzz_rect, fuzz_matrix, fuzz_matrix44, fuzz_color, fuzz_region)
- [x] Format detection fuzzing (fuzz_format_detect)

### 11.4 Benchmarking
- [x] Micro-benchmarks for primitives (core_benchmarks)
- [x] Real-world rendering benchmarks (raster_benchmarks)
- [x] Path benchmarks (path_benchmarks)
- [x] Canvas benchmarks (canvas_benchmarks)
- [x] Codec benchmarks (codec_benchmarks)
- [x] Matrix benchmarks (matrix_benchmarks)
- [x] Paint benchmarks (paint_benchmarks)
- [x] Text benchmarks (text_benchmarks)
- [x] Performance optimization pass (47-68x improvement in rect fills)
- [x] Memory usage profiling (`memory_benchmarks`, `memory_profile` example)
- [x] Comparison with original Skia (`skia_comparison` module/example)

---

## Phase 12: Documentation & Polish

### 12.1 Documentation
- [x] Rustdoc for all public APIs (doc comments throughout codebase)
- [x] Migration guide from Skia C++ (`docs/src/assets/docs/MIGRATION.md`)
- [x] Architecture documentation (`docs/src/assets/docs/ARCHITECTURE.md`)
- [x] Performance tuning guide (`docs/src/assets/docs/PERFORMANCE.md`)
- [x] Examples gallery (`docs/src/assets/docs/EXAMPLES.md`)

### 12.2 Examples
- [x] Basic drawing example (`examples/basic_drawing.rs`)
- [x] Text rendering example (`examples/text_rendering.rs`)
- [x] GPU rendering example (`examples/gpu_rendering.rs`)
- [x] Animation example (`examples/animation.rs`)
- [x] SVG viewer (`examples/svg_viewer.rs`)
- [x] PDF generator (`examples/pdf_generator.rs`)

### 12.3 Release Preparation
- [x] Cargo feature flags for optional backends
- [x] Minimal dependency configuration
- [x] WASM target support
- [x] no_std core support (where possible)
- [x] Publish to crates.io (scripts/publish.sh)

---

## Dependencies to Consider

| Purpose | Crate Options |
|---------|--------------|
| Math/Geometry | `glam`, `nalgebra`, `kurbo` |
| GPU (Vulkan) | `ash`, `vulkano`, `wgpu` |
| GPU (OpenGL) | `glow`, `glutin` |
| GPU (Metal) | `metal-rs` |
| GPU (Cross-platform) | `wgpu` (WebGPU abstraction) |
| Text Shaping | `rustybuzz`, `harfbuzz_rs` |
| Font Loading | `fontdb`, `font-kit`, `freetype-rs` |
| Image Codecs | `image`, `png`, `jpeg-decoder` |
| SVG Parsing | `roxmltree`, `usvg` |
| PDF Generation | `pdf-writer`, `lopdf` |
| SIMD | `std::simd` (nightly), `packed_simd`, `wide` |
| FFI | `cbindgen`, `cxx` |

---

## Milestones

| Milestone | Target | Status | Description |
|-----------|--------|--------|-------------|
| M1 | +3 months | ✅ Complete | Core types, path, basic rasterizer |
| M2 | +6 months | ✅ Complete | Canvas API complete, CPU rendering |
| M3 | +9 months | ✅ Complete | Text rendering, image codecs |
| M4 | +12 months | ✅ Complete | GPU backend (wgpu, Vulkan, OpenGL, Metal) |
| M5 | +15 months | ✅ Complete | FFI layer complete (C, Python, Node.js) |
| M6 | +18 months | ✅ Complete | SVG, PDF, Skottie, Runtime Effects |
| M7 | +24 months | ✅ Complete | 1.0 release ready, full conformance |

---

## Non-Goals (Out of Scope)

- [ ] Skia's Android-specific APIs (not implemented: `skia-rs-safe::android` only provides API-shaped, simulation-only stand-ins; nothing binds the NDK)
- [ ] ~~Skia's deprecated APIs~~
- [x] ~~100% binary compatibility (source compatibility only)~~ (Implemented! See `skia-rs-ffi::abi` - C ABI-compatible structs)
- [x] ~~GPU shader debugging tools~~ (Implemented! See `skia-rs-gpu::debug` - ShaderDebugger, ShaderProfiler)
- [x] ~~Skia's internal testing infrastructure~~ (Implemented! See `skia-rs-bench::dm` - DM-style test runner)

---

## Resources

- [Skia Documentation](https://skia.org/docs/)
- [Skia Source (submodule)](./skia/)
- [Skia API Reference](https://api.skia.org/)
- [Skia Design Documents](https://skia.org/docs/dev/design/)
- [WebGPU Spec](https://www.w3.org/TR/webgpu/)
- [Vulkan Spec](https://www.khronos.org/vulkan/)

---

*This document is a living roadmap. Update as the project evolves.*
