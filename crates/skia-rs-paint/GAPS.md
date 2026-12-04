# skia-rs-paint Gap Analysis

**Date:** 2026-04-23
**Reviewer:** Claude (Opus 4.6)

## Summary

**Phase 4 status: COMPLETE — all 31 gaps resolved**

- Total gaps: 31
- Critical gaps resolved: 12/12 ✅
- Nice-to-have gaps resolved: 12/12 ✅
- Test coverage gaps resolved: 7/7 ✅

Test count grew from 17 → 145 tests during that phase (the crate has more than 300 now).

## Files Reviewed
- [x] lib.rs (26 lines)
- [x] paint.rs (443 lines)
- [x] shader.rs (1277 lines)
- [x] filter.rs (810 lines)
- [x] blend.rs (164 lines)
- [x] runtime_effect.rs (1036 lines)
- [x] sksl.rs (1745 lines)

## Critical Gaps

### C-1: Paint missing mask_filter, color_filter, image_filter, and path_effect fields
**Status:** ✅ RESOLVED (P4-1)  
**File:** `paint.rs` (lines 48-69)
**Severity:** Critical
**Description:** The `Paint` struct stores `shader` but has no fields for `mask_filter`, `color_filter`, `image_filter`, or `path_effect` (stroke dash/trim). Skia's `SkPaint` supports all of these. Without them, filter types defined in `filter.rs` cannot be attached to a Paint and are dead data structures.
**Impact:** The entire filter module (`filter.rs`, 810 lines) is unreachable from the drawing pipeline. Users cannot apply blur, drop shadow, lighting, morphology, or color matrix filters through Paint.
**Effort:** Small (add 4 fields + getters/setters, ~60 lines)

### C-2: Paint serialization does not round-trip shader, mask_filter, color_filter, or image_filter
**Status:** ✅ RESOLVED (P4-14)  
**File:** `paint.rs` (lines 289-394)
**Severity:** Critical
**Description:** `serialize()`/`deserialize()` only encode color, blend mode, style, stroke params, and flags. The shader field is silently dropped (line 384 comment: "Shaders are not serialized"). Once C-1 is fixed, filters would also be lost.
**Impact:** Any Paint with a shader or filter loses that information on serialization round-trip.
**Effort:** Medium (need a serialization scheme for trait objects, possibly via ShaderKind discriminant)

### C-3: TwoPointConicalGradient has no sample() implementation
**Status:** ✅ RESOLVED (P4-6)  
**File:** `shader.rs` (lines 654-666)
**Severity:** Critical
**Description:** `TwoPointConicalGradient` implements `Shader` but does not override the default `sample()` method. The default returns `Color4f::transparent()` for all inputs. All other gradient types (Linear, Radial, Sweep) have real sample() implementations.
**Impact:** Two-point conical gradients render as fully transparent in software rasterization.
**Effort:** Medium (requires solving quadratic equation for conical gradient t-value)

### C-4: BlendShader has no sample() implementation
**Status:** ✅ RESOLVED (P4-4)  
**File:** `shader.rs` (lines 846-859)
**Severity:** Critical
**Description:** `BlendShader` does not override `sample()`. It stores `dst` and `src` shaders plus a `BlendMode`, but never samples them or applies the blend operation. Returns transparent by default.
**Impact:** Blend shaders render as fully transparent in software rasterization.
**Effort:** Medium (requires BlendMode::apply(src, dst) operation, see C-6)

### C-5: PerlinNoiseShader has no sample() implementation
**Status:** ✅ RESOLVED (P4-7)  
**File:** `shader.rs` (lines 955-967)
**Severity:** Critical
**Description:** `PerlinNoiseShader` does not override `sample()`. Claims `is_opaque() == true` but returns transparent from the default sample(). No Perlin noise generation algorithm is implemented.
**Impact:** Perlin noise shaders render as fully transparent. The `is_opaque()` returning true is semantically incorrect given the actual sample() behavior.
**Effort:** High (requires implementing Perlin noise algorithm with octaves, both fractal noise and turbulence variants)

### C-6: BlendMode has no apply/blend operation
**Status:** ✅ RESOLVED (P4-2)  
**File:** `blend.rs` (lines 1-164)
**Severity:** Critical
**Description:** `BlendMode` is a pure enum with classification methods (`is_porter_duff`, `is_separable`, `is_non_separable`) but no `fn apply(&self, src: Color4f, dst: Color4f) -> Color4f` method. Without this, blend modes are metadata only -- they cannot actually blend colors.
**Impact:** The entire blend system is non-functional for software rendering. BlendShader, ComposeShader, and any filter that uses BlendMode cannot produce correct results.
**Effort:** Medium-High (29 blend modes to implement with correct formulas; Porter-Duff modes are straightforward, separable modes moderate, non-separable Hue/Saturation/Color/Luminosity require HSL conversion)

### C-7: ComposeShader and LocalMatrixShader have no sample() implementations
**Status:** ✅ RESOLVED (P4-3 and P4-5)  
**File:** `shader.rs` (lines 1001-1013, 1054-1066)
**Severity:** Critical
**Description:** Neither `ComposeShader` nor `LocalMatrixShader` override `sample()`. `LocalMatrixShader` should transform coordinates through its matrix then delegate to the inner shader. `ComposeShader` should sample both children and blend the results.
**Impact:** Composed and matrix-transformed shaders render as fully transparent.
**Effort:** Small-Medium (LocalMatrixShader just needs matrix inverse transform + delegation; ComposeShader needs blend operation from C-6)

### C-8: ImageShader has no sample() implementation and holds no image data
**Status:** ✅ RESOLVED (P4-8)  
**File:** `shader.rs` (lines 672-805)
**Severity:** Critical
**Description:** `ImageShader` stores bounds, tile modes, and sampling options, but holds no actual image/pixel data. It cannot sample because there are no pixels to read from. The `sample()` method is not overridden.
**Impact:** Image shaders are non-functional -- they are metadata containers with no image data.
**Effort:** High (requires defining an image/pixmap data type and implementing tiled sampling with filtering)

### C-9: RuntimeShader.sample() returns hardcoded magenta
**Status:** ✅ RESOLVED (P4-13)  
**File:** `runtime_effect.rs` (lines 932-936)
**Severity:** Critical
**Description:** `RuntimeShader::sample()` returns `Color4f::new(1.0, 0.0, 1.0, 1.0)` (magenta) with a comment "would need interpreter." This is an acknowledged stub.
**Impact:** Runtime shaders cannot produce correct colors in software rendering.
**Effort:** Very High (requires implementing a SkSL bytecode interpreter or tree-walking evaluator)

### C-10: RuntimeColorFilter.filter_color() is a no-op
**Status:** ✅ RESOLVED (P4-13)  
**File:** `runtime_effect.rs` (lines 958-961)
**Severity:** Critical
**Description:** `RuntimeColorFilter::filter_color()` returns the input color unchanged with a comment "would need interpreter." This is a passthrough stub.
**Impact:** Runtime color filters have no effect.
**Effort:** Very High (same interpreter requirement as C-9)

### C-11: WGSL code generation is incomplete
**Status:** ✅ RESOLVED (P4-11)  
**File:** `runtime_effect.rs` (lines 633-691)
**Severity:** Critical
**Description:** `stmt_to_wgsl()` handles only Return, VarDecl, and Expr statements. All other statements (If, For, While, DoWhile, Block, Break, Continue, Discard) emit `// Unsupported statement`. The `expr_to_wgsl()` also falls back to `/* unsupported */` for Unary, Assign, CompoundAssign, Index, Ternary, PostIncDec, and PreIncDec expressions.
**Impact:** Any non-trivial SkSL program compiled to WGSL will have broken/missing logic.
**Effort:** Medium (GLSL backend is complete and can be used as a template; mostly mechanical translation)

### C-12: MSL code generation reuses GLSL statement emission
**Status:** ✅ RESOLVED (P4-12)  
**File:** `runtime_effect.rs` (line 775)
**Severity:** Critical
**Description:** `function_to_msl()` calls `self.stmt_to_glsl(&func.body, 0)` to emit the function body. While GLSL and MSL syntax are similar for basic constructs, this produces invalid MSL for type constructors (GLSL uses `vec4(...)` while MSL uses `float4(...)`), `discard` vs `discard_fragment()`, and other MSL-specific syntax.
**Impact:** MSL output is syntactically incorrect for many programs. Simple shaders may accidentally work, but any shader using type constructors will fail Metal compilation.
**Effort:** Medium (needs dedicated MSL expression/statement emitters, similar to WGSL work)

## Nice-to-Have Gaps

### N-1: ColorMatrixFilter missing convenience constructors
**Status:** ✅ RESOLVED (P4-15)  
**File:** `filter.rs` (lines 14-64)
**Severity:** Nice-to-have
**Description:** Only `identity()` and `saturation()` convenience constructors exist. Skia provides `brightness()`, `contrast()`, `hue_rotate()`, `invert()`, `sepia()`, and `grayscale()` as common color matrix presets.
**Effort:** Small (pure math, ~50 lines)

### N-2: GradientFlags not using bitflags crate
**Status:** ✅ RESOLVED (P4-16)  
**File:** `shader.rs` (lines 100-107)
**Severity:** Nice-to-have
**Description:** `GradientFlags` is a manual `struct(u32)` with const values. The crate already depends on `bitflags` (per Cargo.toml) but does not use it for this type. The `INTERPOLATE_PREMUL` flag is stored but never consulted during gradient interpolation.
**Impact:** The premultiplied interpolation flag is ignored in all gradient sample() implementations.
**Effort:** Small (switch to bitflags! macro, add premul path to interpolate_gradient_color)

### N-3: MaskFilter trait is too narrow
**Status:** ✅ RESOLVED (P4-9)  
**File:** `filter.rs` (lines 94-97)
**Severity:** Nice-to-have
**Description:** The `MaskFilter` trait only has `fn blur_radius(&self) -> Option<Scalar>`. It has no method to actually apply the mask filter to a mask/alpha channel. `ShaderMaskFilter` and `TableMaskFilter` implement the trait but can only return `None` for blur_radius.
**Effort:** Medium (needs `fn apply_mask(&self, mask: &mut [u8], width: usize, height: usize)` or similar)

### N-4: ImageFilter trait only computes bounds, cannot apply filter
**Status:** ✅ RESOLVED (P4-10)  
**File:** `filter.rs` (line 130-133)
**Severity:** Nice-to-have
**Description:** The `ImageFilter` trait only has `fn filter_bounds(&self, src: &Rect) -> Rect`. There is no `fn apply()` or `fn filter_image()` method. All 12 ImageFilter implementations compute correct bounds but cannot actually filter pixel data.
**Effort:** High (requires pixel buffer type and filter kernels for blur, morphology, convolution, etc.)

### N-5: BlurImageFilter stores tile_mode but never uses it
**Status:** ✅ RESOLVED (P4-10)  
**File:** `filter.rs` (lines 137-161)
**Severity:** Nice-to-have
**Description:** Compiler warning confirms `tile_mode` field is never read. The `filter_bounds()` implementation does not consult tile mode.
**Effort:** Trivial (either remove field or use it when apply() is implemented per N-4)

### N-6: Many filter struct fields are never read (compiler warnings)
**Status:** ✅ RESOLVED (P4-10)  
**File:** `filter.rs` (multiple locations)
**Severity:** Nice-to-have
**Description:** The compiler emits 12 dead_code warnings for fields across `DropShadowImageFilter`, `MorphologyImageFilter`, `ColorFilterImageFilter`, `DisplacementMapImageFilter`, `LightingImageFilter`, `OffsetImageFilter`, `MatrixConvolutionImageFilter`, `TileImageFilter`, `BlendImageFilter`, `ArithmeticImageFilter`. These fields are stored but only used by `filter_bounds()` when relevant.
**Impact:** Not a correctness issue yet, but indicates the filter types are data containers without operational methods.
**Effort:** Resolves automatically when apply() methods are added per N-4

### N-7: RuntimeEffect caches are never populated
**Status:** ✅ RESOLVED (P4-17)  
**File:** `runtime_effect.rs` (lines 195-197, 267-275)
**Severity:** Nice-to-have
**Description:** `glsl_cache` and `wgsl_cache` fields exist on `RuntimeEffect` but are always initialized to `None` and never set. The `compile_to()` method regenerates output on every call.
**Impact:** Minor performance issue for repeated compilation.
**Effort:** Trivial (populate caches in compile_to, requires interior mutability or &mut self)

### N-8: RuntimeEffect ignores EffectKind during compilation
**Status:** ✅ RESOLVED (P4-17)  
**File:** `runtime_effect.rs` (line 216)
**Severity:** Nice-to-have
**Description:** The `_kind: EffectKind` parameter in `compile()` is prefixed with underscore and unused. Shaders, color filters, and blenders should have different entry point validation (e.g., shaders must have `main(vec2) -> vec4`, color filters `main(vec4) -> vec4`).
**Effort:** Small (add entry point validation per kind)

### N-9: SPIR-V compilation returns error
**Status:** ✅ RESOLVED (P4-18)  
**File:** `runtime_effect.rs` (lines 310-312)
**Severity:** Nice-to-have
**Description:** `compile_to(ShaderTarget::SpirV)` always returns `Err("SPIR-V compilation not yet implemented")`.
**Impact:** Cannot target Vulkan directly from SkSL.
**Effort:** Very High (SPIR-V is a binary format requiring a full compiler backend)

### N-10: SkSL parser does not validate semantic correctness
**Status:** ✅ RESOLVED (P4-19)  
**File:** `sksl.rs` (entire module)
**Severity:** Nice-to-have
**Description:** The parser builds a syntactic AST but performs no type checking, scope resolution, or semantic validation. Undeclared variables, type mismatches, and invalid operations are silently accepted.
**Effort:** High (requires implementing a type checker and symbol table)

### N-11: SkSL parser does not handle `layout` qualifier or `#define`/`#ifdef` preprocessor directives
**Status:** ✅ RESOLVED (P4-20)  
**File:** `sksl.rs` (lines 53-55)
**Severity:** Nice-to-have
**Description:** `Layout` token is defined but the parser does not handle `layout(...)` annotations. No preprocessor is implemented.
**Effort:** Medium

### N-12: `thiserror` and `bitflags` crate dependencies are declared but unused
**Status:** ✅ RESOLVED (P4-21)  
**File:** `Cargo.toml` (lines 25-26)
**Severity:** Nice-to-have
**Description:** `RuntimeEffectError` implements `Display` and `Error` manually rather than using `thiserror`. `GradientFlags` is a manual bitfield rather than using `bitflags`. Both dependencies are unused dead weight.
**Effort:** Trivial (either use them or remove from Cargo.toml)

## Test Coverage Gaps

### T-1: No tests for blend.rs module
**Status:** ✅ RESOLVED (P4-22)  
**Description:** The `BlendMode` enum has zero test coverage. `name()`, `from_u8()`, `is_porter_duff()`, `is_separable()`, and `is_non_separable()` are all untested.
**Effort:** Small

### T-2: No tests for filter.rs module
**Status:** ✅ RESOLVED (P4-22)  
**Description:** All 3 traits and 12 filter struct types have zero test coverage. No test verifies `filter_color()` on `ColorMatrixFilter` or `filter_bounds()` on any `ImageFilter`.
**Effort:** Medium

### T-3: Shader sample() methods have zero test coverage
**Status:** ✅ RESOLVED (P4-22)  
**Description:** The actual color computation in `LinearGradient::sample()`, `RadialGradient::sample()`, `SweepGradient::sample()`, and `ColorShader::sample()` is never tested. Existing shader tests only check `is_opaque()` and `shader_kind()`.
**Effort:** Medium (need to verify gradient interpolation at known positions)

### T-4: Paint serialization edge cases untested
**Status:** ✅ RESOLVED (P4-22)  
**Description:** Only one round-trip and one invalid-input test exist. Missing: maximum values, boundary blend modes, NaN/infinity stroke widths, exact 17-byte minimum, trailing garbage bytes.
**Effort:** Small

### T-5: SkSL parser tested only for trivial programs
**Status:** ✅ RESOLVED (P4-22)  
**Description:** Parser tests cover: basic function, uniforms. Missing: struct declarations, for/while/do-while loops, if/else, ternary, compound assignment, arrays, nested expressions, error recovery, edge cases (empty programs, multiple functions).
**Effort:** Medium

### T-6: Runtime effect compilation output not validated for correctness
**Status:** ✅ RESOLVED (P4-22)  
**Description:** Tests check that output `contains` certain strings but do not verify the generated code is syntactically valid GLSL/WGSL/MSL. No test feeds the output to a shader validator.
**Effort:** Medium-High (would need optional dev-dependency on naga or similar for validation)

### T-7: No proptest/fuzz tests despite proptest dev-dependency
**Status:** ✅ RESOLVED (P4-22)  
**Description:** `proptest` is listed in `[dev-dependencies]` but no property-based tests exist anywhere in the crate.
**Effort:** Medium

## Implementation Notes

The gap list above is a historical record: every entry is resolved, and the
descriptions say what was missing at the time, not what is missing now. The
notes below describe the crate as it stands.

### Architecture
The crate follows a trait-based design: `Shader`, `ColorFilter`, `MaskFilter`, `ImageFilter` are trait objects behind `Arc`. Built-in shaders and filters serialize; runtime (SkSL) shaders do not, and neither does anything nested deeper than the reader accepts (a chain of 64 shaders or filters).

### Shaders and filters
Every built-in shader samples (solid color, the four gradients, image, Perlin noise, blend, compose, local matrix) and every blend mode is implemented. Image and mask filters apply to pixel buffers. Known simplifications:

- `MergeImageFilter`, `BlendImageFilter` and `ArithmeticImageFilter` combine their inputs' images, each computed from the one source buffer (`None` is the source itself).
- `LightingImageFilter` modulates by the light color and surface scale; it does not derive normals from the alpha channel.
- `PerlinNoiseShader` produces grayscale noise and ignores its tile size (no stitching).
- `MatrixConvolutionImageFilter` applies kernels of at most 256 taps; larger (and otherwise invalid) kernels are a no-op.

### SkSL pipeline
Source goes through a comment-aware preprocessor (object-like `#define` with rescanning, `#ifdef` / `#ifndef` / `#else` / `#endif`), the parser, and a validator that also makes SkSL's integer-literal coercions explicit. The software interpreter evaluates everything the validator accepts, within a step budget and a depth limit per sample. Not supported, and rejected with an error: structs, function overloads, non-constant globals, function-like macros, `#if` / `#elif` expressions, the comma operator, `colorFilter` / `blender` children, and built-ins the interpreter does not implement.

One rule holds across the validator, the interpreter and the code generators: a program is either rejected with an error that names the construct, or it means the same thing on every target. Where the targets disagree, the validator is the strict one:

- `%` is the integer remainder only; use `mod` for floats.
- `int` values do not convert to `float` implicitly: `int < float`, `int * vec2` and the like need a `float(...)`. Integer *literals* do coerce, also through `?:` (`c.x > 1 ? 1 : 0`) and in built-in arguments (`max(0.5, 1)`); the result of an integer built-in (`clamp(5, 0, 1)`) is an `int` like any other.
- A name cannot be declared twice in one scope. Parameters share the scope of the function body and a `for` variable that of the loop body; shadowing in a nested block (including shadowing a uniform) is fine.
- `const` locals need an initializer and cannot be assigned, incremented or passed as `out`.
- A variable hides every function of its name in its scope: `float floor = 1; floor(x)` (also with a uniform, child or constant named `floor`) is an error, as in SkSL ("not a function").
- A function can only be called after its definition (there are no prototypes): a call of a function defined further down is an undeclared identifier, as in SkSL.
- A float literal that overflows (`1e999`) is a parse error.
- The order in which the operands of one operator are evaluated is unspecified when they have side effects on each other (`i++ + i`, `f(x) + (x = 1)`), as in GLSL. `&&`, `||` and `?:` do evaluate only what they must on every target.

Code generation (`compile_to`, `compile_to_spirv`) covers every statement and expression kind the validator accepts, and returns `CompileError` for what a target cannot express:

- Identifiers the target reserves. Names the host never sees (locals, parameters, top-level constants, functions other than `main`) are emitted in GLSL and MSL as `sk_u_<name>` (`sk_v_<rest>` for `_<rest>`), so they cannot collide with a keyword, type or library function of the target, with a uniform, or with a function the generated code calls under a name SkSL does not have (`atan` for `atan2` in GLSL; `fabs`, `sign`, `rsqrt`, `atan2`, `all`, `any`, `discard_fragment` in MSL); only `sk_*` names (the generated code's), names containing `__` (reserved by GLSL and C++) and, in GLSL, names longer than 1019 characters (1024 once prefixed) are refused for them. In WGSL only reserved locals and parameters are renamed (`mod`, `filter`, `target`, ...). Uniforms keep their names on every target (the host binds them by name) and are refused if reserved there (WGSL keywords and the names the generated code uses, `_sk*`; GLSL keywords, type names, `main`, `gl_*`, `sk_*` and names over 1024 characters; C++/Metal keywords, type names and `sk_*`); a GLSL uniform named like a function the generated code calls under another name (`atan`, with `atan2`) is refused where that call is made. WGSL functions and constants keep their names and follow the uniforms' rules. GLSL and MSL also refuse a user function named like a built-in (SkSL does not let one hide it).
- A constant whose value is not finite (WGSL only; it has no literal).
- WGSL: `reflect` / `refract` of scalars, `++` / `--` on a matrix, assignment through a computed index of a swizzle. MSL: `reflect` / `refract` of scalars.
- SPIR-V: effects with child shaders (no texture or sampler bindings are generated). The other targets emit `child.eval(p)` as a call of `<child>_eval(p)` for the host to supply.

Conventions of the generated code: GLSL and MSL emit the effect's `main` as `sk_main` (with the same signature; MSL adds the leading `uniforms` parameter like every other function), because both targets reserve `main` (GLSL for the stage's `void main()`, C++/Metal for a function returning `int`); the host writes the stage entry point (`void main()` in GLSL, a `fragment` function in MSL) that calls `sk_main`. WGSL keeps `fn main`. WGSL reads uniforms as `uniforms.<name>` from `var<uniform> uniforms: Uniforms` at group 0, binding 0 (arrays are `@align(16)`; the elements of arrays of `float`, `float2` and `int` are wrapped in a 16-byte struct and read as `uniforms.<name>[i].v`), maps `half` types to `f32` (no `f16` extension needed), passes `out` / `inout` parameters as pointers with copy-in/copy-out at the call, and turns side effects inside expressions into statements. MSL passes `constant Uniforms& uniforms` as the first parameter of every function when the effect has uniforms (the entry point binds the buffer in the `constant` address space), passes `out` / `inout` parameters as `thread` references (an argument that is a vector component or element, which a reference cannot bind to, goes through a generated `sk_out<n>_<function>` helper that copies it in and out), and declares small `sk_mod` / `sk_radians` / `sk_degrees` helpers. The WGSL (and SPIR-V) and MSL `Uniforms` structs follow the target's alignment rules, not the tightly packed layout of `uniforms()` / `UniformData` (Skia's): `uniform_layout(target)` gives the member offsets and `pack_uniforms(target, data)` the buffer to bind. The WGSL offsets are checked against naga's layout in the tests; the MSL ones follow the Metal Shading Language specification's size and alignment tables. Integer arithmetic means what the interpreter computes on every target: constant integer expressions (literals and `int` constants) are folded with wrapping, integer `/` and `%` go through `sk_idiv` / `sk_imod` helpers in GLSL and MSL and a `select` in WGSL (a zero divisor yields 0, `INT_MIN / -1` wraps), and shift counts are taken modulo 32. `int` constants are emitted by value in GLSL and MSL; another constant whose initializer divides integers is refused there. WGSL output is checked with `naga` in the tests; GLSL output is not compiled by any test (there is no GLSL ES compiler in the build) and is checked by inspection of the text only; MSL output of the evaluation-order tests is syntax-checked with the host's `clang++` (when installed), each program as a translation unit of its own at global scope, against a stand-in for `<metal_stdlib>` that models Metal vectors as clang `ext_vector_type`s and `constant` as an address space, which catches references that cannot bind but not every Metal-specific rule.

### Blur and gradients
- The Gaussian blur is three box passes per axis (SVG's `feGaussianBlur` construction), run on lines extended past their ends so that `Decal` and `Clamp` edges come out as a blur of the infinitely extended image would; values are rounded to 8 bits after each pass. Image-filter sigmas are clamped to 532 like Skia's. `BlurMaskFilter` treats outside the mask as empty (Skia blurs into a margin of zeros; the buffer here cannot grow, so the part of the blur that would spill past it is lost), and leaves the mask alone for a non-finite or non-positive sigma. It does not clamp its sigma; above about 532 the extension is capped (1024 samples per side) and the far tails are approximate.
- A radial gradient whose radius is not above 1/32768 (zero, negative, NaN) is degenerate, as in `SkGradientShader::MakeRadial`: `Clamp` shows the last color everywhere, `Repeat` and `Mirror` the average color of the gradient (stops weighted by position), `Decal` nothing. Skia makes no shader for a negative radius; here it is degenerate too. A linear gradient whose ends are not more than 1/32768 apart (or not finite) is degenerate the same way; so are a sweep with equal angles and a two-point conical gradient with the same circle twice, except that clamped with a positive angle or radius they show the first color up to the angle or inside the circle and the last color beyond, as in Skia. A sweep with non-finite angles or a start after its end draws nothing (Skia makes no shader). A gradient of one color is that color everywhere, whatever the tile mode.
- The two-point conical gradient treats `|d.d - dr^2| <= 1e-5 * max(d.d, dr^2)` as the focal-on-edge (linear) case; the GPU backend uses the same test.
- `is_opaque` of wrapper chains is iterative, and sampling stops at 192 nested levels (transparent). Dropping a host-built chain of hundreds of thousands of `Arc`-nested shaders still recurses once per link.
