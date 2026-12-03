//! Shader compilation and management for GPU rendering.
//!
//! This module provides WGSL shader compilation, validation, and caching.

use std::collections::HashMap;

/// Shader stage.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ShaderStage {
    /// Vertex shader.
    Vertex,
    /// Fragment shader.
    Fragment,
    /// Compute shader.
    Compute,
}

/// Compiled shader module.
#[derive(Debug)]
pub struct ShaderModule {
    /// Source code.
    pub source: String,
    /// Entry points.
    pub entry_points: Vec<ShaderEntryPoint>,
    /// Shader stage.
    pub stage: ShaderStage,
}

/// Shader entry point.
#[derive(Debug, Clone)]
pub struct ShaderEntryPoint {
    /// Name.
    pub name: String,
    /// Stage.
    pub stage: ShaderStage,
}

/// Built-in WGSL shaders for common operations.
pub mod builtin {
    /// Solid color fill vertex shader.
    pub const SOLID_COLOR_VS: &str = r"
struct VertexInput {
    @location(0) position: vec2<f32>,
};

struct VertexOutput {
    @builtin(position) position: vec4<f32>,
};

struct Uniforms {
    transform: mat4x4<f32>,
};

@group(0) @binding(0)
var<uniform> uniforms: Uniforms;

@vertex
fn vs_main(input: VertexInput) -> VertexOutput {
    var output: VertexOutput;
    output.position = uniforms.transform * vec4<f32>(input.position, 0.0, 1.0);
    return output;
}
";

    /// Solid color fill fragment shader.
    pub const SOLID_COLOR_FS: &str = r"
struct Uniforms {
    color: vec4<f32>,
};

@group(0) @binding(1)
var<uniform> uniforms: Uniforms;

@fragment
fn fs_main() -> @location(0) vec4<f32> {
    // Output premultiplied color: the pixel pipeline blends premultiplied
    // sources (matches Skia's raster pipeline / Ganesh). The uniform holds
    // straight (unpremultiplied) rgba, so premultiply here.
    let c = uniforms.color;
    return vec4<f32>(c.rgb * c.a, c.a);
}
";

    /// Textured quad vertex shader.
    pub const TEXTURED_VS: &str = r"
struct VertexInput {
    @location(0) position: vec2<f32>,
    @location(1) tex_coord: vec2<f32>,
};

struct VertexOutput {
    @builtin(position) position: vec4<f32>,
    @location(0) tex_coord: vec2<f32>,
};

struct Uniforms {
    transform: mat4x4<f32>,
};

@group(0) @binding(0)
var<uniform> uniforms: Uniforms;

@vertex
fn vs_main(input: VertexInput) -> VertexOutput {
    var output: VertexOutput;
    output.position = uniforms.transform * vec4<f32>(input.position, 0.0, 1.0);
    output.tex_coord = input.tex_coord;
    return output;
}
";

    /// Textured quad fragment shader.
    pub const TEXTURED_FS: &str = r"
@group(0) @binding(1)
var t_texture: texture_2d<f32>;
@group(0) @binding(2)
var s_sampler: sampler;

struct Uniforms {
    tint: vec4<f32>,
};

@group(0) @binding(3)
var<uniform> uniforms: Uniforms;

@fragment
fn fs_main(@location(0) tex_coord: vec2<f32>) -> @location(0) vec4<f32> {
    let color = textureSample(t_texture, s_sampler, tex_coord);
    return color * uniforms.tint;
}
";

    /// Linear gradient vertex shader.
    pub const GRADIENT_VS: &str = r"
struct VertexInput {
    @location(0) position: vec2<f32>,
};

struct VertexOutput {
    @builtin(position) position: vec4<f32>,
    @location(0) local_position: vec2<f32>,
};

struct Uniforms {
    transform: mat4x4<f32>,
};

@group(0) @binding(0)
var<uniform> uniforms: Uniforms;

@vertex
fn vs_main(input: VertexInput) -> VertexOutput {
    var output: VertexOutput;
    output.position = uniforms.transform * vec4<f32>(input.position, 0.0, 1.0);
    output.local_position = input.position;
    return output;
}
";

    /// Uniform block and stop evaluation shared by the gradient fragment
    /// shaders ([`LINEAR_GRADIENT_FS`], [`RADIAL_GRADIENT_FS`],
    /// [`SWEEP_GRADIENT_FS`]). Expands to a WGSL string literal so it can be
    /// spliced with `concat!`.
    ///
    /// Uniform block layout (`@group(0) @binding(1)`, 224 bytes, all `f32`):
    ///
    /// | offset | field       | contents                                              |
    /// |--------|-------------|-------------------------------------------------------|
    /// | 0      | `geometry`  | shader specific, see each fragment shader             |
    /// | 16     | `local_x`   | `(a, c, tx, _)`: gradient-space x = `a*x + c*y + tx`  |
    /// | 32     | `local_y`   | `(b, d, ty, _)`: gradient-space y = `b*x + d*y + ty`  |
    /// | 48     | `params`    | `(tile mode, stop count, stops premultiplied, alpha)` |
    /// | 64     | `positions` | 8 stop positions, ascending, in `[0, 1]`              |
    /// | 96     | `colors`    | 8 RGBA stop colors                                    |
    ///
    /// `local_x` / `local_y` are the rows of the *inverse* of the shader's
    /// local matrix (identity rows when there is none): they take the
    /// interpolated vertex position into the space the gradient geometry is
    /// defined in. Tile mode is 0 = clamp, 1 = repeat, 2 = mirror, 3 = decal
    /// (transparent outside `[0, 1]`). The stop count is 1..=8; unused stops
    /// are ignored. When "stops premultiplied" is 0 the colors are straight
    /// alpha, interpolated as such and premultiplied afterwards (Skia's
    /// default); when it is 1 they are already premultiplied and are
    /// interpolated as they are (`kInterpolateColorsInPremul`). `alpha` is the
    /// paint alpha, multiplied into the premultiplied result.
    macro_rules! gradient_common_wgsl {
        () => {
            r"
struct GradientUniforms {
    geometry: vec4<f32>,
    local_x: vec4<f32>,
    local_y: vec4<f32>,
    params: vec4<f32>,
    positions: array<vec4<f32>, 2>,
    colors: array<vec4<f32>, 8>,
};

@group(0) @binding(1)
var<uniform> gradient: GradientUniforms;

// Map a position into the space the gradient geometry is defined in.
fn gradient_local(p: vec2<f32>) -> vec2<f32> {
    let h = vec3<f32>(p, 1.0);
    return vec2<f32>(dot(gradient.local_x.xyz, h), dot(gradient.local_y.xyz, h));
}

fn gradient_stop_position(i: i32) -> f32 {
    return gradient.positions[i / 4][i % 4];
}

// Premultiply (unless the stops already are) and apply the paint alpha.
fn gradient_finish(color: vec4<f32>) -> vec4<f32> {
    var c = color;
    if gradient.params.z < 0.5 {
        c = vec4<f32>(c.rgb * c.a, c.a);
    }
    return c * gradient.params.w;
}

// Premultiplied color of the gradient at parameter `t_in`, after tiling.
fn gradient_color(t_in: f32) -> vec4<f32> {
    let mode = i32(gradient.params.x);
    var t = t_in;
    if mode == 1 {
        t = t - floor(t);
    } else if mode == 2 {
        let cycle = t - 2.0 * floor(t * 0.5);
        if cycle > 1.0 {
            t = 2.0 - cycle;
        } else {
            t = cycle;
        }
    } else if mode == 3 {
        if t < 0.0 || t > 1.0 {
            return vec4<f32>(0.0);
        }
    } else {
        t = clamp(t, 0.0, 1.0);
    }

    let count = clamp(i32(gradient.params.y), 1, 8);
    // The segment holding `t` is the last one that starts at or before it
    // (Skia's stop search, `t >= ts[i]`), so at a hard stop (two equal
    // positions) `t` takes the later color. Before the first stop the
    // gradient holds the first color; from the last stop on, the last.
    var color = gradient.colors[count - 1];
    if t < gradient_stop_position(0) {
        color = gradient.colors[0];
    } else {
        for (var i = 0; i < count - 1; i++) {
            let p1 = gradient_stop_position(i + 1);
            if t < p1 {
                // p0 <= t < p1: the segment is not empty.
                let p0 = gradient_stop_position(i);
                color = mix(gradient.colors[i], gradient.colors[i + 1], (t - p0) / (p1 - p0));
                break;
            }
        }
    }
    return gradient_finish(color);
}
"
        };
    }

    /// Linear gradient fragment shader.
    ///
    /// `geometry` is `(start.x, start.y, end.x, end.y)`. See
    /// [`RADIAL_GRADIENT_FS`] for the rest of the uniform block, which the
    /// gradient shaders share: up to 8 color stops, the tile mode, the
    /// inverse local matrix and the paint alpha.
    pub const LINEAR_GRADIENT_FS: &str = concat!(
        gradient_common_wgsl!(),
        r"
@fragment
fn fs_main(@location(0) local_position: vec2<f32>) -> @location(0) vec4<f32> {
    let p = gradient_local(local_position);
    let start = gradient.geometry.xy;
    let dir = gradient.geometry.zw - start;
    let len_sq = dot(dir, dir);
    // `paint_bridge` never packs a degenerate gradient (start and end
    // within 1/32768: it resolves those to the one color Skia's
    // `MakeDegenerateGradient` gives them); this only keeps a hand-packed
    // one from dividing by zero.
    if len_sq < 1e-10 {
        return gradient_finish(gradient.colors[0]);
    }
    return gradient_color(dot(p - start, dir) / len_sq);
}
"
    );

    /// Radial gradient fragment shader.
    ///
    /// `geometry` is `(center.x, center.y, radius, _)`.
    ///
    /// The uniform block at `@group(0) @binding(1)` is 224 bytes of `f32`:
    /// `geometry: vec4`, `local_x: vec4`, `local_y: vec4` (rows of the
    /// inverse local matrix, `(a, c, tx, _)` and `(b, d, ty, _)`),
    /// `params: vec4` (`tile mode`, `stop count`, `stops premultiplied`,
    /// `paint alpha`), `positions: array<vec4, 2>` (8 ascending stop
    /// positions) and `colors: array<vec4, 8>`. Tile mode is 0 = clamp,
    /// 1 = repeat, 2 = mirror, 3 = decal.
    /// [`crate::paint_bridge::paint_to_pipeline`] packs it from a paint.
    pub const RADIAL_GRADIENT_FS: &str = concat!(
        gradient_common_wgsl!(),
        r"
@fragment
fn fs_main(@location(0) local_position: vec2<f32>) -> @location(0) vec4<f32> {
    let p = gradient_local(local_position);
    let dist = length(p - gradient.geometry.xy);
    let radius = gradient.geometry.z;
    // `paint_bridge` never packs a degenerate radius (it resolves those
    // gradients to the single colour Skia's rule gives them), so the radius
    // is positive here; the `max` only keeps a hand-packed zero from
    // producing NaN.
    let t = dist / max(radius, 1e-12);
    return gradient_color(t);
}
"
    );

    /// Sweep (angular) gradient fragment shader.
    ///
    /// `geometry` is `(center.x, center.y, start angle, end angle)`, angles
    /// in degrees. The angle of a pixel is measured from the +x axis towards
    /// +y (clockwise in a y-down device space) in `[0, 360)`, and maps to
    /// `t = (angle - start) / (end - start)`. The rest of the uniform block
    /// is described on [`RADIAL_GRADIENT_FS`].
    pub const SWEEP_GRADIENT_FS: &str = concat!(
        gradient_common_wgsl!(),
        r"
@fragment
fn fs_main(@location(0) local_position: vec2<f32>) -> @location(0) vec4<f32> {
    let d = gradient_local(local_position) - gradient.geometry.xy;
    var angle = 0.0;
    // atan2(0, 0) is undefined in WGSL; the centre takes angle 0.
    if d.x != 0.0 || d.y != 0.0 {
        angle = degrees(atan2(d.y, d.x));
    }
    if angle < 0.0 {
        angle = angle + 360.0;
    }
    // `paint_bridge` never packs equal, reversed or non-finite angles (it
    // plans those as `SkGradientShader::MakeSweep` does); the test only
    // keeps hand-packed equal angles from dividing by zero.
    let sweep = gradient.geometry.w - gradient.geometry.z;
    var t = 0.0;
    if abs(sweep) >= 1e-10 {
        t = (angle - gradient.geometry.z) / sweep;
    }
    return gradient_color(t);
}
"
    );

    /// Two-point conical gradient fragment shader.
    ///
    /// `geometry` is `(start.x, start.y, end.x, end.y)`, the centres of the
    /// two circles; their radii travel in the otherwise unused fourth
    /// components of `local_x` (start radius) and `local_y` (end radius).
    /// The rest of the uniform block is described on [`RADIAL_GRADIENT_FS`].
    ///
    /// A pixel `P` takes the `t` for which it lies on the circle with centre
    /// `mix(start, end, t)` and radius `r(t) = mix(r0, r1, t)`: the larger
    /// root of the quadratic if `r(t) >= 0` there, else the smaller root if
    /// its radius is non-negative. Pixels with no such `t` are outside the
    /// cone and transparent. This is the solve of
    /// `skia_rs_paint::shader::TwoPointConicalGradient`, which covers the
    /// concentric, focal and "one circle inside the other" cases alike.
    pub const TWO_POINT_CONICAL_GRADIENT_FS: &str = concat!(
        gradient_common_wgsl!(),
        r"
@fragment
fn fs_main(@location(0) local_position: vec2<f32>) -> @location(0) vec4<f32> {
    let p = gradient_local(local_position);
    let c0 = gradient.geometry.xy;
    let r0 = gradient.local_x.w;
    let d = gradient.geometry.zw - c0;
    let dr = gradient.local_y.w - r0;
    let e = p - c0;

    // |e - t*d|^2 = (r0 + t*dr)^2  =>  a*t^2 + b*t + c = 0
    let a = dot(d, d) - dr * dr;
    let b = -2.0 * (dot(e, d) + r0 * dr);
    let c = dot(e, e) - r0 * r0;

    var t = 0.0;
    var inside = false;
    // The quadratic degenerates to a linear equation when the focal point
    // lies on the end circle (`|d| == |dr|`). `a` is then rounding noise of
    // the size of its operands, so the test must be relative: an absolute
    // epsilon sent these gradients through the quadratic with a garbage `a`.
    if abs(a) <= 1e-5 * max(dot(d, d), dr * dr) {
        // Linear case: a single root, valid where the radius is not negative.
        if abs(b) >= 1e-7 {
            t = -c / b;
            inside = r0 + t * dr >= 0.0;
        }
    } else {
        let disc = b * b - 4.0 * a * c;
        if disc >= 0.0 {
            let root = sqrt(disc);
            let t0 = (-b + root) / (2.0 * a);
            let t1 = (-b - root) / (2.0 * a);
            let larger = max(t0, t1);
            let smaller = min(t0, t1);
            if r0 + larger * dr >= 0.0 {
                t = larger;
                inside = true;
            } else if r0 + smaller * dr >= 0.0 {
                t = smaller;
                inside = true;
            }
        }
    }
    if !inside {
        return vec4<f32>(0.0);
    }
    return gradient_color(t);
}
"
    );

    /// Image shader fragment shader (pairs with [`GRADIENT_VS`], which
    /// passes the vertex position through).
    ///
    /// Unlike [`TEXTURED_FS`], which samples at texture coordinates taken
    /// from the vertex buffer, this evaluates an image *shader*: the texture
    /// coordinate is computed per pixel from the geometry position, so the
    /// shader's local matrix and `Decal` tiling are honored. Bind the image
    /// (premultiplied) at `@binding(1)` and a sampler at `@binding(2)` whose
    /// address modes implement clamp / repeat / mirror tiling and whose
    /// filter is the shader's (see
    /// [`crate::paint_bridge::image_sampler_state`]).
    ///
    /// Uniform block (`@group(0) @binding(3)`, 64 bytes of `f32`):
    ///
    /// | offset | field     | contents                                                |
    /// |--------|-----------|---------------------------------------------------------|
    /// | 0      | `local_x` | `(a, c, tx, _)`: image x in pixels = `a*x + c*y + tx`   |
    /// | 16     | `local_y` | `(b, d, ty, _)`: image y in pixels = `b*x + d*y + ty`   |
    /// | 32     | `size`    | `(width, height, 1/width, 1/height)` of the image       |
    /// | 48     | `params`  | `(decal x, decal y, linear filter, paint alpha)`        |
    ///
    /// A `Decal` axis (flag 1) is transparent outside the image: with
    /// nearest filtering wherever the pixel coordinate is outside
    /// `[0, size)`, with linear filtering (flag 1) fading over the half
    /// texel either side of the edge, exactly as bilinear filtering against
    /// transparent neighbours does. The sampler of a `Decal` axis must clamp
    /// to edge.
    pub const IMAGE_SHADER_FS: &str = r"
@group(0) @binding(1)
var t_texture: texture_2d<f32>;
@group(0) @binding(2)
var s_sampler: sampler;

struct ImageUniforms {
    local_x: vec4<f32>,
    local_y: vec4<f32>,
    size: vec4<f32>,
    params: vec4<f32>,
};

@group(0) @binding(3)
var<uniform> image: ImageUniforms;

// Fraction of a decal axis' sample that comes from inside the image.
fn decal_coverage(coord: f32, size: f32, bilinear: bool) -> f32 {
    if bilinear {
        return clamp(coord + 0.5, 0.0, 1.0) * clamp(size - coord + 0.5, 0.0, 1.0);
    }
    if coord >= 0.0 && coord < size {
        return 1.0;
    }
    return 0.0;
}

@fragment
fn fs_main(@location(0) local_position: vec2<f32>) -> @location(0) vec4<f32> {
    let h = vec3<f32>(local_position, 1.0);
    let pixel = vec2<f32>(dot(image.local_x.xyz, h), dot(image.local_y.xyz, h));
    let color = textureSample(t_texture, s_sampler, pixel * image.size.zw);
    let bilinear = image.params.z > 0.5;
    var coverage = image.params.w;
    if image.params.x > 0.5 {
        coverage = coverage * decal_coverage(pixel.x, image.size.x, bilinear);
    }
    if image.params.y > 0.5 {
        coverage = coverage * decal_coverage(pixel.y, image.size.y, bilinear);
    }
    return color * coverage;
}
";

    /// Blur compute shader.
    pub const BLUR_CS: &str = r"
@group(0) @binding(0)
var input_texture: texture_2d<f32>;
@group(0) @binding(1)
var output_texture: texture_storage_2d<rgba8unorm, write>;

// Layout (std140-style, 16 bytes total): `direction` first so the vec2
// lands at offset 0, then `radius` at offset 8 and `_padding` at offset 12.
// Declaring `radius` first put `direction` at offset 8 (vec2 alignment) and
// `_padding` at 16, a 24-byte block that did not match the intended
// 16-byte CPU-side packing.
struct BlurParams {
    direction: vec2<f32>,
    radius: i32,
    _padding: f32,
};

@group(0) @binding(2)
var<uniform> params: BlurParams;

@compute @workgroup_size(8, 8)
fn cs_main(@builtin(global_invocation_id) global_id: vec3<u32>) {
    let dims = textureDimensions(input_texture);
    let coord = vec2<i32>(global_id.xy);

    if coord.x >= i32(dims.x) || coord.y >= i32(dims.y) {
        return;
    }

    var color = vec4<f32>(0.0);
    var weight_sum = 0.0;

    // A negative radius would skip the loop and divide by a zero weight sum.
    let radius = max(params.radius, 0);
    for (var i = -radius; i <= radius; i++) {
        let offset = vec2<i32>(params.direction * f32(i));
        let sample_coord = clamp(coord + offset, vec2<i32>(0), vec2<i32>(dims) - 1);
        let weight = 1.0 - abs(f32(i)) / f32(radius + 1);
        color += textureLoad(input_texture, sample_coord, 0) * weight;
        weight_sum += weight;
    }

    textureStore(output_texture, coord, color / weight_sum);
}
";

    /// Blit vertex shader (full-screen quad).
    pub const BLIT_VS: &str = r"
struct VertexOutput {
    @builtin(position) position: vec4<f32>,
    @location(0) tex_coord: vec2<f32>,
};

@vertex
fn vs_main(@builtin(vertex_index) vertex_index: u32) -> VertexOutput {
    var positions = array<vec2<f32>, 6>(
        vec2<f32>(-1.0, -1.0),
        vec2<f32>(1.0, -1.0),
        vec2<f32>(1.0, 1.0),
        vec2<f32>(-1.0, -1.0),
        vec2<f32>(1.0, 1.0),
        vec2<f32>(-1.0, 1.0),
    );
    var tex_coords = array<vec2<f32>, 6>(
        vec2<f32>(0.0, 1.0),
        vec2<f32>(1.0, 1.0),
        vec2<f32>(1.0, 0.0),
        vec2<f32>(0.0, 1.0),
        vec2<f32>(1.0, 0.0),
        vec2<f32>(0.0, 0.0),
    );

    var output: VertexOutput;
    output.position = vec4<f32>(positions[vertex_index], 0.0, 1.0);
    output.tex_coord = tex_coords[vertex_index];
    return output;
}
";

    /// Blit fragment shader.
    pub const BLIT_FS: &str = r"
@group(0) @binding(0)
var t_texture: texture_2d<f32>;
@group(0) @binding(1)
var s_sampler: sampler;

@fragment
fn fs_main(@location(0) tex_coord: vec2<f32>) -> @location(0) vec4<f32> {
    return textureSample(t_texture, s_sampler, tex_coord);
}
";

    /// Path fill vertex shader (for stencil-then-cover).
    pub const PATH_FILL_VS: &str = r"
struct VertexInput {
    @location(0) position: vec2<f32>,
};

struct VertexOutput {
    @builtin(position) position: vec4<f32>,
};

struct Uniforms {
    transform: mat4x4<f32>,
};

@group(0) @binding(0)
var<uniform> uniforms: Uniforms;

@vertex
fn vs_main(input: VertexInput) -> VertexOutput {
    var output: VertexOutput;
    output.position = uniforms.transform * vec4<f32>(input.position, 0.0, 1.0);
    return output;
}
";

    /// Path fill fragment shader (for stencil).
    pub const PATH_STENCIL_FS: &str = r"
@fragment
fn fs_main() {
    // No color output, only writing to stencil
}
";

    /// Path cover fragment shader (for final color).
    pub const PATH_COVER_FS: &str = r"
struct Uniforms {
    color: vec4<f32>,
};

@group(0) @binding(1)
var<uniform> uniforms: Uniforms;

@fragment
fn fs_main() -> @location(0) vec4<f32> {
    // Premultiplied output for the stencil-then-cover color pass.
    let c = uniforms.color;
    return vec4<f32>(c.rgb * c.a, c.a);
}
";
}

/// Detailed validation result for WGSL shaders.
#[derive(Debug, Clone)]
pub struct ValidationReport {
    /// True if naga successfully parsed the source.
    pub valid: bool,
    /// Human-readable error message if parsing failed.
    pub error: Option<String>,
}

impl ValidationReport {
    /// Convenience: true when the shader parses.
    #[must_use]
    pub const fn is_valid(&self) -> bool {
        self.valid
    }

    /// Get the error message, if any.
    #[must_use]
    pub fn error(&self) -> Option<&str> {
        self.error.as_deref()
    }
}

/// Most validation results a [`ShaderCompiler`] keeps cached.
const VALIDATION_CACHE_MAX_ENTRIES: usize = 256;

/// Most bytes of shader source a [`ShaderCompiler`] keeps cached; a larger
/// source is validated but never cached.
const VALIDATION_CACHE_MAX_BYTES: usize = 4 * 1024 * 1024;

/// Bounded cache of validation results, keyed by the full source text (a
/// hash key could collide and hand back another shader's verdict).
#[derive(Default)]
struct ValidationCache {
    reports: HashMap<String, ValidationReport>,
    /// Total length of the cached sources.
    bytes: usize,
}

impl ValidationCache {
    fn insert(&mut self, source: &str, report: ValidationReport) {
        if source.len() > VALIDATION_CACHE_MAX_BYTES || self.reports.contains_key(source) {
            return;
        }
        if self.reports.len() >= VALIDATION_CACHE_MAX_ENTRIES
            || self.bytes + source.len() > VALIDATION_CACHE_MAX_BYTES
        {
            // Simple and bounded: start over rather than track recency.
            self.reports.clear();
            self.bytes = 0;
        }
        self.bytes += source.len();
        self.reports.insert(source.to_owned(), report);
    }
}

/// Shader compiler for WGSL shaders.
pub struct ShaderCompiler {
    /// Cached shader source validation results.
    validation_cache: parking_lot::RwLock<ValidationCache>,
}

impl ShaderCompiler {
    /// Create a new shader compiler.
    #[must_use]
    pub fn new() -> Self {
        Self {
            validation_cache: parking_lot::RwLock::new(ValidationCache::default()),
        }
    }

    /// Validate WGSL shader source.
    ///
    /// Returns true if the shader is valid WGSL according to naga's WGSL
    /// front-end parser. This is the same parser that wgpu uses internally,
    /// so a passing shader here will also be accepted by wgpu's pipeline
    /// creation (modulo target-specific limits).
    pub fn validate(&self, source: &str) -> bool {
        self.validate_detailed(source).valid
    }

    /// Validate WGSL and return a detailed report with the first parse error.
    ///
    /// Results are cached by source text (up to a bounded number of entries
    /// and bytes), so repeated calls on the same source are free.
    pub fn validate_detailed(&self, source: &str) -> ValidationReport {
        if let Some(report) = self.validation_cache.read().reports.get(source) {
            return report.clone();
        }

        let report = Self::naga_validate(source);
        self.validation_cache.write().insert(source, report.clone());
        report
    }

    /// Number of cached validation results.
    #[cfg(test)]
    fn validation_cache_len(&self) -> usize {
        self.validation_cache.read().reports.len()
    }

    /// Total bytes of cached shader source.
    #[cfg(test)]
    fn validation_cache_bytes(&self) -> usize {
        self.validation_cache.read().bytes
    }

    /// Parse WGSL via naga and produce a `ValidationReport`.
    ///
    /// Historically this function used substring matching ("@vertex" + "fn ")
    /// which accepted essentially any text. That defeated the point of
    /// advertising shader validation: malformed shaders only surfaced at
    /// pipeline-creation time with cryptic backend errors.
    ///
    /// We now run two passes:
    ///   1. `naga::front::wgsl::parse_str` — catches syntax errors and
    ///      undeclared-identifier errors.
    ///   2. `naga::valid::Validator` with the default capabilities — catches
    ///      semantic errors (wrong return type, bad bind-group layout,
    ///      incompatible operations, etc.) that only surface after the
    ///      module IR has been built.
    fn naga_validate(source: &str) -> ValidationReport {
        let module = match naga::front::wgsl::parse_str(source) {
            Ok(m) => m,
            Err(err) => {
                return ValidationReport {
                    valid: false,
                    error: Some(err.emit_to_string(source)),
                };
            }
        };

        let mut validator = naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::all(),
        );
        match validator.validate(&module) {
            Ok(_info) => ValidationReport {
                valid: true,
                error: None,
            },
            Err(err) => ValidationReport {
                valid: false,
                error: Some(format!("WGSL validation failed: {err}")),
            },
        }
    }

    /// Preprocess shader source, substituting `${NAME}` with `defines[NAME]`.
    ///
    /// Substitution is a single left-to-right pass: a value that itself
    /// contains `${...}` is inserted verbatim, not expanded again, so the
    /// result never depends on the map's iteration order. References to
    /// names not in `defines` (and an unterminated `${`) are left as written.
    pub fn preprocess(&self, source: &str, defines: &HashMap<String, String>) -> String {
        let mut result = String::with_capacity(source.len());
        let mut rest = source;
        while let Some(start) = rest.find("${") {
            result.push_str(&rest[..start]);
            let after = &rest[start + 2..];
            let Some(end) = after.find('}') else {
                result.push_str(&rest[start..]);
                return result;
            };
            let (reference, tail) = rest[start..].split_at(2 + end + 1);
            match defines.get(&after[..end]) {
                Some(value) => result.push_str(value),
                None => result.push_str(reference),
            }
            rest = tail;
        }
        result.push_str(rest);
        result
    }

    /// Get a combined shader module source.
    pub fn combine_shaders(&self, vertex: &str, fragment: &str) -> String {
        format!("// Vertex Shader\n{vertex}\n\n// Fragment Shader\n{fragment}")
    }
}

impl Default for ShaderCompiler {
    fn default() -> Self {
        Self::new()
    }
}

/// Shader library for managing commonly used shaders.
pub struct ShaderLibrary {
    /// Named shaders.
    shaders: HashMap<String, String>,
}

impl ShaderLibrary {
    /// Create a new shader library with built-in shaders.
    #[must_use]
    pub fn new() -> Self {
        let mut shaders = HashMap::new();

        // Add built-in shaders
        shaders.insert(
            "solid_color_vs".to_string(),
            builtin::SOLID_COLOR_VS.to_string(),
        );
        shaders.insert(
            "solid_color_fs".to_string(),
            builtin::SOLID_COLOR_FS.to_string(),
        );
        shaders.insert("textured_vs".to_string(), builtin::TEXTURED_VS.to_string());
        shaders.insert("textured_fs".to_string(), builtin::TEXTURED_FS.to_string());
        shaders.insert("gradient_vs".to_string(), builtin::GRADIENT_VS.to_string());
        shaders.insert(
            "linear_gradient_fs".to_string(),
            builtin::LINEAR_GRADIENT_FS.to_string(),
        );
        shaders.insert(
            "radial_gradient_fs".to_string(),
            builtin::RADIAL_GRADIENT_FS.to_string(),
        );
        shaders.insert(
            "sweep_gradient_fs".to_string(),
            builtin::SWEEP_GRADIENT_FS.to_string(),
        );
        shaders.insert(
            "two_point_conical_gradient_fs".to_string(),
            builtin::TWO_POINT_CONICAL_GRADIENT_FS.to_string(),
        );
        shaders.insert(
            "image_shader_fs".to_string(),
            builtin::IMAGE_SHADER_FS.to_string(),
        );
        shaders.insert("blur_cs".to_string(), builtin::BLUR_CS.to_string());
        shaders.insert("blit_vs".to_string(), builtin::BLIT_VS.to_string());
        shaders.insert("blit_fs".to_string(), builtin::BLIT_FS.to_string());
        shaders.insert(
            "path_fill_vs".to_string(),
            builtin::PATH_FILL_VS.to_string(),
        );
        shaders.insert(
            "path_stencil_fs".to_string(),
            builtin::PATH_STENCIL_FS.to_string(),
        );
        shaders.insert(
            "path_cover_fs".to_string(),
            builtin::PATH_COVER_FS.to_string(),
        );

        Self { shaders }
    }

    /// Get a shader by name.
    #[must_use]
    pub fn get(&self, name: &str) -> Option<&str> {
        self.shaders.get(name).map(std::string::String::as_str)
    }

    /// Add a custom shader.
    pub fn add(&mut self, name: impl Into<String>, source: impl Into<String>) {
        self.shaders.insert(name.into(), source.into());
    }

    /// Check if a shader exists.
    #[must_use]
    pub fn contains(&self, name: &str) -> bool {
        self.shaders.contains_key(name)
    }

    /// List all shader names.
    pub fn names(&self) -> impl Iterator<Item = &str> {
        self.shaders.keys().map(std::string::String::as_str)
    }
}

impl Default for ShaderLibrary {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_shader_validation() {
        let compiler = ShaderCompiler::new();

        // Valid vertex shader
        assert!(compiler.validate(builtin::SOLID_COLOR_VS));

        // Valid fragment shader
        assert!(compiler.validate(builtin::SOLID_COLOR_FS));

        // Invalid: not WGSL at all.
        assert!(!compiler.validate("let x = 1;"));
    }

    #[test]
    fn test_shader_validation_rejects_malformed_wgsl() {
        // Regression test for C-4/T-4: the old substring check accepted any
        // string containing "@vertex" and "fn ". naga-backed validation
        // must reject shaders with real syntax/type errors.
        let compiler = ShaderCompiler::new();

        // Syntax error: missing closing brace.
        let bad_syntax = r"
@vertex
fn vs_main() -> @builtin(position) vec4<f32> {
    return vec4<f32>(0.0, 0.0, 0.0, 1.0);
";
        assert!(!compiler.validate(bad_syntax));

        // Undeclared identifier.
        let undeclared = r"
@vertex
fn vs_main() -> @builtin(position) vec4<f32> {
    return undeclared_variable;
}
";
        assert!(!compiler.validate(undeclared));

        // Wrong type in return.
        let type_error = r"
@fragment
fn fs_main() -> @location(0) vec4<f32> {
    return 42;
}
";
        assert!(!compiler.validate(type_error));

        // The detailed report should include an error string for these.
        let report = compiler.validate_detailed(bad_syntax);
        assert!(!report.is_valid());
        assert!(report.error().is_some());
    }

    #[test]
    fn test_shader_validation_accepts_all_builtins() {
        // Every built-in WGSL shader must actually parse — previously this
        // was implicitly true because the substring check was trivial.
        let compiler = ShaderCompiler::new();
        for (name, src) in [
            ("SOLID_COLOR_VS", builtin::SOLID_COLOR_VS),
            ("SOLID_COLOR_FS", builtin::SOLID_COLOR_FS),
            ("TEXTURED_VS", builtin::TEXTURED_VS),
            ("TEXTURED_FS", builtin::TEXTURED_FS),
            ("GRADIENT_VS", builtin::GRADIENT_VS),
            ("LINEAR_GRADIENT_FS", builtin::LINEAR_GRADIENT_FS),
            ("RADIAL_GRADIENT_FS", builtin::RADIAL_GRADIENT_FS),
            ("SWEEP_GRADIENT_FS", builtin::SWEEP_GRADIENT_FS),
            (
                "TWO_POINT_CONICAL_GRADIENT_FS",
                builtin::TWO_POINT_CONICAL_GRADIENT_FS,
            ),
            ("IMAGE_SHADER_FS", builtin::IMAGE_SHADER_FS),
            ("BLUR_CS", builtin::BLUR_CS),
            ("BLIT_VS", builtin::BLIT_VS),
            ("BLIT_FS", builtin::BLIT_FS),
            ("PATH_FILL_VS", builtin::PATH_FILL_VS),
            ("PATH_STENCIL_FS", builtin::PATH_STENCIL_FS),
            ("PATH_COVER_FS", builtin::PATH_COVER_FS),
        ] {
            let report = compiler.validate_detailed(src);
            assert!(
                report.is_valid(),
                "built-in shader {} failed WGSL validation: {:?}",
                name,
                report.error()
            );
        }
    }

    #[test]
    fn test_color_shaders_output_premultiplied() {
        // Regression: solid + gradient fragment shaders must premultiply their
        // color output so it feeds the premultiplied blend pipeline. Assert on
        // the WGSL content and that it still validates.
        let compiler = ShaderCompiler::new();
        for (name, src) in [
            ("SOLID_COLOR_FS", builtin::SOLID_COLOR_FS),
            ("LINEAR_GRADIENT_FS", builtin::LINEAR_GRADIENT_FS),
            ("RADIAL_GRADIENT_FS", builtin::RADIAL_GRADIENT_FS),
            ("SWEEP_GRADIENT_FS", builtin::SWEEP_GRADIENT_FS),
            ("PATH_COVER_FS", builtin::PATH_COVER_FS),
        ] {
            assert!(
                src.contains(".rgb * ") && src.contains(".a"),
                "shader {name} must premultiply rgb by alpha"
            );
            assert!(
                compiler.validate(src),
                "shader {name} must remain valid WGSL"
            );
        }
    }

    #[test]
    fn test_shader_library() {
        let library = ShaderLibrary::new();

        assert!(library.contains("solid_color_vs"));
        assert!(library.contains("solid_color_fs"));
        assert!(library.contains("textured_vs"));
        assert!(library.contains("blur_cs"));

        let vs = library.get("solid_color_vs").unwrap();
        assert!(vs.contains("@vertex"));
    }

    #[test]
    fn test_shader_preprocess() {
        let compiler = ShaderCompiler::new();
        let source = "const VALUE: f32 = ${MY_VALUE};";
        let mut defines = HashMap::new();
        defines.insert("MY_VALUE".to_string(), "42.0".to_string());

        let processed = compiler.preprocess(source, &defines);
        assert_eq!(processed, "const VALUE: f32 = 42.0;");
    }

    #[test]
    fn test_shader_preprocess_is_single_pass_and_deterministic() {
        // Regression: defines were substituted one after another in HashMap
        // order, so a value containing `${...}` was re-expanded or not
        // depending on the (randomised) iteration order.
        let compiler = ShaderCompiler::new();
        for _ in 0..32 {
            let mut defines = HashMap::new();
            defines.insert("A".to_string(), "${B}".to_string());
            defines.insert("B".to_string(), "x".to_string());
            assert_eq!(compiler.preprocess("${A} ${B}", &defines), "${B} x");
        }
        // Unknown names and unterminated references are left as written.
        let mut defines = HashMap::new();
        defines.insert("B".to_string(), "x".to_string());
        assert_eq!(
            compiler.preprocess("${C} $B ${B} ${B", &defines),
            "${C} $B x ${B"
        );
    }

    #[test]
    fn test_validation_cache_is_bounded() {
        // Regression: every distinct source validated was cached forever.
        let compiler = ShaderCompiler::new();
        let valid = "fn f() {}";
        for i in 0..(VALIDATION_CACHE_MAX_ENTRIES * 2) {
            compiler.validate(&format!("fn f{i}() {{}}"));
            assert!(compiler.validation_cache_len() <= VALIDATION_CACHE_MAX_ENTRIES);
        }
        assert!(compiler.validate(valid));
        assert!(!compiler.validate("fn f( {"));
        // A source past the byte budget is validated but never cached.
        let huge = format!("{valid}//{}", "x".repeat(VALIDATION_CACHE_MAX_BYTES));
        assert!(compiler.validate(&huge));
        assert!(compiler.validation_cache_bytes() <= VALIDATION_CACHE_MAX_BYTES);
    }

    #[test]
    fn test_builtin_shaders() {
        // Verify all builtin shaders have required components
        let compiler = ShaderCompiler::new();

        assert!(compiler.validate(builtin::SOLID_COLOR_VS));
        assert!(compiler.validate(builtin::SOLID_COLOR_FS));
        assert!(compiler.validate(builtin::TEXTURED_VS));
        assert!(compiler.validate(builtin::TEXTURED_FS));
        assert!(compiler.validate(builtin::GRADIENT_VS));
        assert!(compiler.validate(builtin::LINEAR_GRADIENT_FS));
        assert!(compiler.validate(builtin::RADIAL_GRADIENT_FS));
        assert!(compiler.validate(builtin::SWEEP_GRADIENT_FS));
        assert!(ShaderLibrary::new().contains("sweep_gradient_fs"));
        assert!(compiler.validate(builtin::BLUR_CS));
        assert!(compiler.validate(builtin::BLIT_VS));
        assert!(compiler.validate(builtin::BLIT_FS));
    }

    #[test]
    fn test_blur_params_uniform_layout_is_16_bytes() {
        // Regression: with `radius: i32` declared first, WGSL placed
        // `direction` at offset 8 and `_padding` at 16 (24-byte block), not
        // the 16 bytes the explicit padding field was meant to produce.
        let module = naga::front::wgsl::parse_str(builtin::BLUR_CS).expect("BLUR_CS parses");
        let (_, ty) = module
            .types
            .iter()
            .find(|(_, t)| t.name.as_deref() == Some("BlurParams"))
            .expect("BlurParams struct");
        let naga::TypeInner::Struct { members, span } = &ty.inner else {
            panic!("BlurParams is not a struct");
        };
        assert_eq!(*span, 16);
        let offset_of = |name: &str| {
            members
                .iter()
                .find(|m| m.name.as_deref() == Some(name))
                .map(|m| m.offset)
        };
        assert_eq!(offset_of("direction"), Some(0));
        assert_eq!(offset_of("radius"), Some(8));
        assert_eq!(offset_of("_padding"), Some(12));
    }

    #[test]
    fn test_radial_gradient_guards_zero_radius() {
        // The division is guarded; degenerate radii are resolved by
        // `paint_bridge` before they reach the shader.
        assert!(builtin::RADIAL_GRADIENT_FS.contains("dist / max(radius, 1e-12)"));
        assert!(ShaderCompiler::new().validate(builtin::RADIAL_GRADIENT_FS));
        assert!(ShaderCompiler::new().validate(builtin::BLUR_CS));
    }

    #[test]
    fn test_gradient_uniform_layout_matches_the_packed_block() {
        // The offsets `paint_bridge` packs to must be the offsets naga lays
        // the WGSL struct out at, for every gradient shader.
        for (name, source) in [
            ("linear", builtin::LINEAR_GRADIENT_FS),
            ("radial", builtin::RADIAL_GRADIENT_FS),
            ("sweep", builtin::SWEEP_GRADIENT_FS),
            ("conical", builtin::TWO_POINT_CONICAL_GRADIENT_FS),
        ] {
            let module = naga::front::wgsl::parse_str(source).expect(name);
            let (_, uniforms) = module
                .types
                .iter()
                .find(|(_, ty)| ty.name.as_deref() == Some("GradientUniforms"))
                .expect("GradientUniforms struct");
            let naga::TypeInner::Struct { members, span } = &uniforms.inner else {
                panic!("GradientUniforms is not a struct");
            };
            let offsets: Vec<(&str, u32)> = members
                .iter()
                .map(|m| (m.name.as_deref().unwrap_or(""), m.offset))
                .collect();
            assert_eq!(
                offsets,
                vec![
                    ("geometry", 0),
                    ("local_x", 16),
                    ("local_y", 32),
                    ("params", 48),
                    ("positions", 64),
                    ("colors", 96),
                ],
                "{name}"
            );
            assert_eq!(*span as usize, crate::paint_bridge::GRADIENT_UNIFORM_SIZE);
        }
    }

    #[test]
    fn test_image_uniform_layout_matches_the_packed_block() {
        let module = naga::front::wgsl::parse_str(builtin::IMAGE_SHADER_FS).expect("parses");
        let (_, uniforms) = module
            .types
            .iter()
            .find(|(_, ty)| ty.name.as_deref() == Some("ImageUniforms"))
            .expect("ImageUniforms struct");
        let naga::TypeInner::Struct { members, span } = &uniforms.inner else {
            panic!("ImageUniforms is not a struct");
        };
        let offsets: Vec<(&str, u32)> = members
            .iter()
            .map(|m| (m.name.as_deref().unwrap_or(""), m.offset))
            .collect();
        assert_eq!(
            offsets,
            vec![
                ("local_x", 0),
                ("local_y", 16),
                ("size", 32),
                ("params", 48)
            ]
        );
        assert_eq!(*span as usize, crate::paint_bridge::IMAGE_UNIFORM_SIZE);
    }
}
