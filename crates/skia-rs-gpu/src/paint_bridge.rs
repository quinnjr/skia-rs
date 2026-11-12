//! Bridge from `skia_rs_paint::Paint` to GPU pipeline descriptors + uniforms.
//!
//! This module closes the gap between the paint-level drawing API (colors,
//! shaders, blend modes, fill/stroke style) and the GPU-level pipeline
//! configuration (WGSL source, vertex layout, blend state, uniform layout).
//!
//! The previous state of the crate defined both sides — `Paint` in
//! `skia_rs_paint`, pipelines in `skia_rs_gpu::pipeline` — with no wiring
//! between them. A consumer holding a `Paint::LinearGradient` could not
//! select the GPU gradient shader, and the GPU gradient uniforms could not
//! be populated from the paint.
//!
//! The bridge has two concerns:
//!
//! * **Pipeline selection.** Map `Paint::shader()` + `Paint::blend_mode()`
//!   to a `PipelineSelection` describing which built-in shader and blend
//!   state the pipeline cache should use. Identical inputs yield identical
//!   selections, so the pipeline cache can key on it directly.
//! * **Uniform packing.** Flatten shader parameters (gradient endpoints,
//!   colors, tile mode) into a `Vec<u8>` matching the WGSL uniform block
//!   layout for that shader, so the caller can write it straight into a
//!   uniform buffer.
//!
//! Callers use it like so:
//! ```no_run
//! # use skia_rs_paint::Paint;
//! # use skia_rs_gpu::paint_bridge::paint_to_pipeline;
//! # let paint = Paint::default();
//! let plan = paint_to_pipeline(&paint);
//! // plan.pipeline_key identifies which cached pipeline to use
//! // plan.uniforms is the bytes to upload to the uniform buffer
//! ```

use crate::pipeline::{
    BlendComponent, BlendFactor, BlendOperation, BlendState, ColorTargetState, PipelineKey,
    RenderPipelineDescriptor, VertexAttribute, VertexBufferLayout, VertexFormat,
};
use crate::shader::builtin;
use crate::texture::TextureFormat;
use skia_rs_core::{Color4f, Matrix, Rect};
use skia_rs_paint::shader::{
    ImageShader, LinearGradient, RadialGradient, SamplingOptions, Shader, ShaderKind, ShaderRef,
    SweepGradient, TileMode,
};
use skia_rs_paint::{BlendMode, Paint, Style};

/// Which built-in GPU shader a paint maps to.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum BuiltinShader {
    /// Solid color fill (no shader / `ColorShader`).
    SolidColor,
    /// Linear gradient.
    LinearGradient,
    /// Radial gradient.
    RadialGradient,
    /// Sweep (angular) gradient.
    SweepGradient,
    /// Image/texture fill.
    Image,
    /// The paint's shader cannot be drawn faithfully by the built-in
    /// library: a shader kind it has no GPU shader for, or a parameter it
    /// cannot express (see [`paint_to_pipeline`]). The plan then draws the
    /// paint's own solid color; callers that need the real shader must
    /// handle this case themselves.
    Unsupported,
}

impl BuiltinShader {
    /// Return the vertex and fragment WGSL source for this built-in.
    #[must_use]
    pub const fn wgsl_sources(self) -> (&'static str, &'static str) {
        match self {
            // `Unsupported` falls back to the solid-color built-in.
            Self::SolidColor | Self::Unsupported => {
                (builtin::SOLID_COLOR_VS, builtin::SOLID_COLOR_FS)
            }
            Self::LinearGradient => (builtin::GRADIENT_VS, builtin::LINEAR_GRADIENT_FS),
            Self::RadialGradient => (builtin::GRADIENT_VS, builtin::RADIAL_GRADIENT_FS),
            Self::SweepGradient => (builtin::GRADIENT_VS, builtin::SWEEP_GRADIENT_FS),
            Self::Image => (builtin::TEXTURED_VS, builtin::TEXTURED_FS),
        }
    }
}

/// Whether the destination should be read back during blending.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum BlendClass {
    /// Blend mode decomposes into standard Porter-Duff factors.
    PorterDuff,
    /// Advanced (non-separable) blend mode — requires shader-side handling.
    Advanced,
}

/// Translate a `BlendMode` into a GPU-level `BlendState`.
///
/// Every Porter-Duff mode maps cleanly to source/destination factor pairs.
/// Advanced modes (Overlay, HSL, etc.) cannot be represented as a
/// fixed-function blend and require the shader to read the destination; we
/// still return a representative `BlendState` (alpha-over) plus a
/// `BlendClass::Advanced` tag so the caller knows it needs a read-modify-write
/// strategy (destination texture binding + custom shader) rather than the
/// fixed-function blender.
#[must_use]
#[allow(
    clippy::too_many_lines,
    reason = "exhaustive one-arm-per-BlendMode table; splitting it up would obscure the Porter-Duff mapping"
)]
pub const fn blend_mode_to_state(mode: BlendMode) -> (BlendState, BlendClass) {
    let (color, class) = match mode {
        BlendMode::Clear => (
            BlendComponent {
                src_factor: BlendFactor::Zero,
                dst_factor: BlendFactor::Zero,
                operation: BlendOperation::Add,
            },
            BlendClass::PorterDuff,
        ),
        BlendMode::Src => (
            BlendComponent {
                src_factor: BlendFactor::One,
                dst_factor: BlendFactor::Zero,
                operation: BlendOperation::Add,
            },
            BlendClass::PorterDuff,
        ),
        BlendMode::Dst => (
            BlendComponent {
                src_factor: BlendFactor::Zero,
                dst_factor: BlendFactor::One,
                operation: BlendOperation::Add,
            },
            BlendClass::PorterDuff,
        ),
        BlendMode::SrcOver => (
            BlendComponent {
                src_factor: BlendFactor::One,
                dst_factor: BlendFactor::OneMinusSrcAlpha,
                operation: BlendOperation::Add,
            },
            BlendClass::PorterDuff,
        ),
        BlendMode::DstOver => (
            BlendComponent {
                src_factor: BlendFactor::OneMinusDstAlpha,
                dst_factor: BlendFactor::One,
                operation: BlendOperation::Add,
            },
            BlendClass::PorterDuff,
        ),
        BlendMode::SrcIn => (
            BlendComponent {
                src_factor: BlendFactor::DstAlpha,
                dst_factor: BlendFactor::Zero,
                operation: BlendOperation::Add,
            },
            BlendClass::PorterDuff,
        ),
        BlendMode::DstIn => (
            BlendComponent {
                src_factor: BlendFactor::Zero,
                dst_factor: BlendFactor::SrcAlpha,
                operation: BlendOperation::Add,
            },
            BlendClass::PorterDuff,
        ),
        BlendMode::SrcOut => (
            BlendComponent {
                src_factor: BlendFactor::OneMinusDstAlpha,
                dst_factor: BlendFactor::Zero,
                operation: BlendOperation::Add,
            },
            BlendClass::PorterDuff,
        ),
        BlendMode::DstOut => (
            BlendComponent {
                src_factor: BlendFactor::Zero,
                dst_factor: BlendFactor::OneMinusSrcAlpha,
                operation: BlendOperation::Add,
            },
            BlendClass::PorterDuff,
        ),
        BlendMode::SrcATop => (
            BlendComponent {
                src_factor: BlendFactor::DstAlpha,
                dst_factor: BlendFactor::OneMinusSrcAlpha,
                operation: BlendOperation::Add,
            },
            BlendClass::PorterDuff,
        ),
        BlendMode::DstATop => (
            BlendComponent {
                src_factor: BlendFactor::OneMinusDstAlpha,
                dst_factor: BlendFactor::SrcAlpha,
                operation: BlendOperation::Add,
            },
            BlendClass::PorterDuff,
        ),
        BlendMode::Xor => (
            BlendComponent {
                src_factor: BlendFactor::OneMinusDstAlpha,
                dst_factor: BlendFactor::OneMinusSrcAlpha,
                operation: BlendOperation::Add,
            },
            BlendClass::PorterDuff,
        ),
        BlendMode::Plus => (
            BlendComponent {
                src_factor: BlendFactor::One,
                dst_factor: BlendFactor::One,
                operation: BlendOperation::Add,
            },
            BlendClass::PorterDuff,
        ),
        BlendMode::Modulate => (
            BlendComponent {
                src_factor: BlendFactor::Zero,
                dst_factor: BlendFactor::Src,
                operation: BlendOperation::Add,
            },
            BlendClass::PorterDuff,
        ),
        BlendMode::Screen => (
            BlendComponent {
                src_factor: BlendFactor::One,
                dst_factor: BlendFactor::OneMinusSrc,
                operation: BlendOperation::Add,
            },
            BlendClass::PorterDuff,
        ),
        // Non-separable and advanced modes cannot be expressed as fixed-
        // function factors. Return SrcOver as a sensible fallback and tag
        // the result so the caller knows to branch into the shader path.
        BlendMode::Overlay
        | BlendMode::Darken
        | BlendMode::Lighten
        | BlendMode::ColorDodge
        | BlendMode::ColorBurn
        | BlendMode::HardLight
        | BlendMode::SoftLight
        | BlendMode::Difference
        | BlendMode::Exclusion
        | BlendMode::Multiply
        | BlendMode::Hue
        | BlendMode::Saturation
        | BlendMode::Color
        | BlendMode::Luminosity => (
            BlendComponent {
                src_factor: BlendFactor::One,
                dst_factor: BlendFactor::OneMinusSrcAlpha,
                operation: BlendOperation::Add,
            },
            BlendClass::Advanced,
        ),
    };

    // Ganesh drives all four channels with a single fixed-function blend
    // formula (`skia/src/gpu/BlendFormula.cpp` `gBlendTable[0][0]`). On the
    // alpha channel, a color-referencing coefficient (SrcColor / DstColor)
    // resolves to the source/destination *alpha*. wgpu separates the color
    // and alpha components, so we reproduce the single-formula behavior by
    // mapping each color factor to its alpha-channel equivalent. This yields
    // per-mode alpha components rather than a hardwired SrcOver alpha.
    let alpha = BlendComponent {
        src_factor: to_alpha_factor(color.src_factor),
        dst_factor: to_alpha_factor(color.dst_factor),
        operation: color.operation,
    };

    (BlendState { color, alpha }, class)
}

/// Map a color-channel blend factor to the equivalent alpha-channel factor.
///
/// Fixed-function blending on the alpha channel treats a source/destination
/// *color* coefficient as the corresponding source/destination *alpha*
/// (there is no separate "color" for a single-component channel). Factors
/// that already reference alpha (or constants) are unchanged.
const fn to_alpha_factor(f: BlendFactor) -> BlendFactor {
    match f {
        BlendFactor::Src => BlendFactor::SrcAlpha,
        BlendFactor::OneMinusSrc => BlendFactor::OneMinusSrcAlpha,
        BlendFactor::Dst => BlendFactor::DstAlpha,
        BlendFactor::OneMinusDst => BlendFactor::OneMinusDstAlpha,
        other => other,
    }
}

/// Selection of pipeline parameters derived from a `Paint`.
#[derive(Debug, Clone)]
pub struct PipelineSelection {
    /// Which built-in shader to use.
    pub shader: BuiltinShader,
    /// Blend state for the colour target.
    pub blend: BlendState,
    /// Whether blending needs shader-side destination sampling.
    pub blend_class: BlendClass,
    /// Stroke vs fill style (affects vertex buffer contents, not shader).
    pub style: Style,
}

/// Flattened uniform bytes for a paint's shader.
///
/// The layout matches the `@group(0) @binding(1)` struct in the chosen
/// built-in WGSL source (`@binding(3)` for the textured shader). Callers copy
/// this directly into a uniform buffer: 16 bytes of RGBA for the solid-color
/// and textured shaders, [`GRADIENT_UNIFORM_SIZE`] bytes for the gradients.
#[derive(Debug, Clone)]
pub struct PaintUniforms {
    /// Raw bytes to upload.
    pub bytes: Vec<u8>,
}

impl PaintUniforms {
    /// Number of bytes in the uniform block.
    #[must_use]
    pub const fn len(&self) -> usize {
        self.bytes.len()
    }

    /// True if no uniform data is set.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.bytes.is_empty()
    }
}

/// Combined pipeline + uniform plan derived from a `Paint`.
#[derive(Debug, Clone)]
pub struct PaintPlan {
    /// Pipeline selection (selects which shader and blend state).
    pub selection: PipelineSelection,
    /// Uniforms to upload for the shader.
    pub uniforms: PaintUniforms,
    /// Cached pipeline key (matches `PipelineKey::from_descriptor`).
    pub pipeline_key: PipelineKey,
}

/// Translate a `Paint` into a `PaintPlan`.
///
/// Examines the paint's shader (if any) and blend mode, picks an appropriate
/// built-in GPU shader, builds the pipeline descriptor and key, and packs
/// the shader parameters into a uniform blob.
///
/// # What the plan carries
///
/// * **No shader / color shader**: the solid-color pipeline.
/// * **Linear, radial and sweep gradients**: every parameter is packed into
///   the gradient uniform block ([`GRADIENT_UNIFORM_SIZE`] bytes, layout on
///   [`crate::shader::builtin::RADIAL_GRADIENT_FS`]): the geometry, up to
///   [`MAX_GRADIENT_STOPS`] color stops with their positions, the tile mode
///   (clamp, repeat, mirror, decal), the premultiplied-interpolation flag,
///   the inverse of the local matrix and the paint alpha. A non-invertible
///   local matrix draws nothing, as in Skia.
/// * **Image shaders**: the textured pipeline with a tint uniform; the local
///   matrix, tile modes and sampling options are the caller's to apply and
///   are reported by [`image_shader_params`].
///
/// Anything else yields [`BuiltinShader::Unsupported`] (and the paint's own
/// solid color) rather than an approximation: a gradient with more than
/// [`MAX_GRADIENT_STOPS`] stops, a gradient or image local matrix with
/// perspective, an image shader with `Decal` tiling, a gradient that is not
/// one of `skia_rs_paint`'s own types, and every other shader kind
/// (two-point conical gradients, blend, compose and local-matrix wrappers,
/// Perlin noise).
#[must_use]
pub fn paint_to_pipeline(paint: &Paint) -> PaintPlan {
    let (blend, blend_class) = blend_mode_to_state(paint.blend_mode());

    let (shader_kind, uniforms) = classify_paint_shader(paint);

    let selection = PipelineSelection {
        shader: shader_kind,
        blend,
        blend_class,
        style: paint.style(),
    };

    let descriptor = build_pipeline_descriptor(&selection);
    let pipeline_key = PipelineKey::from_descriptor(&descriptor);

    PaintPlan {
        selection,
        uniforms,
        pipeline_key,
    }
}

/// Build a `RenderPipelineDescriptor` matching a selection.
///
/// Target format is `Rgba8Unorm` by default; callers that render to sRGB
/// or other formats should call [`build_pipeline_descriptor_with_target`]
/// directly.
#[must_use]
pub fn build_pipeline_descriptor(selection: &PipelineSelection) -> RenderPipelineDescriptor {
    build_pipeline_descriptor_with_target(selection, TextureFormat::Rgba8Unorm)
}

/// Build a `RenderPipelineDescriptor` for a specific render target format.
#[must_use]
pub fn build_pipeline_descriptor_with_target(
    selection: &PipelineSelection,
    target: TextureFormat,
) -> RenderPipelineDescriptor {
    let (vs, fs) = selection.shader.wgsl_sources();

    // Vertex layout matches the `TessVertex` layout in `tessellation.rs`:
    // position (Float32x2) then uv (Float32x2), stride 16 bytes.
    let vertex_layout = VertexBufferLayout {
        stride: 16,
        step_mode: crate::pipeline::VertexStepMode::Vertex,
        attributes: vec![
            VertexAttribute {
                location: 0,
                offset: 0,
                format: VertexFormat::Float32x2,
            },
            VertexAttribute {
                location: 1,
                offset: 8,
                format: VertexFormat::Float32x2,
            },
        ],
    };

    let color_target = ColorTargetState {
        format: target,
        blend: Some(selection.blend),
        write_mask: crate::pipeline::ColorWriteMask::ALL,
    };

    RenderPipelineDescriptor::new(vs, fs)
        .with_vertex_buffer(vertex_layout)
        .with_color_target(color_target)
}

fn classify_paint_shader(paint: &Paint) -> (BuiltinShader, PaintUniforms) {
    paint.shader().map_or_else(
        || {
            // Solid color from `paint.color()`.
            let c = paint.color();
            (
                BuiltinShader::SolidColor,
                pack_solid_color(c.r, c.g, c.b, c.a),
            )
        },
        |shader_ref| classify_shader_ref(shader_ref, paint),
    )
}

/// The plan for a shader the built-in library cannot draw faithfully: the
/// solid-color pipeline with the paint's own color, tagged
/// [`BuiltinShader::Unsupported`] so the caller can tell and pick another
/// strategy (rasterize on the CPU, supply a custom shader, ...).
fn unsupported(paint: &Paint) -> (BuiltinShader, PaintUniforms) {
    let c = paint.color();
    (
        BuiltinShader::Unsupported,
        pack_solid_color(c.r, c.g, c.b, c.a),
    )
}

fn classify_shader_ref(shader_ref: &ShaderRef, paint: &Paint) -> (BuiltinShader, PaintUniforms) {
    let shader: &dyn Shader = shader_ref.as_ref();
    match shader.shader_kind() {
        ShaderKind::Color => {
            // The *shader's* color is drawn, modulated by the paint's alpha
            // (as in Skia, where a shader replaces the paint's rgb). The
            // paint's own rgb is irrelevant here. `ColorShader` has no
            // `as_any` hook, but a color shader is constant, so one sample
            // recovers it; `sample` returns premultiplied color and the
            // uniform is straight, hence the unpremultiply.
            let c = shader.sample(0.0, 0.0).unpremul();
            (
                BuiltinShader::SolidColor,
                pack_solid_color(c.r, c.g, c.b, c.a * paint.alpha()),
            )
        }
        ShaderKind::LinearGradient => as_linear_gradient(shader).map_or_else(
            || unsupported(paint),
            |g| {
                gradient_plan(
                    BuiltinShader::LinearGradient,
                    shader,
                    LINEAR_GEOMETRY_BYTES,
                    [g.start().x, g.start().y, g.end().x, g.end().y],
                    g.colors(),
                    g.positions(),
                    paint,
                )
            },
        ),
        ShaderKind::RadialGradient => as_radial_gradient(shader).map_or_else(
            || unsupported(paint),
            |g| {
                gradient_plan(
                    BuiltinShader::RadialGradient,
                    shader,
                    RADIAL_GEOMETRY_BYTES,
                    [g.center().x, g.center().y, g.radius(), 0.0],
                    g.colors(),
                    g.positions(),
                    paint,
                )
            },
        ),
        ShaderKind::SweepGradient => as_sweep_gradient(shader).map_or_else(
            || unsupported(paint),
            |g| {
                gradient_plan(
                    BuiltinShader::SweepGradient,
                    shader,
                    SWEEP_GEOMETRY_BYTES,
                    [g.center().x, g.center().y, g.start_angle(), g.end_angle()],
                    g.colors(),
                    g.positions(),
                    paint,
                )
            },
        ),
        ShaderKind::Image => image_plan(shader, paint),
        // Two-point conical gradients, blend / compose / local-matrix
        // wrappers, Perlin noise and the empty shader have no built-in GPU
        // shader. (`TwoPointConicalGradient` and `LocalMatrixShader` do not
        // expose `as_any`, so their parameters cannot even be read here.)
        _ => unsupported(paint),
    }
}

/// Pack a solid-color uniform (16 bytes: r, g, b, a as f32).
fn pack_solid_color(r: f32, g: f32, b: f32, a: f32) -> PaintUniforms {
    let mut bytes = Vec::with_capacity(16);
    bytes.extend_from_slice(&r.to_le_bytes());
    bytes.extend_from_slice(&g.to_le_bytes());
    bytes.extend_from_slice(&b.to_le_bytes());
    bytes.extend_from_slice(&a.to_le_bytes());
    PaintUniforms { bytes }
}

// ----- Gradients -----

/// Most color stops the built-in gradient shaders evaluate. A gradient with
/// more stops maps to [`BuiltinShader::Unsupported`].
pub const MAX_GRADIENT_STOPS: usize = 8;

/// Size in bytes of the uniform block of the built-in gradient shaders
/// (see [`crate::shader::builtin::RADIAL_GRADIENT_FS`] for the layout).
pub const GRADIENT_UNIFORM_SIZE: usize = 224;

/// Byte offset of the `geometry` vector in the gradient uniform block.
pub const GRADIENT_GEOMETRY_OFFSET: usize = 0;
/// Byte offset of the two inverse-local-matrix rows (`local_x`, `local_y`).
pub const GRADIENT_LOCAL_MATRIX_OFFSET: usize = 16;
/// Byte offset of `params`: tile mode, stop count, "stops are
/// premultiplied" and paint alpha, each as `f32`.
pub const GRADIENT_PARAMS_OFFSET: usize = 48;
/// Byte offset of the 8 stop positions.
pub const GRADIENT_POSITIONS_OFFSET: usize = 64;
/// Byte offset of the 8 RGBA stop colors.
pub const GRADIENT_COLORS_OFFSET: usize = 96;

/// Bytes of shader-specific geometry between the kind byte and the common
/// gradient block in `Shader::serialize` output: two points for a linear
/// gradient, a point and a radius for a radial one, a point and two angles
/// for a sweep.
const LINEAR_GEOMETRY_BYTES: usize = 16;
const RADIAL_GEOMETRY_BYTES: usize = 12;
const SWEEP_GEOMETRY_BYTES: usize = 16;

/// `GradientFlags::INTERPOLATE_PREMUL`.
const GRADIENT_FLAG_INTERPOLATE_PREMUL: u32 = 1;

/// Rows of an affine map `(x, y) -> (a*x + c*y + tx, b*x + d*y + ty)`, as
/// `[[a, c, tx], [b, d, ty]]`.
type AffineRows = [[f32; 3]; 2];

const IDENTITY_ROWS: AffineRows = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]];

/// What a shader's local matrix means for mapping geometry positions into
/// the shader's own coordinate space.
enum LocalSpace {
    /// The inverse of the local matrix (identity when there is none).
    Affine(AffineRows),
    /// The local matrix is not invertible: the shader draws nothing.
    Singular,
    /// The local matrix has perspective, which the affine uniform cannot
    /// carry.
    Perspective,
}

/// Classify a shader's local matrix and invert it.
///
/// A shader's local matrix maps its coordinate space to the geometry's, so
/// evaluating it at a geometry position needs the inverse.
#[allow(
    clippy::float_cmp,
    reason = "an affine matrix has exactly (0, 0, 1) as its last row; any other value is perspective"
)]
fn local_space(matrix: Option<&Matrix>) -> LocalSpace {
    let Some(matrix) = matrix else {
        return LocalSpace::Affine(IDENTITY_ROWS);
    };
    let m = &matrix.values;
    if m[6] != 0.0 || m[7] != 0.0 || m[8] != 1.0 {
        return LocalSpace::Perspective;
    }
    matrix.invert().map_or(LocalSpace::Singular, |inverse| {
        let v = &inverse.values;
        LocalSpace::Affine([[v[0], v[1], v[2]], [v[3], v[4], v[5]]])
    })
}

/// Read the tile mode and flags of a built-in gradient.
///
/// `SweepGradient` has no tile-mode accessor and none of the gradients
/// exposes its flags, but all three write them at the start of the common
/// block of their serialized form: `[kind][geometry][tile mode: u8][flags:
/// u32 LE]...`. Returns `None` if the shader does not serialize that way.
fn gradient_header(shader: &dyn Shader, geometry_bytes: usize) -> Option<(u8, u32)> {
    let bytes = shader.serialize()?;
    let tile = *bytes.get(1 + geometry_bytes)?;
    let flags = bytes.get(2 + geometry_bytes..6 + geometry_bytes)?;
    let flags = u32::from_le_bytes(flags.try_into().ok()?);
    (tile <= TILE_DECAL).then_some((tile, flags))
}

/// Tile mode numbers of the gradient uniform block; they equal the
/// discriminants of `skia_rs_paint::shader::TileMode`.
const TILE_DECAL: u8 = 3;

/// Color stops as the gradient shader evaluates them: at most
/// [`MAX_GRADIENT_STOPS`] `(position, rgba)` pairs with ascending positions.
struct GradientStops {
    stops: Vec<(f32, [f32; 4])>,
    /// True if the colors are already premultiplied.
    premultiplied: bool,
}

impl GradientStops {
    /// A gradient that draws nothing.
    fn transparent() -> Self {
        Self {
            stops: vec![(0.0, [0.0; 4])],
            premultiplied: true,
        }
    }

    /// Lay out `colors` / `positions` the way `skia_rs_paint` (and
    /// `SkGradientBaseShader`) interpret them. `None` if there are more
    /// stops than the shader evaluates.
    fn new(colors: &[Color4f], positions: Option<&[f32]>, premultiplied: bool) -> Option<Self> {
        if colors.len() > MAX_GRADIENT_STOPS {
            return None;
        }
        if colors.is_empty() {
            return Some(Self::transparent());
        }
        let count = colors.len();
        // Explicit positions only count when there is one per color; each
        // is pinned monotonic into `[previous, 1]` and NaN repeats the
        // previous stop. Otherwise the stops are evenly spaced.
        let evenly_spaced = || -> Vec<f32> {
            (0..count)
                .map(|i| {
                    if count == 1 {
                        0.0
                    } else {
                        crate::cast_util::scalar_from_usize(i)
                            / crate::cast_util::scalar_from_usize(count - 1)
                    }
                })
                .collect()
        };
        let places =
            positions
                .filter(|p| p.len() == count)
                .map_or_else(evenly_spaced, |explicit| {
                    let mut previous = 0.0f32;
                    explicit
                        .iter()
                        .map(|&p| {
                            if !p.is_nan() {
                                previous = p.clamp(previous, 1.0);
                            }
                            previous
                        })
                        .collect()
                });
        let stops = colors
            .iter()
            .zip(places)
            .map(|(color, place)| {
                let c = if premultiplied {
                    color.premul()
                } else {
                    *color
                };
                (place, [c.r, c.g, c.b, c.a])
            })
            .collect();
        Some(Self {
            stops,
            premultiplied,
        })
    }
}

/// Build the plan for one of the built-in gradients.
///
/// Nothing the gradient specifies is dropped: either every parameter is
/// packed into the uniform block, or the plan is
/// [`BuiltinShader::Unsupported`].
fn gradient_plan(
    kind: BuiltinShader,
    shader: &dyn Shader,
    geometry_bytes: usize,
    geometry: [f32; 4],
    colors: &[Color4f],
    positions: Option<&[f32]>,
    paint: &Paint,
) -> (BuiltinShader, PaintUniforms) {
    let Some((tile, flags)) = gradient_header(shader, geometry_bytes) else {
        return unsupported(paint);
    };
    let premultiplied = flags & GRADIENT_FLAG_INTERPOLATE_PREMUL != 0;
    let Some(stops) = GradientStops::new(colors, positions, premultiplied) else {
        return unsupported(paint);
    };
    match local_space(shader.local_matrix()) {
        LocalSpace::Perspective => unsupported(paint),
        // A non-invertible local matrix draws nothing, as in Skia.
        LocalSpace::Singular => (
            kind,
            pack_gradient(
                geometry,
                IDENTITY_ROWS,
                0,
                &GradientStops::transparent(),
                0.0,
            ),
        ),
        LocalSpace::Affine(rows) => (
            kind,
            pack_gradient(geometry, rows, tile, &stops, paint.alpha()),
        ),
    }
}

/// Pack the uniform block shared by the gradient fragment shaders
/// ([`GRADIENT_UNIFORM_SIZE`] bytes; see
/// [`crate::shader::builtin::RADIAL_GRADIENT_FS`]).
fn pack_gradient(
    geometry: [f32; 4],
    rows: AffineRows,
    tile: u8,
    stops: &GradientStops,
    alpha: f32,
) -> PaintUniforms {
    let mut floats = [0.0f32; GRADIENT_UNIFORM_SIZE / 4];
    floats[..4].copy_from_slice(&geometry);
    floats[4..7].copy_from_slice(&rows[0]);
    floats[8..11].copy_from_slice(&rows[1]);
    floats[12] = f32::from(tile);
    floats[13] = crate::cast_util::scalar_from_usize(stops.stops.len());
    floats[14] = if stops.premultiplied { 1.0 } else { 0.0 };
    floats[15] = alpha;
    for (i, (position, color)) in stops.stops.iter().take(MAX_GRADIENT_STOPS).enumerate() {
        floats[16 + i] = *position;
        floats[24 + i * 4..28 + i * 4].copy_from_slice(color);
    }
    PaintUniforms {
        bytes: floats.iter().flat_map(|f| f.to_le_bytes()).collect(),
    }
}

// Concrete-type extraction via the `Shader::as_any` downcast hook. The
// built-in gradient shaders return `Some(self as &dyn Any)` from `as_any`,
// so their exact geometry and color stops can be read. A `None` result
// (foreign shader, or a shader kind without an `as_any` override) cannot be
// drawn faithfully and maps to `BuiltinShader::Unsupported`.

fn as_linear_gradient(shader: &dyn Shader) -> Option<&LinearGradient> {
    shader.as_any()?.downcast_ref::<LinearGradient>()
}

fn as_radial_gradient(shader: &dyn Shader) -> Option<&RadialGradient> {
    shader.as_any()?.downcast_ref::<RadialGradient>()
}

fn as_sweep_gradient(shader: &dyn Shader) -> Option<&SweepGradient> {
    shader.as_any()?.downcast_ref::<SweepGradient>()
}

fn as_image_shader(shader: &dyn Shader) -> Option<&ImageShader> {
    shader.as_any()?.downcast_ref::<ImageShader>()
}

// ----- Image shaders -----

/// What an image shader asks of the texture pipeline beyond the tint
/// uniform: where each geometry position samples the image, and how.
///
/// The built-in textured shader takes its texture coordinates from the
/// vertex buffer and its filtering / wrapping from the sampler the caller
/// binds, so these are the caller's to apply; see [`image_shader_params`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ImageShaderParams {
    /// Rows `[[a, c, tx], [b, d, ty]]` of the affine map from a geometry
    /// position to image pixel coordinates (the inverse of the shader's
    /// local matrix; the identity when it has none):
    /// `u_px = a*x + c*y + tx`, `v_px = b*x + d*y + ty`. Divide by the image
    /// size for normalized texture coordinates.
    pub position_to_image: [[f32; 3]; 2],
    /// Image bounds in the shader's coordinate space, when the shader
    /// exposes them.
    pub image_bounds: Option<Rect>,
    /// Horizontal and vertical tile modes, when the shader exposes them.
    /// `None` means they could not be read and the caller must supply them.
    pub tile_modes: Option<(TileMode, TileMode)>,
    /// Filter and mipmap modes, when the shader exposes them. `None` means
    /// they could not be read and the caller must supply them.
    pub sampling: Option<SamplingOptions>,
}

/// Sampling parameters of the paint's image shader.
///
/// [`paint_to_pipeline`] can only put the tint in the uniform block of an
/// image paint: the texture coordinates come from the vertex buffer and the
/// wrap / filter modes from the sampler. This returns everything else the
/// shader specifies so the caller can apply it -- compute each vertex's
/// texture coordinate with [`ImageShaderParams::position_to_image`] and
/// create the sampler from the tile and sampling modes.
///
/// Returns `None` if the paint has no image shader, or if its plan is not
/// [`BuiltinShader::Image`] (see [`paint_to_pipeline`]: a local matrix with
/// perspective, or `Decal` tiling).
///
/// `tile_modes`, `sampling` and `image_bounds` are `None` when the shader
/// does not expose them through `Shader::as_any`; that is currently the
/// case for `skia_rs_paint::shader::ImageShader` itself, so callers must
/// then take them from the image shader they created.
#[must_use]
pub fn image_shader_params(paint: &Paint) -> Option<ImageShaderParams> {
    let shader: &dyn Shader = paint.shader()?.as_ref();
    if shader.shader_kind() != ShaderKind::Image {
        return None;
    }
    let LocalSpace::Affine(position_to_image) = local_space(shader.local_matrix()) else {
        return None;
    };
    let image = as_image_shader(shader);
    let tile_modes = image.map(|i| (i.tile_mode_x(), i.tile_mode_y()));
    if tile_modes.is_some_and(|(x, y)| x == TileMode::Decal || y == TileMode::Decal) {
        return None;
    }
    Some(ImageShaderParams {
        position_to_image,
        image_bounds: image.map(ImageShader::bounds),
        tile_modes,
        sampling: image.map(ImageShader::sampling),
    })
}

/// Plan for an image shader.
///
/// Image shaders are driven by a texture binding, not by uniform data; the
/// uniform block is a 4-float tint multiplied into the sampled texel. An
/// image shader replaces the paint's rgb and is only modulated by the
/// paint's *alpha* -- tinting with the full paint color turned every image
/// drawn with a default (opaque black) paint solid black. Textures are
/// premultiplied, so fading by alpha scales all four channels.
///
/// The shader's local matrix, tile modes and sampling options are reported
/// by [`image_shader_params`] for the caller to apply. Two cases cannot be
/// drawn by the textured pipeline at all and are `Unsupported`: a local
/// matrix with perspective (texture coordinates are interpolated affinely)
/// and `Decal` tiling (no sampler address mode expresses it). A
/// non-invertible local matrix draws nothing, as in Skia: the tint is zero.
fn image_plan(shader: &dyn Shader, paint: &Paint) -> (BuiltinShader, PaintUniforms) {
    match local_space(shader.local_matrix()) {
        LocalSpace::Perspective => unsupported(paint),
        LocalSpace::Singular => (BuiltinShader::Image, pack_solid_color(0.0, 0.0, 0.0, 0.0)),
        LocalSpace::Affine(_) => {
            let decal = as_image_shader(shader).is_some_and(|image| {
                image.tile_mode_x() == TileMode::Decal || image.tile_mode_y() == TileMode::Decal
            });
            if decal {
                return unsupported(paint);
            }
            let a = paint.alpha();
            (BuiltinShader::Image, pack_solid_color(a, a, a, a))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use skia_rs_core::Color4f;
    use skia_rs_core::Matrix;
    use skia_rs_core::Point;
    use skia_rs_paint::Paint;
    use skia_rs_paint::shader::{
        ColorShader, GradientFlags, LinearGradient as LG, RadialGradient as RG,
        SweepGradient as SG, TileMode,
    };
    use std::sync::Arc;

    #[test]
    fn test_solid_color_paint_plan() {
        let mut paint = Paint::new();
        paint.set_color(Color4f::new(1.0, 0.5, 0.25, 1.0));
        paint.set_blend_mode(BlendMode::SrcOver);

        let plan = paint_to_pipeline(&paint);
        assert_eq!(plan.selection.shader, BuiltinShader::SolidColor);
        assert_eq!(plan.selection.blend_class, BlendClass::PorterDuff);
        assert_eq!(plan.uniforms.len(), 16); // vec4<f32>
        // First 4 bytes should be the red component.
        let r = f32::from_le_bytes(plan.uniforms.bytes[0..4].try_into().unwrap());
        assert!((r - 1.0).abs() < 1e-6);
    }

    #[test]
    fn test_blend_mode_to_state_porterduff() {
        let (state, class) = blend_mode_to_state(BlendMode::SrcOver);
        assert_eq!(class, BlendClass::PorterDuff);
        assert_eq!(state.color.src_factor, BlendFactor::One);
        assert_eq!(state.color.dst_factor, BlendFactor::OneMinusSrcAlpha);

        let (state, class) = blend_mode_to_state(BlendMode::Plus);
        assert_eq!(class, BlendClass::PorterDuff);
        assert_eq!(state.color.src_factor, BlendFactor::One);
        assert_eq!(state.color.dst_factor, BlendFactor::One);

        let (_state, class) = blend_mode_to_state(BlendMode::Clear);
        assert_eq!(class, BlendClass::PorterDuff);
    }

    #[test]
    fn test_blend_mode_alpha_is_per_mode() {
        // Regression: alpha components must be derived per mode from Ganesh's
        // single-formula table, not hardwired to SrcOver's (One, ISA).

        // Clear: color (Zero, Zero) => alpha (Zero, Zero).
        let (s, _) = blend_mode_to_state(BlendMode::Clear);
        assert_eq!(s.alpha.src_factor, BlendFactor::Zero);
        assert_eq!(s.alpha.dst_factor, BlendFactor::Zero);

        // Src: color (One, Zero) => alpha (One, Zero).
        let (s, _) = blend_mode_to_state(BlendMode::Src);
        assert_eq!(s.alpha.src_factor, BlendFactor::One);
        assert_eq!(s.alpha.dst_factor, BlendFactor::Zero);

        // Modulate: color dst = Src(color) => alpha dst = SrcAlpha.
        let (s, _) = blend_mode_to_state(BlendMode::Modulate);
        assert_eq!(s.color.dst_factor, BlendFactor::Src);
        assert_eq!(s.alpha.src_factor, BlendFactor::Zero);
        assert_eq!(s.alpha.dst_factor, BlendFactor::SrcAlpha);

        // Screen: color dst = OneMinusSrc(color) => alpha dst = OneMinusSrcAlpha.
        let (s, _) = blend_mode_to_state(BlendMode::Screen);
        assert_eq!(s.color.dst_factor, BlendFactor::OneMinusSrc);
        assert_eq!(s.alpha.dst_factor, BlendFactor::OneMinusSrcAlpha);

        // Plus: color (One, One) => alpha (One, One).
        let (s, _) = blend_mode_to_state(BlendMode::Plus);
        assert_eq!(s.alpha.src_factor, BlendFactor::One);
        assert_eq!(s.alpha.dst_factor, BlendFactor::One);
    }

    #[test]
    fn test_blend_mode_to_state_advanced() {
        for mode in [
            BlendMode::Overlay,
            BlendMode::Multiply,
            BlendMode::HardLight,
            BlendMode::Hue,
            BlendMode::Luminosity,
        ] {
            let (_state, class) = blend_mode_to_state(mode);
            assert_eq!(class, BlendClass::Advanced, "mode {mode:?}");
        }
    }

    #[test]
    fn test_linear_gradient_paint_plan() {
        let gradient = LG::new(
            Point::new(0.0, 0.0),
            Point::new(1.0, 0.0),
            vec![
                Color4f::new(1.0, 0.0, 0.0, 1.0),
                Color4f::new(0.0, 0.0, 1.0, 1.0),
            ],
            None,
            TileMode::Clamp,
        );
        let mut paint = Paint::new();
        paint.set_shader(Some(Arc::new(gradient)));

        let plan = paint_to_pipeline(&paint);
        assert_eq!(plan.selection.shader, BuiltinShader::LinearGradient);
        assert_eq!(plan.uniforms.len(), GRADIENT_UNIFORM_SIZE);
    }

    #[test]
    fn test_radial_gradient_paint_plan() {
        let gradient = RG::new(
            Point::new(0.5, 0.5),
            1.0,
            vec![
                Color4f::new(1.0, 1.0, 1.0, 1.0),
                Color4f::new(0.0, 0.0, 0.0, 1.0),
            ],
            None,
            TileMode::Clamp,
        );
        let mut paint = Paint::new();
        paint.set_shader(Some(Arc::new(gradient)));

        let plan = paint_to_pipeline(&paint);
        assert_eq!(plan.selection.shader, BuiltinShader::RadialGradient);
        assert_eq!(plan.uniforms.len(), GRADIENT_UNIFORM_SIZE);
    }

    #[test]
    fn test_linear_gradient_reads_real_geometry() {
        // Regression: gradient uniforms must carry the real endpoints and
        // straight (unpremultiplied) stop colors read from geometry, not the
        // premultiplied sample() probe or the unit-segment fallback.
        let gradient = LG::new(
            Point::new(2.0, 3.0),
            Point::new(7.0, 3.0),
            vec![
                Color4f::new(1.0, 0.0, 0.0, 0.5), // straight red, alpha 0.5
                Color4f::new(0.0, 1.0, 0.0, 1.0),
            ],
            None,
            TileMode::Clamp,
        );
        let mut paint = Paint::new();
        paint.set_shader(Some(Arc::new(gradient)));

        let plan = paint_to_pipeline(&paint);
        let b = &plan.uniforms.bytes;
        let f = |o: usize| f32::from_le_bytes(b[o..o + 4].try_into().unwrap());
        // start (offset 0..8), end (8..16).
        assert!((f(0) - 2.0).abs() < 1e-6, "start.x from geometry");
        assert!((f(4) - 3.0).abs() < 1e-6, "start.y from geometry");
        assert!((f(8) - 7.0).abs() < 1e-6, "end.x from geometry");
        assert!((f(12) - 3.0).abs() < 1e-6, "end.y from geometry");
        // First stop color: straight red 1.0, not premultiplied 0.5.
        assert!(
            (f(GRADIENT_COLORS_OFFSET) - 1.0).abs() < 1e-6,
            "color0.r must be straight (1.0)"
        );
        assert!(
            (f(GRADIENT_COLORS_OFFSET + 12) - 0.5).abs() < 1e-6,
            "color0.a preserved"
        );
        // Second stop: straight green.
        assert!((f(GRADIENT_COLORS_OFFSET + 20) - 1.0).abs() < 1e-6);
        // Two stops, straight alpha, clamp, positions 0 and 1.
        assert_eq!(f(GRADIENT_PARAMS_OFFSET), 0.0);
        assert_eq!(f(GRADIENT_PARAMS_OFFSET + 4), 2.0);
        assert_eq!(f(GRADIENT_PARAMS_OFFSET + 8), 0.0);
        assert_eq!(f(GRADIENT_POSITIONS_OFFSET), 0.0);
        assert_eq!(f(GRADIENT_POSITIONS_OFFSET + 4), 1.0);
    }

    #[test]
    fn test_radial_gradient_reads_real_geometry() {
        let gradient = RG::new(
            Point::new(4.0, 5.0),
            9.0,
            vec![
                Color4f::new(1.0, 1.0, 1.0, 1.0),
                Color4f::new(0.0, 0.0, 0.0, 1.0),
            ],
            None,
            TileMode::Clamp,
        );
        let mut paint = Paint::new();
        paint.set_shader(Some(Arc::new(gradient)));
        let plan = paint_to_pipeline(&paint);
        let b = &plan.uniforms.bytes;
        let f = |o: usize| f32::from_le_bytes(b[o..o + 4].try_into().unwrap());
        assert!((f(0) - 4.0).abs() < 1e-6, "center.x");
        assert!((f(4) - 5.0).abs() < 1e-6, "center.y");
        assert!((f(8) - 9.0).abs() < 1e-6, "radius");
    }

    #[test]
    fn test_pipeline_key_stable_across_calls() {
        let mut paint = Paint::new();
        paint.set_color(Color4f::new(1.0, 0.0, 0.0, 1.0));

        let a = paint_to_pipeline(&paint).pipeline_key;
        let b = paint_to_pipeline(&paint).pipeline_key;
        assert_eq!(
            a, b,
            "identical paints must produce identical pipeline keys"
        );
    }

    #[test]
    fn test_pipeline_key_differs_for_different_shaders() {
        // Solid colour paint.
        let mut solid = Paint::new();
        solid.set_color(Color4f::new(1.0, 0.0, 0.0, 1.0));

        // Linear gradient paint.
        let mut lg = Paint::new();
        let gradient = LG::new(
            Point::new(0.0, 0.0),
            Point::new(1.0, 0.0),
            vec![
                Color4f::new(1.0, 0.0, 0.0, 1.0),
                Color4f::new(0.0, 0.0, 1.0, 1.0),
            ],
            None,
            TileMode::Clamp,
        );
        lg.set_shader(Some(Arc::new(gradient)));

        let key_a = paint_to_pipeline(&solid).pipeline_key;
        let key_b = paint_to_pipeline(&lg).pipeline_key;
        assert_ne!(key_a, key_b);
    }

    #[test]
    fn test_color_shader_maps_to_solid() {
        // An explicit ColorShader should behave identically to a bare paint color.
        let shader = ColorShader::new(Color4f::new(0.25, 0.5, 0.75, 1.0));
        let mut paint = Paint::new();
        paint.set_color(Color4f::new(0.25, 0.5, 0.75, 1.0));
        paint.set_shader(Some(Arc::new(shader)));

        let plan = paint_to_pipeline(&paint);
        assert_eq!(plan.selection.shader, BuiltinShader::SolidColor);
    }

    #[test]
    fn test_pipeline_descriptor_has_correct_layout() {
        let mut paint = Paint::new();
        paint.set_color(Color4f::new(1.0, 0.0, 0.0, 1.0));

        let plan = paint_to_pipeline(&paint);
        let desc = build_pipeline_descriptor(&plan.selection);

        assert_eq!(desc.vertex_buffers.len(), 1);
        assert_eq!(desc.vertex_buffers[0].stride, 16);
        assert_eq!(desc.vertex_buffers[0].attributes.len(), 2);
        assert_eq!(desc.color_targets.len(), 1);
        assert!(desc.color_targets[0].blend.is_some());
    }

    #[test]
    fn test_paint_alpha_affects_uniforms() {
        let gradient = LG::new(
            Point::new(0.0, 0.0),
            Point::new(1.0, 0.0),
            vec![
                Color4f::new(1.0, 1.0, 1.0, 1.0),
                Color4f::new(1.0, 1.0, 1.0, 1.0),
            ],
            None,
            TileMode::Clamp,
        );
        let mut paint = Paint::new();
        paint.set_shader(Some(Arc::new(gradient)));
        paint.set_alpha(0.5);

        let plan = paint_to_pipeline(&paint);
        // The paint alpha is the fourth `params` component; the shader
        // multiplies it into the premultiplied result. The stop colors keep
        // their own alpha.
        let alpha = uniform_f32(&plan, GRADIENT_PARAMS_OFFSET + 12);
        assert!(
            (alpha - 0.5).abs() < 1e-6,
            "paint alpha must reach the gradient uniforms"
        );
        assert!((uniform_f32(&plan, GRADIENT_COLORS_OFFSET + 12) - 1.0).abs() < 1e-6);
    }

    #[test]
    fn test_stroke_style_preserved() {
        let mut paint = Paint::new();
        paint.set_style(Style::Stroke);
        let plan = paint_to_pipeline(&paint);
        assert_eq!(plan.selection.style, Style::Stroke);
    }

    fn uniform_f32(plan: &PaintPlan, offset: usize) -> f32 {
        f32::from_le_bytes(plan.uniforms.bytes[offset..offset + 4].try_into().unwrap())
    }

    #[test]
    fn test_color_shader_color_wins_over_paint_color() {
        // Regression: the uniform was packed from `paint.color()`, so a red
        // ColorShader on a default (black) paint drew black.
        let mut paint = Paint::new(); // opaque black
        paint.set_shader(Some(Arc::new(ColorShader::new(Color4f::new(
            1.0, 0.25, 0.5, 0.5,
        )))));

        let plan = paint_to_pipeline(&paint);
        assert_eq!(plan.selection.shader, BuiltinShader::SolidColor);
        assert!((uniform_f32(&plan, 0) - 1.0).abs() < 1e-5, "r from shader");
        assert!((uniform_f32(&plan, 4) - 0.25).abs() < 1e-5, "g from shader");
        assert!((uniform_f32(&plan, 8) - 0.5).abs() < 1e-5, "b from shader");
        assert!((uniform_f32(&plan, 12) - 0.5).abs() < 1e-5, "a from shader");

        // Paint alpha modulates the shader's alpha.
        paint.set_alpha(0.5);
        let plan = paint_to_pipeline(&paint);
        assert!((uniform_f32(&plan, 0) - 1.0).abs() < 1e-5);
        assert!((uniform_f32(&plan, 12) - 0.25).abs() < 1e-5);
    }

    /// Minimal shader that only reports itself as an image shader.
    #[derive(Debug)]
    struct FakeImageShader;

    impl Shader for FakeImageShader {
        fn local_matrix(&self) -> Option<&skia_rs_core::Matrix> {
            None
        }
        fn is_opaque(&self) -> bool {
            true
        }
        fn shader_kind(&self) -> ShaderKind {
            ShaderKind::Image
        }
        fn sample(&self, _x: f32, _y: f32) -> Color4f {
            Color4f::new(1.0, 1.0, 1.0, 1.0)
        }
        fn serialize(&self) -> Option<Vec<u8>> {
            None
        }
    }

    #[test]
    fn test_image_shader_tint_is_paint_alpha_not_paint_color() {
        // Regression: the tint was the paint color; the default paint is
        // opaque black, so `texel * tint` rendered every image black.
        let mut paint = Paint::new();
        paint.set_shader(Some(Arc::new(FakeImageShader)));
        let plan = paint_to_pipeline(&paint);
        assert_eq!(plan.selection.shader, BuiltinShader::Image);
        assert_eq!(plan.uniforms.len(), 16);
        for offset in [0, 4, 8, 12] {
            assert!((uniform_f32(&plan, offset) - 1.0).abs() < 1e-6);
        }

        // Premultiplied fade: all four channels scale with paint alpha.
        paint.set_alpha(0.25);
        let plan = paint_to_pipeline(&paint);
        for offset in [0, 4, 8, 12] {
            assert!((uniform_f32(&plan, offset) - 0.25).abs() < 1e-6);
        }
    }

    fn plan_for(shader: impl Shader + 'static) -> PaintPlan {
        let mut paint = Paint::new();
        paint.set_shader(Some(Arc::new(shader)));
        paint_to_pipeline(&paint)
    }

    fn uniform_floats(plan: &PaintPlan, offset: usize, count: usize) -> Vec<f32> {
        (0..count)
            .map(|i| uniform_f32(plan, offset + i * 4))
            .collect()
    }

    fn rgb_stops() -> Vec<Color4f> {
        vec![
            Color4f::new(1.0, 0.0, 0.0, 1.0),
            Color4f::new(0.0, 1.0, 0.0, 1.0),
            Color4f::new(0.0, 0.0, 1.0, 1.0),
        ]
    }

    fn linear(colors: Vec<Color4f>, positions: Option<Vec<f32>>, tile: TileMode) -> LG {
        LG::new(
            Point::new(0.0, 0.0),
            Point::new(10.0, 0.0),
            colors,
            positions,
            tile,
        )
    }

    #[test]
    fn test_gradient_local_matrix_is_packed_inverted() {
        // Regression: the local matrix was dropped, so a gradient scaled 5x
        // by its local matrix was drawn at its unscaled size.
        let matrix = Matrix::translate(3.0, 4.0).concat(&Matrix::scale(5.0, 2.0));
        let plan = plan_for(linear(rgb_stops(), None, TileMode::Clamp).with_local_matrix(matrix));
        assert_eq!(plan.selection.shader, BuiltinShader::LinearGradient);
        // Geometry stays in the shader's own space...
        assert_eq!(uniform_floats(&plan, 0, 4), vec![0.0, 0.0, 10.0, 0.0]);
        // ...and the rows take a geometry position back into it:
        // x' = (x - 3) / 5, y' = (y - 4) / 2.
        let rows = uniform_floats(&plan, GRADIENT_LOCAL_MATRIX_OFFSET, 8);
        let expected = [0.2, 0.0, -0.6, 0.0, 0.0, 0.5, -2.0, 0.0];
        for (got, want) in rows.iter().zip(expected) {
            assert!((got - want).abs() < 1e-6, "{rows:?}");
        }

        // No local matrix: identity rows.
        let plan = plan_for(linear(rgb_stops(), None, TileMode::Clamp));
        assert_eq!(
            uniform_floats(&plan, GRADIENT_LOCAL_MATRIX_OFFSET, 8),
            vec![1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0]
        );

        // Radial and sweep gradients carry theirs the same way.
        let radial = RG::new(
            Point::new(1.0, 2.0),
            3.0,
            rgb_stops(),
            None,
            TileMode::Clamp,
        )
        .with_local_matrix(Matrix::scale(4.0, 4.0));
        let plan = plan_for(radial);
        assert_eq!(plan.selection.shader, BuiltinShader::RadialGradient);
        assert_eq!(
            uniform_floats(&plan, GRADIENT_LOCAL_MATRIX_OFFSET, 8),
            vec![0.25, 0.0, 0.0, 0.0, 0.0, 0.25, 0.0, 0.0]
        );
        let sweep = SG::new_full(Point::new(1.0, 2.0), rgb_stops(), None)
            .with_local_matrix(Matrix::translate(8.0, -8.0));
        let plan = plan_for(sweep);
        assert_eq!(plan.selection.shader, BuiltinShader::SweepGradient);
        assert_eq!(
            uniform_floats(&plan, GRADIENT_LOCAL_MATRIX_OFFSET, 8),
            vec![1.0, 0.0, -8.0, 0.0, 0.0, 1.0, 8.0, 0.0]
        );
    }

    #[test]
    fn test_gradient_singular_or_perspective_local_matrix() {
        // Non-invertible: draws nothing (as Skia), not the unscaled gradient.
        let plan = plan_for(
            linear(rgb_stops(), None, TileMode::Repeat).with_local_matrix(Matrix::scale(0.0, 1.0)),
        );
        assert_eq!(plan.selection.shader, BuiltinShader::LinearGradient);
        assert_eq!(uniform_f32(&plan, GRADIENT_PARAMS_OFFSET + 4), 1.0);
        assert_eq!(uniform_f32(&plan, GRADIENT_PARAMS_OFFSET + 8), 1.0);
        assert_eq!(
            uniform_floats(&plan, GRADIENT_COLORS_OFFSET, 4),
            vec![0.0; 4]
        );

        // Perspective cannot be carried by the affine uniform.
        let mut perspective = Matrix::IDENTITY;
        perspective.values[6] = 0.001;
        let plan =
            plan_for(linear(rgb_stops(), None, TileMode::Clamp).with_local_matrix(perspective));
        assert_eq!(plan.selection.shader, BuiltinShader::Unsupported);
        assert_eq!(plan.uniforms.len(), 16);
    }

    #[test]
    fn test_gradient_tile_mode_is_packed_for_every_gradient() {
        // Regression: the tile mode was dropped (everything clamped).
        for (tile, number) in [
            (TileMode::Clamp, 0.0),
            (TileMode::Repeat, 1.0),
            (TileMode::Mirror, 2.0),
            (TileMode::Decal, 3.0),
        ] {
            let plan = plan_for(linear(rgb_stops(), None, tile));
            assert_eq!(uniform_f32(&plan, GRADIENT_PARAMS_OFFSET), number);

            let radial = RG::new(Point::new(0.0, 0.0), 5.0, rgb_stops(), None, tile);
            // The serialized header the bridge reads agrees with the
            // accessor (guards against a format change in `skia_rs_paint`).
            assert_eq!(
                gradient_header(&radial, RADIAL_GEOMETRY_BYTES),
                Some((radial.tile_mode() as u8, 0))
            );
            let plan = plan_for(radial);
            assert_eq!(uniform_f32(&plan, GRADIENT_PARAMS_OFFSET), number);

            // `SweepGradient` has no tile-mode accessor at all.
            let sweep = SG::new(Point::new(0.0, 0.0), 30.0, 120.0, rgb_stops(), None, tile);
            let plan = plan_for(sweep);
            assert_eq!(plan.selection.shader, BuiltinShader::SweepGradient);
            assert_eq!(uniform_f32(&plan, GRADIENT_PARAMS_OFFSET), number);
            assert_eq!(
                uniform_floats(&plan, 0, 4),
                vec![0.0, 0.0, 30.0, 120.0],
                "sweep centre and angles"
            );
        }
        let lg = linear(rgb_stops(), None, TileMode::Mirror);
        assert_eq!(
            gradient_header(&lg, LINEAR_GEOMETRY_BYTES),
            Some((lg.tile_mode() as u8, 0))
        );
    }

    #[test]
    fn test_gradient_keeps_every_stop_and_position() {
        // Regression: more than two stops collapsed to the end stops.
        let plan = plan_for(linear(rgb_stops(), None, TileMode::Clamp));
        assert_eq!(uniform_f32(&plan, GRADIENT_PARAMS_OFFSET + 4), 3.0);
        assert_eq!(
            uniform_floats(&plan, GRADIENT_POSITIONS_OFFSET, 3),
            vec![0.0, 0.5, 1.0]
        );
        assert_eq!(
            uniform_floats(&plan, GRADIENT_COLORS_OFFSET + 16, 4),
            vec![0.0, 1.0, 0.0, 1.0],
            "middle stop"
        );

        // Explicit positions are pinned monotonic into [previous, 1]; NaN
        // repeats the previous stop.
        let plan = plan_for(linear(
            rgb_stops(),
            Some(vec![0.25, 0.1, f32::NAN]),
            TileMode::Clamp,
        ));
        assert_eq!(
            uniform_floats(&plan, GRADIENT_POSITIONS_OFFSET, 3),
            vec![0.25, 0.25, 0.25]
        );
        let plan = plan_for(linear(
            rgb_stops(),
            Some(vec![-1.0, 0.75, 2.0]),
            TileMode::Clamp,
        ));
        assert_eq!(
            uniform_floats(&plan, GRADIENT_POSITIONS_OFFSET, 3),
            vec![0.0, 0.75, 1.0]
        );
        // A position list of the wrong length is ignored (even spacing).
        let plan = plan_for(linear(rgb_stops(), Some(vec![0.3]), TileMode::Clamp));
        assert_eq!(
            uniform_floats(&plan, GRADIENT_POSITIONS_OFFSET, 3),
            vec![0.0, 0.5, 1.0]
        );

        // One color, no colors, the maximum, and one too many.
        let plan = plan_for(linear(
            vec![Color4f::new(0.5, 0.5, 0.5, 1.0)],
            None,
            TileMode::Clamp,
        ));
        assert_eq!(uniform_f32(&plan, GRADIENT_PARAMS_OFFSET + 4), 1.0);
        let plan = plan_for(linear(Vec::new(), None, TileMode::Clamp));
        assert_eq!(plan.selection.shader, BuiltinShader::LinearGradient);
        assert_eq!(
            uniform_floats(&plan, GRADIENT_COLORS_OFFSET, 4),
            vec![0.0; 4]
        );
        let many = |n: usize| vec![Color4f::new(1.0, 1.0, 1.0, 1.0); n];
        let plan = plan_for(linear(many(MAX_GRADIENT_STOPS), None, TileMode::Clamp));
        assert_eq!(plan.selection.shader, BuiltinShader::LinearGradient);
        assert_eq!(uniform_f32(&plan, GRADIENT_PARAMS_OFFSET + 4), 8.0);
        assert_eq!(uniform_f32(&plan, GRADIENT_POSITIONS_OFFSET + 28), 1.0);
        let plan = plan_for(linear(many(MAX_GRADIENT_STOPS + 1), None, TileMode::Clamp));
        assert_eq!(plan.selection.shader, BuiltinShader::Unsupported);
    }

    #[test]
    fn test_gradient_premul_interpolation_flag() {
        let colors = vec![
            Color4f::new(1.0, 0.0, 0.0, 0.5),
            Color4f::new(0.0, 0.0, 1.0, 1.0),
        ];
        // Default: straight stops, premultiplied by the shader afterwards.
        let plan = plan_for(linear(colors.clone(), None, TileMode::Clamp));
        assert_eq!(uniform_f32(&plan, GRADIENT_PARAMS_OFFSET + 8), 0.0);
        assert_eq!(
            uniform_floats(&plan, GRADIENT_COLORS_OFFSET, 4),
            vec![1.0, 0.0, 0.0, 0.5]
        );
        // INTERPOLATE_PREMUL: stops premultiplied up front and flagged.
        for plan in [
            plan_for(
                linear(colors.clone(), None, TileMode::Clamp)
                    .with_flags(GradientFlags::INTERPOLATE_PREMUL),
            ),
            plan_for(
                RG::new(
                    Point::new(0.0, 0.0),
                    1.0,
                    colors.clone(),
                    None,
                    TileMode::Clamp,
                )
                .with_flags(GradientFlags::INTERPOLATE_PREMUL),
            ),
            plan_for(
                SG::new_full(Point::new(0.0, 0.0), colors, None)
                    .with_flags(GradientFlags::INTERPOLATE_PREMUL),
            ),
        ] {
            assert_eq!(uniform_f32(&plan, GRADIENT_PARAMS_OFFSET + 8), 1.0);
            assert_eq!(
                uniform_floats(&plan, GRADIENT_COLORS_OFFSET, 4),
                vec![0.5, 0.0, 0.0, 0.5]
            );
        }
    }

    #[test]
    fn test_sweep_gradient_has_its_own_shader() {
        // Regression: sweeps were drawn with the linear gradient shader.
        let (_, linear_fs) = BuiltinShader::LinearGradient.wgsl_sources();
        let (_, sweep_fs) = BuiltinShader::SweepGradient.wgsl_sources();
        assert_ne!(linear_fs, sweep_fs);
        assert!(sweep_fs.contains("atan2"));
        let sweep = plan_for(SG::new_full(Point::new(0.0, 0.0), rgb_stops(), None));
        let line = plan_for(linear(rgb_stops(), None, TileMode::Clamp));
        assert_ne!(sweep.pipeline_key, line.pipeline_key);
    }

    /// A shader that claims a kind but exposes nothing through `as_any`.
    #[derive(Debug)]
    struct Opaque(ShaderKind, Option<Matrix>);

    impl Shader for Opaque {
        fn local_matrix(&self) -> Option<&Matrix> {
            self.1.as_ref()
        }
        fn is_opaque(&self) -> bool {
            true
        }
        fn shader_kind(&self) -> ShaderKind {
            self.0
        }
        fn sample(&self, _x: f32, _y: f32) -> Color4f {
            Color4f::new(1.0, 1.0, 1.0, 1.0)
        }
        fn serialize(&self) -> Option<Vec<u8>> {
            None
        }
    }

    #[test]
    fn test_unreadable_shaders_are_unsupported_not_approximated() {
        // A gradient whose parameters cannot be read used to be "recovered"
        // from two samples; every other kind already fell back.
        for kind in [
            ShaderKind::LinearGradient,
            ShaderKind::RadialGradient,
            ShaderKind::SweepGradient,
            ShaderKind::TwoPointConicalGradient,
            ShaderKind::LocalMatrix,
            ShaderKind::Blend,
            ShaderKind::Compose,
            ShaderKind::PerlinNoise,
            ShaderKind::Empty,
        ] {
            let mut paint = Paint::new();
            paint.set_color(Color4f::new(0.25, 0.5, 0.75, 1.0));
            paint.set_shader(Some(Arc::new(Opaque(kind, None))));
            let plan = paint_to_pipeline(&paint);
            assert_eq!(
                plan.selection.shader,
                BuiltinShader::Unsupported,
                "{kind:?}"
            );
            assert_eq!(
                uniform_floats(&plan, 0, 4),
                vec![0.25, 0.5, 0.75, 1.0],
                "{kind:?} falls back to the paint color"
            );
        }
    }

    #[test]
    fn test_image_shader_params_and_local_matrix() {
        use skia_rs_paint::shader::ImageShader;

        // No image shader: nothing to report.
        assert!(image_shader_params(&Paint::new()).is_none());

        // The local matrix is reported inverted, for the texture coordinates.
        let mut paint = Paint::new();
        paint.set_shader(Some(Arc::new(Opaque(
            ShaderKind::Image,
            Some(Matrix::translate(10.0, 20.0).concat(&Matrix::scale(2.0, 4.0))),
        ))));
        assert_eq!(
            paint_to_pipeline(&paint).selection.shader,
            BuiltinShader::Image
        );
        let params = image_shader_params(&paint).expect("image shader");
        let expected = [[0.5, 0.0, -5.0], [0.0, 0.25, -5.0]];
        for (row, want) in params.position_to_image.iter().zip(expected) {
            for (got, want) in row.iter().zip(want) {
                assert!((got - want).abs() < 1e-6, "{params:?}");
            }
        }

        // A real `ImageShader`: identity mapping without a local matrix.
        // Its tile and sampling modes are reported when it exposes them
        // through `as_any`, and are `None` (the caller's to supply) when it
        // does not; either way a `Decal` axis is never reported as drawable.
        let image = ImageShader::with_tile_mode(
            Rect::new(0.0, 0.0, 8.0, 8.0),
            TileMode::Repeat,
            SamplingOptions::default(),
        );
        let exposes_any = image.as_any().is_some();
        let mut paint = Paint::new();
        paint.set_shader(Some(Arc::new(image)));
        let params = image_shader_params(&paint).expect("image shader");
        assert_eq!(params.position_to_image, IDENTITY_ROWS);
        assert_eq!(
            params.tile_modes,
            exposes_any.then_some((TileMode::Repeat, TileMode::Repeat))
        );
        assert_eq!(params.sampling.is_some(), exposes_any);
        assert_eq!(params.image_bounds.is_some(), exposes_any);

        // Non-invertible local matrix: draws nothing (zero tint).
        let mut paint = Paint::new();
        paint.set_shader(Some(Arc::new(Opaque(
            ShaderKind::Image,
            Some(Matrix::scale(0.0, 0.0)),
        ))));
        let plan = paint_to_pipeline(&paint);
        assert_eq!(plan.selection.shader, BuiltinShader::Image);
        assert_eq!(uniform_floats(&plan, 0, 4), vec![0.0; 4]);
        assert!(image_shader_params(&paint).is_none());

        // Perspective cannot be expressed by interpolated texture coords.
        let mut perspective = Matrix::IDENTITY;
        perspective.values[7] = 0.01;
        let mut paint = Paint::new();
        paint.set_shader(Some(Arc::new(Opaque(ShaderKind::Image, Some(perspective)))));
        assert_eq!(
            paint_to_pipeline(&paint).selection.shader,
            BuiltinShader::Unsupported
        );
        assert!(image_shader_params(&paint).is_none());
    }
}
