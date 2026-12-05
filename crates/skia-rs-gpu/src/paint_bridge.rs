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
    ColorShader, EmptyShader, FilterMode, GradientFlags, ImageShader, LinearGradient,
    LocalMatrixShader, MipmapMode, RadialGradient, SamplingOptions, Shader, ShaderKind,
    SweepGradient, TileMode, TwoPointConicalGradient,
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
    /// Two-point conical gradient.
    TwoPointConicalGradient,
    /// Image shader fill: the image is a texture, sampled per pixel at the
    /// position the shader's local matrix and tile modes dictate.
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
            Self::TwoPointConicalGradient => {
                (builtin::GRADIENT_VS, builtin::TWO_POINT_CONICAL_GRADIENT_FS)
            }
            // The image shader computes its texture coordinate from the
            // position, which `GRADIENT_VS` passes through.
            Self::Image => (builtin::GRADIENT_VS, builtin::IMAGE_SHADER_FS),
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
/// built-in WGSL source (`@binding(3)` for the image shader). Callers copy
/// this directly into a uniform buffer: 16 bytes of RGBA for the solid-color
/// shader, [`GRADIENT_UNIFORM_SIZE`] bytes for the gradients and
/// [`IMAGE_UNIFORM_SIZE`] bytes for the image shader.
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
/// * **No shader / `ColorShader`**: the solid-color pipeline. `EmptyShader`
///   draws nothing (a transparent solid color).
/// * **Linear, radial, sweep and two-point conical gradients**: every
///   parameter is packed into the gradient uniform block
///   ([`GRADIENT_UNIFORM_SIZE`] bytes, layout on
///   [`crate::shader::builtin::RADIAL_GRADIENT_FS`]): the geometry, up to
///   [`MAX_GRADIENT_STOPS`] color stops with their positions, the tile mode
///   (clamp, repeat, mirror, decal), the premultiplied-interpolation flag,
///   the inverse of the local matrix and the paint alpha. A gradient that
///   is one color everywhere -- one stop (Skia's `SkShaders::Color`), or
///   degenerate geometry resolved by `MakeDegenerateGradient` or refused by
///   `MakeSweep` -- is planned as that solid color (or nothing), exactly as
///   the CPU shader samples it.
/// * **Image shaders**: the image-shader pipeline
///   ([`crate::shader::builtin::IMAGE_SHADER_FS`]). The uniform block
///   ([`IMAGE_UNIFORM_SIZE`] bytes) carries the inverse local matrix, the
///   image size, `Decal` tiling, the filter kind and the paint alpha; the
///   caller binds the image as a texture and a sampler built from
///   [`image_sampler_state`] (clamp / repeat / mirror address modes, filter
///   and mipmap modes).
/// * **`LocalMatrixShader`** wrappers, nested or not, are unwrapped: the
///   wrapped shader is planned with the wrappers' matrices composed onto
///   its own local matrix.
///
/// A non-invertible local matrix draws nothing, as in Skia.
///
/// Anything else yields [`BuiltinShader::Unsupported`] (and the paint's own
/// solid color) rather than an approximation: blend, compose, Perlin-noise
/// and runtime (`SkSL`) shaders; a gradient with more than
/// [`MAX_GRADIENT_STOPS`] stops; a local matrix with perspective; a chain
/// of more than 64 local-matrix wrappers; and any shader that is not one of
/// `skia_rs_paint`'s own types, whatever kind it reports. A paint with a
/// color filter, mask filter, image filter or path effect is `Unsupported`
/// whatever its shader, since none of the built-ins applies those.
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

/// WGSL appended to a built-in fragment shader for `*UnormSrgb` targets.
///
/// The built-in shaders produce premultiplied colours whose components are
/// sRGB-encoded (the values of `Paint::color`, of gradient stops and of
/// image texels). An sRGB target treats what the shader writes as *linear*
/// and encodes it again, so each (premultiplied) component is linearized
/// first -- what `clear` does with its colour. The target therefore stores
/// the same bytes an `*Unorm` target would.
const SRGB_TARGET_WGSL: &str = r"
fn srgb_channel_to_linear(c: f32) -> f32 {
    if c <= 0.04045 {
        return c / 12.92;
    }
    return pow((c + 0.055) / 1.055, 2.4);
}

fn encoded_premul_to_linear(color: vec4<f32>) -> vec4<f32> {
    // Channel-wise on the premultiplied value: the target then stores
    // exactly the bytes a non-sRGB target would.
    let rgb = clamp(color.rgb, vec3<f32>(0.0), vec3<f32>(1.0));
    return vec4<f32>(
        srgb_channel_to_linear(rgb.r),
        srgb_channel_to_linear(rgb.g),
        srgb_channel_to_linear(rgb.b),
        color.a,
    );
}
";

/// True for the formats whose stored values are sRGB-encoded by the GPU.
const fn target_is_srgb(format: TextureFormat) -> bool {
    matches!(
        format,
        TextureFormat::Rgba8UnormSrgb | TextureFormat::Bgra8UnormSrgb
    )
}

/// Rewrite a built-in fragment shader so its output is linearized for an
/// sRGB render target: the original entry point becomes a plain function
/// and a new `fs_main` converts its result.
///
/// Returns the source unchanged if it does not have the entry-point shape
/// of the built-ins.
fn fragment_source_for_srgb_target(fs: &str) -> String {
    const NO_INPUT: &str = "@fragment\nfn fs_main() -> @location(0) vec4<f32> {";
    const LOCAL_INPUT: &str =
        "@fragment\nfn fs_main(@location(0) local_position: vec2<f32>) -> @location(0) vec4<f32> {";
    let (pattern, encoded_signature, parameters, arguments) = if fs.contains(NO_INPUT) {
        (NO_INPUT, "fn fs_main_encoded() -> vec4<f32> {", "", "")
    } else if fs.contains(LOCAL_INPUT) {
        (
            LOCAL_INPUT,
            "fn fs_main_encoded(local_position: vec2<f32>) -> vec4<f32> {",
            "@location(0) local_position: vec2<f32>",
            "local_position",
        )
    } else {
        return fs.to_string();
    };
    let mut source = fs.replacen(pattern, encoded_signature, 1);
    source.push_str(SRGB_TARGET_WGSL);
    source.push_str("\n@fragment\nfn fs_main(");
    source.push_str(parameters);
    source.push_str(
        ") -> @location(0) vec4<f32> {\n    return encoded_premul_to_linear(fs_main_encoded(",
    );
    source.push_str(arguments);
    source.push_str("));\n}\n");
    source
}

/// Build a `RenderPipelineDescriptor` for a specific render target format.
///
/// For the sRGB formats (`Rgba8UnormSrgb`, `Bgra8UnormSrgb`) the fragment
/// shader linearizes its sRGB-encoded output before writing it, so a paint
/// colour reads back from the target as the same bytes it was given -- the
/// convention `CommandBuffer::clear` follows. Blending then happens on
/// linear values, as it does for anything drawn to an sRGB target.
#[must_use]
pub fn build_pipeline_descriptor_with_target(
    selection: &PipelineSelection,
    target: TextureFormat,
) -> RenderPipelineDescriptor {
    let (vs, fs) = selection.shader.wgsl_sources();
    let srgb_fs;
    let fs = if target_is_srgb(target) {
        srgb_fs = fragment_source_for_srgb_target(fs);
        srgb_fs.as_str()
    } else {
        fs
    };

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
    // The built-in pipelines draw only the shader (or color). Effects that
    // change the geometry, the coverage or the color are not applied, so
    // such a paint cannot be drawn faithfully by any built-in.
    if paint.has_color_filter()
        || paint.has_mask_filter()
        || paint.has_image_filter()
        || paint.has_path_effect()
    {
        return unsupported(paint);
    }
    paint.shader().map_or_else(
        || {
            // Solid color from `paint.color()`.
            let c = paint.color();
            (
                BuiltinShader::SolidColor,
                pack_solid_color(c.r, c.g, c.b, c.a),
            )
        },
        |shader_ref| classify_shader(shader_ref.as_ref(), paint),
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

/// A plan that draws nothing: the solid-color pipeline with a transparent
/// color.
fn draws_nothing() -> (BuiltinShader, PaintUniforms) {
    (
        BuiltinShader::SolidColor,
        pack_solid_color(0.0, 0.0, 0.0, 0.0),
    )
}

/// Deepest chain of `LocalMatrixShader` wrappers that is unwrapped; a
/// deeper chain is [`BuiltinShader::Unsupported`]. (`skia_rs_paint` itself
/// stops sampling at 192 levels of nesting.)
const MAX_LOCAL_MATRIX_WRAPPERS: usize = 64;

/// A shader with its `LocalMatrixShader` wrappers removed.
struct Unwrapped<'a> {
    /// The innermost shader that is not a local-matrix wrapper.
    shader: &'a dyn Shader,
    /// Its complete local matrix: the wrappers' matrices, outermost first,
    /// times the shader's own. `None` when none of them has one.
    local_matrix: Option<Matrix>,
}

/// Strip `LocalMatrixShader` wrappers and compose the local matrices.
///
/// Sampling a wrapper at a point `p` of the geometry removes the wrapper's
/// matrix `W` and then the inner shader's own local matrix `L`
/// (`inner.sample(L^-1 * W^-1 * p)`, per `sample_with_local_matrix`), so the
/// inner shader behaves as if its local matrix were `W * L`; with nested
/// wrappers `W1 * W2 * ... * L`. Each matrix is applied exactly once.
///
/// Returns `None` for a wrapper that cannot be read (not `skia_rs_paint`'s
/// own type) or a chain deeper than [`MAX_LOCAL_MATRIX_WRAPPERS`].
fn unwrap_local_matrix(shader: &dyn Shader) -> Option<Unwrapped<'_>> {
    let mut current = shader;
    let mut wrappers: Option<Matrix> = None;
    for _ in 0..=MAX_LOCAL_MATRIX_WRAPPERS {
        if current.shader_kind() != ShaderKind::LocalMatrix {
            let local_matrix = match (wrappers, current.local_matrix()) {
                (Some(outer), Some(own)) => Some(outer.concat(own)),
                (Some(outer), None) => Some(outer),
                (None, own) => own.copied(),
            };
            return Some(Unwrapped {
                shader: current,
                local_matrix,
            });
        }
        let wrapper = current.as_any()?.downcast_ref::<LocalMatrixShader>()?;
        wrappers = Some(
            wrappers.map_or_else(|| *wrapper.matrix(), |outer| outer.concat(wrapper.matrix())),
        );
        current = wrapper.inner().as_ref();
    }
    None
}

/// Downcast to one of `skia_rs_paint`'s shader types. `None` for any other
/// type, whatever kind it reports -- its parameters cannot be read, so it
/// cannot be drawn faithfully.
fn downcast<T: 'static>(shader: &dyn Shader) -> Option<&T> {
    shader.as_any()?.downcast_ref::<T>()
}

#[allow(
    clippy::too_many_lines,
    reason = "one arm per shader kind; splitting the table would hide which kinds are handled"
)]
fn classify_shader(shader: &dyn Shader, paint: &Paint) -> (BuiltinShader, PaintUniforms) {
    let Some(Unwrapped {
        shader,
        local_matrix,
    }) = unwrap_local_matrix(shader)
    else {
        return unsupported(paint);
    };
    let space = local_space(local_matrix.as_ref());

    match shader.shader_kind() {
        // The kind alone is not trusted: `RuntimeShader` reports `Color` as
        // its "closest" kind, and a foreign shader can report anything.
        // Only a real `ColorShader` is a solid color.
        ShaderKind::Color => downcast::<ColorShader>(shader).map_or_else(
            || unsupported(paint),
            |color| match space {
                // A constant does not depend on where it is sampled, but a
                // non-invertible local matrix still draws nothing.
                LocalSpace::Singular => draws_nothing(),
                LocalSpace::Affine(_) | LocalSpace::Perspective => {
                    // The *shader's* color is drawn, modulated by the
                    // paint's alpha (as in Skia, where a shader replaces
                    // the paint's rgb). The uniform is straight alpha.
                    let c = color.color();
                    (
                        BuiltinShader::SolidColor,
                        pack_solid_color(c.r, c.g, c.b, c.a * paint.alpha()),
                    )
                }
            },
        ),
        ShaderKind::Empty => {
            downcast::<EmptyShader>(shader).map_or_else(|| unsupported(paint), |_| draws_nothing())
        }
        ShaderKind::LinearGradient => downcast::<LinearGradient>(shader).map_or_else(
            || unsupported(paint),
            |g| {
                // One color, or start and end within 1/32768 (or not
                // finite): one color everywhere, as `MakeLinear` makes it.
                let (start, end) = (g.start(), g.end());
                let length = (end.x - start.x).hypot(end.y - start.y);
                if g.colors().len() == 1 || !length.is_finite() || length <= DEGENERATE_THRESHOLD {
                    return constant_plan(g.sample(start.x, start.y), &space, paint);
                }
                gradient_plan(
                    BuiltinShader::LinearGradient,
                    &GradientDescription {
                        geometry: [g.start().x, g.start().y, g.end().x, g.end().y],
                        radii: [0.0, 0.0],
                        colors: g.colors(),
                        positions: g.positions(),
                        tile_mode: g.tile_mode(),
                        flags: g.flags(),
                    },
                    &space,
                    paint,
                )
            },
        ),
        ShaderKind::RadialGradient => downcast::<RadialGradient>(shader).map_or_else(
            || unsupported(paint),
            |g| {
                let radius = g.radius();
                if g.colors().len() == 1 || radius.is_nan() || radius <= DEGENERATE_THRESHOLD {
                    // One color, or Skia's degenerate-radius rule
                    // (`MakeDegenerateGradient`): one colour everywhere.
                    return constant_plan(g.sample(g.center().x, g.center().y), &space, paint);
                }
                gradient_plan(
                    BuiltinShader::RadialGradient,
                    &GradientDescription {
                        geometry: [g.center().x, g.center().y, radius, 0.0],
                        radii: [0.0, 0.0],
                        colors: g.colors(),
                        positions: g.positions(),
                        tile_mode: g.tile_mode(),
                        flags: g.flags(),
                    },
                    &space,
                    paint,
                )
            },
        ),
        ShaderKind::SweepGradient => downcast::<SweepGradient>(shader).map_or_else(
            || unsupported(paint),
            |g| {
                let (start, end) = (g.start_angle(), g.end_angle());
                let center = g.center();
                // One color; or angles `MakeSweep` refuses (not finite, or
                // the start after the end), which draw nothing.
                let valid = start.is_finite() && end.is_finite() && start <= end;
                if g.colors().len() == 1 || !valid {
                    return constant_plan(g.sample(center.x, center.y), &space, paint);
                }
                if (start - end).abs() <= DEGENERATE_THRESHOLD {
                    // Equal angles. Clamped with a positive angle, Skia
                    // sweeps from 0 to it with stops {c0, c0, cLast} at
                    // {0, 1, 1}; otherwise it is one color.
                    if let (TileMode::Clamp, true, [first, .., last]) =
                        (g.tile_mode(), end > DEGENERATE_THRESHOLD, g.colors())
                    {
                        return gradient_plan(
                            BuiltinShader::SweepGradient,
                            &GradientDescription {
                                geometry: [center.x, center.y, 0.0, end],
                                radii: [0.0, 0.0],
                                colors: &[*first, *first, *last],
                                positions: Some(&[0.0, 1.0, 1.0]),
                                tile_mode: TileMode::Clamp,
                                flags: g.flags(),
                            },
                            &space,
                            paint,
                        );
                    }
                    return constant_plan(g.sample(center.x, center.y), &space, paint);
                }
                gradient_plan(
                    BuiltinShader::SweepGradient,
                    &GradientDescription {
                        geometry: [g.center().x, g.center().y, g.start_angle(), g.end_angle()],
                        radii: [0.0, 0.0],
                        colors: g.colors(),
                        positions: g.positions(),
                        tile_mode: g.tile_mode(),
                        flags: g.flags(),
                    },
                    &space,
                    paint,
                )
            },
        ),
        ShaderKind::TwoPointConicalGradient => downcast::<TwoPointConicalGradient>(shader)
            .map_or_else(
                || unsupported(paint),
                |g| {
                    let (c0, c1) = (g.start_center(), g.end_center());
                    if g.colors().len() == 1 {
                        return constant_plan(g.sample(c0.x, c0.y), &space, paint);
                    }
                    // (Nearly) the same circle twice: degenerate. Clamped
                    // with a positive radius, Skia makes a radial gradient
                    // with stops {c0, c0, cLast} at {0, 1, 1}; otherwise it
                    // is one color.
                    let (r0, r1) = (g.start_radius(), g.end_radius());
                    if (c1.x - c0.x).hypot(c1.y - c0.y) <= DEGENERATE_THRESHOLD
                        && (r0 - r1).abs() <= DEGENERATE_THRESHOLD
                    {
                        if let (TileMode::Clamp, true, [first, .., last]) =
                            (g.tile_mode(), r1 > DEGENERATE_THRESHOLD, g.colors())
                        {
                            return gradient_plan(
                                BuiltinShader::RadialGradient,
                                &GradientDescription {
                                    geometry: [c0.x, c0.y, r1, 0.0],
                                    radii: [0.0, 0.0],
                                    colors: &[*first, *first, *last],
                                    positions: Some(&[0.0, 1.0, 1.0]),
                                    tile_mode: TileMode::Clamp,
                                    flags: g.flags(),
                                },
                                &space,
                                paint,
                            );
                        }
                        return constant_plan(g.sample(c0.x, c0.y), &space, paint);
                    }
                    gradient_plan(
                        BuiltinShader::TwoPointConicalGradient,
                        &GradientDescription {
                            geometry: [
                                g.start_center().x,
                                g.start_center().y,
                                g.end_center().x,
                                g.end_center().y,
                            ],
                            radii: [g.start_radius(), g.end_radius()],
                            colors: g.colors(),
                            positions: g.positions(),
                            tile_mode: g.tile_mode(),
                            flags: g.flags(),
                        },
                        &space,
                        paint,
                    )
                },
            ),
        ShaderKind::Image => downcast::<ImageShader>(shader).map_or_else(
            || unsupported(paint),
            |image| image_plan(image, &space, paint),
        ),
        // Blend and compose shaders (which need their children evaluated
        // and blended per pixel) and Perlin noise have no built-in GPU
        // shader. They are reported, never approximated. (A local-matrix
        // wrapper cannot reach this point: it was unwrapped above.)
        ShaderKind::Blend
        | ShaderKind::Compose
        | ShaderKind::PerlinNoise
        | ShaderKind::LocalMatrix => unsupported(paint),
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

/// Largest radius, distance between the ends or difference of angles or
/// radii at which a gradient is degenerate (`kDegenerateThreshold` of
/// `SkGradientShader.cpp`, the value `skia_rs_paint`'s gradients use).
const DEGENERATE_THRESHOLD: f32 = 1.0 / 32768.0;

/// The plan of a gradient that is one color everywhere: `premul`, the
/// color the CPU shader samples everywhere (premultiplied). Skia makes a
/// one-color gradient `SkShaders::Color` and resolves degenerate ones to a
/// single color (`MakeDegenerateGradient`), so no tiling applies. As for
/// every shader here, a non-invertible local matrix draws nothing.
fn constant_plan(
    premul: Color4f,
    space: &LocalSpace,
    paint: &Paint,
) -> (BuiltinShader, PaintUniforms) {
    match space {
        LocalSpace::Singular => draws_nothing(),
        LocalSpace::Affine(_) | LocalSpace::Perspective => {
            // The solid-color uniform is straight alpha.
            let c = premul.unpremul();
            (
                BuiltinShader::SolidColor,
                pack_solid_color(c.r, c.g, c.b, c.a * paint.alpha()),
            )
        }
    }
}

/// Most color stops the built-in gradient shaders evaluate. A gradient with
/// more stops maps to [`BuiltinShader::Unsupported`].
pub const MAX_GRADIENT_STOPS: usize = 8;

/// Size in bytes of the uniform block of the built-in gradient shaders
/// (see [`crate::shader::builtin::RADIAL_GRADIENT_FS`] for the layout).
pub const GRADIENT_UNIFORM_SIZE: usize = 224;

/// Byte offset of the `geometry` vector in the gradient uniform block.
pub const GRADIENT_GEOMETRY_OFFSET: usize = 0;
/// Byte offset of the two inverse-local-matrix rows (`local_x`, `local_y`).
/// The fourth component of each row is unused, except by the two-point
/// conical gradient, which keeps its start and end radius there.
pub const GRADIENT_LOCAL_MATRIX_OFFSET: usize = 16;
/// Byte offset of `params`: tile mode, stop count, "stops are
/// premultiplied" and paint alpha, each as `f32`.
pub const GRADIENT_PARAMS_OFFSET: usize = 48;
/// Byte offset of the 8 stop positions.
pub const GRADIENT_POSITIONS_OFFSET: usize = 64;
/// Byte offset of the 8 RGBA stop colors.
pub const GRADIENT_COLORS_OFFSET: usize = 96;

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
    let Some(inverse) = matrix.invert() else {
        return LocalSpace::Singular;
    };
    let m = &matrix.values;
    if m[6] != 0.0 || m[7] != 0.0 || m[8] != 1.0 {
        return LocalSpace::Perspective;
    }
    let v = &inverse.values;
    LocalSpace::Affine([[v[0], v[1], v[2]], [v[3], v[4], v[5]]])
}

/// Number of a tile mode in the shader uniform blocks: 0 = clamp,
/// 1 = repeat, 2 = mirror, 3 = decal.
const fn tile_mode_number(mode: TileMode) -> u8 {
    match mode {
        TileMode::Clamp => 0,
        TileMode::Repeat => 1,
        TileMode::Mirror => 2,
        TileMode::Decal => 3,
    }
}

/// Everything a built-in gradient specifies, read through its accessors.
struct GradientDescription<'a> {
    /// The shader-specific `geometry` vector.
    geometry: [f32; 4],
    /// Start and end radius (two-point conical gradients only).
    radii: [f32; 2],
    colors: &'a [Color4f],
    positions: Option<&'a [f32]>,
    tile_mode: TileMode,
    flags: GradientFlags,
}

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
    gradient: &GradientDescription<'_>,
    space: &LocalSpace,
    paint: &Paint,
) -> (BuiltinShader, PaintUniforms) {
    let premultiplied = gradient.flags.contains(GradientFlags::INTERPOLATE_PREMUL);
    let Some(stops) = GradientStops::new(gradient.colors, gradient.positions, premultiplied) else {
        return unsupported(paint);
    };
    let tile = tile_mode_number(gradient.tile_mode);
    match space {
        LocalSpace::Perspective => unsupported(paint),
        // A non-invertible local matrix draws nothing, as in Skia.
        LocalSpace::Singular => (
            kind,
            pack_gradient(
                gradient.geometry,
                gradient.radii,
                IDENTITY_ROWS,
                0,
                &GradientStops::transparent(),
                0.0,
            ),
        ),
        LocalSpace::Affine(rows) => (
            kind,
            pack_gradient(
                gradient.geometry,
                gradient.radii,
                *rows,
                tile,
                &stops,
                paint.alpha(),
            ),
        ),
    }
}

/// Pack the uniform block shared by the gradient fragment shaders
/// ([`GRADIENT_UNIFORM_SIZE`] bytes; see
/// [`crate::shader::builtin::RADIAL_GRADIENT_FS`]).
fn pack_gradient(
    geometry: [f32; 4],
    radii: [f32; 2],
    rows: AffineRows,
    tile: u8,
    stops: &GradientStops,
    alpha: f32,
) -> PaintUniforms {
    let mut floats = [0.0f32; GRADIENT_UNIFORM_SIZE / 4];
    floats[..4].copy_from_slice(&geometry);
    floats[4..7].copy_from_slice(&rows[0]);
    floats[7] = radii[0];
    floats[8..11].copy_from_slice(&rows[1]);
    floats[11] = radii[1];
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

// ----- Image shaders -----

/// Size in bytes of the uniform block of the built-in image shader
/// ([`crate::shader::builtin::IMAGE_SHADER_FS`], which documents the layout).
pub const IMAGE_UNIFORM_SIZE: usize = 64;

/// How a sampler treats texture coordinates outside `[0, 1]`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SamplerAddressMode {
    /// Clamp to the edge texel.
    ClampToEdge,
    /// Repeat the texture.
    Repeat,
    /// Repeat the texture, mirroring every other repetition.
    MirrorRepeat,
}

/// Texel filter of a sampler.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SamplerFilter {
    /// Nearest texel.
    Nearest,
    /// Bilinear interpolation.
    Linear,
}

/// Mipmap use of a sampler.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SamplerMipmap {
    /// Sample the base level only.
    None,
    /// Sample the nearest mip level.
    Nearest,
    /// Interpolate between the two nearest mip levels.
    Linear,
}

/// The sampler an image paint must be drawn with.
///
/// With the `wgpu-backend` feature,
/// `crate::wgpu_backend::image_sampler_descriptor` turns it into a
/// `wgpu::SamplerDescriptor`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ImageSamplerState {
    /// Horizontal address mode. `Clamp`, `Repeat` and `Mirror` tiling map to
    /// the address mode of the same name; a `Decal` axis clamps to edge and
    /// is made transparent outside the image by the fragment shader.
    pub address_mode_u: SamplerAddressMode,
    /// Vertical address mode.
    pub address_mode_v: SamplerAddressMode,
    /// Magnification and minification filter (`FilterMode`).
    pub filter: SamplerFilter,
    /// Mipmap use (`MipmapMode`). Anything but [`SamplerMipmap::None`]
    /// needs a texture with a mip chain.
    pub mipmap: SamplerMipmap,
}

/// What an image shader specifies about sampling: where each geometry
/// position samples the image, and how. See [`image_shader_params`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ImageShaderParams {
    /// Rows `[[a, c, tx], [b, d, ty]]` of the affine map from a geometry
    /// position to image pixel coordinates (the inverse of the shader's
    /// complete local matrix; the identity when it has none):
    /// `u_px = a*x + c*y + tx`, `v_px = b*x + d*y + ty`. Divide by the image
    /// size for normalized texture coordinates.
    pub position_to_image: [[f32; 3]; 2],
    /// Image bounds in the shader's coordinate space.
    pub image_bounds: Option<Rect>,
    /// Horizontal and vertical tile modes.
    pub tile_modes: Option<(TileMode, TileMode)>,
    /// Filter and mipmap modes.
    pub sampling: Option<SamplingOptions>,
}

/// The image shader of a paint, with its complete local matrix, when the
/// paint's plan is [`BuiltinShader::Image`] with something to draw.
fn drawable_image(paint: &Paint) -> Option<(&ImageShader, AffineRows)> {
    let unwrapped = unwrap_local_matrix(paint.shader()?.as_ref())?;
    if unwrapped.shader.shader_kind() != ShaderKind::Image {
        return None;
    }
    let image = downcast::<ImageShader>(unwrapped.shader)?;
    let LocalSpace::Affine(rows) = local_space(unwrapped.local_matrix.as_ref()) else {
        return None;
    };
    image_size(image).map(|_| (image, rows))
}

/// Size in pixels of the image a shader samples: that of its pixel data,
/// or of its bounds for a shader created without pixels. `None` if it is
/// empty or not finite.
fn image_size(image: &ImageShader) -> Option<[f32; 2]> {
    let size = image.image_info().map_or_else(
        || [image.bounds().width(), image.bounds().height()],
        |info| {
            [
                skia_rs_core::cast::scalar_from_i32(info.width()),
                skia_rs_core::cast::scalar_from_i32(info.height()),
            ]
        },
    );
    (size[0].is_finite() && size[1].is_finite() && size[0] > 0.0 && size[1] > 0.0).then_some(size)
}

/// Sampling parameters of the paint's image shader.
///
/// The plan of an image paint ([`paint_to_pipeline`]) already carries the
/// local matrix and `Decal` tiling in its uniform block; this reports the
/// same parameters in a form callers can inspect, together with the tile
/// and sampling modes that [`image_sampler_state`] turns into a sampler.
///
/// Returns `None` if the paint's plan is not [`BuiltinShader::Image`] or
/// draws nothing: no image shader (directly or inside `LocalMatrixShader`
/// wrappers), an image shader that is not `skia_rs_paint`'s `ImageShader`,
/// a local matrix that is not invertible or has perspective, or an empty
/// image.
#[must_use]
pub fn image_shader_params(paint: &Paint) -> Option<ImageShaderParams> {
    let (image, position_to_image) = drawable_image(paint)?;
    Some(ImageShaderParams {
        position_to_image,
        image_bounds: Some(image.bounds()),
        tile_modes: Some((image.tile_mode_x(), image.tile_mode_y())),
        sampling: Some(image.sampling()),
    })
}

/// The sampler the paint's image shader must be drawn with.
///
/// `Clamp`, `Repeat` and `Mirror` tiling become sampler address modes. A
/// `Decal` axis clamps to edge; the fragment shader makes it transparent
/// outside the image. The filter and mipmap modes are the shader's
/// `SamplingOptions`.
///
/// Returns `None` in the cases [`image_shader_params`] does.
#[must_use]
pub fn image_sampler_state(paint: &Paint) -> Option<ImageSamplerState> {
    let (image, _) = drawable_image(paint)?;
    let address = |mode: TileMode| match mode {
        TileMode::Clamp | TileMode::Decal => SamplerAddressMode::ClampToEdge,
        TileMode::Repeat => SamplerAddressMode::Repeat,
        TileMode::Mirror => SamplerAddressMode::MirrorRepeat,
    };
    let sampling = image.sampling();
    Some(ImageSamplerState {
        address_mode_u: address(image.tile_mode_x()),
        address_mode_v: address(image.tile_mode_y()),
        filter: match sampling.filter {
            FilterMode::Nearest => SamplerFilter::Nearest,
            FilterMode::Linear => SamplerFilter::Linear,
        },
        mipmap: match sampling.mipmap {
            MipmapMode::None => SamplerMipmap::None,
            MipmapMode::Nearest => SamplerMipmap::Nearest,
            MipmapMode::Linear => SamplerMipmap::Linear,
        },
    })
}

/// Plan for an image shader.
///
/// The image itself is a texture binding (`ImageShader::pixels`, uploaded
/// by the caller) sampled through the sampler described by
/// [`image_sampler_state`]. Everything else the shader specifies is in the
/// uniform block ([`IMAGE_UNIFORM_SIZE`] bytes, layout on
/// [`crate::shader::builtin::IMAGE_SHADER_FS`]): the inverse of the local
/// matrix, the image size, which axes are `Decal`, whether filtering is
/// linear (it decides how a `Decal` edge fades) and the paint alpha. An
/// image shader replaces the paint's rgb and is only modulated by the
/// paint's *alpha*; textures are premultiplied, so that scales all four
/// channels.
///
/// A non-invertible local matrix or an empty image draws nothing, as in
/// Skia. A local matrix with perspective is `Unsupported`.
fn image_plan(
    image: &ImageShader,
    space: &LocalSpace,
    paint: &Paint,
) -> (BuiltinShader, PaintUniforms) {
    let nothing = || {
        (
            BuiltinShader::Image,
            pack_image(IDENTITY_ROWS, [1.0, 1.0], [0.0; 4]),
        )
    };
    match space {
        LocalSpace::Perspective => unsupported(paint),
        LocalSpace::Singular => nothing(),
        LocalSpace::Affine(rows) => image_size(image).map_or_else(nothing, |size| {
            let flag = |on: bool| if on { 1.0 } else { 0.0 };
            let params = [
                flag(image.tile_mode_x() == TileMode::Decal),
                flag(image.tile_mode_y() == TileMode::Decal),
                flag(image.sampling().filter == FilterMode::Linear),
                paint.alpha(),
            ];
            (BuiltinShader::Image, pack_image(*rows, size, params))
        }),
    }
}

/// Pack the uniform block of [`crate::shader::builtin::IMAGE_SHADER_FS`].
fn pack_image(rows: AffineRows, size: [f32; 2], params: [f32; 4]) -> PaintUniforms {
    let mut floats = [0.0f32; IMAGE_UNIFORM_SIZE / 4];
    floats[..3].copy_from_slice(&rows[0]);
    floats[4..7].copy_from_slice(&rows[1]);
    floats[8..12].copy_from_slice(&[size[0], size[1], 1.0 / size[0], 1.0 / size[1]]);
    floats[12..16].copy_from_slice(&params);
    PaintUniforms {
        bytes: floats.iter().flat_map(|f| f.to_le_bytes()).collect(),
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
        LinearGradient as LG, RadialGradient as RG, ShaderRef, SweepGradient as SG,
    };
    use std::sync::Arc;

    #[test]
    fn test_paint_effects_are_unsupported() {
        // Regression (G3): the plan only draws the shader, so a paint whose
        // color filter, mask filter, image filter or path effect changes the
        // result must not be reported as a faithful solid-color plan.
        use skia_rs_paint::filter::{
            BlurImageFilter, BlurMaskFilter, BlurStyle, ColorMatrixFilter,
        };
        use skia_rs_path::effects::DashEffect;
        use std::sync::Arc;

        let mut base = Paint::default();
        base.set_color(Color4f::new(1.0, 0.0, 0.0, 1.0));
        assert_eq!(
            paint_to_pipeline(&base).selection.shader,
            BuiltinShader::SolidColor
        );

        let mut p = base.clone();
        p.set_color_filter(Some(Arc::new(ColorMatrixFilter::grayscale())));
        assert_eq!(
            paint_to_pipeline(&p).selection.shader,
            BuiltinShader::Unsupported
        );

        let mut p = base.clone();
        p.set_mask_filter(Some(Arc::new(BlurMaskFilter::new(BlurStyle::Normal, 2.0))));
        assert_eq!(
            paint_to_pipeline(&p).selection.shader,
            BuiltinShader::Unsupported
        );

        let mut p = base.clone();
        p.set_image_filter(Some(Arc::new(BlurImageFilter::new(
            2.0,
            2.0,
            TileMode::Decal,
        ))));
        assert_eq!(
            paint_to_pipeline(&p).selection.shader,
            BuiltinShader::Unsupported
        );

        let mut p = base.clone();
        p.set_path_effect(Some(Arc::new(
            DashEffect::new(vec![4.0, 2.0], 0.0).unwrap(),
        )));
        let plan = paint_to_pipeline(&p);
        assert_eq!(plan.selection.shader, BuiltinShader::Unsupported);
        // The fallback still carries the paint's own color.
        assert_eq!(plan.uniforms.bytes, paint_to_pipeline(&base).uniforms.bytes);
    }

    #[test]
    fn test_srgb_target_fragment_shaders_are_valid_and_converted() {
        // Every built-in gets a linearizing wrapper for sRGB targets and
        // still parses; other targets keep the original source.
        for shader in [
            BuiltinShader::SolidColor,
            BuiltinShader::LinearGradient,
            BuiltinShader::RadialGradient,
            BuiltinShader::SweepGradient,
            BuiltinShader::TwoPointConicalGradient,
            BuiltinShader::Image,
            BuiltinShader::Unsupported,
        ] {
            let (_, fs) = shader.wgsl_sources();
            let converted = fragment_source_for_srgb_target(fs);
            assert!(converted.contains("fn fs_main_encoded("), "{shader:?}");
            assert!(
                converted.contains("encoded_premul_to_linear(fs_main_encoded("),
                "{shader:?}"
            );
            assert_eq!(converted.matches("@fragment").count(), 1, "{shader:?}");
            naga::front::wgsl::parse_str(&converted)
                .unwrap_or_else(|e| panic!("{shader:?}: {}", e.emit_to_string(&converted)));
        }
        let selection = paint_to_pipeline(&Paint::new()).selection;
        let (_, plain) = selection.shader.wgsl_sources();
        let unorm = build_pipeline_descriptor_with_target(&selection, TextureFormat::Bgra8Unorm);
        assert_eq!(unorm.fragment_shader, plain);
        for format in [TextureFormat::Rgba8UnormSrgb, TextureFormat::Bgra8UnormSrgb] {
            let srgb = build_pipeline_descriptor_with_target(&selection, format);
            assert_ne!(srgb.fragment_shader, plain, "{format:?}");
        }
        // A shader without the built-in entry-point shape is left alone.
        assert_eq!(
            fragment_source_for_srgb_target("fn other() {}"),
            "fn other() {}"
        );
    }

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

        // One color (a solid color), no colors, the maximum, and one too
        // many.
        let plan = plan_for(linear(
            vec![Color4f::new(0.5, 0.5, 0.5, 1.0)],
            None,
            TileMode::Clamp,
        ));
        assert_eq!(plan.selection.shader, BuiltinShader::SolidColor);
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
        // A shader that is not one of `skia_rs_paint`'s types cannot be
        // read, whatever kind it claims. (Gradients used to be "recovered"
        // from two samples, a color from one, and an image shader was
        // planned as a plain texture.)
        for kind in [
            ShaderKind::Color,
            ShaderKind::LinearGradient,
            ShaderKind::RadialGradient,
            ShaderKind::SweepGradient,
            ShaderKind::TwoPointConicalGradient,
            ShaderKind::Image,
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
            assert!(image_shader_params(&paint).is_none());
            assert!(image_sampler_state(&paint).is_none());
        }
    }

    fn red() -> ShaderRef {
        Arc::new(ColorShader::new(Color4f::new(1.0, 0.0, 0.0, 1.0)))
    }

    fn plan_of(shader: ShaderRef) -> PaintPlan {
        let mut paint = Paint::new();
        paint.set_color(Color4f::new(0.25, 0.5, 0.75, 1.0));
        paint.set_shader(Some(shader));
        paint_to_pipeline(&paint)
    }

    #[test]
    fn test_composite_and_procedural_shaders_are_unsupported() {
        use skia_rs_paint::shader::{BlendShader, ComposeShader, PerlinNoiseShader};
        use skia_rs_paint::{RuntimeEffect, UniformData};

        // Blend, compose and Perlin noise have no built-in GPU shader.
        let blend: ShaderRef = Arc::new(BlendShader::new(BlendMode::Multiply, red(), red()));
        let compose: ShaderRef = Arc::new(ComposeShader::new(red(), red(), BlendMode::SrcOver));
        let noise: ShaderRef = Arc::new(PerlinNoiseShader::fractal_noise(0.1, 0.1, 2, 0.0));
        // A runtime (SkSL) shader reports `ShaderKind::Color` as its
        // "closest" kind; it used to be drawn as the solid color of its
        // sample at the origin.
        let effect = RuntimeEffect::make_for_shader(
            "half4 main(float2 p) { return half4(p.x / 100.0, 0.0, 0.0, 1.0); }",
        )
        .expect("valid SkSL");
        let effect = Arc::new(effect);
        let uniforms = UniformData::new(effect.uniform_size());
        let runtime: ShaderRef = Arc::new(effect.make_shader(&uniforms, &[]).expect("shader"));
        assert_eq!(runtime.shader_kind(), ShaderKind::Color);

        for (name, shader) in [
            ("blend", blend),
            ("compose", compose),
            ("perlin noise", noise),
            ("runtime", runtime),
        ] {
            // ...whether drawn directly or through a local-matrix wrapper.
            let wrapped: ShaderRef = Arc::new(LocalMatrixShader::new(
                shader.clone(),
                Matrix::scale(2.0, 2.0),
            ));
            for plan in [plan_of(shader), plan_of(wrapped)] {
                assert_eq!(plan.selection.shader, BuiltinShader::Unsupported, "{name}");
                assert_eq!(
                    uniform_floats(&plan, 0, 4),
                    vec![0.25, 0.5, 0.75, 1.0],
                    "{name} falls back to the paint color"
                );
            }
        }

        // The empty shader is exact: it draws nothing.
        let plan = plan_of(Arc::new(EmptyShader::new()));
        assert_eq!(plan.selection.shader, BuiltinShader::SolidColor);
        assert_eq!(uniform_floats(&plan, 0, 4), vec![0.0; 4]);
    }

    #[test]
    fn test_local_matrix_shader_is_unwrapped_and_composed_once() {
        // Outer wrapper W1, inner wrapper W2, gradient with its own L: the
        // gradient is evaluated at L^-1 * W2^-1 * W1^-1 * p, i.e. its
        // complete local matrix is W1 * W2 * L -- each applied once.
        let w1 = Matrix::translate(10.0, 0.0);
        let w2 = Matrix::scale(2.0, 4.0);
        let own = Matrix::translate(0.0, 3.0);
        let gradient = linear(rgb_stops(), None, TileMode::Mirror).with_local_matrix(own);
        let inner: ShaderRef = Arc::new(LocalMatrixShader::new(Arc::new(gradient.clone()), w2));
        let outer: ShaderRef = Arc::new(LocalMatrixShader::new(inner.clone(), w1));

        let plan = plan_of(outer.clone());
        assert_eq!(plan.selection.shader, BuiltinShader::LinearGradient);
        // The gradient's own parameters are untouched.
        assert_eq!(uniform_floats(&plan, 0, 4), vec![0.0, 0.0, 10.0, 0.0]);
        assert_eq!(uniform_f32(&plan, GRADIENT_PARAMS_OFFSET), 2.0);
        assert_eq!(uniform_f32(&plan, GRADIENT_PARAMS_OFFSET + 4), 3.0);
        // x' = (x - 10) / 2, y' = y / 4 - 3.
        let rows = uniform_floats(&plan, GRADIENT_LOCAL_MATRIX_OFFSET, 8);
        let expected = [0.5, 0.0, -5.0, 0.0, 0.0, 0.25, -3.0, 0.0];
        for (got, want) in rows.iter().zip(expected) {
            assert!((got - want).abs() < 1e-6, "{rows:?}");
        }
        // The packed rows agree with how `skia_rs_paint` samples the
        // wrapper: the same point of the gradient's own space.
        let apply = |x: f32, y: f32| {
            (
                rows[0].mul_add(x, rows[1] * y) + rows[2],
                rows[4].mul_add(x, rows[5] * y) + rows[6],
            )
        };
        for (x, y) in [(0.0, 0.0), (13.0, 7.0), (-4.0, 25.0)] {
            let (gx, gy) = apply(x, y);
            let direct = gradient.sample(gx, gy);
            let through = skia_rs_paint::shader::sample_with_local_matrix(outer.as_ref(), x, y);
            for (a, b) in [
                (direct.r, through.r),
                (direct.g, through.g),
                (direct.b, through.b),
            ] {
                assert!(
                    (a - b).abs() < 1e-4,
                    "({x}, {y}): {direct:?} vs {through:?}"
                );
            }
        }

        // One wrapper around a gradient without a matrix of its own.
        let single_wrapper: ShaderRef = Arc::new(LocalMatrixShader::new(
            Arc::new(linear(rgb_stops(), None, TileMode::Clamp)),
            w2,
        ));
        let plan = plan_of(single_wrapper);
        assert_eq!(
            uniform_floats(&plan, GRADIENT_LOCAL_MATRIX_OFFSET, 8),
            vec![0.5, 0.0, 0.0, 0.0, 0.0, 0.25, 0.0, 0.0]
        );

        // A singular wrapper draws nothing -- even around a solid color.
        let singular: ShaderRef = Arc::new(LocalMatrixShader::new(inner, Matrix::scale(0.0, 0.0)));
        let plan = plan_of(singular);
        assert_eq!(plan.selection.shader, BuiltinShader::LinearGradient);
        assert_eq!(uniform_f32(&plan, GRADIENT_PARAMS_OFFSET + 12), 0.0);
        let plan = plan_of(Arc::new(LocalMatrixShader::new(
            red(),
            Matrix::scale(0.0, 1.0),
        )));
        assert_eq!(plan.selection.shader, BuiltinShader::SolidColor);
        assert_eq!(uniform_floats(&plan, 0, 4), vec![0.0; 4]);
        // An invertible wrapper around a solid color changes nothing.
        let plan = plan_of(Arc::new(LocalMatrixShader::new(red(), w2)));
        assert_eq!(uniform_floats(&plan, 0, 4), vec![1.0, 0.0, 0.0, 1.0]);

        // A chain too deep to unwrap is reported, not truncated.
        let mut deep = red();
        for _ in 0..=MAX_LOCAL_MATRIX_WRAPPERS {
            deep = Arc::new(LocalMatrixShader::new(deep, Matrix::translate(1.0, 0.0)));
        }
        assert_eq!(plan_of(deep).selection.shader, BuiltinShader::Unsupported);
    }

    #[test]
    fn test_two_point_conical_gradient_plan() {
        use skia_rs_paint::shader::TwoPointConicalGradient as TPC;

        let conical = TPC::new(
            Point::new(1.0, 2.0),
            3.0,
            Point::new(10.0, 20.0),
            30.0,
            rgb_stops(),
            Some(vec![0.0, 0.25, 1.0]),
            TileMode::Repeat,
        )
        .with_flags(GradientFlags::INTERPOLATE_PREMUL)
        .with_local_matrix(Matrix::scale(2.0, 2.0));
        let plan = plan_for(conical);
        assert_eq!(
            plan.selection.shader,
            BuiltinShader::TwoPointConicalGradient
        );
        assert_eq!(plan.uniforms.len(), GRADIENT_UNIFORM_SIZE);
        // Centres in `geometry`, radii in the spare row components.
        assert_eq!(uniform_floats(&plan, 0, 4), vec![1.0, 2.0, 10.0, 20.0]);
        assert_eq!(
            uniform_floats(&plan, GRADIENT_LOCAL_MATRIX_OFFSET, 8),
            vec![0.5, 0.0, 0.0, 3.0, 0.0, 0.5, 0.0, 30.0]
        );
        assert_eq!(
            uniform_floats(&plan, GRADIENT_PARAMS_OFFSET, 4),
            vec![1.0, 3.0, 1.0, 1.0]
        );
        assert_eq!(
            uniform_floats(&plan, GRADIENT_POSITIONS_OFFSET, 3),
            vec![0.0, 0.25, 1.0]
        );
        let (_, fs) = BuiltinShader::TwoPointConicalGradient.wgsl_sources();
        assert!(fs.contains("local_y.w"));
    }

    #[test]
    #[allow(
        clippy::too_many_lines,
        reason = "one table of cases checked by one loop"
    )]
    fn test_one_color_and_degenerate_gradients_plan_the_cpu_shaders_color() {
        // `SkGradientShader::Make*` makes a one-color gradient a solid color
        // (no tiling: `Decal` does not cut it off) and resolves degenerate
        // geometry to one color (`MakeDegenerateGradient`: the last color
        // for Clamp, the average for Repeat / Mirror, nothing for Decal);
        // `MakeSweep` refuses reversed or non-finite angles. The CPU
        // shaders do the same; the plan must be a solid color equal to the
        // CPU shader's color at every point.
        use skia_rs_paint::shader::TwoPointConicalGradient as TPC;
        let pt = Point::new;
        let half_red = || vec![Color4f::new(1.0, 0.0, 0.0, 0.5)];
        let mut shaders: Vec<(String, ShaderRef)> = vec![
            (
                "linear one color Decal".into(),
                Arc::new(linear(half_red(), None, TileMode::Decal)),
            ),
            (
                "radial one color Decal".into(),
                Arc::new(RG::new(
                    pt(0.0, 0.0),
                    2.0,
                    half_red(),
                    None,
                    TileMode::Decal,
                )),
            ),
            (
                "sweep one color".into(),
                Arc::new(SG::new(
                    pt(0.0, 0.0),
                    0.0,
                    90.0,
                    half_red(),
                    None,
                    TileMode::Decal,
                )),
            ),
            (
                "conical one color".into(),
                Arc::new(TPC::new(
                    pt(0.0, 0.0),
                    1.0,
                    pt(3.0, 0.0),
                    2.0,
                    half_red(),
                    None,
                    TileMode::Decal,
                )),
            ),
            (
                "linear NaN".into(),
                Arc::new(LG::new(
                    pt(0.0, 0.0),
                    pt(f32::NAN, 0.0),
                    rgb_stops(),
                    None,
                    TileMode::Clamp,
                )),
            ),
            (
                "linear within 1/32768".into(),
                Arc::new(LG::new(
                    pt(4.0, 4.0),
                    pt(4.0, 4.0 + 1.0 / 65536.0),
                    rgb_stops(),
                    None,
                    TileMode::Mirror,
                )),
            ),
            (
                "sweep reversed".into(),
                Arc::new(SG::new(
                    pt(0.0, 0.0),
                    90.0,
                    10.0,
                    rgb_stops(),
                    None,
                    TileMode::Clamp,
                )),
            ),
            (
                "sweep infinite".into(),
                Arc::new(SG::new(
                    pt(0.0, 0.0),
                    0.0,
                    f32::INFINITY,
                    rgb_stops(),
                    None,
                    TileMode::Repeat,
                )),
            ),
            (
                "sweep equal zero angles Clamp".into(),
                Arc::new(SG::new(
                    pt(0.0, 0.0),
                    0.0,
                    0.0,
                    rgb_stops(),
                    None,
                    TileMode::Clamp,
                )),
            ),
            (
                "conical same circle r = 0 Clamp".into(),
                Arc::new(TPC::new(
                    pt(1.0, 1.0),
                    0.0,
                    pt(1.0, 1.0),
                    0.0,
                    rgb_stops(),
                    None,
                    TileMode::Clamp,
                )),
            ),
        ];
        for tile in [
            TileMode::Clamp,
            TileMode::Repeat,
            TileMode::Mirror,
            TileMode::Decal,
        ] {
            shaders.push((
                format!("linear same point {tile:?}"),
                Arc::new(LG::new(
                    pt(4.0, 4.0),
                    pt(4.0, 4.0),
                    rgb_stops(),
                    Some(vec![0.0, 0.2, 1.0]),
                    tile,
                )),
            ));
            shaders.push((
                format!("radial zero radius {tile:?}"),
                Arc::new(RG::new(pt(4.0, 4.0), 0.0, rgb_stops(), None, tile)),
            ));
            if tile != TileMode::Clamp {
                shaders.push((
                    format!("sweep equal angles {tile:?}"),
                    Arc::new(SG::new(pt(0.0, 0.0), 45.0, 45.0, rgb_stops(), None, tile)),
                ));
                shaders.push((
                    format!("conical same circle {tile:?}"),
                    Arc::new(TPC::new(
                        pt(1.0, 1.0),
                        5.0,
                        pt(1.0, 1.0),
                        5.0,
                        rgb_stops(),
                        None,
                        tile,
                    )),
                ));
            }
        }
        for (name, shader) in shaders {
            let mut paint = Paint::new();
            paint.set_shader(Some(shader.clone()));
            paint.set_alpha(0.5);
            let plan = paint_to_pipeline(&paint);
            assert_eq!(plan.selection.shader, BuiltinShader::SolidColor, "{name}");
            // Straight alpha in the uniform, the paint alpha applied.
            let rgba = uniform_floats(&plan, 0, 4);
            let alpha = rgba[3];
            for (x, y) in [(0.0, 0.0), (-7.0, 3.0), (9.0, -2.0), (30.0, 30.0)] {
                let cpu = skia_rs_paint::shader::sample_with_local_matrix(shader.as_ref(), x, y);
                let want = [cpu.r * 0.5, cpu.g * 0.5, cpu.b * 0.5, cpu.a * 0.5];
                let got = [rgba[0] * alpha, rgba[1] * alpha, rgba[2] * alpha, alpha];
                for (got, want) in got.iter().zip(want) {
                    assert!(
                        (got - want).abs() < 1e-6,
                        "{name} at ({x}, {y}): {got} vs {want}"
                    );
                }
            }
        }

        // Clamped equal angles / the same circle with a positive radius:
        // the first color up to the angle / radius, the last past it, as
        // the stops {c0, c0, cLast} at {0, 1, 1} Skia makes.
        let sweep = plan_for(SG::new(
            pt(2.0, 3.0),
            90.0,
            90.0,
            rgb_stops(),
            None,
            TileMode::Clamp,
        ));
        assert_eq!(sweep.selection.shader, BuiltinShader::SweepGradient);
        assert_eq!(
            uniform_floats(&sweep, GRADIENT_GEOMETRY_OFFSET, 4),
            [2.0, 3.0, 0.0, 90.0]
        );
        let conical = plan_for(TPC::new(
            pt(2.0, 3.0),
            5.0,
            pt(2.0, 3.0),
            5.0,
            rgb_stops(),
            None,
            TileMode::Clamp,
        ));
        assert_eq!(conical.selection.shader, BuiltinShader::RadialGradient);
        assert_eq!(
            uniform_floats(&conical, GRADIENT_GEOMETRY_OFFSET, 3),
            [2.0, 3.0, 5.0]
        );
        for plan in [sweep, conical] {
            assert_eq!(uniform_floats(&plan, GRADIENT_PARAMS_OFFSET, 2), [0.0, 3.0]);
            assert_eq!(
                uniform_floats(&plan, GRADIENT_POSITIONS_OFFSET, 3),
                [0.0, 1.0, 1.0]
            );
            assert_eq!(
                uniform_floats(&plan, GRADIENT_COLORS_OFFSET, 12),
                [1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0]
            );
        }

        // A singular local matrix still draws nothing.
        let plan = plan_for(
            linear(half_red(), None, TileMode::Clamp).with_local_matrix(Matrix::scale(0.0, 1.0)),
        );
        assert_eq!(uniform_floats(&plan, 0, 4), [0.0; 4]);
    }

    #[test]
    fn test_gradient_stop_search_takes_the_later_color_at_a_hard_stop() {
        // Skia's stop search (`t >= ts[i]`), as `skia_rs_paint` samples it.
        let (_, fs) = BuiltinShader::LinearGradient.wgsl_sources();
        assert!(fs.contains("if t < gradient_stop_position(0)"), "{fs}");
        assert!(fs.contains("if t < p1"), "{fs}");
    }

    fn image(tile_x: TileMode, tile_y: TileMode, sampling: SamplingOptions) -> ImageShader {
        ImageShader::new(Rect::new(0.0, 0.0, 8.0, 4.0), tile_x, tile_y, sampling)
    }

    fn sampling(filter: FilterMode, mipmap: MipmapMode) -> SamplingOptions {
        SamplingOptions { filter, mipmap }
    }

    #[test]
    fn test_image_shader_plan_carries_matrix_decal_filter_and_alpha() {
        let nearest = sampling(FilterMode::Nearest, MipmapMode::None);
        let mut paint = Paint::new(); // opaque black: must not tint the image
        paint.set_shader(Some(Arc::new(
            image(TileMode::Decal, TileMode::Repeat, nearest)
                .with_local_matrix(Matrix::translate(10.0, 20.0).concat(&Matrix::scale(2.0, 4.0))),
        )));
        paint.set_alpha(0.25);
        let plan = paint_to_pipeline(&paint);
        assert_eq!(plan.selection.shader, BuiltinShader::Image);
        assert_eq!(plan.uniforms.len(), IMAGE_UNIFORM_SIZE);
        // Rows: position -> image pixels (the inverse local matrix).
        let rows = uniform_floats(&plan, 0, 8);
        for (got, want) in rows.iter().zip([0.5, 0.0, -5.0, 0.0, 0.0, 0.25, -5.0, 0.0]) {
            assert!((got - want).abs() < 1e-6, "{rows:?}");
        }
        // Size and its reciprocal; decal x only, nearest, paint alpha.
        assert_eq!(uniform_floats(&plan, 32, 4), vec![8.0, 4.0, 0.125, 0.25]);
        assert_eq!(uniform_floats(&plan, 48, 4), vec![1.0, 0.0, 0.0, 0.25]);
        let (vs, fs) = BuiltinShader::Image.wgsl_sources();
        assert!(vs.contains("local_position") && fs.contains("decal_coverage"));

        let params = image_shader_params(&paint).expect("image shader");
        assert_eq!(params.tile_modes, Some((TileMode::Decal, TileMode::Repeat)));
        assert_eq!(params.sampling, Some(nearest));
        assert_eq!(params.image_bounds, Some(Rect::new(0.0, 0.0, 8.0, 4.0)));
        for (row, want) in params
            .position_to_image
            .iter()
            .zip([[0.5, 0.0, -5.0], [0.0, 0.25, -5.0]])
        {
            for (got, want) in row.iter().zip(want) {
                assert!((got - want).abs() < 1e-6, "{params:?}");
            }
        }

        // Linear filtering is flagged (it decides how a decal edge fades).
        let linear_filter = sampling(FilterMode::Linear, MipmapMode::Linear);
        let plan = plan_for(image(TileMode::Clamp, TileMode::Decal, linear_filter));
        assert_eq!(uniform_floats(&plan, 48, 4), vec![0.0, 1.0, 1.0, 1.0]);

        // Through a local-matrix wrapper the matrices compose.
        let wrapped: ShaderRef = Arc::new(LocalMatrixShader::new(
            Arc::new(
                image(TileMode::Mirror, TileMode::Mirror, nearest)
                    .with_local_matrix(Matrix::scale(2.0, 2.0)),
            ),
            Matrix::translate(6.0, 0.0),
        ));
        let mut paint = Paint::new();
        paint.set_shader(Some(wrapped));
        let plan = paint_to_pipeline(&paint);
        assert_eq!(plan.selection.shader, BuiltinShader::Image);
        assert_eq!(uniform_floats(&plan, 0, 3), vec![0.5, 0.0, -3.0]);
        assert_eq!(
            image_shader_params(&paint).unwrap().position_to_image[0],
            [0.5, 0.0, -3.0]
        );

        // Non-invertible local matrix, or an empty image: draws nothing.
        for shader in [
            image(TileMode::Clamp, TileMode::Clamp, nearest)
                .with_local_matrix(Matrix::scale(0.0, 0.0)),
            ImageShader::new(
                Rect::new(0.0, 0.0, 0.0, 4.0),
                TileMode::Clamp,
                TileMode::Clamp,
                nearest,
            ),
        ] {
            let mut paint = Paint::new();
            paint.set_shader(Some(Arc::new(shader)));
            let plan = paint_to_pipeline(&paint);
            assert_eq!(plan.selection.shader, BuiltinShader::Image);
            assert_eq!(uniform_f32(&plan, 60), 0.0, "zero alpha");
            assert!(uniform_floats(&plan, 0, 16).iter().all(|f| f.is_finite()));
            assert!(image_shader_params(&paint).is_none());
            assert!(image_sampler_state(&paint).is_none());
        }

        // Perspective cannot be carried by the affine rows.
        let mut perspective = Matrix::IDENTITY;
        perspective.values[7] = 0.01;
        let mut paint = Paint::new();
        paint.set_shader(Some(Arc::new(
            image(TileMode::Clamp, TileMode::Clamp, nearest).with_local_matrix(perspective),
        )));
        assert_eq!(
            paint_to_pipeline(&paint).selection.shader,
            BuiltinShader::Unsupported
        );
        assert!(image_shader_params(&paint).is_none());

        // No image shader at all.
        assert!(image_shader_params(&Paint::new()).is_none());
        assert!(image_sampler_state(&Paint::new()).is_none());
    }

    #[test]
    fn test_image_sampler_state_maps_tile_and_sampling_modes() {
        let state_of = |tile_x, tile_y, filter, mipmap| {
            let mut paint = Paint::new();
            paint.set_shader(Some(Arc::new(image(
                tile_x,
                tile_y,
                sampling(filter, mipmap),
            ))));
            image_sampler_state(&paint).expect("image shader")
        };
        for (tile, address) in [
            (TileMode::Clamp, SamplerAddressMode::ClampToEdge),
            (TileMode::Repeat, SamplerAddressMode::Repeat),
            (TileMode::Mirror, SamplerAddressMode::MirrorRepeat),
            // Decal clamps; the fragment shader cuts it off.
            (TileMode::Decal, SamplerAddressMode::ClampToEdge),
        ] {
            let state = state_of(tile, TileMode::Clamp, FilterMode::Nearest, MipmapMode::None);
            assert_eq!(state.address_mode_u, address, "{tile:?}");
            assert_eq!(state.address_mode_v, SamplerAddressMode::ClampToEdge);
            let state = state_of(TileMode::Clamp, tile, FilterMode::Nearest, MipmapMode::None);
            assert_eq!(state.address_mode_v, address, "{tile:?}");
        }
        for (filter, expected) in [
            (FilterMode::Nearest, SamplerFilter::Nearest),
            (FilterMode::Linear, SamplerFilter::Linear),
        ] {
            for (mipmap, expected_mipmap) in [
                (MipmapMode::None, SamplerMipmap::None),
                (MipmapMode::Nearest, SamplerMipmap::Nearest),
                (MipmapMode::Linear, SamplerMipmap::Linear),
            ] {
                let state = state_of(TileMode::Clamp, TileMode::Clamp, filter, mipmap);
                assert_eq!(state.filter, expected);
                assert_eq!(state.mipmap, expected_mipmap);
            }
        }
    }
}
