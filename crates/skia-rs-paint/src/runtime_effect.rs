//! Runtime effects for custom shaders.
//!
//! This module provides Skia's runtime effects system, allowing custom
//! shaders written in `SkSL` to be compiled and used at runtime.

use crate::shader::{Shader, ShaderKind};
use crate::sksl::{Expr, FnDecl, Parser, SkslProgram, SkslType, Stmt, UniformDecl};
use crate::sksl_interp::{Interp, SharedEnv, Value as SkslValue};
use skia_rs_core::cast::scalar_from_i32;
use skia_rs_core::{Color4f, Matrix, Scalar};
use std::collections::HashMap;
use std::fmt::Write as _;
use std::sync::{Arc, OnceLock};
use thiserror::Error;

/// Error type for runtime effect operations.
#[derive(Debug, Clone, Error)]
pub enum RuntimeEffectError {
    /// `SkSL` parsing error.
    #[error("Parse error: {0}")]
    ParseError(String),
    /// Compilation error.
    #[error("Compile error: {0}")]
    CompileError(String),
    /// Missing uniform.
    #[error("Missing uniform: {0}")]
    MissingUniform(String),
    /// Type mismatch.
    #[error("Type mismatch: {0}")]
    TypeMismatch(String),
    /// Invalid child count.
    #[error("Invalid child count: expected {expected}, got {got}")]
    InvalidChildCount {
        /// Expected number of children.
        expected: usize,
        /// Number of children supplied.
        got: usize,
    },
    /// Missing main function.
    #[error("Missing main function")]
    MissingMain,
    /// Invalid entry point signature.
    #[error("Invalid entry point signature: expected {expected}")]
    InvalidEntryPoint {
        /// Expected signature.
        expected: String,
    },
    /// Semantic validation (type checking / scope resolution) failed.
    #[error("Semantic validation failed: {0}")]
    ValidationFailed(String),
}

/// Uniform metadata.
#[derive(Debug, Clone)]
pub struct Uniform {
    /// Uniform name.
    pub name: String,
    /// Uniform type.
    pub ty: UniformType,
    /// Byte offset in uniform data.
    pub offset: usize,
    /// Array count (1 for non-arrays).
    pub count: usize,
}

/// Uniform types.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UniformType {
    /// Float scalar.
    Float,
    /// 2-component float vector.
    Float2,
    /// 3-component float vector.
    Float3,
    /// 4-component float vector.
    Float4,
    /// 2x2 float matrix.
    Float2x2,
    /// 3x3 float matrix.
    Float3x3,
    /// 4x4 float matrix.
    Float4x4,
    /// Integer scalar.
    Int,
    /// 2-component integer vector.
    Int2,
    /// 3-component integer vector.
    Int3,
    /// 4-component integer vector.
    Int4,
}

impl UniformType {
    /// Get the size in bytes.
    #[must_use]
    pub const fn size_bytes(&self) -> usize {
        match self {
            Self::Float | Self::Int => 4,
            Self::Float2 | Self::Int2 => 8,
            Self::Float3 | Self::Int3 => 12,
            Self::Float4 | Self::Int4 | Self::Float2x2 => 16,
            Self::Float3x3 => 36,
            Self::Float4x4 => 64,
        }
    }

    /// Get the number of floats/ints.
    #[must_use]
    pub const fn slot_count(&self) -> usize {
        match self {
            Self::Float | Self::Int => 1,
            Self::Float2 | Self::Int2 => 2,
            Self::Float3 | Self::Int3 => 3,
            Self::Float4 | Self::Int4 | Self::Float2x2 => 4,
            Self::Float3x3 => 9,
            Self::Float4x4 => 16,
        }
    }

    /// Check if this is a float type.
    #[must_use]
    pub const fn is_float(&self) -> bool {
        matches!(
            self,
            Self::Float
                | Self::Float2
                | Self::Float3
                | Self::Float4
                | Self::Float2x2
                | Self::Float3x3
                | Self::Float4x4
        )
    }
}

impl From<&SkslType> for UniformType {
    fn from(ty: &SkslType) -> Self {
        match ty {
            SkslType::Vec2 | SkslType::Half2 => Self::Float2,
            SkslType::Vec3 | SkslType::Half3 => Self::Float3,
            SkslType::Vec4 | SkslType::Half4 => Self::Float4,
            SkslType::Mat2 => Self::Float2x2,
            SkslType::Mat3 => Self::Float3x3,
            SkslType::Mat4 => Self::Float4x4,
            SkslType::Int => Self::Int,
            // Float, Half, and any other/future scalar-like type default
            // to a float uniform slot.
            _ => Self::Float,
        }
    }
}

/// Child shader/color filter metadata.
#[derive(Debug, Clone)]
pub struct Child {
    /// Child name.
    pub name: String,
    /// Child type.
    pub ty: ChildType,
    /// Index in children array.
    pub index: usize,
}

/// Child types.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ChildType {
    /// Shader child.
    Shader,
    /// Color filter child.
    ColorFilter,
    /// Blender child.
    Blender,
}

/// Target language for shader compilation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ShaderTarget {
    /// GLSL ES 3.0.
    GlslEs300,
    /// GLSL 4.5.
    Glsl450,
    /// SPIR-V.
    SpirV,
    /// Metal Shading Language.
    Msl,
    /// WebGPU Shading Language.
    Wgsl,
}

/// Maximum accepted `SkSL` source length in bytes, before and after
/// preprocessing. Runtime effect source is untrusted input; real shaders
/// are a few kilobytes.
pub const MAX_SKSL_SOURCE_LEN: usize = 256 * 1024;

/// Maximum total size in bytes of an effect's uniform block. Bounds both
/// the allocation made by [`UniformData::from_effect`] and the per-sample
/// cost of decoding uniforms in the software interpreter.
pub const MAX_UNIFORM_BYTES: usize = 64 * 1024;

/// A compiled runtime effect.
#[derive(Debug)]
pub struct RuntimeEffect {
    /// Original `SkSL` source.
    source: String,
    /// Parsed program.
    program: SkslProgram,
    /// Uniforms.
    uniforms: Vec<Uniform>,
    /// Children (shader/colorFilter).
    children: Vec<Child>,
    /// Total uniform data size.
    uniform_size: usize,
    /// Which kind of effect the entry point was validated as.
    kind: EffectKind,
    /// Index into `program.functions` of every function, by name.
    function_index: HashMap<String, usize>,
    /// Index into the bound children of every child, by name.
    child_index: HashMap<String, usize>,
    /// Values of the top-level constants, by name.
    globals: HashMap<String, SkslValue>,
    /// Compiled GLSL ES 3.0 (cached).
    glsl_cache: OnceLock<String>,
    /// Compiled GLSL 4.5 (cached separately: the two differ in preamble).
    glsl450_cache: OnceLock<String>,
    /// Compiled WGSL (cached).
    wgsl_cache: OnceLock<String>,
    /// Compiled MSL (cached).
    msl_cache: OnceLock<String>,
    /// Compiled SPIR-V words (cached).
    spv_cache: OnceLock<Vec<u32>>,
}

impl RuntimeEffect {
    /// Create a runtime effect from `SkSL` source for shaders.
    ///
    /// # Errors
    ///
    /// Returns an error if `source` fails to parse or fails `SkSL`
    /// validation for the shader effect kind.
    pub fn make_for_shader(source: &str) -> Result<Self, RuntimeEffectError> {
        Self::compile(source, EffectKind::Shader)
    }

    /// Create a runtime effect from `SkSL` source for color filters.
    ///
    /// # Errors
    ///
    /// Returns an error if `source` fails to parse or fails `SkSL`
    /// validation for the color-filter effect kind.
    pub fn make_for_color_filter(source: &str) -> Result<Self, RuntimeEffectError> {
        Self::compile(source, EffectKind::ColorFilter)
    }

    /// Create a runtime effect from `SkSL` source for blenders.
    ///
    /// # Errors
    ///
    /// Returns an error if `source` fails to parse or fails `SkSL`
    /// validation for the blender effect kind.
    pub fn make_for_blender(source: &str) -> Result<Self, RuntimeEffectError> {
        Self::compile(source, EffectKind::Blender)
    }

    fn compile(source: &str, kind: EffectKind) -> Result<Self, RuntimeEffectError> {
        if source.len() > MAX_SKSL_SOURCE_LEN {
            return Err(RuntimeEffectError::ParseError(format!(
                "source is {} bytes; the limit is {MAX_SKSL_SOURCE_LEN}",
                source.len()
            )));
        }
        // Preprocess the source to handle #define, #ifdef, etc. Macro
        // expansion can multiply the input size, so it is bounded too.
        let preprocessed = crate::sksl::preprocess_bounded(source, MAX_SKSL_SOURCE_LEN)
            .map_err(RuntimeEffectError::ParseError)?;
        let mut parser = Parser::new(&preprocessed);
        let mut program = parser
            .parse_program()
            .map_err(RuntimeEffectError::ParseError)?;

        // Validate entry point
        validate_entry_point(&program, kind)?;

        // Uniform and child declarations the software interpreter cannot
        // honour are rejected up front rather than misread at run time.
        for uniform in &program.uniforms {
            check_uniform_decl(uniform)?;
        }

        // Semantic validation: type checking, scope resolution, etc. It
        // also rewrites the integer literals SkSL coerces to `float` into
        // float literals, so everything downstream (interpreter, code
        // generators) works on an explicitly typed program.
        crate::sksl_validate::elaborate_program(&mut program)
            .map_err(|e| RuntimeEffectError::ValidationFailed(e.to_string()))?;

        // Top-level constants are evaluated once, here, in declaration
        // order (each may use the ones before it).
        let mut constants = Interp::new();
        for global in &program.globals {
            let value = constants.eval_constant(&global.init).ok_or_else(|| {
                RuntimeEffectError::CompileError(format!(
                    "constant '{}' is too expensive to evaluate",
                    global.name
                ))
            })?;
            constants.uniforms.insert(global.name.clone(), value);
        }
        let globals = std::mem::take(&mut constants.uniforms);
        drop(constants);
        let function_index = program
            .functions
            .iter()
            .enumerate()
            .map(|(i, f)| (f.name.clone(), i))
            .collect();

        // Extract uniforms. Child declarations (`uniform shader`) are
        // children, not data uniforms — they are excluded from uniforms()
        // and do not occupy uniform bytes.
        //
        // Uniforms pack tightly with 4-byte granularity, matching
        // SkRuntimeEffectPriv::VarAsUniform (`uni.offset = *offset;
        // *offset += uni.sizeInBytes();`) — no 16-byte std140-style
        // alignment. Every uniform size is already a multiple of 4.
        let mut uniforms = Vec::new();
        let mut offset: usize = 0;
        let too_large = || {
            RuntimeEffectError::CompileError(format!(
                "uniform data exceeds the limit of {MAX_UNIFORM_BYTES} bytes"
            ))
        };

        for uniform in &program.uniforms {
            if matches!(uniform.ty, SkslType::Shader) {
                continue;
            }
            let ty = UniformType::from(&uniform.ty);
            let count = uniform.array_size.unwrap_or(1);
            let size = ty.size_bytes().checked_mul(count).ok_or_else(too_large)?;
            let end = offset.checked_add(size).ok_or_else(too_large)?;
            if end > MAX_UNIFORM_BYTES {
                return Err(too_large());
            }

            uniforms.push(Uniform {
                name: uniform.name.clone(),
                ty,
                offset,
                count,
            });

            offset = end;
        }

        // Extract children
        let mut children = Vec::new();
        for uniform in &program.uniforms {
            if matches!(uniform.ty, SkslType::Shader) {
                children.push(Child {
                    name: uniform.name.clone(),
                    ty: ChildType::Shader,
                    index: children.len(),
                });
            }
        }

        let child_index = children
            .iter()
            .map(|c: &Child| (c.name.clone(), c.index))
            .collect();

        Ok(Self {
            source: source.to_string(),
            program,
            uniforms,
            children,
            uniform_size: offset,
            kind,
            function_index,
            child_index,
            globals,
            glsl_cache: OnceLock::new(),
            glsl450_cache: OnceLock::new(),
            wgsl_cache: OnceLock::new(),
            msl_cache: OnceLock::new(),
            spv_cache: OnceLock::new(),
        })
    }

    /// Get the original `SkSL` source this effect was compiled from.
    #[must_use]
    pub fn source(&self) -> &str {
        &self.source
    }

    /// Get the uniforms.
    pub fn uniforms(&self) -> &[Uniform] {
        &self.uniforms
    }

    /// Get the children.
    pub fn children(&self) -> &[Child] {
        &self.children
    }

    /// Get the uniform data size in bytes.
    pub const fn uniform_size(&self) -> usize {
        self.uniform_size
    }

    /// Find a uniform by name.
    pub fn find_uniform(&self, name: &str) -> Option<&Uniform> {
        self.uniforms.iter().find(|u| u.name == name)
    }

    /// Find a child by name.
    pub fn find_child(&self, name: &str) -> Option<&Child> {
        self.children.iter().find(|c| c.name == name)
    }

    /// Compile to target language.
    ///
    /// # Errors
    ///
    /// Returns an error if lowering the effect to `target` fails (e.g. an
    /// unsupported construct, or a `naga`/SPIR-V backend failure for
    /// [`ShaderTarget::SpirV`]).
    pub fn compile_to(&self, target: ShaderTarget) -> Result<String, RuntimeEffectError> {
        match target {
            ShaderTarget::GlslEs300 | ShaderTarget::Glsl450 => {
                // One cache per GLSL flavour: the outputs differ.
                let es = target == ShaderTarget::GlslEs300;
                let cache = if es {
                    &self.glsl_cache
                } else {
                    &self.glsl450_cache
                };
                Ok(cache.get_or_init(|| self.to_glsl(es)).clone())
            }
            ShaderTarget::Wgsl => {
                if let Some(cached) = self.wgsl_cache.get() {
                    return Ok(cached.clone());
                }
                let output = self.to_wgsl();
                let _ = self.wgsl_cache.set(output.clone());
                Ok(output)
            }
            ShaderTarget::Msl => {
                if let Some(cached) = self.msl_cache.get() {
                    return Ok(cached.clone());
                }
                let output = self.to_msl();
                let _ = self.msl_cache.set(output.clone());
                Ok(output)
            }
            ShaderTarget::SpirV => {
                let words = self.compile_to_spirv()?;
                // Hex-encode the little-endian byte stream so SPIR-V
                // output fits the `Result<String, _>` API. Callers that
                // need the raw word array should use `compile_to_spirv`.
                let mut out = String::with_capacity(words.len() * 9);
                for (i, w) in words.iter().enumerate() {
                    if i > 0 && i % 8 == 0 {
                        out.push('\n');
                    } else if i > 0 {
                        out.push(' ');
                    }
                    let _ = write!(out, "{w:08x}");
                }
                Ok(out)
            }
        }
    }

    /// Compile to SPIR-V binary.
    ///
    /// Returns the native SPIR-V word array. The implementation lowers
    /// the effect to WGSL using the existing backend, then runs it
    /// through `naga` (parse -> validate -> SPIR-V emit).
    ///
    /// `naga` recurses far more per level of expression and statement
    /// nesting than this crate does, so it runs on a thread of its own with
    /// a stack sized for the deepest program the front end accepts
    /// ([`NAGA_STACK_BYTES`]); the caller's stack does not matter. On
    /// `wasm32`, where no thread can be started, programs nested deeper
    /// than a small bound are refused instead.
    ///
    /// # Errors
    ///
    /// Returns an error if the WGSL lowering, `naga` parse/validation, or
    /// SPIR-V emission step fails, if the compiler thread cannot be started
    /// or panics, or (on `wasm32`) if the program nests too deeply.
    pub fn compile_to_spirv(&self) -> Result<Vec<u32>, RuntimeEffectError> {
        if let Some(cached) = self.spv_cache.get() {
            return Ok(cached.clone());
        }

        // Build a WGSL module suitable for naga. Our regular WGSL output
        // lacks entry-point attributes (naga rejects modules without a
        // real vertex/fragment/compute entry point), so wrap the shader
        // body in a synthetic fragment wrapper that naga accepts.
        let wgsl = self.to_wgsl_for_naga();

        #[cfg(target_arch = "wasm32")]
        let words = wgsl_to_spirv_inline(&self.program, &wgsl)?;
        #[cfg(not(target_arch = "wasm32"))]
        let words = wgsl_to_spirv_on_own_stack(wgsl)?;

        let _ = self.spv_cache.set(words.clone());
        Ok(words)
    }

    /// Convert to GLSL.
    fn to_glsl(&self, es: bool) -> String {
        let mut output = String::new();

        // Version
        if es {
            output.push_str("#version 300 es\n");
            output.push_str("precision highp float;\n");
        } else {
            output.push_str("#version 450\n");
        }
        output.push('\n');

        // Uniforms
        for uniform in &self.uniforms {
            let _ = writeln!(
                output,
                "uniform {} {}{};",
                Self::type_to_glsl(uniform.ty),
                uniform.name,
                self.array_suffix(uniform)
            );
        }
        if !self.uniforms.is_empty() {
            output.push('\n');
        }

        // Top-level constants
        for global in &self.program.globals {
            let _ = writeln!(
                output,
                "const {} {} = {};",
                global.ty.glsl_name(),
                global.name,
                Self::expr_to_glsl(&global.init)
            );
        }
        if !self.program.globals.is_empty() {
            output.push('\n');
        }

        // Functions
        for func in &self.program.functions {
            output.push_str(&Self::function_to_glsl(func));
            output.push('\n');
        }

        output
    }

    /// `[N]` if `uniform` was declared as an array, empty otherwise.
    fn array_suffix(&self, uniform: &Uniform) -> String {
        if self.is_array_uniform(uniform) {
            format!("[{}]", uniform.count)
        } else {
            String::new()
        }
    }

    /// Whether `uniform` was declared with an array size (a one-element
    /// array and a plain uniform both have `count == 1`).
    fn is_array_uniform(&self, uniform: &Uniform) -> bool {
        self.program
            .uniforms
            .iter()
            .any(|u| u.name == uniform.name && u.array_size.is_some())
    }

    const fn type_to_glsl(ty: UniformType) -> &'static str {
        match ty {
            UniformType::Float => "float",
            UniformType::Float2 => "vec2",
            UniformType::Float3 => "vec3",
            UniformType::Float4 => "vec4",
            UniformType::Float2x2 => "mat2",
            UniformType::Float3x3 => "mat3",
            UniformType::Float4x4 => "mat4",
            UniformType::Int => "int",
            UniformType::Int2 => "ivec2",
            UniformType::Int3 => "ivec3",
            UniformType::Int4 => "ivec4",
        }
    }

    fn function_to_glsl(func: &FnDecl) -> String {
        let mut output = String::new();

        // Return type and name
        output.push_str(func.return_type.glsl_name());
        output.push(' ');
        output.push_str(&func.name);
        output.push('(');

        // Parameters
        for (i, param) in func.params.iter().enumerate() {
            if i > 0 {
                output.push_str(", ");
            }
            output.push_str(param.ty.glsl_name());
            output.push(' ');
            output.push_str(&param.name);
        }

        output.push_str(") ");
        output.push_str(&Self::stmt_to_glsl(&func.body, 0));

        output
    }

    fn stmt_to_glsl(stmt: &Stmt, indent: usize) -> String {
        let ind = "    ".repeat(indent);
        match stmt {
            Stmt::Expr(expr) => format!("{}{};\n", ind, Self::expr_to_glsl(expr)),
            Stmt::VarDecl { ty, name, init } => init.as_ref().map_or_else(
                || format!("{}{} {};\n", ind, ty.glsl_name(), name),
                |init| {
                    format!(
                        "{}{} {} = {};\n",
                        ind,
                        ty.glsl_name(),
                        name,
                        Self::expr_to_glsl(init)
                    )
                },
            ),
            Stmt::Decls(decls) => {
                let (ty, declarators) =
                    Self::declarators(decls, SkslType::glsl_name, Self::expr_to_glsl);
                format!("{ind}{ty} {declarators};\n")
            }
            Stmt::Block(stmts) => {
                let mut output = format!("{ind}{{\n");
                for s in stmts {
                    output.push_str(&Self::stmt_to_glsl(s, indent + 1));
                }
                let _ = writeln!(output, "{ind}}}");
                output
            }
            Stmt::If {
                cond,
                then_branch,
                else_branch,
            } => {
                let mut output = format!("{}if ({}) ", ind, Self::expr_to_glsl(cond));
                output.push_str(&Self::stmt_to_glsl(then_branch, indent));
                if let Some(else_b) = else_branch {
                    let _ = write!(output, "{ind}else ");
                    output.push_str(&Self::stmt_to_glsl(else_b, indent));
                }
                output
            }
            Stmt::For {
                init,
                cond,
                update,
                body,
            } => {
                let mut output = format!("{ind}for (");
                if let Some(init) = init {
                    let init_str = Self::stmt_to_glsl(init, 0);
                    output.push_str(init_str.trim());
                } else {
                    output.push(';');
                }
                output.push(' ');
                if let Some(cond) = cond {
                    output.push_str(&Self::expr_to_glsl(cond));
                }
                output.push_str("; ");
                if let Some(update) = update {
                    output.push_str(&Self::expr_to_glsl(update));
                }
                output.push_str(") ");
                output.push_str(&Self::stmt_to_glsl(body, indent));
                output
            }
            Stmt::While { cond, body } => {
                let mut output = format!("{}while ({}) ", ind, Self::expr_to_glsl(cond));
                output.push_str(&Self::stmt_to_glsl(body, indent));
                output
            }
            Stmt::DoWhile { body, cond } => {
                let mut output = format!("{ind}do ");
                output.push_str(&Self::stmt_to_glsl(body, indent));
                let _ = writeln!(output, " while ({});", Self::expr_to_glsl(cond));
                output
            }
            Stmt::Return(expr) => expr.as_ref().map_or_else(
                || format!("{ind}return;\n"),
                |expr| format!("{}return {};\n", ind, Self::expr_to_glsl(expr)),
            ),
            Stmt::Break => format!("{ind}break;\n"),
            Stmt::Continue => format!("{ind}continue;\n"),
            Stmt::Discard => format!("{ind}discard;\n"),
        }
    }

    /// The shared type name and the `a = x, b` declarator list of a
    /// declaration group, for the C-like targets (`T a = x, b;`).
    fn declarators(
        decls: &[Stmt],
        type_name: fn(&SkslType) -> &'static str,
        expr: fn(&Expr) -> String,
    ) -> (&'static str, String) {
        let mut ty_name = "";
        let mut parts = Vec::with_capacity(decls.len());
        for decl in decls {
            if let Stmt::VarDecl { ty, name, init } = decl {
                ty_name = type_name(ty);
                parts.push(
                    init.as_ref()
                        .map_or_else(|| name.clone(), |init| format!("{name} = {}", expr(init))),
                );
            }
        }
        (ty_name, parts.join(", "))
    }

    fn expr_to_glsl(expr: &Expr) -> String {
        match expr {
            Expr::IntLit(n) => n.to_string(),
            Expr::FloatLit(n) => {
                if n.fract() == 0.0 {
                    format!("{n}.0")
                } else {
                    format!("{n}")
                }
            }
            Expr::BoolLit(b) => b.to_string(),
            Expr::Var(name) => name.clone(),
            Expr::Binary { left, op, right } => {
                format!(
                    "({} {} {})",
                    Self::expr_to_glsl(left),
                    op.glsl_str(),
                    Self::expr_to_glsl(right)
                )
            }
            Expr::Unary { op, expr } => {
                format!("({}{})", op.glsl_str(), Self::expr_to_glsl(expr))
            }
            Expr::Call { name, args } => {
                let args_str: Vec<String> = args.iter().map(Self::expr_to_glsl).collect();
                format!("{}({})", name, args_str.join(", "))
            }
            Expr::MethodCall {
                receiver,
                method,
                args,
            } => {
                // Child eval: emitted as a helper-call naming convention
                // (`<child>_eval(...)`); GPU backends bind child shaders as
                // functions/samplers under this name.
                let args_str: Vec<String> = args.iter().map(Self::expr_to_glsl).collect();
                format!(
                    "{}_{}({})",
                    Self::expr_to_glsl(receiver),
                    method,
                    args_str.join(", ")
                )
            }
            Expr::Constructor { ty, args } => {
                let args_str: Vec<String> = args.iter().map(Self::expr_to_glsl).collect();
                format!("{}({})", ty.glsl_name(), args_str.join(", "))
            }
            Expr::Field { expr, field } => {
                format!("{}.{}", Self::expr_to_glsl(expr), field)
            }
            Expr::Index { expr, index } => {
                format!(
                    "{}[{}]",
                    Self::expr_to_glsl(expr),
                    Self::expr_to_glsl(index)
                )
            }
            Expr::Ternary {
                cond,
                then_expr,
                else_expr,
            } => {
                format!(
                    "({} ? {} : {})",
                    Self::expr_to_glsl(cond),
                    Self::expr_to_glsl(then_expr),
                    Self::expr_to_glsl(else_expr)
                )
            }
            Expr::Assign { target, value } => {
                format!(
                    "({} = {})",
                    Self::expr_to_glsl(target),
                    Self::expr_to_glsl(value)
                )
            }
            Expr::CompoundAssign { target, op, value } => {
                format!(
                    "({} {}= {})",
                    Self::expr_to_glsl(target),
                    op.glsl_str(),
                    Self::expr_to_glsl(value)
                )
            }
            Expr::PostIncDec { expr, inc } => {
                format!(
                    "{}{}",
                    Self::expr_to_glsl(expr),
                    if *inc { "++" } else { "--" }
                )
            }
            Expr::PreIncDec { expr, inc } => {
                format!(
                    "{}{}",
                    if *inc { "++" } else { "--" },
                    Self::expr_to_glsl(expr)
                )
            }
        }
    }

    /// Convert to WGSL.
    fn to_wgsl(&self) -> String {
        let mut output = String::new();

        // Uniforms as struct
        if !self.uniforms.is_empty() {
            output.push_str("struct Uniforms {\n");
            for uniform in &self.uniforms {
                let _ = writeln!(
                    output,
                    "    {}: {},",
                    uniform.name,
                    self.wgsl_uniform_type(uniform)
                );
            }
            output.push_str("};\n\n");
            output.push_str("@group(0) @binding(0) var<uniform> uniforms: Uniforms;\n\n");
        }

        output.push_str(&self.globals_to_wgsl());

        // Functions
        for func in &self.program.functions {
            output.push_str(&Self::function_to_wgsl(func));
            output.push('\n');
        }

        output
    }

    /// The top-level constants as WGSL module constants.
    fn globals_to_wgsl(&self) -> String {
        let mut output = String::new();
        for global in &self.program.globals {
            let _ = writeln!(
                output,
                "const {}: {} = {};",
                global.name,
                global.ty.wgsl_name(),
                Self::expr_to_wgsl(&global.init)
            );
        }
        if !self.program.globals.is_empty() {
            output.push('\n');
        }
        output
    }

    /// WGSL type of a uniform, wrapping array uniforms in `array<T, N>`.
    fn wgsl_uniform_type(&self, uniform: &Uniform) -> String {
        let element = Self::type_to_wgsl(uniform.ty);
        if self.is_array_uniform(uniform) {
            format!("array<{element}, {}>", uniform.count)
        } else {
            element.to_string()
        }
    }

    const fn type_to_wgsl(ty: UniformType) -> &'static str {
        match ty {
            UniformType::Float => "f32",
            UniformType::Float2 => "vec2<f32>",
            UniformType::Float3 => "vec3<f32>",
            UniformType::Float4 => "vec4<f32>",
            UniformType::Float2x2 => "mat2x2<f32>",
            UniformType::Float3x3 => "mat3x3<f32>",
            UniformType::Float4x4 => "mat4x4<f32>",
            UniformType::Int => "i32",
            UniformType::Int2 => "vec2<i32>",
            UniformType::Int3 => "vec3<i32>",
            UniformType::Int4 => "vec4<i32>",
        }
    }

    /// Convert to WGSL that naga can parse and validate.
    ///
    /// Differs from `to_wgsl` in two ways:
    /// 1. `f16` is rewritten to `f32` so we don't need the `f16` WGSL
    ///    extension (naga supports it but not all targets do; SPIR-V
    ///    without Float16 capability would otherwise fail).
    /// 2. A synthetic `@fragment` entry point is appended so naga's
    ///    validator has something to anchor the module on. The real
    ///    `main` function is preserved and called from the wrapper.
    /// 3. Child-shader uniforms (`texture_2d` bindings) are skipped from
    ///    the uniform struct — they require separate texture/sampler
    ///    bindings that the WGSL backend does not currently emit.
    fn to_wgsl_for_naga(&self) -> String {
        let mut output = String::new();

        // Non-child uniforms only. Child samplers need separate binding
        // slots (texture_2d + sampler) which the current backend does
        // not emit, so if the shader references them SPIR-V generation
        // will fail during naga parse with a clear error.
        let scalar_uniforms: Vec<&Uniform> = self
            .uniforms
            .iter()
            .filter(|u| !self.children.iter().any(|c| c.name == u.name))
            .collect();

        if !scalar_uniforms.is_empty() {
            output.push_str("struct Uniforms {\n");
            for uniform in &scalar_uniforms {
                let _ = writeln!(
                    output,
                    "    {}: {},",
                    uniform.name,
                    self.wgsl_uniform_type(uniform)
                );
            }
            output.push_str("}\n\n");
            output.push_str("@group(0) @binding(0) var<uniform> uniforms: Uniforms;\n\n");
        }

        // Uniform binding prelude injected at the top of every
        // function body: `let <name> = uniforms.<name>;`. The SkSL ->
        // WGSL backend emits uniform references as bare identifiers
        // (e.g. `scale` rather than `uniforms.scale`), so these
        // `let` bindings make the references resolve when naga
        // validates the module.
        let mut uniform_binds = String::new();
        for u in &scalar_uniforms {
            let _ = writeln!(uniform_binds, "    let {} = uniforms.{};", u.name, u.name);
        }

        output.push_str(&rewrite_f16_to_f32(&self.globals_to_wgsl()));

        // Emit user functions with f16 rewritten to f32 and the
        // uniform-binding prelude injected after the opening brace.
        for func in &self.program.functions {
            let func_wgsl = Self::function_to_wgsl(func);
            let rewritten = rewrite_f16_to_f32(&func_wgsl);
            if uniform_binds.is_empty() {
                output.push_str(&rewritten);
            } else {
                // Insert the prelude right after the first `{\n` so
                // every function sees the uniform values in scope.
                if let Some(brace) = rewritten.find("{\n") {
                    let split = brace + 2;
                    output.push_str(&rewritten[..split]);
                    output.push_str(&uniform_binds);
                    output.push_str(&rewritten[split..]);
                } else {
                    output.push_str(&rewritten);
                }
            }
            output.push('\n');
        }

        // Synthesize a fragment entry point. The signature is:
        //   @fragment fn _naga_main(@location(0) pos: vec2<f32>) -> @location(0) vec4<f32>
        // This is enough for naga to validate and emit SPIR-V for a
        // shader effect. Color filters / blenders don't map cleanly
        // to a fragment stage, but naga just needs a valid entry
        // point that references `main` for the rest of the module to
        // validate.
        if let Some(main) = self.program.functions.iter().find(|f| f.name == "main") {
            output.push_str("@fragment\n");
            output.push_str(
                "fn _naga_main(@location(0) _pos: vec2<f32>) -> @location(0) vec4<f32> {\n",
            );
            // Call main with arguments matching its signature.
            let call_args: Vec<String> = main
                .params
                .iter()
                .map(|p| match p.ty {
                    SkslType::Vec2 | SkslType::Half2 => "_pos".to_string(),
                    SkslType::Vec4 | SkslType::Half4 => "vec4<f32>(0.0, 0.0, 0.0, 1.0)".to_string(),
                    SkslType::Int => "0".to_string(),
                    SkslType::Bool => "false".to_string(),
                    _ => "0.0".to_string(),
                })
                .collect();
            // `main` returns vec4<f32> for shaders (validated at
            // parse time). Promote half4 returns to vec4<f32> via an
            // explicit constructor if needed.
            let returns_half = matches!(main.return_type, SkslType::Half4);
            if returns_half {
                let _ = writeln!(
                    output,
                    "    return vec4<f32>(main({}));",
                    call_args.join(", ")
                );
            } else {
                let _ = writeln!(output, "    return main({});", call_args.join(", "));
            }
            output.push_str("}\n");
        }

        output
    }

    fn function_to_wgsl(func: &FnDecl) -> String {
        let mut output = String::new();

        output.push_str("fn ");
        output.push_str(&func.name);
        output.push('(');

        for (i, param) in func.params.iter().enumerate() {
            if i > 0 {
                output.push_str(", ");
            }
            output.push_str(&param.name);
            output.push_str(": ");
            output.push_str(param.ty.wgsl_name());
        }

        output.push_str(") -> ");
        output.push_str(func.return_type.wgsl_name());
        output.push_str(" {\n");

        // Body (simplified)
        if let Stmt::Block(stmts) = &func.body {
            for stmt in stmts {
                output.push_str(&Self::stmt_to_wgsl(stmt, 1));
            }
        }

        output.push_str("}\n");
        output
    }

    #[allow(
        clippy::too_many_lines,
        reason = "one match arm per Stmt variant, mirroring stmt_to_glsl/stmt_to_msl; splitting would obscure that pairing"
    )]
    fn stmt_to_wgsl(stmt: &Stmt, indent: usize) -> String {
        let ind = "    ".repeat(indent);
        match stmt {
            Stmt::Expr(expr) => format!("{}{};\n", ind, Self::expr_stmt_to_wgsl(expr)),
            Stmt::VarDecl { ty, name, init } => init.as_ref().map_or_else(
                || format!("{}var {}: {};\n", ind, name, ty.wgsl_name()),
                |init| {
                    format!(
                        "{}var {}: {} = {};\n",
                        ind,
                        name,
                        ty.wgsl_name(),
                        Self::expr_to_wgsl(init)
                    )
                },
            ),
            // WGSL declares one variable per statement.
            Stmt::Decls(decls) => decls
                .iter()
                .map(|decl| Self::stmt_to_wgsl(decl, indent))
                .collect(),
            Stmt::Block(stmts) => {
                let mut output = format!("{ind}{{\n");
                for s in stmts {
                    output.push_str(&Self::stmt_to_wgsl(s, indent + 1));
                }
                let _ = writeln!(output, "{ind}}}");
                output
            }
            Stmt::If {
                cond,
                then_branch,
                else_branch,
            } => {
                let mut output = format!("{}if ({}) ", ind, Self::expr_to_wgsl(cond));
                output.push_str(&Self::stmt_to_wgsl(then_branch, indent));
                if let Some(else_b) = else_branch {
                    let _ = write!(output, "{ind}else ");
                    output.push_str(&Self::stmt_to_wgsl(else_b, indent));
                }
                output
            }
            Stmt::For {
                init,
                cond,
                update,
                body,
            } => {
                // A `for` header holds a single declaration in WGSL, so a
                // declaration group moves into a block around the loop.
                let hoisted = match init.as_deref() {
                    Some(Stmt::Decls(decls)) => Some(decls),
                    _ => None,
                };
                let depth = if hoisted.is_some() {
                    indent + 1
                } else {
                    indent
                };
                let inner = "    ".repeat(depth);
                let mut output = String::new();
                if let Some(decls) = hoisted {
                    let _ = writeln!(output, "{ind}{{");
                    for decl in decls {
                        output.push_str(&Self::stmt_to_wgsl(decl, depth));
                    }
                }
                let _ = write!(output, "{inner}for (");
                match init {
                    Some(init) if hoisted.is_none() => {
                        let init_str = Self::stmt_to_wgsl(init, 0);
                        output.push_str(init_str.trim());
                    }
                    _ => output.push(';'),
                }
                output.push(' ');
                if let Some(cond) = cond {
                    output.push_str(&Self::expr_to_wgsl(cond));
                }
                output.push_str("; ");
                if let Some(update) = update {
                    output.push_str(&Self::expr_stmt_to_wgsl(update));
                }
                output.push_str(") ");
                output.push_str(&Self::stmt_to_wgsl(body, depth));
                if hoisted.is_some() {
                    let _ = writeln!(output, "{ind}}}");
                }
                output
            }
            Stmt::While { cond, body } => {
                let mut output = format!("{ind}loop {{\n");
                let _ = writeln!(
                    output,
                    "{}    if (!{}) {{ break; }}",
                    ind,
                    Self::expr_to_wgsl(cond)
                );
                if let Stmt::Block(stmts) = body.as_ref() {
                    for s in stmts {
                        output.push_str(&Self::stmt_to_wgsl(s, indent + 1));
                    }
                } else {
                    output.push_str(&Self::stmt_to_wgsl(body, indent + 1));
                }
                let _ = writeln!(output, "{ind}}}");
                output
            }
            Stmt::DoWhile { body, cond } => {
                let mut output = format!("{ind}loop {{\n");
                if let Stmt::Block(stmts) = body.as_ref() {
                    for s in stmts {
                        output.push_str(&Self::stmt_to_wgsl(s, indent + 1));
                    }
                } else {
                    output.push_str(&Self::stmt_to_wgsl(body, indent + 1));
                }
                let _ = writeln!(
                    output,
                    "{}    if (!{}) {{ break; }}",
                    ind,
                    Self::expr_to_wgsl(cond)
                );
                let _ = writeln!(output, "{ind}}}");
                output
            }
            Stmt::Return(expr) => expr.as_ref().map_or_else(
                || format!("{ind}return;\n"),
                |expr| format!("{}return {};\n", ind, Self::expr_to_wgsl(expr)),
            ),
            Stmt::Break => format!("{ind}break;\n"),
            Stmt::Continue => format!("{ind}continue;\n"),
            Stmt::Discard => format!("{ind}discard;\n"),
        }
    }

    /// Emit an expression in statement position. WGSL has assignment,
    /// compound-assignment and increment *statements* but no such
    /// expressions, so these must not be wrapped in parentheses the way
    /// [`Self::expr_to_wgsl`] wraps them for GLSL-style nesting.
    fn expr_stmt_to_wgsl(expr: &Expr) -> String {
        match expr {
            Expr::Assign { target, value } => {
                format!(
                    "{} = {}",
                    Self::expr_to_wgsl(target),
                    Self::expr_to_wgsl(value)
                )
            }
            Expr::CompoundAssign { target, op, value } => {
                format!(
                    "{} {}= {}",
                    Self::expr_to_wgsl(target),
                    op.glsl_str(),
                    Self::expr_to_wgsl(value)
                )
            }
            Expr::PostIncDec { expr, inc } | Expr::PreIncDec { expr, inc } => {
                format!(
                    "{}{}",
                    Self::expr_to_wgsl(expr),
                    if *inc { "++" } else { "--" }
                )
            }
            other => Self::expr_to_wgsl(other),
        }
    }

    fn expr_to_wgsl(expr: &Expr) -> String {
        match expr {
            Expr::IntLit(n) => format!("{n}i"),
            Expr::FloatLit(n) => {
                if n.fract() == 0.0 {
                    format!("{n}.0")
                } else {
                    format!("{n}")
                }
            }
            Expr::BoolLit(b) => b.to_string(),
            Expr::Var(name) => name.clone(),
            Expr::Binary { left, op, right } => {
                format!(
                    "({} {} {})",
                    Self::expr_to_wgsl(left),
                    op.glsl_str(),
                    Self::expr_to_wgsl(right)
                )
            }
            Expr::Unary { op, expr } => {
                format!("({}{})", op.glsl_str(), Self::expr_to_wgsl(expr))
            }
            Expr::Call { name, args } => {
                let args_str: Vec<String> = args.iter().map(Self::expr_to_wgsl).collect();
                format!("{}({})", name, args_str.join(", "))
            }
            Expr::MethodCall {
                receiver,
                method,
                args,
            } => {
                // Child eval helper-call naming convention (see GLSL emitter).
                let args_str: Vec<String> = args.iter().map(Self::expr_to_wgsl).collect();
                format!(
                    "{}_{}({})",
                    Self::expr_to_wgsl(receiver),
                    method,
                    args_str.join(", ")
                )
            }
            Expr::Constructor { ty, args } => {
                let args_str: Vec<String> = args.iter().map(Self::expr_to_wgsl).collect();
                format!("{}({})", ty.wgsl_name(), args_str.join(", "))
            }
            Expr::Field { expr, field } => {
                format!("{}.{}", Self::expr_to_wgsl(expr), field)
            }
            Expr::Index { expr, index } => {
                format!(
                    "{}[{}]",
                    Self::expr_to_wgsl(expr),
                    Self::expr_to_wgsl(index)
                )
            }
            Expr::Ternary {
                cond,
                then_expr,
                else_expr,
            } => {
                format!(
                    "select({}, {}, {})",
                    Self::expr_to_wgsl(else_expr),
                    Self::expr_to_wgsl(then_expr),
                    Self::expr_to_wgsl(cond)
                )
            }
            Expr::Assign { target, value } => {
                format!(
                    "({} = {})",
                    Self::expr_to_wgsl(target),
                    Self::expr_to_wgsl(value)
                )
            }
            Expr::CompoundAssign { target, op, value } => {
                format!(
                    "({} {}= {})",
                    Self::expr_to_wgsl(target),
                    op.glsl_str(),
                    Self::expr_to_wgsl(value)
                )
            }
            Expr::PostIncDec { expr, inc } => {
                format!(
                    "{}{}",
                    Self::expr_to_wgsl(expr),
                    if *inc { "++" } else { "--" }
                )
            }
            Expr::PreIncDec { expr, inc } => {
                format!(
                    "{}{}",
                    if *inc { "++" } else { "--" },
                    Self::expr_to_wgsl(expr)
                )
            }
        }
    }

    /// Convert to MSL.
    fn to_msl(&self) -> String {
        let mut output = String::new();

        output.push_str("#include <metal_stdlib>\n");
        output.push_str("using namespace metal;\n\n");

        // Uniforms as struct
        if !self.uniforms.is_empty() {
            output.push_str("struct Uniforms {\n");
            for uniform in &self.uniforms {
                let _ = writeln!(
                    output,
                    "    {} {}{};",
                    Self::type_to_msl(uniform.ty),
                    uniform.name,
                    self.array_suffix(uniform)
                );
            }
            output.push_str("};\n\n");
        }

        // Top-level constants (program scope: `constant` address space)
        for global in &self.program.globals {
            let _ = writeln!(
                output,
                "constant {} {} = {};",
                Self::sksl_type_to_msl(&global.ty),
                global.name,
                Self::expr_to_msl(&global.init)
            );
        }
        if !self.program.globals.is_empty() {
            output.push('\n');
        }

        // Functions
        for func in &self.program.functions {
            output.push_str(&Self::function_to_msl(func));
            output.push('\n');
        }

        output
    }

    const fn type_to_msl(ty: UniformType) -> &'static str {
        match ty {
            UniformType::Float => "float",
            UniformType::Float2 => "float2",
            UniformType::Float3 => "float3",
            UniformType::Float4 => "float4",
            UniformType::Float2x2 => "float2x2",
            UniformType::Float3x3 => "float3x3",
            UniformType::Float4x4 => "float4x4",
            UniformType::Int => "int",
            UniformType::Int2 => "int2",
            UniformType::Int3 => "int3",
            UniformType::Int4 => "int4",
        }
    }

    fn function_to_msl(func: &FnDecl) -> String {
        let mut output = String::new();

        // Use Metal types
        let ret_type = Self::sksl_type_to_msl(&func.return_type);

        output.push_str(ret_type);
        output.push(' ');
        output.push_str(&func.name);
        output.push('(');

        for (i, param) in func.params.iter().enumerate() {
            if i > 0 {
                output.push_str(", ");
            }
            output.push_str(Self::sksl_type_to_msl(&param.ty));
            output.push(' ');
            output.push_str(&param.name);
        }

        output.push_str(") ");
        output.push_str(&Self::stmt_to_msl(&func.body, 0));

        output
    }

    const fn sksl_type_to_msl(ty: &SkslType) -> &'static str {
        match ty {
            SkslType::Vec3 | SkslType::Half3 => "float3",
            SkslType::Vec2 | SkslType::Half2 => "float2",
            SkslType::Float | SkslType::Half => "float",
            SkslType::Int => "int",
            SkslType::Bool => "bool",
            SkslType::Mat2 => "float2x2",
            SkslType::Mat3 => "float3x3",
            SkslType::Mat4 => "float4x4",
            SkslType::Void => "void",
            // Vec4/Half4 and any other/future type default to float4.
            _ => "float4",
        }
    }

    fn stmt_to_msl(stmt: &Stmt, indent: usize) -> String {
        let ind = "    ".repeat(indent);
        match stmt {
            Stmt::Expr(expr) => format!("{}{};\n", ind, Self::expr_to_msl(expr)),
            Stmt::VarDecl { ty, name, init } => init.as_ref().map_or_else(
                || format!("{}{} {};\n", ind, Self::sksl_type_to_msl(ty), name),
                |init| {
                    format!(
                        "{}{} {} = {};\n",
                        ind,
                        Self::sksl_type_to_msl(ty),
                        name,
                        Self::expr_to_msl(init)
                    )
                },
            ),
            Stmt::Decls(decls) => {
                let (ty, declarators) =
                    Self::declarators(decls, Self::sksl_type_to_msl, Self::expr_to_msl);
                format!("{ind}{ty} {declarators};\n")
            }
            Stmt::Block(stmts) => {
                let mut output = format!("{ind}{{\n");
                for s in stmts {
                    output.push_str(&Self::stmt_to_msl(s, indent + 1));
                }
                let _ = writeln!(output, "{ind}}}");
                output
            }
            Stmt::If {
                cond,
                then_branch,
                else_branch,
            } => {
                let mut output = format!("{}if ({}) ", ind, Self::expr_to_msl(cond));
                output.push_str(&Self::stmt_to_msl(then_branch, indent));
                if let Some(else_b) = else_branch {
                    let _ = write!(output, "{ind}else ");
                    output.push_str(&Self::stmt_to_msl(else_b, indent));
                }
                output
            }
            Stmt::For {
                init,
                cond,
                update,
                body,
            } => {
                let mut output = format!("{ind}for (");
                if let Some(init) = init {
                    let init_str = Self::stmt_to_msl(init, 0);
                    output.push_str(init_str.trim());
                } else {
                    output.push(';');
                }
                output.push(' ');
                if let Some(cond) = cond {
                    output.push_str(&Self::expr_to_msl(cond));
                }
                output.push_str("; ");
                if let Some(update) = update {
                    output.push_str(&Self::expr_to_msl(update));
                }
                output.push_str(") ");
                output.push_str(&Self::stmt_to_msl(body, indent));
                output
            }
            Stmt::While { cond, body } => {
                let mut output = format!("{}while ({}) ", ind, Self::expr_to_msl(cond));
                output.push_str(&Self::stmt_to_msl(body, indent));
                output
            }
            Stmt::DoWhile { body, cond } => {
                let mut output = format!("{ind}do ");
                output.push_str(&Self::stmt_to_msl(body, indent));
                let _ = writeln!(output, " while ({});", Self::expr_to_msl(cond));
                output
            }
            Stmt::Return(expr) => expr.as_ref().map_or_else(
                || format!("{ind}return;\n"),
                |expr| format!("{}return {};\n", ind, Self::expr_to_msl(expr)),
            ),
            Stmt::Break => format!("{ind}break;\n"),
            Stmt::Continue => format!("{ind}continue;\n"),
            Stmt::Discard => format!("{ind}discard_fragment();\n"),
        }
    }

    fn expr_to_msl(expr: &Expr) -> String {
        match expr {
            Expr::IntLit(n) => n.to_string(),
            Expr::FloatLit(n) => {
                if n.fract() == 0.0 {
                    format!("{n}.0")
                } else {
                    format!("{n}")
                }
            }
            Expr::BoolLit(b) => b.to_string(),
            Expr::Var(name) => name.clone(),
            Expr::Binary { left, op, right } => {
                format!(
                    "({} {} {})",
                    Self::expr_to_msl(left),
                    op.glsl_str(),
                    Self::expr_to_msl(right)
                )
            }
            Expr::Unary { op, expr } => {
                format!("({}{})", op.glsl_str(), Self::expr_to_msl(expr))
            }
            Expr::Call { name, args } => {
                let args_str: Vec<String> = args.iter().map(Self::expr_to_msl).collect();
                format!("{}({})", name, args_str.join(", "))
            }
            Expr::MethodCall {
                receiver,
                method,
                args,
            } => {
                // Child eval helper-call naming convention (see GLSL emitter).
                let args_str: Vec<String> = args.iter().map(Self::expr_to_msl).collect();
                format!(
                    "{}_{}({})",
                    Self::expr_to_msl(receiver),
                    method,
                    args_str.join(", ")
                )
            }
            Expr::Constructor { ty, args } => {
                let args_str: Vec<String> = args.iter().map(Self::expr_to_msl).collect();
                format!("{}({})", Self::sksl_type_to_msl(ty), args_str.join(", "))
            }
            Expr::Field { expr, field } => {
                format!("{}.{}", Self::expr_to_msl(expr), field)
            }
            Expr::Index { expr, index } => {
                format!("{}[{}]", Self::expr_to_msl(expr), Self::expr_to_msl(index))
            }
            Expr::Ternary {
                cond,
                then_expr,
                else_expr,
            } => {
                format!(
                    "({} ? {} : {})",
                    Self::expr_to_msl(cond),
                    Self::expr_to_msl(then_expr),
                    Self::expr_to_msl(else_expr)
                )
            }
            Expr::Assign { target, value } => {
                format!(
                    "({} = {})",
                    Self::expr_to_msl(target),
                    Self::expr_to_msl(value)
                )
            }
            Expr::CompoundAssign { target, op, value } => {
                format!(
                    "({} {}= {})",
                    Self::expr_to_msl(target),
                    op.glsl_str(),
                    Self::expr_to_msl(value)
                )
            }
            Expr::PostIncDec { expr, inc } => {
                format!(
                    "{}{}",
                    Self::expr_to_msl(expr),
                    if *inc { "++" } else { "--" }
                )
            }
            Expr::PreIncDec { expr, inc } => {
                format!(
                    "{}{}",
                    if *inc { "++" } else { "--" },
                    Self::expr_to_msl(expr)
                )
            }
        }
    }

    /// Decode a single uniform from the raw byte buffer into an interpreter
    /// Value. Used by the software fallback when running shaders without a
    /// GPU backend. Panics on malformed buffers are impossible — bounds are
    /// checked via `get` reads.
    fn decode_uniform(uniform: &Uniform, data: &[u8], is_array: bool) -> SkslValue {
        if !is_array {
            return Self::decode_uniform_element(uniform.ty, uniform.offset, data);
        }
        // Array elements are packed back to back, `size_bytes()` apart.
        let stride = uniform.ty.size_bytes();
        let elements = (0..uniform.count)
            .map(|i| Self::decode_uniform_element(uniform.ty, uniform.offset + i * stride, data))
            .collect();
        SkslValue::Array(elements)
    }

    /// Decode one element of type `ty` at byte offset `o`. Bytes beyond
    /// the end of `data` read as zero.
    fn decode_uniform_element(ty: UniformType, o: usize, data: &[u8]) -> SkslValue {
        let read_scalar = |off: usize| -> f32 {
            if off + 4 <= data.len() {
                f32::from_le_bytes([data[off], data[off + 1], data[off + 2], data[off + 3]])
            } else {
                0.0
            }
        };
        let read_int = |off: usize| -> i32 {
            if off + 4 <= data.len() {
                i32::from_le_bytes([data[off], data[off + 1], data[off + 2], data[off + 3]])
            } else {
                0
            }
        };
        match ty {
            UniformType::Float => SkslValue::Float(read_scalar(o)),
            UniformType::Float2 => SkslValue::Vec2([read_scalar(o), read_scalar(o + 4)]),
            UniformType::Float3 => {
                SkslValue::Vec3([read_scalar(o), read_scalar(o + 4), read_scalar(o + 8)])
            }
            UniformType::Float4 => SkslValue::Vec4([
                read_scalar(o),
                read_scalar(o + 4),
                read_scalar(o + 8),
                read_scalar(o + 12),
            ]),
            UniformType::Float2x2 => {
                let mut m = [0.0f32; 4];
                for (i, slot) in m.iter_mut().enumerate() {
                    *slot = read_scalar(o + i * 4);
                }
                SkslValue::Mat2(m)
            }
            UniformType::Float3x3 => {
                let mut m = [0.0f32; 9];
                for (i, slot) in m.iter_mut().enumerate() {
                    *slot = read_scalar(o + i * 4);
                }
                SkslValue::Mat3(m)
            }
            UniformType::Float4x4 => {
                let mut m = [0.0f32; 16];
                for (i, slot) in m.iter_mut().enumerate() {
                    *slot = read_scalar(o + i * 4);
                }
                SkslValue::Mat4(m)
            }
            UniformType::Int => SkslValue::Int(read_int(o)),
            UniformType::Int2 => {
                // No vec2<i32> in the interpreter — fall back to float vec.
                SkslValue::Vec2([
                    scalar_from_i32(read_int(o)),
                    scalar_from_i32(read_int(o + 4)),
                ])
            }
            UniformType::Int3 => SkslValue::Vec3([
                scalar_from_i32(read_int(o)),
                scalar_from_i32(read_int(o + 4)),
                scalar_from_i32(read_int(o + 8)),
            ]),
            UniformType::Int4 => SkslValue::Vec4([
                scalar_from_i32(read_int(o)),
                scalar_from_i32(read_int(o + 4)),
                scalar_from_i32(read_int(o + 8)),
                scalar_from_i32(read_int(o + 12)),
            ]),
        }
    }

    /// Decode every data uniform of this effect from `uniform_data`, by
    /// name. Shaders and color filters do this once and keep the result.
    fn decode_uniforms(&self, uniform_data: &UniformData) -> HashMap<String, SkslValue> {
        self.uniforms
            .iter()
            .map(|u| {
                let value = Self::decode_uniform(u, uniform_data.data(), self.is_array_uniform(u));
                (u.name.clone(), value)
            })
            .collect()
    }

    /// An interpreter for one evaluation of this effect. It borrows the
    /// effect's function table and constants, the decoded `uniforms` and
    /// the bound `children`; nothing is rebuilt per evaluation.
    fn interp<'a>(
        &'a self,
        uniforms: &'a HashMap<String, SkslValue>,
        children: &'a [Arc<dyn Shader>],
    ) -> Interp<'a> {
        Interp::with_shared(SharedEnv {
            functions: &self.function_index,
            decls: &self.program.functions,
            uniforms,
            globals: &self.globals,
            children,
            children_by_name: &self.child_index,
        })
    }

    /// Create a `RuntimeShader` from this effect.
    ///
    /// # Errors
    ///
    /// Returns an error if `children` does not have exactly as many
    /// entries as the effect declares child shaders/color-filters.
    pub fn make_shader(
        self: &Arc<Self>,
        uniforms: &UniformData,
        children: &[Arc<dyn Shader>],
    ) -> Result<RuntimeShader, RuntimeEffectError> {
        if self.kind != EffectKind::Shader {
            return Err(RuntimeEffectError::InvalidEntryPoint {
                expected: "a shader effect (make_for_shader): main(vec2) -> vec4".into(),
            });
        }
        if children.len() != self.children.len() {
            return Err(RuntimeEffectError::InvalidChildCount {
                expected: self.children.len(),
                got: children.len(),
            });
        }

        Ok(RuntimeShader {
            effect: Arc::clone(self),
            uniforms: uniforms.clone(),
            children: children.to_vec(),
            decoded: OnceLock::new(),
        })
    }

    /// Create a `RuntimeColorFilter` from this effect.
    ///
    /// # Errors
    ///
    /// Returns an error if the effect was not compiled with
    /// [`Self::make_for_color_filter`], or if it declares child shaders
    /// (bind those with [`Self::make_color_filter_with_children`]).
    pub fn make_color_filter(
        self: &Arc<Self>,
        uniforms: &UniformData,
    ) -> Result<RuntimeColorFilter, RuntimeEffectError> {
        self.make_color_filter_with_children(uniforms, &[])
    }

    /// Create a `RuntimeColorFilter` from this effect, binding its child
    /// shaders.
    ///
    /// # Errors
    ///
    /// Returns an error if the effect was not compiled with
    /// [`Self::make_for_color_filter`], or if `children` does not have
    /// exactly as many entries as the effect declares child shaders.
    pub fn make_color_filter_with_children(
        self: &Arc<Self>,
        uniforms: &UniformData,
        children: &[Arc<dyn Shader>],
    ) -> Result<RuntimeColorFilter, RuntimeEffectError> {
        if self.kind != EffectKind::ColorFilter {
            return Err(RuntimeEffectError::InvalidEntryPoint {
                expected: "a color filter effect (make_for_color_filter): main(vec4) -> vec4"
                    .into(),
            });
        }
        if children.len() != self.children.len() {
            return Err(RuntimeEffectError::InvalidChildCount {
                expected: self.children.len(),
                got: children.len(),
            });
        }
        Ok(RuntimeColorFilter {
            effect: Arc::clone(self),
            uniforms: uniforms.clone(),
            children: children.to_vec(),
            decoded: OnceLock::new(),
        })
    }
}

/// Stack size of the thread `naga` runs on (see
/// [`RuntimeEffect::compile_to_spirv`]).
///
/// Measured in unoptimised builds, where frames are largest: the deepest
/// programs the front end accepts (a prefix or operator chain or an
/// `else if` chain at `MAX_AST_HEIGHT`) overflow a 1 MiB stack inside
/// `naga` and fit in 1.5 MiB. This is several times that; the pages are
/// only committed as they are touched.
#[cfg(not(target_arch = "wasm32"))]
pub const NAGA_STACK_BYTES: usize = 8 * 1024 * 1024;

/// Tallest program handed to `naga` on the caller's own stack.
///
/// Used on targets without threads. In unoptimised builds a 1 MiB stack
/// holds an `else if` chain of 40 arms and a prefix chain of 60 and
/// overflows at 60 and 75; this leaves about half of such a stack unused.
#[cfg(any(test, target_arch = "wasm32"))]
pub const NAGA_INLINE_MAX_HEIGHT: usize = 24;

/// [`wgsl_to_spirv`] on the caller's stack, for targets where no thread can
/// be started: refuses a `program` taller than [`NAGA_INLINE_MAX_HEIGHT`]
/// instead of risking the stack.
#[cfg(any(test, target_arch = "wasm32"))]
fn wgsl_to_spirv_inline(program: &SkslProgram, wgsl: &str) -> Result<Vec<u32>, RuntimeEffectError> {
    let height = crate::sksl_validate::program_height(program);
    if height > NAGA_INLINE_MAX_HEIGHT {
        return Err(RuntimeEffectError::CompileError(format!(
            "the program nests {height} levels deep; SPIR-V generation on this \
             target supports at most {NAGA_INLINE_MAX_HEIGHT}"
        )));
    }
    wgsl_to_spirv(wgsl)
}

/// Lower `wgsl` to SPIR-V words with `naga` (parse, validate, emit).
fn wgsl_to_spirv(wgsl: &str) -> Result<Vec<u32>, RuntimeEffectError> {
    let module = naga::front::wgsl::parse_str(wgsl).map_err(|e| {
        RuntimeEffectError::CompileError(format!(
            "naga WGSL parse failed: {}\n---\n{}",
            e.message(),
            wgsl
        ))
    })?;

    let mut validator = naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::all(),
    );
    let info = validator
        .validate(&module)
        .map_err(|e| RuntimeEffectError::CompileError(format!("naga validation failed: {e}")))?;

    let options = naga::back::spv::Options::default();
    naga::back::spv::write_vec(&module, &info, &options, None)
        .map_err(|e| RuntimeEffectError::CompileError(format!("naga SPIR-V emit: {e}")))
}

/// [`wgsl_to_spirv`] on a dedicated thread with [`NAGA_STACK_BYTES`] of
/// stack, so that it cannot overflow the caller's.
#[cfg(not(target_arch = "wasm32"))]
fn wgsl_to_spirv_on_own_stack(wgsl: String) -> Result<Vec<u32>, RuntimeEffectError> {
    let worker = std::thread::Builder::new()
        .name("skia-rs-spirv".into())
        .stack_size(NAGA_STACK_BYTES)
        .spawn(move || wgsl_to_spirv(&wgsl))
        .map_err(|e| {
            RuntimeEffectError::CompileError(format!(
                "cannot start the SPIR-V compiler thread: {e}"
            ))
        })?;
    worker.join().unwrap_or_else(|_| {
        Err(RuntimeEffectError::CompileError(
            "the SPIR-V compiler panicked".into(),
        ))
    })
}

/// Check that a `uniform` declaration is one the runtime can honour.
///
/// Data uniforms must be `float`/`half`/`int` scalars, float vectors or
/// matrices (optionally arrays of at least one element); children must be
/// `shader`s. Everything else parses but could only be misread at run
/// time, so it is rejected here.
fn check_uniform_decl(uniform: &UniformDecl) -> Result<(), RuntimeEffectError> {
    let unsupported = |what: &str| {
        Err(RuntimeEffectError::CompileError(format!(
            "uniform '{}': {what}",
            uniform.name
        )))
    };
    match uniform.ty {
        SkslType::Shader => {
            if uniform.array_size.is_some() {
                return unsupported("arrays of children are not supported");
            }
            Ok(())
        }
        SkslType::ColorFilter | SkslType::Blender => {
            unsupported("colorFilter and blender children are not supported")
        }
        SkslType::Float
        | SkslType::Half
        | SkslType::Int
        | SkslType::Vec2
        | SkslType::Vec3
        | SkslType::Vec4
        | SkslType::Half2
        | SkslType::Half3
        | SkslType::Half4
        | SkslType::Mat2
        | SkslType::Mat3
        | SkslType::Mat4 => {
            if uniform.array_size == Some(0) {
                return unsupported("array size must be at least 1");
            }
            Ok(())
        }
        _ => unsupported(&format!(
            "type {} is not supported as a uniform",
            uniform.ty
        )),
    }
}

/// Effect kind.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum EffectKind {
    Shader,
    ColorFilter,
    Blender,
}

/// Validate the entry point for the given effect kind.
/// Rewrite `f16` type tokens to `f32` in a WGSL source string.
///
/// The WGSL backend emits `f16` for `SkSL` `half` types (the WGSL
/// extension name is `f16`). naga + SPIR-V targets that don't enable
/// the `Float16` capability can't lower those, so for the SPIR-V path
/// we downgrade the precision to f32. This is a lossy transform but
/// avoids requiring an extension that Vulkan implementations may not
/// expose. Matches whole-token `f16` occurrences only.
fn rewrite_f16_to_f32(src: &str) -> String {
    let mut out = String::with_capacity(src.len());
    let bytes = src.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i..].starts_with(b"f16") {
            // Check that this is a standalone token (not part of a
            // longer identifier like `f16foo`).
            let prev_ok = i == 0 || !is_ident_byte(bytes[i - 1]);
            let next_ok = i + 3 >= bytes.len() || !is_ident_byte(bytes[i + 3]);
            if prev_ok && next_ok {
                out.push_str("f32");
                i += 3;
                continue;
            }
        }
        out.push(bytes[i] as char);
        i += 1;
    }
    out
}

const fn is_ident_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_'
}

fn validate_entry_point(program: &SkslProgram, kind: EffectKind) -> Result<(), RuntimeEffectError> {
    let main = program
        .functions
        .iter()
        .find(|f| f.name == "main")
        .ok_or(RuntimeEffectError::MissingMain)?;

    // The entry point's parameters are inputs supplied by the caller. An
    // `out` parameter would start zeroed (silently discarding the sample
    // coordinate or input color) and neither `out` nor `inout` has anywhere
    // to be written back to, so both are rejected, as in SkSL.
    if main.params.iter().any(|p| {
        matches!(
            p.qualifier,
            crate::sksl::ParamQualifier::Out | crate::sksl::ParamQualifier::InOut
        )
    }) {
        return Err(RuntimeEffectError::InvalidEntryPoint {
            expected: "main parameters without 'out' or 'inout' qualifiers".into(),
        });
    }

    match kind {
        EffectKind::Shader => {
            // Expect main(vec2) -> vec4 or main(half2) -> half4
            if main.params.len() != 1 {
                return Err(RuntimeEffectError::InvalidEntryPoint {
                    expected: "main(vec2) -> vec4".into(),
                });
            }
            // Check param is vec2 or half2
            let param_ok = matches!(&main.params[0].ty, SkslType::Vec2 | SkslType::Half2);
            if !param_ok {
                return Err(RuntimeEffectError::InvalidEntryPoint {
                    expected: "main(vec2) -> vec4".into(),
                });
            }
            // Check return is vec4 or half4
            let return_ok = matches!(&main.return_type, SkslType::Vec4 | SkslType::Half4);
            if !return_ok {
                return Err(RuntimeEffectError::InvalidEntryPoint {
                    expected: "main(vec2) -> vec4".into(),
                });
            }
        }
        EffectKind::ColorFilter => {
            // Expect main(vec4) -> vec4 or main(half4) -> half4
            if main.params.len() != 1 {
                return Err(RuntimeEffectError::InvalidEntryPoint {
                    expected: "main(vec4) -> vec4".into(),
                });
            }
            // Check param is vec4 or half4
            let param_ok = matches!(&main.params[0].ty, SkslType::Vec4 | SkslType::Half4);
            if !param_ok {
                return Err(RuntimeEffectError::InvalidEntryPoint {
                    expected: "main(vec4) -> vec4".into(),
                });
            }
            // Check return is vec4 or half4
            let return_ok = matches!(&main.return_type, SkslType::Vec4 | SkslType::Half4);
            if !return_ok {
                return Err(RuntimeEffectError::InvalidEntryPoint {
                    expected: "main(vec4) -> vec4".into(),
                });
            }
        }
        EffectKind::Blender => {
            // Expect main(vec4, vec4) -> vec4 or main(half4, half4) -> half4
            if main.params.len() != 2 {
                return Err(RuntimeEffectError::InvalidEntryPoint {
                    expected: "main(vec4, vec4) -> vec4".into(),
                });
            }
            // Check both params are vec4 or half4
            let param0_ok = matches!(&main.params[0].ty, SkslType::Vec4 | SkslType::Half4);
            let param1_ok = matches!(&main.params[1].ty, SkslType::Vec4 | SkslType::Half4);
            if !param0_ok || !param1_ok {
                return Err(RuntimeEffectError::InvalidEntryPoint {
                    expected: "main(vec4, vec4) -> vec4".into(),
                });
            }
            // Check return is vec4 or half4
            let return_ok = matches!(&main.return_type, SkslType::Vec4 | SkslType::Half4);
            if !return_ok {
                return Err(RuntimeEffectError::InvalidEntryPoint {
                    expected: "main(vec4, vec4) -> vec4".into(),
                });
            }
        }
    }

    Ok(())
}

/// Uniform data builder.
#[derive(Debug, Clone, Default)]
pub struct UniformData {
    data: Vec<u8>,
}

impl UniformData {
    /// Create new uniform data with specified size.
    #[must_use]
    pub fn new(size: usize) -> Self {
        Self {
            data: vec![0u8; size],
        }
    }

    /// Create from a runtime effect.
    pub fn from_effect(effect: &RuntimeEffect) -> Self {
        Self::new(effect.uniform_size())
    }

    /// Set a float uniform.
    pub fn set_float(&mut self, offset: usize, value: f32) {
        if let Some(slot) = self.slot_mut(offset) {
            slot.copy_from_slice(&value.to_le_bytes());
        }
    }

    /// The 4-byte slot at `offset`, or `None` if it is out of range
    /// (including offsets so large that `offset + 4` would overflow).
    fn slot_mut(&mut self, offset: usize) -> Option<&mut [u8]> {
        let end = offset.checked_add(4)?;
        self.data.get_mut(offset..end)
    }

    /// Set a vec2 uniform.
    pub fn set_float2(&mut self, offset: usize, x: f32, y: f32) {
        self.set_float(offset, x);
        self.set_float(offset.saturating_add(4), y);
    }

    /// Set a vec3 uniform.
    pub fn set_float3(&mut self, offset: usize, x: f32, y: f32, z: f32) {
        self.set_float(offset, x);
        self.set_float(offset.saturating_add(4), y);
        self.set_float(offset.saturating_add(8), z);
    }

    /// Set a vec4 uniform.
    pub fn set_float4(&mut self, offset: usize, x: f32, y: f32, z: f32, w: f32) {
        self.set_float(offset, x);
        self.set_float(offset.saturating_add(4), y);
        self.set_float(offset.saturating_add(8), z);
        self.set_float(offset.saturating_add(12), w);
    }

    /// Set a color uniform.
    pub fn set_color(&mut self, offset: usize, color: Color4f) {
        self.set_float4(offset, color.r, color.g, color.b, color.a);
    }

    /// Set an int uniform.
    pub fn set_int(&mut self, offset: usize, value: i32) {
        if let Some(slot) = self.slot_mut(offset) {
            slot.copy_from_slice(&value.to_le_bytes());
        }
    }

    /// Get a float uniform.
    #[must_use]
    pub fn get_float(&self, offset: usize) -> f32 {
        offset
            .checked_add(4)
            .and_then(|end| self.data.get(offset..end))
            .and_then(|slot| <[u8; 4]>::try_from(slot).ok())
            .map_or(0.0, f32::from_le_bytes)
    }

    /// Get the raw data.
    #[must_use]
    pub fn data(&self) -> &[u8] {
        &self.data
    }
}

/// A runtime shader created from a `RuntimeEffect`.
#[derive(Debug, Clone)]
pub struct RuntimeShader {
    effect: Arc<RuntimeEffect>,
    uniforms: UniformData,
    children: Vec<Arc<dyn Shader>>,
    /// The uniform values decoded from `uniforms`, on first use. The
    /// uniform data cannot change after construction.
    decoded: OnceLock<HashMap<String, SkslValue>>,
}

impl RuntimeShader {
    /// Get the effect.
    #[must_use]
    pub fn effect(&self) -> &RuntimeEffect {
        &self.effect
    }

    /// Get the uniforms.
    #[must_use]
    pub const fn uniforms(&self) -> &UniformData {
        &self.uniforms
    }

    /// Get the children.
    #[must_use]
    pub fn children(&self) -> &[Arc<dyn Shader>] {
        &self.children
    }
}

impl Shader for RuntimeShader {
    fn local_matrix(&self) -> Option<&Matrix> {
        None
    }

    fn is_opaque(&self) -> bool {
        false
    }

    fn shader_kind(&self) -> ShaderKind {
        ShaderKind::Color // Closest match for runtime shader
    }

    fn as_any(&self) -> Option<&dyn std::any::Any> {
        Some(self)
    }

    fn sample(&self, x: Scalar, y: Scalar) -> Color4f {
        // Software fallback: run the SkSL interpreter on the parsed program.
        // Runtime shaders follow the convention `half4 main(float2 coord)`,
        // so we dispatch `main` with a Vec2 coordinate and read back a Vec4.
        //
        // Per the Shader::sample contract the returned color is treated as
        // premultiplied: SkSL shader output feeds the raster pipeline
        // directly, whose colors are premul (matching upstream semantics).
        let uniforms = self
            .decoded
            .get_or_init(|| self.effect.decode_uniforms(&self.uniforms));
        let mut interp = self.effect.interp(uniforms, &self.children);
        let coord = SkslValue::Vec2([x, y]);
        let result = interp.run_function("main", vec![coord]);
        let rgba = result.as_vec4();
        Color4f::new(rgba[0], rgba[1], rgba[2], rgba[3])
    }
}

/// A runtime color filter created from a `RuntimeEffect`.
#[derive(Debug, Clone)]
pub struct RuntimeColorFilter {
    effect: Arc<RuntimeEffect>,
    uniforms: UniformData,
    children: Vec<Arc<dyn Shader>>,
    /// The uniform values decoded from `uniforms`, on first use. The
    /// uniform data cannot change after construction.
    decoded: OnceLock<HashMap<String, SkslValue>>,
}

impl RuntimeColorFilter {
    /// Get the effect.
    #[must_use]
    pub fn effect(&self) -> &RuntimeEffect {
        &self.effect
    }

    /// Get the uniforms.
    #[must_use]
    pub const fn uniforms(&self) -> &UniformData {
        &self.uniforms
    }

    /// Filter a color.
    #[must_use]
    pub fn filter_color(&self, color: Color4f) -> Color4f {
        // Software fallback: run the SkSL interpreter on the parsed program.
        // Runtime color filters follow `half4 main(half4 color)`; we pass the
        // input color as a Vec4 and read the returned Vec4.
        let uniforms = self
            .decoded
            .get_or_init(|| self.effect.decode_uniforms(&self.uniforms));
        let mut interp = self.effect.interp(uniforms, &self.children);
        let c = SkslValue::Vec4([color.r, color.g, color.b, color.a]);
        let result = interp.run_function("main", vec![c]);
        let rgba = result.as_vec4();
        Color4f::new(rgba[0], rgba[1], rgba[2], rgba[3])
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const SIMPLE_SHADER: &str = r"
        uniform float time;
        uniform vec2 resolution;

        vec4 main(vec2 fragCoord) {
            vec2 uv = fragCoord / resolution;
            return vec4(uv.x, uv.y, sin(time), 1.0);
        }
    ";

    #[test]
    fn test_make_effect() {
        let effect = RuntimeEffect::make_for_shader(SIMPLE_SHADER).unwrap();

        assert_eq!(effect.uniforms().len(), 2);
        assert!(effect.find_uniform("time").is_some());
        assert!(effect.find_uniform("resolution").is_some());
    }

    #[test]
    fn test_uniforms_pack_tightly_no_16_byte_alignment() {
        // SkRuntimeEffect.cpp packs uniforms back to back:
        //   uni.offset = *offset; *offset += uni.sizeInBytes();
        // A float followed by a vec4 sits at offsets 0 and 4 (not 16),
        // total size 20.
        let src = r"
            uniform float a;
            uniform vec4 b;
            vec4 main(vec2 coord) { return b * a; }
        ";
        let effect = RuntimeEffect::make_for_shader(src).unwrap();
        let a = effect.find_uniform("a").unwrap();
        let b = effect.find_uniform("b").unwrap();
        assert_eq!(a.offset, 0);
        assert_eq!(b.offset, 4, "vec4 must pack tightly after float");
        assert_eq!(effect.uniform_size(), 20);
    }

    #[test]
    fn test_uniform_mat3_packs_tightly() {
        // mat3 is 36 bytes; a following float sits at offset 40 (4 + 36).
        let src = r"
            uniform float a;
            uniform mat3 m;
            uniform float c;
            vec4 main(vec2 coord) { return vec4(a + c); }
        ";
        let effect = RuntimeEffect::make_for_shader(src).unwrap();
        assert_eq!(effect.find_uniform("m").unwrap().offset, 4);
        assert_eq!(effect.find_uniform("c").unwrap().offset, 40);
        assert_eq!(effect.uniform_size(), 44);
    }

    #[test]
    fn test_child_shaders_are_not_uniforms() {
        // `uniform shader s;` declares a child, not a data uniform: it must
        // not appear in uniforms() nor contribute to uniform_size().
        let src = r"
            uniform shader child;
            uniform float x;
            vec4 main(vec2 coord) { return vec4(x); }
        ";
        let effect = RuntimeEffect::make_for_shader(src).unwrap();
        assert_eq!(effect.uniforms().len(), 1, "only x is a data uniform");
        assert!(effect.find_uniform("child").is_none());
        assert_eq!(effect.find_uniform("x").unwrap().offset, 0);
        assert_eq!(effect.uniform_size(), 4);
        assert_eq!(effect.children().len(), 1);
        assert_eq!(effect.children()[0].name, "child");
    }

    #[test]
    fn test_child_shader_eval_samples_child() {
        // Method-style `child.eval(coord)` must parse and sample the bound
        // child shader in the software interpreter.
        let src = r"
            uniform shader child;
            half4 main(float2 coord) {
                half4 c = child.eval(coord);
                return c * 0.5;
            }
        ";
        let effect = Arc::new(RuntimeEffect::make_for_shader(src).unwrap());
        let uniforms = UniformData::from_effect(&effect);
        let child: Arc<dyn Shader> = Arc::new(crate::shader::ColorShader::new(Color4f::new(
            1.0, 0.5, 0.0, 1.0,
        )));
        let shader = effect.make_shader(&uniforms, &[child]).unwrap();
        let c = shader.sample(3.0, 4.0);
        assert!((c.r - 0.5).abs() < 1e-4, "child red halved, got {}", c.r);
        assert!((c.g - 0.25).abs() < 1e-4, "child green halved, got {}", c.g);
        assert!((c.a - 0.5).abs() < 1e-4, "child alpha halved, got {}", c.a);
    }

    #[test]
    fn test_child_shader_eval_uses_coords() {
        // The child must be sampled at the coordinates passed to eval().
        let src = r"
            uniform shader child;
            half4 main(float2 coord) {
                return child.eval(coord * 2.0);
            }
        ";
        let effect = Arc::new(RuntimeEffect::make_for_shader(src).unwrap());
        let uniforms = UniformData::from_effect(&effect);
        // Opaque linear gradient black -> white over x in [0, 10].
        let child: Arc<dyn Shader> = Arc::new(crate::shader::LinearGradient::new(
            skia_rs_core::Point::new(0.0, 0.0),
            skia_rs_core::Point::new(10.0, 0.0),
            vec![
                Color4f::new(0.0, 0.0, 0.0, 1.0),
                Color4f::new(1.0, 1.0, 1.0, 1.0),
            ],
            None,
            crate::shader::TileMode::Clamp,
        ));
        let shader = effect.make_shader(&uniforms, &[child]).unwrap();
        // sample at x=2.5 -> child sampled at x=5 -> t=0.5.
        let c = shader.sample(2.5, 0.0);
        assert!(
            (c.r - 0.5).abs() < 1e-3,
            "child sampled at doubled coord, got {}",
            c.r
        );
    }

    #[test]
    fn test_uniform_data() {
        let effect = RuntimeEffect::make_for_shader(SIMPLE_SHADER).unwrap();
        let mut data = UniformData::from_effect(&effect);

        let time_uniform = effect.find_uniform("time").unwrap();
        data.set_float(time_uniform.offset, 1.5);
        assert!((data.get_float(time_uniform.offset) - 1.5).abs() < 0.001);
    }

    #[test]
    fn test_compile_glsl() {
        let effect = RuntimeEffect::make_for_shader(SIMPLE_SHADER).unwrap();
        let glsl = effect.compile_to(ShaderTarget::GlslEs300).unwrap();

        assert!(glsl.contains("#version 300 es"));
        assert!(glsl.contains("uniform float time"));
        assert!(glsl.contains("uniform vec2 resolution"));
    }

    #[test]
    fn test_compile_wgsl() {
        let effect = RuntimeEffect::make_for_shader(SIMPLE_SHADER).unwrap();
        let wgsl = effect.compile_to(ShaderTarget::Wgsl).unwrap();

        assert!(wgsl.contains("struct Uniforms"));
        assert!(wgsl.contains("time: f32"));
    }

    #[test]
    fn test_compile_msl() {
        let effect = RuntimeEffect::make_for_shader(SIMPLE_SHADER).unwrap();
        let msl = effect.compile_to(ShaderTarget::Msl).unwrap();

        assert!(msl.contains("#include <metal_stdlib>"));
        assert!(msl.contains("struct Uniforms"));
    }

    #[test]
    fn test_make_shader() {
        let effect = Arc::new(RuntimeEffect::make_for_shader(SIMPLE_SHADER).unwrap());
        let mut data = UniformData::from_effect(&effect);

        data.set_float(0, 1.0);
        data.set_float2(4, 800.0, 600.0);

        let shader = effect.make_shader(&data, &[]).unwrap();
        assert_eq!(shader.effect().uniforms().len(), 2);
    }

    #[test]
    fn test_wgsl_if_statement() {
        let src = r"
            vec4 main(vec2 fragCoord) {
                float result = 0.0;
                if (fragCoord.x > 0.5) {
                    result = 1.0;
                } else {
                    result = 0.5;
                }
                return vec4(result, 0.0, 0.0, 1.0);
            }
        ";
        let effect = RuntimeEffect::make_for_shader(src).unwrap();
        let wgsl = effect.compile_to(ShaderTarget::Wgsl).unwrap();

        assert!(wgsl.contains("if ("), "WGSL should contain if statement");
        assert!(wgsl.contains("else"), "WGSL should contain else branch");
        assert!(
            !wgsl.contains("Unsupported"),
            "WGSL should not contain unsupported stubs: {wgsl}"
        );
    }

    #[test]
    fn test_wgsl_for_loop() {
        let src = r"
            vec4 main(vec2 fragCoord) {
                float sum = 0.0;
                for (int i = 0; i < 4; i = i + 1) {
                    sum = sum + 1.0;
                }
                return vec4(sum, 0.0, 0.0, 1.0);
            }
        ";
        let effect = RuntimeEffect::make_for_shader(src).unwrap();
        let wgsl = effect.compile_to(ShaderTarget::Wgsl).unwrap();

        assert!(wgsl.contains("for ("), "WGSL should contain for loop");
        assert!(
            !wgsl.contains("Unsupported"),
            "WGSL for loop should compile: {wgsl}"
        );
    }

    #[test]
    fn test_wgsl_while_loop() {
        let src = r"
            vec4 main(vec2 fragCoord) {
                int i = 0;
                while (i < 3) {
                    i = i + 1;
                }
                return vec4(0.0, 0.0, 0.0, 1.0);
            }
        ";
        let effect = RuntimeEffect::make_for_shader(src).unwrap();
        let wgsl = effect.compile_to(ShaderTarget::Wgsl).unwrap();

        assert!(
            wgsl.contains("loop {"),
            "WGSL should translate while to loop"
        );
        assert!(wgsl.contains("break;"), "WGSL loop should contain break");
        assert!(
            !wgsl.contains("Unsupported"),
            "WGSL while should compile: {wgsl}"
        );
    }

    #[test]
    fn test_wgsl_ternary() {
        let src = r"
            vec4 main(vec2 fragCoord) {
                float x = fragCoord.x > 0.5 ? 1.0 : 0.0;
                return vec4(x, 0.0, 0.0, 1.0);
            }
        ";
        let effect = RuntimeEffect::make_for_shader(src).unwrap();
        let wgsl = effect.compile_to(ShaderTarget::Wgsl).unwrap();

        assert!(
            wgsl.contains("select("),
            "WGSL should translate ternary to select()"
        );
        assert!(!wgsl.contains('?'), "WGSL should not use ternary operator");
        assert!(
            !wgsl.contains("unsupported"),
            "WGSL ternary should compile: {wgsl}"
        );
    }

    #[test]
    fn test_msl_uses_float4() {
        let src = r"
            vec4 main(vec2 fragCoord) {
                return vec4(1.0, 0.0, 0.0, 1.0);
            }
        ";
        let effect = RuntimeEffect::make_for_shader(src).unwrap();
        let msl = effect.compile_to(ShaderTarget::Msl).unwrap();

        assert!(
            msl.contains("float4"),
            "MSL should use float4 instead of vec4: {msl}"
        );
        assert!(!msl.contains("vec4"), "MSL should not contain vec4: {msl}");
    }

    #[test]
    fn test_msl_if_statement() {
        let src = r"
            vec4 main(vec2 fragCoord) {
                if (fragCoord.x > 0.5) {
                    return vec4(1.0, 0.0, 0.0, 1.0);
                }
                return vec4(0.0, 0.0, 0.0, 1.0);
            }
        ";
        let effect = RuntimeEffect::make_for_shader(src).unwrap();
        let msl = effect.compile_to(ShaderTarget::Msl).unwrap();

        assert!(msl.contains("if ("), "MSL should contain if statement");
        assert!(
            msl.contains("return"),
            "MSL should contain return statements"
        );
    }

    #[test]
    fn test_msl_for_loop() {
        let src = r"
            vec4 main(vec2 fragCoord) {
                float sum = 0.0;
                for (int i = 0; i < 3; i = i + 1) {
                    sum = sum + 1.0;
                }
                return vec4(sum, 0.0, 0.0, 1.0);
            }
        ";
        let effect = RuntimeEffect::make_for_shader(src).unwrap();
        let msl = effect.compile_to(ShaderTarget::Msl).unwrap();

        assert!(msl.contains("for ("), "MSL should contain for loop");
        assert!(msl.contains("float4"), "MSL should use float4");
    }

    #[test]
    fn test_runtime_shader_returns_red() {
        // Ensures the software interpreter produces the shader's return
        // value instead of the old magenta placeholder.
        use crate::shader::Shader;
        let src = r"
            vec4 main(vec2 coord) {
                return vec4(1.0, 0.0, 0.0, 1.0);
            }
        ";
        let effect = Arc::new(RuntimeEffect::make_for_shader(src).unwrap());
        let data = UniformData::from_effect(&effect);
        let shader = effect.make_shader(&data, &[]).unwrap();
        let c = shader.sample(10.0, 20.0);
        assert!((c.r - 1.0).abs() < 1e-3, "r should be 1.0, got {}", c.r);
        assert!((c.g - 0.0).abs() < 1e-3, "g should be 0.0, got {}", c.g);
        assert!((c.b - 0.0).abs() < 1e-3, "b should be 0.0, got {}", c.b);
        assert!((c.a - 1.0).abs() < 1e-3, "a should be 1.0, got {}", c.a);
    }

    #[test]
    fn test_runtime_shader_uses_coord() {
        // The returned color should depend on the sampled coordinate.
        use crate::shader::Shader;
        let src = r"
            vec4 main(vec2 coord) {
                return vec4(coord.x, coord.y, 0.0, 1.0);
            }
        ";
        let effect = Arc::new(RuntimeEffect::make_for_shader(src).unwrap());
        let data = UniformData::from_effect(&effect);
        let shader = effect.make_shader(&data, &[]).unwrap();
        let c = shader.sample(0.25, 0.75);
        assert!((c.r - 0.25).abs() < 1e-3);
        assert!((c.g - 0.75).abs() < 1e-3);
    }

    #[test]
    fn test_runtime_shader_uses_uniform() {
        // Uniform values should feed into the shader through the interpreter.
        use crate::shader::Shader;
        let src = r"
            uniform float scale;
            vec4 main(vec2 coord) {
                return vec4(coord.x * scale, 0.0, 0.0, 1.0);
            }
        ";
        let effect = Arc::new(RuntimeEffect::make_for_shader(src).unwrap());
        let mut data = UniformData::from_effect(&effect);
        let u = effect.find_uniform("scale").unwrap();
        data.set_float(u.offset, 2.0);
        let shader = effect.make_shader(&data, &[]).unwrap();
        let c = shader.sample(0.5, 0.0);
        assert!(
            (c.r - 1.0).abs() < 1e-3,
            "expected scale * x = 1.0, got {}",
            c.r
        );
    }

    #[test]
    fn test_runtime_color_filter_inverts() {
        let src = r"
            vec4 main(vec4 color) {
                return vec4(1.0 - color.x, 1.0 - color.y, 1.0 - color.z, color.w);
            }
        ";
        let effect = Arc::new(RuntimeEffect::make_for_color_filter(src).unwrap());
        let data = UniformData::from_effect(&effect);
        let filter = effect.make_color_filter(&data).unwrap();
        let out = filter.filter_color(Color4f::new(0.2, 0.3, 0.4, 1.0));
        assert!((out.r - 0.8).abs() < 1e-3);
        assert!((out.g - 0.7).abs() < 1e-3);
        assert!((out.b - 0.6).abs() < 1e-3);
        assert!((out.a - 1.0).abs() < 1e-3);
    }

    #[test]
    fn test_msl_discard() {
        let src = r"
            vec4 main(vec2 fragCoord) {
                if (fragCoord.x < 0.0) {
                    discard;
                }
                return vec4(1.0, 0.0, 0.0, 1.0);
            }
        ";
        let effect = RuntimeEffect::make_for_shader(src).unwrap();
        let msl = effect.compile_to(ShaderTarget::Msl).unwrap();

        assert!(
            msl.contains("discard_fragment()"),
            "MSL should translate discard to discard_fragment(): {msl}"
        );
        assert!(
            !msl.contains("discard;"),
            "MSL should not use GLSL discard syntax"
        );
    }

    #[test]
    fn test_runtime_effect_caches_glsl() {
        let src = "half4 main(float2 p) { return half4(1.0, 0.0, 0.0, 1.0); }";
        let effect = RuntimeEffect::make_for_shader(src).unwrap();
        let a = effect.compile_to(ShaderTarget::GlslEs300).unwrap();
        let b = effect.compile_to(ShaderTarget::GlslEs300).unwrap();
        assert_eq!(a, b, "Cached GLSL should be identical");
    }

    #[test]
    fn test_runtime_effect_caches_wgsl() {
        let src = "half4 main(float2 p) { return half4(1.0, 0.0, 0.0, 1.0); }";
        let effect = RuntimeEffect::make_for_shader(src).unwrap();
        let a = effect.compile_to(ShaderTarget::Wgsl).unwrap();
        let b = effect.compile_to(ShaderTarget::Wgsl).unwrap();
        assert_eq!(a, b, "Cached WGSL should be identical");
    }

    #[test]
    fn test_runtime_effect_caches_msl() {
        let src = "half4 main(float2 p) { return half4(1.0, 0.0, 0.0, 1.0); }";
        let effect = RuntimeEffect::make_for_shader(src).unwrap();
        let a = effect.compile_to(ShaderTarget::Msl).unwrap();
        let b = effect.compile_to(ShaderTarget::Msl).unwrap();
        assert_eq!(a, b, "Cached MSL should be identical");
    }

    #[test]
    fn test_compile_to_spirv_produces_words() {
        let src = "vec4 main(vec2 p) { return vec4(1.0, 0.0, 0.0, 1.0); }";
        let effect = RuntimeEffect::make_for_shader(src).unwrap();
        let words = effect.compile_to_spirv().unwrap_or_else(|e| {
            panic!("SPIR-V compile failed: {e}");
        });
        assert!(!words.is_empty(), "SPIR-V output should not be empty");
        // SPIR-V magic number is 0x0723_0203 at index 0.
        assert_eq!(
            words[0], 0x0723_0203,
            "SPIR-V magic word missing (got {:#010x})",
            words[0]
        );
    }

    #[test]
    fn test_compile_to_spirv_via_target() {
        let src = "vec4 main(vec2 p) { return vec4(0.5, 0.5, 0.5, 1.0); }";
        let effect = RuntimeEffect::make_for_shader(src).unwrap();
        let hex = effect
            .compile_to(ShaderTarget::SpirV)
            .unwrap_or_else(|e| panic!("SpirV target compile failed: {e}"));
        // First word should be the SPIR-V magic number encoded as
        // little-endian hex.
        assert!(
            hex.starts_with("07230203"),
            "expected SPIR-V magic in hex output, got: {}",
            &hex[..32.min(hex.len())]
        );
    }

    #[test]
    fn test_runtime_effect_caches_spirv() {
        let src = "vec4 main(vec2 p) { return vec4(1.0, 0.0, 0.0, 1.0); }";
        let effect = RuntimeEffect::make_for_shader(src).unwrap();
        let a = effect.compile_to_spirv().unwrap();
        let b = effect.compile_to_spirv().unwrap();
        assert_eq!(a, b, "Cached SPIR-V should be identical");
    }

    #[test]
    fn test_compile_to_spirv_with_uniforms() {
        let src = r"
            uniform float scale;
            uniform vec2 offset;
            vec4 main(vec2 p) {
                return vec4((p + offset) * scale, 0.0, 1.0);
            }
        ";
        let effect = RuntimeEffect::make_for_shader(src).unwrap();
        let words = effect.compile_to_spirv().unwrap_or_else(|e| {
            panic!("SPIR-V compile with uniforms failed: {e}");
        });
        assert_eq!(words[0], 0x0723_0203);
    }

    #[test]
    fn test_runtime_effect_rejects_wrong_main_for_color_filter() {
        // main(vec2) but declared as ColorFilter (should want main(vec4))
        let src = "half4 main(float2 p) { return half4(0.0); }";
        let result = RuntimeEffect::make_for_color_filter(src);
        assert!(
            result.is_err(),
            "ColorFilter main with vec2 param should be rejected"
        );
    }

    #[test]
    fn test_runtime_effect_rejects_wrong_main_for_blender() {
        // main(vec2) but declared as Blender (should want main(vec4, vec4))
        let src = "half4 main(float2 p) { return half4(0.0); }";
        let result = RuntimeEffect::make_for_blender(src);
        assert!(
            result.is_err(),
            "Blender main with vec2 param should be rejected"
        );
    }

    #[test]
    fn test_runtime_effect_accepts_valid_shader() {
        let src = "half4 main(float2 p) { return half4(1.0, 0.0, 0.0, 1.0); }";
        let result = RuntimeEffect::make_for_shader(src);
        assert!(result.is_ok(), "Valid shader main should be accepted");
    }

    #[test]
    fn test_runtime_effect_accepts_valid_color_filter() {
        let src = "half4 main(half4 color) { return color * 0.5; }";
        let result = RuntimeEffect::make_for_color_filter(src);
        assert!(result.is_ok(), "Valid color filter main should be accepted");
    }

    #[test]
    fn test_runtime_effect_accepts_valid_blender() {
        let src = "half4 main(half4 src, half4 dst) { return src + dst; }";
        let result = RuntimeEffect::make_for_blender(src);
        assert!(result.is_ok(), "Valid blender main should be accepted");
    }

    #[test]
    fn test_validation_rejects_undeclared_variable() {
        let src = r"
            vec4 main(vec2 coord) {
                return vec4(undeclared, 0.0, 0.0, 1.0);
            }
        ";
        let result = RuntimeEffect::make_for_shader(src);
        assert!(
            matches!(result, Err(RuntimeEffectError::ValidationFailed(_))),
            "undeclared variable should surface as ValidationFailed, got {result:?}"
        );
    }

    #[test]
    fn test_validation_rejects_arity_mismatch() {
        let src = r"
            float square(float x) { return x * x; }
            vec4 main(vec2 coord) {
                return vec4(square(1.0, 2.0), 0.0, 0.0, 1.0);
            }
        ";
        let result = RuntimeEffect::make_for_shader(src);
        assert!(
            matches!(result, Err(RuntimeEffectError::ValidationFailed(_))),
            "arity mismatch should surface as ValidationFailed, got {result:?}"
        );
    }

    #[test]
    fn test_validation_rejects_type_mismatch_in_initializer() {
        let src = r"
            vec4 main(vec2 coord) {
                float x = vec2(1.0, 2.0);
                return vec4(x, 0.0, 0.0, 1.0);
            }
        ";
        let result = RuntimeEffect::make_for_shader(src);
        assert!(
            matches!(result, Err(RuntimeEffectError::ValidationFailed(_))),
            "type mismatch should surface as ValidationFailed, got {result:?}"
        );
    }

    #[test]
    fn test_parse_accepts_layout_qualifier() {
        let src = "layout(color) uniform half4 tint;\nhalf4 main(float2 p) { return tint; }";
        let result = RuntimeEffect::make_for_shader(src);
        assert!(
            result.is_ok(),
            "layout(color) should parse, got {:?}",
            result.err()
        );
    }

    #[test]
    fn test_glsl_output_syntactically_plausible() {
        let src = "half4 main(float2 p) { return half4(1.0, 0.0, 0.0, 1.0); }";
        let effect = RuntimeEffect::make_for_shader(src).unwrap();
        let glsl = effect.compile_to(ShaderTarget::GlslEs300).unwrap();
        // Basic syntax checks
        assert!(
            glsl.contains("void main") || glsl.contains("vec4 main"),
            "GLSL should contain a main function"
        );
        assert_eq!(
            glsl.matches('{').count(),
            glsl.matches('}').count(),
            "braces should balance"
        );
        assert_eq!(
            glsl.matches('(').count(),
            glsl.matches(')').count(),
            "parens should balance"
        );
    }

    #[test]
    fn test_wgsl_output_parses_via_naga() {
        // The naga-targeted WGSL for a shader that uses assignment, compound
        // assignment, increment, a loop and if/else must parse AND validate.
        // (WGSL has no assignment expressions, so `(s = 1.0);` is invalid.)
        let src = r"
            vec4 main(vec2 p) {
                float s = 0.0;
                for (int i = 0; i < 4; i++) {
                    s += 0.25;
                }
                if (p.x > 0.5) {
                    s = 1.0;
                } else {
                    s = 0.5;
                }
                return vec4(s, p.y, 0.0, 1.0);
            }
        ";
        let effect = RuntimeEffect::make_for_shader(src).unwrap();
        let wgsl = effect.to_wgsl_for_naga();
        let module = naga::front::wgsl::parse_str(&wgsl)
            .unwrap_or_else(|e| panic!("naga rejected WGSL: {}\n---\n{wgsl}", e.message()));
        naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::all(),
        )
        .validate(&module)
        .unwrap_or_else(|e| panic!("naga validation failed: {e}\n---\n{wgsl}"));
        assert!(!wgsl.contains("(s = "), "assignment must be a statement");
    }

    #[test]
    fn test_msl_uses_float4_not_vec4() {
        let src = "half4 main(float2 p) { return half4(1.0, 0.0, 0.0, 1.0); }";
        let effect = RuntimeEffect::make_for_shader(src).unwrap();
        let msl = effect.compile_to(ShaderTarget::Msl).unwrap();
        // MSL should use float4 (if half4 is in source, at least internal vec types should be float/half4)
        assert!(
            msl.contains("float4") || msl.contains("half4"),
            "MSL should use float4 or half4 syntax:\n{msl}"
        );
    }

    // --- Regression tests for the full-code-review findings ---

    fn shader_from(src: &str) -> RuntimeShader {
        let effect = Arc::new(RuntimeEffect::make_for_shader(src).unwrap());
        let data = UniformData::from_effect(&effect);
        effect.make_shader(&data, &[]).unwrap()
    }

    fn rgba(c: Color4f) -> [f32; 4] {
        [c.r, c.g, c.b, c.a]
    }

    #[test]
    fn test_macro_bombs_are_bounded() {
        use std::fmt::Write as _;

        // Macros that expand to (almost) nothing, multiplied 4^28 times.
        let mut silent = String::from("#define Z\n");
        for level in 0..28 {
            let below = if level == 0 {
                "Z".to_string()
            } else {
                format!("M{}", level - 1)
            };
            let _ = writeln!(silent, "#define M{level} {below} {below} {below} {below}");
        }
        silent.push_str("half4 main(float2 c) { M27 return half4(0.0); }");
        let start = std::time::Instant::now();
        assert!(matches!(
            RuntimeEffect::make_for_shader(&silent),
            Err(RuntimeEffectError::ParseError(_))
        ));
        assert!(start.elapsed() < std::time::Duration::from_secs(20));
        // A chain of macros longer than the expansion depth.
        let mut chain = String::from("#define N0 1.0\n");
        for level in 1..200 {
            let _ = writeln!(chain, "#define N{level} N{}", level - 1);
        }
        chain.push_str("half4 main(float2 c) { return half4(N199); }");
        assert!(matches!(
            RuntimeEffect::make_for_shader(&chain),
            Err(RuntimeEffectError::ParseError(m)) if m.contains("nests more than")
        ));
    }

    /// End-to-end (parse -> validate -> interpret) on hostile source: none
    /// of these may overflow the stack, hang or panic.
    #[test]
    fn test_hostile_sources_are_rejected_or_bounded() {
        // Deep nesting: rejected by the parser.
        for body in [
            format!("return {}", "(".repeat(50_000)),
            format!("return half4({}1.0);", "-".repeat(50_000)),
            format!("return half4(0.0{});", " + 1.0".repeat(20_000)),
            "{".repeat(50_000),
            format!("{} return half4(0.0);", "if (true) ".repeat(20_000)),
        ] {
            let src = format!("half4 main(float2 c) {{ {body} }}");
            assert!(
                matches!(
                    RuntimeEffect::make_for_shader(&src),
                    Err(RuntimeEffectError::ParseError(_))
                ),
                "deep nesting must be a parse error"
            );
        }

        // Oversized source.
        let big = format!(
            "half4 main(float2 c) {{ return half4(0.0); }} //{}",
            "x".repeat(MAX_SKSL_SOURCE_LEN)
        );
        assert!(matches!(
            RuntimeEffect::make_for_shader(&big),
            Err(RuntimeEffectError::ParseError(_))
        ));
        // Small source that the preprocessor would blow up quadratically.
        let bomb = format!(
            "#define A {}\nhalf4 main(float2 c) {{ {} return half4(0.0); }}",
            "a".repeat(8 * 1024),
            "A ".repeat(8 * 1024)
        );
        assert!(matches!(
            RuntimeEffect::make_for_shader(&bomb),
            Err(RuntimeEffectError::ParseError(m)) if m.contains("exceeds the limit")
        ));
        // Recursion: rejected by the validator (direct and mutual).
        for src in [
            "float f(float x) { return f(x); } \
             half4 main(float2 c) { return half4(f(1.0)); }",
            "float g(float x) { return h(x); } float h(float x) { return g(x); } \
             half4 main(float2 c) { return half4(g(1.0)); }",
        ] {
            let err = RuntimeEffect::make_for_shader(src).unwrap_err();
            assert!(
                matches!(&err, RuntimeEffectError::ValidationFailed(m) if m.contains("recursion")),
                "got {err:?}"
            );
        }

        // Nested loops: compiles, but one sample is bounded by the step
        // budget (10^12 iterations otherwise) and yields transparent black.
        let shader = shader_from(
            "half4 main(float2 c) { float s = 0.0; \
             for (int i = 0; i < 10000; i++) { for (int j = 0; j < 10000; j++) { \
             for (int k = 0; k < 10000; k++) { s += 1.0; } } } return half4(s); }",
        );
        let start = std::time::Instant::now();
        assert_eq!(rgba(shader.sample(0.0, 0.0)), [0.0; 4]);
        assert!(start.elapsed() < std::time::Duration::from_secs(60));

        // i32::MIN / -1 and % -1: used to panic in release builds too.
        let shader = shader_from(
            "half4 main(float2 c) { int a = (1 << 31) / -1; int b = (1 << 31) % -1; \
             return half4(float(a), float(b), 0.0, 1.0); }",
        );
        assert_eq!(
            rgba(shader.sample(0.0, 0.0)),
            [-2_147_483_648.0, 0.0, 0.0, 1.0]
        );
        // The same through untrusted uniform data.
        let effect = Arc::new(
            RuntimeEffect::make_for_shader(
                "uniform int a; uniform int b; \
                 half4 main(float2 c) { return half4(float(a / b), float(a % b), 0.0, 1.0); }",
            )
            .unwrap(),
        );
        let mut data = UniformData::from_effect(&effect);
        data.set_int(0, i32::MIN);
        data.set_int(4, -1);
        let shader = effect.make_shader(&data, &[]).unwrap();
        assert_eq!(
            rgba(shader.sample(0.0, 0.0)),
            [-2_147_483_648.0, 0.0, 0.0, 1.0]
        );
    }

    #[test]
    fn test_uninitialized_declaration_end_to_end() {
        // The common "declare, then fill" pattern used to return white.
        let shader = shader_from(
            "half4 main(float2 p) { half4 c; c.rgb = half3(1.0, 0.5, 0.25); c.a = 0.5; return c; }",
        );
        assert_eq!(rgba(shader.sample(0.0, 0.0)), [1.0, 0.5, 0.25, 0.5]);
    }

    #[test]
    fn test_matrix_uniform_transforms_coords() {
        // `float2 p = m * coord;` used to be rejected by the validator.
        let effect = Arc::new(
            RuntimeEffect::make_for_shader(
                "uniform float2x2 m; \
                 half4 main(float2 c) { float2 p = m * c; return half4(p, 0.0, 1.0); }",
            )
            .unwrap(),
        );
        let mut data = UniformData::from_effect(&effect);
        // Column-major [[0, 1], [2, 0]]: p = (2*c.y, c.x).
        data.set_float4(0, 0.0, 1.0, 2.0, 0.0);
        let shader = effect.make_shader(&data, &[]).unwrap();
        assert_eq!(rgba(shader.sample(3.0, 5.0)), [10.0, 3.0, 0.0, 1.0]);
    }

    #[test]
    fn test_step_and_out_params_end_to_end() {
        let shader = shader_from(
            "void split(float2 p, out float lo, out float hi) { lo = min(p.x, p.y); hi = max(p.x, p.y); } \
             half4 main(float2 c) { float lo; float hi; split(c, lo, hi); \
             float2 s = step(0.5, c); return half4(lo, hi, s); }",
        );
        assert_eq!(rgba(shader.sample(0.75, 0.25)), [0.25, 0.75, 1.0, 0.0]);
    }

    #[test]
    fn test_uniform_arrays_are_decoded() {
        // Only element 0 used to be decoded, and as a scalar: `k[2]`
        // evaluated to nothing and `cols[1]` read `.y` of element 0.
        let effect = Arc::new(
            RuntimeEffect::make_for_shader(
                "uniform float k[4]; uniform vec4 cols[2]; uniform float tail; \
                 half4 main(float2 c) { return cols[1] * k[2] + half4(tail); }",
            )
            .unwrap(),
        );
        let cols = effect.find_uniform("cols").unwrap();
        assert_eq!((cols.offset, cols.count), (16, 2));
        assert_eq!(effect.find_uniform("tail").unwrap().offset, 48);
        assert_eq!(effect.uniform_size(), 52);

        let mut data = UniformData::from_effect(&effect);
        data.set_float(8, 2.0); // k[2]
        data.set_float4(16, 9.0, 9.0, 9.0, 9.0); // cols[0]
        data.set_float4(32, 0.5, 1.0, 1.5, 2.0); // cols[1]
        data.set_float(48, 0.25); // tail
        let shader = effect.make_shader(&data, &[]).unwrap();
        assert_eq!(rgba(shader.sample(0.0, 0.0)), [1.25, 2.25, 3.25, 4.25]);

        let glsl = effect.compile_to(ShaderTarget::Glsl450).unwrap();
        assert!(glsl.contains("uniform float k[4];"), "{glsl}");
        assert!(glsl.contains("uniform vec4 cols[2];"), "{glsl}");
        assert!(glsl.contains("uniform float tail;"), "{glsl}");
    }

    #[test]
    fn test_uniform_layout_is_capped() {
        // ~137 GB of uniform data; `UniformData::from_effect` would abort.
        for decl in [
            "uniform float4x4 m[2147483647];",
            "uniform float k[0];",
            "uniform float a[16000]; uniform float b[16000];",
        ] {
            let src = format!("{decl} half4 main(float2 c) {{ return half4(0.0); }}");
            assert!(
                matches!(
                    RuntimeEffect::make_for_shader(&src),
                    Err(RuntimeEffectError::CompileError(_))
                ),
                "should reject: {decl}"
            );
        }
        let src = "uniform float a[16000]; half4 main(float2 c) { return half4(0.0); }";
        let effect = RuntimeEffect::make_for_shader(src).unwrap();
        assert_eq!(effect.uniform_size(), 64_000);
    }

    #[test]
    fn test_unsupported_uniform_and_child_types_are_rejected() {
        for decl in [
            "uniform colorFilter cf;",
            "uniform blender b;",
            "uniform bool flag;",
            "uniform sampler2D tex;",
            "uniform shader kids[2];",
        ] {
            let src = format!("{decl} half4 main(float2 c) {{ return half4(0.0); }}");
            assert!(
                matches!(
                    RuntimeEffect::make_for_shader(&src),
                    Err(RuntimeEffectError::CompileError(_))
                ),
                "should reject: {decl}"
            );
        }
    }

    #[test]
    fn test_effect_kind_is_enforced() {
        let blender = Arc::new(
            RuntimeEffect::make_for_blender(
                "half4 main(half4 src, half4 dst) { return src + dst; }",
            )
            .unwrap(),
        );
        let data = UniformData::from_effect(&blender);
        // Used to run `main` with one vec2 argument and `dst` unbound.
        assert!(matches!(
            blender.make_shader(&data, &[]),
            Err(RuntimeEffectError::InvalidEntryPoint { .. })
        ));
        assert!(matches!(
            blender.make_color_filter(&data),
            Err(RuntimeEffectError::InvalidEntryPoint { .. })
        ));

        let shader = Arc::new(
            RuntimeEffect::make_for_shader("half4 main(float2 c) { return half4(1.0); }").unwrap(),
        );
        assert!(matches!(
            shader.make_color_filter(&UniformData::from_effect(&shader)),
            Err(RuntimeEffectError::InvalidEntryPoint { .. })
        ));

        let filter = Arc::new(
            RuntimeEffect::make_for_color_filter("half4 main(half4 c) { return c; }").unwrap(),
        );
        assert!(matches!(
            filter.make_shader(&UniformData::from_effect(&filter), &[]),
            Err(RuntimeEffectError::InvalidEntryPoint { .. })
        ));
    }

    #[test]
    fn test_color_filter_children_must_be_bound() {
        let effect = Arc::new(
            RuntimeEffect::make_for_color_filter(
                "uniform shader child; \
                 half4 main(half4 color) { return color * child.eval(color.rg); }",
            )
            .unwrap(),
        );
        let data = UniformData::from_effect(&effect);
        // Used to succeed and evaluate the child as transparent black.
        assert!(matches!(
            effect.make_color_filter(&data),
            Err(RuntimeEffectError::InvalidChildCount {
                expected: 1,
                got: 0
            })
        ));
        let child: Arc<dyn Shader> = Arc::new(crate::shader::ColorShader::new(Color4f::new(
            0.5, 0.5, 0.5, 1.0,
        )));
        let filter = effect
            .make_color_filter_with_children(&data, &[child])
            .unwrap();
        let out = filter.filter_color(Color4f::new(1.0, 0.5, 0.25, 1.0));
        assert_eq!(rgba(out), [0.5, 0.25, 0.125, 1.0]);
    }

    #[test]
    fn test_glsl_targets_are_cached_separately() {
        let effect =
            RuntimeEffect::make_for_shader("half4 main(float2 p) { return half4(1.0); }").unwrap();
        let es = effect.compile_to(ShaderTarget::GlslEs300).unwrap();
        // Used to return the cached ES text.
        let desktop = effect.compile_to(ShaderTarget::Glsl450).unwrap();
        assert!(es.starts_with("#version 300 es"), "{es}");
        assert!(desktop.starts_with("#version 450"), "{desktop}");
        assert_eq!(effect.compile_to(ShaderTarget::GlslEs300).unwrap(), es);
        assert_eq!(effect.compile_to(ShaderTarget::Glsl450).unwrap(), desktop);
    }

    #[test]
    fn test_uniform_data_ignores_overflowing_offsets() {
        let mut data = UniformData::new(16);
        // `offset + 4` used to overflow: a debug panic, or in release a
        // wrapped bounds check followed by a slice panic.
        for offset in [usize::MAX, usize::MAX - 3, usize::MAX - 6, 13, 16] {
            data.set_float(offset, 1.0);
            data.set_int(offset, 1);
            data.set_float4(offset, 1.0, 2.0, 3.0, 4.0);
            data.set_float3(offset, 1.0, 2.0, 3.0);
            data.set_float2(offset, 1.0, 2.0);
            assert_eq!(data.get_float(offset), 0.0);
        }
        assert!(data.data().iter().all(|&b| b == 0), "nothing was written");
        data.set_float(12, 1.5);
        assert_eq!(data.get_float(12), 1.5);
    }

    /// Run `f` on a thread with a 1 MiB stack (the smallest default stack
    /// among supported platforms) and return its result.
    fn on_small_stack<T: Send + 'static>(f: impl FnOnce() -> T + Send + 'static) -> T {
        std::thread::Builder::new()
            .stack_size(1024 * 1024)
            .spawn(f)
            .expect("spawn test thread")
            .join()
            .expect("the 1 MiB thread must not overflow or panic")
    }

    /// A postfix chain plus one chain per binary precedence level, each
    /// `links` long, around `operand`.
    fn precedence_ladder(operand: &str, links: usize) -> String {
        let mut expr = String::from(operand);
        expr.push_str(&".x".repeat(links));
        for op in ["*", "+", "<<", "<", "==", "&", "^", "|", "&&", "||"] {
            expr.push_str(&format!(" {op} 1").repeat(links));
        }
        expr
    }

    #[test]
    fn test_mixed_precedence_bomb_is_a_clean_error_on_a_small_stack() {
        // Regression: operator chains at different precedence levels (and
        // in nested parentheses) each got a fresh nesting budget, so about
        // 55 KiB of source parsed into a tree more than 23,000 levels deep.
        // The validator's recursive walks and the tree's drop glue then
        // overflowed the stack (always in unoptimised builds, and on 1 MiB
        // stacks in optimised ones).
        for (parens, links) in [(0usize, 90usize), (5, 85), (20, 50), (45, 90)] {
            let mut expr = precedence_ladder("c", links);
            for _ in 0..parens {
                expr = precedence_ladder(&format!("({expr})"), links);
            }
            let src = format!("half4 main(float2 c) {{ return {expr}; }}");
            assert!(src.len() < MAX_SKSL_SOURCE_LEN);
            let result = on_small_stack(move || RuntimeEffect::make_for_shader(&src).map(|_| ()));
            assert!(
                matches!(&result, Err(RuntimeEffectError::ParseError(m)) if m.contains("Nesting too deep")),
                "parens {parens} links {links}: {result:?}"
            );
        }
    }

    #[test]
    fn test_deepest_accepted_programs_run_on_a_small_stack() {
        use crate::sksl::{MAX_AST_HEIGHT, MAX_NESTING_DEPTH};
        use crate::sksl_interp::MAX_EVAL_DEPTH;
        use std::fmt::Write as _;

        // Compile (parse + validate), evaluate, generate code for and drop
        // `src`, all on a 1 MiB thread.
        fn run(src: String) -> Result<[f32; 4], RuntimeEffectError> {
            on_small_stack(move || {
                let effect = Arc::new(RuntimeEffect::make_for_shader(&src)?);
                let shader = effect.make_shader(&UniformData::from_effect(&effect), &[])?;
                let color = rgba(shader.sample(0.0, 0.0));
                effect.compile_to(ShaderTarget::Glsl450)?;
                effect.compile_to(ShaderTarget::Wgsl)?;
                effect.compile_to(ShaderTarget::Msl)?;
                drop(shader);
                drop(effect);
                Ok(color)
            })
        }
        let main = |body: &str| format!("half4 main(float2 c) {{ {body} }}");

        // Tallest tree from a prefix chain: block, return, constructor,
        // MAX_AST_HEIGHT - 4 negations (an even number), literal.
        let negations = |n: usize| main(&format!("return half4({}1.0);", "- ".repeat(n)));
        assert_eq!(MAX_AST_HEIGHT % 2, 0);
        assert_eq!(run(negations(MAX_AST_HEIGHT - 4)).unwrap(), [1.0; 4]);
        assert!(matches!(
            run(negations(MAX_AST_HEIGHT - 3)),
            Err(RuntimeEffectError::ParseError(_))
        ));

        // Tallest tree from an operator chain: MAX_AST_HEIGHT - 3 terms.
        let sum = |terms: usize| main(&format!("return half4(0.0{});", " + 1.0".repeat(terms - 1)));
        let total = 93.0 - 1.0;
        assert_eq!(MAX_AST_HEIGHT, 96, "update `total` with the limit");
        assert_eq!(run(sum(MAX_AST_HEIGHT - 3)).unwrap(), [total; 4]);
        assert!(matches!(
            run(sum(MAX_AST_HEIGHT - 2)),
            Err(RuntimeEffectError::ParseError(_))
        ));

        // Deepest parser recursion: MAX_NESTING_DEPTH - 3 parentheses.
        let parens = |n: usize| {
            main(&format!(
                "return half4({}0.5{});",
                "(".repeat(n),
                ")".repeat(n)
            ))
        };
        assert_eq!(run(parens(MAX_NESTING_DEPTH - 3)).unwrap(), [0.5; 4]);
        assert!(matches!(
            run(parens(MAX_NESTING_DEPTH - 2)),
            Err(RuntimeEffectError::ParseError(_))
        ));

        // Deepest evaluation. The validator sums the heights of the bodies
        // on a call chain: f0 is n + 3 (block, return, n negations, `x`),
        // f1 is n + 4 (its call has an argument below it) and main is 5
        // (block, return, constructor, call, argument).
        let chain = |n: usize| {
            let neg = "- ".repeat(n);
            format!(
                "float f0(float x) {{ return {neg}x; }} \
                 float f1(float x) {{ return {neg}f0(x); }} \
                 half4 main(float2 c) {{ return half4(f1(0.25)); }}"
            )
        };
        let n = (MAX_EVAL_DEPTH - 12) / 2;
        assert_eq!((n + 3) + (n + 4) + 5, MAX_EVAL_DEPTH);
        // 2n negations: an even number.
        assert_eq!(run(chain(n)).unwrap(), [0.25; 4]);
        assert!(matches!(
            run(chain(n + 1)),
            Err(RuntimeEffectError::ValidationFailed(m)) if m.contains("nests too deeply")
        ));

        // Tallest statement tree: an `else if` chain. The body block, one
        // level per arm, and the last arm's block, statement, assignment
        // and literal. The last arm is the one taken, so evaluation walks
        // the whole chain.
        let else_if = |arms: usize, last: &str, result: &str| {
            let mut body = format!(
                "float r = 0.0; int k = {}; if (k == 0) {{ r = 0.0; }}",
                arms - 1
            );
            for arm in 1..arms - 1 {
                let _ = write!(body, " else if (k == {arm}) {{ r = {arm}.0; }}");
            }
            let _ = write!(
                body,
                " else if (k == {}) {{ r = {last}; }} return {result};",
                arms - 1
            );
            body
        };
        let arms = MAX_AST_HEIGHT - 5;
        assert_eq!(
            run(main(&else_if(arms, "0.5", "half4(r)"))).unwrap(),
            [0.5; 4]
        );
        assert!(matches!(
            run(main(&else_if(arms + 1, "0.5", "half4(r)"))),
            Err(RuntimeEffectError::ParseError(m)) if m.contains("Nesting too deep")
        ));

        // Deepest evaluation through statements: a chain whose last arm
        // calls a function that is itself one long chain. Each body is
        // arms + 6 levels (block, the arms, block, statement, assignment,
        // binary or call, operand) and main is 5.
        let nested_chains = |arms: usize| {
            format!(
                "float f0(float x) {{ {} }} float f1(float x) {{ {} }} \
                 half4 main(float2 c) {{ return half4(f1(0.25)); }}",
                else_if(arms, "x + 7.0", "r"),
                else_if(arms, "f0(x)", "r")
            )
        };
        let arms = (MAX_EVAL_DEPTH - 17) / 2;
        assert!(2 * (arms + 6) + 5 <= MAX_EVAL_DEPTH && 2 * (arms + 7) + 5 > MAX_EVAL_DEPTH);
        assert_eq!(run(nested_chains(arms)).unwrap(), [7.25; 4]);
        assert!(matches!(
            run(nested_chains(arms + 1)),
            Err(RuntimeEffectError::ValidationFailed(m)) if m.contains("nests too deeply")
        ));
    }

    #[test]
    fn test_long_else_if_chains_and_nested_blocks_compile_and_evaluate() {
        use std::fmt::Write as _;

        // Regression: a flat chain of 29 `else if` arms, or 15 nested
        // braced blocks, was rejected as "nested too deep".
        let mut body = String::from("int k = int(c.x); float r = -1.0; if (k == 0) { r = 100.0; }");
        for arm in 1..60 {
            let _ = write!(body, " else if (k == {arm}) {{ r = {}.0; }}", 100 + arm);
        }
        body.push_str(" else { r = 7.0; } return half4(r);");
        let shader = shader_from(&format!("half4 main(float2 c) {{ {body} }}"));
        for (x, expected) in [
            (0.0, 100.0),
            (1.0, 101.0),
            (37.0, 137.0),
            (59.0, 159.0),
            (60.0, 7.0),
        ] {
            assert_eq!(rgba(shader.sample(x, 0.0)), [expected; 4], "k = {x}");
        }

        // 25 nested braced `if`s, the innermost reached only when every
        // condition holds.
        let nested = format!(
            "half4 main(float2 c) {{ float r = 0.0; {} r = 1.0; {} return half4(r); }}",
            "if (c.x > 0.0) {".repeat(25),
            "}".repeat(25)
        );
        let shader = shader_from(&nested);
        assert_eq!(rgba(shader.sample(1.0, 0.0)), [1.0; 4]);
        assert_eq!(rgba(shader.sample(-1.0, 0.0)), [0.0; 4]);
        // Mixed loops and branches, 25 deep.
        let mixed = format!(
            "half4 main(float2 c) {{ float r = 0.0; {} r += 1.0; {} return half4(r); }}",
            "for (int i = 0; i < 1; i++) { if (c.x > 0.0) {".repeat(12),
            "} }".repeat(12)
        );
        assert_eq!(rgba(shader_from(&mixed).sample(1.0, 0.0)), [1.0; 4]);
    }

    #[test]
    fn test_main_parameters_must_not_be_out_or_inout() {
        // `out` zeroed the coordinate (every pixel sampled at the origin)
        // and neither qualifier has anything to be written back to.
        for src in [
            "half4 main(out float2 c) { return half4(c, 0.0, 1.0); }",
            "half4 main(inout float2 c) { return half4(c, 0.0, 1.0); }",
        ] {
            assert!(
                matches!(
                    RuntimeEffect::make_for_shader(src),
                    Err(RuntimeEffectError::InvalidEntryPoint { .. })
                ),
                "should reject: {src}"
            );
        }
        assert!(matches!(
            RuntimeEffect::make_for_color_filter("half4 main(out half4 c) { return c; }"),
            Err(RuntimeEffectError::InvalidEntryPoint { .. })
        ));
        assert!(matches!(
            RuntimeEffect::make_for_blender("half4 main(half4 s, inout half4 d) { return s + d; }"),
            Err(RuntimeEffectError::InvalidEntryPoint { .. })
        ));
        // An explicit `in` is the default and stays accepted.
        let shader = shader_from("half4 main(in float2 c) { return half4(c, 0.0, 1.0); }");
        assert_eq!(rgba(shader.sample(0.25, 0.5)), [0.25, 0.5, 0.0, 1.0]);
    }

    #[test]
    fn test_child_eval_honors_the_childs_local_matrix() {
        // Regression: the interpreter called `child.sample` directly, so a
        // child's local matrix was dropped (LocalMatrixShader stopped
        // applying its own matrix inside `sample`).
        let effect = Arc::new(
            RuntimeEffect::make_for_shader(
                "uniform shader child; half4 main(float2 p) { return child.eval(p); }",
            )
            .unwrap(),
        );
        let data = UniformData::from_effect(&effect);
        let gradient = || {
            crate::shader::LinearGradient::new(
                skia_rs_core::Point::new(0.0, 0.0),
                skia_rs_core::Point::new(100.0, 0.0),
                vec![
                    Color4f::new(1.0, 0.0, 0.0, 1.0),
                    Color4f::new(0.0, 0.0, 1.0, 1.0),
                ],
                None,
                crate::shader::TileMode::Clamp,
            )
        };
        // Wrapper matrix: x = 100 -> local 50 -> t = 0.5.
        let wrapped: Arc<dyn Shader> = Arc::new(crate::shader::LocalMatrixShader::new(
            Arc::new(gradient()),
            Matrix::translate(50.0, 0.0),
        ));
        let shader = effect.make_shader(&data, &[wrapped]).unwrap();
        let c = shader.sample(100.0, 0.0);
        assert!(
            (c.r - 0.5).abs() < 1e-4 && (c.b - 0.5).abs() < 1e-4,
            "wrapper matrix ignored: {c:?}"
        );
        // The gradient's own matrix: x = 100 -> local 50 -> t = 0.5.
        let scaled: Arc<dyn Shader> =
            Arc::new(gradient().with_local_matrix(Matrix::scale(2.0, 1.0)));
        let shader = effect.make_shader(&data, &[scaled]).unwrap();
        let c = shader.sample(100.0, 0.0);
        assert!(
            (c.r - 0.5).abs() < 1e-4 && (c.b - 0.5).abs() < 1e-4,
            "gradient matrix ignored: {c:?}"
        );
    }

    #[test]
    fn test_child_runtime_shaders_share_the_parents_step_budget() {
        // The child spends roughly 9,000 steps per sample.
        let child_effect = Arc::new(
            RuntimeEffect::make_for_shader(
                "half4 main(float2 c) { float s = 0.0; \
                 for (int i = 0; i < 1000; i++) { s += 0.001; } return half4(1.0); }",
            )
            .unwrap(),
        );
        let child: Arc<dyn Shader> = Arc::new(
            child_effect
                .make_shader(&UniformData::from_effect(&child_effect), &[])
                .unwrap(),
        );
        let parent = |evals: usize| {
            let effect = Arc::new(
                RuntimeEffect::make_for_shader(&format!(
                    "uniform shader child; half4 main(float2 c) {{ half4 s = half4(0.0); \
                     for (int i = 0; i < {evals}; i++) {{ s += child.eval(c); }} return s; }}"
                ))
                .unwrap(),
            );
            effect
                .make_shader(&UniformData::from_effect(&effect), &[Arc::clone(&child)])
                .unwrap()
        };
        // A few child samples fit the budget.
        assert_eq!(rgba(parent(3).sample(0.0, 0.0)), [3.0; 4]);
        // 400 of them need ~3.6 million steps. Each child used to get a
        // fresh million-step budget (so this returned 400); now the whole
        // sample shares one budget, runs out and yields transparent black.
        assert_eq!(rgba(parent(400).sample(0.0, 0.0)), [0.0; 4]);
        // The child sampled through a composite shader shares it as well.
        let wrapped: Arc<dyn Shader> = Arc::new(crate::shader::LocalMatrixShader::new(
            Arc::clone(&child),
            Matrix::translate(1.0, 0.0),
        ));
        let effect = Arc::new(
            RuntimeEffect::make_for_shader(
                "uniform shader child; half4 main(float2 c) { half4 s = half4(0.0); \
                 for (int i = 0; i < 400; i++) { s += child.eval(c); } return s; }",
            )
            .unwrap(),
        );
        let shader = effect
            .make_shader(&UniformData::from_effect(&effect), &[wrapped])
            .unwrap();
        assert_eq!(rgba(shader.sample(0.0, 0.0)), [0.0; 4]);
        // A halted sample leaves no budget behind for the next one on the
        // same thread, and the child on its own is unaffected.
        assert_eq!(rgba(parent(3).sample(0.0, 0.0)), [3.0; 4]);
        assert_eq!(rgba(child.sample(0.0, 0.0)), [1.0; 4]);
    }

    #[test]
    fn test_uniform_array_reads_do_not_copy_the_array() {
        // Regression: every `k[i]` cloned the whole array (16,000 values,
        // over 1 MiB) for three charged steps, so the ~250,000 reads below
        // moved on the order of 300 GiB within one step budget.
        let terms = " + k[i]".repeat(24);
        let effect = Arc::new(
            RuntimeEffect::make_for_shader(&format!(
                "uniform float k[16000]; half4 main(float2 c) {{ float s = 0.0; \
                 for (int i = 0; i < 10000; i++) {{ s += k[i]{terms}; }} \
                 return half4(s, k[0], k[15999], 1.0); }}"
            ))
            .unwrap(),
        );
        let mut data = UniformData::from_effect(&effect);
        for i in 0..16000 {
            data.set_float(i * 4, 0.5);
        }
        data.set_float(0, 2.0);
        data.set_float(15999 * 4, 3.0);
        let shader = effect.make_shader(&data, &[]).unwrap();
        let start = std::time::Instant::now();
        let color = rgba(shader.sample(0.0, 0.0));
        // i = 0 contributes 25 * 2.0, the other 9,999 iterations 25 * 0.5:
        // 50 + 9,999 * 12.5.
        assert_eq!(color, [125_037.5, 2.0, 3.0, 1.0]);
        assert!(
            start.elapsed() < std::time::Duration::from_secs(20),
            "250,000 array reads took {:?}",
            start.elapsed()
        );
    }
    // ---- final-pass fixes -------------------------------------------------

    fn eval(src: &str, x: f32, y: f32) -> Result<[f32; 4], RuntimeEffectError> {
        let effect = Arc::new(RuntimeEffect::make_for_shader(src)?);
        let shader = effect.make_shader(&UniformData::from_effect(&effect), &[])?;
        Ok(rgba(shader.sample(x, y)))
    }

    #[test]
    fn test_spirv_of_the_deepest_accepted_programs_on_a_small_stack() {
        use crate::sksl::MAX_AST_HEIGHT;
        use std::fmt::Write as _;

        // The three tallest shapes the front end accepts (see
        // `test_deepest_accepted_programs_run_on_a_small_stack`). naga
        // overflowed a 1 MiB stack on each of them in the test profile; it
        // now runs on a stack of its own.
        let negations = format!(
            "half4 main(float2 c) {{ return half4({}1.0); }}",
            "- ".repeat(MAX_AST_HEIGHT - 4)
        );
        let sum = format!(
            "half4 main(float2 c) {{ return half4(0.0{}); }}",
            " + 1.0".repeat(MAX_AST_HEIGHT - 4)
        );
        let arms = MAX_AST_HEIGHT - 5;
        let mut else_if = format!(
            "half4 main(float2 c) {{ float r = 0.0; int k = {}; if (k == 0) {{ r = 0.0; }}",
            arms - 1
        );
        for arm in 1..arms {
            let _ = write!(else_if, " else if (k == {arm}) {{ r = {arm}.0; }}");
        }
        else_if.push_str(" return half4(r); }");

        for (name, src) in [("negations", negations), ("sum", sum), ("else if", else_if)] {
            let words = on_small_stack(move || {
                let effect = RuntimeEffect::make_for_shader(&src).expect("accepted");
                let words = effect.compile_to_spirv();
                let text = effect.compile_to(ShaderTarget::SpirV);
                assert_eq!(words.is_ok(), text.is_ok());
                // The other targets recurse on the caller's stack and fit.
                effect.compile_to(ShaderTarget::GlslEs300).unwrap();
                effect.compile_to(ShaderTarget::Glsl450).unwrap();
                effect.compile_to(ShaderTarget::Wgsl).unwrap();
                effect.compile_to(ShaderTarget::Msl).unwrap();
                words
            });
            let words = words.unwrap_or_else(|e| panic!("{name}: {e}"));
            assert_eq!(words.first(), Some(&0x0723_0203), "{name}: SPIR-V magic");
        }
    }

    #[test]
    fn test_spirv_compiler_failures_are_clean_errors() {
        // A program naga rejects (child sampling has no WGSL lowering) is an
        // error from the compiler thread, not a panic or a hang.
        let effect = RuntimeEffect::make_for_shader(
            "uniform shader c; half4 main(float2 p) { return c.eval(p); }",
        )
        .unwrap();
        assert!(matches!(
            effect.compile_to_spirv(),
            Err(RuntimeEffectError::CompileError(_))
        ));
        assert!(matches!(
            effect.compile_to(ShaderTarget::SpirV),
            Err(RuntimeEffectError::CompileError(_))
        ));
    }

    #[test]
    fn test_long_loops_complete_and_endless_loops_halt() {
        // Loops have no iteration cap of their own any more: within the
        // step budget they run to completion ...
        let v = eval(
            "half4 main(float2 c) { float s = 0.0; \
             for (int i = 0; i < 20000; i++) { s += 1.0; } return half4(s); }",
            0.0,
            0.0,
        )
        .unwrap();
        assert_eq!(v, [20000.0; 4]);
        let v = eval(
            "half4 main(float2 c) { int n = 0; int i = 0; \
             while (i < 12000) { i++; n++; } return half4(float(n)); }",
            0.0,
            0.0,
        )
        .unwrap();
        assert_eq!(v, [12000.0; 4]);
        let v = eval(
            "half4 main(float2 c) { int n = 0; do { n++; } while (n < 15000); \
             return half4(float(n)); }",
            0.0,
            0.0,
        )
        .unwrap();
        assert_eq!(v, [15000.0; 4]);

        // ... and beyond it the invocation halts (transparent black)
        // instead of leaving the loop early with a made-up value.
        for body in [
            "for (;;) { s += 1.0; }",
            "while (true) { s += 1.0; }",
            "do { s += 1.0; } while (true);",
            "for (int i = 0; i < 2000000; i++) { s += 1.0; }",
            "for (;;) { }",
            "while (true) { }",
        ] {
            let src = format!("half4 main(float2 c) {{ float s = 0.0; {body} return half4(s); }}");
            assert_eq!(eval(&src, 0.0, 0.0).unwrap(), [0.0; 4], "{body}");
        }
    }

    #[test]
    fn test_preprocessor_is_comment_aware() {
        // A comment after a #define is not part of the macro.
        let v = eval(
            "#define PI 3.0 // pi\nvec4 main(vec2 p) { float x = PI * 2.0; return vec4(x); }",
            0.0,
            0.0,
        );
        assert_eq!(v.unwrap(), [6.0; 4]);
        let v = eval(
            "#define K 3.0 // scale\nvec4 main(vec2 p) {\n return vec4(K * 0.0,\n 1.0, 1.0, 1.0);\n}",
            0.0,
            0.0,
        );
        assert_eq!(v.unwrap(), [0.0, 1.0, 1.0, 1.0]);
        let v = eval(
            "#define K 3.0 /* scale */\nvec4 main(vec2 p) { return vec4(K * 2.0); }",
            0.0,
            0.0,
        );
        assert_eq!(v.unwrap(), [6.0; 4]);
        // A directive inside a block comment is not executed.
        let v = eval(
            "#define A 1.0\n/*\n#define A 2.0\n*/\nvec4 main(vec2 p) { return vec4(A); }",
            0.0,
            0.0,
        );
        assert_eq!(v.unwrap(), [1.0; 4]);
        // A block comment separates tokens and may hide a directive start.
        let v = eval(
            "vec4 main(vec2 p) { float/**/x = 1.5; /* #define x 9.0 */ return vec4(x); }",
            0.0,
            0.0,
        );
        assert_eq!(v.unwrap(), [1.5; 4]);
    }

    #[test]
    fn test_preprocessor_expands_chained_macros() {
        let v = eval(
            "#define PI 3.0\n#define TAU (2.0 * PI)\n#define TURN TAU\n\
             vec4 main(vec2 p) { return vec4(TURN, PI, TAU / PI, 1.0); }",
            0.0,
            0.0,
        );
        assert_eq!(v.unwrap(), [6.0, 3.0, 2.0, 1.0]);
        // The later definition of PI is the one in effect at the use.
        let v = eval(
            "#define TAU (2.0 * PI)\n#define PI 4.0\nvec4 main(vec2 p) { return vec4(TAU); }",
            0.0,
            0.0,
        );
        assert_eq!(v.unwrap(), [8.0; 4]);
        // A macro is not expanded inside its own expansion.
        let out = crate::sksl::preprocess("#define A B + 1.0\n#define B A * 2.0\nx = A;");
        assert_eq!(out.trim(), "x = A * 2.0 + 1.0;");
        // Numbers are not names: `e5` in `1e5` stays.
        let out = crate::sksl::preprocess("#define e5 oops\n#define f oops\nx = 1e5 + 2.0f + e5;");
        assert_eq!(out.trim(), "x = 1e5 + 2.0f + oops;");
    }

    #[test]
    fn test_preprocessor_conditionals_stay_balanced() {
        // An unsupported #if inside a skipped region only takes part in the
        // nesting: its #endif must not close the enclosing #ifdef.
        let src = "#ifdef FOO\n#if BAR\nsyntax error here\n#elif BAZ\nmore\n#else\nrest\n#endif\n\
                   vec4 bogus;\n#endif\nvec4 main(vec2 p) { return vec4(1.0); }";
        assert_eq!(eval(src, 0.0, 0.0).unwrap(), [1.0; 4]);
        // Where it would have to be evaluated it is a clear error.
        for src in [
            "#if 1\nvec4 main(vec2 p) { return vec4(1.0); }\n#endif",
            "#ifdef NOPE\n#elif 1\nvec4 main(vec2 p) { return vec4(1.0); }\n#endif",
        ] {
            assert!(matches!(
                RuntimeEffect::make_for_shader(src),
                Err(RuntimeEffectError::ParseError(m)) if m.contains("is not supported")
            ));
        }
        // #elif after the branch that was taken just ends it.
        let src = "#define ON\n#ifdef ON\nvec4 main(vec2 p) { return vec4(1.0); }\n\
                   #elif whatever\nbroken\n#else\nbroken too\n#endif";
        assert_eq!(eval(src, 0.0, 0.0).unwrap(), [1.0; 4]);
        // Every input line yields one output line.
        let src = "#define A 1\n/* a\nb */ x\n#ifdef NOPE\ny\n#endif\nz // c\n";
        let out = crate::sksl::preprocess(src);
        assert_eq!(out.lines().count(), src.lines().count());
        assert_eq!(out.lines().nth(6), Some("z "));
    }

    #[test]
    fn test_integer_literals_coerce_to_float() {
        let cases: [(&str, [f32; 4]); 12] = [
            ("float x = 1; return vec4(x / 2);", [0.5; 4]),
            (
                "float x = 3.0; x += 1; x *= 2; x = x - 1; return vec4(x, x * 2, 2 * x, 1 - x);",
                [7.0, 14.0, 14.0, -6.0],
            ),
            (
                "float x = c.x * 3; return vec4(clamp(x, 0, 1), max(x, 2), min(1, x), mix(0, 10, 0.25));",
                [1.0, 12.0, 1.0, 2.5],
            ),
            (
                "vec3 v = vec3(0, 2, 4) + 1; return vec4(v / 2, 1);",
                [0.5, 1.5, 2.5, 1.0],
            ),
            (
                "float x = -1; float y = 2 * 3; float z = 7 / 2; return vec4(x, y, z, 1 << 3);",
                [-1.0, 6.0, 3.0, 8.0],
            ),
            (
                "float x = c.x > 100.0 ? 1 : c.y; return vec4(x / 2, c.x == 0 ? 1 : 2, c.y < 1 ? 3 : 4, 1);",
                [0.125, 2.0, 3.0, 1.0],
            ),
            (
                "return vec4(pow(2, 3), sin(0), step(1, 2.0), half1());",
                [8.0, 0.0, 1.0, 0.5],
            ),
            (
                "return vec4(twice(2), twice(-3), float(abs(-3) / 2), float(max(3, 4) / 3));",
                [4.0, -6.0, 1.0, 1.0],
            ),
            (
                "vec2 v = vec2(1.0); v *= 2; v = v - 1; mat2 m = mat2(1) * 2; return vec4(v, m[0]);",
                [1.0, 1.0, 2.0, 0.0],
            ),
            (
                "float a = 1, b = 2, d; d = 3; vec2 u = vec2(1), w = u * 2; return vec4(a, b, d, w.y);",
                [1.0, 2.0, 3.0, 2.0],
            ),
            (
                "float s = 0; for (int i = 0, j = 10; i < j; i++, j--) { s += 1; } return vec4(s);",
                [0.0; 4],
            ),
            (
                "return vec4(PI, TAU, float(COUNT) / 2, UNIT.y);",
                [3.0, 6.0, 1.5, 1.0],
            ),
        ];
        let prelude = "const float PI = 3;\nconst float TAU = 2 * PI, HALF = 0.5;\n\
                       const int COUNT = 3;\nconst vec2 UNIT = vec2(0, 1);\n\
                       float half1() { return HALF; }\nfloat twice(float x) { return x * 2; }\n";
        for (i, (body, want)) in cases.iter().enumerate() {
            let src = format!("{prelude}half4 main(float2 c) {{ {body} }}");
            // Case 10 uses the comma operator, which stays unsupported.
            if i == 10 {
                assert!(RuntimeEffect::make_for_shader(&src).is_err());
                continue;
            }
            let got = eval(&src, 4.0, 0.25).unwrap_or_else(|e| panic!("{body}: {e}"));
            for (g, w) in got.iter().zip(want) {
                assert!((g - w).abs() < 1e-5, "{body}: {got:?} vs {want:?}");
            }
        }
        // A declaration group in a `for` header declares into the loop.
        let v = eval(
            "half4 main(float2 c) { float s = 0; \
             for (int i = 0, n = 4; i < n; i++) { s += 1; } return half4(s); }",
            0.0,
            0.0,
        );
        assert_eq!(v.unwrap(), [4.0; 4]);
    }

    #[test]
    fn test_only_literals_coerce() {
        // `int` values (variables, call results, constants) still need an
        // explicit conversion, as in SkSL.
        for body in [
            "int i = 1; float x = i; return vec4(x);",
            "int i = 2; float x = 1.0 * i; return vec4(x);",
            "int i = 2; return vec4(clamp(c.x, i, 1.0));",
            "float x = abs(-1) ; return vec4(x);",
            "float x = N; return vec4(x);",
            "int i = 1.0; return vec4(1.0);",
            "int i = 1; i += 1.0; return vec4(1.0);",
            "bool b = 1; return vec4(1.0);",
            "vec2 v = 0; return vec4(1.0);",
            "PI2 = 1.0; return vec4(1.0);",
        ] {
            let src = format!(
                "const int N = 2;\nconst float PI2 = 6;\nhalf4 main(float2 c) {{ {body} }}"
            );
            assert!(
                matches!(
                    RuntimeEffect::make_for_shader(&src),
                    Err(RuntimeEffectError::ValidationFailed(_))
                ),
                "{body}"
            );
        }
        // Constants: no user calls, no uniforms, no forward references,
        // no duplicates, an initializer is required.
        for src in [
            "float f() { return 1.0; }\nconst float A = f();\nhalf4 main(float2 c) { return half4(A); }",
            "uniform float u;\nconst float A = u;\nhalf4 main(float2 c) { return half4(A); }",
            "const float A = B;\nconst float B = 1.0;\nhalf4 main(float2 c) { return half4(A); }",
            "const float A = 1.0;\nconst float A = 2.0;\nhalf4 main(float2 c) { return half4(A); }",
            "uniform float A;\nconst float A = 2.0;\nhalf4 main(float2 c) { return half4(A); }",
            "const float A;\nhalf4 main(float2 c) { return half4(A); }",
            "float A = 1.0;\nhalf4 main(float2 c) { return half4(A); }",
        ] {
            assert!(RuntimeEffect::make_for_shader(src).is_err(), "{src}");
        }
        // A local may shadow a constant.
        let v = eval(
            "const float A = 1.0;\nhalf4 main(float2 c) { float A = 2.0; A += 1; return half4(A); }",
            0.0,
            0.0,
        );
        assert_eq!(v.unwrap(), [3.0; 4]);
    }

    #[test]
    fn test_code_generators_see_the_elaborated_program() {
        let effect = RuntimeEffect::make_for_shader(
            "const float PI = 3;\nconst vec3 PHASE = vec3(0, 2, 4);\n\
             uniform float2 iResolution;\nuniform float iTime;\n\
             half4 main(float2 fragCoord) {\n\
               float2 uv = fragCoord / iResolution;\n\
               float a = 1, b = PI * 2;\n\
               float3 col = 0.5 + 0.5 * cos(iTime + uv.xyx + PHASE) * a;\n\
               for (int i = 0, n = 2; i < n; i++) { col *= 1; }\n\
               return half4(clamp(col, 0, 1), b > 6 ? 1 : 0.5);\n\
             }",
        )
        .unwrap();
        let glsl = effect.compile_to(ShaderTarget::GlslEs300).unwrap();
        assert!(glsl.contains("const float PI = 3.0;"), "{glsl}");
        assert!(
            glsl.contains("const vec3 PHASE = vec3(0.0, 2.0, 4.0);"),
            "{glsl}"
        );
        assert!(glsl.contains("float a = 1.0, b = (PI * 2.0);"), "{glsl}");
        assert!(glsl.contains("for (int i = 0, n = 2;"), "{glsl}");
        assert!(glsl.contains("clamp(col, 0.0, 1.0)"), "{glsl}");
        let msl = effect.compile_to(ShaderTarget::Msl).unwrap();
        assert!(msl.contains("constant float PI = 3.0;"), "{msl}");
        assert!(msl.contains("float a = 1.0, b = (PI * 2.0);"), "{msl}");
        let wgsl = effect.compile_to(ShaderTarget::Wgsl).unwrap();
        assert!(wgsl.contains("const PI: f32 = 3.0;"), "{wgsl}");
        assert!(wgsl.contains("var a: f32 = 1.0;"), "{wgsl}");
        assert!(wgsl.contains("var n: i32 = 2i;"), "{wgsl}");
        // Integer literals in float positions used to be rejected by naga
        // ("cannot convert i32 to f32"); such a program now lowers all the
        // way to SPIR-V.
        let effect = RuntimeEffect::make_for_shader(
            "const float K = 3;\n\
             half4 main(float2 p) {\n\
               float3 col = float3(0, 2, 4) * 2;\n\
               float x = 1, y = K;\n\
               x += 1;\n\
               return half4(col * x + y, 1);\n\
             }",
        )
        .unwrap();
        let words = effect.compile_to_spirv().unwrap_or_else(|e| panic!("{e}"));
        assert_eq!(words.first(), Some(&0x0723_0203));
    }

    #[test]
    fn test_nested_sampling_is_bounded_on_a_half_mebibyte_stack() {
        use crate::shader::shaders;
        use crate::sksl_interp::MAX_EVAL_DEPTH;

        // Runtime shaders that only forward to their child, `levels` deep,
        // with `wrappers` composite shaders between each pair. All host
        // built: no source text controls this nesting.
        fn chain(levels: usize, wrappers: usize) -> [f32; 4] {
            std::thread::Builder::new()
                .stack_size(512 * 1024)
                .spawn(move || {
                    let effect = Arc::new(
                        RuntimeEffect::make_for_shader(
                            "uniform shader c; half4 main(float2 p) { return c.eval(p); }",
                        )
                        .unwrap(),
                    );
                    let mut shader: Arc<dyn Shader> =
                        shaders::color(Color4f::new(1.0, 0.0, 0.0, 1.0));
                    for _ in 0..levels {
                        shader = Arc::new(
                            effect
                                .make_shader(&UniformData::from_effect(&effect), &[shader])
                                .unwrap(),
                        );
                        for _ in 0..wrappers {
                            shader = shaders::with_local_matrix(shader, Matrix::identity());
                            shader =
                                shaders::blend(crate::BlendMode::SrcOver, shaders::empty(), shader);
                        }
                    }
                    rgba(crate::shader::sample_with_local_matrix(
                        shader.as_ref(),
                        1.0,
                        1.0,
                    ))
                })
                .expect("spawn test thread")
                .join()
                .expect("the 512 KiB thread must not overflow or panic")
        }
        let red = [1.0, 0.0, 0.0, 1.0];
        // Ordinary nesting works, also under a few wrappers.
        assert_eq!(chain(1, 0), red);
        assert_eq!(chain(8, 0), red);
        assert_eq!(chain(4, 2), red);
        assert_eq!(chain(1, 3), red);
        // Anything deeper than the shared depth allows is transparent
        // instead of overflowing the stack.
        for (levels, wrappers) in [(63, 0), (64, 0), (200, 0), (63, 8), (40, 40), (5, 200)] {
            assert_eq!(chain(levels, wrappers), [0.0; 4], "{levels} x {wrappers}");
        }

        // Composite shaders alone are bounded the same way.
        let deep = std::thread::Builder::new()
            .stack_size(512 * 1024)
            .spawn(|| {
                let mut shader: Arc<dyn Shader> = shaders::color(Color4f::new(0.0, 1.0, 0.0, 1.0));
                let mut colors = Vec::new();
                for level in 1..=MAX_EVAL_DEPTH + 50 {
                    shader = shaders::with_local_matrix(shader, Matrix::identity());
                    if level == 20 || level == MAX_EVAL_DEPTH + 50 {
                        colors.push(rgba(crate::shader::sample_with_local_matrix(
                            shader.as_ref(),
                            0.0,
                            0.0,
                        )));
                    }
                }
                colors
            })
            .unwrap()
            .join()
            .expect("no overflow");
        assert_eq!(deep, vec![[0.0, 1.0, 0.0, 1.0], [0.0; 4]]);

        // The depth is released again: a fresh sample starts from zero.
        assert_eq!(chain(8, 0), red);
    }

    #[test]
    fn test_uniforms_are_decoded_once_per_shader() {
        let effect = Arc::new(
            RuntimeEffect::make_for_shader(
                "const float K = 2;\nuniform float u; uniform float arr[3];\n\
                 float f(float x) { return x * K; }\n\
                 half4 main(float2 c) { return half4(f(u), arr[1], arr[2], 1.0); }",
            )
            .unwrap(),
        );
        let mut data = UniformData::from_effect(&effect);
        data.set_float(0, 0.25);
        data.set_float(8, 0.5);
        data.set_float(12, 0.75);
        let shader = effect.make_shader(&data, &[]).unwrap();
        assert!(shader.decoded.get().is_none());
        assert_eq!(rgba(shader.sample(0.0, 0.0)), [0.5, 0.5, 0.75, 1.0]);
        let first = std::ptr::from_ref(shader.decoded.get().expect("decoded on first sample"));
        assert_eq!(rgba(shader.sample(3.0, 4.0)), [0.5, 0.5, 0.75, 1.0]);
        assert!(std::ptr::eq(first, shader.decoded.get().unwrap()));
        // A clone and a second shader with other data keep their own values.
        let copy = shader.clone();
        data.set_float(0, 0.125);
        let other = effect.make_shader(&data, &[]).unwrap();
        assert_eq!(rgba(other.sample(0.0, 0.0)), [0.25, 0.5, 0.75, 1.0]);
        assert_eq!(rgba(shader.sample(0.0, 0.0)), [0.5, 0.5, 0.75, 1.0]);
        drop(shader);
        assert_eq!(rgba(copy.sample(0.0, 0.0)), [0.5, 0.5, 0.75, 1.0]);

        let filter_effect = Arc::new(
            RuntimeEffect::make_for_color_filter(
                "uniform float gain; half4 main(half4 c) { return c * gain; }",
            )
            .unwrap(),
        );
        let mut data = UniformData::from_effect(&filter_effect);
        data.set_float(0, 0.5);
        let filter = filter_effect.make_color_filter(&data).unwrap();
        for _ in 0..2 {
            let c = filter.filter_color(Color4f::new(1.0, 0.5, 0.25, 1.0));
            assert_eq!(rgba(c), [0.5, 0.25, 0.125, 0.5]);
        }
    }

    #[test]
    fn test_program_height_bounds_inline_spirv_lowering() {
        // The bound used where SPIR-V is lowered on the caller's stack
        // (wasm32): block, return, constructor, n negations, literal.
        let height = |src: &str| {
            let effect = RuntimeEffect::make_for_shader(src).unwrap();
            crate::sksl_validate::program_height(&effect.program)
        };
        assert_eq!(height("half4 main(float2 c) { return half4(1.0); }"), 4);
        assert_eq!(
            height("half4 main(float2 c) { return half4(- - - 1.0); }"),
            7
        );
        assert_eq!(
            height(
                "const float K = 1.0 + 2.0 * (3.0 - -1.0);\nhalf4 main(float2 c) { return half4(K); }"
            ),
            5
        );
    }

    #[test]
    fn test_inline_spirv_lowering_is_bounded_by_height() {
        use std::fmt::Write as _;

        // The path used on targets without threads, exercised here on a
        // 1 MiB stack: the tallest programs it accepts lower without
        // overflowing, anything taller is a clean error.
        let inline = |src: String| {
            on_small_stack(move || {
                let effect = RuntimeEffect::make_for_shader(&src).expect("accepted");
                let height = crate::sksl_validate::program_height(&effect.program);
                (
                    height,
                    wgsl_to_spirv_inline(&effect.program, &effect.to_wgsl_for_naga()),
                )
            })
        };
        let negations = |n: usize| {
            format!(
                "half4 main(float2 c) {{ return half4({}1.0); }}",
                "- ".repeat(n)
            )
        };
        let sum = |terms: usize| {
            format!(
                "half4 main(float2 c) {{ return half4(0.0{}); }}",
                " + 1.0".repeat(terms - 1)
            )
        };
        let else_if = |arms: usize| {
            let mut src = format!(
                "half4 main(float2 c) {{ float r = 0.0; int k = {}; if (k == 0) {{ r = 0.0; }}",
                arms - 1
            );
            for arm in 1..arms {
                let _ = write!(src, " else if (k == {arm}) {{ r = {arm}.0; }}");
            }
            src.push_str(" return half4(r); }");
            src
        };
        let limit = NAGA_INLINE_MAX_HEIGHT;
        for (name, at_limit, over) in [
            ("negations", negations(limit - 4), negations(limit - 3)),
            ("sum", sum(limit - 3), sum(limit - 2)),
            ("else if", else_if(limit - 5), else_if(limit - 4)),
        ] {
            let (height, words) = inline(at_limit);
            assert_eq!(height, limit, "{name}");
            assert!(words.is_ok(), "{name}: {words:?}");
            let (height, words) = inline(over);
            assert_eq!(height, limit + 1, "{name}");
            assert!(
                matches!(&words, Err(RuntimeEffectError::CompileError(m)) if m.contains("nests")),
                "{name}: {words:?}"
            );
        }
    }

    #[test]
    fn test_runtime_shader_answers_as_any() {
        let effect = Arc::new(
            RuntimeEffect::make_for_shader(
                "uniform float u; uniform shader c; half4 main(float2 p) { return c.eval(p) * u; }",
            )
            .unwrap(),
        );
        let mut data = UniformData::from_effect(&effect);
        data.set_float(0, 0.5);
        let child: Arc<dyn Shader> = Arc::new(crate::shader::ColorShader::new(Color4f::new(
            1.0, 1.0, 1.0, 1.0,
        )));
        let shader: Arc<dyn Shader> =
            Arc::new(effect.make_shader(&data, &[Arc::clone(&child)]).unwrap());
        let runtime = shader
            .as_any()
            .and_then(|any| any.downcast_ref::<RuntimeShader>())
            .expect("a runtime shader downcasts like the built-in ones");
        assert_eq!(runtime.uniforms().data(), data.data());
        assert!(Arc::ptr_eq(&runtime.children()[0], &child));
        assert_eq!(runtime.effect().source(), effect.source());
        // Runtime shaders have no serialized form; the accessors are the
        // only way to read them.
        assert!(shader.serialize().is_none());
    }
}
