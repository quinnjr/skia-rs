//! Tree-walking interpreter for `SkSL` AST.
//!
//! Evaluates the subset of `SkSL` needed for runtime shader sampling and
//! runtime color filter application. This is the software fallback used
//! when a GPU backend is not available (or not yet wired).
//!
//! Scope:
//! - Scalar, vector (vec2/vec3/vec4), and matrix (mat2/mat3/mat4) arithmetic
//! - Control flow: if/else, for, while, do-while, break/continue/return/discard
//! - Function calls (user-defined and built-ins)
//! - Constructors (vec2/3/4, mat2/3/4, scalar)
//! - Swizzles (arbitrary length up to 4)
//! - Uniform lookup and child shader sampling via `child.eval(coord)`
//!
//! Limitations (documented, not silent):
//! - No custom structs or arrays of complex types
//! - No matrix inverse beyond what's exposed as a builtin
//! - Integer arithmetic collapses into float for most operations (`SkSL` is a
//!   high-level shader language; most meaningful uses involve floats)
//!
//! Resource limits (the program text is untrusted input):
//! - One invocation may evaluate at most [`STEP_BUDGET`] statements and
//!   expressions in total, across all loops and calls. Loops have no
//!   iteration cap of their own: a loop either runs to completion or
//!   exhausts this budget
//! - Calls nest at most [`MAX_CALL_DEPTH`] deep and evaluation recursion at
//!   most [`MAX_EVAL_DEPTH`] deep
//!
//! Exhausting a limit halts the invocation, which then yields transparent
//! black exactly like `discard`.
//!
//! The limits cover a whole top-level sample, not one program: when a
//! program evaluates a child (`child.eval(coord)`) that is itself a runtime
//! shader — directly or inside a composite shader — the child continues on
//! the parent's remaining step budget (see [`AmbientGuard`]) and at the
//! parent's evaluation depth plus [`NESTED_SAMPLE_COST`], which pays for
//! the stack frames between the two interpreters. Every composite shader
//! on the way (blend, compose, local matrix) costs one more level (see
//! [`enter_child_sample`]). A consequence is that a child sampled from deep
//! inside its parent, or below a tall stack of composite shaders, can run
//! out of evaluation depth, and then samples as transparent black, even
//! though each program on its own is within the limits.

use crate::shader::{Shader, sample_with_local_matrix};
use crate::sksl::{BinaryOp, Expr, FnDecl, ParamQualifier, SkslType, Stmt, UnaryOp};
use skia_rs_core::cast::{saturate_to_i32, scalar_from_i32};
use std::cell::Cell;
use std::collections::HashMap;
use std::sync::Arc;

/// Total number of statements and expressions a single top-level
/// invocation may evaluate. This is the only bound on loops: every
/// iteration evaluates at least one statement or expression, so a loop
/// that does not finish exhausts the budget and halts the invocation.
pub const STEP_BUDGET: usize = 1_000_000;

/// Maximum depth of nested user-function calls. The validator rejects
/// recursion, so this is defence in depth for unvalidated programs.
pub const MAX_CALL_DEPTH: usize = 32;

/// Maximum recursion depth of the tree walk itself (statements plus
/// expressions, summed over the active call chain and over nested runtime
/// shaders sampled as children).
///
/// Twice [`crate::sksl::MAX_AST_HEIGHT`]: a function of the maximum height
/// can still call another one. Measured in unoptimised builds
/// (`opt-level = 0`) the walk needs about 2 KiB of stack per expression
/// level and about 2.5 KiB per arm of an `else if` chain, so the deepest
/// evaluation (two functions that are each one long chain) costs roughly
/// 490 KiB — under half of a 1 MiB stack.
pub const MAX_EVAL_DEPTH: usize = 192;

/// Evaluation depth charged for sampling a child from inside a program, on
/// top of the depth the program has reached.
///
/// It pays for the frames between the two interpreters (the method call,
/// `Shader::sample`, the nested interpreter's set-up), which measure about
/// 3 KiB in unoptimised builds — a little more than one evaluation level —
/// with a wide margin. With the three levels the smallest sampling program
/// uses itself and the one [`enter_child_sample`] adds, runtime shaders can
/// nest about 19 deep.
pub const NESTED_SAMPLE_COST: usize = 6;

/// Sampling depth up to which an interpreter starts with its full
/// [`MAX_EVAL_DEPTH`].
///
/// The first few composite shaders above a runtime shader (the usual
/// local-matrix or blend wrapper) are free, so that every program the
/// validator accepted — it may need the whole depth — still evaluates
/// below them. They cost well under 1 KiB of stack each.
const TOP_LEVEL_SLACK: usize = 8;

thread_local! {
    /// Step budget published by the interpreter currently sampling a child
    /// on this thread, if any. `Shader::sample` has no parameter through
    /// which a budget could be passed (sampling is synchronous and stays on
    /// the calling thread), so a nested [`Interp::run_function`] picks it up
    /// here instead of starting a fresh budget and writes the steps it has
    /// left back when it finishes.
    static AMBIENT_STEPS: Cell<Option<usize>> = const { Cell::new(None) };

    /// Depth, in evaluation levels, of the shader sampling in progress on
    /// this thread's stack: the levels of the interpreters that are in the
    /// middle of sampling a child, [`NESTED_SAMPLE_COST`] per such child
    /// and one level per [`enter_child_sample`].
    static SAMPLE_DEPTH: Cell<usize> = const { Cell::new(0) };
}

/// Restores [`SAMPLE_DEPTH`] when dropped (also on unwind).
pub struct SampleDepthGuard {
    previous: usize,
}

impl Drop for SampleDepthGuard {
    fn drop(&mut self) {
        SAMPLE_DEPTH.set(self.previous);
    }
}

/// Charge one level of sampling depth for a shader that samples another
/// one (see `sample_with_local_matrix`), until the returned guard is
/// dropped. `None` once [`MAX_EVAL_DEPTH`] is reached: the caller must then
/// not sample (and yields transparent black), which is what keeps
/// arbitrarily nested shaders off the end of the stack.
pub fn enter_child_sample() -> Option<SampleDepthGuard> {
    let previous = SAMPLE_DEPTH.get();
    if previous >= MAX_EVAL_DEPTH {
        return None;
    }
    SAMPLE_DEPTH.set(previous + 1);
    Some(SampleDepthGuard { previous })
}

/// Publishes an interpreter's remaining steps and its depth for the
/// duration of a child sample and restores the previous values when dropped
/// (also on unwind, so a panicking child cannot leave a stale budget behind
/// for unrelated samples on the same thread).
struct AmbientGuard {
    previous_steps: Option<usize>,
    previous_depth: usize,
}

impl AmbientGuard {
    fn publish(steps_left: usize, depth: usize) -> Self {
        Self {
            previous_steps: AMBIENT_STEPS.replace(Some(steps_left)),
            previous_depth: SAMPLE_DEPTH.replace(depth),
        }
    }

    /// Steps left after the child sample, as written back by any nested
    /// interpreter.
    fn steps_left() -> Option<usize> {
        AMBIENT_STEPS.get()
    }
}

impl Drop for AmbientGuard {
    fn drop(&mut self) {
        AMBIENT_STEPS.set(self.previous_steps);
        SAMPLE_DEPTH.set(self.previous_depth);
    }
}

/// One step of the access path of an lvalue.
enum PlaceStep {
    /// A swizzle, as component indices in source order (`.zx` is `[2, 0]`).
    Swizzle(Vec<usize>),
    /// A vector component, matrix column or array element index.
    Index(usize),
}

/// A fully resolved lvalue: a variable plus the path of swizzles and
/// (already evaluated) indices leading to the part being accessed.
///
/// Resolving once and then reading and writing through the same `Place` is
/// what makes `v[i++] += 1.0` evaluate `i++` exactly once.
struct Place<'e> {
    root: &'e str,
    steps: Vec<PlaceStep>,
}

/// Runtime value during `SkSL` evaluation.
#[derive(Debug, Clone)]
pub enum Value {
    /// Absence of a value (from void function returns or uninitialized vars).
    Void,
    /// Boolean scalar.
    Bool(bool),
    /// Signed 32-bit integer scalar.
    Int(i32),
    /// 32-bit float scalar.
    Float(f32),
    /// 2-component float vector.
    Vec2([f32; 2]),
    /// 3-component float vector.
    Vec3([f32; 3]),
    /// 4-component float vector.
    Vec4([f32; 4]),
    /// 2x2 float matrix, column-major.
    Mat2([f32; 4]),
    /// 3x3 float matrix, column-major.
    Mat3([f32; 9]),
    /// 4x4 float matrix, column-major.
    Mat4([f32; 16]),
    /// Fixed-size array of values (uniform arrays). Only indexable.
    Array(Vec<Self>),
}

impl Value {
    /// Coerce to a float scalar. Vectors and matrices collapse to 0.
    pub const fn as_f32(&self) -> f32 {
        match self {
            Self::Float(f) => *f,
            Self::Int(i) => scalar_from_i32(*i),
            Self::Bool(true) => 1.0,
            // Any other shape (including the `Void` a halted evaluation
            // yields) reads as zero. The validator rejects such programs, but
            // evaluating untrusted input must never panic.
            _ => 0.0,
        }
    }

    pub fn as_i32(&self) -> i32 {
        match self {
            Self::Int(i) => *i,
            Self::Float(f) => saturate_to_i32(*f),
            Self::Bool(b) => i32::from(*b),
            // Any other shape (including the `Void` a halted evaluation
            // yields) reads as zero. The validator rejects such programs, but
            // evaluating untrusted input must never panic.
            _ => 0,
        }
    }

    #[allow(dead_code)]
    pub const fn as_vec2(&self) -> [f32; 2] {
        match self {
            Self::Vec2(v) => *v,
            Self::Vec3(v) => [v[0], v[1]],
            Self::Vec4(v) => [v[0], v[1]],
            Self::Float(f) => [*f, *f],
            Self::Int(i) => [scalar_from_i32(*i), scalar_from_i32(*i)],
            // Any other shape (including the `Void` a halted evaluation
            // yields) reads as zero. The validator rejects such programs, but
            // evaluating untrusted input must never panic.
            _ => [0.0, 0.0],
        }
    }

    pub const fn as_vec3(&self) -> [f32; 3] {
        match self {
            Self::Vec3(v) => *v,
            Self::Vec4(v) => [v[0], v[1], v[2]],
            Self::Vec2(v) => [v[0], v[1], 0.0],
            Self::Float(f) => [*f, *f, *f],
            Self::Int(i) => {
                let x = scalar_from_i32(*i);
                [x, x, x]
            }
            // Any other shape (including the `Void` a halted evaluation
            // yields) reads as zero. The validator rejects such programs, but
            // evaluating untrusted input must never panic.
            _ => [0.0, 0.0, 0.0],
        }
    }

    pub const fn as_vec4(&self) -> [f32; 4] {
        match self {
            Self::Vec4(v) => *v,
            Self::Vec3(v) => [v[0], v[1], v[2], 1.0],
            Self::Vec2(v) => [v[0], v[1], 0.0, 1.0],
            Self::Float(f) => [*f, *f, *f, *f],
            Self::Int(i) => {
                let x = scalar_from_i32(*i);
                [x, x, x, x]
            }
            // Any other shape (including the `Void` a halted evaluation
            // yields) reads as zero. The validator rejects such programs, but
            // evaluating untrusted input must never panic.
            _ => [0.0, 0.0, 0.0, 0.0],
        }
    }

    pub fn as_bool(&self) -> bool {
        match self {
            Self::Bool(b) => *b,
            Self::Int(i) => *i != 0,
            Self::Float(f) => *f != 0.0,
            // Any other shape (including the `Void` a halted evaluation
            // yields) reads as zero. The validator rejects such programs, but
            // evaluating untrusted input must never panic.
            _ => false,
        }
    }

    /// Number of scalar components this value contains. Scalars are 1.
    pub const fn component_count(&self) -> usize {
        match self {
            Self::Float(_) | Self::Int(_) | Self::Bool(_) => 1,
            Self::Vec2(_) => 2,
            Self::Vec3(_) => 3,
            Self::Vec4(_) | Self::Mat2(_) => 4,
            Self::Mat3(_) => 9,
            Self::Mat4(_) => 16,
            Self::Void | Self::Array(_) => 0,
        }
    }

    /// Get the nth scalar component.
    pub fn component(&self, i: usize) -> f32 {
        match self {
            Self::Float(f) => {
                if i == 0 {
                    *f
                } else {
                    0.0
                }
            }
            Self::Int(v) => {
                if i == 0 {
                    scalar_from_i32(*v)
                } else {
                    0.0
                }
            }
            Self::Bool(b) => {
                if i == 0 {
                    if *b { 1.0 } else { 0.0 }
                } else {
                    0.0
                }
            }
            Self::Vec2(v) => *v.get(i).unwrap_or(&0.0),
            Self::Vec3(v) => *v.get(i).unwrap_or(&0.0),
            Self::Vec4(v) => *v.get(i).unwrap_or(&0.0),
            Self::Mat2(m) => *m.get(i).unwrap_or(&0.0),
            Self::Mat3(m) => *m.get(i).unwrap_or(&0.0),
            Self::Mat4(m) => *m.get(i).unwrap_or(&0.0),
            Self::Void | Self::Array(_) => 0.0,
        }
    }

    /// Build a vector from N scalar components.
    pub const fn from_components(components: &[f32]) -> Self {
        match components.len() {
            0 => Self::Void,
            2 => Self::Vec2([components[0], components[1]]),
            3 => Self::Vec3([components[0], components[1], components[2]]),
            4 => Self::Vec4([components[0], components[1], components[2], components[3]]),
            _ => Self::Float(components[0]),
        }
    }
}

/// The zero value of a declared type: what a declaration without an
/// initializer (or an `out` parameter) holds before its first write.
pub const fn zero_value(ty: &SkslType) -> Value {
    match ty {
        SkslType::Bool => Value::Bool(false),
        SkslType::Int => Value::Int(0),
        SkslType::Float | SkslType::Half => Value::Float(0.0),
        SkslType::Vec2 | SkslType::Half2 => Value::Vec2([0.0; 2]),
        SkslType::Vec3 | SkslType::Half3 => Value::Vec3([0.0; 3]),
        SkslType::Vec4 | SkslType::Half4 => Value::Vec4([0.0; 4]),
        SkslType::Mat2 => Value::Mat2([0.0; 4]),
        SkslType::Mat3 => Value::Mat3([0.0; 9]),
        SkslType::Mat4 => Value::Mat4([0.0; 16]),
        _ => Value::Void,
    }
}

/// A zero value with the same shape as `v`.
const fn zero_like(v: &Value) -> Value {
    match v {
        Value::Bool(_) => Value::Bool(false),
        Value::Int(_) => Value::Int(0),
        Value::Float(_) => Value::Float(0.0),
        Value::Vec2(_) => Value::Vec2([0.0; 2]),
        Value::Vec3(_) => Value::Vec3([0.0; 3]),
        Value::Vec4(_) => Value::Vec4([0.0; 4]),
        Value::Mat2(_) => Value::Mat2([0.0; 4]),
        Value::Mat3(_) => Value::Mat3([0.0; 9]),
        Value::Mat4(_) => Value::Mat4([0.0; 16]),
        Value::Void | Value::Array(_) => Value::Void,
    }
}

/// Control-flow signal propagated through statement interpretation.
enum ControlFlow {
    /// Continue to the next statement normally.
    Normal,
    /// Return from the current function with a value.
    Return(Value),
    /// Break out of the innermost loop.
    Break,
    /// Continue the innermost loop.
    Continue,
    /// Fragment-shader `discard` — treated as an early return of
    /// transparent black for sampling purposes.
    Discard,
}

/// Read-only parts of an evaluation that outlive a single sample: what a
/// runtime effect and a shader made from it prepare once and every sample
/// then borrows, instead of rebuilding name tables and decoding uniforms per
/// sample.
#[derive(Clone, Copy)]
pub struct SharedEnv<'a> {
    /// Index into `decls` of every user function, by name.
    pub functions: &'a HashMap<String, usize>,
    /// The program's function declarations.
    pub decls: &'a [FnDecl],
    /// Decoded uniform values, by name.
    pub uniforms: &'a HashMap<String, Value>,
    /// Values of the top-level constants, by name.
    pub globals: &'a HashMap<String, Value>,
    /// Child shaders in declaration order.
    pub children: &'a [Arc<dyn Shader>],
    /// Maps child name to its index in `children`.
    pub children_by_name: &'a HashMap<String, usize>,
}

/// Interpreter environment: variable scopes, uniforms, functions, children.
pub struct Interp<'a> {
    /// User-defined functions available for invocation by name.
    pub functions: HashMap<String, &'a FnDecl>,
    /// Uniforms, keyed by name.
    pub uniforms: HashMap<String, Value>,
    /// Child shaders in declaration order.
    pub children: Vec<Arc<dyn Shader>>,
    /// Maps child name to its index in `children`.
    pub children_by_name: HashMap<String, usize>,
    /// Prepared environment consulted after the tables above.
    pub shared: Option<SharedEnv<'a>>,
    /// Scope stack of the function being evaluated, innermost last.
    scopes: Vec<HashMap<String, Value>>,
    /// Remaining evaluation steps for the current top-level invocation.
    steps_left: usize,
    /// Number of user-function calls currently active.
    call_depth: usize,
    /// Current recursion depth of the tree walk.
    eval_depth: usize,
    /// Set by `discard` or by exhausting a resource limit; once set, the
    /// invocation unwinds and yields transparent black.
    halted: bool,
}

impl<'a> Interp<'a> {
    pub fn new() -> Self {
        Self {
            functions: HashMap::new(),
            uniforms: HashMap::new(),
            children: Vec::new(),
            children_by_name: HashMap::new(),
            shared: None,
            scopes: vec![HashMap::new()],
            steps_left: STEP_BUDGET,
            call_depth: 0,
            eval_depth: 0,
            halted: false,
        }
    }

    /// Charge one evaluation step and one level of recursion. Returns
    /// `false` (and halts the invocation) when a limit is exhausted.
    const fn descend(&mut self) -> bool {
        if self.halted {
            return false;
        }
        if self.steps_left == 0 || self.eval_depth >= MAX_EVAL_DEPTH {
            self.halted = true;
            return false;
        }
        self.steps_left -= 1;
        self.eval_depth += 1;
        true
    }

    /// An interpreter over a prepared environment.
    pub fn with_shared(shared: SharedEnv<'a>) -> Self {
        let mut interp = Self::new();
        interp.shared = Some(shared);
        interp
    }

    /// Find a variable, uniform or top-level constant without copying it.
    fn lookup_ref(&self, name: &str) -> Option<&Value> {
        for scope in self.scopes.iter().rev() {
            if let Some(v) = scope.get(name) {
                return Some(v);
            }
        }
        self.uniforms.get(name).or_else(|| {
            let shared = self.shared.as_ref()?;
            shared
                .uniforms
                .get(name)
                .or_else(|| shared.globals.get(name))
        })
    }

    /// Find a user function by name.
    fn function(&self, name: &str) -> Option<&'a FnDecl> {
        self.functions.get(name).copied().or_else(|| {
            let shared = self.shared?;
            shared.decls.get(*shared.functions.get(name)?)
        })
    }

    /// Evaluate a constant expression (the initializer of a top-level
    /// constant) on a fresh budget. `None` if evaluation was halted.
    pub fn eval_constant(&mut self, expr: &Expr) -> Option<Value> {
        self.steps_left = STEP_BUDGET;
        self.eval_depth = 0;
        self.halted = false;
        let value = self.compute_expr(expr);
        if self.halted { None } else { Some(value) }
    }

    fn lookup(&self, name: &str) -> Option<Value> {
        self.lookup_ref(name).cloned()
    }

    fn assign(&mut self, name: &str, value: Value) {
        for scope in self.scopes.iter_mut().rev() {
            if scope.contains_key(name) {
                scope.insert(name.to_string(), value);
                return;
            }
        }
        if let Some(scope) = self.scopes.last_mut() {
            scope.insert(name.to_string(), value);
        }
    }

    fn declare(&mut self, name: &str, value: Value) {
        if let Some(scope) = self.scopes.last_mut() {
            scope.insert(name.to_string(), value);
        }
    }

    fn push_scope(&mut self) {
        self.scopes.push(HashMap::new());
    }

    fn pop_scope(&mut self) {
        self.scopes.pop();
    }

    /// Run a named function with the given argument values.
    ///
    /// A top-level call starts a fresh step budget — unless it runs inside
    /// another interpreter's child sample, in which case it continues on
    /// that interpreter's budget (see [`AmbientGuard`]) — and at the
    /// sampling depth already in use on this thread's stack. If the
    /// invocation is halted (`discard`, or a resource limit), the top-level
    /// result is transparent black.
    pub fn run_function(&mut self, name: &str, args: Vec<Value>) -> Value {
        let Some(func) = self.function(name) else {
            return Value::Void;
        };
        let top_level = self.call_depth == 0;
        let ambient_steps = if top_level { AMBIENT_STEPS.get() } else { None };
        if top_level {
            let depth = SAMPLE_DEPTH.get();
            self.steps_left = ambient_steps.unwrap_or(STEP_BUDGET);
            self.eval_depth = if depth <= TOP_LEVEL_SLACK { 0 } else { depth };
            self.halted = false;
        }
        let (value, _) = self.call_function(func, args);
        if top_level {
            if ambient_steps.is_some() {
                // Report what is left to the interpreter that sampled us.
                AMBIENT_STEPS.set(Some(self.steps_left));
            }
            if self.halted {
                return Value::Vec4([0.0, 0.0, 0.0, 0.0]);
            }
        }
        value
    }

    /// Call a user function with its own lexical scope stack (the callee
    /// sees its parameters, its locals and the uniforms — never the
    /// caller's locals). Returns the function result plus the final values
    /// of its `out`/`inout` parameters as `(parameter index, value)`.
    fn call_function(&mut self, func: &FnDecl, args: Vec<Value>) -> (Value, Vec<(usize, Value)>) {
        if self.halted {
            return (Value::Void, Vec::new());
        }
        if self.call_depth >= MAX_CALL_DEPTH || self.steps_left == 0 {
            self.halted = true;
            return (Value::Void, Vec::new());
        }
        self.steps_left -= 1;

        let mut frame = HashMap::new();
        let mut args = args.into_iter();
        for param in &func.params {
            let value = match (param.qualifier, args.next()) {
                // `out` parameters start zeroed, as do missing arguments.
                (ParamQualifier::Out, _) | (_, None) => zero_value(&param.ty),
                (_, Some(v)) => v,
            };
            frame.insert(param.name.clone(), value);
        }

        let saved = std::mem::replace(&mut self.scopes, vec![frame]);
        self.call_depth += 1;
        let cf = self.run_stmt(&func.body);
        self.call_depth -= 1;

        let mut outs = Vec::new();
        for (i, param) in func.params.iter().enumerate() {
            if matches!(param.qualifier, ParamQualifier::Out | ParamQualifier::InOut)
                && let Some(v) = self.scopes.first().and_then(|s| s.get(&param.name))
            {
                outs.push((i, v.clone()));
            }
        }
        self.scopes = saved;

        let value = match cf {
            ControlFlow::Return(v) => v,
            _ => Value::Void,
        };
        (value, outs)
    }

    /// Run `stmt` in a scope of its own. Used for the bodies of `if`, `for`,
    /// `while` and `do`, so that a body that is a bare declaration (no
    /// braces) cannot overwrite a variable of the enclosing scope — the
    /// validator scopes them the same way.
    fn run_scoped(&mut self, stmt: &Stmt) -> ControlFlow {
        self.push_scope();
        let cf = self.run_stmt(stmt);
        self.pop_scope();
        cf
    }

    fn run_stmt(&mut self, stmt: &Stmt) -> ControlFlow {
        if !self.descend() {
            return ControlFlow::Discard;
        }
        let cf = self.run_stmt_inner(stmt);
        self.eval_depth -= 1;
        if self.halted {
            ControlFlow::Discard
        } else {
            cf
        }
    }

    #[allow(
        clippy::too_many_lines,
        reason = "one match arm per Stmt variant; splitting would obscure the 1:1 correspondence with the AST"
    )]
    fn run_stmt_inner(&mut self, stmt: &Stmt) -> ControlFlow {
        match stmt {
            Stmt::Block(stmts) => {
                self.push_scope();
                let mut cf = ControlFlow::Normal;
                for s in stmts {
                    cf = self.run_stmt(s);
                    if !matches!(cf, ControlFlow::Normal) {
                        break;
                    }
                }
                self.pop_scope();
                cf
            }
            Stmt::Expr(e) => {
                self.compute_expr(e);
                ControlFlow::Normal
            }
            Stmt::Decls(decls) => {
                // Declared into the current scope, one after the other.
                for decl in decls {
                    self.run_stmt(decl);
                }
                ControlFlow::Normal
            }
            Stmt::VarDecl { ty, name, init, .. } => {
                // No initializer: the variable holds a zero of its type.
                let v = init
                    .as_ref()
                    .map_or_else(|| zero_value(ty), |e| self.compute_expr(e));
                self.declare(name, v);
                ControlFlow::Normal
            }
            Stmt::Return(expr) => {
                let v = expr.as_ref().map_or(Value::Void, |e| self.compute_expr(e));
                ControlFlow::Return(v)
            }
            Stmt::Break => ControlFlow::Break,
            Stmt::Continue => ControlFlow::Continue,
            Stmt::Discard => {
                // Discard abandons the whole invocation, even from inside
                // a helper function.
                self.halted = true;
                ControlFlow::Discard
            }
            Stmt::If {
                cond,
                then_branch,
                else_branch,
            } => {
                if self.compute_expr(cond).as_bool() {
                    self.run_scoped(then_branch)
                } else if let Some(eb) = else_branch {
                    self.run_scoped(eb)
                } else {
                    ControlFlow::Normal
                }
            }
            Stmt::For {
                init,
                cond,
                update,
                body,
            } => {
                self.push_scope();
                if let Some(init) = init {
                    let cf = self.run_stmt(init);
                    if let ControlFlow::Return(_) | ControlFlow::Discard = cf {
                        self.pop_scope();
                        return cf;
                    }
                }
                let mut result = ControlFlow::Normal;
                loop {
                    let cond_true = cond.as_ref().is_none_or(|c| self.compute_expr(c).as_bool());
                    if !cond_true {
                        break;
                    }
                    match self.run_scoped(body) {
                        ControlFlow::Normal | ControlFlow::Continue => {}
                        ControlFlow::Break => break,
                        cf @ (ControlFlow::Return(_) | ControlFlow::Discard) => {
                            result = cf;
                            break;
                        }
                    }
                    if let Some(u) = update {
                        self.compute_expr(u);
                    }
                }
                self.pop_scope();
                result
            }
            Stmt::While { cond, body } => {
                let mut result = ControlFlow::Normal;
                // No iteration cap: every pass charges the step budget
                // (the condition at least), and a halted invocation
                // evaluates every condition to false.
                loop {
                    if !self.compute_expr(cond).as_bool() {
                        break;
                    }
                    match self.run_scoped(body) {
                        ControlFlow::Normal | ControlFlow::Continue => {}
                        ControlFlow::Break => break,
                        cf @ (ControlFlow::Return(_) | ControlFlow::Discard) => {
                            result = cf;
                            break;
                        }
                    }
                }
                result
            }
            Stmt::DoWhile { body, cond } => {
                let mut result = ControlFlow::Normal;
                loop {
                    match self.run_scoped(body) {
                        ControlFlow::Normal | ControlFlow::Continue => {}
                        ControlFlow::Break => break,
                        cf @ (ControlFlow::Return(_) | ControlFlow::Discard) => {
                            result = cf;
                            break;
                        }
                    }
                    if !self.compute_expr(cond).as_bool() {
                        break;
                    }
                }
                result
            }
        }
    }

    fn compute_expr(&mut self, expr: &Expr) -> Value {
        if !self.descend() {
            return Value::Void;
        }
        let v = self.compute_expr_inner(expr);
        self.eval_depth -= 1;
        v
    }

    #[allow(
        clippy::too_many_lines,
        reason = "one match arm per Expr variant; splitting would obscure the 1:1 correspondence with the AST"
    )]
    fn compute_expr_inner(&mut self, expr: &Expr) -> Value {
        match expr {
            Expr::IntLit(n) => Value::Int(*n),
            Expr::FloatLit(n) => Value::Float(*n),
            Expr::BoolLit(b) => Value::Bool(*b),
            Expr::Var(name) => self.lookup(name).unwrap_or(Value::Void),
            Expr::Binary { left, op, right } => {
                // Short-circuit logical ops.
                if matches!(op, BinaryOp::And) {
                    let l = self.compute_expr(left);
                    if !l.as_bool() {
                        return Value::Bool(false);
                    }
                    return Value::Bool(self.compute_expr(right).as_bool());
                }
                if matches!(op, BinaryOp::Or) {
                    let l = self.compute_expr(left);
                    if l.as_bool() {
                        return Value::Bool(true);
                    }
                    return Value::Bool(self.compute_expr(right).as_bool());
                }
                let l = self.compute_expr(left);
                let r = self.compute_expr(right);
                apply_binary(*op, &l, &r)
            }
            Expr::Unary { op, expr } => {
                let v = self.compute_expr(expr);
                apply_unary(*op, &v)
            }
            Expr::Call { name, args } => self.eval_call(name, args),
            Expr::MethodCall {
                receiver,
                method,
                args,
            } => self.eval_method_call(receiver, method, args),
            Expr::Constructor { ty, args } => {
                let vals: Vec<Value> = args.iter().map(|a| self.compute_expr(a)).collect();
                construct(ty, &vals)
            }
            Expr::Field { expr, field } => {
                let base = self.compute_expr(expr);
                swizzle(&base, field)
            }
            Expr::Index { expr, index } => {
                // Index a variable in place: evaluating the base as a value
                // would copy a whole (uniform) array for every element read.
                // This also fixes the order: the element is read after the
                // index is evaluated (as `v[i++]` reads in GLSL and WGSL),
                // for vectors and matrices as for arrays.
                if let Expr::Var(name) = expr.as_ref() {
                    let idx = self.compute_expr(index).as_i32();
                    return self
                        .lookup_ref(name)
                        .map_or(Value::Void, |array| index_value(array, idx));
                }
                let base = self.compute_expr(expr);
                let idx = self.compute_expr(index).as_i32();
                index_value(&base, idx)
            }
            Expr::Ternary {
                cond,
                then_expr,
                else_expr,
            } => {
                if self.compute_expr(cond).as_bool() {
                    self.compute_expr(then_expr)
                } else {
                    self.compute_expr(else_expr)
                }
            }
            Expr::Assign { target, value } => self.eval_assign(target, value),
            Expr::CompoundAssign { target, op, value } => {
                self.eval_compound_assign(target, *op, value)
            }
            Expr::PostIncDec { expr, inc } => self.eval_inc_dec(expr, *inc, true),
            Expr::PreIncDec { expr, inc } => self.eval_inc_dec(expr, *inc, false),
        }
    }

    // The helpers below are kept out of line on purpose: `compute_expr_inner`
    // is the function that recurses once per level of the expression tree,
    // so its stack frame should not carry the locals of the less common,
    // more involved expression forms.

    /// Call a user function or a built-in.
    #[inline(never)]
    fn eval_call(&mut self, name: &str, args: &[Expr]) -> Value {
        // User functions first: they shadow built-ins, exactly as the
        // validator resolves them.
        let Some(func) = self.function(name) else {
            let arg_vals: Vec<Value> = args.iter().map(|a| self.compute_expr(a)).collect();
            return call_builtin(name, &arg_vals).unwrap_or(Value::Void);
        };
        let mut arg_vals = Vec::with_capacity(args.len());
        // `out`/`inout` arguments are lvalues: resolve each one once, before
        // the call, and write the parameter back through the same place.
        let mut places: Vec<(usize, Place<'_>)> = Vec::new();
        for (i, arg) in args.iter().enumerate() {
            let by_reference = func.params.get(i).is_some_and(|p| {
                matches!(p.qualifier, ParamQualifier::Out | ParamQualifier::InOut)
            });
            let place = if by_reference {
                self.resolve_place(arg)
            } else {
                None
            };
            if let Some(place) = place {
                arg_vals.push(self.read_place(&place));
                places.push((i, place));
            } else {
                arg_vals.push(self.compute_expr(arg));
            }
        }
        let (value, outs) = self.call_function(func, arg_vals);
        for (i, v) in outs {
            if let Some((_, place)) = places.iter().find(|(param, _)| *param == i) {
                self.write_place(place, v);
            }
        }
        value
    }

    /// `child.eval(coord)`: sample a bound child shader. The returned color
    /// follows the `Shader::sample` premul contract.
    #[inline(never)]
    fn eval_method_call(&mut self, receiver: &Expr, method: &str, args: &[Expr]) -> Value {
        if method != "eval" {
            return Value::Void;
        }
        let Expr::Var(name) = receiver else {
            return Value::Void;
        };
        let shared = self.shared;
        let Some(idx) = self
            .children_by_name
            .get(name.as_str())
            .or_else(|| shared.and_then(|s| s.children_by_name.get(name.as_str())))
            .copied()
        else {
            return Value::Void;
        };
        let coord = args
            .first()
            .map_or(Value::Vec2([0.0, 0.0]), |a| self.compute_expr(a));
        let xy = coord.as_vec2();
        let Some(child) = self
            .children
            .get(idx)
            .or_else(|| shared.and_then(|s| s.children.get(idx)))
        else {
            // Unbound child: transparent black.
            return Value::Vec4([0.0, 0.0, 0.0, 0.0]);
        };
        // A child that is (or contains) a runtime shader continues on this
        // invocation's budget instead of starting a fresh one, and deeper
        // on the stack than this program has got.
        let guard = AmbientGuard::publish(
            self.steps_left,
            self.eval_depth.saturating_add(NESTED_SAMPLE_COST),
        );
        // The child is sampled in the space outside its local matrix, like
        // the children of the built-in composite shaders.
        let c = sample_with_local_matrix(child.as_ref(), xy[0], xy[1]);
        if let Some(steps_left) = AmbientGuard::steps_left() {
            self.steps_left = steps_left;
        }
        drop(guard);
        Value::Vec4([c.r, c.g, c.b, c.a])
    }

    #[inline(never)]
    fn eval_assign(&mut self, target: &Expr, value: &Expr) -> Value {
        let v = self.compute_expr(value);
        if let Some(place) = self.resolve_place(target) {
            self.write_place(&place, v.clone());
        }
        v
    }

    #[inline(never)]
    fn eval_compound_assign(&mut self, target: &Expr, op: BinaryOp, value: &Expr) -> Value {
        let place = self.resolve_place(target);
        let old = match &place {
            Some(place) => self.read_place(place),
            None => self.compute_expr(target),
        };
        let rhs = self.compute_expr(value);
        let new = apply_binary(op, &old, &rhs);
        if let Some(place) = &place {
            self.write_place(place, new.clone());
        }
        new
    }

    /// `x++`, `x--` (`post`) and `++x`, `--x`.
    #[inline(never)]
    fn eval_inc_dec(&mut self, target: &Expr, inc: bool, post: bool) -> Value {
        let place = self.resolve_place(target);
        let old = match &place {
            Some(place) => self.read_place(place),
            None => self.compute_expr(target),
        };
        let one = match &old {
            Value::Int(_) => Value::Int(1),
            _ => Value::Float(1.0),
        };
        let op = if inc { BinaryOp::Add } else { BinaryOp::Sub };
        let new = apply_binary(op, &old, &one);
        if let Some(place) = &place {
            self.write_place(place, new.clone());
        }
        if post { old } else { new }
    }

    /// Resolve an lvalue expression to a [`Place`], evaluating every index
    /// expression in it exactly once. Supports variables narrowed by any
    /// chain of swizzles (`v.x`, `c.rgb`, `c.ba`) and integer indices
    /// (`v[i]`, `m[i]`, `m[i][j]`). Returns `None` for anything else.
    fn resolve_place<'e>(&mut self, target: &'e Expr) -> Option<Place<'e>> {
        match target {
            Expr::Var(name) => Some(Place {
                root: name,
                steps: Vec::new(),
            }),
            Expr::Field { expr, field } => {
                let mut place = self.resolve_place(expr)?;
                let components = field
                    .chars()
                    .map(swizzle_index)
                    .collect::<Option<Vec<usize>>>()?;
                place.steps.push(PlaceStep::Swizzle(components));
                Some(place)
            }
            Expr::Index { expr, index } => {
                let mut place = self.resolve_place(expr)?;
                let idx = self.compute_expr(index).as_i32();
                place
                    .steps
                    .push(PlaceStep::Index(usize::try_from(idx).unwrap_or(usize::MAX)));
                Some(place)
            }
            _ => None,
        }
    }

    /// Current value of a resolved lvalue.
    fn read_place(&self, place: &Place<'_>) -> Value {
        let mut value = self.lookup(place.root).unwrap_or(Value::Void);
        for step in &place.steps {
            value = read_step(&value, step);
        }
        value
    }

    /// Store `value` into a resolved lvalue.
    fn write_place(&mut self, place: &Place<'_>, value: Value) {
        if self.halted {
            return;
        }
        let new = if place.steps.is_empty() {
            value
        } else {
            let root = self.lookup(place.root).unwrap_or(Value::Void);
            store_path(&root, &place.steps, value)
        };
        self.assign(place.root, new);
    }
}

/// Read the part of `base` selected by one path step.
fn read_step(base: &Value, step: &PlaceStep) -> Value {
    match step {
        PlaceStep::Swizzle(components) => {
            let out: Vec<f32> = components.iter().map(|&i| base.component(i)).collect();
            Value::from_components(&out)
        }
        PlaceStep::Index(idx) => index_value_at(base, *idx),
    }
}

/// `base` with the part selected by `steps` replaced by `value`.
fn store_path(base: &Value, steps: &[PlaceStep], value: Value) -> Value {
    let Some((step, rest)) = steps.split_first() else {
        return value;
    };
    let inner = if rest.is_empty() {
        value
    } else {
        store_path(&read_step(base, step), rest, value)
    };
    store_step(base, step, &inner)
}

/// `base` with the part selected by one path step replaced by `value`.
fn store_step(base: &Value, step: &PlaceStep, value: &Value) -> Value {
    let mut comps: Vec<f32> = (0..base.component_count())
        .map(|i| base.component(i))
        .collect();
    match step {
        PlaceStep::Swizzle(components) => {
            // Scatter each source component into the slot named by the
            // corresponding swizzle character.
            for (src_i, &idx) in components.iter().enumerate() {
                if let Some(slot) = comps.get_mut(idx) {
                    *slot = value.component(src_i);
                }
            }
            match base {
                Value::Vec2(_) | Value::Vec3(_) | Value::Vec4(_) => Value::from_components(&comps),
                _ => Value::Float(value.as_f32()),
            }
        }
        PlaceStep::Index(idx) => {
            let idx = *idx;
            if let Some((_, dim)) = mat_slice(base) {
                // `m[i] = column`: overwrite one column, keep the rest.
                if idx < dim {
                    for row in 0..dim {
                        comps[idx * dim + row] = value.component(row);
                    }
                }
                mat_from_elems(dim, &comps)
            } else if vec_width(base) > 0 {
                if let Some(slot) = comps.get_mut(idx) {
                    *slot = value.as_f32();
                }
                Value::from_components(&comps)
            } else if let Value::Array(items) = base {
                let mut items = items.clone();
                if let Some(slot) = items.get_mut(idx) {
                    *slot = value.clone();
                }
                Value::Array(items)
            } else {
                value.clone()
            }
        }
    }
}

fn apply_unary(op: UnaryOp, v: &Value) -> Value {
    match op {
        UnaryOp::Neg => match v {
            Value::Int(i) => Value::Int(i.wrapping_neg()),
            Value::Float(f) => Value::Float(-*f),
            Value::Vec2(a) => Value::Vec2([-a[0], -a[1]]),
            Value::Vec3(a) => Value::Vec3([-a[0], -a[1], -a[2]]),
            Value::Vec4(a) => Value::Vec4([-a[0], -a[1], -a[2], -a[3]]),
            Value::Mat2(m) => Value::Mat2([-m[0], -m[1], -m[2], -m[3]]),
            Value::Mat3(m) => {
                let mut out = [0.0f32; 9];
                for i in 0..9 {
                    out[i] = -m[i];
                }
                Value::Mat3(out)
            }
            Value::Mat4(m) => {
                let mut out = [0.0f32; 16];
                for i in 0..16 {
                    out[i] = -m[i];
                }
                Value::Mat4(out)
            }
            _ => v.clone(),
        },
        UnaryOp::Not => Value::Bool(!v.as_bool()),
        UnaryOp::BitNot => match v {
            Value::Int(i) => Value::Int(!*i),
            _ => v.clone(),
        },
    }
}

/// Apply a binary op with `SkSL`'s broadcast rules.
fn apply_binary(op: BinaryOp, l: &Value, r: &Value) -> Value {
    if matches!(
        op,
        BinaryOp::Eq
            | BinaryOp::NotEq
            | BinaryOp::Lt
            | BinaryOp::LtEq
            | BinaryOp::Gt
            | BinaryOp::GtEq
    ) {
        return apply_cmp(op, l, r);
    }

    // Integer fast path for int-int arithmetic.
    if let (Value::Int(a), Value::Int(b)) = (l, r) {
        return match op {
            BinaryOp::Add => Value::Int(a.wrapping_add(*b)),
            BinaryOp::Sub => Value::Int(a.wrapping_sub(*b)),
            BinaryOp::Mul => Value::Int(a.wrapping_mul(*b)),
            BinaryOp::Div => {
                if *b == 0 {
                    Value::Int(0)
                } else {
                    // wrapping: `i32::MIN / -1` must not panic.
                    Value::Int(a.wrapping_div(*b))
                }
            }
            BinaryOp::Mod => {
                if *b == 0 {
                    Value::Int(0)
                } else {
                    Value::Int(a.wrapping_rem(*b))
                }
            }
            BinaryOp::BitAnd => Value::Int(a & b),
            BinaryOp::BitOr => Value::Int(a | b),
            BinaryOp::BitXor => Value::Int(a ^ b),
            #[allow(
                clippy::cast_sign_loss,
                reason = "GLSL/SkSL shift-amount is taken mod the bit width of the operand; reinterpreting the i32 shift count as u32 bits and letting wrapping_shl/shr mask it matches that semantics"
            )]
            BinaryOp::Shl => Value::Int(a.wrapping_shl(*b as u32)),
            #[allow(
                clippy::cast_sign_loss,
                reason = "GLSL/SkSL shift-amount is taken mod the bit width of the operand; reinterpreting the i32 shift count as u32 bits and letting wrapping_shl/shr mask it matches that semantics"
            )]
            BinaryOp::Shr => Value::Int(a.wrapping_shr(*b as u32)),
            _ => Value::Int(0),
        };
    }

    if matches!(op, BinaryOp::Mul)
        && let Some(v) = mat_mul(l, r)
    {
        return v;
    }

    // Matrix element-wise ops: mat±mat, mat·scalar, scalar·mat, mat/scalar…
    if let Some(v) = matrix_elementwise_op(op, l, r) {
        return v;
    }

    let lw = vec_width(l);
    let rw = vec_width(r);
    let width = lw.max(rw);

    if width == 0 {
        let a = l.as_f32();
        let b = r.as_f32();
        return scalar_op(op, a, b);
    }

    let lc = broadcast(l, width);
    let rc = broadcast(r, width);
    let mut out = [0.0f32; 4];
    for i in 0..width {
        out[i] = match scalar_op(op, lc[i], rc[i]) {
            Value::Float(f) => f,
            _ => 0.0,
        };
    }
    match width {
        2 => Value::Vec2([out[0], out[1]]),
        3 => Value::Vec3([out[0], out[1], out[2]]),
        4 => Value::Vec4([out[0], out[1], out[2], out[3]]),
        _ => Value::Float(out[0]),
    }
}

const fn vec_width(v: &Value) -> usize {
    match v {
        Value::Vec2(_) => 2,
        Value::Vec3(_) => 3,
        Value::Vec4(_) => 4,
        _ => 0,
    }
}

fn broadcast(v: &Value, width: usize) -> [f32; 4] {
    let mut out = [0.0f32; 4];
    match v {
        Value::Vec2(a) => {
            out[0] = a[0];
            out[1] = a[1];
        }
        Value::Vec3(a) => {
            out[..3].copy_from_slice(a);
        }
        Value::Vec4(a) => {
            out.copy_from_slice(a);
        }
        _ => {
            let x = v.as_f32();
            for slot in out.iter_mut().take(width) {
                *slot = x;
            }
        }
    }
    out
}

fn scalar_op(op: BinaryOp, a: f32, b: f32) -> Value {
    // Float division and modulo by zero follow IEEE 754 (±inf / NaN),
    // matching GPU and SkSL semantics — no special-casing to 0.
    match op {
        BinaryOp::Add => Value::Float(a + b),
        BinaryOp::Sub => Value::Float(a - b),
        BinaryOp::Mul => Value::Float(a * b),
        BinaryOp::Div => Value::Float(a / b),
        BinaryOp::Mod => Value::Float((a / b).floor().mul_add(-b, a)),
        _ => Value::Float(0.0),
    }
}

fn apply_cmp(op: BinaryOp, l: &Value, r: &Value) -> Value {
    if matches!(op, BinaryOp::Eq | BinaryOp::NotEq) {
        let eq = values_equal(l, r);
        return Value::Bool(if matches!(op, BinaryOp::Eq) { eq } else { !eq });
    }
    if let (Value::Int(a), Value::Int(b)) = (l, r) {
        // Compare integers exactly; f32 loses precision above 2^24.
        return Value::Bool(match op {
            BinaryOp::Lt => a < b,
            BinaryOp::LtEq => a <= b,
            BinaryOp::Gt => a > b,
            BinaryOp::GtEq => a >= b,
            _ => false,
        });
    }
    let a = l.as_f32();
    let b = r.as_f32();
    let res = match op {
        BinaryOp::Lt => a < b,
        BinaryOp::LtEq => a <= b,
        BinaryOp::Gt => a > b,
        BinaryOp::GtEq => a >= b,
        _ => false,
    };
    Value::Bool(res)
}

#[allow(
    clippy::float_cmp,
    reason = "implements SkSL's `==` operator, which is exact equality on GLSL vector/scalar types, not a tolerance comparison"
)]
fn values_equal(l: &Value, r: &Value) -> bool {
    match (l, r) {
        (Value::Bool(a), Value::Bool(b)) => a == b,
        (Value::Int(a), Value::Int(b)) => a == b,
        (Value::Vec2(a), Value::Vec2(b)) => a == b,
        (Value::Vec3(a), Value::Vec3(b)) => a == b,
        (Value::Vec4(a), Value::Vec4(b)) | (Value::Mat2(a), Value::Mat2(b)) => a == b,
        (Value::Mat3(a), Value::Mat3(b)) => a == b,
        (Value::Mat4(a), Value::Mat4(b)) => a == b,
        _ => l.as_f32() == r.as_f32(),
    }
}

/// View a matrix value as (elements, dimension).
fn mat_slice(v: &Value) -> Option<(&[f32], usize)> {
    match v {
        Value::Mat2(m) => Some((&m[..], 2)),
        Value::Mat3(m) => Some((&m[..], 3)),
        Value::Mat4(m) => Some((&m[..], 4)),
        _ => None,
    }
}

/// Build a matrix value of dimension `dim` from elements.
fn mat_from_elems(dim: usize, elems: &[f32]) -> Value {
    match dim {
        2 => {
            let mut out = [0.0f32; 4];
            out.copy_from_slice(&elems[..4]);
            Value::Mat2(out)
        }
        3 => {
            let mut out = [0.0f32; 9];
            out.copy_from_slice(&elems[..9]);
            Value::Mat3(out)
        }
        _ => {
            let mut out = [0.0f32; 16];
            out.copy_from_slice(&elems[..16]);
            Value::Mat4(out)
        }
    }
}

/// Element-wise matrix arithmetic: mat±mat and mat/mat (component-wise per
/// GLSL), plus mat op scalar and scalar op mat for + - * /.
/// Linear-algebra multiplication (mat·mat, mat·vec, vec·mat) lives in
/// `mat_mul`.
#[allow(
    clippy::many_single_char_names,
    reason = "faithful linear-algebra code; l/r/a/b/n/m/s follow standard matrix-math notation"
)]
fn matrix_elementwise_op(op: BinaryOp, l: &Value, r: &Value) -> Option<Value> {
    if !matches!(
        op,
        BinaryOp::Add | BinaryOp::Sub | BinaryOp::Mul | BinaryOp::Div
    ) {
        return None;
    }
    let scalar_of = |v: &Value| -> Option<f32> {
        match v {
            Value::Float(f) => Some(*f),
            Value::Int(i) => Some(scalar_from_i32(*i)),
            _ => None,
        }
    };
    let apply = |a: f32, b: f32| -> f32 {
        match op {
            BinaryOp::Add => a + b,
            BinaryOp::Sub => a - b,
            BinaryOp::Mul => a * b,
            _ => a / b,
        }
    };
    match (mat_slice(l), mat_slice(r)) {
        (Some((a, n)), Some((b, m))) if n == m => {
            // mat·mat linear-algebra multiply is handled by mat_mul before
            // we get here; +, -, / are component-wise.
            if matches!(op, BinaryOp::Mul) {
                return None;
            }
            let elems: Vec<f32> = a.iter().zip(b.iter()).map(|(&x, &y)| apply(x, y)).collect();
            Some(mat_from_elems(n, &elems))
        }
        (Some((a, n)), None) => {
            let s = scalar_of(r)?;
            let elems: Vec<f32> = a.iter().map(|&x| apply(x, s)).collect();
            Some(mat_from_elems(n, &elems))
        }
        (None, Some((b, m))) => {
            let s = scalar_of(l)?;
            let elems: Vec<f32> = b.iter().map(|&x| apply(s, x)).collect();
            Some(mat_from_elems(m, &elems))
        }
        _ => None,
    }
}

/// Matrix multiplication: mat * mat, mat * vec, vec * mat.
#[allow(
    clippy::many_single_char_names,
    reason = "faithful linear-algebra code; l/r/v/m/a/b/x/y/z/w/s/j/k follow standard matrix-math notation"
)]
fn mat_mul(l: &Value, r: &Value) -> Option<Value> {
    match (l, r) {
        (Value::Vec2(v), Value::Mat2(m)) => {
            // Row-vector times matrix: out[j] = dot(v, column_j).
            let x = v[0].mul_add(m[0], v[1] * m[1]);
            let y = v[0].mul_add(m[2], v[1] * m[3]);
            Some(Value::Vec2([x, y]))
        }
        (Value::Vec3(v), Value::Mat3(m)) => {
            let mut out = [0.0f32; 3];
            for (j, slot) in out.iter_mut().enumerate() {
                *slot = v[2].mul_add(m[j * 3 + 2], v[0].mul_add(m[j * 3], v[1] * m[j * 3 + 1]));
            }
            Some(Value::Vec3(out))
        }
        (Value::Vec4(v), Value::Mat4(m)) => {
            let mut out = [0.0f32; 4];
            for (j, slot) in out.iter_mut().enumerate() {
                *slot = v[3].mul_add(
                    m[j * 4 + 3],
                    v[2].mul_add(m[j * 4 + 2], v[0].mul_add(m[j * 4], v[1] * m[j * 4 + 1])),
                );
            }
            Some(Value::Vec4(out))
        }
        (Value::Mat2(m), Value::Vec2(v)) => {
            let x = m[0].mul_add(v[0], m[2] * v[1]);
            let y = m[1].mul_add(v[0], m[3] * v[1]);
            Some(Value::Vec2([x, y]))
        }
        (Value::Mat3(m), Value::Vec3(v)) => {
            let x = m[6].mul_add(v[2], m[0].mul_add(v[0], m[3] * v[1]));
            let y = m[7].mul_add(v[2], m[1].mul_add(v[0], m[4] * v[1]));
            let z = m[8].mul_add(v[2], m[2].mul_add(v[0], m[5] * v[1]));
            Some(Value::Vec3([x, y, z]))
        }
        (Value::Mat4(m), Value::Vec4(v)) => {
            let x = m[12].mul_add(v[3], m[8].mul_add(v[2], m[0].mul_add(v[0], m[4] * v[1])));
            let y = m[13].mul_add(v[3], m[9].mul_add(v[2], m[1].mul_add(v[0], m[5] * v[1])));
            let z = m[14].mul_add(v[3], m[10].mul_add(v[2], m[2].mul_add(v[0], m[6] * v[1])));
            let w = m[15].mul_add(v[3], m[11].mul_add(v[2], m[3].mul_add(v[0], m[7] * v[1])));
            Some(Value::Vec4([x, y, z, w]))
        }
        (Value::Mat2(a), Value::Mat2(b)) => {
            let mut out = [0.0f32; 4];
            for col in 0..2 {
                for row in 0..2 {
                    let mut s = 0.0;
                    for k in 0..2 {
                        s = a[k * 2 + row].mul_add(b[col * 2 + k], s);
                    }
                    out[col * 2 + row] = s;
                }
            }
            Some(Value::Mat2(out))
        }
        (Value::Mat3(a), Value::Mat3(b)) => {
            let mut out = [0.0f32; 9];
            for col in 0..3 {
                for row in 0..3 {
                    let mut s = 0.0;
                    for k in 0..3 {
                        s = a[k * 3 + row].mul_add(b[col * 3 + k], s);
                    }
                    out[col * 3 + row] = s;
                }
            }
            Some(Value::Mat3(out))
        }
        (Value::Mat4(a), Value::Mat4(b)) => {
            let mut out = [0.0f32; 16];
            for col in 0..4 {
                for row in 0..4 {
                    let mut s = 0.0;
                    for k in 0..4 {
                        s = a[k * 4 + row].mul_add(b[col * 4 + k], s);
                    }
                    out[col * 4 + row] = s;
                }
            }
            Some(Value::Mat4(out))
        }
        _ => None,
    }
}

fn index_value(v: &Value, i: i32) -> Value {
    index_value_at(v, usize::try_from(i).unwrap_or(usize::MAX))
}

fn index_value_at(v: &Value, idx: usize) -> Value {
    match v {
        Value::Vec2(a) => Value::Float(*a.get(idx).unwrap_or(&0.0)),
        Value::Vec3(a) => Value::Float(*a.get(idx).unwrap_or(&0.0)),
        Value::Vec4(a) => Value::Float(*a.get(idx).unwrap_or(&0.0)),
        Value::Mat2(m) => {
            if idx < 2 {
                Value::Vec2([m[idx * 2], m[idx * 2 + 1]])
            } else {
                Value::Vec2([0.0, 0.0])
            }
        }
        Value::Mat3(m) => {
            if idx < 3 {
                Value::Vec3([m[idx * 3], m[idx * 3 + 1], m[idx * 3 + 2]])
            } else {
                Value::Vec3([0.0, 0.0, 0.0])
            }
        }
        Value::Mat4(m) => {
            if idx < 4 {
                Value::Vec4([m[idx * 4], m[idx * 4 + 1], m[idx * 4 + 2], m[idx * 4 + 3]])
            } else {
                Value::Vec4([0.0, 0.0, 0.0, 0.0])
            }
        }
        // Out-of-range array reads yield a zero element, like the
        // out-of-range vector and matrix reads above.
        Value::Array(items) => items
            .get(idx)
            .cloned()
            .unwrap_or_else(|| items.first().map_or(Value::Void, zero_like)),
        _ => Value::Void,
    }
}

const fn swizzle_index(c: char) -> Option<usize> {
    match c {
        'x' | 'r' | 's' => Some(0),
        'y' | 'g' | 't' => Some(1),
        'z' | 'b' | 'p' => Some(2),
        'w' | 'a' | 'q' => Some(3),
        _ => None,
    }
}

fn swizzle(base: &Value, field: &str) -> Value {
    let chars: Vec<char> = field.chars().collect();
    let mut out = Vec::with_capacity(chars.len());
    for c in &chars {
        if let Some(idx) = swizzle_index(*c) {
            out.push(base.component(idx));
        } else {
            return Value::Void;
        }
    }
    Value::from_components(&out)
}

fn flatten_components(vals: &[Value]) -> Vec<f32> {
    let mut comps = Vec::new();
    for v in vals {
        for i in 0..v.component_count() {
            comps.push(v.component(i));
        }
    }
    comps
}

fn construct(ty: &SkslType, args: &[Value]) -> Value {
    let want = match ty {
        SkslType::Float | SkslType::Half => 1,
        SkslType::Int => return Value::Int(args.first().map_or(0, Value::as_i32)),
        SkslType::Bool => return Value::Bool(args.first().is_some_and(Value::as_bool)),
        SkslType::Vec2 | SkslType::Half2 => 2,
        SkslType::Vec3 | SkslType::Half3 => 3,
        SkslType::Vec4 | SkslType::Half4 | SkslType::Mat2 => 4,
        SkslType::Mat3 => 9,
        SkslType::Mat4 => 16,
        _ => return args.first().cloned().unwrap_or(Value::Void),
    };

    // Splat a single scalar across all N components.
    if args.len() == 1 && args[0].component_count() == 1 && want >= 2 {
        let x = args[0].as_f32();
        return match ty {
            SkslType::Vec2 | SkslType::Half2 => Value::Vec2([x, x]),
            SkslType::Vec3 | SkslType::Half3 => Value::Vec3([x, x, x]),
            SkslType::Vec4 | SkslType::Half4 => Value::Vec4([x, x, x, x]),
            SkslType::Mat2 => Value::Mat2([x, 0.0, 0.0, x]),
            SkslType::Mat3 => Value::Mat3([x, 0.0, 0.0, 0.0, x, 0.0, 0.0, 0.0, x]),
            SkslType::Mat4 => Value::Mat4([
                x, 0.0, 0.0, 0.0, 0.0, x, 0.0, 0.0, 0.0, 0.0, x, 0.0, 0.0, 0.0, 0.0, x,
            ]),
            _ => Value::Float(x),
        };
    }

    let mut comps = flatten_components(args);
    // vec4(vec3) defaults the alpha slot to 1.0 by convention.
    if want == 4 && comps.len() == 3 {
        comps.push(1.0);
    }
    while comps.len() < want {
        comps.push(0.0);
    }

    match ty {
        SkslType::Float | SkslType::Half => Value::Float(comps[0]),
        SkslType::Vec2 | SkslType::Half2 => Value::Vec2([comps[0], comps[1]]),
        SkslType::Vec3 | SkslType::Half3 => Value::Vec3([comps[0], comps[1], comps[2]]),
        SkslType::Vec4 | SkslType::Half4 => Value::Vec4([comps[0], comps[1], comps[2], comps[3]]),
        SkslType::Mat2 => {
            let mut out = [0.0f32; 4];
            out.copy_from_slice(&comps[..4]);
            Value::Mat2(out)
        }
        SkslType::Mat3 => {
            let mut out = [0.0f32; 9];
            out.copy_from_slice(&comps[..9]);
            Value::Mat3(out)
        }
        SkslType::Mat4 => {
            let mut out = [0.0f32; 16];
            out.copy_from_slice(&comps[..16]);
            Value::Mat4(out)
        }
        _ => Value::Void,
    }
}

/// Apply a unary f32 -> f32 per component.
fn map1(v: &Value, f: impl Fn(f32) -> f32) -> Value {
    match v {
        Value::Float(x) => Value::Float(f(*x)),
        Value::Int(i) => Value::Float(f(scalar_from_i32(*i))),
        Value::Vec2(a) => Value::Vec2([f(a[0]), f(a[1])]),
        Value::Vec3(a) => Value::Vec3([f(a[0]), f(a[1]), f(a[2])]),
        Value::Vec4(a) => Value::Vec4([f(a[0]), f(a[1]), f(a[2]), f(a[3])]),
        _ => v.clone(),
    }
}

/// Apply a binary f32 x f32 -> f32 per component with scalar broadcast.
fn map2(a: &Value, b: &Value, f: impl Fn(f32, f32) -> f32) -> Value {
    let width = vec_width(a).max(vec_width(b));
    if width == 0 {
        return Value::Float(f(a.as_f32(), b.as_f32()));
    }
    let aa = broadcast(a, width);
    let bb = broadcast(b, width);
    let mut out = [0.0f32; 4];
    for i in 0..width {
        out[i] = f(aa[i], bb[i]);
    }
    match width {
        2 => Value::Vec2([out[0], out[1]]),
        3 => Value::Vec3([out[0], out[1], out[2]]),
        4 => Value::Vec4([out[0], out[1], out[2], out[3]]),
        _ => Value::Float(out[0]),
    }
}

/// Apply a ternary function per component with scalar broadcast.
fn map3(a: &Value, b: &Value, c: &Value, f: impl Fn(f32, f32, f32) -> f32) -> Value {
    let width = vec_width(a).max(vec_width(b)).max(vec_width(c));
    if width == 0 {
        return Value::Float(f(a.as_f32(), b.as_f32(), c.as_f32()));
    }
    let aa = broadcast(a, width);
    let bb = broadcast(b, width);
    let cc = broadcast(c, width);
    let mut out = [0.0f32; 4];
    for i in 0..width {
        out[i] = f(aa[i], bb[i], cc[i]);
    }
    match width {
        2 => Value::Vec2([out[0], out[1]]),
        3 => Value::Vec3([out[0], out[1], out[2]]),
        4 => Value::Vec4([out[0], out[1], out[2], out[3]]),
        _ => Value::Float(out[0]),
    }
}

/// Integer overloads of the built-ins that have them (`abs`, `sign`, `min`,
/// `max`, `clamp`). Applies only when every argument is an `int`, so the
/// result stays an `int` as the validator promises.
fn call_int_builtin(name: &str, args: &[Value]) -> Option<Value> {
    let ints: Vec<i32> = args
        .iter()
        .map(|v| match v {
            Value::Int(i) => Some(*i),
            _ => None,
        })
        .collect::<Option<_>>()?;
    match (name, ints.as_slice()) {
        ("abs", [a]) => Some(Value::Int(a.wrapping_abs())),
        ("sign", [a]) => Some(Value::Int(a.signum())),
        ("min", [a, b]) => Some(Value::Int(*a.min(b))),
        ("max", [a, b]) => Some(Value::Int(*a.max(b))),
        ("clamp", [x, lo, hi]) => Some(Value::Int((*x).max(*lo).min(*hi))),
        _ => None,
    }
}

/// Dispatch to a built-in function. Returns None if the name isn't a known
/// builtin, allowing the caller to fall through to user-defined functions.
#[allow(
    clippy::too_many_lines,
    clippy::many_single_char_names,
    reason = "one match arm per SkSL builtin function name; splitting would obscure the exhaustive builtin dispatch table. Bindings i/n/d/k/etc. follow GLSL's own builtin parameter names (e.g. reflect(I, N), refract(I, N, eta))"
)]
fn call_builtin(name: &str, args: &[Value]) -> Option<Value> {
    if let Some(v) = call_int_builtin(name, args) {
        return Some(v);
    }
    match name {
        "abs" => args.first().map(|v| map1(v, f32::abs)),
        "sign" => args.first().map(|v| {
            map1(v, |x| {
                if x > 0.0 {
                    1.0
                } else if x < 0.0 {
                    -1.0
                } else {
                    0.0
                }
            })
        }),
        "floor" => args.first().map(|v| map1(v, f32::floor)),
        "ceil" => args.first().map(|v| map1(v, f32::ceil)),
        "fract" => args.first().map(|v| map1(v, |x| x - x.floor())),
        "sin" => args.first().map(|v| map1(v, f32::sin)),
        "cos" => args.first().map(|v| map1(v, f32::cos)),
        "tan" => args.first().map(|v| map1(v, f32::tan)),
        "asin" => args.first().map(|v| map1(v, f32::asin)),
        "acos" => args.first().map(|v| map1(v, f32::acos)),
        "atan" => {
            if args.len() == 2 {
                Some(map2(&args[0], &args[1], f32::atan2))
            } else {
                args.first().map(|v| map1(v, f32::atan))
            }
        }
        "atan2" => {
            if args.len() == 2 {
                Some(map2(&args[0], &args[1], f32::atan2))
            } else {
                None
            }
        }
        "exp" => args.first().map(|v| map1(v, f32::exp)),
        "exp2" => args.first().map(|v| map1(v, f32::exp2)),
        "log" => args.first().map(|v| map1(v, f32::ln)),
        "log2" => args.first().map(|v| map1(v, f32::log2)),
        "sqrt" => args.first().map(|v| map1(v, f32::sqrt)),
        "inversesqrt" => args.first().map(|v| map1(v, |x| 1.0 / x.sqrt())),
        "pow" => {
            if args.len() == 2 {
                Some(map2(&args[0], &args[1], f32::powf))
            } else {
                None
            }
        }
        "mod" => {
            if args.len() == 2 {
                // Same definition (and IEEE behaviour for a zero divisor:
                // NaN) as the `%` operator on floats.
                Some(map2(&args[0], &args[1], |a, b| {
                    (a / b).floor().mul_add(-b, a)
                }))
            } else {
                None
            }
        }
        "min" => {
            if args.len() == 2 {
                Some(map2(&args[0], &args[1], f32::min))
            } else {
                None
            }
        }
        "max" => {
            if args.len() == 2 {
                Some(map2(&args[0], &args[1], f32::max))
            } else {
                None
            }
        }
        "clamp" => {
            if args.len() == 3 {
                Some(map3(&args[0], &args[1], &args[2], |x, lo, hi| {
                    x.max(lo).min(hi)
                }))
            } else {
                None
            }
        }
        "mix" => {
            if args.len() == 3 {
                Some(map3(&args[0], &args[1], &args[2], |a, b, t| {
                    t.mul_add(b - a, a)
                }))
            } else {
                None
            }
        }
        "step" => {
            if args.len() == 2 {
                Some(map2(
                    &args[0],
                    &args[1],
                    |edge, x| {
                        if x < edge { 0.0 } else { 1.0 }
                    },
                ))
            } else {
                None
            }
        }
        "smoothstep" => {
            if args.len() == 3 {
                Some(map3(&args[0], &args[1], &args[2], |e0, e1, x| {
                    let t = ((x - e0) / (e1 - e0)).clamp(0.0, 1.0);
                    t * t * 2.0f32.mul_add(-t, 3.0)
                }))
            } else {
                None
            }
        }
        "length" => args.first().map(|v| {
            let w = vec_width(v);
            if w == 0 {
                Value::Float(v.as_f32().abs())
            } else {
                let a = broadcast(v, w);
                let s: f32 = a.iter().take(w).map(|&x| x * x).sum();
                Value::Float(s.sqrt())
            }
        }),
        "distance" => {
            if args.len() == 2 {
                let diff = apply_binary(BinaryOp::Sub, &args[0], &args[1]);
                call_builtin("length", &[diff])
            } else {
                None
            }
        }
        "dot" => {
            if args.len() == 2 {
                let w = vec_width(&args[0]).max(vec_width(&args[1]));
                if w == 0 {
                    Some(Value::Float(args[0].as_f32() * args[1].as_f32()))
                } else {
                    let a = broadcast(&args[0], w);
                    let b = broadcast(&args[1], w);
                    let mut s = 0.0;
                    for i in 0..w {
                        s = a[i].mul_add(b[i], s);
                    }
                    Some(Value::Float(s))
                }
            } else {
                None
            }
        }
        "cross" => {
            if args.len() == 2 {
                let a = args[0].as_vec3();
                let b = args[1].as_vec3();
                Some(Value::Vec3([
                    a[1].mul_add(b[2], -(a[2] * b[1])),
                    a[2].mul_add(b[0], -(a[0] * b[2])),
                    a[0].mul_add(b[1], -(a[1] * b[0])),
                ]))
            } else {
                None
            }
        }
        "normalize" => args.first().map(|v| {
            let w = vec_width(v);
            if w == 0 {
                let x = v.as_f32();
                Value::Float(if x == 0.0 {
                    0.0
                } else if x > 0.0 {
                    1.0
                } else {
                    -1.0
                })
            } else {
                let a = broadcast(v, w);
                let s: f32 = a.iter().take(w).map(|&x| x * x).sum();
                let len = s.sqrt();
                let mut out = [0.0f32; 4];
                if len > 0.0 {
                    for (slot, x) in out.iter_mut().zip(a.iter()).take(w) {
                        *slot = x / len;
                    }
                }
                match w {
                    2 => Value::Vec2([out[0], out[1]]),
                    3 => Value::Vec3([out[0], out[1], out[2]]),
                    4 => Value::Vec4([out[0], out[1], out[2], out[3]]),
                    _ => Value::Float(out[0]),
                }
            }
        }),
        "reflect" => {
            if args.len() == 2 {
                let i = &args[0];
                let n = &args[1];
                let d = call_builtin("dot", &[n.clone(), i.clone()])?;
                let k = apply_binary(BinaryOp::Mul, &Value::Float(2.0), &d);
                let kn = apply_binary(BinaryOp::Mul, &k, n);
                Some(apply_binary(BinaryOp::Sub, i, &kn))
            } else {
                None
            }
        }
        "refract" => {
            if args.len() == 3 {
                let i = &args[0];
                let n = &args[1];
                let eta = args[2].as_f32();
                let d = call_builtin("dot", &[n.clone(), i.clone()])?.as_f32();
                let k = (eta * eta).mul_add(-d.mul_add(-d, 1.0), 1.0);
                if k < 0.0 {
                    let w = vec_width(i);
                    return Some(match w {
                        2 => Value::Vec2([0.0, 0.0]),
                        3 => Value::Vec3([0.0, 0.0, 0.0]),
                        4 => Value::Vec4([0.0, 0.0, 0.0, 0.0]),
                        _ => Value::Float(0.0),
                    });
                }
                let eta_i = apply_binary(BinaryOp::Mul, &Value::Float(eta), i);
                let scale = Value::Float(eta.mul_add(d, k.sqrt()));
                let scaled_n = apply_binary(BinaryOp::Mul, &scale, n);
                Some(apply_binary(BinaryOp::Sub, &eta_i, &scaled_n))
            } else {
                None
            }
        }
        "radians" => args.first().map(|v| map1(v, f32::to_radians)),
        "degrees" => args.first().map(|v| map1(v, f32::to_degrees)),
        // Free-standing type coercion helpers. These appear as calls rather
        // than Constructor nodes when the source names are treated as idents
        // (e.g. `float(x)` inside an expression that reused a variable name).
        "float" => args.first().map(|v| Value::Float(v.as_f32())),
        "int" => args.first().map(|v| Value::Int(v.as_i32())),
        "bool" => args.first().map(|v| Value::Bool(v.as_bool())),
        _ => None,
    }
}

#[cfg(test)]
#[allow(
    clippy::float_cmp,
    reason = "tests assert exact expected interpreter output values, not tolerance comparisons"
)]
mod tests {
    use super::*;
    use crate::sksl::Parser;

    fn run_main(source: &str, arg: Value) -> Value {
        let mut parser = Parser::new(source);
        let program = parser.parse_program().unwrap();
        let mut interp = Interp::new();
        for f in &program.functions {
            interp.functions.insert(f.name.clone(), f);
        }
        interp.run_function("main", vec![arg])
    }

    // --- Conformance regression tests (Task 3) ---

    #[test]
    fn multi_component_swizzle_assignment() {
        // `c.rgb *= 0.5` must work for any swizzle lvalue.
        let v = run_main(
            r"
            vec4 main(vec2 coord) {
                vec4 c = vec4(1.0, 0.8, 0.6, 1.0);
                c.rgb *= 0.5;
                return c;
            }
            ",
            Value::Vec2([0.0, 0.0]),
        );
        let out = v.as_vec4();
        assert!((out[0] - 0.5).abs() < 1e-5, "r halved, got {}", out[0]);
        assert!((out[1] - 0.4).abs() < 1e-5, "g halved, got {}", out[1]);
        assert!((out[2] - 0.3).abs() < 1e-5, "b halved, got {}", out[2]);
        assert!((out[3] - 1.0).abs() < 1e-5, "a untouched, got {}", out[3]);
    }

    #[test]
    fn multi_component_swizzle_assignment_shuffled() {
        // Swizzle writes must land in the right slots even out of order.
        let v = run_main(
            r"
            vec4 main(vec2 coord) {
                vec4 c = vec4(0.0);
                c.ba = vec2(0.25, 0.75);
                return c;
            }
            ",
            Value::Vec2([0.0, 0.0]),
        );
        let out = v.as_vec4();
        assert!((out[2] - 0.25).abs() < 1e-5, "b, got {}", out[2]);
        assert!((out[3] - 0.75).abs() < 1e-5, "a, got {}", out[3]);
        assert_eq!(out[0], 0.0);
        assert_eq!(out[1], 0.0);
    }

    #[test]
    fn matrix_plus_matrix() {
        let v = run_main(
            r"
            vec4 main(vec2 coord) {
                mat2 a = mat2(1.0, 2.0, 3.0, 4.0);
                mat2 b = mat2(0.5, 0.5, 0.5, 0.5);
                mat2 c = a + b;
                return vec4(c[0].x, c[0].y, c[1].x, c[1].y);
            }
            ",
            Value::Vec2([0.0, 0.0]),
        );
        assert_eq!(v.as_vec4(), [1.5, 2.5, 3.5, 4.5]);
    }

    #[test]
    fn matrix_minus_matrix() {
        let v = run_main(
            r"
            vec4 main(vec2 coord) {
                mat2 a = mat2(1.0, 2.0, 3.0, 4.0);
                mat2 c = a - mat2(1.0, 1.0, 1.0, 1.0);
                return vec4(c[0].x, c[0].y, c[1].x, c[1].y);
            }
            ",
            Value::Vec2([0.0, 0.0]),
        );
        assert_eq!(v.as_vec4(), [0.0, 1.0, 2.0, 3.0]);
    }

    #[test]
    fn matrix_times_scalar_both_orders() {
        let v = run_main(
            r"
            vec4 main(vec2 coord) {
                mat2 a = mat2(1.0, 2.0, 3.0, 4.0);
                mat2 b = a * 2.0;
                mat2 c = 0.5 * a;
                return vec4(b[0].x, b[1].y, c[0].x, c[1].y);
            }
            ",
            Value::Vec2([0.0, 0.0]),
        );
        assert_eq!(v.as_vec4(), [2.0, 8.0, 0.5, 2.0]);
    }

    #[test]
    fn vector_times_matrix() {
        // Row-vector times matrix: (v * M)[i] = dot(v, M[i]) (column i).
        let v = run_main(
            r"
            vec4 main(vec2 coord) {
                mat2 m = mat2(1.0, 2.0, 3.0, 4.0);
                vec2 v = vec2(1.0, 1.0) * m;
                return vec4(v.x, v.y, 0.0, 1.0);
            }
            ",
            Value::Vec2([0.0, 0.0]),
        );
        let out = v.as_vec4();
        // columns are (1,2) and (3,4): dot((1,1),(1,2)) = 3, dot((1,1),(3,4)) = 7
        assert_eq!(out[0], 3.0);
        assert_eq!(out[1], 7.0);
    }

    #[test]
    fn matrix_times_vector() {
        let v = run_main(
            r"
            vec4 main(vec2 coord) {
                mat2 m = mat2(1.0, 2.0, 3.0, 4.0);
                vec2 v = m * vec2(1.0, 1.0);
                return vec4(v.x, v.y, 0.0, 1.0);
            }
            ",
            Value::Vec2([0.0, 0.0]),
        );
        let out = v.as_vec4();
        // M*v: rows dotted with v: (1*1 + 3*1, 2*1 + 4*1) = (4, 6)
        assert_eq!(out[0], 4.0);
        assert_eq!(out[1], 6.0);
    }

    #[test]
    fn float_division_by_zero_is_ieee() {
        let v = run_main(
            r"
            vec4 main(vec2 coord) {
                float pos = 1.0 / 0.0;
                float neg = -1.0 / 0.0;
                float nan = 0.0 / 0.0;
                return vec4(pos, neg, nan, 1.0);
            }
            ",
            Value::Vec2([0.0, 0.0]),
        );
        let out = v.as_vec4();
        assert!(
            out[0].is_infinite() && out[0] > 0.0,
            "1/0 = +inf, got {}",
            out[0]
        );
        assert!(
            out[1].is_infinite() && out[1] < 0.0,
            "-1/0 = -inf, got {}",
            out[1]
        );
        assert!(out[2].is_nan(), "0/0 = NaN, got {}", out[2]);
    }

    #[test]
    fn float_mod_by_zero_is_nan() {
        let v = run_main(
            "vec4 main(vec2 c) { float m = mod(1.0, 0.0); float n = 1.0 % 0.0; return vec4(m, n, 0.0, 1.0); }",
            Value::Vec2([0.0, 0.0]),
        );
        let out = v.as_vec4();
        assert!(out[1].is_nan(), "1.0 % 0.0 must be NaN, got {}", out[1]);
        // The builtin used to special-case a zero divisor to 0.
        assert!(out[0].is_nan(), "mod(1.0, 0.0) must be NaN, got {}", out[0]);
        // Both agree for ordinary operands, including negative ones.
        let v = run_main(
            "vec4 main(vec2 c) { return vec4(mod(7.5, 2.0), 7.5 % 2.0, mod(-1.0, 3.0), -1.0 % 3.0); }",
            Value::Vec2([0.0, 0.0]),
        );
        assert_eq!(v.as_vec4(), [1.5, 1.5, 2.0, 2.0]);
    }

    #[test]
    fn bitwise_ops_parse_with_glsl_precedence() {
        let v = run_main(
            r"
            vec4 main(vec2 coord) {
                int a = 6 & 3;        // 2
                int b = 6 ^ 3;        // 5
                int c = 1 << 2 | 1;   // shifts bind tighter than |: 5
                int d = 4 >> 1 + 1;   // shifts below additive: 4 >> 2 = 1
                return vec4(float(a), float(b), float(c), float(d));
            }
            ",
            Value::Vec2([0.0, 0.0]),
        );
        assert_eq!(v.as_vec4(), [2.0, 5.0, 5.0, 1.0]);
    }

    #[test]
    fn bitwise_chain_precedence() {
        // & above ^ above |: 6 & 3 ^ 5 | 8 == ((6 & 3) ^ 5) | 8 == 15
        let v = run_main(
            "vec4 main(vec2 c) { int x = 6 & 3 ^ 5 | 8; return vec4(float(x), 0.0, 0.0, 1.0); }",
            Value::Vec2([0.0, 0.0]),
        );
        assert_eq!(v.as_vec4()[0], 15.0);
    }

    #[test]
    fn half_scalar_constructor() {
        let v = run_main(
            "vec4 main(vec2 c) { return vec4(half(0.5), 0.0, 0.0, 1.0); }",
            Value::Vec2([0.0, 0.0]),
        );
        assert!((v.as_vec4()[0] - 0.5).abs() < 1e-5);
    }

    #[test]
    fn constant_return() {
        let v = run_main(
            "vec4 main(vec2 c) { return vec4(1.0, 0.5, 0.25, 1.0); }",
            Value::Vec2([0.0, 0.0]),
        );
        assert_eq!(v.as_vec4(), [1.0, 0.5, 0.25, 1.0]);
    }

    #[test]
    fn arithmetic_and_swizzle() {
        let v = run_main(
            "vec4 main(vec2 c) { vec2 uv = c * 2.0 + vec2(0.1, 0.2); return vec4(uv.x, uv.y, 0.0, 1.0); }",
            Value::Vec2([0.5, 0.25]),
        );
        let out = v.as_vec4();
        assert!((out[0] - 1.1).abs() < 1e-5);
        assert!((out[1] - 0.7).abs() < 1e-5);
    }

    #[test]
    fn if_statement() {
        let v = run_main(
            "vec4 main(vec2 c) { if (c.x > 0.5) { return vec4(1.0, 0.0, 0.0, 1.0); } return vec4(0.0, 1.0, 0.0, 1.0); }",
            Value::Vec2([0.8, 0.0]),
        );
        assert_eq!(v.as_vec4(), [1.0, 0.0, 0.0, 1.0]);
    }

    #[test]
    fn for_loop_sum() {
        let v = run_main(
            r"
            vec4 main(vec2 c) {
                float sum = 0.0;
                for (int i = 0; i < 4; i = i + 1) {
                    sum = sum + 0.25;
                }
                return vec4(sum, 0.0, 0.0, 1.0);
            }
            ",
            Value::Vec2([0.0, 0.0]),
        );
        let out = v.as_vec4();
        assert!((out[0] - 1.0).abs() < 1e-5);
    }

    #[test]
    fn builtin_mix() {
        let v = run_main(
            "vec4 main(vec2 c) { return mix(vec4(0.0), vec4(1.0), 0.25); }",
            Value::Vec2([0.0, 0.0]),
        );
        let out = v.as_vec4();
        assert!((out[0] - 0.25).abs() < 1e-5);
        assert!((out[3] - 0.25).abs() < 1e-5);
    }

    #[test]
    fn builtin_length() {
        let v = run_main(
            "vec4 main(vec2 c) { float l = length(vec2(3.0, 4.0)); return vec4(l, 0.0, 0.0, 1.0); }",
            Value::Vec2([0.0, 0.0]),
        );
        assert!((v.as_vec4()[0] - 5.0).abs() < 1e-5);
    }

    #[test]
    fn filter_color_inverts() {
        let v = run_main(
            "vec4 main(vec4 color) { return vec4(1.0 - color.x, 1.0 - color.y, 1.0 - color.z, color.w); }",
            Value::Vec4([0.2, 0.3, 0.4, 1.0]),
        );
        let out = v.as_vec4();
        assert!((out[0] - 0.8).abs() < 1e-5);
        assert!((out[1] - 0.7).abs() < 1e-5);
        assert!((out[2] - 0.6).abs() < 1e-5);
        assert!((out[3] - 1.0).abs() < 1e-5);
    }

    #[test]
    fn compound_assign_and_swizzle_write() {
        let v = run_main(
            r"
            vec4 main(vec2 c) {
                vec4 col = vec4(0.0, 0.0, 0.0, 1.0);
                col.x = 0.5;
                col.y += 0.25;
                col.z = col.x * 2.0;
                return col;
            }
            ",
            Value::Vec2([0.0, 0.0]),
        );
        let out = v.as_vec4();
        assert!((out[0] - 0.5).abs() < 1e-5);
        assert!((out[1] - 0.25).abs() < 1e-5);
        assert!((out[2] - 1.0).abs() < 1e-5);
        assert!((out[3] - 1.0).abs() < 1e-5);
    }

    #[test]
    fn ternary_and_clamp() {
        let v = run_main(
            r"
            vec4 main(vec2 c) {
                float x = c.x > 0.5 ? 1.0 : 0.0;
                float y = clamp(c.y, 0.2, 0.8);
                return vec4(x, y, 0.0, 1.0);
            }
            ",
            Value::Vec2([0.7, 0.1]),
        );
        let out = v.as_vec4();
        assert!((out[0] - 1.0).abs() < 1e-5);
        assert!((out[1] - 0.2).abs() < 1e-5);
    }

    #[test]
    fn mat2_times_vec2() {
        let v = run_main(
            r"
            vec4 main(vec2 c) {
                mat2 m = mat2(1.0, 0.0, 0.0, 1.0);
                vec2 r = m * vec2(2.0, 3.0);
                return vec4(r.x, r.y, 0.0, 1.0);
            }
            ",
            Value::Vec2([0.0, 0.0]),
        );
        let out = v.as_vec4();
        assert!((out[0] - 2.0).abs() < 1e-5);
        assert!((out[1] - 3.0).abs() < 1e-5);
    }

    #[test]
    fn user_function_call() {
        let v = run_main(
            r"
            float square(float x) { return x * x; }
            vec4 main(vec2 c) {
                float s = square(c.x);
                return vec4(s, 0.0, 0.0, 1.0);
            }
            ",
            Value::Vec2([0.5, 0.0]),
        );
        assert!((v.as_vec4()[0] - 0.25).abs() < 1e-5);
    }
    // --- Regression tests for the full-code-review findings ---

    #[test]
    fn int_min_divided_by_minus_one_wraps_instead_of_panicking() {
        let v = run_main(
            r"
            vec4 main(vec2 c) {
                int lo = 1 << 31;
                int q = lo / -1;
                int r = lo % -1;
                int n = -lo;
                return vec4(float(q), float(r), float(n), 1.0);
            }
            ",
            Value::Vec2([0.0, 0.0]),
        );
        let min = -2_147_483_648.0_f32;
        assert_eq!(v.as_vec4(), [min, 0.0, min, 1.0]);
    }

    #[test]
    fn declaration_without_initializer_is_zero_of_its_type() {
        // Used to store Void: the swizzle writes then turned `c` into a
        // scalar (debug builds panicked) and the result was white.
        let v = run_main(
            r"
            vec4 main(vec2 p) {
                vec4 c;
                c.rgb = vec3(1.0, 0.5, 0.25);
                c.a = 0.5;
                float f;
                f += 2.0;
                int i;
                i++;
                mat2 m;
                return c + vec4(f + float(i) + m[1].y) * 0.0 + vec4(0.0, 0.0, 0.0, f - 2.0);
            }
            ",
            Value::Vec2([0.0, 0.0]),
        );
        assert_eq!(v.as_vec4(), [1.0, 0.5, 0.25, 0.5]);
    }

    #[test]
    fn matrix_column_and_element_assignment_keep_the_matrix() {
        // `m[1] = v` used to replace the whole matrix with the vector.
        let v = run_main(
            r"
            vec4 main(vec2 c) {
                mat2 m = mat2(1.0);
                m[1] = vec2(5.0, 6.0);
                m[0][1] = 9.0;
                return vec4(m[0].x, m[0].y, m[1].x, m[1].y);
            }
            ",
            Value::Vec2([0.0, 0.0]),
        );
        assert_eq!(v.as_vec4(), [1.0, 9.0, 5.0, 6.0]);
    }

    #[test]
    fn matrix_equality_compares_elements() {
        // Used to be always-true in release and a panic in debug.
        let v = run_main(
            r"
            vec4 main(vec2 c) {
                float a = mat2(1.0) == mat2(2.0) ? 1.0 : 0.0;
                float b = mat2(1.0) == mat2(1.0) ? 1.0 : 0.0;
                float d = mat3(1.0) != mat3(1.0) ? 1.0 : 0.0;
                return vec4(a, b, d, 1.0);
            }
            ",
            Value::Vec2([0.0, 0.0]),
        );
        assert_eq!(v.as_vec4(), [0.0, 1.0, 0.0, 1.0]);
    }

    #[test]
    fn float_equality_is_exact() {
        // Used to be an absolute-epsilon compare: 1e-8 == 0.0 was true
        // and inf == inf was false.
        let v = run_main(
            r"
            vec4 main(vec2 c) {
                float tiny = 0.00000001 == 0.0 ? 1.0 : 0.0;
                float inf = 1.0 / 0.0;
                float same = inf == inf ? 1.0 : 0.0;
                float big = 16777217 > 16777216 ? 1.0 : 0.0;
                return vec4(tiny, same, big, 1.0);
            }
            ",
            Value::Vec2([0.0, 0.0]),
        );
        assert_eq!(v.as_vec4(), [0.0, 1.0, 1.0, 1.0]);
    }

    #[test]
    fn out_and_inout_parameters_are_written_back() {
        let v = run_main(
            r"
            void set(out float x, inout vec2 v, float plain) {
                x = x + 1.0;
                v.y = v.y * 2.0;
                plain = 100.0;
            }
            vec4 main(vec2 c) {
                float y = 7.0;
                vec4 w = vec4(1.0, 2.0, 3.0, 4.0);
                float p = 5.0;
                set(y, w.zw, p);
                return vec4(y, w.z, w.w, p);
            }
            ",
            Value::Vec2([0.0, 0.0]),
        );
        // `out` starts from zero (not the caller's 7.0); `inout` starts
        // from the caller's value; a plain parameter is not written back.
        assert_eq!(v.as_vec4(), [1.0, 3.0, 8.0, 5.0]);
    }

    #[test]
    fn calls_are_lexically_scoped() {
        // The callee must see the uniform `k`, not the caller's local `k`.
        let source = r"
            float f() { return k; }
            vec4 main(vec2 c) {
                float k = 0.5;
                float fromCallee = f();
                return vec4(fromCallee, k, 0.0, 1.0);
            }
        ";
        let program = Parser::new(source).parse_program().unwrap();
        let mut interp = Interp::new();
        for f in &program.functions {
            interp.functions.insert(f.name.clone(), f);
        }
        interp.uniforms.insert("k".to_string(), Value::Float(3.0));
        let v = interp.run_function("main", vec![Value::Vec2([0.0, 0.0])]);
        assert_eq!(v.as_vec4(), [3.0, 0.5, 0.0, 1.0]);
    }

    #[test]
    fn user_function_shadows_builtin() {
        // The validator resolves user functions first; so must we.
        let v = run_main(
            r"
            float step(float a, float b) { return 42.0; }
            vec4 main(vec2 c) { return vec4(step(0.0, 1.0), 0.0, 0.0, 1.0); }
            ",
            Value::Vec2([0.0, 0.0]),
        );
        assert_eq!(v.as_vec4()[0], 42.0);
    }

    #[test]
    fn integer_builtins_stay_integers() {
        let v = run_main(
            r"
            vec4 main(vec2 c) {
                int a = abs(-7) / 2;
                int b = max(3, 9) / 2;
                int d = clamp(11, 0, 5) / 2;
                int e = sign(-4) + min(1, 2);
                return vec4(float(a), float(b), float(d), float(e));
            }
            ",
            Value::Vec2([0.0, 0.0]),
        );
        assert_eq!(v.as_vec4(), [3.0, 4.0, 2.0, 0.0]);
    }

    #[test]
    fn nested_loops_share_one_step_budget() {
        // 10^12 iterations if each loop only had its own cap. Must halt
        // promptly and yield transparent black.
        let start = std::time::Instant::now();
        let v = run_main(
            r"
            vec4 main(vec2 c) {
                float s = 0.0;
                for (int i = 0; i < 10000; i++) {
                    for (int j = 0; j < 10000; j++) {
                        for (int k = 0; k < 10000; k++) { s += 1.0; }
                    }
                }
                return vec4(s, 1.0, 1.0, 1.0);
            }
            ",
            Value::Vec2([0.0, 0.0]),
        );
        assert_eq!(v.as_vec4(), [0.0, 0.0, 0.0, 0.0]);
        assert!(start.elapsed() < crate::time_bound(60));
    }

    #[test]
    fn budget_is_per_invocation() {
        // A halted invocation must not poison the next one.
        let source = r"
            vec4 main(vec2 c) {
                float s = 0.0;
                if (c.x > 0.5) {
                    while (true) { while (true) { s += 1.0; } }
                }
                return vec4(1.0, 0.5, 0.25, 1.0);
            }
        ";
        let program = Parser::new(source).parse_program().unwrap();
        let mut interp = Interp::new();
        for f in &program.functions {
            interp.functions.insert(f.name.clone(), f);
        }
        let halted = interp.run_function("main", vec![Value::Vec2([1.0, 0.0])]);
        assert_eq!(halted.as_vec4(), [0.0, 0.0, 0.0, 0.0]);
        let fine = interp.run_function("main", vec![Value::Vec2([0.0, 0.0])]);
        assert_eq!(fine.as_vec4(), [1.0, 0.5, 0.25, 1.0]);
    }

    #[test]
    fn unvalidated_recursion_halts_instead_of_overflowing_the_stack() {
        let v = run_main(
            r"
            float f(float x) { return f(x) + 1.0; }
            vec4 main(vec2 c) { return vec4(f(1.0), 1.0, 1.0, 1.0); }
            ",
            Value::Vec2([0.0, 0.0]),
        );
        assert_eq!(v.as_vec4(), [0.0, 0.0, 0.0, 0.0]);
    }

    #[test]
    fn discard_in_helper_discards_the_whole_invocation() {
        // Used to become the helper's return value (a vec4 in a float slot).
        let v = run_main(
            r"
            float f(float x) { if (x > 0.0) { discard; } return 1.0; }
            vec4 main(vec2 c) { return vec4(f(c.x), 1.0, 1.0, 1.0); }
            ",
            Value::Vec2([1.0, 0.0]),
        );
        assert_eq!(v.as_vec4(), [0.0, 0.0, 0.0, 0.0]);
    }

    #[test]
    fn array_values_index_and_out_of_range_reads_zero() {
        let source = "vec4 main(vec2 c) { return vec4(k[0], k[2], k[7], k[-1]); }";
        let program = Parser::new(source).parse_program().unwrap();
        let mut interp = Interp::new();
        for f in &program.functions {
            interp.functions.insert(f.name.clone(), f);
        }
        interp.uniforms.insert(
            "k".to_string(),
            Value::Array(vec![
                Value::Float(1.0),
                Value::Float(2.0),
                Value::Float(3.0),
            ]),
        );
        let v = interp.run_function("main", vec![Value::Vec2([0.0, 0.0])]);
        assert_eq!(v.as_vec4(), [1.0, 3.0, 0.0, 0.0]);
    }

    #[test]
    fn lvalue_index_expressions_are_evaluated_once() {
        // `v[i++] += 1.0` used to read v[0], then evaluate `i++` again and
        // write v[1], leaving i == 2.
        let v = run_main(
            r"
            vec4 main(vec2 c) {
                vec4 v = vec4(0.0);
                int i = 0;
                v[i++] += 1.0;
                return vec4(v.x, v.y, float(i), 1.0);
            }
            ",
            Value::Vec2([0.0, 0.0]),
        );
        assert_eq!(v.as_vec4(), [1.0, 0.0, 1.0, 1.0]);

        // Increment / decrement through an index with a side effect.
        let v = run_main(
            r"
            vec4 main(vec2 c) {
                vec4 v = vec4(10.0, 20.0, 30.0, 40.0);
                int i = 1;
                float before = v[i++]++;
                float after = --v[i++];
                return vec4(before, after, v.y + v.z, float(i));
            }
            ",
            Value::Vec2([0.0, 0.0]),
        );
        // before = 20 (v.y becomes 21); after = 29 (v.z becomes 29); i == 3.
        assert_eq!(v.as_vec4(), [20.0, 29.0, 50.0, 3.0]);

        // `out` / `inout` arguments: read and written back through one place.
        let v = run_main(
            r"
            void bump(inout float x, out float y) { x += 5.0; y = 7.0; }
            vec4 main(vec2 c) {
                vec4 v = vec4(1.0, 2.0, 3.0, 4.0);
                int i = 0;
                bump(v[i++], v[i++]);
                return vec4(v.x, v.y, v.z, float(i));
            }
            ",
            Value::Vec2([0.0, 0.0]),
        );
        assert_eq!(v.as_vec4(), [6.0, 7.0, 3.0, 2.0]);

        // Nested places: a matrix element through column and swizzle.
        let v = run_main(
            r"
            vec4 main(vec2 c) {
                mat2 m = mat2(1.0, 2.0, 3.0, 4.0);
                int i = 0;
                m[i++].y *= 10.0;
                m[i][0] -= 1.0;
                return vec4(m[0].x, m[0].y, m[1].x, m[1].y + float(i));
            }
            ",
            Value::Vec2([0.0, 0.0]),
        );
        assert_eq!(v.as_vec4(), [1.0, 20.0, 2.0, 5.0]);
    }

    #[test]
    fn unbraced_bodies_get_their_own_scope() {
        // A bare declaration as an `if` / loop body used to overwrite the
        // variable of the same name in the enclosing scope (the validator
        // scopes the body, so it accepted the program).
        let v = run_main(
            r"
            vec4 main(vec2 c) {
                float x = 1.0;
                float y = 2.0;
                float z = 3.0;
                float w = 4.0;
                int n = 0;
                if (c.x >= 0.0) float x = 50.0;
                if (c.x < 0.0) n = 1; else float y = 60.0;
                while (n < 1) float z = 70.0 + float(n++);
                do float w = 80.0; while (n++ < 2);
                for (int k = 0; k < 2; k++) float x = 90.0;
                return vec4(x, y, z, w);
            }
            ",
            Value::Vec2([0.0, 0.0]),
        );
        assert_eq!(v.as_vec4(), [1.0, 2.0, 3.0, 4.0]);
    }

    #[test]
    fn prefix_chains_and_precedence_evaluate_like_glsl() {
        let v = run_main(
            r"
            vec4 main(vec2 c) {
                int i = 5;
                int a = - ++i;            // i = 6, a = -6
                float b = - - 2.0;
                bool t = !!true && 10 - 4 - 3 == 3 || false;
                int d = 2 + 3 * 4 - 20 / 5 % 3;   // 2 + 12 - (4 % 3) = 13
                return vec4(float(a), b, t ? 1.0 : 0.0, float(d + i));
            }
            ",
            Value::Vec2([0.0, 0.0]),
        );
        assert_eq!(v.as_vec4(), [-6.0, 2.0, 1.0, 19.0]);
    }

    #[test]
    fn array_elements_can_be_read_without_copying_the_array() {
        // Indexing a uniform array used to clone the whole array per read.
        let source = r"
            vec4 main(vec2 c) {
                float s = 0.0;
                for (int i = 0; i < 4; i++) { s += k[i] * k[3 - i]; }
                return vec4(s, k[1], k[9], k[-2]);
            }
        ";
        let program = Parser::new(source).parse_program().unwrap();
        let mut interp = Interp::new();
        for f in &program.functions {
            interp.functions.insert(f.name.clone(), f);
        }
        interp.uniforms.insert(
            "k".to_string(),
            Value::Array(vec![
                Value::Float(1.0),
                Value::Float(2.0),
                Value::Float(3.0),
                Value::Float(4.0),
            ]),
        );
        let v = interp.run_function("main", vec![Value::Vec2([0.0, 0.0])]);
        // 1*4 + 2*3 + 3*2 + 4*1 = 20; out-of-range reads are zero.
        assert_eq!(v.as_vec4(), [20.0, 2.0, 0.0, 0.0]);
    }
}
