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
//! - Loops are capped at `10_000` iterations to prevent runaway evaluation
//!
//! Resource limits (the program text is untrusted input):
//! - One invocation may evaluate at most [`STEP_BUDGET`] statements and
//!   expressions in total, across all loops and calls
//! - Calls nest at most [`MAX_CALL_DEPTH`] deep and evaluation recursion at
//!   most [`MAX_EVAL_DEPTH`] deep
//!
//! Exhausting a limit halts the invocation, which then yields transparent
//! black exactly like `discard`.

use crate::shader::Shader;
use crate::sksl::{BinaryOp, Expr, FnDecl, ParamQualifier, SkslType, Stmt, UnaryOp};
use skia_rs_core::cast::{saturate_to_i32, scalar_from_i32};
use std::collections::HashMap;
use std::sync::Arc;

/// Maximum loop iterations. Prevents runaway evaluation if a shader
/// contains an unbounded loop or a mistake in the update expression.
const LOOP_LIMIT: usize = 10_000;

/// Total number of statements and expressions a single top-level
/// invocation may evaluate. `LOOP_LIMIT` alone bounds each loop statement
/// separately, so nested loops would otherwise multiply.
pub const STEP_BUDGET: usize = 1_000_000;

/// Maximum depth of nested user-function calls. The validator rejects
/// recursion, so this is defence in depth for unvalidated programs.
pub const MAX_CALL_DEPTH: usize = 32;

/// Maximum recursion depth of the tree walk itself (statements plus
/// expressions, summed over the active call chain).
pub const MAX_EVAL_DEPTH: usize = 256;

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

impl Interp<'_> {
    pub fn new() -> Self {
        Self {
            functions: HashMap::new(),
            uniforms: HashMap::new(),
            children: Vec::new(),
            children_by_name: HashMap::new(),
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

    fn lookup(&self, name: &str) -> Option<Value> {
        for scope in self.scopes.iter().rev() {
            if let Some(v) = scope.get(name) {
                return Some(v.clone());
            }
        }
        self.uniforms.get(name).cloned()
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
    /// A top-level call starts a fresh step budget. If the invocation is
    /// halted (`discard`, or a resource limit), the top-level result is
    /// transparent black.
    pub fn run_function(&mut self, name: &str, args: Vec<Value>) -> Value {
        let Some(func) = self.functions.get(name).copied() else {
            return Value::Void;
        };
        let top_level = self.call_depth == 0;
        if top_level {
            self.steps_left = STEP_BUDGET;
            self.eval_depth = 0;
            self.halted = false;
        }
        let (value, _) = self.call_function(func, args);
        if top_level && self.halted {
            return Value::Vec4([0.0, 0.0, 0.0, 0.0]);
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
            if matches!(param.qualifier, ParamQualifier::Out | ParamQualifier::InOut) {
                if let Some(v) = self.scopes.first().and_then(|s| s.get(&param.name)) {
                    outs.push((i, v.clone()));
                }
            }
        }
        self.scopes = saved;

        let value = match cf {
            ControlFlow::Return(v) => v,
            _ => Value::Void,
        };
        (value, outs)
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
            Stmt::VarDecl { ty, name, init } => {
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
                    self.run_stmt(then_branch)
                } else if let Some(eb) = else_branch {
                    self.run_stmt(eb)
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
                for _ in 0..LOOP_LIMIT {
                    let cond_true = cond.as_ref().is_none_or(|c| self.compute_expr(c).as_bool());
                    if !cond_true {
                        break;
                    }
                    match self.run_stmt(body) {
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
                for _ in 0..LOOP_LIMIT {
                    if !self.compute_expr(cond).as_bool() {
                        break;
                    }
                    match self.run_stmt(body) {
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
                for _ in 0..LOOP_LIMIT {
                    match self.run_stmt(body) {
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
            Expr::Call { name, args } => {
                let arg_vals: Vec<Value> = args.iter().map(|a| self.compute_expr(a)).collect();
                // User functions first: they shadow built-ins, exactly as
                // the validator resolves them.
                if let Some(func) = self.functions.get(name.as_str()).copied() {
                    let (value, outs) = self.call_function(func, arg_vals);
                    // Copy `out`/`inout` parameters back into the caller's
                    // argument lvalues.
                    for (i, v) in outs {
                        if let Some(target) = args.get(i) {
                            self.assign_to(target, v);
                        }
                    }
                    return value;
                }
                call_builtin(name, &arg_vals).unwrap_or(Value::Void)
            }
            Expr::MethodCall {
                receiver,
                method,
                args,
            } => {
                // `child.eval(coord)` samples a bound child shader. The
                // returned color follows the Shader::sample premul contract.
                if method == "eval" {
                    if let Expr::Var(name) = receiver.as_ref() {
                        if let Some(&idx) = self.children_by_name.get(name.as_str()) {
                            let coord = args
                                .first()
                                .map_or(Value::Vec2([0.0, 0.0]), |a| self.compute_expr(a));
                            let xy = coord.as_vec2();
                            if let Some(child) = self.children.get(idx) {
                                let c = child.sample(xy[0], xy[1]);
                                return Value::Vec4([c.r, c.g, c.b, c.a]);
                            }
                            // Unbound child: transparent black.
                            return Value::Vec4([0.0, 0.0, 0.0, 0.0]);
                        }
                    }
                }
                Value::Void
            }
            Expr::Constructor { ty, args } => {
                let vals: Vec<Value> = args.iter().map(|a| self.compute_expr(a)).collect();
                construct(ty, &vals)
            }
            Expr::Field { expr, field } => {
                let base = self.compute_expr(expr);
                swizzle(&base, field)
            }
            Expr::Index { expr, index } => {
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
            Expr::Assign { target, value } => {
                let v = self.compute_expr(value);
                self.assign_to(target, v.clone());
                v
            }
            Expr::CompoundAssign { target, op, value } => {
                let old = self.compute_expr(target);
                let rhs = self.compute_expr(value);
                let new = apply_binary(*op, &old, &rhs);
                self.assign_to(target, new.clone());
                new
            }
            Expr::PostIncDec { expr, inc } => {
                let old = self.compute_expr(expr);
                let one = match &old {
                    Value::Int(_) => Value::Int(1),
                    _ => Value::Float(1.0),
                };
                let op = if *inc { BinaryOp::Add } else { BinaryOp::Sub };
                let new = apply_binary(op, &old, &one);
                self.assign_to(expr, new);
                old
            }
            Expr::PreIncDec { expr, inc } => {
                let old = self.compute_expr(expr);
                let one = match &old {
                    Value::Int(_) => Value::Int(1),
                    _ => Value::Float(1.0),
                };
                let op = if *inc { BinaryOp::Add } else { BinaryOp::Sub };
                let new = apply_binary(op, &old, &one);
                self.assign_to(expr, new.clone());
                new
            }
        }
    }

    /// Write `value` into an lvalue expression. Supports Var targets, swizzle
    /// writes of any component count (e.g. `v.x = 0.5`, `c.rgb *= 0.5`,
    /// `c.ba = vec2(...)`), and integer index writes.
    fn assign_to(&mut self, target: &Expr, value: Value) {
        if self.halted {
            return;
        }
        match target {
            Expr::Var(name) => self.assign(name, value),
            Expr::Field { expr, field } => {
                let base = self.compute_expr(expr);
                let mut comps: Vec<f32> = (0..base.component_count())
                    .map(|i| base.component(i))
                    .collect();
                // Scatter each source component into the slot named by the
                // corresponding swizzle character.
                for (src_i, ch) in field.chars().enumerate() {
                    if let Some(idx) = swizzle_index(ch) {
                        if idx < comps.len() {
                            comps[idx] = value.component(src_i);
                        }
                    } else {
                        return; // not a swizzle lvalue
                    }
                }
                let new = match &base {
                    Value::Vec2(_) => Value::Vec2([comps[0], comps[1]]),
                    Value::Vec3(_) => Value::Vec3([comps[0], comps[1], comps[2]]),
                    Value::Vec4(_) => Value::Vec4([comps[0], comps[1], comps[2], comps[3]]),
                    _ => Value::Float(value.as_f32()),
                };
                self.assign_to(expr, new);
            }
            Expr::Index { expr, index } => {
                let idx_i32 = self.compute_expr(index).as_i32();
                let idx = usize::try_from(idx_i32).unwrap_or(usize::MAX);
                let base = self.compute_expr(expr);
                let mut comps: Vec<f32> = (0..base.component_count())
                    .map(|i| base.component(i))
                    .collect();
                let new = if let Some((_, dim)) = mat_slice(&base) {
                    // `m[i] = column`: overwrite one column, keep the rest.
                    if idx < dim {
                        for row in 0..dim {
                            comps[idx * dim + row] = value.component(row);
                        }
                    }
                    mat_from_elems(dim, &comps)
                } else if vec_width(&base) > 0 {
                    if idx < comps.len() {
                        comps[idx] = value.as_f32();
                    }
                    Value::from_components(&comps)
                } else {
                    value
                };
                self.assign_to(expr, new);
            }
            _ => {
                // Unsupported lvalue form.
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

    if matches!(op, BinaryOp::Mul) {
        if let Some(v) = mat_mul(l, r) {
            return v;
        }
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
    let idx = usize::try_from(i).unwrap_or(usize::MAX);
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
                Some(map2(&args[0], &args[1], |a, b| {
                    if b == 0.0 {
                        0.0
                    } else {
                        (a / b).floor().mul_add(-b, a)
                    }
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
        assert!(start.elapsed() < std::time::Duration::from_secs(60));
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
}
