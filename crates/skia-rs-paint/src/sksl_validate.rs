//! Semantic validation for `SkSL` programs.
//!
//! The [`crate::sksl`] module produces a syntactic AST, nothing more.
//! That AST will happily describe programs that reference undeclared
//! variables, pass three floats to a function that expects one, or
//! return a `vec2` from a function that promised `vec4`. The GPU
//! backends used to find these issues only at codegen (sometimes as
//! a confusing `naga` error) and the software interpreter generally
//! did not find them at all, silently producing zero values.
//!
//! This module walks the parsed [`SkslProgram`] and performs a small
//! but useful type-check:
//!
//! - Variable scope resolution (nested scopes + shadowing rules)
//! - Undeclared variable detection
//! - Binary/unary operator type compatibility for scalars and vectors
//! - Function call arity and argument-type matching (user functions
//!   and a curated list of SkSL/GLSL built-ins)
//! - Return type matches the declared function signature
//! - `if`/`while`/`for`/`do-while` conditions are `bool`
//! - Uniforms and child-shader references resolve at call sites
//! - Swizzle accesses are within the base vector's component count and
//!   yield the right result type
//!
//! ## Explicit non-goals
//!
//! - **Custom structs** — struct declarations parse, but struct-typed
//!   values are rejected ([`ValidationError::Unsupported`]) because the
//!   interpreter cannot evaluate them.
//! - **Overload resolution** — `SkSL` allows multiple functions with the
//!   same name but different parameter types. The parser does not
//!   support this (the [`SkslProgram::functions`] vector is a flat
//!   name->decl map), so the validator doesn't either. Built-ins are
//!   checked against the argument shapes the interpreter implements.
//! - **Implicit numeric conversions other than literal coercion** — as in
//!   `SkSL`, an integer *literal* (or an expression built only from integer
//!   literals, such as `-1` or `2 * 3`) may stand wherever a `float` is
//!   expected: `float x = 1;`, `x * 2`, `clamp(x, 0, 1)`, `vec3(0, 2, 4)`,
//!   `return 0;`. [`elaborate_program`] rewrites such a literal into the
//!   `float` literal it stands for, so the interpreter and the code
//!   generators only ever see explicitly typed programs. `int` *values*
//!   (variables, call results) are never converted implicitly; wrap them
//!   (`float(i)`, `int(f)`), exactly as `SkSL` requires.
//! - **Array bounds** — uniform arrays can only be indexed, and the
//!   index is not range-checked statically; an out-of-range read yields
//!   a zero element at run time.
//!
//! ## Guarantee
//!
//! Everything this module accepts is, once elaborated by
//! [`elaborate_program`], something the software interpreter evaluates
//! faithfully. Constructs the interpreter cannot evaluate
//! (recursion, `colorFilter`/`blender` children, unimplemented built-ins,
//! mismatched vector/matrix shapes, writes to uniforms, ...) are rejected
//! here instead of producing garbage at run time.
//!
//! The hook point is [`elaborate_program`], called from
//! `crate::runtime_effect::RuntimeEffect::compile` after
//! `validate_entry_point` so callers see a single coherent validation
//! pass.

use crate::sksl::{
    BinaryOp, Expr, FnDecl, GlobalDecl, MAX_AST_HEIGHT, ParamQualifier, SkslProgram, SkslType,
    Stmt, UnaryOp,
};
use crate::sksl_interp::{MAX_CALL_DEPTH, MAX_EVAL_DEPTH};
use skia_rs_core::cast::scalar_from_i32;
use std::collections::{HashMap, HashSet};

/// A semantic error discovered while validating an `SkSL` program.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ValidationError {
    /// A name was referenced that is not a local, parameter, uniform,
    /// or global function.
    UndeclaredVariable(String),
    /// The type of an expression did not match what the context demanded.
    TypeMismatch {
        /// The type the surrounding construct expected.
        expected: String,
        /// The type the expression actually produced.
        actual: String,
        /// Human-readable description of where the mismatch occurred.
        context: String,
    },
    /// A function call passed the wrong number of arguments.
    ArityMismatch {
        /// Name of the called function.
        function: String,
        /// Number of parameters the function declares.
        expected: usize,
        /// Number of arguments the call supplied.
        actual: usize,
    },
    /// A function's `return` expression did not match its declared
    /// return type.
    ReturnTypeMismatch {
        /// Name of the function that contains the bad return.
        function: String,
        /// The declared return type.
        expected: String,
        /// The type of the return expression.
        actual: String,
    },
    /// A non-void function fell off the end without returning.
    MissingReturn(String),
    /// A binary or unary operator was applied to operand types that
    /// do not support it.
    InvalidOperator {
        /// String form of the operator (e.g. `"+"`).
        op: String,
        /// Type of the left-hand-side / sole operand.
        lhs: String,
        /// Type of the right-hand-side, or `""` for unary.
        rhs: String,
    },
    /// A swizzle (e.g. `.xyz`, `.rga`) referenced a component the base
    /// type does not have, or mixed channel sets.
    InvalidSwizzle {
        /// Swizzle characters, e.g. `"rgb"`.
        field: String,
        /// Base type the swizzle was applied to, e.g. `"vec2"`.
        base: String,
    },
    /// The lvalue side of `=` or `+=` was not assignable (literal,
    /// function call result, etc.).
    NotAssignable(String),
    /// A function calls itself, directly or through other functions.
    /// `SkSL` forbids recursion; the payload names a function on the cycle.
    RecursiveCall(String),
    /// The program uses a construct that parses but that the software
    /// interpreter cannot evaluate (e.g. a `colorFilter` child, a struct
    /// value, or a call chain deeper than the interpreter's limits).
    Unsupported(String),
}

impl std::fmt::Display for ValidationError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::UndeclaredVariable(n) => {
                write!(f, "undeclared variable '{n}'")
            }
            Self::TypeMismatch {
                expected,
                actual,
                context,
            } => write!(
                f,
                "type mismatch in {context}: expected {expected}, got {actual}"
            ),
            Self::ArityMismatch {
                function,
                expected,
                actual,
            } => write!(
                f,
                "function '{function}' takes {expected} arg(s), got {actual}"
            ),
            Self::ReturnTypeMismatch {
                function,
                expected,
                actual,
            } => write!(
                f,
                "function '{function}' declared return type {expected} but returns {actual}"
            ),
            Self::MissingReturn(n) => {
                write!(f, "function '{n}' is missing a return statement")
            }
            Self::InvalidOperator { op, lhs, rhs } => {
                if rhs.is_empty() {
                    write!(f, "invalid operator '{op}' on {lhs}")
                } else {
                    write!(f, "invalid operator '{op}' between {lhs} and {rhs}")
                }
            }
            Self::InvalidSwizzle { field, base } => {
                write!(f, "invalid swizzle '.{field}' on {base}")
            }
            Self::NotAssignable(ctx) => {
                write!(f, "expression is not assignable: {ctx}")
            }
            Self::RecursiveCall(n) => {
                write!(f, "recursion is not allowed: function '{n}' calls itself")
            }
            Self::Unsupported(what) => write!(f, "unsupported: {what}"),
        }
    }
}

impl std::error::Error for ValidationError {}

/// Walk `program` and return the first semantic error encountered, or
/// `Ok(())` if the program is well-typed.
///
/// This checks a private copy of the program: the integer literals that
/// [`elaborate_program`] would turn into `float` literals are accepted, but
/// `program` itself is left as it was. To evaluate or generate code for a
/// program that relies on literal coercion, use [`elaborate_program`].
///
/// # Errors
///
/// Returns a [`ValidationError`] describing the first type or scoping
/// violation found (undeclared variable, arity/type mismatch, missing
/// return, etc.).
pub fn validate_program(program: &SkslProgram) -> Result<(), ValidationError> {
    // Cloning recurses over the tree, so bound its height first.
    check_tree_heights(program)?;
    let mut copy = program.clone();
    elaborate_program(&mut copy)
}

/// Validate `program` and make its literal coercions explicit, in place.
///
/// Checks exactly what [`validate_program`] checks and rewrites the program
/// into the explicitly typed form the interpreter and the code generators
/// work on: every integer-literal expression that `SkSL` coerces to `float`
/// (`float x = 1;`, `x * 2`, `clamp(x, 0, 1)`, `vec3(0, 2, 4)`, ...) is
/// replaced by the equivalent `float` literal.
///
/// # Errors
///
/// Returns a [`ValidationError`] describing the first type or scoping
/// violation found. The program may then be partially rewritten; a rewritten
/// literal has the same meaning as the original, so it is still a faithful
/// form of the source.
pub fn elaborate_program(program: &mut SkslProgram) -> Result<(), ValidationError> {
    // Everything below recurses over the syntax tree. The parser never
    // produces a tree taller than `MAX_AST_HEIGHT`, but `SkslProgram` is
    // a public type that can be built by hand, so establish the bound
    // (iteratively) before the first recursive walk.
    check_tree_heights(program)?;
    let mut v = Validator::new(program)?;
    v.check_call_graph(program)?;

    let mut globals = std::mem::take(&mut program.globals);
    let checked = v.validate_globals(&mut globals);
    program.globals = globals;
    checked?;

    let mut functions = std::mem::take(&mut program.functions);
    let mut checked = Ok(());
    for f in &mut functions {
        checked = v.validate_function(f);
        if checked.is_err() {
            break;
        }
    }
    program.functions = functions;
    checked?;
    // Making a coercion explicit can add a level (`float(...)` around an
    // integer expression): the bounds everything downstream relies on must
    // hold for the program as rewritten.
    check_tree_heights(program)?;
    v.check_call_graph(program)
}

/// Statement return "signal": when a statement definitely returns a
/// value (e.g. `return x;`), the signal carries the expression's type
/// so the caller can compare against the function signature. A signal
/// of `None` means the statement fell through.
type ReturnSignal = Option<SkslType>;

/// The part of a function declaration a call site is checked against.
struct FnSig {
    params: Vec<(SkslType, ParamQualifier)>,
    return_type: SkslType,
}

struct Validator {
    /// Stack of lexical scopes. The outermost element is the function's
    /// parameter scope; pushes happen on `{}` blocks, `if`, `for`, etc.
    scopes: Vec<HashMap<String, SkslType>>,
    /// Names declared `const` in each scope of `scopes` (same length).
    const_locals: Vec<HashSet<String>>,
    /// Signatures of the top-level user functions, by name.
    functions: HashMap<String, FnSig>,
    /// Uniforms (including child shader slots) indexed by name. These are
    /// visible from all function bodies. Array uniforms are recorded as
    /// [`SkslType::Array`].
    uniforms: HashMap<String, SkslType>,
    /// Top-level constants checked so far, by name. Visible from every
    /// function body and from the initializers of later constants.
    globals: HashMap<String, SkslType>,
    /// Set while the initializer of a top-level constant is checked: it
    /// may only use literals, operators, constructors, built-ins and
    /// earlier constants.
    in_global_init: bool,
    /// Name of the function currently being checked. Populated while
    /// walking `validate_function`.
    current_fn: Option<String>,
    /// Declared return type of the function currently being checked.
    current_ret: SkslType,
    /// Functions defined so far, including the current one: as in `SkSL`,
    /// a function can only be called after its definition.
    defined: HashSet<String>,
    /// Number of loops enclosing the statement being checked: `break`
    /// and `continue` are only legal inside one.
    loop_depth: usize,
}

/// Value of an expression built only from integer literals and integer
/// operators (`1`, `-1`, `2 * 3`, `1 << 4`), or `None` for anything else.
///
/// These are the expressions `SkSL` types as "integer literal" and lets
/// stand in for a `float`. The arithmetic is the interpreter's (wrapping,
/// division by zero yields 0), so folding one does not change its value.
pub(crate) fn fold_int_literal(expr: &Expr) -> Option<i32> {
    fold_int_with(expr, &|_| None)
}

/// [`fold_int_literal`], also folding the variables `constant` knows the
/// `int` value of (the code generators pass top-level constants).
pub(crate) fn fold_int_with(expr: &Expr, constant: &dyn Fn(&str) -> Option<i32>) -> Option<i32> {
    match expr {
        Expr::IntLit(n) => Some(*n),
        Expr::Var(name) => constant(name),
        Expr::Unary { op, expr } => {
            let v = fold_int_with(expr, constant)?;
            match op {
                UnaryOp::Neg => Some(v.wrapping_neg()),
                UnaryOp::BitNot => Some(!v),
                UnaryOp::Not => None,
            }
        }
        Expr::Binary { left, op, right } => {
            let l = fold_int_with(left, constant)?;
            let r = fold_int_with(right, constant)?;
            // The shift amount is taken modulo the bit width, as in the
            // interpreter: reinterpret the count's bits as unsigned.
            let shift = u32::from_ne_bytes(r.to_ne_bytes());
            match op {
                BinaryOp::Add => Some(l.wrapping_add(r)),
                BinaryOp::Sub => Some(l.wrapping_sub(r)),
                BinaryOp::Mul => Some(l.wrapping_mul(r)),
                BinaryOp::Div => Some(if r == 0 { 0 } else { l.wrapping_div(r) }),
                BinaryOp::Mod => Some(if r == 0 { 0 } else { l.wrapping_rem(r) }),
                BinaryOp::BitAnd => Some(l & r),
                BinaryOp::BitOr => Some(l | r),
                BinaryOp::BitXor => Some(l ^ r),
                BinaryOp::Shl => Some(l.wrapping_shl(shift)),
                BinaryOp::Shr => Some(l.wrapping_shr(shift)),
                _ => None,
            }
        }
        _ => None,
    }
}

/// `SkSL` literal coercion: if a `float` (or `half`) is wanted and `expr`
/// is an integer-literal expression, replace it by the `float` literal of
/// the same value. Returns the type `expr` has afterwards.
///
/// Only literals coerce. An `int` variable or call result never does;
/// that needs an explicit `float(i)`.
fn coerce_literal(wanted: &SkslType, actual: SkslType, expr: &mut Expr) -> SkslType {
    if is_float_scalar(wanted) && is_integer(&actual) && push_float(expr) {
        return SkslType::Float;
    }
    actual
}

/// Whether `expr` (already typed `int`) is what `SkSL` calls an integer
/// literal expression: built only from integer literals, integer
/// operators and `?:` between such expressions. A call is never one, not
/// even `abs(-1)`: its result is an `int` like any other.
fn is_int_literal_typed(expr: &Expr) -> bool {
    match expr {
        Expr::IntLit(_) => true,
        Expr::Unary { op, expr } => {
            matches!(op, UnaryOp::Neg | UnaryOp::BitNot) && is_int_literal_typed(expr)
        }
        Expr::Binary { left, op, right } => {
            matches!(
                op,
                BinaryOp::Add
                    | BinaryOp::Sub
                    | BinaryOp::Mul
                    | BinaryOp::Div
                    | BinaryOp::Mod
                    | BinaryOp::BitAnd
                    | BinaryOp::BitOr
                    | BinaryOp::BitXor
                    | BinaryOp::Shl
                    | BinaryOp::Shr
            ) && is_int_literal_typed(left)
                && is_int_literal_typed(right)
        }
        Expr::Ternary {
            then_expr,
            else_expr,
            ..
        } => is_int_literal_typed(then_expr) && is_int_literal_typed(else_expr),
        _ => false,
    }
}

/// Turn the integer literal expression `expr` into the `float` of the same
/// value. Returns `false` (leaving `expr` alone) if it is not one.
///
/// A constant folds to a `float` literal; `c ? 1 : 0` becomes
/// `c ? 1.0 : 0.0`; anything else (integer arithmetic around a `?:`) is
/// evaluated as an integer and converted, `float(...)`.
fn push_float(expr: &mut Expr) -> bool {
    if let Some(value) = fold_int_literal(expr) {
        *expr = Expr::FloatLit(scalar_from_i32(value));
        return true;
    }
    if !is_int_literal_typed(expr) {
        return false;
    }
    if let Expr::Ternary {
        then_expr,
        else_expr,
        ..
    } = expr
    {
        return push_float(then_expr) && push_float(else_expr);
    }
    let inner = std::mem::replace(expr, Expr::IntLit(0));
    *expr = Expr::Constructor {
        ty: SkslType::Float,
        args: vec![inner],
    };
    true
}

/// `float`/`half`, a vector or a matrix: the types an integer literal next
/// to them is read as a `float` for.
const fn is_float_valued(ty: &SkslType) -> bool {
    is_float_scalar(ty) || ty.is_vector() || ty.is_matrix()
}

impl Validator {
    fn new(program: &SkslProgram) -> Result<Self, ValidationError> {
        let mut functions = HashMap::new();
        for f in &program.functions {
            functions.insert(
                f.name.clone(),
                FnSig {
                    params: f
                        .params
                        .iter()
                        .map(|p| (p.ty.clone(), p.qualifier))
                        .collect(),
                    return_type: f.return_type.clone(),
                },
            );
        }
        if program.functions.len() != functions.len() {
            return Err(ValidationError::Unsupported(
                "duplicate function definition (overloads are not supported)".into(),
            ));
        }
        let mut uniforms = HashMap::new();
        for u in &program.uniforms {
            let ty = u.array_size.map_or_else(
                || u.ty.clone(),
                |n| SkslType::Array(Box::new(u.ty.clone()), n),
            );
            uniforms.insert(u.name.clone(), ty);
        }
        Ok(Self {
            scopes: Vec::new(),
            const_locals: Vec::new(),
            functions,
            uniforms,
            globals: HashMap::new(),
            in_global_init: false,
            current_fn: None,
            current_ret: SkslType::Void,
            defined: HashSet::new(),
            loop_depth: 0,
        })
    }

    /// Check the top-level constants in declaration order.
    fn validate_globals(&mut self, globals: &mut [GlobalDecl]) -> Result<(), ValidationError> {
        for global in globals {
            if !is_value_type(&global.ty) {
                return Err(ValidationError::Unsupported(format!(
                    "constant '{}' has unsupported type {}",
                    global.name, global.ty
                )));
            }
            if self.globals.contains_key(&global.name) || self.uniforms.contains_key(&global.name) {
                return Err(ValidationError::Unsupported(format!(
                    "duplicate declaration of '{}'",
                    global.name
                )));
            }
            self.clear_scopes();
            self.in_global_init = true;
            let checked = self.validate_expr(&mut global.init);
            self.in_global_init = false;
            let init_ty = coerce_literal(&global.ty, checked?, &mut global.init);
            if !types_compatible(&global.ty, &init_ty) {
                return Err(ValidationError::TypeMismatch {
                    expected: global.ty.to_string(),
                    actual: init_ty.to_string(),
                    context: format!("constant '{}' initializer", global.name),
                });
            }
            self.globals.insert(global.name.clone(), global.ty.clone());
        }
        Ok(())
    }

    /// Reject recursion (direct or mutual — `SkSL` forbids it and the
    /// interpreter would never terminate) and call chains deeper than the
    /// interpreter's limits, so that everything accepted here can actually
    /// be evaluated.
    fn check_call_graph(&self, program: &SkslProgram) -> Result<(), ValidationError> {
        const UNVISITED: u8 = 0;
        const ACTIVE: u8 = 1;
        const DONE: u8 = 2;

        let mut callees: HashMap<&str, Vec<&str>> = HashMap::new();
        let mut heights: HashMap<&str, usize> = HashMap::new();
        for f in &program.functions {
            let mut called = Vec::new();
            collect_calls_stmt(&f.body, &mut called);
            called.retain(|n| self.functions.contains_key(*n));
            callees.insert(f.name.as_str(), called);
            heights.insert(f.name.as_str(), stmt_height(&f.body));
        }

        let empty: &[&str] = &[];
        let mut state: HashMap<&str, u8> = HashMap::new();
        // (evaluation depth, call-chain length) of each finished function.
        let mut cost: HashMap<&str, (usize, usize)> = HashMap::new();

        for f in &program.functions {
            let root = f.name.as_str();
            if state.get(root).copied().unwrap_or(UNVISITED) != UNVISITED {
                continue;
            }
            // Iterative depth-first search: the number of functions is
            // only bounded by the source length, so no native recursion.
            let mut stack: Vec<(&str, usize)> = vec![(root, 0)];
            state.insert(root, ACTIVE);
            while let Some((name, next)) = stack.last().copied() {
                let edges = callees.get(name).map_or(empty, Vec::as_slice);
                if let Some(&callee) = edges.get(next) {
                    if let Some(top) = stack.last_mut() {
                        top.1 += 1;
                    }
                    match state.get(callee).copied().unwrap_or(UNVISITED) {
                        UNVISITED => {
                            state.insert(callee, ACTIVE);
                            stack.push((callee, 0));
                        }
                        ACTIVE => {
                            return Err(ValidationError::RecursiveCall(callee.to_string()));
                        }
                        _ => {}
                    }
                } else {
                    let (mut depth, mut chain) = (0, 0);
                    for callee in edges {
                        let (d, c) = cost.get(callee).copied().unwrap_or((0, 0));
                        depth = depth.max(d);
                        chain = chain.max(c);
                    }
                    let depth = depth + heights.get(name).copied().unwrap_or(0);
                    let chain = chain + 1;
                    if depth > MAX_EVAL_DEPTH || chain > MAX_CALL_DEPTH {
                        return Err(ValidationError::Unsupported(format!(
                            "function '{name}' nests too deeply to evaluate \
                             (depth {depth}, call chain {chain})"
                        )));
                    }
                    cost.insert(name, (depth, chain));
                    state.insert(name, DONE);
                    stack.pop();
                }
            }
        }
        Ok(())
    }

    fn validate_function(&mut self, f: &mut FnDecl) -> Result<(), ValidationError> {
        if !matches!(f.return_type, SkslType::Void) && !is_value_type(&f.return_type) {
            return Err(ValidationError::Unsupported(format!(
                "function '{}' returns unsupported type {}",
                f.name, f.return_type
            )));
        }
        self.current_fn = Some(f.name.clone());
        self.current_ret = f.return_type.clone();
        // Its own name is visible in its body (a call of it is rejected
        // as recursion), later functions' names are not.
        self.defined.insert(f.name.clone());
        self.clear_scopes();
        self.push_scope();
        for p in &f.params {
            if !is_value_type(&p.ty) {
                return Err(ValidationError::Unsupported(format!(
                    "parameter '{}' of function '{}' has unsupported type {}",
                    p.name, f.name, p.ty
                )));
            }
            self.declare(&p.name, p.ty.clone(), false)?;
        }

        // The body's outermost block shares the parameters' scope (as in
        // GLSL): a local there cannot redeclare a parameter.
        let returned = match &mut f.body {
            Stmt::Block(stmts) => self.validate_stmts(stmts)?,
            other => self.validate_stmt(other)?,
        };
        self.pop_scope();
        self.current_fn = None;

        // Every `return` was already checked against the signature where
        // it appears; here we only need to know one is always reached.
        if returned.is_none() && !matches!(f.return_type, SkslType::Void) {
            return Err(ValidationError::MissingReturn(f.name.clone()));
        }
        Ok(())
    }

    fn validate_stmts(&mut self, stmts: &mut [Stmt]) -> Result<ReturnSignal, ValidationError> {
        let mut acc: ReturnSignal = None;
        for s in stmts {
            let r = self.validate_stmt(s)?;
            if acc.is_none() {
                acc = r;
            }
        }
        Ok(acc)
    }

    fn validate_stmt(&mut self, stmt: &mut Stmt) -> Result<ReturnSignal, ValidationError> {
        match stmt {
            Stmt::Expr(e) => {
                self.validate_expr(e)?;
                Ok(None)
            }
            Stmt::VarDecl {
                ty,
                name,
                init,
                is_const,
            } => {
                if !is_value_type(ty) {
                    return Err(ValidationError::Unsupported(format!(
                        "variable '{name}' has unsupported type {ty}"
                    )));
                }
                if *is_const && init.is_none() {
                    return Err(ValidationError::Unsupported(format!(
                        "const variable '{name}' needs an initializer"
                    )));
                }
                if let Some(init_expr) = init {
                    let init_ty = self.validate_expr(init_expr)?;
                    let init_ty = coerce_literal(ty, init_ty, init_expr);
                    if !types_compatible(ty, &init_ty) {
                        return Err(ValidationError::TypeMismatch {
                            expected: ty.to_string(),
                            actual: init_ty.to_string(),
                            context: format!("variable '{name}' initializer"),
                        });
                    }
                }
                self.declare(name, ty.clone(), *is_const)?;
                Ok(None)
            }
            Stmt::Decls(decls) => {
                // No scope of its own: the variables belong to the
                // enclosing one, each visible to the declarators after it.
                for decl in decls {
                    if !matches!(decl, Stmt::VarDecl { .. }) {
                        return Err(ValidationError::Unsupported(
                            "a declaration group may only contain variable declarations".into(),
                        ));
                    }
                    self.validate_stmt(decl)?;
                }
                Ok(None)
            }
            Stmt::Block(stmts) => {
                self.push_scope();
                let r = self.validate_stmts(stmts)?;
                self.pop_scope();
                Ok(r)
            }
            Stmt::If {
                cond,
                then_branch,
                else_branch,
            } => self.validate_if(cond, then_branch, else_branch.as_deref_mut()),
            Stmt::For {
                init,
                cond,
                update,
                body,
            } => self.validate_for(init.as_deref_mut(), cond.as_mut(), update.as_mut(), body),
            Stmt::While { cond, body } => self.validate_while(cond, body),
            Stmt::DoWhile { body, cond } => self.validate_do_while(body, cond),
            Stmt::Return(expr_opt) => {
                let ty = match expr_opt {
                    Some(e) => {
                        let ty = self.validate_expr(e)?;
                        coerce_literal(&self.current_ret, ty, e)
                    }
                    None => SkslType::Void,
                };
                // Check every return where it appears, not only the one
                // the fall-through analysis happens to pick.
                if !types_compatible(&self.current_ret, &ty) {
                    return Err(ValidationError::ReturnTypeMismatch {
                        function: self.current_fn.clone().unwrap_or_default(),
                        expected: self.current_ret.to_string(),
                        actual: ty.to_string(),
                    });
                }
                Ok(Some(ty))
            }
            Stmt::Break | Stmt::Continue if self.loop_depth == 0 => {
                // Skia: "break statement must be inside a loop".
                let word = if matches!(stmt, Stmt::Break) {
                    "break"
                } else {
                    "continue"
                };
                Err(ValidationError::Unsupported(format!(
                    "{word} statement must be inside a loop"
                )))
            }
            Stmt::Break | Stmt::Continue | Stmt::Discard => Ok(None),
        }
    }

    fn validate_if(
        &mut self,
        cond: &mut Expr,
        then_branch: &mut Stmt,
        else_branch: Option<&mut Stmt>,
    ) -> Result<ReturnSignal, ValidationError> {
        let ct = self.validate_expr(cond)?;
        if !matches!(ct, SkslType::Bool) {
            return Err(ValidationError::TypeMismatch {
                expected: "bool".into(),
                actual: ct.to_string(),
                context: "if condition".into(),
            });
        }
        // A branch that is a bare declaration must not leak its variable
        // into the enclosing scope, so each branch gets its own.
        self.push_scope();
        let then_ret = self.validate_stmt(then_branch)?;
        self.pop_scope();
        let else_ret = if let Some(eb) = else_branch {
            self.push_scope();
            let r = self.validate_stmt(eb)?;
            self.pop_scope();
            r
        } else {
            None
        };
        // Only report a definite return if BOTH branches return,
        // otherwise the function might still fall through.
        match (then_ret, else_ret) {
            (Some(a), Some(_)) => Ok(Some(a)),
            _ => Ok(None),
        }
    }

    fn validate_for(
        &mut self,
        init: Option<&mut Stmt>,
        cond: Option<&mut Expr>,
        update: Option<&mut Expr>,
        body: &mut Stmt,
    ) -> Result<ReturnSignal, ValidationError> {
        self.push_scope();
        if let Some(i) = init {
            self.validate_stmt(i)?;
        }
        if let Some(c) = cond {
            let ct = self.validate_expr(c)?;
            if !matches!(ct, SkslType::Bool) {
                self.pop_scope();
                return Err(ValidationError::TypeMismatch {
                    expected: "bool".into(),
                    actual: ct.to_string(),
                    context: "for condition".into(),
                });
            }
        }
        if let Some(u) = update {
            self.validate_expr(u)?;
        }
        // Loop body may or may not execute — never treat as
        // definitely-returning. A braced body shares the scope of the
        // loop header (as in GLSL, where it cannot redeclare the loop
        // variable); a bare statement gets a scope of its own.
        self.loop_depth += 1;
        match body {
            Stmt::Block(stmts) => {
                let _ = self.validate_stmts(stmts)?;
            }
            other => {
                self.push_scope();
                let _ = self.validate_stmt(other)?;
                self.pop_scope();
            }
        }
        self.loop_depth -= 1;
        self.pop_scope();
        Ok(None)
    }

    fn validate_while(
        &mut self,
        cond: &mut Expr,
        body: &mut Stmt,
    ) -> Result<ReturnSignal, ValidationError> {
        let ct = self.validate_expr(cond)?;
        if !matches!(ct, SkslType::Bool) {
            return Err(ValidationError::TypeMismatch {
                expected: "bool".into(),
                actual: ct.to_string(),
                context: "while condition".into(),
            });
        }
        self.push_scope();
        self.loop_depth += 1;
        let _ = self.validate_stmt(body)?;
        self.loop_depth -= 1;
        self.pop_scope();
        Ok(None)
    }

    fn validate_do_while(
        &mut self,
        body: &mut Stmt,
        cond: &mut Expr,
    ) -> Result<ReturnSignal, ValidationError> {
        self.push_scope();
        self.loop_depth += 1;
        let _ = self.validate_stmt(body)?;
        self.loop_depth -= 1;
        self.pop_scope();
        let ct = self.validate_expr(cond)?;
        if !matches!(ct, SkslType::Bool) {
            return Err(ValidationError::TypeMismatch {
                expected: "bool".into(),
                actual: ct.to_string(),
                context: "do-while condition".into(),
            });
        }
        Ok(None)
    }

    fn validate_expr(&mut self, expr: &mut Expr) -> Result<SkslType, ValidationError> {
        match expr {
            Expr::IntLit(_) => Ok(SkslType::Int),
            Expr::FloatLit(_) => Ok(SkslType::Float),
            Expr::BoolLit(_) => Ok(SkslType::Bool),

            Expr::Var(name) => {
                let ty = self
                    .lookup(name)
                    .ok_or_else(|| ValidationError::UndeclaredVariable(name.clone()))?;
                // Children, arrays and other opaque types are not values:
                // children are only usable through `.eval()` and arrays
                // only through indexing.
                if !is_value_type(&ty) {
                    return Err(ValidationError::Unsupported(format!(
                        "'{name}' of type {ty} cannot be used as a value"
                    )));
                }
                Ok(ty)
            }

            Expr::Binary { left, op, right } => {
                let mut lt = self.validate_expr(left)?;
                let mut rt = self.validate_expr(right)?;
                // An integer literal next to a float value is a float.
                if !matches!(
                    op,
                    BinaryOp::And
                        | BinaryOp::Or
                        | BinaryOp::BitAnd
                        | BinaryOp::BitOr
                        | BinaryOp::BitXor
                        | BinaryOp::Shl
                        | BinaryOp::Shr
                ) {
                    if is_float_valued(&lt) {
                        rt = coerce_literal(&SkslType::Float, rt, right);
                    } else if is_float_valued(&rt) {
                        lt = coerce_literal(&SkslType::Float, lt, left);
                    }
                }
                result_type_for_binop(*op, &lt, &rt).ok_or_else(|| {
                    ValidationError::InvalidOperator {
                        op: op.glsl_str().to_string(),
                        lhs: lt.to_string(),
                        rhs: rt.to_string(),
                    }
                })
            }

            Expr::Unary { op, expr } => {
                let t = self.validate_expr(expr)?;
                result_type_for_unop(*op, &t).ok_or_else(|| ValidationError::InvalidOperator {
                    op: op.glsl_str().to_string(),
                    lhs: t.to_string(),
                    rhs: String::new(),
                })
            }

            Expr::Call { name, args } => self.validate_call(name, args),

            Expr::MethodCall {
                receiver,
                method,
                args,
            } => self.validate_method_call(receiver, method, args),

            Expr::Constructor { ty, args } => self.validate_constructor(ty, args),

            Expr::Field { expr, field } => self.validate_field(expr, field),

            Expr::Index { expr, index } => self.validate_index(expr, index),

            Expr::Ternary {
                cond,
                then_expr,
                else_expr,
            } => self.validate_ternary(cond, then_expr, else_expr),

            Expr::Assign { target, value } => self.validate_assign(target, value),

            Expr::CompoundAssign { target, op, value } => {
                self.validate_compound_assign(target, *op, value)
            }

            Expr::PostIncDec { expr, .. } | Expr::PreIncDec { expr, .. } => {
                self.check_lvalue(expr)?;
                let t = self.validate_expr(expr)?;
                if !is_numeric(&t) {
                    return Err(ValidationError::InvalidOperator {
                        op: "++/--".into(),
                        lhs: t.to_string(),
                        rhs: String::new(),
                    });
                }
                Ok(t)
            }
        }
    }

    /// Type-check a constructor call. The accepted shapes are exactly the
    /// ones the interpreter's `construct` evaluates faithfully:
    ///
    /// - scalar from one scalar
    /// - vector from one scalar (splat), from scalars/vectors supplying
    ///   exactly its component count, or from one larger vector (GLSL
    ///   truncation)
    /// - matrix from one scalar (diagonal), from scalars/vectors supplying
    ///   exactly its element count, or from one matrix of the same size
    ///
    /// Integer literals among the arguments of a `float`, vector or matrix
    /// constructor become `float` literals.
    fn validate_constructor(
        &mut self,
        ty: &SkslType,
        args: &mut [Expr],
    ) -> Result<SkslType, ValidationError> {
        let mut arg_types = Vec::with_capacity(args.len());
        for a in args.iter_mut() {
            let arg_ty = self.validate_expr(a)?;
            arg_types.push(if is_float_valued(ty) {
                coerce_literal(&SkslType::Float, arg_ty, a)
            } else {
                arg_ty
            });
        }
        let bad = || ValidationError::TypeMismatch {
            expected: format!("valid arguments for {ty}"),
            actual: format!(
                "({})",
                arg_types
                    .iter()
                    .map(std::string::ToString::to_string)
                    .collect::<Vec<_>>()
                    .join(", ")
            ),
            context: format!("constructor '{ty}'"),
        };

        // Every argument must be a value with components: a `void` call
        // result contributes nothing and must not be silently skipped.
        if arg_types.iter().any(|t| component_count(t).is_none()) {
            return Err(bad());
        }

        let single_scalar = arg_types.len() == 1 && component_count(&arg_types[0]) == Some(1);
        let has_matrix = arg_types.iter().any(SkslType::is_matrix);
        let total: usize = arg_types.iter().filter_map(component_count).sum();

        let ok = match ty {
            SkslType::Bool | SkslType::Int | SkslType::Float | SkslType::Half => single_scalar,
            _ if ty.is_vector() => {
                let want = component_count(ty).unwrap_or(0);
                let single_wider_vector = arg_types.len() == 1
                    && arg_types[0].is_vector()
                    && component_count(&arg_types[0]).is_some_and(|n| n >= want);
                single_scalar
                    || single_wider_vector
                    || (total == want && (!has_matrix || arg_types.len() == 1))
            }
            _ if ty.is_matrix() => {
                let want = component_count(ty).unwrap_or(0);
                single_scalar
                    || (arg_types.len() == 1 && arg_types[0] == *ty)
                    || (total == want && !has_matrix)
            }
            _ => false,
        };
        if ok { Ok(ty.clone()) } else { Err(bad()) }
    }

    fn validate_method_call(
        &mut self,
        receiver: &Expr,
        method: &str,
        args: &mut [Expr],
    ) -> Result<SkslType, ValidationError> {
        if self.in_global_init {
            return Err(ValidationError::Unsupported(
                "a constant initializer cannot sample a child".into(),
            ));
        }
        // `child.eval(coord)` on a child shader. Color-filter and blender
        // children are not evaluable by the interpreter, so they are
        // rejected rather than sampled as if they were shaders.
        if method == "eval"
            && let Expr::Var(name) = receiver
        {
            match self.uniforms.get(name) {
                Some(SkslType::Shader) => {
                    if args.len() != 1 {
                        return Err(ValidationError::ArityMismatch {
                            function: format!("{name}.eval"),
                            expected: 1,
                            actual: args.len(),
                        });
                    }
                    let at = self.validate_expr(&mut args[0])?;
                    if !types_compatible(&SkslType::Vec2, &at) {
                        return Err(ValidationError::TypeMismatch {
                            expected: "vec2".into(),
                            actual: at.to_string(),
                            context: format!("argument to '{name}.eval'"),
                        });
                    }
                    return Ok(SkslType::Half4);
                }
                Some(SkslType::ColorFilter | SkslType::Blender) => {
                    return Err(ValidationError::Unsupported(format!(
                        "'{name}.eval': colorFilter and blender children are not supported"
                    )));
                }
                _ => {}
            }
        }
        Err(ValidationError::InvalidOperator {
            op: format!(".{method}()"),
            lhs: "non-child receiver".into(),
            rhs: String::new(),
        })
    }

    fn validate_field(
        &mut self,
        expr: &mut Expr,
        field: &str,
    ) -> Result<SkslType, ValidationError> {
        let base_ty = self.validate_expr(expr)?;
        swizzle_result_type(&base_ty, field).ok_or_else(|| ValidationError::InvalidSwizzle {
            field: field.to_string(),
            base: base_ty.to_string(),
        })
    }

    fn validate_index(
        &mut self,
        expr: &mut Expr,
        index: &mut Expr,
    ) -> Result<SkslType, ValidationError> {
        // An array is not a value, but naming one as the base of an index
        // expression is exactly how it is meant to be used.
        let array_ty = match &*expr {
            Expr::Var(name) => self
                .lookup(name)
                .filter(|ty| matches!(ty, SkslType::Array(..))),
            _ => None,
        };
        let base_ty = match array_ty {
            Some(ty) => ty,
            None => self.validate_expr(expr)?,
        };
        let idx_ty = self.validate_expr(index)?;
        if !matches!(idx_ty, SkslType::Int) {
            return Err(ValidationError::TypeMismatch {
                expected: "int".into(),
                actual: idx_ty.to_string(),
                context: "array/vector index".into(),
            });
        }
        index_result_type(&base_ty).ok_or_else(|| ValidationError::InvalidOperator {
            op: "[]".into(),
            lhs: base_ty.to_string(),
            rhs: String::new(),
        })
    }

    fn validate_ternary(
        &mut self,
        cond: &mut Expr,
        then_expr: &mut Expr,
        else_expr: &mut Expr,
    ) -> Result<SkslType, ValidationError> {
        let ct = self.validate_expr(cond)?;
        if !matches!(ct, SkslType::Bool) {
            return Err(ValidationError::TypeMismatch {
                expected: "bool".into(),
                actual: ct.to_string(),
                context: "ternary condition".into(),
            });
        }
        let mut tt = self.validate_expr(then_expr)?;
        let mut et = self.validate_expr(else_expr)?;
        // `c ? 1 : x` with a float `x`: the literal arm is a float.
        if is_float_valued(&tt) {
            et = coerce_literal(&SkslType::Float, et, else_expr);
        } else if is_float_valued(&et) {
            tt = coerce_literal(&SkslType::Float, tt, then_expr);
        }
        if types_compatible(&tt, &et) {
            Ok(tt)
        } else {
            Err(ValidationError::TypeMismatch {
                expected: tt.to_string(),
                actual: et.to_string(),
                context: "ternary branches".into(),
            })
        }
    }

    fn validate_assign(
        &mut self,
        target: &mut Expr,
        value: &mut Expr,
    ) -> Result<SkslType, ValidationError> {
        self.check_lvalue(target)?;
        let tt = self.validate_expr(target)?;
        let vt = self.validate_expr(value)?;
        let vt = coerce_literal(&tt, vt, value);
        if !types_compatible(&tt, &vt) {
            return Err(ValidationError::TypeMismatch {
                expected: tt.to_string(),
                actual: vt.to_string(),
                context: "assignment".into(),
            });
        }
        Ok(tt)
    }

    fn validate_compound_assign(
        &mut self,
        target: &mut Expr,
        op: BinaryOp,
        value: &mut Expr,
    ) -> Result<SkslType, ValidationError> {
        self.check_lvalue(target)?;
        let tt = self.validate_expr(target)?;
        let vt = self.validate_expr(value)?;
        let vt = if is_float_valued(&tt) {
            coerce_literal(&SkslType::Float, vt, value)
        } else {
            vt
        };
        let invalid = || ValidationError::InvalidOperator {
            op: format!("{}=", op.glsl_str()),
            lhs: tt.to_string(),
            rhs: vt.to_string(),
        };
        // The result is stored back into the target, so it must have the
        // target's type (`float *= vec2` is not assignable).
        let result = result_type_for_binop(op, &tt, &vt).ok_or_else(invalid)?;
        if !types_compatible(&tt, &result) {
            return Err(invalid());
        }
        Ok(tt)
    }

    /// Check that `expr` is something the interpreter can write to: a
    /// local variable or parameter, optionally narrowed by index or by a
    /// swizzle that names each component at most once. Uniforms and
    /// top-level constants are read-only.
    fn check_lvalue(&self, expr: &Expr) -> Result<(), ValidationError> {
        match expr {
            Expr::Var(name) => {
                let local = self.scopes.iter().rposition(|s| s.contains_key(name));
                let is_const = |level: usize| {
                    self.const_locals
                        .get(level)
                        .is_some_and(|c| c.contains(name))
                };
                if local.is_some_and(is_const) {
                    Err(ValidationError::NotAssignable(format!(
                        "const variable '{name}' is read-only"
                    )))
                } else if local.is_some() {
                    Ok(())
                } else if self.uniforms.contains_key(name) {
                    Err(ValidationError::NotAssignable(format!(
                        "uniform '{name}' is read-only"
                    )))
                } else if self.globals.contains_key(name) {
                    Err(ValidationError::NotAssignable(format!(
                        "constant '{name}' is read-only"
                    )))
                } else {
                    Err(ValidationError::UndeclaredVariable(name.clone()))
                }
            }
            Expr::Field { expr: base, field } => {
                let mut seen = [false; 4];
                for c in field.chars() {
                    if let Some(i) = swizzle_component(c) {
                        if seen[i] {
                            return Err(ValidationError::NotAssignable(format!(
                                "swizzle '.{field}' repeats a component"
                            )));
                        }
                        seen[i] = true;
                    }
                }
                self.check_lvalue(base)
            }
            Expr::Index { expr: base, .. } => self.check_lvalue(base),
            _ => Err(ValidationError::NotAssignable(format!("{expr:?}"))),
        }
    }

    fn validate_call(
        &mut self,
        name: &str,
        args: &mut [Expr],
    ) -> Result<SkslType, ValidationError> {
        // A variable (local, parameter, uniform, child or constant) hides
        // every function of its name in its scope, as in SkSL ("not a
        // function"), GLSL and C++.
        // Uniforms are globals of the target even where SkSL's own lookup
        // does not see them (constant initializers).
        if let Some(ty) = self
            .lookup(name)
            .or_else(|| self.uniforms.get(name).cloned())
        {
            return Err(ValidationError::TypeMismatch {
                expected: "a function".to_string(),
                actual: ty.to_string(),
                context: format!("call of '{name}'"),
            });
        }
        // User-declared functions are looked up first so users can
        // shadow built-ins (the interpreter resolves in the same order).
        if let Some(sig) = self.functions.get(name) {
            if self.in_global_init {
                return Err(ValidationError::Unsupported(format!(
                    "a constant initializer cannot call the user function '{name}'"
                )));
            }
            // SkSL has no implicit forward declarations (and this parser
            // no prototypes): a function defined further down is not yet
            // declared here, and the C-like targets need it declared.
            if !self.defined.contains(name) {
                return Err(ValidationError::UndeclaredVariable(name.to_string()));
            }
            if args.len() != sig.params.len() {
                return Err(ValidationError::ArityMismatch {
                    function: name.to_string(),
                    expected: sig.params.len(),
                    actual: args.len(),
                });
            }
            let params = sig.params.clone();
            let return_type = sig.return_type.clone();
            for (arg, (param_ty, qualifier)) in args.iter_mut().zip(params.iter()) {
                // `out`/`inout` arguments are written back by the callee.
                if matches!(qualifier, ParamQualifier::Out | ParamQualifier::InOut) {
                    self.check_lvalue(arg)?;
                }
                let actual = self.validate_expr(arg)?;
                let actual = coerce_literal(param_ty, actual, arg);
                if !types_compatible(param_ty, &actual) {
                    return Err(ValidationError::TypeMismatch {
                        expected: param_ty.to_string(),
                        actual: actual.to_string(),
                        context: format!("argument to '{name}'"),
                    });
                }
            }
            return Ok(return_type);
        }

        // Built-in SkSL/GLSL functions — exactly the set the interpreter
        // implements, with the argument shapes it evaluates correctly.
        if let Some((min_args, max_args)) = builtin_arity(name) {
            if args.len() < min_args || args.len() > max_args {
                return Err(ValidationError::ArityMismatch {
                    function: name.to_string(),
                    expected: max_args,
                    actual: args.len(),
                });
            }
            let mut arg_types = Vec::with_capacity(args.len());
            for a in args.iter_mut() {
                arg_types.push(self.validate_expr(a)?);
            }
            // Integer literals are floats here, unless the call is one of
            // the integer overloads (all arguments `int`).
            let int_overload = matches!(name, "abs" | "sign" | "min" | "max" | "clamp")
                && arg_types.iter().all(is_integer);
            if !int_overload {
                for (arg, ty) in args.iter_mut().zip(arg_types.iter_mut()) {
                    *ty = coerce_literal(&SkslType::Float, ty.clone(), arg);
                }
            }
            return builtin_result_type(name, &arg_types).ok_or_else(|| {
                ValidationError::InvalidOperator {
                    op: name.to_string(),
                    lhs: arg_types
                        .first()
                        .map_or_default(std::string::ToString::to_string),
                    rhs: arg_types
                        .get(1)
                        .map_or_default(std::string::ToString::to_string),
                }
            });
        }

        Err(ValidationError::UndeclaredVariable(name.to_string()))
    }

    fn push_scope(&mut self) {
        self.scopes.push(HashMap::new());
        self.const_locals.push(HashSet::new());
    }

    fn pop_scope(&mut self) {
        self.scopes.pop();
        self.const_locals.pop();
    }

    /// Drop every scope (between functions and constants).
    fn clear_scopes(&mut self) {
        self.scopes.clear();
        self.const_locals.clear();
    }

    /// Declare `name` in the innermost scope. A second declaration of a
    /// name in one scope is an error (as in GLSL, WGSL and MSL, none of
    /// which could express it); an inner scope may shadow an outer one.
    fn declare(&mut self, name: &str, ty: SkslType, is_const: bool) -> Result<(), ValidationError> {
        if let Some(scope) = self.scopes.last_mut() {
            if scope.insert(name.to_string(), ty).is_some() {
                return Err(ValidationError::Unsupported(format!(
                    "redeclaration of '{name}' in the same scope"
                )));
            }
            if is_const && let Some(consts) = self.const_locals.last_mut() {
                consts.insert(name.to_string());
            }
        }
        Ok(())
    }

    /// Type of a name: innermost local first, then uniforms, then
    /// top-level constants. Inside a constant initializer only the
    /// constants declared before it are visible.
    fn lookup(&self, name: &str) -> Option<SkslType> {
        if self.in_global_init {
            return self.globals.get(name).cloned();
        }
        for scope in self.scopes.iter().rev() {
            if let Some(t) = scope.get(name) {
                return Some(t.clone());
            }
        }
        self.uniforms
            .get(name)
            .or_else(|| self.globals.get(name))
            .cloned()
    }
}

/// A statement or expression node, for the iterative height check.
enum Node<'a> {
    Stmt(&'a Stmt),
    Expr(&'a Expr),
}

/// Reject any function body whose syntax tree is taller than
/// [`MAX_AST_HEIGHT`].
///
/// Uses an explicit work list instead of recursion, so it is safe on trees
/// of any shape; every other walk in this module (and in the interpreter and
/// code generators) may then recurse freely.
fn check_tree_heights(program: &SkslProgram) -> Result<(), ValidationError> {
    let mut work: Vec<(Node<'_>, usize)> = Vec::new();
    for g in &program.globals {
        work.clear();
        work.push((Node::Expr(&g.init), 1));
        while let Some((node, level)) = work.pop() {
            if level > MAX_AST_HEIGHT {
                return Err(ValidationError::Unsupported(format!(
                    "constant '{}' nests too deeply (more than {MAX_AST_HEIGHT} levels)",
                    g.name
                )));
            }
            push_children(&node, level + 1, &mut work);
        }
    }
    for f in &program.functions {
        work.clear();
        work.push((Node::Stmt(&f.body), 1));
        while let Some((node, level)) = work.pop() {
            if level > MAX_AST_HEIGHT {
                return Err(ValidationError::Unsupported(format!(
                    "function '{}' nests too deeply (more than {MAX_AST_HEIGHT} levels)",
                    f.name
                )));
            }
            push_children(&node, level + 1, &mut work);
        }
    }
    Ok(())
}

/// Push the direct children of `node` onto `work`, tagged with `level`.
fn push_children<'a>(node: &Node<'a>, level: usize, work: &mut Vec<(Node<'a>, usize)>) {
    let mut expr = |e: &'a Expr| work.push((Node::Expr(e), level));
    match node {
        Node::Expr(e) => match e {
            Expr::IntLit(_) | Expr::FloatLit(_) | Expr::BoolLit(_) | Expr::Var(_) => {}
            Expr::Binary { left, right, .. } => {
                expr(left);
                expr(right);
            }
            Expr::Unary { expr: inner, .. }
            | Expr::Field { expr: inner, .. }
            | Expr::PostIncDec { expr: inner, .. }
            | Expr::PreIncDec { expr: inner, .. } => expr(inner),
            Expr::Call { args, .. } | Expr::Constructor { args, .. } => {
                args.iter().for_each(expr);
            }
            Expr::MethodCall { receiver, args, .. } => {
                expr(receiver);
                args.iter().for_each(expr);
            }
            Expr::Index { expr: base, index } => {
                expr(base);
                expr(index);
            }
            Expr::Ternary {
                cond,
                then_expr,
                else_expr,
            } => {
                expr(cond);
                expr(then_expr);
                expr(else_expr);
            }
            Expr::Assign { target, value } | Expr::CompoundAssign { target, value, .. } => {
                expr(target);
                expr(value);
            }
        },
        Node::Stmt(s) => match s {
            Stmt::Expr(e) => expr(e),
            Stmt::VarDecl { init, .. } => init.iter().for_each(expr),
            Stmt::Return(e) => e.iter().for_each(expr),
            Stmt::Break | Stmt::Continue | Stmt::Discard => {}
            Stmt::Block(stmts) | Stmt::Decls(stmts) => {
                for s in stmts {
                    work.push((Node::Stmt(s), level));
                }
            }
            Stmt::If {
                cond,
                then_branch,
                else_branch,
            } => {
                expr(cond);
                work.push((Node::Stmt(then_branch), level));
                if let Some(eb) = else_branch {
                    work.push((Node::Stmt(eb), level));
                }
            }
            Stmt::For {
                init,
                cond,
                update,
                body,
            } => {
                cond.iter().for_each(&mut expr);
                update.iter().for_each(&mut expr);
                if let Some(i) = init {
                    work.push((Node::Stmt(i), level));
                }
                work.push((Node::Stmt(body), level));
            }
            Stmt::While { cond, body } | Stmt::DoWhile { body, cond } => {
                expr(cond);
                work.push((Node::Stmt(body), level));
            }
        },
    }
}

/// Collect the names of all functions called anywhere inside `stmt`.
fn collect_calls_stmt<'a>(stmt: &'a Stmt, out: &mut Vec<&'a str>) {
    match stmt {
        Stmt::Expr(e) => collect_calls_expr(e, out),
        Stmt::VarDecl { init, .. } => {
            if let Some(e) = init {
                collect_calls_expr(e, out);
            }
        }
        Stmt::Block(stmts) | Stmt::Decls(stmts) => {
            for s in stmts {
                collect_calls_stmt(s, out);
            }
        }
        Stmt::If {
            cond,
            then_branch,
            else_branch,
        } => {
            collect_calls_expr(cond, out);
            collect_calls_stmt(then_branch, out);
            if let Some(eb) = else_branch {
                collect_calls_stmt(eb, out);
            }
        }
        Stmt::For {
            init,
            cond,
            update,
            body,
        } => {
            if let Some(i) = init {
                collect_calls_stmt(i, out);
            }
            if let Some(c) = cond {
                collect_calls_expr(c, out);
            }
            if let Some(u) = update {
                collect_calls_expr(u, out);
            }
            collect_calls_stmt(body, out);
        }
        Stmt::While { cond, body } | Stmt::DoWhile { body, cond } => {
            collect_calls_expr(cond, out);
            collect_calls_stmt(body, out);
        }
        Stmt::Return(e) => {
            if let Some(e) = e {
                collect_calls_expr(e, out);
            }
        }
        Stmt::Break | Stmt::Continue | Stmt::Discard => {}
    }
}

/// Collect the names of all functions called anywhere inside `expr`.
fn collect_calls_expr<'a>(expr: &'a Expr, out: &mut Vec<&'a str>) {
    match expr {
        Expr::IntLit(_) | Expr::FloatLit(_) | Expr::BoolLit(_) | Expr::Var(_) => {}
        Expr::Binary { left, right, .. } => {
            collect_calls_expr(left, out);
            collect_calls_expr(right, out);
        }
        Expr::Unary { expr, .. }
        | Expr::Field { expr, .. }
        | Expr::PostIncDec { expr, .. }
        | Expr::PreIncDec { expr, .. } => collect_calls_expr(expr, out),
        Expr::Call { name, args } => {
            out.push(name.as_str());
            for a in args {
                collect_calls_expr(a, out);
            }
        }
        Expr::MethodCall { receiver, args, .. } => {
            collect_calls_expr(receiver, out);
            for a in args {
                collect_calls_expr(a, out);
            }
        }
        Expr::Constructor { args, .. } => {
            for a in args {
                collect_calls_expr(a, out);
            }
        }
        Expr::Index { expr, index } => {
            collect_calls_expr(expr, out);
            collect_calls_expr(index, out);
        }
        Expr::Ternary {
            cond,
            then_expr,
            else_expr,
        } => {
            collect_calls_expr(cond, out);
            collect_calls_expr(then_expr, out);
            collect_calls_expr(else_expr, out);
        }
        Expr::Assign { target, value } | Expr::CompoundAssign { target, value, .. } => {
            collect_calls_expr(target, out);
            collect_calls_expr(value, out);
        }
    }
}

/// Height of the tallest syntax tree in `program` (function bodies and
/// constant initializers): how deep a recursive walk over it goes.
///
/// Recursive itself, so only for programs already bounded by
/// [`MAX_AST_HEIGHT`] (everything [`elaborate_program`] accepted).
#[cfg(any(test, all(feature = "spirv", target_arch = "wasm32")))]
pub(crate) fn program_height(program: &SkslProgram) -> usize {
    let functions = program.functions.iter().map(|f| stmt_height(&f.body));
    let globals = program.globals.iter().map(|g| expr_height(&g.init));
    functions.chain(globals).max().unwrap_or(0)
}

/// Height of a statement tree (statements and expressions), i.e. how deep
/// the interpreter recurses while evaluating it.
fn stmt_height(stmt: &Stmt) -> usize {
    let inner = match stmt {
        Stmt::Expr(e) => expr_height(e),
        Stmt::VarDecl { init, .. } => init.as_ref().map_or(0, expr_height),
        Stmt::Block(stmts) | Stmt::Decls(stmts) => stmts.iter().map(stmt_height).max().unwrap_or(0),
        Stmt::If {
            cond,
            then_branch,
            else_branch,
        } => expr_height(cond)
            .max(stmt_height(then_branch))
            .max(else_branch.as_deref().map_or(0, stmt_height)),
        Stmt::For {
            init,
            cond,
            update,
            body,
        } => init
            .as_deref()
            .map_or(0, stmt_height)
            .max(cond.as_ref().map_or(0, expr_height))
            .max(update.as_ref().map_or(0, expr_height))
            .max(stmt_height(body)),
        Stmt::While { cond, body } | Stmt::DoWhile { body, cond } => {
            expr_height(cond).max(stmt_height(body))
        }
        Stmt::Return(e) => e.as_ref().map_or(0, expr_height),
        Stmt::Break | Stmt::Continue | Stmt::Discard => 0,
    };
    inner + 1
}

/// Height of an expression tree.
fn expr_height(expr: &Expr) -> usize {
    let inner = match expr {
        Expr::IntLit(_) | Expr::FloatLit(_) | Expr::BoolLit(_) | Expr::Var(_) => 0,
        Expr::Binary { left, right, .. } => expr_height(left).max(expr_height(right)),
        Expr::Unary { expr, .. }
        | Expr::Field { expr, .. }
        | Expr::PostIncDec { expr, .. }
        | Expr::PreIncDec { expr, .. } => expr_height(expr),
        Expr::Call { args, .. } | Expr::Constructor { args, .. } => {
            args.iter().map(expr_height).max().unwrap_or(0)
        }
        Expr::MethodCall { receiver, args, .. } => args
            .iter()
            .map(expr_height)
            .max()
            .unwrap_or(0)
            .max(expr_height(receiver)),
        Expr::Index { expr, index } => expr_height(expr).max(expr_height(index)),
        Expr::Ternary {
            cond,
            then_expr,
            else_expr,
        } => expr_height(cond)
            .max(expr_height(then_expr))
            .max(expr_height(else_expr)),
        Expr::Assign { target, value } | Expr::CompoundAssign { target, value, .. } => {
            expr_height(target).max(expr_height(value))
        }
    };
    inner + 1
}

/// Our "compatibility" predicate. Strict equality with a couple of
/// equivalences: `float`/`half` and their matching vectors are
/// interchangeable, matching the interpreter's behaviour. Everything
/// else requires an exact type match.
fn types_compatible(expected: &SkslType, actual: &SkslType) -> bool {
    if expected == actual {
        return true;
    }
    matches!(
        (expected, actual),
        (SkslType::Float, SkslType::Half)
            | (SkslType::Half, SkslType::Float)
            | (SkslType::Vec2, SkslType::Half2)
            | (SkslType::Half2, SkslType::Vec2)
            | (SkslType::Vec3, SkslType::Half3)
            | (SkslType::Half3, SkslType::Vec3)
            | (SkslType::Vec4, SkslType::Half4)
            | (SkslType::Half4, SkslType::Vec4)
    )
}

const fn is_numeric(ty: &SkslType) -> bool {
    matches!(
        ty,
        SkslType::Int
            | SkslType::Float
            | SkslType::Half
            | SkslType::Vec2
            | SkslType::Vec3
            | SkslType::Vec4
            | SkslType::Half2
            | SkslType::Half3
            | SkslType::Half4
            | SkslType::Mat2
            | SkslType::Mat3
            | SkslType::Mat4
    )
}

/// Types the interpreter can hold in a variable: `bool` plus every
/// numeric scalar, vector and matrix.
const fn is_value_type(ty: &SkslType) -> bool {
    matches!(ty, SkslType::Bool) || is_numeric(ty)
}

const fn is_integer(ty: &SkslType) -> bool {
    matches!(ty, SkslType::Int)
}

const fn is_float_scalar(ty: &SkslType) -> bool {
    matches!(ty, SkslType::Float | SkslType::Half)
}

/// `float`/`half` or a vector of them — GLSL's `genType`.
const fn is_float_shape(ty: &SkslType) -> bool {
    is_float_scalar(ty) || ty.is_vector()
}

/// Number of scalar components in a value type.
pub(crate) const fn component_count(ty: &SkslType) -> Option<usize> {
    match ty {
        SkslType::Bool | SkslType::Int | SkslType::Float | SkslType::Half => Some(1),
        SkslType::Vec2 | SkslType::Half2 => Some(2),
        SkslType::Vec3 | SkslType::Half3 => Some(3),
        SkslType::Vec4 | SkslType::Half4 | SkslType::Mat2 => Some(4),
        SkslType::Mat3 => Some(9),
        SkslType::Mat4 => Some(16),
        _ => None,
    }
}

/// Dimension of a square matrix type.
pub(crate) const fn matrix_dim(ty: &SkslType) -> Option<usize> {
    match ty {
        SkslType::Mat2 => Some(2),
        SkslType::Mat3 => Some(3),
        SkslType::Mat4 => Some(4),
        _ => None,
    }
}

/// Binary op result typing. Returns None when the operator/types pair
/// is invalid (e.g. `bool + bool`) or is one the interpreter cannot
/// evaluate (e.g. `vec2 + vec3`).
pub(crate) fn result_type_for_binop(
    op: BinaryOp,
    lhs: &SkslType,
    rhs: &SkslType,
) -> Option<SkslType> {
    use BinaryOp::{
        Add, And, BitAnd, BitOr, BitXor, Div, Eq, Gt, GtEq, Lt, LtEq, Mod, Mul, NotEq, Or, Shl,
        Shr, Sub,
    };
    match op {
        Add | Sub | Mul | Div | Mod => arithmetic_result_type(op, lhs, rhs),
        Eq | NotEq => {
            if is_value_type(lhs) && types_compatible(lhs, rhs) {
                Some(SkslType::Bool)
            } else {
                None
            }
        }
        Lt | LtEq | Gt | GtEq => {
            // Relational operators are scalar-only; vectors need the
            // (unsupported) `lessThan` family.
            // Both sides must be of one kind (`int` or `float`/`half`): no
            // target compares an `int` with a `float` implicitly.
            if is_scalar_numeric(lhs) && is_scalar_numeric(rhs) && types_compatible(lhs, rhs) {
                Some(SkslType::Bool)
            } else {
                None
            }
        }
        And | Or => {
            if matches!(lhs, SkslType::Bool) && matches!(rhs, SkslType::Bool) {
                Some(SkslType::Bool)
            } else {
                None
            }
        }
        BitAnd | BitOr | BitXor | Shl | Shr => {
            if is_integer(lhs) && is_integer(rhs) {
                Some(SkslType::Int)
            } else {
                None
            }
        }
    }
}

/// Result type of `+ - * / %`.
fn arithmetic_result_type(op: BinaryOp, lhs: &SkslType, rhs: &SkslType) -> Option<SkslType> {
    if !is_numeric(lhs) || !is_numeric(rhs) {
        return None;
    }
    // `%` is an integer operator, as in SkSL (the targets disagree on, or
    // lack, a float `%`; use `mod`).
    if matches!(op, BinaryOp::Mod) {
        return (is_integer(lhs) && is_integer(rhs)).then_some(SkslType::Int);
    }
    // Same shape: scalar∘scalar, vecN∘vecN (component-wise), matN∘matN
    // (linear-algebra `*`, component-wise otherwise). `float` and `half`
    // are interchangeable; `int` and `float` scalars are not.
    if types_compatible(lhs, rhs) {
        return Some(lhs.clone());
    }
    // Scalar broadcast over a vector or matrix.
    // The scalar must be a float: vectors and matrices are, and no target
    // multiplies an `int` into them implicitly.
    if is_float_scalar(lhs) && is_vector_or_matrix(rhs) {
        return Some(rhs.clone());
    }
    if is_float_scalar(rhs) && is_vector_or_matrix(lhs) {
        return Some(lhs.clone());
    }
    // Linear algebra: matN * vecN and vecN * matN both yield vecN.
    if matches!(op, BinaryOp::Mul) {
        if let (Some(dim), Some(n)) = (matrix_dim(lhs), rhs.vector_size())
            && dim == n
        {
            return Some(rhs.clone());
        }
        if let (Some(n), Some(dim)) = (lhs.vector_size(), matrix_dim(rhs))
            && dim == n
        {
            return Some(lhs.clone());
        }
    }
    None
}

fn result_type_for_unop(op: UnaryOp, t: &SkslType) -> Option<SkslType> {
    match op {
        UnaryOp::Neg => {
            if is_numeric(t) {
                Some(t.clone())
            } else {
                None
            }
        }
        UnaryOp::Not => {
            if matches!(t, SkslType::Bool) {
                Some(SkslType::Bool)
            } else {
                None
            }
        }
        UnaryOp::BitNot => {
            if is_integer(t) {
                Some(SkslType::Int)
            } else {
                None
            }
        }
    }
}

const fn is_scalar_numeric(ty: &SkslType) -> bool {
    matches!(ty, SkslType::Int | SkslType::Float | SkslType::Half)
}

const fn is_vector_or_matrix(ty: &SkslType) -> bool {
    ty.is_vector() || ty.is_matrix()
}

/// Accepted argument-count range `(min, max)` of a built-in, or `None` if
/// `name` is not a built-in the interpreter implements.
pub(crate) fn builtin_arity(name: &str) -> Option<(usize, usize)> {
    Some(match name {
        "abs" | "sign" | "floor" | "ceil" | "fract" | "sin" | "cos" | "tan" | "asin" | "acos"
        | "exp" | "exp2" | "log" | "log2" | "sqrt" | "inversesqrt" | "radians" | "degrees"
        | "normalize" | "length" => (1, 1),
        "atan" => (1, 2),
        "atan2" | "pow" | "mod" | "min" | "max" | "step" | "reflect" | "distance" | "dot"
        | "cross" => (2, 2),
        "clamp" | "mix" | "smoothstep" | "refract" => (3, 3),
        _ => return None,
    })
}

/// Result type of a built-in call, or `None` if the argument types are
/// not a shape the interpreter evaluates correctly.
///
/// In the comments, `genType` is `float`/`half` or a vector of them.
pub(crate) fn builtin_result_type(name: &str, args: &[SkslType]) -> Option<SkslType> {
    let same = types_compatible;
    match (name, args) {
        // Integer overloads.
        ("abs" | "sign", [x]) if is_integer(x) => Some(SkslType::Int),
        ("min" | "max", [x, y]) if is_integer(x) && is_integer(y) => Some(SkslType::Int),
        ("clamp", [x, lo, hi]) if is_integer(x) && is_integer(lo) && is_integer(hi) => {
            Some(SkslType::Int)
        }
        // genType f(genType)
        (
            "abs" | "sign" | "floor" | "ceil" | "fract" | "sin" | "cos" | "tan" | "asin" | "acos"
            | "exp" | "exp2" | "log" | "log2" | "sqrt" | "inversesqrt" | "radians" | "degrees"
            | "atan" | "normalize",
            [x],
        ) if is_float_shape(x) => Some(x.clone()),
        // float f(genType)
        ("length", [x]) if is_float_shape(x) => Some(SkslType::Float),
        // genType f(genType, genType)
        ("atan" | "atan2" | "reflect", [x, y]) if is_float_shape(x) && same(x, y) => {
            Some(x.clone())
        }
        // genType f(genType, genType-or-float)
        ("pow" | "mod" | "min" | "max", [x, y])
            if is_float_shape(x) && (same(x, y) || is_float_scalar(y)) =>
        {
            Some(x.clone())
        }
        // genType step(genType-or-float edge, genType x)
        ("step", [edge, x]) if is_float_shape(x) && (same(edge, x) || is_float_scalar(edge)) => {
            Some(x.clone())
        }
        // float f(genType, genType)
        ("distance" | "dot", [x, y]) if is_float_shape(x) && same(x, y) => Some(SkslType::Float),
        ("cross", [x, y]) if x.vector_size() == Some(3) && same(x, y) => Some(x.clone()),
        // genType clamp(genType x, genType-or-float lo, same hi)
        ("clamp", [x, lo, hi])
            if is_float_shape(x) && same(lo, hi) && (same(x, lo) || is_float_scalar(lo)) =>
        {
            Some(x.clone())
        }
        // genType mix(genType a, genType b, genType-or-float t)
        ("mix", [a, b, t])
            if is_float_shape(a) && same(a, b) && (same(a, t) || is_float_scalar(t)) =>
        {
            Some(a.clone())
        }
        // genType smoothstep(genType-or-float e0, same e1, genType x)
        ("smoothstep", [e0, e1, x])
            if is_float_shape(x) && same(e0, e1) && (same(e0, x) || is_float_scalar(e0)) =>
        {
            Some(x.clone())
        }
        // genType refract(genType I, genType N, float eta)
        ("refract", [i, n, eta]) if is_float_shape(i) && same(i, n) && is_float_scalar(eta) => {
            Some(i.clone())
        }
        _ => None,
    }
}

/// Index of a swizzle component character.
pub(crate) const fn swizzle_component(c: char) -> Option<usize> {
    match c {
        'x' | 'r' | 's' => Some(0),
        'y' | 'g' | 't' => Some(1),
        'z' | 'b' | 'p' => Some(2),
        'w' | 'a' | 'q' => Some(3),
        _ => None,
    }
}

/// Swizzle result type: e.g. `vec3.xy -> vec2`, `vec4.r -> float`.
pub(crate) fn swizzle_result_type(base: &SkslType, field: &str) -> Option<SkslType> {
    let (components, is_half) = match base {
        SkslType::Vec2 => (2, false),
        SkslType::Vec3 => (3, false),
        SkslType::Vec4 => (4, false),
        SkslType::Half2 => (2, true),
        SkslType::Half3 => (3, true),
        SkslType::Half4 => (4, true),
        _ => return None,
    };
    if field.is_empty() || field.len() > 4 {
        return None;
    }
    for c in field.chars() {
        if swizzle_component(c)? >= components {
            return None;
        }
    }
    Some(match (field.len(), is_half) {
        (1, false) => SkslType::Float,
        (1, true) => SkslType::Half,
        (2, false) => SkslType::Vec2,
        (2, true) => SkslType::Half2,
        (3, false) => SkslType::Vec3,
        (3, true) => SkslType::Half3,
        (4, false) => SkslType::Vec4,
        (4, true) => SkslType::Half4,
        _ => return None,
    })
}

/// Result type of indexing into a vector, matrix or array, or `None` if
/// the base type is not indexable.
pub(crate) fn index_result_type(base: &SkslType) -> Option<SkslType> {
    Some(match base {
        SkslType::Vec2 | SkslType::Vec3 | SkslType::Vec4 => SkslType::Float,
        SkslType::Half2 | SkslType::Half3 | SkslType::Half4 => SkslType::Half,
        SkslType::Mat2 => SkslType::Vec2,
        SkslType::Mat3 => SkslType::Vec3,
        SkslType::Mat4 => SkslType::Vec4,
        SkslType::Array(inner, _) if is_value_type(inner) => (**inner).clone(),
        _ => return None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sksl::Parser;

    fn parse(src: &str) -> SkslProgram {
        Parser::new(src).parse_program().unwrap()
    }

    #[test]
    fn validates_simple_shader() {
        let p = parse("vec4 main(vec2 coord) { return vec4(coord.x, coord.y, 0.0, 1.0); }");
        validate_program(&p).unwrap();
    }

    #[test]
    fn flags_undeclared_variable() {
        let p = parse("vec4 main(vec2 coord) { return foo; }");
        let err = validate_program(&p).unwrap_err();
        assert!(matches!(err, ValidationError::UndeclaredVariable(ref n) if n == "foo"));
    }

    #[test]
    fn flags_calls_of_names_that_resolve_to_variables() {
        // A variable hides a function of the same name (built-in or user)
        // in its scope, so calling it is an error (Skia: "not a function").
        for src in [
            "vec4 main(vec2 c) { float floor = 1; return vec4(floor(c.x)); }",
            "const float floor = 1; vec4 main(vec2 c) { return vec4(floor(c.x)); }",
            "uniform float floor; vec4 main(vec2 c) { return vec4(floor(c.x)); }",
            "float f(float sin) { return sin(sin); } vec4 main(vec2 c) { return vec4(f(c.x)); }",
            "float g(float x) { return x; } \
             vec4 main(vec2 c) { float g = 1; return vec4(g(c.x)); }",
            "vec4 main(vec2 c) { float atan = 1; { return vec4(atan(c.y, c.x)); } }",
            "const float abs = 1; const float y = abs(-2.0); vec4 main(vec2 c) { return vec4(y); }",
            // Uniforms hide functions in constant initializers too.
            "uniform float abs; const float y = abs(-2.0); vec4 main(vec2 c) { return vec4(y); }",
        ] {
            let err = validate_program(&parse(src)).unwrap_err();
            assert!(
                matches!(err, ValidationError::TypeMismatch { ref expected, .. } if expected == "a function"),
                "{src}: {err:?}"
            );
        }
        // Out of the variable's scope, the function is visible again.
        validate_program(&parse(
            "vec4 main(vec2 c) { { float floor = 1; } return vec4(floor(c.x)); }",
        ))
        .unwrap();
    }

    #[test]
    fn flags_calls_to_functions_defined_later() {
        // SkSL has no implicit forward declarations: a function is only
        // visible after its definition (Skia: "unknown identifier 'f'").
        let p = parse(
            "vec4 main(vec2 c) { vec2 v = c; f(v.x); return vec4(v, 0, 1); } \
             void f(out float a) { a = 1.0; }",
        );
        let err = validate_program(&p).unwrap_err();
        assert!(
            matches!(err, ValidationError::UndeclaredVariable(ref n) if n == "f"),
            "{err:?}"
        );
        let p = parse(
            "float g(float x) { return h(x); } float h(float x) { return x; } \
             vec4 main(vec2 c) { return vec4(g(c.x)); }",
        );
        let err = validate_program(&p).unwrap_err();
        assert!(
            matches!(err, ValidationError::UndeclaredVariable(ref n) if n == "h"),
            "{err:?}"
        );
        // Defined first, then called: fine.
        let p = parse(
            "void f(out float a) { a = 1.0; } \
             vec4 main(vec2 c) { vec2 v = c; f(v.x); return vec4(v, 0, 1); }",
        );
        validate_program(&p).unwrap();
    }

    #[test]
    fn flags_initializer_type_mismatch() {
        let p = parse(
            "vec4 main(vec2 coord) { float x = vec2(1.0, 2.0); return vec4(x, 0.0, 0.0, 1.0); }",
        );
        let err = validate_program(&p).unwrap_err();
        assert!(matches!(err, ValidationError::TypeMismatch { .. }));
    }

    #[test]
    fn flags_arity_mismatch() {
        let p = parse(
            "float sq(float x) { return x * x; } \
             vec4 main(vec2 coord) { return vec4(sq(1.0, 2.0), 0.0, 0.0, 1.0); }",
        );
        let err = validate_program(&p).unwrap_err();
        assert!(matches!(err, ValidationError::ArityMismatch { .. }));
    }

    #[test]
    fn flags_return_type_mismatch() {
        let p = parse("vec4 main(vec2 coord) { return vec2(0.0, 0.0); }");
        let err = validate_program(&p).unwrap_err();
        assert!(matches!(err, ValidationError::ReturnTypeMismatch { .. }));
    }

    #[test]
    fn flags_missing_return() {
        let p = parse("vec4 main(vec2 coord) { float x = 1.0; }");
        let err = validate_program(&p).unwrap_err();
        assert!(matches!(err, ValidationError::MissingReturn(_)));
    }

    #[test]
    fn allows_uniform_reference() {
        let p = parse(
            "uniform float t; \
             vec4 main(vec2 coord) { return vec4(sin(t), 0.0, 0.0, 1.0); }",
        );
        validate_program(&p).unwrap();
    }

    #[test]
    fn rejects_non_bool_if_condition() {
        let p = parse(
            "vec4 main(vec2 coord) { \
                 if (coord.x) { return vec4(0.0); } \
                 return vec4(1.0); \
             }",
        );
        let err = validate_program(&p).unwrap_err();
        assert!(matches!(err, ValidationError::TypeMismatch { .. }));
    }

    #[test]
    fn allows_swizzle() {
        let p = parse(
            "vec4 main(vec2 coord) { \
                 vec4 c = vec4(1.0, 0.5, 0.25, 1.0); \
                 return c.rgba; \
             }",
        );
        validate_program(&p).unwrap();
    }

    #[test]
    fn rejects_out_of_bounds_swizzle() {
        let p = parse("vec4 main(vec2 coord) { return vec4(coord.z, 0.0, 0.0, 1.0); }");
        let err = validate_program(&p).unwrap_err();
        assert!(matches!(err, ValidationError::InvalidSwizzle { .. }));
    }

    #[test]
    fn allows_builtin_mix() {
        let p = parse(
            "vec4 main(vec2 coord) { \
                 return mix(vec4(1.0, 0.0, 0.0, 1.0), vec4(0.0, 0.0, 1.0, 1.0), 0.5); \
             }",
        );
        validate_program(&p).unwrap();
    }

    #[test]
    fn scopes_are_nested() {
        let p = parse(
            "vec4 main(vec2 coord) { \
                 { float x = 1.0; } \
                 return vec4(x, 0.0, 0.0, 1.0); \
             }",
        );
        let err = validate_program(&p).unwrap_err();
        assert!(matches!(err, ValidationError::UndeclaredVariable(ref n) if n == "x"));
    }

    #[test]
    fn rejects_eval_on_non_child() {
        let p = parse(
            "uniform float2 p; \
             half4 main(float2 coord) { return p.eval(coord); }",
        );
        let err = validate_program(&p).unwrap_err();
        assert!(matches!(err, ValidationError::InvalidOperator { .. }));
    }

    #[test]
    fn rejects_unknown_method() {
        let p = parse(
            "uniform shader child; \
             half4 main(float2 coord) { return child.frobnicate(coord); }",
        );
        let err = validate_program(&p).unwrap_err();
        assert!(matches!(err, ValidationError::InvalidOperator { .. }));
    }

    #[test]
    fn for_loop_scope_confined() {
        let p = parse(
            "vec4 main(vec2 coord) { \
                 for (int i = 0; i < 3; i = i + 1) { } \
                 return vec4(float(i), 0.0, 0.0, 1.0); \
             }",
        );
        let err = validate_program(&p).unwrap_err();
        assert!(matches!(err, ValidationError::UndeclaredVariable(ref n) if n == "i"));
    }
    // --- Regression tests for the full-code-review findings ---

    fn check(body: &str) -> Result<(), ValidationError> {
        validate_program(&parse(&format!("vec4 main(vec2 coord) {{ {body} }}")))
    }

    #[test]
    fn rejects_direct_and_mutual_recursion() {
        let p = parse(
            "float f(float x) { return f(x); } \
             vec4 main(vec2 coord) { return vec4(f(1.0)); }",
        );
        assert!(matches!(
            validate_program(&p).unwrap_err(),
            ValidationError::RecursiveCall(ref n) if n == "f"
        ));
        let p = parse(
            "float a(float x) { return b(x); } \
             float b(float x) { if (x > 0.0) { return a(x - 1.0); } return 0.0; } \
             vec4 main(vec2 coord) { return vec4(a(1.0)); }",
        );
        assert!(matches!(
            validate_program(&p).unwrap_err(),
            ValidationError::RecursiveCall(_)
        ));
        // A diamond-shaped (acyclic) call graph is fine.
        let p = parse(
            "float leaf(float x) { return x; } \
             float l(float x) { return leaf(x); } \
             float r(float x) { return leaf(x); } \
             vec4 main(vec2 coord) { return vec4(l(1.0) + r(1.0)); }",
        );
        validate_program(&p).unwrap();
    }

    #[test]
    fn rejects_call_chains_deeper_than_the_interpreter_allows() {
        // f0 -> f1 -> ... -> f40: acyclic, but deeper than MAX_CALL_DEPTH,
        // so the interpreter would halt. Must be a compile-time error.
        let mut src = String::from("float f0(float x) { return x; } ");
        for i in 1..=40 {
            let prev = i - 1;
            src = format!("{src}float f{i}(float x) {{ return f{prev}(x); }} ");
        }
        src.push_str("vec4 main(vec2 coord) { return vec4(f40(1.0)); }");
        assert!(matches!(
            validate_program(&parse(&src)).unwrap_err(),
            ValidationError::Unsupported(_)
        ));
    }

    #[test]
    fn matrix_times_vector_is_a_vector() {
        // Used to be typed as the left operand (mat2) and rejected.
        check("mat2 m = mat2(1.0); vec2 p = m * coord; vec2 q = coord * m; return vec4(p, q);")
            .unwrap();
        check("mat2 m = mat2(1.0); m = m * m; m = m * 2.0; m = m + m; return vec4(m[0], m[1]);")
            .unwrap();
        // Mismatched shapes the interpreter cannot evaluate.
        for body in [
            "vec3 v = vec3(1.0) * mat2(1.0); return vec4(0.0);",
            "vec3 v = vec2(1.0) + vec3(1.0); return vec4(0.0);",
            "mat2 m = mat2(1.0) + mat3(1.0); return vec4(0.0);",
            "mat2 m = mat2(1.0) % 2.0; return vec4(0.0);",
            "mat2 m = mat2(1.0); m *= coord; return vec4(0.0);",
            "float f = 1.0; f *= coord; return vec4(0.0);",
        ] {
            assert!(
                matches!(check(body), Err(ValidationError::InvalidOperator { .. })),
                "should reject: {body}"
            );
        }
    }

    #[test]
    fn step_and_smoothstep_take_the_type_of_x() {
        check("vec2 s = step(0.5, coord); return vec4(s, 0.0, 1.0);").unwrap();
        check("vec2 s = smoothstep(0.0, 1.0, coord); return vec4(s, 0.0, 1.0);").unwrap();
        check("vec2 s = clamp(coord, 0.0, 1.0); return vec4(s, 0.0, 1.0);").unwrap();
        check("vec2 s = mix(coord, coord, 0.5); return vec4(s, 0.0, 1.0);").unwrap();
        check("int i = clamp(abs(-3), 0, max(1, 2)); return vec4(float(i));").unwrap();
        // ...and a vector result no longer fits a float.
        assert!(matches!(
            check("float f = smoothstep(0.0, 1.0, coord); return vec4(f);"),
            Err(ValidationError::TypeMismatch { .. })
        ));
    }

    #[test]
    fn every_return_is_checked_against_the_signature() {
        // Returns inside an `if` without `else`, in the `else` arm and in
        // loops used to escape the check.
        for body in [
            "if (coord.x > 0.0) { return; } return vec4(1.0);",
            "if (coord.x > 0.0) { return 1.0; } return vec4(1.0);",
            "if (coord.x > 0.0) { return vec4(0.0); } else { return 1.0; }",
            "for (int i = 0; i < 2; i++) { return coord; } return vec4(1.0);",
        ] {
            assert!(
                matches!(check(body), Err(ValidationError::ReturnTypeMismatch { .. })),
                "should reject: {body}"
            );
        }
        check("if (coord.x > 0.0) { return vec4(0.0); } return vec4(1.0);").unwrap();
    }

    #[test]
    fn rejects_builtins_the_interpreter_does_not_implement() {
        for body in [
            "mat2 t = transpose(mat2(1.0)); return vec4(0.0);",
            "mat2 t = inverse(mat2(1.0)); return vec4(0.0);",
            "return texture(coord, coord);",
            "return sample(coord, coord);",
        ] {
            assert!(
                matches!(check(body), Err(ValidationError::UndeclaredVariable(_))),
                "should reject: {body}"
            );
        }
        // Legacy `sample(child, coord)` / `child(coord, x)` call forms.
        let p =
            parse("uniform shader child; vec4 main(vec2 coord) { return sample(child, coord); }");
        assert!(validate_program(&p).is_err());
        let p =
            parse("uniform shader child; vec4 main(vec2 coord) { return child(coord, coord); }");
        assert!(validate_program(&p).is_err());
    }

    #[test]
    fn rejects_shapes_the_interpreter_cannot_evaluate() {
        for body in [
            // relational operators are scalar-only
            "bool b = vec2(1.0) < vec2(2.0); return vec4(0.0);",
            // constructors
            "return vec4(coord, 0.5);",
            "return vec4(vec3(1.0));",
            "int i = int(coord); return vec4(0.0);",
            "bool b = bool(coord); return vec4(0.0);",
            "mat3 m = mat3(mat2(1.0)); return vec4(0.0);",
            "float f = float(); return vec4(0.0);",
            // builtin argument shapes
            "float l = length(mat2(1.0)); return vec4(0.0);",
            "float d = dot(coord, vec3(1.0)); return vec4(0.0);",
            "float s = sin(true); return vec4(0.0);",
            "vec3 x = cross(coord, coord); return vec4(0.0);",
            // indexing a scalar
            "float f = 1.0; return vec4(f[0]);",
        ] {
            assert!(check(body).is_err(), "should reject: {body}");
        }
        // Shapes that are fine.
        check("return vec4(coord, 0.0, 1.0);").unwrap();
        check("return vec4(vec3(coord, 0.0), 1.0);").unwrap();
        check("vec2 v = vec2(vec4(1.0)); return vec4(v, v);").unwrap();
        check("mat2 m = mat2(coord, coord); return vec4(m[0], m[1]);").unwrap();
        check("bool e = mat2(1.0) == mat2(1.0); return vec4(0.0);").unwrap();
    }

    #[test]
    fn uniforms_are_read_only_and_out_arguments_must_be_lvalues() {
        let p = parse("uniform float u; vec4 main(vec2 coord) { u = 1.0; return vec4(u); }");
        assert!(matches!(
            validate_program(&p).unwrap_err(),
            ValidationError::NotAssignable(_)
        ));
        let helper = "void set(out float x) { x = 1.0; } ";
        let p = parse(&format!(
            "{helper} vec4 main(vec2 coord) {{ float y = 0.0; set(y); set(coord.x); return vec4(y); }}"
        ));
        validate_program(&p).unwrap();
        let p = parse(&format!(
            "{helper} vec4 main(vec2 coord) {{ set(1.0); return vec4(0.0); }}"
        ));
        assert!(matches!(
            validate_program(&p).unwrap_err(),
            ValidationError::NotAssignable(_)
        ));
        assert!(matches!(
            check("vec4 c = vec4(0.0); c.xx = vec2(1.0); return c;"),
            Err(ValidationError::NotAssignable(_))
        ));
    }

    #[test]
    fn only_shader_children_can_be_evaluated() {
        let p = parse(
            "uniform colorFilter cf; \
             half4 main(float2 coord) { return cf.eval(half4(1.0)); }",
        );
        assert!(matches!(
            validate_program(&p).unwrap_err(),
            ValidationError::Unsupported(_)
        ));
        // A child is not a value, and eval takes exactly one vec2.
        for main in [
            "half4 main(float2 coord) { return half4(sin(child)); }",
            "half4 main(float2 coord) { return child.eval(); }",
            "half4 main(float2 coord) { return child.eval(1.0); }",
        ] {
            let p = parse(&format!("uniform shader child; {main}"));
            assert!(validate_program(&p).is_err(), "should reject: {main}");
        }
    }

    #[test]
    fn uniform_arrays_index_to_their_element_type() {
        let p = parse(
            "uniform vec4 cols[3]; uniform float k[4]; \
             vec4 main(vec2 coord) { vec4 c = cols[1]; return c * k[2]; }",
        );
        validate_program(&p).unwrap();
        // An array itself is not a value.
        let p = parse("uniform float k[4]; vec4 main(vec2 coord) { return vec4(k); }");
        assert!(matches!(
            validate_program(&p).unwrap_err(),
            ValidationError::Unsupported(_)
        ));
    }

    #[test]
    fn declarations_in_unbraced_branches_do_not_leak() {
        assert!(matches!(
            check("if (coord.x > 0.0) float x = 1.0; return vec4(x);"),
            Err(ValidationError::UndeclaredVariable(_))
        ));
        assert!(matches!(
            check("while (coord.x > 0.0) float x = 1.0; return vec4(x);"),
            Err(ValidationError::UndeclaredVariable(_))
        ));
    }

    #[test]
    fn rejects_void_constructor_arguments() {
        // A `void` call result has no components and used to be skipped
        // when counting them, so `vec2(nothing(), 1.0, 2.0)` validated.
        let helper = "void nothing() { } ";
        for main in [
            "vec4 main(vec2 coord) { vec2 v = vec2(nothing(), 1.0, 2.0); return vec4(v, v); }",
            "vec4 main(vec2 coord) { return vec4(1.0, 2.0, 3.0, 4.0, nothing()); }",
            "vec4 main(vec2 coord) { float f = float(nothing()); return vec4(f); }",
            "vec4 main(vec2 coord) { mat2 m = mat2(nothing(), coord, coord); return vec4(m[0], m[1]); }",
        ] {
            let p = parse(&format!("{helper}{main}"));
            assert!(
                matches!(
                    validate_program(&p),
                    Err(ValidationError::TypeMismatch { .. })
                ),
                "should reject: {main}"
            );
        }
        // Calling the void function as a statement is still fine.
        let p = parse(&format!(
            "{helper}vec4 main(vec2 coord) {{ nothing(); return vec4(coord, coord); }}"
        ));
        validate_program(&p).unwrap();
    }

    #[test]
    fn loop_bodies_are_scoped_like_the_interpreter() {
        // An unbraced `for` body declaration is local to the body.
        assert!(matches!(
            check("for (int i = 0; i < 2; i++) float x = 1.0; return vec4(x);"),
            Err(ValidationError::UndeclaredVariable(ref n)) if n == "x"
        ));
        // ...and shadowing an outer variable there is accepted.
        check("float x = 1.0; for (int i = 0; i < 2; i++) float x = 2.0; return vec4(x);").unwrap();
    }

    #[test]
    fn hand_built_deep_trees_are_rejected_without_recursion() {
        // `SkslProgram` is a public type: a tree far taller than anything
        // the parser produces must be rejected by the iterative height
        // check before any recursive walk runs — on a 1 MiB stack.
        let outcome = std::thread::Builder::new()
            .stack_size(1024 * 1024)
            .spawn(|| {
                let mut expr = Expr::FloatLit(1.0);
                for _ in 0..200_000 {
                    expr = Expr::Unary {
                        op: UnaryOp::Neg,
                        expr: Box::new(expr),
                    };
                }
                let program = SkslProgram {
                    functions: vec![FnDecl {
                        name: "main".into(),
                        return_type: SkslType::Float,
                        params: Vec::new(),
                        body: Stmt::Block(vec![Stmt::Return(Some(expr))]),
                    }],
                    ..SkslProgram::default()
                };
                let outcome = validate_program(&program);
                // Dropping a hand-built tree this deep would itself recurse
                // 200,000 levels; that is the builder's problem, not the
                // validator's, so leak it here.
                std::mem::forget(program);
                outcome
            })
            .unwrap()
            .join()
            .expect("validation must not overflow the stack");
        assert!(
            matches!(&outcome, Err(ValidationError::Unsupported(m)) if m.contains("nests too deeply")),
            "{outcome:?}"
        );

        // A tree of exactly the maximum height passes the height check.
        let mut expr = Expr::FloatLit(1.0);
        for _ in 0..MAX_AST_HEIGHT - 3 {
            expr = Expr::Unary {
                op: UnaryOp::Neg,
                expr: Box::new(expr),
            };
        }
        let program = SkslProgram {
            functions: vec![FnDecl {
                name: "main".into(),
                return_type: SkslType::Float,
                params: Vec::new(),
                body: Stmt::Block(vec![Stmt::Return(Some(expr))]),
            }],
            ..SkslProgram::default()
        };
        validate_program(&program).unwrap();
    }

    #[test]
    fn rejects_break_and_continue_outside_a_loop() {
        // Skia: "break statement must be inside a loop" (SkSL has no
        // `switch` here, so a loop is the only place they may appear).
        for body in [
            "if (coord.x > 0.5) break; return vec4(1);",
            "if (coord.x > 0.5) continue; return vec4(1);",
            "{ break; } return vec4(1);",
        ] {
            assert!(
                matches!(check(body), Err(ValidationError::Unsupported(_))),
                "should reject: {body}"
            );
        }
        let helper = "void f() { continue; } vec4 main(vec2 coord) { return vec4(1); }";
        assert!(validate_program(&parse(helper)).is_err());
        for body in [
            "for (int i = 0; i < 4; i++) { if (coord.x > 0.5) break; continue; } return vec4(1);",
            "float x = 0; while (x < 4) { x += 1; if (x > 2) break; } return vec4(x);",
            "float x = 0; do { x += 1; if (x > 2) continue; } while (x < 4); return vec4(x);",
            "for (int i = 0; i < 2; i++) for (int j = 0; j < 2; j++) break; return vec4(1);",
        ] {
            assert!(
                check(body).is_ok(),
                "should accept: {body}: {:?}",
                check(body)
            );
        }
        // The loop's end restores the depth.
        assert!(check("for (int i = 0; i < 2; i++) {} break; return vec4(1);").is_err());
    }
}
