//! Code generation from an elaborated `SkSL` program to GLSL, MSL and WGSL.
//!
//! The generators work on a program that [`crate::sksl_validate`] accepted
//! and made explicit, and they follow one rule: a construct either means on
//! the target what it means to the interpreter, or the generator returns an
//! error naming it. Nothing is emitted that silently means something else.
//!
//! GLSL and MSL are close to `SkSL`, so their generator ([`CLike`]) prints
//! the tree, fixing up what differs (parameter qualifiers, uniform access,
//! built-in names, vector comparison). WGSL has no assignment or increment
//! expressions, no `?:`, no implicit conversions and no `out` parameters,
//! so its generator ([`Wgsl`]) lowers: side effects inside an expression
//! become statements emitted before the statement that contains it.
//!
//! Evaluation order is the interpreter's: operands and arguments left to
//! right; a variable that is indexed is read after its index; an
//! assignment evaluates its value, then its target's indices; a compound
//! assignment and `++`/`--` locate their target and read it before the
//! value; `out` arguments are copied back after the call. The WGSL
//! generator keeps that order when it hoists a side effect: an operand
//! that a later operand's effects could change is held in a `let` first.
//! GLSL and MSL print expressions as they are, and C++ (so MSL) leaves the
//! order of operands unspecified: their generator refuses an expression
//! whose result would depend on it (see [`footprint`]).

use crate::sksl::{BinaryOp, Expr, FnDecl, ParamQualifier, SkslProgram, SkslType, Stmt, UnaryOp};
use crate::sksl_interp::Value;
use crate::sksl_validate::{
    builtin_arity, builtin_result_type, component_count, fold_int_with, index_result_type,
    matrix_dim, result_type_for_binop, swizzle_component, swizzle_result_type,
};
use std::collections::{HashMap, HashSet};
use std::fmt::Write as _;

/// Result of a generator: the text, or what could not be expressed.
pub type EmitResult<T> = Result<T, String>;

/// The C-like targets.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Dialect {
    /// GLSL (ES 3.00 and 4.50 share everything emitted here).
    Glsl,
    /// Metal Shading Language.
    Msl,
}

/// How a name resolves where it is used.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Binding {
    /// A local variable or by-value parameter.
    Local,
    /// An `out`/`inout` parameter (a pointer in WGSL).
    Pointer,
    /// A uniform.
    Uniform,
    /// A top-level constant.
    Global,
}

/// Names and types visible while one function is generated.
struct Env<'a> {
    functions: HashMap<&'a str, &'a FnDecl>,
    uniforms: HashMap<&'a str, SkslType>,
    globals: HashMap<&'a str, SkslType>,
    /// Values of the `int` top-level constants, for folding.
    int_constants: HashMap<String, i32>,
    scopes: Vec<HashMap<String, (SkslType, Binding)>>,
}

impl<'a> Env<'a> {
    fn new(program: &'a SkslProgram) -> Self {
        Self {
            functions: program
                .functions
                .iter()
                .map(|f| (f.name.as_str(), f))
                .collect(),
            uniforms: program
                .uniforms
                .iter()
                .map(|u| {
                    let ty = u.array_size.map_or_else(
                        || u.ty.clone(),
                        |n| SkslType::Array(Box::new(u.ty.clone()), n),
                    );
                    (u.name.as_str(), ty)
                })
                .collect(),
            globals: program
                .globals
                .iter()
                .map(|g| (g.name.as_str(), g.ty.clone()))
                .collect(),
            int_constants: HashMap::new(),
            scopes: Vec::new(),
        }
    }

    fn push(&mut self) {
        self.scopes.push(HashMap::new());
    }

    fn pop(&mut self) {
        self.scopes.pop();
    }

    fn declare(&mut self, name: &str, ty: SkslType, binding: Binding) {
        if let Some(scope) = self.scopes.last_mut() {
            scope.insert(name.to_string(), (ty, binding));
        }
    }

    fn lookup(&self, name: &str) -> Option<(SkslType, Binding)> {
        for scope in self.scopes.iter().rev() {
            if let Some(found) = scope.get(name) {
                return Some(found.clone());
            }
        }
        if let Some(ty) = self.uniforms.get(name) {
            return Some((ty.clone(), Binding::Uniform));
        }
        self.globals
            .get(name)
            .map(|ty| (ty.clone(), Binding::Global))
    }

    /// The value of `expr` if it is integer arithmetic on literals and
    /// `int` top-level constants (not shadowed by a local), folded with
    /// the interpreter's wrapping.
    fn fold_int(&self, expr: &Expr) -> Option<i32> {
        fold_int_with(expr, &|name| match self.lookup(name) {
            Some((_, Binding::Global)) => self.int_constants.get(name).copied(),
            _ => None,
        })
    }

    /// Whether `name` called here is a user function (they shadow built-ins).
    fn is_user_fn(&self, name: &str) -> bool {
        self.functions.contains_key(name)
    }

    /// Type of an expression of a validated program.
    fn type_of(&self, expr: &Expr) -> SkslType {
        match expr {
            Expr::IntLit(_) => SkslType::Int,
            Expr::FloatLit(_) => SkslType::Float,
            Expr::BoolLit(_) => SkslType::Bool,
            Expr::Var(name) => self.lookup(name).map_or(SkslType::Float, |(ty, _)| ty),
            Expr::Binary { left, op, right } => {
                let lt = self.type_of(left);
                let rt = self.type_of(right);
                result_type_for_binop(*op, &lt, &rt).unwrap_or(lt)
            }
            Expr::Unary { op, expr } => match op {
                UnaryOp::Not => SkslType::Bool,
                UnaryOp::Neg | UnaryOp::BitNot => self.type_of(expr),
            },
            Expr::Call { name, args } => {
                if let Some(f) = self.functions.get(name.as_str()) {
                    return f.return_type.clone();
                }
                let types: Vec<SkslType> = args.iter().map(|a| self.type_of(a)).collect();
                builtin_result_type(name, &types).unwrap_or(SkslType::Float)
            }
            Expr::MethodCall { .. } => SkslType::Half4,
            Expr::Constructor { ty, .. } => ty.clone(),
            Expr::Field { expr, field } => {
                swizzle_result_type(&self.type_of(expr), field).unwrap_or(SkslType::Float)
            }
            Expr::Index { expr, .. } => {
                index_result_type(&self.type_of(expr)).unwrap_or(SkslType::Float)
            }
            Expr::Ternary { then_expr, .. } => self.type_of(then_expr),
            Expr::Assign { target, .. } | Expr::CompoundAssign { target, .. } => {
                self.type_of(target)
            }
            Expr::PostIncDec { expr, .. } | Expr::PreIncDec { expr, .. } => self.type_of(expr),
        }
    }
}

/// A finite `float` literal, parenthesised when negative so that it can
/// follow a unary minus.
fn float_literal(value: f32) -> EmitResult<String> {
    if !value.is_finite() {
        return Err(format!(
            "the non-finite constant {value} has no literal form"
        ));
    }
    let mut text = format!("{value}");
    if value.fract() == 0.0 && !text.contains(['e', 'E']) {
        text.push_str(".0");
    }
    Ok(if value.is_sign_negative() {
        format!("({text})")
    } else {
        text
    })
}

/// A finite `f32` literal for WGSL: suffixed `f`, so that it is an `f32`
/// and not an abstract float (which `i32(2.5)` and the like reject).
fn wgsl_float_literal(value: f32) -> EmitResult<String> {
    let text = float_literal(value)?;
    Ok(text
        .strip_suffix(')')
        .map_or_else(|| format!("{text}f"), |inner| format!("{inner}f)")))
}

/// An `int` literal: parenthesised when negative (`-(-1)` must not read as
/// `--1`), and spelled without the unrepresentable `2147483648` for
/// `i32::MIN`.
pub fn int_literal(value: i32, suffix: &str) -> String {
    if value == i32::MIN {
        format!("(-2147483647{suffix} - 1{suffix})")
    } else if value < 0 {
        format!("({value}{suffix})")
    } else {
        format!("{value}{suffix}")
    }
}

/// `xyzw` spelling of a swizzle (targets other than GLSL lack `stpq`, and
/// WGSL and MSL do not mix sets).
fn xyzw(field: &str) -> String {
    field
        .chars()
        .map(|c| match swizzle_component(c) {
            Some(0) => 'x',
            Some(1) => 'y',
            Some(2) => 'z',
            _ => 'w',
        })
        .collect()
}

const COMPONENTS: [&str; 4] = ["x", "y", "z", "w"];

/// Whether a statement writes to the variable `name` (assignment,
/// increment or use as an `out` argument). Conservative: shadowing is
/// ignored.
fn stmt_writes(stmt: &Stmt, name: &str, functions: &HashMap<&str, &FnDecl>) -> bool {
    let e = |expr: &Expr| expr_writes(expr, name, functions);
    match stmt {
        Stmt::Expr(expr) => e(expr),
        Stmt::VarDecl { init, .. } => init.as_ref().is_some_and(e),
        Stmt::Decls(stmts) | Stmt::Block(stmts) => {
            stmts.iter().any(|s| stmt_writes(s, name, functions))
        }
        Stmt::If {
            cond,
            then_branch,
            else_branch,
        } => {
            e(cond)
                || stmt_writes(then_branch, name, functions)
                || else_branch
                    .as_ref()
                    .is_some_and(|s| stmt_writes(s, name, functions))
        }
        Stmt::For {
            init,
            cond,
            update,
            body,
        } => {
            init.as_ref()
                .is_some_and(|s| stmt_writes(s, name, functions))
                || cond.as_ref().is_some_and(e)
                || update.as_ref().is_some_and(e)
                || stmt_writes(body, name, functions)
        }
        Stmt::While { cond, body } | Stmt::DoWhile { body, cond } => {
            e(cond) || stmt_writes(body, name, functions)
        }
        Stmt::Return(expr) => expr.as_ref().is_some_and(e),
        Stmt::Break | Stmt::Continue | Stmt::Discard => false,
    }
}

/// The variable an lvalue expression is rooted at.
fn root_var(expr: &Expr) -> Option<&str> {
    match expr {
        Expr::Var(name) => Some(name),
        Expr::Field { expr, .. } | Expr::Index { expr, .. } => root_var(expr),
        _ => None,
    }
}

fn expr_writes(expr: &Expr, name: &str, functions: &HashMap<&str, &FnDecl>) -> bool {
    let e = |expr: &Expr| expr_writes(expr, name, functions);
    match expr {
        Expr::IntLit(_) | Expr::FloatLit(_) | Expr::BoolLit(_) | Expr::Var(_) => false,
        Expr::Binary { left, right, .. } => e(left) || e(right),
        Expr::Unary { expr, .. } | Expr::Field { expr, .. } => e(expr),
        Expr::Call { name: callee, args } => {
            let out_arg = functions.get(callee.as_str()).is_some_and(|f| {
                f.params.iter().zip(args).any(|(p, a)| {
                    matches!(p.qualifier, ParamQualifier::Out | ParamQualifier::InOut)
                        && root_var(a) == Some(name)
                })
            });
            out_arg || args.iter().any(e)
        }
        Expr::MethodCall { receiver, args, .. } => e(receiver) || args.iter().any(e),
        Expr::Constructor { args, .. } => args.iter().any(e),
        Expr::Index { expr, index } => e(expr) || e(index),
        Expr::Ternary {
            cond,
            then_expr,
            else_expr,
        } => e(cond) || e(then_expr) || e(else_expr),
        Expr::Assign { target, value } | Expr::CompoundAssign { target, value, .. } => {
            root_var(target) == Some(name) || e(target) || e(value)
        }
        Expr::PostIncDec { expr, .. } | Expr::PreIncDec { expr, .. } => {
            root_var(expr) == Some(name) || e(expr)
        }
    }
}

/// Whether evaluating `expr` calls a user function (which may `discard`,
/// so it must not be evaluated where the source would not evaluate it).
fn calls_user_fn(expr: &Expr, functions: &HashMap<&str, &FnDecl>) -> bool {
    let e = |expr: &Expr| calls_user_fn(expr, functions);
    match expr {
        Expr::IntLit(_) | Expr::FloatLit(_) | Expr::BoolLit(_) | Expr::Var(_) => false,
        Expr::Binary { left, right, .. } => e(left) || e(right),
        Expr::Unary { expr, .. }
        | Expr::Field { expr, .. }
        | Expr::PostIncDec { expr, .. }
        | Expr::PreIncDec { expr, .. } => e(expr),
        Expr::Call { name, args } => functions.contains_key(name.as_str()) || args.iter().any(e),
        Expr::MethodCall { receiver, args, .. } => e(receiver) || args.iter().any(e),
        Expr::Constructor { args, .. } => args.iter().any(e),
        Expr::Index { expr, index } => e(expr) || e(index),
        Expr::Ternary {
            cond,
            then_expr,
            else_expr,
        } => e(cond) || e(then_expr) || e(else_expr),
        Expr::Assign { target, value } | Expr::CompoundAssign { target, value, .. } => {
            e(target) || e(value)
        }
    }
}

/// Whether evaluating `expr` can change a variable the surrounding code
/// sees: an assignment, `++`/`--`, or a call with `out`/`inout` arguments.
/// (A user function cannot change anything else of its caller: uniforms
/// and top-level constants are read-only.)
fn has_effects(expr: &Expr, functions: &HashMap<&str, &FnDecl>) -> bool {
    let e = |expr: &Expr| has_effects(expr, functions);
    match expr {
        Expr::IntLit(_) | Expr::FloatLit(_) | Expr::BoolLit(_) | Expr::Var(_) => false,
        Expr::Assign { .. }
        | Expr::CompoundAssign { .. }
        | Expr::PostIncDec { .. }
        | Expr::PreIncDec { .. } => true,
        Expr::Binary { left, right, .. } => e(left) || e(right),
        Expr::Unary { expr, .. } | Expr::Field { expr, .. } => e(expr),
        Expr::Call { name, args } => {
            functions.get(name.as_str()).is_some_and(|f| {
                f.params
                    .iter()
                    .any(|p| matches!(p.qualifier, ParamQualifier::Out | ParamQualifier::InOut))
            }) || args.iter().any(e)
        }
        Expr::MethodCall { receiver, args, .. } => e(receiver) || args.iter().any(e),
        Expr::Constructor { args, .. } => args.iter().any(e),
        Expr::Index { expr, index } => e(expr) || e(index),
        Expr::Ternary {
            cond,
            then_expr,
            else_expr,
        } => e(cond) || e(then_expr) || e(else_expr),
    }
}

/// The variables (by name; shadowing is ignored, which only makes the
/// check stricter) that evaluating an expression reads and writes.
#[derive(Default)]
struct Footprint<'e> {
    reads: HashSet<&'e str>,
    writes: HashSet<&'e str>,
    /// The writes not made through a call's `out`/`inout` argument (by an
    /// assignment or `++`/`--`): a subset of `writes`. A call's argument
    /// writes are complete when the call yields its value (GLSL copies
    /// back on return; MSL writes through a reference inside the call), so
    /// they come before the store of an assignment whose value contains
    /// the call. These may not.
    raw_writes: HashSet<&'e str>,
}

impl<'e> Footprint<'e> {
    fn absorb(&mut self, other: Self) {
        self.reads.extend(other.reads);
        self.writes.extend(other.writes);
        self.raw_writes.extend(other.raw_writes);
    }

    /// Record a write by an assignment or `++`/`--`.
    fn write_raw(&mut self, name: Option<&'e str>) {
        self.writes.extend(name);
        self.raw_writes.extend(name);
    }

    /// A variable this footprint writes and `other` reads or writes, or
    /// the other way round.
    fn conflict(&self, other: &Self) -> Option<&'e str> {
        let touched = |fp: &Self, name: &str| fp.reads.contains(name) || fp.writes.contains(name);
        self.writes
            .iter()
            .find(|name| touched(other, name))
            .or_else(|| other.writes.iter().find(|name| touched(self, name)))
            .copied()
    }
}

/// The footprint of evaluating operands with the footprints `parts`
/// unsequenced (in any order), or a variable one of them writes and
/// another uses.
fn unsequenced(parts: Vec<Footprint<'_>>) -> Result<Footprint<'_>, &str> {
    let mut all = Footprint::default();
    for part in parts {
        if let Some(name) = all.conflict(&part) {
            return Err(name);
        }
        all.absorb(part);
    }
    Ok(all)
}

/// The footprint of an expression whose operands C-like targets may
/// evaluate in any order (C++, so MSL, leaves the order of operands and
/// arguments unspecified, and an unsequenced write next to another use of
/// the same variable undefined; GLSL does not pin the order of an
/// assignment's sides or of `out` copy-back). `Err` names a variable that
/// one operand writes and another one uses: the result would depend on
/// the order, which the interpreter fixes as left to right (an assignment's
/// value before its target's indices).
fn footprint<'e>(
    expr: &'e Expr,
    functions: &HashMap<&str, &FnDecl>,
) -> Result<Footprint<'e>, &'e str> {
    let fp = |expr: &'e Expr| footprint(expr, functions);
    match expr {
        Expr::IntLit(_) | Expr::FloatLit(_) | Expr::BoolLit(_) => Ok(Footprint::default()),
        Expr::Var(name) => {
            let mut out = Footprint::default();
            out.reads.insert(name);
            Ok(out)
        }
        // `&&`, `||` and `?:` sequence their operands.
        Expr::Binary {
            left,
            op: BinaryOp::And | BinaryOp::Or,
            right,
        } => {
            let mut out = fp(left)?;
            out.absorb(fp(right)?);
            Ok(out)
        }
        Expr::Ternary {
            cond,
            then_expr,
            else_expr,
        } => {
            let mut out = fp(cond)?;
            out.absorb(fp(then_expr)?);
            out.absorb(fp(else_expr)?);
            Ok(out)
        }
        Expr::Binary { left, right, .. } => unsequenced(vec![fp(left)?, fp(right)?]),
        Expr::Unary { expr, .. } | Expr::Field { expr, .. } => fp(expr),
        Expr::Index { expr, index } => unsequenced(vec![fp(expr)?, fp(index)?]),
        Expr::Constructor { args, .. } | Expr::MethodCall { args, .. } => {
            unsequenced(args.iter().map(fp).collect::<Result<_, _>>()?)
        }
        Expr::Call { name, args } => {
            let params = functions.get(name.as_str()).map(|f| f.params.as_slice());
            let mut parts = Vec::with_capacity(args.len());
            let mut by_ref: Vec<Option<PlacePath<'_>>> = Vec::new();
            for (i, arg) in args.iter().enumerate() {
                let param = params.and_then(|p| p.get(i));
                if param.is_some_and(|p| {
                    matches!(p.qualifier, ParamQualifier::Out | ParamQualifier::InOut)
                }) {
                    // Copied back after the call, in an order the targets
                    // do not fix (and aliased by MSL references): two of
                    // them must not overlap.
                    let path = place_path(arg);
                    if let Some((root, _)) = &path
                        && by_ref
                            .iter()
                            .any(|other| places_overlap(path.as_ref(), other.as_ref()))
                    {
                        return Err(root);
                    }
                    by_ref.push(path);
                    parts.push(place_footprint(arg, functions)?);
                } else {
                    parts.push(fp(arg)?);
                }
            }
            let mut out = unsequenced(parts)?;
            out.writes
                .extend(by_ref.into_iter().flatten().map(|(root, _)| root));
            Ok(out)
        }
        // A simple assignment stores after its value is computed, and
        // that includes the writes of calls in it: only the target's
        // indices are unsequenced with the value, and the target itself
        // with the value's other writes (`x = x++`).
        Expr::Assign { target, value } => {
            let root = root_var(target);
            let value = fp(value)?;
            if let Some(root) = root.filter(|root| value.raw_writes.contains(root)) {
                return Err(root);
            }
            let mut out = unsequenced(vec![index_footprint(target, functions)?, value])?;
            out.reads.extend(root);
            out.write_raw(root);
            Ok(out)
        }
        // A compound assignment also reads its target, unsequenced with
        // the value (`x += g(x)`).
        Expr::CompoundAssign { target, value, .. } => {
            let mut out = unsequenced(vec![place_footprint(target, functions)?, fp(value)?])?;
            out.write_raw(root_var(target));
            Ok(out)
        }
        Expr::PostIncDec { expr, .. } | Expr::PreIncDec { expr, .. } => {
            let mut out = place_footprint(expr, functions)?;
            out.write_raw(root_var(expr));
            Ok(out)
        }
    }
}

/// One step from a variable to the part of it an assignment target names.
#[derive(Debug, Clone, PartialEq, Eq)]
enum PlaceStep {
    /// Vector components (a swizzle, or a constant index of a vector
    /// already swizzled).
    Components(Vec<usize>),
    /// An element, by constant index (`None`: computed).
    Element(Option<i32>),
}

/// A variable and the steps to a part of it.
type PlacePath<'e> = (&'e str, Vec<PlaceStep>);

/// The variable and the steps an assignment target names, or `None` if
/// `target` is not one.
fn place_path(target: &Expr) -> Option<PlacePath<'_>> {
    match target {
        Expr::Var(name) => Some((name, Vec::new())),
        Expr::Field { expr, field } => {
            let (root, mut steps) = place_path(expr)?;
            let picks: Vec<usize> = field.chars().filter_map(swizzle_component).collect();
            if let Some(PlaceStep::Components(outer)) = steps.last_mut() {
                *outer = picks
                    .iter()
                    .filter_map(|&i| outer.get(i).copied())
                    .collect();
            } else {
                steps.push(PlaceStep::Components(picks));
            }
            Some((root, steps))
        }
        Expr::Index { expr, index } => {
            let (root, mut steps) = place_path(expr)?;
            let constant = match index.as_ref() {
                Expr::IntLit(i) => Some(*i),
                _ => None,
            };
            match (steps.last_mut(), constant) {
                (Some(PlaceStep::Components(outer)), Some(i)) => {
                    let picked = usize::try_from(i).ok().and_then(|i| outer.get(i).copied());
                    *outer = picked.into_iter().collect();
                }
                _ => steps.push(PlaceStep::Element(constant)),
            }
            Some((root, steps))
        }
        _ => None,
    }
}

/// Whether two assignment targets can name a common part of a variable
/// (unknown targets are taken to overlap everything).
fn places_overlap(a: Option<&PlacePath<'_>>, b: Option<&PlacePath<'_>>) -> bool {
    let (Some((root_a, steps_a)), Some((root_b, steps_b))) = (a, b) else {
        return true;
    };
    if root_a != root_b {
        return false;
    }
    // Disjoint as soon as one step provably selects different parts. (A
    // swizzle next to a constant index is a vector component next to
    // another one.)
    !steps_a.iter().zip(steps_b).any(|pair| match pair {
        (PlaceStep::Components(x), PlaceStep::Components(y)) => !x.iter().any(|c| y.contains(c)),
        (PlaceStep::Components(x), PlaceStep::Element(Some(i)))
        | (PlaceStep::Element(Some(i)), PlaceStep::Components(x)) => {
            usize::try_from(*i).is_ok_and(|i| !x.contains(&i))
        }
        (PlaceStep::Element(Some(i)), PlaceStep::Element(Some(j))) => i != j,
        _ => false,
    })
}

/// The footprint of locating an assignment target: its variable is used,
/// and its index expressions are evaluated.
fn place_footprint<'e>(
    target: &'e Expr,
    functions: &HashMap<&str, &FnDecl>,
) -> Result<Footprint<'e>, &'e str> {
    match target {
        Expr::Field { expr, .. } => place_footprint(expr, functions),
        Expr::Index { expr, index } => unsequenced(vec![
            place_footprint(expr, functions)?,
            footprint(index, functions)?,
        ]),
        other => footprint(other, functions),
    }
}

/// The footprint of the index expressions of an assignment target (what
/// locating it evaluates besides naming its variable).
fn index_footprint<'e>(
    target: &'e Expr,
    functions: &HashMap<&str, &FnDecl>,
) -> Result<Footprint<'e>, &'e str> {
    match target {
        Expr::Var(_) => Ok(Footprint::default()),
        Expr::Field { expr, .. } => index_footprint(expr, functions),
        Expr::Index { expr, index } => unsequenced(vec![
            index_footprint(expr, functions)?,
            footprint(index, functions)?,
        ]),
        other => footprint(other, functions),
    }
}

// =============================================================================
// GLSL and MSL
// =============================================================================

/// Words a GLSL uniform may not be named (the ones an `SkSL` identifier
/// could be: the lexer already keeps the shared keywords out). Other user
/// names are emitted under a prefix (see [`user_ident`]).
const GLSL_RESERVED: &[&str] = &[
    "attribute",
    "varying",
    "input",
    "output",
    "precision",
    "highp",
    "mediump",
    "lowp",
    "flat",
    "smooth",
    "centroid",
    "switch",
    "case",
    "default",
    "sampler2D",
    "texture",
    "ivec2",
    "ivec3",
    "ivec4",
    "bvec2",
    "bvec3",
    "bvec4",
    "uint",
    "double",
    "long",
    "short",
    "goto",
    "typedef",
    "template",
    "this",
    "namespace",
    "using",
    "union",
    "enum",
    "class",
    "public",
    "static",
    "extern",
    "inline",
    "volatile",
    "sizeof",
    "cast",
    "unsigned",
    "superp",
    "filter",
    "common",
    "partition",
    "active",
    "asm",
    "interface",
    "noinline",
    "external",
    "fixed",
    "hvec2",
    "hvec3",
    "hvec4",
    "dvec2",
    "dvec3",
    "dvec4",
    "fvec2",
    "fvec3",
    "fvec4",
    "invariant",
    "noperspective",
    "coherent",
    "restrict",
    "readonly",
    "writeonly",
    "resource",
    "atomic_uint",
    "patch",
    "sample",
    "subroutine",
    "buffer",
    "shared",
    "precise",
    "uvec2",
    "uvec3",
    "uvec4",
    "row_major",
    "packed",
    "sampler3DRect",
    // The host's stage entry point, `void main()`.
    "main",
];

/// The longest identifier GLSL ES 3.00 and GLSL 4.50 accept.
const GLSL_MAX_IDENT_LEN: usize = 1024;

/// Whether `name` is a GLSL type name an `SkSL` identifier could be:
/// `dvec3`, `mat2x3`, `dmat4`, `isampler2D`, `uimageCube`, ...
fn is_glsl_type_name(name: &str) -> bool {
    let dims = |s: &str| matches!(s, "2" | "3" | "4");
    let matrix = |s: &str| dims(s) || s.split_once('x').is_some_and(|(c, r)| dims(c) && dims(r));
    if let Some(rest) = name
        .strip_prefix("dmat")
        .or_else(|| name.strip_prefix("mat"))
    {
        return matrix(rest);
    }
    // The opaque types are a kind followed by exactly one of the GLSL
    // dimension suffixes, so `textureCoord` or `imageSize` stay ordinary
    // names.
    let opaque = |rest: Option<&str>| {
        rest.is_some_and(|r| {
            let r = r.strip_suffix("Shadow").unwrap_or(r);
            let r = r.strip_suffix("Array").unwrap_or(r);
            matches!(
                r,
                "" | "1D" | "2D" | "3D" | "Cube" | "2DRect" | "Buffer" | "2DMS" | "ExternalOES"
            )
        })
    };
    let base = name.strip_prefix(['i', 'u']).unwrap_or(name);
    for kind in ["sampler", "image", "texture"] {
        for rest in [name.strip_prefix(kind), base.strip_prefix(kind)] {
            // A bare kind (`texture`, `image`) is an ordinary name; only
            // `sampler` alone and suffixed kinds are types.
            if rest.is_some_and(|r| !r.is_empty() || kind == "sampler") && opaque(rest) {
                return true;
            }
        }
    }
    matches!(base.strip_prefix("subpassInput"), Some("" | "MS"))
}

/// Words an MSL (C++14) field of `struct Uniforms` may not be named, and
/// names the generated code uses itself. Other user names are emitted
/// under a prefix (see [`user_ident`]).
const MSL_RESERVED: &[&str] = &[
    "uniforms",
    "Uniforms",
    "auto",
    "class",
    "template",
    "typename",
    "namespace",
    "using",
    "operator",
    "new",
    "delete",
    "this",
    "public",
    "private",
    "protected",
    "virtual",
    "static",
    "extern",
    "inline",
    "register",
    "volatile",
    "unsigned",
    "signed",
    "char",
    "short",
    "long",
    "double",
    "goto",
    "sizeof",
    "typedef",
    "union",
    "enum",
    "try",
    "catch",
    "throw",
    "friend",
    "constant",
    "kernel",
    "vertex",
    "fragment",
    "sampler",
    "texture2d",
    "float2",
    "float3",
    "float4",
    "float2x2",
    "float3x3",
    "float4x4",
    "int2",
    "int3",
    "int4",
    "uint",
    "switch",
    "case",
    "default",
    "nullptr",
    "constexpr",
    "decltype",
    "explicit",
    "mutable",
    "noexcept",
    "thread_local",
    "alignas",
    "alignof",
    "asm",
    "metal",
    // Metal address spaces and function qualifiers.
    "device",
    "thread",
    "threadgroup",
    "threadgroup_imageblock",
    "ray_data",
    "object_data",
    "stitchable",
    // The rest of C++17/20's keywords and its alternative tokens.
    "and",
    "and_eq",
    "bitand",
    "bitor",
    "compl",
    "not",
    "not_eq",
    "or",
    "or_eq",
    "xor",
    "xor_eq",
    "static_cast",
    "dynamic_cast",
    "reinterpret_cast",
    "const_cast",
    "static_assert",
    "typeid",
    "export",
    "requires",
    "concept",
    "consteval",
    "constinit",
    "co_await",
    "co_return",
    "co_yield",
    "char8_t",
    "char16_t",
    "char32_t",
    "wchar_t",
    // Names of the standard library and `metal` namespace a declaration
    // would collide with.
    "size_t",
    "ptrdiff_t",
    "int8_t",
    "int16_t",
    "int32_t",
    "int64_t",
    "uint8_t",
    "uint16_t",
    "uint32_t",
    "uint64_t",
    "texture1d",
    "texture2d_array",
    "texture3d",
    "texturecube",
    "depth2d",
];

/// Whether `name` is a Metal scalar, vector or matrix type name: `bool2`,
/// `ushort`, `half3x2`, `packed_float3`, ...
fn is_msl_type_name(name: &str) -> bool {
    let name = name.strip_prefix("packed_").unwrap_or(name);
    let dims = |s: &str| matches!(s, "2" | "3" | "4");
    for scalar in [
        "bool", "char", "uchar", "short", "ushort", "int", "uint", "long", "ulong", "half",
        "float", "bfloat",
    ] {
        if let Some(rest) = name.strip_prefix(scalar) {
            if rest.is_empty() || dims(rest) {
                return true;
            }
            if matches!(scalar, "half" | "float" | "bfloat")
                && rest
                    .split_once('x')
                    .is_some_and(|(c, r)| dims(c) && dims(r))
            {
                return true;
            }
        }
    }
    false
}

/// The name the effect's `main` is emitted under in GLSL and MSL.
///
/// Both targets reserve `main`: GLSL for the stage's own `void main()`,
/// which the host writes to call this one, and Metal (C++) for the
/// program entry point, which must return `int`. The `sk_` prefix is
/// reserved for generated names (see [`CLike::check_user_ident`]), so no
/// user identifier can collide with it.
pub const ENTRY_POINT: &str = "sk_main";

/// The name a user identifier the host never sees (a local, parameter,
/// top-level constant or function other than `main`) is emitted under in
/// GLSL and MSL: `sk_u_<name>`, or `sk_v_<rest>` for `_<rest>` (so that no
/// `__` appears). Users cannot declare `sk_` names and the generated names
/// never start with `sk_u_` or `sk_v_`, so the emitted name cannot collide
/// with a keyword, type or library function of either target, with a
/// uniform, or with the generated code's own names; distinct user names
/// stay distinct.
pub fn user_ident(name: &str) -> String {
    name.strip_prefix('_')
        .map_or_else(|| format!("sk_u_{name}"), |rest| format!("sk_v_{rest}"))
}

/// The name `name`, a user function, is emitted under in GLSL and MSL.
fn entry_name(name: &str) -> String {
    if name == "main" {
        ENTRY_POINT.to_string()
    } else {
        user_ident(name)
    }
}

/// Generator for the C-like targets.
pub struct CLike<'a> {
    dialect: Dialect,
    env: Env<'a>,
    /// MSL: every function takes the uniform struct as its first argument.
    pass_uniforms: bool,
    /// GLSL: the generated code calls [`GLSL_INT_HELPERS`].
    uses_int_helpers: bool,
    /// Generating a constant initializer, which cannot call functions.
    in_constant: bool,
    /// How deeply [`Self::expr`] calls nest: a full expression (the
    /// outermost call) is checked for an order-dependent side effect.
    expr_depth: usize,
    /// MSL: the `out`-argument helpers (see [`Self::msl_out_call`]) the
    /// function being generated calls, emitted before it.
    out_helpers: Vec<String>,
    /// MSL: how many `out`-argument helpers have been made, for their names.
    out_helper_count: usize,
}

/// GLSL helpers for integer division and remainder with the interpreter's
/// meaning: dividing by zero yields 0, and `INT_MIN / -1` wraps (GLSL
/// leaves all of these undefined, as it does `%` of negative operands).
pub const GLSL_INT_HELPERS: &str = "\
int sk_idiv(int a, int b) { return b == 0 ? 0 : b == -1 ? 0 - a : a / b; }
int sk_imod(int a, int b) { return (b == 0 || b == -1) ? 0 : a - b * (a / b); }
";

/// MSL helper functions for the built-ins Metal lacks or defines
/// differently (`fmod` truncates; `mod` floors), and for integer division
/// and remainder with the interpreter's meaning (0 for a zero divisor,
/// wrapping `INT_MIN / -1`), which C++ leaves undefined.
pub const MSL_HELPERS: &str = "\
template <typename T, typename U> inline T sk_mod(T x, U y) { return x - y * floor(x / y); }
template <typename T> inline T sk_radians(T x) { return x * 0.017453292519943295f; }
template <typename T> inline T sk_degrees(T x) { return x * 57.29577951308232f; }
inline int sk_idiv(int a, int b) { return b == 0 ? 0 : b == -1 ? int(0u - uint(a)) : a / b; }
inline int sk_imod(int a, int b) { return (b == 0 || b == -1) ? 0 : a % b; }
";

impl<'a> CLike<'a> {
    /// A generator for `program`. `pass_uniforms` (MSL only) says whether
    /// the program has a uniform struct to thread through its functions.
    pub fn new(program: &'a SkslProgram, dialect: Dialect, pass_uniforms: bool) -> Self {
        Self {
            dialect,
            env: Env::new(program),
            pass_uniforms: pass_uniforms && dialect == Dialect::Msl,
            uses_int_helpers: false,
            in_constant: false,
            expr_depth: 0,
            out_helpers: Vec::new(),
            out_helper_count: 0,
        }
    }

    /// Give the values of the `int` top-level constants, so that integer
    /// arithmetic on them is folded.
    pub fn set_int_constants(&mut self, values: HashMap<String, i32>) {
        self.env.int_constants = values;
    }

    /// Whether the generated code calls [`GLSL_INT_HELPERS`] (GLSL only;
    /// MSL always declares its helpers).
    pub const fn uses_int_helpers(&self) -> bool {
        self.uses_int_helpers
    }

    /// The initializer of a top-level constant: like [`Self::expr`], but
    /// an error if it would need a helper call (GLSL and MSL constant
    /// initializers cannot call functions).
    pub fn constant_expr(&mut self, expr: &Expr) -> EmitResult<String> {
        self.in_constant = true;
        let text = self.expr(expr);
        self.in_constant = false;
        text
    }

    /// An integer operator with the interpreter's meaning where the
    /// target's own differs, or `None` where it does not.
    fn int_binary(&mut self, op: BinaryOp, l: &str, r: &str) -> Option<EmitResult<String>> {
        Some(match op {
            BinaryOp::Div => self.int_helper("sk_idiv", l, r),
            BinaryOp::Mod => self.int_helper("sk_imod", l, r),
            // The count is taken modulo the width, as in the interpreter
            // (GLSL and MSL leave counts outside 0..32 undefined, MSL also
            // left shifts of negative values).
            BinaryOp::Shl if self.dialect == Dialect::Msl => {
                Ok(format!("int(uint({l}) << uint({r} & 31))"))
            }
            BinaryOp::Shl | BinaryOp::Shr => Ok(format!("({l} {} ({r} & 31))", op.glsl_str())),
            _ => return None,
        })
    }

    /// `left op right`.
    fn binary(&mut self, left: &Expr, op: BinaryOp, right: &Expr) -> EmitResult<String> {
        let l = self.expr(left)?;
        let r = self.expr(right)?;
        let compared = self.env.type_of(left);
        if compared == SkslType::Int
            && self.env.type_of(right) == SkslType::Int
            && let Some(text) = self.int_binary(op, &l, &r)
        {
            return text;
        }
        // Comparing vectors yields a vector in MSL.
        Ok(
            if self.dialect == Dialect::Msl
                && compared.is_vector()
                && matches!(op, BinaryOp::Eq | BinaryOp::NotEq)
            {
                let fold = if matches!(op, BinaryOp::Eq) {
                    "all"
                } else {
                    "any"
                };
                format!("{fold}({l} {} {r})", op.glsl_str())
            } else {
                format!("({l} {} {r})", op.glsl_str())
            },
        )
    }

    /// `target op= value`.
    fn compound_assign(&mut self, target: &Expr, op: BinaryOp, value: &Expr) -> EmitResult<String> {
        if matches!(target, Expr::Var(_))
            && op == BinaryOp::Div
            && self.env.type_of(target) == SkslType::Int
            && self.env.type_of(value) == SkslType::Int
        {
            // `x /= v` as `x = x / v`, so that the integer division gets
            // the interpreter's meaning (the target is a plain variable, so
            // naming it twice evaluates nothing twice).
            let operation = Expr::Binary {
                left: Box::new(target.clone()),
                op,
                right: Box::new(value.clone()),
            };
            return Ok(format!(
                "({} = {})",
                self.expr(target)?,
                self.expr(&operation)?
            ));
        }
        Ok(format!(
            "({} {}= {})",
            self.expr(target)?,
            op.glsl_str(),
            self.expr(value)?
        ))
    }

    /// Integer division or remainder through a helper.
    fn int_helper(&mut self, helper: &str, l: &str, r: &str) -> EmitResult<String> {
        if self.in_constant {
            return Err(
                "integer division in a constant initializer has no constant-expression \
                        form here (the target leaves division by zero undefined); compute it \
                        in `main`"
                    .to_string(),
            );
        }
        if self.dialect == Dialect::Glsl {
            self.uses_int_helpers = true;
        }
        Ok(format!("{helper}({l}, {r})"))
    }

    /// The target's name for a type.
    pub const fn type_name(&self, ty: &SkslType) -> &'static str {
        match self.dialect {
            Dialect::Glsl => ty.glsl_name(),
            Dialect::Msl => match ty {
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
            },
        }
    }

    /// The name of the target, for messages.
    const fn target(&self) -> &'static str {
        match self.dialect {
            Dialect::Glsl => "GLSL",
            Dialect::Msl => "MSL",
        }
    }

    /// Check that `name`, a user identifier the host never sees, can be
    /// emitted under [`user_ident`]: it must not start with `sk_` (the
    /// generated code's prefix) nor contain `__` (reserved in GLSL and
    /// C++), and in GLSL the emitted name must fit its length limit.
    /// Nothing else matters: the prefix keeps it clear of every keyword,
    /// type and library function.
    pub fn check_user_ident(&self, name: &str) -> EmitResult<()> {
        if name.starts_with("sk_") || name.contains("__") {
            return Err(format!(
                "the identifier '{name}' is reserved in {} (`sk_` names and names with \
                 `__`); rename it",
                self.target()
            ));
        }
        if self.dialect == Dialect::Glsl && user_ident(name).len() > GLSL_MAX_IDENT_LEN {
            return Err(format!(
                "the identifier '{name}' is too long for GLSL (emitted with a prefix, it \
                 would exceed {GLSL_MAX_IDENT_LEN} characters)"
            ));
        }
        Ok(())
    }

    /// `name`, a user identifier the host never sees, checked (see
    /// [`Self::check_user_ident`]) and as emitted.
    pub fn user_name(&self, name: &str) -> EmitResult<String> {
        self.check_user_ident(name)?;
        Ok(user_ident(name))
    }

    /// Check that `name` can name a uniform, which keeps its name (the host
    /// binds it by name): a GLSL global, an MSL field of `struct
    /// Uniforms`.
    pub fn check_uniform_ident(&self, name: &str) -> EmitResult<()> {
        if self.dialect == Dialect::Glsl && name.len() > GLSL_MAX_IDENT_LEN {
            return Err(format!(
                "the identifier '{name}' is too long for GLSL (at most \
                 {GLSL_MAX_IDENT_LEN} characters)"
            ));
        }
        let (reserved, target) = match self.dialect {
            Dialect::Glsl => (GLSL_RESERVED, "GLSL"),
            Dialect::Msl => (MSL_RESERVED, "MSL"),
        };
        let prefix_taken = match self.dialect {
            // `sk_` names the generated helpers (`sk_idiv`, `sk_imod`).
            Dialect::Glsl => {
                name.starts_with("gl_") || name.starts_with("sk_") || name.contains("__")
            }
            Dialect::Msl => name.starts_with("sk_") || name.contains("__"),
        };
        let type_name = match self.dialect {
            Dialect::Glsl => is_glsl_type_name(name),
            Dialect::Msl => is_msl_type_name(name),
        };
        if prefix_taken || type_name || reserved.contains(&name) {
            return Err(format!(
                "the identifier '{name}' is reserved in {target}; rename it"
            ));
        }
        Ok(())
    }

    /// One function definition.
    pub fn function(&mut self, func: &FnDecl) -> EmitResult<String> {
        if func.name != "main" {
            self.check_user_ident(&func.name)?;
        }
        // A function named like a built-in would be emitted under another
        // name and so be fine on the targets, but the validator and the
        // interpreter let it hide the built-in, which `SkSL` does not.
        if builtin_arity(&func.name).is_some() {
            return Err(format!(
                "the function '{}' has the name of a built-in; rename it",
                func.name
            ));
        }
        let mut output = String::new();
        output.push_str(self.type_name(&func.return_type));
        output.push(' ');
        output.push_str(&entry_name(&func.name));
        output.push('(');
        let mut first = !self.pass_uniforms;
        if self.pass_uniforms {
            // The entry point receives the uniforms in a buffer, in the
            // `constant` address space.
            output.push_str("constant Uniforms& uniforms");
        }
        self.out_helpers.clear();
        self.env.scopes.clear();
        self.env.push();
        for param in &func.params {
            let name = self.user_name(&param.name)?;
            if !first {
                output.push_str(", ");
            }
            first = false;
            let by_ref = matches!(param.qualifier, ParamQualifier::Out | ParamQualifier::InOut);
            let ty = self.type_name(&param.ty);
            match (self.dialect, param.qualifier) {
                (Dialect::Glsl, ParamQualifier::Out) => {
                    let _ = write!(output, "out {ty} {name}");
                }
                (Dialect::Glsl, ParamQualifier::InOut) => {
                    let _ = write!(output, "inout {ty} {name}");
                }
                // Metal wants the address space of every reference.
                (Dialect::Msl, _) if by_ref => {
                    let _ = write!(output, "thread {ty}& {name}");
                }
                _ => {
                    let _ = write!(output, "{ty} {name}");
                }
            }
            self.env
                .declare(&param.name, param.ty.clone(), Binding::Local);
        }
        output.push_str(") {\n");
        // The body's outermost block shares the parameters' scope.
        match &func.body {
            Stmt::Block(stmts) => {
                for stmt in stmts {
                    self.stmt(stmt, 1, &mut output)?;
                }
            }
            other => self.stmt(other, 1, &mut output)?,
        }
        output.push_str("}\n");
        self.env.pop();
        // The helpers call functions defined before this one.
        let mut helpers = std::mem::take(&mut self.out_helpers).concat();
        helpers.push_str(&output);
        Ok(helpers)
    }

    /// MSL: a call of `func` with an `out`/`inout` argument that is not a
    /// plain variable. A Metal reference cannot bind to a vector component
    /// (`v.x`, `v.zw`, `v[i]`, `m[0][1]`), so the call goes through a
    /// helper (like Skia's `_skOutParamHelper`s) that takes each such
    /// argument's variable by reference and its indices by value, copies
    /// the argument into a temporary (`inout`), calls `func` with the
    /// temporaries and copies them back in argument order: the places are
    /// located before the call and written after it, as in the
    /// interpreter.
    fn msl_out_call(&mut self, func: &FnDecl, args: &[Expr]) -> EmitResult<String> {
        let helper = format!("sk_out{}_{}", self.out_helper_count, func.name);
        self.out_helper_count += 1;
        let mut params = Vec::new();
        let mut outer = Vec::new();
        let mut inner = Vec::new();
        let mut copy_in = String::new();
        let mut copy_back = String::new();
        if self.pass_uniforms {
            params.push("constant Uniforms& uniforms".to_string());
            outer.push("uniforms".to_string());
            inner.push("uniforms".to_string());
        }
        for (i, (param, arg)) in func.params.iter().zip(args).enumerate() {
            let ty = self.type_name(&param.ty);
            let by_ref = matches!(param.qualifier, ParamQualifier::Out | ParamQualifier::InOut);
            if by_ref && !matches!(arg, Expr::Var(_)) {
                let mut indices = 0;
                let place = self.msl_place(arg, i, &mut indices, &mut params, &mut outer)?;
                let temp = format!("sk_t{i}");
                if param.qualifier == ParamQualifier::InOut {
                    let _ = writeln!(copy_in, "    {ty} {temp} = {place};");
                } else {
                    let _ = writeln!(copy_in, "    {ty} {temp};");
                }
                let _ = writeln!(copy_back, "    {place} = {temp};");
                inner.push(temp);
            } else {
                let name = format!("sk_a{i}");
                params.push(if by_ref {
                    format!("thread {ty}& {name}")
                } else {
                    format!("{ty} {name}")
                });
                outer.push(self.expr(arg)?);
                inner.push(name);
            }
        }
        let ret = self.type_name(&func.return_type);
        let call = format!("{}({})", entry_name(&func.name), inner.join(", "));
        let void = matches!(func.return_type, SkslType::Void);
        let mut text = format!("{ret} {helper}({}) {{\n{copy_in}", params.join(", "));
        if void {
            let _ = writeln!(text, "    {call};");
        } else {
            let _ = writeln!(text, "    {ret} sk_r = {call};");
        }
        text.push_str(&copy_back);
        if !void {
            text.push_str("    return sk_r;\n");
        }
        text.push_str("}\n\n");
        self.out_helpers.push(text);
        Ok(format!("{helper}({})", outer.join(", ")))
    }

    /// The place of `out` argument `i` inside its helper: the variable
    /// becomes a reference parameter `sk_a<i>` and each index a value
    /// parameter `sk_a<i>_<k>`, whose call-site texts go to `outer`.
    fn msl_place(
        &mut self,
        arg: &Expr,
        i: usize,
        indices: &mut usize,
        params: &mut Vec<String>,
        outer: &mut Vec<String>,
    ) -> EmitResult<String> {
        match arg {
            Expr::Var(name) => {
                let Some((ty, Binding::Local)) = self.env.lookup(name) else {
                    return Err(format!("'{name}' cannot be written"));
                };
                let param = format!("sk_a{i}");
                params.push(format!("thread {}& {param}", self.type_name(&ty)));
                outer.push(user_ident(name));
                Ok(param)
            }
            Expr::Field { expr, field } => {
                let base = self.msl_place(expr, i, indices, params, outer)?;
                Ok(format!("{base}.{}", xyzw(field)))
            }
            Expr::Index { expr, index } => {
                let base = self.msl_place(expr, i, indices, params, outer)?;
                let param = format!("sk_a{i}_{indices}");
                *indices += 1;
                let ty = self.env.type_of(index);
                params.push(format!("{} {param}", self.type_name(&ty)));
                outer.push(self.expr(index)?);
                Ok(format!("{base}[{param}]"))
            }
            _ => Err("an `out` argument must be a variable or a part of one".to_string()),
        }
    }

    /// A braced body with a scope of its own.
    fn block(&mut self, stmt: &Stmt, indent: usize, output: &mut String) -> EmitResult<()> {
        let ind = "    ".repeat(indent);
        output.push_str("{\n");
        self.env.push();
        match stmt {
            Stmt::Block(stmts) => {
                for s in stmts {
                    self.stmt(s, indent + 1, output)?;
                }
            }
            other => self.stmt(other, indent + 1, output)?,
        }
        self.env.pop();
        let _ = writeln!(output, "{ind}}}");
        Ok(())
    }

    /// `T a = x, b` for one declaration or a group, declaring the names.
    fn declaration(&mut self, decls: &[&Stmt]) -> EmitResult<String> {
        let mut ty_name = "";
        let mut parts = Vec::with_capacity(decls.len());
        for decl in decls {
            if let Stmt::VarDecl { ty, name, init, .. } = decl {
                let emitted = self.user_name(name)?;
                ty_name = self.type_name(ty);
                let part = match init {
                    Some(init) => format!("{emitted} = {}", self.expr(init)?),
                    None => emitted,
                };
                parts.push(part);
                self.env.declare(name, ty.clone(), Binding::Local);
            }
        }
        // `const` is not carried over: GLSL ES wants a constant expression
        // after it, and the validator already rejected every write.
        Ok(format!("{ty_name} {}", parts.join(", ")))
    }

    #[allow(
        clippy::too_many_lines,
        reason = "one match arm per Stmt variant; splitting would obscure the pairing with the other generator"
    )]
    fn stmt(&mut self, stmt: &Stmt, indent: usize, output: &mut String) -> EmitResult<()> {
        let ind = "    ".repeat(indent);
        match stmt {
            Stmt::Expr(expr) => {
                let _ = writeln!(output, "{ind}{};", self.expr(expr)?);
            }
            Stmt::VarDecl { .. } => {
                let _ = writeln!(output, "{ind}{};", self.declaration(&[stmt])?);
            }
            Stmt::Decls(decls) => {
                let decls: Vec<&Stmt> = decls.iter().collect();
                let _ = writeln!(output, "{ind}{};", self.declaration(&decls)?);
            }
            Stmt::Block(_) => {
                output.push_str(&ind);
                self.block(stmt, indent, output)?;
            }
            Stmt::If {
                cond,
                then_branch,
                else_branch,
            } => {
                let _ = write!(output, "{ind}if ({}) ", self.expr(cond)?);
                self.block(then_branch, indent, output)?;
                // `else if` chains stay flat (they can be long).
                let mut rest = else_branch.as_deref();
                while let Some(else_b) = rest {
                    if let Stmt::If {
                        cond,
                        then_branch,
                        else_branch,
                    } = else_b
                    {
                        let _ = write!(output, "{ind}else if ({}) ", self.expr(cond)?);
                        self.block(then_branch, indent, output)?;
                        rest = else_branch.as_deref();
                    } else {
                        let _ = write!(output, "{ind}else ");
                        self.block(else_b, indent, output)?;
                        rest = None;
                    }
                }
            }
            Stmt::For {
                init,
                cond,
                update,
                body,
            } => {
                self.env.push();
                let _ = write!(output, "{ind}for (");
                match init.as_deref() {
                    Some(Stmt::Decls(decls)) => {
                        let decls: Vec<&Stmt> = decls.iter().collect();
                        output.push_str(&self.declaration(&decls)?);
                    }
                    Some(decl @ Stmt::VarDecl { .. }) => {
                        output.push_str(&self.declaration(&[decl])?);
                    }
                    Some(Stmt::Expr(expr)) => output.push_str(&self.expr(expr)?),
                    Some(_) => {
                        return Err("unsupported statement in a for-loop header".into());
                    }
                    None => {}
                }
                output.push_str("; ");
                if let Some(cond) = cond {
                    output.push_str(&self.expr(cond)?);
                }
                output.push_str("; ");
                if let Some(update) = update {
                    output.push_str(&self.expr(update)?);
                }
                output.push_str(") ");
                self.block(body, indent, output)?;
                self.env.pop();
            }
            Stmt::While { cond, body } => {
                let _ = write!(output, "{ind}while ({}) ", self.expr(cond)?);
                self.block(body, indent, output)?;
            }
            Stmt::DoWhile { body, cond } => {
                let _ = write!(output, "{ind}do ");
                self.block(body, indent, output)?;
                let _ = writeln!(output, "{ind}while ({});", self.expr(cond)?);
            }
            Stmt::Return(expr) => match expr {
                Some(expr) => {
                    let _ = writeln!(output, "{ind}return {};", self.expr(expr)?);
                }
                None => {
                    let _ = writeln!(output, "{ind}return;");
                }
            },
            Stmt::Break => {
                let _ = writeln!(output, "{ind}break;");
            }
            Stmt::Continue => {
                let _ = writeln!(output, "{ind}continue;");
            }
            Stmt::Discard => {
                let word = match self.dialect {
                    Dialect::Glsl => "discard",
                    Dialect::Msl => "discard_fragment()",
                };
                let _ = writeln!(output, "{ind}{word};");
            }
        }
        Ok(())
    }

    fn args(&mut self, args: &[Expr]) -> EmitResult<Vec<String>> {
        args.iter().map(|a| self.expr(a)).collect()
    }

    /// A built-in call, by the target's name and argument shapes.
    fn builtin(&mut self, name: &str, args: &[Expr]) -> EmitResult<String> {
        let types: Vec<SkslType> = args.iter().map(|a| self.env.type_of(a)).collect();
        let result = builtin_result_type(name, &types).unwrap_or(SkslType::Float);
        let mut texts = self.args(args)?;
        let msl = self.dialect == Dialect::Msl;
        // `pow` has no (vector, scalar) form on either target.
        if name == "pow" && result.is_vector() && !types[1].is_vector() {
            texts[1] = format!("{}({})", self.type_name(&result), texts[1]);
        }
        let scalar = !types.first().is_some_and(SkslType::is_vector);
        let target_name = match (name, args.len()) {
            ("atan2", _) | ("atan", 2) => {
                if msl {
                    "atan2"
                } else {
                    "atan"
                }
            }
            ("inversesqrt", _) if msl => "rsqrt",
            ("mod", _) if msl => "sk_mod",
            ("radians", _) if msl => "sk_radians",
            ("degrees", _) if msl => "sk_degrees",
            // Metal's geometric functions take vectors only.
            ("dot", _) if msl && scalar => return Ok(format!("({} * {})", texts[0], texts[1])),
            ("length", _) if msl && scalar => return Ok(format!("fabs({})", texts[0])),
            ("distance", _) if msl && scalar => {
                return Ok(format!("fabs({} - {})", texts[0], texts[1]));
            }
            ("normalize", _) if msl && scalar => return Ok(format!("sign({})", texts[0])),
            ("reflect" | "refract", _) if msl && scalar => {
                return Err(format!("'{name}' of scalars is not available in MSL"));
            }
            (other, _) => other,
        };
        // Every other name in scope is a renamed user name or a uniform,
        // which keeps its own: in GLSL (where uniforms are globals) one
        // named like the function emitted for another would hide it.
        if self.dialect == Dialect::Glsl
            && target_name != name
            // Locals are renamed, so only a uniform can hide it, whatever
            // shadows the uniform in SkSL.
            && self.env.uniforms.contains_key(target_name)
        {
            return Err(format!(
                "the uniform '{target_name}' hides the GLSL function '{name}' is emitted \
                 as; rename it"
            ));
        }
        Ok(format!("{target_name}({})", texts.join(", ")))
    }

    /// An expression (also used for constant initializers).
    ///
    /// A full expression whose value would depend on the order in which
    /// the target evaluates operands (a side effect on a variable that
    /// another operand uses) is an error: see [`footprint`].
    pub fn expr(&mut self, expr: &Expr) -> EmitResult<String> {
        if self.expr_depth == 0
            && let Err(name) = footprint(expr, &self.env.functions)
        {
            let target = match self.dialect {
                Dialect::Glsl => "GLSL",
                Dialect::Msl => "MSL",
            };
            return Err(format!(
                "an expression both changes '{name}' and uses it elsewhere, and {target} code \
                 does not fix the order of the two; split the expression into statements"
            ));
        }
        self.expr_depth += 1;
        let text = self.expr_inner(expr);
        self.expr_depth -= 1;
        text
    }

    fn expr_inner(&mut self, expr: &Expr) -> EmitResult<String> {
        if matches!(expr, Expr::Binary { .. } | Expr::Unary { .. })
            && let Some(value) = self.env.fold_int(expr)
        {
            // Constant integer arithmetic, folded with the
            // interpreter's wrapping (overflowing constant expressions
            // are errors or undefined in the targets).
            return Ok(int_literal(value, ""));
        }
        Ok(match expr {
            Expr::IntLit(n) => int_literal(*n, ""),
            Expr::FloatLit(n) => float_literal(*n)?,
            Expr::BoolLit(b) => b.to_string(),
            Expr::Var(name) => match self.env.lookup(name) {
                Some((_, Binding::Uniform)) => match self.dialect {
                    Dialect::Msl => format!("uniforms.{name}"),
                    Dialect::Glsl => name.clone(),
                },
                _ => user_ident(name),
            },
            Expr::Binary { left, op, right } => self.binary(left, *op, right)?,
            Expr::Unary { op, expr } => format!("({}{})", op.glsl_str(), self.expr(expr)?),
            Expr::Call { name, args } => {
                if self.env.is_user_fn(name) {
                    if self.dialect == Dialect::Msl
                        && let Some(&func) = self.env.functions.get(name.as_str())
                        && func.params.iter().zip(args).any(|(p, a)| {
                            matches!(p.qualifier, ParamQualifier::Out | ParamQualifier::InOut)
                                && !matches!(a, Expr::Var(_))
                        })
                    {
                        return self.msl_out_call(func, args);
                    }
                    let mut texts = self.args(args)?;
                    if self.pass_uniforms {
                        texts.insert(0, "uniforms".to_string());
                    }
                    format!("{}({})", entry_name(name), texts.join(", "))
                } else {
                    self.builtin(name, args)?
                }
            }
            Expr::MethodCall {
                receiver,
                method,
                args,
            } => {
                // Child eval: emitted as a helper-call naming convention
                // (`<child>_eval(...)`); GPU backends bind child shaders as
                // functions/samplers under this name.
                let receiver = match receiver.as_ref() {
                    Expr::Var(name) => name.clone(),
                    other => self.expr(other)?,
                };
                format!("{receiver}_{method}({})", self.args(args)?.join(", "))
            }
            Expr::Constructor { ty, args } => {
                let texts = self.args(args)?;
                // MSL has no vector-from-wider-vector constructor.
                if self.dialect == Dialect::Msl
                    && let (Some(want), [arg]) = (ty.vector_size(), args.as_slice())
                    && let Some(have) = self.env.type_of(arg).vector_size()
                    && have > want
                {
                    format!("({}).{}", texts[0], &"xyzw"[..want])
                } else {
                    format!("{}({})", self.type_name(ty), texts.join(", "))
                }
            }
            Expr::Field { expr, field } => {
                let field = match self.dialect {
                    Dialect::Glsl => field.clone(),
                    Dialect::Msl => xyzw(field),
                };
                format!("{}.{field}", self.expr(expr)?)
            }
            Expr::Index { expr, index } => {
                format!("{}[{}]", self.expr(expr)?, self.expr(index)?)
            }
            Expr::Ternary {
                cond,
                then_expr,
                else_expr,
            } => format!(
                "({} ? {} : {})",
                self.expr(cond)?,
                self.expr(then_expr)?,
                self.expr(else_expr)?
            ),
            Expr::Assign { target, value } => {
                format!("({} = {})", self.expr(target)?, self.expr(value)?)
            }
            Expr::CompoundAssign { target, op, value } => {
                self.compound_assign(target, *op, value)?
            }
            // Parenthesised: `(++v).x` must not print as `++v.x`.
            Expr::PostIncDec { expr, inc } => {
                format!("({}{})", self.expr(expr)?, if *inc { "++" } else { "--" })
            }
            Expr::PreIncDec { expr, inc } => {
                format!("({}{})", if *inc { "++" } else { "--" }, self.expr(expr)?)
            }
        })
    }
}

// =============================================================================
// WGSL
// =============================================================================

/// WGSL keywords and reserved words: never usable as identifiers.
const WGSL_KEYWORDS: &[&str] = &[
    "alias",
    "break",
    "case",
    "const",
    "const_assert",
    "continue",
    "continuing",
    "default",
    "diagnostic",
    "discard",
    "else",
    "enable",
    "false",
    "fn",
    "for",
    "if",
    "let",
    "loop",
    "override",
    "requires",
    "return",
    "struct",
    "switch",
    "true",
    "var",
    "while",
    "NULL",
    "Self",
    "abstract",
    "active",
    "alignas",
    "alignof",
    "as",
    "asm",
    "asm_fragment",
    "async",
    "attribute",
    "auto",
    "await",
    "become",
    "binding_array",
    "cast",
    "catch",
    "class",
    "co_await",
    "co_return",
    "co_yield",
    "coherent",
    "column_major",
    "common",
    "compile",
    "compile_fragment",
    "concept",
    "const_cast",
    "consteval",
    "constexpr",
    "constinit",
    "crate",
    "debugger",
    "decltype",
    "delete",
    "demote",
    "demote_to_helper",
    "do",
    "dynamic_cast",
    "enum",
    "explicit",
    "export",
    "extends",
    "extern",
    "external",
    "fallthrough",
    "filter",
    "final",
    "finally",
    "friend",
    "from",
    "fxgroup",
    "get",
    "goto",
    "groupshared",
    "highp",
    "impl",
    "implements",
    "import",
    "inline",
    "instanceof",
    "interface",
    "layout",
    "lowp",
    "macro",
    "macro_rules",
    "match",
    "mediump",
    "meta",
    "mod",
    "module",
    "move",
    "mut",
    "mutable",
    "namespace",
    "new",
    "nil",
    "noexcept",
    "noinline",
    "nointerpolation",
    "non_coherent",
    "noncopyable",
    "noperspective",
    "null",
    "nullptr",
    "of",
    "operator",
    "package",
    "packoffset",
    "partition",
    "pass",
    "patch",
    "pixelfragment",
    "precise",
    "precision",
    "premerge",
    "priv",
    "protected",
    "pub",
    "public",
    "readonly",
    "ref",
    "regardless",
    "register",
    "reinterpret_cast",
    "require",
    "resource",
    "restrict",
    "self",
    "set",
    "shared",
    "sizeof",
    "smooth",
    "snorm",
    "static",
    "static_assert",
    "static_cast",
    "std",
    "subroutine",
    "super",
    "target",
    "template",
    "this",
    "thread_local",
    "throw",
    "trait",
    "try",
    "type",
    "typedef",
    "typeid",
    "typename",
    "typeof",
    "union",
    "unless",
    "unorm",
    "unsafe",
    "unsized",
    "use",
    "using",
    "varying",
    "virtual",
    "volatile",
    "wgsl",
    "where",
    "with",
    "writeonly",
    "yield",
    // Reserved by naga (wgpu's WGSL compiler, 23 and 30) beyond the
    // spec's list: type names and words naga refuses as identifiers, even
    // as a field accessed with `uniforms.<name>`.
    "CompileShader",
    "ComputeShader",
    "DomainShader",
    "GeometryShader",
    "Hullshader",
    "array",
    "atomic",
    "bitcast",
    "bool",
    "f16",
    "f32",
    "handle",
    "i32",
    "i64",
    "inout",
    "mat2x2",
    "mat2x3",
    "mat2x4",
    "mat3x2",
    "mat3x3",
    "mat3x4",
    "mat4x2",
    "mat4x3",
    "mat4x4",
    "noncoherent",
    "ptr",
    "sampler",
    "sampler_comparison",
    "signed",
    "texture_1d",
    "texture_2d",
    "texture_2d_array",
    "texture_3d",
    "texture_cube",
    "texture_cube_array",
    "texture_depth_2d",
    "texture_depth_2d_array",
    "texture_depth_cube",
    "texture_depth_cube_array",
    "texture_depth_multisampled_2d",
    "texture_multisampled_2d",
    "texture_storage_1d",
    "texture_storage_2d",
    "texture_storage_2d_array",
    "texture_storage_3d",
    "u32",
    "u64",
    "vec2",
    "vec3",
    "vec4",
];

/// Predeclared WGSL names the generated code relies on: a declaration of
/// one of these would capture the generator's own uses.
const WGSL_PREDECLARED: &[&str] = &[
    "uniforms",
    "Uniforms",
    "bool",
    "f16",
    "f32",
    "i32",
    "u32",
    "vec2",
    "vec3",
    "vec4",
    "mat2x2",
    "mat3x3",
    "mat4x4",
    "array",
    "ptr",
    "select",
    "all",
    "any",
    "abs",
    "sign",
    "floor",
    "ceil",
    "fract",
    "sin",
    "cos",
    "tan",
    "asin",
    "acos",
    "atan",
    "atan2",
    "exp",
    "exp2",
    "log",
    "log2",
    "sqrt",
    "inverseSqrt",
    "radians",
    "degrees",
    "normalize",
    "length",
    "pow",
    "min",
    "max",
    "step",
    "reflect",
    "refract",
    "distance",
    "dot",
    "cross",
    "clamp",
    "mix",
    "smoothstep",
];

/// WGSL type name. `half` types are `f32`: `f16` needs an extension not
/// every device has, and `SkSL` only asks for at least medium precision.
pub const fn wgsl_type(ty: &SkslType) -> &'static str {
    match ty {
        SkslType::Bool => "bool",
        SkslType::Int => "i32",
        SkslType::Vec2 | SkslType::Half2 => "vec2<f32>",
        SkslType::Vec3 | SkslType::Half3 => "vec3<f32>",
        SkslType::Vec4 | SkslType::Half4 => "vec4<f32>",
        SkslType::Mat2 => "mat2x2<f32>",
        SkslType::Mat3 => "mat3x3<f32>",
        SkslType::Mat4 => "mat4x4<f32>",
        // Float, Half and anything that is not a value type.
        _ => "f32",
    }
}

/// `vecN<f32>` for a component count.
const fn wgsl_vec(n: usize) -> &'static str {
    match n {
        2 => "vec2<f32>",
        3 => "vec3<f32>",
        _ => "vec4<f32>",
    }
}

/// A constant's value as a WGSL expression, or `None` if it is not finite
/// (or not a value).
pub fn wgsl_value(value: &Value) -> Option<String> {
    let floats = |ty: &str, values: &[f32]| -> Option<String> {
        let parts: Option<Vec<String>> =
            values.iter().map(|v| wgsl_float_literal(*v).ok()).collect();
        Some(format!("{ty}({})", parts?.join(", ")))
    };
    match value {
        Value::Bool(b) => Some(b.to_string()),
        Value::Int(i) => Some(int_literal(*i, "i")),
        Value::Float(f) => wgsl_float_literal(*f).ok(),
        Value::Vec2(v) => floats("vec2<f32>", v),
        Value::Vec3(v) => floats("vec3<f32>", v),
        Value::Vec4(v) => floats("vec4<f32>", v),
        Value::Mat2(v) => floats("mat2x2<f32>", v),
        Value::Mat3(v) => floats("mat3x3<f32>", v),
        Value::Mat4(v) => floats("mat4x4<f32>", v),
        _ => None,
    }
}

/// Where an assignment stores.
enum Place {
    /// One assignable WGSL expression.
    Whole(String),
    /// Components assigned one by one (a multi-component swizzle, which
    /// WGSL cannot assign as a whole).
    Components(Vec<String>),
}

/// Generator for WGSL.
pub struct Wgsl<'a> {
    env: Env<'a>,
    /// Counter for generated temporaries (`_skt0`, `_skt1`, ...).
    next_temp: usize,
    /// Locals renamed because their `SkSL` name is not usable in WGSL.
    renamed: HashSet<String>,
    /// Uniform arrays whose elements the `Uniforms` struct wraps in a
    /// 16-byte struct with the value in field `v`; see
    /// [`Self::set_wrapped_uniform_arrays`].
    wrapped_uniforms: HashSet<String>,
    /// `<child>_eval` for every child: functions the host defines at
    /// module scope.
    child_evals: HashSet<String>,
}

impl<'a> Wgsl<'a> {
    pub fn new(program: &'a SkslProgram) -> Self {
        Self {
            env: Env::new(program),
            next_temp: 0,
            renamed: HashSet::new(),
            wrapped_uniforms: HashSet::new(),
            child_evals: HashSet::new(),
        }
    }

    /// Name the children, whose `<child>_eval` functions the host defines
    /// at module scope: no user name may be the same.
    pub fn set_child_names<'n>(&mut self, names: impl IntoIterator<Item = &'n str>) {
        self.child_evals = names.into_iter().map(|n| format!("{n}_eval")).collect();
    }

    /// Check a name the host binds or defines that is not at module scope
    /// in the generated code: a `Uniforms` field (read as `uniforms.<name>`,
    /// so it may be named like a predeclared function) or a child's
    /// `<child>_eval`.
    pub fn check_member_ident(name: &str) -> EmitResult<()> {
        if WGSL_KEYWORDS.contains(&name)
            || name.starts_with("_sk")
            || name.starts_with("__")
            || name.contains("__")
            || name == "_"
        {
            return Err(format!(
                "the identifier '{name}' is reserved in WGSL (or used by the generated code); \
                 rename it"
            ));
        }
        Ok(())
    }

    /// The WGSL name of a user function or constant: its own, unless WGSL
    /// (or naga) reserves it or it is a child's `_eval`, which the host
    /// defines; those are renamed `_skm_<name>`, which no user name can be
    /// (names starting `_sk` are renamed too).
    pub fn module_name(&self, name: &str) -> String {
        if Self::check_module_ident(name).is_err() || self.child_evals.contains(name) {
            format!("_skm_{name}")
        } else {
            name.to_string()
        }
    }

    /// Name the uniform arrays whose elements are wrapped: `u[i]` reads
    /// `uniforms.u[i].v`. (`SkSL` validation only lets an array be
    /// indexed, never used whole.)
    pub fn set_wrapped_uniform_arrays(&mut self, names: HashSet<String>) {
        self.wrapped_uniforms = names;
    }

    /// Whether `expr` names a wrapped uniform array (not shadowed).
    fn is_wrapped_uniform(&self, expr: &Expr) -> bool {
        matches!(expr, Expr::Var(name)
            if self.wrapped_uniforms.contains(name)
                && matches!(self.env.lookup(name), Some((_, Binding::Uniform))))
    }

    /// Give the values of the `int` top-level constants, so that integer
    /// arithmetic on them is folded.
    pub fn set_int_constants(&mut self, values: HashMap<String, i32>) {
        self.env.int_constants = values;
    }

    fn temp(&mut self) -> String {
        let name = format!("_skt{}", self.next_temp);
        self.next_temp += 1;
        name
    }

    /// Check a module-scope name (function, constant, uniform): these keep
    /// their names, so they must be usable as they are.
    pub fn check_module_ident(name: &str) -> EmitResult<()> {
        if WGSL_KEYWORDS.contains(&name)
            || WGSL_PREDECLARED.contains(&name)
            || name.starts_with("_sk")
            || name.starts_with("__")
            || name == "_"
        {
            return Err(format!(
                "the identifier '{name}' is reserved in WGSL (or used by the generated code); \
                 rename it"
            ));
        }
        Ok(())
    }

    /// The WGSL name of a local: its own, unless WGSL reserves it.
    fn local_name(&mut self, name: &str) -> String {
        if Self::check_module_ident(name).is_err() || self.child_evals.contains(name) {
            self.renamed.insert(name.to_string());
        }
        self.local_ref(name)
    }

    fn local_ref(&self, name: &str) -> String {
        if self.renamed.contains(name) {
            format!("_skl_{name}")
        } else {
            name.to_string()
        }
    }

    /// One function definition.
    pub fn function(&mut self, func: &FnDecl) -> EmitResult<String> {
        self.renamed.clear();
        self.env.scopes.clear();
        self.env.push();
        let mut output = format!("fn {}(", self.module_name(&func.name));
        let mut copies = String::new();
        for (i, param) in func.params.iter().enumerate() {
            if i > 0 {
                output.push_str(", ");
            }
            let name = self.local_name(&param.name);
            let ty = wgsl_type(&param.ty);
            if matches!(param.qualifier, ParamQualifier::Out | ParamQualifier::InOut) {
                let _ = write!(output, "{name}: ptr<function, {ty}>");
                self.env
                    .declare(&param.name, param.ty.clone(), Binding::Pointer);
                continue;
            }
            // WGSL parameters are immutable: one the body writes to is
            // copied into a variable of the same name.
            if stmt_writes(&func.body, &param.name, &self.env.functions) {
                let _ = write!(output, "_skp_{}: {ty}", param.name);
                let _ = writeln!(copies, "    var {name}: {ty} = _skp_{};", param.name);
            } else {
                let _ = write!(output, "{name}: {ty}");
            }
            self.env
                .declare(&param.name, param.ty.clone(), Binding::Local);
        }
        output.push(')');
        if !matches!(func.return_type, SkslType::Void) {
            let _ = write!(output, " -> {}", wgsl_type(&func.return_type));
        }
        output.push_str(" {\n");
        output.push_str(&copies);
        // The body's outermost block shares the parameters' scope.
        match &func.body {
            Stmt::Block(stmts) => {
                for stmt in stmts {
                    self.stmt(stmt, 1, &mut output)?;
                }
            }
            other => self.stmt(other, 1, &mut output)?,
        }
        output.push_str("}\n");
        self.env.pop();
        Ok(output)
    }

    /// Write hoisted statements (possibly multi-line) at an indentation.
    fn flush(pre: &mut Vec<String>, indent: usize, output: &mut String) {
        let ind = "    ".repeat(indent);
        for entry in pre.drain(..) {
            for line in entry.lines() {
                let _ = writeln!(output, "{ind}{line}");
            }
        }
    }

    /// A braced body with a scope of its own, on the current line.
    fn block(&mut self, stmt: &Stmt, indent: usize, output: &mut String) -> EmitResult<()> {
        let ind = "    ".repeat(indent);
        output.push_str("{\n");
        self.env.push();
        match stmt {
            Stmt::Block(stmts) => {
                for s in stmts {
                    self.stmt(s, indent + 1, output)?;
                }
            }
            other => self.stmt(other, indent + 1, output)?,
        }
        self.env.pop();
        let _ = writeln!(output, "{ind}}}");
        Ok(())
    }

    /// The statements a declaration, expression statement or group lowers
    /// to, one per element (used for loop headers).
    fn simple_stmt_lines(&mut self, stmt: &Stmt) -> EmitResult<Vec<String>> {
        let mut text = String::new();
        self.stmt(stmt, 0, &mut text)?;
        Ok(text.lines().map(str::to_string).collect())
    }

    #[allow(
        clippy::too_many_lines,
        reason = "one match arm per Stmt variant; splitting would obscure the pairing with the other generators"
    )]
    fn stmt(&mut self, stmt: &Stmt, indent: usize, output: &mut String) -> EmitResult<()> {
        let ind = "    ".repeat(indent);
        let mut pre = Vec::new();
        match stmt {
            Stmt::Expr(expr) => {
                self.effect(expr, &mut pre)?;
                Self::flush(&mut pre, indent, output);
            }
            Stmt::VarDecl { ty, name, init, .. } => {
                let init = match init {
                    Some(init) => Some(self.expr(init, &mut pre)?),
                    None => None,
                };
                Self::flush(&mut pre, indent, output);
                self.env.declare(name, ty.clone(), Binding::Local);
                let name = self.local_name(name);
                let ty = wgsl_type(ty);
                match init {
                    Some(init) => {
                        let _ = writeln!(output, "{ind}var {name}: {ty} = {init};");
                    }
                    None => {
                        let _ = writeln!(output, "{ind}var {name}: {ty};");
                    }
                }
            }
            // WGSL declares one variable per statement.
            Stmt::Decls(decls) => {
                for decl in decls {
                    self.stmt(decl, indent, output)?;
                }
            }
            Stmt::Block(_) => {
                output.push_str(&ind);
                self.block(stmt, indent, output)?;
            }
            Stmt::If {
                cond,
                then_branch,
                else_branch,
            } => {
                let cond = self.expr(cond, &mut pre)?;
                Self::flush(&mut pre, indent, output);
                let _ = write!(output, "{ind}if ({cond}) ");
                self.block(then_branch, indent, output)?;
                // `else if` chains stay flat (they can be long) as long as
                // the next condition needs no statements of its own.
                let mut rest = else_branch.as_deref();
                while let Some(else_b) = rest {
                    rest = None;
                    if let Stmt::If {
                        cond,
                        then_branch,
                        else_branch,
                    } = else_b
                    {
                        let saved_temp = self.next_temp;
                        let cond = self.expr(cond, &mut pre)?;
                        if pre.is_empty() {
                            let _ = write!(output, "{ind}else if ({cond}) ");
                            self.block(then_branch, indent, output)?;
                            rest = else_branch.as_deref();
                            continue;
                        }
                        pre.clear();
                        self.next_temp = saved_temp;
                    }
                    let _ = write!(output, "{ind}else ");
                    self.block(else_b, indent, output)?;
                }
            }
            Stmt::For {
                init,
                cond,
                update,
                body,
            } => {
                self.env.push();
                let init_lines = match init {
                    Some(init) => self.simple_stmt_lines(init)?,
                    None => Vec::new(),
                };
                let mut cond_pre = Vec::new();
                let cond_text = match cond {
                    Some(cond) => Some(self.expr(cond, &mut cond_pre)?),
                    None => None,
                };
                let mut update_lines = Vec::new();
                if let Some(update) = update {
                    self.effect(update, &mut update_lines)?;
                }
                let native = init_lines.len() <= 1
                    && cond_pre.is_empty()
                    && update_lines.len() <= 1
                    && update_lines.iter().all(|l| !l.contains('\n'));
                if native {
                    let header_init = init_lines.first().map_or("", |l| l.trim_end_matches(';'));
                    let header_update =
                        update_lines.first().map_or("", |l| l.trim_end_matches(';'));
                    let _ = write!(
                        output,
                        "{ind}for ({header_init}; {}; {header_update}) ",
                        cond_text.as_deref().unwrap_or("")
                    );
                    self.block(body, indent, output)?;
                } else {
                    // The general form: the header's statements do not fit
                    // a WGSL `for`.
                    let inner = "    ".repeat(indent + 1);
                    let _ = writeln!(output, "{ind}{{");
                    for line in &init_lines {
                        let _ = writeln!(output, "{inner}{line}");
                    }
                    let _ = writeln!(output, "{inner}loop {{");
                    Self::flush(&mut cond_pre, indent + 2, output);
                    if let Some(cond_text) = &cond_text {
                        let _ = writeln!(output, "{inner}    if (!({cond_text})) {{ break; }}");
                    }
                    let _ = write!(output, "{inner}    ");
                    self.block(body, indent + 2, output)?;
                    if !update_lines.is_empty() {
                        let _ = writeln!(output, "{inner}    continuing {{");
                        Self::flush(&mut update_lines, indent + 3, output);
                        let _ = writeln!(output, "{inner}    }}");
                    }
                    let _ = writeln!(output, "{inner}}}");
                    let _ = writeln!(output, "{ind}}}");
                }
                self.env.pop();
            }
            Stmt::While { cond, body } => {
                let cond = self.expr(cond, &mut pre)?;
                let _ = writeln!(output, "{ind}loop {{");
                Self::flush(&mut pre, indent + 1, output);
                let _ = writeln!(output, "{ind}    if (!({cond})) {{ break; }}");
                let _ = write!(output, "{ind}    ");
                self.block(body, indent + 1, output)?;
                let _ = writeln!(output, "{ind}}}");
            }
            Stmt::DoWhile { body, cond } => {
                // The test sits in `continuing`, where `continue` in the
                // body jumps to (a test at the end of the loop body would
                // be skipped by it).
                let _ = writeln!(output, "{ind}loop {{");
                let _ = write!(output, "{ind}    ");
                self.block(body, indent + 1, output)?;
                let cond = self.expr(cond, &mut pre)?;
                let _ = writeln!(output, "{ind}    continuing {{");
                Self::flush(&mut pre, indent + 2, output);
                let _ = writeln!(output, "{ind}        break if !({cond});");
                let _ = writeln!(output, "{ind}    }}");
                let _ = writeln!(output, "{ind}}}");
            }
            Stmt::Return(expr) => match expr {
                Some(expr) => {
                    let value = self.expr(expr, &mut pre)?;
                    Self::flush(&mut pre, indent, output);
                    let _ = writeln!(output, "{ind}return {value};");
                }
                None => {
                    let _ = writeln!(output, "{ind}return;");
                }
            },
            Stmt::Break => {
                let _ = writeln!(output, "{ind}break;");
            }
            Stmt::Continue => {
                let _ = writeln!(output, "{ind}continue;");
            }
            Stmt::Discard => {
                let _ = writeln!(output, "{ind}discard;");
            }
        }
        Ok(())
    }

    /// Lower an expression evaluated for its effect only (an expression
    /// statement or a loop update) into statements.
    fn effect(&mut self, expr: &Expr, pre: &mut Vec<String>) -> EmitResult<()> {
        match expr {
            Expr::Assign { target, value } => self.assign(target, None, value, pre).map(drop),
            Expr::CompoundAssign { target, op, value } => {
                self.assign(target, Some(*op), value, pre).map(drop)
            }
            Expr::PostIncDec { expr, inc } | Expr::PreIncDec { expr, inc } => {
                self.step(expr, *inc, pre).map(drop)
            }
            Expr::Call { name, args } if self.env.is_user_fn(name) => {
                let text = self.expr(expr, pre)?;
                // A call with `out` arguments is already hoisted and
                // leaves only a temporary (or nothing) behind.
                if text.ends_with(')') {
                    let returns_value = self
                        .env
                        .functions
                        .get(name.as_str())
                        .is_some_and(|f| !matches!(f.return_type, SkslType::Void));
                    let _ = args;
                    if returns_value {
                        pre.push(format!("_ = {text};"));
                    } else {
                        pre.push(format!("{text};"));
                    }
                }
                Ok(())
            }
            other => {
                // A value computed and dropped: WGSL has no expression
                // statements, so it is assigned to nothing.
                let text = self.expr(other, pre)?;
                pre.push(format!("_ = {text};"));
                Ok(())
            }
        }
    }

    /// Where `target` stores, with index expressions lowered and computed
    /// indices held in temporaries: the place's text has no effects and
    /// can be read and written any number of times.
    fn place(&mut self, target: &Expr, pre: &mut Vec<String>) -> EmitResult<Place> {
        match target {
            Expr::Var(_) => Ok(Place::Whole(self.expr(target, pre)?)),
            Expr::Index { expr, index } => {
                let base = self.place(expr, pre)?;
                let mut index_text = self.expr(index, pre)?;
                if !matches!(index.as_ref(), Expr::IntLit(_)) {
                    let temp = self.temp();
                    pre.push(format!("let {temp} = {index_text};"));
                    index_text = temp;
                }
                match base {
                    Place::Whole(base) => Ok(Place::Whole(format!("{base}[{index_text}]"))),
                    Place::Components(parts) => match index.as_ref() {
                        Expr::IntLit(i) => usize::try_from(*i)
                            .ok()
                            .and_then(|i| parts.get(i).cloned())
                            .map(Place::Whole)
                            .ok_or_else(|| "swizzle index out of range".to_string()),
                        _ => Err("assignment through a computed index of a swizzle is not \
                                  supported in WGSL"
                            .into()),
                    },
                }
            }
            Expr::Field { expr, field } => {
                let base = self.place(expr, pre)?;
                let picks: Vec<usize> = field.chars().filter_map(swizzle_component).collect();
                let parts: Vec<String> = match base {
                    Place::Whole(base) => picks
                        .iter()
                        .map(|&i| format!("{base}.{}", COMPONENTS[i]))
                        .collect(),
                    Place::Components(parts) => picks
                        .iter()
                        .filter_map(|&i| parts.get(i).cloned())
                        .collect(),
                };
                if parts.len() != picks.len() {
                    return Err("swizzle component out of range".into());
                }
                match <[String; 1]>::try_from(parts) {
                    Ok([single]) => Ok(Place::Whole(single)),
                    Err(parts) => Ok(Place::Components(parts)),
                }
            }
            _ => Err("assignment target is not a variable, component or element".into()),
        }
    }

    /// The current value of a place of type `ty`.
    fn load(place: &Place, ty: &SkslType) -> String {
        match place {
            Place::Whole(text) => text.clone(),
            Place::Components(parts) => format!("{}({})", wgsl_type(ty), parts.join(", ")),
        }
    }

    /// Store `value` (a WGSL expression) into a place.
    fn store(&mut self, place: &Place, value: &str, pre: &mut Vec<String>) {
        match place {
            Place::Whole(target) => pre.push(format!("{target} = {value};")),
            Place::Components(parts) => {
                let temp = self.temp();
                pre.push(format!("let {temp} = {value};"));
                for (i, part) in parts.iter().enumerate() {
                    pre.push(format!("{part} = {temp}[{i}];"));
                }
            }
        }
    }

    /// `target = value` or `target op= value` as statements; returns the
    /// place stored to, so that the value can be read back without
    /// evaluating the target again.
    fn assign(
        &mut self,
        target: &Expr,
        op: Option<BinaryOp>,
        value: &Expr,
        pre: &mut Vec<String>,
    ) -> EmitResult<Place> {
        let target_ty = self.env.type_of(target);
        let value_ty = self.env.type_of(value);
        let Some(op) = op else {
            // The value first, then the target's indices (the
            // interpreter's order); the value is held if those indices
            // have effects of their own.
            let value_text = self.expr(value, pre)?;
            let value_text = if has_effects(target, &self.env.functions) {
                self.settle(value, value_text, pre)
            } else {
                value_text
            };
            let place = self.place(target, pre)?;
            self.store(&place, &value_text, pre);
            return Ok(place);
        };
        // The target's indices first, and its old value is read before
        // the value is evaluated: a value with effects gets the old value
        // held in a temporary.
        let place = self.place(target, pre)?;
        if has_effects(value, &self.env.functions) {
            let old = self.temp();
            pre.push(format!("let {old} = {};", Self::load(&place, &target_ty)));
            let value_text = self.expr(value, pre)?;
            let combined = self.binary(op, &old, &target_ty, &value_text, &value_ty, pre);
            self.store(&place, &combined, pre);
            return Ok(place);
        }
        let value_text = self.expr(value, pre)?;
        // `a op= b` where WGSL has the same compound assignment.
        let int_div =
            op == BinaryOp::Div && target_ty == SkslType::Int && value_ty == SkslType::Int;
        let plain = !target_ty.is_matrix()
            && !value_ty.is_matrix()
            && !int_div
            && !matches!(op, BinaryOp::Shl | BinaryOp::Shr);
        if plain && let Place::Whole(target_text) = &place {
            pre.push(format!("{target_text} {}= {value_text};", op.glsl_str()));
            return Ok(place);
        }
        let current = Self::load(&place, &target_ty);
        let combined = self.binary(op, &current, &target_ty, &value_text, &value_ty, pre);
        self.store(&place, &combined, pre);
        Ok(place)
    }

    /// `target++` / `target--` as statements; returns the place stepped.
    fn step(&mut self, target: &Expr, inc: bool, pre: &mut Vec<String>) -> EmitResult<Place> {
        let ty = self.env.type_of(target);
        let place = self.place(target, pre)?;
        self.step_place(place, &ty, inc, pre)
    }

    /// Step a place of type `ty` (see [`Self::step`]).
    fn step_place(
        &mut self,
        place: Place,
        ty: &SkslType,
        inc: bool,
        pre: &mut Vec<String>,
    ) -> EmitResult<Place> {
        if matches!(ty, SkslType::Int)
            && let Place::Whole(target_text) = &place
        {
            pre.push(format!("{target_text}{};", if inc { "++" } else { "--" }));
            return Ok(place);
        }
        if ty.is_matrix() {
            return Err("++/-- on a matrix is not supported in WGSL".into());
        }
        let one = if matches!(ty, SkslType::Int) {
            "1i"
        } else {
            "1.0"
        };
        let current = Self::load(&place, ty);
        let sign = if inc { '+' } else { '-' };
        self.store(&place, &format!("({current} {sign} {one})"), pre);
        Ok(place)
    }

    /// `text`, the lowered `expr`, held in a `let` (unless it is a
    /// literal or already a temporary), so that statements pushed after
    /// it cannot change what it reads.
    fn settle(&mut self, expr: &Expr, text: String, pre: &mut Vec<String>) -> String {
        let is_temp =
            text.starts_with("_skt") && text.chars().all(|c| c.is_ascii_alphanumeric() || c == '_');
        if is_temp || matches!(expr, Expr::IntLit(_) | Expr::FloatLit(_) | Expr::BoolLit(_)) {
            return text;
        }
        let temp = self.temp();
        pre.push(format!("let {temp} = {text};"));
        temp
    }

    /// Operands evaluated left to right, as the interpreter does: one
    /// that a later operand's effects could change is settled (see
    /// [`Self::settle`]) before the later operand's statements.
    fn operands(&mut self, exprs: &[Expr], pre: &mut Vec<String>) -> EmitResult<Vec<String>> {
        let mut later_effects: Vec<bool> = exprs
            .iter()
            .rev()
            .scan(false, |seen, e| {
                let before = *seen;
                *seen |= has_effects(e, &self.env.functions);
                Some(before)
            })
            .collect();
        later_effects.reverse();
        let mut texts = Vec::with_capacity(exprs.len());
        for (expr, later) in exprs.iter().zip(later_effects) {
            let text = self.expr(expr, pre)?;
            texts.push(if later {
                self.settle(expr, text, pre)
            } else {
                text
            });
        }
        Ok(texts)
    }

    /// A scalar argument converted to `f32` where WGSL would not convert.
    fn as_f32(text: &str, ty: &SkslType) -> String {
        if matches!(ty, SkslType::Int | SkslType::Bool) {
            format!("f32({text})")
        } else {
            text.to_string()
        }
    }

    /// The scalar components of constructor arguments, in order (vectors
    /// and matrices are held in temporaries and taken apart).
    fn flatten(
        &mut self,
        args: &[(String, SkslType)],
        pre: &mut Vec<String>,
    ) -> EmitResult<Vec<String>> {
        let mut parts = Vec::new();
        for (text, ty) in args {
            if let Some(n) = ty.vector_size() {
                let temp = self.temp();
                pre.push(format!("let {temp} = {text};"));
                for component in COMPONENTS.iter().take(n) {
                    parts.push(format!("{temp}.{component}"));
                }
            } else if let Some(dim) = matrix_dim(ty) {
                let temp = self.temp();
                pre.push(format!("let {temp} = {text};"));
                for column in 0..dim {
                    for row in 0..dim {
                        parts.push(format!("{temp}[{column}][{row}]"));
                    }
                }
            } else if component_count(ty) == Some(1) {
                parts.push(Self::as_f32(text, ty));
            } else {
                return Err(format!("{ty} cannot be a constructor argument"));
            }
        }
        Ok(parts)
    }

    fn constructor(
        &mut self,
        ty: &SkslType,
        args: &[Expr],
        pre: &mut Vec<String>,
    ) -> EmitResult<String> {
        let texts = self.operands(args, pre)?;
        let lowered: Vec<(String, SkslType)> = texts
            .into_iter()
            .zip(args)
            .map(|(text, arg)| (text, self.env.type_of(arg)))
            .collect();
        let name = wgsl_type(ty);
        let single = match lowered.as_slice() {
            [one] => Some(one),
            _ => None,
        };
        // Scalar conversions.
        if matches!(
            ty,
            SkslType::Bool | SkslType::Int | SkslType::Float | SkslType::Half
        ) {
            let (text, _) = single.ok_or("a scalar constructor takes one argument")?;
            return Ok(format!("{name}({text})"));
        }
        if let Some(want) = ty.vector_size() {
            if let Some((text, arg_ty)) = single {
                if component_count(arg_ty) == Some(1) && !arg_ty.is_vector() {
                    return Ok(format!("{name}({})", Self::as_f32(text, arg_ty)));
                }
                if let Some(have) = arg_ty.vector_size() {
                    return Ok(if have == want {
                        text.clone()
                    } else {
                        format!("({text}).{}", &"xyzw"[..want])
                    });
                }
            }
            if lowered.iter().any(|(_, t)| t.is_matrix()) {
                let parts = self.flatten(&lowered, pre)?;
                return Ok(format!("{name}({})", parts.join(", ")));
            }
            let parts: Vec<String> = lowered
                .iter()
                .map(|(text, arg_ty)| Self::as_f32(text, arg_ty))
                .collect();
            return Ok(format!("{name}({})", parts.join(", ")));
        }
        if let Some(dim) = matrix_dim(ty) {
            if let Some((text, arg_ty)) = single {
                if arg_ty.is_matrix() {
                    return Ok(text.clone());
                }
                if component_count(arg_ty) == Some(1) {
                    // Diagonal matrix.
                    let temp = self.temp();
                    pre.push(format!("let {temp} = {};", Self::as_f32(text, arg_ty)));
                    let mut parts = Vec::with_capacity(dim * dim);
                    for column in 0..dim {
                        for row in 0..dim {
                            parts.push(if column == row { temp.as_str() } else { "0.0" });
                        }
                    }
                    return Ok(format!("{name}({})", parts.join(", ")));
                }
            }
            let parts = self.flatten(&lowered, pre)?;
            return Ok(format!("{name}({})", parts.join(", ")));
        }
        Err(format!("{ty} cannot be constructed in WGSL"))
    }

    /// Combine two lowered operands with a binary operator.
    fn binary(
        &mut self,
        op: BinaryOp,
        l: &str,
        lt: &SkslType,
        r: &str,
        rt: &SkslType,
        pre: &mut Vec<String>,
    ) -> String {
        let symbol = op.glsl_str();
        match op {
            BinaryOp::Eq | BinaryOp::NotEq => {
                let equal = matches!(op, BinaryOp::Eq);
                if lt.is_vector() {
                    let fold = if equal { "all" } else { "any" };
                    return format!("{fold}({l} {symbol} {r})");
                }
                if let Some(dim) = matrix_dim(lt) {
                    let (a, b) = (self.temp(), self.temp());
                    pre.push(format!("let {a} = {l};"));
                    pre.push(format!("let {b} = {r};"));
                    let columns: Vec<String> = (0..dim)
                        .map(|c| format!("all({a}[{c}] == {b}[{c}])"))
                        .collect();
                    let all = format!("({})", columns.join(" && "));
                    return if equal { all } else { format!("(!{all})") };
                }
                format!("({l} {symbol} {r})")
            }
            // The count is unsigned in WGSL, and taken modulo the width
            // (as the interpreter takes it).
            BinaryOp::Shl | BinaryOp::Shr => format!("({l} {symbol} (u32({r}) & 31u))"),
            BinaryOp::Div | BinaryOp::Mod if *lt == SkslType::Int && *rt == SkslType::Int => {
                // The divisor goes through a `let`: two constant operands
                // would make a zero divisor a shader-creation error. WGSL's
                // `%` already yields 0 for it, like the interpreter, but
                // `/` yields the dividend: select 0 instead.
                let divisor = self.temp();
                pre.push(format!("let {divisor} = {r};"));
                if op == BinaryOp::Div {
                    format!("select(({l} / {divisor}), 0i, ({divisor} == 0i))")
                } else {
                    format!("({l} % {divisor})")
                }
            }
            BinaryOp::Add | BinaryOp::Sub | BinaryOp::Div if lt.is_matrix() || rt.is_matrix() => {
                // WGSL has matrix + and - between matrices only, and no
                // matrix division: go column by column.
                if matches!(op, BinaryOp::Add | BinaryOp::Sub) && lt.is_matrix() && rt.is_matrix() {
                    return format!("({l} {symbol} {r})");
                }
                let matrix_ty = if lt.is_matrix() { lt } else { rt };
                let dim = matrix_dim(matrix_ty).unwrap_or(2);
                let (a, b) = (self.temp(), self.temp());
                pre.push(format!("let {a} = {l};"));
                pre.push(format!("let {b} = {r};"));
                let column = |text: &str, ty: &SkslType, c: usize| {
                    if ty.is_matrix() {
                        format!("{text}[{c}]")
                    } else {
                        text.to_string()
                    }
                };
                let columns: Vec<String> = (0..dim)
                    .map(|c| format!("{} {symbol} {}", column(&a, lt, c), column(&b, rt, c)))
                    .collect();
                format!("{}({})", wgsl_type(matrix_ty), columns.join(", "))
            }
            _ => format!("({l} {symbol} {r})"),
        }
    }

    /// A call of a user function, with `out` arguments passed through
    /// temporaries and copied back.
    fn user_call(
        &mut self,
        func: &'a FnDecl,
        args: &[Expr],
        pre: &mut Vec<String>,
    ) -> EmitResult<String> {
        let mut texts = Vec::with_capacity(args.len());
        let mut copy_back = Vec::new();
        for (i, (param, arg)) in func.params.iter().zip(args).enumerate() {
            match param.qualifier {
                ParamQualifier::Out | ParamQualifier::InOut => {
                    // The argument's place is evaluated once, before the
                    // call, and both read and written through.
                    let place = self.place(arg, pre)?;
                    let temp = self.temp();
                    let ty = wgsl_type(&param.ty);
                    if matches!(param.qualifier, ParamQualifier::InOut) {
                        let current = Self::load(&place, &self.env.type_of(arg));
                        pre.push(format!("var {temp}: {ty} = {current};"));
                    } else {
                        pre.push(format!("var {temp}: {ty};"));
                    }
                    texts.push(format!("&{temp}"));
                    copy_back.push((place, temp));
                }
                ParamQualifier::None | ParamQualifier::In => {
                    // Read now: a later argument's effects (or index
                    // effects of a later `out` argument) come after it.
                    let text = self.expr(arg, pre)?;
                    let later = args
                        .iter()
                        .skip(i + 1)
                        .any(|a| has_effects(a, &self.env.functions));
                    texts.push(if later {
                        self.settle(arg, text, pre)
                    } else {
                        text
                    });
                }
            }
        }
        let call = format!("{}({})", self.module_name(&func.name), texts.join(", "));
        if copy_back.is_empty() {
            return Ok(call);
        }
        let result = if matches!(func.return_type, SkslType::Void) {
            pre.push(format!("{call};"));
            String::new()
        } else {
            let temp = self.temp();
            pre.push(format!("let {temp} = {call};"));
            temp
        };
        for (place, temp) in copy_back {
            self.store(&place, &temp, pre);
        }
        Ok(result)
    }

    /// A built-in call, by WGSL's name and argument shapes.
    fn builtin(&mut self, name: &str, args: &[Expr], pre: &mut Vec<String>) -> EmitResult<String> {
        let types: Vec<SkslType> = args.iter().map(|a| self.env.type_of(a)).collect();
        let result = builtin_result_type(name, &types).unwrap_or(SkslType::Float);
        let mut texts = self.operands(args, pre)?;
        let scalar = !types.first().is_some_and(SkslType::is_vector);
        match (name, texts.as_slice()) {
            ("mod", [x, y]) => {
                let (a, b) = (self.temp(), self.temp());
                pre.push(format!("let {a} = {x};"));
                pre.push(format!("let {b} = {y};"));
                return Ok(format!("({a} - {b} * floor({a} / {b}))"));
            }
            ("atan2" | "atan", [y, x]) => return Ok(format!("atan2({y}, {x})")),
            ("inversesqrt", [x]) => return Ok(format!("inverseSqrt({x})")),
            // WGSL's geometric functions take vectors only.
            ("dot", [a, b]) if scalar => return Ok(format!("({a} * {b})")),
            ("length", [x]) if scalar => return Ok(format!("abs({x})")),
            ("distance", [a, b]) if scalar => return Ok(format!("abs({a} - {b})")),
            ("normalize", [x]) if scalar => return Ok(format!("sign({x})")),
            ("reflect" | "refract", _) if scalar => {
                return Err(format!("'{name}' of scalars is not available in WGSL"));
            }
            _ => {}
        }
        // Scalar arguments next to vector ones are splatted: WGSL wants
        // every operand of these to have one type. (`mix` and `refract`
        // take their scalar as it is.)
        if let Some(n) = result.vector_size()
            && matches!(
                name,
                "min" | "max" | "pow" | "step" | "clamp" | "smoothstep"
            )
        {
            for (text, ty) in texts.iter_mut().zip(&types) {
                if !ty.is_vector() {
                    *text = format!("{}({text})", wgsl_vec(n));
                }
            }
        }
        Ok(format!("{name}({})", texts.join(", ")))
    }

    /// Lower an expression to a WGSL expression, pushing the statements
    /// its side effects need onto `pre`.
    #[allow(
        clippy::too_many_lines,
        reason = "one match arm per Expr variant; splitting would obscure the pairing with the other generators"
    )]
    pub fn expr(&mut self, expr: &Expr, pre: &mut Vec<String>) -> EmitResult<String> {
        if matches!(expr, Expr::Binary { .. } | Expr::Unary { .. })
            && let Some(value) = self.env.fold_int(expr)
        {
            // Constant integer arithmetic, folded with the
            // interpreter's wrapping: WGSL rejects a constant
            // expression that overflows or divides by zero.
            return Ok(int_literal(value, "i"));
        }
        Ok(match expr {
            Expr::IntLit(n) => int_literal(*n, "i"),
            Expr::FloatLit(n) => wgsl_float_literal(*n)?,
            Expr::BoolLit(b) => b.to_string(),
            Expr::Var(name) => match self.env.lookup(name) {
                Some((_, Binding::Uniform)) if self.wrapped_uniforms.contains(name) => {
                    // Validation allows an array only where it is indexed.
                    return Err(format!(
                        "uniform array '{name}' can only be read element by element"
                    ));
                }
                Some((_, Binding::Uniform)) => format!("uniforms.{name}"),
                Some((_, Binding::Pointer)) => format!("(*{})", self.local_ref(name)),
                Some((_, Binding::Local)) => self.local_ref(name),
                Some((_, Binding::Global)) => self.module_name(name),
                None => name.clone(),
            },
            Expr::Binary { left, op, right } => {
                let lt = self.env.type_of(left);
                let rt = self.env.type_of(right);
                let mut l = self.expr(left, pre)?;
                if matches!(op, BinaryOp::And | BinaryOp::Or) {
                    let mut right_pre = Vec::new();
                    let r = self.expr(right, &mut right_pre)?;
                    if right_pre.is_empty() && !calls_user_fn(right, &self.env.functions) {
                        return Ok(format!("({l} {} {r})", op.glsl_str()));
                    }
                    // The right side has effects: evaluate it only when
                    // the left side does not decide the result.
                    let temp = self.temp();
                    pre.push(format!("var {temp}: bool = {l};"));
                    let guard = if matches!(op, BinaryOp::And) {
                        temp.clone()
                    } else {
                        format!("!{temp}")
                    };
                    let mut block = format!("if ({guard}) {{\n");
                    for entry in right_pre {
                        for line in entry.lines() {
                            let _ = writeln!(block, "    {line}");
                        }
                    }
                    let _ = writeln!(block, "    {temp} = {r};");
                    block.push('}');
                    pre.push(block);
                    return Ok(temp);
                }
                if has_effects(right, &self.env.functions) {
                    l = self.settle(left, l, pre);
                }
                let r = self.expr(right, pre)?;
                self.binary(*op, &l, &lt, &r, &rt, pre)
            }
            Expr::Unary { op, expr } => {
                let ty = self.env.type_of(expr);
                let inner = self.expr(expr, pre)?;
                if matches!(op, UnaryOp::Neg) && ty.is_matrix() {
                    // WGSL negates scalars and vectors only.
                    format!("({inner} * (-1.0))")
                } else {
                    format!("({}{inner})", op.glsl_str())
                }
            }
            Expr::Call { name, args } => {
                if let Some(func) = self.env.functions.get(name.as_str()).copied() {
                    self.user_call(func, args, pre)?
                } else {
                    self.builtin(name, args, pre)?
                }
            }
            Expr::MethodCall {
                receiver,
                method,
                args,
            } => {
                // Child eval helper-call naming convention (see the GLSL
                // generator).
                let receiver = match receiver.as_ref() {
                    Expr::Var(name) => name.clone(),
                    other => self.expr(other, pre)?,
                };
                let texts = self.operands(args, pre)?;
                format!("{receiver}_{method}({})", texts.join(", "))
            }
            Expr::Constructor { ty, args } => self.constructor(ty, args, pre)?,
            Expr::Field { expr, field } => {
                format!("{}.{}", self.expr(expr, pre)?, xyzw(field))
            }
            Expr::Index { expr, index } => match expr.as_ref() {
                Expr::Var(name) if self.is_wrapped_uniform(expr) => {
                    format!("uniforms.{name}[{}].v", self.expr(index, pre)?)
                }
                _ => {
                    let mut base = self.expr(expr, pre)?;
                    // A variable is read where it is indexed, after the
                    // index (as the interpreter reads it); any other base
                    // is a value computed before the index.
                    if !matches!(expr.as_ref(), Expr::Var(_))
                        && has_effects(index, &self.env.functions)
                    {
                        base = self.settle(expr, base, pre);
                    }
                    format!("{base}[{}]", self.expr(index, pre)?)
                }
            },
            Expr::Ternary {
                cond,
                then_expr,
                else_expr,
            } => {
                let cond_text = self.expr(cond, pre)?;
                let (mut then_pre, mut else_pre) = (Vec::new(), Vec::new());
                let then_text = self.expr(then_expr, &mut then_pre)?;
                let else_text = self.expr(else_expr, &mut else_pre)?;
                let arms_are_pure = then_pre.is_empty()
                    && else_pre.is_empty()
                    && !calls_user_fn(then_expr, &self.env.functions)
                    && !calls_user_fn(else_expr, &self.env.functions);
                if arms_are_pure {
                    return Ok(format!("select({else_text}, {then_text}, {cond_text})"));
                }
                // An arm has effects: only the chosen one may run.
                let temp = self.temp();
                let ty = wgsl_type(&self.env.type_of(then_expr));
                pre.push(format!("var {temp}: {ty};"));
                let mut block = format!("if ({cond_text}) {{\n");
                let arm = |block: &mut String, arm_pre: Vec<String>, text: &str| {
                    for entry in arm_pre {
                        for line in entry.lines() {
                            let _ = writeln!(block, "    {line}");
                        }
                    }
                    let _ = writeln!(block, "    {temp} = {text};");
                };
                arm(&mut block, then_pre, &then_text);
                block.push_str("} else {\n");
                arm(&mut block, else_pre, &else_text);
                block.push('}');
                pre.push(block);
                temp
            }
            Expr::Assign { target, value } => {
                let place = self.assign(target, None, value, pre)?;
                Self::load(&place, &self.env.type_of(target))
            }
            Expr::CompoundAssign { target, op, value } => {
                let place = self.assign(target, Some(*op), value, pre)?;
                Self::load(&place, &self.env.type_of(target))
            }
            Expr::PreIncDec { expr, inc } => {
                let place = self.step(expr, *inc, pre)?;
                Self::load(&place, &self.env.type_of(expr))
            }
            Expr::PostIncDec { expr, inc } => {
                let ty = self.env.type_of(expr);
                let place = self.place(expr, pre)?;
                let temp = self.temp();
                pre.push(format!("let {temp} = {};", Self::load(&place, &ty)));
                self.step_place(place, &ty, *inc, pre)?;
                temp
            }
        })
    }
}

#[cfg(test)]
mod tests {
    use crate::runtime_effect::{RuntimeEffect, RuntimeEffectError, ShaderTarget, UniformData};
    use crate::shader::Shader as _;
    use std::sync::Arc;

    fn effect(body: &str) -> RuntimeEffect {
        RuntimeEffect::make_for_shader(body).unwrap_or_else(|e| panic!("{body}: {e}"))
    }

    fn sample(effect: RuntimeEffect, x: f32, y: f32) -> [f32; 4] {
        let effect = Arc::new(effect);
        let shader = effect
            .make_shader(&UniformData::from_effect(&effect), &[])
            .unwrap();
        let c = shader.sample(x, y);
        [c.r, c.g, c.b, c.a]
    }

    /// Every target accepts `src`, and (with the `spirv` feature) the WGSL
    /// lowers to SPIR-V.
    fn all_targets(src: &str) -> [String; 3] {
        let effect = effect(src);
        let glsl = effect.compile_to(ShaderTarget::GlslEs300);
        let wgsl = effect.compile_to(ShaderTarget::Wgsl);
        let msl = effect.compile_to(ShaderTarget::Msl);
        #[cfg(feature = "spirv")]
        if let Err(e) = effect.compile_to_spirv() {
            panic!("{src}: {e}");
        }
        [glsl, wgsl, msl].map(|r| r.unwrap_or_else(|e| panic!("{src}: {e}")))
    }

    fn rejected(src: &str) -> String {
        match RuntimeEffect::make_for_shader(src) {
            Err(RuntimeEffectError::ValidationFailed(message)) => message,
            Err(other) => panic!("{src}: unexpected error {other}"),
            Ok(_) => panic!("{src}: accepted"),
        }
    }

    #[test]
    fn test_out_and_inout_parameters_reach_every_target() {
        let src = "void setit(out vec2 o, inout float k) { o = vec2(1, 2); k += 1.0; }
                   vec4 main(vec2 c) { vec4 v = vec4(0); setit(v.zw, v.x); return v; }";
        assert_eq!(sample(effect(src), 0.0, 0.0), [1.0, 0.0, 1.0, 2.0]);
        let [glsl, wgsl, msl] = all_targets(src);
        assert!(
            glsl.contains("void sk_u_setit(out vec2 sk_u_o, inout float sk_u_k)"),
            "{glsl}"
        );
        assert!(
            msl.contains("void sk_u_setit(thread float2& sk_u_o, thread float& sk_u_k)"),
            "{msl}"
        );
        // A reference cannot bind to a vector component: copy in and out.
        assert!(msl.contains("sk_out0_setit(sk_u_v, sk_u_v);"), "{msl}");
        assert!(
            msl.contains("    sk_a0.zw = sk_t0;\n    sk_a1.x = sk_t1;\n"),
            "{msl}"
        );
        assert!(
            wgsl.contains("fn setit(o: ptr<function, vec2<f32>>, k: ptr<function, f32>)"),
            "{wgsl}"
        );
        // Copy in, call through pointers, copy out.
        assert!(wgsl.contains("var _skt1: f32 = v.x;"), "{wgsl}");
        assert!(wgsl.contains("setit(&_skt0, &_skt1);"), "{wgsl}");
        assert!(wgsl.contains("v.x = _skt1;"), "{wgsl}");
    }

    #[test]
    fn test_do_while_continue_reaches_the_condition_in_wgsl() {
        // `continue` must run the loop test: a test at the end of the loop
        // body would be skipped and the loop would never end.
        let src = "vec4 main(vec2 c) { int i = 0;
                   do { i++; if (i == 1) { continue; } } while (i < 0);
                   return vec4(float(i)); }";
        assert_eq!(sample(effect(src), 0.0, 0.0), [1.0; 4]);
        let [_, wgsl, _] = all_targets(src);
        let continuing = wgsl.find("continuing {").expect("continuing block");
        let test = wgsl.find("break if !((i < 0i));").expect("loop test");
        assert!(test > continuing, "{wgsl}");
    }

    #[test]
    fn test_operators_without_a_common_meaning_are_rejected() {
        let main = |body: &str| format!("vec4 main(vec2 c) {{ {body} }}");
        // `%` is the integer remainder only (GLSL has no float `%`, and
        // WGSL's truncates where `mod` floors).
        assert!(rejected(&main("return vec4(c.x % 2.0);")).contains("'%'"));
        // No implicit int -> float conversion of values.
        assert!(rejected(&main("int i = 1; return vec4(float(i < c.x));")).contains("'<'"));
        assert!(rejected(&main("int i = 2; return vec4(i * c, 0, 1);")).contains("'*'"));
        // The explicit forms are accepted everywhere.
        all_targets(&main(
            "int i = 2; return vec4(mod(c.x, 2.0), float(float(i) < c.x), float(i) * c);",
        ));
    }

    #[test]
    fn test_redeclaration_in_one_scope_is_rejected() {
        for body in [
            "float x = 1.0; float x = 2.0; return vec4(x);",
            // Parameters share the scope of the function body ...
            "float c = 1.0; return vec4(c);",
            // ... and a loop variable that of the loop body.
            "for (int i = 0; i < 2; i++) { float i = 1.0; } return vec4(0);",
        ] {
            let message = rejected(&format!("vec4 main(vec2 c) {{ {body} }}"));
            assert!(message.contains("redeclaration"), "{body}: {message}");
        }
        // Shadowing in a nested scope stays legal, on every target.
        let src = "uniform float u;
                   vec4 main(vec2 c) { float x = 1.0; { float x = 2.0; x += 1.0; }
                   float u = 2.0; return vec4(x + u); }";
        assert_eq!(sample(effect(src), 0.0, 0.0), [3.0; 4]);
        all_targets(src);
    }

    #[test]
    fn test_literals_coerce_through_ternaries_and_builtins() {
        let src = "vec4 main(vec2 c) {
                       float x = c.x > 1 ? 1 : 0;
                       float y = x + (x > 0 ? 2 : 3);
                       float z = (x > 0 ? 7 : 1) / 2;
                       return vec4(x, y, z, max(0.5, 1) + pow(2, 3) + clamp(c.x, 0, 1));
                   }";
        assert_eq!(sample(effect(src), 4.0, 0.0), [1.0, 3.0, 3.0, 10.0]);
        all_targets(src);
        // The integer overloads return `int`, which does not convert.
        let message = rejected("vec4 main(vec2 c) { return vec4(clamp(5, 0, 1) + 0.5); }");
        assert!(message.contains("'+'"), "{message}");
    }

    #[test]
    fn test_const_locals_are_read_only() {
        let message =
            rejected("vec4 main(vec2 c) { const float k = 2.0; k = 3.0; return vec4(k); }");
        assert!(message.contains("read-only"), "{message}");
        let message = rejected("vec4 main(vec2 c) { const float k = 2.0; k++; return vec4(k); }");
        assert!(message.contains("read-only"), "{message}");
        assert!(
            RuntimeEffect::make_for_shader("vec4 main(vec2 c) { const float k; return vec4(1); }")
                .is_err()
        );
        all_targets("vec4 main(vec2 c) { const float k = 2.0; return vec4(k * c.x); }");
    }

    #[cfg(feature = "spirv")]
    #[test]
    fn test_public_wgsl_is_a_valid_module() {
        // Uniforms are bound, and `half` needs no f16 extension.
        for src in [
            "uniform half4 tint; uniform float u; half4 main(vec2 c) { half a = 0.5; return tint * half4(c.x * u * a); }",
            "uniform float u; vec4 main(vec2 c) { float u = 2.0; return vec4(u); }",
        ] {
            let wgsl = effect(src).compile_to(ShaderTarget::Wgsl).unwrap();
            assert!(!wgsl.contains("f16"), "{wgsl}");
            let module = naga::front::wgsl::parse_str(&wgsl)
                .unwrap_or_else(|e| panic!("{}\n{wgsl}", e.message()));
            naga::valid::Validator::new(
                naga::valid::ValidationFlags::all(),
                naga::valid::Capabilities::empty(),
            )
            .validate(&module)
            .unwrap_or_else(|e| panic!("{e:?}\n{wgsl}"));
        }
        let wgsl = effect("uniform float u; vec4 main(vec2 c) { return vec4(c.x * u); }")
            .compile_to(ShaderTarget::Wgsl)
            .unwrap();
        assert!(wgsl.contains("(c.x * uniforms.u)"), "{wgsl}");
    }

    #[test]
    fn test_glsl_and_msl_name_the_entry_point_sk_main() {
        // GLSL reserves `main` for the stage entry point (`void main()`),
        // and Metal (C++) for the program's: the effect's `main` is emitted
        // as `sk_main`, and so is every call of it.
        let e = effect(
            "uniform float u; vec4 main(vec2 c) { return vec4(c, u, 1); }
             vec4 g(vec2 c) { return main(c) * 2.0; }",
        );
        for target in [
            ShaderTarget::GlslEs300,
            ShaderTarget::Glsl450,
            ShaderTarget::Msl,
        ] {
            let text = e.compile_to(target).unwrap();
            assert!(!text.contains(" main("), "{target:?}\n{text}");
            assert!(text.contains(" sk_main("), "{target:?}\n{text}");
        }
        let glsl = e.compile_to(ShaderTarget::GlslEs300).unwrap();
        assert!(glsl.contains("vec4 sk_main(vec2 sk_u_c)"), "{glsl}");
        assert!(glsl.contains("return (sk_main(sk_u_c) * 2.0);"), "{glsl}");
        let msl = e.compile_to(ShaderTarget::Msl).unwrap();
        assert!(
            msl.contains("float4 sk_main(constant Uniforms& uniforms, float2 sk_u_c)"),
            "{msl}"
        );
        assert!(msl.contains("sk_main(uniforms, sk_u_c)"), "{msl}");
    }

    #[test]
    fn test_msl_threads_the_uniform_struct_through_functions() {
        let msl = effect(
            "uniform float u; float f(float x) { return x * u; }
             vec4 main(vec2 c) { return vec4(f(c.x), mod(c.y, 2.0), 0, 1); }",
        )
        .compile_to(ShaderTarget::Msl)
        .unwrap();
        assert!(
            msl.contains("float sk_u_f(constant Uniforms& uniforms, float sk_u_x)"),
            "{msl}"
        );
        assert!(msl.contains("(sk_u_x * uniforms.u)"), "{msl}");
        assert!(msl.contains("sk_u_f(uniforms, sk_u_c.x)"), "{msl}");
        assert!(msl.contains("sk_mod(sk_u_c.y, 2.0)"), "{msl}");
    }

    #[test]
    fn test_ordinary_constructs_lower_to_spirv() {
        // Each of these was accepted by the validator and run by the
        // interpreter, but failed in the WGSL lowering.
        for (src, want) in [
            (
                "vec4 main(vec2 c) { vec3 v = vec3(1, c); mat2 m = mat2(2); return vec4(v, m[1][1]) + vec4(vec2(v), 1, float(true)); }",
                [2.0, 6.0, 3.0, 3.0],
            ),
            (
                "float twice(float x) { x *= 2.0; return x; } vec4 main(vec2 c) { c += 1.0; return vec4(twice(c.x), c, 1); }",
                [8.0, 4.0, 3.0, 1.0],
            ),
            (
                "vec4 main(vec2 c) { vec4 v = vec4(1); float a = (++v).x; float b = (v.y++); return vec4(a, b, v.zw); }",
                [2.0, 2.0, 2.0, 2.0],
            ),
            (
                "vec4 main(vec2 c) { int i = 0xFFFFFFFF; int j = -2147483648; return vec4(float(- -1), float(-i), float(j < i), - -1.5); }",
                [1.0, 1.0, 1.0, 1.5],
            ),
            (
                "vec4 main(vec2 c) { float a; float b = (a = 2.0) + 1.0; int i = 1; int j = i++ + 2; return vec4(a, b, float(i), float(j)); }",
                [2.0, 3.0, 2.0, 3.0],
            ),
            (
                "vec4 main(vec2 c) { vec2 v = c; v++; --v.x; return vec4(v, atan2(c.x, 4.0), inversesqrt(c.x)); }",
                [3.0, 3.0, 0.643_501_1, 0.577_350_3],
            ),
            (
                "vec4 main(vec2 c) { int i = 1; i = i << 3; i = i >> 1; bool e = c == c.xy; bool n = vec3(c, 1) != vec3(c, 2); return vec4(float(i), float(e), float(n), 1); }",
                [4.0, 1.0, 1.0, 1.0],
            ),
            (
                "vec4 main(vec2 c) { return vec4(mix(c.x, 1.0, 0.5), clamp(c, 0.0, 2.5), min(c, 1.0).y) + step(0.5, vec4(1)) * pow(vec4(2), 2.0); }",
                [6.0, 6.5, 6.0, 5.0],
            ),
            (
                "vec4 main(vec2 c) { mat2 m = mat2(1, 2, 3, 4); mat2 n = m / 2.0 + 1.0; n -= m; mat2 k = -n; return vec4(k[0], k[1]) + float(m == m); }",
                [0.5, 1.0, 1.5, 2.0],
            ),
            (
                "vec4 main(vec2 c) { float mod = 1.0; float length = 2.0; float target = mod + length; return vec4(target); }",
                [3.0; 4],
            ),
            (
                "float bump(inout float o) { o += 1.0; return o; } vec4 main(vec2 c) { float a = 0.0; bool b = c.x > 100 && bump(a) > 0; bool d = c.x > 1 || bump(a) > 0; int i = 0; float x = c.x > 1 ? float(i++) : float(--i); return vec4(a, float(b), float(d), x + float(i)); }",
                [0.0, 0.0, 1.0, 1.0],
            ),
            (
                "vec4 main(vec2 c) { float s = 0; int j = 0; for (int i = 0; (j = i) < 5; i += 2) { if (i == 2) { continue; } s += 1; } return vec4(s, float(j), 0, 1); }",
                [2.0, 6.0, 0.0, 1.0],
            ),
        ] {
            let got = sample(effect(src), 3.0, 2.0);
            for (g, w) in got.iter().zip(want) {
                assert!((g - w).abs() < 1e-5, "{src}: {got:?} vs {want:?}");
            }
            all_targets(src);
        }
    }

    #[test]
    fn test_glsl_keeps_increment_and_negative_literal_grouping() {
        let [glsl, _, _] = all_targets(
            "vec4 main(vec2 c) { vec4 v = vec4(1); int i = -0xFFFFFFFF; return vec4((++v).x, float(i), atan2(c.y, c.x), 0); }",
        );
        assert!(glsl.contains("(++sk_u_v).x"), "{glsl}");
        assert!(!glsl.contains("--"), "{glsl}");
        assert!(glsl.contains("atan(sk_u_c.y, sk_u_c.x)"), "{glsl}");
    }

    #[test]
    fn test_what_a_target_cannot_express_is_an_error() {
        // A name the target reserves, at module scope, is renamed.
        let e = effect(
            "float filter(float x) { return x; } vec4 main(vec2 c) { return vec4(filter(c.x)); }",
        );
        let wgsl = e.compile_to(ShaderTarget::Wgsl).unwrap();
        assert!(
            wgsl.contains("fn _skm_filter(") && wgsl.contains("_skm_filter(c.x)"),
            "{wgsl}"
        );
        #[cfg(feature = "spirv")]
        e.compile_to_spirv().unwrap();
        let e = effect("uniform float gl_x; vec4 main(vec2 c) { return vec4(gl_x); }");
        assert!(e.compile_to(ShaderTarget::GlslEs300).is_err());
        assert!(e.compile_to(ShaderTarget::Glsl450).is_err());
        assert!(e.compile_to(ShaderTarget::Wgsl).is_ok());
        // A constant that overflows to infinity has no literal.
        let e = effect("const float BIG = 1e30 * 1e30; vec4 main(vec2 c) { return vec4(BIG); }");
        assert!(e.compile_to(ShaderTarget::Wgsl).is_err());
        // Uniform arrays of float are declared in WGSL with a 16-byte
        // element wrapper (see `uniform_layout`).
        let e = effect("uniform float arr[3]; vec4 main(vec2 c) { return vec4(arr[1]); }");
        assert!(e.compile_to(ShaderTarget::GlslEs300).is_ok());
        assert!(
            e.compile_to(ShaderTarget::Wgsl)
                .unwrap()
                .contains("uniforms.arr[1i].v")
        );
        // Children have no generated bindings.
        let e = effect("uniform shader child; vec4 main(vec2 c) { return child.eval(c); }");
        assert!(
            e.compile_to(ShaderTarget::Wgsl)
                .unwrap()
                .contains("child_eval(c)")
        );
        #[cfg(feature = "spirv")]
        assert!(
            matches!(e.compile_to_spirv(), Err(RuntimeEffectError::CompileError(m)) if m.contains("child"))
        );
        // An error is not cached as a success.
        assert!(e.compile_to_spirv().is_err());
    }

    #[test]
    fn test_literals_out_of_range_and_comments_in_directives() {
        // `1e999` used to become `inf` in the generated code.
        assert!(
            RuntimeEffect::make_for_shader("vec4 main(vec2 c) { return vec4(1e999); }").is_err()
        );
        // A block comment that spans lines inside a `#define` does not end
        // the directive early (and line numbers stay right).
        let src = "#define TWO /* a\n comment */ 2.0\nvec4 main(vec2 c) { return vec4(TWO); }";
        assert_eq!(sample(effect(src), 0.0, 0.0), [2.0; 4]);
    }

    #[test]
    fn test_glsl_es_ints_are_high_precision() {
        // GLSL ES 3.00 fragment shaders default `int` to mediump; the
        // interpreter computes with 32 bits.
        let [glsl, _, _] = all_targets("vec4 main(vec2 c) { int i = 70000; return vec4(i); }");
        assert!(glsl.contains("precision highp int;"), "{glsl}");
    }

    /// Validate `wgsl` with naga and return the byte offsets of the members
    /// of its `Uniforms` struct and the struct's size.
    #[cfg(feature = "spirv")]
    fn wgsl_uniform_layout(wgsl: &str) -> (Vec<usize>, usize) {
        let module = naga::front::wgsl::parse_str(wgsl)
            .unwrap_or_else(|e| panic!("{}\n{wgsl}", e.message()));
        naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::empty(),
        )
        .validate(&module)
        .unwrap_or_else(|e| panic!("{e:?}\n{wgsl}"));
        module
            .types
            .iter()
            .find_map(|(_, ty)| match &ty.inner {
                naga::TypeInner::Struct { members, span }
                    if ty.name.as_deref() == Some("Uniforms") =>
                {
                    Some((
                        members.iter().map(|m| m.offset as usize).collect(),
                        *span as usize,
                    ))
                }
                _ => None,
            })
            .unwrap_or_default()
    }

    #[test]
    #[allow(clippy::too_many_lines, reason = "a table of layout cases")]
    fn test_uniform_structs_follow_the_target_layout() {
        // The uniform data packs tightly (4-byte granularity); the WGSL
        // and MSL structs follow their own alignment rules, and
        // `uniform_layout` reports where each member is. naga computes the
        // WGSL layout independently; MSL's comes from the Metal Shading
        // Language specification's size / alignment tables.
        type Case = (
            &'static str,
            &'static [usize],
            usize,
            &'static [usize],
            usize,
        );
        let cases: &[Case] = &[
            // (source, WGSL offsets, WGSL size, MSL offsets, MSL size)
            (
                "uniform float a; uniform vec4 b;",
                &[0, 16],
                32,
                &[0, 16],
                32,
            ),
            ("uniform float t; uniform vec2 r;", &[0, 8], 16, &[0, 8], 16),
            ("uniform vec3 v[2];", &[0], 32, &[0], 32),
            (
                "uniform mat3 m; uniform float f;",
                &[0, 48],
                64,
                &[0, 48],
                64,
            ),
            (
                "uniform float a; uniform mat3 m[2];",
                &[0, 16],
                112,
                &[0, 16],
                112,
            ),
            (
                "uniform float a; uniform vec2 v[2];",
                &[0, 16],
                48,
                &[0, 8],
                24,
            ),
            (
                "uniform float a; uniform float f[3];",
                &[0, 16],
                64,
                &[0, 4],
                16,
            ),
            (
                "uniform int i[2]; uniform float g;",
                &[0, 32],
                48,
                &[0, 8],
                12,
            ),
            (
                "uniform float a; uniform mat2 m[2];",
                &[0, 16],
                48,
                &[0, 8],
                40,
            ),
            // A float3 is 12 bytes in WGSL, 16 in MSL.
            (
                "uniform vec3 v; uniform float f;",
                &[0, 12],
                16,
                &[0, 16],
                32,
            ),
            (
                "uniform vec4 b; uniform float a; uniform float a2; uniform vec2 c; \
                 uniform mat2 m2; uniform mat4 m; uniform vec4 arr[2]; uniform int i;",
                &[0, 16, 20, 24, 32, 48, 112, 144],
                160,
                &[0, 16, 20, 24, 32, 48, 112, 144],
                160,
            ),
        ];
        for &(src, wgsl_offsets, wgsl_size, msl_offsets, msl_size) in cases {
            let src = format!("{src} vec4 main(vec2 c) {{ return vec4(0); }}");
            let e = effect(&src);
            assert!(e.compile_to(ShaderTarget::GlslEs300).is_ok(), "{src}");
            let wgsl = e.compile_to(ShaderTarget::Wgsl).unwrap();
            assert!(e.compile_to(ShaderTarget::Msl).is_ok(), "{src}");
            let layout = e.uniform_layout(ShaderTarget::Wgsl).unwrap();
            let offsets: Vec<usize> = layout.fields.iter().map(|f| f.offset).collect();
            assert_eq!(
                (&offsets[..], layout.size),
                (wgsl_offsets, wgsl_size),
                "{src}"
            );
            #[cfg(feature = "spirv")]
            {
                assert_eq!(wgsl_uniform_layout(&wgsl), (offsets, layout.size), "{wgsl}");
                assert!(e.compile_to_spirv().is_ok(), "{src}");
            }
            let _ = wgsl;
            let layout = e.uniform_layout(ShaderTarget::Msl).unwrap();
            let offsets: Vec<usize> = layout.fields.iter().map(|f| f.offset).collect();
            assert_eq!(
                (&offsets[..], layout.size),
                (msl_offsets, msl_size),
                "{src}"
            );
        }
    }

    #[test]
    fn test_wrapped_wgsl_uniform_arrays_read_their_elements() {
        // Arrays of float, vec2 and int sit in 16-byte wrappers in a WGSL
        // uniform buffer: indexing reads the wrapped value.
        let src = "uniform float f[3]; uniform vec2 v[2]; uniform int n[2]; \
                   vec4 main(vec2 c) { int k = int(c.x); \
                   return vec4(f[k] + f[1], v[k].y, float(n[1]), v[1][0]); }";
        let e = effect(src);
        let wgsl = e.compile_to(ShaderTarget::Wgsl).unwrap();
        assert!(wgsl.contains("@size(16) v: f32"), "{wgsl}");
        assert!(wgsl.contains("uniforms.f[k].v"), "{wgsl}");
        assert!(wgsl.contains("uniforms.v[k].v.y"), "{wgsl}");
        assert!(wgsl.contains("uniforms.n[1i].v"), "{wgsl}");
        #[cfg(feature = "spirv")]
        {
            let _ = wgsl_uniform_layout(&wgsl);
            assert!(e.compile_to_spirv().is_ok());
        }
    }

    /// Validate a WGSL module with naga.
    #[cfg(feature = "spirv")]
    fn naga_validate(wgsl: &str) {
        let _ = wgsl_uniform_layout(wgsl);
    }

    #[test]
    fn test_integer_division_by_zero_is_zero_on_every_target() {
        // The interpreter yields 0; WGSL would yield the dividend, GLSL
        // and MSL leave it undefined.
        let src = "vec4 main(vec2 c) { int z = int(c.x) * 0; int q = 7 / z; int r = 7 % z; \
                   int m = -2147483647 - 1; int n = m / (z - 1); return vec4(float(q), float(r), float(n == m), 1); }";
        assert_eq!(sample(effect(src), 3.0, 0.0), [0.0, 0.0, 1.0, 1.0]);
        let [glsl, wgsl, msl] = all_targets(src);
        assert!(glsl.contains("sk_idiv(7, sk_u_z)"), "{glsl}");
        assert!(glsl.contains("sk_imod(7, sk_u_z)"), "{glsl}");
        assert!(glsl.contains("int sk_idiv(int a, int b)"), "{glsl}");
        assert!(msl.contains("sk_idiv(7, sk_u_z)"), "{msl}");
        assert!(msl.contains("inline int sk_idiv(int a, int b)"), "{msl}");
        assert!(wgsl.contains("select("), "{wgsl}");
        #[cfg(feature = "spirv")]
        naga_validate(&wgsl);
        // A program without integer division has no helpers.
        let [glsl, _, _] = all_targets("vec4 main(vec2 c) { return vec4(c.x / 2.0); }");
        assert!(!glsl.contains("sk_idiv"), "{glsl}");
    }

    #[test]
    fn test_shift_counts_are_taken_modulo_32_on_every_target() {
        let src = "vec4 main(vec2 c) { int s = int(c.x); int a = 1 << s; int b = -64 >> s; \
                   return vec4(float(a), float(b), 0, 1); }";
        // 33 is taken as 1 by the interpreter.
        assert_eq!(sample(effect(src), 33.0, 0.0), [2.0, -32.0, 0.0, 1.0]);
        let [glsl, wgsl, msl] = all_targets(src);
        assert!(glsl.contains("(1 << (sk_u_s & 31))"), "{glsl}");
        assert!(glsl.contains("((-64) >> (sk_u_s & 31))"), "{glsl}");
        assert!(msl.contains("int(uint(1) << uint(sk_u_s & 31))"), "{msl}");
        assert!(msl.contains("((-64) >> (sk_u_s & 31))"), "{msl}");
        assert!(wgsl.contains("31u"), "{wgsl}");
    }

    #[test]
    fn test_integer_literal_arithmetic_is_folded_with_wrapping() {
        // The interpreter wraps; WGSL rejects an overflowing constant
        // expression, and `1 / 0` is a constant error there too.
        let src = "vec4 main(vec2 c) { int x = 2147483647 + 1; int y = 1 / 0; int s = 1 << 33; \
                   return vec4(float(x == -2147483647 - 1), float(y), float(s), 1); }";
        assert_eq!(sample(effect(src), 0.0, 0.0), [1.0, 0.0, 2.0, 1.0]);
        let [glsl, wgsl, msl] = all_targets(src);
        for text in [&glsl, &msl] {
            assert!(text.contains("int sk_u_x = (-2147483647 - 1);"), "{text}");
            assert!(text.contains("int sk_u_y = 0;"), "{text}");
            assert!(text.contains("int sk_u_s = 2;"), "{text}");
        }
        assert!(wgsl.contains("(-2147483647i - 1i)"), "{wgsl}");
        #[cfg(feature = "spirv")]
        naga_validate(&wgsl);
    }

    #[test]
    fn test_integer_constants_are_emitted_by_value_in_glsl_and_msl() {
        // A constant initializer cannot call the division helpers.
        let src = "const int A = 7; const int B = A / 2; const int Z = A - 7; const int C = A / Z; \
                   vec4 main(vec2 c) { return vec4(float(B), float(C), 0, 1); }";
        assert_eq!(sample(effect(src), 0.0, 0.0), [3.0, 0.0, 0.0, 1.0]);
        let [glsl, wgsl, msl] = all_targets(src);
        assert!(glsl.contains("const int sk_u_B = 3;"), "{glsl}");
        assert!(glsl.contains("const int sk_u_C = 0;"), "{glsl}");
        assert!(msl.contains("constant int sk_u_C = 0;"), "{msl}");
        #[cfg(feature = "spirv")]
        naga_validate(&wgsl);
        let _ = wgsl;
    }

    #[test]
    fn test_integer_arithmetic_on_constants_is_folded() {
        // `M + 1` of WGSL `const`s is a constant expression that overflows.
        let src = "const int M = 2147483647; vec4 main(vec2 c) { int x = M + 1; int M2 = 1; \
                   int y = M2 + 1; return vec4(float(x == -2147483647 - 1), float(y), 0, 1); }";
        assert_eq!(sample(effect(src), 0.0, 0.0), [1.0, 2.0, 0.0, 1.0]);
        let [glsl, wgsl, msl] = all_targets(src);
        assert!(wgsl.contains("(-2147483647i - 1i)"), "{wgsl}");
        // A local is not a constant, even with a similar name.
        assert!(glsl.contains("(sk_u_M2 + 1)"), "{glsl}");
        assert!(msl.contains("int sk_u_x = (-2147483647 - 1);"), "{msl}");
    }

    #[test]
    fn test_compound_integer_division_by_zero_is_zero() {
        let src = "vec4 main(vec2 c) { int y = 7; int z = int(c.x); y /= z; \
                   return vec4(float(y), 0, 0, 1); }";
        assert_eq!(sample(effect(src), 0.0, 0.0), [0.0, 0.0, 0.0, 1.0]);
        let [glsl, wgsl, msl] = all_targets(src);
        assert!(
            glsl.contains("(sk_u_y = sk_idiv(sk_u_y, sk_u_z))"),
            "{glsl}"
        );
        assert!(msl.contains("(sk_u_y = sk_idiv(sk_u_y, sk_u_z))"), "{msl}");
        assert!(wgsl.contains("select("), "{wgsl}");
        #[cfg(feature = "spirv")]
        naga_validate(&wgsl);
    }

    #[test]
    fn test_assignment_targets_are_evaluated_once_in_wgsl() {
        // The index `f(i)` runs once: the value of the assignment is read
        // back from the element that was stored to.
        let src = "int f(inout int k) { k = k + 1; return k; }
                   vec4 main(vec2 c) { vec4 v = vec4(1); int i = 0;
                   float y = (v[f(i)] = 3.0); return vec4(float(i), y, v.y, 1); }";
        assert_eq!(sample(effect(src), 0.0, 0.0), [1.0, 3.0, 3.0, 1.0]);
        let [_, wgsl, _] = all_targets(src);
        assert_eq!(wgsl.matches("f(&").count(), 1, "{wgsl}");
        // The same for compound assignments that WGSL spells out, and for
        // increments.
        for (body, expect) in [
            (
                "mat2 m = mat2(1); vec2 z = (m[f(i)].yx += vec2(1, 3)); \
              return vec4(float(i), m[1][0], z);",
                [1.0, 3.0, 2.0, 3.0],
            ),
            (
                "mat2 m = mat2(2); vec2 z = (m[f(i)] *= mat2(1, 2, 3, 4)); \
              return vec4(float(i), m[1][1], z.x, 1);",
                [1.0, 8.0, 4.0, 1.0],
            ),
            (
                "vec2 w = vec2(1); float z = (w[f(i)] += 2.0); return vec4(float(i), z, w.y, 1);",
                [1.0, 3.0, 3.0, 1.0],
            ),
            (
                "vec2 w = vec2(1); float z = ++w[f(i)]; return vec4(float(i), z, w.y, 1);",
                [1.0, 2.0, 2.0, 1.0],
            ),
            (
                "mat2 m = mat2(1); m[f(i)] *= 2.0; return vec4(float(i), m[1][1], 0, 1);",
                [1.0, 2.0, 0.0, 1.0],
            ),
            (
                "vec2 w = vec2(1); g(w[f(i)]); return vec4(float(i), w.y, w.x, 1);",
                [1.0, 2.0, 1.0, 1.0],
            ),
        ] {
            let src = format!(
                "int f(inout int k) {{ k = k + 1; return k; }}
                 void g(inout float x) {{ x += 1.0; }}
                 vec4 main(vec2 c) {{ int i = 0; {body} }}"
            );
            assert_eq!(sample(effect(&src), 0.0, 0.0), expect, "{src}");
            let [_, wgsl, _] = all_targets(&src);
            assert_eq!(wgsl.matches("f(&").count(), 1, "{src}\n{wgsl}");
        }
    }

    #[test]
    fn test_float_to_int_conversions_of_literals_reach_spirv() {
        let src = "vec4 main(vec2 c) { int k = int(2.5); bool b = bool(0.5);
                   return vec4(float(k), float(b), 0, 1); }";
        assert_eq!(sample(effect(src), 0.0, 0.0), [2.0, 1.0, 0.0, 1.0]);
        let [_, wgsl, _] = all_targets(src);
        // `f32` literals, not abstract floats (which naga will not convert
        // to integers).
        assert!(wgsl.contains("i32(2.5f)"), "{wgsl}");
        assert!(wgsl.contains("bool(0.5f)"), "{wgsl}");
        #[cfg(feature = "spirv")]
        naga_validate(&wgsl);
        // Negative literals keep their grouping.
        let [_, wgsl, _] = all_targets("vec4 main(vec2 c) { return vec4(-1.5, 0, 0, 1); }");
        assert!(wgsl.contains("(-1.5f)"), "{wgsl}");
    }

    #[test]
    fn test_msl_rejects_cpp_and_metal_reserved_words() {
        // Metal address spaces, C++ keywords and alternative tokens, and
        // Metal's scalar, vector and matrix type names: none can name a
        // variable in MSL (clang: "expected unqualified-id").
        for name in [
            "device",
            "thread",
            "threadgroup",
            "threadgroup_imageblock",
            "ray_data",
            "object_data",
            "and",
            "or",
            "not",
            "xor",
            "bitand",
            "bitor",
            "compl",
            "and_eq",
            "or_eq",
            "xor_eq",
            "not_eq",
            "static_cast",
            "reinterpret_cast",
            "requires",
            "concept",
            "co_await",
            "char8_t",
            "typeid",
            "static_assert",
            "export",
            "bool2",
            "int3",
            "uint4",
            "half2x2",
            "float2x3",
            "float4x2",
            "uchar",
            "ushort",
            "size_t",
            "ptrdiff_t",
        ] {
            // A uniform keeps its name (a field of `struct Uniforms`).
            let src = format!("uniform float {name}; vec4 main(vec2 c) {{ return vec4({name}); }}");
            let e = effect(&src);
            let msl = e.compile_to(ShaderTarget::Msl);
            assert!(msl.is_err(), "{name}: {msl:?}");
            // A local is renamed, so it is fine (on every target).
            all_targets(&format!(
                "vec4 main(vec2 c) {{ float {name} = c.x; return vec4({name}); }}"
            ));
        }
    }

    #[test]
    fn test_glsl_rejects_its_type_names_and_qualifiers() {
        for name in [
            "uvec2",
            "mat2x3",
            "mat4x2",
            "dmat3",
            "isampler2D",
            "usampler3D",
            "samplerCube",
            "image2D",
            "uimageCube",
            "invariant",
            "precise",
            "sample",
            "sampler3DRect",
            "main",
            "gl_Color",
        ] {
            // A uniform keeps its name (a global).
            let src = format!("uniform float {name}; vec4 main(vec2 c) {{ return vec4({name}); }}");
            let e = effect(&src);
            for target in [ShaderTarget::GlslEs300, ShaderTarget::Glsl450] {
                let glsl = e.compile_to(target);
                assert!(glsl.is_err(), "{name}: {glsl:?}");
            }
            // A local is renamed, so it is fine.
            let local = effect(&format!(
                "vec4 main(vec2 c) {{ float {name} = c.x; return vec4({name}); }}"
            ));
            for target in [ShaderTarget::GlslEs300, ShaderTarget::Glsl450] {
                let glsl = local.compile_to(target).unwrap();
                assert!(
                    glsl.contains(&format!("float sk_u_{name} = sk_u_c.x;")),
                    "{glsl}"
                );
            }
        }
        // Words that only look like them are fine.
        all_targets(
            "vec4 main(vec2 c) { float images = c.x; float matter = 1; return vec4(images, matter, 0, 1); }",
        );
    }

    #[test]
    fn test_ordinary_names_that_start_like_type_names_compile_everywhere() {
        // Only the real opaque-type suffixes are GLSL type names.
        for name in [
            "textureCoord",
            "imageColor",
            "samplerOffset",
            "texture0",
            "image1",
            "imageSize",
            "subpassInputValue",
            "sampler2Dx",
        ] {
            all_targets(&format!(
                "vec4 main(vec2 c) {{ float {name} = c.x; return vec4({name}); }}"
            ));
        }
        all_targets("uniform float imageSize; vec4 main(vec2 c) { return vec4(imageSize); }");
        // `vec`, `matrix` and `array` are templates in `namespace metal`: a
        // local, parameter or uniform field of that name shadows them.
        for name in ["vec", "matrix", "array"] {
            all_targets(&format!(
                "float f(float {name}) {{ return {name}; }} \
                 vec4 main(vec2 c) {{ float {name} = f(c.x); return vec4({name}); }}"
            ));
            // A uniform is a field of `struct Uniforms` in MSL. (WGSL keeps
            // its own module-scope keywords, `array` among them.)
            let uniform = effect(&format!(
                "uniform float {name}; vec4 main(vec2 c) {{ return vec4({name}); }}"
            ));
            for target in [ShaderTarget::Msl, ShaderTarget::GlslEs300] {
                assert!(uniform.compile_to(target).is_ok(), "uniform {name}");
            }
        }
        // At module scope they are renamed too, so they are not ambiguous
        // with the templates.
        for src in [
            "float matrix(float x) { return x; } vec4 main(vec2 c) { return vec4(matrix(c.x)); }",
            "const float array = 1; vec4 main(vec2 c) { return vec4(array); }",
        ] {
            let msl = effect(src).compile_to(ShaderTarget::Msl).unwrap();
            assert!(
                !msl.contains(" matrix(") && !msl.contains(" array "),
                "{msl}"
            );
        }
    }

    /// `src` in GLSL ES 3.00, GLSL 4.50 and MSL, each of which must accept it.
    fn compile_c_like(src: &str) -> [String; 3] {
        let e = effect(src);
        [
            ShaderTarget::GlslEs300,
            ShaderTarget::Glsl450,
            ShaderTarget::Msl,
        ]
        .map(|t| {
            e.compile_to(t)
                .unwrap_or_else(|err| panic!("{t:?}: {src}: {err}"))
        })
    }

    #[test]
    fn test_user_names_never_collide_on_glsl_and_msl() {
        // Names of functions the generators call under a name `SkSL` does
        // not have (`atan` for `atan2` in GLSL; `fabs`, `sign`, `rsqrt`,
        // `atan2`, `all`, `any`, `discard_fragment` in MSL), of Metal
        // library functions, keywords and types of either target, and of
        // the generators' own `uniforms` / `Uniforms`.
        let names = [
            "atan",
            "atan2",
            "fabs",
            "sign",
            "rsqrt",
            "all",
            "any",
            "discard_fragment",
            "saturate",
            "sin",
            "floor",
            "matrix",
            "vec",
            "array",
            "device",
            "thread",
            "uniforms",
            "Uniforms",
            "texture",
            "textureCoord",
            "sampler3DRect",
            "sample",
            "input",
            "filter",
            "uvec2",
            "gl_Thing",
            "_x",
            "x_",
        ];
        for name in names {
            // Local and parameter.
            let src = format!(
                "float f(float {name}) {{ return {name} * 2.0; }} \
                 vec4 main(vec2 c) {{ float {name} = f(c.x); return vec4({name}); }}"
            );
            for text in compile_c_like(&src) {
                let renamed = super::user_ident(name);
                assert!(text.contains(&format!("float {renamed}")), "{name}: {text}");
            }
            // Top-level constant.
            compile_c_like(&format!(
                "const float {name} = 2; vec4 main(vec2 c) {{ return vec4({name}); }}"
            ));
            // Function (a built-in's name stays refused).
            if crate::sksl_validate::builtin_arity(name).is_none() {
                compile_c_like(&format!(
                    "float {name}(float x) {{ return x; }} \
                     vec4 main(vec2 c) {{ return vec4({name}(c.x)); }}"
                ));
            }
        }
        // A local hiding a function the generator calls.
        for src in [
            "vec4 main(vec2 c) { float atan = 1; return vec4(atan2(c.y, c.x) + atan); }",
            "vec4 main(vec2 c) { float all = 1; return (c == c) ? vec4(all) : vec4(0); }",
            "vec4 main(vec2 c) { float any = 1; return (c != c) ? vec4(any) : vec4(0); }",
            "vec4 main(vec2 c) { float fabs = 1; return vec4(length(c.x) + fabs); }",
            "vec4 main(vec2 c) { float sign = 1; return vec4(normalize(c.x) + sign); }",
            "vec4 main(vec2 c) { float rsqrt = 1; return vec4(inversesqrt(c.x) + rsqrt); }",
            "vec4 main(vec2 c) { float discard_fragment = 1; \
             if (c.x > discard_fragment) { discard; } return vec4(0); }",
        ] {
            let [glsl, _, msl] = compile_c_like(src);
            for text in [glsl, msl] {
                for name in [
                    "atan",
                    "all",
                    "any",
                    "fabs",
                    "sign",
                    "rsqrt",
                    "discard_fragment",
                ] {
                    assert!(!text.contains(&format!("float {name} ")), "{text}");
                }
            }
        }
        // `sk_` stays the generators' own prefix, and `__` is reserved on
        // both targets.
        for name in ["sk_x", "a__b"] {
            let e = effect(&format!(
                "vec4 main(vec2 c) {{ float {name} = c.x; return vec4({name}); }}"
            ));
            assert!(e.compile_to(ShaderTarget::GlslEs300).is_err(), "{name}");
            assert!(e.compile_to(ShaderTarget::Msl).is_err(), "{name}");
        }
    }

    #[test]
    fn test_glsl_uniforms_cannot_hide_what_the_generator_calls() {
        // GLSL uniforms are globals with their own names: one named `atan`
        // would hide the `atan` that `atan2` is emitted as.
        let e = effect(
            "uniform float atan; vec4 main(vec2 c) { return vec4(atan2(c.y, c.x) + atan); }",
        );
        assert!(e.compile_to(ShaderTarget::GlslEs300).is_err());
        // MSL reads it as `uniforms.atan`.
        e.compile_to(ShaderTarget::Msl).unwrap();
        // Without the call it is fine.
        effect("uniform float atan; vec4 main(vec2 c) { return vec4(atan); }")
            .compile_to(ShaderTarget::GlslEs300)
            .unwrap();
    }

    #[test]
    fn test_glsl_uniforms_cannot_hide_child_eval_functions() {
        // The host supplies `<child>_eval` as a GLSL function; a uniform of
        // that name would be a second global with the same name.
        let src = "uniform shader img; uniform float img_eval; \
                   vec4 main(vec2 c) { return img.eval(c) * img_eval; }";
        let e = effect(src);
        for target in [ShaderTarget::GlslEs300, ShaderTarget::Glsl450] {
            assert!(e.compile_to(target).is_err(), "{target:?}");
        }
        // MSL reads it as `uniforms.img_eval`.
        e.compile_to(ShaderTarget::Msl).unwrap();
        // Without a child of that name it is an ordinary uniform.
        effect("uniform float img_eval; vec4 main(vec2 c) { return vec4(img_eval); }")
            .compile_to(ShaderTarget::GlslEs300)
            .unwrap();
    }

    #[test]
    fn test_glsl_uniforms_hide_emitted_functions_whatever_shadows_them() {
        // The local is emitted as `sk_u_atan` and hides nothing; the
        // uniform still hides the `atan` that `atan2` is emitted as.
        let e = effect(
            "uniform float atan; \
             vec4 main(vec2 c) { float atan = 1; return vec4(atan2(c.y, c.x) + atan); }",
        );
        assert!(e.compile_to(ShaderTarget::GlslEs300).is_err());
        e.compile_to(ShaderTarget::Msl).unwrap();
    }

    #[test]
    fn test_child_eval_names_are_valid_and_distinct() {
        // `<child>_eval` is a name the host defines, so it must be one it
        // can define and must not collide with a generated name.
        for (child, extra, msl_too) in [
            ("gl_x", "", false),
            (
                "sk_u_foo",
                "vec4 foo_eval(vec2 p) { return vec4(p, 0, 1); }",
                true,
            ),
            ("a_", "", true),
        ] {
            let src = format!(
                "uniform shader {child}; {extra} vec4 main(vec2 c) {{ return {child}.eval(c); }}"
            );
            let e = effect(&src);
            assert!(
                e.compile_to(ShaderTarget::GlslEs300).is_err(),
                "GLSL: {src}"
            );
            assert_eq!(
                e.compile_to(ShaderTarget::Msl).is_err(),
                msl_too,
                "MSL: {src}"
            );
        }
        effect("uniform shader img; vec4 main(vec2 c) { return img.eval(c); }")
            .compile_to(ShaderTarget::Msl)
            .unwrap();
    }

    #[test]
    fn test_wgsl_user_names_never_collide_with_child_eval_functions() {
        // A user function, constant, local or parameter named like a
        // child's `_eval` is renamed; the host's function keeps the name.
        for (src, renamed) in [
            (
                "uniform shader img; vec4 img_eval(vec2 p) { return vec4(p, 0, 1); } \
                 vec4 main(vec2 c) { return img.eval(c) + img_eval(c); }",
                "_skm_img_eval(c)",
            ),
            (
                "uniform shader img; const float img_eval = 2.0; \
                 vec4 main(vec2 c) { return img.eval(c) * img_eval; }",
                "* _skm_img_eval",
            ),
            (
                "uniform shader img; \
                 vec4 main(vec2 c) { float img_eval = 1; return img.eval(c) * img_eval; }",
                "* _skl_img_eval",
            ),
            (
                "uniform shader img; vec4 f(vec2 img_eval) { return img.eval(img_eval); } \
                 vec4 main(vec2 c) { return f(c); }",
                "img_eval(_skl_img_eval)",
            ),
        ] {
            let wgsl = effect(src).compile_to(ShaderTarget::Wgsl).unwrap();
            assert!(wgsl.contains(renamed), "{renamed}: {wgsl}");
            assert!(wgsl.contains("img_eval(c)") || wgsl.contains("img_eval(_skl_img_eval)"));
        }
    }

    #[test]
    fn test_wgsl_uniforms_may_be_named_like_predeclared_functions() {
        // Uniforms are fields of `Uniforms`, read as `uniforms.<name>`.
        for name in ["length", "step", "floor", "abs", "min"] {
            all_targets(&format!(
                "uniform float {name}; vec4 main(vec2 c) {{ return vec4({name}); }}"
            ));
        }
        // Keywords are still refused.
        assert!(
            effect("uniform float loop; vec4 main(vec2 c) { return vec4(loop); }")
                .compile_to(ShaderTarget::Wgsl)
                .is_err()
        );
    }

    /// No word naga reserves reaches the WGSL as a name: locals, functions
    /// and constants are renamed (and compile through naga), uniforms, which
    /// the host binds by name, are refused.
    #[cfg(feature = "spirv")]
    #[test]
    fn test_wgsl_never_uses_a_name_naga_reserves() {
        for &word in naga::keywords::wgsl::RESERVED {
            // Words SkSL itself does not take as identifiers are not reachable.
            let local = format!("vec4 main(vec2 c) {{ float {word} = c.x; return vec4({word}); }}");
            if RuntimeEffect::make_for_shader(&local).is_err() {
                continue;
            }
            for src in [
                local,
                format!(
                    "float {word}(float x) {{ return x; }} vec4 main(vec2 c) {{ return vec4({word}(c.x)); }}"
                ),
                format!("const float {word} = 1.0; vec4 main(vec2 c) {{ return vec4({word}); }}"),
            ] {
                let e = RuntimeEffect::make_for_shader(&src).unwrap();
                if let Err(e) = e.compile_to_spirv() {
                    panic!("{src}: {e}");
                }
            }
            let uniform = effect(&format!(
                "uniform float {word}; vec4 main(vec2 c) {{ return vec4({word}); }}"
            ));
            assert!(
                uniform.compile_to(ShaderTarget::Wgsl).is_err(),
                "uniform '{word}'"
            );
        }
    }

    #[test]
    fn test_glsl_identifiers_are_at_most_1024_characters() {
        // GLSL ES 3.00 and 4.50 limit identifiers to 1024 characters; the
        // renamed local carries the 5-character prefix.
        let fits = "a".repeat(1019);
        let long = "a".repeat(1020);
        for (name, ok) in [(&fits, true), (&long, false)] {
            let e = effect(&format!(
                "vec4 main(vec2 c) {{ float {name} = c.x; return vec4({name}); }}"
            ));
            assert_eq!(e.compile_to(ShaderTarget::GlslEs300).is_ok(), ok);
            e.compile_to(ShaderTarget::Msl).unwrap();
        }
        let e = effect(&format!(
            "uniform float {long}; vec4 main(vec2 c) {{ return vec4({long}); }}"
        ));
        e.compile_to(ShaderTarget::GlslEs300).unwrap();
        let too_long = "a".repeat(1025);
        let e = effect(&format!(
            "uniform float {too_long}; vec4 main(vec2 c) {{ return vec4({too_long}); }}"
        ));
        assert!(e.compile_to(ShaderTarget::GlslEs300).is_err());
    }
}
