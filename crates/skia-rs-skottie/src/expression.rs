//! Expression evaluation for Lottie animations.
//!
//! This module provides a subset of Lottie expression support:
//! - Basic math operations
//! - Property access
//! - Time-based functions
//! - Simple conditionals

use skia_rs_core::Scalar;
use std::collections::HashMap;

/// Expression value types.
#[derive(Debug, Clone, Default)]
pub enum Value {
    /// Numeric value.
    Number(Scalar),
    /// Boolean value.
    Bool(bool),
    /// String value.
    String(String),
    /// Array/vector value.
    Array(Vec<Scalar>),
    /// Null/undefined.
    #[default]
    Null,
}

impl Value {
    /// Get as number.
    #[must_use]
    pub const fn as_number(&self) -> Option<Scalar> {
        match self {
            Self::Number(n) => Some(*n),
            Self::Bool(b) => Some(if *b { 1.0 } else { 0.0 }),
            _ => None,
        }
    }

    /// Get as bool.
    #[must_use]
    pub fn as_bool(&self) -> bool {
        match self {
            Self::Bool(b) => *b,
            Self::Number(n) => *n != 0.0,
            Self::String(s) => !s.is_empty(),
            Self::Array(a) => !a.is_empty(),
            Self::Null => false,
        }
    }

    /// Get as array.
    #[must_use]
    pub fn as_array(&self) -> Option<&[Scalar]> {
        match self {
            Self::Array(a) => Some(a),
            _ => None,
        }
    }
}

/// Expression evaluation context.
#[derive(Debug, Default)]
pub struct ExpressionContext {
    /// Current time (seconds).
    pub time: Scalar,
    /// Current frame.
    pub frame: Scalar,
    /// Frame rate.
    pub fps: Scalar,
    /// Composition width.
    pub width: Scalar,
    /// Composition height.
    pub height: Scalar,
    /// Variables.
    pub variables: HashMap<String, Value>,
    /// Property cache.
    property_cache: HashMap<String, Value>,
}

impl ExpressionContext {
    /// Create a new expression context.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Set the time.
    pub fn set_time(&mut self, time: Scalar, fps: Scalar) {
        self.time = time;
        self.frame = time * fps;
        self.fps = fps;
    }

    /// Set the composition size.
    pub const fn set_size(&mut self, width: Scalar, height: Scalar) {
        self.width = width;
        self.height = height;
    }

    /// Set a variable.
    pub fn set_variable(&mut self, name: &str, value: Value) {
        self.variables.insert(name.to_string(), value);
    }

    /// Get a variable.
    #[must_use]
    pub fn get_variable(&self, name: &str) -> Option<&Value> {
        self.variables.get(name)
    }

    /// Cache a property value.
    pub fn cache_property(&mut self, path: &str, value: Value) {
        self.property_cache.insert(path.to_string(), value);
    }

    /// Get a cached property.
    #[must_use]
    pub fn get_cached_property(&self, path: &str) -> Option<&Value> {
        self.property_cache.get(path)
    }
}

/// Maximum nesting depth (parentheses, brackets, call arguments, unary
/// operators) the parser will follow. Deeper input evaluates to
/// [`Value::Null`] instead of recursing until the stack overflows.
const MAX_EXPRESSION_DEPTH: usize = 64;

/// Maximum number of expressions an [`ExpressionCompiler`] keeps cached.
const MAX_COMPILED_EXPRESSIONS: usize = 1024;

/// Lexical token of the expression language.
#[derive(Debug, Clone, PartialEq)]
enum Token {
    /// Numeric literal.
    Number(Scalar),
    /// Identifier, possibly dotted (`time`, `Math.sin`).
    Ident(String),
    /// `+`
    Plus,
    /// `-`
    Minus,
    /// `*`
    Star,
    /// `/`
    Slash,
    /// `%`
    Percent,
    /// `(`
    LParen,
    /// `)`
    RParen,
    /// `[`
    LBracket,
    /// `]`
    RBracket,
    /// `,`
    Comma,
}

/// Binary operators, in two left-associative precedence levels.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum BinaryOp {
    Add,
    Sub,
    Mul,
    Div,
    Rem,
}

impl BinaryOp {
    /// Binding strength; higher binds tighter.
    const fn precedence(self) -> u8 {
        match self {
            Self::Add | Self::Sub => 1,
            Self::Mul | Self::Div | Self::Rem => 2,
        }
    }

    /// Apply the operator to two numbers. Division and remainder by zero
    /// yield `0` rather than infinity/NaN.
    fn apply(self, a: Scalar, b: Scalar) -> Scalar {
        match self {
            Self::Add => a + b,
            Self::Sub => a - b,
            Self::Mul => a * b,
            Self::Div => {
                if b == 0.0 {
                    0.0
                } else {
                    a / b
                }
            }
            Self::Rem => {
                if b == 0.0 {
                    0.0
                } else {
                    a % b
                }
            }
        }
    }
}

/// Split `source` into tokens. Returns `None` on a character or numeric
/// literal that is not part of the expression language.
fn tokenize(source: &str) -> Option<Vec<Token>> {
    let bytes = source.as_bytes();
    let mut tokens = Vec::new();
    let mut i = 0;

    while i < bytes.len() {
        let c = bytes[i];
        let simple = match c {
            b' ' | b'\t' | b'\r' | b'\n' => {
                i += 1;
                continue;
            }
            b'+' => Some(Token::Plus),
            b'-' => Some(Token::Minus),
            b'*' => Some(Token::Star),
            b'/' => Some(Token::Slash),
            b'%' => Some(Token::Percent),
            b'(' => Some(Token::LParen),
            b')' => Some(Token::RParen),
            b'[' => Some(Token::LBracket),
            b']' => Some(Token::RBracket),
            b',' => Some(Token::Comma),
            _ => None,
        };
        if let Some(token) = simple {
            tokens.push(token);
            i += 1;
            continue;
        }

        let start = i;
        if c.is_ascii_digit() || c == b'.' {
            while i < bytes.len() && (bytes[i].is_ascii_digit() || bytes[i] == b'.') {
                i += 1;
            }
            // Optional exponent: `e`/`E`, optional sign, at least one digit.
            if i < bytes.len() && (bytes[i] == b'e' || bytes[i] == b'E') {
                let mut j = i + 1;
                if j < bytes.len() && (bytes[j] == b'+' || bytes[j] == b'-') {
                    j += 1;
                }
                if j < bytes.len() && bytes[j].is_ascii_digit() {
                    while j < bytes.len() && bytes[j].is_ascii_digit() {
                        j += 1;
                    }
                    i = j;
                }
            }
            // Only ASCII bytes were consumed, so the slice is on char
            // boundaries.
            tokens.push(Token::Number(source.get(start..i)?.parse().ok()?));
        } else if c.is_ascii_alphabetic() || c == b'_' || c == b'$' {
            while i < bytes.len()
                && (bytes[i].is_ascii_alphanumeric()
                    || bytes[i] == b'_'
                    || bytes[i] == b'$'
                    || bytes[i] == b'.')
            {
                i += 1;
            }
            tokens.push(Token::Ident(source.get(start..i)?.to_string()));
        } else {
            return None;
        }
    }

    Some(tokens)
}

/// Precedence-climbing parser that evaluates as it parses.
///
/// ```text
/// expr    := unary (binop unary)*          -- left-associative, by precedence
/// unary   := ('-' | '+') unary | primary
/// primary := NUMBER
///          | IDENT [ '(' [expr (',' expr)*] ')' ]
///          | '(' expr ')'
///          | '[' [expr (',' expr)*] ']'
/// ```
struct Parser<'a> {
    tokens: &'a [Token],
    pos: usize,
    ctx: &'a ExpressionContext,
}

impl Parser<'_> {
    fn peek(&self) -> Option<&Token> {
        self.tokens.get(self.pos)
    }

    /// Consume `token` if it is next.
    fn eat(&mut self, token: &Token) -> bool {
        if self.peek() == Some(token) {
            self.pos += 1;
            true
        } else {
            false
        }
    }

    fn peek_binary_op(&self) -> Option<BinaryOp> {
        match self.peek()? {
            Token::Plus => Some(BinaryOp::Add),
            Token::Minus => Some(BinaryOp::Sub),
            Token::Star => Some(BinaryOp::Mul),
            Token::Slash => Some(BinaryOp::Div),
            Token::Percent => Some(BinaryOp::Rem),
            _ => None,
        }
    }

    /// Parse a chain of binary operators of at least `min_precedence`.
    /// Operators of equal precedence are folded in a loop, so they
    /// associate to the left and a long chain does not deepen the stack.
    fn parse_binary(&mut self, min_precedence: u8, depth: usize) -> Option<Value> {
        let mut lhs = self.parse_unary(depth)?;

        while let Some(op) = self.peek_binary_op() {
            if op.precedence() < min_precedence {
                break;
            }
            self.pos += 1;
            let rhs = self.parse_binary(op.precedence() + 1, depth)?;
            lhs = match (lhs.as_number(), rhs.as_number()) {
                (Some(a), Some(b)) => Value::Number(op.apply(a, b)),
                _ => Value::Null,
            };
        }

        Some(lhs)
    }

    fn parse_unary(&mut self, depth: usize) -> Option<Value> {
        if depth > MAX_EXPRESSION_DEPTH {
            return None;
        }

        if self.eat(&Token::Minus) {
            let operand = self.parse_unary(depth + 1)?;
            return Some(
                operand
                    .as_number()
                    .map_or(Value::Null, |n| Value::Number(-n)),
            );
        }
        if self.eat(&Token::Plus) {
            return self.parse_unary(depth + 1);
        }

        self.parse_primary(depth)
    }

    fn parse_primary(&mut self, depth: usize) -> Option<Value> {
        let token = self.peek()?.clone();
        self.pos += 1;

        match token {
            Token::Number(n) => Some(Value::Number(n)),
            Token::Ident(name) => {
                if self.eat(&Token::LParen) {
                    let args = self.parse_list(&Token::RParen, depth)?;
                    Some(call_function(&name, &args, self.ctx).unwrap_or_default())
                } else {
                    Some(self.resolve_identifier(&name))
                }
            }
            Token::LParen => {
                let value = self.parse_binary(0, depth + 1)?;
                self.eat(&Token::RParen).then_some(value)
            }
            Token::LBracket => {
                let items = self.parse_list(&Token::RBracket, depth)?;
                Some(Value::Array(
                    items.iter().filter_map(Value::as_number).collect(),
                ))
            }
            _ => None,
        }
    }

    /// Parse a comma-separated expression list up to and including
    /// `close`. Commas inside nested parentheses/brackets belong to the
    /// nested expression, so arguments are only split at this level.
    fn parse_list(&mut self, close: &Token, depth: usize) -> Option<Vec<Value>> {
        let mut items = Vec::new();
        if self.eat(close) {
            return Some(items);
        }
        loop {
            items.push(self.parse_binary(0, depth + 1)?);
            if self.eat(close) {
                return Some(items);
            }
            if !self.eat(&Token::Comma) {
                return None;
            }
        }
    }

    fn resolve_identifier(&self, name: &str) -> Value {
        match name {
            "time" => Value::Number(self.ctx.time),
            "frame" => Value::Number(self.ctx.frame),
            "Math.PI" => Value::Number(std::f32::consts::PI),
            _ => self.ctx.get_variable(name).cloned().unwrap_or_default(),
        }
    }
}

/// Map `t` from `[t_min, t_max]` to `0.0..=1.0`. A zero-length range is a
/// step at `t_min` (as in After Effects) rather than a division by zero.
fn normalized_range(t: Scalar, t_min: Scalar, t_max: Scalar) -> Scalar {
    let span = t_max - t_min;
    if span == 0.0 {
        return if t <= t_min { 0.0 } else { 1.0 };
    }
    let normalized = (t - t_min) / span;
    if normalized.is_nan() {
        0.0
    } else {
        normalized.clamp(0.0, 1.0)
    }
}

/// Arguments of `linear`/`ease*`: `(t, t_min, t_max, v_min, v_max)`, or the
/// three-argument form `(t, v_min, v_max)` with an implied `0..1` range.
fn range_arguments(args: &[Value]) -> Option<[Scalar; 5]> {
    let num = |index: usize| args.get(index).and_then(Value::as_number);
    if args.len() >= 5 {
        Some([num(0)?, num(1)?, num(2)?, num(3)?, num(4)?])
    } else if args.len() == 3 {
        Some([num(0)?, 0.0, 1.0, num(1)?, num(2)?])
    } else {
        None
    }
}

/// Call a built-in function with already-evaluated arguments. Returns
/// `None` for an unknown function or unusable arguments.
fn call_function(name: &str, args: &[Value], ctx: &ExpressionContext) -> Option<Value> {
    let num = |index: usize| args.get(index).and_then(Value::as_number);
    let unary = |f: fn(Scalar) -> Scalar| num(0).map(|v| Value::Number(f(v)));

    match name {
        // Math functions
        "Math.sin" | "sin" => unary(Scalar::sin),
        "Math.cos" | "cos" => unary(Scalar::cos),
        "Math.tan" | "tan" => unary(Scalar::tan),
        "Math.abs" | "abs" => unary(Scalar::abs),
        "Math.floor" | "floor" => unary(Scalar::floor),
        "Math.ceil" | "ceil" => unary(Scalar::ceil),
        "Math.round" | "round" => unary(Scalar::round),
        "Math.sqrt" | "sqrt" => unary(Scalar::sqrt),
        "Math.pow" | "pow" => Some(Value::Number(num(0)?.powf(num(1)?))),
        "Math.min" | "min" => Some(Value::Number(num(0)?.min(num(1)?))),
        "Math.max" | "max" => Some(Value::Number(num(0)?.max(num(1)?))),

        // Lottie-specific functions
        "linear" => {
            let [t, t_min, t_max, v_min, v_max] = range_arguments(args)?;
            let normalized = normalized_range(t, t_min, t_max);
            Some(Value::Number(normalized.mul_add(v_max - v_min, v_min)))
        }
        "ease" | "easeIn" | "easeOut" | "easeInOut" => {
            let [t, t_min, t_max, v_min, v_max] = range_arguments(args)?;
            let normalized = normalized_range(t, t_min, t_max);
            let eased = match name {
                "easeIn" => normalized * normalized,
                "easeOut" => (1.0 - normalized).mul_add(-(1.0 - normalized), 1.0),
                "easeInOut" => {
                    if normalized < 0.5 {
                        2.0 * normalized * normalized
                    } else {
                        1.0 - (-2.0f32).mul_add(normalized, 2.0).powi(2) / 2.0
                    }
                }
                _ => normalized, // Default to linear
            };
            Some(Value::Number(eased.mul_add(v_max - v_min, v_min)))
        }
        "clamp" => {
            let value = num(0)?;
            let (a, b) = (num(1)?, num(2)?);
            // The limits may come in either order (as in After Effects);
            // `f32::clamp` would panic on an inverted or NaN range.
            Some(Value::Number(value.max(a.min(b)).min(a.max(b))))
        }
        "random" => {
            // Simple pseudo-random based on time
            let seed = if args.is_empty() {
                ctx.time
            } else {
                num(0).unwrap_or(0.0)
            };
            Some(Value::Number(pseudo_random(seed)))
        }
        "wiggle" => {
            let freq = num(0)?;
            let amp = num(1)?;

            // Simple wiggle approximation
            let t = ctx.time * freq;
            let noise = (t * 5.7)
                .sin()
                .mul_add(0.2, t.sin().mul_add(0.5, (t * 2.3).cos() * 0.3));
            Some(Value::Number(noise * amp))
        }
        "loopOut" | "loopIn" => {
            // Simplified loop - just return time
            Some(Value::Number(ctx.time))
        }

        // Vector functions
        "length" => {
            let arg = args.first()?;
            arg.as_array().map_or_else(
                || arg.as_number().map(|n| Value::Number(n.abs())),
                |arr| {
                    let sum: Scalar = arr.iter().map(|x| x * x).sum();
                    Some(Value::Number(sum.sqrt()))
                },
            )
        }
        "normalize" => {
            let arg = args.first()?;
            arg.as_array().map_or(Some(Value::Number(1.0)), |arr| {
                let len: Scalar = arr.iter().map(|x| x * x).sum::<Scalar>().sqrt();
                if len > 0.0 {
                    let normalized: Vec<Scalar> = arr.iter().map(|x| x / len).collect();
                    Some(Value::Array(normalized))
                } else {
                    Some(arg.clone())
                }
            })
        }

        _ => None,
    }
}

/// A simple expression evaluator.
///
/// The source is tokenized once at construction and evaluated by a
/// precedence-climbing parser: `*`, `/`, `%` bind tighter than `+`, `-`;
/// all are left-associative; parentheses, unary minus, array literals and
/// (nested) function calls are supported. Nesting deeper than an internal
/// limit, or input that does not parse, evaluates to [`Value::Null`].
#[derive(Debug)]
pub struct ExpressionEvaluator {
    /// Expression source.
    source: String,
    /// Tokenized source; `None` when the source failed to tokenize.
    tokens: Option<Vec<Token>>,
}

impl ExpressionEvaluator {
    /// Create a new evaluator.
    #[must_use]
    pub fn new(source: &str) -> Self {
        Self {
            source: source.to_string(),
            tokens: tokenize(source),
        }
    }

    /// Evaluate the expression.
    #[must_use]
    pub fn evaluate(&self, ctx: &ExpressionContext) -> Value {
        if let Some(tokens) = &self.tokens {
            let mut parser = Parser {
                tokens,
                pos: 0,
                ctx,
            };
            if let Some(value) = parser.parse_binary(0, 0) {
                if parser.pos == tokens.len() {
                    return value;
                }
            }
        }

        // Not a well-formed expression: fall back to a variable whose name
        // is the whole (trimmed) source.
        ctx.get_variable(self.source.trim())
            .cloned()
            .unwrap_or_default()
    }
}

/// Simple pseudo-random function.
fn pseudo_random(seed: Scalar) -> Scalar {
    let x = seed.mul_add(12.9898, 78.233).sin() * 43_758.547;
    x - x.floor()
}

/// Expression compiler (for performance optimization).
#[derive(Debug, Default)]
pub struct ExpressionCompiler {
    /// Cached compiled expressions.
    cache: HashMap<String, CompiledExpression>,
}

impl ExpressionCompiler {
    /// Create a new compiler.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Compile an expression.
    pub fn compile(&mut self, source: &str) -> &CompiledExpression {
        // Bound the cache: callers may feed an unbounded stream of distinct
        // sources (e.g. expressions with inlined, per-frame constants).
        if self.cache.len() >= MAX_COMPILED_EXPRESSIONS && !self.cache.contains_key(source) {
            self.cache.clear();
        }
        self.cache
            .entry(source.to_string())
            .or_insert_with(|| CompiledExpression::new(source))
    }

    /// Evaluate a cached expression.
    pub fn evaluate(&mut self, source: &str, ctx: &ExpressionContext) -> Value {
        self.compile(source).evaluate(ctx)
    }
}

/// A compiled expression.
#[derive(Debug)]
pub struct CompiledExpression {
    /// The evaluator.
    evaluator: ExpressionEvaluator,
}

impl CompiledExpression {
    /// Create a new compiled expression.
    #[must_use]
    pub fn new(source: &str) -> Self {
        Self {
            evaluator: ExpressionEvaluator::new(source),
        }
    }

    /// Evaluate the expression.
    #[must_use]
    pub fn evaluate(&self, ctx: &ExpressionContext) -> Value {
        self.evaluator.evaluate(ctx)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_simple_number() {
        let ctx = ExpressionContext::new();
        let eval = ExpressionEvaluator::new("42");

        let result = eval.evaluate(&ctx);
        assert_eq!(result.as_number(), Some(42.0));
    }

    #[test]
    fn test_time_variable() {
        let mut ctx = ExpressionContext::new();
        ctx.set_time(2.5, 30.0);

        let eval = ExpressionEvaluator::new("time");
        let result = eval.evaluate(&ctx);
        assert_eq!(result.as_number(), Some(2.5));
    }

    #[test]
    fn test_math_operations() {
        let ctx = ExpressionContext::new();

        let eval = ExpressionEvaluator::new("10 + 5");
        assert_eq!(eval.evaluate(&ctx).as_number(), Some(15.0));

        let eval = ExpressionEvaluator::new("10 - 5");
        assert_eq!(eval.evaluate(&ctx).as_number(), Some(5.0));

        let eval = ExpressionEvaluator::new("10 * 5");
        assert_eq!(eval.evaluate(&ctx).as_number(), Some(50.0));

        let eval = ExpressionEvaluator::new("10 / 5");
        assert_eq!(eval.evaluate(&ctx).as_number(), Some(2.0));
    }

    #[test]
    fn test_math_functions() {
        let ctx = ExpressionContext::new();

        let eval = ExpressionEvaluator::new("abs(-5)");
        assert_eq!(eval.evaluate(&ctx).as_number(), Some(5.0));

        let eval = ExpressionEvaluator::new("floor(3.7)");
        assert_eq!(eval.evaluate(&ctx).as_number(), Some(3.0));

        let eval = ExpressionEvaluator::new("ceil(3.2)");
        assert_eq!(eval.evaluate(&ctx).as_number(), Some(4.0));
    }

    #[test]
    fn test_linear_interpolation() {
        let ctx = ExpressionContext::new();

        let eval = ExpressionEvaluator::new("linear(0.5, 0, 1, 0, 100)");
        assert_eq!(eval.evaluate(&ctx).as_number(), Some(50.0));
    }

    #[test]
    fn test_clamp() {
        let ctx = ExpressionContext::new();

        let eval = ExpressionEvaluator::new("clamp(150, 0, 100)");
        assert_eq!(eval.evaluate(&ctx).as_number(), Some(100.0));

        let eval = ExpressionEvaluator::new("clamp(-50, 0, 100)");
        assert_eq!(eval.evaluate(&ctx).as_number(), Some(0.0));
    }

    #[test]
    fn test_array_value() {
        let ctx = ExpressionContext::new();

        let eval = ExpressionEvaluator::new("[1, 2, 3]");
        let result = eval.evaluate(&ctx);
        assert_eq!(result.as_array(), Some(&[1.0, 2.0, 3.0][..]));
    }

    fn eval(source: &str) -> Value {
        ExpressionEvaluator::new(source).evaluate(&ExpressionContext::new())
    }

    fn eval_number(source: &str) -> Option<Scalar> {
        eval(source).as_number()
    }

    #[test]
    fn test_clamp_with_inverted_or_nan_limits_does_not_panic() {
        // Limits in either order, as in After Effects.
        assert_eq!(eval_number("clamp(1, 5, 0)"), Some(1.0));
        assert_eq!(eval_number("clamp(9, 5, 0)"), Some(5.0));
        assert_eq!(eval_number("clamp(-3, 5, 0)"), Some(0.0));
        // NaN limit (sqrt of a negative number) must not panic either.
        let _ = eval("clamp(1, sqrt(-1), 2)");
        let _ = eval("clamp(1, 0, sqrt(-1))");
    }

    #[test]
    fn test_long_operator_chain_does_not_overflow_stack() {
        let terms = 100_000;
        let source = vec!["1"; terms].join(" + ");
        assert_eq!(eval_number(&source), Some(100_000.0));
    }

    #[test]
    fn test_mixed_chain_of_undefined_variables_is_linear_time() {
        // The split-and-retry evaluator re-evaluated both sides for every
        // operator when a side was non-numeric: exponential in the term
        // count. 400 terms must now be instantaneous.
        let mut source = String::from("x");
        for i in 0..400 {
            source.push_str(if i % 2 == 0 { " + x" } else { " - x" });
        }
        let started = std::time::Instant::now();
        assert!(eval_number(&source).is_none());
        assert!(started.elapsed() < std::time::Duration::from_secs(2));
    }

    #[test]
    fn test_deep_nesting_is_capped_not_a_stack_overflow() {
        let depth = 100_000;
        let source = format!("{}1{}", "(".repeat(depth), ")".repeat(depth));
        assert!(eval_number(&source).is_none());

        let source = format!("{}1", "-".repeat(depth));
        assert!(eval_number(&source).is_none());

        let source = format!("{}1{}", "abs(".repeat(depth), ")".repeat(depth));
        assert!(eval_number(&source).is_none());

        // Moderate nesting still works.
        assert_eq!(eval_number("((((1 + 2))))"), Some(3.0));
    }

    #[test]
    fn test_operators_are_left_associative() {
        assert_eq!(eval_number("10 - 5 - 2"), Some(3.0));
        assert_eq!(eval_number("8 / 4 / 2"), Some(1.0));
        assert_eq!(eval_number("10 - 3 - 2 + 1"), Some(6.0));
        assert_eq!(eval_number("20 % 7 % 5"), Some(1.0));
    }

    #[test]
    fn test_operator_precedence_and_grouping() {
        assert_eq!(eval_number("2 + 3 * 4"), Some(14.0));
        assert_eq!(eval_number("2 * 3 + 4"), Some(10.0));
        assert_eq!(eval_number("(2 + 3) * 4"), Some(20.0));
        assert_eq!(eval_number("-2 * 3"), Some(-6.0));
        assert_eq!(eval_number("10 - -3"), Some(13.0));
        assert_eq!(eval_number("2*3+4"), Some(10.0));
        assert_eq!(eval_number("1e2 + 1.5"), Some(101.5));
        assert_eq!(eval_number("7 / 0"), Some(0.0));
        assert_eq!(eval_number("7 % 0"), Some(0.0));
    }

    #[test]
    fn test_nested_calls_split_arguments_at_depth_zero() {
        assert_eq!(eval_number("max(min(1, 2), 3)"), Some(3.0));
        assert_eq!(eval_number("min(max(1, 2), max(3, 4))"), Some(2.0));
        assert_eq!(eval_number("max(1 + 2, 3) * 2"), Some(6.0));
        assert_eq!(eval_number("length([3, 4])"), Some(5.0));
        assert_eq!(
            eval_number("abs(min(-1, -2)) + pow(2, max(1, 3))"),
            Some(10.0)
        );
        assert_eq!(eval("[1 + 1, max(2, 3)]").as_array(), Some(&[2.0, 3.0][..]));
    }

    #[test]
    fn test_malformed_input_is_null() {
        for source in ["", "1 +", "(1", "1 2", "max(1,", "@", "1 + * 2", ")", "[1,"] {
            assert!(eval_number(source).is_none(), "source {source:?}");
        }
        assert!(eval_number("unknownFunction(1)").is_none());
    }

    #[test]
    fn test_variables_and_builtin_identifiers() {
        let mut ctx = ExpressionContext::new();
        ctx.set_time(2.0, 30.0);
        ctx.set_variable("speed", Value::Number(3.0));

        let eval = |source: &str| ExpressionEvaluator::new(source).evaluate(&ctx).as_number();
        assert_eq!(eval("speed"), Some(3.0));
        assert_eq!(eval("time * speed + frame"), Some(66.0));
        assert_eq!(eval("missing + 1"), None);
    }

    #[test]
    fn test_linear_and_ease_with_zero_length_range() {
        // t_min == t_max used to divide by zero (NaN / infinity).
        assert_eq!(eval_number("linear(1, 1, 1, 0, 100)"), Some(0.0));
        assert_eq!(eval_number("linear(2, 1, 1, 0, 100)"), Some(100.0));
        assert_eq!(eval_number("linear(0, 1, 1, 0, 100)"), Some(0.0));
        assert_eq!(eval_number("easeIn(1, 1, 1, 0, 100)"), Some(0.0));
        assert_eq!(eval_number("easeInOut(2, 1, 1, 0, 100)"), Some(100.0));
        // Three-argument form: implied 0..1 range.
        assert_eq!(eval_number("linear(0.25, 0, 100)"), Some(25.0));
    }

    #[test]
    fn test_expression_compiler_cache_is_bounded() {
        let mut compiler = ExpressionCompiler::new();
        let ctx = ExpressionContext::new();

        for i in 0..(MAX_COMPILED_EXPRESSIONS * 3) {
            let source = format!("{i} + 1");
            assert!(compiler.evaluate(&source, &ctx).as_number().is_some());
            assert!(compiler.cache.len() <= MAX_COMPILED_EXPRESSIONS);
        }
    }

    #[test]
    fn test_expression_compiler() {
        let mut compiler = ExpressionCompiler::new();
        let ctx = ExpressionContext::new();

        let result = compiler.evaluate("10 + 5", &ctx);
        assert_eq!(result.as_number(), Some(15.0));

        // Second call should use cache
        let result = compiler.evaluate("10 + 5", &ctx);
        assert_eq!(result.as_number(), Some(15.0));
    }
}
