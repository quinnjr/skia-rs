//! `SkSL` (Skia Shading Language) parser.
//!
//! `SkSL` is a shading language similar to GLSL, designed for Skia's
//! runtime effects system. This module provides:
//! - Lexer for tokenizing `SkSL` source
//! - Parser for building an AST
//! - Type system for `SkSL` types
//! - Compilation to target languages (GLSL, SPIR-V, MSL, WGSL)

/// Preprocess `SkSL` source: comments, `#define`, `#undef`, `#ifdef`,
/// `#ifndef`, `#else` and `#endif`.
///
/// This is a minimal preprocessor:
///
/// - Comments (`//` and `/* */`) are removed first, as in C, so a comment
///   after a `#define` is not part of the macro and a directive inside a
///   block comment is not executed. Line breaks are kept (also the ones
///   inside block comments and those of directive lines), so the output has
///   the same line numbering as the input.
/// - Object-like macros are substituted as text, whole identifiers only, and
///   the replacement is rescanned, so one macro may use another
///   (`#define TAU (2.0 * PI)`). A macro is never expanded inside its own
///   expansion.
/// - Function-like macros, token pasting, `#if` and `#elif` are not
///   supported. An `#if` / `#elif` that would have to be evaluated is an
///   error; inside a region that is skipped anyway they only take part in
///   the nesting.
///
/// Returns an empty string if the source cannot be preprocessed (see
/// [`preprocess_bounded`] for the error cases).
#[must_use]
pub fn preprocess(src: &str) -> String {
    preprocess_impl(src, usize::MAX).unwrap_or_default()
}

/// Preprocess `SkSL` source like [`preprocess`], but fail once the expanded
/// output grows beyond `max_len` bytes.
///
/// `#define` substitution can multiply the size of the input (a long macro
/// body times many uses), so callers handling untrusted source should use
/// this bounded form.
///
/// # Errors
///
/// Returns an error string if the preprocessed output would exceed
/// `max_len` bytes, if macro expansion nests or costs too much, or if the
/// source uses an `#if` / `#elif` that would have to be evaluated.
pub fn preprocess_bounded(src: &str, max_len: usize) -> Result<String, String> {
    preprocess_impl(src, max_len)
}

/// Maximum nesting of macro expansions (a macro whose replacement uses a
/// macro whose replacement uses a macro, ...). Expansion recurses once per
/// level.
const MAX_EXPANSION_DEPTH: usize = 32;

/// Upper bound on the bytes of macro replacement text scanned while
/// preprocessing one source. Rescanning lets macros that expand to nothing
/// multiply work without producing output, so the output limit alone does
/// not bound the time spent.
const MAX_EXPANSION_WORK: usize = 16 * 1024 * 1024;

/// One open conditional (`#ifdef` ... `#endif`).
struct Conditional {
    /// Whether lines of the current branch are emitted.
    emitting: bool,
    /// Whether this or an earlier branch of the conditional was selected.
    taken: bool,
    /// Whether the enclosing region is emitted.
    parent: bool,
}

/// Remove `//` and `/* */` comments. A block comment becomes one space plus
/// the line breaks it contained, so tokens stay separated and line numbers
/// are unchanged. `SkSL` has no string or character literals, so comment
/// markers cannot occur inside one.
///
/// On a directive line the comment does not end the directive, as in C
/// (`#define A 1 /* ... */ + 2` spanning lines defines `1 + 2`): the line
/// breaks it contained are emitted after the end of that line instead.
fn strip_comments(src: &str) -> String {
    let mut out = String::with_capacity(src.len());
    let mut chars = src.chars().peekable();
    // Whether the current output line is a directive (`None` while it has
    // only blanks so far), and the line breaks owed to block comments
    // inside a directive on it. Tracked as the output grows: rescanning
    // the line at each comment would be quadratic.
    let mut directive: Option<bool> = None;
    let mut deferred = 0usize;
    while let Some(c) = chars.next() {
        if c == '/' && chars.peek() == Some(&'/') {
            while chars.peek().is_some_and(|&n| n != '\n') {
                chars.next();
            }
        } else if c == '/' && chars.peek() == Some(&'*') {
            chars.next();
            out.push(' ');
            let in_directive = directive == Some(true);
            let mut previous = '\0';
            for n in chars.by_ref() {
                if n == '/' && previous == '*' {
                    break;
                }
                if n == '\n' {
                    if in_directive {
                        deferred += 1;
                    } else {
                        out.push('\n');
                        directive = None;
                    }
                }
                previous = n;
            }
        } else {
            out.push(c);
            if c == '\n' {
                for _ in 0..deferred {
                    out.push('\n');
                }
                deferred = 0;
                directive = None;
            } else if directive.is_none() && !c.is_whitespace() {
                directive = Some(c == '#');
            }
        }
    }
    out
}

/// Split a directive line into its name and the rest of the line
/// (`"  # define X 1"` gives `("define", " X 1")`). `None` if the line is
/// not a directive.
fn split_directive(line: &str) -> Option<(&str, &str)> {
    let rest = line.trim_start().strip_prefix('#')?.trim_start();
    let end = rest
        .find(|c: char| !c.is_ascii_alphabetic())
        .unwrap_or(rest.len());
    Some(rest.split_at(end))
}

fn preprocess_impl(src: &str, max_len: usize) -> Result<String, String> {
    let too_long = || format!("preprocessed source exceeds the limit of {max_len} bytes");
    let unsupported = |directive: &str| {
        format!("#{directive} is not supported (only #ifdef, #ifndef, #else and #endif are)")
    };
    let stripped = strip_comments(src);
    let mut defines: std::collections::HashMap<String, String> = std::collections::HashMap::new();
    let mut out = String::with_capacity(stripped.len());
    let mut conditionals: Vec<Conditional> = Vec::new();
    let mut work = 0usize;

    for line in stripped.lines() {
        let emitting = conditionals.last().is_none_or(|c| c.emitting);
        match split_directive(line) {
            Some(("define", rest)) => {
                if emitting {
                    let rest = rest.trim_start();
                    if let Some(space) = rest.find(char::is_whitespace) {
                        let name = rest[..space].trim().to_string();
                        let value = rest[space..].trim().to_string();
                        defines.insert(name, value);
                    } else if !rest.is_empty() {
                        // #define NAME with no value: register as empty
                        defines.insert(rest.trim().to_string(), String::new());
                    }
                }
            }
            Some(("undef", rest)) => {
                if emitting {
                    defines.remove(rest.trim());
                }
            }
            Some((directive @ ("ifdef" | "ifndef"), rest)) => {
                let is_defined = defines.contains_key(rest.trim());
                let selected = is_defined == (directive == "ifdef");
                conditionals.push(Conditional {
                    emitting: emitting && selected,
                    taken: selected,
                    parent: emitting,
                });
            }
            Some(("if", _)) => {
                if emitting {
                    return Err(unsupported("if"));
                }
                // Skipped anyway: it only has to pair with its #endif.
                conditionals.push(Conditional {
                    emitting: false,
                    taken: true,
                    parent: false,
                });
            }
            Some(("elif", _)) => {
                if let Some(conditional) = conditionals.last_mut() {
                    if conditional.parent && !conditional.taken {
                        return Err(unsupported("elif"));
                    }
                    conditional.emitting = false;
                }
            }
            Some(("else", _)) => {
                if let Some(conditional) = conditionals.last_mut() {
                    conditional.emitting = conditional.parent && !conditional.taken;
                    conditional.taken = true;
                }
            }
            Some(("endif", _)) => {
                conditionals.pop();
            }
            _ => {
                if emitting {
                    // The output limit also bounds the expansion of this
                    // one line, so a single line cannot balloon before the
                    // check.
                    let mut active = Vec::new();
                    expand_macros(line, &defines, &mut active, &mut out, max_len, &mut work)
                        .map_err(|e| match e {
                            ExpansionError::OutputLimit => too_long(),
                            ExpansionError::Depth => format!(
                                "macro expansion nests more than {MAX_EXPANSION_DEPTH} levels"
                            ),
                            ExpansionError::Work => "macro expansion is too expensive".to_string(),
                        })?;
                }
            }
        }
        // Every input line yields one output line, so line numbers survive.
        out.push('\n');
        if out.len() > max_len {
            return Err(too_long());
        }
    }
    Ok(out)
}

/// Why macro expansion was abandoned.
enum ExpansionError {
    /// The output would exceed the caller's length limit.
    OutputLimit,
    /// Macros nest deeper than [`MAX_EXPANSION_DEPTH`].
    Depth,
    /// More than [`MAX_EXPANSION_WORK`] bytes of replacement text scanned.
    Work,
}

/// Append `text` to `out` with every defined name replaced by its (rescanned)
/// replacement. `active` holds the macros currently being expanded, which
/// are not expanded again.
fn expand_macros<'d>(
    text: &str,
    defines: &'d std::collections::HashMap<String, String>,
    active: &mut Vec<&'d str>,
    out: &mut String,
    max_len: usize,
    work: &mut usize,
) -> Result<(), ExpansionError> {
    if defines.is_empty() {
        out.push_str(text);
        return if out.len() > max_len {
            Err(ExpansionError::OutputLimit)
        } else {
            Ok(())
        };
    }
    let is_word = |c: char| c.is_ascii_alphanumeric() || c == '_';
    let mut chars = text.char_indices().peekable();
    while let Some((start, c)) = chars.next() {
        if c.is_ascii_alphabetic() || c == '_' || c.is_ascii_digit() {
            let mut end = start + c.len_utf8();
            while let Some(&(pos, next)) = chars.peek() {
                // A number takes its digits, letters and dots with it
                // (`1e5`, `2.0f`), so no part of it is taken for a name.
                if is_word(next) || (c.is_ascii_digit() && next == '.') {
                    chars.next();
                    end = pos + next.len_utf8();
                } else {
                    break;
                }
            }
            let token = &text[start..end];
            match defines.get_key_value(token) {
                Some((name, value)) if !c.is_ascii_digit() && !active.contains(&name.as_str()) => {
                    *work = work.saturating_add(value.len() + 1);
                    if *work > MAX_EXPANSION_WORK {
                        return Err(ExpansionError::Work);
                    }
                    if active.len() >= MAX_EXPANSION_DEPTH {
                        return Err(ExpansionError::Depth);
                    }
                    active.push(name.as_str());
                    expand_macros(value, defines, active, out, max_len, work)?;
                    active.pop();
                }
                _ => out.push_str(token),
            }
        } else {
            out.push(c);
        }
        if out.len() > max_len {
            return Err(ExpansionError::OutputLimit);
        }
    }
    Ok(())
}

/// `SkSL` token types.
#[derive(Debug, Clone, PartialEq)]
pub enum Token {
    // Literals
    /// Integer literal.
    IntLit(i32),
    /// Float literal.
    FloatLit(f32),
    /// Boolean literal.
    BoolLit(bool),
    /// Identifier.
    Ident(String),

    // Keywords
    /// `if`
    If,
    /// `else`
    Else,
    /// `for`
    For,
    /// `while`
    While,
    /// `do`
    Do,
    /// `return`
    Return,
    /// `break`
    Break,
    /// `continue`
    Continue,
    /// `discard`
    Discard,
    /// `struct`
    Struct,
    /// `uniform`
    Uniform,
    /// `in`
    In,
    /// `out`
    Out,
    /// `inout`
    InOut,
    /// `const`
    Const,
    /// `layout`
    Layout,

    // Types
    /// `void`
    Void,
    /// `bool`
    Bool,
    /// `int`
    Int,
    /// `float`
    Float,
    /// `half` (16-bit float)
    Half,
    /// `vec2`
    Vec2,
    /// `vec3`
    Vec3,
    /// `vec4`
    Vec4,
    /// `half2`
    Half2,
    /// `half3`
    Half3,
    /// `half4`
    Half4,
    /// `mat2`
    Mat2,
    /// `mat3`
    Mat3,
    /// `mat4`
    Mat4,
    /// `sampler2D`
    Sampler2D,
    /// `shader`
    Shader,
    /// `colorFilter`
    ColorFilter,
    /// `blender`
    Blender,

    // Operators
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
    /// `=`
    Eq,
    /// `==`
    EqEq,
    /// `!=`
    NotEq,
    /// `<`
    Lt,
    /// `<=`
    LtEq,
    /// `>`
    Gt,
    /// `>=`
    GtEq,
    /// `&&`
    AndAnd,
    /// `||`
    OrOr,
    /// `!`
    Bang,
    /// `&`
    And,
    /// `|`
    Or,
    /// `^`
    Caret,
    /// `~`
    Tilde,
    /// `<<`
    LtLt,
    /// `>>`
    GtGt,
    /// `+=`
    PlusEq,
    /// `-=`
    MinusEq,
    /// `*=`
    StarEq,
    /// `/=`
    SlashEq,
    /// `++`
    PlusPlus,
    /// `--`
    MinusMinus,
    /// `?`
    Question,
    /// `:`
    Colon,
    /// `.`
    Dot,
    /// `,`
    Comma,
    /// `;`
    Semi,

    // Delimiters
    /// `(`
    LParen,
    /// `)`
    RParen,
    /// `{`
    LBrace,
    /// `}`
    RBrace,
    /// `[`
    LBracket,
    /// `]`
    RBracket,

    // Special
    /// End of file.
    Eof,
    /// Unknown token.
    Unknown(char),
}

/// `SkSL` lexer.
pub struct Lexer<'a> {
    source: &'a str,
    chars: std::iter::Peekable<std::str::CharIndices<'a>>,
    current_pos: usize,
    /// Whether the previous token was `-`. Only then is the literal
    /// `2147483648` an integer (see [`Lexer::scan_number`]).
    after_minus: bool,
}

impl<'a> Lexer<'a> {
    /// Create a new lexer.
    #[must_use]
    pub fn new(source: &'a str) -> Self {
        Self {
            source,
            chars: source.char_indices().peekable(),
            current_pos: 0,
            after_minus: false,
        }
    }

    /// Get the next token.
    pub fn next_token(&mut self) -> Token {
        let token = self.scan_token();
        self.after_minus = matches!(token, Token::Minus);
        token
    }

    fn scan_token(&mut self) -> Token {
        self.skip_whitespace_and_comments();

        let Some(&(pos, ch)) = self.chars.peek() else {
            return Token::Eof;
        };
        self.current_pos = pos;

        // Numbers
        if ch.is_ascii_digit()
            || (ch == '.' && self.peek_next_char().is_some_and(|c| c.is_ascii_digit()))
        {
            return self.scan_number();
        }

        // Identifiers and keywords
        if ch.is_ascii_alphabetic() || ch == '_' {
            return self.scan_identifier();
        }

        // Operators and delimiters
        self.chars.next();
        self.scan_operator(ch)
    }

    /// Scan an operator or delimiter token starting with `ch` (which has
    /// already been consumed from the character stream).
    fn scan_operator(&mut self, ch: char) -> Token {
        match ch {
            '+' => {
                if self.match_char('+') {
                    Token::PlusPlus
                } else if self.match_char('=') {
                    Token::PlusEq
                } else {
                    Token::Plus
                }
            }
            '-' => {
                if self.match_char('-') {
                    Token::MinusMinus
                } else if self.match_char('=') {
                    Token::MinusEq
                } else {
                    Token::Minus
                }
            }
            '*' => {
                if self.match_char('=') {
                    Token::StarEq
                } else {
                    Token::Star
                }
            }
            '/' => {
                if self.match_char('=') {
                    Token::SlashEq
                } else {
                    Token::Slash
                }
            }
            '%' => Token::Percent,
            '=' => {
                if self.match_char('=') {
                    Token::EqEq
                } else {
                    Token::Eq
                }
            }
            '!' => {
                if self.match_char('=') {
                    Token::NotEq
                } else {
                    Token::Bang
                }
            }
            '<' => {
                if self.match_char('=') {
                    Token::LtEq
                } else if self.match_char('<') {
                    Token::LtLt
                } else {
                    Token::Lt
                }
            }
            '>' => {
                if self.match_char('=') {
                    Token::GtEq
                } else if self.match_char('>') {
                    Token::GtGt
                } else {
                    Token::Gt
                }
            }
            '&' => {
                if self.match_char('&') {
                    Token::AndAnd
                } else {
                    Token::And
                }
            }
            '|' => {
                if self.match_char('|') {
                    Token::OrOr
                } else {
                    Token::Or
                }
            }
            '^' => Token::Caret,
            '~' => Token::Tilde,
            '?' => Token::Question,
            ':' => Token::Colon,
            '.' => Token::Dot,
            ',' => Token::Comma,
            ';' => Token::Semi,
            '(' => Token::LParen,
            ')' => Token::RParen,
            '{' => Token::LBrace,
            '}' => Token::RBrace,
            '[' => Token::LBracket,
            ']' => Token::RBracket,
            _ => Token::Unknown(ch),
        }
    }

    fn skip_whitespace_and_comments(&mut self) {
        loop {
            // Skip whitespace
            while self.chars.peek().is_some_and(|&(_, c)| c.is_whitespace()) {
                self.chars.next();
            }

            // Check for comments
            if let Some(&(_, '/')) = self.chars.peek() {
                let mut chars_clone = self.chars.clone();
                chars_clone.next();

                if let Some(&(_, '/')) = chars_clone.peek() {
                    // Line comment
                    self.chars.next();
                    self.chars.next();
                    while self.chars.peek().is_some_and(|&(_, c)| c != '\n') {
                        self.chars.next();
                    }
                    continue;
                } else if let Some(&(_, '*')) = chars_clone.peek() {
                    // Block comment
                    self.chars.next();
                    self.chars.next();
                    while let Some(&(_, c)) = self.chars.peek() {
                        self.chars.next();
                        if c == '*' && self.chars.peek().is_some_and(|&(_, c)| c == '/') {
                            self.chars.next();
                            break;
                        }
                    }
                    continue;
                }
            }

            break;
        }
    }

    fn match_char(&mut self, expected: char) -> bool {
        if self.chars.peek().is_some_and(|&(_, c)| c == expected) {
            self.chars.next();
            true
        } else {
            false
        }
    }

    fn peek_next_char(&self) -> Option<char> {
        let mut chars_clone = self.chars.clone();
        chars_clone.next();
        chars_clone.peek().map(|&(_, c)| c)
    }

    /// Scan a numeric literal.
    ///
    /// Integer literals follow GLSL: a leading `0x` / `0X` is hexadecimal, a
    /// leading `0` followed by more digits is octal, anything else decimal.
    /// A hexadecimal or octal literal may use all 32 bits (`0xFFFFFFFF` is
    /// the `int` with that bit pattern, `-1`). A decimal literal must fit an
    /// `int`, with one exception: `2147483648` directly after a `-` is the
    /// bit pattern of the most negative `int`, so that `-2147483648` can be
    /// written (negating or subtracting that pattern wraps to the intended
    /// value).
    ///
    /// A literal that does not parse (out of range, a digit the radix does
    /// not have, a dangling exponent, ...) is a lex error, surfaced as an
    /// `Unknown` token so the parser rejects the program instead of silently
    /// reading 0.
    fn scan_number(&mut self) -> Token {
        let start = self.current_pos;
        let first = self.source[start..].chars().next().unwrap_or('0');
        let from_bits = |bits: u32| Token::IntLit(i32::from_ne_bytes(bits.to_ne_bytes()));

        if self.source[start..].starts_with("0x") || self.source[start..].starts_with("0X") {
            self.chars.next();
            self.chars.next();
            // Take the whole word, so that `0xZZ` is one bad literal.
            while self
                .chars
                .peek()
                .is_some_and(|&(_, c)| c.is_ascii_alphanumeric() || c == '_')
            {
                self.chars.next();
            }
            let end = self.chars.peek().map_or(self.source.len(), |&(pos, _)| pos);
            let digits = &self.source[start + 2..end];
            return u32::from_str_radix(digits, 16).map_or(Token::Unknown(first), from_bits);
        }

        let mut has_dot = false;
        let mut has_exp = false;

        while let Some(&(pos, ch)) = self.chars.peek() {
            if ch.is_ascii_digit() {
                self.chars.next();
            } else if ch == '.' && !has_dot && !has_exp {
                has_dot = true;
                self.chars.next();
            } else if (ch == 'e' || ch == 'E') && !has_exp {
                has_exp = true;
                self.chars.next();
                if self
                    .chars
                    .peek()
                    .is_some_and(|&(_, c)| c == '+' || c == '-')
                {
                    self.chars.next();
                }
            } else if ch == 'f' || ch == 'F' {
                // Float suffix
                self.chars.next();
                break;
            } else {
                break;
            }
            self.current_pos = pos;
        }

        let end = self.chars.peek().map_or(self.source.len(), |&(pos, _)| pos);
        let text = self.source[start..end].trim_end_matches(['f', 'F']);

        if has_dot || has_exp {
            // A literal too large for a `float` is an error, not infinity
            // (no target has an infinity literal to emit for it).
            return text
                .parse()
                .ok()
                .filter(|value: &f32| value.is_finite())
                .map_or(Token::Unknown(first), Token::FloatLit);
        }
        if text.len() > 1 && text.starts_with('0') {
            return u32::from_str_radix(&text[1..], 8).map_or(Token::Unknown(first), from_bits);
        }
        match text.parse::<u32>() {
            Ok(value) if i32::try_from(value).is_ok() => from_bits(value),
            Ok(value) if value == i32::MIN.unsigned_abs() && self.after_minus => from_bits(value),
            _ => Token::Unknown(first),
        }
    }

    fn scan_identifier(&mut self) -> Token {
        let start = self.current_pos;

        while self
            .chars
            .peek()
            .is_some_and(|&(_, c)| c.is_ascii_alphanumeric() || c == '_')
        {
            self.chars.next();
        }

        let end = self.chars.peek().map_or(self.source.len(), |&(pos, _)| pos);
        let text = &self.source[start..end];

        // Check for keywords
        match text {
            "if" => Token::If,
            "else" => Token::Else,
            "for" => Token::For,
            "while" => Token::While,
            "do" => Token::Do,
            "return" => Token::Return,
            "break" => Token::Break,
            "continue" => Token::Continue,
            "discard" => Token::Discard,
            "struct" => Token::Struct,
            "uniform" => Token::Uniform,
            "in" => Token::In,
            "out" => Token::Out,
            "inout" => Token::InOut,
            "const" => Token::Const,
            "layout" => Token::Layout,
            "void" => Token::Void,
            "bool" => Token::Bool,
            "int" => Token::Int,
            "float" => Token::Float,
            "half" => Token::Half,
            "vec2" | "float2" => Token::Vec2,
            "vec3" | "float3" => Token::Vec3,
            "vec4" | "float4" => Token::Vec4,
            "half2" => Token::Half2,
            "half3" => Token::Half3,
            "half4" => Token::Half4,
            "mat2" | "float2x2" => Token::Mat2,
            "mat3" | "float3x3" => Token::Mat3,
            "mat4" | "float4x4" => Token::Mat4,
            "sampler2D" => Token::Sampler2D,
            "shader" => Token::Shader,
            "colorFilter" => Token::ColorFilter,
            "blender" => Token::Blender,
            "true" => Token::BoolLit(true),
            "false" => Token::BoolLit(false),
            _ => Token::Ident(text.to_string()),
        }
    }
}

/// `SkSL` type.
#[derive(Debug, Clone, PartialEq)]
pub enum SkslType {
    /// Void type.
    Void,
    /// Boolean.
    Bool,
    /// 32-bit integer.
    Int,
    /// 32-bit float.
    Float,
    /// 16-bit float (half precision).
    Half,
    /// 2-component float vector.
    Vec2,
    /// 3-component float vector.
    Vec3,
    /// 4-component float vector.
    Vec4,
    /// 2-component half vector.
    Half2,
    /// 3-component half vector.
    Half3,
    /// 4-component half vector.
    Half4,
    /// 2x2 float matrix.
    Mat2,
    /// 3x3 float matrix.
    Mat3,
    /// 4x4 float matrix.
    Mat4,
    /// 2D texture sampler.
    Sampler2D,
    /// Shader child.
    Shader,
    /// Color filter child.
    ColorFilter,
    /// Blender child.
    Blender,
    /// Array type.
    Array(Box<Self>, usize),
    /// Struct type.
    Struct(String),
}

impl std::fmt::Display for SkslType {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Void => write!(f, "void"),
            Self::Bool => write!(f, "bool"),
            Self::Int => write!(f, "int"),
            Self::Float => write!(f, "float"),
            Self::Half => write!(f, "half"),
            Self::Vec2 => write!(f, "vec2"),
            Self::Vec3 => write!(f, "vec3"),
            Self::Vec4 => write!(f, "vec4"),
            Self::Half2 => write!(f, "half2"),
            Self::Half3 => write!(f, "half3"),
            Self::Half4 => write!(f, "half4"),
            Self::Mat2 => write!(f, "mat2"),
            Self::Mat3 => write!(f, "mat3"),
            Self::Mat4 => write!(f, "mat4"),
            Self::Sampler2D => write!(f, "sampler2D"),
            Self::Shader => write!(f, "shader"),
            Self::ColorFilter => write!(f, "colorFilter"),
            Self::Blender => write!(f, "blender"),
            Self::Array(inner, n) => write!(f, "{inner}[{n}]"),
            Self::Struct(name) => write!(f, "struct {name}"),
        }
    }
}

impl SkslType {
    /// Get the GLSL type name.
    #[must_use]
    pub const fn glsl_name(&self) -> &'static str {
        match self {
            Self::Void => "void",
            Self::Bool => "bool",
            Self::Int => "int",
            // GLSL uses float for mediump
            Self::Float | Self::Half => "float",
            Self::Vec2 | Self::Half2 => "vec2",
            Self::Vec3 | Self::Half3 => "vec3",
            Self::Vec4 | Self::Half4 => "vec4",
            Self::Mat2 => "mat2",
            Self::Mat3 => "mat3",
            Self::Mat4 => "mat4",
            Self::Sampler2D | Self::Shader | Self::ColorFilter | Self::Blender => "sampler2D",
            Self::Array(_, _) => "array",
            Self::Struct(_) => "struct",
        }
    }

    /// Get the WGSL type name.
    #[must_use]
    pub const fn wgsl_name(&self) -> &'static str {
        match self {
            Self::Void => "()",
            Self::Bool => "bool",
            Self::Int => "i32",
            Self::Float => "f32",
            Self::Half => "f16",
            Self::Vec2 => "vec2<f32>",
            Self::Vec3 => "vec3<f32>",
            Self::Vec4 => "vec4<f32>",
            Self::Half2 => "vec2<f16>",
            Self::Half3 => "vec3<f16>",
            Self::Half4 => "vec4<f16>",
            Self::Mat2 => "mat2x2<f32>",
            Self::Mat3 => "mat3x3<f32>",
            Self::Mat4 => "mat4x4<f32>",
            Self::Sampler2D | Self::Shader | Self::ColorFilter | Self::Blender => "texture_2d<f32>",
            Self::Array(_, _) => "array",
            Self::Struct(_) => "struct",
        }
    }

    /// Check if this is a scalar type.
    #[must_use]
    pub const fn is_scalar(&self) -> bool {
        matches!(self, Self::Bool | Self::Int | Self::Float | Self::Half)
    }

    /// Check if this is a vector type.
    #[must_use]
    pub const fn is_vector(&self) -> bool {
        matches!(
            self,
            Self::Vec2 | Self::Vec3 | Self::Vec4 | Self::Half2 | Self::Half3 | Self::Half4
        )
    }

    /// Check if this is a matrix type.
    #[must_use]
    pub const fn is_matrix(&self) -> bool {
        matches!(self, Self::Mat2 | Self::Mat3 | Self::Mat4)
    }

    /// Get the number of components for vector types.
    #[must_use]
    pub const fn vector_size(&self) -> Option<usize> {
        match self {
            Self::Vec2 | Self::Half2 => Some(2),
            Self::Vec3 | Self::Half3 => Some(3),
            Self::Vec4 | Self::Half4 => Some(4),
            _ => None,
        }
    }
}

/// AST expression.
#[derive(Debug, Clone)]
pub enum Expr {
    /// Integer literal.
    IntLit(i32),
    /// Float literal.
    FloatLit(f32),
    /// Boolean literal.
    BoolLit(bool),
    /// Variable reference.
    Var(String),
    /// Binary operation.
    Binary {
        /// Left operand.
        left: Box<Self>,
        /// Operator.
        op: BinaryOp,
        /// Right operand.
        right: Box<Self>,
    },
    /// Unary operation.
    Unary {
        /// Operator.
        op: UnaryOp,
        /// Operand.
        expr: Box<Self>,
    },
    /// Function call.
    Call {
        /// Function name.
        name: String,
        /// Arguments.
        args: Vec<Self>,
    },
    /// Method-style call on a postfix expression (e.g. `child.eval(coord)`).
    MethodCall {
        /// Receiver expression (the value the method is invoked on).
        receiver: Box<Self>,
        /// Method name.
        method: String,
        /// Arguments.
        args: Vec<Self>,
    },
    /// Constructor (vec2, vec3, etc.).
    Constructor {
        /// Type being constructed.
        ty: SkslType,
        /// Arguments.
        args: Vec<Self>,
    },
    /// Field access (e.g., v.x, v.rgb).
    Field {
        /// Base expression.
        expr: Box<Self>,
        /// Field name.
        field: String,
    },
    /// Array index.
    Index {
        /// Base expression.
        expr: Box<Self>,
        /// Index expression.
        index: Box<Self>,
    },
    /// Ternary conditional.
    Ternary {
        /// Condition.
        cond: Box<Self>,
        /// True branch.
        then_expr: Box<Self>,
        /// False branch.
        else_expr: Box<Self>,
    },
    /// Assignment.
    Assign {
        /// Target.
        target: Box<Self>,
        /// Value.
        value: Box<Self>,
    },
    /// Compound assignment (+=, -=, etc.).
    CompoundAssign {
        /// Target.
        target: Box<Self>,
        /// Operator.
        op: BinaryOp,
        /// Value.
        value: Box<Self>,
    },
    /// Post-increment/decrement.
    PostIncDec {
        /// Expression.
        expr: Box<Self>,
        /// Increment (true) or decrement (false).
        inc: bool,
    },
    /// Pre-increment/decrement.
    PreIncDec {
        /// Expression.
        expr: Box<Self>,
        /// Increment (true) or decrement (false).
        inc: bool,
    },
}

/// Binary operators.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BinaryOp {
    /// Addition.
    Add,
    /// Subtraction.
    Sub,
    /// Multiplication.
    Mul,
    /// Division.
    Div,
    /// Modulo.
    Mod,
    /// Equal.
    Eq,
    /// Not equal.
    NotEq,
    /// Less than.
    Lt,
    /// Less than or equal.
    LtEq,
    /// Greater than.
    Gt,
    /// Greater than or equal.
    GtEq,
    /// Logical and.
    And,
    /// Logical or.
    Or,
    /// Bitwise and.
    BitAnd,
    /// Bitwise or.
    BitOr,
    /// Bitwise xor.
    BitXor,
    /// Left shift.
    Shl,
    /// Right shift.
    Shr,
}

impl BinaryOp {
    /// Get the GLSL operator string.
    #[must_use]
    pub const fn glsl_str(&self) -> &'static str {
        match self {
            Self::Add => "+",
            Self::Sub => "-",
            Self::Mul => "*",
            Self::Div => "/",
            Self::Mod => "%",
            Self::Eq => "==",
            Self::NotEq => "!=",
            Self::Lt => "<",
            Self::LtEq => "<=",
            Self::Gt => ">",
            Self::GtEq => ">=",
            Self::And => "&&",
            Self::Or => "||",
            Self::BitAnd => "&",
            Self::BitOr => "|",
            Self::BitXor => "^",
            Self::Shl => "<<",
            Self::Shr => ">>",
        }
    }
}

/// Unary operators.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UnaryOp {
    /// Negation.
    Neg,
    /// Logical not.
    Not,
    /// Bitwise not.
    BitNot,
}

impl UnaryOp {
    /// Get the GLSL operator string.
    #[must_use]
    pub const fn glsl_str(&self) -> &'static str {
        match self {
            Self::Neg => "-",
            Self::Not => "!",
            Self::BitNot => "~",
        }
    }
}

/// AST statement.
#[derive(Debug, Clone)]
pub enum Stmt {
    /// Expression statement.
    Expr(Expr),
    /// Variable declaration.
    VarDecl {
        /// Variable type.
        ty: SkslType,
        /// Variable name.
        name: String,
        /// Initial value.
        init: Option<Expr>,
        /// Declared `const`: initialized once, never assigned.
        is_const: bool,
    },
    /// Several variables declared by one statement
    /// (`float a = 1.0, b = 2.0;`). Every element is a [`Stmt::VarDecl`] of
    /// the same type. Unlike a [`Stmt::Block`] it opens no scope: the
    /// variables belong to the enclosing one.
    Decls(Vec<Self>),
    /// Block of statements.
    Block(Vec<Self>),
    /// If statement.
    If {
        /// Condition.
        cond: Expr,
        /// Then branch.
        then_branch: Box<Self>,
        /// Else branch.
        else_branch: Option<Box<Self>>,
    },
    /// For loop.
    For {
        /// Initialization.
        init: Option<Box<Self>>,
        /// Condition.
        cond: Option<Expr>,
        /// Update.
        update: Option<Expr>,
        /// Body.
        body: Box<Self>,
    },
    /// While loop.
    While {
        /// Condition.
        cond: Expr,
        /// Body.
        body: Box<Self>,
    },
    /// Do-while loop.
    DoWhile {
        /// Body.
        body: Box<Self>,
        /// Condition.
        cond: Expr,
    },
    /// Return statement.
    Return(Option<Expr>),
    /// Break statement.
    Break,
    /// Continue statement.
    Continue,
    /// Discard statement.
    Discard,
}

/// Function parameter.
#[derive(Debug, Clone)]
pub struct FnParam {
    /// Parameter type.
    pub ty: SkslType,
    /// Parameter name.
    pub name: String,
    /// Parameter qualifier.
    pub qualifier: ParamQualifier,
}

/// Parameter qualifier.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ParamQualifier {
    /// No qualifier (in).
    None,
    /// Input only.
    In,
    /// Output only.
    Out,
    /// Input and output.
    InOut,
}

/// Function declaration.
#[derive(Debug, Clone)]
pub struct FnDecl {
    /// Function name.
    pub name: String,
    /// Return type.
    pub return_type: SkslType,
    /// Parameters.
    pub params: Vec<FnParam>,
    /// Function body.
    pub body: Stmt,
}

/// Uniform declaration.
#[derive(Debug, Clone)]
pub struct UniformDecl {
    /// Uniform type.
    pub ty: SkslType,
    /// Uniform name.
    pub name: String,
    /// Array size (if array).
    pub array_size: Option<usize>,
}

/// Struct field.
#[derive(Debug, Clone)]
pub struct StructField {
    /// Field type.
    pub ty: SkslType,
    /// Field name.
    pub name: String,
}

/// Struct declaration.
#[derive(Debug, Clone)]
pub struct StructDecl {
    /// Struct name.
    pub name: String,
    /// Fields.
    pub fields: Vec<StructField>,
}

/// A top-level constant (`const float PI = 3.14159;`).
#[derive(Debug, Clone)]
pub struct GlobalDecl {
    /// Declared type.
    pub ty: SkslType,
    /// Constant name.
    pub name: String,
    /// Initializer: a constant expression (literals, operators,
    /// constructors, built-in functions and earlier constants).
    pub init: Expr,
}

/// `SkSL` program (complete parsed shader).
#[derive(Debug, Clone, Default)]
pub struct SkslProgram {
    /// Struct declarations.
    pub structs: Vec<StructDecl>,
    /// Uniform declarations.
    pub uniforms: Vec<UniformDecl>,
    /// Function declarations.
    pub functions: Vec<FnDecl>,
    /// Child shader declarations.
    pub children: Vec<UniformDecl>,
    /// Top-level constants, in declaration order.
    pub globals: Vec<GlobalDecl>,
}

/// `SkSL` parser.
pub struct Parser<'a> {
    lexer: Lexer<'a>,
    current: Token,
    peeked: Option<Token>,
    /// Current recursion depth of the parser, charged by [`Parser::enter`].
    depth: usize,
    /// Height of the subtree produced by the most recent statement or
    /// expression parse (see [`Parser::node`]). After
    /// [`Parser::parse_call_args`] it is the height of the tallest argument.
    last_height: usize,
}

/// Maximum recursion depth of the parser itself.
///
/// Exactly these constructs recurse in the parser and count as one level
/// each:
///
/// - every statement, *except* the braced block that is the body of an
///   `if`, `else`, `for`, `while` or `do` (the block is parsed as part of
///   that statement, so `if (c) { ... }` nested `n` deep costs `n` levels,
///   not `2 * n`), and *except* the `if` of an `else if` (a chain of
///   `else if` arms is parsed in a loop and costs no levels however long
///   it is). A braced block in any other position — a bare `{ ... }`
///   statement — is a statement like any other and counts;
/// - every nested expression context: a parenthesised sub-expression, a
///   call or constructor argument, an index, the right-hand side of an
///   assignment, a ternary arm.
///
/// This keeps hostile source (thousands of `(` or `{`) from overflowing the
/// stack while parsing. Operator, prefix and postfix chains and `else if`
/// chains are parsed iteratively and are bounded by [`MAX_AST_HEIGHT`]
/// instead: each link or arm still makes the tree one level taller.
///
/// The value is derived from stack usage measured in unoptimised builds
/// (`opt-level = 0`), where frames are largest: one level of expression
/// nesting costs about 13 KiB of parser stack there (the chain
/// assignment -> ternary -> binary -> unary -> postfix -> primary) and one
/// level of statement nesting at most about 11 KiB (statement -> `if` ->
/// body block; loops are cheaper), so the deepest accepted nesting needs
/// roughly 420 KiB — under half of a 1 MiB stack, the smallest default
/// among supported platforms. Optimised builds use a small fraction of
/// that.
pub const MAX_NESTING_DEPTH: usize = 32;

/// Maximum height of a function body's syntax tree (statements and
/// expressions together, counted in nodes from the body block down to the
/// deepest leaf).
///
/// The validator, the interpreter, the code generators and the tree's own
/// drop glue all recurse once per level of the tree, so this is the bound
/// that keeps them off the end of the stack. It is enforced bottom-up while
/// parsing: a chain such as `a + b + c + ...` or `v.x.x.x...` is built in a
/// loop, without parser recursion, yet every link makes the tree one level
/// taller — and chains at different precedence levels stack on top of each
/// other — so recursion depth alone does not bound it.
///
/// The value is derived from stack usage measured in unoptimised builds
/// (`opt-level = 0`), where the frames are largest: the most expensive
/// per-level consumer, the validator, needs about 3.3 KiB of stack per
/// expression level and about 4.2 KiB per arm of an `else if` chain (the
/// tallest statement tree the parser produces), so a tree of this height
/// costs at most roughly 415 KiB — under half of a 1 MiB stack (the
/// smallest default among supported platforms). The interpreter, which can
/// stack several function bodies on top of each other, is bounded
/// separately by its evaluation-depth limit.
pub const MAX_AST_HEIGHT: usize = 96;

/// A prefix operator awaiting its operand in [`Parser::parse_unary`].
enum PrefixOp {
    /// `-`, `!` or `~`.
    Unary(UnaryOp),
    /// `++` (`true`) or `--`.
    IncDec(bool),
}

/// The error for a tree taller than [`MAX_AST_HEIGHT`].
fn too_deep() -> String {
    format!(
        "Nesting too deep: expression or statement tree exceeds the limit of \
         {MAX_AST_HEIGHT} levels"
    )
}

/// The binary operator a token denotes, with its precedence (a larger
/// number binds tighter), or `None` if the token is not a binary operator.
const fn binary_operator(token: &Token) -> Option<(BinaryOp, u8)> {
    Some(match token {
        Token::OrOr => (BinaryOp::Or, 1),
        Token::AndAnd => (BinaryOp::And, 2),
        Token::Or => (BinaryOp::BitOr, 3),
        Token::Caret => (BinaryOp::BitXor, 4),
        Token::And => (BinaryOp::BitAnd, 5),
        Token::EqEq => (BinaryOp::Eq, 6),
        Token::NotEq => (BinaryOp::NotEq, 6),
        Token::Lt => (BinaryOp::Lt, 7),
        Token::LtEq => (BinaryOp::LtEq, 7),
        Token::Gt => (BinaryOp::Gt, 7),
        Token::GtEq => (BinaryOp::GtEq, 7),
        Token::LtLt => (BinaryOp::Shl, 8),
        Token::GtGt => (BinaryOp::Shr, 8),
        Token::Plus => (BinaryOp::Add, 9),
        Token::Minus => (BinaryOp::Sub, 9),
        Token::Star => (BinaryOp::Mul, 10),
        Token::Slash => (BinaryOp::Div, 10),
        Token::Percent => (BinaryOp::Mod, 10),
        _ => return None,
    })
}

impl<'a> Parser<'a> {
    /// Create a new parser.
    #[must_use]
    pub fn new(source: &'a str) -> Self {
        let mut lexer = Lexer::new(source);
        let current = lexer.next_token();
        Self {
            lexer,
            current,
            peeked: None,
            depth: 0,
            last_height: 0,
        }
    }

    /// Charge one nesting level, failing once the budget is exhausted.
    fn enter(&mut self) -> Result<(), String> {
        if self.depth >= MAX_NESTING_DEPTH {
            return Err(format!(
                "Nesting too deep: exceeds the limit of {MAX_NESTING_DEPTH} levels"
            ));
        }
        self.depth += 1;
        Ok(())
    }

    /// Record that a node was just built whose tallest child subtree has
    /// height `tallest_child` (0 for a leaf), failing if the node would make
    /// the tree taller than [`MAX_AST_HEIGHT`]. On success
    /// `self.last_height` is the height of the new node.
    fn node(&mut self, tallest_child: usize) -> Result<(), String> {
        let height = tallest_child.saturating_add(1);
        if height > MAX_AST_HEIGHT {
            return Err(too_deep());
        }
        self.last_height = height;
        Ok(())
    }

    /// Parse a complete `SkSL` program.
    ///
    /// # Errors
    ///
    /// Returns a descriptive error string if the token stream does not form
    /// a well-formed `SkSL` program (unexpected token, unterminated
    /// construct, etc.).
    pub fn parse_program(&mut self) -> Result<SkslProgram, String> {
        let mut program = SkslProgram::default();
        self.depth = 0;

        while !self.check(&Token::Eof) {
            // Skip layout qualifiers at the top level
            self.skip_layout_qualifier();

            if self.check(&Token::Struct) {
                program.structs.push(self.parse_struct()?);
            } else if self.check(&Token::Uniform) {
                let uniform = self.parse_uniform()?;
                if program.uniforms.iter().any(|u| u.name == uniform.name)
                    || program.globals.iter().any(|g| g.name == uniform.name)
                {
                    return Err(format!("Duplicate uniform '{}'", uniform.name));
                }
                program.uniforms.push(uniform);
            } else if self.check(&Token::Const) {
                self.parse_global_constants(&mut program)?;
            } else if self.is_type_token() {
                // Function declaration. Overloads are not supported, so a
                // repeated name is an error rather than a silent override.
                let function = self.parse_function()?;
                if program.functions.iter().any(|f| f.name == function.name) {
                    return Err(format!("Duplicate function '{}'", function.name));
                }
                program.functions.push(function);
            } else {
                return Err(format!("Unexpected token: {:?}", self.current));
            }
        }

        Ok(program)
    }

    /// Parse `const <type> <name> = <expr> [, <name> = <expr>]... ;` at the
    /// top level and append the constants to `program.globals`.
    fn parse_global_constants(&mut self, program: &mut SkslProgram) -> Result<(), String> {
        self.expect(&Token::Const)?;
        let ty = self.parse_type()?;
        loop {
            let name = match self.advance() {
                Token::Ident(name) => name,
                t => return Err(format!("Expected constant name, got {t:?}")),
            };
            if program.globals.iter().any(|g| g.name == name)
                || program.uniforms.iter().any(|u| u.name == name)
            {
                return Err(format!("Duplicate declaration of '{name}'"));
            }
            if !self.check(&Token::Eq) {
                return Err(format!("Constant '{name}' needs an initializer"));
            }
            self.advance();
            let init = self.parse_expression()?;
            program.globals.push(GlobalDecl {
                ty: ty.clone(),
                name,
                init,
            });
            if !self.check(&Token::Comma) {
                break;
            }
            self.advance();
        }
        self.expect(&Token::Semi)?;
        Ok(())
    }

    fn skip_layout_qualifier(&mut self) {
        if matches!(self.current, Token::Layout) {
            self.advance(); // consume 'layout'
            // Consume `(`
            if matches!(self.current, Token::LParen) {
                self.advance();
                // Skip tokens until matching `)`
                let mut depth = 1;
                while depth > 0 {
                    match self.advance() {
                        Token::LParen => depth += 1,
                        Token::RParen => depth -= 1,
                        Token::Eof => break,
                        _ => {}
                    }
                }
            }
        }
    }

    fn advance(&mut self) -> Token {
        std::mem::replace(
            &mut self.current,
            self.peeked
                .take()
                .unwrap_or_else(|| self.lexer.next_token()),
        )
    }

    fn check(&self, expected: &Token) -> bool {
        std::mem::discriminant(&self.current) == std::mem::discriminant(expected)
    }

    fn expect(&mut self, expected: &Token) -> Result<Token, String> {
        if self.check(expected) {
            Ok(self.advance())
        } else {
            Err(format!("Expected {:?}, got {:?}", expected, self.current))
        }
    }

    const fn is_type_token(&self) -> bool {
        matches!(
            self.current,
            Token::Void
                | Token::Bool
                | Token::Int
                | Token::Float
                | Token::Half
                | Token::Vec2
                | Token::Vec3
                | Token::Vec4
                | Token::Half2
                | Token::Half3
                | Token::Half4
                | Token::Mat2
                | Token::Mat3
                | Token::Mat4
                | Token::Sampler2D
                | Token::Shader
                | Token::ColorFilter
                | Token::Blender
        )
    }

    fn parse_type(&mut self) -> Result<SkslType, String> {
        let ty = match &self.current {
            Token::Void => SkslType::Void,
            Token::Bool => SkslType::Bool,
            Token::Int => SkslType::Int,
            Token::Float => SkslType::Float,
            Token::Half => SkslType::Half,
            Token::Vec2 => SkslType::Vec2,
            Token::Vec3 => SkslType::Vec3,
            Token::Vec4 => SkslType::Vec4,
            Token::Half2 => SkslType::Half2,
            Token::Half3 => SkslType::Half3,
            Token::Half4 => SkslType::Half4,
            Token::Mat2 => SkslType::Mat2,
            Token::Mat3 => SkslType::Mat3,
            Token::Mat4 => SkslType::Mat4,
            Token::Sampler2D => SkslType::Sampler2D,
            Token::Shader => SkslType::Shader,
            Token::ColorFilter => SkslType::ColorFilter,
            Token::Blender => SkslType::Blender,
            Token::Ident(name) => SkslType::Struct(name.clone()),
            _ => return Err(format!("Expected type, got {:?}", self.current)),
        };
        self.advance();
        Ok(ty)
    }

    fn parse_struct(&mut self) -> Result<StructDecl, String> {
        self.expect(&Token::Struct)?;
        let name = match self.advance() {
            Token::Ident(name) => name,
            t => return Err(format!("Expected struct name, got {t:?}")),
        };
        self.expect(&Token::LBrace)?;

        let mut fields = Vec::new();
        while !self.check(&Token::RBrace) {
            let ty = self.parse_type()?;
            let field_name = match self.advance() {
                Token::Ident(name) => name,
                t => return Err(format!("Expected field name, got {t:?}")),
            };
            self.expect(&Token::Semi)?;
            fields.push(StructField {
                ty,
                name: field_name,
            });
        }

        self.expect(&Token::RBrace)?;
        self.expect(&Token::Semi)?;

        Ok(StructDecl { name, fields })
    }

    fn parse_uniform(&mut self) -> Result<UniformDecl, String> {
        self.expect(&Token::Uniform)?;
        let ty = self.parse_type()?;
        let name = match self.advance() {
            Token::Ident(name) => name,
            t => return Err(format!("Expected uniform name, got {t:?}")),
        };

        let array_size = if self.check(&Token::LBracket) {
            self.advance();
            let size = match self.advance() {
                Token::IntLit(n) => usize::try_from(n)
                    .map_err(|_| format!("Array size must be non-negative, got {n}"))?,
                t => return Err(format!("Expected array size, got {t:?}")),
            };
            self.expect(&Token::RBracket)?;
            Some(size)
        } else {
            None
        };

        self.expect(&Token::Semi)?;

        Ok(UniformDecl {
            ty,
            name,
            array_size,
        })
    }

    fn parse_function(&mut self) -> Result<FnDecl, String> {
        let return_type = self.parse_type()?;
        let name = match self.advance() {
            Token::Ident(name) => name,
            t => return Err(format!("Expected function name, got {t:?}")),
        };

        self.expect(&Token::LParen)?;

        let mut params = Vec::new();
        while !self.check(&Token::RParen) {
            // Skip layout qualifier before parameter
            self.skip_layout_qualifier();

            let qualifier = if self.check(&Token::In) {
                self.advance();
                ParamQualifier::In
            } else if self.check(&Token::Out) {
                self.advance();
                ParamQualifier::Out
            } else if self.check(&Token::InOut) {
                self.advance();
                ParamQualifier::InOut
            } else {
                ParamQualifier::None
            };

            let ty = self.parse_type()?;
            let param_name = match self.advance() {
                Token::Ident(name) => name,
                t => return Err(format!("Expected parameter name, got {t:?}")),
            };

            params.push(FnParam {
                ty,
                name: param_name,
                qualifier,
            });

            if !self.check(&Token::RParen) {
                self.expect(&Token::Comma)?;
            }
        }

        self.expect(&Token::RParen)?;
        let body = self.parse_block()?;

        Ok(FnDecl {
            name,
            return_type,
            params,
            body,
        })
    }

    fn parse_block(&mut self) -> Result<Stmt, String> {
        self.expect(&Token::LBrace)?;
        let mut stmts = Vec::new();
        let mut tallest = 0;

        while !self.check(&Token::RBrace) {
            stmts.push(self.parse_statement()?);
            tallest = tallest.max(self.last_height);
        }

        self.expect(&Token::RBrace)?;
        self.node(tallest)?;
        Ok(Stmt::Block(stmts))
    }

    fn parse_statement(&mut self) -> Result<Stmt, String> {
        self.enter()?;
        let stmt = self.parse_statement_inner()?;
        self.depth -= 1;
        Ok(stmt)
    }

    fn parse_statement_inner(&mut self) -> Result<Stmt, String> {
        if self.check(&Token::LBrace) {
            return self.parse_block();
        }

        if self.check(&Token::If) {
            return self.parse_if();
        }

        if self.check(&Token::For) {
            return self.parse_for();
        }

        if self.check(&Token::While) {
            return self.parse_while();
        }

        if self.check(&Token::Do) {
            return self.parse_do_while();
        }

        if self.check(&Token::Return) {
            self.advance();
            let mut tallest = 0;
            let expr = if self.check(&Token::Semi) {
                None
            } else {
                let expr = self.parse_expression()?;
                tallest = self.last_height;
                Some(expr)
            };
            self.expect(&Token::Semi)?;
            self.node(tallest)?;
            return Ok(Stmt::Return(expr));
        }

        if self.check(&Token::Break) {
            self.advance();
            self.expect(&Token::Semi)?;
            self.node(0)?;
            return Ok(Stmt::Break);
        }

        if self.check(&Token::Continue) {
            self.advance();
            self.expect(&Token::Semi)?;
            self.node(0)?;
            return Ok(Stmt::Continue);
        }

        if self.check(&Token::Discard) {
            self.advance();
            self.expect(&Token::Semi)?;
            self.node(0)?;
            return Ok(Stmt::Discard);
        }

        // Check for variable declaration
        if self.is_type_token() || self.check(&Token::Const) {
            let is_const = if self.check(&Token::Const) {
                self.advance();
                true
            } else {
                false
            };

            let ty = self.parse_type()?;
            // One statement may declare several variables of this type.
            let mut decls = Vec::new();
            let mut tallest_decl = 0;
            loop {
                let name = match self.advance() {
                    Token::Ident(name) => name,
                    t => return Err(format!("Expected variable name, got {t:?}")),
                };

                let mut tallest = 0;
                let init = if self.check(&Token::Eq) {
                    self.advance();
                    let init = self.parse_expression()?;
                    tallest = self.last_height;
                    Some(init)
                } else {
                    None
                };
                self.node(tallest)?;
                tallest_decl = tallest_decl.max(self.last_height);
                decls.push(Stmt::VarDecl {
                    ty: ty.clone(),
                    name,
                    init,
                    is_const,
                });
                if !self.check(&Token::Comma) {
                    break;
                }
                self.advance();
            }

            self.expect(&Token::Semi)?;
            if decls.len() == 1
                && let Some(decl) = decls.pop()
            {
                return Ok(decl);
            }
            // The group is one more level above its declarations.
            self.node(tallest_decl)?;
            return Ok(Stmt::Decls(decls));
        }

        // Expression statement
        let expr = self.parse_expression()?;
        self.expect(&Token::Semi)?;
        self.node(self.last_height)?;
        Ok(Stmt::Expr(expr))
    }

    /// Parse the body of an `if`, `else` or loop: a braced block or a
    /// single statement.
    ///
    /// A braced body is parsed as part of the statement it belongs to and
    /// is not charged a nesting level of its own (the statements inside it
    /// are), so ordinary block nesting costs one level per `if`/loop. A
    /// body that is any other statement is charged as usual, which keeps
    /// every recursion cycle of the parser bounded by
    /// [`MAX_NESTING_DEPTH`].
    fn parse_body(&mut self) -> Result<Stmt, String> {
        if self.check(&Token::LBrace) {
            self.parse_block()
        } else {
            self.parse_statement()
        }
    }

    /// Parse an `if` statement together with its whole `else if` chain.
    ///
    /// The arms of the chain are collected in a loop — no parser recursion
    /// and no nesting level per arm — and then folded, last arm first, into
    /// the nested `Stmt::If` tree (`if a {..} else if b {..}` is an `If`
    /// whose `else` branch is an `If`). Each arm therefore still makes the
    /// tree one level taller and is checked against [`MAX_AST_HEIGHT`],
    /// which is what bounds every recursive walk over the result.
    fn parse_if(&mut self) -> Result<Stmt, String> {
        // (condition, then-branch, height of the taller of the two)
        let mut arms: Vec<(Expr, Stmt, usize)> = Vec::new();
        // The final plain `else` branch and its height, if any.
        let mut tail: Option<(Stmt, usize)> = None;

        loop {
            // A chain this long cannot fit the height limit; fail before
            // buffering an unbounded number of arms.
            if arms.len() >= MAX_AST_HEIGHT {
                return Err(too_deep());
            }
            self.expect(&Token::If)?;
            self.expect(&Token::LParen)?;
            let cond = self.parse_expression()?;
            let cond_height = self.last_height;
            self.expect(&Token::RParen)?;
            let then_branch = self.parse_body()?;
            arms.push((cond, then_branch, cond_height.max(self.last_height)));

            if !self.check(&Token::Else) {
                break;
            }
            self.advance();
            if self.check(&Token::If) {
                continue;
            }
            let else_branch = self.parse_body()?;
            tail = Some((else_branch, self.last_height));
            break;
        }

        while let Some((cond, then_branch, mut tallest)) = arms.pop() {
            let else_branch = match tail.take() {
                Some((stmt, height)) => {
                    tallest = tallest.max(height);
                    Some(Box::new(stmt))
                }
                None => None,
            };
            self.node(tallest)?;
            tail = Some((
                Stmt::If {
                    cond,
                    then_branch: Box::new(then_branch),
                    else_branch,
                },
                self.last_height,
            ));
        }

        tail.map(|(stmt, _)| stmt)
            .ok_or_else(|| "Malformed if statement".to_string())
    }

    fn parse_for(&mut self) -> Result<Stmt, String> {
        self.expect(&Token::For)?;
        self.expect(&Token::LParen)?;

        let mut tallest = 0;
        let init = if self.check(&Token::Semi) {
            self.advance();
            None
        } else {
            let init = Box::new(self.parse_statement()?);
            tallest = tallest.max(self.last_height);
            Some(init)
        };

        let cond = if self.check(&Token::Semi) {
            None
        } else {
            let cond = self.parse_expression()?;
            tallest = tallest.max(self.last_height);
            Some(cond)
        };
        self.expect(&Token::Semi)?;

        let update = if self.check(&Token::RParen) {
            None
        } else {
            let update = self.parse_expression()?;
            tallest = tallest.max(self.last_height);
            Some(update)
        };
        self.expect(&Token::RParen)?;

        let body = Box::new(self.parse_body()?);
        tallest = tallest.max(self.last_height);

        self.node(tallest)?;
        Ok(Stmt::For {
            init,
            cond,
            update,
            body,
        })
    }

    fn parse_while(&mut self) -> Result<Stmt, String> {
        self.expect(&Token::While)?;
        self.expect(&Token::LParen)?;
        let cond = self.parse_expression()?;
        let cond_height = self.last_height;
        self.expect(&Token::RParen)?;
        let body = Box::new(self.parse_body()?);

        self.node(cond_height.max(self.last_height))?;
        Ok(Stmt::While { cond, body })
    }

    fn parse_do_while(&mut self) -> Result<Stmt, String> {
        self.expect(&Token::Do)?;
        let body = Box::new(self.parse_body()?);
        let body_height = self.last_height;
        self.expect(&Token::While)?;
        self.expect(&Token::LParen)?;
        let cond = self.parse_expression()?;
        self.expect(&Token::RParen)?;
        self.expect(&Token::Semi)?;

        self.node(body_height.max(self.last_height))?;
        Ok(Stmt::DoWhile { body, cond })
    }

    fn parse_expression(&mut self) -> Result<Expr, String> {
        self.parse_assignment()
    }

    fn parse_assignment(&mut self) -> Result<Expr, String> {
        self.enter()?;
        let expr = self.parse_assignment_inner()?;
        self.depth -= 1;
        Ok(expr)
    }

    fn parse_assignment_inner(&mut self) -> Result<Expr, String> {
        let expr = self.parse_ternary()?;
        let target_height = self.last_height;

        if self.check(&Token::Eq) {
            self.advance();
            let value = self.parse_assignment()?;
            self.node(target_height.max(self.last_height))?;
            return Ok(Expr::Assign {
                target: Box::new(expr),
                value: Box::new(value),
            });
        }

        if self.check(&Token::PlusEq)
            || self.check(&Token::MinusEq)
            || self.check(&Token::StarEq)
            || self.check(&Token::SlashEq)
        {
            let op = match self.advance() {
                Token::PlusEq => BinaryOp::Add,
                Token::MinusEq => BinaryOp::Sub,
                Token::StarEq => BinaryOp::Mul,
                Token::SlashEq => BinaryOp::Div,
                _ => unreachable!(),
            };
            let value = self.parse_assignment()?;
            self.node(target_height.max(self.last_height))?;
            return Ok(Expr::CompoundAssign {
                target: Box::new(expr),
                op,
                value: Box::new(value),
            });
        }

        Ok(expr)
    }

    fn parse_ternary(&mut self) -> Result<Expr, String> {
        let cond = self.parse_binary()?;

        if self.check(&Token::Question) {
            let mut tallest = self.last_height;
            self.advance();
            let then_expr = self.parse_expression()?;
            tallest = tallest.max(self.last_height);
            self.expect(&Token::Colon)?;
            self.enter()?;
            let else_expr = self.parse_ternary()?;
            self.depth -= 1;
            self.node(tallest.max(self.last_height))?;
            return Ok(Expr::Ternary {
                cond: Box::new(cond),
                then_expr: Box::new(then_expr),
                else_expr: Box::new(else_expr),
            });
        }

        Ok(cond)
    }

    /// Parse a chain of binary operators with precedence climbing.
    ///
    /// All binary operators are left-associative. GLSL precedence, loosest
    /// first: `||`, `&&`, `|`, `^`, `&`, equality, relational, shifts,
    /// additive, multiplicative (see [`binary_operator`]).
    ///
    /// This is a loop with explicit operand and operator stacks rather than
    /// one recursive function per precedence level: a parenthesised operand
    /// re-enters the parser only once per nesting level instead of once per
    /// precedence level, which keeps the parser's stack use per nesting
    /// level small. Every operator still makes the resulting tree one level
    /// taller than its taller operand, so each new node is checked against
    /// [`MAX_AST_HEIGHT`] (in [`Self::reduce_binary`]).
    fn parse_binary(&mut self) -> Result<Expr, String> {
        let first = self.parse_unary()?;
        let mut operands: Vec<(Expr, usize)> = vec![(first, self.last_height)];
        let mut operators: Vec<(BinaryOp, u8)> = Vec::new();

        while let Some((op, precedence)) = binary_operator(&self.current) {
            // Left associativity: everything on the stack that binds at
            // least as tightly is complete and becomes the left operand.
            while operators.last().is_some_and(|&(_, top)| top >= precedence) {
                self.reduce_binary(&mut operands, &mut operators)?;
            }
            self.advance();
            operators.push((op, precedence));
            let operand = self.parse_unary()?;
            operands.push((operand, self.last_height));
        }
        while !operators.is_empty() {
            self.reduce_binary(&mut operands, &mut operators)?;
        }

        let (expr, height) = operands
            .pop()
            .ok_or_else(|| "Malformed expression".to_string())?;
        self.last_height = height;
        Ok(expr)
    }

    /// Combine the two topmost operands with the topmost operator.
    fn reduce_binary(
        &mut self,
        operands: &mut Vec<(Expr, usize)>,
        operators: &mut Vec<(BinaryOp, u8)>,
    ) -> Result<(), String> {
        let (Some((op, _)), Some((right, right_height)), Some((left, left_height))) =
            (operators.pop(), operands.pop(), operands.pop())
        else {
            return Err("Malformed expression".to_string());
        };
        self.node(left_height.max(right_height))?;
        operands.push((
            Expr::Binary {
                left: Box::new(left),
                op,
                right: Box::new(right),
            },
            self.last_height,
        ));
        Ok(())
    }

    /// Parse prefix operators and their operand.
    ///
    /// The prefix operators are collected in a loop and applied innermost
    /// first, so a long run of them costs tree height (checked against
    /// [`MAX_AST_HEIGHT`]) but no parser recursion.
    fn parse_unary(&mut self) -> Result<Expr, String> {
        let mut prefixes: Vec<PrefixOp> = Vec::new();
        loop {
            let prefix = match self.current {
                Token::Minus => PrefixOp::Unary(UnaryOp::Neg),
                Token::Bang => PrefixOp::Unary(UnaryOp::Not),
                Token::Tilde => PrefixOp::Unary(UnaryOp::BitNot),
                Token::PlusPlus => PrefixOp::IncDec(true),
                Token::MinusMinus => PrefixOp::IncDec(false),
                _ => break,
            };
            // Each prefix is one tree level above an operand of height at
            // least 1; fail before buffering an unbounded run of them.
            if prefixes.len() + 1 >= MAX_AST_HEIGHT {
                return Err(too_deep());
            }
            self.advance();
            prefixes.push(prefix);
        }

        let mut expr = self.parse_postfix()?;
        while let Some(prefix) = prefixes.pop() {
            self.node(self.last_height)?;
            expr = match prefix {
                PrefixOp::Unary(op) => Expr::Unary {
                    op,
                    expr: Box::new(expr),
                },
                PrefixOp::IncDec(inc) => Expr::PreIncDec {
                    expr: Box::new(expr),
                    inc,
                },
            };
        }
        Ok(expr)
    }

    /// Parse a parenthesized, comma-separated argument list. The opening
    /// `(` must already be consumed. Leaves the height of the tallest
    /// argument (0 if there are none) in `self.last_height`.
    fn parse_call_args(&mut self) -> Result<Vec<Expr>, String> {
        let mut args = Vec::new();
        let mut tallest = 0;
        while !self.check(&Token::RParen) {
            args.push(self.parse_expression()?);
            tallest = tallest.max(self.last_height);
            if !self.check(&Token::RParen) {
                self.expect(&Token::Comma)?;
            }
        }
        self.expect(&Token::RParen)?;
        self.last_height = tallest;
        Ok(args)
    }

    fn parse_postfix(&mut self) -> Result<Expr, String> {
        let mut expr = self.parse_primary()?;
        // Height of `expr`. Each postfix link is built in this loop, without
        // recursion, and makes the tree one level taller.
        let mut height = self.last_height;

        loop {
            if self.check(&Token::Dot) {
                self.advance();
                let field = match self.advance() {
                    Token::Ident(name) => name,
                    t => return Err(format!("Expected field name, got {t:?}")),
                };
                self.node(height)?;
                expr = Expr::Field {
                    expr: Box::new(expr),
                    field,
                };
            } else if self.check(&Token::LBracket) {
                self.advance();
                let index = self.parse_expression()?;
                self.expect(&Token::RBracket)?;
                self.node(height.max(self.last_height))?;
                expr = Expr::Index {
                    expr: Box::new(expr),
                    index: Box::new(index),
                };
            } else if self.check(&Token::LParen) {
                // Function call (`f(...)`) or method-style call on an
                // arbitrary postfix expression (`child.eval(coord)`).
                match expr {
                    Expr::Var(name) => {
                        self.advance();
                        let args = self.parse_call_args()?;
                        self.node(self.last_height)?;
                        expr = Expr::Call { name, args };
                    }
                    Expr::Field {
                        expr: receiver,
                        field,
                    } => {
                        self.advance();
                        let args = self.parse_call_args()?;
                        // The `Field` node is replaced by the call, whose
                        // children are the receiver and the arguments.
                        let receiver_height = height.saturating_sub(1);
                        self.node(receiver_height.max(self.last_height))?;
                        expr = Expr::MethodCall {
                            receiver,
                            method: field,
                            args,
                        };
                    }
                    other => {
                        expr = other;
                        break;
                    }
                }
            } else if self.check(&Token::PlusPlus) {
                self.advance();
                self.node(height)?;
                expr = Expr::PostIncDec {
                    expr: Box::new(expr),
                    inc: true,
                };
            } else if self.check(&Token::MinusMinus) {
                self.advance();
                self.node(height)?;
                expr = Expr::PostIncDec {
                    expr: Box::new(expr),
                    inc: false,
                };
            } else {
                break;
            }
            height = self.last_height;
        }

        self.last_height = height;
        Ok(expr)
    }

    fn parse_primary(&mut self) -> Result<Expr, String> {
        match &self.current {
            Token::IntLit(n) => {
                let n = *n;
                self.advance();
                self.node(0)?;
                Ok(Expr::IntLit(n))
            }
            Token::FloatLit(n) => {
                let n = *n;
                self.advance();
                self.node(0)?;
                Ok(Expr::FloatLit(n))
            }
            Token::BoolLit(b) => {
                let b = *b;
                self.advance();
                self.node(0)?;
                Ok(Expr::BoolLit(b))
            }
            Token::Ident(name) => {
                let name = name.clone();
                self.advance();
                self.node(0)?;
                Ok(Expr::Var(name))
            }
            Token::LParen => {
                self.advance();
                let expr = self.parse_expression()?;
                self.expect(&Token::RParen)?;
                Ok(expr)
            }
            // Type constructors
            Token::Vec2
            | Token::Vec3
            | Token::Vec4
            | Token::Half
            | Token::Half2
            | Token::Half3
            | Token::Half4
            | Token::Mat2
            | Token::Mat3
            | Token::Mat4
            | Token::Float
            | Token::Int
            | Token::Bool => {
                let ty = self.parse_type()?;
                self.expect(&Token::LParen)?;
                let args = self.parse_call_args()?;
                self.node(self.last_height)?;
                Ok(Expr::Constructor { ty, args })
            }
            _ => Err(format!(
                "Unexpected token in expression: {:?}",
                self.current
            )),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_strip_comments_is_linear() {
        // Each block comment used to rescan its whole output line to see
        // whether the line is a directive: quadratic on one long line.
        // 256 KiB (the runtime-effect source limit) of blanks and comments
        // took seconds; a linear pass takes about a millisecond.
        let src = format!("{}{}", " ".repeat(128 * 1024), "/**/".repeat(32 * 1024));
        let start = std::time::Instant::now();
        let out = strip_comments(&src);
        let elapsed = start.elapsed();
        assert_eq!(out.len(), 160 * 1024);
        assert!(out.bytes().all(|b| b == b' '));
        assert!(
            elapsed < std::time::Duration::from_millis(500),
            "{elapsed:?}"
        );
    }

    #[test]
    fn test_strip_comments_around_directives() {
        // A block comment's line breaks inside a directive are deferred to
        // the end of the directive's line, also after leading blanks, a
        // leading comment and an earlier comment on the line.
        assert_eq!(
            strip_comments("  #define A 1 /* x\ny */ + 2\nB"),
            "  #define A 1   + 2\n\nB"
        );
        assert_eq!(
            strip_comments("/* c */ #define A /* x\n */ 1\nB"),
            "  #define A   1\n\nB"
        );
        // A block comment before the `#` that spans lines ends that line:
        // the `#` then starts a directive on the next one. (Line breaks
        // still owed at the end of the input are dropped.)
        assert_eq!(strip_comments("x /*\n*/ #y /*\n*/ z"), "x  \n #y   z");
        // Not a directive: the comment's line breaks stay in place.
        assert_eq!(strip_comments("a /* \n */ # b"), "a  \n # b");
        assert_eq!(strip_comments("a # /* \n */ b"), "a #  \n b");
        // A line comment does not end the line; the next line is fresh.
        assert_eq!(
            strip_comments("x // c\n#define A /* \n */ 1"),
            "x \n#define A   1"
        );
        assert_eq!(
            strip_comments("#define A // c\n  y /* \n */ z"),
            "#define A \n  y  \n z"
        );
    }

    #[test]
    fn test_lexer_basic() {
        let mut lexer = Lexer::new("float x = 1.0;");
        assert!(matches!(lexer.next_token(), Token::Float));
        assert!(matches!(lexer.next_token(), Token::Ident(s) if s == "x"));
        assert!(matches!(lexer.next_token(), Token::Eq));
        assert!(matches!(lexer.next_token(), Token::FloatLit(n) if (n - 1.0).abs() < 0.01));
        assert!(matches!(lexer.next_token(), Token::Semi));
        assert!(matches!(lexer.next_token(), Token::Eof));
    }

    #[test]
    fn test_lexer_operators() {
        let mut lexer = Lexer::new("+ - * / == != <= >= && ||");
        assert!(matches!(lexer.next_token(), Token::Plus));
        assert!(matches!(lexer.next_token(), Token::Minus));
        assert!(matches!(lexer.next_token(), Token::Star));
        assert!(matches!(lexer.next_token(), Token::Slash));
        assert!(matches!(lexer.next_token(), Token::EqEq));
        assert!(matches!(lexer.next_token(), Token::NotEq));
        assert!(matches!(lexer.next_token(), Token::LtEq));
        assert!(matches!(lexer.next_token(), Token::GtEq));
        assert!(matches!(lexer.next_token(), Token::AndAnd));
        assert!(matches!(lexer.next_token(), Token::OrOr));
    }

    #[test]
    fn test_lexer_comments() {
        let mut lexer = Lexer::new("x // comment\ny /* block */ z");
        assert!(matches!(lexer.next_token(), Token::Ident(s) if s == "x"));
        assert!(matches!(lexer.next_token(), Token::Ident(s) if s == "y"));
        assert!(matches!(lexer.next_token(), Token::Ident(s) if s == "z"));
    }

    #[test]
    fn test_parser_simple_function() {
        let source = r"
            vec4 main(vec2 fragCoord) {
                return vec4(1.0, 0.0, 0.0, 1.0);
            }
        ";
        let mut parser = Parser::new(source);
        let program = parser.parse_program().unwrap();

        assert_eq!(program.functions.len(), 1);
        assert_eq!(program.functions[0].name, "main");
        assert_eq!(program.functions[0].return_type, SkslType::Vec4);
    }

    #[test]
    fn test_parser_uniforms() {
        let source = r"
            uniform float time;
            uniform vec2 resolution;
            vec4 main(vec2 coord) {
                return vec4(0.0);
            }
        ";
        let mut parser = Parser::new(source);
        let program = parser.parse_program().unwrap();

        assert_eq!(program.uniforms.len(), 2);
        assert_eq!(program.uniforms[0].name, "time");
        assert_eq!(program.uniforms[1].name, "resolution");
    }

    #[test]
    fn test_preprocess_define_substitution() {
        let src = "#define PI 3.14159\nfloat x = PI;";
        let out = preprocess(src);
        assert!(out.contains("3.14159"));
        assert!(!out.contains("#define"));
    }

    #[test]
    fn test_preprocess_ifdef_inclusion() {
        let src = "#define DEBUG\n#ifdef DEBUG\nfloat debug_value = 1.0;\n#endif\nfloat x = 0.0;";
        let out = preprocess(src);
        assert!(out.contains("debug_value"));
        assert!(out.contains("float x = 0.0"));
    }

    #[test]
    fn test_preprocess_ifdef_exclusion() {
        let src = "#ifdef UNDEFINED\nfloat hidden = 1.0;\n#endif\nfloat visible = 2.0;";
        let out = preprocess(src);
        assert!(!out.contains("hidden"));
        assert!(out.contains("visible"));
    }

    #[test]
    fn test_preprocess_ifndef_inclusion() {
        let src = "#ifndef NOT_DEFINED\nfloat x = 1.0;\n#endif";
        let out = preprocess(src);
        assert!(out.contains("float x = 1.0"));
    }

    #[test]
    fn test_preprocess_else_branch() {
        let src = "#ifdef UNDEFINED\nfloat a = 1.0;\n#else\nfloat b = 2.0;\n#endif";
        let out = preprocess(src);
        assert!(!out.contains("float a"));
        assert!(out.contains("float b = 2.0"));
    }

    #[test]
    fn test_preprocess_nested_ifdef() {
        let src = "#define OUTER\n#ifdef OUTER\n#define INNER\n#ifdef INNER\nfloat both = 1.0;\n#endif\n#endif";
        let out = preprocess(src);
        assert!(out.contains("both"));
    }

    #[test]
    fn test_parse_empty_program() {
        let mut parser = Parser::new("");
        let result = parser.parse_program();
        // Should parse as empty program or return clean error — not panic
        let _ = result;
    }

    #[test]
    fn test_parse_only_whitespace() {
        let mut parser = Parser::new("   \n\t  \n");
        let result = parser.parse_program();
        let _ = result;
    }

    #[test]
    fn test_parse_multiple_functions() {
        let src = "float square(float x) { return x * x; }\nhalf4 main(float2 p) { return half4(square(p.x), 0.0, 0.0, 1.0); }";
        let mut parser = Parser::new(src);
        let program = parser.parse_program();
        assert!(
            program.is_ok(),
            "multi-function program should parse: {:?}",
            program.err()
        );
    }

    #[test]
    fn test_parse_if_else() {
        let src = "half4 main(float2 p) { if (p.x > 0.0) { return half4(1.0, 0.0, 0.0, 1.0); } else { return half4(0.0, 1.0, 0.0, 1.0); } }";
        let mut parser = Parser::new(src);
        let program = parser.parse_program();
        assert!(
            program.is_ok(),
            "if/else program should parse: {:?}",
            program.err()
        );
    }

    #[test]
    fn test_parse_for_loop() {
        let src = "half4 main(float2 p) { float sum = 0.0; for (int i = 0; i < 4; i = i + 1) { sum = sum + 1.0; } return half4(sum, 0.0, 0.0, 1.0); }";
        let mut parser = Parser::new(src);
        let program = parser.parse_program();
        assert!(
            program.is_ok(),
            "for loop program should parse: {:?}",
            program.err()
        );
    }

    #[test]
    fn test_parse_compound_assign() {
        let src =
            "half4 main(float2 p) { float x = 1.0; x += 2.0; return half4(x, 0.0, 0.0, 1.0); }";
        let mut parser = Parser::new(src);
        let program = parser.parse_program();
        assert!(
            program.is_ok(),
            "compound assign should parse: {:?}",
            program.err()
        );
    }

    #[test]
    fn test_parse_ternary() {
        let src = "half4 main(float2 p) { float x = p.x > 0.0 ? 1.0 : 0.0; return half4(x, 0.0, 0.0, 1.0); }";
        let mut parser = Parser::new(src);
        let program = parser.parse_program();
        assert!(program.is_ok(), "ternary should parse: {:?}", program.err());
    }
    // --- Hostile-input regression tests ---

    fn parse_main(body: &str) -> Result<SkslProgram, String> {
        let src = format!("half4 main(float2 c) {{ {body} }}");
        Parser::new(&src).parse_program()
    }

    #[test]
    fn lexer_rejects_out_of_range_int_literal() {
        // Used to lex as IntLit(0).
        assert!(matches!(
            Lexer::new("3000000000").next_token(),
            Token::Unknown(_)
        ));
        assert!(parse_main("int x = 3000000000; return half4(0.0);").is_err());
        // In-range literals are unaffected.
        assert!(matches!(
            Lexer::new("2147483647").next_token(),
            Token::IntLit(i32::MAX)
        ));
    }

    #[test]
    fn lexer_rejects_dangling_exponent() {
        // Used to lex as FloatLit(0.0).
        assert!(matches!(Lexer::new("1e").next_token(), Token::Unknown(_)));
        assert!(matches!(Lexer::new("1e+").next_token(), Token::Unknown(_)));
        assert!(matches!(Lexer::new("1e3").next_token(), Token::FloatLit(_)));
        assert!(matches!(
            Lexer::new("1.5f").next_token(),
            Token::FloatLit(_)
        ));
    }

    #[test]
    fn parser_rejects_deeply_nested_parens() {
        // Unbalanced on purpose: the parser used to recurse 20k levels
        // deep (and overflow the stack) before noticing the missing `)`.
        let err = parse_main(&format!("return {}", "(".repeat(20_000))).unwrap_err();
        assert!(err.contains("Nesting too deep"), "{err}");
    }

    #[test]
    fn parser_rejects_deep_unary_and_block_nesting() {
        let err = parse_main(&format!("return {}1.0;", "-".repeat(20_000))).unwrap_err();
        assert!(err.contains("Nesting too deep"), "{err}");
        let err = parse_main(&"{".repeat(20_000)).unwrap_err();
        assert!(err.contains("Nesting too deep"), "{err}");
        let err =
            parse_main(&format!("return {}1.0;", "true ? 1.0 : ".repeat(20_000))).unwrap_err();
        assert!(err.contains("Nesting too deep"), "{err}");
        let err = parse_main(&format!("float a; {}1.0;", "a = ".repeat(20_000))).unwrap_err();
        assert!(err.contains("Nesting too deep"), "{err}");
    }

    #[test]
    fn parser_rejects_very_long_operator_and_postfix_chains() {
        // Parsed iteratively, but the resulting tree is as deep as the
        // chain is long, which overflowed every recursive tree walk.
        let err =
            parse_main(&format!("return half4(0.0{});", " + 1.0".repeat(100_000))).unwrap_err();
        assert!(err.contains("Nesting too deep"), "{err}");
        let err = parse_main(&format!("return c{};", ".xy".repeat(100_000))).unwrap_err();
        assert!(err.contains("Nesting too deep"), "{err}");
    }

    #[test]
    fn parser_accepts_realistic_nesting() {
        let parens = format!("return half4({}1.0{});", "(".repeat(20), ")".repeat(20));
        assert!(parse_main(&parens).is_ok());
        let chain = format!("return half4(0.0{});", " + 1.0".repeat(60));
        assert!(parse_main(&chain).is_ok());
        // The budget is released on the way out: many sibling expressions
        // at moderate depth do not accumulate.
        let siblings = "float x = ((1.0 + 2.0) * 3.0); ".repeat(500);
        assert!(parse_main(&format!("{siblings} return half4(0.0);")).is_ok());
    }

    #[test]
    fn parser_rejects_duplicate_functions_and_uniforms() {
        let src = "half4 main(float2 c) { return half4(0.0); } \
                   float main(float x) { return x; }";
        let err = Parser::new(src).parse_program().unwrap_err();
        assert!(err.contains("Duplicate function 'main'"), "{err}");
        let src = "uniform float a; uniform vec2 a; half4 main(float2 c) { return half4(0.0); }";
        let err = Parser::new(src).parse_program().unwrap_err();
        assert!(err.contains("Duplicate uniform 'a'"), "{err}");
    }

    #[test]
    fn preprocess_bounded_caps_macro_expansion() {
        // A 1 KiB macro body used 1000 times expands to ~1 MiB.
        let src = format!("#define A {}\n{}", "a".repeat(1024), "A ".repeat(1000));
        assert!(preprocess_bounded(&src, 64 * 1024).is_err());
        assert!(preprocess_bounded(&src, 4 * 1024 * 1024).is_ok());
        // The unbounded form is unchanged.
        assert!(preprocess(&src).len() > 1024 * 1000);
    }

    // --- Tree-height regression tests ---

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

    /// `operand.x.x... * 1 * 1 ... + 1 + 1 ... << ... || ...`: a postfix
    /// chain and one chain per binary precedence level, `links` links each.
    /// Every chain is the left operand of the next looser one, so the tree
    /// is `11 * links` levels tall without any parser recursion.
    fn precedence_ladder(operand: &str, links: usize) -> String {
        let mut expr = String::from(operand);
        expr.push_str(&".x".repeat(links));
        for op in ["*", "+", "<<", "<", "==", "&", "^", "|", "&&", "||"] {
            expr.push_str(&format!(" {op} 1").repeat(links));
        }
        expr
    }

    /// The mixed-precedence bomb: `parens` nested parenthesised ladders.
    /// Before the height was tracked this parsed into a tree more than
    /// 23,000 levels deep from about 55 KiB of source.
    fn precedence_bomb(parens: usize, links: usize) -> String {
        let mut expr = precedence_ladder("c", links);
        for _ in 0..parens {
            expr = precedence_ladder(&format!("({expr})"), links);
        }
        format!("return {expr};")
    }

    /// Height of an expression tree, computed without recursion.
    fn expr_height<'a>(root: &'a Expr) -> usize {
        let mut tallest = 0;
        let mut work = vec![(root, 1usize)];
        while let Some((expr, level)) = work.pop() {
            tallest = tallest.max(level);
            let mut push = |e: &'a Expr| work.push((e, level + 1));
            match expr {
                Expr::Binary { left, right, .. } => {
                    push(left);
                    push(right);
                }
                Expr::Field { expr, .. } | Expr::Unary { expr, .. } => push(expr),
                Expr::Constructor { args, .. } => args.iter().for_each(push),
                _ => {}
            }
        }
        tallest
    }

    #[test]
    fn parser_bounds_tree_height_across_precedence_levels() {
        // Chains at different precedence levels stack on top of each other:
        // each used to be charged against the nesting budget separately.
        for (parens, links) in [(0, 90), (3, 80), (20, 50), (45, 90)] {
            let body = precedence_bomb(parens, links);
            let err = on_small_stack(move || parse_main(&body).unwrap_err());
            assert!(
                err.contains("Nesting too deep"),
                "parens {parens} links {links}: {err}"
            );
        }

        // The limit is exact. `return <ladder>;` in the body block puts two
        // statement levels above the expression, and the ladder is
        // `1 + 11 * links` tall.
        let links = (MAX_AST_HEIGHT - 3) / 11;
        let program = parse_main(&precedence_bomb(0, links)).unwrap();
        let Stmt::Block(stmts) = &program.functions[0].body else {
            panic!("function body is a block");
        };
        let Stmt::Return(Some(expr)) = &stmts[0] else {
            panic!("first statement is the return");
        };
        assert_eq!(expr_height(expr), 1 + 11 * links);
        assert!(expr_height(expr) + 2 <= MAX_AST_HEIGHT);

        // A sum of `n` terms is `n` levels tall; with the constructor, the
        // return and the block around it the tallest accepted has
        // MAX_AST_HEIGHT - 3 terms.
        let sum = |terms: usize| format!("return half4(0.0{});", " + 1.0".repeat(terms - 1));
        assert!(parse_main(&sum(MAX_AST_HEIGHT - 3)).is_ok());
        let err = parse_main(&sum(MAX_AST_HEIGHT - 2)).unwrap_err();
        assert!(err.contains("Nesting too deep"), "{err}");
        // Same for prefix and postfix chains.
        let neg = |n: usize| format!("return half4({}1.0);", "- ".repeat(n));
        assert!(parse_main(&neg(MAX_AST_HEIGHT - 4)).is_ok());
        assert!(parse_main(&neg(MAX_AST_HEIGHT - 3)).is_err());
        let swizzle = |n: usize| format!("return half4(c{});", ".xy".repeat(n));
        assert!(parse_main(&swizzle(MAX_AST_HEIGHT - 4)).is_ok());
        assert!(parse_main(&swizzle(MAX_AST_HEIGHT - 3)).is_err());
    }

    #[test]
    fn parser_recursion_limit_is_exact_and_fits_a_small_stack() {
        // `return half4((((...))));`: the statement, the return expression
        // and the constructor argument are three levels, each `(` one more.
        let parens = |n: usize| format!("return half4({}1.0{});", "(".repeat(n), ")".repeat(n));
        let deepest = parens(MAX_NESTING_DEPTH - 3);
        assert!(on_small_stack(move || parse_main(&deepest).is_ok()));
        let err = parse_main(&parens(MAX_NESTING_DEPTH - 2)).unwrap_err();
        assert!(err.contains("Nesting too deep"), "{err}");
        // Nested calls, constructors and indices recurse the same way.
        for (open, close) in [("f(", ")"), ("float(", ")"), ("c[", "]")] {
            let body = format!("return half4({}1{});", open.repeat(200), close.repeat(200));
            let err = on_small_stack(move || parse_main(&body).unwrap_err());
            assert!(err.contains("Nesting too deep"), "{open}: {err}");
        }
    }

    /// `if (k == 0) { r = 0.0; } else if (k == 1) { r = 1.0; } ...` with
    /// `arms` arms.
    fn else_if_chain(arms: usize) -> String {
        use std::fmt::Write as _;

        let mut body = String::from("float r = 0.0; int k = 3; if (k == 0) { r = 0.0; }");
        for arm in 1..arms {
            let _ = write!(body, " else if (k == {arm}) {{ r = {arm}.0; }}");
        }
        body.push_str(" return half4(r);");
        body
    }

    /// `open` repeated `depth` times around `x = 1.0;`, closed with `close`.
    fn nested(open: &str, close: &str, depth: usize) -> String {
        format!(
            "float x = 0.0; {} x = 1.0; {} return half4(x);",
            open.repeat(depth),
            close.repeat(depth)
        )
    }

    #[test]
    fn else_if_chains_cost_height_but_no_nesting_levels() {
        // Regression: every `else if` arm used to be charged one nesting
        // level, so a flat chain of 29 arms was "nested too deep".
        let program = parse_main(&else_if_chain(60)).unwrap();
        let Stmt::Block(stmts) = &program.functions[0].body else {
            panic!("function body is a block");
        };
        // The chain is the usual nested tree: each `else` holds the next
        // `if`, and the last arm has no `else`.
        let mut arms = 0;
        let mut current = Some(&stmts[2]);
        while let Some(stmt) = current {
            let Stmt::If {
                then_branch,
                else_branch,
                ..
            } = stmt
            else {
                panic!("arm {arms} is not an `if`: {stmt:?}");
            };
            assert!(matches!(then_branch.as_ref(), Stmt::Block(b) if b.len() == 1));
            arms += 1;
            current = else_branch.as_deref();
        }
        assert_eq!(arms, 60);

        // The chain is bounded by the tree height instead, exactly: the
        // body block, one level per arm, and the last arm's block,
        // statement, assignment and literal.
        let longest = MAX_AST_HEIGHT - 5;
        assert!(parse_main(&else_if_chain(longest)).is_ok());
        let err = parse_main(&else_if_chain(longest + 1)).unwrap_err();
        assert!(err.contains("Nesting too deep"), "{err}");
        // A final plain `else` is one more level, like one more arm.
        let with_else =
            |arms: usize| else_if_chain(arms).replace(" return", " else { r = -1.0; } return");
        assert!(parse_main(&with_else(longest - 1)).is_ok());
        assert!(parse_main(&with_else(longest)).is_err());

        // A dangling `else` still binds to the nearest `if`.
        let program =
            parse_main("float x; if (c.x > 0.0) if (c.y > 0.0) x = 1.0; else x = 2.0;").unwrap();
        let Stmt::Block(stmts) = &program.functions[0].body else {
            panic!("function body is a block");
        };
        let Stmt::If {
            then_branch,
            else_branch: None,
            ..
        } = &stmts[1]
        else {
            panic!("outer `if` must have no else: {:?}", stmts[1]);
        };
        assert!(matches!(
            then_branch.as_ref(),
            Stmt::If {
                else_branch: Some(_),
                ..
            }
        ));
    }

    #[test]
    fn braced_bodies_cost_one_nesting_level_per_statement() {
        // Regression: `if (c) { ... }` used to cost two levels (the `if`
        // and its block), which capped ordinary block nesting at 14.
        for (open, close) in [
            ("if (c.x > 0.0) {", "}"),
            ("if (c.x > 0.0) { } else {", "}"),
            ("for (int i = 0; i < 1; i++) {", "}"),
            ("while (x < 1.0) {", "}"),
            ("do {", "} while (x < 1.0);"),
        ] {
            assert!(parse_main(&nested(open, close, 25)).is_ok(), "{open}");
            // Exact: the innermost `x = 1.0;` needs three levels (the
            // statement, the assignment and its right-hand side).
            let deepest = nested(open, close, MAX_NESTING_DEPTH - 3);
            assert!(
                on_small_stack(move || parse_main(&deepest).is_ok()),
                "{open}"
            );
            let err = parse_main(&nested(open, close, MAX_NESTING_DEPTH - 2)).unwrap_err();
            assert!(err.contains("Nesting too deep"), "{open}: {err}");
        }
        // A bare block is a statement of its own and still counts, as does
        // an unbraced body.
        assert!(parse_main(&nested("{", "}", MAX_NESTING_DEPTH - 3)).is_ok());
        assert!(parse_main(&nested("{", "}", MAX_NESTING_DEPTH - 2)).is_err());
        assert!(parse_main(&nested("if (c.x > 0.0) ", "", MAX_NESTING_DEPTH - 3)).is_ok());
        assert!(parse_main(&nested("if (c.x > 0.0) ", "", MAX_NESTING_DEPTH - 2)).is_err());
    }

    #[test]
    fn statement_bombs_are_clean_errors_on_a_small_stack() {
        // None of the statement forms offers a way around the limits:
        // unbalanced on purpose, like hostile input would be.
        for open in [
            "if (c.x > 0.0) {",
            "if (c.x > 0.0) ",
            "if (c.x > 0.0) { } else {",
            "if (c.x > 0.0) { } else ",
            "if (c.x > 0.0) { } else if (c.y > 0.0) {",
            "for (;;) {",
            "for (;;) ",
            "while (true) {",
            "while (true) ",
            "do {",
            "do ",
            "{",
        ] {
            let body = open.repeat(20_000);
            let err = on_small_stack(move || parse_main(&body).unwrap_err());
            assert!(err.contains("Nesting too deep"), "{open}: {err}");
        }
        // A flat chain far longer than the height limit.
        let body = else_if_chain(20_000);
        let err = on_small_stack(move || parse_main(&body).unwrap_err());
        assert!(err.contains("Nesting too deep"), "{err}");
    }

    #[test]
    fn precedence_climbing_builds_left_associative_trees() {
        // 1 - 2 - 3 * 4 + 5  ==  ((1 - 2) - (3 * 4)) + 5
        let program = parse_main("return 1 - 2 - 3 * 4 + 5;").unwrap();
        let Stmt::Block(stmts) = &program.functions[0].body else {
            panic!("function body is a block");
        };
        let Stmt::Return(Some(expr)) = &stmts[0] else {
            panic!("first statement is the return");
        };
        assert_eq!(
            format!("{expr:?}"),
            "Binary { left: Binary { left: Binary { left: IntLit(1), op: Sub, right: IntLit(2) }, \
             op: Sub, right: Binary { left: IntLit(3), op: Mul, right: IntLit(4) } }, op: Add, \
             right: IntLit(5) }"
        );
        // Prefix operators apply innermost-last: -!x is Neg(Not(x)).
        let program = parse_main("return -!x;").unwrap();
        let Stmt::Block(stmts) = &program.functions[0].body else {
            panic!("function body is a block");
        };
        let Stmt::Return(Some(expr)) = &stmts[0] else {
            panic!("first statement is the return");
        };
        assert_eq!(
            format!("{expr:?}"),
            "Unary { op: Neg, expr: Unary { op: Not, expr: Var(\"x\") } }"
        );
    }
    #[test]
    fn test_integer_literal_radixes_follow_glsl() {
        fn int(src: &str) -> Token {
            let mut lexer = Lexer::new(src);
            let token = lexer.next_token();
            assert_eq!(lexer.next_token(), Token::Eof, "{src}");
            token
        }
        assert_eq!(int("0"), Token::IntLit(0));
        assert_eq!(int("10"), Token::IntLit(10));
        // A leading zero is octal.
        assert_eq!(int("010"), Token::IntLit(8));
        assert_eq!(int("0777"), Token::IntLit(511));
        assert_eq!(int("00"), Token::IntLit(0));
        assert!(matches!(int("08"), Token::Unknown(_)));
        assert!(matches!(int("019"), Token::Unknown(_)));
        // Hexadecimal, either case, with all 32 bits.
        assert_eq!(int("0x1F"), Token::IntLit(31));
        assert_eq!(int("0Xff"), Token::IntLit(255));
        assert_eq!(int("0xFFFFFFFF"), Token::IntLit(-1));
        assert_eq!(int("037777777777"), Token::IntLit(-1));
        assert!(matches!(int("0x"), Token::Unknown(_)));
        assert!(matches!(int("0xZZ"), Token::Unknown(_)));
        assert!(matches!(int("0x100000000"), Token::Unknown(_)));
        // Floats are decimal whatever they start with.
        assert_eq!(int("010.5"), Token::FloatLit(10.5));
        assert_eq!(int("08.0"), Token::FloatLit(8.0));
        assert_eq!(int("0e1"), Token::FloatLit(0.0));
        // Decimal literals must fit an int ...
        assert_eq!(int("2147483647"), Token::IntLit(i32::MAX));
        assert!(matches!(int("2147483648"), Token::Unknown(_)));
        assert!(matches!(int("4294967295"), Token::Unknown(_)));
        assert!(matches!(int("99999999999999999999"), Token::Unknown(_)));
    }

    #[test]
    fn test_most_negative_int_literal() {
        // ... except directly after a minus sign.
        let mut lexer = Lexer::new("-2147483648 - 2147483648 2147483648 -2147483649");
        assert_eq!(lexer.next_token(), Token::Minus);
        assert_eq!(lexer.next_token(), Token::IntLit(i32::MIN));
        assert_eq!(lexer.next_token(), Token::Minus);
        assert_eq!(lexer.next_token(), Token::IntLit(i32::MIN));
        assert!(matches!(lexer.next_token(), Token::Unknown(_)));
        assert_eq!(lexer.next_token(), Token::Minus);
        assert!(matches!(lexer.next_token(), Token::Unknown(_)));

        let source = "half4 main(float2 c) { int i = -2147483648; int j = 5 -2147483648; return half4(0.0); }";
        let program = Parser::new(source).parse_program().unwrap();
        let Stmt::Block(body) = &program.functions[0].body else {
            panic!("body is a block");
        };
        // `-2147483648`: negating the pattern wraps to the value itself.
        assert!(matches!(
            &body[0],
            Stmt::VarDecl { init: Some(Expr::Unary { op: UnaryOp::Neg, expr }), .. }
                if matches!(**expr, Expr::IntLit(i32::MIN))
        ));
        assert!(matches!(
            &body[1],
            Stmt::VarDecl { init: Some(Expr::Binary { op: BinaryOp::Sub, right, .. }), .. }
                if matches!(**right, Expr::IntLit(i32::MIN))
        ));
        assert!(
            Parser::new("half4 main(float2 c) { int i = 2147483648; return half4(0.0); }")
                .parse_program()
                .is_err()
        );
    }

    #[test]
    fn test_parse_global_constants_and_declaration_groups() {
        let source = "const float PI = 3.14159, TAU = 2.0 * PI;\nconst int N = 4;\n\
                      half4 main(float2 c) { float a = 1.0, b, d = a; int single = 1; return half4(a); }";
        let program = Parser::new(source).parse_program().unwrap();
        let names: Vec<&str> = program.globals.iter().map(|g| g.name.as_str()).collect();
        assert_eq!(names, ["PI", "TAU", "N"]);
        assert_eq!(program.globals[1].ty, SkslType::Float);
        assert_eq!(program.globals[2].ty, SkslType::Int);
        let Stmt::Block(body) = &program.functions[0].body else {
            panic!("body is a block");
        };
        let Stmt::Decls(decls) = &body[0] else {
            panic!("a declaration group, got {:?}", body[0]);
        };
        assert_eq!(decls.len(), 3);
        assert!(matches!(&decls[1], Stmt::VarDecl { name, init: None, .. } if name == "b"));
        // A single declarator stays a plain declaration.
        assert!(matches!(&body[1], Stmt::VarDecl { name, .. } if name == "single"));

        for bad in [
            "const float A;",
            "const float A = 1.0, A = 2.0;",
            "const float = 1.0;",
            "const float A = 1.0",
            "half4 main(float2 c) { float a = 1.0, ; return half4(a); }",
        ] {
            assert!(Parser::new(bad).parse_program().is_err(), "{bad}");
        }
    }
}
