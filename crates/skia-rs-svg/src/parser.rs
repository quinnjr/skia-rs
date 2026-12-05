//! SVG parsing.
//!
//! Uses roxmltree for correct XML handling (entities, CDATA, namespaces,
//! mixed text/element content) and walks the tree to build an `SvgDom`.

use crate::css::Stylesheet;
use crate::dom::{
    AlignX, AlignY, GradientStop, GradientUnits, MAX_NESTING_DEPTH, MeetOrSlice,
    PreserveAspectRatio, SpreadMethod, SvgCircle, SvgDom, SvgEllipse, SvgImage, SvgLine,
    SvgLinearGradient, SvgNode, SvgNodeKind, SvgPaint, SvgRadialGradient, SvgRect, SvgText,
    TextAnchor,
};
use skia_rs_core::{Color, Matrix, Point, Rect, Scalar};
use skia_rs_path::parse_svg_path;
use std::collections::HashMap;
use thiserror::Error;

/// SVG parsing error.
#[derive(Debug, Error)]
pub enum SvgError {
    /// XML parsing error.
    #[error("XML parsing error: {0}")]
    XmlError(String),
    /// Invalid attribute.
    #[error("Invalid attribute {0}: {1}")]
    InvalidAttribute(String, String),
    /// Unsupported feature.
    #[error("Unsupported SVG feature: {0}")]
    Unsupported(String),
}

/// Parse an SVG document from a string.
///
/// Uses `roxmltree` to walk the document and construct an `SvgDom`. Text
/// content between tags is captured (including inside `<text>` elements),
/// `<stop>` children of gradients populate their `stops` vector, inline
/// `style` attributes are preserved on each node, and the contents of
/// `<style>` elements are parsed into `dom.stylesheet` for later
/// application during rendering.
///
/// A `<!DOCTYPE ...>` declaration is accepted (it is standard in SVG 1.1
/// files); `roxmltree` bounds entity expansion, and the document is limited
/// to [`MAX_XML_NODES`] nodes and [`MAX_NESTING_DEPTH`] levels of element
/// nesting.
///
/// A percentage root `width`/`height` has no intrinsic size: `dom.width` /
/// `dom.height` then hold that percentage of the `viewBox` size (or of the
/// 100-unit default), and the renderer maps the document 1:1 onto the canvas
/// when there is no `viewBox`.
///
/// # Errors
///
/// Returns [`SvgError::XmlError`] if `svg` is not well-formed XML or exceeds
/// the node limit, and [`SvgError::Unsupported`] if the root element is not
/// `<svg>`, elements are nested deeper than [`MAX_NESTING_DEPTH`], or the
/// DOCTYPE declares an entity whose value contains markup (a `<`, literal or
/// as a character reference).
pub fn parse_svg(svg: &str) -> Result<SvgDom, SvgError> {
    // `roxmltree` parses nested elements recursively and has no depth limit
    // of its own, so the document is vetted before it gets the text:
    //
    // 1. Entity values containing markup are refused outright. Elements can
    //    then only come from tags written literally in the document.
    // 2. Those tags are counted by a tokenizer that follows the grammar
    //    `roxmltree` implements.
    // 3. The parse itself runs on a thread whose stack is sized for the
    //    number of tags in the text (see `parse_document_guarded`).
    if declares_markup_entity(svg) {
        return Err(SvgError::Unsupported(
            "entity declarations whose value contains markup".to_string(),
        ));
    }
    let malformed = match scan_nesting(svg, MAX_NESTING_DEPTH + 1) {
        NestingScan::TooDeep => return Err(nesting_error()),
        NestingScan::Within => false,
        NestingScan::Malformed => true,
    };
    parse_document_guarded(svg, malformed)
}

/// Stack reserved per element nesting level for the XML parser thread: two
/// `roxmltree` tokenizer frames and one `build_node` frame. An unoptimized
/// build (a dependent crate's default `dev` profile compiles this crate at
/// opt-level 0) needs about 5 KiB a level, an optimized one far less.
#[cfg(not(target_family = "wasm"))]
const PARSER_STACK_PER_LEVEL: usize = 8 * 1024;

/// Fixed part of the XML parser thread's stack (DOM construction, CSS
/// parsing and everything else that does not grow with the nesting depth).
#[cfg(not(target_family = "wasm"))]
const PARSER_STACK_BASE: usize = 1024 * 1024;

/// Upper bound on the nesting levels the parser thread's stack is sized for
/// (64 MiB of stack at [`PARSER_STACK_PER_LEVEL`]).
#[cfg(not(target_family = "wasm"))]
const PARSER_STACK_MAX_LEVELS: usize = 8 * 1024;

/// Stack size for the thread that runs the XML parser over `svg`.
///
/// A document cannot nest deeper than it has `<` bytes, so sizing the stack
/// for that count makes the parse safe even if the nesting pre-scan were
/// wrong — up to [`PARSER_STACK_MAX_LEVELS`] tags; beyond that the pre-scan
/// is what bounds the depth.
#[cfg(not(target_family = "wasm"))]
fn parser_stack_size(svg: &str) -> usize {
    let tags = svg.bytes().filter(|b| *b == b'<').count();
    let levels = tags.clamp(MAX_NESTING_DEPTH * 2, PARSER_STACK_MAX_LEVELS);
    PARSER_STACK_BASE + levels * PARSER_STACK_PER_LEVEL
}

/// Run [`parse_document`] on a dedicated thread with an explicitly sized
/// stack, so the recursive XML parser depends neither on how much stack the
/// caller happens to have left nor (for all but enormous documents) on the
/// pre-scan having counted the nesting correctly.
///
/// `malformed` is the pre-scan's verdict that the text is not well-formed;
/// the parser is still run to produce the precise error, unless no thread
/// can be started, in which case the document is refused.
#[cfg(not(target_family = "wasm"))]
fn parse_document_guarded(svg: &str, malformed: bool) -> Result<SvgDom, SvgError> {
    let spawned = std::thread::scope(|scope| {
        std::thread::Builder::new()
            .name("skia-rs-svg-parse".to_string())
            .stack_size(parser_stack_size(svg))
            .spawn_scoped(scope, || parse_document(svg))
            .map(|handle| {
                handle
                    .join()
                    .unwrap_or_else(|_| Err(SvgError::XmlError("XML parser panicked".to_string())))
            })
    });
    match spawned {
        Ok(result) => result,
        Err(_) if malformed => Err(malformed_error()),
        // No thread available: the pre-scan has bounded the nesting, so the
        // caller's stack will do.
        Err(_) => parse_document(svg),
    }
}

/// Without threads the pre-scan is the only guard, so a document it could
/// not follow is refused instead of being handed to the recursive parser.
#[cfg(target_family = "wasm")]
fn parse_document_guarded(svg: &str, malformed: bool) -> Result<SvgDom, SvgError> {
    if malformed {
        return Err(malformed_error());
    }
    parse_document(svg)
}

fn malformed_error() -> SvgError {
    SvgError::XmlError("document is not well-formed XML".to_string())
}

/// Parse `svg` with `roxmltree` and build the DOM. Callers must have bounded
/// the element nesting first (see [`parse_svg`]).
fn parse_document(svg: &str) -> Result<SvgDom, SvgError> {
    let options = roxmltree::ParsingOptions {
        allow_dtd: true,
        nodes_limit: MAX_XML_NODES,
        // No external entity is ever resolved.
        ..roxmltree::ParsingOptions::default()
    };
    let doc = roxmltree::Document::parse_with_options(svg, options)
        .map_err(|e| SvgError::XmlError(e.to_string()))?;

    let root = doc.root_element();
    if root.tag_name().name() != "svg" {
        return Err(SvgError::Unsupported(format!(
            "root element is <{}>, expected <svg>",
            root.tag_name().name()
        )));
    }
    let mut dom = SvgDom::new();

    // Parse the root <svg> element's own attributes.
    if let Some(vb) = root.attribute("viewBox") {
        dom.view_box = parse_viewbox(vb);
    }
    let width_attr = root.attribute("width");
    let height_attr = root.attribute("height");
    (dom.width, dom.height) = natural_size(width_attr, height_attr, dom.view_box);
    if let Some(par) = root.attribute("preserveAspectRatio") {
        dom.preserve_aspect_ratio = parse_preserve_aspect_ratio(par);
    }

    // Percentage lengths resolve against the establishing viewport: the
    // viewBox size when present, else the intrinsic width/height
    // (SkSVGSVG establishes fViewport from the viewBox). Fall back to the
    // width/height when a dimension is degenerate.
    let lctx = match dom.view_box {
        Some(vb) if vb.width() > 0.0 && vb.height() > 0.0 => LengthContext {
            vw: vb.width(),
            vh: vb.height(),
        },
        _ => LengthContext {
            vw: dom.width,
            vh: dom.height,
        },
    };

    // Build an attribute HashMap from the root for common-attribute
    // application (id/transform/fill/stroke/opacity), then recursively
    // build children.
    let mut root_node = SvgNode::new(SvgNodeKind::Svg);
    apply_common_attrs(&mut root_node, &attrs_of(root));

    // Remember percentage root dimensions (internal `__` attributes are not
    // exported as-is) so the renderer and exporter can honour them.
    for (key, attr) in [
        (ROOT_WIDTH_PERCENT_ATTR, width_attr),
        (ROOT_HEIGHT_PERCENT_ATTR, height_attr),
    ] {
        if let Some(value) = attr.map(str::trim).filter(|v| v.ends_with('%')) {
            root_node
                .attributes
                .insert(key.to_string(), value.to_string());
        }
    }

    for child in root.children() {
        if let Some(node) = build_node(child, &mut dom.stylesheet, lctx, 1, false)? {
            root_node.add_child(node);
        }
    }

    // `<text>` inherits its font properties from its ancestors.
    crate::css::resolve_text_properties(&mut root_node);

    dom.root = root_node;
    Ok(dom)
}

/// Maximum number of XML nodes (elements, text, comments, …) accepted by
/// [`parse_svg`].
pub const MAX_XML_NODES: u32 = 1_000_000;

fn nesting_error() -> SvgError {
    SvgError::Unsupported(format!(
        "elements nested deeper than {MAX_NESTING_DEPTH} levels"
    ))
}

/// Byte offset of the first occurrence of `pat` in `bytes` at or after
/// `from`.
fn find_bytes(bytes: &[u8], from: usize, pat: &[u8]) -> Option<usize> {
    bytes
        .get(from..)?
        .windows(pat.len())
        .position(|w| w == pat)
        .map(|p| p + from)
}

/// XML whitespace (`S` in the XML grammar).
const fn is_xml_space(b: u8) -> bool {
    matches!(b, b' ' | b'\t' | b'\n' | b'\r')
}

/// `true` if `value` contains a `<`, written literally or as a character
/// reference (`&#60;`, `&#x3C;`, with any number of leading zeros).
fn contains_markup_start(value: &[u8]) -> bool {
    if value.contains(&b'<') {
        return true;
    }
    let mut from = 0;
    while let Some(at) = find_bytes(value, from, b"&#") {
        let rest = &value[at + 2..];
        let (digits, radix) = match rest.first() {
            Some(b'x' | b'X') => (&rest[1..], 16),
            _ => (rest, 10),
        };
        let mut code: u32 = 0;
        let mut len = 0;
        for &d in digits {
            let Some(v) = char::from(d).to_digit(radix) else {
                break;
            };
            code = code.saturating_mul(radix).saturating_add(v);
            len += 1;
        }
        if len > 0 && code == u32::from(b'<') {
            return true;
        }
        from = at + 2;
    }
    false
}

/// `true` if the text declares an entity whose value contains markup.
///
/// Deliberately not a tokenizer: *every* occurrence of the bytes `<!ENTITY`
/// is inspected, wherever it appears, and its quoted value is delimited the
/// way `roxmltree` delimits it (up to the next matching quote). An entity
/// declaration the XML parser honours always starts with those bytes, so
/// this cannot miss one whatever surrounds it; at worst it refuses a
/// document that merely quotes such a declaration in a comment.
fn declares_markup_entity(xml: &str) -> bool {
    scan_entity_declarations(xml).0
}

/// [`declares_markup_entity`], also returning the number of bytes examined
/// after the `<!ENTITY` keywords (name, whitespace and value scans).
///
/// The scan is linear in the document: a name ends at the first byte that
/// cannot be part of an XML name (whitespace, a quote, `<` or `>`), so the
/// next keyword — which starts with `<` — bounds it, and a value that runs
/// into another declaration contains a `<` and settles the answer at once.
fn scan_entity_declarations(xml: &str) -> (bool, usize) {
    const KEYWORD: &[u8] = b"<!ENTITY";
    let b = xml.as_bytes();
    let mut examined = 0usize;
    let mut from = 0;
    while let Some(at) = find_bytes(b, from, KEYWORD) {
        let after_keyword = at + KEYWORD.len();
        let mut i = after_keyword;
        from = i;
        let skip_spaces = |i: &mut usize| {
            while b.get(*i).copied().is_some_and(is_xml_space) {
                *i += 1;
            }
        };
        skip_spaces(&mut i);
        if b.get(i) == Some(&b'%') {
            i += 1;
            skip_spaces(&mut i);
        }
        // The entity name: everything up to the next byte that cannot be
        // part of a name. (Scanning to the next whitespace instead made a
        // run of keywords with no whitespace quadratic.)
        while b
            .get(i)
            .is_some_and(|c| !is_xml_space(*c) && !matches!(c, b'"' | b'\'' | b'<' | b'>'))
        {
            i += 1;
        }
        skip_spaces(&mut i);
        examined += i - after_keyword;
        let Some(&quote) = b.get(i).filter(|c| matches!(c, b'"' | b'\'')) else {
            continue;
        };
        let start = i + 1;
        // The value ends at the matching quote. A `<` before that quote is
        // markup, so the scan never needs to go past the first of the two.
        let stop = b[start..]
            .iter()
            .position(|c| *c == quote || *c == b'<')
            .map_or(b.len(), |p| start + p);
        examined += stop - start;
        if b.get(stop) == Some(&b'<') || contains_markup_start(&b[start..stop]) {
            return (true, examined);
        }
    }
    (false, examined)
}

/// Verdict of [`scan_nesting`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum NestingScan {
    /// Element nesting stays within the limit.
    Within,
    /// Elements are nested deeper than the limit.
    TooDeep,
    /// The text is not well-formed XML (the XML parser will reject it too).
    Malformed,
}

/// Cursor over raw XML text for [`scan_nesting`]. Every method mirrors the
/// `roxmltree` tokenizer function of the same purpose and returns `None`
/// where that function would fail.
struct XmlScanner<'a> {
    b: &'a [u8],
    pos: usize,
}

impl XmlScanner<'_> {
    const fn at_end(&self) -> bool {
        self.pos >= self.b.len()
    }

    fn peek(&self) -> Option<u8> {
        self.b.get(self.pos).copied()
    }

    fn starts_with(&self, pat: &[u8]) -> bool {
        self.b[self.pos.min(self.b.len())..].starts_with(pat)
    }

    fn skip_spaces(&mut self) {
        while self.peek().is_some_and(is_xml_space) {
            self.pos += 1;
        }
    }

    /// At least one whitespace byte, then any more.
    fn consume_spaces(&mut self) -> Option<()> {
        self.peek().filter(|c| is_xml_space(*c))?;
        self.skip_spaces();
        Some(())
    }

    fn consume_byte(&mut self, byte: u8) -> Option<()> {
        (self.peek()? == byte).then(|| self.pos += 1)
    }

    /// Skip `prefix_len` bytes, then everything up to and including the
    /// next occurrence of `terminator`.
    fn skip_through(&mut self, prefix_len: usize, terminator: &[u8]) -> Option<()> {
        let at = find_bytes(self.b, self.pos + prefix_len, terminator)?;
        self.pos = at + terminator.len();
        Some(())
    }

    /// Skip a name: a non-empty run of bytes that cannot end one. (The XML
    /// parser is stricter; where it stops earlier it reports an error.)
    fn skip_name(&mut self) -> Option<()> {
        let start = self.pos;
        while self.peek().is_some_and(|c| {
            !is_xml_space(c) && !matches!(c, b'=' | b'/' | b'>' | b'<' | b'"' | b'\'' | b'[')
        }) {
            self.pos += 1;
        }
        (self.pos > start).then_some(())
    }

    /// A quoted literal that runs to the matching quote.
    fn skip_quoted(&mut self) -> Option<()> {
        let quote = self.peek().filter(|c| matches!(c, b'"' | b'\''))?;
        self.pos += 1;
        self.skip_through(0, &[quote])
    }

    /// `Name Eq AttValue`; the value may not contain `<`.
    fn skip_attribute(&mut self) -> Option<()> {
        self.skip_name()?;
        self.skip_spaces();
        self.consume_byte(b'=')?;
        self.skip_spaces();
        let quote = self.peek().filter(|c| matches!(c, b'"' | b'\''))?;
        self.pos += 1;
        while let Some(c) = self.peek() {
            if c == quote {
                self.pos += 1;
                return Some(());
            }
            if c == b'<' {
                return None;
            }
            self.pos += 1;
        }
        None
    }

    fn skip_comment(&mut self) -> Option<()> {
        self.skip_through(4, b"-->")
    }

    fn skip_pi(&mut self) -> Option<()> {
        self.skip_through(2, b"?>")
    }

    /// `Misc*`: whitespace, comments and processing instructions.
    fn skip_misc(&mut self) -> Option<()> {
        loop {
            self.skip_spaces();
            if self.starts_with(b"<!--") {
                self.skip_comment()?;
            } else if self.starts_with(b"<?") {
                self.skip_pi()?;
            } else {
                return Some(());
            }
        }
    }

    /// `<?xml version=… encoding=… standalone=… ?>`.
    fn skip_xml_declaration(&mut self) -> Option<()> {
        self.pos += 5;
        loop {
            self.skip_spaces();
            if self.starts_with(b"?>") {
                self.pos += 2;
                return Some(());
            }
            self.skip_attribute()?;
        }
    }

    /// `'SYSTEM' S literal | 'PUBLIC' S literal S literal`, if present.
    fn skip_external_id(&mut self) -> Option<bool> {
        let public = self.starts_with(b"PUBLIC");
        if !public && !self.starts_with(b"SYSTEM") {
            return Some(false);
        }
        self.pos += 6;
        self.consume_spaces()?;
        self.skip_quoted()?;
        if public {
            self.consume_spaces()?;
            self.skip_quoted()?;
        }
        Some(true)
    }

    /// `<!ENTITY …>`: only here is a quoted value honoured inside the
    /// internal subset.
    fn skip_entity_declaration(&mut self) -> Option<()> {
        self.pos += 8;
        self.consume_spaces()?;
        let general = if self.peek() == Some(b'%') {
            self.pos += 1;
            self.consume_spaces()?;
            false
        } else {
            true
        };
        self.skip_name()?;
        self.consume_spaces()?;
        if matches!(self.peek()?, b'"' | b'\'') {
            self.skip_quoted()?;
        } else {
            if !self.skip_external_id()? {
                return None;
            }
            if general {
                self.skip_spaces();
                if self.starts_with(b"NDATA") {
                    self.pos += 5;
                    self.consume_spaces()?;
                    self.skip_name()?;
                }
            }
        }
        self.skip_spaces();
        self.consume_byte(b'>')
    }

    /// `<!DOCTYPE …>` including an internal subset. Element, attribute-list
    /// and notation declarations end at the first `>`, quotes or not.
    fn skip_doctype(&mut self) -> Option<()> {
        self.pos += 9;
        self.consume_spaces()?;
        self.skip_name()?;
        self.skip_spaces();
        self.skip_external_id()?;
        self.skip_spaces();
        if self.peek()? == b'>' {
            self.pos += 1;
            return Some(());
        }
        self.consume_byte(b'[')?;
        loop {
            self.skip_spaces();
            if self.starts_with(b"<!ENTITY") {
                self.skip_entity_declaration()?;
            } else if self.starts_with(b"<!--") {
                self.skip_comment()?;
            } else if self.starts_with(b"<?") {
                self.skip_pi()?;
            } else if self.starts_with(b"]") {
                self.pos += 1;
                self.skip_spaces();
                return self.consume_byte(b'>');
            } else if self.starts_with(b"<!ELEMENT")
                || self.starts_with(b"<!ATTLIST")
                || self.starts_with(b"<!NOTATION")
            {
                self.skip_through(0, b">")?;
            } else {
                return None;
            }
        }
    }

    /// A start tag, positioned on its `<`. `Some(true)` if it opens an
    /// element (`<a …>`), `Some(false)` if it is empty (`<a …/>`).
    fn skip_start_tag(&mut self) -> Option<bool> {
        self.pos += 1;
        self.skip_name()?;
        loop {
            let had_space = self.peek().is_some_and(is_xml_space);
            self.skip_spaces();
            match self.peek()? {
                b'/' => {
                    self.pos += 1;
                    self.consume_byte(b'>')?;
                    return Some(false);
                }
                b'>' => {
                    self.pos += 1;
                    return Some(true);
                }
                _ if had_space => self.skip_attribute()?,
                _ => return None,
            }
        }
    }

    /// The root element and everything in it. `Some(true)` if the nesting
    /// exceeds `limit`.
    fn scan_root(&mut self, limit: usize) -> Option<bool> {
        let mut depth = usize::from(self.skip_start_tag()?);
        while depth > 0 {
            if depth > limit {
                return Some(true);
            }
            // Character data up to the next markup.
            self.pos = find_bytes(self.b, self.pos, b"<")?;
            if self.starts_with(b"<!--") {
                self.skip_comment()?;
            } else if self.starts_with(b"<![CDATA[") {
                self.skip_through(9, b"]]>")?;
            } else if self.starts_with(b"<!") {
                return None;
            } else if self.starts_with(b"<?") {
                self.skip_pi()?;
            } else if self.starts_with(b"</") {
                self.skip_through(2, b">")?;
                depth -= 1;
            } else if self.skip_start_tag()? {
                depth += 1;
            }
        }
        Some(false)
    }

    /// `prolog element Misc*`. `Some(true)` if the nesting exceeds `limit`.
    fn scan_document(&mut self, limit: usize) -> Option<bool> {
        if self.starts_with(&[0xEF, 0xBB, 0xBF]) {
            self.pos += 3;
        }
        if self.starts_with(b"<?xml ") {
            self.skip_xml_declaration()?;
        }
        self.skip_misc()?;
        if self.starts_with(b"<!DOCTYPE") {
            self.skip_doctype()?;
            self.skip_misc()?;
        }
        if self.peek()? != b'<' {
            return None;
        }
        if self.scan_root(limit)? {
            return Some(true);
        }
        self.skip_misc()?;
        self.at_end().then_some(false)
    }
}

/// Pre-scan of raw XML text: how deep do its elements nest (the root
/// element is depth 1) relative to `limit`?
///
/// Follows the grammar `roxmltree` implements — the XML declaration,
/// comments, CDATA sections, processing instructions, quoted attribute
/// values and every DOCTYPE declaration end exactly where that parser ends
/// them — so the two agree on which `<` opens an element. It relies on
/// entity values holding no markup, which [`declares_markup_entity`]
/// establishes first.
fn scan_nesting(xml: &str, limit: usize) -> NestingScan {
    let mut scanner = XmlScanner {
        b: xml.as_bytes(),
        pos: 0,
    };
    match scanner.scan_document(limit) {
        Some(true) => NestingScan::TooDeep,
        Some(false) => NestingScan::Within,
        None => NestingScan::Malformed,
    }
}

/// Attribute (in `SvgNode::attributes`) under which a gradient node keeps
/// the `href` of the gradient it inherits its stops from.
pub(crate) const GRADIENT_HREF_ATTR: &str = "href";

/// Attributes a nested `<svg>` or a `<symbol>` keeps verbatim in
/// `SvgNode::attributes` for the renderer (and the exporter).
pub(crate) const VIEWPORT_ATTRS: &[&str] = &[
    "x",
    "y",
    "width",
    "height",
    "viewBox",
    "preserveAspectRatio",
    "overflow",
];

/// Internal root-node attribute holding a percentage root `width` verbatim.
pub(crate) const ROOT_WIDTH_PERCENT_ATTR: &str = "__width";
/// Internal root-node attribute holding a percentage root `height` verbatim.
pub(crate) const ROOT_HEIGHT_PERCENT_ATTR: &str = "__height";

/// The width of the default object a replaced element is sized to when it has
/// no natural width (CSS 2 §10.3.2).
const DEFAULT_OBJECT_WIDTH: Scalar = 300.0;
/// The height of that default object (CSS 2 §10.6.2).
const DEFAULT_OBJECT_HEIGHT: Scalar = 150.0;

/// The natural size of a document from its root `width`, `height` and
/// `viewBox`, as a browser sizes an SVG image (CSS Images 3 §5.3 "default
/// sizing algorithm" with the 300×150 default object).
///
/// An absolute `width`/`height` is used as given. A percentage has nothing
/// to resolve against but the `viewBox`: it is that percentage of the
/// `viewBox` dimension, or of 100 units without a usable `viewBox` (never
/// the raw fraction). A number too large for a [`Scalar`] (`inf`, `NaN`,
/// `1e99`) reads as 0, as it does in every other length ([`parse_length`]).
/// A missing dimension, `auto`, a negative length or junk is not a natural
/// dimension: it comes from the other dimension through the `viewBox`
/// aspect ratio, else from the `viewBox` size, else from the default
/// object.
fn natural_size(
    width: Option<&str>,
    height: Option<&str>,
    view_box: Option<Rect>,
) -> (Scalar, Scalar) {
    const PERCENT_BASE: Scalar = 100.0;
    let view_box =
        view_box.filter(|vb| is_positive_finite(vb.width()) && is_positive_finite(vb.height()));
    let dimension = |v: Option<&str>, view_box_dim: Option<Scalar>| {
        let v = v?.trim();
        if let Some(pct) = v.strip_suffix('%') {
            let fraction = pct
                .trim()
                .parse::<Scalar>()
                .ok()
                .filter(|v| v.is_finite())
                .unwrap_or(0.0)
                / 100.0;
            return Some(fraction * view_box_dim.unwrap_or(PERCENT_BASE)).filter(|v| v.is_finite());
        }
        if v.parse::<Scalar>().is_ok_and(|n| !n.is_finite()) {
            return Some(0.0);
        }
        // A zero length is a real zero size; a negative one is an error
        // and treated as missing.
        try_parse_length(v).filter(|v| *v >= 0.0)
    };
    let ratio = view_box.map(|vb| vb.width() / vb.height());

    // A dimension derived from the viewBox ratio can overflow.
    let derived = |v: Scalar, fallback: Scalar| if v.is_finite() { v } else { fallback };
    match (
        dimension(width, view_box.map(|vb| vb.width())),
        dimension(height, view_box.map(|vb| vb.height())),
        ratio,
    ) {
        (Some(w), Some(h), _) => (w, h),
        (Some(w), None, Some(ratio)) => (w, derived(w / ratio, DEFAULT_OBJECT_HEIGHT)),
        (None, Some(h), Some(ratio)) => (derived(h * ratio, DEFAULT_OBJECT_WIDTH), h),
        (Some(w), None, None) => (w, DEFAULT_OBJECT_HEIGHT),
        (None, Some(h), None) => (DEFAULT_OBJECT_WIDTH, h),
        (None, None, _) => view_box.map_or((DEFAULT_OBJECT_WIDTH, DEFAULT_OBJECT_HEIGHT), |vb| {
            (vb.width(), vb.height())
        }),
    }
}

/// `true` for a strictly positive, finite value.
fn is_positive_finite(v: Scalar) -> bool {
    v > 0.0 && v.is_finite()
}

/// Collect all attributes of a roxmltree node into a `HashMap`.
///
/// Namespaced attributes are stored under both their local name and their
/// `prefix:local` form so that common lookups like `xlink:href` still work.
fn attrs_of(node: roxmltree::Node) -> HashMap<String, String> {
    let mut map = HashMap::new();
    for attr in node.attributes() {
        let name = attr.name();
        let value = attr.value().to_string();
        // Always store under local name.
        map.insert(name.to_string(), value.clone());
        // Also under namespaced form when the attribute carries a namespace.
        if let Some(ns) = attr.namespace() {
            // Convert common namespaces to a prefix.
            let prefix = ns_to_prefix(ns);
            if !prefix.is_empty() {
                map.insert(format!("{prefix}:{name}"), value);
            }
        }
    }
    map
}

fn ns_to_prefix(ns: &str) -> &'static str {
    match ns {
        "http://www.w3.org/1999/xlink" => "xlink",
        "http://www.w3.org/XML/1998/namespace" => "xml",
        _ => "",
    }
}

/// Accumulate all text content in a subtree (like DOM `textContent`).
fn collect_text(node: roxmltree::Node) -> String {
    let mut out = String::new();
    for desc in node.descendants() {
        if desc.is_text()
            && let Some(t) = desc.text()
        {
            out.push_str(t);
        }
    }
    out
}

/// Text content of a `<text>` element as it is rendered: like
/// [`collect_text`], but without the content of descriptive children
/// (`<title>`, `<desc>`, `<metadata>`), which is never drawn.
fn collect_rendered_text(node: roxmltree::Node) -> String {
    let is_descriptive = |n: &roxmltree::Node| {
        n.is_element() && matches!(n.tag_name().name(), "title" | "desc" | "metadata")
    };
    let mut out = String::new();
    for desc in node.descendants() {
        if !desc.is_text() {
            continue;
        }
        let hidden = desc
            .ancestors()
            .take_while(|a| *a != node)
            .any(|a| is_descriptive(&a));
        if !hidden && let Some(t) = desc.text() {
            out.push_str(t);
        }
    }
    out
}

/// Whether `xml:space="preserve"` is in effect for `node`: the attribute is
/// inherited, so the nearest element specifying it (the node itself or an
/// ancestor) decides.
fn preserves_space(node: roxmltree::Node) -> bool {
    const XML_NS: &str = "http://www.w3.org/XML/1998/namespace";
    node.ancestors()
        .find_map(|n| n.attribute((XML_NS, "space")))
        .is_some_and(|v| v == "preserve")
}

/// Build an `SvgNode` from a roxmltree element. Returns `None` for text or
/// non-element nodes at the position being iterated. Stop elements are
/// handled by their parent gradient builder and are skipped here.
#[allow(
    clippy::too_many_lines,
    reason = "one match arm per SVG element kind; splitting would scatter closely related parsing logic and harm readability"
)]
#[allow(
    clippy::similar_names,
    reason = "fx/fy mirror the SVG `fx`/`fy` attribute names; renaming would obscure the correspondence"
)]
fn build_node(
    xml_node: roxmltree::Node,
    stylesheet: &mut Stylesheet,
    lctx: LengthContext,
    depth: usize,
    in_text: bool,
) -> Result<Option<SvgNode>, SvgError> {
    if !xml_node.is_element() {
        return Ok(None);
    }
    if depth > MAX_NESTING_DEPTH {
        return Err(nesting_error());
    }
    let Some((mut node, child_lctx, recurse)) = build_element(xml_node, stylesheet, lctx, in_text)
    else {
        return Ok(None);
    };
    if !recurse {
        return Ok(Some(node));
    }

    // Recurse into children.
    let child_in_text = in_text || xml_node.tag_name().name() == "text";
    for child in xml_node.children() {
        if let Some(child_node) =
            build_node(child, stylesheet, child_lctx, depth + 1, child_in_text)?
        {
            node.add_child(child_node);
        }
    }

    Ok(Some(node))
}

/// The element `xml_node` without its children, the length context its
/// children resolve against, and whether its children are to be built.
/// `None` for an element that is not part of the DOM.
///
/// Kept out of line, apart from the recursion in [`build_node`]: its
/// locals take kilobytes of stack in an unoptimized build, and the
/// recursive frame must stay small for the deepest documents accepted
/// (see `PARSER_STACK_PER_LEVEL`).
#[inline(never)]
#[allow(
    clippy::too_many_lines,
    reason = "one match arm per SVG element kind; splitting would scatter closely related parsing logic and harm readability"
)]
#[allow(
    clippy::similar_names,
    reason = "fx/fy mirror the SVG `fx`/`fy` attribute names; renaming would obscure the correspondence"
)]
fn build_element(
    xml_node: roxmltree::Node,
    stylesheet: &mut Stylesheet,
    lctx: LengthContext,
    in_text: bool,
) -> Option<(SvgNode, LengthContext, bool)> {
    let tag = xml_node.tag_name().name();
    let attrs = attrs_of(xml_node);

    // Resolve a length attribute against the viewport for the given axis,
    // defaulting to `dflt` when the attribute is absent.
    let hlen = |k: &str, dflt: &str| {
        lctx.resolve(
            attrs.get(k).map_or(dflt, String::as_str),
            LengthType::Horizontal,
        )
    };
    let vlen = |k: &str, dflt: &str| {
        lctx.resolve(
            attrs.get(k).map_or(dflt, String::as_str),
            LengthType::Vertical,
        )
    };
    let olen = |k: &str, dflt: &str| {
        lctx.resolve(attrs.get(k).map_or(dflt, String::as_str), LengthType::Other)
    };

    // <style> elements contribute to the document stylesheet rather than
    // the rendered DOM. We still emit an Unknown("style") node so that
    // `extract_stylesheets` continues to work on already-parsed DOMs.
    if tag == "style" {
        let css_text = collect_text(xml_node);
        let parsed = Stylesheet::parse(&css_text);
        let room = crate::css::MAX_STYLESHEET_RULES.saturating_sub(stylesheet.rules.len());
        stylesheet.rules.extend(parsed.rules.into_iter().take(room));

        let mut node = SvgNode::new(SvgNodeKind::Unknown("style".to_string()));
        apply_common_attrs(&mut node, &attrs);
        node.attributes
            .insert("__text_content".to_string(), css_text);
        return Some((node, lctx, false));
    }

    let mut node = match tag {
        "svg" => SvgNode::new(SvgNodeKind::Svg),
        "g" => SvgNode::new(SvgNodeKind::Group),
        "rect" => {
            // SkSVGRect's ResolveOptionalRadii (SVG 2): a missing rx/ry is
            // "auto" (as is `auto` or any value that is not a length); a
            // given one resolves on its own axis, and an auto one takes the
            // other's resolved value. A given negative radius is kept: it
            // draws square corners (SkRRect::MakeRectXY).
            let given = |k: &str| attrs.get(k).is_some_and(|v| is_length(v));
            let rx = given("rx").then(|| hlen("rx", "0"));
            let ry = given("ry").then(|| vlen("ry", "0"));
            let (rx, ry) = match (rx, ry) {
                (Some(rx), Some(ry)) => (rx, ry),
                (Some(r), None) | (None, Some(r)) => (r, r),
                (None, None) => (0.0, 0.0),
            };
            SvgNode::new(SvgNodeKind::Rect(SvgRect {
                x: hlen("x", "0"),
                y: vlen("y", "0"),
                width: hlen("width", "0"),
                height: vlen("height", "0"),
                rx,
                ry,
            }))
        }
        "circle" => SvgNode::new(SvgNodeKind::Circle(SvgCircle {
            cx: hlen("cx", "0"),
            cy: vlen("cy", "0"),
            r: olen("r", "0"),
        })),
        "ellipse" => SvgNode::new(SvgNodeKind::Ellipse(SvgEllipse {
            cx: hlen("cx", "0"),
            cy: vlen("cy", "0"),
            rx: hlen("rx", "0"),
            ry: vlen("ry", "0"),
        })),
        "line" => SvgNode::new(SvgNodeKind::Line(SvgLine {
            x1: hlen("x1", "0"),
            y1: vlen("y1", "0"),
            x2: hlen("x2", "0"),
            y2: vlen("y2", "0"),
        })),
        "polyline" => {
            let points = parse_points(attrs.get("points").map_or("", String::as_str));
            SvgNode::new(SvgNodeKind::Polyline(points))
        }
        "polygon" => {
            let points = parse_points(attrs.get("points").map_or("", String::as_str));
            SvgNode::new(SvgNodeKind::Polygon(points))
        }
        "path" => {
            let d = attrs.get("d").map_or("", String::as_str);
            let path = parse_svg_path(d).unwrap_or_default();
            SvgNode::new(SvgNodeKind::Path(Box::new(path)))
        }
        "text" => {
            // Default XML whitespace handling: collapse runs of whitespace
            // (including the newlines/indentation of pretty-printed source)
            // to single spaces and trim, unless `xml:space="preserve"`.
            // Only XML whitespace collapses: a no-break space (U+00A0) is
            // content.
            //
            // A `<text>` nested in another `<text>` is not valid SVG and is
            // never drawn on its own (its characters are already part of the
            // outer element's content), so it gets no content of its own:
            // copying it at every level would multiply the document's size
            // by the nesting depth.
            let raw = if in_text {
                String::new()
            } else {
                collect_rendered_text(xml_node)
            };
            let content = if preserves_space(xml_node) {
                raw
            } else {
                raw.split([' ', '\t', '\n', '\r'])
                    .filter(|word| !word.is_empty())
                    .collect::<Vec<_>>()
                    .join(" ")
            };
            SvgNode::new(SvgNodeKind::Text(SvgText {
                x: hlen("x", "0"),
                y: vlen("y", "0"),
                content,
                font_family: attrs.get("font-family").cloned(),
                font_size: olen("font-size", "12"),
                font_weight: attrs
                    .get("font-weight")
                    .and_then(|w| crate::css::parse_font_weight(w))
                    .unwrap_or(400),
                text_anchor: match attrs.get("text-anchor").map(String::as_str) {
                    Some("middle") => TextAnchor::Middle,
                    Some("end") => TextAnchor::End,
                    _ => TextAnchor::Start,
                },
            }))
        }
        "image" => {
            let href = attrs
                .get("href")
                .or_else(|| attrs.get("xlink:href"))
                .cloned()
                .unwrap_or_default();
            SvgNode::new(SvgNodeKind::Image(SvgImage {
                x: hlen("x", "0"),
                y: vlen("y", "0"),
                width: hlen("width", "0"),
                height: vlen("height", "0"),
                href,
            }))
        }
        "defs" => SvgNode::new(SvgNodeKind::Defs),
        "clipPath" => {
            let id = attrs.get("id").cloned().unwrap_or_default();
            SvgNode::new(SvgNodeKind::ClipPath(id))
        }
        "linearGradient" => {
            let units = parse_gradient_units(attrs.get("gradientUnits").map(String::as_str));
            let glen = |k: &str, dflt: &str, t: LengthType| {
                gradient_length(attrs.get(k).map_or(dflt, String::as_str), units, lctx, t)
            };
            let gradient = SvgLinearGradient {
                x1: glen("x1", "0", LengthType::Horizontal),
                y1: glen("y1", "0", LengthType::Vertical),
                x2: glen("x2", "100%", LengthType::Horizontal),
                y2: glen("y2", "0", LengthType::Vertical),
                stops: collect_stops(xml_node),
                spread: parse_spread(attrs.get("spreadMethod").map(String::as_str)),
                units,
                transform: attrs
                    .get("gradientTransform")
                    .map_or(Matrix::IDENTITY, |s| parse_transform_str(s)),
            };
            SvgNode::new(SvgNodeKind::LinearGradient(gradient))
        }
        "radialGradient" => {
            let units = parse_gradient_units(attrs.get("gradientUnits").map(String::as_str));
            let glen = |k: &str, dflt: &str, t: LengthType| {
                gradient_length(attrs.get(k).map_or(dflt, String::as_str), units, lctx, t)
            };
            let cx = glen("cx", "50%", LengthType::Horizontal);
            let cy = glen("cy", "50%", LengthType::Vertical);
            let gradient = SvgRadialGradient {
                cx,
                cy,
                r: glen("r", "50%", LengthType::Other),
                fx: attrs.get("fx").map_or(cx, |s| {
                    gradient_length(s, units, lctx, LengthType::Horizontal)
                }),
                fy: attrs.get("fy").map_or(cy, |s| {
                    gradient_length(s, units, lctx, LengthType::Vertical)
                }),
                stops: collect_stops(xml_node),
                spread: parse_spread(attrs.get("spreadMethod").map(String::as_str)),
                units,
                transform: attrs
                    .get("gradientTransform")
                    .map_or(Matrix::IDENTITY, |s| parse_transform_str(s)),
            };
            SvgNode::new(SvgNodeKind::RadialGradient(gradient))
        }
        "use" => {
            let href = attrs
                .get("href")
                .or_else(|| attrs.get("xlink:href"))
                .cloned()
                .unwrap_or_default();
            SvgNode::new(SvgNodeKind::Use(href))
        }
        // Stops are consumed by their parent gradient; drop them here so
        // they don't appear as Unknown nodes in the rendered tree.
        "stop" => return None,
        _ => {
            // Elements without a typed node (`<mask>`, `<pattern>`,
            // `<filter>` and its primitives, `<symbol>`…) keep every
            // attribute so the renderer can read the ones it understands.
            let mut node = SvgNode::new(SvgNodeKind::Unknown(tag.to_string()));
            node.attributes.clone_from(&attrs);
            node
        }
    };

    apply_common_attrs(&mut node, &attrs);

    // A gradient may name a template gradient to take its stops from
    // (`href`, or the SVG 1.1 `xlink:href`); the renderer resolves it.
    if matches!(
        node.kind,
        SvgNodeKind::LinearGradient(_) | SvgNodeKind::RadialGradient(_)
    ) && let Some(href) = attrs.get("href").or_else(|| attrs.get("xlink:href"))
    {
        node.attributes
            .insert(GRADIENT_HREF_ATTR.to_string(), href.clone());
    }

    // Elements that establish (or size) a viewport keep the raw attributes
    // the renderer resolves at draw time, when the enclosing viewport is
    // known: a nested `<svg>` and a `<symbol>` their position, size and
    // viewBox; a `<use>` the size it gives an instantiated `<symbol>`; an
    // `<image>` how its picture is fitted into its rectangle.
    let kept_keys: &[&str] = match tag {
        "svg" | "symbol" => VIEWPORT_ATTRS,
        "use" => &["width", "height"],
        "image" => &["preserveAspectRatio"],
        // A `<clipPath>` the units its geometry is in.
        "clipPath" => &["clipPathUnits"],
        _ => &[],
    };
    for key in kept_keys {
        if let Some(v) = attrs.get(*key) {
            node.attributes.insert((*key).to_string(), v.clone());
        }
    }

    // Percentage lengths of the children of a nested `<svg>` / `<symbol>`
    // resolve against the viewport that element establishes: its viewBox
    // when it has one, else its own width/height (default 100%).
    let child_lctx = if matches!(tag, "svg" | "symbol") {
        attrs
            .get("viewBox")
            .and_then(|vb| parse_viewbox(vb))
            .filter(|vb| vb.width() > 0.0 && vb.height() > 0.0)
            .map_or_else(
                || LengthContext::new(hlen("width", "100%"), vlen("height", "100%")),
                |vb| LengthContext::new(vb.width(), vb.height()),
            )
    } else {
        lctx
    };

    // `<use x y>` applies an additional translate after the element's own
    // transform, before rendering the referenced content (SkSVGUse).
    if let SvgNodeKind::Use(_) = node.kind {
        let ux = hlen("x", "0");
        let uy = vlen("y", "0");
        if ux != 0.0 || uy != 0.0 {
            node.transform = node.transform.concat(&Matrix::translate(ux, uy));
        }
    }

    Some((node, child_lctx, true))
}

/// Apply common presentation attributes to a node.
fn apply_common_attrs(node: &mut SvgNode, attrs: &HashMap<String, String>) {
    node.id = attrs.get("id").cloned();

    if let Some(class) = attrs.get("class") {
        node.classes = class
            .split_whitespace()
            .map(std::string::ToString::to_string)
            .collect();
    }

    if let Some(transform) = attrs.get("transform") {
        node.transform = parse_transform_str(transform);
    }

    if let Some(fill) = attrs.get("fill") {
        node.fill = parse_paint(fill);
    }

    if let Some(stroke) = attrs.get("stroke") {
        node.stroke = parse_paint(stroke);
    }

    // An unparseable value (including `inherit`) leaves the property unset
    // so it flows from the parent.
    if let Some(sw) = attrs.get("stroke-width").and_then(|v| try_parse_length(v)) {
        node.stroke_width = Some(sw);
    }

    if let Some(color) = attrs.get("color") {
        // The `color` property feeds `currentColor`. `inherit` leaves it
        // unset so it flows from the parent presentation context.
        if !color.trim().eq_ignore_ascii_case("inherit") {
            node.color = parse_color(color);
        }
    }

    if let Some(fo) = attrs.get("fill-opacity") {
        node.fill_opacity = parse_opacity(fo);
    }

    if let Some(so) = attrs.get("stroke-opacity") {
        node.stroke_opacity = parse_opacity(so);
    }

    if let Some(opacity) = attrs.get("opacity").and_then(|v| parse_opacity(v)) {
        node.opacity = opacity;
    }

    // `SvgNode::visible` models `display` (not inherited; `none` removes the
    // whole subtree). The inherited `visibility` property is preserved in
    // `attributes` below and resolved by the renderer.
    if let Some(display) = attrs.get("display") {
        node.visible = display.trim() != "none";
    }

    // Preserve `style="..."` so css::apply_stylesheet can reapply inline
    // declarations after stylesheet rules.
    if let Some(style) = attrs.get("style") {
        node.attributes.insert("style".to_string(), style.clone());
    }

    // Preserve a handful of non-standard attributes that downstream code
    // reads directly. The CSS module stores the same keys on its own when
    // applying stroke-linecap / stroke-linejoin / etc. from stylesheets,
    // but inline attribute form needs a parser-side hook too.
    for key in [
        "stroke-linecap",
        "stroke-linejoin",
        "stroke-dasharray",
        "stroke-dashoffset",
        "fill-rule",
        "clip-path",
        "visibility",
        // Inherited by descendant `<text>` (see
        // `css::resolve_text_properties`) and written back by the exporter.
        "font-family",
        "font-size",
        "font-weight",
        "text-anchor",
        "xml:space",
        // Read by the renderer: masks, filters and the font query.
        "mask",
        "filter",
        "font-style",
    ] {
        if let Some(v) = attrs.get(key) {
            node.attributes.insert(key.to_string(), v.clone());
        }
    }
}

/// Collect `<stop>` children of a gradient element into `GradientStops`.
fn collect_stops(gradient: roxmltree::Node) -> Vec<GradientStop> {
    let mut stops = Vec::new();
    for child in gradient.children() {
        if !child.is_element() {
            continue;
        }
        if child.tag_name().name() != "stop" {
            continue;
        }
        let attrs = attrs_of(child);

        // Offset may be a plain number (0..1) or a percentage.
        let offset_str = attrs.get("offset").map_or("0", String::as_str);
        let offset = parse_length(offset_str).clamp(0.0, 1.0);

        // stop-color can live on the element or in a style attribute.
        let (stop_color, stop_opacity) = resolve_stop_style(&attrs);

        stops.push(GradientStop {
            offset,
            color: stop_color.unwrap_or(Color::BLACK),
            opacity: stop_opacity.unwrap_or(1.0),
        });
    }
    stops
}

/// Resolve a gradient coordinate. `objectBoundingBox` coordinates are
/// fractions of the bounding box (a percentage is that fraction);
/// `userSpaceOnUse` coordinates are user-space lengths whose percentages
/// resolve against the viewport.
fn gradient_length(s: &str, units: GradientUnits, lctx: LengthContext, t: LengthType) -> Scalar {
    match units {
        GradientUnits::ObjectBoundingBox => parse_length(s),
        GradientUnits::UserSpaceOnUse => lctx.resolve(s, t),
    }
}

fn resolve_stop_style(attrs: &HashMap<String, String>) -> (Option<Color>, Option<Scalar>) {
    let mut color = attrs.get("stop-color").and_then(|s| parse_color(s));
    let mut opacity = attrs.get("stop-opacity").and_then(|s| parse_opacity(s));

    if let Some(style) = attrs.get("style") {
        for decl in style.split(';') {
            let decl = decl.trim();
            if let Some((prop, val)) = decl.split_once(':') {
                let prop = prop.trim();
                let val = val.trim();
                // Style declarations override presentation attributes;
                // an unparseable value keeps the attribute's.
                match prop {
                    "stop-color" => {
                        color = parse_color(val).or(color);
                    }
                    "stop-opacity" => {
                        opacity = parse_opacity(val).or(opacity);
                    }
                    _ => {}
                }
            }
        }
    }

    (color, opacity)
}

fn parse_spread(s: Option<&str>) -> SpreadMethod {
    match s {
        Some("reflect") => SpreadMethod::Reflect,
        Some("repeat") => SpreadMethod::Repeat,
        _ => SpreadMethod::Pad,
    }
}

fn parse_gradient_units(s: Option<&str>) -> GradientUnits {
    match s {
        Some("userSpaceOnUse") => GradientUnits::UserSpaceOnUse,
        _ => GradientUnits::ObjectBoundingBox,
    }
}

/// Parse an SVG length value.
///
/// Recognises the unit suffixes defined by CSS Values 4. Viewport-relative
/// units (`vw`, `vh`, `vmin`, `vmax`) resolve against a 1000-unit-square
/// default viewport because the parser has no viewport context; the
/// renderer applies the real viewport transform separately via the
/// viewBox. Font-relative units (`em`, `rem`, `ex`, `ch`) assume a 16px
/// default font size — this matches browsers when no parent font is set.
/// Physical units (`cm`, `mm`, `in`, `pt`, `pc`) convert to CSS pixels at
/// 96dpi.
#[must_use]
pub fn parse_length(s: &str) -> Scalar {
    try_parse_length(s).unwrap_or(0.0)
}

/// Whether `s` is a length as `LengthContext::resolve` reads it (a number
/// with an optional unit, or a percentage), as opposed to a keyword such as
/// `auto` or junk that would read as 0.
fn is_length(s: &str) -> bool {
    try_parse_length(s).is_some()
}

/// Fallible form of [`parse_length`]: `None` for empty, unparseable or
/// non-finite input (Rust's float parser accepts `NaN`/`inf`, which are not
/// SVG numbers).
pub(crate) fn try_parse_length(s: &str) -> Option<Scalar> {
    // Strip optional trailing unit; anything else is treated as a plain
    // number in user units. Ordered longest-first so that `1rem` matches
    // `rem` before falling through to `em`.
    const UNITS: &[&str] = &[
        "vmin", "vmax", "rem", "px", "pt", "pc", "em", "ex", "ch", "vw", "vh", "cm", "mm", "in",
    ];

    let finite = |v: Scalar| v.is_finite().then_some(v);

    let s = s.trim();
    if s.is_empty() {
        return None;
    }

    // Percentage is a different beast: return as a fraction in [0,1].
    if let Some(stripped) = s.strip_suffix('%') {
        return finite(stripped.trim().parse::<Scalar>().ok()? / 100.0);
    }

    for unit in UNITS {
        if let Some(num) = s.strip_suffix(unit) {
            // The unit must follow the number directly: `5 px` is not a
            // length.
            let n: Scalar = num.parse().ok()?;
            return finite(match *unit {
                "pt" => n * 96.0 / 72.0,
                "pc" | "em" | "rem" => n * 16.0, // 1pc = 12pt = 16px
                "ex" | "ch" => n * 8.0,          // rough x-height/0-character-width approximation
                "vw" | "vh" | "vmin" | "vmax" => n * 10.0, // 1% of a 1000-unit viewport
                "cm" => n * 96.0 / 2.54,
                "mm" => n * 96.0 / 25.4,
                "in" => n * 96.0,
                _ => n, // "px" and unrecognized units pass through as-is
            });
        }
    }

    finite(s.parse().ok()?)
}

/// Parse an `<opacity-value>` (CSS Color 3 §3.2): a number or a percentage,
/// clamped to `[0, 1]`. Returns `None` for unparseable or non-finite input.
pub(crate) fn parse_opacity(s: &str) -> Option<Scalar> {
    let s = s.trim();
    let v = if let Some(pct) = s.strip_suffix('%') {
        pct.trim().parse::<Scalar>().ok()? / 100.0
    } else {
        s.parse::<Scalar>().ok()?
    };
    // `parse` accepts "NaN" and "inf", which CSS does not.
    v.is_finite().then(|| v.clamp(0.0, 1.0))
}

/// Which viewport dimension a percentage length resolves against
/// (`SkSVGLengthContext::LengthType`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum LengthType {
    /// Resolves against the viewport width (x, width, cx, rx, x1…).
    Horizontal,
    /// Resolves against the viewport height (y, height, cy, ry, y1…).
    Vertical,
    /// Resolves against the normalized diagonal
    /// `sqrt(w² + h²) / sqrt(2)` (r, stroke-width, font-size…).
    Other,
}

/// The viewport a length context resolves percentages against. Mirrors
/// `SkSVGLengthContext::fViewport` — the nearest establishing viewport,
/// which is the `viewBox` size when present, else the intrinsic width/height.
#[derive(Debug, Clone, Copy)]
pub(crate) struct LengthContext {
    /// Viewport width.
    pub vw: Scalar,
    /// Viewport height.
    pub vh: Scalar,
}

impl LengthContext {
    /// A context for a viewport of `vw` x `vh` user units.
    pub(crate) const fn new(vw: Scalar, vh: Scalar) -> Self {
        Self { vw, vh }
    }

    fn size_for_type(self, t: LengthType) -> Scalar {
        match t {
            LengthType::Horizontal => self.vw,
            LengthType::Vertical => self.vh,
            // https://www.w3.org/TR/SVG11/coords.html#Units_viewport_percentage
            LengthType::Other => (1.0 / std::f32::consts::SQRT_2) * self.vw.hypot(self.vh),
        }
    }

    /// Resolve a length string to user units. Percentages resolve against
    /// the viewport per `t`; all other units go through [`parse_length`].
    pub(crate) fn resolve(self, s: &str, t: LengthType) -> Scalar {
        let s = s.trim();
        if let Some(stripped) = s.strip_suffix('%') {
            let pct = stripped
                .trim()
                .parse::<Scalar>()
                .ok()
                .filter(|v| v.is_finite())
                .unwrap_or(0.0)
                / 100.0;
            return pct * self.size_for_type(t);
        }
        parse_length(s)
    }
}

/// Parse a `preserveAspectRatio` value (SVG 1.1 §7.8). Grammar:
/// `[defer] <align> [<meetOrSlice>]`. Unknown/malformed input falls back to
/// the initial `xMidYMid meet`.
pub(crate) fn parse_preserve_aspect_ratio(s: &str) -> PreserveAspectRatio {
    let mut tokens = s.split_whitespace().peekable();
    // Optional `defer` keyword (only meaningful on <image>, ignored here).
    if tokens.peek() == Some(&"defer") {
        tokens.next();
    }
    let align_tok = tokens.next().unwrap_or("xMidYMid");
    let align = match align_tok {
        "none" => None,
        "xMinYMin" => Some((AlignX::Min, AlignY::Min)),
        "xMidYMin" => Some((AlignX::Mid, AlignY::Min)),
        "xMaxYMin" => Some((AlignX::Max, AlignY::Min)),
        "xMinYMid" => Some((AlignX::Min, AlignY::Mid)),
        "xMaxYMid" => Some((AlignX::Max, AlignY::Mid)),
        "xMinYMax" => Some((AlignX::Min, AlignY::Max)),
        "xMidYMax" => Some((AlignX::Mid, AlignY::Max)),
        "xMaxYMax" => Some((AlignX::Max, AlignY::Max)),
        // "xMidYMid" and any unrecognized token fall back to the SVG default.
        _ => Some((AlignX::Mid, AlignY::Mid)),
    };
    let meet_or_slice = match tokens.next() {
        Some("slice") => MeetOrSlice::Slice,
        _ => MeetOrSlice::Meet,
    };
    PreserveAspectRatio {
        align,
        meet_or_slice,
    }
}

/// Scan a list of SVG numbers separated by whitespace and/or commas.
///
/// Follows the SVG number grammar, so adjacent numbers need no separator
/// when unambiguous (`10-5` is `10`, `-5`; `.5.5` is `.5`, `.5`). Bytes that
/// cannot start a number are skipped. Values that overflow `f32` are
/// returned as infinities for the caller to reject.
fn parse_number_list(s: &str) -> Vec<Scalar> {
    let bytes = s.as_bytes();
    let len = bytes.len();
    let mut out = Vec::new();
    let mut i = 0;
    while i < len {
        let start = i;
        if matches!(bytes[i], b'+' | b'-') {
            i += 1;
        }
        let mut digits = 0usize;
        while i < len && bytes[i].is_ascii_digit() {
            i += 1;
            digits += 1;
        }
        if i < len && bytes[i] == b'.' {
            i += 1;
            while i < len && bytes[i].is_ascii_digit() {
                i += 1;
                digits += 1;
            }
        }
        if digits == 0 {
            // Not a number here; skip one byte and rescan.
            i = start + 1;
            continue;
        }
        if i < len && matches!(bytes[i], b'e' | b'E') {
            let mut j = i + 1;
            if j < len && matches!(bytes[j], b'+' | b'-') {
                j += 1;
            }
            if j < len && bytes[j].is_ascii_digit() {
                while j < len && bytes[j].is_ascii_digit() {
                    j += 1;
                }
                i = j;
            }
        }
        // `start..i` spans ASCII bytes only, so both are char boundaries.
        if let Ok(v) = s[start..i].parse::<Scalar>() {
            out.push(v);
        }
    }
    out
}

/// Parse a viewBox attribute. Returns `None` unless it is exactly four
/// finite numbers.
pub(crate) fn parse_viewbox(s: &str) -> Option<Rect> {
    let parts = parse_number_list(s);
    if parts.len() == 4 && parts.iter().all(|v| v.is_finite()) {
        Some(Rect::from_xywh(parts[0], parts[1], parts[2], parts[3]))
    } else {
        None
    }
}

/// Parse points attribute (for polyline/polygon). Non-finite coordinates
/// are an error; the list is truncated at the first one.
fn parse_points(s: &str) -> Vec<Point> {
    let nums = parse_number_list(s);
    nums.as_chunks::<2>()
        .0
        .iter()
        .take_while(|c| c[0].is_finite() && c[1].is_finite())
        .map(|c| Point::new(c[0], c[1]))
        .collect()
}

/// Parse a paint value.
///
/// Implements the SVG `<paint>` grammar (SVG 1.1 §11.2): `none`,
/// `currentColor`, a `<color>`, or `url(#id) [<color> | none]` where the
/// trailing token is a fallback used when the referenced paint server is
/// missing. Returns `None` only for unparseable input so the caller leaves
/// the property inherited.
pub(crate) fn parse_paint(s: &str) -> Option<SvgPaint> {
    let s = s.trim();
    if s == "none" {
        Some(SvgPaint::None)
    } else if s.eq_ignore_ascii_case("currentcolor") {
        Some(SvgPaint::CurrentColor)
    } else if let Some(url_body) = s.strip_prefix("url(") {
        // Split the funciri from an optional fallback: `url(#id) red`.
        let close = url_body.find(')')?;
        let url = url_body[..close].trim_matches(|c| c == '"' || c == '\'');
        let fallback_str = url_body[close + 1..].trim();
        let fallback = if fallback_str.is_empty() || fallback_str == "none" {
            None
        } else if fallback_str.eq_ignore_ascii_case("currentcolor") {
            // Represent a currentColor fallback as black — a rare case; the
            // reference is normally present so this only matters when it is
            // not. Full currentColor-fallback resolution is out of scope.
            Some(Color::BLACK)
        } else {
            parse_color(fallback_str)
        };
        Some(SvgPaint::Url(url.to_string(), fallback))
    } else {
        parse_color(s).map(SvgPaint::Color)
    }
}

/// Parse a color value.
///
/// Supports `#rgb`, `#rgba`, `#rrggbb`, `#rrggbbaa`, `rgb()`, `rgba()`,
/// `hsl()`, `hsla()`, and the full X11 / CSS Color Level 3 named color
/// table. `currentColor` is *not* handled here (it is a paint keyword, see
/// [`parse_paint`]); this returns `None` for it.
pub(crate) fn parse_color(s: &str) -> Option<Color> {
    if s.trim().eq_ignore_ascii_case("currentcolor") {
        return None;
    }
    Color::from_css(s)
}

/// Parse a transform string (public for CSS module).
///
/// Accepts the SVG transform-list grammar: whitespace is allowed between a
/// function name and its parenthesis, and arguments may be separated by
/// whitespace, commas, or nothing where unambiguous (`translate(10-5)`).
/// A function with non-finite arguments or an unknown name contributes the
/// identity.
#[must_use]
pub fn parse_transform_str(s: &str) -> Matrix {
    let mut result = Matrix::IDENTITY;
    let mut rest = s;

    loop {
        rest = rest.trim_start_matches(|c: char| c.is_whitespace() || c == ',');
        let name_len = rest
            .find(|c: char| !c.is_ascii_alphabetic())
            .unwrap_or(rest.len());
        if name_len == 0 {
            // Skip one character of garbage (or stop at the end).
            let mut chars = rest.chars();
            if chars.next().is_none() {
                break;
            }
            rest = chars.as_str();
            continue;
        }
        let name = &rest[..name_len];
        rest = rest[name_len..].trim_start();
        let Some(after_paren) = rest.strip_prefix('(') else {
            continue;
        };
        let (args, tail) = after_paren.find(')').map_or((after_paren, ""), |i| {
            (&after_paren[..i], &after_paren[i + 1..])
        });
        rest = tail;

        let nums = parse_number_list(args);
        if nums.iter().any(|v| !v.is_finite()) {
            continue;
        }

        let transform = match name {
            "translate" => {
                let dx = nums.first().copied().unwrap_or(0.0);
                let dy = nums.get(1).copied().unwrap_or(0.0);
                Matrix::translate(dx, dy)
            }
            "scale" => {
                let sx = nums.first().copied().unwrap_or(1.0);
                let sy = nums.get(1).copied().unwrap_or(sx);
                Matrix::scale(sx, sy)
            }
            "rotate" => {
                let angle = nums.first().copied().unwrap_or(0.0);
                let radians = angle.to_radians();
                if nums.len() >= 3 {
                    let cx = nums[1];
                    let cy = nums[2];
                    Matrix::translate(cx, cy)
                        .concat(&Matrix::rotate(radians))
                        .concat(&Matrix::translate(-cx, -cy))
                } else {
                    Matrix::rotate(radians)
                }
            }
            "skewX" => {
                let angle = nums.first().copied().unwrap_or(0.0);
                Matrix::skew(angle.to_radians().tan(), 0.0)
            }
            "skewY" => {
                let angle = nums.first().copied().unwrap_or(0.0);
                Matrix::skew(0.0, angle.to_radians().tan())
            }
            "matrix" if nums.len() >= 6 => Matrix {
                values: [
                    nums[0], nums[2], nums[4], nums[1], nums[3], nums[5], 0.0, 0.0, 1.0,
                ],
            },
            _ => Matrix::IDENTITY,
        };

        // e.g. `skewX(90)`: a non-invertible, non-finite result is dropped.
        if transform.values.iter().all(|v| v.is_finite()) {
            result = result.concat(&transform);
        }
    }

    result
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[allow(
        clippy::float_cmp,
        reason = "exact test assertions against literals from unit-less/px-suffixed inputs"
    )]
    fn test_parse_length() {
        assert_eq!(parse_length("100"), 100.0);
        assert_eq!(parse_length("50px"), 50.0);
        assert!((parse_length("50%") - 0.5).abs() < 0.01);
        assert!((parse_length("1in") - 96.0).abs() < 0.01);
        assert!((parse_length("1cm") - 96.0 / 2.54).abs() < 0.01);
        assert!((parse_length("1em") - 16.0).abs() < 0.01);
        assert!((parse_length("1rem") - 16.0).abs() < 0.01);
    }

    #[test]
    fn test_parse_color() {
        assert_eq!(parse_color("#ff0000"), Some(Color::from_rgb(255, 0, 0)));
        assert_eq!(parse_color("#f00"), Some(Color::from_rgb(255, 0, 0)));
        assert_eq!(
            parse_color("rgb(255, 0, 0)"),
            Some(Color::from_rgb(255, 0, 0))
        );
        assert_eq!(parse_color("red"), Some(Color::from_rgb(255, 0, 0)));
        // Extended named colors.
        assert_eq!(
            parse_color("cornflowerblue"),
            Some(Color::from_rgb(100, 149, 237))
        );
        assert_eq!(
            parse_color("rebeccapurple"),
            Some(Color::from_rgb(102, 51, 153))
        );
        // 8-digit hex.
        assert_eq!(
            parse_color("#ff000080"),
            Some(Color::from_argb(128, 255, 0, 0))
        );
        // 4-digit hex.
        assert_eq!(parse_color("#f008"), Some(Color::from_argb(136, 255, 0, 0)));
        // HSL.
        let hsl_red = parse_color("hsl(0, 100%, 50%)").unwrap();
        assert_eq!(hsl_red.red(), 255);
        assert!(hsl_red.green() < 5);
        assert!(hsl_red.blue() < 5);
    }

    #[test]
    #[allow(
        clippy::float_cmp,
        reason = "exact test assertion against a literal parsed from fixed SVG text"
    )]
    fn test_parse_simple_svg() {
        let svg = r#"<svg width="100" height="100" xmlns="http://www.w3.org/2000/svg">
            <rect x="10" y="10" width="80" height="80" fill="red"/>
        </svg>"#;

        let dom = parse_svg(svg).unwrap();
        assert_eq!(dom.width, 100.0);
        assert_eq!(dom.height, 100.0);
        assert_eq!(dom.root.children.len(), 1);
    }

    #[test]
    fn test_parse_transform() {
        let m = parse_transform_str("translate(10, 20)");
        assert!((m.values[2] - 10.0).abs() < 0.01);
        assert!((m.values[5] - 20.0).abs() < 0.01);

        let m = parse_transform_str("scale(2)");
        assert!((m.values[0] - 2.0).abs() < 0.01);
        assert!((m.values[4] - 2.0).abs() < 0.01);
    }

    #[test]
    #[allow(
        clippy::float_cmp,
        reason = "exact test assertion against a literal parsed from a fixed font-size attribute"
    )]
    fn test_text_content_captured() {
        let svg = r#"<svg xmlns="http://www.w3.org/2000/svg" width="100" height="100">
            <text x="10" y="20" font-size="14">Hello, world!</text>
        </svg>"#;

        let dom = parse_svg(svg).unwrap();
        let text = &dom.root.children[0];
        if let SvgNodeKind::Text(t) = &text.kind {
            assert_eq!(t.content, "Hello, world!");
            assert_eq!(t.font_size, 14.0);
        } else {
            panic!("expected text node");
        }
    }

    #[test]
    fn test_xml_entities_decoded() {
        // roxmltree decodes entities for us; verify it reaches the text
        // field.
        let svg = r#"<svg xmlns="http://www.w3.org/2000/svg">
            <text x="0" y="20">AT&amp;T &lt;3</text>
        </svg>"#;

        let dom = parse_svg(svg).unwrap();
        if let SvgNodeKind::Text(t) = &dom.root.children[0].kind {
            assert_eq!(t.content, "AT&T <3");
        } else {
            panic!("expected text node");
        }
    }

    #[test]
    fn test_gradient_stops_parsed() {
        let svg = r#"<svg xmlns="http://www.w3.org/2000/svg">
          <defs>
            <linearGradient id="g">
              <stop offset="0" stop-color="red"/>
              <stop offset="0.5" stop-color="green" stop-opacity="0.5"/>
              <stop offset="100%" style="stop-color: blue"/>
            </linearGradient>
          </defs>
        </svg>"#;

        let dom = parse_svg(svg).unwrap();
        let gradient = dom.root.find_by_id("g").expect("gradient present");
        if let SvgNodeKind::LinearGradient(g) = &gradient.kind {
            assert_eq!(g.stops.len(), 3);
            assert_eq!(g.stops[0].color, Color::from_rgb(255, 0, 0));
            assert!((g.stops[1].opacity - 0.5).abs() < 0.001);
            assert_eq!(g.stops[2].color, Color::from_rgb(0, 0, 255));
            assert!((g.stops[2].offset - 1.0).abs() < 0.001);
        } else {
            panic!("expected linear gradient");
        }
    }

    #[test]
    fn test_style_element_populates_stylesheet() {
        let svg = r#"<svg xmlns="http://www.w3.org/2000/svg">
          <style>rect { fill: red; }</style>
          <rect x="0" y="0" width="10" height="10"/>
        </svg>"#;

        let dom = parse_svg(svg).unwrap();
        assert_eq!(dom.stylesheet.rules.len(), 1);
    }

    #[test]
    fn test_inline_style_preserved() {
        let svg = r#"<svg xmlns="http://www.w3.org/2000/svg">
          <rect x="0" y="0" width="10" height="10" style="fill: blue"/>
        </svg>"#;

        let dom = parse_svg(svg).unwrap();
        let rect = &dom.root.children[0];
        assert_eq!(
            rect.attributes.get("style").map(String::as_str),
            Some("fill: blue")
        );
    }

    #[test]
    #[allow(
        clippy::float_cmp,
        reason = "exact test assertions against literals parsed from fixed SVG attributes"
    )]
    fn test_image_parsed() {
        let svg = r#"<svg xmlns="http://www.w3.org/2000/svg">
          <image x="5" y="6" width="100" height="200" href="data:image/png;base64,AAAA"/>
        </svg>"#;
        let dom = parse_svg(svg).unwrap();
        if let SvgNodeKind::Image(img) = &dom.root.children[0].kind {
            assert_eq!(img.x, 5.0);
            assert_eq!(img.y, 6.0);
            assert_eq!(img.width, 100.0);
            assert_eq!(img.height, 200.0);
            assert!(img.href.starts_with("data:image/png;base64,"));
        } else {
            panic!("expected image node");
        }
    }

    #[test]
    fn test_percentage_length_resolves_against_viewport() {
        // width% resolves against viewport width, height% against height,
        // per SkSVGLengthContext (previously a raw 0..1 fraction).
        let svg = r#"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 200 100">
            <rect x="0" y="0" width="50%" height="50%"/>
        </svg>"#;
        let dom = parse_svg(svg).unwrap();
        if let SvgNodeKind::Rect(r) = &dom.root.children[0].kind {
            assert!(
                (r.width - 100.0).abs() < 0.01,
                "50% of 200, got {}",
                r.width
            );
            assert!(
                (r.height - 50.0).abs() < 0.01,
                "50% of 100, got {}",
                r.height
            );
        } else {
            panic!("expected rect");
        }
    }

    #[test]
    fn test_percentage_r_resolves_against_diagonal() {
        // circle r% resolves against the normalized diagonal
        // sqrt(w^2 + h^2)/sqrt(2). For 100x100 that is 100.
        let svg = r#"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 100">
            <circle cx="0" cy="0" r="50%"/>
        </svg>"#;
        let dom = parse_svg(svg).unwrap();
        if let SvgNodeKind::Circle(c) = &dom.root.children[0].kind {
            assert!(
                (c.r - 50.0).abs() < 0.01,
                "50% of 100 diagonal, got {}",
                c.r
            );
        } else {
            panic!("expected circle");
        }
    }

    #[test]
    fn test_length_context_diagonal() {
        // Non-square viewport: diagonal = sqrt(3^2+4^2)/sqrt(2) = 5/sqrt2.
        let ctx = LengthContext { vw: 3.0, vh: 4.0 };
        let expected = 5.0 / std::f32::consts::SQRT_2;
        assert!((ctx.resolve("100%", LengthType::Other) - expected).abs() < 0.001);
        assert!((ctx.resolve("100%", LengthType::Horizontal) - 3.0).abs() < 0.001);
        assert!((ctx.resolve("100%", LengthType::Vertical) - 4.0).abs() < 0.001);
    }

    #[test]
    fn test_parse_paint_currentcolor() {
        assert!(matches!(
            parse_paint("currentColor"),
            Some(SvgPaint::CurrentColor)
        ));
        assert!(matches!(
            parse_paint("currentcolor"),
            Some(SvgPaint::CurrentColor)
        ));
    }

    #[test]
    fn test_parse_paint_url_fallback() {
        // url(#id) <color> — fallback used when the reference is missing.
        match parse_paint("url(#grad) red") {
            Some(SvgPaint::Url(id, Some(color))) => {
                assert_eq!(id, "#grad");
                assert_eq!(color, Color::from_rgb(255, 0, 0));
            }
            other => panic!("expected url with fallback, got {other:?}"),
        }
        // No fallback.
        match parse_paint("url(#grad)") {
            Some(SvgPaint::Url(id, None)) => assert_eq!(id, "#grad"),
            other => panic!("expected url without fallback, got {other:?}"),
        }
        // Explicit `none` fallback.
        assert!(matches!(
            parse_paint("url(#grad) none"),
            Some(SvgPaint::Url(_, None))
        ));
    }

    #[test]
    fn test_parse_preserve_aspect_ratio() {
        assert_eq!(
            parse_preserve_aspect_ratio("none"),
            PreserveAspectRatio {
                align: None,
                meet_or_slice: MeetOrSlice::Meet
            }
        );
        assert_eq!(
            parse_preserve_aspect_ratio("xMinYMax slice"),
            PreserveAspectRatio {
                align: Some((AlignX::Min, AlignY::Max)),
                meet_or_slice: MeetOrSlice::Slice
            }
        );
        // Default when omitted.
        assert_eq!(
            PreserveAspectRatio::default(),
            PreserveAspectRatio {
                align: Some((AlignX::Mid, AlignY::Mid)),
                meet_or_slice: MeetOrSlice::Meet
            }
        );
        // Parsed from the root element.
        let svg = r#"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 10 10" preserveAspectRatio="xMaxYMin slice"/>"#;
        let dom = parse_svg(svg).unwrap();
        assert_eq!(
            dom.preserve_aspect_ratio,
            PreserveAspectRatio {
                align: Some((AlignX::Max, AlignY::Min)),
                meet_or_slice: MeetOrSlice::Slice
            }
        );
    }

    #[test]
    fn test_use_x_y_translation() {
        // <use x y> bakes a translate into the node transform.
        let svg = r##"<svg xmlns="http://www.w3.org/2000/svg">
            <use href="#r" x="10" y="20"/>
        </svg>"##;
        let dom = parse_svg(svg).unwrap();
        let use_node = &dom.root.children[0];
        assert!((use_node.transform.values[2] - 10.0).abs() < 0.01);
        assert!((use_node.transform.values[5] - 20.0).abs() < 0.01);
    }

    #[test]
    fn test_presentation_attrs_unset_by_default() {
        // A bare rect specifies no presentation properties: they must be
        // None so inheritance can supply them (the black-fill default lives
        // at the render root, not on the node).
        let svg = r#"<svg xmlns="http://www.w3.org/2000/svg">
            <rect x="0" y="0" width="10" height="10"/>
        </svg>"#;
        let dom = parse_svg(svg).unwrap();
        let rect = &dom.root.children[0];
        assert!(rect.fill.is_none());
        assert!(rect.stroke.is_none());
        assert!(rect.stroke_width.is_none());
    }

    #[test]
    fn test_fill_opacity_parsed_as_property() {
        let svg = r#"<svg xmlns="http://www.w3.org/2000/svg">
            <rect x="0" y="0" width="10" height="10" fill="red" fill-opacity="0.5"/>
        </svg>"#;
        let dom = parse_svg(svg).unwrap();
        let rect = &dom.root.children[0];
        assert!((rect.fill_opacity.unwrap() - 0.5).abs() < 0.001);
    }

    #[test]
    fn test_radial_gradient_stops() {
        let svg = r#"<svg xmlns="http://www.w3.org/2000/svg">
          <defs>
            <radialGradient id="rg" cx="50%" cy="50%" r="50%">
              <stop offset="0" stop-color="white"/>
              <stop offset="1" stop-color="black"/>
            </radialGradient>
          </defs>
        </svg>"#;
        let dom = parse_svg(svg).unwrap();
        let grad = dom.root.find_by_id("rg").unwrap();
        if let SvgNodeKind::RadialGradient(g) = &grad.kind {
            assert_eq!(g.stops.len(), 2);
        } else {
            panic!("expected radial gradient");
        }
    }

    #[test]
    fn test_doctype_accepted() {
        let svg = r#"<?xml version="1.0"?>
<!DOCTYPE svg PUBLIC "-//W3C//DTD SVG 1.1//EN" "http://www.w3.org/Graphics/SVG/1.1/DTD/svg11.dtd">
<svg xmlns="http://www.w3.org/2000/svg" width="10" height="10"><rect width="5" height="5"/></svg>"#;
        let dom = parse_svg(svg).expect("SVG 1.1 DOCTYPE must parse");
        assert_eq!(dom.root.children.len(), 1);
    }

    #[test]
    fn test_entity_bomb_rejected() {
        // DTDs are allowed, so entity expansion must stay bounded.
        let svg = r#"<!DOCTYPE svg [
<!ENTITY a "aaaaaaaaaa">
<!ENTITY b "&a;&a;&a;&a;&a;&a;&a;&a;&a;&a;">
<!ENTITY c "&b;&b;&b;&b;&b;&b;&b;&b;&b;&b;">
<!ENTITY d "&c;&c;&c;&c;&c;&c;&c;&c;&c;&c;">
<!ENTITY e "&d;&d;&d;&d;&d;&d;&d;&d;&d;&d;">
<!ENTITY f "&e;&e;&e;&e;&e;&e;&e;&e;&e;&e;">
<!ENTITY g "&f;&f;&f;&f;&f;&f;&f;&f;&f;&f;">
<!ENTITY h "&g;&g;&g;&g;&g;&g;&g;&g;&g;&g;">
]><svg xmlns="http://www.w3.org/2000/svg"><text>&h;</text></svg>"#;
        assert!(matches!(parse_svg(svg), Err(SvgError::XmlError(_))));
    }

    #[test]
    fn test_non_svg_root_rejected() {
        assert!(matches!(
            parse_svg("<html><body>not svg</body></html>"),
            Err(SvgError::Unsupported(_))
        ));
    }

    #[test]
    fn test_deep_nesting_rejected() {
        let nest = |n: usize| {
            format!(
                "<svg xmlns=\"http://www.w3.org/2000/svg\">{}<rect width=\"1\" height=\"1\"/>{}</svg>",
                "<g>".repeat(n),
                "</g>".repeat(n)
            )
        };
        // Used to overflow the stack in `build_node`.
        assert!(matches!(
            parse_svg(&nest(20_000)),
            Err(SvgError::Unsupported(_))
        ));
        // The rect sits at depth n + 1; the limit itself is accepted.
        assert!(parse_svg(&nest(MAX_NESTING_DEPTH - 1)).is_ok());
        assert!(parse_svg(&nest(MAX_NESTING_DEPTH)).is_err());
    }

    #[test]
    fn test_deepest_accepted_nesting_fits_the_parser_stack() {
        // Every level of the deepest document accepted fits the parser
        // thread's stack, for any element kind and in an unoptimized build
        // (CI runs this under the `dev-o0` profile): a dependent crate's
        // default `dev` profile compiles this crate at opt-level 0, where
        // the per-element locals used to make each level ~12 KiB and 180
        // levels aborted the process.
        let n = MAX_NESTING_DEPTH - 1;
        for tag in ["g", "svg", "text", "mask", "a"] {
            let svg = format!(
                "<svg xmlns=\"http://www.w3.org/2000/svg\">{}<rect width=\"1\" height=\"1\"/>{}</svg>",
                format!("<{tag} x=\"1\" width=\"50%\" fill=\"red\" opacity=\"0.5\">").repeat(n),
                format!("</{tag}>").repeat(n)
            );
            assert!(parse_svg(&svg).is_ok(), "{tag}");
        }
    }

    #[test]
    #[allow(
        clippy::float_cmp,
        reason = "exact test assertions against literals parsed from fixed SVG attributes"
    )]
    fn test_root_percentage_size() {
        // No viewBox: percentage of the 100-unit default, never the raw
        // 0..1 fraction (which made the view box 1x1).
        let dom =
            parse_svg(r#"<svg xmlns="http://www.w3.org/2000/svg" width="100%" height="50%"/>"#)
                .unwrap();
        assert_eq!(dom.width, 100.0);
        assert_eq!(dom.height, 50.0);
        assert_eq!(
            dom.root
                .attributes
                .get(ROOT_WIDTH_PERCENT_ATTR)
                .map(String::as_str),
            Some("100%")
        );
        // With a viewBox: percentage of the viewBox size.
        let dom = parse_svg(
            r#"<svg xmlns="http://www.w3.org/2000/svg" width="100%" height="100%" viewBox="0 0 300 200"/>"#,
        )
        .unwrap();
        assert_eq!(dom.width, 300.0);
        assert_eq!(dom.height, 200.0);
        // Absolute sizes carry no marker.
        let dom = parse_svg(r#"<svg xmlns="http://www.w3.org/2000/svg" width="10" height="10"/>"#)
            .unwrap();
        assert!(!dom.root.attributes.contains_key(ROOT_WIDTH_PERCENT_ATTR));
    }

    #[test]
    #[allow(
        clippy::float_cmp,
        reason = "exact test assertions against literals parsed from fixed SVG attributes"
    )]
    fn test_rect_radius_auto_resolution() {
        let svg = r#"<svg xmlns="http://www.w3.org/2000/svg">
            <rect width="100" height="50" rx="10"/>
            <rect width="100" height="50" ry="7"/>
            <rect width="100" height="50" rx="3" ry="4"/>
            <rect width="100" height="50"/>
        </svg>"#;
        let dom = parse_svg(svg).unwrap();
        let radii: Vec<(Scalar, Scalar)> = dom
            .root
            .children
            .iter()
            .map(|n| match &n.kind {
                SvgNodeKind::Rect(r) => (r.rx, r.ry),
                other => panic!("expected rect, got {other:?}"),
            })
            .collect();
        assert_eq!(
            radii,
            vec![(10.0, 10.0), (7.0, 7.0), (3.0, 4.0), (0.0, 0.0)]
        );
    }

    #[test]
    fn test_user_space_gradient_percentages_resolve_against_viewport() {
        let svg = r#"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 200 100">
          <linearGradient id="u" gradientUnits="userSpaceOnUse"/>
          <radialGradient id="r" gradientUnits="userSpaceOnUse"/>
          <linearGradient id="o"/>
        </svg>"#;
        let dom = parse_svg(svg).unwrap();
        match &dom.root.find_by_id("u").unwrap().kind {
            SvgNodeKind::LinearGradient(g) => {
                // Default x2="100%" spans the viewport, not 1 user unit.
                assert!((g.x2 - 200.0).abs() < 0.01, "x2 = {}", g.x2);
                assert!(g.x1.abs() < 0.01);
            }
            other => panic!("expected linear gradient, got {other:?}"),
        }
        match &dom.root.find_by_id("r").unwrap().kind {
            SvgNodeKind::RadialGradient(g) => {
                assert!((g.cx - 100.0).abs() < 0.01, "cx = {}", g.cx);
                assert!((g.cy - 50.0).abs() < 0.01, "cy = {}", g.cy);
                assert!((g.fx - 100.0).abs() < 0.01, "fx = {}", g.fx);
                assert!(g.r > 50.0, "r = {}", g.r);
            }
            other => panic!("expected radial gradient, got {other:?}"),
        }
        // objectBoundingBox keeps unit-square fractions.
        match &dom.root.find_by_id("o").unwrap().kind {
            SvgNodeKind::LinearGradient(g) => assert!((g.x2 - 1.0).abs() < 0.001),
            other => panic!("expected linear gradient, got {other:?}"),
        }
    }

    #[test]
    fn test_text_whitespace_normalized() {
        let svg = "<svg xmlns=\"http://www.w3.org/2000/svg\">
            <text>
                Hello,
                world!
            </text>
            <text xml:space=\"preserve\">  two  spaces  </text>
        </svg>";
        let dom = parse_svg(svg).unwrap();
        let contents: Vec<&str> = dom
            .root
            .children
            .iter()
            .map(|n| match &n.kind {
                SvgNodeKind::Text(t) => t.content.as_str(),
                other => panic!("expected text, got {other:?}"),
            })
            .collect();
        assert_eq!(contents, vec!["Hello, world!", "  two  spaces  "]);
    }

    #[test]
    fn test_transform_grammar_whitespace_and_separators() {
        let close = |m: Matrix, tx: Scalar, ty: Scalar| {
            (m.values[2] - tx).abs() < 0.01 && (m.values[5] - ty).abs() < 0.01
        };
        // Whitespace before the parenthesis.
        assert!(close(parse_transform_str("translate (10, 20)"), 10.0, 20.0));
        // No separator before a sign.
        assert!(close(parse_transform_str("translate(10-5)"), 10.0, -5.0));
        // Exponents and bare decimals.
        assert!(close(parse_transform_str("translate(1e1.5)"), 10.0, 0.5));
        // Lists separated by commas, or by nothing at all.
        assert!(close(
            parse_transform_str("translate(1,2),translate(3 4)translate(5,6)"),
            9.0,
            12.0
        ));
        // Non-finite arguments contribute the identity.
        assert!(parse_transform_str("translate(1e99, 0)").is_identity());
        assert!(parse_transform_str("scale(NaN)").is_identity());
    }

    #[test]
    #[allow(
        clippy::float_cmp,
        reason = "exact test assertions: rejected values fall back to literal 0.0"
    )]
    fn test_non_finite_values_rejected() {
        assert_eq!(parse_length("NaN"), 0.0);
        assert_eq!(parse_length("inf"), 0.0);
        assert_eq!(parse_length("infinitypx"), 0.0);
        assert_eq!(parse_length("1e99"), 0.0);
        assert!(try_parse_length("inherit").is_none());
        assert!(parse_viewbox("0 0 NaN 10").is_none());
        assert!(parse_viewbox("0 0 1e99 10").is_none());
        assert!(parse_viewbox("0,0,20,10").is_some());
        assert!(parse_opacity("NaN").is_none());
        assert_eq!(parse_points("1,2 3-4 5").len(), 2);

        let dom = parse_svg(
            r#"<svg xmlns="http://www.w3.org/2000/svg" width="inf" height="NaN"><rect opacity="NaN" stroke-width="inherit"/></svg>"#,
        )
        .unwrap();
        assert_eq!(dom.width, 0.0);
        assert_eq!(dom.height, 0.0);
        assert_eq!(dom.root.children[0].opacity, 1.0);
        assert!(dom.root.children[0].stroke_width.is_none());
    }

    #[test]
    fn test_visibility_and_display_are_separate() {
        let svg = r#"<svg xmlns="http://www.w3.org/2000/svg">
            <g visibility="hidden"><rect visibility="visible"/></g>
            <g display="none" visibility="visible"/>
        </svg>"#;
        let dom = parse_svg(svg).unwrap();
        let hidden = &dom.root.children[0];
        // `visibility` is inherited and overridable, so it must not remove
        // the subtree the way `display: none` does.
        assert!(hidden.visible);
        assert_eq!(
            hidden.attributes.get("visibility").map(String::as_str),
            Some("hidden")
        );
        assert!(!dom.root.children[1].visible);
    }

    #[test]
    fn test_stop_style_overrides_attribute_and_opacity_clamped() {
        let svg = r#"<svg xmlns="http://www.w3.org/2000/svg">
            <linearGradient id="g">
              <stop offset="0" stop-color="red" stop-opacity="5" style="stop-color: blue"/>
              <stop offset="1" stop-color="red" stop-opacity="50%" style="stop-color: bogus"/>
            </linearGradient>
        </svg>"#;
        let dom = parse_svg(svg).unwrap();
        let SvgNodeKind::LinearGradient(g) = &dom.root.find_by_id("g").unwrap().kind else {
            panic!("expected linear gradient");
        };
        assert_eq!(g.stops[0].color, Color::from_rgb(0, 0, 255));
        assert!((g.stops[0].opacity - 1.0).abs() < 0.001);
        assert_eq!(g.stops[1].color, Color::from_rgb(255, 0, 0));
        assert!((g.stops[1].opacity - 0.5).abs() < 0.001);
    }

    #[test]
    fn test_nesting_prescan_tokenizes_like_the_parser() {
        // Comments, CDATA, PIs and quoted `>` do not open elements.
        let doc = "<a><b/><c x='>' y=\"/>\"></c><!-- <d><d> --><![CDATA[<e><e>]]><?p <f>?></a>";
        assert_eq!(scan_nesting(doc, 2), NestingScan::Within);
        assert_eq!(scan_nesting(doc, 1), NestingScan::TooDeep);
        // A DOCTYPE with an internal subset (and an apostrophe in a
        // comment) is skipped as a unit.
        let doc = "<!DOCTYPE svg [<!-- don't --><!ENTITY a \"x > y\">]><svg><g/></svg>";
        assert_eq!(scan_nesting(doc, 1), NestingScan::Within);
        assert_eq!(scan_nesting(doc, 0), NestingScan::TooDeep);
        // Anything the XML parser would reject is reported as malformed,
        // never as "within the limit".
        for bad in [
            "<!DOCTYPE svg [<!ENTITY a 'x'>",
            "<a><b></a",
            "<a x=1/>",
            "<a><!x></a>",
            "<a/><b/>",
            "",
        ] {
            assert_eq!(scan_nesting(bad, 100), NestingScan::Malformed, "{bad:?}");
        }
        // The XML declaration and a BOM are part of the prolog.
        let doc = "\u{FEFF}<?xml version=\"1.0\" encoding='UTF-8'?>\n<!-- c --><a><b/></a>\n";
        assert_eq!(scan_nesting(doc, 1), NestingScan::Within);
    }

    #[test]
    fn test_markup_entity_detection() {
        assert!(declares_markup_entity(
            "<!DOCTYPE s [<!ENTITY a \"<g>\">]><s/>"
        ));
        assert!(declares_markup_entity(
            "<!DOCTYPE s [<!ENTITY a '<\u{e9}>'>]><s/>"
        ));
        assert!(declares_markup_entity(
            "<!DOCTYPE s [<!ENTITY % a \"x<\">]><s/>"
        ));
        // Character references to `<`, decimal and hexadecimal.
        for reference in ["&#60;", "&#060;", "&#x3c;", "&#x3C;", "&#x003c;"] {
            let doc = format!("<!DOCTYPE s [<!ENTITY a \"{reference}g>\">]><s/>");
            assert!(declares_markup_entity(&doc), "{reference}");
        }
        // Ordinary entities (Illustrator namespaces, text) are fine.
        assert!(!declares_markup_entity(
            "<!DOCTYPE s [<!ENTITY ns \"http://x/&#38;y\"><!ENTITY t 'a &gt; b &#62; c'>]><s a=\"&ns;\"/>"
        ));
        assert!(!declares_markup_entity("<s/>"));
    }

    /// `n` nested elements named `é` (a non-ASCII XML name).
    fn nested_non_ascii(n: usize) -> (String, String) {
        ("<\u{e9}>".repeat(n), "</\u{e9}>".repeat(n))
    }

    #[test]
    fn test_entity_markup_with_non_ascii_names_rejected() {
        // The old pre-scan only counted `<` followed by an ASCII letter in
        // entity values, so this reached the recursive XML parser and
        // overflowed its stack.
        let (open, close) = nested_non_ascii(20_000);
        let svg = format!("<!DOCTYPE svg [<!ENTITY a \"{open}{close}\">]><svg>&a;</svg>");
        assert!(matches!(parse_svg(&svg), Err(SvgError::Unsupported(_))));
        // Even a single element in an entity value is refused.
        let svg = "<!DOCTYPE svg [<!ENTITY a \"<g/>\">]><svg>&a;</svg>";
        assert!(matches!(parse_svg(svg), Err(SvgError::Unsupported(_))));
    }

    #[test]
    fn test_doctype_quote_desync_rejected() {
        // A lone quote in a declaration the XML parser ends at the first
        // `>` (or in a PI) used to make the pre-scan swallow the whole
        // document body as part of the DOCTYPE.
        let (open, close) = nested_non_ascii(20_000);
        for decl in ["<!ELEMENT x '>", "<?p ' ?>", "<!ATTLIST x y CDATA \">"] {
            let svg = format!("<!DOCTYPE svg [{decl}]><svg>{open}{close}</svg><!-- '\"] -->");
            assert_eq!(
                scan_nesting(&svg, MAX_NESTING_DEPTH + 1),
                NestingScan::TooDeep,
                "{decl}"
            );
            assert!(
                matches!(parse_svg(&svg), Err(SvgError::Unsupported(_))),
                "{decl}"
            );
        }
    }

    #[test]
    fn test_doctype_with_apostrophe_in_pi_accepted() {
        // Formerly rejected as "too deeply nested".
        let svg = "<!DOCTYPE svg [<?p it's ?><!ENTITY ns \"http://x\"><!ELEMENT x (#PCDATA)>]>\
                   <svg xmlns=\"http://www.w3.org/2000/svg\"><rect id=\"&ns;\" width=\"1\" height=\"1\"/></svg>";
        let dom = parse_svg(svg).expect("legitimate DOCTYPE must parse");
        assert_eq!(dom.root.children.len(), 1);
        assert_eq!(dom.root.children[0].id.as_deref(), Some("http://x"));
    }

    #[test]
    #[cfg(not(target_family = "wasm"))]
    fn test_parser_thread_survives_unscanned_deep_document() {
        // The backstop: even with the pre-scan bypassed entirely, nesting
        // far beyond the limit must come back as an error from the parser
        // thread (whose stack is sized for the tag count), not abort.
        let n = PARSER_STACK_MAX_LEVELS - 8;
        let svg = format!("<svg>{}{}</svg>", "<g>".repeat(n), "</g>".repeat(n));
        assert!(matches!(
            parse_document_guarded(&svg, false),
            Err(SvgError::Unsupported(_))
        ));
        assert_eq!(
            parser_stack_size("<svg/>"),
            PARSER_STACK_BASE + 2 * MAX_NESTING_DEPTH * PARSER_STACK_PER_LEVEL
        );
    }

    #[test]
    fn test_malformed_xml_still_reports_xml_error() {
        for bad in ["<svg><g></svg>", "<svg", "not xml", "<svg/><svg/>"] {
            assert!(
                matches!(parse_svg(bad), Err(SvgError::XmlError(_))),
                "{bad:?}"
            );
        }
    }

    #[test]
    fn test_text_keeps_no_break_spaces_and_skips_descriptions() {
        let svg = "<svg xmlns=\"http://www.w3.org/2000/svg\">\
            <text> A&#160;&#160;B \n C </text>\
            <text><title>tooltip</title>Shown<desc>hidden</desc> <tspan>too</tspan></text>\
            </svg>";
        let dom = parse_svg(svg).unwrap();
        let contents: Vec<&str> = dom
            .root
            .children
            .iter()
            .map(|n| match &n.kind {
                SvgNodeKind::Text(t) => t.content.as_str(),
                other => panic!("expected text, got {other:?}"),
            })
            .collect();
        assert_eq!(contents, vec!["A\u{a0}\u{a0}B C", "Shown too"]);
    }

    #[test]
    fn test_gradient_href_recorded() {
        let svg = r##"<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink">
            <linearGradient id="a"><stop offset="0" stop-color="red"/></linearGradient>
            <linearGradient id="b" xlink:href="#a"/>
            <radialGradient id="c" href="#b"/>
        </svg>"##;
        let dom = parse_svg(svg).unwrap();
        let href = |id: &str| {
            dom.root
                .find_by_id(id)
                .unwrap()
                .attributes
                .get(GRADIENT_HREF_ATTR)
                .cloned()
        };
        assert_eq!(href("a"), None);
        assert_eq!(href("b").as_deref(), Some("#a"));
        assert_eq!(href("c").as_deref(), Some("#b"));
    }

    #[test]
    fn test_entity_hidden_nesting_rejected() {
        // Markup inside an entity value is parsed (recursively) when the
        // entity is referenced; it must not bypass the nesting limit.
        let svg = format!(
            "<!DOCTYPE svg [<!ENTITY deep \"{}\">]><svg xmlns=\"http://www.w3.org/2000/svg\">&deep;</svg>",
            "<g>".repeat(20_000)
        );
        assert!(matches!(parse_svg(&svg), Err(SvgError::Unsupported(_))));
    }
    /// A run of `<!ENTITY` keywords with no whitespace used to make the
    /// entity pre-scan quadratic (each keyword scanned to the end of the
    /// document for the end of its "name"). The scan now examines a number
    /// of bytes linear in the document, whatever it contains.
    #[test]
    fn test_entity_prescan_is_linear() {
        let occurrences = 160_000;
        for filler in ["", "x", "x y", " a \"b\" ", " % n 'v'>"] {
            let body = format!("<!ENTITY{filler}").repeat(occurrences);
            let doc = format!("<svg xmlns=\"http://www.w3.org/2000/svg\"><!--{body}--></svg>");
            let (found, examined) = scan_entity_declarations(&doc);
            assert!(!found, "{filler:?}");
            assert!(
                examined <= doc.len(),
                "{filler:?}: examined {examined} bytes of {}",
                doc.len()
            );
        }
        // The flood is inside a comment, so the document is still valid.
        let doc = format!(
            "<svg xmlns=\"http://www.w3.org/2000/svg\"><!--{}--><rect/></svg>",
            "<!ENTITY".repeat(occurrences)
        );
        assert_eq!(parse_svg(&doc).unwrap().root.children.len(), 1);
    }

    /// The linear scan still finds every markup-bearing entity value.
    #[test]
    fn test_entity_prescan_still_detects_markup() {
        for (doc, expected) in [
            ("<!DOCTYPE svg [<!ENTITY a \"<g>\">]><svg/>", true),
            ("<!DOCTYPE svg [<!ENTITY a '&#60;g>'>]><svg/>", true),
            ("<!DOCTYPE svg [<!ENTITY a \"&#x3C;g\">]><svg/>", true),
            ("<!DOCTYPE svg [<!ENTITY % a \"x<y\">]><svg/>", true),
            (
                "<!DOCTYPE svg [<!ENTITY\ta\n'x' ><!ENTITY b \"<\">]><svg/>",
                true,
            ),
            // Unterminated value running into markup.
            ("<!DOCTYPE svg [<!ENTITY a \"x]><svg/>", true),
            (
                "<!DOCTYPE svg [<!ENTITY a \"plain &amp; simple\">]><svg/>",
                false,
            ),
            (
                "<!DOCTYPE svg [<!ENTITY a 'it\"s'><!ENTITY b \"x\">]><svg/>",
                false,
            ),
            ("<!DOCTYPE svg [<!ENTITY a SYSTEM \"x\">]><svg/>", false),
        ] {
            assert_eq!(declares_markup_entity(doc), expected, "{doc}");
        }
    }

    /// Nested viewport elements keep the raw attributes the renderer needs,
    /// and percentages inside them resolve against their own viewport.
    #[test]
    fn test_nested_viewport_attributes_and_lengths() {
        let svg = r##"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 200 100">
            <svg x="10%" y="5" width="50%" height="40" viewBox="0 0 20 10" overflow="visible">
                <rect width="50%" height="50%"/>
            </svg>
            <svg width="80" height="60"><rect width="50%" height="50%"/></svg>
            <symbol id="s" viewBox="0 0 8 4"><rect width="25%" height="100%"/></symbol>
            <use href="#s" width="30" height="20"/>
            <image width="1" height="1" preserveAspectRatio="none" href="x"/>
        </svg>"##;
        let dom = parse_svg(svg).unwrap();
        let kids = &dom.root.children;
        let attr = |n: &SvgNode, k: &str| n.attributes.get(k).cloned();
        assert_eq!(attr(&kids[0], "x").as_deref(), Some("10%"));
        assert_eq!(attr(&kids[0], "width").as_deref(), Some("50%"));
        assert_eq!(attr(&kids[0], "viewBox").as_deref(), Some("0 0 20 10"));
        assert_eq!(attr(&kids[0], "overflow").as_deref(), Some("visible"));
        assert_eq!(attr(&kids[3], "width").as_deref(), Some("30"));
        assert_eq!(
            attr(&kids[4], "preserveAspectRatio").as_deref(),
            Some("none")
        );
        let rect_size = |n: &SvgNode| match &n.children[0].kind {
            SvgNodeKind::Rect(r) => (r.width, r.height),
            other => panic!("expected rect, got {other:?}"),
        };
        // viewBox 20x10 -> 50% is 10 x 5.
        assert_eq!(rect_size(&kids[0]), (10.0, 5.0));
        // No viewBox: the element's own 80x60.
        assert_eq!(rect_size(&kids[1]), (40.0, 30.0));
        // Symbol viewBox 8x4.
        assert_eq!(rect_size(&kids[2]), (2.0, 4.0));
        // A rect elsewhere keeps no such attributes.
        assert_eq!(attr(&kids[0].children[0], "width"), None);
    }

    fn count_text_bytes(node: &SvgNode) -> usize {
        let own = match &node.kind {
            SvgNodeKind::Text(text) => text.content.len(),
            _ => 0,
        };
        own + node.children.iter().map(count_text_bytes).sum::<usize>()
    }

    /// `<text>` nested in `<text>` does not copy the shared character data
    /// at every level (an 8 MB document used to build a 2 GB DOM).
    #[test]
    fn test_nested_text_does_not_multiply_its_content() {
        let content = "x".repeat(100_000);
        let svg = format!(
            "<svg xmlns='http://www.w3.org/2000/svg'>{}{content}{}</svg>",
            "<text>".repeat(200),
            "</text>".repeat(200)
        );
        let dom = parse_svg(&svg).unwrap();
        assert_eq!(count_text_bytes(&dom.root), content.len());
        // The outermost element has the text.
        let SvgNodeKind::Text(outer) = &dom.root.children[0].kind else {
            panic!("expected text");
        };
        assert_eq!(outer.content.len(), content.len());
    }

    /// `xml:space` is inherited from ancestors and kept on the element.
    #[test]
    fn test_xml_space_is_inherited_and_kept() {
        let dom = parse_svg(
            "<svg xmlns='http://www.w3.org/2000/svg'><g xml:space='preserve'>\
             <text>  a   b </text><text xml:space='default'>  c   d </text></g>\
             <text>  e   f </text></svg>",
        )
        .unwrap();
        let content = |node: &SvgNode| match &node.kind {
            SvgNodeKind::Text(text) => text.content.clone(),
            _ => panic!("expected text"),
        };
        let group = &dom.root.children[0];
        assert_eq!(
            group.attributes.get("xml:space").map(String::as_str),
            Some("preserve")
        );
        assert_eq!(content(&group.children[0]), "  a   b ");
        assert_eq!(content(&group.children[1]), "c d");
        assert_eq!(content(&dom.root.children[1]), "e f");
    }
}
