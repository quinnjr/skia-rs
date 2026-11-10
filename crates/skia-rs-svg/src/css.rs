//! CSS parsing and styling support for SVG.
//!
//! This module provides CSS parsing and style application for SVG documents,
//! including support for:
//! - Inline styles (`style` attribute)
//! - Embedded stylesheets (`<style>` elements)
//! - Selectors: element, class, ID, descendant, multiple
//! - Cascading and specificity

use crate::dom::{MAX_NESTING_DEPTH, SvgDom, SvgNode, SvgPaint};
use skia_rs_core::{Matrix, Scalar};
use std::cell::Cell;
use std::collections::HashMap;
use std::sync::Arc;

/// Maximum number of rules kept from parsed CSS.
///
/// [`Stylesheet::parse`] stops adding rules once it has this many, and the
/// SVG parser applies the same cap to the merged `<style>` content of a
/// document. Real stylesheets have at most a few thousand rules.
pub const MAX_STYLESHEET_RULES: usize = 10_000;

/// Maximum number of selector evaluations in one [`apply_stylesheet`] call.
///
/// Rules are indexed by the tag, class or id their subject must
/// have, so only documents built to defeat the index (for example thousands
/// of universal rules over a huge tree) get near this; once it is spent the
/// remaining elements receive their inline `style` only.
pub const MAX_SELECTOR_EVALUATIONS: u64 = 20_000_000;

/// A CSS stylesheet containing multiple rules.
#[derive(Debug, Clone, Default)]
pub struct Stylesheet {
    /// CSS rules in order.
    pub rules: Vec<CssRule>,
}

impl Stylesheet {
    /// Create an empty stylesheet.
    #[must_use]
    pub const fn new() -> Self {
        Self { rules: Vec::new() }
    }

    /// Parse a CSS stylesheet from a string.
    ///
    /// Comments are stripped before parsing, at-rules (`@import`, `@media`,
    /// …) are skipped, and all selectors of a comma-separated selector list
    /// share a single copy of the rule's declarations. Selectors with more
    /// than [`MAX_SELECTOR_COMPOUNDS`] compound parts are dropped, as are
    /// all rules after the first [`MAX_STYLESHEET_RULES`].
    #[must_use]
    pub fn parse(css: &str) -> Self {
        let mut stylesheet = Self::new();
        let css = strip_css_comments(css);
        let mut rest = css.trim();

        while !rest.is_empty() && stylesheet.rules.len() < MAX_STYLESHEET_RULES {
            let brace = rest.find('{');

            // Statement at-rules (`@import url(x);`) end at the first `;`
            // that precedes any block. Only the text before that block is
            // searched, so a run of block at-rules stays linear.
            if rest.starts_with('@') {
                let prelude = &rest[..brace.unwrap_or(rest.len())];
                if let Some(semi) = prelude.find(';') {
                    rest = rest[semi + 1..].trim_start();
                    continue;
                }
            }

            let Some(open) = brace else {
                break;
            };
            let selector = rest[..open].trim();
            let body_start = open + 1;

            // Find the matching close brace (blocks may nest in at-rules).
            let mut depth: usize = 1;
            let mut end = None;
            for (i, c) in rest[body_start..].char_indices() {
                if c == '{' {
                    depth += 1;
                } else if c == '}' {
                    depth -= 1;
                    if depth == 0 {
                        end = Some(body_start + i);
                        break;
                    }
                }
            }
            let (body, next) = end.map_or((&rest[body_start..], ""), |e| {
                (&rest[body_start..e], &rest[e + 1..])
            });
            rest = next.trim_start();

            if selector.is_empty() || selector.starts_with('@') {
                continue;
            }

            // Parsed once; clones below share the same allocation.
            let declarations = parse_declarations(body);

            for sel in selector.split(',') {
                let sel = sel.trim();
                if sel.is_empty() {
                    continue;
                }
                if stylesheet.rules.len() >= MAX_STYLESHEET_RULES {
                    break;
                }
                if let Some(selector) = CssSelector::parse_checked(sel) {
                    stylesheet.rules.push(CssRule {
                        selector,
                        declarations: declarations.clone(),
                    });
                }
            }
        }

        stylesheet
    }

    /// Add a rule to the stylesheet.
    pub fn add_rule(&mut self, rule: CssRule) {
        self.rules.push(rule);
    }
}

/// A CSS rule with selector and declarations.
#[derive(Debug, Clone)]
pub struct CssRule {
    /// The selector for this rule.
    pub selector: CssSelector,
    /// Property declarations.
    pub declarations: StyleDeclarations,
}

/// A CSS selector.
#[derive(Debug, Clone)]
pub enum CssSelector {
    /// Universal selector (*).
    Universal,
    /// Element selector (e.g., rect, circle).
    Element(String),
    /// Class selector (e.g., .classname).
    Class(String),
    /// ID selector (e.g., #id).
    Id(String),
    /// Descendant selector (e.g., g rect).
    Descendant(Box<Self>, Box<Self>),
    /// Child selector (e.g., g > rect).
    Child(Box<Self>, Box<Self>),
    /// Multiple conditions (e.g., rect.classname).
    And(Vec<Self>),
}

impl CssSelector {
    /// Parse a selector string.
    ///
    /// Combinators are parsed iteratively into a left-nested tree, so
    /// `a > b c` is `Descendant(Child(a, b), c)`. Whitespace around `>` is
    /// optional. A selector with more than [`MAX_SELECTOR_COMPOUNDS`]
    /// compound parts yields a selector that matches nothing.
    #[must_use]
    pub fn parse(s: &str) -> Self {
        // Class names never contain whitespace, so this matches no node.
        Self::parse_checked(s).unwrap_or_else(|| Self::Class(" ".to_string()))
    }

    /// Like [`CssSelector::parse`] but returns `None` for selectors with
    /// more than [`MAX_SELECTOR_COMPOUNDS`] compound parts.
    pub(crate) fn parse_checked(s: &str) -> Option<Self> {
        let s = s.trim();

        // Split into compound selectors, remembering for each whether it
        // was introduced by a child combinator (`>`).
        let mut parts: Vec<(bool, &str)> = Vec::new();
        let mut child = false;
        let mut start: Option<usize> = None;
        for (i, c) in s.char_indices() {
            if c.is_whitespace() || c == '>' {
                if let Some(st) = start.take() {
                    parts.push((child, &s[st..i]));
                    child = false;
                    if parts.len() > MAX_SELECTOR_COMPOUNDS {
                        return None;
                    }
                }
                if c == '>' {
                    child = true;
                }
            } else if start.is_none() {
                start = Some(i);
            }
        }
        if let Some(st) = start {
            parts.push((child, &s[st..]));
        }
        if parts.len() > MAX_SELECTOR_COMPOUNDS {
            return None;
        }

        let mut acc: Option<Self> = None;
        for (is_child, text) in parts {
            let compound = parse_compound_selector(text);
            acc = Some(match acc {
                None => compound,
                Some(left) if is_child => Self::Child(Box::new(left), Box::new(compound)),
                Some(left) => Self::Descendant(Box::new(left), Box::new(compound)),
            });
        }
        Some(acc.unwrap_or(Self::Universal))
    }

    /// Calculate specificity (ID, class, element counts).
    #[must_use]
    pub fn specificity(&self) -> (u32, u32, u32) {
        match self {
            Self::Universal => (0, 0, 0),
            Self::Element(_) => (0, 0, 1),
            Self::Class(_) => (0, 1, 0),
            Self::Id(_) => (1, 0, 0),
            Self::Descendant(a, b) | Self::Child(a, b) => {
                let (id_a, class_a, elem_a) = a.specificity();
                let (id_b, class_b, elem_b) = b.specificity();
                (id_a + id_b, class_a + class_b, elem_a + elem_b)
            }
            Self::And(selectors) => {
                let mut id = 0;
                let mut class = 0;
                let mut elem = 0;
                for sel in selectors {
                    let (i, c, e) = sel.specificity();
                    id += i;
                    class += c;
                    elem += e;
                }
                (id, class, elem)
            }
        }
    }

    /// Check if this selector matches a node.
    ///
    /// `ancestors` is the chain of ancestors from the root down to the
    /// node's parent.
    #[must_use]
    pub fn matches(&self, node: &SvgNode, ancestors: &[&SvgNode]) -> bool {
        match self {
            Self::Universal => true,
            Self::Element(tag) => node_tag_name(node) == tag,
            Self::Class(class) => node.classes.contains(class),
            Self::Id(id) => node.id.as_deref() == Some(id.as_str()),
            Self::And(selectors) => selectors.iter().all(|s| s.matches(node, ancestors)),
            Self::Descendant(..) | Self::Child(..) => {
                let mut chain: Vec<&SvgNode> = Vec::with_capacity(ancestors.len() + 1);
                chain.extend_from_slice(ancestors);
                chain.push(node);
                self.match_chain(&chain).last().copied().unwrap_or(false)
            }
        }
    }

    /// For every element of `chain` (root first), whether this selector
    /// matches it with the preceding elements as its ancestors. Evaluating
    /// the whole chain at once keeps combinator matching linear in the chain
    /// length instead of backtracking.
    fn match_chain(&self, chain: &[&SvgNode]) -> Vec<bool> {
        match self {
            Self::Descendant(ancestor_sel, subject_sel) => {
                let left = ancestor_sel.match_chain(chain);
                let right = subject_sel.match_chain(chain);
                let mut seen = false;
                left.into_iter()
                    .zip(right)
                    .map(|(l, r)| {
                        let matched = seen && r;
                        seen |= l;
                        matched
                    })
                    .collect()
            }
            Self::Child(parent_sel, subject_sel) => {
                let left = parent_sel.match_chain(chain);
                let right = subject_sel.match_chain(chain);
                (0..chain.len())
                    .map(|j| j > 0 && left[j - 1] && right[j])
                    .collect()
            }
            _ => (0..chain.len())
                .map(|j| self.matches(chain[j], &chain[..j]))
                .collect(),
        }
    }
}

/// Maximum number of compound selectors (parts separated by combinators) in
/// one selector. Longer selectors are dropped; this bounds the depth of the
/// parsed selector tree.
pub const MAX_SELECTOR_COMPOUNDS: usize = 32;

/// Parse a compound selector such as `rect.classname#id`.
fn parse_compound_selector(s: &str) -> CssSelector {
    let mut selectors = Vec::new();
    let mut current = String::new();

    for c in s.chars() {
        match c {
            '.' | '#' => {
                if !current.is_empty() {
                    selectors.push(parse_simple_selector(&current));
                    current.clear();
                }
                current.push(c);
            }
            _ => current.push(c),
        }
    }

    if !current.is_empty() {
        selectors.push(parse_simple_selector(&current));
    }

    match selectors.len() {
        0 => CssSelector::Universal,
        1 => selectors.swap_remove(0),
        _ => CssSelector::And(selectors),
    }
}

/// Remove `/* ... */` comments, replacing each with a single space. An
/// unterminated comment swallows the rest of the input.
fn strip_css_comments(css: &str) -> String {
    let mut out = String::with_capacity(css.len());
    let mut rest = css;
    while let Some(start) = rest.find("/*") {
        out.push_str(&rest[..start]);
        out.push(' ');
        rest = rest[start + 2..]
            .find("*/")
            .map_or("", |end| &rest[start + 2 + end + 2..]);
    }
    out.push_str(rest);
    out
}

fn parse_simple_selector(s: &str) -> CssSelector {
    if s == "*" {
        CssSelector::Universal
    } else if let Some(class) = s.strip_prefix('.') {
        CssSelector::Class(class.to_string())
    } else if let Some(id) = s.strip_prefix('#') {
        CssSelector::Id(id.to_string())
    } else {
        CssSelector::Element(s.to_string())
    }
}

fn node_tag_name(node: &SvgNode) -> &str {
    use crate::dom::SvgNodeKind;
    match &node.kind {
        SvgNodeKind::Svg => "svg",
        SvgNodeKind::Group => "g",
        SvgNodeKind::Rect(_) => "rect",
        SvgNodeKind::Circle(_) => "circle",
        SvgNodeKind::Ellipse(_) => "ellipse",
        SvgNodeKind::Line(_) => "line",
        SvgNodeKind::Polyline(_) => "polyline",
        SvgNodeKind::Polygon(_) => "polygon",
        SvgNodeKind::Path(_) => "path",
        SvgNodeKind::Text(_) => "text",
        SvgNodeKind::Image(_) => "image",
        SvgNodeKind::Use(_) => "use",
        SvgNodeKind::Defs => "defs",
        SvgNodeKind::LinearGradient(_) => "linearGradient",
        SvgNodeKind::RadialGradient(_) => "radialGradient",
        SvgNodeKind::ClipPath(_) => "clipPath",
        SvgNodeKind::Unknown(name) => name,
    }
}

/// Style declarations (property-value pairs).
///
/// Declarations are kept in **document order** rather than in a `HashMap`,
/// because CSS cascade within a block is order-dependent (a later
/// declaration of the same property wins, and dependent properties such as
/// `fill` / `fill-opacity` must apply in source order). A repeated property
/// updates in place so "last wins" holds without duplicating entries.
#[derive(Debug, Clone, Default)]
pub struct StyleDeclarations {
    /// Shared so that the rules produced by a comma-separated selector list
    /// do not each hold a deep copy. `None` is the empty list.
    decls: Option<Arc<Vec<(String, String)>>>,
}

impl StyleDeclarations {
    /// Create an empty declaration list.
    #[must_use]
    pub const fn new() -> Self {
        Self { decls: None }
    }

    fn as_slice(&self) -> &[(String, String)] {
        self.decls.as_deref().map_or(&[], Vec::as_slice)
    }

    /// Insert or overwrite a property, preserving first-seen order.
    pub fn insert(&mut self, property: String, value: String) {
        let decls = Arc::make_mut(self.decls.get_or_insert_with(Arc::default));
        if let Some(entry) = decls.iter_mut().find(|(p, _)| *p == property) {
            entry.1 = value;
        } else {
            decls.push((property, value));
        }
    }

    /// Look up a property's value.
    #[must_use]
    pub fn get(&self, property: &str) -> Option<&String> {
        self.as_slice()
            .iter()
            .find(|(p, _)| p == property)
            .map(|(_, v)| v)
    }

    /// Iterate declarations in document order.
    pub fn iter(&self) -> impl Iterator<Item = (&String, &String)> {
        self.as_slice().iter().map(|(p, v)| (p, v))
    }

    /// Number of declarations.
    #[must_use]
    pub fn len(&self) -> usize {
        self.as_slice().len()
    }

    /// Whether there are no declarations.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.as_slice().is_empty()
    }
}

/// Parse CSS declarations from a string, preserving document order.
///
/// Comments are ignored and a trailing `!important` is stripped from values
/// (importance itself is not modelled).
#[must_use]
pub fn parse_declarations(s: &str) -> StyleDeclarations {
    // Built with a name → position map so a block with very many distinct
    // properties stays linear (`StyleDeclarations::insert` scans).
    let mut ordered: Vec<(String, String)> = Vec::new();
    let mut positions: HashMap<String, usize> = HashMap::new();

    let stripped;
    let s = if s.contains("/*") {
        stripped = strip_css_comments(s);
        stripped.as_str()
    } else {
        s
    };

    for decl in s.split(';') {
        let decl = decl.trim();
        if decl.is_empty() {
            continue;
        }

        if let Some((property, value)) = decl.split_once(':') {
            let property = property.trim().to_string();
            let value = value.trim();
            let value = value
                .strip_suffix("!important")
                .map_or(value, str::trim_end)
                .to_string();
            if let Some(&at) = positions.get(&property) {
                ordered[at].1 = value;
            } else {
                positions.insert(property.clone(), ordered.len());
                ordered.push((property, value));
            }
        }
    }

    StyleDeclarations {
        decls: (!ordered.is_empty()).then(|| Arc::new(ordered)),
    }
}

/// Parse an inline style attribute.
#[must_use]
pub fn parse_inline_style(style: &str) -> StyleDeclarations {
    parse_declarations(style)
}

/// The key a selector's subject (rightmost compound) can be indexed under:
/// an element can only match the selector if it has that id, class or tag.
enum SubjectKey<'a> {
    Id(&'a str),
    Class(&'a str),
    Tag(&'a str),
    /// No usable key (universal selector): every element is a candidate.
    Any,
}

fn subject_key(selector: &CssSelector) -> SubjectKey<'_> {
    match selector {
        CssSelector::Universal => SubjectKey::Any,
        CssSelector::Element(tag) => SubjectKey::Tag(tag),
        CssSelector::Class(class) => SubjectKey::Class(class),
        CssSelector::Id(id) => SubjectKey::Id(id),
        CssSelector::Descendant(_, subject) | CssSelector::Child(_, subject) => {
            subject_key(subject)
        }
        CssSelector::And(parts) => {
            // Most selective first: id, then class, then tag.
            let rank = |key: &SubjectKey<'_>| match key {
                SubjectKey::Id(_) => 3,
                SubjectKey::Class(_) => 2,
                SubjectKey::Tag(_) => 1,
                SubjectKey::Any => 0,
            };
            let mut best = SubjectKey::Any;
            for part in parts {
                let key = subject_key(part);
                if rank(&key) > rank(&best) {
                    best = key;
                }
            }
            best
        }
    }
}

/// Rules of a stylesheet grouped by [`SubjectKey`], each with its position
/// in the sheet (for source-order tie-breaking) and specificity.
struct RuleIndex<'a> {
    rules: &'a [CssRule],
    specificity: Vec<(u32, u32, u32)>,
    by_id: HashMap<&'a str, Vec<usize>>,
    by_class: HashMap<&'a str, Vec<usize>>,
    by_tag: HashMap<&'a str, Vec<usize>>,
    any: Vec<usize>,
    /// Remaining selector evaluations (see [`MAX_SELECTOR_EVALUATIONS`]).
    budget: Cell<u64>,
}

impl<'a> RuleIndex<'a> {
    fn new(stylesheet: &'a Stylesheet) -> Self {
        let mut index = Self {
            rules: &stylesheet.rules,
            specificity: Vec::with_capacity(stylesheet.rules.len()),
            by_id: HashMap::new(),
            by_class: HashMap::new(),
            by_tag: HashMap::new(),
            any: Vec::new(),
            budget: Cell::new(MAX_SELECTOR_EVALUATIONS),
        };
        for (i, rule) in stylesheet.rules.iter().enumerate() {
            index.specificity.push(rule.selector.specificity());
            match subject_key(&rule.selector) {
                SubjectKey::Id(id) => index.by_id.entry(id).or_default().push(i),
                SubjectKey::Class(class) => index.by_class.entry(class).or_default().push(i),
                SubjectKey::Tag(tag) => index.by_tag.entry(tag).or_default().push(i),
                SubjectKey::Any => index.any.push(i),
            }
        }
        index
    }

    /// Positions of the rules matching `node`, in cascade order (ascending
    /// specificity, then source order).
    fn matching(&self, node: &SvgNode, ancestors: &[&SvgNode]) -> Vec<usize> {
        let mut candidates: Vec<&[usize]> = vec![&self.any];
        if let Some(list) = self.by_tag.get(node_tag_name(node)) {
            candidates.push(list);
        }
        if let Some(list) = node.id.as_deref().and_then(|id| self.by_id.get(id)) {
            candidates.push(list);
        }
        // A class repeated in the attribute must not apply its rules twice.
        let mut seen: Vec<&str> = Vec::new();
        for class in &node.classes {
            if seen.contains(&class.as_str()) {
                continue;
            }
            seen.push(class);
            if let Some(list) = self.by_class.get(class.as_str()) {
                candidates.push(list);
            }
        }

        let mut matched: Vec<usize> = Vec::new();
        for &i in candidates.into_iter().flatten() {
            let left = self.budget.get();
            if left == 0 {
                break;
            }
            self.budget.set(left - 1);
            if self.rules[i].selector.matches(node, ancestors) {
                matched.push(i);
            }
        }
        matched.sort_unstable_by_key(|&i| (self.specificity[i], i));
        matched
    }
}

/// Apply a stylesheet to an SVG DOM.
///
/// Every element gets the declarations of the rules matching it (in cascade
/// order) and then those of its inline `style` attribute. The work is
/// bounded by [`MAX_SELECTOR_EVALUATIONS`].
pub fn apply_stylesheet(dom: &mut SvgDom, stylesheet: &Stylesheet) {
    let index = RuleIndex::new(stylesheet);
    apply_stylesheet_to_node(&mut dom.root, &index, &[]);
}

fn apply_stylesheet_to_node(node: &mut SvgNode, index: &RuleIndex<'_>, ancestors: &[&SvgNode]) {
    // Apply the matching rules' declarations in cascade order.
    for i in index.matching(node, ancestors) {
        apply_declarations_to_node(node, &index.rules[i].declarations);
    }

    // Also parse and apply inline style attribute if present
    if let Some(style) = node.attributes.get("style").cloned() {
        let inline_decls = parse_inline_style(&style);
        apply_declarations_to_node(node, &inline_decls);
    }

    // Bound the recursion for programmatically built, very deep DOMs.
    if ancestors.len() >= MAX_NESTING_DEPTH {
        return;
    }

    // Detach the children so they can be mutated while this node is
    // borrowed (shared) as their ancestor. Selector matching never looks at
    // an ancestor's children.
    let mut children = std::mem::take(&mut node.children);
    {
        let mut chain: Vec<&SvgNode> = Vec::with_capacity(ancestors.len() + 1);
        chain.extend_from_slice(ancestors);
        chain.push(&*node);
        for child in &mut children {
            apply_stylesheet_to_node(child, index, &chain);
        }
    }
    node.children = children;
}

fn apply_declarations_to_node(node: &mut SvgNode, declarations: &StyleDeclarations) {
    for (property, value) in declarations.iter() {
        apply_style_property(node, property, value);
    }
}

/// Apply a single style property to a node.
///
/// A value that fails to parse is ignored (the node keeps its previous
/// value), per CSS error handling. `inherit` resets an inherited property to
/// "unspecified" so it flows from the parent.
pub fn apply_style_property(node: &mut SvgNode, property: &str, value: &str) {
    let value = value.trim();
    let inherit = value.eq_ignore_ascii_case("inherit");
    match property {
        "fill" => {
            if inherit {
                node.fill = None;
            } else if let Some(paint) = parse_css_paint(value) {
                node.fill = Some(paint);
            }
        }
        "stroke" => {
            if inherit {
                node.stroke = None;
            } else if let Some(paint) = parse_css_paint(value) {
                node.stroke = Some(paint);
            }
        }
        "stroke-width" => {
            if inherit {
                node.stroke_width = None;
            } else if let Some(width) = crate::parser::try_parse_length(value) {
                node.stroke_width = Some(width);
            }
        }
        "color" => {
            if inherit {
                node.color = None;
            } else if let Some(color) = crate::parser::parse_color(value) {
                node.color = Some(color);
            }
        }
        "opacity" => {
            if let Some(opacity) = parse_opacity_value(value) {
                node.opacity = opacity;
            }
        }
        "fill-opacity" => {
            // Fill opacity is an independent inherited property that
            // multiplies into the fill paint alpha at render time — it does
            // not mutate the fill color.
            if inherit {
                node.fill_opacity = None;
            } else if let Some(opacity) = parse_opacity_value(value) {
                node.fill_opacity = Some(opacity);
            }
        }
        "stroke-opacity" => {
            if inherit {
                node.stroke_opacity = None;
            } else if let Some(opacity) = parse_opacity_value(value) {
                node.stroke_opacity = Some(opacity);
            }
        }
        "display" => {
            // `SvgNode::visible` models `display`: `none` removes the
            // element and its subtree from rendering.
            node.visible = value != "none";
        }
        "transform" => {
            node.transform = parse_css_transform(value);
        }
        "font-family" => {
            if let crate::dom::SvgNodeKind::Text(ref mut text) = node.kind {
                text.font_family = Some(value.trim_matches('"').trim_matches('\'').to_string());
            }
        }
        "font-size" => {
            if let crate::dom::SvgNodeKind::Text(ref mut text) = node.kind {
                if let Some(size) = crate::parser::try_parse_length(value) {
                    text.font_size = size;
                }
            }
        }
        "font-weight" => {
            if let crate::dom::SvgNodeKind::Text(ref mut text) = node.kind {
                text.font_weight = match value {
                    "normal" => 400,
                    "bold" => 700,
                    "lighter" => 300,
                    "bolder" => 800,
                    _ => value.parse().unwrap_or(400),
                };
            }
        }
        "text-anchor" => {
            if let crate::dom::SvgNodeKind::Text(ref mut text) = node.kind {
                text.text_anchor = match value {
                    "middle" => crate::dom::TextAnchor::Middle,
                    "end" => crate::dom::TextAnchor::End,
                    _ => crate::dom::TextAnchor::Start,
                };
            }
        }
        _ => {
            // Everything else (including the inherited `visibility`,
            // `fill-rule` and the `stroke-*` geometry properties, which the
            // renderer reads from here) is stored in attributes.
            node.attributes
                .insert(property.to_string(), value.to_string());
        }
    }
}

fn parse_css_paint(s: &str) -> Option<SvgPaint> {
    let s = s.trim();
    if s == "transparent" {
        return Some(SvgPaint::None);
    }
    // Reuse the SVG `<paint>` grammar (none / currentColor / color /
    // url(#id) fallback) so CSS and presentation attributes agree.
    crate::parser::parse_paint(s)
}

/// Parse an `<opacity-value>` (number or percentage) clamped to `[0, 1]`.
fn parse_opacity_value(s: &str) -> Option<Scalar> {
    crate::parser::parse_opacity(s)
}

fn parse_css_transform(s: &str) -> Matrix {
    // Reuse the transform parser from the parser module
    crate::parser::parse_transform_str(s)
}

/// Extract embedded stylesheets from an SVG DOM.
#[must_use]
pub fn extract_stylesheets(dom: &SvgDom) -> Stylesheet {
    let mut stylesheet = Stylesheet::new();
    extract_stylesheets_from_node(&dom.root, &mut stylesheet);
    stylesheet
}

fn extract_stylesheets_from_node(node: &SvgNode, stylesheet: &mut Stylesheet) {
    // Check for style element content
    if let crate::dom::SvgNodeKind::Unknown(tag) = &node.kind {
        if tag == "style" {
            if let Some(content) = node.attributes.get("__text_content") {
                let parsed = Stylesheet::parse(content);
                stylesheet.rules.extend(parsed.rules);
            }
        }
    }

    for child in &node.children {
        extract_stylesheets_from_node(child, stylesheet);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::parser::parse_color as parse_css_color;
    use skia_rs_core::Color;

    #[test]
    fn test_parse_css_color() {
        assert_eq!(parse_css_color("#ff0000"), Some(Color::from_rgb(255, 0, 0)));
        assert_eq!(parse_css_color("#f00"), Some(Color::from_rgb(255, 0, 0)));
        assert_eq!(parse_css_color("red"), Some(Color::from_rgb(255, 0, 0)));
        assert_eq!(
            parse_css_color("rgb(255, 128, 0)"),
            Some(Color::from_rgb(255, 128, 0))
        );
    }

    #[test]
    fn test_parse_declarations() {
        let decls = parse_declarations("fill: red; stroke: blue; stroke-width: 2px");
        assert_eq!(decls.get("fill"), Some(&"red".to_string()));
        assert_eq!(decls.get("stroke"), Some(&"blue".to_string()));
        assert_eq!(decls.get("stroke-width"), Some(&"2px".to_string()));
    }

    #[test]
    fn test_declarations_preserve_document_order() {
        // Order must be deterministic (document order), not HashMap iteration
        // order. A repeated property keeps its first position but takes the
        // last value ("last wins").
        let decls = parse_declarations("fill: red; stroke: blue; fill: green");
        let order: Vec<&str> = decls.iter().map(|(p, _)| p.as_str()).collect();
        assert_eq!(order, vec!["fill", "stroke"]);
        assert_eq!(decls.get("fill"), Some(&"green".to_string()));
    }

    #[test]
    fn test_fill_opacity_is_independent_property() {
        // fill-opacity sets the node property and does NOT mutate the fill
        // color; the two are combined at render time.
        use crate::dom::{SvgNode, SvgNodeKind, SvgRect};
        let mut node = SvgNode::new(SvgNodeKind::Rect(SvgRect::default()));
        apply_style_property(&mut node, "fill", "red");
        apply_style_property(&mut node, "fill-opacity", "0.25");
        assert!(matches!(
            node.fill,
            Some(SvgPaint::Color(c)) if c == Color::from_rgb(255, 0, 0)
        ));
        assert!((node.fill_opacity.unwrap() - 0.25).abs() < 0.001);
    }

    #[test]
    fn test_css_currentcolor_paint() {
        use crate::dom::{SvgNode, SvgNodeKind, SvgRect};
        let mut node = SvgNode::new(SvgNodeKind::Rect(SvgRect::default()));
        apply_style_property(&mut node, "fill", "currentColor");
        assert!(matches!(node.fill, Some(SvgPaint::CurrentColor)));
    }

    #[test]
    fn test_parse_stylesheet() {
        let css = r"
            rect { fill: red; }
            .highlight { stroke: yellow; }
            #main { opacity: 0.5; }
        ";

        let stylesheet = Stylesheet::parse(css);
        assert_eq!(stylesheet.rules.len(), 3);
    }

    #[test]
    fn test_selector_parse() {
        assert!(matches!(
            CssSelector::parse("rect"),
            CssSelector::Element(_)
        ));
        assert!(matches!(
            CssSelector::parse(".class"),
            CssSelector::Class(_)
        ));
        assert!(matches!(CssSelector::parse("#id"), CssSelector::Id(_)));
    }

    #[test]
    fn test_selector_specificity() {
        let elem = CssSelector::parse("rect");
        let class = CssSelector::parse(".highlight");
        let id = CssSelector::parse("#main");

        assert_eq!(elem.specificity(), (0, 0, 1));
        assert_eq!(class.specificity(), (0, 1, 0));
        assert_eq!(id.specificity(), (1, 0, 0));
    }

    #[test]
    fn test_descendant_selector() {
        let sel = CssSelector::parse("g rect");
        assert!(matches!(sel, CssSelector::Descendant(_, _)));
    }

    #[test]
    fn test_hsl_color() {
        let color = parse_css_color("hsl(0, 100%, 50%)").unwrap();
        // Should be red
        assert_eq!(color.red(), 255);
        assert!(color.green() < 10);
        assert!(color.blue() < 10);
    }

    #[test]
    fn test_apply_stylesheet_to_dom() {
        // Verify that apply_stylesheet actually modifies a DOM node's
        // resolved style based on a matching class selector.
        use crate::dom::{SvgDom, SvgNode, SvgNodeKind, SvgPaint, SvgRect};

        let mut dom = SvgDom::new();
        dom.width = 50.0;
        dom.height = 50.0;

        let mut rect = SvgNode::new(SvgNodeKind::Rect(SvgRect {
            x: 0.0,
            y: 0.0,
            width: 50.0,
            height: 50.0,
            rx: 0.0,
            ry: 0.0,
        }));
        rect.classes.push("accent".to_string());
        // Default fill is black; the stylesheet should overwrite it to
        // red.
        rect.fill = Some(SvgPaint::Color(Color::BLACK));
        dom.root.add_child(rect);

        let sheet = Stylesheet::parse(".accent { fill: #ff0000; opacity: 0.5; }");
        apply_stylesheet(&mut dom, &sheet);

        let styled = &dom.root.children[0];
        assert!(matches!(
            styled.fill,
            Some(SvgPaint::Color(c)) if c == Color::from_rgb(255, 0, 0)
        ));
        assert!((styled.opacity - 0.5).abs() < 0.001);
    }

    #[test]
    fn test_apply_stylesheet_inline_overrides_rule() {
        // Inline styles are applied after selector-matched rules, so
        // they win even over a more specific id selector in the sheet.
        use crate::dom::{SvgDom, SvgNode, SvgNodeKind, SvgPaint, SvgRect};

        let mut dom = SvgDom::new();
        let mut rect = SvgNode::new(SvgNodeKind::Rect(SvgRect::default()));
        rect.id = Some("hero".to_string());
        rect.fill = Some(SvgPaint::Color(Color::BLACK));
        rect.attributes
            .insert("style".to_string(), "fill: green".to_string());
        dom.root.add_child(rect);

        let sheet = Stylesheet::parse("#hero { fill: red }");
        apply_stylesheet(&mut dom, &sheet);

        let styled = &dom.root.children[0];
        assert!(matches!(
            styled.fill,
            Some(SvgPaint::Color(c)) if c == Color::from_rgb(0, 128, 0)
        ));
    }

    /// Build `<g id="outer"><g class="inner"><rect/></g><circle/></g>` under
    /// the DOM root.
    fn nested_dom() -> SvgDom {
        use crate::dom::{SvgCircle, SvgNodeKind, SvgRect};
        let mut dom = SvgDom::new();
        let mut outer = SvgNode::new(SvgNodeKind::Group);
        outer.id = Some("outer".to_string());
        let mut inner = SvgNode::new(SvgNodeKind::Group);
        inner.classes.push("inner".to_string());
        inner.add_child(SvgNode::new(SvgNodeKind::Rect(SvgRect::default())));
        outer.add_child(inner);
        outer.add_child(SvgNode::new(SvgNodeKind::Circle(SvgCircle::default())));
        dom.root.add_child(outer);
        dom
    }

    fn fill_of(node: &SvgNode) -> Option<Color> {
        match node.fill {
            Some(SvgPaint::Color(c)) => Some(c),
            _ => None,
        }
    }

    #[test]
    fn test_apply_stylesheet_nested_descendant_and_child() {
        // Combinator selectors are matched against the ancestor chain while
        // the tree is being mutated (formerly done through an aliasing
        // `unsafe` reference).
        let mut dom = nested_dom();
        let sheet = Stylesheet::parse(
            "#outer rect { fill: red } #outer > rect { fill: blue } \
             g > g > rect { stroke: lime } #outer > circle { fill: green }",
        );
        apply_stylesheet(&mut dom, &sheet);

        let outer = &dom.root.children[0];
        assert_eq!(outer.children.len(), 2, "children restored after the walk");
        let rect = &outer.children[0].children[0];
        // Descendant matches; the child selector must NOT (rect's parent is
        // the inner group, not #outer).
        assert_eq!(fill_of(rect), Some(Color::from_rgb(255, 0, 0)));
        assert!(matches!(
            rect.stroke,
            Some(SvgPaint::Color(c)) if c == Color::from_rgb(0, 255, 0)
        ));
        assert_eq!(
            fill_of(&outer.children[1]),
            Some(Color::from_rgb(0, 128, 0))
        );
    }

    #[test]
    fn test_selector_long_chain_is_dropped_not_recursed() {
        // 100k compound selectors used to recurse once per token.
        let selector = "a ".repeat(100_000);
        assert!(CssSelector::parse_checked(&selector).is_none());
        let parsed = CssSelector::parse(&selector);
        let node = SvgNode::new(crate::dom::SvgNodeKind::Unknown("a".to_string()));
        assert!(
            !parsed.matches(&node, &[]),
            "over-long selector matches nothing"
        );

        let sheet = Stylesheet::parse(&format!("{selector}{{fill:red}} rect{{fill:blue}}"));
        assert_eq!(sheet.rules.len(), 1, "only the sane rule survives");

        // At the cap it still parses.
        let ok = "a ".repeat(MAX_SELECTOR_COMPOUNDS);
        assert!(CssSelector::parse_checked(&ok).is_some());
    }

    #[test]
    fn test_comma_selectors_share_declarations() {
        let sheet = Stylesheet::parse("a, b, c { fill: red; stroke: blue }");
        assert_eq!(sheet.rules.len(), 3);
        let first = sheet.rules[0].declarations.decls.as_ref().unwrap();
        for rule in &sheet.rules[1..] {
            assert!(
                Arc::ptr_eq(first, rule.declarations.decls.as_ref().unwrap()),
                "declarations must be shared, not deep-copied per selector"
            );
            assert_eq!(rule.declarations.get("fill"), Some(&"red".to_string()));
        }

        // Mutating one copy must not affect the others (copy-on-write).
        let mut copy = sheet.rules[0].declarations.clone();
        copy.insert("fill".to_string(), "green".to_string());
        assert_eq!(
            sheet.rules[1].declarations.get("fill"),
            Some(&"red".to_string())
        );
    }

    #[test]
    fn test_css_comments_stripped() {
        let sheet = Stylesheet::parse(
            "/* head { } */ rect { /* brand; } */ fill: red; /* x */ stroke: blue } \
             circle /* c */ { fill: green }",
        );
        assert_eq!(sheet.rules.len(), 2);
        assert_eq!(sheet.rules[0].declarations.len(), 2);
        assert_eq!(
            sheet.rules[0].declarations.get("fill"),
            Some(&"red".to_string())
        );
        assert_eq!(
            sheet.rules[0].declarations.get("stroke"),
            Some(&"blue".to_string())
        );
        assert!(matches!(&sheet.rules[1].selector, CssSelector::Element(t) if t == "circle"));

        let inline = parse_inline_style("/* a */ fill: red");
        assert_eq!(inline.get("fill"), Some(&"red".to_string()));
    }

    #[test]
    fn test_at_rules_skipped() {
        let sheet = Stylesheet::parse(
            "@import url(x.css); @media print { rect { fill: red } } circle { fill: blue }",
        );
        assert_eq!(sheet.rules.len(), 1);
        assert!(matches!(&sheet.rules[0].selector, CssSelector::Element(t) if t == "circle"));
    }

    #[test]
    fn test_invalid_value_does_not_clobber() {
        use crate::dom::{SvgNodeKind, SvgRect};
        let mut node = SvgNode::new(SvgNodeKind::Rect(SvgRect::default()));
        apply_style_property(&mut node, "fill", "red");
        apply_style_property(&mut node, "stroke", "blue");
        apply_style_property(&mut node, "stroke-width", "3");
        apply_style_property(&mut node, "opacity", "0.5");
        apply_style_property(&mut node, "fill-opacity", "0.25");

        apply_style_property(&mut node, "fill", "var(--brand)");
        apply_style_property(&mut node, "stroke", "not-a-color");
        apply_style_property(&mut node, "stroke-width", "wide");
        apply_style_property(&mut node, "opacity", "opaque");
        apply_style_property(&mut node, "fill-opacity", "lots");

        assert_eq!(fill_of(&node), Some(Color::from_rgb(255, 0, 0)));
        assert!(matches!(
            node.stroke,
            Some(SvgPaint::Color(c)) if c == Color::from_rgb(0, 0, 255)
        ));
        assert_eq!(node.stroke_width, Some(3.0));
        assert!((node.opacity - 0.5).abs() < 0.001);
        assert_eq!(node.fill_opacity, Some(0.25));

        // `inherit` resets to "unspecified".
        apply_style_property(&mut node, "fill", "inherit");
        apply_style_property(&mut node, "stroke-width", "inherit");
        assert!(node.fill.is_none());
        assert!(node.stroke_width.is_none());
    }

    #[test]
    fn test_important_is_stripped() {
        let decls = parse_declarations("fill: red !important; stroke: blue!important");
        assert_eq!(decls.get("fill"), Some(&"red".to_string()));
        assert_eq!(decls.get("stroke"), Some(&"blue".to_string()));
    }

    #[test]
    fn test_child_combinator_without_spaces() {
        let sel = CssSelector::parse("g>rect");
        let CssSelector::Child(parent, subject) = &sel else {
            panic!("expected child selector, got {sel:?}");
        };
        assert!(matches!(&**parent, CssSelector::Element(t) if t == "g"));
        assert!(matches!(&**subject, CssSelector::Element(t) if t == "rect"));
    }

    #[test]
    fn test_child_then_descendant_structure_and_matching() {
        // `g > g rect`: rect is a descendant of a g whose parent is a g.
        let sel = CssSelector::parse("g > g rect");
        let CssSelector::Descendant(left, subject) = &sel else {
            panic!("expected descendant at the top, got {sel:?}");
        };
        assert!(matches!(&**left, CssSelector::Child(..)));
        assert!(matches!(&**subject, CssSelector::Element(t) if t == "rect"));

        let dom = nested_dom();
        let outer = &dom.root.children[0];
        let inner = &outer.children[0];
        let rect = &inner.children[0];
        assert!(sel.matches(rect, &[&dom.root, outer, inner]));
        // The circle is not a rect. `#outer > g rect` needs a g that is a
        // child of #outer (the inner group); `#outer > rect` needs the rect
        // itself to be that child, which it is not.
        assert!(!sel.matches(&outer.children[1], &[&dom.root, outer]));
        assert!(CssSelector::parse("#outer > g rect").matches(rect, &[&dom.root, outer, inner]));
        assert!(!CssSelector::parse("#outer > rect").matches(rect, &[&dom.root, outer, inner]));
        // Ancestor order matters: `.inner #outer rect` must not match.
        assert!(
            !CssSelector::parse(".inner #outer rect").matches(rect, &[&dom.root, outer, inner])
        );
    }

    #[test]
    fn test_visibility_does_not_override_display_none() {
        use crate::dom::{SvgNodeKind, SvgRect};
        let mut node = SvgNode::new(SvgNodeKind::Rect(SvgRect::default()));
        apply_style_property(&mut node, "display", "none");
        apply_style_property(&mut node, "visibility", "visible");
        assert!(!node.visible, "visibility must not un-hide display:none");
        assert_eq!(
            node.attributes.get("visibility").map(String::as_str),
            Some("visible")
        );
        apply_style_property(&mut node, "display", "inline");
        assert!(node.visible);
    }

    #[test]
    fn test_rule_count_is_capped() {
        let css = "a{fill:red}".repeat(MAX_STYLESHEET_RULES + 50);
        assert_eq!(Stylesheet::parse(&css).rules.len(), MAX_STYLESHEET_RULES);
        // A comma list cannot overshoot the cap either.
        let css = format!("{}{{fill:red}}", "a,".repeat(MAX_STYLESHEET_RULES + 50));
        assert_eq!(Stylesheet::parse(&css).rules.len(), MAX_STYLESHEET_RULES);
    }

    #[test]
    fn test_hostile_stylesheets_are_processed_in_bounded_time() {
        use std::time::{Duration, Instant};
        let limit = Duration::from_secs(20);

        // 200k block at-rules with no `;` anywhere: the statement-at-rule
        // scan used to walk the whole remainder for each one.
        let start = Instant::now();
        let css = format!("{} rect{{fill:red}}", "@a{}".repeat(200_000));
        assert_eq!(Stylesheet::parse(&css).rules.len(), 1);
        assert!(start.elapsed() < limit, "at-rules: {:?}", start.elapsed());

        // 100k distinct properties in one block (quadratic insert before).
        let start = Instant::now();
        let mut body = String::new();
        for i in 0..100_000 {
            use std::fmt::Write as _;
            write!(body, "p{i}:v;").unwrap();
        }
        body.push_str("p7:last");
        let decls = parse_declarations(&body);
        assert_eq!(decls.len(), 100_000);
        assert_eq!(decls.get("p7"), Some(&"last".to_string()));
        assert_eq!(decls.iter().nth(7).map(|(p, _)| p.as_str()), Some("p7"));
        assert!(
            start.elapsed() < limit,
            "declarations: {:?}",
            start.elapsed()
        );

        // 100k rules x 100k elements: every rule used to be evaluated
        // against every element (10^10 selector matches).
        let start = Instant::now();
        let svg = format!(
            "<svg xmlns=\"http://www.w3.org/2000/svg\"><style>{}rect{{fill:red}}</style>{}<rect/></svg>",
            "a{}".repeat(100_000),
            "<g/>".repeat(100_000)
        );
        let mut dom = crate::parser::parse_svg(&svg).unwrap();
        assert_eq!(dom.stylesheet.rules.len(), MAX_STYLESHEET_RULES);
        let sheet = Stylesheet::parse("rect { fill: red }");
        apply_stylesheet(&mut dom, &sheet);
        let sheet = dom.stylesheet.clone();
        apply_stylesheet(&mut dom, &sheet);
        assert_eq!(
            fill_of(dom.root.children.last().unwrap()),
            Some(Color::from_rgb(255, 0, 0))
        );
        assert!(start.elapsed() < limit, "cascade: {:?}", start.elapsed());
    }

    #[test]
    fn test_selector_evaluation_budget_bounds_universal_rules() {
        use crate::dom::SvgNodeKind;
        use std::time::{Duration, Instant};
        // Universal rules defeat the index: 10k rules x 50k elements would
        // be 5 * 10^8 evaluations without the budget.
        let css = format!("{}*{{fill:red}}", "*{}".repeat(MAX_STYLESHEET_RULES - 1));
        let sheet = Stylesheet::parse(&css);
        assert_eq!(sheet.rules.len(), MAX_STYLESHEET_RULES);
        let mut dom = SvgDom::new();
        for _ in 0..50_000 {
            dom.root.add_child(SvgNode::new(SvgNodeKind::Group));
        }
        let start = Instant::now();
        apply_stylesheet(&mut dom, &sheet);
        assert!(
            start.elapsed() < Duration::from_secs(30),
            "{:?}",
            start.elapsed()
        );
        // Elements reached before the budget ran out are styled; the tail
        // is left alone rather than processed without bound.
        assert_eq!(
            fill_of(&dom.root.children[0]),
            Some(Color::from_rgb(255, 0, 0))
        );
        assert_eq!(fill_of(dom.root.children.last().unwrap()), None);
    }

    #[test]
    fn test_indexed_cascade_keeps_specificity_and_source_order() {
        use crate::dom::{SvgNodeKind, SvgRect};
        let mut dom = SvgDom::new();
        let mut rect = SvgNode::new(SvgNodeKind::Rect(SvgRect::default()));
        rect.id = Some("r".to_string());
        rect.classes = vec!["c".to_string(), "c".to_string(), "d".to_string()];
        dom.root.add_child(rect);
        // Rules land in different index buckets (id, class, tag, any); the
        // cascade must still be specificity first, then source order.
        let sheet = Stylesheet::parse(
            "#r { fill: lime } rect.c { stroke: red } .d { fill: blue; stroke: blue } \
             rect { fill: red; opacity: 0.5 } * { fill: black; stroke-width: 3 } \
             .c { stroke: lime } defs rect { opacity: 0.25 }",
        );
        apply_stylesheet(&mut dom, &sheet);
        let rect = &dom.root.children[0];
        assert_eq!(fill_of(rect), Some(Color::from_rgb(0, 255, 0)), "id wins");
        assert!(
            matches!(rect.stroke, Some(SvgPaint::Color(c)) if c == Color::from_rgb(255, 0, 0)),
            "rect.c (0,1,1) beats the later .c (0,1,0): {:?}",
            rect.stroke
        );
        assert_eq!(rect.stroke_width, Some(3.0));
        assert!(
            (rect.opacity - 0.5).abs() < 0.001,
            "`defs rect` must not match"
        );
    }
}
