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
use std::collections::{HashMap, HashSet};
use std::sync::Arc;

/// Maximum number of rules kept from parsed CSS.
///
/// [`Stylesheet::parse`] stops adding rules once it has this many, and the
/// SVG parser applies the same cap to the merged `<style>` content of a
/// document. Real stylesheets have at most a few thousand rules.
pub const MAX_STYLESHEET_RULES: usize = 10_000;

/// Maximum selector-matching work in one [`apply_stylesheet`] call.
///
/// Counted in elementary steps: one step is one compound selector (`g`, `.a`,
/// `rect#b.c`) tested against one element. A class test scans the
/// element's class list, so a compound requiring classes costs instead one
/// step per class it requires per entry of that list (more for names over
/// 64 bytes); a compound has at most [`MAX_COMPOUND_SIMPLE_SELECTORS`]
/// parts. A simple rule costs one such test per candidate element; a
/// complex selector (`g g rect`, `a > b`) costs one test for its subject
/// and, only if that matches, one per ancestor it has to inspect. Applying a matching rule costs one step per declaration
/// (and its bytes count against [`MAX_COPIED_STYLE_BYTES`]).
///
/// Rules are indexed by the tag, class or id their subject must
/// have, so only documents built to defeat the index (for example thousands
/// of universal rules over a huge tree, or long descendant selectors over
/// deep nesting) get near this; once it is spent the remaining elements
/// receive their inline `style` only.
pub const MAX_SELECTOR_EVALUATIONS: u64 = 20_000_000;

/// Maximum bytes of style values copied onto elements by one
/// [`apply_stylesheet`] call, and separately by the inheritance of
/// `font-family` into `<text>` elements.
///
/// Applying a rule copies each of its declarations (property and value)
/// onto every element it matches, and parses some of them (`transform`,
/// paints) again for each; an inherited `font-family` is copied into every
/// descendant `<text>`. The work and memory are proportional to these
/// bytes, so a long value over many elements (a megabyte-long `d` in a `*`
/// rule over thousands of elements) would amount to gigabytes. Once the cap
/// is reached, the remaining elements receive their inline `style` only
/// (and `<text>` elements keep only the family they specify). Ordinary
/// documents copy a few megabytes at most.
///
/// Each copy is charged the memory it takes rather than only its bytes:
/// a declaration stored in the element's attribute map is charged 64
/// bytes more than its property and value (their two strings) and 80
/// bytes per slot the map grows by; an inherited family 32 bytes more
/// than its name. What the copies hold
/// therefore stays within the cap: 64 MB for one [`apply_stylesheet`] call
/// (measured with glibc's allocator, one to twenty one-byte declarations
/// over a million elements, the worst case, hold at most 61 MB; long
/// values cost little more than their bytes) and 64 MB for the families.
pub const MAX_COPIED_STYLE_BYTES: usize = 64 << 20;

/// Memory a declaration copied into an element's attribute map takes
/// beyond its property and value bytes, charged against
/// [`MAX_COPIED_STYLE_BYTES`]: two heap strings, each at least a 32-byte
/// allocation. The map's own growth is charged separately
/// ([`MAP_SLOT_BYTES`]).
const DECLARATION_OVERHEAD_BYTES: u64 = 64;

/// Memory charged against [`MAX_COPIED_STYLE_BYTES`] per unit of capacity
/// an element's attribute map grows by while a rule is applied: a 48-byte
/// `(String, String)` slot and its control byte, with up to 8/7 slots per
/// unit of capacity, plus the table's fixed control bytes (the first
/// allocation, three entries, takes about 220 bytes).
const MAP_SLOT_BYTES: u64 = 80;

/// [`DECLARATION_OVERHEAD_BYTES`] for a declaration of `property` that
/// [`apply_style_property`] copies into the element's attribute map;
/// nothing for one that sets a field of the element (replacing its previous
/// value) or is dropped.
fn declaration_overhead(property: &str) -> u64 {
    if is_presentation_property(property)
        || matches!(
            property,
            "font-family" | "font-size" | "font-weight" | "text-anchor"
        )
    {
        DECLARATION_OVERHEAD_BYTES
    } else {
        0
    }
}

/// Memory a copied string takes beyond its bytes (one allocation, at least
/// 32 bytes), charged against [`MAX_COPIED_STYLE_BYTES`].
const STRING_OVERHEAD_BYTES: usize = 32;

/// Maximum nesting of `@media` blocks [`Stylesheet::parse`] descends into.
const MAX_MEDIA_NESTING: usize = 8;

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
    /// Comments are stripped before parsing, and all selectors of a
    /// comma-separated selector list share a single copy of the rule's
    /// declarations. Selectors with more than [`MAX_SELECTOR_COMPOUNDS`]
    /// compound parts, or a compound of more than
    /// [`MAX_COMPOUND_SIMPLE_SELECTORS`] simple selectors, are dropped, as are all rules after the first
    /// [`MAX_STYLESHEET_RULES`].
    ///
    /// The rules inside an `@media` block are included when its media query
    /// list has a query that is empty, `all` or `screen` (optionally
    /// prefixed with `only`), or `not` another media type — rendering is to
    /// a screen-like raster. A block for any other medium (`print`,
    /// `speech`, …) and any query with a media-feature expression
    /// (`(min-width: …)`, which cannot be evaluated here) is skipped
    /// entirely. Every other at-rule (`@import`, `@font-face`,
    /// `@keyframes`, `@supports`, …) is skipped, block included, so its
    /// contents never become style rules.
    #[must_use]
    pub fn parse(css: &str) -> Self {
        let mut stylesheet = Self::new();
        let css = strip_css_comments(css);
        stylesheet.parse_into(&css, 0);
        stylesheet
    }

    /// Append the rules of `css` (comments already stripped). `depth` is
    /// the `@media` nesting level.
    fn parse_into(&mut self, css: &str, depth: usize) {
        let mut rest = css.trim();

        while !rest.is_empty() && self.rules.len() < MAX_STYLESHEET_RULES {
            // Statement at-rules (`@import url(x);`) end at the first `;`
            // that precedes any block. The `{` and `;` are found in one scan
            // that stops at whichever comes first, so the scan never goes
            // past the text this iteration consumes and a run of at-rules,
            // statement or block, stays linear.
            let brace = if rest.starts_with('@') {
                match rest.find(['{', ';']) {
                    Some(semi) if rest.as_bytes()[semi] == b';' => {
                        rest = rest[semi + 1..].trim_start();
                        continue;
                    }
                    found => found,
                }
            } else {
                rest.find('{')
            };

            let Some(open) = brace else {
                break;
            };
            let selector = rest[..open].trim();
            let body_start = open + 1;

            // Find the matching close brace (blocks may nest in at-rules).
            let mut nesting: usize = 1;
            let mut end = None;
            for (i, c) in rest[body_start..].char_indices() {
                if c == '{' {
                    nesting += 1;
                } else if c == '}' {
                    nesting -= 1;
                    if nesting == 0 {
                        end = Some(body_start + i);
                        break;
                    }
                }
            }
            let (body, next) = end.map_or((&rest[body_start..], ""), |e| {
                (&rest[body_start..e], &rest[e + 1..])
            });
            rest = next.trim_start();

            if selector.is_empty() {
                continue;
            }
            if selector.starts_with('@') {
                // Only an applicable `@media` block contributes rules; the
                // block of any other at-rule is dropped whole.
                if depth < MAX_MEDIA_NESTING
                    && let Some(query) = media_query_of(selector)
                    && media_query_applies(query)
                {
                    self.parse_into(body, depth + 1);
                }
                continue;
            }

            // Parsed once; clones below share the same allocation.
            let declarations = parse_declarations(body);

            for sel in selector.split(',') {
                let sel = sel.trim();
                if sel.is_empty() {
                    continue;
                }
                if self.rules.len() >= MAX_STYLESHEET_RULES {
                    break;
                }
                if let Some(selector) = CssSelector::parse_checked(sel) {
                    self.rules.push(CssRule {
                        selector,
                        declarations: declarations.clone(),
                    });
                }
            }
        }
    }

    /// Add a rule to the stylesheet.
    pub fn add_rule(&mut self, rule: CssRule) {
        self.rules.push(rule);
    }
}

/// The media query list of an `@media` prelude (`@media screen, print` →
/// `screen, print`), or `None` if `prelude` is another at-rule.
fn media_query_of(prelude: &str) -> Option<&str> {
    let (name, query) = prelude
        .find(|c: char| c.is_whitespace() || c == '(')
        .map_or((prelude, ""), |at| prelude.split_at(at));
    name.eq_ignore_ascii_case("@media").then_some(query)
}

/// Whether a media query list selects the medium SVG is rendered for (a
/// screen-like raster). See [`Stylesheet::parse`] for the rules.
fn media_query_applies(list: &str) -> bool {
    list.split(',').any(|query| {
        let query = query.trim();
        if query.is_empty() {
            return list.trim().is_empty();
        }
        // Media features cannot be evaluated, so a query that has any is
        // never taken (whether or not it is negated).
        if query.contains('(') {
            return false;
        }
        let mut words = query.split_whitespace().peekable();
        let mut negated = false;
        if words.peek().is_some_and(|w| w.eq_ignore_ascii_case("only")) {
            words.next();
        } else if words.peek().is_some_and(|w| w.eq_ignore_ascii_case("not")) {
            negated = true;
            words.next();
        }
        let (Some(media_type), None) = (words.next(), words.next()) else {
            return false;
        };
        let screen_like =
            media_type.eq_ignore_ascii_case("all") || media_type.eq_ignore_ascii_case("screen");
        screen_like != negated
    })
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
    /// compound parts, or a compound of more than
    /// [`MAX_COMPOUND_SIMPLE_SELECTORS`] simple selectors, yields a selector
    /// that matches nothing.
    #[must_use]
    pub fn parse(s: &str) -> Self {
        // Class names never contain whitespace, so this matches no node.
        Self::parse_checked(s).unwrap_or_else(|| Self::Class(" ".to_string()))
    }

    /// Like [`CssSelector::parse`] but returns `None` for selectors with
    /// more than [`MAX_SELECTOR_COMPOUNDS`] compound parts or a compound of
    /// more than [`MAX_COMPOUND_SIMPLE_SELECTORS`] simple selectors.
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
            let compound = parse_compound_selector(text)?;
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
            Self::Descendant(..) | Self::Child(..) => {
                let mut parts = Vec::new();
                flatten_selector(self, false, &mut parts);
                let mut chain: Vec<&SvgNode> = Vec::with_capacity(ancestors.len() + 1);
                chain.extend_from_slice(ancestors);
                chain.push(node);
                let mut steps = u64::MAX;
                match_parts(&parts, &chain, &mut MatchScratch::default(), &mut steps)
                    .unwrap_or(false)
            }
            _ => compound_matches(self, node, ancestors),
        }
    }
}

/// One compound of a complex selector, with the combinator that links it
/// to the compound on its left (`child` for `>`, else descendant).
#[derive(Clone, Copy)]
struct SelectorPart<'a> {
    /// `true` if this compound must be a direct child of the previous one.
    child: bool,
    /// The compound selector (anything but a combinator).
    compound: &'a CssSelector,
}

/// Flatten a combinator tree into its compounds, left to right. `child` is
/// the combinator that links the selector's first compound to whatever
/// precedes it.
fn flatten_selector<'a>(selector: &'a CssSelector, child: bool, out: &mut Vec<SelectorPart<'a>>) {
    match selector {
        CssSelector::Descendant(left, right) => {
            flatten_selector(left, child, out);
            flatten_selector(right, false, out);
        }
        CssSelector::Child(left, right) => {
            flatten_selector(left, child, out);
            flatten_selector(right, true, out);
        }
        compound => out.push(SelectorPart { child, compound }),
    }
}

/// Whether a compound selector matches `node`. (A combinator nested inside
/// an `And` — only constructible by hand — is evaluated as a selector of
/// its own.)
fn compound_matches(selector: &CssSelector, node: &SvgNode, ancestors: &[&SvgNode]) -> bool {
    match selector {
        CssSelector::Universal => true,
        CssSelector::Element(tag) => node_tag_name(node) == tag,
        CssSelector::Class(class) => node.classes.contains(class),
        CssSelector::Id(id) => node.id.as_deref() == Some(id.as_str()),
        CssSelector::And(selectors) => selectors
            .iter()
            .all(|s| compound_matches(s, node, ancestors)),
        CssSelector::Descendant(..) | CssSelector::Child(..) => selector.matches(node, ancestors),
    }
}

/// Bytes of a name compared per matching step: a test against a longer
/// class or id name costs one more step per this many bytes.
const NAME_BYTES_PER_STEP: usize = 64;

/// Steps [`compound_matches`] may take testing `selector` against `node`:
/// at least one, plus, for each class it requires, one per entry of the
/// node's class list it may have to compare (more for long names), and
/// for an id one per [`NAME_BYTES_PER_STEP`] bytes. A compound of plain
/// tags and few classes against a short class list costs one step.
fn compound_cost(selector: &CssSelector, node: &SvgNode) -> u64 {
    fn work(selector: &CssSelector, node: &SvgNode) -> u64 {
        let name = |s: &str| u64::try_from(s.len() / NAME_BYTES_PER_STEP).unwrap_or(u64::MAX);
        match selector {
            // Combinators nested in an `And` are only constructible by
            // hand; `matches` evaluates them unmetered.
            CssSelector::Universal | CssSelector::Descendant(..) | CssSelector::Child(..) => 0,
            // Tag names are the document's own (unknown elements keep
            // theirs), so a long one costs a long comparison too.
            CssSelector::Element(tag) => name(tag),
            CssSelector::Class(class) => u64::try_from(node.classes.len())
                .unwrap_or(u64::MAX)
                .saturating_mul(name(class).saturating_add(1)),
            CssSelector::Id(id) => name(id),
            CssSelector::And(selectors) => selectors
                .iter()
                .fold(0, |sum: u64, s| sum.saturating_add(work(s, node))),
        }
    }
    work(selector, node).max(1)
}

/// Reusable working storage of [`match_parts`], so that evaluating a
/// selector allocates nothing once the buffers have grown to the depth of
/// the tree.
#[derive(Default)]
struct MatchScratch {
    /// Chain positions the compound being placed may occupy.
    current: Vec<bool>,
    /// The same for the compound to its left, being computed.
    next: Vec<bool>,
}

/// Match a flattened complex selector against `chain` (root first; the last
/// element is the subject node).
///
/// Works right to left: the subject compound is tested first — the common
/// rejection, one step — and each further compound is placed on the
/// ancestors its combinator allows, stopping as soon as no placement is
/// left. A compound that only needs *some* ancestor (the leftmost one, or
/// one that is itself linked to its left by a descendant combinator) takes
/// the nearest match and stops; only a compound that must be the direct
/// parent of the next one keeps every candidate position. The work is at
/// most one step per compound per chain element, with no backtracking.
///
/// Every compound-against-element test takes [`compound_cost`] steps
/// (usually one) from `steps`; `None` means the budget ran out before the
/// answer was known.
fn match_parts(
    parts: &[SelectorPart<'_>],
    chain: &[&SvgNode],
    scratch: &mut MatchScratch,
    steps: &mut u64,
) -> Option<bool> {
    let mut step = |compound: &CssSelector, node: &SvgNode| -> Option<()> {
        *steps = steps.checked_sub(compound_cost(compound, node))?;
        Some(())
    };
    let (Some((subject, left)), Some(last)) = (parts.split_last(), chain.len().checked_sub(1))
    else {
        return Some(false);
    };
    step(subject.compound, chain[last])?;
    if !compound_matches(subject.compound, chain[last], &chain[..last]) {
        return Some(false);
    }
    if left.is_empty() {
        return Some(true);
    }

    let MatchScratch { current, next } = scratch;
    current.clear();
    current.resize(chain.len(), false);
    current[last] = true;
    // Highest position set in `current`.
    let mut highest = last;

    for i in (0..left.len()).rev() {
        // `parts[i + 1]` sits somewhere in `current`; place `parts[i]`.
        let child = parts[i + 1].child;
        let nearest_is_enough = i == 0 || !parts[i].child;
        next.clear();
        next.resize(chain.len(), false);
        let mut found: Option<usize> = None;
        if child {
            for at in (1..=highest).rev() {
                if !current[at] {
                    continue;
                }
                step(parts[i].compound, chain[at - 1])?;
                if compound_matches(parts[i].compound, chain[at - 1], &chain[..at - 1]) {
                    next[at - 1] = true;
                    found = found.or(Some(at - 1));
                    if nearest_is_enough {
                        break;
                    }
                }
            }
        } else {
            // Any ancestor of the highest placement will do.
            for at in (0..highest).rev() {
                step(parts[i].compound, chain[at])?;
                if compound_matches(parts[i].compound, chain[at], &chain[..at]) {
                    next[at] = true;
                    found = found.or(Some(at));
                    if nearest_is_enough {
                        break;
                    }
                }
            }
        }
        let Some(top) = found else {
            return Some(false);
        };
        highest = top;
        std::mem::swap(current, next);
    }
    Some(true)
}

/// Maximum number of compound selectors (parts separated by combinators) in
/// one selector. Longer selectors are dropped; this bounds the depth of the
/// parsed selector tree.
pub const MAX_SELECTOR_COMPOUNDS: usize = 32;

/// Maximum number of simple selectors (`rect`, `.a`, `#b`) in one compound
/// selector. Selectors with a longer compound are dropped.
pub const MAX_COMPOUND_SIMPLE_SELECTORS: usize = 32;

/// Parse a compound selector such as `rect.classname#id`; `None` if it has
/// more than [`MAX_COMPOUND_SIMPLE_SELECTORS`] simple selectors.
fn parse_compound_selector(s: &str) -> Option<CssSelector> {
    let mut selectors = Vec::new();
    let mut current = String::new();

    for c in s.chars() {
        match c {
            '.' | '#' => {
                if !current.is_empty() {
                    if selectors.len() == MAX_COMPOUND_SIMPLE_SELECTORS {
                        return None;
                    }
                    selectors.push(parse_simple_selector(&current));
                    current.clear();
                }
                current.push(c);
            }
            _ => current.push(c),
        }
    }

    if !current.is_empty() {
        if selectors.len() == MAX_COMPOUND_SIMPLE_SELECTORS {
            return None;
        }
        selectors.push(parse_simple_selector(&current));
    }

    Some(match selectors.len() {
        0 => CssSelector::Universal,
        1 => selectors.swap_remove(0),
        _ => CssSelector::And(selectors),
    })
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
    /// Every rule's selector flattened into compounds, parallel to `rules`.
    parts: Vec<Vec<SelectorPart<'a>>>,
    /// Remaining matching steps (see [`MAX_SELECTOR_EVALUATIONS`]).
    budget: Cell<u64>,
    /// Bytes of every rule's declarations (properties and values),
    /// parallel to `rules`.
    declaration_bytes: Vec<u64>,
    /// Remaining declaration bytes (see [`MAX_COPIED_STYLE_BYTES`]).
    bytes: Cell<u64>,
    /// Working storage shared by every complex-selector evaluation.
    scratch: std::cell::RefCell<MatchScratch>,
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
            parts: Vec::with_capacity(stylesheet.rules.len()),
            declaration_bytes: stylesheet
                .rules
                .iter()
                .map(|rule| {
                    rule.declarations
                        .iter()
                        .map(|(p, v)| {
                            u64::try_from(p.len() + v.len())
                                .unwrap_or(u64::MAX)
                                .saturating_add(declaration_overhead(p))
                        })
                        .fold(0, u64::saturating_add)
                })
                .collect(),
            budget: Cell::new(MAX_SELECTOR_EVALUATIONS),
            bytes: Cell::new(MAX_COPIED_STYLE_BYTES as u64),
            scratch: std::cell::RefCell::new(MatchScratch::default()),
        };
        for (i, rule) in stylesheet.rules.iter().enumerate() {
            index.specificity.push(rule.selector.specificity());
            let mut parts = Vec::new();
            flatten_selector(&rule.selector, false, &mut parts);
            index.parts.push(parts);
            match subject_key(&rule.selector) {
                SubjectKey::Id(id) => index.by_id.entry(id).or_default().push(i),
                SubjectKey::Class(class) => index.by_class.entry(class).or_default().push(i),
                SubjectKey::Tag(tag) => index.by_tag.entry(tag).or_default().push(i),
                SubjectKey::Any => index.any.push(i),
            }
        }
        index
    }

    /// Charge `steps` to the budget; `false` (spending it) if it does not
    /// cover them.
    fn charge(&self, steps: usize) -> bool {
        let left = u64::try_from(steps)
            .ok()
            .and_then(|steps| self.budget.get().checked_sub(steps));
        self.budget.set(left.unwrap_or(0));
        left.is_some()
    }

    /// Charge applying rule `i`'s declarations to one element: one step
    /// per declaration and their bytes to the byte cap. `false` (spending
    /// both) if either does not cover them.
    fn charge_declarations(&self, i: usize) -> bool {
        self.charge_bytes(self.declaration_bytes[i])
            && self.charge(self.rules[i].declarations.len())
    }

    /// Charge `bytes` to the byte cap; `false` (spending it and the
    /// budget) if it does not cover them.
    fn charge_bytes(&self, bytes: u64) -> bool {
        let left = self.bytes.get().checked_sub(bytes);
        self.bytes.set(left.unwrap_or(0));
        if left.is_none() {
            self.budget.set(0);
        }
        left.is_some()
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
        // (A hash set: the class list is attacker-sized, so a linear scan
        // per class would be quadratic.)
        let mut seen: HashSet<&str> = HashSet::new();
        for class in &node.classes {
            if !seen.insert(class.as_str()) {
                continue;
            }
            if let Some(list) = self.by_class.get(class.as_str()) {
                candidates.push(list);
            }
        }

        let mut matched: Vec<usize> = Vec::new();
        // The ancestor chain plus the node, built at most once per node and
        // only if a complex selector's subject is tested against it.
        let mut chain: Vec<&SvgNode> = Vec::new();
        let mut steps = self.budget.get();
        for &i in candidates.into_iter().flatten() {
            let parts = &self.parts[i];
            let verdict = if let [only] = parts.as_slice() {
                steps
                    .checked_sub(compound_cost(only.compound, node))
                    .map(|left| {
                        steps = left;
                        compound_matches(only.compound, node, ancestors)
                    })
            } else {
                if chain.is_empty() {
                    chain.reserve_exact(ancestors.len() + 1);
                    chain.extend_from_slice(ancestors);
                    chain.push(node);
                }
                match_parts(parts, &chain, &mut self.scratch.borrow_mut(), &mut steps)
            };
            match verdict {
                Some(true) => matched.push(i),
                Some(false) => {}
                // Out of budget: this and every later rule goes unapplied.
                None => {
                    steps = 0;
                    break;
                }
            }
        }
        self.budget.set(steps);
        matched.sort_unstable_by_key(|&i| (self.specificity[i], i));
        matched
    }
}

/// Apply a stylesheet to an SVG DOM.
///
/// Every element gets the declarations of the rules matching it (in cascade
/// order) and then those of its inline `style` attribute. The work is
/// bounded by [`MAX_SELECTOR_EVALUATIONS`] and [`MAX_COPIED_STYLE_BYTES`].
pub fn apply_stylesheet(dom: &mut SvgDom, stylesheet: &Stylesheet) {
    let index = RuleIndex::new(stylesheet);
    apply_stylesheet_to_node(&mut dom.root, &index, &[]);
    resolve_text_properties(&mut dom.root);
}

/// The names of the inherited text properties, as kept in
/// `SvgNode::attributes` by the parser and by [`apply_style_property`].
pub(crate) const TEXT_PROPERTIES: [&str; 4] =
    ["font-family", "font-size", "font-weight", "text-anchor"];

/// Font size text has when neither it nor an ancestor specifies one.
const DEFAULT_FONT_SIZE: Scalar = 12.0;

/// The inherited text properties in effect at some point of the tree; `None`
/// where no element up to there specifies the property.
#[derive(Clone, Default)]
struct TextProperties {
    family: Option<std::rc::Rc<str>>,
    size: Option<Scalar>,
    weight: Option<u16>,
    anchor: Option<crate::dom::TextAnchor>,
}

/// Parse a `font-weight` value; `None` if it is not one.
pub(crate) fn parse_font_weight(value: &str) -> Option<u16> {
    match value.trim() {
        "normal" => Some(400),
        "bold" => Some(700),
        "lighter" => Some(300),
        "bolder" => Some(800),
        other => other.parse().ok().filter(|w| (1..=1000).contains(w)),
    }
}

/// Parse a `text-anchor` value; `None` if it is not one.
pub(crate) fn parse_text_anchor(value: &str) -> Option<crate::dom::TextAnchor> {
    match value.trim() {
        "start" => Some(crate::dom::TextAnchor::Start),
        "middle" => Some(crate::dom::TextAnchor::Middle),
        "end" => Some(crate::dom::TextAnchor::End),
        _ => None,
    }
}

/// A `font-size` relative to the parent's (`em` or `%`), as a factor.
fn relative_font_size(value: &str) -> Option<Scalar> {
    let value = value.trim();
    let factor = if let Some(pct) = value.strip_suffix('%') {
        pct.trim().parse::<Scalar>().ok()? / 100.0
    } else if value.ends_with("rem") {
        return None;
    } else {
        value.strip_suffix("em")?.parse::<Scalar>().ok()?
    };
    (factor.is_finite() && factor >= 0.0).then_some(factor)
}

/// Make `<text>` elements inherit `font-family`, `font-size`, `font-weight`
/// and `text-anchor` from their ancestors.
///
/// Every element's own values of these properties (from presentation
/// attributes or CSS) are kept in `SvgNode::attributes`. A text element's
/// [`SvgText`](crate::dom::SvgText) field is set from the nearest ancestor
/// specifying the property when the element itself does not; a field the
/// element specifies itself is left as it is, except that a relative
/// `font-size` (`em`, `%`) is resolved against the inherited size. Iterative,
/// so safe on arbitrarily deep trees; idempotent.
///
/// The inherited family is copied into each `<text>`; once
/// [`MAX_COPIED_STYLE_BYTES`] have been copied, the remaining ones keep only
/// a family they specify themselves.
pub(crate) fn resolve_text_properties(root: &mut SvgNode) {
    resolve_text_properties_within(root, MAX_COPIED_STYLE_BYTES);
}

/// [`resolve_text_properties`] with `family_bytes` to copy font families.
fn resolve_text_properties_within(root: &mut SvgNode, mut family_bytes: usize) {
    let mut stack: Vec<(&mut SvgNode, TextProperties)> = vec![(root, TextProperties::default())];
    while let Some((node, mut props)) = stack.pop() {
        let own = |key: &str| {
            node.attributes
                .get(key)
                .map(|v| v.trim())
                .filter(|v| !v.is_empty() && !v.eq_ignore_ascii_case("inherit"))
        };
        let own_family = own("font-family")
            .map(|v| std::rc::Rc::<str>::from(v.trim_matches(|c| c == '"' || c == '\'')));
        let relative = own("font-size").and_then(relative_font_size);
        let own_size = relative.map_or_else(
            || {
                own("font-size")
                    .and_then(crate::parser::try_parse_length)
                    .filter(|v| *v >= 0.0)
            },
            |factor| Some(props.size.unwrap_or(DEFAULT_FONT_SIZE) * factor),
        );
        let own_weight = own("font-weight").and_then(parse_font_weight);
        let own_anchor = own("text-anchor").and_then(parse_text_anchor);

        if let crate::dom::SvgNodeKind::Text(text) = &mut node.kind {
            if let (None, Some(family)) = (&own_family, &props.family) {
                if let Some(left) = family_bytes.checked_sub(family.len() + STRING_OVERHEAD_BYTES) {
                    family_bytes = left;
                    text.font_family = Some(family.to_string());
                } else {
                    family_bytes = 0;
                }
            }
            match (own_size, props.size) {
                (Some(size), _) if relative.is_some() => text.font_size = size,
                (None, Some(size)) => text.font_size = size,
                _ => {}
            }
            if let (None, Some(weight)) = (own_weight, props.weight) {
                text.font_weight = weight;
            }
            if let (None, Some(anchor)) = (own_anchor, props.anchor) {
                text.text_anchor = anchor;
            }
        }

        props.family = own_family.or(props.family);
        props.size = own_size.or(props.size);
        props.weight = own_weight.or(props.weight);
        props.anchor = own_anchor.or(props.anchor);
        for child in &mut node.children {
            stack.push((child, props.clone()));
        }
    }
}

fn apply_stylesheet_to_node(node: &mut SvgNode, index: &RuleIndex<'_>, ancestors: &[&SvgNode]) {
    // Apply the matching rules' declarations in cascade order, each charged
    // to the budget and the byte cap: a rule's declarations are copied onto
    // (and partly parsed for) every element it matches, so their number
    // and size multiply the work and memory.
    for i in index.matching(node, ancestors) {
        if !index.charge_declarations(i) {
            break;
        }
        let slots = node.attributes.capacity();
        apply_declarations_to_node(node, &index.rules[i].declarations);
        // The map's growth is charged too (after the fact: it is known only
        // now); for short declarations its slots are most of their memory.
        let grown = node.attributes.capacity().saturating_sub(slots);
        if !index.charge_bytes(
            u64::try_from(grown)
                .unwrap_or(u64::MAX)
                .saturating_mul(MAP_SLOT_BYTES),
        ) {
            break;
        }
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
/// value), per CSS error handling. A property that is not an SVG
/// presentation property is ignored too. `inherit` resets an inherited property to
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
        "font-family" | "font-size" | "font-weight" | "text-anchor" => {
            // Inherited by descendant text: the value is kept on the element
            // (whatever its kind) for `resolve_text_properties`, and applied
            // directly when the element is itself a `<text>`.
            if inherit {
                node.attributes.remove(property);
                return;
            }
            node.attributes
                .insert(property.to_string(), value.to_string());
            if let crate::dom::SvgNodeKind::Text(ref mut text) = node.kind {
                match property {
                    "font-family" => {
                        text.font_family =
                            Some(value.trim_matches('"').trim_matches('\'').to_string());
                    }
                    "font-size" => {
                        if let Some(size) = crate::parser::try_parse_length(value) {
                            text.font_size = size;
                        }
                    }
                    "font-weight" => {
                        text.font_weight = match value {
                            "normal" => 400,
                            "bold" => 700,
                            "lighter" => 300,
                            "bolder" => 800,
                            _ => value.parse().unwrap_or(400),
                        };
                    }
                    _ => {
                        text.text_anchor = match value {
                            "middle" => crate::dom::TextAnchor::Middle,
                            "end" => crate::dom::TextAnchor::End,
                            _ => crate::dom::TextAnchor::Start,
                        };
                    }
                }
            }
        }
        _ => {
            // Every other SVG presentation property (including the inherited
            // `visibility`, `fill-rule` and the `stroke-*` geometry
            // properties, which the renderer reads from here) is stored in
            // attributes. Anything else has no meaning in SVG and is
            // dropped: stored, a rule with thousands of made-up properties
            // would copy all of them onto every element it matches.
            if is_presentation_property(property) {
                node.attributes
                    .insert(property.to_string(), value.to_string());
            }
        }
    }
}

/// Whether `property` is an SVG presentation property (SVG 1.1 §6.4, SVG 2
/// and the CSS properties SVG 2 applies to its elements), as opposed to a CSS
/// property with no effect on SVG content or a made-up name.
fn is_presentation_property(property: &str) -> bool {
    const PROPERTIES: &[&str] = &[
        "alignment-baseline",
        "baseline-shift",
        "clip",
        "clip-path",
        "clip-rule",
        "color-interpolation",
        "color-interpolation-filters",
        "color-profile",
        "color-rendering",
        "cursor",
        "cx",
        "cy",
        "d",
        "direction",
        "dominant-baseline",
        "enable-background",
        "fill-rule",
        "filter",
        "flood-color",
        "flood-opacity",
        "font",
        "font-kerning",
        "font-size-adjust",
        "font-stretch",
        "font-style",
        "font-variant",
        "glyph-orientation-horizontal",
        "glyph-orientation-vertical",
        "height",
        "image-rendering",
        "isolation",
        "kerning",
        "letter-spacing",
        "lighting-color",
        "marker",
        "marker-end",
        "marker-mid",
        "marker-start",
        "mask",
        "mask-type",
        "mix-blend-mode",
        "overflow",
        "paint-order",
        "pointer-events",
        "r",
        "rx",
        "ry",
        "shape-rendering",
        "stop-color",
        "stop-opacity",
        "stroke-dasharray",
        "stroke-dashoffset",
        "stroke-linecap",
        "stroke-linejoin",
        "stroke-miterlimit",
        "text-decoration",
        "text-rendering",
        "transform-origin",
        "unicode-bidi",
        "vector-effect",
        "visibility",
        "white-space",
        "width",
        "word-spacing",
        "writing-mode",
        "x",
        "y",
    ];
    PROPERTIES.binary_search(&property).is_ok()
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
    if let crate::dom::SvgNodeKind::Unknown(tag) = &node.kind
        && tag == "style"
        && let Some(content) = node.attributes.get("__text_content")
    {
        let parsed = Stylesheet::parse(content);
        stylesheet.rules.extend(parsed.rules);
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
    fn test_statement_at_rules_before_and_inside_blocks() {
        // A `;` inside a block at-rule's body doesn't end its prelude.
        let sheet =
            Stylesheet::parse("@font-face { src: url(a); font-family: x } rect { fill: red }");
        assert_eq!(sheet.rules.len(), 1);
        assert!(matches!(&sheet.rules[0].selector, CssSelector::Element(t) if t == "rect"));

        // Statement at-rules with no block anywhere after them.
        assert!(
            Stylesheet::parse("@charset \"utf-8\"; @import x;")
                .rules
                .is_empty()
        );

        // Inside an applicable `@media` body.
        let sheet = Stylesheet::parse("@media screen { @import x; circle { fill: blue } }");
        assert_eq!(sheet.rules.len(), 1);
        assert!(matches!(&sheet.rules[0].selector, CssSelector::Element(t) if t == "circle"));
    }

    #[test]
    fn test_runs_of_statement_at_rules_parse_in_linear_time() {
        // Each `@x;` used to rescan the rest of the sheet for a `{`: 200k of
        // them took 1.6 s and a million about 40 s. Linear, a million take
        // milliseconds, so the bound below has a wide margin.
        let mut css = "@x;".repeat(1_000_000);
        css.push_str("a { fill: red }");
        let start = std::time::Instant::now();
        let sheet = Stylesheet::parse(&css);
        assert_eq!(sheet.rules.len(), 1);
        assert!(
            start.elapsed() < std::time::Duration::from_secs(5),
            "{:?}",
            start.elapsed()
        );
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
        use std::time::Instant;
        let limit = crate::time_bound(20);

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
        use std::time::Instant;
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
            start.elapsed() < crate::time_bound(30),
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
    /// The bytes of the declarations a rule copies onto every element it
    /// matches are bounded, not only their number: one long value over
    /// many elements used to be copied onto each of them (1 MB x 1000
    /// elements, a gigabyte of attribute strings).
    #[test]
    fn test_applied_declaration_bytes_are_bounded() {
        let value = "M".repeat(64 * 1024);
        let groups = 1200;
        let svg = format!(
            "<svg xmlns='http://www.w3.org/2000/svg'><style>*{{d:{value}}}</style>{}</svg>",
            "<g/>".repeat(groups)
        );
        let mut dom = tree(&svg);
        let sheet = dom.stylesheet.clone();
        apply_stylesheet(&mut dom, &sheet);
        let styled: Vec<bool> = dom
            .root
            .children
            .iter()
            .map(|c| c.attributes.contains_key("d"))
            .collect();
        let applied = styled.iter().filter(|s| **s).count() + 1;
        let copied = applied * (value.len() + 1);
        assert!(
            copied <= MAX_COPIED_STYLE_BYTES,
            "{copied} bytes copied, the cap is {MAX_COPIED_STYLE_BYTES}"
        );
        // Applied in document order until the cap: the first groups are
        // styled, the tail is not.
        assert!(styled[1] && !styled[groups]);
        // Close to the cap: the memory charged beyond the bytes (strings,
        // map slots) is small next to a long value.
        assert!(applied >= MAX_COPIED_STYLE_BYTES / (value.len() + 1 + 512));
    }

    /// The byte cap stops a long `transform` from being parsed again for
    /// every element it applies to; ordinary stylesheets (many rules, short
    /// values, thousands of elements) are far below it and fully applied.
    #[test]
    fn test_transform_bytes_are_charged_ordinary_sheets_unaffected() {
        use std::fmt::Write as _;
        let value = vec!["translate(1)"; 1000].join(" ");
        let svg = format!(
            "<svg xmlns='http://www.w3.org/2000/svg'><style>g{{transform:{value}}}</style>{}</svg>",
            "<g/>".repeat(100)
        );
        let mut dom = tree(&svg);
        let sheet = dom.stylesheet.clone();
        let index = RuleIndex::new(&sheet);
        // Room for ten applications (property and value bytes each).
        index
            .bytes
            .set(10 * (value.len() + "transform".len()) as u64);
        apply_stylesheet_to_node(&mut dom.root, &index, &[]);
        assert_eq!(index.bytes.get(), 0, "transform bytes charged");
        let moved = dom
            .root
            .children
            .iter()
            .filter(|c| c.transform != Matrix::IDENTITY)
            .count();
        assert_eq!(moved, 10);

        // 500 class rules with a few short declarations each over 5000
        // elements: every element gets its rule.
        let rules = (0..500).fold(String::new(), |mut s, i| {
            let _ = write!(
                s,
                ".c{i}{{fill:#123456;stroke-linecap:round;font-family:Some Sans}}"
            );
            s
        });
        let body = (0..5000).fold(String::new(), |mut s, i| {
            let _ = write!(s, "<rect class='c{}'/>", i % 500);
            s
        });
        let mut dom = tree(&format!(
            "<svg xmlns='http://www.w3.org/2000/svg'><style>{rules}</style>{body}</svg>"
        ));
        let sheet = dom.stylesheet.clone();
        apply_stylesheet(&mut dom, &sheet);
        let rects = dom.root.children.iter().skip(1);
        assert!(rects.clone().all(|r| r.fill.is_some()
            && r.attributes.get("stroke-linecap").map(String::as_str) == Some("round")
            && r.attributes.get("font-family").map(String::as_str) == Some("Some Sans")));
        assert_eq!(rects.count(), 5000);
    }

    /// Each copied declaration is charged the memory it takes, not only
    /// its bytes: a property and a value string (each at least a 32-byte
    /// allocation) and a 48-byte hash-map slot. Short declarations over
    /// many elements used to be charged a few bytes each, about a
    /// thirtieth of their memory.
    #[test]
    fn test_copied_declarations_are_charged_their_memory() {
        const MIN_MEMORY: u64 = 2 * 32 + 48;
        let svg = format!(
            "<svg xmlns='http://www.w3.org/2000/svg'><style>*{{x:1;y:1;r:1;cx:1;cy:1}}</style>{}</svg>",
            "<g/>".repeat(1000)
        );
        let mut dom = tree(&svg);
        let sheet = dom.stylesheet.clone();
        let index = RuleIndex::new(&sheet);
        index.bytes.set(1000 * MIN_MEMORY);
        apply_stylesheet_to_node(&mut dom.root, &index, &[]);
        let copied: usize = std::iter::once(&dom.root)
            .chain(&dom.root.children)
            .map(|n| {
                ["x", "y", "r", "cx", "cy"]
                    .iter()
                    .filter(|p| n.attributes.contains_key(**p))
                    .count()
            })
            .sum();
        assert!(copied > 0);
        assert!(
            copied <= 1000,
            "{copied} declarations copied for {} bytes",
            1000 * MIN_MEMORY
        );
    }

    /// Inherited font families are charged their allocation too, not
    /// only their bytes.
    #[test]
    fn test_inherited_font_family_copies_are_charged_their_memory() {
        let mut dom = tree(&format!(
            "<svg xmlns='http://www.w3.org/2000/svg' font-family='A'>{}</svg>",
            "<text/>".repeat(1000)
        ));
        let has_family = |n: &SvgNode| matches!(&n.kind, crate::dom::SvgNodeKind::Text(t) if t.font_family.is_some());
        for child in &mut dom.root.children {
            if let crate::dom::SvgNodeKind::Text(t) = &mut child.kind {
                t.font_family = None;
            }
        }
        resolve_text_properties_within(&mut dom.root, 100 * 32);
        let copies = dom.root.children.iter().filter(|c| has_family(c)).count();
        assert!(copies > 0);
        assert!(copies <= 100, "{copies} one-byte families copied");
    }

    /// An inherited `font-family` is copied into every descendant `<text>`;
    /// the bytes copied are bounded like those of applied declarations.
    #[test]
    fn test_inherited_font_family_bytes_are_bounded() {
        let family = "M".repeat(64 * 1024);
        let texts = 1200;
        let dom = tree(&format!(
            "<svg xmlns='http://www.w3.org/2000/svg' font-family='{family}'>{}</svg>",
            "<text>a</text>".repeat(texts)
        ));
        let families: Vec<usize> = dom
            .root
            .children
            .iter()
            .map(|c| match &c.kind {
                crate::dom::SvgNodeKind::Text(t) => t.font_family.as_ref().map_or(0, String::len),
                _ => 0,
            })
            .collect();
        let copied: usize = families.iter().sum();
        assert!(
            copied <= MAX_COPIED_STYLE_BYTES,
            "{copied} bytes copied, the cap is {MAX_COPIED_STYLE_BYTES}"
        );
        // Copied until the cap; the remaining texts have no family.
        assert!(families.contains(&family.len()) && families.contains(&0));
    }

    fn tree(svg: &str) -> SvgDom {
        crate::parser::parse_svg(svg).unwrap()
    }

    /// Combinator matching, including the cases a greedy nearest-ancestor
    /// choice gets wrong and a right-nested (hand-built) selector.
    #[test]
    fn test_combinator_matching_semantics() {
        let dom = tree(
            "<svg xmlns='http://www.w3.org/2000/svg'>\
             <a><b id='outer'><x><b id='inner'><c id='target'/></b></x></b></a>\
             <b><c id='orphan'/></b></svg>",
        );
        let root = &dom.root;
        let a = &root.children[0];
        let outer = &a.children[0];
        let x = &outer.children[0];
        let inner = &x.children[0];
        let target = &inner.children[0];
        let chain = [root, a, outer, x, inner];
        let orphan_b = &root.children[1];
        let orphan = &orphan_b.children[0];
        let orphan_chain = [root, orphan_b];

        let check = |selector: &str, expected: bool, orphan_expected: bool| {
            let parsed = CssSelector::parse(selector);
            assert_eq!(parsed.matches(target, &chain), expected, "{selector}");
            assert_eq!(
                parsed.matches(orphan, &orphan_chain),
                orphan_expected,
                "{selector} (orphan)"
            );
        };
        check("c", true, true);
        check("b c", true, true);
        check("b > c", true, true);
        check("a c", true, false);
        check("a > c", false, false);
        // The nearest `b` (inner) is not a child of `a`; the outer one is.
        check("a > b c", true, false);
        check("a > b > c", false, false);
        check("a > b x > b > c", true, false);
        check("a b b c", true, false);
        check("a b b b c", false, false);
        check("x b > c", true, false);
        check("svg > a b#inner > c", true, false);
        check("svg > b > c", false, true);
        check("* * * * * c", true, false);
        check("* * * * * * c", false, false);
        check("c c", false, false);

        // `a (b c)` built by hand nests on the right; it means `a b c`.
        let nested = CssSelector::Descendant(
            Box::new(CssSelector::Element("a".into())),
            Box::new(CssSelector::Child(
                Box::new(CssSelector::Element("b".into())),
                Box::new(CssSelector::Element("c".into())),
            )),
        );
        assert!(nested.matches(target, &chain));
        assert!(!nested.matches(orphan, &orphan_chain));
    }

    /// The budget is counted in elementary steps, so long descendant
    /// selectors over a deep tree stop at it instead of doing
    /// `rules x elements x depth x compounds` work. (This document took
    /// minutes before; each of its 4M evaluations was charged as one.)
    #[test]
    fn test_selector_budget_counts_elementary_steps() {
        let (rules, leaves, nesting) = (2000, 2000, 250);
        let selector = format!("{}rect", "g ".repeat(31));
        let css = format!("{selector}{{fill:red}}").repeat(rules);
        let svg = format!(
            "<svg xmlns='http://www.w3.org/2000/svg'><style>{css}</style>{}{}{}</svg>",
            "<g>".repeat(nesting),
            "<rect/>".repeat(leaves),
            "</g>".repeat(nesting)
        );
        let mut dom = tree(&svg);
        let sheet = dom.stylesheet.clone();
        assert_eq!(sheet.rules.len(), rules);

        // One evaluation: the subject, then 31 nearest-ancestor placements.
        let index = RuleIndex::new(&sheet);
        let mut chain: Vec<&SvgNode> = Vec::new();
        let mut node = &dom.root;
        while let Some(child) = node.children.last() {
            chain.push(node);
            node = child;
        }
        let before = index.budget.get();
        assert_eq!(index.matching(node, &chain).len(), rules);
        let per_rule = (before - index.budget.get()) / u64::try_from(rules).unwrap();
        assert_eq!(
            per_rule, 32,
            "one step per compound when every step matches"
        );

        // The whole cascade: 4M evaluations of 32 steps (plus one for the
        // matching rule's declaration) do not fit in 20M steps. It stops
        // there — the first rects are styled, the rest not.
        let index = RuleIndex::new(&sheet);
        apply_stylesheet_to_node(&mut dom.root, &index, &[]);
        assert_eq!(index.budget.get(), 0, "budget exhausted, work stopped");
        let mut node = &dom.root;
        while node.children.len() == 1 || node.children.iter().any(|c| !c.children.is_empty()) {
            node = node.children.last().unwrap();
        }
        let styled = node.children.iter().filter(|c| c.fill.is_some()).count();
        let affordable = usize::try_from(MAX_SELECTOR_EVALUATIONS).unwrap() / (rules * (32 + 1));
        assert!(
            styled >= affordable - 1 && styled <= affordable + 1,
            "{styled} rects styled, budget covers about {affordable}"
        );
        assert!(node.children[0].fill.is_some());
        assert!(node.children[leaves - 1].fill.is_none());
    }

    /// Applying declarations is charged too: one step per declaration of
    /// each matching rule. A universal rule with thousands of declarations
    /// over thousands of elements used to apply them all, unbounded by the
    /// matching budget, and store every one on every element.
    #[test]
    fn test_declarations_are_charged_and_unknown_properties_dropped() {
        use std::fmt::Write as _;
        let decls = (0..4000).fold(String::new(), |mut decls, i| {
            let _ = write!(decls, "a{i}:x;");
            decls
        });
        let svg = format!(
            "<svg xmlns='http://www.w3.org/2000/svg'><style>*{{{decls}fill:red}}</style>{}</svg>",
            "<g/>".repeat(5000)
        );
        let mut dom = tree(&svg);
        let sheet = dom.stylesheet.clone();
        let index = RuleIndex::new(&sheet);
        // Steps only: the declarations' bytes would reach
        // `MAX_COPIED_STYLE_BYTES` first.
        index.bytes.set(u64::MAX);
        apply_stylesheet_to_node(&mut dom.root, &index, &[]);
        // 5002 elements (root, style, 5000 groups) x (1 match + 4001
        // declarations) is more than the budget: it runs out part-way.
        assert_eq!(index.budget.get(), 0, "declarations charged");
        let styled = dom
            .root
            .children
            .iter()
            .filter(|c| c.fill.is_some())
            .count();
        let affordable = usize::try_from(MAX_SELECTOR_EVALUATIONS).unwrap() / 4002;
        assert!(
            styled + 3 >= affordable && styled <= affordable,
            "{styled} elements styled, budget covers about {affordable}"
        );
        // Only presentation properties are kept on the elements.
        let first = &dom.root.children[1];
        assert!(first.fill.is_some());
        assert!(!first.attributes.contains_key("a0"));
        assert!(!first.attributes.contains_key("a3999"));

        // Known properties are still stored, from rules and inline styles.
        let mut dom = tree(
            "<svg xmlns='http://www.w3.org/2000/svg'><style>rect{stroke-linecap:round;bogus:1}</style>\
             <rect style='visibility:hidden;made-up:2'/></svg>",
        );
        let sheet = dom.stylesheet.clone();
        apply_stylesheet(&mut dom, &sheet);
        let rect = dom.root.children.last().unwrap();
        assert_eq!(
            rect.attributes.get("stroke-linecap").map(String::as_str),
            Some("round")
        );
        assert_eq!(
            rect.attributes.get("visibility").map(String::as_str),
            Some("hidden")
        );
        assert!(!rect.attributes.contains_key("bogus"));
        assert!(!rect.attributes.contains_key("made-up"));
        for property in ["alignment-baseline", "stroke-miterlimit", "y"] {
            assert!(is_presentation_property(property), "{property}");
        }
    }

    /// A compound selector is capped in simple selectors like a complex
    /// one is in compounds: `.a.a.a...` with 300k classes used to be one
    /// evaluation step per element however long it was.
    #[test]
    fn test_compound_with_too_many_simple_selectors_is_dropped() {
        let long = ".a".repeat(300_000);
        assert!(CssSelector::parse_checked(&long).is_none());
        assert!(CssSelector::parse_checked(&format!("g {long} rect")).is_none());
        let sheet = Stylesheet::parse(&format!("{long}{{fill:red}} rect{{fill:blue}}"));
        assert_eq!(sheet.rules.len(), 1, "only the sane rule survives");

        let at_cap = format!("rect{}", ".a".repeat(MAX_COMPOUND_SIMPLE_SELECTORS - 1));
        assert!(CssSelector::parse_checked(&at_cap).is_some());
        let over = format!("rect{}", ".a".repeat(MAX_COMPOUND_SIMPLE_SELECTORS));
        assert!(CssSelector::parse_checked(&over).is_none());
    }

    /// Ordinary compound selectors still match after the cap and the
    /// class-list charging.
    #[test]
    fn test_compound_selector_matches_tag_classes_and_id() {
        let mut dom = tree(
            "<svg xmlns='http://www.w3.org/2000/svg'>\
             <style>rect.a.b#r { fill: red } rect.a.c { fill: blue }</style>\
             <rect id='r' class='x b a'/><rect id='s' class='a b'/></svg>",
        );
        let sheet = dom.stylesheet.clone();
        apply_stylesheet(&mut dom, &sheet);
        let rects: Vec<&SvgNode> = dom
            .root
            .children
            .iter()
            .filter(|c| node_tag_name(c) == "rect")
            .collect();
        assert_eq!(fill_of(rects[0]), Some(Color::from_rgb(255, 0, 0)));
        assert_eq!(fill_of(rects[1]), None);
    }

    /// A class test scans the element's class list, so it is charged by
    /// the list's length: many `.a` rules against elements with thousands
    /// of classes used to cost `rules x classes` per element at one step
    /// per rule.
    #[test]
    fn test_class_tests_are_charged_by_class_list_length() {
        use std::fmt::Write as _;
        let classes = (0..1000).fold(String::new(), |mut classes, i| {
            let _ = write!(classes, "b{i} ");
            classes
        });
        let svg = format!(
            "<svg xmlns='http://www.w3.org/2000/svg'><style>{}</style>{}</svg>",
            ".a{fill:red}".repeat(MAX_STYLESHEET_RULES),
            format!("<rect class='{classes}a'/>").repeat(10)
        );
        let mut dom = tree(&svg);
        let sheet = dom.stylesheet.clone();
        assert_eq!(sheet.rules.len(), MAX_STYLESHEET_RULES);

        let index = RuleIndex::new(&sheet);
        let rect = dom
            .root
            .children
            .iter()
            .find(|c| node_tag_name(c) == "rect")
            .unwrap();
        let before = index.budget.get();
        assert_eq!(
            index.matching(rect, &[&dom.root]).len(),
            MAX_STYLESHEET_RULES
        );
        let charged = before - index.budget.get();
        assert!(
            charged >= 1001 * u64::try_from(MAX_STYLESHEET_RULES).unwrap(),
            "charged {charged} for 10k tests over 1001 classes"
        );

        // 10k rules x 1001 classes per element: the budget runs out on
        // the second element and the rest are left unstyled.
        let index = RuleIndex::new(&sheet);
        apply_stylesheet_to_node(&mut dom.root, &index, &[]);
        assert_eq!(index.budget.get(), 0, "budget exhausted, work stopped");
        assert!(dom.root.children.last().unwrap().fill.is_none());
    }

    #[test]
    fn test_tag_tests_are_charged_by_tag_length() {
        // Element names are user-controlled: a tag test that compares
        // 10 KB of name must cost more than one step.
        let long = format!("{}a", "x".repeat(10_000 - 1));
        let probe = format!("{}b", "x".repeat(10_000 - 1));
        let svg = format!(
            "<svg xmlns='http://www.w3.org/2000/svg'><style>{probe} rect{{fill:red}}</style><{long}><rect/></{long}></svg>"
        );
        let dom = tree(&svg);
        let sheet = dom.stylesheet.clone();
        assert_eq!(sheet.rules.len(), 1);
        let parent = dom
            .root
            .children
            .iter()
            .find(|c| node_tag_name(c) == long)
            .expect("the long-named element");
        let rect = parent
            .children
            .iter()
            .find(|c| node_tag_name(c) == "rect")
            .expect("its rect");
        let index = RuleIndex::new(&sheet);
        let before = index.budget.get();
        assert_eq!(index.matching(rect, &[&dom.root, parent]).len(), 0);
        let charged = before - index.budget.get();
        assert!(
            charged >= 10_000 / NAME_BYTES_PER_STEP as u64,
            "charged {charged} for a 10 KB tag comparison"
        );
    }

    /// A rejected subject costs a single step however long the selector.
    #[test]
    fn test_complex_selector_rejects_subject_in_one_step() {
        let sheet = Stylesheet::parse(&format!("{}rect.missing{{fill:red}}", "g ".repeat(31)));
        let dom = tree(&format!(
            "<svg xmlns='http://www.w3.org/2000/svg'>{}<rect/>{}</svg>",
            "<g>".repeat(200),
            "</g>".repeat(200)
        ));
        let index = RuleIndex::new(&sheet);
        let mut chain: Vec<&SvgNode> = Vec::new();
        let mut node = &dom.root;
        while let Some(child) = node.children.last() {
            chain.push(node);
            node = child;
        }
        // Indexed under the class, so a rect without it is not even a
        // candidate ...
        assert_eq!(index.matching(node, &chain).len(), 0);
        assert_eq!(index.budget.get(), MAX_SELECTOR_EVALUATIONS);
        // ... and evaluated directly it stops at the subject.
        let mut steps = 1000;
        let verdict = match_parts(
            &index.parts[0],
            &{
                let mut c = chain.clone();
                c.push(node);
                c
            },
            &mut MatchScratch::default(),
            &mut steps,
        );
        assert_eq!((verdict, steps), (Some(false), 999));
    }

    /// `@media` blocks: `all` / `screen` (and an empty query) apply, `print`
    /// and feature queries do not, and no at-rule's body leaks into rules.
    #[test]
    fn test_media_blocks() {
        let selectors = |css: &str| -> Vec<String> {
            Stylesheet::parse(css)
                .rules
                .iter()
                .map(|r| match &r.selector {
                    CssSelector::Element(tag) => tag.clone(),
                    other => format!("{other:?}"),
                })
                .collect()
        };
        assert_eq!(
            selectors(
                "a{fill:red}\
                 @media screen{b{fill:red} @media all{c{fill:red}} @media print{x{fill:red}}}\
                 @media print{x{fill:red}}\
                 @media all{d{fill:red}}\
                 @media{e{fill:red}}\
                 @media only screen{f{fill:red}}\
                 @media print, screen{g{fill:red}}\
                 @media not print{h{fill:red}}\
                 @media not screen{x{fill:red}}\
                 @media NOT ALL{x{fill:red}}\
                 @media (min-width: 100px){x{fill:red}}\
                 @media screen and (min-width: 100px){x{fill:red}}\
                 @media not print and (color){x{fill:red}}\
                 @media speech, tv{x{fill:red}}\
                 @MEDIA SCREEN{i{fill:red}}\
                 @font-face{font-family:x}\
                 @keyframes k{from{fill:red}to{fill:blue}}\
                 @supports (display:grid){x{fill:red}}\
                 @mediaquery{x{fill:red}}\
                 z{fill:red}"
            ),
            ["a", "b", "c", "d", "e", "f", "g", "h", "i", "z"]
        );
        // Nesting deeper than the limit is dropped, not recursed into.
        let deep = format!(
            "{}q{{fill:red}}{}",
            "@media all{".repeat(MAX_MEDIA_NESTING + 5),
            "}".repeat(MAX_MEDIA_NESTING + 5)
        );
        assert_eq!(selectors(&deep), Vec::<String>::new());
        let shallow = format!(
            "{}q{{fill:red}}{}",
            "@media all{".repeat(MAX_MEDIA_NESTING),
            "}".repeat(MAX_MEDIA_NESTING)
        );
        assert_eq!(selectors(&shallow), ["q"]);
        // The rule cap holds inside blocks too.
        let many = format!(
            "@media screen{{{}}}",
            "a{fill:red}".repeat(MAX_STYLESHEET_RULES + 9)
        );
        assert_eq!(Stylesheet::parse(&many).rules.len(), MAX_STYLESHEET_RULES);
    }

    /// De-duplicating an element's classes is linear in their number: a
    /// `class` attribute with hundreds of thousands of names used to cost a
    /// quadratic scan (minutes).
    #[test]
    fn test_many_classes_on_one_element_are_matched_in_linear_time() {
        use std::fmt::Write;
        let mut classes = String::new();
        for i in 0..400_000 {
            write!(classes, "c{i} ").unwrap();
        }
        // Repeats must still apply their rule only once.
        classes.push_str("q q c7");
        let svg = format!(
            "<svg xmlns=\"http://www.w3.org/2000/svg\"><style>.q{{fill:red}}</style>\
             <rect class=\"{classes}\" width=\"1\" height=\"1\"/></svg>"
        );
        let mut dom = crate::parse_svg(&svg).unwrap();
        let sheet = dom.stylesheet.clone();
        let index = RuleIndex::new(&sheet);
        let start = std::time::Instant::now();
        let matched = index.matching(&dom.root.children[1], &[&dom.root]);
        assert!(
            start.elapsed() < crate::time_bound(2),
            "{:?}",
            start.elapsed()
        );
        assert_eq!(matched, vec![0]);
        apply_stylesheet(&mut dom, &sheet);
        assert!(matches!(
            dom.root.children[1].fill,
            Some(SvgPaint::Color(c)) if c.red() == 255
        ));
    }

    fn first_text(node: &SvgNode) -> Option<&crate::dom::SvgText> {
        if let crate::dom::SvgNodeKind::Text(text) = &node.kind {
            return Some(text);
        }
        node.children.iter().find_map(first_text)
    }

    /// `<text>` inherits `font-family`, `font-size`, `font-weight` and
    /// `text-anchor` from its ancestors' presentation attributes.
    #[test]
    fn test_text_inherits_font_attributes_from_ancestors() {
        let dom = crate::parse_svg(
            "<svg xmlns='http://www.w3.org/2000/svg' font-family='Root Sans'>\
             <g font-size='30' font-weight='bold' text-anchor='middle'><g>\
             <text>a</text></g></g></svg>",
        )
        .unwrap();
        let text = first_text(&dom.root).unwrap();
        assert_eq!(text.font_family.as_deref(), Some("Root Sans"));
        assert!((text.font_size - 30.0).abs() < 1e-6);
        assert_eq!(text.font_weight, 700);
        assert_eq!(text.text_anchor, crate::dom::TextAnchor::Middle);

        // The element's own attributes win; a relative size applies to the
        // inherited one.
        let dom = crate::parse_svg(
            "<svg xmlns='http://www.w3.org/2000/svg'>\
             <g font-size='30' font-weight='bold' font-family='A' text-anchor='end'>\
             <text font-size='2em' font-weight='300' font-family='B' text-anchor='start'>a</text>\
             <text font-size='50%'>b</text><text font-size='7'>c</text></g></svg>",
        )
        .unwrap();
        let texts: Vec<_> = dom.root.children[0]
            .children
            .iter()
            .filter_map(first_text)
            .collect();
        assert!((texts[0].font_size - 60.0).abs() < 1e-6);
        assert_eq!(texts[0].font_weight, 300);
        assert_eq!(texts[0].font_family.as_deref(), Some("B"));
        assert_eq!(texts[0].text_anchor, crate::dom::TextAnchor::Start);
        assert!((texts[1].font_size - 15.0).abs() < 1e-6);
        assert!((texts[2].font_size - 7.0).abs() < 1e-6);

        // Nothing specified anywhere: the defaults stay.
        let dom = crate::parse_svg("<svg xmlns='http://www.w3.org/2000/svg'><text>a</text></svg>")
            .unwrap();
        let text = first_text(&dom.root).unwrap();
        assert!((text.font_size - 12.0).abs() < 1e-6);
        assert_eq!(text.font_weight, 400);
        assert_eq!(text.font_family, None);
    }

    /// The same inheritance applies to font properties set through CSS, on
    /// an ancestor or on the text itself.
    #[test]
    fn test_text_inherits_font_properties_from_css() {
        let mut dom = crate::parse_svg(
            "<svg xmlns='http://www.w3.org/2000/svg'>\
             <style>.big { font-size: 40px; font-family: 'Css Sans'; font-weight: bold } \
             .own { font-size: 9px } #i { font-size: inherit }</style>\
             <g class='big'><text>a</text><text class='own'>b</text>\
             <text font-size='5'>c</text><text id='i' font-size='5'>d</text></g>\
             <g style='text-anchor: end'><text>e</text></g></svg>",
        )
        .unwrap();
        let sheet = dom.stylesheet.clone();
        apply_stylesheet(&mut dom, &sheet);
        let texts: Vec<_> = dom.root.children[1]
            .children
            .iter()
            .filter_map(first_text)
            .collect();
        assert!((texts[0].font_size - 40.0).abs() < 1e-6);
        assert_eq!(texts[0].font_family.as_deref(), Some("Css Sans"));
        assert_eq!(texts[0].font_weight, 700);
        assert!((texts[1].font_size - 9.0).abs() < 1e-6, "own rule wins");
        assert!(
            (texts[2].font_size - 5.0).abs() < 1e-6,
            "own attribute wins"
        );
        assert!((texts[3].font_size - 40.0).abs() < 1e-6, "inherit");
        let anchored = first_text(&dom.root.children[2]).unwrap();
        assert_eq!(anchored.text_anchor, crate::dom::TextAnchor::End);

        // Applying the stylesheet again changes nothing.
        let before = format!("{:?}", dom.root);
        apply_stylesheet(&mut dom, &sheet);
        assert_eq!(format!("{:?}", dom.root).len(), before.len());
    }
}
