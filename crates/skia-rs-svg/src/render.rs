//! SVG rendering to canvas.
//!
//! Walks the `SvgDom`, resolves paint references (gradients), applies the
//! parsed CSS stylesheet, and decodes `<image>` data URIs through
//! skia-rs-codec. Clip paths are applied via `Canvas::clip_path` using the
//! union of geometry inside the referenced `<clipPath>` element. Nested
//! `<svg>` elements and instantiated `<symbol>`s establish their own
//! viewport (position, size, viewBox mapping, clip). Luminance and alpha
//! `<mask>`s, `<pattern>` fills and `<filter>`s made of a chain of
//! `feGaussianBlur`, `feOffset` and `feDropShadow` are rendered through
//! offscreen layers, cropped to the mask or filter region.
//!
//! # Text
//!
//! `<text>` is drawn from glyph outlines, which need a font. This crate
//! bundles none and never reads system fonts, so the plain entry points
//! ([`render_svg`], [`render_svg_to_surface`], [`render_svg_string`], …)
//! draw **no text**. Supply fonts through [`SvgRenderOptions`] — an
//! embedder's [`SvgFontProvider`], a font manager for `font-family`
//! matching, or a default typeface — and one of the `*_with_options`
//! functions to have text shaped and drawn.
//!
//! # Limits
//!
//! SVG documents are untrusted input, so the walk is bounded: recursion
//! depth is capped, `<use>`, mask and pattern cycles are detected, and every
//! render has work budgets so that neither reference fan-out nor a few
//! expensive elements can run (effectively) forever:
//!
//! - a node budget ([`MAX_RENDER_NODES`]) charged per element visited, and
//!   additionally by geometry size for everything instantiated through
//!   `<use>` — which is what multiplies work without growing the file;
//! - the work budget: every operation is charged, before it runs, what it
//!   will cost in two measures, and only runs if both fit. Its draw cost
//!   ([`MAX_RENDER_DRAW_COST`], [`SvgRenderOptions::draw_cost_budget`])
//!   estimates rasterization time from the device area it covers and the
//!   edges and points it makes the rasterizer walk; running out ends the
//!   render. Its pixel work ([`SvgRenderOptions::max_pixel_work`]) counts
//!   the device pixels it touches — shapes, decoded images, pattern tiles,
//!   the layers of translucent, masked and filtered elements (bounded by
//!   their content, mask region or filter region and what the filter reads
//!   around it) and filter passes; an
//!   operation that no longer fits is skipped and the render goes on with
//!   what does;
//! - an optional deadline ([`SvgRenderOptions::deadline`]) after which no
//!   further element is drawn, for the work neither measure accounts for
//!   exactly;
//! - masks and pattern tiles nest at most [`MAX_RESOURCE_DEPTH`] deep, and
//!   the layers open at once (opacity, mask and filter layers), whatever
//!   their kind, are bounded together both by the memory they hold and by
//!   the work they do as they close (compositing them and a mask, a
//!   filter's passes), which may run after the deadline;
//! - the geometry of one `<clipPath>` is limited to
//!   [`MAX_CLIP_PATH_POINTS`] points;
//! - `<image>` data is decoded once per element and render, against a
//!   budget of [`MAX_IMAGE_PIXELS`] decoded pixels (which also bounds the
//!   memory the decoded pictures hold);
//! - opacity layers are sized to their content where that is cheap to
//!   bound (else to the clip) and charged by area against
//!   [`MAX_LAYER_PIXELS`]; a translucent group over that budget, or nested
//!   in more than 16 others, is not drawn;
//! - a dashed stroke is charged draw cost for every dash it produces (and
//!   for the entries of its pattern); a stroke that would produce more than
//!   [`MAX_DASH_COUNT`] dashes is drawn solid, as Skia does;
//! - every element visit, and every application of a resource element, is
//!   charged draw cost by the size of the element's attributes, so that
//!   re-reading them however often references repeat an element stays
//!   within the budget.

use crate::css::apply_stylesheet;
use crate::dom::{
    AlignX, AlignY, GradientStop, GradientUnits, MAX_NESTING_DEPTH, MeetOrSlice,
    PreserveAspectRatio, SpreadMethod, SvgDom, SvgImage, SvgNode, SvgNodeKind, SvgPaint, SvgRect,
    SvgText, TextAnchor,
};
use crate::parser::{
    GRADIENT_HREF_ATTR, LengthContext, LengthType, ROOT_HEIGHT_PERCENT_ATTR,
    ROOT_WIDTH_PERCENT_ATTR, parse_preserve_aspect_ratio, parse_viewbox,
};
use base64::Engine;
use base64::engine::general_purpose::STANDARD;
use skia_rs_canvas::{Canvas, ClipOp, SaveLayerFlags, SaveLayerRec, Surface};
use skia_rs_codec::{Image, decode_image, get_image_dimensions};
use skia_rs_core::{AlphaType, Color, Color4f, ColorType, ImageInfo, Matrix, Point, Rect, Scalar};
use skia_rs_paint::{
    BlendMode, BlurImageFilter, ColorFilter, ComposeImageFilter, DropShadowImageFilter,
    ImageFilterRef, ImageShader, LinearGradient as PaintLinearGradient, OffsetImageFilter, Paint,
    RadialGradient as PaintRadialGradient, SamplingOptions, ShaderRef, StrokeCap, StrokeJoin,
    Style, TileMode, TwoPointConicalGradient,
};
use skia_rs_path::{DashEffect, FillType, Path, PathBuilder, PathEffectRef, PathElement};
use skia_rs_text::{Font, FontMgr, FontStyle, FontWeight, Shaper, Typeface, TypefaceRef};
use std::cell::{Cell, RefCell};
use std::collections::HashMap;
use std::rc::Rc;
use std::sync::Arc;

/// Maximum recursion depth of the render walk, counting element nesting and
/// `<use>`, mask and pattern indirection (each can add a whole subtree's
/// depth). Guards the stack for programmatically built DOMs (parsed ones are
/// already limited to [`MAX_NESTING_DEPTH`]) and for long reference chains.
const MAX_RENDER_DEPTH: usize = MAX_NESTING_DEPTH + 64;

/// Maximum number of `<use>` instantiations nested inside one another.
const MAX_USE_DEPTH: u32 = 64;

/// How deep masks and pattern tiles may nest inside one another.
///
/// A mask whose content is filled with a pattern whose content is masked, …:
/// each level renders through an offscreen buffer, and real documents nest
/// one or two. A mask nested deeper is ignored; a pattern nested deeper
/// paints nothing.
pub const MAX_RESOURCE_DEPTH: u32 = 8;

/// Default for [`SvgRenderOptions::max_pixel_work`]: a few seconds of
/// rendering in an optimized build.
pub const DEFAULT_MAX_PIXEL_WORK: u64 = 1 << 28;

/// The layers open at once may always hold this many times the canvas
/// area, and leave at least as much work for when they close (see
/// `RenderContext::open_layer`).
const MIN_OPEN_LAYER_CANVASES: u64 = 8;

/// The work the layers open at once leave for when they close may exceed
/// what they may hold by this many times the canvas area (see
/// `RenderContext::open_layer`): enough for a filter's passes over a
/// page-size layer — a drop shadow (seven passes over a layer a little
/// larger than the page) with a wide blur (six passes) nested in it, and
/// the translucent groups and masks inside them — on any canvas.
const CLOSE_WORK_CANVASES: u64 = 12;

/// The pixel work of a mask's layers per pixel: the element layer, the mask
/// layer, and compositing the mask's luminance into the element.
const MASK_LAYER_COST: u64 = 6;

/// The most pixels one `<image>` may announce (128 MiB of RGBA): a small
/// compressed image can declare an enormous size, and decoding allocates it
/// all at once.
const MAX_DECODED_IMAGE_PIXELS: u64 = 1 << 25;

/// Maximum number of primitives in a `<filter>`. Each one wraps the chain
/// built so far, and applying or dropping the chain recurses through every
/// level. A longer filter is ignored.
const MAX_FILTER_PRIMITIVES: usize = 16;

/// Largest side, in pixels, of the offscreen tile a `<pattern>` is rendered
/// into. A pattern drawn at a larger device size is sampled up from this.
const MAX_PATTERN_TILE_DIMENSION: Scalar = 2048.0;

/// Node budget of one render.
///
/// One unit is charged per element visited (including
/// elements reached repeatedly through `<use>` and elements walked to build
/// clip paths), plus — for elements instantiated through `<use>` — a charge
/// proportional to the size of what is drawn (path points, text length,
/// image area). Once spent, the rest of the document is skipped. Bounds the
/// work of documents whose `<use>` references fan out exponentially, and
/// keeps such fan-out from multiplying an expensive element.
pub const MAX_RENDER_NODES: u32 = 1_000_000;

/// Maximum number of pixels decoded from `<image>` elements in one render.
///
/// Each element's data is decoded once (however often `<use>` instantiates
/// it) and stays cached until the render ends; an image that does not fit
/// the remaining budget is not drawn.
///
/// An image is charged what it actually decoded to — its pixel count, or a
/// quarter of its size in bytes where that is more — whatever its header
/// announced, so the decoded pictures of one render never hold more than
/// `4 * MAX_IMAGE_PIXELS` bytes (256 MiB). An image whose header understates
/// its size ends image decoding for the rest of the render.
pub const MAX_IMAGE_PIXELS: u64 = 1 << 26;

/// Default draw-cost budget of one render (see
/// [`SvgRenderOptions::draw_cost_budget`], which sets another).
///
/// Every fill, stroke, glyph and image is charged, before it is drawn, an
/// estimate of the rasterization work it causes: one unit per device pixel
/// of its bounding box inside the clip (more for gradient fills and
/// images), a number of units per scanline each of its edges crosses inside
/// the clip (a stroke has two edges per segment, plus joins and caps as wide
/// as the stroke), and a number of units per path point (more for strokes).
/// Geometry outside the clip costs next to nothing; each draw also has a
/// small fixed cost. Each dash of
/// a dashed stroke is charged too, as are the stops of every gradient
/// shader built and the characters of every text shaped, and every element
/// visited (and every resource applied) is charged by the size of its
/// attributes.
///
/// Clipping is charged too: an anti-aliased clip (a `clip-path`, or the
/// viewport of a nested `<svg>`) is a coverage mask, charged by its area
/// when it is built and again, at a small fraction, for every element
/// rendered under it. Clips that need no mask are free: a rectangle that
/// contains everything visible, or one whose edges lie on device pixel
/// boundaries.
///
/// Draw cost is one of the two measures of the render's work budget (the
/// other is [`SvgRenderOptions::max_pixel_work`]). Once the draw cost is
/// spent the render ends: the element that did not fit and everything after
/// it in document order is not drawn, and the render reports it
/// ([`SvgRenderOutcome::budget_exceeded`]). The budget does not
/// depend on the canvas size; this default corresponds to filling a
/// 4-megapixel canvas well over a hundred times, which takes on the order
/// of ten seconds on a typical machine. That is generous for documents the
/// caller trusts and too much for untrusted input: see
/// [`SvgRenderOptions::with_draw_cost_budget`].
pub const MAX_RENDER_DRAW_COST: u64 = 1 << 29;

/// Maximum number of points in the combined geometry of one `<clipPath>`
/// (after following `<use>` references, which can repeat a shape without
/// growing the file).
///
/// A clip path over the limit clips everything: the elements referencing it
/// are not drawn.
pub const MAX_CLIP_PATH_POINTS: usize = 1 << 18;

// The draw-cost unit is the time the rasterizer takes to blend one pixel
// of a solid fill (measured at 16 to 28 ns; about 19 ns); the
// other costs are measured rasterization times in that unit, rounded up.

/// Draw-cost units charged for any draw call: its set-up, whatever it
/// covers (a 2x2 rectangle takes 0.6 to 0.8 µs to draw, on canvases from
/// 100 to 30 000 rows: the set-up does not grow with the canvas).
const DRAW_BASE_COST: u64 = 48;
/// Draw-cost units per point of a filled path (measured at 80 ns a point
/// for short lines, 120 ns for flat quadratic curves, which the rasterizer
/// subdivides; glyph outlines are mostly such curves).
const FILL_POINT_COST: u64 = 8;
/// Draw-cost units per point of a stroked path (the stroker's own work).
const STROKE_POINT_COST: u64 = 160;
/// Additional draw-cost units per point of a stroke with round joins or
/// caps.
const ROUND_STROKE_POINT_COST: u64 = 96;
/// Draw-cost units per scanline crossed by one edge.
const CROSSING_COST: f64 = 12.0;
/// A path whose legs crossing the clip's scanlines number more than two to
/// this power has each crossing charged [`CROSSING_COST`] times the base-2
/// logarithm of that number over this. The rasterizer sorts the edges
/// crossing each scanline: in close to linear time while their order
/// barely changes from one scanline to the next, but in `a log a` for `a`
/// edges whose order does change (a zigzag of a million random legs across
/// a few rows measured at 24 to 31 ns a unit when charged
/// [`CROSSING_COST`] alone).
const SORTED_CROSSINGS_LOG2: f64 = 11.0;
/// Draw-cost units per covered device pixel for a gradient paint.
const GRADIENT_PIXEL_COST: f64 = 4.0;
/// Draw-cost units per covered device pixel for an image.
const IMAGE_PIXEL_COST: f64 = 2.0;
/// Device pixels of a new anti-aliased clip mask per draw-cost unit charged
/// for building it.
const CLIP_PIXELS_PER_UNIT: f64 = 2.0;
/// Device pixels of the clip mask in force per draw-cost unit charged for
/// every element rendered under it.
const MASK_PIXELS_PER_UNIT: u64 = 2048;

/// Maximum total area, in device pixels, of the offscreen layers one render
/// opens for group `opacity`.
///
/// A group whose layer does not fit the remaining budget is not drawn
/// (drawn without its layer it would show at full opacity), and the render
/// reports it ([`SvgRenderOutcome::budget_exceeded`]).
pub const MAX_LAYER_PIXELS: u64 = 1 << 27;

/// Formerly the most dashes all dashed strokes of one render could
/// produce. No longer used: each stroke is bounded by [`MAX_DASH_COUNT`]
/// (as in Skia), and dashes are charged to the draw cost.
#[deprecated(
    since = "0.5.2",
    note = "dashes are bounded per stroke by MAX_DASH_COUNT and charged to the draw cost"
)]
pub const MAX_RENDER_DASHES: u64 = 50_000;

/// Maximum number of dashes one dashed stroke may produce.
///
/// Skia's `SkDashPath` `kMaxDashCount`. A stroke whose pattern would
/// produce more is drawn solid, and the render reports it
/// ([`SvgRenderOutcome::budget_exceeded`]). Text is dashed glyph by glyph,
/// as in Skia, so the limit applies to each glyph's outline.
pub const MAX_DASH_COUNT: u64 = 1_000_000;

/// Draw-cost units charged per dash of a dashed stroke, besides the pixels
/// the stroke covers: each dash is a separate contour the dasher emits and
/// the stroker outlines and caps (measured at about 20 units a dash, 60
/// with round caps).
const DASH_COST: u64 = 128;

/// Draw-cost units charged per stop each time a gradient's shader is built
/// (collecting, premultiplying and pinning its stops: measured at 16 to 28
/// ns a stop). A shader is built once per gradient element and object
/// bounding box (see [`RenderContext::gradient_for`]).
const GRADIENT_STOP_COST: u64 = 2;

/// Draw-cost units charged per character each time a text element is
/// shaped, which is every time it is rendered (measured at 190 to 270 ns a
/// character).
const SHAPE_CHAR_COST: u64 = 16;

/// Draw-cost units charged per glyph of a rendered text element, with or
/// without an outline, for looking its outline up (measured at 20 to 90 ns
/// a glyph); drawing an outline is charged besides.
const GLYPH_COST: u64 = 5;

/// Draw-cost units charged per byte of an element's attributes and other
/// text each time it is visited or applied (see
/// [`RenderContext::charge_node`]). Reading a byte costs far less than a
/// unit, so this bounds the renderer's attribute work at a small fraction
/// of the time the draw-cost budget allows; ordinary documents spend a
/// negligible share of the budget on it.
const ATTRIBUTE_BYTE_COST: u64 = 2;

/// Node-budget units charged per character of text instantiated through
/// `<use>` (a path is charged one unit per point; a glyph outline is a few
/// dozen points).
const USE_UNITS_PER_CHAR: usize = 32;

/// Images instantiated through `<use>` are charged one node-budget unit per
/// this many device pixels they cover.
const USE_PIXELS_PER_UNIT: Scalar = 64.0;

/// Largest subtree (in elements) whose bounds are computed to size an
/// opacity layer; larger or more complex groups get a clip-sized layer.
const MAX_LAYER_BOUNDS_NODES: usize = 256;

/// Maximum number of simultaneously open opacity layers. Each layer
/// allocates a buffer up to the size of the canvas, so a translucent group
/// nested deeper is not drawn (and the render reports it) rather than
/// allocating without bound.
const MAX_LAYER_DEPTH: u32 = 16;

/// Maximum length of a gradient `href` chain followed to find inherited
/// stops. Also what terminates a reference cycle.
const MAX_GRADIENT_HREF_DEPTH: usize = 16;

/// Maximum `<use>` indirection followed while collecting clip geometry.
const MAX_CLIP_USE_DEPTH: usize = 32;

/// Elements that are never rendered directly; their children must not be
/// drawn by the normal walk (`<symbol>` is handled separately because it
/// renders when instantiated by `<use>`).
const NON_RENDERED_ELEMENTS: &[&str] = &[
    // Paint servers and effects, rendered only by reference.
    "mask",
    "pattern",
    "marker",
    "filter",
    "title",
    "desc",
    "metadata",
    "style",
    "script",
    "font",
    "cursor",
    "foreignObject",
];

/// Resolved, inheritable presentation state threaded down the render walk.
///
/// Mirrors the inherited half of `SkSVGPresentationContext` — every field
/// here is a CSS-inherited property, initialised to the values from
/// `SkSVGPresentationAttributes::MakeInitial`. `opacity` is deliberately
/// absent: it composites the element as a unit and is handled per node.
///
/// Inherited values are shared, not copied: the paints borrow the element
/// that specified them and the dash array is reference-counted, so deriving
/// a child's state costs the same however long the inherited values are.
#[derive(Clone)]
struct PresentationState<'a> {
    /// Fill paint selector (initial: black).
    fill: &'a SvgPaint,
    /// Stroke paint selector (initial: none).
    stroke: &'a SvgPaint,
    /// Stroke width in user units (initial: 1).
    stroke_width: Scalar,
    /// Fill opacity (initial: 1).
    fill_opacity: Scalar,
    /// Stroke opacity (initial: 1).
    stroke_opacity: Scalar,
    /// `color` property, resolves `currentColor` (initial: black).
    color: Color,
    /// Fill rule (initial: nonzero winding).
    fill_rule: FillType,
    /// Stroke line cap (initial: butt).
    stroke_cap: StrokeCap,
    /// Stroke line join (initial: miter).
    stroke_join: StrokeJoin,
    /// Dash intervals in user units (initial: none).
    dash_array: Option<Rc<[Scalar]>>,
    /// Dash phase in user units (initial: 0).
    dash_offset: Scalar,
    /// `visibility` (initial: visible). Unlike `display`, a hidden element
    /// still renders descendants that set `visibility="visible"`.
    visible: bool,
    /// Size, in user units, of the nearest enclosing viewport (the root's
    /// viewBox, or the one a nested `<svg>` / `<symbol>` established).
    /// Not a CSS property: it is what percentage lengths of a nested
    /// viewport element resolve against.
    viewport: (Scalar, Scalar),
}

/// The initial fill: black.
const INITIAL_FILL: &SvgPaint = &SvgPaint::Color(Color::BLACK);

/// The bytes of the text an element carries that rendering it may read
/// again each time: its attributes (names and values), id and classes, the
/// reference of a `<use>`, the tag of an element without a typed kind, and
/// the content and font family of a `<text>`. See
/// [`RenderContext::charge_node`].
///
/// Geometry (charged as points), image data (decoded once per render) and
/// paint references (charged where they are resolved, since they are
/// inherited) are not counted.
fn node_bytes(node: &SvgNode) -> u64 {
    let attributes: usize = node
        .attributes
        .iter()
        .map(|(key, value)| key.len() + value.len())
        .sum();
    let classes: usize = node.classes.iter().map(String::len).sum();
    let kind = match &node.kind {
        SvgNodeKind::Use(href) => href.len(),
        SvgNodeKind::Unknown(tag) => tag.len(),
        SvgNodeKind::Text(text) => {
            text.content.len() + text.font_family.as_ref().map_or(0, String::len)
        }
        _ => 0,
    };
    let total = attributes
        .saturating_add(classes)
        .saturating_add(kind)
        .saturating_add(node.id.as_ref().map_or(0, String::len));
    u64::try_from(total).unwrap_or(u64::MAX)
}

impl<'a> PresentationState<'a> {
    /// The document-root initial presentation state
    /// (`SkSVGPresentationAttributes::MakeInitial`).
    const fn initial(viewport: (Scalar, Scalar)) -> Self {
        Self {
            fill: INITIAL_FILL,
            stroke: &SvgPaint::None,
            stroke_width: 1.0,
            fill_opacity: 1.0,
            stroke_opacity: 1.0,
            color: Color::BLACK,
            fill_rule: FillType::Winding,
            stroke_cap: StrokeCap::Butt,
            stroke_join: StrokeJoin::Miter,
            dash_array: None,
            dash_offset: 0.0,
            visible: true,
            viewport,
        }
    }

    /// Derive the child state for `node`: start from the parent (inheritance)
    /// and override with any properties the element specifies.
    fn resolve(&self, node: &'a SvgNode) -> Self {
        let mut s = self.clone();
        // `color` is resolved first so that a `fill="currentColor"` on the
        // same element sees this element's `color`.
        if let Some(c) = node.color {
            s.color = c;
        }
        if let Some(f) = &node.fill {
            s.fill = f;
        }
        if let Some(st) = &node.stroke {
            s.stroke = st;
        }
        if let Some(w) = node.stroke_width {
            s.stroke_width = w;
        }
        if let Some(o) = node.fill_opacity {
            s.fill_opacity = o;
        }
        if let Some(o) = node.stroke_opacity {
            s.stroke_opacity = o;
        }
        if let Some(v) = node.attributes.get("fill-rule") {
            s.fill_rule = match v.trim() {
                "evenodd" => FillType::EvenOdd,
                _ => FillType::Winding,
            };
        }
        if let Some(v) = node.attributes.get("stroke-linecap") {
            s.stroke_cap = match v.trim() {
                "round" => StrokeCap::Round,
                "square" => StrokeCap::Square,
                _ => StrokeCap::Butt,
            };
        }
        if let Some(v) = node.attributes.get("stroke-linejoin") {
            s.stroke_join = match v.trim() {
                "round" => StrokeJoin::Round,
                "bevel" => StrokeJoin::Bevel,
                _ => StrokeJoin::Miter,
            };
        }
        if let Some(v) = node.attributes.get("stroke-dasharray")
            && v.trim() != "inherit"
        {
            s.dash_array = parse_dash_array(v);
        }
        if let Some(v) = node.attributes.get("stroke-dashoffset") {
            // Unparseable or non-finite offsets are ignored.
            if let Some(offset) = crate::parser::try_parse_length(v) {
                s.dash_offset = offset;
            }
        }
        if let Some(v) = node.attributes.get("visibility") {
            match v.trim() {
                "visible" => s.visible = true,
                "hidden" | "collapse" => s.visible = false,
                _ => {}
            }
        }
        s
    }
}

/// Parse a `stroke-dasharray` value into user-unit intervals. Returns `None`
/// (no dashing) for `none`, empty, or all-zero patterns, and for invalid
/// lists: any unparseable, non-finite or negative entry disables dashing
/// (SVG 1.1 §11.4).
fn parse_dash_array(s: &str) -> Option<Rc<[Scalar]>> {
    let s = s.trim();
    if s.is_empty() || s == "none" {
        return None;
    }
    let intervals: Rc<[Scalar]> = s
        .split(|c: char| c == ',' || c.is_whitespace())
        .filter(|t| !t.is_empty())
        .map(|t| crate::parser::try_parse_length(t).filter(|v| *v >= 0.0))
        .collect::<Option<_>>()?;
    let sum: Scalar = intervals.iter().sum();
    if intervals.is_empty() || !sum.is_finite() || sum <= 0.0 {
        None
    } else {
        Some(intervals)
    }
}

/// What a `<text>` element asks of a font, for an [`SvgFontProvider`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SvgFontQuery {
    /// The `font-family` list in priority order, without quotes. Generic
    /// families (`serif`, `sans-serif`, `monospace`…) are passed through as
    /// written. Empty when the element names no family.
    pub families: Vec<String>,
    /// The `font-weight` (400 is normal, 700 is bold).
    pub weight: u16,
    /// Whether `font-style` is `italic` or `oblique`.
    pub italic: bool,
}

/// Supplies the typefaces `<text>` elements are drawn with.
///
/// An embedder with its own font collection implements this so SVG text
/// uses the same fonts as the rest of its content. When there is no
/// provider, or it returns `None`, the typeface comes from
/// [`SvgRenderOptions::font_mgr`] and then
/// [`SvgRenderOptions::default_typeface`]; without any of them the text is
/// not drawn.
pub trait SvgFontProvider: Send + Sync {
    /// The typeface that best matches `query`, or `None` to fall back.
    fn typeface(&self, query: &SvgFontQuery) -> Option<TypefaceRef>;
}

/// Fonts for rendering `<text>`, and the limits of one render.
///
/// The plain render functions use `SvgRenderOptions::default()`, which has
/// no fonts — and without a font no text is drawn (this crate bundles no
/// font and does not read system fonts).
///
/// # Examples
///
/// ```no_run
/// use skia_rs_svg::{SvgRenderOptions, render_svg_string_with_options};
/// use skia_rs_text::Typeface;
/// use std::sync::Arc;
///
/// let font_bytes: Vec<u8> = std::fs::read("font.ttf").unwrap();
/// let typeface = Arc::new(Typeface::from_data(font_bytes).unwrap());
/// let options = SvgRenderOptions::new().with_default_typeface(typeface);
/// let svg = r#"<svg xmlns="http://www.w3.org/2000/svg" width="100" height="40">
///     <text x="5" y="30" font-size="24">Hi</text></svg>"#;
/// let surface = render_svg_string_with_options(svg, 100, 40, &options);
/// ```
#[derive(Clone)]
pub struct SvgRenderOptions<'a> {
    /// Where `<text>` elements get their typefaces from first (see
    /// [`SvgFontProvider`]).
    pub font_provider: Option<&'a dyn SvgFontProvider>,
    /// Typeface used for `<text>` whose `font-family` is absent or matches
    /// nothing in [`font_provider`](Self::font_provider) or
    /// [`font_mgr`](Self::font_mgr). `None`: such text is not drawn.
    pub default_typeface: Option<Arc<Typeface>>,
    /// Font manager asked for each name of a `<text>` element's
    /// `font-family` list (with its `font-weight`), in order, before
    /// falling back to [`default_typeface`](Self::default_typeface).
    pub font_mgr: Option<Arc<dyn FontMgr>>,
    /// Draw-cost budget of one render; [`MAX_RENDER_DRAW_COST`] by default.
    /// See [`with_draw_cost_budget`](Self::with_draw_cost_budget).
    pub draw_cost_budget: u64,
    /// The most pixel work rendering one document may do, counted as the
    /// device pixels each operation touches: every shape drawn (its bounds
    /// within the clip), each decoded image, each pattern tile, and every
    /// layer that group opacity, masks and filters render through (bounded
    /// by the element's content, mask region or filter region) and each
    /// filter pass. Masks and patterns that reuse content can multiply this
    /// work exponentially from a tiny document. Work that no longer fits is
    /// skipped — a shape, translucent, masked or filtered element is not
    /// drawn — and the render goes on. `None` is [`DEFAULT_MAX_PIXEL_WORK`].
    ///
    /// This and [`draw_cost_budget`](Self::draw_cost_budget) are the two
    /// measures of one work budget: every operation is charged both, and
    /// runs only if both fit.
    pub max_pixel_work: Option<u64>,
    /// When to stop rendering: elements reached after this instant are not
    /// drawn, and the render reports it
    /// ([`SvgRenderOutcome::budget_exceeded`]). The work budget does not
    /// account exactly for every operation (text shaping, complex clip
    /// paths, decoding), so an embedder rendering untrusted documents
    /// should set a deadline as well. `None` renders to the end.
    pub deadline: Option<std::time::Instant>,
}

impl Default for SvgRenderOptions<'_> {
    fn default() -> Self {
        Self {
            font_provider: None,
            default_typeface: None,
            font_mgr: None,
            draw_cost_budget: MAX_RENDER_DRAW_COST,
            max_pixel_work: None,
            deadline: None,
        }
    }
}

/// What a render did, returned by [`render_svg_with_options`] and
/// [`render_svg_to_surface_with_options`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct SvgRenderOutcome {
    /// `true` if the render's limits left part of the document undrawn:
    /// the draw-cost budget ([`SvgRenderOptions::draw_cost_budget`]), the
    /// node budget ([`MAX_RENDER_NODES`]) or the deadline
    /// ([`SvgRenderOptions::deadline`]) ran out, so the element that did not
    /// fit and everything after it in document order is missing from the
    /// output; or an operation did not fit the remaining pixel work
    /// ([`SvgRenderOptions::max_pixel_work`]) and was skipped. What was
    /// drawn is kept.
    ///
    /// So does a translucent, masked or filtered element whose layer the
    /// layer limits ([`MAX_LAYER_PIXELS`], the nesting and the area of the
    /// layers open at once) refused, and a dashed stroke drawn solid because
    /// it would produce more than [`MAX_DASH_COUNT`] dashes. Elements
    /// dropped individually by another limit (an oversized image or clip
    /// path) do not set this.
    pub budget_exceeded: bool,
}

impl std::fmt::Debug for SvgRenderOptions<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SvgRenderOptions")
            .field("font_provider", &self.font_provider.is_some())
            .field(
                "default_typeface",
                &self.default_typeface.as_ref().map(|t| t.family_name()),
            )
            .field("font_mgr", &self.font_mgr.as_ref().map(|_| "FontMgr"))
            .field("draw_cost_budget", &self.draw_cost_budget)
            .field("max_pixel_work", &self.max_pixel_work)
            .field("deadline", &self.deadline)
            .finish()
    }
}

impl<'a> SvgRenderOptions<'a> {
    /// Options with no fonts (text is not drawn).
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Set the provider asked first for the typeface of each `<text>`.
    #[must_use]
    pub fn with_font_provider(mut self, provider: &'a dyn SvgFontProvider) -> Self {
        self.font_provider = Some(provider);
        self
    }

    /// Set the typeface used when no `font-family` matches.
    #[must_use]
    pub fn with_default_typeface(mut self, typeface: Arc<Typeface>) -> Self {
        self.default_typeface = Some(typeface);
        self
    }

    /// Set the font manager used to match `font-family` names.
    #[must_use]
    pub fn with_font_mgr(mut self, font_mgr: Arc<dyn FontMgr>) -> Self {
        self.font_mgr = Some(font_mgr);
        self
    }

    /// Set the draw-cost budget of one render (default
    /// [`MAX_RENDER_DRAW_COST`], which documents what is charged).
    ///
    /// A unit is roughly one device pixel touched by a solid fill;
    /// gradients, images, strokes and geometry with many points or edges
    /// cost more per pixel. The default of 2^29 units is on the order of
    /// ten seconds of rasterization on a typical machine, so the time bound
    /// scales at roughly 20 ms per million units.
    ///
    /// Callers rendering untrusted input should lower it to what they are
    /// willing to wait for: a few full-canvas repaints (say, 16 times the
    /// canvas area in pixels) is plenty for ordinary icons and
    /// illustrations. Callers with trusted, heavy documents may raise it;
    /// the node budget ([`MAX_RENDER_NODES`]) still applies. A render that
    /// runs out stops there and reports it in
    /// [`SvgRenderOutcome::budget_exceeded`].
    #[must_use]
    pub const fn with_draw_cost_budget(mut self, units: u64) -> Self {
        self.draw_cost_budget = units;
        self
    }

    /// Set the pixel work of one render (see
    /// [`max_pixel_work`](Self::max_pixel_work)).
    #[must_use]
    pub const fn with_max_pixel_work(mut self, pixels: u64) -> Self {
        self.max_pixel_work = Some(pixels);
        self
    }

    /// Set the instant after which no further element is drawn (see
    /// [`deadline`](Self::deadline)).
    #[must_use]
    pub const fn with_deadline(mut self, deadline: std::time::Instant) -> Self {
        self.deadline = Some(deadline);
        self
    }

    /// The typeface for a `<text>` element, or `None` if no font is
    /// available for it: the [`font_provider`](Self::font_provider)'s
    /// answer, else the first `font-family` the
    /// [`font_mgr`](Self::font_mgr) matches, else the
    /// [`default_typeface`](Self::default_typeface).
    fn typeface_for(&self, text: &SvgText, italic: bool) -> Option<Arc<Typeface>> {
        let families = || {
            text.font_family
                .as_deref()
                .unwrap_or_default()
                .split(',')
                .map(|family| family.trim().trim_matches(|c| c == '"' || c == '\'').trim())
                .filter(|family| !family.is_empty())
        };
        if let Some(provider) = self.font_provider {
            let query = SvgFontQuery {
                families: families().map(str::to_string).collect(),
                weight: text.font_weight,
                italic,
            };
            if let Some(typeface) = provider.typeface(&query) {
                return Some(typeface);
            }
        }
        if let Some(mgr) = &self.font_mgr {
            let style = FontStyle {
                weight: FontWeight(text.font_weight),
                ..FontStyle::NORMAL
            };
            for family in families() {
                if let Some(typeface) = mgr.match_family_style(family, style) {
                    return Some(typeface);
                }
            }
        }
        self.default_typeface.clone()
    }
}

/// Work an operation is charged before it runs, in the two measures of the
/// render's work budget (see [`RenderContext::charge`]).
#[derive(Debug, Clone, Copy, Default)]
struct Work {
    /// Estimated rasterization time, in draw-cost units (see
    /// [`MAX_RENDER_DRAW_COST`]).
    cost: u64,
    /// Device pixels touched (see [`SvgRenderOptions::max_pixel_work`]).
    pixels: u64,
}

/// What open layers cost (see [`RenderContext::open_layer`]).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
struct LayerCharge {
    /// Device pixels held while open.
    area: u64,
    /// Pixel work that runs as they close.
    work: u64,
}

impl LayerCharge {
    /// A layer of `area` device pixels whose closing costs `per_pixel`
    /// times that much pixel work.
    const fn new(area: u64, per_pixel: u64) -> Self {
        Self {
            area,
            work: area.saturating_mul(per_pixel),
        }
    }
}

impl std::ops::AddAssign for LayerCharge {
    fn add_assign(&mut self, other: Self) {
        self.area = self.area.saturating_add(other.area);
        self.work = self.work.saturating_add(other.work);
    }
}

/// Resolved context passed through the render walk.
///
/// Built once at the top of `render_svg` so that every paint build has O(1)
/// access to gradient/clipPath lookup instead of re-walking the DOM for
/// each element. Also carries the per-render work limits.
struct RenderContext<'a> {
    /// id -> `SvgNode` for all nodes in the DOM that carry an id.
    defs: HashMap<String, &'a SvgNode>,
    /// Length of the longest id in `defs`.
    max_id_len: usize,
    /// Fonts and settings of this render.
    options: &'a SvgRenderOptions<'a>,
    /// Remaining node budget (see [`MAX_RENDER_NODES`]).
    budget: Cell<u32>,
    /// Remaining decoded-image pixels (see [`MAX_IMAGE_PIXELS`]).
    image_pixels: Cell<u64>,
    /// Remaining layer area (see [`MAX_LAYER_PIXELS`]).
    layer_pixels: Cell<u64>,
    /// Remaining draw cost (see [`SvgRenderOptions::draw_cost_budget`]).
    draw_cost: Cell<u64>,
    /// Remaining pixel work (see [`SvgRenderOptions::max_pixel_work`]).
    pixel_work: Cell<u64>,
    /// Whether a budget or the deadline left part of the document undrawn
    /// (see [`SvgRenderOutcome::budget_exceeded`]).
    cut_short: Cell<bool>,
    /// The device pixels the layers open now hold (see
    /// [`Self::open_layer`]).
    open_layer_area: Cell<u64>,
    /// The most device pixels the layers open at once may hold: a quarter
    /// of the pixel work, but at least [`MIN_OPEN_LAYER_CANVASES`] times
    /// the canvas, so that a large canvas still affords a mask or a few
    /// nested translucent groups. Set for the canvas by [`walk_dom`].
    max_open_layer_area: Cell<u64>,
    /// The pixel work the layers open now leave for when they close (see
    /// [`Self::open_layer`]).
    close_work: Cell<u64>,
    /// The most pixel work the layers open at once may leave for when they
    /// close: [`Self::max_open_layer_area`] plus [`CLOSE_WORK_CANVASES`]
    /// times the canvas. Set for the canvas by [`walk_dom`].
    max_close_work: Cell<u64>,
    /// How many masks and pattern tiles are being rendered inside one
    /// another (see [`MAX_RESOURCE_DEPTH`]).
    resource_depth: Cell<u32>,
    /// Device area of the anti-aliased clip mask currently in force (0 when
    /// the clip is a plain rectangle).
    mask_pixels: Cell<u64>,
    /// Nodes currently being rendered (the render call chain), and the
    /// masks and patterns whose content is being rendered: used to reject
    /// `<use>`, mask and pattern references that would re-enter one of them.
    active: RefCell<Vec<*const SvgNode>>,
    /// Number of currently open opacity layers.
    layers: Cell<u32>,
    /// Number of `<use>` elements currently being instantiated: non-zero
    /// while rendering content that a reference can repeat.
    use_nesting: Cell<u32>,
    /// Built clip paths, keyed by their `<clipPath>` node.
    clip_paths: RefCell<HashMap<*const SvgNode, Rc<Path>>>,
    /// Decoded `<image>` data, keyed by the element; `None` for data that
    /// did not decode or did not fit the pixel budget.
    images: RefCell<HashMap<*const SvgNode, Option<Image>>>,
    /// The shader last built for each gradient element, with the object
    /// bounding box it was built for (`None` for a user-space gradient,
    /// which does not depend on it). See [`Self::gradient_for`].
    gradients: RefCell<HashMap<*const SvgNode, BuiltGradient>>,
}

impl<'a> RenderContext<'a> {
    fn new(dom: &'a SvgDom, options: &'a SvgRenderOptions<'a>) -> Self {
        let mut defs = HashMap::new();
        collect_defs(&dom.root, &mut defs, 0);
        let pixel_work = options.max_pixel_work.unwrap_or(DEFAULT_MAX_PIXEL_WORK);
        Self {
            max_id_len: defs.keys().map(String::len).max().unwrap_or(0),
            defs,
            options,
            budget: Cell::new(MAX_RENDER_NODES),
            image_pixels: Cell::new(MAX_IMAGE_PIXELS),
            layer_pixels: Cell::new(MAX_LAYER_PIXELS),
            draw_cost: Cell::new(options.draw_cost_budget),
            pixel_work: Cell::new(pixel_work),
            cut_short: Cell::new(false),
            open_layer_area: Cell::new(0),
            max_open_layer_area: Cell::new(pixel_work / 4),
            close_work: Cell::new(0),
            max_close_work: Cell::new(pixel_work / 4),
            resource_depth: Cell::new(0),
            mask_pixels: Cell::new(0),
            active: RefCell::new(Vec::new()),
            layers: Cell::new(0),
            use_nesting: Cell::new(0),
            clip_paths: RefCell::new(HashMap::new()),
            images: RefCell::new(HashMap::new()),
            gradients: RefCell::new(HashMap::new()),
        }
    }

    fn lookup(&self, href: &str) -> Option<&'a SvgNode> {
        let id = href.trim().trim_start_matches('#');
        // A reference longer than every id resolves to nothing; checking
        // that first saves hashing a long (inherited) `url()` per draw.
        if id.len() > self.max_id_len {
            return None;
        }
        self.defs.get(id).copied()
    }

    /// Charge one node visit to the budget; `false` once it is exhausted.
    fn spend(&self) -> bool {
        let left = self.budget.get();
        if left == 0 {
            self.cut_short.set(true);
            return false;
        }
        self.budget.set(left - 1);
        true
    }

    /// Charge `cost` units for drawing an element (one per path point, see
    /// also [`USE_UNITS_PER_CHAR`], [`USE_PIXELS_PER_UNIT`]) to the node budget
    /// — but only inside a `<use>`
    /// instantiation, where the same element can be drawn any number of
    /// times; drawn directly, an element's cost is bounded by the size of
    /// the document. `false` if the budget does not cover it (the budget is
    /// then spent, ending the render).
    fn spend_instanced(&self, cost: u32) -> bool {
        if self.use_nesting.get() == 0 {
            return true;
        }
        let left = self.budget.get();
        if cost > left {
            self.budget.set(0);
            self.cut_short.set(true);
            return false;
        }
        self.budget.set(left - cost);
        true
    }

    /// Charge `cost` node-budget units unconditionally; `false` if the
    /// budget does not cover it (the budget is then spent, ending the
    /// render).
    fn spend_units(&self, cost: usize) -> bool {
        let left = self.budget.get();
        let rest = u32::try_from(cost).ok().and_then(|c| left.checked_sub(c));
        self.budget.set(rest.unwrap_or(0));
        if rest.is_none() {
            self.cut_short.set(true);
        }
        rest.is_some()
    }

    /// Charge a visit of `node` its text: [`ATTRIBUTE_BYTE_COST`] draw-cost
    /// units per byte of [`node_bytes`]. `false` if the budget does not
    /// cover it (the render then ends).
    ///
    /// Every element visit is charged this before the element is looked at
    /// — rendered (directly, through `<use>`, or as mask or pattern
    /// content), walked for bounds or clip geometry — and so is every
    /// resource element (mask, clip path, filter and its primitives,
    /// pattern or gradient and their templates) each time it is applied.
    /// Whatever the renderer reads of an element's attributes, it reads a
    /// bounded number of times per visit, so the work of reading them —
    /// trimming, parsing, resolving references — is bounded by the
    /// draw-cost budget however often references make it repeat.
    fn charge_node(&self, node: &SvgNode) -> bool {
        self.spend_draw(node_bytes(node).saturating_mul(ATTRIBUTE_BYTE_COST))
    }

    /// Charge a resource chain: `node` and the templates its `href_key`
    /// attribute names, followed at most [`MAX_GRADIENT_HREF_DEPTH`] links
    /// as the renderer does (see [`Self::charge_node`]).
    fn charge_chain(&self, node: &SvgNode, href_key: &str) -> bool {
        let mut current = node;
        for _ in 0..=MAX_GRADIENT_HREF_DEPTH {
            if !self.charge_node(current) {
                return false;
            }
            match current
                .attributes
                .get(href_key)
                .and_then(|href| self.lookup(href))
            {
                Some(next) if !std::ptr::eq(next, current) => current = next,
                _ => break,
            }
        }
        true
    }

    /// Charge `work` to the render's work budget before doing it; `false`
    /// if it does not fit, and the work must then not be done.
    ///
    /// Both measures must fit. Work whose pixels do not fit the remaining
    /// pixel work is skipped (nothing is charged) and the render goes on.
    /// Work whose draw cost does not fit ends the render: the draw and node
    /// budgets are both spent.
    fn charge(&self, work: Work) -> bool {
        if work.pixels > self.pixel_work.get() {
            self.cut_short.set(true);
            return false;
        }
        if !Self::take(&self.draw_cost, work.cost) {
            self.draw_cost.set(0);
            self.budget.set(0);
            self.cut_short.set(true);
            return false;
        }
        self.pixel_work.set(self.pixel_work.get() - work.pixels);
        true
    }

    /// Charge a draw cost only (see [`Self::charge`]).
    fn spend_draw(&self, cost: u64) -> bool {
        self.charge(Work { cost, pixels: 0 })
    }

    /// Charge pixel work only (see [`Self::charge`]).
    fn spend_pixels(&self, pixels: u64) -> bool {
        self.charge(Work { cost: 0, pixels })
    }

    /// Whether the deadline has passed; the render then ends.
    fn out_of_time(&self) -> bool {
        let late = self
            .options
            .deadline
            .is_some_and(|deadline| std::time::Instant::now() >= deadline);
        if late {
            self.budget.set(0);
            self.cut_short.set(true);
        }
        late
    }

    /// Open a layer, charging it `layer` (see [`LayerCharge`]), or return
    /// `false` when it cannot be afforded (the caller then does without it,
    /// and the render reports it). Pair with [`Self::close_layer`].
    ///
    /// # The accounting of layers
    ///
    /// An opacity, mask or filter layer is opened before its element's
    /// content is drawn and closed after it, and layers nest. A layer costs
    /// three things:
    ///
    /// - **memory**, its area in device pixels ([`LayerCharge::area`]),
    ///   held from its opening until it closes: the area the canvas
    ///   allocates for it ([`layer_allocation`]), which inside a filter
    ///   layer may extend past the surface;
    /// - **work at close** ([`LayerCharge::work`]): compositing it, plus
    ///   compositing a mask's luminance into it or running a filter's
    ///   passes over it. It runs as the layer closes, which is after the
    ///   deadline when the deadline passes while the layer is open: the
    ///   walk then draws nothing more, but every open layer still closes;
    /// - the same work, charged up front to the work budget like any other
    ///   operation ([`Self::charge`]): as pixel work and as draw cost.
    ///
    /// Every layer, whatever its kind, is checked against all three, so
    /// that the layers open at once — nested inside one another — keep
    ///
    /// - the memory they hold within [`Self::max_open_layer_area`], and
    /// - the work they leave for after the deadline within
    ///   [`Self::max_close_work`];
    ///
    /// while all layers together, open at once or one after the other,
    /// stay within the work budget. The caps are sized so that a page-size
    /// filter (a drop shadow, a wide blur) and what real documents nest in
    /// it — translucent groups, masks, another page-size filter — fit on
    /// any canvas, and a filter over a layer several canvases large with
    /// many passes does not: on a 1000 x 1000 canvas the work at close is
    /// capped at about 80 million pixels, about a second of filtering.
    fn open_layer(&self, layer: LayerCharge) -> bool {
        let area = self.open_layer_area.get().saturating_add(layer.area);
        let work = self.close_work.get().saturating_add(layer.work);
        if area > self.max_open_layer_area.get() || work > self.max_close_work.get() {
            self.cut_short.set(true);
            return false;
        }
        if !self.charge(Work {
            cost: layer.work,
            pixels: layer.work,
        }) {
            return false;
        }
        self.open_layer_area.set(area);
        self.close_work.set(work);
        true
    }

    /// Let the layers open at once hold at least
    /// [`MIN_OPEN_LAYER_CANVASES`] times the area of `canvas` (see
    /// [`Self::max_open_layer_area`]), and leave
    /// [`CLOSE_WORK_CANVASES`] times it more work than that for when they
    /// close (see [`Self::max_close_work`]).
    fn fit_open_layers_to(&self, canvas: &Canvas<'_>) {
        let area = layer_pixels(canvas);
        let max_area = self
            .max_open_layer_area
            .get()
            .max(MIN_OPEN_LAYER_CANVASES.saturating_mul(area));
        self.max_open_layer_area.set(max_area);
        self.max_close_work.set(
            self.max_close_work
                .get()
                .max(max_area.saturating_add(CLOSE_WORK_CANVASES.saturating_mul(area))),
        );
    }

    /// Close layers that [`Self::open_layer`] opened, charged `layer`
    /// together.
    fn close_layer(&self, layer: LayerCharge) {
        self.open_layer_area
            .set(self.open_layer_area.get().saturating_sub(layer.area));
        self.close_work
            .set(self.close_work.get().saturating_sub(layer.work));
    }

    /// Render `resource`'s content (a mask's or a pattern's) with `render`,
    /// one resource level deeper, with `resource` marked active so that a
    /// reference to it from inside its own content is rejected.
    fn with_resource<R>(&self, resource: &SvgNode, render: impl FnOnce() -> R) -> R {
        let depth = self.resource_depth.get();
        self.resource_depth.set(depth + 1);
        self.active.borrow_mut().push(std::ptr::from_ref(resource));
        let result = render();
        self.active.borrow_mut().pop();
        self.resource_depth.set(depth);
        result
    }

    /// The node an `url(#id)` attribute value refers to, when it is an
    /// element named `tag` that has no typed node kind.
    fn lookup_unknown(&self, node: &SvgNode, attribute: &str, tag: &str) -> Option<&'a SvgNode> {
        let href = node.attributes.get(attribute)?;
        let referenced = self.lookup(extract_url_id(href)?)?;
        is_unknown(referenced, tag).then_some(referenced)
    }

    /// Take `amount` from a `u64` budget; `false` (leaving it untouched) if
    /// it does not fit.
    fn take(budget: &Cell<u64>, amount: u64) -> bool {
        budget.get().checked_sub(amount).is_some_and(|left| {
            budget.set(left);
            true
        })
    }

    /// Whether `node` is currently being rendered further up the call chain.
    fn is_active(&self, node: &SvgNode) -> bool {
        self.active.borrow().iter().any(|p| std::ptr::eq(*p, node))
    }

    /// The (cached) combined geometry of a `<clipPath>` element.
    fn clip_path_for(&self, clip_node: &SvgNode) -> Rc<Path> {
        let key = std::ptr::from_ref(clip_node);
        if let Some(path) = self.clip_paths.borrow().get(&key) {
            return Rc::clone(path);
        }
        let path = Rc::new(build_clip_path(clip_node, self));
        self.clip_paths.borrow_mut().insert(key, Rc::clone(&path));
        path
    }

    /// The shader `gradient` paints an element whose object bounding box
    /// is `object_bounds` with (see [`build_gradient_shader`]); `Err` if
    /// the draw budget does not cover building it (the render then ends).
    ///
    /// A shader is built from all the gradient's stops, so building one is
    /// charged [`GRADIENT_STOP_COST`] per stop. It is then kept for the
    /// gradient element and reused for as long as it fits: always for a
    /// user-space gradient, and while the bounding box stays the same for
    /// an object-bounding-box one (only the last box's shader is kept, so
    /// what is kept stays proportional to the document).
    fn gradient_for(
        &self,
        gradient: &SvgNode,
        object_bounds: Rect,
    ) -> Result<Option<GradientPaint>, ()> {
        let key = std::ptr::from_ref(gradient);
        let units = match &gradient.kind {
            SvgNodeKind::LinearGradient(grad) => grad.units,
            SvgNodeKind::RadialGradient(grad) => grad.units,
            _ => return Ok(None),
        };
        let bounds = (units == GradientUnits::ObjectBoundingBox).then(|| {
            [
                object_bounds.left,
                object_bounds.top,
                object_bounds.right,
                object_bounds.bottom,
            ]
            .map(Scalar::to_bits)
        });
        if let Some((built_for, paint)) = self.gradients.borrow().get(&key)
            && *built_for == bounds
        {
            return Ok(paint.clone());
        }
        let stops = u64::try_from(gradient_stops(gradient, self).len()).unwrap_or(u64::MAX);
        if !self.spend_draw(stops.saturating_mul(GRADIENT_STOP_COST)) {
            return Err(());
        }
        let paint = build_gradient_shader(gradient, object_bounds, self);
        self.gradients
            .borrow_mut()
            .insert(key, (bounds, paint.clone()));
        Ok(paint)
    }

    /// The decoded picture of an `<image>` element, decoded on first use
    /// and then shared by every instantiation of the element.
    ///
    /// The header is probed first, so that an image announcing more pixels
    /// than [`MAX_DECODED_IMAGE_PIXELS`], than the budget has left, or than
    /// the pixel work has left is rejected *before* any pixel is decoded
    /// (decoding is charged to the pixel work by the announced size).
    /// What is charged, though, is the size of the picture the decoder
    /// actually produced: a header is attacker-controlled and need not
    /// agree with the data behind it. An image that turns out larger than
    /// the remaining budget is dropped and spends the budget, so at most
    /// one such picture is ever decoded per render.
    fn image_for(&self, node: &SvgNode, img: &SvgImage) -> Option<Image> {
        let key = std::ptr::from_ref(node);
        if let Some(cached) = self.images.borrow().get(&key) {
            return cached.clone();
        }
        let decoded = decode_image_href(&img.href).and_then(|data| {
            let (width, height) = get_image_dimensions(&data).ok()?;
            let announced = u64::try_from(width)
                .ok()?
                .checked_mul(u64::try_from(height).ok()?)?;
            if announced > MAX_DECODED_IMAGE_PIXELS
                || announced > self.image_pixels.get()
                || !self.spend_pixels(announced)
            {
                return None;
            }
            let image = decode_image(&data).ok()?;
            let dimension = |v: i32| u64::try_from(v).unwrap_or(0);
            let pixels = dimension(image.width()).saturating_mul(dimension(image.height()));
            let bytes = u64::try_from(image.row_bytes())
                .unwrap_or(u64::MAX)
                .saturating_mul(dimension(image.height()));
            if !Self::take(&self.image_pixels, pixels.max(bytes.div_ceil(4))) {
                self.image_pixels.set(0);
                return None;
            }
            Some(image)
        });
        self.images.borrow_mut().insert(key, decoded.clone());
        decoded
    }
}

fn collect_defs<'a>(node: &'a SvgNode, defs: &mut HashMap<String, &'a SvgNode>, depth: usize) {
    // Ids are meant to be unique; when they are not, the first element in
    // document order wins, as with `getElementById`.
    if let Some(ref id) = node.id {
        defs.entry(id.clone()).or_insert(node);
    }
    if depth >= MAX_RENDER_DEPTH {
        return;
    }
    for child in &node.children {
        collect_defs(child, defs, depth + 1);
    }
}

/// Render an SVG DOM to a surface.
///
/// Draws no `<text>`: see [`render_svg_to_surface_with_options`].
pub fn render_svg_to_surface(dom: &SvgDom, surface: &mut Surface) {
    render_svg_to_surface_with_options(dom, surface, &SvgRenderOptions::default());
}

/// Render an SVG DOM to a surface with the given [`SvgRenderOptions`]
/// (fonts for `<text>`, the draw-cost budget).
///
/// Returns whether the render was cut short by a budget; the result may be
/// ignored.
pub fn render_svg_to_surface_with_options(
    dom: &SvgDom,
    surface: &mut Surface,
    options: &SvgRenderOptions,
) -> SvgRenderOutcome {
    let mut canvas = surface.canvas();
    render_svg_with_options(dom, &mut canvas, options)
}

/// Clone `dom` and apply its stylesheet and inline styles onto the clone so
/// that CSS-styled attributes take effect without mutating the caller's DOM.
fn styled_working_copy(dom: &SvgDom) -> SvgDom {
    let mut working = dom.clone();
    let sheet = working.stylesheet.clone();
    if !sheet.rules.is_empty() {
        apply_stylesheet(&mut working, &sheet);
    } else if dom_has_inline_styles(&working.root, 0) {
        // Even with no <style> block, inline style= attributes may still
        // need to take effect. apply_stylesheet always walks inline
        // styles, so call it with an empty stylesheet whenever any node
        // has a style attribute.
        apply_stylesheet(&mut working, &crate::css::Stylesheet::new());
    }
    working
}

/// Render an SVG DOM to a raster canvas.
///
/// Applies the DOM's parsed stylesheet onto a working clone of the DOM
/// before walking so that CSS-styled attributes (fill/stroke/opacity/etc.)
/// take effect without mutating the caller's DOM.
///
/// The `viewBox` (or, without one, the intrinsic `width`×`height`) is mapped
/// onto the whole canvas. A percentage root `width`/`height` without a
/// `viewBox` has no intrinsic size, so that axis maps 1:1 onto the canvas.
///
/// Draws no `<text>`, because no font is available to it: use
/// [`render_svg_with_options`] to supply one.
pub fn render_svg(dom: &SvgDom, canvas: &mut Canvas<'_>) {
    render_svg_with_options(dom, canvas, &SvgRenderOptions::default());
}

/// [`render_svg`] with the given [`SvgRenderOptions`].
///
/// With a typeface in `options`, `<text>` elements are shaped and drawn as
/// glyph outlines, honouring `x`/`y`, `font-size`, `text-anchor`, fill and
/// stroke, and the element's white-space handling (collapsed unless
/// `xml:space="preserve"`). `<tspan>` positioning, `textPath` and bidi
/// reordering are not implemented: the element's text is drawn as one run.
///
/// Returns whether the render was cut short by a budget
/// ([`SvgRenderOutcome::budget_exceeded`]); the result may be ignored.
pub fn render_svg_with_options(
    dom: &SvgDom,
    canvas: &mut Canvas<'_>,
    options: &SvgRenderOptions,
) -> SvgRenderOutcome {
    let working = styled_working_copy(dom);

    // Map the viewBox into the device viewport honouring preserveAspectRatio
    // (SkSVGSVG::onPrepareToRender + ComputeViewboxMatrix).
    #[allow(
        clippy::cast_precision_loss,
        reason = "canvas dimensions are pixel counts far below 2^24; exact in f32"
    )]
    let viewport = Rect::from_xywh(
        0.0,
        0.0,
        canvas.width() as Scalar,
        canvas.height() as Scalar,
    );
    let view_box = working.view_box.unwrap_or_else(|| {
        let is_percent = |key: &str| working.root.attributes.contains_key(key);
        let width = if is_percent(ROOT_WIDTH_PERCENT_ATTR) {
            viewport.width()
        } else {
            working.width
        };
        let height = if is_percent(ROOT_HEIGHT_PERCENT_ATTR) {
            viewport.height()
        } else {
            working.height
        };
        Rect::from_xywh(0.0, 0.0, width, height)
    });

    render_dom_into_viewport(&working, canvas, viewport, view_box, None, options)
}

/// Shared render prologue for [`render_svg`] and [`render_svg_in_container`]:
/// builds the render context, maps `view_box` into `viewport` honouring
/// `preserveAspectRatio`, and walks the DOM.
///
/// With `only_id`, just the element with that id is rendered (under its
/// ancestors' transforms and inherited presentation state); if no element
/// has that id the whole document is rendered.
///
/// `working` must already have its stylesheet applied. No-ops when
/// `view_box` is degenerate or non-finite.
fn render_dom_into_viewport(
    working: &SvgDom,
    canvas: &mut Canvas<'_>,
    viewport: Rect,
    view_box: Rect,
    only_id: Option<&str>,
    options: &SvgRenderOptions,
) -> SvgRenderOutcome {
    let usable = |r: &Rect| {
        r.left.is_finite()
            && r.top.is_finite()
            && r.width().is_finite()
            && r.height().is_finite()
            && r.width() > 0.0
            && r.height() > 0.0
    };
    if !usable(&view_box) || !usable(&viewport) {
        return SvgRenderOutcome::default();
    }

    let ctx = RenderContext::new(working, options);
    walk_dom(working, canvas, viewport, view_box, only_id, &ctx);
    SvgRenderOutcome {
        budget_exceeded: ctx.cut_short.get(),
    }
}

/// The render walk proper, under the budgets of `ctx`. `view_box` and
/// `viewport` are finite and have a positive area.
fn walk_dom(
    working: &SvgDom,
    canvas: &mut Canvas<'_>,
    viewport: Rect,
    view_box: Rect,
    only_id: Option<&str>,
    ctx: &RenderContext<'_>,
) {
    ctx.fit_open_layers_to(canvas);
    let content_matrix =
        compute_viewbox_matrix(&view_box, &viewport, working.preserve_aspect_ratio);
    let initial = PresentationState::initial((view_box.width(), view_box.height()));

    canvas.save();
    canvas.concat(&content_matrix);

    let target_path = only_id
        .and_then(|id| ctx.lookup(id))
        .and_then(|target| path_to_node(&working.root, target));
    if let Some(path) = target_path {
        // Render only the target, but inside its ancestors' coordinate
        // system and inherited presentation state.
        if let Some((target, ancestors)) = path.split_last() {
            let mut state = initial;
            let mut displayed = true;
            for (level, ancestor) in ancestors.iter().enumerate() {
                displayed &= ancestor.visible;
                state = state.resolve(ancestor);
                canvas.concat(&ancestor.transform);
                // A nested `<svg>` ancestor still establishes its viewport.
                if level > 0 && matches!(ancestor.kind, SvgNodeKind::Svg) {
                    match enter_viewport(ancestor, None, canvas, ctx, state.viewport, true) {
                        Some(size) => state.viewport = size,
                        None => displayed = false,
                    }
                }
            }
            if displayed {
                render_node(target, canvas, ctx, &state, ancestors.len(), None);
            }
        }
    } else {
        render_node(&working.root, canvas, ctx, &initial, 0, None);
    }

    canvas.restore();
}

/// Establish the viewport of a nested `<svg>` element or an instantiated
/// `<symbol>` on `canvas` (whose transform is the element's user space):
/// clip to the viewport rectangle unless `overflow` is `visible`/`auto`,
/// then map the `viewBox` into it honouring `preserveAspectRatio` — or,
/// without a `viewBox`, just move the origin to the viewport's corner.
///
/// `x`, `y`, `width` and `height` are the element's own attributes
/// (percentages resolve against `parent`, the enclosing viewport's size;
/// `width`/`height` default to 100%). `user` is the `<use>` element
/// instantiating a `<symbol>`: its `width`/`height` take precedence and,
/// with `position == false`, `x`/`y` are not applied (a `<use>` positions
/// its content through its own transform).
///
/// Returns the size of the new viewport in the element's content
/// coordinates, or `None` if the element is not rendered at all (a zero or
/// negative size, a degenerate `viewBox`, or no draw budget left for its
/// clip).
fn enter_viewport(
    node: &SvgNode,
    user: Option<&SvgNode>,
    canvas: &mut Canvas<'_>,
    ctx: &RenderContext<'_>,
    parent: (Scalar, Scalar),
    position: bool,
) -> Option<(Scalar, Scalar)> {
    let own = |key: &str| node.attributes.get(key).map(String::as_str);
    let Viewport {
        rect: viewport,
        size: (width, height),
        clips,
    } = viewport_rect(node, user, parent, position)?;
    let (x, y) = (viewport.left, viewport.top);

    if clips && !clip_to_rect(&viewport, canvas, ctx) {
        return None;
    }

    let Some(spec) = own("viewBox") else {
        canvas.translate(x, y);
        return Some((width, height));
    };
    // An unparseable or empty viewBox disables rendering.
    let view_box = parse_viewbox(spec).filter(|vb| vb.width() > 0.0 && vb.height() > 0.0)?;
    let par = own("preserveAspectRatio").map_or_default(parse_preserve_aspect_ratio);
    canvas.concat(&compute_viewbox_matrix(&view_box, &viewport, par));
    Some((view_box.width(), view_box.height()))
}

/// A viewport [`viewport_rect`] resolved.
struct Viewport {
    /// The viewport rectangle, in the element's user space.
    rect: Rect,
    /// Its width and height as specified (`rect`'s may differ in rounding).
    size: (Scalar, Scalar),
    /// Whether its content is clipped to it (`overflow` other than
    /// `visible`/`auto`).
    clips: bool,
}

/// The viewport [`enter_viewport`] establishes for `node`; `None` when it
/// has no area, so nothing in it is rendered.
fn viewport_rect(
    node: &SvgNode,
    user: Option<&SvgNode>,
    parent: (Scalar, Scalar),
    position: bool,
) -> Option<Viewport> {
    let own = |key: &str| node.attributes.get(key).map(String::as_str);
    let sized = |key: &str| {
        user.and_then(|u| u.attributes.get(key))
            .map(String::as_str)
            .or_else(|| own(key))
            .filter(|v| v.trim() != "auto")
    };
    let lengths = LengthContext::new(parent.0, parent.1);
    let length = |value: Option<&str>, default: Scalar, axis: LengthType| {
        value.map_or(default, |v| lengths.resolve(v, axis))
    };
    let (x, y) = if position {
        (
            length(own("x"), 0.0, LengthType::Horizontal),
            length(own("y"), 0.0, LengthType::Vertical),
        )
    } else {
        (0.0, 0.0)
    };
    let width = length(sized("width"), parent.0, LengthType::Horizontal);
    let height = length(sized("height"), parent.1, LengthType::Vertical);
    if !(is_positive(width) && is_positive(height) && x.is_finite() && y.is_finite()) {
        return None;
    }
    let viewport = Rect::from_xywh(x, y, width, height);
    // `overflow` defaults to hidden on elements that establish a viewport.
    let clips = !own("overflow").is_some_and(|v| matches!(v.trim(), "visible" | "auto"));
    Some(Viewport {
        rect: viewport,
        size: (width, height),
        clips,
    })
}

/// The chain of nodes from `root` down to `target` (inclusive), or `None`
/// if `target` is not in the tree within the depth limit.
fn path_to_node<'a>(root: &'a SvgNode, target: &SvgNode) -> Option<Vec<&'a SvgNode>> {
    fn walk<'a>(node: &'a SvgNode, target: &SvgNode, path: &mut Vec<&'a SvgNode>) -> bool {
        path.push(node);
        if std::ptr::eq(node, target) {
            return true;
        }
        if path.len() <= MAX_RENDER_DEPTH {
            for child in &node.children {
                if walk(child, target, path) {
                    return true;
                }
            }
        }
        path.pop();
        false
    }

    let mut path = Vec::new();
    walk(root, target, &mut path).then_some(path)
}

/// Compute the viewBox→viewport matrix for a `preserveAspectRatio`
/// (`SkSVGNode::ComputeViewboxMatrix`).
fn compute_viewbox_matrix(view_box: &Rect, viewport: &Rect, par: PreserveAspectRatio) -> Matrix {
    if view_box.width() <= 0.0
        || view_box.height() <= 0.0
        || viewport.width() <= 0.0
        || viewport.height() <= 0.0
    {
        return Matrix::scale(0.0, 0.0);
    }

    let sx = viewport.width() / view_box.width();
    let sy = viewport.height() / view_box.height();

    // "none" -> anisotropic scaling regardless of meet/slice.
    let (scale_x, scale_y) = if par.align.is_none() {
        (sx, sy)
    } else {
        let s = match par.meet_or_slice {
            MeetOrSlice::Meet => sx.min(sy),
            MeetOrSlice::Slice => sx.max(sy),
        };
        (s, s)
    };

    let (cx, cy) = match par.align {
        None => (0.0, 0.0),
        Some((ax, ay)) => (
            match ax {
                AlignX::Min => 0.0,
                AlignX::Mid => 0.5,
                AlignX::Max => 1.0,
            },
            match ay {
                AlignY::Min => 0.0,
                AlignY::Mid => 0.5,
                AlignY::Max => 1.0,
            },
        ),
    };

    let tx = (-view_box.left).mul_add(
        scale_x,
        view_box.width().mul_add(-scale_x, viewport.width()) * cx,
    );
    let ty = (-view_box.top).mul_add(
        scale_y,
        view_box.height().mul_add(-scale_y, viewport.height()) * cy,
    );

    Matrix::translate(viewport.left + tx, viewport.top + ty)
        .concat(&Matrix::scale(scale_x, scale_y))
}

fn dom_has_inline_styles(node: &SvgNode, depth: usize) -> bool {
    if node.attributes.contains_key("style") {
        return true;
    }
    depth < MAX_RENDER_DEPTH
        && node
            .children
            .iter()
            .any(|child| dom_has_inline_styles(child, depth + 1))
}

/// True when a node draws a single atomic shape and has no descendants —
/// the condition under which `opacity` can be applied as paint alpha rather
/// than an offscreen layer (`SkSVGRenderContext::applyOpacity`, kLeaf).
const fn is_leaf_shape(node: &SvgNode) -> bool {
    node.children.is_empty()
        && matches!(
            node.kind,
            SvgNodeKind::Rect(_)
                | SvgNodeKind::Circle(_)
                | SvgNodeKind::Ellipse(_)
                | SvgNodeKind::Line(_)
                | SvgNodeKind::Polyline(_)
                | SvgNodeKind::Polygon(_)
                | SvgNodeKind::Path(_)
        )
}

/// `true` for a strictly positive, finite dimension.
fn is_positive(v: Scalar) -> bool {
    v > 0.0 && v.is_finite()
}

/// Effective corner radii of a rect: each clamped to half the corresponding
/// dimension (SVG 1.1 §9.2). Both are zero unless both are positive
/// (`SkRRect::MakeRectXY`: a radius <= 0 gives square corners).
fn rect_radii(rect: &SvgRect) -> (Scalar, Scalar) {
    let rx = rect.rx.min(rect.width / 2.0);
    let ry = rect.ry.min(rect.height / 2.0);
    if is_positive(rx) && is_positive(ry) {
        (rx, ry)
    } else {
        (0.0, 0.0)
    }
}

/// The outline of a basic shape or path element as a [`Path`], or `None`
/// for non-shape elements and shapes whose geometry disables rendering
/// (non-positive size/radius, too few points).
fn shape_path(node: &SvgNode) -> Option<Path> {
    let mut b = PathBuilder::new();
    match &node.kind {
        SvgNodeKind::Rect(rect) => {
            if !(is_positive(rect.width) && is_positive(rect.height)) {
                return None;
            }
            let r = Rect::from_xywh(rect.x, rect.y, rect.width, rect.height);
            let (rx, ry) = rect_radii(rect);
            if rx > 0.0 {
                b.add_round_rect(&r, rx, ry);
            } else {
                b.add_rect(&r);
            }
        }
        SvgNodeKind::Circle(c) => {
            if !is_positive(c.r) {
                return None;
            }
            b.add_circle(c.cx, c.cy, c.r);
        }
        SvgNodeKind::Ellipse(e) => {
            if !(is_positive(e.rx) && is_positive(e.ry)) {
                return None;
            }
            b.add_oval(&Rect::from_xywh(
                e.cx - e.rx,
                e.cy - e.ry,
                e.rx * 2.0,
                e.ry * 2.0,
            ));
        }
        SvgNodeKind::Line(l) => {
            b.move_to(l.x1, l.y1);
            b.line_to(l.x2, l.y2);
        }
        SvgNodeKind::Polyline(points) if points.len() >= 2 => {
            b.add_polygon(points, false);
        }
        // Two points still make a closed polygon (SkSVGPoly strokes it
        // out and back); its fill covers no area.
        SvgNodeKind::Polygon(points) if points.len() >= 2 => {
            b.add_polygon(points, true);
        }
        SvgNodeKind::Path(p) => return Some((**p).clone()),
        _ => return None,
    }
    Some(b.build())
}

/// Run `f` on the outline of a basic shape or path element (see
/// [`shape_path`]) without copying a `<path>`'s geometry.
fn with_shape_path<R>(node: &SvgNode, f: impl FnOnce(&Path) -> R) -> Option<R> {
    if let SvgNodeKind::Path(path) = &node.kind {
        return Some(f(path));
    }
    shape_path(node).map(|path| f(&path))
}

/// What a path makes the rasterizer do, measured in device space.
struct PathExtent {
    /// Number of points.
    points: u64,
    /// Scanlines crossed inside the clip, summed over the legs of the
    /// path's control polygon (each widened by the outset it was measured
    /// with).
    crossings: f64,
    /// Number of legs crossing at least part of a scanline inside the clip:
    /// a bound on how many edges cross one scanline.
    legs: u64,
    /// Length of the control polygon.
    length: f64,
    /// Bounding box of the points; `None` for an empty path.
    bounds: Option<Rect>,
}

/// Measure `path` as drawn under `matrix` against the device `clip`.
/// `outset` (device pixels) widens every leg vertically, as stroking does.
/// Non-finite coordinates count as reaching the edge of the clip.
fn path_extent(path: &Path, matrix: &Matrix, clip: &Rect, outset: Scalar) -> PathExtent {
    let mut extent = PathExtent {
        points: u64::try_from(path.point_count()).unwrap_or(u64::MAX),
        crossings: 0.0,
        legs: 0,
        length: 0.0,
        bounds: None,
    };
    let mut current = Point::new(0.0, 0.0);
    let mut start = current;
    let leg = |from: Point, to: Point, extent: &mut PathExtent| {
        // `f32::min`/`max` return the other operand for a NaN.
        let top = (from.y.min(to.y) - outset).max(clip.top);
        let bottom = (from.y.max(to.y) + outset).min(clip.bottom);
        if bottom > top {
            extent.crossings += f64::from(bottom - top);
            extent.legs += 1;
        }
        let length = f64::from((to.x - from.x).hypot(to.y - from.y));
        if length.is_finite() {
            extent.length += length;
        } else {
            extent.length = f64::INFINITY;
        }
        let bounds = extent
            .bounds
            .get_or_insert_with(|| Rect::new(from.x, from.y, from.x, from.y));
        for p in [from, to] {
            bounds.left = bounds.left.min(p.x);
            bounds.top = bounds.top.min(p.y);
            bounds.right = bounds.right.max(p.x);
            bounds.bottom = bounds.bottom.max(p.y);
        }
    };
    for element in path {
        match element {
            PathElement::Move(p) => {
                current = matrix.map_point(p);
                start = current;
            }
            PathElement::Line(p) => {
                let p = matrix.map_point(p);
                leg(current, p, &mut extent);
                current = p;
            }
            PathElement::Quad(c, p) | PathElement::Conic(c, p, _) => {
                let (c, p) = (matrix.map_point(c), matrix.map_point(p));
                leg(current, c, &mut extent);
                leg(c, p, &mut extent);
                current = p;
            }
            PathElement::Cubic(c1, c2, p) => {
                let (c1, c2, p) = (
                    matrix.map_point(c1),
                    matrix.map_point(c2),
                    matrix.map_point(p),
                );
                leg(current, c1, &mut extent);
                leg(c1, c2, &mut extent);
                leg(c2, p, &mut extent);
                current = p;
            }
            PathElement::Close => {
                leg(current, start, &mut extent);
                current = start;
            }
        }
    }
    extent
}

impl PathExtent {
    /// Draw-cost units for the scanline crossings of the edges the
    /// rasterizer makes of the path, `edges` per leg (see
    /// [`SORTED_CROSSINGS_LOG2`]).
    fn crossing_cost(&self, edges: f64) -> f64 {
        #[allow(
            clippy::cast_precision_loss,
            reason = "an estimate; leg counts are far below 2^53"
        )]
        let legs = self.legs as f64 * edges;
        let sorting = (legs.log2() / SORTED_CROSSINGS_LOG2).max(1.0);
        self.crossings * edges * CROSSING_COST * sorting
    }
}

/// Area, in device pixels, of `bounds` grown by `outset` inside `clip`.
fn covered_area(bounds: Option<Rect>, clip: &Rect, outset: Scalar) -> f64 {
    let Some(b) = bounds else {
        return 0.0;
    };
    let width = (b.right + outset).min(clip.right) - (b.left - outset).max(clip.left);
    let height = (b.bottom + outset).min(clip.bottom) - (b.top - outset).max(clip.top);
    if width > 0.0 && height > 0.0 {
        f64::from(width) * f64::from(height)
    } else {
        0.0
    }
}

/// A non-negative cost estimate as budget units (saturating; a NaN counts
/// as zero).
const fn cost_units(cost: f64) -> u64 {
    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "a float-to-int cast saturates and maps NaN to 0, which is what a budget charge wants"
    )]
    let units = cost.max(0.0).ceil() as u64;
    units
}

/// Draw-cost units per covered device pixel for `paint`.
fn pixel_cost(paint: &Paint) -> f64 {
    if paint.shader().is_some() {
        GRADIENT_PIXEL_COST
    } else {
        1.0
    }
}

/// The largest factor by which `matrix` scales a length.
fn max_scale(matrix: &Matrix) -> Scalar {
    let x = matrix.scale_x().hypot(matrix.skew_y());
    let y = matrix.skew_x().hypot(matrix.scale_y());
    let scale = x.max(y);
    if scale.is_finite() { scale } else { 0.0 }
}

/// Intersect the clip of `canvas` with `rect` (in user space), anti-aliased
/// where that makes a difference. `false` if the draw budget does not cover
/// it (nothing is clipped then, and the render has ended).
///
/// An anti-aliased clip is a coverage mask over the clipped area, which
/// costs time to build and to carry along. Under a transform that keeps the
/// rectangle axis-aligned, two common cases need none and cost nothing: a
/// rectangle that contains the whole current clip (clipping to it changes
/// nothing), and one whose device edges lie on pixel boundaries (where
/// anti-aliasing changes nothing). Everything else is charged by the area
/// of the mask.
fn clip_to_rect(rect: &Rect, canvas: &mut Canvas<'_>, ctx: &RenderContext<'_>) -> bool {
    let matrix = canvas.total_matrix();
    let clip = canvas.clip_bounds();
    let device = matrix.map_rect(rect);
    #[allow(
        clippy::float_cmp,
        reason = "exactly zero skew is what keeps a rectangle axis-aligned"
    )]
    let axis_aligned = matrix.skew_x() == 0.0 && matrix.skew_y() == 0.0;
    if axis_aligned {
        if device.left <= clip.left
            && device.top <= clip.top
            && device.right >= clip.right
            && device.bottom >= clip.bottom
        {
            return true;
        }
        let on_pixel = |v: Scalar| (v - v.round()).abs() < 1.0 / 256.0;
        if [device.left, device.top, device.right, device.bottom]
            .into_iter()
            .all(on_pixel)
        {
            canvas.clip_rect(rect, ClipOp::Intersect, false);
            return true;
        }
    }
    let area = covered_area(Some(device), &clip, 1.0);
    if !ctx.spend_draw(DRAW_BASE_COST.saturating_add(cost_units(area / CLIP_PIXELS_PER_UNIT))) {
        return false;
    }
    ctx.mask_pixels.set(cost_units(area));
    canvas.clip_rect(rect, ClipOp::Intersect, true);
    true
}

/// Intersect the clip of `canvas` with `path` (the geometry of a
/// `<clipPath>`). `false` if the draw budget does not cover it.
///
/// A clip path that is a plain rectangle goes through [`clip_to_rect`];
/// any other is charged like filling it, plus the area of the mask it is
/// rasterized into.
fn clip_to_path(path: &Path, canvas: &mut Canvas<'_>, ctx: &RenderContext<'_>) -> bool {
    if let Some(rect) = path.is_rect()
        && !path.fill_type().is_inverse()
    {
        return clip_to_rect(&rect, canvas, ctx);
    }
    let clip = canvas.clip_bounds();
    let extent = path_extent(path, canvas.total_matrix(), &clip, 0.0);
    let area = covered_area(extent.bounds, &clip, 1.0);
    let cost = DRAW_BASE_COST
        .saturating_add(extent.points.saturating_mul(FILL_POINT_COST))
        .saturating_add(cost_units(
            extent.crossing_cost(1.0) + area / CLIP_PIXELS_PER_UNIT,
        ));
    if !ctx.spend_draw(cost) {
        return false;
    }
    ctx.mask_pixels.set(cost_units(area));
    canvas.clip_path(path, ClipOp::Intersect, true);
    true
}

/// Draw cost (see [`MAX_RENDER_DRAW_COST`]) of filling `path` with `paint`
/// on `canvas`.
fn fill_cost(path: &Path, paint: &Paint, canvas: &Canvas<'_>) -> u64 {
    let clip = canvas.clip_bounds();
    let extent = path_extent(path, canvas.total_matrix(), &clip, 0.0);
    let area = covered_area(extent.bounds, &clip, 0.0);
    let crossings = if area > 0.0 {
        extent.crossing_cost(1.0)
    } else {
        0.0
    };
    DRAW_BASE_COST
        .saturating_add(extent.points.saturating_mul(FILL_POINT_COST))
        .saturating_add(cost_units(area.mul_add(pixel_cost(paint), crossings)))
}

/// Draw cost (see [`MAX_RENDER_DRAW_COST`]) of stroking `path` with `paint`
/// on `canvas`.
fn stroke_cost(path: &Path, paint: &Paint, canvas: &Canvas<'_>) -> u64 {
    let clip = canvas.clip_bounds();
    let matrix = canvas.total_matrix();
    // A hairline is one device pixel wide.
    let width = (paint.stroke_width().abs() * max_scale(matrix)).max(1.0);
    // Miter joins reach up to the miter limit times half the width.
    let outset = width * 2.5;
    let extent = path_extent(path, matrix, &clip, width / 2.0);
    let box_area = covered_area(extent.bounds, &clip, outset);
    if box_area <= 0.0 {
        return DRAW_BASE_COST.saturating_add(extent.points.saturating_mul(FILL_POINT_COST));
    }
    // Two outline edges per leg; round joins and caps add arcs of about
    // the same height again, and dashing adds caps along the way.
    let mut edges = 2.0;
    let mut point_cost = STROKE_POINT_COST;
    if paint.stroke_join() == StrokeJoin::Round || paint.stroke_cap() == StrokeCap::Round {
        edges += 1.0;
        point_cost += ROUND_STROKE_POINT_COST;
    }
    if paint.path_effect().is_some() {
        edges += 1.0;
    }
    #[allow(
        clippy::cast_precision_loss,
        reason = "an estimate; point counts are far below 2^53"
    )]
    let points = extent.points as f64;
    let width = f64::from(width);
    // The stroke covers its length times its width (plus a join per
    // point), but never more than its bounding box inside the clip.
    let area = extent
        .length
        .mul_add(width, points * width * width)
        .min(box_area);
    DRAW_BASE_COST
        .saturating_add(extent.points.saturating_mul(point_cost))
        .saturating_add(cost_units(
            area.mul_add(pixel_cost(paint), extent.crossing_cost(edges)),
        ))
}

/// Render a single SVG node under the inherited presentation `parent`.
///
/// `depth` is the recursion depth of the walk (element nesting plus `<use>`
/// indirection). `via` is the `<use>` element `node` is the direct target
/// of, if any (which is what makes a `<symbol>` render, and what sizes it).
fn render_node(
    node: &SvgNode,
    canvas: &mut Canvas<'_>,
    ctx: &RenderContext<'_>,
    parent: &PresentationState,
    depth: usize,
    via: Option<&SvgNode>,
) {
    // `visible == false` is `display: none`: the whole subtree is skipped.
    if !node.visible || depth > MAX_RENDER_DEPTH {
        return;
    }
    // Past the deadline, or with no pixel work left, nothing more is drawn.
    if ctx.pixel_work.get() == 0 {
        ctx.cut_short.set(true);
        return;
    }
    if ctx.out_of_time() || !ctx.spend() || !ctx.charge_node(node) {
        return;
    }

    // Rendering under a clip mask costs a little per element.
    let mask = ctx.mask_pixels.get();
    if mask > 0 && !ctx.spend_draw(mask / MASK_PIXELS_PER_UNIT) {
        return;
    }

    ctx.active.borrow_mut().push(std::ptr::from_ref(node));
    canvas.save();
    render_node_inner(node, canvas, ctx, parent, depth, via);
    canvas.restore();
    ctx.mask_pixels.set(mask);
    ctx.active.borrow_mut().pop();
}

/// Body of [`render_node`], run between the caller's `save`/`restore` so
/// that early returns need no cleanup.
fn render_node_inner(
    node: &SvgNode,
    canvas: &mut Canvas<'_>,
    ctx: &RenderContext<'_>,
    parent: &PresentationState,
    depth: usize,
    via: Option<&SvgNode>,
) {
    // Resolve this element's presentation state against the inherited one
    // (the visit has been charged the attributes it parses).
    let mut state = parent.resolve(node);

    canvas.concat(&node.transform);

    // clip-path reference applied before drawing the node contents.
    if !apply_clip_path(node, canvas, ctx) {
        return;
    }

    // A nested `<svg>` (anything but the document root, which the caller
    // has mapped already) and an instantiated `<symbol>` (with or without a
    // `viewBox`) establish a new viewport for their content.
    let new_viewport = match &node.kind {
        // (A `<use>` referencing the `<svg>` directly sizes it with its own
        // `width`/`height`, as it does a `<symbol>`.)
        SvgNodeKind::Svg if depth > 0 => {
            Some(enter_viewport(node, via, canvas, ctx, state.viewport, true))
        }
        SvgNodeKind::Unknown(tag) if tag == "symbol" && via.is_some() => Some(enter_viewport(
            node,
            via,
            canvas,
            ctx,
            state.viewport,
            false,
        )),
        _ => None,
    };
    match new_viewport {
        Some(Some(size)) => state.viewport = size,
        // A viewport with no area: nothing in it is rendered.
        Some(None) => return,
        None => {}
    }

    // Group/element opacity (SkSVGRenderContext::applyOpacity). We can fold
    // opacity into paint alpha only when it affects a single atomic draw:
    // a leaf shape with exactly one of fill/stroke. Otherwise we composite
    // through an offscreen layer so overlapping coverage isn't double-hit.
    let opacity = node.opacity.clamp(0.0, 1.0);
    if opacity <= 0.0 {
        return;
    }
    let has_fill = !matches!(state.fill, SvgPaint::None);
    let has_stroke = !matches!(state.stroke, SvgPaint::None);
    let can_defer = opacity < 1.0 && is_leaf_shape(node) && (has_fill ^ has_stroke);
    let deferred = if can_defer { opacity } else { 1.0 };
    let use_layer = opacity < 1.0 && !can_defer && !matches!(node.kind, SvgNodeKind::Image(_));
    let Some(layers) = open_effect_layers(node, canvas, ctx, &state, use_layer.then_some(opacity))
    else {
        return;
    };

    match &node.kind {
        SvgNodeKind::Use(href) => {
            if let Some(referenced) = ctx.lookup(href) {
                // A reference to a node that is already being rendered is a
                // cycle; skip it. So is one nested past `MAX_USE_DEPTH`.
                if !ctx.is_active(referenced) && ctx.use_nesting.get() < MAX_USE_DEPTH {
                    ctx.use_nesting.set(ctx.use_nesting.get() + 1);
                    render_node(referenced, canvas, ctx, &state, depth + 1, Some(node));
                    ctx.use_nesting.set(ctx.use_nesting.get() - 1);
                }
            }
        }
        SvgNodeKind::Group | SvgNodeKind::Svg => {
            for child in &node.children {
                render_node(child, canvas, ctx, &state, depth + 1, None);
            }
        }
        SvgNodeKind::Defs
        | SvgNodeKind::ClipPath(_)
        | SvgNodeKind::LinearGradient(_)
        | SvgNodeKind::RadialGradient(_) => {
            // Definition-only elements — not part of the rendered tree.
        }
        SvgNodeKind::Unknown(tag) => {
            // Render children so that unknown wrappers (e.g. <switch>,
            // <a>) don't hide their contents — except for elements that
            // are never rendered directly. A <symbol> only renders when
            // instantiated by <use>.
            let render_children = match tag.as_str() {
                "symbol" => via.is_some(),
                other => !NON_RENDERED_ELEMENTS.contains(&other),
            };
            if render_children {
                for child in &node.children {
                    render_node(child, canvas, ctx, &state, depth + 1, None);
                }
            }
        }
        _ => {
            if state.visible {
                draw_leaf(node, canvas, ctx, &state, deferred, opacity, depth);
            }
        }
    }

    close_effect_layers(&layers, canvas, ctx, &state, depth);
}

/// Intersect the clip with `node`'s `clip-path`, if it has one. `false`
/// when nothing of the element can show: the clip path is empty, it is in
/// bounding-box units and the element has no bounding box, or the draw
/// budget does not cover it. Kept out of line so that its locals do not
/// enlarge the recursive [`render_node_inner`] frame.
#[inline(never)]
fn apply_clip_path(node: &SvgNode, canvas: &mut Canvas<'_>, ctx: &RenderContext<'_>) -> bool {
    let clip_node = node
        .attributes
        .get("clip-path")
        .and_then(|href| extract_url_id(href))
        .and_then(|id| ctx.lookup(id))
        .filter(|n| matches!(n.kind, SvgNodeKind::ClipPath(_)));
    let Some(clip_node) = clip_node else {
        return true;
    };
    if !ctx.charge_node(clip_node) {
        return false;
    }
    let path = ctx.clip_path_for(clip_node);
    if path.is_empty() {
        // A clip path with no geometry clips everything away.
        return false;
    }
    // In bounding-box units the (cached, unit-square) geometry is mapped
    // onto this element's bounding box; an element without one has
    // nothing to clip to and is not drawn.
    let bbox_units = clip_node
        .attributes
        .get("clipPathUnits")
        .is_some_and(|units| units.trim() == "objectBoundingBox");
    if !bbox_units {
        // Applying a clip path is rasterization work too.
        return clip_to_path(&path, canvas, ctx);
    }
    let bbox = object_bounds(node, ctx);
    is_positive(bbox.width())
        && is_positive(bbox.height())
        && clip_to_path(&path.transformed(&obb_matrix(bbox)), canvas, ctx)
}

/// The layers [`open_effect_layers`] opened for an element.
struct EffectLayers<'dom> {
    /// Whether a group-opacity layer is open.
    opacity: bool,
    /// The mask to composite into the mask layer that is open, if any (see
    /// [`MaskLayer`]).
    mask: Option<MaskLayer<'dom>>,
    /// Whether a filter layer is open (inside a save holding the clip to
    /// the filter region).
    filter: bool,
    /// What these layers cost (see `RenderContext::open_layer`).
    charge: LayerCharge,
}

/// A mask whose layer [`open_mask_layer`] opened.
#[derive(Clone, Copy)]
struct MaskLayer<'dom> {
    /// The `<mask>` element.
    mask: &'dom SvgNode,
    /// The mask region; `None` when unclipped.
    region: Option<Rect>,
    /// The masked element's bounding box (empty when not needed).
    bbox: Rect,
    /// What the mask's layers cost.
    charge: LayerCharge,
}

/// Open the layers an element renders through: group `opacity` (when the
/// element needs a layer for it), its mask and its filter. `None` — with
/// nothing left open — when the element must not be drawn.
///
/// Each layer is bounded by what can show of it — the opacity layer by the
/// element's content, the mask layer by the mask region and the content,
/// the filter layer by the filter region — and is charged by that area to
/// the work budget before it is opened ([`RenderContext::open_layer`]).
#[inline(never)]
fn open_effect_layers<'dom>(
    node: &SvgNode,
    canvas: &mut Canvas<'_>,
    ctx: &RenderContext<'dom>,
    state: &PresentationState,
    opacity: Option<Scalar>,
) -> Option<EffectLayers<'dom>> {
    let mut layers = EffectLayers {
        opacity: false,
        mask: None,
        filter: false,
        charge: LayerCharge::default(),
    };
    if let Some(opacity) = opacity {
        match open_opacity_layer(node, canvas, ctx, state, opacity) {
            OpacityLayer::Opened(charge) => {
                layers.opacity = true;
                layers.charge += charge;
            }
            // Drawing the group without its layer would show it at full
            // opacity, so it is not drawn.
            OpacityLayer::Refused => return None,
        }
    }

    // A mask multiplies the element (as a unit) by the mask's coverage, so
    // the element is drawn into a layer the mask is then composited into.
    let Ok(mask) = open_mask_layer(node, canvas, ctx, state) else {
        close_effect_layers_unwinding(&layers, canvas, ctx);
        return None;
    };
    if let Some(mask) = mask {
        layers.charge += mask.charge;
        layers.mask = Some(mask);
    }

    // A filter applies to the element as a unit, before clipping and masking.
    match open_filter_layer(node, canvas, ctx, state) {
        Ok(Some(charge)) => {
            layers.filter = true;
            layers.charge += charge;
        }
        Ok(None) => {}
        Err(()) => {
            if layers.mask.is_some() {
                canvas.restore();
            }
            close_effect_layers_unwinding(&layers, canvas, ctx);
            return None;
        }
    }
    Some(layers)
}

/// Close the opacity layer `layers` holds (if any) and release the pixels
/// of all of them, when an element is abandoned before its content is
/// drawn. A mask or filter layer must have been restored by the caller.
fn close_effect_layers_unwinding(
    layers: &EffectLayers<'_>,
    canvas: &mut Canvas<'_>,
    ctx: &RenderContext<'_>,
) {
    if layers.opacity {
        canvas.restore();
        ctx.layers.set(ctx.layers.get() - 1);
    }
    ctx.close_layer(layers.charge);
}

/// Close the layers [`open_effect_layers`] opened for an element,
/// compositing its mask.
#[inline(never)]
fn close_effect_layers(
    layers: &EffectLayers<'_>,
    canvas: &mut Canvas<'_>,
    ctx: &RenderContext<'_>,
    state: &PresentationState,
    depth: usize,
) {
    if layers.filter {
        // The layer, then the clip to the filter region.
        canvas.restore();
        canvas.restore();
    }
    if let Some(mask) = layers.mask {
        composite_mask(&mask, canvas, ctx, state, depth);
        canvas.restore();
    }
    close_effect_layers_unwinding(layers, canvas, ctx);
}

/// What [`open_opacity_layer`] did.
enum OpacityLayer {
    /// The layer is open, at this charge.
    Opened(LayerCharge),
    /// No layer, and the element must not be drawn: without its layer it
    /// would show at full opacity.
    Refused,
}

/// Open the offscreen layer that composites `node` with group `opacity`.
///
/// The layer is sized to the element's content where that can be bounded
/// cheaply ([`layer_content_bounds`]) and to the current clip otherwise.
/// Its area in device pixels must fit the layers open at once
/// ([`RenderContext::open_layer`]) and is charged to [`MAX_LAYER_PIXELS`];
/// when either does not cover it, or [`MAX_LAYER_DEPTH`] layers are open
/// already, nothing is opened, the element is not drawn
/// ([`OpacityLayer::Refused`]) and the render reports it.
fn open_opacity_layer(
    node: &SvgNode,
    canvas: &mut Canvas<'_>,
    ctx: &RenderContext<'_>,
    state: &PresentationState,
    opacity: Scalar,
) -> OpacityLayer {
    let content = layer_content_bounds(node, state, ctx, canvas.total_matrix());
    let hint = match content {
        LayerBounds::Rect(bounds) => Some(bounds),
        // Content with no extent at all: an empty layer.
        LayerBounds::Empty => Some(Rect::EMPTY),
        LayerBounds::Unknown => None,
    };
    let mut layer_paint = Paint::new();
    layer_paint.set_alpha(opacity);
    let rec = SaveLayerRec {
        bounds: hint.as_ref(),
        paint: Some(&layer_paint),
        flags: SaveLayerFlags::default(),
    };
    let area = layer_allocation(canvas, &rec);
    // Held while open, composited as it closes.
    let charge = LayerCharge::new(area, 1);
    if !ctx.open_layer(charge) {
        return OpacityLayer::Refused;
    }
    if ctx.layers.get() >= MAX_LAYER_DEPTH || !RenderContext::take(&ctx.layer_pixels, area) {
        ctx.close_layer(charge);
        ctx.cut_short.set(true);
        return OpacityLayer::Refused;
    }

    ctx.layers.set(ctx.layers.get() + 1);
    canvas.save_layer(&rec);
    OpacityLayer::Opened(charge)
}

/// Open the layer `node`'s filter applies through, if it has a supported
/// filter (see [`build_filter`]): a save clipped to the filter region, and
/// in it a layer bounded by the region. The layer is opened
/// ([`RenderContext::open_layer`]) for the area the canvas allocates for it
/// ([`Canvas::layer_bounds`]: the clipped region plus what the filter reads
/// from around it), its work at close being that area once, plus once per
/// pass of the filter over it. Returns what the layer opened costs;
/// `Ok(None)` when no filter applies (the element is then drawn
/// unfiltered); `Err` when the element must not be drawn: its filter region
/// is empty (`objectBoundingBox` units on an element without a bounding
/// box) or the layer cannot be afforded.
fn open_filter_layer(
    node: &SvgNode,
    canvas: &mut Canvas<'_>,
    ctx: &RenderContext<'_>,
    state: &PresentationState,
) -> Result<Option<LayerCharge>, ()> {
    let Some((filter, passes, region)) = resolve_filter(node, ctx, state.viewport)? else {
        return Ok(None);
    };
    canvas.save();
    if !clip_to_rect(&region, canvas, ctx) {
        canvas.restore();
        return Err(());
    }
    let mut filter_paint = Paint::new();
    filter_paint.set_image_filter(Some(filter));
    let rec = SaveLayerRec {
        bounds: Some(&region),
        paint: Some(&filter_paint),
        flags: SaveLayerFlags::default(),
    };
    // What the canvas will allocate and filter: the filter reads past the
    // clip (a blur's margin, an offset's source), up to 3W x 3H.
    let area = layer_allocation(canvas, &rec);
    // Held while open; filtered, pass by pass, and composited as it closes.
    let charge = LayerCharge::new(area, 1 + passes);
    if !ctx.open_layer(charge) {
        canvas.restore();
        return Err(());
    }
    canvas.save_layer(&rec);
    Ok(Some(charge))
}

/// The filter `node` is drawn through, if it has a supported one (see
/// [`build_filter`]): the filter, its number of passes and the filter region
/// (in `node`'s user space; `viewport` is the size percentages resolve
/// against). `Ok(None)` when no filter applies (the element is drawn
/// unfiltered); `Err` when the element must not be drawn: its filter region
/// is empty (`objectBoundingBox` units on an element without a bounding
/// box).
fn resolve_filter(
    node: &SvgNode,
    ctx: &RenderContext<'_>,
    viewport: (Scalar, Scalar),
) -> Result<Option<(ImageFilterRef, u64, Rect)>, ()> {
    let Some(filter_node) = ctx.lookup_unknown(node, "filter", "filter") else {
        return Ok(None);
    };
    // Applying the filter reads its attributes and its primitives'.
    let charged = ctx.charge_node(filter_node)
        && (filter_node.children.len() > MAX_FILTER_PRIMITIVES
            || filter_node.children.iter().all(|p| ctx.charge_node(p)));
    if !charged {
        return Err(());
    }
    let user_space = is_user_space(filter_node, "filterUnits", false);
    let primitive_bbox = !is_user_space(filter_node, "primitiveUnits", true);
    let bbox = if user_space && !primitive_bbox {
        Rect::EMPTY
    } else {
        object_bounds(node, ctx)
    };
    let has_bbox = is_positive(bbox.width()) && is_positive(bbox.height());
    let Some((filter, passes)) = build_filter(filter_node, primitive_bbox.then_some(bbox)) else {
        return Ok(None);
    };
    if !user_space && !has_bbox {
        return Err(());
    }
    let region = unit_rect(
        own_attr(filter_node),
        user_space,
        bbox,
        viewport,
        ["-10%", "-10%", "120%", "120%"],
    );
    if !(is_positive(region.width()) && is_positive(region.height())) {
        return Err(());
    }
    Ok(Some((filter, passes, region)))
}

/// Open the layer `node` is drawn into for its mask, if it has one: bounded
/// by the mask region and the element's content, holding twice the area the
/// canvas allocates for it ([`layer_allocation`])
/// (the element layer, and the mask's beside it as it closes) and charged
/// [`MASK_LAYER_COST`] times that area. Masks nested deeper than
/// [`MAX_RESOURCE_DEPTH`] are ignored. `Err` when the element must not be
/// drawn: its mask is used inside its own content (a reference cycle), or
/// the layers cannot be afforded.
fn open_mask_layer<'dom>(
    node: &SvgNode,
    canvas: &mut Canvas<'_>,
    ctx: &RenderContext<'dom>,
    state: &PresentationState,
) -> Result<Option<MaskLayer<'dom>>, ()> {
    if ctx.resource_depth.get() >= MAX_RESOURCE_DEPTH {
        return Ok(None);
    }
    let Some(mask) = ctx.lookup_unknown(node, "mask", "mask") else {
        return Ok(None);
    };
    // Applying the mask reads its attributes (here and in
    // `composite_mask`).
    if ctx.is_active(mask) || !ctx.charge_node(mask) {
        return Err(());
    }

    // Nothing shows outside the mask region. An element without a bounding
    // box (text without a font, an empty group) has no region in
    // bounding-box units; leave it unclipped rather than hide the element.
    let user_space = is_user_space(mask, "maskUnits", false);
    let bbox = if user_space && is_user_space(mask, "maskContentUnits", true) {
        Rect::EMPTY
    } else {
        object_bounds(node, ctx)
    };
    let has_bbox = is_positive(bbox.width()) && is_positive(bbox.height());
    let region = (user_space || has_bbox).then(|| {
        unit_rect(
            own_attr(mask),
            user_space,
            bbox,
            state.viewport,
            ["-10%", "-10%", "120%", "120%"],
        )
    });
    let bounds = match (
        region,
        layer_content_bounds(node, state, ctx, canvas.total_matrix()),
    ) {
        (_, LayerBounds::Empty) => Some(Rect::EMPTY),
        (Some(region), LayerBounds::Rect(content)) => {
            Some(region.intersect(&content).unwrap_or(Rect::EMPTY))
        }
        (None, LayerBounds::Rect(content)) => Some(content),
        (region, LayerBounds::Unknown) => region,
    };
    let rec = SaveLayerRec {
        bounds: bounds.as_ref(),
        paint: None,
        flags: SaveLayerFlags::default(),
    };
    // The element layer, held while open; as it closes, the mask layer
    // beside it (`composite_mask` opens it unbounded inside the element
    // layer, whose clip is this layer's area) and compositing the mask.
    let area = layer_allocation(canvas, &rec);
    let charge = LayerCharge {
        area: area.saturating_mul(2),
        work: area.saturating_mul(MASK_LAYER_COST),
    };
    if !ctx.open_layer(charge) {
        return Err(());
    }
    canvas.save_layer(&rec);
    Ok(Some(MaskLayer {
        mask,
        region,
        bbox,
        charge,
    }))
}

/// Draw the mask's content and multiply the element layer beneath (opened
/// by [`open_mask_layer`]) by its coverage (`SkSVGMask::renderMask`).
/// `state` is the masked element's presentation state.
fn composite_mask(
    layer: &MaskLayer<'_>,
    canvas: &mut Canvas<'_>,
    ctx: &RenderContext<'_>,
    state: &PresentationState,
    depth: usize,
) {
    let mask = layer.mask;
    let mut paint = Paint::new();
    paint.set_blend_mode(BlendMode::DstIn);
    if mask.attributes.get("mask-type").map(|v| v.trim()) != Some("alpha") {
        paint.set_color_filter(Some(Arc::new(LuminanceMask)));
    }
    canvas.save_layer(&SaveLayerRec {
        bounds: None,
        paint: Some(&paint),
        flags: SaveLayerFlags::default(),
    });

    let clip_mask = ctx.mask_pixels.get();
    let clipped = layer
        .region
        .is_none_or(|region| clip_to_rect(&region, canvas, ctx));
    if clipped {
        if !is_user_space(mask, "maskContentUnits", true) {
            canvas.concat(&obb_matrix(layer.bbox));
        }
        let content = PresentationState::initial(state.viewport).resolve(mask);
        ctx.with_resource(mask, || {
            for child in &mask.children {
                render_node(child, canvas, ctx, &content, depth + 1, None);
            }
        });
    }
    ctx.mask_pixels.set(clip_mask);
    canvas.restore();
}

/// Turns a rendered mask into coverage: alpha becomes the pixel's luminance
/// (linear-light coefficients applied to sRGB values, as `SkLumaColorFilter`
/// and browsers do) times its alpha.
#[derive(Debug)]
struct LuminanceMask;

impl ColorFilter for LuminanceMask {
    fn filter_color(&self, color: Color4f) -> Color4f {
        let luma = color
            .r
            .mul_add(0.2126, color.g.mul_add(0.7152, color.b * 0.0722));
        Color4f::new(0.0, 0.0, 0.0, luma * color.a)
    }
}

/// Build the image filter for a `<filter>` element: its primitives applied
/// in document order, each to the result of the one before.
///
/// `feGaussianBlur`, `feOffset` and `feDropShadow` are supported, each
/// reading the previous primitive's result: no `in`, `in="SourceGraphic"`
/// on the first primitive, or `in` naming the previous primitive's
/// `result`. Returns `None` (the element is then drawn unfiltered) when the
/// filter is empty, uses any other primitive or input (`SourceAlpha`, an
/// earlier result, …), since a partial result would be wrong, or has more
/// than [`MAX_FILTER_PRIMITIVES`] primitives.
///
/// With `primitive_bbox` (`primitiveUnits="objectBoundingBox"`), the
/// primitives' lengths (`stdDeviation`, `dx`, `dy`) are fractions of that
/// bounding box.
///
/// Also returns roughly how many passes over the layer the filter makes.
fn build_filter(filter: &SvgNode, primitive_bbox: Option<Rect>) -> Option<(ImageFilterRef, u64)> {
    // Non-finite numbers are not SVG numbers; they read as absent.
    let parse = |v: &str| v.trim().parse::<Scalar>().ok().filter(|v| v.is_finite());
    // Lengths along each axis in user units.
    let (scale_x, scale_y) = primitive_bbox.map_or((1.0, 1.0), |b| (b.width(), b.height()));
    let number = |node: &SvgNode, key: &str| {
        node.attributes
            .get(key)
            .and_then(|v| parse(v))
            .unwrap_or(0.0)
    };
    // `stdDeviation` is one number for both axes, or two.
    let std_deviation = |node: &SvgNode| {
        let mut values = node
            .attributes
            .get("stdDeviation")
            .map_or_default(String::as_str)
            .split(|c: char| c == ',' || c.is_whitespace())
            .filter_map(parse);
        let x = values.next().unwrap_or(0.0).max(0.0);
        let y = values.next().map_or(x, |y| y.max(0.0));
        (x * scale_x, y * scale_y)
    };

    if filter.children.len() > MAX_FILTER_PRIMITIVES {
        return None;
    }
    let mut chain: Option<ImageFilterRef> = None;
    let mut passes = 0;
    let mut previous_result: Option<&str> = None;
    for (index, primitive) in filter.children.iter().enumerate() {
        let SvgNodeKind::Unknown(tag) = &primitive.kind else {
            return None;
        };
        // Only the chain of results can be expressed.
        let input = primitive.attributes.get("in").map(|v| v.trim());
        let chained = match input {
            None | Some("") => true,
            Some("SourceGraphic") => index == 0,
            Some(name) => previous_result == Some(name),
        };
        if !chained {
            return None;
        }
        previous_result = primitive.attributes.get("result").map(|v| v.trim());
        // A blur is three box passes on each axis; a drop shadow adds a
        // composite.
        passes += match tag.as_str() {
            "feGaussianBlur" => 6,
            "feDropShadow" => 7,
            _ => 1,
        };
        let next: ImageFilterRef = match tag.as_str() {
            "feGaussianBlur" => {
                let (sx, sy) = std_deviation(primitive);
                Arc::new(BlurImageFilter::new(sx, sy, TileMode::Decal))
            }
            "feOffset" => Arc::new(OffsetImageFilter::new(
                number(primitive, "dx") * scale_x,
                number(primitive, "dy") * scale_y,
                None,
            )),
            "feDropShadow" => {
                let (sx, sy) = if primitive.attributes.contains_key("stdDeviation") {
                    std_deviation(primitive)
                } else {
                    (2.0 * scale_x, 2.0 * scale_y)
                };
                let mut color = primitive
                    .attributes
                    .get("flood-color")
                    .and_then(|c| crate::parser::parse_color(c))
                    .map_or(Color4f::new(0.0, 0.0, 0.0, 1.0), Color4f::from_color);
                if let Some(opacity) = primitive.attributes.get("flood-opacity") {
                    color.a *= crate::parser::parse_opacity(opacity).unwrap_or(1.0);
                }
                let offset = |key: &str| {
                    if primitive.attributes.contains_key(key) {
                        number(primitive, key)
                    } else {
                        2.0
                    }
                };
                Arc::new(DropShadowImageFilter::new(
                    offset("dx") * scale_x,
                    offset("dy") * scale_y,
                    sx,
                    sy,
                    color,
                    false,
                ))
            }
            _ => return None,
        };
        chain = Some(match chain {
            Some(inner) => Arc::new(ComposeImageFilter::new(next, inner)),
            None => next,
        });
    }
    chain.map(|chain| (chain, passes))
}

/// Whether `node` is an element named `tag` that has no typed node kind.
fn is_unknown(node: &SvgNode, tag: &str) -> bool {
    matches!(&node.kind, SvgNodeKind::Unknown(name) if name == tag)
}

/// Whether the units attribute value `value` (of a mask, pattern or filter)
/// is `userSpaceOnUse`, given what an absent or invalid value defaults to.
fn is_user_space_value(value: Option<&str>, default: bool) -> bool {
    match value.map(str::trim) {
        Some("userSpaceOnUse") => true,
        Some("objectBoundingBox") => false,
        _ => default,
    }
}

/// Whether the units attribute `key` of a mask or filter is
/// `userSpaceOnUse`, given what it defaults to.
fn is_user_space(node: &SvgNode, key: &str, default: bool) -> bool {
    is_user_space_value(node.attributes.get(key).map(String::as_str), default)
}

/// The `x`/`y`/`width`/`height` rectangle of a mask, pattern or filter in
/// user space, its attributes read through `attr`. In user-space units
/// percentages resolve against `viewport` (the size of the viewport the
/// referencing element is in); in object-bounding-box units the values (and
/// percentages) are fractions of `bbox`.
fn unit_rect<'a>(
    attr: impl Fn(&str) -> Option<&'a str>,
    user_space: bool,
    bbox: Rect,
    viewport: (Scalar, Scalar),
    defaults: [&'a str; 4],
) -> Rect {
    let raw = |key: &str, default: &'a str| attr(key).unwrap_or(default);
    if user_space {
        let lengths = LengthContext::new(viewport.0, viewport.1);
        let get = |key: &str, default, axis| lengths.resolve(raw(key, default), axis);
        return Rect::from_xywh(
            get("x", defaults[0], LengthType::Horizontal),
            get("y", defaults[1], LengthType::Vertical),
            get("width", defaults[2], LengthType::Horizontal),
            get("height", defaults[3], LengthType::Vertical),
        );
    }
    let get = |key: &str, default| crate::parser::parse_length(raw(key, default));
    let (x, y) = (get("x", defaults[0]), get("y", defaults[1]));
    let (w, h) = (get("width", defaults[2]), get("height", defaults[3]));
    Rect::from_xywh(
        x.mul_add(bbox.width(), bbox.left),
        y.mul_add(bbox.height(), bbox.top),
        w * bbox.width(),
        h * bbox.height(),
    )
}

/// The attribute reader of a node's own attributes, for [`unit_rect`].
fn own_attr<'a>(node: &'a SvgNode) -> impl Fn(&str) -> Option<&'a str> {
    move |key| node.attributes.get(key).map(String::as_str)
}

/// The device rectangle drawing on `canvas` can reach: the clip, within
/// the pixels drawn into — the surface, or the layer open on it, which may
/// extend past the surface (a filter layer holds what its filter reads
/// from around the clip, up to 3W x 3H). Asked of the canvas
/// ([`layer_pixel_bounds`]) so it cannot drift from what the canvas does.
fn drawable_rect(canvas: &Canvas<'_>) -> Rect {
    use skia_rs_core::cast::scalar_from_i32;

    let r = layer_pixel_bounds(
        canvas,
        &SaveLayerRec {
            bounds: None,
            paint: None,
            flags: SaveLayerFlags::default(),
        },
    );
    Rect::new(
        scalar_from_i32(r.left),
        scalar_from_i32(r.top),
        scalar_from_i32(r.right),
        scalar_from_i32(r.bottom),
    )
}

/// The device rectangle of the layer `canvas` allocates for `rec` now
/// ([`Canvas::layer_bounds`]: the hint within the clip within the pixels
/// drawn into, plus with an image filter what it reads from around them),
/// empty when it allocates none. Every layer and draw is measured through
/// it, so what the render charges is what the canvas really uses.
fn layer_pixel_bounds(canvas: &Canvas<'_>, rec: &SaveLayerRec<'_>) -> skia_rs_core::IRect {
    let r = canvas.layer_bounds(rec);
    if r.width() > 0 && r.height() > 0 {
        r
    } else {
        skia_rs_core::IRect::new(0, 0, 0, 0)
    }
}

/// The device pixels the layer `canvas` allocates for `rec` now (see
/// [`layer_pixel_bounds`]).
fn layer_allocation(canvas: &Canvas<'_>, rec: &SaveLayerRec<'_>) -> u64 {
    let r = layer_pixel_bounds(canvas, rec);
    u64::try_from(r.width()).unwrap_or(0) * u64::try_from(r.height()).unwrap_or(0)
}

/// The number of whole pixels `rect` covers, at least 1.
fn pixel_count(rect: Rect) -> u64 {
    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "rect lies within the canvas, whose area fits in u64; NaN saturates to 0"
    )]
    let area = (rect.width().max(1.0) * rect.height().max(1.0)).ceil() as u64;
    area.max(1)
}

/// The number of pixels `bounds` (in local coordinates) covers within the
/// clip on `canvas`. Stroke width is not included.
fn device_pixels(canvas: &Canvas<'_>, bounds: Rect) -> u64 {
    let device = canvas.total_matrix().map_rect(&bounds);
    pixel_count(
        device
            .intersect(&drawable_rect(canvas))
            .unwrap_or(Rect::EMPTY),
    )
}

/// The pixel work of drawing an element with bounds `bounds` under `state`:
/// the pixels it covers, four times over for each fill or stroke painted
/// with a gradient or pattern, which costs several times a solid color per
/// pixel.
fn shape_pixels(canvas: &Canvas<'_>, state: &PresentationState, bounds: Rect) -> u64 {
    let weight = |paint: &SvgPaint| match paint {
        SvgPaint::None => 0,
        SvgPaint::Url(..) => 4,
        SvgPaint::Color(_) | SvgPaint::CurrentColor => 1,
    };
    let weight = (weight(state.fill) + weight(state.stroke)).max(1);
    weight * device_pixels(canvas, bounds)
}

/// The number of pixels a layer opened on `canvas` covers: the clip.
fn layer_pixels(canvas: &Canvas<'_>) -> u64 {
    pixel_count(drawable_rect(canvas))
}

/// What [`layer_content_bounds`] knows about the extent of an element.
#[derive(Clone, Copy)]
enum LayerBounds {
    /// Everything the element draws lies inside this rectangle.
    Rect(Rect),
    /// The element draws nothing.
    Empty,
    /// No cheap, reliable bound: the layer is sized to the clip.
    Unknown,
}

/// Conservative bounds of everything `node` draws, in the coordinate system
/// its content is drawn in (after the element's own transform and viewport
/// mapping), for sizing its opacity and mask layers.
///
/// A nested viewport (a nested `<svg>`, or a `<symbol>` or `<svg>`
/// instantiated by `<use>`) is bounded by its viewport rectangle, a
/// filtered element by its filter region, and text by a band a few ems
/// high along its line (see [`text_layer_bounds`]).
///
/// [`LayerBounds::Unknown`] when the bounds cannot be computed cheaply and
/// reliably: the subtree holds a viewport that does not clip its content
/// (`overflow="visible"`), an image with an automatic size, non-finite
/// geometry, or more than [`MAX_LAYER_BOUNDS_NODES`] elements (counting
/// those `<use>` instantiates).
///
/// Every shape is outset by 2.5× the stroke width in effect for it (half
/// the width times the default miter limit of 4, plus slack), whether or
/// not it is actually stroked.
///
/// The bounds are also [`LayerBounds::Unknown`] when `device` (the
/// canvas's matrix) does not map them to a finite rectangle.
fn layer_content_bounds(
    node: &SvgNode,
    state: &PresentationState,
    ctx: &RenderContext<'_>,
    device: &Matrix,
) -> LayerBounds {
    let mut w = LayerBoundsWalk {
        ctx,
        viewport: state.viewport,
        count: 0,
        uses: Vec::new(),
    };
    match layer_bounds_walk(node, state.stroke_width, true, &mut w) {
        Ok(Some(bounds)) if !is_finite_rect(&device.map_rect(&bounds)) => LayerBounds::Unknown,
        Ok(Some(bounds)) => LayerBounds::Rect(bounds),
        Ok(None) => LayerBounds::Empty,
        Err(()) => LayerBounds::Unknown,
    }
}

/// What [`layer_bounds_walk`] needs besides the node: the render context (for
/// `<use>` references), the size of the viewport the walk is in, the
/// elements visited so far and the `<use>` targets being walked.
struct LayerBoundsWalk<'c, 'a> {
    ctx: &'c RenderContext<'a>,
    viewport: (Scalar, Scalar),
    count: usize,
    uses: Vec<*const SvgNode>,
}

/// The bounds [`layer_content_bounds`] walks for; `Err` if the subtree's
/// bounds are not known.
fn layer_bounds_walk(
    node: &SvgNode,
    inherited_stroke: Scalar,
    top: bool,
    w: &mut LayerBoundsWalk<'_, '_>,
) -> Result<Option<Rect>, ()> {
    w.count += 1;
    if w.count > MAX_LAYER_BOUNDS_NODES || !w.ctx.charge_node(node) {
        return Err(());
    }
    if !node.visible {
        return Ok(None);
    }
    let stroke = node.stroke_width.unwrap_or(inherited_stroke);
    if !stroke.is_finite() {
        return Err(());
    }
    let local = match &node.kind {
        // A nested viewport below the top element (whose viewport the
        // caller has entered): everything in it, filters included, is
        // clipped to its viewport.
        SvgNodeKind::Svg if !top => clipped_viewport(viewport_rect(node, None, w.viewport, true))?,
        // A <symbol> only renders through <use>, which bounds it below.
        SvgNodeKind::Unknown(tag) if tag == "symbol" && !top => None,
        // A filter draws outside its element's geometry, but not outside
        // its filter region.
        _ if has_filter_reference(node) => match resolve_filter(node, w.ctx, w.viewport) {
            Ok(Some((_, _, region))) => Some(region),
            // No filter applies: the element is drawn unfiltered.
            Ok(None) => layer_content_local(node, stroke, w)?,
            // The element is not drawn.
            Err(()) => None,
        },
        _ => layer_content_local(node, stroke, w)?,
    };
    let bounds = if top {
        local
    } else {
        local.map(|r| node.transform.map_rect(&r))
    };
    if bounds.as_ref().is_some_and(|r| !is_finite_rect(r)) {
        return Err(());
    }
    Ok(bounds)
}

/// Whether all four edges of `r` are finite.
const fn is_finite_rect(r: &Rect) -> bool {
    r.left.is_finite() && r.top.is_finite() && r.right.is_finite() && r.bottom.is_finite()
}

/// Whether `node` names a filter (which may or may not apply).
fn has_filter_reference(node: &SvgNode) -> bool {
    node.attributes
        .get("filter")
        .is_some_and(|f| extract_url_id(f).is_some())
}

/// The bounds of a viewport's content: its rectangle when it clips (`None`
/// when it is not rendered at all); `Err` when it does not clip.
const fn clipped_viewport(viewport: Option<Viewport>) -> Result<Option<Rect>, ()> {
    match viewport {
        None => Ok(None),
        Some(viewport) if viewport.clips => Ok(Some(viewport.rect)),
        Some(_) => Err(()),
    }
}

/// The bounds of what `node` itself draws (its geometry or its children's),
/// in its user space; see [`layer_bounds_walk`].
fn layer_content_local(
    node: &SvgNode,
    stroke: Scalar,
    w: &mut LayerBoundsWalk<'_, '_>,
) -> Result<Option<Rect>, ()> {
    let children = |w: &mut LayerBoundsWalk<'_, '_>| {
        let mut all = None;
        for child in &node.children {
            all = union_bounds(all, layer_bounds_walk(child, stroke, false, w)?);
        }
        Ok(all)
    };
    Ok(match &node.kind {
        // Only the top element gets here as a viewport (or a <symbol>):
        // the caller has entered its viewport.
        SvgNodeKind::Group | SvgNodeKind::Svg => children(w)?,
        SvgNodeKind::Unknown(tag) => {
            if NON_RENDERED_ELEMENTS.contains(&tag.as_str()) {
                None
            } else {
                children(w)?
            }
        }
        SvgNodeKind::Defs
        | SvgNodeKind::ClipPath(_)
        | SvgNodeKind::LinearGradient(_)
        | SvgNodeKind::RadialGradient(_) => None,
        SvgNodeKind::Image(img) => {
            if !(is_positive(img.width) && is_positive(img.height)) {
                return Err(());
            }
            Some(Rect::from_xywh(img.x, img.y, img.width, img.height))
        }
        SvgNodeKind::Text(text) => text_layer_bounds(text, stroke)?,
        SvgNodeKind::Rect(_)
        | SvgNodeKind::Circle(_)
        | SvgNodeKind::Ellipse(_)
        | SvgNodeKind::Line(_)
        | SvgNodeKind::Polyline(_)
        | SvgNodeKind::Polygon(_)
        | SvgNodeKind::Path(_) => shape_path(node).map(|path| {
            let b = path.bounds();
            let outset = stroke.abs() * 2.5;
            Rect::new(
                b.left - outset,
                b.top - outset,
                b.right + outset,
                b.bottom + outset,
            )
        }),
        SvgNodeKind::Use(href) => {
            let Some(referenced) = w.ctx.lookup(href) else {
                return Ok(None);
            };
            let is_svg = matches!(referenced.kind, SvgNodeKind::Svg);
            if is_svg || is_unknown(referenced, "symbol") {
                // An instantiated viewport: its rectangle, under the
                // referenced element's own transform.
                if !referenced.visible {
                    return Ok(None);
                }
                return Ok(clipped_viewport(viewport_rect(
                    referenced,
                    Some(node),
                    w.viewport,
                    is_svg,
                ))?
                .map(|r| referenced.transform.map_rect(&r)));
            }
            // The referenced element, under its own transform (`walk`
            // maps it).
            let key = std::ptr::from_ref(referenced);
            if w.uses.contains(&key) {
                return Err(());
            }
            w.uses.push(key);
            let bounds = layer_bounds_walk(referenced, stroke, false, w);
            w.uses.pop();
            bounds?
        }
    })
}

/// How far, in ems, the glyphs of a line of text may reach above or below
/// its baseline (before stacked combining marks).
const TEXT_LAYER_EMS: Scalar = 4.0;

/// How far, in ems, one glyph may move the pen and reach beyond it, for
/// bounding a line of text along its baseline: a font's advances,
/// positioning offsets and outline coordinates are 16-bit font units and
/// its units per em at least 16 (`ttf-parser` rejects fewer), so an
/// advance is under 4096 ems and an offset or outline extent under 2048;
/// the rest is slack for synthetic bold and variation deltas.
const TEXT_LAYER_GLYPH_EMS: Scalar = 16_384.0;

/// The fewest glyphs a line of text is assumed to shape to: the shaper
/// (`rustybuzz`, like `HarfBuzz`) lets a buffer grow to 64 glyphs per
/// character, and never to fewer than 16 384.
const TEXT_LAYER_MIN_GLYPHS: usize = 16_384;

/// Glyphs per character the shaper lets a buffer grow to.
const TEXT_LAYER_GLYPHS_PER_CHAR: usize = 64;

/// Bounds of what a `<text>` element can draw, for sizing layers: a band
/// along its baseline [`TEXT_LAYER_EMS`] ems up and down — one more em per
/// combining mark, which may stack — plus the stroke slack of shapes,
/// reaching along the baseline as far as any shaping of the line could
/// carry its glyphs either side of its position (whatever its
/// `text-anchor`): its advance is not known without shaping it, so in
/// practice the layer is as wide as the clip. `None` when it draws
/// nothing; `Err` for a non-finite position or size, or a reach that is
/// not finite.
fn text_layer_bounds(text: &SvgText, stroke: Scalar) -> Result<Option<Rect>, ()> {
    if text.content.is_empty() || !is_positive(text.font_size) {
        return Ok(None);
    }
    if !(text.font_size.is_finite() && text.x.is_finite() && text.y.is_finite()) {
        return Err(());
    }
    #[allow(
        clippy::cast_precision_loss,
        reason = "a count of characters; precision loss only makes the band larger or equal"
    )]
    let marks = text
        .content
        .chars()
        .filter(|&c| is_combining_mark(c))
        .count() as Scalar;
    let slack = stroke.abs() * 2.5;
    let reach = text.font_size.mul_add(TEXT_LAYER_EMS + marks, slack);
    // Bytes bound characters (and the unshaped fallback's glyphs).
    let glyphs = text
        .content
        .len()
        .saturating_mul(TEXT_LAYER_GLYPHS_PER_CHAR)
        .max(TEXT_LAYER_MIN_GLYPHS);
    #[allow(
        clippy::cast_precision_loss,
        reason = "rounding a glyph count by 2^-24 is covered many times over by the per-glyph slack"
    )]
    let along = (text.font_size * TEXT_LAYER_GLYPH_EMS).mul_add(glyphs as Scalar, slack);
    let bounds = Rect::new(
        text.x - along,
        text.y - reach,
        text.x + along,
        text.y + reach,
    );
    if !(bounds.width().is_finite() && bounds.height().is_finite()) {
        return Err(());
    }
    Ok(Some(bounds))
}

/// Whether `c` is in one of the Unicode blocks of combining diacritical
/// marks, which a shaper may stack above or below a base character.
const fn is_combining_mark(c: char) -> bool {
    matches!(
        c,
        '\u{0300}'..='\u{036F}'
            | '\u{1AB0}'..='\u{1AFF}'
            | '\u{1DC0}'..='\u{1DFF}'
            | '\u{20D0}'..='\u{20FF}'
            | '\u{FE20}'..='\u{FE2F}'
    )
}

/// The union of two optional rectangles (`None` is no extent; a rectangle
/// with zero width or height, such as a line's, still counts).
fn union_bounds(a: Option<Rect>, b: Option<Rect>) -> Option<Rect> {
    match (a, b) {
        (Some(a), Some(b)) => Some(Rect::new(
            a.left.min(b.left),
            a.top.min(b.top),
            a.right.max(b.right),
            a.bottom.max(b.bottom),
        )),
        (a, b) => a.or(b),
    }
}

/// The object bounding box of `node` (`getBBox()`, Skia's
/// `objectBoundingBox`): the bounds of its geometry in its own user space —
/// after its descendants' transforms, not its own — including what its
/// `<use>` elements instantiate. Used for `objectBoundingBox` units of
/// masks, clip paths and filters on any element, groups included.
///
/// `Rect::EMPTY` when the element has no geometry. A nested viewport's
/// `viewBox` mapping is not applied (its content is measured as if mapped
/// 1:1), and text is measured by its approximate extent. Each element
/// visited is charged to the node budget; `<use>` references are followed
/// at most [`MAX_USE_DEPTH`] deep and never into themselves.
fn object_bounds(node: &SvgNode, ctx: &RenderContext<'_>) -> Rect {
    fn walk(
        node: &SvgNode,
        ctx: &RenderContext<'_>,
        depth: usize,
        uses: &mut Vec<*const SvgNode>,
        via_use: bool,
    ) -> Option<Rect> {
        if !node.visible || depth > MAX_RENDER_DEPTH || !ctx.spend() || !ctx.charge_node(node) {
            return None;
        }
        let children = |uses: &mut Vec<*const SvgNode>| {
            let mut all = None;
            for child in &node.children {
                let child_bounds =
                    walk(child, ctx, depth + 1, uses, false).map(|r| child.transform.map_rect(&r));
                all = union_bounds(all, child_bounds);
            }
            all
        };
        match &node.kind {
            SvgNodeKind::Group | SvgNodeKind::Svg => children(uses),
            // A `<symbol>` only renders through `<use>`.
            SvgNodeKind::Unknown(tag) => {
                if NON_RENDERED_ELEMENTS.contains(&tag.as_str()) || (tag == "symbol" && !via_use) {
                    None
                } else {
                    children(uses)
                }
            }
            SvgNodeKind::Defs
            | SvgNodeKind::ClipPath(_)
            | SvgNodeKind::LinearGradient(_)
            | SvgNodeKind::RadialGradient(_) => None,
            SvgNodeKind::Use(href) => {
                let referenced = ctx.lookup(href)?;
                let key = std::ptr::from_ref(referenced);
                if uses.len() >= MAX_USE_DEPTH as usize || uses.contains(&key) {
                    return None;
                }
                uses.push(key);
                let bounds = walk(referenced, ctx, depth + 1, uses, true);
                uses.pop();
                bounds.map(|r| referenced.transform.map_rect(&r))
            }
            SvgNodeKind::Image(img) => Some(Rect::from_xywh(img.x, img.y, img.width, img.height)),
            SvgNodeKind::Rect(_)
            | SvgNodeKind::Circle(_)
            | SvgNodeKind::Ellipse(_)
            | SvgNodeKind::Line(_)
            | SvgNodeKind::Polyline(_)
            | SvgNodeKind::Polygon(_)
            | SvgNodeKind::Path(_)
            | SvgNodeKind::Text(_) => Some(node.bounds()),
        }
        .filter(|r| {
            r.left.is_finite() && r.top.is_finite() && r.right.is_finite() && r.bottom.is_finite()
        })
    }
    walk(node, ctx, 0, &mut Vec::new(), false).unwrap_or(Rect::EMPTY)
}

/// Draw a graphics element (shape, path, text or image). Kept out of line
/// so its paints do not enlarge the recursive [`render_node_inner`] frame.
#[inline(never)]
#[allow(
    clippy::too_many_lines,
    reason = "one match arm per SVG element kind; splitting would scatter closely related rendering logic and harm readability"
)]
fn draw_leaf(
    node: &SvgNode,
    canvas: &mut Canvas<'_>,
    ctx: &RenderContext<'_>,
    state: &PresentationState,
    deferred: Scalar,
    opacity: Scalar,
    depth: usize,
) {
    if let SvgNodeKind::Image(img) = &node.kind {
        render_image(node, img, canvas, ctx, state, opacity);
        return;
    }

    // Inside a `<use>` instantiation the same geometry can be drawn any
    // number of times, so it is charged by size.
    let pieces = match &node.kind {
        SvgNodeKind::Path(path) => path.point_count(),
        SvgNodeKind::Polyline(points) | SvgNodeKind::Polygon(points) => points.len(),
        SvgNodeKind::Text(text) => text.content.len().saturating_mul(USE_UNITS_PER_CHAR),
        _ => 0,
    };
    if !ctx.spend_instanced(u32::try_from(pieces).unwrap_or(u32::MAX)) {
        return;
    }

    let has_fill = !matches!(state.fill, SvgPaint::None);
    let has_stroke = !matches!(state.stroke, SvgPaint::None);

    // The bounding box serves objectBoundingBox paint servers, the dash
    // pattern's sanity check and the pixel work charged for the element.
    let bounds = node.bounds();
    let pixels = shape_pixels(canvas, state, bounds);
    // Text is charged its draw cost per glyph, where the outlines are known.
    if matches!(node.kind, SvgNodeKind::Text(_)) && !ctx.spend_pixels(pixels) {
        return;
    }

    let env = PaintEnv {
        state,
        ctx,
        node_bounds: bounds,
        ctm: *canvas.total_matrix(),
        depth,
    };
    let fill_paint = if has_fill {
        build_paint(state.fill, Style::Fill, state.fill_opacity, deferred, &env)
    } else {
        None
    };

    // The draw cost of the dashes the stroke produces, if dashed (text is
    // dashed glyph by glyph, and charged per glyph).
    let mut dash_cost = 0;
    let mut text_dash = None;
    let stroke_paint = if has_stroke {
        build_paint(
            state.stroke,
            Style::Stroke,
            state.stroke_opacity,
            deferred,
            &env,
        )
        .map(|mut paint| {
            paint.set_stroke_width(state.stroke_width);
            paint.set_stroke_cap(state.stroke_cap);
            paint.set_stroke_join(state.stroke_join);
            if let Some(dash) = build_dash_effect(state, ctx) {
                if matches!(node.kind, SvgNodeKind::Text(_)) {
                    paint.set_path_effect(Some(Arc::clone(&dash.effect)));
                    text_dash = Some(dash);
                } else {
                    let length = shape_path(node).map_or(0.0, |path| outline_length(&path));
                    if let Some(dashes) = dash.count(length) {
                        paint.set_path_effect(Some(dash.effect));
                        dash_cost = dashes.saturating_mul(DASH_COST);
                    } else {
                        // Too many (or not a number): Skia gives up dashing.
                        ctx.cut_short.set(true);
                    }
                }
            }
            paint
        })
    } else {
        None
    };

    // Every draw is charged by the rasterization work it causes (text is
    // charged per glyph, where the outlines are known).
    if !matches!(node.kind, SvgNodeKind::Text(_)) {
        let cost = with_shape_path(node, |path| {
            let fill = fill_paint
                .as_ref()
                .map_or(0, |paint| fill_cost(path, paint, canvas));
            let stroke = stroke_paint
                .as_ref()
                .map_or(0, |paint| stroke_cost(path, paint, canvas));
            fill.saturating_add(stroke).saturating_add(dash_cost)
        });
        if !ctx.charge(Work {
            cost: cost.unwrap_or(0),
            pixels,
        }) {
            return;
        }
    }

    // The native rect/oval/circle/line draw calls do not run path effects,
    // so a dashed stroke is always drawn as a path.
    let dashed = stroke_paint
        .as_ref()
        .is_some_and(|p| p.path_effect().is_some());
    let stroke_as_path = |canvas: &mut Canvas<'_>, paint: &Paint| {
        if let Some(path) = shape_path(node) {
            canvas.draw_path(&path, paint);
        }
    };

    match &node.kind {
        SvgNodeKind::Rect(rect) => {
            if !(is_positive(rect.width) && is_positive(rect.height)) {
                return;
            }
            let r = Rect::from_xywh(rect.x, rect.y, rect.width, rect.height);
            let (rx, ry) = rect_radii(rect);
            let draw = |canvas: &mut Canvas<'_>, paint: &Paint| {
                if rx > 0.0 {
                    canvas.draw_round_rect(&r, rx, ry, paint);
                } else {
                    canvas.draw_rect(&r, paint);
                }
            };
            if let Some(paint) = &fill_paint {
                draw(canvas, paint);
            }
            if let Some(paint) = &stroke_paint {
                if dashed {
                    stroke_as_path(canvas, paint);
                } else {
                    draw(canvas, paint);
                }
            }
        }
        SvgNodeKind::Circle(circle) => {
            if !is_positive(circle.r) {
                return;
            }
            let center = Point::new(circle.cx, circle.cy);
            if let Some(paint) = &fill_paint {
                canvas.draw_circle(center, circle.r, paint);
            }
            if let Some(paint) = &stroke_paint {
                if dashed {
                    stroke_as_path(canvas, paint);
                } else {
                    canvas.draw_circle(center, circle.r, paint);
                }
            }
        }
        SvgNodeKind::Ellipse(ellipse) => {
            if !(is_positive(ellipse.rx) && is_positive(ellipse.ry)) {
                return;
            }
            let oval = Rect::from_xywh(
                ellipse.cx - ellipse.rx,
                ellipse.cy - ellipse.ry,
                ellipse.rx * 2.0,
                ellipse.ry * 2.0,
            );
            if let Some(paint) = &fill_paint {
                canvas.draw_oval(&oval, paint);
            }
            if let Some(paint) = &stroke_paint {
                if dashed {
                    stroke_as_path(canvas, paint);
                } else {
                    canvas.draw_oval(&oval, paint);
                }
            }
        }
        SvgNodeKind::Line(line) => {
            if let Some(paint) = &stroke_paint {
                if dashed {
                    stroke_as_path(canvas, paint);
                } else {
                    canvas.draw_line(
                        Point::new(line.x1, line.y1),
                        Point::new(line.x2, line.y2),
                        paint,
                    );
                }
            }
        }
        SvgNodeKind::Polyline(points) => {
            // A polyline is an open path: per SVG it is *filled* (with the
            // contour implicitly closed) and *stroked* (left open).
            if points.len() >= 2 {
                if let Some(paint) = &fill_paint {
                    let mut b = PathBuilder::new();
                    b.add_polygon(points, true);
                    let mut path = b.build();
                    path.set_fill_type(state.fill_rule);
                    canvas.draw_path(&path, paint);
                }
                if let Some(paint) = &stroke_paint {
                    stroke_as_path(canvas, paint);
                }
            }
        }
        SvgNodeKind::Polygon(_) => {
            if let Some(mut path) = shape_path(node) {
                path.set_fill_type(state.fill_rule);
                if let Some(paint) = &fill_paint {
                    canvas.draw_path(&path, paint);
                }
                if let Some(paint) = &stroke_paint {
                    canvas.draw_path(&path, paint);
                }
            }
        }
        SvgNodeKind::Path(path) => {
            // Honour the resolved fill-rule for the fill pass.
            if let Some(paint) = &fill_paint {
                let mut filled = (**path).clone();
                filled.set_fill_type(state.fill_rule);
                canvas.draw_path(&filled, paint);
            }
            if let Some(paint) = &stroke_paint {
                canvas.draw_path(path, paint);
            }
        }
        SvgNodeKind::Text(text) => {
            let italic = node
                .attributes
                .get("font-style")
                .is_some_and(|v| matches!(v.trim(), "italic" | "oblique"));
            render_text(
                text,
                italic,
                canvas,
                ctx,
                fill_paint.as_ref(),
                stroke_paint.as_ref(),
                text_dash.as_ref(),
            );
        }
        _ => {}
    }
}

/// A stroke's dash pattern (see [`build_dash_effect`]).
struct StrokeDash {
    /// The dash path effect.
    effect: PathEffectRef,
    /// Dashes the pattern produces per unit of outline length.
    per_length: Scalar,
}

impl StrokeDash {
    /// How many dashes the pattern produces along an outline `length` long,
    /// or `None` — the outline is then stroked solid, and the render reports
    /// it — when that is more than [`MAX_DASH_COUNT`] (`SkDashPath`'s
    /// `kMaxDashCount`) or not a number.
    fn count(&self, length: Scalar) -> Option<u64> {
        let dashes = (length * self.per_length).ceil();
        #[allow(clippy::cast_precision_loss, reason = "MAX_DASH_COUNT is exact in f32")]
        let max_dashes = MAX_DASH_COUNT as Scalar;
        if dashes.is_nan() || dashes > max_dashes {
            return None;
        }
        #[allow(
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            reason = "at most MAX_DASH_COUNT; a negative or zero count saturates to 0"
        )]
        let dashes = dashes.max(0.0) as u64;
        Some(dashes)
    }
}

/// Build the dash pattern of the resolved presentation state, or `None` —
/// the stroke is then drawn solid — when dashing is disabled or invalid.
/// The pattern's entries are charged: the pattern may be inherited and is
/// read for every stroke.
///
/// Each outline the pattern dashes is charged [`DASH_COST`] per dash, and
/// one that would produce more than [`MAX_DASH_COUNT`] dashes is stroked
/// solid (see [`StrokeDash::count`]): a shape's outline by [`draw_leaf`], a
/// glyph's by [`render_text`] (like Skia, which dashes text glyph by glyph).
fn build_dash_effect(state: &PresentationState, ctx: &RenderContext<'_>) -> Option<StrokeDash> {
    let intervals = state.dash_array.as_ref()?;
    if !ctx.spend_draw(u64::try_from(intervals.len()).unwrap_or(u64::MAX)) {
        return None;
    }
    let period: Scalar = intervals.iter().sum();
    if !period.is_finite() || !state.dash_offset.is_finite() {
        return None;
    }

    // Half the entries are gaps; an odd-length list repeats itself, which
    // doubles both the period and the dashes in it.
    let per_length = count_to_scalar(intervals.len()) / 2.0 / period;

    // SVG repeats an odd stroke-dasharray to make it even (as SkSVG does
    // before SkDashPathEffect::Make, which rejects odd counts).
    let mut intervals = intervals.to_vec();
    if intervals.len() % 2 == 1 {
        intervals.extend_from_within(..);
    }
    let dash = DashEffect::new(intervals, state.dash_offset)?;
    Some(StrokeDash {
        effect: Arc::new(dash) as PathEffectRef,
        per_length,
    })
}

/// A small count as a [`Scalar`] (saturating far beyond anything exact).
fn count_to_scalar(count: usize) -> Scalar {
    Scalar::from(u16::try_from(count).unwrap_or(u16::MAX))
}

/// Length of a path's control polygon: an upper bound on the length of the
/// outline itself (a curve is never longer than its control polygon).
fn outline_length(path: &Path) -> Scalar {
    let dist = |from: Point, to: Point| (to.x - from.x).hypot(to.y - from.y);
    let mut length: Scalar = 0.0;
    let mut current = Point::new(0.0, 0.0);
    let mut start = current;
    for element in path {
        match element {
            PathElement::Move(p) => {
                current = p;
                start = p;
            }
            PathElement::Line(p) => {
                length += dist(current, p);
                current = p;
            }
            PathElement::Quad(c, p) | PathElement::Conic(c, p, _) => {
                length += dist(current, c) + dist(c, p);
                current = p;
            }
            PathElement::Cubic(c1, c2, p) => {
                length += dist(current, c1) + dist(c1, c2) + dist(c2, p);
                current = p;
            }
            PathElement::Close => {
                length += dist(current, start);
                current = start;
            }
        }
    }
    length
}

/// Extract the id from an `url(#id)` reference; returns None if `s` is
/// anything else (including a bare id without the `url()` wrapper — those
/// are handled by the caller when appropriate).
#[allow(
    clippy::option_if_let_else,
    reason = "three-way url()/#id/none dispatch reads more clearly as if/else-if than nested map_or_else calls"
)]
fn extract_url_id(s: &str) -> Option<&str> {
    let s = s.trim();
    if let Some(stripped) = s.strip_prefix("url(") {
        let inner = stripped.trim_end_matches(')');
        let inner = inner.trim_matches(|c| c == '"' || c == '\'');
        Some(inner.trim_start_matches('#'))
    } else if let Some(stripped) = s.strip_prefix('#') {
        Some(stripped)
    } else {
        None
    }
}

/// Build a combined Path representing the geometry inside a `<clipPath>`
/// element. Walks the children and unions their geometry, honouring each
/// child's `transform` (and any nested group transforms) and following
/// `<use>` references, so the clip region matches how the shapes would
/// render (`SkSVGClipPath`).
///
/// Geometry reached through `<use>` is charged to the node budget by its
/// size, and the whole clip path is limited to [`MAX_CLIP_PATH_POINTS`]
/// points: over the limit (or out of budget) the result is the empty path,
/// which clips everything.
fn build_clip_path(clip_node: &SvgNode, ctx: &RenderContext<'_>) -> Path {
    let mut builder = PathBuilder::new();
    let mut points = Some(0);
    for child in &clip_node.children {
        add_node_geometry(
            child,
            &mut builder,
            &Matrix::IDENTITY,
            ctx,
            0,
            0,
            &mut points,
        );
    }
    if points.is_none() {
        return Path::new();
    }
    builder.build()
}

/// Accumulate `node`'s geometry into `builder`, transformed by `parent`
/// (the composed ancestor transform) pre-concatenated with the node's own
/// transform. `depth` bounds the recursion and `use_depth` the `<use>`
/// indirection (which also terminates reference cycles); every visit is
/// charged to the render budget.
fn add_node_geometry(
    node: &SvgNode,
    builder: &mut PathBuilder,
    parent: &Matrix,
    ctx: &RenderContext<'_>,
    depth: usize,
    use_depth: usize,
    points: &mut Option<usize>,
) {
    // `points` is the size of the clip path so far; `None` once it is over
    // the limit (nothing more is added then).
    let Some(so_far) = *points else {
        return;
    };
    if !node.visible || depth > MAX_RENDER_DEPTH {
        return;
    }
    if !ctx.spend() || !ctx.charge_node(node) {
        *points = None;
        return;
    }
    let m = parent.concat(&node.transform);

    let added = with_shape_path(node, |path| {
        let total = so_far.saturating_add(path.point_count());
        // A shape instantiated through `<use>` is charged by its size:
        // references repeat it without growing the document.
        if total > MAX_CLIP_PATH_POINTS || (use_depth > 0 && !ctx.spend_units(path.point_count())) {
            return None;
        }
        builder.add_path(&path.transformed(&m));
        Some(total)
    });
    match added {
        Some(total @ Some(_)) => {
            *points = total;
            return;
        }
        // Over the limit: the clip path is abandoned.
        Some(None) => {
            *points = None;
            return;
        }
        // Not a shape.
        None => {}
    }

    if let SvgNodeKind::Use(href) = &node.kind {
        if use_depth < MAX_CLIP_USE_DEPTH
            && let Some(referenced) = ctx.lookup(href)
        {
            add_node_geometry(
                referenced,
                builder,
                &m,
                ctx,
                depth + 1,
                use_depth + 1,
                points,
            );
        }
        return;
    }

    // Recurse so groups inside clipPath contribute their geometry under the
    // accumulated transform.
    for child in &node.children {
        add_node_geometry(child, builder, &m, ctx, depth + 1, use_depth, points);
    }
}

/// Render a `<text>` element: shape its content with the font the render
/// options provide for it and fill/stroke the glyph outlines.
///
/// Draws nothing when no typeface is available (see [`SvgRenderOptions`]).
/// The content is shaped as a single run (kerning, ligatures and the
/// script's shaping rules apply); if the shaper declines it, each character
/// is placed by its own advance.
///
/// Shaping is charged [`SHAPE_CHAR_COST`] per character every time, and
/// each glyph [`GLYPH_COST`] plus the cost of drawing its outline — with
/// the dashes `dash` cuts it into, if the stroke is dashed (`stroke_paint`
/// then carries the dash effect). A glyph whose outline would produce more
/// than [`MAX_DASH_COUNT`] dashes is stroked solid, and the render reports
/// it.
fn render_text(
    text: &SvgText,
    italic: bool,
    canvas: &mut Canvas<'_>,
    ctx: &RenderContext<'_>,
    fill_paint: Option<&Paint>,
    stroke_paint: Option<&Paint>,
    dash: Option<&StrokeDash>,
) {
    if text.content.is_empty() {
        return;
    }
    let Some(typeface) = ctx.options.typeface_for(text, italic) else {
        return;
    };
    // A zero or negative `font-size` disables rendering of the element.
    if !is_positive(text.font_size) {
        return;
    }
    let font = Font::new(typeface, text.font_size);
    let chars = u64::try_from(text.content.chars().count()).unwrap_or(u64::MAX);
    if !ctx.spend_draw(chars.saturating_mul(SHAPE_CHAR_COST)) {
        return;
    }

    // (font, glyph, x, y) relative to the start of the line, y down.
    let mut glyphs: Vec<(Font, u16, Scalar, Scalar)> = Vec::new();
    let mut pen_x: Scalar = 0.0;
    let mut pen_y: Scalar = 0.0;
    if let Some(runs) = Shaper::new().shape_auto(&text.content, &font) {
        for run in runs {
            for glyph in &run.glyphs {
                glyphs.push((
                    run.font.clone(),
                    glyph.glyph_id.0,
                    pen_x + glyph.x_offset,
                    pen_y + glyph.y_offset,
                ));
                pen_x += glyph.x_advance;
                pen_y += glyph.y_advance;
            }
        }
    } else {
        for ch in text.content.chars() {
            let glyph = font.char_to_glyph(ch);
            glyphs.push((font.clone(), glyph, pen_x, 0.0));
            pen_x += font.glyph_advance(glyph);
        }
    }
    if !pen_x.is_finite() {
        return;
    }

    let anchor_offset = match text.text_anchor {
        TextAnchor::Start => 0.0,
        TextAnchor::Middle => -pen_x / 2.0,
        TextAnchor::End => -pen_x,
    };
    let origin_x = text.x + anchor_offset;

    // The stroke of a glyph with too many dashes: solid, made on first use.
    let mut solid_stroke: Option<Paint> = None;
    for (glyph_font, glyph, x, y) in glyphs {
        if !ctx.spend_draw(GLYPH_COST) {
            return;
        }
        let Some(glyph_path) = glyph_font.glyph_path(glyph) else {
            continue;
        };
        let placed = glyph_path.transformed(&Matrix::translate(origin_x + x, text.y + y));
        let mut stroke = stroke_paint;
        let mut dash_cost = 0;
        if let (Some(paint), Some(dash)) = (stroke_paint, dash) {
            if let Some(dashes) = dash.count(outline_length(&placed)) {
                dash_cost = dashes.saturating_mul(DASH_COST);
            } else {
                // Too many (or not a number): Skia gives up dashing.
                ctx.cut_short.set(true);
                stroke = Some(solid_stroke.get_or_insert_with(|| {
                    let mut solid = paint.clone();
                    solid.set_path_effect(None);
                    solid
                }));
            }
        }
        let cost = fill_paint
            .map_or(0, |paint| fill_cost(&placed, paint, canvas))
            .saturating_add(stroke.map_or(0, |paint| stroke_cost(&placed, paint, canvas)))
            .saturating_add(dash_cost);
        if !ctx.spend_draw(cost) {
            return;
        }
        if let Some(paint) = fill_paint {
            canvas.draw_path(&placed, paint);
        }
        if let Some(paint) = stroke {
            canvas.draw_path(&placed, paint);
        }
    }
}

/// Render an `<image>` element. Supports `data:` URIs; falls back silently
/// for other schemes since network fetching is out of scope for this
/// crate.
///
/// The picture is fitted into the element's rectangle according to its
/// `preserveAspectRatio` (default `xMidYMid meet`): scaled uniformly and
/// aligned, clipped to the rectangle for `slice`, or stretched for `none`.
/// With one of `width`/`height` missing (or non-positive) the other one
/// follows from the picture's aspect ratio; with both missing the picture
/// has its own size.
fn render_image(
    node: &SvgNode,
    img: &SvgImage,
    canvas: &mut Canvas<'_>,
    ctx: &RenderContext<'_>,
    state: &PresentationState,
    opacity: Scalar,
) {
    let Some(image) = ctx.image_for(node, img) else {
        return;
    };

    #[allow(
        clippy::cast_precision_loss,
        reason = "decoded image dimensions are pixel counts far below 2^24; exact in f32"
    )]
    let (natural_w, natural_h) = (image.width() as Scalar, image.height() as Scalar);
    // A missing dimension follows from the other one and the picture's
    // aspect ratio; with neither, the picture has its own size.
    let (target_w, target_h) = match (img.width > 0.0, img.height > 0.0) {
        (true, true) => (img.width, img.height),
        (true, false) => (img.width, img.width * natural_h / natural_w),
        (false, true) => (img.height * natural_w / natural_h, img.height),
        (false, false) => (natural_w, natural_h),
    };
    let viewport = Rect::from_xywh(img.x, img.y, target_w, target_h);
    if !(is_positive(target_w) && is_positive(target_h) && img.x.is_finite() && img.y.is_finite()) {
        return;
    }

    // Drawing is charged by covered device area when a `<use>` can repeat it.
    if ctx.use_nesting.get() > 0 {
        let covered = canvas
            .total_matrix()
            .map_rect(&viewport)
            .intersect(&canvas.clip_bounds())
            .map_or(0.0, |r| r.width() * r.height());
        let units = (covered / USE_PIXELS_PER_UNIT).clamp(0.0, 4_000_000_000.0);
        #[allow(
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            reason = "clamped to a non-negative range below u32::MAX just above"
        )]
        if !units.is_finite() || !ctx.spend_instanced(units as u32) {
            return;
        }
    }

    // Every image draw is charged by the device area it covers.
    let covered = covered_area(
        Some(canvas.total_matrix().map_rect(&viewport)),
        &canvas.clip_bounds(),
        0.0,
    );
    if !ctx.charge(Work {
        cost: DRAW_BASE_COST.saturating_add(cost_units(covered * IMAGE_PIXEL_COST)),
        pixels: shape_pixels(canvas, state, node.bounds())
            .saturating_add(device_pixels(canvas, viewport)),
    }) {
        return;
    }

    let par = node
        .attributes
        .get("preserveAspectRatio")
        .map_or_default(|v| parse_preserve_aspect_ratio(v));
    let natural = Rect::from_xywh(0.0, 0.0, natural_w, natural_h);
    let dst = compute_viewbox_matrix(&natural, &viewport, par).map_rect(&natural);

    let mut paint = Paint::new();
    paint.set_alpha(opacity);
    let slices = par.align.is_some() && par.meet_or_slice == MeetOrSlice::Slice;
    if slices {
        let mask = ctx.mask_pixels.get();
        canvas.save();
        if clip_to_rect(&viewport, canvas, ctx) {
            canvas.draw_image_rect(&image, None, &dst, Some(&paint));
        }
        canvas.restore();
        ctx.mask_pixels.set(mask);
    } else {
        canvas.draw_image_rect(&image, None, &dst, Some(&paint));
    }
}

/// Decode a `data:` URI into raw bytes. Returns None for non-data-URI
/// hrefs or malformed input.
fn decode_image_href(href: &str) -> Option<Vec<u8>> {
    let rest = href.strip_prefix("data:")?;
    // mime/params,payload
    let (meta, payload) = rest.split_once(',')?;
    let is_base64 = meta.contains(";base64");
    if is_base64 {
        decode_base64(payload.trim())
    } else {
        // URL-encoded text — fall back to raw bytes since SVG data URIs
        // typically use base64 for binary formats. Caller gets a decode
        // failure if the format doesn't match.
        Some(payload.as_bytes().to_vec())
    }
}

/// Decode a base64-encoded string (standard alphabet, ignores whitespace
/// and padding).
fn decode_base64(input: &str) -> Option<Vec<u8>> {
    // Filter ASCII whitespace directly on bytes — no UTF-8 round-trip needed
    // since base64 data is always ASCII.
    let cleaned: Vec<u8> = input.bytes().filter(|b| !b.is_ascii_whitespace()).collect();
    STANDARD.decode(&cleaned).ok()
}

/// Build a [`Paint`] for a resolved fill/stroke paint selector.
///
/// `opacity_prop` is the fill-opacity or stroke-opacity; `deferred` is the
/// element `opacity` folded in for leaf shapes. The final paint alpha is
/// `base_alpha * opacity_prop * deferred`, clamped — matching
/// `SkSVGRenderContext::commonPaint`'s three opacity components.
fn build_paint(
    svg_paint: &SvgPaint,
    style: Style,
    opacity_prop: Scalar,
    deferred: Scalar,
    env: &PaintEnv<'_, '_>,
) -> Option<Paint> {
    let PaintEnv {
        state,
        ctx,
        node_bounds,
        ..
    } = *env;
    let mut paint = Paint::new();
    paint.set_style(style);
    paint.set_anti_alias(true);

    let mut base_alpha: Scalar = 1.0;
    match svg_paint {
        SvgPaint::None => return None,
        SvgPaint::Color(color) => {
            paint.set_color32(*color);
            base_alpha = Scalar::from(color.alpha()) / 255.0;
        }
        SvgPaint::CurrentColor => {
            paint.set_color32(state.color);
            base_alpha = Scalar::from(state.color.alpha()) / 255.0;
        }
        SvgPaint::Url(url, fallback) => {
            // The reference (possibly inherited) is resolved for every
            // draw, and so is the paint server's template chain.
            if !ctx.spend_draw(u64::try_from(url.len()).unwrap_or(u64::MAX)) {
                return None;
            }
            let server = ctx.lookup(url);
            let href_key = match server.map(|r| &r.kind) {
                Some(SvgNodeKind::Unknown(_)) => "href",
                _ => GRADIENT_HREF_ATTR,
            };
            if server.is_some_and(|r| !ctx.charge_chain(r, href_key)) {
                return None;
            }
            // A pattern that cannot be drawn (an empty tile, a reference
            // cycle, nesting past MAX_RESOURCE_DEPTH, or no pixel work left
            // for its tile) paints nothing; it does not fall back.
            if let Some(pattern) = server.filter(|r| is_unknown(r, "pattern")) {
                if ctx.resource_depth.get() >= MAX_RESOURCE_DEPTH {
                    return None;
                }
                paint.set_shader(Some(build_pattern_shader(pattern, env)?));
                paint.set_alpha((opacity_prop * deferred).clamp(0.0, 1.0));
                return Some(paint);
            }
            // An objectBoundingBox gradient on geometry with a zero-width
            // or zero-height bounding box is not applied (SVG 1.1 §7.11):
            // only an explicit fallback color paints.
            if fallback.is_none() && server.is_some_and(|r| gradient_needs_bbox(r, node_bounds)) {
                return None;
            }
            // A gradient without any stop paints nothing, as if `none` had
            // been specified (SVG 1.1 §13.2.4) — unless the paint names a
            // fallback color, which is then used.
            let is_gradient = |r: &SvgNode| {
                matches!(
                    r.kind,
                    SvgNodeKind::LinearGradient(_) | SvgNodeKind::RadialGradient(_)
                )
            };
            if fallback.is_none()
                && server.is_some_and(|r| is_gradient(r) && gradient_stops(r, ctx).is_empty())
            {
                return None;
            }
            let gradient = match server {
                Some(r) => ctx.gradient_for(r, node_bounds).ok()?,
                None => None,
            };
            match gradient {
                Some(GradientPaint::Shader(shader)) => {
                    paint.set_shader(Some(shader));
                }
                Some(GradientPaint::Solid(color)) => {
                    // A degenerate gradient paints one stop's color.
                    base_alpha = color.a.clamp(0.0, 1.0);
                    paint.set_color(Color4f::new(color.r, color.g, color.b, 1.0));
                }
                None => {
                    // Unresolvable reference: use the grammar's fallback
                    // color if present, else Skia's fallback (black).
                    let fb = fallback.unwrap_or(Color::BLACK);
                    paint.set_color32(fb);
                    base_alpha = Scalar::from(fb.alpha()) / 255.0;
                }
            }
        }
    }

    paint.set_alpha((base_alpha * opacity_prop * deferred).clamp(0.0, 1.0));
    Some(paint)
}

/// What [`build_paint`] needs to know about the element being painted.
struct PaintEnv<'a, 'dom> {
    /// The element's resolved presentation state.
    state: &'a PresentationState<'dom>,
    /// The render context (definitions, fonts, budgets).
    ctx: &'a RenderContext<'dom>,
    /// The element's bounding box, for object-bounding-box units.
    node_bounds: Rect,
    /// The canvas matrix the element is drawn under.
    ctm: Matrix,
    /// The render walk's recursion depth at the element.
    depth: usize,
}

/// Build the tiling shader for a `<pattern>` filling an element
/// (`SkSVGPattern::onSetupPaint`): the pattern content is rendered once into
/// an offscreen tile at the resolution it will be drawn at (at most
/// [`MAX_PATTERN_TILE_DIMENSION`] pixels a side), and the tile repeats in
/// both directions. The tile's pixels are charged to the work budget first.
/// `None` when the tile is empty, does not fit the budget, or the pattern is
/// used inside its own content (a reference cycle).
fn build_pattern_shader<'dom>(
    pattern: &'dom SvgNode,
    env: &PaintEnv<'_, 'dom>,
) -> Option<ShaderRef> {
    let ctx = env.ctx;
    // The element whose children are the tile's content: the pattern's own,
    // or its nearest template's.
    let content = pattern_content(pattern, ctx);
    if ctx.is_active(pattern) || ctx.is_active(content) {
        return None;
    }
    let attr = |key: &str| pattern_attr(pattern, key, ctx);
    let bbox = env.node_bounds;
    let user_space = is_user_space_value(attr("patternUnits"), false);
    let tile = unit_rect(
        attr,
        user_space,
        bbox,
        env.state.viewport,
        ["0", "0", "0", "0"],
    );
    let (tile_w, tile_h) = (tile.width(), tile.height());
    if !(is_positive(tile_w)
        && is_positive(tile_h)
        && tile.left.is_finite()
        && tile.top.is_finite())
    {
        return None;
    }

    let pattern_transform =
        attr("patternTransform").map_or(Matrix::IDENTITY, crate::parser::parse_transform_str);

    // Tile pixels per user unit on each axis, from the device transform.
    let device = env.ctm.concat(&pattern_transform).values;
    let scale_x = device[0].hypot(device[3]);
    let scale_y = device[1].hypot(device[4]);
    let pixels = |user: Scalar, scale: Scalar| {
        let px = (user * scale).ceil();
        if px.is_finite() {
            px.clamp(1.0, MAX_PATTERN_TILE_DIMENSION)
        } else {
            1.0
        }
    };
    let (px_w, px_h) = (pixels(tile_w, scale_x), pixels(tile_h, scale_y));
    #[allow(
        clippy::cast_possible_truncation,
        reason = "both values are whole numbers clamped to 1..=MAX_PATTERN_TILE_DIMENSION"
    )]
    let (int_w, int_h) = (px_w as i32, px_h as i32);
    // Rendering the tile touches each of its pixels.
    let area = u64::from(int_w.unsigned_abs()) * u64::from(int_h.unsigned_abs());
    if !ctx.charge(Work {
        cost: area,
        pixels: area,
    }) {
        return None;
    }

    let mut surface = Surface::new_raster_n32_premul(int_w, int_h)?;
    {
        let mut canvas = surface.canvas();
        canvas.concat(&Matrix::scale(px_w / tile_w, px_h / tile_h));
        let view_box = attr("viewBox")
            .and_then(parse_viewbox)
            .filter(|vb| is_positive(vb.width()) && is_positive(vb.height()));
        if let Some(view_box) = view_box {
            let par = attr("preserveAspectRatio").map_or_default(parse_preserve_aspect_ratio);
            let viewport = Rect::from_xywh(0.0, 0.0, tile_w, tile_h);
            canvas.concat(&compute_viewbox_matrix(&view_box, &viewport, par));
        } else if !is_user_space_value(attr("patternContentUnits"), true) {
            canvas.concat(&Matrix::scale(bbox.width(), bbox.height()));
        }
        let state = PresentationState::initial(env.state.viewport).resolve(pattern);
        // The tile canvas has no clip mask of its own.
        let clip_mask = ctx.mask_pixels.replace(0);
        ctx.with_resource(content, || {
            for child in &content.children {
                render_node(child, &mut canvas, ctx, &state, env.depth + 1, None);
            }
        });
        ctx.mask_pixels.set(clip_mask);
    }

    let info = ImageInfo::new(int_w, int_h, ColorType::Rgba8888, AlphaType::Premul).ok()?;
    let local = pattern_transform
        .concat(&Matrix::translate(tile.left, tile.top))
        .concat(&Matrix::scale(tile_w / px_w, tile_h / px_h));
    let shader = ImageShader::with_pixels(
        Arc::new(surface.pixels().to_vec()),
        info,
        TileMode::Repeat,
        TileMode::Repeat,
        SamplingOptions::LINEAR,
    )
    .with_local_matrix(local);
    Some(Arc::new(shader) as ShaderRef)
}

/// The pattern `pattern`'s `href` names as its template (SVG 1.1 §13.3:
/// attributes and content it does not specify itself are inherited from
/// it), if that is a `<pattern>` other than itself.
fn pattern_template<'a>(pattern: &SvgNode, ctx: &RenderContext<'a>) -> Option<&'a SvgNode> {
    // `xlink:href` is also kept under its local name.
    let href = pattern.attributes.get("href")?;
    let next = ctx.lookup(href)?;
    (is_unknown(next, "pattern") && !std::ptr::eq(next, pattern)).then_some(next)
}

/// The value of attribute `key` for `pattern`: its own, or else the
/// nearest template's (see [`pattern_template`]). The chain is cut after
/// [`MAX_GRADIENT_HREF_DEPTH`] links, which also ends a cycle.
fn pattern_attr<'a>(pattern: &'a SvgNode, key: &str, ctx: &RenderContext<'a>) -> Option<&'a str> {
    let mut current = pattern;
    for _ in 0..=MAX_GRADIENT_HREF_DEPTH {
        if let Some(value) = current.attributes.get(key) {
            return Some(value);
        }
        current = pattern_template(current, ctx)?;
    }
    None
}

/// The element whose children are `pattern`'s content: the first in its
/// template chain (see [`pattern_attr`]) that has element children, or
/// `pattern` itself when none has.
fn pattern_content<'a>(pattern: &'a SvgNode, ctx: &RenderContext<'a>) -> &'a SvgNode {
    let mut current = pattern;
    for _ in 0..=MAX_GRADIENT_HREF_DEPTH {
        if !current.children.is_empty() {
            return current;
        }
        match pattern_template(current, ctx) {
            Some(next) => current = next,
            None => break,
        }
    }
    pattern
}

/// A gradient's shader and the object bounding box it was built for (see
/// [`RenderContext::gradient_for`]).
type BuiltGradient = (Option<[u32; 4]>, Option<GradientPaint>);

/// What a gradient paint server resolves to for one element.
#[derive(Clone)]
enum GradientPaint {
    /// A gradient shader.
    Shader(ShaderRef),
    /// A single color: the gradient is degenerate (see
    /// [`build_gradient_shader`]).
    Solid(Color4f),
}

/// Convert an SVG gradient node into a skia-rs-paint shader.
///
/// For `objectBoundingBox` units the gradient is defined in the unit square
/// and a local matrix maps it through the object's bounding box (composed as
/// `bbox × gradientTransform`), which yields the correct elliptical mapping
/// for non-square bounds. For `userSpaceOnUse` the coordinates are already in
/// user space and only `gradientTransform` applies.
///
/// Degenerate gradients paint a single color, as SVG 1.1 §13.2 specifies:
/// a linear gradient whose two points coincide and a radial gradient with
/// `r = 0` paint the *last* stop's color; a gradient with one stop paints
/// that stop's color. A negative radius is an error and paints nothing
/// (the paint's fallback applies).
///
/// A radial gradient's focal point (`fx`, `fy`) is honoured: the gradient is
/// the cone from a zero-radius circle at the focal point to the circle
/// (`cx`, `cy`, `r`). A focal point outside that circle is moved onto it
/// (just inside, so the cone stays well defined), as SVG 1.1 requires.
#[allow(
    clippy::similar_names,
    reason = "fx/fy mirror the SVG `fx`/`fy` attribute names"
)]
fn build_gradient_shader(
    node: &SvgNode,
    object_bounds: Rect,
    ctx: &RenderContext<'_>,
) -> Option<GradientPaint> {
    if gradient_needs_bbox(node, object_bounds) {
        return None;
    }
    let stops = gradient_stops(node, ctx);
    let (colors, positions) = stops_to_colors(stops);
    let last = *colors.last()?;
    if colors.len() == 1 {
        return Some(GradientPaint::Solid(last));
    }
    match &node.kind {
        SvgNodeKind::LinearGradient(grad) => {
            #[allow(
                clippy::float_cmp,
                reason = "exactly coincident end points are the degenerate case the spec names"
            )]
            if grad.x1 == grad.x2 && grad.y1 == grad.y2 {
                return Some(GradientPaint::Solid(last));
            }
            let (start, end) = (Point::new(grad.x1, grad.y1), Point::new(grad.x2, grad.y2));
            let local = match grad.units {
                GradientUnits::ObjectBoundingBox => {
                    obb_matrix(object_bounds).concat(&grad.transform)
                }
                GradientUnits::UserSpaceOnUse => grad.transform,
            };
            let tile_mode = spread_to_tile_mode(grad.spread);
            let mut gradient = PaintLinearGradient::new(start, end, colors, positions, tile_mode);
            if local != Matrix::IDENTITY {
                gradient = gradient.with_local_matrix(local);
            }
            Some(GradientPaint::Shader(Arc::new(gradient) as ShaderRef))
        }
        SvgNodeKind::RadialGradient(grad) => {
            if grad.r == 0.0 {
                return Some(GradientPaint::Solid(last));
            }
            if !is_positive(grad.r) {
                return None;
            }
            // For objectBoundingBox units these are unit-square coordinates:
            // the OBB matrix turns the unit circle into the (possibly
            // elliptical) object-space region, and a percentage radius
            // resolves against the unit diagonal, which is 1, so the stored
            // fraction is used directly.
            let center = Point::new(grad.cx, grad.cy);
            let local = match grad.units {
                GradientUnits::ObjectBoundingBox => {
                    obb_matrix(object_bounds).concat(&grad.transform)
                }
                GradientUnits::UserSpaceOnUse => grad.transform,
            };
            let tile_mode = spread_to_tile_mode(grad.spread);

            let (dx, dy) = (grad.fx - grad.cx, grad.fy - grad.cy);
            let distance = dx.hypot(dy);
            let shader = if distance.is_finite() && distance > grad.r * 1e-4 {
                // Keep the focal point strictly inside the circle.
                let limit = grad.r * 0.99;
                let scale = if distance > limit {
                    limit / distance
                } else {
                    1.0
                };
                let focal = Point::new(dx.mul_add(scale, grad.cx), dy.mul_add(scale, grad.cy));
                let mut gradient = TwoPointConicalGradient::new(
                    focal, 0.0, center, grad.r, colors, positions, tile_mode,
                );
                if local != Matrix::IDENTITY {
                    gradient = gradient.with_local_matrix(local);
                }
                Arc::new(gradient) as ShaderRef
            } else {
                let mut gradient =
                    PaintRadialGradient::new(center, grad.r, colors, positions, tile_mode);
                if local != Matrix::IDENTITY {
                    gradient = gradient.with_local_matrix(local);
                }
                Arc::new(gradient) as ShaderRef
            };
            Some(GradientPaint::Shader(shader))
        }
        _ => None,
    }
}

/// The stops a gradient element paints with: its own, or — when it has
/// none — those of the gradient its `href` names, followed transitively
/// (SVG 1.1 §13.2.2; the template may be of the other gradient type). This
/// is how Inkscape writes every gradient: the stops live on one element and
/// the geometry on another that references it. Only stops are inherited.
///
/// Returns an empty slice when no gradient in the chain has stops. The chain
/// is cut after [`MAX_GRADIENT_HREF_DEPTH`] links, which also ends a cycle.
fn gradient_stops<'a>(node: &'a SvgNode, ctx: &RenderContext<'a>) -> &'a [GradientStop] {
    let mut current = node;
    for _ in 0..=MAX_GRADIENT_HREF_DEPTH {
        let stops: &[GradientStop] = match &current.kind {
            SvgNodeKind::LinearGradient(grad) => &grad.stops,
            SvgNodeKind::RadialGradient(grad) => &grad.stops,
            _ => return &[],
        };
        if !stops.is_empty() {
            return stops;
        }
        let next = current
            .attributes
            .get(GRADIENT_HREF_ATTR)
            .and_then(|href| ctx.lookup(href));
        match next {
            Some(next) if !std::ptr::eq(next, current) => current = next,
            _ => return &[],
        }
    }
    &[]
}

/// True when `node` is an `objectBoundingBox` gradient but `object_bounds`
/// has no usable area to map the unit square onto.
fn gradient_needs_bbox(node: &SvgNode, object_bounds: Rect) -> bool {
    let units = match &node.kind {
        SvgNodeKind::LinearGradient(grad) => grad.units,
        SvgNodeKind::RadialGradient(grad) => grad.units,
        _ => return false,
    };
    units == GradientUnits::ObjectBoundingBox
        && !(is_positive(object_bounds.width()) && is_positive(object_bounds.height()))
}

/// The unit-square → object-bounding-box matrix
/// (`translate(x, y) · scale(w, h)`), i.e. `transformForCurrentOBB`.
fn obb_matrix(bounds: Rect) -> Matrix {
    Matrix::translate(bounds.left, bounds.top)
        .concat(&Matrix::scale(bounds.width(), bounds.height()))
}

fn stops_to_colors(stops: &[GradientStop]) -> (Vec<Color4f>, Option<Vec<Scalar>>) {
    let colors: Vec<Color4f> = stops
        .iter()
        .map(|s| {
            let mut c = Color4f::from_color(s.color);
            c.a *= s.opacity;
            c
        })
        .collect();
    let positions: Vec<Scalar> = stops.iter().map(|s| s.offset).collect();
    let positions_opt = if positions.is_empty() {
        None
    } else {
        Some(positions)
    };
    (colors, positions_opt)
}

const fn spread_to_tile_mode(spread: SpreadMethod) -> TileMode {
    match spread {
        SpreadMethod::Pad => TileMode::Clamp,
        SpreadMethod::Reflect => TileMode::Mirror,
        SpreadMethod::Repeat => TileMode::Repeat,
    }
}

/// Render an SVG DOM into a container of `container_w` × `container_h`.
///
/// Renders under the canvas's current transform, mapping the document's
/// viewBox into that container via `preserveAspectRatio` — without
/// stretching to the canvas pixel dimensions.
///
/// This is the entry point used for SVG-in-OpenType glyphs: the caller sets
/// the CTM to `translate(origin) · scale(ppem/upem)` and passes the em box
/// (`upem × upem`) as the container so the glyph renders in font units at the
/// requested pixel size (`SkSVGOpenTypeSVGDecoder::render` +
/// `setContainerSize`).
///
/// Renders under the default work budget; see
/// [`render_svg_in_container_with_options`] to set another (or fonts).
pub fn render_svg_in_container(
    dom: &SvgDom,
    canvas: &mut Canvas<'_>,
    container_w: Scalar,
    container_h: Scalar,
) {
    render_in_container(
        dom,
        canvas,
        container_w,
        container_h,
        None,
        &SvgRenderOptions::default(),
    );
}

/// [`render_svg_in_container`] with the given [`SvgRenderOptions`] (fonts,
/// work budget, deadline). Returns whether the render was cut short.
pub fn render_svg_in_container_with_options(
    dom: &SvgDom,
    canvas: &mut Canvas<'_>,
    container_w: Scalar,
    container_h: Scalar,
    options: &SvgRenderOptions,
) -> SvgRenderOutcome {
    render_in_container(dom, canvas, container_w, container_h, None, options)
}

/// Render a single element of an SVG DOM into a container.
///
/// Like [`render_svg_in_container`], but renders only the element whose id
/// is `element_id` (under its ancestors' transforms and inherited
/// presentation state), as `SkSVGDOM::renderNode` does. Falls back to
/// rendering the whole document when no element has that id.
///
/// An OpenType `SVG ` document may describe several glyphs, each in an
/// element with id `glyph<ID>`; this draws just one of them.
pub fn render_svg_element_in_container(
    dom: &SvgDom,
    canvas: &mut Canvas<'_>,
    container_w: Scalar,
    container_h: Scalar,
    element_id: &str,
) {
    render_in_container(
        dom,
        canvas,
        container_w,
        container_h,
        Some(element_id),
        &SvgRenderOptions::default(),
    );
}

/// [`render_svg_element_in_container`] with the given [`SvgRenderOptions`]
/// (fonts, work budget, deadline). Returns whether the render was cut
/// short.
pub fn render_svg_element_in_container_with_options(
    dom: &SvgDom,
    canvas: &mut Canvas<'_>,
    container_w: Scalar,
    container_h: Scalar,
    element_id: &str,
    options: &SvgRenderOptions,
) -> SvgRenderOutcome {
    render_in_container(
        dom,
        canvas,
        container_w,
        container_h,
        Some(element_id),
        options,
    )
}

fn render_in_container(
    dom: &SvgDom,
    canvas: &mut Canvas<'_>,
    container_w: Scalar,
    container_h: Scalar,
    only_id: Option<&str>,
    options: &SvgRenderOptions,
) -> SvgRenderOutcome {
    let working = styled_working_copy(dom);

    // The document viewport is the container; a viewBox (when present) is
    // mapped into it, otherwise the mapping is identity.
    let viewport = Rect::from_xywh(0.0, 0.0, container_w, container_h);
    let view_box = working.view_box.unwrap_or(viewport);

    render_dom_into_viewport(&working, canvas, viewport, view_box, only_id, options)
}

/// Render an SVG string to a new surface.
///
/// Draws no `<text>`: see [`render_svg_string_with_options`].
#[must_use]
pub fn render_svg_string(svg: &str, width: i32, height: i32) -> Option<Surface> {
    render_svg_string_with_options(svg, width, height, &SvgRenderOptions::default())
}

/// Render an SVG string to a new surface (cleared to white) with the given
/// [`SvgRenderOptions`] — in particular the fonts `<text>` is drawn with.
///
/// Returns `None` if the string does not parse or the surface cannot be
/// created.
#[must_use]
pub fn render_svg_string_with_options(
    svg: &str,
    width: i32,
    height: i32,
    options: &SvgRenderOptions,
) -> Option<Surface> {
    let dom = crate::parse_svg(svg).ok()?;
    let mut surface = Surface::new_raster_n32_premul(width, height)?;

    {
        let mut canvas = surface.canvas();
        canvas.clear(Color::WHITE);
    }

    // Whether a budget cut the render short is not reported here: use
    // `render_svg_to_surface_with_options` to learn that.
    render_svg_to_surface_with_options(&dom, &mut surface, options);
    Some(surface)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Sample a pixel from the surface backing buffer.
    ///
    /// The raster surface stores pixels as RGBA8 row-major with 4 bytes
    /// per pixel.
    fn pixel_at(surface: &Surface, x: i32, y: i32) -> Option<Color> {
        let pixels = surface.pixels();
        let width = surface.width();
        let row_bytes = usize::try_from(width).ok()? * 4;
        let off = usize::try_from(y).ok()? * row_bytes + usize::try_from(x).ok()? * 4;
        if off + 4 > pixels.len() {
            return None;
        }
        Some(Color::from_argb(
            pixels[off + 3],
            pixels[off],
            pixels[off + 1],
            pixels[off + 2],
        ))
    }

    #[test]
    fn rect_with_only_rx_rounds_both_radii() {
        // ry missing is "auto": it takes rx, so the corner is rounded and
        // the corner pixel keeps the white background.
        let svg = r#"<svg width="100" height="100" xmlns="http://www.w3.org/2000/svg">
            <rect x="10" y="10" width="80" height="80" rx="20" fill="red"/>
        </svg>"#;
        let surface = render_svg_string(svg, 100, 100).expect("renders");
        let green = |x: i32, y: i32| pixel_at(&surface, x, y).map_or(0, |c| c.green());
        assert!(green(11, 11) > 200, "rounded corner left unfilled");
        assert!(green(50, 50) < 50, "interior filled");
    }

    #[test]
    fn rect_radius_auto_keyword_counts_as_missing() {
        let svg = r#"<svg width="100" height="100" xmlns="http://www.w3.org/2000/svg">
            <rect x="10" y="10" width="80" height="80" rx="auto" ry="20" fill="red"/>
        </svg>"#;
        let surface = render_svg_string(svg, 100, 100).expect("renders");
        let green = pixel_at(&surface, 11, 11).map_or(0, |c| c.green());
        assert!(green > 200, "rx=auto takes ry: the corner is rounded");
    }

    #[test]
    fn rect_radius_with_a_spaced_unit_counts_as_missing() {
        // "5 px" is not a length (it would read as 0): rx takes ry.
        let svg = r#"<svg width="100" height="100" xmlns="http://www.w3.org/2000/svg">
            <rect x="10" y="10" width="80" height="80" rx="5 px" ry="20" fill="red"/>
        </svg>"#;
        let surface = render_svg_string(svg, 100, 100).expect("renders");
        let green = pixel_at(&surface, 11, 11).map_or(0, |c| c.green());
        assert!(green > 200, "the corner is rounded");
    }

    #[test]
    fn rect_radius_with_a_spaced_percent_is_a_length() {
        // "5 %" reads as 5% (as width="50 %" does), so rx is given: 5% of
        // 100 = 5 against ry 20, a corner much less round than auto (20).
        let svg = r#"<svg width="100" height="100" xmlns="http://www.w3.org/2000/svg">
            <rect x="10" y="10" width="80" height="80" rx="5 %" ry="20" fill="red"/>
        </svg>"#;
        let surface = render_svg_string(svg, 100, 100).expect("renders");
        let green = pixel_at(&surface, 13, 13).map_or(0, |c| c.green());
        assert!(green < 50, "rx = 5: (13, 13) is inside the shallow corner");
    }

    #[test]
    fn auto_radius_takes_the_other_resolved_radius() {
        // SkSVGRect's ResolveOptionalRadii: rx="10%" in a 200x100 viewport
        // resolves on the width (20), and the auto ry takes that value.
        let svg = r#"<svg width="200" height="100" xmlns="http://www.w3.org/2000/svg">
            <rect width="150" height="80" rx="10%"/>
        </svg>"#;
        let doc = crate::parser::parse_svg(svg).unwrap();
        let rect = doc
            .root
            .children
            .iter()
            .find_map(|n| match &n.kind {
                crate::dom::SvgNodeKind::Rect(r) => Some(*r),
                _ => None,
            })
            .expect("a rect");
        assert_eq!((rect.rx, rect.ry), (20.0, 20.0));
    }

    #[test]
    fn a_negative_rect_radius_gives_square_corners() {
        // A given negative ry is kept, not auto: SkRRect::MakeRectXY then
        // draws square corners, so the corner pixel is filled.
        let svg = r#"<svg width="100" height="100" xmlns="http://www.w3.org/2000/svg">
            <rect x="10" y="10" width="80" height="80" rx="10" ry="-5" fill="red"/>
        </svg>"#;
        let surface = render_svg_string(svg, 100, 100).expect("renders");
        let green = pixel_at(&surface, 11, 11).map_or(255, |c| c.green());
        assert!(green < 50, "square corner: (11, 11) is filled");
    }

    #[test]
    fn rects_with_negative_size_are_not_drawn() {
        let svg = r#"<svg width="100" height="100" xmlns="http://www.w3.org/2000/svg">
            <rect x="50" y="10" width="-40" height="40" rx="5" fill="red"/>
        </svg>"#;
        let surface = render_svg_string(svg, 100, 100).expect("renders");
        let green = pixel_at(&surface, 30, 30).map_or(0, |c| c.green());
        assert!(green > 200, "nothing drawn");
    }

    #[test]
    fn rounded_clip_rects_clip_with_their_corners() {
        let svg = r#"<svg width="100" height="100" xmlns="http://www.w3.org/2000/svg">
            <clipPath id="c"><rect width="100" height="100" rx="50"/></clipPath>
            <rect width="100" height="100" fill="red" clip-path="url(#c)"/>
        </svg>"#;
        let surface = render_svg_string(svg, 100, 100).expect("renders");
        let green = |x: i32, y: i32| pixel_at(&surface, x, y).map_or(0, |c| c.green());
        assert!(green(3, 3) > 200, "the corner is clipped away");
        assert!(green(50, 50) < 50, "the middle is drawn");
    }

    #[test]
    fn two_point_polygons_are_stroked() {
        let svg = r#"<svg width="100" height="100" xmlns="http://www.w3.org/2000/svg">
            <polygon points="10,10 90,90" fill="none" stroke="red" stroke-width="6"/>
        </svg>"#;
        let surface = render_svg_string(svg, 100, 100).expect("renders");
        let green = pixel_at(&surface, 50, 50).map_or(255, |c| c.green());
        assert!(green < 50, "the diagonal is stroked");
    }

    #[test]
    fn odd_stroke_dasharray_repeats_like_svg() {
        // stroke-dasharray="10" is [10, 10] in SVG: dash 0..10, gap 10..20.
        let svg = r#"<svg width="100" height="100" xmlns="http://www.w3.org/2000/svg">
            <line x1="0" y1="50" x2="100" y2="50" stroke="red" stroke-width="4"
                  stroke-dasharray="10"/>
        </svg>"#;
        let surface = render_svg_string(svg, 100, 100).expect("renders");
        // The background is white: a red dash has no green, a gap keeps it.
        let green = |x: i32| pixel_at(&surface, x, 50).map_or(0, |c| c.green());
        assert!(green(5) < 50, "dash at x = 5");
        assert!(green(15) > 200, "gap at x = 15");
        assert!(green(25) < 50, "dash at x = 25");
    }

    #[test]
    fn test_render_simple_svg() {
        let svg = r#"<svg width="100" height="100" xmlns="http://www.w3.org/2000/svg">
            <rect x="10" y="10" width="80" height="80" fill="red"/>
        </svg>"#;

        let surface = render_svg_string(svg, 100, 100);
        assert!(surface.is_some());

        let surface = surface.unwrap();
        assert_eq!(surface.width(), 100);
        assert_eq!(surface.height(), 100);

        // Interior of the rect (50,50) should be red.
        let c = pixel_at(&surface, 50, 50).unwrap();
        assert!(c.red() > 200, "expected mostly red, got {c:?}");
        assert!(c.green() < 60);
        assert!(c.blue() < 60);
    }

    #[test]
    fn test_render_circle() {
        let svg = r#"<svg width="100" height="100" xmlns="http://www.w3.org/2000/svg">
            <circle cx="50" cy="50" r="40" fill="blue"/>
        </svg>"#;

        let surface = render_svg_string(svg, 100, 100).unwrap();
        // Center of the circle should be blue.
        let c = pixel_at(&surface, 50, 50).unwrap();
        assert!(c.blue() > 200, "center should be blue, got {c:?}");
        assert!(c.red() < 60);
    }

    #[test]
    fn test_render_path() {
        let svg = r#"<svg width="100" height="100" xmlns="http://www.w3.org/2000/svg">
            <path d="M10 10 L90 10 L90 90 L10 90 Z" fill="green"/>
        </svg>"#;

        let surface = render_svg_string(svg, 100, 100).unwrap();
        let c = pixel_at(&surface, 50, 50).unwrap();
        assert!(c.green() > 100, "center should be green-ish, got {c:?}");
    }

    #[test]
    fn test_render_css_styled() {
        // The stylesheet says fill:red; rect tag has no inline fill.
        // Expect the rect to render red.
        let svg = r#"<svg xmlns="http://www.w3.org/2000/svg" width="20" height="20">
            <style>rect { fill: red; }</style>
            <rect x="0" y="0" width="20" height="20"/>
        </svg>"#;
        let surface = render_svg_string(svg, 20, 20).unwrap();
        let c = pixel_at(&surface, 10, 10).unwrap();
        assert!(c.red() > 200, "css fill should apply, got {c:?}");
        assert!(c.green() < 60);
    }

    #[test]
    fn test_render_inline_style() {
        let svg = r#"<svg xmlns="http://www.w3.org/2000/svg" width="20" height="20">
            <rect x="0" y="0" width="20" height="20" style="fill: blue"/>
        </svg>"#;
        let surface = render_svg_string(svg, 20, 20).unwrap();
        let c = pixel_at(&surface, 10, 10).unwrap();
        assert!(c.blue() > 200, "inline style should apply, got {c:?}");
    }

    #[test]
    fn test_render_linear_gradient() {
        // Horizontal gradient from red at x=0 to blue at x=100.
        let svg = r#"<svg xmlns="http://www.w3.org/2000/svg" width="100" height="20">
          <defs>
            <linearGradient id="g" x1="0" y1="0" x2="1" y2="0">
              <stop offset="0" stop-color="red"/>
              <stop offset="1" stop-color="blue"/>
            </linearGradient>
          </defs>
          <rect x="0" y="0" width="100" height="20" fill="url(#g)"/>
        </svg>"#;
        let surface = render_svg_string(svg, 100, 20).unwrap();

        let left = pixel_at(&surface, 5, 10).unwrap();
        let right = pixel_at(&surface, 95, 10).unwrap();
        assert!(left.red() > 200, "left edge should be red, got {left:?}");
        assert!(
            right.blue() > 200,
            "right edge should be blue, got {right:?}"
        );
    }

    #[test]
    fn test_render_clip_path() {
        // Without clipPath the rect would cover the entire surface.
        // With clipPath=url(#tinyClip) only a tiny 5x5 area in the
        // top-left remains filled — the rest of the canvas stays the
        // white background from render_svg_string's clear().
        let svg = r#"<svg xmlns="http://www.w3.org/2000/svg" width="50" height="50">
          <defs>
            <clipPath id="tinyClip">
              <rect x="0" y="0" width="5" height="5"/>
            </clipPath>
          </defs>
          <rect x="0" y="0" width="50" height="50" fill="red" clip-path="url(#tinyClip)"/>
        </svg>"#;
        let surface = render_svg_string(svg, 50, 50).unwrap();
        let inside = pixel_at(&surface, 2, 2).unwrap();
        let outside = pixel_at(&surface, 30, 30).unwrap();
        assert!(
            inside.red() > 200 && inside.green() < 60,
            "inside clip should be red, got {inside:?}"
        );
        assert!(
            outside.red() > 240 && outside.green() > 240 && outside.blue() > 240,
            "outside clip should remain the white background, got {outside:?}"
        );
    }

    #[test]
    fn test_url_id_extraction() {
        assert_eq!(extract_url_id("url(#foo)"), Some("foo"));
        assert_eq!(extract_url_id("url(\"#bar\")"), Some("bar"));
        assert_eq!(extract_url_id("#baz"), Some("baz"));
        assert_eq!(extract_url_id("plain"), None);
    }

    #[test]
    fn test_base64_decode() {
        assert_eq!(decode_base64("SGVsbG8=").unwrap(), b"Hello");
        assert_eq!(decode_base64("SGVsbG8gV29ybGQ=").unwrap(), b"Hello World");
        // Whitespace tolerated.
        assert_eq!(decode_base64("SGVs\nbG8=").unwrap(), b"Hello");
    }

    #[test]
    fn test_fill_inherits_from_group() {
        // The rect specifies no fill; it must inherit red from the group,
        // not fall back to a per-node black default.
        let svg = r#"<svg xmlns="http://www.w3.org/2000/svg" width="20" height="20">
            <g fill="red"><rect x="0" y="0" width="20" height="20"/></g>
        </svg>"#;
        let surface = render_svg_string(svg, 20, 20).unwrap();
        let c = pixel_at(&surface, 10, 10).unwrap();
        assert!(c.red() > 200 && c.green() < 60, "inherited red, got {c:?}");
    }

    #[test]
    fn test_default_fill_is_black_at_root() {
        // No fill anywhere -> initial value black (from the render root).
        let svg = r#"<svg xmlns="http://www.w3.org/2000/svg" width="20" height="20">
            <rect x="0" y="0" width="20" height="20"/>
        </svg>"#;
        let surface = render_svg_string(svg, 20, 20).unwrap();
        let c = pixel_at(&surface, 10, 10).unwrap();
        assert!(
            c.red() < 30 && c.green() < 30 && c.blue() < 30,
            "black, got {c:?}"
        );
    }

    #[test]
    fn test_current_color_resolves_inherited_color() {
        // fill="currentColor" resolves against the inherited `color`.
        let svg = r#"<svg xmlns="http://www.w3.org/2000/svg" width="20" height="20">
            <g color="rgb(0,0,255)">
                <rect x="0" y="0" width="20" height="20" fill="currentColor"/>
            </g>
        </svg>"#;
        let surface = render_svg_string(svg, 20, 20).unwrap();
        let c = pixel_at(&surface, 10, 10).unwrap();
        assert!(
            c.blue() > 200 && c.red() < 60,
            "currentColor blue, got {c:?}"
        );
    }

    #[test]
    fn test_group_opacity_composites_group() {
        // A half-opaque red group over white -> ~ (255, 128, 128).
        let svg = r#"<svg xmlns="http://www.w3.org/2000/svg" width="20" height="20">
            <g opacity="0.5"><rect x="0" y="0" width="20" height="20" fill="red"/></g>
        </svg>"#;
        let surface = render_svg_string(svg, 20, 20).unwrap();
        let c = pixel_at(&surface, 10, 10).unwrap();
        assert!(c.red() > 240, "red stays high, got {c:?}");
        assert!(
            (i32::from(c.green()) - 128).abs() < 20 && (i32::from(c.blue()) - 128).abs() < 20,
            "half-blended toward white, got {c:?}"
        );
    }

    #[test]
    fn test_group_opacity_no_double_composite_on_overlap() {
        // Two overlapping opaque rects inside a half-opaque group. If the
        // group composited via a layer (correct), the overlap is blended once
        // (~128). If opacity were wrongly applied per-leaf, the overlap would
        // be darker. Red on red -> overlap red channel ~255 either way, so
        // check the *green* channel stays ~128 (single 50% composite).
        let svg = r#"<svg xmlns="http://www.w3.org/2000/svg" width="20" height="20">
            <g opacity="0.5">
                <rect x="0" y="0" width="15" height="20" fill="red"/>
                <rect x="5" y="0" width="15" height="20" fill="red"/>
            </g>
        </svg>"#;
        let surface = render_svg_string(svg, 20, 20).unwrap();
        // Sample the overlap region (x in [5,15)).
        let c = pixel_at(&surface, 10, 10).unwrap();
        assert!(
            (i32::from(c.green()) - 128).abs() < 25,
            "overlap composited once, got green {}",
            c.green()
        );
    }

    #[test]
    fn test_fill_opacity_multiplies_paint_alpha() {
        // fill-opacity 0.5 on an opaque red rect over white -> ~(255,128,128).
        let svg = r#"<svg xmlns="http://www.w3.org/2000/svg" width="20" height="20">
            <rect x="0" y="0" width="20" height="20" fill="red" fill-opacity="0.5"/>
        </svg>"#;
        let surface = render_svg_string(svg, 20, 20).unwrap();
        let c = pixel_at(&surface, 10, 10).unwrap();
        assert!(c.red() > 240, "red high, got {c:?}");
        assert!(
            (i32::from(c.green()) - 128).abs() < 20,
            "fill-opacity blended halfway, got green {}",
            c.green()
        );
    }

    #[test]
    fn test_leaf_opacity_applied_as_paint_alpha() {
        // A single fill-only leaf shape with opacity 0.5: Skia folds opacity
        // into the paint alpha (no layer). Visual result matches a 50%
        // composite over white.
        let svg = r#"<svg xmlns="http://www.w3.org/2000/svg" width="20" height="20">
            <rect x="0" y="0" width="20" height="20" fill="red" opacity="0.5"/>
        </svg>"#;
        let surface = render_svg_string(svg, 20, 20).unwrap();
        let c = pixel_at(&surface, 10, 10).unwrap();
        assert!(
            c.red() > 240 && (i32::from(c.green()) - 128).abs() < 20,
            "leaf opacity, got {c:?}"
        );
    }

    #[test]
    fn test_stroke_linecap_inherited_and_applied() {
        // stroke-linecap="square" (inherited from the group) extends the
        // stroke past the endpoint by half the stroke width; butt would not.
        let svg = r#"<svg xmlns="http://www.w3.org/2000/svg" width="30" height="20">
            <g stroke-linecap="square">
                <path d="M10 10 L20 10" stroke="black" stroke-width="8" fill="none"/>
            </g>
        </svg>"#;
        let surface = render_svg_string(svg, 30, 20).unwrap();
        // Just past the x=20 endpoint (square cap extends ~4px to x≈24).
        let past = pixel_at(&surface, 22, 10).unwrap();
        assert!(
            past.red() < 80,
            "square cap extends past endpoint, got {past:?}"
        );
        // Butt cap (default) must NOT extend there.
        let svg_butt = r#"<svg xmlns="http://www.w3.org/2000/svg" width="30" height="20">
            <path d="M10 10 L20 10" stroke="black" stroke-width="8" fill="none"/>
        </svg>"#;
        let surface2 = render_svg_string(svg_butt, 30, 20).unwrap();
        let past2 = pixel_at(&surface2, 22, 10).unwrap();
        assert!(past2.red() > 200, "butt cap does not extend, got {past2:?}");
    }

    #[test]
    fn test_polyline_is_filled_by_default() {
        // A polyline forming a triangle fills (default black) even without an
        // explicit fill; previously only stroke rendered.
        let svg = r#"<svg xmlns="http://www.w3.org/2000/svg" width="40" height="40">
            <polyline points="20,2 38,38 2,38"/>
        </svg>"#;
        let surface = render_svg_string(svg, 40, 40).unwrap();
        let c = pixel_at(&surface, 20, 28).unwrap();
        assert!(
            c.red() < 40 && c.green() < 40 && c.blue() < 40,
            "polyline interior filled black, got {c:?}"
        );
    }

    #[test]
    fn test_polygon_fill_and_stroke() {
        let svg = r#"<svg xmlns="http://www.w3.org/2000/svg" width="40" height="40">
            <polygon points="20,2 38,38 2,38" fill="green"/>
        </svg>"#;
        let surface = render_svg_string(svg, 40, 40).unwrap();
        let c = pixel_at(&surface, 20, 28).unwrap();
        assert!(
            c.green() > 100 && c.red() < 60,
            "polygon filled green, got {c:?}"
        );
    }

    #[test]
    fn test_preserve_aspect_ratio_meet_centers() {
        // viewBox 100x50 into a 100x100 canvas, xMidYMid meet -> uniform
        // scale 1, vertically centered by (100-50)/2 = 25px. A band at the
        // top of the viewBox lands around y=25..35, leaving y<20 white.
        let svg = r#"<svg xmlns="http://www.w3.org/2000/svg" width="100" height="100" viewBox="0 0 100 50">
            <rect x="0" y="0" width="100" height="10" fill="red"/>
        </svg>"#;
        let surface = render_svg_string(svg, 100, 100).unwrap();
        let top = pixel_at(&surface, 50, 5).unwrap();
        assert!(
            top.red() > 240 && top.green() > 240,
            "top stays white, got {top:?}"
        );
        let band = pixel_at(&surface, 50, 30).unwrap();
        assert!(
            band.red() > 200 && band.green() < 60,
            "band centered, got {band:?}"
        );
    }

    #[test]
    fn test_preserve_aspect_ratio_none_stretches() {
        // "none" stretches non-uniformly to fill the whole canvas.
        let svg = r#"<svg xmlns="http://www.w3.org/2000/svg" width="100" height="100" viewBox="0 0 100 50" preserveAspectRatio="none">
            <rect x="0" y="0" width="100" height="50" fill="red"/>
        </svg>"#;
        let surface = render_svg_string(svg, 100, 100).unwrap();
        // Bottom row is covered because the rect stretches to full height.
        let bottom = pixel_at(&surface, 50, 95).unwrap();
        assert!(
            bottom.red() > 200 && bottom.green() < 60,
            "stretched to fill, got {bottom:?}"
        );
    }

    #[test]
    fn test_fill_rule_evenodd_creates_hole() {
        // Two nested rectangles in one path with even-odd -> the inner region
        // is a hole (background shows through).
        let svg = r#"<svg xmlns="http://www.w3.org/2000/svg" width="40" height="40">
            <path d="M2 2 H38 V38 H2 Z M12 12 H28 V28 H12 Z" fill="black" fill-rule="evenodd"/>
        </svg>"#;
        let surface = render_svg_string(svg, 40, 40).unwrap();
        let hole = pixel_at(&surface, 20, 20).unwrap();
        assert!(
            hole.red() > 240 && hole.green() > 240,
            "even-odd hole white, got {hole:?}"
        );
        let ring = pixel_at(&surface, 5, 20).unwrap();
        assert!(ring.red() < 40, "ring filled black, got {ring:?}");
    }

    #[test]
    fn test_fill_rule_inherits() {
        // fill-rule on a group is inherited by the path.
        let svg = r#"<svg xmlns="http://www.w3.org/2000/svg" width="40" height="40">
            <g fill-rule="evenodd">
                <path d="M2 2 H38 V38 H2 Z M12 12 H28 V28 H12 Z" fill="black"/>
            </g>
        </svg>"#;
        let surface = render_svg_string(svg, 40, 40).unwrap();
        let hole = pixel_at(&surface, 20, 20).unwrap();
        assert!(hole.red() > 240, "inherited even-odd hole, got {hole:?}");
    }

    #[test]
    fn test_stroke_dasharray_applied() {
        // A dashed horizontal stroke leaves gaps: along the line some pixels
        // are the stroke color and some remain the white background.
        let svg = r#"<svg xmlns="http://www.w3.org/2000/svg" width="40" height="10">
            <line x1="0" y1="5" x2="40" y2="5" stroke="black" stroke-width="4" stroke-dasharray="4 4"/>
        </svg>"#;
        let surface = render_svg_string(svg, 40, 10).unwrap();
        let mut saw_dark = false;
        let mut saw_light = false;
        for x in 0..40 {
            let c = pixel_at(&surface, x, 5).unwrap();
            if c.red() < 80 {
                saw_dark = true;
            }
            if c.red() > 220 {
                saw_light = true;
            }
        }
        assert!(
            saw_dark && saw_light,
            "dashes produce gaps: dark={saw_dark} light={saw_light}"
        );
    }

    #[test]
    fn test_paint_url_fallback_color_renders() {
        // fill references a missing gradient with a red fallback -> red.
        let svg = r#"<svg xmlns="http://www.w3.org/2000/svg" width="20" height="20">
            <rect x="0" y="0" width="20" height="20" fill="url(#missing) red"/>
        </svg>"#;
        let surface = render_svg_string(svg, 20, 20).unwrap();
        let c = pixel_at(&surface, 10, 10).unwrap();
        assert!(c.red() > 200 && c.green() < 60, "fallback red, got {c:?}");
    }

    #[test]
    fn test_clip_path_honors_child_transform() {
        // The clip rect is translated by (25,25); only that region shows.
        let svg = r#"<svg xmlns="http://www.w3.org/2000/svg" width="50" height="50">
          <defs>
            <clipPath id="c">
              <rect x="0" y="0" width="5" height="5" transform="translate(25,25)"/>
            </clipPath>
          </defs>
          <rect x="0" y="0" width="50" height="50" fill="red" clip-path="url(#c)"/>
        </svg>"#;
        let surface = render_svg_string(svg, 50, 50).unwrap();
        // Inside the translated clip.
        let inside = pixel_at(&surface, 27, 27).unwrap();
        assert!(
            inside.red() > 200 && inside.green() < 60,
            "inside translated clip, got {inside:?}"
        );
        // The original (untranslated) location must now be clipped out.
        let outside = pixel_at(&surface, 2, 2).unwrap();
        assert!(
            outside.red() > 240 && outside.green() > 240,
            "old spot clipped out, got {outside:?}"
        );
    }

    #[test]
    fn test_use_applies_x_y_offset() {
        // <use x="20"> shifts the referenced rect right by 20px.
        let svg = r##"<svg xmlns="http://www.w3.org/2000/svg" width="40" height="20">
          <defs><rect id="r" x="0" y="0" width="10" height="20" fill="red"/></defs>
          <use href="#r" x="20" y="0"/>
        </svg>"##;
        let surface = render_svg_string(svg, 40, 20).unwrap();
        let shifted = pixel_at(&surface, 25, 10).unwrap();
        assert!(shifted.red() > 200, "use shifted right, got {shifted:?}");
        let origin = pixel_at(&surface, 5, 10).unwrap();
        assert!(
            origin.red() > 240 && origin.green() > 240,
            "origin empty, got {origin:?}"
        );
    }

    #[test]
    fn test_use_cycle_does_not_stack_overflow() {
        // Two <use> elements referencing each other must terminate via the
        // depth guard rather than recursing until the stack overflows.
        let svg = r##"<svg xmlns="http://www.w3.org/2000/svg" width="20" height="20">
          <g id="a"><use href="#b"/></g>
          <g id="b"><use href="#a"/></g>
        </svg>"##;
        // Rendering must simply return.
        let surface = render_svg_string(svg, 20, 20);
        assert!(surface.is_some());
    }

    #[test]
    fn test_obb_radial_gradient_is_elliptical() {
        // objectBoundingBox radial on a wide (2:1) rect. The gradient maps
        // the unit circle through the bbox, so at the same fractional offset
        // it reaches the horizontal edge later (in pixels) than the vertical
        // edge. Verify the center is the inner stop color and the far
        // horizontal edge is the outer color.
        let svg = r#"<svg xmlns="http://www.w3.org/2000/svg" width="80" height="40">
          <defs>
            <radialGradient id="g" cx="50%" cy="50%" r="50%">
              <stop offset="0" stop-color="white"/>
              <stop offset="1" stop-color="black"/>
            </radialGradient>
          </defs>
          <rect x="0" y="0" width="80" height="40" fill="url(#g)"/>
        </svg>"#;
        let surface = render_svg_string(svg, 80, 40).unwrap();
        let center = pixel_at(&surface, 40, 20).unwrap();
        assert!(center.red() > 200, "center near white, got {center:?}");
        let h_edge = pixel_at(&surface, 78, 20).unwrap();
        assert!(
            h_edge.red() < 80,
            "horizontal edge near black (ellipse reaches it), got {h_edge:?}"
        );
    }

    #[test]
    fn test_obb_gradient_transform_composes() {
        // A gradientTransform rotating 90deg turns a horizontal OBB linear
        // gradient into a vertical one: top red, bottom blue.
        let svg = r#"<svg xmlns="http://www.w3.org/2000/svg" width="40" height="40">
          <defs>
            <linearGradient id="g" x1="0" y1="0" x2="1" y2="0"
                gradientTransform="rotate(90, 0.5, 0.5)">
              <stop offset="0" stop-color="red"/>
              <stop offset="1" stop-color="blue"/>
            </linearGradient>
          </defs>
          <rect x="0" y="0" width="40" height="40" fill="url(#g)"/>
        </svg>"#;
        let surface = render_svg_string(svg, 40, 40).unwrap();
        let top = pixel_at(&surface, 20, 3).unwrap();
        let bottom = pixel_at(&surface, 20, 37).unwrap();
        assert!(top.red() > 180, "top red after rotate, got {top:?}");
        assert!(
            bottom.blue() > 180,
            "bottom blue after rotate, got {bottom:?}"
        );
    }

    #[test]
    fn test_render_svg_in_container_scales() {
        // A 100x100 document rendered into a 100x100 container under a 0.2
        // scale must land in a 20x20 region, not stretch to the canvas.
        use skia_rs_canvas::raster::PixelBuffer;
        let svg = r#"<svg xmlns="http://www.w3.org/2000/svg" width="100" height="100" viewBox="0 0 100 100">
            <rect x="0" y="0" width="100" height="100" fill="red"/>
        </svg>"#;
        let dom = crate::parse_svg(svg).unwrap();
        let mut buffer = PixelBuffer::new(100, 100);
        {
            let mut canvas = Canvas::new_raster(&mut buffer);
            canvas.clear(Color::WHITE);
            canvas.scale(0.2, 0.2);
            render_svg_in_container(&dom, &mut canvas, 100.0, 100.0);
        }
        let surface_pixels = &buffer.pixels;
        let at = |x: i32, y: i32| -> Color {
            let off = usize::try_from(y).unwrap() * 100 * 4 + usize::try_from(x).unwrap() * 4;
            Color::from_argb(
                surface_pixels[off + 3],
                surface_pixels[off],
                surface_pixels[off + 1],
                surface_pixels[off + 2],
            )
        };
        // Inside the 20x20 scaled region.
        assert!(
            at(5, 5).red() > 200,
            "scaled rect present at (5,5): {:?}",
            at(5, 5)
        );
        // Outside it (would be covered if it stretched to full canvas).
        assert!(
            at(50, 50).red() > 240 && at(50, 50).green() > 240,
            "no stretch to canvas: {:?}",
            at(50, 50)
        );
    }

    fn is_red(c: Color) -> bool {
        c.red() > 200 && c.green() < 60 && c.blue() < 60
    }

    fn is_white(c: Color) -> bool {
        c.red() > 240 && c.green() > 240 && c.blue() > 240
    }

    #[test]
    fn test_render_continues_past_text() {
        // The default typeface has no glyph data, so the text itself draws
        // nothing; the walk must nevertheless complete and keep rendering
        // the siblings that follow it.
        let svg = r#"<svg xmlns="http://www.w3.org/2000/svg" width="100" height="40">
            <text x="5" y="25" font-size="14" fill="black">
                hello
            </text>
            <rect x="60" y="0" width="40" height="40" fill="red"/>
        </svg>"#;
        let surface = render_svg_string(svg, 100, 40).unwrap();
        assert!(is_red(pixel_at(&surface, 80, 20).unwrap()));
        assert!(is_white(pixel_at(&surface, 55, 20).unwrap()));
    }

    #[test]
    fn test_use_self_reference_fanout_terminates() {
        // Each level references itself twice: without cycle detection this
        // is 2^64 renders (bounded in depth, not in work).
        let svg = r##"<svg xmlns="http://www.w3.org/2000/svg" width="20" height="20">
          <g id="a"><rect width="20" height="20" fill="red"/><use href="#a"/><use href="#a"/></g>
        </svg>"##;
        let surface = render_svg_string(svg, 20, 20).unwrap();
        assert!(is_red(pixel_at(&surface, 10, 10).unwrap()));
    }

    #[test]
    fn test_use_acyclic_fanout_is_budgeted() {
        // An acyclic "billion laughs": level N references level N+1 twice,
        // 40 levels deep = 2^40 leaf renders without a work budget.
        use std::fmt::Write;
        let mut svg = String::from(
            r#"<svg xmlns="http://www.w3.org/2000/svg" width="20" height="20"><rect width="20" height="20" fill="red"/><defs>"#,
        );
        for i in 0..40 {
            write!(
                svg,
                r##"<g id="l{i}"><use href="#l{next}"/><use href="#l{next}"/></g>"##,
                next = i + 1
            )
            .unwrap();
        }
        svg.push_str(r##"<g id="l40"/></defs><use href="#l0"/></svg>"##);
        let surface = render_svg_string(&svg, 20, 20).unwrap();
        // Content before the bomb still rendered.
        assert!(is_red(pixel_at(&surface, 10, 10).unwrap()));
    }

    #[test]
    fn test_deeply_nested_groups_render_at_limit() {
        // The deepest nesting the parser accepts must render without
        // overflowing the stack.
        let n = MAX_NESTING_DEPTH - 1;
        let svg = format!(
            "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"20\" height=\"20\">{}<rect width=\"20\" height=\"20\" fill=\"red\"/>{}</svg>",
            "<g>".repeat(n),
            "</g>".repeat(n)
        );
        let surface = render_svg_string(&svg, 20, 20).unwrap();
        assert!(is_red(pixel_at(&surface, 10, 10).unwrap()));
    }

    #[test]
    fn test_nested_opacity_layers_are_capped() {
        // 200 nested translucent groups would otherwise hold 200
        // canvas-sized layers at once.
        let n = 200;
        let svg = format!(
            "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"20\" height=\"20\">{}<rect width=\"20\" height=\"20\" fill=\"red\"/>{}</svg>",
            "<g opacity=\"0.999\">".repeat(n),
            "</g>".repeat(n)
        );
        let dom = crate::parse_svg(&svg).unwrap();
        let working = styled_working_copy(&dom);
        let options = SvgRenderOptions::default();
        let ctx = RenderContext::new(&working, &options);
        let mut surface = Surface::new_raster_n32_premul(20, 20).unwrap();
        {
            let mut canvas = surface.canvas();
            canvas.clear(Color::WHITE);
            let before = canvas.save_count();
            render_node(
                &working.root,
                &mut canvas,
                &ctx,
                &PresentationState::initial((20.0, 20.0)),
                0,
                None,
            );
            assert_eq!(canvas.save_count(), before, "saves and layers balanced");
        }
        assert_eq!(ctx.layers.get(), 0);
        // Past MAX_LAYER_DEPTH a translucent group is not drawn (without
        // its layer it would show at full opacity), and the render says so.
        assert!(ctx.cut_short.get());
        assert!(is_white(pixel_at(&surface, 10, 10).unwrap()));
    }

    #[test]
    fn test_zero_opacity_group_draws_nothing() {
        let svg = r#"<svg xmlns="http://www.w3.org/2000/svg" width="20" height="20">
            <g opacity="0"><rect width="20" height="20" fill="red"/></g>
        </svg>"#;
        let surface = render_svg_string(svg, 20, 20).unwrap();
        assert!(is_white(pixel_at(&surface, 10, 10).unwrap()));
    }

    #[test]
    fn test_dash_array_validation() {
        assert_eq!(parse_dash_array("4 2").as_deref(), Some(&[4.0, 2.0][..]));
        assert_eq!(
            parse_dash_array("4,2 , 1").as_deref(),
            Some(&[4.0, 2.0, 1.0][..])
        );
        assert_eq!(parse_dash_array("none"), None);
        assert_eq!(parse_dash_array("0 0"), None);
        // Invalid entries disable dashing instead of reaching DashEffect.
        assert_eq!(parse_dash_array("NaN"), None);
        assert_eq!(parse_dash_array("4 inf"), None);
        assert_eq!(parse_dash_array("4 -2"), None);
        assert_eq!(parse_dash_array("4 bogus"), None);
    }

    #[test]
    fn test_dash_non_finite_offset_and_tiny_period_terminate() {
        // A NaN/inf dash offset used to spin forever looking for the
        // starting interval; a period far below the shape size used to
        // generate dashes without bound. Both now stroke and return.
        for attrs in [
            r#"stroke-dasharray="4" stroke-dashoffset="NaN""#,
            r#"stroke-dasharray="4" stroke-dashoffset="inf""#,
            r#"stroke-dasharray="0.00001""#,
        ] {
            let svg = format!(
                r#"<svg xmlns="http://www.w3.org/2000/svg" width="1000" height="10">
                    <line x1="0" y1="5" x2="1000" y2="5" stroke="black" stroke-width="6" {attrs}/>
                </svg>"#
            );
            let surface = render_svg_string(&svg, 1000, 10).unwrap();
            let mut dark = 0;
            for x in 0..1000 {
                if pixel_at(&surface, x, 5).unwrap().red() < 80 {
                    dark += 1;
                }
            }
            assert!(dark > 400, "stroke drawn for {attrs}: {dark} dark pixels");
        }
    }

    /// Count dark/light transitions along a scanline or column.
    fn count_gaps(surface: &Surface, points: impl Iterator<Item = (i32, i32)>) -> (bool, bool) {
        let mut saw_dark = false;
        let mut saw_light = false;
        for (x, y) in points {
            let c = pixel_at(surface, x, y).unwrap();
            if c.red() < 80 {
                saw_dark = true;
            }
            if c.red() > 220 {
                saw_light = true;
            }
        }
        (saw_dark, saw_light)
    }

    #[test]
    fn test_stroke_dasharray_applies_to_basic_shapes() {
        // rect / rounded rect / circle / ellipse are drawn through native
        // canvas calls that ignore path effects; dashed strokes must still
        // show gaps.
        let shapes = [
            r#"<rect x="5" y="5" width="90" height="90""#,
            r#"<rect x="5" y="5" width="90" height="90" rx="2""#,
            r#"<circle cx="50" cy="5" r="1000" transform="translate(0 1000)""#,
            r#"<ellipse cx="50" cy="5" rx="2000" ry="1000" transform="translate(0 1000)""#,
        ];
        for shape in shapes {
            let svg = format!(
                r#"<svg xmlns="http://www.w3.org/2000/svg" width="100" height="100">
                    {shape} fill="none" stroke="black" stroke-width="4" stroke-dasharray="8 8"/>
                </svg>"#
            );
            let surface = render_svg_string(&svg, 100, 100).unwrap();
            // The top edge of each shape runs (near-)horizontally at y=5.
            let (dark, light) = count_gaps(&surface, (20..80).map(|x| (x, 5)));
            assert!(
                dark && light,
                "dashes on {shape}: dark={dark} light={light}"
            );
        }
    }

    #[test]
    fn test_symbol_renders_only_through_use() {
        let svg = r##"<svg xmlns="http://www.w3.org/2000/svg" width="100" height="20">
          <symbol id="i"><rect width="10" height="20" fill="red"/></symbol>
          <use href="#i" x="50"/>
        </svg>"##;
        let surface = render_svg_string(svg, 100, 20).unwrap();
        assert!(
            is_white(pixel_at(&surface, 5, 10).unwrap()),
            "symbol must not render in place"
        );
        assert!(
            is_red(pixel_at(&surface, 55, 10).unwrap()),
            "symbol renders where it is used"
        );
    }

    #[test]
    fn test_non_rendered_containers_do_not_leak_children() {
        for tag in ["mask", "pattern", "marker", "filter"] {
            let svg = format!(
                r#"<svg xmlns="http://www.w3.org/2000/svg" width="20" height="20">
                    <{tag} id="m"><rect width="20" height="20" fill="red"/></{tag}>
                </svg>"#
            );
            let surface = render_svg_string(&svg, 20, 20).unwrap();
            assert!(
                is_white(pixel_at(&surface, 10, 10).unwrap()),
                "<{tag}> children must not render directly"
            );
        }
        // Unknown wrappers still show their contents.
        let svg = r#"<svg xmlns="http://www.w3.org/2000/svg" width="20" height="20">
            <a><rect width="20" height="20" fill="red"/></a>
        </svg>"#;
        let surface = render_svg_string(svg, 20, 20).unwrap();
        assert!(is_red(pixel_at(&surface, 10, 10).unwrap()));
    }

    #[test]
    fn test_rect_single_radius_rounds_corners() {
        // Only rx given: ry takes the same value, so the corner is cut.
        let svg = r#"<svg xmlns="http://www.w3.org/2000/svg" width="40" height="40">
            <rect width="40" height="40" rx="20" fill="red"/>
        </svg>"#;
        let surface = render_svg_string(svg, 40, 40).unwrap();
        assert!(is_red(pixel_at(&surface, 20, 20).unwrap()));
        assert!(
            is_white(pixel_at(&surface, 1, 1).unwrap()),
            "corner must be rounded off"
        );
    }

    #[test]
    fn test_rect_radii_clamped_independently() {
        // rx far larger than half the width clamps to half the width while
        // ry stays as given (SVG), instead of both scaling down together.
        let rect = SvgRect {
            x: 0.0,
            y: 0.0,
            width: 40.0,
            height: 100.0,
            rx: 500.0,
            ry: 10.0,
        };
        let (rx, ry) = rect_radii(&rect);
        assert!((rx - 20.0).abs() < 0.001 && (ry - 10.0).abs() < 0.001);
        assert!(
            shape_path(&SvgNode::new(SvgNodeKind::Rect(SvgRect {
                width: 0.0,
                ..rect
            })))
            .is_none()
        );
    }

    #[test]
    fn test_empty_clip_path_hides_element() {
        let svg = r#"<svg xmlns="http://www.w3.org/2000/svg" width="20" height="20">
            <clipPath id="c"/>
            <rect width="20" height="20" fill="red" clip-path="url(#c)"/>
        </svg>"#;
        let surface = render_svg_string(svg, 20, 20).unwrap();
        assert!(
            is_white(pixel_at(&surface, 10, 10).unwrap()),
            "an empty clip path clips everything"
        );
    }

    #[test]
    fn test_clip_path_resolves_use() {
        // The Illustrator pattern: the clip geometry is a <use>.
        let svg = r##"<svg xmlns="http://www.w3.org/2000/svg" width="50" height="50">
          <defs>
            <rect id="shape" width="10" height="10"/>
            <clipPath id="c"><use href="#shape" x="20" y="20"/></clipPath>
          </defs>
          <rect width="50" height="50" fill="red" clip-path="url(#c)"/>
        </svg>"##;
        let surface = render_svg_string(svg, 50, 50).unwrap();
        assert!(is_red(pixel_at(&surface, 25, 25).unwrap()), "inside clip");
        assert!(is_white(pixel_at(&surface, 5, 5).unwrap()), "outside clip");
        assert!(
            is_white(pixel_at(&surface, 40, 40).unwrap()),
            "outside clip"
        );
    }

    #[test]
    fn test_clip_path_use_cycle_terminates() {
        let svg = r##"<svg xmlns="http://www.w3.org/2000/svg" width="20" height="20">
          <clipPath id="c"><g id="a"><use href="#a"/><use href="#a"/></g></clipPath>
          <rect width="20" height="20" fill="red" clip-path="url(#c)"/>
        </svg>"##;
        let surface = render_svg_string(svg, 20, 20).unwrap();
        assert!(is_white(pixel_at(&surface, 10, 10).unwrap()));
    }

    #[test]
    fn test_polygon_object_bounding_box_gradient() {
        // Polygon bounds used to be empty, collapsing the gradient.
        let svg = r#"<svg xmlns="http://www.w3.org/2000/svg" width="100" height="20">
          <linearGradient id="g">
            <stop offset="0" stop-color="red"/>
            <stop offset="1" stop-color="blue"/>
          </linearGradient>
          <polygon points="0,0 100,0 100,20 0,20" fill="url(#g)"/>
        </svg>"#;
        let surface = render_svg_string(svg, 100, 20).unwrap();
        let left = pixel_at(&surface, 5, 10).unwrap();
        let right = pixel_at(&surface, 95, 10).unwrap();
        assert!(
            left.red() > 200 && left.blue() < 60,
            "left red, got {left:?}"
        );
        assert!(
            right.blue() > 200 && right.red() < 60,
            "right blue, got {right:?}"
        );
    }

    #[test]
    fn test_zero_area_bbox_gradient_is_not_painted() {
        // objectBoundingBox gradient on a horizontal line: no bbox height,
        // so the stroke is not painted (rather than falling back to black).
        let svg = r#"<svg xmlns="http://www.w3.org/2000/svg" width="20" height="20">
          <linearGradient id="g"><stop offset="0" stop-color="red"/></linearGradient>
          <line x1="0" y1="10" x2="20" y2="10" stroke="url(#g)" stroke-width="10"/>
        </svg>"#;
        let surface = render_svg_string(svg, 20, 20).unwrap();
        assert!(is_white(pixel_at(&surface, 10, 10).unwrap()));
    }

    #[test]
    fn test_user_space_gradient_default_spans_viewport() {
        // No x2: the default 100% is the viewport width in user space, so
        // the middle is a blend rather than already the final stop.
        let svg = r#"<svg xmlns="http://www.w3.org/2000/svg" width="100" height="20">
          <linearGradient id="g" gradientUnits="userSpaceOnUse">
            <stop offset="0" stop-color="red"/>
            <stop offset="1" stop-color="blue"/>
          </linearGradient>
          <rect width="100" height="20" fill="url(#g)"/>
        </svg>"#;
        let surface = render_svg_string(svg, 100, 20).unwrap();
        let mid = pixel_at(&surface, 50, 10).unwrap();
        assert!(
            mid.red() > 60 && mid.blue() > 60,
            "midpoint blends red and blue, got {mid:?}"
        );
        let left = pixel_at(&surface, 3, 10).unwrap();
        assert!(left.red() > 200, "left red, got {left:?}");
    }

    #[test]
    fn test_percentage_root_size_maps_one_to_one() {
        // width/height="100%" with no viewBox: user units are canvas pixels.
        let svg = r#"<svg xmlns="http://www.w3.org/2000/svg" width="100%" height="100%">
            <rect width="50" height="50" fill="red"/>
        </svg>"#;
        let surface = render_svg_string(svg, 200, 200).unwrap();
        assert!(is_red(pixel_at(&surface, 25, 25).unwrap()));
        assert!(
            is_white(pixel_at(&surface, 100, 100).unwrap()),
            "rect must not be magnified to fill the canvas"
        );
    }

    #[test]
    fn test_visibility_is_inherited_and_overridable() {
        let svg = r#"<svg xmlns="http://www.w3.org/2000/svg" width="40" height="20">
            <g visibility="hidden">
                <rect width="20" height="20" fill="red"/>
                <rect x="20" width="20" height="20" fill="red" visibility="visible"/>
            </g>
        </svg>"#;
        let surface = render_svg_string(svg, 40, 20).unwrap();
        assert!(
            is_white(pixel_at(&surface, 10, 10).unwrap()),
            "inherits hidden"
        );
        assert!(
            is_red(pixel_at(&surface, 30, 10).unwrap()),
            "child overrides"
        );

        // display:none removes the subtree regardless of visibility.
        let svg = r#"<svg xmlns="http://www.w3.org/2000/svg" width="20" height="20">
            <g display="none"><rect width="20" height="20" fill="red" visibility="visible"/></g>
        </svg>"#;
        let surface = render_svg_string(svg, 20, 20).unwrap();
        assert!(is_white(pixel_at(&surface, 10, 10).unwrap()));
    }

    #[test]
    fn test_invalid_css_paint_keeps_attribute_value() {
        let svg = r#"<svg xmlns="http://www.w3.org/2000/svg" width="20" height="20">
            <style>/* brand */ rect { /* note */ stroke: none; }</style>
            <rect width="20" height="20" fill="red" style="fill: var(--brand)"/>
        </svg>"#;
        let surface = render_svg_string(svg, 20, 20).unwrap();
        assert!(is_red(pixel_at(&surface, 10, 10).unwrap()));
    }

    #[test]
    fn test_render_single_element_in_container() {
        use skia_rs_canvas::raster::PixelBuffer;
        // Two glyphs in one document; only the requested one is drawn, with
        // its ancestor's transform and inherited fill applied.
        let svg = r#"<svg xmlns="http://www.w3.org/2000/svg">
            <g transform="translate(0 10)" fill="blue">
                <rect id="glyph5" x="0" width="20" height="20" fill="red"/>
                <rect id="glyph6" x="20" width="20" height="20"/>
            </g>
        </svg>"#;
        let dom = crate::parse_svg(svg).unwrap();
        let render = |id: &str| {
            let mut buffer = PixelBuffer::new(40, 40);
            {
                let mut canvas = Canvas::new_raster(&mut buffer);
                canvas.clear(Color::WHITE);
                render_svg_element_in_container(&dom, &mut canvas, 40.0, 40.0, id);
            }
            buffer.pixels
        };
        let at = |pixels: &[u8], x: usize, y: usize| {
            let off = (y * 40 + x) * 4;
            Color::from_argb(
                pixels[off + 3],
                pixels[off],
                pixels[off + 1],
                pixels[off + 2],
            )
        };

        let only6 = render("glyph6");
        assert!(is_white(at(&only6, 10, 20)), "glyph5 must not be drawn");
        let c = at(&only6, 30, 20);
        assert!(c.blue() > 200 && c.red() < 60, "glyph6 blue, got {c:?}");
        assert!(is_white(at(&only6, 30, 5)), "ancestor transform applied");

        // Unknown id: the whole document is rendered.
        let all = render("glyph99");
        assert!(is_red(at(&all, 10, 20)));
        assert!(at(&all, 30, 20).blue() > 200);
    }

    #[test]
    fn test_gradient_inherits_stops_through_href() {
        // The Inkscape layout: stops on a template, geometry on gradients
        // that reference it (here through a two-link chain, and across
        // gradient types). Without inheritance the fill was black.
        let svg = r##"<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" width="100" height="40">
          <defs>
            <linearGradient id="stops">
              <stop offset="0" stop-color="red"/>
              <stop offset="1" stop-color="blue"/>
            </linearGradient>
            <linearGradient id="mid" xlink:href="#stops"/>
            <linearGradient id="lin" href="#mid" gradientUnits="userSpaceOnUse" x1="0" y1="0" x2="100" y2="0"/>
            <radialGradient id="rad" xlink:href="#stops" gradientUnits="userSpaceOnUse" cx="50" cy="30" r="50"/>
          </defs>
          <rect width="100" height="20" fill="url(#lin)"/>
          <rect y="20" width="100" height="20" fill="url(#rad)"/>
        </svg>"##;
        let surface = render_svg_string(svg, 100, 40).unwrap();
        let left = pixel_at(&surface, 3, 10).unwrap();
        let right = pixel_at(&surface, 96, 10).unwrap();
        assert!(
            left.red() > 200 && left.blue() < 60,
            "left red, got {left:?}"
        );
        assert!(
            right.blue() > 200 && right.red() < 60,
            "right blue, got {right:?}"
        );
        let centre = pixel_at(&surface, 50, 30).unwrap();
        let edge = pixel_at(&surface, 2, 30).unwrap();
        assert!(centre.red() > 200, "radial centre red, got {centre:?}");
        assert!(edge.blue() > 200, "radial edge blue, got {edge:?}");
    }

    #[test]
    fn test_gradient_href_cycle_and_dangling_reference_terminate() {
        // a -> b -> a with no stops anywhere, a self reference and a
        // dangling reference: all unresolvable, so the fallback colour
        // paints (and the walk terminates).
        let svg = r##"<svg xmlns="http://www.w3.org/2000/svg" width="60" height="20">
          <linearGradient id="a" href="#b"/>
          <linearGradient id="b" href="#a"/>
          <linearGradient id="self" href="#self"/>
          <linearGradient id="dangling" href="#nowhere"/>
          <rect width="20" height="20" fill="url(#a) red"/>
          <rect x="20" width="20" height="20" fill="url(#self) red"/>
          <rect x="40" width="20" height="20" fill="url(#dangling) red"/>
        </svg>"##;
        let surface = render_svg_string(svg, 60, 20).unwrap();
        for x in [10, 30, 50] {
            assert!(is_red(pixel_at(&surface, x, 10).unwrap()), "x = {x}");
        }
    }

    #[test]
    fn test_duplicate_id_resolves_to_first_element() {
        let svg = r##"<svg xmlns="http://www.w3.org/2000/svg" width="20" height="20">
          <defs>
            <rect id="dup" width="20" height="20" fill="red"/>
            <rect id="dup" width="20" height="20" fill="blue"/>
          </defs>
          <use href="#dup"/>
        </svg>"##;
        let surface = render_svg_string(svg, 20, 20).unwrap();
        assert!(is_red(pixel_at(&surface, 10, 10).unwrap()));
    }
    // ---- Final-review regressions ----------------------------------------

    const DEMO_TTF: &[u8] = include_bytes!("../../skia-rs-text/tests/fixtures/demo.ttf");

    /// A `data:` URI holding a PNG of `width` x `height` whose pixel at
    /// `(x, y)` is `color(x, y)` (RGB, opaque).
    fn png_uri(width: i32, height: i32, color: impl Fn(i32, i32) -> [u8; 3]) -> String {
        use skia_rs_codec::ImageEncoder;
        let mut pixels = Vec::new();
        for y in 0..height {
            for x in 0..width {
                let [r, g, b] = color(x, y);
                pixels.extend_from_slice(&[r, g, b, 255]);
            }
        }
        let info = skia_rs_codec::ImageInfo::new(
            width,
            height,
            skia_rs_core::ColorType::Rgba8888,
            skia_rs_core::AlphaType::Opaque,
        );
        let image =
            Image::from_raster_data_owned(info, pixels, usize::try_from(width).unwrap() * 4)
                .unwrap();
        let png = skia_rs_codec::PngEncoder::new()
            .encode_bytes(&image)
            .unwrap();
        format!("data:image/png;base64,{}", STANDARD.encode(png))
    }

    fn doc(body: &str) -> String {
        format!(
            "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"100\" height=\"100\">{body}</svg>"
        )
    }

    fn is_blue(c: Color) -> bool {
        c.blue() > 200 && c.red() < 60 && c.green() < 60
    }

    /// Pixels of `surface` that are not (near) white: count and bounding
    /// box `(min_x, min_y, max_x, max_y)`.
    fn ink(surface: &Surface) -> (usize, (i32, i32, i32, i32)) {
        let mut count = 0;
        let mut bounds = (i32::MAX, i32::MAX, i32::MIN, i32::MIN);
        for y in 0..surface.height() {
            for x in 0..surface.width() {
                if !is_white(pixel_at(surface, x, y).unwrap()) {
                    count += 1;
                    bounds = (
                        bounds.0.min(x),
                        bounds.1.min(y),
                        bounds.2.max(x),
                        bounds.3.max(y),
                    );
                }
            }
        }
        (count, bounds)
    }

    /// Walk `svg` on a white `width` x `height` surface, giving `prepare`
    /// the render context before the walk and `inspect` after it.
    fn walk_with_context(
        svg: &str,
        width: i32,
        height: i32,
        prepare: impl FnOnce(&RenderContext<'_>),
        inspect: impl FnOnce(&RenderContext<'_>, &Canvas<'_>),
    ) -> Surface {
        let dom = crate::parse_svg(svg).unwrap();
        let working = styled_working_copy(&dom);
        let options = SvgRenderOptions::default();
        let ctx = RenderContext::new(&working, &options);
        prepare(&ctx);
        let mut surface = Surface::new_raster_n32_premul(width, height).unwrap();
        {
            let mut canvas = surface.canvas();
            canvas.clear(Color::WHITE);
            let before = canvas.save_count();
            let viewport = Rect::from_xywh(0.0, 0.0, scalar_from(width), scalar_from(height));
            let view_box = working.get_view_box();
            walk_dom(&working, &mut canvas, viewport, view_box, None, &ctx);
            assert_eq!(canvas.save_count(), before, "saves and layers balanced");
            inspect(&ctx, &canvas);
        }
        surface
    }

    fn scalar_from(v: i32) -> Scalar {
        skia_rs_core::cast::scalar_from_i32(v)
    }

    /// `fan_out`^`levels` instantiations of the element with id `l0`.
    fn use_tree(levels: usize, fan_out: usize) -> String {
        use std::fmt::Write;
        let mut out = String::new();
        for level in 1..=levels {
            write!(out, "<g id=\"l{level}\">").unwrap();
            for _ in 0..fan_out {
                write!(out, "<use href=\"#l{}\"/>", level - 1).unwrap();
            }
            out.push_str("</g>");
        }
        out
    }

    #[test]
    fn test_image_preserve_aspect_ratio() {
        // 4x2 picture, left half red, right half blue, in a 100x100 box.
        let wide = png_uri(4, 2, |x, _| if x < 2 { [255, 0, 0] } else { [0, 0, 255] });
        let draw = |attrs: &str| {
            let svg = doc(&format!(
                "<image width=\"100\" height=\"100\" {attrs} href=\"{wide}\"/>"
            ));
            render_svg_string(&svg, 100, 100).unwrap()
        };
        let at = |s: &Surface, x, y| pixel_at(s, x, y).unwrap();

        // Default `xMidYMid meet`: scaled x25 to 100x50, centred vertically.
        for attrs in [
            "",
            "preserveAspectRatio=\"xMidYMid\"",
            "preserveAspectRatio=\"xMinYMid meet\"",
        ] {
            let s = draw(attrs);
            assert!(is_white(at(&s, 50, 10)), "{attrs}: above the picture");
            assert!(is_white(at(&s, 50, 90)), "{attrs}: below the picture");
            assert!(is_red(at(&s, 25, 50)), "{attrs}");
            assert!(is_blue(at(&s, 75, 50)), "{attrs}");
            assert!(is_red(at(&s, 25, 30)) && is_blue(at(&s, 75, 70)), "{attrs}");
        }
        let s = draw("preserveAspectRatio=\"xMidYMin\"");
        assert!(is_red(at(&s, 25, 5)) && is_white(at(&s, 25, 60)));
        let s = draw("preserveAspectRatio=\"xMidYMax meet\"");
        assert!(is_blue(at(&s, 75, 95)) && is_white(at(&s, 75, 40)));

        // `none`: stretched to the whole box.
        let s = draw("preserveAspectRatio=\"none\"");
        assert!(is_red(at(&s, 25, 5)) && is_blue(at(&s, 75, 95)));

        // `slice`: scaled x50 to 200x100 and cropped to the box.
        let s = draw("preserveAspectRatio=\"xMidYMid slice\"");
        assert!(is_red(at(&s, 25, 5)) && is_blue(at(&s, 75, 95)));
        let s = draw("preserveAspectRatio=\"xMinYMid slice\"");
        assert!(
            is_red(at(&s, 25, 50)) && is_red(at(&s, 75, 50)),
            "left half only"
        );
        let s = draw("preserveAspectRatio=\"xMaxYMin slice\"");
        assert!(
            is_blue(at(&s, 25, 50)) && is_blue(at(&s, 75, 50)),
            "right half only"
        );

        // `slice` never paints outside the element's rectangle.
        let svg = doc(&format!(
            "<image x=\"25\" y=\"25\" width=\"50\" height=\"50\" \
             preserveAspectRatio=\"xMidYMid slice\" href=\"{wide}\"/>"
        ));
        let s = render_svg_string(&svg, 100, 100).unwrap();
        assert!(is_white(at(&s, 10, 50)) && is_white(at(&s, 90, 50)));
        assert!(is_red(at(&s, 30, 50)) && is_blue(at(&s, 70, 50)));

        // A tall picture aligns horizontally.
        let tall = png_uri(2, 4, |_, _| [255, 0, 0]);
        let draw_tall = |align: &str| {
            let svg = doc(&format!(
                "<image width=\"100\" height=\"100\" preserveAspectRatio=\"{align}\" href=\"{tall}\"/>"
            ));
            render_svg_string(&svg, 100, 100).unwrap()
        };
        let s = draw_tall("xMinYMid");
        assert!(is_red(at(&s, 25, 50)) && is_white(at(&s, 75, 50)));
        let s = draw_tall("xMaxYMid");
        assert!(is_white(at(&s, 25, 50)) && is_red(at(&s, 75, 50)));
        let s = draw_tall("xMidYMid");
        assert!(is_white(at(&s, 10, 50)) && is_red(at(&s, 50, 50)) && is_white(at(&s, 90, 50)));

        // Without width/height the picture is drawn at its own size.
        let svg = doc(&format!("<image x=\"10\" y=\"10\" href=\"{wide}\"/>"));
        let s = render_svg_string(&svg, 100, 100).unwrap();
        assert!(is_red(at(&s, 10, 10)) && is_blue(at(&s, 13, 11)) && is_white(at(&s, 16, 10)));
    }

    #[test]
    fn test_nested_svg_establishes_viewport() {
        let at = |body: &str, x, y| {
            pixel_at(&render_svg_string(&doc(body), 100, 100).unwrap(), x, y).unwrap()
        };
        // Position, size and viewBox scaling.
        let nested = "<svg x=\"50\" y=\"50\" width=\"50\" height=\"50\" viewBox=\"0 0 10 10\">\
                      <rect width=\"10\" height=\"10\" fill=\"red\"/></svg>";
        assert!(is_white(at(nested, 5, 5)));
        assert!(is_white(at(nested, 45, 45)));
        assert!(is_red(at(nested, 55, 55)) && is_red(at(nested, 95, 95)));

        // Overflow is hidden by default, visible on request.
        let clipped = "<svg x=\"10\" y=\"10\" width=\"20\" height=\"20\">\
                       <rect width=\"100\" height=\"100\" fill=\"red\"/></svg>";
        assert!(is_red(at(clipped, 15, 15)) && is_white(at(clipped, 40, 40)));
        assert!(
            is_white(at(clipped, 5, 5)),
            "content starts at the viewport origin"
        );
        let visible = clipped.replace("<svg ", "<svg overflow=\"visible\" ");
        assert!(is_red(at(&visible, 40, 40)) && is_white(at(&visible, 5, 5)));

        // Percentages resolve against the enclosing viewport; the default
        // size is 100% x 100%.
        let percent = "<svg x=\"50%\" width=\"50%\"><rect width=\"100%\" height=\"100%\" fill=\"red\"/></svg>";
        assert!(is_white(at(percent, 25, 50)) && is_red(at(percent, 75, 5)));
        assert!(is_red(at(percent, 95, 95)));

        // preserveAspectRatio of the nested element.
        let fit = "<svg width=\"50\" height=\"50\" viewBox=\"0 0 10 20\">\
                   <rect width=\"10\" height=\"20\" fill=\"red\"/></svg>";
        assert!(is_white(at(fit, 5, 25)) && is_red(at(fit, 25, 25)) && is_white(at(fit, 45, 25)));
        let stretched = fit.replace("<svg ", "<svg preserveAspectRatio=\"none\" ");
        assert!(is_red(at(&stretched, 5, 25)) && is_red(at(&stretched, 45, 45)));
        assert!(is_white(at(&stretched, 55, 25)));

        // Nesting composes; an element with no area renders nothing.
        let twice = "<svg x=\"20\" y=\"20\" width=\"60\" height=\"60\" viewBox=\"0 0 6 6\">\
                     <svg x=\"3\" y=\"3\" width=\"3\" height=\"3\" viewBox=\"0 0 1 1\">\
                     <rect width=\"1\" height=\"1\" fill=\"red\"/></svg></svg>";
        assert!(is_white(at(twice, 40, 40)) && is_red(at(twice, 60, 60)));
        assert!(is_white(at(twice, 85, 85)));
        let empty = "<svg width=\"0\" height=\"50\"><rect width=\"100\" height=\"100\" fill=\"red\"/></svg>";
        assert!(is_white(at(empty, 10, 10)));
        let bad_box =
            "<svg viewBox=\"0 0 0 10\"><rect width=\"100\" height=\"100\" fill=\"red\"/></svg>";
        assert!(is_white(at(bad_box, 10, 10)));

        // The root element is unaffected by the nested-viewport path.
        let root = "<rect width=\"100\" height=\"100\" fill=\"red\"/>";
        assert!(is_red(at(root, 99, 99)));
    }

    #[test]
    fn test_symbol_view_box_establishes_viewport() {
        let symbol = "<symbol id=\"s\" viewBox=\"0 0 10 10\">\
                      <rect width=\"10\" height=\"10\" fill=\"red\"/>\
                      <rect x=\"10\" width=\"10\" height=\"10\" fill=\"blue\"/></symbol>";
        let at = |uses: &str, x, y| {
            let svg = doc(&format!("{symbol}{uses}"));
            pixel_at(&render_svg_string(&svg, 100, 100).unwrap(), x, y).unwrap()
        };
        // Sized by the <use>: the 10x10 viewBox fills 40x40 at (20, 20) and
        // what lies outside it (the blue rect) is clipped.
        let sized = "<use href=\"#s\" x=\"20\" y=\"20\" width=\"40\" height=\"40\"/>";
        assert!(is_red(at(sized, 25, 25)) && is_red(at(sized, 55, 55)));
        assert!(is_white(at(sized, 65, 40)) && is_white(at(sized, 10, 10)));
        // Without a size the symbol's viewport is 100% of the enclosing one.
        let auto_sized = "<use href=\"#s\" x=\"20\" y=\"20\"/>";
        assert!(is_red(at(auto_sized, 95, 95)) && is_white(at(auto_sized, 10, 10)));
        // The symbol's own width/height apply when the <use> gives none.
        let own = symbol.replace("<symbol ", "<symbol width=\"20\" height=\"20\" ");
        let svg = doc(&format!("{own}<use href=\"#s\"/>"));
        let s = render_svg_string(&svg, 100, 100).unwrap();
        assert!(is_red(pixel_at(&s, 15, 15).unwrap()) && is_white(pixel_at(&s, 25, 15).unwrap()));
        // A non-uniform box is fitted (meet), not stretched.
        let wide = "<use href=\"#s\" width=\"100\" height=\"50\"/>";
        assert!(is_white(at(wide, 10, 25)) && is_red(at(wide, 50, 25)));
        // The clip is the viewport rectangle, not the viewBox: the blue
        // rect beside the box shows in the letterbox margin.
        assert!(is_blue(at(wide, 90, 25)));
    }

    /// Text in a translucent group, whose layer is a band along its line,
    /// shows all its ink.
    #[test]
    fn test_translucent_text_keeps_its_ink() {
        let options = SvgRenderOptions::new()
            .with_default_typeface(Arc::new(Typeface::from_data(DEMO_TTF.to_vec()).unwrap()));
        let draw =
            |body: &str| render_svg_string_with_options(&doc(body), 100, 100, &options).unwrap();
        let text = "<text x=\"-20\" y=\"70\" font-size=\"50\" fill=\"red\" stroke=\"red\" \
                    stroke-width=\"4\">AWA</text>";
        let solid = ink(&draw(text));
        let translucent = ink(&draw(&format!("<g opacity=\"0.5\">{text}</g>")));
        assert!(solid.0 > 100);
        assert_eq!(solid, translucent);
    }

    #[test]
    fn test_text_needs_a_font_and_renders_with_one() {
        let options = SvgRenderOptions::new()
            .with_default_typeface(Arc::new(Typeface::from_data(DEMO_TTF.to_vec()).unwrap()));
        let draw = |text: &str, options: &SvgRenderOptions| {
            render_svg_string_with_options(&doc(text), 100, 100, options).unwrap()
        };
        let a = "<text x=\"10\" y=\"80\" font-size=\"60\" fill=\"red\">A</text>";

        // No font: nothing is drawn (documented), with every entry point.
        assert_eq!(ink(&draw(a, &SvgRenderOptions::default())).0, 0);
        assert_eq!(ink(&render_svg_string(&doc(a), 100, 100).unwrap()).0, 0);

        // With a font the glyph is filled in the requested color, above
        // the baseline and to the right of x.
        let surface = draw(a, &options);
        let (count, (min_x, min_y, max_x, max_y)) = ink(&surface);
        assert!(count > 100, "glyph has ink: {count} pixels");
        assert!(min_x >= 9 && max_y <= 81, "x/y honoured: {min_x}, {max_y}");
        assert!(
            min_y >= 20,
            "one em of 60 above the baseline at most: {min_y}"
        );
        let mut reds = 0;
        for y in min_y..=max_y {
            for x in min_x..=max_x {
                if is_red(pixel_at(&surface, x, y).unwrap()) {
                    reds += 1;
                }
            }
        }
        assert!(reds > 50, "filled red: {reds}");
        let (width, height) = (max_x - min_x, max_y - min_y);

        // font-size scales the glyph.
        let half = draw(
            "<text x=\"10\" y=\"80\" font-size=\"30\" fill=\"red\">A</text>",
            &options,
        );
        let (_, (hx0, hy0, hx1, hy1)) = ink(&half);
        assert!(
            (hx1 - hx0 - width / 2).abs() <= 2,
            "{} vs {width}",
            hx1 - hx0
        );
        assert!(
            (hy1 - hy0 - height / 2).abs() <= 2,
            "{} vs {height}",
            hy1 - hy0
        );

        // text-anchor moves the run by its advance.
        let anchored = |anchor: &str| {
            let svg = format!(
                "<text x=\"50\" y=\"80\" font-size=\"30\" text-anchor=\"{anchor}\">AA</text>"
            );
            ink(&draw(&svg, &options)).1
        };
        let (start, middle, end) = (anchored("start"), anchored("middle"), anchored("end"));
        assert!(start.0 >= 49, "start: ink begins at x: {start:?}");
        assert!(end.2 <= 51, "end: ink stops at x: {end:?}");
        let advance = start.0 - end.0;
        assert!(advance > 20, "two glyphs wide: {advance}");
        assert!(
            (start.0 - middle.0 - advance / 2).abs() <= 1,
            "{start:?} {middle:?}"
        );
        // Two glyphs are wider than one.
        let one = ink(&draw(
            "<text x=\"50\" y=\"80\" font-size=\"30\">A</text>",
            &options,
        ))
        .1;
        assert!(start.2 - start.0 > (one.2 - one.0) * 3 / 2);

        // Default white-space handling: collapsed and trimmed.
        let collapsed = draw(
            "<text x=\"5\" y=\"80\" font-size=\"20\">\n    A \t  A\n  </text>",
            &options,
        );
        let plain = draw(
            "<text x=\"5\" y=\"80\" font-size=\"20\">A A</text>",
            &options,
        );
        assert!(ink(&plain).0 > 0);
        assert_eq!(collapsed.pixels(), plain.pixels());

        // Stroke-only text draws an outline: ink, but a hollow glyph.
        let outlined = draw(
            "<text x=\"10\" y=\"80\" font-size=\"60\" fill=\"none\" stroke=\"blue\">A</text>",
            &options,
        );
        let (outline_count, _) = ink(&outlined);
        assert!(outline_count > 50);

        // CSS font-size applies as well.
        let styled = draw(
            "<style>text{font-size:30px;fill:red}</style><text x=\"10\" y=\"80\">A</text>",
            &options,
        );
        assert_eq!(ink(&styled).1, ink(&half).1);
    }

    #[test]
    fn test_text_font_family_is_matched_through_the_font_manager() {
        /// Knows one family, "Demo".
        struct OneFamily(Arc<Typeface>);
        impl FontMgr for OneFamily {
            fn count_families(&self) -> usize {
                1
            }
            fn family_name(&self, index: usize) -> Option<String> {
                (index == 0).then(|| "Demo".to_string())
            }
            fn create_style_set(&self, _: &str) -> Option<Box<dyn skia_rs_text::FontStyleSet>> {
                None
            }
            fn match_family_style(&self, family: &str, _: FontStyle) -> Option<Arc<Typeface>> {
                (family == "Demo").then(|| Arc::clone(&self.0))
            }
            fn match_family_style_character(
                &self,
                _: &str,
                _: FontStyle,
                _: &[&str],
                _: char,
            ) -> Option<Arc<Typeface>> {
                None
            }
            fn make_from_data(&self, _: &[u8], _: i32) -> Option<Arc<Typeface>> {
                None
            }
            fn make_from_file(&self, _: &str, _: i32) -> Option<Arc<Typeface>> {
                None
            }
        }
        let typeface = Arc::new(Typeface::from_data(DEMO_TTF.to_vec()).unwrap());
        let options = SvgRenderOptions::new().with_font_mgr(Arc::new(OneFamily(typeface)));
        let inked = |family: &str| {
            let svg = doc(&format!(
                "<text x=\"10\" y=\"80\" font-size=\"60\" font-family=\"{family}\">A</text>"
            ));
            ink(&render_svg_string_with_options(&svg, 100, 100, &options).unwrap()).0
        };
        assert!(inked("Demo") > 100);
        assert!(
            inked("Missing, 'Demo', serif") > 100,
            "list is tried in order"
        );
        assert_eq!(inked("Missing"), 0, "no match and no default typeface");
        assert!(format!("{options:?}").contains("FontMgr"));
    }

    /// An `<image>` is decoded once per render however often `<use>`
    /// instantiates it (it used to be decoded on every visit), against a
    /// budget of decoded pixels charged before decoding.
    #[test]
    fn test_image_is_decoded_once_and_budgeted() {
        let uri = png_uri(64, 64, |_, _| [255, 0, 0]);
        let svg = doc(&format!(
            "<defs><image id=\"l0\" width=\"10\" height=\"10\" href=\"{uri}\"/>{}</defs>\
             <use href=\"#l3\"/>",
            use_tree(3, 10)
        ));
        let surface = walk_with_context(
            &svg,
            100,
            100,
            |_| {},
            |ctx, _| {
                assert_eq!(ctx.images.borrow().len(), 1);
                assert_eq!(
                    MAX_IMAGE_PIXELS - ctx.image_pixels.get(),
                    64 * 64,
                    "1000 instantiations, one decode"
                );
                assert!(ctx.budget.get() > 0, "small draws fit the node budget");
            },
        );
        assert!(is_red(pixel_at(&surface, 5, 5).unwrap()));

        // A picture larger than the remaining budget is not decoded.
        let surface = walk_with_context(
            &svg,
            100,
            100,
            |ctx| ctx.image_pixels.set(64 * 64 - 1),
            |ctx, _| {
                assert_eq!(ctx.image_pixels.get(), 64 * 64 - 1, "nothing charged");
                assert_eq!(
                    ctx.images.borrow().values().filter(|i| i.is_some()).count(),
                    0
                );
            },
        );
        assert!(is_white(pixel_at(&surface, 5, 5).unwrap()));

        // Instantiated draws are charged by the area they cover, so a
        // fan-out of canvas-filling images stops at the node budget.
        let svg = doc(&format!(
            "<defs><image id=\"l0\" width=\"100\" height=\"100\" href=\"{uri}\"/>{}</defs>\
             <use href=\"#l3\"/>",
            use_tree(3, 10)
        ));
        walk_with_context(
            &svg,
            2000,
            2000,
            |ctx| ctx.budget.set(100_000),
            |ctx, _| assert_eq!(ctx.budget.get(), 0, "stopped at the budget"),
        );
    }

    /// Opacity layers are sized to their content and charged by area.
    #[test]
    fn test_opacity_layers_are_content_sized_and_budgeted() {
        let group = "<g id=\"l0\" opacity=\"0.5\"><rect width=\"1\" height=\"1\" fill=\"red\"/>\
                     <rect width=\"1\" height=\"1\" fill=\"red\"/></g>";
        let svg = format!(
            "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"500\" height=\"500\">\
             <defs>{group}{}</defs><use href=\"#l3\"/></svg>",
            use_tree(3, 10)
        );
        let surface = walk_with_context(
            &svg,
            500,
            500,
            |_| {},
            |ctx, _| {
                let spent = MAX_LAYER_PIXELS - ctx.layer_pixels.get();
                // 1000 layers of a 1x1 rect (plus stroke slack): tiny, where
                // a canvas-sized layer each would be 250M pixels.
                assert!(spent > 0 && spent <= 1000 * 64, "{spent} layer pixels");
                assert_eq!(ctx.layers.get(), 0);
            },
        );
        // Group compositing still happened: the two overlapping rects
        // blend once (pink), not twice.
        let c = pixel_at(&surface, 0, 0).unwrap();
        assert!(c.red() > 240 && c.green() < 10, "drawn 1000 times: {c:?}");

        // A single translucent group over white: 50% red exactly once.
        let single = doc(
            "<g opacity=\"0.5\"><rect x=\"10\" y=\"10\" width=\"30\" height=\"30\" fill=\"red\" \
             stroke=\"red\" stroke-width=\"10\"/>\
             <rect x=\"20\" y=\"20\" width=\"30\" height=\"30\" fill=\"red\"/></g>",
        );
        let check = |surface: &Surface| {
            for (x, y) in [(6, 6), (25, 25), (45, 45), (44, 12)] {
                let c = pixel_at(surface, x, y).unwrap();
                assert!(
                    c.red() > 240 && (120..=135).contains(&c.green()),
                    "({x},{y}) composited once, stroke included: {c:?}"
                );
            }
            assert!(is_white(pixel_at(surface, 70, 70).unwrap()));
        };
        check(&walk_with_context(
            &single,
            100,
            100,
            |_| {},
            |ctx, _| {
                let spent = MAX_LAYER_PIXELS - ctx.layer_pixels.get();
                assert!(
                    (40 * 40..100 * 100).contains(&spent),
                    "content-sized: {spent}"
                );
            },
        ));

        // Content reached through <use> is bounded too: 40x30 plus slack.
        let used = doc(
            "<defs><rect id=\"r\" width=\"30\" height=\"30\" fill=\"red\"/></defs>\
             <g opacity=\"0.5\"><use href=\"#r\"/><use href=\"#r\" x=\"10\"/></g>",
        );
        walk_with_context(
            &used,
            100,
            100,
            |_| {},
            |ctx, _| {
                let spent = MAX_LAYER_PIXELS - ctx.layer_pixels.get();
                assert!(
                    (40 * 30..50 * 40).contains(&spent),
                    "content-sized: {spent}"
                );
            },
        );

        // Content that cannot be bounded cheaply (a <symbol> whose viewport
        // does not clip) gets a layer the size of the clip — here the whole
        // canvas — and is charged for it.
        let unbounded = doc(
            "<defs><symbol id=\"r\" overflow=\"visible\" width=\"30\" height=\"30\">\
             <rect width=\"30\" height=\"30\" fill=\"red\"/></symbol></defs>\
             <g opacity=\"0.5\"><use href=\"#r\"/><use href=\"#r\" x=\"10\"/></g>",
        );
        let surface = walk_with_context(
            &unbounded,
            100,
            100,
            |_| {},
            |ctx, _| assert_eq!(MAX_LAYER_PIXELS - ctx.layer_pixels.get(), 100 * 100),
        );
        let c = pixel_at(&surface, 20, 20).unwrap();
        assert!(
            (120..=135).contains(&c.green()),
            "overlap blended once: {c:?}"
        );

        // Over budget: no layer is opened and the group is not drawn (it
        // would show at full opacity without one), saves balanced, and the
        // render reports it.
        let surface = walk_with_context(
            &unbounded,
            100,
            100,
            |ctx| ctx.layer_pixels.set(100 * 100 - 1),
            |ctx, _| {
                assert_eq!(ctx.layer_pixels.get(), 100 * 100 - 1);
                assert!(ctx.cut_short.get());
            },
        );
        assert!(is_white(pixel_at(&surface, 20, 20).unwrap()));
    }

    /// Layer pixels spent by a walk of `svg` on a `size`-square canvas, and
    /// whether it was cut short.
    fn layer_pixels_spent(svg: &str, size: i32) -> (u64, bool) {
        let mut out = (0, false);
        walk_with_context(
            svg,
            size,
            size,
            |_| {},
            |ctx, _| {
                out = (
                    MAX_LAYER_PIXELS - ctx.layer_pixels.get(),
                    ctx.cut_short.get(),
                );
            },
        );
        out
    }

    /// The opacity layer of an element whose content is an instantiated
    /// `<symbol>`, a nested `<svg>`, text or a filtered element is bounded
    /// by the viewport, the line of text or the filter region; it used to
    /// be the size of the clip, so that 40 small icons on a large canvas
    /// exhausted [`MAX_LAYER_PIXELS`] and most of them were not drawn.
    #[test]
    fn test_viewport_text_and_filter_layers_are_bounded() {
        use std::fmt::Write;
        let mut icons = String::new();
        for i in 0..40 {
            write!(
                icons,
                "<use href=\"#s\" x=\"{}\" width=\"20\" height=\"20\" opacity=\"0.5\"/>",
                i * 25
            )
            .unwrap();
        }
        let svg = format!(
            "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"2000\" height=\"2000\">\
             <defs><symbol id=\"s\" viewBox=\"0 0 4 4\"><rect width=\"4\" height=\"4\" fill=\"red\"/>\
             <rect width=\"2\" height=\"2\" fill=\"red\"/></symbol></defs>{icons}</svg>"
        );
        let surface = walk_with_context(
            &svg,
            2000,
            2000,
            |_| {},
            |ctx, _| {
                let spent = MAX_LAYER_PIXELS - ctx.layer_pixels.get();
                assert!(spent <= 40 * 25 * 25, "{spent} layer pixels");
                assert!(!ctx.cut_short.get());
            },
        );
        for i in [0, 39] {
            let c = pixel_at(&surface, i * 25 + 15, 15).unwrap();
            assert!(
                (120..=135).contains(&c.green()),
                "icon {i} drawn at half opacity: {c:?}"
            );
        }

        // A nested <svg> in a translucent group: its viewport.
        let nested = "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"1000\" height=\"1000\">\
             <g opacity=\"0.5\"><svg x=\"10\" y=\"10\" width=\"20\" height=\"20\" viewBox=\"0 0 1 1\">\
             <rect width=\"100\" height=\"100\" fill=\"red\"/></svg></g></svg>";
        let (spent, cut) = layer_pixels_spent(nested, 1000);
        assert!((20 * 20..=22 * 22).contains(&spent) && !cut, "{spent}");

        // Text: a band a few ems high across the clip, not the whole clip.
        let text = "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"1000\" height=\"1000\">\
             <g opacity=\"0.5\"><text x=\"10\" y=\"500\" font-size=\"10\">Hi</text>\
             <rect y=\"495\" width=\"1\" height=\"1\"/></g></svg>";
        let (spent, cut) = layer_pixels_spent(text, 1000);
        assert!(spent > 0 && spent <= 1000 * 100 && !cut, "{spent}");

        // A filtered element: its filter region.
        let filtered = "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"1000\" height=\"1000\">\
             <defs><filter id=\"f\" filterUnits=\"userSpaceOnUse\" x=\"0\" y=\"0\" width=\"40\" height=\"30\">\
             <feGaussianBlur stdDeviation=\"2\"/></filter></defs>\
             <g opacity=\"0.5\"><rect width=\"10\" height=\"10\" filter=\"url(#f)\"/>\
             <rect width=\"1\" height=\"1\"/></g></svg>";
        let (spent, cut) = layer_pixels_spent(filtered, 1000);
        assert!((40 * 30..=42 * 32).contains(&spent) && !cut, "{spent}");
    }

    /// A dashed stroke is dashed along its outline; every dashed stroke of
    /// a document is (there is no per-document dash cap).
    #[test]
    fn test_dashes_follow_the_outline() {
        // 100 units of line, dash 10 / gap 10: five dashes, five periods.
        let dashed = doc(
            "<line x1=\"0\" y1=\"50\" x2=\"100\" y2=\"50\" stroke=\"red\" stroke-width=\"10\" \
             stroke-dasharray=\"10\"/>",
        );
        let surface = walk_with_context(&dashed, 100, 100, |_| {}, |_, _| {});
        assert!(is_red(pixel_at(&surface, 5, 50).unwrap()));
        assert!(is_white(pixel_at(&surface, 15, 50).unwrap()));

        // Many dashed lines, each charged its dashes; all are dashed.
        let one = draw_cost_spent(&doc(&dashed_lines(1))).0;
        let (many, cut) = draw_cost_spent(&doc(&dashed_lines(10)));
        assert!(!cut && many >= 10 * (one - 1), "{one} {many}");
        assert!(one > 5 * DASH_COST, "{one}");
    }

    fn dashed_lines(count: usize) -> String {
        "<line x1=\"0\" y1=\"50\" x2=\"100\" y2=\"50\" stroke=\"red\" stroke-dasharray=\"10\"/>"
            .repeat(count)
    }

    /// Geometry instantiated through `<use>` is charged by its size, so a
    /// reference fan-out cannot multiply a large path past the node budget.
    #[test]
    fn test_use_fan_out_charges_geometry() {
        let mut d = String::from("M0 0");
        for i in 0..399 {
            use std::fmt::Write;
            write!(d, "L{} {}", i % 90, (i * 7) % 90).unwrap();
        }
        let svg = doc(&format!(
            "<defs><path id=\"l0\" d=\"{d}\" fill=\"red\"/>{}</defs><use href=\"#l2\"/>",
            use_tree(2, 5)
        ));
        let direct = doc(&format!("<path d=\"{d}\" fill=\"red\"/>"));
        // Drawn directly, a path costs its node visit only.
        walk_with_context(
            &direct,
            100,
            100,
            |_| {},
            |ctx, _| assert!(MAX_RENDER_NODES - ctx.budget.get() <= 4),
        );
        // 25 instantiations of 400 points: 10 000 units, plus the visits.
        walk_with_context(
            &svg,
            100,
            100,
            |_| {},
            |ctx, _| {
                let spent = MAX_RENDER_NODES - ctx.budget.get();
                assert!((10_000..10_100).contains(&spent), "{spent}");
            },
        );
        // With less budget than that the render stops when it is gone,
        // after drawing what it covered.
        let surface = walk_with_context(
            &svg,
            100,
            100,
            |ctx| ctx.budget.set(4_100),
            |ctx, _| assert_eq!(ctx.budget.get(), 0),
        );
        assert!(ink(&surface).0 > 0);
    }

    #[test]
    fn test_degenerate_gradients_paint_the_last_stop() {
        let stops =
            "<stop offset=\"0\" stop-color=\"#f00\"/><stop offset=\"1\" stop-color=\"#00f\"/>";
        let at = |gradient: &str, x, y| {
            let svg = doc(&format!(
                "<defs>{gradient}</defs><rect width=\"100\" height=\"100\" fill=\"url(#g) lime\"/>"
            ));
            pixel_at(&render_svg_string(&svg, 100, 100).unwrap(), x, y).unwrap()
        };
        let zero_vector =
            format!("<linearGradient id=\"g\" x1=\"0.5\" x2=\"0.5\">{stops}</linearGradient>");
        assert!(is_blue(at(&zero_vector, 5, 50)) && is_blue(at(&zero_vector, 95, 50)));
        let zero_radius = format!("<radialGradient id=\"g\" r=\"0\">{stops}</radialGradient>");
        assert!(is_blue(at(&zero_radius, 50, 50)) && is_blue(at(&zero_radius, 5, 5)));
        // The last stop's opacity is kept.
        let translucent = "<linearGradient id=\"g\" x1=\"1\" x2=\"1\"><stop offset=\"0\" stop-color=\"#f00\"/>\
                           <stop offset=\"1\" stop-color=\"#00f\" stop-opacity=\"0.5\"/></linearGradient>";
        let c = at(translucent, 50, 50);
        assert!(c.blue() > 240 && (120..=135).contains(&c.red()), "{c:?}");
        // A negative radius is an error: the fallback color paints.
        let negative = format!("<radialGradient id=\"g\" r=\"-1\">{stops}</radialGradient>");
        let c = at(&negative, 50, 50);
        assert!(c.green() > 200 && c.red() < 60 && c.blue() < 60, "{c:?}");
        // An ordinary gradient is unaffected.
        let ordinary = format!("<linearGradient id=\"g\">{stops}</linearGradient>");
        assert!(is_red(at(&ordinary, 2, 50)) && is_blue(at(&ordinary, 97, 50)));
    }

    #[test]
    fn test_radial_gradient_focal_point() {
        let at = |attrs: &str, x, y| {
            let svg = doc(&format!(
                "<defs><radialGradient id=\"g\" {attrs}><stop offset=\"0\" stop-color=\"#fff\"/>\
                 <stop offset=\"1\" stop-color=\"#000\"/></radialGradient></defs>\
                 <rect width=\"100\" height=\"100\" fill=\"url(#g)\"/>"
            ));
            i32::from(
                pixel_at(&render_svg_string(&svg, 100, 100).unwrap(), x, y)
                    .unwrap()
                    .red(),
            )
        };
        // Centred: brightest in the middle, symmetric.
        assert!(at("", 50, 50) > 240);
        assert!((at("", 25, 50) - at("", 75, 50)).abs() <= 6);
        // Focal point at 25%: the highlight moves there and the gradient is
        // stretched towards the far side, compressed on the near side.
        let focal = "fx=\"0.25\" fy=\"0.5\"";
        assert!(at(focal, 25, 50) > 240, "highlight at the focal point");
        assert!(
            at(focal, 50, 50) < 200,
            "the centre is no longer the highlight"
        );
        assert!(
            at(focal, 12, 50) < at(focal, 38, 50),
            "near side falls off faster"
        );
        assert!(
            at(focal, 98, 50) < 30 && at(focal, 2, 50) < 30,
            "the circle is unchanged"
        );
        // userSpaceOnUse too.
        let user =
            "gradientUnits=\"userSpaceOnUse\" cx=\"50\" cy=\"50\" r=\"50\" fx=\"25\" fy=\"50\"";
        assert!(at(user, 25, 50) > 240 && at(user, 50, 50) < 200);
        // A focal point outside the circle is brought onto it, not ignored
        // and not left to produce garbage.
        let outside = "fx=\"-3\" fy=\"0.5\"";
        assert!(at(outside, 3, 50) > at(outside, 50, 50));
        assert!(at(outside, 50, 50) > at(outside, 97, 50));
    }

    /// A document built in code renders, and renders the same after an
    /// export/parse round trip.
    #[test]
    fn test_programmatic_dom_renders_and_round_trips() {
        use crate::dom::{SvgCircle, SvgRect as DomRect};
        let mut dom = SvgDom::new();
        dom.width = 100.0;
        dom.height = 100.0;
        let mut rect = SvgNode::new(SvgNodeKind::Rect(DomRect {
            x: 10.0,
            y: 10.0,
            width: 50.0,
            height: 40.0,
            rx: 5.0,
            ry: 5.0,
        }));
        rect.fill = Some(SvgPaint::Color(Color::from_rgb(255, 0, 0)));
        let mut circle = SvgNode::new(SvgNodeKind::Circle(SvgCircle {
            cx: 0.0,
            cy: 0.0,
            r: 400.0,
        }));
        circle.fill = Some(SvgPaint::Color(Color::from_rgb(0, 0, 255)));
        circle.transform = Matrix::translate(70.0, 60.0).concat(&Matrix::scale(0.05, 0.05));
        let mut group = SvgNode {
            opacity: 0.5,
            ..Default::default()
        };
        group.add_child(rect);
        group.add_child(circle);
        dom.root.add_child(group);

        let render = |dom: &SvgDom| {
            let mut surface = Surface::new_raster_n32_premul(100, 100).unwrap();
            surface.canvas().clear(Color::WHITE);
            render_svg_to_surface(dom, &mut surface);
            surface
        };
        let first = render(&dom);
        let c = pixel_at(&first, 20, 20).unwrap();
        assert!(c.red() > 240 && (120..=135).contains(&c.green()), "{c:?}");
        let c = pixel_at(&first, 80, 70).unwrap();
        assert!(c.blue() > 240 && (120..=135).contains(&c.red()), "{c:?}");

        let exported = crate::export_svg(&dom);
        assert!(!exported.contains("display=\"none\""), "{exported}");
        let second = render(&crate::parse_svg(&exported).unwrap());
        assert_eq!(first.pixels(), second.pixels(), "{exported}");
    }

    // ---- Pass-2 review regressions ---------------------------------------

    /// A zig-zag path of `points` points inside the 100x100 test canvas.
    fn zig_zag(points: usize) -> String {
        use std::fmt::Write;
        let mut d = String::from("M0 0");
        for i in 1..points {
            write!(d, "L{} {}", (i * 37) % 100, (i * 91) % 100).unwrap();
        }
        d
    }

    /// Clip geometry reached through `<use>` is charged by its size and one
    /// clip path is capped: 2^8 instantiations of a 10 000-point path would
    /// be a 2.5-million-point clip (and 2^20 of them an 8 GB one).
    #[test]
    fn test_clip_path_use_fan_out_is_charged_and_capped() {
        let big = zig_zag(10_000);
        let svg = doc(&format!(
            "<defs><path id=\"l0\" d=\"{big}\"/>{}</defs>\
             <clipPath id=\"c\"><use href=\"#l8\"/></clipPath>\
             <rect width=\"100\" height=\"100\" fill=\"red\" clip-path=\"url(#c)\"/>",
            use_tree(8, 2)
        ));
        let surface = walk_with_context(
            &svg,
            100,
            100,
            |_| {},
            |ctx, _| {
                let clip = ctx.clip_path_for(ctx.lookup("c").unwrap());
                assert!(clip.is_empty(), "over the limit: clips everything");
                // What was collected before the limit was charged.
                let spent = usize::try_from(MAX_RENDER_NODES - ctx.budget.get()).unwrap();
                assert!(spent >= MAX_CLIP_PATH_POINTS - 10_000, "{spent}");
                assert!(spent <= MAX_CLIP_PATH_POINTS + 1_000, "{spent}");
            },
        );
        assert_eq!(ink(&surface).0, 0, "the clipped element is not drawn");

        // Within the limit the fan-out still clips as before.
        let svg = doc(&format!(
            "<defs><rect id=\"l0\" width=\"50\" height=\"50\"/>{}</defs>\
             <clipPath id=\"c\"><use href=\"#l3\"/></clipPath>\
             <rect width=\"100\" height=\"100\" fill=\"red\" clip-path=\"url(#c)\"/>",
            use_tree(3, 2)
        ));
        let surface = walk_with_context(&svg, 100, 100, |_| {}, |_, _| {});
        assert!(is_red(pixel_at(&surface, 25, 25).unwrap()));
        assert!(is_white(pixel_at(&surface, 75, 75).unwrap()));
    }

    /// An ICO wrapping `png` whose directory entry announces a 1x1 image.
    fn lying_ico(png: &[u8]) -> Vec<u8> {
        let mut ico = vec![0, 0, 1, 0, 1, 0, 1, 1, 0, 0, 1, 0, 32, 0];
        ico.extend_from_slice(&u32::try_from(png.len()).unwrap().to_le_bytes());
        ico.extend_from_slice(&22u32.to_le_bytes());
        ico.extend_from_slice(png);
        ico
    }

    /// The image budget is charged with what was decoded, not with what a
    /// header announced: an ICO directory may claim 1x1 for any picture.
    #[test]
    fn test_image_budget_is_charged_with_the_decoded_size() {
        let png_uri = png_uri(64, 64, |_, _| [255, 0, 0]);
        let png = STANDARD
            .decode(png_uri.strip_prefix("data:image/png;base64,").unwrap())
            .unwrap();
        let uri = format!(
            "data:image/x-icon;base64,{}",
            STANDARD.encode(lying_ico(&png))
        );
        let svg = doc(&format!(
            "<image width=\"10\" height=\"10\" href=\"{uri}\"/>\
             <image x=\"20\" width=\"10\" height=\"10\" href=\"{uri}\"/>"
        ));
        walk_with_context(
            &svg,
            100,
            100,
            |_| {},
            |ctx, _| {
                assert_eq!(MAX_IMAGE_PIXELS - ctx.image_pixels.get(), 2 * 64 * 64);
            },
        );
        // With room for one such picture only, the second is not kept: the
        // cache never holds more than the budget.
        walk_with_context(
            &svg,
            100,
            100,
            |ctx| ctx.image_pixels.set(64 * 64 + 10),
            |ctx, _| {
                let kept: u64 = ctx
                    .images
                    .borrow()
                    .values()
                    .flatten()
                    .map(|i| u64::try_from(i.width() * i.height()).unwrap())
                    .sum();
                assert_eq!(kept, 64 * 64);
            },
        );
    }

    /// Every draw is charged by the device area it covers, so a fan-out of
    /// canvas-filling shapes ends at the draw budget instead of filling the
    /// canvas 2^14 times; the cost does not depend on `<use>`.
    #[test]
    fn test_fills_are_charged_by_covered_area() {
        let spent = |ctx: &RenderContext<'_>| MAX_RENDER_DRAW_COST - ctx.draw_cost.get();
        let rect = "<rect width=\"100\" height=\"100\" fill=\"red\" fill-opacity=\"0.5\"/>";
        // One canvas-filling rect: its 10 000 pixels, plus two edges of
        // 100 rows at 12 units a row.
        walk_with_context(
            &doc(rect),
            100,
            100,
            |_| {},
            |ctx, _| assert!((12_000..13_000).contains(&spent(ctx)), "{}", spent(ctx)),
        );
        // The same rect on a canvas 4 times as large costs 4 times as much…
        walk_with_context(
            &doc(rect),
            200,
            200,
            |_| {},
            |ctx, _| assert!((44_000..46_000).contains(&spent(ctx)), "{}", spent(ctx)),
        );
        // …and off the canvas next to nothing.
        walk_with_context(
            &doc("<rect x=\"500\" width=\"100\" height=\"100\" fill=\"red\"/>"),
            100,
            100,
            |_| {},
            |ctx, _| assert!(spent(ctx) < 300, "{}", spent(ctx)),
        );
        // A gradient fill costs more per pixel.
        walk_with_context(
            &doc(
                "<linearGradient id=\"g\"><stop offset=\"0\" stop-color=\"red\"/>\
                 <stop offset=\"1\" stop-color=\"blue\"/></linearGradient>\
                 <rect width=\"100\" height=\"100\" fill=\"url(#g)\"/>",
            ),
            100,
            100,
            |_| {},
            |ctx, _| assert!((42_000..43_000).contains(&spent(ctx)), "{}", spent(ctx)),
        );

        // A fan-out of full-canvas fills ends at the budget — here 2^10
        // fills against a budget (lowered to keep the test quick) for
        // about 160, where the real one stops 2^17 of them after some
        // 40 000 — having drawn what the budget covered.
        let fan = doc(&format!(
            "<defs><g id=\"l0\">{rect}</g>{}</defs><use href=\"#l10\"/>",
            use_tree(10, 2)
        ));
        let surface = walk_with_context(
            &fan,
            100,
            100,
            |ctx| ctx.draw_cost.set(2_000_000),
            |ctx, _| {
                assert_eq!(ctx.draw_cost.get(), 0);
                assert_eq!(ctx.budget.get(), 0, "the render ended");
            },
        );
        assert!(ink(&surface).0 > 0);
        // (2^17 fills cost far more than the whole budget.)
        const { assert!((1_u64 << 17) * 12_000 > MAX_RENDER_DRAW_COST) };

        // Drawn directly (no `<use>`), fills are charged just the same.
        let many = doc(&rect.repeat(3));
        walk_with_context(
            &many,
            100,
            100,
            |_| {},
            |ctx, _| assert!((37_000..39_000).contains(&spent(ctx)), "{}", spent(ctx)),
        );
        walk_with_context(
            &many,
            100,
            100,
            |ctx| ctx.draw_cost.set(25_000),
            |ctx, _| assert_eq!(ctx.draw_cost.get(), 0),
        );
    }

    /// Paths are charged by the scanlines their edges cross, strokes more
    /// than fills and wide round strokes more than thin ones, so a path of
    /// many long segments cannot be drawn (or instantiated) for free.
    #[test]
    fn test_paths_are_charged_by_edge_crossings() {
        let spent = |svg: &str| {
            let mut cost = 0;
            walk_with_context(
                svg,
                100,
                100,
                |_| {},
                |ctx, _| cost = MAX_RENDER_DRAW_COST - ctx.draw_cost.get(),
            );
            cost
        };
        let d = zig_zag(1_000);
        let fill = spent(&doc(&format!("<path d=\"{d}\" fill=\"red\"/>")));
        let thin = spent(&doc(&format!(
            "<path d=\"{d}\" fill=\"none\" stroke=\"red\"/>"
        )));
        let wide = spent(&doc(&format!(
            "<path d=\"{d}\" fill=\"none\" stroke=\"red\" stroke-width=\"8\" \
             stroke-linejoin=\"round\"/>"
        )));
        // About 1000 legs of some 17 rows each, at 12 units per crossing, and
        // 24 units per point.
        assert!((180_000..280_000).contains(&fill), "{fill}");
        assert!(thin > fill, "{thin} vs {fill}");
        assert!(wide > thin + thin / 2, "{wide} vs {thin}");

        // The same path far outside the canvas costs its points only.
        let off = spent(&doc(&format!(
            "<path d=\"{d}\" fill=\"red\" stroke=\"red\" transform=\"translate(0 500)\"/>"
        )));
        assert!(off < 60_000, "{off}");

        // A path that costs more than the budget has left is not drawn, and
        // the render ends.
        let huge = zig_zag(20_000);
        let svg = doc(&format!(
            "<rect width=\"10\" height=\"10\" fill=\"red\"/>\
             <path d=\"{huge}\" fill=\"none\" stroke=\"blue\" stroke-width=\"3\"/>\
             <rect x=\"50\" width=\"10\" height=\"10\" fill=\"red\"/>"
        ));
        let surface = walk_with_context(
            &svg,
            100,
            100,
            |ctx| ctx.draw_cost.set(1_000_000),
            |ctx, _| assert_eq!(ctx.draw_cost.get(), 0),
        );
        assert!(is_red(pixel_at(&surface, 5, 5).unwrap()), "drawn before");
        assert!(is_white(pixel_at(&surface, 30, 30).unwrap()), "not stroked");
        assert!(is_white(pixel_at(&surface, 55, 5).unwrap()), "render ended");
    }

    /// Glyph outlines are charged like any other path.
    #[test]
    fn test_text_is_charged_per_glyph() {
        let options = SvgRenderOptions::new()
            .with_default_typeface(Arc::new(Typeface::from_data(DEMO_TTF.to_vec()).unwrap()));
        let svg = doc("<text x=\"5\" y=\"80\" font-size=\"80\">AB</text>");
        let dom = crate::parse_svg(&svg).unwrap();
        let working = styled_working_copy(&dom);
        let ctx = RenderContext::new(&working, &options);
        let mut surface = Surface::new_raster_n32_premul(100, 100).unwrap();
        let mut canvas = surface.canvas();
        let viewport = Rect::from_xywh(0.0, 0.0, 100.0, 100.0);
        walk_dom(&working, &mut canvas, viewport, viewport, None, &ctx);
        let spent = MAX_RENDER_DRAW_COST - ctx.draw_cost.get();
        assert!(spent > 1_000, "{spent}");

        // Out of budget, no glyph is drawn.
        let ctx = RenderContext::new(&working, &options);
        ctx.draw_cost.set(10);
        let mut surface = Surface::new_raster_n32_premul(100, 100).unwrap();
        {
            let mut canvas = surface.canvas();
            canvas.clear(Color::WHITE);
            walk_dom(&working, &mut canvas, viewport, viewport, None, &ctx);
        }
        assert_eq!(ink(&surface).0, 0);
    }

    fn text_options() -> SvgRenderOptions<'static> {
        SvgRenderOptions::new()
            .with_default_typeface(Arc::new(Typeface::from_data(DEMO_TTF.to_vec()).unwrap()))
    }

    /// `font-size` zero or negative disables rendering of the text.
    #[test]
    fn test_non_positive_font_size_draws_nothing() {
        for size in ["0", "-20"] {
            let svg = doc(&format!(
                "<text x=\"5\" y=\"80\" font-size=\"{size}\">AB</text>"
            ));
            let surface = render_svg_string_with_options(&svg, 100, 100, &text_options()).unwrap();
            assert_eq!(ink(&surface).0, 0, "font-size {size}");
        }
        let svg = doc("<text x=\"5\" y=\"80\" font-size=\"60\">AB</text>");
        let surface = render_svg_string_with_options(&svg, 100, 100, &text_options()).unwrap();
        assert!(ink(&surface).0 > 0);
    }

    /// The layer of a translucent group holding text spans the whole line
    /// of text, however large the user units: a line whose advance exceeds
    /// a fixed reach along the baseline was cut at the layer's edge.
    #[test]
    fn test_text_layer_spans_long_lines_in_large_user_units() {
        let ink_span = |surface: &Surface| {
            let inked = |x: &i32| (0..100).any(|y| !is_white(pixel_at(surface, *x, y).unwrap()));
            (
                (0..400).find(inked).unwrap_or(-1),
                (0..400).rev().find(inked).unwrap_or(-1),
            )
        };
        let render = |group: &str, anchor: &str, x: &str| {
            let svg = format!(
                "<svg xmlns=\"http://www.w3.org/2000/svg\" viewBox=\"0 0 4e7 1e7\">\
                 <g{group}><text x=\"{x}\" y=\"5e6\" font-size=\"1e6\" text-anchor=\"{anchor}\">\
                 ABCDEFGHIJKLMNOPQRSTUVWXYZABCDEFGHIJKLMN</text>\
                 <rect width=\"1\" height=\"1\"/></g></svg>"
            );
            let surface = render_svg_string_with_options(&svg, 400, 100, &text_options()).unwrap();
            ink_span(&surface)
        };
        for (anchor, x) in [("start", "0"), ("end", "4e7")] {
            let solid = render("", anchor, x);
            let translucent = render(" opacity=\"0.5\"", anchor, x);
            assert!(
                solid.1 - solid.0 > 150,
                "{anchor}: solid ink over {solid:?}"
            );
            assert!(
                (translucent.0 - solid.0).abs() <= 1 && (translucent.1 - solid.1).abs() <= 1,
                "{anchor}: translucent ink over {translucent:?}, solid over {solid:?}"
            );
        }
    }

    /// `<text>` takes its font properties from its ancestors, whether they
    /// come from presentation attributes or from CSS.
    #[test]
    fn test_text_inherits_font_properties_when_rendered() {
        let height_of = |svg: &str| {
            let surface = render_svg_string_with_options(svg, 100, 100, &text_options()).unwrap();
            let (count, (_, top, _, bottom)) = ink(&surface);
            assert!(count > 0, "{svg}");
            bottom - top
        };
        let own = height_of(&doc("<text x=\"5\" y=\"80\" font-size=\"60\">A</text>"));
        let small = height_of(&doc("<text x=\"5\" y=\"80\">A</text>"));
        let attribute = height_of(&doc(
            "<g font-size=\"60\"><g><text x=\"5\" y=\"80\">A</text></g></g>",
        ));
        let css = height_of(&doc("<style>.big { font-size: 60px }</style>\
             <g class=\"big\"><text x=\"5\" y=\"80\">A</text></g>"));
        let inline = height_of(&doc(
            "<g style=\"font-size: 60px\"><text x=\"5\" y=\"80\">A</text></g>",
        ));
        assert!(own > 2 * small, "{own} vs {small}");
        assert_eq!(attribute, own);
        assert_eq!(css, own);
        assert_eq!(inline, own);
    }

    /// A gradient without stops paints nothing (as if `none`) — it used to
    /// paint black — unless the paint names a fallback color.
    #[test]
    fn test_gradient_without_stops_paints_nothing() {
        for gradient in [
            "<linearGradient id=\"g\"/>",
            "<radialGradient id=\"g\"/>",
            "<linearGradient id=\"g\" href=\"#h\"/><linearGradient id=\"h\"/>",
        ] {
            let svg = doc(&format!(
                "{gradient}<rect width=\"100\" height=\"100\" fill=\"url(#g)\" \
                 stroke=\"url(#g)\" stroke-width=\"10\"/>"
            ));
            let surface = render_svg_string(&svg, 100, 100).unwrap();
            assert_eq!(ink(&surface).0, 0, "{gradient}");
        }
        let svg = doc("<linearGradient id=\"g\"/>\
             <rect width=\"100\" height=\"100\" fill=\"url(#g) red\"/>");
        let surface = render_svg_string(&svg, 100, 100).unwrap();
        assert!(is_red(pixel_at(&surface, 50, 50).unwrap()));
        // A dangling reference without a fallback is still Skia's black.
        let svg = doc("<rect width=\"100\" height=\"100\" fill=\"url(#nope)\"/>");
        let surface = render_svg_string(&svg, 100, 100).unwrap();
        assert!(ink(&surface).0 > 0);
    }

    /// A `<use>` referencing an `<svg>` element sizes its viewport with its
    /// own `width`/`height`.
    #[test]
    fn test_use_sizes_a_referenced_svg() {
        let svg = doc(
            "<defs><svg id=\"s\" width=\"10\" height=\"10\" viewBox=\"0 0 1 1\">\
             <rect width=\"1\" height=\"1\" fill=\"red\"/></svg></defs>\
             <use href=\"#s\" width=\"80\" height=\"80\"/>",
        );
        let surface = render_svg_string(&svg, 100, 100).unwrap();
        assert!(is_red(pixel_at(&surface, 70, 70).unwrap()));
        assert!(is_white(pixel_at(&surface, 90, 90).unwrap()));
        // Without them the element's own size applies.
        let svg = doc(
            "<defs><svg id=\"s\" width=\"10\" height=\"10\" viewBox=\"0 0 1 1\">\
             <rect width=\"1\" height=\"1\" fill=\"red\"/></svg></defs><use href=\"#s\"/>",
        );
        let surface = render_svg_string(&svg, 100, 100).unwrap();
        assert!(is_red(pixel_at(&surface, 5, 5).unwrap()));
        assert!(is_white(pixel_at(&surface, 70, 70).unwrap()));
    }

    /// An `<image>` given only one of `width`/`height` keeps the picture's
    /// aspect ratio.
    #[test]
    fn test_image_with_one_dimension_keeps_its_aspect_ratio() {
        // A 20x10 picture.
        let uri = png_uri(20, 10, |_, _| [255, 0, 0]);
        let svg = doc(&format!("<image width=\"80\" href=\"{uri}\"/>"));
        let surface = render_svg_string(&svg, 100, 100).unwrap();
        assert!(is_red(pixel_at(&surface, 75, 35).unwrap()));
        assert!(is_white(pixel_at(&surface, 75, 45).unwrap()), "80 x 40");

        let svg = doc(&format!("<image height=\"30\" href=\"{uri}\"/>"));
        let surface = render_svg_string(&svg, 100, 100).unwrap();
        assert!(is_red(pixel_at(&surface, 55, 25).unwrap()));
        assert!(is_white(pixel_at(&surface, 65, 25).unwrap()), "60 x 30");
    }

    /// The draw-cost budget is the caller's to set: lowered, a heavy
    /// document stops early and says so.
    #[test]
    fn test_lowered_draw_budget_stops_a_heavy_document_and_reports_it() {
        const BLUE: Color = Color::from_argb(255, 0, 0, 255);
        let rects = "<rect width=\"100\" height=\"100\" fill=\"#f00\"/>".repeat(50)
            + "<rect width=\"100\" height=\"100\" fill=\"#00f\"/>";
        let dom = crate::parse_svg(&format!(
            "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"100\" height=\"100\">{rects}</svg>"
        ))
        .unwrap();
        let render = |options: &SvgRenderOptions| {
            let mut surface = Surface::new_raster_n32_premul(100, 100).unwrap();
            let outcome = render_svg_to_surface_with_options(&dom, &mut surface, options);
            (outcome, pixel_at(&surface, 50, 50).unwrap())
        };

        // 51 fills of 100x100 are some 600 000 units: within the default.
        let (outcome, pixel) = render(&SvgRenderOptions::new());
        assert!(!outcome.budget_exceeded);
        assert_eq!(pixel, BLUE, "the last (blue) rect was drawn");

        // A budget for about ten of them: the red ones it covers are drawn,
        // the blue one is not, and the outcome says the render was cut.
        let (outcome, pixel) = render(&SvgRenderOptions::new().with_draw_cost_budget(125_000));
        assert!(outcome.budget_exceeded);
        assert_eq!(pixel, Color::from_argb(255, 255, 0, 0));

        // Nothing at all fits a zero budget.
        let (outcome, pixel) = render(&SvgRenderOptions::new().with_draw_cost_budget(0));
        assert!(outcome.budget_exceeded);
        assert_eq!(pixel.alpha(), 0);
    }

    /// Raised, the budget lets a document complete that the default cuts.
    #[test]
    fn test_raised_draw_budget_completes_what_the_default_cuts() {
        // An element with 100 kB of attributes (one the renderer does not
        // read), visited 8^4 = 4096 times through `<use>`: each visit is
        // charged 2 units a byte, about 8e8 > 2^29 in all. It draws
        // nothing, which keeps the test quick; a visible rect follows.
        let dom = crate::parse_svg(&format!(
            "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"1\" height=\"8000\">\
             <defs><switch id=\"l0\" data-pad=\"{}\"/>{}</defs>\
             <use href=\"#l4\"/><rect width=\"1\" height=\"8000\" fill=\"#00f\"/></svg>",
            "x".repeat(100_000),
            use_tree(4, 8),
        ))
        .unwrap();
        let render = |options: &SvgRenderOptions| {
            let mut surface = Surface::new_raster_n32_premul(1, 8000).unwrap();
            let outcome = render_svg_to_surface_with_options(&dom, &mut surface, options);
            (outcome, pixel_at(&surface, 0, 4000).unwrap())
        };

        let (outcome, pixel) = render(&SvgRenderOptions::new());
        assert!(outcome.budget_exceeded);
        assert_eq!(pixel.alpha(), 0, "the rect after the cut is not drawn");

        let (outcome, pixel) = render(&SvgRenderOptions::new().with_draw_cost_budget(1 << 31));
        assert!(!outcome.budget_exceeded);
        assert_eq!(pixel, Color::from_argb(255, 0, 0, 255));
    }

    /// Whether the pixel at (`x`, `y`) of `surface` is red / white.
    fn red_at(surface: &Surface, x: i32, y: i32) -> bool {
        is_red(pixel_at(surface, x, y).unwrap())
    }
    fn white_at(surface: &Surface, x: i32, y: i32) -> bool {
        is_white(pixel_at(surface, x, y).unwrap())
    }

    /// In user space, percentage mask and pattern rectangles resolve
    /// against the viewport (they were read as fractions of a user unit,
    /// which hid every element masked with the default region).
    #[test]
    fn test_user_space_mask_and_pattern_percentages_use_the_viewport() {
        // The default mask region, -10% .. 120% of the viewport.
        let surface = render_svg_string(
            &doc(r#"<mask id="m" maskUnits="userSpaceOnUse"><rect width="100" height="100" fill="white"/></mask>
                <rect x="50" y="50" width="40" height="40" fill="red" mask="url(#m)"/>"#),
            100,
            100,
        )
        .unwrap();
        assert!(red_at(&surface, 70, 70));

        // An explicit percentage region: the right half only.
        let surface = render_svg_string(
            &doc(
                r#"<mask id="m" maskUnits="userSpaceOnUse" x="50%" y="0" width="50%" height="100%">
                    <rect width="100" height="100" fill="white"/></mask>
                <rect width="100" height="100" fill="red" mask="url(#m)"/>"#,
            ),
            100,
            100,
        )
        .unwrap();
        assert!(white_at(&surface, 25, 50));
        assert!(red_at(&surface, 75, 50));

        // A pattern tile half the viewport wide and high.
        let surface = render_svg_string(
            &doc(
                r#"<pattern id="p" patternUnits="userSpaceOnUse" width="50%" height="50%">
                    <rect width="25" height="25" fill="red"/></pattern>
                <rect width="100" height="100" fill="url(#p)"/>"#,
            ),
            100,
            100,
        )
        .unwrap();
        assert!(red_at(&surface, 10, 10));
        assert!(red_at(&surface, 60, 60), "the tile repeats every 50 units");
        assert!(white_at(&surface, 35, 35));
    }

    /// A `<symbol>` without a `viewBox` still establishes a viewport, sized
    /// by its `<use>`, and clips to it.
    #[test]
    fn test_symbol_without_view_box_clips_to_its_use_size() {
        let surface = render_svg_string(
            &doc(
                r##"<symbol id="s"><rect width="100" height="100" fill="red"/></symbol>
                <use href="#s" width="50" height="50"/>"##,
            ),
            100,
            100,
        )
        .unwrap();
        assert!(red_at(&surface, 25, 25));
        assert!(white_at(&surface, 75, 75));
        assert!(white_at(&surface, 75, 25));
    }

    /// `clipPathUnits="objectBoundingBox"` maps the clip geometry through
    /// each element's own bounding box (the round-avatar idiom).
    #[test]
    fn test_object_bounding_box_clip_path_follows_each_element() {
        let surface = render_svg_string(
            &doc(r#"<clipPath id="c" clipPathUnits="objectBoundingBox"><circle cx="0.5" cy="0.5" r="0.5"/></clipPath>
                <rect x="20" y="20" width="60" height="60" fill="red" clip-path="url(#c)"/>
                <rect x="85" y="85" width="14" height="14" fill="red" clip-path="url(#c)"/>"#),
            100,
            100,
        )
        .unwrap();
        assert!(red_at(&surface, 50, 50));
        assert!(red_at(&surface, 25, 50), "the circle spans the whole bbox");
        assert!(white_at(&surface, 22, 22), "corner outside the circle");
        // The same clip path on a second element, at its own bbox.
        assert!(red_at(&surface, 92, 92));
        assert!(white_at(&surface, 86, 86));
    }

    /// A `<pattern>` takes what it does not specify itself — content,
    /// units, size — from the pattern its `href` names, transitively.
    #[test]
    fn test_pattern_inherits_from_its_href_template() {
        for href in ["href", "xlink:href"] {
            let surface = render_svg_string(
                &format!(
                    r##"<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" width="100" height="100">
                    <pattern id="base" width="10" height="10" patternUnits="userSpaceOnUse">
                        <rect width="5" height="10" fill="red"/></pattern>
                    <pattern id="mid" {href}="#base"/>
                    <pattern id="p" {href}="#mid" x="5"/>
                    <rect width="50" height="100" fill="url(#mid)"/>
                    <rect x="50" width="50" height="100" fill="url(#p)"/></svg>"##
                ),
                100,
                100,
            )
            .unwrap();
            assert!(red_at(&surface, 2, 50), "{href}");
            assert!(white_at(&surface, 7, 50), "{href}");
            // `x` is the referencing pattern's own: the tile shifts by 5.
            assert!(white_at(&surface, 52, 50), "{href}");
            assert!(red_at(&surface, 57, 50), "{href}");
        }

        // A cycle of templates terminates and paints nothing.
        let surface = render_svg_string(
            &doc(r##"<pattern id="a" href="#b"/><pattern id="b" href="#a"/>
                <rect width="100" height="100" fill="url(#a)"/>"##),
            100,
            100,
        )
        .unwrap();
        assert!(white_at(&surface, 50, 50));
    }

    /// The bounding box of a group includes its children's transforms and
    /// the content of `<use>` elements, so an object-bounding-box mask
    /// region covers it.
    #[test]
    fn test_group_bounding_box_includes_transforms_and_use() {
        for content in [
            r#"<rect width="20" height="20" fill="red" transform="translate(50 50)"/>"#,
            r##"<use href="#r" x="50" y="50"/>"##,
            r##"<g transform="translate(25 25)"><use href="#r" x="25" y="25"/></g>"##,
        ] {
            let surface = render_svg_string(
                &doc(&format!(
                    r#"<defs><rect id="r" width="20" height="20" fill="red"/></defs>
                    <mask id="m"><rect width="100" height="100" fill="white"/></mask>
                    <g mask="url(#m)">{content}</g>"#
                )),
                100,
                100,
            )
            .unwrap();
            assert!(red_at(&surface, 60, 60), "{content}");
            assert!(white_at(&surface, 10, 10), "{content}");
        }
    }

    /// Mask and filter layers are bounded by the mask or filter region and
    /// the element, and charged by that area (and a filter once per pass) to
    /// both measures of the work budget — also outside mask and pattern
    /// content, where they used to cost nothing and cover the whole clip.
    #[test]
    fn test_mask_and_filter_layers_are_bounded_and_charged() {
        let spent = |body: &str| {
            let mut spent = (0, 0);
            walk_with_context(
                &doc(body),
                100,
                100,
                |_| {},
                |ctx, _| {
                    spent = (
                        DEFAULT_MAX_PIXEL_WORK - ctx.pixel_work.get(),
                        MAX_RENDER_DRAW_COST - ctx.draw_cost.get(),
                    );
                    assert!(!ctx.cut_short.get());
                },
            );
            spent
        };
        let rect = r#"x="10" y="10" width="10" height="10" fill="red""#;
        // The 10x10 rect alone: 100 pixels.
        let (plain, plain_cost) = spent(&format!("<rect {rect}/>"));
        assert_eq!(plain, 100);

        // Masked: the default region is the bbox plus 10% on each side,
        // 12x12 = 144 pixels, and the mask layers cost six times that. The
        // mask content (a canvas-sized rect) is drawn into the region too.
        let (masked, masked_cost) = spent(&format!(
            r#"<mask id="m"><rect width="100" height="100" fill="white"/></mask>
               <rect {rect} mask="url(#m)"/>"#
        ));
        assert_eq!(masked, 100 + MASK_LAYER_COST * 144 + 144);
        assert!(masked_cost >= plain_cost + MASK_LAYER_COST * 144);

        // Filtered with a blur (six passes): the layer plus its passes over
        // the 144-pixel filter region.
        let (filtered, filtered_cost) = spent(&format!(
            r#"<filter id="f"><feGaussianBlur stdDeviation="1"/></filter>
               <rect {rect} filter="url(#f)"/>"#
        ));
        assert_eq!(filtered, 100 + 7 * 144);
        assert!(filtered_cost >= plain_cost + 7 * 144);
    }

    /// A filter layer is charged the area the canvas allocates and filters
    /// for it — the clip plus what the filter reads from around it (up to
    /// 3W x 3H) — not just the filter region inside the clip. A huge blur
    /// over a huge region used to be charged the 100x100 clip while the
    /// canvas blurred a 300x300 layer, nine times the work.
    #[test]
    fn test_filter_layer_is_charged_the_area_the_canvas_allocates() {
        let svg = doc(
            r#"<filter id="f" filterUnits="userSpaceOnUse" x="-1e6" y="-1e6" width="2e6" height="2e6">
                 <feGaussianBlur stdDeviation="1000"/></filter>
               <rect width="10" height="10" fill="red" filter="url(#f)"/>"#,
        );
        // The layer save_layer allocates: the 100x100 clip outset by the
        // blur's reach, capped at the device outset by its own size.
        let expected_layer = {
            let mut surface = Surface::new_raster_n32_premul(100, 100).unwrap();
            let canvas = surface.canvas();
            let mut paint = Paint::new();
            paint.set_image_filter(Some(Arc::new(BlurImageFilter::new(
                1000.0,
                1000.0,
                TileMode::Decal,
            ))));
            let region = Rect::from_xywh(-1e6, -1e6, 2e6, 2e6);
            let layer = canvas.layer_bounds(&SaveLayerRec {
                bounds: Some(&region),
                paint: Some(&paint),
                flags: SaveLayerFlags::default(),
            });
            u64::try_from(layer.width()).unwrap() * u64::try_from(layer.height()).unwrap()
        };
        assert_eq!(expected_layer, 300 * 300);
        let mut spent = (0, 0);
        walk_with_context(
            &svg,
            100,
            100,
            // The layer, and its six passes, which run as it closes, fit
            // the layers open at once, just.
            |ctx| {
                ctx.max_open_layer_area.set(expected_layer);
                ctx.max_close_work.set(7 * expected_layer);
            },
            |ctx, _| {
                spent = (
                    DEFAULT_MAX_PIXEL_WORK - ctx.pixel_work.get(),
                    MAX_RENDER_DRAW_COST - ctx.draw_cost.get(),
                );
                assert!(!ctx.cut_short.get());
            },
        );
        // The rect's 100 pixels, plus the layer and its six blur passes.
        assert_eq!(spent.0, 100 + 7 * expected_layer);
        assert!(spent.1 >= 7 * expected_layer);
    }

    /// A paint whose image filter offsets by (`dx`, `dx`): a layer drawn
    /// through it over a huge region reads from that far away, so the
    /// canvas allocates it past the surface.
    fn offset_filter_paint(dx: Scalar) -> Paint {
        let mut paint = Paint::new();
        paint.set_image_filter(Some(Arc::new(OffsetImageFilter::new(dx, dx, None))));
        paint
    }

    /// The area of `rect`, in pixels.
    fn irect_area(rect: skia_rs_core::IRect) -> u64 {
        u64::try_from(rect.width().max(0)).unwrap() * u64::try_from(rect.height().max(0)).unwrap()
    }

    /// Inside a filter layer that extends past the surface, the layers an
    /// element opens (its mask's element layer and the mask layer beside
    /// it, a group-opacity layer) are charged the area the canvas
    /// allocates for them — the extended clip — not just its part on the
    /// surface (pass 17: ten nested masks inside an offset filter held
    /// 18 M pixels each while charged 2 M). The filter is never run: the
    /// layers are opened and measured, and the surface dropped.
    #[test]
    fn test_layers_in_an_extended_layer_are_charged_what_the_canvas_allocates() {
        let svg = doc(
            r##"<mask id="m" maskUnits="userSpaceOnUse" x="-1e6" y="-1e6" width="2e6" height="2e6">
                 <rect x="-1e5" y="-1e5" width="2e5" height="2e5" fill="#fff"/></mask>
               <g id="g" mask="url(#m)" opacity="0.5">
                 <rect x="-3000" y="-3000" width="6000" height="6000" fill="red"/></g>"##,
        );
        let dom = crate::parse_svg(&svg).unwrap();
        let working = styled_working_copy(&dom);
        let options = SvgRenderOptions::default();
        let ctx = RenderContext::new(&working, &options);
        let node = working.root.find_by_id("g").unwrap();
        let state = PresentationState::initial((100.0, 100.0)).resolve(node);
        let mut surface = Surface::new_raster_n32_premul(100, 100).unwrap();
        let mut canvas = surface.canvas();
        let region = Rect::from_xywh(-1e6, -1e6, 2e6, 2e6);
        let paint = offset_filter_paint(200.0);
        canvas.save_layer(&SaveLayerRec {
            bounds: Some(&region),
            paint: Some(&paint),
            flags: SaveLayerFlags::default(),
        });
        // What a layer opened in it now gets: the filter's input area.
        let inner = SaveLayerRec {
            bounds: None,
            paint: None,
            flags: SaveLayerFlags::default(),
        };
        let extended = irect_area(canvas.layer_bounds(&inner));
        assert!(
            extended > 2 * 100 * 100,
            "the layer extends past the surface"
        );

        let OpacityLayer::Opened(opacity) =
            open_opacity_layer(node, &mut canvas, &ctx, &state, 0.5)
        else {
            panic!("opacity layer refused");
        };
        assert_eq!(opacity, LayerCharge::new(extended, 1));
        // Inside the opacity layer, the mask's element layer, and then the
        // mask layer composite_mask opens in it (unbounded).
        let mask = open_mask_layer(node, &mut canvas, &ctx, &state)
            .unwrap()
            .unwrap();
        let beside = irect_area(canvas.layer_bounds(&inner));
        assert_eq!(beside, extended);
        assert_eq!(
            mask.charge,
            LayerCharge {
                area: 2 * extended,
                work: MASK_LAYER_COST * extended,
            }
        );
        // A draw covering the layer is charged its pixels there, too.
        let rect = Rect::from_xywh(-3000.0, -3000.0, 6000.0, 6000.0);
        assert_eq!(shape_pixels(&canvas, &state, rect), extended);
    }

    /// A shape drawn inside a filter layer that extends past the surface is
    /// charged the pixels it covers in that layer, not just those on the
    /// surface (pass 17: 300 full-cover rects in an offset filter).
    #[test]
    fn test_draws_in_an_extended_layer_are_charged_their_clipped_area() {
        let svg = doc(
            r#"<filter id="f" filterUnits="userSpaceOnUse" x="-1e6" y="-1e6" width="2e6" height="2e6">
                 <feOffset dx="200" dy="200"/></filter>
               <g filter="url(#f)">
                 <rect x="-3000" y="-3000" width="6000" height="6000" fill="red"/></g>"#,
        );
        let (layer, content) = {
            let mut surface = Surface::new_raster_n32_premul(100, 100).unwrap();
            let canvas = surface.canvas();
            let paint = offset_filter_paint(200.0);
            let region = Rect::from_xywh(-1e6, -1e6, 2e6, 2e6);
            let rec = SaveLayerRec {
                bounds: Some(&region),
                paint: Some(&paint),
                flags: SaveLayerFlags::default(),
            };
            let (layer, content) = canvas
                .layer_bounds_and_content_within(&rec, &Rect::from_xywh(0.0, 0.0, 100.0, 100.0));
            (irect_area(layer), irect_area(content))
        };
        assert!(
            content > 2 * 100 * 100,
            "the layer extends past the surface"
        );
        let mut spent = 0;
        walk_with_context(
            &svg,
            100,
            100,
            |_| {},
            |ctx, _| {
                spent = DEFAULT_MAX_PIXEL_WORK - ctx.pixel_work.get();
                assert!(!ctx.cut_short.get());
            },
        );
        // The rect's pixels in the layer, plus the layer and its one pass.
        assert_eq!(spent, content + 2 * layer);
    }

    /// Masked and filtered elements fanned out through `<use>` on a large
    /// canvas run out of work budget (and say so) instead of compositing a
    /// canvas-sized layer each for free.
    #[test]
    fn test_layer_fan_out_runs_out_of_budget() {
        // The pixel work of one element's layers per pixel of the region:
        // the mask layers; the filter layer and its six blur passes.
        for (effect, per_pixel) in [
            (r#"mask="url(#m)""#, MASK_LAYER_COST),
            (r#"filter="url(#f)""#, 7),
        ] {
            // The masked/filtered element is text, whose content is not
            // bounded cheaply: its layers span the region, here the canvas.
            let svg = format!(
                r##"<svg xmlns="http://www.w3.org/2000/svg" width="200" height="200">
                <mask id="m" maskUnits="userSpaceOnUse"><rect width="200" height="200" fill="white"/></mask>
                <filter id="f" filterUnits="userSpaceOnUse"><feGaussianBlur stdDeviation="1"/></filter>
                <defs><g id="l0"><text {effect}>x</text></g>{}</defs>
                <use href="#l3"/></svg>"##,
                use_tree(3, 10)
            );
            let mut left = 0;
            walk_with_context(
                &svg,
                200,
                200,
                |ctx| ctx.pixel_work.set(5_000_000),
                |ctx, _| {
                    left = ctx.pixel_work.get();
                    assert!(ctx.cut_short.get(), "{effect}: budget exhausted");
                },
            );
            // Spent down to less than one element's layers: each is charged
            // at least the canvas area (the region covers it).
            assert!(left < 40_000 * per_pixel, "{effect}: {left} left");
        }
    }

    /// The filter region (default: the bbox plus 10%) crops the filter's
    /// output, and `filterUnits` / `primitiveUnits` are honoured.
    #[test]
    fn test_filter_region_and_units() {
        let blur = |filter_attrs: &str| {
            render_svg_string(
                &doc(&format!(
                    r#"<filter id="f" {filter_attrs}><feGaussianBlur stdDeviation="4"/></filter>
                    <rect x="20" y="20" width="20" height="20" fill="red" filter="url(#f)"/>"#
                )),
                100,
                100,
            )
            .unwrap()
        };
        // Cropped at 18 (20 - 10% of 20).
        let cropped = blur("");
        assert!(white_at(&cropped, 16, 30));
        assert!(!white_at(&cropped, 19, 30));
        // A user-space region covering the canvas lets the blur spread.
        let spread = blur(r#"filterUnits="userSpaceOnUse" x="0" y="0" width="100" height="100""#);
        assert!(!white_at(&spread, 16, 30));

        // primitiveUnits="objectBoundingBox": dx is a fraction of the bbox
        // width (0.5 x 40 = 20 units), not 0.5 units.
        let surface = render_svg_string(
            &doc(r#"<filter id="f" primitiveUnits="objectBoundingBox" x="0" y="0" width="2" height="1">
                    <feOffset dx="0.5"/></filter>
                <rect x="20" y="20" width="40" height="40" fill="red" filter="url(#f)"/>"#),
            100,
            100,
        )
        .unwrap();
        assert!(white_at(&surface, 30, 40));
        assert!(red_at(&surface, 70, 40));
    }

    /// Only a chain of results can be expressed: a primitive reading
    /// `SourceAlpha` (or another earlier result) leaves the element
    /// unfiltered, like an unsupported primitive; one reading the previous
    /// `result` by name applies.
    #[test]
    fn test_filter_inputs_outside_the_chain_are_refused() {
        let render = |primitives: &str| {
            render_svg_string(
                &doc(&format!(
                    r#"<filter id="f" filterUnits="userSpaceOnUse" x="0" y="0" width="100" height="100">{primitives}</filter>
                    <rect x="20" y="20" width="20" height="20" fill="red" filter="url(#f)"/>"#
                )),
                100,
                100,
            )
            .unwrap()
        };
        let unfiltered = render(r#"<feOffset in="SourceAlpha" dx="30"/>"#);
        assert!(red_at(&unfiltered, 30, 30));
        assert!(white_at(&unfiltered, 55, 30));
        let unfiltered =
            render(r#"<feOffset dx="10" result="a"/><feOffset in="SourceGraphic" dx="10"/>"#);
        assert!(red_at(&unfiltered, 30, 30));

        let chained = render(r#"<feOffset dx="10" result="a"/><feOffset in="a" dx="10"/>"#);
        assert!(white_at(&chained, 30, 30));
        assert!(red_at(&chained, 45, 30));
    }

    /// The container entry points (used for SVG glyphs from untrusted
    /// fonts) take render options, so their work can be budgeted.
    #[test]
    fn test_container_render_takes_a_budget() {
        let dom = crate::parse_svg(&format!(
            "<svg xmlns=\"http://www.w3.org/2000/svg\" viewBox=\"0 0 10 10\">\
             <g id=\"glyph3\">{}</g></svg>",
            "<rect width=\"10\" height=\"10\" opacity=\"0.5\"/>".repeat(100)
        ))
        .unwrap();
        let mut surface = Surface::new_raster_n32_premul(100, 100).unwrap();
        let mut canvas = surface.canvas();
        let small = SvgRenderOptions::new().with_max_pixel_work(10_000);
        let outcome = render_svg_in_container_with_options(&dom, &mut canvas, 100.0, 100.0, &small);
        assert!(outcome.budget_exceeded);
        let outcome = render_svg_element_in_container_with_options(
            &dom,
            &mut canvas,
            100.0,
            100.0,
            "glyph3",
            &small,
        );
        assert!(outcome.budget_exceeded);
        let outcome = render_svg_in_container_with_options(
            &dom,
            &mut canvas,
            100.0,
            100.0,
            &SvgRenderOptions::new(),
        );
        assert!(!outcome.budget_exceeded);
    }

    /// A descendant shares the dash array and `url()` paints it inherits
    /// instead of copying them: resolving an element's presentation state
    /// costs the same however long the inherited values are.
    #[test]
    fn test_inherited_dash_array_and_paints_are_shared() {
        let dom = crate::parse_svg(
            "<svg xmlns='http://www.w3.org/2000/svg' fill='url(#a)' stroke='url(#b) red' \
             stroke-dasharray='1 2 3'><g><g/></g></svg>",
        )
        .unwrap();
        let root = &dom.root;
        let inner = &root.children[0].children[0];
        let top = PresentationState::initial((10.0, 10.0)).resolve(root);
        let leaf = top.resolve(&root.children[0]).resolve(inner);
        let dash = |s: &PresentationState| s.dash_array.as_deref().map(<[Scalar]>::as_ptr);
        assert!(dash(&top).is_some());
        assert_eq!(dash(&leaf), dash(&top), "dash array copied");
        let url = |p: &SvgPaint| match p {
            SvgPaint::Url(u, _) => Some(u.as_ptr()),
            _ => None,
        };
        assert!(url(root.fill.as_ref().unwrap()).is_some());
        assert_eq!(
            url(leaf.fill),
            url(root.fill.as_ref().unwrap()),
            "fill copied"
        );
        assert_eq!(
            url(leaf.stroke),
            url(root.stroke.as_ref().unwrap()),
            "stroke copied"
        );
    }

    /// An element's own dash array is parsed each time it is rendered; an
    /// element instantiated through `<use>` (any number of times) is
    /// charged for it by size, like every attribute (see
    /// [`RenderContext::charge_node`]).
    #[test]
    fn test_instanced_dash_array_is_charged() {
        let dashes = "1 ".repeat(5_000);
        let svg = format!(
            "<svg xmlns='http://www.w3.org/2000/svg' width='10' height='10'><defs>\
             <g id='a' stroke-dasharray='{dashes}'/></defs><use href='#a'/></svg>"
        );
        let dom = crate::parse_svg(&svg).unwrap();
        let working = styled_working_copy(&dom);
        let options = SvgRenderOptions::default();
        let ctx = RenderContext::new(&working, &options);
        let mut surface = Surface::new_raster_n32_premul(10, 10).unwrap();
        render_node(
            &working.root,
            &mut surface.canvas(),
            &ctx,
            &PresentationState::initial((10.0, 10.0)),
            0,
            None,
        );
        let spent = MAX_RENDER_DRAW_COST - ctx.draw_cost.get();
        assert!(
            spent >= u64::try_from(dashes.len()).unwrap(),
            "{spent} draw cost for {} dash bytes",
            dashes.len()
        );
    }

    /// Draw cost spent rendering `svg` (on a 100×100 canvas) and whether
    /// the render was cut short.
    fn draw_cost_spent(svg: &str) -> (u64, bool) {
        let mut out = (0, false);
        walk_with_context(
            svg,
            100,
            100,
            |_| {},
            |ctx, _| {
                out = (
                    MAX_RENDER_DRAW_COST - ctx.draw_cost.get(),
                    ctx.cut_short.get(),
                );
            },
        );
        out
    }

    /// Whitespace padding: what the per-visit readers trim or scan.
    fn pad() -> String {
        " ".repeat(4096)
    }

    /// Every time an element is rendered — however it is reached — it is
    /// charged the bytes of its attributes, whichever of them the renderer
    /// reads (pass 11: `clip-path`, `mask`, `filter`, `font-style` were
    /// re-read per `<use>` instance uncharged).
    #[test]
    fn test_instanced_elements_are_charged_their_attribute_bytes() {
        let pad = pad();
        let mut leaves: Vec<String> = [
            "clip-path",
            "mask",
            "filter",
            "font-style",
            "stroke-dasharray",
        ]
        .iter()
        .map(|a| format!("<rect id='r' width='1' height='1' fill='none' {a}='{pad}'/>"))
        .collect();
        // An element without a typed kind keeps every attribute.
        leaves.push(format!("<switch id='r' data-anything='{pad}'/>"));
        for leaf in &leaves {
            let svg = doc(&format!(
                "<defs>{leaf}</defs>{}",
                "<use href='#r'/>".repeat(100)
            ));
            let (spent, _) = draw_cost_spent(&svg);
            assert!(
                spent >= 100 * 4096,
                "{}: {spent} draw cost for 100 visits of 4 KiB",
                &leaf[..30]
            );
        }
    }

    /// Mask and pattern content is rendered again for every element the
    /// resource is applied to, without any `<use>`: each visit is charged.
    #[test]
    fn test_mask_and_pattern_content_is_charged_per_application() {
        let pad = pad();
        let mask = doc(&format!(
            "<defs><mask id='m'><rect width='1' height='1' fill='white' \
             stroke-dasharray='{pad}'/></mask></defs>{}",
            "<rect width='1' height='1' mask='url(#m)'/>".repeat(50)
        ));
        let (spent, _) = draw_cost_spent(&mask);
        assert!(spent >= 50 * 4096, "mask content: {spent}");

        let pattern = doc(&format!(
            "<defs><pattern id='p' width='1' height='1' patternUnits='userSpaceOnUse'>\
             <rect width='1' height='1' fill='white' stroke-dasharray='{pad}'/></pattern>\
             </defs>{}",
            "<rect width='1' height='1' fill='url(#p)'/>".repeat(50)
        ));
        let (spent, _) = draw_cost_spent(&pattern);
        assert!(spent >= 50 * 4096, "pattern content: {spent}");
    }

    /// Applying a resource reads the resource element's own attributes (its
    /// units, region, template `href`, primitives…): each application is
    /// charged their bytes.
    #[test]
    fn test_resource_attributes_are_charged_per_application() {
        let pad = pad();
        let cases = [
            (
                format!(
                    "<mask id='m' maskUnits='{pad}userSpaceOnUse'><rect width='1' height='1' fill='white'/></mask>"
                ),
                "mask='url(#m)'",
            ),
            (
                format!(
                    "<clipPath id='c' clipPathUnits='{pad}userSpaceOnUse'><rect width='1' height='1'/></clipPath>"
                ),
                "clip-path='url(#c)'",
            ),
            (
                format!(
                    "<filter id='f' filterUnits='{pad}userSpaceOnUse'><feOffset dx='1'/></filter>"
                ),
                "filter='url(#f)'",
            ),
            (
                format!("<filter id='f'><feGaussianBlur stdDeviation='{pad}1'/></filter>"),
                "filter='url(#f)'",
            ),
            (
                format!(
                    "<pattern id='t' width='1' height='1'><rect width='1' height='1'/></pattern>\
                     <pattern id='p' href='{pad}#t' patternUnits='userSpaceOnUse'/>"
                ),
                "fill='url(#p)'",
            ),
            (
                format!(
                    "<linearGradient id='g'><stop offset='0' stop-color='red'/>\
                     <stop offset='1' stop-color='blue'/></linearGradient>\
                     <linearGradient id='h' href='{pad}#g'/>"
                ),
                "fill='url(#h)'",
            ),
        ];
        for (resource, reference) in &cases {
            let svg = doc(&format!(
                "<defs>{resource}</defs>{}",
                format!("<rect width='1' height='1' {reference}/>").repeat(50)
            ));
            let (spent, _) = draw_cost_spent(&svg);
            assert!(
                spent >= 50 * 4096,
                "{reference} ({}): {spent}",
                resource.len()
            );
        }
    }

    /// Values inherited from an ancestor and read again for every
    /// descendant drawn — a paint server reference, a dash array — are
    /// charged per draw.
    #[test]
    fn test_inherited_values_are_charged_per_draw() {
        let pad = pad();
        let paint = doc(&format!(
            "<linearGradient id='g'><stop offset='0' stop-color='red'/></linearGradient>\
             <g fill='url({pad}#g)'>{}</g>",
            "<rect width='1' height='1'/>".repeat(50)
        ));
        let (spent, _) = draw_cost_spent(&paint);
        assert!(spent >= 50 * 4096, "inherited paint: {spent}");

        let pattern = "1 ".repeat(2048);
        let dashed = doc(&format!(
            "<g stroke='black' stroke-dasharray='{pattern}'>{}</g>",
            "<line x1='0' y1='1' x2='1' y2='1'/>".repeat(50)
        ));
        let (spent, _) = draw_cost_spent(&dashed);
        assert!(spent >= 50 * 2048, "inherited dash array: {spent}");
    }

    /// With the charge in place, repeated attribute work ends the render
    /// once the draw-cost budget is spent, and reports it.
    #[test]
    fn test_attribute_work_is_bounded_by_the_draw_cost_budget() {
        let pad = pad();
        let svg = doc(&format!(
            "<defs><rect id='r' width='1' height='1' clip-path='{pad}'/></defs>{}",
            "<use href='#r'/>".repeat(100)
        ));
        let dom = crate::parse_svg(&svg).unwrap();
        let mut surface = Surface::new_raster_n32_premul(100, 100).unwrap();
        let outcome = render_svg_to_surface_with_options(
            &dom,
            &mut surface,
            &SvgRenderOptions::new().with_draw_cost_budget(10 * 4096),
        );
        assert!(outcome.budget_exceeded);
    }

    /// An ordinary document with many elements of typical attribute sizes
    /// renders in full.
    #[test]
    fn test_large_ordinary_document_renders_fully() {
        use std::fmt::Write;
        let mut body = String::from("<g fill='#336699' stroke='none'>");
        for i in 0..100_000 {
            let (x, y) = (i % 100, (i / 100) % 100);
            write!(
                body,
                "<rect class='cell c{i}' x='{x}' y='{y}' width='1' height='1' \
                 fill-rule='evenodd' visibility='visible' opacity='1'/>"
            )
            .unwrap();
        }
        body.push_str("</g>");
        let (_, cut) = draw_cost_spent(&doc(&body));
        assert!(!cut, "100k ordinary elements render fully");
    }

    /// Draw cost spent rendering `body` on an A4 page at 300 dpi (2480 x
    /// 3508 pixels) with `options`, and whether the render was cut short.
    fn a4_spent(body: &str, options: &SvgRenderOptions<'_>) -> (u64, bool) {
        let svg = format!(
            "<svg xmlns='http://www.w3.org/2000/svg' width='2480' height='3508'>{body}</svg>"
        );
        let dom = crate::parse_svg(&svg).unwrap();
        let working = styled_working_copy(&dom);
        let ctx = RenderContext::new(&working, options);
        let mut surface = Surface::new_raster_n32_premul(2480, 3508).unwrap();
        let viewport = Rect::from_xywh(0.0, 0.0, 2480.0, 3508.0);
        walk_dom(
            &working,
            &mut surface.canvas(),
            viewport,
            viewport,
            None,
            &ctx,
        );
        (
            options.draw_cost_budget - ctx.draw_cost.get(),
            ctx.cut_short.get(),
        )
    }

    /// A dense A4 page at 300 dpi — 400 000 small glyphs, or 300 000 small
    /// rectangles — fits the default draw-cost budget (it renders in well
    /// under a second). Each draw used to be charged a fixed cost growing
    /// with the canvas height (1 786 units per draw on this page), which
    /// the rasterizer does not spend: both pages were cut short. Charged on
    /// a sample of each page, scaled up.
    #[test]
    fn test_dense_a4_pages_fit_the_default_budget() {
        use std::fmt::Write;
        let options = text_options();
        assert_eq!(options.draw_cost_budget, MAX_RENDER_DRAW_COST);

        // 2 000 glyphs: 25 lines of 80 characters at 8 px.
        let line = "Lorem ipsum dolor sit amet, consectetur adipiscing elit, sed do eiusmod tempor";
        assert_eq!(line.chars().count() + 2, 80);
        let mut text = String::new();
        for i in 0..25 {
            write!(
                text,
                "<text x='{}' y='{}' font-size='8'>{line}..</text>",
                (i % 8) * 310,
                i * 137 % 3400 + 10
            )
            .unwrap();
        }
        let (glyphs, cut) = a4_spent(&text, &options);
        assert!(!cut);
        assert!(
            glyphs * 200 <= MAX_RENDER_DRAW_COST,
            "400k glyphs: {} units",
            glyphs * 200
        );

        // 3 000 4x4 rectangles scattered over the page.
        let mut rects = String::new();
        for i in 0..3000_u64 {
            write!(
                rects,
                "<rect x='{}' y='{}' width='4' height='4' fill='#c00'/>",
                i * 7919 % 2476,
                i * 104_729 % 3504
            )
            .unwrap();
        }
        let (shapes, cut) = a4_spent(&rects, &options);
        assert!(!cut);
        assert!(
            shapes * 100 <= MAX_RENDER_DRAW_COST,
            "300k rects: {} units",
            shapes * 100
        );
    }

    /// Open the filter layer of the element with id `e` in `svg` on a
    /// `width` x `height` canvas sized for as [`walk_dom`] does, and leave
    /// it open (closing it would run the filter): what it returned, and
    /// whether the render was cut short.
    fn open_page_filter(
        svg: &str,
        width: i32,
        height: i32,
    ) -> (Result<Option<LayerCharge>, ()>, bool) {
        let (mut opened, cut_short) = open_page_filters(svg, width, height, &["e"]);
        (opened.remove(0), cut_short)
    }

    /// Open the filter layers of the elements with the given `ids` in
    /// `svg`, one inside the other, as [`open_page_filter`] does: what each
    /// returned, and whether the render was cut short.
    fn open_page_filters(
        svg: &str,
        width: i32,
        height: i32,
        ids: &[&str],
    ) -> (Vec<Result<Option<LayerCharge>, ()>>, bool) {
        let dom = crate::parse_svg(svg).unwrap();
        let working = styled_working_copy(&dom);
        let options = SvgRenderOptions::default();
        let ctx = RenderContext::new(&working, &options);
        let mut surface = Surface::new_raster_n32_premul(width, height).unwrap();
        let mut canvas = surface.canvas();
        ctx.fit_open_layers_to(&canvas);
        let state = PresentationState::initial((scalar_from(width), scalar_from(height)));
        let opened = ids
            .iter()
            .map(|id| {
                let node = ctx.lookup(id).unwrap();
                open_filter_layer(node, &mut canvas, &ctx, &state.resolve(node))
            })
            .collect();
        (opened, ctx.cut_short.get())
    }

    /// A filter's passes run as its layer closes, after the deadline may
    /// have passed, so they count toward the work the layers open at once
    /// may cost. Four wide blurs (24 passes) over a layer three canvases
    /// wide on a 1000 x 1000 canvas, or four nested filtered groups, used
    /// to charge their passes to the pixel work alone: up to its whole
    /// remainder (seconds of filtering) then ran past the deadline.
    #[test]
    fn test_filter_passes_count_toward_work_at_close() {
        let blur = |sigma: u32, count: usize| {
            format!(
                "<filter id='f{sigma}' filterUnits='userSpaceOnUse' x='-1e6' y='-1e6' \
                 width='2e6' height='2e6'>{}</filter>",
                format!("<feGaussianBlur stdDeviation='{sigma}'/>").repeat(count)
            )
        };
        let svg = format!(
            "<svg xmlns='http://www.w3.org/2000/svg' width='1000' height='1000'>{}{}\
             <rect id='e' width='100%' height='100%' filter='url(#f3000)'/>\
             <g id='a' filter='url(#f1000)'><g id='b' filter='url(#f1000)'>\
             <rect width='100%' height='100%'/></g></g></svg>",
            blur(3000, 4),
            blur(1000, 1),
        );
        let (opened, cut_short) = open_page_filter(&svg, 1000, 1000);
        assert!(opened.is_err(), "{opened:?}");
        assert!(cut_short);

        let (opened, cut_short) = open_page_filters(&svg, 1000, 1000, &["a", "b"]);
        assert!(matches!(opened[0], Ok(Some(_))), "{opened:?}");
        assert!(opened[1].is_err(), "{opened:?}");
        assert!(cut_short);
    }

    /// A drop shadow on a whole A4 page at 300 dpi, a 4K frame or a
    /// 4096 x 4096 canvas, or a wide blur over a whole 4K frame, fits the
    /// default budget. The filter layer counts all of its passes toward the
    /// work the layers open at once leave for when they close, which used
    /// to be capped, on a canvas over 8.4 megapixels, at eight times its
    /// area: any page-size drop shadow (seven passes over a layer a little
    /// larger than the page) was refused, and the element not drawn at all.
    #[test]
    fn test_page_size_filters_fit_the_open_layer_cap() {
        let shadow = |width: i32, height: i32| {
            format!(
                "<g id='e' filter='url(#f)'><rect x='50' y='50' width='{}' height='{}' \
                 fill='#fff'/></g>",
                width - 100,
                height - 100
            )
        };
        let drop_shadow = "<feDropShadow dx='1' dy='1' stdDeviation='2'/>";
        for (width, height, filter, element) in [
            (2480, 3508, drop_shadow, shadow(2480, 3508)),
            (3840, 2160, drop_shadow, shadow(3840, 2160)),
            (4096, 4096, drop_shadow, shadow(4096, 4096)),
            (
                3840,
                2160,
                "<feGaussianBlur stdDeviation='50'/>",
                "<rect id='e' width='100%' height='100%' fill='teal' filter='url(#f)'/>".to_owned(),
            ),
        ] {
            let svg = format!(
                "<svg xmlns='http://www.w3.org/2000/svg' width='{width}' height='{height}'>\
                 <filter id='f'>{filter}</filter>{element}</svg>"
            );
            let (opened, cut_short) = open_page_filter(&svg, width, height);
            let charge = opened.expect("drawn").expect("filtered");
            assert!(charge.work > 8 * 1_000_000, "{width}x{height}: {charge:?}");
            assert!(!cut_short, "{width}x{height}");
        }
    }

    /// The same, end to end, on a small canvas with a pixel-work budget
    /// small enough that the open-layer cap is eight canvases, as on a
    /// page: the filtered element is drawn, and nothing is reported
    /// missing.
    #[test]
    fn test_canvas_size_filters_are_drawn() {
        for (filter, element) in [
            (
                "<feDropShadow dx='1' dy='1' stdDeviation='2'/>",
                "<g filter='url(#f)'><rect x='5' y='5' width='90' height='90' fill='blue'/></g>",
            ),
            (
                "<feGaussianBlur stdDeviation='2'/>",
                "<rect width='100%' height='100%' fill='blue' filter='url(#f)'/>",
            ),
        ] {
            let svg = doc(&format!("<filter id='f'>{filter}</filter>{element}"));
            let dom = crate::parse_svg(&svg).unwrap();
            let options = SvgRenderOptions::new().with_max_pixel_work(300_000);
            let mut surface = Surface::new_raster_n32_premul(100, 100).unwrap();
            let outcome = render_svg_to_surface_with_options(&dom, &mut surface, &options);
            assert!(!outcome.budget_exceeded, "{filter}");
            let center = pixel_at(&surface, 50, 50).unwrap();
            assert!(
                center.blue() > 200 && center.red() < 50,
                "{filter}: {center:?}"
            );
        }
    }

    /// Open the layers of the elements with the given `ids` in `svg` —
    /// group opacity, mask and filter, as `render_node` does — each inside
    /// the previous one, on a `width` x `height` canvas sized for as
    /// [`walk_dom`] does, and leave them open (closing them would run the
    /// filters and composite the masks), stopping at the first refused:
    /// whether each was opened, whether the render was cut short, and what
    /// the open layers then hold and leave for when they close, with the
    /// caps on both.
    fn open_nested_layers(
        svg: &str,
        width: i32,
        height: i32,
        ids: &[&str],
        options: &SvgRenderOptions<'_>,
    ) -> (Vec<bool>, bool, [u64; 4]) {
        let dom = crate::parse_svg(svg).unwrap();
        let working = styled_working_copy(&dom);
        let ctx = RenderContext::new(&working, options);
        let mut surface = Surface::new_raster_n32_premul(width, height).unwrap();
        let mut canvas = surface.canvas();
        ctx.fit_open_layers_to(&canvas);
        let mut state = PresentationState::initial((scalar_from(width), scalar_from(height)));
        let mut opened = Vec::new();
        for id in ids {
            let node = ctx.lookup(id).unwrap();
            state = state.resolve(node);
            let opacity = node.opacity.clamp(0.0, 1.0);
            let has_fill = !matches!(state.fill, SvgPaint::None);
            let has_stroke = !matches!(state.stroke, SvgPaint::None);
            let can_defer = is_leaf_shape(node) && (has_fill ^ has_stroke);
            let layer_opacity = (opacity < 1.0 && !can_defer).then_some(opacity);
            let layers = open_effect_layers(node, &mut canvas, &ctx, &state, layer_opacity);
            opened.push(layers.is_some());
            if layers.is_none() {
                break;
            }
        }
        let held = [
            ctx.open_layer_area.get(),
            ctx.max_open_layer_area.get(),
            ctx.close_work.get(),
            ctx.max_close_work.get(),
        ];
        (opened, ctx.cut_short.get(), held)
    }

    /// A page with a drop shadow on its content, `children` inside it, on a
    /// `width` x `height` canvas in device pixels.
    fn shadowed_page(width: i32, height: i32, children: &str) -> String {
        format!(
            "<svg xmlns='http://www.w3.org/2000/svg' width='{width}' height='{height}'>\
             <filter id='s'><feDropShadow dx='6' dy='6' stdDeviation='12'/></filter>\
             <filter id='b'><feGaussianBlur stdDeviation='50'/></filter>\
             <mask id='m'><rect width='100%' height='100%' fill='#fff'/></mask>\
             <g id='page' filter='url(#s)'>\
             <rect x='60' y='60' width='{}' height='{}' fill='#eee'/>{children}</g></svg>",
            width - 120,
            height - 120,
        )
    }

    /// What can go inside a page-size drop shadow and must still be drawn
    /// (the element with id `c`): a small translucent group, a translucent
    /// shape with both a fill and a stroke, a centred card covering most of
    /// the page with a translucent group, a masked group and a full-page
    /// wide blur.
    fn page_children(width: i32, height: i32) -> Vec<(&'static str, String)> {
        let (w, h) = (width * 85 / 100, height * 85 / 100);
        let (x, y) = ((width - w) / 2, (height - h) / 2);
        vec![
            (
                "translucent group",
                "<g id='c' opacity='0.5'><rect x='240' y='240' width='240' height='240' \
                 fill='red'/></g>"
                    .to_owned(),
            ),
            (
                "translucent fill and stroke",
                "<rect id='c' x='240' y='240' width='240' height='240' fill='red' stroke='#000' \
                 opacity='0.5'/>"
                    .to_owned(),
            ),
            (
                "translucent card",
                format!(
                    "<g id='c' opacity='0.7'><rect x='{x}' y='{y}' width='{w}' height='{h}' \
                     fill='red'/></g>"
                ),
            ),
            (
                "masked group",
                "<g id='c' mask='url(#m)'><rect x='240' y='240' width='240' height='240' \
                 fill='red'/></g>"
                    .to_owned(),
            ),
            (
                "full-page blur",
                "<rect id='c' width='100%' height='100%' fill='red' filter='url(#b)'/>".to_owned(),
            ),
        ]
    }

    /// Children of a page-size drop shadow are drawn: on an A4 page at
    /// 300 dpi or a 4096 x 4096 canvas, the shadow's seven passes over a
    /// layer a little larger than the page left nothing of the open-layer
    /// cap for a translucent group, a mask or a nested filter inside it,
    /// which was then not drawn at all. The memory the layers hold and the
    /// work they leave for when they close are now capped separately, and
    /// every kind of layer is checked against both.
    #[test]
    fn test_page_shadow_children_are_drawn() {
        let mut refused = Vec::new();
        for (width, height) in [(2480, 3508), (4096, 4096)] {
            for (what, child) in page_children(width, height) {
                // Over a 4096 x 4096 canvas, the shadow's passes and the
                // blur's are 16.3 canvases of pixel work: more than the
                // default pixel work (16 such canvases) on their own.
                let options = if width == 4096 && what == "full-page blur" {
                    SvgRenderOptions::new().with_max_pixel_work(1 << 29)
                } else {
                    SvgRenderOptions::new()
                };
                let svg = shadowed_page(width, height, &child);
                let (opened, cut_short, held) =
                    open_nested_layers(&svg, width, height, &["page", "c"], &options);
                if opened != [true, true] || cut_short {
                    refused.push(format!("{width}x{height} {what}: {opened:?} {held:?}"));
                }
            }
        }
        assert!(refused.is_empty(), "{refused:#?}");
    }

    /// The same, end to end, on a small canvas with a pixel-work budget
    /// small enough that the caps are those of a page: the shadowed page
    /// and what it holds are drawn, and nothing is reported missing.
    #[test]
    fn test_page_shadow_children_are_drawn_end_to_end() {
        for (what, child) in page_children(100, 100) {
            let svg = shadowed_page(100, 100, &child.replace("'240'", "'20'"))
                .replace(
                    "x='60' y='60' width='-20' height='-20'",
                    "x='5' y='5' width='90' height='90'",
                )
                .replace("stdDeviation='12'", "stdDeviation='2'")
                .replace("stdDeviation='50'", "stdDeviation='2'")
                .replace("dx='6' dy='6'", "dx='1' dy='1'")
                .replace("fill='red'", "fill='#00f'");
            let dom = crate::parse_svg(&svg).unwrap();
            let options = SvgRenderOptions::new().with_max_pixel_work(400_000);
            let mut surface = Surface::new_raster_n32_premul(100, 100).unwrap();
            let outcome = render_svg_to_surface_with_options(&dom, &mut surface, &options);
            assert!(!outcome.budget_exceeded, "{what}");
            let inside = pixel_at(&surface, 30, 30).unwrap();
            assert!(
                inside.blue() > 100 && inside.blue() > inside.green(),
                "{what}: {inside:?}"
            );
        }
    }

    /// The work the open layers leave for when they close — which runs
    /// after the deadline when it passes while they are open — stays
    /// bounded whatever the layers nest: under a second of filtering on a
    /// 1000 x 1000 canvas, and a fixed number of canvases on a large one.
    /// Filters with many passes over layers several canvases large are
    /// refused, both on their own and nested (they used to be charged only
    /// the clipped region, or only to the pixel work, and ran for seconds
    /// after the deadline), and so is everything nested in a stack that
    /// has used up the work at close, opacity and mask layers included.
    #[test]
    fn test_work_at_close_is_bounded() {
        let wide = |id: &str, sigma: u32, count: usize| {
            format!(
                "<filter id='{id}' filterUnits='userSpaceOnUse' x='-200%' y='-200%' \
                 width='500%' height='500%'>{}</filter>",
                format!("<feGaussianBlur stdDeviation='{sigma}'/>").repeat(count)
            )
        };
        for size in [1000_u64, 4096] {
            let side = i32::try_from(size).unwrap();
            let svg = format!(
                "<svg xmlns='http://www.w3.org/2000/svg' width='{size}' height='{size}'>{}{}\
                 <filter id='s'><feDropShadow dx='4' dy='4' stdDeviation='50'/></filter>\
                 <mask id='m'><rect width='100%' height='100%' fill='#fff'/></mask>\
                 <rect id='hostile' width='100%' height='100%' filter='url(#h)'/>\
                 <g id='a' filter='url(#w)'><g id='b' filter='url(#w)'>\
                 <g id='c' filter='url(#w)'><g id='d' filter='url(#w)'>\
                 <rect width='100%' height='100%'/></g></g></g></g>\
                 <g id='s1' filter='url(#s)'><g id='s2' filter='url(#s)'>\
                 <g id='s3' filter='url(#s)'><g id='s4' filter='url(#s)'>\
                 <g id='o' opacity='0.5'><g id='k' mask='url(#m)'>\
                 <rect width='100%' height='100%'/></g></g></g></g></g></g></svg>",
                wide("h", 3000, 4),
                wide("w", 1000, 1),
            );
            let canvas = size * size;
            let options = SvgRenderOptions::new();
            let check = |ids: &[&str]| {
                let (opened, cut_short, [area, max_area, work, max_work]) =
                    open_nested_layers(&svg, side, side, ids, &options);
                assert!(area <= max_area && work <= max_work, "{size} {ids:?}");
                assert!(max_area <= (DEFAULT_MAX_PIXEL_WORK / 4).max(8 * canvas));
                assert!(max_work <= max_area + 12 * canvas, "{size}: {max_work}");
                if size == 1000 {
                    assert!(max_work <= 80_000_000, "{max_work}");
                }
                (opened, cut_short)
            };
            // Four blurs, 24 passes over a layer nine canvases large.
            assert_eq!(check(&["hostile"]), (vec![false], true), "{size}");
            // Seven passes over a layer nine canvases large, nested: one
            // fits on the small canvas and none on the large one.
            let expected = if size == 1000 {
                vec![true, false]
            } else {
                vec![false]
            };
            assert_eq!(check(&["a", "b", "c", "d"]), (expected, true), "{size}");
            // Page-size drop shadows nested four deep, with a translucent
            // group and a mask inside: the large canvas runs out of work
            // at close before the end of the stack.
            let ids = ["s1", "s2", "s3", "s4", "o", "k"];
            let (opened, cut_short) = check(&ids);
            if size == 1000 {
                assert_eq!((opened, cut_short), (vec![true; 6], false));
            } else {
                assert!(cut_short && opened.len() < ids.len(), "{opened:?}");
            }
        }
    }

    /// A zigzag `legs` long between random points of the top and bottom
    /// rows of a 16 000 x 4 canvas: its fill cost, scanline crossings and
    /// area.
    fn zigzag_fill_cost(legs: u64) -> (u64, f64, f64) {
        let mut surface = Surface::new_raster_n32_premul(16_000, 4).unwrap();
        let canvas = surface.canvas();
        let mut builder = PathBuilder::new();
        builder.move_to(0.0, 0.0);
        let mut seed = 1_u64;
        for i in 0..legs {
            seed = seed
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            let x = scalar_from(i32::try_from((seed >> 33) % 16_000).unwrap());
            builder.line_to(x, if i % 2 == 0 { 4.0 } else { 0.0 });
        }
        let mut path = builder.build();
        path.set_fill_type(FillType::EvenOdd);
        let cost = fill_cost(&path, &Paint::new(), &canvas);
        #[allow(clippy::cast_precision_loss, reason = "small test counts")]
        let crossings = (legs * 4) as f64;
        let area = covered_area(Some(path.bounds()), &canvas.clip_bounds(), 0.0);
        (cost, crossings, area)
    }

    /// Edges crossing one another between scanlines make the rasterizer
    /// sort them anew on every scanline, in `a log a` for `a` of them: a
    /// path with many such legs is charged more per crossing. A million
    /// random legs across four rows ran at 26 ns a unit (the unit is about
    /// 19 ns) when every crossing was charged [`CROSSING_COST`]; a path
    /// with few legs still is.
    #[test]
    fn test_crossing_heavy_fills_are_charged_their_sorting() {
        let base = |legs: u64| DRAW_BASE_COST + (legs + 1) * FILL_POINT_COST;

        let (cost, crossings, area) = zigzag_fill_cost(1000);
        assert_eq!(
            cost,
            base(1000) + cost_units(crossings.mul_add(CROSSING_COST, area))
        );

        let legs = 1 << 16;
        let (cost, crossings, area) = zigzag_fill_cost(legs);
        let sorting = 16.0 / SORTED_CROSSINGS_LOG2;
        assert!(
            cost >= base(legs) + cost_units((crossings * CROSSING_COST).mul_add(sorting, area)),
            "{cost}"
        );
    }

    /// Graph paper: 400 lines 1000 units long, all dashed `2 3` (80 000
    /// dashes). Every line is dashed — there is no per-document dash cap —
    /// and nothing is reported missing.
    #[test]
    fn test_graph_paper_is_dashed_throughout() {
        use std::fmt::Write;
        let mut body = String::from(
            "<svg xmlns='http://www.w3.org/2000/svg' width='1000' height='1000'>\
             <g stroke='black' stroke-dasharray='2 3'>",
        );
        for i in 0..200 {
            let p = i * 5;
            write!(
                body,
                "<line x1='{p}' y1='0' x2='{p}' y2='1000'/><line x1='0' y1='{p}' x2='1000' y2='{p}'/>"
            )
            .unwrap();
        }
        body.push_str("</g></svg>");
        let surface = walk_with_context(
            &body,
            1000,
            1000,
            |_| {},
            |ctx, _| assert!(!ctx.cut_short.get(), "graph paper fits the budgets"),
        );
        // The last vertical line (x = 995) is dashed: ink in the dashes,
        // none in the gaps.
        let column = |x: i32| {
            (0..1000)
                .filter(|&y| !is_white(pixel_at(&surface, x, y).unwrap()))
                .count()
        };
        let (first, last) = (column(5), column(995));
        assert!(first < 900 && last < 900, "dashed: {first} {last}");
    }

    /// A stroke whose pattern would produce more than [`MAX_DASH_COUNT`]
    /// dashes is drawn solid, like Skia, and the render reports it.
    #[test]
    fn test_stroke_over_dash_count_is_solid_and_reported() {
        let mut d = String::from("M0 50");
        for i in 0..9 {
            d.push_str(if i % 2 == 0 { "H100000" } else { "H0" });
        }
        // 900 000 units at a period of 0.4 (one dash each): 2.25 M dashes.
        let svg = doc(&format!(
            "<path d='{d}' fill='none' stroke='red' stroke-width='10' stroke-dasharray='0.2'/>"
        ));
        let surface = walk_with_context(
            &svg,
            100,
            100,
            |_| {},
            |ctx, _| assert!(ctx.cut_short.get(), "falling back to solid is reported"),
        );
        for x in [3, 50, 97] {
            assert!(is_red(pixel_at(&surface, x, 50).unwrap()), "solid at x={x}");
        }
    }

    /// Dashes are charged to the draw cost, one [`DASH_COST`] each.
    #[test]
    fn test_dashes_are_charged_draw_cost() {
        let line = |dash: &str| {
            doc(&format!(
                "<line x1='0' y1='50' x2='100' y2='50' stroke='red' {dash}/>"
            ))
        };
        let (solid, _) = draw_cost_spent(&line(""));
        let (dashed, cut) = draw_cost_spent(&line("stroke-dasharray='1'"));
        assert!(!cut);
        // 100 units at a period of 2 (dash 1, gap 1): 50 dashes.
        assert!(dashed >= solid + 50 * DASH_COST, "{solid} {dashed}");
    }

    /// What rendering `svg` on a white 100 x 100 surface with `options`
    /// spent of the draw cost, whether it was cut short, the ink it left
    /// and how many gradient shaders it keeps built.
    fn spent_with(svg: &str, options: &SvgRenderOptions<'_>) -> (u64, bool, usize, usize) {
        let dom = crate::parse_svg(svg).unwrap();
        let working = styled_working_copy(&dom);
        let ctx = RenderContext::new(&working, options);
        let mut surface = Surface::new_raster_n32_premul(100, 100).unwrap();
        {
            let mut canvas = surface.canvas();
            canvas.clear(Color::WHITE);
            let viewport = Rect::from_xywh(0.0, 0.0, 100.0, 100.0);
            walk_dom(&working, &mut canvas, viewport, viewport, None, &ctx);
        }
        (
            options.draw_cost_budget - ctx.draw_cost.get(),
            ctx.cut_short.get(),
            ink(&surface).0,
            ctx.gradients.borrow().len(),
        )
    }

    fn gradient_doc(stops: usize, rects: &str) -> String {
        format!(
            "<defs><linearGradient id='g'>{}</linearGradient></defs>{rects}",
            "<stop offset='0.5' stop-color='blue'/>".repeat(stops)
        )
    }

    /// A gradient's stops are prepared once per gradient (and bounding box)
    /// and charged when they are, not on every draw (pass 12: 900 000 stops
    /// filled 200 times took 5 s uncharged).
    #[test]
    fn test_gradient_shaders_are_cached_and_charged_per_stop() {
        let options = SvgRenderOptions::default();
        let same = "<rect width='10' height='10' fill='url(#g)'/>".repeat(50);
        let (few, _, _, _) = spent_with(&doc(&gradient_doc(2, &same)), &options);
        let (many, cut, painted, built) = spent_with(&doc(&gradient_doc(10_002, &same)), &options);
        assert!(!cut && painted > 0);
        assert_eq!(built, 1, "one shader for 50 draws of the same box");
        let stops = 10_000 * GRADIENT_STOP_COST;
        assert!(many >= few + stops, "stops charged: {few} {many}");
        assert!(many < few + 2 * stops, "and charged once: {few} {many}");

        // Each object bounding box needs its own shader: three boxes, three
        // builds, each charged.
        let boxes = "<rect width='1' height='10' fill='url(#g)'/>\
                     <rect width='2' height='10' fill='url(#g)'/>\
                     <rect width='3' height='10' fill='url(#g)'/>";
        let (few, _, _, _) = spent_with(&doc(&gradient_doc(2, boxes)), &options);
        let (many, _, _, _) = spent_with(&doc(&gradient_doc(10_002, boxes)), &options);
        assert!(many >= few + 3 * stops, "{few} {many}");

        // A user-space gradient does not depend on the box.
        let user = doc(&format!(
            "<defs><linearGradient id='g' gradientUnits='userSpaceOnUse' x2='100'>{}\
             </linearGradient></defs>{boxes}",
            "<stop offset='0.5' stop-color='blue'/>".repeat(10_002)
        ));
        let (spent, _, _, built) = spent_with(&user, &options);
        assert_eq!(built, 1);
        assert!(spent < few + 2 * stops, "{few} {spent}");
    }

    /// The dashes of a dashed text stroke are charged per glyph by the
    /// glyph's outline (pass 12: they were never charged at all).
    #[test]
    fn test_text_dashes_are_charged() {
        let options = text_options();
        let text = |dash: &str| {
            doc(&format!(
                "<text x='5' y='80' font-size='80' fill='none' stroke='black' {dash}>AB</text>"
            ))
        };
        let (solid, _, _, _) = spent_with(&text(""), &options);
        let (dashed, cut, _, _) = spent_with(&text("stroke-dasharray='0.5'"), &options);
        assert!(!cut);
        // Each 80-unit glyph outline is well over 80 units long: at one
        // dash a unit, over 80 dashes a glyph.
        assert!(dashed >= solid + 2 * 80 * DASH_COST, "{solid} {dashed}");
    }

    /// Ordinary dashed prose is dashed and fits the budget: the dash count
    /// follows the glyph outlines, not the length of the line times the
    /// number of characters (pass 12: 400 characters were estimated at over
    /// a million dashes, drawn solid and reported).
    #[test]
    fn test_dashed_prose_is_dashed() {
        let options = text_options();
        let line = "AB BA ".repeat(67);
        let text = |dash: &str| {
            doc(&format!(
                "<text x='0' y='50' font-size='16' fill='none' stroke='black' {dash}>{line}</text>"
            ))
        };
        let (_, _, solid, _) = spent_with(&text(""), &options);
        let (_, cut, dashed, _) = spent_with(&text("stroke-dasharray='4 2'"), &options);
        assert!(!cut, "400 dashed characters fit the budget");
        assert!(dashed > 0 && dashed < solid, "dashed: {dashed} of {solid}");
    }

    /// A glyph whose outline would produce more than [`MAX_DASH_COUNT`]
    /// dashes is stroked solid, like any other stroke, and reported.
    #[test]
    fn test_glyph_over_dash_count_is_solid_and_reported() {
        let options = text_options();
        let text = |dash: &str| {
            doc(&format!(
                "<text x='5' y='80' font-size='80' fill='none' stroke='black' {dash}>A</text>"
            ))
        };
        let (_, _, solid, _) = spent_with(&text(""), &options);
        let (_, cut, ink, _) = spent_with(&text("stroke-dasharray='0.00001'"), &options);
        assert!(cut, "falling back to solid is reported");
        assert_eq!(ink, solid);
    }

    /// Text is shaped every time it is rendered, and each time charged per
    /// character and glyph, whether or not the glyphs have an outline to
    /// draw (pass 12: pattern content of 100 000 no-break spaces, which have
    /// none, shaped 1 400 times took 35 s). The test font gives every glyph
    /// an outline, so unpainted text stands in for outline-less glyphs here.
    #[test]
    fn test_text_shaping_is_charged_per_character() {
        let options = text_options();
        let spaces = "\u{a0}".repeat(1000);
        let pattern = |uses: usize| {
            doc(&format!(
                "<defs><pattern id='q' width='4' height='4' patternUnits='userSpaceOnUse'>\
                 <text x='0' y='3' font-size='0.01' fill='none'>{spaces}</text></pattern></defs>{}",
                "<rect width='1' height='1' fill='url(#q)'/>".repeat(uses)
            ))
        };
        let (one, _, _, _) = spent_with(&pattern(1), &options);
        let (eleven, cut, _, _) = spent_with(&pattern(11), &options);
        assert!(!cut);
        assert!(
            eleven - one >= 10 * 1000 * (SHAPE_CHAR_COST + GLYPH_COST),
            "{one} {eleven}"
        );
    }
}
