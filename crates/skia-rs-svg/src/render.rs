//! SVG rendering to canvas.
//!
//! Walks the `SvgDom`, resolves paint references (gradients), applies the
//! parsed CSS stylesheet, renders text via skia-rs-text glyph paths, and
//! decodes `<image>` data URIs through skia-rs-codec. Clip paths are
//! applied via `Canvas::clip_path` using the union of geometry inside
//! the referenced `<clipPath>` element.
//!
//! SVG documents are untrusted input, so the walk is bounded: recursion
//! depth is capped, `<use>` cycles are detected, and every render has a
//! node budget so reference fan-out cannot run (effectively) forever.

use crate::css::apply_stylesheet;
use crate::dom::{
    AlignX, AlignY, GradientStop, GradientUnits, MAX_NESTING_DEPTH, MeetOrSlice,
    PreserveAspectRatio, SpreadMethod, SvgDom, SvgImage, SvgNode, SvgNodeKind, SvgPaint, SvgRect,
    SvgText, TextAnchor,
};
use crate::parser::{GRADIENT_HREF_ATTR, ROOT_HEIGHT_PERCENT_ATTR, ROOT_WIDTH_PERCENT_ATTR};
use base64::Engine;
use base64::engine::general_purpose::STANDARD;
use skia_rs_canvas::{Canvas, ClipOp, SaveLayerFlags, SaveLayerRec, Surface};
use skia_rs_codec::decode_image;
use skia_rs_core::{Color, Color4f, Matrix, Point, Rect, Scalar};
use skia_rs_paint::{
    LinearGradient as PaintLinearGradient, Paint, RadialGradient as PaintRadialGradient, ShaderRef,
    StrokeCap, StrokeJoin, Style, TileMode,
};
use skia_rs_path::{DashEffect, FillType, Path, PathBuilder, PathEffectRef};
use skia_rs_text::Font;
use std::cell::{Cell, RefCell};
use std::collections::HashMap;
use std::rc::Rc;
use std::sync::Arc;

/// Maximum recursion depth of the render walk, counting both element nesting
/// and `<use>` indirection. Guards the stack for programmatically built DOMs
/// (parsed ones are already limited to [`MAX_NESTING_DEPTH`]) and for long
/// `<use>` chains.
const MAX_RENDER_DEPTH: usize = MAX_NESTING_DEPTH + 64;

/// Maximum number of nodes visited by one render (including nodes reached
/// repeatedly through `<use>` and nodes walked to build clip paths). Once
/// spent, the rest of the document is skipped. Bounds the work of documents
/// whose `<use>` references fan out exponentially.
const MAX_RENDER_NODES: u32 = 1_000_000;

/// Maximum number of simultaneously open opacity layers. Each layer
/// allocates a canvas-sized buffer, so deeper nesting renders without group
/// compositing rather than allocating without bound.
const MAX_LAYER_DEPTH: u32 = 16;

/// Maximum length of a gradient `href` chain followed to find inherited
/// stops. Also what terminates a reference cycle.
const MAX_GRADIENT_HREF_DEPTH: usize = 16;

/// Maximum `<use>` indirection followed while collecting clip geometry.
const MAX_CLIP_USE_DEPTH: usize = 32;

/// A dash pattern whose period is less than `1 / MAX_DASHES_PER_EXTENT` of
/// the shape's extent is not applied (the stroke is drawn solid): it would
/// be invisible and would cost an enormous number of dash segments.
const MAX_DASHES_PER_EXTENT: Scalar = 100_000.0;

/// Elements that are never rendered directly; their children must not be
/// drawn by the normal walk (`<symbol>` is handled separately because it
/// renders when instantiated by `<use>`).
const NON_RENDERED_ELEMENTS: &[&str] = &[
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
#[derive(Clone)]
struct PresentationState {
    /// Fill paint selector (initial: black).
    fill: SvgPaint,
    /// Stroke paint selector (initial: none).
    stroke: SvgPaint,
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
    dash_array: Option<Vec<Scalar>>,
    /// Dash phase in user units (initial: 0).
    dash_offset: Scalar,
    /// `visibility` (initial: visible). Unlike `display`, a hidden element
    /// still renders descendants that set `visibility="visible"`.
    visible: bool,
}

impl PresentationState {
    /// The document-root initial presentation state
    /// (`SkSVGPresentationAttributes::MakeInitial`).
    const fn initial() -> Self {
        Self {
            fill: SvgPaint::Color(Color::BLACK),
            stroke: SvgPaint::None,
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
        }
    }

    /// Derive the child state for `node`: start from the parent (inheritance)
    /// and override with any properties the element specifies.
    fn resolve(&self, node: &SvgNode) -> Self {
        let mut s = self.clone();
        // `color` is resolved first so that a `fill="currentColor"` on the
        // same element sees this element's `color`.
        if let Some(c) = node.color {
            s.color = c;
        }
        if let Some(f) = &node.fill {
            s.fill = f.clone();
        }
        if let Some(st) = &node.stroke {
            s.stroke = st.clone();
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
        if let Some(v) = node.attributes.get("stroke-dasharray") {
            if v.trim() != "inherit" {
                s.dash_array = parse_dash_array(v);
            }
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
fn parse_dash_array(s: &str) -> Option<Vec<Scalar>> {
    let s = s.trim();
    if s.is_empty() || s == "none" {
        return None;
    }
    let intervals: Vec<Scalar> = s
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

/// Resolved context passed through the render walk.
///
/// Built once at the top of `render_svg` so that every paint build has O(1)
/// access to gradient/clipPath lookup instead of re-walking the DOM for
/// each element. Also carries the per-render work limits.
struct RenderContext<'a> {
    /// id -> `SvgNode` for all nodes in the DOM that carry an id.
    defs: HashMap<String, &'a SvgNode>,
    /// Remaining node budget (see [`MAX_RENDER_NODES`]).
    budget: Cell<u32>,
    /// Nodes currently being rendered (the render call chain), used to
    /// reject `<use>` references that would re-enter one of them.
    active: RefCell<Vec<*const SvgNode>>,
    /// Number of currently open opacity layers.
    layers: Cell<u32>,
    /// Built clip paths, keyed by their `<clipPath>` node.
    clip_paths: RefCell<HashMap<*const SvgNode, Rc<Path>>>,
}

impl<'a> RenderContext<'a> {
    fn new(dom: &'a SvgDom) -> Self {
        let mut defs = HashMap::new();
        collect_defs(&dom.root, &mut defs, 0);
        Self {
            defs,
            budget: Cell::new(MAX_RENDER_NODES),
            active: RefCell::new(Vec::new()),
            layers: Cell::new(0),
            clip_paths: RefCell::new(HashMap::new()),
        }
    }

    fn lookup(&self, href: &str) -> Option<&'a SvgNode> {
        let id = href.trim().trim_start_matches('#');
        self.defs.get(id).copied()
    }

    /// Charge one node visit to the budget; `false` once it is exhausted.
    fn spend(&self) -> bool {
        let left = self.budget.get();
        if left == 0 {
            return false;
        }
        self.budget.set(left - 1);
        true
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
pub fn render_svg_to_surface(dom: &SvgDom, surface: &mut Surface) {
    let mut canvas = surface.canvas();
    render_svg(dom, &mut canvas);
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
pub fn render_svg(dom: &SvgDom, canvas: &mut Canvas<'_>) {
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

    render_dom_into_viewport(&working, canvas, viewport, view_box, None);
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
) {
    let usable = |r: &Rect| {
        r.left.is_finite()
            && r.top.is_finite()
            && r.width().is_finite()
            && r.height().is_finite()
            && r.width() > 0.0
            && r.height() > 0.0
    };
    if !usable(&view_box) || !usable(&viewport) {
        return;
    }

    let ctx = RenderContext::new(working);
    let content_matrix =
        compute_viewbox_matrix(&view_box, &viewport, working.preserve_aspect_ratio);
    let initial = PresentationState::initial();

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
            for ancestor in ancestors {
                displayed &= ancestor.visible;
                state = state.resolve(ancestor);
                canvas.concat(&ancestor.transform);
            }
            if displayed {
                render_node(target, canvas, &ctx, &state, ancestors.len(), true);
            }
        }
    } else {
        render_node(&working.root, canvas, &ctx, &initial, 0, false);
    }

    canvas.restore();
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
fn is_leaf_shape(node: &SvgNode) -> bool {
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
/// dimension (SVG 1.1 §9.2). Both are zero unless both are positive.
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
        SvgNodeKind::Polygon(points) if points.len() >= 3 => {
            b.add_polygon(points, true);
        }
        SvgNodeKind::Path(p) => return Some((**p).clone()),
        _ => return None,
    }
    Some(b.build())
}

/// Render a single SVG node under the inherited presentation `parent`.
///
/// `depth` is the recursion depth of the walk (element nesting plus `<use>`
/// indirection). `via_use` is true when `node` is the direct target of a
/// `<use>` (which is what makes a `<symbol>` render).
fn render_node(
    node: &SvgNode,
    canvas: &mut Canvas<'_>,
    ctx: &RenderContext<'_>,
    parent: &PresentationState,
    depth: usize,
    via_use: bool,
) {
    // `visible == false` is `display: none`: the whole subtree is skipped.
    if !node.visible || depth > MAX_RENDER_DEPTH || !ctx.spend() {
        return;
    }

    ctx.active.borrow_mut().push(std::ptr::from_ref(node));
    canvas.save();
    render_node_inner(node, canvas, ctx, parent, depth, via_use);
    canvas.restore();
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
    via_use: bool,
) {
    // Resolve this element's presentation state against the inherited one.
    let state = parent.resolve(node);

    canvas.concat(&node.transform);

    // clip-path reference applied before drawing the node contents.
    let clip_node = node
        .attributes
        .get("clip-path")
        .and_then(|href| extract_url_id(href))
        .and_then(|id| ctx.lookup(id))
        .filter(|n| matches!(n.kind, SvgNodeKind::ClipPath(_)));
    if let Some(clip_node) = clip_node {
        let path = ctx.clip_path_for(clip_node);
        if path.is_empty() {
            // A clip path with no geometry clips everything away.
            return;
        }
        canvas.clip_path(&path, ClipOp::Intersect, true);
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
    let layer_open = opacity < 1.0
        && !can_defer
        && !matches!(node.kind, SvgNodeKind::Image(_))
        && ctx.layers.get() < MAX_LAYER_DEPTH;
    if layer_open {
        ctx.layers.set(ctx.layers.get() + 1);
        let mut layer_paint = Paint::new();
        layer_paint.set_alpha(opacity);
        canvas.save_layer(&SaveLayerRec {
            bounds: None,
            paint: Some(&layer_paint),
            flags: SaveLayerFlags::default(),
        });
    }

    match &node.kind {
        SvgNodeKind::Use(href) => {
            if let Some(referenced) = ctx.lookup(href) {
                // A reference to a node that is already being rendered is a
                // cycle; skip it.
                if !ctx.is_active(referenced) {
                    render_node(referenced, canvas, ctx, &state, depth + 1, true);
                }
            }
        }
        SvgNodeKind::Group | SvgNodeKind::Svg => {
            for child in &node.children {
                render_node(child, canvas, ctx, &state, depth + 1, false);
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
                "symbol" => via_use,
                other => !NON_RENDERED_ELEMENTS.contains(&other),
            };
            if render_children {
                for child in &node.children {
                    render_node(child, canvas, ctx, &state, depth + 1, false);
                }
            }
        }
        _ => {
            if state.visible {
                draw_leaf(node, canvas, ctx, &state, deferred, opacity);
            }
        }
    }

    if layer_open {
        canvas.restore();
        ctx.layers.set(ctx.layers.get() - 1);
    }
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
) {
    if let SvgNodeKind::Image(img) = &node.kind {
        render_image(img, canvas, opacity);
        return;
    }

    let has_fill = !matches!(state.fill, SvgPaint::None);
    let has_stroke = !matches!(state.stroke, SvgPaint::None);

    // The bounding box is only needed for objectBoundingBox paint servers
    // and for sanity-checking the dash pattern.
    let needs_bounds = matches!(state.fill, SvgPaint::Url(..))
        || matches!(state.stroke, SvgPaint::Url(..))
        || (has_stroke && state.dash_array.is_some());
    let bounds = if needs_bounds {
        node.bounds()
    } else {
        Rect::EMPTY
    };

    let fill_paint = if has_fill {
        build_paint(
            &state.fill,
            Style::Fill,
            state.fill_opacity,
            deferred,
            state,
            ctx,
            bounds,
        )
    } else {
        None
    };

    let stroke_paint = if has_stroke {
        build_paint(
            &state.stroke,
            Style::Stroke,
            state.stroke_opacity,
            deferred,
            state,
            ctx,
            bounds,
        )
        .map(|mut paint| {
            paint.set_stroke_width(state.stroke_width);
            paint.set_stroke_cap(state.stroke_cap);
            paint.set_stroke_join(state.stroke_join);
            if let Some(effect) = build_dash_effect(state, bounds) {
                paint.set_path_effect(Some(effect));
            }
            paint
        })
    } else {
        None
    };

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
            render_text(text, canvas, fill_paint.as_ref(), stroke_paint.as_ref());
        }
        _ => {}
    }
}

/// Build a dash [`PathEffectRef`] from the resolved presentation state, or
/// `None` when dashing is disabled or the pattern is degenerate relative to
/// the shape (`bounds`): see [`MAX_DASHES_PER_EXTENT`].
fn build_dash_effect(state: &PresentationState, bounds: Rect) -> Option<PathEffectRef> {
    let intervals = state.dash_array.as_ref()?;
    let period: Scalar = intervals.iter().sum();
    let extent = bounds.width().abs().max(bounds.height().abs());
    if !period.is_finite()
        || !extent.is_finite()
        || !state.dash_offset.is_finite()
        || period * MAX_DASHES_PER_EXTENT < extent
    {
        return None;
    }
    let dash = DashEffect::new(intervals.clone(), state.dash_offset)?;
    Some(Arc::new(dash) as PathEffectRef)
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
fn build_clip_path(clip_node: &SvgNode, ctx: &RenderContext<'_>) -> Path {
    let mut builder = PathBuilder::new();
    for child in &clip_node.children {
        add_node_geometry(child, &mut builder, &Matrix::IDENTITY, ctx, 0, 0);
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
) {
    if !node.visible || depth > MAX_RENDER_DEPTH || !ctx.spend() {
        return;
    }
    let m = parent.concat(&node.transform);

    if let Some(path) = shape_path(node) {
        builder.add_path(&path.transformed(&m));
        return;
    }

    if let SvgNodeKind::Use(href) = &node.kind {
        if use_depth < MAX_CLIP_USE_DEPTH {
            if let Some(referenced) = ctx.lookup(href) {
                add_node_geometry(referenced, builder, &m, ctx, depth + 1, use_depth + 1);
            }
        }
        return;
    }

    // Recurse so groups inside clipPath contribute their geometry under the
    // accumulated transform.
    for child in &node.children {
        add_node_geometry(child, builder, &m, ctx, depth + 1, use_depth);
    }
}

/// Render a `<text>` element by converting each glyph to a path and
/// filling/stroking it. Uses skia-rs-text for glyph-to-path conversion.
fn render_text(
    text: &SvgText,
    canvas: &mut Canvas<'_>,
    fill_paint: Option<&Paint>,
    stroke_paint: Option<&Paint>,
) {
    if text.content.is_empty() {
        return;
    }

    let font = Font::from_size(text.font_size.max(1.0));
    let width = font.measure_text(&text.content);

    let anchor_offset = match text.text_anchor {
        TextAnchor::Start => 0.0,
        TextAnchor::Middle => -width / 2.0,
        TextAnchor::End => -width,
    };

    let mut x_offset = text.x + anchor_offset;
    let y_baseline = text.y;

    for ch in text.content.chars() {
        let glyph = font.char_to_glyph(ch);
        let advance = font.glyph_advance(glyph);

        if let Some(glyph_path) = font.glyph_path(glyph) {
            let translated = glyph_path.transformed(&Matrix::translate(x_offset, y_baseline));
            if let Some(paint) = fill_paint {
                canvas.draw_path(&translated, paint);
            }
            if let Some(paint) = stroke_paint {
                canvas.draw_path(&translated, paint);
            }
        }

        x_offset += advance;
    }
}

/// Render an `<image>` element. Supports `data:` URIs; falls back silently
/// for other schemes since network fetching is out of scope for this
/// crate.
fn render_image(img: &SvgImage, canvas: &mut Canvas<'_>, opacity: Scalar) {
    let Some(data) = decode_image_href(&img.href) else {
        return;
    };

    let Ok(image) = decode_image(&data) else {
        return;
    };

    #[allow(
        clippy::cast_precision_loss,
        reason = "decoded image dimensions are pixel counts far below 2^24; exact in f32"
    )]
    let target_w = if img.width > 0.0 {
        img.width
    } else {
        image.width() as Scalar
    };
    #[allow(
        clippy::cast_precision_loss,
        reason = "decoded image dimensions are pixel counts far below 2^24; exact in f32"
    )]
    let target_h = if img.height > 0.0 {
        img.height
    } else {
        image.height() as Scalar
    };
    let dst = Rect::from_xywh(img.x, img.y, target_w, target_h);

    let mut paint = Paint::new();
    paint.set_alpha(opacity);
    canvas.draw_image_rect(&image, None, &dst, Some(&paint));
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
    state: &PresentationState,
    ctx: &RenderContext<'_>,
    node_bounds: Rect,
) -> Option<Paint> {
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
            let server = ctx.lookup(url);
            // An objectBoundingBox gradient on geometry with a zero-width
            // or zero-height bounding box is not applied (SVG 1.1 §7.11):
            // only an explicit fallback color paints.
            if fallback.is_none() && server.is_some_and(|r| gradient_needs_bbox(r, node_bounds)) {
                return None;
            }
            let shader = server.and_then(|r| build_gradient_shader(r, node_bounds, ctx));
            if let Some(shader) = shader {
                paint.set_shader(Some(shader));
            } else {
                // Unresolvable reference: use the grammar's fallback color if
                // present, else Skia's fallback (black).
                let fb = fallback.unwrap_or(Color::BLACK);
                paint.set_color32(fb);
                base_alpha = Scalar::from(fb.alpha()) / 255.0;
            }
        }
    }

    paint.set_alpha((base_alpha * opacity_prop * deferred).clamp(0.0, 1.0));
    Some(paint)
}

/// Convert an SVG gradient node into a skia-rs-paint shader.
///
/// For `objectBoundingBox` units the gradient is defined in the unit square
/// and a local matrix maps it through the object's bounding box (composed as
/// `bbox × gradientTransform`), which yields the correct elliptical mapping
/// for non-square bounds. For `userSpaceOnUse` the coordinates are already in
/// user space and only `gradientTransform` applies.
fn build_gradient_shader(
    node: &SvgNode,
    object_bounds: Rect,
    ctx: &RenderContext<'_>,
) -> Option<ShaderRef> {
    if gradient_needs_bbox(node, object_bounds) {
        return None;
    }
    let stops = gradient_stops(node, ctx);
    match &node.kind {
        SvgNodeKind::LinearGradient(grad) => {
            let (colors, positions) = stops_to_colors(stops);
            if colors.is_empty() {
                return None;
            }
            let (start, end, local) = match grad.units {
                GradientUnits::ObjectBoundingBox => (
                    Point::new(grad.x1, grad.y1),
                    Point::new(grad.x2, grad.y2),
                    obb_matrix(object_bounds).concat(&grad.transform),
                ),
                GradientUnits::UserSpaceOnUse => (
                    Point::new(grad.x1, grad.y1),
                    Point::new(grad.x2, grad.y2),
                    grad.transform,
                ),
            };
            let tile_mode = spread_to_tile_mode(grad.spread);
            let mut gradient = PaintLinearGradient::new(start, end, colors, positions, tile_mode);
            if local != Matrix::IDENTITY {
                gradient = gradient.with_local_matrix(local);
            }
            Some(Arc::new(gradient) as ShaderRef)
        }
        SvgNodeKind::RadialGradient(grad) => {
            let (colors, positions) = stops_to_colors(stops);
            if colors.is_empty() {
                return None;
            }
            let (center, radius, local) = match grad.units {
                GradientUnits::ObjectBoundingBox => (
                    // Unit-square coords; the OBB matrix turns the unit circle
                    // into the (possibly elliptical) object-space region. A
                    // percentage radius resolves against the unit diagonal,
                    // which is 1, so the stored fraction is used directly.
                    Point::new(grad.cx, grad.cy),
                    grad.r,
                    obb_matrix(object_bounds).concat(&grad.transform),
                ),
                GradientUnits::UserSpaceOnUse => {
                    (Point::new(grad.cx, grad.cy), grad.r, grad.transform)
                }
            };
            let tile_mode = spread_to_tile_mode(grad.spread);
            let mut gradient =
                PaintRadialGradient::new(center, radius, colors, positions, tile_mode);
            if local != Matrix::IDENTITY {
                gradient = gradient.with_local_matrix(local);
            }
            Some(Arc::new(gradient) as ShaderRef)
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
pub fn render_svg_in_container(
    dom: &SvgDom,
    canvas: &mut Canvas<'_>,
    container_w: Scalar,
    container_h: Scalar,
) {
    render_in_container(dom, canvas, container_w, container_h, None);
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
    render_in_container(dom, canvas, container_w, container_h, Some(element_id));
}

fn render_in_container(
    dom: &SvgDom,
    canvas: &mut Canvas<'_>,
    container_w: Scalar,
    container_h: Scalar,
    only_id: Option<&str>,
) {
    let working = styled_working_copy(dom);

    // The document viewport is the container; a viewBox (when present) is
    // mapped into it, otherwise the mapping is identity.
    let viewport = Rect::from_xywh(0.0, 0.0, container_w, container_h);
    let view_box = working.view_box.unwrap_or(viewport);

    render_dom_into_viewport(&working, canvas, viewport, view_box, only_id);
}

/// Render an SVG string to a new surface.
#[must_use]
pub fn render_svg_string(svg: &str, width: i32, height: i32) -> Option<Surface> {
    let dom = crate::parse_svg(svg).ok()?;
    let mut surface = Surface::new_raster_n32_premul(width, height)?;

    {
        let mut canvas = surface.canvas();
        canvas.clear(Color::WHITE);
    }

    render_svg_to_surface(&dom, &mut surface);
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
        let ctx = RenderContext::new(&working);
        let mut surface = Surface::new_raster_n32_premul(20, 20).unwrap();
        {
            let mut canvas = surface.canvas();
            canvas.clear(Color::WHITE);
            let before = canvas.save_count();
            render_node(
                &working.root,
                &mut canvas,
                &ctx,
                &PresentationState::initial(),
                0,
                false,
            );
            assert_eq!(canvas.save_count(), before, "saves and layers balanced");
        }
        assert_eq!(ctx.layers.get(), 0);
        assert!(is_red(pixel_at(&surface, 10, 10).unwrap()));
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
        assert_eq!(parse_dash_array("4 2"), Some(vec![4.0, 2.0]));
        assert_eq!(parse_dash_array("4,2 , 1"), Some(vec![4.0, 2.0, 1.0]));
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
}
