//! SVG DOM representation.

use crate::css::Stylesheet;
use skia_rs_core::{Color, Matrix, Point, Rect, Scalar};
use skia_rs_path::Path;
use std::collections::HashMap;

/// Maximum element nesting depth.
///
/// Accepted by the parser and walked by the renderer and stylesheet
/// application. Deeper documents are rejected at parse time (and deeper
/// programmatically built subtrees are ignored) so that the recursive DOM
/// walks cannot overflow the stack.
pub const MAX_NESTING_DEPTH: usize = 256;

/// SVG document.
#[derive(Debug, Clone)]
pub struct SvgDom {
    /// Root element.
    pub root: SvgNode,
    /// Width.
    pub width: Scalar,
    /// Height.
    pub height: Scalar,
    /// View box.
    pub view_box: Option<Rect>,
    /// `preserveAspectRatio` on the root `<svg>` (default `xMidYMid meet`).
    pub preserve_aspect_ratio: PreserveAspectRatio,
    /// Merged stylesheet extracted from `<style>` elements during parsing.
    ///
    /// Populated by `parse_svg`. Applied automatically by `render_svg` so
    /// that CSS-styled nodes inherit their declared properties. Empty when
    /// the source document contains no `<style>` blocks.
    pub stylesheet: Stylesheet,
}

impl Default for SvgDom {
    /// An empty document: a visible, fully opaque root `<svg>` element with
    /// no children, a zero intrinsic size, no `viewBox`, the default
    /// `preserveAspectRatio` and an empty stylesheet.
    fn default() -> Self {
        Self {
            root: SvgNode::new(SvgNodeKind::Svg),
            width: 0.0,
            height: 0.0,
            view_box: None,
            preserve_aspect_ratio: PreserveAspectRatio::default(),
            stylesheet: Stylesheet::default(),
        }
    }
}

impl SvgDom {
    /// Create a new empty SVG DOM.
    ///
    /// The root is a visible, opaque `<svg>` element, so children added to
    /// [`root`](Self::root) render. The intrinsic size starts at zero: set
    /// [`width`](Self::width) and [`height`](Self::height) (or a
    /// [`view_box`](Self::view_box)) before rendering, since a document
    /// with no area draws nothing.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Get the intrinsic size.
    #[must_use]
    pub const fn intrinsic_size(&self) -> (Scalar, Scalar) {
        (self.width, self.height)
    }

    /// Get the view box or calculate from size.
    #[must_use]
    pub fn get_view_box(&self) -> Rect {
        self.view_box
            .unwrap_or_else(|| Rect::from_xywh(0.0, 0.0, self.width, self.height))
    }
}

/// Horizontal alignment component of `preserveAspectRatio`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum AlignX {
    /// `xMin` — align the min edge (coefficient 0.0).
    Min,
    /// `xMid` — center (coefficient 0.5).
    #[default]
    Mid,
    /// `xMax` — align the max edge (coefficient 1.0).
    Max,
}

/// Vertical alignment component of `preserveAspectRatio`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum AlignY {
    /// `YMin` — align the min edge (coefficient 0.0).
    Min,
    /// `YMid` — center (coefficient 0.5).
    #[default]
    Mid,
    /// `YMax` — align the max edge (coefficient 1.0).
    Max,
}

/// The meet-or-slice scaling behaviour of `preserveAspectRatio`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum MeetOrSlice {
    /// Uniform scale that fits the whole viewBox inside the viewport
    /// (`min(sx, sy)`).
    #[default]
    Meet,
    /// Uniform scale that covers the whole viewport (`max(sx, sy)`).
    Slice,
}

/// `preserveAspectRatio` value (SVG 1.1 §7.8, `SkSVGPreserveAspectRatio`).
///
/// `align == None` selects anisotropic (non-uniform) scaling that stretches
/// the viewBox to exactly fill the viewport; otherwise scaling is isotropic
/// and `align`/`meet_or_slice` position the result.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PreserveAspectRatio {
    /// Alignment; `None` means `preserveAspectRatio="none"`.
    pub align: Option<(AlignX, AlignY)>,
    /// Meet or slice.
    pub meet_or_slice: MeetOrSlice,
}

impl Default for PreserveAspectRatio {
    /// The initial value is `xMidYMid meet` (SVG 1.1 §7.8).
    fn default() -> Self {
        Self {
            align: Some((AlignX::Mid, AlignY::Mid)),
            meet_or_slice: MeetOrSlice::Meet,
        }
    }
}

/// SVG node types.
#[derive(Debug, Clone, Default)]
pub enum SvgNodeKind {
    /// Root SVG element.
    Svg,
    /// Group element.
    #[default]
    Group,
    /// Rectangle.
    Rect(SvgRect),
    /// Circle.
    Circle(SvgCircle),
    /// Ellipse.
    Ellipse(SvgEllipse),
    /// Line.
    Line(SvgLine),
    /// Polyline.
    Polyline(Vec<Point>),
    /// Polygon.
    Polygon(Vec<Point>),
    /// Path.
    Path(Box<Path>),
    /// Text.
    Text(SvgText),
    /// Image.
    Image(SvgImage),
    /// Use (reference to another element).
    Use(String),
    /// Definitions.
    Defs,
    /// Linear gradient.
    LinearGradient(SvgLinearGradient),
    /// Radial gradient.
    RadialGradient(SvgRadialGradient),
    /// Clip path.
    ClipPath(String),
    /// Unknown element.
    Unknown(String),
}

/// SVG node (element in the DOM tree).
///
/// Presentation properties that participate in inheritance (`fill`,
/// `stroke`, `stroke_width`, `color`, `fill_opacity`, `stroke_opacity`) are
/// stored as `Option`: `None` means "not specified on this element, inherit
/// from the parent presentation context". Only the root defaults are
/// materialised (per `SkSVGPresentationAttributes::MakeInitial`) — see
/// `render::PresentationState`. `opacity` is *not* inherited (it composites
/// the element/group as a unit) so it stays a plain `Scalar` defaulting to
/// `1.0`.
#[derive(Debug, Clone)]
pub struct SvgNode {
    /// Node kind.
    pub kind: SvgNodeKind,
    /// Element ID.
    pub id: Option<String>,
    /// CSS classes.
    pub classes: Vec<String>,
    /// Transform matrix.
    pub transform: Matrix,
    /// Fill paint (`None` = inherit).
    pub fill: Option<SvgPaint>,
    /// Stroke paint (`None` = inherit).
    pub stroke: Option<SvgPaint>,
    /// Stroke width (`None` = inherit).
    pub stroke_width: Option<Scalar>,
    /// `color` property, the source of `currentColor` (`None` = inherit).
    pub color: Option<Color>,
    /// Fill opacity (`None` = inherit).
    pub fill_opacity: Option<Scalar>,
    /// Stroke opacity (`None` = inherit).
    pub stroke_opacity: Option<Scalar>,
    /// Element/group opacity (not inherited; default `1.0`).
    pub opacity: Scalar,
    /// Whether the element is displayed. `false` models `display: none`:
    /// the element and its whole subtree are not rendered. (The inherited
    /// `visibility` property is kept in `attributes["visibility"]`.)
    pub visible: bool,
    /// Child nodes.
    pub children: Vec<Self>,
    /// Custom attributes.
    pub attributes: HashMap<String, String>,
}

impl Default for SvgNode {
    /// A visible, fully opaque `<g>` with nothing specified — the same as
    /// [`SvgNode::new`] with [`SvgNodeKind::Group`]. (A field-wise default
    /// would be an invisible node of opacity zero.)
    fn default() -> Self {
        Self::new(SvgNodeKind::default())
    }
}

impl SvgNode {
    /// Create a new SVG node.
    ///
    /// All inherited presentation properties start unset (`None`) so that
    /// the render walk can resolve them against the parent presentation
    /// context. The `fill: black` initial value lives at the root of that
    /// context, not on every node.
    #[must_use]
    pub fn new(kind: SvgNodeKind) -> Self {
        Self {
            kind,
            id: None,
            classes: Vec::new(),
            transform: Matrix::IDENTITY,
            fill: None,
            stroke: None,
            stroke_width: None,
            color: None,
            fill_opacity: None,
            stroke_opacity: None,
            opacity: 1.0,
            visible: true,
            children: Vec::new(),
            attributes: HashMap::new(),
        }
    }

    /// Add a child node.
    pub fn add_child(&mut self, child: Self) {
        self.children.push(child);
    }

    /// Find a node by ID: the first match in document order, searching this
    /// node and all of its descendants.
    ///
    /// The search is iterative, so it is safe on arbitrarily deep
    /// (programmatically built) trees.
    #[must_use]
    pub fn find_by_id(&self, id: &str) -> Option<&Self> {
        let mut stack: Vec<&Self> = vec![self];
        while let Some(node) = stack.pop() {
            if node.id.as_deref() == Some(id) {
                return Some(node);
            }
            // Reversed so that children are visited in document order.
            stack.extend(node.children.iter().rev());
        }
        None
    }

    /// Get the bounds of this node: its own geometry for a shape, path or
    /// text, otherwise the union of its descendants' geometry.
    ///
    /// The walk is iterative, so it is safe on arbitrarily deep
    /// (programmatically built) trees.
    #[must_use]
    pub fn bounds(&self) -> Rect {
        let mut bounds = Rect::EMPTY;
        let mut stack: Vec<&Self> = vec![self];
        while let Some(node) = stack.pop() {
            match node.own_bounds() {
                Some(own) => bounds = bounds.join(&own),
                None => stack.extend(node.children.iter().rev()),
            }
        }
        bounds
    }

    /// Bounds of a graphics element's own geometry; `None` for containers
    /// (whose bounds are those of their children).
    fn own_bounds(&self) -> Option<Rect> {
        Some(match &self.kind {
            SvgNodeKind::Rect(r) => Rect::from_xywh(r.x, r.y, r.width, r.height),
            SvgNodeKind::Circle(c) => Rect::from_xywh(c.cx - c.r, c.cy - c.r, c.r * 2.0, c.r * 2.0),
            SvgNodeKind::Ellipse(e) => {
                Rect::from_xywh(e.cx - e.rx, e.cy - e.ry, e.rx * 2.0, e.ry * 2.0)
            }
            SvgNodeKind::Line(l) => Rect::new(
                l.x1.min(l.x2),
                l.y1.min(l.y2),
                l.x1.max(l.x2),
                l.y1.max(l.y2),
            ),
            SvgNodeKind::Path(p) => p.bounds(),
            SvgNodeKind::Polyline(points) | SvgNodeKind::Polygon(points) => points_bounds(points),
            SvgNodeKind::Text(t) => text_bounds(t),
            _ => return None,
        })
    }
}

/// Bounding box of a point list (`Rect::EMPTY` when there are no points).
fn points_bounds(points: &[Point]) -> Rect {
    let Some(first) = points.first() else {
        return Rect::EMPTY;
    };
    let mut bounds = Rect::new(first.x, first.y, first.x, first.y);
    for p in &points[1..] {
        bounds.left = bounds.left.min(p.x);
        bounds.top = bounds.top.min(p.y);
        bounds.right = bounds.right.max(p.x);
        bounds.bottom = bounds.bottom.max(p.y);
    }
    bounds
}

/// Approximate bounding box of a text run: the advance width of the content
/// (honouring `text-anchor`) by one em, positioned with the baseline at `y`
/// and a 0.8/0.2 ascent/descent split.
fn text_bounds(text: &SvgText) -> Rect {
    if text.content.is_empty() {
        return Rect::EMPTY;
    }
    let size = text.font_size.max(1.0);
    let width = skia_rs_text::Font::from_size(size).measure_text(&text.content);
    let left = match text.text_anchor {
        TextAnchor::Start => text.x,
        TextAnchor::Middle => text.x - width / 2.0,
        TextAnchor::End => text.x - width,
    };
    Rect::new(
        left,
        size.mul_add(-0.8, text.y),
        left + width,
        size.mul_add(0.2, text.y),
    )
}

/// SVG paint (fill or stroke).
#[derive(Debug, Clone)]
pub enum SvgPaint {
    /// Solid color.
    Color(Color),
    /// The `currentColor` keyword — resolves to the inherited `color`
    /// property at paint-build time (`SkSVGColor::Type::kCurrentColor`).
    CurrentColor,
    /// Reference to a gradient or pattern, with an optional fallback color
    /// used when the reference cannot be resolved (`url(#id) <color>`).
    Url(String, Option<Color>),
    /// No paint.
    None,
}

/// SVG rectangle.
#[derive(Debug, Clone, Copy, Default)]
pub struct SvgRect {
    /// X position.
    pub x: Scalar,
    /// Y position.
    pub y: Scalar,
    /// Width.
    pub width: Scalar,
    /// Height.
    pub height: Scalar,
    /// Horizontal corner radius.
    pub rx: Scalar,
    /// Vertical corner radius.
    pub ry: Scalar,
}

/// SVG circle.
#[derive(Debug, Clone, Copy, Default)]
pub struct SvgCircle {
    /// Center X.
    pub cx: Scalar,
    /// Center Y.
    pub cy: Scalar,
    /// Radius.
    pub r: Scalar,
}

/// SVG ellipse.
#[derive(Debug, Clone, Copy, Default)]
pub struct SvgEllipse {
    /// Center X.
    pub cx: Scalar,
    /// Center Y.
    pub cy: Scalar,
    /// Horizontal radius.
    pub rx: Scalar,
    /// Vertical radius.
    pub ry: Scalar,
}

/// SVG line.
#[derive(Debug, Clone, Copy, Default)]
pub struct SvgLine {
    /// Start X.
    pub x1: Scalar,
    /// Start Y.
    pub y1: Scalar,
    /// End X.
    pub x2: Scalar,
    /// End Y.
    pub y2: Scalar,
}

/// SVG text.
#[derive(Debug, Clone, Default)]
pub struct SvgText {
    /// X position.
    pub x: Scalar,
    /// Y position.
    pub y: Scalar,
    /// Text content.
    pub content: String,
    /// Font family.
    pub font_family: Option<String>,
    /// Font size.
    pub font_size: Scalar,
    /// Font weight.
    pub font_weight: u16,
    /// Text anchor.
    pub text_anchor: TextAnchor,
}

/// Text anchor alignment.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum TextAnchor {
    /// Start alignment.
    #[default]
    Start,
    /// Middle alignment.
    Middle,
    /// End alignment.
    End,
}

/// SVG image.
#[derive(Debug, Clone, Default)]
pub struct SvgImage {
    /// X position.
    pub x: Scalar,
    /// Y position.
    pub y: Scalar,
    /// Width.
    pub width: Scalar,
    /// Height.
    pub height: Scalar,
    /// Image href (data URI or URL).
    pub href: String,
}

/// SVG linear gradient.
#[derive(Debug, Clone, Default)]
pub struct SvgLinearGradient {
    /// Start X.
    pub x1: Scalar,
    /// Start Y.
    pub y1: Scalar,
    /// End X.
    pub x2: Scalar,
    /// End Y.
    pub y2: Scalar,
    /// Gradient stops.
    pub stops: Vec<GradientStop>,
    /// Spread method.
    pub spread: SpreadMethod,
    /// Gradient units.
    pub units: GradientUnits,
    /// Transform.
    pub transform: Matrix,
}

/// SVG radial gradient.
#[derive(Debug, Clone, Default)]
pub struct SvgRadialGradient {
    /// Center X.
    pub cx: Scalar,
    /// Center Y.
    pub cy: Scalar,
    /// Radius.
    pub r: Scalar,
    /// Focus X.
    pub fx: Scalar,
    /// Focus Y.
    pub fy: Scalar,
    /// Gradient stops.
    pub stops: Vec<GradientStop>,
    /// Spread method.
    pub spread: SpreadMethod,
    /// Gradient units.
    pub units: GradientUnits,
    /// Transform.
    pub transform: Matrix,
}

/// Gradient stop.
#[derive(Debug, Clone, Copy, Default)]
pub struct GradientStop {
    /// Offset (0.0 to 1.0).
    pub offset: Scalar,
    /// Color.
    pub color: Color,
    /// Opacity.
    pub opacity: Scalar,
}

/// Gradient spread method.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SpreadMethod {
    /// Pad (extend colors).
    #[default]
    Pad,
    /// Reflect.
    Reflect,
    /// Repeat.
    Repeat,
}

/// Gradient units.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum GradientUnits {
    /// User space coordinates.
    UserSpaceOnUse,
    /// Object bounding box.
    #[default]
    ObjectBoundingBox,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_svg_dom() {
        let mut dom = SvgDom::new();
        dom.width = 100.0;
        dom.height = 100.0;

        assert_eq!(dom.intrinsic_size(), (100.0, 100.0));
    }

    #[test]
    fn test_svg_node() {
        let mut group = SvgNode::new(SvgNodeKind::Group);
        group.id = Some("group1".to_string());

        let rect = SvgNode::new(SvgNodeKind::Rect(SvgRect {
            x: 10.0,
            y: 10.0,
            width: 50.0,
            height: 50.0,
            rx: 0.0,
            ry: 0.0,
        }));
        group.add_child(rect);

        assert_eq!(group.children.len(), 1);
        assert!(group.find_by_id("group1").is_some());
    }

    #[test]
    fn test_bounds_for_point_shapes_and_text() {
        let pts = vec![
            Point::new(10.0, 5.0),
            Point::new(110.0, 5.0),
            Point::new(60.0, 85.0),
        ];
        for kind in [
            SvgNodeKind::Polygon(pts.clone()),
            SvgNodeKind::Polyline(pts),
        ] {
            let b = SvgNode::new(kind).bounds();
            assert!((b.left - 10.0).abs() < 0.001 && (b.top - 5.0).abs() < 0.001);
            assert!((b.width() - 100.0).abs() < 0.001 && (b.height() - 80.0).abs() < 0.001);
        }
        assert!(
            SvgNode::new(SvgNodeKind::Polygon(Vec::new()))
                .bounds()
                .is_empty()
        );

        let text = SvgNode::new(SvgNodeKind::Text(SvgText {
            x: 10.0,
            y: 50.0,
            content: "Hi".to_string(),
            font_family: None,
            font_size: 20.0,
            font_weight: 400,
            text_anchor: TextAnchor::Start,
        }));
        let b = text.bounds();
        assert!((b.height() - 20.0).abs() < 0.001, "one em tall, got {b:?}");
        assert!(b.top < 50.0 && b.bottom > 50.0, "straddles the baseline");
        assert!(b.width() >= 0.0);
    }
    /// `Default` used to be derived, which made every default node — and
    /// the root of `SvgDom::new()` — invisible with opacity 0.
    #[test]
    fn test_defaults_are_visible_and_opaque() {
        let node = SvgNode::default();
        assert!(node.visible);
        assert!((node.opacity - 1.0).abs() < f32::EPSILON);
        assert!(matches!(node.kind, SvgNodeKind::Group));
        assert!(node.transform.is_identity());

        for dom in [SvgDom::new(), SvgDom::default()] {
            assert!(dom.root.visible);
            assert!((dom.root.opacity - 1.0).abs() < f32::EPSILON);
            assert!(matches!(dom.root.kind, SvgNodeKind::Svg));
            assert_eq!(dom.root.children.len(), 0);
            assert_eq!(dom.view_box, None);
            assert_eq!(dom.preserve_aspect_ratio, PreserveAspectRatio::default());
        }
    }

    /// `find_by_id` and `bounds` do not recurse, so a very deep
    /// programmatically built tree cannot overflow the stack.
    #[test]
    fn find_by_id_and_bounds_handle_very_deep_trees() {
        let mut node = SvgNode::new(SvgNodeKind::Rect(SvgRect {
            x: 1.0,
            y: 2.0,
            width: 3.0,
            height: 4.0,
            rx: 0.0,
            ry: 0.0,
        }));
        node.id = Some("leaf".into());
        for _ in 0..200_000 {
            let mut parent = SvgNode::new(SvgNodeKind::Group);
            parent.add_child(node);
            node = parent;
        }
        assert!(node.find_by_id("leaf").is_some());
        assert!(node.find_by_id("missing").is_none());
        let bounds = node.bounds();
        assert_eq!(
            (bounds.left, bounds.top, bounds.right, bounds.bottom),
            (1.0, 2.0, 4.0, 6.0)
        );
        // Dropping a tree this deep recursively would overflow the stack
        // too: take it apart from the top.
        let mut next = Some(node);
        while let Some(mut current) = next {
            next = current.children.pop();
        }
    }

    /// Document order is kept: the first of several matches wins.
    #[test]
    fn find_by_id_returns_the_first_match_in_document_order() {
        let mut root = SvgNode::new(SvgNodeKind::Group);
        let mut first = SvgNode::new(SvgNodeKind::Group);
        let mut nested = SvgNode::new(SvgNodeKind::Rect(SvgRect::default()));
        nested.id = Some("x".into());
        first.add_child(nested);
        let mut second = SvgNode::new(SvgNodeKind::Circle(SvgCircle::default()));
        second.id = Some("x".into());
        root.add_child(first);
        root.add_child(second);
        assert!(matches!(
            root.find_by_id("x").unwrap().kind,
            SvgNodeKind::Rect(_)
        ));
    }
}
