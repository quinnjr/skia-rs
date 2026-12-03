//! SVG export functionality.
//!
//! This module provides functionality to convert an `SvgDom` back to SVG markup,
//! enabling round-trip editing and programmatic SVG generation.

use crate::dom::{
    AlignX, AlignY, GradientStop, GradientUnits, MAX_NESTING_DEPTH, MeetOrSlice,
    PreserveAspectRatio, SpreadMethod, SvgDom, SvgNode, SvgNodeKind, SvgPaint, TextAnchor,
};
use crate::parser::{GRADIENT_HREF_ATTR, ROOT_HEIGHT_PERCENT_ATTR, ROOT_WIDTH_PERCENT_ATTR};
use skia_rs_core::{Color, Matrix, Scalar};
use std::fmt::Write;

/// Options for SVG export.
#[derive(Debug, Clone)]
pub struct SvgExportOptions {
    /// Indent string (default: 2 spaces).
    pub indent: String,
    /// Include XML declaration.
    pub xml_declaration: bool,
    /// Pretty print with indentation.
    pub pretty_print: bool,
    /// Precision of the numbers written (coordinates, lengths, transform
    /// components, opacities).
    ///
    /// A value of magnitude 1 or more is rounded to at most this many
    /// decimal places. A smaller value keeps this many *significant* digits
    /// instead (at least one), so a tiny scale factor or coordinate is
    /// never rounded away: with a precision of 3, `12.34567` is written
    /// `12.346` and `0.000412345` is written `0.000412`. Trailing zeros are
    /// dropped. Every finite value therefore survives a round trip to
    /// within a relative error of `10^(1 - precision)` (for a precision of
    /// at least 1).
    pub precision: usize,
    /// Include default attributes.
    pub include_defaults: bool,
}

impl Default for SvgExportOptions {
    fn default() -> Self {
        Self {
            indent: "  ".to_string(),
            xml_declaration: true,
            pretty_print: true,
            precision: 3,
            include_defaults: false,
        }
    }
}

impl SvgExportOptions {
    /// Create options for minified output.
    #[must_use]
    pub const fn minified() -> Self {
        Self {
            indent: String::new(),
            xml_declaration: false,
            pretty_print: false,
            precision: 2,
            include_defaults: false,
        }
    }
}

/// Deepest level of indentation written when pretty printing: a deeper
/// element is indented like one at this depth, so the indentation of a
/// deeply nested tree cannot make the output grow with the square of its
/// depth.
const MAX_INDENT_DEPTH: usize = 32;

/// Export an SVG DOM to a string.
#[must_use]
pub fn export_svg(dom: &SvgDom) -> String {
    export_svg_with_options(dom, &SvgExportOptions::default())
}

/// Export an SVG DOM to a string with custom options.
#[must_use]
pub fn export_svg_with_options(dom: &SvgDom, options: &SvgExportOptions) -> String {
    let mut output = String::new();

    if options.xml_declaration {
        output.push_str("<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n");
    }

    // Start SVG element. A percentage root size is re-emitted verbatim.
    let root_dimension = |key: &str, value: Scalar| {
        dom.root.attributes.get(key).map_or_else(
            || format_scalar(value, options.precision),
            |v| escape_xml(v),
        )
    };
    write!(
        output,
        "<svg xmlns=\"http://www.w3.org/2000/svg\" width=\"{}\" height=\"{}\"",
        root_dimension(ROOT_WIDTH_PERCENT_ATTR, dom.width),
        root_dimension(ROOT_HEIGHT_PERCENT_ATTR, dom.height)
    )
    .unwrap();

    if let Some(vb) = &dom.view_box {
        write!(
            output,
            " viewBox=\"{} {} {} {}\"",
            format_scalar(vb.left, options.precision),
            format_scalar(vb.top, options.precision),
            format_scalar(vb.width(), options.precision),
            format_scalar(vb.height(), options.precision)
        )
        .unwrap();
    }

    if dom.preserve_aspect_ratio != PreserveAspectRatio::default() {
        write!(
            output,
            " preserveAspectRatio=\"{}\"",
            format_preserve_aspect_ratio(dom.preserve_aspect_ratio)
        )
        .unwrap();
    }

    // Presentation attributes on the root are inherited by the whole
    // document, so they must survive the round trip.
    export_common_attrs(&mut output, &dom.root, options);

    output.push('>');

    if options.pretty_print {
        output.push('\n');
    }

    // Export children
    for child in &dom.root.children {
        export_node(&mut output, child, options, 1);
    }

    output.push_str("</svg>");

    if options.pretty_print {
        output.push('\n');
    }

    output
}

#[allow(
    clippy::too_many_lines,
    reason = "one match arm per SVG element kind; splitting would scatter closely related serialization logic and harm readability"
)]
fn export_node(output: &mut String, node: &SvgNode, options: &SvgExportOptions, depth: usize) {
    // `visible == false` is `display: none`. Nodes nested beyond the depth
    // limit could not be parsed back, so they are dropped.
    if depth > MAX_NESTING_DEPTH {
        return;
    }
    // A hidden subtree is not rendered, but anything in it that carries an
    // id can still be referenced (a gradient, a clip path, a `<use>`
    // target), so only subtrees without ids are safe to leave out.
    if !node.visible && !options.include_defaults && !subtree_has_id(node, depth) {
        return;
    }

    let indent = if options.pretty_print {
        options.indent.repeat(depth.min(MAX_INDENT_DEPTH))
    } else {
        String::new()
    };

    let newline = if options.pretty_print { "\n" } else { "" };

    match &node.kind {
        SvgNodeKind::Svg | SvgNodeKind::Group => {
            // The root <svg> is written by `export_svg_with_options`; a
            // nested one is a container like <g>.
            let tag = if matches!(node.kind, SvgNodeKind::Svg) {
                "svg"
            } else {
                "g"
            };
            output.push_str(&indent);
            write!(output, "<{tag}").unwrap();
            if matches!(node.kind, SvgNodeKind::Svg) {
                export_kept_attrs(output, node, VIEWPORT_EXPORT_ATTRS);
            }
            export_common_attrs(output, node, options);

            if node.children.is_empty() {
                output.push_str("/>");
            } else {
                output.push('>');
                output.push_str(newline);

                for child in &node.children {
                    export_node(output, child, options, depth + 1);
                }

                output.push_str(&indent);
                write!(output, "</{tag}>").unwrap();
            }
            output.push_str(newline);
        }
        SvgNodeKind::Rect(rect) => {
            output.push_str(&indent);
            output.push_str("<rect");

            write!(
                output,
                " x=\"{}\" y=\"{}\" width=\"{}\" height=\"{}\"",
                format_scalar(rect.x, options.precision),
                format_scalar(rect.y, options.precision),
                format_scalar(rect.width, options.precision),
                format_scalar(rect.height, options.precision)
            )
            .unwrap();

            // Write both radii when either is set: a missing one reads back as
            // "auto" (copying the other), which would round square corners.
            if rect.rx != 0.0 || rect.ry != 0.0 {
                write!(
                    output,
                    " rx=\"{}\"",
                    format_scalar(rect.rx, options.precision)
                )
                .unwrap();
            }
            if rect.rx != 0.0 || rect.ry != 0.0 {
                write!(
                    output,
                    " ry=\"{}\"",
                    format_scalar(rect.ry, options.precision)
                )
                .unwrap();
            }

            export_common_attrs(output, node, options);
            output.push_str("/>");
            output.push_str(newline);
        }
        SvgNodeKind::Circle(circle) => {
            output.push_str(&indent);
            output.push_str("<circle");

            write!(
                output,
                " cx=\"{}\" cy=\"{}\" r=\"{}\"",
                format_scalar(circle.cx, options.precision),
                format_scalar(circle.cy, options.precision),
                format_scalar(circle.r, options.precision)
            )
            .unwrap();

            export_common_attrs(output, node, options);
            output.push_str("/>");
            output.push_str(newline);
        }
        SvgNodeKind::Ellipse(ellipse) => {
            output.push_str(&indent);
            output.push_str("<ellipse");

            write!(
                output,
                " cx=\"{}\" cy=\"{}\" rx=\"{}\" ry=\"{}\"",
                format_scalar(ellipse.cx, options.precision),
                format_scalar(ellipse.cy, options.precision),
                format_scalar(ellipse.rx, options.precision),
                format_scalar(ellipse.ry, options.precision)
            )
            .unwrap();

            export_common_attrs(output, node, options);
            output.push_str("/>");
            output.push_str(newline);
        }
        SvgNodeKind::Line(line) => {
            output.push_str(&indent);
            output.push_str("<line");

            write!(
                output,
                " x1=\"{}\" y1=\"{}\" x2=\"{}\" y2=\"{}\"",
                format_scalar(line.x1, options.precision),
                format_scalar(line.y1, options.precision),
                format_scalar(line.x2, options.precision),
                format_scalar(line.y2, options.precision)
            )
            .unwrap();

            export_common_attrs(output, node, options);
            output.push_str("/>");
            output.push_str(newline);
        }
        SvgNodeKind::Polyline(points) => {
            output.push_str(&indent);
            output.push_str("<polyline");
            export_points_attr(output, points, options);
            export_common_attrs(output, node, options);
            output.push_str("/>");
            output.push_str(newline);
        }
        SvgNodeKind::Polygon(points) => {
            output.push_str(&indent);
            output.push_str("<polygon");
            export_points_attr(output, points, options);
            export_common_attrs(output, node, options);
            output.push_str("/>");
            output.push_str(newline);
        }
        SvgNodeKind::Path(path) => {
            output.push_str(&indent);
            output.push_str("<path");

            let path_data = export_path_data(path, options);
            write!(output, " d=\"{path_data}\"").unwrap();

            export_common_attrs(output, node, options);
            output.push_str("/>");
            output.push_str(newline);
        }
        SvgNodeKind::Text(text) => {
            output.push_str(&indent);
            output.push_str("<text");

            write!(
                output,
                " x=\"{}\" y=\"{}\"",
                format_scalar(text.x, options.precision),
                format_scalar(text.y, options.precision)
            )
            .unwrap();

            if let Some(ref family) = text.font_family {
                write!(output, " font-family=\"{}\"", escape_xml(family)).unwrap();
            }

            write!(
                output,
                " font-size=\"{}\"",
                format_scalar(text.font_size, options.precision)
            )
            .unwrap();

            if text.font_weight != 400 {
                write!(output, " font-weight=\"{}\"", text.font_weight).unwrap();
            }

            match text.text_anchor {
                TextAnchor::Middle => output.push_str(" text-anchor=\"middle\""),
                TextAnchor::End => output.push_str(" text-anchor=\"end\""),
                TextAnchor::Start => {}
            }

            export_common_attrs(output, node, options);
            // Content that default white-space handling would change (leading,
            // trailing or repeated white space) only survives a re-parse
            // under `xml:space="preserve"`.
            if !node.attributes.contains_key("xml:space") && !is_space_collapsed(&text.content) {
                output.push_str(" xml:space=\"preserve\"");
            }
            output.push('>');
            output.push_str(&escape_xml(&text.content));
            output.push_str("</text>");
            output.push_str(newline);
        }
        SvgNodeKind::Image(image) => {
            output.push_str(&indent);
            output.push_str("<image");

            write!(
                output,
                " x=\"{}\" y=\"{}\" width=\"{}\" height=\"{}\"",
                format_scalar(image.x, options.precision),
                format_scalar(image.y, options.precision),
                format_scalar(image.width, options.precision),
                format_scalar(image.height, options.precision)
            )
            .unwrap();

            write!(output, " href=\"{}\"", escape_xml(&image.href)).unwrap();
            export_kept_attrs(output, node, &["preserveAspectRatio"]);

            export_common_attrs(output, node, options);
            output.push_str("/>");
            output.push_str(newline);
        }
        SvgNodeKind::Use(href) => {
            output.push_str(&indent);
            output.push_str("<use");
            write!(output, " href=\"{}\"", escape_xml(href)).unwrap();
            export_kept_attrs(output, node, &["width", "height"]);
            export_common_attrs(output, node, options);
            output.push_str("/>");
            output.push_str(newline);
        }
        SvgNodeKind::Defs => {
            output.push_str(&indent);
            output.push_str("<defs");
            export_common_attrs(output, node, options);
            output.push('>');
            output.push_str(newline);

            for child in &node.children {
                export_node(output, child, options, depth + 1);
            }

            output.push_str(&indent);
            output.push_str("</defs>");
            output.push_str(newline);
        }
        SvgNodeKind::LinearGradient(grad) => {
            output.push_str(&indent);
            output.push_str("<linearGradient");

            if let Some(ref id) = node.id {
                write!(output, " id=\"{}\"", escape_xml(id)).unwrap();
            }

            write!(
                output,
                " x1=\"{}\" y1=\"{}\" x2=\"{}\" y2=\"{}\"",
                format_scalar(grad.x1, options.precision),
                format_scalar(grad.y1, options.precision),
                format_scalar(grad.x2, options.precision),
                format_scalar(grad.y2, options.precision)
            )
            .unwrap();

            export_gradient_attrs(output, grad.spread, grad.units);
            export_gradient_href(output, node);

            if !grad.transform.is_identity() {
                export_gradient_transform_attr(output, &grad.transform, options);
            }

            output.push('>');
            output.push_str(newline);

            for stop in &grad.stops {
                export_gradient_stop(output, stop, options, depth + 1);
            }

            output.push_str(&indent);
            output.push_str("</linearGradient>");
            output.push_str(newline);
        }
        SvgNodeKind::RadialGradient(grad) => {
            output.push_str(&indent);
            output.push_str("<radialGradient");

            if let Some(ref id) = node.id {
                write!(output, " id=\"{}\"", escape_xml(id)).unwrap();
            }

            write!(
                output,
                " cx=\"{}\" cy=\"{}\" r=\"{}\"",
                format_scalar(grad.cx, options.precision),
                format_scalar(grad.cy, options.precision),
                format_scalar(grad.r, options.precision)
            )
            .unwrap();

            if differs(grad.fx, grad.cx) || differs(grad.fy, grad.cy) {
                write!(
                    output,
                    " fx=\"{}\" fy=\"{}\"",
                    format_scalar(grad.fx, options.precision),
                    format_scalar(grad.fy, options.precision)
                )
                .unwrap();
            }

            export_gradient_attrs(output, grad.spread, grad.units);
            export_gradient_href(output, node);

            if !grad.transform.is_identity() {
                export_gradient_transform_attr(output, &grad.transform, options);
            }

            output.push('>');
            output.push_str(newline);

            for stop in &grad.stops {
                export_gradient_stop(output, stop, options, depth + 1);
            }

            output.push_str(&indent);
            output.push_str("</radialGradient>");
            output.push_str(newline);
        }
        SvgNodeKind::ClipPath(id) => {
            output.push_str(&indent);
            let id = node.id.as_deref().unwrap_or(id);
            write!(output, "<clipPath id=\"{}\"", escape_xml(id)).unwrap();
            export_presentation_attrs(output, node, options);
            output.push('>');
            output.push_str(newline);

            for child in &node.children {
                export_node(output, child, options, depth + 1);
            }

            output.push_str(&indent);
            output.push_str("</clipPath>");
            output.push_str(newline);
        }
        SvgNodeKind::Unknown(tag) => {
            // A tag that is not a valid XML name cannot be written safely.
            if !is_xml_name(tag) {
                return;
            }
            output.push_str(&indent);
            write!(output, "<{tag}").unwrap();
            if tag == "symbol" {
                export_kept_attrs(output, node, VIEWPORT_EXPORT_ATTRS);
            }
            export_common_attrs(output, node, options);

            // `<style>` nodes carry their CSS source in the
            // `__text_content` attribute (populated by the parser).
            // Emit it inside CDATA (with any `]]>` split across two
            // sections so it cannot end the block early) so a re-parse
            // yields the same CSS we originally parsed.
            let text_content = node.attributes.get("__text_content");

            if node.children.is_empty() && text_content.is_none() {
                output.push_str("/>");
            } else {
                output.push('>');
                output.push_str(newline);

                if let Some(css) = text_content
                    && !css.is_empty()
                {
                    if options.pretty_print {
                        output.push_str(&options.indent.repeat((depth + 1).min(MAX_INDENT_DEPTH)));
                    }
                    // A "]]>" inside the CSS would end the CDATA section:
                    // split it across two sections.
                    // Characters XML cannot represent are dropped.
                    let css: String = css.chars().filter(|c| is_xml_char(*c)).collect();
                    let css = css.replace("]]>", "]]]]><![CDATA[>");
                    write!(output, "<![CDATA[{css}]]>").unwrap();
                    output.push_str(newline);
                }

                for child in &node.children {
                    export_node(output, child, options, depth + 1);
                }

                output.push_str(&indent);
                write!(output, "</{tag}>").unwrap();
            }
            output.push_str(newline);
        }
    }
}

/// Whether `node` or any descendant (within the nesting limit) has an id.
fn subtree_has_id(node: &SvgNode, depth: usize) -> bool {
    node.id.is_some()
        || (depth < MAX_NESTING_DEPTH
            && node
                .children
                .iter()
                .any(|child| subtree_has_id(child, depth + 1)))
}

/// Write the `href` of the gradient a gradient element inherits its stops
/// from, if it names one.
fn export_gradient_href(output: &mut String, node: &SvgNode) {
    if let Some(href) = node.attributes.get(GRADIENT_HREF_ATTR) {
        write!(output, " href=\"{}\"", escape_xml(href)).unwrap();
    }
}

/// Write `id` followed by the class/transform/presentation attributes.
fn export_common_attrs(output: &mut String, node: &SvgNode, options: &SvgExportOptions) {
    if let Some(ref id) = node.id {
        write!(output, " id=\"{}\"", escape_xml(id)).unwrap();
    }
    export_presentation_attrs(output, node, options);
}

/// Write the class, transform and presentation attributes of a node. Every
/// value is XML-escaped; attribute names are validated.
///
/// Inherited properties are written whenever the node specifies them (even
/// when equal to the initial value), because an explicit value overrides
/// whatever an ancestor set.
fn export_presentation_attrs(output: &mut String, node: &SvgNode, options: &SvgExportOptions) {
    // Classes
    if !node.classes.is_empty() {
        write!(output, " class=\"{}\"", escape_xml(&node.classes.join(" "))).unwrap();
    }

    // Transform
    if !node.transform.is_identity() {
        export_transform_attr(output, &node.transform, options);
    }

    // Fill. `None` means the property is unspecified (inherited), so emit
    // nothing; an explicit `SvgPaint::None` serializes as `fill="none"`.
    if let Some(ref fill) = node.fill {
        write!(output, " fill=\"{}\"", escape_xml(&format_paint(fill))).unwrap();
    }
    if let Some(ref stroke) = node.stroke {
        write!(output, " stroke=\"{}\"", escape_xml(&format_paint(stroke))).unwrap();
    }
    if let Some(sw) = node.stroke_width {
        write!(
            output,
            " stroke-width=\"{}\"",
            format_scalar(sw, options.precision)
        )
        .unwrap();
    }
    if let Some(color) = node.color {
        write!(output, " color=\"{}\"", format_color(color)).unwrap();
    }
    if let Some(fo) = node.fill_opacity {
        write!(
            output,
            " fill-opacity=\"{}\"",
            format_scalar(fo, options.precision)
        )
        .unwrap();
    }
    if let Some(so) = node.stroke_opacity {
        write!(
            output,
            " stroke-opacity=\"{}\"",
            format_scalar(so, options.precision)
        )
        .unwrap();
    }

    // Opacity (not inherited, so the initial value can be omitted).
    if differs(node.opacity, 1.0) {
        write!(
            output,
            " opacity=\"{}\"",
            format_scalar(node.opacity, options.precision)
        )
        .unwrap();
    }

    // `visible == false` models `display: none`.
    if !node.visible {
        output.push_str(" display=\"none\"");
    }

    // The inherited text properties: a `<text>` writes its resolved values
    // itself; any other element writes what it specifies, for the text
    // below it to inherit.
    if !matches!(node.kind, SvgNodeKind::Text(_)) {
        export_kept_attrs(output, node, &crate::css::TEXT_PROPERTIES);
    }

    // Custom attributes (except internal ones), in a deterministic order.
    let mut keys: Vec<(&str, &String)> = node
        .attributes
        .iter()
        .filter(|(key, _)| !key.starts_with("__") && is_xml_name(key))
        .filter_map(|(key, value)| Some((exported_attr_name(node, key)?, value)))
        .filter(|(name, _)| !is_standard_attr(&node.kind, name))
        .collect();
    keys.sort_by_key(|(name, _)| *name);
    for (name, value) in keys {
        write!(output, " {name}=\"{}\"", escape_xml(value)).unwrap();
    }
}

/// Whether the exporter writes the attribute `key` of a node of kind
/// `kind` itself (from typed DOM fields or a kept-attribute list); an entry
/// of the same name in `SvgNode::attributes` must not be written again (a
/// duplicate attribute is not well-formed XML).
///
/// Only the names written for *this* kind are excluded: the `x`/`width` of
/// a `<rect>` come from its typed geometry, but those of a `<pattern>` or a
/// `<mask>` exist only in its attributes and must be written from there.
fn is_standard_attr(kind: &SvgNodeKind, key: &str) -> bool {
    let common = matches!(
        key,
        "id" | "class"
            | "transform"
            | "fill"
            | "stroke"
            | "stroke-width"
            | "color"
            | "fill-opacity"
            | "stroke-opacity"
            | "opacity"
            | "display"
            | "xmlns"
            | "font-family"
            | "font-size"
            | "font-weight"
            | "text-anchor"
    );
    let structural: &[&str] = match kind {
        // The root writes its size, viewBox and preserveAspectRatio from
        // `SvgDom`; a nested `<svg>` writes VIEWPORT_EXPORT_ATTRS.
        SvgNodeKind::Svg => VIEWPORT_EXPORT_ATTRS,
        SvgNodeKind::Unknown(tag) if tag == "symbol" => VIEWPORT_EXPORT_ATTRS,
        SvgNodeKind::Rect(_) => &["x", "y", "width", "height", "rx", "ry"],
        SvgNodeKind::Circle(_) => &["cx", "cy", "r"],
        SvgNodeKind::Ellipse(_) => &["cx", "cy", "rx", "ry"],
        SvgNodeKind::Line(_) => &["x1", "y1", "x2", "y2"],
        SvgNodeKind::Polyline(_) | SvgNodeKind::Polygon(_) => &["points"],
        SvgNodeKind::Path(_) => &["d"],
        SvgNodeKind::Text(_) => &["x", "y"],
        SvgNodeKind::Image(_) => &["x", "y", "width", "height", "href", "preserveAspectRatio"],
        SvgNodeKind::Use(_) => &["href", "width", "height"],
        SvgNodeKind::LinearGradient(_) => &["x1", "y1", "x2", "y2", "href"],
        SvgNodeKind::RadialGradient(_) => &["cx", "cy", "r", "fx", "fy", "href"],
        _ => &[],
    };
    common || structural.contains(&key)
}

/// The name a kept attribute `key` of `node` is written under, or `None`
/// when it must not be written.
///
/// The parser stores an `xlink:` attribute under both its local name and
/// its prefixed form; the output declares no `xlink` namespace, so the
/// local (SVG 2) name is written, once. Any other prefix but the
/// predeclared `xml` would be undeclared too, so such attributes are left
/// out.
fn exported_attr_name<'a>(node: &SvgNode, key: &'a str) -> Option<&'a str> {
    match key.split_once(':') {
        None | Some(("xml", _)) => Some(key),
        Some(("xlink", local)) if !node.attributes.contains_key(local) => Some(local),
        Some(_) => None,
    }
}

/// Whether `name` is safe to write as an XML element or attribute name: a
/// letter or `_` followed by letters, digits, `-`, `_`, `.` or `:`.
fn is_xml_name(name: &str) -> bool {
    let mut chars = name.chars();
    chars.next().is_some_and(|c| c.is_alphabetic() || c == '_')
        && chars.all(|c| c.is_alphanumeric() || matches!(c, '-' | '_' | '.' | ':'))
}

/// Serialize a `preserveAspectRatio` value.
fn format_preserve_aspect_ratio(par: PreserveAspectRatio) -> String {
    let Some((ax, ay)) = par.align else {
        return "none".to_string();
    };
    let x = match ax {
        AlignX::Min => "xMin",
        AlignX::Mid => "xMid",
        AlignX::Max => "xMax",
    };
    let y = match ay {
        AlignY::Min => "YMin",
        AlignY::Mid => "YMid",
        AlignY::Max => "YMax",
    };
    let suffix = match par.meet_or_slice {
        MeetOrSlice::Meet => "",
        MeetOrSlice::Slice => " slice",
    };
    format!("{x}{y}{suffix}")
}

/// Emit a gradient transform attribute (`gradientTransform=...`) — same
/// matrix encoding as `export_transform_attr`, different attribute name
/// per SVG 1.1 §13.2.3.
fn export_gradient_transform_attr(
    output: &mut String,
    matrix: &Matrix,
    options: &SvgExportOptions,
) {
    let mut buf = String::new();
    export_transform_attr(&mut buf, matrix, options);
    // export_transform_attr writes ` transform="..."` — rewrite the
    // attribute name in place so we don't duplicate its formatting logic.
    let replaced = buf.replacen(" transform=", " gradientTransform=", 1);
    output.push_str(&replaced);
}

fn export_transform_attr(output: &mut String, matrix: &Matrix, options: &SvgExportOptions) {
    let v = &matrix.values;

    // Special cases, recognised only when exact: a near-identity component
    // (a scale of 1.0004, a skew of 0.0005) is real and must be written.
    let is_translate =
        !differs(v[0], 1.0) && !differs(v[1], 0.0) && !differs(v[3], 0.0) && !differs(v[4], 1.0);

    let is_scale =
        !differs(v[1], 0.0) && !differs(v[3], 0.0) && !differs(v[2], 0.0) && !differs(v[5], 0.0);

    if is_translate && (differs(v[2], 0.0) || differs(v[5], 0.0)) {
        write!(
            output,
            " transform=\"translate({}, {})\"",
            format_scalar(v[2], options.precision),
            format_scalar(v[5], options.precision)
        )
        .unwrap();
    } else if is_scale && (differs(v[0], 1.0) || differs(v[4], 1.0)) {
        if differs(v[0], v[4]) {
            write!(
                output,
                " transform=\"scale({}, {})\"",
                format_scalar(v[0], options.precision),
                format_scalar(v[4], options.precision)
            )
            .unwrap();
        } else {
            write!(
                output,
                " transform=\"scale({})\"",
                format_scalar(v[0], options.precision)
            )
            .unwrap();
        }
    } else {
        // Use matrix form
        write!(
            output,
            " transform=\"matrix({}, {}, {}, {}, {}, {})\"",
            format_scalar(v[0], options.precision),
            format_scalar(v[3], options.precision),
            format_scalar(v[1], options.precision),
            format_scalar(v[4], options.precision),
            format_scalar(v[2], options.precision),
            format_scalar(v[5], options.precision)
        )
        .unwrap();
    }
}

fn export_points_attr(
    output: &mut String,
    points: &[skia_rs_core::Point],
    options: &SvgExportOptions,
) {
    output.push_str(" points=\"");
    for (i, p) in points.iter().enumerate() {
        if i > 0 {
            output.push(' ');
        }
        write!(
            output,
            "{},{}",
            format_scalar(p.x, options.precision),
            format_scalar(p.y, options.precision)
        )
        .unwrap();
    }
    output.push('"');
}

fn export_path_data(path: &skia_rs_path::Path, options: &SvgExportOptions) -> String {
    use skia_rs_core::Point;
    use skia_rs_path::PathElement;

    let mut data = String::new();
    // Track the current point so conics can be subdivided from their true
    // start; also remember the last move for `Z` handling.
    let mut current = Point::new(0.0, 0.0);
    let mut subpath_start = Point::new(0.0, 0.0);

    for elem in path {
        match elem {
            PathElement::Move(p) => {
                write!(
                    data,
                    "M{} {}",
                    format_scalar(p.x, options.precision),
                    format_scalar(p.y, options.precision)
                )
                .unwrap();
                current = p;
                subpath_start = p;
            }
            PathElement::Line(p) => {
                write!(
                    data,
                    "L{} {}",
                    format_scalar(p.x, options.precision),
                    format_scalar(p.y, options.precision)
                )
                .unwrap();
                current = p;
            }
            PathElement::Quad(p1, p2) => {
                write!(
                    data,
                    "Q{} {} {} {}",
                    format_scalar(p1.x, options.precision),
                    format_scalar(p1.y, options.precision),
                    format_scalar(p2.x, options.precision),
                    format_scalar(p2.y, options.precision)
                )
                .unwrap();
                current = p2;
            }
            PathElement::Conic(p1, p2, w) => {
                // SVG has no conic primitive. Subdivide into a quad spline
                // via SkConic::chopIntoQuadsPOW2-equivalent math (see
                // `conic_to_quads`) instead of dropping the weight with a
                // single naive quad, which distorts the curve.
                for (ctrl, end) in conic_to_quads(current, p1, p2, w) {
                    write!(
                        data,
                        "Q{} {} {} {}",
                        format_scalar(ctrl.x, options.precision),
                        format_scalar(ctrl.y, options.precision),
                        format_scalar(end.x, options.precision),
                        format_scalar(end.y, options.precision)
                    )
                    .unwrap();
                }
                current = p2;
            }
            PathElement::Cubic(p1, p2, p3) => {
                write!(
                    data,
                    "C{} {} {} {} {} {}",
                    format_scalar(p1.x, options.precision),
                    format_scalar(p1.y, options.precision),
                    format_scalar(p2.x, options.precision),
                    format_scalar(p2.y, options.precision),
                    format_scalar(p3.x, options.precision),
                    format_scalar(p3.y, options.precision)
                )
                .unwrap();
                current = p3;
            }
            PathElement::Close => {
                data.push('Z');
                current = subpath_start;
            }
        }
    }

    data
}

/// Subdivide a single conic (rational quadratic) into a spline of ordinary
/// quads, returning each quad's `(control, end)` pair. Port of
/// `SkConic::computeQuadPOW2` + `chopIntoQuadsPOW2` (SkGeometry.cpp) at a
/// fixed tolerance of 0.25, matching Skia's default conic→quad conversion.
fn conic_to_quads(
    start: skia_rs_core::Point,
    ctrl: skia_rs_core::Point,
    end: skia_rs_core::Point,
    w: f32,
) -> Vec<(skia_rs_core::Point, skia_rs_core::Point)> {
    use skia_rs_core::Point;

    // Recursive chop to 2^pow2 quads, emitting (ctrl, end) for each.
    fn subdivide(
        p0: skia_rs_core::Point,
        p1: skia_rs_core::Point,
        p2: skia_rs_core::Point,
        w: f32,
        level: i32,
        out: &mut Vec<(skia_rs_core::Point, skia_rs_core::Point)>,
    ) {
        if level == 0 {
            out.push((p1, p2));
            return;
        }
        // SkConic::chop: split at the parametric midpoint.
        let scale = 1.0 / (1.0 + w);
        let t0 = Point::new(p0.x * scale, p0.y * scale);
        let t1 = Point::new(p1.x * (w * scale), p1.y * (w * scale));
        let t2 = Point::new(p2.x * scale, p2.y * scale);
        let cp1 = Point::new(t0.x + t1.x, t0.y + t1.y);
        let cp3 = Point::new(t1.x + t2.x, t1.y + t2.y);
        let cp2 = Point::new(
            0.5f32.mul_add(t2.x, 0.5f32.mul_add(t0.x, t1.x)),
            0.5f32.mul_add(t2.y, 0.5f32.mul_add(t0.y, t1.y)),
        );
        let new_w = w.mul_add(0.5, 0.5).sqrt();
        subdivide(p0, cp1, cp2, new_w, level - 1, out);
        subdivide(cp2, cp3, p2, new_w, level - 1, out);
    }

    // computeQuadPOW2 with tol = 0.25.
    const TOL: f32 = 0.25;
    const MAX_POW2: i32 = 5;

    // Degenerate/invalid weight: a single quad through the control point.
    if !w.is_finite() || w <= 0.0 {
        return vec![(ctrl, end)];
    }

    let a = w - 1.0;
    let k = a / (4.0 * (2.0 + a));
    let ex = k * (2.0f32.mul_add(-ctrl.x, start.x) + end.x);
    let ey = k * (2.0f32.mul_add(-ctrl.y, start.y) + end.y);
    let mut error = ex.hypot(ey);
    let mut pow2 = 0;
    while pow2 < MAX_POW2 {
        if error <= TOL {
            break;
        }
        error *= 0.25;
        pow2 += 1;
    }

    let mut out = Vec::with_capacity(1 << pow2);
    subdivide(start, ctrl, end, w, pow2, &mut out);
    out
}

fn export_gradient_attrs(output: &mut String, spread: SpreadMethod, units: GradientUnits) {
    match spread {
        SpreadMethod::Reflect => output.push_str(" spreadMethod=\"reflect\""),
        SpreadMethod::Repeat => output.push_str(" spreadMethod=\"repeat\""),
        SpreadMethod::Pad => {} // default
    }

    match units {
        GradientUnits::UserSpaceOnUse => output.push_str(" gradientUnits=\"userSpaceOnUse\""),
        GradientUnits::ObjectBoundingBox => {} // default
    }
}

fn export_gradient_stop(
    output: &mut String,
    stop: &GradientStop,
    options: &SvgExportOptions,
    depth: usize,
) {
    let indent = if options.pretty_print {
        options.indent.repeat(depth.min(MAX_INDENT_DEPTH))
    } else {
        String::new()
    };
    let newline = if options.pretty_print { "\n" } else { "" };

    output.push_str(&indent);
    write!(
        output,
        "<stop offset=\"{}\" stop-color=\"{}\"",
        format_scalar(stop.offset, options.precision),
        format_color(stop.color)
    )
    .unwrap();

    if differs(stop.opacity, 1.0) {
        write!(
            output,
            " stop-opacity=\"{}\"",
            format_scalar(stop.opacity, options.precision)
        )
        .unwrap();
    }

    output.push_str("/>");
    output.push_str(newline);
}

fn format_paint(paint: &SvgPaint) -> String {
    match paint {
        SvgPaint::Color(color) => format_color(*color),
        SvgPaint::CurrentColor => "currentColor".to_string(),
        SvgPaint::Url(url, fallback) => fallback.map_or_else(
            || format!("url({url})"),
            |color| format!("url({url}) {}", format_color(color)),
        ),
        SvgPaint::None => "none".to_string(),
    }
}

fn format_color(color: Color) -> String {
    if color.alpha() == 255 {
        format!(
            "#{:02x}{:02x}{:02x}",
            color.red(),
            color.green(),
            color.blue()
        )
    } else {
        format!(
            "rgba({}, {}, {}, {})",
            color.red(),
            color.green(),
            color.blue(),
            f32::from(color.alpha()) / 255.0
        )
    }
}

/// `true` unless `a` and `b` are exactly equal.
fn differs(a: Scalar, b: Scalar) -> bool {
    (a - b) != 0.0
}

/// Format a number as described on [`SvgExportOptions::precision`].
fn format_scalar(value: Scalar, precision: usize) -> String {
    /// More decimal places than the smallest positive `f32` (about
    /// `1.4e-45`) needs for its leading digits.
    const MAX_DECIMALS: usize = 60;

    // NaN/infinity are not SVG numbers.
    if !value.is_finite() {
        return "0".to_string();
    }
    let magnitude = value.abs();
    let decimals = if magnitude >= 1.0 || magnitude == 0.0 {
        precision
    } else {
        // Zeros between the decimal point and the first significant digit
        // (0.5 -> 0, 0.05 -> 1, 0.0004 -> 3), then the significant digits.
        let exponent = skia_rs_core::cast::ceil_to_i32(-magnitude.log10());
        let leading_zeros = usize::try_from(exponent.max(1) - 1).unwrap_or(0);
        leading_zeros + precision.max(1)
    }
    .min(MAX_DECIMALS);
    let formatted = format!("{value:.decimals$}");
    // Remove trailing zeros of the fraction (never of the integer part) and
    // the decimal point if unnecessary.
    let trimmed = if formatted.contains('.') {
        formatted.trim_end_matches('0').trim_end_matches('.')
    } else {
        formatted.as_str()
    };
    match trimmed {
        "" | "-" | "-0" => "0".to_string(),
        other => other.to_string(),
    }
}

/// Write the raw attributes the parser keeps on a viewport-establishing
/// (or viewport-sizing) element — see `parser::VIEWPORT_ATTRS` — which the
/// generic attribute pass leaves out because the same names are structural
/// attributes of other elements.
fn export_kept_attrs(output: &mut String, node: &SvgNode, keys: &[&str]) {
    for key in keys {
        if let Some(value) = node.attributes.get(*key) {
            write!(output, " {key}=\"{}\"", escape_xml(value)).unwrap();
        }
    }
}

/// The position, size and viewBox attributes of a nested `<svg>` or a
/// `<symbol>` (`overflow` goes through the generic attribute pass).
const VIEWPORT_EXPORT_ATTRS: &[&str] = &[
    "x",
    "y",
    "width",
    "height",
    "viewBox",
    "preserveAspectRatio",
];

/// Whether `s` is what default XML white-space handling of text content
/// produces: no leading or trailing white space, no white space other than
/// single spaces.
fn is_space_collapsed(s: &str) -> bool {
    !s.starts_with(' ') && !s.ends_with(' ') && !s.contains("  ") && !s.contains(['\t', '\n', '\r'])
}

/// Whether `c` may appear in an XML 1.0 document (the `Char` production).
/// The other characters — most C0 controls, the surrogate block's
/// neighbours U+FFFE and U+FFFF — cannot be written even as character
/// references.
const fn is_xml_char(c: char) -> bool {
    matches!(c, '\t' | '\n' | '\r' | '\u{20}'..='\u{D7FF}' | '\u{E000}'..='\u{FFFD}' | '\u{10000}'..)
}

/// Escape `s` for use as XML character data or as an attribute value.
///
/// Characters XML cannot represent at all (see [`is_xml_char`]) are dropped,
/// so that the output is always well-formed. Tabs, line feeds and carriage
/// returns are written as character references: literal ones would be
/// normalized to spaces in attribute values (and `\r` to `\n` everywhere).
fn escape_xml(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for c in s.chars() {
        match c {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            '\'' => out.push_str("&apos;"),
            '\t' => out.push_str("&#9;"),
            '\n' => out.push_str("&#10;"),
            '\r' => out.push_str("&#13;"),
            c if is_xml_char(c) => out.push(c),
            _ => {}
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dom::{SvgLinearGradient, SvgRect};

    #[test]
    fn test_export_simple_svg() {
        let mut dom = SvgDom::new();
        dom.width = 100.0;
        dom.height = 100.0;

        let mut rect_node = SvgNode::new(SvgNodeKind::Rect(SvgRect {
            x: 10.0,
            y: 10.0,
            width: 80.0,
            height: 80.0,
            rx: 0.0,
            ry: 0.0,
        }));
        rect_node.fill = Some(SvgPaint::Color(Color::from_rgb(255, 0, 0)));

        dom.root.add_child(rect_node);

        let svg = export_svg(&dom);
        assert!(svg.contains("<rect"));
        assert!(svg.contains("fill=\"#ff0000\""));
    }

    #[test]
    fn test_conic_to_quads_subdivides_high_weight() {
        use skia_rs_core::Point;
        // A high-weight conic exceeds the single-quad error tolerance, so
        // computeQuadPOW2 subdivides it into a power-of-two quad spline. A
        // naive single-quad export would instead drop the weight entirely.
        let start = Point::new(0.0, 0.0);
        let ctrl = Point::new(1.0, 2.0);
        let end = Point::new(2.0, 0.0);
        let quads = conic_to_quads(start, ctrl, end, 8.0);
        assert!(
            quads.len() >= 2,
            "high-weight conic subdivided, got {} quad(s)",
            quads.len()
        );
        // The spline is a power-of-two count and preserves the endpoints.
        assert!(quads.len().is_power_of_two());
        let last_end = quads.last().unwrap().1;
        assert!((last_end.x - end.x).abs() < 1e-4 && (last_end.y - end.y).abs() < 1e-4);
    }

    #[test]
    fn test_conic_to_quads_low_weight_single_quad() {
        use skia_rs_core::Point;
        // A near-quadratic conic (weight ~ 1) is within tolerance and
        // collapses to a single quad through the control point — matching
        // SkConic::computeQuadPOW2 returning pow2 = 0.
        let quads = conic_to_quads(
            Point::new(0.0, 0.0),
            Point::new(1.0, 1.0),
            Point::new(2.0, 0.0),
            1.0,
        );
        assert_eq!(quads.len(), 1);
        assert_eq!(quads[0].0, Point::new(1.0, 1.0));
        assert_eq!(quads[0].1, Point::new(2.0, 0.0));
    }

    #[test]
    fn test_export_conic_emits_quad_spline() {
        use skia_rs_path::PathBuilder;
        // Build a path with a conic and export it; the data must contain a
        // Q command (subdivided), not silently drop the curve.
        let mut b = PathBuilder::new();
        b.move_to(1.0, 0.0);
        b.conic_to(1.0, 1.0, 0.0, 1.0, std::f32::consts::FRAC_1_SQRT_2);
        let path = b.build();
        let data = export_path_data(&path, &SvgExportOptions::default());
        assert!(data.starts_with('M'));
        assert!(data.contains('Q'), "conic exported as quad(s): {data}");
    }

    #[test]
    fn test_export_minified() {
        let mut dom = SvgDom::new();
        dom.width = 100.0;
        dom.height = 100.0;

        let svg = export_svg_with_options(&dom, &SvgExportOptions::minified());
        assert!(!svg.contains('\n'));
        assert!(!svg.contains("<?xml"));
    }

    #[test]
    fn test_format_scalar() {
        assert_eq!(format_scalar(10.0, 3), "10");
        assert_eq!(format_scalar(10.5, 3), "10.5");
        assert_eq!(format_scalar(10.123_456, 2), "10.12");
    }

    #[test]
    fn test_escape_xml() {
        assert_eq!(escape_xml("<test>"), "&lt;test&gt;");
        assert_eq!(escape_xml("a & b"), "a &amp; b");
    }

    #[test]
    fn test_format_color() {
        assert_eq!(format_color(Color::from_rgb(255, 0, 0)), "#ff0000");
        assert_eq!(
            format_color(Color::from_argb(128, 255, 0, 0)),
            "rgba(255, 0, 0, 0.5019608)"
        );
    }

    #[test]
    fn test_export_gradient_transform_uses_gradient_attribute() {
        // A gradient with a non-identity transform must emit
        // `gradientTransform=`, never `transform=`, per SVG 1.1 §13.2.3.
        let mut dom = SvgDom::new();
        dom.width = 10.0;
        dom.height = 10.0;
        let mut grad = SvgNode::new(SvgNodeKind::LinearGradient(SvgLinearGradient {
            x1: 0.0,
            y1: 0.0,
            x2: 1.0,
            y2: 0.0,
            stops: vec![GradientStop {
                offset: 0.0,
                color: Color::BLACK,
                opacity: 1.0,
            }],
            spread: SpreadMethod::Pad,
            units: GradientUnits::ObjectBoundingBox,
            transform: Matrix::translate(5.0, 0.0),
        }));
        grad.id = Some("g".to_string());

        let mut defs = SvgNode::new(SvgNodeKind::Defs);
        defs.add_child(grad);
        dom.root.add_child(defs);

        let svg = export_svg(&dom);
        assert!(
            svg.contains("gradientTransform="),
            "expected gradientTransform attribute, got:\n{svg}"
        );
        assert!(
            !svg.contains("<linearGradient")
                || !svg[svg.find("<linearGradient").unwrap()..]
                    .split('>')
                    .next()
                    .unwrap()
                    .contains(" transform="),
            "linearGradient element must not use `transform=`, got:\n{svg}"
        );
    }

    #[test]
    fn test_export_keeps_an_explicit_zero_radius() {
        // rx="10" ry="0" draws square corners; exporting only rx would read
        // back with ry "auto" = 10, rounding them.
        use crate::parser::parse_svg;

        let svg_in = r#"<svg xmlns="http://www.w3.org/2000/svg" width="100" height="100">
          <rect width="80" height="80" rx="10" ry="0"/>
        </svg>"#;
        let exported = export_svg(&parse_svg(svg_in).unwrap());
        let reparsed = parse_svg(&exported).unwrap();
        let rect = reparsed
            .root
            .children
            .iter()
            .find_map(|n| match &n.kind {
                crate::dom::SvgNodeKind::Rect(r) => Some(*r),
                _ => None,
            })
            .expect("a rect");
        assert_eq!((rect.rx, rect.ry), (10.0, 0.0), "{exported}");
    }

    #[test]
    fn test_export_style_cdata_escapes_its_terminator() {
        // "]]>" in the CSS must not end the CDATA section early: the export
        // must re-parse with the rule intact.
        use crate::parser::parse_svg;

        let svg_in = r#"<svg xmlns="http://www.w3.org/2000/svg" width="10" height="10">
          <style>rect { fill: red; } /* ]]&gt; */</style>
          <rect x="0" y="0" width="10" height="10"/>
        </svg>"#;
        let dom = parse_svg(svg_in).unwrap();
        let exported = export_svg(&dom);
        let reparsed = parse_svg(&exported);
        assert!(
            reparsed.is_ok(),
            "export must stay well-formed:
{exported}"
        );
        assert_eq!(reparsed.unwrap().stylesheet.rules.len(), 1);
    }

    #[test]
    fn test_export_style_element_round_trips() {
        // When a <style> block is parsed, its contents end up in the
        // Unknown("style") node's __text_content attribute. Exporting
        // such a node must re-emit the CSS in CDATA so a subsequent
        // parse recovers the rule.
        use crate::parser::parse_svg;

        let svg_in = r#"<svg xmlns="http://www.w3.org/2000/svg" width="10" height="10">
          <style>rect { fill: red; }</style>
          <rect x="0" y="0" width="10" height="10"/>
        </svg>"#;
        let dom = parse_svg(svg_in).unwrap();
        assert_eq!(dom.stylesheet.rules.len(), 1);

        let exported = export_svg(&dom);
        assert!(
            exported.contains("<style") && exported.contains("fill: red"),
            "style block should round-trip, got:\n{exported}"
        );

        let reparsed = parse_svg(&exported).unwrap();
        assert_eq!(
            reparsed.stylesheet.rules.len(),
            1,
            "exported style element should survive a re-parse"
        );
    }

    /// All element tag names in an exported document, via an independent
    /// XML parse.
    fn element_names(xml: &str) -> Vec<String> {
        let doc = roxmltree::Document::parse(xml).expect("export must be well-formed XML");
        doc.descendants()
            .filter(roxmltree::Node::is_element)
            .map(|n| n.tag_name().name().to_string())
            .collect()
    }

    /// Attributes (name, value) of the first element named `tag`.
    fn attrs_of_first(xml: &str, tag: &str) -> Vec<(String, String)> {
        let doc = roxmltree::Document::parse(xml).expect("export must be well-formed XML");
        let node = doc
            .descendants()
            .find(|n| n.is_element() && n.tag_name().name() == tag)
            .unwrap_or_else(|| panic!("no <{tag}> in:\n{xml}"));
        node.attributes()
            .map(|a| (a.name().to_string(), a.value().to_string()))
            .collect()
    }

    fn attr<'a>(attrs: &'a [(String, String)], name: &str) -> Option<&'a str> {
        attrs
            .iter()
            .find(|(n, _)| n == name)
            .map(|(_, v)| v.as_str())
    }

    #[test]
    fn test_export_escapes_class() {
        use crate::parser::parse_svg;
        let svg_in = r#"<svg xmlns="http://www.w3.org/2000/svg"><rect class="a&quot;&gt;&lt;script&gt;alert(1)&lt;/script&gt; b" width="1" height="1"/></svg>"#;
        let dom = parse_svg(svg_in).unwrap();
        let exported = export_svg(&dom);
        assert_eq!(element_names(&exported), vec!["svg", "rect"]);
        let attrs = attrs_of_first(&exported, "rect");
        assert_eq!(
            attr(&attrs, "class"),
            Some(r#"a"><script>alert(1)</script> b"#)
        );
    }

    #[test]
    fn test_export_escapes_paint_url() {
        use crate::parser::parse_svg;
        let svg_in = r#"<svg xmlns="http://www.w3.org/2000/svg"><rect width="1" height="1" fill="url(#a&quot; onload=&quot;alert`1`)" stroke="url(#b&quot; onclick=&quot;x) red"/></svg>"#;
        let dom = parse_svg(svg_in).unwrap();
        let exported = export_svg(&dom);
        let attrs = attrs_of_first(&exported, "rect");
        assert!(attr(&attrs, "onload").is_none(), "injected: {exported}");
        assert!(attr(&attrs, "onclick").is_none(), "injected: {exported}");
        assert_eq!(attr(&attrs, "fill"), Some(r#"url(#a" onload="alert`1`)"#));
        assert_eq!(
            attr(&attrs, "stroke"),
            Some(r#"url(#b" onclick="x) #ff0000"#)
        );
    }

    #[test]
    fn test_export_style_text_cannot_break_out() {
        use crate::parser::parse_svg;
        let css = "rect { fill: red; } /* ]]><script>alert(1)</script> & <b> */";
        let svg_in = format!(
            r#"<svg xmlns="http://www.w3.org/2000/svg"><style>{}</style><rect width="1" height="1"/></svg>"#,
            escape_xml(css)
        );
        let dom = parse_svg(&svg_in).unwrap();
        let exported = export_svg(&dom);
        assert_eq!(element_names(&exported), vec!["svg", "style", "rect"]);

        // The CSS text itself survives byte-for-byte.
        let reparsed = parse_svg(&exported).unwrap();
        assert_eq!(reparsed.stylesheet.rules.len(), 1);
        let style = &reparsed.root.children[0];
        assert_eq!(
            style.attributes.get("__text_content").map(|s| s.trim()),
            Some(css)
        );
    }

    #[test]
    fn test_export_validates_names_and_is_deterministic() {
        let mut dom = SvgDom::new();
        dom.width = 10.0;
        dom.height = 10.0;
        let mut rect = SvgNode::new(SvgNodeKind::Rect(SvgRect {
            width: 5.0,
            height: 5.0,
            ..SvgRect::default()
        }));
        // Hostile / colliding keys in the (public) attribute map; CSS only
        // stores presentation properties there.
        for (key, value) in [
            (r#"a="1" onload="x" b"#, "v"),
            ("zeta", "1"),
            ("alpha", "<2>"),
        ] {
            rect.attributes.insert(key.to_string(), value.to_string());
        }
        crate::css::apply_style_property(&mut rect, "x", "99");
        crate::css::apply_style_property(&mut rect, "stroke-linecap", "round");
        crate::css::apply_style_property(&mut rect, "fill-rule", "evenodd");
        dom.root.add_child(rect);
        // An element whose tag is not an XML name is dropped.
        dom.root.add_child(SvgNode::new(SvgNodeKind::Unknown(
            "a onload='x'".to_string(),
        )));

        let exported = export_svg(&dom);
        assert_eq!(element_names(&exported), vec!["svg", "rect"]);
        let attrs = attrs_of_first(&exported, "rect");
        assert!(attr(&attrs, "onload").is_none());
        assert_eq!(attr(&attrs, "x"), Some("0"), "typed x wins, no duplicate");
        assert_eq!(attr(&attrs, "alpha"), Some("<2>"));

        // Custom attributes come out sorted, identically on every export.
        let custom: Vec<&str> = attrs
            .iter()
            .map(|(n, _)| n.as_str())
            .filter(|n| ["alpha", "fill-rule", "stroke-linecap", "zeta"].contains(n))
            .collect();
        assert_eq!(custom, vec!["alpha", "fill-rule", "stroke-linecap", "zeta"]);
        for _ in 0..8 {
            assert_eq!(export_svg(&dom.clone()), exported);
        }
    }

    #[test]
    fn test_export_round_trips_presentation_state() {
        use crate::parser::parse_svg;
        let svg_in = r##"<svg xmlns="http://www.w3.org/2000/svg" width="100%" height="50" viewBox="0 0 20 10" preserveAspectRatio="xMaxYMin slice" fill="red" color="#00ff00" id="root" class="top">
            <defs id="d"><clipPath id="c"><rect width="5" height="5"/></clipPath></defs>
            <g stroke-width="5" stroke-opacity="0.25" visibility="hidden">
                <rect width="10" height="10" rx="2" fill="black" fill-opacity="0.5" stroke="currentColor" stroke-width="1" visibility="visible" clip-path="url(#c)"/>
            </g>
            <svg id="nested" fill="blue"><circle r="3"/></svg>
        </svg>"##;
        let dom = parse_svg(svg_in).unwrap();
        let exported = export_svg(&dom);
        let back = parse_svg(&exported).unwrap_or_else(|e| panic!("{e}:\n{exported}"));

        // Root state.
        assert!(
            (back.width - 20.0).abs() < 0.001,
            "100% of the viewBox width"
        );
        assert_eq!(
            attr(&attrs_of_first(&exported, "svg"), "width"),
            Some("100%")
        );
        assert_eq!(back.preserve_aspect_ratio, dom.preserve_aspect_ratio);
        assert!(matches!(
            back.root.fill,
            Some(SvgPaint::Color(c)) if c == Color::from_rgb(255, 0, 0)
        ));
        assert_eq!(back.root.color, Some(Color::from_rgb(0, 255, 0)));
        assert_eq!(back.root.id.as_deref(), Some("root"));
        assert_eq!(back.root.classes, vec!["top".to_string()]);

        assert_eq!(back.root.children.len(), 3);
        assert_eq!(back.root.children[0].id.as_deref(), Some("d"));
        assert!(back.root.find_by_id("c").is_some());

        // Group: stroke-width without stroke, stroke-opacity, visibility.
        let group = &back.root.children[1];
        assert_eq!(group.stroke_width, Some(5.0));
        assert_eq!(group.stroke_opacity, Some(0.25));
        assert!(group.visible);
        assert_eq!(
            group.attributes.get("visibility").map(String::as_str),
            Some("hidden")
        );

        // Rect: explicit black fill and stroke-width 1 override the
        // inherited values, so they must be written even though they equal
        // the initial values.
        let rect = &group.children[0];
        assert!(matches!(
            rect.fill,
            Some(SvgPaint::Color(c)) if c == Color::BLACK
        ));
        assert_eq!(rect.fill_opacity, Some(0.5));
        assert!(matches!(rect.stroke, Some(SvgPaint::CurrentColor)));
        assert_eq!(rect.stroke_width, Some(1.0));
        assert_eq!(
            rect.attributes.get("visibility").map(String::as_str),
            Some("visible")
        );
        assert_eq!(
            rect.attributes.get("clip-path").map(String::as_str),
            Some("url(#c)")
        );
        assert!(matches!(&rect.kind, SvgNodeKind::Rect(r) if (r.ry - 2.0).abs() < 0.001));

        // Nested <svg> keeps its own attributes.
        let nested = &back.root.children[2];
        assert!(matches!(nested.kind, SvgNodeKind::Svg));
        assert_eq!(nested.id.as_deref(), Some("nested"));
        assert!(matches!(
            nested.fill,
            Some(SvgPaint::Color(c)) if c == Color::from_rgb(0, 0, 255)
        ));
    }

    #[test]
    fn test_export_display_none_round_trips() {
        use crate::parser::parse_svg;
        let dom = parse_svg(
            r#"<svg xmlns="http://www.w3.org/2000/svg"><rect display="none" width="1" height="1"/></svg>"#,
        )
        .unwrap();
        // Dropped by default…
        assert_eq!(element_names(&export_svg(&dom)), vec!["svg"]);
        // …and kept as display="none" (not visibility) with defaults on.
        let options = SvgExportOptions {
            include_defaults: true,
            ..SvgExportOptions::default()
        };
        let exported = export_svg_with_options(&dom, &options);
        assert_eq!(
            attr(&attrs_of_first(&exported, "rect"), "display"),
            Some("none")
        );
        assert!(!parse_svg(&exported).unwrap().root.children[0].visible);
    }

    #[test]
    fn test_format_scalar_integers_and_non_finite() {
        // Trailing zeros of an integer are significant.
        assert_eq!(format_scalar(100.0, 0), "100");
        assert_eq!(format_scalar(10.0, 0), "10");
        assert_eq!(format_scalar(0.0, 0), "0");
        assert_eq!(format_scalar(100.0, 3), "100");
        // A value below 1 keeps `precision` significant digits (at least
        // one) instead of being rounded away.
        assert_eq!(format_scalar(-0.0001, 3), "-0.0001");
        assert_eq!(format_scalar(0.000_412_345, 3), "0.000412");
        assert_eq!(format_scalar(0.0004, 0), "0.0004");
        assert_eq!(format_scalar(0.5, 3), "0.5");
        assert_eq!(format_scalar(0.999_96, 3), "1");
        assert_eq!(format_scalar(12.345_67, 3), "12.346");
        assert_eq!(format_scalar(-0.0, 3), "0");
        let tiny = format_scalar(Scalar::MIN_POSITIVE, 3);
        assert!(
            tiny.starts_with("0.0000000000") && tiny.ends_with("118"),
            "{tiny}"
        );
        assert_eq!(format_scalar(-2.50, 2), "-2.5");
        // NaN / infinity are not SVG numbers.
        assert_eq!(format_scalar(Scalar::NAN, 3), "0");
        assert_eq!(format_scalar(Scalar::INFINITY, 3), "0");
        assert_eq!(format_scalar(Scalar::NEG_INFINITY, 0), "0");

        // End to end with precision 0.
        let mut dom = SvgDom::new();
        dom.width = 100.0;
        dom.height = 250.0;
        let options = SvgExportOptions {
            precision: 0,
            ..SvgExportOptions::default()
        };
        let exported = export_svg_with_options(&dom, &options);
        let attrs = attrs_of_first(&exported, "svg");
        assert_eq!(attr(&attrs, "width"), Some("100"));
        assert_eq!(attr(&attrs, "height"), Some("250"));
    }

    #[test]
    fn test_export_keeps_hidden_subtrees_that_hold_ids() {
        use crate::parser::parse_svg;
        let svg = r#"<svg xmlns="http://www.w3.org/2000/svg" width="20" height="20">
            <g display="none">
                <linearGradient id="grad"><stop offset="0" stop-color="red"/></linearGradient>
            </g>
            <g display="none"><circle r="3"/></g>
            <rect width="20" height="20" fill="url(#grad)"/>
        </svg>"#;
        let dom = parse_svg(svg).unwrap();
        let exported = export_svg(&dom);
        // The hidden group holding the referenced gradient survives (still
        // hidden); the hidden group with nothing referenceable is dropped.
        assert_eq!(
            element_names(&exported),
            vec!["svg", "g", "linearGradient", "stop", "rect"]
        );
        assert_eq!(
            attr(&attrs_of_first(&exported, "g"), "display"),
            Some("none")
        );
        let reparsed = parse_svg(&exported).unwrap();
        assert!(!reparsed.root.children[0].visible);
        assert!(matches!(
            reparsed.root.find_by_id("grad").map(|n| &n.kind),
            Some(SvgNodeKind::LinearGradient(g)) if g.stops.len() == 1
        ));
    }

    #[test]
    fn test_export_round_trips_gradient_href() {
        use crate::parser::parse_svg;
        let svg = r##"<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink">
            <linearGradient id="a"><stop offset="0" stop-color="red"/></linearGradient>
            <radialGradient id="b" xlink:href="#a"/>
        </svg>"##;
        let exported = export_svg(&parse_svg(svg).unwrap());
        assert_eq!(
            attr(&attrs_of_first(&exported, "radialGradient"), "href"),
            Some("#a")
        );
        assert_eq!(
            attr(&attrs_of_first(&exported, "linearGradient"), "href"),
            None
        );
        let reparsed = parse_svg(&exported).unwrap();
        assert_eq!(
            reparsed
                .root
                .find_by_id("b")
                .and_then(|n| n.attributes.get(GRADIENT_HREF_ATTR))
                .map(String::as_str),
            Some("#a")
        );
    }
    /// Small transforms and coordinates survive export: they used to be
    /// rounded to `scale(0)` / `M0 0L0 0` by a fixed three decimals.
    #[test]
    fn test_small_numbers_survive_round_trip() {
        let svg = "<svg xmlns='http://www.w3.org/2000/svg' width='10' height='10'>\
                   <g transform='scale(0.0004)'><rect width='25000' height='25000'/></g>\
                   <g transform='matrix(1 0.0005 0 1.0004 0 0)'/>\
                   <path d='M0.0004 0.0004 L0.0006 0.0002'/></svg>";
        let dom = crate::parse_svg(svg).unwrap();
        for options in [SvgExportOptions::default(), SvgExportOptions::minified()] {
            let exported = export_svg_with_options(&dom, &options);
            assert!(exported.contains("scale(0.0004)"), "{exported}");
            assert!(
                exported.contains("matrix(1, 0.0005, 0, 1.0004, 0, 0)")
                    || exported.contains("matrix(1, 0.0005, 0, 1, 0, 0)"),
                "{exported}"
            );
            assert!(
                exported.contains("M0.0004 0.0004L0.0006 0.0002"),
                "{exported}"
            );
            let back = crate::parse_svg(&exported).unwrap();
            let scale = back.root.children[0].transform.values[0];
            assert!((scale - 0.0004).abs() < 1e-7, "{scale}");
        }
    }

    /// The attributes that make a nested `<svg>`, a `<symbol>`, a sized
    /// `<use>` and an `<image>` render the way they do are exported.
    #[test]
    fn test_viewport_attributes_round_trip() {
        let svg = "<svg xmlns='http://www.w3.org/2000/svg' width='100' height='100'>\
                   <symbol id='s' viewBox='0 0 10 10' preserveAspectRatio='none'><rect width='10' height='10'/></symbol>\
                   <svg x='50%' y='5' width='40' height='30' viewBox='0 0 4 3' preserveAspectRatio='xMinYMax slice' overflow='visible'><rect width='4' height='3'/></svg>\
                   <use href='#s' width='20' height='10'/>\
                   <image width='10' height='10' preserveAspectRatio='xMaxYMin slice' href='data:,x'/></svg>";
        let dom = crate::parse_svg(svg).unwrap();
        let exported = export_svg_with_options(&dom, &SvgExportOptions::minified());
        for needle in [
            "<symbol viewBox=\"0 0 10 10\" preserveAspectRatio=\"none\" id=\"s\">",
            "<svg x=\"50%\" y=\"5\" width=\"40\" height=\"30\" viewBox=\"0 0 4 3\" preserveAspectRatio=\"xMinYMax slice\" overflow=\"visible\">",
            "<use href=\"#s\" width=\"20\" height=\"10\"/>",
            "preserveAspectRatio=\"xMaxYMin slice\"/>",
        ] {
            assert!(exported.contains(needle), "missing {needle} in {exported}");
        }
        // And a second trip changes nothing.
        let again = export_svg_with_options(
            &crate::parse_svg(&exported).unwrap(),
            &SvgExportOptions::minified(),
        );
        assert_eq!(exported, again);
    }

    mod properties {
        use super::*;
        use proptest::prelude::*;

        /// A finite scalar spanning many orders of magnitude, either sign.
        fn scalar() -> impl Strategy<Value = Scalar> {
            (1u32..9_999_999, -12i32..7, any::<bool>()).prop_map(
                |(mantissa, exponent, negative)| {
                    #[allow(
                        clippy::cast_precision_loss,
                        reason = "a 7-digit mantissa is exact in f32"
                    )]
                    let value = mantissa as Scalar * 10f32.powi(exponent - 6);
                    if negative { -value } else { value }
                },
            )
        }

        fn close(a: Scalar, b: Scalar, tolerance: Scalar) -> bool {
            (a - b).abs() <= tolerance * a.abs().max(b.abs())
        }

        proptest! {
            /// A formatted number parses back to within `10^(1 - precision)`
            /// relative error, whatever its magnitude.
            #[test]
            fn format_scalar_round_trips(value in scalar(), precision in 1usize..7) {
                let text = format_scalar(value, precision);
                let back: Scalar = text.parse().unwrap();
                let tolerance = 10f32.powi(1 - i32::try_from(precision).unwrap());
                prop_assert!(close(value, back, tolerance), "{value} -> {text} -> {back}");
                prop_assert!(!text.contains('e') && !text.contains('E'), "{text}");
            }

            /// parse -> export -> parse preserves geometry and transforms
            /// within the documented relative tolerance.
            #[test]
            fn export_round_trip_preserves_numbers(
                x in scalar(), y in scalar(), w in scalar(), h in scalar(),
                a in scalar(), d in scalar(), tx in scalar(), ty in scalar(),
            ) {
                let mut dom = SvgDom::new();
                dom.width = 100.0;
                dom.height = 100.0;
                let mut node = SvgNode::new(SvgNodeKind::Rect(SvgRect {
                    x, y, width: w.abs(), height: h.abs(), rx: 0.0, ry: 0.0,
                }));
                node.transform = Matrix { values: [a, 0.0, tx, 0.0, d, ty, 0.0, 0.0, 1.0] };
                node.stroke_width = Some(w.abs());
                dom.root.add_child(node);

                let options = SvgExportOptions::default();
                let tolerance = 10f32.powi(1 - i32::try_from(options.precision).unwrap());
                let back = crate::parse_svg(&export_svg_with_options(&dom, &options)).unwrap();
                let node = &back.root.children[0];
                let SvgNodeKind::Rect(rect) = &node.kind else {
                    return Err(TestCaseError::fail("not a rect"));
                };
                for (want, got) in [
                    (x, rect.x), (y, rect.y), (w.abs(), rect.width), (h.abs(), rect.height),
                    (a, node.transform.values[0]), (d, node.transform.values[4]),
                    (tx, node.transform.values[2]), (ty, node.transform.values[5]),
                    (w.abs(), node.stroke_width.unwrap()),
                ] {
                    prop_assert!(close(want, got, tolerance), "{want} came back as {got}");
                }
            }
        }
    }

    fn text_contents(node: &SvgNode, out: &mut Vec<String>) {
        if let SvgNodeKind::Text(text) = &node.kind {
            out.push(text.content.clone());
        }
        for child in &node.children {
            text_contents(child, out);
        }
    }

    /// `xml:space="preserve"` survives an export, on the element or on an
    /// ancestor, and is added for programmatic content that needs it.
    #[test]
    fn test_export_keeps_xml_space() {
        use crate::parser::parse_svg;
        let svg_in = "<svg xmlns='http://www.w3.org/2000/svg'>\
            <text xml:space='preserve'>  a   b </text>\
            <g xml:space='preserve'><text> c  d</text></g><text> e  f </text></svg>";
        let dom = parse_svg(svg_in).unwrap();
        let exported = export_svg(&dom);
        let mut before = Vec::new();
        text_contents(&dom.root, &mut before);
        let mut after = Vec::new();
        text_contents(&parse_svg(&exported).unwrap().root, &mut after);
        assert_eq!(before, ["  a   b ", " c  d", "e f"]);
        assert_eq!(after, before, "{exported}");

        // Programmatic content with significant white space.
        let mut dom = SvgDom::new();
        dom.root
            .add_child(SvgNode::new(SvgNodeKind::Text(crate::dom::SvgText {
                content: " two  spaces\tand a tab\n".into(),
                font_size: 12.0,
                font_weight: 400,
                ..Default::default()
            })));
        let exported = export_svg(&dom);
        let mut after = Vec::new();
        text_contents(&parse_svg(&exported).unwrap().root, &mut after);
        assert_eq!(after, [" two  spaces\tand a tab\n"], "{exported}");
    }

    /// Font properties set on an ancestor are exported and still apply to
    /// the text below after a re-parse.
    #[test]
    fn test_export_keeps_inherited_font_properties() {
        use crate::parser::parse_svg;
        let svg_in = "<svg xmlns='http://www.w3.org/2000/svg'>\
            <g font-size='30' font-family='Some Sans' font-weight='bold' text-anchor='end'>\
            <text>a</text></g></svg>";
        let exported = export_svg(&parse_svg(svg_in).unwrap());
        let group = attrs_of_first(&exported, "g");
        assert_eq!(attr(&group, "font-size"), Some("30"));
        assert_eq!(attr(&group, "font-family"), Some("Some Sans"));
        let reparsed = parse_svg(&exported).unwrap();
        let SvgNodeKind::Text(text) = &reparsed.root.children[0].children[0].kind else {
            panic!("expected text: {exported}");
        };
        assert!((text.font_size - 30.0).abs() < 1e-6);
        assert_eq!(text.font_family.as_deref(), Some("Some Sans"));
        assert_eq!(text.font_weight, 700);
        assert_eq!(text.text_anchor, TextAnchor::End);
        // Exporting again gives the same document.
        assert_eq!(export_svg(&reparsed), exported);
    }

    /// Characters XML cannot represent are dropped, so an export is always
    /// well-formed; tabs and newlines in attribute values survive.
    #[test]
    fn test_export_strips_characters_xml_cannot_represent() {
        use crate::parser::parse_svg;
        let mut dom = SvgDom::new();
        let mut node = SvgNode::new(SvgNodeKind::Text(crate::dom::SvgText {
            content: "a\u{1}b\u{0}c\u{FFFE}d\u{7F}".into(),
            font_family: Some("x\u{8}y".into()),
            font_size: 12.0,
            font_weight: 400,
            ..Default::default()
        }));
        node.id = Some("i\u{1F}d".into());
        node.attributes
            .insert("data-note".into(), "tab\there\nline\u{B}".into());
        dom.root.add_child(node);
        let mut style = SvgNode::new(SvgNodeKind::Unknown("style".into()));
        style.attributes.insert(
            "__text_content".into(),
            "rect { fill: red }\u{2}\u{0}".into(),
        );
        dom.root.add_child(style);

        let exported = export_svg(&dom);
        let reparsed = parse_svg(&exported).unwrap_or_else(|e| panic!("{e}: {exported:?}"));
        let text = &reparsed.root.children[0];
        assert_eq!(text.id.as_deref(), Some("id"));
        let SvgNodeKind::Text(t) = &text.kind else {
            panic!("expected text");
        };
        assert_eq!(t.content, "abcd\u{7F}");
        assert_eq!(t.font_family.as_deref(), Some("xy"));
        assert_eq!(reparsed.stylesheet.rules.len(), 1);
        let attrs = attrs_of_first(&exported, "text");
        assert_eq!(attr(&attrs, "data-note"), Some("tab\there\nline"));
    }

    /// An `xlink:href` on an element without a typed node (a `<pattern>`, an
    /// `<a>`) used to be written with its prefix but without an `xmlns:xlink`
    /// declaration, so the output could not be parsed back.
    #[test]
    fn test_export_xlink_attrs_reparse() {
        use crate::parser::parse_svg;
        let svg = r##"<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink">
            <defs><pattern id="base" width="10" height="10"/>
            <pattern id="derived" xlink:href="#base" xlink:title="t"/></defs>
            <a xlink:href="https://example.com/"><rect width="1" height="1"/></a>
        </svg>"##;
        let exported = export_svg(&parse_svg(svg).unwrap());
        let reparsed = parse_svg(&exported).expect("exported SVG must re-parse");
        let derived = reparsed.root.find_by_id("derived").unwrap();
        assert_eq!(
            derived.attributes.get("href").map(String::as_str),
            Some("#base")
        );
        assert_eq!(
            derived.attributes.get("title").map(String::as_str),
            Some("t")
        );
        assert_eq!(
            attr(&attrs_of_first(&exported, "a"), "href"),
            Some("https://example.com/")
        );
    }

    /// The structural attributes of an element without a typed node (a
    /// `<pattern>`'s tile size, a `<mask>`'s region) used to be dropped,
    /// because the same names are written from typed fields of other kinds.
    #[test]
    fn test_export_keeps_structural_attrs_of_untyped_elements() {
        use crate::parser::parse_svg;
        let svg = r##"<svg xmlns="http://www.w3.org/2000/svg">
            <defs><pattern id="p" x="1" y="2" width="10" height="20" patternUnits="userSpaceOnUse"/>
            <mask id="m" x="0" y="0" width="5" height="6"/>
            <filter id="f"><feImage href="#p" x="3" width="4"/></filter></defs>
        </svg>"##;
        let exported = export_svg(&parse_svg(svg).unwrap());
        let pattern = attrs_of_first(&exported, "pattern");
        for (key, value) in [("x", "1"), ("y", "2"), ("width", "10"), ("height", "20")] {
            assert_eq!(attr(&pattern, key), Some(value), "pattern {key}");
        }
        assert_eq!(
            attr(&attrs_of_first(&exported, "mask"), "height"),
            Some("6")
        );
        let fe = attrs_of_first(&exported, "feImage");
        assert_eq!(attr(&fe, "href"), Some("#p"));
        assert_eq!(attr(&fe, "x"), Some("3"));
        // Still well-formed: no attribute written twice.
        parse_svg(&exported).unwrap();
    }

    /// Indentation is capped, so a deep tree cannot make the output grow with
    /// the square of its depth.
    #[test]
    fn test_export_indentation_is_capped() {
        let mut node = SvgNode::new(SvgNodeKind::Group);
        for _ in 0..200 {
            let mut parent = SvgNode::new(SvgNodeKind::Group);
            parent.children.push(node);
            node = parent;
        }
        let mut dom = SvgDom::new();
        dom.width = 10.0;
        dom.height = 10.0;
        dom.root.children.push(node);
        let exported = export_svg(&dom);
        let widest = exported.lines().map(str::len).max().unwrap();
        assert!(widest <= 2 * MAX_INDENT_DEPTH + 8, "widest line {widest}");
    }
}
