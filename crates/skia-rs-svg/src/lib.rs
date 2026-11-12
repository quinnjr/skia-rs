//! SVG parsing and rendering for skia-rs.
//!
//! This crate provides SVG support:
//! - SVG parsing (XML via `roxmltree`, with bounded nesting and node count)
//! - SVG rendering to canvas
//! - SVG DOM manipulation
//! - CSS styling support
//! - SVG export

#![warn(missing_docs)]
#![warn(clippy::all)]

pub mod css;
pub mod dom;
pub mod export;
pub mod glyph_svg;
pub mod parser;
pub mod render;

pub use css::{CssRule, CssSelector, Stylesheet, apply_stylesheet, parse_inline_style};
pub use dom::*;
pub use export::{SvgExportOptions, export_svg, export_svg_with_options};
pub use glyph_svg::{decode_glyph_svg_bytes, draw_glyph_svg, glyph_svg_to_dom};
pub use parser::*;
pub use render::*;

/// The wall-clock bound of a test whose only observable is time: a test
/// that takes about `base_secs` at worst on an idle machine may take
/// `time_bound(base_secs)`.
///
/// The base is multiplied by 5, and by 60 in an instrumented build
/// (`cargo llvm-cov` sets `cfg(coverage)`) or when the environment
/// variable `SKIA_RS_SLOW_TESTS` is set (loaded CI machines, emulators),
/// so that these checks tell "bounded" from "hung or exponential" without
/// failing on a slow run. Prefer asserting work counters or output sizes
/// where there are any.
#[cfg(test)]
pub(crate) fn time_bound(base_secs: u64) -> std::time::Duration {
    let slow = cfg!(coverage) || std::env::var_os("SKIA_RS_SLOW_TESTS").is_some();
    let factor = if slow { 60 } else { 5 };
    std::time::Duration::from_secs(base_secs.max(1).saturating_mul(factor))
}
