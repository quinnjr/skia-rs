#![no_main]

use std::sync::{Arc, OnceLock};

use libfuzzer_sys::fuzz_target;
use skia_rs_canvas::Surface;
use skia_rs_svg::{
    parse_svg, render_svg_to_surface, render_svg_to_surface_with_options, SvgRenderOptions,
};
use skia_rs_text::Typeface;

/// Documents larger than this are skipped: parsing cost should be explored
/// with structure, not bulk.
const MAX_INPUT_LEN: usize = 16 * 1024;

/// The font `<text>` is drawn with: the same small TrueType file the
/// typeface target is seeded with (a plain blob in the corpus directory, so
/// it is present even in a checkout without Git LFS).
const FONT: &[u8] = include_bytes!("../corpus/fuzz_typeface/seed-demo-ttf");

/// Render options carrying [`FONT`] as the default typeface, built once.
/// Without a typeface `<text>` is skipped, and the text layout, shaping and
/// glyph drawing behind `render_svg_with_options` would never be reached.
fn text_options() -> &'static SvgRenderOptions<'static> {
    static OPTIONS: OnceLock<SvgRenderOptions<'static>> = OnceLock::new();
    OPTIONS.get_or_init(|| {
        let typeface =
            Typeface::from_data(FONT.to_vec()).expect("the seed font is a valid TrueType font");
        SvgRenderOptions::new().with_default_typeface(Arc::new(typeface))
    })
}

fuzz_target!(|data: &[u8]| {
    if data.len() > MAX_INPUT_LEN {
        return;
    }
    let Ok(svg) = std::str::from_utf8(data) else {
        return;
    };

    // Parsing an arbitrary document must never panic.
    let Ok(dom) = parse_svg(svg) else {
        return;
    };

    // Rendering a successfully parsed document must not panic either. The
    // target surface is small and fixed, so the document's own width/height
    // cannot make an iteration expensive.
    if let Some(mut surface) = Surface::new_raster_n32_premul(64, 64) {
        render_svg_to_surface(&dom, &mut surface);
        assert_eq!(surface.pixels().len(), 64 * 64 * 4);
    }

    // The same document again with a font available, so `<text>`, `<tspan>`
    // and their styling are laid out and drawn instead of being skipped.
    if let Some(mut surface) = Surface::new_raster_n32_premul(64, 64) {
        render_svg_to_surface_with_options(&dom, &mut surface, text_options());
        assert_eq!(surface.pixels().len(), 64 * 64 * 4);
    }
});
