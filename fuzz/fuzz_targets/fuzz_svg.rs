#![no_main]

use libfuzzer_sys::fuzz_target;
use skia_rs_canvas::Surface;
use skia_rs_svg::{parse_svg, render_svg_to_surface};

/// Documents larger than this are skipped: parsing cost should be explored
/// with structure, not bulk.
const MAX_INPUT_LEN: usize = 16 * 1024;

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
});
