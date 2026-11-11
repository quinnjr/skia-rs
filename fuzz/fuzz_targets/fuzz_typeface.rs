#![no_main]

use std::sync::Arc;

use libfuzzer_sys::fuzz_target;
use skia_rs_core::Point;
use skia_rs_text::{Font, ParagraphLayout, Shaper, TextBlobBuilder, Typeface};

/// Font files larger than this are skipped.
const MAX_FONT_LEN: usize = 64 * 1024;
/// Text pushed through the loaded font: mapped and unmapped code points,
/// combining marks, RTL and astral characters.
const SAMPLE_TEXT: &str = "Ag fi\u{301} \u{5e9}\u{644} \u{4f60} \u{1f600}";

fuzz_target!(|data: &[u8]| {
    if data.len() > MAX_FONT_LEN {
        return;
    }

    // Loading arbitrary bytes as a font (or collection) must never panic.
    let _ = Typeface::from_data_index(data.to_vec(), 1);
    let Some(typeface) = Typeface::from_data(data.to_vec()) else {
        return;
    };

    // Everything derived from an accepted font must be panic-free too: the
    // tables it reads (cmap, hmtx, glyf/CFF, name, OS/2) are still untrusted.
    let _ = typeface.family_name();
    let _ = typeface.units_per_em();
    let _ = typeface.is_bold();
    let _ = typeface.is_italic();
    let _ = typeface.is_fixed_pitch();
    let _ = typeface.raw_metrics();
    let glyphs = typeface.chars_to_glyphs(SAMPLE_TEXT);

    let font = Font::new(Arc::new(typeface), 16.0);
    let _ = font.metrics();
    let _ = font.measure_text(SAMPLE_TEXT);
    let _ = font.get_widths(SAMPLE_TEXT);
    for &glyph in glyphs.iter().take(8) {
        let _ = font.glyph_advance(glyph);
        let _ = font.glyph_bounds(glyph);
        let _ = font.glyph_path(glyph);
    }

    // Colour-glyph queries read the bitmap strike, `COLR` and `SVG `
    // tables; the text-level calls share one work budget per call.
    for &glyph in glyphs.iter().take(8) {
        let _ = font.glyph_is_color(glyph);
        let _ = font.glyph_image(glyph);
        let _ = font.glyph_svg(glyph);
        let _ = font.glyph_color_layers(glyph, 0, 0xFF00_0000);
    }
    let _ = font.text_path(SAMPLE_TEXT);
    let _ = font.get_bounds(SAMPLE_TEXT);

    // Shaping runs behind the layout-table budget; a font over it is
    // simply not shaped.
    let _ = font.typeface_ref().layout_budget();
    let shaper = Shaper::new();
    let _ = shaper.shape_auto(SAMPLE_TEXT, &font);
    let _ = ParagraphLayout::layout(SAMPLE_TEXT, &font, 200.0, &shaper);
    // A text long enough to be cut into chunks by a font with heavy
    // shaping tables; the chunks must tile it.
    let long = SAMPLE_TEXT.repeat(48);
    let _ = shaper.shape_auto(&long, &font);
    if let Some(chunks) = shaper.chunks(&long, &font, skia_rs_text::Script::COMMON, None) {
        let mut at = 0;
        for chunk in &chunks {
            assert_eq!(chunk.range.start, at);
            at = chunk.range.end;
        }
        assert_eq!(at, long.len());
    }

    let mut builder = TextBlobBuilder::new();
    builder.add_text(SAMPLE_TEXT, &font, Point::new(0.0, 0.0));
    let _ = builder.build();
});
