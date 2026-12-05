#![no_main]

use std::collections::BTreeSet;

use arbitrary::Arbitrary;
use libfuzzer_sys::fuzz_target;
use skia_rs_pdf::{subset_truetype_for_tests, PdfFont};

/// Font files larger than this are skipped.
const MAX_FONT_LEN: usize = 64 * 1024;
/// Largest number of glyph ids requested per input.
const MAX_GLYPHS: usize = 64;

#[derive(Debug, Arbitrary)]
struct SubsetInput {
    glyphs: Vec<u16>,
    font: Vec<u8>,
}

fuzz_target!(|input: SubsetInput| {
    if input.font.len() > MAX_FONT_LEN {
        return;
    }
    let glyphs: BTreeSet<u16> = input.glyphs.iter().copied().take(MAX_GLYPHS).collect();

    // Subsetting arbitrary bytes as a TrueType font must never panic: every
    // table offset, `loca` entry and composite-glyph reference is untrusted.
    if let Ok(subset) = subset_truetype_for_tests(&input.font, &glyphs) {
        // Subsetting the subsetter's own output must not panic either.
        let _ = subset_truetype_for_tests(&subset, &glyphs);
    }

    // The PDF font object built from the same bytes parses metrics from the
    // font and emits dictionaries; neither may panic on malformed data.
    let mut font = PdfFont::truetype("Fuzz", input.font);
    for &glyph in &glyphs {
        font.use_glyph(glyph);
    }
    font.record_char('A');
    let _ = font.pdf_base_font();
    let _ = font.to_font_descriptor(1, Some(2));
    let _ = font.generate_to_unicode();
});
