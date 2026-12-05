//! End-to-end tests for `skia-rs-pdf`.
//!
//! Covers:
//! - Producing a PDF that mixes text, images, transparency, and PDF/A
//!   metadata, and sanity-checking the resulting bytes (resources dict
//!   populated; `XObjects`, Font, `ExtGState` all referenced; xref/trailer
//!   present).
//! - TrueType embedding: feeding a real `demo.ttf` through `PdfFont::
//!   truetype` and asserting that the emitted PDF contains the font's
//!   `FontFile2` stream, a matching `FontDescriptor`, and populated Widths.

use skia_rs_core::cast::floor_to_i32;
use skia_rs_core::{Color, Point, Rect};
use skia_rs_paint::Paint;
use skia_rs_pdf::{
    ExtGraphicsState, PageContent, PdfAErrorCode, PdfALevel, PdfDocument, PdfError, PdfImage,
    SoftMask, StandardFont, TransparencyGroup,
};

const DEMO_TTF: &[u8] = include_bytes!("fixtures/demo.ttf");

/// Sanity: a trivial document round-trips through the byte writer and
/// contains every structural marker. Not a pdftotext test — we only check
/// the bytes we produced.
#[test]
fn simple_pdf_has_valid_structure() {
    let mut doc = PdfDocument::new();
    doc.metadata_mut().title = Some("Smoke".to_string());
    doc.metadata_mut().creator = Some("skia-rs".to_string());
    {
        let mut c = doc.begin_page(612.0, 792.0);
        c.use_standard_font(StandardFont::Helvetica);
        let mut p = Paint::new();
        p.set_color32(Color::from_rgb(0, 0, 0));
        c.draw_text("Hello, World!", 72.0, 72.0, 14.0, &p)
            .expect("draw_text should succeed");
        let page = c.finish();
        doc.end_page(page);
    }
    let mut buf = Vec::new();
    doc.write_to(&mut buf).unwrap();

    assert!(buf.starts_with(b"%PDF-1.4"));
    assert!(buf.ends_with(b"%%EOF\n"));
    let s = String::from_utf8_lossy(&buf);
    assert!(s.contains("/Title (Smoke)"));
    assert!(s.contains("/Creator (skia-rs)"));
    assert!(s.contains("/ID ["));
    assert!(s.contains("(Hello, World!)"));
}

#[test]
fn end_to_end_pdf_with_text_image_transparency_pdfa() {
    let mut doc = PdfDocument::new();
    doc.set_pdfa_conformance(PdfALevel::A2b); // A2b permits transparency.

    // Seed an RGBA image on the document. PDF/A forbids /Interpolate true.
    let data = vec![200u8; 8 * 8 * 4];
    let (img_idx, mask_idx) = doc.images_mut().add_rgba(8, 8, &data);
    doc.images_mut().get_mut(img_idx).unwrap().interpolate = false;
    doc.images_mut().get_mut(mask_idx).unwrap().interpolate = false;

    // PDF/A requires every font to be embedded, the standard 14 included.
    let font_idx = doc.fonts_mut().register_truetype("Demo", DEMO_TTF.to_vec());

    {
        let mut canvas = doc.begin_page(612.0, 792.0);
        canvas.set_font(font_idx);

        let mut paint = Paint::new();
        paint.set_color32(Color::from_rgb(0, 0, 0));
        canvas
            // Every character must have a glyph in the embedded font (the
            // fixture only has `A`): PDF/A forbids text shown with .notdef.
            .draw_text("AAA", 72.0, 100.0, 14.0, &paint)
            .expect("draw_text should succeed");

        // Translucent rect — should register an ExtGState.
        let mut translucent = Paint::new();
        translucent.set_color32(Color::from_argb(96, 255, 64, 64));
        canvas.draw_rect(&Rect::from_xywh(72.0, 150.0, 200.0, 80.0), &translucent);

        canvas.draw_image(img_idx, 300.0, 150.0, 100.0, 100.0);

        let page = canvas.finish();
        doc.end_page(page);
    }

    let mut buf = Vec::new();
    doc.write_to(&mut buf)
        .expect("write should succeed for A2b");

    // `PdfDocument::write_to` emits a binary marker (4 high bits) after the
    // header; cope with non-UTF-8 bytes by using `from_utf8_lossy`.
    let s_cow = String::from_utf8_lossy(&buf);
    let s = &*s_cow;
    // Structural sanity checks.
    assert!(
        buf.starts_with(b"%PDF-1.7"),
        "expected PDF-1.7 header for A2b"
    );
    assert!(s.contains("xref"));
    assert!(s.contains("startxref"));
    assert!(s.contains("%%EOF"));

    // Resources dict populated.
    assert!(s.contains("/Font << /F1"), "font missing from resources");
    assert!(
        s.contains("/XObject << /Im"),
        "image missing from resources"
    );
    assert!(s.contains("/ExtGState << /GS"), "extgstate missing");

    // XMP metadata + output intent from PDF/A wiring.
    assert!(s.contains("/Type /Metadata"));
    assert!(s.contains("/Type /OutputIntent"));
    assert!(s.contains("pdfaid:part>2"));

    // Image XObject emitted with SMask resolved to a real object id (not
    // the raw manager index).
    assert!(s.contains("/SMask"));

    // ToUnicode CMap emitted for the font.
    assert!(s.contains("/ToUnicode"));
    assert!(s.contains("beginbfchar"));
    assert!(s.contains("/FontFile2"));
    assert!(!s.contains("/Interpolate"));

    assert_pdf_structure(&buf);
}

#[test]
fn truetype_embedding_emits_fontfile2_and_widths() {
    let mut doc = PdfDocument::new();

    let font_idx = doc.fonts_mut().register_truetype("Demo", DEMO_TTF.to_vec());

    {
        let mut canvas = doc.begin_page(200.0, 200.0);
        canvas.set_font(font_idx);
        let paint = Paint::new();
        canvas
            .draw_text("A", 10.0, 20.0, 12.0, &paint)
            .expect("draw_text should succeed");
        let page = canvas.finish();
        doc.end_page(page);
    }

    let mut buf = Vec::new();
    doc.write_to(&mut buf).expect("write should succeed");

    let s = String::from_utf8_lossy(&buf);

    // The TTF is compressed (flate) inside a FontFile2 stream. We detect it
    // via the object header marker.
    assert!(s.contains("/FontFile2"), "no FontFile2 stream: {s}");
    assert!(s.contains("/FontDescriptor"), "no FontDescriptor reference");
    assert!(s.contains("/Subtype /TrueType"));
    // Subset prefix on the BaseFont (six uppercase letters + '+').
    let subset_re = regex_lite(&s, "/BaseFont /", "+Demo");
    assert!(
        subset_re,
        "BaseFont should carry a six-letter subset prefix; output: {}",
        &s[..2000.min(s.len())]
    );

    // Widths array: the demo.ttf has only 'A' mapped, so widths for 'A'
    // (ASCII 0x41 = 65) must be nonzero. The font's FirstChar/LastChar
    // should include 65.
    assert!(
        s.contains("/FirstChar 65") || s.contains("/FirstChar 33"),
        "unexpected FirstChar range"
    );
}

/// The byte-level subsetter must produce a `FontFile2` stream whose
/// declared `/Length1` (the uncompressed byte length of the TTF data)
/// does not exceed the original font size. For the demo fixture which
/// has only 2 glyphs, the subset is typically comparable in size to the
/// original (there's little to prune); the real guard is that the stream
/// is structurally valid and still parses as a TrueType face after being
/// extracted from the PDF.
#[test]
fn truetype_subset_length1_matches_stream_length() {
    let mut doc = PdfDocument::new();

    let font_idx = doc.fonts_mut().register_truetype("Demo", DEMO_TTF.to_vec());

    {
        let mut canvas = doc.begin_page(200.0, 200.0);
        canvas.set_font(font_idx);
        let paint = Paint::new();
        canvas
            .draw_text("A", 10.0, 20.0, 12.0, &paint)
            .expect("draw_text should succeed");
        let page = canvas.finish();
        doc.end_page(page);
    }

    let mut buf = Vec::new();
    doc.write_to(&mut buf).expect("write should succeed");

    // The FontFile2 stream header is
    // `<< /Length C /Length1 U /Filter /FlateDecode >>`: C is the size of
    // the compressed stream data, U the size of the font once decoded.
    let l1_pos = find_from(&buf, b"/Length1 ", 0).expect("FontFile2 must declare /Length1");
    let (length1, _) = parse_uint(&buf[l1_pos + 9..]).expect("/Length1 value");
    let dict_start = buf[..l1_pos]
        .windows(2)
        .rposition(|w| w == b"<<")
        .expect("start of the FontFile2 dictionary");
    let len_pos = find_from(&buf, b"/Length ", dict_start).expect("/Length");
    assert!(len_pos < l1_pos, "/Length belongs to the same dictionary");
    let (length, _) = parse_uint(&buf[len_pos + 8..]).expect("/Length value");

    let data_start = find_from(&buf, b"stream\n", l1_pos).expect("stream keyword") + 7;
    let data = &buf[data_start..data_start + length];
    assert!(
        buf[data_start + length..].starts_with(b"\nendstream"),
        "/Length must be the exact size of the compressed data"
    );

    let mut font = Vec::new();
    std::io::Read::read_to_end(&mut flate2::read::ZlibDecoder::new(data), &mut font)
        .expect("FontFile2 data must be valid FlateDecode data");
    assert_eq!(
        font.len(),
        length1,
        "/Length1 must be the decoded size of the embedded font"
    );
    // demo.ttf is tiny and both its glyphs are kept, so the subset is the
    // same size as the input give or take table padding — never larger.
    assert!(length1 > 0 && length1 <= DEMO_TTF.len() + 16, "{length1}");
    // And what was embedded is the font, still parseable, same glyph count.
    let embedded = ttf_parser::Face::parse(&font, 0).expect("embedded font parses");
    let original = ttf_parser::Face::parse(DEMO_TTF, 0).expect("demo.ttf parses");
    assert_eq!(embedded.number_of_glyphs(), original.number_of_glyphs());
}

/// The subsetter strips glyph outlines for glyphs we didn't use. This
/// test uses the `subsetter` entry point directly to prove that a subset
/// of a synthetic fixture containing many 0-filled glyphs is smaller
/// than the original. We build the fixture here rather than ship it so
/// the guard can't rot silently as the crate evolves.
#[test]
fn truetype_subset_actually_prunes_large_glyf() {
    // A 10-glyph TTF with .notdef + 9 glyphs each carrying 1 KB of
    // synthetic outline payload. We keep only glyphs 0 and 2 — so the
    // subset should drop ~8 KB of glyf data.
    let full = build_synthetic_ttf(10, 1024);
    let full_len = full.len();

    let mut keep = std::collections::BTreeSet::new();
    keep.insert(2);
    let subset =
        skia_rs_pdf::subset_truetype_for_tests(&full, &keep).expect("subset of synthetic ttf");

    assert!(
        subset.len() < full_len - 6_000,
        "subset {} should be much smaller than full {}",
        subset.len(),
        full_len
    );

    // Subset must still parse as a TTF.
    let face = ttf_parser::Face::parse(&subset, 0).expect("subset parses");
    assert_eq!(face.number_of_glyphs() as usize, 10);
}

/// A Type0 (CID-keyed) font, once registered and used, must emit a
/// `/DescendantFonts` array pointing at a `CIDFontType2` dict with
/// `/CIDToGIDMap`, `/W`, and `/CIDSystemInfo` — per PDF 32000-1 §9.7.6, a
/// Type0 font is otherwise glyph-less.
#[test]
fn type0_font_emits_descendant_fonts_array() {
    let mut doc = PdfDocument::new();

    let font_idx = doc
        .fonts_mut()
        .register_truetype_cid("Demo", DEMO_TTF.to_vec());

    {
        // `draw_text`/`draw_text_with_font` fail closed against Type0/CID
        // fonts (see `type0_font_draw_text_fails_closed` below), so we
        // can't drive resource usage through a live draw here. `set_font`
        // alone is enough to register the font as used for this page's
        // `/Resources`, and the `/DescendantFonts` structure below is
        // emitted for every registered Type0 font regardless of whether
        // any text was drawn through it (see `PdfDocument::write_to`).
        let mut canvas = doc.begin_page(200.0, 200.0);
        canvas.set_font(font_idx);
        let page = canvas.finish();
        doc.end_page(page);
    }

    let mut buf = Vec::new();
    doc.write_to(&mut buf).expect("write should succeed");
    let s = String::from_utf8_lossy(&buf);

    assert!(s.contains("/Subtype /Type0"), "{}", s);
    assert!(
        s.contains("/DescendantFonts ["),
        "missing /DescendantFonts: {s}"
    );
    assert!(s.contains("/Subtype /CIDFontType2"));
    assert!(s.contains("/CIDToGIDMap /Identity"));
    assert!(
        s.contains("/CIDSystemInfo << /Registry (Adobe) /Ordering (Identity) /Supplement 0 >>")
    );
    assert!(s.contains("/W ["));
    // Embedded outlines are shared with the simple-TrueType path.
    assert!(s.contains("/FontFile2"));
}

/// Symbolic standard fonts (`Symbol`, `ZapfDingbats`) must omit `/Encoding`
/// so a reader falls back to the font's built-in encoding; non-symbolic
/// standard fonts (e.g. `Helvetica`) keep `/Encoding /WinAnsiEncoding`.
/// Each font is drawn on its own page so every `/Encoding` occurrence in
/// the output maps back to a single, unambiguous font dict.
#[test]
fn standard_font_encoding_is_omitted_only_for_symbolic_fonts() {
    let mut doc = PdfDocument::new();
    let paint = Paint::new();

    {
        let mut canvas = doc.begin_page(200.0, 200.0);
        canvas.use_standard_font(StandardFont::Symbol);
        canvas
            .draw_text("A", 10.0, 20.0, 12.0, &paint)
            .expect("draw_text should succeed");
        let page = canvas.finish();
        doc.end_page(page);
    }
    let mut buf = Vec::new();
    doc.write_to(&mut buf).expect("write should succeed");
    let s = String::from_utf8_lossy(&buf);
    assert!(
        !s.contains("/Encoding"),
        "Symbol must omit /Encoding to use its built-in encoding: {s}"
    );

    let mut doc = PdfDocument::new();
    {
        let mut canvas = doc.begin_page(200.0, 200.0);
        canvas.use_standard_font(StandardFont::ZapfDingbats);
        canvas
            .draw_text("A", 10.0, 20.0, 12.0, &paint)
            .expect("draw_text should succeed");
        let page = canvas.finish();
        doc.end_page(page);
    }
    let mut buf = Vec::new();
    doc.write_to(&mut buf).expect("write should succeed");
    let s = String::from_utf8_lossy(&buf);
    assert!(
        !s.contains("/Encoding"),
        "ZapfDingbats must omit /Encoding to use its built-in encoding: {s}"
    );

    let mut doc = PdfDocument::new();
    {
        let mut canvas = doc.begin_page(200.0, 200.0);
        canvas.use_standard_font(StandardFont::Helvetica);
        canvas
            .draw_text("A", 10.0, 20.0, 12.0, &paint)
            .expect("draw_text should succeed");
        let page = canvas.finish();
        doc.end_page(page);
    }
    let mut buf = Vec::new();
    doc.write_to(&mut buf).expect("write should succeed");
    let s = String::from_utf8_lossy(&buf);
    assert!(
        s.contains("/Encoding /WinAnsiEncoding"),
        "Helvetica should keep /Encoding /WinAnsiEncoding: {s}"
    );
}

/// A font registered via `register_truetype_cid` is emitted with
/// `/Encoding /Identity-H`, which a reader interprets as a stream of
/// 2-byte CIDs. `draw_text`/`draw_text_with_font` don't yet resolve
/// per-glyph CIDs, so drawing live text through such a font must fail
/// closed with `Err(PdfError::Unsupported)` instead of silently emitting
/// 1-byte `WinAnsi` codes against a 2-byte encoding, which would decode as
/// garbage glyphs.
#[test]
fn type0_font_draw_text_fails_closed() {
    let mut doc = PdfDocument::new();

    let font_idx = doc
        .fonts_mut()
        .register_truetype_cid("Demo", DEMO_TTF.to_vec());

    let mut canvas = doc.begin_page(200.0, 200.0);
    canvas.set_font(font_idx);
    let paint = Paint::new();

    let result = canvas.draw_text("A", 10.0, 20.0, 12.0, &paint);

    match result {
        Err(skia_rs_pdf::PdfError::Unsupported(msg)) => {
            assert!(
                msg.contains("Type0"),
                "expected message to mention Type0/CID font, got: {msg}"
            );
        }
        other => panic!(
            "draw_text against a Type0/Identity-H font must fail closed with \
             Err(PdfError::Unsupported), not emit 1-byte codes; got {other:?}"
        ),
    }
}

/// PDF/A `OutputIntents` require a real, parseable ICC profile in
/// `/DestOutputProfile` — a placeholder byte string is not valid ICC data
/// and fails conformance even though the surrounding PDF object looks
/// structurally correct. Decompress the emitted stream and check for the
/// ICC 'acsp' file signature at its spec-mandated offset (36).
#[test]
fn pdfa_output_intent_embeds_real_icc_profile() {
    use std::io::Read as _;

    let mut doc = PdfDocument::new();
    doc.set_pdfa_conformance(PdfALevel::A2b);
    {
        let canvas = doc.begin_page(100.0, 100.0);
        let page = canvas.finish();
        doc.end_page(page);
    }

    let mut buf = Vec::new();
    doc.write_to(&mut buf).expect("write should succeed");

    // Locate the DestOutputProfile stream and decompress it.
    let needle = b"/N 3 /Alternate /DeviceRGB";
    let start = buf
        .windows(needle.len())
        .position(|w| w == needle)
        .expect("ICC profile stream header not found");
    let stream_start = buf[start..]
        .windows(7)
        .position(|w| w == b"stream\n")
        .map(|p| start + p + 7)
        .expect("stream keyword not found");
    let stream_end = buf[stream_start..]
        .windows(10)
        .position(|w| w == b"\nendstream")
        .map(|p| stream_start + p)
        .expect("endstream not found");

    let mut decoder = flate2::read::ZlibDecoder::new(&buf[stream_start..stream_end]);
    let mut icc = Vec::new();
    decoder
        .read_to_end(&mut icc)
        .expect("ICC stream must be valid FlateDecode data");

    assert!(
        icc.len() > 500,
        "ICC profile too small: {} bytes",
        icc.len()
    );
    assert_eq!(
        &icc[36..40],
        b"acsp",
        "missing ICC file signature 'acsp' at offset 36"
    );
    assert_eq!(&icc[16..20], b"RGB ", "profile must be an RGB color space");
}

/// Construct a minimal TrueType file with `num_glyphs` glyphs, each of
/// which is a "simple glyph" with `outline_bytes` bytes of 0-filled
/// outline data. The resulting font is structurally valid enough for
/// ttf-parser to parse, which is all the subsetter test needs.
fn build_synthetic_ttf(num_glyphs: u16, outline_bytes: usize) -> Vec<u8> {
    build_synthetic_ttf_with_char(num_glyphs, outline_bytes, 65)
}

/// As [`build_synthetic_ttf`], with the single cmap entry mapping the BMP
/// code point `mapped_char` (instead of `A`) to glyph 1.
fn build_synthetic_ttf_with_char(
    num_glyphs: u16,
    outline_bytes: usize,
    mapped_char: u16,
) -> Vec<u8> {
    use std::io::Write as _;
    // ---- Build individual tables ----
    //
    // glyf: one simple glyph per id. A simple glyph with 1 contour, 1
    // point (on-curve, no x/y delta), and `outline_bytes` padding after.
    // Layout: numberOfContours=1 (i16), xMin/yMin/xMax/yMax=0 (4 x i16),
    //         endPtsOfContours[1] = [0] (1 x u16),
    //         instructionLength=0 (u16),
    //         flags[1] = 0x37 (on-curve, x-short +0, y-short +0, 1 byte),
    //         xCoordinates[1] = 0 (1 byte, since x-short), yCoordinates = 0,
    //         padding of `outline_bytes` zero bytes.
    let mut glyf: Vec<u8> = Vec::new();
    let mut offsets: Vec<u32> = vec![0];
    for _ in 0..num_glyphs {
        // numberOfContours
        glyf.extend_from_slice(&1i16.to_be_bytes());
        // bbox
        glyf.extend_from_slice(&[0u8; 8]);
        // endPtsOfContours
        glyf.extend_from_slice(&0u16.to_be_bytes());
        // instructionLength
        glyf.extend_from_slice(&0u16.to_be_bytes());
        // flags: on-curve(1) | x-short(2) | y-short(4) | x-same(16) | y-same(32) = 0x37
        glyf.push(0x37);
        // Per the x/y-short + same flags, the x and y are 0 (no payload bytes
        // are read — "same" means reuse previous; first point defaults to
        // origin). But we still need at least some bytes or ttf-parser may
        // complain. Padding out glyph bodies to a large, distinctive size.
        glyf.extend_from_slice(&vec![0u8; outline_bytes]);
        while !glyf.len().is_multiple_of(2) {
            glyf.push(0);
        }
        offsets.push(u32::try_from(glyf.len()).unwrap_or(u32::MAX));
    }

    // loca (long format, since glyf is already > 65K).
    let mut loca: Vec<u8> = Vec::new();
    for off in &offsets {
        loca.extend_from_slice(&off.to_be_bytes());
    }

    // head: 54 bytes. Magic fields set; indexToLocFormat=1 (long loca).
    let mut head = vec![0u8; 54];
    head[0..4].copy_from_slice(&0x0001_0000u32.to_be_bytes()); // version 1.0
    head[4..8].copy_from_slice(&0x0001_0000u32.to_be_bytes()); // fontRevision
    head[8..12].copy_from_slice(&0u32.to_be_bytes()); // checkSumAdjustment
    head[12..16].copy_from_slice(&0x5F0F_3CF5u32.to_be_bytes()); // magicNumber
    head[16..18].copy_from_slice(&0u16.to_be_bytes()); // flags
    head[18..20].copy_from_slice(&1024u16.to_be_bytes()); // unitsPerEm
    // created/modified (8 bytes each = 16 bytes) — leave as zero.
    head[44..46].copy_from_slice(&0u16.to_be_bytes()); // xMin
    head[46..48].copy_from_slice(&0u16.to_be_bytes()); // yMin
    head[48..50].copy_from_slice(&1024u16.to_be_bytes()); // xMax
    head[50..52].copy_from_slice(&1u16.to_be_bytes()); // indexToLocFormat = 1 (long)
    head[52..54].copy_from_slice(&0u16.to_be_bytes()); // glyphDataFormat

    // maxp v0.5 (6 bytes) is acceptable for TrueType. We use v1.0 (32
    // bytes) to match ttf-parser's expectations more fully.
    let mut maxp = vec![0u8; 32];
    maxp[0..4].copy_from_slice(&0x0001_0000u32.to_be_bytes()); // version 1.0
    maxp[4..6].copy_from_slice(&num_glyphs.to_be_bytes()); // numGlyphs
    // The remaining fields (max points, contours, etc.) can be zero for a
    // passive parser.

    // hhea (36 bytes).
    let mut hhea = vec![0u8; 36];
    hhea[0..4].copy_from_slice(&0x0001_0000u32.to_be_bytes()); // version 1.0
    hhea[4..6].copy_from_slice(&768i16.to_be_bytes()); // ascender
    hhea[6..8].copy_from_slice(&(-256i16).to_be_bytes()); // descender
    hhea[8..10].copy_from_slice(&0i16.to_be_bytes()); // lineGap
    hhea[10..12].copy_from_slice(&1024u16.to_be_bytes()); // advanceWidthMax
    // 8 reserved i16 fields + metricDataFormat + numberOfHMetrics
    hhea[34..36].copy_from_slice(&num_glyphs.to_be_bytes()); // numberOfHMetrics

    // hmtx: numberOfHMetrics * (u16 advance + i16 lsb).
    let mut hmtx: Vec<u8> = Vec::new();
    for _ in 0..num_glyphs {
        hmtx.extend_from_slice(&1024u16.to_be_bytes()); // advance
        hmtx.extend_from_slice(&0i16.to_be_bytes()); // lsb
    }

    // cmap (minimal format-4 mapping chars 32..32+num_glyphs-1 to glyphs
    // 1..num_glyphs). We leave this tiny — ttf-parser needs at least one
    // encoding record to be happy.
    let cmap = build_minimal_cmap(mapped_char);

    let tables: Vec<(&[u8; 4], Vec<u8>)> = vec![
        (b"cmap", cmap),
        (b"glyf", glyf),
        (b"head", head),
        (b"hhea", hhea),
        (b"hmtx", hmtx),
        (b"loca", loca),
        (b"maxp", maxp),
    ];

    // Lay out sfnt.
    let mut sorted: Vec<(&[u8; 4], Vec<u8>)> = tables;
    sorted.sort_by(|a, b| a.0.cmp(b.0));

    let n = u16::try_from(sorted.len()).unwrap_or(u16::MAX);
    let entry_selector = u16::try_from(floor_to_i32(f32::from(n).log2())).unwrap_or(0);
    let search_range = (1u16 << entry_selector) * 16;
    let range_shift = n * 16 - search_range;

    let directory_size = 12 + sorted.len() * 16;
    let mut body_offsets: Vec<u32> = Vec::with_capacity(sorted.len());
    let mut cursor = directory_size;
    for (_, body) in &sorted {
        body_offsets.push(u32::try_from(cursor).unwrap_or(u32::MAX));
        cursor += body.len();
        while !cursor.is_multiple_of(4) {
            cursor += 1;
        }
    }

    let mut out = Vec::with_capacity(cursor);
    // Offset subtable (0x00010000 sfnt version).
    out.extend_from_slice(&0x0001_0000u32.to_be_bytes());
    out.extend_from_slice(&n.to_be_bytes());
    out.extend_from_slice(&search_range.to_be_bytes());
    out.extend_from_slice(&entry_selector.to_be_bytes());
    out.extend_from_slice(&range_shift.to_be_bytes());

    for ((tag, body), offset) in sorted.iter().zip(body_offsets.iter()) {
        out.extend_from_slice(*tag);
        // Checksum — zero is fine for a passive parser.
        out.write_all(&0u32.to_be_bytes()).unwrap();
        out.extend_from_slice(&offset.to_be_bytes());
        out.extend_from_slice(&u32::try_from(body.len()).unwrap_or(u32::MAX).to_be_bytes());
    }

    for (_, body) in &sorted {
        while out.len() % 4 != 0 {
            out.push(0);
        }
        out.extend_from_slice(body);
    }
    while out.len() % 4 != 0 {
        out.push(0);
    }

    out
}

fn build_minimal_cmap(mapped_char: u16) -> Vec<u8> {
    // cmap header: version(u16)=0, numTables(u16)=1.
    let mut cmap: Vec<u8> = Vec::new();
    cmap.extend_from_slice(&0u16.to_be_bytes());
    cmap.extend_from_slice(&1u16.to_be_bytes());
    // encoding record: platformID=3 (Microsoft), encodingID=1 (Unicode BMP),
    // offset = 12 (directly after this record).
    cmap.extend_from_slice(&3u16.to_be_bytes());
    cmap.extend_from_slice(&1u16.to_be_bytes());
    cmap.extend_from_slice(&12u32.to_be_bytes());

    // cmap format 4 subtable: map the single code point `mapped_char` to
    // glyph ID 1. Two segments: the main one plus the mandatory terminator
    // segment starting at 0xFFFF.
    let seg_count = 2u16;
    // format 4 header:
    //   format(u16)=4, length(u16), language(u16)=0, segCountX2(u16),
    //   searchRange, entrySelector, rangeShift, endCode[seg_count],
    //   reservedPad(u16)=0, startCode[seg_count], idDelta[seg_count],
    //   idRangeOffset[seg_count], glyphIdArray (empty)
    let seg_count_x2 = seg_count * 2;
    let entry_selector_4 = u16::try_from(floor_to_i32(f32::from(seg_count).log2())).unwrap_or(0);
    let search_range_4 = 2 * (1u16 << entry_selector_4);
    let range_shift_4 = seg_count_x2 - search_range_4;

    // Segment 1: end=start=mapped_char, delta=1-mapped_char (wraps to GID 1)
    // Segment 2: end=0xFFFF, start=0xFFFF, delta=1, idRangeOffset=0 (GID 0)
    let body_len = 16 + (seg_count as usize) * 8;
    let total_len = 14 + body_len;

    let mut sub: Vec<u8> = Vec::new();
    sub.extend_from_slice(&4u16.to_be_bytes()); // format
    sub.extend_from_slice(&u16::try_from(total_len).unwrap_or(u16::MAX).to_be_bytes());
    sub.extend_from_slice(&0u16.to_be_bytes()); // language
    sub.extend_from_slice(&seg_count_x2.to_be_bytes());
    sub.extend_from_slice(&search_range_4.to_be_bytes());
    sub.extend_from_slice(&entry_selector_4.to_be_bytes());
    sub.extend_from_slice(&range_shift_4.to_be_bytes());
    // endCode
    sub.extend_from_slice(&mapped_char.to_be_bytes());
    sub.extend_from_slice(&0xFFFFu16.to_be_bytes());
    // reservedPad
    sub.extend_from_slice(&0u16.to_be_bytes());
    // startCode
    sub.extend_from_slice(&mapped_char.to_be_bytes());
    sub.extend_from_slice(&0xFFFFu16.to_be_bytes());
    // idDelta — chosen so GID[mapped_char] = 1 (mod 65536), e.g. -64 for 'A'.
    sub.extend_from_slice(&1u16.wrapping_sub(mapped_char).to_be_bytes());
    sub.extend_from_slice(&1i16.to_be_bytes());
    // idRangeOffset
    sub.extend_from_slice(&0u16.to_be_bytes());
    sub.extend_from_slice(&0u16.to_be_bytes());

    cmap.extend_from_slice(&sub);
    cmap
}

/// Tiny helper: check that the string `haystack` contains the pattern
/// `start .{6}end` (where `.{6}` matches six arbitrary chars). Used to
/// verify the `ABCDEF+FontName` subset-prefix syntax without pulling in
/// the `regex` crate.
fn regex_lite(haystack: &str, start: &str, end: &str) -> bool {
    let mut i = 0;
    while let Some(pos) = haystack[i..].find(start) {
        let abs = i + pos + start.len();
        if abs + 6 + end.len() > haystack.len() {
            return false;
        }
        let tag = &haystack[abs..abs + 6];
        let rest = &haystack[abs + 6..abs + 6 + end.len()];
        if tag.chars().all(|c| c.is_ascii_uppercase()) && rest == end {
            return true;
        }
        i = abs;
    }
    false
}

// ---------------------------------------------------------------------------
// Structural validation helper
// ---------------------------------------------------------------------------

/// Parse an unsigned decimal integer at the start of `bytes`, returning the
/// value and the number of digits consumed.
fn parse_uint(bytes: &[u8]) -> Option<(usize, usize)> {
    let digits = bytes.iter().take_while(|b| b.is_ascii_digit()).count();
    if digits == 0 {
        return None;
    }
    let value = std::str::from_utf8(&bytes[..digits]).ok()?.parse().ok()?;
    Some((value, digits))
}

/// First position of `needle` in `haystack` at or after `from`.
fn find_from(haystack: &[u8], needle: &[u8], from: usize) -> Option<usize> {
    haystack[from..]
        .windows(needle.len())
        .position(|w| w == needle)
        .map(|p| p + from)
}

/// Verify the object structure of a PDF produced by this crate and return,
/// per object number, whether the xref table marks it in use.
///
/// Checks that:
/// - `startxref` points at the `xref` keyword and the file ends with `%%EOF`;
/// - every xref entry is exactly 20 bytes in the fixed
///   `nnnnnnnnnn ggggg x \n` layout, entry 0 is the free-list head;
/// - every in-use entry's offset lands on `N 0 obj` for its own number `N`;
/// - the trailer's `/Size` equals the number of xref entries;
/// - every stream's `/Length` is exactly the number of bytes between
///   `stream\n` and `\nendstream`;
/// - objects are contiguous (each ends where the next begins, the last at
///   the xref table), so nothing is written outside a tracked object;
/// - every indirect reference `N 0 R` in an object's dictionary names an
///   in-use object.
#[allow(
    clippy::too_many_lines,
    clippy::option_if_let_else,
    reason = "a linear structural walk over the file reads best as one function with explicit match arms"
)]
fn assert_pdf_structure(buf: &[u8]) -> Vec<bool> {
    assert!(buf.starts_with(b"%PDF-1."), "missing header");
    assert!(buf.ends_with(b"%%EOF\n"), "missing %%EOF trailer");

    // startxref
    let sx = buf
        .windows(10)
        .rposition(|w| w == b"startxref\n")
        .expect("startxref keyword");
    let (xref_off, _) = parse_uint(&buf[sx + 10..]).expect("startxref offset");
    assert!(
        buf[xref_off..].starts_with(b"xref\n0 "),
        "startxref does not point at the xref table"
    );

    // xref subsection header: "0 <size>\n"
    let (size, size_digits) = parse_uint(&buf[xref_off + 7..]).expect("xref size");
    let entries_start = xref_off + 7 + size_digits + 1;
    assert_eq!(buf[entries_start - 1], b'\n');

    let mut in_use = vec![false; size];
    let mut offsets: Vec<(usize, usize)> = Vec::new(); // (offset, object number)
    for (n, used) in in_use.iter_mut().enumerate() {
        let e = &buf[entries_start + n * 20..entries_start + n * 20 + 20];
        assert!(
            e[..10].iter().all(u8::is_ascii_digit)
                && e[10] == b' '
                && e[11..16].iter().all(u8::is_ascii_digit)
                && e[16] == b' '
                && &e[18..] == b" \n",
            "malformed xref entry {n}: {:?}",
            String::from_utf8_lossy(e)
        );
        let (off, _) = parse_uint(&e[..10]).unwrap();
        match e[17] {
            b'n' => {
                assert_ne!(n, 0, "object 0 must be free");
                assert_eq!(&e[11..16], b"00000");
                *used = true;
                offsets.push((off, n));
            }
            b'f' => {
                assert_eq!(&e[11..16], b"65535", "free entry {n} generation");
            }
            other => panic!("xref entry {n} has type {:?}", char::from(other)),
        }
    }
    assert!(!in_use[0]);

    // trailer
    let trailer_off = entries_start + size * 20;
    let expected_trailer = format!("trailer\n<< /Size {size} /Root ");
    assert!(
        buf[trailer_off..].starts_with(expected_trailer.as_bytes()),
        "trailer /Size does not match the xref entry count: {:?}",
        String::from_utf8_lossy(&buf[trailer_off..(trailer_off + 60).min(buf.len())])
    );

    // objects
    offsets.sort_unstable();
    let mut expected_start = offsets.first().map_or(xref_off, |&(off, _)| off);
    for &(off, n) in &offsets {
        assert_eq!(
            off, expected_start,
            "object {n} does not start where the previous object ended"
        );
        let header = format!("{n} 0 obj\n");
        assert!(
            buf[off..].starts_with(header.as_bytes()),
            "xref offset for object {n} lands on {:?}",
            String::from_utf8_lossy(&buf[off..(off + 20).min(buf.len())])
        );

        let endobj = find_from(buf, b"endobj\n", off).expect("endobj");
        let stream = find_from(buf, b"\nstream\n", off).filter(|&p| p < endobj);
        let (dict_end, object_end) = match stream {
            Some(stream_kw) => {
                let dict = &buf[off..stream_kw];
                let len_pos = find_from(dict, b"/Length ", 0)
                    .unwrap_or_else(|| panic!("stream object {n} has no /Length"));
                let (length, _) = parse_uint(&dict[len_pos + 8..]).expect("/Length value");
                let data_start = stream_kw + 8;
                let tail = b"\nendstream\nendobj\n";
                assert!(
                    buf[(data_start + length).min(buf.len())..].starts_with(tail),
                    "object {n}: /Length {length} does not match the stream data"
                );
                (stream_kw, data_start + length + tail.len())
            }
            None => (endobj, endobj + 7),
        };
        expected_start = object_end;

        // Every `N 0 R` in the dictionary must name an in-use object.
        let dict = String::from_utf8_lossy(&buf[off + header.len()..dict_end]).into_owned();
        let mut rest = dict.as_str();
        while let Some(pos) = rest.find(" 0 R") {
            let before = &rest[..pos];
            let digits = before.bytes().rev().take_while(u8::is_ascii_digit).count();
            let target: usize = before[before.len() - digits..]
                .parse()
                .unwrap_or_else(|_| panic!("object {n}: malformed reference in {dict}"));
            assert!(
                in_use.get(target).copied().unwrap_or(false),
                "object {n} references object {target}, which is not in the file: {dict}"
            );
            rest = &rest[pos + 4..];
        }
    }
    assert_eq!(
        expected_start, xref_off,
        "the last object does not end at the xref table"
    );

    in_use
}

/// Write `doc` and run [`assert_pdf_structure`] over the result.
fn write_checked(doc: &mut PdfDocument) -> Vec<u8> {
    let mut buf = Vec::new();
    doc.write_to(&mut buf).expect("write should succeed");
    assert_pdf_structure(&buf);
    buf
}

/// Add one page to `doc`, drawing through `draw`.
fn add_page(doc: &mut PdfDocument, draw: impl FnOnce(&mut skia_rs_pdf::PdfCanvas<'_>)) {
    let mut canvas = doc.begin_page(200.0, 200.0);
    draw(&mut canvas);
    let page = canvas.finish();
    doc.end_page(page);
}

// ---------------------------------------------------------------------------
// Structural tests
// ---------------------------------------------------------------------------

#[test]
fn structure_of_empty_document_is_valid() {
    let mut doc = PdfDocument::new();
    let buf = write_checked(&mut doc);
    // A document without pages is written with one blank page: readers
    // reject an empty page tree.
    assert!(String::from_utf8_lossy(&buf).contains("/Count 1"));

    // And with an empty page plus metadata.
    let mut doc = PdfDocument::new();
    doc.metadata_mut().title = Some("Empty (page)".to_string());
    add_page(&mut doc, |_| {});
    write_checked(&mut doc);
}

#[test]
fn structure_of_pdfa_document_is_valid() {
    for level in [PdfALevel::A1b, PdfALevel::A2b, PdfALevel::A3b] {
        let mut doc = PdfDocument::new();
        doc.set_pdfa_conformance(level);
        doc.metadata_mut().title = Some("Archive".to_string());
        let font = doc.fonts_mut().register_truetype("Demo", DEMO_TTF.to_vec());
        add_page(&mut doc, |c| {
            c.set_font(font);
            c.draw_text("A", 10.0, 20.0, 12.0, &Paint::new()).unwrap();
            c.draw_rect(&Rect::from_xywh(5.0, 5.0, 20.0, 20.0), &Paint::new());
        });
        let buf = write_checked(&mut doc);
        let s = String::from_utf8_lossy(&buf);
        assert!(s.contains("/Type /Metadata"));
        assert!(s.contains("/Type /OutputIntent"));
    }
}

#[test]
fn structure_of_embedded_font_document_is_valid() {
    let mut doc = PdfDocument::new();
    let demo = doc.fonts_mut().register_truetype("Demo", DEMO_TTF.to_vec());
    let synthetic = doc
        .fonts_mut()
        .register_truetype("Synthetic", build_synthetic_ttf(10, 1024));
    add_page(&mut doc, |c| {
        c.set_font(demo);
        c.draw_text("A", 10.0, 20.0, 12.0, &Paint::new()).unwrap();
        c.set_font(synthetic);
        c.draw_text("A", 10.0, 40.0, 12.0, &Paint::new()).unwrap();
        c.use_standard_font(StandardFont::Helvetica);
        c.draw_text("plain (text) \\ here", 10.0, 60.0, 12.0, &Paint::new())
            .unwrap();
    });
    let buf = write_checked(&mut doc);
    let s = String::from_utf8_lossy(&buf);
    assert_eq!(s.matches("/FontFile2 ").count(), 2);
}

#[test]
fn structure_of_type0_document_is_valid() {
    let mut doc = PdfDocument::new();
    let font = doc
        .fonts_mut()
        .register_truetype_cid("Demo", DEMO_TTF.to_vec());
    add_page(&mut doc, |c| c.set_font(font));
    let buf = write_checked(&mut doc);
    assert!(String::from_utf8_lossy(&buf).contains("/DescendantFonts ["));
}

#[test]
fn structure_of_image_document_is_valid() {
    let mut doc = PdfDocument::new();
    let rgb = doc.images_mut().add_rgb(2, 2, &[7u8; 12]);
    let (rgba, _mask) = doc.images_mut().add_rgba(3, 3, &[9u8; 36]);
    let gray = doc.images_mut().add_grayscale(2, 1, &[0, 255]);
    let jpeg = doc
        .images_mut()
        .add_jpeg(1, 1, vec![0xFF, 0xD8, 0xFF, 0xD9]);
    let empty = doc.images_mut().add_rgb(0, 0, &[]);
    add_page(&mut doc, |c| {
        for (i, idx) in [rgb, rgba, gray, jpeg, empty].into_iter().enumerate() {
            let x = 10.0 * f32::from(u8::try_from(i).unwrap());
            c.draw_image(idx, x, 0.0, 10.0, 10.0);
        }
        let mut translucent = Paint::new();
        translucent.set_color32(Color::from_argb(100, 0, 0, 255));
        c.draw_rect(&Rect::from_xywh(0.0, 50.0, 10.0, 10.0), &translucent);
    });
    let buf = write_checked(&mut doc);
    let s = String::from_utf8_lossy(&buf);
    assert_eq!(s.matches("/SMask ").count(), 1);
    // The zero-sized image is never referenced from the page.
    assert!(
        !s.contains("/Im6 "),
        "zero-sized image must not be a resource"
    );
}

// ---------------------------------------------------------------------------
// Regression tests
// ---------------------------------------------------------------------------

/// A Type0 font whose data has been removed used to reserve an object id
/// that was never written, shifting every later xref entry.
#[test]
fn type0_font_without_data_keeps_xref_consistent() {
    let mut doc = PdfDocument::new();
    let font = doc
        .fonts_mut()
        .register_truetype_cid("Demo", DEMO_TTF.to_vec());
    doc.fonts_mut().get_mut(font).unwrap().font_data = None;
    let helvetica = doc.fonts_mut().register_standard(StandardFont::Helvetica);
    doc.images_mut().add_rgb(1, 1, &[1, 2, 3]);
    add_page(&mut doc, |c| {
        c.set_font(font);
        c.set_font(helvetica);
        c.draw_text("after", 0.0, 0.0, 10.0, &Paint::new()).unwrap();
    });
    let buf = write_checked(&mut doc);
    let s = String::from_utf8_lossy(&buf);
    // Written as a complete, non-embedded standard font instead of a Type0
    // dictionary with a dangling /DescendantFonts.
    assert!(!s.contains("/DescendantFonts"));
    assert!(!s.contains("/Subtype /Type0"));

    // Same for a font relabelled to the unsupported CFF type.
    let mut doc = PdfDocument::new();
    let font = doc.fonts_mut().register_truetype("Demo", DEMO_TTF.to_vec());
    doc.fonts_mut().get_mut(font).unwrap().font_type = skia_rs_pdf::PdfFontType::OpenTypeCff;
    add_page(&mut doc, |c| c.set_font(font));
    let buf = write_checked(&mut doc);
    assert!(!String::from_utf8_lossy(&buf).contains("/Subtype /Type0"));
}

#[test]
fn font_name_is_escaped_as_pdf_name() {
    let mut doc = PdfDocument::new();
    let hostile = "Open Sans (Bold)/x >>\nendobj\n99 0 obj é#";
    let simple = doc
        .fonts_mut()
        .register_truetype(hostile, DEMO_TTF.to_vec());
    let cid = doc
        .fonts_mut()
        .register_truetype_cid(hostile, DEMO_TTF.to_vec());
    add_page(&mut doc, |c| {
        c.set_font(cid);
        c.set_font(simple);
        c.draw_text("A", 0.0, 10.0, 10.0, &Paint::new()).unwrap();
    });
    let buf = write_checked(&mut doc);
    let s = String::from_utf8_lossy(&buf);
    let escaped = "+OpenSans#28Bold#29#2Fx#3E#3E#0Aendobj#0A990obj#C3#A9#23";
    // BaseFont (simple, Type0, CIDFont) and FontName (two descriptors).
    assert_eq!(s.matches(escaped).count(), 5, "{s}");
    assert!(!s.contains("99 0 obj"), "name injected an object");
    assert!(!s.contains("(Bold)"));
}

#[test]
fn truetype_widths_use_winansi_codes() {
    // A font whose only mapped character is U+20AC EURO SIGN, which
    // WinAnsiEncoding places at code 0x80 (128).
    let font_data = build_synthetic_ttf_with_char(3, 16, 0x20AC);
    let mut doc = PdfDocument::new();
    let font = doc.fonts_mut().register_truetype("Euro", font_data);
    assert!(doc.fonts_mut().get(font).unwrap().is_embedded());
    add_page(&mut doc, |c| {
        c.set_font(font);
        c.draw_text("\u{20AC}", 0.0, 10.0, 10.0, &Paint::new())
            .unwrap();
    });
    let buf = write_checked(&mut doc);
    let s = String::from_utf8_lossy(&buf);
    assert!(s.contains("/FirstChar 128\n/LastChar 128\n"), "{s}");
    assert!(s.contains("/Widths [1000 ]"), "{s}");
    // The content stream and ToUnicode CMap use the same code.
    assert!(buf.windows(6).any(|w| w == b"(\x80) Tj"));
    assert!(s.contains("<80> <20AC>"));
}

#[test]
fn fallback_question_mark_glyph_survives_subsetting() {
    // Font whose only mapped character is '?', at glyph 1.
    let font_data = build_synthetic_ttf_with_char(3, 16, u16::from(b'?'));
    let mut doc = PdfDocument::new();
    let font = doc.fonts_mut().register_truetype("Q", font_data);
    add_page(&mut doc, |c| {
        c.set_font(font);
        // U+4E2D is not representable; it is drawn as '?'.
        c.draw_text("\u{4E2D}", 0.0, 10.0, 10.0, &Paint::new())
            .unwrap();
    });
    assert_eq!(
        doc.fonts_mut().get(font).unwrap().used_glyphs,
        vec![1],
        "the glyph actually drawn must be kept by the subsetter"
    );
    write_checked(&mut doc);
}

#[test]
fn invalid_truetype_data_is_never_embedded() {
    let mut otto = b"OTTO".to_vec();
    otto.extend_from_slice(&[0u8; 128]);

    let mut doc = PdfDocument::new();
    assert!(matches!(
        doc.fonts_mut().try_register_truetype("Cff", otto.clone()),
        Err(PdfError::Unsupported(_))
    ));
    assert!(matches!(
        doc.fonts_mut()
            .try_register_truetype_cid("Cff", otto.clone()),
        Err(PdfError::Unsupported(_))
    ));

    let simple = doc.fonts_mut().register_truetype("Cff", otto.clone());
    let cid = doc.fonts_mut().register_truetype_cid("Cff", otto);
    add_page(&mut doc, |c| {
        c.set_font(simple);
        c.draw_text("text", 0.0, 10.0, 10.0, &Paint::new()).unwrap();
        // The fallback is a simple font, so drawing through the "CID"
        // registration works too.
        c.set_font(cid);
        c.draw_text("text", 0.0, 30.0, 10.0, &Paint::new()).unwrap();
    });
    let buf = write_checked(&mut doc);
    let s = String::from_utf8_lossy(&buf);
    assert!(!s.contains("/FontFile2"));
    assert!(!s.contains("OTTO"));
    assert!(s.contains("/Subtype /Type1\n/BaseFont /Helvetica\n"));
}

#[test]
fn pdfa_rejects_unembedded_standard_font() {
    for level in [PdfALevel::A1b, PdfALevel::A2b] {
        let mut doc = PdfDocument::new();
        doc.set_pdfa_conformance(level);
        add_page(&mut doc, |c| {
            c.use_standard_font(StandardFont::Helvetica);
            c.draw_text("x", 0.0, 10.0, 10.0, &Paint::new()).unwrap();
        });
        let errors = doc
            .validate_pdfa()
            .expect_err("standard font is not embedded");
        assert!(
            errors
                .iter()
                .any(|e| e.code == skia_rs_pdf::PdfAErrorCode::FontNotEmbedded),
            "{errors:?}"
        );
        let mut buf = Vec::new();
        match doc.write_to(&mut buf) {
            Err(PdfError::Validation(msgs)) => {
                assert!(msgs.join(" ").contains("Helvetica"), "{msgs:?}");
            }
            other => panic!("expected a validation error, got {other:?}"),
        }
        assert_eq!(buf.len(), 0, "nothing may be written on failure");
    }
}

#[test]
fn pdfa_rejects_interpolated_images() {
    let mut doc = PdfDocument::new();
    doc.set_pdfa_conformance(PdfALevel::A2b);
    let img = doc.images_mut().add_rgb(1, 1, &[1, 2, 3]);
    add_page(&mut doc, |c| c.draw_image(img, 0.0, 0.0, 10.0, 10.0));

    match doc.to_bytes() {
        Err(PdfError::Validation(msgs)) => {
            assert!(msgs.join(" ").contains("/Interpolate"), "{msgs:?}");
        }
        other => panic!("expected a validation error, got {other:?}"),
    }

    doc.images_mut().get_mut(img).unwrap().interpolate = false;
    let buf = write_checked(&mut doc);
    assert!(!String::from_utf8_lossy(&buf).contains("/Interpolate"));
}

#[test]
fn pdfa1_rejects_soft_masked_images() {
    let build = |level| {
        let mut doc = PdfDocument::new();
        doc.set_pdfa_conformance(level);
        let (img, mask) = doc.images_mut().add_rgba(1, 1, &[1, 2, 3, 128]);
        doc.images_mut().get_mut(img).unwrap().interpolate = false;
        doc.images_mut().get_mut(mask).unwrap().interpolate = false;
        add_page(&mut doc, |c| c.draw_image(img, 0.0, 0.0, 10.0, 10.0));
        doc
    };

    match build(PdfALevel::A1b).to_bytes() {
        Err(PdfError::Validation(msgs)) => {
            assert!(msgs.join(" ").contains("Transparency"), "{msgs:?}");
        }
        other => panic!("expected a validation error, got {other:?}"),
    }
    // PDF/A-2 permits transparency.
    write_checked(&mut build(PdfALevel::A2b));
}

/// Text between `open` and `close` in `s`.
fn between<'a>(s: &'a str, open: &str, close: &str) -> &'a str {
    let start = s.find(open).unwrap_or_else(|| panic!("missing {open}")) + open.len();
    let end = s[start..]
        .find(close)
        .unwrap_or_else(|| panic!("missing {close} after {open}"));
    &s[start..start + end]
}

#[test]
fn pdfa_info_and_xmp_agree() {
    let mut doc = PdfDocument::new();
    doc.set_pdfa_conformance(PdfALevel::A2b);
    {
        let md = doc.metadata_mut();
        md.title = Some("T & <x>".to_string());
        md.author = Some("Ann Author".to_string());
        md.subject = Some("Subj".to_string());
        md.keywords = Some("k1, k2".to_string());
        md.creator = Some("App".to_string());
        md.creation_date = Some("D:20240102030405+02'00'".to_string());
    }
    add_page(&mut doc, |_| {});
    let buf = write_checked(&mut doc);
    let s = String::from_utf8_lossy(&buf).into_owned();

    // Info dictionary.
    assert!(s.contains("/Title (T & <x>)"));
    assert!(s.contains("/Author (Ann Author)"));
    assert!(s.contains("/Subject (Subj)"));
    assert!(s.contains("/Keywords (k1, k2)"));
    assert!(s.contains("/Creator (App)"));
    assert!(s.contains("/CreationDate (D:20240102030405+02'00')"));

    // XMP packet carries the equivalent of every Info entry.
    assert_eq!(
        between(
            &s,
            "<dc:title><rdf:Alt><rdf:li xml:lang=\"x-default\">",
            "<"
        ),
        "T &amp; &lt;x&gt;"
    );
    assert_eq!(
        between(&s, "<dc:creator><rdf:Seq><rdf:li>", "<"),
        "Ann Author"
    );
    assert_eq!(
        between(
            &s,
            "<dc:description><rdf:Alt><rdf:li xml:lang=\"x-default\">",
            "<"
        ),
        "Subj"
    );
    assert_eq!(between(&s, "<pdf:Keywords>", "<"), "k1, k2");
    assert_eq!(between(&s, "<xmp:CreatorTool>", "<"), "App");
    assert_eq!(
        between(&s, "<xmp:CreateDate>", "<"),
        "2024-01-02T03:04:05+02:00"
    );
    assert_eq!(
        between(&s, "<pdf:Producer>", "<"),
        between(&s, "/Producer (", ")")
    );

    // No ModDate was supplied: both sides use the generated timestamp.
    let digits = |t: &str| t.chars().filter(char::is_ascii_digit).collect::<String>();
    let info_mod = between(&s, "/ModDate (", ")");
    let xmp_mod = between(&s, "<xmp:ModifyDate>", "<");
    assert!(
        info_mod.starts_with("D:") && info_mod.ends_with('Z'),
        "{info_mod}"
    );
    assert_eq!(digits(info_mod), digits(xmp_mod));

    // With no caller metadata at all the two still agree.
    let mut doc = PdfDocument::new();
    doc.set_pdfa_conformance(PdfALevel::A1b);
    add_page(&mut doc, |_| {});
    let buf = write_checked(&mut doc);
    let s = String::from_utf8_lossy(&buf).into_owned();
    assert!(!s.contains("<dc:title>") && !s.contains("/Title"));
    assert_eq!(
        between(&s, "<xmp:CreatorTool>", "<"),
        between(&s, "/Creator (", ")")
    );
    assert_eq!(
        digits(between(&s, "/CreationDate (", ")")),
        digits(between(&s, "<xmp:CreateDate>", "<"))
    );
}

#[test]
fn info_dict_writes_creation_and_mod_dates() {
    let mut doc = PdfDocument::new();
    doc.metadata_mut().creation_date = Some("D:20200101000000Z".to_string());
    doc.metadata_mut().mod_date = Some("D:20210203040506Z".to_string());
    add_page(&mut doc, |_| {});
    let buf = write_checked(&mut doc);
    let s = String::from_utf8_lossy(&buf);
    assert!(s.contains("/CreationDate (D:20200101000000Z)"), "{s}");
    assert!(s.contains("/ModDate (D:20210203040506Z)"), "{s}");
    assert!(
        s.contains("/Info "),
        "dates alone must produce an Info dict"
    );
}

#[test]
fn soft_masks_and_groups_are_written_with_resolved_references() {
    let mut doc = PdfDocument::new();
    let (good_gs, dangling_gs, orphan_gs) = {
        let t = doc.transparency_mut();
        let mut group = TransparencyGroup::new([0.0, 0.0, 10.0, 10.0]);
        group.set_isolated(true).set_color_space("DeviceGray");
        group.content = b"0.5 g 0 0 10 10 re f".to_vec();
        let group_idx = u32::try_from(t.add_group(group)).unwrap();

        let mut mask = SoftMask::luminosity(group_idx);
        mask.transfer = Some(4242); // no such object: must not be written
        let mask_idx = u32::try_from(t.add_soft_mask(mask)).unwrap();
        // A soft mask pointing at a group that does not exist.
        let bad_mask_idx = u32::try_from(t.add_soft_mask(SoftMask::alpha(77))).unwrap();

        let mut good = ExtGraphicsState::default();
        good.set_soft_mask(mask_idx);
        let mut dangling = ExtGraphicsState::default();
        dangling.set_soft_mask(999);
        let mut orphan = ExtGraphicsState::default();
        orphan.set_soft_mask(bad_mask_idx);
        (
            t.add_ext_gstate(good),
            t.add_ext_gstate(dangling),
            t.add_ext_gstate(orphan),
        )
    };
    add_page(&mut doc, |c| {
        assert!(c.use_ext_gstate(good_gs));
        assert!(c.use_ext_gstate(dangling_gs));
        assert!(c.use_ext_gstate(orphan_gs));
        c.draw_rect(&Rect::from_xywh(0.0, 0.0, 10.0, 10.0), &Paint::new());
    });

    // `assert_pdf_structure` proves every reference resolves.
    let buf = write_checked(&mut doc);
    let s = String::from_utf8_lossy(&buf);
    assert!(s.contains("/Subtype /Form"), "group XObject missing");
    assert!(s.contains("/S /Luminosity"), "soft mask missing");
    assert_eq!(s.matches("/Type /Mask").count(), 1, "invalid mask written");
    assert_eq!(s.matches("/SMask ").count(), 1, "dangling /SMask written");
    assert!(!s.contains("/TR "));
    assert!(!s.contains("4242") && !s.contains("999 0 R") && !s.contains("77 0 R"));
}

#[test]
fn image_soft_mask_with_unknown_index_is_dropped() {
    let mut doc = PdfDocument::new();
    let img = doc.images_mut().add_rgb(1, 1, &[1, 2, 3]);
    doc.images_mut().get_mut(img).unwrap().set_soft_mask(42);
    add_page(&mut doc, |c| c.draw_image(img, 0.0, 0.0, 10.0, 10.0));
    let buf = write_checked(&mut doc);
    assert!(!String::from_utf8_lossy(&buf).contains("/SMask"));
}

#[test]
fn symbolic_standard_fonts_omit_tounicode() {
    for font in [StandardFont::Symbol, StandardFont::ZapfDingbats] {
        let mut doc = PdfDocument::new();
        add_page(&mut doc, |c| {
            c.use_standard_font(font);
            c.draw_text("abc", 0.0, 10.0, 10.0, &Paint::new()).unwrap();
        });
        let buf = write_checked(&mut doc);
        assert!(!String::from_utf8_lossy(&buf).contains("/ToUnicode"));
    }
}

#[test]
fn hand_built_page_with_unknown_resources_does_not_panic() {
    let mut doc = PdfDocument::new();
    doc.end_page(PageContent {
        width: f32::NAN,
        height: f32::INFINITY,
        object_id: 0,
        content: b"0 0 1 1 re f".to_vec(),
        used_fonts: vec![9],
        used_images: vec![9],
        used_ext_gstates: vec![9],
    });
    let buf = write_checked(&mut doc);
    let s = String::from_utf8_lossy(&buf);
    assert!(!s.contains("NaN") && !s.contains("inf"), "{s}");
    assert!(s.contains("/MediaBox [0 0 1 1]"), "{s}");
    assert!(!s.contains("/F10") && !s.contains("/Im10") && !s.contains("/GS10"));
}

#[test]
fn non_finite_page_size_is_replaced() {
    let mut doc = PdfDocument::new();
    let canvas = doc.begin_page(f32::NAN, -5.0);
    let page = canvas.finish();
    doc.end_page(page);
    let buf = write_checked(&mut doc);
    let s = String::from_utf8_lossy(&buf);
    assert!(s.contains("/MediaBox [0 0 1 1]"), "{s}");
    assert!(!s.contains("NaN"));
}

#[test]
fn unbalanced_save_is_closed_in_the_written_page() {
    let mut doc = PdfDocument::new();
    add_page(&mut doc, |c| {
        c.save();
        c.translate(5.0, 5.0);
        c.save();
    });
    let buf = write_checked(&mut doc);
    let s = String::from_utf8_lossy(&buf);
    assert_eq!(s.matches("q\n").count(), s.matches("Q\n").count());
    assert_eq!(s.matches("Q\n").count(), 2);
}

/// A minimal JPEG header announcing a 1x1 image with `components` channels.
fn jpeg_header(components: u8) -> Vec<u8> {
    let mut jpeg = vec![
        0xFF, 0xD8, 0xFF, 0xC0, 0x00, 0x14, 0x08, 0x00, 0x01, 0x00, 0x01,
    ];
    jpeg.push(components);
    jpeg.extend_from_slice(&[0u8; 12]);
    jpeg.extend_from_slice(&[0xFF, 0xD9]);
    jpeg
}

#[test]
fn pdfa_rejects_device_cmyk_images() {
    for level in [PdfALevel::A1b, PdfALevel::A2b] {
        let mut doc = PdfDocument::new();
        doc.set_pdfa_conformance(level);
        let cmyk = doc.images_mut().add_jpeg(1, 1, jpeg_header(4));
        doc.images_mut().get_mut(cmyk).unwrap().interpolate = false;
        add_page(&mut doc, |c| c.draw_image(cmyk, 0.0, 0.0, 10.0, 10.0));

        let errors = doc
            .validate_pdfa()
            .expect_err("DeviceCMYK under an sRGB output intent");
        assert_eq!(errors.len(), 1, "{errors:?}");
        assert_eq!(
            errors[0].code,
            skia_rs_pdf::PdfAErrorCode::UncalibratedColorSpace
        );
        assert_eq!(errors[0].location.as_deref(), Some("Image: 0"));
        assert!(matches!(doc.to_bytes(), Err(PdfError::Validation(_))));
    }

    // The same JPEG as RGB is fine, and without PDF/A CMYK is written as is.
    let mut doc = PdfDocument::new();
    doc.set_pdfa_conformance(PdfALevel::A2b);
    let rgb = doc.images_mut().add_jpeg(1, 1, jpeg_header(3));
    doc.images_mut().get_mut(rgb).unwrap().interpolate = false;
    add_page(&mut doc, |c| c.draw_image(rgb, 0.0, 0.0, 10.0, 10.0));
    write_checked(&mut doc);

    let mut doc = PdfDocument::new();
    let cmyk = doc.images_mut().add_jpeg(1, 1, jpeg_header(4));
    add_page(&mut doc, |c| c.draw_image(cmyk, 0.0, 0.0, 10.0, 10.0));
    let buf = write_checked(&mut doc);
    assert!(String::from_utf8_lossy(&buf).contains("/ColorSpace /DeviceCMYK"));
}

#[test]
fn pdfa_checks_every_font_even_when_names_collide() {
    // The standard Helvetica (not embedded) and an embedded TrueType font
    // registered under the same name: the embedded one used to overwrite
    // the other in the validation model, so the document passed.
    for standard_first in [true, false] {
        let mut doc = PdfDocument::new();
        doc.set_pdfa_conformance(PdfALevel::A2b);
        let (standard, embedded) = if standard_first {
            let standard = doc.fonts_mut().register_standard(StandardFont::Helvetica);
            let embedded = doc
                .fonts_mut()
                .register_truetype("Helvetica", DEMO_TTF.to_vec());
            (standard, embedded)
        } else {
            let embedded = doc
                .fonts_mut()
                .register_truetype("Helvetica", DEMO_TTF.to_vec());
            let standard = doc.fonts_mut().register_standard(StandardFont::Helvetica);
            (standard, embedded)
        };
        assert_ne!(standard, embedded);
        add_page(&mut doc, |c| {
            c.set_font(standard);
            c.draw_text("x", 0.0, 10.0, 10.0, &Paint::new()).unwrap();
        });

        let errors = doc.validate_pdfa().expect_err("Helvetica is not embedded");
        let unembedded = errors
            .iter()
            .filter(|e| e.code == skia_rs_pdf::PdfAErrorCode::FontNotEmbedded)
            .count();
        assert_eq!(unembedded, 1, "{errors:?}");
        assert!(matches!(doc.to_bytes(), Err(PdfError::Validation(_))));
    }
}

#[test]
fn register_standard_never_returns_a_same_named_truetype_font() {
    let mut doc = PdfDocument::new();
    let embedded = doc
        .fonts_mut()
        .register_truetype("Helvetica", DEMO_TTF.to_vec());
    let standard = doc.fonts_mut().register_standard(StandardFont::Helvetica);
    assert_ne!(standard, embedded);
    let font = doc.fonts_mut().get(standard).unwrap();
    assert_eq!(font.font_type, skia_rs_pdf::PdfFontType::Type1);
    assert!(!font.is_embedded());
    // Idempotent, and `use_standard_font` selects the standard font too.
    assert_eq!(
        doc.fonts_mut().register_standard(StandardFont::Helvetica),
        standard
    );
    let mut selected = None;
    add_page(&mut doc, |c| {
        selected = Some(c.use_standard_font(StandardFont::Helvetica));
    });
    assert_eq!(selected, Some(standard));
    let buf = write_checked(&mut doc);
    let s = String::from_utf8_lossy(&buf);
    assert!(s.contains("/Subtype /Type1\n/BaseFont /Helvetica\n"), "{s}");
}

#[test]
fn codes_without_a_glyph_get_the_notdef_width() {
    // Only U+20AC (WinAnsi code 128) is mapped; every glyph, .notdef
    // included, advances a full em (1000 PDF units).
    let font_data = build_synthetic_ttf_with_char(3, 16, 0x20AC);
    let mut doc = PdfDocument::new();
    let font = doc.fonts_mut().register_truetype("Euro", font_data);
    {
        // Widen the declared range so it has codes with no glyph.
        let f = doc.fonts_mut().get_mut(font).unwrap();
        f.first_char = 126;
        f.last_char = 129;
    }
    add_page(&mut doc, |c| {
        c.set_font(font);
        // 'A' (code 65) is outside FirstChar..LastChar and has no glyph.
        c.draw_text("\u{20AC}A", 0.0, 10.0, 10.0, &Paint::new())
            .unwrap();
    });
    let buf = write_checked(&mut doc);
    let s = String::from_utf8_lossy(&buf);
    // In range: drawn as .notdef, so listed with its width (was 0).
    assert!(s.contains("/Widths [1000 1000 1000 1000 ]"), "{s}");
    // Out of range: covered by /MissingWidth (absent, i.e. 0, before).
    assert!(s.contains("/MissingWidth 1000\n"), "{s}");
}

/// PDF/A forbids text shown with `.notdef`: a character the embedded font
/// has no glyph for must fail validation, naming the character. Outside
/// PDF/A the same document is written as before.
#[test]
fn pdfa_rejects_text_without_a_glyph_in_the_embedded_font() {
    let build = |pdfa: bool, text: &str| {
        let mut doc = PdfDocument::new();
        if pdfa {
            doc.set_pdfa_conformance(PdfALevel::A2b);
        }
        let font = doc.fonts_mut().register_truetype("Demo", DEMO_TTF.to_vec());
        add_page(&mut doc, |c| {
            c.draw_text_with_font(text, 10.0, 20.0, 12.0, font, &Paint::new())
                .unwrap();
        });
        doc
    };

    // The fixture has a glyph for `A` only.
    let mut ok = build(true, "AAA");
    assert_eq!(ok.fonts_mut().get(0).unwrap().missing_chars().count(), 0);
    assert_pdf_structure(&ok.to_bytes().expect("all glyphs present"));

    let mut bad = build(true, "A\u{178}B");
    let missing: Vec<char> = bad.fonts_mut().get(0).unwrap().missing_chars().collect();
    assert_eq!(missing, ['B', '\u{178}']);
    let errors = bad.validate_pdfa().unwrap_err();
    assert!(
        errors
            .iter()
            .any(|e| e.code == PdfAErrorCode::FontMissingGlyph
                && e.message.contains("U+0042")
                && e.message.contains("U+0178")),
        "{errors:?}"
    );
    assert!(matches!(bad.to_bytes(), Err(PdfError::Validation(_))));

    // Not PDF/A: unchanged, the text is written with .notdef widths.
    let mut plain = build(false, "A\u{178}B");
    assert_pdf_structure(&plain.to_bytes().expect("non-PDF/A is unaffected"));
}

/// A `/DCTDecode` image whose bytes are not a JPEG is refused under PDF/A,
/// and by the fallible constructor everywhere.
#[test]
fn pdfa_rejects_dct_image_that_is_not_a_jpeg() {
    assert!(PdfImage::try_from_jpeg(b"not a jpeg".to_vec()).is_err());
    // SOI but no frame header.
    assert!(PdfImage::try_from_jpeg(vec![0xFF, 0xD8, 0xFF, 0xD9]).is_err());
    // A frame header without SOI.
    let mut sof = vec![0xFF, 0xC0, 0, 11, 8, 0, 4, 0, 4, 1, 1, 0x11, 0];
    assert!(PdfImage::try_from_jpeg(sof.clone()).is_err());
    let mut jpeg = vec![0xFF, 0xD8];
    jpeg.append(&mut sof);
    jpeg.extend_from_slice(&[0xFF, 0xD9]);
    let image = PdfImage::try_from_jpeg(jpeg.clone()).expect("SOI + SOF");
    assert_eq!((image.width, image.height), (4, 4));

    let build = |data: Vec<u8>| {
        let mut doc = PdfDocument::new();
        doc.set_pdfa_conformance(PdfALevel::A2b);
        let idx = doc.images_mut().add_jpeg(4, 4, data);
        doc.images_mut().get_mut(idx).unwrap().interpolate = false;
        add_page(&mut doc, |c| c.draw_image(idx, 0.0, 0.0, 10.0, 10.0));
        doc
    };
    assert!(build(jpeg).to_bytes().is_ok());
    let errors = build(b"not a jpeg".to_vec()).validate_pdfa().unwrap_err();
    assert!(
        errors
            .iter()
            .any(|e| e.code == PdfAErrorCode::DisallowedImageCompression
                && e.message.contains("not a JPEG")),
        "{errors:?}"
    );
}

/// Only 8-bit baseline, extended sequential and progressive JPEGs (SOF0,
/// SOF1, SOF2), which `/DCTDecode` readers support and Skia passes
/// through (`SkGetJpegInfo`), are accepted: lossless, hierarchical,
/// arithmetic-coded and 12-bit frames are refused by the fallible
/// constructor and under PDF/A.
#[test]
fn dct_pass_through_accepts_only_8_bit_sof0_to_sof2() {
    let jpeg = |marker: u8, precision: u8| {
        vec![
            0xFF, 0xD8, 0xFF, marker, 0, 11, precision, 0, 4, 0, 4, 1, 1, 0x11, 0, 0xFF, 0xD9,
        ]
    };
    for marker in [0xC0, 0xC1, 0xC2] {
        assert!(
            PdfImage::try_from_jpeg(jpeg(marker, 8)).is_ok(),
            "{marker:#x}"
        );
        assert!(
            PdfImage::try_from_jpeg(jpeg(marker, 12)).is_err(),
            "{marker:#x}"
        );
    }
    // Lossless, hierarchical and arithmetic-coded frames.
    for marker in [0xC3, 0xC5, 0xC6, 0xC7, 0xC9, 0xCA, 0xCB, 0xCD, 0xCE, 0xCF] {
        assert!(
            PdfImage::try_from_jpeg(jpeg(marker, 8)).is_err(),
            "{marker:#x}"
        );
    }

    for data in [jpeg(0xC3, 8), jpeg(0xC9, 8), jpeg(0xC1, 12)] {
        let mut doc = PdfDocument::new();
        doc.set_pdfa_conformance(PdfALevel::A2b);
        let idx = doc.images_mut().add_jpeg(4, 4, data);
        doc.images_mut().get_mut(idx).unwrap().interpolate = false;
        add_page(&mut doc, |c| c.draw_image(idx, 0.0, 0.0, 10.0, 10.0));
        let errors = doc.validate_pdfa().unwrap_err();
        assert!(
            errors
                .iter()
                .any(|e| e.code == PdfAErrorCode::DisallowedImageCompression),
            "{errors:?}"
        );
    }
}

/// Out-of-range resource indices are ignored instead of panicking, and
/// leave nothing behind in the page.
#[test]
fn out_of_range_font_and_image_indices_are_ignored() {
    let mut doc = PdfDocument::new();
    let mut canvas = doc.begin_page(100.0, 100.0);
    canvas.set_font(7);
    canvas.draw_image(9, 0.0, 0.0, 10.0, 10.0);
    // No font was selected by the bad index.
    assert!(
        canvas
            .draw_text("x", 0.0, 0.0, 10.0, &Paint::new())
            .is_err()
    );
    let helvetica = canvas.use_standard_font(StandardFont::Helvetica);
    canvas.set_font(usize::MAX);
    // The valid selection survives a later bad one.
    canvas
        .draw_text("x", 0.0, 0.0, 10.0, &Paint::new())
        .unwrap();
    let page = canvas.finish();
    assert_eq!(page.used_fonts, vec![helvetica]);
    assert_eq!(page.used_images, Vec::<usize>::new());
    let content = String::from_utf8_lossy(&page.content).to_string();
    assert!(!content.contains("Do"), "{content}");
    doc.end_page(page);
    assert_pdf_structure(&doc.to_bytes().unwrap());
}

/// Stroke cap, join and miter limit reach the content stream (`J`, `j`,
/// `M`), once per change, and never for fills.
#[test]
fn stroke_cap_join_and_miter_are_emitted() {
    use skia_rs_paint::{StrokeCap, StrokeJoin, Style};
    let mut doc = PdfDocument::new();
    let mut canvas = doc.begin_page(100.0, 100.0);
    let rect = Rect::from_xywh(10.0, 10.0, 20.0, 20.0);

    canvas.draw_rect(&rect, &Paint::new());
    let mut stroke = Paint::new();
    stroke.set_style(Style::Stroke);
    stroke.set_stroke_width(3.0);
    stroke.set_stroke_cap(StrokeCap::Round);
    stroke.set_stroke_join(StrokeJoin::Bevel);
    stroke.set_stroke_miter(7.5);
    canvas.draw_rect(&rect, &stroke);
    canvas.draw_rect(&rect, &stroke);
    canvas.save();
    stroke.set_stroke_cap(StrokeCap::Square);
    stroke.set_stroke_join(StrokeJoin::Round);
    canvas.draw_line(Point::new(0.0, 0.0), Point::new(5.0, 5.0), &stroke);
    canvas.restore();
    // `Q` restored round caps / bevel joins, so they are not re-emitted,
    stroke.set_stroke_cap(StrokeCap::Round);
    stroke.set_stroke_join(StrokeJoin::Bevel);
    canvas.draw_rect(&rect, &stroke);
    // and the PDF defaults are written when a paint goes back to them.
    stroke.set_stroke_cap(StrokeCap::Butt);
    stroke.set_stroke_join(StrokeJoin::Miter);
    stroke.set_stroke_miter(f32::NAN);
    canvas.draw_rect(&rect, &stroke);

    let page = canvas.finish();
    let content = String::from_utf8_lossy(&page.content).to_string();
    let ops: Vec<&str> = content
        .lines()
        .filter(|l| l.ends_with(" J") || l.ends_with(" j") || l.ends_with(" M"))
        .collect();
    assert_eq!(
        ops,
        ["1 J", "2 j", "7.5 M", "2 J", "1 j", "0 J", "0 j"],
        "{content}"
    );
    // The fill came first and carries no stroke state.
    let first_fill = content.find("f\n").unwrap();
    assert!(!content[..first_fill].contains(" J"));
    doc.end_page(page);
    assert_pdf_structure(&doc.to_bytes().unwrap());
}
