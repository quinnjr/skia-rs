//! Regression tests for hostile fonts that got past the per-glyph
//! budgets: each test rebuilds one reported font byte by byte, asserts
//! the defined safe behaviour and a generous wall-clock bound.
//!
//! The findings share three root causes, which is how the tests are
//! grouped: the checks and the parser disagreeing about which bytes are
//! which table ([`crate::sfnt`]), the font being re-parsed (or a table
//! re-scanned) for every glyph or character ([`crate::admission`], the
//! per-typeface caches), and budgets that bound one glyph but not a
//! whole call or what shaping does ([`crate::GlyphWorkBudget`],
//! [`crate::layout_budget`]).

// The shaper tests are left out without the `shaping` feature; so are
// the helpers and imports only they use.
#![cfg_attr(not(feature = "shaping"), allow(unused_imports, dead_code))]

use crate::admission::{
    AdmissionStats, MAX_CMAP_ENCODING_RECORDS, MAX_SBIX_STRIKES, SvgIndex, measure,
};
use crate::cff_budget::{MAX_CFF_PARSE_DICT_BYTES, cff_parse_dict_bytes};
use crate::glyph_budget::{
    ColrBudget, MAX_COLR_V0_LAYERS, MAX_GLYPH_OUTLINE_WORK, MAX_SIMPLE_GLYPH_POINTS,
};
use crate::layout_budget::{
    LayoutBudget, LayoutRefusal, MAX_CURSIVE_CHUNK_GLYPHS, MAX_SHAPE_UNIT_WORK,
};
#[cfg(feature = "shaping")]
use crate::layout_budget::{MAX_LAYOUT_CONSTRUCT_WORK, MAX_LAYOUT_SUBTABLES};
use crate::sfnt::{MAX_TABLE_RECORDS, TableDirectory, resolve_table};
use crate::test_fonts::time_bound;
use crate::test_fonts::{
    ColrSpec, GvarGlyph, PaintSpec, TuplePoints, TupleSpec, aliased_lookup, build_sfnt,
    build_sfnt_unsorted, cff_font_of, cff1_long_private_table, cff2_aliased_private_table,
    cmap_table, composite_bomb_glyphs, coverage, cpal, fvar_table, glyf_and_loca_of, gvar_table,
    hvar_table, layout_table, many_point_glyph, mapped_font, patch_table_record, single_subst,
    spec_colr_table, triangle, truetype_tables, zigzag_glyph,
};
use crate::{
    Font, GlyphWorkBudget, MAX_TEXT_CALL_WORK, OUTLINE_SEGMENT_WORK, ParagraphLayout, Script,
    ShapeBudget, Shaper, TextBlob, TextDirection, Typeface,
};
use skia_rs_core::{Point, Rect};
use std::sync::Arc;
use std::time::Instant;

// Wall-clock bounds go through `time_bound`: the reported hostile times
// were seconds to minutes, the slowest of these tests takes about 0.3 s
// in this profile on an idle development machine.

fn font_of(data: Vec<u8>) -> Font {
    Font::new(
        Arc::new(Typeface::from_data(data).expect("font is accepted")),
        1000.0,
    )
}

fn push_u16(out: &mut Vec<u8>, v: u16) {
    out.extend_from_slice(&v.to_be_bytes());
}

fn push_u32(out: &mut Vec<u8>, v: u32) {
    out.extend_from_slice(&v.to_be_bytes());
}

/// Deterministic pseudo-random numbers.
struct Lcg(u64);

impl Lcg {
    fn next(&mut self, bound: usize) -> usize {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        usize::try_from((self.0 >> 33) % (bound as u64)).unwrap()
    }
}

// =============================================================================
// Root cause A: one table resolver (H1)
// =============================================================================

/// The reported font: composite fan-out 16, 7 levels, in a table
/// directory that is not sorted by tag.
fn unsorted_bomb_font() -> Vec<u8> {
    let glyphs = composite_bomb_glyphs(7, 16);
    let num_glyphs = u16::try_from(glyphs.len()).unwrap();
    let (glyf, loca) = glyf_and_loca_of(&glyphs);
    let mut tables = truetype_tables(glyf, loca, num_glyphs);
    tables.push((b"cmap", cmap_table(&[(0x41, 1)])));
    build_sfnt_unsorted(&tables)
}

#[test]
fn h1_unsorted_directory_does_not_hide_the_glyf_bomb() {
    let data = unsorted_bomb_font();
    assert!(data.len() < 1400, "{} bytes", data.len());

    // The parser walks the directory linearly and finds every table; a
    // binary search by tag over the same (unsorted) directory finds
    // nothing — which is what the budgets used to be computed from.
    let face = ttf_parser::Face::parse(&data, 0).expect("the parser accepts the font");
    assert!(face.tables().glyf.is_some());
    assert!(
        face.raw_face()
            .table(ttf_parser::Tag::from_bytes(b"glyf"))
            .is_none(),
        "the directory is supposed to defeat a binary search"
    );
    assert!(resolve_table(&data, 0, b"glyf").is_some());

    let started = Instant::now();
    let font = font_of(data);
    let typeface = font.typeface_ref();
    assert!(!typeface.is_glyph_outline_bounded(1), "16^7 leaves");
    assert!(typeface.is_glyph_outline_bounded(0));
    assert!(typeface.has_unbounded_glyph_outlines());
    assert_eq!(font.glyph_bounds(1), Rect::EMPTY);
    assert!(font.glyph_path(1).is_none());
    assert_eq!(font.get_bounds("A")[0].width(), 0.0);
    assert!(font.text_path("AAAA").is_empty());
    assert!(Shaper::new().shape_auto("A", &font).is_none());
    assert!(started.elapsed() < time_bound(3), "the bomb was expanded");
}

#[test]
fn h1_duplicate_table_records_are_rejected_at_load() {
    // A sorted directory whose `glyf` slot holds a benign twin, plus a
    // trailing out-of-order duplicate `glyf` holding the bomb: the parser
    // uses the last record, a binary search finds the first.
    let bomb = composite_bomb_glyphs(7, 16);
    let num_glyphs = u16::try_from(bomb.len()).unwrap();
    let (bomb_glyf, loca) = glyf_and_loca_of(&bomb);
    let benign = vec![0u8; bomb_glyf.len()];
    let mut tables: Vec<(&[u8; 4], Vec<u8>)> = truetype_tables(benign, loca, num_glyphs);
    tables.sort_by_key(|(tag, _)| **tag);
    tables.push((b"glyf", bomb_glyf.clone()));
    let data = build_sfnt_unsorted(&tables);

    let face = ttf_parser::Face::parse(&data, 0).expect("the parser accepts the font");
    let binary_search = face
        .raw_face()
        .table(ttf_parser::Tag::from_bytes(b"glyf"))
        .expect("the sorted slot is found");
    assert!(binary_search.iter().all(|&b| b == 0), "the benign twin");
    // The resolver sees what the parser sees: the last record.
    assert_eq!(resolve_table(&data, 0, b"glyf"), Some(bomb_glyf.as_slice()));

    let directory = TableDirectory::parse(&data, 0).unwrap();
    assert!(!directory.validate());
    assert!(Typeface::from_data(data).is_none());
}

#[test]
fn h1_unsorted_directory_does_not_hide_hvar_or_colr() {
    // HVAR: 65535 regions per delta, in an unsorted directory.
    let glyphs = vec![triangle(); 2];
    let (glyf, loca) = glyf_and_loca_of(&glyphs);
    let mut tables = truetype_tables(glyf, loca, 2);
    tables.push((b"fvar", fvar_table(1)));
    tables.push((b"HVAR", hvar_table(u16::MAX)));
    tables.push((b"cmap", cmap_table(&[(0x41, 1)])));
    let data = build_sfnt_unsorted(&tables);
    let face = ttf_parser::Face::parse(&data, 0).unwrap();
    assert!(face.tables().hvar.is_some() && face.is_variable());
    assert!(
        face.raw_face()
            .table(ttf_parser::Tag::from_bytes(b"HVAR"))
            .is_none()
    );
    let font = font_of(data);
    assert!(font.typeface_ref().has_costly_metric_variations());
    assert_eq!(font.glyph_advance(1), 500.0, "the unvaried hmtx advance");

    // COLR v1: PaintColrLayers fan-out 255, four levels.
    let (colr, _) = colr_layers_bomb(4);
    let glyphs = vec![triangle(); 3];
    let (glyf, loca) = glyf_and_loca_of(&glyphs);
    let mut tables = truetype_tables(glyf, loca, 3);
    tables.push((b"CPAL", cpal()));
    tables.push((b"COLR", colr));
    tables.push((b"cmap", cmap_table(&[(0x41, 2)])));
    let data = build_sfnt_unsorted(&tables);
    let face = ttf_parser::Face::parse(&data, 0).unwrap();
    assert!(face.is_color_glyph(ttf_parser::GlyphId(2)));
    assert!(
        face.raw_face()
            .table(ttf_parser::Tag::from_bytes(b"COLR"))
            .is_none()
    );
    let started = Instant::now();
    let font = font_of(data);
    assert!(!font.typeface_ref().is_color_glyph_bounded(2));
    assert!(font.glyph_color_layers(2, 0, 0xFF00_0000).is_none());
    assert!(started.elapsed() < time_bound(3));
}

#[test]
fn abusive_table_directories_are_rejected() {
    let glyphs = vec![triangle(); 2];
    let (glyf, loca) = glyf_and_loca_of(&glyphs);
    let base = || truetype_tables(glyf.clone(), loca.clone(), 2);
    let accepted = |data: &[u8]| Typeface::from_data(data.to_vec()).is_some();

    assert!(accepted(&build_sfnt_unsorted(&base())));

    // More records than any real font has (the reported font had 65000
    // extra records, each of which every parse walked).
    let mut many = base();
    for i in 0..=MAX_TABLE_RECORDS {
        let digit = |shift: usize| b"0123456789abcdef"[(i >> shift) & 15];
        let tag: &'static [u8; 4] = Box::leak(Box::new([b'z', digit(8), digit(4), digit(0)]));
        many.push((tag, vec![0; 4]));
    }
    let data = build_sfnt_unsorted(&many);
    assert!(ttf_parser::Face::parse(&data, 0).is_ok());
    assert!(!accepted(&data), "too many table records");
    let exactly: Vec<_> = many[..MAX_TABLE_RECORDS].to_vec();
    assert!(accepted(&build_sfnt_unsorted(&exactly)));

    // A table running past the end of the data.
    let mut data = build_sfnt_unsorted(&base());
    let len = u32::try_from(data.len()).unwrap();
    patch_table_record(&mut data, 3, len - 4, 64);
    assert!(!accepted(&data), "table past the end of the data");

    // A table overlapping the directory itself.
    let mut data = build_sfnt_unsorted(&base());
    patch_table_record(&mut data, 3, 8, 64);
    assert!(!accepted(&data), "table inside the directory");

    // A zero-length table is fine wherever it claims to be.
    let mut tables = base();
    tables.push((b"zero", Vec::new()));
    let mut data = build_sfnt_unsorted(&tables);
    patch_table_record(&mut data, 6, u32::MAX, 0);
    assert!(accepted(&data));
}

/// One table of the differential corpus: its tag and a function that
/// builds a variant carrying `marker` where the parser will report it.
type Variant = (&'static [u8; 4], fn(u16) -> Vec<u8>);

fn head_variant(marker: u16) -> Vec<u8> {
    let mut t = vec![0u8; 54];
    t[0..4].copy_from_slice(&0x0001_0000u32.to_be_bytes());
    t[12..16].copy_from_slice(&0x5F0F_3CF5u32.to_be_bytes());
    t[18..20].copy_from_slice(&(100 + marker).to_be_bytes()); // unitsPerEm
    t[50..52].copy_from_slice(&1i16.to_be_bytes());
    t
}

fn hhea_variant(marker: u16) -> Vec<u8> {
    let mut t = vec![0u8; 36];
    t[0..4].copy_from_slice(&0x0001_0000u32.to_be_bytes());
    t[4..6].copy_from_slice(&marker.to_be_bytes()); // ascender
    t[34..36].copy_from_slice(&1u16.to_be_bytes()); // numberOfHMetrics
    t
}

fn maxp_variant(marker: u16) -> Vec<u8> {
    let mut t = vec![0u8; 32];
    t[0..4].copy_from_slice(&0x0001_0000u32.to_be_bytes());
    t[4..6].copy_from_slice(&(2 + marker).to_be_bytes()); // numGlyphs
    t
}

fn hmtx_variant(marker: u16) -> Vec<u8> {
    let mut t = Vec::new();
    push_u16(&mut t, marker); // advance of every glyph
    push_u16(&mut t, 0);
    t
}

fn os2_variant(marker: u16) -> Vec<u8> {
    let mut t = vec![0u8; 78];
    t[4..6].copy_from_slice(&(1 + marker % 999).to_be_bytes()); // usWeightClass
    t
}

fn cmap_variant(marker: u16) -> Vec<u8> {
    cmap_table(&[(0x41, marker)])
}

fn loca_variant(_: u16) -> Vec<u8> {
    // Two glyphs: glyph 0 empty, glyph 1 the 10 header bytes at 0..12.
    let mut t = Vec::new();
    for offset in [0u32, 0, 12] {
        push_u32(&mut t, offset);
    }
    t
}

fn glyf_variant(marker: u16) -> Vec<u8> {
    // One simple glyph whose header carries the marker as xMax.
    let mut t = Vec::new();
    push_u16(&mut t, 1); // numberOfContours
    for v in [0u16, 0, marker, 7] {
        push_u16(&mut t, v);
    }
    push_u16(&mut t, 0); // endPtsOfContours[0]: one point
    t
}

const VARIANTS: [Variant; 8] = [
    (b"head", head_variant),
    (b"hhea", hhea_variant),
    (b"maxp", maxp_variant),
    (b"hmtx", hmtx_variant),
    (b"OS/2", os2_variant),
    (b"cmap", cmap_variant),
    (b"loca", loca_variant),
    (b"glyf", glyf_variant),
];

/// What a parsed face reports for the fields the variants carry.
fn observed(face: &ttf_parser::Face<'_>) -> Vec<Option<u32>> {
    let gid = ttf_parser::GlyphId(1);
    vec![
        Some(u32::from(face.units_per_em())),
        Some(u32::from(face.ascender().cast_unsigned())),
        Some(u32::from(face.number_of_glyphs())),
        face.tables()
            .hmtx
            .and_then(|hmtx| hmtx.advance(ttf_parser::GlyphId(0)))
            .map(u32::from),
        face.tables()
            .os2
            .map(|os2| u32::from(os2.weight().to_number())),
        face.glyph_index('A').map(|g| u32::from(g.0)),
        face.tables()
            .glyf
            .and_then(|glyf| glyf.bbox(gid))
            .map(|bbox| u32::from(bbox.x_max.cast_unsigned())),
    ]
}

/// The same fields decoded from the bytes the resolver returns.
fn resolved(directory: &TableDirectory<'_>) -> Vec<Option<u32>> {
    let field = |tag: &[u8; 4], at: usize| {
        directory
            .table(tag)
            .and_then(|t| t.get(at..at + 2))
            .map(|b| u32::from(u16::from_be_bytes([b[0], b[1]])))
    };
    vec![
        field(b"head", 18),
        field(b"hhea", 4),
        field(b"maxp", 4),
        field(b"hmtx", 0),
        field(b"OS/2", 4),
        // Format 12 `cmap` from `cmap_table`: the glyph id of the only
        // group is the last 32-bit field.
        directory
            .table(b"cmap")
            .and_then(|t| t.get(t.len().checked_sub(2)?..))
            .map(|b| u32::from(u16::from_be_bytes([b[0], b[1]])))
            .filter(|&glyph| glyph != 0),
        directory
            .table(b"loca")
            .and_then(|_| directory.table(b"glyf"))
            .and_then(|t| t.get(6..8))
            .map(|b| u32::from(u16::from_be_bytes([b[0], b[1]]))),
    ]
}

#[test]
fn resolver_agrees_with_the_parser_for_shuffled_and_duplicated_directories() {
    let mut rng = Lcg(0x5EED);
    let mut parsed = 0;
    let mut with_duplicates = 0;
    let mut with_broken_records = 0;
    for round in 0..600 {
        // Every table one to three times, each copy with its own marker,
        // in random order; sometimes a table is left out.
        let mut tables: Vec<(&[u8; 4], Vec<u8>)> = Vec::new();
        let mut duplicated = false;
        for (index, (tag, build)) in VARIANTS.iter().enumerate() {
            let optional = index >= 3;
            let copies = if optional && rng.next(8) == 0 {
                0
            } else {
                1 + rng.next(3)
            };
            duplicated |= copies > 1;
            for _ in 0..copies {
                let marker = u16::try_from(1 + rng.next(900)).unwrap();
                tables.push((tag, build(marker)));
            }
        }
        for i in (1..tables.len()).rev() {
            tables.swap(i, rng.next(i + 1));
        }
        let mut data = build_sfnt_unsorted(&tables);
        // Sometimes break one record: point it past the data, or give it
        // a length that reaches past the end.
        let broken = rng.next(4) == 0;
        if broken {
            let record = rng.next(tables.len());
            let len = u32::try_from(data.len()).unwrap();
            if rng.next(2) == 0 {
                patch_table_record(&mut data, record, len + 16, 4);
            } else {
                patch_table_record(&mut data, record, len - 2, 40);
            }
        }

        let directory = TableDirectory::parse(&data, 0).expect("directory is complete");
        assert_eq!(directory.len(), tables.len());
        let from_resolver = ttf_parser::Face::from_raw_tables(directory.raw_tables());
        let from_parser = ttf_parser::Face::parse(&data, 0);
        assert_eq!(
            from_parser.is_ok(),
            from_resolver.is_ok(),
            "round {round}: the parser and the resolver disagree about the font"
        );
        let (Ok(from_parser), Ok(from_resolver)) = (from_parser, from_resolver) else {
            continue;
        };
        parsed += 1;
        with_duplicates += usize::from(duplicated);
        with_broken_records += usize::from(broken);

        // What the parser reports is what the resolver's bytes say.
        let expected = resolved(&directory);
        let got = observed(&from_parser);
        assert_eq!(got, observed(&from_resolver), "round {round}");
        for (i, (got, expected)) in got.iter().zip(&expected).enumerate() {
            assert_eq!(got, expected, "round {round}, field {i}");
        }

        // A directory with duplicates never becomes a typeface; without
        // them (and without broken records) the typeface agrees too.
        let typeface = Typeface::from_data(data.clone());
        if duplicated || broken {
            assert!(typeface.is_none() || !duplicated, "round {round}");
        } else {
            let typeface = typeface.expect("a clean shuffled directory is accepted");
            assert_eq!(Some(u32::from(typeface.units_per_em())), expected[0]);
            assert_eq!(
                Some(u32::from(typeface.char_to_glyph('A'))).filter(|&g| g != 0),
                expected[5]
            );
        }
    }
    assert!(parsed > 400, "{parsed} fonts parsed");
    assert!(with_duplicates > 100 && with_broken_records > 50);
}

// =============================================================================
// Root cause B: parse once, admission control (H3 construction, H4-H7)
// =============================================================================

#[test]
fn typefaces_stay_shareable_across_threads() {
    fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<Typeface>();
    assert_send_sync::<Font>();

    // The caches behind a shared typeface are filled from any thread.
    let typeface = Arc::new(Typeface::from_data(sparse_gvar_font(4)).unwrap());
    let widths: Vec<f32> = std::thread::scope(|scope| {
        #[allow(
            clippy::needless_collect,
            reason = "every thread is started before the first is joined"
        )]
        let handles: Vec<_> = (0..8)
            .map(|_| {
                let font = Font::new(Arc::clone(&typeface), 1000.0);
                scope.spawn(move || {
                    let path = font.text_path("ABCD");
                    assert!(!path.is_empty());
                    assert!(Shaper::new().shape_auto("AB", &font).is_some());
                    font.measure_text("ABCD")
                })
            })
            .collect();
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });
    assert!(widths.iter().all(|&w| (w - widths[0]).abs() < f32::EPSILON));
}

#[cfg(feature = "shaping")]
#[test]
fn the_face_is_parsed_once_and_shared() {
    use crate::typeface::counters::{FACE_PARSES, SHAPING_FACES};
    let data = mapped_font(4, &[(0x41, 1), (0x42, 2)], Vec::new());
    let parses = FACE_PARSES.get();
    let shaping_faces = SHAPING_FACES.get();
    let typeface = Typeface::from_data(data).unwrap();
    let first: *const ttf_parser::Face<'_> = typeface.face().unwrap();
    let again: *const ttf_parser::Face<'_> = typeface.face().unwrap();
    assert!(std::ptr::eq(first, again));
    // A clone shares the parsed face (and every cache) with the original.
    let clone = typeface.clone();
    assert!(std::ptr::eq(first, clone.face().unwrap()));

    let font = Font::new(Arc::new(typeface), 1000.0);
    let shaper = Shaper::new();
    assert!(shaper.shape_auto("AB", &font).is_some());
    let shaping: *const rustybuzz::Face<'_> = font.typeface_ref().shaping_face().unwrap();
    assert!(shaper.shape_auto("BA", &font).is_some());
    assert!(std::ptr::eq(
        shaping,
        font.typeface_ref().shaping_face().unwrap()
    ));

    // Per-character and per-glyph calls on a long text stay cheap.
    let text = "AB".repeat(100_000);
    let started = Instant::now();
    let width = font.measure_text(&text);
    assert!((width / (200_000.0 * 500.0) - 1.0).abs() < 0.01, "{width}");
    assert_eq!(font.text_to_glyphs(&text).len(), 200_000);
    assert!(started.elapsed() < time_bound(3));
    // All of that parsed the font once and built one shaping face.
    assert_eq!(FACE_PARSES.get() - parses, 1);
    assert_eq!(SHAPING_FACES.get() - shaping_faces, 1);
}

/// `GSUB` with `lookups` lookup offsets aliasing one single-substitution
/// lookup with `subtables` subtable offsets aliasing one subtable whose
/// coverage lists `glyphs` glyphs.
fn aliased_gsub(
    lookups: usize,
    subtables: usize,
    glyphs: u16,
    feature: Option<&[u8; 4]>,
) -> Vec<u8> {
    let covered: Vec<u16> = (0..glyphs).collect();
    let lookup = aliased_lookup(1, subtables, &single_subst(&covered));
    layout_table(lookups, &lookup, feature)
}

fn h3_font(lookups: usize, subtables: usize, glyphs: u16) -> Vec<u8> {
    let gsub = aliased_gsub(lookups, subtables, glyphs, None);
    mapped_font(2, &[(0x41, 1)], vec![(b"GSUB", gsub)])
}

#[cfg(feature = "shaping")]
#[test]
fn h3_aliased_lookups_are_refused_before_the_shaping_face_is_built() {
    // (lookups, subtables, coverage glyphs): 51 million and 100 000
    // materialised subtables; the second also six billion digest entries.
    for (lookups, subtables, glyphs) in [(1600usize, 32_000usize, 1u16), (100, 1000, 60_000)] {
        let data = h3_font(lookups, subtables, glyphs);
        assert!(data.len() < 200_000, "{} bytes", data.len());

        let started = Instant::now();
        let font = font_of(data);
        let typeface = font.typeface_ref();
        let layout = typeface.layout_budget();
        assert!(!layout.is_shapeable(), "{lookups} x {subtables}");
        assert!(
            matches!(
                layout.refusal(),
                Some(
                    LayoutRefusal::WalkBudget
                        | LayoutRefusal::Subtables
                        | LayoutRefusal::ConstructWork
                )
            ),
            "{:?}",
            layout.refusal()
        );
        // No shaping face — nothing was materialised — and the shaper
        // refuses the font; callers fall back to cmap-only layout.
        assert!(typeface.shaping_face().is_none());
        assert!(Shaper::new().shape_auto("AAAA", &font).is_none());
        assert_eq!(font.measure_text("AAAA"), 2000.0);
        assert!(started.elapsed() < time_bound(3), "{lookups} x {subtables}");
    }

    // Just inside the caps the font shapes.
    let subtables = usize::try_from(MAX_LAYOUT_SUBTABLES).unwrap() / 64;
    let gsub = aliased_gsub(64, subtables, 1, None);
    let font = font_of(mapped_font(2, &[(0x41, 1)], vec![(b"GSUB", gsub)]));
    let layout = font.typeface_ref().layout_budget();
    assert!(layout.is_shapeable(), "{:?}", layout.refusal());
    assert_eq!(layout.stats().subtables, MAX_LAYOUT_SUBTABLES);
    assert!(layout.stats().construct_work <= MAX_LAYOUT_CONSTRUCT_WORK);
    assert!(Shaper::new().shape_auto("AAAA", &font).is_some());
}

#[test]
fn h4_cff2_fdarray_private_dict_rescan_is_rejected_before_parsing() {
    let table = cff2_aliased_private_table(16_000, 320_000);
    assert!(table.len() < 600_000, "{} bytes", table.len());
    let started = Instant::now();
    // Measured without running the parser, and without scanning more
    // than the limit.
    assert!(cff_parse_dict_bytes(&table, true) > MAX_CFF_PARSE_DICT_BYTES);
    assert!(Typeface::from_data(cff_font_of(*b"CFF2", table, 1)).is_none());
    assert!(
        started.elapsed() < time_bound(3),
        "the Private DICT was rescanned"
    );

    // A handful of Font DICTs sharing a small Private DICT is fine.
    let table = cff2_aliased_private_table(8, 64);
    let scanned = cff_parse_dict_bytes(&table, true);
    assert!(
        (8 * 64..MAX_CFF_PARSE_DICT_BYTES).contains(&scanned),
        "{scanned}"
    );
    assert!(Typeface::from_data(cff_font_of(*b"CFF2", table, 1)).is_some());
}

#[test]
fn h5_oversized_dicts_and_directories_are_rejected_not_reparsed() {
    // A `CFF ` Top DICT naming two megabytes of Private DICT: every
    // parse scanned it, and the font used to be parsed per glyph.
    let table = cff1_long_private_table(2 << 20);
    assert!(cff_parse_dict_bytes(&table, false) > MAX_CFF_PARSE_DICT_BYTES);
    let data = cff_font_of(*b"CFF ", table, 5);
    assert!(ttf_parser::Face::parse(&data, 0).is_ok());
    assert!(Typeface::from_data(data).is_none());

    // The ordinary table is far below the limit.
    let scanned = cff_parse_dict_bytes(&crate::test_fonts::cff1_table(), false);
    assert!((1..256).contains(&scanned), "{scanned}");
    assert!(Typeface::from_data(crate::test_fonts::cff1_font()).is_some());
}

/// A font whose `cmap` has `records` encoding records all pointing at
/// one format 12 subtable that maps only U+10FFFF.
fn h6_font(records: u16) -> Vec<u8> {
    let mut cmap = Vec::new();
    push_u16(&mut cmap, 0);
    push_u16(&mut cmap, records);
    let subtable = 4 + 8 * u32::from(records);
    for _ in 0..records {
        push_u16(&mut cmap, 3); // Windows
        push_u16(&mut cmap, 10); // UCS-4
        push_u32(&mut cmap, subtable);
    }
    cmap.extend_from_slice(&cmap_table(&[(0x10_FFFF, 1)])[12..]);
    let glyphs = vec![triangle(); 2];
    let (glyf, loca) = glyf_and_loca_of(&glyphs);
    let mut tables = truetype_tables(glyf, loca, 2);
    tables.push((b"cmap", cmap));
    build_sfnt(&tables)
}

#[test]
fn h6_cmap_encoding_record_flood_is_rejected() {
    // 65535 encoding records: every character lookup walked all of them.
    let font_with = h6_font;

    let data = font_with(u16::MAX);
    assert!(data.len() > 500_000);
    let face = ttf_parser::Face::parse(&data, 0).unwrap();
    assert_eq!(face.glyph_index('\u{10FFFF}').map(|g| g.0), Some(1));
    let started = Instant::now();
    assert!(Typeface::from_data(data).is_none());
    assert!(started.elapsed() < time_bound(3));

    // At the cap the font loads; the repeated records collapse into one
    // lookup and unmapped characters cost one search each.
    let cap = u16::try_from(MAX_CMAP_ENCODING_RECORDS).unwrap();
    assert!(Typeface::from_data(font_with(cap + 1)).is_none());
    let typeface = Typeface::from_data(font_with(cap)).expect("at the cap");
    assert_eq!(typeface.char_to_glyph('\u{10FFFF}'), 1);
    assert_eq!(typeface.lookup_glyph('A'), None);
    let started = Instant::now();
    let text = "A".repeat(200_000);
    assert!(typeface.chars_to_glyphs(&text).iter().all(|&g| g == 0));
    assert!(started.elapsed() < time_bound(3));
}

#[test]
fn cmap_format13_is_searched_in_logarithmic_time_with_identical_results() {
    // Format 13 (many-to-one ranges): the parser scans the groups
    // linearly per character. Sorted groups are binary-searched here.
    let groups: Vec<(u32, u32, u32)> = (0..2000u32)
        .map(|i| (0x1000 + i * 16, 0x1000 + i * 16 + 9, 1 + i % 3))
        .collect();
    let subtable = |groups: &[(u32, u32, u32)]| {
        let mut t = Vec::new();
        push_u16(&mut t, 0);
        push_u16(&mut t, 1);
        push_u16(&mut t, 0); // Unicode platform
        push_u16(&mut t, 4);
        push_u32(&mut t, 12);
        push_u16(&mut t, 13);
        push_u16(&mut t, 0);
        push_u32(&mut t, 16 + 12 * u32::try_from(groups.len()).unwrap());
        push_u32(&mut t, 0);
        push_u32(&mut t, u32::try_from(groups.len()).unwrap());
        for &(start, end, glyph) in groups {
            push_u32(&mut t, start);
            push_u32(&mut t, end);
            push_u32(&mut t, glyph);
        }
        t
    };
    let font_with = |cmap: Vec<u8>| {
        let glyphs = vec![triangle(); 4];
        let (glyf, loca) = glyf_and_loca_of(&glyphs);
        let mut tables = truetype_tables(glyf, loca, 4);
        tables.push((b"cmap", cmap));
        build_sfnt(&tables)
    };
    let check = |data: Vec<u8>| {
        let face = ttf_parser::Face::parse(&data, 0).unwrap();
        let typeface = Typeface::from_data(data.clone()).expect("within the group cap");
        let mut most_probes = 0;
        for code in (0x0FF0u32..0x1200)
            .chain(0x1_0000..0x1_0040)
            .chain([0x1000 + 1999 * 16 + 9, 0x1000 + 1999 * 16 + 10])
        {
            let c = char::from_u32(code).unwrap();
            let (glyph, probes) = typeface.lookup_glyph_counted(c);
            assert_eq!(glyph, face.glyph_index(c).map(|g| g.0), "U+{code:04X}");
            most_probes = most_probes.max(probes);
        }
        // 2000 groups: a bisection looks at eleven, a scan at up to all.
        assert!(
            (1..=11).contains(&most_probes),
            "{most_probes} groups looked at"
        );
    };
    check(font_with(subtable(&groups)));
    // So does a glyph id that does not fit 16 bits.
    let mut wide = groups.clone();
    wide[2].2 = 0x1_0000;
    check(font_with(subtable(&wide)));

    // Unsorted or overlapping groups can only be scanned (7.4 s for
    // 100 000 characters and 32 subtables of 4096 groups): such a font is
    // not admitted.
    let mut swapped = groups.clone();
    swapped.swap(1, 2);
    let mut overlapping = groups;
    overlapping.push((0x1000, 0x1100, 3));
    // Nor is one with more groups than any real font has.
    let many: Vec<(u32, u32, u32)> = (0..=crate::admission::MAX_CMAP_FORMAT13_GROUPS)
        .map(|i| (0x1000 + i * 16, 0x1000 + i * 16 + 9, 1))
        .collect();
    for odd in [swapped, overlapping, many] {
        let data = font_with(subtable(&odd));
        assert!(ttf_parser::Face::parse(&data, 0).is_ok());
        let started = Instant::now();
        assert!(Typeface::from_data(data).is_none());
        assert!(started.elapsed() < time_bound(1));
    }
}

fn h7_font(extra: Vec<(&'static [u8; 4], Vec<u8>)>) -> Vec<u8> {
    mapped_font(4, &[(0x41, 1)], extra)
}

/// `sbix` with 500 000 strike offsets aliasing one strike.
fn h7_sbix_table() -> Vec<u8> {
    let mut sbix = Vec::new();
    push_u16(&mut sbix, 1);
    push_u16(&mut sbix, 0);
    let strikes = 500_000u32;
    push_u32(&mut sbix, strikes);
    for _ in 0..strikes {
        push_u32(&mut sbix, 8 + 4 * strikes);
    }
    push_u16(&mut sbix, 16); // ppem
    push_u16(&mut sbix, 72); // ppi
    sbix.extend(std::iter::repeat_n(0u8, 4 * 6)); // glyph data offsets
    sbix
}

/// `CBLC` with one size of 250 000 index-subtable records.
fn h7_cblc_table() -> Vec<u8> {
    let mut cblc = Vec::new();
    push_u32(&mut cblc, 0x0003_0000);
    push_u32(&mut cblc, 1); // numSizes
    let records = 250_000u32;
    let mut size = vec![0u8; 48];
    size[0..4].copy_from_slice(&56u32.to_be_bytes()); // indexSubTableArrayOffset
    size[8..12].copy_from_slice(&records.to_be_bytes());
    size[42..44].copy_from_slice(&u16::MAX.to_be_bytes()); // endGlyphIndex
    size[44] = 16; // ppemX
    cblc.extend(size);
    cblc.extend(std::iter::repeat_n(
        0xFFu8,
        8 * usize::try_from(records).unwrap(),
    ));
    cblc
}

/// `SVG ` with `count` document records of which only the last covers
/// glyph 1 (the others cover glyph 3 with a five-byte document).
fn h7_svg_table(count: u16) -> Vec<u8> {
    let mut svg = Vec::new();
    push_u16(&mut svg, 0);
    push_u32(&mut svg, 10);
    push_u32(&mut svg, 0);
    let doc_offset = 2 + 12 * u32::from(count);
    push_u16(&mut svg, count);
    for i in 0..count {
        let glyph = if i + 1 == count { 1 } else { 3 };
        push_u16(&mut svg, glyph);
        push_u16(&mut svg, glyph);
        push_u32(&mut svg, doc_offset);
        push_u32(&mut svg, if i + 1 == count { 6 } else { 5 });
    }
    svg.extend_from_slice(b"<svg/>");
    svg
}

#[test]
fn h7_colour_table_scans_are_capped_or_indexed() {
    let font_with = h7_font;

    // sbix: 500 000 strike offsets aliasing one strike.
    let data = font_with(vec![(b"sbix", h7_sbix_table())]);
    assert!(
        ttf_parser::Face::parse(&data, 0)
            .unwrap()
            .tables()
            .sbix
            .is_some()
    );
    let stats: AdmissionStats = measure(&TableDirectory::parse(&data, 0).unwrap());
    assert!(stats.sbix_strikes > MAX_SBIX_STRIKES && !stats.exhausted);
    let font = font_of(data);
    assert!(!font.typeface_ref().capabilities().sbix);
    assert!(font.typeface_ref().face().unwrap().tables().sbix.is_none());

    // CBLC: one size with 250 000 index-subtable records.
    let data = font_with(vec![(b"CBLC", h7_cblc_table()), (b"CBDT", vec![0; 16])]);
    assert!(
        ttf_parser::Face::parse(&data, 0)
            .unwrap()
            .tables()
            .cbdt
            .is_some()
    );
    let cblc_font = font_of(data);
    assert!(!cblc_font.typeface_ref().capabilities().cbdt);
    assert!(cblc_font.typeface_ref().capabilities().sbix);

    // SVG: 65534 document records; only the last covers glyph 1.
    // (One less than the reported 65535: iterating a full 16-bit array
    // trips an overflow check of the parser in builds that have them.)
    let count = u16::MAX - 1;
    let doc_offset = 2 + 12 * u32::from(count);
    let svg = h7_svg_table(count);
    let data = font_with(vec![(b"SVG ", svg.clone())]);
    let face = ttf_parser::Face::parse(&data, 0).unwrap();
    let svg_font = font_of(data.clone());
    assert!(svg_font.typeface_ref().has_svg_index());
    for glyph in 0..4u16 {
        let expected = face
            .glyph_svg_image(ttf_parser::GlyphId(glyph))
            .map(|doc| doc.data.to_vec())
            .filter(|_| glyph != 0);
        assert_eq!(svg_font.glyph_svg(glyph), expected, "glyph {glyph}");
        assert_eq!(svg_font.glyph_is_color(glyph), expected.is_some());
    }
    assert_eq!(svg_font.glyph_svg(1).as_deref(), Some(&b"<svg/>"[..]));
    assert_eq!(svg_font.glyph_svg(3).as_deref(), Some(&b"<svg/"[..]));

    // Per-glyph colour checks no longer scan the tables.
    let started = Instant::now();
    for font in [&font, &cblc_font, &svg_font] {
        for i in 0..200_000u32 {
            let glyph = u16::try_from(1 + i % 3).unwrap();
            std::hint::black_box(font.glyph_is_color(glyph));
        }
        assert!(font.glyph_image(2).is_none());
    }
    assert!(started.elapsed() < time_bound(3), "{:?}", started.elapsed());

    // Document ranges covering the glyph space over and over cannot be
    // indexed within the budget: SVG glyphs are disabled, not scanned.
    let mut flood = svg[..10].to_vec();
    push_u16(&mut flood, count);
    for _ in 0..count {
        push_u16(&mut flood, 0);
        push_u16(&mut flood, u16::MAX);
        push_u32(&mut flood, doc_offset);
        push_u32(&mut flood, 6);
    }
    flood.extend_from_slice(b"<svg/>");
    assert!(SvgIndex::build(&flood, u16::MAX).is_none());
    assert!(
        SvgIndex::build(&flood, 3).is_some(),
        "three glyphs to cover"
    );
}

// =============================================================================
// Root cause C: per-call budgets and shaping gates (H2, H8, H9, M1-M4)
// =============================================================================

/// `COLR` v1 table whose glyph 2 is `levels` nested `PaintColrLayers`
/// of 255 layers each over a `PaintSolid` leaf, and the number of paint
/// nodes painting it visits.
fn colr_layers_bomb(levels: usize) -> (Vec<u8>, f64) {
    let mut paints = Vec::new();
    for level in 0..levels {
        paints.push(PaintSpec::Layers(vec![level + 1; 255]));
    }
    paints.push(PaintSpec::Solid);
    let spec = ColrSpec {
        paints,
        v1: vec![(2, 0)],
        ..ColrSpec::default()
    };
    (
        spec_colr_table(&spec),
        255f64.powi(i32::try_from(levels).unwrap()),
    )
}

fn h2_font() -> Vec<u8> {
    let (colr, nodes) = colr_layers_bomb(4);
    assert!(nodes > 4e9);
    mapped_font(
        3,
        &[(0x61, 2), (0x301, 2)],
        vec![(b"CPAL", cpal()), (b"COLR", colr)],
    )
}

#[cfg(feature = "shaping")]
#[test]
fn h2_shaping_never_walks_colr_paint_graphs() {
    // cmap maps "a" and the combining acute to glyph 2, whose COLR v1
    // paint graph has 255^4 nodes; there is no GPOS, so the shaper
    // positions the mark by glyph extents — which, for a COLR v1 glyph
    // without a clip box, it used to get by painting the glyph.
    let data = h2_font();
    assert!(data.len() < 6000, "{} bytes", data.len());

    let started = Instant::now();
    let font = font_of(data);
    let typeface = font.typeface_ref();
    assert!(!typeface.is_color_glyph_bounded(2));
    // The shaping face has no colour tables to walk.
    let shaping = typeface.shaping_face().expect("the font is shapeable");
    assert!(shaping.tables().colr.is_none());
    assert!(typeface.face().unwrap().tables().colr.is_some());

    let runs = Shaper::new()
        .shape_auto("a\u{301}", &font)
        .expect("shaping does not depend on the colour tables");
    let glyphs: Vec<u16> = runs[0].glyphs.iter().map(|g| g.glyph_id.0).collect();
    assert_eq!(glyphs, vec![2, 2]);
    // The colour glyph itself is refused by its own budget.
    assert!(font.glyph_color_layers(2, 0, 0xFF00_0000).is_none());
    assert!(
        started.elapsed() < time_bound(3),
        "the paint graph was walked"
    );
}

/// A static font whose glyph 1 ("A") is one contour of `points` points.
fn h8_font(points: u16) -> Vec<u8> {
    let glyphs = vec![triangle(), many_point_glyph(&[points])];
    let (glyf, loca) = glyf_and_loca_of(&glyphs);
    let mut tables = truetype_tables(glyf, loca, 2);
    tables.push((b"cmap", cmap_table(&[(0x41, 1)])));
    build_sfnt(&tables)
}

#[test]
fn h8_point_count_is_capped_and_text_calls_are_budgeted() {
    // A static glyph declaring 65535 points in a few hundred bytes.
    let font_with = h8_font;
    let text = "A".repeat(8000);

    let started = Instant::now();
    let font = font_of(font_with(u16::MAX));
    let typeface = font.typeface_ref();
    assert_eq!(
        typeface.outline_budget().unwrap().max_simple_points(),
        65_535
    );
    assert!(!typeface.is_glyph_outline_within_point_cap(1));
    assert!(typeface.is_glyph_outline_within_point_cap(0));
    assert!(font.glyph_path(1).is_none());
    assert_eq!(font.glyph_bounds(1), Rect::EMPTY);
    assert!(font.text_path(&text).is_empty());
    assert!(font.glyph_paths(&[1; 100]).iter().all(Option::is_none));
    assert_eq!(font.measure_text(&text), 8000.0 * 500.0);
    assert!(started.elapsed() < time_bound(3));

    // At the cap the glyph is usable, but a whole call is bounded: 8000
    // of them would be 131 million segments.
    let points = u16::try_from(MAX_SIMPLE_GLYPH_POINTS).unwrap();
    let started = Instant::now();
    let font = font_of(font_with(points));
    assert!(font.typeface_ref().is_glyph_outline_within_point_cap(1));
    let one = font
        .glyph_path(1)
        .expect("a glyph at the cap has an outline");
    let per_glyph = one.verb_count();
    assert!(per_glyph >= usize::from(points) / 2, "{per_glyph}");
    // The call's allowance: the fixed part plus a share per glyph.
    let call_work = MAX_TEXT_CALL_WORK + 8000 * crate::MAX_TEXT_GLYPH_WORK;
    let max_segments = usize::try_from(call_work / OUTLINE_SEGMENT_WORK).unwrap();

    let path = font.text_path(&text);
    assert!(!path.is_empty());
    assert!(
        path.verb_count() <= max_segments,
        "{} segments",
        path.verb_count()
    );
    assert!(path.verb_count() < 8000 * per_glyph / 10);
    let paths = font.glyph_paths(&[1; 8000]);
    let produced = paths.iter().flatten().count();
    assert!(
        produced > 0 && produced * per_glyph <= max_segments,
        "{produced}"
    );
    assert!(paths[produced..].iter().all(Option::is_none));
    // Bounds and advances of a memoised outline stay cheap and complete.
    let bounds = font.glyph_bounds_batch(&[1; 8000]);
    assert!(bounds.iter().all(|r| *r == font.glyph_bounds(1)));
    assert_eq!(font.get_bounds(&text).len(), 8000);
    let positions: Vec<Point> = (0..8000u16)
        .map(|i| Point::new(f32::from(i), 0.0))
        .collect();
    let _ = font.glyph_intercepts(&[1; 8000], &positions, -5.0, 5.0);
    let blob = TextBlob::from_text(&text, &font, Point::new(0.0, 0.0));
    assert_eq!(blob.runs()[0].glyphs.len(), 8000);
    assert!(started.elapsed() < time_bound(3), "{:?}", started.elapsed());
}

/// A variable font with `heavy` glyphs (ids `1..=heavy`, mapped from
/// U+0041 on), each one 1150-point contour whose only `gvar` tuple
/// applies at the default instance and lists just the last point: within
/// the per-glyph budget, but about three million parser steps each.
fn sparse_gvar_font(heavy: u16) -> Vec<u8> {
    const POINTS: u16 = 1150;
    let mut glyphs = vec![triangle()];
    let mut variations = vec![None];
    let mut chars = Vec::new();
    for i in 0..heavy {
        glyphs.push(zigzag_glyph(POINTS));
        variations.push(Some(GvarGlyph {
            points: POINTS,
            shared: None,
            tuples: vec![TupleSpec {
                peak: 0,
                points: TuplePoints::Private(vec![POINTS - 1]),
            }],
        }));
        chars.push((0x41 + u32::from(i), i + 1));
    }
    let num_glyphs = u16::try_from(glyphs.len()).unwrap();
    let (glyf, loca) = glyf_and_loca_of(&glyphs);
    let mut tables = truetype_tables(glyf, loca, num_glyphs);
    tables.push((b"cmap", cmap_table(&chars)));
    tables.push((b"fvar", fvar_table(1)));
    tables.push((b"gvar", gvar_table(&variations, 1)));
    build_sfnt(&tables)
}

#[test]
fn h9_expensive_in_budget_glyphs_are_memoised_and_budgeted_per_call() {
    let heavy = 64u16;
    let font = font_of(sparse_gvar_font(heavy));
    let typeface = font.typeface_ref();
    assert!(typeface.face().unwrap().is_variable());
    let cost = u64::from(typeface.glyph_outline_cost(1));
    assert!(
        typeface.is_glyph_outline_bounded(1),
        "within the per-glyph budget"
    );
    assert!(
        cost > u64::from(MAX_GLYPH_OUTLINE_WORK) / 4 && cost <= u64::from(MAX_GLYPH_OUTLINE_WORK),
        "{cost}"
    );
    assert!(!typeface.has_unbounded_glyph_outlines());

    // One glyph, many times: expanded once, then served from the memo.
    let mut budget = GlyphWorkBudget::new();
    let first = font
        .glyph_path_with_budget(1, &mut budget)
        .expect("outline");
    let after_first = budget.remaining();
    assert!(MAX_TEXT_CALL_WORK - after_first >= cost);
    let second = font
        .glyph_path_with_budget(1, &mut budget)
        .expect("outline");
    assert_eq!(first.verb_count(), second.verb_count());
    let reuse = after_first - budget.remaining();
    assert!(reuse < cost / 16, "a memoised outline costs {reuse}");
    let started = Instant::now();
    let path = font.text_path(&"A".repeat(1000));
    assert_eq!(path.verb_count(), 1000 * first.verb_count());
    assert!(started.elapsed() < time_bound(3));

    // Many different expensive glyphs in one call: the call stops
    // expanding when its budget is spent.
    let fresh = font_of(sparse_gvar_font(heavy));
    let text: String = (0..heavy)
        .map(|i| char::from_u32(0x41 + u32::from(i)).unwrap())
        .collect();
    let affordable = usize::try_from(MAX_TEXT_CALL_WORK / cost).unwrap();
    assert!(affordable < usize::from(heavy) / 2, "{affordable}");
    let started = Instant::now();
    let path = fresh.text_path(&text);
    let outlined = path.verb_count() / first.verb_count();
    assert!(
        outlined >= 1 && outlined <= affordable,
        "{outlined} of {affordable}"
    );
    // Advances: this font has no HVAR, so a varied advance costs the
    // glyph's whole gvar data. Past the budget the hmtx advance is used.
    let fresh = font_of(sparse_gvar_font(heavy));
    assert_eq!(fresh.measure_text(&text), f32::from(heavy) * 500.0);
    assert_eq!(fresh.get_widths(&text).len(), usize::from(heavy));
    let fresh = font_of(sparse_gvar_font(heavy));
    let bounds = fresh.get_bounds(&text);
    assert!(bounds.iter().filter(|r| r.width() > 0.0).count() <= affordable);
    assert!(started.elapsed() < time_bound(3), "{:?}", started.elapsed());

    // The shaper is not shown the variation tables at all (it shapes the
    // default instance, whose deltas are zero): however many glyphs the
    // text has, shaping reads no `gvar` data.
    let fresh = font_of(sparse_gvar_font(heavy));
    let started = Instant::now();
    let runs = Shaper::new()
        .shape_auto(&text, &fresh)
        .expect("shaped without variation data");
    assert_eq!(runs[0].glyphs.len(), usize::from(heavy));
    assert!(
        runs[0]
            .glyphs
            .iter()
            .all(|glyph| (glyph.x_advance - 500.0).abs() < f32::EPSILON)
    );
    assert!(started.elapsed() < time_bound(2), "{:?}", started.elapsed());
}

/// The H3 font shape with 16 000 lookups of one subtable each.
fn m1_font(feature: Option<&[u8; 4]>) -> Vec<u8> {
    let gsub = aliased_gsub(16_000, 1, 1, feature);
    mapped_font(2, &[(0x41, 1), (0x20, 0)], vec![(b"GSUB", gsub)])
}

#[cfg(feature = "shaping")]
#[test]
fn m1_paragraph_layout_reuses_the_shaping_face_and_shares_one_budget() {
    // 16 000 lookups (aliasing one), no feature referencing them: the
    // shaping face used to be rebuilt for every word.
    let font = font_of(m1_font(None));
    assert!(font.typeface_ref().layout_budget().is_shapeable());
    let text = "A ".repeat(2000);
    let started = Instant::now();
    let layout = ParagraphLayout::layout(&text, &font, 1.0e9, &Shaper::new())
        .expect("the font shapes within budget");
    assert_eq!(layout.lines.len(), 1);
    assert_eq!(
        layout.lines[0].runs.len(),
        3999,
        "trailing space is dropped"
    );
    assert!(started.elapsed() < time_bound(3), "{:?}", started.elapsed());

    // With a feature applying all of them, every glyph costs 16 000
    // lookups: heavy, but within what a plan may cost per character, so
    // the paragraph is shaped — on a budget, not once per word from
    // scratch.
    let font = font_of(m1_font(Some(b"ccmp")));
    let layout_budget = font.typeface_ref().layout_budget();
    assert!(
        layout_budget.is_shapeable(),
        "{:?}",
        layout_budget.refusal()
    );
    assert!(layout_budget.stats().glyph_weight >= 16_000);
    let cost = font.typeface_ref().shape_cost(Some(*b"Latn"), false);
    assert_eq!(cost.refusal(), None, "{cost:?}");
    assert!(
        (32_000..MAX_SHAPE_UNIT_WORK).contains(&cost.lin),
        "{cost:?}"
    );
    let shaper = Shaper::new();
    let started = Instant::now();
    let layout = ParagraphLayout::layout(&"A ".repeat(2000), &font, 1.0e9, &shaper)
        .expect("every word is shaped");
    assert_eq!(layout.lines[0].runs.len(), 3999);
    assert!(started.elapsed() < time_bound(3), "{:?}", started.elapsed());

    // A quarter of the lookups is within what a plan may cost: every
    // word of a long paragraph is shaped, on one budget made for the
    // text.
    let font = font_of(mapped_font(
        2,
        &[(0x41, 1), (0x20, 0)],
        vec![(b"GSUB", aliased_gsub(4000, 1, 1, Some(b"ccmp")))],
    ));
    let cost = font.typeface_ref().shape_cost(Some(*b"Latn"), false);
    assert_eq!(cost.refusal(), None, "{cost:?}");
    assert!((8000..MAX_SHAPE_UNIT_WORK).contains(&cost.lin), "{cost:?}");
    let layout = ParagraphLayout::layout(&"A ".repeat(2000), &font, 1.0e9, &shaper)
        .expect("every word is shaped");
    assert_eq!(layout.lines[0].runs.len(), 3999);

    // A shared budget is charged per chunk; what it does not cover is
    // laid out without shaping, the refusal consumes nothing, and the
    // budget says so.
    let per_word = cost.chunk_work(1, 1);
    let mut budget = ShapeBudget::with_limit(per_word * 2);
    let shape = |budget: &mut ShapeBudget| {
        shaper
            .shape_with_budget("A", &font, TextDirection::Ltr, Script::LATIN, None, budget)
            .expect("laid out, shaped or not")
    };
    assert_eq!(shape(&mut budget)[0].glyphs.len(), 1);
    assert_eq!(shape(&mut budget)[0].glyphs.len(), 1);
    assert!(!budget.was_exceeded());
    assert_eq!(shape(&mut budget)[0].glyphs.len(), 1);
    assert!(budget.was_exceeded());
    assert_eq!(budget.remaining(), 0);
}

/// A font whose glyph 2 ("A") is a `COLR` v0 glyph of 200 layers, each
/// the heaviest outline the point cap allows (glyph 1).
fn m2_font() -> Vec<u8> {
    let mut colr = spec_colr_table(&ColrSpec {
        v0: vec![(2, 200)],
        ..ColrSpec::default()
    });
    // Layer records follow the base-glyph record; the builder makes
    // every layer glyph 1 already.
    assert_eq!(&colr[40..42], &1u16.to_be_bytes());
    colr[0..2].copy_from_slice(&0u16.to_be_bytes());
    let points = u16::try_from(MAX_SIMPLE_GLYPH_POINTS).unwrap();
    let glyphs = vec![triangle(), many_point_glyph(&[points]), triangle()];
    let (glyf, loca) = glyf_and_loca_of(&glyphs);
    let mut tables = truetype_tables(glyf, loca, 3);
    tables.push((b"cmap", cmap_table(&[(0x41, 2)])));
    tables.push((b"CPAL", cpal()));
    tables.push((b"COLR", colr));
    build_sfnt(&tables)
}

#[test]
fn m2_colr_v0_layer_counts_are_capped_and_layer_outlines_are_budgeted() {
    // A v0 base glyph with 65535 layers sat exactly at the paint budget.
    let colr_with = |layers: u16| {
        spec_colr_table(&ColrSpec {
            v0: vec![(2, layers)],
            ..ColrSpec::default()
        })
    };
    let budget = ColrBudget::compute(&colr_with(u16::MAX));
    assert!(!budget.is_bounded(2));
    assert_eq!(budget.max_v0_layers(), 65_535);
    let cap = u16::try_from(MAX_COLR_V0_LAYERS).unwrap();
    assert!(!ColrBudget::compute(&colr_with(cap + 1)).is_bounded(2));
    let at_cap = ColrBudget::compute(&colr_with(cap));
    assert!(at_cap.is_bounded(2));
    assert_eq!(at_cap.cost(2), MAX_COLR_V0_LAYERS * 64);
    // A plain version 0 table is held to the same cap.
    let mut v0 = colr_with(u16::MAX);
    v0[0..2].copy_from_slice(&0u16.to_be_bytes());
    assert!(!ColrBudget::compute(&v0).is_bounded(2));

    // 200 layers of a heavy (in-budget) outline: what a renderer does
    // per colour glyph, with one budget for the whole drawing operation.
    let font = font_of(m2_font());
    assert!(font.glyph_is_color(2));
    let layers = font.glyph_color_layers(2, 0, 0xFF00_0000).expect("layers");
    assert_eq!(layers.len(), 200);

    let started = Instant::now();
    let mut budget = GlyphWorkBudget::new();
    let mut segments = 0usize;
    let mut drawn_glyphs = 0;
    // The canvas text loop: 50 colour glyphs, each layer's outline.
    for _ in 0..50 {
        if budget.is_exhausted() {
            break;
        }
        let Some(layers) = font.glyph_color_layers_with_budget(2, 0, 0xFF00_0000, &mut budget)
        else {
            break;
        };
        drawn_glyphs += 1;
        for layer in &layers {
            if budget.is_exhausted() {
                break;
            }
            if let Some(path) = font.glyph_path_with_budget(layer.glyph, &mut budget) {
                segments += path.verb_count();
            }
        }
    }
    let max_segments = usize::try_from(MAX_TEXT_CALL_WORK / OUTLINE_SEGMENT_WORK).unwrap();
    assert!(drawn_glyphs >= 1 && segments > 0);
    assert!(segments <= max_segments, "{segments} segments");
    assert!(budget.is_exhausted(), "50 x 200 x 16384 points do not fit");
    assert!(started.elapsed() < time_bound(3), "{:?}", started.elapsed());
}

#[test]
fn glyph_weight_is_the_heaviest_glyph_not_the_sum_over_glyphs() {
    use crate::test_fonts::{layout_table_of, ligature_subst};
    let weight_of = |lookups: &[Vec<u8>]| {
        let gsub = layout_table_of(lookups, *b"liga");
        let data = mapped_font(4, &[(0x41, 1), (0x42, 2)], vec![(b"GSUB", gsub)]);
        let font = font_of(data);
        let layout = *font.typeface_ref().layout_budget();
        assert!(layout.is_shapeable(), "{:?}", layout.refusal());
        assert!(Shaper::new().shape_auto("ABAB", &font).is_some());
        layout.stats().glyph_weight
    };
    // A ligature set of n two-glyph ligatures costs up to 3 n: each
    // ligature is one attempt plus its components (the first is the
    // covered glyph itself).
    let on =
        |glyphs: &[u16], ligatures: usize| aliased_lookup(4, 1, &ligature_subst(glyphs, ligatures));

    // Light weight: every lookup is tried at every glyph (one digest
    // test and one coverage search each). Heavy weight: only the lookups
    // whose coverage contains the glyph.
    assert_eq!(weight_of(&[on(&[1], 50)]), 2 + 150);
    assert_eq!(
        weight_of(&[on(&[1], 50), on(&[2], 80)]),
        4 + 240,
        "disjoint coverages"
    );
    assert_eq!(
        weight_of(&[on(&[1], 50), on(&[1, 2], 80)]),
        4 + 390,
        "glyph 1 pays for both"
    );
    // A simple lookup costs its coverage search and nothing more.
    assert_eq!(
        weight_of(&[aliased_lookup(1, 3, &single_subst(&[1, 2]))]),
        1 + 3
    );
}

/// `GSUB` with one `ChainContextSubstFormat3` lookup under `ccmp` whose
/// backtrack coverage offset is `backtrack_offset`.
fn chain_context3_gsub(backtrack_offset: u16) -> Vec<u8> {
    let mut subtable = Vec::new();
    push_u16(&mut subtable, 3); // format
    push_u16(&mut subtable, 1); // backtrackGlyphCount
    push_u16(&mut subtable, backtrack_offset);
    push_u16(&mut subtable, 1); // inputGlyphCount
    push_u16(&mut subtable, 14); // input coverage
    push_u16(&mut subtable, 0); // lookaheadGlyphCount
    push_u16(&mut subtable, 0); // seqLookupCount
    assert_eq!(subtable.len(), 14);
    subtable.extend(coverage(&[1]));
    layout_table(1, &aliased_lookup(6, 1, &subtable), Some(b"ccmp"))
}

#[cfg(feature = "shaping")]
#[test]
fn m3_unparsable_context_coverage_offsets_are_rejected_before_shaping() {
    let font_with = |gsub: Vec<u8>| mapped_font(2, &[(0x61, 1)], vec![(b"GSUB", gsub)]);

    // A coverage offset outside the table: rustybuzz unwraps it while
    // matching the backtrack sequence — a panic in release builds too.
    let data = font_with(chain_context3_gsub(0xFFF0));
    assert!(data.len() < 600, "{} bytes", data.len());
    let raw = rustybuzz::Face::from_slice(&data, 0).expect("rustybuzz accepts the font");
    let panicked = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let mut buffer = rustybuzz::UnicodeBuffer::new();
        buffer.push_str("aa");
        rustybuzz::shape(&raw, &[], buffer);
    }))
    .is_err();
    assert!(panicked, "rustybuzz 0.18 is expected to panic on this font");

    // Refused by the pre-flight analysis: the shaper is never run, so
    // nothing depends on catching that panic.
    let font = font_of(data);
    let layout = font.typeface_ref().layout_budget();
    assert_eq!(layout.refusal(), Some(LayoutRefusal::BadCoverageOffset));
    assert!(font.typeface_ref().shaping_face().is_none());
    assert!(Shaper::new().shape_auto("aa", &font).is_none());
    assert_eq!(font.measure_text("aa"), 1000.0);

    // A null offset is unwrapped just the same; a valid one shapes.
    let font = font_of(font_with(chain_context3_gsub(0)));
    assert_eq!(
        font.typeface_ref().layout_budget().refusal(),
        Some(LayoutRefusal::BadCoverageOffset)
    );
    let font = font_of(font_with(chain_context3_gsub(14)));
    assert!(font.typeface_ref().layout_budget().is_shapeable());
    assert!(Shaper::new().shape_auto("aa", &font).is_some());
}

#[cfg(feature = "shaping")]
#[test]
fn malformed_lookups_the_shaper_cannot_survive_are_refused() {
    let refusal = |gsub: Vec<u8>| {
        let data = mapped_font(2, &[(0x61, 1)], vec![(b"GSUB", gsub)]);
        let font = font_of(data);
        let refusal = font.typeface_ref().layout_budget().refusal();
        assert_eq!(
            Shaper::new().shape_auto("aa", &font).is_none(),
            refusal.is_some()
        );
        refusal
    };
    let extension = |inner_type: u16, inner: &[u8]| {
        let mut t = Vec::new();
        push_u16(&mut t, 1); // format
        push_u16(&mut t, inner_type);
        push_u32(&mut t, 8);
        t.extend_from_slice(inner);
        t
    };
    let single = single_subst(&[1]);

    // An ordinary extension lookup is fine.
    let ok = layout_table(
        1,
        &aliased_lookup(7, 1, &extension(1, &single)),
        Some(b"ccmp"),
    );
    assert_eq!(refusal(ok), None);

    // An Extension subtable wrapping an Extension subtable (here: itself,
    // offset 0): ttf-parser follows the chain by unbounded recursion
    // while the shaping face is built.
    let mut looped = Vec::new();
    push_u16(&mut looped, 1);
    push_u16(&mut looped, 7);
    push_u32(&mut looped, 0);
    let gsub = layout_table(1, &aliased_lookup(7, 1, &looped), Some(b"ccmp"));
    assert_eq!(refusal(gsub), Some(LayoutRefusal::ExtensionChain));
    let gsub = layout_table(
        1,
        &aliased_lookup(7, 1, &extension(7, &extension(1, &single))),
        None,
    );
    assert_eq!(refusal(gsub), Some(LayoutRefusal::ExtensionChain));

    // Subtables of different types in one (extension) lookup: a
    // reverse-chaining subtable in a forward lookup never advances.
    let mut reverse = Vec::new();
    push_u16(&mut reverse, 1); // format
    push_u16(&mut reverse, 12); // coverage
    push_u16(&mut reverse, 0); // backtrack
    push_u16(&mut reverse, 0); // lookahead
    push_u16(&mut reverse, 1); // glyphCount
    push_u16(&mut reverse, 1); // substitute: the covered glyph itself
    reverse.extend(coverage(&[1]));
    let first = extension(1, &single);
    let second = extension(8, &reverse);
    let mut lookup = Vec::new();
    push_u16(&mut lookup, 7);
    push_u16(&mut lookup, 0);
    push_u16(&mut lookup, 2);
    push_u16(&mut lookup, 10);
    push_u16(&mut lookup, u16::try_from(10 + first.len()).unwrap());
    lookup.extend(first);
    lookup.extend(second);
    let gsub = layout_table(1, &lookup, Some(b"ccmp"));
    assert_eq!(refusal(gsub), Some(LayoutRefusal::MixedLookupTypes));

    // ReverseChainSingle with an unparsable lookahead coverage.
    let mut reverse = Vec::new();
    push_u16(&mut reverse, 1);
    push_u16(&mut reverse, 14);
    push_u16(&mut reverse, 0);
    push_u16(&mut reverse, 1); // lookaheadGlyphCount
    push_u16(&mut reverse, 0xFFF0);
    push_u16(&mut reverse, 1);
    push_u16(&mut reverse, 1);
    reverse.extend(coverage(&[1]));
    let gsub = layout_table(1, &aliased_lookup(8, 1, &reverse), Some(b"ccmp"));
    assert_eq!(refusal(gsub), Some(LayoutRefusal::BadCoverageOffset));

    // A contextual lookup applying itself.
    let mut context = Vec::new();
    push_u16(&mut context, 3); // format
    push_u16(&mut context, 1); // glyphCount
    push_u16(&mut context, 1); // seqLookupCount
    push_u16(&mut context, 12); // coverage
    push_u16(&mut context, 0); // sequenceIndex
    push_u16(&mut context, 0); // lookupListIndex: this lookup
    context.extend(coverage(&[1]));
    let gsub = layout_table(1, &aliased_lookup(5, 1, &context), Some(b"ccmp"));
    assert_eq!(refusal(gsub), Some(LayoutRefusal::RecursiveLookups));
}

#[test]
fn malformed_apple_tables_the_shaper_cannot_survive_are_refused() {
    let layout_of = |tag: &'static [u8; 4], table: Vec<u8>| {
        let data = mapped_font(2, &[(0x61, 1)], vec![(tag, table)]);
        let directory = TableDirectory::parse(&data, 0).unwrap();
        LayoutBudget::analyse(&directory)
    };

    // AAT `kern` format 1 whose state table declares zero classes: the
    // parser divides by the class count.
    let mut kern = Vec::new();
    push_u32(&mut kern, 0x0001_0000);
    push_u32(&mut kern, 1);
    push_u32(&mut kern, 8 + 8); // subtable length
    kern.push(0); // coverage
    kern.push(1); // format 1
    push_u16(&mut kern, 0); // tupleIndex
    push_u16(&mut kern, 0); // stateSize: no classes
    kern.extend([0u8; 6]);
    assert_eq!(
        layout_of(b"kern", kern.clone()).refusal(),
        Some(LayoutRefusal::KernStateTable)
    );
    kern[17] = 4;
    let layout = layout_of(b"kern", kern);
    assert!(layout.is_shapeable());
    assert_eq!(layout.stats().aat_subtables, 3, "three passes per subtable");

    // `morx` with an insertion subtable.
    let morx_with = |kind: u8| {
        let mut t = Vec::new();
        push_u16(&mut t, 2);
        push_u16(&mut t, 0);
        push_u32(&mut t, 1); // nChains
        push_u32(&mut t, 0); // defaultFlags
        push_u32(&mut t, 16 + 12 + 16); // chainLength
        push_u32(&mut t, 0); // nFeatureEntries
        push_u32(&mut t, 1); // nSubtables
        push_u32(&mut t, 12 + 16); // subtable length
        t.extend([0, 0, 0, kind]); // coverage, reserved, type
        push_u32(&mut t, 0); // subFeatureFlags
        t.extend([0u8; 16]);
        t
    };
    assert_eq!(
        layout_of(b"morx", morx_with(5)).refusal(),
        Some(LayoutRefusal::MorxInsertion)
    );
    let layout = layout_of(b"morx", morx_with(4));
    assert!(layout.is_shapeable());
    assert_eq!(layout.stats().aat_subtables, 1);
}

#[cfg(feature = "shaping")]
#[test]
fn attachment_chains_are_shaped_in_chunks_on_any_stack() {
    // GPOS cursive attachment (lookup type 3): rustybuzz resolves the
    // chains it builds by recursion, one frame per attached glyph.
    let mut cursive = Vec::new();
    push_u16(&mut cursive, 1); // format
    push_u16(&mut cursive, 10); // coverage
    push_u16(&mut cursive, 1); // entryExitCount
    push_u16(&mut cursive, 16); // entry anchor
    push_u16(&mut cursive, 16); // exit anchor
    cursive.extend(coverage(&[1]));
    for v in [1u16, 0, 0] {
        push_u16(&mut cursive, v); // Anchor format 1 at (0, 0)
    }
    let mut lookup = aliased_lookup(3, 1, &cursive);
    lookup[2..4].copy_from_slice(&1u16.to_be_bytes()); // RIGHT_TO_LEFT
    let gpos = layout_table(1, &lookup, Some(b"curs"));
    // GSUB: every glyph becomes 60 — the buffer grows to the 64 glyphs
    // per character the shaper allows, and all of them chain.
    let mut multiple = Vec::new();
    push_u16(&mut multiple, 1); // format
    push_u16(&mut multiple, 8); // coverage
    push_u16(&mut multiple, 1); // sequenceCount
    push_u16(&mut multiple, 14); // Sequence
    multiple.extend(coverage(&[1]));
    push_u16(&mut multiple, 60);
    multiple.extend(std::iter::repeat_n([0u8, 1], 60).flatten());
    let gsub = layout_table(1, &aliased_lookup(2, 1, &multiple), Some(b"ccmp"));
    let font = font_of(mapped_font(
        2,
        &[(0x61, 1)],
        vec![(b"GPOS", gpos), (b"GSUB", gsub)],
    ));
    let layout = font.typeface_ref().layout_budget();
    assert!(layout.is_shapeable(), "{:?}", layout.refusal());
    assert!(layout.has_attachment_chains());
    assert_eq!(layout.stats().max_expansion, 60);

    let cost = font.typeface_ref().shape_cost(Some(*b"Latn"), false);
    assert_eq!(cost.refusal(), None, "{cost:?}");
    assert!(cost.cursive);
    assert_eq!(cost.growth, 60);
    assert_eq!(cost.glyph_limit(), MAX_CURSIVE_CHUNK_GLYPHS);

    // 60 glyphs per character, each attached to the next: the text is
    // shaped in chunks whose attachment chains (which the shaper
    // resolves by recursion) stay within `MAX_CURSIVE_CHUNK_GLYPHS` — on
    // a thread with a small stack, and however long the text is.
    let started = Instant::now();
    let shaped = std::thread::Builder::new()
        .stack_size(CURSIVE_TEST_STACK)
        .spawn(move || {
            let shaper = Shaper::new();
            [1000usize, 20_000].map(|chars| {
                let runs = shaper
                    .shape_auto(&"a".repeat(chars), &font)
                    .expect("shaped in chunks");
                runs[0].glyphs.len()
            })
        })
        .expect("thread")
        .join()
        .expect("no stack overflow, no panic");
    assert_eq!(shaped, [60_000, 1_200_000]);
    assert!(
        started.elapsed() < time_bound(10),
        "{:?}",
        started.elapsed()
    );
}

/// Stack of the thread the cursive-attachment test shapes on.
const CURSIVE_TEST_STACK: usize = 256 * 1024;

/// `COLR` v1 with `records` base-glyph records for glyph 2 (all naming
/// one `PaintSolid`) and eight more base glyphs (3..=10) whose roots are
/// `PaintColrLayers` of 255 distinct `PaintColrGlyph(2)` paints: every
/// one of those 2040 hops has to consider all the duplicate records.
fn m4_colr_table(records: u32) -> Vec<u8> {
    const ROOTS: u32 = 8;
    const FAN_OUT: u32 = 255;
    let base_list = 34u32;
    let base_list_len = 4 + 6 * (records + ROOTS);
    let layer_list = base_list + base_list_len;
    let layer_list_len = 4 + 4 * ROOTS * FAN_OUT;
    let paints = layer_list + layer_list_len;
    // Paints: one PaintSolid (5 bytes), ROOTS PaintColrLayers (6 bytes
    // each), ROOTS * FAN_OUT PaintColrGlyph (3 bytes each).
    let solid = paints;
    let roots = solid + 5;
    let hops = roots + 6 * ROOTS;

    let mut colr = Vec::new();
    push_u16(&mut colr, 1);
    push_u16(&mut colr, 0);
    push_u32(&mut colr, 34);
    push_u32(&mut colr, 34);
    push_u16(&mut colr, 0);
    push_u32(&mut colr, base_list);
    push_u32(&mut colr, layer_list);
    colr.extend([0u8; 12]);
    assert_eq!(colr.len(), 34);
    push_u32(&mut colr, records + ROOTS);
    for _ in 0..records {
        push_u16(&mut colr, 2);
        push_u32(&mut colr, solid - base_list);
    }
    for root in 0..ROOTS {
        push_u16(&mut colr, u16::try_from(3 + root).unwrap());
        push_u32(&mut colr, roots + 6 * root - base_list);
    }
    push_u32(&mut colr, ROOTS * FAN_OUT);
    for hop in 0..ROOTS * FAN_OUT {
        push_u32(&mut colr, hops + 3 * hop - layer_list);
    }
    colr.extend([2, 0, 0, 0x40, 0]); // PaintSolid
    for root in 0..ROOTS {
        colr.push(1); // PaintColrLayers
        colr.push(u8::try_from(FAN_OUT).unwrap());
        push_u32(&mut colr, root * FAN_OUT);
    }
    for _ in 0..ROOTS * FAN_OUT {
        colr.push(11); // PaintColrGlyph
        push_u16(&mut colr, 2);
    }
    colr
}

fn m4_font() -> Vec<u8> {
    let glyphs = vec![triangle(); 11];
    let (glyf, loca) = glyf_and_loca_of(&glyphs);
    let mut tables = truetype_tables(glyf, loca, 11);
    tables.push((b"CPAL", cpal()));
    tables.push((b"COLR", m4_colr_table(230_000)));
    build_sfnt(&tables)
}

#[test]
fn m4_colr_analysis_is_bounded_for_duplicate_base_glyph_records() {
    // ~230 000 duplicate base-glyph records, 2.2 MB of table whose
    // analysis took seconds.
    let colr = m4_colr_table(230_000);
    assert!(colr.len() > 1_300_000, "{} bytes", colr.len());

    let started = Instant::now();
    let budget = ColrBudget::compute(&colr);
    let elapsed = started.elapsed();
    assert!(
        !budget.is_bounded(2) && !budget.is_bounded(3),
        "fails closed"
    );
    assert!(budget.any_over());
    assert!(elapsed < time_bound(2), "analysis took {elapsed:?}");

    // A few duplicates are analysed (all of them count).
    let budget = ColrBudget::compute(&m4_colr_table(16));
    assert!(budget.is_bounded(2) && budget.is_bounded(3));
    assert!(budget.cost(3) > 255 * 64);

    // The same through a typeface.
    let started = Instant::now();
    let font = font_of(m4_font());
    assert!(font.glyph_color_layers(3, 0, 0xFF00_0000).is_none());
    assert!(started.elapsed() < time_bound(3));
}

/// Every hostile font of this file, by finding. Set
/// `SKIA_RS_DUMP_HOSTILE_FONTS` to a directory to write them out (for
/// timing them against another build of the crate).
#[test]
fn hostile_fonts_can_be_written_out() {
    let fonts: Vec<(&str, Vec<u8>)> = vec![
        ("h1-unsorted-glyf-bomb", unsorted_bomb_font()),
        ("h2-colr-v1-mark", h2_font()),
        ("h3-gsub-1600x32000x1", h3_font(1600, 32_000, 1)),
        ("h3-gsub-100x1000x60000", h3_font(100, 1000, 60_000)),
        (
            "h4-cff2-fdarray",
            cff_font_of(*b"CFF2", cff2_aliased_private_table(16_000, 320_000), 1),
        ),
        (
            "h5-cff-private-2mb",
            cff_font_of(*b"CFF ", cff1_long_private_table(2 << 20), 5),
        ),
        ("h6-cmap-65535-records", h6_font(u16::MAX)),
        (
            "h7-sbix-500000-strikes",
            h7_font(vec![(b"sbix", h7_sbix_table())]),
        ),
        (
            "h7-cblc-250000-records",
            h7_font(vec![(b"CBLC", h7_cblc_table()), (b"CBDT", vec![0; 16])]),
        ),
        (
            "h7-svg-65534-records",
            h7_font(vec![(b"SVG ", h7_svg_table(u16::MAX - 1))]),
        ),
        ("h8-65535-points", h8_font(u16::MAX)),
        ("h9-sparse-gvar", sparse_gvar_font(64)),
        ("m1-gsub-16000-lookups", m1_font(None)),
        ("m2-colr-v0-200-layers", m2_font()),
        (
            "m3-chain-context-coverage",
            mapped_font(
                2,
                &[(0x61, 1)],
                vec![(b"GSUB", chain_context3_gsub(0xFFF0))],
            ),
        ),
        ("m4-colr-duplicate-records", m4_font()),
        // Not a finding: the heaviest shapeable font of this shape, for
        // timing a shaping call that sits at the per-call budget.
        (
            "x1-gsub-16000-applied-lookups",
            mapped_font(
                2,
                &[(0x41, 1)],
                vec![(b"GSUB", aliased_gsub(16_000, 1, 2, Some(b"ccmp")))],
            ),
        ),
        // Likewise for a font whose weight is glyph comparisons: four
        // lookups of one ChainContext format 3 subtable with 1000
        // backtrack and 1000 lookahead coverages, all matching.
        ("x2-gsub-long-chain-contexts", {
            let mut subtable = Vec::new();
            let covered = 4 + 2 * 1000 + 4 + 2 + 2 * 1000 + 2;
            push_u16(&mut subtable, 3);
            push_u16(&mut subtable, 1000);
            subtable.extend(
                std::iter::repeat_n(u16::try_from(covered).unwrap().to_be_bytes(), 1000).flatten(),
            );
            push_u16(&mut subtable, 1);
            push_u16(&mut subtable, u16::try_from(covered).unwrap());
            push_u16(&mut subtable, 1000);
            subtable.extend(
                std::iter::repeat_n(u16::try_from(covered).unwrap().to_be_bytes(), 1000).flatten(),
            );
            push_u16(&mut subtable, 0);
            assert_eq!(subtable.len(), covered);
            subtable.extend(coverage(&[1]));
            let gsub = layout_table(4, &aliased_lookup(6, 1, &subtable), Some(b"ccmp"));
            mapped_font(2, &[(0x41, 1)], vec![(b"GSUB", gsub)])
        }),
    ];
    assert!(fonts.iter().all(|(_, data)| data.len() > 100));
    if let Some(dir) = std::env::var_os("SKIA_RS_DUMP_HOSTILE_FONTS") {
        let dir = std::path::PathBuf::from(dir);
        std::fs::create_dir_all(&dir).expect("create the dump directory");
        for (name, data) in &fonts {
            std::fs::write(dir.join(format!("{name}.ttf")), data).expect("write a font");
        }
    }
}
