//! Regression tests for what shaping may cost: each rebuilds a font that
//! made one shaping call take seconds (or panic) and asserts that the
//! text is now shaped in chunks whose modelled worst case is bounded,
//! with the same result the shaper gives for those chunks — or, for
//! ordinary fonts, that long text is shaped completely.
//!
//! The wall-clock bounds are about ten times what the scenario takes on
//! the development machine in this profile; the algorithmic claims are
//! asserted on the chunks themselves ([`Shaper::chunks`]).

use crate::layout_budget::{
    MAX_CHUNK_GLYPHS, MAX_INDIC_CHUNK_GLYPHS, MAX_SHAPE_UNIT_WORK, MAX_TEXT_SHAPE_WORK,
    PlanRefusal, ShapeCost,
};
use crate::test_fonts::{
    aliased_lookup, build_sfnt, coverage, fvar_table, glyf_and_loca_of, layout_table,
    layout_table_of, mapped_font, single_subst, triangle, truetype_tables,
};
use crate::{
    Font, ParagraphBuilder, ParagraphLayout, ParagraphStyle, Script, ShapedGlyph, Shaper,
    TextDirection, TextStyle, Typeface,
};
use std::sync::Arc;
use std::time::{Duration, Instant};

fn be(values: &[u16]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_be_bytes()).collect()
}

fn font_of(data: Vec<u8>) -> Font {
    Font::new(
        Arc::new(Typeface::from_data(data).expect("admitted")),
        1000.0,
    )
}

/// What `rustybuzz` itself makes of `text`, shaped in the given chunks
/// with the full face (variation tables and all).
fn raw_in_chunks(
    data: &[u8],
    text: &str,
    script: Option<rustybuzz::Script>,
    chunks: &[crate::ShapeChunk],
) -> Vec<(u16, u32, i32, i32, i32, i32)> {
    let face = rustybuzz::Face::from_slice(data, 0).expect("face");
    chunks
        .iter()
        .flat_map(|chunk| {
            let mut buffer = rustybuzz::UnicodeBuffer::new();
            buffer.push_str(&text[chunk.range.clone()]);
            buffer.set_direction(rustybuzz::Direction::LeftToRight);
            if let Some(script) = script {
                buffer.set_script(script);
            }
            let base = u32::try_from(chunk.range.start).unwrap();
            let out = rustybuzz::shape(&face, &[], buffer);
            out.glyph_infos()
                .iter()
                .zip(out.glyph_positions())
                .map(|(info, pos)| {
                    (
                        u16::try_from(info.glyph_id).unwrap(),
                        info.cluster + base,
                        pos.x_advance,
                        pos.y_advance,
                        pos.x_offset,
                        pos.y_offset,
                    )
                })
                .collect::<Vec<_>>()
        })
        .collect()
}

#[allow(clippy::cast_possible_truncation, reason = "font units of test fonts")]
fn ours(glyphs: &[ShapedGlyph]) -> Vec<(u16, u32, i32, i32, i32, i32)> {
    glyphs
        .iter()
        .map(|g| {
            (
                g.glyph_id.0,
                g.cluster,
                g.x_advance.round() as i32,
                (-g.y_advance).round() as i32,
                g.x_offset.round() as i32,
                (-g.y_offset).round() as i32,
            )
        })
        .collect()
}

/// Shape `text` as Latin and check it against the shaper chunk by chunk;
/// returns the glyphs and the chunks.
fn shape_checked(
    data: &[u8],
    font: &Font,
    text: &str,
) -> (Vec<ShapedGlyph>, Vec<crate::ShapeChunk>) {
    let shaper = Shaper::new();
    let runs = shaper
        .shape(text, font, TextDirection::Ltr, Script::LATIN, None)
        .expect("shaped");
    let chunks = shaper
        .chunks(text, font, Script::LATIN, None)
        .expect("chunks");
    assert_eq!(chunks.first().map(|c| c.range.start), Some(0));
    assert_eq!(chunks.last().map(|c| c.range.end), Some(text.len()));
    assert!(
        chunks
            .windows(2)
            .all(|w| w[0].range.end == w[1].range.start)
    );
    if chunks.iter().all(|chunk| chunk.shaped) {
        let latin = rustybuzz::Script::from_iso15924_tag(ttf_parser::Tag::from_bytes(b"Latn"));
        assert_eq!(
            ours(&runs[0].glyphs),
            raw_in_chunks(data, text, latin, &chunks),
            "same as the shaper, chunk by chunk"
        );
    }
    (
        runs.into_iter().flat_map(|run| run.glyphs).collect(),
        chunks,
    )
}

/// What the chunker promises for a plan: every shaped chunk within the
/// plan's glyph limit and its modelled worst case within the per-unit
/// allowance of the chunk's own characters.
fn assert_chunks_within_plan(cost: &ShapeCost, text: &str, chunks: &[crate::ShapeChunk]) {
    for chunk in chunks.iter().filter(|chunk| chunk.shaped) {
        let chars = text[chunk.range.clone()].chars().count() as u64;
        assert!(chunk.max_glyphs <= cost.glyph_limit(), "{chunk:?}");
        // At least one unit per character.
        assert!(
            cost.glyph_work(chars, chunk.max_glyphs) <= 2 * chars * MAX_SHAPE_UNIT_WORK,
            "{chunk:?} of {chars} characters: {cost:?}"
        );
    }
}

// ---- 1: variation tables --------------------------------------------------

/// `GDEF` 1.3 with an `ItemVariationStore` of `regions` regions over
/// `axes` axes and one delta set using all of them.
fn gdef_with_variation_store(axes: u16, regions: u16) -> Vec<u8> {
    let mut t = be(&[1, 3, 0, 0, 0, 0, 0]);
    t.extend(18u32.to_be_bytes());
    let region_list = 4 + usize::from(axes) * usize::from(regions) * 6;
    t.extend(be(&[1]));
    t.extend(12u32.to_be_bytes());
    t.extend(be(&[1]));
    t.extend(u32::try_from(12 + region_list).unwrap().to_be_bytes());
    t.extend(be(&[axes, regions]));
    for _ in 0..regions {
        // Every region peaks at the far end of the first axis: nothing
        // at the default instance.
        t.extend(be(&[0, 0x4000, 0x4000]));
        t.extend(std::iter::repeat_n(0u8, (usize::from(axes) - 1) * 6));
    }
    t.extend(be(&[1, 0, regions]));
    t.extend((0..regions).flat_map(u16::to_be_bytes));
    t.extend(std::iter::repeat_n(1u8, usize::from(regions)));
    t
}

/// `lookups` `GPOS` single-adjustment lookups (aliasing one) whose value
/// record has four `VariationIndex` device tables.
fn variation_device_gpos(lookups: usize) -> Vec<u8> {
    let mut sub = be(&[1, 20, 0x00F0, 14, 14, 14, 14, 0, 0, 0x8000]);
    sub.extend(coverage(&[1]));
    layout_table(lookups, &aliased_lookup(1, 1, &sub), Some(b"kern"))
}

#[test]
fn variation_tables_cost_the_shaper_nothing() {
    // 16 lookups, each with four device tables whose deltas sum 63
    // regions over 64 axes: 16 384 characters took 3.1 s (12.4 s with 64
    // lookups) while the shaping face still had `fvar`.
    let static_tables = vec![(b"GPOS", variation_device_gpos(64))];
    let mut variable_tables = static_tables.clone();
    variable_tables.push((b"GDEF", gdef_with_variation_store(64, 63)));
    variable_tables.push((b"fvar", fvar_table(64)));
    let variable = mapped_font(3, &[(0x61, 1)], variable_tables);
    let font = font_of(variable.clone());
    let face = font.typeface_ref().shaping_face().expect("shaping face");
    assert!(!face.is_variable(), "the shaper sees no variation axes");
    assert!(face.tables().hvar.is_none() && face.tables().gvar.is_none());

    // The default instance, which is what is shaped, is what the shaper
    // makes of the complete font (it evaluates every delta to find
    // zero) ...
    let (glyphs, _) = shape_checked(&variable, &font, &"a".repeat(64));
    assert_eq!(glyphs.len(), 64);
    // ... and the same with and without the variation tables, at no
    // cost.
    let text = "a".repeat(16_384);
    let started = Instant::now();
    let glyphs = Shaper::new()
        .shape(&text, &font, TextDirection::Ltr, Script::LATIN, None)
        .expect("shaped")
        .remove(0)
        .glyphs;
    assert!(
        started.elapsed() < Duration::from_millis(500),
        "{:?}",
        started.elapsed()
    );
    let plain = font_of(mapped_font(3, &[(0x61, 1)], static_tables));
    let expected = Shaper::new()
        .shape(&text, &plain, TextDirection::Ltr, Script::LATIN, None)
        .expect("shaped");
    assert_eq!(ours(&glyphs), ours(&expected[0].glyphs));
    assert_eq!(glyphs.len(), 16_384);
}

// ---- 2, 11: mark attachment -------------------------------------------------

/// Glyph 1 (`a`) is a base, glyph 2 (`b`, U+0301) a mark attached to it
/// by `lookups` mark-to-base lookups (aliasing one).
fn mark_attachment_tables(lookups: usize) -> Vec<(&'static [u8; 4], Vec<u8>)> {
    let mut sub = be(&[1, 12, 18, 1, 24, 36]);
    sub.extend(coverage(&[2]));
    sub.extend(coverage(&[1]));
    sub.extend(be(&[1, 0, 6, 1, 0, 300, 1, 4, 1, 0, 500]));
    let gpos = layout_table(lookups, &aliased_lookup(4, 1, &sub), Some(b"mark"));
    let mut gdef = Vec::new();
    gdef.extend(0x0001_0000u32.to_be_bytes());
    gdef.extend(be(&[12, 0, 0, 0, 2, 1, 2, 2, 3]));
    vec![(b"GPOS", gpos), (b"GDEF", gdef)]
}

const MARK_CHARS: [(u32, u16); 3] = [(0x61, 1), (0x62, 2), (0x301, 2)];

#[test]
fn mark_attachment_work_is_bounded_per_chunk() {
    // Every mark flags the buffer back to its base: with one base and
    // 16 383 marks that was quadratic in the text (64 lookups: 3.4 s,
    // 512 lookups: 27 s).
    let data = mapped_font(3, &MARK_CHARS, mark_attachment_tables(64));
    let font = font_of(data.clone());
    let cost = font.typeface_ref().shape_cost(Some(*b"Latn"), false);
    assert_eq!(cost.refusal(), None);
    assert!(cost.attachments);
    assert!(cost.span >= 64, "one range operation per lookup: {cost:?}");

    let text = format!("a{}", "b".repeat(16_383));
    let started = Instant::now();
    let (glyphs, chunks) = shape_checked(&data, &font, &text);
    assert!(
        started.elapsed() < Duration::from_millis(1500),
        "{:?}",
        started.elapsed()
    );
    assert_eq!(glyphs.len(), 16_384);
    assert!(chunks.len() > 8 && chunks.iter().all(|chunk| chunk.shaped));
    assert_chunks_within_plan(&cost, &text, &chunks);
    // Quadratic work is bounded by the chunk, not the text: the range
    // operations of all chunks together stay linear in the text.
    let spanned: u64 = chunks
        .iter()
        .map(|c| c.max_glyphs * c.max_glyphs * cost.span)
        .sum();
    assert!(spanned <= 16_384 * 8 * MAX_SHAPE_UNIT_WORK, "{spanned}");
}

/// Run `f` and return how many panics started on this thread meanwhile
/// (caught or not).
fn panics_during<R>(f: impl FnOnce() -> R) -> (R, usize) {
    use std::sync::atomic::{AtomicUsize, Ordering};
    static PANICS: AtomicUsize = AtomicUsize::new(0);
    static HOOK: std::sync::Once = std::sync::Once::new();
    static WATCHING: std::sync::Mutex<()> = std::sync::Mutex::new(());
    thread_local! {
        static WATCHED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    }
    HOOK.call_once(|| {
        let previous = std::panic::take_hook();
        std::panic::set_hook(Box::new(move |info| {
            if WATCHED.with(std::cell::Cell::get) {
                PANICS.fetch_add(1, Ordering::SeqCst);
            }
            previous(info);
        }));
    });
    // One watcher at a time.
    let _guard = WATCHING
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let before = PANICS.load(Ordering::SeqCst);
    WATCHED.with(|watched| watched.set(true));
    let result = f();
    WATCHED.with(|watched| watched.set(false));
    (result, PANICS.load(Ordering::SeqCst) - before)
}

#[test]
fn attachment_offsets_stay_within_sixteen_bits() {
    // `ccmp` makes five marks of every mark: 16 384 characters became
    // 81 916 glyphs in one buffer, the 16-bit offset of a mark to its
    // base wrapped, and an assertion in the shaper fired.
    let mut multiple = be(&[1, 8, 1, 14]);
    multiple.extend(coverage(&[2]));
    multiple.extend(be(&[5, 2, 2, 2, 2, 2]));
    let mut tables = mark_attachment_tables(1);
    tables.push((
        b"GSUB",
        layout_table(1, &aliased_lookup(2, 1, &multiple), Some(b"ccmp")),
    ));
    let data = mapped_font(3, &MARK_CHARS, tables);
    let font = font_of(data.clone());
    let cost = font.typeface_ref().shape_cost(Some(*b"Latn"), false);
    assert_eq!(cost.growth, 5);
    assert_eq!(
        font.typeface_ref()
            .shape_glyph_growth(Some(*b"Latn"), false, 2),
        5
    );
    assert_eq!(
        font.typeface_ref()
            .shape_glyph_growth(Some(*b"Latn"), false, 1),
        1
    );

    let text = format!("a{}", "b".repeat(16_383));
    let ((glyphs, chunks), panics) = panics_during(|| shape_checked(&data, &font, &text));
    assert_eq!(panics, 0, "nothing for the panic guard to catch");
    assert_eq!(glyphs.len(), 1 + 16_383 * 5);
    assert!(
        chunks
            .iter()
            .all(|c| c.shaped && c.max_glyphs <= MAX_CHUNK_GLYPHS)
    );
}

// ---- 3: morx ----------------------------------------------------------------

/// `morx` with `subtables` contextual subtables (aliasing nothing: each
/// is a copy) that mark glyph 1 and substitute it for itself.
fn morx_contextual(subtables: u32) -> Vec<u8> {
    let mut body = Vec::new();
    for v in [5u32, 20, 28, 58, 82] {
        body.extend(v.to_be_bytes());
    }
    body.extend(be(&[8, 1, 1, 4]));
    body.extend(be(&[2, 2, 2, 2, 0, 2, 2, 2, 2, 0, 2, 2, 2, 2, 1]));
    body.extend(be(&[
        2, 0x8000, 0xFFFF, 0xFFFF, 2, 0, 0, 0xFFFF, 0, 0, 0xFFFF, 0xFFFF,
    ]));
    body.extend(4u32.to_be_bytes());
    body.extend(be(&[8, 1, 1, 1]));
    body.resize(body.len().next_multiple_of(4), 0);
    let mut sub = Vec::new();
    for v in [12 + u32::try_from(body.len()).unwrap(), 1, 1] {
        sub.extend(v.to_be_bytes());
    }
    sub.extend(&body);
    let mut t = be(&[2, 0]);
    for v in [
        1,
        1,
        16 + u32::try_from(sub.len()).unwrap() * subtables,
        0,
        subtables,
    ] {
        t.extend(v.to_be_bytes());
    }
    for _ in 0..subtables {
        t.extend(&sub);
    }
    t
}

#[test]
fn morx_contextual_work_is_bounded_per_chunk() {
    // Each contextual subtable flags the buffer from the marked glyph to
    // the current one, for every glyph: 256 subtables took 13.5 s for
    // 16 384 characters.
    let data = mapped_font(3, &[(0x61, 1)], vec![(b"morx", morx_contextual(256))]);
    let font = font_of(data.clone());
    let cost = font.typeface_ref().shape_cost(Some(*b"Latn"), false);
    assert_eq!(cost.refusal(), None);
    assert!(cost.state_machines);
    assert!(
        cost.span >= 256,
        "one range operation per subtable: {cost:?}"
    );

    let text = "a".repeat(16_384);
    let started = Instant::now();
    let (glyphs, chunks) = shape_checked(&data, &font, &text);
    assert!(
        started.elapsed() < Duration::from_secs(4),
        "{:?}",
        started.elapsed()
    );
    assert_eq!(glyphs.len(), 16_384);
    assert!(chunks.len() > 16, "{}", chunks.len());
    assert_chunks_within_plan(&cost, &text, &chunks);
}

// ---- 4: growth --------------------------------------------------------------

/// `GSUB` whose `liga` feature applies `doublings` lookups aliasing
/// `a -> a a` and then `singles` lookups aliasing `a -> a`.
fn doubling_gsub(doublings: usize, singles: usize) -> Vec<u8> {
    let mut multiple = be(&[1, 8, 1, 14]);
    multiple.extend(coverage(&[1]));
    multiple.extend(be(&[2, 1, 1]));
    let double = aliased_lookup(2, 1, &multiple);
    let single = aliased_lookup(1, 1, &single_subst(&[1]));
    let lookups: Vec<Vec<u8>> = std::iter::repeat_n(double, doublings)
        .chain(std::iter::repeat_n(single, singles))
        .collect();
    layout_table_of(&lookups, *b"liga")
}

#[test]
fn the_stretch_feature_is_hidden_from_the_shaper() {
    // `stch`: beh -> beh beh. The Arabic shaper then repeats the second
    // glyph until the cluster's advance is filled — a count taken from
    // `hmtx`, which no substitution analysis can bound.
    let mut multiple = be(&[1, 8, 1, 14]);
    multiple.extend(coverage(&[1]));
    multiple.extend(be(&[2, 1, 1]));
    let gsub = layout_table_of(&[aliased_lookup(2, 1, &multiple)], *b"stch");
    let data = mapped_font(3, &[(0x628, 1), (0x644, 2)], vec![(b"GSUB", gsub.clone())]);

    // The shaper itself applies the feature to the unmodified font.
    let face = rustybuzz::Face::from_slice(&data, 0).unwrap();
    let mut buffer = rustybuzz::UnicodeBuffer::new();
    buffer.push_str("\u{628}\u{644}");
    assert!(rustybuzz::shape(&face, &[], buffer).len() > 2);

    // Through this crate the feature does not exist: one glyph per
    // character, however long the text.
    let font = font_of(data);
    let text = "\u{628}\u{644} ".repeat(2000);
    let runs = Shaper::new().shape_auto(&text, &font).expect("shaped");
    let glyphs: usize = runs.iter().map(|run| run.glyphs.len()).sum();
    assert_eq!(glyphs, text.chars().count());

    // Only `stch` records are renamed, in place; other tables are left
    // alone.
    let patched = crate::typeface::layout_without_stch(&gsub).expect("has stch");
    assert_eq!(patched.len(), gsub.len());
    assert!(!patched.windows(4).any(|w| w == b"stch"));
    assert!(patched.windows(4).any(|w| w == b"stcg"));
    let differing = patched.iter().zip(&gsub).filter(|(a, b)| a != b).count();
    assert_eq!(differing, 1);
    let liga = layout_table_of(&[aliased_lookup(2, 1, &multiple)], *b"liga");
    assert!(crate::typeface::layout_without_stch(&liga).is_none());
    assert!(crate::typeface::layout_without_stch(&[0, 1, 0, 0, 0, 10]).is_none());
}

#[test]
fn the_stretch_feature_is_hidden_in_gpos_too() {
    // The shaper takes the `stch` mask from GSUB *or* GPOS, and then
    // stretches whatever an earlier stage multiplied: here `rtla` makes
    // beh -> beh beh, and a GPOS feature merely tagged `stch` used to
    // switch the stretch step on.
    let mut multiple = be(&[1, 8, 1, 14]);
    multiple.extend(coverage(&[1]));
    multiple.extend(be(&[2, 1, 1]));
    let gsub = layout_table_of(&[aliased_lookup(2, 1, &multiple)], *b"rtla");
    let mut single_pos = be(&[1, 6, 0]);
    single_pos.extend(coverage(&[1]));
    let gpos = layout_table_of(&[aliased_lookup(1, 1, &single_pos)], *b"stch");
    let cmap = [(0x628, 1), (0x627, 2)];
    let hostile = mapped_font(
        3,
        &cmap,
        vec![(b"GSUB", gsub.clone()), (b"GPOS", gpos.clone())],
    );
    let plain = mapped_font(3, &cmap, vec![(b"GSUB", gsub)]);
    assert!(crate::typeface::layout_without_stch(&gpos).is_some());

    let text = format!("{}{}", '\u{628}', "\u{627}".repeat(100));
    let count = |data: Vec<u8>| -> usize {
        let font = font_of(data);
        Shaper::new()
            .shape_auto(&text, &font)
            .expect("shaped")
            .iter()
            .map(|run| run.glyphs.len())
            .sum()
    };
    // Exactly what the font without the GPOS table shapes to: the one
    // doubled beh, nothing stretched.
    assert_eq!(count(hostile), count(plain));
}

#[test]
fn the_cost_model_reads_the_tables_the_shaper_is_shown() {
    // Analysing a font gives the same result as analysing the font whose
    // layout tables were renamed beforehand: the model works on the
    // patched bytes, so a layout in which the renamed byte is shared with
    // another structure cannot make the two disagree.
    let mut multiple = be(&[1, 8, 1, 14]);
    multiple.extend(coverage(&[1]));
    multiple.extend(be(&[2, 1, 1]));
    let original = layout_table_of(&[aliased_lookup(2, 1, &multiple)], *b"stch");
    let renamed = crate::typeface::layout_without_stch(&original).expect("has stch");
    assert_eq!(
        &*crate::typeface::shaper_layout_table(&original),
        renamed.as_slice()
    );
    assert_eq!(
        &*crate::typeface::shaper_layout_table(&renamed),
        renamed.as_slice()
    );
    let stats = |table: Vec<u8>, tag: &'static [u8; 4]| {
        let font = font_of(mapped_font(3, &[(0x628, 1)], vec![(tag, table)]));
        let typeface = font.typeface_ref();
        (
            format!("{:?}", typeface.layout_budget()),
            format!("{:?}", typeface.shape_cost(Some(*b"Arab"), false)),
        )
    };
    for tag in [b"GSUB", b"GPOS"] {
        assert_eq!(stats(original.clone(), tag), stats(renamed.clone(), tag));
    }
}

#[test]
fn superscript_digits_count_the_dotted_circle_the_indic_shapers_add() {
    // U+00B2, U+00B3, U+2074 and U+2082..=U+2084 are syllable modifiers
    // to the Indic, Myanmar and USE shapers: on their own they are given
    // a dotted circle, so each can become two glyphs.
    for c in [
        '\u{B2}', '\u{B3}', '\u{2074}', '\u{2082}', '\u{2083}', '\u{2084}',
    ] {
        assert_eq!(crate::shaper::input_units_for_test(c), 2, "{c:?}");
    }
    assert_eq!(crate::shaper::input_units_for_test('\u{B9}'), 1);

    // With a real Devanagari font (when installed), a formula in Hindi
    // text is shaped like the shaper does it — it used to lose shaping.
    let path = "/usr/share/fonts/truetype/noto/NotoSansDevanagari-Regular.ttf";
    let Ok(data) = std::fs::read(path) else {
        return;
    };
    let text = "\u{915}: x\u{B2} + y\u{B2} = z\u{B2}";
    let face = rustybuzz::Face::from_slice(&data, 0).unwrap();
    let mut buffer = rustybuzz::UnicodeBuffer::new();
    buffer.push_str(text);
    let raw = rustybuzz::shape(&face, &[], buffer);
    let font = font_of(data.clone());
    let runs = Shaper::new().shape_auto(text, &font).expect("shaped");
    let ours: Vec<u32> = runs
        .iter()
        .flat_map(|run| run.glyphs.iter().map(|g| u32::from(g.glyph_id.0)))
        .collect();
    let theirs: Vec<u32> = raw.glyph_infos().iter().map(|i| i.glyph_id).collect();
    assert_eq!(ours, theirs);
}

#[test]
fn chained_multiple_substitutions_are_counted_through() {
    // Five lookups doubling the buffer make 32 glyphs of one character,
    // not 2.
    let data = mapped_font(3, &[(0x61, 1)], vec![(b"GSUB", doubling_gsub(5, 0))]);
    let font = font_of(data.clone());
    let cost = font.typeface_ref().shape_cost(Some(*b"Latn"), false);
    assert_eq!((cost.refusal(), cost.growth), (None, 32));
    let text = "a".repeat(2000);
    let (glyphs, chunks) = shape_checked(&data, &font, &text);
    assert_eq!(glyphs.len(), 64_000);
    assert!(
        chunks
            .iter()
            .all(|c| c.shaped && c.max_glyphs <= MAX_CHUNK_GLYPHS)
    );
    assert_chunks_within_plan(&cost, &text, &chunks);

    // With 2000 more lookups running over the 32 glyphs of every
    // character (7.2 s for 16 384 characters), a character costs 130 000
    // units: still shaped, one or two characters per chunk, until the
    // default budget's ceiling — after which the rest is laid out
    // unshaped, in bounded time.
    let font = font_of(mapped_font(
        3,
        &[(0x61, 1)],
        vec![(b"GSUB", doubling_gsub(5, 2000))],
    ));
    let cost = font.typeface_ref().shape_cost(Some(*b"Latn"), false);
    assert_eq!((cost.refusal(), cost.growth), (None, 32));
    assert!(32 * cost.lin > MAX_SHAPE_UNIT_WORK / 8);
    let started = Instant::now();
    let text = "a".repeat(16_384);
    let shaper = Shaper::new();
    let mut budget = crate::ShapeBudget::for_text(&text);
    let runs = shaper
        .shape_with_budget(
            &text,
            &font,
            TextDirection::Ltr,
            Script::LATIN,
            None,
            &mut budget,
        )
        .expect("laid out");
    assert!(budget.was_exceeded());
    let glyphs = runs[0].glyphs.len();
    assert!(
        (16_384 + 31 * 2000..16_384 * 32).contains(&glyphs),
        "{glyphs}"
    );
    assert!(
        started.elapsed() < Duration::from_secs(6),
        "{:?}",
        started.elapsed()
    );

    // A lookup that feeds itself through a contextual rule has no bound
    // at all and is refused as a plan.
    let font = font_of(mapped_font(
        3,
        &[(0x61, 1)],
        vec![(b"GSUB", doubling_gsub(9, 0))],
    ));
    assert_eq!(
        font.typeface_ref()
            .shape_cost(Some(*b"Latn"), false)
            .refusal(),
        Some(PlanRefusal::Growth)
    );
}

// ---- 8: long ordinary text --------------------------------------------------

#[test]
fn long_paragraphs_are_shaped_completely() {
    // 300 single substitutions under `liga` (the weight of a heavy text
    // font) and `A -> B` under `ccmp`: every `A` of a 50 000-character
    // paragraph must come out as glyph 2, by all three ways of laying a
    // paragraph out. One absolute budget per paragraph used to stop
    // after some thousand characters.
    let heavy = aliased_lookup(1, 1, &single_subst(&[3]));
    let mut lookups = vec![aliased_lookup(1, 1, &be(&[1, 6, 1, 1, 1, 1]))];
    lookups.extend(std::iter::repeat_n(heavy, 300));
    let gsub = layout_table_of(&lookups, *b"ccmp");
    let data = mapped_font(4, &[(0x20, 3), (0x41, 1)], vec![(b"GSUB", gsub)]);
    let font = font_of(data);
    let cost = font.typeface_ref().shape_cost(Some(*b"Latn"), false);
    assert_eq!(cost.refusal(), None);
    assert!(cost.lin >= 600, "{cost:?}");

    let text = "AAAAA ".repeat(50_000 / 6);
    let letters = text.chars().filter(|&c| c == 'A').count();
    let shaper = Shaper::new();
    let started = Instant::now();
    let substituted = |glyphs: &mut dyn Iterator<Item = u16>| glyphs.filter(|&g| g == 2).count();

    let runs = shaper.shape_auto(&text, &font).expect("shaped");
    assert_eq!(
        substituted(&mut runs[0].glyphs.iter().map(|g| g.glyph_id.0)),
        letters
    );

    let layout = ParagraphLayout::layout(&text, &font, 1.0e12, &shaper).expect("laid out");
    let mut ids = layout
        .lines
        .iter()
        .flat_map(|line| &line.runs)
        .flat_map(|run| &run.glyphs)
        .map(|g| g.glyph_id.0);
    assert_eq!(substituted(&mut ids), letters);

    let mut builder = ParagraphBuilder::new(ParagraphStyle::default());
    builder.push_style(&TextStyle {
        font: font.clone(),
        ..TextStyle::default()
    });
    builder.add_text(&text);
    let mut paragraph = builder.build();
    paragraph.layout(f32::INFINITY);
    let mut ids = paragraph
        .lines()
        .iter()
        .flat_map(|line| &line.fragments)
        .flat_map(|fragment| &fragment.glyphs)
        .copied();
    assert_eq!(substituted(&mut ids), letters);
    assert!(
        started.elapsed() < Duration::from_secs(3),
        "{:?}",
        started.elapsed()
    );

    // A single 200 000-character word is shaped too, in chunks.
    let word = "A".repeat(200_000);
    let runs = shaper.shape_auto(&word, &font).expect("shaped");
    assert_eq!(
        substituted(&mut runs[0].glyphs.iter().map(|g| g.glyph_id.0)),
        200_000
    );
    assert!(
        shaper
            .chunks(&word, &font, Script::LATIN, None)
            .unwrap()
            .len()
            > 40
    );
}

// ---- 10: Indic syllables ----------------------------------------------------

#[test]
fn indic_syllables_never_outgrow_the_shapers_counter() {
    // The Indic shaper numbers the glyphs of a syllable in eight bits
    // and unwraps the conversion: a syllable of more than 256 glyphs
    // panicked in release builds, from text alone.
    let mut gsub = layout_table(1, &aliased_lookup(1, 1, &single_subst(&[4])), Some(b"akhn"));
    let script_tag = gsub.windows(4).position(|w| w == b"DFLT").unwrap();
    gsub[script_tag..script_tag + 4].copy_from_slice(b"dev2");
    let data = mapped_font(
        5,
        &[(0x915, 1), (0x93F, 2), (0x94D, 3), (0x25CC, 4)],
        vec![(b"GSUB", gsub)],
    );
    let font = font_of(data);
    let cost = font.typeface_ref().shape_cost(Some(*b"Deva"), false);
    assert!(cost.indic);
    assert_eq!(cost.glyph_limit(), MAX_INDIC_CHUNK_GLYPHS);

    let shaper = Shaper::new();
    for text in [
        format!("\u{915}{}", "\u{93F}".repeat(256)),
        "\u{915}\u{94D}".repeat(129),
        "\u{915}\u{94D}".repeat(8192),
        format!("\u{915}{}", "\u{93F}".repeat(16_383)),
        "\u{94D}".repeat(4096),
    ] {
        let (runs, panics) = panics_during(|| shaper.shape_auto(&text, &font));
        assert_eq!(
            panics,
            0,
            "no panic at all for {} characters",
            text.chars().count()
        );
        let runs = runs.expect("shaped");
        assert!(runs[0].glyphs.len() >= text.chars().count());
        let chunks = shaper.chunks(&text, &font, Script::COMMON, None).unwrap();
        for chunk in &chunks {
            assert!(
                chunk.shaped && chunk.max_glyphs <= MAX_INDIC_CHUNK_GLYPHS,
                "{chunk:?}"
            );
        }
    }
    // A chunk does not end between a virama and the consonant after it.
    let text = "\u{915}\u{94D}\u{915}".repeat(2000);
    let chunks = shaper.chunks(&text, &font, Script::COMMON, None).unwrap();
    assert!(chunks.len() > 20);
    for chunk in &chunks {
        assert!(!text[chunk.range.clone()].ends_with('\u{94D}'), "{chunk:?}");
    }
}

// ---- chunking ---------------------------------------------------------------

#[test]
fn chunks_end_at_whitespace_then_clusters_and_run_in_visual_order() {
    // 2000 lookups: about four characters per unit of allowance, so a
    // chunk is short enough to see where it ends.
    let lookups = vec![aliased_lookup(1, 1, &single_subst(&[1])); 2000];
    let mut tables = vec![(b"GSUB", layout_table_of(&lookups, *b"ccmp"))];
    tables.extend(mark_attachment_tables(2000));
    let chars = [(0x20, 0), (0x61, 1), (0x301, 2), (0x5D0, 1)];
    let font = font_of(mapped_font(3, &chars, tables));
    let shaper = Shaper::new();
    let cost = font.typeface_ref().shape_cost(Some(*b"Latn"), false);
    assert_eq!(cost.refusal(), None, "{cost:?}");

    // Words: every chunk but the last ends after a space.
    let text = "aaa aaaa aa ".repeat(400);
    let chunks = shaper.chunks(&text, &font, Script::LATIN, None).unwrap();
    assert!(chunks.len() > 4, "{}", chunks.len());
    for chunk in &chunks[..chunks.len() - 1] {
        assert!(text[chunk.range.clone()].ends_with(' '), "{chunk:?}");
    }
    // No space: chunks end between grapheme clusters, never between a
    // base and its mark.
    let text = "a\u{301}".repeat(3000);
    let chunks = shaper.chunks(&text, &font, Script::LATIN, None).unwrap();
    assert!(chunks.len() > 4, "{}", chunks.len());
    for chunk in &chunks {
        assert!(text[chunk.range.clone()].starts_with('a'), "{chunk:?}");
        assert!(text[chunk.range.clone()].ends_with('\u{301}'), "{chunk:?}");
    }
    // Clusters are byte offsets into the whole text, ascending for
    // left-to-right text and descending for right-to-left text.
    let runs = shaper.shape_auto(&text, &font).unwrap();
    let clusters: Vec<u32> = runs[0].glyphs.iter().map(|g| g.cluster).collect();
    assert!(clusters.is_sorted());
    assert_eq!(
        clusters.last().copied(),
        Some(u32::try_from(text.len() - 3).unwrap())
    );
    let hebrew = "\u{5D0}".repeat(6000);
    let runs = shaper.shape_auto(&hebrew, &font).unwrap();
    assert!(
        shaper
            .chunks(&hebrew, &font, Script::HEBREW, None)
            .unwrap()
            .len()
            > 1
    );
    let clusters: Vec<u32> = runs[0].glyphs.iter().map(|g| g.cluster).collect();
    assert_eq!(clusters.len(), 6000);
    assert!(clusters.windows(2).all(|w| w[0] > w[1]), "visual order");

    // U+070F is never handed to the shaper.
    let text = "aa\u{70F}aa";
    let chunks = shaper.chunks(text, &font, Script::LATIN, None).unwrap();
    let unshaped: Vec<&str> = chunks
        .iter()
        .filter(|c| !c.shaped)
        .map(|c| &text[c.range.clone()])
        .collect();
    assert_eq!(unshaped, ["\u{70F}"]);
    assert_eq!(shaper.shape_auto(text, &font).unwrap()[0].glyphs.len(), 5);
}

// ---- the plan model against the shaper ---------------------------------------

#[test]
fn requested_feature_tags_cover_what_the_shaper_applies() {
    // A font with one feature of each tag (substituting `a` by glyph 2)
    // under each script: whatever the shaper applies must be a feature
    // the cost model selects — it then shows in the plan's cost.
    const TAGS: &[&[u8; 4]] = &[
        b"aalt", b"abvf", b"abvm", b"abvs", b"afrc", b"akhn", b"blwf", b"blwm", b"blws", b"calt",
        b"case", b"ccmp", b"cfar", b"chws", b"cjct", b"clig", b"cpct", b"cpsp", b"cswh", b"curs",
        b"c2pc", b"c2sc", b"dist", b"dlig", b"dnom", b"dtls", b"expt", b"falt", b"fin2", b"fin3",
        b"fina", b"flac", b"frac", b"fwid", b"half", b"haln", b"halt", b"hist", b"hkna", b"hlig",
        b"hngl", b"hojo", b"hwid", b"init", b"isol", b"ital", b"jalt", b"jp78", b"jp83", b"jp90",
        b"jp04", b"kern", b"lfbd", b"liga", b"ljmo", b"lnum", b"locl", b"ltra", b"ltrm", b"mark",
        b"med2", b"medi", b"mgrk", b"mkmk", b"mset", b"nalt", b"nlck", b"nukt", b"numr", b"onum",
        b"opbd", b"ordn", b"ornm", b"palt", b"pcap", b"pkna", b"pnum", b"pref", b"pres", b"pstf",
        b"psts", b"pwid", b"qwid", b"rand", b"rclt", b"rkrf", b"rlig", b"rphf", b"rtbd", b"rtla",
        b"rtlm", b"ruby", b"rvrn", b"salt", b"sinf", b"size", b"smcp", b"smpl", b"ss01", b"ss02",
        b"ssty", b"stch", b"subs", b"sups", b"swsh", b"titl", b"tjmo", b"tnam", b"tnum", b"trad",
        b"twid", b"unic", b"valt", b"vatu", b"vchw", b"vert", b"vhal", b"vjmo", b"vkna", b"vkrn",
        b"vpal", b"vrt2", b"vrtr", b"zero", b"cv01", b"Harf", b"HARF", b"Buzz", b"BUZZ", b"trak",
    ];
    // OpenType script tag in the font, the script shaped as, a letter.
    let scripts: [(&[u8; 4], Script, char); 9] = [
        (b"DFLT", Script::LATIN, 'a'),
        (b"latn", Script::LATIN, 'a'),
        (b"arab", Script::ARABIC, '\u{628}'),
        (b"hebr", Script::HEBREW, '\u{5D0}'),
        (b"dev2", Script(*b"Deva"), '\u{915}'),
        (b"khmr", Script(*b"Khmr"), '\u{1780}'),
        (b"mym2", Script(*b"Mymr"), '\u{1000}'),
        (b"tibt", Script(*b"Tibt"), '\u{F40}'),
        (b"hang", Script::HANGUL, '\u{1100}'),
    ];
    let mut applied = 0;
    for tag in TAGS {
        for &(script_tag, script, letter) in &scripts {
            let mut gsub = layout_table(
                1,
                &aliased_lookup(1, 1, &be(&[1, 6, 1, 1, 1, 1])),
                Some(tag),
            );
            let at = gsub.windows(4).position(|w| w == b"DFLT").unwrap();
            gsub[at..at + 4].copy_from_slice(script_tag);
            let font = font_of(mapped_font(
                3,
                &[(u32::from(letter), 1)],
                vec![(b"GSUB", gsub)],
            ));
            let iso = script.0;
            let cost = font.typeface_ref().shape_cost(Some(iso), false);
            for direction in [TextDirection::Ltr, TextDirection::Rtl] {
                let text: String = std::iter::repeat_n(letter, 3).collect();
                let runs = Shaper::new()
                    .shape(&text, &font, direction, script, None)
                    .expect("shaped");
                if runs[0].glyphs.iter().any(|g| g.glyph_id.0 == 2) {
                    applied += 1;
                    let tag = String::from_utf8_lossy(*tag);
                    // 64 for the shaper itself, 2 for the lookup.
                    assert!(cost.lin >= 66, "{tag} under {script:?}: {cost:?}");
                }
            }
        }
    }
    assert!(applied > 100, "the probe font does get shaped: {applied}");
}

#[test]
fn faces_and_plans_are_built_once_per_typeface() {
    use crate::typeface::counters::{FACE_PARSES, SHAPE_PLANS, SHAPING_FACES};
    let counts = || (FACE_PARSES.get(), SHAPING_FACES.get(), SHAPE_PLANS.get());
    let glyphs = vec![triangle(); 4];
    let (glyf, loca) = glyf_and_loca_of(&glyphs);
    let mut tables = truetype_tables(glyf, loca, 4);
    tables.push((
        b"cmap",
        crate::test_fonts::cmap_table(&[(0x20, 3), (0x41, 1), (0x42, 2)]),
    ));
    let before = counts();
    let typeface = Typeface::from_data(build_sfnt(&tables)).unwrap();
    let font = Font::new(Arc::new(typeface.clone()), 1000.0);
    let text = "AB BA ".repeat(5000);
    let _ = font.measure_text(&text);
    let _ = font.text_to_glyphs(&text);
    let _ = font.text_path(&text[..600]);
    let shaper = Shaper::new();
    assert!(ParagraphLayout::layout(&text, &font, 1.0e9, &shaper).is_some());
    assert!(shaper.shape_auto(&text, &font).is_some());
    let clone = Font::new(Arc::new(typeface), 12.0);
    assert!(shaper.shape_auto("AB", &clone).is_some());
    let after = counts();
    assert_eq!(after.0 - before.0, 1, "one parse of the font");
    assert_eq!(after.1 - before.1, 1, "one shaping face");
    // Words (Latin) and the spaces between them (no script).
    assert_eq!(
        after.2 - before.2,
        2,
        "one plan per direction, script and language"
    );
}

// ---- budgets: the cap, the ceiling, trust ------------------------------------

/// `A -> B`, then `lookups` single substitutions that apply to `B`: what
/// is shaped comes out as glyph 2, and every glyph costs every lookup.
fn heavy_font(lookups: usize) -> Vec<u8> {
    let first = aliased_lookup(1, 1, &be(&[1, 6, 1, 1, 1, 1]));
    let rest = aliased_lookup(1, 1, &single_subst(&[2]));
    mapped_font(
        4,
        &[(0x20, 3), (0x41, 1)],
        vec![(
            b"GSUB",
            two_lookup_gsub(&first, 1, &rest, lookups, *b"ccmp"),
        )],
    )
}

/// `GSUB` whose one feature applies `firsts` lookups aliasing `first`
/// and then `rests` lookups aliasing `rest`.
fn two_lookup_gsub(
    first: &[u8],
    firsts: usize,
    rest: &[u8],
    rests: usize,
    tag: [u8; 4],
) -> Vec<u8> {
    let count = firsts + rests;
    let mut t = layout_table(count, rest, Some(&tag));
    let offsets_at = t.len() - rest.len() - 2 * count;
    let offset = u16::try_from(t.len() - (offsets_at - 2)).unwrap();
    for i in 0..firsts {
        t[offsets_at + 2 * i..offsets_at + 2 * i + 2].copy_from_slice(&offset.to_be_bytes());
    }
    t.extend_from_slice(first);
    t
}

fn shaped_count(runs: &[crate::ShapedRun]) -> usize {
    runs.iter()
        .flat_map(|run| &run.glyphs)
        .filter(|glyph| glyph.glyph_id.0 == 2)
        .count()
}

#[test]
fn a_plan_just_under_the_cap_is_shaped_by_default() {
    // Four doublings and 16 000 lookups over the sixteen glyphs each
    // character becomes: 513 000 units per character, ten times the
    // heaviest real plan (Noto Nastaliq Urdu: 55 000 for a sentence)
    // and just under `MAX_SHAPE_UNIT_WORK`.
    let mut multiple = be(&[1, 8, 1, 14]);
    multiple.extend(coverage(&[1]));
    multiple.extend(be(&[2, 1, 1]));
    let gsub = two_lookup_gsub(
        &aliased_lookup(2, 1, &multiple),
        4,
        &aliased_lookup(1, 1, &single_subst(&[1])),
        16_000,
        *b"liga",
    );
    let data = mapped_font(3, &[(0x61, 1)], vec![(b"GSUB", gsub)]);
    let font = font_of(data);
    let cost = font.typeface_ref().shape_cost(Some(*b"Latn"), false);
    assert_eq!((cost.refusal(), cost.growth), (None, 16));
    let per_character = cost.glyph_work(1, 16);
    assert!(
        (MAX_SHAPE_UNIT_WORK * 9 / 10..=MAX_SHAPE_UNIT_WORK).contains(&per_character),
        "{per_character}"
    );
    let text = "a".repeat(200);
    let shaper = Shaper::new();
    let started = Instant::now();
    let runs = shaper.shape_auto(&text, &font).expect("shaped");
    assert_eq!(runs[0].glyphs.len(), 3200);
    let chunks = shaper.chunks(&text, &font, Script::LATIN, None).unwrap();
    assert!(chunks.iter().all(|chunk| chunk.shaped));
    assert!(
        started.elapsed() < Duration::from_secs(3),
        "{:?}",
        started.elapsed()
    );
}

#[test]
fn noto_nastaliq_urdu_is_shaped_like_the_shaper_does() {
    // The heaviest plan of the font corpus; skipped where the font is
    // not installed.
    let path = "/usr/share/fonts/truetype/noto/NotoNastaliqUrdu-Regular.ttf";
    let Ok(data) = std::fs::read(path) else {
        return;
    };
    let font = font_of(data.clone());
    let text = "\u{628}\u{633}\u{645} \u{627}\u{644}\u{644}\u{647} \u{622}\u{628} \u{627}\u{644}\u{631}\u{62D}\u{645}\u{646}";
    let shaper = Shaper::new();
    let chunks = shaper
        .chunks(text, &font, Script::ARABIC, None)
        .expect("chunks");
    assert_eq!(
        chunks.len(),
        1,
        "a sentence is one shaping call: {chunks:?}"
    );
    assert!(chunks[0].shaped);
    let runs = shaper.shape_auto(text, &font).expect("shaped");
    let face = rustybuzz::Face::from_slice(&data, 0).unwrap();
    let mut buffer = rustybuzz::UnicodeBuffer::new();
    buffer.push_str(text);
    buffer.set_direction(rustybuzz::Direction::RightToLeft);
    let raw = rustybuzz::shape(&face, &[], buffer);
    let expected: Vec<(u32, u32, i32)> = raw
        .glyph_infos()
        .iter()
        .zip(raw.glyph_positions())
        .map(|(info, pos)| (info.glyph_id, info.cluster, pos.x_advance))
        .collect();
    let scale = 1000.0 / f32::from(u16::try_from(face.units_per_em()).unwrap());
    #[allow(clippy::cast_possible_truncation, reason = "font units")]
    let got: Vec<(u32, u32, i32)> = runs[0]
        .glyphs
        .iter()
        .map(|g| {
            (
                u32::from(g.glyph_id.0),
                g.cluster,
                (g.x_advance / scale).round() as i32,
            )
        })
        .collect();
    assert_eq!(got, expected);
    assert!(got.len() > 12);
}

#[test]
#[allow(
    clippy::too_many_lines,
    reason = "one font and one text through every budget"
)]
fn the_default_budget_has_a_ceiling_and_trust_lifts_it() {
    // 16 000 lookups at every glyph: about 40 000 units per character,
    // so the default budget's ceiling is reached after some 20 000
    // characters.
    let data = heavy_font(16_000);
    let typeface = Typeface::from_data(data.clone()).expect("admitted");
    let font = Font::new(Arc::new(typeface.clone()), 1000.0);
    let cost = typeface.shape_cost(Some(*b"Latn"), false);
    assert_eq!(cost.refusal(), None);
    let text = "A".repeat(24_000);
    let shaper = Shaper::new();
    let chunks = shaper.chunks(&text, &font, Script::LATIN, None).unwrap();
    let work: u64 = chunks
        .iter()
        .map(|c| cost.chunk_work(c.units, c.max_glyphs))
        .sum();
    assert!(
        work > MAX_TEXT_SHAPE_WORK && work < 2 * MAX_TEXT_SHAPE_WORK,
        "{work}"
    );

    // Untrusted — what every constructor gives: shaping stops at the
    // ceiling, the rest of the text is laid out unshaped, and the call
    // takes what the ceiling stands for (about 2 s at the slowest
    // measured 2.6 ns per unit; this font is not the slowest).
    assert!(!typeface.is_trusted());
    let mut budget = crate::ShapeBudget::for_text(&text);
    assert_eq!(budget.remaining(), MAX_TEXT_SHAPE_WORK);
    let started = Instant::now();
    let runs = shaper
        .shape_with_budget(
            &text,
            &font,
            TextDirection::Ltr,
            Script::LATIN,
            None,
            &mut budget,
        )
        .expect("laid out");
    assert!(
        started.elapsed() < Duration::from_secs(6),
        "{:?}",
        started.elapsed()
    );
    assert!(budget.was_exceeded());
    assert_eq!(runs[0].glyphs.len(), 24_000, "the whole text is laid out");
    let shaped_chars = shaped_count(&runs);
    assert!(
        (12_000..23_000).contains(&shaped_chars),
        "{shaped_chars} characters shaped_chars"
    );
    assert_eq!(
        shaped_count(&shaper.shape_auto(&text, &font).unwrap()),
        shaped_chars
    );
    // Past the ceiling: one glyph per character, straight from `cmap`.
    let at = runs[0]
        .glyphs
        .iter()
        .position(|g| g.glyph_id.0 == 1)
        .unwrap();
    assert!(at >= 12_000);
    assert_eq!(runs[0].glyphs[at].cluster, u32::try_from(at).unwrap());

    // Trusted: the same call shapes everything, as the shaper itself
    // does chunk by chunk; a clone of the typeface shares the flag.
    let clone = typeface.clone();
    clone.set_trusted(true);
    assert!(typeface.is_trusted() && font.typeface_ref().is_trusted());
    let mut budget = crate::ShapeBudget::with_limit(0);
    let runs = shaper
        .shape_with_budget(
            &text,
            &font,
            TextDirection::Ltr,
            Script::LATIN,
            None,
            &mut budget,
        )
        .expect("shaped_chars");
    assert!(!budget.was_exceeded(), "a trusted typeface is not charged");
    assert_eq!(shaped_count(&runs), 24_000);
    let latin = rustybuzz::Script::from_iso15924_tag(ttf_parser::Tag::from_bytes(b"Latn"));
    for sample in [0, chunks.len() / 2, chunks.len() - 1] {
        let chunk = &chunks[sample..=sample];
        let expected = raw_in_chunks(&data, &text, latin, chunk);
        let got = ours(&runs[0].glyphs);
        let at = got.iter().position(|g| g.1 == expected[0].1).unwrap();
        assert_eq!(&got[at..at + expected.len()], &expected[..]);
    }
    assert_eq!(font.work_budget().remaining(), u64::MAX);
    assert_eq!(font.work_budget_for(&text).remaining(), u64::MAX);

    // Taking the trust back restores the default; so does every other
    // way of making a typeface.
    typeface.set_trusted(false);
    assert!(!clone.is_trusted());
    assert_eq!(font.work_budget(), crate::GlyphWorkBudget::new());
    assert_eq!(
        font.work_budget_for("ab"),
        crate::GlyphWorkBudget::for_text("ab")
    );
    assert!(!Typeface::from_data(data).unwrap().is_trusted());
    let dataless = Typeface::default_typeface();
    dataless.set_trusted(true);
    assert!(!dataless.is_trusted());
    // An explicit unlimited budget does what trust does, for one call.
    let mut unlimited = crate::ShapeBudget::unlimited();
    let short = "A".repeat(300);
    let runs = shaper
        .shape_with_budget(
            &short,
            &font,
            TextDirection::Ltr,
            Script::LATIN,
            None,
            &mut unlimited,
        )
        .unwrap();
    assert_eq!(shaped_count(&runs), 300);
    assert_eq!(
        crate::GlyphWorkBudget::for_glyphs(usize::MAX).remaining(),
        crate::MAX_TEXT_WORK_CEILING
    );
}

// =============================================================================
// Substitutions that hand a glyph on under another id
// =============================================================================

/// A `GSUB` of `k` chained-context lookups, the `i`-th covering only
/// glyph `1 + i` and comparing `b` backtrack glyphs (class 0: any) before
/// it matches, each followed by a Single substitution that turns every
/// glyph `g` of `1..=k` into `g + 1` (one `Lookup` table, `k` times in
/// the list). A buffer of glyph 1 is thereby walked through the coverage
/// of every one of the `k` heavy lookups, although each glyph id is in
/// the coverage of only one.
fn staggered_gsub(k: usize, b: usize) -> Vec<u8> {
    let w = |t: &mut Vec<u8>, values: &[usize]| {
        for &value in values {
            t.extend_from_slice(&u16::try_from(value).unwrap().to_be_bytes());
        }
    };
    let mut scripts = Vec::new();
    w(&mut scripts, &[1]);
    scripts.extend_from_slice(b"DFLT");
    w(&mut scripts, &[8, 4, 0, 0, 0xFFFF, 1, 0]);
    let mut features = Vec::new();
    w(&mut features, &[1]);
    features.extend_from_slice(b"liga");
    w(&mut features, &[8, 0, 2 * k]);
    w(&mut features, &(0..2 * k).collect::<Vec<_>>());

    // The lookup list: offsets, the Single lookup, the `k` chained
    // lookups (as Extension lookups, so that their subtables may lie
    // anywhere), the subtables, then what the subtables share.
    let single_at = 2 + 4 * k;
    let chained_at = |i: usize| single_at + 24 + 16 * i;
    let subtable_at = |i: usize| chained_at(k) + 20 * i;
    let shared_at = subtable_at(k);
    let mut list = Vec::new();
    w(&mut list, &[2 * k]);
    for i in 0..k {
        w(&mut list, &[chained_at(i), single_at]);
    }
    // Single format 1 over the range 1..=k, delta 1.
    w(&mut list, &[1, 0, 1, 8, 1, 6, 1, 2, 1, 1, k, 0]);
    for i in 0..k {
        w(&mut list, &[7, 0, 1, 8, 1, 6]);
        let offset = u32::try_from(subtable_at(i) - (chained_at(i) + 8)).unwrap();
        list.extend_from_slice(&offset.to_be_bytes());
    }
    for i in 0..k {
        // ChainContext format 2: coverage, three class definitions (all
        // the empty one), one rule set; then the coverage: glyph 1 + i.
        let shared = shared_at - subtable_at(i);
        w(
            &mut list,
            &[2, 14, shared, shared, shared, 1, shared + 4, 1, 1, 1 + i],
        );
    }
    assert_eq!(list.len(), shared_at);
    // ClassDef format 2 without ranges; a set of one rule: `b` backtrack
    // classes (0), one input glyph, no lookahead, no lookup records.
    w(&mut list, &[2, 0, 1, 4, b]);
    w(&mut list, &vec![0; b]);
    w(&mut list, &[1, 0, 0]);

    let mut t = Vec::new();
    let features_at = 10 + scripts.len();
    w(
        &mut t,
        &[1, 0, 10, features_at, features_at + features.len()],
    );
    t.extend(scripts);
    t.extend(features);
    t.extend(list);
    t
}

/// A glyph that substitutions move from the coverage of one heavy lookup
/// into that of the next is charged every one of them — not, per glyph
/// id, the one lookup that covers the id. (Before, 3000 such lookups
/// held a call on 4096 characters for 34 seconds on a tenth of the
/// budget.)
#[test]
fn relabelled_glyphs_are_charged_every_heavy_lookup_they_reach() {
    let latin = Some(*b"Latn");
    let font_with = |k: usize, b: usize| {
        let glyphs = u16::try_from(k + 2).unwrap();
        mapped_font(
            glyphs,
            &[(u32::from(b'a'), 1)],
            vec![(b"GSUB", staggered_gsub(k, b))],
        )
    };

    // What the shaper really does per buffer glyph, from the font's
    // construction: each of the `k` chained lookups finds the glyph in
    // its coverage (1), tries its one rule (1) and compares the input
    // glyph and `b` backtrack glyphs (1 + b); each of the `k` Single
    // lookups searches its coverage (1).
    let (k, b) = (40usize, 30usize);
    let data = font_with(k, b);
    let font = font_of(data.clone());
    let cost = font.typeface_ref().shape_cost(latin, false);
    assert_eq!(cost.refusal(), None);
    let attempts = (k * (3 + b) + k) as u64;
    assert!(
        cost.lin >= attempts,
        "{} charged for {attempts} attempts",
        cost.lin
    );
    // Every glyph of the text does end up `k` ids on, as the shaper has
    // it: all `k` lookups ran on it.
    let text = "a".repeat(200);
    let (glyphs, chunks) = shape_checked(&data, &font, &text);
    assert!(chunks.iter().all(|chunk| chunk.shaped));
    assert!(glyphs.iter().all(|g| usize::from(g.glyph_id.0) == 1 + k));

    // Heavier than a unit may cost: the plan is refused, at once.
    let font = font_of(font_with(600, 1000));
    let cost = font.typeface_ref().shape_cost(latin, false);
    assert!(cost.lin >= 600 * 1003, "{cost:?}");
    assert_eq!(cost.refusal(), Some(PlanRefusal::UnitWork));
    let started = Instant::now();
    let text = "a".repeat(20_000);
    assert!(
        Shaper::new()
            .shape(&text, &font, TextDirection::Ltr, Script::LATIN, None)
            .is_none()
    );
    assert!(started.elapsed() < Duration::from_secs(2));

    // Within the cap: the budget covers what the plan can really cost,
    // and the call ends when it is spent.
    let font = font_of(font_with(300, 1000));
    let cost = font.typeface_ref().shape_cost(latin, false);
    assert_eq!(cost.refusal(), None);
    assert!(cost.lin >= 300 * 1003, "{cost:?}");
    let mut budget = crate::ShapeBudget::for_text(&text);
    let started = Instant::now();
    let runs = Shaper::new()
        .shape_with_budget(
            &text,
            &font,
            TextDirection::Ltr,
            Script::LATIN,
            None,
            &mut budget,
        )
        .expect("laid out");
    assert!(
        started.elapsed() < Duration::from_secs(8),
        "{:?}",
        started.elapsed()
    );
    assert!(budget.was_exceeded());
    assert_eq!(runs[0].glyphs.len(), 20_000);
}

/// A substitution subtable for the small fonts below.
fn subst_lookup(lookup_type: u16, subtable: &[u8]) -> Vec<u8> {
    aliased_lookup(lookup_type, 1, subtable)
}

/// `SingleSubstFormat2`: `from[i]` becomes `to[i]` (`from` ascending).
fn single_subst_to(from: &[u16], to: &[u16]) -> Vec<u8> {
    let mut t = be(&[2, 6 + 2 * u16::try_from(to.len()).unwrap()]);
    t.extend(be(&[u16::try_from(to.len()).unwrap()]));
    t.extend(be(to));
    t.extend(coverage(from));
    t
}

/// `MultipleSubstFormat1`: `from` becomes the sequence `to`.
fn multiple_subst(from: u16, to: &[u16]) -> Vec<u8> {
    let mut t = be(&[1, 8, 1, 14]);
    t.extend(coverage(&[from]));
    t.extend(be(&[u16::try_from(to.len()).unwrap()]));
    t.extend(be(to));
    t
}

/// Context format 3 over one input glyph of `covered`, applying lookup
/// `child` to it.
fn context_subst(covered: &[u16], child: u16) -> Vec<u8> {
    let mut t = be(&[3, 1, 1, 12, 0, child]);
    t.extend(coverage(covered));
    t
}

/// `LigatureSubstFormat1`: `first` followed by `second` becomes
/// `ligature`.
fn pair_ligature_subst(first: u16, second: u16, ligature: u16) -> Vec<u8> {
    // format, coverage, one set; the set: one ligature; the ligature:
    // glyph, two components, the second.
    let mut t = be(&[1, 18, 1, 8, 1, 4, ligature, 2, second]);
    t.extend(coverage(&[first]));
    t
}

/// A glyph a contextual rule replaces through a nested Single
/// substitution is counted as what a *later* lookup makes of the
/// replacement. (Before, only rules that applied a Multiple substitution
/// were followed: the glyph counted as one, the shaper returned five,
/// and the chunk was laid out without shaping.)
#[test]
fn nested_substitutions_hand_their_glyph_on_to_later_lookups() {
    // a = 1, b = 2. Lookup 0: in context, a → b (through lookup 2);
    // lookup 1: b → b b b b b; lookup 2: a → b.
    let gsub = layout_table_of(
        &[
            subst_lookup(5, &context_subst(&[1], 2)),
            subst_lookup(2, &multiple_subst(2, &[2; 5])),
            subst_lookup(1, &single_subst_to(&[1], &[2])),
        ],
        *b"liga",
    );
    let data = mapped_font(
        3,
        &[(u32::from(b'a'), 1), (u32::from(b'b'), 2)],
        vec![(b"GSUB", gsub)],
    );
    let font = font_of(data.clone());
    let typeface = font.typeface_ref();
    let latin = Some(*b"Latn");
    let face = rustybuzz::Face::from_slice(&data, 0).unwrap();
    for (letter, glyph) in [("a", 1), ("b", 2)] {
        let mut buffer = rustybuzz::UnicodeBuffer::new();
        buffer.push_str(letter);
        let shaped = rustybuzz::shape(&face, &[], buffer).len();
        assert_eq!(shaped, 5);
        assert_eq!(
            typeface.shape_glyph_growth(latin, false, glyph),
            shaped as u64,
            "{letter}"
        );
    }
    let text = "ab a ".repeat(400);
    let (glyphs, chunks) = shape_checked(&data, &font, &text);
    assert!(chunks.iter().all(|chunk| chunk.shaped));
    // Shaped, not laid out from `cmap`: five glyphs a letter.
    assert_eq!(glyphs.len(), 400 * (3 * 5 + 2));
    assert!(glyphs.iter().all(|g| g.glyph_id.0 != 1));
}

/// One lookup of a random plan.
#[derive(Debug, Clone)]
enum PlanLookup {
    Single(Vec<(u16, u16)>),
    Multiple(u16, Vec<u16>),
    Ligature(u16, u16, u16),
    /// The glyphs covered and the lookup applied to them.
    Context(Vec<u16>, u16),
}

/// Apply the non-contextual `lookup` at `at`; returns how many glyphs
/// are there afterwards, and counts what the attempt cost: one for the
/// coverage search, and for a ligature that is tried one more and one
/// per component.
fn apply_at(lookup: &PlanLookup, glyphs: &mut Vec<u16>, at: usize, attempts: &mut u64) -> usize {
    match lookup {
        PlanLookup::Single(map) => {
            *attempts += 1;
            if let Some(&(_, to)) = map.iter().find(|&&(from, _)| from == glyphs[at]) {
                glyphs[at] = to;
            }
            1
        }
        PlanLookup::Multiple(from, to) => {
            *attempts += 1;
            if glyphs[at] == *from {
                glyphs.splice(at..=at, to.iter().copied());
                to.len()
            } else {
                1
            }
        }
        PlanLookup::Ligature(first, second, ligature) => {
            *attempts += 1;
            if glyphs[at] == *first {
                // The ligature is tried: one attempt, two components.
                *attempts += 3;
                if glyphs.get(at + 1) == Some(second) {
                    glyphs.splice(at..=at + 1, [*ligature]);
                }
            }
            1
        }
        PlanLookup::Context(..) => unreachable!("rules apply plain lookups"),
    }
}

/// What `rustybuzz` does with `lookups`, applied in order as one feature
/// to `glyphs` — for the lookup shapes of [`PlanLookup`] — counting the
/// application attempts in the model's units: per lookup and buffer
/// glyph one for the lookup (its digest test) and one for the coverage
/// search of its subtable; where the coverage has the glyph, one per
/// ligature tried and per component of it, and for a context one per
/// input glyph and lookup record plus what the lookup it applies costs
/// there.
fn run_plan(lookups: &[PlanLookup], glyphs: &mut Vec<u16>) -> u64 {
    let mut attempts = 0u64;
    for lookup in lookups {
        let mut at = 0;
        while at < glyphs.len() {
            at += match lookup {
                PlanLookup::Context(covered, child) => {
                    attempts += 2;
                    if covered.contains(&glyphs[at]) {
                        // Its one input glyph and its one lookup record,
                        // then the lookup it applies.
                        attempts += 2;
                        apply_at(&lookups[usize::from(*child)], glyphs, at, &mut attempts)
                    } else {
                        1
                    }
                }
                plain => {
                    attempts += 1;
                    apply_at(plain, glyphs, at, &mut attempts)
                }
            };
        }
    }
    attempts
}

/// Small random plans — Single, Multiple, Ligature and Context lookups
/// over six glyph ids, in any order — against the shaper: the model's
/// growth of each glyph bounds what the shaper returns, and its cost per
/// glyph the application attempts an independent run of the plan counts.
#[test]
#[allow(
    clippy::too_many_lines,
    reason = "generate, build, shape and compare: one case from end to end"
)]
fn random_plans_never_outgrow_or_outwork_the_model() {
    const GLYPHS: u16 = 6;
    let state = std::cell::Cell::new(0x9E37_79B9_7F4A_7C15_u64);
    let random = |below: u64| {
        let mut next = state.get();
        next ^= next << 13;
        next ^= next >> 7;
        next ^= next << 17;
        state.set(next);
        next % below
    };
    let chars: Vec<(u32, u16)> = (1..=GLYPHS)
        .map(|glyph| (u32::from(b'a') + u32::from(glyph) - 1, glyph))
        .collect();
    let latin = Some(*b"Latn");
    let (mut shaped_plans, mut grown, mut relabelled) = (0, 0, 0);
    for _ in 0..400 {
        let glyph = || 1 + u16::try_from(random(u64::from(GLYPHS))).unwrap();
        let count = 3 + usize::try_from(random(8)).unwrap();
        let mut lookups: Vec<PlanLookup> = Vec::new();
        for _ in 0..count {
            let kind = random(20);
            lookups.push(match kind {
                0..7 => {
                    let mut map: Vec<(u16, u16)> =
                        (0..=random(3)).map(|_| (glyph(), glyph())).collect();
                    map.sort_unstable();
                    map.dedup_by_key(|pair| pair.0);
                    PlanLookup::Single(map)
                }
                7..10 => {
                    let from = glyph();
                    let to = (0..=random(3)).map(|_| glyph()).collect();
                    PlanLookup::Multiple(from, to)
                }
                10..15 => PlanLookup::Ligature(glyph(), glyph(), glyph()),
                _ => {
                    let mut covered: Vec<u16> = (0..=random(3)).map(|_| glyph()).collect();
                    covered.sort_unstable();
                    covered.dedup();
                    PlanLookup::Context(covered, 0)
                }
            });
        }
        // A rule applies one of the plain lookups (there is always one:
        // otherwise the rule becomes a Single substitution).
        let plain: Vec<u16> = (0..lookups.len())
            .filter(|&i| !matches!(lookups[i], PlanLookup::Context(..)))
            .map(|i| u16::try_from(i).unwrap())
            .collect();
        for lookup in &mut lookups {
            if let PlanLookup::Context(covered, child) = lookup {
                if plain.is_empty() {
                    *lookup =
                        PlanLookup::Single(covered.iter().map(|&g| (g, g % GLYPHS + 1)).collect());
                } else {
                    *child = plain[usize::try_from(random(plain.len() as u64)).unwrap()];
                }
            }
        }
        let tables: Vec<Vec<u8>> = lookups
            .iter()
            .map(|lookup| match lookup {
                PlanLookup::Single(map) => {
                    let (from, to): (Vec<u16>, Vec<u16>) = map.iter().copied().unzip();
                    subst_lookup(1, &single_subst_to(&from, &to))
                }
                PlanLookup::Multiple(from, to) => subst_lookup(2, &multiple_subst(*from, to)),
                PlanLookup::Ligature(first, second, ligature) => {
                    subst_lookup(4, &pair_ligature_subst(*first, *second, *ligature))
                }
                PlanLookup::Context(covered, child) => {
                    subst_lookup(5, &context_subst(covered, *child))
                }
            })
            .collect();
        let data = mapped_font(
            GLYPHS + 1,
            &chars,
            vec![(b"GSUB", layout_table_of(&tables, *b"liga"))],
        );
        let typeface = Typeface::from_data(data.clone()).expect("admitted");
        let cost = typeface.shape_cost(latin, false);
        assert_eq!(cost.refusal(), None, "{lookups:?}");
        let face = rustybuzz::Face::from_slice(&data, 0).unwrap();
        shaped_plans += 1;
        for _ in 0..8 {
            let input: Vec<u16> = (0..=random(8))
                .map(|_| 1 + u16::try_from(random(u64::from(GLYPHS))).unwrap())
                .collect();
            let text: String = input
                .iter()
                .map(|&glyph| char::from(b'a' + u8::try_from(glyph).unwrap() - 1))
                .collect();
            let mut buffer = rustybuzz::UnicodeBuffer::new();
            buffer.push_str(&text);
            buffer.set_script(rustybuzz::script::LATIN);
            let shaped: Vec<u16> = rustybuzz::shape(&face, &[], buffer)
                .glyph_infos()
                .iter()
                .map(|info| u16::try_from(info.glyph_id).unwrap())
                .collect();
            // The independent run is the shaper's, glyph for glyph.
            let mut glyphs = input.clone();
            let attempts = run_plan(&lookups, &mut glyphs);
            assert_eq!(glyphs, shaped, "{lookups:?} on {input:?}");

            let bound: u64 = input
                .iter()
                .map(|&glyph| typeface.shape_glyph_growth(latin, false, glyph))
                .sum();
            assert!(
                shaped.len() as u64 <= bound,
                "{} glyphs, bound {bound}: {lookups:?} on {input:?}",
                shaped.len()
            );
            // (64 units a glyph are the shaper's own work, not lookups.)
            assert!(
                attempts <= bound * (cost.lin - 64),
                "{attempts} attempts, {bound} glyphs at {}: {lookups:?} on {input:?}",
                cost.lin - 64
            );
            grown += usize::from(shaped.len() > input.len());
            relabelled += usize::from(shaped.len() == input.len() && shaped != input);
        }
    }
    // The plans do exercise both: growth and plain relabelling.
    assert!(
        shaped_plans == 400 && grown > 200 && relabelled > 200,
        "{grown} {relabelled}"
    );
}
