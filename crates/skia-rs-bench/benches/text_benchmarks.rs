//! Text and font benchmarks.
//!
//! All benchmarks that look up glyphs, measure, build blobs or shape run
//! against a real font file (`skia-rs-text`'s `demo.ttf` test fixture), not
//! `Typeface::default_typeface()`: the default typeface carries no font data,
//! so it would only time the no-font fallback paths.
//!
//! The fixture is deliberately tiny: it maps `'A'` to glyph 1 and nothing
//! else. The benchmark strings are therefore runs of `A` (with a few unmapped
//! characters mixed in where the `.notdef` path is the thing being measured).

use criterion::{BenchmarkId, Criterion, Throughput, criterion_group, criterion_main};
use skia_rs_core::Point;
use skia_rs_text::{
    Font, FontStyle, Language, Script, Shaper, TextBlobBuilder, TextDirection, Typeface,
};
use std::hint::black_box;
use std::sync::Arc;

/// A real TrueType font (tracked with Git LFS).
const DEMO_TTF: &[u8] = include_bytes!("../../skia-rs-text/tests/fixtures/demo.ttf");

/// Text lengths used for the scaling benchmarks.
const TEXT_LENGTHS: [usize; 3] = [5, 13, 43];

/// Load the fixture font, failing loudly if it is not a real font (for
/// example an un-smudged Git LFS pointer file).
fn demo_typeface() -> Typeface {
    let typeface = Typeface::from_data(DEMO_TTF.to_vec())
        .expect("demo.ttf is not a valid font; run `git lfs pull` so the fixture is checked out");
    assert_eq!(
        typeface.char_to_glyph('A'),
        1,
        "demo.ttf should map 'A' to glyph 1"
    );
    typeface
}

/// Text of `len` characters that the fixture font has glyphs for.
fn mapped_text(len: usize) -> String {
    "A".repeat(len)
}

fn bench_typeface(c: &mut Criterion) {
    let mut group = c.benchmark_group("Text/typeface");

    group.bench_function("default", |b| b.iter(Typeface::default_typeface));

    group.bench_function("from_data", |b| {
        b.iter(|| Typeface::from_data(black_box(DEMO_TTF).to_vec()));
    });

    let typeface = demo_typeface();

    group.bench_function("family_name", |b| {
        b.iter(|| black_box(&typeface).family_name());
    });

    group.bench_function("style", |b| b.iter(|| black_box(&typeface).style()));

    group.bench_function("unique_id", |b| b.iter(|| black_box(&typeface).unique_id()));

    group.bench_function("units_per_em", |b| {
        b.iter(|| black_box(&typeface).units_per_em());
    });

    group.bench_function("is_bold", |b| b.iter(|| black_box(&typeface).is_bold()));

    group.bench_function("is_italic", |b| b.iter(|| black_box(&typeface).is_italic()));

    // Glyph lookup: a character the font maps, and one it does not.
    group.bench_function("char_to_glyph/mapped", |b| {
        b.iter(|| black_box(&typeface).char_to_glyph(black_box('A')));
    });

    group.bench_function("char_to_glyph/unmapped", |b| {
        b.iter(|| black_box(&typeface).char_to_glyph(black_box('你')));
    });

    // Batch glyph lookup
    for len in TEXT_LENGTHS {
        let text = mapped_text(len);
        group.throughput(Throughput::Elements(len as u64));
        group.bench_with_input(
            BenchmarkId::new("chars_to_glyphs", len),
            &text,
            |b, text| b.iter(|| black_box(&typeface).chars_to_glyphs(black_box(text))),
        );
    }

    group.finish();
}

fn bench_font(c: &mut Criterion) {
    let mut group = c.benchmark_group("Text/font");

    let typeface = Arc::new(demo_typeface());

    // Font creation
    for size in [12.0, 16.0, 24.0, 48.0, 72.0] {
        group.bench_with_input(
            BenchmarkId::new("new", skia_rs_core::cast::round_to_i32(size)),
            &size,
            |b, &size| {
                b.iter(|| Font::new(black_box(typeface.clone()), black_box(size)));
            },
        );
    }

    let font = Font::new(typeface, 16.0);
    assert!(
        font.measure_text("AAAA") > 0.0,
        "the fixture font should give 'A' a non-zero advance"
    );

    group.bench_function("size", |b| b.iter(|| black_box(&font).size()));

    group.bench_function("metrics", |b| b.iter(|| black_box(&font).metrics()));

    group.bench_function("spacing", |b| b.iter(|| black_box(&font).spacing()));

    group.bench_function("glyph_path", |b| {
        b.iter(|| black_box(&font).glyph_path(black_box(1)));
    });

    // Text measurement
    for len in TEXT_LENGTHS {
        let text = mapped_text(len);
        group.throughput(Throughput::Elements(len as u64));
        group.bench_with_input(BenchmarkId::new("measure_text", len), &text, |b, text| {
            b.iter(|| black_box(&font).measure_text(black_box(text)));
        });
    }

    group.finish();
}

fn bench_font_style(c: &mut Criterion) {
    let mut group = c.benchmark_group("Text/font_style");

    group.bench_function("normal", |b| b.iter(|| FontStyle::NORMAL));

    group.bench_function("bold", |b| b.iter(|| FontStyle::BOLD));

    group.bench_function("italic", |b| b.iter(|| FontStyle::ITALIC));

    group.bench_function("bold_italic", |b| b.iter(|| FontStyle::BOLD_ITALIC));

    let style = FontStyle::NORMAL;
    group.bench_function("weight", |b| b.iter(|| black_box(style).weight));

    group.bench_function("width", |b| b.iter(|| black_box(style).width));

    group.bench_function("slant", |b| b.iter(|| black_box(style).slant));

    group.finish();
}

#[allow(
    clippy::cast_precision_loss,
    reason = "loop index is bounded by a fixed small run_count [2, 5, 10]; precision loss cannot occur in practice"
)]
fn bench_text_blob(c: &mut Criterion) {
    let mut group = c.benchmark_group("Text/text_blob");

    let typeface = Arc::new(demo_typeface());
    let font = Font::new(typeface, 16.0);

    // Builder creation
    group.bench_function("builder_new", |b| b.iter(TextBlobBuilder::new));

    // Build simple blob
    group.bench_function("build_simple", |b| {
        b.iter(|| {
            let mut builder = TextBlobBuilder::new();
            builder.add_text(black_box("AAAAA"), black_box(&font), Point::new(0.0, 0.0));
            builder.build()
        });
    });

    // Build with varying text lengths
    for len in [2, 13, 43, 123] {
        let text = mapped_text(len);
        group.throughput(Throughput::Elements(len as u64));
        group.bench_with_input(BenchmarkId::new("build", len), &text, |b, text| {
            b.iter(|| {
                let mut builder = TextBlobBuilder::new();
                builder.add_text(black_box(text), black_box(&font), Point::new(0.0, 0.0));
                builder.build()
            });
        });
    }

    // Multiple runs
    for run_count in [2, 5, 10] {
        group.bench_with_input(
            BenchmarkId::new("multiple_runs", run_count),
            &run_count,
            |b, &count| {
                b.iter(|| {
                    let mut builder = TextBlobBuilder::new();
                    for i in 0..count {
                        builder.add_text(
                            black_box("AAAAA"),
                            &font,
                            Point::new(i as f32 * 50.0, 0.0),
                        );
                    }
                    builder.build()
                });
            },
        );
    }

    group.finish();
}

fn bench_shaper(c: &mut Criterion) {
    let mut group = c.benchmark_group("Text/shaper");

    let typeface = Arc::new(demo_typeface());
    let font = Font::new(typeface, 16.0);
    let shaper = Shaper::new();

    group.bench_function("new", |b| b.iter(Shaper::new));

    // Shaping must actually happen: with no font data `shape` returns `None`
    // and the benchmark would time an early return.
    let probe = shaper
        .shape_auto("AAAA", &font)
        .expect("shaping with the fixture font should succeed");
    assert_eq!(
        probe.iter().map(|run| run.glyphs.len()).sum::<usize>(),
        4,
        "expected one shaped glyph per input character"
    );

    // Explicit direction/script: the HarfBuzz-style shaping pass itself.
    for len in TEXT_LENGTHS {
        let text = mapped_text(len);
        group.throughput(Throughput::Elements(len as u64));
        group.bench_with_input(BenchmarkId::new("shape/latin", len), &text, |b, text| {
            let language = Language::english();
            b.iter(|| {
                shaper.shape(
                    black_box(text),
                    black_box(&font),
                    TextDirection::Ltr,
                    Script::LATIN,
                    Some(&language),
                )
            });
        });
    }

    // Automatic direction and script detection followed by shaping. The
    // non-Latin samples have no glyphs in the fixture font (they shape to
    // `.notdef`), but detection and the shaping pass still run in full.
    for (name, text) in [
        ("latin", "AAAAAAAAAAAAA"),
        ("arabic", "مرحبا"),
        ("hebrew", "שלום"),
        ("cjk", "你好世界"),
    ] {
        group.throughput(Throughput::Elements(text.chars().count() as u64));
        group.bench_with_input(BenchmarkId::new("shape_auto", name), &text, |b, &text| {
            b.iter(|| shaper.shape_auto(black_box(text), black_box(&font)));
        });
    }

    group.finish();
}

criterion_group!(
    benches,
    bench_typeface,
    bench_font,
    bench_font_style,
    bench_text_blob,
    bench_shaper,
);

criterion_main!(benches);
