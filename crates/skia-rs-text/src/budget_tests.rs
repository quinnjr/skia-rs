//! Differential and regression tests for the pre-flight budgets
//! ([`crate::glyph_budget`], [`crate::cff_budget`]).
//!
//! Each corpus font is generated from a structured description. An
//! independent, memoisation-free counter walks the *description* (never
//! the bytes) the way `ttf-parser` walks the font, with a hard cap so it
//! terminates, and the budget's verdict is checked against it both ways:
//!
//! - "bounded" implies the exact work is within the budget (soundness),
//! - exact work comfortably under the budget implies "bounded" (no
//!   regressions for ordinary fonts).
//!
//! Where the exact work is small the real parser is run too and its
//! callbacks are compared with the counter, which ties the descriptions
//! to what `ttf-parser` actually does.

// The shaper tests are left out without the `shaping` feature; so are
// the helpers and imports only they use.
#![cfg_attr(not(feature = "shaping"), allow(unused_imports, dead_code))]

use crate::cff_budget::{CffBudget, MAX_CHARSTRING_STEPS};
use crate::glyph_budget::{
    ColrBudget, GlyfBudget, MAX_COLR_PAINT_WORK, MAX_COMPOSITE_GLYPH_VISITS,
};
use crate::test_fonts::time_bound;
use crate::test_fonts::{
    ARG_WORDS, ARGS_XY, CffSpec, ColrSpec, FdSelectSpec, GlyphSpec, HAVE_2X2, HAVE_SCALE,
    HAVE_XY_SCALE, PaintSpec, Tok, cmap_table, overflowing_bbox_glyph, spec_cff_font,
    spec_cff_table, spec_colr_font, spec_colr_table, spec_glyf_and_loca, spec_glyf_font,
    truetype_font,
};
use crate::{Font, Typeface};
use std::sync::Arc;
use std::time::Instant;

// Wall-clock bounds for anything that must *not* expand a bomb go through
// `time_bound` (debug builds on a loaded machine included).

/// Deterministic pseudo-random numbers for the random corpora.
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

/// Counts outline callbacks of the real parser.
#[derive(Default)]
struct OutlineCounter {
    moves: u64,
    lines: u64,
}

impl ttf_parser::OutlineBuilder for OutlineCounter {
    fn move_to(&mut self, _: f32, _: f32) {
        self.moves += 1;
    }
    fn line_to(&mut self, _: f32, _: f32) {
        self.lines += 1;
    }
    fn quad_to(&mut self, _: f32, _: f32, _: f32, _: f32) {}
    fn curve_to(&mut self, _: f32, _: f32, _: f32, _: f32, _: f32, _: f32) {}
    fn close(&mut self) {}
}

fn font_of(data: Vec<u8>) -> Font {
    Font::new(
        Arc::new(Typeface::from_data(data).expect("synthetic font parses")),
        1000.0,
    )
}

// =============================================================================
// glyf
// =============================================================================

/// Exact cost of `glyf::outline_impl` for one glyph: glyph visits plus
/// component records read, without memoisation.
struct GlyfModel<'s> {
    specs: &'s [GlyphSpec],
    cost: u64,
    leaves: u64,
    /// The parser hit its nesting limit and abandoned the outline.
    aborted: bool,
}

impl GlyfModel<'_> {
    const CAP: u64 = MAX_COMPOSITE_GLYPH_VISITS as u64;

    fn capped(&self) -> bool {
        self.cost > Self::CAP
    }

    fn visit(&mut self, glyph: u16, depth: u8) {
        if self.aborted || self.capped() {
            return;
        }
        if depth >= 32 {
            self.aborted = true;
            return;
        }
        self.cost += 1;
        match &self.specs[usize::from(glyph)] {
            GlyphSpec::Empty => unreachable!("empty glyphs are never visited"),
            GlyphSpec::Simple => self.leaves += 1,
            GlyphSpec::Composite(components) => {
                for &(child, _) in components {
                    self.cost += 1;
                    let has_data = self
                        .specs
                        .get(usize::from(child))
                        .is_some_and(|s| !matches!(s, GlyphSpec::Empty));
                    if has_data {
                        self.visit(child, depth + 1);
                    }
                    if self.aborted || self.capped() {
                        return;
                    }
                }
            }
        }
    }
}

fn check_glyf_font(name: &str, specs: &[GlyphSpec]) {
    let (glyf, loca) = spec_glyf_and_loca(specs);
    let num_glyphs = u16::try_from(specs.len()).unwrap();
    let budget = GlyfBudget::compute(&glyf, &loca, true, num_glyphs);
    let font = spec_glyf_font(specs);
    let face = ttf_parser::Face::parse(&font, 0).expect("synthetic font parses");
    let limit = u64::from(MAX_COMPOSITE_GLYPH_VISITS);

    for glyph in 0..num_glyphs {
        let mut model = GlyfModel {
            specs,
            cost: 0,
            leaves: 0,
            aborted: false,
        };
        if !matches!(specs[usize::from(glyph)], GlyphSpec::Empty) {
            model.visit(glyph, 0);
        }
        let bounded = budget.is_bounded(glyph);
        if bounded {
            assert!(
                !model.aborted && model.cost <= limit,
                "{name} glyph {glyph}: budget says bounded, exact cost {}{}",
                model.cost,
                if model.aborted { " (too deep)" } else { "" }
            );
            // The description matches what the real parser does.
            let mut counter = OutlineCounter::default();
            let outlined = face
                .outline_glyph(ttf_parser::GlyphId(glyph), &mut counter)
                .is_some();
            assert_eq!(counter.moves, model.leaves, "{name} glyph {glyph}: leaves");
            assert_eq!(outlined, model.leaves > 0, "{name} glyph {glyph}: outline");
        }
        // The walker charges at most one extra unit per component (for a
        // child without data), so half the budget is always accepted.
        if !model.aborted && 2 * model.cost < limit {
            assert!(
                bounded,
                "{name} glyph {glyph}: exact cost {} refused",
                model.cost
            );
        }
    }
}

/// Every combination of the flags that change a component record's size.
fn component_flag_combos() -> Vec<u16> {
    let mut combos = Vec::new();
    for args in [0, ARGS_XY, ARG_WORDS, ARGS_XY | ARG_WORDS] {
        for scale in [0, HAVE_SCALE, HAVE_XY_SCALE, HAVE_2X2] {
            combos.push(args | scale);
        }
    }
    // Contradictory scale flags: the parser honours the widest.
    combos.push(ARGS_XY | HAVE_SCALE | HAVE_2X2);
    combos.push(HAVE_SCALE | HAVE_XY_SCALE);
    combos
}

#[test]
fn glyf_budget_agrees_with_exact_expansion_for_every_record_layout() {
    for flags in component_flag_combos() {
        for fan_out in [1usize, 2, 3, 16] {
            // Glyph 0/1 simple, 2 empty, then 31 nested levels.
            let mut specs = vec![GlyphSpec::Simple, GlyphSpec::Simple, GlyphSpec::Empty];
            for level in 0..31u16 {
                let child = if level == 0 { 1 } else { 2 + level };
                specs.push(GlyphSpec::Composite(vec![(child, flags); fan_out]));
            }
            check_glyf_font(&format!("flags {flags:#06x} fan-out {fan_out}"), &specs);
        }
    }
}

#[test]
fn glyf_budget_agrees_with_exact_expansion_for_random_graphs() {
    let combos = component_flag_combos();
    let mut rng = Lcg(0x5EED);
    for round in 0..40 {
        let count = 12 + rng.next(30);
        let mut specs = vec![GlyphSpec::Simple, GlyphSpec::Empty];
        for glyph in 2..count {
            let kind = rng.next(10);
            if kind == 0 {
                specs.push(GlyphSpec::Simple);
                continue;
            }
            let mut components = Vec::new();
            for _ in 0..rng.next(7) {
                let child = match rng.next(12) {
                    // Mostly earlier glyphs (a DAG with shared subgraphs),
                    0..=8 => rng.next(glyph),
                    // sometimes any glyph (cycles, forward references),
                    9 | 10 => rng.next(count),
                    // sometimes not a glyph of the font at all.
                    _ => 60_000 + rng.next(5_000),
                };
                let flags = combos[rng.next(combos.len())];
                components.push((u16::try_from(child).unwrap(), flags));
            }
            specs.push(GlyphSpec::Composite(components));
        }
        check_glyf_font(&format!("random round {round}"), &specs);
    }
}

/// Regression: components without `ARGS_ARE_XY_VALUES` are 4-byte records
/// to `ttf-parser`; the walker used to skip argument bytes that are not
/// there, lost its place, and passed a 16^31 bomb.
#[test]
fn argumentless_composite_bomb_is_refused() {
    let started = Instant::now();
    // Glyphs 0..64 are simple; 64..95 are the levels. Child ids avoid bit
    // 0x20 so a mis-stepped walker would read them as "last component".
    let mut specs = vec![GlyphSpec::Simple; 64];
    for level in 0..31u16 {
        let child = if level + 1 == 31 { 1 } else { 64 + level + 1 };
        specs.push(GlyphSpec::Composite(vec![(child, 0); 16]));
    }
    let font = font_of(spec_glyf_font(&specs));
    let tf = font.typeface_ref();
    assert!(!tf.is_glyph_outline_bounded(64), "16^31 leaves");
    assert!(!tf.is_glyph_outline_bounded(64 + 27), "16^4 leaves");
    assert!(tf.is_glyph_outline_bounded(64 + 29), "16^2 leaves");
    assert!(tf.has_unbounded_glyph_outlines());
    assert!(font.glyph_path(64).is_none());
    assert_eq!(font.glyph_bounds(64), skia_rs_core::Rect::EMPTY);
    assert!(font.glyph_path(64 + 30).is_some(), "16 triangles");
    assert!(started.elapsed() < time_bound(30), "bomb was expanded");
}

/// Regression: 65535 glyphs whose `loca` entries all alias one megabyte of
/// skipped components made the pre-walk copy and re-scan the megabyte per
/// glyph (20 s for a 1.3 MB font).
#[test]
fn loca_alias_prewalk_is_bounded() {
    let num_glyphs: u16 = 65_535;
    let mut glyf = Vec::with_capacity(1 << 20);
    glyf.extend_from_slice(&(-1i16).to_be_bytes());
    glyf.extend_from_slice(&[0; 8]);
    while glyf.len() + 6 <= 1 << 20 {
        // MORE_COMPONENTS | ARGS_ARE_XY_VALUES, child 0xFFFF (not a glyph).
        glyf.extend_from_slice(&[0x00, 0x22, 0xFF, 0xFF, 0, 0]);
    }
    glyf.resize(glyf.len().next_multiple_of(4), 0);
    let end = u32::try_from(glyf.len()).unwrap();
    let mut loca = Vec::new();
    for i in 0..=u32::from(num_glyphs) {
        loca.extend_from_slice(&(if i % 2 == 0 { 0 } else { end }).to_be_bytes());
    }

    let started = Instant::now();
    let budget = GlyfBudget::compute(&glyf, &loca, true, num_glyphs);
    assert!(!budget.is_bounded(0), "174k component records");
    assert!(budget.is_bounded(1), "no outline");
    assert!(
        !budget.is_bounded(65_534),
        "analysis budget exhausted: fails closed"
    );
    assert!(budget.any_over());

    let font = font_of(truetype_font(glyf, loca, num_glyphs, Vec::new()));
    assert!(!font.typeface_ref().is_glyph_outline_bounded(0));
    assert!(font.glyph_path(0).is_none());
    assert!(
        started.elapsed() < time_bound(30),
        "pre-walk is not bounded"
    );
}

// =============================================================================
// CFF / CFF2
// =============================================================================

/// Exact token count of `_parse_char_string` for one glyph, tracking only
/// the operand stack depth and the call depth.
struct CffModel<'s> {
    globals: &'s [Vec<Tok>],
    /// `None`: the glyph has no local subroutines (CID lookup failed).
    locals: Option<&'s [Vec<Tok>]>,
    max_stack: usize,
    tokens: u64,
    lines: u64,
    stack: usize,
    /// The parser reports an error and abandons the glyph.
    aborted: bool,
}

impl CffModel<'_> {
    const CAP: u64 = MAX_CHARSTRING_STEPS as u64;

    fn push(&mut self) -> bool {
        self.tokens += 1;
        if self.stack == self.max_stack {
            self.aborted = true;
            return false;
        }
        self.stack += 1;
        true
    }

    /// Returns `false` when execution of the whole glyph stops.
    fn run(&mut self, program: &[Tok], depth: u8) -> bool {
        for token in program {
            if self.tokens > Self::CAP {
                return false;
            }
            match *token {
                Tok::Num(_) => {
                    if !self.push() {
                        return false;
                    }
                }
                Tok::Op(op) => {
                    self.tokens += 1;
                    if op == 14 {
                        return false; // endchar
                    }
                    if op == 5 {
                        self.lines += (self.stack / 2) as u64;
                    }
                    self.stack = 0;
                }
                Tok::Local(index) | Tok::Global(index) => {
                    if !self.push() {
                        return false;
                    }
                    self.tokens += 1;
                    let subrs = if matches!(token, Tok::Local(_)) {
                        self.locals
                    } else {
                        Some(self.globals)
                    };
                    let body = subrs.and_then(|s| s.get(index));
                    let (Some(body), true) = (body, depth < 10) else {
                        self.aborted = true;
                        return false;
                    };
                    self.stack -= 1;
                    if !self.run(body, depth + 1) {
                        return false;
                    }
                }
            }
        }
        true
    }
}

/// `well_formed[glyph]`: the charstring is valid Type 2, so the real
/// parser must produce exactly the lines the model counts.
fn check_cff_font(name: &str, spec: &CffSpec, well_formed: &[bool]) {
    let table = spec_cff_table(spec);
    let num_glyphs = u16::try_from(spec.glyphs.len()).unwrap();
    let budget = if spec.cff2 {
        CffBudget::compute_cff2(&table)
    } else {
        CffBudget::compute_cff1(&table, num_glyphs)
    };
    let font = spec_cff_font(spec);
    let face = ttf_parser::Face::parse(&font, 0).expect("synthetic font parses");
    assert!(
        face.tables().cff.is_some() || face.tables().cff2.is_some(),
        "{name}: the parser accepts the table"
    );
    let limit = u64::from(MAX_CHARSTRING_STEPS);

    for glyph in 0..num_glyphs {
        let g = usize::from(glyph);
        let fd = match &spec.fd_select {
            FdSelectSpec::NameKeyed => Some(0),
            FdSelectSpec::Format0(fds) => Some(usize::from(fds[g])),
            FdSelectSpec::Format3(ranges, sentinel) => ranges
                .iter()
                .enumerate()
                .find(|&(i, &(first, _))| {
                    let next = ranges.get(i + 1).map_or(*sentinel, |r| r.0);
                    (first..next).contains(&glyph)
                })
                .map(|(_, &(_, fd))| usize::from(fd)),
        };
        let mut model = CffModel {
            globals: &spec.globals,
            locals: fd.and_then(|fd| spec.fds.get(fd)).map(Vec::as_slice),
            max_stack: if spec.cff2 { 513 } else { 48 },
            tokens: 0,
            lines: 0,
            stack: 0,
            aborted: false,
        };
        model.run(&spec.glyphs[g], 0);

        let bounded = budget.is_bounded(glyph);
        if bounded {
            assert!(
                model.tokens <= limit,
                "{name} glyph {glyph}: budget says bounded, exact tokens {}",
                model.tokens
            );
            if well_formed[g] {
                let mut counter = OutlineCounter::default();
                let outlined = face
                    .outline_glyph(ttf_parser::GlyphId(glyph), &mut counter)
                    .is_some();
                assert_eq!(
                    outlined, !model.aborted,
                    "{name} glyph {glyph}: outline present"
                );
                if outlined {
                    assert_eq!(counter.lines, model.lines, "{name} glyph {glyph}: lines");
                }
            }
        }
        // Beyond the tokens, the dry run only charges the FDSelect scan
        // and Font DICT bytes of a CID font — tiny in this corpus.
        if 4 * model.tokens < limit {
            assert!(
                bounded,
                "{name} glyph {glyph}: exact tokens {} refused",
                model.tokens
            );
        }
    }
}

const RMOVETO: Tok = Tok::Op(21);
const RLINETO: Tok = Tok::Op(5);
const ENDCHAR: Tok = Tok::Op(14);

/// Local subroutines 1..=`levels`: level 1 first draws whatever operands
/// the caller left on the stack, every level but the last calls the next
/// `fan_out` times, the last draws one line. Subroutine 0 is unused.
fn nested_subrs(levels: usize, fan_out: usize) -> Vec<Vec<Tok>> {
    let mut subrs = vec![Vec::new()];
    for level in 1..=levels {
        let mut body = Vec::new();
        if level == 1 {
            body.push(RLINETO);
        }
        if level < levels {
            body.extend(std::iter::repeat_n(Tok::Local(level + 1), fan_out));
        } else {
            // Out and back, so millions of leaves keep the outline's
            // bounding box in range.
            body.extend([
                Tok::Num(10),
                Tok::Num(0),
                Tok::Num(-10),
                Tok::Num(0),
                RLINETO,
            ]);
        }
        subrs.push(body);
    }
    subrs
}

/// `0 0 rmoveto`, `prefix` operands, `1 callsubr` (and `endchar`).
fn prefixed_glyph(prefix: usize, cff2: bool) -> Vec<Tok> {
    let mut glyph = vec![Tok::Num(0), Tok::Num(0), RMOVETO];
    glyph.extend(std::iter::repeat_n(Tok::Num(1), prefix));
    glyph.push(Tok::Local(1));
    if !cff2 {
        glyph.push(ENDCHAR);
    }
    glyph
}

#[test]
fn cff_budget_agrees_with_exact_token_count_around_both_stack_limits() {
    for cff2 in [false, true] {
        let limit = if cff2 { 513 } else { 48 };
        let mut prefixes = vec![0, 2, 3, 46, 47, 48, 49, 60];
        if cff2 {
            prefixes.extend([100, 510, 511, 512, 513, 514, 600]);
        }
        for (levels, fan_out) in [(1, 1), (2, 2), (3, 16), (4, 16), (5, 16), (10, 2), (10, 16)] {
            let mut glyphs = vec![Vec::new()];
            let mut well_formed = vec![false];
            for &prefix in &prefixes {
                glyphs.push(prefixed_glyph(prefix, cff2));
                // rlineto needs a non-empty, even operand count, and the
                // subroutine number has to fit on the stack too.
                well_formed.push(prefix >= 2 && prefix % 2 == 0 && prefix < limit);
            }
            let spec = CffSpec {
                cff2,
                glyphs,
                globals: Vec::new(),
                fds: vec![nested_subrs(levels, fan_out)],
                fd_select: FdSelectSpec::NameKeyed,
            };
            let name = format!("cff2={cff2} levels {levels} fan-out {fan_out}");
            check_cff_font(&name, &spec, &well_formed);
        }
    }
}

#[test]
fn cff_budget_agrees_with_exact_token_count_for_random_subroutine_graphs() {
    let mut rng = Lcg(0x00C0_FFEE);
    for round in 0..30 {
        let cff2 = round % 2 == 1;
        let (local_count, global_count) = (2 + rng.next(5), 1 + rng.next(4));
        // Bodies only call later subroutines (locals may also call any
        // global), so nesting stays within the parser's limit of 10.
        let body = |rng: &mut Lcg, own: usize, is_local: bool| {
            let mut out = Vec::new();
            for _ in 0..rng.next(6) {
                match rng.next(4) {
                    0 | 1 => out.extend([
                        Tok::Num(10),
                        Tok::Num(5),
                        Tok::Num(-10),
                        Tok::Num(-5),
                        RLINETO,
                    ]),
                    2 if is_local && own + 1 < local_count => {
                        out.push(Tok::Local(own + 1 + rng.next(local_count - own - 1)));
                    }
                    2 | 3 if is_local => out.push(Tok::Global(rng.next(global_count))),
                    _ if !is_local && own + 1 < global_count => {
                        out.push(Tok::Global(own + 1 + rng.next(global_count - own - 1)));
                    }
                    _ => {}
                }
            }
            out
        };
        let locals: Vec<Vec<Tok>> = (0..local_count).map(|i| body(&mut rng, i, true)).collect();
        let globals: Vec<Vec<Tok>> = (0..global_count)
            .map(|i| body(&mut rng, i, false))
            .collect();
        let mut glyphs = vec![Vec::new()];
        for _ in 0..6 {
            let mut glyph = vec![Tok::Num(0), Tok::Num(0), RMOVETO];
            // Duplicated calls: shared subroutines are re-run every time.
            for _ in 0..=rng.next(8) {
                if rng.next(2) == 0 {
                    glyph.push(Tok::Local(rng.next(local_count)));
                } else {
                    glyph.push(Tok::Global(rng.next(global_count)));
                }
            }
            if !cff2 {
                glyph.push(ENDCHAR);
            }
            glyphs.push(glyph);
        }
        let well_formed = vec![true; glyphs.len()];
        let spec = CffSpec {
            cff2,
            glyphs,
            globals,
            fds: vec![locals],
            fd_select: FdSelectSpec::NameKeyed,
        };
        // Glyph 0 is empty: not valid, but trivially cheap.
        let mut well_formed = well_formed;
        well_formed[0] = false;
        check_cff_font(&format!("random round {round}"), &spec, &well_formed);
    }
}

#[test]
fn cff_budget_agrees_with_exact_token_count_for_cid_keyed_fonts() {
    let line = |dx: i16| vec![Tok::Num(dx), Tok::Num(0), RLINETO];
    // FD 0: one line. FD 1: two lines, then a 16^9 bomb in subr 1.
    let mut fd1 = vec![[line(20), line(30)].concat()];
    fd1.extend(nested_subrs(10, 16).into_iter().skip(1).map(|mut body| {
        // Re-index: nested_subrs numbers its levels from 1, as here.
        if body.first().is_some_and(|t| matches!(t, Tok::Op(5))) {
            body.remove(0);
        }
        body
    }));
    let fds = vec![vec![line(10)], fd1];
    let glyph = |subr: usize| vec![Tok::Num(0), Tok::Num(0), RMOVETO, Tok::Local(subr), ENDCHAR];
    // Glyphs 1..=6 call subr 0 of their FD; glyph 7 calls the bomb.
    let mut glyphs = vec![Vec::new()];
    glyphs.extend((0..6).map(|_| glyph(0)));
    glyphs.push(glyph(1));
    let mut well_formed = vec![true; glyphs.len()];
    well_formed[0] = false;

    let selects = [
        FdSelectSpec::Format0(vec![0, 0, 1, 1, 0, 1, 0, 1]),
        FdSelectSpec::Format3(vec![(0, 0), (2, 1), (4, 0), (5, 1), (6, 0), (7, 1)], 8),
        // Sentinel short of the last glyphs: they have no Font DICT.
        FdSelectSpec::Format3(vec![(0, 1), (3, 0)], 6),
    ];
    for (i, fd_select) in selects.into_iter().enumerate() {
        let spec = CffSpec {
            cff2: false,
            glyphs: glyphs.clone(),
            globals: Vec::new(),
            fds: fds.clone(),
            fd_select,
        };
        check_cff_font(&format!("cid select {i}"), &spec, &well_formed);
    }
}

/// Regression: the CFF2 dry run used CFF1's 48-entry operand stack, so 48
/// operands in front of a subroutine bomb made it stop ("parser error":
/// bounded) where the real CFF2 interpreter, with 513 entries, ran on.
#[test]
fn cff2_operand_prefix_bomb_is_refused() {
    let started = Instant::now();
    for prefix in [0usize, 48, 49, 400, 512] {
        let spec = CffSpec {
            cff2: true,
            glyphs: vec![
                Vec::new(),
                prefixed_glyph(2, true),
                prefixed_glyph(prefix, true),
            ],
            globals: Vec::new(),
            fds: vec![nested_subrs(10, 16)],
            fd_select: FdSelectSpec::NameKeyed,
        };
        let font = font_of(spec_cff_font(&spec));
        let tf = font.typeface_ref();
        assert!(
            !tf.is_glyph_outline_bounded(2),
            "prefix {prefix}: 16^9 calls"
        );
        assert!(tf.has_unbounded_glyph_outlines(), "prefix {prefix}");
        assert!(font.glyph_path(2).is_none(), "prefix {prefix}");
        assert_eq!(font.glyph_bounds(2), skia_rs_core::Rect::EMPTY);
    }
    // The same prefix in front of an ordinary subroutine still renders.
    let spec = CffSpec {
        cff2: true,
        glyphs: vec![Vec::new(), prefixed_glyph(400, true)],
        globals: Vec::new(),
        fds: vec![nested_subrs(2, 3)],
        fd_select: FdSelectSpec::NameKeyed,
    };
    let font = font_of(spec_cff_font(&spec));
    assert!(font.typeface_ref().is_glyph_outline_bounded(1));
    assert!(font.glyph_path(1).is_some(), "200 + 3 lines");
    assert!(started.elapsed() < time_bound(30), "bomb was interpreted");
}

/// Regression: the parser scans `FDSelect` format 3 linearly for every glyph
/// that calls a local subroutine; the dry run did the same 65535 times
/// without charging it (8 s for a 0.5 MB font).
#[test]
fn fdselect_format3_scan_is_charged() {
    let num_glyphs: u16 = 65_535;
    // 65534 empty ranges: no glyph is ever found, every lookup reads all.
    let ranges = vec![(0u16, 0u8); 65_534];
    let spec = CffSpec {
        cff2: false,
        glyphs: vec![vec![Tok::Local(0)]; usize::from(num_glyphs)],
        globals: Vec::new(),
        fds: vec![vec![Vec::new()]],
        fd_select: FdSelectSpec::Format3(ranges, 0),
    };
    let table = spec_cff_table(&spec);
    let font = spec_cff_font(&spec);
    let face = ttf_parser::Face::parse(&font, 0).unwrap();
    assert_eq!(
        face.tables().cff.map(|cff| cff.number_of_glyphs()),
        Some(num_glyphs)
    );

    let started = Instant::now();
    let budget = CffBudget::compute_cff1(&table, num_glyphs);
    let elapsed = started.elapsed();
    assert!(budget.is_bounded(1), "one scan is within a glyph's budget");
    assert!(
        !budget.is_bounded(60_000),
        "font-wide budget exhausted by the scans: fails closed"
    );
    assert!(budget.any_over());
    assert!(elapsed < time_bound(30), "dry run took {elapsed:?}");
}

// =============================================================================
// COLR
// =============================================================================

/// Exact cost of `colr::Table::paint` for one glyph in the budget's work
/// units, plus the painter callbacks, without memoisation.
struct ColrModel<'s> {
    spec: &'s ColrSpec,
    units: u64,
    paints: u64,
    outlines: u64,
    /// The parser cut the walk short (depth limit or cycle) somewhere.
    pruned: bool,
    /// A base glyph is listed twice: which record the parser's binary
    /// search finds is not modelled, the costliest is assumed.
    ambiguous: bool,
}

impl ColrModel<'_> {
    const CAP: u64 = MAX_COLR_PAINT_WORK as u64;
    const NODE: u64 = 64;

    fn capped(&self) -> bool {
        self.units > Self::CAP
    }

    fn glyph(&mut self, glyph: u16, depth: u8) {
        let roots: Vec<usize> = self
            .spec
            .v1
            .iter()
            .filter(|&&(g, _)| g == glyph)
            .map(|&(_, root)| root)
            .collect();
        if roots.len() > 1 {
            self.ambiguous = true;
        }
        if !roots.is_empty() {
            self.units += u64::from(self.spec.clips);
            let (before, mut worst) = (self.units, self.units);
            for root in roots {
                self.units = before;
                self.paint(root, depth);
                worst = worst.max(self.units);
            }
            self.units = worst;
            return;
        }
        let records: Vec<u16> = self
            .spec
            .v0
            .iter()
            .filter(|&&(g, _)| g == glyph)
            .map(|&(_, layers)| layers)
            .collect();
        if records.len() > 1 {
            self.ambiguous = true;
        }
        let layers = u64::from(records.into_iter().max().unwrap_or(0));
        self.units += layers * Self::NODE;
        self.paints += layers;
        self.outlines += layers;
    }

    fn paint(&mut self, index: usize, depth: u8) {
        if self.capped() {
            return;
        }
        if depth >= 64 {
            self.pruned = true;
            return;
        }
        self.units += Self::NODE;
        match &self.spec.paints[index] {
            PaintSpec::Layers(children) => {
                for &child in children {
                    self.units += 1;
                    self.paint(child, depth + 1);
                    if self.capped() {
                        return;
                    }
                }
            }
            PaintSpec::Solid => self.paints += 1,
            PaintSpec::Linear(stops) => {
                self.paints += 1;
                self.units += u64::from(*stops);
            }
            PaintSpec::Glyph(child) => {
                self.outlines += 1;
                self.paint(*child, depth + 1);
            }
            PaintSpec::ColrGlyph(glyph) => self.glyph(*glyph, depth + 1),
            PaintSpec::Translate(child) => self.paint(*child, depth + 1),
            PaintSpec::Composite(source, backdrop)
            | PaintSpec::CompositeWith(source, _, backdrop) => {
                self.paint(*backdrop, depth + 1);
                self.paint(*source, depth + 1);
            }
        }
    }
}

/// Counts painter callbacks of the real parser.
#[derive(Default)]
struct PaintCounter {
    paints: u64,
    outlines: u64,
}

impl<'a> ttf_parser::colr::Painter<'a> for PaintCounter {
    fn outline_glyph(&mut self, _: ttf_parser::GlyphId) {
        self.outlines += 1;
    }
    fn paint(&mut self, _: ttf_parser::colr::Paint<'a>) {
        self.paints += 1;
    }
    fn push_clip(&mut self) {}
    fn push_clip_box(&mut self, _: ttf_parser::colr::ClipBox) {}
    fn pop_clip(&mut self) {}
    fn push_layer(&mut self, _: ttf_parser::colr::CompositeMode) {}
    fn pop_layer(&mut self) {}
    fn push_transform(&mut self, _: ttf_parser::Transform) {}
    fn pop_transform(&mut self) {}
}

fn check_colr_font(name: &str, spec: &ColrSpec) {
    let table = spec_colr_table(spec);
    let budget = ColrBudget::compute_for_axes(&table, 0);
    let font = spec_colr_font(spec, 8);
    let face = ttf_parser::Face::parse(&font, 0).expect("synthetic font parses");
    assert!(face.tables().colr.is_some(), "{name}: parser accepts COLR");
    let limit = u64::from(MAX_COLR_PAINT_WORK);
    let black = ttf_parser::RgbaColor::new(0, 0, 0, 255);

    let mut glyphs: Vec<u16> = spec.v1.iter().map(|&(g, _)| g).collect();
    glyphs.sort_unstable();
    glyphs.dedup();
    for glyph in glyphs {
        let mut model = ColrModel {
            spec,
            units: 0,
            paints: 0,
            outlines: 0,
            pruned: false,
            ambiguous: false,
        };
        model.glyph(glyph, 0);
        let bounded = budget.is_bounded(glyph);
        if bounded {
            assert!(
                model.units <= limit,
                "{name} glyph {glyph}: budget says bounded, exact cost {}",
                model.units
            );
            assert!(!model.pruned, "{name} glyph {glyph}: too deep / cyclic");
            if model.units <= limit / 16 {
                let mut counter = PaintCounter::default();
                face.paint_color_glyph(ttf_parser::GlyphId(glyph), 0, black, &mut counter);
                if model.ambiguous {
                    assert!(counter.paints <= model.paints, "{name} glyph {glyph}");
                } else {
                    assert_eq!(counter.paints, model.paints, "{name} glyph {glyph}: paints");
                    assert_eq!(
                        counter.outlines, model.outlines,
                        "{name} glyph {glyph}: outlines"
                    );
                }
            }
        }
        if !model.pruned && 2 * model.units < limit {
            assert!(
                bounded,
                "{name} glyph {glyph}: exact cost {} refused",
                model.units
            );
        }
    }
}

/// `Glyph -> Solid` appended to `paints`; returns the `Glyph` index.
fn leaf(paints: &mut Vec<PaintSpec>) -> usize {
    let at = paints.len();
    paints.push(PaintSpec::Glyph(at + 1));
    paints.push(PaintSpec::Solid);
    at
}

#[test]
fn colr_budget_agrees_with_exact_cost_for_layer_trees_and_shared_subgraphs() {
    // Nested PaintColrLayers, every level listing the next `fan_out` times.
    for fan_out in [1usize, 2, 16, 255] {
        for depth in [1usize, 2, 3, 6] {
            let mut paints = Vec::new();
            for level in 0..depth {
                paints.push(PaintSpec::Layers(vec![level + 1; fan_out]));
            }
            leaf(&mut paints);
            let spec = ColrSpec {
                paints,
                v1: (0..depth)
                    .map(|l| (u16::try_from(l + 1).unwrap(), l))
                    .collect(),
                ..ColrSpec::default()
            };
            check_colr_font(&format!("layers fan-out {fan_out} depth {depth}"), &spec);
        }
    }

    // Diamonds: PaintComposite(next, next) wrapped in a translate, 2^k leaves.
    let mut paints = Vec::new();
    let levels = 24usize;
    for level in 0..levels {
        paints.push(PaintSpec::Translate(2 * level + 1));
        paints.push(PaintSpec::Composite(2 * level + 2, 2 * level + 2));
    }
    leaf(&mut paints);
    let spec = ColrSpec {
        paints,
        // Glyph ids need not exist as outlines for the budget.
        v1: (0..levels)
            .map(|l| (u16::try_from(l + 1).unwrap(), 2 * l))
            .collect(),
        ..ColrSpec::default()
    };
    check_colr_font("composite diamonds", &spec);

    // Gradients: stops are charged to the paint that owns them.
    for stops in [0u16, 3, 1000, 65_535] {
        for fan_out in [1usize, 60, 255] {
            let spec = ColrSpec {
                paints: vec![
                    PaintSpec::Layers(vec![1; fan_out]),
                    PaintSpec::Glyph(2),
                    PaintSpec::Linear(stops),
                ],
                v1: vec![(1, 0), (2, 1)],
                ..ColrSpec::default()
            };
            check_colr_font(&format!("{fan_out} gradients of {stops} stops"), &spec);
        }
    }

    // Too deep for the parser (66 nested translates) and a glyph cycle.
    let mut paints: Vec<PaintSpec> = (0..66).map(|i| PaintSpec::Translate(i + 1)).collect();
    leaf(&mut paints);
    let cycle = paints.len();
    paints.push(PaintSpec::ColrGlyph(2));
    let spec = ColrSpec {
        paints,
        v1: vec![(1, 0), (2, cycle), (3, 10)],
        ..ColrSpec::default()
    };
    let budget = ColrBudget::compute_for_axes(&spec_colr_table(&spec), 0);
    assert!(!budget.is_bounded(1), "66 levels");
    assert!(!budget.is_bounded(2), "PaintColrGlyph naming its own glyph");
    assert!(budget.is_bounded(3), "58 levels");
    check_colr_font("deep and cyclic", &spec);
}

#[test]
fn colr_budget_agrees_with_exact_cost_for_colr_glyph_hops_and_clip_lists() {
    for clips in [0u32, 10, 1000, 20_000, 100_000] {
        for hops in [1usize, 16, 255] {
            for via_v0 in [false, true] {
                let mut paints = vec![
                    PaintSpec::Layers(vec![1; hops]),
                    PaintSpec::ColrGlyph(if via_v0 { 5 } else { 2 }),
                ];
                let target = leaf(&mut paints);
                let spec = ColrSpec {
                    paints,
                    v1: vec![(1, 0), (2, target)],
                    v0: vec![(5, 3)],
                    clips,
                };
                let name = format!("{hops} hops, {clips} clips, v0 target {via_v0}");
                check_colr_font(&name, &spec);
            }
        }
    }

    // v0 targets of every size, and duplicate base records (v0 and v1).
    for layers in [0u16, 1, 100, 1024, 65_535] {
        for hops in [1usize, 2, 64, 255] {
            let mut paints = vec![PaintSpec::Layers(vec![1; hops]), PaintSpec::ColrGlyph(5)];
            let small = leaf(&mut paints);
            let big = paints.len();
            paints.push(PaintSpec::Layers(vec![small; 200]));
            let spec = ColrSpec {
                paints,
                v1: vec![(1, 0), (2, small), (2, big), (3, big)],
                v0: vec![(5, 0), (5, layers), (5, layers), (6, 1)],
                clips: 0,
            };
            check_colr_font(&format!("{hops} hops to {layers} v0 layers"), &spec);
        }
    }
}

/// Regression: every `PaintColrGlyph` makes the parser scan the whole
/// `ClipList` again; 20400 hops over 400k clip records passed the node
/// budget and took 70 s to paint.
#[test]
fn colr_glyph_hops_times_clip_list_is_refused() {
    // Glyph 2: Layers(255 x M), M = Layers(80 x G), G = PaintColrGlyph(3).
    let mut paints = vec![
        PaintSpec::Layers(vec![1; 255]),
        PaintSpec::Layers(vec![2; 80]),
        PaintSpec::ColrGlyph(3),
    ];
    let target = leaf(&mut paints);
    let spec = |clips: u32| ColrSpec {
        paints: paints.clone(),
        v1: vec![(2, 0), (3, target)],
        v0: Vec::new(),
        clips,
    };

    let started = Instant::now();
    let font = font_of(spec_colr_font(&spec(400_000), 4));
    let tf = font.typeface_ref();
    assert!(font.glyph_is_color(2));
    assert!(!tf.is_color_glyph_bounded(2), "20400 x 400k record reads");
    assert!(font.glyph_color_layers(2, 0, 0xFF00_0000).is_none());
    // The hop target on its own is one scan: fine.
    assert!(tf.is_color_glyph_bounded(3));
    assert_eq!(
        font.glyph_color_layers(3, 0, 0xFF00_0000).map(|l| l.len()),
        Some(1)
    );
    assert!(
        started.elapsed() < time_bound(30),
        "clip list was scanned per hop"
    );

    // Without a clip list the same graph is ordinary and still renders.
    let font = font_of(spec_colr_font(&spec(0), 4));
    assert!(font.typeface_ref().is_color_glyph_bounded(2));
    assert_eq!(
        font.glyph_color_layers(2, 0, 0xFF00_0000).map(|l| l.len()),
        Some(20_400)
    );
}

/// Regression: for a v0 glyph listed twice the budget kept the first
/// record's layer count while the parser's binary search can land on the
/// other, so `(g, 0 layers)` in front of `(g, 65535 layers)` made a
/// `PaintColrGlyph` hop free.
#[test]
fn duplicate_v0_records_use_the_largest_layer_count() {
    let spec = ColrSpec {
        paints: vec![PaintSpec::Layers(vec![1; 255]), PaintSpec::ColrGlyph(5)],
        v1: vec![(1, 0)],
        v0: vec![(5, 0), (5, 65_535), (5, 65_535)],
        clips: 0,
    };
    let started = Instant::now();
    let font = font_of(spec_colr_font(&spec, 8));
    assert!(
        !font.typeface_ref().is_color_glyph_bounded(1),
        "255 hops x 65535 layers"
    );
    assert!(font.glyph_color_layers(1, 0, 0xFF00_0000).is_none());
    assert!(started.elapsed() < time_bound(30));

    // A single small record keeps the glyph renderable.
    let spec = ColrSpec {
        v0: vec![(5, 2)],
        ..spec
    };
    let font = font_of(spec_colr_font(&spec, 8));
    assert!(font.typeface_ref().is_color_glyph_bounded(1));
    assert_eq!(
        font.glyph_color_layers(1, 0, 0xFF00_0000).map(|l| l.len()),
        Some(510)
    );
}

// =============================================================================
// Shaper panics
// =============================================================================

/// `rustybuzz` 0.18 computes glyph extents as `y_min - y_max` in `i16`
/// (`hb/face.rs`) while positioning marks without `GPOS`; a glyph taller
/// than 32767 units overflows there, which panics in builds with overflow
/// checks. `Shaper::shape` must turn that into `None`, and layout must
/// fall back to unshaped glyphs rather than crash.
#[cfg(feature = "shaping")]
#[test]
fn shaper_overflow_panic_in_mark_fallback_is_contained() {
    // Glyph 1 ('a') and glyph 2 (U+0301 COMBINING ACUTE ACCENT) both span
    // y = -32768..=16384.
    let glyphs = [
        crate::test_fonts::spec_glyf_and_loca(&[GlyphSpec::Simple]).0,
        overflowing_bbox_glyph(),
        overflowing_bbox_glyph(),
    ];
    let mut glyf = Vec::new();
    let mut loca = Vec::new();
    for glyph in &glyphs {
        loca.extend_from_slice(&u32::try_from(glyf.len()).unwrap().to_be_bytes());
        glyf.extend_from_slice(glyph);
        glyf.resize(glyf.len().next_multiple_of(4), 0);
    }
    loca.extend_from_slice(&u32::try_from(glyf.len()).unwrap().to_be_bytes());
    let data = truetype_font(
        glyf,
        loca,
        3,
        vec![(b"cmap", cmap_table(&[(0x61, 1), (0x301, 2)]))],
    );
    let font = font_of(data);
    assert_eq!(font.char_to_glyph('a'), 1);
    assert_eq!(font.char_to_glyph('\u{301}'), 2);
    let text = "a\u{301}";

    // Must return, whatever the build profile.
    let shaped = crate::Shaper::new().shape(
        text,
        &font,
        crate::TextDirection::Ltr,
        crate::Script::LATIN,
        None,
    );
    if cfg!(debug_assertions) {
        assert!(
            shaped.is_none(),
            "the overflow panic becomes a failed shape"
        );
    }
    // Text without a mark never reaches the fallback positioning.
    assert!(
        crate::Shaper::new()
            .shape(
                "a",
                &font,
                crate::TextDirection::Ltr,
                crate::Script::LATIN,
                None
            )
            .is_some()
    );

    // Every other entry point that shapes goes through `Shaper::shape`.
    assert!(
        crate::ParagraphLayout::layout(text, &font, 1.0e6, &crate::Shaper::new()).is_none()
            || !cfg!(debug_assertions)
    );
    let style = crate::TextStyle {
        font: font.clone(),
        ..crate::TextStyle::default()
    };
    let mut builder = crate::ParagraphBuilder::new(crate::ParagraphStyle::default());
    builder.push_style(&style);
    builder.add_text(text);
    let mut paragraph = builder.build();
    paragraph.layout(1.0e6);
    assert_eq!(paragraph.line_count(), 1);
    let glyph_count: usize = paragraph.lines()[0]
        .fragments
        .iter()
        .map(|f| f.glyphs.len())
        .sum();
    assert_eq!(glyph_count, 2, "cmap fallback lays out both glyphs");
    assert!(font.measure_text(text).is_finite());
}

// =============================================================================
// gvar
// =============================================================================

/// Exact number of iterator steps `gvar::VariationTuples::apply` spends on
/// one simple glyph at the default instance, following
/// `gvar::infer_deltas` loop by loop (every listed point has a delta).
///
/// `contours` are the contour lengths; each active tuple is `None` (all
/// points) or the sorted list of points it has deltas for.
fn exact_gvar_apply_steps(contours: &[u16], tuples: &[Option<Vec<u16>>]) -> u64 {
    let total: usize = contours.iter().map(|&c| usize::from(c)).sum();
    // Per point: its contour and whether it ends it.
    let mut contour_of = Vec::with_capacity(total);
    let mut is_last = Vec::with_capacity(total);
    for (c, &len) in contours.iter().enumerate() {
        for i in 0..len {
            contour_of.push(c);
            is_last.push(i + 1 == len);
        }
    }
    let mut steps = 0u64;
    for tuple in tuples {
        let Some(listed) = tuple else {
            steps += total as u64; // one delta per point
            continue;
        };
        let mut set = vec![false; total];
        for &p in listed {
            if let Some(slot) = set.get_mut(usize::from(p)) {
                *slot = true;
            }
        }
        // `tuple.prev_point`: a point of the current contour got a delta.
        let mut have_prev = false;
        for i in 0..total {
            steps += 1; // set_points.next()
            if set[i] {
                steps += 1; // deltas.next()
                have_prev = true;
            } else {
                let inferable = if have_prev {
                    true
                } else {
                    // Scan the points after `i` (to the end of whatever
                    // contour they are in) for the last one with a delta.
                    let mut found = false;
                    for j in i + 1..total {
                        steps += 1;
                        found |= set[j];
                        if is_last[j] {
                            break;
                        }
                    }
                    found
                };
                if inferable {
                    let mut next = false;
                    if !is_last[i] {
                        for j in i + 1..total {
                            steps += 1;
                            if set[j] {
                                next = true;
                                break;
                            }
                            if is_last[j] {
                                break;
                            }
                        }
                    }
                    if !next {
                        // Restart: rebuild the delta iterator, then walk
                        // from the first point of the glyph.
                        steps += listed.len() as u64;
                        let mut contour = 0;
                        for j in 0..total {
                            steps += 1;
                            if contour != contour_of[i] {
                                contour = contour_of.get(j + 1).copied().unwrap_or(usize::MAX);
                                if is_last[j] && contour == usize::MAX {
                                    break;
                                }
                                continue;
                            }
                            if set[j] || is_last[j] {
                                break;
                            }
                        }
                    }
                }
            }
            if is_last[i] {
                have_prev = false;
            }
        }
    }
    steps
}

/// The documented upper bound the budget charges for applying `tuples`
/// to `points` points (see `GlyfBudget::compute_with_gvar`).
fn charged_gvar_apply_steps(points: u64, tuples: &[Option<Vec<u16>>]) -> u64 {
    tuples
        .iter()
        .map(|tuple| {
            tuple.as_ref().map_or(points, |listed| {
                points * (3 * points + listed.len() as u64 + 2)
            })
        })
        .sum()
}

/// A font with glyph 0 (triangle) and glyph 1 (`contours`, all points at
/// the origin) whose `gvar` data is `variations`; returns the raw tables
/// too.
fn variable_font(
    glyphs: &[Vec<u8>],
    variations: &[Option<crate::test_fonts::GvarGlyph>],
    axes: u16,
) -> (Vec<u8>, Vec<u8>, Vec<u8>, Vec<u8>) {
    let mut glyf = Vec::new();
    let mut loca = Vec::new();
    for glyph in glyphs {
        loca.extend_from_slice(&u32::try_from(glyf.len()).unwrap().to_be_bytes());
        glyf.extend_from_slice(glyph);
        glyf.resize(glyf.len().next_multiple_of(4), 0);
    }
    loca.extend_from_slice(&u32::try_from(glyf.len()).unwrap().to_be_bytes());
    let gvar = crate::test_fonts::gvar_table(variations, axes);
    let mut extra: Vec<(&'static [u8; 4], Vec<u8>)> = vec![(b"gvar", gvar.clone())];
    if axes > 0 {
        extra.push((b"fvar", crate::test_fonts::fvar_table(axes)));
    }
    let font = truetype_font(
        glyf.clone(),
        loca.clone(),
        u16::try_from(glyphs.len()).unwrap(),
        extra,
    );
    (font, glyf, loca, gvar)
}

/// Regression (adversarial review): a tuple that applies at the default
/// instance and lists only the last point makes `gvar::infer_deltas`
/// rescan the whole glyph for every other point — 4.6 s for one 50000-
/// point glyph in a font of under a kilobyte, with the budget saying
/// "bounded".
#[test]
fn gvar_sparse_tuple_quadratic_bomb_is_refused() {
    use crate::test_fonts::{GvarGlyph, TuplePoints, TupleSpec, many_point_glyph};
    let points: u16 = 50_000;
    let variations = [
        None,
        Some(GvarGlyph {
            points,
            shared: None,
            tuples: vec![TupleSpec {
                peak: 0,
                points: TuplePoints::Private(vec![points - 1]),
            }],
        }),
    ];
    let glyphs = || {
        vec![
            crate::test_fonts::spec_glyf_and_loca(&[GlyphSpec::Simple]).0,
            many_point_glyph(&[points]),
        ]
    };
    let (data, ..) = variable_font(&glyphs(), &variations, 1);
    assert!(data.len() < 1500, "{} bytes", data.len());
    let face = ttf_parser::Face::parse(&data, 0).unwrap();
    assert!(face.tables().gvar.is_some() && face.is_variable());

    let started = Instant::now();
    let font = font_of(data);
    let tf = font.typeface_ref();
    assert!(!tf.is_glyph_outline_bounded(1), "50000^2 point rescans");
    assert!(tf.is_glyph_outline_bounded(0));
    assert!(tf.has_unbounded_glyph_outlines());
    assert!(font.glyph_path(1).is_none());
    assert_eq!(font.glyph_bounds(1), skia_rs_core::Rect::EMPTY);
    let origin = [skia_rs_core::Point::new(0.0, 0.0)];
    assert_eq!(
        font.glyph_intercepts(&[1], &origin, -10.0, 10.0),
        Vec::<f32>::new()
    );
    assert!(font.glyph_paths(&[1])[0].is_none());
    // The advance of a refused glyph comes straight from `hmtx`: the
    // parser's phantom-point path walks the same tuples.
    assert_eq!(font.glyph_advance(1), 500.0);
    assert!(
        crate::Shaper::new()
            .shape(
                "A",
                &font,
                crate::TextDirection::Ltr,
                crate::Script::LATIN,
                None
            )
            .is_none(),
        "the shaper never sees the font"
    );
    assert!(started.elapsed() < time_bound(30), "the tuple was applied");

    // Without `fvar` the parser has no coordinates and never reads the
    // glyph's variation data: nothing to refuse.
    let (data, ..) = variable_font(&glyphs(), &variations, 0);
    let font = font_of(data);
    assert!(font.typeface_ref().is_glyph_outline_bounded(1));
    assert!(!font.typeface_ref().has_unbounded_glyph_outlines());
}

/// `(name, shared point numbers, tuples as (peak, points))`.
type TupleCase = (
    &'static str,
    Option<Vec<u16>>,
    Vec<(i16, crate::test_fonts::TuplePoints)>,
);

#[test]
#[allow(
    clippy::too_many_lines,
    reason = "one corpus loop; the cases read best next to the assertions they feed"
)]
fn gvar_budget_bounds_exact_infer_deltas_work() {
    use crate::glyph_budget::MAX_GLYPH_OUTLINE_WORK;
    use crate::test_fonts::{GvarGlyph, TuplePoints, TupleSpec, many_point_glyph};
    let limit = u64::from(MAX_GLYPH_OUTLINE_WORK);
    let triangle = crate::test_fonts::spec_glyf_and_loca(&[GlyphSpec::Simple]).0;

    for total in [8u16, 60, 300, 700, 1000, 1500, 4000, 20_000] {
        for layout in 0..3 {
            let contours: Vec<u16> = match layout {
                0 => vec![total],
                1 => vec![total / 4; 4],
                _ => std::iter::repeat_n(8, usize::from(total / 8)).collect(),
            };
            let points: u16 = contours.iter().sum();
            let every = |step: usize| -> Vec<u16> { (0..points).step_by(step).collect() };
            // (name, shared point numbers, tuples as (peak, points)).
            let private = |listed: Vec<u16>| (0i16, TuplePoints::Private(listed));
            let cases: Vec<TupleCase> = vec![
                ("dense", None, vec![(0, TuplePoints::All)]),
                ("first point", None, vec![private(vec![0])]),
                ("last point", None, vec![private(vec![points - 1])]),
                ("middle point", None, vec![private(vec![points / 2])]),
                ("every third", None, vec![private(every(3))]),
                ("every point listed", None, vec![private(every(1))]),
                (
                    "three sparse",
                    None,
                    vec![
                        private(vec![1]),
                        private(every(7)),
                        private(vec![points - 2]),
                    ],
                ),
                (
                    "shared numbers, dense and sparse",
                    Some(every(5)),
                    vec![
                        (0, TuplePoints::Shared),
                        (0, TuplePoints::All),
                        (0, TuplePoints::Shared),
                    ],
                ),
                (
                    "twelve tuples away from the default instance",
                    Some(vec![points - 1]),
                    (0..12)
                        .map(|i| {
                            let points = if i % 2 == 0 {
                                TuplePoints::Shared
                            } else {
                                TuplePoints::Private(vec![0])
                            };
                            (0x4000, points)
                        })
                        .collect(),
                ),
            ];
            for (name, shared, tuples) in cases {
                // What the parser applies at the default instance.
                let active: Vec<Option<Vec<u16>>> = tuples
                    .iter()
                    .filter(|(peak, _)| *peak == 0)
                    .map(|(_, listed)| match listed {
                        TuplePoints::All => None,
                        TuplePoints::Private(listed) => Some(listed.clone()),
                        TuplePoints::Shared => shared.clone(),
                    })
                    .collect();
                let glyph = GvarGlyph {
                    points,
                    shared,
                    tuples: tuples
                        .iter()
                        .map(|(peak, listed)| TupleSpec {
                            peak: *peak,
                            points: listed.clone(),
                        })
                        .collect(),
                };
                let (font, glyf, loca, gvar) = variable_font(
                    &[triangle.clone(), many_point_glyph(&contours)],
                    &[None, Some(glyph)],
                    2,
                );
                let budget = GlyfBudget::compute_with_gvar(&glyf, &loca, true, 2, Some(&gvar), 2);
                let bounded = budget.is_bounded(1);
                let what = format!("{points} points, layout {layout}, {name}");

                let charged = charged_gvar_apply_steps(u64::from(points), &active);
                // Decoding and walking the points: a few steps per point
                // and listed point number, far below the tolerance.
                let overhead = 64 * (u64::from(points) + 64);
                if 2 * (charged + overhead) < limit {
                    assert!(bounded, "{what}: charged {charged} steps, refused");
                }
                if active.is_empty() {
                    assert!(bounded, "{what}: no tuple applies");
                }
                // The exact count is quadratic to compute: skip it where
                // the verdict is already decided by the size alone.
                if points <= 4000 {
                    let exact = exact_gvar_apply_steps(&contours, &active);
                    assert!(
                        exact <= charged + u64::from(points),
                        "{what}: exact {exact} steps exceed the charged {charged}"
                    );
                    if bounded {
                        assert!(exact <= limit, "{what}: bounded, exact {exact} steps");
                    }
                } else if !active.iter().all(Option::is_none) {
                    assert!(!bounded, "{what}: quadratic in {points} points");
                }

                if bounded {
                    // The parser walks the glyph the model describes.
                    let face = ttf_parser::Face::parse(&font, 0).unwrap();
                    let mut counter = OutlineCounter::default();
                    face.outline_glyph(ttf_parser::GlyphId(1), &mut counter);
                    assert_eq!(counter.moves, contours.len() as u64, "{what}: contours");
                }
            }
        }
    }
}

#[test]
fn gvar_budget_charges_composites_through_their_components() {
    use crate::test_fonts::{GvarGlyph, TuplePoints, TupleSpec, many_point_glyph};
    let triangle = crate::test_fonts::spec_glyf_and_loca(&[GlyphSpec::Simple]).0;
    let composite = |child: u16, count: usize| {
        crate::test_fonts::spec_glyf_and_loca(&[GlyphSpec::Composite(vec![
            (child, ARGS_XY);
            count
        ])])
        .0
    };
    let sparse = |points: u16, listed: u16| GvarGlyph {
        points,
        shared: None,
        tuples: vec![TupleSpec {
            peak: 0,
            points: TuplePoints::Private(vec![listed]),
        }],
    };
    // Glyph 1: 600 points with a sparse tuple (about 1.1M steps: fine on
    // its own). Glyph 2: three of them (fine). Glyph 3: eight of them
    // (over). Glyph 4: components of the triangle with their own sparse
    // tuple (composites only step the iterators: fine).
    let glyphs = vec![
        triangle,
        many_point_glyph(&[600]),
        composite(1, 3),
        composite(1, 8),
        composite(0, 5),
    ];
    let variations = [None, Some(sparse(600, 599)), None, None, Some(sparse(5, 4))];
    let (data, glyf, loca, gvar) = variable_font(&glyphs, &variations, 1);
    let budget = GlyfBudget::compute_with_gvar(&glyf, &loca, true, 5, Some(&gvar), 1);
    assert!(budget.is_bounded(1));
    assert!(budget.is_bounded(2), "3 x 1.1M steps");
    assert!(!budget.is_bounded(3), "8 x 1.1M steps");
    assert!(budget.is_bounded(4));
    // Without the gvar table (or with a different axis count) the same
    // glyphs are plain composites.
    let plain = GlyfBudget::compute(&glyf, &loca, true, 5);
    assert!(plain.is_bounded(3));
    let mismatched = GlyfBudget::compute_with_gvar(&glyf, &loca, true, 5, Some(&gvar), 3);
    assert!(mismatched.is_bounded(3));

    let face = ttf_parser::Face::parse(&data, 0).unwrap();
    for (glyph, moves) in [(2u16, 3u64), (4, 5)] {
        let mut counter = OutlineCounter::default();
        face.outline_glyph(ttf_parser::GlyphId(glyph), &mut counter);
        assert_eq!(counter.moves, moves, "glyph {glyph}");
    }
    let font = font_of(data);
    assert!(font.glyph_path(3).is_none());
    assert!(font.glyph_path(4).is_some());
}

#[test]
fn ordinary_variable_glyph_is_not_refused_and_matches_parser() {
    use crate::test_fonts::{GvarGlyph, TuplePoints, TupleSpec, zigzag_glyph};
    let points: u16 = 300;
    // A dozen dense tuples away from the default instance, two dense ones
    // that apply there, and — as real fonts have — sparse tuples that do
    // not apply at the default instance.
    let mut tuples: Vec<TupleSpec> = (0..12)
        .map(|i| TupleSpec {
            peak: 0x1000 * (i % 4 + 1),
            points: TuplePoints::All,
        })
        .collect();
    tuples.extend((0..2).map(|_| TupleSpec {
        peak: 0,
        points: TuplePoints::All,
    }));
    tuples.extend((0..6).map(|i| TupleSpec {
        peak: -0x4000,
        points: TuplePoints::Private((i..points).step_by(9).collect()),
    }));
    let variations = [
        None,
        Some(GvarGlyph {
            points,
            shared: None,
            tuples,
        }),
    ];
    let glyphs = vec![
        crate::test_fonts::spec_glyf_and_loca(&[GlyphSpec::Simple]).0,
        zigzag_glyph(points),
    ];
    let (data, ..) = variable_font(&glyphs, &variations, 3);
    let face = ttf_parser::Face::parse(&data, 0).unwrap();
    assert!(face.tables().gvar.is_some() && face.is_variable());
    let mut counter = OutlineCounter::default();
    let bbox = face
        .outline_glyph(ttf_parser::GlyphId(1), &mut counter)
        .expect("parser outlines the glyph");
    assert_eq!((counter.moves, counter.lines), (1, 300));

    let font = font_of(data);
    let tf = font.typeface_ref();
    assert!(tf.is_glyph_outline_bounded(1));
    assert!(!tf.has_unbounded_glyph_outlines());
    assert!(!tf.has_costly_metric_variations());
    let path = font.glyph_path(1).expect("outline");
    // move + 300 lines (the last one closes the zigzag) + close.
    assert_eq!(path.verb_count(), 302);
    let expected = skia_rs_core::Rect::new(
        f32::from(bbox.x_min),
        -f32::from(bbox.y_max),
        f32::from(bbox.x_max),
        -f32::from(bbox.y_min),
    );
    assert_eq!(path.bounds(), expected);
    assert_eq!(font.glyph_bounds(1), expected);
    assert_eq!(font.glyph_advance(1), 500.0);
}

/// A variation store whose delta sets reference tens of thousands of
/// regions makes every advance / positioning delta that expensive; such
/// a font keeps its `hmtx` advances and is not shaped.
#[test]
fn costly_metric_variation_store_disables_per_glyph_deltas() {
    use crate::test_fonts::{fvar_table, hvar_table};
    let build = |regions: u16| {
        let (glyf, loca) = spec_glyf_and_loca(&[GlyphSpec::Simple, GlyphSpec::Simple]);
        truetype_font(
            glyf,
            loca,
            2,
            vec![
                (b"cmap", cmap_table(&[(0x61, 1)])),
                (b"fvar", fvar_table(1)),
                (b"HVAR", hvar_table(regions)),
            ],
        )
    };
    let shape = |font: &Font| {
        crate::Shaper::new().shape(
            "a",
            font,
            crate::TextDirection::Ltr,
            crate::Script::LATIN,
            None,
        )
    };

    let started = Instant::now();
    let data = build(60_000);
    let face = ttf_parser::Face::parse(&data, 0).unwrap();
    assert!(face.tables().hvar.is_some() && face.is_variable());
    let font = font_of(data);
    assert!(font.typeface_ref().has_costly_metric_variations());
    assert_eq!(font.glyph_advance(1), 500.0);
    assert!(font.measure_text("aaaa").is_finite());
    assert!(shape(&font).is_none());
    assert!(started.elapsed() < time_bound(30));

    // The threshold itself is refused (one axis, so cost == region count).
    let at_limit = u16::try_from(crate::glyph_budget::MAX_VARIATION_DELTA_WORK).unwrap();
    assert!(
        font_of(build(at_limit))
            .typeface_ref()
            .has_costly_metric_variations()
    );
    assert!(
        !font_of(build(at_limit - 1))
            .typeface_ref()
            .has_costly_metric_variations()
    );

    let font = font_of(build(8));
    assert!(!font.typeface_ref().has_costly_metric_variations());
    assert_eq!(font.glyph_advance(1), 500.0);
    assert!(shape(&font).is_some());
}

/// A `PaintComposite` whose source is an empty `PaintColrLayers` still
/// composites: with `SourceIn` it erases the backdrop, so the glyph's
/// layers record the empty source group with a transparent layer.
#[test]
fn colr_empty_composite_sources_are_recorded() {
    for (mode, recorded) in [(5u8, true), (0, true), (11, false), (3, false)] {
        // 0: PaintComposite(source 1, mode, backdrop 2);
        // 1: empty PaintColrLayers; 2: PaintGlyph(TRIANGLE) → 3: solid.
        let spec = ColrSpec {
            paints: vec![
                PaintSpec::CompositeWith(1, mode, 2),
                PaintSpec::Layers(Vec::new()),
                PaintSpec::Glyph(3),
                PaintSpec::Solid,
            ],
            v1: vec![(2, 0)],
            v0: Vec::new(),
            clips: 0,
        };
        let font = font_of(spec_colr_font(&spec, 3));
        let layers = font.glyph_color_layers(2, 0, 0xFF00_0000).expect("layers");
        assert!(!layers[0].paint.is_transparent(), "mode {mode}");
        assert_eq!(layers.len(), if recorded { 2 } else { 1 }, "mode {mode}");
        if recorded {
            assert!(layers[1].paint.is_transparent());
            assert_eq!(layers[1].groups.len(), 2);
            assert_eq!(layers[1].groups[0], layers[0].groups[0]);
        }
    }
}
