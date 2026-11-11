//! Pre-flight budget for the shaping tables (`GSUB`, `GPOS`, `kern`,
//! `kerx`, `morx`).
//!
//! `rustybuzz` trusts these tables in three ways a hostile font can turn
//! against the process:
//!
//! - **Construction.** Building a `rustybuzz::Face` materialises every
//!   subtable of every lookup into a `Vec` and feeds every coverage entry
//!   into a digest. Lookup, subtable and coverage offsets may alias, so a
//!   68 KB table can describe 51 million subtables (seconds of CPU and
//!   gigabytes of memory).
//! - **Application.** Every shaping call compiles a plan (walking the
//!   script, language and feature lists) and then tries every lookup of
//!   the plan — every subtable, every rule of a rule set, every ligature
//!   of a ligature set — at every glyph of the buffer.
//! - **Malformed structure.** A handful of structural defects make the
//!   shaper panic in release builds, recurse without bound or loop
//!   forever (see [`LayoutRefusal`]).
//!
//! [`LayoutBudget::analyse`] walks the raw tables once, the way
//! `rustybuzz` 0.18 and `ttf-parser` 0.24 will, *without* deduplicating
//! aliased offsets: every lookup, subtable, coverage, rule set, rule and
//! ligature is charged at each reference. The walk itself is bounded by
//! [`MAX_LAYOUT_WALK_WORK`] and fails closed. A font over any cap, or
//! with one of the structural defects, is not shapeable: this crate then
//! never builds a `rustybuzz` face for it and [`crate::Shaper`] returns
//! `None`, which every caller treats as "lay the text out through `cmap`
//! and `hmtx` only".
//!
//! For a shapeable font, [`LayoutBudget::shape_work`] estimates what one
//! shaping call costs for a text of a given length; callers compare it
//! with [`MAX_SHAPE_WORK`] before each call.
//!
//! # What the estimate covers
//!
//! The estimate is linear in the text: plan compilation, plus a weight
//! per buffer glyph that has two parts.
//!
//! - Every lookup of the plan is *tried* at every glyph: a digest test
//!   and, at worst, one coverage search per subtable. This "light"
//!   weight is summed over the lookups of every feature of the heaviest
//!   language system (a plan uses the features of exactly one).
//! - Everything else a subtable can do — compare every rule of a rule
//!   set, every ligature of a ligature set, apply the lookups its
//!   heaviest rule names, recursively — only happens for a glyph its
//!   coverage contains. This "heavy" weight is added up per glyph id,
//!   each subtable counting as often as the language system referring to
//!   its lookup most often does, and the largest sum over all glyph ids
//!   is used.
//!
//! One unit is one such attempt or comparison. Measured on fonts built
//! to make every unit count — 16 000 single-substitution lookups all
//! applying to every glyph, and chained contexts with a thousand
//! matching backtrack and lookahead coverages — a call at
//! [`MAX_SHAPE_WORK`] takes 0.5 to 0.7 seconds (5 to 7 ns per unit).
//!
//! The buffer is assumed to grow by the font's largest `Multiple`
//! substitution. A font whose expanding lookups feed each other can grow
//! the buffer further, up to `rustybuzz`'s own limit of 64 glyphs per
//! character; for such a font the estimate is low by up to that factor
//! over the declared growth. The complex-script machinery of the shaper
//! (normalisation, reordering, syllable handling) is linear in the buffer
//! and not part of the estimate.
//!
//! # Caps
//!
//! Every cap was chosen from the corpus described in
//! [`crate::admission`] (2434 faces); none of its fonts is refused. With
//! [`MAX_SHAPE_WORK`], 2393 of them can be shaped at the full
//! [`MAX_SHAPE_TEXT_CHARS`] in one call; the heaviest (a pan-script
//! collection font) is good for 1700 characters per call, Noto Nastaliq
//! Urdu for 3400, Calibri for 8000.

use crate::sfnt::TableDirectory;

/// Largest number of steps [`LayoutBudget::analyse`] may spend on one
/// font.
///
/// One step per record read (lookup, subtable, coverage, rule set, rule,
/// ligature, feature, script, language system, chain, …), aliased
/// references counted every time. Corpus maximum: 111 698 steps.
pub const MAX_LAYOUT_WALK_WORK: u64 = 1 << 20;

/// Largest cost of building the `rustybuzz` face.
///
/// One unit per lookup and per subtable it collects, plus one per
/// coverage entry it adds to a lookup digest. Corpus maximum: 94 620
/// (the face then takes 1.4 ms to build).
pub const MAX_LAYOUT_CONSTRUCT_WORK: u64 = 1 << 19;

/// Largest number of lookup subtables `rustybuzz` may materialise for
/// one font (each takes on the order of a hundred bytes). Corpus
/// maximum: 6218.
pub const MAX_LAYOUT_SUBTABLES: u64 = 1 << 15;

/// Largest per-glyph application weight.
///
/// The weight is the number of application attempts — subtables tried,
/// rules and ligatures compared, nested lookups applied — one buffer
/// glyph can cost when every lookup of every feature of the heaviest
/// language system runs over it (see the [module documentation](self)).
/// Corpus maximum: 25 883; ordinary Latin fonts are in the hundreds.
pub const MAX_LAYOUT_GLYPH_WEIGHT: u64 = 1 << 17;

/// Deepest chain of lookups applying lookups a font may have.
///
/// Lookups apply lookups through the sequence-lookup records of
/// contextual rules. `rustybuzz` follows such chains 64 levels deep;
/// real fonts nest two or three (corpus maximum: 3).
pub const MAX_LAYOUT_NESTING: u8 = 8;

/// Largest cost of compiling a shaping plan.
///
/// Counts language-system feature lists searched per requested feature,
/// lookups collected per feature, feature-variation records scanned and
/// `morx` feature flags compiled. Corpus maximum: 7279.
pub const MAX_LAYOUT_PLAN_WORK: u64 = 1 << 16;

/// Largest estimated cost ([`LayoutBudget::shape_work`]) of one shaping
/// call, and of all the shaping calls of one paragraph layout.
///
/// One unit is one application attempt (a coverage search, a glyph
/// comparison); see the [module documentation](self) for what a unit
/// costs and how far real fonts are from the limit.
pub const MAX_SHAPE_WORK: u64 = 1 << 27;

/// Longest text, in characters, handed to the shaper in one call.
///
/// `rustybuzz` lets the glyph buffer grow to 64 glyphs per character, and
/// a few of its internal invariants (attachment offsets are 16 bits wide)
/// only hold for buffers of some ten thousand glyphs; longer texts are
/// laid out without shaping. Callers with more text shape it in pieces —
/// paragraphs, lines, words — as [`crate::Paragraph`] does.
pub const MAX_SHAPE_TEXT_CHARS: usize = 1 << 14;

/// Longest text, in characters, shaped in one call with a font that can
/// build attachment chains.
///
/// `GPOS` cursive attachment and cross-stream kerning attach each glyph
/// to its neighbour; `rustybuzz` resolves such a chain by recursion, one
/// stack frame per attached glyph, without a depth limit. These calls
/// run on a thread whose stack is sized for the largest buffer the text
/// can produce (64 glyphs per character), which this limit keeps to some
/// tens of megabytes of address space.
pub const MAX_ATTACHMENT_SHAPE_CHARS: usize = 1 << 10;

/// `rustybuzz`'s context length limit (`MAX_CONTEXT_LENGTH`).
const MAX_CONTEXT_LENGTH: u64 = 64;
/// `rustybuzz`'s buffer growth limit: glyphs per input character
/// (`hb_buffer_t::MAX_LEN_FACTOR`).
const MAX_LEN_FACTOR: u64 = 64;
/// `rustybuzz`'s buffer growth floor (`hb_buffer_t::MAX_LEN_MIN`).
const MAX_LEN_MIN: u64 = 16384;
/// Feature tags a shaping plan may ask a table for (the built-in shapers
/// request fewer than this; no user features are passed).
const PLAN_FEATURE_TAGS: u64 = 64;

/// Why a font's shaping tables were refused.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LayoutRefusal {
    /// The typeface has no font data.
    NoData,
    /// The analysis ran out of [`MAX_LAYOUT_WALK_WORK`].
    WalkBudget,
    /// Building the shaping face would cost more than
    /// [`MAX_LAYOUT_CONSTRUCT_WORK`].
    ConstructWork,
    /// The per-glyph weight is over [`MAX_LAYOUT_GLYPH_WEIGHT`].
    GlyphWeight,
    /// The lookups would materialise more than [`MAX_LAYOUT_SUBTABLES`]
    /// subtables.
    Subtables,
    /// Lookups apply lookups more than [`MAX_LAYOUT_NESTING`] levels
    /// deep.
    NestingDepth,
    /// A lookup (indirectly) applies itself.
    RecursiveLookups,
    /// Plan compilation would cost more than [`MAX_LAYOUT_PLAN_WORK`].
    PlanWork,
    /// An Extension subtable is malformed: its format is not 1 or it
    /// wraps another Extension subtable. `ttf-parser` follows such a
    /// chain by unbounded recursion.
    ExtensionChain,
    /// The subtables of a lookup resolve to different lookup types.
    /// `rustybuzz` decides once per lookup whether to walk the buffer
    /// backwards; a reverse-chaining subtable in a forward lookup never
    /// advances the buffer.
    MixedLookupTypes,
    /// A coverage offset of a `Context` / `ChainContext` format 3 or
    /// `ReverseChainSingle` subtable is null, out of range or does not
    /// parse. `rustybuzz` unwraps these while matching.
    BadCoverageOffset,
    /// An AAT `kern` state table declares zero classes; `ttf-parser`
    /// divides by the class count.
    KernStateTable,
    /// The font has a `morx` insertion subtable. A failed insertion makes
    /// `rustybuzz` reprocess the buffer span, which costs up to its whole
    /// operation budget times the buffer length.
    MorxInsertion,
}

/// What [`LayoutBudget::analyse`] measured.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct LayoutStats {
    /// Lookups declared by `GSUB` and `GPOS` together.
    pub lookups: u64,
    /// Subtables of all lookups (aliased subtables counted every time).
    pub subtables: u64,
    /// See [`MAX_LAYOUT_CONSTRUCT_WORK`].
    pub construct_work: u64,
    /// See [`MAX_LAYOUT_GLYPH_WEIGHT`].
    pub glyph_weight: u64,
    /// Heaviest lookup a contextual rule applies (0 without nested
    /// lookups).
    pub nested_weight: u64,
    /// Deepest chain of lookups applying lookups (see
    /// [`MAX_LAYOUT_NESTING`]).
    pub nesting: u8,
    /// See [`MAX_LAYOUT_PLAN_WORK`].
    pub plan_work: u64,
    /// Longest `Multiple` substitution sequence (1 without one).
    pub max_expansion: u64,
    /// `kern`, `kerx` and `morx` subtables: each is one more pass over
    /// the glyph buffer.
    pub aat_subtables: u64,
    /// The font can chain glyph attachments forwards (`GPOS` cursive
    /// attachment, cross-stream `kern` / `kerx`).
    pub attachment_chains: bool,
    /// Steps the analysis spent.
    pub walk_work: u64,
}

/// The verdict of the shaping-table analysis of one typeface.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LayoutBudget {
    refusal: Option<LayoutRefusal>,
    stats: LayoutStats,
}

impl LayoutBudget {
    /// The verdict for a typeface without font data: nothing to shape.
    #[must_use]
    pub fn unshapeable() -> Self {
        Self {
            refusal: Some(LayoutRefusal::NoData),
            stats: LayoutStats::default(),
        }
    }

    /// Analyse the shaping tables of one face.
    ///
    /// Linear in the number of records visited and never more than
    /// slightly over [`MAX_LAYOUT_WALK_WORK`] steps. See the
    /// [module documentation](self).
    #[must_use]
    pub fn analyse(tables: &TableDirectory<'_>) -> Self {
        let mut walk = Walk {
            work: 0,
            stats: LayoutStats {
                max_expansion: 1,
                ..LayoutStats::default()
            },
        };
        let result = walk.analyse(tables);
        walk.stats.walk_work = walk.work;
        let stats = walk.stats;
        let over_cap = if stats.construct_work > MAX_LAYOUT_CONSTRUCT_WORK {
            Some(LayoutRefusal::ConstructWork)
        } else if stats.subtables > MAX_LAYOUT_SUBTABLES {
            Some(LayoutRefusal::Subtables)
        } else if stats.glyph_weight > MAX_LAYOUT_GLYPH_WEIGHT {
            Some(LayoutRefusal::GlyphWeight)
        } else if stats.plan_work > MAX_LAYOUT_PLAN_WORK {
            Some(LayoutRefusal::PlanWork)
        } else {
            None
        };
        let refusal = result.err().or(over_cap);
        Self { refusal, stats }
    }

    /// Whether the font may be handed to the shaper at all.
    #[must_use]
    pub const fn is_shapeable(&self) -> bool {
        self.refusal.is_none()
    }

    /// Why the font is not shapeable, if it is not.
    #[must_use]
    pub const fn refusal(&self) -> Option<LayoutRefusal> {
        self.refusal
    }

    /// The measurements behind the verdict.
    #[must_use]
    pub const fn stats(&self) -> &LayoutStats {
        &self.stats
    }

    /// Whether shaping must run with a stack sized for long attachment
    /// chains (see [`MAX_ATTACHMENT_SHAPE_CHARS`]).
    #[must_use]
    pub const fn has_attachment_chains(&self) -> bool {
        self.stats.attachment_chains
    }

    /// Largest number of glyphs the shaper's buffer can hold for a text
    /// of `chars` characters (`rustybuzz`'s `max_len`).
    #[must_use]
    pub fn max_buffer_glyphs(chars: usize) -> u64 {
        (chars as u64)
            .saturating_mul(MAX_LEN_FACTOR)
            .max(MAX_LEN_MIN)
    }

    /// Estimated cost of one shaping call for a text of `chars`
    /// characters, in application attempts (compare with
    /// [`MAX_SHAPE_WORK`]). `u64::MAX` for a font that is not shapeable.
    ///
    /// `plan_work + glyphs * (glyph_weight + aat_subtables + 1)`, where
    /// `glyphs` is the text length times the font's largest `Multiple`
    /// substitution (at most `rustybuzz`'s buffer limit).
    #[must_use]
    pub fn shape_work(&self, chars: usize) -> u64 {
        if self.refusal.is_some() {
            return u64::MAX;
        }
        let chars = chars as u64;
        let stats = &self.stats;
        let glyphs = chars
            .saturating_mul(stats.max_expansion.min(MAX_LEN_FACTOR))
            .min(Self::max_buffer_glyphs(
                usize::try_from(chars).unwrap_or(usize::MAX),
            ));
        let per_glyph = stats
            .glyph_weight
            .saturating_add(stats.aat_subtables)
            .saturating_add(1);
        stats
            .plan_work
            .saturating_add(glyphs.saturating_mul(per_glyph))
    }
}

fn be_u16(data: &[u8], at: usize) -> Option<u16> {
    let b = data.get(at..at.checked_add(2)?)?;
    Some(u16::from_be_bytes([b[0], b[1]]))
}

fn be_u32(data: &[u8], at: usize) -> Option<usize> {
    let b = data.get(at..at.checked_add(4)?)?;
    usize::try_from(u32::from_be_bytes([b[0], b[1], b[2], b[3]])).ok()
}

/// `data[offset..]`, like `ttf-parser`'s offset resolution.
fn tail(data: &[u8], offset: usize) -> Option<&[u8]> {
    data.get(offset..)
}

/// The subtable behind the `Offset16` at `data[at..]`; `None` for a null
/// or out-of-range offset (`LazyOffsetArray16::get`).
fn at_offset16(data: &[u8], at: usize) -> Option<&[u8]> {
    let offset = usize::from(be_u16(data, at)?);
    if offset == 0 {
        return None;
    }
    tail(data, offset)
}

/// Entries of the coverage table `data` (`Coverage::parse`): glyphs of a
/// format 1 table, ranges of a format 2 table. `None` when it does not
/// parse.
fn coverage_len(data: &[u8]) -> Option<u64> {
    let format = be_u16(data, 0)?;
    let count = usize::from(be_u16(data, 2)?);
    let entry = match format {
        1 => 2,
        2 => 6,
        _ => return None,
    };
    data.get(4..4 + count * entry)?;
    Some(count as u64)
}

/// The effective type of a lookup subtable.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Kind {
    /// One coverage search per attempt.
    Simple,
    /// `GSUB` Multiple substitution.
    Multiple,
    /// `GSUB` Ligature substitution.
    Ligature,
    /// `GPOS` cursive attachment.
    Cursive,
    /// Context (`GSUB` 5, `GPOS` 7).
    Context,
    /// Chained context (`GSUB` 6, `GPOS` 8).
    ChainContext,
    /// `GSUB` `ReverseChainSingle` substitution.
    ReverseChain,
    /// The Extension type itself.
    Extension,
    /// A type the parser does not know: the subtable is never collected.
    Unknown,
}

const fn kind_of(gpos: bool, lookup_type: u16) -> Kind {
    match (gpos, lookup_type) {
        (false, 1 | 3) | (true, 1 | 2 | 4 | 5 | 6) => Kind::Simple,
        (false, 2) => Kind::Multiple,
        (false, 4) => Kind::Ligature,
        (true, 3) => Kind::Cursive,
        (false, 5) | (true, 7) => Kind::Context,
        (false, 6) | (true, 8) => Kind::ChainContext,
        (false, 8) => Kind::ReverseChain,
        (false, 7) | (true, 9) => Kind::Extension,
        _ => Kind::Unknown,
    }
}

/// Memoised weight of one lookup.
#[derive(Clone, Copy)]
enum Memo {
    Unknown,
    /// The lookup is being weighed further up the call chain.
    InProgress,
    /// Application attempts of the lookup at one buffer position, nested
    /// lookups included, and how deep those nest below it.
    Done(u64, u8),
}

/// The `LookupList` of one table and the weight of each lookup.
struct Lookups<'a> {
    list: &'a [u8],
    gpos: bool,
    memo: Vec<Memo>,
    /// Number of subtables of each lookup.
    subtable_counts: Vec<u32>,
    /// Every subtable that costs more than a coverage search: the lookup
    /// it belongs to, its primary coverage table (the one tested against
    /// the current glyph before anything else happens) and its weight.
    heavy: Vec<(u16, &'a [u8], u64)>,
}

/// The coverage table a subtable tests the current glyph against before
/// it does anything else; `None` when it cannot be read (the parser then
/// rejects the subtable).
fn primary_coverage(data: &[u8], kind: Kind) -> Option<&[u8]> {
    let format = be_u16(data, 0)?;
    let at = match kind {
        Kind::Extension | Kind::Unknown => return None,
        // glyphCount, seqLookupCount, then the input coverages.
        Kind::Context if format == 3 => 6,
        // backtrackGlyphCount + offsets, inputGlyphCount, then the
        // input coverages.
        Kind::ChainContext if format == 3 => 4 + usize::from(be_u16(data, 2)?) * 2 + 2,
        _ => 2,
    };
    let coverage = tail(data, usize::from(be_u16(data, at)?))?;
    coverage_len(coverage)?;
    Some(coverage)
}

/// Counts references to each lookup of a table, one selection (a
/// language system, the alternates of one feature-variation record) at a
/// time, and keeps the largest count any selection reached.
struct Refs {
    /// References in the selection being counted.
    current: Vec<u32>,
    /// Lookups with a non-zero `current` count.
    touched: Vec<u16>,
    /// Largest count of any committed selection.
    most: Vec<u64>,
}

impl Refs {
    fn new(lookups: usize) -> Self {
        Self {
            current: vec![0; lookups],
            touched: Vec::new(),
            most: vec![0; lookups],
        }
    }

    /// Count one reference to lookup `index` (which must be in range).
    fn add(&mut self, index: u16) {
        let count = &mut self.current[usize::from(index)];
        if *count == 0 {
            self.touched.push(index);
        }
        *count = count.saturating_add(1);
    }

    /// End the current selection.
    fn commit(&mut self) {
        for index in self.touched.drain(..) {
            let slot = usize::from(index);
            self.most[slot] = self.most[slot].max(u64::from(self.current[slot]));
            self.current[slot] = 0;
        }
    }
}

/// Where a subtable's sequence-lookup records lead: the lookup list,
/// the depth of the lookup being walked, and the depth of the deepest
/// chain found below it so far.
struct Nested<'l, 'a> {
    lookups: &'l mut Lookups<'a>,
    depth: u8,
    nesting: &'l mut u8,
}

struct Walk {
    work: u64,
    stats: LayoutStats,
}

type Checked<T> = Result<T, LayoutRefusal>;

impl Walk {
    /// Charge `n` steps of the walk.
    const fn step(&mut self, n: u64) -> Checked<()> {
        self.work = self.work.saturating_add(n);
        if self.work > MAX_LAYOUT_WALK_WORK {
            Err(LayoutRefusal::WalkBudget)
        } else {
            Ok(())
        }
    }

    fn analyse(&mut self, tables: &TableDirectory<'_>) -> Checked<()> {
        if let Some(gsub) = tables.table(b"GSUB") {
            self.layout_table(gsub, false)?;
        }
        if let Some(gpos) = tables.table(b"GPOS") {
            self.layout_table(gpos, true)?;
        }
        if let Some(kern) = tables.table(b"kern") {
            self.kern(kern)?;
        }
        if let Some(kerx) = tables.table(b"kerx") {
            self.kerx(kerx)?;
        }
        if let Some(morx) = tables.table(b"morx") {
            self.morx(morx)?;
        }
        Ok(())
    }

    // ---- GSUB / GPOS --------------------------------------------------------

    /// `LayoutTable::parse` and everything `rustybuzz` does with it.
    fn layout_table(&mut self, table: &[u8], gpos: bool) -> Checked<()> {
        // majorVersion u16, minorVersion u16, scriptList Offset16,
        // featureList Offset16, lookupList Offset16, [featureVariations
        // Offset32]. A table the parser rejects is never shaped with.
        if be_u16(table, 0) != Some(1) {
            return Ok(());
        }
        let (Some(scripts), Some(features), Some(list)) = (
            be_u16(table, 4).and_then(|o| tail(table, usize::from(o))),
            be_u16(table, 6).and_then(|o| tail(table, usize::from(o))),
            be_u16(table, 8).and_then(|o| tail(table, usize::from(o))),
        ) else {
            return Ok(());
        };

        // Every lookup is materialised when the shaping face is built,
        // whether or not a feature references it.
        let count = be_u16(list, 0).unwrap_or(0);
        self.stats.lookups += u64::from(count);
        let mut lookups = Lookups {
            list,
            gpos,
            memo: vec![Memo::Unknown; usize::from(count)],
            subtable_counts: vec![0; usize::from(count)],
            heavy: Vec::new(),
        };
        for index in 0..count {
            self.lookup_weight(&mut lookups, index, 0)?;
        }

        // What a glyph costs has two parts. Every lookup of the plan is
        // *tried* at every glyph: a digest test and, at worst, one
        // coverage search per subtable — the "light" weight, summed over
        // the lookups of the heaviest language system. Everything beyond
        // that (rule sets, ligature sets, nested lookups) only happens
        // for a glyph the subtable's coverage contains: the "heavy"
        // weight, summed per glyph over the lookups, each times the
        // largest number of references any one language system has to it.
        let mut refs = Refs::new(usize::from(count));
        let (feature_tables, feature_refs) = self.feature_list(features)?;
        let (langsys_features, mut light) =
            self.script_list(scripts, &feature_tables, &lookups, &mut refs)?;
        let mut plan = PLAN_FEATURE_TAGS
            .saturating_mul(langsys_features)
            .saturating_add(feature_refs);
        if be_u16(table, 2).is_some_and(|minor| minor >= 1)
            && let Some(variations) = be_u32(table, 10)
                .filter(|&offset| offset != 0)
                .and_then(|offset| tail(table, offset))
        {
            // The alternates of one record replace features of the
            // language system: allow for them on top of it.
            let mut alternate_refs = Refs::new(usize::from(count));
            let (variation_plan, alternates) =
                self.feature_variations(variations, &lookups, &mut alternate_refs)?;
            plan = plan.saturating_add(variation_plan);
            light = light.saturating_add(alternates);
            for (most, alternate) in refs.most.iter_mut().zip(&alternate_refs.most) {
                *most = most.saturating_add(*alternate);
            }
        }
        let heavy = self.heaviest_glyph(&lookups, &refs.most)?;
        self.stats.plan_work = self.stats.plan_work.saturating_add(plan);
        self.stats.glyph_weight = self
            .stats
            .glyph_weight
            .saturating_add(light)
            .saturating_add(heavy);
        Ok(())
    }

    /// The largest "heavy" weight any glyph id can incur: for every
    /// subtable that costs more than its coverage search, that extra cost
    /// times the number of references to its lookup (`refs`), added up
    /// over the glyphs of its primary coverage.
    fn heaviest_glyph(&mut self, lookups: &Lookups<'_>, refs: &[u64]) -> Checked<u64> {
        const GLYPH_IDS: usize = 1 << 16;
        // Difference arrays over the glyph id space (allocated zeroed, so
        // only the part a font's coverages touch is ever paged in), and
        // the range of ids touched.
        let mut added: Vec<u128> = Vec::new();
        let mut removed: Vec<u128> = Vec::new();
        let mut touched = (usize::MAX, 0usize);
        for &(lookup, coverage, weight) in &lookups.heavy {
            let refs = refs.get(usize::from(lookup)).copied().unwrap_or(0);
            if refs == 0 {
                continue;
            }
            if added.is_empty() {
                added = vec![0; GLYPH_IDS + 1];
                removed = vec![0; GLYPH_IDS + 1];
            }
            let extra = u128::from(weight.saturating_sub(1)) * u128::from(refs);
            let mut cover = |first: u16, last: u16| {
                if first <= last {
                    added[usize::from(first)] += extra;
                    removed[usize::from(last) + 1] += extra;
                    touched.0 = touched.0.min(usize::from(first));
                    touched.1 = touched.1.max(usize::from(last) + 1);
                }
            };
            let count = usize::from(be_u16(coverage, 2).unwrap_or(0));
            let ranges = be_u16(coverage, 0) == Some(2);
            for i in 0..count {
                self.step(1)?;
                if ranges {
                    // startGlyphID, endGlyphID, startCoverageIndex.
                    if let (Some(first), Some(last)) =
                        (be_u16(coverage, 4 + i * 6), be_u16(coverage, 4 + i * 6 + 2))
                    {
                        cover(first, last);
                    }
                } else if let Some(glyph) = be_u16(coverage, 4 + i * 2) {
                    cover(glyph, glyph);
                }
            }
        }
        let mut current = 0u128;
        let mut heaviest = 0u128;
        if touched.0 <= touched.1 {
            let range = touched.0..=touched.1;
            for (added, removed) in added[range.clone()].iter().zip(&removed[range]) {
                current = current + added - removed;
                heaviest = heaviest.max(current);
            }
        }
        Ok(u64::try_from(heaviest).unwrap_or(u64::MAX))
    }

    /// Weight of lookup `index`: application attempts at one buffer
    /// position, including the lookups its contextual rules apply.
    ///
    /// Each lookup is walked once (what `SubstLookup::parse` /
    /// `PositioningLookup::parse` materialise is charged to the
    /// statistics then); `depth` is the number of lookups above it in the
    /// current chain of sequence-lookup records.
    fn lookup_weight(&mut self, lookups: &mut Lookups<'_>, index: u16, depth: u8) -> Checked<u64> {
        let list = lookups.list;
        self.step(1)?;
        let slot = usize::from(index);
        let nesting_of = |nesting: u8| depth.saturating_add(nesting);
        match lookups.memo.get(slot).copied() {
            // Not a lookup of the table: the shaper skips the record.
            None => return Ok(0),
            Some(Memo::InProgress) => return Err(LayoutRefusal::RecursiveLookups),
            Some(Memo::Done(weight, nesting)) => {
                if nesting_of(nesting) > MAX_LAYOUT_NESTING {
                    return Err(LayoutRefusal::NestingDepth);
                }
                self.stats.nesting = self.stats.nesting.max(nesting_of(nesting));
                return Ok(weight);
            }
            Some(Memo::Unknown) => {}
        }
        if depth > MAX_LAYOUT_NESTING {
            return Err(LayoutRefusal::NestingDepth);
        }
        self.stats.nesting = self.stats.nesting.max(depth);
        self.stats.construct_work += 1;
        lookups.memo[slot] = Memo::InProgress;
        // A null or unreadable offset ends the parser's iteration over
        // the list; walking on only over-counts.
        let mut nesting = 0u8;
        let weight = match at_offset16(list, 2 + slot * 2) {
            Some(lookup) => self.lookup(lookup, index, lookups, depth, &mut nesting)?,
            None => 0,
        };
        lookups.memo[slot] = Memo::Done(weight, nesting);
        Ok(weight)
    }

    /// One `Lookup` table: lookupType u16, lookupFlag u16, subTableCount
    /// u16, subtable Offset16s. `nesting` receives the depth of the
    /// deepest lookup chain below this lookup.
    fn lookup<'a>(
        &mut self,
        lookup: &'a [u8],
        index: u16,
        lookups: &mut Lookups<'a>,
        depth: u8,
        nesting: &mut u8,
    ) -> Checked<u64> {
        let (Some(lookup_type), Some(count)) = (be_u16(lookup, 0), be_u16(lookup, 4)) else {
            return Ok(0);
        };
        let declared = kind_of(lookups.gpos, lookup_type);
        let mut weight = 0u64;
        let mut resolved: Option<Kind> = None;
        for i in 0..usize::from(count) {
            self.step(1)?;
            let Some(offset) = be_u16(lookup, 6 + i * 2) else {
                break;
            };
            let Some(mut subtable) = tail(lookup, usize::from(offset)) else {
                continue;
            };
            let mut kind = declared;
            if kind == Kind::Extension {
                // format u16 (1), extensionLookupType u16, offset u32.
                let inner = be_u16(subtable, 2).map(|t| kind_of(lookups.gpos, t));
                if be_u16(subtable, 0) != Some(1) || inner == Some(Kind::Extension) {
                    return Err(LayoutRefusal::ExtensionChain);
                }
                let (Some(inner), Some(inner_offset)) = (inner, be_u32(subtable, 4)) else {
                    continue;
                };
                let Some(inner_data) = tail(subtable, inner_offset) else {
                    continue;
                };
                kind = inner;
                subtable = inner_data;
            }
            if kind == Kind::Unknown {
                continue;
            }
            if resolved.is_some_and(|first| first != kind) {
                return Err(LayoutRefusal::MixedLookupTypes);
            }
            resolved = Some(kind);
            self.stats.subtables += 1;
            self.stats.construct_work += 1;
            if self.stats.subtables > MAX_LAYOUT_SUBTABLES {
                return Err(LayoutRefusal::Subtables);
            }
            let subtable_weight = {
                let mut nested = Nested {
                    lookups: &mut *lookups,
                    depth,
                    nesting: &mut *nesting,
                };
                self.subtable(subtable, kind, &mut nested)?
            };
            lookups.subtable_counts[usize::from(index)] += 1;
            if subtable_weight > 1
                && let Some(coverage) = primary_coverage(subtable, kind)
            {
                lookups.heavy.push((index, coverage, subtable_weight));
            }
            weight = weight.saturating_add(subtable_weight);
        }
        Ok(weight)
    }

    /// Charge the digest entries of the coverage at `data[at..]`'s
    /// offset (relative to `data`).
    fn digest_coverage(&mut self, data: &[u8], at: usize) {
        if let Some(entries) = be_u16(data, at)
            .and_then(|offset| tail(data, usize::from(offset)))
            .and_then(coverage_len)
        {
            self.stats.construct_work = self.stats.construct_work.saturating_add(entries);
        }
    }

    /// One lookup subtable: its construction cost is charged to the
    /// statistics, its application weight returned.
    fn subtable(&mut self, data: &[u8], kind: Kind, nested: &mut Nested<'_, '_>) -> Checked<u64> {
        let format = be_u16(data, 0).unwrap_or(0);
        match kind {
            Kind::Simple | Kind::Cursive => {
                self.digest_coverage(data, 2);
                if kind == Kind::Cursive {
                    self.stats.attachment_chains = true;
                }
                Ok(1)
            }
            Kind::Multiple => {
                self.digest_coverage(data, 2);
                // coverage, sequenceCount u16, Sequence Offset16s; a
                // Sequence is glyphCount u16 + glyph ids.
                let count = be_u16(data, 4).unwrap_or(0);
                for i in 0..usize::from(count) {
                    self.step(1)?;
                    if let Some(glyphs) =
                        at_offset16(data, 6 + i * 2).and_then(|sequence| be_u16(sequence, 0))
                    {
                        self.stats.max_expansion = self.stats.max_expansion.max(u64::from(glyphs));
                    }
                }
                Ok(1)
            }
            Kind::Ligature => {
                self.digest_coverage(data, 2);
                self.ligature_sets(data)
            }
            Kind::Context => match format {
                1 | 2 => {
                    self.digest_coverage(data, 2);
                    // Format 2 has a ClassDef offset before the sets.
                    let sets = if format == 1 { 4 } else { 6 };
                    self.rule_sets(data, sets, false, nested)
                }
                3 => {
                    // glyphCount u16, seqLookupCount u16, coverage
                    // Offset16s (the first is the lookup's coverage),
                    // then the records.
                    let glyphs = usize::from(be_u16(data, 2).unwrap_or(0));
                    let records = usize::from(be_u16(data, 4).unwrap_or(0));
                    self.digest_coverage(data, 6);
                    self.coverage_array(data, 8, glyphs.saturating_sub(1))?;
                    let applied = self.lookup_records(data, 6 + glyphs * 2, records, nested)?;
                    Ok((1 + glyphs as u64).saturating_add(applied))
                }
                _ => Ok(0),
            },
            Kind::ChainContext => match format {
                1 => {
                    self.digest_coverage(data, 2);
                    self.rule_sets(data, 4, true, nested)
                }
                2 => {
                    self.digest_coverage(data, 2);
                    // coverage and three ClassDef offsets precede the sets.
                    self.rule_sets(data, 10, true, nested)
                }
                3 => self.chain_context3(data, nested),
                _ => Ok(0),
            },
            Kind::ReverseChain => {
                if format != 1 {
                    return Ok(0);
                }
                // coverage, backtrackGlyphCount + offsets,
                // lookaheadGlyphCount + offsets, glyphCount + glyphs.
                self.digest_coverage(data, 2);
                let backtrack = usize::from(be_u16(data, 4).unwrap_or(0));
                self.coverage_array(data, 6, backtrack)?;
                let at = 6 + backtrack * 2;
                let lookahead = usize::from(be_u16(data, at).unwrap_or(0));
                self.coverage_array(data, at + 2, lookahead)?;
                Ok(1 + backtrack as u64 + lookahead as u64)
            }
            Kind::Extension | Kind::Unknown => Ok(0),
        }
    }

    /// `ChainContext` format 3: backtrack, input and lookahead coverage
    /// arrays, then the sequence-lookup records.
    fn chain_context3(&mut self, data: &[u8], nested: &mut Nested<'_, '_>) -> Checked<u64> {
        let backtrack = usize::from(be_u16(data, 2).unwrap_or(0));
        self.coverage_array(data, 4, backtrack)?;
        let mut at = 4 + backtrack * 2;
        let input = usize::from(be_u16(data, at).unwrap_or(0));
        // The first input coverage is the lookup's coverage.
        self.digest_coverage(data, at + 2);
        self.coverage_array(data, at + 4, input.saturating_sub(1))?;
        at += 2 + input * 2;
        let lookahead = usize::from(be_u16(data, at).unwrap_or(0));
        self.coverage_array(data, at + 2, lookahead)?;
        at += 2 + lookahead * 2;
        let records = usize::from(be_u16(data, at).unwrap_or(0));
        let applied = self.lookup_records(data, at + 2, records, nested)?;
        Ok((1 + (backtrack + input + lookahead) as u64).saturating_add(applied))
    }

    /// `count` coverage offsets at `data[at..]` that the shaper unwraps
    /// while matching: every one must be non-null, in range and parse.
    ///
    /// When the offset array itself does not fit the table the parser
    /// rejects the whole subtable, so nothing is unwrapped.
    fn coverage_array(&mut self, data: &[u8], at: usize, count: usize) -> Checked<()> {
        if data.get(at..at + count * 2).is_none() {
            return Ok(());
        }
        for i in 0..count {
            self.step(1)?;
            if at_offset16(data, at + i * 2)
                .and_then(coverage_len)
                .is_none()
            {
                return Err(LayoutRefusal::BadCoverageOffset);
            }
        }
        Ok(())
    }

    /// `count` sequence-lookup records (sequenceIndex u16,
    /// lookupListIndex u16) at `data[at..]`: the summed weight of the
    /// lookups they apply.
    fn lookup_records(
        &mut self,
        data: &[u8],
        at: usize,
        count: usize,
        nested: &mut Nested<'_, '_>,
    ) -> Checked<u64> {
        let mut applied = 0u64;
        for i in 0..count {
            self.step(1)?;
            let Some(index) = be_u16(data, at + i * 4 + 2) else {
                break;
            };
            // One operation of the shaper's own budget, plus the lookup.
            let weight = self.lookup_weight(nested.lookups, index, nested.depth + 1)?;
            if let Some(Memo::Done(_, below)) = nested.lookups.memo.get(usize::from(index)) {
                *nested.nesting = (*nested.nesting).max(below.saturating_add(1));
            }
            self.stats.nested_weight = self.stats.nested_weight.max(weight);
            applied = applied.saturating_add(1).saturating_add(weight);
        }
        Ok(applied)
    }

    /// Ligature substitution: the heaviest ligature set, each ligature
    /// costing one attempt plus its (context-length limited) components.
    fn ligature_sets(&mut self, data: &[u8]) -> Checked<u64> {
        let sets = usize::from(be_u16(data, 4).unwrap_or(0));
        let mut heaviest = 0u64;
        for i in 0..sets {
            self.step(1)?;
            let Some(set) = at_offset16(data, 6 + i * 2) else {
                continue;
            };
            let ligatures = usize::from(be_u16(set, 0).unwrap_or(0));
            let mut weight = 0u64;
            for j in 0..ligatures {
                self.step(1)?;
                // ligatureGlyph u16, componentCount u16.
                let components = at_offset16(set, 2 + j * 2)
                    .and_then(|ligature| be_u16(ligature, 2))
                    .map_or(0, u64::from);
                weight += 1 + components.min(MAX_CONTEXT_LENGTH);
            }
            heaviest = heaviest.max(weight);
        }
        Ok(1 + heaviest)
    }

    /// `Context` / `ChainContext` formats 1 and 2: the heaviest rule set.
    /// Every rule of the set may be compared against the buffer; only
    /// the first one that matches applies its lookups.
    fn rule_sets(
        &mut self,
        data: &[u8],
        at: usize,
        chained: bool,
        nested: &mut Nested<'_, '_>,
    ) -> Checked<u64> {
        let sets = usize::from(be_u16(data, at).unwrap_or(0));
        let mut heaviest = 0u64;
        for i in 0..sets {
            self.step(1)?;
            let Some(set) = at_offset16(data, at + 2 + i * 2) else {
                continue;
            };
            let rules = usize::from(be_u16(set, 0).unwrap_or(0));
            let mut compared = 0u64;
            let mut applied = 0u64;
            for j in 0..rules {
                self.step(1)?;
                let Some(rule) = at_offset16(set, 2 + j * 2) else {
                    continue;
                };
                let (rule_compared, rule_applied) = self.rule(rule, chained, nested)?;
                compared = compared.saturating_add(1 + rule_compared);
                applied = applied.max(rule_applied);
            }
            heaviest = heaviest.max(compared.saturating_add(applied));
        }
        Ok(1 + heaviest)
    }

    /// One (chained) sequence rule: the glyphs it may compare, and the
    /// weight of the lookups its sequence-lookup records apply.
    fn rule(
        &mut self,
        rule: &[u8],
        chained: bool,
        nested: &mut Nested<'_, '_>,
    ) -> Checked<(u64, u64)> {
        if chained {
            // backtrackGlyphCount + glyphs, inputGlyphCount + glyphs
            // (count - 1), lookaheadGlyphCount + glyphs, then the
            // records.
            let mut at = 0usize;
            let backtrack = usize::from(be_u16(rule, at).unwrap_or(0));
            at += 2 + backtrack * 2;
            let input = usize::from(be_u16(rule, at).unwrap_or(0));
            at += 2 + input.saturating_sub(1) * 2;
            let lookahead = usize::from(be_u16(rule, at).unwrap_or(0));
            at += 2 + lookahead * 2;
            let compared = (backtrack + lookahead) as u64 + (input as u64).min(MAX_CONTEXT_LENGTH);
            let records = usize::from(be_u16(rule, at).unwrap_or(0));
            Ok((
                compared,
                self.lookup_records(rule, at + 2, records, nested)?,
            ))
        } else {
            // glyphCount u16, seqLookupCount u16, glyphs (count - 1),
            // then the records.
            let input = usize::from(be_u16(rule, 0).unwrap_or(0));
            let records = usize::from(be_u16(rule, 2).unwrap_or(0));
            let applied =
                self.lookup_records(rule, 4 + input.saturating_sub(1) * 2, records, nested)?;
            Ok(((input as u64).min(MAX_CONTEXT_LENGTH), applied))
        }
    }

    /// The `FeatureList`: the `Feature` table of every record, and the
    /// total number of lookup references (what plans collect).
    fn feature_list<'a>(&mut self, list: &'a [u8]) -> Checked<(Vec<Option<&'a [u8]>>, u64)> {
        // featureCount u16, then { tag u32, Offset16 } records.
        let count = usize::from(be_u16(list, 0).unwrap_or(0));
        let mut tables = vec![None; count];
        let mut total = 0u64;
        for (i, table) in tables.iter_mut().enumerate() {
            self.step(1)?;
            *table = be_u16(list, 2 + i * 6 + 4).and_then(|offset| tail(list, usize::from(offset)));
            // featureParams u16, lookupIndexCount u16.
            let lookups = table.and_then(|feature| be_u16(feature, 2));
            total = total.saturating_add(lookups.map_or(0, u64::from));
        }
        Ok((tables, total))
    }

    /// One `Feature` table (featureParams u16, lookupIndexCount u16,
    /// lookup indices): its light weight — for each lookup it
    /// references, one digest test plus one coverage search per subtable
    /// — and the number of lookups. Each reference is counted in `refs`.
    fn feature(
        &mut self,
        feature: &[u8],
        lookups: &Lookups<'_>,
        refs: &mut Refs,
    ) -> Checked<(u64, u64)> {
        let count = usize::from(be_u16(feature, 2).unwrap_or(0));
        let mut weight = 0u64;
        for i in 0..count {
            self.step(1)?;
            let Some(index) = be_u16(feature, 4 + i * 2) else {
                break;
            };
            // An index past the lookup list is skipped by the shaper.
            if let Some(subtables) = lookups.subtable_counts.get(usize::from(index)) {
                weight = weight.saturating_add(1 + u64::from(*subtables));
                refs.add(index);
            }
        }
        Ok((weight, count as u64))
    }

    /// The `ScriptList`. A plan uses the features of exactly one
    /// language system: returns the longest feature-index list of any of
    /// them (a plan searches it linearly per requested feature) and the
    /// light weight of the heaviest one: all its features, the required
    /// one included. (A plan asks only for the features its shaper knows
    /// — a few dozen tags — so this over-counts fonts with many
    /// stylistic features; it never under-counts.) `refs` ends up with
    /// the largest number of references any one language system has to
    /// each lookup.
    fn script_list(
        &mut self,
        list: &[u8],
        features: &[Option<&[u8]>],
        lookups: &Lookups<'_>,
        refs: &mut Refs,
    ) -> Checked<(u64, u64)> {
        let scripts = usize::from(be_u16(list, 0).unwrap_or(0));
        let mut longest = 0u64;
        let mut heaviest = 0u64;
        let mut language_system = |walk: &mut Self, langsys: Option<&[u8]>| -> Checked<()> {
            // lookupOrder u16, requiredFeatureIndex u16,
            // featureIndexCount u16, feature indices.
            let Some(langsys) = langsys else {
                return Ok(());
            };
            let count = usize::from(be_u16(langsys, 4).unwrap_or(0));
            longest = longest.max(count as u64);
            let mut weight = 0u64;
            // The required feature first (0xFFFF, "none", is past any
            // feature list), then the listed ones.
            for i in 0..=count {
                walk.step(1)?;
                let index = if i == 0 {
                    be_u16(langsys, 2)
                } else {
                    be_u16(langsys, 4 + i * 2)
                };
                let feature = index.and_then(|index| features.get(usize::from(index)).copied());
                if let Some(Some(feature)) = feature {
                    weight = weight.saturating_add(walk.feature(feature, lookups, refs)?.0);
                }
            }
            refs.commit();
            heaviest = heaviest.max(weight);
            Ok(())
        };
        for i in 0..scripts {
            self.step(1)?;
            let Some(script) =
                be_u16(list, 2 + i * 6 + 4).and_then(|offset| tail(list, usize::from(offset)))
            else {
                continue;
            };
            // defaultLangSys Offset16, langSysCount u16, records.
            language_system(self, at_offset16(script, 0))?;
            let languages = usize::from(be_u16(script, 2).unwrap_or(0));
            for j in 0..languages {
                self.step(1)?;
                let langsys = be_u16(script, 4 + j * 6 + 4)
                    .and_then(|offset| tail(script, usize::from(offset)));
                language_system(self, langsys)?;
            }
        }
        // (A plan can also take a feature straight from the feature list
        // — `rustybuzz` does that for `vert` — but only for vertical
        // text, which this crate never shapes.)
        Ok((longest, heaviest))
    }

    /// `FeatureVariations`: the records a plan scans and the alternate
    /// feature tables it may substitute. Returns the plan cost and the
    /// light weight of the heaviest set of alternates (a plan uses the
    /// alternates of one record); `refs` ends up with the largest number
    /// of references the alternates of any one record have to each
    /// lookup.
    fn feature_variations(
        &mut self,
        data: &[u8],
        lookups: &Lookups<'_>,
        refs: &mut Refs,
    ) -> Checked<(u64, u64)> {
        // majorVersion u16, minorVersion u16, recordCount u32, then
        // { conditionSet Offset32, featureTableSubstitution Offset32 }.
        if be_u16(data, 0) != Some(1) {
            return Ok((0, 0));
        }
        let records = be_u32(data, 4).unwrap_or(0).min(data.len() / 8);
        let mut plan = 0u64;
        let mut longest_substitution = 0u64;
        let mut heaviest = 0u64;
        for i in 0..records {
            self.step(1)?;
            plan += 1;
            // ConditionSet: conditionCount u16, Offset32s.
            if let Some(conditions) = be_u32(data, 8 + i * 8)
                .and_then(|offset| tail(data, offset))
                .and_then(|set| be_u16(set, 0))
            {
                plan += u64::from(conditions);
            }
            // FeatureTableSubstitution: version u32, substitutionCount
            // u16, then { featureIndex u16, alternateFeature Offset32 }.
            let Some(substitution) = be_u32(data, 8 + i * 8 + 4).and_then(|o| tail(data, o)) else {
                continue;
            };
            let count = usize::from(be_u16(substitution, 4).unwrap_or(0));
            longest_substitution = longest_substitution.max(count as u64);
            let mut weight = 0u64;
            for j in 0..count {
                self.step(1)?;
                if let Some(feature) =
                    be_u32(substitution, 6 + j * 6 + 2).and_then(|o| tail(substitution, o))
                {
                    let (feature_weight, count) = self.feature(feature, lookups, refs)?;
                    weight = weight.saturating_add(feature_weight);
                    plan = plan.saturating_add(count);
                }
            }
            refs.commit();
            heaviest = heaviest.max(weight);
        }
        // `find_substitute` scans one record's substitutions per feature.
        Ok((
            plan.saturating_add(PLAN_FEATURE_TAGS.saturating_mul(longest_substitution)),
            heaviest,
        ))
    }

    // ---- kern / kerx / morx -------------------------------------------------

    /// `kern`: the subtables the shaper iterates (three times per call).
    fn kern(&mut self, table: &[u8]) -> Checked<()> {
        // OpenType: version u16 (0), nTables u16; subtables are
        // { version u16, length u16, format u8, coverage u8 }.
        // AAT: version u32 (0x00010000), nTables u32; subtables are
        // { length u32, coverage u8, format u8, tupleIndex u16 }.
        let aat = be_u16(table, 0) != Some(0);
        let mut at = if aat { 8 } else { 4 };
        let single = !aat && be_u16(table, 2) == Some(1);
        // The parser does not enforce the declared count: it reads
        // subtables until the data ends or one does not parse.
        while at < table.len() {
            self.step(1)?;
            let (length, coverage, format, header) = if aat {
                let (Some(length), Some(&coverage), Some(&format)) =
                    (be_u32(table, at), table.get(at + 4), table.get(at + 5))
                else {
                    break;
                };
                (length, coverage, format, 8)
            } else {
                let (Some(length), Some(&format), Some(&coverage)) =
                    (be_u16(table, at + 2), table.get(at + 4), table.get(at + 5))
                else {
                    break;
                };
                (usize::from(length), coverage, format, 6)
            };
            self.stats.aat_subtables += 3;
            // Cross-stream: bit 2 of the OpenType coverage, bit 6 of the
            // AAT one.
            if coverage & if aat { 0x40 } else { 0x04 } != 0 {
                self.stats.attachment_chains = true;
            }
            // AAT format 1 is a state table: stateSize (the class
            // count) u16 comes first and must not be zero.
            if aat && format == 1 && be_u16(table, at + header) == Some(0) {
                return Err(LayoutRefusal::KernStateTable);
            }
            if single || length < header {
                break;
            }
            at = at.saturating_add(length);
        }
        Ok(())
    }

    /// `kerx`: version u16, padding u16, nTables u32; subtables are
    /// { length u32, coverage u8, unused u16, format u8, tupleCount u32 }.
    fn kerx(&mut self, table: &[u8]) -> Checked<()> {
        let mut at = 8usize;
        while at < table.len() {
            self.step(1)?;
            let (Some(length), Some(&coverage)) = (be_u32(table, at), table.get(at + 4)) else {
                break;
            };
            self.stats.aat_subtables += 3;
            if coverage & 0x40 != 0 {
                self.stats.attachment_chains = true;
            }
            if length < 12 {
                break;
            }
            at = at.saturating_add(length);
        }
        Ok(())
    }

    /// `morx`: version u16, unused u16, nChains u32; a chain is
    /// { defaultFlags u32, chainLength u32, nFeatureEntries u32,
    /// nSubtables u32 }, 12-byte feature entries, then subtables of
    /// { length u32, coverage u8, reserved u16, type u8, flags u32 }.
    fn morx(&mut self, table: &[u8]) -> Checked<()> {
        let mut chain = 8usize;
        while chain < table.len() {
            self.step(1)?;
            let (Some(length), Some(features)) =
                (be_u32(table, chain + 4), be_u32(table, chain + 8))
            else {
                break;
            };
            // `compile_flags` walks every feature entry of every chain
            // on each shaping call.
            let features = features.min(table.len() / 12);
            self.stats.plan_work = self.stats.plan_work.saturating_add(features as u64);
            let end = chain.saturating_add(length).min(table.len());
            let mut at = chain + 16 + features * 12;
            while at < end {
                self.step(1)?;
                let (Some(length), Some(&kind)) = (be_u32(table, at), table.get(at + 7)) else {
                    break;
                };
                self.stats.aat_subtables += 1;
                if kind == 5 {
                    return Err(LayoutRefusal::MorxInsertion);
                }
                if length < 12 {
                    break;
                }
                at = at.saturating_add(length);
            }
            if length < 16 {
                break;
            }
            chain = chain.saturating_add(length);
        }
        Ok(())
    }
}
