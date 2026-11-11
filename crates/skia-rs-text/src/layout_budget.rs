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
//! # What a shaping call may cost
//!
//! For a shapeable font, the cost of a shaping call depends on the plan
//! `rustybuzz` compiles for the text's script: [`ShapeCost`]
//! ([`crate::Typeface::shape_cost`]) is its worst case, computed once
//! per script from the raw tables. With `G` the number of glyphs a chunk
//! of text can become, one call costs at most
//!
//! ```text
//! call_work + G * lin + G * G * span / 8  (+ 1024 per character with state machines)
//! ```
//!
//! application attempts ("units"; 3 to 7 ns each on fonts built to make
//! every unit count).
//!
//! - **`lin`** — per glyph. Every lookup of the plan is *tried* at every
//!   glyph: a digest test and, at worst, one coverage search per
//!   subtable (summed over the features the plan selects: the script's
//!   language system, its required feature, and of the listed features
//!   the first with each tag the shaper asks for,
//!   `REQUESTED_FEATURE_TAGS`; a feature a `FeatureVariations` record
//!   can replace counts with all its alternates). Everything else a
//!   subtable can do — compare every rule of a rule set, every ligature
//!   of a ligature set, apply the lookups its heaviest rule names — only
//!   happens for a glyph its coverage contains. A substitution hands a
//!   glyph on under another id, into the coverage of other lookups, so
//!   this "heavy" work is not added up per glyph id of the text: it is
//!   followed, per glyph id and through the plan in the order the
//!   shaper applies it, along everything the glyph can become, into
//!   `GPOS` (`TableModel::paths`), and the most any glyph can meet on
//!   its way — per glyph it is counted as — is used. `kern`, `kerx` and
//!   `morx` subtables are one pass each (with a `morx` table, whose
//!   substitutions are not followed, the `GPOS` work of the heaviest
//!   glyph id is added for every glyph); the shaper's own passes count 64;
//!   `cmap` format 13 groups and default-variation ranges, which the
//!   shaper scans per character, are added.
//! - **`span`** — range operations per glyph. Some steps flag, merge or
//!   scan a *range* of the buffer (`unsafe_to_break`, `unsafe_to_concat`,
//!   `merge_clusters`, a scan over skipped glyphs), and a font decides
//!   how long the range is: a mark attaches to a base thousands of
//!   glyphs back, a `morx` contextual subtable marks the first glyph and
//!   flags from it at every later one. Each such step counts one `span`
//!   and is charged as touching the whole chunk. The call sites behind
//!   each lookup type are listed at `Walk::subtable`; the AAT ones are
//!   `aat_layout_morx_table.rs:72/292/479/480/579/684/865`,
//!   `aat_layout_kerx_table.rs:53/105/158/197/253/270` and
//!   `kerning.rs:70/123/196/211` (one per subtable); the shaper's own —
//!   `ot_shape_normalize.rs:459`, `ot_shape.rs:564-712`,
//!   `ot_shape_fallback.rs:256`, the syllable reordering, sorting and
//!   merging of `ot_shaper_{arabic,hangul,hebrew,indic,khmer,myanmar,thai,use}.rs`
//!   — count 16 together.
//! - **growth** — how many glyphs one glyph can become. The plan's
//!   substitution lookups are followed backwards through the order the
//!   shaper applies them in (`StageOrder`: features in stages, lookups
//!   of a stage in lookup-list order, a contextual rule's lookups in
//!   record order), keeping per glyph id what it will still become
//!   (`TableModel::paths`) — whatever kind of substitution hands it on,
//!   also one inside a contextual rule that grows nothing itself.
//!   [`ShapeCost::growth`] is the largest value;
//!   [`crate::Typeface::shape_glyph_growth`] the one of a glyph.
//!
//! # Chunks
//!
//! [`crate::Shaper`] never hands the shaper more than a plan can afford:
//! a chunk of text is shaped in one call only if the glyphs it can
//! become stay within the plan's limit ([`MAX_CHUNK_GLYPHS`];
//! [`MAX_CURSIVE_CHUNK_GLYPHS`] when attachments chain, which the shaper
//! resolves by recursion; [`MAX_INDIC_CHUNK_GLYPHS`] in the scripts of
//! the Indic shaper, whose syllable counter is eight bits wide) and its
//! worst case within [`MAX_SHAPE_UNIT_WORK`] per input unit
//! ([`ShapeCost::affords`]). Longer text is cut — after whitespace where
//! possible, else between grapheme clusters — and the pieces are shaped
//! one by one; a quadratic term is then quadratic in the chunk, and the
//! total linear in the text. What a character can become is taken from
//! the glyph `cmap` gives it; a character the shaper may map otherwise
//! (it decomposes, composes, or belongs to a script with a shaper table
//! of its own) is assumed to grow as far as any glyph of the font.
//!
//! A long text is cut into chunks of about [`ShapeCost::chunk_target`]
//! glyphs — where the quadratic term costs what the linear one does —
//! after whitespace; an unbroken run is cut between clusters once it is
//! longer than [`MAX_WHOLE_TEXT_GLYPHS`]. A text (a word, a sentence) of
//! up to that many glyphs is shaped whole whenever the plan affords it.
//!
//! The work is budgeted per text ([`crate::ShapeBudget::for_text`]):
//! [`MAX_SHAPE_CALL_WORK`] per call plus [`MAX_SHAPE_UNIT_WORK`] per
//! input unit, up to the ceiling [`MAX_TEXT_SHAPE_WORK`] — about two
//! seconds for a font that realises the model exactly. Text past the
//! ceiling is laid out without shaping; that is some hundred thousand to
//! a million characters for text fonts and a few thousand for the
//! heaviest font of the corpus (see [`MAX_TEXT_SHAPE_WORK`]). A caller
//! that trusts a font lifts the ceiling for it
//! ([`crate::Typeface::set_trusted`]) or passes
//! [`crate::ShapeBudget::unlimited`].
//!
//! # Caps
//!
//! Every cap was chosen from the corpus described in
//! [`crate::admission`] (2434 faces); none of its fonts is refused as a
//! whole, none of their plans for 28 scripts (with and without a
//! language) is refused, and every sample text is shaped exactly as
//! `rustybuzz` shapes it.
//!
//! # What is not modelled
//!
//! `rustybuzz` evaluates `GPOS` device and anchor deltas of a variable
//! font even at the default instance. This crate's shaping face has no
//! variation tables (it shapes the default instance), so that work does
//! not exist; the one visible difference is a font whose variation
//! regions name no axis at all, whose "deltas" `rustybuzz` would add as
//! constants.

use crate::sfnt::TableDirectory;

/// Number of glyph ids.
const GLYPH_IDS: usize = 1 << 16;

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
///
/// This is a screen for the font as a whole and is taken per glyph id:
/// it does not follow a glyph that substitutions hand from the coverage
/// of one heavy lookup into that of another. What a plan may cost is
/// bounded by its [`ShapeCost`], which does.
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

/// The fixed allowance of [`crate::ShapeBudget::new`]: a budget that
/// does not depend on the text, for callers that want an absolute bound
/// on the shaping work of one operation (about half a second at worst).
///
/// One unit is one application attempt (a coverage search, a glyph
/// comparison); see the [module documentation](self).
pub const MAX_SHAPE_WORK: u64 = 1 << 27;

/// Application attempts' worth of work a `GPOS` Single adjustment costs
/// beyond its coverage search where it applies. Measured: 16 000 such
/// lookups applying at every glyph take 11 to 17 ns per glyph and
/// lookup, against 6.5 ns for a `GSUB` Single substitution, which is
/// charged two units (the lookup and its subtable).
const SINGLE_POS_WORK: u64 = 4;
/// The same for a `GSUB` Multiple substitution (8.5 ns per glyph and
/// lookup, replacing a glyph by one glyph).
const MULTIPLE_WORK: u64 = 1;

/// `rustybuzz`'s context length limit (`MAX_CONTEXT_LENGTH`).
const MAX_CONTEXT_LENGTH: u64 = 64;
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
        Self::analyse_with_model(tables).0
    }

    /// [`Self::analyse`], also returning what the per-plan cost model
    /// ([`ShapeCost`]) needs of the tables.
    pub(crate) fn analyse_with_model(tables: &TableDirectory<'_>) -> (Self, LayoutModel) {
        let mut walk = Walk {
            work: 0,
            stats: LayoutStats {
                max_expansion: 1,
                ..LayoutStats::default()
            },
            model: LayoutModel::default(),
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
        (Self { refusal, stats }, walk.model)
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

    /// Whether any lookup or subtable of the font chains glyph
    /// attachments (`GPOS` cursive attachment, cross-stream `kern` /
    /// `kerx`); see [`MAX_CURSIVE_CHUNK_GLYPHS`].
    #[must_use]
    pub const fn has_attachment_chains(&self) -> bool {
        self.stats.attachment_chains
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
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Kind {
    /// One coverage search per attempt (`GSUB` Single, `GPOS` Single).
    Simple,
    /// `GSUB` Alternate substitution.
    Alternate,
    /// `GPOS` pair adjustment.
    Pair,
    /// `GPOS` mark-to-base, mark-to-ligature, mark-to-mark attachment.
    MarkAttach,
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
        (_, 1) => Kind::Simple,
        (false, 3) => Kind::Alternate,
        (true, 2) => Kind::Pair,
        (true, 4..=6) => Kind::MarkAttach,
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

/// What applying a lookup (or one of its subtables) at one buffer
/// position can cost the shaper.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Cost {
    /// Application attempts and glyph comparisons, nested lookups
    /// included.
    lin: u64,
    /// Range operations: scans over skipped glyphs and cluster / flag
    /// updates over a span of the buffer, each of which can touch every
    /// glyph of the buffer (see the module documentation).
    span: u64,
    /// Largest factor by which the application can multiply the glyphs
    /// it touches (at least 1).
    growth: u64,
}

impl Cost {
    /// A cost without range operations or growth.
    const fn flat(lin: u64) -> Self {
        Self {
            lin,
            span: 0,
            growth: 1,
        }
    }
}

/// Largest growth factor tracked; anything above is far over every cap.
const GROWTH_LIMIT: u64 = 1 << 20;

/// Memoised weight of one lookup.
#[derive(Clone, Copy)]
enum Memo {
    Unknown,
    /// The lookup is being weighed further up the call chain.
    InProgress,
    /// What one application of the lookup costs, nested lookups
    /// included, and how deep those nest below it.
    Done(Cost, u8),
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
    /// the current glyph before anything else happens) and its cost.
    heavy: Vec<(u16, &'a [u8], Cost)>,
    /// Whether each lookup attaches glyphs (`GPOS` mark or cursive
    /// attachment) and whether it attaches them cursively.
    attach: Vec<(bool, bool)>,
    /// Every `GSUB` subtable that replaces glyphs by itself (Single,
    /// Multiple, Alternate, Ligature, `ReverseChainSingle`), with its
    /// lookup.
    substitutions: Vec<(u16, Kind, &'a [u8])>,
    /// For every contextual rule with sequence-lookup records: the
    /// lookup the rule belongs to and the lookups it applies, in order.
    rules: Vec<(u16, Vec<u16>)>,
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
    /// The lookup being walked.
    index: u16,
    depth: u8,
    nesting: &'l mut u8,
}

struct Walk {
    work: u64,
    stats: LayoutStats,
    model: LayoutModel,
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
        // Exactly the bytes the shaping face is built from.
        if let Some(gsub) = tables.table(b"GSUB") {
            self.layout_table(&crate::typeface::shaper_layout_table(gsub), false)?;
        }
        if let Some(gpos) = tables.table(b"GPOS") {
            self.layout_table(&crate::typeface::shaper_layout_table(gpos), true)?;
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
            attach: vec![(false, false); usize::from(count)],
            substitutions: Vec::new(),
            rules: Vec::new(),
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
        let model = TableModel::new(table, &lookups);
        if gpos {
            self.model.gpos = Some(model);
        } else {
            self.model.gsub = Some(model);
        }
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
        for &(lookup, coverage, cost) in &lookups.heavy {
            let weight = cost.lin;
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
    fn lookup_weight(&mut self, lookups: &mut Lookups<'_>, index: u16, depth: u8) -> Checked<Cost> {
        let list = lookups.list;
        self.step(1)?;
        let slot = usize::from(index);
        let nesting_of = |nesting: u8| depth.saturating_add(nesting);
        match lookups.memo.get(slot).copied() {
            // Not a lookup of the table: the shaper skips the record.
            None => return Ok(Cost::flat(0)),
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
            None => Cost::flat(0),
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
    ) -> Checked<Cost> {
        let (Some(lookup_type), Some(count)) = (be_u16(lookup, 0), be_u16(lookup, 4)) else {
            return Ok(Cost::flat(0));
        };
        let declared = kind_of(lookups.gpos, lookup_type);
        let mut weight = Cost::flat(0);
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
                    index,
                    depth,
                    nesting: &mut *nesting,
                };
                self.subtable(subtable, kind, &mut nested)?
            };
            lookups.subtable_counts[usize::from(index)] += 1;
            if !lookups.gpos
                && matches!(
                    kind,
                    Kind::Simple
                        | Kind::Multiple
                        | Kind::Alternate
                        | Kind::Ligature
                        | Kind::ReverseChain
                )
            {
                lookups.substitutions.push((index, kind, subtable));
            }
            if matches!(kind, Kind::MarkAttach | Kind::Cursive) {
                lookups.attach[usize::from(index)].0 = true;
                lookups.attach[usize::from(index)].1 |= kind == Kind::Cursive;
            }
            if (subtable_weight.lin > 1 || subtable_weight.span > 0)
                && let Some(coverage) = primary_coverage(subtable, kind)
            {
                lookups.heavy.push((index, coverage, subtable_weight));
            }
            // Subtables are tried in turn until one applies: every one
            // may be attempted, at most one grows the buffer.
            weight.lin = weight.lin.saturating_add(subtable_weight.lin);
            weight.span = weight.span.saturating_add(subtable_weight.span);
            weight.growth = weight.growth.max(subtable_weight.growth);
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
    /// statistics, its application cost returned.
    ///
    /// The `span` of each kind counts the range operations of one
    /// application attempt in `rustybuzz` 0.18, each of which can run
    /// over every glyph of the buffer:
    ///
    /// - `GSUB` Single, Multiple and `GPOS` Single touch only the current
    ///   glyph: 0. (The latter two cost more than a coverage search
    ///   where they apply: `MULTIPLE_WORK`, `SINGLE_POS_WORK`.)
    /// - `GSUB` Alternate with the `rand` feature flags the whole buffer
    ///   (`alternate_set.rs:24`, `unsafe_to_break(0, len)`): 1.
    /// - `GPOS` Pair scans forward over skipped glyphs to the second
    ///   glyph and flags that range (`pair_pos.rs:16/29/39/47/79`): 1.
    /// - `GPOS` Cursive scans to the neighbouring glyph and flags the
    ///   range (`cursive_pos.rs:22/31/40`): 1.
    /// - `GPOS` Mark-to-base / -ligature / -mark scan back to the glyph
    ///   they attach to and flag everything in between
    ///   (`mark_array.rs:35`, `mark_base_pos.rs:53/65`,
    ///   `mark_lig_pos.rs:39/50/59`, `mark_mark_pos.rs:23/30/51`): 1.
    /// - `GSUB` Ligature tries every ligature of the set; each attempt
    ///   scans the input sequence over skipped glyphs and flags or merges
    ///   it (`ligature.rs:44`, `ot_layout_gsubgpos.rs:1269`): the number
    ///   of ligatures in the heaviest set.
    /// - Context tries every rule of the set, each scanning its input
    ///   (`ot_layout_gsubgpos.rs:467/478/760`): 1 per rule; chained
    ///   context also scans lookahead and backtrack
    ///   (`ot_layout_gsubgpos.rs:646/654/659/818/826/831`): 3 per rule;
    ///   both plus the range operations of the lookups the heaviest rule
    ///   applies.
    /// - `GSUB` `ReverseChainSingle` scans backtrack and lookahead
    ///   (`reverse_chain_single_subst.rs:53/64`): 2.
    fn subtable(&mut self, data: &[u8], kind: Kind, nested: &mut Nested<'_, '_>) -> Checked<Cost> {
        let format = be_u16(data, 0).unwrap_or(0);
        let ranged = |lin: u64, span: u64| Cost {
            lin,
            span,
            growth: 1,
        };
        match kind {
            Kind::Simple => {
                self.digest_coverage(data, 2);
                // A `GPOS` Single adjustment that applies — the glyph is
                // in its coverage — reads and adds a value record.
                Ok(Cost::flat(if nested.lookups.gpos {
                    1 + SINGLE_POS_WORK
                } else {
                    1
                }))
            }
            Kind::Alternate | Kind::Pair | Kind::MarkAttach | Kind::Cursive => {
                self.digest_coverage(data, 2);
                if kind == Kind::Cursive {
                    self.stats.attachment_chains = true;
                }
                Ok(ranged(1, 1))
            }
            Kind::Multiple => {
                self.digest_coverage(data, 2);
                // coverage, sequenceCount u16, Sequence Offset16s; a
                // Sequence is glyphCount u16 + glyph ids.
                let count = be_u16(data, 4).unwrap_or(0);
                let mut longest = 1u64;
                for i in 0..usize::from(count) {
                    self.step(1)?;
                    if let Some(glyphs) =
                        at_offset16(data, 6 + i * 2).and_then(|sequence| be_u16(sequence, 0))
                    {
                        longest = longest.max(u64::from(glyphs));
                    }
                }
                self.stats.max_expansion = self.stats.max_expansion.max(longest);
                // One more for a glyph in the coverage: the sequence is
                // written out glyph by glyph.
                Ok(Cost {
                    lin: 1 + MULTIPLE_WORK,
                    span: 0,
                    growth: longest,
                })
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
                    Ok(Cost {
                        lin: (1 + glyphs as u64).saturating_add(applied.lin),
                        span: applied.span.saturating_add(1),
                        growth: applied.growth,
                    })
                }
                _ => Ok(Cost::flat(0)),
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
                _ => Ok(Cost::flat(0)),
            },
            Kind::ReverseChain => {
                if format != 1 {
                    return Ok(Cost::flat(0));
                }
                // coverage, backtrackGlyphCount + offsets,
                // lookaheadGlyphCount + offsets, glyphCount + glyphs.
                self.digest_coverage(data, 2);
                let backtrack = usize::from(be_u16(data, 4).unwrap_or(0));
                self.coverage_array(data, 6, backtrack)?;
                let at = 6 + backtrack * 2;
                let lookahead = usize::from(be_u16(data, at).unwrap_or(0));
                self.coverage_array(data, at + 2, lookahead)?;
                Ok(ranged(1 + backtrack as u64 + lookahead as u64, 2))
            }
            Kind::Extension | Kind::Unknown => Ok(Cost::flat(0)),
        }
    }

    /// `ChainContext` format 3: backtrack, input and lookahead coverage
    /// arrays, then the sequence-lookup records.
    fn chain_context3(&mut self, data: &[u8], nested: &mut Nested<'_, '_>) -> Checked<Cost> {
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
        Ok(Cost {
            lin: (1 + (backtrack + input + lookahead) as u64).saturating_add(applied.lin),
            span: applied.span.saturating_add(3),
            growth: applied.growth,
        })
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
    /// lookupListIndex u16) at `data[at..]`: the summed cost of the
    /// lookups they apply. Each record applies its lookup at one position
    /// of the matched sequence, so the growth factors multiply.
    fn lookup_records(
        &mut self,
        data: &[u8],
        at: usize,
        count: usize,
        nested: &mut Nested<'_, '_>,
    ) -> Checked<Cost> {
        let mut applied = Cost::flat(0);
        let mut sequence: Vec<u16> = Vec::new();
        for i in 0..count {
            self.step(1)?;
            let Some(index) = be_u16(data, at + i * 4 + 2) else {
                break;
            };
            sequence.push(index);
            // One operation of the shaper's own budget, plus the lookup.
            let weight = self.lookup_weight(nested.lookups, index, nested.depth + 1)?;
            if let Some(Memo::Done(_, below)) = nested.lookups.memo.get(usize::from(index)) {
                *nested.nesting = (*nested.nesting).max(below.saturating_add(1));
            }
            self.stats.nested_weight = self.stats.nested_weight.max(weight.lin);
            applied.lin = applied.lin.saturating_add(1).saturating_add(weight.lin);
            applied.span = applied.span.saturating_add(weight.span);
            applied.growth = applied
                .growth
                .saturating_mul(weight.growth)
                .min(GROWTH_LIMIT);
        }
        if !sequence.is_empty() {
            nested.lookups.rules.push((nested.index, sequence));
        }
        Ok(applied)
    }

    /// Ligature substitution: the heaviest ligature set, each ligature
    /// costing one attempt plus its (context-length limited) components,
    /// and one range operation.
    fn ligature_sets(&mut self, data: &[u8]) -> Checked<Cost> {
        let sets = usize::from(be_u16(data, 4).unwrap_or(0));
        let mut heaviest = 0u64;
        let mut most = 0u64;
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
            most = most.max(ligatures as u64);
        }
        Ok(Cost {
            lin: 1 + heaviest,
            span: most,
            growth: 1,
        })
    }

    /// `Context` / `ChainContext` formats 1 and 2: the heaviest rule set.
    /// Every rule of the set may be compared against the buffer (one
    /// range operation per scan: one for a context rule, three for a
    /// chained one); only the first rule that matches applies its
    /// lookups.
    fn rule_sets(
        &mut self,
        data: &[u8],
        at: usize,
        chained: bool,
        nested: &mut Nested<'_, '_>,
    ) -> Checked<Cost> {
        let scans = if chained { 3 } else { 1 };
        let sets = usize::from(be_u16(data, at).unwrap_or(0));
        let mut heaviest = Cost::flat(0);
        for i in 0..sets {
            self.step(1)?;
            let Some(set) = at_offset16(data, at + 2 + i * 2) else {
                continue;
            };
            let rules = usize::from(be_u16(set, 0).unwrap_or(0));
            let mut compared = 0u64;
            let mut applied = Cost::flat(0);
            for j in 0..rules {
                self.step(1)?;
                let Some(rule) = at_offset16(set, 2 + j * 2) else {
                    continue;
                };
                let (rule_compared, rule_applied) = self.rule(rule, chained, nested)?;
                compared = compared.saturating_add(1 + rule_compared);
                applied.lin = applied.lin.max(rule_applied.lin);
                applied.span = applied.span.max(rule_applied.span);
                applied.growth = applied.growth.max(rule_applied.growth);
            }
            heaviest.lin = heaviest.lin.max(compared.saturating_add(applied.lin));
            heaviest.span = heaviest
                .span
                .max((rules as u64 * scans).saturating_add(applied.span));
            heaviest.growth = heaviest.growth.max(applied.growth);
        }
        heaviest.lin = heaviest.lin.saturating_add(1);
        Ok(heaviest)
    }

    /// One (chained) sequence rule: the glyphs it may compare, and the
    /// cost of the lookups its sequence-lookup records apply.
    fn rule(
        &mut self,
        rule: &[u8],
        chained: bool,
        nested: &mut Nested<'_, '_>,
    ) -> Checked<(u64, Cost)> {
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
            // Three passes per subtable; pair kerning scans forward over
            // skipped glyphs and flags the range (`kerning.rs:123`), the
            // state machine flags back to its mark (`kerning.rs:196`).
            self.model.aat.lin += 3;
            self.model.aat.span += 1;
            self.model.aat.state_machines |= aat && format == 1;
            // Cross-stream: bit 2 of the OpenType coverage, bit 6 of the
            // AAT one.
            if coverage & if aat { 0x40 } else { 0x04 } != 0 {
                self.stats.attachment_chains = true;
                self.model.aat.cursive = true;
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
            // As for `kern` (`aat_layout_kerx_table.rs:158/197/253/270`);
            // formats 1 and 4 are state machines.
            self.model.aat.lin += 3;
            self.model.aat.span += 1;
            self.model.aat.state_machines |= matches!(table.get(at + 7), Some(1 | 4));
            if coverage & 0x40 != 0 {
                self.stats.attachment_chains = true;
                self.model.aat.cursive = true;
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
            self.model.aat.per_call = self.model.aat.per_call.saturating_add(features as u64);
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
                // One pass per subtable. Rearrangement, contextual and
                // ligature subtables are state machines that merge or
                // flag the span back to a marked glyph
                // (`aat_layout_morx_table.rs:479/480/579/865`).
                self.model.aat.lin += 1;
                if matches!(kind, 0..=2) {
                    self.model.aat.span += 1;
                    self.model.aat.state_machines = true;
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

// =============================================================================
// Per-plan cost
// =============================================================================

/// What the per-plan cost model keeps of one `GSUB` / `GPOS` table: the
/// cost of every lookup, and where the lists a plan is selected from
/// start (offsets into the table).
#[derive(Debug, Clone, Default)]
struct TableModel {
    lookups: Vec<LookupModel>,
    /// The subtables that cost more than a coverage search, sorted by
    /// lookup.
    heavy: Vec<HeavySubtable>,
    /// The `GSUB` subtables that replace glyphs — lookup, kind, offset
    /// in the table — sorted by lookup.
    substitutions: Vec<(u16, Kind, usize)>,
    /// The contextual rules that can replace glyphs: the lookup a rule
    /// belongs to and the lookups it applies, in order. Sorted, no
    /// repeats.
    rules: Vec<(u16, Vec<u16>)>,
    scripts: usize,
    features: usize,
    /// Offset of the `FeatureVariations` table, if the table has one.
    variations: Option<usize>,
}

#[derive(Debug, Clone, Copy)]
#[allow(
    clippy::struct_excessive_bools,
    reason = "independent properties of a lookup, each read on its own"
)]
struct LookupModel {
    /// One digest test plus one coverage search per subtable.
    light: u64,
    /// The lookup, or a lookup its rules apply, replaces glyphs (any
    /// `GSUB` substitution: Single, Multiple, Alternate, Ligature,
    /// `ReverseChainSingle`).
    substitutes: bool,
    /// The lookup, or a lookup its rules apply, has a Multiple
    /// substitution.
    expands: bool,
    /// The lookup has a subtable that costs more than a coverage search.
    heavy: bool,
    attach: bool,
    cursive: bool,
}

#[derive(Debug, Clone, Copy)]
struct HeavySubtable {
    lookup: u16,
    /// Offset of the primary coverage table in the layout table.
    coverage: usize,
    /// Cost beyond the coverage search.
    lin: u64,
    span: u64,
}

impl TableModel {
    fn new(table: &[u8], lookups: &Lookups<'_>) -> Self {
        // Every slice the walk hands out is a suffix of the table.
        let offset_of = |slice: &[u8]| table.len().saturating_sub(slice.len());
        let header = |at: usize| be_u16(table, at).map_or(0, usize::from);
        let mut substitutions: Vec<_> = lookups
            .substitutions
            .iter()
            .map(|&(lookup, kind, data)| (lookup, kind, offset_of(data)))
            .collect();
        substitutions.sort_by_key(|&(lookup, _, _)| lookup);
        let mut models: Vec<LookupModel> = lookups
            .subtable_counts
            .iter()
            .zip(&lookups.attach)
            .map(|(&subtables, &(attach, cursive))| LookupModel {
                light: 1 + u64::from(subtables),
                substitutes: false,
                expands: false,
                heavy: false,
                attach,
                cursive,
            })
            .collect();
        // Any substitution changes the glyph id a later lookup sees, so
        // every one of them matters to what a glyph costs and becomes —
        // not only the Multiple substitutions that grow the buffer.
        for &(lookup, kind, _) in &substitutions {
            if let Some(model) = models.get_mut(usize::from(lookup)) {
                model.substitutes = true;
                model.expands |= kind == Kind::Multiple;
            }
        }
        // Lookups nest at most `MAX_LAYOUT_NESTING` deep: that many
        // rounds carry the flag up every chain.
        let substitutes = |models: &[LookupModel], lookup: &u16| {
            models
                .get(usize::from(*lookup))
                .is_some_and(|m| m.substitutes)
        };
        let expands = |models: &[LookupModel], lookup: &u16| {
            models.get(usize::from(*lookup)).is_some_and(|m| m.expands)
        };
        for _ in 0..=MAX_LAYOUT_NESTING {
            for (parent, applied) in &lookups.rules {
                let substitutes = applied.iter().any(|lookup| substitutes(&models, lookup));
                let expands = applied.iter().any(|lookup| expands(&models, lookup));
                if let Some(model) = models.get_mut(usize::from(*parent)) {
                    model.substitutes |= substitutes;
                    model.expands |= expands;
                }
            }
        }
        let mut rules: Vec<(u16, Vec<u16>)> = lookups
            .rules
            .iter()
            .filter(|(_, applied)| applied.iter().any(|lookup| substitutes(&models, lookup)))
            .cloned()
            .collect();
        rules.sort_unstable();
        rules.dedup();
        let mut heavy: Vec<HeavySubtable> = lookups
            .heavy
            .iter()
            .map(|&(lookup, coverage, cost)| HeavySubtable {
                lookup,
                coverage: offset_of(coverage),
                lin: cost.lin.saturating_sub(1),
                span: cost.span,
            })
            .collect();
        heavy.sort_by_key(|heavy| heavy.lookup);
        for subtable in &heavy {
            if let Some(model) = models.get_mut(usize::from(subtable.lookup)) {
                model.heavy = true;
            }
        }
        Self {
            lookups: models,
            heavy,
            substitutions,
            rules,
            scripts: header(4),
            features: header(6),
            variations: be_u16(table, 2)
                .filter(|&minor| minor >= 1)
                .and_then(|_| be_u32(table, 10))
                .filter(|&offset| offset != 0),
        }
    }
}

/// The Apple tables' share of the cost model.
#[derive(Debug, Clone, Copy, Default)]
struct AatModel {
    /// Passes over the buffer.
    lin: u64,
    /// Passes that flag or merge a span of the buffer per glyph.
    span: u64,
    /// Work repeated on every shaping call (`morx` feature flags).
    per_call: u64,
    /// The font has state-machine subtables, which may spend the
    /// shaper's whole operation budget.
    state_machines: bool,
    /// Cross-stream kerning chains glyph attachments.
    cursive: bool,
}

/// What the per-plan cost model needs of a font's shaping tables;
/// produced by the font-wide analysis.
#[derive(Debug, Clone, Default)]
pub(crate) struct LayoutModel {
    gsub: Option<TableModel>,
    gpos: Option<TableModel>,
    aat: AatModel,
}

/// Every feature tag `rustybuzz` 0.18 can ask a `GSUB` / `GPOS` table for
/// when it is given no user features, sorted: the tags its shapers
/// enable (`ot_shape.rs`, `ot_shaper_*.rs`). A feature with any other tag
/// is only ever applied as the *required* feature of a language system.
/// The test `requested_feature_tags_cover_what_the_shaper_applies` checks
/// the list against the shaper itself.
const REQUESTED_FEATURE_TAGS: [&[u8; 4]; 59] = [
    b"BUZZ", b"Buzz", b"HARF", b"Harf", b"aalt", b"abvf", b"abvm", b"abvs", b"akhn", b"blwf",
    b"blwm", b"blws", b"calt", b"ccmp", b"cfar", b"cjct", b"clig", b"curs", b"dist", b"dnom",
    b"fin2", b"fin3", b"fina", b"frac", b"half", b"haln", b"init", b"isol", b"kern", b"liga",
    b"ljmo", b"locl", b"ltra", b"ltrm", b"mark", b"med2", b"medi", b"mkmk", b"mset", b"nukt",
    b"numr", b"pref", b"pres", b"pstf", b"psts", b"rand", b"rclt", b"rkrf", b"rlig", b"rphf",
    b"rtla", b"rtlm", b"rvrn", b"stch", b"tjmo", b"trak", b"vatu", b"vert", b"vjmo",
];

/// Range operations per buffer glyph the shaper performs itself, whatever
/// the font: the normaliser merges clusters back to the last starter
/// (`ot_shape_normalize.rs:459`), the complex shapers flag and merge
/// syllables and move glyphs within them (`ot_shaper_indic.rs`,
/// `ot_shaper_use.rs`, `ot_shaper_khmer.rs`, `ot_shaper_myanmar.rs`,
/// `ot_shaper_arabic.rs`, `ot_shaper_hangul.rs`, `ot_shaper_thai.rs`,
/// `ot_shape.rs:564-712`), fallback positioning flags each cluster
/// (`ot_shape_fallback.rs:256`).
const SHAPER_SPANS: u64 = 16;

/// Glyphs a range operation runs over in the time of one application
/// attempt: setting a flag or comparing a cluster per glyph against a
/// coverage search and a substitution. Measured on fonts built for the
/// purpose, with 16 384 glyphs in one buffer: 512 mark-attachment
/// lookups flagging back to one base took 27 s and 256 `morx` contextual
/// subtables 13.5 s — 0.2 to 0.4 ns per glyph a range covers — against 3
/// to 7 ns per application attempt.
const SPAN_GLYPHS_PER_UNIT: u64 = 8;

/// Application attempts' worth of work per buffer glyph the shaper spends
/// whatever the font (mapping, normalising, positioning).
const SHAPER_WORK: u64 = 64;

/// Operations per input character `rustybuzz` lets its state machines
/// and nested lookups spend (`hb_buffer_t::MAX_OPS_FACTOR`), and the
/// floor of that budget (`MAX_OPS_MIN`).
const MAX_OPS_FACTOR: u64 = 1024;
const MAX_OPS_MIN: u64 = 16384;

/// Largest number of glyphs one glyph may become under a plan.
///
/// See [`ShapeCost::growth`]; a plan whose substitutions can make more of
/// one glyph (they feed each other without end, or nearly) is not
/// shaped. Corpus maximum: 71 (Noto Nastaliq Urdu Bold; 22 for the next
/// font).
pub const MAX_PLAN_GROWTH: u64 = 255;

/// Largest number of glyphs one shaping call may produce.
///
/// The text handed to the shaper is cut into chunks whose worst-case
/// glyph count stays within this, which keeps the shaper's 16-bit
/// attachment offsets (`ot_layout_gpos_table.rs:262`,
/// `cursive_pos.rs:139`) exact and its sorts and merges over a syllable
/// or a run of marks short.
pub const MAX_CHUNK_GLYPHS: u64 = 4096;

/// Largest number of glyphs of one shaping call for a plan that chains
/// glyph attachments (`GPOS` cursive attachment, cross-stream kerning).
///
/// `rustybuzz` resolves a chain by recursion, one small stack frame per
/// attached glyph, without a depth limit; this keeps the recursion to a
/// depth any thread's stack holds (measured in an optimised build: a
/// chain of 1024 glyphs is resolved on a 16 KiB stack, one of 16 384 on
/// the 2 MiB of a spawned thread).
pub const MAX_CURSIVE_CHUNK_GLYPHS: u64 = 1024;

/// Largest number of glyphs of one shaping call in a script the Indic
/// shaper handles.
///
/// The shaper numbers the glyphs of a syllable in eight
/// bits (`ot_shaper_indic.rs:1152`, an unchecked conversion) — no chunk,
/// so no syllable, may have more.
pub const MAX_INDIC_CHUNK_GLYPHS: u64 = 255;

/// Largest worst-case cost of shaping, per input unit of text (see
/// [`ShapeCost::glyph_work`]; a unit is a character, or one glyph of
/// what the shaper's normaliser may decompose it into).
///
/// A chunk is handed to the shaper only if its modelled worst case stays
/// within this per unit; a plan whose single glyph already costs more is
/// not shaped. A power of two with ample headroom over every plan of
/// the corpus: the heaviest, Noto Nastaliq Urdu Bold, needs 55 281
/// units per unit of 300 characters of common Arabic words (3425 per
/// glyph and 1043 range operations, joining letters that its contextual
/// lookups can — as far as the tables say — turn into ten glyphs each),
/// 9.5 times less than the cap; the next heaviest plans need 8559
/// (Leelawadee UI, Thai words), 6119 (Noto Sans 2, Latin) and 4371
/// (Scheherazade).
/// What bounds the *time* of a call is not this cap but the budget
/// ([`MAX_TEXT_SHAPE_WORK`]).
pub const MAX_SHAPE_UNIT_WORK: u64 = 1 << 19;

/// Largest worst-case cost of a shaping call that does not depend on
/// the text ([`ShapeCost::call_work`]).
///
/// That is the floor of the shaper's operation budget, plus the feature
/// flags of `morx` chains. No font of the corpus has state-machine
/// tables (its maximum is 0).
pub const MAX_SHAPE_CALL_WORK: u64 = 1 << 15;

/// Most shaping work a budget made [for a text](crate::ShapeBudget::for_text)
/// allows, however long the text.
///
/// The budget is linear in the text up to this many units and no more:
/// a font and a text that realise the model exactly then hold one call
/// for two to two and a half seconds. Measured (optimised build, one
/// call on 16 384 to 60 000 characters with the default budget, which
/// ran out in each) on fonts built for each term: 16 000 to 30 000
/// Single substitutions applying at every glyph cost 2.6 to 3.0 ns per
/// charged unit (the slowest: 2.0 to 2.2 s for the call), as many
/// Multiple substitutions 2.0 to 2.6 ns, 4000 to 16 000 `GPOS` Single
/// adjustments 1.5 to 2.2 ns; fonts
/// whose substitutions walk every glyph through the coverage
/// of `k` chained-context lookups that compare `b` glyphs each (`k` from
/// 30 to 2500, `b` from 1 to 3000) 0.2 to 1.4 ns (0.15 to 1.1 s for the
/// call); and, measured earlier and not again, 512 mark-attachment
/// lookups over unbroken marks 0.2 ns and 256 `morx` contextual
/// subtables 1.7 ns — so the ceiling stands for 2.4 s on the slowest of
/// these. Past it, text is laid out without shaping. How much text that is depends on the font:
/// about 1.4 million characters of a typical Latin text font (Arial,
/// Tahoma, Segoe UI; 0.8 million for Calibri), 132 000 for the heaviest
/// Latin plan of the corpus (Noto Sans 2, 6100 units per character),
/// 51 000 for Devanagari and Thai (Noto Serif Devanagari, Leelawadee
/// UI), 13 000 to 16 000 for Noto Nastaliq Urdu (45 000 to 55 000 units
/// per character); real fonts take 0.03 to 0.3 s over that much text.
/// Not applied to a [trusted](crate::Typeface::set_trusted) typeface.
pub const MAX_TEXT_SHAPE_WORK: u64 = 3 << 28;

/// Glyphs a text may become and still be shaped in one call whenever the
/// plan affords it (short texts and single words are never cut for the
/// sake of the budget).
pub const MAX_WHOLE_TEXT_GLYPHS: u64 = 256;

/// Largest number of steps the analysis of what the glyphs of one plan
/// become and cost (`TableModel::paths`) may take.
///
/// One step per substitution and per heavy coverage entry it reads, in
/// every order of every language system the plan may use. No plan of
/// the corpus needs a
/// quarter of it (the analysis of the slowest takes 0.1 s, with a
/// language set; under 20 ms without).
pub const MAX_PLAN_GROWTH_WORK: u64 = 1 << 23;

/// Why a shaping plan is refused although the font is shapeable.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PlanRefusal {
    /// The font's shaping tables are refused as a whole.
    Font(LayoutRefusal),
    /// The plan's lookups can grow the buffer by more than
    /// [`MAX_PLAN_GROWTH`].
    Growth,
    /// Even a chunk of one unit that stays one glyph costs more than
    /// [`MAX_SHAPE_UNIT_WORK`].
    UnitWork,
    /// A call costs more than [`MAX_SHAPE_CALL_WORK`] whatever the text.
    CallWork,
    /// Selecting the plan's lookups took more than
    /// [`MAX_LAYOUT_WALK_WORK`] steps, or analysing how far they can
    /// grow the buffer more than [`MAX_PLAN_GROWTH_WORK`].
    WalkBudget,
}

/// The worst-case cost of shaping with one plan: the lookups `rustybuzz`
/// selects for one script (and language) of one font.
///
/// See the [module documentation](self) for the model.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[allow(
    clippy::struct_excessive_bools,
    reason = "independent properties of a plan, each read on its own"
)]
pub struct ShapeCost {
    /// Application attempts and comparisons per buffer glyph.
    pub lin: u64,
    /// Range operations per buffer glyph, each of which may touch every
    /// glyph of the buffer.
    pub span: u64,
    /// Largest number of buffer glyphs per input unit.
    pub growth: u64,
    /// Work repeated on every call, whatever the text.
    pub per_call: u64,
    /// The plan attaches glyphs to each other.
    pub attachments: bool,
    /// The plan chains attachments (see [`MAX_CURSIVE_CHUNK_GLYPHS`]).
    pub cursive: bool,
    /// The plan runs state machines, which may spend the shaper's whole
    /// operation budget.
    pub state_machines: bool,
    /// The script is one the Indic shaper handles (see
    /// [`MAX_INDIC_CHUNK_GLYPHS`]).
    pub indic: bool,
    refusal: Option<PlanRefusal>,
}

impl ShapeCost {
    /// The cost of a plan that cannot be shaped.
    const fn refused(refusal: PlanRefusal) -> Self {
        Self {
            lin: 0,
            span: 0,
            growth: 1,
            per_call: 0,
            attachments: false,
            cursive: false,
            state_machines: false,
            indic: false,
            refusal: Some(refusal),
        }
    }

    /// Why the plan is not shaped, if it is not.
    #[must_use]
    pub const fn refusal(&self) -> Option<PlanRefusal> {
        self.refusal
    }

    /// Add what mapping a character to its glyph costs the shaper to the
    /// per-glyph cost: `groups` `cmap` format 13 groups compared one by
    /// one, `ranges` default-variation ranges scanned (a range operation
    /// each).
    pub(crate) const fn with_mapping_work(mut self, groups: u64, ranges: u64) -> Self {
        if self.refusal.is_none() {
            self.lin = self
                .lin
                .saturating_add(groups)
                .saturating_add(ranges / SPAN_GLYPHS_PER_UNIT);
            if !self.affords(1, 1) {
                self.refusal = Some(PlanRefusal::UnitWork);
            }
        }
        self
    }

    /// Worst-case cost of a shaping call whatever the text: the work
    /// repeated per call, and the floor of the shaper's operation budget
    /// when the plan runs state machines. At most
    /// [`MAX_SHAPE_CALL_WORK`] for a plan that is shaped.
    #[must_use]
    pub const fn call_work(&self) -> u64 {
        if self.refusal.is_some() {
            return u64::MAX;
        }
        self.per_call
            .saturating_add(if self.state_machines { MAX_OPS_MIN } else { 0 })
    }

    /// Largest number of glyphs one shaping call may produce with this
    /// plan: [`MAX_INDIC_CHUNK_GLYPHS`] in a script of the Indic shaper,
    /// [`MAX_CURSIVE_CHUNK_GLYPHS`] for a plan that chains attachments,
    /// else [`MAX_CHUNK_GLYPHS`].
    #[must_use]
    pub const fn glyph_limit(&self) -> u64 {
        if self.indic {
            MAX_INDIC_CHUNK_GLYPHS
        } else if self.cursive {
            MAX_CURSIVE_CHUNK_GLYPHS
        } else {
            MAX_CHUNK_GLYPHS
        }
    }

    /// Worst-case cost of what a shaping call does with a chunk of
    /// `units` input units that can become `glyphs` glyphs.
    ///
    /// `glyphs * lin` plus `glyphs * glyphs * span / 8` (a range
    /// operation is cheap per glyph), plus the shaper's operation budget
    /// for the chunk when the plan runs state machines.
    #[must_use]
    pub const fn glyph_work(&self, units: u64, glyphs: u64) -> u64 {
        if self.refusal.is_some() {
            return u64::MAX;
        }
        let ops = if self.state_machines {
            units.saturating_mul(MAX_OPS_FACTOR)
        } else {
            0
        };
        glyphs
            .saturating_mul(self.lin)
            .saturating_add(
                glyphs.saturating_mul(glyphs).saturating_mul(self.span) / SPAN_GLYPHS_PER_UNIT,
            )
            .saturating_add(ops)
    }

    /// [`Self::glyph_work`] for a chunk every unit of which grows as far
    /// as any glyph of the font can: `glyphs = units * growth`.
    #[must_use]
    pub const fn text_work(&self, units: u64) -> u64 {
        self.glyph_work(units, units.saturating_mul(self.growth))
    }

    /// The size, in glyphs, [`crate::Shaper`] aims at for the chunks of
    /// a long text: where the range operations of a chunk cost about as
    /// much as its per-glyph work (`8 * lin / span`, at least 64 and at
    /// most [`Self::glyph_limit`]). A larger chunk costs more per
    /// character in the worst case, which a budget pays for.
    #[must_use]
    pub const fn chunk_target(&self) -> u64 {
        let balanced = SPAN_GLYPHS_PER_UNIT.saturating_mul(self.lin)
            / if self.span == 0 { 1 } else { self.span };
        let target = if balanced < 64 { 64 } else { balanced };
        if target > self.glyph_limit() {
            self.glyph_limit()
        } else {
            target
        }
    }

    /// Whether a chunk of `units` input units that can become `glyphs`
    /// glyphs may be handed to the shaper: it is within
    /// [`Self::glyph_limit`] and its [`Self::glyph_work`] within
    /// [`MAX_SHAPE_UNIT_WORK`] per unit.
    #[must_use]
    pub const fn affords(&self, units: u64, glyphs: u64) -> bool {
        self.refusal.is_none()
            && glyphs <= self.glyph_limit()
            && self.glyph_work(units, glyphs) <= units.saturating_mul(MAX_SHAPE_UNIT_WORK)
    }

    /// Worst-case cost, in application attempts, of one shaping call on
    /// such a chunk: [`Self::call_work`] plus [`Self::glyph_work`].
    #[must_use]
    pub const fn chunk_work(&self, units: u64, glyphs: u64) -> u64 {
        self.call_work()
            .saturating_add(self.glyph_work(units, glyphs))
    }

    /// Largest chunk, in input units, that may be handed to the shaper
    /// whatever its characters are (every one growing as far as any
    /// glyph of the font can). 0 when only text of glyphs that grow less
    /// can be shaped, and for a refused plan.
    #[must_use]
    pub fn max_chunk_units(&self) -> u64 {
        if self.refusal.is_some() {
            return 0;
        }
        let growth = self.growth.max(1);
        let within = |units: u64| units == 0 || self.affords(units, units.saturating_mul(growth));
        let mut units = self.glyph_limit() / growth;
        // The cost per unit grows with the chunk: bisect for the largest
        // chunk within the allowance.
        if !within(units) {
            let (mut lo, mut hi) = (0u64, units);
            while lo + 1 < hi {
                let mid = lo + (hi - lo) / 2;
                if within(mid) {
                    lo = mid;
                } else {
                    hi = mid;
                }
            }
            units = lo;
        }
        units
    }
}

/// Which language systems a plan may be selected from.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) struct PlanKey {
    /// The ISO 15924 tag of the shaper's script, if it has one.
    pub script: Option<[u8; 4]>,
    /// A language is set: any script and language system may be chosen.
    pub any_language: bool,
}

/// The OpenType script tags `rustybuzz` looks for, in order, for a script
/// with ISO 15924 tag `iso` (`tag.rs`, `all_tags_from_script`).
fn script_tags(iso: [u8; 4]) -> Vec<[u8; 4]> {
    let mut tags = Vec::with_capacity(3);
    let new_tag: Option<&[u8; 4]> = match &iso {
        b"Beng" => Some(b"bng2"),
        b"Deva" => Some(b"dev2"),
        b"Gujr" => Some(b"gjr2"),
        b"Guru" => Some(b"gur2"),
        b"Knda" => Some(b"knd2"),
        b"Mlym" => Some(b"mlm2"),
        b"Orya" => Some(b"ory2"),
        b"Taml" => Some(b"tml2"),
        b"Telu" => Some(b"tel2"),
        b"Mymr" => Some(b"mym2"),
        _ => None,
    };
    if let Some(&tag) = new_tag {
        if &tag != b"mym2" {
            tags.push([tag[0], tag[1], tag[2], b'3']);
        }
        tags.push(tag);
    }
    tags.push(match &iso {
        b"Hira" => *b"kana",
        b"Laoo" => *b"lao ",
        b"Yiii" => *b"yi  ",
        b"Nkoo" => *b"nko ",
        b"Vaii" => *b"vai ",
        _ => [iso[0] | 0x20, iso[1], iso[2], iso[3]],
    });
    tags
}

/// `LazyArray16::binary_search_by` over `count` six-byte `{ tag, offset }`
/// records at `data[at..]`, exactly as `ttf-parser` runs it (the records
/// of a hostile font need not be sorted): the index of the record it
/// finds for `tag`.
fn find_record(data: &[u8], at: usize, count: usize, tag: [u8; 4]) -> Option<usize> {
    let tag_at = |index: usize| data.get(at + index * 6..at + index * 6 + 4);
    let mut size = count;
    if size == 0 {
        return None;
    }
    let mut base = 0usize;
    while size > 1 {
        let half = size / 2;
        let mid = base + half;
        if tag_at(mid)? <= tag.as_slice() {
            base = mid;
        }
        size -= half;
    }
    (tag_at(base)? == tag.as_slice()).then_some(base)
}

/// One plan's selection from one table.
#[derive(Default)]
struct TableCost {
    light: u64,
    /// Heavy work per buffer glyph: the most any glyph can meet on its
    /// way through the plan ([`TableModel::paths`]).
    heavy_lin: u64,
    span: u64,
    /// Per glyph id, the heavy work (`lin`, `span`) of the table's own
    /// lookups: what `GPOS` hands the `GSUB` analysis, which follows a
    /// glyph through its substitutions up to the id positioning sees.
    weights: Option<Vec<[u64; 2]>>,
    growth: u64,
    /// Per glyph id, how many glyphs it can become (see
    /// [`TableModel::paths`]); `None` when no glyph grows.
    sizes: Option<Vec<u8>>,
    attach: bool,
    cursive: bool,
}

/// Steps spent selecting a plan.
struct PlanWalk {
    /// Steps selecting the lookups.
    selection: u64,
    /// Steps of the growth analysis.
    growth: u64,
}

impl PlanWalk {
    const fn step(&mut self, n: u64) -> Result<(), PlanRefusal> {
        self.selection = self.selection.saturating_add(n);
        if self.selection > MAX_LAYOUT_WALK_WORK {
            Err(PlanRefusal::WalkBudget)
        } else {
            Ok(())
        }
    }

    const fn grow(&mut self, n: u64) -> Result<(), PlanRefusal> {
        self.growth = self.growth.saturating_add(n);
        if self.growth > MAX_PLAN_GROWTH_WORK {
            Err(PlanRefusal::WalkBudget)
        } else {
            Ok(())
        }
    }
}

impl TableModel {
    /// The language systems a plan for `key` may use: `rustybuzz`'s
    /// `select_script` and `select_script_language`, or every language
    /// system of the table when a language is set (the language decides
    /// through tables this module does not mirror).
    fn language_systems<'t>(
        &self,
        table: &'t [u8],
        key: PlanKey,
        walk: &mut PlanWalk,
    ) -> Result<Vec<&'t [u8]>, PlanRefusal> {
        let Some(list) = tail(table, self.scripts) else {
            return Ok(Vec::new());
        };
        let count = usize::from(be_u16(list, 0).unwrap_or(0));
        let script_at = |index: usize| {
            be_u16(list, 2 + index * 6 + 4).and_then(|offset| tail(list, usize::from(offset)))
        };
        // Script: defaultLangSys Offset16, langSysCount u16, records.
        let default_of = |script: &'t [u8]| at_offset16(script, 0);
        let language_at = |script: &'t [u8], index: usize| {
            be_u16(script, 4 + index * 6 + 4).and_then(|offset| tail(script, usize::from(offset)))
        };
        let mut systems = Vec::new();
        if key.any_language {
            for index in 0..count {
                walk.step(1)?;
                let Some(script) = script_at(index) else {
                    continue;
                };
                systems.extend(default_of(script));
                for language in 0..usize::from(be_u16(script, 2).unwrap_or(0)) {
                    walk.step(1)?;
                    systems.extend(language_at(script, language));
                }
            }
            return Ok(systems);
        }
        let mut candidates = key.script.map(script_tags).unwrap_or_default();
        candidates.extend([*b"DFLT", *b"dflt", *b"latn"]);
        let Some(script) = candidates
            .into_iter()
            .find_map(|tag| find_record(list, 2, count, tag))
            .and_then(script_at)
        else {
            return Ok(systems);
        };
        // No language tags: the language system tagged `dflt`, if the
        // script lists one, else its default language system.
        let languages = usize::from(be_u16(script, 2).unwrap_or(0));
        let system = find_record(script, 4, languages, *b"dflt")
            .map_or_else(|| default_of(script), |index| language_at(script, index));
        systems.extend(system);
        Ok(systems)
    }

    /// The alternate feature tables the `FeatureVariations` table can
    /// substitute, by feature index.
    ///
    /// The shaper uses the substitutions of one record — the first whose
    /// conditions hold at the default instance — and falls back to the
    /// feature itself where that record has nothing usable. Rather than
    /// mirror that choice, a plan is charged for the feature *and* every
    /// alternate any record has for it.
    fn alternates<'t>(
        &self,
        table: &'t [u8],
        walk: &mut PlanWalk,
    ) -> Result<Vec<(u16, &'t [u8])>, PlanRefusal> {
        let mut alternates = Vec::new();
        let Some(data) = self.variations.and_then(|offset| tail(table, offset)) else {
            return Ok(alternates);
        };
        // majorVersion u16, minorVersion u16, recordCount u32, then
        // { conditionSet Offset32, featureTableSubstitution Offset32 }.
        let records = be_u32(data, 4).unwrap_or(0);
        for i in 0..records {
            walk.step(1)?;
            let Some(offset) = i
                .checked_mul(8)
                .and_then(|at| be_u32(data, at.checked_add(12)?))
            else {
                break;
            };
            let Some(substitution) = tail(data, offset) else {
                continue;
            };
            // version u32, substitutionCount u16, then
            // { featureIndex u16, alternateFeature Offset32 }.
            for j in 0..usize::from(be_u16(substitution, 4).unwrap_or(0)) {
                walk.step(1)?;
                let Some(index) = be_u16(substitution, 6 + j * 6) else {
                    break;
                };
                if let Some(feature) =
                    be_u32(substitution, 8 + j * 6).and_then(|offset| tail(substitution, offset))
                {
                    alternates.push((index, feature));
                }
            }
        }
        alternates.sort_by_key(|&(index, _)| index);
        Ok(alternates)
    }

    /// Per glyph id, the heavy work (`lin`, `span`) of the lookups of
    /// this table — `refs[lookup]` applications of each — at a glyph with
    /// that id: for every subtable that costs more than its coverage
    /// search, that extra cost added up over the glyphs of its primary
    /// coverage. `None` when no such subtable is referenced.
    ///
    /// This is the whole heavy cost of a glyph only where glyph ids do
    /// not change between the lookups counted: in `GPOS`, and among
    /// lookups that do not run.
    fn heavy_weights(
        &self,
        table: &[u8],
        refs: &[u32],
        walk: &mut PlanWalk,
    ) -> Result<Option<Vec<[u64; 2]>>, PlanRefusal> {
        // Difference arrays over the glyph id space.
        let mut sums: Vec<[u128; 4]> = Vec::new();
        for heavy in &self.heavy {
            let refs = u128::from(refs.get(usize::from(heavy.lookup)).copied().unwrap_or(0));
            let Some(coverage) = tail(table, heavy.coverage).filter(|_| refs > 0) else {
                continue;
            };
            if sums.is_empty() {
                sums = vec![[0; 4]; GLYPH_IDS + 1];
            }
            let (lin, span) = (u128::from(heavy.lin) * refs, u128::from(heavy.span) * refs);
            let mut cover = |first: u16, last: u16| {
                if first <= last {
                    let (first, end) = (usize::from(first), usize::from(last) + 1);
                    sums[first][0] += lin;
                    sums[first][1] += span;
                    sums[end][2] += lin;
                    sums[end][3] += span;
                }
            };
            let count = usize::from(be_u16(coverage, 2).unwrap_or(0));
            let ranges = be_u16(coverage, 0) == Some(2);
            for i in 0..count {
                walk.step(1)?;
                if ranges {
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
        if sums.is_empty() {
            return Ok(None);
        }
        let clamp = |sum: u128| u64::try_from(sum).unwrap_or(u64::MAX).min(WEIGHT_LIMIT);
        let (mut lin, mut span) = (0u128, 0u128);
        let weights = sums[..GLYPH_IDS]
            .iter()
            .map(|sums| {
                lin = lin + sums[0] - sums[2];
                span = span + sums[1] - sums[3];
                [clamp(lin), clamp(span)]
            })
            .collect();
        Ok(Some(weights))
    }

    /// The cost of the lookups a plan for `key` applies from this table.
    ///
    /// `positioning` says the table is `GPOS`: glyph ids do not change
    /// while its lookups run, so the heavy work of a glyph is the sum
    /// over the lookups covering its id ([`Self::heavy_weights`], handed
    /// on in [`TableCost::weights`]). For `GSUB` the ids do change: the
    /// heavy work is followed along what each glyph can become
    /// ([`Self::paths`]), ending in `after` — the `GPOS` weights of the
    /// id it has by then.
    #[allow(
        clippy::too_many_lines,
        reason = "one pass mirroring the shaper's plan compilation step by step"
    )]
    fn plan_cost(
        &self,
        table: &[u8],
        key: PlanKey,
        morx: bool,
        positioning: bool,
        after: Option<&[[u64; 2]]>,
        walk: &mut PlanWalk,
    ) -> Result<TableCost, PlanRefusal> {
        let mut cost = TableCost {
            growth: 1,
            ..TableCost::default()
        };
        // Whatever this table adds, a glyph costs what follows it.
        let after_most = after.map_or([0; 2], |after| {
            after.iter().fold([0u64; 2], |most, weight| {
                [most[0].max(weight[0]), most[1].max(weight[1])]
            })
        });
        cost.heavy_lin = after_most[0];
        cost.span = after_most[1];
        let Some(features) = tail(table, self.features) else {
            return Ok(cost);
        };
        let feature_count = usize::from(be_u16(features, 0).unwrap_or(0));
        let feature_tag = |index: usize| features.get(2 + index * 6..2 + index * 6 + 4);
        let feature_table = |index: usize| {
            be_u16(features, 2 + index * 6 + 4)
                .and_then(|offset| tail(features, usize::from(offset)))
        };
        let alternates = self.alternates(table, walk)?;

        // References to each lookup: the most any one candidate language
        // system has.
        let mut most = vec![0u32; self.lookups.len()];
        let mut current = vec![0u32; self.lookups.len()];
        let mut touched: Vec<u16> = Vec::new();
        let mut paths = PathAnalysis {
            after,
            after_most,
            state: None,
            seen: std::collections::HashSet::new(),
        };
        for system in self.language_systems(table, key, walk)? {
            // LangSys: lookupOrder u16, requiredFeatureIndex u16,
            // featureIndexCount u16, feature indices.
            let listed = usize::from(be_u16(system, 4).unwrap_or(0));
            let mut selected: Vec<PlanFeature> = Vec::new();
            // The required feature first (applied whatever its tag), then
            // the first listed feature of every tag a plan asks for
            // (`find_language_feature`).
            for i in 0..=listed {
                walk.step(1)?;
                let Some(index) = be_u16(system, if i == 0 { 2 } else { 4 + i * 2 }) else {
                    break;
                };
                let index = usize::from(index);
                if index >= feature_count {
                    continue;
                }
                let Some(tag) = feature_tag(index).and_then(|tag| tag.first_chunk::<4>()) else {
                    continue;
                };
                if i > 0 {
                    let requested = REQUESTED_FEATURE_TAGS.binary_search(&tag).is_ok();
                    if !requested
                        || selected
                            .iter()
                            .any(|feature| !feature.required && feature.tag == *tag)
                    {
                        continue;
                    }
                }
                // The feature, and whatever a variation record may put
                // in its place.
                let first =
                    alternates.partition_point(|&(alternate, _)| usize::from(alternate) < index);
                let candidates = feature_table(index).into_iter().chain(
                    alternates[first..]
                        .iter()
                        .take_while(|&&(alternate, _)| usize::from(alternate) == index)
                        .map(|&(_, feature)| feature),
                );
                let mut lookups = Vec::new();
                for feature in candidates {
                    // Feature: featureParams u16, lookupIndexCount u16,
                    // indices.
                    for j in 0..usize::from(be_u16(feature, 2).unwrap_or(0)) {
                        walk.step(1)?;
                        let Some(lookup) = be_u16(feature, 4 + j * 2) else {
                            break;
                        };
                        if usize::from(lookup) < self.lookups.len() {
                            lookups.push(lookup);
                        }
                    }
                }
                selected.push(PlanFeature {
                    tag: *tag,
                    required: i == 0,
                    lookups,
                });
            }
            let mut light = 0u64;
            for &lookup in selected.iter().flat_map(|feature| &feature.lookups) {
                let model = &self.lookups[usize::from(lookup)];
                light = light.saturating_add(model.light);
                cost.attach |= model.attach;
                cost.cursive |= model.cursive;
                let count = &mut current[usize::from(lookup)];
                if *count == 0 {
                    touched.push(lookup);
                }
                *count = count.saturating_add(1);
            }
            cost.light = cost.light.max(light);
            for lookup in std::mem::take(&mut touched) {
                let slot = usize::from(lookup);
                most[slot] = most[slot].max(current[slot]);
                current[slot] = 0;
            }
            if !positioning {
                self.paths(table, &selected, key, morx, &mut paths, walk, &mut cost)?;
            }
        }

        if positioning && let Some(weights) = self.heavy_weights(table, &most, walk)? {
            // The heaviest glyph: what the heavy subtables covering it
            // cost, each as often as its lookup is referenced.
            for weight in &weights {
                cost.heavy_lin = cost.heavy_lin.max(weight[0]);
                cost.span = cost.span.max(weight[1]);
            }
            cost.weights = Some(weights);
        }
        Ok(cost)
    }
}

/// One feature a language system contributes to a plan.
struct PlanFeature {
    tag: [u8; 4],
    /// It is the required feature of the language system.
    required: bool,
    /// The lookups of the feature table, and of every alternate a
    /// feature-variation record may put in its place.
    lookups: Vec<u16>,
}

/// The order in which one of `rustybuzz`'s shapers applies the `GSUB`
/// features it asks for: features are grouped into stages (the shaper's
/// "pauses" separate them), the stages run in order, and within a stage
/// the lookups of all its features run once each, in lookup-list order
/// (`hb_ot_map_builder_t::compile`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum StageOrder {
    /// The default shaper (also Hangul, Hebrew, Thai, and any script
    /// when the font has `morx`): `rvrn`, then everything else.
    Default,
    /// `ot_shaper_arabic.rs`. The two pauses the shaper adds only
    /// sometimes — before `calt` for the Arabic script itself, before
    /// `rclt` when the language system has no such feature — are fields.
    Arabic {
        fallback_pause: bool,
        rclt_pause: bool,
    },
    /// `ot_shaper_indic.rs`.
    Indic,
    /// `ot_shaper_khmer.rs`.
    Khmer,
    /// `ot_shaper_myanmar.rs`.
    Myanmar,
    /// `ot_shaper_use.rs`.
    Universal,
}

impl StageOrder {
    /// The stage in which a feature with tag `tag` is applied; `None`
    /// for a tag the shaper does not ask for (or switches off).
    ///
    /// Transcribed from `hb_ot_shape_planner_t::collect_features`
    /// (`ot_shape.rs`) and each shaper's `collect_features` /
    /// `override_features`: a feature added more than once is applied in
    /// the earliest of its stages.
    #[allow(
        clippy::too_many_lines,
        reason = "one table per shaper, transcribed side by side with its source"
    )]
    fn stage(self, tag: [u8; 4]) -> Option<u8> {
        let tag = &tag;
        if tag == b"rvrn" {
            return Some(0);
        }
        // Stage 1, before any shaper-specific feature.
        let early = matches!(
            tag,
            b"ltra"
                | b"ltrm"
                | b"rtla"
                | b"rtlm"
                | b"frac"
                | b"numr"
                | b"dnom"
                | b"rand"
                | b"trak"
                | b"Harf"
                | b"HARF"
        );
        if early {
            return Some(1);
        }
        // Added after the shaper's own features, in its last stage.
        let common = matches!(
            tag,
            b"Buzz"
                | b"BUZZ"
                | b"abvm"
                | b"blwm"
                | b"ccmp"
                | b"locl"
                | b"mark"
                | b"mkmk"
                | b"rlig"
                | b"calt"
                | b"clig"
                | b"curs"
                | b"dist"
                | b"kern"
                | b"liga"
                | b"rclt"
        );
        let (own, last) = match self {
            Self::Default => (matches!(tag, b"ljmo" | b"vjmo" | b"tjmo").then_some(1), 1),
            Self::Arabic {
                fallback_pause,
                rclt_pause,
            } => {
                let calt = 10 + u8::from(fallback_pause);
                let last = calt + u8::from(rclt_pause);
                let own = match tag {
                    b"stch" => Some(1),
                    b"ccmp" | b"locl" => Some(2),
                    b"isol" => Some(3),
                    b"fina" => Some(4),
                    b"fin2" => Some(5),
                    b"fin3" => Some(6),
                    b"medi" => Some(7),
                    b"med2" => Some(8),
                    b"init" => Some(9),
                    b"rlig" => Some(10),
                    b"calt" => Some(calt),
                    b"mset" => Some(last),
                    _ => None,
                };
                (own, last)
            }
            Self::Indic => {
                let own = match tag {
                    b"liga" => return None,
                    b"locl" | b"ccmp" => Some(2),
                    b"nukt" => Some(3),
                    b"akhn" => Some(4),
                    b"rphf" => Some(5),
                    b"rkrf" => Some(6),
                    b"pref" => Some(7),
                    b"blwf" => Some(8),
                    b"abvf" => Some(9),
                    b"half" => Some(10),
                    b"pstf" => Some(11),
                    b"vatu" => Some(12),
                    b"cjct" => Some(13),
                    b"init" | b"pres" | b"abvs" | b"blws" | b"psts" | b"haln" => Some(15),
                    _ => None,
                };
                (own, 15)
            }
            Self::Khmer => {
                let own = match tag {
                    b"liga" => return None,
                    b"locl" | b"ccmp" | b"pref" | b"blwf" | b"abvf" | b"pstf" | b"cfar" => Some(3),
                    b"pres" | b"abvs" | b"blws" | b"psts" => Some(4),
                    _ => None,
                };
                (own, 4)
            }
            Self::Myanmar => {
                let own = match tag {
                    b"locl" | b"ccmp" => Some(2),
                    b"rphf" => Some(3),
                    b"pref" => Some(4),
                    b"blwf" => Some(5),
                    b"pstf" => Some(6),
                    b"pres" | b"abvs" | b"blws" | b"psts" => Some(8),
                    _ => None,
                };
                (own, 8)
            }
            Self::Universal => {
                let own = match tag {
                    b"locl" | b"ccmp" | b"nukt" | b"akhn" => Some(2),
                    b"rphf" => Some(3),
                    b"pref" => Some(5),
                    b"rkrf" | b"abvf" | b"blwf" | b"half" | b"pstf" | b"vatu" | b"cjct" => Some(6),
                    b"isol" | b"init" | b"medi" | b"fina" => Some(8),
                    b"abvs" | b"blws" | b"haln" | b"pres" | b"psts" => Some(9),
                    _ => None,
                };
                (own, 9)
            }
        };
        own.or_else(|| common.then_some(last))
    }

    /// The orders `rustybuzz` may use for a script (ISO 15924 tag) in a
    /// font with or without a `morx` table.
    ///
    /// With `morx` every script gets the default order (the shaper then
    /// drops its script-specific feature set). Otherwise the shaper is
    /// picked by script, and for some scripts also by the script tag
    /// found in the font (`hb_ot_shape_complex_categorize`): every
    /// shaper the script can get is listed.
    fn for_script(script: Option<[u8; 4]>, morx: bool) -> Vec<Self> {
        let arabic = |fallback_pause| {
            [false, true].map(|rclt_pause| Self::Arabic {
                fallback_pause,
                rclt_pause,
            })
        };
        if morx {
            return vec![Self::Default];
        }
        match script.as_ref() {
            // No script: the default shaper. These scripts get the
            // default, Hangul, Hebrew or Thai shaper, which all apply
            // their features in the default order.
            None
            | Some(
                b"Latn" | b"Grek" | b"Cyrl" | b"Armn" | b"Geor" | b"Hebr" | b"Thai" | b"Laoo"
                | b"Hang" | b"Hani" | b"Hira" | b"Kana" | b"Bopo" | b"Ethi",
            ) => vec![Self::Default],
            // Always the Arabic shaper.
            Some(b"Arab") => arabic(true).to_vec(),
            // The Arabic shaper unless the font only has a default
            // script.
            Some(b"Syrc") => std::iter::once(Self::Default)
                .chain(arabic(false))
                .collect(),
            Some(b"Khmr") => vec![Self::Khmer],
            // The default shaper for a font with a default, `latn` or
            // (Myanmar) old-style script tag.
            Some(b"Mymr") => vec![Self::Default, Self::Myanmar],
            Some(script) if INDIC_SCRIPTS.contains(&script) => {
                vec![Self::Default, Self::Indic, Self::Universal]
            }
            Some(_) => vec![Self::Default, Self::Universal],
        }
    }
}

/// Call `visit(glyph, coverage index)` for every glyph the coverage table
/// `coverage` can report as covered, with the index it reports.
///
/// The parser bisects the table, so on a table that is not sorted it may
/// miss entries; whatever it finds is one of the entries listed.
fn covered(
    coverage: &[u8],
    walk: &mut PlanWalk,
    mut visit: impl FnMut(u16, usize, &mut PlanWalk) -> Result<(), PlanRefusal>,
) -> Result<(), PlanRefusal> {
    let count = usize::from(be_u16(coverage, 2).unwrap_or(0));
    match be_u16(coverage, 0) {
        Some(1) => {
            for index in 0..count {
                walk.grow(1)?;
                let Some(glyph) = be_u16(coverage, 4 + index * 2) else {
                    break;
                };
                visit(glyph, index, walk)?;
            }
        }
        Some(2) => {
            for range in 0..count {
                walk.grow(1)?;
                // startGlyphID, endGlyphID, startCoverageIndex.
                let (Some(first), Some(last), Some(start)) = (
                    be_u16(coverage, 4 + range * 6),
                    be_u16(coverage, 6 + range * 6),
                    be_u16(coverage, 8 + range * 6),
                ) else {
                    break;
                };
                for glyph in first..=last {
                    walk.grow(1)?;
                    visit(glyph, usize::from(start) + usize::from(glyph - first), walk)?;
                }
            }
        }
        _ => {}
    }
    Ok(())
}

/// What is known of a glyph id at one point of a plan, looking ahead
/// from there to the end of the plan.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct PathValue {
    /// Most glyphs a glyph with this id can still become.
    size: u64,
    /// Most heavy work (application attempts, range operations) the
    /// glyph and everything it becomes can still meet.
    weight: [u64; 2],
}

/// Sums over ranges of glyph ids: a Fenwick tree to which a value is
/// added for a range of ids and from which the total at one id is read,
/// either in `O(log n)`.
struct RangeSums {
    tree: Vec<u64>,
}

impl RangeSums {
    fn new() -> Self {
        Self {
            tree: vec![0; GLYPH_IDS + 2],
        }
    }

    /// Add `value` to every id from `first` on. (Wrapping: the second
    /// half of a range takes the value back; true totals stay far below
    /// 2^64, see [`WEIGHT_LIMIT`].)
    fn add_from(&mut self, first: usize, value: u64) {
        let mut at = first + 1;
        while at < self.tree.len() {
            self.tree[at] = self.tree[at].wrapping_add(value);
            at += at & at.wrapping_neg();
        }
    }

    /// Add `value` to the ids `first..=last`.
    fn add(&mut self, first: u16, last: u16, value: u64) {
        self.add_from(usize::from(first), value);
        self.add_from(usize::from(last) + 1, value.wrapping_neg());
    }

    /// The total at `id`.
    fn at(&self, id: u16) -> u64 {
        let mut at = usize::from(id) + 1;
        let mut sum = 0u64;
        while at > 0 {
            sum = sum.wrapping_add(self.tree[at]);
            at -= at & at.wrapping_neg();
        }
        sum
    }

    /// The totals of all ids, in id order; the tree is left empty.
    fn drain(&mut self) -> impl Iterator<Item = u64> + '_ {
        // Undo the tree: each node then holds what was added at exactly
        // its id, and the running sum is the total.
        for at in (1..self.tree.len()).rev() {
            let parent = at + (at & at.wrapping_neg());
            if parent < self.tree.len() {
                self.tree[parent] = self.tree[parent].wrapping_sub(self.tree[at]);
            }
        }
        let mut sum = 0u64;
        self.tree[1..=GLYPH_IDS].iter_mut().map(move |node| {
            sum = sum.wrapping_add(std::mem::take(node));
            sum
        })
    }
}

/// Largest heavy weight tracked per glyph id, and largest single amount
/// added to a range of ids. A glyph over either is thousands of times
/// over [`MAX_SHAPE_UNIT_WORK`] (times [`MAX_PLAN_GROWTH`]), so clamping
/// never turns a refused plan into a shaped one; and with at most
/// [`MAX_PLAN_GROWTH_WORK`] additions and 65 535 summands no sum of
/// clamped values overflows.
const WEIGHT_LIMIT: u64 = 1 << 38;

/// Per glyph id, looking ahead from the current point of a plan: the
/// largest number of glyphs it can have become once the lookups applied
/// after that point have run, and the most heavy work it can meet in
/// them ([`PathValue`]).
struct GlyphPaths {
    sizes: Vec<u32>,
    /// Heavy work, the part set per id …
    weights: Vec<[u64; 2]>,
    /// … and the part added to ranges of ids (coverage ranges).
    ranges: [RangeSums; 2],
    /// `ranges` is not empty.
    ranged: bool,
    /// What the lookup being applied makes of the glyphs it replaces;
    /// taken over when the lookup is done (a lookup does not look again
    /// at what it has just put into the buffer).
    pending: Vec<(u16, PathValue)>,
    /// Some size is over 1.
    grown: bool,
    /// Some weight is over 0.
    weighted: bool,
    /// Every value overwritten, with the size and per-id weight it had:
    /// what trying a contextual rule is undone with.
    log: Vec<(u16, u32, [u64; 2])>,
}

impl GlyphPaths {
    /// Sizes are tracked up to one over the cap.
    const LIMIT: u64 = MAX_PLAN_GROWTH + 1;

    fn new() -> Self {
        Self {
            sizes: vec![1; GLYPH_IDS],
            weights: vec![[0; 2]; GLYPH_IDS],
            ranges: [RangeSums::new(), RangeSums::new()],
            ranged: false,
            pending: Vec::new(),
            grown: false,
            weighted: false,
            log: Vec::new(),
        }
    }

    /// Start at the end of a plan: every glyph stays one glyph and has
    /// the work `after` in front of it.
    fn reset(&mut self, after: Option<&[[u64; 2]]>) {
        self.sizes.fill(1);
        match after {
            Some(after) => self.weights.copy_from_slice(after),
            None => self.weights.fill([0; 2]),
        }
        // (Also after `RangeSums::drain`, which leaves the last node.)
        if self.ranged {
            for sums in &mut self.ranges {
                sums.tree.fill(0);
            }
        }
        self.ranged = false;
        self.pending.clear();
        self.log.clear();
        self.grown = false;
        self.weighted = after.is_some();
    }

    fn of(&self, glyph: u16) -> PathValue {
        let mut weight = self.weights[usize::from(glyph)];
        if self.ranged {
            weight[0] = weight[0].saturating_add(self.ranges[0].at(glyph));
            weight[1] = weight[1].saturating_add(self.ranges[1].at(glyph));
        }
        PathValue {
            size: u64::from(self.sizes[usize::from(glyph)]),
            weight,
        }
    }

    /// The lookup being applied makes `glyph` into something of this
    /// size and with this work in front of it.
    fn raise(&mut self, glyph: u16, value: PathValue) {
        let now = self.of(glyph);
        if value.size > now.size
            || value.weight[0] > now.weight[0]
            || value.weight[1] > now.weight[1]
        {
            self.pending.push((glyph, value));
        }
    }

    /// The lookup being applied is done.
    fn commit(&mut self) {
        for (glyph, value) in std::mem::take(&mut self.pending) {
            let now = self.of(glyph);
            let size = value.size.max(now.size).min(Self::LIMIT);
            let weight = [0, 1].map(|i| {
                value.weight[i]
                    .max(now.weight[i])
                    .min(WEIGHT_LIMIT.max(now.weight[i]))
            });
            if size == now.size && weight == now.weight {
                continue;
            }
            let slot = usize::from(glyph);
            self.log.push((glyph, self.sizes[slot], self.weights[slot]));
            self.sizes[slot] = u32::try_from(size).unwrap_or(u32::MAX);
            // Only the per-id part is written; the range part stays.
            for ((part, new), old) in self.weights[slot].iter_mut().zip(weight).zip(now.weight) {
                *part += new - old;
            }
            self.grown |= size > 1;
            self.weighted |= weight != [0; 2];
        }
    }

    /// A lookup applied on its own — not by a contextual rule — is done
    /// with the buffer: before it, a glyph in the primary coverage of one
    /// of its heavy subtables has that subtable's work in front of it as
    /// well.
    fn add_weight(&mut self, first: u16, last: u16, weight: [u64; 2]) {
        if first > last {
            return;
        }
        let weight = weight.map(|weight| weight.min(WEIGHT_LIMIT));
        if first == last {
            let slot = &mut self.weights[usize::from(first)];
            slot[0] = slot[0].saturating_add(weight[0]);
            slot[1] = slot[1].saturating_add(weight[1]);
        } else {
            self.ranges[0].add(first, last, weight[0]);
            self.ranges[1].add(first, last, weight[1]);
            self.ranged = true;
        }
        self.weighted = true;
    }

    /// What substitution subtable `data` can make of each glyph.
    #[allow(
        clippy::too_many_lines,
        reason = "one arm per substitution format, each a few lines"
    )]
    fn constrain(
        &mut self,
        data: &[u8],
        kind: Kind,
        walk: &mut PlanWalk,
    ) -> Result<(), PlanRefusal> {
        // While every glyph still counts for one and has no work in
        // front of it, only a Multiple substitution changes that.
        if !self.grown && !self.weighted && kind != Kind::Multiple {
            return Ok(());
        }
        let format = be_u16(data, 0);
        let Some(coverage) = be_u16(data, 2).and_then(|offset| tail(data, usize::from(offset)))
        else {
            return Ok(());
        };
        match (kind, format) {
            // Single format 1: every covered glyph plus a delta.
            (Kind::Simple, Some(1)) => {
                let delta = be_u16(data, 4).unwrap_or(0);
                covered(coverage, walk, |glyph, _, _| {
                    self.raise(glyph, self.of(glyph.wrapping_add(delta)));
                    Ok(())
                })
            }
            // Single format 2 and ReverseChainSingle: a substitute per
            // coverage index (the latter after its backtrack and
            // lookahead coverage arrays).
            (Kind::Simple, Some(2)) | (Kind::ReverseChain, Some(1)) => {
                let mut at = 4;
                if kind == Kind::ReverseChain {
                    at += 2 + usize::from(be_u16(data, at).unwrap_or(0)) * 2;
                    at += 2 + usize::from(be_u16(data, at).unwrap_or(0)) * 2;
                }
                let count = usize::from(be_u16(data, at).unwrap_or(0));
                covered(coverage, walk, |glyph, index, _| {
                    if index < count
                        && let Some(substitute) = be_u16(data, at + 2 + index * 2)
                    {
                        self.raise(glyph, self.of(substitute));
                    }
                    Ok(())
                })
            }
            // Multiple: the glyph becomes a sequence — as many glyphs and
            // as much work as its members together. Alternate: one of a
            // set. Both: count u16, then an offset per coverage index to
            // { glyphCount u16, glyph ids }.
            (Kind::Multiple | Kind::Alternate, Some(1)) => {
                let count = usize::from(be_u16(data, 4).unwrap_or(0));
                covered(coverage, walk, |glyph, index, walk| {
                    if index >= count {
                        return Ok(());
                    }
                    let Some(list) = at_offset16(data, 6 + index * 2) else {
                        return Ok(());
                    };
                    let glyphs = usize::from(be_u16(list, 0).unwrap_or(0));
                    let mut value = PathValue {
                        size: 0,
                        weight: [0; 2],
                    };
                    for i in 0..glyphs {
                        walk.grow(1)?;
                        let Some(member) = be_u16(list, 2 + i * 2) else {
                            break;
                        };
                        let member = self.of(member);
                        if kind == Kind::Multiple {
                            value.size = (value.size + member.size).min(Self::LIMIT);
                            value.weight[0] = value.weight[0].saturating_add(member.weight[0]);
                            value.weight[1] = value.weight[1].saturating_add(member.weight[1]);
                        } else {
                            value.size = value.size.max(member.size);
                            value.weight[0] = value.weight[0].max(member.weight[0]);
                            value.weight[1] = value.weight[1].max(member.weight[1]);
                        }
                    }
                    self.raise(glyph, value);
                    Ok(())
                })
            }
            // Ligature: the first component and the others become the
            // ligature glyph — which may count for no more glyphs than
            // they do together, and whose work the first component is
            // charged (the others end here).
            (Kind::Ligature, Some(1)) => {
                let count = usize::from(be_u16(data, 4).unwrap_or(0));
                covered(coverage, walk, |glyph, index, walk| {
                    if index >= count {
                        return Ok(());
                    }
                    let Some(set) = at_offset16(data, 6 + index * 2) else {
                        return Ok(());
                    };
                    for i in 0..usize::from(be_u16(set, 0).unwrap_or(0)) {
                        walk.grow(1)?;
                        // ligatureGlyph u16, componentCount u16, the
                        // components after the first.
                        let Some(ligature) = at_offset16(set, 2 + i * 2) else {
                            continue;
                        };
                        let Some(result) = be_u16(ligature, 0) else {
                            continue;
                        };
                        let result = self.of(result);
                        let now = self.of(glyph);
                        let size = if result.size > now.size {
                            let components = usize::from(be_u16(ligature, 2).unwrap_or(0));
                            let mut others = 0u64;
                            for j in 1..components {
                                walk.grow(1)?;
                                let Some(component) = be_u16(ligature, 2 + j * 2) else {
                                    break;
                                };
                                others = (others + self.of(component).size).min(Self::LIMIT);
                            }
                            result.size.saturating_sub(others)
                        } else {
                            now.size
                        };
                        self.raise(
                            glyph,
                            PathValue {
                                size,
                                weight: result.weight,
                            },
                        );
                    }
                    Ok(())
                })
            }
            _ => Ok(()),
        }
    }
}

/// The (stage, lookup) passes of one order of one language system, and
/// the heavy lookups of its features without a stage.
type PassSet = (Vec<(u8, u16)>, Vec<u16>);

/// The state [`TableModel::paths`] keeps across the language systems of
/// one plan.
struct PathAnalysis<'a> {
    /// Per glyph id, the heavy work that follows the table's lookups
    /// (the `GPOS` weights of the id).
    after: Option<&'a [[u64; 2]]>,
    /// The largest of `after`.
    after_most: [u64; 2],
    /// Allocated on first use.
    state: Option<GlyphPaths>,
    /// The (stage, lookup) passes, and the lookups of features without
    /// a stage, already analysed: language systems that select the same
    /// lookups give the same result.
    seen: std::collections::HashSet<PassSet>,
}

/// Steps charged for starting one path analysis and reading its result
/// (two passes over the glyph id space).
const PATH_ANALYSIS_WORK: u64 = 4096;

impl TableModel {
    /// What one application of lookup `lookup` — a pass over the buffer,
    /// or one application at one position by a contextual rule — makes
    /// of each glyph, given in `paths` what the glyphs count for
    /// afterwards.
    ///
    /// A substitution lookup replaces a glyph once and does not look at
    /// the result again. A contextual lookup applies the lookups of one
    /// of its rules, one after the other, each at one position of what
    /// the rule matched, and moves on past the match: every rule is
    /// tried from the same values (its lookups gone through backwards,
    /// each as if it hit the same glyph), and a glyph ends up with the
    /// most any rule makes of it. That is an over-approximation: a rule
    /// is taken to apply to any glyph its lookups cover, whatever the
    /// rule's own input sequence, coverage or sequence indices say.
    fn apply(
        &self,
        table: &[u8],
        lookup: u16,
        paths: &mut GlyphPaths,
        walk: &mut PlanWalk,
    ) -> Result<(), PlanRefusal> {
        walk.grow(1)?;
        let first = self
            .substitutions
            .partition_point(|&(other, _, _)| other < lookup);
        for &(_, kind, offset) in self.substitutions[first..]
            .iter()
            .take_while(|&&(other, _, _)| other == lookup)
        {
            walk.grow(1)?;
            if let Some(data) = tail(table, offset) {
                paths.constrain(data, kind, walk)?;
            }
        }
        paths.commit();

        // The rules kept are those whose lookups replace glyphs — any
        // substitution, since even one that grows nothing hands the
        // glyph on under another id, to whatever the plan does with
        // that id later.
        let first = self.rules.partition_point(|(parent, _)| *parent < lookup);
        let mut outcomes: Vec<(u16, PathValue)> = Vec::new();
        for (_, applied) in self.rules[first..]
            .iter()
            .take_while(|(parent, _)| *parent == lookup)
        {
            walk.grow(1)?;
            if !paths.grown && !paths.weighted {
                // Nothing to hand on yet: only a Multiple substitution
                // among the rule's lookups changes anything.
                let expands = |lookup: &u16| {
                    self.lookups
                        .get(usize::from(*lookup))
                        .is_some_and(|model| model.expands)
                };
                if !applied.iter().any(expands) {
                    continue;
                }
            }
            let mark = paths.log.len();
            for &child in applied.iter().rev() {
                self.apply(table, child, paths, walk)?;
            }
            // Note what the rule made of each glyph, and take it back.
            for at in (mark..paths.log.len()).rev() {
                walk.grow(1)?;
                let (glyph, size, weight) = paths.log[at];
                outcomes.push((glyph, paths.of(glyph)));
                paths.sizes[usize::from(glyph)] = size;
                paths.weights[usize::from(glyph)] = weight;
            }
            paths.log.truncate(mark);
        }
        for (glyph, value) in outcomes {
            paths.raise(glyph, value);
        }
        paths.commit();
        Ok(())
    }

    /// Before lookup `lookup` runs over the buffer, a glyph in the
    /// primary coverage of one of its heavy subtables has that
    /// subtable's work in front of it (the lookups its rules apply
    /// included: `Walk::lookup_records` adds them to the subtable).
    fn add_heavy(
        &self,
        table: &[u8],
        lookup: u16,
        paths: &mut GlyphPaths,
        walk: &mut PlanWalk,
    ) -> Result<(), PlanRefusal> {
        let first = self.heavy.partition_point(|heavy| heavy.lookup < lookup);
        for heavy in self.heavy[first..]
            .iter()
            .take_while(|heavy| heavy.lookup == lookup)
        {
            walk.grow(1)?;
            let Some(coverage) = tail(table, heavy.coverage) else {
                continue;
            };
            let weight = [heavy.lin, heavy.span];
            let count = usize::from(be_u16(coverage, 2).unwrap_or(0));
            let ranges = be_u16(coverage, 0) == Some(2);
            for i in 0..count {
                walk.grow(1)?;
                if ranges {
                    if let (Some(first), Some(last)) =
                        (be_u16(coverage, 4 + i * 6), be_u16(coverage, 4 + i * 6 + 2))
                    {
                        paths.add_weight(first, last, weight);
                    }
                } else if let Some(glyph) = be_u16(coverage, 4 + i * 2) {
                    paths.add_weight(glyph, glyph, weight);
                }
            }
        }
        Ok(())
    }

    /// What the glyphs of a text can become, and what they can cost,
    /// under the substitution features of a plan.
    ///
    /// A substitution hands a glyph on under another id — into the
    /// coverage of other lookups — so neither question can be answered
    /// per glyph id of the *text*: both are answered per id at every
    /// point of the plan, by going through the plan backwards.
    ///
    /// For each order in which a shaper may apply the features
    /// ([`StageOrder`]), the lookups are gone through backwards — last
    /// stage first, within a stage from the last lookup to the first —
    /// keeping for every glyph id ([`GlyphPaths`]):
    ///
    /// - the number of glyphs it will still become: 1 after the last
    ///   lookup; before a Multiple substitution, the sum over the
    ///   sequence it puts in the glyph's place; before a Single or
    ///   Alternate substitution, what the substitute becomes; before a
    ///   ligature, what the ligature becomes less what the other
    ///   components would have;
    /// - the heavy work still in front of it: after the last lookup,
    ///   what `GPOS` does at a glyph of that id (`after`); before a
    ///   substitution, the work in front of what it puts in the glyph's
    ///   place (summed over a Multiple sequence; a ligature's goes to
    ///   its first component), if that is more; before a lookup that
    ///   runs over the buffer, also the work of the lookup's heavy
    ///   subtables whose primary coverage has the id.
    ///
    /// What is left at the start is what a glyph that enters the plan
    /// with an id can grow to and cost in that order. Summed over the
    /// glyphs of a buffer the second bounds the heavy work of the whole
    /// plan on it; the model charges work per glyph a text *can become*
    /// ([`ShapeCost::glyph_work`]), so `cost` receives the largest
    /// quotient of the two over the ids (rounded up), and the sizes per
    /// glyph id and overall (just over [`MAX_PLAN_GROWTH`] when more),
    /// each the largest over the orders.
    ///
    /// Over-approximations, all on the safe side: every substitution is
    /// taken to succeed wherever its coverage allows, or not to, as
    /// costs more; a contextual rule applies to any glyph (see
    /// [`Self::apply`]); a glyph removed from the buffer keeps counting
    /// as one; the heavy lookups of features the shaper does not apply
    /// in an order are charged on top, as if no id changed among them
    /// ([`Self::heavy_weights`]); the two components of the work are
    /// maximised independently.
    #[allow(clippy::too_many_arguments, reason = "one plan, one analysis")]
    fn paths(
        &self,
        table: &[u8],
        features: &[PlanFeature],
        key: PlanKey,
        morx: bool,
        analysis: &mut PathAnalysis<'_>,
        walk: &mut PlanWalk,
        cost: &mut TableCost,
    ) -> Result<(), PlanRefusal> {
        for order in StageOrder::for_script(key.script, morx) {
            // (stage, lookup), each lookup once per stage; and the
            // lookups of features the order has no stage for.
            let mut passes: Vec<(u8, u16)> = Vec::new();
            let mut unstaged: Vec<u16> = Vec::new();
            for feature in features {
                let stage = order.stage(feature.tag);
                walk.grow(feature.lookups.len() as u64)?;
                // The required feature is applied in the stage of its
                // tag when the shaper asks for the tag, else in the
                // first; both are allowed for.
                let stages = [feature.required.then_some(0), stage];
                if stages == [None, None] {
                    unstaged.extend(&feature.lookups);
                }
                for stage in stages.into_iter().flatten() {
                    passes.extend(feature.lookups.iter().map(|&lookup| (stage, lookup)));
                }
            }
            passes.sort_unstable();
            passes.dedup();
            unstaged.sort_unstable();
            unstaged.dedup();
            unstaged.retain(|lookup| self.lookups[usize::from(*lookup)].heavy);
            if !analysis.seen.insert((passes.clone(), unstaged.clone())) {
                continue;
            }

            let mut extra = [0u64; 2];
            if !unstaged.is_empty() {
                let mut refs = vec![0u32; self.lookups.len()];
                for &lookup in &unstaged {
                    refs[usize::from(lookup)] = 1;
                }
                walk.grow(PATH_ANALYSIS_WORK)?;
                for weight in self.heavy_weights(table, &refs, walk)?.unwrap_or_default() {
                    extra = [extra[0].max(weight[0]), extra[1].max(weight[1])];
                }
            }

            let mut most = analysis.after_most;
            let concerned = |&(_, lookup): &(u8, u16)| {
                let model = &self.lookups[usize::from(lookup)];
                model.heavy || model.substitutes
            };
            if passes.iter().any(concerned) {
                walk.grow(PATH_ANALYSIS_WORK)?;
                let paths = analysis.state.get_or_insert_with(GlyphPaths::new);
                paths.reset(analysis.after);
                for &(_, lookup) in passes.iter().rev() {
                    self.apply(table, lookup, paths, walk)?;
                    paths.log.clear();
                    self.add_heavy(table, lookup, paths, walk)?;
                }
                let grown = paths.grown;
                let mut merged =
                    grown.then(|| cost.sizes.take().unwrap_or_else(|| vec![1; GLYPH_IDS]));
                let [lin, span] = &mut paths.ranges;
                let ranged = lin.drain().zip(span.drain());
                for (id, ((&size, weight), ranged)) in paths
                    .sizes
                    .iter()
                    .zip(&paths.weights)
                    .zip(ranged)
                    .enumerate()
                {
                    let size = u64::from(size);
                    // The work a glyph of this id brings, per glyph it
                    // is counted as.
                    most[0] = most[0].max(weight[0].saturating_add(ranged.0).div_ceil(size));
                    most[1] = most[1].max(weight[1].saturating_add(ranged.1).div_ceil(size));
                    if let Some(merged) = &mut merged {
                        cost.growth = cost.growth.max(size);
                        merged[id] = merged[id].max(u8::try_from(size).unwrap_or(u8::MAX));
                    }
                }
                if merged.is_some() {
                    cost.sizes = merged;
                }
            }
            cost.heavy_lin = cost.heavy_lin.max(most[0].saturating_add(extra[0]));
            cost.span = cost.span.max(most[1].saturating_add(extra[1]));
            if cost.growth > MAX_PLAN_GROWTH {
                break;
            }
        }
        Ok(())
    }
}

/// ISO 15924 tags of the scripts `rustybuzz` shapes with its Indic
/// shaper (`ot_shaper.rs`, `hb_ot_shape_complex_categorize`).
const INDIC_SCRIPTS: [&[u8; 4]; 9] = [
    b"Beng", b"Deva", b"Gujr", b"Guru", b"Knda", b"Mlym", b"Orya", b"Taml", b"Telu",
];

impl LayoutModel {
    /// The worst-case cost of shaping with the plan `rustybuzz` builds
    /// for `key` from the tables of `tables`.
    pub(crate) fn shape_cost(
        &self,
        tables: Option<&TableDirectory<'_>>,
        font: &LayoutBudget,
        key: PlanKey,
    ) -> (ShapeCost, Option<std::sync::Arc<[u8]>>) {
        if let Some(refusal) = font.refusal() {
            return (ShapeCost::refused(PlanRefusal::Font(refusal)), None);
        }
        let mut walk = PlanWalk {
            selection: 0,
            growth: 0,
        };
        let morx = tables.is_some_and(|tables| tables.table(b"morx").is_some());
        let layout_table = |tag: &[u8; 4]| {
            tables
                .and_then(|tables| tables.table(tag))
                .map(crate::typeface::shaper_layout_table)
        };
        let nothing = || TableCost {
            growth: 1,
            ..TableCost::default()
        };
        // `GPOS` first: what it does at each glyph id is where the paths
        // of the `GSUB` analysis end.
        let gpos = match (&self.gpos, layout_table(b"GPOS")) {
            (Some(model), Some(table)) => {
                match model.plan_cost(&table, key, morx, true, None, &mut walk) {
                    Ok(cost) => cost,
                    Err(refusal) => return (ShapeCost::refused(refusal), None),
                }
            }
            _ => nothing(),
        };
        let gsub = match (&self.gsub, layout_table(b"GSUB")) {
            (Some(model), Some(table)) => {
                match model.plan_cost(&table, key, morx, false, gpos.weights.as_deref(), &mut walk)
                {
                    Ok(cost) => cost,
                    Err(refusal) => return (ShapeCost::refused(refusal), None),
                }
            }
            // No substitutions: a glyph keeps its id up to `GPOS`.
            _ => TableCost {
                heavy_lin: gpos.heavy_lin,
                span: gpos.span,
                ..nothing()
            },
        };
        // The `GSUB` figures follow each glyph through its substitutions
        // into `GPOS`. A `morx` table substitutes too, by rules this
        // module does not follow: with one, a glyph may reach `GPOS`
        // under any id, whatever `GSUB` would have cost it before.
        let (heavy_lin, heavy_span) = if morx {
            (
                gsub.heavy_lin.saturating_add(gpos.heavy_lin),
                gsub.span.saturating_add(gpos.span),
            )
        } else {
            (gsub.heavy_lin, gsub.span)
        };
        let mut cost = ShapeCost {
            lin: SHAPER_WORK
                .saturating_add(gsub.light)
                .saturating_add(gpos.light)
                .saturating_add(heavy_lin)
                .saturating_add(self.aat.lin),
            span: SHAPER_SPANS
                .saturating_add(heavy_span)
                .saturating_add(self.aat.span),
            growth: gsub.growth,
            per_call: self.aat.per_call,
            attachments: gpos.attach,
            cursive: gpos.cursive || self.aat.cursive,
            state_machines: self.aat.state_machines,
            indic: key
                .script
                .is_some_and(|script| INDIC_SCRIPTS.contains(&&script)),
            refusal: None,
        };
        if cost.growth > MAX_PLAN_GROWTH {
            cost.refusal = Some(PlanRefusal::Growth);
        } else if cost.call_work() > MAX_SHAPE_CALL_WORK {
            cost.refusal = Some(PlanRefusal::CallWork);
        } else if !cost.affords(1, 1) {
            cost.refusal = Some(PlanRefusal::UnitWork);
        }
        (cost, gsub.sizes.map(std::sync::Arc::from))
    }
}
