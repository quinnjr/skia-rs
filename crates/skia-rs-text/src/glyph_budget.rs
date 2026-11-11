//! Pre-flight complexity budgets for untrusted font data.
//!
//! Two OpenType structures are directed graphs that `ttf-parser` expands
//! without memoisation, limiting only the *depth* of the walk:
//!
//! - `glyf` composite glyphs (depth limit 32), and
//! - `COLR` v1 paint graphs (depth limit 64).
//!
//! A few hundred bytes can therefore describe a glyph whose expansion
//! visits `fan_out ^ depth` nodes — a "glyph bomb" that hangs the process
//! and, because every visited leaf appends path points or colour layers,
//! exhausts memory. The walkers here compute, straight from the raw table
//! bytes and with memoisation, how much work the expansion of each glyph
//! would cost the parser. Glyphs over budget are reported so callers can
//! refuse to expand them.
//!
//! The walkers mirror `ttf-parser` 0.24 (`tables/glyf.rs`,
//! `tables/colr.rs`). Two rules keep them sound:
//!
//! - every loop iteration the parser performs for a glyph (component
//!   records, layer entries, clip-list records, gradient stops, variation
//!   regions) is charged to that glyph's cost, and wherever the parser
//!   might stop early the walker keeps counting (it over-counts);
//! - every loop iteration of the walk itself is charged to a font-wide
//!   work budget; when that runs out, every glyph not yet examined is
//!   reported over budget (the analysis fails closed), so the analysis
//!   cannot be made slow either.

use std::collections::{HashMap, HashSet};

/// Largest cost a single `glyf` outline may expand to: one unit for the
/// glyph itself, one per component record read and the cost of every
/// component glyph, recursively. Real fonts stay in the low tens.
pub const MAX_COMPOSITE_GLYPH_VISITS: u32 = 4096;

/// Largest number of steps the `glyf` analysis itself may spend on a font.
///
/// One step per glyph visit and per component record read. Once
/// exhausted, every glyph not yet examined is reported over budget. Real
/// fonts need one step per glyph plus one per component record (well
/// under a million).
pub const MAX_FONT_COMPOSITE_WORK: u64 = 1 << 24;

/// Largest number of paint nodes a single `COLR` v1 glyph may expand to.
/// Complex real colour glyphs use a few thousand.
///
/// Costs are tracked in finer work units ([`MAX_COLR_PAINT_WORK`]); one
/// paint node is 64 of them.
pub const MAX_COLR_PAINT_NODES: u32 = 1 << 16;

/// Work units charged for visiting one paint node (or emitting one
/// `COLR` v0 layer). Cheaper per-item loops the parser runs on behalf of
/// a paint — clip-list records, gradient stops, variation regions — cost
/// one unit per item.
const PAINT_NODE_COST: u32 = 64;

/// Largest cost, in work units, a single `COLR` glyph may expand to:
/// [`MAX_COLR_PAINT_NODES`] plain paint nodes, fewer when the nodes drag
/// clip-list scans, long gradients or variation deltas along.
pub const MAX_COLR_PAINT_WORK: u32 = MAX_COLR_PAINT_NODES * PAINT_NODE_COST;

/// Largest number of loop iterations the `COLR` analysis itself may run
/// for one font. Once exhausted, every glyph not yet examined is reported
/// over budget.
pub const MAX_FONT_COLR_WORK: u64 = 1 << 24;

/// `ttf-parser`'s composite nesting limit (`glyf::MAX_COMPONENTS`).
const MAX_COMPOSITE_DEPTH: u8 = 32;
/// `ttf-parser`'s paint recursion-stack size.
const MAX_COLR_DEPTH: u8 = 64;
/// `ttf-parser` keeps at most this many variation coordinates.
const MAX_VAR_COORDS: u16 = 64;

/// Cost of an expansion that is over budget (or cyclic / too deep).
const OVER: u32 = u32::MAX;
/// Memo marker: the node is on the current walk path.
const IN_PROGRESS: u32 = u32::MAX - 1;
/// Memo marker for the dense `glyf` table: not computed yet.
const UNKNOWN: u32 = 0;

fn be_u16(data: &[u8], at: usize) -> Option<u16> {
    let b = data.get(at..at.checked_add(2)?)?;
    Some(u16::from_be_bytes([b[0], b[1]]))
}

fn be_u24(data: &[u8], at: usize) -> Option<usize> {
    let b = data.get(at..at.checked_add(3)?)?;
    usize::try_from(u32::from_be_bytes([0, b[0], b[1], b[2]])).ok()
}

fn be_u32(data: &[u8], at: usize) -> Option<usize> {
    let b = data.get(at..at.checked_add(4)?)?;
    usize::try_from(u32::from_be_bytes([b[0], b[1], b[2], b[3]])).ok()
}

/// `base + delta`, saturating: an unrepresentable offset becomes
/// `usize::MAX`, which every reader above rejects.
const fn off(base: usize, delta: usize) -> usize {
    base.saturating_add(delta)
}

/// Add a child's cost to a running total, collapsing to [`OVER`] as soon
/// as `limit` is exceeded.
const fn add_cost(total: u32, child: u32, limit: u32) -> u32 {
    let sum = total.saturating_add(child);
    if sum > limit { OVER } else { sum }
}

// =============================================================================
// glyf composites
// =============================================================================

/// The set of `glyf` glyphs whose composite expansion is over budget.
#[derive(Debug, Clone)]
pub struct GlyfBudget {
    over: HashSet<u16>,
    /// Glyph ids at or above this were not examined (the font-wide work
    /// budget ran out) and count as over. `u32::MAX` when every glyph was
    /// examined.
    examined: u32,
}

impl Default for GlyfBudget {
    fn default() -> Self {
        Self {
            over: HashSet::new(),
            examined: u32::MAX,
        }
    }
}

impl GlyfBudget {
    /// Walk every glyph of a `glyf`/`loca` table pair.
    ///
    /// `long_loca` is `head.indexToLocFormat != 0`. A glyph is over budget
    /// when its expansion costs more than [`MAX_COMPOSITE_GLYPH_VISITS`]
    /// (glyph visits plus component records read), contains a cycle, or
    /// nests deeper than `ttf-parser` supports (such glyphs never produce
    /// an outline anyway). The walk never copies glyph data and spends at
    /// most [`MAX_FONT_COMPOSITE_WORK`] steps on one font; glyphs it did
    /// not get to are over budget.
    #[must_use]
    pub fn compute(glyf: &[u8], loca: &[u8], long_loca: bool, num_glyphs: u16) -> Self {
        let mut walker = GlyfWalker {
            glyf,
            loca,
            long_loca,
            costs: vec![UNKNOWN; usize::from(num_glyphs)],
            work: 0,
            depth_cut: false,
        };
        let mut over = HashSet::new();
        let mut examined = u32::MAX;
        for glyph in 0..num_glyphs {
            if walker.exhausted() {
                examined = u32::from(glyph);
                break;
            }
            if walker.cost(glyph, 0) == OVER {
                over.insert(glyph);
            }
        }
        Self { over, examined }
    }

    /// Whether `glyph`'s outline can be expanded within the budget.
    #[must_use]
    pub fn is_bounded(&self, glyph: u16) -> bool {
        u32::from(glyph) < self.examined && !self.over.contains(&glyph)
    }

    /// Whether any glyph of the font is over budget.
    #[must_use]
    pub fn any_over(&self) -> bool {
        !self.over.is_empty() || self.examined != u32::MAX
    }
}

struct GlyfWalker<'a> {
    glyf: &'a [u8],
    loca: &'a [u8],
    long_loca: bool,
    /// Memoised cost per glyph id ([`UNKNOWN`] until computed).
    costs: Vec<u32>,
    /// Steps spent on this font so far.
    work: u64,
    /// Set when a walk ran into the nesting limit: the resulting verdict
    /// depends on the path taken and must not be memoised.
    depth_cut: bool,
}

impl<'a> GlyfWalker<'a> {
    const fn exhausted(&self) -> bool {
        self.work > MAX_FONT_COMPOSITE_WORK
    }

    /// `loca::Table::glyph_range` + the `glyf` slice, without copying.
    fn glyph_data(&self, glyph: u16) -> Option<&'a [u8]> {
        let i = usize::from(glyph);
        let (start, end) = if self.long_loca {
            (be_u32(self.loca, i * 4)?, be_u32(self.loca, i * 4 + 4)?)
        } else {
            (
                usize::from(be_u16(self.loca, i * 2)?) * 2,
                usize::from(be_u16(self.loca, i * 2 + 2)?) * 2,
            )
        };
        if start >= end {
            return None;
        }
        self.glyf.get(start..end)
    }

    /// Cost of expanding `glyph`, or [`OVER`].
    fn cost(&mut self, glyph: u16, depth: u8) -> u32 {
        self.work += 1;
        let idx = usize::from(glyph);
        let Some(&known) = self.costs.get(idx) else {
            // Not a glyph of this font: the parser skips the component.
            return 0;
        };
        if known == IN_PROGRESS {
            return OVER;
        }
        if known != UNKNOWN {
            return known;
        }
        if depth >= MAX_COMPOSITE_DEPTH || self.exhausted() {
            // Not memoised: the verdict depends on how the glyph was
            // reached (or on the analysis budget), not on the glyph.
            self.depth_cut = true;
            return OVER;
        }

        let cut_before = std::mem::replace(&mut self.depth_cut, false);
        let cost = self.walk_components(glyph, idx, depth);
        let cut_here = self.depth_cut;
        self.depth_cut |= cut_before;
        // A refusal caused by the nesting limit below this glyph says
        // nothing about the glyph when it is reached at a smaller depth.
        self.costs[idx] = if cost == OVER && cut_here {
            UNKNOWN
        } else {
            cost
        };
        cost
    }

    /// Mirror of `glyf::CompositeGlyphIter` + `glyf::outline_impl`.
    fn walk_components(&mut self, glyph: u16, idx: usize, depth: u8) -> u32 {
        const ARG_1_AND_2_ARE_WORDS: u16 = 0x0001;
        const ARGS_ARE_XY_VALUES: u16 = 0x0002;
        const WE_HAVE_A_SCALE: u16 = 0x0008;
        const MORE_COMPONENTS: u16 = 0x0020;
        const WE_HAVE_AN_X_AND_Y_SCALE: u16 = 0x0040;
        const WE_HAVE_A_TWO_BY_TWO: u16 = 0x0080;

        let Some(data) = self.glyph_data(glyph) else {
            return 1;
        };
        // numberOfContours is an i16: the sign bit marks a composite.
        let is_composite = be_u16(data, 0).is_some_and(|n| n & 0x8000 != 0);
        if !is_composite {
            return 1;
        }

        self.costs[idx] = IN_PROGRESS;
        let mut total = 1u32;
        let mut at = 10usize;
        while let (Some(flags), Some(child)) = (be_u16(data, at), be_u16(data, off(at, 2))) {
            // The parser reads the two arguments only when they are x/y
            // offsets (it does not support point matching), so a record
            // without ARGS_ARE_XY_VALUES has no argument bytes at all.
            let mut len = 4usize;
            if flags & ARGS_ARE_XY_VALUES != 0 {
                len += if flags & ARG_1_AND_2_ARE_WORDS == 0 {
                    2
                } else {
                    4
                };
            }
            if flags & WE_HAVE_A_TWO_BY_TWO != 0 {
                len += 8;
            } else if flags & WE_HAVE_AN_X_AND_Y_SCALE != 0 {
                len += 4;
            } else if flags & WE_HAVE_A_SCALE != 0 {
                len += 2;
            }
            self.work += 1;
            if off(at, len) > data.len() {
                // Truncated record: the parser's iterator ends here.
                break;
            }
            // One unit for reading the record — charged even when the
            // child is not a glyph of the font, so a long run of skipped
            // components cannot hide from the budget.
            total = add_cost(total, 1, MAX_COMPOSITE_GLYPH_VISITS);
            if total != OVER {
                total = add_cost(
                    total,
                    self.cost(child, depth + 1),
                    MAX_COMPOSITE_GLYPH_VISITS,
                );
            }
            if total == OVER || flags & MORE_COMPONENTS == 0 {
                break;
            }
            at = off(at, len);
        }
        if self.exhausted() {
            return OVER;
        }
        total
    }
}

// =============================================================================
// COLR v1 paint graphs
// =============================================================================

/// The set of `COLR` base glyphs whose paint graph is over budget.
#[derive(Debug, Clone, Default)]
pub struct ColrBudget {
    over: HashSet<u16>,
    /// The base-glyph lists could not be indexed within the analysis
    /// budget: nothing is trusted.
    refuse_all: bool,
}

impl ColrBudget {
    /// Walk the paint graph of every `COLR` v1 base glyph, assuming the
    /// face has the maximum number of variation axes the parser tracks.
    ///
    /// See [`Self::compute_for_axes`].
    #[must_use]
    pub fn compute(colr: &[u8]) -> Self {
        Self::compute_for_axes(colr, MAX_VAR_COORDS)
    }

    /// Walk the paint graph of every `COLR` v1 base glyph of a face with
    /// `axis_count` variation axes (`fvar`; 0 for a static font).
    ///
    /// A glyph is over budget when painting it costs more than
    /// [`MAX_COLR_PAINT_WORK`] work units, its graph contains a cycle, or
    /// it nests deeper than `ttf-parser` supports. The cost counts every
    /// paint node, every `PaintColrLayers` entry, the clip-list scan the
    /// parser runs for the glyph and for every `PaintColrGlyph` it
    /// follows, every gradient stop and — for a variable font — the
    /// variation regions evaluated per variable paint. `COLR` v0 glyphs
    /// are flat layer lists and are always within budget on their own.
    ///
    /// The walk spends at most [`MAX_FONT_COLR_WORK`] steps on one font;
    /// glyphs it did not get to are over budget.
    #[must_use]
    pub fn compute_for_axes(colr: &[u8], axis_count: u16) -> Self {
        if be_u16(colr, 0) != Some(1) {
            return Self::default();
        }

        let mut walker = ColrWalker {
            data: colr,
            v0_layer_counts: HashMap::new(),
            v1_paints: HashMap::new(),
            layer_list: be_u32(colr, 18).filter(|&off| off != 0),
            clip_records: 0,
            delta_cost: 0,
            memo: HashMap::new(),
            work: 0,
            depth_cut: false,
        };
        walker.index_base_glyphs();
        walker.measure_clip_list();
        walker.measure_variations(axis_count.min(MAX_VAR_COORDS));
        if walker.exhausted() {
            return Self {
                over: HashSet::new(),
                refuse_all: true,
            };
        }

        // Sorted so that, should the budget run out, the set of refused
        // glyphs does not depend on hash order.
        let mut glyphs: Vec<u16> = walker.v1_paints.keys().copied().collect();
        glyphs.sort_unstable();
        let mut over = HashSet::new();
        for glyph in glyphs {
            if walker.exhausted() || walker.top_level_cost(glyph) == OVER {
                over.insert(glyph);
            }
        }
        Self {
            over,
            refuse_all: false,
        }
    }

    /// Whether `glyph`'s paint graph can be walked within the budget.
    #[must_use]
    pub fn is_bounded(&self, glyph: u16) -> bool {
        !self.refuse_all && !self.over.contains(&glyph)
    }
}

struct ColrWalker<'a> {
    data: &'a [u8],
    /// v0 base glyph id -> number of layers (the largest, if a malformed
    /// table lists an id more than once: the parser's binary search may
    /// land on any of the duplicates).
    v0_layer_counts: HashMap<u16, u32>,
    /// v1 base glyph id -> absolute offsets of its root paint tables (a
    /// malformed table may list an id more than once; all are checked).
    v1_paints: HashMap<u16, Vec<usize>>,
    /// Absolute offset of the `LayerList`, if present.
    layer_list: Option<usize>,
    /// Number of `ClipList` records: `ClipList::find` scans them linearly
    /// for the painted glyph and for every `PaintColrGlyph` it follows.
    clip_records: u32,
    /// Worst-case cost of reading one variation delta
    /// (`ItemVariationStore::parse_delta`): region indices of the largest
    /// `ItemVariationData` times the face's axis count. Zero when the
    /// parser reads no deltas (no store, no index map, or no axes).
    delta_cost: u32,
    /// Memoised cost per absolute paint offset.
    memo: HashMap<usize, u32>,
    /// Steps spent on this font so far.
    work: u64,
    /// Set when a walk ran into the nesting limit: the resulting verdict
    /// depends on the path taken and must not be memoised.
    depth_cut: bool,
}

impl ColrWalker<'_> {
    const fn exhausted(&self) -> bool {
        self.work > MAX_FONT_COLR_WORK
    }

    fn index_base_glyphs(&mut self) {
        // v0 BaseGlyphRecords: glyphID u16, firstLayerIndex u16, numLayers u16.
        if let (Some(count), Some(offset)) = (be_u16(self.data, 2), be_u32(self.data, 4)) {
            for i in 0..usize::from(count) {
                self.work += 1;
                let at = off(offset, i * 6);
                let (Some(glyph), Some(layers)) =
                    (be_u16(self.data, at), be_u16(self.data, off(at, 4)))
                else {
                    break;
                };
                let entry = self.v0_layer_counts.entry(glyph).or_insert(0);
                *entry = (*entry).max(u32::from(layers));
            }
        }

        // v1 BaseGlyphList: count u32, then { glyphID u16, paintOffset u32 }.
        let Some(list) = be_u32(self.data, 14).filter(|&off| off != 0) else {
            return;
        };
        let Some(count) = be_u32(self.data, list) else {
            return;
        };
        for i in 0..count {
            self.work += 1;
            if self.exhausted() {
                return;
            }
            let at = off(off(list, 4), i.saturating_mul(6));
            let (Some(glyph), Some(paint)) = (be_u16(self.data, at), be_u32(self.data, off(at, 2)))
            else {
                break;
            };
            self.v1_paints
                .entry(glyph)
                .or_default()
                .push(off(list, paint));
        }
    }

    /// Read the `ClipList` record count (header offset 22: format u8,
    /// numClips u32, then 7-byte records).
    fn measure_clip_list(&mut self) {
        let Some(list) = be_u32(self.data, 22).filter(|&off| off != 0) else {
            return;
        };
        let count = be_u32(self.data, off(list, 1)).unwrap_or(0);
        self.clip_records = u32::try_from(count).unwrap_or(u32::MAX);
    }

    /// Work out what one variation delta can cost for a face with
    /// `axis_count` axes (header offsets 26: `VarIndexMap`, 30:
    /// `ItemVariationStore`).
    fn measure_variations(&mut self, axis_count: u16) {
        let has_map = be_u32(self.data, 26).is_some_and(|off| off != 0);
        let Some(store) = be_u32(self.data, 30).filter(|&off| off != 0) else {
            return;
        };
        if !has_map || axis_count == 0 {
            return;
        }
        // ItemVariationStore: format u16, regionListOffset u32, count u16,
        // offsets u32[count]. ItemVariationData: itemCount u16,
        // wordDeltaCount u16, regionIndexCount u16.
        let count = be_u16(self.data, off(store, 6)).unwrap_or(0);
        let mut regions = 0u32;
        for i in 0..usize::from(count) {
            self.work += 1;
            let Some(sub) = be_u32(self.data, off(store, 8 + i * 4)) else {
                break;
            };
            let n = be_u16(self.data, off(off(store, sub), 4)).unwrap_or(0);
            regions = regions.max(u32::from(n));
        }
        self.delta_cost = regions.saturating_mul(u32::from(axis_count));
    }

    /// Cost of `n` variation deltas.
    const fn deltas(&self, n: u32) -> u32 {
        self.delta_cost.saturating_mul(n)
    }

    /// Cost of what `colr::Table::paint_v1` does before walking the root
    /// paint: a linear `ClipList` scan and, for a variable clip box, four
    /// deltas.
    const fn clip_lookup_cost(&self) -> u32 {
        self.clip_records.saturating_add(self.deltas(4))
    }

    /// Cost of painting base glyph `glyph` from the outside
    /// (`colr::Table::paint`).
    fn top_level_cost(&mut self, glyph: u16) -> u32 {
        self.glyph_cost(glyph, 0)
    }

    /// Cost of `colr::Table::paint_impl` for base glyph `glyph`.
    fn glyph_cost(&mut self, glyph: u16, depth: u8) -> u32 {
        self.work += 1;
        if let Some(paints) = self.v1_paints.get(&glyph).cloned() {
            let mut worst = 0u32;
            for paint in paints {
                self.work += 1;
                worst = worst.max(self.paint_cost(paint, depth));
                if worst == OVER {
                    return OVER;
                }
            }
            return add_cost(worst, self.clip_lookup_cost(), MAX_COLR_PAINT_WORK);
        }
        // v0: one outline + paint callback per layer.
        let layers = self.v0_layer_counts.get(&glyph).copied().unwrap_or(0);
        add_cost(
            0,
            layers.saturating_mul(PAINT_NODE_COST),
            MAX_COLR_PAINT_WORK,
        )
    }

    /// Number of colour stops of the `ColorLine` referenced by the
    /// `Offset24` at `offset + 1` (extend u8, numStops u16, ...).
    fn stop_count(&self, offset: usize) -> u32 {
        self.child_at(offset, 1)
            .and_then(|line| be_u16(self.data, off(line, 1)))
            .map_or(0, u32::from)
    }

    /// Cost of the paint graph rooted at absolute `offset`
    /// (`colr::Table::parse_paint`).
    fn paint_cost(&mut self, offset: usize, depth: u8) -> u32 {
        self.work += 1;
        if let Some(&known) = self.memo.get(&offset) {
            return if known == IN_PROGRESS { OVER } else { known };
        }
        if depth >= MAX_COLR_DEPTH || self.exhausted() {
            // Not memoised: depends on the path / the analysis budget.
            self.depth_cut = true;
            return OVER;
        }
        let Some(&format) = self.data.get(offset) else {
            return PAINT_NODE_COST;
        };

        let cut_before = std::mem::replace(&mut self.depth_cut, false);
        self.memo.insert(offset, IN_PROGRESS);
        let limit = MAX_COLR_PAINT_WORK;
        let mut total = PAINT_NODE_COST;
        // Odd formats from PaintVarSolid (3) on are the variable twins of
        // the even ones; none reads more than six deltas.
        if (3..=31).contains(&format) && format % 2 == 1 && format != 11 {
            total = add_cost(total, self.deltas(6), limit);
        }
        match format {
            // PaintColrLayers: numLayers u8, firstLayerIndex u32.
            1 => {
                let count = self.data.get(off(offset, 1)).copied().unwrap_or(0);
                let first = be_u32(self.data, off(offset, 2)).unwrap_or(usize::MAX);
                for i in 0..usize::from(count) {
                    self.work += 1;
                    let Some(child) = self.layer_paint(first, i) else {
                        break;
                    };
                    total = add_cost(total, 1, limit);
                    if total != OVER {
                        total = add_cost(total, self.paint_cost(child, depth + 1), limit);
                    }
                    if total == OVER {
                        break;
                    }
                }
            }
            // Gradients: the consumer walks every colour stop; a variable
            // colour line reads two deltas per stop.
            4 | 6 | 8 => {
                total = add_cost(total, self.stop_count(offset), limit);
            }
            5 | 7 | 9 => {
                let per_stop = self.deltas(2).saturating_add(1);
                total = add_cost(
                    total,
                    self.stop_count(offset).saturating_mul(per_stop),
                    limit,
                );
            }
            // PaintGlyph and every transform wrapper: one child at +1.
            10 | 12..=31 => {
                if let Some(child) = self.child_at(offset, 1) {
                    total = add_cost(total, self.paint_cost(child, depth + 1), limit);
                }
            }
            // PaintColrGlyph: glyphID u16. `glyph_cost` includes the
            // clip-list scan the parser repeats for the target glyph.
            11 => {
                if let Some(glyph) = be_u16(self.data, off(offset, 1)) {
                    total = add_cost(total, self.glyph_cost(glyph, depth + 1), limit);
                }
            }
            // PaintComposite: source at +1, backdrop at +5.
            32 => {
                for field in [1usize, 5] {
                    if let Some(child) = self.child_at(offset, field) {
                        total = add_cost(total, self.paint_cost(child, depth + 1), limit);
                    }
                    if total == OVER {
                        break;
                    }
                }
            }
            // Solid fills and unknown formats are leaves.
            _ => {}
        }
        let cut_here = self.depth_cut;
        self.depth_cut |= cut_before;
        if self.exhausted() || (total == OVER && cut_here) {
            // A refusal caused by the analysis budget or by the nesting
            // limit below this paint says nothing about the paint when it
            // is reached at a smaller depth: leave no verdict behind.
            self.memo.remove(&offset);
            return OVER;
        }
        self.memo.insert(offset, total);
        total
    }

    /// Absolute offset of the child paint referenced by the `Offset24` at
    /// `offset + field`.
    fn child_at(&self, offset: usize, field: usize) -> Option<usize> {
        offset.checked_add(be_u24(self.data, off(offset, field))?)
    }

    /// Absolute offset of layer `first + i` of the `LayerList`.
    fn layer_paint(&self, first: usize, i: usize) -> Option<usize> {
        let list = self.layer_list?;
        let index = first.checked_add(i)?;
        let count = be_u32(self.data, list)?;
        if index >= count {
            return None;
        }
        let entry = index.checked_mul(4)?.checked_add(list.checked_add(4)?)?;
        list.checked_add(be_u32(self.data, entry)?)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_fonts::{BOMB, COMPOSITE, TRIANGLE, colr_table, glyf_and_loca};

    #[test]
    fn glyf_budget_flags_only_the_exponential_levels() {
        let (glyf, loca, num_glyphs) = glyf_and_loca();
        let budget = GlyfBudget::compute(&glyf, &loca, true, num_glyphs);
        assert!(budget.is_bounded(0));
        assert!(budget.is_bounded(TRIANGLE));
        assert!(budget.is_bounded(COMPOSITE));
        // Bottom-up costs (1 + 16 records * (1 + child)): 33, 545, 8737
        // (> 4096), ...
        assert!(budget.is_bounded(BOMB + 30), "cost 33");
        assert!(budget.is_bounded(BOMB + 29), "cost 545");
        assert!(!budget.is_bounded(BOMB + 28), "cost 8737");
        assert!(!budget.is_bounded(BOMB), "16^31 visits");
        assert!(budget.any_over());
        // Glyph ids outside the font are not flagged.
        assert!(budget.is_bounded(u16::MAX));
    }

    #[test]
    fn glyf_budget_flags_cycles_and_tolerates_garbage() {
        // Glyph 0: composite naming itself. Glyph 1: empty.
        let mut glyf = Vec::new();
        glyf.extend_from_slice(&(-1i16).to_be_bytes());
        glyf.extend_from_slice(&[0; 8]);
        glyf.extend_from_slice(&[0x00, 0x02, 0x00, 0x00, 0, 0]);
        let mut loca = Vec::new();
        for offset in [0u32, 16, 16] {
            loca.extend_from_slice(&offset.to_be_bytes());
        }
        let budget = GlyfBudget::compute(&glyf, &loca, true, 2);
        assert!(!budget.is_bounded(0), "self-referential composite");
        assert!(budget.is_bounded(1));

        // Truncated / empty tables: nothing flagged, no panic.
        let budget = GlyfBudget::compute(&[], &[], false, 500);
        assert!(!budget.any_over());
        let budget = GlyfBudget::compute(&[0xFF; 7], &[0xFF; 9], true, 3);
        assert!(!budget.any_over());
    }

    #[test]
    fn colr_budget_flags_the_paint_bomb_only() {
        let budget = ColrBudget::compute(&colr_table());
        assert!(budget.is_bounded(COMPOSITE), "two-layer colour glyph");
        assert!(!budget.is_bounded(BOMB), "255^10 paints");
        assert!(budget.is_bounded(TRIANGLE), "not a colour glyph");

        // v0 and truncated tables are always within budget.
        assert!(ColrBudget::compute(&[0, 0, 0, 0]).is_bounded(BOMB));
        assert!(ColrBudget::compute(&[0, 1]).is_bounded(BOMB));
        assert!(ColrBudget::compute(&[]).is_bounded(BOMB));
    }

    #[test]
    fn colr_budget_flags_paint_cycles() {
        // One base glyph (id 7) whose root PaintGlyph names itself as its
        // child (Offset24 = 0).
        let mut t = Vec::new();
        t.extend_from_slice(&1u16.to_be_bytes());
        t.extend_from_slice(&0u16.to_be_bytes());
        t.extend_from_slice(&34u32.to_be_bytes());
        t.extend_from_slice(&34u32.to_be_bytes());
        t.extend_from_slice(&0u16.to_be_bytes());
        t.extend_from_slice(&34u32.to_be_bytes()); // BaseGlyphList
        t.extend_from_slice(&[0; 16]); // no LayerList / ClipList / var data
        t.extend_from_slice(&1u32.to_be_bytes());
        t.extend_from_slice(&7u16.to_be_bytes());
        t.extend_from_slice(&10u32.to_be_bytes()); // paint right after record
        t.extend_from_slice(&[10, 0, 0, 0, 0, 1]); // PaintGlyph -> itself
        assert!(!ColrBudget::compute(&t).is_bounded(7));
    }
}
