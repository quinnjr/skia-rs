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
pub const MAX_FONT_COMPOSITE_WORK: u64 = 1 << 26;

/// Largest number of point steps a single `glyf` outline may cost.
///
/// One step per outline point of every simple glyph the expansion visits
/// and two per component record, plus — when the face is variable and has
/// a `gvar` table — everything `ttf-parser`'s `gvar` path does on top:
/// decoding the glyph's tuple headers, point numbers and deltas, one step
/// per point and active tuple, and the quadratic delta inference a tuple
/// with explicit point numbers can trigger (`gvar::infer_deltas` rescans
/// the contour, and on its restart path the whole glyph, for every point
/// without an explicit delta). Real glyphs cost a few thousand steps.
pub const MAX_GLYPH_OUTLINE_WORK: u32 = 1 << 22;

/// Largest number of points a single *simple* `glyf` glyph may declare.
///
/// A simple glyph's point count is a 16-bit field, and its flags and
/// coordinates can be run-length encoded, so a 500-byte glyph can declare
/// 65535 points; every use of it then emits 65535 path segments. A glyph
/// over this limit — or a composite using one — is treated as having no
/// outline ([`GlyfBudget::is_within_point_cap`]). The limit leaves ten
/// times headroom over real fonts: the largest simple glyph among the
/// 2434 faces of the corpus this was checked against (see
/// [`crate::admission`]) has 1610 points.
pub const MAX_SIMPLE_GLYPH_POINTS: u32 = 1 << 14;

/// Largest acceptable cost of reading one metric variation delta.
///
/// The cost is that of `ItemVariationStore::parse_delta` (region indices
/// times axes); above it, per-glyph variation lookups (`HVAR` advances,
/// `GDEF` positioning deltas) are considered too expensive to run for
/// every glyph. Advances are not cached, so this bounds the per-glyph cost
/// of a long layout: 4096 keeps 100k glyphs well under a second while
/// leaving ample headroom over real fonts (tens of regions, a few axes).
pub const MAX_VARIATION_DELTA_WORK: u32 = 1 << 12;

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
///
/// Every base-glyph record read, every comparison of the sort that
/// indexes them, every paint visited and every duplicate record followed
/// is one iteration, so the analysis is bounded whatever the table
/// declares: an iteration costs some tens of nanoseconds, dominated by
/// cache misses on the table. The most expensive `COLR` table of the
/// corpus this was checked against (Segoe UI Emoji, 7.4 MB of `COLR` v1
/// paints) needs 793 567 iterations and 15 ms; the limit is about five
/// times that.
pub const MAX_FONT_COLR_WORK: u64 = 1 << 22;

/// Largest number of layers a `COLR` v0 base glyph may have.
///
/// Every layer is one more glyph outline drawn on top of the others, so
/// a glyph's layer count multiplies whatever its layer glyphs cost. The
/// v0 layer count is a 16-bit field; real colour glyphs use a handful of
/// layers (largest in the corpus this was checked against: 120).
pub const MAX_COLR_V0_LAYERS: u32 = 1 << 10;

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

/// Worst-case cost of reading one delta from the `ItemVariationStore`
/// at `store_offset` of `table`, for a face with `axis_count` axes.
///
/// `ttf-parser` evaluates every region index of the addressed
/// `ItemVariationData` against every axis, so the cost is the largest
/// `regionIndexCount` in the store times `axis_count`. Returns 0 for a
/// static face (`axis_count == 0`), where no delta is ever read, and for
/// an unreadable store.
#[must_use]
pub fn item_variation_delta_cost(table: &[u8], store_offset: usize, axis_count: u16) -> u32 {
    if axis_count == 0 {
        return 0;
    }
    // ItemVariationStore: format u16, regionListOffset u32, count u16,
    // offsets u32[count]. ItemVariationData: itemCount u16,
    // wordDeltaCount u16, regionIndexCount u16.
    let count = be_u16(table, off(store_offset, 6)).unwrap_or(0);
    let mut regions = 0u32;
    for i in 0..usize::from(count) {
        let Some(sub) = be_u32(table, off(store_offset, 8 + i * 4)) else {
            break;
        };
        let n = be_u16(table, off(off(store_offset, sub), 4)).unwrap_or(0);
        regions = regions.max(u32::from(n));
    }
    regions.saturating_mul(u32::from(axis_count.min(MAX_VAR_COORDS)))
}

/// The set of `glyf` glyphs whose composite expansion is over budget.
#[derive(Debug, Clone)]
pub struct GlyfBudget {
    over: HashSet<u16>,
    /// Glyph ids at or above this were not examined (the font-wide work
    /// budget ran out) and count as over. `u32::MAX` when every glyph was
    /// examined.
    examined: u32,
    /// Point steps of every glyph, by glyph id (see [`Self::cost`]).
    costs: Vec<u32>,
    /// Point count of the largest simple glyph each glyph's expansion
    /// visits, by glyph id.
    largest_simple: Vec<u32>,
    /// Largest point count any simple glyph declares.
    max_simple_points: u32,
}

impl Default for GlyfBudget {
    fn default() -> Self {
        Self {
            over: HashSet::new(),
            examined: u32::MAX,
            costs: Vec::new(),
            largest_simple: Vec::new(),
            max_simple_points: 0,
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
        Self::compute_with_gvar(glyf, loca, long_loca, num_glyphs, None, 0)
    }

    /// [`Self::compute`] for a face that may be variable.
    ///
    /// `gvar` is the raw `gvar` table, if the font has one, and
    /// `axis_count` the number of variation axes of the face (`fvar`; 0
    /// for a static font). `ttf-parser` routes every outline through its
    /// `gvar` code when the table is present, and applies the glyph's
    /// variation tuples when the axis counts agree; that work is charged
    /// to the glyph's [`MAX_GLYPH_OUTLINE_WORK`] budget for the default
    /// instance (the only one this crate outlines):
    ///
    /// - decoding: every tuple header, the shared and private point
    ///   numbers and the delta run setup of every active tuple;
    /// - one step per point for an active tuple that covers all points;
    /// - `3 * points + deltas + 2` steps per point for an active tuple
    ///   with explicit point numbers — the worst case of the parser's
    ///   delta inference, charged whether or not the points are actually
    ///   sparse, so such a tuple on a glyph with more than about a
    ///   thousand points is refused.
    ///
    /// Tuples that do not apply at the default instance (any non-zero
    /// peak, which is every tuple of an ordinary font) cost only their
    /// header.
    #[must_use]
    pub fn compute_with_gvar(
        glyf: &[u8],
        loca: &[u8],
        long_loca: bool,
        num_glyphs: u16,
        gvar: Option<&[u8]>,
        axis_count: u16,
    ) -> Self {
        let mut walker = GlyfWalker {
            glyf,
            loca,
            long_loca,
            costs: vec![UNKNOWN; usize::from(num_glyphs)],
            points: vec![0; usize::from(num_glyphs)],
            largest_simple: vec![0; usize::from(num_glyphs)],
            gvar: gvar.and_then(|table| Gvar::parse(table, axis_count)),
            work: 0,
            depth_cut: false,
            max_simple_points: 0,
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
        Self {
            over,
            examined,
            costs: walker.points,
            largest_simple: walker.largest_simple,
            max_simple_points: walker.max_simple_points,
        }
    }

    /// Whether `glyph` is free of oversized simple glyphs: neither it nor
    /// any glyph its composite expansion visits declares more than
    /// [`MAX_SIMPLE_GLYPH_POINTS`] points. Meaningful for a
    /// [bounded](Self::is_bounded) glyph.
    #[must_use]
    pub fn is_within_point_cap(&self, glyph: u16) -> bool {
        self.largest_simple
            .get(usize::from(glyph))
            .is_none_or(|&points| points <= MAX_SIMPLE_GLYPH_POINTS)
    }

    /// Number of point steps expanding `glyph` costs the parser: one per
    /// outline point of every simple glyph visited, two per component
    /// record and — for a variable font — the `gvar` work described at
    /// [`Self::compute_with_gvar`]. At most [`MAX_GLYPH_OUTLINE_WORK`]
    /// for a [bounded](Self::is_bounded) glyph; 0 for a glyph without
    /// outline data.
    #[must_use]
    pub fn cost(&self, glyph: u16) -> u32 {
        self.costs.get(usize::from(glyph)).copied().unwrap_or(0)
    }

    /// Largest point count declared by any simple glyph of the font
    /// (whether or not it is within [`MAX_SIMPLE_GLYPH_POINTS`]).
    #[must_use]
    pub const fn max_simple_points(&self) -> u32 {
        self.max_simple_points
    }

    /// Largest [`Self::cost`] of any bounded glyph.
    #[must_use]
    pub fn max_cost(&self) -> u32 {
        self.costs.iter().copied().max().unwrap_or(0)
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
    /// Memoised point steps per glyph id, children included; meaningful
    /// once `costs` holds a verdict other than [`OVER`].
    points: Vec<u32>,
    /// Memoised point count of the largest simple glyph each glyph's
    /// expansion visits; meaningful like `points`.
    largest_simple: Vec<u32>,
    /// The `gvar` table, when the parser applies it to this face.
    gvar: Option<Gvar<'a>>,
    /// Steps spent on this font so far.
    work: u64,
    /// Set when a walk ran into the nesting limit: the resulting verdict
    /// depends on the path taken and must not be memoised.
    depth_cut: bool,
    /// Largest point count any simple glyph declares.
    max_simple_points: u32,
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
        let contours = be_u16(data, 0).unwrap_or(0);
        if contours & 0x8000 == 0 {
            // Simple glyph: endPtsOfContours[last] + 1 points (an upper
            // bound if the flag or coordinate arrays are cut short).
            let points = if contours == 0 {
                0
            } else {
                be_u16(data, 10 + 2 * (usize::from(contours) - 1))
                    .map_or(0, |end| u32::from(end) + 1)
            };
            self.max_simple_points = self.max_simple_points.max(points);
            self.largest_simple[idx] = points;
            let own = u64::from(points).saturating_add(self.var_work(glyph, points, false));
            return self.settle_points(idx, 1, own);
        }

        self.costs[idx] = IN_PROGRESS;
        let mut total = 1u32;
        let mut records = 0u32;
        let mut child_points = 0u64;
        let mut largest_simple = 0u32;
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
            records += 1;
            total = add_cost(total, 1, MAX_COMPOSITE_GLYPH_VISITS);
            if total != OVER {
                total = add_cost(
                    total,
                    self.cost(child, depth + 1),
                    MAX_COMPOSITE_GLYPH_VISITS,
                );
            }
            if total != OVER {
                // The child has a verdict, so its point steps are known
                // (zero for an id that is not a glyph of the font).
                let child = usize::from(child);
                largest_simple =
                    largest_simple.max(self.largest_simple.get(child).copied().unwrap_or(0));
                let child = self.points.get(child).copied().unwrap_or(0);
                child_points = child_points.saturating_add(u64::from(child));
            }
            if total == OVER || flags & MORE_COMPONENTS == 0 {
                break;
            }
            at = off(at, len);
        }
        if self.exhausted() || total == OVER {
            return OVER;
        }
        self.largest_simple[idx] = largest_simple;
        // The gvar path counts the records (one pass) before walking them
        // (another), and applies the glyph's tuples once per component.
        let own = u64::from(records)
            .saturating_mul(2)
            .saturating_add(self.var_work(glyph, records, true));
        self.settle_points(idx, total, child_points.saturating_add(own))
    }

    /// Record `points` point steps for glyph `idx`; `cost` if they fit
    /// the per-glyph budget, [`OVER`] otherwise.
    fn settle_points(&mut self, idx: usize, cost: u32, points: u64) -> u32 {
        if points > u64::from(MAX_GLYPH_OUTLINE_WORK) || self.exhausted() {
            return OVER;
        }
        self.points[idx] = u32::try_from(points).unwrap_or(u32::MAX);
        cost
    }

    /// Steps `gvar::Table::parse_variation_data` and the per-point tuple
    /// application cost for `glyph` at the default instance, on top of
    /// walking its `points` points (component records for a composite).
    fn var_work(&mut self, glyph: u16, points: u32, composite: bool) -> u64 {
        let Some(gvar) = self.gvar else {
            return 0;
        };
        let Some(data) = gvar.glyph_data(glyph) else {
            return 0;
        };
        let (Some(raw_count), Some(data_offset)) = (be_u16(data, 0), be_u16(data, 2)) else {
            return 0;
        };
        // The parser gives up on more tuples than it has room for (32
        // without its `gvar-alloc` feature); all 4095 are assumed usable.
        let count = raw_count & 0x0FFF;
        if count == 0 {
            return 0;
        }
        let mut decode = 4u64;
        let mut serialized = usize::from(data_offset);
        let mut shared = PointNumbers::All;
        if raw_count & 0x8000 != 0 {
            let Some((numbers, len)) = self.packed_points(data, serialized) else {
                return decode;
            };
            shared = numbers;
            serialized = off(serialized, len);
            decode += len as u64;
        }

        let axes = gvar.axes;
        let mut main = 4usize;
        // Steps per point, summed over the active tuples.
        let mut per_point = 0u64;
        for _ in 0..count {
            self.work += 1 + axes as u64;
            if self.exhausted() {
                return u64::MAX;
            }
            let Some(header) = gvar.tuple_header(data, main) else {
                // The parser abandons the glyph's variations here; the
                // tuples counted so far stay charged.
                break;
            };
            main = off(main, header.len);
            decode += 4 + 3 * axes as u64;
            let tuple_start = serialized;
            let tuple_end = off(tuple_start, usize::from(header.data_len));
            if header.active {
                let numbers = if header.private_points {
                    let Some((numbers, len)) = self.packed_points(data, serialized) else {
                        break;
                    };
                    // Decoded once, then counted.
                    decode += 2 * len as u64;
                    numbers
                } else {
                    if let PointNumbers::Some(n) = shared {
                        decode += u64::from(n);
                    }
                    shared
                };
                let deltas = match numbers {
                    PointNumbers::All => u64::from(points) + 4,
                    PointNumbers::Some(n) => u64::from(n),
                };
                // `PackedDeltasIter::new` skips the x deltas once.
                decode += deltas;
                per_point += match numbers {
                    PointNumbers::All => 1,
                    // Composites only step the iterators (`apply_null`).
                    PointNumbers::Some(_) if composite => 2,
                    // `infer_deltas`: up to three scans of the glyph's
                    // points and a delta-iterator restart, per point.
                    PointNumbers::Some(_) => 3 * u64::from(points) + deltas + 2,
                };
            }
            if tuple_end > data.len() {
                break;
            }
            serialized = tuple_end;
        }
        decode.saturating_add(u64::from(points).saturating_mul(per_point))
    }

    /// Mirror of `gvar::PackedPointsIter::new` at `data[at..]`: the point
    /// numbers and the number of bytes they occupy.
    fn packed_points(&mut self, data: &[u8], at: usize) -> Option<(PointNumbers, usize)> {
        let b1 = *data.get(at)?;
        let mut pos = off(at, 1);
        let mut count = u32::from(b1);
        if b1 & 0x80 != 0 {
            count = (u32::from(b1 & 0x7F) << 8) | u32::from(*data.get(pos)?);
            pos = off(pos, 1);
        }
        if count == 0 {
            return Some((PointNumbers::All, pos - at));
        }
        let mut seen = 0u32;
        while seen < count {
            self.work += 1;
            let control = *data.get(pos)?;
            let run = u32::from(control & 0x7F) + 1;
            let width = if control & 0x80 == 0 { 1 } else { 2 };
            pos = off(pos, 1 + width * usize::try_from(run).ok()?);
            if pos > data.len() {
                return None;
            }
            seen += run;
        }
        // The parser rejects a run that overshoots the count and more
        // than 64 KiB of point data.
        if seen > count || pos - at > usize::from(u16::MAX) + 2 {
            return None;
        }
        Some((PointNumbers::Some(seen), pos - at))
    }
}

/// The point numbers a `gvar` tuple applies to.
#[derive(Clone, Copy)]
enum PointNumbers {
    /// Every point of the glyph (no packed point numbers).
    All,
    /// This many explicitly listed points.
    Some(u32),
}

/// One `TupleVariationHeader`, as far as the cost model needs it.
struct TupleHeader {
    /// Size of the header in the tuple stream.
    len: usize,
    /// Size of the tuple's serialized data.
    data_len: u16,
    private_points: bool,
    /// Whether the tuple's scalar is positive at the default instance.
    active: bool,
}

/// The parts of a `gvar` table the cost model reads (`gvar::Table`).
#[derive(Clone, Copy)]
struct Gvar<'a> {
    axes: usize,
    shared_tuples: &'a [u8],
    offsets: &'a [u8],
    long_offsets: bool,
    data: &'a [u8],
}

impl<'a> Gvar<'a> {
    /// `gvar::Table::parse`. `None` when the parser rejects the table, or
    /// when its axis count differs from the face's — the parser then
    /// never reads any glyph variation data.
    fn parse(table: &'a [u8], face_axes: u16) -> Option<Self> {
        if be_u32(table, 0)? != 0x0001_0000 {
            return None;
        }
        let axes = be_u16(table, 4)?;
        let shared_count = be_u16(table, 6)?;
        let shared_offset = be_u32(table, 8)?;
        let glyph_count = be_u16(table, 12)?;
        let long_offsets = be_u16(table, 14)? & 1 == 1;
        let data_offset = be_u32(table, 16)?;
        if axes == 0 || axes != face_axes.min(MAX_VAR_COORDS) {
            return None;
        }
        let shared_len = usize::from(shared_count.checked_mul(axes)?) * 2;
        let shared_tuples = table.get(shared_offset..shared_offset.checked_add(shared_len)?)?;
        let data = table.get(data_offset..)?;
        let entry = if long_offsets { 4 } else { 2 };
        let offsets_len = usize::from(glyph_count.checked_add(1)?) * entry;
        let offsets = table.get(20..20 + offsets_len)?;
        Some(Self {
            axes: usize::from(axes),
            shared_tuples,
            offsets,
            long_offsets,
            data,
        })
    }

    /// The `GlyphVariationData` of `glyph`, if it has any.
    fn glyph_data(&self, glyph: u16) -> Option<&'a [u8]> {
        let i = usize::from(glyph);
        let (start, end) = if self.long_offsets {
            (
                be_u32(self.offsets, i * 4)?,
                be_u32(self.offsets, i * 4 + 4)?,
            )
        } else {
            (
                usize::from(be_u16(self.offsets, i * 2)?) * 2,
                usize::from(be_u16(self.offsets, i * 2 + 2)?) * 2,
            )
        };
        if start == end {
            return None;
        }
        self.data.get(start..end)
    }

    /// `gvar::parse_tuple_variation_header` at `data[at..]`, with every
    /// normalized coordinate zero (the default instance).
    fn tuple_header(&self, data: &[u8], at: usize) -> Option<TupleHeader> {
        const EMBEDDED_PEAK_TUPLE: u16 = 0x8000;
        const INTERMEDIATE_REGION: u16 = 0x4000;
        const PRIVATE_POINT_NUMBERS: u16 = 0x2000;

        let data_len = be_u16(data, at)?;
        let index = be_u16(data, off(at, 2))?;
        let tuple_bytes = self.axes * 2;
        let mut pos = off(at, 4);
        let peaks = if index & EMBEDDED_PEAK_TUPLE != 0 {
            let peaks = data.get(pos..pos.checked_add(tuple_bytes)?)?;
            pos = off(pos, tuple_bytes);
            peaks
        } else {
            let start = usize::from(index & 0x0FFF).checked_mul(tuple_bytes)?;
            self.shared_tuples
                .get(start..start.checked_add(tuple_bytes)?)?
        };
        let intermediate = index & INTERMEDIATE_REGION != 0;
        let bounds = if intermediate {
            let both = data.get(pos..pos.checked_add(2 * tuple_bytes)?)?;
            pos = off(pos, 2 * tuple_bytes);
            Some(both.split_at(tuple_bytes))
        } else {
            None
        };

        let value = |tuple: &[u8], axis: usize| {
            be_u16(tuple, axis * 2).map_or(0, |v| i32::from(v.cast_signed()))
        };
        let mut scalar = 1.0f32;
        for axis in 0..self.axes {
            let peak = value(peaks, axis);
            if peak == 0 {
                continue;
            }
            let Some((starts, ends)) = bounds else {
                // A plain region with a non-zero peak does not reach the
                // default instance.
                scalar = 0.0;
                break;
            };
            let (start, end) = (value(starts, axis), value(ends, axis));
            if start > peak || peak > end || (start < 0 && end > 0) {
                continue;
            }
            if 0 < start || 0 > end {
                scalar = 0.0;
                break;
            }
            #[allow(
                clippy::cast_precision_loss,
                reason = "F2DOT14 values: exact in f32, as in the parser"
            )]
            if 0 < peak {
                if peak != start {
                    scalar *= (-start) as f32 / (peak - start) as f32;
                }
            } else if peak != end {
                scalar *= end as f32 / (end - peak) as f32;
            }
        }
        Some(TupleHeader {
            len: pos - at,
            data_len,
            private_points: index & PRIVATE_POINT_NUMBERS != 0,
            // The parser skips a tuple unless `scalar > 0.0`.
            active: scalar > 0.0,
        })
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
    /// Paint cost, in work units, of every bounded base glyph.
    costs: HashMap<u16, u32>,
    /// Loop iterations the analysis spent on the table.
    analysis_work: u64,
    /// Largest layer count of any v0 base glyph record.
    max_v0_layers: u32,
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
    /// variation regions evaluated per variable paint. A `COLR` v0 glyph
    /// is a flat layer list; it is over budget when it has more than
    /// [`MAX_COLR_V0_LAYERS`] layers.
    ///
    /// The walk spends at most [`MAX_FONT_COLR_WORK`] steps on one font
    /// (reading and indexing the base-glyph records included); glyphs it
    /// did not get to are over budget.
    #[must_use]
    pub fn compute_for_axes(colr: &[u8], axis_count: u16) -> Self {
        let Some(version) = be_u16(colr, 0) else {
            return Self::default();
        };

        let mut walker = ColrWalker {
            data: colr,
            v0_layer_counts: HashMap::new(),
            v1_paints: Vec::new(),
            layer_list: be_u32(colr, 18).filter(|&off| off != 0),
            clip_records: 0,
            delta_cost: 0,
            memo: OffsetMap::default(),
            work: 0,
            depth_cut: false,
        };
        walker.index_v0_base_glyphs();
        if version >= 1 {
            // The parser reads the v1 lists of any table that is not
            // version 0.
            walker.index_v1_base_glyphs();
            walker.measure_clip_list();
            walker.measure_variations(axis_count.min(MAX_VAR_COORDS));
        }
        let max_v0_layers = walker.v0_layer_counts.values().copied().max().unwrap_or(0);
        if walker.exhausted() {
            return Self {
                over: HashSet::new(),
                refuse_all: true,
                costs: HashMap::new(),
                analysis_work: walker.work,
                max_v0_layers,
            };
        }

        // In glyph order so that, should the budget run out, the set of
        // refused glyphs does not depend on hash order.
        let mut glyphs: Vec<u16> = walker.v1_paints.iter().map(|&(glyph, _)| glyph).collect();
        glyphs.dedup();
        let mut v0_glyphs: Vec<u16> = walker.v0_layer_counts.keys().copied().collect();
        v0_glyphs.sort_unstable();
        glyphs.extend(v0_glyphs);
        let mut over = HashSet::new();
        let mut costs = HashMap::new();
        for glyph in glyphs {
            let cost = if walker.exhausted() {
                OVER
            } else {
                walker.top_level_cost(glyph)
            };
            if cost == OVER {
                over.insert(glyph);
            } else {
                costs.insert(glyph, cost);
            }
        }
        Self {
            over,
            refuse_all: false,
            costs,
            analysis_work: walker.work,
            max_v0_layers,
        }
    }

    /// Whether `glyph`'s paint graph can be walked within the budget.
    #[must_use]
    pub fn is_bounded(&self, glyph: u16) -> bool {
        !self.refuse_all && !self.over.contains(&glyph)
    }

    /// Cost, in work units, of painting base glyph `glyph` (64 per paint
    /// node or v0 layer, see [`MAX_COLR_PAINT_WORK`]). 0 for a glyph that
    /// is not a `COLR` base glyph or is not [bounded](Self::is_bounded).
    #[must_use]
    pub fn cost(&self, glyph: u16) -> u32 {
        self.costs.get(&glyph).copied().unwrap_or(0)
    }

    /// Largest [`Self::cost`] of any bounded base glyph.
    #[must_use]
    pub fn max_cost(&self) -> u32 {
        self.costs.values().copied().max().unwrap_or(0)
    }

    /// Number of loop iterations the analysis spent on the table (at
    /// most slightly over [`MAX_FONT_COLR_WORK`]).
    #[must_use]
    pub const fn analysis_work(&self) -> u64 {
        self.analysis_work
    }

    /// Largest layer count of any v0 base glyph record (whether or not
    /// it is within [`MAX_COLR_V0_LAYERS`]).
    #[must_use]
    pub const fn max_v0_layers(&self) -> u32 {
        self.max_v0_layers
    }

    /// Whether any base glyph of the table is over budget.
    #[must_use]
    pub fn any_over(&self) -> bool {
        self.refuse_all || !self.over.is_empty()
    }
}

/// Hasher for the paint memo, whose keys are table offsets (already
/// well spread): one multiplication instead of the default `SipHash`,
/// which dominated the analysis time. Not `DoS`-resistant by itself — the
/// number of keys is bounded by [`MAX_FONT_COLR_WORK`].
#[derive(Default)]
struct OffsetHasher(u64);

impl std::hash::Hasher for OffsetHasher {
    fn finish(&self) -> u64 {
        self.0
    }

    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.0 = (self.0 ^ u64::from(b)).wrapping_mul(0x0100_0000_01B3);
        }
    }

    fn write_usize(&mut self, n: usize) {
        // Fibonacci hashing; the map uses the top bits.
        self.0 = (n as u64)
            .wrapping_mul(0x9E37_79B9_7F4A_7C15)
            .rotate_left(26);
    }
}

type OffsetMap = HashMap<usize, u32, std::hash::BuildHasherDefault<OffsetHasher>>;

struct ColrWalker<'a> {
    data: &'a [u8],
    /// v0 base glyph id -> number of layers (the largest, if a malformed
    /// table lists an id more than once: the parser's binary search may
    /// land on any of the duplicates).
    v0_layer_counts: HashMap<u16, u32>,
    /// `(v1 base glyph id, absolute offset of its root paint table)`,
    /// sorted by glyph id. A malformed table may list an id more than
    /// once (the parser's binary search may land on any of the
    /// duplicates); all of them are checked.
    v1_paints: Vec<(u16, usize)>,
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
    memo: OffsetMap,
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

    /// v0 `BaseGlyphRecord`s: glyph id u16, first layer index u16, layer
    /// count u16 (at most 65535 records, one step each).
    fn index_v0_base_glyphs(&mut self) {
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
    }

    /// v1 `BaseGlyphList`: count u32, then { glyph id u16, paint offset
    /// u32 }.
    ///
    /// Reading a record is one step and sorting them is charged up front
    /// (`n * log2(n)` comparisons), so a list too long to index within
    /// the analysis budget exhausts it before any memory is allocated.
    fn index_v1_base_glyphs(&mut self) {
        let Some(list) = be_u32(self.data, 14).filter(|&off| off != 0) else {
            return;
        };
        let Some(count) = be_u32(self.data, list) else {
            return;
        };
        // No more records than fit the table.
        let count = count.min(self.data.len() / 6);
        let sort_work = (count as u64).saturating_mul(u64::from(count.max(2).ilog2()) + 1);
        self.work = self.work.saturating_add(sort_work);
        if self.exhausted() {
            return;
        }
        for i in 0..count {
            self.work += 1;
            let at = off(off(list, 4), i.saturating_mul(6));
            let (Some(glyph), Some(paint)) = (be_u16(self.data, at), be_u32(self.data, off(at, 2)))
            else {
                break;
            };
            self.v1_paints.push((glyph, off(list, paint)));
        }
        // Stable: duplicates keep their table order.
        self.v1_paints.sort_by_key(|&(glyph, _)| glyph);
    }

    /// Index range of the v1 records of `glyph` in `v1_paints`.
    fn v1_records(&self, glyph: u16) -> std::ops::Range<usize> {
        let start = self.v1_paints.partition_point(|&(g, _)| g < glyph);
        let len = self.v1_paints[start..].partition_point(|&(g, _)| g == glyph);
        start..start + len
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
        let records = self.v1_records(glyph);
        if !records.is_empty() {
            let mut worst = 0u32;
            for record in records {
                self.work += 1;
                if self.exhausted() {
                    self.depth_cut = true;
                    return OVER;
                }
                let paint = self.v1_paints[record].1;
                worst = worst.max(self.paint_cost(paint, depth));
                if worst == OVER {
                    return OVER;
                }
            }
            return add_cost(worst, self.clip_lookup_cost(), MAX_COLR_PAINT_WORK);
        }
        // v0: one outline + paint callback per layer.
        let layers = self.v0_layer_counts.get(&glyph).copied().unwrap_or(0);
        if layers > MAX_COLR_V0_LAYERS {
            return OVER;
        }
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
