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
//! bytes and with memoisation (so in time linear in the table size), how
//! many nodes the expansion of each glyph would visit. Glyphs over budget
//! are reported so callers can refuse to expand them.

use std::collections::{HashMap, HashSet};

/// Largest number of glyph visits (the composite glyph itself, every
/// nested composite and every simple leaf) a single `glyf` outline may
/// expand to. Real fonts stay in the low tens.
pub const MAX_COMPOSITE_GLYPH_VISITS: u32 = 4096;

/// Largest number of paint nodes a single `COLR` v1 glyph may expand to.
/// Complex real colour glyphs use a few thousand.
pub const MAX_COLR_PAINT_NODES: u32 = 1 << 16;

/// `ttf-parser`'s composite nesting limit (`glyf::MAX_COMPONENTS`).
const MAX_COMPOSITE_DEPTH: u8 = 32;
/// `ttf-parser`'s paint recursion-stack size.
const MAX_COLR_DEPTH: u8 = 64;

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
#[derive(Debug, Clone, Default)]
pub struct GlyfBudget {
    over: HashSet<u16>,
}

impl GlyfBudget {
    /// Walk every glyph of a `glyf`/`loca` table pair.
    ///
    /// `long_loca` is `head.indexToLocFormat != 0`. A glyph is over budget
    /// when its expansion visits more than [`MAX_COMPOSITE_GLYPH_VISITS`]
    /// glyphs, contains a cycle, or nests deeper than `ttf-parser`
    /// supports (such glyphs never produce an outline anyway).
    #[must_use]
    pub fn compute(glyf: &[u8], loca: &[u8], long_loca: bool, num_glyphs: u16) -> Self {
        let mut walker = GlyfWalker {
            glyf,
            loca,
            long_loca,
            costs: vec![UNKNOWN; usize::from(num_glyphs)],
        };
        let mut over = HashSet::new();
        for glyph in 0..num_glyphs {
            if walker.cost(glyph, 0) == OVER {
                over.insert(glyph);
            }
        }
        Self { over }
    }

    /// Whether `glyph`'s outline can be expanded within the budget.
    #[must_use]
    pub fn is_bounded(&self, glyph: u16) -> bool {
        !self.over.contains(&glyph)
    }

    /// Whether any glyph of the font is over budget.
    #[must_use]
    pub fn any_over(&self) -> bool {
        !self.over.is_empty()
    }
}

struct GlyfWalker<'a> {
    glyf: &'a [u8],
    loca: &'a [u8],
    long_loca: bool,
    /// Memoised visit count per glyph id ([`UNKNOWN`] until computed).
    costs: Vec<u32>,
}

impl GlyfWalker<'_> {
    fn glyph_data(&self, glyph: u16) -> Option<&[u8]> {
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

    /// Number of glyphs visited when expanding `glyph`, or [`OVER`].
    fn cost(&mut self, glyph: u16, depth: u8) -> u32 {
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
        if depth >= MAX_COMPOSITE_DEPTH {
            return OVER;
        }

        let cost = self.walk_components(glyph, idx, depth);
        self.costs[idx] = cost;
        cost
    }

    fn walk_components(&mut self, glyph: u16, idx: usize, depth: u8) -> u32 {
        const ARG_1_AND_2_ARE_WORDS: u16 = 0x0001;
        const WE_HAVE_A_SCALE: u16 = 0x0008;
        const MORE_COMPONENTS: u16 = 0x0020;
        const WE_HAVE_AN_X_AND_Y_SCALE: u16 = 0x0040;
        const WE_HAVE_A_TWO_BY_TWO: u16 = 0x0080;

        // Copy the slice reference out so `self` can be borrowed mutably
        // for the recursive calls.
        let Some(data) = self.glyph_data(glyph).map(<[u8]>::to_vec) else {
            return 1;
        };
        // numberOfContours is an i16: the sign bit marks a composite.
        let is_composite = be_u16(&data, 0).is_some_and(|n| n & 0x8000 != 0);
        if !is_composite {
            return 1;
        }

        self.costs[idx] = IN_PROGRESS;
        let mut total = 1u32;
        let mut at = 10usize;
        while let (Some(flags), Some(child)) = (be_u16(&data, at), be_u16(&data, at + 2)) {
            total = add_cost(
                total,
                self.cost(child, depth + 1),
                MAX_COMPOSITE_GLYPH_VISITS,
            );
            if total == OVER || flags & MORE_COMPONENTS == 0 {
                break;
            }
            at += 4;
            at += if flags & ARG_1_AND_2_ARE_WORDS == 0 {
                2
            } else {
                4
            };
            if flags & WE_HAVE_A_TWO_BY_TWO != 0 {
                at += 8;
            } else if flags & WE_HAVE_AN_X_AND_Y_SCALE != 0 {
                at += 4;
            } else if flags & WE_HAVE_A_SCALE != 0 {
                at += 2;
            }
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
}

impl ColrBudget {
    /// Walk the paint graph of every `COLR` v1 base glyph.
    ///
    /// A glyph is over budget when its graph expands to more than
    /// [`MAX_COLR_PAINT_NODES`] paint nodes, contains a cycle, or nests
    /// deeper than `ttf-parser` supports. `COLR` v0 glyphs are flat layer
    /// lists and are always within budget.
    #[must_use]
    pub fn compute(colr: &[u8]) -> Self {
        let mut over = HashSet::new();
        if be_u16(colr, 0) != Some(1) {
            return Self { over };
        }

        let mut walker = ColrWalker {
            data: colr,
            v0_layer_counts: HashMap::new(),
            v1_paints: HashMap::new(),
            layer_list: be_u32(colr, 18).filter(|&off| off != 0),
            memo: HashMap::new(),
        };
        walker.index_base_glyphs();

        let glyphs: Vec<u16> = walker.v1_paints.keys().copied().collect();
        for glyph in glyphs {
            if walker.glyph_cost(glyph, 0) == OVER {
                over.insert(glyph);
            }
        }
        Self { over }
    }

    /// Whether `glyph`'s paint graph can be walked within the budget.
    #[must_use]
    pub fn is_bounded(&self, glyph: u16) -> bool {
        !self.over.contains(&glyph)
    }
}

struct ColrWalker<'a> {
    data: &'a [u8],
    /// v0 base glyph id -> number of layers.
    v0_layer_counts: HashMap<u16, u32>,
    /// v1 base glyph id -> absolute offsets of its root paint tables (a
    /// malformed table may list an id more than once; all are checked).
    v1_paints: HashMap<u16, Vec<usize>>,
    /// Absolute offset of the `LayerList`, if present.
    layer_list: Option<usize>,
    /// Memoised node count per absolute paint offset.
    memo: HashMap<usize, u32>,
}

impl ColrWalker<'_> {
    fn index_base_glyphs(&mut self) {
        // v0 BaseGlyphRecords: glyphID u16, firstLayerIndex u16, numLayers u16.
        if let (Some(count), Some(offset)) = (be_u16(self.data, 2), be_u32(self.data, 4)) {
            for i in 0..usize::from(count) {
                let at = offset + i * 6;
                let (Some(glyph), Some(layers)) =
                    (be_u16(self.data, at), be_u16(self.data, at + 4))
                else {
                    break;
                };
                self.v0_layer_counts
                    .entry(glyph)
                    .or_insert_with(|| u32::from(layers));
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
            let Some(at) = i.checked_mul(6).and_then(|o| o.checked_add(list + 4)) else {
                break;
            };
            let (Some(glyph), Some(paint)) = (be_u16(self.data, at), be_u32(self.data, at + 2))
            else {
                break;
            };
            if let Some(absolute) = list.checked_add(paint) {
                self.v1_paints.entry(glyph).or_default().push(absolute);
            }
        }
    }

    /// Node count of the paint graph rooted at base glyph `glyph`.
    fn glyph_cost(&mut self, glyph: u16, depth: u8) -> u32 {
        if let Some(paints) = self.v1_paints.get(&glyph).cloned() {
            let mut worst = 0u32;
            for paint in paints {
                worst = worst.max(self.paint_cost(paint, depth));
                if worst == OVER {
                    break;
                }
            }
            return worst;
        }
        self.v0_layer_counts.get(&glyph).copied().unwrap_or(0)
    }

    /// Node count of the paint graph rooted at absolute `offset`.
    fn paint_cost(&mut self, offset: usize, depth: u8) -> u32 {
        if let Some(&known) = self.memo.get(&offset) {
            return if known == IN_PROGRESS { OVER } else { known };
        }
        if depth >= MAX_COLR_DEPTH {
            return OVER;
        }
        let Some(&format) = self.data.get(offset) else {
            return 1;
        };

        self.memo.insert(offset, IN_PROGRESS);
        let mut total = 1u32;
        match format {
            // PaintColrLayers: numLayers u8, firstLayerIndex u32.
            1 => {
                let count = self.data.get(offset + 1).copied().unwrap_or(0);
                let first = be_u32(self.data, offset + 2).unwrap_or(usize::MAX);
                for i in 0..usize::from(count) {
                    let Some(child) = self.layer_paint(first, i) else {
                        break;
                    };
                    total = add_cost(
                        total,
                        self.paint_cost(child, depth + 1),
                        MAX_COLR_PAINT_NODES,
                    );
                    if total == OVER {
                        break;
                    }
                }
            }
            // PaintGlyph and every transform wrapper: one child at +1.
            10 | 12..=31 => {
                if let Some(child) = self.child_at(offset, 1) {
                    total = add_cost(
                        total,
                        self.paint_cost(child, depth + 1),
                        MAX_COLR_PAINT_NODES,
                    );
                }
            }
            // PaintColrGlyph: glyphID u16.
            11 => {
                if let Some(glyph) = be_u16(self.data, offset + 1) {
                    total = add_cost(
                        total,
                        self.glyph_cost(glyph, depth + 1),
                        MAX_COLR_PAINT_NODES,
                    );
                }
            }
            // PaintComposite: source at +1, backdrop at +5.
            32 => {
                for field in [1usize, 5] {
                    if let Some(child) = self.child_at(offset, field) {
                        total = add_cost(
                            total,
                            self.paint_cost(child, depth + 1),
                            MAX_COLR_PAINT_NODES,
                        );
                    }
                    if total == OVER {
                        break;
                    }
                }
            }
            // Solid fills, gradients and unknown formats are leaves.
            _ => {}
        }
        self.memo.insert(offset, total);
        total
    }

    /// Absolute offset of the child paint referenced by the `Offset24` at
    /// `offset + field`.
    fn child_at(&self, offset: usize, field: usize) -> Option<usize> {
        offset.checked_add(be_u24(self.data, offset + field)?)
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
        // Bottom-up visit counts: 17, 273, 4369 (> 4096), ...
        assert!(budget.is_bounded(BOMB + 30), "17 visits");
        assert!(budget.is_bounded(BOMB + 29), "273 visits");
        assert!(!budget.is_bounded(BOMB + 28), "4369 visits");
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
