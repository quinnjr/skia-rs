//! Region operations for complex clipping.
//!
//! This module provides Skia-compatible region types for representing
//! complex clip areas composed of multiple rectangles.

use crate::geometry::{IRect, Rect};

/// Operation type for combining regions.
///
/// Corresponds to Skia's `SkRegion::Op`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[repr(u8)]
pub enum RegionOp {
    /// Subtract the second region from the first.
    Difference = 0,
    /// Intersect the two regions.
    Intersect,
    /// Union the two regions.
    Union,
    /// XOR the two regions (areas in one but not both).
    Xor,
    /// Reverse difference (subtract first from second).
    ReverseDifference,
    /// Replace with the second region.
    Replace,
}

/// A region composed of rectangles.
///
/// Represents a complex area that can be the result of multiple boolean
/// operations on rectangles. Used for efficient clipping operations.
///
/// Corresponds to Skia's `SkRegion`.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct Region {
    /// The rectangles composing this region, in canonical scanline order:
    /// grouped into horizontal bands (every rect of a band shares its top and
    /// bottom), bands sorted by y and disjoint, rects within a band sorted by
    /// x and disjoint. Every rect is non-empty.
    rects: Vec<IRect>,
    /// Cached bounding box of `rects` (plain min/max of their edges;
    /// `IRect::empty()` for an empty region). Kept in sync by every mutator,
    /// so it never affects equality beyond what `rects` already decides.
    bounds: IRect,
}

impl Region {
    /// Create an empty region.
    #[inline]
    #[must_use]
    pub const fn new() -> Self {
        Self {
            rects: Vec::new(),
            bounds: IRect::empty(),
        }
    }

    /// Create a region from a single rectangle.
    #[must_use]
    pub fn from_rect(rect: IRect) -> Self {
        if rect.is_empty() {
            return Self::new();
        }
        Self {
            rects: vec![rect],
            bounds: rect,
        }
    }

    /// Create a region covering the union of `rects`.
    ///
    /// Empty rectangles are ignored; the rest may overlap and come in any
    /// order. Corresponds to Skia's `SkRegion::setRects`.
    ///
    /// The rectangles are canonicalized in a single pass, so this is the
    /// efficient way to build a region from many spans (for example one or
    /// more per scanline): repeated [`Region::op_rect`] unions re-canonicalize
    /// the whole region on every call.
    #[must_use]
    pub fn from_rects(rects: &[IRect]) -> Self {
        Self::from_canonical(canonicalize_rects(rects))
    }

    /// Wrap rectangles that are already in canonical scanline order.
    fn from_canonical(rects: Vec<IRect>) -> Self {
        let bounds = bounds_of(&rects);
        Self { rects, bounds }
    }

    /// Replace the rectangles (already in canonical scanline order) and
    /// refresh the cached bounds.
    fn set_canonical(&mut self, rects: Vec<IRect>) {
        self.bounds = bounds_of(&rects);
        self.rects = rects;
    }

    /// The band (run of rects sharing one top/bottom) starting at `start`.
    fn band_from(&self, start: usize) -> Option<&[IRect]> {
        let tail = self.rects.get(start..)?;
        let top = tail.first()?.top;
        let len = tail.partition_point(|r| r.top == top);
        Some(&tail[..len])
    }

    /// Index of the first rect of the first band whose bottom is below `y`
    /// (that is, the band containing `y`, or else the next band down).
    fn first_band_below(&self, y: i32) -> usize {
        self.rects.partition_point(|r| r.bottom <= y)
    }

    /// Create a region from a floating-point rectangle (rounds outward).
    #[must_use]
    pub fn from_rect_f(rect: &Rect) -> Self {
        Self::from_rect(rect.round_out())
    }

    /// Returns true if the region is empty.
    #[inline]
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.rects.is_empty()
    }

    /// Returns true if the region is a single rectangle.
    #[inline]
    #[must_use]
    pub const fn is_rect(&self) -> bool {
        self.rects.len() == 1
    }

    /// Returns true if the region is complex (more than one rectangle).
    #[inline]
    #[must_use]
    pub const fn is_complex(&self) -> bool {
        self.rects.len() > 1
    }

    /// Returns the bounding rectangle of this region.
    ///
    /// The edges are the plain minimum/maximum over the region's rectangles
    /// (cached, so this is O(1)). A region whose extent exceeds `i32::MAX`
    /// therefore has bounds that [`IRect::is_empty`] reports as empty (such a
    /// span does not fit in an `i32`), while [`IRect::contains`] on them
    /// stays exact.
    #[inline]
    #[must_use]
    pub const fn bounds(&self) -> IRect {
        self.bounds
    }

    /// Returns the number of rectangles in the region.
    #[inline]
    #[must_use]
    pub const fn rect_count(&self) -> usize {
        self.rects.len()
    }

    /// Returns an iterator over the rectangles in the region.
    #[inline]
    pub fn iter(&self) -> impl Iterator<Item = IRect> + '_ {
        self.rects.iter().copied()
    }

    /// Returns the rectangles composing this region.
    #[inline]
    #[must_use]
    pub fn rects(&self) -> &[IRect] {
        &self.rects
    }

    /// Clear the region to empty.
    pub fn set_empty(&mut self) {
        self.rects.clear();
        self.bounds = IRect::empty();
    }

    /// Set the region to a single rectangle.
    pub fn set_rect(&mut self, rect: IRect) -> bool {
        if rect.is_empty() {
            self.set_empty();
            return false;
        }
        self.rects.clear();
        self.rects.push(rect);
        self.bounds = rect;
        true
    }

    /// Set the region to another region.
    pub fn set_region(&mut self, other: &Self) -> bool {
        self.rects.clone_from(&other.rects);
        self.bounds = other.bounds;
        !self.is_empty()
    }

    /// Returns true if the point is contained in the region.
    #[must_use]
    pub fn contains(&self, x: i32, y: i32) -> bool {
        if !self.bounds.contains(x, y) {
            return false;
        }
        // Binary search for the band containing `y`, then for the rect of
        // that band containing `x`.
        let Some(band) = self.band_from(self.first_band_below(y)) else {
            return false;
        };
        if band[0].top > y {
            return false;
        }
        let i = band.partition_point(|r| r.right <= x);
        band.get(i).is_some_and(|r| r.left <= x)
    }

    /// Returns true if the rectangle is completely contained in the region.
    #[must_use]
    pub fn contains_rect(&self, rect: &IRect) -> bool {
        // Matches `SkRegion::contains(const SkIRect&)`: an empty rect is
        // never contained.
        if rect.is_empty() || self.is_empty() {
            return false;
        }

        // Quick bounds check (edge comparisons: the bounds of a wide region
        // may span more than `i32::MAX`).
        let bounds = self.bounds;
        if rect.left < bounds.left
            || rect.top < bounds.top
            || rect.right > bounds.right
            || rect.bottom > bounds.bottom
        {
            return false;
        }

        // Walk the bands overlapping the query top to bottom: they must be
        // contiguous in y and each must cover the query's whole x-range.
        let mut y = rect.top;
        let mut idx = self.first_band_below(y);
        loop {
            let Some(band) = self.band_from(idx) else {
                return false;
            };
            if band[0].top > y {
                return false; // vertical gap
            }

            let mut covered = rect.left;
            let mut i = band.partition_point(|r| r.right <= covered);
            while covered < rect.right {
                match band.get(i) {
                    // Adjacent rects only occur where merging them would
                    // exceed `i32::MAX`; together they still cover the range.
                    Some(r) if r.left <= covered => {
                        covered = r.right;
                        i += 1;
                    }
                    _ => return false, // horizontal gap
                }
            }

            let bottom = band[0].bottom;
            if bottom >= rect.bottom {
                return true;
            }
            y = bottom;
            idx += band.len();
        }
    }

    /// Returns true if this region intersects with a rectangle.
    #[must_use]
    pub fn intersects_rect(&self, rect: &IRect) -> bool {
        if self.is_empty() || rect.is_empty() {
            return false;
        }
        if !edges_overlap(&self.bounds, rect) {
            return false;
        }
        // Only the bands overlapping the query's y-range are visited, and
        // within each the candidate rect is found by binary search.
        let mut idx = self.first_band_below(rect.top);
        while let Some(band) = self.band_from(idx) {
            if band[0].top >= rect.bottom {
                break;
            }
            let i = band.partition_point(|r| r.right <= rect.left);
            if band.get(i).is_some_and(|r| r.left < rect.right) {
                return true;
            }
            idx += band.len();
        }
        false
    }

    /// Returns true if this region intersects with another region.
    #[must_use]
    pub fn intersects_region(&self, other: &Self) -> bool {
        if self.is_empty() || other.is_empty() {
            return false;
        }
        if !edges_overlap(&self.bounds, &other.bounds) {
            return false;
        }
        // Probe the smaller region's rects against the larger one's bands.
        let (probe, target) = if self.rects.len() <= other.rects.len() {
            (self, other)
        } else {
            (other, self)
        };
        probe.rects.iter().any(|r| target.intersects_rect(r))
    }

    /// Translate the region by (dx, dy).
    pub fn translate(&mut self, dx: i32, dy: i32) {
        if self.rects.is_empty() {
            return;
        }
        for rect in &mut self.rects {
            *rect = rect.offset(dx, dy);
        }
        let fits =
            |edge: i32, delta: i32| i32::try_from(i64::from(edge) + i64::from(delta)).is_ok();
        let bounds = self.bounds;
        if fits(bounds.left, dx)
            && fits(bounds.right, dx)
            && fits(bounds.top, dy)
            && fits(bounds.bottom, dy)
        {
            // A plain shift keeps the canonical order.
            self.bounds = bounds.offset(dx, dy);
        } else {
            // `offset` saturated: rects pushed against the `i32` limits can
            // collapse (and are dropped) or become mergeable with their
            // neighbours, so restore the canonical form.
            let rects = canonicalize_rects(&self.rects);
            self.set_canonical(rects);
        }
    }

    /// Returns a translated copy of this region.
    #[must_use]
    pub fn translated(&self, dx: i32, dy: i32) -> Self {
        let mut result = self.clone();
        result.translate(dx, dy);
        result
    }

    /// Combine this region with a rectangle using the specified operation.
    pub fn op_rect(&mut self, rect: IRect, op: RegionOp) -> bool {
        let other = Self::from_rect(rect);
        self.op_region(&other, op)
    }

    /// Combine this region with another region using the specified operation.
    pub fn op_region(&mut self, other: &Self, op: RegionOp) -> bool {
        match op {
            RegionOp::Replace => self.set_region(other),
            RegionOp::Intersect => self.intersect(other),
            RegionOp::Union => self.union(other),
            RegionOp::Xor => self.xor(other),
            RegionOp::Difference => self.difference(other),
            RegionOp::ReverseDifference => {
                let mut temp = other.clone();
                temp.difference(self);
                *self = temp;
                !self.is_empty()
            }
        }
    }

    /// Intersect this region with another.
    fn intersect(&mut self, other: &Self) -> bool {
        if self.is_empty() || other.is_empty() {
            self.set_empty();
            return false;
        }

        // Quick bounds check
        if !edges_overlap(&self.bounds, &other.bounds) {
            self.set_empty();
            return false;
        }

        self.sweep(other, |a, b| a && b)
    }

    /// Union this region with another.
    fn union(&mut self, other: &Self) -> bool {
        if other.is_empty() {
            return !self.is_empty();
        }
        if self.is_empty() {
            return self.set_region(other);
        }

        self.sweep(other, |a, b| a || b)
    }

    /// XOR this region with another.
    fn xor(&mut self, other: &Self) -> bool {
        if other.is_empty() {
            return !self.is_empty();
        }
        if self.is_empty() {
            return self.set_region(other);
        }

        self.sweep(other, |a, b| a != b)
    }

    /// Subtract another region from this one.
    fn difference(&mut self, other: &Self) -> bool {
        if self.is_empty() || other.is_empty() {
            return !self.is_empty();
        }

        // Quick bounds check
        if !edges_overlap(&self.bounds, &other.bounds) {
            return !self.is_empty();
        }

        self.sweep(other, |a, b| a && !b)
    }

    /// Replace this region with `keep(in self, in other)` evaluated over the
    /// plane, by a band-wise sweep of the two canonical scanline lists.
    ///
    /// Both regions are walked top to bottom once; within each horizontal
    /// slab on which neither changes, their x-intervals are merged in one
    /// left-to-right pass. The cost is linear in the number of rectangles of
    /// the operands plus the result (like `SkRegion::Oper`), never their
    /// product. `keep(false, false)` must be `false`.
    ///
    /// Returns whether the result is non-empty.
    fn sweep(&mut self, other: &Self, keep: fn(bool, bool) -> bool) -> bool {
        let mut writer = BandWriter::with_capacity(self.rects.len() + other.rects.len());
        let mut merged: Vec<(i32, i32)> = Vec::new();
        let (mut ia, mut ib) = (0usize, 0usize);
        // Sweep position: everything above it has been emitted.
        let mut y = i64::MIN;

        loop {
            let band_a = self.band_from(ia);
            let band_b = other.band_from(ib);
            // Where each remaining band starts from the sweep position on.
            let start_of =
                |band: Option<&[IRect]>| band.map(|rects| i64::from(rects[0].top).max(y));
            let top = match (start_of(band_a), start_of(band_b)) {
                (None, None) => break,
                (Some(t), None) | (None, Some(t)) => t,
                (Some(ta), Some(tb)) => ta.min(tb),
            };
            // A band takes part in this slab if it has started by `top`.
            let (act_a, act_b) = (band_started(band_a, top), band_started(band_b, top));
            // The slab ends where an active band ends or a waiting one starts.
            let edge_of = |band: Option<&[IRect]>, is_active: bool| {
                band.map_or(i64::MAX, |rects| {
                    i64::from(if is_active {
                        rects[0].bottom
                    } else {
                        rects[0].top
                    })
                })
            };
            let bottom = edge_of(band_a, act_a.is_some()).min(edge_of(band_b, act_b.is_some()));

            merged.clear();
            merge_intervals(
                act_a.unwrap_or(&[]),
                act_b.unwrap_or(&[]),
                keep,
                &mut merged,
            );
            if !merged.is_empty()
                && let (Ok(top), Ok(bottom)) = (i32::try_from(top), i32::try_from(bottom))
            {
                writer.push_band(top, bottom, &merged);
            }

            y = bottom;
            if let Some(rects) = band_a
                && i64::from(rects[0].bottom) <= y
            {
                ia += rects.len();
            }
            if let Some(rects) = band_b
                && i64::from(rects[0].bottom) <= y
            {
                ib += rects.len();
            }
        }

        self.set_canonical(writer.finish());
        !self.is_empty()
    }
}

/// `band` if its top is at or above `top` (it has started), else `None`.
fn band_started(band: Option<&[IRect]>, top: i64) -> Option<&[IRect]> {
    band.filter(|rects| i64::from(rects[0].top) <= top)
}

/// Merge the x-intervals of two bands (each sorted and disjoint) into the
/// maximal runs on which `keep(in a, in b)` holds, appended to `out` (runs
/// wider than `i32::MAX` are cut by [`push_split_run`]).
fn merge_intervals(
    a: &[IRect],
    b: &[IRect],
    keep: fn(bool, bool) -> bool,
    out: &mut Vec<(i32, i32)>,
) {
    let (mut ia, mut ib) = (0usize, 0usize);
    // Everything left of `x` has been classified.
    let mut x = i64::MIN;
    let mut run: Option<(i32, i32)> = None;

    loop {
        let (ra, rb) = (a.get(ia), b.get(ib));
        if ra.is_none() && rb.is_none() {
            break;
        }
        let in_a = ra.is_some_and(|r| i64::from(r.left) <= x);
        let in_b = rb.is_some_and(|r| i64::from(r.left) <= x);
        // The next x at which membership of either operand changes.
        let edge_of = |rect: Option<&IRect>, inside: bool| {
            rect.map_or(i64::MAX, |r| {
                i64::from(if inside { r.right } else { r.left })
            })
        };
        let end = edge_of(ra, in_a).min(edge_of(rb, in_b));

        if keep(in_a, in_b)
            && end > x
            && let (Ok(left), Ok(right)) = (i32::try_from(x), i32::try_from(end))
        {
            run = match run {
                Some((start, stop)) if stop == left => Some((start, right)),
                Some(done) => {
                    push_split_run(out, done);
                    Some((left, right))
                }
                None => Some((left, right)),
            };
        }

        x = end;
        if ra.is_some_and(|r| i64::from(r.right) <= x) {
            ia += 1;
        }
        if rb.is_some_and(|r| i64::from(r.right) <= x) {
            ib += 1;
        }
    }

    if let Some(done) = run {
        push_split_run(out, done);
    }
}

/// Collects scanline bands, given top to bottom, into canonical rectangles:
/// a band whose x-intervals equal those of the band directly above it
/// extends that band instead of starting a new one (never beyond a height
/// of `i32::MAX`; see [`canonicalize_rects`]).
struct BandWriter {
    rects: Vec<IRect>,
    /// The band still open for extension.
    pending: Option<Band>,
}

impl BandWriter {
    fn with_capacity(capacity: usize) -> Self {
        Self {
            rects: Vec::with_capacity(capacity),
            pending: None,
        }
    }

    fn flush(rects: &mut Vec<IRect>, (top, bottom, intervals): &Band) {
        for &(l, r) in intervals {
            rects.push(IRect::new(l, *top, r, *bottom));
        }
    }

    /// Append the band `top..bottom` covering `intervals` (sorted, disjoint,
    /// non-empty).
    fn push_band(&mut self, band_top: i32, band_bottom: i32, intervals: &[(i32, i32)]) {
        match self.pending.as_mut() {
            Some((prev_top, prev_bottom, prev_intervals))
                if *prev_bottom == band_top && prev_intervals.as_slice() == intervals =>
            {
                if !span_fits(*prev_top, band_bottom) {
                    // The merged band would be taller than `i32::MAX`: cut it
                    // at a fixed offset from its top (at or below `band_top`,
                    // since the previous band fits), independent of where
                    // the input bands happen to meet.
                    let split = prev_top.saturating_add(i32::MAX);
                    for &(l, r) in prev_intervals.iter() {
                        self.rects.push(IRect::new(l, *prev_top, r, split));
                    }
                    *prev_top = split;
                }
                *prev_bottom = band_bottom;
            }
            Some(prev) => {
                Self::flush(&mut self.rects, prev);
                prev.0 = band_top;
                prev.1 = band_bottom;
                prev.2.clear();
                prev.2.extend_from_slice(intervals);
            }
            None => {
                self.pending = Some((band_top, band_bottom, intervals.to_vec()));
            }
        }
    }

    /// Close the open band (a vertical gap follows).
    fn break_band(&mut self) {
        if let Some(prev) = self.pending.take() {
            Self::flush(&mut self.rects, &prev);
        }
    }

    fn finish(mut self) -> Vec<IRect> {
        self.break_band();
        self.rects
    }
}

/// Bounding box of a rect list: the plain minimum/maximum of the edges, or
/// `IRect::empty()` for an empty list.
///
/// Not [`IRect::union`]: that discards an operand whose span exceeds
/// `i32::MAX`, which the running bounds of a wide region can do.
fn bounds_of(rects: &[IRect]) -> IRect {
    let Some((first, rest)) = rects.split_first() else {
        return IRect::empty();
    };
    let mut bounds = *first;
    for rect in rest {
        bounds.left = bounds.left.min(rect.left);
        bounds.top = bounds.top.min(rect.top);
        bounds.right = bounds.right.max(rect.right);
        bounds.bottom = bounds.bottom.max(rect.bottom);
    }
    bounds
}

/// True if two rectangles overlap, judged by their edges alone.
///
/// Unlike [`IRect::intersect`], this stays correct for region bounds whose
/// span exceeds `i32::MAX` (which [`IRect::is_empty`] reports as empty).
const fn edges_overlap(a: &IRect, b: &IRect) -> bool {
    a.left < b.right && b.left < a.right && a.top < b.bottom && b.top < a.bottom
}

/// True if `[start, end)` has a positive length that fits in an `i32`, i.e.
/// it can be one side of a rectangle [`IRect::is_empty`] accepts.
const fn span_fits(start: i32, end: i32) -> bool {
    let len = end as i64 - start as i64;
    len > 0 && len <= i32::MAX as i64
}

/// Append the x-run `[start, end)` to `out`, cut into consecutive pieces of
/// width `i32::MAX` (the last one shorter) when it is wider than that.
fn push_split_run(out: &mut Vec<(i32, i32)>, (mut start, end): (i32, i32)) {
    while i64::from(end) - i64::from(start) > i64::from(i32::MAX) {
        // Cannot saturate: `start + i32::MAX < end`.
        let split = start.saturating_add(i32::MAX);
        out.push((start, split));
        start = split;
    }
    out.push((start, end));
}

/// A horizontal scanline band: `(top, bottom, x-intervals)`, where each
/// x-interval is an inclusive-left/exclusive-right `(left, right)` pair.
type Band = (i32, i32, Vec<(i32, i32)>);

/// Canonicalize a list of rectangles into scanline form.
///
/// Returns a minimal list of non-overlapping rectangles whose union equals
/// the union of the input rectangles.  The algorithm works in three passes:
///
/// 1. Collect all unique horizontal y-edges from the input rects.
/// 2. For each consecutive pair of y-edges (a "band"), collect the
///    x-intervals contributed by every input rect that spans the full band
///    height, then merge overlapping/adjacent intervals into a sorted,
///    non-overlapping list.
/// 3. Attempt to extend the previous output band downward when the current
///    band has an identical x-interval list, eliminating redundant splits.
///
/// The result is equivalent to Skia's canonical `SkRegion` scanline format,
/// with one exception: intervals and bands are never merged into a rectangle
/// whose width or height would exceed `i32::MAX`. [`IRect::is_empty`] reports
/// such a rectangle as empty, so it would be dropped by the next operation;
/// the coverage is kept as adjacent rectangles instead. An over-long run is
/// cut every `i32::MAX` units from its own start, so the form stays unique:
/// two regions with the same coverage have the same rectangles.
fn canonicalize_rects(input: &[IRect]) -> Vec<IRect> {
    // Sweep top to bottom over the non-empty rects, keeping only the rects
    // that span the current band in `active`. For spans that are already
    // y-sorted and x-disjoint the active set stays as small as one scanline,
    // so the whole pass is O(n log n).
    let mut pending: Vec<IRect> = input.iter().copied().filter(|r| !r.is_empty()).collect();
    if pending.is_empty() {
        return Vec::new();
    }
    pending.sort_by_key(|r| r.top);

    // Collect all unique y-edges.
    let mut y_edges: Vec<i32> = Vec::with_capacity(pending.len() * 2);
    for r in &pending {
        y_edges.push(r.top);
        y_edges.push(r.bottom);
    }
    y_edges.sort_unstable();
    y_edges.dedup();

    let mut writer = BandWriter::with_capacity(pending.len());

    // Reusable buffers - allocate once, clear per-band.
    let mut active: Vec<IRect> = Vec::new();
    let mut next_pending = 0;
    let mut intervals: Vec<(i32, i32)> = Vec::new();
    let mut merged: Vec<(i32, i32)> = Vec::new();

    for window in y_edges.windows(2) {
        let band_top = window[0];
        let band_bottom = window[1];

        // Every rect edge is a band edge, so a rect that starts at or above
        // `band_top` and ends below it spans the whole band.
        active.retain(|r| r.bottom > band_top);
        while let Some(r) = pending.get(next_pending) {
            if r.top > band_top {
                break;
            }
            active.push(*r);
            next_pending += 1;
        }

        intervals.clear();
        intervals.extend(active.iter().map(|r| (r.left, r.right)));

        if intervals.is_empty() {
            writer.break_band();
            continue;
        }

        intervals.sort_unstable_by_key(|&(l, _)| l);
        // Merge overlapping/adjacent intervals into maximal runs; a run wider
        // than `i32::MAX` is then cut at fixed offsets from its own start, so
        // the pieces depend only on the coverage, not on the input rects.
        merged.clear();
        let mut cur = intervals[0];
        for &(l, r) in &intervals[1..] {
            if l <= cur.1 {
                cur.1 = cur.1.max(r);
            } else {
                push_split_run(&mut merged, cur);
                cur = (l, r);
            }
        }
        push_split_run(&mut merged, cur);

        // Extends the previous band downward when the x-intervals match.
        writer.push_band(band_top, band_bottom, &merged);
    }

    writer.finish()
}

/// Iterator over the rectangles in a region.
pub struct RegionIter<'a> {
    region: &'a Region,
    index: usize,
}

impl<'a> Iterator for RegionIter<'a> {
    type Item = &'a IRect;

    fn next(&mut self) -> Option<Self::Item> {
        if self.index < self.region.rects.len() {
            let rect = &self.region.rects[self.index];
            self.index += 1;
            Some(rect)
        } else {
            None
        }
    }

    fn size_hint(&self) -> (usize, Option<usize>) {
        let remaining = self.region.rects.len() - self.index;
        (remaining, Some(remaining))
    }
}

impl ExactSizeIterator for RegionIter<'_> {}

impl<'a> IntoIterator for &'a Region {
    type Item = &'a IRect;
    type IntoIter = RegionIter<'a>;

    fn into_iter(self) -> Self::IntoIter {
        RegionIter {
            region: self,
            index: 0,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Point-by-point reference for the region covered by `rects`.
    fn brute_contains(rects: &[IRect], x: i32, y: i32) -> bool {
        rects.iter().any(|r| r.contains(x, y))
    }

    proptest::proptest! {
        #[test]
        fn prop_from_rects_equals_repeated_union(
            raw in proptest::collection::vec((-20i32..20, -20i32..20, 0i32..12, 0i32..12), 0..12),
            query in (-22i32..30, -22i32..30, 0i32..10, 0i32..10),
        ) {
            let rects: Vec<IRect> = raw
                .iter()
                .map(|&(x, y, w, h)| IRect::from_xywh(x, y, w, h))
                .collect();
            let built = Region::from_rects(&rects);

            let mut unioned = Region::new();
            for r in &rects {
                unioned.op_rect(*r, RegionOp::Union);
            }
            proptest::prop_assert_eq!(&built, &unioned);
            proptest::prop_assert_eq!(built.bounds(), unioned.bounds());

            // Queries agree with a brute-force evaluation of the input rects.
            let mut covered = 0;
            for y in -22..34 {
                for x in -22..34 {
                    let expected = brute_contains(&rects, x, y);
                    covered += i32::from(expected);
                    proptest::prop_assert_eq!(built.contains(x, y), expected, "({}, {})", x, y);
                }
            }
            proptest::prop_assert_eq!(built.is_empty(), covered == 0);

            let q = IRect::from_xywh(query.0, query.1, query.2, query.3);
            let mut all = !q.is_empty();
            let mut any = false;
            for y in q.top..q.bottom {
                for x in q.left..q.right {
                    let inside = brute_contains(&rects, x, y);
                    all &= inside;
                    any |= inside;
                }
            }
            proptest::prop_assert_eq!(built.contains_rect(&q), all, "contains_rect {:?}", q);
            proptest::prop_assert_eq!(built.intersects_rect(&q), any, "intersects_rect {:?}", q);
            proptest::prop_assert_eq!(
                built.intersects_region(&Region::from_rect(q)),
                any,
                "intersects_region {:?}",
                q
            );
        }
    }

    #[test]
    fn test_from_rects_canonicalizes_and_ignores_empty_rects() {
        assert!(Region::from_rects(&[]).is_empty());
        assert_eq!(Region::from_rects(&[]), Region::new());
        assert!(Region::from_rects(&[IRect::new(5, 5, 5, 9), IRect::empty()]).is_empty());

        // Unsorted, overlapping and adjacent input collapses to one rect.
        let region = Region::from_rects(&[
            IRect::new(10, 10, 20, 20),
            IRect::new(0, 0, 20, 10),
            IRect::new(3, 3, 3, 30),
            IRect::new(0, 10, 12, 20),
        ]);
        assert_eq!(region.rects(), &[IRect::new(0, 0, 20, 20)]);
        assert_eq!(region.bounds(), IRect::new(0, 0, 20, 20));

        // Two spans per scanline stay two columns after band merging.
        let spans: Vec<IRect> = (0..10)
            .flat_map(|y| [IRect::new(0, y, 4, y + 1), IRect::new(8, y, 12, y + 1)])
            .collect();
        let columns = Region::from_rects(&spans);
        assert_eq!(
            columns.rects(),
            &[IRect::new(0, 0, 4, 10), IRect::new(8, 0, 12, 10)]
        );
        assert_eq!(columns.bounds(), IRect::new(0, 0, 12, 10));
    }

    #[test]
    fn test_cached_bounds_follow_every_mutator() {
        let mut region = Region::from_rect(IRect::new(0, 0, 10, 10));
        region.op_rect(IRect::new(20, 20, 30, 30), RegionOp::Union);
        assert_eq!(region.bounds(), IRect::new(0, 0, 30, 30));
        region.translate(5, -5);
        assert_eq!(region.bounds(), IRect::new(5, -5, 35, 25));
        assert!(region.contains(6, -4));
        region.op_rect(IRect::new(0, 0, 100, 100), RegionOp::Difference);
        assert_eq!(region.bounds(), IRect::new(5, -5, 15, 0));
        region.op_rect(IRect::new(40, 40, 50, 50), RegionOp::Xor);
        assert_eq!(region.bounds(), IRect::new(5, -5, 50, 50));
        region.op_rect(IRect::new(0, 0, 45, 45), RegionOp::ReverseDifference);
        assert_eq!(region.bounds(), IRect::new(0, 0, 45, 45));
        region.op_rect(IRect::new(30, 30, 60, 60), RegionOp::Intersect);
        assert_eq!(region.bounds(), IRect::new(30, 30, 45, 45));
        assert_eq!(region.rect_count(), 2);

        let mut copy = Region::new();
        copy.set_region(&region);
        assert_eq!(copy.bounds(), region.bounds());
        assert_eq!(copy, region);
        copy.set_rect(IRect::new(1, 2, 3, 4));
        assert_eq!(copy.bounds(), IRect::new(1, 2, 3, 4));
        copy.set_empty();
        assert_eq!(copy.bounds(), IRect::empty());
        assert_eq!(copy, Region::default());

        // A saturating translate drops collapsed rects and keeps the bounds exact.
        let mut edge = Region::from_rects(&[
            IRect::new(0, 0, 10, 10),
            IRect::new(i32::MAX - 5, 20, i32::MAX, 30),
        ]);
        edge.translate(10, 0);
        assert_eq!(edge.rects(), &[IRect::new(10, 0, 20, 10)]);
        assert_eq!(edge.bounds(), IRect::new(10, 0, 20, 10));
        // Translating an empty region leaves it equal to a new one.
        let mut empty = Region::new();
        empty.translate(7, 7);
        assert_eq!(empty, Region::new());
    }

    #[test]
    fn test_scanline_region_build_and_queries_are_fast() {
        // One span per row with a different extent on every row, so no two
        // bands merge: 2000 bands. Then 100 000 point queries.
        let rows = 2000;
        let spans: Vec<IRect> = (0..rows)
            .map(|y| IRect::new(y % 7, y, 500 + (y % 13), y + 1))
            .collect();

        let start = std::time::Instant::now();
        let region = Region::from_rects(&spans);
        assert_eq!(region.rect_count(), 2000);
        assert_eq!(region.bounds(), IRect::new(0, 0, 512, rows));

        let mut hits = 0u32;
        let mut expected_hits = 0u32;
        for i in 0..100_000i32 {
            let x = (i * 37) % 600;
            let y = (i * 101) % (rows + 100);
            let expected = y < rows && x >= y % 7 && x < 500 + (y % 13);
            expected_hits += u32::from(expected);
            hits += u32::from(region.contains(x, y));
        }
        assert_eq!(hits, expected_hits);
        assert!(hits > 50_000, "most probes land inside: {hits}");
        assert!(region.contains_rect(&IRect::new(6, 0, 500, rows)));
        assert!(!region.contains_rect(&IRect::new(5, 0, 500, rows)));
        assert!(region.intersects_rect(&IRect::new(505, 0, 600, rows)));
        assert!(!region.intersects_rect(&IRect::new(512, 0, 600, rows)));

        let elapsed = start.elapsed();
        assert!(
            elapsed < crate::time_bound(2),
            "region build + queries took {elapsed:?}"
        );
    }

    #[test]
    fn test_wide_region_bounds_cover_every_rect() {
        // Three valid rects whose combined extent exceeds i32::MAX.
        let mut region = Region::from_rect(IRect::new(i32::MIN, 0, i32::MIN + 10, 10));
        region.op_rect(IRect::new(0, 0, 10, 10), RegionOp::Union);
        region.op_rect(IRect::new(i32::MAX - 10, 0, i32::MAX, 10), RegionOp::Union);

        assert_eq!(region.rect_count(), 3);
        assert_eq!(region.bounds(), IRect::new(i32::MIN, 0, i32::MAX, 10));
        assert!(region.contains(5, 5));
        assert!(region.contains(i32::MIN + 5, 5));
        assert!(region.contains(i32::MAX - 5, 5));
        assert!(region.intersects_rect(&IRect::new(0, 0, 10, 10)));
        assert!(region.contains_rect(&IRect::new(2, 2, 8, 8)));
        assert!(region.intersects_region(&Region::from_rect(IRect::new(5, 5, 20, 20))));

        // Intersecting must keep the middle rect instead of emptying the region.
        let mut clipped = region.clone();
        assert!(clipped.op_rect(IRect::new(0, 0, 10, 10), RegionOp::Intersect));
        assert_eq!(clipped.rects(), &[IRect::new(0, 0, 10, 10)]);

        // Subtracting must reach the middle rect too.
        let mut cut = region;
        cut.op_rect(IRect::new(0, 0, 10, 10), RegionOp::Difference);
        assert_eq!(cut.rect_count(), 2);
        assert!(!cut.contains(5, 5));
    }

    #[test]
    fn test_wide_region_adjacent_rects_keep_their_coverage() {
        // Adjacent intervals whose merged span would exceed i32::MAX stay as
        // two valid rects rather than one rect `is_empty()` rejects.
        let mut region = Region::from_rect(IRect::new(i32::MIN + 1, 0, 0, 10));
        region.op_rect(IRect::new(0, 0, i32::MAX, 10), RegionOp::Union);
        assert_eq!(
            region.rects(),
            &[
                IRect::new(i32::MIN + 1, 0, 0, 10),
                IRect::new(0, 0, i32::MAX, 10)
            ]
        );

        // A later op re-canonicalizes: the coverage must survive it.
        region.op_rect(IRect::new(0, 20, 5, 25), RegionOp::Union);
        assert_eq!(region.rect_count(), 3);
        assert!(region.rects().iter().all(|r| !r.is_empty()));
        assert!(region.contains(-5, 5));
        assert!(region.contains(5, 5));
        assert!(region.contains(i32::MAX - 1, 9));
        assert!(region.contains(2, 22));

        // Overlapping (not just adjacent) intervals split without overlap.
        let mut overlap = Region::from_rect(IRect::new(-2_000_000_000, 0, 100, 10));
        overlap.op_rect(IRect::new(-100, 0, 2_000_000_000, 10), RegionOp::Union);
        // (Cut `i32::MAX` from the run's start, wherever the inputs met.)
        let cut = -2_000_000_000 + i32::MAX;
        assert_eq!(
            overlap.rects(),
            &[
                IRect::new(-2_000_000_000, 0, cut, 10),
                IRect::new(cut, 0, 2_000_000_000, 10)
            ]
        );

        // The same holds vertically: bands are not merged past i32::MAX.
        let mut tall = Region::from_rect(IRect::new(0, i32::MIN + 1, 10, 0));
        tall.op_rect(IRect::new(0, 0, 10, i32::MAX), RegionOp::Union);
        assert_eq!(tall.rect_count(), 2);
        tall.op_rect(IRect::new(20, 0, 25, 5), RegionOp::Union);
        assert!(tall.contains(5, -5));
        assert!(tall.contains(5, i32::MAX - 1));
    }

    #[test]
    fn test_wide_regions_with_equal_coverage_compare_equal() {
        // The same over-wide row built from rects that meet in different
        // places (and in a different order) is the same region.
        let row = |pieces: &[(i32, i32)]| {
            let rects: Vec<IRect> = pieces
                .iter()
                .map(|&(l, r)| IRect::new(l, 0, r, 10))
                .collect();
            Region::from_rects(&rects)
        };
        let a = row(&[(-2_000_000_000, 100), (-100, 2_000_000_000)]);
        let b = row(&[(-5, 2_000_000_000), (-2_000_000_000, -5)]);
        let c = row(&[
            (1_000_000_000, 2_000_000_000),
            (-2_000_000_000, -1_000_000_000),
            (-1_000_000_000, 1_000_000_000),
        ]);
        assert_eq!(a, b);
        assert_eq!(a, c);
        assert_eq!(a.rect_count(), 2);
        assert!(a.rects().iter().all(|r| !r.is_empty()));
        let mut unioned = Region::from_rect(IRect::new(-5, 0, 2_000_000_000, 10));
        unioned.op_rect(IRect::new(-2_000_000_000, 0, -5, 10), RegionOp::Union);
        assert_eq!(a, unioned);
        // The full i32 range needs three pieces.
        let full = row(&[(5, i32::MAX), (i32::MIN, -5), (-5, 5)]);
        assert_eq!(full.rect_count(), 3);
        assert_eq!(full, row(&[(i32::MIN, -7), (-7, 1), (1, i32::MAX)]));
        assert!(full.contains(i32::MIN, 5) && full.contains(i32::MAX - 1, 5));
        assert!(full.contains_rect(&IRect::new(-1_000_000_000, 0, 1_000_000_000, 10)));

        // The same vertically.
        let column = |pieces: &[(i32, i32)]| {
            let rects: Vec<IRect> = pieces
                .iter()
                .map(|&(t, b)| IRect::new(0, t, 10, b))
                .collect();
            Region::from_rects(&rects)
        };
        let a = column(&[(-2_000_000_000, 100), (100, 2_000_000_000)]);
        let b = column(&[(-5, 2_000_000_000), (-2_000_000_000, -5)]);
        let c = column(&[
            (-2_000_000_000, -1_500_000_000),
            (500_000_000, 2_000_000_000),
            (-1_500_000_000, 500_000_000),
        ]);
        assert_eq!(a, b);
        assert_eq!(a, c);
        assert_eq!(a.rect_count(), 2);
        assert!(a.rects().iter().all(|r| !r.is_empty()));
        assert!(a.contains(5, -2_000_000_000) && a.contains(5, 1_999_999_999));
        assert!(a.contains_rect(&IRect::new(0, -1_000_000_000, 10, 1_000_000_000)));
        assert!(!a.contains(5, 2_000_000_000));
    }

    #[test]
    fn test_empty_region() {
        let region = Region::new();
        assert!(region.is_empty());
        assert!(!region.is_rect());
        assert!(!region.is_complex());
    }

    #[test]
    fn test_rect_region() {
        let rect = IRect::new(10, 20, 100, 200);
        let region = Region::from_rect(rect);
        assert!(!region.is_empty());
        assert!(region.is_rect());
        assert!(!region.is_complex());
        assert_eq!(region.bounds(), rect);
    }

    #[test]
    fn test_contains_point() {
        let region = Region::from_rect(IRect::new(0, 0, 100, 100));
        assert!(region.contains(50, 50));
        assert!(region.contains(0, 0));
        assert!(!region.contains(100, 100)); // Exclusive
        assert!(!region.contains(-1, 50));
    }

    #[test]
    fn test_translate() {
        let mut region = Region::from_rect(IRect::new(0, 0, 100, 100));
        region.translate(50, 50);
        assert_eq!(region.bounds(), IRect::new(50, 50, 150, 150));
    }

    #[test]
    fn test_intersect() {
        let mut region = Region::from_rect(IRect::new(0, 0, 100, 100));
        region.op_rect(IRect::new(50, 50, 150, 150), RegionOp::Intersect);
        assert_eq!(region.bounds(), IRect::new(50, 50, 100, 100));
    }

    #[test]
    fn test_union() {
        let mut region = Region::from_rect(IRect::new(0, 0, 50, 50));
        region.op_rect(IRect::new(50, 50, 100, 100), RegionOp::Union);
        assert_eq!(region.bounds(), IRect::new(0, 0, 100, 100));
        assert!(region.is_complex());
    }

    #[test]
    fn test_difference() {
        let mut region = Region::from_rect(IRect::new(0, 0, 100, 100));
        region.op_rect(IRect::new(25, 25, 75, 75), RegionOp::Difference);
        assert!(!region.is_empty());
        assert!(region.is_complex());
        // Should have 4 fragments around the hole
        assert_eq!(region.rect_count(), 4);
    }

    #[test]
    fn test_region_contains_rect_spanning_two_components() {
        // Build a complex region from two adjacent rectangles
        // [0,0,10,10] and [10,0,20,10] - together they form [0,0,20,10]
        let mut region = Region::from_rect(IRect::new(0, 0, 10, 10));
        let other = Region::from_rect(IRect::new(10, 0, 20, 10));
        region.op_region(&other, RegionOp::Union);

        // A query rect [5,2,15,8] is contained by the union but not by
        // either individual rect
        let query = IRect::new(5, 2, 15, 8);
        assert!(
            region.contains_rect(&query),
            "Region should contain rect spanning multiple components"
        );
    }

    #[test]
    fn test_region_contains_rect_truly_outside() {
        let region = Region::from_rect(IRect::new(0, 0, 10, 10));
        let query = IRect::new(20, 20, 30, 30);
        assert!(!region.contains_rect(&query));
    }

    #[test]
    fn test_region_contains_rect_partial_overlap_not_contained() {
        let region = Region::from_rect(IRect::new(0, 0, 10, 10));
        let query = IRect::new(5, 5, 15, 15); // half outside
        assert!(!region.contains_rect(&query));
    }

    #[test]
    fn test_region_union_merges_adjacent_horizontal() {
        // [0,0,10,10] union [10,0,20,10] should produce a single rect [0,0,20,10]
        let mut region = Region::from_rect(IRect::new(0, 0, 10, 10));
        let other = Region::from_rect(IRect::new(10, 0, 20, 10));
        region.op_region(&other, RegionOp::Union);

        let rects = region.rects();
        assert_eq!(rects.len(), 1, "Adjacent horizontal rects should merge");
        assert_eq!(rects[0], IRect::new(0, 0, 20, 10));
    }

    #[test]
    fn test_region_union_merges_overlapping() {
        // [0,0,10,10] union [5,0,15,10] should produce [0,0,15,10]
        let mut region = Region::from_rect(IRect::new(0, 0, 10, 10));
        let other = Region::from_rect(IRect::new(5, 0, 15, 10));
        region.op_region(&other, RegionOp::Union);

        let rects = region.rects();
        assert_eq!(rects.len(), 1, "Overlapping rects should merge");
        assert_eq!(rects[0], IRect::new(0, 0, 15, 10));
    }

    #[test]
    fn test_region_union_disjoint_keeps_both() {
        // [0,0,10,10] union [20,20,30,30] should keep both
        let mut region = Region::from_rect(IRect::new(0, 0, 10, 10));
        let other = Region::from_rect(IRect::new(20, 20, 30, 30));
        region.op_region(&other, RegionOp::Union);

        let rects = region.rects();
        assert_eq!(rects.len(), 2, "Disjoint rects should not merge");
    }

    #[test]
    fn test_region_union_repeated_does_not_grow_unboundedly() {
        let mut region = Region::from_rect(IRect::new(0, 0, 10, 10));
        let other = Region::from_rect(IRect::new(0, 0, 10, 10));

        for _ in 0..100 {
            region.op_region(&other, RegionOp::Union);
        }

        let rects = region.rects();
        assert_eq!(
            rects.len(),
            1,
            "Repeated union with same rect should stay at 1"
        );
    }

    #[test]
    fn test_region_union_repeated_disjoint_grows_linearly() {
        let mut region = Region::new();
        for i in 0..50 {
            let other = Region::from_rect(IRect::new(i * 20, 0, i * 20 + 10, 10));
            region.op_region(&other, RegionOp::Union);
        }
        let rects = region.rects();
        assert_eq!(rects.len(), 50, "50 disjoint rects should remain 50 rects");
    }

    // --- Conformance regression tests (Task 1) ---

    #[test]
    fn test_difference_canonicalizes_scanline_order() {
        let mut region = Region::from_rect(IRect::new(0, 0, 100, 100));
        region.op_rect(IRect::new(25, 25, 75, 75), RegionOp::Difference);

        // Iteration must be in strict top-to-bottom scanline order.
        let rects: Vec<_> = region.iter().collect();
        assert_eq!(rects.len(), 4);
        for w in rects.windows(2) {
            assert!(w[0].top <= w[1].top, "rects must be in scanline order");
        }

        // The same frame built purely from unions must compare equal, proving
        // difference canonicalizes to the same representation.
        let mut frame = Region::from_rect(IRect::new(0, 0, 100, 25));
        frame.op_rect(IRect::new(0, 25, 25, 75), RegionOp::Union);
        frame.op_rect(IRect::new(75, 25, 100, 75), RegionOp::Union);
        frame.op_rect(IRect::new(0, 75, 100, 100), RegionOp::Union);
        assert_eq!(region, frame, "difference must canonicalize like union");
    }

    #[test]
    fn test_intersect_canonicalizes_scanline_order() {
        // A complex region (two vertically disjoint rects) intersected with a
        // spanning rect must yield canonical, scanline-ordered output.
        let mut region = Region::from_rect(IRect::new(0, 0, 10, 10));
        region.op_rect(IRect::new(0, 20, 10, 30), RegionOp::Union);
        region.op_rect(IRect::new(0, 0, 10, 30), RegionOp::Intersect);

        let rects: Vec<_> = region.iter().collect();
        assert_eq!(
            rects,
            vec![IRect::new(0, 0, 10, 10), IRect::new(0, 20, 10, 30)]
        );
    }

    #[test]
    fn test_intersect_merges_to_single_rect() {
        // Two adjacent rects whose intersection with a band should merge into a
        // single canonical rect (is_rect true, rect_count 1).
        let mut region = Region::from_rect(IRect::new(0, 0, 10, 10));
        region.op_rect(IRect::new(0, 10, 10, 20), RegionOp::Union);
        // Region is now the single merged rect [0,0,10,20].
        region.op_rect(IRect::new(0, 0, 10, 20), RegionOp::Intersect);
        assert!(region.is_rect(), "intersection should be a single rect");
        assert_eq!(region.rect_count(), 1);
        assert_eq!(region.bounds(), IRect::new(0, 0, 10, 20));
    }

    #[test]
    fn test_contains_rect_empty_is_false() {
        assert!(!Region::new().contains_rect(&IRect::empty()));
        let region = Region::from_rect(IRect::new(0, 0, 10, 10));
        assert!(!region.contains_rect(&IRect::empty()));
        assert!(region.contains_rect(&IRect::new(1, 1, 5, 5)));
    }

    #[test]
    fn test_translate_saturates_and_drops_collapsed_rects() {
        let mut region = Region::from_rect(IRect::new(0, 0, 10, 10));
        region.translate(i32::MAX, 0);
        assert!(region.is_empty());
    }

    /// Deterministic xorshift generator for the differential tests.
    struct XorShift(u64);

    impl XorShift {
        fn below(&mut self, bound: u32) -> i32 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            i32::try_from(self.0 % u64::from(bound)).unwrap()
        }
    }

    /// Every op, chained at random, agrees with a bitmap model: point
    /// containment, the returned non-empty flag, the canonical form, and the
    /// rect queries.
    #[test]
    fn test_ops_match_bitmap_model() {
        const N: i32 = 40;
        const OPS: [RegionOp; 6] = [
            RegionOp::Difference,
            RegionOp::Intersect,
            RegionOp::Union,
            RegionOp::Xor,
            RegionOp::ReverseDifference,
            RegionOp::Replace,
        ];
        let cell = |x: i32, y: i32| usize::try_from(y * N + x).unwrap();
        let random_rect = |rng: &mut XorShift| {
            let (l, t) = (rng.below(24), rng.below(24));
            IRect::new(l, t, l + rng.below(10), t + rng.below(10))
        };
        let mut rng = XorShift(0x9E37_79B9_7F4A_7C15);

        for chain in 0..3000 {
            let mut region = Region::new();
            let mut model = vec![false; cell(0, N)];
            for _ in 0..=rng.below(6) {
                let rects: Vec<IRect> = (0..=rng.below(3)).map(|_| random_rect(&mut rng)).collect();
                let other = Region::from_rects(&rects);
                let mut other_model = vec![false; model.len()];
                for r in &rects {
                    for y in r.top..r.bottom {
                        for x in r.left..r.right {
                            other_model[cell(x, y)] = true;
                        }
                    }
                }
                let op = OPS[usize::try_from(rng.below(6)).unwrap()];
                let non_empty = region.op_region(&other, op);
                for (m, &o) in model.iter_mut().zip(&other_model) {
                    *m = match op {
                        RegionOp::Difference => *m && !o,
                        RegionOp::Intersect => *m && o,
                        RegionOp::Union => *m || o,
                        RegionOp::Xor => *m != o,
                        RegionOp::ReverseDifference => o && !*m,
                        RegionOp::Replace => o,
                    };
                }

                assert_eq!(non_empty, model.contains(&true), "chain {chain} {op:?}");
                let mut pixels = Vec::new();
                for y in 0..N {
                    for x in 0..N {
                        assert_eq!(
                            region.contains(x, y),
                            model[cell(x, y)],
                            "chain {chain} {op:?} at ({x}, {y})"
                        );
                        if model[cell(x, y)] {
                            pixels.push(IRect::new(x, y, x + 1, y + 1));
                        }
                    }
                }
                assert_eq!(
                    region,
                    Region::from_rects(&pixels),
                    "chain {chain} {op:?}: not canonical"
                );

                let query = random_rect(&mut rng);
                let (mut all, mut any) = (!query.is_empty(), false);
                for y in query.top..query.bottom {
                    for x in query.left..query.right {
                        let inside = model[cell(x, y)];
                        all &= inside;
                        any |= inside;
                    }
                }
                assert_eq!(region.contains_rect(&query), all, "chain {chain}");
                assert_eq!(region.intersects_rect(&query), any, "chain {chain}");
            }
        }
    }

    /// Two regions of 100,000 rects each (45-degree hatches, one span per
    /// stripe per row) combine in time linear in their size. The pairwise
    /// algorithm this replaces needed 10^10 rect tests here.
    #[test]
    fn test_ops_on_large_regions_are_linear() {
        let hatch = |slant: i32| {
            let mut rects = Vec::new();
            for y in 0..1000 {
                for stripe in 0..100 {
                    let x = stripe * 10 + slant * y;
                    rects.push(IRect::new(x, y, x + 3, y + 1));
                }
            }
            Region::from_rects(&rects)
        };
        let (a, b) = (hatch(1), hatch(-1));
        assert_eq!(a.rect_count(), 100_000);

        let start = std::time::Instant::now();
        for op in [
            RegionOp::Intersect,
            RegionOp::Difference,
            RegionOp::Union,
            RegionOp::Xor,
            RegionOp::ReverseDifference,
        ] {
            let mut r = a.clone();
            r.op_region(&b, op);
            // Spot-check the result against the operands.
            for (x, y) in [
                (0, 0),
                (3, 1),
                (497, 500),
                (500, 500),
                (-200, 300),
                (1500, 700),
            ] {
                let (in_a, in_b) = (a.contains(x, y), b.contains(x, y));
                let expected = match op {
                    RegionOp::Intersect => in_a && in_b,
                    RegionOp::Difference => in_a && !in_b,
                    RegionOp::Union => in_a || in_b,
                    RegionOp::Xor => in_a != in_b,
                    _ => in_b && !in_a,
                };
                assert_eq!(r.contains(x, y), expected, "{op:?} at ({x}, {y})");
            }
        }
        assert!(
            start.elapsed() < crate::time_bound(5),
            "region ops took {:?}",
            start.elapsed()
        );
    }
}
