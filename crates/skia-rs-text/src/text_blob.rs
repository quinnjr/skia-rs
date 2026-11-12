//! `TextBlob` for positioned text runs.
//!
//! A `TextBlob` contains a sequence of positioned glyphs that can be drawn efficiently.

use crate::font::Font;
use skia_rs_core::{Point, Rect, Scalar};
use std::sync::Arc;
use std::sync::atomic::{AtomicU32, Ordering};

/// Monotonic source of `TextBlob` unique ids, mirroring Skia's
/// `SkTextBlob::fUniqueID` (a process-wide atomic counter). Ids start at 1
/// so 0 can stand for "no id".
static NEXT_BLOB_ID: AtomicU32 = AtomicU32::new(1);

#[inline]
fn next_blob_id() -> u32 {
    NEXT_BLOB_ID.fetch_add(1, Ordering::Relaxed)
}

/// A run of glyphs with the same font.
#[derive(Debug, Clone)]
pub struct GlyphRun {
    /// Glyph IDs.
    pub glyphs: Vec<u16>,
    /// Glyph positions (relative to run origin).
    pub positions: Vec<Point>,
    /// The font for this run.
    pub font: Font,
    /// Origin of the run.
    pub origin: Point,
}

impl GlyphRun {
    /// Create a new glyph run.
    #[must_use]
    pub const fn new(font: Font, glyphs: Vec<u16>, positions: Vec<Point>, origin: Point) -> Self {
        Self {
            glyphs,
            positions,
            font,
            origin,
        }
    }

    /// Get the bounds of this run.
    ///
    /// The vertical extent uses the font's conservative bbox-based
    /// `top`/`bottom` metrics (Skia's `fTop`/`fBottom`, derived from the
    /// font's global bounding box), not the tighter ascent/descent — this
    /// matches `SkTextBlob`'s run bounds, which must contain every glyph's
    /// ink. Both are offset by each glyph's own `y` position, so runs with
    /// per-glyph vertical placement (e.g. the multi-line runs emitted by
    /// `Paragraph::to_text_blob`) are fully covered. The horizontal extent
    /// spans every glyph position with the right edge extended by the
    /// actual per-glyph advance from `hmtx`.
    ///
    /// Glyphs with a non-finite position are ignored, and the result is
    /// always finite ([`Rect::EMPTY`] when no glyph has a finite
    /// position).
    #[must_use]
    pub fn bounds(&self) -> Rect {
        self.extent().unwrap_or(Rect::EMPTY)
    }

    /// [`Self::bounds`], or `None` for a run without any glyph at a
    /// finite position. A run of zero-advance glyphs has an extent of
    /// zero width, which is still where its ink is.
    fn extent(&self) -> Option<Rect> {
        let metrics = self.font.metrics();
        let mut budget = self.font.work_budget();
        // left, right, lowest y, highest y
        let mut extent: Option<(Scalar, Scalar, Scalar, Scalar)> = None;
        for (i, pos) in self.positions.iter().enumerate() {
            if !(pos.x.is_finite() && pos.y.is_finite()) {
                continue;
            }
            let x = self.origin.x + pos.x;
            let advance = self.glyphs.get(i).map_or_else(
                || self.font.size() * 0.5,
                |&g| self.font.glyph_advance_with_budget(g, &mut budget),
            );
            let end = if advance.is_finite() { x + advance } else { x };
            let (lo, hi) = (x.min(end), x.max(end));
            extent = Some(extent.map_or((lo, hi, pos.y, pos.y), |(l, r, t, b)| {
                (l.min(lo), r.max(hi), t.min(pos.y), b.max(pos.y))
            }));
        }
        let (left, right, min_y, max_y) = extent?;
        let top = self.origin.y + min_y + metrics.top;
        let bottom = self.origin.y + max_y + metrics.bottom;
        Some(crate::font::finite_rect(Rect::new(
            left, top, right, bottom,
        )))
    }
}

/// A positioned collection of text runs.
///
/// Corresponds to Skia's `SkTextBlob`.
#[derive(Debug, Clone)]
pub struct TextBlob {
    /// The glyph runs.
    runs: Vec<GlyphRun>,
    /// Cached bounds.
    bounds: Rect,
    /// Process-wide unique id (monotonic), like `SkTextBlob::uniqueID()`.
    unique_id: u32,
}

impl TextBlob {
    /// Create a text blob from runs.
    #[must_use]
    pub fn from_runs(runs: Vec<GlyphRun>) -> Self {
        // The union of the runs' extents. Not `Rect::join`, which skips
        // empty rectangles: a run of zero-advance glyphs (combining marks
        // on their own) has zero width and is still part of the blob.
        let bounds = runs
            .iter()
            .filter_map(GlyphRun::extent)
            .reduce(|a, b| {
                Rect::new(
                    a.left.min(b.left),
                    a.top.min(b.top),
                    a.right.max(b.right),
                    a.bottom.max(b.bottom),
                )
            })
            .unwrap_or(Rect::EMPTY);

        Self {
            runs,
            bounds,
            unique_id: next_blob_id(),
        }
    }

    /// Create a simple text blob from text and font.
    ///
    /// Glyphs are positioned by their real per-glyph advances
    /// (`Font::glyph_advance`) so the blob width agrees with
    /// `Font::measure_text` — not the old uniform `size * 0.5` estimate.
    #[must_use]
    pub fn from_text(text: &str, font: &Font, origin: Point) -> Self {
        let glyphs = font.text_to_glyphs(text);
        let positions = font.glyph_positions(&glyphs, Point::new(0.0, 0.0));

        let run = GlyphRun::new(font.clone(), glyphs, positions, origin);
        Self::from_runs(vec![run])
    }

    /// Get the bounds of the text blob.
    #[inline]
    #[must_use]
    pub const fn bounds(&self) -> Rect {
        self.bounds
    }

    /// Get the glyph runs.
    #[inline]
    #[must_use]
    pub fn runs(&self) -> &[GlyphRun] {
        &self.runs
    }

    /// Get the unique ID.
    ///
    /// Assigned from a process-wide monotonic counter at construction time,
    /// mirroring Skia's `SkTextBlob::uniqueID()`. Stable across moves and
    /// clones-that-rebuild — unlike a pointer address, which is reused as
    /// blobs are freed and reallocated.
    #[inline]
    #[must_use]
    pub const fn unique_id(&self) -> u32 {
        self.unique_id
    }
}

/// A reference to a text blob.
pub type TextBlobRef = Arc<TextBlob>;

/// Builder for creating `TextBlobs`.
pub struct TextBlobBuilder {
    runs: Vec<GlyphRun>,
    current_font: Option<Font>,
    current_glyphs: Vec<u16>,
    current_positions: Vec<Point>,
    current_origin: Point,
}

impl Default for TextBlobBuilder {
    fn default() -> Self {
        Self::new()
    }
}

impl TextBlobBuilder {
    /// Create a new text blob builder.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            runs: Vec::new(),
            current_font: None,
            current_glyphs: Vec::new(),
            current_positions: Vec::new(),
            current_origin: Point::zero(),
        }
    }

    /// Allocate a run with horizontal positioning.
    ///
    /// `count` is only a capacity hint: an unsatisfiable hint is ignored
    /// rather than aborting the process.
    pub fn alloc_run(&mut self, font: &Font, count: usize, x: Scalar, y: Scalar) -> &mut Self {
        self.flush_run();
        self.current_font = Some(font.clone());
        self.current_origin = Point::new(x, y);
        self.reserve_hint(count);
        self
    }

    /// Allocate a run with full positioning.
    ///
    /// `count` is only a capacity hint: an unsatisfiable hint is ignored
    /// rather than aborting the process.
    pub fn alloc_run_pos(&mut self, font: &Font, count: usize) -> &mut Self {
        self.flush_run();
        self.current_font = Some(font.clone());
        self.current_origin = Point::zero();
        self.reserve_hint(count);
        self
    }

    /// Reserve room for `count` glyphs if the allocator can provide it.
    fn reserve_hint(&mut self, count: usize) {
        // Fallible on purpose: `count` is caller-supplied and the vectors
        // grow on demand anyway.
        if self.current_glyphs.try_reserve(count).is_ok() {
            let _ = self.current_positions.try_reserve(count);
        }
    }

    /// Add a glyph with position.
    pub fn add_glyph(&mut self, glyph: u16, pos: Point) -> &mut Self {
        self.current_glyphs.push(glyph);
        self.current_positions.push(pos);
        self
    }

    /// Add text with automatic positioning.
    pub fn add_text(&mut self, text: &str, font: &Font, origin: Point) -> &mut Self {
        self.flush_run();

        let glyphs = font.text_to_glyphs(text);
        let positions = font.glyph_positions(&glyphs, Point::new(0.0, 0.0));

        let run = GlyphRun::new(font.clone(), glyphs, positions, origin);
        self.runs.push(run);
        self
    }

    /// Add a pre-positioned run of glyphs.
    ///
    /// The positions should be absolute (already include the origin offset).
    pub fn add_positioned_run(
        &mut self,
        font: &Font,
        glyphs: &[u16],
        positions: &[Point],
    ) -> &mut Self {
        self.flush_run();

        if glyphs.is_empty() || glyphs.len() != positions.len() {
            return self;
        }

        let run = GlyphRun::new(
            font.clone(),
            glyphs.to_vec(),
            positions.to_vec(),
            Point::zero(),
        );
        self.runs.push(run);
        self
    }

    /// Flush the current run.
    fn flush_run(&mut self) {
        if let Some(font) = self.current_font.take()
            && !self.current_glyphs.is_empty()
        {
            let run = GlyphRun::new(
                font,
                std::mem::take(&mut self.current_glyphs),
                std::mem::take(&mut self.current_positions),
                self.current_origin,
            );
            self.runs.push(run);
        }
        self.current_glyphs.clear();
        self.current_positions.clear();
    }

    /// Build the text blob.
    #[must_use]
    pub fn build(mut self) -> Option<TextBlob> {
        self.flush_run();

        if self.runs.is_empty() {
            return None;
        }

        Some(TextBlob::from_runs(self.runs))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_text_blob_from_text() {
        let font = Font::from_size(16.0);
        let blob = TextBlob::from_text("Hello", &font, Point::new(0.0, 20.0));

        assert_eq!(blob.runs().len(), 1);
        assert_eq!(blob.runs()[0].glyphs.len(), 5);
    }

    #[test]
    fn test_text_blob_builder() {
        let font = Font::from_size(12.0);
        let mut builder = TextBlobBuilder::new();
        builder.add_text("Hello ", &font, Point::new(0.0, 12.0));
        builder.add_text("World", &font, Point::new(0.0, 24.0));
        let blob = builder.build().unwrap();

        assert_eq!(blob.runs().len(), 2);
    }

    #[test]
    #[allow(clippy::float_cmp, reason = "exact metric arithmetic")]
    fn glyph_run_bounds_follow_per_glyph_y() {
        // Regression: bounds ignored `positions[i].y`, so a run whose
        // glyphs sit on baselines y=100 and y=300 reported a box around
        // y=0 that contained none of them.
        let font = Font::from_size(20.0);
        let m = font.metrics();
        let run = GlyphRun::new(
            font,
            vec![65, 66],
            vec![Point::new(0.0, 100.0), Point::new(0.0, 300.0)],
            Point::new(5.0, 7.0),
        );
        let b = run.bounds();
        assert_eq!(b.top, 7.0 + 100.0 + m.top);
        assert_eq!(b.bottom, 7.0 + 300.0 + m.bottom);
        assert_eq!(b.left, 5.0);
        assert_eq!(b.right, 5.0 + 10.0); // 0.5 * size advance
    }

    #[test]
    fn alloc_run_treats_count_as_a_fallible_hint() {
        // Regression: `reserve(usize::MAX)` panicked with a capacity
        // overflow (and a merely huge count aborted in the allocator).
        let font = Font::from_size(12.0);
        let mut builder = TextBlobBuilder::new();
        builder
            .alloc_run(&font, usize::MAX, 3.0, 4.0)
            .add_glyph(65, Point::new(0.0, 0.0));
        builder
            .alloc_run_pos(&font, usize::MAX / 2)
            .add_glyph(66, Point::new(1.0, 2.0));
        let blob = builder.build().expect("two runs");
        assert_eq!(blob.runs().len(), 2);
        assert_eq!(blob.runs()[0].glyphs, vec![65]);
        assert_eq!(blob.runs()[0].origin, Point::new(3.0, 4.0));
        assert_eq!(blob.runs()[1].glyphs, vec![66]);
    }

    #[test]
    fn test_glyph_run_bounds() {
        let font = Font::from_size(16.0);
        let glyphs = vec![65, 66, 67]; // ABC
        let positions = vec![
            Point::new(0.0, 0.0),
            Point::new(8.0, 0.0),
            Point::new(16.0, 0.0),
        ];
        let run = GlyphRun::new(font, glyphs, positions, Point::new(10.0, 20.0));

        let bounds = run.bounds();
        assert!(bounds.width() > 0.0);
        assert!(bounds.height() > 0.0);
    }

    #[test]
    fn blob_bounds_include_a_run_of_zero_advance_glyphs() {
        // Default font, size 12: top = -10.8, bottom = 3.6, advance 6.
        let font = Font::from_size(12.0);
        // A horizontal scale of 0 makes every advance 0 (as a combining
        // mark's is) while the vertical metrics stay.
        let mut marks = font.clone();
        marks.set_scale_x(0.0);
        let text = GlyphRun::new(font, vec![65], vec![Point::new(0.0, 0.0)], Point::zero());
        let mark = GlyphRun::new(
            marks,
            vec![66],
            vec![Point::new(100.0, 50.0)],
            Point::zero(),
        );
        assert_eq!(mark.bounds().width(), 0.0);
        // Regression: `Rect::join` skipped the zero-width run, leaving
        // right = 6 and bottom = 3.6.
        let blob = TextBlob::from_runs(vec![text.clone(), mark.clone()]);
        let b = blob.bounds();
        assert_eq!((b.left, b.right), (0.0, 100.0));
        assert!(
            (b.top + 10.8).abs() < 1e-4 && (b.bottom - 53.6).abs() < 1e-4,
            "{b:?}"
        );
        // Alone, the run's own (zero-width) extent is the blob's.
        let alone = TextBlob::from_runs(vec![mark]);
        assert_eq!((alone.bounds().left, alone.bounds().right), (100.0, 100.0));
        assert!((alone.bounds().bottom - 53.6).abs() < 1e-4);
        // A run without glyphs contributes nothing.
        let empty = GlyphRun::new(
            Font::from_size(12.0),
            vec![],
            vec![],
            Point::new(-500.0, -500.0),
        );
        let blob = TextBlob::from_runs(vec![empty, text]);
        assert_eq!(blob.bounds().left, 0.0);
        assert_eq!(TextBlob::from_runs(vec![]).bounds(), Rect::EMPTY);
    }

    #[test]
    fn run_bounds_ignore_non_finite_positions_and_stay_finite() {
        let font = Font::from_size(12.0);
        let run = GlyphRun::new(
            font.clone(),
            vec![65, 66, 67, 68],
            vec![
                Point::new(f32::NAN, 0.0),
                Point::new(5.0, 0.0),
                Point::new(7.0, f32::INFINITY),
                Point::new(f32::NEG_INFINITY, 1.0),
            ],
            Point::zero(),
        );
        // Only the glyph at (5, 0) counts: 5..11.
        let b = run.bounds();
        assert_eq!((b.left, b.right), (5.0, 11.0));
        assert!((b.top + 10.8).abs() < 1e-4 && (b.bottom - 3.6).abs() < 1e-4);
        // No finite position at all: empty, not NaN.
        let none = GlyphRun::new(
            font,
            vec![65],
            vec![Point::new(f32::NAN, 0.0)],
            Point::zero(),
        );
        assert_eq!(none.bounds(), Rect::EMPTY);
        // A size whose advances overflow.
        let huge = TextBlob::from_text("ag", &Font::from_size(f32::MAX), Point::new(1.0, 2.0));
        assert!(huge.bounds().is_finite(), "{:?}", huge.bounds());
    }
}
