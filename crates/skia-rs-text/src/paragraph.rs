//! Rich text paragraph layout.
//!
//! This module provides Skia Paragraph-style text layout for:
//! - Multi-line text layout
//! - Mixed styles within a paragraph
//! - Line breaking and word wrapping
//! - Hyphenation support
//! - Text alignment and justification

use crate::font::{Font, GlyphWorkBudget};
use crate::shaper::{
    ShapeBudget, ShapedGlyph, Shaper, TextDirection, detect_script, is_break_space, is_crlf,
    is_hard_break, whitespace_for_shaping,
};
use crate::text_blob::{TextBlob, TextBlobBuilder};
use skia_rs_core::{Point, Rect, Scalar};
use unicode_bidi::{BidiInfo, Level};

/// Text alignment within a paragraph.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[repr(u8)]
pub enum TextAlign {
    /// Left-aligned text.
    Left = 0,
    /// Right-aligned text.
    Right,
    /// Center-aligned text.
    Center,
    /// Justified text.
    Justify,
    /// Start-aligned (based on text direction): left for left-to-right
    /// paragraphs, right for right-to-left ones. The default, as in Skia's
    /// `ParagraphStyle`.
    #[default]
    Start,
    /// End-aligned (based on text direction).
    End,
}

/// Paragraph style settings.
#[derive(Debug, Clone)]
pub struct ParagraphStyle {
    /// Text alignment. Defaults to [`TextAlign::Start`], as in Skia.
    pub text_align: TextAlign,
    /// Text direction.
    pub text_direction: TextDirection,
    /// Maximum number of lines (0 = unlimited).
    pub max_lines: usize,
    /// Ellipsis string for truncated text (`None` or empty: none).
    ///
    /// As in Skia, when `max_lines` cuts the text off at a soft break the
    /// last line's trailing grapheme clusters make way for the ellipsis
    /// until it fits in the layout width; with an ellipsis and unlimited
    /// `max_lines` the paragraph keeps only its first line. A last line
    /// that ends at a hard break gets no ellipsis, nor does a paragraph
    /// laid out at a non-finite width.
    pub ellipsis: Option<String>,
    /// Line height multiplier, applied to every line's
    /// `ascent + descent + leading`. A value that is not a positive finite
    /// number (0, negative, NaN, infinite) means "no multiplier" and is
    /// treated as 1.0, so line boxes are never empty, inverted or
    /// non-finite.
    pub height: Scalar,
    /// Whether to use height strictly. **Not yet implemented**: ignored by
    /// [`Paragraph::layout`], which always applies `height` as a multiplier
    /// of the line's font metrics.
    pub height_override: bool,
    /// Strutting (minimum line height from font metrics). **Not yet
    /// implemented**: ignored by [`Paragraph::layout`] (there is no strut
    /// style to take the metrics from).
    pub strut_enabled: bool,
}

impl Default for ParagraphStyle {
    fn default() -> Self {
        Self {
            text_align: TextAlign::Start,
            text_direction: TextDirection::Ltr,
            max_lines: 0,
            ellipsis: None,
            height: 1.0,
            height_override: false,
            strut_enabled: false,
        }
    }
}

/// Text style for a span of text.
#[derive(Debug, Clone)]
pub struct TextStyle {
    /// Font to use.
    pub font: Font,
    /// Foreground color (ARGB).
    pub color: u32,
    /// Background color (ARGB), or 0 for transparent.
    pub background_color: u32,
    /// Decoration (underline, strikethrough, etc.).
    pub decoration: TextDecoration,
    /// Letter spacing.
    pub letter_spacing: Scalar,
    /// Word spacing.
    pub word_spacing: Scalar,
}

impl Default for TextStyle {
    fn default() -> Self {
        Self {
            font: Font::default(),
            color: 0xFF00_0000, // Black
            background_color: 0,
            decoration: TextDecoration::default(),
            letter_spacing: 0.0,
            word_spacing: 0.0,
        }
    }
}

/// Text decoration settings.
#[derive(Debug, Clone, Copy, Default)]
pub struct TextDecoration {
    /// Underline flag.
    pub underline: bool,
    /// Overline flag.
    pub overline: bool,
    /// Line-through (strikethrough) flag.
    pub line_through: bool,
    /// Decoration color (ARGB), or 0 for text color.
    pub color: u32,
    /// Decoration style.
    pub style: DecorationStyle,
    /// Decoration thickness multiplier.
    pub thickness: Scalar,
}

/// Decoration line style.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[repr(u8)]
pub enum DecorationStyle {
    /// Solid line.
    #[default]
    Solid = 0,
    /// Double line.
    Double,
    /// Dotted line.
    Dotted,
    /// Dashed line.
    Dashed,
    /// Wavy line.
    Wavy,
}

/// A builder for creating paragraphs.
pub struct ParagraphBuilder {
    style: ParagraphStyle,
    runs: Vec<TextRun>,
    /// Style stack. `push_style` pushes; `pop` removes the top, restoring
    /// the previous style. When empty the default text style applies.
    style_stack: Vec<TextStyle>,
}

/// A run of text with a single style.
#[derive(Debug, Clone)]
struct TextRun {
    text: String,
    style: TextStyle,
}

impl ParagraphBuilder {
    /// Create a new paragraph builder with the given style.
    #[must_use]
    pub const fn new(style: ParagraphStyle) -> Self {
        Self {
            style,
            runs: Vec::new(),
            style_stack: Vec::new(),
        }
    }

    /// The style currently in effect: the top of the stack, or the default
    /// text style when the stack is empty.
    fn current_style(&self) -> TextStyle {
        self.style_stack.last().cloned().unwrap_or_default()
    }

    /// Push a style onto the style stack. It becomes the current style
    /// until a matching [`Self::pop`].
    pub fn push_style(&mut self, style: &TextStyle) -> &mut Self {
        self.style_stack.push(style.clone());
        self
    }

    /// Pop the top style off the stack, restoring the previously pushed
    /// style (or the default style when the stack becomes empty). A pop on
    /// an empty stack is a no-op, matching Skia's `ParagraphBuilder::Pop`.
    pub fn pop(&mut self) -> &mut Self {
        self.style_stack.pop();
        self
    }

    /// Add text with the current style.
    pub fn add_text(&mut self, text: &str) -> &mut Self {
        if !text.is_empty() {
            self.runs.push(TextRun {
                text: text.to_string(),
                style: self.current_style(),
            });
        }
        self
    }

    /// Build the paragraph.
    #[must_use]
    pub fn build(self) -> Paragraph {
        Paragraph {
            style: self.style,
            runs: self.runs,
            lines: Vec::new(),
            width: 0.0,
            height: 0.0,
            max_intrinsic_width: 0.0,
            laid_out: false,
        }
    }
}

/// A laid-out paragraph of text.
pub struct Paragraph {
    style: ParagraphStyle,
    runs: Vec<TextRun>,
    lines: Vec<TextLine>,
    width: Scalar,
    height: Scalar,
    /// Width the text would need with no soft wrapping (widest hard line).
    max_intrinsic_width: Scalar,
    laid_out: bool,
}

/// A contiguous run of glyphs on a line that share a single `TextStyle`.
///
/// Each fragment carries its own font, color, background, and decoration so
/// that `to_text_blob` (and decoration rendering) can emit the correct
/// per-span styling. Positions are absolute x coordinates from the left
/// edge of the paragraph box, with y measured relative to the line's
/// baseline (y=0 at baseline).
#[derive(Debug, Clone)]
pub struct LineFragment {
    /// Shaped glyph IDs.
    pub glyphs: Vec<u16>,
    /// Absolute x offsets from the paragraph's left edge (before baseline
    /// y is applied).
    pub positions: Vec<Point>,
    /// The text style for this fragment (font, colors, decoration).
    pub style: TextStyle,
    /// Total advance of this fragment.
    pub width: Scalar,
}

/// A line of text in a paragraph.
#[derive(Debug, Clone)]
pub struct TextLine {
    /// Per-style fragments that make up the line, in visual (left-to-right)
    /// order — for bidirectional text this differs from reading order.
    pub fragments: Vec<LineFragment>,
    /// Baseline Y position relative to the paragraph origin.
    pub baseline: Scalar,
    /// Line bounds (y range covers the whole line box).
    pub bounds: Rect,
    /// Maximum ascent (negative) used by any fragment on this line.
    pub ascent: Scalar,
    /// Maximum descent (positive) used by any fragment on this line.
    pub descent: Scalar,
    /// Total content width (sum of fragment widths before alignment).
    /// Whitespace at the end of the line is not part of the line, so it is
    /// not counted here (and does not shift right/centre alignment).
    pub width: Scalar,
}

/// A shaped cluster bundled with its style — the atomic unit fed to the
/// line-break loop. A "cluster" is a maximal piece of one `TextRun` that
/// has a single break-kind and a single bidi embedding level; it is shaped
/// as a whole so ligatures/kerning survive. Only a cluster of a word wider
/// than the line is ever broken inside (`Paragraph::split_cluster`).
#[derive(Clone)]
struct Cluster {
    /// Shaped glyphs in this cluster, in visual order.
    glyphs: Vec<ShapedGlyph>,
    /// Total advance (sum of `x_advance` + `letter_spacing` adjustments,
    /// plus `word_spacing`).
    advance: Scalar,
    /// Word spacing added after the cluster: the style's for the
    /// whitespace cluster that ends a stretch of whitespace, otherwise 0.
    word_spacing: Scalar,
    /// Style applied to this cluster.
    style: TextStyle,
    /// Whether this cluster is a whitespace (or hard line break) cluster.
    kind: ClusterKind,
    /// Resolved bidi embedding level (UAX #9); odd means right-to-left.
    level: u8,
    /// Where the cluster's text is: the index of its `TextRun` and the
    /// byte range inside that run's text. Glyph `cluster` values are
    /// relative to the start of this range.
    run: usize,
    start: usize,
    end: usize,
}

/// Remove the word spacing from every whitespace cluster of `clusters`
/// (those of one `TextRun`) that another whitespace cluster directly
/// follows.
///
/// A stretch of whitespace is several clusters where its bidi level
/// changes (rule L1 puts a TAB at the paragraph's level, whatever the
/// whitespace after it resolves to). Word spacing is added once per
/// stretch: only its last cluster keeps it.
fn keep_one_word_spacing_per_stretch(clusters: &mut [Cluster]) {
    let mut following_space: Option<usize> = None;
    for cluster in clusters.iter_mut().rev() {
        let is_space = cluster.kind == ClusterKind::Space;
        if is_space && following_space == Some(cluster.end) {
            cluster.advance -= cluster.word_spacing;
            cluster.word_spacing = 0.0;
        }
        following_space = is_space.then_some(cluster.start);
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum ClusterKind {
    /// Visible glyph cluster (letters, punctuation, etc.).
    Glyph,
    /// One or more breaking whitespace characters — acts as a break
    /// opportunity. Non-breaking spaces (U+00A0 etc.) are `Glyph`.
    Space,
    /// Hard line break ([`is_hard_break`]) — forces a line break; advance
    /// is 0.
    Newline,
}

const fn cluster_kind(ch: char) -> ClusterKind {
    if is_hard_break(ch) {
        ClusterKind::Newline
    } else if is_break_space(ch) {
        ClusterKind::Space
    } else {
        ClusterKind::Glyph
    }
}

/// Compute the visual order of items with the given bidi embedding levels
/// (UAX #9 rule L2): from the highest level down to the lowest odd level,
/// reverse every maximal run of items at that level or higher. Returns the
/// logical index of the item to place at each visual position.
fn visual_order(levels: &[u8]) -> Vec<usize> {
    let mut order: Vec<usize> = (0..levels.len()).collect();
    let Some(max) = levels.iter().copied().max() else {
        return order;
    };
    let Some(min_odd) = levels.iter().copied().filter(|l| l % 2 == 1).min() else {
        return order;
    };
    for level in (min_odd..=max).rev() {
        let mut i = 0;
        while i < order.len() {
            if levels[order[i]] < level {
                i += 1;
                continue;
            }
            let start = i;
            while i < order.len() && levels[order[i]] >= level {
                i += 1;
            }
            order[start..i].reverse();
        }
    }
    order
}

/// The resolved embedding level of every byte of the text of `bidi`, with
/// the part of UAX #9 rule L1 applied that does not depend on where lines
/// end: a segment separator (TAB, U+001F, VERTICAL TAB) or paragraph
/// separator (bidi class `B`, which includes U+001C to U+001E) is at the
/// paragraph level `base`, and so is the whitespace (and isolate
/// formatting characters) directly before one.
///
/// Without this a TAB between right-to-left text and what follows took the
/// direction of its neighbours like a SPACE, so the two columns it
/// separates swapped places. (The rest of L1 — whitespace at the end of a
/// line — is covered by dropping that whitespace from the line.)
fn levels_with_separators_reset(bidi: &BidiInfo<'_>, base: Level) -> Vec<Level> {
    use unicode_bidi::BidiClass;
    let mut levels = bidi.levels.clone();
    // Start of the whitespace sequence the current character continues.
    let mut whitespace_from: Option<usize> = None;
    for (at, ch) in bidi.text.char_indices() {
        let end = at + ch.len_utf8();
        match bidi.original_classes.get(at) {
            Some(BidiClass::B | BidiClass::S) => {
                let from = whitespace_from.take().unwrap_or(at);
                if let Some(reset) = levels.get_mut(from..end) {
                    reset.fill(base);
                }
            }
            Some(
                BidiClass::WS | BidiClass::FSI | BidiClass::LRI | BidiClass::RLI | BidiClass::PDI,
            ) => {
                whitespace_from.get_or_insert(at);
            }
            // Characters rule X9 removes do not interrupt the sequence.
            Some(
                BidiClass::BN
                | BidiClass::LRE
                | BidiClass::RLE
                | BidiClass::LRO
                | BidiClass::RLO
                | BidiClass::PDF,
            ) => {}
            _ => whitespace_from = None,
        }
    }
    levels
}

/// Shape `seg` in `font` and direction, falling back to one glyph per
/// character once `budgets` no longer cover shaping.
fn shape_segment(
    shaper: &Shaper,
    seg: &str,
    font: &Font,
    rtl: bool,
    budgets: &mut (ShapeBudget, GlyphWorkBudget),
) -> Vec<ShapedGlyph> {
    let direction = if rtl {
        TextDirection::Rtl
    } else {
        TextDirection::Ltr
    };
    shaper
        .shape_with_budget(
            seg,
            font,
            direction,
            detect_script(seg),
            None,
            &mut budgets.0,
        )
        .map_or_else(
            || fallback_shape(seg, font, rtl, &mut budgets.1),
            |runs| runs.into_iter().flat_map(|r| r.glyphs).collect(),
        )
}

/// Width of the widest hard line (text between `\n`s) with no soft
/// wrapping, ignoring whitespace at the end of each hard line.
fn unwrapped_width(clusters: &[Cluster]) -> Scalar {
    let mut widest: Scalar = 0.0;
    let mut pen: Scalar = 0.0;
    let mut visible_end: Scalar = 0.0;
    for cluster in clusters {
        match cluster.kind {
            ClusterKind::Newline => {
                widest = widest.max(visible_end);
                pen = 0.0;
                visible_end = 0.0;
            }
            ClusterKind::Space => pen += cluster.advance,
            ClusterKind::Glyph => {
                pen += cluster.advance;
                visible_end = pen;
            }
        }
    }
    widest.max(visible_end)
}

impl Paragraph {
    /// Layout the paragraph to fit within the given width.
    ///
    /// Uses rustybuzz shaping via [`Shaper`] for real OpenType advances,
    /// ligatures and kerning. The paragraph's text is first run through
    /// the Unicode Bidirectional Algorithm (UAX #9, via `unicode-bidi`)
    /// with [`ParagraphStyle::text_direction`] as the base direction; each
    /// `TextRun` is then split into clusters of uniform kind (visible /
    /// whitespace / newline) and bidi level, every cluster is shaped in
    /// its resolved direction, and after line breaking each line's
    /// clusters are reordered into visual order (rule L2). Rule L1 holds
    /// as well: a TAB (or another segment or paragraph separator) and the
    /// whitespace before it are at the paragraph's level, so a TAB keeps
    /// the columns it separates in the paragraph's order whatever their
    /// direction, and whitespace at the end of a line is dropped. The resulting
    /// lines preserve the original per-span [`TextStyle`] so that
    /// [`Self::to_text_blob`] can emit one glyph run per style.
    ///
    /// Word-wrap happens at whitespace: a word that does not fit on the
    /// current line moves to the next one as a whole, whatever style runs
    /// or bidi levels it spans. Only a word wider than the whole line is
    /// broken, as in Skia's `TextWrapper`: between grapheme clusters
    /// (never inside a ligature or between a base and its marks), as many
    /// per line as fit and at least one. Such a word starts on the
    /// current line when at least two of its grapheme clusters fit behind
    /// the text already there, and on the next line otherwise. The pieces
    /// keep the glyphs and advances of the word as it was shaped whole.
    ///
    /// Hard line breaks — `\n`, `\r\n` (one break), `\r`, VERTICAL TAB,
    /// FORM FEED, U+0085 NEXT LINE, U+2028 LINE SEPARATOR and U+2029
    /// PARAGRAPH SEPARATOR — always force a line break, and text ending
    /// in one ends with an empty line, as in Skia. Empty text is laid out
    /// as one empty line with the line height of the default font, also
    /// as in Skia. Whitespace at the end of a line is dropped from the
    /// line and never causes a break itself (it "hangs"), so laying a
    /// paragraph out at its own [`Self::max_intrinsic_width`] never
    /// wraps, and a line never consists of dropped whitespace alone
    /// unless a hard break made it. A TAB is whitespace and takes the
    /// advance of a SPACE. Non-breaking spaces (U+00A0, U+2007, U+202F)
    /// are not break opportunities.
    ///
    /// A non-finite `width` (`INFINITY` is the usual "measure me" request,
    /// NaN is treated the same) disables wrapping; the paragraph's box
    /// then shrinks to its longest line, so alignment is a no-op instead
    /// of pushing glyphs to infinity.
    ///
    /// The segments of the paragraph are shaped one by one but share one
    /// [`ShapeBudget`] (and one [`GlyphWorkBudget`]): a segment the
    /// budget no longer covers — very long text in a font with unusually
    /// heavy shaping tables — is laid out without shaping, one glyph per
    /// character.
    pub fn layout(&mut self, width: Scalar) {
        self.width = width;
        self.lines.clear();
        self.height = 0.0;

        let shaper = Shaper::new();
        let mut clusters: Vec<Cluster> = Vec::new();
        // One shaping budget and one glyph work budget for the whole
        // paragraph: the runs and segments below are shaped one by one,
        // and together they may cost what a single call may.
        let full_text: String = self.runs.iter().map(|r| r.text.as_str()).collect();
        let mut budgets = (
            ShapeBudget::for_text(&full_text),
            if self.runs.iter().all(|run| {
                run.style
                    .font
                    .typeface()
                    .is_some_and(crate::Typeface::is_trusted)
            }) {
                GlyphWorkBudget::unlimited()
            } else {
                GlyphWorkBudget::for_text(&full_text)
            },
        );

        // Resolve bidi levels over the whole paragraph text so direction
        // is consistent across style-run boundaries.
        let base_level = match self.style.text_direction {
            TextDirection::Ltr => Level::ltr(),
            TextDirection::Rtl => Level::rtl(),
        };
        let bidi = BidiInfo::new(&full_text, Some(base_level));
        let bidi_levels = levels_with_separators_reset(&bidi, base_level);

        // Shape every run, flattening into a stream of styled clusters.
        let mut offset = 0usize;
        for (index, run) in self.runs.iter().enumerate() {
            let end = offset + run.text.len();
            let levels = bidi_levels.get(offset..end).unwrap_or(&[]);
            // The character after the run: a run ending in CR may be
            // followed by the LF of the same break.
            let following = self
                .runs
                .get(index + 1)
                .and_then(|next| next.text.chars().next());
            Self::shape_run_into_clusters(
                &shaper,
                (index, run),
                following,
                levels,
                base_level,
                &mut budgets,
                &mut clusters,
            );
            offset = end;
        }

        self.max_intrinsic_width = unwrapped_width(&clusters);

        // Pack clusters into lines respecting max width and max_lines. Any
        // non-finite width means "unbounded".
        let wrap_width = if width.is_finite() {
            width
        } else {
            Scalar::INFINITY
        };
        if let Some(last_line) = self.pack_clusters_into_lines(clusters, wrap_width) {
            self.ellipsize_last_line(last_line, wrap_width, &shaper, base_level, &mut budgets);
        }

        if !width.is_finite() {
            // Unbounded layout: the box is the longest line.
            let longest = self.longest_line();
            self.width = longest;
            for line in &mut self.lines {
                line.bounds.right = line.bounds.left + longest;
            }
        }
        self.apply_alignment();

        // Compute final height from the last line's extent.
        self.height = self.lines.last().map_or(0.0, |l| l.bounds.bottom);
        self.laid_out = true;
    }

    /// Shape a single `TextRun` and append per-cluster atoms to `out`.
    ///
    /// `levels` holds the resolved bidi level of every byte of the run's
    /// text. The run is segmented *before* shaping at every change of
    /// kind (visible / whitespace / newline) or bidi level, so each
    /// cluster's break-kind and direction are known without re-inspecting
    /// the post-shaping glyph stream (which no longer has a 1:1 mapping
    /// to codepoints for ligated scripts). All slicing happens at
    /// `char_indices` boundaries.
    fn shape_run_into_clusters(
        shaper: &Shaper,
        (run_index, run): (usize, &TextRun),
        following: Option<char>,
        levels: &[Level],
        base_level: Level,
        budgets: &mut (ShapeBudget, GlyphWorkBudget),
        out: &mut Vec<Cluster>,
    ) {
        let first_cluster = out.len();
        let mut emit = |start: usize, end: usize, kind: ClusterKind, level: Level| {
            if start >= end {
                return;
            }
            if kind == ClusterKind::Newline {
                out.push(Cluster {
                    glyphs: Vec::new(),
                    advance: 0.0,
                    word_spacing: 0.0,
                    style: run.style.clone(),
                    kind,
                    level: level.number(),
                    run: run_index,
                    start,
                    end,
                });
                return;
            }
            // Whitespace is shaped with every TAB as a SPACE (same byte
            // offsets): fonts have no glyph for a TAB.
            let seg = if kind == ClusterKind::Space {
                whitespace_for_shaping(&run.text[start..end])
            } else {
                std::borrow::Cow::Borrowed(&run.text[start..end])
            };
            let seg: &str = &seg;

            let glyphs = shape_segment(shaper, seg, &run.style.font, level.is_rtl(), budgets);

            let base: Scalar = glyphs.iter().map(|g| g.x_advance).sum();
            let word_spacing = if kind == ClusterKind::Space {
                run.style.word_spacing
            } else {
                0.0
            };
            let advance = if kind == ClusterKind::Space {
                // word_spacing is applied once per stretch of whitespace
                // (see below); letter_spacing is not applied inside
                // whitespace.
                base + word_spacing
            } else {
                // Cluster advance includes letter_spacing after every
                // glyph. This is what the line-break loop compares
                // against `width`, so it has to agree with `build_line`'s
                // pen-advance loop.
                let count = skia_rs_core::cast::scalar_from_i32(
                    i32::try_from(glyphs.len()).unwrap_or(i32::MAX),
                );
                run.style.letter_spacing.mul_add(count, base)
            };
            out.push(Cluster {
                glyphs,
                advance,
                word_spacing,
                style: run.style.clone(),
                kind,
                level: level.number(),
                run: run_index,
                start,
                end,
            });
        };

        let mut segment_start = 0usize;
        let mut current: Option<(ClusterKind, Level)> = None;
        let mut chars = run.text.char_indices().peekable();
        while let Some((i, ch)) = chars.next() {
            let next = chars.peek().map(|&(_, c)| c).or(following);
            if is_crlf(ch, next) {
                // The CARRIAGE RETURN of a CR LF pair is no break of its
                // own and has no glyph: it ends the cluster before it and
                // belongs to none.
                if let Some((kind, level)) = current.take() {
                    emit(segment_start, i, kind, level);
                }
                segment_start = i + ch.len_utf8();
                continue;
            }
            let key = (
                cluster_kind(ch),
                levels.get(i).copied().unwrap_or(base_level),
            );
            if let Some((kind, level)) = current {
                // Every hard break is its own cluster; otherwise a cluster
                // ends where the kind or the bidi level changes.
                if key != (kind, level) || kind == ClusterKind::Newline {
                    emit(segment_start, i, kind, level);
                    segment_start = i;
                }
            }
            current = Some(key);
        }
        if let Some((kind, level)) = current {
            emit(segment_start, run.text.len(), kind, level);
        }

        keep_one_word_spacing_per_stretch(out.get_mut(first_cluster..).unwrap_or(&mut []));
    }

    /// The pieces a visible cluster may be broken into when its word is
    /// wider than the line: one per grapheme cluster of its text, in
    /// logical order, each keeping the glyphs (in visual order) and
    /// advances the cluster was shaped with. Glyphs the shaper tied to
    /// several grapheme clusters (a ligature) stay in one piece.
    fn split_cluster(&self, cluster: Cluster) -> Vec<Cluster> {
        use unicode_segmentation::UnicodeSegmentation;
        let text = self
            .runs
            .get(cluster.run)
            .and_then(|run| run.text.get(cluster.start..cluster.end));
        let Some(text) = text.filter(|_| cluster.glyphs.len() > 1) else {
            return vec![cluster];
        };
        let boundaries: Vec<usize> = text.grapheme_indices(true).map(|(at, _)| at).collect();
        let rtl = cluster.level % 2 == 1;
        let Cluster {
            mut glyphs,
            style,
            kind,
            level,
            run,
            start,
            end,
            ..
        } = cluster;
        // Visual order is reversed logical order in a right-to-left run.
        if rtl {
            glyphs.reverse();
        }
        let mut pieces: Vec<Vec<ShapedGlyph>> = Vec::new();
        let mut highest = 0u32;
        for glyph in glyphs {
            let at_boundary = glyph.cluster > highest
                && usize::try_from(glyph.cluster)
                    .is_ok_and(|at| boundaries.binary_search(&at).is_ok());
            highest = highest.max(glyph.cluster);
            match pieces.last_mut() {
                Some(piece) if !at_boundary => piece.push(glyph),
                _ => pieces.push(vec![glyph]),
            }
        }
        pieces
            .into_iter()
            .map(|mut glyphs| {
                if rtl {
                    glyphs.reverse();
                }
                let base: Scalar = glyphs.iter().map(|g| g.x_advance).sum();
                let count = skia_rs_core::cast::scalar_from_i32(
                    i32::try_from(glyphs.len()).unwrap_or(i32::MAX),
                );
                Cluster {
                    advance: style.letter_spacing.mul_add(count, base),
                    word_spacing: 0.0,
                    glyphs,
                    style: style.clone(),
                    kind,
                    level,
                    run,
                    start,
                    end,
                }
            })
            .collect()
    }

    /// The most lines a layout at `width` may have (0: no limit), and
    /// whether a last line the limit cuts short gets the ellipsis.
    fn line_limit(&self, width: Scalar) -> (usize, bool) {
        let has_ellipsis = self
            .style
            .ellipsis
            .as_deref()
            .is_some_and(|e| !e.is_empty());
        let max_lines = if has_ellipsis && self.style.max_lines == 0 {
            1
        } else {
            self.style.max_lines
        };
        (max_lines, has_ellipsis && width.is_finite())
    }

    /// Break `clusters` into lines no wider than `width`, at most
    /// `max_lines` of them.
    ///
    /// Returns the clusters of the last line when that line has to be
    /// ellipsized, as Skia's `TextWrapper` decides: the paragraph has an
    /// ellipsis, the width is finite, and `max_lines` cut the text off at a
    /// soft break (a last line that a hard break ends gets no ellipsis).
    /// With an ellipsis and no `max_lines`, the first line is the last.
    #[allow(
        clippy::neg_cmp_op_on_partial_ord,
        reason = "`!(a > b)` keeps a NaN advance on the line, as `a <= b` would not"
    )]
    fn pack_clusters_into_lines(
        &mut self,
        clusters: Vec<Cluster>,
        width: Scalar,
    ) -> Option<Vec<Cluster>> {
        let mut pending: Vec<Cluster> = Vec::new();
        let mut pending_advance: Scalar = 0.0;
        let mut y: Scalar = 0.0;

        let (max_lines, ellipsize) = self.line_limit(width);
        let mut reached_max = false;
        let mut ellipsized: Option<Vec<Cluster>> = None;
        // True while the text so far ends in a hard break: the (possibly
        // empty) line after it still has to be emitted.
        let mut line_open = false;

        // Emit `line_clusters` as a line and leave it empty. Whitespace
        // at the end of a line is not part of it, and a line that holds
        // nothing else is only emitted for a forced (hard) break. Returns
        // true once `max_lines` lines exist. (Only a glyph that does not fit
        // makes a soft break, so then there is always text left over.)
        let mut flush = |this: &mut Self,
                         line_clusters: &mut Vec<Cluster>,
                         y: &mut Scalar,
                         forced_break: bool| {
            while line_clusters
                .last()
                .is_some_and(|c| matches!(c.kind, ClusterKind::Space))
            {
                line_clusters.pop();
            }
            if line_clusters.is_empty() && !forced_break {
                return false;
            }
            let last = max_lines > 0 && this.lines.len() + 1 >= max_lines;
            // Once `last`, this is not called again.
            ellipsized = (last && ellipsize && !forced_break).then(|| line_clusters.clone());
            let line = this.build_line(std::mem::take(line_clusters), *y);
            *y += line.bounds.height();
            this.lines.push(line);
            last
        };

        let mut clusters = clusters.into_iter().peekable();
        while let Some(cluster) = clusters.next() {
            if reached_max {
                break;
            }
            line_open = cluster.kind == ClusterKind::Newline;
            match cluster.kind {
                ClusterKind::Newline => {
                    reached_max = flush(self, &mut pending, &mut y, true);
                    pending_advance = 0.0;
                }
                // Whitespace never forces a break: it hangs past the
                // right edge (and is stripped if it ends the line), so a
                // space that happens to cross `width` just before a hard
                // break cannot produce a spurious empty line.
                ClusterKind::Space => {
                    pending_advance += cluster.advance;
                    pending.push(cluster);
                }
                ClusterKind::Glyph => {
                    // A word: every visible cluster up to the next
                    // whitespace or hard break, across style runs and
                    // bidi levels.
                    let mut word = vec![cluster];
                    while let Some(part) = clusters.next_if(|c| c.kind == ClusterKind::Glyph) {
                        word.push(part);
                    }
                    let word_advance: Scalar = word.iter().map(|c| c.advance).sum();

                    if !(pending_advance + word_advance > width) {
                        pending_advance += word_advance;
                        pending.append(&mut word);
                    } else if !(word_advance > width) {
                        // The word fits on a line of its own: break
                        // before it.
                        reached_max = flush(self, &mut pending, &mut y, false);
                        pending.clear();
                        if !reached_max {
                            pending_advance = word_advance;
                            pending.append(&mut word);
                        }
                    } else {
                        // A word wider than the line is broken between
                        // grapheme clusters, as Skia's `TextWrapper`
                        // does. It starts on this line when at least two
                        // of its pieces fit behind what is there.
                        let pieces: Vec<Cluster> = word
                            .into_iter()
                            .flat_map(|part| self.split_cluster(part))
                            .collect();
                        let mut reach = pending_advance;
                        let fit_here = pieces
                            .iter()
                            .take_while(|piece| {
                                reach += piece.advance;
                                !(reach > width)
                            })
                            .count();
                        if !pending.is_empty() && fit_here < 2 {
                            reached_max = flush(self, &mut pending, &mut y, false);
                            pending.clear();
                            pending_advance = 0.0;
                        }
                        for piece in pieces {
                            if reached_max {
                                break;
                            }
                            // At least one piece per line.
                            if pending_advance + piece.advance > width && !pending.is_empty() {
                                reached_max = flush(self, &mut pending, &mut y, false);
                                pending.clear();
                                pending_advance = 0.0;
                                if reached_max {
                                    break;
                                }
                            }
                            pending_advance += piece.advance;
                            pending.push(piece);
                        }
                    }
                }
            }
        }

        if !reached_max && (line_open || !pending.is_empty() || self.lines.is_empty()) {
            // Flush the final line. After a trailing hard break this is
            // an empty line, matching Skia (text "A\n" has two lines), and
            // so is the only line of an empty paragraph.
            let line = self.build_line(pending, y);
            self.lines.push(line);
        }
        ellipsized
    }

    /// Rebuild the last line from its clusters `line` with the paragraph's
    /// ellipsis at its (logical) end, as Skia's `TextLine::createEllipsis`
    /// does: drop the line's grapheme clusters from the end until the
    /// ellipsis fits in `width` behind the rest, skipping whitespace. The
    /// ellipsis takes the style of the text it follows and the paragraph's
    /// direction. When it does not fit even behind nothing, the line is
    /// left as it is.
    fn ellipsize_last_line(
        &mut self,
        mut line: Vec<Cluster>,
        width: Scalar,
        shaper: &Shaper,
        base_level: Level,
        budgets: &mut (ShapeBudget, GlyphWorkBudget),
    ) {
        let Some(ellipsis) = self.style.ellipsis.clone() else {
            return;
        };
        let Some(y) = self.lines.last().map(|l| l.bounds.top) else {
            return;
        };
        let mut cached: Option<(TextStyle, Cluster)> = None;
        let mut line_advance: Scalar = line.iter().map(|c| c.advance).sum();
        let mut fits = false;
        // Grapheme pieces of the cluster being taken off the line (each
        // cluster is split once: splitting walks all of its text).
        let mut pieces: Vec<Cluster> = Vec::new();
        loop {
            let Some(piece) = pieces.pop() else {
                let Some(cluster) = line.pop() else {
                    break;
                };
                if cluster.kind == ClusterKind::Glyph {
                    pieces = self.split_cluster(cluster);
                } else {
                    line_advance -= cluster.advance;
                }
                continue;
            };
            // The ellipsis is shaped in the style of the text before it.
            let ellipsis_cluster = match &cached {
                Some((style, cluster)) if styles_eq(style, &piece.style) => cluster,
                _ => {
                    let rtl = base_level.is_rtl();
                    let glyphs = shape_segment(shaper, &ellipsis, &piece.style.font, rtl, budgets);
                    let base: Scalar = glyphs.iter().map(|g| g.x_advance).sum();
                    let count = skia_rs_core::cast::scalar_from_i32(
                        i32::try_from(glyphs.len()).unwrap_or(i32::MAX),
                    );
                    let cluster = Cluster {
                        advance: piece.style.letter_spacing.mul_add(count, base),
                        word_spacing: 0.0,
                        glyphs,
                        style: piece.style.clone(),
                        kind: ClusterKind::Glyph,
                        level: base_level.number(),
                        // Not text of any run: never split.
                        run: usize::MAX,
                        start: 0,
                        end: 0,
                    };
                    &cached.insert((piece.style.clone(), cluster)).1
                }
            };
            if line_advance + ellipsis_cluster.advance <= width {
                let ellipsis_cluster = ellipsis_cluster.clone();
                line.append(&mut pieces);
                line.push(piece);
                line.push(ellipsis_cluster);
                fits = true;
                break;
            }
            line_advance -= piece.advance;
        }
        if fits {
            let rebuilt = self.build_line(line, y);
            if let Some(last) = self.lines.last_mut() {
                *last = rebuilt;
            }
        }
    }

    /// Apply horizontal alignment to the laid-out lines in place. Requires
    /// a finite box width; `layout` guarantees that.
    fn apply_alignment(&mut self) {
        let align = self.style.text_align;
        let box_width = self.width;
        if !box_width.is_finite() {
            return;
        }
        let is_rtl = matches!(self.style.text_direction, TextDirection::Rtl);
        for line in &mut self.lines {
            let offset = match align {
                TextAlign::Right => box_width - line.width,
                TextAlign::Center => (box_width - line.width) / 2.0,
                // Justify not yet implemented; falls back to left-aligned.
                TextAlign::Left | TextAlign::Justify => 0.0,
                TextAlign::Start => {
                    if is_rtl {
                        box_width - line.width
                    } else {
                        0.0
                    }
                }
                TextAlign::End => {
                    if is_rtl {
                        0.0
                    } else {
                        box_width - line.width
                    }
                }
            };
            if offset != 0.0 && offset.is_finite() {
                for frag in &mut line.fragments {
                    for p in &mut frag.positions {
                        p.x += offset;
                    }
                }
            }
        }
    }

    fn build_line(&self, mut clusters: Vec<Cluster>, y: Scalar) -> TextLine {
        // Whitespace at the end of a line is not part of the line: it must
        // not widen it (which would shift right/centre alignment) and, per
        // UAX #9 rule L1, must not be reordered into the middle of it.
        while clusters
            .last()
            .is_some_and(|c| matches!(c.kind, ClusterKind::Space))
        {
            clusters.pop();
        }

        // Derive per-line ascent/descent by taking the max over each
        // cluster's font metrics (mixed-style lines use the tallest
        // fragment's metrics as the line height).
        let mut ascent: Scalar = 0.0;
        let mut descent: Scalar = 0.0;
        let mut leading: Scalar = 0.0;
        for c in &clusters {
            let m = c.style.font.metrics();
            if m.ascent < ascent {
                ascent = m.ascent;
            }
            if m.descent > descent {
                descent = m.descent;
            }
            if m.leading > leading {
                leading = m.leading;
            }
        }
        if clusters.is_empty() {
            // Empty line (e.g. bare newline). Take its height from the
            // paragraph's own style (the first run's font) rather than an
            // unrelated `Font::default()`, so a blank line matches the
            // surrounding text's line height. Falls back to the default
            // font only when the paragraph has no runs at all.
            let m = self
                .runs
                .first()
                .map_or_else(|| Font::default().metrics(), |r| r.style.font.metrics());
            ascent = m.ascent;
            descent = m.descent;
            leading = m.leading;
        }

        // `+ 0.0`: an empty sum is -0.0.
        let content_width: Scalar = clusters.iter().map(|c| c.advance).sum::<Scalar>() + 0.0;
        // A multiplier that is not a positive finite number is ignored.
        let multiplier = if self.style.height.is_finite() && self.style.height > 0.0 {
            self.style.height
        } else {
            1.0
        };
        let line_height = (-ascent + descent + leading) * multiplier;
        let baseline = y - ascent;
        // With an unbounded box the line box is patched to the longest
        // line once all lines are known (see `layout`).
        let box_width = if self.width.is_finite() {
            self.width
        } else {
            content_width
        };
        let bounds = Rect::from_xywh(0.0, y, box_width, line_height);

        // Reorder the clusters from logical into visual order (UAX #9 L2).
        let levels: Vec<u8> = clusters.iter().map(|c| c.level).collect();
        let mut slots: Vec<Option<Cluster>> = clusters.into_iter().map(Some).collect();
        let visual = visual_order(&levels)
            .into_iter()
            .filter_map(|ix| slots.get_mut(ix).and_then(Option::take));

        // Merge adjacent clusters with the same style into single fragments
        // so to_text_blob produces one glyph run per style change rather
        // than one per cluster.
        let mut fragments: Vec<LineFragment> = Vec::new();
        let mut cursor_x: Scalar = 0.0;

        for cluster in visual {
            // Merge into the last fragment when styles match.
            let can_merge = fragments
                .last()
                .is_some_and(|f| styles_eq(&f.style, &cluster.style));

            if !can_merge {
                fragments.push(LineFragment {
                    glyphs: Vec::new(),
                    positions: Vec::new(),
                    style: cluster.style.clone(),
                    width: 0.0,
                });
            }
            let Some(last) = fragments.last_mut() else {
                continue;
            };

            let is_space = matches!(cluster.kind, ClusterKind::Space);
            let letter_spacing = if is_space {
                // Letter spacing is a per-character feature; typographers
                // don't apply it inside a whitespace cluster because the
                // glyph set is just the space glyph. Skipping it here
                // matches how word_spacing is applied separately below.
                0.0
            } else {
                cluster.style.letter_spacing
            };

            // Lay out each shaped glyph at the running cursor. Glyph
            // offsets (x_offset, y_offset) from shaping are applied to
            // the draw position but do not advance the pen. The cursor
            // advances by `x_advance + letter_spacing` per glyph.
            //
            // `y_offset` is already in Skia's y-down convention (the shaper
            // negates HarfBuzz's y-up value), so a raised glyph carries a
            // negative offset. It is stored relative to the baseline and
            // combined with `line.baseline` in `to_text_blob`, so add it
            // directly — do not negate again here.
            for sg in cluster.glyphs {
                last.glyphs.push(sg.glyph_id.0);
                last.positions
                    .push(Point::new(cursor_x + sg.x_offset, sg.y_offset));
                cursor_x += sg.x_advance + letter_spacing;
                last.width += sg.x_advance + letter_spacing;
            }

            // word_spacing is added after every stretch of whitespace.
            if is_space {
                cursor_x += cluster.word_spacing;
                last.width += cluster.word_spacing;
            }
        }

        TextLine {
            fragments,
            baseline,
            bounds,
            ascent,
            descent,
            width: content_width,
        }
    }

    /// Get the maximum intrinsic width: the width the paragraph would
    /// occupy with no soft wrapping at all (its widest hard line).
    ///
    /// Corresponds to Skia's `Paragraph::getMaxIntrinsicWidth`. For the
    /// width of the widest line of the *current* layout use
    /// [`Self::longest_line`].
    #[must_use]
    pub const fn max_intrinsic_width(&self) -> Scalar {
        self.max_intrinsic_width
    }

    /// Get the width of the widest laid-out line (after wrapping).
    ///
    /// Corresponds to Skia's `Paragraph::getLongestLine`.
    #[must_use]
    pub fn longest_line(&self) -> Scalar {
        self.lines.iter().map(|l| l.width).fold(0.0f32, f32::max)
    }

    /// Get the laid-out height.
    #[must_use]
    pub const fn height(&self) -> Scalar {
        self.height
    }

    /// Get the number of lines.
    #[must_use]
    pub const fn line_count(&self) -> usize {
        self.lines.len()
    }

    /// Get the line height for a specific line.
    #[must_use]
    pub fn line_height(&self, line: usize) -> Option<Scalar> {
        self.lines.get(line).map(|l| l.bounds.height())
    }

    /// Get the width of a specific line.
    #[must_use]
    pub fn line_width(&self, line: usize) -> Option<Scalar> {
        self.lines.get(line).map(|l| l.width)
    }

    /// Get access to the laid-out lines (for decoration rendering, hit
    /// testing, etc.).
    #[must_use]
    pub fn lines(&self) -> &[TextLine] {
        &self.lines
    }

    /// Convert the paragraph to a text blob for drawing.
    ///
    /// Emits one glyph run per (line, fragment) so that downstream rendering
    /// can honour per-span font, color, and decoration. Glyph positions are
    /// absolute in the paragraph coordinate space.
    #[must_use]
    pub fn to_text_blob(&self) -> Option<TextBlob> {
        if !self.laid_out || self.lines.is_empty() {
            return None;
        }

        let mut builder = TextBlobBuilder::new();

        for line in &self.lines {
            for frag in &line.fragments {
                if frag.glyphs.is_empty() {
                    continue;
                }
                let positions: Vec<Point> = frag
                    .positions
                    .iter()
                    .map(|p| Point::new(p.x, line.baseline + p.y))
                    .collect();
                builder.add_positioned_run(&frag.style.font, &frag.glyphs, &positions);
            }
        }

        builder.build()
    }

    /// Get the bounding box of the laid-out text.
    #[must_use]
    pub const fn bounds(&self) -> Rect {
        Rect::from_xywh(0.0, 0.0, self.width, self.height)
    }
}

/// Best-effort fallback when `Shaper::shape_auto` returns `None` (e.g. when
/// the font has no backing data — the dataless default typeface). Produces
/// one glyph per character using the typeface's cmap fallback and the
/// font's default glyph advance, so paragraphs built on the default
/// typeface still lay out visibly rather than collapsing to an empty line.
///
/// Clusters are UTF-8 byte offsets, as with the real shaper, and for
/// right-to-left text the glyphs are returned in visual order (reversed),
/// again matching the shaper's output convention.
fn fallback_shape(
    text: &str,
    font: &Font,
    rtl: bool,
    budget: &mut GlyphWorkBudget,
) -> Vec<ShapedGlyph> {
    use crate::shaper::GlyphId;
    let mut glyphs: Vec<ShapedGlyph> = text
        .char_indices()
        .map(|(i, c)| {
            let gid = font.char_to_glyph(c);
            let adv = font.glyph_advance_with_budget(gid, budget);
            ShapedGlyph {
                glyph_id: GlyphId(gid),
                cluster: u32::try_from(i).unwrap_or(u32::MAX),
                x_advance: adv,
                y_advance: 0.0,
                x_offset: 0.0,
                y_offset: 0.0,
            }
        })
        .collect();
    if rtl {
        glyphs.reverse();
    }
    glyphs
}

/// Compare two text styles by the fields that affect glyph run emission.
/// Fonts are compared by typeface identity and every rendering attribute
/// (size/scale/skew, embolden, edging, hinting, …) so only styles that
/// would render identically merge into one run.
fn styles_eq(a: &TextStyle, b: &TextStyle) -> bool {
    let fa = &a.font;
    let fb = &b.font;
    let typefaces_match = std::sync::Arc::ptr_eq(fa.typeface_ref(), fb.typeface_ref());
    typefaces_match
        && fa.size() == fb.size()
        && fa.scale_x() == fb.scale_x()
        && fa.skew_x() == fb.skew_x()
        && fa.is_embolden() == fb.is_embolden()
        && fa.edging() == fb.edging()
        && fa.hinting() == fb.hinting()
        && fa.is_subpixel() == fb.is_subpixel()
        && fa.is_linear_metrics() == fb.is_linear_metrics()
        && fa.is_force_auto_hinting() == fb.is_force_auto_hinting()
        && fa.is_embedded_bitmaps() == fb.is_embedded_bitmaps()
        && a.color == b.color
        && a.background_color == b.background_color
        && decoration_eq(&a.decoration, &b.decoration)
}

fn decoration_eq(a: &TextDecoration, b: &TextDecoration) -> bool {
    a.underline == b.underline
        && a.overline == b.overline
        && a.line_through == b.line_through
        && a.color == b.color
        && a.style == b.style
        && a.thickness == b.thickness
}

// =============================================================================
// Line Breaking
// =============================================================================

/// Line breaker for finding valid break points in text.
pub struct LineBreaker {
    /// Break opportunities (byte offsets).
    breaks: Vec<usize>,
}

impl LineBreaker {
    /// Create a new line breaker for the given text.
    #[must_use]
    pub fn new(text: &str) -> Self {
        let mut breaks = Vec::new();
        let mut last_was_space = false;

        for (i, c) in text.char_indices() {
            // Simple line breaking: break after spaces and hyphens
            if last_was_space && !is_break_space(c) {
                breaks.push(i);
            }
            if c == '-' {
                breaks.push(i + c.len_utf8());
            }
            last_was_space = is_break_space(c);
        }

        // Always allow break at end (a trailing hyphen already added it).
        if breaks.last() != Some(&text.len()) {
            breaks.push(text.len());
        }

        Self { breaks }
    }

    /// Get all break opportunities.
    #[must_use]
    pub fn breaks(&self) -> &[usize] {
        &self.breaks
    }

    /// Find the best break point before a given position.
    #[must_use]
    pub fn find_break_before(&self, pos: usize) -> usize {
        self.breaks
            .iter()
            .filter(|&&b| b <= pos)
            .copied()
            .last()
            .unwrap_or(0)
    }
}

// =============================================================================
// Hyphenation
// =============================================================================

/// Simple hyphenation support.
pub struct Hyphenator {
    /// Minimum characters before hyphen.
    min_prefix: usize,
    /// Minimum characters after hyphen.
    min_suffix: usize,
}

impl Default for Hyphenator {
    fn default() -> Self {
        Self {
            min_prefix: 2,
            min_suffix: 3,
        }
    }
}

impl Hyphenator {
    /// Create a new hyphenator.
    #[must_use]
    pub const fn new(min_prefix: usize, min_suffix: usize) -> Self {
        Self {
            min_prefix,
            min_suffix,
        }
    }

    /// Find hyphenation points in a word.
    ///
    /// Returns byte offsets where hyphens can be inserted. Every offset
    /// is a char boundary strictly inside the word, leaving at least
    /// `min_prefix` characters before it and `min_suffix` after it.
    #[must_use]
    pub fn hyphenate(&self, word: &str) -> Vec<usize> {
        let chars: Vec<char> = word.chars().collect();
        let char_count = chars.len();

        if char_count < self.min_prefix.saturating_add(self.min_suffix) {
            return Vec::new();
        }

        let mut points = Vec::new();
        let mut byte_offset = 0;

        for (i, pair) in chars.windows(2).enumerate() {
            let (c, next) = (pair[0], pair[1]);
            byte_offset += c.len_utf8();
            // A break after character `i` leaves `i + 1` characters before
            // it and `char_count - (i + 1)` after it.
            let prefix_len = i + 1;
            let suffix_len = char_count - prefix_len;

            // Simple rule: allow hyphenation between vowels and consonants
            if prefix_len >= self.min_prefix
                && suffix_len >= self.min_suffix
                && is_vowel(c) != is_vowel(next)
            {
                points.push(byte_offset);
            }
        }

        points
    }
}

const fn is_vowel(c: char) -> bool {
    matches!(c.to_ascii_lowercase(), 'a' | 'e' | 'i' | 'o' | 'u')
}

#[cfg(test)]
#[allow(
    clippy::float_cmp,
    reason = "exact-value assertions on deterministic layout arithmetic"
)]
mod tests {
    use super::*;
    use crate::typeface::Typeface;
    use std::sync::Arc;

    const DEMO_TTF: &[u8] = include_bytes!("../tests/fixtures/demo.ttf");

    const RED: u32 = 0xFF_FF_00_00;
    const GREEN: u32 = 0xFF_00_FF_00;
    const BLUE: u32 = 0xFF_00_00_FF;

    /// Default (dataless) font style in the given colour. Every character
    /// advances by `size / 2` = 6 px, which makes positions easy to pin.
    fn colored(color: u32) -> TextStyle {
        TextStyle {
            color,
            ..TextStyle::default()
        }
    }

    fn demo_style(size: Scalar) -> TextStyle {
        let tf = Typeface::from_data(DEMO_TTF.to_vec()).expect("parse demo.ttf");
        TextStyle {
            font: Font::new(Arc::new(tf), size),
            ..TextStyle::default()
        }
    }

    fn paragraph(style: ParagraphStyle, spans: &[(&str, TextStyle)]) -> Paragraph {
        let mut builder = ParagraphBuilder::new(style);
        for (text, text_style) in spans {
            builder.push_style(text_style);
            builder.add_text(text);
            builder.pop();
        }
        builder.build()
    }

    fn line_colors(line: &TextLine) -> Vec<u32> {
        line.fragments.iter().map(|f| f.style.color).collect()
    }

    fn assert_all_finite(p: &Paragraph) {
        assert!(p.height().is_finite());
        assert!(p.bounds().right.is_finite() && p.bounds().bottom.is_finite());
        for line in p.lines() {
            assert!(line.width.is_finite() && line.baseline.is_finite());
            assert!(line.bounds.left.is_finite() && line.bounds.right.is_finite());
            for frag in &line.fragments {
                assert_eq!(frag.glyphs.len(), frag.positions.len());
                for pos in &frag.positions {
                    assert!(pos.x.is_finite() && pos.y.is_finite(), "{pos:?}");
                }
            }
        }
    }

    #[test]
    fn test_paragraph_builder() {
        let style = ParagraphStyle::default();
        let mut builder = ParagraphBuilder::new(style);
        builder.add_text("Hello, world!");
        let paragraph = builder.build();
        assert!(!paragraph.laid_out);
        assert!(paragraph.to_text_blob().is_none(), "no blob before layout");
    }

    #[test]
    fn test_paragraph_layout() {
        // Default font, size 12: 6 px per character, line height 12.
        // "Hello, world! This is a test." at width 100 wraps as
        // "Hello, world!" (78) / "This is a test." (90).
        let mut p = paragraph(
            ParagraphStyle::default(),
            &[("Hello, world! This is a test.", TextStyle::default())],
        );
        p.layout(100.0);

        assert!(p.laid_out);
        assert_eq!(p.line_count(), 2);
        assert_eq!(p.line_width(0), Some(78.0));
        assert_eq!(p.line_width(1), Some(90.0));
        assert_eq!(p.height(), 24.0);
        assert_eq!(p.longest_line(), 90.0);
    }

    // ------------------------------------------------------------------
    // BiDi
    // ------------------------------------------------------------------

    #[test]
    fn visual_order_implements_rule_l2() {
        assert_eq!(visual_order(&[]), Vec::<usize>::new());
        assert_eq!(visual_order(&[0, 0, 0]), vec![0, 1, 2]);
        // An RTL run inside LTR text is reversed in place.
        assert_eq!(visual_order(&[0, 1, 1, 0]), vec![0, 2, 1, 3]);
        // RTL paragraph with an embedded LTR (level 2) run: the inner run
        // keeps its own order while the line as a whole is reversed.
        assert_eq!(visual_order(&[1, 2, 2, 1]), vec![3, 1, 2, 0]);
        assert_eq!(visual_order(&[1, 1, 1]), vec![2, 1, 0]);
    }

    #[test]
    fn hebrew_two_words_are_placed_right_to_left() {
        // Regression: words were always laid out left-to-right in logical
        // order, so "שלום עולם" rendered with the first word on the left.
        let mut p = paragraph(
            ParagraphStyle::default(),
            &[
                ("שלום", colored(RED)),
                (" ", colored(GREEN)),
                ("עולם", colored(BLUE)),
            ],
        );
        p.layout(1000.0);
        assert_eq!(p.line_count(), 1);
        let line = &p.lines()[0];
        // Visual order: second word, space, first word.
        assert_eq!(line_colors(line), vec![BLUE, GREEN, RED]);
        assert_eq!(line.fragments[0].positions[0].x, 0.0);
        assert_eq!(line.fragments[1].positions[0].x, 24.0);
        assert_eq!(line.fragments[2].positions[0].x, 30.0);
        assert_eq!(line.width, 54.0);
    }

    #[test]
    fn hebrew_two_words_single_run_keep_both_words() {
        // Same text as one span: a single 9-glyph fragment, 54 px wide.
        let mut p = paragraph(
            ParagraphStyle::default(),
            &[("שלום עולם", TextStyle::default())],
        );
        p.layout(1000.0);
        let line = &p.lines()[0];
        assert_eq!(line.fragments.len(), 1);
        assert_eq!(line.fragments[0].glyphs.len(), 9);
        assert_eq!(line.width, 54.0);
    }

    #[test]
    fn mixed_cyrillic_and_hebrew_keeps_cyrillic_left_to_right() {
        // LTR paragraph: Cyrillic first (left), Hebrew after it.
        let mut p = paragraph(
            ParagraphStyle::default(),
            &[("Привет, ", colored(RED)), ("שלום", colored(BLUE))],
        );
        p.layout(1000.0);
        let line = &p.lines()[0];
        assert_eq!(line_colors(line), vec![RED, BLUE]);
        assert_eq!(line.fragments[1].positions[0].x, 48.0);

        // The two scripts in ONE unbroken word must still be split into an
        // LTR cluster and an RTL cluster. Regression: the whole word was
        // shaped right-to-left because Cyrillic was not "strong LTR",
        // which reversed the Cyrillic glyphs.
        let run = TextRun {
            text: "Приветשלום".to_string(),
            style: demo_style(20.0),
        };
        let bidi = BidiInfo::new(&run.text, Some(Level::ltr()));
        let mut clusters = Vec::new();
        Paragraph::shape_run_into_clusters(
            &Shaper::new(),
            (0, &run),
            None,
            &bidi.levels,
            Level::ltr(),
            &mut (ShapeBudget::new(), GlyphWorkBudget::new()),
            &mut clusters,
        );
        assert_eq!(clusters.len(), 2);
        assert_eq!(clusters[0].level, 0);
        assert_eq!(clusters[1].level, 1);
        let offsets = |c: &Cluster| c.glyphs.iter().map(|g| g.cluster).collect::<Vec<u32>>();
        // Cyrillic: logical == visual, byte offsets ascending (2 bytes each).
        assert_eq!(offsets(&clusters[0]), vec![0, 2, 4, 6, 8, 10]);
        // Hebrew: visual order is reversed.
        assert_eq!(offsets(&clusters[1]), vec![6, 4, 2, 0]);
    }

    #[test]
    fn a_tab_keeps_right_to_left_columns_in_paragraph_order() {
        let order = |separator: &str, direction: TextDirection| {
            let style = ParagraphStyle {
                text_direction: direction,
                ..ParagraphStyle::default()
            };
            let mut p = paragraph(
                style,
                &[
                    ("אב", colored(RED)),
                    (separator, colored(GREEN)),
                    ("גד", colored(BLUE)),
                ],
            );
            p.layout(1000.0);
            line_colors(&p.lines()[0])
        };
        // A space between two Hebrew words is part of the right-to-left
        // run: the second word is on the left.
        assert_eq!(order(" ", TextDirection::Ltr), vec![BLUE, GREEN, RED]);
        // Regression: a TAB (a segment separator, UAX #9 rule L1) was
        // treated the same, so the columns of a left-to-right paragraph
        // came out in reverse order.
        assert_eq!(order("\t", TextDirection::Ltr), vec![RED, GREEN, BLUE]);
        // So are U+001F (segment separator) and U+001C (paragraph
        // separator), and whitespace before a separator belongs to it.
        assert_eq!(order("\u{1F}", TextDirection::Ltr), vec![RED, GREEN, BLUE]);
        assert_eq!(order("\u{1C}", TextDirection::Ltr), vec![RED, GREEN, BLUE]);
        assert_eq!(order("  \t", TextDirection::Ltr), vec![RED, GREEN, BLUE]);
        // In a right-to-left paragraph the order is the paragraph's, too.
        assert_eq!(order("\t", TextDirection::Rtl), vec![BLUE, GREEN, RED]);

        // Whitespace *after* the separator keeps its resolved level.
        let text = "אב\t גד";
        let bidi = BidiInfo::new(text, Some(Level::ltr()));
        let levels = levels_with_separators_reset(&bidi, Level::ltr());
        let numbers: Vec<u8> = text
            .char_indices()
            .map(|(at, _)| levels[at].number())
            .collect();
        assert_eq!(numbers, vec![1, 1, 0, 1, 1, 1]);
    }

    #[test]
    fn word_spacing_is_added_once_to_whitespace_a_tab_splits_by_level() {
        // In a right-to-left paragraph the TAB of "x\t e" is at level 1
        // and the SPACE after it at level 2 (between TAB and "e" it
        // resolves with the Latin): two clusters of one stretch.
        let width = |text: &str, word_spacing: Scalar| {
            let style = ParagraphStyle {
                text_direction: TextDirection::Rtl,
                ..ParagraphStyle::default()
            };
            let text_style = TextStyle {
                word_spacing,
                ..colored(RED)
            };
            let mut p = paragraph(style, &[(text, text_style)]);
            p.layout(1000.0);
            assert_eq!(p.line_count(), 1);
            p.lines()[0].width
        };
        let plain = width("x\t e", 0.0);
        assert!((width("x\t e", 7.0) - plain - 7.0).abs() < 1e-4);
        // As for whitespace that is one cluster.
        assert!((width("x  e", 7.0) - width("x  e", 0.0) - 7.0).abs() < 1e-4);
        assert!((width("x\t e", 0.0) - width("x  e", 0.0)).abs() < 1e-4);
    }

    #[test]
    fn rtl_paragraph_reverses_the_line_and_keeps_latin_readable() {
        let style = ParagraphStyle {
            text_direction: TextDirection::Rtl,
            text_align: TextAlign::Start,
            ..ParagraphStyle::default()
        };
        let mut p = paragraph(
            style,
            &[
                ("abc", colored(RED)),
                (" ", colored(GREEN)),
                ("שלום", colored(BLUE)),
            ],
        );
        p.layout(100.0);
        let line = &p.lines()[0];
        // RTL paragraph: first logical item ends up on the right.
        assert_eq!(line_colors(line), vec![BLUE, GREEN, RED]);
        // "abc" stays in LTR glyph order (ASCII glyph ids are the
        // codepoints for the dataless typeface).
        assert_eq!(line.fragments[2].glyphs, vec![97, 98, 99]);
        // Start-aligned in an RTL paragraph == flush right: content is
        // 48 px wide in a 100 px box.
        assert_eq!(line.fragments[0].positions[0].x, 52.0);
        assert_eq!(line.fragments[2].positions[2].x, 94.0);
    }

    #[test]
    fn default_alignment_is_start_so_rtl_paragraphs_are_flush_right() {
        // Skia's ParagraphStyle defaults to TextAlign::kStart.
        assert_eq!(ParagraphStyle::default().text_align, TextAlign::Start);
        let style = ParagraphStyle {
            text_direction: TextDirection::Rtl,
            ..ParagraphStyle::default()
        };
        let mut p = paragraph(style, &[("שלום", colored(BLUE))]);
        p.layout(100.0);
        let line = &p.lines()[0];
        assert!(
            (line.fragments[0].positions[0].x - (100.0 - line.width)).abs() < 1e-4,
            "RTL text must start at the right edge"
        );
        // Left-to-right paragraphs still start at the left edge.
        let mut p = paragraph(ParagraphStyle::default(), &[("abc", colored(RED))]);
        p.layout(100.0);
        assert_eq!(p.lines()[0].fragments[0].positions[0].x, 0.0);
    }

    #[test]
    fn fallback_shape_uses_byte_clusters_and_visual_order() {
        let font = Font::default();
        let ltr = fallback_shape("aé", &font, false, &mut GlyphWorkBudget::new());
        assert_eq!(
            ltr.iter().map(|g| g.cluster).collect::<Vec<_>>(),
            vec![0, 1]
        );
        let rtl = fallback_shape("אבa", &font, true, &mut GlyphWorkBudget::new());
        assert_eq!(
            rtl.iter().map(|g| g.cluster).collect::<Vec<_>>(),
            vec![4, 2, 0]
        );
        assert_eq!(rtl[0].glyph_id.0, 97);
    }

    // ------------------------------------------------------------------
    // Line breaking details
    // ------------------------------------------------------------------

    #[test]
    fn trailing_whitespace_does_not_shift_right_alignment() {
        // Regression: the space before a hard newline was counted in the
        // line width, so right-aligned "Hello" sat one space short.
        let style = ParagraphStyle {
            text_align: TextAlign::Right,
            ..ParagraphStyle::default()
        };
        let mut p = paragraph(style, &[("Hello \nWorld  ", TextStyle::default())]);
        p.layout(100.0);
        assert_eq!(p.line_count(), 2);
        assert_eq!(p.line_width(0), Some(30.0));
        assert_eq!(p.line_width(1), Some(30.0));
        for line in p.lines() {
            assert_eq!(line.fragments[0].glyphs.len(), 5);
            assert_eq!(line.fragments[0].positions[0].x, 70.0);
            // The line box itself stays the paragraph box.
            assert_eq!(line.bounds.left, 0.0);
            assert_eq!(line.bounds.right, 100.0);
        }
    }

    #[test]
    fn trailing_space_at_the_wrap_edge_does_not_add_an_empty_line() {
        // Regression: at width 30 "Hello" fits exactly, the following
        // space overflowed and flushed the line, and the hard newline then
        // flushed a second, empty line: 3 lines / height 36.
        let text = "Hello \nWorld";
        let mut p = paragraph(ParagraphStyle::default(), &[(text, TextStyle::default())]);
        p.layout(f32::INFINITY);
        assert_eq!(p.max_intrinsic_width(), 30.0);
        p.layout(30.0);
        assert_eq!(p.line_count(), 2);
        assert_eq!(p.height(), 24.0);
        assert_eq!(p.line_width(0), Some(30.0));
        assert_eq!(p.line_width(1), Some(30.0));
        assert_eq!(p.lines()[0].fragments[0].glyphs.len(), 5);

        // Whitespace hangs: a long run of spaces after a full line never
        // wraps, and the next word still breaks at it.
        let mut p = paragraph(
            ParagraphStyle::default(),
            &[("Hello      World", TextStyle::default())],
        );
        p.layout(30.0);
        assert_eq!(p.line_count(), 2);
        assert_eq!(p.line_width(0), Some(30.0));
        assert_eq!(p.lines()[1].fragments[0].positions[0].x, 0.0);

        // A space in a different style after the break does not start the
        // next line either.
        let mut p = paragraph(
            ParagraphStyle::default(),
            &[
                ("Hello ", colored(RED)),
                (" ", colored(GREEN)),
                ("World", colored(BLUE)),
            ],
        );
        p.layout(30.0);
        assert_eq!(p.line_count(), 2);
        assert_eq!(line_colors(&p.lines()[1]), vec![BLUE]);
        assert_eq!(p.lines()[1].fragments[0].positions[0].x, 0.0);
    }

    #[test]
    fn non_breaking_space_is_not_a_break_opportunity() {
        // "AA\u{A0}BB CC" at width 30: the NBSP keeps "AA BB" (5 glyphs,
        // 30 px) together; the only break is at the ordinary space.
        let mut p = paragraph(
            ParagraphStyle::default(),
            &[("AA\u{00A0}BB CC", TextStyle::default())],
        );
        p.layout(30.0);
        assert_eq!(p.line_count(), 2);
        assert_eq!(p.lines()[0].fragments[0].glyphs.len(), 5);
        assert_eq!(p.line_width(0), Some(30.0));
        assert_eq!(p.lines()[1].fragments[0].glyphs.len(), 2);
        // At width 0 every word is wider than the line and is broken
        // between grapheme clusters, one per line (as in Skia): the NBSP
        // is then one of the seven pieces, the ordinary space is dropped.
        p.layout(0.0);
        assert_eq!(p.line_count(), 7);
        for line in p.lines() {
            assert_eq!(line.fragments[0].glyphs.len(), 1);
        }

        assert_eq!(LineBreaker::new("a\u{00A0}b c").breaks(), &[5, 6]);
    }

    #[test]
    fn trailing_newline_produces_a_final_empty_line() {
        let mut p = paragraph(ParagraphStyle::default(), &[("A\n", TextStyle::default())]);
        p.layout(100.0);
        assert_eq!(p.line_count(), 2, "Skia: \"A\\n\" has two lines");
        assert_eq!(p.lines()[1].fragments.len(), 0);
        assert_eq!(p.height(), 24.0);

        // ... but max_lines still caps it.
        let style = ParagraphStyle {
            max_lines: 1,
            ..ParagraphStyle::default()
        };
        let mut p = paragraph(style, &[("A\n", TextStyle::default())]);
        p.layout(100.0);
        assert_eq!(p.line_count(), 1);

        // No trailing newline, no extra line.
        let mut p = paragraph(ParagraphStyle::default(), &[("A", TextStyle::default())]);
        p.layout(100.0);
        assert_eq!(p.line_count(), 1);
    }

    fn ellipsized(text: &str, max_lines: usize, width: Scalar) -> Paragraph {
        let style = ParagraphStyle {
            max_lines,
            ellipsis: Some("...".to_owned()),
            ..ParagraphStyle::default()
        };
        let mut p = paragraph(style, &[(text, colored(RED))]);
        p.layout(width);
        p
    }

    fn line_glyphs(line: &TextLine) -> Vec<u16> {
        line.fragments
            .iter()
            .flat_map(|f| f.glyphs.clone())
            .collect()
    }

    #[test]
    fn max_lines_truncation_appends_the_ellipsis_to_the_last_line() {
        // 6 px per character. "aaa bbb" (42) does not fit 40, so the
        // single line is "aaa" (18) and "..." (18) fits behind it.
        let p = ellipsized("aaa bbb ccc", 1, 40.0);
        assert_eq!(p.line_count(), 1);
        let line = &p.lines()[0];
        assert_eq!(line_glyphs(line), vec![97, 97, 97, 46, 46, 46]);
        assert_eq!(line.width, 36.0);
        let xs: Vec<Scalar> = line.fragments[0].positions.iter().map(|p| p.x).collect();
        assert_eq!(xs, vec![0.0, 6.0, 12.0, 18.0, 24.0, 30.0]);

        // The second of two lines is the one ellipsized.
        let p = ellipsized("aaa bbb ccc", 2, 40.0);
        assert_eq!(p.line_count(), 2);
        assert_eq!(line_glyphs(&p.lines()[0]), vec![97, 97, 97]);
        assert_eq!(line_glyphs(&p.lines()[1]), vec![98, 98, 98, 46, 46, 46]);
    }

    #[test]
    fn the_ellipsis_replaces_graphemes_until_it_fits() {
        // "abcdef" (36) fills the line; the ellipsis needs 18 of the 40,
        // so "def" makes way for it.
        let p = ellipsized("abcdef ghi", 1, 40.0);
        let line = &p.lines()[0];
        assert_eq!(line_glyphs(line), vec![97, 98, 99, 46, 46, 46]);
        assert_eq!(line.width, 36.0);
        // An ellipsis that does not fit even on an empty line is left out,
        // as in Skia, and the line keeps its text.
        let p = ellipsized("aaaa bbbb", 1, 10.0);
        assert_eq!(line_glyphs(&p.lines()[0]), vec![97]);
    }

    #[test]
    fn no_ellipsis_without_truncation_or_after_a_hard_break() {
        // Everything fits.
        let p = ellipsized("abc", 1, 100.0);
        assert_eq!(line_glyphs(&p.lines()[0]), vec![97, 98, 99]);
        // Skia adds no ellipsis to a last line a hard break ended.
        let p = ellipsized("A\nB", 1, 100.0);
        assert_eq!(p.line_count(), 1);
        assert_eq!(line_glyphs(&p.lines()[0]), vec![65]);
        // An empty ellipsis string is no ellipsis.
        let style = ParagraphStyle {
            max_lines: 1,
            ellipsis: Some(String::new()),
            ..ParagraphStyle::default()
        };
        let mut p = paragraph(style, &[("aaa bbb", colored(RED))]);
        p.layout(40.0);
        assert_eq!(line_glyphs(&p.lines()[0]), vec![97, 97, 97]);
    }

    #[test]
    fn an_ellipsis_with_unlimited_lines_keeps_one_line() {
        // Skia's TextWrapper: with an ellipsis and no max_lines, the first
        // line is the last one.
        let p = ellipsized("aaa bbb ccc", 0, 40.0);
        assert_eq!(p.line_count(), 1);
        assert_eq!(line_glyphs(&p.lines()[0]), vec![97, 97, 97, 46, 46, 46]);
    }

    #[test]
    fn a_right_to_left_line_ends_with_the_ellipsis_on_its_left() {
        let style = ParagraphStyle {
            max_lines: 1,
            ellipsis: Some("...".to_owned()),
            text_direction: TextDirection::Rtl,
            ..ParagraphStyle::default()
        };
        let mut p = paragraph(style, &[("אבג דהו", colored(RED))]);
        p.layout(40.0);
        let line = &p.lines()[0];
        let glyphs = line_glyphs(line);
        assert_eq!(glyphs.len(), 6);
        assert_eq!(glyphs[..3], [46, 46, 46]);
        // Flush right (TextAlign::Start): the line spans [4, 40].
        assert_eq!(line.width, 36.0);
        assert_eq!(line.fragments[0].positions[0].x, 4.0);
    }

    #[test]
    fn empty_paragraph_is_one_empty_line_of_the_default_height() {
        // Skia: an empty paragraph has one (empty) line with the default
        // font's line height. Default font, size 12: 9.6 + 2.4 = 12.
        let mut p = paragraph(ParagraphStyle::default(), &[]);
        p.layout(100.0);
        assert_eq!(p.line_count(), 1);
        assert!(p.lines()[0].fragments.is_empty());
        assert!((p.height() - 12.0).abs() < 1e-4, "{}", p.height());
        assert!((p.lines()[0].baseline - 9.6).abs() < 1e-4);
        assert_eq!(p.line_width(0), Some(0.0));
        assert!(p.line_width(0).is_some_and(f32::is_sign_positive));
        assert!(p.to_text_blob().is_none(), "nothing to draw");
        // The simple layout agrees.
        let font = demo_style(12.0).font;
        let simple =
            crate::ParagraphLayout::layout("", &font, 100.0, &Shaper::new()).expect("layout");
        assert_eq!(simple.lines.len(), 1);
    }

    #[test]
    fn non_finite_width_does_not_push_glyphs_to_infinity() {
        // Regression: Right/Center alignment computed `inf - width` and
        // every glyph x (and the line bounds) became inf / NaN.
        for width in [f32::INFINITY, f32::NAN] {
            for align in [TextAlign::Right, TextAlign::Center, TextAlign::End] {
                let style = ParagraphStyle {
                    text_align: align,
                    ..ParagraphStyle::default()
                };
                let mut p = paragraph(style, &[("AA AA\nA", TextStyle::default())]);
                p.layout(width);
                assert_eq!(p.line_count(), 2, "no soft wrap at {width}");
                assert_all_finite(&p);
                // The box shrinks to the longest line (30 px).
                assert_eq!(p.bounds().right, 30.0);
                assert_eq!(p.lines()[0].fragments[0].positions[0].x, 0.0);
                assert_eq!(p.lines()[0].bounds.right, 30.0);
                let blob = p.to_text_blob().expect("blob");
                assert!(blob.bounds().is_finite());
            }
        }
    }

    #[test]
    fn zero_and_negative_widths_put_each_grapheme_on_its_own_line() {
        // Every word is wider than such a line, so each is broken between
        // grapheme clusters with (at least) one per line, as in Skia.
        for width in [0.0, -50.0] {
            let mut p = paragraph(
                ParagraphStyle::default(),
                &[("AA BB CC", TextStyle::default())],
            );
            p.layout(width);
            assert_eq!(p.line_count(), 6, "width {width}");
            for line in p.lines() {
                assert_eq!(line.fragments[0].glyphs.len(), 1);
            }
            assert_all_finite(&p);
        }
    }

    #[test]
    fn degenerate_font_sizes_lay_out_finite_and_terminate() {
        for size in [0.0, -3.0, f32::NAN, f32::INFINITY] {
            for style in [
                demo_style(size),
                TextStyle {
                    font: Font::from_size(size),
                    ..TextStyle::default()
                },
            ] {
                let mut p = paragraph(ParagraphStyle::default(), &[("AA AA\nAA", style)]);
                p.layout(10.0);
                assert_all_finite(&p);
                assert_eq!(p.height(), 0.0, "size {size} collapses to 0");
                assert_eq!(p.max_intrinsic_width(), 0.0);
            }
        }
    }

    #[test]
    fn multibyte_text_never_slices_inside_a_character() {
        // Accents, CJK, astral emoji, NBSP, combining mark, mixed RTL, and
        // whitespace runs of multi-byte spaces — at widths that force
        // breaks everywhere.
        let text = "héllo wörld\u{2003}\u{3000}日本語 😀👍🏽\n\u{00A0}e\u{0301} שלום-עולם مرحبا\n";
        for style in [TextStyle::default(), demo_style(10.0)] {
            for width in [0.0, 7.0, 40.0, 1000.0, f32::INFINITY] {
                let mut p = paragraph(ParagraphStyle::default(), &[(text, style.clone())]);
                p.layout(width);
                assert!(p.line_count() >= 3, "two hard breaks → at least 3 lines");
                assert_all_finite(&p);
            }
        }
        // With the dataless font every char is one glyph: at unbounded
        // width only whitespace at line ends is dropped.
        let mut p = paragraph(ParagraphStyle::default(), &[(text, TextStyle::default())]);
        p.layout(f32::INFINITY);
        let glyphs: usize = p
            .lines()
            .iter()
            .flat_map(|l| &l.fragments)
            .map(|f| f.glyphs.len())
            .sum();
        assert_eq!(glyphs, text.chars().filter(|&c| c != '\n').count());
    }

    #[test]
    fn max_intrinsic_width_is_the_unwrapped_width() {
        // Regression: it returned the longest *wrapped* line.
        let mut p = paragraph(
            ParagraphStyle::default(),
            &[("AA AA AA\nAAAA ", TextStyle::default())],
        );
        // "AAAA" (24) is wider than the line and breaks as "AAA" / "A".
        p.layout(20.0);
        assert_eq!(p.line_count(), 5);
        assert_eq!(p.longest_line(), 18.0); // "AAA"
        assert_eq!(p.max_intrinsic_width(), 48.0); // "AA AA AA"
        // Unwrapped, the two agree.
        p.layout(1000.0);
        assert_eq!(p.longest_line(), 48.0);
        assert_eq!(p.max_intrinsic_width(), 48.0);
    }

    #[test]
    fn spans_differing_only_in_font_flags_are_not_merged() {
        // Regression: `styles_eq` ignored embolden/edging/hinting/…, so
        // the second span was drawn with the first span's font.
        let plain = TextStyle::default();
        let mut bold = plain.clone();
        bold.font.set_embolden(true);
        let mut aliased = plain.clone();
        aliased.font.set_edging(crate::font::FontEdging::Alias);

        let mut p = paragraph(
            ParagraphStyle::default(),
            &[
                ("A", plain.clone()),
                ("B", bold),
                ("C", aliased),
                ("D", plain),
            ],
        );
        p.layout(1000.0);
        let blob = p.to_text_blob().expect("blob");
        assert_eq!(blob.runs().len(), 4);
        assert!(!blob.runs()[0].font.is_embolden());
        assert!(blob.runs()[1].font.is_embolden());
        assert_eq!(blob.runs()[2].font.edging(), crate::font::FontEdging::Alias);

        // Identical styles (same typeface Arc) still merge.
        let style = TextStyle::default();
        let mut p = paragraph(
            ParagraphStyle::default(),
            &[("A", style.clone()), ("B", style)],
        );
        p.layout(1000.0);
        assert_eq!(p.lines()[0].fragments.len(), 1);
    }

    #[test]
    fn text_blob_bounds_cover_every_line() {
        // Regression (GlyphRun::bounds ignored per-glyph y): a 3-line
        // paragraph's blob bounds only covered a band around y = 0.
        let mut p = paragraph(
            ParagraphStyle::default(),
            &[("A\nB\nC", TextStyle::default())],
        );
        p.layout(100.0);
        let blob = p.to_text_blob().expect("blob");
        let bounds = blob.bounds();
        for line in p.lines() {
            assert!(bounds.top <= line.baseline + line.ascent);
            assert!(bounds.bottom >= line.baseline + line.descent);
        }
        assert!(bounds.bottom >= p.height());
    }

    // ------------------------------------------------------------------
    // LineBreaker / Hyphenator
    // ------------------------------------------------------------------

    #[test]
    fn test_line_breaker() {
        assert_eq!(LineBreaker::new("Hello world").breaks(), &[6, 11]);
        assert_eq!(LineBreaker::new("a-b c").breaks(), &[2, 4, 5]);
        assert_eq!(LineBreaker::new("").breaks(), &[0]);
        // Multi-byte: offsets are byte offsets on char boundaries.
        let text = "é 日本";
        let breaker = LineBreaker::new(text);
        assert_eq!(breaker.breaks(), &[3, 9]);
        assert!(breaker.breaks().iter().all(|&b| text.is_char_boundary(b)));
        assert_eq!(breaker.find_break_before(5), 3);
        assert_eq!(breaker.find_break_before(2), 0);
    }

    #[test]
    fn line_breaker_does_not_duplicate_the_final_break() {
        // Regression: a trailing hyphen pushed `text.len()` twice.
        assert_eq!(LineBreaker::new("well-").breaks(), &[5]);
    }

    #[test]
    fn test_hyphenator() {
        // min_prefix 2 / min_suffix 3. "hyphenation" (11 chars): breaks
        // need a vowel/consonant change with >= 2 chars before and >= 3
        // after.
        let points = Hyphenator::default().hyphenate("hyphenation");
        assert_eq!(points, vec![4, 5, 6, 7, 8]);
    }

    #[test]
    fn hyphenator_honours_min_prefix_and_suffix_exactly() {
        // Regression (off-by-one): a break after exactly `min_prefix`
        // characters was rejected. "abide" → "ab-ide" is the only break
        // with >= 2 before and >= 3 after.
        assert_eq!(Hyphenator::new(2, 3).hyphenate("abide"), vec![2]);
        // Never at the very end, even with min_suffix 0.
        let points = Hyphenator::new(1, 0).hyphenate("abc");
        assert!(points.iter().all(|&p| p < 3), "{points:?}");
        // Too short for the constraints.
        assert_eq!(Hyphenator::new(2, 3).hyphenate("abcd").len(), 0);
    }

    #[test]
    fn hyphenator_handles_multibyte_and_huge_limits() {
        let word = "naïveté";
        let points = Hyphenator::new(1, 1).hyphenate(word);
        assert_ne!(points.len(), 0);
        assert!(points.iter().all(|&p| word.is_char_boundary(p)));
        // Regression: `min_prefix + min_suffix` overflowed (debug panic).
        assert_eq!(Hyphenator::new(usize::MAX, 1).hyphenate("hello").len(), 0);
        assert_eq!(Hyphenator::new(1, usize::MAX).hyphenate("hello").len(), 0);
        assert_eq!(Hyphenator::default().hyphenate("").len(), 0);
    }

    /// Default (dataless) font at `size` in `color`: `size / 2` per
    /// character, line height `size`.
    fn sized(size: Scalar, color: u32) -> TextStyle {
        TextStyle {
            font: Font::from_size(size),
            color,
            ..TextStyle::default()
        }
    }

    fn glyph_counts(p: &Paragraph) -> Vec<usize> {
        p.lines()
            .iter()
            .map(|l| l.fragments.iter().map(|f| f.glyphs.len()).sum())
            .collect()
    }

    fn line_widths(p: &Paragraph) -> Vec<Scalar> {
        p.lines().iter().map(|l| l.width).collect()
    }

    #[test]
    fn leading_whitespace_across_style_runs_makes_no_empty_line() {
        // Regression: " " (6 px) + " hello world" at 24 px (12 px per
        // character) in a 70 px box. "hello" (60) does not fit behind the
        // two spaces (18) but does on its own; the break popped only the
        // second space cluster and emitted the first as an empty line.
        let mut p = paragraph(
            ParagraphStyle::default(),
            &[(" ", sized(12.0, RED)), (" hello world", sized(24.0, BLUE))],
        );
        p.layout(70.0);
        assert_eq!(glyph_counts(&p), vec![5, 5]);
        assert_eq!(line_widths(&p), vec![60.0, 60.0]);
        assert_eq!(p.height(), 48.0);

        // The same after a hard break.
        let mut p = paragraph(
            ParagraphStyle::default(),
            &[
                ("A\n", sized(12.0, RED)),
                (" ", sized(12.0, GREEN)),
                (" hello", sized(24.0, BLUE)),
            ],
        );
        p.layout(70.0);
        assert_eq!(glyph_counts(&p), vec![1, 5]);
        assert_eq!(p.height(), 36.0);
    }

    #[test]
    fn a_word_that_fits_a_line_is_never_broken_at_a_style_or_bidi_boundary() {
        // "AA " (18) then a 36 px word made of two style runs, in a 40 px
        // box: the whole word moves to the next line.
        let mut p = paragraph(
            ParagraphStyle::default(),
            &[("AA BBB", colored(RED)), ("CCC", colored(BLUE))],
        );
        p.layout(40.0);
        assert_eq!(glyph_counts(&p), vec![2, 6]);
        assert_eq!(line_widths(&p), vec![12.0, 36.0]);
        // And a word of two bidi levels (Latin + Hebrew).
        let mut p = paragraph(
            ParagraphStyle::default(),
            &[("AA BBB\u{5d0}\u{5d1}\u{5d2}", TextStyle::default())],
        );
        p.layout(40.0);
        assert_eq!(glyph_counts(&p), vec![2, 6]);
    }

    #[test]
    fn a_word_wider_than_the_line_breaks_between_graphemes_whatever_its_runs() {
        // Skia's `TextWrapper`: a word wider than the line is broken
        // between grapheme clusters, as many per line as fit. "ABCDEFGHIJ"
        // is 60 px, the box 40: six characters, then four.
        let one_run: &[(&str, TextStyle)] = &[("ABCDEFGHIJ", TextStyle::default())];
        let two_styles: &[(&str, TextStyle)] = &[("ABCDE", colored(RED)), ("FGHIJ", colored(BLUE))];
        let two_levels: &[(&str, TextStyle)] = &[(
            "ABCDE\u{5d0}\u{5d1}\u{5d2}\u{5d3}\u{5d4}",
            TextStyle::default(),
        )];
        for spans in [one_run, two_styles, two_levels] {
            let mut p = paragraph(ParagraphStyle::default(), spans);
            p.layout(40.0);
            assert_eq!(glyph_counts(&p), vec![6, 4], "{:?}", spans[0].0);
            assert_eq!(line_widths(&p), vec![36.0, 24.0]);
        }
        // Regression: the two-style word broke at the style boundary
        // (5 + 5) and the single-style one not at all.
        let mut p = paragraph(ParagraphStyle::default(), two_styles);
        p.layout(40.0);
        assert_eq!(line_colors(&p.lines()[0]), vec![RED, BLUE]);
        assert_eq!(line_colors(&p.lines()[1]), vec![BLUE]);
    }

    #[test]
    fn an_over_long_word_starts_on_the_current_line_only_if_two_graphemes_fit() {
        // "AA " leaves 22 px of 40: three characters of the 60 px word
        // fit, so it starts there.
        let mut p = paragraph(
            ParagraphStyle::default(),
            &[("AA ABCDEFGHIJ", TextStyle::default())],
        );
        p.layout(40.0);
        assert_eq!(line_widths(&p), vec![36.0, 36.0, 6.0]);
        assert_eq!(glyph_counts(&p), vec![6, 6, 1]);
        // "AAAAA " leaves 4 px: nothing fits, so the word starts on the
        // next line (and the space before it is dropped).
        let mut p = paragraph(
            ParagraphStyle::default(),
            &[("AAAAA ABCDEFGHIJ", TextStyle::default())],
        );
        p.layout(40.0);
        assert_eq!(line_widths(&p), vec![30.0, 36.0, 24.0]);
        // A single character that fits is "very little space" too.
        let mut p = paragraph(
            ParagraphStyle::default(),
            &[("AAAA ABCDEFGHIJ", TextStyle::default())],
        );
        p.layout(40.0);
        assert_eq!(line_widths(&p), vec![24.0, 36.0, 24.0]);
    }

    #[test]
    fn an_over_long_word_is_never_broken_inside_a_grapheme_cluster() {
        // Four "e + combining acute" clusters, 12 px each, in a 15 px
        // box: one whole cluster (two glyphs) per line, never 2.5.
        let mut p = paragraph(
            ParagraphStyle::default(),
            &[("e\u{301}e\u{301}e\u{301}e\u{301}", TextStyle::default())],
        );
        p.layout(15.0);
        assert_eq!(glyph_counts(&p), vec![2, 2, 2, 2]);
        // Narrower than one cluster: still one whole cluster per line.
        p.layout(3.0);
        assert_eq!(glyph_counts(&p), vec![2, 2, 2, 2]);
        assert_all_finite(&p);
    }

    #[test]
    fn every_hard_line_break_character_breaks_the_line() {
        // LF, CR LF (one break), CR, VT, FF, NEL, LS, PS.
        let text = "a\nb\r\nc\rd\u{0B}e\u{0C}f\u{85}g\u{2028}h\u{2029}i";
        let mut p = paragraph(ParagraphStyle::default(), &[(text, TextStyle::default())]);
        p.layout(1000.0);
        assert_eq!(glyph_counts(&p), vec![1; 9]);
        assert_eq!(p.max_intrinsic_width(), 6.0);
        // CR LF split over two style runs is still one break.
        let mut p = paragraph(
            ParagraphStyle::default(),
            &[("a\r", colored(RED)), ("\nb", colored(BLUE))],
        );
        p.layout(1000.0);
        assert_eq!(glyph_counts(&p), vec![1, 1]);
        // A trailing CR LF opens one empty line, not two.
        let mut p = paragraph(
            ParagraphStyle::default(),
            &[("a\r\n", TextStyle::default())],
        );
        p.layout(1000.0);
        assert_eq!(glyph_counts(&p), vec![1, 0]);
    }

    #[test]
    fn a_tab_is_whitespace_with_the_glyph_and_advance_of_a_space() {
        // A font that maps SPACE (250 units) but not TAB, whose missing
        // glyph is 500 units wide.
        let font = Font::new(alphabet_font(), 20.0);
        let style = TextStyle {
            font: font.clone(),
            ..TextStyle::default()
        };
        let space = font.char_to_glyph(' ');
        assert_ne!(space, 0);
        assert_eq!(font.char_to_glyph('\t'), 0);
        let mut tabbed = paragraph(ParagraphStyle::default(), &[("a\ta", style.clone())]);
        tabbed.layout(1000.0);
        let mut spaced = paragraph(ParagraphStyle::default(), &[("a a", style)]);
        spaced.layout(1000.0);
        assert_eq!(tabbed.lines()[0].fragments[0].glyphs[1], space);
        assert_eq!(tabbed.line_width(0), spaced.line_width(0));
        // "a" is 300 units, the space 250: (300 + 250 + 300) * 20 / 1000.
        assert_eq!(tabbed.line_width(0), Some(17.0));
        // It is a break opportunity and is dropped at the end of a line.
        let mut p = paragraph(
            ParagraphStyle::default(),
            &[("AA\tBB\t", TextStyle::default())],
        );
        p.layout(20.0);
        assert_eq!(glyph_counts(&p), vec![2, 2]);
        assert_eq!(line_widths(&p), vec![12.0, 12.0]);
    }

    #[test]
    fn a_line_height_multiplier_that_is_not_positive_and_finite_is_ignored() {
        for height in [0.0, -1.0, f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            let style = ParagraphStyle {
                height,
                ..ParagraphStyle::default()
            };
            let mut p = paragraph(style, &[("A\nB", TextStyle::default())]);
            p.layout(100.0);
            assert_eq!(p.line_height(0), Some(12.0), "multiplier {height}");
            assert_eq!(p.height(), 24.0, "multiplier {height}");
            assert_all_finite(&p);
        }
        let style = ParagraphStyle {
            height: 1.5,
            ..ParagraphStyle::default()
        };
        let mut p = paragraph(style, &[("A\nB", TextStyle::default())]);
        p.layout(100.0);
        assert_eq!(p.height(), 36.0);
    }

    #[test]
    fn an_empty_line_has_width_positive_zero() {
        for text in [" ", "\n", "A\n\nB", "A\n "] {
            let mut p = paragraph(ParagraphStyle::default(), &[(text, TextStyle::default())]);
            p.layout(100.0);
            for line in p.lines() {
                assert!(line.width.is_sign_positive(), "{text:?}: {}", line.width);
            }
            assert!(p.longest_line().is_sign_positive());
        }
        assert!(Font::default().measure_text("").is_sign_positive());
    }

    // ------------------------------------------------------------------
    // Differential test: random paragraphs against a reference breaker
    // (whole words, greedy; a word wider than the line by graphemes) and
    // `unicode-bidi`'s own line reordering.
    // ------------------------------------------------------------------

    /// The characters of the differential test and their advances in
    /// font units (1000 per em), by glyph id minus one.
    const ALPHABET: &str = "abcdefgh\u{5d0}\u{5d1}\u{5d2}\u{5d3}\u{5d4}\u{5d5}0123,.-: ";

    fn alphabet_advance(index: usize) -> u16 {
        if ALPHABET.chars().nth(index) == Some(' ') {
            250
        } else {
            300 + u16::try_from(index * 137 % 450).unwrap_or(0)
        }
    }

    fn alphabet_font() -> crate::TypefaceRef {
        use crate::test_fonts::{metrics_font, triangle_outline};
        let count = ALPHABET.chars().count();
        let glyphs = vec![triangle_outline(); count + 1];
        let mut advances = vec![500u16];
        advances.extend((0..count).map(alphabet_advance));
        let chars: Vec<(u32, u16)> = {
            let mut pairs: Vec<(u32, u16)> = ALPHABET
                .chars()
                .enumerate()
                .map(|(i, c)| (u32::from(c), u16::try_from(i + 1).unwrap_or(0)))
                .collect();
            pairs.sort_unstable();
            pairs
        };
        Arc::new(Typeface::from_data(metrics_font(&glyphs, &advances, &chars)).expect("font"))
    }

    struct XorShift(u64);

    impl XorShift {
        fn below(&mut self, n: usize) -> usize {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            usize::try_from(self.0 % (n as u64)).unwrap_or(0)
        }
    }

    fn random_text(rng: &mut XorShift) -> String {
        let groups: [&[char]; 4] = [
            &['a', 'b', 'c', 'd', 'e', 'f', 'g', 'h'],
            &[
                '\u{5d0}', '\u{5d1}', '\u{5d2}', '\u{5d3}', '\u{5d4}', '\u{5d5}',
            ],
            &['0', '1', '2', '3'],
            &[',', '.', '-', ':'],
        ];
        let mut text = String::new();
        if rng.below(8) == 0 {
            text.push_str([" ", "  ", "\n", " \n"][rng.below(4)]);
        }
        for _ in 0..rng.below(12) {
            for _ in 0..=rng.below(2) {
                let group = groups[rng.below(3)];
                let long = rng.below(10) == 0;
                for _ in 0..=rng.below(if long { 24 } else { 7 }) {
                    text.push(group[rng.below(group.len())]);
                }
                if rng.below(5) == 0 {
                    text.push(groups[3][rng.below(4)]);
                }
            }
            text.push_str(
                [
                    " ", " ", " ", " ", " ", " ", "  ", "\n", " \n", "\n\n", "\n ",
                ][rng.below(11)],
            );
        }
        if rng.below(3) == 0 {
            text.truncate(text.trim_end().len());
        }
        text
    }

    /// The reference breaker: the content byte range of every line
    /// (`None` for an empty line), given the advance of every character.
    #[allow(
        clippy::neg_cmp_op_on_partial_ord,
        reason = "mirrors the comparisons of the layout under test"
    )]
    fn reference_lines(
        text: &str,
        advance: &dyn Fn(usize) -> Scalar,
        width: Scalar,
    ) -> Vec<Option<(usize, usize)>> {
        #[derive(Default)]
        struct Line {
            start: Option<usize>,
            content_end: Option<usize>,
            width: Scalar,
        }
        impl Line {
            fn take(&mut self) -> Option<(usize, usize)> {
                let line = std::mem::take(self);
                line.start.zip(line.content_end)
            }
            fn add(&mut self, at: usize, end: usize, width: Scalar, visible: bool) {
                self.start.get_or_insert(at);
                if visible {
                    self.content_end = Some(end);
                }
                self.width += width;
            }
        }
        let mut lines = Vec::new();
        let mut line = Line::default();
        let mut open = false;
        let chars: Vec<(usize, char)> = text.char_indices().collect();
        let mut i = 0;
        while i < chars.len() {
            let (at, ch) = chars[i];
            if ch == '\n' {
                lines.push(line.take());
                open = true;
                i += 1;
                continue;
            }
            open = false;
            if ch == ' ' {
                line.add(at, at + 1, advance(at), false);
                i += 1;
                continue;
            }
            let mut j = i;
            while j < chars.len() && !matches!(chars[j].1, ' ' | '\n') {
                j += 1;
            }
            let word = &chars[i..j];
            let end = chars.get(j).map_or(text.len(), |c| c.0);
            let word_width: Scalar = word.iter().map(|c| advance(c.0)).sum();
            if !(line.width + word_width > width) {
                line.add(at, end, word_width, true);
            } else if !(word_width > width) {
                if let Some(done) = line.take() {
                    lines.push(Some(done));
                }
                line.add(at, end, word_width, true);
            } else {
                let mut reach = line.width;
                let fit_here = word
                    .iter()
                    .take_while(|c| {
                        reach += advance(c.0);
                        !(reach > width)
                    })
                    .count();
                if line.start.is_some()
                    && fit_here < 2
                    && let Some(done) = line.take()
                {
                    lines.push(Some(done));
                }
                for &(at, ch) in word {
                    if line.width + advance(at) > width
                        && line.start.is_some()
                        && let Some(done) = line.take()
                    {
                        lines.push(Some(done));
                    }
                    line.add(at, at + ch.len_utf8(), advance(at), true);
                }
            }
            i = j;
        }
        if open || line.start.is_some() || lines.is_empty() {
            lines.push(line.take());
        }
        lines
    }

    #[test]
    #[allow(
        clippy::too_many_lines,
        reason = "one differential loop: generate, lay out, compare line by line"
    )]
    fn random_paragraphs_match_a_reference_breaker_and_unicode_bidi_reordering() {
        let typeface = alphabet_font();
        let glyph_char: std::collections::HashMap<u16, char> = ALPHABET
            .chars()
            .map(|c| (typeface.char_to_glyph(c), c))
            .collect();
        assert_eq!(glyph_char.len(), ALPHABET.chars().count());
        let styles = [
            TextStyle {
                font: Font::new(typeface.clone(), 10.0),
                color: RED,
                ..TextStyle::default()
            },
            TextStyle {
                font: Font::new(typeface.clone(), 20.0),
                color: GREEN,
                ..TextStyle::default()
            },
            TextStyle {
                font: Font::new(typeface, 14.0),
                color: BLUE,
                ..TextStyle::default()
            },
        ];
        let mut rng = XorShift(0x9E37_79B9_7F4A_7C15);
        let mut broken_words = 0usize;
        let mut reordered = 0usize;
        for case in 0..600 {
            let text = random_text(&mut rng);
            if text.is_empty() {
                continue;
            }
            // One to four style runs, cut at arbitrary characters.
            let starts: Vec<usize> = text.char_indices().map(|c| c.0).collect();
            let mut cuts: Vec<usize> = (0..rng.below(4))
                .map(|_| starts[rng.below(starts.len())])
                .collect();
            cuts.extend([0, text.len()]);
            cuts.sort_unstable();
            cuts.dedup();
            let spans: Vec<(&str, TextStyle)> = cuts
                .windows(2)
                .map(|w| (&text[w[0]..w[1]], styles[rng.below(styles.len())].clone()))
                .collect();
            let size_at = |at: usize| -> Scalar {
                let mut offset = 0;
                for (span, style) in &spans {
                    offset += span.len();
                    if at < offset {
                        return style.font.size();
                    }
                }
                0.0
            };
            let advance = |at: usize| -> Scalar {
                let ch = text[at..].chars().next().unwrap_or(' ');
                let index = ALPHABET.chars().position(|c| c == ch).unwrap_or(0);
                Scalar::from(alphabet_advance(index)) * size_at(at) / 1000.0
            };
            let width = match rng.below(16) {
                0 => f32::INFINITY,
                1 => 0.0,
                2 => -5.0,
                _ => 5.0 + Scalar::from(u16::try_from(rng.below(2500)).unwrap_or(0)) / 10.0,
            };
            let rtl = rng.below(2) == 0;
            // Left-aligned so every line starts at x = 0 (checked below).
            let style = ParagraphStyle {
                text_align: TextAlign::Left,
                text_direction: if rtl {
                    TextDirection::Rtl
                } else {
                    TextDirection::Ltr
                },
                ..ParagraphStyle::default()
            };
            let mut p = paragraph(style, &spans);
            p.layout(width);

            let expected = reference_lines(&text, &advance, width);
            let base = if rtl { Level::rtl() } else { Level::ltr() };
            let bidi = BidiInfo::new(&text, Some(base));
            let context = format!("case {case}: {text:?} width {width} rtl {rtl}");
            assert_eq!(p.line_count(), expected.len(), "{context}");
            for (line, range) in p.lines().iter().zip(&expected) {
                let ours: String = line
                    .fragments
                    .iter()
                    .flat_map(|f| f.glyphs.iter().map(|g| glyph_char[g]))
                    .collect();
                let (visual, line_width) = range.map_or((String::new(), 0.0), |(start, end)| {
                    let para = bidi
                        .paragraphs
                        .iter()
                        .find(|para| para.range.start <= start && start < para.range.end)
                        .expect("paragraph of the line");
                    let logical = &text[start..end];
                    let visual = bidi.reorder_line(para, start..end).into_owned();
                    if visual != logical {
                        reordered += 1;
                    }
                    let line_width: Scalar = logical
                        .char_indices()
                        .map(|(i, _)| advance(start + i))
                        .sum();
                    (visual, line_width)
                });
                assert_eq!(ours, visual, "{context}");
                assert!(
                    (line.width - line_width).abs() <= line_width.abs().mul_add(1e-4, 0.01),
                    "{context}: line width {} expected {line_width}",
                    line.width
                );
                let xs: Vec<Scalar> = line
                    .fragments
                    .iter()
                    .flat_map(|f| f.positions.iter().map(|pos| pos.x))
                    .collect();
                assert!(xs.windows(2).all(|w| w[0] <= w[1]), "{context}: {xs:?}");
                assert!(xs.first().is_none_or(|&x| x == 0.0), "{context}");
            }
            let words_broken = expected.windows(2).any(|w| match (w[0], w[1]) {
                (Some((_, end)), Some((start, _))) => end == start,
                _ => false,
            });
            if words_broken {
                broken_words += 1;
            }
        }
        // The corpus exercises what it is meant to.
        assert!(broken_words > 20, "{broken_words} cases broke a word");
        assert!(reordered > 100, "{reordered} lines were reordered");
    }
}
