//! Font configuration for text rendering.

use crate::typeface::{Typeface, TypefaceRef};
use skia_rs_core::{Matrix, Point, Scalar};
use std::sync::Arc;

/// Text baseline position.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[repr(u8)]
pub enum TextBaseline {
    /// Alphabetic baseline.
    #[default]
    Alphabetic = 0,
    /// Top of the em square.
    Top,
    /// Middle of the em square.
    Middle,
    /// Bottom of the em square.
    Bottom,
    /// Ideographic baseline.
    Ideographic,
    /// Hanging baseline.
    Hanging,
}

/// Font edging mode (how glyphs are rendered).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[repr(u8)]
pub enum FontEdging {
    /// Alias (no anti-aliasing).
    Alias = 0,
    /// Anti-aliased.
    #[default]
    AntiAlias,
    /// Subpixel anti-aliased.
    SubpixelAntiAlias,
}

/// Font hinting level.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[repr(u8)]
pub enum FontHinting {
    /// No hinting.
    None = 0,
    /// Slight hinting.
    Slight,
    /// Normal hinting.
    #[default]
    Normal,
    /// Full hinting.
    Full,
}

/// Font metrics.
#[derive(Debug, Clone, Copy, Default)]
pub struct FontMetrics {
    /// Distance above baseline (negative for above).
    pub ascent: Scalar,
    /// Distance below baseline (positive for below).
    pub descent: Scalar,
    /// Distance between baselines.
    pub leading: Scalar,
    /// Top of bounding box (negative for above baseline).
    pub top: Scalar,
    /// Bottom of bounding box.
    pub bottom: Scalar,
    /// Average character width.
    pub avg_char_width: Scalar,
    /// Maximum character width.
    pub max_char_width: Scalar,
    /// X-height (height of lowercase 'x').
    pub x_height: Scalar,
    /// Cap height (height of uppercase letters).
    pub cap_height: Scalar,
    /// Underline position.
    pub underline_position: Scalar,
    /// Underline thickness.
    pub underline_thickness: Scalar,
    /// Strikeout position.
    pub strikeout_position: Scalar,
    /// Strikeout thickness.
    pub strikeout_thickness: Scalar,
}

impl FontMetrics {
    /// Calculate the line height.
    #[inline]
    #[must_use]
    pub fn line_height(&self) -> Scalar {
        -self.ascent + self.descent + self.leading
    }
}

/// Compute screen-space underline `(position, thickness)` from the `post`
/// table's underline center `position` (font units, positive = above
/// baseline) and optional `thickness`.
///
/// Matches Skia's net result: `SkFontHost_FreeType.cpp` computes
/// `-(face->underline_position + face->underline_thickness / 2) / upem`, but
/// `FreeType` has already set `face->underline_position` to
/// `post.underlinePosition - post.underlineThickness / 2`, so the two
/// half-thicknesses cancel and the result is `-post.underlinePosition / upem`
/// (the Fontations backend reads the same value directly). `scale` is
/// `size / units_per_em`.
fn underline_metrics_from_post(
    position: i16,
    thickness: Option<i16>,
    scale: Scalar,
    size: Scalar,
) -> (Scalar, Scalar) {
    let screen_position = -Scalar::from(position) * scale;
    let screen_thickness = thickness.map_or(0.05 * size, |thick| Scalar::from(thick) * scale);
    (screen_position, screen_thickness)
}

/// Work one text-level call may spend on glyph outlines, colour layers
/// and varied advances: the default limit of a [`GlyphWorkBudget`].
///
/// Units are the font parser's own steps (see
/// [`Typeface::glyph_outline_cost`] and [`Typeface::color_glyph_cost`]),
/// roughly a nanosecond each, plus [`OUTLINE_SEGMENT_WORK`] per path
/// segment handed back. The limit keeps one call — whatever the text
/// length and however expensive each of its glyphs is within the
/// per-glyph budgets — to some tens of milliseconds of parser work and
/// about two million path segments. Ordinary text is nowhere near it: a
/// glyph costs a few thousand units the first time a typeface outlines
/// it and about a thousand afterwards.
pub const MAX_TEXT_CALL_WORK: u64 = 1 << 26;

/// Work a text-level call may spend per glyph of its text, on top of
/// [`MAX_TEXT_CALL_WORK`] ([`GlyphWorkBudget::for_glyphs`]).
///
/// A call that outlines or draws a text is allowed this much for each of
/// its glyphs, so that a long text of ordinary glyphs is never cut short:
/// measured, an ideograph of Microsoft `YaHei` costs 2000 to 2500 units
/// and a `COLR` glyph of Segoe UI Emoji about 7200 (30 000 of the former
/// through [`Font::text_path`] and 10 000 of the latter through the
/// canvas are outlined completely). A glyph may cost more than this
/// (up to its per-glyph budget); the call's fixed allowance covers a
/// few thousand of those.
pub const MAX_TEXT_GLYPH_WORK: u64 = 1 << 14;

/// Most work a budget made [for a text](GlyphWorkBudget::for_glyphs)
/// allows, however long the text.
///
/// That is about two seconds of parser work at worst. Text of ordinary glyphs reaches it after several hundred
/// thousand glyphs (an ideograph costs about 2000 units, a `COLR` emoji
/// about 7000). Not applied to a [trusted](Typeface::set_trusted)
/// typeface.
pub const MAX_TEXT_WORK_CEILING: u64 = 1 << 31;

/// Work charged per path segment (or flattened chord) a call emits. This
/// is what bounds the *size* of what a text-level call returns.
pub const OUTLINE_SEGMENT_WORK: u64 = 32;

/// Font sizes between which the fake-bold factor is interpolated
/// (`kStdFakeBoldInterpKeys`).
const FAKE_BOLD_SIZES: (Scalar, Scalar) = (9.0, 36.0);

/// Fake-bold stroke width as a fraction of the font size at the two
/// sizes of [`FAKE_BOLD_SIZES`] (`kStdFakeBoldInterpValues`).
const FAKE_BOLD_FACTORS: (Scalar, Scalar) = (1.0 / 24.0, 1.0 / 32.0);

/// How many times the usual per-glyph allowance a text-level call on an
/// emboldened font gets ([`Font::work_budget_for`]): about the number of
/// segments an emboldened outline has per segment of the plain one at
/// text sizes.
const EMBOLDEN_WORK_FACTOR: u64 = 16;

/// A work budget shared by the glyphs of one text-level operation.
///
/// Every per-glyph budget in this crate bounds what *one* glyph may cost;
/// a text of a hundred thousand glyphs multiplies that. The text-level
/// entry points of [`Font`] ([`Font::text_path`], [`Font::glyph_paths`],
/// [`Font::get_bounds`], [`Font::measure_text`],
/// [`Font::glyph_intercepts`], …), text blob building and paragraph
/// layout each charge every glyph's cost against one budget of
/// [`MAX_TEXT_CALL_WORK`] and, once it is exhausted, treat the remaining
/// glyphs as having no outline (an empty path, empty bounds, no colour
/// layers) and the plain `hmtx` advance.
///
/// Code that loops over glyphs itself — a renderer drawing a string —
/// should create one budget per drawing operation and use the
/// `*_with_budget` variants ([`Font::glyph_path_with_budget`],
/// [`Font::glyph_color_layers_with_budget`], …).
///
/// A renderer may also [grant](Self::grant_pixel_allowance) the budget a
/// pixel-work allowance (what drawing the glyphs' colour layers may cost
/// in pixels, which grows with the font size rather than the text
/// length) and [charge](Self::charge_pixels) pixel work to it before the
/// rest of the budget. The allowance belongs to the budget, not to the
/// call that grants it: grants do not add up, so the glyphs of every call
/// that shares one budget together spend at most its limit plus the
/// largest allowance granted.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GlyphWorkBudget {
    remaining: u64,
    /// The largest pixel-work allowance granted.
    pixel_allowance: u64,
    /// The pixel work charged to that allowance.
    pixels_spent: u64,
}

impl Default for GlyphWorkBudget {
    fn default() -> Self {
        Self::new()
    }
}

impl GlyphWorkBudget {
    /// A budget of [`MAX_TEXT_CALL_WORK`] units.
    #[must_use]
    pub const fn new() -> Self {
        Self::with_limit(MAX_TEXT_CALL_WORK)
    }

    /// A budget of `limit` units.
    #[must_use]
    pub const fn with_limit(limit: u64) -> Self {
        Self {
            remaining: limit,
            pixel_allowance: 0,
            pixels_spent: 0,
        }
    }

    /// A budget that never runs out, for callers that bound the work
    /// themselves or trust the font.
    #[must_use]
    pub const fn unlimited() -> Self {
        Self::with_limit(u64::MAX)
    }

    /// A budget for a call that handles `glyphs` glyphs:
    /// [`MAX_TEXT_CALL_WORK`] plus [`MAX_TEXT_GLYPH_WORK`] per glyph, but
    /// no more than [`MAX_TEXT_WORK_CEILING`].
    #[must_use]
    pub const fn for_glyphs(glyphs: usize) -> Self {
        let linear =
            MAX_TEXT_CALL_WORK.saturating_add((glyphs as u64).saturating_mul(MAX_TEXT_GLYPH_WORK));
        Self::with_limit(if linear < MAX_TEXT_WORK_CEILING {
            linear
        } else {
            MAX_TEXT_WORK_CEILING
        })
    }

    /// A budget for a call that handles `text`:
    /// [`for_glyphs`](Self::for_glyphs) of its number of characters.
    #[must_use]
    pub fn for_text(text: &str) -> Self {
        Self::for_glyphs(text.chars().count())
    }

    /// Units left.
    #[must_use]
    pub const fn remaining(&self) -> u64 {
        self.remaining
    }

    /// Whether the budget has been used up. Once it has, every further
    /// charge fails.
    #[must_use]
    pub const fn is_exhausted(&self) -> bool {
        self.remaining == 0
    }

    /// Take `work` units. Returns `false` — and exhausts the budget, so
    /// that later, cheaper glyphs are refused too and output stops at a
    /// well-defined point — when fewer are left.
    pub const fn charge(&mut self, work: u64) -> bool {
        if work > self.remaining {
            self.remaining = 0;
            false
        } else {
            self.remaining -= work;
            true
        }
    }

    /// Grant the budget a pixel-work allowance of `allowance` units, for
    /// [`charge_pixels`](Self::charge_pixels) to spend first.
    ///
    /// Grants do not add up: the allowance becomes the largest granted so
    /// far, of which what earlier charges spent stays spent. A renderer
    /// grants one per drawing call (sized for its target); calls sharing
    /// a budget then share one allowance.
    pub const fn grant_pixel_allowance(&mut self, allowance: u64) {
        if allowance > self.pixel_allowance {
            self.pixel_allowance = allowance;
        }
    }

    /// Pixel-work allowance left ([`grant_pixel_allowance`](Self::grant_pixel_allowance)).
    #[must_use]
    pub const fn pixel_allowance_remaining(&self) -> u64 {
        self.pixel_allowance - self.pixels_spent
    }

    /// Take `work` units of pixel work: from the pixel allowance first,
    /// the rest as [`charge`](Self::charge) takes it. Returns `false`
    /// (exhausting the budget) when they cannot cover it.
    pub const fn charge_pixels(&mut self, work: u64) -> bool {
        let left = self.pixel_allowance_remaining();
        let allowed = if work < left { work } else { left };
        self.pixels_spent += allowed;
        self.charge(work - allowed)
    }
}

/// A font configuration (typeface + size + options).
///
/// Corresponds to Skia's `SkFont`.
#[derive(Debug, Clone)]
#[allow(
    clippy::struct_excessive_bools,
    reason = "mirrors SkFont's fixed boolean flag set (subpixel, forceAutoHinting, embeddedBitmaps, linearMetrics, embolden)"
)]
pub struct Font {
    /// The typeface.
    typeface: TypefaceRef,
    /// Font size in points.
    size: Scalar,
    /// Horizontal scale factor.
    scale_x: Scalar,
    /// Skew factor for oblique simulation.
    skew_x: Scalar,
    /// Font edging mode.
    edging: FontEdging,
    /// Font hinting level.
    hinting: FontHinting,
    /// Enable subpixel positioning.
    subpixel: bool,
    /// Force auto-hinting.
    force_auto_hinting: bool,
    /// Embed bitmaps in outlines.
    embedded_bitmaps: bool,
    /// Enable linear metrics.
    linear_metrics: bool,
    /// Embolden the font.
    embolden: bool,
}

impl Default for Font {
    fn default() -> Self {
        Self::new(Arc::new(Typeface::default_typeface()), 12.0)
    }
}

/// Clamp a requested font size to a usable value.
///
/// Matches `SkFont`'s `valid_size` contract: a negative, NaN or infinite
/// size is not drawable, so it collapses to 0 rather than poisoning every
/// derived metric, advance and outline coordinate with non-finite values.
const fn sanitize_size(size: Scalar) -> Scalar {
    if size.is_finite() && size > 0.0 {
        size
    } else {
        0.0
    }
}

impl Font {
    /// Create a new font with the given typeface and size.
    ///
    /// A negative or non-finite `size` is clamped to 0.
    #[must_use]
    pub const fn new(typeface: TypefaceRef, size: Scalar) -> Self {
        Self {
            typeface,
            size: sanitize_size(size),
            scale_x: 1.0,
            skew_x: 0.0,
            edging: FontEdging::AntiAlias,
            hinting: FontHinting::Normal,
            subpixel: false,
            force_auto_hinting: false,
            embedded_bitmaps: true,
            linear_metrics: false,
            embolden: false,
        }
    }

    /// Create a font with default typeface.
    #[must_use]
    pub fn from_size(size: Scalar) -> Self {
        Self::new(Arc::new(Typeface::default_typeface()), size)
    }

    /// Get the typeface.
    #[inline]
    #[must_use]
    pub fn typeface(&self) -> Option<&Typeface> {
        Some(self.typeface.as_ref())
    }

    /// Get the typeface reference.
    #[inline]
    #[must_use]
    pub const fn typeface_ref(&self) -> &TypefaceRef {
        &self.typeface
    }

    /// Set the typeface.
    #[inline]
    pub fn set_typeface(&mut self, typeface: TypefaceRef) -> &mut Self {
        self.typeface = typeface;
        self
    }

    /// Get the font size.
    #[inline]
    #[must_use]
    pub const fn size(&self) -> Scalar {
        self.size
    }

    /// Set the font size.
    ///
    /// A negative or non-finite `size` is clamped to 0.
    #[inline]
    pub const fn set_size(&mut self, size: Scalar) -> &mut Self {
        self.size = sanitize_size(size);
        self
    }

    /// Get the horizontal scale.
    #[inline]
    #[must_use]
    pub const fn scale_x(&self) -> Scalar {
        self.scale_x
    }

    /// Set the horizontal scale.
    ///
    /// A non-finite `scale` resets the scale to 1.0.
    #[inline]
    pub const fn set_scale_x(&mut self, scale: Scalar) -> &mut Self {
        self.scale_x = if scale.is_finite() { scale } else { 1.0 };
        self
    }

    /// Get the skew factor.
    #[inline]
    #[must_use]
    pub const fn skew_x(&self) -> Scalar {
        self.skew_x
    }

    /// Set the skew factor.
    ///
    /// A non-finite `skew` resets the skew to 0.0.
    #[inline]
    pub const fn set_skew_x(&mut self, skew: Scalar) -> &mut Self {
        self.skew_x = if skew.is_finite() { skew } else { 0.0 };
        self
    }

    /// Get the edging mode.
    #[inline]
    #[must_use]
    pub const fn edging(&self) -> FontEdging {
        self.edging
    }

    /// Set the edging mode.
    #[inline]
    pub const fn set_edging(&mut self, edging: FontEdging) -> &mut Self {
        self.edging = edging;
        self
    }

    /// Get the hinting level.
    #[inline]
    #[must_use]
    pub const fn hinting(&self) -> FontHinting {
        self.hinting
    }

    /// Set the hinting level.
    #[inline]
    pub const fn set_hinting(&mut self, hinting: FontHinting) -> &mut Self {
        self.hinting = hinting;
        self
    }

    /// Check if subpixel positioning is enabled.
    #[inline]
    #[must_use]
    pub const fn is_subpixel(&self) -> bool {
        self.subpixel
    }

    /// Set subpixel positioning.
    #[inline]
    pub const fn set_subpixel(&mut self, subpixel: bool) -> &mut Self {
        self.subpixel = subpixel;
        self
    }

    /// Check if emboldening is enabled.
    #[inline]
    #[must_use]
    pub const fn is_embolden(&self) -> bool {
        self.embolden
    }

    /// Set emboldening ("fake bold"), as `SkFont::setEmbolden`.
    ///
    /// An emboldened font draws every glyph outline stroked-and-filled
    /// with a stroke of [`Self::embolden_extra`] pixels, as Skia's
    /// `SkScalerContext` does: the outline grows by half of that on every
    /// side. It applies, consistently, to
    ///
    /// - [`Self::glyph_path`], [`Self::glyph_paths`] and
    ///   [`Self::text_path`]: the path is the union (under the non-zero
    ///   fill rule) of the outline and its stroke, built in the font's
    ///   unscaled, unskewed space and then mapped by `scale_x` / `skew_x`
    ///   like any glyph path. Joins are round (Skia's are mitered), so
    ///   the outset is exactly `extra / 2` everywhere;
    /// - [`Self::glyph_bounds`], [`Self::glyph_bounds_batch`] and
    ///   [`Self::get_bounds`]: the plain bounds grown by `extra / 2`
    ///   above and below and by `(|scale_x| + |skew_x|) * extra / 2` left
    ///   and right, which bounds the emboldened path;
    /// - [`Self::glyph_advance`] and everything built on it
    ///   ([`Self::measure_text`], [`Self::get_widths`],
    ///   [`Self::glyph_positions`], text blobs): a glyph with a non-zero
    ///   advance advances by `extra * scale_x` more, a zero-advance glyph
    ///   (a combining mark) stays at zero — what `FreeType`'s emboldening
    ///   does for Skia;
    /// - shaping ([`crate::Shaper`]) and paragraph layout, whose
    ///   advances grow the same way (Skia's shaper asks the font for its
    ///   advances, so they include the emboldening);
    /// - [`Self::glyph_intercepts`], which works on the emboldened path.
    ///
    /// Colour glyph data ([`Self::glyph_color_layers`],
    /// [`Self::glyph_image`], [`Self::glyph_svg`]) is returned unchanged:
    /// Skia emboldens outlines only. [`Self::plain_glyph_path`] is the
    /// outline without the emboldening, for a renderer that applies fake
    /// bold itself.
    ///
    /// The stroking is charged to the call's [`GlyphWorkBudget`] like any
    /// other outline work: [`OUTLINE_SEGMENT_WORK`] per segment of the
    /// emboldened path. Curves are stroked as chords a quarter of a pixel
    /// from them, so that path has more segments the larger the glyph is
    /// drawn: measured on `DejaVu` Sans, about 11 times those of the plain
    /// outline at 12 px, 14 times at 36 px and 27 times at 200 px. The
    /// stroker stops at the number of segments the budget still covers —
    /// at most 2^20 for one glyph — and the glyph then has no path (and
    /// the budget is charged for the work done), exactly as a glyph whose
    /// plain outline the budget does not cover.
    ///
    /// Two limits follow from how the path is built. The chords are
    /// chosen for the font's size, so a caller that scales the path up
    /// afterwards sees them (set the size instead). And the union needs
    /// every part of the outline to wind the same way: contours that wind
    /// against the rest are reversed (parts that cross each other while
    /// winding in opposite directions then also fill the area they
    /// share), but a single contour that crosses itself can lose the
    /// border of one of its lobes.
    ///
    /// Emboldening has no effect on a typeface without font data.
    #[inline]
    pub const fn set_embolden(&mut self, embolden: bool) -> &mut Self {
        self.embolden = embolden;
        self
    }

    /// The stroke width, in pixels, that emboldening adds to every glyph
    /// outline: `size * k`, with `k` interpolated linearly from 1/24 at a
    /// size of 9 (and below) to 1/32 at 36 (and above) — Skia's
    /// `kStdFakeBoldInterpKeys` / `kStdFakeBoldInterpValues`. 0 when
    /// [emboldening](Self::set_embolden) is off, the size is 0 or the
    /// typeface has no font data.
    #[must_use]
    pub fn embolden_extra(&self) -> Scalar {
        if !self.embolden || self.typeface.face().is_none() {
            return 0.0;
        }
        let (small, large) = FAKE_BOLD_SIZES;
        let (at_small, at_large) = FAKE_BOLD_FACTORS;
        let t = ((self.size - small) / (large - small)).clamp(0.0, 1.0);
        let factor = (at_large - at_small).mul_add(t, at_small);
        let extra = self.size * factor;
        if extra.is_finite() && extra > 0.0 {
            extra
        } else {
            0.0
        }
    }

    /// Check if forced auto-hinting is enabled.
    #[inline]
    #[must_use]
    pub const fn is_force_auto_hinting(&self) -> bool {
        self.force_auto_hinting
    }

    /// Set forced auto-hinting.
    #[inline]
    pub const fn set_force_auto_hinting(&mut self, force_auto_hinting: bool) -> &mut Self {
        self.force_auto_hinting = force_auto_hinting;
        self
    }

    /// Check if embedded bitmaps are used.
    #[inline]
    #[must_use]
    pub const fn is_embedded_bitmaps(&self) -> bool {
        self.embedded_bitmaps
    }

    /// Set whether embedded bitmaps are used.
    #[inline]
    pub const fn set_embedded_bitmaps(&mut self, embedded_bitmaps: bool) -> &mut Self {
        self.embedded_bitmaps = embedded_bitmaps;
        self
    }

    /// Check if linear metrics are enabled.
    #[inline]
    #[must_use]
    pub const fn is_linear_metrics(&self) -> bool {
        self.linear_metrics
    }

    /// Set linear metrics.
    #[inline]
    pub const fn set_linear_metrics(&mut self, linear_metrics: bool) -> &mut Self {
        self.linear_metrics = linear_metrics;
        self
    }

    /// Get the font metrics.
    ///
    /// When the typeface has backing font data, this pulls real values from
    /// the font's `hhea`/`OS/2`/`post` tables via `ttf_parser` and scales them
    /// by `size / units_per_em`. Specifically:
    ///
    /// - `ascent` ← `Face::ascender()` (negated, screen-space is y-down)
    /// - `descent` ← `Face::descender()` (negated — ttf-parser returns a
    ///   negative font-space value; we store the positive screen-space
    ///   descent so that `line_height = -ascent + descent + leading` works)
    /// - `leading` ← `Face::line_gap()`, clamped to be non-negative
    /// - `x_height`, `cap_height` ← OS/2 v2+ when present (positive), else a
    ///   fraction of the ascent
    /// - `top` / `bottom` ← the font's global bounding box (`-yMax`, `-yMin`)
    /// - `avg_char_width` ← OS/2 `xAvgCharWidth` (fallback bbox width);
    ///   `max_char_width` ← bbox width
    /// - `underline_position` / `underline_thickness` ← `post` table
    ///   (`-post.underlinePosition / upem`, as Skia reports it)
    /// - `strikeout_position` / `strikeout_thickness` ← OS/2
    ///
    /// Falls back to the previous hardcoded multiples of `size` only for the
    /// dataless default typeface, which has no font tables to read.
    ///
    /// All values are fully cache-served from the typeface's `ParsedTypeface`
    /// metadata — no re-parsing of the font on every call.
    #[must_use]
    pub fn metrics(&self) -> FontMetrics {
        if let Some(raw) = self.typeface.raw_metrics() {
            let upem = raw.units_per_em;
            if upem > 0 {
                let scale = self.size / Scalar::from(upem);

                // Font-space ascender is positive (units above baseline).
                // Screen-space ascent is negative (y grows downward).
                let ascent = -Scalar::from(raw.ascender) * scale;
                // Font-space descender is negative (units below baseline).
                // Screen-space descent is positive.
                let descent = -Scalar::from(raw.descender) * scale;
                // Disallow negative linespacing (SkFontHost_FreeType.cpp:
                // `if (leading < 0.0f) leading = 0.0f;`).
                let leading = (Scalar::from(raw.line_gap) * scale).max(0.0);

                // Cap and x heights. Per the FreeType port these are stored
                // *positive* (`os2->sxHeight / upem * scale.y`); when the OS/2
                // table doesn't provide them, Skia synthesises them from the
                // (positive) ascent. `-ascent` is the positive ascent since
                // the screen-space `ascent` is negative.
                let cap_height = raw
                    .cap_height
                    .map_or(-ascent * 0.875, |v| Scalar::from(v) * scale);
                let x_height = raw
                    .x_height
                    .map_or(-ascent * 0.625, |v| Scalar::from(v) * scale);

                // Underline from `post` (cached). Skia's net position is
                //   underlinePosition = -post.underlinePosition / upem
                // (FreeType's half-thickness adjustment and Skia's cancel).
                // The font-space position is measured upward from the
                // baseline (usually negative); negating lands it in screen
                // space (positive = below baseline).
                let (underline_position, underline_thickness) =
                    raw.underline_position
                        .map_or((0.1 * self.size, 0.05 * self.size), |pos| {
                            underline_metrics_from_post(
                                pos,
                                raw.underline_thickness,
                                scale,
                                self.size,
                            )
                        });

                // Strikeout from OS/2 (cached). `-yStrikeoutPosition/upem`.
                let (strikeout_position, strikeout_thickness) =
                    raw.strikeout_position
                        .map_or((-0.3 * self.size, 0.05 * self.size), |pos| {
                            (
                                -Scalar::from(pos) * scale,
                                raw.strikeout_thickness
                                    .map_or(0.05 * self.size, |t| Scalar::from(t) * scale),
                            )
                        });

                // Visible bounds come from the font's global bounding box,
                // matching Skia's `fTop = -bbox.yMax/upem*scale` and
                // `fBottom = -bbox.yMin/upem*scale`. The parsed bbox is
                // already cached as (xmin, ymin, xmax, ymax).
                let (xmin, ymin, xmax, ymax) = raw.bbox;
                let top = -Scalar::from(ymax) * scale;
                let bottom = -Scalar::from(ymin) * scale;

                // Max char width is the bbox width; avg char width comes from
                // OS/2 `xAvgCharWidth` when present, else the bbox width
                // (SkFontHost_FreeType.cpp: `if (!avgCharWidth) avgCharWidth =
                // xmax - xmin;`).
                let bbox_width = (Scalar::from(xmax) - Scalar::from(xmin)) * scale;
                let max_char_width = bbox_width;
                let avg_char_width = raw
                    .avg_char_width
                    .filter(|&a| a != 0)
                    .map_or(bbox_width, |a| Scalar::from(a) * scale);

                return FontMetrics {
                    ascent,
                    descent,
                    leading,
                    top,
                    bottom,
                    avg_char_width,
                    max_char_width,
                    x_height,
                    cap_height,
                    underline_position,
                    underline_thickness,
                    strikeout_position,
                    strikeout_thickness,
                };
            }
        }

        // Dataless default typeface: fall back to the hardcoded
        // approximation. The default typeface has no tables to read and all
        // callers have historically relied on these numbers.
        FontMetrics {
            ascent: -0.8 * self.size,
            descent: 0.2 * self.size,
            leading: 0.0,
            top: -0.9 * self.size,
            bottom: 0.3 * self.size,
            avg_char_width: 0.5 * self.size,
            max_char_width: self.size,
            x_height: 0.5 * self.size,
            cap_height: 0.7 * self.size,
            underline_position: 0.1 * self.size,
            underline_thickness: 0.05 * self.size,
            strikeout_position: -0.3 * self.size,
            strikeout_thickness: 0.05 * self.size,
        }
    }

    /// Get spacing between baselines.
    #[inline]
    #[must_use]
    pub fn spacing(&self) -> Scalar {
        let m = self.metrics();
        m.line_height()
    }

    /// Get the ascent (negative value, distance from baseline to top).
    #[inline]
    #[must_use]
    pub fn ascent(&self) -> Scalar {
        self.metrics().ascent
    }

    /// Get the descent (positive value, distance from baseline to bottom).
    #[inline]
    #[must_use]
    pub fn descent(&self) -> Scalar {
        self.metrics().descent
    }

    /// Measure the width of text.
    ///
    /// Sums `glyph_advance` across each character's glyph so that fonts with
    /// real `hmtx` data measure correctly. Falls back to the crude
    /// `size * 0.5 * char_count` estimate for the dataless default typeface.
    ///
    /// The whole call shares one [`GlyphWorkBudget`].
    #[must_use]
    pub fn measure_text(&self, text: &str) -> Scalar {
        let mut budget = self.work_budget();
        // `+ 0.0`: an empty sum is -0.0.
        text.chars()
            .map(|c| self.glyph_advance_with_budget(self.char_to_glyph(c), &mut budget))
            .sum::<Scalar>()
            + 0.0
    }

    /// Get glyph widths for text.
    ///
    /// Returns the per-character horizontal advance. Delegates to
    /// `glyph_advance`, which reads the font's `hmtx` table when present,
    /// so this function produces correct per-character positioning for real
    /// fonts rather than the old uniform `size / 2` approximation.
    ///
    /// The whole call shares one [`GlyphWorkBudget`].
    #[must_use]
    pub fn get_widths(&self, text: &str) -> Vec<Scalar> {
        let mut budget = self.work_budget();
        text.chars()
            .map(|c| self.glyph_advance_with_budget(self.char_to_glyph(c), &mut budget))
            .collect()
    }

    /// Get glyph bounds for text.
    ///
    /// Returns the bounding box of each character's glyph, positioned
    /// cumulatively along x by the per-glyph advance from `hmtx`. Each box's
    /// tight visual extent is taken from the glyph's outline when present;
    /// otherwise we fall back to the previous ascent/descent
    /// rectangle with the measured advance as its width.
    ///
    /// The whole call shares one [`GlyphWorkBudget`]; glyphs past its end
    /// get a zero-sized box.
    #[must_use]
    pub fn get_bounds(&self, text: &str) -> Vec<skia_rs_core::Rect> {
        let metrics = self.metrics();
        let mut out = Vec::with_capacity(text.chars().count());
        let mut budget = self.work_budget();

        let has_face = self.typeface.face().is_some();

        let mut x_offset: Scalar = 0.0;
        for c in text.chars() {
            let glyph = self.char_to_glyph(c);
            let advance = self.glyph_advance_with_budget(glyph, &mut budget);

            let rect = if has_face {
                // Glyph 0 (.notdef) is a real glyph with a real tofu
                // box, exactly as in `glyph_bounds`. A glyph whose
                // expansion is over budget has no outline; neither has
                // e.g. a space. Both get a zero-sized box.
                self.outline_bounds(glyph, &mut budget).map_or_else(
                    || skia_rs_core::Rect::from_xywh(x_offset, 0.0, 0.0, 0.0),
                    |bounds| {
                        skia_rs_core::Rect::new(
                            x_offset + bounds.left,
                            bounds.top,
                            x_offset + bounds.right,
                            bounds.bottom,
                        )
                    },
                )
            } else {
                // Dataless typeface — fall back to advance×line-height box.
                skia_rs_core::Rect::from_xywh(
                    x_offset,
                    metrics.ascent,
                    advance,
                    -metrics.ascent + metrics.descent,
                )
            };

            out.push(finite_rect(rect));
            x_offset += advance;
        }

        out
    }

    /// The outline bounds of `glyph` in screen space (y-down, scaled to
    /// the font size), from the typeface's memoised outline. `None` when
    /// the glyph has no outline, the typeface has no data or a zero
    /// `units_per_em`, or `budget` does not cover expanding the outline.
    fn outline_bounds(
        &self,
        glyph: u16,
        budget: &mut GlyphWorkBudget,
    ) -> Option<skia_rs_core::Rect> {
        let upem = self.typeface.face()?.units_per_em();
        if upem == 0 || !budget.charge(1) {
            return None;
        }
        let outline = self.typeface.outline(glyph, |work| budget.charge(work))?;
        let bbox = outline.bbox?;
        // Font-space bbox is y-up; flip to y-down screen space (negate y
        // and swap top/bottom). The points are mapped exactly as
        // `glyph_path` maps them (`GlyphOutlineBuilder::map`), so the box
        // bounds the path whatever `scale_x` and `skew_x` are.
        let scale = self.size / Scalar::from(upem);
        let map = |x: f32, y: f32| {
            let px = x * scale;
            let py = -y * scale;
            (self.scale_x.mul_add(px, self.skew_x * py), py)
        };
        let mut bounds: Option<(f32, f32, f32, f32)> = None;
        let add = |bounds: &mut Option<(f32, f32, f32, f32)>, (x, y): (f32, f32)| {
            *bounds = Some(bounds.map_or((x, y, x, y), |(l, t, r, b)| {
                (l.min(x), t.min(y), r.max(x), b.max(y))
            }));
        };
        let segments = u64::try_from(outline.ops.len()).unwrap_or(u64::MAX);
        if self.skew_x != 0.0
            && !outline.truncated
            && budget.charge(segments.saturating_mul(OUTLINE_SEGMENT_WORK))
        {
            // A sheared outline: the box of its sheared points (control
            // points included, as in the font's own bounding box).
            use crate::typeface::OutlineOp;
            for op in &outline.ops {
                match *op {
                    OutlineOp::Move(x, y) | OutlineOp::Line(x, y) => add(&mut bounds, map(x, y)),
                    OutlineOp::Quad(x1, y1, x, y) => {
                        add(&mut bounds, map(x1, y1));
                        add(&mut bounds, map(x, y));
                    }
                    OutlineOp::Cubic(x1, y1, x2, y2, x, y) => {
                        add(&mut bounds, map(x1, y1));
                        add(&mut bounds, map(x2, y2));
                        add(&mut bounds, map(x, y));
                    }
                    OutlineOp::Close => {}
                }
            }
        }
        if bounds.is_none() {
            // The box of the (sheared) corners of the font's bounding
            // box: exact without skew, and still a bound with it.
            let (x_min, x_max) = (Scalar::from(bbox.x_min), Scalar::from(bbox.x_max));
            let (y_min, y_max) = (Scalar::from(bbox.y_min), Scalar::from(bbox.y_max));
            for corner in [
                (x_min, y_min),
                (x_min, y_max),
                (x_max, y_min),
                (x_max, y_max),
            ] {
                add(&mut bounds, map(corner.0, corner.1));
            }
        }
        let (left, top, right, bottom) = bounds?;
        // An emboldened outline reaches half the stroke width further in
        // its own space, which `scale_x` and `skew_x` then map.
        let grow_y = self.embolden_extra() / 2.0;
        let grow_x = (self.scale_x.abs() + self.skew_x.abs()) * grow_y;
        Some(skia_rs_core::Rect::new(
            left - grow_x,
            top - grow_y,
            right + grow_x,
            bottom + grow_y,
        ))
    }

    /// Convert character to glyph ID.
    #[inline]
    #[must_use]
    pub fn char_to_glyph(&self, c: char) -> u16 {
        self.typeface.char_to_glyph(c)
    }

    /// Convert string to glyph IDs.
    #[inline]
    #[must_use]
    pub fn text_to_glyphs(&self, text: &str) -> Vec<u16> {
        self.typeface.chars_to_glyphs(text)
    }

    // =========================================================================
    // Glyph Operations
    // =========================================================================

    /// Get the advance width for a glyph.
    ///
    /// The advance is the horizontal distance to move after drawing this
    /// glyph. When font data is available the value comes from the font's
    /// `hmtx` table scaled by `size / units_per_em`; otherwise a crude
    /// `size * 0.5` approximation is used for the dataless default
    /// typeface.
    #[must_use]
    pub fn glyph_advance(&self, glyph: u16) -> Scalar {
        self.glyph_advance_with_budget(glyph, &mut GlyphWorkBudget::new())
    }

    /// [`Self::glyph_advance`], charging `budget`.
    ///
    /// Only a variable font without `HVAR` has advances that cost
    /// anything (they come out of the glyph's `gvar` data, once per
    /// typeface and glyph); when `budget` does not cover that, the
    /// unvaried `hmtx` advance is returned.
    #[must_use]
    pub fn glyph_advance_with_budget(&self, glyph: u16, budget: &mut GlyphWorkBudget) -> Scalar {
        // Glyph 0 (.notdef) is a real glyph: it carries an `hmtx` advance
        // like any other and Skia advances the pen by it (a tofu box takes
        // up space). Do not special-case it to zero.
        if let Some(face) = self.typeface.face() {
            let upem = face.units_per_em();
            // For a variable font the parser varies the advance; see
            // `Typeface::hor_advance` for when that is skipped.
            let advance = self.typeface.hor_advance(glyph, |work| budget.charge(work));
            if upem > 0
                && let Some(adv) = advance
            {
                let plain = Scalar::from(adv) * self.size / Scalar::from(upem);
                // Fake bold widens every glyph that advances at all.
                let extra = if adv == 0 { 0.0 } else { self.embolden_extra() };
                return (plain + extra) * self.scale_x;
            }
        }
        self.size * 0.5 * self.scale_x
    }

    /// Get advance widths for multiple glyphs.
    ///
    /// The whole call shares one [`GlyphWorkBudget`].
    #[must_use]
    pub fn glyph_advances(&self, glyphs: &[u16]) -> Vec<Scalar> {
        let mut budget = self.work_budget();
        glyphs
            .iter()
            .map(|&g| self.glyph_advance_with_budget(g, &mut budget))
            .collect()
    }

    /// Get the bounding box for a glyph.
    ///
    /// Returns the tight visual bounds around the glyph's outline, as the
    /// font parser reports them, converted from font-space (y-up) into
    /// screen-space (y-down) with the same `size/upem` scale, horizontal
    /// scale and skew used for glyph paths: the box bounds
    /// [`Self::glyph_path`]. With a skew it is the box of the sheared
    /// outline points (control points included).
    ///
    /// For the dataless default typeface, falls back to an ascent×descent
    /// rectangle sized by the measured advance; a glyph without an
    /// outline has empty bounds.
    #[must_use]
    pub fn glyph_bounds(&self, glyph: u16) -> skia_rs_core::Rect {
        self.glyph_bounds_with_budget(glyph, &mut GlyphWorkBudget::new())
    }

    /// [`Self::glyph_bounds`], charging `budget`: the glyph's outline
    /// cost the first time the typeface expands it, one unit afterwards.
    /// A glyph the budget does not cover has empty bounds.
    #[must_use]
    pub fn glyph_bounds_with_budget(
        &self,
        glyph: u16,
        budget: &mut GlyphWorkBudget,
    ) -> skia_rs_core::Rect {
        // Glyph 0 (.notdef) has a real outline (the tofu box) and real
        // bounds; treat it like any other glyph.
        if let Some(face) = self.typeface.face()
            && face.units_per_em() > 0
        {
            // A glyph bomb is never expanded and has no outline; nor has
            // e.g. a space. Report a zero-sized rect rather than the old
            // ascent×descent approximation.
            return self
                .outline_bounds(glyph, budget)
                .unwrap_or(skia_rs_core::Rect::EMPTY);
        }

        // Dataless typeface fallback.
        let advance = self.glyph_advance(glyph);
        let metrics = self.metrics();
        skia_rs_core::Rect::from_xywh(
            0.0,
            metrics.ascent,
            advance,
            -metrics.ascent + metrics.descent,
        )
    }

    /// Get bounding boxes for multiple glyphs.
    ///
    /// The whole call shares one [`GlyphWorkBudget`]; glyphs past its end
    /// have empty bounds.
    #[must_use]
    pub fn glyph_bounds_batch(&self, glyphs: &[u16]) -> Vec<skia_rs_core::Rect> {
        let mut budget = self.work_budget();
        glyphs
            .iter()
            .map(|&g| self.glyph_bounds_with_budget(g, &mut budget))
            .collect()
    }

    /// Get the path outline for a glyph.
    ///
    /// Returns a path that can be filled to render the glyph. The path is in
    /// local coordinates with the glyph origin at (0, 0), scaled by
    /// `size / units_per_em`, and y-flipped from font-space (y-up) into
    /// screen-space (y-down) so that drawing it at the baseline position
    /// produces correctly oriented glyphs.
    ///
    /// Glyph 0 (.notdef) is treated like any other glyph: its tofu-box
    /// outline is returned when the font defines one.
    ///
    /// Returns `None` if:
    /// - the underlying typeface has no font data (e.g. the default typeface)
    /// - the font data fails to parse
    /// - the glyph has no outline (e.g. space, non-printing characters)
    /// - the glyph is a composite-glyph bomb (see
    ///   [`Typeface::is_glyph_outline_bounded`]) or its outline exceeds
    ///   the hard cap of 2^20 path segments
    ///
    /// - the font is [emboldened](Self::set_embolden) and the emboldened
    ///   outline would exceed that cap or the call's work budget
    ///
    /// For an [emboldened](Self::set_embolden) font this is the
    /// emboldened outline (the outline united with its fake-bold stroke);
    /// [`Self::plain_glyph_path`] returns the outline without it.
    ///
    /// The outline is expanded by the font parser once per typeface and
    /// glyph and memoised in font units; later calls only scale it.
    #[must_use]
    pub fn glyph_path(&self, glyph: u16) -> Option<skia_rs_path::Path> {
        self.glyph_path_with_budget(glyph, &mut GlyphWorkBudget::new())
    }

    /// [`Self::glyph_path`], charging `budget`: the glyph's outline cost
    /// ([`Typeface::glyph_outline_cost`]) the first time the typeface
    /// expands it, and [`OUTLINE_SEGMENT_WORK`] per segment of the path
    /// returned. `None` also when the budget does not cover the glyph.
    ///
    /// With [emboldening](Self::set_embolden) on this is the emboldened
    /// outline; [`Self::plain_glyph_path_with_budget`] is the outline
    /// without it.
    #[must_use]
    pub fn glyph_path_with_budget(
        &self,
        glyph: u16,
        budget: &mut GlyphWorkBudget,
    ) -> Option<skia_rs_path::Path> {
        self.outline_path(glyph, self.embolden_extra(), budget)
    }

    /// The outline of a glyph as the font file has it, without
    /// [fake bold](Self::set_embolden) even when the font is emboldened —
    /// otherwise exactly [`Self::glyph_path`].
    ///
    /// For callers that apply fake bold themselves (a renderer that
    /// strokes the outline in device space, as the canvas does) and for
    /// the layers of a colour glyph, which Skia does not embolden.
    #[must_use]
    pub fn plain_glyph_path(&self, glyph: u16) -> Option<skia_rs_path::Path> {
        self.plain_glyph_path_with_budget(glyph, &mut GlyphWorkBudget::new())
    }

    /// [`Self::plain_glyph_path`], charging `budget` as
    /// [`Self::glyph_path_with_budget`] does for a font that is not
    /// emboldened.
    #[must_use]
    pub fn plain_glyph_path_with_budget(
        &self,
        glyph: u16,
        budget: &mut GlyphWorkBudget,
    ) -> Option<skia_rs_path::Path> {
        self.outline_path(glyph, 0.0, budget)
    }

    /// The outline of `glyph`, emboldened by a stroke `extra` wide when
    /// that is positive.
    fn outline_path(
        &self,
        glyph: u16,
        extra: Scalar,
        budget: &mut GlyphWorkBudget,
    ) -> Option<skia_rs_path::Path> {
        // Glyph 0 (.notdef) has a real outline (the tofu box) in a
        // well-formed font; emit it like any other glyph.
        let upem = self.typeface.face()?.units_per_em();
        if upem == 0 {
            return None;
        }
        // Composite-glyph bombs are refused before the parser expands
        // them (see `Typeface::is_glyph_outline_bounded`).
        let outline = self.typeface.outline(glyph, |work| budget.charge(work))?;
        outline.bbox?;
        if outline.truncated {
            // Backstop: the outline was cut off, so it is not usable.
            return None;
        }
        let segments = u64::try_from(outline.ops.len()).unwrap_or(u64::MAX);
        if !budget.charge(segments.saturating_mul(OUTLINE_SEGMENT_WORK).max(1)) {
            return None;
        }

        // An emboldened outline is stroked before `scale_x` and `skew_x`
        // apply, so it is first built without them.
        let (scale_x, skew_x) = if extra > 0.0 {
            (1.0, 0.0)
        } else {
            (self.scale_x, self.skew_x)
        };
        let mut builder = GlyphOutlineBuilder {
            builder: skia_rs_path::PathBuilder::new(),
            scale: self.size / Scalar::from(upem),
            scale_x,
            skew_x,
            ops: 0,
        };
        {
            use crate::typeface::OutlineOp;
            use ttf_parser::OutlineBuilder;
            for op in &outline.ops {
                match *op {
                    OutlineOp::Move(x, y) => builder.move_to(x, y),
                    OutlineOp::Line(x, y) => builder.line_to(x, y),
                    OutlineOp::Quad(x1, y1, x, y) => builder.quad_to(x1, y1, x, y),
                    OutlineOp::Cubic(x1, y1, x2, y2, x, y) => {
                        builder.curve_to(x1, y1, x2, y2, x, y);
                    }
                    OutlineOp::Close => builder.close(),
                }
            }
        }
        if builder.ops > MAX_OUTLINE_OPS {
            return None;
        }
        let path = builder.builder.build();
        if extra > 0.0 {
            return self.emboldened(&path, extra, segments, budget);
        }
        Some(path)
    }

    /// `outline` (a glyph outline of `segments` segments in the font's
    /// unscaled, unskewed pixel space) stroked-and-filled with a stroke
    /// `extra` wide, then mapped by `scale_x` and `skew_x`: the union,
    /// under the non-zero fill rule, of the outline and the pieces of
    /// its stroke. `None` when `budget` does not cover the emboldened
    /// path or it would exceed [`MAX_OUTLINE_OPS`] segments.
    ///
    /// The stroker is given the number of segments the budget can still
    /// pay for (at most [`MAX_OUTLINE_OPS`]) and stops there, so a refused
    /// glyph costs no more than was charged for it, however many chords
    /// its curves flatten into at this size.
    fn emboldened(
        &self,
        outline: &skia_rs_path::Path,
        extra: Scalar,
        segments: u64,
        budget: &mut GlyphWorkBudget,
    ) -> Option<skia_rs_path::Path> {
        // The outline wound so that all of its interior has a positive
        // winding number, as every piece of the stroke has: only then is
        // the non-zero fill of both their union.
        let outline = positively_wound(outline, segments, budget)?;
        let allowance = (budget.remaining() / OUTLINE_SEGMENT_WORK).min(u64::from(MAX_OUTLINE_OPS));
        let params =
            skia_rs_path::StrokeParams::new(extra).with_join(skia_rs_path::StrokeJoin::Round);
        let combined = match skia_rs_path::stroke_to_fill_bounded(
            &outline,
            &params,
            1.0,
            usize::try_from(allowance).unwrap_or(usize::MAX),
        ) {
            Ok(stroke) => {
                let pieces = u64::try_from(stroke.verb_count()).unwrap_or(u64::MAX);
                if pieces > u64::from(MAX_OUTLINE_OPS)
                    || !budget.charge(pieces.saturating_mul(OUTLINE_SEGMENT_WORK))
                {
                    return None;
                }
                let mut builder = skia_rs_path::PathBuilder::new();
                builder.add_path(&outline);
                builder.add_path(&stroke);
                builder.build()
            }
            // A stroke that cannot be made (a degenerate outline) leaves
            // the plain outline.
            Err(skia_rs_path::StrokeError::NothingToStroke) => outline,
            Err(skia_rs_path::StrokeError::LimitExceeded) => {
                // The stroker worked through the whole allowance before
                // it gave up: that is paid for although nothing is drawn.
                // An allowance the budget set (rather than the per-glyph
                // cap) means the glyph did not fit in what was left, which
                // uses the budget up like any other charge that fails.
                let work = if allowance < u64::from(MAX_OUTLINE_OPS) {
                    u64::MAX
                } else {
                    allowance.saturating_mul(OUTLINE_SEGMENT_WORK)
                };
                let _ = budget.charge(work);
                return None;
            }
        };
        let map = |p: skia_rs_core::Point| (self.scale_x.mul_add(p.x, self.skew_x * p.y), p.y);
        let mut builder = skia_rs_path::PathBuilder::new();
        for element in &combined {
            use skia_rs_path::PathElement;
            match element {
                PathElement::Move(p) => {
                    let (x, y) = map(p);
                    builder.move_to(x, y);
                }
                PathElement::Line(p) => {
                    let (x, y) = map(p);
                    builder.line_to(x, y);
                }
                PathElement::Quad(c, p) => {
                    let ((x1, y1), (x, y)) = (map(c), map(p));
                    builder.quad_to(x1, y1, x, y);
                }
                PathElement::Conic(control, end, weight) => {
                    let (control, end) = (map(control), map(end));
                    builder.conic_to(control.0, control.1, end.0, end.1, weight);
                }
                PathElement::Cubic(first, second, end) => {
                    let (first, second, end) = (map(first), map(second), map(end));
                    builder.cubic_to(first.0, first.1, second.0, second.1, end.0, end.1);
                }
                PathElement::Close => {
                    builder.close();
                }
            }
        }
        Some(builder.build())
    }

    /// Get paths for multiple glyphs.
    ///
    /// The whole call shares one [`GlyphWorkBudget`]; glyphs past its end
    /// have no path.
    #[must_use]
    pub fn glyph_paths(&self, glyphs: &[u16]) -> Vec<Option<skia_rs_path::Path>> {
        let mut budget = self.work_budget();
        glyphs
            .iter()
            .map(|&g| self.glyph_path_with_budget(g, &mut budget))
            .collect()
    }

    /// The budget of a text-level call on this font: the default
    /// [`GlyphWorkBudget`], or an unlimited one when the typeface is
    /// [trusted](Typeface::set_trusted).
    #[must_use]
    pub fn work_budget(&self) -> GlyphWorkBudget {
        if self.typeface().is_some_and(Typeface::is_trusted) {
            GlyphWorkBudget::unlimited()
        } else {
            GlyphWorkBudget::new()
        }
    }

    /// The budget of a call that outlines or draws `text` with this
    /// font: [`GlyphWorkBudget::for_text`] (sixteen times the per-glyph
    /// allowance for an [emboldened](Self::set_embolden) font, whose
    /// outlines have many times the segments), or an unlimited one when
    /// the typeface is [trusted](Typeface::set_trusted).
    #[must_use]
    pub fn work_budget_for(&self, text: &str) -> GlyphWorkBudget {
        if self.typeface().is_some_and(Typeface::is_trusted) {
            GlyphWorkBudget::unlimited()
        } else if self.embolden_extra() > 0.0 {
            // An emboldened outline has many times the segments.
            let glyphs = text.chars().count();
            GlyphWorkBudget::for_glyphs(
                glyphs.saturating_mul(usize::try_from(EMBOLDEN_WORK_FACTOR).unwrap_or(1)),
            )
        } else {
            GlyphWorkBudget::for_text(text)
        }
    }

    /// Get the path for a string of text.
    ///
    /// The returned path contains all glyph outlines positioned correctly.
    ///
    /// The whole call shares one [`GlyphWorkBudget`] made
    /// [for the text](GlyphWorkBudget::for_text): text of ordinary
    /// glyphs is outlined whatever its length; with a font whose glyphs
    /// are individually expensive the glyphs past the budget contribute
    /// no outline. [`Self::text_path_with_budget`] tells whether that
    /// happened.
    #[must_use]
    pub fn text_path(&self, text: &str) -> skia_rs_path::Path {
        self.text_path_with_budget(text, &mut self.work_budget_for(text))
    }

    /// [`Self::text_path`], charging `budget`: when
    /// [`GlyphWorkBudget::is_exhausted`] afterwards, the path lacks the
    /// outlines of the glyphs the budget did not cover.
    #[must_use]
    pub fn text_path_with_budget(
        &self,
        text: &str,
        budget: &mut GlyphWorkBudget,
    ) -> skia_rs_path::Path {
        let mut builder = skia_rs_path::PathBuilder::new();
        let mut x_offset: Scalar = 0.0;

        for c in text.chars() {
            if budget.is_exhausted() {
                // Nothing further can be drawn; the pen position no
                // longer matters.
                break;
            }
            let glyph = self.char_to_glyph(c);
            if let Some(glyph_path) = self.glyph_path_with_budget(glyph, budget) {
                // Transform and add glyph path
                let transform = skia_rs_core::Matrix::translate(x_offset, 0.0);
                let transformed = glyph_path.transformed(&transform);
                builder.add_path(&transformed);
            }
            x_offset += self.glyph_advance_with_budget(glyph, budget);
        }

        builder.build()
    }

    /// Check if a glyph has a color representation in the font.
    ///
    /// Returns `true` iff at least one of the following color tables
    /// contains a definition for `glyph`:
    /// - `COLR` (layered colored outlines, v0; v1 paint graphs not yet
    ///   rendered but are still reported as color glyphs)
    /// - `sbix` / `CBDT` / `CBLC` / `bdat` (raster bitmap strikes)
    /// - `SVG ` (embedded SVG documents)
    ///
    /// Previously this was a `glyph > 0x1000` heuristic (gap C-5) which
    /// both false-positives for any normal font with >4096 glyphs and
    /// false-negatives for small emoji-only fonts. The new check
    /// consults the actual font tables via `ttf_parser`.
    ///
    /// The check costs a binary search (`COLR`), a walk over the font's
    /// bitmap strikes — whose number the admission checks cap, see
    /// [`crate::admission`] — and one index lookup (`SVG `), whatever the
    /// size of the tables.
    #[must_use]
    pub fn glyph_is_color(&self, glyph: u16) -> bool {
        if glyph == 0 {
            return false;
        }
        let Some(face) = self.typeface.face() else {
            return false;
        };

        let gid = ttf_parser::GlyphId(glyph);

        if face.is_color_glyph(gid) {
            return true;
        }

        let ppem = skia_rs_core::cast::f32_to_u16_sat(self.size.ceil().max(1.0));
        // Bitmap strike tables are parsed per lookup; see `guard_parser`.
        if crate::typeface::guard_parser(|| face.glyph_raster_image(gid, ppem)).is_some() {
            return true;
        }

        self.typeface.svg_document(glyph).is_some()
    }

    /// Get an image for a color glyph (emoji) when the font ships one as
    /// a raster bitmap (CBDT/CBLC, sbix, or bdat).
    ///
    /// Returns `None` for:
    /// - non-color glyphs
    /// - color glyphs that only have a COLR or SVG definition (use
    ///   [`Self::glyph_color_layers`] or the SVG data directly for those)
    /// - the dataless default typeface
    ///
    /// Callers are responsible for decoding PNG/JPEG data returned in
    /// `GlyphImageFormat::Png`/`Jpeg` via `skia-rs-codec`. Bitmap formats
    /// (`Bgra32`, `Mono`, etc.) are returned raw — BGRA premultiplied
    /// is the format actually shipped in `CBDT` so consumers should
    /// treat it as premultiplied BGRA, not straight RGBA. The field
    /// order and pixel values are preserved byte-for-byte from the
    /// font; no color conversion is done.
    #[must_use]
    pub fn glyph_image(&self, glyph: u16) -> Option<GlyphImage> {
        if glyph == 0 {
            return None;
        }
        let face = self.typeface.face()?;
        let gid = ttf_parser::GlyphId(glyph);

        let ppem = skia_rs_core::cast::f32_to_u16_sat(self.size.ceil().max(1.0));
        // Bitmap strike tables are parsed per lookup; see `guard_parser`.
        let raster = crate::typeface::guard_parser(|| face.glyph_raster_image(gid, ppem))?;

        // Scale raster bitmap offsets from the strike's ppem into the
        // font's current size so the returned left/top offsets are in
        // display pixels. The strike's `pixels_per_em` may differ from
        // `size` — ttf-parser picks the nearest available strike.
        let scale = if raster.pixels_per_em > 0 {
            self.size / Scalar::from(raster.pixels_per_em)
        } else {
            1.0
        };

        let format = match raster.format {
            ttf_parser::RasterImageFormat::PNG => GlyphImageFormat::Png,
            ttf_parser::RasterImageFormat::BitmapMono
            | ttf_parser::RasterImageFormat::BitmapMonoPacked => GlyphImageFormat::Mono,
            ttf_parser::RasterImageFormat::BitmapGray2
            | ttf_parser::RasterImageFormat::BitmapGray2Packed => GlyphImageFormat::Gray2,
            ttf_parser::RasterImageFormat::BitmapGray4
            | ttf_parser::RasterImageFormat::BitmapGray4Packed => GlyphImageFormat::Gray4,
            ttf_parser::RasterImageFormat::BitmapGray8 => GlyphImageFormat::Gray8,
            ttf_parser::RasterImageFormat::BitmapPremulBgra32 => GlyphImageFormat::PremulBgra32,
        };

        Some(GlyphImage {
            width: i32::from(raster.width),
            height: i32::from(raster.height),
            // Preserve the raw data buffer — no decode, no conversion.
            pixels: raster.data.to_vec(),
            format,
            left: Scalar::from(raster.x) * scale,
            // ttf-parser reports `raster.y` as the bitmap's *bottom* edge,
            // measured upward (y-up) from the glyph origin: `sbix`'s
            // `originOffsetY`, and `CBDT`/`EBDT`'s `bearingY - height`.
            // The top edge is `y + height`; screen space is y-down, so
            // negate it (Skia's `-bearingY` for bitmap strikes).
            top: -(Scalar::from(raster.y) + Scalar::from(raster.height)) * scale,
        })
    }

    /// Return the SVG document embedded for `glyph` in an `SVG ` table,
    /// if present. Returns the raw SVG bytes (possibly gzipped — the
    /// `SVG ` table stores SVGZ in that case); callers are expected to
    /// decompress and render via `skia-rs-svg`.
    ///
    /// Returns `None` for non-SVG glyphs and for the dataless default
    /// typeface.
    #[must_use]
    pub fn glyph_svg(&self, glyph: u16) -> Option<Vec<u8>> {
        if glyph == 0 {
            return None;
        }
        self.typeface.svg_document(glyph).map(<[u8]>::to_vec)
    }

    /// Return the number of color palettes in the `CPAL` table, or `None`
    /// if the font has no color palette (equivalently: no COLR table or
    /// no CPAL).
    #[must_use]
    pub fn color_palette_count(&self) -> Option<u16> {
        let face = self.typeface.face()?;
        Some(face.color_palettes()?.get())
    }

    /// Decompose a `COLR` (v0 or v1) color glyph into its layer list.
    ///
    /// Each returned [`ColorGlyphLayer`] pairs a regular glyph id with the
    /// paint used to fill it. Callers render a color glyph by drawing
    /// each layer's outline in order with its associated paint —
    /// honouring the layer's affine [`ColorGlyphLayer::transform`] and
    /// optional clip glyph where present.
    ///
    /// - For **COLR v0** fonts (flat layered glyphs filled from a
    ///   palette — Noto Color Emoji v1, Segoe UI Emoji) every layer
    ///   carries [`GlyphPaint::Solid`] with the palette colour, an
    ///   identity transform, and no clip.
    /// - For **COLR v1** fonts (Noto Color Emoji v2, `COLRv1` reference
    ///   fonts) the paint graph is walked and each "outline + paint"
    ///   pair becomes a layer:
    ///   * solid fills → [`GlyphPaint::Solid`]
    ///   * linear gradients (three-point form) → [`GlyphPaint::LinearGradient`]
    ///   * radial gradients (two-circle form) → [`GlyphPaint::RadialGradient`]
    ///   * sweep gradients → [`GlyphPaint::SweepGradient`]
    ///
    ///   The combined affine transform active at the paint node is
    ///   folded into [`ColorGlyphLayer::transform`] so the caller
    ///   applies a single transform per layer. Clip glyphs (from
    ///   `PaintGlyph` nodes) and `ClipList` boxes (each with its own
    ///   transform, see [`ColorGlyphLayer::clip_boxes`]) are tracked on
    ///   the layer, as are the `PaintComposite` groups it is drawn into
    ///   ([`ColorGlyphLayer::groups`]): a renderer opens an offscreen
    ///   layer per group and composites it onto its parent with the
    ///   group's [`CompositeMode`], as Skia does with `saveLayer`.
    ///
    /// `palette` selects which `CPAL` palette to use; pass 0 for the
    /// default palette. An index the font has no palette for selects
    /// palette 0, as in Skia (and as the `CPAL` specification asks of
    /// applications), instead of leaving layers without a colour. `foreground_color` is used for layers that
    /// reference the "foreground" palette index (0xFFFF); pass the
    /// paragraph foreground color for that span.
    ///
    /// Returns `None` if the glyph has no COLR definition, the font has
    /// no CPAL, the typeface has no data, or the glyph's paint graph is
    /// over the expansion budget (see
    /// [`Typeface::is_color_glyph_bounded`]).
    #[must_use]
    pub fn glyph_color_layers(
        &self,
        glyph: u16,
        palette: u16,
        foreground_color: u32,
    ) -> Option<Vec<ColorGlyphLayer>> {
        self.glyph_color_layers_with_budget(
            glyph,
            palette,
            foreground_color,
            &mut GlyphWorkBudget::new(),
        )
    }

    /// [`Self::glyph_color_layers`], charging `budget` the cost of
    /// walking the glyph's paint graph ([`Typeface::color_glyph_cost`]).
    /// `None` also when the budget does not cover it.
    #[must_use]
    pub fn glyph_color_layers_with_budget(
        &self,
        glyph: u16,
        palette: u16,
        foreground_color: u32,
        budget: &mut GlyphWorkBudget,
    ) -> Option<Vec<ColorGlyphLayer>> {
        if glyph == 0 {
            return None;
        }
        let face = self.typeface.face()?;
        let gid = ttf_parser::GlyphId(glyph);

        if !face.is_color_glyph(gid) {
            return None;
        }
        // Refuse COLR paint-graph bombs before the parser expands them
        // (see `Typeface::is_color_glyph_bounded`).
        if !self.typeface.is_color_glyph_bounded(glyph) {
            return None;
        }
        if !budget.charge(u64::from(self.typeface.color_glyph_cost(glyph)).max(1)) {
            return None;
        }

        // COLR paint geometry (transforms, gradient points/radii) is
        // expressed in font design units, but the glyph outlines this
        // walker's layers get composited against are already scaled to
        // pixel space by `glyph_path` (size / units_per_em). Fold the
        // same scale into the walker so transform translations and
        // gradient geometry land in pixel space too. `upem == 0` is
        // malformed; fall back to no scaling (matches `glyph_path`'s
        // None-on-zero-upem guard as closely as a non-Option return
        // allows).
        let upem = face.units_per_em();
        let scale = if upem > 0 {
            self.size / Scalar::from(upem)
        } else {
            1.0
        };

        // Walk the COLR paint graph and convert every (outline, paint)
        // pair into a `ColorGlyphLayer` carrying a typed `GlyphPaint`.
        // The walker maintains clip and transform stacks so each layer
        // records the effective transform at the paint node and any
        // active clip shape.
        let fg = ttf_rgba_from_argb(foreground_color);
        // A palette the font does not have is the default palette.
        let palette = if face
            .color_palettes()
            .is_some_and(|count| palette < count.get())
        {
            palette
        } else {
            0
        };
        let mut walker = ColorLayerWalker {
            layers: Vec::new(),
            current_glyph: None,
            palette,
            foreground: fg,
            scale,
            scale_x: self.scale_x,
            skew_x: self.skew_x,
            transform_stack: vec![Matrix::IDENTITY],
            clip_stack: Vec::new(),
            layer_stack: Vec::new(),
            next_group_id: 0,
            layer_starts: Vec::new(),
        };

        face.paint_color_glyph(gid, palette, fg, &mut walker)?;

        if walker.layers.is_empty() {
            None
        } else {
            Some(walker.layers)
        }
    }

    /// Get positioning information for a run of glyphs.
    #[must_use]
    pub fn glyph_positions(
        &self,
        glyphs: &[u16],
        start: skia_rs_core::Point,
    ) -> Vec<skia_rs_core::Point> {
        let mut positions = Vec::with_capacity(glyphs.len());
        let mut x = start.x;
        let y = start.y;

        let mut budget = self.work_budget();
        for &glyph in glyphs {
            positions.push(skia_rs_core::Point::new(x, y));
            x += self.glyph_advance_with_budget(glyph, &mut budget);
        }

        positions
    }

    /// Get the intercepts (horizontal line intersections) for glyph outlines.
    ///
    /// Used by text decoration positioning to skip drawing underline or
    /// strikethrough strokes *through* glyph outlines (e.g. the descender
    /// of a `g` or the bowl of a `y` should produce a gap in the
    /// underline rather than be struck through).
    ///
    /// For each glyph in `glyphs`, the outline is read via `glyph_path`,
    /// flattened to line segments, and clipped to the horizontal band
    /// between `y = top` and `y = bottom`. A glyph that reaches into the
    /// band contributes one interval — the min and max x of its outline
    /// inside the band, as in Skia's `SkFont::getIntercepts`. The
    /// intervals are returned sorted in the form `[enter_1, exit_1,
    /// enter_2, exit_2, ...]` so callers can walk the list in pairs.
    ///
    /// Only when the underlying typeface has no font data (the default
    /// typeface) does the function fall back to the glyph's bounding box:
    /// if the box overlaps the band its `[left, right]` extent is reported
    /// as a single intercept pair. A glyph of a real font whose outline
    /// does not reach into the band contributes nothing, even when the
    /// band lies between two of its contours.
    ///
    /// Intervals from different glyphs that overlap are merged, so the
    /// result is always a sorted list of disjoint `[enter, exit]` pairs.
    /// Glyphs with a non-finite position, and non-finite bands, contribute
    /// nothing.
    ///
    /// The whole call shares one [`GlyphWorkBudget`], charged for every
    /// outline and for every chord the outlines are flattened into;
    /// glyphs past its end contribute nothing.
    #[must_use]
    pub fn glyph_intercepts(
        &self,
        glyphs: &[u16],
        positions: &[skia_rs_core::Point],
        top: Scalar,
        bottom: Scalar,
    ) -> Vec<Scalar> {
        let (top, bottom) = if top <= bottom {
            (top, bottom)
        } else {
            (bottom, top)
        };

        if !(top.is_finite() && bottom.is_finite()) {
            return Vec::new();
        }

        let mut intervals: Vec<(Scalar, Scalar)> = Vec::new();
        let mut budget = self.work_budget();

        for (i, &glyph) in glyphs.iter().enumerate() {
            if glyph == 0 {
                continue;
            }
            let pos = positions.get(i).copied().unwrap_or_default();
            if !(pos.x.is_finite() && pos.y.is_finite()) {
                continue;
            }

            let glyph_xs =
                self.glyph_path_with_budget(glyph, &mut budget)
                    .map_or_else(Vec::new, |path| {
                        path_band_intercepts_with_budget(
                            &path,
                            top - pos.y,
                            bottom - pos.y,
                            &mut budget,
                        )
                    });

            if !glyph_xs.is_empty() {
                for (lo, hi) in glyph_xs {
                    intervals.push((pos.x + lo, pos.x + hi));
                }
            } else if self.typeface.face().is_none() {
                // Fallback for the dataless default typeface only, which
                // has no outlines: a bounding box test, so callers still
                // get *something*. A real glyph whose outline misses the
                // band (the gap between the bars of `=`, or between an
                // `i` and its dot) contributes nothing, even though its
                // bounding box spans the band.
                let bounds = self.glyph_bounds_with_budget(glyph, &mut budget);
                if !bounds.is_empty() {
                    let glyph_top = pos.y + bounds.top;
                    let glyph_bottom = pos.y + bounds.bottom;
                    if glyph_bottom >= top && glyph_top <= bottom {
                        intervals.push((pos.x + bounds.left, pos.x + bounds.right));
                    }
                }
            }
        }

        // Sort the intervals *as pairs* and collapse overlapping ones so
        // callers can walk the result as enter/exit pairs. (Sorting the
        // flattened endpoints would re-pair unrelated values.)
        merge_intervals(intervals, 0.0)
    }
}

/// Chords each curve of an outline is cut into to tell which way its
/// contours wind ([`positively_wound`]).
const WINDING_CURVE_CHORDS: u8 = 8;

/// Places along each contour at which [`positively_wound`] looks at the
/// interior next to it. Odd, so that they cannot tie.
const WINDING_SAMPLES: u8 = 5;

/// A point of an outline in the precision its winding is computed in.
type WindingPoint = (f64, f64);

/// One contour of an outline: as a path of its own and as a closed
/// polygon (curves cut into [`WINDING_CURVE_CHORDS`] chords).
type OutlineContour = (skia_rs_path::PathBuilder, Vec<WindingPoint>);

/// The contours of `outline`.
fn outline_contours(outline: &skia_rs_path::Path) -> Vec<OutlineContour> {
    use skia_rs_path::{PathBuilder, PathElement};
    type P = WindingPoint;
    let at = |p: skia_rs_core::Point| (f64::from(p.x), f64::from(p.y));
    let lerp = |a: P, b: P, t: f64| ((b.0 - a.0).mul_add(t, a.0), (b.1 - a.1).mul_add(t, a.1));

    // Every contour as its own path and as a closed polygon.
    let mut contours: Vec<OutlineContour> = Vec::new();
    let mut current = (0.0, 0.0);
    for element in outline {
        if !matches!(element, PathElement::Move(_)) && contours.is_empty() {
            contours.push((PathBuilder::new(), vec![current]));
        }
        if let PathElement::Move(p) = element {
            let mut builder = PathBuilder::new();
            builder.move_to(p.x, p.y);
            current = at(p);
            contours.push((builder, vec![current]));
            continue;
        }
        let Some((builder, polygon)) = contours.last_mut() else {
            continue;
        };
        let steps = f64::from(WINDING_CURVE_CHORDS);
        match element {
            PathElement::Move(_) => {}
            PathElement::Line(p) => {
                builder.line_to(p.x, p.y);
                current = at(p);
                polygon.push(current);
            }
            PathElement::Quad(c, p) | PathElement::Conic(c, p, _) => {
                if let PathElement::Conic(_, _, weight) = element {
                    builder.conic_to(c.x, c.y, p.x, p.y, weight);
                } else {
                    builder.quad_to(c.x, c.y, p.x, p.y);
                }
                let (start, control, end) = (current, at(c), at(p));
                for step in 1..=WINDING_CURVE_CHORDS {
                    let t = f64::from(step) / steps;
                    polygon.push(lerp(lerp(start, control, t), lerp(control, end, t), t));
                }
                current = end;
            }
            PathElement::Cubic(c1, c2, p) => {
                builder.cubic_to(c1.x, c1.y, c2.x, c2.y, p.x, p.y);
                let (start, first, second, end) = (current, at(c1), at(c2), at(p));
                for step in 1..=WINDING_CURVE_CHORDS {
                    let t = f64::from(step) / steps;
                    let (ab, bc, cd) = (
                        lerp(start, first, t),
                        lerp(first, second, t),
                        lerp(second, end, t),
                    );
                    polygon.push(lerp(lerp(ab, bc, t), lerp(bc, cd, t), t));
                }
                current = end;
            }
            PathElement::Close => {
                builder.close();
                if let Some(&start) = polygon.first() {
                    current = start;
                }
            }
        }
    }
    contours
}

/// The winding numbers around `point` of all the polygons of `contours`
/// and of the polygon `own` alone. `extents` holds every polygon's
/// vertical extent; the edges tested are added to `tested`.
fn winding_around(
    contours: &[OutlineContour],
    extents: &[(f64, f64)],
    point: WindingPoint,
    own: usize,
    tested: &std::cell::Cell<u64>,
) -> (i32, i32) {
    let mut winding = 0i32;
    let mut own_winding = 0i32;
    for (index, ((_, polygon), &(low, high))) in contours.iter().zip(extents).enumerate() {
        // (Written so that a NaN extent is tested, not skipped.)
        if point.1 < low || point.1 > high {
            continue;
        }
        tested.set(
            tested
                .get()
                .saturating_add(u64::try_from(polygon.len()).unwrap_or(u64::MAX)),
        );
        let mut around = 0i32;
        let mut from = polygon.last().copied().unwrap_or(point);
        for &to in polygon {
            let side =
                (to.0 - from.0).mul_add(point.1 - from.1, -(point.0 - from.0) * (to.1 - from.1));
            if from.1 <= point.1 {
                if to.1 > point.1 && side > 0.0 {
                    around += 1;
                }
            } else if to.1 <= point.1 && side < 0.0 {
                around -= 1;
            }
            from = to;
        }
        winding += around;
        if index == own {
            own_winding = around;
        }
    }
    (winding, own_winding)
}

/// Whether the contour `polygon` bounds negatively wound interior (see
/// [`positively_wound`]). `winding` gives the winding numbers around a
/// point of the whole outline and of this contour alone.
fn winds_negatively(
    polygon: &[WindingPoint],
    winding: &dyn Fn(WindingPoint) -> (i32, i32),
) -> bool {
    let edge_length = |from: WindingPoint, to: WindingPoint| {
        let length = (to.0 - from.0).hypot(to.1 - from.1);
        if length.is_finite() { length } else { 0.0 }
    };
    let mut perimeter = 0.0;
    let mut from = polygon.last().copied().unwrap_or_default();
    for &to in polygon {
        perimeter += edge_length(from, to);
        from = to;
    }
    if perimeter.partial_cmp(&0.0) != Some(std::cmp::Ordering::Greater) || !perimeter.is_finite() {
        return false;
    }
    // Just off the contour at evenly spaced distances along it.
    let (mut interior, mut hole) = (0i32, 0i32);
    let mut sample = 0u8;
    let mut walked = 0.0;
    let mut from = polygon.last().copied().unwrap_or_default();
    for &to in polygon {
        let length = edge_length(from, to);
        while sample < WINDING_SAMPLES && length > 0.0 {
            let target = perimeter * (f64::from(sample) + 0.5) / f64::from(WINDING_SAMPLES);
            if target > walked + length {
                break;
            }
            sample += 1;
            let along = ((target - walked) / length).clamp(0.0, 1.0);
            let on = (
                (to.0 - from.0).mul_add(along, from.0),
                (to.1 - from.1).mul_add(along, from.1),
            );
            let reach = length * 1e-3;
            let offset = (
                -(to.1 - from.1) / length * reach,
                (to.0 - from.0) / length * reach,
            );
            let (left, own_left) = winding((on.0 + offset.0, on.1 + offset.1));
            let (right, _) = winding((on.0 - offset.0, on.1 - offset.1));
            let (inside, outside) = if own_left == 0 {
                (right, left)
            } else {
                (left, right)
            };
            if inside == 0 {
                hole += outside.signum();
            } else {
                interior += inside.signum();
            }
        }
        walked += length;
        from = to;
    }
    if interior == 0 {
        hole < 0
    } else {
        interior < 0
    }
}

/// `outline` with every contour that bounds negatively wound interior
/// reversed, so that the whole interior has a positive winding number.
///
/// The pieces of a stroke all wind positively
/// ([`skia_rs_path::stroke_to_fill`]); under the non-zero rule they unite
/// with the outline's interior only where that winds positively too. A
/// glyph may wind either way (TrueType and `CFF` differ), and its parts
/// need not agree with each other: the dots of a diaeresis can wind
/// against the letter below them. Each contour is therefore judged by the
/// winding number of the whole outline just inside its edge, and
/// reversed when that is negative. Where that is zero the contour cuts a
/// hole, which has the sign of the shape it is cut from — the winding
/// number just outside the edge — and is reversed with it.
///
/// The edge is looked at in [`WINDING_SAMPLES`] places spread evenly
/// along the contour. Interior that winds decides before a hole does,
/// and the majority within either kind. The places disagree only where
/// contours that wind against each other *cross* (or one crosses
/// itself): there no choice of directions keeps the shape. Preferring
/// the interior keeps it filled at the price of also filling the part
/// two such contours share, which the non-zero rule left empty; a
/// contour that crosses itself can still lose the border of one of its
/// lobes.
///
/// The test costs at most the contours times the edges of the outline
/// (curves counted as [`WINDING_CURVE_CHORDS`] chords) times twice the
/// samples. `None` when `budget` does not cover that much; the edges
/// actually tested are charged.
fn positively_wound(
    outline: &skia_rs_path::Path,
    segments: u64,
    budget: &mut GlyphWorkBudget,
) -> Option<skia_rs_path::Path> {
    let contours = outline_contours(outline);
    let count = u64::try_from(contours.len()).unwrap_or(u64::MAX);
    let edges = segments.saturating_mul(u64::from(WINDING_CURVE_CHORDS));
    let worst = count
        .saturating_mul(edges)
        .saturating_mul(2 * u64::from(WINDING_SAMPLES));
    if budget.remaining() < worst {
        let _ = budget.charge(u64::MAX);
        return None;
    }

    // The vertical extent of every polygon: a point outside it is not
    // wound by the polygon, whose edges then need no test.
    let extents: Vec<(f64, f64)> = contours
        .iter()
        .map(|(_, polygon)| {
            polygon
                .iter()
                .fold((f64::INFINITY, f64::NEG_INFINITY), |(low, high), p| {
                    (low.min(p.1), high.max(p.1))
                })
        })
        .collect();
    let tested = std::cell::Cell::new(0u64);
    let reversed: Vec<bool> = contours
        .iter()
        .enumerate()
        .map(|(index, (_, polygon))| {
            winds_negatively(polygon, &|point| {
                winding_around(&contours, &extents, point, index, &tested)
            })
        })
        .collect();
    if !budget.charge(tested.get().max(1)) {
        return None;
    }

    let mut builder = skia_rs_path::PathBuilder::new();
    for ((contour, _), reverse) in contours.into_iter().zip(reversed) {
        let mut contour = contour.build();
        if reverse {
            contour.reverse();
        }
        builder.add_path(&contour);
    }
    Some(builder.build())
}

/// `rect` with every coordinate made finite: NaN becomes 0 and an
/// infinity the largest finite value of its sign. Bounds computed from
/// absurd but finite inputs (a font size near `f32::MAX`) overflow; a
/// caller that unions or allocates by them must not meet NaN or infinity.
pub(crate) fn finite_rect(rect: skia_rs_core::Rect) -> skia_rs_core::Rect {
    let finite = |v: Scalar| {
        if v.is_nan() {
            0.0
        } else {
            v.clamp(Scalar::MIN, Scalar::MAX)
        }
    };
    skia_rs_core::Rect::new(
        finite(rect.left),
        finite(rect.top),
        finite(rect.right),
        finite(rect.bottom),
    )
}

/// Sort `[lo, hi]` intervals by their start and merge every pair that
/// overlaps or lies within `slack` of its predecessor. Returns the merged
/// intervals flattened as `[lo_1, hi_1, lo_2, hi_2, …]`. Intervals with a
/// non-finite endpoint are discarded.
fn merge_intervals(mut intervals: Vec<(Scalar, Scalar)>, slack: Scalar) -> Vec<Scalar> {
    intervals.retain(|(lo, hi)| lo.is_finite() && hi.is_finite());
    intervals.sort_by(|a, b| a.0.total_cmp(&b.0));

    let mut merged: Vec<Scalar> = Vec::with_capacity(intervals.len() * 2);
    let mut cur: Option<(Scalar, Scalar)> = None;
    for (lo, hi) in intervals {
        cur = match cur {
            Some((a, b)) if lo <= b + slack => Some((a, b.max(hi))),
            Some((a, b)) => {
                merged.push(a);
                merged.push(b);
                Some((lo, hi))
            }
            None => Some((lo, hi)),
        };
    }
    if let Some((a, b)) = cur {
        merged.push(a);
        merged.push(b);
    }
    merged
}

/// Maximum recursion depth for curve flattening. Each level halves the
/// curve, so a curve yields at most `2^MAX_FLATTEN_DEPTH` chords no matter
/// how large (or degenerate) its coordinates are.
const MAX_FLATTEN_DEPTH: u32 = 10;

/// How far (in pixels) the control point of a curve may be from the
/// middle of its chord for the curve to count as flat when glyph
/// intercepts are computed: the chord is then within half of this of the
/// curve.
const INTERCEPT_FLATNESS: Scalar = 1.0 / 16.0;

#[inline]
const fn point_is_finite(p: skia_rs_core::Point) -> bool {
    p.x.is_finite() && p.y.is_finite()
}

/// Flatten a Path into line segments and return the x-coordinates where
/// the outline crosses the horizontal band [`y_top`, `y_bottom`] (y-down
/// screen space). Returns the single `(min_x, max_x)` interval spanned by
/// every part of the outline that lies inside the band, or nothing when
/// the outline misses the band.
///
/// This is Skia's glyph-intercept contract (`SkGlyph::ensureIntercepts`
/// keeps one `[min, max]` interval per glyph): the gap an underline must
/// leave is the glyph's whole extent within the band, including the
/// filled interior between two edges of a stem — not just the edges.
///
/// The quad/cubic/conic segments are approximated by adaptive subdivision
/// until the chords are within 1/32 px of the curve
/// ([`INTERCEPT_FLATNESS`]), whatever the height of the band: where the
/// outline meets an edge of the band at a shallow angle, an error across
/// the band becomes a several times larger error along it, so a coarser
/// tolerance (0.25 px was used) reported extents up to 2 px short.
/// Subdivision is capped at [`MAX_FLATTEN_DEPTH`] and non-finite geometry
/// is ignored, so the work is bounded for any input.
///
/// Every chord the outline is flattened into is charged to `budget`
/// ([`OUTLINE_SEGMENT_WORK`] each); an outline the budget does not cover
/// yields nothing.
fn path_band_intercepts_with_budget(
    path: &skia_rs_path::Path,
    y_top: Scalar,
    y_bottom: Scalar,
    budget: &mut GlyphWorkBudget,
) -> Vec<(Scalar, Scalar)> {
    use skia_rs_core::Point;
    use skia_rs_path::PathElement;

    if !(y_top.is_finite() && y_bottom.is_finite()) || y_top >= y_bottom {
        return Vec::new();
    }

    let tolerance = INTERCEPT_FLATNESS;

    let mut segments: Vec<(Point, Point)> = Vec::new();
    let mut current = Point::zero();
    let mut contour_start = Point::zero();

    let mut charged = 0usize;
    for elem in path {
        // Charge the chords the previous element produced before
        // flattening the next one (a curve yields at most
        // `2^MAX_FLATTEN_DEPTH`).
        let produced = u64::try_from(segments.len() - charged).unwrap_or(u64::MAX);
        charged = segments.len();
        if !budget.charge(produced.saturating_mul(OUTLINE_SEGMENT_WORK)) {
            return Vec::new();
        }
        match elem {
            PathElement::Move(p) => {
                current = p;
                contour_start = p;
            }
            PathElement::Line(p) => {
                segments.push((current, p));
                current = p;
            }
            PathElement::Quad(c, p) => {
                flatten_quad(current, c, p, tolerance, 0, &mut segments);
                current = p;
            }
            PathElement::Conic(c, p, _w) => {
                // Approximate conic as quadratic (sufficient for decoration
                // intercepts; the exact rational-quadratic form isn't
                // needed at a 0.25px tolerance).
                flatten_quad(current, c, p, tolerance, 0, &mut segments);
                current = p;
            }
            PathElement::Cubic(c1, c2, p) => {
                flatten_cubic(current, c1, c2, p, tolerance, 0, &mut segments);
                current = p;
            }
            PathElement::Close => {
                if current != contour_start {
                    segments.push((current, contour_start));
                    current = contour_start;
                }
            }
        }
    }

    let produced = u64::try_from(segments.len() - charged).unwrap_or(u64::MAX);
    if !budget.charge(produced.saturating_mul(OUTLINE_SEGMENT_WORK)) {
        return Vec::new();
    }

    // For the gap-drawing case we want the *entire range* the outline
    // covers inside the band: clip every segment to the band and take the
    // min/max x over all the clipped pieces.
    let mut extent: Option<(Scalar, Scalar)> = None;
    for &(a, b) in &segments {
        if !(point_is_finite(a) && point_is_finite(b)) {
            continue;
        }
        let seg_top = a.y.min(b.y);
        let seg_bot = a.y.max(b.y);
        // Segment disjoint from band → skip.
        if seg_bot < y_top || seg_top > y_bottom {
            continue;
        }

        // Clip the segment to the band and record the x range of the
        // clipped portion. For a line segment (p1 → p2), parametrise by
        // t ∈ [0,1] and find the t range where y(t) ∈ [y_top, y_bottom].
        let dy = b.y - a.y;
        let (t0, t1) = if dy.abs() < 1e-6 {
            // Horizontal segment — lies entirely in the band if touching
            // it at all. Use the full range.
            (0.0f32, 1.0f32)
        } else {
            let mut t_enter = (y_top - a.y) / dy;
            let mut t_exit = (y_bottom - a.y) / dy;
            if t_enter > t_exit {
                std::mem::swap(&mut t_enter, &mut t_exit);
            }
            (t_enter.max(0.0), t_exit.min(1.0))
        };
        if t0 > t1 {
            continue;
        }
        let x0 = (b.x - a.x).mul_add(t0, a.x);
        let x1 = (b.x - a.x).mul_add(t1, a.x);
        let (lo, hi) = (x0.min(x1), x0.max(x1));
        extent = Some(extent.map_or((lo, hi), |(a, b)| (a.min(lo), b.max(hi))));
    }

    extent.into_iter().collect()
}

/// `path_band_intercepts_with_budget` on a fresh budget.
#[cfg(test)]
fn path_band_intercepts(
    path: &skia_rs_path::Path,
    y_top: Scalar,
    y_bottom: Scalar,
) -> Vec<(Scalar, Scalar)> {
    path_band_intercepts_with_budget(path, y_top, y_bottom, &mut GlyphWorkBudget::new())
}

/// Midpoint of two points.
#[inline]
const fn midpoint(a: skia_rs_core::Point, b: skia_rs_core::Point) -> skia_rs_core::Point {
    skia_rs_core::Point::new(f32::midpoint(a.x, b.x), f32::midpoint(a.y, b.y))
}

/// Squared distance between two points.
#[inline]
fn distance_squared(a: skia_rs_core::Point, b: skia_rs_core::Point) -> Scalar {
    let dx = a.x - b.x;
    let dy = a.y - b.y;
    dx.mul_add(dx, dy * dy)
}

/// Recursively subdivide a quadratic bezier into chord approximations
/// until the control point is within `tol` of the chord midpoint or
/// [`MAX_FLATTEN_DEPTH`] is reached. Non-finite curves emit nothing.
fn flatten_quad(
    p0: skia_rs_core::Point,
    p1: skia_rs_core::Point,
    p2: skia_rs_core::Point,
    tol: Scalar,
    depth: u32,
    out: &mut Vec<(skia_rs_core::Point, skia_rs_core::Point)>,
) {
    if !(point_is_finite(p0) && point_is_finite(p1) && point_is_finite(p2)) {
        return;
    }
    // Flat enough when the control point is within `tol` of the chord
    // midpoint.
    let tol_sq = tol * tol;
    let flat = distance_squared(p1, midpoint(p0, p2)) <= tol_sq;
    if flat || depth >= MAX_FLATTEN_DEPTH {
        out.push((p0, p2));
        return;
    }
    // Subdivide at t=0.5 using de Casteljau.
    let q0 = midpoint(p0, p1);
    let q1 = midpoint(p1, p2);
    let mid = midpoint(q0, q1);
    flatten_quad(p0, q0, mid, tol, depth + 1, out);
    flatten_quad(mid, q1, p2, tol, depth + 1, out);
}

/// Recursively subdivide a cubic bezier into chord approximations, with
/// the same depth cap and non-finite handling as [`flatten_quad`].
fn flatten_cubic(
    p0: skia_rs_core::Point,
    p1: skia_rs_core::Point,
    p2: skia_rs_core::Point,
    p3: skia_rs_core::Point,
    tol: Scalar,
    depth: u32,
    out: &mut Vec<(skia_rs_core::Point, skia_rs_core::Point)>,
) {
    if !(point_is_finite(p0) && point_is_finite(p1) && point_is_finite(p2) && point_is_finite(p3)) {
        return;
    }
    // Flatness heuristic: distance of both control points from the chord
    // midpoint.
    let tol_sq = tol * tol;
    let chord_mid = midpoint(p0, p3);
    let flat =
        distance_squared(p1, chord_mid) <= tol_sq && distance_squared(p2, chord_mid) <= tol_sq;
    if flat || depth >= MAX_FLATTEN_DEPTH {
        out.push((p0, p3));
        return;
    }
    // De Casteljau at t=0.5.
    let q0 = midpoint(p0, p1);
    let q1 = midpoint(p1, p2);
    let q2 = midpoint(p2, p3);
    let r0 = midpoint(q0, q1);
    let r1 = midpoint(q1, q2);
    let mid = midpoint(r0, r1);
    flatten_cubic(p0, q0, r0, mid, tol, depth + 1, out);
    flatten_cubic(mid, r1, q2, p3, tol, depth + 1, out);
}

/// Adapts `ttf_parser::OutlineBuilder` onto `skia_rs_path::PathBuilder`.
///
/// Fonts store outlines with y-axis pointing up; our Path lives in screen
/// space (y-down). The builder flips `y` and scales both axes by
/// `size / units_per_em` so the produced path is already in pixel units
/// relative to the glyph origin.
///
/// The font's `scale_x` and `skew_x` are folded in to match Skia's
/// `SkFontPriv::MakeTextMatrix` (`Scale(size*scaleX, size)` then
/// `postSkew(skewX, 0)`): with `px`/`py` the y-flipped, size-scaled screen
/// coordinates, the emitted point is `(scaleX * px + skewX * py, py)`. This
/// keeps `glyph_path` consistent with `glyph_advance`, which also scales x
/// by `scale_x`.
struct GlyphOutlineBuilder {
    builder: skia_rs_path::PathBuilder,
    scale: Scalar,
    scale_x: Scalar,
    skew_x: Scalar,
    /// Number of outline callbacks received so far.
    ops: u32,
}

/// Hard cap on the number of path segments one glyph outline may emit.
///
/// A backstop behind [`Typeface::is_glyph_outline_bounded`]: whatever the
/// font does (deep `CFF` subroutine nesting, a composite that slipped the
/// pre-flight walk), the path built for a single glyph cannot grow past
/// this many segments. Real glyphs use a few hundred.
const MAX_OUTLINE_OPS: u32 = 1 << 20;

/// Hard cap on the number of layers one colour glyph may produce; the
/// backstop behind [`Typeface::is_color_glyph_bounded`].
const MAX_COLOR_GLYPH_LAYERS: usize = 1 << 16;

impl GlyphOutlineBuilder {
    /// Map a font-space (y-up) point to the final screen-space point,
    /// applying the size/upem scale, y-flip, horizontal `scale_x`, and
    /// `skew_x` shear.
    #[inline]
    fn map(&self, x: f32, y: f32) -> (f32, f32) {
        let px = x * self.scale;
        let py = -y * self.scale;
        (self.scale_x.mul_add(px, self.skew_x * py), py)
    }

    /// Count one outline callback; `false` once the cap is exceeded, in
    /// which case the segment is dropped.
    #[inline]
    const fn admit(&mut self) -> bool {
        self.ops = self.ops.saturating_add(1);
        self.ops <= MAX_OUTLINE_OPS
    }
}

impl ttf_parser::OutlineBuilder for GlyphOutlineBuilder {
    fn move_to(&mut self, x: f32, y: f32) {
        if !self.admit() {
            return;
        }
        let (x, y) = self.map(x, y);
        self.builder.move_to(x, y);
    }

    fn line_to(&mut self, x: f32, y: f32) {
        if !self.admit() {
            return;
        }
        let (x, y) = self.map(x, y);
        self.builder.line_to(x, y);
    }

    fn quad_to(&mut self, x1: f32, y1: f32, x: f32, y: f32) {
        if !self.admit() {
            return;
        }
        let (x1, y1) = self.map(x1, y1);
        let (x, y) = self.map(x, y);
        self.builder.quad_to(x1, y1, x, y);
    }

    fn curve_to(&mut self, x1: f32, y1: f32, x2: f32, y2: f32, x: f32, y: f32) {
        if !self.admit() {
            return;
        }
        let (x1, y1) = self.map(x1, y1);
        let (x2, y2) = self.map(x2, y2);
        let (x, y) = self.map(x, y);
        self.builder.cubic_to(x1, y1, x2, y2, x, y);
    }

    fn close(&mut self) {
        if !self.admit() {
            return;
        }
        self.builder.close();
    }
}

/// Raster image data extracted from a color glyph bitmap strike
/// (`CBDT`/`CBLC`, `sbix`, or `bdat`).
///
/// The `format` field distinguishes encoded (PNG) from raw-bitmap data.
/// Callers typically delegate PNG decoding to `skia-rs-codec`; raw bitmap
/// formats can be uploaded to a texture directly (with the documented
/// byte-order caveat for `PremulBgra32`).
#[derive(Debug, Clone)]
pub struct GlyphImage {
    /// Image width in pixels.
    pub width: i32,
    /// Image height in pixels.
    pub height: i32,
    /// Raw encoded or raw bitmap data. See `format` for the byte layout.
    pub pixels: Vec<u8>,
    /// Pixel layout / encoding of `pixels`.
    pub format: GlyphImageFormat,
    /// Left offset from glyph origin, in display pixels (scaled from the
    /// strike's native ppem to the font's current size).
    pub left: Scalar,
    /// Offset of the image's top edge from the glyph origin, in display
    /// pixels, y-down (negative = above the baseline). Like `left`, scaled
    /// from the strike's ppem; `width`/`height` stay in strike pixels.
    pub top: Scalar,
}

/// Pixel format of a [`GlyphImage`].
///
/// Mirrors `ttf_parser::RasterImageFormat` but is re-exported here so the
/// skia-rs-text public surface does not leak a ttf-parser type. See the
/// OpenType `CBDT`/`sbix` specs for each format's bit layout.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GlyphImageFormat {
    /// PNG-encoded bytes. Delegate decoding to `skia-rs-codec`.
    Png,
    /// 1-bit-per-pixel monochrome bitmap, row-aligned to byte boundary.
    /// MSB is the first pixel in each byte.
    Mono,
    /// 2-bits-per-pixel grayscale bitmap.
    Gray2,
    /// 4-bits-per-pixel grayscale bitmap.
    Gray4,
    /// 8-bits-per-pixel grayscale bitmap.
    Gray8,
    /// 32-bit premultiplied BGRA (per the `CBDT` / `sbix` spec).
    PremulBgra32,
}

/// Gradient wrap mode (how a gradient extends past its defined range).
///
/// Mirrors `ttf_parser::colr::GradientExtend` so callers of the
/// skia-rs-text public API don't need a direct ttf-parser dependency.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GradientExtend {
    /// Clamp to the edge colors (default).
    Pad,
    /// Repeat the gradient pattern.
    Repeat,
    /// Reflect the gradient pattern.
    Reflect,
}

impl From<ttf_parser::colr::GradientExtend> for GradientExtend {
    fn from(v: ttf_parser::colr::GradientExtend) -> Self {
        match v {
            ttf_parser::colr::GradientExtend::Pad => Self::Pad,
            ttf_parser::colr::GradientExtend::Repeat => Self::Repeat,
            ttf_parser::colr::GradientExtend::Reflect => Self::Reflect,
        }
    }
}

/// A single colour stop on a gradient.
///
/// `offset` is a parametric position in `[0, 1]` along the gradient's
/// line / radial axis / sweep arc. `color` is a `0xAARRGGBB` u32
/// matching the convention used elsewhere in the crate.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GradientStop {
    /// Stop position in `[0, 1]` along the gradient axis.
    pub offset: u32,
    /// ARGB color (0xAARRGGBB). Encoded as u32 so `GradientStop` can
    /// stay `Copy`; use [`GradientStop::offset_f32`] to read the offset
    /// as a float.
    pub color: u32,
}

impl GradientStop {
    /// Create a stop from a float offset and ARGB color.
    #[inline]
    #[must_use]
    pub const fn new(offset: f32, color: u32) -> Self {
        Self {
            offset: offset.to_bits(),
            color,
        }
    }

    /// Return the offset as a float in `[0, 1]`.
    #[inline]
    #[must_use]
    pub const fn offset_f32(&self) -> f32 {
        f32::from_bits(self.offset)
    }
}

/// The paint (fill) for a single `COLR` layer.
///
/// For COLR v0 and simple v1 solid-fill paints this is [`GlyphPaint::Solid`].
/// For COLR v1 gradient paints the three forms — linear, radial, sweep —
/// are preserved with their full geometric definition, so downstream
/// paint pipelines (e.g. `skia-rs-paint`'s gradient shaders) can
/// rasterise them faithfully. Stops are returned in the order stored
/// in the font; callers that need sorted stops should sort by
/// [`GradientStop::offset_f32`] before sampling.
#[derive(Debug, Clone, PartialEq)]
pub enum GlyphPaint {
    /// A solid `0xAARRGGBB` color.
    Solid(u32),
    /// A three-point linear gradient.
    ///
    /// Following the COLR v1 spec, the line is defined by three points
    /// `(p0, p1, p2)` where `p0..p1` is the gradient direction and
    /// `p0..p2` is the "rotation" axis — callers that only need the
    /// common two-point linear gradient can ignore `p2` and derive the
    /// perpendicular direction from `p1 - p0`.
    LinearGradient {
        /// Start point.
        p0: Point,
        /// End point.
        p1: Point,
        /// Rotation/skew reference point.
        p2: Point,
        /// Colour stops along `p0..p1`.
        stops: Vec<GradientStop>,
        /// Wrap mode for samples outside `[0, 1]`.
        extend: GradientExtend,
    },
    /// A two-circle radial gradient.
    RadialGradient {
        /// Centre of the start circle.
        c0: Point,
        /// Radius of the start circle.
        r0: f32,
        /// Centre of the end circle.
        c1: Point,
        /// Radius of the end circle.
        r1: f32,
        /// Colour stops.
        stops: Vec<GradientStop>,
        /// Wrap mode.
        extend: GradientExtend,
    },
    /// A sweep gradient.
    SweepGradient {
        /// Centre of the sweep.
        center: Point,
        /// Start angle in **degrees**, counter-clockwise from the positive
        /// x-axis (matching Skia's `SkShaders::SweepGradient`, which takes
        /// degrees). Passed straight through from the COLR paint.
        start_angle: f32,
        /// End angle in **degrees**.
        end_angle: f32,
        /// Colour stops.
        stops: Vec<GradientStop>,
        /// Wrap mode.
        extend: GradientExtend,
    },
}

impl GlyphPaint {
    /// Return a representative ARGB color for the paint.
    ///
    /// For a solid paint this is the fill color. For a gradient paint
    /// this is the first stop's colour, which matches the "sample the
    /// gradient at t=0" approximation used as a fallback when the
    /// caller can't rasterise a real gradient. Returns `0xFF_00_00_00`
    /// (opaque black) if the gradient has no stops.
    #[must_use]
    pub fn representative_color(&self) -> u32 {
        match self {
            Self::Solid(c) => *c,
            Self::LinearGradient { stops, .. }
            | Self::RadialGradient { stops, .. }
            | Self::SweepGradient { stops, .. } => stops.first().map_or(0xFF_00_00_00, |s| s.color),
        }
    }

    /// Returns `true` if this paint is a gradient (i.e. not
    /// [`GlyphPaint::Solid`]).
    #[inline]
    #[must_use]
    pub const fn is_gradient(&self) -> bool {
        !matches!(self, Self::Solid(_))
    }

    /// Returns `true` if the paint is fully transparent everywhere (a solid
    /// colour, or every stop of a gradient, with zero alpha), so a layer
    /// filling with it draws nothing. [`Font::glyph_color_layers`] emits
    /// such a layer to record a `PaintComposite` group that has no layer
    /// of its own (see [`ColorGlyphLayer::groups`]).
    #[must_use]
    pub fn is_transparent(&self) -> bool {
        match self {
            Self::Solid(c) => c >> 24 == 0,
            Self::LinearGradient { stops, .. }
            | Self::RadialGradient { stops, .. }
            | Self::SweepGradient { stops, .. } => {
                !stops.is_empty() && stops.iter().all(|s| s.color >> 24 == 0)
            }
        }
    }
}

/// Composite mode for a COLR v1 layer.
///
/// Mirrors `ttf_parser::colr::CompositeMode` — the full Porter-Duff +
/// blend-mode set so callers can implement the COLR v1 composite node
/// without leaking a ttf-parser type. `SrcOver` is overwhelmingly the
/// common case in real fonts.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CompositeMode {
    /// `Clear` composite.
    Clear,
    /// `Source` composite.
    Source,
    /// `Destination` composite.
    Destination,
    /// `SourceOver` (aka `SrcOver`) composite — the default.
    SourceOver,
    /// `DestinationOver` composite.
    DestinationOver,
    /// `SourceIn` composite.
    SourceIn,
    /// `DestinationIn` composite.
    DestinationIn,
    /// `SourceOut` composite.
    SourceOut,
    /// `DestinationOut` composite.
    DestinationOut,
    /// `SourceAtop` composite.
    SourceAtop,
    /// `DestinationAtop` composite.
    DestinationAtop,
    /// `Xor` composite.
    Xor,
    /// `Plus` composite.
    Plus,
    /// `Screen` blend.
    Screen,
    /// `Overlay` blend.
    Overlay,
    /// `Darken` blend.
    Darken,
    /// `Lighten` blend.
    Lighten,
    /// `ColorDodge` blend.
    ColorDodge,
    /// `ColorBurn` blend.
    ColorBurn,
    /// `HardLight` blend.
    HardLight,
    /// `SoftLight` blend.
    SoftLight,
    /// `Difference` blend.
    Difference,
    /// `Exclusion` blend.
    Exclusion,
    /// `Multiply` blend.
    Multiply,
    /// `Hue` blend.
    Hue,
    /// `Saturation` blend.
    Saturation,
    /// `Color` blend.
    Color,
    /// `Luminosity` blend.
    Luminosity,
}

impl CompositeMode {
    /// Whether compositing an empty (fully transparent) source with this
    /// mode changes the backdrop: `Clear`, `Source`, `SourceIn`,
    /// `DestinationIn`, `SourceOut` and `DestinationAtop` erase it; every
    /// other mode leaves it as it is.
    #[must_use]
    pub const fn erases_without_source(self) -> bool {
        matches!(
            self,
            Self::Clear
                | Self::Source
                | Self::SourceIn
                | Self::DestinationIn
                | Self::SourceOut
                | Self::DestinationAtop
        )
    }
}

impl From<ttf_parser::colr::CompositeMode> for CompositeMode {
    fn from(m: ttf_parser::colr::CompositeMode) -> Self {
        use ttf_parser::colr::CompositeMode as M;
        match m {
            M::Clear => Self::Clear,
            M::Source => Self::Source,
            M::Destination => Self::Destination,
            M::SourceOver => Self::SourceOver,
            M::DestinationOver => Self::DestinationOver,
            M::SourceIn => Self::SourceIn,
            M::DestinationIn => Self::DestinationIn,
            M::SourceOut => Self::SourceOut,
            M::DestinationOut => Self::DestinationOut,
            M::SourceAtop => Self::SourceAtop,
            M::DestinationAtop => Self::DestinationAtop,
            M::Xor => Self::Xor,
            M::Plus => Self::Plus,
            M::Screen => Self::Screen,
            M::Overlay => Self::Overlay,
            M::Darken => Self::Darken,
            M::Lighten => Self::Lighten,
            M::ColorDodge => Self::ColorDodge,
            M::ColorBurn => Self::ColorBurn,
            M::HardLight => Self::HardLight,
            M::SoftLight => Self::SoftLight,
            M::Difference => Self::Difference,
            M::Exclusion => Self::Exclusion,
            M::Multiply => Self::Multiply,
            M::Hue => Self::Hue,
            M::Saturation => Self::Saturation,
            M::Color => Self::Color,
            M::Luminosity => Self::Luminosity,
        }
    }
}

/// A single layer of a `COLR` color glyph.
///
/// Produced by [`Font::glyph_color_layers`]. A color glyph is composed
/// by drawing each layer in order: resolve `glyph`'s outline via
/// [`Font::glyph_path`], transform it by `transform`, intersect with
/// `clip_glyph`'s outline transformed by `clip_transform` if present, then
/// fill with `paint` (its geometry mapped by `paint_transform`) using
/// `composite_mode`.
///
/// The three transforms differ when a COLR v1 `PaintTransform` sits
/// *inside* a `PaintGlyph`: it moves the paint (and any glyph nested
/// deeper), not the outline the `PaintGlyph` clips to — as in Skia, which
/// clips to the outline under the current matrix before concatenating the
/// child's transform.
///
/// COLR v0 always emits solid layers with identity transforms and no
/// clip. COLR v1 can emit any combination of the above.
#[derive(Debug, Clone, PartialEq)]
pub struct ColorGlyphLayer {
    /// Glyph id of the layer's outline.
    pub glyph: u16,
    /// The paint (fill) for this layer.
    pub paint: GlyphPaint,
    /// Affine transform of the layer's outline (`glyph`): the one active
    /// where the outline was emitted (for COLR v1, at its `PaintGlyph`).
    /// Identity for COLR v0 and outside any `PaintTransform` subtree. The
    /// transform is in the same y-down screen space as [`Font::glyph_path`]
    /// outputs — a concat of the COLR-graph transforms with the Y-flip
    /// already applied.
    pub transform: Matrix,
    /// Affine transform active at the paint node, in the same space as
    /// `transform`: maps the gradient geometry of `paint`. Equal to
    /// `transform` unless a `PaintTransform` lies between the layer's
    /// `PaintGlyph` and its paint.
    pub paint_transform: Matrix,
    /// Optional clip glyph id. When set, the layer's outline should be
    /// clipped by this glyph's outline before filling — this is the
    /// COLR v1 `PaintGlyph` (outline-as-clip) primitive.
    pub clip_glyph: Option<u16>,
    /// Affine transform of `clip_glyph`'s outline: the one active at its
    /// `PaintGlyph`. Identity when there is no `clip_glyph`.
    pub clip_transform: Matrix,
    /// Every rectangular clip from the COLR v1 `ClipList` active at the
    /// layer — the base glyph's box and those of the `PaintColrGlyph`s
    /// leading to it — outermost first. The layer is clipped by all of
    /// them (their intersection). Empty when no clip box is active.
    pub clip_boxes: Vec<ColorClipBox>,
    /// Composite mode of the innermost `PaintComposite` group the layer
    /// is drawn in (the last entry of `groups`), or
    /// [`CompositeMode::SourceOver`] outside any `PaintComposite`.
    pub composite_mode: CompositeMode,
    /// The `PaintComposite` layer groups the layer is drawn into,
    /// outermost first. Consecutive layers sharing a group (same
    /// [`ColorLayerGroup::id`]) are drawn into the same offscreen layer.
    /// As in Skia, a `PaintComposite` draws its backdrop into an isolated
    /// group composited with `SourceOver`, and its source into a nested
    /// group composited onto the backdrop with the composite mode; the
    /// layers themselves are drawn with `SourceOver`. Empty outside any
    /// `PaintComposite` (always for COLR v0).
    ///
    /// A group that has no layer of its own but changes its parent when
    /// composited empty (`Clear`, `Source`, `SourceIn`, `DestinationIn`,
    /// `SourceOut`, `DestinationAtop` erase the backdrop) is recorded by
    /// a layer of glyph 0 with a [transparent](GlyphPaint::is_transparent)
    /// paint, which renderers should draw as nothing but whose groups they
    /// should open and composite like any other.
    pub groups: Vec<ColorLayerGroup>,
}

/// A rectangular COLR v1 `ClipList` clip box, with the transform active
/// where it applied.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ColorClipBox {
    /// The box in font design units converted to the y-down screen
    /// convention (`top = -yMax`, `bottom = -yMin`). Callers scale it by
    /// `size / units_per_em` (and the font's `scale_x`/`skew_x`) as the
    /// glyph outlines are, then map it by `transform`.
    pub rect: skia_rs_core::Rect,
    /// The COLR transform active where the box applied (at its
    /// `PaintColrGlyph`), in the same space as
    /// [`ColorGlyphLayer::transform`]. Identity for the base glyph's box.
    pub transform: Matrix,
}

/// One COLR v1 `PaintComposite` layer group: an offscreen layer that is
/// composited onto its parent with `mode` when it closes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ColorLayerGroup {
    /// Identifies the group within one glyph's layer list: layers whose
    /// group entries carry the same id were drawn into the same group.
    pub id: u32,
    /// The mode the group is composited onto its parent with.
    pub mode: CompositeMode,
}

impl ColorGlyphLayer {
    /// Convenience accessor for the layer's "representative" ARGB color.
    ///
    /// For solid fills this is the fill color; for gradient fills this
    /// is the first stop's color — useful as a fallback when the
    /// caller can't rasterise the full gradient.
    #[inline]
    #[must_use]
    pub fn color(&self) -> u32 {
        self.paint.representative_color()
    }

    /// Returns `true` if the layer's paint is a gradient.
    ///
    /// Preserved for source compatibility with the Phase 6A API — new
    /// code should match on [`Self::paint`] directly.
    #[inline]
    #[must_use]
    pub const fn is_gradient(&self) -> bool {
        self.paint.is_gradient()
    }
}

/// Convert a `0xAARRGGBB` u32 to `ttf_parser`'s `RgbaColor`.
fn ttf_rgba_from_argb(argb: u32) -> ttf_parser::RgbaColor {
    let a = ((argb >> 24) & 0xff) as u8;
    let r = ((argb >> 16) & 0xff) as u8;
    let g = ((argb >> 8) & 0xff) as u8;
    let b = (argb & 0xff) as u8;
    ttf_parser::RgbaColor::new(r, g, b, a)
}

/// Pack a `ttf_parser` `RgbaColor` back into an ARGB u32.
fn argb_from_ttf_rgba(c: ttf_parser::RgbaColor) -> u32 {
    (u32::from(c.alpha) << 24)
        | (u32::from(c.red) << 16)
        | (u32::from(c.green) << 8)
        | u32::from(c.blue)
}

/// Convert a ttf-parser affine (`a b c d e f` column vectors in y-up
/// font space) to a `skia_rs_core::Matrix` in y-down screen space.
///
/// ttf-parser's transform acts on y-up coordinates with:
///   x' = a*x + c*y + e
///   y' = b*x + d*y + f
/// Composing with the font's Y-flip (which `glyph_path` already applies)
/// means a COLR transform stays consistent as long as we keep a / d / e
/// straight and negate the Y components (b, c, f) when mapping into
/// screen space — this matches the y-flip applied inside
/// `GlyphOutlineBuilder`.
/// Unscaled convenience wrapper (scale = 1.0). Only used by tests that
/// exercise the y-flip/skew mapping in isolation; production code always
/// goes through [`matrix_from_ttf_transform_scaled`] with the font's
/// size/upem scale.
#[cfg(test)]
fn matrix_from_ttf_transform(t: ttf_parser::Transform) -> Matrix {
    matrix_from_ttf_transform_scaled(t, 1.0, 1.0, 0.0)
}

/// Like [`matrix_from_ttf_transform`], but maps the transform into the
/// same pixel-space, text-matrix convention as the (already-scaled/sheared)
/// glyph outline: `scale` = size/upem, `scale_x`/`skew_x` are the font's
/// synthetic condense/oblique factors, matching `GlyphOutlineBuilder::map`.
///
/// A COLR transform `A` acts on font-space points; the outline it composes
/// against has already been mapped into pixel space by the linear map `L`
/// that `GlyphOutlineBuilder::map` applies (scale, y-flip, `scale_x`, `skew_x`).
/// To keep `A` consistent with pixel-space geometry it must be conjugated:
/// `T = L · A · L⁻¹`, so that `T(L(p)) == L(A(p))` for every font-space
/// point `p`. When `scale_x == 1.0 && skew_x == 0.0`, `L` reduces to the
/// plain `diag(scale, -scale)` y-flip and this is byte-identical to the
/// historical `a, -c, e*scale, -b, d, -f*scale` formula.
fn matrix_from_ttf_transform_scaled(
    t: ttf_parser::Transform,
    scale: Scalar,
    scale_x: Scalar,
    skew_x: Scalar,
) -> Matrix {
    // Row-major 3x3, matching `Matrix::values`:
    //   | scale_x  skew_x   trans_x |   | a  c   e |
    //   | skew_y   scale_y  trans_y | = | b  d   f |   (in font y-up)
    //   |    0       0        1    |   | 0  0   1 |
    let a = Matrix {
        values: [t.a, t.c, t.e, t.b, t.d, t.f, 0.0, 0.0, 1.0],
    };
    // L: the same linear map `GlyphOutlineBuilder::map` applies to outline
    // points (translation-free, since it maps vectors/paint geometry, not
    // positions relative to an origin).
    let l = Matrix {
        values: [
            scale_x * scale,
            -skew_x * scale,
            0.0,
            0.0,
            -scale,
            0.0,
            0.0,
            0.0,
            1.0,
        ],
    };
    let l_inv = l.invert().unwrap_or(Matrix::IDENTITY);
    l.concat(&a).concat(&l_inv)
}

/// One entry on the walker's clip stack. COLR clips come in two flavours:
/// an outline-shaped clip from a `PaintGlyph` node, and a rectangular
/// clip box from the `ClipList`. They must be tracked distinctly so a box
/// clip never masquerades as a glyph clip (previously a sentinel gid 0 was
/// pushed, which — now that .notdef has a real outline — would clip layers
/// to the tofu box).
#[derive(Clone, Copy)]
enum ClipEntry {
    /// Outline-as-clip from a `PaintGlyph`, with the transform active when
    /// it was pushed (transforms pushed later apply to its child paint,
    /// not to this outline).
    Glyph(u16, Matrix),
    /// Rectangular clip box from the `ClipList`, in y-down screen
    /// convention (font units), with the transform active when it was
    /// pushed.
    Box(skia_rs_core::Rect, Matrix),
}

/// Painter implementation that walks the COLR paint graph and collects
/// typed `ColorGlyphLayer`s.
///
/// For **COLR v0** the driver pairs `outline_glyph(gid)` directly with
/// `paint(...)`, so `current_glyph` holds the fill shape when `paint` runs.
///
/// For **COLR v1** a `PaintGlyph` drives `outline_glyph(gid)` →
/// `push_clip()` (which *consumes* the outline onto the clip stack) →
/// child `paint(...)` → `pop_clip()`. So at `paint` time `current_glyph`
/// is `None` and the fill shape is the innermost glyph clip on the stack.
/// Transform, clip, and composite stacks track the active context so each
/// emitted layer captures its effective transform, clip, and mode.
struct ColorLayerWalker {
    layers: Vec<ColorGlyphLayer>,
    /// The glyph id most recently seen via `outline_glyph`. Consumed
    /// by the next `paint` / `push_clip` call.
    current_glyph: Option<u16>,
    palette: u16,
    foreground: ttf_parser::RgbaColor,
    /// `size / units_per_em`, applied to every COLR transform
    /// translation and gradient point/radius so paint geometry lands
    /// in the same pixel space as the (already-scaled) glyph outlines.
    /// COLR v0 never carries transforms or gradients, so this is a
    /// no-op for v0 fonts.
    scale: Scalar,
    /// The font's synthetic `scale_x`/`skew_x`, folded into COLR paint
    /// geometry the same way `GlyphOutlineBuilder::map` folds them into
    /// the glyph outline, so gradients and transforms stay aligned with
    /// a condensed/expanded or obliqued outline. No-op when 1.0/0.0.
    scale_x: Scalar,
    skew_x: Scalar,
    /// Stack of accumulated transforms. Top element is the currently
    /// active transform; `push_transform` composes onto it.
    transform_stack: Vec<Matrix>,
    /// Stack of active clips (glyph outlines and/or boxes).
    clip_stack: Vec<ClipEntry>,
    /// Stack of open `PaintComposite` layer groups pushed via
    /// `push_layer`, outermost first.
    layer_stack: Vec<ColorLayerGroup>,
    /// The id the next pushed layer group gets.
    next_group_id: u32,
    /// For every open group of `layer_stack`, the number of layers
    /// emitted before it was pushed.
    layer_starts: Vec<usize>,
}

impl ColorLayerWalker {
    #[inline]
    fn current_transform(&self) -> Matrix {
        *self.transform_stack.last().unwrap_or(&Matrix::IDENTITY)
    }

    /// Return the `n`-th glyph clip scanning from the top of the clip
    /// stack (0 = innermost/topmost), skipping box clips, with the
    /// transform it was pushed under.
    fn nth_glyph_clip_from_top(&self, n: usize) -> Option<(u16, Matrix)> {
        self.clip_stack
            .iter()
            .rev()
            .filter_map(|e| match e {
                ClipEntry::Glyph(g, m) => Some((*g, *m)),
                ClipEntry::Box(..) => None,
            })
            .nth(n)
    }

    /// Every active clip box, outermost first.
    fn clip_boxes(&self) -> Vec<ColorClipBox> {
        self.clip_stack
            .iter()
            .filter_map(|e| match e {
                ClipEntry::Box(rect, transform) => Some(ColorClipBox {
                    rect: *rect,
                    transform: *transform,
                }),
                ClipEntry::Glyph(..) => None,
            })
            .collect()
    }

    #[inline]
    fn current_composite(&self) -> CompositeMode {
        self.layer_stack
            .last()
            .map_or(CompositeMode::SourceOver, |g| g.mode)
    }

    /// Convert a `ttf_parser::colr::Paint` into our typed `GlyphPaint`.
    fn convert_paint(&self, paint: ttf_parser::colr::Paint<'_>) -> GlyphPaint {
        let palette = self.palette;
        match paint {
            ttf_parser::colr::Paint::Solid(color) => GlyphPaint::Solid(argb_from_ttf_rgba(color)),
            ttf_parser::colr::Paint::LinearGradient(g) => {
                // Font space is y-up; our glyph paths live in y-down
                // screen space, already scaled by size/upem and sheared by
                // scale_x/skew_x. `scale_colr_point` applies the same
                // text-matrix mapping so gradient geometry (font design
                // units) matches the scaled/sheared outline (pixel units).
                let (s, sx, kx) = (self.scale, self.scale_x, self.skew_x);
                GlyphPaint::LinearGradient {
                    p0: scale_colr_point(g.x0, g.y0, s, sx, kx),
                    p1: scale_colr_point(g.x1, g.y1, s, sx, kx),
                    p2: scale_colr_point(g.x2, g.y2, s, sx, kx),
                    stops: collect_stops(g.stops(palette, &[])),
                    extend: g.extend.into(),
                }
            }
            ttf_parser::colr::Paint::RadialGradient(g) => {
                let (s, sx, kx) = (self.scale, self.scale_x, self.skew_x);
                GlyphPaint::RadialGradient {
                    c0: scale_colr_point(g.x0, g.y0, s, sx, kx),
                    r0: g.r0 * s,
                    c1: scale_colr_point(g.x1, g.y1, s, sx, kx),
                    r1: g.r1 * s,
                    stops: collect_stops(g.stops(palette, &[])),
                    extend: g.extend.into(),
                }
            }
            ttf_parser::colr::Paint::SweepGradient(g) => {
                // ttf-parser hands back the raw F2Dot14 sweep angles, which
                // the COLR spec stores in units of 180° (i.e. degrees / 180).
                // Multiply by 180 to recover degrees. Upstream (Skia's
                // fontations port) negates the centre's y but passes the
                // degree angle *straight* into the sweep shader — no extra
                // negation — so we do the same. The centre point is in font
                // design units and must be scaled to pixel space like the
                // linear/radial gradient points; angles are unit-less.
                let (s, sx, kx) = (self.scale, self.scale_x, self.skew_x);
                GlyphPaint::SweepGradient {
                    center: scale_colr_point(g.center_x, g.center_y, s, sx, kx),
                    start_angle: sweep_angle_degrees(g.start_angle),
                    end_angle: sweep_angle_degrees(g.end_angle),
                    stops: collect_stops(g.stops(palette, &[])),
                    extend: g.extend.into(),
                }
            }
        }
    }
}

/// Map a COLR gradient control point from font design units (y-up) into
/// the pixel-space, y-down convention used by the emitted layers. This is
/// the exact mapping `GlyphOutlineBuilder::map` applies to outline points:
/// scale by `size / upem`, flip y, then fold in the font's `scale_x`
/// (horizontal condense/expand) and `skew_x` (synthetic oblique) shear, so
/// gradient geometry lands in the same text-matrix space as the
/// already-scaled/sheared glyph outline.
#[inline]
fn scale_colr_point(x: f32, y: f32, scale: Scalar, scale_x: Scalar, skew_x: Scalar) -> Point {
    let px = x * scale;
    let py = -y * scale;
    Point::new(scale_x.mul_add(px, skew_x * py), py)
}

/// Convert a raw COLR sweep angle (an `F2Dot14` in units of 180°, as handed
/// back by ttf-parser) to degrees. No negation is applied — see the note
/// in [`ColorLayerWalker::convert_paint`].
#[inline]
fn sweep_angle_degrees(raw: f32) -> f32 {
    raw * 180.0
}

fn collect_stops(iter: ttf_parser::colr::GradientStopsIter<'_, '_>) -> Vec<GradientStop> {
    iter.map(|s| GradientStop::new(s.stop_offset, argb_from_ttf_rgba(s.color)))
        .collect()
}

impl<'a> ttf_parser::colr::Painter<'a> for ColorLayerWalker {
    fn outline_glyph(&mut self, glyph_id: ttf_parser::GlyphId) {
        // Record which glyph is the current outline target; the next
        // `paint` call will consume this and emit a layer.
        self.current_glyph = Some(glyph_id.0);
    }

    fn paint(&mut self, paint: ttf_parser::colr::Paint<'a>) {
        // Determine the fill shape and any surviving clip.
        //
        // COLR v0: `outline_glyph` set `current_glyph`; that's the fill
        // shape, clipped by whatever glyph clip is active (normally none).
        //
        // COLR v1: `push_clip` already consumed the outline, so
        // `current_glyph` is None. The fill shape is the innermost glyph
        // clip; the next-outer glyph clip (if any) still constrains it.
        // Each outline keeps the transform it was emitted under; the paint
        // takes the one active now.
        let paint_transform = self.current_transform();
        let ((glyph, transform), clip) = if let Some(g) = self.current_glyph.take() {
            ((g, paint_transform), self.nth_glyph_clip_from_top(0))
        } else if let Some(fill) = self.nth_glyph_clip_from_top(0) {
            (fill, self.nth_glyph_clip_from_top(1))
        } else {
            return;
        };
        let clip_glyph = clip.map(|(g, _)| g);
        let clip_transform = clip.map_or(Matrix::IDENTITY, |(_, m)| m);
        // Backstop against paint-graph bombs: never accumulate more than
        // the pre-flight budget allows.
        if self.layers.len() >= MAX_COLOR_GLYPH_LAYERS {
            return;
        }

        let clip_boxes = self.clip_boxes();
        let composite_mode = self.current_composite();
        let paint = self.convert_paint(paint);

        // If the paint is a gradient with no stops (malformed font or
        // ttf-parser truncation), fall back to a solid foreground fill
        // so the layer still renders as *something* rather than being
        // silently dropped.
        let paint = if paint.is_gradient() {
            match &paint {
                GlyphPaint::LinearGradient { stops, .. }
                | GlyphPaint::RadialGradient { stops, .. }
                | GlyphPaint::SweepGradient { stops, .. }
                    if stops.is_empty() =>
                {
                    GlyphPaint::Solid(argb_from_ttf_rgba(self.foreground))
                }
                _ => paint,
            }
        } else {
            paint
        };

        self.layers.push(ColorGlyphLayer {
            glyph,
            paint,
            transform,
            paint_transform,
            clip_glyph,
            clip_transform,
            clip_boxes,
            composite_mode,
            groups: self.layer_stack.clone(),
        });
    }

    fn push_clip(&mut self) {
        // The current outline becomes the clip shape for subsequent
        // layers until `pop_clip`. Consume it so the next paint call
        // doesn't accidentally pair with it. A `push_clip` with no
        // preceding `outline_glyph` is malformed; still push a balanced
        // entry (the .notdef outline) so `pop_clip` stays balanced.
        let g = self.current_glyph.take().unwrap_or(0);
        let transform = self.current_transform();
        self.clip_stack.push(ClipEntry::Glyph(g, transform));
    }

    fn push_clip_box(&mut self, clipbox: ttf_parser::colr::ClipBox) {
        // Rectangular clip from the COLR `ClipList`. Represent it as a
        // distinct box entry (never a sentinel gid 0) so it does not
        // masquerade as a glyph-shaped clip. Font space is y-up; convert
        // to the y-down screen convention used elsewhere. The box is in
        // the coordinate space of the `PaintColrGlyph` that reached it, so
        // it keeps the transform active now (as Skia clips under the
        // current canvas matrix); outer boxes keep clipping too.
        let rect = skia_rs_core::Rect::new(
            clipbox.x_min as Scalar,
            -(clipbox.y_max as Scalar),
            clipbox.x_max as Scalar,
            -(clipbox.y_min as Scalar),
        );
        self.clip_stack
            .push(ClipEntry::Box(rect, self.current_transform()));
    }

    fn pop_clip(&mut self) {
        self.clip_stack.pop();
    }

    fn push_layer(&mut self, mode: ttf_parser::colr::CompositeMode) {
        // ttf-parser drives a `PaintComposite` as
        // `push_layer(SourceOver)`, backdrop, `push_layer(mode)`, source,
        // `pop_layer`, `pop_layer` — the nested `saveLayer`s Skia draws it
        // with. Each push opens a distinct group.
        let id = self.next_group_id;
        self.next_group_id = self.next_group_id.wrapping_add(1);
        self.layer_stack.push(ColorLayerGroup {
            id,
            mode: mode.into(),
        });
        self.layer_starts.push(self.layers.len());
    }

    fn pop_layer(&mut self) {
        // A group that emitted no layer is still composited (as Skia's
        // `saveLayer`/`restore` pair is): record it with a transparent
        // layer when compositing it empty changes its parent.
        let start = self.layer_starts.pop();
        if let Some(group) = self.layer_stack.last().copied()
            && start == Some(self.layers.len())
            && group.mode.erases_without_source()
            && self.layers.len() < MAX_COLOR_GLYPH_LAYERS
        {
            let transform = self.current_transform();
            self.layers.push(ColorGlyphLayer {
                glyph: 0,
                paint: GlyphPaint::Solid(0),
                transform,
                paint_transform: transform,
                clip_glyph: None,
                clip_transform: Matrix::IDENTITY,
                clip_boxes: self.clip_boxes(),
                composite_mode: group.mode,
                groups: self.layer_stack.clone(),
            });
        }
        self.layer_stack.pop();
    }

    fn push_transform(&mut self, transform: ttf_parser::Transform) {
        let local =
            matrix_from_ttf_transform_scaled(transform, self.scale, self.scale_x, self.skew_x);
        let combined = self.current_transform().concat(&local);
        self.transform_stack.push(combined);
    }

    fn pop_transform(&mut self) {
        // Keep at least one identity on the stack so
        // `current_transform` never underflows on a malformed font.
        if self.transform_stack.len() > 1 {
            self.transform_stack.pop();
        }
    }
}

#[cfg(test)]
#[allow(
    clippy::float_cmp,
    reason = "exact-value assertions on deterministic metric math"
)]
mod tests {
    use super::*;

    #[test]
    fn band_intercepts_merge_overlapping_intervals_without_false_gaps() {
        // Two edges crossing the band [0, 10]: one spans x in [0, 10], the
        // other x in [2, 3] (contained). Sorting the flat endpoint list used
        // to re-pair them as (0, 2) and (3, 10), opening a false gap at 2..3.
        let mut b = skia_rs_path::PathBuilder::new();
        b.move_to(0.0, 0.0).line_to(10.0, 10.0);
        b.move_to(2.0, 0.0).line_to(3.0, 10.0);
        let path = b.build();

        // One glyph outline contributes one `(min, max)` extent.
        assert_eq!(path_band_intercepts(&path, 0.0, 10.0), vec![(0.0, 10.0)]);
        // Across glyphs the intervals are merged as pairs, too.
        assert_eq!(
            merge_intervals(vec![(2.0, 3.0), (0.0, 10.0)], 0.0),
            vec![0.0, 10.0]
        );
    }

    #[test]
    fn band_intercepts_follow_a_curve_that_meets_the_band_at_a_shallow_angle() {
        // An arch 200 px wide and 2 px high; the band starts 0.1 px below
        // its top. y(t) = 8t(1 - t) >= 1.9 for t in [0.388, 0.612]: x from
        // 77.6 to 122.4.
        let mut b = skia_rs_path::PathBuilder::new();
        b.move_to(0.0, 0.0).quad_to(100.0, 4.0, 200.0, 0.0);
        let extents = path_band_intercepts(&b.build(), 1.9, 5.0);
        let [(left, right)] = extents[..] else {
            panic!("one extent: {extents:?}");
        };
        // Regression: at the former flatness of 0.25 px the arch was four
        // chords, and the extent came out as 90..110, 12 px short on
        // either side.
        assert!((left - 77.6).abs() < 3.0, "{left}");
        assert!((right - 122.4).abs() < 3.0, "{right}");
    }

    #[test]
    fn band_intercepts_keep_disjoint_intervals_separate() {
        let mut b = skia_rs_path::PathBuilder::new();
        b.move_to(0.0, 0.0).line_to(1.0, 10.0);
        b.move_to(5.0, 0.0).line_to(6.0, 10.0);
        let path = b.build();

        // Within one outline the two edges bound one extent (the filled
        // interior between them belongs to the glyph, as in Skia's
        // `SkGlyph::ensureIntercepts`); the intervals of different glyphs
        // that do not overlap stay separate.
        assert_eq!(path_band_intercepts(&path, 0.0, 10.0), vec![(0.0, 6.0)]);
        assert_eq!(
            merge_intervals(vec![(5.0, 6.0), (0.0, 1.0)], 0.0),
            vec![0.0, 1.0, 5.0, 6.0]
        );
    }

    #[test]
    fn test_font_default() {
        let font = Font::default();
        assert_eq!(font.size(), 12.0);
        assert_eq!(font.scale_x(), 1.0);
    }

    #[test]
    fn test_font_from_size() {
        let font = Font::from_size(24.0);
        assert_eq!(font.size(), 24.0);
    }

    #[test]
    fn test_font_measure_text() {
        let font = Font::from_size(20.0);
        let width = font.measure_text("Hello");
        assert!(width > 0.0);
    }

    #[test]
    fn test_font_metrics() {
        let font = Font::from_size(16.0);
        let metrics = font.metrics();
        assert!(metrics.ascent < 0.0); // Above baseline
        assert!(metrics.descent > 0.0); // Below baseline
    }

    // =========================================================================
    // COLR v1 paint data (P7F)
    // =========================================================================

    #[test]
    fn gradient_stop_roundtrips_offset_through_bits() {
        let stop = GradientStop::new(0.42, 0xFF_80_40_20);
        // The offset must round-trip losslessly — we store as bit pattern.
        assert_eq!(stop.offset_f32(), 0.42);
        assert_eq!(stop.color, 0xFF_80_40_20);
    }

    #[test]
    fn glyph_paint_representative_color_for_solid() {
        let paint = GlyphPaint::Solid(0xFF_12_34_56);
        assert_eq!(paint.representative_color(), 0xFF_12_34_56);
        assert!(!paint.is_gradient());
    }

    #[test]
    fn glyph_paint_representative_color_for_linear_gradient() {
        let paint = GlyphPaint::LinearGradient {
            p0: Point::new(0.0, 0.0),
            p1: Point::new(10.0, 0.0),
            p2: Point::new(0.0, 10.0),
            stops: vec![
                GradientStop::new(0.0, 0xFF_FF_00_00),
                GradientStop::new(1.0, 0xFF_00_FF_00),
            ],
            extend: GradientExtend::Pad,
        };
        // Representative color = first stop color (t=0 sample).
        assert_eq!(paint.representative_color(), 0xFF_FF_00_00);
        assert!(paint.is_gradient());
    }

    #[test]
    fn glyph_paint_representative_color_for_empty_gradient() {
        let paint = GlyphPaint::LinearGradient {
            p0: Point::new(0.0, 0.0),
            p1: Point::new(10.0, 0.0),
            p2: Point::new(0.0, 10.0),
            stops: vec![],
            extend: GradientExtend::Pad,
        };
        // Falls back to opaque black so callers always have a valid
        // color rather than panicking on an empty stop list.
        assert_eq!(paint.representative_color(), 0xFF_00_00_00);
    }

    #[test]
    fn color_glyph_layer_color_and_is_gradient_delegate_to_paint() {
        let layer = ColorGlyphLayer {
            glyph: 42,
            paint: GlyphPaint::Solid(0xFF_AB_CD_EF),
            transform: Matrix::IDENTITY,
            paint_transform: Matrix::IDENTITY,
            clip_glyph: None,
            clip_transform: Matrix::IDENTITY,
            clip_boxes: Vec::new(),
            composite_mode: CompositeMode::SourceOver,
            groups: Vec::new(),
        };
        assert_eq!(layer.color(), 0xFF_AB_CD_EF);
        assert!(!layer.is_gradient());

        let grad_layer = ColorGlyphLayer {
            glyph: 43,
            paint: GlyphPaint::RadialGradient {
                c0: Point::new(0.0, 0.0),
                r0: 0.0,
                c1: Point::new(0.0, 0.0),
                r1: 10.0,
                stops: vec![GradientStop::new(0.0, 0xFF_12_34_56)],
                extend: GradientExtend::Repeat,
            },
            transform: Matrix::translate(5.0, 10.0),
            paint_transform: Matrix::translate(5.0, 10.0),
            clip_glyph: Some(99),
            clip_transform: Matrix::IDENTITY,
            clip_boxes: Vec::new(),
            composite_mode: CompositeMode::Multiply,
            groups: Vec::new(),
        };
        assert_eq!(grad_layer.color(), 0xFF_12_34_56);
        assert!(grad_layer.is_gradient());
        assert_eq!(grad_layer.clip_glyph, Some(99));
        assert_eq!(grad_layer.composite_mode, CompositeMode::Multiply);
    }

    #[test]
    fn gradient_extend_maps_every_ttf_variant() {
        // Every variant of `ttf_parser::colr::GradientExtend` must have a
        // corresponding `GradientExtend` to prevent silent data loss.
        assert_eq!(
            GradientExtend::from(ttf_parser::colr::GradientExtend::Pad),
            GradientExtend::Pad
        );
        assert_eq!(
            GradientExtend::from(ttf_parser::colr::GradientExtend::Repeat),
            GradientExtend::Repeat
        );
        assert_eq!(
            GradientExtend::from(ttf_parser::colr::GradientExtend::Reflect),
            GradientExtend::Reflect
        );
    }

    #[test]
    fn composite_mode_maps_every_ttf_variant() {
        // Spot-check a representative subset; the full 28-variant match
        // is machine-checked by `From::from` exhaustiveness.
        use ttf_parser::colr::CompositeMode as M;
        assert_eq!(CompositeMode::from(M::Clear), CompositeMode::Clear);
        assert_eq!(
            CompositeMode::from(M::SourceOver),
            CompositeMode::SourceOver
        );
        assert_eq!(CompositeMode::from(M::Multiply), CompositeMode::Multiply);
        assert_eq!(
            CompositeMode::from(M::Luminosity),
            CompositeMode::Luminosity
        );
    }

    #[test]
    fn matrix_from_ttf_transform_identity_is_identity() {
        let m = matrix_from_ttf_transform(ttf_parser::Transform::default());
        assert!(m.is_identity(), "{m:?}");
    }

    #[test]
    fn matrix_from_ttf_transform_flips_y_into_screen_space() {
        // ttf_parser Transform for pure scale(1, 1) translate(10, 20)
        // in font y-up space must become translate(10, -20) in screen
        // y-down space.
        let t = ttf_parser::Transform::new(1.0, 0.0, 0.0, 1.0, 10.0, 20.0);
        let m = matrix_from_ttf_transform(t);
        assert_eq!(m.values[Matrix::TRANS_X], 10.0);
        assert_eq!(m.values[Matrix::TRANS_Y], -20.0);
        assert_eq!(m.values[Matrix::SCALE_X], 1.0);
        assert_eq!(m.values[Matrix::SCALE_Y], 1.0);
    }

    #[test]
    fn matrix_from_ttf_transform_negates_skew_y() {
        // A font-space skew of (b=0.5, c=0) becomes a negated b in
        // screen space so the skew is consistent with the outline's
        // y-flip.
        let t = ttf_parser::Transform::new(1.0, 0.5, 0.0, 1.0, 0.0, 0.0);
        let m = matrix_from_ttf_transform(t);
        // Row-major: skew_y = values[3] corresponds to the original
        // b coefficient, which is negated going into screen space.
        assert_eq!(m.values[Matrix::SKEW_Y], -0.5);
    }

    #[test]
    fn matrix_from_ttf_transform_scaled_maps_translation_to_pixel_space() {
        // A COLR v1 PaintTransform/PaintTranslate carries its translation
        // in font design units. On a 1000-upem font rendered at size 16,
        // scale = 16/1000 = 0.016, so a font-unit translation of 200 must
        // emerge as 200 * 16/1000 = 3.2 pixels (y negated for screen
        // space), NOT the raw 200. This pins the ~upem/size mis-scale fix.
        let scale = 16.0 / 1000.0;
        let t = ttf_parser::Transform::new(1.0, 0.0, 0.0, 1.0, 200.0, 200.0);
        let m = matrix_from_ttf_transform_scaled(t, scale, 1.0, 0.0);
        assert_eq!(m.values[Matrix::TRANS_X], 200.0 * scale);
        assert_eq!(m.values[Matrix::TRANS_Y], -200.0 * scale);
        // Scale/skew components are unit-less ratios and stay unscaled.
        assert_eq!(m.values[Matrix::SCALE_X], 1.0);
        assert_eq!(m.values[Matrix::SCALE_Y], 1.0);
    }

    #[test]
    fn matrix_from_ttf_transform_scale_1_matches_unscaled() {
        // COLR v0 (identity transforms) and the scale=1 path must be
        // byte-identical to the historical unscaled behaviour.
        let t = ttf_parser::Transform::new(2.0, 0.5, -0.5, 2.0, 30.0, 40.0);
        assert_eq!(
            matrix_from_ttf_transform_scaled(t, 1.0, 1.0, 0.0).values,
            matrix_from_ttf_transform(t).values,
        );
    }

    #[test]
    fn scale_colr_point_maps_gradient_endpoint_to_pixel_space() {
        // A gradient endpoint at font-unit x=900 on a 1000-upem font at
        // size 16 must come out at 900 * 16/1000 = 14.4 px, with y
        // negated and scaled the same way — not the raw font-unit value.
        let scale = 16.0 / 1000.0;
        let p = scale_colr_point(900.0, 250.0, scale, 1.0, 0.0);
        assert_eq!(p.x, 900.0 * scale);
        assert_eq!(p.y, -250.0 * scale);
    }

    #[test]
    fn scale_colr_point_folds_in_scale_x_and_skew_x() {
        // A COLR gradient endpoint must land in the SAME sheared/condensed
        // space as the glyph outline: GlyphOutlineBuilder::map computes
        // px = x*scale, py = -y*scale, then (scale_x*px + skew_x*py, py).
        // With scale_x = 0.5 (condensed) and skew_x = 0.25 (oblique), a
        // point that ignored scale_x/skew_x would slide off the outline.
        let scale = 16.0 / 1000.0;
        let (scale_x, skew_x) = (0.5, 0.25);
        let p = scale_colr_point(900.0, 250.0, scale, scale_x, skew_x);
        let px = 900.0 * scale;
        let py = -250.0 * scale;
        assert_eq!(p.x, scale_x.mul_add(px, skew_x * py));
        assert_eq!(p.y, py);
        // Sanity: this must differ from the naive (unsheared) mapping,
        // otherwise the regression wouldn't be exercised.
        assert_ne!(p.x, px);
    }

    #[test]
    fn matrix_from_ttf_transform_scaled_folds_in_scale_x_and_skew_x() {
        // The COLR transform's translation must be mapped through the same
        // text matrix as scale_colr_point/GlyphOutlineBuilder::map: for a
        // pure-translation transform (e, f), the emitted pixel-space
        // translation must equal `scale_colr_point`'s mapping of (e, f)
        // as a vector (px = e*scale, py = -f*scale, then
        // (scale_x*px + skew_x*py, py)) — i.e. gradient geometry and COLR
        // transforms share the outline's full text-matrix space.
        let scale = 16.0 / 1000.0;
        let (scale_x, skew_x) = (0.5, 0.25);
        let t = ttf_parser::Transform::new(1.0, 0.0, 0.0, 1.0, 200.0, 300.0);
        let m = matrix_from_ttf_transform_scaled(t, scale, scale_x, skew_x);

        let px = 200.0 * scale;
        let py = -300.0 * scale;
        let expected_x = scale_x.mul_add(px, skew_x * py);
        let expected_y = py;
        assert!((m.values[Matrix::TRANS_X] - expected_x).abs() < 1e-5);
        assert!((m.values[Matrix::TRANS_Y] - expected_y).abs() < 1e-5);
    }

    // =========================================================================
    // COLR walker: v0 vs v1 drive order
    // =========================================================================

    fn new_walker() -> ColorLayerWalker {
        new_walker_scaled(1.0)
    }

    fn new_walker_scaled(scale: Scalar) -> ColorLayerWalker {
        ColorLayerWalker {
            layers: Vec::new(),
            current_glyph: None,
            palette: 0,
            foreground: ttf_parser::RgbaColor::new(0, 0, 0, 255),
            scale,
            scale_x: 1.0,
            skew_x: 0.0,
            transform_stack: vec![Matrix::IDENTITY],
            clip_stack: Vec::new(),
            layer_stack: Vec::new(),
            next_group_id: 0,
            layer_starts: Vec::new(),
        }
    }

    fn solid() -> ttf_parser::colr::Paint<'static> {
        ttf_parser::colr::Paint::Solid(ttf_parser::RgbaColor::new(255, 0, 0, 255))
    }

    #[test]
    fn colr_v0_pairs_outline_with_paint() {
        use ttf_parser::colr::Painter;
        let mut w = new_walker();
        // COLR v0: outline_glyph directly followed by paint.
        w.outline_glyph(ttf_parser::GlyphId(7));
        w.paint(solid());
        assert_eq!(w.layers.len(), 1, "v0 must emit one layer");
        assert_eq!(w.layers[0].glyph, 7);
        assert_eq!(w.layers[0].clip_glyph, None);
        assert_eq!(w.layers[0].clip_boxes, []);
    }

    #[test]
    fn colr_v1_transform_under_a_paint_glyph_moves_only_the_paint() {
        use ttf_parser::colr::Painter;
        // PaintGlyph(5, PaintTransform(T, Solid)): ttf-parser pushes the
        // outline as a clip before it walks the child's transform, so the
        // outline is under the outer (identity) transform and only the
        // paint is under T.
        let mut w = new_walker();
        let t = ttf_parser::Transform::new(2.0, 0.0, 0.0, 2.0, 10.0, 0.0);
        w.outline_glyph(ttf_parser::GlyphId(5));
        w.push_clip();
        w.push_transform(t);
        w.paint(solid());
        w.pop_transform();
        w.pop_clip();
        assert_eq!(w.layers.len(), 1);
        let layer = &w.layers[0];
        assert_eq!(layer.glyph, 5);
        assert_eq!(layer.transform, Matrix::IDENTITY, "outline transform");
        assert_eq!(layer.paint_transform, matrix_from_ttf_transform(t));
    }

    #[test]
    fn colr_v1_each_glyph_clip_keeps_the_transform_it_was_pushed_under() {
        use ttf_parser::colr::Painter;
        // PaintGlyph(7, PaintTransform(T, PaintGlyph(5, PaintTransform(U,
        // Solid)))): clip 7 under identity, outline 5 under T, paint under
        // T·U.
        let mut w = new_walker();
        let t = ttf_parser::Transform::new(1.0, 0.0, 0.0, 1.0, 10.0, 20.0);
        let u = ttf_parser::Transform::new(3.0, 0.0, 0.0, 3.0, 0.0, 0.0);
        w.outline_glyph(ttf_parser::GlyphId(7));
        w.push_clip();
        w.push_transform(t);
        w.outline_glyph(ttf_parser::GlyphId(5));
        w.push_clip();
        w.push_transform(u);
        w.paint(solid());
        assert_eq!(w.layers.len(), 1);
        let layer = &w.layers[0];
        assert_eq!((layer.glyph, layer.clip_glyph), (5, Some(7)));
        assert_eq!(layer.transform, matrix_from_ttf_transform(t));
        assert_eq!(layer.clip_transform, Matrix::IDENTITY);
        assert_eq!(
            layer.paint_transform,
            matrix_from_ttf_transform(t).concat(&matrix_from_ttf_transform(u))
        );
    }

    #[test]
    fn colr_v0_layers_share_one_transform() {
        use ttf_parser::colr::Painter;
        let mut w = new_walker();
        let t = ttf_parser::Transform::new(1.0, 0.0, 0.0, 1.0, 4.0, 0.0);
        w.push_transform(t);
        w.outline_glyph(ttf_parser::GlyphId(7));
        w.paint(solid());
        let layer = &w.layers[0];
        let m = matrix_from_ttf_transform(t);
        assert_eq!((layer.transform, layer.paint_transform), (m, m));
        assert_eq!(
            (layer.clip_glyph, layer.clip_transform),
            (None, Matrix::IDENTITY)
        );
    }

    #[test]
    fn colr_v1_emits_layer_from_clip_stack() {
        use ttf_parser::colr::Painter;
        // COLR v1 PaintGlyph drives: outline_glyph -> push_clip (consumes
        // the outline) -> child paint -> pop_clip. The critical
        // regression: `paint` must NOT early-return just because
        // `current_glyph` was consumed; the fill shape is the top clip
        // glyph. Before the fix this produced ZERO layers.
        let mut w = new_walker();
        w.outline_glyph(ttf_parser::GlyphId(5));
        w.push_clip();
        assert!(w.current_glyph.is_none(), "push_clip consumes the outline");
        w.paint(solid());
        w.pop_clip();

        assert_eq!(w.layers.len(), 1, "v1 layer must not be dropped");
        assert_eq!(w.layers[0].glyph, 5, "fill shape is the clip glyph");
        assert_eq!(w.layers[0].clip_glyph, None);
    }

    #[test]
    fn colr_v1_nested_clips_record_inner_fill_and_outer_clip() {
        use ttf_parser::colr::Painter;
        // Nested PaintGlyph: fill = innermost glyph, clipped by the outer.
        let mut w = new_walker();
        w.outline_glyph(ttf_parser::GlyphId(1));
        w.push_clip();
        w.outline_glyph(ttf_parser::GlyphId(2));
        w.push_clip();
        w.paint(solid());
        w.pop_clip();
        w.pop_clip();

        assert_eq!(w.layers.len(), 1);
        assert_eq!(w.layers[0].glyph, 2, "innermost glyph is the fill");
        assert_eq!(
            w.layers[0].clip_glyph,
            Some(1),
            "outer glyph still clips the fill"
        );
    }

    #[test]
    fn colr_clip_box_is_distinct_not_sentinel_glyph_zero() {
        use ttf_parser::colr::Painter;
        // A ClipBox must be represented distinctly — never as a sentinel
        // gid 0 glyph clip (which, now that .notdef has a real outline,
        // would wrongly clip layers to the tofu box).
        let mut w = new_walker();
        w.outline_glyph(ttf_parser::GlyphId(3));
        w.push_clip();
        w.push_clip_box(ttf_parser::RectF {
            x_min: 10.0,
            y_min: 20.0,
            x_max: 30.0,
            y_max: 40.0,
        });
        w.paint(solid());
        w.pop_clip();
        w.pop_clip();

        assert_eq!(w.layers.len(), 1);
        // Fill shape is the real glyph clip (3), NOT gid 0.
        assert_eq!(w.layers[0].glyph, 3);
        assert_ne!(w.layers[0].glyph, 0);
        assert_eq!(
            w.layers[0].clip_glyph, None,
            "box clip must not appear as a glyph clip"
        );
        // The box is exposed, y-flipped into screen space.
        let [clip_box] = w.layers[0].clip_boxes[..] else {
            panic!("one clip box exposed: {:?}", w.layers[0].clip_boxes);
        };
        assert_eq!(clip_box.transform, Matrix::IDENTITY);
        let b = clip_box.rect;
        assert_eq!(b.left, 10.0);
        assert_eq!(b.right, 30.0);
        assert_eq!(b.top, -40.0); // -y_max
        assert_eq!(b.bottom, -20.0); // -y_min
    }

    #[test]
    fn colr_clip_boxes_keep_their_transform_and_outer_boxes_still_clip() {
        use ttf_parser::colr::Painter;
        // Base glyph box A, then PaintTransform(translate 500) →
        // PaintColrGlyph(X) with box B: B lives in the translated space
        // (as Skia clips under the current matrix), and A still clips.
        let mut w = new_walker();
        let a = ttf_parser::RectF {
            x_min: 0.0,
            y_min: 0.0,
            x_max: 1000.0,
            y_max: 1000.0,
        };
        let b = ttf_parser::RectF {
            x_min: 0.0,
            y_min: 0.0,
            x_max: 100.0,
            y_max: 100.0,
        };
        w.push_clip_box(a);
        w.push_transform(ttf_parser::Transform::new_translate(500.0, 0.0));
        w.push_clip_box(b);
        w.outline_glyph(ttf_parser::GlyphId(3));
        w.push_clip();
        w.paint(solid());
        w.pop_clip();
        w.pop_clip();
        w.pop_transform();
        w.pop_clip();

        let boxes = &w.layers[0].clip_boxes;
        assert_eq!(boxes.len(), 2, "both boxes clip: {boxes:?}");
        assert_eq!(
            boxes[0].rect,
            skia_rs_core::Rect::new(0.0, -1000.0, 1000.0, 0.0)
        );
        assert_eq!(boxes[0].transform, Matrix::IDENTITY);
        assert_eq!(
            boxes[1].rect,
            skia_rs_core::Rect::new(0.0, -100.0, 100.0, 0.0)
        );
        assert_eq!(boxes[1].transform, Matrix::translate(500.0, 0.0));
        assert_eq!(boxes[1].transform, w.layers[0].transform);
    }

    #[test]
    fn colr_empty_erasing_composite_groups_are_recorded() {
        use ttf_parser::colr::CompositeMode as Mode;
        use ttf_parser::colr::Painter;
        // PaintComposite{backdrop: glyph 1, SourceIn, source: an empty
        // PaintColrLayers}: the source group emits no layer, but it erases
        // the backdrop, so a transparent marker layer records it.
        let mut w = new_walker();
        w.push_layer(Mode::SourceOver);
        w.outline_glyph(ttf_parser::GlyphId(1));
        w.push_clip();
        w.paint(solid());
        w.pop_clip();
        w.push_layer(Mode::SourceIn);
        w.pop_layer();
        w.pop_layer();
        assert_eq!(w.layers.len(), 2);
        let marker = &w.layers[1];
        assert!(marker.paint.is_transparent());
        assert_eq!(marker.composite_mode, CompositeMode::SourceIn);
        assert_eq!(marker.groups.len(), 2);
        assert_eq!(marker.groups[0], w.layers[0].groups[0]);
        assert_eq!(marker.groups[1].mode, CompositeMode::SourceIn);

        // An empty source that leaves the backdrop as it is (Xor, DestOut,
        // Multiply, ...) needs no marker; nor does a group with layers.
        for mode in [Mode::Xor, Mode::DestinationOut, Mode::Multiply] {
            let mut w = new_walker();
            w.push_layer(Mode::SourceOver);
            w.outline_glyph(ttf_parser::GlyphId(1));
            w.push_clip();
            w.paint(solid());
            w.pop_clip();
            w.push_layer(mode);
            w.pop_layer();
            w.pop_layer();
            assert_eq!(w.layers.len(), 1, "{mode:?}");
        }
        let mut w = new_walker();
        w.push_layer(Mode::Clear);
        w.outline_glyph(ttf_parser::GlyphId(1));
        w.push_clip();
        w.paint(solid());
        w.pop_clip();
        w.pop_layer();
        assert_eq!(w.layers.len(), 1);
        assert!(!w.layers[0].paint.is_transparent());
    }

    #[test]
    fn colr_paint_composite_layers_record_their_groups() {
        use ttf_parser::colr::Painter;
        // PaintComposite as ttf-parser drives it: backdrop in a SourceOver
        // group, source in a nested group with the composite mode.
        let mut w = new_walker();
        w.push_layer(ttf_parser::colr::CompositeMode::SourceOver);
        w.outline_glyph(ttf_parser::GlyphId(1));
        w.push_clip();
        w.paint(solid());
        w.pop_clip();
        w.push_layer(ttf_parser::colr::CompositeMode::SourceIn);
        w.outline_glyph(ttf_parser::GlyphId(2));
        w.push_clip();
        w.paint(solid());
        w.pop_clip();
        w.pop_layer();
        w.pop_layer();
        // A second composite after it gets groups of its own.
        w.push_layer(ttf_parser::colr::CompositeMode::SourceOver);
        w.outline_glyph(ttf_parser::GlyphId(3));
        w.push_clip();
        w.paint(solid());
        w.pop_clip();
        w.pop_layer();
        // And a layer outside any composite.
        w.outline_glyph(ttf_parser::GlyphId(4));
        w.push_clip();
        w.paint(solid());
        w.pop_clip();

        let groups: Vec<Vec<(u32, CompositeMode)>> = w
            .layers
            .iter()
            .map(|l| l.groups.iter().map(|g| (g.id, g.mode)).collect())
            .collect();
        assert_eq!(
            groups,
            vec![
                vec![(0, CompositeMode::SourceOver)],
                vec![(0, CompositeMode::SourceOver), (1, CompositeMode::SourceIn)],
                vec![(2, CompositeMode::SourceOver)],
                vec![],
            ]
        );
        assert_eq!(w.layers[1].composite_mode, CompositeMode::SourceIn);
        assert_eq!(w.layers[3].composite_mode, CompositeMode::SourceOver);
    }

    // =========================================================================
    // Glyph bombs
    // =========================================================================

    fn bomb_font(size: Scalar) -> Font {
        let tf = Typeface::from_data(crate::test_fonts::bomb_font()).expect("synthetic font");
        Font::new(Arc::new(tf), size)
    }

    #[test]
    fn composite_glyph_bomb_is_rejected_and_ordinary_composite_renders() {
        use crate::test_fonts::{BOMB, COMPOSITE, TRIANGLE};
        let started = std::time::Instant::now();
        let font = bomb_font(1000.0);
        let tf = font.typeface_ref();

        // An ordinary two-component composite still renders: two
        // triangles, the second shifted right by 50 units.
        assert!(tf.is_glyph_outline_bounded(COMPOSITE));
        let expected = skia_rs_core::Rect::new(0.0, -100.0, 150.0, 0.0);
        assert_eq!(font.glyph_bounds(COMPOSITE), expected);
        let path = font.glyph_path(COMPOSITE).expect("composite outline");
        assert_eq!(path.bounds(), expected);
        assert_eq!(
            font.glyph_bounds(TRIANGLE),
            skia_rs_core::Rect::new(0.0, -100.0, 100.0, 0.0)
        );

        // The bomb (16^31 leaf outlines) is refused by every accessor
        // instead of being expanded.
        assert!(!tf.is_glyph_outline_bounded(BOMB));
        assert!(tf.has_unbounded_glyph_outlines());
        assert!(font.glyph_path(BOMB).is_none());
        assert_eq!(font.glyph_bounds(BOMB), skia_rs_core::Rect::EMPTY);
        let origin = [Point::new(0.0, 0.0)];
        assert_eq!(
            font.glyph_intercepts(&[BOMB], &origin, -200.0, 50.0),
            Vec::<Scalar>::new()
        );
        assert_eq!(
            font.glyph_intercepts(&[COMPOSITE], &origin, -200.0, 50.0),
            vec![0.0, 150.0]
        );
        // The shaper never sees a font carrying a bomb.
        assert!(
            crate::Shaper::new()
                .shape(
                    "A",
                    &font,
                    crate::TextDirection::Ltr,
                    crate::Script::LATIN,
                    None
                )
                .is_none()
        );
        assert!(
            started.elapsed() < crate::test_fonts::time_bound(20),
            "bomb must be rejected without being expanded"
        );
    }

    #[test]
    fn colr_paint_bomb_is_rejected_and_ordinary_colr_glyph_renders() {
        use crate::test_fonts::{BOMB, COMPOSITE, TRIANGLE};
        let started = std::time::Instant::now();
        let font = bomb_font(1000.0);
        let tf = font.typeface_ref();

        assert!(tf.is_color_glyph_bounded(COMPOSITE));
        let layers = font
            .glyph_color_layers(COMPOSITE, 0, 0xFF_00_00_00)
            .expect("ordinary COLR v1 glyph");
        assert_eq!(layers.len(), 2);
        for layer in &layers {
            assert_eq!(layer.glyph, TRIANGLE);
            assert_eq!(layer.paint, GlyphPaint::Solid(0xFF_11_22_33));
            assert_eq!(layer.clip_glyph, None);
        }

        // 255^10 paints: refused before the parser walks the graph.
        assert!(font.glyph_is_color(BOMB));
        assert!(!tf.is_color_glyph_bounded(BOMB));
        assert!(font.glyph_color_layers(BOMB, 0, 0xFF_00_00_00).is_none());
        assert!(
            started.elapsed() < crate::test_fonts::time_bound(20),
            "bomb must be rejected without being expanded"
        );
    }

    #[test]
    fn cff_subroutine_bomb_is_rejected_and_subroutinised_glyphs_render() {
        use crate::test_fonts::{
            CFF_BOMB, CFF_SEAC, CFF_SUBROUTINISED, CFF_TRIANGLE, cff1_font, cff2_font,
        };
        let started = std::time::Instant::now();
        let triangle = skia_rs_core::Rect::new(0.0, -100.0, 100.0, 0.0);
        let two_triangles = skia_rs_core::Rect::new(0.0, -100.0, 150.0, 0.0);
        let origin = [Point::new(0.0, 0.0)];

        for (name, data, has_seac) in [("CFF", cff1_font(), true), ("CFF2", cff2_font(), false)] {
            let tf = Typeface::from_data(data).unwrap_or_else(|| panic!("{name} font parses"));
            let font = Font::new(Arc::new(tf), 1000.0);
            let tf = font.typeface_ref();

            // Ordinary glyphs, including one drawn entirely through a
            // local and a global subroutine, still render.
            assert_eq!(font.glyph_bounds(CFF_TRIANGLE), triangle, "{name}");
            assert!(tf.is_glyph_outline_bounded(CFF_SUBROUTINISED), "{name}");
            assert_eq!(
                font.glyph_bounds(CFF_SUBROUTINISED),
                two_triangles,
                "{name}"
            );
            let path = font.glyph_path(CFF_SUBROUTINISED).expect("outline");
            assert_eq!(path.bounds(), two_triangles, "{name}");
            if has_seac {
                assert_eq!(font.glyph_bounds(CFF_SEAC), two_triangles, "{name} seac");
            }

            // The bomb (16^10 subroutine calls, no drawing operators) is
            // refused by every accessor instead of being interpreted.
            assert!(!tf.is_glyph_outline_bounded(CFF_BOMB), "{name}");
            assert!(tf.has_unbounded_glyph_outlines(), "{name}");
            assert!(font.glyph_path(CFF_BOMB).is_none(), "{name}");
            assert_eq!(font.glyph_bounds(CFF_BOMB), skia_rs_core::Rect::EMPTY);
            assert_eq!(
                font.glyph_intercepts(&[CFF_BOMB], &origin, -200.0, 50.0),
                Vec::<Scalar>::new(),
                "{name}"
            );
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
                "{name}: the shaper never sees a font carrying a bomb"
            );
        }
        assert!(
            started.elapsed() < crate::test_fonts::time_bound(20),
            "bomb must be rejected without being interpreted"
        );
    }

    #[test]
    fn outline_builder_and_layer_walker_have_hard_caps() {
        use ttf_parser::OutlineBuilder;
        use ttf_parser::colr::Painter;

        let mut b = GlyphOutlineBuilder {
            builder: skia_rs_path::PathBuilder::new(),
            scale: 1.0,
            scale_x: 1.0,
            skew_x: 0.0,
            ops: 0,
        };
        b.move_to(0.0, 0.0);
        for _ in 0..MAX_OUTLINE_OPS + 10 {
            b.line_to(1.0, 1.0);
        }
        assert_eq!(b.ops, MAX_OUTLINE_OPS + 11);
        // One move + (cap - 1) lines were admitted; the rest dropped.
        assert_eq!(
            b.builder.build().verb_count(),
            usize::try_from(MAX_OUTLINE_OPS).unwrap()
        );

        let mut w = new_walker();
        for _ in 0..MAX_COLOR_GLYPH_LAYERS + 5 {
            w.outline_glyph(ttf_parser::GlyphId(7));
            w.paint(solid());
        }
        assert_eq!(w.layers.len(), MAX_COLOR_GLYPH_LAYERS);
    }

    // =========================================================================
    // Size sanitising and bounded curve flattening
    // =========================================================================

    #[test]
    fn font_size_is_sanitised_to_a_finite_non_negative_value() {
        for bad in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, -4.0] {
            assert_eq!(Font::from_size(bad).size(), 0.0, "new({bad})");
            let mut f = Font::from_size(12.0);
            f.set_size(bad);
            assert_eq!(f.size(), 0.0, "set_size({bad})");
        }
        let mut f = Font::from_size(12.0);
        f.set_scale_x(f32::NAN).set_skew_x(f32::INFINITY);
        assert_eq!(f.scale_x(), 1.0);
        assert_eq!(f.skew_x(), 0.0);
        // A zero-size font measures to exactly zero, never NaN.
        assert_eq!(Font::from_size(f32::NAN).measure_text("abc"), 0.0);
        assert_eq!(Font::from_size(0.0).metrics().line_height(), 0.0);
    }

    #[test]
    fn flatten_terminates_on_non_finite_and_huge_curves() {
        // Regression: the flatness test is never true for NaN/inf control
        // points, so the uncapped recursion overflowed the stack.
        let nan = Point::new(f32::NAN, f32::NAN);
        let inf = Point::new(f32::INFINITY, 0.0);
        let o = Point::new(0.0, 0.0);
        let mut out = Vec::new();
        flatten_quad(o, nan, Point::new(1.0, 1.0), 0.25, 0, &mut out);
        flatten_quad(o, inf, Point::new(1.0, 1.0), 0.25, 0, &mut out);
        flatten_cubic(o, nan, inf, Point::new(1.0, 1.0), 0.25, 0, &mut out);
        assert!(out.is_empty(), "non-finite curves emit no chords");

        // A finite but astronomically large curve is bounded by the depth
        // cap instead of generating billions of chords.
        let big = 1.0e30_f32;
        flatten_quad(
            o,
            Point::new(big, big),
            Point::new(big, 0.0),
            0.25,
            0,
            &mut out,
        );
        assert_eq!(out.len(), 1 << MAX_FLATTEN_DEPTH);
        out.clear();
        flatten_cubic(
            o,
            Point::new(big, big),
            Point::new(-big, big),
            Point::new(big, 0.0),
            0.25,
            0,
            &mut out,
        );
        assert_eq!(out.len(), 1 << MAX_FLATTEN_DEPTH);
    }

    #[test]
    fn path_band_intercepts_ignores_non_finite_geometry() {
        let mut b = skia_rs_path::PathBuilder::new();
        b.move_to(0.0, 0.0)
            .quad_to(f32::NAN, 1.0, 2.0, 2.0)
            .line_to(f32::INFINITY, 1.0)
            .close();
        let path = b.build();
        // Must terminate; the only finite segments are irrelevant here.
        let xs = path_band_intercepts(&path, -1.0, 3.0);
        assert!(xs.iter().all(|(lo, hi)| lo.is_finite() && hi.is_finite()));
        assert_eq!(path_band_intercepts(&path, f32::NAN, 3.0).len(), 0);
        assert_eq!(path_band_intercepts(&path, 0.0, f32::INFINITY).len(), 0);
    }

    // =========================================================================
    // Band intercept pairing
    // =========================================================================

    #[test]
    fn path_band_intercepts_keeps_horizontal_bar_as_one_interval() {
        // Regression: a 10-wide bar entirely inside the band used to come
        // back as two zero-width intervals [0,0] and [10,10] because the
        // (lo, hi) pairs were sorted as a flat list.
        let mut b = skia_rs_path::PathBuilder::new();
        b.move_to(0.0, 0.0)
            .line_to(10.0, 0.0)
            .line_to(10.0, 5.0)
            .line_to(0.0, 5.0)
            .close();
        let xs = path_band_intercepts(&b.build(), -1.0, 6.0);
        assert_eq!(xs, vec![(0.0, 10.0)]);
    }

    #[test]
    fn path_band_intercepts_covers_the_interior_of_a_stem() {
        // Regression: a band crossing the middle of a vertical stem only
        // touches its two side edges, which used to be reported as two
        // zero-width intervals [0,0] and [2,2] — i.e. no gap at all for
        // the descender of a 'p' or 'q'. The stem's full width is needed.
        let stem = |b: &mut skia_rs_path::PathBuilder, x: f32| {
            b.move_to(x, 0.0)
                .line_to(x + 2.0, 0.0)
                .line_to(x + 2.0, 20.0)
                .line_to(x, 20.0)
                .close();
        };
        let mut b = skia_rs_path::PathBuilder::new();
        stem(&mut b, 0.0);
        assert_eq!(
            path_band_intercepts(&b.build(), 8.0, 12.0),
            vec![(0.0, 2.0)]
        );

        // Two stems in one glyph: one interval spanning both, matching
        // Skia's single [min, max] interval per glyph.
        let mut b = skia_rs_path::PathBuilder::new();
        stem(&mut b, 0.0);
        stem(&mut b, 12.0);
        let path = b.build();
        assert_eq!(path_band_intercepts(&path, 8.0, 12.0), vec![(0.0, 14.0)]);
        // Outline entirely outside the band: nothing.
        assert_eq!(path_band_intercepts(&path, 30.0, 40.0).len(), 0);
    }

    #[test]
    fn path_band_intercepts_clips_slanted_edges_to_the_band() {
        // A right triangle (0,0)-(10,10)-(0,10): inside the band y∈[5,10]
        // the hypotenuse runs from x=5 to x=10, the vertical edge sits at
        // x=0, so the extent is [0, 10]; inside y∈[0,2] it is [0, 2].
        let mut b = skia_rs_path::PathBuilder::new();
        b.move_to(0.0, 0.0)
            .line_to(10.0, 10.0)
            .line_to(0.0, 10.0)
            .close();
        let path = b.build();
        assert_eq!(path_band_intercepts(&path, 5.0, 10.0), vec![(0.0, 10.0)]);
        assert_eq!(path_band_intercepts(&path, 0.0, 2.0), vec![(0.0, 2.0)]);
    }

    #[test]
    fn merge_intervals_merges_nested_and_overlapping_pairs() {
        // Nested: [3,4] inside [0,10] must not split the outer interval.
        assert_eq!(
            merge_intervals(vec![(3.0, 4.0), (0.0, 10.0)], 0.0),
            vec![0.0, 10.0]
        );
        // Overlapping neighbours merge; a disjoint one stays separate.
        assert_eq!(
            merge_intervals(vec![(18.0, 25.0), (10.0, 20.0), (40.0, 41.0)], 0.0),
            vec![10.0, 25.0, 40.0, 41.0]
        );
        // Non-finite intervals are dropped.
        assert_eq!(
            merge_intervals(vec![(f32::NAN, 1.0), (2.0, 3.0)], 0.0),
            vec![2.0, 3.0]
        );
    }

    // =========================================================================
    // COLR sweep gradient conversion
    // =========================================================================

    #[test]
    fn sweep_angle_degrees_scales_by_180_without_negation() {
        // Exercises the conversion `convert_paint` applies to both sweep
        // angles: raw F2Dot14 0.5 → 90°, 1.0 → 180°, sign preserved.
        assert_eq!(sweep_angle_degrees(0.5), 90.0);
        assert_eq!(sweep_angle_degrees(1.0), 180.0);
        assert_eq!(sweep_angle_degrees(-0.25), -45.0);
        // The sweep centre goes through the shared y-flip + scale mapping:
        // font (500, 250) at 16/1000 → (8, -4).
        let p = scale_colr_point(500.0, 250.0, 16.0 / 1000.0, 1.0, 0.0);
        assert_eq!(p, Point::new(8.0, -4.0));
    }

    #[test]
    fn walker_emits_nothing_without_a_fill_shape() {
        use ttf_parser::colr::Painter;
        // `paint` with neither a pending outline nor a glyph clip has no
        // fill shape and must emit nothing (rather than a gid-0 layer).
        let mut w = new_walker();
        w.paint(solid());
        assert_eq!(w.layers.len(), 0);
        // A box clip alone is still not a fill shape.
        w.push_clip_box(ttf_parser::RectF {
            x_min: 0.0,
            y_min: 0.0,
            x_max: 1.0,
            y_max: 1.0,
        });
        w.paint(solid());
        w.pop_clip();
        assert_eq!(w.layers.len(), 0);
    }

    // =========================================================================
    // Underline position (SkFontHost_FreeType / Fontations convention)
    // =========================================================================

    #[test]
    fn underline_position_is_post_position_negated() {
        // post.underline_position = -100 (below baseline, y-up), thickness
        // = 40, upem-scale = 1.0. FreeType stores
        // face->underline_position = post.pos - thickness/2 and Skia then
        // adds thickness/2 back, so Skia's net position is -post.pos = 100
        // (screen y-down, positive = below baseline).
        let (pos, thick) = underline_metrics_from_post(-100, Some(40), 1.0, 16.0);
        assert_eq!(pos, 100.0, "position must be -post.underlinePosition");
        assert_eq!(thick, 40.0);
    }

    // =========================================================================
    // Bitmap glyph placement (sbix / CBDT bottom-origin offsets)
    // =========================================================================

    /// One-strike `sbix` table for a 3-glyph font: glyph 1 is an 8x10 PNG
    /// whose bottom-left corner sits at (`x`, `y`) in y-up strike pixels.
    fn sbix_table(ppem: u16, x: i16, y: i16) -> Vec<u8> {
        let mut png = vec![0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A];
        png.extend_from_slice(&13u32.to_be_bytes());
        png.extend_from_slice(b"IHDR");
        png.extend_from_slice(&8u32.to_be_bytes()); // width
        png.extend_from_slice(&10u32.to_be_bytes()); // height
        let mut glyph = Vec::new();
        glyph.extend_from_slice(&x.to_be_bytes());
        glyph.extend_from_slice(&y.to_be_bytes());
        glyph.extend_from_slice(b"png ");
        glyph.extend_from_slice(&png);

        let mut sbix = Vec::new();
        sbix.extend_from_slice(&1u16.to_be_bytes()); // version
        sbix.extend_from_slice(&0u16.to_be_bytes()); // flags
        sbix.extend_from_slice(&1u32.to_be_bytes()); // numStrikes
        sbix.extend_from_slice(&12u32.to_be_bytes()); // strike offset
        // Strike: ppem, ppi, then numGlyphs + 1 glyph data offsets.
        sbix.extend_from_slice(&ppem.to_be_bytes());
        sbix.extend_from_slice(&72u16.to_be_bytes());
        let data_start = 4 + 4 * 4u32;
        let glyph_end = data_start + u32::try_from(glyph.len()).unwrap();
        for offset in [data_start, data_start, glyph_end, glyph_end] {
            sbix.extend_from_slice(&offset.to_be_bytes());
        }
        sbix.extend_from_slice(&glyph);
        sbix
    }

    #[test]
    fn glyph_image_top_is_bitmap_top_not_bottom() {
        use crate::test_fonts::mapped_font;
        // Bottom-left corner 2 px below the baseline: the 10 px tall image
        // spans y-up [-2, 8], so its top is 8 px above the origin.
        let data = mapped_font(3, &[(0x41, 1)], vec![(b"sbix", sbix_table(20, 3, -2))]);
        let typeface = Arc::new(Typeface::from_data(data).expect("font is accepted"));

        let image = Font::new(typeface.clone(), 20.0).glyph_image(1).unwrap();
        assert_eq!((image.width, image.height), (8, 10));
        assert_eq!(image.left, 3.0);
        assert_eq!(image.top, -8.0, "top must be -(y + height)");

        // Drawn at twice the strike size, the offsets scale with it.
        let image = Font::new(typeface, 40.0).glyph_image(1).unwrap();
        assert_eq!(image.left, 6.0);
        assert_eq!(image.top, -16.0);
    }

    #[test]
    fn underline_thickness_falls_back_when_absent() {
        let (_pos, thick) = underline_metrics_from_post(-100, None, 1.0, 20.0);
        assert_eq!(thick, 0.05 * 20.0);
    }

    /// Glyph 1 is the two-bar glyph (`=`), glyph 2 the triangle (`A`);
    /// 1000 units per em.
    fn two_bar_font(size: Scalar) -> Font {
        use crate::test_fonts::{metrics_font, triangle_outline, two_bar_glyph};
        let data = metrics_font(
            &[triangle_outline(), two_bar_glyph(), triangle_outline()],
            &[500, 500, 500],
            &[(u32::from('='), 1), (u32::from('A'), 2)],
        );
        Font::new(Arc::new(Typeface::from_data(data).expect("font")), size)
    }

    #[test]
    fn glyph_intercepts_of_a_real_glyph_are_empty_between_its_contours() {
        // The bars of the glyph are at y = -100..0 and -300..-200 (screen
        // space, size = upem). Regression: a band in the gap fell back to
        // the bounding box and reported its whole width, [10, 110].
        let font = two_bar_font(1000.0);
        let at = [skia_rs_core::Point::new(10.0, 0.0)];
        assert_eq!(
            font.glyph_intercepts(&[1], &at, -160.0, -140.0),
            Vec::<Scalar>::new()
        );
        assert_eq!(
            font.glyph_intercepts(&[1], &at, 20.0, 40.0),
            Vec::<Scalar>::new()
        );
        // A band through the lower bar, the triangle (0,0) (100,0)
        // (0,100): at y = 40 it is 60 wide.
        let hit = font.glyph_intercepts(&[1], &at, -60.0, -40.0);
        assert_eq!(hit.len(), 2);
        assert!(
            (hit[0] - 10.0).abs() < 1e-3 && (hit[1] - 70.0).abs() < 1e-3,
            "{hit:?}"
        );
        // The dataless typeface has no outlines and keeps the box test.
        let dataless = Font::from_size(12.0);
        assert_eq!(
            dataless.glyph_intercepts(&[65], &[skia_rs_core::Point::new(0.0, 0.0)], -1.0, 1.0),
            vec![0.0, 6.0]
        );
    }

    #[test]
    fn glyph_bounds_bound_the_scaled_and_skewed_glyph_path() {
        // The triangle (0,0) (100,0) (0,100) at size = upem with
        // scale_x 2 and skew_x 0.5: (0,0), (200,0), (-50,-100).
        // Regression: the skew was ignored, giving left = 0.
        let mut font = two_bar_font(1000.0);
        let plain = font.glyph_bounds(2);
        assert_eq!(plain, skia_rs_core::Rect::new(0.0, -100.0, 100.0, 0.0));
        font.set_scale_x(2.0).set_skew_x(0.5);
        let expected = skia_rs_core::Rect::new(-50.0, -100.0, 200.0, 0.0);
        assert_eq!(font.glyph_bounds(2), expected);
        assert_eq!(font.glyph_bounds_batch(&[2]), vec![expected]);
        assert_eq!(font.get_bounds("A"), vec![expected]);
        assert_eq!(font.glyph_path(2).expect("path").bounds(), expected);
        // A budget too small to walk the outline still gets a bound: the
        // box of the sheared corners of the font's bounding box.
        let mut budget = GlyphWorkBudget::with_limit(1);
        let coarse = font.glyph_bounds_with_budget(2, &mut budget);
        assert!(
            coarse.is_empty()
                || (coarse.left <= expected.left
                    && coarse.right >= expected.right
                    && coarse.top <= expected.top
                    && coarse.bottom >= expected.bottom),
            "{coarse:?}"
        );
        // A negative horizontal scale still yields left <= right.
        font.set_scale_x(-1.0).set_skew_x(0.0);
        assert_eq!(
            font.glyph_bounds(2),
            skia_rs_core::Rect::new(-100.0, -100.0, 0.0, 0.0)
        );
    }

    #[test]
    fn an_out_of_range_palette_index_selects_the_default_palette() {
        use crate::test_fonts::COMPOSITE;
        let font = bomb_font(1000.0);
        assert_eq!(font.color_palette_count(), Some(1));
        let default = font
            .glyph_color_layers(COMPOSITE, 0, 0xFF_00_00_00)
            .expect("layers");
        assert_eq!(default.len(), 2);
        // Regression: the layers lost their colour and were dropped.
        for palette in [1, 2, 9999, u16::MAX] {
            assert_eq!(
                font.glyph_color_layers(COMPOSITE, palette, 0xFF_00_00_00),
                Some(default.clone()),
                "palette {palette}"
            );
        }
    }

    #[test]
    fn bounds_stay_finite_for_absurd_font_sizes() {
        for size in [f32::MAX, 1e38, f32::NAN, f32::INFINITY, -1.0, 0.0] {
            let font = two_bar_font(size);
            for rect in font.get_bounds("A=A") {
                assert!(rect.is_finite(), "size {size}: {rect:?}");
            }
            assert!(font.glyph_bounds(2).is_finite());
        }
    }

    /// Glyph 1 is the two-bar glyph (`=`) with a zero advance, glyph 2
    /// the triangle (`A`) advancing 500 units; 1000 units per em.
    fn bold_test_font(size: Scalar) -> Font {
        use crate::test_fonts::{metrics_font, triangle_outline, two_bar_glyph};
        let data = metrics_font(
            &[triangle_outline(), two_bar_glyph(), triangle_outline()],
            &[500, 0, 500],
            &[(u32::from('='), 1), (u32::from('A'), 2)],
        );
        Font::new(Arc::new(Typeface::from_data(data).expect("font")), size)
    }

    fn emboldened(font: &Font) -> Font {
        let mut bold = font.clone();
        bold.set_embolden(true);
        bold
    }

    fn contains_rect(outer: skia_rs_core::Rect, inner: skia_rs_core::Rect, slack: Scalar) -> bool {
        outer.left <= inner.left + slack
            && outer.top <= inner.top + slack
            && outer.right >= inner.right - slack
            && outer.bottom >= inner.bottom - slack
    }

    #[test]
    fn embolden_extra_follows_skias_fake_bold_interpolation() {
        // size * k, k from 1/24 at 9 px (and below) to 1/32 at 36 px (and
        // above), linear in between.
        for (size, extra) in [
            (4.0, 4.0 / 24.0),
            (9.0, 0.375),
            (22.5, 22.5 * 7.0 / 192.0),
            (36.0, 1.125),
            (100.0, 3.125),
            (1000.0, 31.25),
            (0.0, 0.0),
        ] {
            let bold = emboldened(&bold_test_font(size));
            assert!(
                (bold.embolden_extra() - extra).abs() < 1e-5,
                "size {size}: {} != {extra}",
                bold.embolden_extra()
            );
        }
        assert_eq!(bold_test_font(20.0).embolden_extra(), 0.0, "flag off");
        let mut dataless = Font::from_size(20.0);
        dataless.set_embolden(true);
        assert_eq!(dataless.embolden_extra(), 0.0, "no outlines to embolden");
        assert_eq!(dataless.glyph_advance(65), 10.0);
    }

    /// A simple `glyf` glyph of the given contours; `true` marks an
    /// on-curve point.
    fn simple_glyph(contours: &[Vec<(i16, i16, bool)>]) -> Vec<u8> {
        let points: Vec<(i16, i16, bool)> = contours.iter().flatten().copied().collect();
        let mut glyph = Vec::new();
        let push = |glyph: &mut Vec<u8>, v: i16| glyph.extend_from_slice(&v.to_be_bytes());
        push(&mut glyph, i16::try_from(contours.len()).expect("contours"));
        let xs = points.iter().map(|p| p.0);
        let ys = points.iter().map(|p| p.1);
        for v in [
            xs.clone().min().unwrap_or(0),
            ys.clone().min().unwrap_or(0),
            xs.max().unwrap_or(0),
            ys.max().unwrap_or(0),
        ] {
            push(&mut glyph, v);
        }
        let mut end = 0usize;
        for contour in contours {
            end += contour.len();
            glyph.extend_from_slice(&u16::try_from(end - 1).expect("points").to_be_bytes());
        }
        glyph.extend_from_slice(&0u16.to_be_bytes()); // instructionLength
        glyph.extend(points.iter().map(|p| u8::from(p.2)));
        for axis in [0, 1] {
            let mut previous = 0i16;
            for p in &points {
                let v = if axis == 0 { p.0 } else { p.1 };
                push(&mut glyph, v - previous);
                previous = v;
            }
        }
        glyph
    }

    fn font_of_glyph(glyph: Vec<u8>, size: Scalar) -> Font {
        use crate::test_fonts::{metrics_font, triangle_outline};
        let data = metrics_font(
            &[triangle_outline(), glyph],
            &[500, 500],
            &[(u32::from('A'), 1)],
        );
        Font::new(Arc::new(Typeface::from_data(data).expect("font")), size)
    }

    #[test]
    fn emboldening_keeps_parts_that_wind_against_the_rest_of_the_glyph_solid() {
        // A large square and, beside it, a small one wound the other way
        // (as the dots of a diaeresis are in some fonts), plus a hole in
        // the large square. Size = upem: the stroke is 31.25 wide.
        let square = |x: i16, y: i16, side: i16, reverse: bool| {
            let mut points = vec![
                (x, y, true),
                (x + side, y, true),
                (x + side, y + side, true),
                (x, y + side, true),
            ];
            if reverse {
                points.reverse();
            }
            points
        };
        for flip in [false, true] {
            let glyph = simple_glyph(&[
                square(0, 0, 400, flip),
                square(100, 100, 200, !flip),
                square(600, 0, 100, !flip),
            ]);
            let plain_font = font_of_glyph(glyph, 1000.0);
            let bold_font = emboldened(&plain_font);
            let plain = plain_font.glyph_path(1).expect("plain");
            let bold = bold_font.glyph_path(1).expect("bold");
            let point = skia_rs_core::Point::new;
            // Regression: the outline was reversed as a whole by the sign
            // of its total area, so the small square's interior wound
            // against the stroke and a ring just inside its edge (here
            // 15.6 px of a 100 px square) cancelled to nothing.
            for ix in 0u8..=140 {
                for iy in 0u8..=90 {
                    let p = point(
                        Scalar::from(ix).mul_add(5.0, 1.5),
                        Scalar::from(iy).mul_add(-5.0, -1.5),
                    );
                    assert!(
                        !plain.contains(p) || bold.contains(p),
                        "{p:?} is in the plain outline but not the bold one (flip {flip})"
                    );
                }
            }
            assert!(
                bold.contains(point(605.0, -50.0)),
                "inside the small square"
            );
            assert!(bold.contains(point(590.0, -50.0)), "its border");
            // The hole stays open where the stroke does not reach.
            assert!(!plain.contains(point(200.0, -200.0)));
            assert!(!bold.contains(point(200.0, -200.0)), "middle of the hole");
            assert!(bold.contains(point(110.0, -200.0)), "the hole's border");
        }
    }

    #[test]
    fn emboldening_keeps_crossing_parts_that_wind_against_each_other_solid() {
        // Two squares that overlap by a quarter of their width and wind
        // in opposite directions (seen in composite Myanmar glyphs). The
        // part they share is empty under the non-zero rule; everything
        // else of both must survive the emboldening.
        let square = |x: i16, reverse: bool| {
            let mut points = vec![
                (x, 0, true),
                (x + 400, 0, true),
                (x + 400, 400, true),
                (x, 400, true),
            ];
            if reverse {
                points.reverse();
            }
            points
        };
        for flip in [false, true] {
            let glyph = simple_glyph(&[square(0, flip), square(300, !flip)]);
            let plain_font = font_of_glyph(glyph, 1000.0);
            let bold_font = emboldened(&plain_font);
            let plain = plain_font.glyph_path(1).expect("plain");
            let bold = bold_font.glyph_path(1).expect("bold");
            let point = skia_rs_core::Point::new;
            assert!(plain.contains(point(100.0, -200.0)));
            assert!(plain.contains(point(600.0, -200.0)));
            assert!(!plain.contains(point(350.0, -200.0)), "the shared part");
            for ix in 0u8..=140 {
                for iy in 0u8..=80 {
                    let p = point(
                        Scalar::from(ix).mul_add(5.0, 1.5),
                        Scalar::from(iy).mul_add(-5.0, -1.5),
                    );
                    assert!(
                        !plain.contains(p) || bold.contains(p),
                        "{p:?} is in the plain outline but not the bold one (flip {flip})"
                    );
                }
            }
        }
    }

    #[test]
    fn an_emboldened_glyph_whose_stroke_is_too_large_is_refused_and_paid_for() {
        // 480 hairpin curves across the whole coordinate range: 483
        // segments, well within every per-glyph budget, but at this size
        // each curve flattens into thousands of chords.
        let half = 16_000i16;
        let step = 2 * half / 480;
        let mut zigzag = Vec::new();
        for i in 0..480i16 {
            zigzag.push((-half, -half + step * i, true));
            zigzag.push((half, -half + step * i + step / 2, false));
        }
        zigzag.push((-half, half, true));
        let plain_font = font_of_glyph(simple_glyph(&[zigzag]), 20_000.0);
        let bold_font = emboldened(&plain_font);
        let plain_verbs = plain_font.glyph_path(1).expect("plain").verb_count();
        assert!(plain_verbs < 500, "{plain_verbs}");

        // Regression: the whole stroke (millions of segments) was built
        // before anything but 16 segments per plain segment had been
        // charged, then thrown away uncharged for being too large — tens
        // of milliseconds per glyph that no budget ever saw.
        let cap = u64::from(MAX_OUTLINE_OPS) * OUTLINE_SEGMENT_WORK;
        let mut budget = GlyphWorkBudget::with_limit(4 * cap);
        assert!(bold_font.glyph_path_with_budget(1, &mut budget).is_none());
        let charged = 4 * cap - budget.remaining();
        assert!(charged >= cap, "the stroker's whole allowance: {charged}");

        // A budget smaller than the per-glyph cap bounds the stroker
        // itself, and is used up by the refusal.
        let mut small = GlyphWorkBudget::with_limit(cap / 64);
        assert!(bold_font.glyph_path_with_budget(1, &mut small).is_none());
        assert!(small.is_exhausted());
        // The plain outline is still available.
        assert!(bold_font.plain_glyph_path(1).is_some());

        // A text of such glyphs stops once its budget is spent instead of
        // stroking every one of them.
        let text = "A".repeat(2000);
        let mut budget = bold_font.work_budget_for(&text);
        let path = bold_font.text_path_with_budget(&text, &mut budget);
        assert!(path.is_empty());
        assert!(budget.is_exhausted(), "the refused strokes were charged");
    }

    #[test]
    fn the_plain_glyph_path_is_never_emboldened() {
        let plain_font = bold_test_font(1000.0);
        let bold_font = emboldened(&plain_font);
        let plain = plain_font.glyph_path(2).expect("plain");
        assert_eq!(
            bold_font.plain_glyph_path(2).expect("plain").points(),
            plain.points()
        );
        assert_eq!(
            plain_font.plain_glyph_path(2).expect("plain").points(),
            plain.points()
        );
        assert!(bold_font.glyph_path(2).expect("bold").verb_count() > plain.verb_count());
        let mut budget = GlyphWorkBudget::with_limit(0);
        assert!(
            bold_font
                .plain_glyph_path_with_budget(2, &mut budget)
                .is_none()
        );
    }

    #[test]
    fn an_emboldened_outline_contains_the_plain_one_and_reaches_half_the_extra_further() {
        // The triangle (0,0) (100,0) (0,-100) in screen space, size =
        // upem: the stroke is 31.25 wide, so the outline grows by 15.625.
        let plain_font = bold_test_font(1000.0);
        let bold_font = emboldened(&plain_font);
        let plain = plain_font.glyph_path(2).expect("plain path");
        let bold = bold_font.glyph_path(2).expect("bold path");
        let point = skia_rs_core::Point::new;

        let (mut in_plain, mut in_bold) = (0usize, 0usize);
        for ix in -8i16..=28 {
            for iy in -28i16..=8 {
                let p = point(
                    Scalar::from(ix).mul_add(5.0, 1.0),
                    Scalar::from(iy).mul_add(5.0, 1.0),
                );
                let (a, b) = (plain.contains(p), bold.contains(p));
                assert!(
                    !a || b,
                    "{p:?} is in the plain outline but not the bold one"
                );
                in_plain += usize::from(a);
                in_bold += usize::from(b);
            }
        }
        // About 5000 / 25 = 200 samples in the triangle and, with a
        // 15.6 px border around it, about twice as many in the bold one.
        assert!(in_plain > 150, "{in_plain}");
        assert!(in_bold > in_plain + 150, "{in_bold} vs {in_plain}");

        // The interior is solid right up to the old edges (the stroke
        // does not cancel against the fill) …
        for p in [
            point(30.0, -30.0),
            point(2.0, -2.0),
            point(2.0, -50.0),
            point(48.0, -48.0),
        ] {
            assert!(bold.contains(p), "{p:?}");
        }
        // … and the border is 15.625 wide: 10 px outside an edge is in,
        // 20 px outside is out.
        for (inside, outside) in [
            (point(-10.0, -50.0), point(-20.0, -50.0)),
            (point(50.0, 10.0), point(50.0, 20.0)),
            (point(57.0, -57.0), point(65.0, -65.0)),
        ] {
            assert!(!plain.contains(inside));
            assert!(bold.contains(inside), "{inside:?}");
            assert!(!bold.contains(outside), "{outside:?}");
        }
    }

    #[test]
    fn emboldened_bounds_grow_by_half_the_extra_and_bound_the_path() {
        let plain_font = bold_test_font(1000.0);
        let mut bold = emboldened(&plain_font);
        assert_eq!(
            plain_font.glyph_bounds(2),
            skia_rs_core::Rect::new(0.0, -100.0, 100.0, 0.0)
        );
        let expected = skia_rs_core::Rect::new(-15.625, -115.625, 115.625, 15.625);
        assert_eq!(bold.glyph_bounds(2), expected);
        assert_eq!(bold.glyph_bounds_batch(&[2]), vec![expected]);
        assert_eq!(bold.get_bounds("A"), vec![expected]);
        let path_bounds = bold.glyph_path(2).expect("path").bounds();
        assert!(
            contains_rect(expected, path_bounds, 1e-3),
            "{path_bounds:?}"
        );
        // Round joins: the path reaches the bounds on every side (within
        // the flattening of the joins).
        assert!(contains_rect(path_bounds, expected, 0.5), "{path_bounds:?}");
        // A glyph without an outline has no bounds to grow.
        assert!(bold.glyph_bounds(u16::MAX).is_empty());

        // With scale_x 2 and skew_x 0.5 the plain box is (-50, -100,
        // 200, 0); it grows by 15.625 vertically and (2 + 0.5) * 15.625
        // horizontally.
        bold.set_scale_x(2.0).set_skew_x(0.5);
        let expected = skia_rs_core::Rect::new(-89.0625, -115.625, 239.0625, 15.625);
        assert_eq!(bold.glyph_bounds(2), expected);
        let path_bounds = bold.glyph_path(2).expect("path").bounds();
        assert!(
            contains_rect(expected, path_bounds, 1e-3),
            "{path_bounds:?}"
        );
        // The stroke was made before the scale: at mid height the
        // left border is 2 * 15.625 wide (minus the shear of -25).
        let path = bold.glyph_path(2).expect("path");
        assert!(path.contains(skia_rs_core::Point::new(-25.0 - 25.0, -50.0)));
        assert!(!path.contains(skia_rs_core::Point::new(-25.0 - 35.0, -50.0)));
    }

    #[test]
    fn emboldened_advances_grow_by_the_extra_unless_zero() {
        let plain = bold_test_font(1000.0);
        let mut bold = emboldened(&plain);
        assert_eq!(plain.glyph_advance(2), 500.0);
        assert_eq!(bold.glyph_advance(2), 531.25);
        assert_eq!(bold.glyph_advance(1), 0.0, "a zero advance stays zero");
        assert_eq!(bold.glyph_advances(&[2, 1, 2]), vec![531.25, 0.0, 531.25]);
        assert_eq!(bold.get_widths("A=A"), vec![531.25, 0.0, 531.25]);
        assert_eq!(bold.measure_text("A=A"), 1062.5);
        let positions = bold.glyph_positions(&[2, 2], skia_rs_core::Point::new(0.0, 0.0));
        assert_eq!(positions[1].x, 531.25);
        // The second glyph of a text path sits one bold advance further.
        let text = bold.text_path("AA").bounds();
        assert!((text.left + 15.625).abs() < 1e-3, "{text:?}");
        assert!((text.right - (531.25 + 115.625)).abs() < 0.5, "{text:?}");

        // Shaping and paragraph layout advance the same way.
        let shaper = crate::Shaper::new();
        let shape = |font: &Font| {
            let runs = shaper
                .shape(
                    "A=A",
                    font,
                    crate::TextDirection::Ltr,
                    crate::Script::LATIN,
                    None,
                )
                .expect("shaped");
            let advances: Vec<Scalar> = runs[0].glyphs.iter().map(|g| g.x_advance).collect();
            (advances, runs[0].width)
        };
        assert_eq!(shape(&plain), (vec![500.0, 0.0, 500.0], 1000.0));
        assert_eq!(shape(&bold), (vec![531.25, 0.0, 531.25], 1062.5));
        let mut builder = crate::ParagraphBuilder::new(crate::ParagraphStyle::default());
        builder.push_style(&crate::TextStyle {
            font: bold.clone(),
            ..crate::TextStyle::default()
        });
        builder.add_text("A=A");
        let mut paragraph = builder.build();
        paragraph.layout(Scalar::INFINITY);
        assert_eq!(paragraph.line_width(0), Some(1062.5));

        // The extra is scaled with the advance.
        bold.set_scale_x(2.0);
        assert_eq!(bold.glyph_advance(2), 1062.5);
        assert_eq!(shape(&bold).1, 2125.0);
    }

    #[test]
    fn emboldened_intercepts_follow_the_emboldened_outline() {
        // Plain: the band y = -60..-40 crosses the lower bar of glyph 1
        // from x = 0 to 60 (see the intercept test above). Bold: the
        // vertical edge moves out by 15.625 and the diagonal by
        // 15.625 * sqrt(2).
        let plain = bold_test_font(1000.0);
        let bold = emboldened(&plain);
        let at = [skia_rs_core::Point::new(10.0, 0.0)];
        let hit = plain.glyph_intercepts(&[1], &at, -60.0, -40.0);
        assert!(
            (hit[0] - 10.0).abs() < 1e-3 && (hit[1] - 70.0).abs() < 1e-3,
            "{hit:?}"
        );
        let hit = bold.glyph_intercepts(&[1], &at, -60.0, -40.0);
        assert_eq!(hit.len(), 2);
        assert!((hit[0] - (10.0 - 15.625)).abs() < 0.5, "{hit:?}");
        assert!(
            (hit[1] - 15.625f32.mul_add(2.0f32.sqrt(), 70.0)).abs() < 0.5,
            "{hit:?}"
        );
        // The gap between the bars (y = -200..-100) is 100 high and
        // loses 15.625 on either side, not all of it.
        assert_eq!(
            bold.glyph_intercepts(&[1], &at, -160.0, -140.0),
            Vec::<Scalar>::new()
        );
        assert_eq!(bold.glyph_intercepts(&[1], &at, -112.0, -108.0).len(), 2);
        assert_eq!(
            plain.glyph_intercepts(&[1], &at, -112.0, -108.0),
            Vec::<Scalar>::new()
        );
    }

    #[test]
    fn switching_emboldening_off_restores_the_plain_font() {
        let plain = bold_test_font(48.0);
        let mut font = emboldened(&plain);
        assert!(font.is_embolden());
        assert_ne!(font.glyph_bounds(2), plain.glyph_bounds(2));
        font.set_embolden(false);
        assert!(!font.is_embolden());
        assert_eq!(font.embolden_extra(), 0.0);
        assert_eq!(font.glyph_advance(2), plain.glyph_advance(2));
        assert_eq!(font.glyph_bounds(2), plain.glyph_bounds(2));
        assert_eq!(font.measure_text("A=A"), plain.measure_text("A=A"));
        let (a, b) = (
            font.glyph_path(2).expect("path"),
            plain.glyph_path(2).expect("path"),
        );
        assert_eq!(a.verb_count(), 5, "move, three lines, close");
        assert_eq!(a.points(), b.points());
        assert_eq!(
            font.text_path("A=A").bounds(),
            plain.text_path("A=A").bounds()
        );
    }

    #[test]
    fn pixel_allowances_are_shared_not_added() {
        let mut budget = GlyphWorkBudget::with_limit(10);
        budget.grant_pixel_allowance(100);
        assert!(budget.charge_pixels(60));
        assert_eq!(
            (budget.pixel_allowance_remaining(), budget.remaining()),
            (40, 10)
        );
        // A second grant of the same allowance adds nothing; a larger one
        // only raises it.
        budget.grant_pixel_allowance(100);
        assert_eq!(budget.pixel_allowance_remaining(), 40);
        budget.grant_pixel_allowance(120);
        assert_eq!(budget.pixel_allowance_remaining(), 60);
        // Past the allowance, pixel work is charged to the budget.
        assert!(budget.charge_pixels(65));
        assert_eq!(
            (budget.pixel_allowance_remaining(), budget.remaining()),
            (0, 5)
        );
        assert!(!budget.charge_pixels(6) && budget.is_exhausted());
    }

    #[test]
    fn emboldening_is_charged_to_the_work_budget() {
        let plain = bold_test_font(1000.0);
        let bold = emboldened(&plain);
        let spent = |font: &Font| {
            let mut budget = GlyphWorkBudget::new();
            let path = font.glyph_path_with_budget(2, &mut budget).expect("path");
            (MAX_TEXT_CALL_WORK - budget.remaining(), path.verb_count())
        };
        // Warm the typeface's outline cache so both pay the same for it.
        let _ = spent(&plain);
        let (plain_work, plain_verbs) = spent(&plain);
        let (bold_work, bold_verbs) = spent(&bold);
        assert_eq!(plain_verbs, 5);
        assert!(bold_verbs > plain_verbs);
        // Every segment of the emboldened path is paid for.
        let stroke_verbs = u64::try_from(bold_verbs - plain_verbs).expect("count");
        assert!(
            bold_work >= plain_work + stroke_verbs * OUTLINE_SEGMENT_WORK,
            "{bold_work} for {bold_verbs} segments (plain: {plain_work})"
        );
        // A budget that covers the plain outline but not its stroke
        // yields no path rather than an unpaid one.
        let mut small = GlyphWorkBudget::with_limit(plain_work + OUTLINE_SEGMENT_WORK);
        assert!(
            plain
                .glyph_path_with_budget(2, &mut small.clone())
                .is_some()
        );
        assert!(bold.glyph_path_with_budget(2, &mut small).is_none());
        // A text-level call on an emboldened font gets a larger
        // per-glyph allowance.
        assert!(
            bold.work_budget_for("AAAA").remaining() > plain.work_budget_for("AAAA").remaining()
        );
    }

    #[test]
    fn colour_glyph_data_is_not_emboldened() {
        use crate::test_fonts::COMPOSITE;
        let plain = bomb_font(1000.0);
        let bold = emboldened(&plain);
        assert!(bold.embolden_extra() > 0.0);
        assert_eq!(
            bold.glyph_color_layers(COMPOSITE, 0, 0xFF_00_00_00),
            plain.glyph_color_layers(COMPOSITE, 0, 0xFF_00_00_00)
        );
        assert_eq!(
            bold.glyph_is_color(COMPOSITE),
            plain.glyph_is_color(COMPOSITE)
        );
        assert_eq!(bold.color_palette_count(), plain.color_palette_count());
    }
}
