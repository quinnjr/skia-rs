//! Text shaping using rustybuzz (`HarfBuzz` compatible).
//!
//! Text shaping converts a string of characters into positioned glyphs.

use crate::layout_budget::{
    LayoutBudget, MAX_ATTACHMENT_SHAPE_CHARS, MAX_SHAPE_TEXT_CHARS, MAX_SHAPE_WORK,
};
use crate::{Font, MAX_TEXT_CALL_WORK};
use skia_rs_core::Scalar;
use std::sync::Arc;

/// A glyph ID.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[repr(transparent)]
pub struct GlyphId(pub u16);

/// Shaped glyph information.
#[derive(Debug, Clone)]
pub struct ShapedGlyph {
    /// Glyph ID.
    pub glyph_id: GlyphId,
    /// Cluster this glyph belongs to: the UTF-8 byte offset, within the
    /// shaped text, of the first character of the cluster.
    pub cluster: u32,
    /// X advance.
    pub x_advance: Scalar,
    /// Y advance.
    pub y_advance: Scalar,
    /// X offset from current position.
    pub x_offset: Scalar,
    /// Y offset from current position.
    pub y_offset: Scalar,
}

/// A run of shaped glyphs.
#[derive(Debug, Clone)]
pub struct ShapedRun {
    /// The glyphs in this run.
    pub glyphs: Vec<ShapedGlyph>,
    /// The font used for this run.
    pub font: Font,
    /// The start index in the original text.
    pub start: usize,
    /// The end index in the original text.
    pub end: usize,
    /// Total advance width of this run.
    pub width: Scalar,
}

/// Text direction for shaping.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum TextDirection {
    /// Left-to-right (default).
    #[default]
    Ltr,
    /// Right-to-left.
    Rtl,
}

/// Script tag for text shaping.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Script(pub [u8; 4]);

impl Script {
    /// Latin script.
    pub const LATIN: Self = Self(*b"Latn");
    /// Arabic script.
    pub const ARABIC: Self = Self(*b"Arab");
    /// Hebrew script.
    pub const HEBREW: Self = Self(*b"Hebr");
    /// Han (Chinese) script.
    pub const HAN: Self = Self(*b"Hani");
    /// Hiragana.
    pub const HIRAGANA: Self = Self(*b"Hira");
    /// Katakana.
    pub const KATAKANA: Self = Self(*b"Kana");
    /// Hangul (Korean).
    pub const HANGUL: Self = Self(*b"Hang");
    /// Common (shared by multiple scripts).
    pub const COMMON: Self = Self(*b"Zyyy");
    /// Unknown/inherited.
    pub const UNKNOWN: Self = Self(*b"Zzzz");
}

impl Default for Script {
    fn default() -> Self {
        Self::COMMON
    }
}

/// Language tag for text shaping.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Default)]
pub struct Language(pub String);

impl Language {
    /// English.
    #[must_use]
    pub fn english() -> Self {
        Self("en".to_string())
    }

    /// Arabic.
    #[must_use]
    pub fn arabic() -> Self {
        Self("ar".to_string())
    }

    /// Chinese (Simplified).
    #[must_use]
    pub fn chinese_simplified() -> Self {
        Self("zh-Hans".to_string())
    }

    /// Japanese.
    #[must_use]
    pub fn japanese() -> Self {
        Self("ja".to_string())
    }
}

/// OpenType features to enable/disable.
#[derive(Debug, Clone, Default)]
pub struct Features {
    features: Vec<(String, bool)>,
}

impl Features {
    /// Create empty feature set.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Enable a feature.
    pub fn enable(&mut self, tag: &str) -> &mut Self {
        self.features.push((tag.to_string(), true));
        self
    }

    /// Disable a feature.
    pub fn disable(&mut self, tag: &str) -> &mut Self {
        self.features.push((tag.to_string(), false));
        self
    }

    /// Enable kerning.
    #[must_use]
    pub fn with_kerning(mut self) -> Self {
        self.enable("kern");
        self
    }

    /// Enable ligatures.
    #[must_use]
    pub fn with_ligatures(mut self) -> Self {
        self.enable("liga");
        self
    }
}

/// A work budget shared by the shaping calls of one layout operation.
///
/// Every shaping call has an estimated cost that grows with the text and
/// with the size of the font's shaping tables
/// ([`LayoutBudget::shape_work`]). A single
/// [`Shaper::shape`] call may spend [`MAX_SHAPE_WORK`]; code that shapes
/// a text piece by piece (a paragraph, word by word) shares one budget
/// between the pieces through [`Shaper::shape_with_budget`], so the
/// pieces together cannot cost more than one call may. A call the budget
/// does not cover is refused (`None`), which every caller treats as "lay
/// this text out without shaping".
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ShapeBudget {
    remaining: u64,
}

impl Default for ShapeBudget {
    fn default() -> Self {
        Self::new()
    }
}

impl ShapeBudget {
    /// A budget of [`MAX_SHAPE_WORK`] units.
    #[must_use]
    pub const fn new() -> Self {
        Self::with_limit(MAX_SHAPE_WORK)
    }

    /// A budget of `limit` units.
    #[must_use]
    pub const fn with_limit(limit: u64) -> Self {
        Self { remaining: limit }
    }

    /// Units left.
    #[must_use]
    pub const fn remaining(&self) -> u64 {
        self.remaining
    }

    /// Take `work` units; `false` (leaving the budget untouched, so that
    /// later, cheaper calls may still fit) when fewer are left.
    const fn charge(&mut self, work: u64) -> bool {
        if work > self.remaining {
            false
        } else {
            self.remaining -= work;
            true
        }
    }
}

/// Stack reserved per glyph of the largest buffer a shaping call can
/// produce, when the call runs on its own thread (see
/// [`Shaper::shape_with_budget`]): `rustybuzz` resolves glyph attachment
/// chains with one small recursive call per attached glyph.
const ATTACHMENT_STACK_PER_GLYPH: usize = 384;
/// Stack reserved for everything else a shaping call does.
const ATTACHMENT_STACK_BASE: usize = 1 << 20;

/// Text shaper using rustybuzz.
pub struct Shaper {
    /// Font database for font fallback.
    font_db: Option<Arc<fontdb::Database>>,
}

impl Default for Shaper {
    fn default() -> Self {
        Self::new()
    }
}

impl Shaper {
    /// Create a new shaper.
    #[must_use]
    pub const fn new() -> Self {
        Self { font_db: None }
    }

    /// Create a shaper with a font database for fallback.
    #[must_use]
    pub const fn with_font_db(font_db: Arc<fontdb::Database>) -> Self {
        Self {
            font_db: Some(font_db),
        }
    }

    /// Get the font database used for fallback, if any.
    #[inline]
    #[must_use]
    pub const fn font_db(&self) -> Option<&Arc<fontdb::Database>> {
        self.font_db.as_ref()
    }

    /// Shape text with the given font.
    ///
    /// Returns `None` when the text cannot be shaped with bounded work —
    /// see [`Self::shape_with_budget`], which this calls with a fresh
    /// [`ShapeBudget`].
    #[must_use]
    pub fn shape(
        &self,
        text: &str,
        font: &Font,
        direction: TextDirection,
        script: Script,
        language: Option<&Language>,
    ) -> Option<Vec<ShapedRun>> {
        self.shape_with_budget(
            text,
            font,
            direction,
            script,
            language,
            &mut ShapeBudget::new(),
        )
    }

    /// Shape text with the given font, charging `budget`.
    ///
    /// Returns `None` — callers then lay the text out through `cmap` and
    /// `hmtx` alone — when:
    ///
    /// - the typeface has no font data, or its shaping tables are over
    ///   budget or malformed ([`crate::Typeface::layout_budget`]);
    /// - the text is longer than [`MAX_SHAPE_TEXT_CHARS`] characters
    ///   ([`MAX_ATTACHMENT_SHAPE_CHARS`] for a font that can chain glyph
    ///   attachments);
    /// - the estimated cost of the call ([`LayoutBudget::shape_work`],
    ///   plus the glyph outlines a variable font without `HVAR` makes the
    ///   shaper read) is more than `budget` has left;
    /// - any glyph of the font has an unbounded outline, or the font's
    ///   metric variations are too expensive to evaluate per glyph;
    /// - the shaper panics on the font's tables.
    ///
    /// The `rustybuzz` face is built once per typeface and reused. It is
    /// not shown the font's colour and bitmap tables (`COLR`, `SVG `,
    /// `sbix`, `CBDT`, …): the shaper would only consult them to measure
    /// glyph extents for fallback mark positioning, walking `COLR` paint
    /// graphs and scanning bitmap strikes without any budget, so those
    /// extents are taken from the glyph outlines instead.
    #[must_use]
    pub fn shape_with_budget(
        &self,
        text: &str,
        font: &Font,
        direction: TextDirection,
        script: Script,
        language: Option<&Language>,
        budget: &mut ShapeBudget,
    ) -> Option<Vec<ShapedRun>> {
        let typeface = font.typeface()?;
        let layout = typeface.layout_budget();
        if !layout.is_shapeable() {
            return None;
        }
        let chars = text.chars().count();
        let attachment_chains = layout.has_attachment_chains();
        let max_chars = if attachment_chains {
            MAX_ATTACHMENT_SHAPE_CHARS
        } else {
            MAX_SHAPE_TEXT_CHARS
        };
        if chars > max_chars {
            return None;
        }

        // A font with any unbounded glyph outline is not handed to the
        // shaper at all. The shaper reads the advances and side bearings
        // of a variable font without `HVAR` out of the glyph's `gvar`
        // data and outline (`glyph_phantom_points`,
        // `glyph_bounding_box`), with no budget of its own, and
        // substitution can put any glyph of the font into the buffer.
        if typeface.has_unbounded_glyph_outlines() {
            return None;
        }
        // Likewise a variable font whose advance / positioning deltas are
        // too expensive to evaluate per glyph (see
        // `Typeface::has_costly_metric_variations`).
        if typeface.has_costly_metric_variations() {
            return None;
        }
        // Every outline the shaper reads for such a font is within the
        // per-glyph budget; bound what a whole buffer of them costs.
        let glyphs = LayoutBudget::max_buffer_glyphs(chars).min(
            u64::try_from(chars)
                .unwrap_or(u64::MAX)
                .saturating_mul(layout.stats().max_expansion),
        );
        let outline_work = glyphs.saturating_mul(typeface.shaping_outline_cost());
        if outline_work > MAX_TEXT_CALL_WORK {
            return None;
        }

        if !budget.charge(layout.shape_work(chars)) {
            return None;
        }

        // The shaper reads `GSUB`/`GPOS`/`morx`/`kerx` lazily through the
        // same parser whose debug assertions a hostile table can trip,
        // and has a few release-mode panics of its own on inputs the
        // pre-flight analysis cannot rule out (see
        // `crate::layout_budget`); a panic in there means "cannot
        // shape", not a crashed caller.
        let shape = || {
            crate::typeface::guard_parser(|| {
                Self::shape_unguarded(text, font, direction, script, language)
            })
        };
        if !attachment_chains {
            return shape();
        }
        // `rustybuzz` resolves attachment chains recursively, one frame
        // per attached glyph, and a hostile font can chain a whole
        // buffer: run the call on a stack sized for the largest buffer
        // this text can produce.
        let buffer = usize::try_from(LayoutBudget::max_buffer_glyphs(chars)).ok()?;
        let stack =
            ATTACHMENT_STACK_BASE.checked_add(buffer.checked_mul(ATTACHMENT_STACK_PER_GLYPH)?)?;
        std::thread::scope(|scope| {
            std::thread::Builder::new()
                .stack_size(stack)
                .spawn_scoped(scope, shape)
                .ok()?
                .join()
                .ok()?
        })
    }

    /// The shaping call itself, without gates or the parser-panic guard.
    fn shape_unguarded(
        text: &str,
        font: &Font,
        direction: TextDirection,
        script: Script,
        language: Option<&Language>,
    ) -> Option<Vec<ShapedRun>> {
        // The rustybuzz face of the typeface, built once.
        let face = font.typeface()?.shaping_face()?;

        // Create buffer
        let mut buffer = rustybuzz::UnicodeBuffer::new();
        buffer.push_str(text);

        // Set direction
        buffer.set_direction(match direction {
            TextDirection::Ltr => rustybuzz::Direction::LeftToRight,
            TextDirection::Rtl => rustybuzz::Direction::RightToLeft,
        });

        // Set script. `COMMON`/`UNKNOWN` mean "not determined": leave the
        // buffer's script unset so rustybuzz guesses it from the text
        // instead of being pinned to the generic shaper.
        if script != Script::COMMON
            && script != Script::UNKNOWN
            && let Some(rb_script) = script_to_rustybuzz(script)
        {
            buffer.set_script(rb_script);
        }

        // Set language
        if let Some(lang) = language
            && let Ok(rb_lang) = lang.0.parse::<rustybuzz::Language>()
        {
            buffer.set_language(rb_lang);
        }

        // Shape the text
        let output = rustybuzz::shape(face, &[], buffer);

        // Convert to our format. Matches SkShaper_harfbuzz.cpp:
        //   SkScalarFromHBPosX = +(1/65536) * getScaleX()
        //   SkScalarFromHBPosY = -(1/65536)   // HarfBuzz y-up, Skia y-down
        // We work in font units (rustybuzz returns unscaled positions) and
        // convert with `size / upem`, so the x conversion additionally
        // multiplies by `scale_x` and the y conversion is negated.
        let scale = font.size() / skia_rs_core::cast::scalar_from_i32(face.units_per_em());
        let scale_x = scale * font.scale_x();

        let glyphs: Vec<ShapedGlyph> = output
            .glyph_infos()
            .iter()
            .zip(output.glyph_positions().iter())
            .map(|(info, pos)| ShapedGlyph {
                glyph_id: GlyphId(u16::try_from(info.glyph_id).unwrap_or(u16::MAX)),
                cluster: info.cluster,
                x_advance: skia_rs_core::cast::scalar_from_i32(pos.x_advance) * scale_x,
                y_advance: -skia_rs_core::cast::scalar_from_i32(pos.y_advance) * scale,
                x_offset: skia_rs_core::cast::scalar_from_i32(pos.x_offset) * scale_x,
                y_offset: -skia_rs_core::cast::scalar_from_i32(pos.y_offset) * scale,
            })
            .collect();

        let width = glyphs.iter().map(|g| g.x_advance).sum();

        Some(vec![ShapedRun {
            glyphs,
            font: font.clone(),
            start: 0,
            end: text.len(),
            width,
        }])
    }

    /// Shape text with automatic script and direction detection.
    ///
    /// The whole string is shaped as a single run whose direction is that
    /// of its first strongly-directional character (UAX #9 rules P2/P3).
    /// Text that mixes directions needs bidi run segmentation first — see
    /// [`crate::Paragraph`], which does this.
    #[must_use]
    pub fn shape_auto(&self, text: &str, font: &Font) -> Option<Vec<ShapedRun>> {
        // Detect direction and script
        let direction = detect_direction(text);
        let script = detect_script(text);

        self.shape(text, font, direction, script, None)
    }
}

/// Detect text direction from content: the direction of the first
/// strongly-directional character (UAX #9 P2/P3), left-to-right when the
/// text has none.
pub(crate) fn detect_direction(text: &str) -> TextDirection {
    for ch in text.chars() {
        if is_rtl_char(ch) {
            return TextDirection::Rtl;
        }
        if is_strong_ltr_char(ch) {
            return TextDirection::Ltr;
        }
    }
    TextDirection::Ltr
}

/// Whether `ch` is a strong right-to-left character (bidi class `R` or
/// `AL`): Hebrew, Arabic, Syriac, Thaana, N'Ko, the Hebrew/Arabic
/// presentation forms, and so on.
fn is_rtl_char(ch: char) -> bool {
    matches!(
        unicode_bidi::bidi_class(ch),
        unicode_bidi::BidiClass::R | unicode_bidi::BidiClass::AL
    )
}

/// Whether `ch` is a strong left-to-right character (bidi class `L`):
/// Latin (including accented letters), Greek, Cyrillic, CJK, …
fn is_strong_ltr_char(ch: char) -> bool {
    unicode_bidi::bidi_class(ch) == unicode_bidi::BidiClass::L
}

/// Convert our Script to rustybuzz Script.
fn script_to_rustybuzz(script: Script) -> Option<rustybuzz::Script> {
    // rustybuzz uses unicode Script enum
    let tag = ttf_parser::Tag::from_bytes(&script.0);
    rustybuzz::Script::from_iso15924_tag(tag)
}

/// Detect script from content.
///
/// Returns the script of the first letter in `text`. When that letter is
/// in a script this table does not know (Cyrillic, Greek, Thai, …) the
/// result is [`Script::UNKNOWN`] — *not* the script of some later
/// character — and when the text has no letters at all it is
/// [`Script::COMMON`]. Both make [`Shaper::shape`] leave script selection
/// to rustybuzz.
pub(crate) fn detect_script(text: &str) -> Script {
    for ch in text.chars() {
        // Arabic (incl. supplement, extended-A and presentation forms)
        if matches!(ch,
            '\u{0600}'..='\u{06FF}'
            | '\u{0750}'..='\u{077F}'
            | '\u{08A0}'..='\u{08FF}'
            | '\u{FB50}'..='\u{FDFF}'
            | '\u{FE70}'..='\u{FEFF}')
        {
            return Script::ARABIC;
        }
        // Hebrew (incl. presentation forms)
        if matches!(ch, '\u{0590}'..='\u{05FF}' | '\u{FB1D}'..='\u{FB4F}') {
            return Script::HEBREW;
        }
        // CJK
        if matches!(ch, '\u{4E00}'..='\u{9FFF}' | '\u{3400}'..='\u{4DBF}') {
            return Script::HAN;
        }
        // Hiragana
        if matches!(ch, '\u{3040}'..='\u{309F}') {
            return Script::HIRAGANA;
        }
        // Katakana
        if matches!(ch, '\u{30A0}'..='\u{30FF}') {
            return Script::KATAKANA;
        }
        // Hangul
        if matches!(ch, '\u{AC00}'..='\u{D7AF}' | '\u{1100}'..='\u{11FF}') {
            return Script::HANGUL;
        }
        // Latin
        if ch.is_ascii_alphabetic() {
            return Script::LATIN;
        }
        // A letter of a script this table does not cover: stop here so a
        // later character cannot impose its script on the whole run.
        if ch.is_alphabetic() {
            return Script::UNKNOWN;
        }
    }
    Script::COMMON
}

/// Simple paragraph layout.
pub struct ParagraphLayout {
    /// Lines of shaped runs.
    pub lines: Vec<ParagraphLine>,
    /// Total width.
    pub width: Scalar,
    /// Total height.
    pub height: Scalar,
}

/// A line in a paragraph.
#[derive(Debug, Clone)]
pub struct ParagraphLine {
    /// Runs on this line.
    pub runs: Vec<ShapedRun>,
    /// Line width.
    pub width: Scalar,
    /// Baseline offset from top.
    pub baseline: Scalar,
    /// Line height.
    pub height: Scalar,
}

/// Whether `ch` is whitespace that offers a line-break opportunity.
///
/// Every Unicode whitespace character except the non-breaking ones
/// (UAX #14 class `GL`): U+00A0 NO-BREAK SPACE, U+2007 FIGURE SPACE and
/// U+202F NARROW NO-BREAK SPACE, which must keep their neighbours on the
/// same line.
pub(crate) const fn is_break_space(ch: char) -> bool {
    ch.is_whitespace() && !matches!(ch, '\u{00A0}' | '\u{2007}' | '\u{202F}')
}

/// Token class used by [`ParagraphLayout::layout`]'s word wrapping.
#[derive(Clone, Copy, PartialEq, Eq)]
enum TokenKind {
    Word,
    Space,
    Newline,
}

const fn token_kind(ch: char) -> TokenKind {
    if ch == '\n' {
        TokenKind::Newline
    } else if is_break_space(ch) {
        TokenKind::Space
    } else {
        TokenKind::Word
    }
}

/// Split `text` into maximal word / whitespace tokens plus one token per
/// newline, as `(kind, byte_start, byte_end)`.
fn tokenize(text: &str) -> Vec<(TokenKind, usize, usize)> {
    let mut tokens = Vec::new();
    let mut start = 0usize;
    let mut current: Option<TokenKind> = None;
    for (i, ch) in text.char_indices() {
        let kind = token_kind(ch);
        if let Some(prev) = current
            && (prev != kind || kind == TokenKind::Newline)
        {
            tokens.push((prev, start, i));
            start = i;
        }
        current = Some(kind);
    }
    if let Some(prev) = current {
        tokens.push((prev, start, text.len()));
    }
    tokens
}

impl ParagraphLayout {
    /// Lay out text within a given width.
    ///
    /// The text is split into words and whitespace; each becomes one
    /// [`ShapedRun`] whose `start`/`end` (and glyph clusters) are byte
    /// offsets into `text`. Lines are broken at whitespace when the next
    /// word would exceed `max_width` (a single over-long word still gets
    /// a line of its own) and at every `\n`. Whitespace never forces a
    /// break and whitespace at the end of a line (soft break, hard break
    /// or end of text) is dropped, so it is not counted in the line's
    /// `width`. Non-breaking spaces are part of a word. Runs are stored in
    /// logical order; the whole text is shaped in the direction of its
    /// first strong character.
    ///
    /// `baseline` of every line is the positive distance from the line
    /// top to the baseline (`-ascent`).
    ///
    /// Returns `None` when the font cannot be shaped (no font data, or
    /// shaping tables over budget), and when shaping all the words of
    /// `text` would cost more than one [`ShapeBudget`] allows.
    #[must_use]
    pub fn layout(text: &str, font: &Font, max_width: Scalar, shaper: &Shaper) -> Option<Self> {
        // One budget for every word of the paragraph.
        let mut budget = ShapeBudget::new();
        let line_height = font.spacing();
        let baseline = -font.ascent();
        let direction = detect_direction(text);

        let new_line = || ParagraphLine {
            runs: Vec::new(),
            width: 0.0,
            baseline,
            height: line_height,
        };
        let is_space_run = |run: &ShapedRun| text[run.start..run.end].chars().all(is_break_space);
        // Whitespace at the end of a line is not part of it: drop the
        // trailing whitespace runs and take their width back out.
        let strip_trailing_space = |line: &mut ParagraphLine| {
            while line.runs.last().is_some_and(is_space_run) {
                if let Some(space) = line.runs.pop() {
                    line.width -= space.width;
                }
            }
            if line.runs.is_empty() {
                line.width = 0.0;
            }
        };

        let mut lines = Vec::new();
        let mut current_line = new_line();
        let mut ended_with_newline = false;

        // Shaping an empty string validates the font even when there are
        // no tokens, preserving the `None` result for dataless typefaces.
        let mut empty =
            shaper.shape_with_budget("", font, direction, Script::COMMON, None, &mut budget)?;

        for (kind, start, end) in tokenize(text) {
            ended_with_newline = kind == TokenKind::Newline;
            if kind == TokenKind::Newline {
                strip_trailing_space(&mut current_line);
                lines.push(std::mem::replace(&mut current_line, new_line()));
                continue;
            }

            let token = &text[start..end];
            let mut run = shaper
                .shape_with_budget(
                    token,
                    font,
                    direction,
                    detect_script(token),
                    None,
                    &mut budget,
                )?
                .pop()?;
            run.start = start;
            run.end = end;
            let base = u32::try_from(start).unwrap_or(u32::MAX);
            for glyph in &mut run.glyphs {
                glyph.cluster = glyph.cluster.saturating_add(base);
            }

            // Only a word can overflow the line; whitespace hangs past
            // the edge and is stripped when the line ends, so it never
            // forces a break (which would leave an empty line behind when
            // a hard newline follows).
            if kind == TokenKind::Word
                && current_line.width + run.width > max_width
                && current_line.width > 0.0
            {
                strip_trailing_space(&mut current_line);
                // A line that held only whitespace has nothing to emit.
                if !current_line.runs.is_empty() {
                    lines.push(std::mem::replace(&mut current_line, new_line()));
                }
            }

            current_line.width += run.width;
            current_line.runs.push(run);
        }

        strip_trailing_space(&mut current_line);
        if !current_line.runs.is_empty() || ended_with_newline {
            lines.push(current_line);
        }
        if lines.is_empty() {
            // Empty input: one empty line holding one empty run, as before.
            let mut line = new_line();
            line.runs.append(&mut empty);
            lines.push(line);
        }

        let width = lines.iter().map(|l| l.width).fold(0.0f32, f32::max);
        let height =
            skia_rs_core::cast::scalar_from_i32(i32::try_from(lines.len()).unwrap_or(i32::MAX))
                * line_height;

        Some(Self {
            lines,
            width,
            height,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_direction_detection() {
        assert_eq!(detect_direction("Hello"), TextDirection::Ltr);
        assert_eq!(detect_direction("مرحبا"), TextDirection::Rtl);
        assert_eq!(detect_direction("שלום"), TextDirection::Rtl);
    }

    #[test]
    fn test_script_detection() {
        assert_eq!(detect_script("Hello"), Script::LATIN);
        assert_eq!(detect_script("مرحبا"), Script::ARABIC);
        assert_eq!(detect_script("שלום"), Script::HEBREW);
        assert_eq!(detect_script("你好"), Script::HAN);
        assert_eq!(detect_script("こんにちは"), Script::HIRAGANA);
    }

    #[test]
    fn non_ascii_ltr_letters_are_strong_ltr() {
        // Regression: `is_strong_ltr_char` only accepted ASCII letters, so
        // a Cyrillic/Greek/CJK/accented prefix was skipped and a later
        // Hebrew word flipped the whole string to RTL.
        assert_eq!(detect_direction("Привет, שלום"), TextDirection::Ltr);
        assert_eq!(detect_direction("Ελληνικά عربى"), TextDirection::Ltr);
        assert_eq!(detect_direction("日本語 עברית"), TextDirection::Ltr);
        assert_eq!(detect_direction("école שלום"), TextDirection::Ltr);
        // First strong character RTL still wins, even after neutrals.
        assert_eq!(detect_direction("123 - שלום Привет"), TextDirection::Rtl);
        // No strong characters at all: LTR.
        assert_eq!(detect_direction("123 !?"), TextDirection::Ltr);
        assert_eq!(detect_direction(""), TextDirection::Ltr);
    }

    #[test]
    fn rtl_detection_covers_presentation_forms_and_other_rtl_scripts() {
        // Hebrew presentation form, Arabic presentation forms A/B,
        // Thaana, N'Ko — none were in the old hand-rolled ranges.
        for s in ["\u{FB2A}", "\u{FB50}", "\u{FE8D}", "\u{0780}", "\u{07CA}"] {
            assert_eq!(detect_direction(s), TextDirection::Rtl, "{s:?}");
        }
        assert_eq!(detect_script("\u{FE8D}"), Script::ARABIC);
        assert_eq!(detect_script("\u{FB2A}"), Script::HEBREW);
    }

    #[test]
    fn script_detection_does_not_skip_unknown_scripts() {
        // Regression: Cyrillic is not in the table, so it was skipped and
        // the later Hebrew word tagged the whole buffer as Hebrew.
        assert_eq!(detect_script("Привет, שלום"), Script::UNKNOWN);
        assert_eq!(detect_script("123 שלום"), Script::HEBREW);
        assert_eq!(detect_script("123 !?"), Script::COMMON);
    }

    #[test]
    fn tokenize_splits_words_spaces_and_newlines_on_char_boundaries() {
        let text = "é  שלום\n\nx";
        let tokens: Vec<&str> = tokenize(text)
            .iter()
            .map(|&(_, a, b)| &text[a..b])
            .collect();
        assert_eq!(tokens, vec!["é", "  ", "שלום", "\n", "\n", "x"]);
        assert_eq!(tokenize("").len(), 0);
    }
}
