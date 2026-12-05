//! Text shaping using rustybuzz (`HarfBuzz` compatible).
//!
//! Text shaping converts a string of characters into positioned glyphs.

use crate::Font;
use crate::layout_budget::{
    MAX_SHAPE_CALL_WORK, MAX_SHAPE_UNIT_WORK, MAX_SHAPE_WORK, MAX_TEXT_SHAPE_WORK,
};
#[cfg(feature = "shaping")]
use crate::layout_budget::{MAX_WHOLE_TEXT_GLYPHS, ShapeCost};
use skia_rs_core::Scalar;
#[cfg(feature = "system-fonts")]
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
/// Shaping is charged in units of modelled worst-case work
/// ([`ShapeCost::chunk_work`]): each chunk of text handed to the shaper
/// costs what the font's plan could make it cost. [`Shaper::shape`] uses
/// a budget made [for the text](Self::for_text); code that shapes a text
/// in pieces (a paragraph, word by word) makes one for the whole text
/// and passes it to [`Shaper::shape_with_budget`]. Chunks the budget
/// does not cover are laid out without shaping, and
/// [`Self::was_exceeded`] says so.
///
/// The default budget has a ceiling. **With it, text beyond a certain
/// length in one call or paragraph loses shaping** — measured, in one
/// call: after about 1.4 million characters of a typical Latin text
/// font, 132 000 of the heaviest Latin plan of the font corpus (Noto
/// Sans 2), 51 000 of Devanagari or Thai, 13 000 to 16 000 of Noto
/// Nastaliq Urdu. To shape more, declare the
/// typeface [trusted](crate::Typeface::set_trusted) (shaping with it is
/// then not charged at all) or pass [`Self::unlimited`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ShapeBudget {
    remaining: u64,
    exceeded: bool,
}

impl Default for ShapeBudget {
    fn default() -> Self {
        Self::new()
    }
}

impl ShapeBudget {
    /// A fixed budget of [`MAX_SHAPE_WORK`] units, whatever the text.
    #[must_use]
    pub const fn new() -> Self {
        Self::with_limit(MAX_SHAPE_WORK)
    }

    /// A budget of `limit` units.
    #[must_use]
    pub const fn with_limit(limit: u64) -> Self {
        Self {
            remaining: limit,
            exceeded: false,
        }
    }

    /// The default budget for shaping `text`, in one call or in any
    /// number of pieces: [`MAX_SHAPE_CALL_WORK`] plus
    /// [`MAX_SHAPE_UNIT_WORK`] for every input unit of the text (a
    /// character, or what the shaper may decompose it into) and for one
    /// call more — which covers any plan that is shaped at all — but no
    /// more than [`MAX_TEXT_SHAPE_WORK`], about two seconds of work for a
    /// font built to cost the most the model allows.
    #[must_use]
    pub fn for_text(text: &str) -> Self {
        Self::with_limit(Self::linear_work(text).min(MAX_TEXT_SHAPE_WORK))
    }

    /// A budget that never runs out, for callers that bound the work
    /// themselves or trust the font.
    #[must_use]
    pub const fn unlimited() -> Self {
        Self::with_limit(u64::MAX)
    }

    /// What shaping `text` can cost at most, whatever the font.
    fn linear_work(text: &str) -> u64 {
        // (A character that is never shaped costs no more than one that
        // is.)
        let units: u64 = text
            .chars()
            .map(|c| match input_units(c) {
                u64::MAX => 1,
                units => units,
            })
            .fold(1, u64::saturating_add);
        units.saturating_mul(MAX_SHAPE_CALL_WORK + MAX_SHAPE_UNIT_WORK)
    }

    /// Units left.
    #[must_use]
    pub const fn remaining(&self) -> u64 {
        self.remaining
    }

    /// Whether the budget has ever failed to cover a chunk: some of the
    /// text it was passed along with was then laid out without shaping.
    #[must_use]
    pub const fn was_exceeded(&self) -> bool {
        self.exceeded
    }

    /// Take `work` units; `false` (leaving the units untouched, so that
    /// later, cheaper calls may still fit) when fewer are left.
    #[cfg(feature = "shaping")]
    const fn charge(&mut self, work: u64) -> bool {
        if work > self.remaining {
            self.exceeded = true;
            false
        } else {
            self.remaining -= work;
            true
        }
    }
}

/// [`input_units`], for the tests of the unit model.
#[cfg(all(test, feature = "shaping"))]
pub(crate) fn input_units_for_test(c: char) -> u64 {
    input_units(c)
}

/// Number of glyphs the shaper may put into its buffer for `c` before
/// any lookup of the font runs: the length of the character's full
/// canonical decomposition (the normaliser decomposes what the font has
/// no glyph for); one more for a mark, a format character, and any
/// character of the blocks of the scripts shaped syllable by syllable
/// (the syllabic shapers insert a dotted circle in front of what has no
/// base — the Khmer shaper also splits five vowel signs in two); and two
/// for Thai / Lao SARA AM, which the Thai shaper always splits.
///
/// `u64::MAX` for U+070F SYRIAC ABBREVIATION MARK: with the `stch`
/// feature the Arabic shaper repeats glyphs to stretch it over the word,
/// as often as the font's advances say. It is never handed to the
/// shaper.
fn input_units(c: char) -> u64 {
    use unicode_properties::{GeneralCategory, GeneralCategoryGroup, UnicodeGeneralCategory};
    if c.is_ascii() {
        return 1;
    }
    if c == '\u{70F}' {
        return u64::MAX;
    }
    let mut units = 0u64;
    unicode_normalization::char::decompose_canonical(c, |_| units += 1);
    if c.general_category_group() == GeneralCategoryGroup::Mark
        || c.general_category() == GeneralCategory::Format
        || matches!(
            c,
            '\u{0900}'..='\u{1CFF}'
                | '\u{A800}'..='\u{ABFF}'
                | '\u{11000}'..='\u{11FFF}'
                | '\u{1E900}'..='\u{1E95F}'
                // Superscript / subscript digits the Indic, Myanmar and
                // USE shapers class as syllable modifiers: standing
                // alone they get a dotted circle too.
                | '\u{B2}'
                | '\u{B3}'
                | '\u{2074}'
                | '\u{2082}'..='\u{2084}'
        )
    {
        units += 1;
    }
    if matches!(
        c,
        '\u{E33}' | '\u{EB3}' | '\u{17BE}' | '\u{17BF}' | '\u{17C0}' | '\u{17C4}' | '\u{17C5}'
    ) {
        units += 1;
    }
    units.max(1)
}

/// Whether the shaper may map `c` to a glyph other than the one `cmap`
/// has for it (or for its mirror image) before any lookup runs — by
/// decomposing it, composing it with a neighbour, or through a table of
/// its own. Such a character is assumed to become whatever glyph of the
/// font grows most.
///
/// These are: characters with a canonical decomposition (the normaliser
/// may use any stage of it); format characters and variation selectors
/// (the latter pick a glyph through `cmap` format 14); Hangul syllables
/// and jamo (composed and decomposed by the Hangul shaper); Thai and Lao
/// (the Thai shaper has private-use fallback glyphs and splits SARA AM);
/// Hebrew points (composed into presentation forms by the Hebrew
/// shaper); the Khmer vowel signs the Khmer shaper splits. Combining
/// marks that compose with what precedes them are found by
/// [`glyph_bounds`].
#[cfg(feature = "shaping")]
fn is_remapped(c: char) -> bool {
    let mut same = true;
    unicode_normalization::char::decompose_canonical(c, |piece| same &= piece == c);
    !same || has_shaper_mapping(c)
}

/// The part of [`is_remapped`] that is not canonical decomposition:
/// characters a shaper maps through a table of its own.
#[cfg(feature = "shaping")]
fn has_shaper_mapping(c: char) -> bool {
    use unicode_properties::{GeneralCategory, UnicodeGeneralCategory};
    c.general_category() == GeneralCategory::Format
        || matches!(
            c,
            '\u{180B}'..='\u{180F}'
                | '\u{FE00}'..='\u{FE0F}'
                | '\u{E0100}'..='\u{E01EF}'
                | '\u{1100}'..='\u{11FF}'
                | '\u{A960}'..='\u{A97F}'
                | '\u{AC00}'..='\u{D7FF}'
                | '\u{0E00}'..='\u{0EFF}'
                | '\u{0591}'..='\u{05C7}'
                | '\u{17BE}'..='\u{17C5}'
        )
}

/// What one character can cost the shaper.
#[cfg(feature = "shaping")]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct CharCost {
    /// Byte offset of the character.
    at: usize,
    /// [`input_units`].
    units: u64,
    /// Most glyphs the character can have become when substitution is
    /// done.
    glyphs: u64,
}

/// For every character of `text`, its input units and the most glyphs
/// it can become under a plan in which a glyph grows by up to `growth`
/// (`sizes`: per glyph id; `None` when no glyph grows).
///
/// A character the shaper maps straight through `cmap` — the only thing
/// it does with most — becomes at most what that glyph, the glyph of its
/// mirror image, or one of the glyphs the shaper falls back to (glyph 0,
/// space, hyphen, dotted circle) grows to. Any other character
/// ([`is_remapped`], and a combining mark that composes with the base
/// before it or with something that base has composed into) is assumed
/// to grow by the full `growth`, as is every unit beyond a character's
/// first.
#[cfg(feature = "shaping")]
#[allow(
    clippy::too_many_lines,
    reason = "one pass over the text, one case per way the shaper maps a character"
)]
fn glyph_bounds(
    text: &str,
    growth: u64,
    sizes: Option<&[u8]>,
    typeface: &crate::Typeface,
) -> Vec<CharCost> {
    use unicode_properties::{GeneralCategoryGroup, UnicodeGeneralCategory};
    /// Marks of one cluster, and composites of its base, that are kept
    /// track of; a cluster with more is charged in full.
    const TRACKED: usize = 16;
    let Some(sizes) = sizes.filter(|_| growth > 1) else {
        return text
            .char_indices()
            .map(|(at, c)| {
                let units = input_units(c);
                CharCost {
                    at,
                    units,
                    glyphs: units,
                }
            })
            .collect();
    };
    let size_of = |c: u32| {
        typeface
            .shaping_glyph(c)
            .map_or(growth, |glyph| u64::from(sizes[usize::from(glyph)]))
    };
    let floor = [0x20, 0x2010, 0x25CC]
        .into_iter()
        .map(size_of)
        .fold(u64::from(sizes[0]), u64::max);

    // A character mapped through `cmap`: its glyph, and one of the
    // fallback glyphs for every further unit (the dotted circle the
    // shaper may put in front of it).
    let plain = |size: u64, units: u64| {
        size.max(floor)
            .saturating_add(units.saturating_sub(1).saturating_mul(floor))
    };

    let mut costs: Vec<CharCost> = Vec::with_capacity(text.len());
    // What a mark may compose with: the base of the cluster and what it
    // has composed into. The marks of the cluster still charged as
    // plain: index into `costs`, the mark.
    let mut bases: Vec<char> = Vec::new();
    let mut plain_marks: Vec<(usize, char)> = Vec::new();
    for (at, c) in text.char_indices() {
        let units = input_units(c);
        let full = units.saturating_mul(growth);
        let is_mark = c.general_category_group() == GeneralCategoryGroup::Mark;
        let glyphs = if !is_mark {
            bases.clear();
            plain_marks.clear();
            bases.push(c);
            unicode_normalization::char::decompose_canonical(c, |piece| {
                if bases.len() < TRACKED && !bases.contains(&piece) {
                    bases.push(piece);
                }
            });
            let mut pieces: Vec<char> = Vec::new();
            unicode_normalization::char::decompose_canonical(c, |piece| pieces.push(piece));
            if has_shaper_mapping(c) || pieces.len() > TRACKED {
                full
            } else if pieces == [c] {
                let mirrored =
                    unicode_bidi_mirroring::get_mirrored(c).map_or(1, |m| size_of(u32::from(m)));
                plain(size_of(u32::from(c)).max(mirrored), units)
            } else {
                // The normaliser keeps the character, or replaces it by
                // a stage of its decomposition: a composite of the first
                // pieces followed by the rest.
                let size = |c: char| size_of(u32::from(c)).max(floor);
                let mut rest: u64 = pieces[1..].iter().map(|&piece| size(piece)).sum();
                let mut head = pieces[0];
                let mut most = size(c).max(size(head).saturating_add(rest));
                for &piece in &pieces[1..] {
                    rest = rest.saturating_sub(size(piece));
                    let Some(composite) = unicode_normalization::char::compose(head, piece) else {
                        // Not a stage the normaliser can stop at; allow
                        // for anything.
                        most = full;
                        break;
                    };
                    head = composite;
                    most = most.max(size(head).saturating_add(rest));
                    if bases.len() < TRACKED && !bases.contains(&head) {
                        bases.push(head);
                    }
                }
                let extra = units.saturating_sub(pieces.len() as u64);
                most.saturating_add(extra.saturating_mul(floor))
            }
        } else if is_remapped(c) || plain_marks.len() >= TRACKED || bases.len() >= TRACKED {
            full
        } else {
            // A mark composes with the base or a composite of it; a new
            // composite may in turn compose with a mark seen earlier.
            let mut composed = false;
            let mut pending = vec![c];
            while let Some(mark) = pending.pop() {
                let mut at_base = 0;
                while at_base < bases.len() {
                    if let Some(composite) =
                        unicode_normalization::char::compose(bases[at_base], mark)
                    {
                        composed |= mark == c;
                        if let Some(earlier) =
                            plain_marks.iter().position(|&(_, plain)| plain == mark)
                        {
                            let (index, _) = plain_marks.swap_remove(earlier);
                            let cost: &mut CharCost = &mut costs[index];
                            cost.glyphs = cost.units.saturating_mul(growth);
                        }
                        if bases.len() < TRACKED && !bases.contains(&composite) {
                            bases.push(composite);
                            pending.extend(plain_marks.iter().map(|&(_, plain)| plain));
                        } else if bases.len() >= TRACKED {
                            // Too many composites to follow: charge every
                            // mark of the cluster in full.
                            composed = true;
                            for (index, _) in std::mem::take(&mut plain_marks) {
                                let cost: &mut CharCost = &mut costs[index];
                                cost.glyphs = cost.units.saturating_mul(growth);
                            }
                        }
                    }
                    at_base += 1;
                }
            }
            // A mark without a combining class is what later marks
            // compose with.
            bases.push(c);
            if composed {
                full
            } else {
                plain_marks.push((costs.len(), c));
                plain(size_of(u32::from(c)), units)
            }
        };
        costs.push(CharCost { at, units, glyphs });
    }
    costs
}

/// One piece of a text as it is handed to the shaper.
#[cfg(feature = "shaping")]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Chunk {
    /// Byte range of the chunk in the text.
    start: usize,
    end: usize,
    /// Its input units ([`input_units`], summed).
    units: u64,
    /// Most glyphs it can become ([`glyph_bounds`], summed).
    glyphs: u64,
    /// The plan affords the chunk (if not, it is laid out without
    /// shaping).
    shapeable: bool,
}

/// What a chunk is assembled from: a grapheme cluster, or one character
/// of a cluster the plan cannot afford in one piece.
#[cfg(feature = "shaping")]
#[derive(Debug, Clone, Copy)]
struct Piece {
    start: usize,
    end: usize,
    units: u64,
    glyphs: u64,
    /// The piece is whitespace: the best place to end a chunk.
    space: bool,
}

/// Whether a chunk may end between two grapheme clusters after `c`: not
/// after a virama (canonical combining class 9), which joins the
/// consonants on either side of it into a conjunct, nor after ZERO WIDTH
/// JOINER.
#[cfg(feature = "shaping")]
fn may_cut_after(c: char) -> bool {
    c != '\u{200D}' && unicode_normalization::char::canonical_combining_class(c) != 9
}

/// The pieces of `text`, whose characters cost `costs`.
#[cfg(feature = "shaping")]
fn pieces(text: &str, costs: &[CharCost], cost: &ShapeCost) -> Vec<Piece> {
    use unicode_segmentation::UnicodeSegmentation;
    /// Grapheme clusters kept together by viramas and joiners; a longer
    /// run (no conjunct or emoji sequence is) may be cut after one.
    const MAX_JOINED_CLUSTERS: usize = 8;
    let mut pieces: Vec<Piece> = Vec::new();
    let mut next_cost = 0usize;
    // The cluster being assembled (a cluster that ends in a virama or a
    // joiner continues into the next), and how many it is made of.
    let mut open: Option<(usize, usize)> = None;
    let mut joined = 0usize;
    let mut flush = |start: usize, end: usize, pieces: &mut Vec<Piece>| {
        let first = next_cost;
        while next_cost < costs.len() && costs[next_cost].at < end {
            next_cost += 1;
        }
        let chars = &costs[first..next_cost];
        let sum = |f: fn(&CharCost) -> u64| chars.iter().map(f).fold(0, u64::saturating_add);
        let (units, glyphs) = (sum(|c| c.units), sum(|c| c.glyphs));
        if chars.len() == 1 || cost.affords(units, glyphs) || glyphs <= cost.glyph_limit() / 2 {
            pieces.push(Piece {
                start,
                end,
                units,
                glyphs,
                space: text[start..end].chars().all(char::is_whitespace),
            });
        } else {
            // A cluster too large for one shaping call: its characters
            // one by one.
            for (i, c) in chars.iter().enumerate() {
                let char_end = chars.get(i + 1).map_or(end, |next| next.at);
                pieces.push(Piece {
                    start: c.at,
                    end: char_end,
                    units: c.units,
                    glyphs: c.glyphs,
                    space: false,
                });
            }
        }
    };
    for (start, cluster) in text.grapheme_indices(true) {
        let end = start + cluster.len();
        let from = open.map_or(start, |(from, _)| from);
        joined += 1;
        if cluster.chars().next_back().is_some_and(may_cut_after) || joined >= MAX_JOINED_CLUSTERS {
            flush(from, end, &mut pieces);
            open = None;
            joined = 0;
        } else {
            open = Some((from, end));
        }
    }
    if let Some((from, end)) = open {
        flush(from, end, &mut pieces);
    }
    pieces
}

/// Cut `text` into chunks the plan `cost` affords
/// ([`ShapeCost::affords`]).
///
/// A text the plan affords whole is one chunk. Otherwise chunks are
/// filled greedily and end, in order of preference: after the last
/// whitespace that fits; at the last grapheme-cluster boundary that fits
/// (not after a virama or a joiner); inside a grapheme cluster, between
/// characters, when one cluster alone does not fit. A stretch no prefix
/// of which the plan affords — a character over the plan's limits, or
/// U+070F — becomes a chunk that is not shaped.
#[cfg(feature = "shaping")]
fn chunk_text(text: &str, costs: &[CharCost], cost: &ShapeCost) -> Vec<Chunk> {
    /// Pieces looked at beyond the last cut the plan affords.
    const LOOKAHEAD: usize = 64;
    let total = |f: fn(&CharCost) -> u64| costs.iter().map(f).fold(0, u64::saturating_add);
    let (units, glyphs) = (total(|c| c.units), total(|c| c.glyphs));
    if glyphs <= cost.chunk_target().max(MAX_WHOLE_TEXT_GLYPHS)
        && cost.affords(units.max(1), glyphs)
    {
        return vec![Chunk {
            start: 0,
            end: text.len(),
            units,
            glyphs,
            shapeable: true,
        }];
    }

    let target = cost.chunk_target();
    let pieces = pieces(text, costs, cost);
    let mut chunks = Vec::new();
    let mut first = 0usize;
    while first < pieces.len() {
        let (mut units, mut glyphs) = (0u64, 0u64);
        let mut next = first;
        // The last cuts the plan affords: any, and after whitespace.
        let mut cut: Option<(usize, u64, u64)> = None;
        let mut space_cut: Option<(usize, u64, u64)> = None;
        while next < pieces.len() {
            let piece = &pieces[next];
            let grown = glyphs.saturating_add(piece.glyphs);
            if piece.units == u64::MAX
                || grown > cost.glyph_limit()
                || cut.is_some_and(|(at, _, _)| next - at >= LOOKAHEAD)
                // Past the size aimed at: end after the last whitespace,
                // or — in an unbroken run — at the last cluster once the
                // run is longer than any word.
                || (grown > target && space_cut.is_some())
                || (grown > target.max(MAX_WHOLE_TEXT_GLYPHS) && cut.is_some())
            {
                break;
            }
            units += piece.units;
            glyphs = grown;
            next += 1;
            if cost.affords(units, glyphs) {
                cut = Some((next, units, glyphs));
                if piece.space {
                    space_cut = cut;
                }
            }
        }
        let whole = cut.filter(|&(at, _, _)| at == pieces.len());
        if let Some((at, units, glyphs)) = whole.or(space_cut).or(cut) {
            chunks.push(Chunk {
                start: pieces[first].start,
                end: pieces[at - 1].end,
                units,
                glyphs,
                shapeable: true,
            });
            first = at;
        } else {
            // Nothing the plan affords starts here.
            let end = next.max(first + 1);
            chunks.push(Chunk {
                start: pieces[first].start,
                end: pieces[end - 1].end,
                units: 0,
                glyphs: 0,
                shapeable: false,
            });
            first = end;
        }
    }
    chunks
}

/// The script `rustybuzz` shapes `text` as: the one asked for, or — for
/// [`Script::COMMON`] / [`Script::UNKNOWN`], "not determined" — the
/// script of the first character that has one, which is the shaper's own
/// guess (`hb_buffer_t::guess_segment_properties`, asked block by block
/// so that its own character tables decide). `None` for a text without
/// any such character.
#[cfg(feature = "shaping")]
fn resolve_script(text: &str, script: Script) -> Option<rustybuzz::Script> {
    /// Characters per question.
    const BLOCK: usize = 256;
    if script != Script::COMMON
        && script != Script::UNKNOWN
        && let Some(script) = script_to_rustybuzz(script)
    {
        return Some(script);
    }
    let mut chars = text.chars().peekable();
    while chars.peek().is_some() {
        let mut buffer = rustybuzz::UnicodeBuffer::new();
        for c in chars.by_ref().take(BLOCK) {
            buffer.add(c, 0);
        }
        buffer.guess_segment_properties();
        if buffer.script() != rustybuzz::script::UNKNOWN {
            return Some(buffer.script());
        }
    }
    None
}

/// One of the chunks a text is shaped in ([`Shaper::chunks`]).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ShapeChunk {
    /// Byte range of the chunk in the text.
    pub range: std::ops::Range<usize>,
    /// Input units of the chunk: what a budget allows work for (a
    /// character, or what the shaper may decompose it into).
    pub units: u64,
    /// Most glyphs the chunk can become while it is shaped (0 when it is
    /// not shaped).
    pub max_glyphs: u64,
    /// Whether the chunk is handed to the shaper: `false` for a stretch
    /// of text the font's plan cannot afford, which is laid out one
    /// glyph per character.
    pub shaped: bool,
}

/// Text shaper.
///
/// Shapes with rustybuzz when the `shaping` feature is on (the default).
/// Without it, each character maps to its glyph and advances by that
/// glyph's width: no ligatures, kerning or mark positioning.
pub struct Shaper {
    /// Font database for font fallback.
    #[cfg(feature = "system-fonts")]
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
        Self {
            #[cfg(feature = "system-fonts")]
            font_db: None,
        }
    }

    /// Create a shaper with a font database for fallback.
    #[cfg(feature = "system-fonts")]
    #[must_use]
    pub const fn with_font_db(font_db: Arc<fontdb::Database>) -> Self {
        Self {
            font_db: Some(font_db),
        }
    }

    /// Get the font database used for fallback, if any.
    #[cfg(feature = "system-fonts")]
    #[inline]
    #[must_use]
    pub const fn font_db(&self) -> Option<&Arc<fontdb::Database>> {
        self.font_db.as_ref()
    }

    /// Shape text with the given font.
    ///
    /// See [`Self::shape_with_budget`], which this calls with a budget
    /// [made for the text](ShapeBudget::for_text).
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
            &mut ShapeBudget::for_text(text),
        )
    }

    /// Shape text with the given font, charging `budget`.
    ///
    /// # Chunks
    ///
    /// What one shaping call can cost in the worst case depends on the
    /// font's shaping plan for the script and grows faster than linearly
    /// with the length of the text ([`ShapeCost`]). Text the plan cannot
    /// afford in one call ([`ShapeCost::affords`]), or longer than 256
    /// glyphs, is therefore shaped in chunks of about
    /// [`ShapeCost::chunk_target`] glyphs (some tens of characters; at
    /// most 255 glyphs in the scripts of the Indic shaper) ([`Self::chunks`] lists them), and the
    /// results are concatenated (in visual order, with clusters relative
    /// to the whole text). A chunk ends, in order of preference:
    ///
    /// 1. after a whitespace character;
    /// 2. between two grapheme clusters — not after a virama or a ZERO
    ///    WIDTH JOINER, unless more than eight clusters are joined that
    ///    way;
    /// 3. between two characters of a grapheme cluster the plan cannot
    ///    afford in one piece (hundreds of combining marks on one base).
    ///
    /// Nothing is shaped *across* a chunk boundary. At a boundary after
    /// whitespace that is kerning against the space; inside an unbroken
    /// run longer than a chunk it is joining, ligatures, kerning and mark
    /// attachment between the two characters at the cut, and for
    /// right-to-left or bidirectional text the caller's own segmentation
    /// still applies (each call shapes one run in one direction). The
    /// script is determined once for the whole text. A stretch of text no
    /// part of which the plan affords — characters the font can turn into
    /// more glyphs than the plan's limits allow — and U+070F SYRIAC
    /// ABBREVIATION MARK (which the shaper stretches by repeating glyphs)
    /// are chunks of their own that are not shaped.
    ///
    /// Each chunk is charged to `budget` before it is shaped; a chunk the
    /// budget does not cover, or that the plan cannot afford at all, is
    /// laid out without shaping (one glyph per character, `hmtx`
    /// advances) while the others still are
    /// ([`ShapeBudget::was_exceeded`] tells). With a
    /// [trusted](crate::Typeface::set_trusted) typeface nothing is
    /// charged to `budget`.
    ///
    /// # Refusal
    ///
    /// Returns `None` — callers then lay the whole text out through
    /// `cmap` and `hmtx` alone — when:
    ///
    /// - the typeface has no font data, or its shaping tables are over
    ///   budget or malformed ([`crate::Typeface::layout_budget`]);
    /// - the plan for the script cannot be shaped within bounds
    ///   ([`ShapeCost::refusal`]);
    /// - any glyph of the font has an unbounded outline, or the font's
    ///   metric variations are too expensive to evaluate per glyph;
    /// - the shaper panics on a chunk of the text.
    ///
    /// The `rustybuzz` face and the shaping plan are built once per
    /// typeface and reused. The face is not shown the font's colour and
    /// bitmap tables (`COLR`, `SVG `, `sbix`, `CBDT`, …) — the shaper
    /// would only consult them to measure glyph extents for fallback mark
    /// positioning, walking `COLR` paint graphs and scanning bitmap
    /// strikes without any budget, so those extents are taken from the
    /// glyph outlines instead — nor its variation tables: this crate
    /// shapes the default instance, whose deltas are all zero.
    #[cfg(feature = "shaping")]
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
        typeface.font_data()?;

        // A font with any unbounded glyph outline is not handed to the
        // shaper at all, nor is a variable font whose advance /
        // positioning deltas are too expensive to evaluate per glyph
        // (see `Typeface::has_costly_metric_variations`). (The shaping
        // face has no variation tables and reads no outlines, so neither
        // could cost the shaper anything; such a font is simply not
        // trusted with it.)
        if typeface.has_unbounded_glyph_outlines() || typeface.has_costly_metric_variations() {
            return None;
        }

        let rb_script = resolve_script(text, script);
        let rb_language = language.and_then(|lang| lang.0.parse::<rustybuzz::Language>().ok());
        let (cost, chunks) = Self::plan_chunks(text, typeface, rb_script, rb_language.is_some())?;
        let face = typeface.shaping_face()?;
        let plan = typeface.shaping_plan(direction, rb_script, rb_language.as_ref())?;

        let scale = font.size() / skia_rs_core::cast::scalar_from_i32(face.units_per_em());
        let scale_x = scale * font.scale_x();
        let bold = font.embolden_extra() * font.scale_x();
        let mut glyph_budget = font.work_budget_for(text);
        // Shaping with a trusted typeface is not charged to any budget.
        let mut unlimited = ShapeBudget::unlimited();
        let budget = if typeface.is_trusted() {
            &mut unlimited
        } else {
            budget
        };
        let mut pieces: Vec<Vec<ShapedGlyph>> = Vec::new();
        for chunk in chunks {
            let piece = &text[chunk.start..chunk.end];
            let base = u32::try_from(chunk.start).unwrap_or(u32::MAX);
            if !(chunk.shapeable && budget.charge(cost.chunk_work(chunk.units, chunk.glyphs))) {
                pieces.push(unshaped_glyphs(
                    piece,
                    base,
                    font,
                    direction,
                    &mut glyph_budget,
                ));
                continue;
            }
            // The shaper has a few release-mode panics of its own on
            // inputs the pre-flight analysis cannot rule out (see
            // `crate::layout_budget`); a panic in there means "cannot
            // shape this text", not a crashed caller.
            let output = crate::typeface::guard_parser(|| {
                Some(Self::shape_chunk(
                    face,
                    &plan,
                    piece,
                    direction,
                    rb_script,
                    rb_language.as_ref(),
                ))
            })?;
            #[cfg(test)]
            assert_within_bound(output.len(), chunk.glyphs);
            // Backstop: the chunk was budgeted for at most `chunk.glyphs`
            // glyphs. If the shaper returned more, the cost model missed
            // something; lay this chunk out unshaped instead of handing
            // on a buffer nothing accounted for.
            if u64::try_from(output.len()).unwrap_or(u64::MAX) > chunk.glyphs {
                pieces.push(unshaped_glyphs(
                    piece,
                    base,
                    font,
                    direction,
                    &mut glyph_budget,
                ));
                continue;
            }
            pieces.push(
                output
                    .glyph_infos()
                    .iter()
                    .zip(output.glyph_positions())
                    .map(|(info, pos)| ShapedGlyph {
                        glyph_id: GlyphId(u16::try_from(info.glyph_id).unwrap_or(u16::MAX)),
                        cluster: info.cluster.saturating_add(base),
                        // Matches SkShaper_harfbuzz.cpp:
                        //   SkScalarFromHBPosX = +(1/65536) * getScaleX()
                        //   SkScalarFromHBPosY = -(1/65536) // y-up to y-down
                        // rustybuzz returns unscaled font units, so the
                        // x conversion multiplies by `scale_x` and the y
                        // conversion is negated.
                        // An emboldened font advances further by its
                        // extra stroke width wherever it advances at
                        // all, as `Font::glyph_advance` does (Skia's
                        // shaper takes its advances from the font).
                        x_advance: skia_rs_core::cast::scalar_from_i32(pos.x_advance)
                            .mul_add(scale_x, if pos.x_advance == 0 { 0.0 } else { bold }),
                        y_advance: -skia_rs_core::cast::scalar_from_i32(pos.y_advance) * scale,
                        x_offset: skia_rs_core::cast::scalar_from_i32(pos.x_offset) * scale_x,
                        y_offset: -skia_rs_core::cast::scalar_from_i32(pos.y_offset) * scale,
                    })
                    .collect(),
            );
        }

        // Each chunk comes back in visual order; so must the run.
        if direction == TextDirection::Rtl {
            pieces.reverse();
        }
        let glyphs: Vec<ShapedGlyph> = pieces.into_iter().flatten().collect();
        // `+ 0.0`: an empty sum is -0.0.
        let width = glyphs.iter().map(|g| g.x_advance).sum::<Scalar>() + 0.0;

        Some(vec![ShapedRun {
            glyphs,
            font: font.clone(),
            start: 0,
            end: text.len(),
            width,
        }])
    }

    /// Lay text out with the given font, one glyph per character.
    ///
    /// Without the `shaping` feature there is no shaper: each character
    /// maps to its glyph through `cmap` and advances by that glyph's width
    /// (no ligatures, kerning or mark positioning), in visual order for
    /// `direction`. Glyph advances are charged to the font's
    /// [work budget](Font::work_budget_for) as in the unshaped chunks of
    /// the shaping build; `budget` is not charged, since nothing is shaped.
    ///
    /// Returns `None` for the fonts the shaping build refuses whatever
    /// the text: a typeface without font data, one with an unbounded glyph
    /// outline, and one whose metric variations are too expensive to
    /// evaluate per glyph.
    #[cfg(not(feature = "shaping"))]
    #[must_use]
    pub fn shape_with_budget(
        &self,
        text: &str,
        font: &Font,
        direction: TextDirection,
        _script: Script,
        _language: Option<&Language>,
        _budget: &mut ShapeBudget,
    ) -> Option<Vec<ShapedRun>> {
        let typeface = font.typeface()?;
        typeface.font_data()?;
        if typeface.has_unbounded_glyph_outlines() || typeface.has_costly_metric_variations() {
            return None;
        }
        let mut glyph_budget = font.work_budget_for(text);
        let glyphs = unshaped_glyphs(text, 0, font, direction, &mut glyph_budget);
        // `+ 0.0`: an empty sum is -0.0.
        let width = glyphs.iter().map(|g| g.x_advance).sum::<Scalar>() + 0.0;
        Some(vec![ShapedRun {
            glyphs,
            font: font.clone(),
            start: 0,
            end: text.len(),
            width,
        }])
    }

    /// The chunks [`Self::shape`] hands to the shaper. Without the
    /// `shaping` feature nothing is shaped, so this is always `None`.
    #[cfg(not(feature = "shaping"))]
    #[must_use]
    pub const fn chunks(
        &self,
        _text: &str,
        _font: &Font,
        _script: Script,
        _language: Option<&Language>,
    ) -> Option<Vec<ShapeChunk>> {
        None
    }

    /// The cost of the plan for `script` and the chunks `text` is shaped
    /// in; `None` when the plan is refused.
    #[cfg(feature = "shaping")]
    fn plan_chunks(
        text: &str,
        typeface: &crate::Typeface,
        script: Option<rustybuzz::Script>,
        any_language: bool,
    ) -> Option<(ShapeCost, Vec<Chunk>)> {
        let (cost, sizes) =
            typeface.plan_cost(script.map(|script| script.tag().to_bytes()), any_language);
        if cost.refusal().is_some() {
            return None;
        }
        let costs = glyph_bounds(text, cost.growth, sizes.as_deref(), typeface);
        let chunks = chunk_text(text, &costs, &cost);
        Some((cost, chunks))
    }

    /// The chunks [`Self::shape`] hands to the shaper one by one for
    /// this text, font, script and language (see
    /// [`Self::shape_with_budget`] for where a text is cut and what is
    /// lost at a cut). `None` when the font is not shaped at all.
    #[cfg(feature = "shaping")]
    #[must_use]
    pub fn chunks(
        &self,
        text: &str,
        font: &Font,
        script: Script,
        language: Option<&Language>,
    ) -> Option<Vec<ShapeChunk>> {
        let typeface = font.typeface()?;
        typeface.font_data()?;
        if typeface.has_unbounded_glyph_outlines() || typeface.has_costly_metric_variations() {
            return None;
        }
        let any_language =
            language.is_some_and(|lang| lang.0.parse::<rustybuzz::Language>().is_ok());
        let (_, chunks) =
            Self::plan_chunks(text, typeface, resolve_script(text, script), any_language)?;
        Some(
            chunks
                .into_iter()
                .map(|chunk| ShapeChunk {
                    range: chunk.start..chunk.end,
                    units: chunk.units,
                    max_glyphs: chunk.glyphs,
                    shaped: chunk.shapeable,
                })
                .collect(),
        )
    }

    /// One `rustybuzz` call: `text` with the plan built for exactly this
    /// direction, script and language.
    #[cfg(feature = "shaping")]
    fn shape_chunk(
        face: &rustybuzz::Face<'_>,
        plan: &rustybuzz::ShapePlan,
        text: &str,
        direction: TextDirection,
        script: Option<rustybuzz::Script>,
        language: Option<&rustybuzz::Language>,
    ) -> rustybuzz::GlyphBuffer {
        let mut buffer = rustybuzz::UnicodeBuffer::new();
        buffer.push_str(text);
        buffer.set_direction(rb_direction(direction));
        // The script was resolved for the whole text, the way the shaper
        // itself would guess it; a text without any script leaves it
        // unset, as the plan has it.
        if let Some(script) = script {
            buffer.set_script(script);
        }
        if let Some(language) = language {
            buffer.set_language(language.clone());
        }
        rustybuzz::shape_with_plan(face, plan, buffer)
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

/// In tests, every shaping call checks the cost model against what the
/// shaper returned: a chunk never comes back with more glyphs than it
/// was bounded at.
#[cfg(all(test, feature = "shaping"))]
fn assert_within_bound(glyphs: usize, bound: u64) {
    assert!(
        glyphs as u64 <= bound.max(1),
        "{glyphs} glyphs from a chunk bounded at {bound}"
    );
}

/// The `rustybuzz` direction for a text direction.
#[cfg(feature = "shaping")]
pub(crate) const fn rb_direction(direction: TextDirection) -> rustybuzz::Direction {
    match direction {
        TextDirection::Ltr => rustybuzz::Direction::LeftToRight,
        TextDirection::Rtl => rustybuzz::Direction::RightToLeft,
    }
}

/// `text` laid out without shaping: one glyph per character through
/// `cmap`, `hmtx` advances, clusters `base` plus the character's byte
/// offset, in visual order for `direction` — what the shaper returns for
/// a font without any shaping table.
fn unshaped_glyphs(
    text: &str,
    base: u32,
    font: &Font,
    direction: TextDirection,
    budget: &mut crate::GlyphWorkBudget,
) -> Vec<ShapedGlyph> {
    let mut glyphs: Vec<ShapedGlyph> = text
        .char_indices()
        .map(|(at, c)| {
            let glyph = font.char_to_glyph(c);
            ShapedGlyph {
                glyph_id: GlyphId(glyph),
                cluster: base.saturating_add(u32::try_from(at).unwrap_or(u32::MAX)),
                x_advance: font.glyph_advance_with_budget(glyph, budget),
                y_advance: 0.0,
                x_offset: 0.0,
                y_offset: 0.0,
            }
        })
        .collect();
    if direction == TextDirection::Rtl {
        glyphs.reverse();
    }
    glyphs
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
#[cfg(feature = "shaping")]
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

/// Whether `ch` forces a line break (UAX #14 classes `BK`, `CR`, `LF` and
/// `NL`): LINE FEED, VERTICAL TAB, FORM FEED, CARRIAGE RETURN, U+0085 NEXT
/// LINE, U+2028 LINE SEPARATOR and U+2029 PARAGRAPH SEPARATOR. A CARRIAGE
/// RETURN directly followed by a LINE FEED is one break, not two (see
/// [`is_crlf`]).
pub(crate) const fn is_hard_break(ch: char) -> bool {
    matches!(
        ch,
        '\n' | '\r' | '\u{0B}' | '\u{0C}' | '\u{85}' | '\u{2028}' | '\u{2029}'
    )
}

/// Whether `ch`, followed by `next`, is the CARRIAGE RETURN of a CR LF
/// pair: the pair is a single hard break, made by its LINE FEED.
pub(crate) fn is_crlf(ch: char, next: Option<char>) -> bool {
    ch == '\r' && next == Some('\n')
}

/// `text` as it is shaped when it is whitespace: a TAB has no glyph in
/// most fonts (it would be drawn as the missing-glyph box), so it is
/// shaped as a SPACE. Byte offsets are unchanged.
pub(crate) fn whitespace_for_shaping(text: &str) -> std::borrow::Cow<'_, str> {
    if text.contains('\t') {
        std::borrow::Cow::Owned(text.replace('\t', " "))
    } else {
        std::borrow::Cow::Borrowed(text)
    }
}

/// Token class used by [`ParagraphLayout::layout`]'s word wrapping.
#[derive(Clone, Copy, PartialEq, Eq)]
enum TokenKind {
    Word,
    Space,
    Newline,
}

const fn token_kind(ch: char) -> TokenKind {
    if is_hard_break(ch) {
        TokenKind::Newline
    } else if is_break_space(ch) {
        TokenKind::Space
    } else {
        TokenKind::Word
    }
}

/// Split `text` into maximal word / whitespace tokens plus one token per
/// hard line break ([`is_hard_break`]; CR LF is one token), as
/// `(kind, byte_start, byte_end)`.
fn tokenize(text: &str) -> Vec<(TokenKind, usize, usize)> {
    let mut tokens = Vec::new();
    let mut start = 0usize;
    let mut current: Option<TokenKind> = None;
    let mut after_cr = false;
    for (i, ch) in text.char_indices() {
        let kind = token_kind(ch);
        // The LINE FEED of a CR LF pair extends the CARRIAGE RETURN's
        // token instead of starting a second break.
        let joins_cr = after_cr && ch == '\n';
        after_cr = ch == '\r';
        if joins_cr {
            continue;
        }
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
    /// a line of its own — unlike [`crate::Paragraph`], this simple layout
    /// never breaks inside a word) and at every hard line break: `\n`,
    /// `\r\n` (one break), `\r`, VERTICAL TAB, FORM FEED, U+0085, U+2028
    /// and U+2029. A line exists after every hard break, also when only
    /// whitespace (or nothing) follows it. A TAB is whitespace and is
    /// shaped as a SPACE. Whitespace never forces a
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
    /// shaping tables over budget; see
    /// [`Shaper::shape_with_budget`]) — never because the text is long:
    /// the words share one [`ShapeBudget`] made
    /// [for the text](ShapeBudget::for_text), and a word longer than the
    /// font's plan allows in one shaping call is shaped in chunks.
    #[must_use]
    pub fn layout(text: &str, font: &Font, max_width: Scalar, shaper: &Shaper) -> Option<Self> {
        // One budget for every word of the paragraph.
        let mut budget = ShapeBudget::for_text(text);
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
        // A hard break opens a line that exists even when nothing but
        // whitespace follows it.
        let mut after_hard_break = false;

        // Shaping an empty string validates the font even when there are
        // no tokens, preserving the `None` result for dataless typefaces.
        let mut empty =
            shaper.shape_with_budget("", font, direction, Script::COMMON, None, &mut budget)?;

        for (kind, start, end) in tokenize(text) {
            if kind == TokenKind::Newline {
                after_hard_break = true;
                strip_trailing_space(&mut current_line);
                lines.push(std::mem::replace(&mut current_line, new_line()));
                continue;
            }

            let token = if kind == TokenKind::Space {
                whitespace_for_shaping(&text[start..end])
            } else {
                std::borrow::Cow::Borrowed(&text[start..end])
            };
            let token: &str = &token;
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
        if !current_line.runs.is_empty() || after_hard_break {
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

    /// `a`..`d` (400 units each) and SPACE (250), 1000 units per em.
    fn layout_font(size: Scalar) -> Font {
        use crate::test_fonts::{metrics_font, triangle_outline};
        let glyphs = vec![triangle_outline(); 6];
        let chars: Vec<(u32, u16)> = [' ', 'a', 'b', 'c', 'd']
            .iter()
            .zip(1u16..)
            .map(|(&c, glyph)| (u32::from(c), glyph))
            .collect();
        let data = metrics_font(&glyphs, &[500, 250, 400, 400, 400, 400], &chars);
        Font::new(
            std::sync::Arc::new(crate::Typeface::from_data(data).expect("font")),
            size,
        )
    }

    fn layout_lines(text: &str, width: Scalar) -> Vec<String> {
        let layout = ParagraphLayout::layout(text, &layout_font(10.0), width, &Shaper::new())
            .expect("layout");
        let line_height = layout_font(10.0).spacing();
        let count = Scalar::from(u16::try_from(layout.lines.len()).expect("few lines"));
        assert!(line_height.mul_add(-count, layout.height).abs() < 1e-3);
        layout
            .lines
            .iter()
            .map(|line| line.runs.iter().map(|r| &text[r.start..r.end]).collect())
            .collect()
    }

    #[test]
    fn simple_layout_keeps_the_line_after_a_newline_followed_by_whitespace() {
        assert_eq!(layout_lines("a\n", 100.0), vec!["a", ""]);
        // Regression: the trailing space made the last line disappear.
        assert_eq!(layout_lines("a\n ", 100.0), vec!["a", ""]);
        assert_eq!(layout_lines("a\n  \t ", 100.0), vec!["a", ""]);
        assert_eq!(layout_lines("a\n \nb ", 100.0), vec!["a", "", "b"]);
        assert_eq!(layout_lines(" ", 100.0), vec![""]);
        assert_eq!(layout_lines("", 100.0), vec![""]);
        // Without a hard break, whitespace alone opens no line.
        assert_eq!(layout_lines("a ", 100.0), vec!["a"]);
    }

    #[test]
    fn simple_layout_breaks_at_every_hard_line_break_and_treats_tab_as_space() {
        let text = "a\nb\r\nc\rd\u{0B}a\u{0C}b\u{85}c\u{2028}d\u{2029}a";
        assert_eq!(
            layout_lines(text, 100.0),
            vec!["a", "b", "c", "d", "a", "b", "c", "d", "a"]
        );
        assert_eq!(layout_lines("a\r\n", 100.0), vec!["a", ""]);
        let tokens: Vec<&str> = tokenize("a\r\n\rb")
            .iter()
            .map(|&(_, start, end)| &"a\r\n\rb"[start..end])
            .collect();
        assert_eq!(tokens, vec!["a", "\r\n", "\r", "b"]);

        // "a\tb": 4 + 2.5 + 4 px, the tab drawn as the space glyph.
        let font = layout_font(10.0);
        let layout = ParagraphLayout::layout("a\tb", &font, 100.0, &Shaper::new()).expect("layout");
        assert_eq!(layout.lines.len(), 1);
        assert_eq!(layout.lines[0].width, 10.5);
        assert_eq!(
            layout.lines[0].runs[1].glyphs[0].glyph_id,
            GlyphId(font.char_to_glyph(' '))
        );
        // The tab is a break opportunity: "aa\tbb" is 8 + 2.5 + 8.
        assert_eq!(layout_lines("aa\tbb", 12.0), vec!["aa", "bb"]);
    }

    #[test]
    fn an_empty_run_has_width_positive_zero() {
        let runs = Shaper::new()
            .shape(
                "",
                &layout_font(10.0),
                TextDirection::Ltr,
                Script::COMMON,
                None,
            )
            .expect("runs");
        assert_eq!(runs[0].width, 0.0);
        assert!(runs[0].width.is_sign_positive());
    }
}
