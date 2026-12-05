//! Typeface (font face) abstraction.
//!
//! A typeface represents a specific font file or font family member.

use crate::admission::{Capabilities, SvgIndex};
use crate::cff_budget::CffBudget;
use crate::glyph_budget::{ColrBudget, GlyfBudget};
use crate::layout_budget::{LayoutBudget, LayoutModel, PlanKey, ShapeCost};
use crate::sfnt::TableDirectory;
use std::collections::HashMap;
use std::sync::{Arc, Mutex, OnceLock};

/// Font weight (100-900).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct FontWeight(pub u16);

impl FontWeight {
    /// Invisible weight.
    pub const INVISIBLE: Self = Self(0);
    /// Thin weight (100).
    pub const THIN: Self = Self(100);
    /// Extra-light weight (200).
    pub const EXTRA_LIGHT: Self = Self(200);
    /// Light weight (300).
    pub const LIGHT: Self = Self(300);
    /// Normal weight (400).
    pub const NORMAL: Self = Self(400);
    /// Medium weight (500).
    pub const MEDIUM: Self = Self(500);
    /// Semi-bold weight (600).
    pub const SEMI_BOLD: Self = Self(600);
    /// Bold weight (700).
    pub const BOLD: Self = Self(700);
    /// Extra-bold weight (800).
    pub const EXTRA_BOLD: Self = Self(800);
    /// Black weight (900).
    pub const BLACK: Self = Self(900);
    /// Extra-black weight (1000).
    pub const EXTRA_BLACK: Self = Self(1000);
}

impl Default for FontWeight {
    fn default() -> Self {
        Self::NORMAL
    }
}

/// Font width (condensed to expanded).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct FontWidth(pub u8);

impl FontWidth {
    /// Ultra-condensed (1).
    pub const ULTRA_CONDENSED: Self = Self(1);
    /// Extra-condensed (2).
    pub const EXTRA_CONDENSED: Self = Self(2);
    /// Condensed (3).
    pub const CONDENSED: Self = Self(3);
    /// Semi-condensed (4).
    pub const SEMI_CONDENSED: Self = Self(4);
    /// Normal (5).
    pub const NORMAL: Self = Self(5);
    /// Semi-expanded (6).
    pub const SEMI_EXPANDED: Self = Self(6);
    /// Expanded (7).
    pub const EXPANDED: Self = Self(7);
    /// Extra-expanded (8).
    pub const EXTRA_EXPANDED: Self = Self(8);
    /// Ultra-expanded (9).
    pub const ULTRA_EXPANDED: Self = Self(9);
}

impl Default for FontWidth {
    fn default() -> Self {
        Self::NORMAL
    }
}

/// Font slant (upright, italic, oblique).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[repr(u8)]
pub enum FontSlant {
    /// Upright (roman).
    #[default]
    Upright = 0,
    /// Italic.
    Italic,
    /// Oblique.
    Oblique,
}

/// Cached parsed metrics and metadata from a TrueType/OpenType font.
///
/// This avoids re-reading the font tables for every metrics query.
#[derive(Debug, Clone)]
struct ParsedTypeface {
    units_per_em: u16,
    ascender: i16,
    descender: i16,
    line_gap: i16,
    cap_height: Option<i16>,
    x_height: Option<i16>,
    italic_angle: f32,
    is_monospaced: bool,
    bbox: (i16, i16, i16, i16), // xmin, ymin, xmax, ymax
    underline_position: Option<i16>,
    underline_thickness: Option<i16>,
    strikeout_position: Option<i16>,
    strikeout_thickness: Option<i16>,
    avg_char_width: Option<i16>,
}

/// Read `xAvgCharWidth` from a raw `OS/2` table blob.
///
/// `xAvgCharWidth` is the first field after the `version` u16, i.e. a
/// signed big-endian i16 at byte offset 2. Returns `None` when the table
/// is too short to contain it (guarding truncated/malformed tables), so
/// callers fall back to a bbox-derived estimate. ttf-parser does not
/// surface this field, hence the manual offset read.
#[inline]
const fn os2_avg_char_width(table: &[u8]) -> Option<i16> {
    if table.len() >= 4 {
        Some(i16::from_be_bytes([table[2], table[3]]))
    } else {
        None
    }
}

/// Raw font metrics extracted from OpenType/TrueType tables.
///
/// These values are in font design units, not scaled to a specific size.
/// Consumers (e.g., PDF font descriptors) can use this to avoid re-parsing
/// the font with `ttf_parser`.
#[derive(Debug, Clone, Copy)]
pub struct RawFontMetrics {
    /// Units per EM (typically 1000 or 2048).
    pub units_per_em: u16,
    /// Typographic ascender (distance above baseline, positive = up).
    pub ascender: i16,
    /// Typographic descender (distance below baseline, negative = down).
    pub descender: i16,
    /// Typographic line gap (additional spacing between lines).
    pub line_gap: i16,
    /// Cap height (height of uppercase letters), if present in OS/2 table.
    pub cap_height: Option<i16>,
    /// x-height (height of lowercase 'x'), if present in OS/2 table.
    pub x_height: Option<i16>,
    /// Italic angle in degrees (0 = upright, positive = clockwise slant).
    pub italic_angle: f32,
    /// Whether this is a monospaced font (from post table).
    pub is_monospaced: bool,
    /// Global bounding box: (xmin, ymin, xmax, ymax) in font units.
    pub bbox: (i16, i16, i16, i16),
    /// Underline center position (font units, positive = above baseline).
    /// From the `post` table.
    pub underline_position: Option<i16>,
    /// Underline stroke thickness (font units). From the `post` table.
    pub underline_thickness: Option<i16>,
    /// Strikeout center position (font units). From the OS/2 table.
    pub strikeout_position: Option<i16>,
    /// Strikeout stroke thickness (font units). From the OS/2 table.
    pub strikeout_thickness: Option<i16>,
    /// Average character advance width (font units), from OS/2
    /// `xAvgCharWidth`. `None` when the font has no OS/2 table.
    pub avg_char_width: Option<i16>,
}

/// Font style combining weight, width, and slant.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct FontStyle {
    /// Weight.
    pub weight: FontWeight,
    /// Width.
    pub width: FontWidth,
    /// Slant.
    pub slant: FontSlant,
}

impl FontStyle {
    /// Normal style.
    pub const NORMAL: Self = Self {
        weight: FontWeight::NORMAL,
        width: FontWidth::NORMAL,
        slant: FontSlant::Upright,
    };

    /// Bold style.
    pub const BOLD: Self = Self {
        weight: FontWeight::BOLD,
        width: FontWidth::NORMAL,
        slant: FontSlant::Upright,
    };

    /// Italic style.
    pub const ITALIC: Self = Self {
        weight: FontWeight::NORMAL,
        width: FontWidth::NORMAL,
        slant: FontSlant::Italic,
    };

    /// Bold italic style.
    pub const BOLD_ITALIC: Self = Self {
        weight: FontWeight::BOLD,
        width: FontWidth::NORMAL,
        slant: FontSlant::Italic,
    };

    /// Create a new font style.
    #[must_use]
    pub const fn new(weight: FontWeight, width: FontWidth, slant: FontSlant) -> Self {
        Self {
            weight,
            width,
            slant,
        }
    }
}

/// A typeface (font face) represents a specific font.
///
/// Corresponds to Skia's `SkTypeface`.
#[derive(Debug, Clone)]
pub struct Typeface {
    /// Font family name.
    family_name: String,
    /// Font style.
    style: FontStyle,
    /// Unique ID.
    id: u32,
    /// Units per EM.
    units_per_em: u16,
    /// Number of glyphs.
    glyph_count: u16,
    /// Index of this face within its font collection (0 for plain fonts).
    face_index: u32,
    /// The font data, its parsed face and everything derived from them;
    /// shared by every clone of the typeface. `None` for the dataless
    /// default typeface.
    shared: Option<Arc<FaceShared>>,
    /// The caller vouches for the font ([`Typeface::set_trusted`]).
    /// Shared by the clones of this handle, not by every typeface made
    /// from the same parsed data (see [`Typeface::system_default`]).
    trusted: Arc<std::sync::atomic::AtomicBool>,
}

/// One `cmap` subtable this crate maps characters through.
#[derive(Clone, Copy)]
enum CmapLookup<'a> {
    /// Any format `ttf-parser` looks up in (at most) logarithmic time:
    /// formats 0, 2, 6 and 10 index an array, formats 4 and 12 bisect
    /// their segments.
    Parser(ttf_parser::cmap::Subtable<'a>),
    /// A format 13 subtable whose groups were verified to be sorted and
    /// disjoint: the raw 12-byte `{ startCharCode, endCharCode, glyphID }`
    /// groups, binary-searched here because the parser scans them
    /// linearly on every lookup.
    SortedFormat13(&'a [u8]),
}

impl CmapLookup<'_> {
    /// `cmap::Subtable::glyph_index`, with identical results. `probes`
    /// counts the groups a format 13 search looked at.
    fn glyph_index(&self, code_point: u32, probes: &mut u32) -> Option<u16> {
        match self {
            Self::Parser(subtable) => subtable.glyph_index(code_point).map(|g| g.0),
            Self::SortedFormat13(groups) => {
                let field = |group: usize, at: usize| {
                    let b = &groups[group * 12 + at..group * 12 + at + 4];
                    u32::from_be_bytes([b[0], b[1], b[2], b[3]])
                };
                let count = groups.len() / 12;
                // First group that does not end before the code point.
                let (mut lo, mut hi) = (0usize, count);
                while lo < hi {
                    *probes += 1;
                    let mid = lo + (hi - lo) / 2;
                    if field(mid, 4) < code_point {
                        lo = mid + 1;
                    } else {
                        hi = mid;
                    }
                }
                if lo < count && field(lo, 0) <= code_point {
                    // The parser gives up on a glyph id over 16 bits.
                    u16::try_from(field(lo, 8)).ok()
                } else {
                    None
                }
            }
        }
    }
}

/// The parsed view of one face: everything that borrows the font bytes.
struct ParsedFace<'a> {
    /// The table directory every table lookup goes through.
    tables: TableDirectory<'a>,
    /// The face, parsed once from `tables`.
    face: ttf_parser::Face<'a>,
    /// The Unicode `cmap` subtables, in table order without repeats:
    /// what `ttf_parser::Face::glyph_index` consults for a character.
    cmap: Vec<CmapLookup<'a>>,
    /// Capabilities left enabled by the admission checks.
    capabilities: Capabilities,
}

/// Font file bytes shared with whoever supplied them, such as a memory map
/// or an embedder's font cache, so that a typeface does not copy them.
///
/// A typeface calls `as_ref` once, when it is created, and validates and
/// parses the slice it gets; every later use of the bytes goes through
/// that slice. The bytes behind it must not change while the typeface
/// lives (for a memory map: the file must not be modified).
pub type FontBytes = Arc<dyn AsRef<[u8]> + Send + Sync>;

self_cell::self_cell!(
    /// The font bytes together with the face parsed from them.
    struct FaceCell {
        owner: FontBytes,
        #[covariant]
        dependent: ParsedFace,
    }
);

/// A `rustybuzz` face borrowing the font bytes.
#[cfg(feature = "shaping")]
type ShapingFace<'a> = rustybuzz::Face<'a>;

/// What the shaping face borrows: the font bytes and, when the font's
/// `GSUB` or `GPOS` lists an `stch` feature, a copy of that table without
/// it.
#[cfg(feature = "shaping")]
struct ShapingOwner {
    /// The font bytes.
    data: FontBytes,
    /// `GSUB` with every `stch` feature record renamed, if it had any.
    gsub_without_stch: Option<Vec<u8>>,
    /// `GPOS` with every `stch` feature record renamed, if it had any.
    gpos_without_stch: Option<Vec<u8>>,
}

/// The bytes of a `GSUB` / `GPOS` table as the shaper is shown them:
/// [`layout_without_stch`] where that changes anything.
///
/// The cost analysis ([`crate::layout_budget`]) and the shaping face must
/// read the same bytes — a font can lay its tables out so that the one
/// renamed byte is also part of another structure — so both go through
/// this function.
pub(crate) fn shaper_layout_table(table: &[u8]) -> std::borrow::Cow<'_, [u8]> {
    layout_without_stch(table).map_or(std::borrow::Cow::Borrowed(table), std::borrow::Cow::Owned)
}

#[cfg(feature = "shaping")]
self_cell::self_cell!(
    /// The font bytes together with the shaping face built from them.
    struct ShapingCell {
        owner: ShapingOwner,
        #[covariant]
        dependent: ShapingFace,
    }
);

/// The tag `stch` feature records are renamed to in the shaper's copy of
/// `GSUB`. It sorts where `stch` does, so the feature list stays ordered,
/// and no shaper asks for it.
const HIDDEN_STCH_TAG: [u8; 4] = *b"stcg";

/// A copy of the `GSUB` / `GPOS` table `gsub` in which no feature is tagged `stch`, or `None` when
/// the table has no such feature (or its feature list cannot be read, in
/// which case the shaper cannot read it either).
///
/// The Arabic shaper's *stretch* step repeats `stch`-substituted glyphs
/// until they fill their cluster's advance — a count taken from `hmtx`,
/// not from any substitution, so a font can make one character into
/// tens of thousands of glyphs (and trip an indexing panic in the
/// shaper). The step only runs when the shaping plan found an `stch`
/// feature in `GSUB` (`ot_shaper_arabic.rs`: `has_stch` is the plan's
/// mask for that tag, and `record_stch` returns early without it, so the
/// buffer flag `apply_stch` requires is never set). The mask is collected
/// from both layout tables (`ot_map.rs`), so the records are renamed in
/// `GSUB` and in `GPOS`; that disables the step by construction. Its one legitimate use is
/// stretching U+070F SYRIAC ABBREVIATION MARK, which is not shaped here.
pub(crate) fn layout_without_stch(gsub: &[u8]) -> Option<Vec<u8>> {
    let feature_list = usize::from(u16::from_be_bytes([*gsub.get(6)?, *gsub.get(7)?]));
    let count = usize::from(u16::from_be_bytes([
        *gsub.get(feature_list)?,
        *gsub.get(feature_list.checked_add(1)?)?,
    ]));
    let records = feature_list.checked_add(2)?;
    let mut patched: Option<Vec<u8>> = None;
    for i in 0..count {
        let at = records.checked_add(i.checked_mul(6)?)?;
        let Some(tag) = gsub.get(at..at.checked_add(4)?) else {
            break;
        };
        if tag == b"stch" {
            patched.get_or_insert_with(|| gsub.to_vec())[at..at + 4]
                .copy_from_slice(&HIDDEN_STCH_TAG);
        }
    }
    patched
}

/// The cost of a plan, and per glyph id how many glyphs it can become
/// under the plan's substitutions (`None`: none grows).
pub(crate) type PlanCost = (ShapeCost, Option<Arc<[u8]>>);

/// What a shaping plan is built for: right-to-left, the script's
/// ISO 15924 tag, the language.
#[cfg(feature = "shaping")]
type PlanId = (bool, Option<[u8; 4]>, Option<String>);

/// Shaping plans one typeface memoises: one per direction, script and
/// language shaped with it. A plan is some kilobytes; texts in more
/// combinations than this build theirs per call.
const MAX_CACHED_SHAPE_PLANS: usize = 64;

/// One memoised glyph outline, in font units.
#[derive(Debug)]
pub(crate) struct CachedOutline {
    /// The parser's bounding box; `None` when the glyph has no outline.
    pub bbox: Option<ttf_parser::Rect>,
    /// The outline segments (empty when the glyph has no outline or more
    /// than `MAX_OUTLINE_OPS` of them).
    pub ops: Vec<OutlineOp>,
    /// The outline was cut off at the hard segment cap.
    pub truncated: bool,
}

/// One outline segment in font units, as `ttf-parser` reports it.
#[derive(Debug, Clone, Copy)]
pub(crate) enum OutlineOp {
    /// Start a contour.
    Move(f32, f32),
    /// Straight segment.
    Line(f32, f32),
    /// Quadratic curve: control point, end point.
    Quad(f32, f32, f32, f32),
    /// Cubic curve: two control points, end point.
    Cubic(f32, f32, f32, f32, f32, f32),
    /// Close the contour.
    Close,
}

/// Hard cap on the number of segments of one glyph outline (the same
/// backstop as `font::MAX_OUTLINE_OPS`).
const MAX_OUTLINE_SEGMENTS: usize = 1 << 20;

/// Total number of outline segments one typeface memoises
/// ([`Typeface::outline`]); about 28 bytes each.
const MAX_CACHED_OUTLINE_OPS: usize = 1 << 19;

/// Memoised glyph outlines of one typeface.
#[derive(Default)]
struct OutlineCache {
    glyphs: HashMap<u16, Arc<CachedOutline>>,
    /// Segments held by `glyphs`.
    ops: usize,
}

/// The font bytes of a typeface and everything computed from them.
struct FaceShared {
    cell: FaceCell,
    /// Cached parsed metadata (initialized on first access).
    parsed: OnceLock<Option<ParsedTypeface>>,
    /// Cached composite-glyph expansion budget (`None` without `glyf`).
    glyf_budget: OnceLock<Option<GlyfBudget>>,
    /// Cached `COLR` paint-graph budget (`None` without `COLR`).
    colr_budget: OnceLock<Option<ColrBudget>>,
    /// Cached charstring budget (`None` without `CFF `/`CFF2`).
    cff_budget: OnceLock<Option<CffBudget>>,
    /// Cached answer of [`Typeface::has_costly_metric_variations`].
    costly_metric_variations: OnceLock<bool>,
    /// Cached `SVG ` document index (`None` without a usable table).
    svg_index: OnceLock<Option<SvgIndex>>,
    /// Cached layout-table budget (see [`Typeface::layout_budget`]) and
    /// what the per-plan cost model keeps of the tables.
    layout_budget: OnceLock<(LayoutBudget, LayoutModel)>,
    /// Memoised per-plan shaping costs ([`Typeface::shape_cost`]).
    shape_costs: Mutex<HashMap<PlanKey, PlanCost>>,
    /// The `cmap` subtable the shaper maps characters through
    /// ([`Typeface::shaping_glyph`]).
    #[cfg(feature = "shaping")]
    shaping_cmap: OnceLock<Option<u16>>,
    /// Memoised shaping plans ([`Typeface::shaping_plan`]), at most
    /// [`MAX_CACHED_SHAPE_PLANS`].
    #[cfg(feature = "shaping")]
    shape_plans: Mutex<HashMap<PlanId, Arc<rustybuzz::ShapePlan>>>,
    /// The shaping face, built on first use (`None` when the layout
    /// tables are over budget or the face cannot be built).
    #[cfg(feature = "shaping")]
    shaping: OnceLock<Option<ShapingCell>>,
    /// Memoised glyph outlines.
    outlines: Mutex<OutlineCache>,
    /// Memoised advances of a variable font without `HVAR`, whose
    /// advances come out of the glyph's `gvar` data.
    varied_advances: Mutex<HashMap<u16, Option<u16>>>,
}

impl std::fmt::Debug for FaceShared {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FaceShared")
            .field(
                "data_len",
                &self.cell.borrow_dependent().tables.data().len(),
            )
            .finish_non_exhaustive()
    }
}

/// Largest font file handed to the parsers. Every offset in the format is
/// 32-bit; keeping the data under 2 GiB keeps `offset + length` of any
/// in-bounds read below `u32::MAX`, which the parser asserts on.
const MAX_FONT_DATA_LEN: usize = i32::MAX as usize;

/// Size of the fixed part of an sfnt / `ttcf` header.
const FONT_HEADER_LEN: usize = 12;

fn be_u32_at(data: &[u8], at: usize) -> Option<u32> {
    let b = data.get(at..at.checked_add(4)?)?;
    Some(u32::from_be_bytes([b[0], b[1], b[2], b[3]]))
}

/// Number of faces in `data` — 1 for a plain font — after validating the
/// container structure without calling any font parser.
///
/// For a TrueType collection (`ttcf`) the header-declared face count is
/// attacker-controlled: `ttf-parser` multiplies it by four and asserts
/// (in builds with debug assertions) that the product fits the file, so a
/// 17-byte file with a huge count panics instead of failing to parse.
/// This checks that the whole offset table lies inside the data and that
/// every face offset points past the offset table at a complete sfnt
/// header that is not itself a collection.
///
/// Returns `None` for data that is too short, too large, or a malformed
/// collection.
#[must_use]
pub fn validated_face_count(data: &[u8]) -> Option<u32> {
    if data.len() < FONT_HEADER_LEN || data.len() > MAX_FONT_DATA_LEN {
        return None;
    }
    if &data[0..4] != b"ttcf" {
        return Some(1);
    }

    let len = u64::try_from(data.len()).ok()?;
    let count = u64::from(be_u32_at(data, 8)?);
    let table_end = 12 + count.checked_mul(4)?;
    if count == 0 || table_end > len {
        return None;
    }
    for i in 0..usize::try_from(count).ok()? {
        let offset = u64::from(be_u32_at(data, FONT_HEADER_LEN + i * 4)?);
        if offset < table_end || offset + 12 > len {
            return None;
        }
        let face = usize::try_from(offset).ok()?;
        if data.get(face..face + 4)? == b"ttcf" {
            return None;
        }
    }
    u32::try_from(count).ok()
}

/// Validate the container and that `index` names one of its faces.
fn validate_font_container(data: &[u8], index: u32) -> Option<()> {
    (index < validated_face_count(data)?).then_some(())
}

/// Run a closure that calls into `ttf-parser` / `rustybuzz`, turning a
/// panic inside those crates into `None`.
///
/// `ttf-parser` 0.24 guards its length arithmetic with `debug_assert!`
/// (`parser.rs`, `Stream::read_bytes`) at some forty sites that take a
/// 32-bit count or length from the file; in builds with debug assertions
/// a hostile table header panics there. The sites reached while a
/// typeface is constructed are covered by running construction under this
/// guard; the lazily parsed ones this crate reaches afterwards (colour
/// bitmap strikes, shaping tables) are wrapped individually. It is a last
/// resort: it has no effect when panics abort (`panic = "abort"`, or a
/// fuzzer's aborting panic hook).
pub(crate) fn guard_parser<R>(f: impl FnOnce() -> Option<R>) -> Option<R> {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(f))
        .ok()
        .flatten()
}

/// Process-wide source of typeface ids, shared by every constructor so
/// [`Typeface::unique_id`] really is unique (mirrors `SkTypeface`'s
/// `fUniqueID`). Ids start at 1.
static NEXT_TYPEFACE_ID: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(1);

#[inline]
fn next_typeface_id() -> u32 {
    NEXT_TYPEFACE_ID.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
}

/// How often the calling thread has parsed a face, built a shaping face
/// and compiled a shaping plan: what the tests of "once per typeface"
/// count.
#[cfg(test)]
pub(crate) mod counters {
    use std::cell::Cell;
    thread_local! {
        pub(crate) static FACE_PARSES: Cell<u32> = const { Cell::new(0) };
        pub(crate) static SHAPING_FACES: Cell<u32> = const { Cell::new(0) };
        pub(crate) static SHAPE_PLANS: Cell<u32> = const { Cell::new(0) };
    }
}

/// The slant of a face as Skia's `FreeType` font scanner
/// (`SkFontScanner_FreeType::scanFont`) reports it: oblique when
/// `OS/2.fsSelection` bit 9 is set (whatever the other bits), else
/// italic when `FreeType`'s italic style flag is — `fsSelection` bit 0,
/// or `head.macStyle` bit 1 for a face without a usable `OS/2` — else
/// upright. `post.italicAngle` plays no part (unlike in
/// `ttf_parser::Face::is_italic`).
fn font_slant(tables: &TableDirectory<'_>, face: &ttf_parser::Face<'_>) -> FontSlant {
    let be_u16 = |table: &[u8], at: usize| {
        table
            .get(at..at + 2)
            .map(|b| u16::from_be_bytes([b[0], b[1]]))
    };
    if face.tables().os2.is_some() {
        let fs_selection = tables
            .table(b"OS/2")
            .and_then(|os2| be_u16(os2, 62))
            .unwrap_or(0);
        if fs_selection & (1 << 9) != 0 {
            FontSlant::Oblique
        } else if fs_selection & 1 != 0 {
            FontSlant::Italic
        } else {
            FontSlant::Upright
        }
    } else if tables
        .table(b"head")
        .and_then(|head| be_u16(head, 44))
        .is_some_and(|mac_style| mac_style & 2 != 0)
    {
        FontSlant::Italic
    } else {
        FontSlant::Upright
    }
}

/// Parse face `index` of `data` after running the admission checks.
///
/// The parser never resolves a table itself: it is handed the slices the
/// [`TableDirectory`] resolved, minus the tables of disabled
/// capabilities.
fn parse_face(data: &[u8], index: u32) -> Option<ParsedFace<'_>> {
    #[cfg(test)]
    counters::FACE_PARSES.with(|count| count.set(count.get() + 1));
    let tables = TableDirectory::parse(data, index)?;
    let capabilities = crate::admission::admit(&tables)?;
    let face = ttf_parser::Face::from_raw_tables(visible_tables(&tables, capabilities)).ok()?;
    let cmap = unicode_cmap_lookups(&tables, &face);
    if cmap.len() > crate::admission::MAX_CMAP_UNICODE_SUBTABLES {
        return None;
    }
    Some(ParsedFace {
        tables,
        face,
        cmap,
        capabilities,
    })
}

/// The tables the parser is shown: everything the directory resolves,
/// minus the tables of capabilities the admission checks disabled.
fn visible_tables<'a>(
    tables: &TableDirectory<'a>,
    capabilities: Capabilities,
) -> ttf_parser::RawFaceTables<'a> {
    let mut raw = tables.raw_tables();
    if !capabilities.sbix {
        raw.sbix = None;
    }
    if !capabilities.bdat {
        raw.bdat = None;
        raw.bloc = None;
    }
    if !capabilities.ebdt {
        raw.ebdt = None;
        raw.eblc = None;
    }
    if !capabilities.cbdt {
        raw.cbdt = None;
        raw.cblc = None;
    }
    raw
}

/// The tables the *shaper* is shown: the visible tables minus every
/// colour, bitmap and variation table.
///
/// `rustybuzz` consults `sbix`, the bitmap strikes and `COLR` only to
/// measure glyph extents (fallback mark positioning), walking a `COLR`
/// v1 paint graph without any budget and scanning the bitmap tables per
/// glyph. Without them it measures the plain outline, whose cost this
/// crate bounds; substitution and positioning never read them.
///
/// One visible consequence: where the shaper falls back to positioning a
/// mark from glyph extents (no `GPOS` mark feature for the script) on a
/// glyph that only has colour or bitmap data, the offset is computed from
/// the plain outline's extents and can differ from what the shaper would
/// derive with those tables present.
#[cfg(feature = "shaping")]
fn shaping_tables<'a>(
    tables: &TableDirectory<'a>,
    capabilities: Capabilities,
) -> ttf_parser::RawFaceTables<'a> {
    let mut raw = visible_tables(tables, capabilities);
    raw.colr = None;
    raw.svg = None;
    raw.sbix = None;
    raw.bdat = None;
    raw.bloc = None;
    raw.ebdt = None;
    raw.eblc = None;
    raw.cbdt = None;
    raw.cblc = None;
    // No variation tables either. This crate never sets variation
    // coordinates, so every delta of the default instance is zero by
    // definition — but the shaper would still evaluate them: a `GDEF`
    // variation-store delta for every `GPOS` device table (`rustybuzz`
    // skips those only when the face has no variation coordinates, i.e.
    // no `fvar`), an `HVAR` delta or the glyph's whole `gvar` data for
    // every advance. Without `fvar` the face has no axes and none of that
    // code runs; `FeatureVariations` conditions are still evaluated, at
    // coordinate zero, exactly as with it.
    raw.fvar = None;
    raw.avar = None;
    raw.gvar = None;
    raw.hvar = None;
    raw.vvar = None;
    raw.mvar = None;
    raw
}

/// The Unicode `cmap` subtables of `face`, in table order.
///
/// `ttf_parser::Face::glyph_index` walks every encoding record for each
/// character and parses each subtable it finds; this selects the
/// subtables it would consult once. Records naming a subtable that was
/// already selected are dropped (a repeated lookup cannot find anything
/// new). Every subtable is parsed here — also the non-Unicode ones — so
/// one that trips a parser assertion rejects the font at load.
fn unicode_cmap_lookups<'a>(
    tables: &TableDirectory<'a>,
    face: &ttf_parser::Face<'a>,
) -> Vec<CmapLookup<'a>> {
    let (Some(raw), Some(cmap)) = (tables.table(b"cmap"), face.tables().cmap) else {
        return Vec::new();
    };
    let mut lookups = Vec::new();
    let mut offsets = Vec::new();
    for i in 0..cmap.subtables.len() {
        let Some(subtable) = cmap.subtables.get(i) else {
            continue;
        };
        if !subtable.is_unicode() {
            continue;
        }
        let Some(offset) = be_u32_at(raw, 4 + usize::from(i) * 8 + 4) else {
            continue;
        };
        if offsets.contains(&offset) {
            continue;
        }
        offsets.push(offset);
        let bytes = usize::try_from(offset)
            .ok()
            .and_then(|offset| raw.get(offset..));
        if bytes.is_some_and(|bytes| bytes.starts_with(&[0, 13])) {
            // Format 13 is never looked up through the parser, which
            // scans the groups linearly. (The admission checks reject a
            // font whose groups are not sorted; skipping the subtable
            // here keeps that from mattering.)
            if let Some(groups) = bytes.and_then(sorted_format13_groups) {
                lookups.push(CmapLookup::SortedFormat13(groups));
            }
        } else {
            lookups.push(CmapLookup::Parser(subtable));
        }
    }
    lookups
}

/// The group array of a `cmap` format 13 subtable, when its groups are
/// sorted and disjoint (so "the first group containing the code point"
/// can be found by binary search). `None` for any other subtable.
fn sorted_format13_groups(subtable: &[u8]) -> Option<&[u8]> {
    if subtable.get(..2)? != [0, 13] {
        return None;
    }
    let count = usize::try_from(be_u32_at(subtable, 12)?).ok()?;
    let groups = subtable.get(16..16usize.checked_add(count.checked_mul(12)?)?)?;
    let mut previous_end = None;
    for group in groups.as_chunks::<12>().0 {
        let start = u32::from_be_bytes([group[0], group[1], group[2], group[3]]);
        let end = u32::from_be_bytes([group[4], group[5], group[6], group[7]]);
        if start > end || previous_end.is_some_and(|previous| start <= previous) {
            return None;
        }
        previous_end = Some(end);
    }
    Some(groups)
}

/// Records the outline callbacks of one glyph, up to the hard cap.
struct OutlineRecorder {
    ops: Vec<OutlineOp>,
    truncated: bool,
}

impl OutlineRecorder {
    fn push(&mut self, op: OutlineOp) {
        if self.ops.len() >= MAX_OUTLINE_SEGMENTS {
            self.truncated = true;
        } else {
            self.ops.push(op);
        }
    }
}

impl ttf_parser::OutlineBuilder for OutlineRecorder {
    fn move_to(&mut self, x: f32, y: f32) {
        self.push(OutlineOp::Move(x, y));
    }

    fn line_to(&mut self, x: f32, y: f32) {
        self.push(OutlineOp::Line(x, y));
    }

    fn quad_to(&mut self, x1: f32, y1: f32, x: f32, y: f32) {
        self.push(OutlineOp::Quad(x1, y1, x, y));
    }

    fn curve_to(&mut self, x1: f32, y1: f32, x2: f32, y2: f32, x: f32, y: f32) {
        self.push(OutlineOp::Cubic(x1, y1, x2, y2, x, y));
    }

    fn close(&mut self) {
        self.push(OutlineOp::Close);
    }
}

fn lock<T>(mutex: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    mutex
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
}

/// Whether a font read error is clearly transient (so a miss should not be
/// cached). Anything else (missing, forbidden, a loop, an I/O error) counts
/// as permanent for that candidate.
fn is_transient(error: &std::io::Error) -> bool {
    use std::io::ErrorKind;
    // Too many open files (EMFILE/ENFILE; Windows'
    // ERROR_TOO_MANY_OPEN_FILES), and on Windows a file briefly held by
    // another process (ERROR_SHARING_VIOLATION, ERROR_LOCK_VIOLATION, e.g.
    // antivirus or a font install), which std leaves uncategorized.
    #[cfg(unix)]
    const TRANSIENT_OS_ERRORS: &[i32] = &[23, 24];
    #[cfg(windows)]
    const TRANSIENT_OS_ERRORS: &[i32] = &[4, 32, 33];
    #[cfg(not(any(unix, windows)))]
    const TRANSIENT_OS_ERRORS: &[i32] = &[];
    matches!(
        error.kind(),
        ErrorKind::Interrupted
            | ErrorKind::WouldBlock
            | ErrorKind::TimedOut
            | ErrorKind::ResourceBusy
            | ErrorKind::OutOfMemory
    ) || error
        .raw_os_error()
        .is_some_and(|code| TRANSIENT_OS_ERRORS.contains(&code))
}

/// Well-known locations of each platform's default sans-serif font, in order
/// of preference. Mirrors the families Skia's platform font managers resolve
/// for a `nullptr` family name.
fn system_default_font_candidates() -> Vec<std::path::PathBuf> {
    use std::path::PathBuf;

    let mut paths = Vec::new();
    if cfg!(target_os = "windows") {
        let windir = std::env::var_os("WINDIR")
            .or_else(|| std::env::var_os("SystemRoot"))
            .map_or_else(|| PathBuf::from(r"C:\Windows"), PathBuf::from);
        let fonts = windir.join("Fonts");
        paths.extend(["segoeui.ttf", "arial.ttf", "tahoma.ttf"].map(|f| fonts.join(f)));
    } else if cfg!(target_os = "ios") {
        // iOS system fonts are not at stable paths, and sandboxed apps cannot
        // read them by path; load bundled fonts with Typeface::from_data.
    } else if cfg!(target_os = "macos") {
        paths.extend(
            [
                "/System/Library/Fonts/Helvetica.ttc",
                "/System/Library/Fonts/Supplemental/Arial.ttf",
                "/Library/Fonts/Arial.ttf",
                "/System/Library/Fonts/Geneva.ttf",
            ]
            .map(PathBuf::from),
        );
    } else if cfg!(target_os = "android") {
        paths.extend(
            [
                "/system/fonts/Roboto-Regular.ttf",
                "/system/fonts/DroidSans.ttf",
            ]
            .map(PathBuf::from),
        );
    } else {
        // Linux / BSD: the common distro locations of DejaVu, Liberation and
        // Noto Sans (the usual fontconfig `sans-serif` matches).
        paths.extend(
            [
                "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
                "/usr/share/fonts/TTF/DejaVuSans.ttf",
                "/usr/share/fonts/dejavu/DejaVuSans.ttf",
                "/usr/share/fonts/dejavu-sans-fonts/DejaVuSans.ttf",
                "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
                "/usr/share/fonts/liberation-sans/LiberationSans-Regular.ttf",
                "/usr/share/fonts/truetype/noto/NotoSans-Regular.ttf",
                "/usr/share/fonts/noto/NotoSans-Regular.ttf",
                "/usr/share/fonts/google-noto/NotoSans-Regular.ttf",
                "/usr/local/share/fonts/dejavu/DejaVuSans.ttf",
            ]
            .map(PathBuf::from),
        );
    }
    paths
}

impl Typeface {
    /// Create a default typeface.
    ///
    /// This is a data-less placeholder: it reports plausible metrics and can
    /// measure text, but it carries no glyph outlines, so drawing text with it
    /// produces no pixels. It never touches the file system, which keeps it
    /// deterministic. Use [`system_default`](Self::system_default) for a real
    /// platform font.
    #[must_use]
    pub fn default_typeface() -> Self {
        Self {
            family_name: "sans-serif".to_string(),
            style: FontStyle::NORMAL,
            id: next_typeface_id(),
            units_per_em: 2048,
            glyph_count: 256,
            face_index: 0,
            shared: None,
            trusted: Arc::default(),
        }
    }

    /// Load the platform's default sans-serif typeface from the installed
    /// system fonts (`Segoe UI` / `Arial` on Windows, `Helvetica` on macOS,
    /// `DejaVu Sans` / `Liberation Sans` / `Noto Sans` on Linux, `Roboto` on
    /// Android).
    ///
    /// Corresponds to Skia's
    /// `SkFontMgr::legacyMakeTypeface(nullptr, SkFontStyle())`. Unlike
    /// [`default_typeface`](Self::default_typeface),
    /// the result has real glyph outlines and renders visible text. Like the
    /// typeface Skia's font manager caches, it is loaded once per process:
    /// every call returns the same typeface (same [`unique_id`](Self::unique_id)
    /// and shared font bytes), so per-typeface caches keep hitting.
    ///
    /// Returns `None` when none of the well-known font files exists, e.g. in
    /// a minimal container without fonts installed, and always on iOS, where
    /// system fonts cannot be read by path (bundle a font and use
    /// [`from_data`](Self::from_data)). Like Skia's default typeface (set
    /// up once with `SkOnce`), the lookup runs once per process whether it
    /// finds a font or not, so a font-less environment does not re-probe the
    /// candidate paths on every call. A font that loads is always kept, even
    /// a fallback reached because a preferred candidate failed, so every call
    /// returns the same typeface. A miss is not kept when a candidate failed
    /// with a clearly transient error (too many open files, an interrupted,
    /// timed-out or busy read, or on Windows a file briefly held by another
    /// process: a sharing or lock violation): the next call tries again.
    ///
    /// The typeface is untrusted, like every other, and each call returns
    /// a handle whose [trust flag](Self::set_trusted) is its own: font
    /// bytes, parsed tables, caches and [`unique_id`](Self::unique_id)
    /// are shared, `set_trusted(true)` on one returned typeface affects
    /// that typeface and its clones only.
    #[must_use]
    pub fn system_default() -> Option<Self> {
        // A hit, or a definite miss, is cached; every call shares it.
        static TYPEFACE: OnceLock<Option<Typeface>> = OnceLock::new();

        // Every caller gets a handle with a trust flag of its own (and
        // untrusted, like any new typeface): `set_trusted` on one must not
        // lift the budgets of everyone else's default typeface.
        let own_handle = |cached: &Option<Self>| {
            cached.as_ref().map(|typeface| Self {
                trusted: Arc::default(),
                ..typeface.clone()
            })
        };
        if let Some(cached) = TYPEFACE.get() {
            return own_handle(cached);
        }
        let mut transient_error = false;
        let found =
            system_default_font_candidates()
                .into_iter()
                .find_map(|path| match std::fs::read(path) {
                    Ok(data) => Self::from_data(data),
                    Err(e) => {
                        transient_error |= is_transient(&e);
                        None
                    }
                });
        // A miss after a transient error may clear up: try again next call.
        if found.is_none() && transient_error {
            return None;
        }
        // Parse the font tables before caching: each returned clone copies
        // the already-parsed metrics instead of parsing the font again.
        if let Some(typeface) = &found {
            let _ = typeface.parsed();
        }
        // If two threads look up concurrently, the first result is kept.
        own_handle(TYPEFACE.get_or_init(|| found))
    }

    /// Create a typeface from font data.
    ///
    /// The data is parsed with `ttf_parser` to extract real `units_per_em`,
    /// glyph count, family name, and style flags. Returns `None` if the data
    /// is not a valid OpenType/TrueType font. For a font collection this is
    /// the first face; use [`Self::from_data_with_index`] for the others.
    #[must_use]
    pub fn from_data(data: Vec<u8>) -> Option<Self> {
        Self::from_data_with_index(data, 0)
    }

    /// Create a typeface from face `index` of the given font data.
    ///
    /// For a TrueType/OpenType collection (`.ttc`/`.otc`) `index` selects
    /// the face; for a plain font file only index 0 exists. Returns `None`
    /// when the data is not a valid font or `index` is out of range —
    /// never a different face than the one asked for.
    ///
    /// Before any font parser sees the bytes, the container (including a
    /// collection's offset table, see [`validated_face_count`]), the
    /// table directory ([`TableDirectory::validate`]) and the structures
    /// the parser would otherwise walk without limit
    /// ([`crate::admission`]) are checked; a font that fails them is
    /// rejected, and a parser panic on hostile table data is reported as
    /// `None`. The font is parsed exactly once: the parsed face is kept
    /// for the lifetime of the typeface (and of its clones) and every
    /// later query reuses it. The typeface is untrusted
    /// ([`Self::set_trusted`]).
    ///
    /// Corresponds to the `ttcIndex` argument of Skia's
    /// `SkFontMgr::makeFromData`.
    #[must_use]
    pub fn from_data_with_index(data: Vec<u8>, index: u32) -> Option<Self> {
        Self::from_shared_data(Arc::new(data), index)
    }

    /// Alias of [`Self::from_data_with_index`].
    #[must_use]
    pub fn from_data_index(data: Vec<u8>, index: u32) -> Option<Self> {
        Self::from_data_with_index(data, index)
    }

    /// Create a typeface from the face at `index` in font data it shares
    /// rather than copies (a memory map, an embedder's font cache).
    ///
    /// Goes through exactly the admission checks of
    /// [`Self::from_data_with_index`]; the typeface is untrusted.
    #[must_use]
    pub fn from_shared_data(data: FontBytes, index: u32) -> Option<Self> {
        // Last resort behind the validation above: `ttf-parser` carries
        // debug assertions on length arithmetic that hostile table headers
        // can still trip in builds with debug assertions enabled. A panic
        // while parsing means "not a usable font", not a crashed caller.
        let (cell, units_per_em, glyph_count, family_name, weight, slant, width) =
            guard_parser(|| {
                // `as_ref` is called exactly once: the slice validated and
                // parsed here is the one every later use goes through
                // (see `FontBytes`).
                let cell = FaceCell::try_new(data, |data| {
                    let bytes = (**data).as_ref();
                    // Validate the container before any parser sees the bytes.
                    validate_font_container(bytes, index).ok_or(())?;
                    parse_face(bytes, index).ok_or(())
                })
                .ok()?;
                let face = &cell.borrow_dependent().face;

                // Pull the first English family name from the name table if
                // present.
                let family_name = face
                    .names()
                    .into_iter()
                    .find(|n| n.name_id == ttf_parser::name_id::FAMILY && n.is_unicode())
                    .and_then(|n| n.to_string())
                    .unwrap_or_else(|| "Unknown".to_string());

                let weight = FontWeight(face.weight().to_number());
                let slant = font_slant(&cell.borrow_dependent().tables, face);
                let width = FontWidth(u8::try_from(face.width().to_number()).unwrap_or(u8::MAX));
                let (units_per_em, glyph_count) = (face.units_per_em(), face.number_of_glyphs());
                Some((
                    cell,
                    units_per_em,
                    glyph_count,
                    family_name,
                    weight,
                    slant,
                    width,
                ))
            })?;

        Some(Self {
            family_name,
            style: FontStyle {
                weight,
                width,
                slant,
            },
            id: next_typeface_id(),
            units_per_em,
            glyph_count,
            face_index: index,
            shared: Some(Arc::new(FaceShared {
                cell,
                parsed: OnceLock::new(),
                glyf_budget: OnceLock::new(),
                colr_budget: OnceLock::new(),
                cff_budget: OnceLock::new(),
                costly_metric_variations: OnceLock::new(),
                svg_index: OnceLock::new(),
                layout_budget: OnceLock::new(),
                shape_costs: Mutex::new(HashMap::new()),
                #[cfg(feature = "shaping")]
                shaping_cmap: OnceLock::new(),
                #[cfg(feature = "shaping")]
                shape_plans: Mutex::new(HashMap::new()),
                #[cfg(feature = "shaping")]
                shaping: OnceLock::new(),
                outlines: Mutex::new(OutlineCache::default()),
                varied_advances: Mutex::new(HashMap::new()),
            })),
            trusted: Arc::default(),
        })
    }

    /// Get the family name.
    #[inline]
    #[must_use]
    pub fn family_name(&self) -> &str {
        &self.family_name
    }

    /// Get the font style.
    #[inline]
    #[must_use]
    pub const fn style(&self) -> FontStyle {
        self.style
    }

    /// Get the unique ID.
    #[inline]
    #[must_use]
    pub const fn unique_id(&self) -> u32 {
        self.id
    }

    /// Get the index of this face within its font collection.
    ///
    /// Always 0 for typefaces loaded from a plain (non-collection) font
    /// file and for the dataless default typeface.
    #[inline]
    #[must_use]
    pub const fn face_index(&self) -> u32 {
        self.face_index
    }

    /// The parsed view of this typeface. `None` for dataless typefaces.
    fn parsed_face(&self) -> Option<&ParsedFace<'_>> {
        self.shared
            .as_deref()
            .map(|shared| shared.cell.borrow_dependent())
    }

    /// The face parsed from the backing font data when the typeface was
    /// constructed. `None` for dataless typefaces.
    pub(crate) fn face(&self) -> Option<&ttf_parser::Face<'_>> {
        self.parsed_face().map(|parsed| &parsed.face)
    }

    /// The table directory of this typeface's face. `None` for dataless
    /// typefaces.
    pub(crate) fn tables(&self) -> Option<&TableDirectory<'_>> {
        self.parsed_face().map(|parsed| &parsed.tables)
    }

    /// The bytes of table `tag` of this typeface's face, exactly as the
    /// font parser sees them (see [`TableDirectory::table`]).
    ///
    /// Callers that parse tables themselves should use this rather than
    /// searching [`Self::font_data`]: a table directory can be laid out
    /// so that different lookup strategies find different bytes.
    #[must_use]
    pub fn table(&self, tag: &[u8; 4]) -> Option<&[u8]> {
        self.tables()?.table(tag)
    }

    /// The optional capabilities the admission checks left enabled for
    /// this typeface (all of them for a dataless typeface).
    #[must_use]
    pub fn capabilities(&self) -> Capabilities {
        self.parsed_face()
            .map_or(Capabilities::ALL, |parsed| parsed.capabilities)
    }

    /// Get units per EM.
    #[inline]
    #[must_use]
    pub const fn units_per_em(&self) -> u16 {
        self.units_per_em
    }

    /// Get the number of glyphs.
    #[inline]
    #[must_use]
    pub const fn glyph_count(&self) -> u16 {
        self.glyph_count
    }

    /// Check if this is a bold typeface.
    #[inline]
    #[must_use]
    pub const fn is_bold(&self) -> bool {
        self.style.weight.0 >= FontWeight::BOLD.0
    }

    /// Check if this is an italic typeface.
    #[inline]
    #[must_use]
    pub fn is_italic(&self) -> bool {
        self.style.slant != FontSlant::Upright
    }

    /// Check if this typeface has fixed width glyphs.
    ///
    /// Reads the `post` table's `isFixedPitch` flag via `ttf_parser`. Returns
    /// `false` for dataless typefaces (no `post` table is loaded).
    #[must_use]
    pub fn is_fixed_pitch(&self) -> bool {
        self.parsed().is_some_and(|p| p.is_monospaced)
    }

    /// Get cached parsed metadata if font data is available.
    ///
    /// This reads the tables once on first access and caches the result.
    /// Returns `None` if this typeface has no backing font data.
    fn parsed(&self) -> Option<&ParsedTypeface> {
        let shared = self.shared.as_deref()?;
        shared
            .parsed
            .get_or_init(|| {
                let face = self.face()?;
                let (underline_position, underline_thickness) = face
                    .underline_metrics()
                    .map_or((None, None), |lm| (Some(lm.position), Some(lm.thickness)));
                let (strikeout_position, strikeout_thickness) = face
                    .strikeout_metrics()
                    .map_or((None, None), |lm| (Some(lm.position), Some(lm.thickness)));
                Some(ParsedTypeface {
                    units_per_em: face.units_per_em(),
                    ascender: face.ascender(),
                    descender: face.descender(),
                    line_gap: face.line_gap(),
                    cap_height: face.capital_height(),
                    x_height: face.x_height(),
                    italic_angle: face.italic_angle(),
                    is_monospaced: face.is_monospaced(),
                    bbox: {
                        let r = face.global_bounding_box();
                        (r.x_min, r.y_min, r.x_max, r.y_max)
                    },
                    underline_position,
                    underline_thickness,
                    strikeout_position,
                    strikeout_thickness,
                    // OS/2 `xAvgCharWidth` is a signed i16 at byte offset 2
                    // (immediately after the u16 table version). ttf-parser
                    // does not surface it, so read it from the raw table.
                    avg_char_width: self.table(b"OS/2").and_then(os2_avg_char_width),
                })
            })
            .as_ref()
    }

    /// Composite-glyph budget for this face, computed once from the raw
    /// `glyf`/`loca` tables of the selected collection face.
    fn glyf_budget(&self) -> Option<&GlyfBudget> {
        let shared = self.shared.as_deref()?;
        shared
            .glyf_budget
            .get_or_init(|| {
                let face = self.face()?;
                let glyf = self.table(b"glyf")?;
                let loca = self.table(b"loca")?;
                let head = self.table(b"head")?;
                // head.indexToLocFormat: 0 = short offsets, 1 = long.
                let long_loca = head.get(50..52)? != [0, 0];
                // With a `gvar` table every outline goes through the
                // parser's variation code; its cost depends on the face's
                // axis count (the parser tracks at most 64).
                Some(GlyfBudget::compute_with_gvar(
                    glyf,
                    loca,
                    long_loca,
                    face.number_of_glyphs(),
                    self.table(b"gvar"),
                    face.variation_axes().len(),
                ))
            })
            .as_ref()
    }

    /// Charstring budget for this face, computed once from the raw
    /// `CFF ` / `CFF2` table of the selected collection face. Only tables
    /// the real parser accepted are analysed.
    fn cff_budget(&self) -> Option<&CffBudget> {
        let shared = self.shared.as_deref()?;
        shared
            .cff_budget
            .get_or_init(|| {
                let face = self.face()?;
                if let Some(cff) = face.tables().cff.as_ref() {
                    return Some(
                        self.table(b"CFF ")
                            .map_or_else(CffBudget::refuse_all, |data| {
                                CffBudget::compute_cff1(data, cff.number_of_glyphs())
                            }),
                    );
                }
                face.tables().cff2.as_ref()?;
                Some(
                    self.table(b"CFF2")
                        .map_or_else(CffBudget::refuse_all, CffBudget::compute_cff2),
                )
            })
            .as_ref()
    }

    /// `COLR` paint-graph budget for this face, computed once from the raw
    /// table of the selected collection face.
    fn colr_budget(&self) -> Option<&ColrBudget> {
        let shared = self.shared.as_deref()?;
        shared
            .colr_budget
            .get_or_init(|| {
                let face = self.face()?;
                let colr = self.table(b"COLR")?;
                // Variation deltas are only read (and only cost anything)
                // for a face that has variation axes.
                Some(ColrBudget::compute_for_axes(
                    colr,
                    face.variation_axes().len(),
                ))
            })
            .as_ref()
    }

    /// Whether `glyph`'s outline can be expanded with bounded work.
    ///
    /// TrueType composite glyphs form a graph that font parsers expand
    /// without memoisation, so a hostile font can describe a glyph whose
    /// outline has billions of components in under a kilobyte. This
    /// returns `false` for such glyphs (more than
    /// [`MAX_COMPOSITE_GLYPH_VISITS`](crate::glyph_budget::MAX_COMPOSITE_GLYPH_VISITS)
    /// glyph visits and component records, a component cycle, or nesting
    /// deeper than the parser supports, and any glyph the analysis could
    /// not reach within its own work budget
    /// ([`MAX_FONT_COMPOSITE_WORK`](crate::glyph_budget::MAX_FONT_COMPOSITE_WORK)));
    /// every outline/bounds accessor on [`crate::Font`] treats
    /// them as having no outline. Callers that hand
    /// [`Self::font_data`] to their own parser should check this first.
    ///
    /// `CFF` / `CFF2` charstrings have the same problem through nested
    /// subroutine calls; a glyph whose charstring would execute more than
    /// [`MAX_CHARSTRING_STEPS`](crate::cff_budget::MAX_CHARSTRING_STEPS)
    /// operators is refused too (see [`crate::cff_budget`]).
    ///
    /// The answer is computed once per typeface (for the face selected by
    /// [`Self::face_index`]) and cached: in time linear in the `glyf`
    /// table, and for `CFF` by one bounded dry run over every charstring.
    /// Always `true` for fonts with neither table.
    ///
    /// For a variable TrueType font (`gvar`) the budget also covers the
    /// parser's variation code at the default instance, including the
    /// quadratic delta inference of tuples with explicit point numbers
    /// (see
    /// [`MAX_GLYPH_OUTLINE_WORK`](crate::glyph_budget::MAX_GLYPH_OUTLINE_WORK)
    /// and [`GlyfBudget::compute_with_gvar`]).
    #[must_use]
    pub fn is_glyph_outline_bounded(&self, glyph: u16) -> bool {
        self.glyf_budget().is_none_or(|b| b.is_bounded(glyph))
            && self.cff_budget().is_none_or(|b| b.is_bounded(glyph))
    }

    /// Whether `glyph`'s outline stays within the per-glyph size cap:
    /// neither it nor any component it uses is a simple `glyf` glyph
    /// declaring more than
    /// [`MAX_SIMPLE_GLYPH_POINTS`](crate::glyph_budget::MAX_SIMPLE_GLYPH_POINTS)
    /// points. Such a glyph can be *expanded* with bounded work (see
    /// [`Self::is_glyph_outline_bounded`]) but no real font has one, and
    /// every use of it would emit tens of thousands of path segments, so
    /// the outline and bounds accessors of [`crate::Font`] treat it as
    /// having no outline. Always `true` for fonts without `glyf`.
    #[must_use]
    pub fn is_glyph_outline_within_point_cap(&self, glyph: u16) -> bool {
        self.glyf_budget()
            .is_none_or(|b| b.is_within_point_cap(glyph))
    }

    /// Work units outlining `glyph` costs the font parser: the point
    /// steps of [`GlyfBudget::cost`] for a `glyf` glyph, the charstring
    /// steps of [`CffBudget::cost`] for a `CFF` / `CFF2` glyph (at least
    /// one). This is what a [`crate::GlyphWorkBudget`] is charged the
    /// first time a call needs the glyph's outline.
    #[must_use]
    pub fn glyph_outline_cost(&self, glyph: u16) -> u32 {
        let glyf = self.glyf_budget().map_or(0, |b| b.cost(glyph));
        let cff = self.cff_budget().map_or(0, |b| b.cost(glyph));
        glyf.saturating_add(cff).max(1)
    }

    /// Whether reading one per-glyph metric variation delta of this
    /// typeface is too expensive to do for every glyph.
    ///
    /// For a variable font the parser adjusts advances (`HVAR`, `VVAR`),
    /// font-wide metrics (`MVAR`) and shaping positions (`GDEF` variation
    /// store) by evaluating every region index of an
    /// `ItemVariationStore` subtable against every axis — up to 65535
    /// regions times 64 axes per lookup, whatever the size of the text.
    /// This is `true` when any of those stores can cost more than
    /// [`MAX_VARIATION_DELTA_WORK`](crate::glyph_budget::MAX_VARIATION_DELTA_WORK)
    /// per delta; [`crate::Font::glyph_advance`] then uses the unvaried
    /// `hmtx` advance and [`crate::Shaper`] refuses the font. Always
    /// `false` for a static font. Computed once and cached.
    #[must_use]
    pub fn has_costly_metric_variations(&self) -> bool {
        let Some(shared) = self.shared.as_deref() else {
            return false;
        };
        *shared.costly_metric_variations.get_or_init(|| {
            let Some(face) = self.face() else {
                return false;
            };
            let axes = face.variation_axes().len();
            if axes == 0 {
                return false;
            }
            let be = |table: &[u8], at: usize, len: usize| -> Option<usize> {
                let bytes = table.get(at..at + len)?;
                Some(bytes.iter().fold(0usize, |n, &b| (n << 8) | usize::from(b)))
            };
            // (table, offset of the ItemVariationStore offset, its size).
            let stores: [(&[u8; 4], usize, usize); 4] = [
                (b"HVAR", 4, 4),
                (b"VVAR", 4, 4),
                (b"MVAR", 10, 2),
                (b"GDEF", 14, 4),
            ];
            stores.iter().any(|&(tag, at, len)| {
                let Some(table) = self.table(tag) else {
                    return false;
                };
                // GDEF only has the field from version 1.3 on.
                if tag == b"GDEF" && be(table, 0, 4).is_none_or(|version| version < 0x0001_0003) {
                    return false;
                }
                be(table, at, len)
                    .filter(|&offset| offset != 0)
                    .is_some_and(|offset| {
                        crate::glyph_budget::item_variation_delta_cost(table, offset, axes)
                            >= crate::glyph_budget::MAX_VARIATION_DELTA_WORK
                    })
            })
        })
    }

    /// Whether any glyph of this typeface fails
    /// [`Self::is_glyph_outline_bounded`].
    #[must_use]
    pub fn has_unbounded_glyph_outlines(&self) -> bool {
        self.glyf_budget().is_some_and(GlyfBudget::any_over)
            || self.cff_budget().is_some_and(CffBudget::any_over)
    }

    /// Whether `glyph`'s `COLR` paint graph can be walked with bounded
    /// work.
    ///
    /// `COLR` v1 paint tables form a graph that is expanded without
    /// memoisation; this returns `false` for a glyph whose graph expands
    /// to more than
    /// [`MAX_COLR_PAINT_NODES`](crate::glyph_budget::MAX_COLR_PAINT_NODES)
    /// paints (or the equivalent work in clip-list scans, gradient stops
    /// and variation deltas, see
    /// [`MAX_COLR_PAINT_WORK`](crate::glyph_budget::MAX_COLR_PAINT_WORK)),
    /// contains a cycle, or nests deeper than the parser supports, and
    /// for a `COLR` v0 glyph with more than
    /// [`MAX_COLR_V0_LAYERS`](crate::glyph_budget::MAX_COLR_V0_LAYERS)
    /// layers. [`crate::Font::glyph_color_layers`] returns `None` for
    /// such glyphs. Computed once per typeface and cached; always `true`
    /// for fonts without a `COLR` table.
    #[must_use]
    pub fn is_color_glyph_bounded(&self, glyph: u16) -> bool {
        self.colr_budget().is_none_or(|b| b.is_bounded(glyph))
    }

    /// Work units walking `glyph`'s `COLR` paint graph costs the font
    /// parser ([`ColrBudget::cost`]); 0 when it is not a bounded colour
    /// glyph.
    #[must_use]
    pub fn color_glyph_cost(&self, glyph: u16) -> u32 {
        self.colr_budget().map_or(0, |b| b.cost(glyph))
    }

    /// The `COLR` budget analysis of this typeface, if it has the table.
    #[must_use]
    pub fn color_budget(&self) -> Option<&ColrBudget> {
        self.colr_budget()
    }

    /// The outline budget analysis of this typeface's `glyf` table, if
    /// it has one.
    #[must_use]
    pub fn outline_budget(&self) -> Option<&GlyfBudget> {
        self.glyf_budget()
    }

    /// The charstring budget analysis of this typeface's `CFF ` / `CFF2`
    /// table, if it has one.
    #[must_use]
    pub fn charstring_budget(&self) -> Option<&CffBudget> {
        self.cff_budget()
    }

    /// The budget analysis of this typeface's shaping tables (`GSUB`,
    /// `GPOS`, `GDEF`, `kern`, `morx`, `kerx`, …), computed once from the
    /// raw tables on first use. See [`crate::layout_budget`].
    #[must_use]
    pub fn layout_budget(&self) -> &LayoutBudget {
        static DATALESS: OnceLock<LayoutBudget> = OnceLock::new();
        match (self.shared.as_deref(), self.tables()) {
            (Some(shared), Some(tables)) => {
                &shared
                    .layout_budget
                    .get_or_init(|| LayoutBudget::analyse_with_model(tables))
                    .0
            }
            _ => DATALESS.get_or_init(LayoutBudget::unshapeable),
        }
    }

    /// The worst-case cost of shaping with the plan `rustybuzz` builds
    /// from this typeface for a script — its ISO 15924 tag, `None` for
    /// text without one — computed once per script from the raw tables.
    ///
    /// `any_language` says that a language will be set on the text: the
    /// language picks the language system the features come from, and the
    /// cost is then that of the most expensive one of the font.
    ///
    /// See [`crate::layout_budget`] for the model. [`crate::Shaper`]
    /// sizes the chunks it hands to the shaper from this
    /// ([`ShapeCost::max_chunk_units`]) and refuses a plan that
    /// [cannot be shaped](ShapeCost::refusal).
    #[must_use]
    pub fn shape_cost(&self, script: Option<[u8; 4]>, any_language: bool) -> ShapeCost {
        self.plan_cost(script, any_language).0
    }

    /// Declare the font trusted (or take that back).
    ///
    /// Every typeface starts untrusted, whatever constructed it: the
    /// work a text-level call may spend on it then has an absolute
    /// ceiling as well as a per-character allowance
    /// ([`crate::ShapeBudget::for_text`],
    /// [`crate::GlyphWorkBudget::for_glyphs`]), so that a font built to
    /// realise the worst case of every table cannot hold a call for more
    /// than a couple of seconds — and very long text in a very heavy
    /// font loses shaping (or outlines) past the ceiling. For a trusted
    /// typeface those budgets are not applied: shaping with it is not
    /// charged to any [`crate::ShapeBudget`], and the text-level calls of
    /// [`crate::Font`], paragraph layout and canvas text drawing use an
    /// unlimited [`crate::GlyphWorkBudget`].
    ///
    /// What protects correctness and memory stays in force: the
    /// admission checks, the per-glyph budgets, the refusal of malformed
    /// or over-budget shaping tables and plans, and the size of the
    /// chunks text is shaped in.
    ///
    /// The flag is shared by every clone of the typeface. It has no
    /// effect on a typeface without font data. Every typeface
    /// [`Self::system_default`] returns is a handle of its own in this
    /// respect: trusting one does not trust the process-wide default that
    /// other callers get.
    pub fn set_trusted(&self, trusted: bool) {
        if self.shared.is_some() {
            self.trusted
                .store(trusted, std::sync::atomic::Ordering::Relaxed);
        }
    }

    /// Whether the font was declared trusted ([`Self::set_trusted`]).
    #[must_use]
    pub fn is_trusted(&self) -> bool {
        self.shared.is_some() && self.trusted.load(std::sync::atomic::Ordering::Relaxed)
    }

    /// Most glyphs the glyph `glyph` can have become once the
    /// substitutions of the plan for `script` (see [`Self::shape_cost`])
    /// have run: at most [`ShapeCost::growth`], and 1 for a glyph no
    /// lookup of the plan expands.
    #[must_use]
    pub fn shape_glyph_growth(
        &self,
        script: Option<[u8; 4]>,
        any_language: bool,
        glyph: u16,
    ) -> u64 {
        self.plan_cost(script, any_language)
            .1
            .map_or(1, |sizes| u64::from(sizes[usize::from(glyph)]))
    }

    /// [`Self::shape_cost`], with the per-glyph growth of the plan.
    pub(crate) fn plan_cost(&self, script: Option<[u8; 4]>, any_language: bool) -> PlanCost {
        let key = PlanKey {
            script,
            any_language,
        };
        let budget = self.layout_budget();
        let (Some(shared), Some(tables)) = (self.shared.as_deref(), self.tables()) else {
            return LayoutModel::default().shape_cost(None, budget, key);
        };
        if let Some(cost) = lock(&shared.shape_costs).get(&key) {
            return cost.clone();
        }
        let model = shared.layout_budget.get().map(|(_, model)| model);
        let (cost, sizes) = model.map_or_else(
            || LayoutModel::default().shape_cost(None, budget, key),
            |model| model.shape_cost(Some(tables), budget, key),
        );
        // The shaper maps characters through the parser's own `cmap`
        // lookups, which scan format 13 groups and the default ranges of
        // a variation selector linearly.
        let cmap = crate::admission::measure(tables);
        let cost = (
            cost.with_mapping_work(
                u64::from(cmap.cmap_format13_groups),
                u64::from(cmap.cmap_uvs_default_ranges),
            ),
            sizes,
        );
        let mut costs = lock(&shared.shape_costs);
        // One entry per script and per "with a language" at most; the
        // per-glyph table of a plan that grows glyphs is 64 KiB.
        if costs.len() < MAX_CACHED_SHAPE_PLANS {
            costs.insert(key, cost.clone());
        }
        cost
    }

    /// The glyph `rustybuzz` maps the code point `c` to before any
    /// lookup runs (`hb_font_t::get_nominal_glyph`): glyph 0 when the
    /// font has none, `None` when this cannot be told (no shaping face,
    /// or a Macintosh-encoded `cmap`).
    ///
    /// The shaper reads one `cmap` subtable only — the first it finds of
    /// Windows Symbol, the 32-bit Unicode encodings, then the 16-bit ones
    /// (`find_best_cmap_subtable`) — and looks a code point up to U+00FF
    /// that a Symbol subtable does not have up again at U+F000 + `c`.
    #[cfg(feature = "shaping")]
    pub(crate) fn shaping_glyph(&self, c: u32) -> Option<u16> {
        use ttf_parser::PlatformId;
        let shared = self.shared.as_deref()?;
        let face = self.shaping_face()?;
        let cmap = face.tables().cmap?;
        let index = (*shared.shaping_cmap.get_or_init(|| {
            const PREFERRED: [(PlatformId, u16); 9] = [
                (PlatformId::Windows, 0),
                (PlatformId::Windows, 10),
                (PlatformId::Unicode, 6),
                (PlatformId::Unicode, 4),
                (PlatformId::Windows, 1),
                (PlatformId::Unicode, 3),
                (PlatformId::Unicode, 2),
                (PlatformId::Unicode, 1),
                (PlatformId::Unicode, 0),
            ];
            PREFERRED.iter().find_map(|&(platform, encoding)| {
                cmap.subtables
                    .into_iter()
                    .position(|subtable| {
                        subtable.platform_id == platform && subtable.encoding_id == encoding
                    })
                    .and_then(|index| u16::try_from(index).ok())
            })
        }))?;
        let subtable = cmap.subtables.get(index)?;
        let symbol = subtable.platform_id == PlatformId::Windows && subtable.encoding_id == 0;
        let glyph = subtable.glyph_index(c).or_else(|| {
            (symbol && c <= 0xFF)
                .then(|| subtable.glyph_index(0xF000 + c))
                .flatten()
        });
        Some(glyph.map_or(0, |glyph| glyph.0))
    }

    /// The shaping plan of this typeface for a direction, script and
    /// language, built once and memoised.
    ///
    /// `None` when there is no [shaping face](Self::shaping_face) or
    /// `rustybuzz` panics building the plan.
    #[cfg(feature = "shaping")]
    pub(crate) fn shaping_plan(
        &self,
        direction: crate::TextDirection,
        script: Option<rustybuzz::Script>,
        language: Option<&rustybuzz::Language>,
    ) -> Option<Arc<rustybuzz::ShapePlan>> {
        let shared = self.shared.as_deref()?;
        let face = self.shaping_face()?;
        let id: PlanId = (
            direction == crate::TextDirection::Rtl,
            script.map(|script| script.tag().to_bytes()),
            language.map(|language| language.as_str().to_owned()),
        );
        if let Some(plan) = lock(&shared.shape_plans).get(&id) {
            return Some(Arc::clone(plan));
        }
        #[cfg(test)]
        counters::SHAPE_PLANS.with(|count| count.set(count.get() + 1));
        let plan = Arc::new(guard_parser(|| {
            Some(rustybuzz::ShapePlan::new(
                face,
                crate::shaper::rb_direction(direction),
                script,
                language,
                &[],
            ))
        })?);
        let mut plans = lock(&shared.shape_plans);
        if plans.len() < MAX_CACHED_SHAPE_PLANS {
            plans.insert(id, Arc::clone(&plan));
        }
        drop(plans);
        Some(plan)
    }

    /// The `rustybuzz` face of this typeface, built once on first use
    /// from the tables the [`TableDirectory`] resolves.
    ///
    /// `None` for a dataless typeface, for a font whose shaping tables
    /// are over budget ([`LayoutBudget::is_shapeable`]) — building the
    /// face is what materialises every lookup — and when `rustybuzz`
    /// cannot build one. The face is not shown the font's colour and
    /// bitmap tables: the shaper would only use them to measure glyph
    /// extents, without any budget.
    #[cfg(feature = "shaping")]
    pub(crate) fn shaping_face(&self) -> Option<&rustybuzz::Face<'_>> {
        let shared = self.shared.as_deref()?;
        shared
            .shaping
            .get_or_init(|| {
                if !self.layout_budget().is_shapeable() {
                    return None;
                }
                let capabilities = self.capabilities();
                let index = self.face_index;
                #[cfg(test)]
                counters::SHAPING_FACES.with(|count| count.set(count.get() + 1));
                guard_parser(|| {
                    // The bytes validated and parsed when the typeface was
                    // created; the shaping face must see exactly these.
                    let validated = shared.cell.borrow_dependent().tables.data();
                    let (validated_at, validated_len) = (validated.as_ptr(), validated.len());
                    let data = Arc::clone(shared.cell.borrow_owner());
                    let patched = |tag: &[u8; 4]| {
                        TableDirectory::parse(validated, index)
                            .and_then(|tables| tables.table(tag))
                            .and_then(layout_without_stch)
                    };
                    let gsub_without_stch = patched(b"GSUB");
                    let gpos_without_stch = patched(b"GPOS");
                    let owner = ShapingOwner {
                        data,
                        gsub_without_stch,
                        gpos_without_stch,
                    };
                    ShapingCell::try_new(owner, |owner| {
                        // The face must borrow from the owner, so `as_ref`
                        // is asked again; anything but the validated slice
                        // (same address, same length: in safe code, the
                        // same bytes) is refused.
                        let bytes = (*owner.data).as_ref();
                        if !std::ptr::eq(bytes.as_ptr(), validated_at)
                            || bytes.len() != validated_len
                        {
                            return Err(());
                        }
                        let tables = TableDirectory::parse(bytes, index).ok_or(())?;
                        let mut raw = shaping_tables(&tables, capabilities);
                        if let Some(gsub) = owner.gsub_without_stch.as_deref() {
                            raw.gsub = Some(gsub);
                        }
                        if let Some(gpos) = owner.gpos_without_stch.as_deref() {
                            raw.gpos = Some(gpos);
                        }
                        let face = ttf_parser::Face::from_raw_tables(raw).map_err(|_| ())?;
                        Ok::<_, ()>(rustybuzz::Face::from_face(face))
                    })
                    .ok()
                })
            })
            .as_ref()
            .map(ShapingCell::borrow_dependent)
    }

    /// The outline of `glyph` in font units, memoised per typeface.
    ///
    /// When the outline is not in the memo, `admit` is asked — with the
    /// number of work units expanding it costs the font parser
    /// ([`Self::glyph_outline_cost`]) — whether to go ahead; the glyph is
    /// treated as having no outline when it declines. `None` also for a
    /// dataless typeface and for a glyph that is not
    /// [bounded](Self::is_glyph_outline_bounded) or not
    /// [within the point cap](Self::is_glyph_outline_within_point_cap).
    ///
    /// At most [`MAX_CACHED_OUTLINE_OPS`] segments are kept per typeface;
    /// outlines that do not fit are expanded on every call.
    pub(crate) fn outline(
        &self,
        glyph: u16,
        admit: impl FnOnce(u64) -> bool,
    ) -> Option<Arc<CachedOutline>> {
        let shared = self.shared.as_deref()?;
        let face = self.face()?;
        if !self.is_glyph_outline_bounded(glyph) || !self.is_glyph_outline_within_point_cap(glyph) {
            return None;
        }
        if let Some(cached) = lock(&shared.outlines).glyphs.get(&glyph) {
            return Some(Arc::clone(cached));
        }
        if !admit(u64::from(self.glyph_outline_cost(glyph))) {
            return None;
        }
        let mut recorder = OutlineRecorder {
            ops: Vec::new(),
            truncated: false,
        };
        let bbox = face.outline_glyph(ttf_parser::GlyphId(glyph), &mut recorder);
        if bbox.is_none() || recorder.truncated {
            recorder.ops = Vec::new();
        }
        recorder.ops.shrink_to_fit();
        let outline = Arc::new(CachedOutline {
            bbox,
            ops: recorder.ops,
            truncated: recorder.truncated,
        });
        let mut cache = lock(&shared.outlines);
        if cache.ops + outline.ops.len() <= MAX_CACHED_OUTLINE_OPS
            && cache.glyphs.insert(glyph, Arc::clone(&outline)).is_none()
        {
            cache.ops += outline.ops.len();
        }
        drop(cache);
        Some(outline)
    }

    /// The horizontal advance of `glyph` in font units.
    ///
    /// For a variable font the parser varies the advance: through `HVAR`
    /// (one variation-store delta) or, without it, through the glyph's
    /// `gvar` data (every tuple, every point — the cost of the glyph's
    /// outline). Both are skipped — leaving the plain `hmtx` advance —
    /// when their cost is not bounded for this glyph. An advance that
    /// comes out of `gvar` is memoised; when it is not in the memo yet,
    /// `admit` is asked (with the work units reading it costs) whether to
    /// go ahead, and the plain `hmtx` advance is used when it declines.
    pub(crate) fn hor_advance(&self, glyph: u16, admit: impl FnOnce(u64) -> bool) -> Option<u16> {
        let shared = self.shared.as_deref()?;
        let face = self.face()?;
        let gid = ttf_parser::GlyphId(glyph);
        if !face.is_variable() {
            return face.glyph_hor_advance(gid);
        }
        let plain = || face.tables().hmtx.and_then(|hmtx| hmtx.advance(gid));
        if self.has_costly_metric_variations() || !self.is_glyph_outline_bounded(glyph) {
            return plain();
        }
        if face.tables().hvar.is_some() || face.tables().gvar.is_none() {
            return face.glyph_hor_advance(gid);
        }
        if let Some(&cached) = lock(&shared.varied_advances).get(&glyph) {
            return cached;
        }
        if !admit(u64::from(self.glyph_outline_cost(glyph))) {
            return plain();
        }
        let advance = face.glyph_hor_advance(gid);
        lock(&shared.varied_advances).insert(glyph, advance);
        advance
    }

    /// The horizontal advance of `glyph` in font design units, as
    /// [`crate::Font::glyph_advance`] reads it before scaling: the `hmtx`
    /// advance, varied for a variable font when that is affordable.
    /// `None` for a glyph without an advance and for dataless typefaces.
    ///
    /// One call is bounded by the per-glyph budgets; code that reads the
    /// advances of many glyphs should share a budget between them with
    /// [`Self::glyph_advance_units_with_budget`].
    #[must_use]
    pub fn glyph_advance_units(&self, glyph: u16) -> Option<u16> {
        self.hor_advance(glyph, |_| true)
    }

    /// [`Self::glyph_advance_units`], charging `budget` when the advance
    /// has to be computed from the glyph's `gvar` data (a variable font
    /// without `HVAR`; once per typeface and glyph). When the budget does
    /// not cover that, the unvaried `hmtx` advance is returned.
    #[must_use]
    pub fn glyph_advance_units_with_budget(
        &self,
        glyph: u16,
        budget: &mut crate::GlyphWorkBudget,
    ) -> Option<u16> {
        self.hor_advance(glyph, |work| budget.charge(work))
    }

    /// The glyph `ttf_parser::Face::glyph_index` maps `c` to, if any:
    /// the first Unicode `cmap` subtable that has the character decides.
    ///
    /// The subtables are selected once when the typeface is constructed
    /// (at most
    /// [`MAX_CMAP_UNICODE_SUBTABLES`](crate::admission::MAX_CMAP_UNICODE_SUBTABLES)
    /// of them; real fonts have one or two), and each is searched in
    /// constant or logarithmic time whatever its format. `None` for a
    /// character the font does not map and for dataless typefaces.
    #[must_use]
    pub fn lookup_glyph(&self, c: char) -> Option<u16> {
        self.lookup_glyph_counted(c).0
    }

    /// [`Self::lookup_glyph`], and the number of search steps it took in
    /// subtables this crate searches itself (`cmap` format 13 groups).
    pub(crate) fn lookup_glyph_counted(&self, c: char) -> (Option<u16>, u32) {
        let mut probes = 0;
        let glyph = self.parsed_face().and_then(|parsed| {
            parsed
                .cmap
                .iter()
                .find_map(|subtable| subtable.glyph_index(u32::from(c), &mut probes))
        });
        (glyph, probes)
    }

    /// Get the glyph ID for a character.
    ///
    /// Uses the font's cmap table via `ttf_parser` when font data is loaded.
    /// Falls back to returning the character code for ASCII when no font
    /// data is available (the default typeface has no backing font).
    #[must_use]
    pub fn char_to_glyph(&self, c: char) -> u16 {
        if self.shared.is_some() {
            return self.lookup_glyph(c).unwrap_or(0);
        }
        // Fallback for the dataless default typeface — just use the codepoint
        // for ASCII so existing non-data tests continue to produce non-zero
        // glyph IDs.
        if c.is_ascii() { c as u16 } else { 0 }
    }

    /// Get glyph IDs for a string.
    #[must_use]
    pub fn chars_to_glyphs(&self, chars: &str) -> Vec<u16> {
        chars.chars().map(|c| self.char_to_glyph(c)).collect()
    }

    /// Get direct access to font data (for shaping).
    ///
    /// For a font collection this is the whole collection; its face is
    /// [`Self::face_index`].
    #[must_use]
    pub fn font_data(&self) -> Option<&[u8]> {
        self.shared
            .as_deref()
            .map(|shared| shared.cell.borrow_dependent().tables.data())
    }

    /// The `SVG ` document of `glyph`, found through the per-typeface
    /// [`SvgIndex`] instead of the parser's linear record scan. `None`
    /// when the glyph has no document or the index could not be built
    /// within its budget.
    pub(crate) fn svg_document(&self, glyph: u16) -> Option<&[u8]> {
        let shared = self.shared.as_deref()?;
        let face = self.face()?;
        let svg = face.tables().svg?;
        let index = shared
            .svg_index
            .get_or_init(|| SvgIndex::build(self.table(b"SVG ")?, self.glyph_count))
            .as_ref()?;
        svg.documents.get(index.record(glyph)?).map(|doc| doc.data)
    }

    /// Whether the `SVG ` document index of this typeface could be built
    /// (`true` also when the font has no `SVG ` table).
    #[must_use]
    pub fn has_svg_index(&self) -> bool {
        let Some(shared) = self.shared.as_deref() else {
            return true;
        };
        let Some(svg) = self.table(b"SVG ") else {
            return true;
        };
        self.face().is_none_or(|face| face.tables().svg.is_none())
            || shared
                .svg_index
                .get_or_init(|| SvgIndex::build(svg, self.glyph_count))
                .is_some()
    }

    /// Get raw font metrics in design units.
    ///
    /// Returns `None` if this typeface has no backing font data. These
    /// metrics are cached on first access and do not require re-parsing.
    ///
    /// Consumers that need font-table metadata (PDF font descriptors,
    /// SVG text layout) can use this instead of manually invoking
    /// `ttf_parser::Face::parse()`.
    #[must_use]
    pub fn raw_metrics(&self) -> Option<RawFontMetrics> {
        let p = self.parsed()?;
        Some(RawFontMetrics {
            units_per_em: p.units_per_em,
            ascender: p.ascender,
            descender: p.descender,
            line_gap: p.line_gap,
            cap_height: p.cap_height,
            x_height: p.x_height,
            italic_angle: p.italic_angle,
            is_monospaced: p.is_monospaced,
            bbox: p.bbox,
            underline_position: p.underline_position,
            underline_thickness: p.underline_thickness,
            strikeout_position: p.strikeout_position,
            strikeout_thickness: p.strikeout_thickness,
            avg_char_width: p.avg_char_width,
        })
    }
}

/// A reference to a typeface (shared ownership).
pub type TypefaceRef = Arc<Typeface>;

#[cfg(test)]
mod tests {
    #[test]
    fn the_system_default_typeface_comes_already_parsed() {
        // Needs a system font; where there is none there is nothing to share.
        if let Some(typeface) = Typeface::system_default() {
            let parsed = typeface
                .shared
                .as_deref()
                .is_some_and(|shared| shared.parsed.get().is_some());
            assert!(parsed, "parsed before caching");
        }
    }

    #[test]
    fn only_clearly_transient_read_errors_are_retried() {
        use std::io::{Error, ErrorKind};
        assert!(super::is_transient(&Error::from(ErrorKind::Interrupted)));
        assert!(super::is_transient(&Error::from(ErrorKind::TimedOut)));
        #[cfg(unix)]
        assert!(super::is_transient(&Error::from_raw_os_error(24)));
        #[cfg(windows)]
        for code in [4, 32, 33] {
            assert!(
                super::is_transient(&Error::from_raw_os_error(code)),
                "{code}"
            );
        }
        assert!(!super::is_transient(&Error::from(ErrorKind::NotFound)));
        assert!(!super::is_transient(&Error::from(
            ErrorKind::PermissionDenied
        )));
        assert!(!super::is_transient(&Error::other("I/O error")));
    }

    use super::*;

    #[test]
    fn test_font_style() {
        let normal = FontStyle::NORMAL;
        assert_eq!(normal.weight, FontWeight::NORMAL);
        assert_eq!(normal.slant, FontSlant::Upright);

        let bold = FontStyle::BOLD;
        assert_eq!(bold.weight, FontWeight::BOLD);
    }

    #[test]
    fn test_typeface_default() {
        let tf = Typeface::default_typeface();
        assert_eq!(tf.family_name(), "sans-serif");
        assert!(!tf.is_bold());
        assert!(!tf.is_italic());
    }

    #[test]
    fn unique_ids_do_not_collide_across_constructors() {
        // Regression: `default_typeface` and `from_data` used separate
        // counters that both started at 1, so their ids collided.
        const DEMO_TTF: &[u8] = include_bytes!("../tests/fixtures/demo.ttf");
        let ids = [
            Typeface::default_typeface().unique_id(),
            Typeface::from_data(DEMO_TTF.to_vec()).unwrap().unique_id(),
            Typeface::default_typeface().unique_id(),
            Typeface::from_data(DEMO_TTF.to_vec()).unwrap().unique_id(),
        ];
        for (i, a) in ids.iter().enumerate() {
            for b in &ids[i + 1..] {
                assert_ne!(a, b, "typeface ids must be unique: {ids:?}");
            }
        }
    }

    #[test]
    fn from_data_index_rejects_out_of_range_index_for_plain_font() {
        const DEMO_TTF: &[u8] = include_bytes!("../tests/fixtures/demo.ttf");
        let tf = Typeface::from_data_index(DEMO_TTF.to_vec(), 0).expect("index 0");
        assert_eq!(tf.face_index(), 0);
        assert!(Typeface::from_data_index(DEMO_TTF.to_vec(), 1).is_none());
    }

    #[test]
    fn malformed_collection_headers_are_rejected_before_parsing() {
        const DEMO_TTF: &[u8] = include_bytes!("../tests/fixtures/demo.ttf");

        // Regression (fuzzer, 17 bytes): a `ttcf` header declaring
        // 0xB3000000 faces made ttf-parser compute a 12 GB offset table
        // and trip `debug_assert!(offset + len <= u32::MAX)` in
        // `Stream::read_bytes` — a panic in dev, test and fuzz builds.
        let fuzzed: [u8; 17] = [
            0x74, 0x74, 0x63, 0x66, 0x74, 0x72, 0x75, 0x65, 0xB3, 0x00, 0x00, 0x00, 0x3B, 0x2B,
            0x00, 0xFF, 0x40,
        ];
        assert_eq!(validated_face_count(&fuzzed), None);
        assert!(Typeface::from_data(fuzzed.to_vec()).is_none());
        assert!(Typeface::from_data_index(fuzzed.to_vec(), 7).is_none());
        let mgr = crate::DefaultFontMgr::new();
        assert!(crate::FontMgr::make_from_data(&mgr, &fuzzed, 0).is_none());

        let ttcf = |count: u32, offsets: &[u32], tail: &[u8]| {
            let mut d = b"ttcf".to_vec();
            d.extend_from_slice(&0x0001_0000u32.to_be_bytes());
            d.extend_from_slice(&count.to_be_bytes());
            for offset in offsets {
                d.extend_from_slice(&offset.to_be_bytes());
            }
            d.extend_from_slice(tail);
            d
        };
        let sfnt_header = [0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
        let cases = [
            ("maximum count", ttcf(u32::MAX, &[], &[0; 8])),
            ("count * 4 wraps u32", ttcf(0x4000_0000, &[], &[0; 8])),
            ("zero faces", ttcf(0, &[], &[0; 16])),
            ("offset table cut short", ttcf(2, &[20], &sfnt_header)),
            ("face offset past the end", ttcf(1, &[4096], &sfnt_header)),
            ("face header cut short", ttcf(1, &[16], &sfnt_header[..11])),
            ("face offset inside the header", ttcf(1, &[4], &sfnt_header)),
            (
                "face offset inside the offset table",
                ttcf(1, &[12], &sfnt_header),
            ),
            ("nested collection", ttcf(1, &[16], b"ttcf\0\0\0\0\0\0\0\0")),
        ];
        for (what, data) in &cases {
            assert_eq!(validated_face_count(data), None, "{what}");
            assert!(Typeface::from_data(data.clone()).is_none(), "{what}");
            assert!(
                Typeface::from_data_index(data.clone(), 1).is_none(),
                "{what}"
            );
        }

        // A structurally valid collection header is counted (the face
        // itself is then judged by the parser: no tables, so no font).
        let empty_face = ttcf(1, &[16], &sfnt_header);
        assert_eq!(validated_face_count(&empty_face), Some(1));
        assert!(Typeface::from_data(empty_face).is_none());

        // Plain fonts are one face; short data is none.
        assert_eq!(validated_face_count(DEMO_TTF), Some(1));
        assert!(Typeface::from_data(DEMO_TTF.to_vec()).is_some());
        assert_eq!(validated_face_count(&DEMO_TTF[..11]), None);
    }

    #[test]
    fn parser_panics_become_none() {
        assert_eq!(guard_parser(|| Some(3)), Some(3));
        assert_eq!(guard_parser(|| None::<u8>), None);
        let caught: Option<u8> = guard_parser(|| panic!("parser assertion"));
        assert_eq!(caught, None);
    }

    #[test]
    fn trusting_one_system_default_handle_does_not_trust_the_others() {
        let Some(first) = Typeface::system_default() else {
            return;
        };
        assert!(!first.is_trusted());
        first.set_trusted(true);
        // Regression: the flag lived in the state every handle of the
        // cached typeface shares, so this lifted the budgets process-wide.
        let second = Typeface::system_default().expect("cached");
        assert!(!second.is_trusted(), "a later caller's handle");
        assert!(first.is_trusted());
        let clone = first.clone();
        assert!(clone.is_trusted(), "clones share the flag");
        assert_eq!(first.unique_id(), second.unique_id());
        first.set_trusted(false);
        assert!(!clone.is_trusted());
    }

    #[test]
    fn test_system_default_has_real_glyphs_when_available() {
        // Machines without any of the well-known fonts (minimal containers)
        // legitimately get `None`; everywhere else the typeface must carry
        // real outlines, unlike the data-less `default_typeface`.
        let Some(tf) = Typeface::system_default() else {
            return;
        };
        assert!(tf.glyph_count() > 0);
        assert_ne!(tf.char_to_glyph('A'), 0, "system font must map 'A'");
        // Like Skia's cached default typeface: every call is the same face.
        let again = Typeface::system_default().expect("cached font stays available");
        assert_eq!(tf.unique_id(), again.unique_id());
        assert_eq!(
            tf.font_data().map(<[u8]>::as_ptr),
            again.font_data().map(<[u8]>::as_ptr),
            "font bytes must be shared, not re-read"
        );
    }

    #[test]
    fn test_char_to_glyph() {
        let tf = Typeface::default_typeface();
        assert_eq!(tf.char_to_glyph('A'), 65);
        assert_eq!(tf.char_to_glyph('a'), 97);
    }

    #[test]
    fn os2_avg_char_width_reads_signed_be_i16_at_offset_2() {
        // Synthetic OS/2 blob: version (offset 0..2) then xAvgCharWidth
        // (offset 2..4) big-endian. 0x02F9 = 761. Trailing bytes stand in
        // for the rest of the table and must be ignored.
        let table = [0x00, 0x04, 0x02, 0xF9, 0xAB, 0xCD];
        assert_eq!(os2_avg_char_width(&table), Some(761));
    }

    #[test]
    fn os2_avg_char_width_reads_negative_value() {
        // 0xFF9C big-endian as i16 is -100 — confirms the read is signed.
        let table = [0x00, 0x05, 0xFF, 0x9C];
        assert_eq!(os2_avg_char_width(&table), Some(-100));
    }

    #[test]
    fn os2_avg_char_width_len_guard_rejects_short_table() {
        // Fewer than 4 bytes cannot hold xAvgCharWidth; must yield None
        // rather than panic, so callers use the bbox fallback.
        assert_eq!(os2_avg_char_width(&[0x00, 0x04, 0x02]), None);
        assert_eq!(os2_avg_char_width(&[]), None);
    }

    /// Font bytes whose `as_ref` answers `benign` the first time and
    /// `hostile` after that: a safe (if perverse) `AsRef`.
    struct FlipBytes {
        calls: std::sync::atomic::AtomicUsize,
        benign: Vec<u8>,
        hostile: Vec<u8>,
    }

    impl AsRef<[u8]> for FlipBytes {
        fn as_ref(&self) -> &[u8] {
            if self.calls.fetch_add(1, std::sync::atomic::Ordering::SeqCst) == 0 {
                &self.benign
            } else {
                &self.hostile
            }
        }
    }

    #[test]
    fn shared_bytes_are_read_once_and_only_the_validated_bytes_are_used() {
        // Regression: `as_ref` was called separately for validation, for
        // parsing, for the shaping face and for `font_data`, so bytes that
        // changed between calls reached the shaper without the admission
        // checks or the layout budget ever seeing them.
        use crate::test_fonts::{aliased_lookup, layout_table_of, mapped_font, single_subst};
        let benign = mapped_font(2, &[(u32::from('A'), 1)], vec![]);
        let gsub = layout_table_of(&[aliased_lookup(1, 1, &single_subst(&[1]))], *b"liga");
        let hostile = mapped_font(2, &[(u32::from('A'), 1)], vec![(b"GSUB", gsub)]);
        let bytes = Arc::new(FlipBytes {
            calls: std::sync::atomic::AtomicUsize::new(0),
            benign: benign.clone(),
            hostile,
        });
        let tf = Typeface::from_shared_data(bytes, 0).expect("benign bytes parse");
        assert!(
            tf.font_data() == Some(benign.as_slice()),
            "font_data must be the validated bytes"
        );
        assert!(tf.table(b"GSUB").is_none());
        #[cfg(feature = "shaping")]
        assert!(
            tf.shaping_face()
                .is_none_or(|face| face.tables().gsub.is_none()),
            "the shaping face must not be built from bytes that were never validated"
        );
    }

    /// An `OS/2` table of `version` with the given `fsSelection`.
    fn os2_with_selection(version: u16, fs_selection: u16) -> Vec<u8> {
        let mut t = vec![0u8; 96];
        t[0..2].copy_from_slice(&version.to_be_bytes());
        t[4..6].copy_from_slice(&400u16.to_be_bytes()); // usWeightClass
        t[6..8].copy_from_slice(&5u16.to_be_bytes()); // usWidthClass
        t[62..64].copy_from_slice(&fs_selection.to_be_bytes());
        t
    }

    /// A version 3 `post` table with the given `italicAngle` in degrees.
    fn post_with_italic_angle(degrees: i16) -> Vec<u8> {
        let mut t = vec![0u8; 32];
        t[0..4].copy_from_slice(&0x0003_0000u32.to_be_bytes());
        t[4..6].copy_from_slice(&degrees.to_be_bytes());
        t
    }

    #[test]
    fn slant_comes_from_the_style_bits_not_the_italic_angle() {
        // Regression: `ttf_parser::Face::is_italic` also answers `true` for
        // a nonzero `post.italicAngle`, which made every oblique font (and
        // upright fonts with a slanted angle) report `Italic`. Skia takes
        // the slant from `OS/2.fsSelection` (bit 9 oblique, which wins;
        // bit 0 italic) and ignores the angle.
        use crate::test_fonts::mapped_font;
        let slant = |extra: Vec<(&'static [u8; 4], Vec<u8>)>| {
            Typeface::from_data(mapped_font(2, &[(u32::from('A'), 1)], extra))
                .expect("font parses")
                .style()
                .slant
        };
        let oblique = 1 << 9;
        let italic = 1;
        assert_eq!(
            slant(vec![
                (b"OS/2", os2_with_selection(4, oblique)),
                (b"post", post_with_italic_angle(-12)),
            ]),
            FontSlant::Oblique
        );
        assert_eq!(
            slant(vec![
                (b"OS/2", os2_with_selection(4, oblique | italic)),
                (b"post", post_with_italic_angle(-12)),
            ]),
            FontSlant::Oblique
        );
        assert_eq!(
            slant(vec![
                (b"OS/2", os2_with_selection(4, 0)),
                (b"post", post_with_italic_angle(-12)),
            ]),
            FontSlant::Upright
        );
        assert_eq!(
            slant(vec![(b"OS/2", os2_with_selection(4, italic))]),
            FontSlant::Italic
        );
        assert_eq!(slant(vec![]), FontSlant::Upright);

        // Without `OS/2`, FreeType's italic flag comes from `head.macStyle`.
        let mut font = mapped_font(2, &[(u32::from('A'), 1)], vec![]);
        let head = TableDirectory::parse(&font, 0)
            .and_then(|tables| tables.table(b"head"))
            .map(|head| head.as_ptr() as usize - font.as_ptr() as usize)
            .expect("head");
        font[head + 45] |= 2; // macStyle: italic
        let tf = Typeface::from_data(font).expect("font parses");
        assert_eq!(tf.style().slant, FontSlant::Italic);
    }
}
