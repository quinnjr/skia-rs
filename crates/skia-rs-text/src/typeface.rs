//! Typeface (font face) abstraction.
//!
//! A typeface represents a specific font file or font family member.

use crate::cff_budget::CffBudget;
use crate::glyph_budget::{ColrBudget, GlyfBudget};
use std::sync::{Arc, OnceLock};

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
/// This avoids re-parsing the font tables for every metrics query.
/// Per-glyph operations (outlines, bounding boxes) still require
/// re-parsing because `ttf_parser::Face` methods borrow from the
/// font data with a lifetime.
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
    /// Font data (if loaded from bytes).
    data: Option<Arc<Vec<u8>>>,
    /// Units per EM.
    units_per_em: u16,
    /// Number of glyphs.
    glyph_count: u16,
    /// Index of this face within its font collection (0 for plain fonts).
    face_index: u32,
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
}

/// Largest font file handed to the parsers. Every offset in the format is
/// 32-bit; keeping the data under 2 GiB keeps `offset + length` of any
/// in-bounds read below `u32::MAX`, which the parser asserts on.
const MAX_FONT_DATA_LEN: usize = i32::MAX as usize;

/// Size of the fixed part of an sfnt / `ttcf` header.
const FONT_HEADER_LEN: usize = 12;

fn be_u32_at(data: &[u8], at: usize) -> Option<u64> {
    let b = data.get(at..at.checked_add(4)?)?;
    Some(u64::from(u32::from_be_bytes([b[0], b[1], b[2], b[3]])))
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
    let count = be_u32_at(data, 8)?;
    let table_end = 12 + count.checked_mul(4)?;
    if count == 0 || table_end > len {
        return None;
    }
    for i in 0..usize::try_from(count).ok()? {
        let offset = be_u32_at(data, FONT_HEADER_LEN + i * 4)?;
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

impl Typeface {
    /// Create a default typeface.
    #[must_use]
    pub fn default_typeface() -> Self {
        Self {
            family_name: "sans-serif".to_string(),
            style: FontStyle::NORMAL,
            id: next_typeface_id(),
            data: None,
            units_per_em: 2048,
            glyph_count: 256,
            face_index: 0,
            parsed: OnceLock::new(),
            glyf_budget: OnceLock::new(),
            colr_budget: OnceLock::new(),
            cff_budget: OnceLock::new(),
            costly_metric_variations: OnceLock::new(),
        }
    }

    /// Create a typeface from font data.
    ///
    /// The data is parsed with `ttf_parser` to extract real `units_per_em`,
    /// glyph count, family name, and style flags. Returns `None` if the data
    /// is not a valid OpenType/TrueType font (or collection, index 0).
    #[must_use]
    pub fn from_data(data: Vec<u8>) -> Option<Self> {
        Self::from_data_index(data, 0)
    }

    /// Create a typeface from face `index` of the given font data.
    ///
    /// For a TrueType/OpenType collection (`.ttc`/`.otc`) `index` selects
    /// the face; for a plain font file only index 0 exists. Returns `None`
    /// when the data is not a valid font or `index` is out of range —
    /// never a different face than the one asked for.
    ///
    /// The container (including a collection's offset table, see
    /// [`validated_face_count`]) is validated before the bytes reach the
    /// font parser, and a parser panic on hostile table data is reported
    /// as `None`.
    ///
    /// Corresponds to the `ttcIndex` argument of Skia's
    /// `SkFontMgr::makeFromData`.
    #[must_use]
    pub fn from_data_index(data: Vec<u8>, index: u32) -> Option<Self> {
        // Validate the container before any parser sees the bytes.
        validate_font_container(&data, index)?;

        // Last resort behind the validation above: `ttf-parser` carries
        // debug assertions on length arithmetic that hostile table headers
        // can still trip in builds with debug assertions enabled. A panic
        // while parsing means "not a usable font", not a crashed caller.
        let (units_per_em, glyph_count, family_name, weight, slant, width) = guard_parser(|| {
            let face = ttf_parser::Face::parse(&data, index).ok()?;

            // `cmap` subtables are parsed lazily on every lookup; parse
            // each once here so a subtable that trips an assertion
            // rejects the font instead of panicking in `char_to_glyph`.
            if let Some(cmap) = face.tables().cmap {
                for i in 0..cmap.subtables.len() {
                    let _ = cmap.subtables.get(i);
                }
            }

            // Pull the first English family name from the name table if
            // present.
            let family_name = face
                .names()
                .into_iter()
                .find(|n| n.name_id == ttf_parser::name_id::FAMILY && n.is_unicode())
                .and_then(|n| n.to_string())
                .unwrap_or_else(|| "Unknown".to_string());

            let weight = FontWeight(face.weight().to_number());
            let slant = if face.is_italic() {
                FontSlant::Italic
            } else if face.is_oblique() {
                FontSlant::Oblique
            } else {
                FontSlant::Upright
            };
            let width = FontWidth(u8::try_from(face.width().to_number()).unwrap_or(u8::MAX));
            Some((
                face.units_per_em(),
                face.number_of_glyphs(),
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
            data: Some(Arc::new(data)),
            units_per_em,
            glyph_count,
            face_index: index,
            parsed: OnceLock::new(),
            glyf_budget: OnceLock::new(),
            colr_budget: OnceLock::new(),
            cff_budget: OnceLock::new(),
            costly_metric_variations: OnceLock::new(),
        })
    }

    /// Get the family name.
    #[inline]
    pub fn family_name(&self) -> &str {
        &self.family_name
    }

    /// Get the font style.
    #[inline]
    pub const fn style(&self) -> FontStyle {
        self.style
    }

    /// Get the unique ID.
    #[inline]
    pub const fn unique_id(&self) -> u32 {
        self.id
    }

    /// Get the index of this face within its font collection.
    ///
    /// Always 0 for typefaces loaded from a plain (non-collection) font
    /// file and for the dataless default typeface.
    #[inline]
    pub const fn face_index(&self) -> u32 {
        self.face_index
    }

    /// Parse the backing font data as a `ttf_parser::Face` for this
    /// typeface's collection index. `None` for dataless typefaces.
    pub(crate) fn face(&self) -> Option<ttf_parser::Face<'_>> {
        ttf_parser::Face::parse(self.font_data()?, self.face_index).ok()
    }

    /// Get units per EM.
    #[inline]
    pub const fn units_per_em(&self) -> u16 {
        self.units_per_em
    }

    /// Get the number of glyphs.
    #[inline]
    pub const fn glyph_count(&self) -> u16 {
        self.glyph_count
    }

    /// Check if this is a bold typeface.
    #[inline]
    pub const fn is_bold(&self) -> bool {
        self.style.weight.0 >= FontWeight::BOLD.0
    }

    /// Check if this is an italic typeface.
    #[inline]
    pub fn is_italic(&self) -> bool {
        self.style.slant != FontSlant::Upright
    }

    /// Check if this typeface has fixed width glyphs.
    ///
    /// Reads the `post` table's `isFixedPitch` flag via `ttf_parser`. Returns
    /// `false` for dataless typefaces (no `post` table is loaded).
    pub fn is_fixed_pitch(&self) -> bool {
        self.parsed().is_some_and(|p| p.is_monospaced)
    }

    /// Get cached parsed metadata if font data is available.
    ///
    /// This parses the font once on first access and caches the result.
    /// Returns `None` if this typeface has no backing font data.
    fn parsed(&self) -> Option<&ParsedTypeface> {
        self.parsed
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
                    italic_angle: face.italic_angle().unwrap_or(0.0),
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
                    avg_char_width: face
                        .raw_face()
                        .table(ttf_parser::Tag::from_bytes(b"OS/2"))
                        .and_then(os2_avg_char_width),
                })
            })
            .as_ref()
    }

    /// Composite-glyph budget for this face, computed once from the raw
    /// `glyf`/`loca` tables of the selected collection face.
    fn glyf_budget(&self) -> Option<&GlyfBudget> {
        self.glyf_budget
            .get_or_init(|| {
                let face = self.face()?;
                let raw = face.raw_face();
                let glyf = raw.table(ttf_parser::Tag::from_bytes(b"glyf"))?;
                let loca = raw.table(ttf_parser::Tag::from_bytes(b"loca"))?;
                let head = raw.table(ttf_parser::Tag::from_bytes(b"head"))?;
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
                    raw.table(ttf_parser::Tag::from_bytes(b"gvar")),
                    face.variation_axes().len(),
                ))
            })
            .as_ref()
    }

    /// Charstring budget for this face, computed once from the raw
    /// `CFF ` / `CFF2` table of the selected collection face. Only tables
    /// the real parser accepted are analysed.
    fn cff_budget(&self) -> Option<&CffBudget> {
        self.cff_budget
            .get_or_init(|| {
                let face = self.face()?;
                let raw = face.raw_face();
                if let Some(cff) = face.tables().cff.as_ref() {
                    return Some(
                        raw.table(ttf_parser::Tag::from_bytes(b"CFF "))
                            .map_or_else(CffBudget::refuse_all, |data| {
                                CffBudget::compute_cff1(data, cff.number_of_glyphs())
                            }),
                    );
                }
                face.tables().cff2.as_ref()?;
                Some(
                    raw.table(ttf_parser::Tag::from_bytes(b"CFF2"))
                        .map_or_else(CffBudget::refuse_all, CffBudget::compute_cff2),
                )
            })
            .as_ref()
    }

    /// `COLR` paint-graph budget for this face, computed once from the raw
    /// table of the selected collection face.
    fn colr_budget(&self) -> Option<&ColrBudget> {
        self.colr_budget
            .get_or_init(|| {
                let face = self.face()?;
                let colr = face
                    .raw_face()
                    .table(ttf_parser::Tag::from_bytes(b"COLR"))?;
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
        *self.costly_metric_variations.get_or_init(|| {
            let Some(face) = self.face() else {
                return false;
            };
            let axes = face.variation_axes().len();
            if axes == 0 {
                return false;
            }
            let raw = face.raw_face();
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
                let Some(table) = raw.table(ttf_parser::Tag::from_bytes(tag)) else {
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
    /// contains a cycle, or nests deeper than the parser supports.
    /// [`crate::Font::glyph_color_layers`] returns `None` for such glyphs.
    /// Computed once per typeface and cached; always `true` for fonts
    /// without a `COLR` table.
    #[must_use]
    pub fn is_color_glyph_bounded(&self, glyph: u16) -> bool {
        self.colr_budget().is_none_or(|b| b.is_bounded(glyph))
    }

    /// Get the glyph ID for a character.
    ///
    /// Uses the font's cmap table via `ttf_parser` when font data is loaded.
    /// Falls back to returning the character code for ASCII when no font
    /// data is available (the default typeface has no backing font).
    pub fn char_to_glyph(&self, c: char) -> u16 {
        if let Some(face) = self.face() {
            return face.glyph_index(c).map_or(0, |g| g.0);
        }
        // Fallback for the dataless default typeface — just use the codepoint
        // for ASCII so existing non-data tests continue to produce non-zero
        // glyph IDs.
        if c.is_ascii() { c as u16 } else { 0 }
    }

    /// Get glyph IDs for a string.
    pub fn chars_to_glyphs(&self, chars: &str) -> Vec<u16> {
        chars.chars().map(|c| self.char_to_glyph(c)).collect()
    }

    /// Get direct access to font data (for shaping).
    pub fn font_data(&self) -> Option<&[u8]> {
        self.data.as_ref().map(|d| d.as_slice())
    }

    /// Get raw font metrics in design units.
    ///
    /// Returns `None` if this typeface has no backing font data. These
    /// metrics are cached on first access and do not require re-parsing.
    ///
    /// Consumers that need font-table metadata (PDF font descriptors,
    /// SVG text layout) can use this instead of manually invoking
    /// `ttf_parser::Face::parse()`.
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
}
