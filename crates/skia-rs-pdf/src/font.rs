//! PDF font embedding support.
//!
//! This module provides font embedding for PDF documents, including:
//! - Type 1 standard fonts (14 built-in)
//! - TrueType font embedding with real metrics from the `hhea` / `OS/2` /
//!   `post` / `hmtx` / `cmap` tables via `ttf-parser`
//! - Accurate per-glyph widths pulled from the font's `hmtx` table
//! - Character usage tracking for `ToUnicode` `CMap` generation
//! - Byte-level `glyf`/`loca` subsetting: the emitted `FontFile2` stream
//!   contains only the glyph outlines actually referenced by drawn text
//!   (plus their composite-glyph dependencies and `.notdef`), while
//!   `cmap`/`hmtx`/`hhea`/`OS/2`/`post`/`name`/`head`/`maxp` are preserved
//!   unchanged so character-code-based access via `WinAnsiEncoding` keeps
//!   working. A six-letter subset prefix is prepended to the `BaseFont` name
//!   per PDF convention.

use crate::document::PdfError;
use crate::syntax::escape_pdf_name;
use skia_rs_core::Scalar;
use skia_rs_core::cast::{floor_to_i32, saturate_to_i32};
use std::collections::{BTreeMap, HashMap};
use std::fmt::Write as _;

pub(crate) mod subset;

/// Font type for PDF embedding.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PdfFontType {
    /// Type 1 standard font (14 built-in).
    Type1,
    /// TrueType font.
    TrueType,
    /// OpenType font with CFF outlines.
    OpenTypeCff,
    /// Type 0 (composite) font for CID fonts.
    Type0,
}

/// Standard PDF fonts (the 14 base fonts).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum StandardFont {
    /// Times Roman.
    TimesRoman,
    /// Times Bold.
    TimesBold,
    /// Times Italic.
    TimesItalic,
    /// Times Bold Italic.
    TimesBoldItalic,
    /// Helvetica.
    Helvetica,
    /// Helvetica Bold.
    HelveticaBold,
    /// Helvetica Oblique.
    HelveticaOblique,
    /// Helvetica Bold Oblique.
    HelveticaBoldOblique,
    /// Courier.
    Courier,
    /// Courier Bold.
    CourierBold,
    /// Courier Oblique.
    CourierOblique,
    /// Courier Bold Oblique.
    CourierBoldOblique,
    /// Symbol.
    Symbol,
    /// Zapf Dingbats.
    ZapfDingbats,
}

impl StandardFont {
    /// Get the PDF base font name.
    #[must_use]
    pub const fn pdf_name(&self) -> &'static str {
        match self {
            Self::TimesRoman => "Times-Roman",
            Self::TimesBold => "Times-Bold",
            Self::TimesItalic => "Times-Italic",
            Self::TimesBoldItalic => "Times-BoldItalic",
            Self::Helvetica => "Helvetica",
            Self::HelveticaBold => "Helvetica-Bold",
            Self::HelveticaOblique => "Helvetica-Oblique",
            Self::HelveticaBoldOblique => "Helvetica-BoldOblique",
            Self::Courier => "Courier",
            Self::CourierBold => "Courier-Bold",
            Self::CourierOblique => "Courier-Oblique",
            Self::CourierBoldOblique => "Courier-BoldOblique",
            Self::Symbol => "Symbol",
            Self::ZapfDingbats => "ZapfDingbats",
        }
    }

    /// Get the encoding, if the font declares one.
    ///
    /// Symbol and `ZapfDingbats` are inherently symbolic fonts whose glyphs
    /// are only reachable through their *built-in* encoding (PDF 32000-1
    /// §9.6.6.2); declaring `/Encoding /StandardEncoding` for them is
    /// wrong (`StandardEncoding` has no entries for their glyph names) and
    /// PDF/A validators flag it. Per spec, symbolic simple fonts should
    /// omit `/Encoding` entirely so the reader uses the font's built-in
    /// one.
    #[must_use]
    pub const fn encoding(&self) -> Option<&'static str> {
        match self {
            Self::Symbol | Self::ZapfDingbats => None,
            _ => Some("WinAnsiEncoding"),
        }
    }
}

/// A PDF font resource.
#[derive(Debug, Clone)]
pub struct PdfFont {
    /// Font type.
    pub font_type: PdfFontType,
    /// Base font name.
    pub base_font: String,
    /// Object ID (assigned when writing).
    pub object_id: Option<u32>,
    /// Font descriptor object ID.
    pub descriptor_id: Option<u32>,
    /// Font encoding. `None` means "use the font's built-in encoding" —
    /// required for symbolic fonts like Symbol/ZapfDingbats, which have no
    /// entries in `StandardEncoding` or `WinAnsiEncoding`.
    pub encoding: Option<String>,
    /// Embedded font data (for TrueType/OpenType).
    pub font_data: Option<Vec<u8>>,
    /// Font flags.
    pub flags: u32,
    /// Italic angle.
    pub italic_angle: Scalar,
    /// Ascender.
    pub ascender: Scalar,
    /// Descender.
    pub descender: Scalar,
    /// Cap height.
    pub cap_height: Scalar,
    /// Stem vertical width.
    pub stem_v: Scalar,
    /// Font bounding box.
    pub bbox: [Scalar; 4],
    /// Character widths — map from character code to advance in PDF glyph
    /// units (1/1000 em). Keyed by the character *code used in the content
    /// stream*, which for TrueType-with-WinAnsi is the Unicode BMP code
    /// point for characters in `WinAnsi` and for Type1 is the standard font's
    /// fixed table.
    pub widths: HashMap<u16, u16>,
    /// First character code.
    pub first_char: u16,
    /// Last character code.
    pub last_char: u16,
    /// Glyph ids used (for future byte-level subsetting).
    pub used_glyphs: Vec<u16>,
    /// Characters used (for `ToUnicode` `CMap` generation).
    pub used_chars: BTreeMap<u32, char>,
    /// `ToUnicode` `CMap`.
    pub to_unicode: Option<String>,
    /// Subset tag (six uppercase ASCII letters) prepended to the `BaseFont`
    /// when the font is actually embedded.
    pub subset_tag: Option<String>,
    /// The embedded font data parsed once, when the font was created:
    /// character-to-glyph lookups and `.notdef` metrics reuse it instead
    /// of re-parsing `font_data` for every character. `None` only for
    /// fonts without data: font data is embedded only once the text
    /// stack has admitted it as this typeface.
    typeface: Option<std::sync::Arc<skia_rs_text::Typeface>>,
    /// Characters recorded through [`PdfFont::record_char`] for which the
    /// embedded font program has no glyph.
    missing_chars: std::collections::BTreeSet<char>,
}

impl PdfFont {
    /// Create a new standard Type 1 font.
    #[must_use]
    pub fn standard(font: StandardFont) -> Self {
        Self {
            font_type: PdfFontType::Type1,
            base_font: font.pdf_name().to_string(),
            object_id: None,
            descriptor_id: None,
            encoding: font.encoding().map(std::string::ToString::to_string),
            font_data: None,
            flags: 0,
            italic_angle: 0.0,
            ascender: 750.0,
            descender: -250.0,
            cap_height: 700.0,
            stem_v: 80.0,
            bbox: [-200.0, -300.0, 1200.0, 1000.0],
            widths: HashMap::new(),
            first_char: 32,
            last_char: 255,
            used_glyphs: Vec::new(),
            used_chars: BTreeMap::new(),
            to_unicode: None,
            subset_tag: None,
            typeface: None,
            missing_chars: std::collections::BTreeSet::new(),
        }
    }

    /// Create a TrueType font from font data.
    ///
    /// Parses the font tables to populate accurate metrics and per-glyph
    /// widths, and assigns a deterministic subset tag based on the font
    /// data so the `BaseFont` name matches PDF conventions for embedded
    /// subsets. The embedded `FontFile2` stream is produced at emit time by
    /// the `subset` module: it prunes the `glyf`/`loca` tables to contain
    /// only the used glyphs (plus composite dependencies and `.notdef`)
    /// while preserving every other table — callers do not need to do
    /// anything special; draws via [`PdfCanvas::draw_text`](crate::PdfCanvas::draw_text)
    /// record usage automatically.
    ///
    /// # Invalid font data
    ///
    /// Only single-face, `glyf`-flavoured TrueType data can be embedded as a
    /// `FontFile2` stream. If `data` is anything else (CFF-flavoured
    /// OpenType, a `.ttc` collection, truncated or garbage bytes) this
    /// constructor cannot report an error, so it falls back to the standard
    /// Helvetica font ([`PdfFont::standard`]) — the document stays a valid
    /// PDF and nothing unparseable is embedded. Use
    /// [`try_truetype`](Self::try_truetype) to get an error instead.
    #[must_use]
    pub fn truetype(name: &str, data: Vec<u8>) -> Self {
        Self::try_truetype(name, data).unwrap_or_else(|_| Self::standard(StandardFont::Helvetica))
    }

    /// Fallible variant of [`truetype`](Self::truetype).
    ///
    /// # Errors
    ///
    /// Returns [`PdfError::Unsupported`] when `data` is not a single-face
    /// TrueType font with `glyf`/`loca`/`head`/`maxp` tables, or is a
    /// font `skia_rs_text::Typeface::from_data` does not admit (see
    /// `skia_rs_text::admission`): every metric, width and character
    /// map read goes through that typeface and its budgets.
    pub fn try_truetype(name: &str, data: Vec<u8>) -> Result<Self, PdfError> {
        let typeface = validate_font_data(name, &data)?;
        Ok(Self::truetype_admitted(name, data, typeface))
    }

    /// Build a simple TrueType font from data admitted as `typeface`.
    fn truetype_admitted(
        name: &str,
        data: Vec<u8>,
        typeface: std::sync::Arc<skia_rs_text::Typeface>,
    ) -> Self {
        let metrics = truetype_metrics(&typeface);
        let subset_tag = subset_tag_for(&data, name);
        let typeface = Some(typeface);

        Self {
            font_type: PdfFontType::TrueType,
            base_font: name.to_string(),
            object_id: None,
            descriptor_id: None,
            encoding: Some("WinAnsiEncoding".to_string()),
            font_data: Some(data),
            flags: metrics.flags,
            italic_angle: metrics.italic_angle,
            ascender: metrics.ascender,
            descender: metrics.descender,
            cap_height: metrics.cap_height,
            stem_v: metrics.stem_v,
            bbox: metrics.bbox,
            widths: metrics.widths,
            first_char: metrics.first_char,
            last_char: metrics.last_char,
            used_glyphs: Vec::new(),
            used_chars: BTreeMap::new(),
            to_unicode: None,
            subset_tag: Some(subset_tag),
            typeface,
            missing_chars: std::collections::BTreeSet::new(),
        }
    }

    /// Create a Type0 (composite) font wrapping TrueType outlines, with a
    /// `CIDFontType2` descendant addressed via `/CIDToGIDMap /Identity`
    /// (PDF 32000-1 §9.7.4). Shares metric parsing with
    /// [`truetype`](Self::truetype); the font dictionary is emitted with
    /// `/Encoding /Identity-H` and a `/DescendantFonts` array (instead of
    /// `/Widths` + `/Encoding`), so a compliant reader interprets the
    /// content stream's text strings as 2-byte CIDs rather than 1-byte
    /// `WinAnsi` codes.
    ///
    /// **Limitation:** only the `/DescendantFonts` structure (widths,
    /// `FontFile2`, `CIDSystemInfo`, etc.) is implemented today. Live
    /// per-glyph CID text drawing — shaping a string into glyph ids and
    /// emitting the matching 2-byte codes plus a CID-keyed `ToUnicode` `CMap` —
    /// is not yet implemented. Calling
    /// [`PdfCanvas::draw_text`](crate::PdfCanvas::draw_text) or
    /// [`PdfCanvas::draw_text_with_font`](crate::PdfCanvas::draw_text_with_font)
    /// against a font returned from this constructor returns
    /// `Err(PdfError::Unsupported)` rather than silently emitting invalid
    /// 1-byte codes against the `/Identity-H` encoding. Use
    /// [`truetype`](Self::truetype) if you need to draw live text today.
    ///
    /// # Invalid font data
    ///
    /// As with [`truetype`](Self::truetype), data that is not an embeddable
    /// TrueType font makes this constructor fall back to the standard
    /// Helvetica font. Use [`try_truetype_cid`](Self::try_truetype_cid) to
    /// get an error instead.
    #[must_use]
    pub fn truetype_cid(name: &str, data: Vec<u8>) -> Self {
        Self::try_truetype_cid(name, data)
            .unwrap_or_else(|_| Self::standard(StandardFont::Helvetica))
    }

    /// Fallible variant of [`truetype_cid`](Self::truetype_cid).
    ///
    /// # Errors
    ///
    /// Returns [`PdfError::Unsupported`] when `data` is not a single-face
    /// TrueType font with `glyf`/`loca`/`head`/`maxp` tables that
    /// `ttf-parser` can parse.
    pub fn try_truetype_cid(name: &str, data: Vec<u8>) -> Result<Self, PdfError> {
        let typeface = validate_font_data(name, &data)?;
        Ok(Self::truetype_cid_admitted(name, data, typeface))
    }

    /// Build a Type0 font from data admitted as `typeface`.
    fn truetype_cid_admitted(
        name: &str,
        data: Vec<u8>,
        typeface: std::sync::Arc<skia_rs_text::Typeface>,
    ) -> Self {
        let metrics = truetype_metrics(&typeface);
        let subset_tag = subset_tag_for(&data, name);
        let typeface = Some(typeface);

        Self {
            font_type: PdfFontType::Type0,
            base_font: name.to_string(),
            object_id: None,
            descriptor_id: None,
            encoding: None,
            font_data: Some(data),
            flags: metrics.flags,
            italic_angle: metrics.italic_angle,
            ascender: metrics.ascender,
            descender: metrics.descender,
            cap_height: metrics.cap_height,
            stem_v: metrics.stem_v,
            bbox: metrics.bbox,
            widths: metrics.widths,
            first_char: metrics.first_char,
            last_char: metrics.last_char,
            used_glyphs: Vec::new(),
            used_chars: BTreeMap::new(),
            to_unicode: None,
            subset_tag: Some(subset_tag),
            typeface,
            missing_chars: std::collections::BTreeSet::new(),
        }
    }

    /// Mark a glyph as used (for subsetting).
    pub fn use_glyph(&mut self, glyph_id: u16) {
        if !self.used_glyphs.contains(&glyph_id) {
            self.used_glyphs.push(glyph_id);
        }
    }

    /// Record that a character was used in drawn text.
    ///
    /// Called by [`crate::PdfCanvas::draw_text`] for every character that
    /// ends up in the content stream. The recorded set is consumed by
    /// [`generate_to_unicode`](Self::generate_to_unicode) to produce a
    /// `ToUnicode` `CMap` that covers the actual characters used.
    pub fn record_char(&mut self, c: char) {
        let code = c as u32;
        self.used_chars.entry(code).or_insert(c);
        // Also flag the glyph as used if we can resolve it from the font.
        // The lookup goes through the typeface parsed when the font was
        // created — never a fresh parse of the font per character.
        if self.font_data.is_some()
            && let Some(typeface) = self.typeface.as_ref()
        {
            if let Some(gid) = typeface.lookup_glyph(c) {
                self.use_glyph(gid);
            } else {
                self.missing_chars.insert(c);
            }
        }
    }

    /// Characters drawn through this font (see
    /// [`record_char`](Self::record_char)) that the embedded font program
    /// has no glyph for, in code-point order.
    ///
    /// A reader shows such a character with the font's `.notdef` glyph.
    /// PDF/A forbids referencing `.notdef`, so
    /// [`PdfDocument::validate_pdfa`](crate::PdfDocument::validate_pdfa)
    /// reports every font for which this is non-empty. Always empty for the
    /// standard 14 fonts, whose programs are not embedded.
    pub fn missing_chars(&self) -> impl Iterator<Item = char> + '_ {
        self.missing_chars.iter().copied()
    }

    /// Return the `BaseFont` name as it should appear in PDF, including the
    /// `XXXXXX+` subset prefix when one is assigned.
    ///
    /// The result is the body of a PDF name object (everything after the
    /// leading `/`): spaces are removed, and delimiters, `#` and non-ASCII
    /// bytes are `#xx`-escaped per PDF 32000-1 §7.3.5, so a caller-supplied
    /// font name can never terminate the name token or inject syntax.
    #[must_use]
    pub fn pdf_base_font(&self) -> String {
        let bare = escape_pdf_name(&self.base_font.replace(' ', ""));
        match self.subset_tag {
            Some(ref tag) => format!("{}+{bare}", escape_pdf_name(tag)),
            None => bare,
        }
    }

    /// Advance of the font's `.notdef` glyph (glyph 0) in PDF glyph units
    /// (1/1000 em), or 0 when the font carries no parseable data. This is
    /// the width of every character code the font has no glyph for.
    pub(crate) fn notdef_width(&self) -> u16 {
        let Some(typeface) = self.typeface.as_ref().filter(|_| self.font_data.is_some()) else {
            return 0;
        };
        // The typeface was parsed once, when the font was created.
        let upem = typeface.units_per_em();
        if upem == 0 {
            return 0;
        }
        typeface.glyph_advance_units(0).map_or(0, |advance| {
            let scaled = Scalar::from(advance) * 1000.0 / Scalar::from(upem);
            u16::try_from(floor_to_i32(scaled)).unwrap_or(0)
        })
    }

    /// Whether this font's outlines are embedded in the PDF as a
    /// `FontFile2` stream: true for TrueType / Type0 fonts that carry font
    /// data, false for the standard 14 fonts and for any font whose data is
    /// missing (those are written as non-embedded standard fonts).
    #[must_use]
    pub const fn is_embedded(&self) -> bool {
        matches!(self.font_type, PdfFontType::TrueType | PdfFontType::Type0)
            && self.font_data.is_some()
    }

    /// Whether a `/ToUnicode` `CMap` is written for this font.
    ///
    /// Symbolic standard fonts (Symbol, `ZapfDingbats` — Type1 with no
    /// declared `/Encoding`) use a built-in encoding whose codes do not map
    /// to the Latin characters a `WinAnsi`-based `CMap` would claim, so no
    /// `CMap` is emitted for them and readers fall back to their own
    /// knowledge of those fonts.
    #[must_use]
    pub const fn has_to_unicode(&self) -> bool {
        !(matches!(self.font_type, PdfFontType::Type1) && self.encoding.is_none())
    }

    /// Generate the `CIDFontType2` descendant font dictionary referenced
    /// from a `Type0` font's `/DescendantFonts` array (PDF 32000-1 §9.7.4,
    /// §9.7.6).
    ///
    /// `font_descriptor_id` is the object id of this font's
    /// `/FontDescriptor`. `/CIDToGIDMap` is `/Identity` — glyph ids are
    /// used directly as CIDs, matching how [`record_char`](Self::record_char)
    /// resolves glyph ids from the font's `cmap`.
    #[must_use]
    pub fn to_cid_font_dict(&self, id: u32, font_descriptor_id: u32) -> String {
        let mut dict = format!("{id} 0 obj\n<<\n");
        dict.push_str("/Type /Font\n");
        dict.push_str("/Subtype /CIDFontType2\n");
        let _ = writeln!(dict, "/BaseFont /{}", self.pdf_base_font());
        dict.push_str(
            "/CIDSystemInfo << /Registry (Adobe) /Ordering (Identity) /Supplement 0 >>\n",
        );
        let _ = writeln!(dict, "/FontDescriptor {font_descriptor_id} 0 R");
        dict.push_str("/CIDToGIDMap /Identity\n");
        dict.push_str("/DW 1000\n");
        let _ = writeln!(dict, "/W {}", self.cid_width_array());
        dict.push_str(">>\nendobj\n");
        dict
    }

    /// Build the `/W` (CID glyph width) array from the glyphs recorded via
    /// [`record_char`](Self::record_char), reading each glyph's advance
    /// from the embedded font's `hmtx` table.
    ///
    /// Uses the verbose `c [w]` per-glyph form (PDF 32000-1 §9.7.4.3) —
    /// less compact than a contiguous-run encoding, but always correct
    /// regardless of how the used-glyph set is distributed.
    fn cid_width_array(&self) -> String {
        // The typeface the font was admitted as: its advances are read
        // through the text stack's gates (a variation delta that is too
        // expensive per glyph is skipped), and the whole array shares one
        // work budget.
        let Some(typeface) = self.typeface.as_ref().filter(|_| self.font_data.is_some()) else {
            return "[]".to_string();
        };
        let upem = typeface.units_per_em();
        if upem == 0 {
            return "[]".to_string();
        }
        let scale = 1000.0 / Scalar::from(upem);
        let mut budget = skia_rs_text::GlyphWorkBudget::new();

        let mut gids: Vec<u16> = self.used_glyphs.clone();
        gids.sort_unstable();
        gids.dedup();

        let mut out = String::from("[");
        for gid in gids {
            let w = typeface
                .glyph_advance_units_with_budget(gid, &mut budget)
                .map_or(0, |a| {
                    u32::try_from(floor_to_i32(Scalar::from(a) * scale)).unwrap_or(0)
                });
            let _ = write!(out, " {gid} [{w}]");
        }
        out.push(']');
        out
    }

    /// Generate the font descriptor PDF object.
    #[must_use]
    pub fn to_font_descriptor(&self, id: u32, font_file_id: Option<u32>) -> String {
        let mut dict = format!("{id} 0 obj\n<<\n");
        dict.push_str("/Type /FontDescriptor\n");
        let _ = writeln!(dict, "/FontName /{}", self.pdf_base_font());
        let _ = writeln!(dict, "/Flags {}", self.flags | 32); // Non-symbolic
        let _ = writeln!(
            dict,
            "/FontBBox [{} {} {} {}]",
            saturate_to_i32(self.bbox[0]),
            saturate_to_i32(self.bbox[1]),
            saturate_to_i32(self.bbox[2]),
            saturate_to_i32(self.bbox[3])
        );
        let _ = writeln!(dict, "/ItalicAngle {}", saturate_to_i32(self.italic_angle));
        let _ = writeln!(dict, "/Ascent {}", saturate_to_i32(self.ascender));
        let _ = writeln!(dict, "/Descent {}", saturate_to_i32(self.descender));
        let _ = writeln!(dict, "/CapHeight {}", saturate_to_i32(self.cap_height));
        let _ = writeln!(dict, "/StemV {}", saturate_to_i32(self.stem_v));
        // Width of the codes outside `/FirstChar`..`/LastChar` of a simple
        // font (PDF 32000-1 table 122): they have no glyph and are drawn
        // with `.notdef`. The default of 0 would stack them on one spot.
        if self.font_type == PdfFontType::TrueType {
            let missing = self.notdef_width();
            if missing > 0 {
                let _ = writeln!(dict, "/MissingWidth {missing}");
            }
        }

        if let Some(file_id) = font_file_id {
            match self.font_type {
                PdfFontType::TrueType | PdfFontType::Type0 => {
                    let _ = writeln!(dict, "/FontFile2 {file_id} 0 R");
                }
                PdfFontType::OpenTypeCff => {
                    let _ = writeln!(dict, "/FontFile3 {file_id} 0 R");
                }
                PdfFontType::Type1 => {}
            }
        }

        dict.push_str(">>\nendobj\n");
        dict
    }

    /// Generate a `ToUnicode` `CMap` that covers every character recorded via
    /// [`record_char`](Self::record_char).
    ///
    /// Simple (Type1/TrueType) fonts are indexed by a *single-byte* code in
    /// the content stream (`WinAnsiEncoding` — see
    /// [`crate::PdfCanvas::draw_text_with_font`]), so per PDF 32000-1
    /// §9.10.3 the `CMap`'s codespace range must be declared as one byte
    /// (`<00> <FF>`) with 2-hex-digit `bfchar` source codes; a 2-byte
    /// codespace against a simple font is a spec violation that breaks
    /// Unicode text extraction in readers. Type0/CID fonts keep the
    /// original 2-byte codespace. If no characters were recorded the `CMap`
    /// falls back to the printable-ASCII range so the font is still
    /// searchable.
    ///
    /// # Panics
    ///
    /// Does not panic in practice: the printable-ASCII fallback range
    /// (32..127) is entirely valid Unicode scalar values.
    #[must_use]
    pub fn generate_to_unicode(&self) -> String {
        let is_simple = !matches!(
            self.font_type,
            PdfFontType::OpenTypeCff | PdfFontType::Type0
        );

        let mut cmap = String::new();
        cmap.push_str("/CIDInit /ProcSet findresource begin\n");
        cmap.push_str("12 dict begin\n");
        cmap.push_str("begincmap\n");
        cmap.push_str("/CIDSystemInfo << /Registry (Adobe) /Ordering (UCS) /Supplement 0 >> def\n");
        cmap.push_str("/CMapName /Adobe-Identity-UCS def\n");
        cmap.push_str("/CMapType 2 def\n");
        cmap.push_str("1 begincodespacerange\n");
        if is_simple {
            cmap.push_str("<00> <FF>\n");
        } else {
            cmap.push_str("<0000> <FFFF>\n");
        }
        cmap.push_str("endcodespacerange\n");

        // Walk the used-char set. If empty, fall back to printable ASCII.
        let mut entries: Vec<(u32, char)> = if self.used_chars.is_empty() {
            (32u32..127)
                .map(|c| (c, char::from_u32(c).unwrap()))
                .collect()
        } else {
            self.used_chars
                .iter()
                .map(|(&code, &ch)| (code, ch))
                .collect()
        };
        entries.sort_by_key(|&(code, _)| code);

        // For simple fonts the CMap source code is the actual single-byte
        // content-stream code (its WinAnsi byte), which can differ from the
        // character's raw Unicode value (e.g. the C1-remapped 0x80..0x9F
        // block). Characters with no WinAnsi representation can't appear
        // faithfully in a simple-font content stream at all, so they're
        // skipped here rather than emitting a bogus >0xFF "byte".
        let simple_entries: Vec<(u8, char)> = if is_simple {
            entries
                .iter()
                .filter_map(|&(_, ch)| crate::canvas::winansi_byte(ch).map(|b| (b, ch)))
                .collect()
        } else {
            Vec::new()
        };

        // CMap bfchar entries come in blocks of at most 100.
        if is_simple {
            for chunk in simple_entries.chunks(100) {
                let _ = writeln!(cmap, "{} beginbfchar", chunk.len());
                for &(code, ch) in chunk {
                    let mut buf = [0u16; 2];
                    let units = ch.encode_utf16(&mut buf);
                    let target: String = units.iter().fold(String::new(), |mut acc, u| {
                        let _ = write!(acc, "{u:04X}");
                        acc
                    });
                    let _ = writeln!(cmap, "<{code:02X}> <{target}>");
                }
                cmap.push_str("endbfchar\n");
            }
        } else {
            for chunk in entries.chunks(100) {
                let _ = writeln!(cmap, "{} beginbfchar", chunk.len());
                for &(code, ch) in chunk {
                    let src_code = if code > 0xFFFF {
                        // Non-BMP — encode as surrogate pair in the source
                        // as well.
                        let mut buf = [0u16; 2];
                        let slice = ch.encode_utf16(&mut buf);
                        format!("{:04X}{:04X}", slice[0], slice.get(1).copied().unwrap_or(0))
                    } else {
                        format!("{code:04X}")
                    };
                    // Target: UTF-16BE representation (surrogate pair if needed).
                    let mut buf = [0u16; 2];
                    let units = ch.encode_utf16(&mut buf);
                    let target: String = units.iter().fold(String::new(), |mut acc, u| {
                        let _ = write!(acc, "{u:04X}");
                        acc
                    });

                    let _ = writeln!(cmap, "<{src_code}> <{target}>");
                }
                cmap.push_str("endbfchar\n");
            }
        }

        cmap.push_str("endcmap\n");
        cmap.push_str("CMapName currentdict /CMap defineresource pop\n");
        cmap.push_str("end\n");
        cmap.push_str("end\n");

        cmap
    }
}

/// Parsed TrueType metrics.
struct TrueTypeMetrics {
    flags: u32,
    italic_angle: Scalar,
    ascender: Scalar,
    descender: Scalar,
    cap_height: Scalar,
    stem_v: Scalar,
    bbox: [Scalar; 4],
    widths: HashMap<u16, u16>,
    first_char: u16,
    last_char: u16,
}

/// Real metrics and widths of an admitted TrueType font, read through
/// its typeface (never by parsing the font data again):
/// - the global bounding box,
/// - `hhea`/`OS/2` ascent, descent, cap height, x-height,
/// - `post` italic angle and fixed-pitch flag,
/// - `hmtx` per-glyph advance, converted to PDF glyph units (1/1000 em)
///   and, for a variable font, varied only when that is affordable,
/// - `cmap` character → glyph mapping, used to populate the `widths` map
///   keyed by `WinAnsi` character code.
fn truetype_metrics(typeface: &skia_rs_text::Typeface) -> TrueTypeMetrics {
    let mut metrics = TrueTypeMetrics {
        flags: 0,
        italic_angle: 0.0,
        ascender: 750.0,
        descender: -250.0,
        cap_height: 700.0,
        stem_v: 80.0,
        bbox: [0.0, -250.0, 1000.0, 750.0],
        widths: HashMap::new(),
        first_char: 32,
        last_char: 126,
    };

    let Some(raw) = typeface.raw_metrics() else {
        return metrics;
    };

    let upem = raw.units_per_em;
    if upem == 0 {
        return metrics;
    }
    // Convert font-units to PDF glyph units (1/1000 em).
    let scale = 1000.0 / Scalar::from(upem);

    metrics.ascender = Scalar::from(raw.ascender) * scale;
    metrics.descender = Scalar::from(raw.descender) * scale;
    metrics.italic_angle = raw.italic_angle;
    metrics.cap_height = raw
        .cap_height
        .map_or(metrics.ascender * 0.875, |v| Scalar::from(v) * scale);

    let (x_min, y_min, x_max, y_max) = raw.bbox;
    metrics.bbox = [
        Scalar::from(x_min) * scale,
        Scalar::from(y_min) * scale,
        Scalar::from(x_max) * scale,
        Scalar::from(y_max) * scale,
    ];

    // Heuristic StemV: a function of x-height works well for most text
    // fonts. Fall back to 80 when no x-height is declared.
    metrics.stem_v = raw
        .x_height
        .map_or(80.0, |xh| (Scalar::from(xh) * scale) * 0.12);

    // Flags bits (PDF 9.8.2):
    //   bit 1 (FixedPitch)  = 1
    //   bit 3 (Symbolic)    = 4
    //   bit 6 (Nonsymbolic) = 32
    //   bit 7 (Italic)      = 64
    let mut flags = 0u32;
    if raw.is_monospaced {
        flags |= 1;
    }
    if typeface.style().slant == skia_rs_text::FontSlant::Italic
        || metrics.italic_angle.abs() > 0.01
    {
        flags |= 64;
    }
    // Default to non-symbolic unless the font is clearly symbolic.
    flags |= 32;
    metrics.flags = flags;

    // Populate widths for WinAnsi 32..=255. PDF readers expect Widths[i]
    // (for i in FirstChar..=LastChar) to equal the advance of the glyph
    // assigned to character code i by the encoding. The content stream
    // carries WinAnsi bytes (see `PdfCanvas::draw_text_with_font`), so each
    // code is resolved through `winansi_char` — in particular 0x80..=0x9F
    // are the CP1252 punctuation block (€, curly quotes, dashes, …), not
    // the C1 control characters of the same numeric value.
    let mut budget = skia_rs_text::GlyphWorkBudget::new();
    for code in 32u16..=255u16 {
        let Some(ch) = u8::try_from(code)
            .ok()
            .and_then(crate::canvas::winansi_char)
        else {
            continue;
        };
        if let Some(gid) = typeface.lookup_glyph(ch)
            && let Some(adv) = typeface.glyph_advance_units_with_budget(gid, &mut budget)
        {
            metrics.widths.insert(
                code,
                u16::try_from(floor_to_i32(Scalar::from(adv) * scale)).unwrap_or(0),
            );
        }
    }

    // Ensure FirstChar/LastChar cover any inserted width. Keeping a wider
    // range is valid; PDF just requires Widths.len() == LastChar-FirstChar+1.
    if let Some(&min) = metrics.widths.keys().min() {
        metrics.first_char = min;
    }
    if let Some(&max) = metrics.widths.keys().max() {
        metrics.last_char = max;
    }

    metrics
}

/// Validate caller-supplied font bytes for `FontFile2` embedding and
/// admit them as a typeface.
///
/// Everything the PDF backend later reads from the font — metrics,
/// widths, the character map — goes through the returned typeface, so a
/// font the text stack's admission checks reject is not embedded at all.
fn validate_font_data(
    name: &str,
    data: &[u8],
) -> Result<std::sync::Arc<skia_rs_text::Typeface>, PdfError> {
    subset::admit_truetype(data)
        .map(std::sync::Arc::new)
        .map_err(|e| {
            PdfError::Unsupported(format!("font '{name}' cannot be embedded as TrueType: {e}"))
        })
}

/// Deterministically derive a 6-character subset tag from the font data and
/// name.
///
/// PDF subsets are identified by a six-uppercase-ASCII prefix such as
/// `ABCDEF+FontName`. The tag must be unique within a PDF but is otherwise
/// arbitrary — we derive it from a 64-bit FNV-1a hash so that two calls for
/// the same font produce the same tag (stable across runs).
fn subset_tag_for(data: &[u8], name: &str) -> String {
    // Convert 64 bits into six base-26 letters.
    const LETTERS: &[u8] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZ";

    // FNV-1a 64.
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in data {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x100_0000_01b3);
    }
    for b in name.bytes() {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x100_0000_01b3);
    }
    let mut tag = [0u8; 6];
    let mut v = h;
    for slot in &mut tag {
        *slot = LETTERS[usize::try_from(v % 26).unwrap_or(0)];
        v /= 26;
    }
    String::from_utf8(tag.to_vec()).unwrap()
}

/// Font manager for PDF documents.
#[derive(Debug, Default)]
pub struct PdfFontManager {
    /// Registered fonts.
    fonts: Vec<PdfFont>,
    /// Font name to index mapping.
    name_to_index: HashMap<String, usize>,
}

impl PdfFontManager {
    /// Create a new font manager.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Register a standard font.
    ///
    /// Registering the same standard font again returns the existing index.
    /// An embedded font that happens to be registered under the same name
    /// (a TrueType "Helvetica", say) is a different font and is never
    /// returned in its place.
    pub fn register_standard(&mut self, font: StandardFont) -> usize {
        let name = font.pdf_name();
        let existing = self.fonts.iter().position(|f| {
            f.font_type == PdfFontType::Type1 && f.font_data.is_none() && f.base_font == name
        });
        if let Some(idx) = existing {
            return idx;
        }

        let idx = self.fonts.len();
        self.fonts.push(PdfFont::standard(font));
        self.name_to_index.entry(name.to_string()).or_insert(idx);
        idx
    }

    /// Register a TrueType font.
    ///
    /// Registering the same `name` with the same bytes again returns the
    /// existing index; the same name with *different* bytes (or a name that
    /// collides with a standard font) registers a separate font.
    ///
    /// If `data` is not an embeddable TrueType font (see
    /// [`PdfFont::truetype`]) this registers — and returns the index of —
    /// the standard Helvetica font instead, so the document stays a valid
    /// PDF. Use [`try_register_truetype`](Self::try_register_truetype) to
    /// get an error instead of the fallback.
    pub fn register_truetype(&mut self, name: &str, data: Vec<u8>) -> usize {
        self.try_register_truetype(name, data)
            .unwrap_or_else(|_| self.register_standard(StandardFont::Helvetica))
    }

    /// Fallible variant of [`register_truetype`](Self::register_truetype).
    ///
    /// # Errors
    ///
    /// Returns [`PdfError::Unsupported`] when `data` is not a single-face
    /// TrueType font that can be embedded as a `FontFile2` stream.
    pub fn try_register_truetype(&mut self, name: &str, data: Vec<u8>) -> Result<usize, PdfError> {
        if let Some(idx) = self.find_embedded(PdfFontType::TrueType, name, &data) {
            return Ok(idx);
        }

        let font = PdfFont::try_truetype(name, data)?;
        let idx = self.fonts.len();
        self.fonts.push(font);
        self.name_to_index.entry(name.to_string()).or_insert(idx);
        Ok(idx)
    }

    /// Register a Type0 (CID-keyed) TrueType font — see
    /// [`PdfFont::truetype_cid`]. Uses a distinct name key (`{name}#cid`)
    /// so the same underlying font data can be registered both as a simple
    /// TrueType font and as a Type0 font without colliding.
    ///
    /// Invalid font data falls back to the standard Helvetica font exactly
    /// as in [`register_truetype`](Self::register_truetype); use
    /// [`try_register_truetype_cid`](Self::try_register_truetype_cid) to get
    /// an error instead.
    pub fn register_truetype_cid(&mut self, name: &str, data: Vec<u8>) -> usize {
        self.try_register_truetype_cid(name, data)
            .unwrap_or_else(|_| self.register_standard(StandardFont::Helvetica))
    }

    /// Fallible variant of
    /// [`register_truetype_cid`](Self::register_truetype_cid).
    ///
    /// # Errors
    ///
    /// Returns [`PdfError::Unsupported`] when `data` is not a single-face
    /// TrueType font that can be embedded as a `FontFile2` stream.
    pub fn try_register_truetype_cid(
        &mut self,
        name: &str,
        data: Vec<u8>,
    ) -> Result<usize, PdfError> {
        if let Some(idx) = self.find_embedded(PdfFontType::Type0, name, &data) {
            return Ok(idx);
        }

        let font = PdfFont::try_truetype_cid(name, data)?;
        let idx = self.fonts.len();
        self.fonts.push(font);
        self.name_to_index
            .entry(format!("{name}#cid"))
            .or_insert(idx);
        Ok(idx)
    }

    /// Find an already-registered embedded font with the same type, name
    /// and bytes.
    fn find_embedded(&self, font_type: PdfFontType, name: &str, data: &[u8]) -> Option<usize> {
        self.fonts.iter().position(|f| {
            f.font_type == font_type && f.base_font == name && f.font_data.as_deref() == Some(data)
        })
    }

    /// Get font by index.
    #[must_use]
    pub fn get(&self, index: usize) -> Option<&PdfFont> {
        self.fonts.get(index)
    }

    /// Get mutable font by index.
    pub fn get_mut(&mut self, index: usize) -> Option<&mut PdfFont> {
        self.fonts.get_mut(index)
    }

    /// Get font by name.
    #[must_use]
    pub fn get_by_name(&self, name: &str) -> Option<&PdfFont> {
        self.name_to_index
            .get(name)
            .and_then(|&idx| self.fonts.get(idx))
    }

    /// Get all fonts.
    #[must_use]
    pub fn fonts(&self) -> &[PdfFont] {
        &self.fonts
    }

    /// Get mutable fonts.
    pub fn fonts_mut(&mut self) -> &mut [PdfFont] {
        &mut self.fonts
    }

    /// Get number of fonts.
    #[must_use]
    pub const fn len(&self) -> usize {
        self.fonts.len()
    }

    /// Check if empty.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.fonts.is_empty()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const DEMO_TTF: &[u8] = include_bytes!("../tests/fixtures/demo.ttf");

    /// The tables of the demo font, with `changed` replacing or added
    /// to them, written out as a new font.
    fn demo_with(changed: Vec<([u8; 4], Vec<u8>)>) -> Vec<u8> {
        let u16_at = |at: usize| usize::from(u16::from_be_bytes([DEMO_TTF[at], DEMO_TTF[at + 1]]));
        let u32_at =
            |at: usize| u32::from_be_bytes(DEMO_TTF[at..at + 4].try_into().unwrap()) as usize;
        let mut tables: Vec<([u8; 4], Vec<u8>)> = (0..u16_at(4))
            .map(|i| {
                let record = 12 + i * 16;
                let (offset, length) = (u32_at(record + 8), u32_at(record + 12));
                let tag: [u8; 4] = DEMO_TTF[record..record + 4].try_into().unwrap();
                (tag, DEMO_TTF[offset..offset + length].to_vec())
            })
            .filter(|(tag, _)| changed.iter().all(|(other, _)| other != tag))
            .collect();
        tables.extend(changed);
        tables.sort();
        let mut font = DEMO_TTF[..4].to_vec();
        font.extend(u16::try_from(tables.len()).unwrap().to_be_bytes());
        font.extend([0u8; 6]);
        let offset = 12 + tables.len() * 16;
        let mut body = Vec::new();
        for (tag, data) in &tables {
            font.extend(tag);
            font.extend([0u8; 4]);
            font.extend(u32::try_from(offset + body.len()).unwrap().to_be_bytes());
            font.extend(u32::try_from(data.len()).unwrap().to_be_bytes());
            body.extend(data);
            body.resize(body.len().next_multiple_of(4), 0);
        }
        font.extend(body);
        font
    }

    fn demo_table(tag: [u8; 4]) -> Vec<u8> {
        let face = ttf_parser::Face::parse(DEMO_TTF, 0).unwrap();
        face.raw_face()
            .table(ttf_parser::Tag::from_bytes(&tag))
            .unwrap()
            .to_vec()
    }

    #[test]
    fn a_font_the_text_stack_rejects_is_not_registered() {
        // A `cmap` with more encoding records than any font has (they
        // all name the demo font's own subtable): the font parser reads
        // it, the text stack does not admit it. Registration used to
        // hand such a font to the parser directly — 9 s for a `cmap`
        // built to be scanned.
        let cmap = demo_table(*b"cmap");
        let records = usize::from(u16::from_be_bytes([cmap[2], cmap[3]]));
        let flood =
            usize::try_from(skia_rs_text::admission::MAX_CMAP_ENCODING_RECORDS).unwrap() + 1;
        let shift = u32::try_from((flood - records) * 8).unwrap();
        let first: [u8; 8] = cmap[4..12].try_into().unwrap();
        let offset = u32::from_be_bytes(first[4..8].try_into().unwrap()) + shift;
        let mut flooded = vec![0, 0];
        flooded.extend(u16::try_from(flood).unwrap().to_be_bytes());
        for _ in 0..flood {
            flooded.extend(&first[..4]);
            flooded.extend(offset.to_be_bytes());
        }
        flooded.extend(&cmap[4 + records * 8..]);
        let data = demo_with(vec![(*b"cmap", flooded)]);
        let parsed = ttf_parser::Face::parse(&data, 0).expect("the parser reads the font");
        assert!(parsed.glyph_index('A').is_some());
        assert!(skia_rs_text::Typeface::from_data(data.clone()).is_none());

        let started = std::time::Instant::now();
        assert!(PdfFont::try_truetype("Flood", data.clone()).is_err());
        assert!(PdfFont::try_truetype_cid("Flood", data.clone()).is_err());
        let mut manager = PdfFontManager::new();
        assert!(
            manager
                .try_register_truetype("Flood", data.clone())
                .is_err()
        );
        assert!(manager.try_register_truetype_cid("Flood", data).is_err());
        assert!(manager.is_empty());
        assert!(started.elapsed() < crate::time_bound(1));
        // The unchanged tables, rewritten the same way, are admitted.
        assert!(PdfFont::try_truetype("Demo", demo_with(Vec::new())).is_ok());
    }

    #[test]
    fn widths_of_a_font_with_costly_metric_variations_come_from_hmtx() {
        // `fvar` with 64 axes and an `HVAR` whose one delta set sums one
        // region 65 535 times: every varied advance costs four million
        // steps (0.8 s to register the font, 4 ms per used glyph for the
        // width array). The text stack flags the font and never
        // evaluates the deltas; the PDF backend reads its widths through
        // it.
        let axes = 64u16;
        let mut fvar = Vec::new();
        fvar.extend(0x0001_0000u32.to_be_bytes());
        for v in [16u16, 2, axes, 20, 0, 4 * axes + 4] {
            fvar.extend(v.to_be_bytes());
        }
        for i in 0..axes {
            let (high, low) = (u8::try_from(i / 26).unwrap(), u8::try_from(i % 26).unwrap());
            fvar.extend([b'A', b'0' + high, b'a' + low, b' ']);
            fvar.extend(0u32.to_be_bytes());
            fvar.extend(0u32.to_be_bytes());
            fvar.extend(0x0001_0000u32.to_be_bytes());
            fvar.extend([0, 0, 1, 0]);
        }
        let indices = u16::MAX;
        let region_list = 4 + usize::from(axes) * 6;
        let mut store = vec![0, 1];
        store.extend(12u32.to_be_bytes());
        store.extend(1u16.to_be_bytes());
        store.extend(u32::try_from(12 + region_list).unwrap().to_be_bytes());
        store.extend(axes.to_be_bytes());
        store.extend(1u16.to_be_bytes());
        store.extend(std::iter::repeat_n(0u8, region_list - 4));
        store.extend([0, 1, 0, 0]);
        store.extend(indices.to_be_bytes());
        store.extend(std::iter::repeat_n(0u8, usize::from(indices) * 2));
        store.extend(std::iter::repeat_n(1u8, usize::from(indices)));
        let mut hvar = Vec::new();
        hvar.extend(0x0001_0000u32.to_be_bytes());
        hvar.extend(20u32.to_be_bytes());
        hvar.extend(u32::try_from(20 + store.len()).unwrap().to_be_bytes());
        hvar.extend([0u8; 8]);
        hvar.extend(&store);
        hvar.extend([0, 0, 0, 1, 0]);
        let data = demo_with(vec![(*b"fvar", fvar), (*b"HVAR", hvar)]);

        let typeface = skia_rs_text::Typeface::from_data(data.clone()).expect("admitted");
        assert!(typeface.has_costly_metric_variations());
        let started = std::time::Instant::now();
        let plain = PdfFont::try_truetype_cid("Demo", DEMO_TTF.to_vec()).unwrap();
        let mut font = PdfFont::try_truetype_cid("Varied", data.clone()).expect("registered");
        let mut reference = plain;
        for c in ('A'..='Z').chain('a'..='z') {
            font.record_char(c);
            reference.record_char(c);
        }
        assert_eq!(font.cid_width_array(), reference.cid_width_array());
        assert!(font.cid_width_array().contains('['));
        let simple = PdfFont::try_truetype("Varied", data).expect("registered");
        let simple_reference = PdfFont::try_truetype("Demo", DEMO_TTF.to_vec()).unwrap();
        assert_eq!(simple.widths, simple_reference.widths);
        assert!(
            started.elapsed() < crate::time_bound(1),
            "{:?}",
            started.elapsed()
        );
    }

    #[test]
    fn test_standard_font() {
        let font = PdfFont::standard(StandardFont::Helvetica);
        assert_eq!(font.base_font, "Helvetica");
        assert_eq!(font.font_type, PdfFontType::Type1);
    }

    #[test]
    fn test_font_manager() {
        let mut manager = PdfFontManager::new();

        let idx1 = manager.register_standard(StandardFont::Helvetica);
        let idx2 = manager.register_standard(StandardFont::Helvetica); // Same font

        assert_eq!(idx1, idx2); // Should return same index
        assert_eq!(manager.len(), 1);
    }

    #[test]
    fn test_cid_font_dict() {
        let font = PdfFont::truetype_cid("MyFont", DEMO_TTF.to_vec());
        assert_eq!(font.font_type, PdfFontType::Type0);
        let cid_dict = font.to_cid_font_dict(11, 12);
        assert!(cid_dict.contains("/Subtype /CIDFontType2"));
        assert!(cid_dict.contains("/CIDToGIDMap /Identity"));
        assert!(cid_dict.contains("/FontDescriptor 12 0 R"));
        assert!(
            cid_dict.contains(
                "/CIDSystemInfo << /Registry (Adobe) /Ordering (Identity) /Supplement 0 >>"
            ),
            "dict: {cid_dict}"
        );
        assert!(cid_dict.contains("/W ["));
    }

    #[test]
    fn test_subset_tag_is_stable_and_valid() {
        let tag = subset_tag_for(b"hello world", "MyFont");
        assert_eq!(tag.len(), 6);
        assert!(tag.chars().all(|c| c.is_ascii_uppercase()));
        // Determinism.
        assert_eq!(tag, subset_tag_for(b"hello world", "MyFont"));
    }

    #[test]
    fn test_to_unicode_uses_recorded_chars() {
        let mut font = PdfFont::standard(StandardFont::Helvetica);
        font.record_char('A');
        font.record_char('é');

        let cmap = font.generate_to_unicode();
        // Simple (Type1) fonts are single-byte-indexed: the codespace must
        // be declared as one byte and bfchar source codes are 2 hex
        // digits, matching the actual content-stream (WinAnsi) code —
        // never the raw 4-digit Unicode value.
        assert!(cmap.contains("<00> <FF>\n"), "cmap: {cmap}");
        // ASCII 'A' → WinAnsi byte 0x41, target UTF-16BE 0041.
        assert!(cmap.contains("<41> <0041>"), "cmap: {cmap}");
        // 'é' → WinAnsi byte 0xE9 (coincides with its Unicode value here).
        assert!(cmap.contains("<E9> <00E9>"), "cmap: {cmap}");
        // We produced exactly 2 entries (beginbfchar count).
        assert!(cmap.contains("2 beginbfchar"));
    }

    #[test]
    fn test_to_unicode_fallback_when_empty() {
        let font = PdfFont::standard(StandardFont::Helvetica);
        let cmap = font.generate_to_unicode();
        // Fallback range is 32..127 — 95 entries, all ASCII so WinAnsi byte
        // equals the printable-ASCII code.
        assert!(cmap.contains("95 beginbfchar"));
        assert!(cmap.contains("<41> <0041>"));
    }

    #[test]
    fn invalid_truetype_data_falls_back_to_standard_font() {
        // Garbage, CFF-flavoured OpenType and collections must never be
        // carried as embeddable font data.
        let mut otto = b"OTTO".to_vec();
        otto.extend_from_slice(&[0u8; 64]);
        let mut ttc = b"ttcf".to_vec();
        ttc.extend_from_slice(&[0u8; 64]);
        for bad in [vec![0, 1, 2, 3], otto, ttc] {
            assert!(PdfFont::try_truetype("Bogus", bad.clone()).is_err());
            assert!(PdfFont::try_truetype_cid("Bogus", bad.clone()).is_err());

            let font = PdfFont::truetype("Bogus", bad.clone());
            assert_eq!(font.font_type, PdfFontType::Type1);
            assert_eq!(font.base_font, "Helvetica");
            assert!(font.font_data.is_none());
            assert!(!font.is_embedded());

            let cid = PdfFont::truetype_cid("Bogus", bad);
            assert_eq!(cid.font_type, PdfFontType::Type1);
            assert!(cid.font_data.is_none());
        }
    }

    #[test]
    fn valid_truetype_data_is_embedded() {
        let font = PdfFont::try_truetype("Demo", DEMO_TTF.to_vec()).expect("valid font");
        assert_eq!(font.font_type, PdfFontType::TrueType);
        assert!(font.is_embedded());
        assert!(font.subset_tag.is_some());
        assert!(font.pdf_base_font().contains('+'));
    }

    #[test]
    fn manager_try_register_reports_invalid_data_and_fallback_is_helvetica() {
        let mut manager = PdfFontManager::new();
        assert!(manager.try_register_truetype("Bad", vec![1, 2, 3]).is_err());
        assert!(
            manager
                .try_register_truetype_cid("Bad", vec![1, 2, 3])
                .is_err()
        );
        assert_eq!(manager.len(), 0, "failed registration must not add a font");

        let idx = manager.register_truetype("Bad", vec![1, 2, 3]);
        let again = manager.register_truetype_cid("Bad", vec![4, 5, 6]);
        assert_eq!(idx, again, "fallback font is shared");
        assert_eq!(manager.get(idx).unwrap().base_font, "Helvetica");
        assert_eq!(manager.len(), 1);
    }

    #[test]
    fn manager_does_not_alias_fonts_that_only_share_a_name() {
        let mut manager = PdfFontManager::new();
        let standard = manager.register_standard(StandardFont::Helvetica);
        // A TrueType font that happens to be called "Helvetica" must not be
        // silently replaced by the standard font registered under that name.
        let ttf = manager.register_truetype("Helvetica", DEMO_TTF.to_vec());
        assert_ne!(standard, ttf);
        assert!(manager.get(ttf).unwrap().is_embedded());
        // Same name + same bytes dedupes.
        assert_eq!(
            ttf,
            manager.register_truetype("Helvetica", DEMO_TTF.to_vec())
        );
        // Simple and CID registrations of the same data stay distinct.
        let cid = manager.register_truetype_cid("Helvetica", DEMO_TTF.to_vec());
        assert_ne!(ttf, cid);
        assert_eq!(
            cid,
            manager.register_truetype_cid("Helvetica", DEMO_TTF.to_vec())
        );
    }

    #[test]
    fn base_font_name_is_escaped() {
        let mut font = PdfFont::standard(StandardFont::Helvetica);
        font.base_font = "Open Sans (Bold)/x#".to_string();
        assert_eq!(font.pdf_base_font(), "OpenSans#28Bold#29#2Fx#23");
        font.subset_tag = Some("ABCDEF".to_string());
        assert_eq!(font.pdf_base_font(), "ABCDEF+OpenSans#28Bold#29#2Fx#23");
    }

    #[test]
    fn symbolic_standard_fonts_have_no_to_unicode() {
        assert!(!PdfFont::standard(StandardFont::Symbol).has_to_unicode());
        assert!(!PdfFont::standard(StandardFont::ZapfDingbats).has_to_unicode());
        assert!(PdfFont::standard(StandardFont::Helvetica).has_to_unicode());
        assert!(PdfFont::truetype("Demo", DEMO_TTF.to_vec()).has_to_unicode());
    }

    #[test]
    fn test_record_char_tracks_all_used() {
        let mut font = PdfFont::standard(StandardFont::Helvetica);
        for c in "Hello, world!".chars() {
            font.record_char(c);
        }
        // Unique characters: H, e, l, o, ',', ' ', w, r, d, '!' = 10
        assert_eq!(font.used_chars.len(), 10);
    }
}
