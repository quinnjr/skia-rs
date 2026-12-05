//! Admission control: structural pre-checks over the raw font tables that
//! run *before* `ttf-parser` (or `rustybuzz`) is handed the bytes.
//!
//! `ttf-parser` parses lazily and assumes well-formed input: several of
//! its lookups walk an attacker-sized array on every call (every `cmap`
//! encoding record per character, every `sbix` strike or `CBLC` index
//! subtable per glyph, every `SVG ` document record per glyph), and
//! `CFF2` parsing rescans a Private DICT once per Font DICT. None of that
//! is a problem for a real font, where those arrays hold a handful of
//! entries. The checks here measure the arrays straight from the table
//! bytes (resolved through [`TableDirectory`], like everything else) in
//! strictly linear time, every loop iteration charged to one font-wide
//! work budget ([`MAX_ADMISSION_WORK`]), and compare them with caps
//! chosen from a corpus of real fonts:
//!
//! - a font over a cap on a *mandatory* structure (`cmap`, `CFF `/`CFF2`)
//!   is rejected — typeface construction returns `None`;
//! - a font over a cap on an *optional* structure (bitmap strikes) keeps
//!   loading with that capability disabled: the table is not shown to the
//!   parser at all (see [`Capabilities`]);
//! - when the work budget runs out, the font is rejected (the checks fail
//!   closed).
//!
//! The corpus the caps were derived from is every font under
//! `/usr/share/fonts` (Noto, `DejaVu`, Liberation, Linux Libertine, …), a
//! Windows 11 `Fonts` directory and this repository's fixtures — 2411
//! files, 2434 faces; the observed maximum is recorded next to each
//! constant. The corpus has no `sbix`, `SVG ` or `cmap` format 13 font;
//! those caps come from what the formats are used for.

use crate::cff_budget::{MAX_CFF_PARSE_DICT_BYTES, cff_parse_dict_bytes};
use crate::sfnt::TableDirectory;

/// Largest number of loop iterations the admission checks may run for one
/// font.
///
/// Every record the checks read is one iteration; real fonts need a few
/// hundred (corpus maximum: 3144).
pub const MAX_ADMISSION_WORK: u64 = 1 << 20;

/// Largest number of `cmap` encoding records.
///
/// `ttf-parser` (and `rustybuzz`, when it picks its preferred subtable)
/// walks every encoding record; this crate additionally parses every
/// subtable once at load. Corpus maximum: 5.
pub const MAX_CMAP_ENCODING_RECORDS: u32 = 32;

/// Largest number of groups in the `cmap` format 13 (many-to-one)
/// subtables of a font, summed over every encoding record naming one.
///
/// `ttf-parser` searches format 13 groups linearly on every character
/// lookup (every other format is searched in constant or logarithmic
/// time). This crate bisects them instead — which is only possible when
/// they are sorted, so a font with an unsorted format 13 subtable is
/// rejected — but `rustybuzz` maps characters through the parser, one
/// subtable per character. Only "last resort" fonts use the format, with
/// one group per Unicode block or script (a few hundred). No font of the
/// corpus has one.
pub const MAX_CMAP_FORMAT13_GROUPS: u32 = 1 << 11;

/// Largest number of Unicode `cmap` subtables a character lookup may
/// consult (distinct subtables; a subtable named by several encoding
/// records counts once). Corpus maximum: 2.
pub const MAX_CMAP_UNICODE_SUBTABLES: usize = 4;

/// Largest number of default-UVS ranges one variation selector of a
/// `cmap` format 14 subtable may have.
///
/// The shaper scans them linearly
/// for every variation selector in the text (which the shaping cost
/// model charges for). Corpus maximum: 4692 (Yu Gothic).
pub const MAX_CMAP_UVS_DEFAULT_RANGES: u32 = 1 << 14;

/// Largest number of `sbix` strikes.
///
/// The parser reads every strike header to pick the best size for each
/// glyph image lookup. Fonts ship a strike per pixel size (about ten);
/// no font of the corpus has the table.
pub const MAX_SBIX_STRIKES: u32 = 64;

/// Largest number of `BitmapSize` records in a `CBLC` / `EBLC` / `bloc`
/// table.
///
/// The parser scans all of them for each glyph image lookup. Corpus
/// maximum: 18.
pub const MAX_BITMAP_SIZES: u32 = 256;

/// Largest number of index subtables of one `BitmapSize`, and largest
/// glyph count of one sparse (format 4) index subtable.
///
/// The parser scans both linearly for each glyph image lookup. Corpus
/// maxima: 239 index subtables, 755 sparse glyphs.
pub const MAX_BITMAP_INDEX_ENTRIES: u32 = 1 << 12;

/// Largest number of glyph slots the `SVG ` document index may fill (see
/// [`SvgIndex`]): the document records' glyph ranges, summed.
///
/// A well-formed table covers each glyph at most once, so this is four
/// times what any table can legitimately need. No font of the corpus has
/// the table.
pub const MAX_SVG_INDEX_WORK: u64 = 1 << 18;

fn be_u16(data: &[u8], at: usize) -> Option<u16> {
    let b = data.get(at..at.checked_add(2)?)?;
    Some(u16::from_be_bytes([b[0], b[1]]))
}

fn be_u32(data: &[u8], at: usize) -> Option<u32> {
    let b = data.get(at..at.checked_add(4)?)?;
    Some(u32::from_be_bytes([b[0], b[1], b[2], b[3]]))
}

fn to_usize(v: u32) -> usize {
    usize::try_from(v).unwrap_or(usize::MAX)
}

/// What the admission checks measured in one font.
///
/// Every field is the quantity the corresponding cap applies to. The
/// measurement stops counting once [`MAX_ADMISSION_WORK`] iterations have
/// been spent ([`Self::exhausted`]).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct AdmissionStats {
    /// Records in the table directory.
    pub table_records: u32,
    /// `cmap` encoding records.
    pub cmap_records: u32,
    /// Groups of the `cmap` format 13 subtables, summed over the encoding
    /// records naming one.
    pub cmap_format13_groups: u32,
    /// A `cmap` format 13 subtable has groups that are not sorted and
    /// disjoint (or does not fit the table).
    pub cmap_format13_unsorted: bool,
    /// Largest default-UVS range count of any variation selector of a
    /// `cmap` format 14 subtable.
    pub cmap_uvs_default_ranges: u32,
    /// `sbix` strikes.
    pub sbix_strikes: u32,
    /// `BitmapSize` records of the largest bitmap location table.
    pub bitmap_sizes: u32,
    /// Index subtables of the largest `BitmapSize`.
    pub bitmap_index_subtables: u32,
    /// Glyph count of the largest sparse (format 4) index subtable.
    pub bitmap_sparse_glyphs: u32,
    /// DICT bytes scanned when the `CFF ` / `CFF2` table is parsed.
    pub cff_dict_bytes: u64,
    /// Loop iterations spent measuring.
    pub work: u64,
    /// The measurement ran out of budget.
    pub exhausted: bool,
}

/// The optional font capabilities a typeface keeps after admission.
///
/// A `false` field means the corresponding tables are over a cap (or
/// could not be measured) and are withheld from the parser, as if the
/// font did not have them.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[allow(
    clippy::struct_excessive_bools,
    reason = "one independent switch per table family"
)]
pub struct Capabilities {
    /// `sbix` bitmap strikes.
    pub sbix: bool,
    /// `bloc` / `bdat` bitmap strikes.
    pub bdat: bool,
    /// `EBLC` / `EBDT` bitmap strikes.
    pub ebdt: bool,
    /// `CBLC` / `CBDT` colour bitmap strikes.
    pub cbdt: bool,
}

impl Capabilities {
    /// Every capability enabled.
    pub const ALL: Self = Self {
        sbix: true,
        bdat: true,
        ebdt: true,
        cbdt: true,
    };

    /// Whether every capability is enabled.
    #[must_use]
    pub const fn all(&self) -> bool {
        self.sbix && self.bdat && self.ebdt && self.cbdt
    }
}

/// Counter for the font-wide admission budget.
struct Work(u64);

impl Work {
    /// Charge `n` iterations; `false` once the budget is exhausted.
    const fn charge(&mut self, n: u64) -> bool {
        self.0 = self.0.saturating_add(n);
        self.0 <= MAX_ADMISSION_WORK
    }
}

/// Per-table measurement of one bitmap location table.
#[derive(Default, Clone, Copy)]
struct BitmapStats {
    sizes: u32,
    index_subtables: u32,
    sparse_glyphs: u32,
}

/// Mirror of the loops in `cblc::Table::get`: the `BitmapSize` records,
/// the index subtable array of each size and the glyph count of every
/// sparse index subtable. Stops (without charging further) as soon as a
/// count is over its cap, since the table is then withheld anyway.
fn measure_bitmap_location(table: &[u8], work: &mut Work) -> BitmapStats {
    let mut stats = BitmapStats::default();
    // version u32, numSizes u32, then 48-byte BitmapSize records:
    // indexSubTableArrayOffset u32, indexTablesSize u32,
    // numberOfIndexSubTables u32, ...
    let Some(sizes) = be_u32(table, 4) else {
        return stats;
    };
    stats.sizes = sizes;
    if sizes > MAX_BITMAP_SIZES {
        return stats;
    }
    for size in 0..to_usize(sizes) {
        if !work.charge(1) {
            return stats;
        }
        let record = 8 + size * 48;
        let (Some(array), Some(count)) = (be_u32(table, record), be_u32(table, record + 8)) else {
            break;
        };
        stats.index_subtables = stats.index_subtables.max(count);
        if count > MAX_BITMAP_INDEX_ENTRIES {
            return stats;
        }
        for i in 0..to_usize(count) {
            if !work.charge(1) {
                return stats;
            }
            // firstGlyphIndex u16, lastGlyphIndex u16, offset u32.
            let entry = to_usize(array).saturating_add(i * 8);
            let Some(offset) = be_u32(table, entry.saturating_add(4)) else {
                break;
            };
            let subtable = to_usize(array).saturating_add(to_usize(offset));
            // indexFormat u16, imageFormat u16, imageDataOffset u32, then
            // for format 4: numGlyphs u32.
            if be_u16(table, subtable) == Some(4)
                && let Some(glyphs) = be_u32(table, subtable.saturating_add(8))
            {
                stats.sparse_glyphs = stats.sparse_glyphs.max(glyphs);
            }
        }
    }
    stats
}

const fn bitmap_within_caps(stats: BitmapStats) -> bool {
    stats.sizes <= MAX_BITMAP_SIZES
        && stats.index_subtables <= MAX_BITMAP_INDEX_ENTRIES
        && stats.sparse_glyphs <= MAX_BITMAP_INDEX_ENTRIES
}

/// Measure the structures the admission caps apply to.
///
/// Linear in the number of records read; see [`AdmissionStats`].
#[must_use]
pub fn measure(tables: &TableDirectory<'_>) -> AdmissionStats {
    measure_with_capabilities(tables).0
}

/// One `cmap` format 13 subtable at `cmap[subtable..]`: format u16,
/// reserved u16, length u32, language u32, numGroups u32, then
/// { startCharCode u32, endCharCode u32, glyphID u32 } groups. Adds its
/// group count to the font's total and checks — while the total is within
/// the cap, so in bounded time — that the groups are sorted and disjoint.
fn measure_cmap_format13(
    cmap: &[u8],
    subtable: usize,
    stats: &mut AdmissionStats,
    work: &mut Work,
) {
    let Some(groups) = be_u32(cmap, subtable.saturating_add(12)) else {
        return;
    };
    stats.cmap_format13_groups = stats.cmap_format13_groups.saturating_add(groups);
    if stats.cmap_format13_groups > MAX_CMAP_FORMAT13_GROUPS {
        return;
    }
    let mut previous_end = None;
    for i in 0..to_usize(groups) {
        work.charge(1);
        let at = subtable.saturating_add(16 + i * 12);
        let (Some(start), Some(end)) = (be_u32(cmap, at), be_u32(cmap, at.saturating_add(4)))
        else {
            // The parser rejects a subtable whose groups do not fit.
            return;
        };
        if start > end || previous_end.is_some_and(|previous| start <= previous) {
            stats.cmap_format13_unsorted = true;
            return;
        }
        previous_end = Some(end);
    }
}

/// One `cmap` format 14 subtable at `cmap[subtable..]`: format u16,
/// length u32, numVarSelectorRecords u32, then { varSelector u24,
/// defaultUVSOffset u32, nonDefaultUVSOffset u32 } records; a default
/// UVS table starts with numUnicodeValueRanges u32. Records the largest
/// range count (the scan the shaper repeats per variation selector).
fn measure_cmap_format14(
    cmap: &[u8],
    subtable: usize,
    stats: &mut AdmissionStats,
    work: &mut Work,
) {
    let Some(records) = be_u32(cmap, subtable.saturating_add(6)) else {
        return;
    };
    for i in 0..to_usize(records) {
        if !work.charge(1) {
            return;
        }
        let record = subtable
            .saturating_add(10)
            .saturating_add(i.saturating_mul(11));
        let Some(default_uvs) = be_u32(cmap, record.saturating_add(3)) else {
            return;
        };
        if default_uvs != 0
            && let Some(ranges) = be_u32(cmap, subtable.saturating_add(to_usize(default_uvs)))
        {
            stats.cmap_uvs_default_ranges = stats.cmap_uvs_default_ranges.max(ranges);
        }
    }
}

fn measure_with_capabilities(tables: &TableDirectory<'_>) -> (AdmissionStats, Capabilities) {
    let mut work = Work(0);
    let mut stats = AdmissionStats {
        table_records: u32::try_from(tables.len()).unwrap_or(u32::MAX),
        ..AdmissionStats::default()
    };
    let mut capabilities = Capabilities::ALL;

    // cmap: version u16, numTables u16, then { platformID u16,
    // encodingID u16, offset u32 } records.
    if let Some(cmap) = tables.table(b"cmap") {
        let count = be_u16(cmap, 2).unwrap_or(0);
        stats.cmap_records = u32::from(count);
        if stats.cmap_records <= MAX_CMAP_ENCODING_RECORDS {
            for i in 0..usize::from(count) {
                work.charge(1);
                let Some(offset) = be_u32(cmap, 8 + i * 8) else {
                    break;
                };
                let subtable = to_usize(offset);
                match be_u16(cmap, subtable) {
                    Some(13) => measure_cmap_format13(cmap, subtable, &mut stats, &mut work),
                    Some(14) => measure_cmap_format14(cmap, subtable, &mut stats, &mut work),
                    _ => {}
                }
            }
        }
    }

    // sbix: version u16, flags u16, numStrikes u32.
    if let Some(sbix) = tables.table(b"sbix") {
        stats.sbix_strikes = be_u32(sbix, 4).unwrap_or(0);
        capabilities.sbix = stats.sbix_strikes <= MAX_SBIX_STRIKES;
    }

    let mut bitmap = |tag: &[u8; 4], enabled: &mut bool| {
        if let Some(table) = tables.table(tag) {
            let measured = measure_bitmap_location(table, &mut work);
            stats.bitmap_sizes = stats.bitmap_sizes.max(measured.sizes);
            stats.bitmap_index_subtables =
                stats.bitmap_index_subtables.max(measured.index_subtables);
            stats.bitmap_sparse_glyphs = stats.bitmap_sparse_glyphs.max(measured.sparse_glyphs);
            *enabled = bitmap_within_caps(measured);
        }
    };
    bitmap(b"bloc", &mut capabilities.bdat);
    bitmap(b"EBLC", &mut capabilities.ebdt);
    bitmap(b"CBLC", &mut capabilities.cbdt);

    // CFF / CFF2: the measurement bounds itself (see
    // `cff_parse_dict_bytes`); charge what it scanned.
    for (tag, cff2) in [(b"CFF ", false), (b"CFF2", true)] {
        if let Some(table) = tables.table(tag) {
            let scanned = cff_parse_dict_bytes(table, cff2);
            stats.cff_dict_bytes = stats.cff_dict_bytes.max(scanned);
        }
    }

    stats.work = work.0;
    stats.exhausted = work.0 > MAX_ADMISSION_WORK;
    (stats, capabilities)
}

/// Run the admission checks on one font.
///
/// Returns the capabilities the typeface keeps, or `None` when the font
/// must be rejected: the table directory is abusive
/// ([`TableDirectory::validate`]), the `cmap` has more than
/// [`MAX_CMAP_ENCODING_RECORDS`] encoding records, format 13 subtables
/// with more than [`MAX_CMAP_FORMAT13_GROUPS`] groups in total or with
/// unsorted groups, or a format 14 variation selector with more than
/// [`MAX_CMAP_UVS_DEFAULT_RANGES`] default ranges, parsing the
/// `CFF ` / `CFF2` table would scan more than
/// [`MAX_CFF_PARSE_DICT_BYTES`]
/// DICT bytes, or the checks ran out of budget.
#[must_use]
pub fn admit(tables: &TableDirectory<'_>) -> Option<Capabilities> {
    if !tables.validate() {
        return None;
    }
    let (stats, capabilities) = measure_with_capabilities(tables);
    let accepted = !stats.exhausted
        && stats.cmap_records <= MAX_CMAP_ENCODING_RECORDS
        && stats.cmap_format13_groups <= MAX_CMAP_FORMAT13_GROUPS
        && !stats.cmap_format13_unsorted
        && stats.cmap_uvs_default_ranges <= MAX_CMAP_UVS_DEFAULT_RANGES
        && stats.cff_dict_bytes <= MAX_CFF_PARSE_DICT_BYTES;
    accepted.then_some(capabilities)
}

/// Glyph id → `SVG ` document record index, built once per typeface.
///
/// `ttf-parser` finds the SVG document of a glyph by scanning every
/// document record (up to 65535) on each lookup. This index answers the
/// same question — the *first* record, in table order, whose glyph range
/// contains the glyph — in constant time.
#[derive(Debug, Clone, Default)]
pub struct SvgIndex {
    /// Record index per glyph id; `u16::MAX` for "no document".
    records: Vec<u16>,
    /// Glyph slots visited while building the index.
    work: u64,
}

impl SvgIndex {
    /// Build the index from a raw `SVG ` table for a font with
    /// `num_glyphs` glyphs.
    ///
    /// Returns `None` — SVG glyphs are then disabled for the typeface —
    /// when the record ranges cover more than [`MAX_SVG_INDEX_WORK`]
    /// glyph slots in total (real tables cover every glyph at most once).
    #[must_use]
    pub fn build(svg: &[u8], num_glyphs: u16) -> Option<Self> {
        // version u16, svgDocumentListOffset u32; the list is numEntries
        // u16, then { startGlyphID u16, endGlyphID u16, svgDocOffset u32,
        // svgDocLength u32 } records.
        let list = to_usize(be_u32(svg, 2)?);
        let count = be_u16(svg, list)?;
        let mut records = vec![u16::MAX; usize::from(num_glyphs)];
        let mut work = 0u64;
        for i in 0..count {
            let at = list.checked_add(2 + usize::from(i) * 12)?;
            let (start, end) = (be_u16(svg, at)?, be_u16(svg, at.checked_add(2)?)?);
            work += 1;
            if start > end || start >= num_glyphs {
                continue;
            }
            let end = end.min(num_glyphs - 1);
            work += u64::from(end - start) + 1;
            if work > MAX_SVG_INDEX_WORK {
                return None;
            }
            for slot in &mut records[usize::from(start)..=usize::from(end)] {
                if *slot == u16::MAX {
                    *slot = i;
                }
            }
        }
        Some(Self { records, work })
    }

    /// Index of the first document record covering `glyph`, if any.
    #[must_use]
    pub fn record(&self, glyph: u16) -> Option<u16> {
        self.records
            .get(usize::from(glyph))
            .copied()
            .filter(|&record| record != u16::MAX)
    }

    /// Glyph slots and records visited while building the index.
    #[must_use]
    pub const fn work(&self) -> u64 {
        self.work
    }
}
