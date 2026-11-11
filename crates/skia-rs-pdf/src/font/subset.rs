//! Byte-level TrueType subsetter for PDF embedding.
//!
//! This subsetter prunes a TrueType font's `glyf` / `loca` tables so the
//! emitted `FontFile2` stream contains only the glyph outlines actually used
//! by the document (plus `.notdef` and composite-glyph dependencies), while
//! preserving every other table unchanged. Preserving `cmap`, `hmtx`,
//! `hhea`, `OS/2`, `post`, `name`, `head`, `maxp` lets the PDF continue to
//! reference glyphs by character code through the font's built-in
//! `WinAnsiEncoding` cmap — which is what `PdfFont::truetype` embedding
//! relies on.
//!
//! # Why roll our own?
//!
//! The `subsetter` crate (typst) produces output explicitly designed for
//! CID-keyed Type0 PDF embedding: it strips `cmap` and expects the caller
//! to provide a replacement in PDF. Our embedding path is simple TrueType
//! with `WinAnsi` encoding, where the reader walks the font's own cmap — so
//! a `subsetter` drop-in would break glyph resolution. Klippa (fontations)
//! would work but is not yet a stable crate on crates.io.
//!
//! # Strategy
//!
//! We keep `numGlyphs` exactly as-is: unused glyphs are represented as
//! zero-length entries in `loca`, so every glyph ID that previously existed
//! still resolves (to an empty outline for unused glyphs). This avoids any
//! renumbering — `cmap`, `hmtx`, `hhea.numberOfHMetrics`, `maxp.numGlyphs`
//! all stay valid without modification.
//!
//! Composite glyphs recursively pull in their component glyphs; we follow
//! the `GLYF_COMPONENT` / `MORE_COMPONENTS` flags to compute the full
//! transitive closure before pruning.
//!
//! Output size is dominated by the surviving `glyf` entries plus the
//! untouched tables — in practice a 5-glyph subset of a 200 KB font falls
//! to 10-30 KB (post-flate).

use std::collections::BTreeSet;

/// Upper bound on the number of table records a font may carry and still be
/// subsetted. Real fonts have a few dozen tables; anything beyond this is
/// treated as hostile so directory bookkeeping stays small.
const MAX_SUBSET_TABLES: usize = 256;

/// Subsetting failure modes.
#[derive(Debug)]
pub enum SubsetError {
    /// Font data too short or malformed to read the offset subtable.
    Malformed(&'static str),
    /// The font is a TrueType Collection (`ttcf`); subsetting a specific
    /// face out of a collection is not supported here.
    CollectionNotSupported,
    /// Required table missing (glyf, loca, head, maxp).
    MissingTable(&'static str),
}

impl core::fmt::Display for SubsetError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::Malformed(why) => write!(f, "malformed font: {why}"),
            Self::CollectionNotSupported => write!(f, "TTC collection not supported"),
            Self::MissingTable(t) => write!(f, "missing required table: {t}"),
        }
    }
}

impl std::error::Error for SubsetError {}

/// The four tables a glyf-flavoured TrueType font must carry to be embedded
/// as a `FontFile2` stream and subsetted.
struct CoreTables<'a> {
    glyf: &'a [u8],
    loca: &'a [u8],
    head: &'a [u8],
    num_glyphs: usize,
    long_loca: bool,
}

/// Locate and sanity-check `glyf`/`loca`/`head`/`maxp`.
fn core_tables<'a>(data: &'a [u8], face: &Face) -> Result<CoreTables<'a>, SubsetError> {
    let glyf = face
        .table(data, *b"glyf")
        .ok_or(SubsetError::MissingTable("glyf"))?;
    let loca = face
        .table(data, *b"loca")
        .ok_or(SubsetError::MissingTable("loca"))?;
    let head = face
        .table(data, *b"head")
        .ok_or(SubsetError::MissingTable("head"))?;
    let maxp = face
        .table(data, *b"maxp")
        .ok_or(SubsetError::MissingTable("maxp"))?;

    // head.indexToLocFormat is at offset 50-51 (u16). 0 = short (u16 * 2),
    // 1 = long (u32).
    if head.len() < 54 {
        return Err(SubsetError::Malformed("head table too short"));
    }
    let long_loca = read_u16_be(head, 50) == 1;

    // maxp.numGlyphs at offset 4 (u16).
    if maxp.len() < 6 {
        return Err(SubsetError::Malformed("maxp table too short"));
    }
    let num_glyphs = usize::from(read_u16_be(maxp, 4));
    if num_glyphs == 0 {
        // Every TrueType font has at least `.notdef`; a zero-glyph font has
        // no glyph 0 for the subsetter to keep.
        return Err(SubsetError::Malformed("font has no glyphs"));
    }

    Ok(CoreTables {
        glyf,
        loca,
        head,
        num_glyphs,
        long_loca,
    })
}

/// Check that `data` is a single-face, glyf-flavoured TrueType font that can
/// legitimately be embedded as a PDF `FontFile2` stream.
///
/// Rejects collections, CFF-flavoured OpenType (`OTTO`), truncated table
/// directories, fonts missing `glyf`/`loca`/`head`/`maxp`, zero-glyph fonts
/// and anything the text stack does not admit (see [`admit_truetype`]).
#[cfg(test)]
pub fn validate_truetype(data: &[u8]) -> Result<(), SubsetError> {
    admit_truetype(data).map(|_| ())
}

/// [`validate_truetype`], returning the typeface the font was admitted
/// as.
///
/// The font is never handed to a font parser directly: after the
/// byte-level checks it has to pass `skia_rs_text::Typeface::from_data`,
/// whose admission checks reject fonts that parse but are built to make
/// every later table read expensive. All metric, width and character
/// map reads of the PDF backend then go through that typeface.
pub fn admit_truetype(data: &[u8]) -> Result<skia_rs_text::Typeface, SubsetError> {
    let face = read_face(data)?;
    core_tables(data, &face)?;
    skia_rs_text::Typeface::from_data(data.to_vec())
        .ok_or(SubsetError::Malformed("font tables failed to parse"))
}

/// Subset a TrueType font to include only the specified glyph IDs (plus
/// any glyphs they reference as composite components, transitively, and
/// `.notdef` (glyph 0) which PDF viewers always expect to be present).
///
/// Returns a byte stream containing a fresh TrueType font identical to
/// the input in every way *except* that the `glyf` table contains only
/// the used glyphs' outlines (with zero-length entries for the rest) and
/// the `loca` table has been rebuilt accordingly. `head.checkSumAdjustment`
/// is zeroed — PDF readers and PDF/A validators do not require a valid
/// checksum on embedded `FontFile2` streams, and computing it correctly
/// would require re-hashing the entire output file.
///
/// The input is treated as untrusted: every offset is bounds-checked with
/// overflow-safe arithmetic. Fonts whose table directory is implausible
/// (too many records, duplicate tags, overlapping bodies, bodies inside the
/// directory) are rejected, and so are fonts whose `loca` offsets decrease
/// or point past the end of `glyf` — with monotonic offsets no two glyphs
/// share bytes, so the rebuilt `glyf` (and with it the output) can never be
/// larger than the input plus alignment padding.
pub fn subset_truetype(data: &[u8], used_glyphs: &BTreeSet<u16>) -> Result<Vec<u8>, SubsetError> {
    let face = read_face(data)?;
    check_subsettable(&face)?;
    let core = core_tables(data, &face)?;

    // Parse loca to get current glyph byte offsets.
    let glyf_offsets = parse_loca(core.loca, core.long_loca, core.num_glyphs)?;
    if glyf_offsets.len() != core.num_glyphs + 1 {
        return Err(SubsetError::Malformed("loca length mismatch"));
    }
    check_loca(core.glyf, &glyf_offsets)?;

    // Compute the transitive closure of used glyphs — composite glyphs pull
    // in their components. Always include glyph 0 (.notdef).
    let mut keep: BTreeSet<u16> = BTreeSet::new();
    keep.insert(0);
    for &gid in used_glyphs {
        if usize::from(gid) < core.num_glyphs {
            keep.insert(gid);
        }
    }
    expand_composites(
        core.glyf,
        &glyf_offsets,
        &mut keep,
        u16::try_from(core.num_glyphs).unwrap_or(u16::MAX),
    );

    // Rebuild glyf + loca. For unused glyphs we emit a zero-length slot
    // (loca[i] == loca[i+1]). For used glyphs we copy their bytes verbatim.
    let (new_glyf, new_loca) =
        rebuild_glyf_and_loca(core.glyf, &glyf_offsets, &keep, core.long_loca)?;

    // Zero out checkSumAdjustment (bytes 8..12) so the output is well-formed
    // even without recomputing the file checksum. `core_tables` guarantees
    // the head table is at least 54 bytes.
    let mut new_head = core.head.to_vec();
    new_head[8..12].copy_from_slice(&[0, 0, 0, 0]);

    // Write the new font with updated glyf + loca + head and every other
    // table borrowed straight from the input (no per-table copies).
    let mut tables: Vec<(Tag, &[u8])> = Vec::with_capacity(face.records.len());
    for rec in &face.records {
        let body: &[u8] = match &rec.tag {
            b"glyf" => &new_glyf,
            b"loca" => &new_loca,
            b"head" => &new_head,
            _ => data
                .get(rec.start..rec.end)
                .ok_or(SubsetError::Malformed("table body truncated"))?,
        };
        tables.push((rec.tag, body));
    }

    write_font(face.sfnt_version, &tables)
}

/// Raw face view with the tables we need to find quickly.
struct Face {
    sfnt_version: [u8; 4],
    records: Vec<TableRecord>,
}

type Tag = [u8; 4];

/// A table directory entry whose byte range has already been validated to
/// lie inside the font data.
#[derive(Clone)]
struct TableRecord {
    tag: Tag,
    start: usize,
    end: usize,
}

impl Face {
    fn table<'a>(&self, data: &'a [u8], tag: Tag) -> Option<&'a [u8]> {
        self.records
            .iter()
            .find(|r| r.tag == tag)
            .and_then(|r| data.get(r.start..r.end))
    }
}

fn read_face(data: &[u8]) -> Result<Face, SubsetError> {
    if data.len() < 12 {
        return Err(SubsetError::Malformed("data < 12 bytes"));
    }
    let sfnt = &data[..4];
    // Reject TTC up front — the tests only use a single-face TTF.
    if sfnt == b"ttcf" {
        return Err(SubsetError::CollectionNotSupported);
    }
    // Accept 0x00010000 (TrueType) and 'true' (Apple TrueType). Reject 'OTTO'
    // (CFF-flavored OpenType) because it has no glyf/loca — our simple
    // TrueType embedding path wouldn't produce it anyway.
    let is_ttf = sfnt == [0x00, 0x01, 0x00, 0x00] || sfnt == b"true";
    if !is_ttf {
        return Err(SubsetError::Malformed(
            "unsupported sfnt version (expected TrueType)",
        ));
    }
    let num_tables = usize::from(read_u16_be(data, 4));
    // num_tables <= 65535, so this cannot overflow even on 16-bit usize.
    let directory_end = 12 + num_tables * 16;
    if data.len() < directory_end {
        return Err(SubsetError::Malformed("table directory truncated"));
    }
    let mut records = Vec::with_capacity(num_tables);
    for i in 0..num_tables {
        let rec_off = 12 + i * 16;
        let mut tag = [0u8; 4];
        tag.copy_from_slice(&data[rec_off..rec_off + 4]);
        let offset = read_u32_be(data, rec_off + 8);
        let length = read_u32_be(data, rec_off + 12);
        // Overflow-safe on 32-bit targets, where `offset + length` can wrap.
        let range = usize::try_from(offset).ok().and_then(|start| {
            let end = start.checked_add(usize::try_from(length).ok()?)?;
            (end <= data.len()).then_some((start, end))
        });
        let Some((start, end)) = range else {
            return Err(SubsetError::Malformed("table body truncated"));
        };
        records.push(TableRecord { tag, start, end });
    }

    let mut sfnt_version = [0u8; 4];
    sfnt_version.copy_from_slice(sfnt);
    Ok(Face {
        sfnt_version,
        records,
    })
}

/// Reject table directories no legitimate font has but which would let a
/// small input blow up the subsetter's output: too many records, duplicate
/// tags, bodies that overlap each other or the directory itself.
fn check_subsettable(face: &Face) -> Result<(), SubsetError> {
    if face.records.is_empty() || face.records.len() > MAX_SUBSET_TABLES {
        return Err(SubsetError::Malformed("implausible table count"));
    }

    let mut tags: Vec<Tag> = face.records.iter().map(|r| r.tag).collect();
    tags.sort_unstable();
    if tags.windows(2).any(|w| w[0] == w[1]) {
        return Err(SubsetError::Malformed("duplicate table tag"));
    }

    let directory_end = 12 + face.records.len() * 16;
    let mut ranges: Vec<(usize, usize)> = face
        .records
        .iter()
        .filter(|r| r.end > r.start)
        .map(|r| (r.start, r.end))
        .collect();
    ranges.sort_unstable();
    let mut previous_end = directory_end;
    for (start, end) in ranges {
        if start < previous_end {
            return Err(SubsetError::Malformed("overlapping table bodies"));
        }
        previous_end = end;
    }
    Ok(())
}

fn parse_loca(loca: &[u8], long: bool, num_glyphs: usize) -> Result<Vec<u32>, SubsetError> {
    let expected = if long {
        (num_glyphs + 1) * 4
    } else {
        (num_glyphs + 1) * 2
    };
    if loca.len() < expected {
        return Err(SubsetError::Malformed("loca too short"));
    }
    let mut out = Vec::with_capacity(num_glyphs + 1);
    for i in 0..=num_glyphs {
        let off = if long {
            read_u32_be(loca, i * 4)
        } else {
            // Short loca stores offset / 2.
            u32::from(read_u16_be(loca, i * 2)) * 2
        };
        out.push(off);
    }
    Ok(out)
}

/// Require `loca` offsets to be non-decreasing and inside `glyf`.
///
/// A valid font always satisfies this. One that does not can make many
/// glyphs alias the same bytes, so that keeping them multiplies the data:
/// a few hundred kilobytes of font used to expand to gigabytes.
fn check_loca(glyf: &[u8], offsets: &[u32]) -> Result<(), SubsetError> {
    if offsets.windows(2).any(|pair| pair[0] > pair[1]) {
        return Err(SubsetError::Malformed("loca offsets are not monotonic"));
    }
    let in_range = offsets
        .last()
        .is_none_or(|&last| usize::try_from(last).is_ok_and(|last| last <= glyf.len()));
    if !in_range {
        return Err(SubsetError::Malformed("loca offsets exceed the glyf table"));
    }
    Ok(())
}

/// Maximum nesting of composite glyphs followed when collecting components.
/// Fonts declare their own limit in `maxp.maxComponentDepth`, in practice a
/// single digit; rasterizers refuse deeper nesting.
const MAX_COMPOSITE_DEPTH: usize = 64;

/// Byte range of glyph `gid` inside `glyf`, or `None` when the glyph is
/// empty or its `loca` entries are out of range / non-monotonic.
fn glyph_range(glyf: &[u8], offsets: &[u32], gid: usize) -> Option<std::ops::Range<usize>> {
    let start = usize::try_from(*offsets.get(gid)?).ok()?;
    let end = usize::try_from(*offsets.get(gid.checked_add(1)?)?).ok()?;
    (end > start && end <= glyf.len()).then_some(start..end)
}

/// Flag bits in composite glyph component records.
const ARG_1_AND_2_ARE_WORDS: u16 = 0x0001;
const WE_HAVE_A_SCALE: u16 = 0x0008;
const MORE_COMPONENTS: u16 = 0x0020;
const WE_HAVE_AN_X_AND_Y_SCALE: u16 = 0x0040;
const WE_HAVE_A_TWO_BY_TWO: u16 = 0x0080;

/// Add to `keep` the component glyphs referenced — directly or through
/// further composites — by the composite glyphs already in it.
///
/// Each glyph is visited once (a worklist, not repeated passes over the
/// whole set), and components nested deeper than [`MAX_COMPOSITE_DEPTH`]
/// below a glyph of the original set are not followed, so the work is
/// bounded by the size of `glyf` whatever the font claims.
fn expand_composites(glyf: &[u8], offsets: &[u32], keep: &mut BTreeSet<u16>, num_glyphs: u16) {
    // Breadth-first, so every glyph is first reached at its minimum depth and
    // the depth cap never cuts off components that a shallower path keeps.
    let mut pending: std::collections::VecDeque<(u16, usize)> =
        keep.iter().map(|&gid| (gid, 0)).collect();
    while let Some((gid, depth)) = pending.pop_front() {
        let Some(range) = glyph_range(glyf, offsets, usize::from(gid)) else {
            continue;
        };
        let body = &glyf[range];
        // numberOfContours (i16) at offset 0. Negative = composite.
        if body.len() < 10 || read_i16_be(body, 0) >= 0 {
            continue;
        }

        // Walk composite components starting after the 10-byte header
        // (numberOfContours + xMin/yMin/xMax/yMax).
        let mut cursor = 10;
        while cursor + 4 <= body.len() {
            let flags = read_u16_be(body, cursor);
            let child_gid = read_u16_be(body, cursor + 2);
            cursor += 4;

            if child_gid < num_glyphs && depth < MAX_COMPOSITE_DEPTH && keep.insert(child_gid) {
                pending.push_back((child_gid, depth + 1));
            }

            // Skip over argument payload.
            cursor += if flags & ARG_1_AND_2_ARE_WORDS != 0 {
                4
            } else {
                2
            };
            if flags & WE_HAVE_A_SCALE != 0 {
                cursor += 2;
            } else if flags & WE_HAVE_AN_X_AND_Y_SCALE != 0 {
                cursor += 4;
            } else if flags & WE_HAVE_A_TWO_BY_TWO != 0 {
                cursor += 8;
            }

            if flags & MORE_COMPONENTS == 0 {
                break;
            }
        }
    }
}

/// Rebuild the glyf and loca tables retaining only glyphs in `keep`.
///
/// Fails (rather than clamping or growing) when the rebuilt `glyf` would
/// exceed the source `glyf` plus per-glyph padding, or no longer fit the
/// source font's `loca` format — only possible for malformed fonts whose
/// `loca` entries overlap, so kept glyphs duplicate data. (`subset_truetype`
/// rejects such fonts up front; this is the second line of defence.)
fn rebuild_glyf_and_loca(
    glyf: &[u8],
    offsets: &[u32],
    keep: &BTreeSet<u16>,
    long_loca: bool,
) -> Result<(Vec<u8>, Vec<u8>), SubsetError> {
    const TOO_LARGE: SubsetError = SubsetError::Malformed("rebuilt glyf exceeds loca range");

    let num_glyphs = offsets.len().saturating_sub(1);
    // Kept glyphs can only duplicate data when loca entries overlap; cap the
    // rebuilt table at the size of the source (plus one padding byte per
    // glyph) and at what the loca format can address, so a hostile loca
    // cannot make the output grow.
    let format_max: usize = if long_loca {
        usize::try_from(u32::MAX).unwrap_or(usize::MAX)
    } else {
        usize::from(u16::MAX) * 2
    };
    let max_len = format_max.min(glyf.len().saturating_add(num_glyphs));
    let mut new_glyf: Vec<u8> = Vec::with_capacity(glyf.len());
    let mut new_offsets: Vec<u32> = Vec::with_capacity(num_glyphs + 1);
    new_offsets.push(0);

    for gid in 0..num_glyphs {
        let kept = u16::try_from(gid).is_ok_and(|g| keep.contains(&g));
        if kept && let Some(range) = glyph_range(glyf, offsets, gid) {
            if new_glyf.len() + range.len() > max_len {
                return Err(TOO_LARGE);
            }
            new_glyf.extend_from_slice(&glyf[range]);
        }
        // If short loca is in effect, offsets must be 2-byte aligned — pad
        // with a zero byte when the running offset is odd.
        if !long_loca && new_glyf.len() % 2 == 1 {
            new_glyf.push(0);
        }
        new_offsets.push(u32::try_from(new_glyf.len()).map_err(|_| TOO_LARGE)?);
    }

    // Emit loca in the same format as the source.
    let mut new_loca: Vec<u8> =
        Vec::with_capacity(new_offsets.len() * if long_loca { 4 } else { 2 });
    if long_loca {
        for o in &new_offsets {
            new_loca.extend_from_slice(&o.to_be_bytes());
        }
    } else {
        for o in &new_offsets {
            let half = u16::try_from(*o / 2).map_err(|_| TOO_LARGE)?;
            new_loca.extend_from_slice(&half.to_be_bytes());
        }
    }

    Ok((new_glyf, new_loca))
}

/// Write an sfnt-packed font with the given tables. Tables are serialised
/// in tag-alphabetical order per the spec's "recommended order" guidance,
/// with 4-byte zero padding after each table body. Each table's own
/// checksum is computed and stored in its table record.
fn write_font(sfnt_version: [u8; 4], tables: &[(Tag, &[u8])]) -> Result<Vec<u8>, SubsetError> {
    const TOO_LARGE: SubsetError = SubsetError::Malformed("subset font too large");

    let mut sorted: Vec<(Tag, &[u8])> = tables.to_vec();
    sorted.sort_by_key(|t| t.0);

    let num_tables = u16::try_from(sorted.len()).map_err(|_| TOO_LARGE)?;
    if num_tables == 0 {
        return Err(SubsetError::Malformed("no tables to write"));
    }
    // searchRange = 16 * 2^floor(log2(numTables)); computed in u32 so a
    // large table count can never overflow the u16 header fields silently.
    let entry_selector = u32::from(num_tables).ilog2();
    let search_range = (1u32 << entry_selector) * 16;
    let range_shift = u32::from(num_tables) * 16 - search_range;
    let entry_selector = u16::try_from(entry_selector).map_err(|_| TOO_LARGE)?;
    let search_range = u16::try_from(search_range).map_err(|_| TOO_LARGE)?;
    let range_shift = u16::try_from(range_shift).map_err(|_| TOO_LARGE)?;

    let directory_size = 12 + sorted.len() * 16;

    // Lay out each table body at a 4-byte-aligned offset following the
    // directory.
    let mut body_offsets: Vec<u32> = Vec::with_capacity(sorted.len());
    let mut cursor = directory_size;
    for (_, body) in &sorted {
        body_offsets.push(u32::try_from(cursor).map_err(|_| TOO_LARGE)?);
        cursor = cursor
            .checked_add(body.len())
            .and_then(|c| c.checked_next_multiple_of(4))
            .ok_or(TOO_LARGE)?;
    }
    let total_size = cursor;

    let mut out = Vec::with_capacity(total_size);

    // Offset subtable.
    out.extend_from_slice(&sfnt_version);
    out.extend_from_slice(&num_tables.to_be_bytes());
    out.extend_from_slice(&search_range.to_be_bytes());
    out.extend_from_slice(&entry_selector.to_be_bytes());
    out.extend_from_slice(&range_shift.to_be_bytes());

    // Table records.
    for ((tag, body), offset) in sorted.iter().zip(body_offsets.iter()) {
        let checksum = table_checksum(body);
        out.extend_from_slice(tag);
        out.extend_from_slice(&checksum.to_be_bytes());
        out.extend_from_slice(&offset.to_be_bytes());
        out.extend_from_slice(
            &u32::try_from(body.len())
                .map_err(|_| TOO_LARGE)?
                .to_be_bytes(),
        );
    }

    // Table bodies.
    for (_, body) in &sorted {
        while out.len() % 4 != 0 {
            out.push(0);
        }
        out.extend_from_slice(body);
    }
    // Trailing pad.
    while out.len() % 4 != 0 {
        out.push(0);
    }

    Ok(out)
}

/// OpenType table checksum: sum of 32-bit big-endian words in the table,
/// with the tail zero-padded.
fn table_checksum(body: &[u8]) -> u32 {
    let mut sum: u32 = 0;
    let mut i = 0;
    while i + 4 <= body.len() {
        let w = u32::from_be_bytes([body[i], body[i + 1], body[i + 2], body[i + 3]]);
        sum = sum.wrapping_add(w);
        i += 4;
    }
    if i < body.len() {
        let mut tail = [0u8; 4];
        for (j, b) in body[i..].iter().enumerate() {
            tail[j] = *b;
        }
        sum = sum.wrapping_add(u32::from_be_bytes(tail));
    }
    sum
}

const fn read_u16_be(buf: &[u8], off: usize) -> u16 {
    u16::from_be_bytes([buf[off], buf[off + 1]])
}

const fn read_i16_be(buf: &[u8], off: usize) -> i16 {
    i16::from_be_bytes([buf[off], buf[off + 1]])
}

const fn read_u32_be(buf: &[u8], off: usize) -> u32 {
    u32::from_be_bytes([buf[off], buf[off + 1], buf[off + 2], buf[off + 3]])
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeSet;

    const DEMO_TTF: &[u8] = include_bytes!("../../tests/fixtures/demo.ttf");

    /// A raw table directory record: `(tag, offset, length)`.
    type RawRecord = ([u8; 4], u32, u32);

    /// Build an sfnt from raw directory records followed by `payload`
    /// bytes (which start right after the directory).
    fn raw_sfnt(records: &[RawRecord], payload: &[u8]) -> Vec<u8> {
        let mut out = vec![0x00, 0x01, 0x00, 0x00];
        out.extend_from_slice(&u16::try_from(records.len()).unwrap().to_be_bytes());
        out.extend_from_slice(&[0u8; 6]);
        for (tag, offset, length) in records {
            out.extend_from_slice(tag);
            out.extend_from_slice(&[0u8; 4]);
            out.extend_from_slice(&offset.to_be_bytes());
            out.extend_from_slice(&length.to_be_bytes());
        }
        out.extend_from_slice(payload);
        out
    }

    /// Payload holding a 54-byte head, a 6-byte maxp with `num_glyphs`, a
    /// short loca with `num_glyphs + 1` zero entries, and an 8-byte glyf.
    /// Returns the records (offsets relative to a directory of `extra`
    /// additional records) and the payload.
    fn core_payload(num_glyphs: u16, extra: usize) -> (Vec<RawRecord>, Vec<u8>) {
        let dir = u32::try_from(12 + (4 + extra) * 16).unwrap();
        let loca_len = (u32::from(num_glyphs) + 1) * 2;
        let mut payload = vec![0u8; 54];
        payload.extend_from_slice(&[0, 0, 0, 0]);
        payload.extend_from_slice(&num_glyphs.to_be_bytes());
        payload.extend_from_slice(&vec![0u8; usize::try_from(loca_len).unwrap()]);
        payload.extend_from_slice(&[0u8; 8]);
        let records = vec![
            (*b"head", dir, 54),
            (*b"maxp", dir + 54, 6),
            (*b"loca", dir + 60, loca_len),
            (*b"glyf", dir + 60 + loca_len, 8),
        ];
        (records, payload)
    }

    #[test]
    fn subset_preserves_requested_glyphs() {
        let mut keep: BTreeSet<u16> = BTreeSet::new();
        keep.insert(1); // .notdef is auto-included; 1 is "A" in demo.ttf
        let out = subset_truetype(DEMO_TTF, &keep).expect("subset");
        // Output must still be parseable as a TrueType face.
        let face = ttf_parser::Face::parse(&out, 0).expect("parse subset");
        assert!(face.tables().glyf.is_some());
        // numGlyphs preserved.
        assert_eq!(face.number_of_glyphs(), {
            ttf_parser::Face::parse(DEMO_TTF, 0)
                .unwrap()
                .number_of_glyphs()
        });
    }

    #[test]
    fn subset_always_includes_glyph_zero() {
        let keep: BTreeSet<u16> = BTreeSet::new();
        let out = subset_truetype(DEMO_TTF, &keep).expect("subset with empty set");
        let face = ttf_parser::Face::parse(&out, 0).expect("parse");
        // Glyph 0 outline must still be present (it's .notdef, may be empty
        // for demo.ttf, but parse must succeed and the id is valid).
        assert!(face.number_of_glyphs() >= 1);
    }

    #[test]
    fn subset_is_not_larger_than_input() {
        let mut keep: BTreeSet<u16> = BTreeSet::new();
        keep.insert(1);
        let out = subset_truetype(DEMO_TTF, &keep).expect("subset");
        // For this tiny fixture the size may be comparable — but it must
        // never exceed the input + reasonable directory overhead.
        assert!(
            out.len() <= DEMO_TTF.len() + 64,
            "subset {} > input {} + overhead",
            out.len(),
            DEMO_TTF.len()
        );
    }

    #[test]
    fn subset_rejects_ttc_data() {
        let mut ttc = vec![b't', b't', b'c', b'f'];
        ttc.extend_from_slice(&[0u8; 12]); // rest garbage
        let err = subset_truetype(&ttc, &BTreeSet::new()).unwrap_err();
        assert!(
            matches!(err, SubsetError::CollectionNotSupported),
            "unexpected error: {err}"
        );
    }

    #[test]
    fn subset_rejects_truncated_data() {
        let err = subset_truetype(&[0u8; 4], &BTreeSet::new()).unwrap_err();
        assert!(
            matches!(err, SubsetError::Malformed(_)),
            "unexpected error: {err}"
        );
    }

    #[test]
    fn subset_accepts_minimal_well_formed_directory() {
        // Guards the hostile-font tests below: the same builder with sane
        // values must be accepted, so those tests fail for the right reason.
        let (records, payload) = core_payload(1, 0);
        let font = raw_sfnt(&records, &payload);
        subset_truetype(&font, &BTreeSet::new()).expect("well-formed minimal font");
    }

    #[test]
    fn subset_rejects_zero_glyph_font() {
        // maxp.numGlyphs == 0 used to index offsets[1] out of bounds for the
        // unconditionally-kept glyph 0.
        let (records, payload) = core_payload(0, 0);
        let font = raw_sfnt(&records, &payload);
        let err = subset_truetype(&font, &BTreeSet::new()).unwrap_err();
        assert!(
            matches!(err, SubsetError::Malformed(_)),
            "unexpected error: {err}"
        );
        assert!(validate_truetype(&font).is_err());
    }

    #[test]
    fn subset_rejects_duplicate_table_tags() {
        let (mut records, mut payload) = core_payload(1, 1);
        let end = u32::try_from(12 + 5 * 16 + payload.len()).unwrap();
        payload.extend_from_slice(&[0u8; 4]);
        records.push((*b"head", end, 4));
        let font = raw_sfnt(&records, &payload);
        let err = subset_truetype(&font, &BTreeSet::new()).unwrap_err();
        assert!(
            matches!(err, SubsetError::Malformed("duplicate table tag")),
            "unexpected error: {err}"
        );
    }

    #[test]
    fn subset_rejects_overlapping_table_bodies() {
        // An extra record aliasing the whole file (directory included) is
        // how a small font used to be amplified into a huge copy.
        let (mut records, payload) = core_payload(1, 1);
        let total = u32::try_from(12 + 5 * 16 + payload.len()).unwrap();
        records.push((*b"junk", 0, total));
        let font = raw_sfnt(&records, &payload);
        let err = subset_truetype(&font, &BTreeSet::new()).unwrap_err();
        assert!(
            matches!(err, SubsetError::Malformed("overlapping table bodies")),
            "unexpected error: {err}"
        );
    }

    #[test]
    fn subset_rejects_excessive_table_count() {
        // 5000 distinct zero-length records: previously accepted, and (with
        // overflow checks on) overflowed the u16 searchRange arithmetic.
        let extra = 5000usize;
        let (mut records, payload) = core_payload(1, extra);
        for i in 0..extra {
            let n = u32::try_from(i).unwrap();
            let tag = [
                b'a' + u8::try_from(n / 676 % 26).unwrap(),
                b'a' + u8::try_from(n / 26 % 26).unwrap(),
                b'a' + u8::try_from(n % 26).unwrap(),
                b'0',
            ];
            records.push((tag, 0, 0));
        }
        let font = raw_sfnt(&records, &payload);
        let err = subset_truetype(&font, &BTreeSet::new()).unwrap_err();
        assert!(
            matches!(err, SubsetError::Malformed("implausible table count")),
            "unexpected error: {err}"
        );
    }

    #[test]
    fn subset_rejects_out_of_range_table_offsets() {
        // offset + length wraps a 32-bit usize; must be rejected, not sliced.
        let (mut records, payload) = core_payload(1, 0);
        records[3] = (*b"glyf", 0xFFFF_FFF0, 0x20);
        let font = raw_sfnt(&records, &payload);
        let err = subset_truetype(&font, &BTreeSet::new()).unwrap_err();
        assert!(
            matches!(err, SubsetError::Malformed("table body truncated")),
            "unexpected error: {err}"
        );
    }

    #[test]
    fn rebuild_fails_instead_of_duplicating_aliased_glyphs() {
        // Non-monotonic loca: glyphs 0 and 2 both cover the same 70 KB, so
        // keeping both would emit 140 KB from a 70 KB table.
        let glyf = vec![0u8; 70_000];
        let offsets = [0u32, 70_000, 0, 70_000];
        let keep: BTreeSet<u16> = [0u16, 2].into_iter().collect();
        assert!(rebuild_glyf_and_loca(&glyf, &offsets, &keep, false).is_err());
        // A long loca could address the duplicate, but it is still refused.
        assert!(rebuild_glyf_and_loca(&glyf, &offsets, &keep, true).is_err());
        // Keeping just one of them is the whole table, which is fine.
        let one: BTreeSet<u16> = std::iter::once(0u16).collect();
        let (new_glyf, _) = rebuild_glyf_and_loca(&glyf, &offsets, &one, true).unwrap();
        assert_eq!(new_glyf.len(), 70_000);
    }

    /// A long-loca font with `loca` and `glyf` as given (plus the `head`,
    /// `hhea`, `hmtx` and `maxp` tables `ttf-parser` insists on).
    fn font_with_glyphs(loca: &[u32], glyf: &[u8]) -> Vec<u8> {
        let num_glyphs = u16::try_from(loca.len() - 1).unwrap();
        let mut head = vec![0u8; 54];
        head[0..4].copy_from_slice(&[0, 1, 0, 0]);
        head[12..16].copy_from_slice(&0x5F0F_3CF5u32.to_be_bytes());
        head[18..20].copy_from_slice(&1000u16.to_be_bytes());
        head[50..52].copy_from_slice(&1u16.to_be_bytes());
        let mut hhea = vec![0u8; 36];
        hhea[0..4].copy_from_slice(&[0, 1, 0, 0]);
        hhea[34..36].copy_from_slice(&1u16.to_be_bytes());
        let hmtx = vec![0u8; 4 + 2 * (usize::from(num_glyphs) - 1)];
        let mut maxp = vec![0, 0, 0x50, 0, 0, 0];
        maxp[4..6].copy_from_slice(&num_glyphs.to_be_bytes());
        let loca_bytes: Vec<u8> = loca.iter().flat_map(|o| o.to_be_bytes()).collect();

        let mut tables: Vec<(Tag, Vec<u8>)> = vec![
            (*b"glyf", glyf.to_vec()),
            (*b"head", head),
            (*b"hhea", hhea),
            (*b"hmtx", hmtx),
            (*b"loca", loca_bytes),
            (*b"maxp", maxp),
        ];
        let mut records: Vec<RawRecord> = Vec::new();
        let mut payload: Vec<u8> = Vec::new();
        let directory = 12 + tables.len() * 16;
        for (tag, body) in &mut tables {
            while body.len() % 4 != 0 {
                body.push(0);
            }
            records.push((
                *tag,
                u32::try_from(directory + payload.len()).unwrap(),
                u32::try_from(body.len()).unwrap(),
            ));
            payload.extend_from_slice(body);
        }
        raw_sfnt(&records, &payload)
    }

    /// A composite glyph (16 bytes) whose single component is `child`.
    fn composite_referencing(child: u16) -> [u8; 16] {
        let mut glyph = [0u8; 16];
        glyph[0..2].copy_from_slice(&(-1i16).to_be_bytes());
        glyph[12..14].copy_from_slice(&child.to_be_bytes());
        glyph
    }

    #[test]
    fn subset_rejects_aliasing_loca() {
        // Glyph 0 is a composite naming every even glyph, and every even
        // glyph's loca range is the whole glyf table: 72 KB of font used to
        // subset to 96 MB (and a 360 KB one to 2.4 GB).
        let components: u16 = 4000;
        let mut glyf = vec![0u8; 10];
        glyf[0..2].copy_from_slice(&(-1i16).to_be_bytes());
        for c in 0..components {
            let flags: u16 = if c + 1 < components { 0x0020 } else { 0 };
            glyf.extend_from_slice(&flags.to_be_bytes());
            glyf.extend_from_slice(&((c + 1) * 2).to_be_bytes());
            glyf.extend_from_slice(&[0, 0]);
        }
        while !glyf.len().is_multiple_of(4) {
            glyf.push(0);
        }
        let whole = u32::try_from(glyf.len()).unwrap();
        let num_glyphs = usize::from(components) * 2 + 2;
        let loca: Vec<u32> = (0..=num_glyphs)
            .map(|i| if i % 2 == 0 { 0 } else { whole })
            .collect();
        let font = font_with_glyphs(&loca, &glyf);
        assert!(font.len() < 80_000);
        validate_truetype(&font).expect("the table directory itself is sound");

        let err = subset_truetype(&font, &BTreeSet::new()).unwrap_err();
        assert!(
            matches!(
                err,
                SubsetError::Malformed("loca offsets are not monotonic")
            ),
            "unexpected error: {err}"
        );

        // An offset past the end of glyf is rejected too.
        let font = font_with_glyphs(&[0, 16, 4096], &[0u8; 16]);
        let err = subset_truetype(&font, &BTreeSet::new()).unwrap_err();
        assert!(
            matches!(
                err,
                SubsetError::Malformed("loca offsets exceed the glyf table")
            ),
            "unexpected error: {err}"
        );
    }

    #[test]
    fn subset_output_never_exceeds_input() {
        // A well-formed font with a composite: glyph 0 -> 1 -> 2 (simple).
        let mut glyf = Vec::new();
        glyf.extend_from_slice(&composite_referencing(1));
        glyf.extend_from_slice(&composite_referencing(2));
        glyf.extend_from_slice(&[0u8; 32]);
        glyf.extend_from_slice(&[0u8; 64]); // glyph 3, unused
        let font = font_with_glyphs(&[0, 16, 32, 64, 128], &glyf);
        let out = subset_truetype(&font, &BTreeSet::new()).expect("subset");
        assert_eq!(out.len(), font.len() - 64, "only glyph 3 is dropped");
        ttf_parser::Face::parse(&out, 0).expect("subset parses");
    }

    #[test]
    fn composite_chain_is_expanded_once_with_a_depth_cap() {
        use std::time::{Duration, Instant};
        // Glyph g is a composite of glyph g + 1: a 60 000-link chain from
        // .notdef. The fixed-point loop used to rescan the whole keep-set
        // once per link (8 s for 20 000 links in an optimised build).
        let links: u16 = 60_000;
        let mut glyf = Vec::with_capacity(usize::from(links) * 16);
        let mut offsets: Vec<u32> = vec![0];
        for g in 0..links {
            glyf.extend_from_slice(&composite_referencing(g + 1));
            offsets.push(u32::try_from(glyf.len()).unwrap());
        }
        offsets.push(u32::try_from(glyf.len()).unwrap());

        let start = Instant::now();
        let mut keep: BTreeSet<u16> = std::iter::once(0u16).collect();
        expand_composites(&glyf, &offsets, &mut keep, links + 1);
        assert!(
            start.elapsed() < Duration::from_secs(5),
            "{:?}",
            start.elapsed()
        );
        // The chain is followed MAX_COMPOSITE_DEPTH links deep and no more.
        let expected: Vec<u16> = (0..=u16::try_from(MAX_COMPOSITE_DEPTH).unwrap()).collect();
        assert_eq!(keep.into_iter().collect::<Vec<_>>(), expected);

        // A cycle (0 -> 1 -> 0) terminates, and a shallow tree is complete.
        let mut glyf = Vec::new();
        glyf.extend_from_slice(&composite_referencing(1));
        glyf.extend_from_slice(&composite_referencing(0));
        let mut keep: BTreeSet<u16> = std::iter::once(0u16).collect();
        expand_composites(&glyf, &[0, 16, 32], &mut keep, 2);
        assert_eq!(keep.into_iter().collect::<Vec<_>>(), vec![0, 1]);
    }

    #[test]
    fn expand_composites_tolerates_short_offset_table() {
        // A keep-set entry with no loca slot must be skipped, not indexed.
        let mut keep: BTreeSet<u16> = [0u16, 7].into_iter().collect();
        expand_composites(&[0u8; 16], &[0, 16], &mut keep, 8);
        assert_eq!(keep.len(), 2);
    }

    #[test]
    fn validate_truetype_accepts_demo_and_rejects_garbage() {
        validate_truetype(DEMO_TTF).expect("demo.ttf is a valid TrueType font");
        assert!(validate_truetype(&[0, 1, 2, 3]).is_err());
        let mut otto = b"OTTO".to_vec();
        otto.extend_from_slice(&[0u8; 32]);
        assert!(validate_truetype(&otto).is_err());
    }

    #[test]
    fn table_checksum_matches_zero_for_empty() {
        assert_eq!(table_checksum(&[]), 0);
    }

    #[test]
    fn table_checksum_pads_tail() {
        // 5 bytes → first word = [1,2,3,4], second = [5,0,0,0].
        let body = [1u8, 2, 3, 4, 5];
        let expected =
            u32::from_be_bytes([1, 2, 3, 4]).wrapping_add(u32::from_be_bytes([5, 0, 0, 0]));
        assert_eq!(table_checksum(&body), expected);
    }
}
