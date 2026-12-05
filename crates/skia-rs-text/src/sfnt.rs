//! The sfnt table directory, resolved exactly the way the font parser
//! resolves it.
//!
//! Every pre-flight budget and admission check in this crate reads raw
//! table bytes. If those bytes were looked up differently from the way
//! `ttf-parser` looks them up, a hostile font could show the checks one
//! table and the parser another (an unsorted directory defeats a binary
//! search by tag; a duplicate record makes "first match" and "last match"
//! disagree). This module is therefore the *only* place that maps a table
//! tag to bytes:
//!
//! - [`TableDirectory::table`] mirrors `ttf_parser::Face::parse`
//!   (`RawFace::parse` + `Face::collect_tables`, `ttf-parser` 0.24): a
//!   linear walk over the directory in file order in which the last record
//!   with a matching tag wins, and a record whose range lies outside the
//!   data resolves to "no table";
//! - [`TableDirectory::raw_tables`] hands those very slices to
//!   `ttf_parser::Face::from_raw_tables`, so the parser is not asked to
//!   resolve anything itself — the checks and the parser cannot disagree;
//! - [`TableDirectory::validate`] rejects directories no real font has
//!   (too many records, duplicate tags, tables overlapping the directory
//!   or running past the end of the data), so the mirror is never
//!   exercised on its edge cases after a typeface has been accepted.

/// Largest number of table records a font may declare.
///
/// The sfnt `numTables` field is 16 bits wide; the directory is walked
/// linearly by the parser. Real fonts stay far below this: the largest
/// directory among the 2434 faces of the corpus this limit was checked
/// against (see [`crate::admission`]) has 26 records.
pub const MAX_TABLE_RECORDS: usize = 256;

/// Size of one table record: tag, checksum, offset, length.
const RECORD_LEN: usize = 16;
/// Size of the sfnt header in front of the table records.
const SFNT_HEADER_LEN: usize = 12;

fn be_u16(data: &[u8], at: usize) -> Option<u16> {
    let b = data.get(at..at.checked_add(2)?)?;
    Some(u16::from_be_bytes([b[0], b[1]]))
}

fn be_u32(data: &[u8], at: usize) -> Option<u32> {
    let b = data.get(at..at.checked_add(4)?)?;
    Some(u32::from_be_bytes([b[0], b[1], b[2], b[3]]))
}

/// The table directory of one face of a font file.
///
/// See the [module documentation](self).
#[derive(Debug, Clone, Copy)]
pub struct TableDirectory<'a> {
    /// The whole font file (table offsets are relative to its start, also
    /// for a face of a collection).
    data: &'a [u8],
    /// The raw table records, [`RECORD_LEN`] bytes each.
    records: &'a [u8],
    /// Byte range of the face's sfnt header and table records.
    header: (usize, usize),
}

impl<'a> TableDirectory<'a> {
    /// Locate the table directory of face `index` of `data`.
    ///
    /// Mirrors `ttf_parser::RawFace::parse`: `None` for an unknown magic,
    /// a face index the file does not have, a collection whose offset
    /// table or face header does not fit the data, or a directory that is
    /// cut short. No table is looked at.
    #[must_use]
    pub fn parse(data: &'a [u8], index: u32) -> Option<Self> {
        const TRUE_TYPE: u32 = 0x0001_0000;
        const TRUE: u32 = 0x7472_7565;
        const OTTO: u32 = 0x4F54_544F;
        const TTCF: u32 = 0x7474_6366;

        let mut start = 0usize;
        match be_u32(data, 0)? {
            TTCF => {
                let count = be_u32(data, 8)?;
                let offsets_end =
                    12usize.checked_add(usize::try_from(count).ok()?.checked_mul(4)?)?;
                if offsets_end > data.len() || index >= count {
                    return None;
                }
                let at = 12usize.checked_add(usize::try_from(index).ok()?.checked_mul(4)?)?;
                start = usize::try_from(be_u32(data, at)?).ok()?;
                // The parser reaches the face by advancing from the end of
                // the offset table: a face offset in front of it is
                // malformed.
                if start < offsets_end {
                    return None;
                }
                match be_u32(data, start)? {
                    TRUE_TYPE | TRUE | OTTO => {}
                    _ => return None,
                }
            }
            TRUE_TYPE | TRUE | OTTO => {
                if index != 0 {
                    return None;
                }
            }
            _ => return None,
        }

        let count = usize::from(be_u16(data, start.checked_add(4)?)?);
        let records_start = start.checked_add(SFNT_HEADER_LEN)?;
        let records_end = records_start.checked_add(count * RECORD_LEN)?;
        let records = data.get(records_start..records_end)?;
        Some(Self {
            data,
            records,
            header: (start, records_end),
        })
    }

    /// Number of table records in the directory.
    #[must_use]
    pub const fn len(&self) -> usize {
        self.records.len() / RECORD_LEN
    }

    /// Whether the directory has no records.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.records.is_empty()
    }

    /// The records in file order: `(tag, offset, length)`.
    fn records(&self) -> impl Iterator<Item = ([u8; 4], u32, u32)> + 'a {
        self.records.as_chunks::<RECORD_LEN>().0.iter().map(|r| {
            (
                [r[0], r[1], r[2], r[3]],
                u32::from_be_bytes([r[8], r[9], r[10], r[11]]),
                u32::from_be_bytes([r[12], r[13], r[14], r[15]]),
            )
        })
    }

    /// The whole font file the directory was parsed from.
    #[must_use]
    pub const fn data(&self) -> &'a [u8] {
        self.data
    }

    /// The bytes of table `tag`, exactly as `ttf_parser::Face::parse`
    /// resolves it.
    ///
    /// Mirrors `Face::collect_tables`: the directory is walked in file
    /// order and every record with a matching tag overwrites the result,
    /// so the last one wins — also when its range is outside the data, in
    /// which case the table is absent. A record whose `offset + length`
    /// does not fit the address space is skipped.
    #[must_use]
    pub fn table(&self, tag: &[u8; 4]) -> Option<&'a [u8]> {
        let mut found = None;
        for (record_tag, offset, length) in self.records() {
            if &record_tag != tag {
                continue;
            }
            let (Ok(start), Ok(length)) = (usize::try_from(offset), usize::try_from(length)) else {
                continue;
            };
            let Some(end) = start.checked_add(length) else {
                continue;
            };
            found = self.data.get(start..end);
        }
        found
    }

    /// Whether the directory is one a real font could have.
    ///
    /// `false` when it has more than [`MAX_TABLE_RECORDS`] records, lists
    /// a tag twice, or holds a non-empty table that overlaps the
    /// directory itself or runs past the end of the data. Typefaces are
    /// only constructed from directories that pass, so a table tag names
    /// exactly one byte range for the lifetime of the typeface.
    #[must_use]
    pub fn validate(&self) -> bool {
        if self.len() > MAX_TABLE_RECORDS {
            return false;
        }
        let mut tags: Vec<[u8; 4]> = Vec::with_capacity(self.len());
        for (tag, offset, length) in self.records() {
            tags.push(tag);
            if length == 0 {
                continue;
            }
            let (Ok(start), Ok(length)) = (usize::try_from(offset), usize::try_from(length)) else {
                return false;
            };
            let Some(end) = start.checked_add(length) else {
                return false;
            };
            if end > self.data.len() || (start < self.header.1 && end > self.header.0) {
                return false;
            }
        }
        tags.sort_unstable();
        tags.windows(2).all(|pair| pair[0] != pair[1])
    }

    /// Every table `ttf-parser` knows, resolved through [`Self::table`],
    /// ready for `ttf_parser::Face::from_raw_tables`.
    ///
    /// Parsing these is equivalent to `ttf_parser::Face::parse` on the
    /// file (both end in the same `parse_tables` call) except that the
    /// parser's own directory lookup is never used and `STAT` is left out.
    #[must_use]
    pub fn raw_tables(&self) -> ttf_parser::RawFaceTables<'a> {
        ttf_parser::RawFaceTables {
            head: self.table(b"head").unwrap_or_default(),
            hhea: self.table(b"hhea").unwrap_or_default(),
            maxp: self.table(b"maxp").unwrap_or_default(),
            bdat: self.table(b"bdat"),
            bloc: self.table(b"bloc"),
            cbdt: self.table(b"CBDT"),
            cblc: self.table(b"CBLC"),
            cff: self.table(b"CFF "),
            cmap: self.table(b"cmap"),
            colr: self.table(b"COLR"),
            cpal: self.table(b"CPAL"),
            ebdt: self.table(b"EBDT"),
            eblc: self.table(b"EBLC"),
            glyf: self.table(b"glyf"),
            hmtx: self.table(b"hmtx"),
            kern: self.table(b"kern"),
            loca: self.table(b"loca"),
            name: self.table(b"name"),
            os2: self.table(b"OS/2"),
            post: self.table(b"post"),
            sbix: self.table(b"sbix"),
            svg: self.table(b"SVG "),
            vhea: self.table(b"vhea"),
            vmtx: self.table(b"vmtx"),
            vorg: self.table(b"VORG"),
            gdef: self.table(b"GDEF"),
            gpos: self.table(b"GPOS"),
            gsub: self.table(b"GSUB"),
            math: self.table(b"MATH"),
            ankr: self.table(b"ankr"),
            feat: self.table(b"feat"),
            kerx: self.table(b"kerx"),
            morx: self.table(b"morx"),
            trak: self.table(b"trak"),
            avar: self.table(b"avar"),
            cff2: self.table(b"CFF2"),
            fvar: self.table(b"fvar"),
            gvar: self.table(b"gvar"),
            hvar: self.table(b"HVAR"),
            mvar: self.table(b"MVAR"),
            vvar: self.table(b"VVAR"),
            // Not shown (ttf-parser 0.25 added it): nothing in this crate
            // reads `STAT`, and the admission checks do not cover it.
            stat: None,
        }
    }
}

/// The bytes of table `tag` of face `index` of `data`, exactly as
/// `ttf_parser::Face::parse` resolves it (see [`TableDirectory::table`]).
///
/// `None` when the data has no such face or table.
#[must_use]
pub fn resolve_table<'a>(data: &'a [u8], index: u32, tag: &[u8; 4]) -> Option<&'a [u8]> {
    TableDirectory::parse(data, index)?.table(tag)
}
