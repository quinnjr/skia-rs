//! Pre-flight work budget for `CFF` / `CFF2` charstrings.
//!
//! Type 2 charstrings call subroutines, and `ttf-parser`'s interpreter
//! (`tables/cff/cff1.rs`, `cff2.rs`) limits only the *nesting depth* of
//! those calls (10) — never the total number of operators executed. A
//! subroutine that calls the next level sixteen times, nested ten deep,
//! makes one glyph cost `16^10` interpreter steps from a few hundred bytes
//! of font. The outline builder cannot stop the interpreter (a bomb needs
//! no drawing operators at all), so the work has to be bounded *before*
//! the parser is asked for the outline.
//!
//! Subroutine indices are operands on a run-time stack and hint masks have
//! a run-time length, so a static call-graph walk cannot resolve them
//! soundly. Instead this module dry-runs every glyph's charstring through
//! a control-flow-only mirror of the parser's interpreter — the argument
//! stack, the stem count, `endchar`/`seac` state and the subroutine
//! indexes, but no geometry — with a hard step budget per glyph and per
//! font. A glyph whose dry run exhausts the budget is reported so callers
//! can refuse to expand it.
//!
//! The mirror only has to agree with the parser on error-free executions:
//! every parser error aborts the whole glyph, so wherever the parser
//! *might* stop this code may keep going (over-counting), and wherever
//! this code cannot know what the parser would do it reports the glyph as
//! over budget. It mirrors `ttf-parser` 0.24.

use std::collections::{HashMap, HashSet};

/// Largest number of charstring tokens a single glyph may execute.
///
/// Counts operands and operators across all nested subroutines, plus the
/// per-glyph lookups the parser repeats for every outline: `FDSelect`
/// range records scanned, Font / Private DICT bytes re-parsed (CID-keyed
/// fonts) and charset entries searched (`seac`). Real
/// glyphs use a few hundred; the most complex CJK and emoji outlines a
/// few thousand.
pub const MAX_CHARSTRING_STEPS: u32 = 1 << 18;

/// Largest number of charstring tokens the dry run spends on one font.
///
/// Once exhausted, every glyph not yet examined is reported over budget,
/// which bounds the analysis itself (about 0.2 s worst case) however many
/// near-limit glyphs a hostile font declares. Real fonts total a few
/// million tokens.
pub const MAX_FONT_CHARSTRING_STEPS: u64 = 1 << 26;

/// Largest number of DICT bytes the parser may scan while a `CFF ` /
/// `CFF2` table is *parsed* (before any glyph is outlined).
///
/// `cff1::Table::parse` scans the Top DICT and, for a name-keyed font,
/// the Private DICT it names; `cff2::Table::parse` scans the Top DICT and
/// then walks the `FDArray`, re-scanning the Private DICT of every Font
/// DICT until one names local subroutines. DICT ranges and INDEX items may
/// alias, so neither is bounded by the table size — a hostile `CFF2`
/// table makes the walk quadratic. [`cff_parse_dict_bytes`] measures the
/// scan before the parser runs; a table over this limit is rejected at
/// load. Largest value among the `CFF ` faces of the corpus this was
/// checked against (see [`crate::admission`]): 145 bytes. The corpus has
/// no `CFF2` font; a `CFF2` Font DICT array holds a few dozen entries of
/// some tens of bytes each.
pub const MAX_CFF_PARSE_DICT_BYTES: u64 = 1 << 16;

/// `ttf-parser`'s subroutine nesting limit (`STACK_LIMIT`).
const STACK_LIMIT: u8 = 10;
/// `ttf-parser`'s CFF1 argument stack size (`cff1::MAX_ARGUMENTS_STACK_LEN`).
const CFF1_MAX_STACK: usize = 48;
/// `ttf-parser`'s CFF2 argument stack size (`cff2::MAX_ARGUMENTS_STACK_LEN`).
const CFF2_MAX_STACK: usize = 513;
/// `ttf-parser`'s CFF1 DICT operand limit (`cff1::MAX_OPERANDS_LEN`).
const CFF1_MAX_OPERANDS: usize = 48;
/// `ttf-parser`'s CFF2 DICT operand limit (`cff2::MAX_OPERANDS_LEN`).
const CFF2_MAX_OPERANDS: usize = 513;
/// `ttf-parser`'s blend region limit (`SCALARS_MAX`).
const MAX_BLEND_REGIONS: usize = 64;

// =============================================================================
// Byte reader mirroring `ttf_parser::parser::Stream`
// =============================================================================

#[derive(Clone, Copy)]
struct Reader<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    const fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }

    /// `Stream::new_at`: an offset equal to the length is allowed.
    fn new_at(data: &'a [u8], pos: usize) -> Option<Self> {
        (pos <= data.len()).then_some(Self { data, pos })
    }

    const fn at_end(&self) -> bool {
        self.pos >= self.data.len()
    }

    /// `Stream::advance`: unchecked; a position past the end just makes
    /// every later read fail.
    const fn advance(&mut self, len: usize) {
        self.pos = self.pos.saturating_add(len);
    }

    fn bytes(&mut self, len: usize) -> Option<&'a [u8]> {
        let end = self.pos.checked_add(len)?;
        let out = self.data.get(self.pos..end)?;
        self.pos = end;
        Some(out)
    }

    fn tail(&self) -> Option<&'a [u8]> {
        self.data.get(self.pos..)
    }

    fn u8(&mut self) -> Option<u8> {
        self.bytes(1).map(|b| b[0])
    }

    fn u16(&mut self) -> Option<u16> {
        self.bytes(2).map(|b| u16::from_be_bytes([b[0], b[1]]))
    }

    fn u32(&mut self) -> Option<u32> {
        self.bytes(4)
            .map(|b| u32::from_be_bytes([b[0], b[1], b[2], b[3]]))
    }
}

fn to_usize(v: u32) -> usize {
    usize::try_from(v).unwrap_or(usize::MAX)
}

// =============================================================================
// INDEX
// =============================================================================

/// A CFF INDEX (`tables/cff/index.rs`).
#[derive(Clone, Copy)]
struct Index<'a> {
    data: &'a [u8],
    offsets: &'a [u8],
    offset_size: usize,
}

impl Default for Index<'_> {
    fn default() -> Self {
        Self {
            data: &[],
            offsets: &[],
            offset_size: 1,
        }
    }
}

impl<'a> Index<'a> {
    /// `parse_index::<u16>` (`wide == false`) or `::<u32>`.
    fn parse(r: &mut Reader<'a>, wide: bool) -> Option<Self> {
        let count = if wide { r.u32()? } else { u32::from(r.u16()?) };
        if count == 0 || count == u32::MAX {
            return Some(Self::default());
        }
        let offset_size = usize::from(r.u8()?);
        if !(1..=4).contains(&offset_size) {
            return None;
        }
        // The parser multiplies in `u32`: an overflow there is a parse
        // failure, not a larger INDEX.
        let offsets_len = to_usize((count + 1).checked_mul(u32::try_from(offset_size).ok()?)?);
        let mut index = Self {
            data: &[],
            offsets: r.bytes(offsets_len)?,
            offset_size,
        };
        let entries = index.offset_count();
        let last = if entries == 0 {
            None
        } else {
            index.offset(entries - 1)
        };
        match last {
            Some(last) => {
                index.data = r.bytes(to_usize(last))?;
                Some(index)
            }
            None => Some(Self::default()),
        }
    }

    /// `skip_index::<u16>`.
    fn skip(r: &mut Reader<'a>) -> Option<()> {
        let count = u32::from(r.u16()?);
        if count == 0 {
            return Some(());
        }
        let offset_size = usize::from(r.u8()?);
        if !(1..=4).contains(&offset_size) {
            return None;
        }
        let offsets_len = to_usize((count + 1).checked_mul(u32::try_from(offset_size).ok()?)?);
        let probe = Self {
            data: &[],
            offsets: r.bytes(offsets_len)?,
            offset_size,
        };
        let entries = probe.offset_count();
        if entries > 0
            && let Some(last) = probe.offset(entries - 1)
        {
            r.advance(to_usize(last));
        }
        Some(())
    }

    /// `VarOffsets::len`.
    fn offset_count(&self) -> u32 {
        u32::try_from(self.offsets.len() / self.offset_size).unwrap_or(u32::MAX)
    }

    /// `VarOffsets::get`: the stored offset minus one.
    fn offset(&self, index: u32) -> Option<u32> {
        if index >= self.offset_count() {
            return None;
        }
        let start = to_usize(index).checked_mul(self.offset_size)?;
        let b = self.offsets.get(start..start + self.offset_size)?;
        let mut n = 0u32;
        for &byte in b {
            n = (n << 8) | u32::from(byte);
        }
        n.checked_sub(1)
    }

    /// `Index::len`.
    fn len(&self) -> u32 {
        self.offset_count().saturating_sub(1)
    }

    /// `Index::get`.
    fn get(&self, index: u32) -> Option<&'a [u8]> {
        let next = index.checked_add(1)?;
        let start = to_usize(self.offset(index)?);
        let end = to_usize(self.offset(next)?);
        self.data.get(start..end)
    }
}

// =============================================================================
// DICT
// =============================================================================

/// `dict::is_dict_one_byte_op`.
const fn is_dict_operator(b: u8) -> bool {
    matches!(b, 0..=27 | 31 | 255)
}

/// `dict::skip_number`.
fn skip_dict_number(b0: u8, r: &mut Reader<'_>) -> Option<()> {
    match b0 {
        28 => r.advance(2),
        29 => r.advance(4),
        30 => {
            while !r.at_end() {
                let b = r.u8()?;
                if b >> 4 == 0xF || b & 0xF == 0xF {
                    break;
                }
            }
        }
        32..=246 => {}
        247..=254 => r.advance(1),
        _ => return None,
    }
    Some(())
}

/// `dict::parse_float`.
fn parse_dict_float(r: &mut Reader<'_>) -> Option<f64> {
    let mut text = String::new();
    'digits: loop {
        let b = r.u8()?;
        for nibble in [b >> 4, b & 0xF] {
            if nibble == 0xF {
                break 'digits;
            }
            // 64 is the parser's float buffer size.
            if text.len() == 64 {
                return None;
            }
            match nibble {
                0..=9 => text.push(char::from(b'0' + nibble)),
                10 => text.push('.'),
                11 => text.push('E'),
                12 => {
                    if text.len() + 1 == 64 {
                        return None;
                    }
                    text.push_str("E-");
                }
                14 => text.push('-'),
                _ => return None,
            }
        }
    }
    text.parse().ok()
}

/// `dict::parse_number`.
fn parse_dict_number(b0: u8, r: &mut Reader<'_>) -> Option<f64> {
    match b0 {
        28 => {
            let b = r.bytes(2)?;
            Some(f64::from(i16::from_be_bytes([b[0], b[1]])))
        }
        29 => {
            let b = r.bytes(4)?;
            Some(f64::from(i32::from_be_bytes([b[0], b[1], b[2], b[3]])))
        }
        30 => parse_dict_float(r),
        32..=246 => Some(f64::from(i32::from(b0) - 139)),
        247..=250 => {
            let b1 = i32::from(r.u8()?);
            Some(f64::from((i32::from(b0) - 247) * 256 + b1 + 108))
        }
        251..=254 => {
            let b1 = i32::from(r.u8()?);
            Some(f64::from(-(i32::from(b0) - 251) * 256 - b1 - 108))
        }
        _ => None,
    }
}

/// `dict::DictionaryParser`.
struct Dict<'a> {
    data: &'a [u8],
    offset: usize,
    operands_offset: usize,
    /// Size of the parser's operand buffer (per table flavor).
    max_operands: usize,
}

impl<'a> Dict<'a> {
    const fn new(data: &'a [u8], max_operands: usize) -> Self {
        Self {
            data,
            offset: 0,
            operands_offset: 0,
            max_operands,
        }
    }

    /// `parse_next`: the next operator (two-byte operators are `1200 + b`).
    fn next_operator(&mut self) -> Option<u16> {
        let mut r = Reader::new_at(self.data, self.offset)?;
        self.operands_offset = self.offset;
        while !r.at_end() {
            let b = r.u8()?;
            if is_dict_operator(b) {
                let operator = if b == 12 {
                    1200 + u16::from(r.u8()?)
                } else {
                    u16::from(b)
                };
                self.offset = r.pos;
                return Some(operator);
            }
            skip_dict_number(b, &mut r)?;
        }
        None
    }

    /// `parse_operands` + `operands`: the current operator's operands.
    fn operands(&self) -> Option<Vec<f64>> {
        let mut r = Reader::new_at(self.data, self.operands_offset)?;
        let mut out = Vec::new();
        while !r.at_end() {
            let b = r.u8()?;
            if is_dict_operator(b) {
                break;
            }
            out.push(parse_dict_number(b, &mut r)?);
            if out.len() >= self.max_operands {
                break;
            }
        }
        Some(out)
    }

    /// `parse_offset`.
    fn offset_operand(&self) -> Option<usize> {
        let operands = self.operands()?;
        if operands.len() == 1 {
            f64_to_offset(operands[0])
        } else {
            None
        }
    }

    /// `parse_range`: `(start, end)` from `length offset`.
    fn range_operand(&self) -> Option<(usize, usize)> {
        let operands = self.operands()?;
        if operands.len() == 2 {
            let len = f64_to_offset(operands[0])?;
            let start = f64_to_offset(operands[1])?;
            Some((start, start.checked_add(len)?))
        } else {
            None
        }
    }
}

/// `usize::try_from(v as i32).ok()`.
fn f64_to_offset(v: f64) -> Option<usize> {
    #[allow(
        clippy::cast_possible_truncation,
        reason = "mirrors the parser's saturating `f64 as i32` conversion"
    )]
    let n = v as i32;
    usize::try_from(n).ok()
}

/// Parse the INDEX of local subroutines starting at absolute offset
/// `start` (a Private DICT's start plus its `Subrs` operand).
fn local_subrs_at(data: &[u8], start: usize, wide: bool) -> Option<Index<'_>> {
    Index::parse(&mut Reader::new(data.get(start..)?), wide)
}

// =============================================================================
// Charset (only needed to resolve `seac` components)
// =============================================================================

#[derive(Clone, Copy)]
enum Charset<'a> {
    IsoAdobe,
    /// Expert / `ExpertSubset`: `seac` never resolves.
    Expert,
    Format0(&'a [u8]),
    Format1(&'a [u8]),
    Format2(&'a [u8]),
}

/// `encoding::STANDARD_ENCODING`: character code -> standard string id.
#[rustfmt::skip]
const STANDARD_ENCODING: [u8; 256] = [
      0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,
      0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,
      1,   2,   3,   4,   5,   6,   7,   8,   9,  10,  11,  12,  13,  14,  15,  16,
     17,  18,  19,  20,  21,  22,  23,  24,  25,  26,  27,  28,  29,  30,  31,  32,
     33,  34,  35,  36,  37,  38,  39,  40,  41,  42,  43,  44,  45,  46,  47,  48,
     49,  50,  51,  52,  53,  54,  55,  56,  57,  58,  59,  60,  61,  62,  63,  64,
     65,  66,  67,  68,  69,  70,  71,  72,  73,  74,  75,  76,  77,  78,  79,  80,
     81,  82,  83,  84,  85,  86,  87,  88,  89,  90,  91,  92,  93,  94,  95,   0,
      0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,
      0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,
      0,  96,  97,  98,  99, 100, 101, 102, 103, 104, 105, 106, 107, 108, 109, 110,
      0, 111, 112, 113, 114,   0, 115, 116, 117, 118, 119, 120, 121, 122,   0, 123,
      0, 124, 125, 126, 127, 128, 129, 130, 131,   0, 132, 133,   0, 134, 135, 136,
    137,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,   0,
      0, 138,   0, 139,   0,   0,   0,   0, 140, 141, 142, 143,   0,   0,   0,   0,
      0, 144,   0,   0,   0, 145,   0,   0, 146, 147, 148, 149,   0,   0,   0,   0,
];

impl<'a> Charset<'a> {
    /// `charset::parse_charset`.
    fn parse(num_glyphs: u16, r: &mut Reader<'a>) -> Option<Self> {
        let entries = num_glyphs.checked_sub(1)?;
        match r.u8()? {
            0 => Some(Self::Format0(r.bytes(usize::from(entries) * 2)?)),
            format @ (1 | 2) => {
                let wide = format == 2;
                let mut probe = *r;
                let mut count = 0usize;
                let mut left_total = entries;
                while left_total > 0 {
                    probe.advance(2);
                    let covered = if wide {
                        probe.u16()?.checked_add(1)?
                    } else {
                        u16::from(probe.u8()?) + 1
                    };
                    left_total = left_total.checked_sub(covered)?;
                    count += 1;
                }
                // `read_array16` takes a u16 count.
                let count = usize::from(u16::try_from(count).ok()?);
                if wide {
                    Some(Self::Format2(r.bytes(count * 4)?))
                } else {
                    Some(Self::Format1(r.bytes(count * 3)?))
                }
            }
            _ => None,
        }
    }

    /// Number of table entries, used to charge a lookup to the budget.
    fn lookup_cost(&self) -> u32 {
        let entries = match self {
            Self::IsoAdobe | Self::Expert => 0,
            Self::Format0(d) => d.len() / 2,
            Self::Format1(d) => d.len() / 3,
            Self::Format2(d) => d.len() / 4,
        };
        u32::try_from(entries).unwrap_or(u32::MAX)
    }

    /// `Charset::sid_to_gid`, with the release-mode wrapping arithmetic
    /// of the original.
    fn sid_to_gid(&self, sid: u16) -> Option<u16> {
        if sid == 0 {
            return Some(0);
        }
        match *self {
            Self::IsoAdobe | Self::Expert => None,
            Self::Format0(d) => {
                let position = d
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .position(|c| u16::from_be_bytes([c[0], c[1]]) == sid)?;
                // `n as u16 + 1` in the original.
                Some((u16::try_from(position).unwrap_or(u16::MAX)).wrapping_add(1))
            }
            Self::Format1(d) => Self::range_lookup(
                d.as_chunks::<3>()
                    .0
                    .iter()
                    .map(|c| (u16::from_be_bytes([c[0], c[1]]), u16::from(c[2]))),
                sid,
            ),
            Self::Format2(d) => Self::range_lookup(
                d.as_chunks::<4>().0.iter().map(|c| {
                    (
                        u16::from_be_bytes([c[0], c[1]]),
                        u16::from_be_bytes([c[2], c[3]]),
                    )
                }),
                sid,
            ),
        }
    }

    /// Find `sid` in `(first, left)` ranges; glyph ids count from 1.
    fn range_lookup(ranges: impl Iterator<Item = (u16, u16)>, sid: u16) -> Option<u16> {
        let mut glyph = 1u16;
        for (first, left) in ranges {
            let last = u32::from(first) + u32::from(left);
            if first <= sid && u32::from(sid) <= last {
                return Some(glyph.wrapping_add(sid - first));
            }
            glyph = glyph.wrapping_add(left.wrapping_add(1));
        }
        None
    }

    /// `cff1::seac_code_to_glyph_id`.
    fn seac_glyph(&self, code: f32) -> Option<u16> {
        let code = u8::try_from(f32_to_i32(code)?).ok()?;
        let sid = u16::from(STANDARD_ENCODING[usize::from(code)]);
        match self {
            Self::IsoAdobe => (code <= 228).then_some(sid),
            Self::Expert => None,
            _ => self.sid_to_gid(sid),
        }
    }
}

// =============================================================================
// Font-level metadata
// =============================================================================

/// `cff1::FDSelect`.
#[derive(Clone, Copy)]
enum FdSelect<'a> {
    Format0(&'a [u8]),
    Format3(&'a [u8]),
}

impl FdSelect<'_> {
    /// `FDSelect::font_dict_index`, plus the number of range records the
    /// lookup read (the parser scans format 3 linearly for every glyph).
    fn font_dict_index(&self, glyph: u16) -> (Option<u8>, u32) {
        match *self {
            Self::Format0(d) => (d.get(usize::from(glyph)).copied(), 1),
            Self::Format3(d) => {
                let mut scanned = 1u32;
                let found = Self::scan_format3(d, glyph, &mut scanned);
                (found, scanned)
            }
        }
    }

    fn scan_format3(d: &[u8], glyph: u16, scanned: &mut u32) -> Option<u8> {
        let mut r = Reader::new(d);
        let ranges = r.u16()?;
        if ranges == 0 {
            return None;
        }
        let ranges = ranges.checked_add(1)?;
        let mut prev_first = r.u16()?;
        let mut prev_index = r.u8()?;
        for _ in 1..ranges {
            *scanned += 1;
            let first = r.u16()?;
            if (prev_first..first).contains(&glyph) {
                return Some(prev_index);
            }
            prev_index = r.u8()?;
            prev_first = first;
        }
        None
    }
}

/// Where a CFF1 glyph's local subroutines come from.
enum LocalSubrs<'a> {
    /// Name-keyed font: one INDEX for every glyph (possibly empty).
    Shared(Index<'a>),
    /// CID-keyed font: resolved per glyph through `FDSelect`.
    PerFontDict {
        fd_array: Index<'a>,
        fd_select: FdSelect<'a>,
    },
}

struct Cff1<'a> {
    data: &'a [u8],
    global_subrs: Index<'a>,
    char_strings: Index<'a>,
    charset: Charset<'a>,
    local_subrs: LocalSubrs<'a>,
}

impl<'a> Cff1<'a> {
    /// `cff1::Table::parse`, keeping only what the interpreter needs.
    fn parse(data: &'a [u8]) -> Option<Self> {
        let mut r = Reader::new(data);
        let major = r.u8()?;
        r.advance(1);
        let header_size = r.u8()?;
        r.advance(1);
        if major != 1 {
            return None;
        }
        if header_size > 4 {
            r.advance(usize::from(header_size) - 4);
        }
        Index::skip(&mut r)?; // Name INDEX

        // Top DICT INDEX: only the first dictionary is used.
        let top = Index::parse(&mut r, false)?.get(0)?;
        let mut charset_offset = None;
        let mut char_strings_offset = 0usize;
        let mut private_range = None;
        let mut has_ros = false;
        let mut fd_array_offset = None;
        let mut fd_select_offset = None;
        let mut dict = Dict::new(top, CFF1_MAX_OPERANDS);
        while let Some(operator) = dict.next_operator() {
            match operator {
                15 => charset_offset = dict.offset_operand(),
                17 => char_strings_offset = dict.offset_operand()?,
                18 => private_range = dict.range_operand(),
                1230 => has_ros = true,
                1236 => fd_array_offset = dict.offset_operand(),
                1237 => fd_select_offset = dict.offset_operand(),
                _ => {}
            }
        }
        if char_strings_offset == 0 {
            return None;
        }

        Index::parse(&mut r, false)?; // String INDEX
        let global_subrs = Index::parse(&mut r, false)?;
        let char_strings = Index::parse(&mut Reader::new_at(data, char_strings_offset)?, false)?;
        let num_glyphs = u16::try_from(char_strings.len()).ok().filter(|&n| n != 0)?;

        let charset = match charset_offset {
            Some(0) | None => Charset::IsoAdobe,
            Some(1 | 2) => Charset::Expert,
            Some(offset) => Charset::parse(num_glyphs, &mut Reader::new_at(data, offset)?)?,
        };

        let local_subrs = if has_ros {
            let (Some(charset_offset), Some(fd_array), Some(fd_select)) =
                (charset_offset, fd_array_offset, fd_select_offset)
            else {
                return None;
            };
            if charset_offset <= 2 {
                return None;
            }
            let fd_array = Index::parse(&mut Reader::new_at(data, fd_array)?, false)?;
            let mut r = Reader::new_at(data, fd_select)?;
            let fd_select = match r.u8()? {
                0 => FdSelect::Format0(r.bytes(usize::from(num_glyphs))?),
                3 => FdSelect::Format3(r.tail()?),
                _ => return None,
            };
            LocalSubrs::PerFontDict {
                fd_array,
                fd_select,
            }
        } else {
            LocalSubrs::Shared(Self::shared_local_subrs(data, private_range)?)
        };

        Some(Self {
            data,
            global_subrs,
            char_strings,
            charset,
            local_subrs,
        })
    }

    /// The local-subroutine part of `cff1::parse_sid_metadata`.
    fn shared_local_subrs(
        data: &'a [u8],
        private_range: Option<(usize, usize)>,
    ) -> Option<Index<'a>> {
        let Some((start, end)) = private_range else {
            return Some(Index::default());
        };
        let private = data.get(start..end)?;
        let Some(subrs_offset) = Self::private_subrs_offset(private) else {
            return Some(Index::default());
        };
        start.checked_add(subrs_offset).map_or_else(
            || Some(Index::default()),
            |begin| local_subrs_at(data, begin, false),
        )
    }

    /// `cff1::parse_private_dict`: the *last* `Subrs` operator wins.
    fn private_subrs_offset(private: &[u8]) -> Option<usize> {
        let mut offset = None;
        let mut dict = Dict::new(private, CFF1_MAX_OPERANDS);
        while let Some(operator) = dict.next_operator() {
            if operator == 19 {
                offset = dict.offset_operand();
            }
        }
        offset
    }

    /// `cff1::parse_cid_local_subrs` for Font DICT `fd`, plus the number
    /// of DICT bytes the parser scans to get there — it repeats this for
    /// every glyph that calls a local subroutine.
    fn font_dict_local_subrs(&self, fd_array: &Index<'a>, fd: u8) -> (Option<Index<'a>>, u32) {
        let mut work = 1u32;
        let subrs = self.font_dict_local_subrs_impl(fd_array, fd, &mut work);
        (subrs, work)
    }

    fn font_dict_local_subrs_impl(
        &self,
        fd_array: &Index<'a>,
        fd: u8,
        work: &mut u32,
    ) -> Option<Index<'a>> {
        let font_dict = fd_array.get(u32::from(fd))?;
        *work = work.saturating_add(u32::try_from(font_dict.len()).unwrap_or(u32::MAX));
        // `cff1::parse_font_dict`: the first Private operator decides.
        let mut dict = Dict::new(font_dict, CFF1_MAX_OPERANDS);
        let (start, end) = loop {
            if dict.next_operator()? == 18 {
                break dict.range_operand()?;
            }
        };
        let private = self.data.get(start..end)?;
        *work = work.saturating_add(u32::try_from(private.len()).unwrap_or(u32::MAX));
        let subrs_offset = Self::private_subrs_offset(private)?;
        let begin = start.checked_add(subrs_offset)?;
        Index::parse(&mut Reader::new(self.data.get(begin..)?), false)
    }
}

struct Cff2<'a> {
    global_subrs: Index<'a>,
    local_subrs: Index<'a>,
    char_strings: Index<'a>,
    /// The `ItemVariationStore` bytes and its data offsets, if present.
    variation_store: Option<(&'a [u8], &'a [u8])>,
}

impl<'a> Cff2<'a> {
    /// `cff2::Table::parse`, keeping only what the interpreter needs.
    fn parse(data: &'a [u8]) -> Option<Self> {
        Self::parse_limited(data, MAX_FONT_CHARSTRING_STEPS, &mut 0)
    }

    /// [`Self::parse`] giving up once more than `limit` DICT bytes have
    /// been scanned; `scanned` receives the number of DICT bytes the
    /// real parser scans (more than `limit` when the walk was cut short).
    fn parse_limited(data: &'a [u8], limit: u64, scanned: &mut u64) -> Option<Self> {
        let mut r = Reader::new(data);
        let major = r.u8()?;
        r.advance(1);
        let header_size = r.u8()?;
        let top_dict_length = r.u16()?;
        if major != 2 {
            return None;
        }
        if header_size > 5 {
            r.advance(usize::from(header_size) - 5);
        }
        let top = r.bytes(usize::from(top_dict_length))?;
        *scanned = top.len() as u64;

        let mut char_strings_offset = 0usize;
        let mut fd_array_offset = None;
        let mut vstore_offset = None;
        let mut dict = Dict::new(top, CFF2_MAX_OPERANDS);
        while let Some(operator) = dict.next_operator() {
            match operator {
                17 => char_strings_offset = dict.offset_operand()?,
                1236 => fd_array_offset = dict.offset_operand(),
                24 => vstore_offset = dict.offset_operand(),
                _ => {}
            }
        }
        if char_strings_offset == 0 {
            return None;
        }

        let global_subrs = Index::parse(&mut r, true)?;
        let char_strings = Index::parse(&mut Reader::new_at(data, char_strings_offset)?, true)?;

        let variation_store = match vstore_offset {
            Some(offset) => {
                let mut r = Reader::new_at(data, offset)?;
                r.advance(2); // length
                let store = r.tail()?;
                if r.u16()? != 1 {
                    return None;
                }
                r.advance(4); // region list offset
                let count = r.u16()?;
                Some((store, r.bytes(usize::from(count) * 4)?))
            }
            None => None,
        };

        let mut local_subrs = Index::default();
        if let Some(offset) = fd_array_offset {
            let fd_array = Index::parse(&mut Reader::new_at(data, offset)?, true)?;
            // INDEX items may alias each other, so the DICT bytes scanned
            // here are not bounded by the table size. Give up (the caller
            // then refuses every glyph) rather than scan without limit.
            let mut work = *scanned;
            for i in 0..fd_array.len() {
                // The parser's iterator stops at the first unreadable item.
                let Some(font_dict) = fd_array.get(i) else {
                    break;
                };
                work = work.saturating_add(1 + font_dict.len() as u64);
                *scanned = work;
                if work > limit {
                    return None;
                }
                let Some((start, end)) = Self::font_dict_private_range(font_dict) else {
                    continue;
                };
                let private = data.get(start..end)?;
                work = work.saturating_add(private.len() as u64);
                *scanned = work;
                if work > limit {
                    return None;
                }
                let Some(subrs_offset) = Self::private_subrs_offset(private) else {
                    continue;
                };
                let Some(begin) = start.checked_add(subrs_offset) else {
                    continue;
                };
                local_subrs = local_subrs_at(data, begin, true)?;
                break;
            }
        }

        Some(Self {
            global_subrs,
            local_subrs,
            char_strings,
            variation_store,
        })
    }

    /// `cff2::parse_font_dict`: the first Private operator decides.
    fn font_dict_private_range(font_dict: &[u8]) -> Option<(usize, usize)> {
        let mut dict = Dict::new(font_dict, CFF2_MAX_OPERANDS);
        while let Some(operator) = dict.next_operator() {
            if operator == 18 {
                return dict.range_operand();
            }
        }
        None
    }

    /// `cff2::parse_private_dict`: the first `Subrs` operator decides.
    fn private_subrs_offset(private: &[u8]) -> Option<usize> {
        let mut dict = Dict::new(private, CFF2_MAX_OPERANDS);
        while let Some(operator) = dict.next_operator() {
            if operator == 19 {
                return dict.offset_operand();
            }
        }
        None
    }

    /// Number of variation regions of `ItemVariationData[index]` — the
    /// `k` of the `blend` operator (`ItemVariationStore::region_indices`).
    fn region_count(&self, index: u16) -> Option<usize> {
        let (store, offsets) = self.variation_store?;
        let at = usize::from(index) * 4;
        let b = offsets.get(at..at + 4)?;
        let offset = to_usize(u32::from_be_bytes([b[0], b[1], b[2], b[3]]));
        let mut r = Reader::new_at(store, offset)?;
        r.advance(4); // item count, word delta count
        let count = usize::from(r.u16()?);
        r.bytes(count * 2)?;
        Some(count)
    }
}

// =============================================================================
// Charstring dry run
// =============================================================================

/// `parser::TryNumFrom<f32> for i32`.
fn f32_to_i32(v: f32) -> Option<i32> {
    const MIN: f32 = -2_147_483_648.0;
    const MAX_PLUS_ONE: f32 = 2_147_483_648.0;
    #[allow(
        clippy::cast_possible_truncation,
        reason = "range-checked; mirrors the parser's truncating conversion"
    )]
    (MIN..MAX_PLUS_ONE).contains(&v).then_some(v as i32)
}

/// `cff::calc_subroutine_bias`.
const fn subroutine_bias(len: u32) -> i32 {
    if len < 1240 {
        107
    } else if len < 33900 {
        1131
    } else {
        32768
    }
}

/// `cff::conv_subroutine_index`.
fn subroutine_index(operand: f32, len: u32) -> Option<u32> {
    let index = f32_to_i32(operand)?.checked_add(subroutine_bias(len))?;
    u32::try_from(index).ok()
}

/// Why a dry run stopped early.
enum Stop {
    /// The parser reports an error here and abandons the glyph: the work
    /// is over and the glyph simply has no outline.
    ParserError,
    /// The step budget ran out, or the parser's behaviour from here on
    /// cannot be predicted: treat the glyph as unbounded.
    OverBudget,
}

/// Which interpreter is being mirrored.
enum Flavor<'f, 'a> {
    Cff1 {
        font: &'f Cff1<'a>,
        /// Local subroutines of the glyph being run (`None`: not resolved
        /// yet for a CID font, or the font has none for this glyph).
        local_subrs: Option<Index<'a>>,
        resolved: bool,
        glyph: u16,
        width_seen: bool,
        has_endchar: bool,
        has_seac: bool,
    },
    Cff2 {
        font: &'f Cff2<'a>,
        regions: usize,
        had_vsindex: bool,
        had_blend: bool,
    },
}

/// Control-flow-only mirror of `_parse_char_string`.
struct DryRun<'f, 'a> {
    flavor: Flavor<'f, 'a>,
    /// Argument stack values; `None` is a value this mirror cannot know
    /// (the result of a `blend`).
    stack: Vec<Option<f32>>,
    /// The parser's argument stack size for this flavor.
    max_stack: usize,
    stems: u32,
    steps: u32,
    /// Per-FD local subroutine cache for CID fonts, with the parser's
    /// per-glyph cost of resolving that Font DICT.
    fd_cache: &'f mut FdCache<'a>,
}

/// Font DICT index -> its local subroutines and the DICT bytes the parser
/// scans to find them.
type FdCache<'a> = HashMap<u8, (Option<Index<'a>>, u32)>;

impl<'a> DryRun<'_, 'a> {
    const fn step(&mut self, cost: u32) -> Result<(), Stop> {
        self.steps = self.steps.saturating_add(cost);
        if self.steps > MAX_CHARSTRING_STEPS {
            Err(Stop::OverBudget)
        } else {
            Ok(())
        }
    }

    fn push(&mut self, value: f32) -> Result<(), Stop> {
        if self.stack.len() == self.max_stack {
            return Err(Stop::ParserError);
        }
        self.stack.push(Some(value));
        Ok(())
    }

    /// Pop a value that steers control flow. An empty stack is a parser
    /// error (or, for `blend`, a parser panic — refuse the glyph); an
    /// unknowable value makes the rest of the run unpredictable.
    fn pop_known(&mut self) -> Result<f32, Stop> {
        self.stack
            .pop()
            .ok_or(Stop::OverBudget)?
            .ok_or(Stop::OverBudget)
    }

    const fn global_subrs(&self) -> Index<'a> {
        match &self.flavor {
            Flavor::Cff1 { font, .. } => font.global_subrs,
            Flavor::Cff2 { font, .. } => font.global_subrs,
        }
    }

    /// The local subroutine INDEX in effect, resolving a CID font's
    /// per-glyph Font DICT on first use exactly as the parser does. The
    /// parser's `FDSelect` scan and DICT parsing are charged to the glyph.
    fn local_subrs(&mut self) -> Result<Option<Index<'a>>, Stop> {
        let (font, glyph) = match &self.flavor {
            Flavor::Cff2 { font, .. } => return Ok(Some(font.local_subrs)),
            Flavor::Cff1 {
                resolved: true,
                local_subrs,
                ..
            } => return Ok(*local_subrs),
            Flavor::Cff1 { font, glyph, .. } => (*font, *glyph),
        };
        let (subrs, work) = match &font.local_subrs {
            LocalSubrs::Shared(index) => (Some(*index), 0),
            LocalSubrs::PerFontDict {
                fd_array,
                fd_select,
            } => {
                let (fd, scanned) = fd_select.font_dict_index(glyph);
                fd.map_or((None, scanned), |fd| {
                    let (subrs, dict_work) = *self
                        .fd_cache
                        .entry(fd)
                        .or_insert_with(|| font.font_dict_local_subrs(fd_array, fd));
                    (subrs, scanned.saturating_add(dict_work))
                })
            }
        };
        if let Flavor::Cff1 {
            resolved,
            local_subrs,
            ..
        } = &mut self.flavor
        {
            *resolved = true;
            *local_subrs = subrs;
        }
        self.step(work)?;
        Ok(subrs)
    }

    /// Note that an odd operand count carried the glyph width (CFF1).
    const fn note_width(&mut self, present: bool) {
        if let Flavor::Cff1 { width_seen, .. } = &mut self.flavor
            && present
        {
            *width_seen = true;
        }
    }

    /// `callsubr` / `callgsubr`. Returns `true` when the caller must stop
    /// reading its own charstring (CFF1 `endchar` inside the subroutine).
    fn call(&mut self, local: bool, depth: u8, at_end: bool) -> Result<bool, Stop> {
        if self.stack.is_empty() || depth == STACK_LIMIT {
            return Err(Stop::ParserError);
        }
        let subrs = if local {
            self.local_subrs()?.ok_or(Stop::ParserError)?
        } else {
            self.global_subrs()
        };
        let operand = self.pop_known()?;
        let index = subroutine_index(operand, subrs.len()).ok_or(Stop::ParserError)?;
        let body = subrs.get(index).ok_or(Stop::ParserError)?;
        self.run(body, depth + 1)?;

        if let Flavor::Cff1 {
            has_endchar: true,
            has_seac: false,
            ..
        } = self.flavor
        {
            if !at_end {
                return Err(Stop::ParserError);
            }
            return Ok(true);
        }
        Ok(false)
    }

    /// CFF1 `endchar`, including the deprecated `seac` form.
    fn endchar(&mut self, depth: u8, at_end: bool) -> Result<(), Stop> {
        let Flavor::Cff1 {
            font, width_seen, ..
        } = &self.flavor
        else {
            return Err(Stop::ParserError);
        };
        let (font, width_seen) = (*font, *width_seen);
        let len = self.stack.len();

        if len == 4 || (!width_seen && len == 5) {
            self.step(font.charset.lookup_cost().saturating_mul(2))?;
            let accent = self.pop_known()?;
            let base = self.pop_known()?;
            let accent = font.charset.seac_glyph(accent).ok_or(Stop::ParserError)?;
            let base = font.charset.seac_glyph(base).ok_or(Stop::ParserError)?;
            self.stack.truncate(self.stack.len().saturating_sub(2)); // dy, dx
            // A fifth operand is the width.
            let width_here = !width_seen && self.stack.pop().is_some();
            if let Flavor::Cff1 {
                width_seen,
                has_seac,
                ..
            } = &mut self.flavor
            {
                *width_seen |= width_here;
                *has_seac = true;
            }
            if depth == STACK_LIMIT {
                return Err(Stop::ParserError);
            }
            for glyph in [base, accent] {
                let body = font
                    .char_strings
                    .get(u32::from(glyph))
                    .ok_or(Stop::ParserError)?;
                self.run(body, depth + 1)?;
            }
        } else if len == 1 && !width_seen {
            self.stack.pop();
            self.note_width(true);
        }

        if !at_end {
            return Err(Stop::ParserError);
        }
        if let Flavor::Cff1 { has_endchar, .. } = &mut self.flavor {
            *has_endchar = true;
        }
        Ok(())
    }

    /// CFF2 `vsindex`.
    fn vsindex(&mut self) -> Result<(), Stop> {
        let Flavor::Cff2 {
            font,
            had_vsindex,
            had_blend,
            ..
        } = &self.flavor
        else {
            return Err(Stop::ParserError);
        };
        if *had_blend || *had_vsindex || self.stack.len() != 1 {
            return Err(Stop::ParserError);
        }
        let font = *font;
        let operand = self.pop_known()?;
        let index = f32_to_i32(operand)
            .and_then(|v| u16::try_from(v).ok())
            .ok_or(Stop::ParserError)?;
        let count = font
            .region_count(index)
            .filter(|&n| n <= MAX_BLEND_REGIONS)
            .ok_or(Stop::ParserError)?;
        if let Flavor::Cff2 {
            regions,
            had_vsindex,
            ..
        } = &mut self.flavor
        {
            *regions = count;
            *had_vsindex = true;
        }
        self.stack.clear();
        Ok(())
    }

    /// CFF2 `blend`: `n * k` deltas are folded into `n` results.
    fn blend(&mut self) -> Result<(), Stop> {
        let Flavor::Cff2 {
            regions, had_blend, ..
        } = &mut self.flavor
        else {
            return Err(Stop::ParserError);
        };
        *had_blend = true;
        let regions = *regions;
        let operand = self.pop_known()?;
        let n = f32_to_i32(operand)
            .and_then(|v| u16::try_from(v).ok())
            .map(usize::from)
            .ok_or(Stop::ParserError)?;
        let needed = n * (regions + 1);
        if self.stack.len() < needed {
            return Err(Stop::ParserError);
        }
        self.step(u32::try_from(needed).unwrap_or(u32::MAX))?;
        let start = self.stack.len() - needed;
        self.stack.truncate(start + n);
        if regions > 0 {
            // The blended values depend on the variation regions, which
            // this mirror does not evaluate.
            for value in &mut self.stack[start..] {
                *value = None;
            }
        }
        Ok(())
    }

    /// Mirror of `_parse_char_string` for one charstring.
    #[allow(
        clippy::too_many_lines,
        reason = "one arm per charstring operator, kept in the parser's order for side-by-side review"
    )]
    fn run(&mut self, char_string: &[u8], depth: u8) -> Result<(), Stop> {
        let cff2 = matches!(self.flavor, Flavor::Cff2 { .. });
        let mut r = Reader::new(char_string);
        while !r.at_end() {
            self.step(1)?;
            let op = r.u8().ok_or(Stop::ParserError)?;
            match op {
                // Stem hints: operand pairs; an odd count carries the width.
                1 | 3 | 18 | 23 => {
                    self.note_width(self.stack.len() % 2 == 1);
                    self.stems += u32::try_from(self.stack.len() / 2).unwrap_or(0);
                    self.stack.clear();
                }
                // Move operators: an extra leading operand is the width.
                4 | 22 => {
                    self.note_width(self.stack.len() == 2);
                    self.stack.clear();
                }
                21 => {
                    self.note_width(self.stack.len() == 3);
                    self.stack.clear();
                }
                // Line and curve operators consume the whole stack.
                5..=8 | 24..=27 | 30 | 31 => self.stack.clear(),
                10 => {
                    if self.call(true, depth, r.at_end())? {
                        break;
                    }
                }
                11 if !cff2 => break,
                12 => {
                    let op2 = r.u8().ok_or(Stop::ParserError)?;
                    if !(34..=37).contains(&op2) {
                        return Err(Stop::ParserError);
                    }
                    self.stack.clear();
                }
                14 if !cff2 => {
                    self.endchar(depth, r.at_end())?;
                    break;
                }
                15 if cff2 => self.vsindex()?,
                16 if cff2 => self.blend()?,
                // hintmask / cntrmask: implicit vstem operands, then one
                // mask bit per stem.
                19 | 20 => {
                    self.note_width(self.stack.len() % 2 == 1);
                    self.stems += u32::try_from(self.stack.len() / 2).unwrap_or(0);
                    self.stack.clear();
                    r.advance(to_usize(self.stems.saturating_add(7) >> 3));
                }
                28 => {
                    let b = r.bytes(2).ok_or(Stop::ParserError)?;
                    self.push(f32::from(i16::from_be_bytes([b[0], b[1]])))?;
                }
                29 => {
                    if self.call(false, depth, r.at_end())? {
                        break;
                    }
                }
                32..=246 => self.push(f32::from(i16::from(op) - 139))?,
                247..=250 => {
                    let b1 = i16::from(r.u8().ok_or(Stop::ParserError)?);
                    self.push(f32::from((i16::from(op) - 247) * 256 + b1 + 108))?;
                }
                251..=254 => {
                    let b1 = i16::from(r.u8().ok_or(Stop::ParserError)?);
                    self.push(f32::from(-(i16::from(op) - 251) * 256 - b1 - 108))?;
                }
                255 => {
                    let b = r.bytes(4).ok_or(Stop::ParserError)?;
                    let raw = i32::from_be_bytes([b[0], b[1], b[2], b[3]]);
                    #[allow(
                        clippy::cast_precision_loss,
                        reason = "mirrors the parser's 16.16 fixed-point conversion"
                    )]
                    self.push(raw as f32 / 65536.0)?;
                }
                // Reserved operators (and the ones the other flavor owns).
                _ => return Err(Stop::ParserError),
            }
        }
        Ok(())
    }
}

// =============================================================================
// Parse-time DICT scan
// =============================================================================

/// Number of DICT bytes `ttf-parser` scans while *parsing* the `CFF ` or
/// `CFF2` table `data` (see [`MAX_CFF_PARSE_DICT_BYTES`]), measured
/// without running the parser.
///
/// The measurement itself stops as soon as the count exceeds
/// [`MAX_CFF_PARSE_DICT_BYTES`] (the returned value is then merely "more
/// than the limit"), so it is linear in the limit, not in what a hostile
/// table describes. Returns 0 for a table the parser rejects before it
/// scans any DICT.
#[must_use]
pub fn cff_parse_dict_bytes(data: &[u8], cff2: bool) -> u64 {
    if cff2 {
        let mut scanned = 0;
        let _ = Cff2::parse_limited(data, MAX_CFF_PARSE_DICT_BYTES, &mut scanned);
        scanned
    } else {
        cff1_parse_dict_bytes(data).unwrap_or(0)
    }
}

/// The CFF1 half of [`cff_parse_dict_bytes`]: the first Top DICT plus
/// the Private DICT range it names (`cff1::parse_sid_metadata`).
fn cff1_parse_dict_bytes(data: &[u8]) -> Option<u64> {
    let mut r = Reader::new(data);
    let major = r.u8()?;
    r.advance(1);
    let header_size = r.u8()?;
    r.advance(1);
    if major != 1 {
        return None;
    }
    if header_size > 4 {
        r.advance(usize::from(header_size) - 4);
    }
    Index::skip(&mut r)?; // Name INDEX
    let top = Index::parse(&mut r, false)?.get(0)?;
    let mut scanned = top.len() as u64;
    let mut private_range = None;
    let mut dict = Dict::new(top, CFF1_MAX_OPERANDS);
    while let Some(operator) = dict.next_operator() {
        if operator == 18 {
            private_range = dict.range_operand();
        }
    }
    if let Some((start, end)) = private_range
        && let Some(private) = data.get(start..end)
    {
        scanned = scanned.saturating_add(private.len() as u64);
    }
    Some(scanned)
}

// =============================================================================
// Budget
// =============================================================================

/// The set of `CFF` / `CFF2` glyphs whose charstring is over budget.
#[derive(Debug, Clone, Default)]
pub struct CffBudget {
    over: HashSet<u16>,
    /// Glyph ids at or above this were not examined (the font-wide budget
    /// ran out, or the table could not be analysed) and count as over.
    examined: u32,
    /// Charstring steps of every examined glyph, by glyph id.
    steps: Vec<u32>,
}

impl CffBudget {
    /// A budget that refuses every glyph: used when the parser accepts a
    /// table this module cannot analyse.
    #[must_use]
    pub fn refuse_all() -> Self {
        Self {
            over: HashSet::new(),
            examined: 0,
            steps: Vec::new(),
        }
    }

    /// Dry-run every charstring of a `CFF ` (version 1) table.
    ///
    /// `parser_glyph_count` is the glyph count the real parser reports
    /// for the same table; if this module's reading of the table
    /// disagrees (or fails), every glyph is refused rather than trusted.
    #[must_use]
    pub fn compute_cff1(data: &[u8], parser_glyph_count: u16) -> Self {
        let Some(font) = Cff1::parse(data) else {
            return Self::refuse_all();
        };
        if font.char_strings.len() != u32::from(parser_glyph_count) {
            return Self::refuse_all();
        }
        let mut fd_cache = HashMap::new();
        Self::scan(font.char_strings, |glyph, body| {
            let mut run = DryRun {
                flavor: Flavor::Cff1 {
                    font: &font,
                    local_subrs: None,
                    resolved: false,
                    glyph,
                    width_seen: false,
                    has_endchar: false,
                    has_seac: false,
                },
                stack: Vec::with_capacity(CFF1_MAX_STACK),
                max_stack: CFF1_MAX_STACK,
                stems: 0,
                steps: 0,
                fd_cache: &mut fd_cache,
            };
            let over = matches!(run.run(body, 0), Err(Stop::OverBudget));
            (over, run.steps)
        })
    }

    /// Dry-run every charstring of a `CFF2` table.
    #[must_use]
    pub fn compute_cff2(data: &[u8]) -> Self {
        let Some(font) = Cff2::parse(data) else {
            return Self::refuse_all();
        };
        // Every CFF2 glyph starts with `update_scalars(0)`; without a
        // readable first variation-data entry the parser errors at once.
        let Some(regions) = font.region_count(0).filter(|&n| n <= MAX_BLEND_REGIONS) else {
            return Self {
                over: HashSet::new(),
                examined: u32::MAX,
                steps: Vec::new(),
            };
        };
        let mut fd_cache = HashMap::new();
        Self::scan(font.char_strings, |_, body| {
            let mut run = DryRun {
                flavor: Flavor::Cff2 {
                    font: &font,
                    regions,
                    had_vsindex: false,
                    had_blend: false,
                },
                stack: Vec::with_capacity(CFF2_MAX_STACK),
                max_stack: CFF2_MAX_STACK,
                stems: 0,
                steps: 0,
                fd_cache: &mut fd_cache,
            };
            let over = matches!(run.run(body, 0), Err(Stop::OverBudget));
            (over, run.steps)
        })
    }

    /// Dry-run glyphs in order until the font-wide budget is spent.
    fn scan(char_strings: Index<'_>, mut dry_run: impl FnMut(u16, &[u8]) -> (bool, u32)) -> Self {
        let mut over = HashSet::new();
        let mut spent = 0u64;
        let glyphs = char_strings.len().min(u32::from(u16::MAX) + 1);
        let mut examined = 0u32;
        let mut glyph_steps = Vec::new();
        while examined < glyphs && spent <= MAX_FONT_CHARSTRING_STEPS {
            let glyph = u16::try_from(examined).unwrap_or(u16::MAX);
            // Charge at least one step so empty (and missing) glyphs
            // still advance the font budget.
            let cost = char_strings.get(examined).map_or(1, |body| {
                let (is_over, steps) = dry_run(glyph, body);
                if is_over {
                    over.insert(glyph);
                }
                steps.max(1)
            });
            spent += u64::from(cost);
            glyph_steps.push(cost);
            examined += 1;
        }
        Self {
            over,
            steps: glyph_steps,
            // All glyphs examined: ids past the end are simply not glyphs.
            examined: if examined == glyphs {
                u32::MAX
            } else {
                examined
            },
        }
    }

    /// Whether `glyph`'s charstring can be interpreted within the budget.
    #[must_use]
    pub fn is_bounded(&self, glyph: u16) -> bool {
        u32::from(glyph) < self.examined && !self.over.contains(&glyph)
    }

    /// Whether any glyph of the font is over budget.
    #[must_use]
    pub fn any_over(&self) -> bool {
        !self.over.is_empty() || self.examined != u32::MAX
    }

    /// Number of charstring steps the dry run counted for `glyph`: what
    /// outlining it costs the parser. 1 for a glyph the font does not
    /// have; meaningless (but still at most [`MAX_CHARSTRING_STEPS`]) for
    /// a glyph that is not [bounded](Self::is_bounded).
    #[must_use]
    pub fn cost(&self, glyph: u16) -> u32 {
        self.steps
            .get(usize::from(glyph))
            .copied()
            .unwrap_or(1)
            .min(MAX_CHARSTRING_STEPS)
    }

    /// Largest [`Self::cost`] of any examined glyph.
    #[must_use]
    pub fn max_cost(&self) -> u32 {
        self.steps.iter().copied().max().unwrap_or(0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_fonts::{
        CFF_BOMB, CFF_SEAC, CFF_SUBROUTINISED, CFF_TRIANGLE, cff1_table, cff2_table,
    };

    #[test]
    fn cff1_budget_flags_only_the_subroutine_bomb() {
        let budget = CffBudget::compute_cff1(&cff1_table(), 5);
        assert!(budget.is_bounded(0));
        assert!(budget.is_bounded(CFF_TRIANGLE));
        assert!(budget.is_bounded(CFF_SUBROUTINISED));
        assert!(budget.is_bounded(CFF_SEAC));
        assert!(!budget.is_bounded(CFF_BOMB), "16^10 subroutine calls");
        assert!(budget.any_over());
        assert!(budget.is_bounded(500), "not a glyph of the font");
    }

    #[test]
    fn cff2_budget_flags_only_the_subroutine_bomb() {
        let budget = CffBudget::compute_cff2(&cff2_table());
        assert!(budget.is_bounded(CFF_TRIANGLE));
        assert!(budget.is_bounded(CFF_SUBROUTINISED));
        assert!(!budget.is_bounded(CFF_BOMB));
        assert!(budget.any_over());
    }

    #[test]
    fn dry_run_counts_tokens_and_honours_the_step_limit() {
        // Glyph 2: `0 0 rmoveto -107 callsubr -107 callgsubr endchar`
        // (8 tokens) + local subr 0 (6) + global subr 0 (9) = 23 steps.
        let table = cff1_table();
        let font = Cff1::parse(&table).expect("synthetic CFF parses");
        assert_eq!(font.char_strings.len(), 5);
        assert_eq!(font.global_subrs.len(), 1);
        let LocalSubrs::Shared(local) = &font.local_subrs else {
            panic!("name-keyed font");
        };
        assert_eq!(local.len(), 11);

        let mut fd_cache = HashMap::new();
        let mut steps_of = |glyph: u16| {
            let mut run = DryRun {
                flavor: Flavor::Cff1 {
                    font: &font,
                    local_subrs: None,
                    resolved: false,
                    glyph,
                    width_seen: false,
                    has_endchar: false,
                    has_seac: false,
                },
                stack: Vec::new(),
                max_stack: CFF1_MAX_STACK,
                stems: 0,
                steps: 0,
                fd_cache: &mut fd_cache,
            };
            let over = matches!(
                run.run(font.char_strings.get(u32::from(glyph)).unwrap(), 0),
                Err(Stop::OverBudget)
            );
            (run.steps, over)
        };
        assert_eq!(steps_of(CFF_TRIANGLE), (9, false));
        assert_eq!(steps_of(CFF_SUBROUTINISED), (23, false));
        // seac: 5 own tokens + the triangle (9) + the subroutinised glyph (23).
        assert_eq!(steps_of(CFF_SEAC), (37, false));
        assert_eq!(steps_of(CFF_BOMB), (MAX_CHARSTRING_STEPS + 1, true));
    }

    #[test]
    fn unanalysable_tables_refuse_every_glyph() {
        // The parser accepted a table this module cannot read (or reads
        // differently): nothing is trusted.
        for budget in [
            CffBudget::compute_cff1(&[], 5),
            CffBudget::compute_cff1(&[1, 0, 4, 1, 0xFF], 5),
            CffBudget::compute_cff1(&cff1_table(), 6),
            CffBudget::compute_cff2(&[2, 0]),
        ] {
            assert!(!budget.is_bounded(0));
            assert!(!budget.is_bounded(CFF_TRIANGLE));
            assert!(budget.any_over());
        }
    }

    #[test]
    fn blend_on_an_empty_stack_is_refused() {
        // `blend` with nothing on the stack underflows the parser's
        // argument stack (an index panic); the glyph must be refused
        // before the parser sees it.
        let mut table = cff2_table();
        let font = Cff2::parse(&table).unwrap();
        let triangle = font.char_strings.get(u32::from(CFF_TRIANGLE)).unwrap();
        let at = triangle.as_ptr() as usize - table.as_ptr() as usize;
        table[at] = 16; // first token of the triangle glyph -> blend
        let budget = CffBudget::compute_cff2(&table);
        assert!(!budget.is_bounded(CFF_TRIANGLE));
        assert!(budget.is_bounded(CFF_SUBROUTINISED));
    }

    #[test]
    fn index_and_dict_mirrors_parse_the_documented_encodings() {
        // INDEX: 2 items "ab", "c" with 1-byte offsets.
        let mut r = Reader::new(&[0, 2, 1, 1, 3, 4, b'a', b'b', b'c', 0xEE]);
        let index = Index::parse(&mut r, false).unwrap();
        assert_eq!(index.len(), 2);
        assert_eq!(index.get(0), Some(&b"ab"[..]));
        assert_eq!(index.get(1), Some(&b"c"[..]));
        assert_eq!(index.get(2), None);
        assert_eq!(r.pos, 9, "stream left just past the INDEX");

        // DICT: `1000 17`, then `-1000 2.5 18`.
        let data = [0xFA, 0x7C, 17, 0xFE, 0x7C, 30, 0x2A, 0x5F, 18];
        let mut dict = Dict::new(&data, CFF1_MAX_OPERANDS);
        assert_eq!(dict.next_operator(), Some(17));
        assert_eq!(dict.offset_operand(), Some(1000));
        assert_eq!(dict.next_operator(), Some(18));
        assert_eq!(dict.operands(), Some(vec![-1000.0, 2.5]));
        assert_eq!(dict.range_operand(), None, "negative length");
        assert_eq!(dict.next_operator(), None);

        assert_eq!(subroutine_index(-107.0, 11), Some(0));
        assert_eq!(subroutine_index(-108.0, 11), None);
        assert_eq!(subroutine_index(0.0, 2000), Some(1131));
        assert_eq!(subroutine_index(f32::NAN, 11), None);
    }
}
