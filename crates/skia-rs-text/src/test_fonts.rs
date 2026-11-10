//! Synthetic fonts, assembled byte by byte, for tests that need tables
//! `demo.ttf` does not have (composite glyphs, `COLR` v1 paint graphs).

/// Glyph id of the simple triangle `(0,0) (100,0) (0,100)`.
pub const TRIANGLE: u16 = 1;
/// Glyph id of an ordinary composite: two triangles, the second shifted
/// right by 50 units.
pub const COMPOSITE: u16 = 2;
/// Glyph id of the root of the composite-glyph bomb.
pub const BOMB: u16 = 3;
/// Number of nested composite levels in the bomb.
const BOMB_LEVELS: u16 = 31;
/// Components per bomb level: the expansion visits `16^31` leaves.
const BOMB_FAN_OUT: usize = 16;

fn push_u16(out: &mut Vec<u8>, v: u16) {
    out.extend_from_slice(&v.to_be_bytes());
}

fn push_i16(out: &mut Vec<u8>, v: i16) {
    out.extend_from_slice(&v.to_be_bytes());
}

fn push_u32(out: &mut Vec<u8>, v: u32) {
    out.extend_from_slice(&v.to_be_bytes());
}

fn push_u24(out: &mut Vec<u8>, v: u32) {
    out.extend_from_slice(&v.to_be_bytes()[1..]);
}

/// Assemble an sfnt (TrueType) file from `(tag, data)` tables.
pub fn build_sfnt(tables: &[(&[u8; 4], Vec<u8>)]) -> Vec<u8> {
    let mut sorted: Vec<&(&[u8; 4], Vec<u8>)> = tables.iter().collect();
    sorted.sort_by_key(|(tag, _)| **tag);

    let mut out = Vec::new();
    push_u32(&mut out, 0x0001_0000);
    push_u16(&mut out, u16::try_from(sorted.len()).unwrap());
    out.extend_from_slice(&[0; 6]); // searchRange, entrySelector, rangeShift

    let mut offset = 12 + 16 * sorted.len();
    for (tag, data) in &sorted {
        out.extend_from_slice(*tag);
        push_u32(&mut out, 0); // checksum (not verified)
        push_u32(&mut out, u32::try_from(offset).unwrap());
        push_u32(&mut out, u32::try_from(data.len()).unwrap());
        offset += data.len().next_multiple_of(4);
    }
    for (_, data) in &sorted {
        out.extend_from_slice(data);
        out.resize(out.len().next_multiple_of(4), 0);
    }
    out
}

fn head_table() -> Vec<u8> {
    let mut t = vec![0u8; 54];
    t[0..4].copy_from_slice(&0x0001_0000u32.to_be_bytes());
    t[12..16].copy_from_slice(&0x5F0F_3CF5u32.to_be_bytes());
    t[18..20].copy_from_slice(&1000u16.to_be_bytes()); // unitsPerEm
    t[50..52].copy_from_slice(&1i16.to_be_bytes()); // indexToLocFormat: long
    t
}

fn hhea_table(num_glyphs: u16) -> Vec<u8> {
    let mut t = vec![0u8; 36];
    t[0..4].copy_from_slice(&0x0001_0000u32.to_be_bytes());
    t[4..6].copy_from_slice(&800i16.to_be_bytes()); // ascender
    t[6..8].copy_from_slice(&(-200i16).to_be_bytes()); // descender
    t[34..36].copy_from_slice(&num_glyphs.to_be_bytes()); // numberOfHMetrics
    t
}

fn maxp_table(num_glyphs: u16) -> Vec<u8> {
    let mut t = vec![0u8; 32];
    t[0..4].copy_from_slice(&0x0001_0000u32.to_be_bytes());
    t[4..6].copy_from_slice(&num_glyphs.to_be_bytes());
    t
}

fn hmtx_table(num_glyphs: u16) -> Vec<u8> {
    let mut t = Vec::new();
    for _ in 0..num_glyphs {
        push_u16(&mut t, 500); // advance
        push_i16(&mut t, 0); // lsb
    }
    t
}

/// A simple glyph: the triangle `(0,0) (100,0) (0,100)`.
fn triangle_glyph() -> Vec<u8> {
    let mut g = Vec::new();
    push_i16(&mut g, 1); // numberOfContours
    for v in [0i16, 0, 100, 100] {
        push_i16(&mut g, v); // bbox
    }
    push_u16(&mut g, 2); // endPtsOfContours[0]
    push_u16(&mut g, 0); // instructionLength
    g.extend_from_slice(&[0x01, 0x01, 0x01]); // on-curve, word deltas
    for dx in [0i16, 100, -100] {
        push_i16(&mut g, dx);
    }
    for dy in [0i16, 0, 100] {
        push_i16(&mut g, dy);
    }
    g
}

/// A composite glyph made of `(child, dx)` components (byte offsets).
fn composite_glyph(components: &[(u16, i8)]) -> Vec<u8> {
    const ARGS_ARE_XY_VALUES: u16 = 0x0002;
    const MORE_COMPONENTS: u16 = 0x0020;
    let mut g = Vec::new();
    push_i16(&mut g, -1); // numberOfContours: composite
    g.extend_from_slice(&[0; 8]); // bbox (recomputed by the parser)
    for (i, &(child, dx)) in components.iter().enumerate() {
        let more = if i + 1 < components.len() {
            MORE_COMPONENTS
        } else {
            0
        };
        push_u16(&mut g, ARGS_ARE_XY_VALUES | more);
        push_u16(&mut g, child);
        g.extend_from_slice(&[dx.to_be_bytes()[0], 0]); // dx, dy as i8
    }
    g
}

/// The glyphs of the synthetic font, indexed by glyph id:
/// 0 `.notdef` (triangle), [`TRIANGLE`], [`COMPOSITE`], then the bomb:
/// [`BOMB`] and 30 more composites, each naming the next one 16 times,
/// the last naming [`TRIANGLE`] — 31 nested levels, the deepest the
/// parser will follow.
fn glyphs() -> Vec<Vec<u8>> {
    let mut glyphs = vec![
        triangle_glyph(),
        triangle_glyph(),
        composite_glyph(&[(TRIANGLE, 0), (TRIANGLE, 50)]),
    ];
    for level in 0..BOMB_LEVELS {
        let child = if level + 1 == BOMB_LEVELS {
            TRIANGLE
        } else {
            BOMB + level + 1
        };
        glyphs.push(composite_glyph(&[(child, 1); BOMB_FAN_OUT]));
    }
    glyphs
}

/// `(glyf, loca)` tables (long `loca`) for [`glyphs`].
pub fn glyf_and_loca() -> (Vec<u8>, Vec<u8>, u16) {
    let glyphs = glyphs();
    let mut glyf = Vec::new();
    let mut loca = Vec::new();
    for glyph in &glyphs {
        push_u32(&mut loca, u32::try_from(glyf.len()).unwrap());
        glyf.extend_from_slice(glyph);
        glyf.resize(glyf.len().next_multiple_of(4), 0);
    }
    push_u32(&mut loca, u32::try_from(glyf.len()).unwrap());
    (glyf, loca, u16::try_from(glyphs.len()).unwrap())
}

/// A one-palette `CPAL` whose only colour is opaque `0xFF_11_22_33`.
fn cpal_table() -> Vec<u8> {
    let mut t = Vec::new();
    push_u16(&mut t, 0); // version
    push_u16(&mut t, 1); // numPaletteEntries
    push_u16(&mut t, 1); // numPalettes
    push_u16(&mut t, 1); // numColorRecords
    push_u32(&mut t, 14); // colorRecordsArrayOffset
    push_u16(&mut t, 0); // colorRecordIndices[0]
    t.extend_from_slice(&[0x33, 0x22, 0x11, 0xFF]); // B, G, R, A
    t
}

/// Number of `PaintColrLayers` levels in the paint bomb.
const PAINT_BOMB_LEVELS: u32 = 10;
/// Layers per level: the expansion visits `255^10` leaves.
const PAINT_BOMB_FAN_OUT: u8 = 255;

/// Append a paint table; returns its offset from the `LayerList` start.
fn add_paint(paints: &mut Vec<u8>, paints_start: u32, bytes: &[u8]) -> u32 {
    let at = paints_start + u32::try_from(paints.len()).unwrap();
    paints.extend_from_slice(bytes);
    at
}

/// Append `PaintGlyph(TRIANGLE)` → `PaintSolid(palette 0, alpha 1)`.
fn paint_glyph_solid(paints: &mut Vec<u8>, paints_start: u32) -> u32 {
    let mut p = vec![10u8];
    push_u24(&mut p, 6); // child PaintSolid follows immediately
    push_u16(&mut p, TRIANGLE);
    p.push(2); // PaintSolid
    push_u16(&mut p, 0); // paletteIndex
    push_u16(&mut p, 0x4000); // alpha = 1.0 (F2DOT14)
    add_paint(paints, paints_start, &p)
}

/// A `COLR` v1 table with two base glyphs:
///
/// - [`COMPOSITE`]: `PaintColrLayers` of two `PaintGlyph(TRIANGLE)` →
///   `PaintSolid(palette 0)` layers — an ordinary colour glyph.
/// - [`BOMB`]: ten nested `PaintColrLayers`, each listing the next level
///   255 times, ending in a `PaintGlyph` → `PaintSolid`.
pub fn colr_table() -> Vec<u8> {
    const HEADER_LEN: u32 = 34;
    const BASE_LIST_LEN: u32 = 4 + 2 * 6;
    // Paint tables are laid out after the LayerList; these are offsets
    // from the start of the LayerList.
    let layer_count = 2 + PAINT_BOMB_LEVELS * u32::from(PAINT_BOMB_FAN_OUT);
    let paints_start = 4 + 4 * layer_count;
    let layer_list = HEADER_LEN + BASE_LIST_LEN;

    // Paint tables, in order. Each PaintColrLayers is 6 bytes, PaintGlyph
    // 6 bytes, PaintSolid 5 bytes.
    let mut paints = Vec::new();
    let mut paint_offsets = Vec::new(); // offset from LayerList start
    // Ordinary glyph: root PaintColrLayers(2, first = 0) + two layers.
    let mut root = vec![1u8, 2];
    push_u32(&mut root, 0);
    let ordinary_root = add_paint(&mut paints, paints_start, &root);
    let layer_a = paint_glyph_solid(&mut paints, paints_start);
    let layer_b = paint_glyph_solid(&mut paints, paints_start);
    paint_offsets.extend([layer_a, layer_b]);

    // Bomb: level i is PaintColrLayers(255, first = 2 + 255 * i); all 255
    // of its layer entries point at level i + 1 (or the leaf).
    let mut level_offsets = Vec::new();
    for level in 0..PAINT_BOMB_LEVELS {
        let mut p = vec![1u8, PAINT_BOMB_FAN_OUT];
        push_u32(&mut p, 2 + u32::from(PAINT_BOMB_FAN_OUT) * level);
        level_offsets.push(add_paint(&mut paints, paints_start, &p));
    }
    let leaf = paint_glyph_solid(&mut paints, paints_start);
    for level in 0..PAINT_BOMB_LEVELS {
        let child = level_offsets
            .get(usize::try_from(level).unwrap() + 1)
            .copied()
            .unwrap_or(leaf);
        paint_offsets.extend(std::iter::repeat_n(child, usize::from(PAINT_BOMB_FAN_OUT)));
    }
    assert_eq!(u32::try_from(paint_offsets.len()).unwrap(), layer_count);

    let mut t = Vec::new();
    push_u16(&mut t, 1); // version
    push_u16(&mut t, 0); // numBaseGlyphRecords (v0)
    push_u32(&mut t, HEADER_LEN); // baseGlyphRecordsOffset (empty array)
    push_u32(&mut t, HEADER_LEN); // layerRecordsOffset (empty array)
    push_u16(&mut t, 0); // numLayerRecords (v0)
    push_u32(&mut t, HEADER_LEN); // baseGlyphListOffset
    push_u32(&mut t, layer_list); // layerListOffset
    push_u32(&mut t, 0); // clipListOffset
    push_u32(&mut t, 0); // varIndexMapOffset
    push_u32(&mut t, 0); // itemVariationStoreOffset
    assert_eq!(u32::try_from(t.len()).unwrap(), HEADER_LEN);

    // BaseGlyphList: paint offsets are relative to the list start.
    let to_base = |from_layer_list: u32| from_layer_list + layer_list - HEADER_LEN;
    push_u32(&mut t, 2);
    push_u16(&mut t, COMPOSITE);
    push_u32(&mut t, to_base(ordinary_root));
    push_u16(&mut t, BOMB);
    push_u32(&mut t, to_base(level_offsets[0]));

    // LayerList.
    push_u32(&mut t, layer_count);
    for offset in paint_offsets {
        push_u32(&mut t, offset);
    }
    t.extend_from_slice(&paints);
    t
}

/// A complete TrueType font with the glyphs of [`glyf_and_loca`] and the
/// colour tables of [`colr_table`].
pub fn bomb_font() -> Vec<u8> {
    let (glyf, loca, num_glyphs) = glyf_and_loca();
    build_sfnt(&[
        (b"head", head_table()),
        (b"hhea", hhea_table(num_glyphs)),
        (b"maxp", maxp_table(num_glyphs)),
        (b"hmtx", hmtx_table(num_glyphs)),
        (b"loca", loca),
        (b"glyf", glyf),
        (b"CPAL", cpal_table()),
        (b"COLR", colr_table()),
    ])
}

// =============================================================================
// CFF / CFF2
// =============================================================================

/// CFF glyph: the triangle `(0,0) (100,0) (0,100)`, no subroutines.
pub const CFF_TRIANGLE: u16 = 1;
/// CFF glyph drawn entirely through one local and one global subroutine:
/// the triangle plus a second one shifted right by 50 units.
pub const CFF_SUBROUTINISED: u16 = 2;
/// CFF glyph whose charstring is a subroutine bomb (`16^10` calls).
pub const CFF_BOMB: u16 = 3;
/// CFF1 only: a `seac` composite of [`CFF_TRIANGLE`] and
/// [`CFF_SUBROUTINISED`].
pub const CFF_SEAC: u16 = 4;
/// Calls per bomb level.
const CFF_BOMB_FAN_OUT: usize = 16;
/// Nested subroutine levels in the bomb: the parser's limit.
const CFF_BOMB_LEVELS: i16 = 10;

/// A CFF INDEX with 2-byte offsets (`wide`: CFF2's 32-bit count).
fn cff_index(items: &[Vec<u8>], wide: bool) -> Vec<u8> {
    let mut out = Vec::new();
    if wide {
        push_u32(&mut out, u32::try_from(items.len()).unwrap());
    } else {
        push_u16(&mut out, u16::try_from(items.len()).unwrap());
    }
    if items.is_empty() {
        return out;
    }
    out.push(2); // offSize
    let mut offset = 1usize;
    push_u16(&mut out, 1);
    for item in items {
        offset += item.len();
        push_u16(&mut out, u16::try_from(offset).unwrap());
    }
    for item in items {
        out.extend_from_slice(item);
    }
    out
}

/// A DICT integer operand in its fixed-width (5-byte) encoding.
fn dict_int(v: usize) -> Vec<u8> {
    let mut out = vec![29u8];
    out.extend_from_slice(&i32::try_from(v).unwrap().to_be_bytes());
    out
}

/// A charstring: integer operands (`Ok`) and operators (`Err`).
fn charstring(tokens: &[Result<i16, u8>]) -> Vec<u8> {
    let mut out = Vec::new();
    for token in tokens {
        match *token {
            Ok(v) if (-107..=107).contains(&v) => out.push(u8::try_from(v + 139).unwrap()),
            Ok(v) => {
                out.push(28);
                push_i16(&mut out, v);
            }
            Err(op) => out.push(op),
        }
    }
    out
}

const RMOVETO: Result<i16, u8> = Err(21);
const RLINETO: Result<i16, u8> = Err(5);
const CALLSUBR: Result<i16, u8> = Err(10);
const CALLGSUBR: Result<i16, u8> = Err(29);
const RETURN: Result<i16, u8> = Err(11);
const ENDCHAR: Result<i16, u8> = Err(14);
/// Operand selecting subroutine 0 of an INDEX with fewer than 1240
/// entries (bias 107).
const SUBR_0: i16 = -107;

/// A list of charstring programs.
type Programs = Vec<Vec<u8>>;

/// `(charstrings, local subrs, global subrs)`. `cff2` drops the CFF1-only
/// `return` / `endchar` operators and the `seac` glyph.
fn cff_programs(cff2: bool) -> (Programs, Programs, Programs) {
    let finish = |mut tokens: Vec<Result<i16, u8>>, op: Result<i16, u8>| {
        if !cff2 {
            tokens.push(op);
        }
        charstring(&tokens)
    };
    let lines = [Ok(100), Ok(0), Ok(-100), Ok(100), RLINETO];

    let mut triangle = vec![Ok(0), Ok(0), RMOVETO];
    triangle.extend(lines);
    let subroutinised = vec![
        Ok(0),
        Ok(0),
        RMOVETO,
        Ok(SUBR_0),
        CALLSUBR,
        Ok(SUBR_0),
        CALLGSUBR,
    ];
    let mut bomb = Vec::new();
    for _ in 0..CFF_BOMB_FAN_OUT {
        bomb.extend([Ok(SUBR_0 + 1), CALLSUBR]);
    }
    let mut glyphs = vec![
        finish(Vec::new(), ENDCHAR),
        finish(triangle, ENDCHAR),
        finish(subroutinised, ENDCHAR),
        finish(bomb, ENDCHAR),
    ];
    if !cff2 {
        // adx ady bchar achar endchar: standard-encoding codes 32 and 33
        // are string ids 1 and 2, i.e. glyphs 1 and 2 in ISOAdobe.
        glyphs.push(charstring(&[Ok(0), Ok(0), Ok(32), Ok(33), ENDCHAR]));
    }

    // Local subr 0 draws the triangle's edges; 1..=10 are the bomb.
    let mut local = vec![finish(lines.to_vec(), RETURN)];
    for level in 1..=CFF_BOMB_LEVELS {
        let mut body = Vec::new();
        if level < CFF_BOMB_LEVELS {
            for _ in 0..CFF_BOMB_FAN_OUT {
                body.extend([Ok(SUBR_0 + level + 1), CALLSUBR]);
            }
        }
        local.push(finish(body, RETURN));
    }

    // Global subr 0: move to (50, 0) and draw the second triangle.
    let mut second = vec![Ok(50), Ok(-100), RMOVETO];
    second.extend(lines);
    let global = vec![finish(second, RETURN)];

    (glyphs, local, global)
}

const CFF1_HEADER_LEN: usize = 4;
const CFF1_TOP_DICT_LEN: usize = 5 + 1 + 5 + 5 + 1;
const CFF1_PRIVATE_LEN: usize = 5 + 1;
/// A name-keyed `CFF ` (version 1) table with the glyphs above.
pub fn cff1_table() -> Vec<u8> {
    let (glyphs, local, global) = cff_programs(false);
    let name_index = cff_index(&[b"A".to_vec()], false);
    let string_index = cff_index(&[], false);
    let global_index = cff_index(&global, false);
    let char_strings = cff_index(&glyphs, false);
    let local_index = cff_index(&local, false);

    let top_index_len = 2 + 1 + 4 + CFF1_TOP_DICT_LEN;
    let char_strings_offset = CFF1_HEADER_LEN
        + name_index.len()
        + top_index_len
        + string_index.len()
        + global_index.len();
    let private_offset = char_strings_offset + char_strings.len();

    let mut top = dict_int(char_strings_offset);
    top.push(17); // CharStrings
    top.extend(dict_int(CFF1_PRIVATE_LEN));
    top.extend(dict_int(private_offset));
    top.push(18); // Private
    assert_eq!(top.len(), CFF1_TOP_DICT_LEN);

    let mut t = vec![1, 0, 4, 2]; // major, minor, hdrSize, offSize
    t.extend(name_index);
    t.extend(cff_index(&[top], false));
    t.extend(string_index);
    t.extend(global_index);
    assert_eq!(t.len(), char_strings_offset);
    t.extend(char_strings);
    t.extend(dict_int(CFF1_PRIVATE_LEN)); // Subrs follow the Private DICT
    t.push(19);
    t.extend(local_index);
    t
}

const CFF2_HEADER_LEN: usize = 5;
const CFF2_TOP_DICT_LEN: usize = (5 + 1) + (5 + 2) + (5 + 1);
const CFF2_FONT_DICT_LEN: usize = 5 + 5 + 1;
const CFF2_PRIVATE_LEN: usize = 5 + 1;
/// A `CFF2` table with the same glyphs (minus `seac`) and a variation
/// store declaring no regions.
pub fn cff2_table() -> Vec<u8> {
    let (glyphs, local, global) = cff_programs(true);
    let global_index = cff_index(&global, true);
    let char_strings = cff_index(&glyphs, true);
    let local_index = cff_index(&local, true);

    let fd_array_len = 4 + 1 + 4 + CFF2_FONT_DICT_LEN;
    let char_strings_offset = CFF2_HEADER_LEN + CFF2_TOP_DICT_LEN + global_index.len();
    let fd_array_offset = char_strings_offset + char_strings.len();
    let private_offset = fd_array_offset + fd_array_len;
    let vstore_offset = private_offset + CFF2_PRIVATE_LEN + local_index.len();

    let mut top = dict_int(char_strings_offset);
    top.push(17); // CharStrings
    top.extend(dict_int(fd_array_offset));
    top.extend([12, 36]); // FDArray
    top.extend(dict_int(vstore_offset));
    top.push(24); // vstore
    assert_eq!(top.len(), CFF2_TOP_DICT_LEN);

    let mut font_dict = dict_int(CFF2_PRIVATE_LEN);
    font_dict.extend(dict_int(private_offset));
    font_dict.push(18); // Private

    let mut t = vec![2, 0, 5];
    push_u16(&mut t, u16::try_from(CFF2_TOP_DICT_LEN).unwrap());
    t.extend(top);
    t.extend(global_index);
    assert_eq!(t.len(), char_strings_offset);
    t.extend(char_strings);
    t.extend(cff_index(&[font_dict], true));
    assert_eq!(t.len(), private_offset);
    t.extend(dict_int(CFF2_PRIVATE_LEN)); // Subrs follow the Private DICT
    t.push(19);
    t.extend(local_index);
    assert_eq!(t.len(), vstore_offset);

    // VariationStore: length, then an ItemVariationStore with one
    // ItemVariationData entry that references no regions.
    push_u16(&mut t, 22);
    push_u16(&mut t, 1); // format
    push_u32(&mut t, 12); // variationRegionListOffset
    push_u16(&mut t, 1); // itemVariationDataCount
    push_u32(&mut t, 16); // itemVariationDataOffsets[0]
    push_u16(&mut t, 0); // axisCount
    push_u16(&mut t, 0); // regionCount
    push_u16(&mut t, 0); // itemCount
    push_u16(&mut t, 0); // wordDeltaCount
    push_u16(&mut t, 0); // regionIndexCount
    t
}

fn cff_sfnt(tag: [u8; 4], table: Vec<u8>, num_glyphs: u16) -> Vec<u8> {
    let mut maxp = vec![0u8; 6];
    maxp[0..4].copy_from_slice(&0x0000_5000u32.to_be_bytes());
    maxp[4..6].copy_from_slice(&num_glyphs.to_be_bytes());
    build_sfnt(&[
        (b"head", head_table()),
        (b"hhea", hhea_table(num_glyphs)),
        (b"maxp", maxp),
        (b"hmtx", hmtx_table(num_glyphs)),
        (&tag, table),
    ])
}

/// An OpenType font whose outlines are the [`cff1_table`].
pub fn cff1_font() -> Vec<u8> {
    cff_sfnt(*b"CFF ", cff1_table(), 5)
}

/// An OpenType font whose outlines are the [`cff2_table`].
pub fn cff2_font() -> Vec<u8> {
    cff_sfnt(*b"CFF2", cff2_table(), 4)
}
