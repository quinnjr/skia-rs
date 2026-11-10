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
