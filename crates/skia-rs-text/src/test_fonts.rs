//! Synthetic fonts, assembled byte by byte, for tests that need tables
//! `demo.ttf` does not have (composite glyphs, `COLR` v1 paint graphs).

/// The wall-clock bound of a test whose only observable is time: a test
/// that takes about `base_secs` at worst on an idle machine may take
/// `time_bound(base_secs)`.
///
/// The base is multiplied by 5; by 60 when the environment variable
/// `SKIA_RS_SLOW_TESTS` is set (loaded CI machines, emulators); and by
/// 600 in an instrumented build (`cargo llvm-cov` sets `cfg(coverage)`),
/// where the shaping and rasterizing loops measured 35 to 40 times slower
/// than normal and the coverage job's own timeout is the practical guard
/// against a hang. These checks tell "bounded" from "hung or exponential"
/// without failing on a slow run. Prefer asserting work counters or
/// output sizes where there are any.
pub fn time_bound(base_secs: u64) -> std::time::Duration {
    let factor = if cfg!(coverage) {
        600
    } else if std::env::var_os("SKIA_RS_SLOW_TESTS").is_some() {
        60
    } else {
        5
    };
    std::time::Duration::from_secs(base_secs.max(1).saturating_mul(factor))
}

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
    build_sfnt_in_order(&sorted)
}

/// Assemble an sfnt file whose table directory lists `tables` exactly in
/// the order given — unsorted, and with duplicate tags if `tables` has
/// them (every record gets its own copy of the data).
pub fn build_sfnt_unsorted(tables: &[(&[u8; 4], Vec<u8>)]) -> Vec<u8> {
    build_sfnt_in_order(&tables.iter().collect::<Vec<_>>())
}

/// Overwrite the offset and length of directory record `record` of an
/// sfnt file (to make it point outside the data, at another table, …).
pub fn patch_table_record(font: &mut [u8], record: usize, offset: u32, length: u32) {
    let at = 12 + 16 * record;
    font[at + 8..at + 12].copy_from_slice(&offset.to_be_bytes());
    font[at + 12..at + 16].copy_from_slice(&length.to_be_bytes());
}

fn build_sfnt_in_order(sorted: &[&(&[u8; 4], Vec<u8>)]) -> Vec<u8> {
    let mut out = Vec::new();
    push_u32(&mut out, 0x0001_0000);
    push_u16(&mut out, u16::try_from(sorted.len()).unwrap());
    out.extend_from_slice(&[0; 6]); // searchRange, entrySelector, rangeShift

    let mut offset = 12 + 16 * sorted.len();
    for (tag, data) in sorted {
        out.extend_from_slice(*tag);
        push_u32(&mut out, 0); // checksum (not verified)
        push_u32(&mut out, u32::try_from(offset).unwrap());
        push_u32(&mut out, u32::try_from(data.len()).unwrap());
        offset += data.len().next_multiple_of(4);
    }
    for (_, data) in sorted {
        out.extend_from_slice(data);
        out.resize(out.len().next_multiple_of(4), 0);
    }
    out
}

/// The six tables of a minimal TrueType font, in an order that is *not*
/// sorted by tag (`head hhea maxp hmtx loca glyf`).
pub fn truetype_tables(
    glyf: Vec<u8>,
    loca: Vec<u8>,
    num_glyphs: u16,
) -> Vec<(&'static [u8; 4], Vec<u8>)> {
    vec![
        (b"head", head_table()),
        (b"hhea", hhea_table(num_glyphs)),
        (b"maxp", maxp_table(num_glyphs)),
        (b"hmtx", hmtx_table(num_glyphs)),
        (b"loca", loca),
        (b"glyf", glyf),
    ]
}

/// `(glyf, loca)` (long `loca`) from raw glyph records.
pub fn glyf_and_loca_of(glyphs: &[Vec<u8>]) -> (Vec<u8>, Vec<u8>) {
    let mut glyf = Vec::new();
    let mut loca = Vec::new();
    for glyph in glyphs {
        push_u32(&mut loca, u32::try_from(glyf.len()).unwrap());
        glyf.extend_from_slice(glyph);
        glyf.resize(glyf.len().next_multiple_of(4), 0);
    }
    push_u32(&mut loca, u32::try_from(glyf.len()).unwrap());
    (glyf, loca)
}

/// A composite-glyph bomb: glyph 0 is a triangle, glyphs `1..=levels`
/// each name the next one `fan_out` times (the last names the triangle),
/// so expanding glyph 1 visits `fan_out ^ levels` triangles.
pub fn composite_bomb_glyphs(levels: u16, fan_out: usize) -> Vec<Vec<u8>> {
    let mut glyphs = vec![triangle_glyph()];
    for level in 1..=levels {
        let child = if level == levels { 0 } else { level + 1 };
        glyphs.push(composite_glyph(&vec![(child, 1); fan_out]));
    }
    glyphs
}

/// A simple one-contour glyph (see [`triangle_glyph`]).
pub fn triangle() -> Vec<u8> {
    triangle_glyph()
}

/// A one-palette `CPAL` table (see [`cpal_table`]).
pub fn cpal() -> Vec<u8> {
    cpal_table()
}

/// An OpenType font whose outlines are the raw `CFF ` / `CFF2` table
/// `table`.
pub fn cff_font_of(tag: [u8; 4], table: Vec<u8>, num_glyphs: u16) -> Vec<u8> {
    cff_sfnt(tag, table, num_glyphs)
}

/// A `CFF2` table with one empty glyph and an `FDArray` of `font_dicts`
/// Font DICTs that all name the same Private DICT: `private_len` operand
/// bytes without any operator. Parsing it makes `ttf-parser` scan the
/// Private DICT once per Font DICT.
pub fn cff2_aliased_private_table(font_dicts: usize, private_len: usize) -> Vec<u8> {
    let global_index = cff_index3(&[], true);
    let char_strings = cff_index3(&[Vec::new()], true);
    let top_len = (5 + 1) + (5 + 2);
    let char_strings_offset = CFF2_HEADER_LEN + top_len + global_index.len();
    let fd_array_offset = char_strings_offset + char_strings.len();
    let fd_array_len = 4 + 1 + 3 * (font_dicts + 1) + CFF2_FONT_DICT_LEN * font_dicts;
    let private_offset = fd_array_offset + fd_array_len;

    let mut top = dict_int(char_strings_offset);
    top.push(17); // CharStrings
    top.extend(dict_int(fd_array_offset));
    top.extend([12, 36]); // FDArray
    assert_eq!(top.len(), top_len);
    let mut font_dict = dict_int(private_len);
    font_dict.extend(dict_int(private_offset));
    font_dict.push(18); // Private

    let mut t = vec![2, 0, 5];
    push_u16(&mut t, u16::try_from(top_len).unwrap());
    t.extend(top);
    t.extend(global_index);
    t.extend(char_strings);
    t.extend(cff_index3(&vec![font_dict; font_dicts], true));
    assert_eq!(t.len(), private_offset);
    t.extend(std::iter::repeat_n(0x8Bu8, private_len));
    t
}

/// [`cff1_table`] whose Top DICT names a Private DICT of `private_len`
/// operand bytes (no operator) appended to the table.
pub fn cff1_long_private_table(private_len: usize) -> Vec<u8> {
    let mut t = cff1_table();
    // Header (4), Name INDEX (8), Top DICT INDEX header (7): the Top
    // DICT starts at 19 — CharStrings operand and operator (6 bytes),
    // then the two Private operands.
    let size_at = 19 + 6 + 1;
    let offset_at = size_at + 5;
    assert_eq!(
        (t[size_at - 1], t[offset_at - 1], t[offset_at + 4]),
        (29, 29, 18)
    );
    let offset = i32::try_from(t.len()).unwrap();
    t[size_at..size_at + 4].copy_from_slice(&i32::try_from(private_len).unwrap().to_be_bytes());
    t[offset_at..offset_at + 4].copy_from_slice(&offset.to_be_bytes());
    t.extend(std::iter::repeat_n(0x8Bu8, private_len));
    t
}

// =============================================================================
// Layout tables (GSUB / GPOS)
// =============================================================================

/// A coverage table (format 1) listing `glyphs`.
pub fn coverage(glyphs: &[u16]) -> Vec<u8> {
    let mut t = Vec::new();
    push_u16(&mut t, 1);
    push_u16(&mut t, u16::try_from(glyphs.len()).unwrap());
    for &glyph in glyphs {
        push_u16(&mut t, glyph);
    }
    t
}

/// A `Lookup` table of `lookup_type` whose `subtable_refs` subtable
/// offsets all point at the one `subtable` that follows them.
pub fn aliased_lookup(lookup_type: u16, subtable_refs: usize, subtable: &[u8]) -> Vec<u8> {
    let mut t = Vec::new();
    push_u16(&mut t, lookup_type);
    push_u16(&mut t, 0); // lookupFlag
    push_u16(&mut t, u16::try_from(subtable_refs).unwrap());
    let offset = u16::try_from(6 + 2 * subtable_refs).unwrap();
    for _ in 0..subtable_refs {
        push_u16(&mut t, offset);
    }
    t.extend_from_slice(subtable);
    t
}

/// A `GSUB` / `GPOS` table whose `lookup_refs` lookup offsets all point
/// at the one `lookup` table. With `feature`, a `DFLT` script whose
/// default language system has one feature of that tag referencing every
/// lookup; otherwise the script and feature lists are empty.
pub fn layout_table(lookup_refs: usize, lookup: &[u8], feature: Option<&[u8; 4]>) -> Vec<u8> {
    let mut scripts = Vec::new();
    let mut features = Vec::new();
    if let Some(tag) = feature {
        push_u16(&mut scripts, 1); // scriptCount
        scripts.extend_from_slice(b"DFLT");
        push_u16(&mut scripts, 8); // Script table offset
        push_u16(&mut scripts, 4); // defaultLangSys offset
        push_u16(&mut scripts, 0); // langSysCount
        push_u16(&mut scripts, 0); // lookupOrder
        push_u16(&mut scripts, 0xFFFF); // no required feature
        push_u16(&mut scripts, 1); // featureIndexCount
        push_u16(&mut scripts, 0);

        push_u16(&mut features, 1); // featureCount
        features.extend_from_slice(tag);
        push_u16(&mut features, 8); // Feature table offset
        push_u16(&mut features, 0); // featureParams
        push_u16(&mut features, u16::try_from(lookup_refs).unwrap());
        for index in 0..lookup_refs {
            push_u16(&mut features, u16::try_from(index).unwrap());
        }
    } else {
        push_u16(&mut scripts, 0);
        push_u16(&mut features, 0);
    }

    let scripts_offset = 10usize;
    let features_offset = scripts_offset + scripts.len();
    let lookups_offset = features_offset + features.len();
    let mut t = Vec::new();
    push_u16(&mut t, 1); // majorVersion
    push_u16(&mut t, 0); // minorVersion
    push_u16(&mut t, u16::try_from(scripts_offset).unwrap());
    push_u16(&mut t, u16::try_from(features_offset).unwrap());
    push_u16(&mut t, u16::try_from(lookups_offset).unwrap());
    t.extend(scripts);
    t.extend(features);
    push_u16(&mut t, u16::try_from(lookup_refs).unwrap());
    let lookup_offset = u16::try_from(2 + 2 * lookup_refs).unwrap();
    for _ in 0..lookup_refs {
        push_u16(&mut t, lookup_offset);
    }
    t.extend_from_slice(lookup);
    t
}

/// A `GSUB` / `GPOS` table of the given (distinct) `lookups`, all of them
/// referenced by one feature `feature` of the `DFLT` script's default
/// language system.
pub fn layout_table_of(lookups: &[Vec<u8>], feature: [u8; 4]) -> Vec<u8> {
    // The aliasing builder lays out header, script list, feature list
    // and the lookup offsets; point each offset at its own lookup.
    let count = lookups.len();
    let mut t = layout_table(count, &[], Some(&feature));
    let offsets_at = t.len() - 2 * count;
    let list_at = offsets_at - 2;
    for (i, lookup) in lookups.iter().enumerate() {
        let offset = u16::try_from(t.len() - list_at).unwrap();
        t[offsets_at + 2 * i..offsets_at + 2 * i + 2].copy_from_slice(&offset.to_be_bytes());
        t.extend_from_slice(lookup);
    }
    t
}

/// A `LigatureSubstFormat1` subtable over `covered` with one ligature
/// set (used for every covered glyph) of `ligatures` two-glyph
/// ligatures.
pub fn ligature_subst(covered: &[u16], ligatures: usize) -> Vec<u8> {
    let sets = covered.len();
    let mut t = Vec::new();
    push_u16(&mut t, 1); // format
    let set_at = 6 + 2 * sets;
    let set_len = 2 + 2 * ligatures + 6;
    push_u16(&mut t, u16::try_from(set_at + set_len).unwrap()); // coverage
    push_u16(&mut t, u16::try_from(sets).unwrap());
    for _ in 0..sets {
        push_u16(&mut t, u16::try_from(set_at).unwrap());
    }
    // LigatureSet: every offset names the one Ligature behind them.
    push_u16(&mut t, u16::try_from(ligatures).unwrap());
    for _ in 0..ligatures {
        push_u16(&mut t, u16::try_from(2 + 2 * ligatures).unwrap());
    }
    push_u16(&mut t, 1); // ligatureGlyph
    push_u16(&mut t, 2); // componentCount
    push_u16(&mut t, 1); // second component
    assert_eq!(t.len(), set_at + set_len);
    t.extend(coverage(covered));
    t
}

/// A `SingleSubstFormat1` subtable (delta 0) over a coverage of `glyphs`.
pub fn single_subst(glyphs: &[u16]) -> Vec<u8> {
    let mut t = Vec::new();
    push_u16(&mut t, 1); // format
    push_u16(&mut t, 6); // coverage offset
    push_i16(&mut t, 0); // delta
    t.extend(coverage(glyphs));
    t
}

/// A TrueType font with `num_glyphs` triangles, a `cmap` mapping `chars`
/// to glyphs and the `extra` tables.
pub fn mapped_font(
    num_glyphs: u16,
    chars: &[(u32, u16)],
    extra: Vec<(&'static [u8; 4], Vec<u8>)>,
) -> Vec<u8> {
    let glyphs = vec![triangle_glyph(); usize::from(num_glyphs)];
    let (glyf, loca) = glyf_and_loca_of(&glyphs);
    let mut tables = truetype_tables(glyf, loca, num_glyphs);
    tables.push((b"cmap", cmap_table(chars)));
    tables.extend(extra);
    build_sfnt(&tables)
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

/// A simple glyph of two contours with a vertical gap between them, like
/// the bars of `=`: the triangles `(0,0) (100,0) (0,100)` and
/// `(0,200) (100,200) (0,300)`.
pub fn two_bar_glyph() -> Vec<u8> {
    let mut g = Vec::new();
    push_i16(&mut g, 2); // numberOfContours
    for v in [0i16, 0, 100, 300] {
        push_i16(&mut g, v); // bbox
    }
    push_u16(&mut g, 2); // endPtsOfContours[0]
    push_u16(&mut g, 5); // endPtsOfContours[1]
    push_u16(&mut g, 0); // instructionLength
    g.extend_from_slice(&[0x01; 6]); // on-curve, word deltas
    for dx in [0i16, 100, -100, 0, 100, -100] {
        push_i16(&mut g, dx);
    }
    for dy in [0i16, 0, 100, 100, 0, 100] {
        push_i16(&mut g, dy);
    }
    g
}

/// A TrueType font (1000 units per em, no layout tables) whose glyphs
/// are `glyphs` with the advances `advances` (one per glyph) and a `cmap`
/// mapping `chars` to glyphs.
pub fn metrics_font(glyphs: &[Vec<u8>], advances: &[u16], chars: &[(u32, u16)]) -> Vec<u8> {
    assert_eq!(glyphs.len(), advances.len());
    let num_glyphs = u16::try_from(glyphs.len()).unwrap();
    let (glyf, loca) = glyf_and_loca_of(glyphs);
    let mut hmtx = Vec::new();
    for &advance in advances {
        push_u16(&mut hmtx, advance);
        push_i16(&mut hmtx, 0); // lsb
    }
    build_sfnt(&[
        (b"head", head_table()),
        (b"hhea", hhea_table(num_glyphs)),
        (b"maxp", maxp_table(num_glyphs)),
        (b"hmtx", hmtx),
        (b"loca", loca),
        (b"glyf", glyf),
        (b"cmap", cmap_table(chars)),
    ])
}

/// A simple glyph: the triangle `(0,0) (100,0) (0,100)`, for fonts built
/// with [`metrics_font`].
pub fn triangle_outline() -> Vec<u8> {
    triangle_glyph()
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

// =============================================================================
// Spec-driven builders for the budget differential tests
// =============================================================================

/// Composite flag: arguments are 16-bit.
pub const ARG_WORDS: u16 = 0x0001;
/// Composite flag: arguments are x/y offsets (present in the record).
pub const ARGS_XY: u16 = 0x0002;
/// Composite flag: one F2DOT14 scale follows.
pub const HAVE_SCALE: u16 = 0x0008;
/// Composite flag: another component follows.
pub const MORE: u16 = 0x0020;
/// Composite flag: x and y scales follow.
pub const HAVE_XY_SCALE: u16 = 0x0040;
/// Composite flag: a 2x2 matrix follows.
pub const HAVE_2X2: u16 = 0x0080;

/// One glyph of a spec-built `glyf` font.
#[derive(Debug, Clone)]
pub enum GlyphSpec {
    /// Zero-length glyph (no outline).
    Empty,
    /// The triangle.
    Simple,
    /// `(child, flags)` components; `MORE` is added by the builder. The
    /// record is laid out the way `ttf-parser` reads it: argument bytes
    /// only with [`ARGS_XY`].
    Composite(Vec<(u16, u16)>),
}

fn spec_glyph(spec: &GlyphSpec) -> Vec<u8> {
    match spec {
        GlyphSpec::Empty => Vec::new(),
        GlyphSpec::Simple => triangle_glyph(),
        GlyphSpec::Composite(components) => {
            let mut g = Vec::new();
            push_i16(&mut g, -1);
            g.extend_from_slice(&[0; 8]);
            for (i, &(child, flags)) in components.iter().enumerate() {
                let more = if i + 1 < components.len() { MORE } else { 0 };
                push_u16(&mut g, (flags & !MORE) | more);
                push_u16(&mut g, child);
                if flags & ARGS_XY != 0 {
                    let len = if flags & ARG_WORDS == 0 { 2 } else { 4 };
                    g.extend(std::iter::repeat_n(0u8, len));
                }
                let identity = 0x4000u16; // 1.0 as F2DOT14
                if flags & HAVE_2X2 != 0 {
                    for v in [identity, 0, 0, identity] {
                        push_u16(&mut g, v);
                    }
                } else if flags & HAVE_XY_SCALE != 0 {
                    push_u16(&mut g, identity);
                    push_u16(&mut g, identity);
                } else if flags & HAVE_SCALE != 0 {
                    push_u16(&mut g, identity);
                }
            }
            g
        }
    }
}

/// `(glyf, loca)` (long `loca`) for `specs`.
pub fn spec_glyf_and_loca(specs: &[GlyphSpec]) -> (Vec<u8>, Vec<u8>) {
    let mut glyf = Vec::new();
    let mut loca = Vec::new();
    for spec in specs {
        push_u32(&mut loca, u32::try_from(glyf.len()).unwrap());
        glyf.extend(spec_glyph(spec));
        glyf.resize(glyf.len().next_multiple_of(4), 0);
    }
    push_u32(&mut loca, u32::try_from(glyf.len()).unwrap());
    (glyf, loca)
}

/// A TrueType font from raw `glyf`/`loca` tables plus extra tables.
pub fn truetype_font(
    glyf: Vec<u8>,
    loca: Vec<u8>,
    num_glyphs: u16,
    extra: Vec<(&'static [u8; 4], Vec<u8>)>,
) -> Vec<u8> {
    let mut tables: Vec<(&[u8; 4], Vec<u8>)> = vec![
        (b"head", head_table()),
        (b"hhea", hhea_table(1)),
        (b"maxp", maxp_table(num_glyphs)),
        (b"hmtx", hmtx_table(1)),
        (b"loca", loca),
        (b"glyf", glyf),
    ];
    tables.extend(extra);
    build_sfnt(&tables)
}

/// A TrueType font whose glyphs are `specs`.
pub fn spec_glyf_font(specs: &[GlyphSpec]) -> Vec<u8> {
    let (glyf, loca) = spec_glyf_and_loca(specs);
    truetype_font(glyf, loca, u16::try_from(specs.len()).unwrap(), Vec::new())
}

/// A `cmap` with one format 12 subtable mapping `pairs` (sorted by code
/// point) to glyph ids.
pub fn cmap_table(pairs: &[(u32, u16)]) -> Vec<u8> {
    let mut t = Vec::new();
    push_u16(&mut t, 0); // version
    push_u16(&mut t, 1); // numTables
    push_u16(&mut t, 3); // platform: Windows
    push_u16(&mut t, 10); // encoding: UCS-4
    push_u32(&mut t, 12); // subtable offset
    push_u16(&mut t, 12); // format
    push_u16(&mut t, 0); // reserved
    push_u32(&mut t, 16 + 12 * u32::try_from(pairs.len()).unwrap()); // length
    push_u32(&mut t, 0); // language
    push_u32(&mut t, u32::try_from(pairs.len()).unwrap());
    for &(code, glyph) in pairs {
        push_u32(&mut t, code);
        push_u32(&mut t, code);
        push_u32(&mut t, u32::from(glyph));
    }
    t
}

/// A simple glyph whose bounding box spans `y = -32768..=16384`: taller
/// than an `i16` can express as a difference.
pub fn overflowing_bbox_glyph() -> Vec<u8> {
    let mut g = Vec::new();
    push_i16(&mut g, 1);
    for v in [0i16, i16::MIN, 100, 16384] {
        push_i16(&mut g, v);
    }
    push_u16(&mut g, 3); // endPtsOfContours[0]
    push_u16(&mut g, 0);
    g.extend_from_slice(&[0x01; 4]);
    for dx in [0i16, 100, 0, -100] {
        push_i16(&mut g, dx);
    }
    // y: -32768, -16384, 0, 16384.
    for dy in [i16::MIN, 16384, 16384, 16384] {
        push_i16(&mut g, dy);
    }
    g
}

// ---- CFF --------------------------------------------------------------------

/// One charstring token of a spec-built CFF font.
#[derive(Debug, Clone, Copy)]
pub enum Tok {
    /// Integer operand.
    Num(i16),
    /// Any one-byte operator.
    Op(u8),
    /// `index callsubr` (operand biased by the builder).
    Local(usize),
    /// `index callgsubr`.
    Global(usize),
}

/// How a spec-built CFF1 font selects local subroutines.
#[derive(Debug, Clone)]
pub enum FdSelectSpec {
    /// Name-keyed font: `fds[0]` are the only local subroutines.
    NameKeyed,
    /// CID-keyed, `FDSelect` format 0: one FD index per glyph.
    Format0(Vec<u8>),
    /// CID-keyed, `FDSelect` format 3: `(first glyph, fd)` ranges; the
    /// sentinel is written by the builder.
    Format3(Vec<(u16, u8)>, u16),
}

/// A CFF / CFF2 font description.
#[derive(Debug, Clone)]
pub struct CffSpec {
    /// Build a `CFF2` table instead of `CFF `.
    pub cff2: bool,
    /// Charstring per glyph.
    pub glyphs: Vec<Vec<Tok>>,
    /// Global subroutines.
    pub globals: Vec<Vec<Tok>>,
    /// Local subroutines per Font DICT (`CFF2` and name-keyed: one).
    pub fds: Vec<Vec<Vec<Tok>>>,
    /// `FDSelect` layout (`CFF ` only).
    pub fd_select: FdSelectSpec,
}

/// `cff::calc_subroutine_bias`.
pub fn subr_bias(len: usize) -> i32 {
    if len < 1240 {
        107
    } else if len < 33900 {
        1131
    } else {
        32768
    }
}

fn encode_program(tokens: &[Tok], locals: usize, globals: usize) -> Vec<u8> {
    let mut out = Vec::new();
    let num = |out: &mut Vec<u8>, v: i32| {
        if (-107..=107).contains(&v) {
            out.push(u8::try_from(v + 139).unwrap());
        } else {
            out.push(28);
            push_i16(out, i16::try_from(v).unwrap());
        }
    };
    for token in tokens {
        match *token {
            Tok::Num(v) => num(&mut out, i32::from(v)),
            Tok::Op(op) => out.push(op),
            Tok::Local(i) => {
                num(&mut out, i32::try_from(i).unwrap() - subr_bias(locals));
                out.push(10);
            }
            Tok::Global(i) => {
                num(&mut out, i32::try_from(i).unwrap() - subr_bias(globals));
                out.push(29);
            }
        }
    }
    out
}

/// A CFF INDEX with 3-byte offsets.
pub fn cff_index3(items: &[Vec<u8>], wide: bool) -> Vec<u8> {
    let mut out = Vec::new();
    if wide {
        push_u32(&mut out, u32::try_from(items.len()).unwrap());
    } else {
        push_u16(&mut out, u16::try_from(items.len()).unwrap());
    }
    if items.is_empty() {
        return out;
    }
    out.push(3);
    let mut offset = 1u32;
    push_u24(&mut out, offset);
    for item in items {
        offset += u32::try_from(item.len()).unwrap();
        push_u24(&mut out, offset);
    }
    for item in items {
        out.extend_from_slice(item);
    }
    out
}

/// `Subrs` operator + the local subroutine INDEX right behind a 6-byte
/// Private DICT.
fn private_with_subrs(local_index: &[u8]) -> Vec<u8> {
    let mut out = dict_int(CFF1_PRIVATE_LEN);
    out.push(19);
    out.extend_from_slice(local_index);
    out
}

#[allow(
    clippy::too_many_lines,
    reason = "one linear table layout; splitting it would scatter the offset bookkeeping"
)]
fn spec_cff1_table(spec: &CffSpec) -> Vec<u8> {
    let globals: Vec<Vec<u8>> = spec
        .globals
        .iter()
        .map(|p| encode_program(p, 0, spec.globals.len()))
        .collect();
    let local_indexes: Vec<Vec<u8>> = spec
        .fds
        .iter()
        .map(|subrs| {
            let items: Vec<Vec<u8>> = subrs
                .iter()
                .map(|p| encode_program(p, subrs.len(), spec.globals.len()))
                .collect();
            cff_index3(&items, false)
        })
        .collect();
    let fd_of = |glyph: usize| -> usize {
        match &spec.fd_select {
            FdSelectSpec::NameKeyed => 0,
            FdSelectSpec::Format0(fds) => usize::from(fds[glyph]),
            FdSelectSpec::Format3(ranges, _) => ranges
                .iter()
                .rev()
                .find(|(first, _)| usize::from(*first) <= glyph)
                .map_or(0, |(_, fd)| usize::from(*fd)),
        }
    };
    let glyphs: Vec<Vec<u8>> = spec
        .glyphs
        .iter()
        .enumerate()
        .map(|(g, p)| {
            let locals = spec.fds.get(fd_of(g)).map_or(0, Vec::len);
            encode_program(p, locals, spec.globals.len())
        })
        .collect();
    let num_glyphs = u16::try_from(glyphs.len()).unwrap();

    let name_index = cff_index3(&[b"A".to_vec()], false);
    let string_index = cff_index3(&[], false);
    let global_index = cff_index3(&globals, false);
    let char_strings = cff_index3(&glyphs, false);
    let cid = !matches!(spec.fd_select, FdSelectSpec::NameKeyed);
    let top_len = if cid {
        5 + (5 + 1) + (5 + 1) + (5 + 2) + (5 + 2)
    } else {
        CFF1_TOP_DICT_LEN
    };
    let top_index_len = 2 + 1 + 6 + top_len;
    let char_strings_offset = CFF1_HEADER_LEN
        + name_index.len()
        + top_index_len
        + string_index.len()
        + global_index.len();
    let after_char_strings = char_strings_offset + char_strings.len();

    let mut tail = Vec::new();
    let mut top = Vec::new();
    if cid {
        let charset_offset = after_char_strings;
        tail.push(2); // charset format 2: one range covering every glyph
        push_u16(&mut tail, 1);
        push_u16(&mut tail, num_glyphs.saturating_sub(2));
        let fd_select_offset = after_char_strings + tail.len();
        match &spec.fd_select {
            FdSelectSpec::Format0(fds) => {
                tail.push(0);
                tail.extend_from_slice(fds);
            }
            FdSelectSpec::Format3(ranges, sentinel) => {
                tail.push(3);
                push_u16(&mut tail, u16::try_from(ranges.len()).unwrap());
                for &(first, fd) in ranges {
                    push_u16(&mut tail, first);
                    tail.push(fd);
                }
                push_u16(&mut tail, *sentinel);
            }
            FdSelectSpec::NameKeyed => unreachable!(),
        }
        let fd_array_offset = after_char_strings + tail.len();
        let font_dict_len = 5 + 5 + 1;
        let fd_array_len = 2 + 1 + 3 * (spec.fds.len() + 1) + font_dict_len * spec.fds.len();
        let mut private_offset = fd_array_offset + fd_array_len;
        let mut font_dicts = Vec::new();
        let mut privates = Vec::new();
        for local_index in &local_indexes {
            let mut font_dict = dict_int(CFF1_PRIVATE_LEN);
            font_dict.extend(dict_int(private_offset));
            font_dict.push(18);
            font_dicts.push(font_dict);
            let private = private_with_subrs(local_index);
            private_offset += private.len();
            privates.extend(private);
        }
        tail.extend(cff_index3(&font_dicts, false));
        tail.extend(privates);

        top.extend([139, 139, 139, 12, 30]); // ROS
        top.extend(dict_int(charset_offset));
        top.push(15);
        top.extend(dict_int(char_strings_offset));
        top.push(17);
        top.extend(dict_int(fd_array_offset));
        top.extend([12, 36]);
        top.extend(dict_int(fd_select_offset));
        top.extend([12, 37]);
    } else {
        top.extend(dict_int(char_strings_offset));
        top.push(17);
        top.extend(dict_int(CFF1_PRIVATE_LEN));
        top.extend(dict_int(after_char_strings));
        top.push(18);
        tail.extend(private_with_subrs(&local_indexes[0]));
    }
    assert_eq!(top.len(), top_len);

    let mut t = vec![1, 0, 4, 2];
    t.extend(name_index);
    t.extend(cff_index3(&[top], false));
    t.extend(string_index);
    t.extend(global_index);
    assert_eq!(t.len(), char_strings_offset);
    t.extend(char_strings);
    t.extend(tail);
    t
}

fn spec_cff2_table(spec: &CffSpec) -> Vec<u8> {
    let locals = &spec.fds[0];
    let globals: Vec<Vec<u8>> = spec
        .globals
        .iter()
        .map(|p| encode_program(p, 0, spec.globals.len()))
        .collect();
    let local_items: Vec<Vec<u8>> = locals
        .iter()
        .map(|p| encode_program(p, locals.len(), spec.globals.len()))
        .collect();
    let glyphs: Vec<Vec<u8>> = spec
        .glyphs
        .iter()
        .map(|p| encode_program(p, locals.len(), spec.globals.len()))
        .collect();
    let global_index = cff_index3(&globals, true);
    let char_strings = cff_index3(&glyphs, true);
    let local_index = cff_index3(&local_items, true);

    let fd_array_len = 4 + 1 + 6 + CFF2_FONT_DICT_LEN;
    let char_strings_offset = CFF2_HEADER_LEN + CFF2_TOP_DICT_LEN + global_index.len();
    let fd_array_offset = char_strings_offset + char_strings.len();
    let private_offset = fd_array_offset + fd_array_len;
    let vstore_offset = private_offset + CFF2_PRIVATE_LEN + local_index.len();

    let mut top = dict_int(char_strings_offset);
    top.push(17);
    top.extend(dict_int(fd_array_offset));
    top.extend([12, 36]);
    top.extend(dict_int(vstore_offset));
    top.push(24);
    let mut font_dict = dict_int(CFF2_PRIVATE_LEN);
    font_dict.extend(dict_int(private_offset));
    font_dict.push(18);

    let mut t = vec![2, 0, 5];
    push_u16(&mut t, u16::try_from(CFF2_TOP_DICT_LEN).unwrap());
    t.extend(top);
    t.extend(global_index);
    assert_eq!(t.len(), char_strings_offset);
    t.extend(char_strings);
    t.extend(cff_index3(&[font_dict], true));
    assert_eq!(t.len(), private_offset);
    t.extend(private_with_subrs(&local_index));
    assert_eq!(t.len(), vstore_offset);
    push_u16(&mut t, 22);
    push_u16(&mut t, 1);
    push_u32(&mut t, 12);
    push_u16(&mut t, 1);
    push_u32(&mut t, 16);
    for _ in 0..5 {
        push_u16(&mut t, 0);
    }
    t
}

/// The raw `CFF ` / `CFF2` table for `spec`.
pub fn spec_cff_table(spec: &CffSpec) -> Vec<u8> {
    if spec.cff2 {
        spec_cff2_table(spec)
    } else {
        spec_cff1_table(spec)
    }
}

/// A complete OpenType font for `spec`.
pub fn spec_cff_font(spec: &CffSpec) -> Vec<u8> {
    let tag = if spec.cff2 { *b"CFF2" } else { *b"CFF " };
    let num_glyphs = u16::try_from(spec.glyphs.len()).unwrap();
    let mut maxp = vec![0u8; 6];
    maxp[0..4].copy_from_slice(&0x0000_5000u32.to_be_bytes());
    maxp[4..6].copy_from_slice(&num_glyphs.to_be_bytes());
    build_sfnt(&[
        (b"head", head_table()),
        (b"hhea", hhea_table(1)),
        (b"maxp", maxp),
        (b"hmtx", hmtx_table(1)),
        (&tag, spec_cff_table(spec)),
    ])
}

// ---- COLR -------------------------------------------------------------------

/// One paint table of a spec-built `COLR` v1 table. Children are indices
/// into [`ColrSpec::paints`] and must be larger than the paint's own
/// index (paint offsets are unsigned).
#[derive(Debug, Clone)]
pub enum PaintSpec {
    /// `PaintColrLayers`.
    Layers(Vec<usize>),
    /// `PaintSolid` (palette entry 0).
    Solid,
    /// `PaintLinearGradient` with this many colour stops.
    Linear(u16),
    /// `PaintGlyph(TRIANGLE)` over a child.
    Glyph(usize),
    /// `PaintColrGlyph`.
    ColrGlyph(u16),
    /// `PaintTranslate` over a child.
    Translate(usize),
    /// `PaintComposite(source, backdrop)`.
    Composite(usize, usize),
    /// `PaintComposite(source, composite mode, backdrop)`.
    CompositeWith(usize, u8, usize),
}

/// A `COLR` table description.
#[derive(Debug, Clone, Default)]
pub struct ColrSpec {
    /// Paint tables.
    pub paints: Vec<PaintSpec>,
    /// v1 base glyphs: `(glyph, root paint)`, in table order.
    pub v1: Vec<(u16, usize)>,
    /// v0 base glyph records: `(glyph, layer count)`, in table order.
    pub v0: Vec<(u16, u16)>,
    /// Number of `ClipList` records (each matching no glyph).
    pub clips: u32,
}

/// The raw `COLR` v1 table for `spec`.
#[allow(
    clippy::too_many_lines,
    reason = "one linear table layout; splitting it would scatter the offset bookkeeping"
)]
pub fn spec_colr_table(spec: &ColrSpec) -> Vec<u8> {
    const HEADER_LEN: usize = 34;
    let paint_len = |p: &PaintSpec| match p {
        PaintSpec::Layers(_) | PaintSpec::Glyph(_) => 6,
        PaintSpec::Solid => 5,
        PaintSpec::Linear(stops) => 16 + 3 + 6 * usize::from(*stops),
        PaintSpec::ColrGlyph(_) => 3,
        PaintSpec::Translate(_) | PaintSpec::Composite(..) | PaintSpec::CompositeWith(..) => 8,
    };
    let v0_layers_total: usize = spec.v0.iter().map(|&(_, n)| usize::from(n)).sum();
    let v0_layer_count = v0_layers_total.min(usize::from(u16::MAX));
    let v0_records = HEADER_LEN;
    let v0_layers = v0_records + 6 * spec.v0.len();
    let base_list = v0_layers + 4 * v0_layer_count;
    let layer_list = base_list + 4 + 6 * spec.v1.len();
    let layer_entries: usize = spec
        .paints
        .iter()
        .map(|p| match p {
            PaintSpec::Layers(children) => children.len(),
            _ => 0,
        })
        .sum();
    let paints_start = layer_list + 4 + 4 * layer_entries;
    let mut paint_at = Vec::new();
    let mut at = paints_start;
    for paint in &spec.paints {
        paint_at.push(at);
        at += paint_len(paint);
    }
    let clip_list = at;
    let rel = |from: usize, to: usize| u32::try_from(to - from).unwrap();

    let mut t = Vec::new();
    push_u16(&mut t, 1);
    push_u16(&mut t, u16::try_from(spec.v0.len()).unwrap());
    push_u32(&mut t, u32::try_from(v0_records).unwrap());
    push_u32(&mut t, u32::try_from(v0_layers).unwrap());
    push_u16(&mut t, u16::try_from(v0_layer_count).unwrap());
    push_u32(&mut t, u32::try_from(base_list).unwrap());
    push_u32(&mut t, u32::try_from(layer_list).unwrap());
    push_u32(
        &mut t,
        if spec.clips == 0 {
            0
        } else {
            u32::try_from(clip_list).unwrap()
        },
    );
    push_u32(&mut t, 0);
    push_u32(&mut t, 0);
    assert_eq!(t.len(), HEADER_LEN);

    // v0 records share the layer array from index 0 (duplicates overlap).
    for &(glyph, layers) in &spec.v0 {
        push_u16(&mut t, glyph);
        push_u16(&mut t, 0);
        push_u16(&mut t, layers.min(u16::try_from(v0_layer_count).unwrap()));
    }
    for _ in 0..v0_layer_count {
        push_u16(&mut t, TRIANGLE);
        push_u16(&mut t, 0);
    }
    assert_eq!(t.len(), base_list);
    push_u32(&mut t, u32::try_from(spec.v1.len()).unwrap());
    for &(glyph, root) in &spec.v1 {
        push_u16(&mut t, glyph);
        push_u32(&mut t, rel(base_list, paint_at[root]));
    }
    assert_eq!(t.len(), layer_list);
    push_u32(&mut t, u32::try_from(layer_entries).unwrap());
    for paint in &spec.paints {
        if let PaintSpec::Layers(children) = paint {
            for &child in children {
                push_u32(&mut t, rel(layer_list, paint_at[child]));
            }
        }
    }
    assert_eq!(t.len(), paints_start);
    let mut next_layer = 0u32;
    for (i, paint) in spec.paints.iter().enumerate() {
        let here = paint_at[i];
        assert_eq!(t.len(), here);
        let child_offset = |child: usize| {
            assert!(child > i, "paint children must come later in the table");
            rel(here, paint_at[child])
        };
        match paint {
            PaintSpec::Layers(children) => {
                t.push(1);
                t.push(u8::try_from(children.len()).unwrap());
                push_u32(&mut t, next_layer);
                next_layer += u32::try_from(children.len()).unwrap();
            }
            PaintSpec::Solid => {
                t.push(2);
                push_u16(&mut t, 0);
                push_u16(&mut t, 0x4000);
            }
            PaintSpec::Linear(stops) => {
                t.push(4);
                push_u24(&mut t, 16);
                for v in [0i16, 0, 100, 0, 0, 100] {
                    push_i16(&mut t, v);
                }
                t.push(0); // extend: pad
                push_u16(&mut t, *stops);
                for _ in 0..*stops {
                    push_u16(&mut t, 0);
                    push_u16(&mut t, 0);
                    push_u16(&mut t, 0x4000);
                }
            }
            PaintSpec::Glyph(child) => {
                t.push(10);
                push_u24(&mut t, child_offset(*child));
                push_u16(&mut t, TRIANGLE);
            }
            PaintSpec::ColrGlyph(glyph) => {
                t.push(11);
                push_u16(&mut t, *glyph);
            }
            PaintSpec::Translate(child) => {
                t.push(14);
                push_u24(&mut t, child_offset(*child));
                push_i16(&mut t, 1);
                push_i16(&mut t, 1);
            }
            PaintSpec::Composite(source, backdrop) => {
                t.push(32);
                push_u24(&mut t, child_offset(*source));
                t.push(3); // SrcOver
                push_u24(&mut t, child_offset(*backdrop));
            }
            PaintSpec::CompositeWith(source, mode, backdrop) => {
                t.push(32);
                push_u24(&mut t, child_offset(*source));
                t.push(*mode);
                push_u24(&mut t, child_offset(*backdrop));
            }
        }
    }
    assert_eq!(t.len(), clip_list);
    if spec.clips > 0 {
        t.push(1);
        push_u32(&mut t, spec.clips);
        // startGlyphID > endGlyphID: matches no glyph, so every lookup
        // scans the whole list.
        let record = [0u8, 1, 0, 0, 0, 0, 0];
        t.reserve(7 * usize::try_from(spec.clips).unwrap());
        for _ in 0..spec.clips {
            t.extend_from_slice(&record);
        }
    }
    t
}

/// A TrueType font with `num_glyphs` triangles and the `COLR` of `spec`.
pub fn spec_colr_font(spec: &ColrSpec, num_glyphs: u16) -> Vec<u8> {
    let specs = vec![GlyphSpec::Simple; usize::from(num_glyphs)];
    let (glyf, loca) = spec_glyf_and_loca(&specs);
    truetype_font(
        glyf,
        loca,
        num_glyphs,
        vec![(b"CPAL", cpal_table()), (b"COLR", spec_colr_table(spec))],
    )
}

// ---- Variable fonts ---------------------------------------------------------

/// An `fvar` table with `axes` axes and no named instances.
pub fn fvar_table(axes: u16) -> Vec<u8> {
    let mut t = Vec::new();
    push_u16(&mut t, 1);
    push_u16(&mut t, 0);
    push_u16(&mut t, 16); // axesArrayOffset
    push_u16(&mut t, 2);
    push_u16(&mut t, axes);
    push_u16(&mut t, 20); // axisSize
    push_u16(&mut t, 0); // instanceCount
    push_u16(&mut t, 0); // instanceSize
    for i in 0..axes {
        t.extend_from_slice(b"ax");
        push_u16(&mut t, 0x3030 + i);
        for value in [0u32, 0x0001_0000, 0x0002_0000] {
            push_u32(&mut t, value); // min 0, default 1, max 2
        }
        push_u16(&mut t, 0);
        push_u16(&mut t, 256);
    }
    t
}

/// A simple glyph with one contour per entry of `contours` (its point
/// count), every point at the origin: flags are run-length encoded and
/// there are no coordinate bytes, so 65535 points take ~500 bytes.
pub fn many_point_glyph(contours: &[u16]) -> Vec<u8> {
    let mut g = Vec::new();
    push_i16(&mut g, i16::try_from(contours.len()).unwrap());
    for v in [0i16, 0, 1000, 1000] {
        push_i16(&mut g, v);
    }
    let mut total = 0u32;
    for &len in contours {
        total += u32::from(len);
        push_u16(&mut g, u16::try_from(total - 1).unwrap());
    }
    push_u16(&mut g, 0); // instructionLength
    // ON_CURVE | REPEAT | X_SAME | Y_SAME.
    let mut left = total;
    while left > 0 {
        let run = left.min(256);
        g.push(0x39);
        g.push(u8::try_from(run - 1).unwrap());
        left -= run;
    }
    g
}

/// A simple one-contour glyph with `n` distinct on-curve points (a
/// zigzag), like an ordinary outline.
pub fn zigzag_glyph(n: u16) -> Vec<u8> {
    let mut g = Vec::new();
    push_i16(&mut g, 1);
    for v in [0i16, 0, 10 * i16::try_from(n).unwrap(), 50] {
        push_i16(&mut g, v);
    }
    push_u16(&mut g, n - 1);
    push_u16(&mut g, 0);
    g.extend(std::iter::repeat_n(0x01u8, usize::from(n)));
    for _ in 0..n {
        push_i16(&mut g, 10);
    }
    for i in 0..n {
        push_i16(&mut g, if i % 2 == 0 { 50 } else { -50 });
    }
    g
}

/// The points a `gvar` tuple lists.
#[derive(Debug, Clone)]
pub enum TuplePoints {
    /// No point numbers: deltas for every point.
    All,
    /// Private point numbers (ascending).
    Private(Vec<u16>),
    /// The glyph's shared point numbers.
    Shared,
}

/// One tuple of a glyph's variation data. `peak` is the F2DOT14 peak on
/// every axis: 0 applies at the default instance, anything else does not.
#[derive(Debug, Clone)]
pub struct TupleSpec {
    /// Peak coordinate on every axis.
    pub peak: i16,
    /// Points the tuple has deltas for.
    pub points: TuplePoints,
}

/// The variation data of one glyph.
#[derive(Debug, Clone)]
pub struct GvarGlyph {
    /// Number of points (components, for a composite) of the glyph.
    pub points: u16,
    /// Shared point numbers, if any tuple uses them.
    pub shared: Option<Vec<u16>>,
    /// The tuples.
    pub tuples: Vec<TupleSpec>,
}

fn packed_points(points: &[u16]) -> Vec<u8> {
    let mut out = Vec::new();
    let count = u16::try_from(points.len()).unwrap();
    if count < 128 {
        out.push(u8::try_from(count).unwrap());
    } else {
        push_u16(&mut out, 0x8000 | count);
    }
    let mut previous = 0u16;
    for run in points.chunks(128) {
        out.push(0x80 | u8::try_from(run.len() - 1).unwrap());
        for &point in run {
            push_u16(&mut out, point - previous);
            previous = point;
        }
    }
    out
}

/// `pairs` zero (x, y) deltas, run-length encoded.
fn packed_zero_deltas(pairs: usize) -> Vec<u8> {
    let mut out = Vec::new();
    let mut left = 2 * pairs;
    while left > 0 {
        let run = left.min(64);
        out.push(0x80 | u8::try_from(run - 1).unwrap());
        left -= run;
    }
    out
}

fn glyph_variation_data(glyph: &GvarGlyph, axes: u16) -> Vec<u8> {
    let mut headers = Vec::new();
    let mut serialized = glyph
        .shared
        .as_deref()
        .map(packed_points)
        .unwrap_or_default();
    for tuple in &glyph.tuples {
        let mut data = Vec::new();
        let mut index = 0x8000u16; // embedded peak
        let pairs = match &tuple.points {
            TuplePoints::All => usize::from(glyph.points) + 4,
            TuplePoints::Private(points) => {
                index |= 0x2000;
                data.extend(packed_points(points));
                points.len()
            }
            TuplePoints::Shared => glyph.shared.as_ref().map_or(0, Vec::len),
        };
        data.extend(packed_zero_deltas(pairs));
        push_u16(&mut headers, u16::try_from(data.len()).unwrap());
        push_u16(&mut headers, index);
        for _ in 0..axes {
            push_i16(&mut headers, tuple.peak);
        }
        serialized.extend(data);
    }
    let mut out = Vec::new();
    let shared_flag = if glyph.shared.is_some() { 0x8000 } else { 0 };
    push_u16(
        &mut out,
        shared_flag | u16::try_from(glyph.tuples.len()).unwrap(),
    );
    push_u16(&mut out, u16::try_from(4 + headers.len()).unwrap());
    out.extend(headers);
    out.extend(serialized);
    out
}

/// A `gvar` table (long offsets) for `glyphs`, indexed by glyph id.
pub fn gvar_table(glyphs: &[Option<GvarGlyph>], axes: u16) -> Vec<u8> {
    let mut data = Vec::new();
    let mut offsets = Vec::new();
    for glyph in glyphs {
        push_u32(&mut offsets, u32::try_from(data.len()).unwrap());
        if let Some(glyph) = glyph {
            data.extend(glyph_variation_data(glyph, axes));
        }
    }
    push_u32(&mut offsets, u32::try_from(data.len()).unwrap());
    let data_offset = 20 + u32::try_from(offsets.len()).unwrap();

    let mut t = Vec::new();
    push_u32(&mut t, 0x0001_0000);
    push_u16(&mut t, axes);
    push_u16(&mut t, 0); // sharedTupleCount
    push_u32(&mut t, data_offset); // sharedTuplesOffset (empty)
    push_u16(&mut t, u16::try_from(glyphs.len()).unwrap());
    push_u16(&mut t, 1); // long offsets
    push_u32(&mut t, data_offset);
    t.extend(offsets);
    t.extend(data);
    t
}

/// An `HVAR` table whose only `ItemVariationData` references `regions`
/// region indices (one axis, one region, one delta-set row).
pub fn hvar_table(regions: u16) -> Vec<u8> {
    let mut t = Vec::new();
    push_u32(&mut t, 0x0001_0000);
    push_u32(&mut t, 20); // itemVariationStoreOffset
    push_u32(&mut t, 0); // advanceWidthMappingOffset
    push_u32(&mut t, 0); // lsbMappingOffset
    push_u32(&mut t, 0); // rsbMappingOffset
    // ItemVariationStore.
    push_u16(&mut t, 1); // format
    push_u32(&mut t, 12); // variationRegionListOffset
    push_u16(&mut t, 1); // itemVariationDataCount
    push_u32(&mut t, 22); // itemVariationDataOffsets[0]
    push_u16(&mut t, 1); // axisCount
    push_u16(&mut t, 1); // regionCount
    for _ in 0..3 {
        push_i16(&mut t, 0); // start, peak, end
    }
    // ItemVariationData.
    push_u16(&mut t, 1); // itemCount
    push_u16(&mut t, 0); // wordDeltaCount
    push_u16(&mut t, regions);
    t.extend(std::iter::repeat_n(0u8, 2 * usize::from(regions))); // indices
    t.extend(std::iter::repeat_n(0u8, usize::from(regions))); // one row of i8
    t
}
