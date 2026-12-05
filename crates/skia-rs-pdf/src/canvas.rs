//! PDF canvas for drawing.

use crate::document::PdfError;
use crate::font::{PdfFontManager, PdfFontType, StandardFont};
use crate::image::PdfImageManager;
use crate::syntax::{all_finite, push_op};
use crate::transparency::{ExtGraphicsState, PdfBlendMode, TransparencyManager};
use skia_rs_core::cast::round_to_i32;
use skia_rs_core::{Color, Matrix, Point, Rect, Scalar};
use skia_rs_paint::{Paint, StrokeCap, StrokeJoin, Style};
use skia_rs_path::{Path, PathElement};
use std::collections::BTreeSet;
use std::fmt::Write as _;

/// Page dimension substituted for a non-finite or non-positive width or
/// height (see [`PdfCanvas::new`]).
const FALLBACK_PAGE_DIMENSION: Scalar = 1.0;

/// A canvas that generates PDF content streams.
///
/// The canvas holds `&mut` references to the document-level
/// [`PdfFontManager`], [`PdfImageManager`] and [`TransparencyManager`].
/// Every time the canvas emits a `Tf`, `Do` or `gs` operator it registers
/// the corresponding resource with the manager and remembers its index in
/// one of the `used_*` sets so that `PdfDocument::write_to` can build a
/// correct per-page `/Resources` dictionary.
///
/// # Non-finite input
///
/// `NaN` and infinities are not PDF numbers. Any drawing or state call whose
/// coordinates, sizes or matrix contain a non-finite value is ignored
/// entirely rather than written to the content stream.
pub struct PdfCanvas<'a> {
    /// Page width.
    width: Scalar,
    /// Page height.
    height: Scalar,
    /// Object ID (reserved at `begin_page`; filled in when the page is written).
    object_id: u32,
    /// Content stream.
    content: Vec<u8>,
    /// Graphics state stack.
    state_stack: Vec<GraphicsState>,
    /// Shared font manager.
    fonts: &'a mut PdfFontManager,
    /// Shared image manager.
    images: &'a mut PdfImageManager,
    /// Shared transparency manager.
    transparency: &'a mut TransparencyManager,
    /// Set of font indices referenced by this page.
    used_fonts: BTreeSet<usize>,
    /// Set of image indices referenced by this page.
    used_images: BTreeSet<usize>,
    /// Set of `ExtGState` indices referenced by this page.
    used_ext_gstates: BTreeSet<usize>,
    /// Currently selected font index (for `draw_text` without an explicit font).
    current_font: Option<usize>,
}

/// Graphics state.
///
/// Mirrors the parts of the PDF graphics state this canvas sets, so that
/// `q`/`Q` and the transparency parameters (which persist across drawing
/// operators until changed) can be tracked instead of leaking from one draw
/// call into the next.
#[derive(Clone)]
struct GraphicsState {
    /// Current transformation matrix.
    matrix: Matrix,
    /// Current color.
    color: Color,
    /// Line width.
    line_width: Scalar,
    /// Line cap style in effect (`J` operand: 0 butt, 1 round, 2 square).
    line_cap: u8,
    /// Line join style in effect (`j` operand: 0 miter, 1 round, 2 bevel).
    line_join: u8,
    /// Miter limit in effect (`M` operand).
    miter_limit: Scalar,
    /// Canvas-level alpha set via [`PdfCanvas::set_alpha`]; multiplied with
    /// each paint's own alpha.
    user_alpha: Scalar,
    /// Canvas-level blend mode set via [`PdfCanvas::set_blend_mode`]; used
    /// whenever a paint's own blend mode is the default.
    user_blend: PdfBlendMode,
    /// Alpha currently in effect in the content stream, in thousandths.
    applied_alpha: i32,
    /// Blend mode currently in effect in the content stream.
    applied_blend: PdfBlendMode,
}

impl Default for GraphicsState {
    fn default() -> Self {
        Self {
            matrix: Matrix::IDENTITY,
            color: Color::BLACK,
            line_width: 1.0,
            line_cap: 0,
            line_join: 0,
            miter_limit: 10.0,
            user_alpha: 1.0,
            user_blend: PdfBlendMode::Normal,
            applied_alpha: alpha_key(1.0),
            applied_blend: PdfBlendMode::Normal,
        }
    }
}

/// `GraphicsState::applied_alpha` value meaning "not known": it equals no
/// [`alpha_key`], so the next drawing operation always selects a complete
/// `ExtGState`.
const UNKNOWN_ALPHA: i32 = -1;

/// Quantise an alpha to thousandths — the precision `ExtGState` dictionaries
/// are written with — for change detection.
fn alpha_key(alpha: Scalar) -> i32 {
    round_to_i32(alpha * 1000.0)
}

/// Replace a non-finite or non-positive page dimension.
pub(crate) fn sanitize_page_dimension(value: Scalar) -> Scalar {
    if value.is_finite() && value > 0.0 {
        value
    } else {
        FALLBACK_PAGE_DIMENSION
    }
}

/// Emitted content and per-page resources produced by a [`PdfCanvas`].
///
/// Returned by [`PdfCanvas::finish`]; consumed by
/// [`crate::PdfDocument::end_page`].
pub struct PageContent {
    /// Page width.
    pub width: Scalar,
    /// Page height.
    pub height: Scalar,
    /// Reserved object id for the page object.
    pub object_id: u32,
    /// Raw content-stream bytes.
    pub content: Vec<u8>,
    /// Font manager indices referenced from this page.
    pub used_fonts: Vec<usize>,
    /// Image manager indices referenced from this page.
    pub used_images: Vec<usize>,
    /// `ExtGState` manager indices referenced from this page.
    pub used_ext_gstates: Vec<usize>,
}

impl<'a> PdfCanvas<'a> {
    /// Create a new PDF canvas.
    ///
    /// Called by [`crate::PdfDocument::begin_page`]; external callers should
    /// prefer that entry point.
    ///
    /// A `width` or `height` that is non-finite, zero or negative cannot be
    /// written as a `/MediaBox`; it is replaced by 1 point.
    pub fn new(
        width: Scalar,
        height: Scalar,
        object_id: u32,
        fonts: &'a mut PdfFontManager,
        images: &'a mut PdfImageManager,
        transparency: &'a mut TransparencyManager,
    ) -> Self {
        let width = sanitize_page_dimension(width);
        let height = sanitize_page_dimension(height);
        let mut canvas = Self {
            width,
            height,
            object_id,
            content: Vec::new(),
            state_stack: vec![GraphicsState::default()],
            fonts,
            images,
            transparency,
            used_fonts: BTreeSet::new(),
            used_images: BTreeSet::new(),
            used_ext_gstates: BTreeSet::new(),
            current_font: None,
        };

        // Set up coordinate system (PDF has origin at bottom-left)
        canvas.op(&[1.0, 0.0, 0.0, -1.0, 0.0, height], "cm");

        canvas
    }

    /// Get the width.
    #[must_use]
    pub const fn width(&self) -> Scalar {
        self.width
    }

    /// Get the height.
    #[must_use]
    pub const fn height(&self) -> Scalar {
        self.height
    }

    /// Get the object ID.
    #[must_use]
    pub const fn object_id(&self) -> u32 {
        self.object_id
    }

    /// Select a font for subsequent [`draw_text`](Self::draw_text) calls.
    ///
    /// `index` must be a valid index into the document's font manager. An
    /// index that names no registered font is ignored: the current font is
    /// left unchanged and nothing is recorded for the page, so a bad index
    /// can neither panic nor produce a `Tf` for a missing resource. (Use
    /// [`draw_text_with_font`](Self::draw_text_with_font) to get an error
    /// for an unknown index.)
    pub fn set_font(&mut self, index: usize) {
        if self.fonts.get(index).is_none() {
            return;
        }
        self.used_fonts.insert(index);
        self.current_font = Some(index);
    }

    /// Register a standard font and select it as the current font.
    ///
    /// Returns the manager index — reuse it with [`set_font`](Self::set_font)
    /// or pass it to [`draw_text_with_font`](Self::draw_text_with_font).
    pub fn use_standard_font(&mut self, font: StandardFont) -> usize {
        let idx = self.fonts.register_standard(font);
        self.set_font(idx);
        idx
    }

    /// Finish this canvas, returning the page content and used-resource sets.
    ///
    /// Any [`save`](Self::save) without a matching
    /// [`restore`](Self::restore) is closed here, so the content stream
    /// always has balanced `q`/`Q` operators (PDF 32000-1 §8.4.2).
    #[must_use]
    pub fn finish(mut self) -> PageContent {
        while self.state_stack.len() > 1 {
            self.state_stack.pop();
            self.write_op("Q\n");
        }
        PageContent {
            width: self.width,
            height: self.height,
            object_id: self.object_id,
            content: self.content,
            used_fonts: self.used_fonts.into_iter().collect(),
            used_images: self.used_images.into_iter().collect(),
            used_ext_gstates: self.used_ext_gstates.into_iter().collect(),
        }
    }

    /// Write a PDF operation.
    fn write_op(&mut self, op: &str) {
        self.content.extend_from_slice(op.as_bytes());
    }

    /// Write `operands operator\n`, formatting every operand as a PDF number.
    fn op(&mut self, operands: &[Scalar], operator: &str) {
        let mut line = String::new();
        push_op(&mut line, operands, operator);
        self.write_op(&line);
    }

    /// Get current state.
    fn state(&self) -> &GraphicsState {
        self.state_stack.last().unwrap()
    }

    /// Get mutable current state.
    fn state_mut(&mut self) -> &mut GraphicsState {
        self.state_stack.last_mut().unwrap()
    }

    /// Save graphics state.
    pub fn save(&mut self) {
        let state = self.state().clone();
        self.state_stack.push(state);
        self.write_op("q\n");
    }

    /// Restore graphics state.
    pub fn restore(&mut self) {
        if self.state_stack.len() > 1 {
            self.state_stack.pop();
            self.write_op("Q\n");
        }
    }

    /// Apply a transform.
    ///
    /// Only the affine part of `matrix` is representable in a PDF `cm`
    /// operator; any perspective row is ignored. A matrix with non-finite
    /// affine entries is ignored entirely.
    pub fn concat(&mut self, matrix: &Matrix) {
        let m = &matrix.values;
        let operands = [m[0], m[3], m[1], m[4], m[2], m[5]];
        if !all_finite(&operands) {
            return;
        }
        self.state_mut().matrix = self.state().matrix.concat(matrix);
        self.op(&operands, "cm");
    }

    /// Translate.
    pub fn translate(&mut self, dx: Scalar, dy: Scalar) {
        self.concat(&Matrix::translate(dx, dy));
    }

    /// Scale.
    pub fn scale(&mut self, sx: Scalar, sy: Scalar) {
        self.concat(&Matrix::scale(sx, sy));
    }

    /// Rotate (degrees).
    pub fn rotate(&mut self, degrees: Scalar) {
        let radians = degrees.to_radians();
        self.concat(&Matrix::rotate(radians));
    }

    /// Set the fill color.
    pub fn set_fill_color(&mut self, color: Color) {
        let r = f32::from(color.red()) / 255.0;
        let g = f32::from(color.green()) / 255.0;
        let b = f32::from(color.blue()) / 255.0;
        self.state_mut().color = color;
        self.write_op(&format!("{r:.3} {g:.3} {b:.3} rg\n"));
    }

    /// Set the stroke color.
    pub fn set_stroke_color(&mut self, color: Color) {
        let r = f32::from(color.red()) / 255.0;
        let g = f32::from(color.green()) / 255.0;
        let b = f32::from(color.blue()) / 255.0;
        self.write_op(&format!("{r:.3} {g:.3} {b:.3} RG\n"));
    }

    /// Set the line width.
    ///
    /// A non-finite or negative width is ignored.
    pub fn set_line_width(&mut self, width: Scalar) {
        if !width.is_finite() || width < 0.0 {
            return;
        }
        self.state_mut().line_width = width;
        self.op(&[width], "w");
    }

    /// Draw a rectangle.
    pub fn draw_rect(&mut self, rect: &Rect, paint: &Paint) {
        let operands = [rect.left, rect.top, rect.width(), rect.height()];
        if !all_finite(&operands) {
            return;
        }
        self.apply_paint(paint);
        self.op(&operands, "re");
        // A single non-self-intersecting rectangle fills identically under
        // nonzero-winding and even-odd, so the plain operators are fine.
        self.stroke_or_fill(paint, false);
    }

    /// Draw a line.
    ///
    /// A line has no interior, so it is always stroked with the paint's
    /// colour and stroke width, whatever the paint's [`Style`] — matching
    /// `SkCanvas::drawLine`.
    pub fn draw_line(&mut self, p0: Point, p1: Point, paint: &Paint) {
        if !all_finite(&[p0.x, p0.y, p1.x, p1.y]) {
            return;
        }
        let color = paint.color32();
        self.set_stroke_color(color);
        self.set_stroke_geometry(paint);
        self.sync_transparency(paint);
        self.op(&[p0.x, p0.y], "m");
        self.op(&[p1.x, p1.y], "l");
        self.write_op("S\n");
    }

    /// Draw a circle.
    pub fn draw_circle(&mut self, center: Point, radius: Scalar, paint: &Paint) {
        if !all_finite(&[center.x, center.y, radius]) {
            return;
        }
        // Approximate circle with bezier curves
        let k = radius * 0.552_284_8; // Magic constant for circle approximation
        let (cx, cy) = (center.x, center.y);

        self.apply_paint(paint);
        self.op(&[cx + radius, cy], "m");

        // Four quadrants
        self.op(
            &[cx + radius, cy + k, cx + k, cy + radius, cx, cy + radius],
            "c",
        );
        self.op(
            &[cx - k, cy + radius, cx - radius, cy + k, cx - radius, cy],
            "c",
        );
        self.op(
            &[cx - radius, cy - k, cx - k, cy - radius, cx, cy - radius],
            "c",
        );
        self.op(
            &[cx + k, cy - radius, cx + radius, cy - k, cx + radius, cy],
            "c",
        );

        // A circle approximation is a single non-self-intersecting loop.
        self.stroke_or_fill(paint, false);
    }

    /// Draw a path.
    ///
    /// An empty path, or one containing a non-finite coordinate or conic
    /// weight, draws nothing. Inverse fill types are painted as their
    /// non-inverse counterparts.
    pub fn draw_path(&mut self, path: &Path, paint: &Paint) {
        let elements: Vec<PathElement> = path.into_iter().collect();
        if elements.is_empty() || !elements.iter().all(element_is_finite) {
            // Nothing to construct: emitting a paint operator with no
            // current path is not valid content.
            return;
        }

        self.apply_paint(paint);

        let mut current = Point::zero();
        // Subpath start — used to correctly advance `current` on Close.
        let mut subpath_start = Point::zero();
        // PDF requires every subpath to begin with `m`; a path segment with
        // no current point gets an implicit move to the origin.
        let mut has_current = false;

        for element in elements {
            if !has_current && !matches!(element, PathElement::Move(_) | PathElement::Close) {
                self.op(&[0.0, 0.0], "m");
                has_current = true;
            }
            match element {
                PathElement::Move(p) => {
                    self.op(&[p.x, p.y], "m");
                    current = p;
                    subpath_start = p;
                    has_current = true;
                }
                PathElement::Line(p) => {
                    self.op(&[p.x, p.y], "l");
                    current = p;
                }
                PathElement::Quad(ctrl, end) => {
                    // Convert quadratic to cubic
                    let c1 = Point::new(
                        (2.0_f32 / 3.0).mul_add(ctrl.x - current.x, current.x),
                        (2.0_f32 / 3.0).mul_add(ctrl.y - current.y, current.y),
                    );
                    let c2 = Point::new(
                        (2.0_f32 / 3.0).mul_add(ctrl.x - end.x, end.x),
                        (2.0_f32 / 3.0).mul_add(ctrl.y - end.y, end.y),
                    );
                    self.op(&[c1.x, c1.y, c2.x, c2.y, end.x, end.y], "c");
                    current = end;
                }
                PathElement::Conic(ctrl, end, w) => {
                    // A rational quadratic cannot be expressed exactly as a
                    // cubic Bezier, so flatten to line segments using
                    // skia-rs-path's adaptive conic flattener. Using `l`
                    // ops keeps the result visually correct for any weight.
                    let mut points = Vec::new();
                    skia_rs_path::flatten::flatten_conic_adaptive(
                        &mut points,
                        current,
                        ctrl,
                        end,
                        w,
                        0.25, // 0.25 pt tolerance
                    );
                    for p in points {
                        if all_finite(&[p.x, p.y]) {
                            self.op(&[p.x, p.y], "l");
                        }
                    }
                    current = end;
                }
                PathElement::Cubic(c1, c2, end) => {
                    self.op(&[c1.x, c1.y, c2.x, c2.y, end.x, end.y], "c");
                    current = end;
                }
                PathElement::Close => {
                    if has_current {
                        self.write_op("h\n");
                    }
                    current = subpath_start;
                }
            }
        }

        if !has_current {
            // Only `Close` verbs: there is still no path to paint.
            return;
        }

        // PDF 32000-1 table 51/60/92: `f*`/`B*`/`W*` select the even-odd
        // fill rule instead of the default nonzero-winding operators.
        let even_odd = matches!(
            path.fill_type(),
            skia_rs_path::FillType::EvenOdd | skia_rs_path::FillType::InverseEvenOdd
        );
        self.stroke_or_fill(paint, even_odd);
    }

    /// Draw text using the currently selected font (see [`set_font`](Self::set_font)).
    ///
    /// Returns `Err(PdfError::Unsupported)` if no font is selected; use
    /// [`draw_text_with_font`](Self::draw_text_with_font) to provide one explicitly.
    ///
    /// # Errors
    ///
    /// Returns `Err(PdfError::Unsupported)` if no font is currently
    /// selected, or if the selected font is a Type0/CID font (see
    /// [`draw_text_with_font`](Self::draw_text_with_font)).
    pub fn draw_text(
        &mut self,
        text: &str,
        x: Scalar,
        y: Scalar,
        font_size: Scalar,
        paint: &Paint,
    ) -> Result<(), PdfError> {
        let font_idx = self.current_font.ok_or_else(|| {
            PdfError::Unsupported(
                "draw_text requires a font: call set_font or use_standard_font first".to_string(),
            )
        })?;
        self.draw_text_with_font(text, x, y, font_size, font_idx, paint)
    }

    /// Draw text with an explicit font.
    ///
    /// The paint's [`Style`] selects the PDF text rendering mode: `Fill`
    /// fills the glyphs, `Stroke` outlines them, `StrokeAndFill` does both.
    /// Characters the font's single-byte encoding cannot represent are
    /// drawn as `?`. A non-finite position or font size draws nothing.
    ///
    /// # Errors
    ///
    /// Returns `Err(PdfError::Unsupported)` if `font_idx` does not name a
    /// font in this canvas's font manager, or if it names a Type0/CID font
    /// (registered via [`PdfFontManager::register_truetype_cid`]): live
    /// per-glyph CID text drawing is not yet implemented (see below).
    pub fn draw_text_with_font(
        &mut self,
        text: &str,
        x: Scalar,
        y: Scalar,
        font_size: Scalar,
        font_idx: usize,
        paint: &Paint,
    ) -> Result<(), PdfError> {
        // An unknown index must fail here: recording it would emit a `Tf`
        // for a font resource that `PdfDocument::write_to` cannot resolve.
        let Some(font) = self.fonts.get(font_idx) else {
            return Err(PdfError::Unsupported(format!(
                "draw_text_with_font: font index {font_idx} is out of range"
            )));
        };

        // Type0/CID fonts (see `PdfFontManager::register_truetype_cid`) are
        // emitted with `/Encoding /Identity-H`, which readers interpret as
        // a stream of 2-byte CIDs. This canvas does not yet resolve
        // per-glyph CIDs at draw time (that requires shaping text into
        // glyph ids and emitting 2-byte codes, plus a CID-keyed
        // ToUnicode CMap) — only the simple-font WinAnsi path below is
        // implemented. Silently falling through would emit 1-byte WinAnsi
        // codes against a 2-byte encoding, which readers decode as
        // garbage glyphs. Fail closed instead of producing a corrupt PDF;
        // the `/DescendantFonts` structure can still be registered and
        // emitted (see `PdfFontManager::register_truetype_cid` and
        // `PdfDocument::write_to`) even though live text can't yet be
        // drawn through it.
        if matches!(
            font.font_type,
            PdfFontType::Type0 | PdfFontType::OpenTypeCff
        ) {
            return Err(PdfError::Unsupported(format!(
                "draw_text_with_font: font {font_idx} is a Type0/CID font (registered via \
                 register_truetype_cid, encoded /Identity-H); live per-glyph CID text \
                 drawing is not yet implemented, so drawing through this font would \
                 silently emit invalid 1-byte codes against a 2-byte CID encoding. \
                 Register the text as a simple TrueType font \
                 (PdfFontManager::register_truetype) instead."
            )));
        }

        if !all_finite(&[x, y, font_size]) {
            return Ok(());
        }

        self.used_fonts.insert(font_idx);

        // Encode the text. Simple (Type1/TrueType) fonts index into a
        // single-byte encoding (WinAnsiEncoding for everything but Symbol/
        // ZapfDingbats), so the content-stream string must contain
        // single-byte WinAnsi codes — never a UTF-16BE hex string, which is
        // only meaningful against a Type0/CID font's Encoding CMap. ASCII
        // is passed through unchanged; other characters map to their
        // WinAnsi byte where possible and fall back to `?` otherwise, since
        // this canvas does not yet support switching a run to a Type0 font.
        //
        // The character recorded against the font is the one that actually
        // ends up in the content stream (so the `?` fallback keeps its
        // glyph through subsetting and its ToUnicode entry).
        let mut bytes: Vec<u8> = Vec::with_capacity(text.len());
        let mut emitted: Vec<char> = Vec::with_capacity(text.len());
        for c in text.chars() {
            let byte = if c.is_ascii() {
                u8::try_from(u32::from(c)).ok()
            } else {
                winansi_byte(c)
            };
            if let Some(b) = byte {
                bytes.push(b);
                emitted.push(c);
            } else {
                bytes.push(b'?');
                emitted.push('?');
            }
        }
        if let Some(font) = self.fonts.get_mut(font_idx) {
            for ch in emitted {
                font.record_char(ch);
            }
        }

        self.apply_paint(paint);
        self.write_op("BT\n");
        self.write_op(&format!("/F{} ", font_idx + 1));
        self.op(&[font_size], "Tf");
        // The text rendering mode is part of the graphics state and
        // survives `ET`, so it is set explicitly for every text object.
        let render_mode = match paint.style() {
            Style::Fill => "0 Tr\n",
            Style::Stroke => "1 Tr\n",
            Style::StrokeAndFill => "2 Tr\n",
        };
        self.write_op(render_mode);
        // The page CTM includes a `1 0 0 -1 0 height` y-flip (see `new`) so
        // that callers can draw in a top-left-origin, y-down space. Glyph
        // outlines in a Type1/TrueType font are defined upright in that
        // same flipped space, so without compensation they render mirrored
        // upside-down. Per upstream `SkPDFDevice::GlyphPositioner`
        // (`skia/src/pdf/SkPDFDevice.cpp`), the fix is to set the text
        // matrix to `1 0 skew -1 x y Tm` — the `-1` in `d` cancels the
        // outer y-flip. We don't support italic skew synthesis here, so
        // skew is always 0.
        self.op(&[1.0, 0.0, 0.0, -1.0, x, y], "Tm");

        self.write_literal_bytes(&escape_pdf_bytes(&bytes));
        self.write_op(" Tj\n");
        self.write_op("ET\n");
        Ok(())
    }

    /// Write a PDF literal string `(...)` from already-escaped raw bytes.
    ///
    /// Used for WinAnsi-encoded text, where the bytes are not necessarily
    /// valid UTF-8 and so can't go through [`write_op`](Self::write_op)'s
    /// `&str` interface.
    fn write_literal_bytes(&mut self, escaped: &[u8]) {
        self.content.push(b'(');
        self.content.extend_from_slice(escaped);
        self.content.push(b')');
    }

    /// Draw a PDF image registered with the document's image manager.
    ///
    /// The image is scaled to fill the destination rectangle whose top-left
    /// corner is `(x, y)` and whose size is `w` x `h` user-space units
    /// (1 unit == 1/72 inch), with the raster's top row at the top.
    ///
    /// A zero-sized image (see [`crate::PdfImage::is_zero_sized`]), a
    /// non-finite destination rectangle, or an `image_idx` that names no
    /// image registered with the document's image manager draws nothing.
    pub fn draw_image(&mut self, image_idx: usize, x: Scalar, y: Scalar, w: Scalar, h: Scalar) {
        let Some(image) = self.images.get(image_idx) else {
            return;
        };
        if image.is_zero_sized() || !all_finite(&[x, y, w, h]) {
            return;
        }
        self.used_images.insert(image_idx);

        // Images carry no paint; make sure transparency left over from an
        // earlier draw call does not apply to them.
        self.sync_transparency_values(1.0, None);

        // Image XObjects are painted onto the unit square (0,0)-(1,1) with
        // sample row 0 (the top of the raster) conventionally placed at
        // v=1. Composing that directly with a naive `w 0 0 h x y cm` places
        // row 0 at the *bottom* of the destination rect, flipping the
        // image vertically. Upstream SkPDFDevice::internalDrawImageRect
        // (`skia/src/pdf/SkPDFDevice.cpp`) counters this with
        // `setScale(1,-1); postTranslate(0,1)` before scaling to the
        // destination size and translating into place; folding that
        // through algebraically for a `(x, y, w, h)` top-left destination
        // rect yields `w 0 0 -h x (y+h) cm`.
        self.write_op("q\n");
        self.op(&[w, 0.0, 0.0, -h, x, y + h], "cm");
        self.write_op(&format!("/Im{} Do\n", image_idx + 1));
        self.write_op("Q\n");
    }

    /// Set the canvas-level alpha for subsequent drawing via an `ExtGState`.
    ///
    /// `alpha` is clamped to `[0, 1]` (a non-finite value is treated as
    /// opaque). It is multiplied with the alpha of every paint drawn
    /// afterwards and stays in force until changed or until the enclosing
    /// [`save`](Self::save) is restored. Emits a `/GS<n> gs` operator and
    /// registers the state with the document's transparency manager.
    pub fn set_alpha(&mut self, alpha: Scalar) {
        let a = if alpha.is_finite() {
            alpha.clamp(0.0, 1.0)
        } else {
            1.0
        };
        let idx = self.transparency.get_or_create_alpha_state(a);
        self.used_ext_gstates.insert(idx);
        self.write_op(&format!("/GS{} gs\n", idx + 1));
        let state = self.state_mut();
        state.user_alpha = a;
        state.applied_alpha = alpha_key(a);
    }

    /// Set the canvas-level blend mode for subsequent drawing via an
    /// `ExtGState`.
    ///
    /// It applies to every paint whose own blend mode is the default
    /// (`SrcOver`) and stays in force until changed or until the enclosing
    /// [`save`](Self::save) is restored.
    pub fn set_blend_mode(&mut self, mode: PdfBlendMode) {
        let idx = self.transparency.get_or_create_blend_state(mode);
        self.used_ext_gstates.insert(idx);
        self.write_op(&format!("/GS{} gs\n", idx + 1));
        let state = self.state_mut();
        state.user_blend = mode;
        state.applied_blend = mode;
    }

    /// Apply an `ExtGState` registered with the document's
    /// [`TransparencyManager`] (for example one carrying a soft mask — see
    /// [`ExtGraphicsState::set_soft_mask`]).
    ///
    /// Any alpha or blend mode the state carries becomes the canvas-level
    /// alpha / blend mode, exactly as if set through
    /// [`set_alpha`](Self::set_alpha) / [`set_blend_mode`](Self::set_blend_mode).
    /// A state that sets only one of the fill / stroke alphas (or two
    /// different ones) leaves the two out of step; the next drawing
    /// operation then selects a complete state again, so neither alpha is
    /// left over from before.
    /// Returns `false` (and emits nothing) if `index` names no state.
    pub fn use_ext_gstate(&mut self, index: usize) -> bool {
        let Some(gs) = self.transparency.ext_gstates().get(index) else {
            return false;
        };
        let alpha = gs.fill_alpha.or(gs.stroke_alpha);
        let uniform = match (gs.fill_alpha, gs.stroke_alpha) {
            (Some(fill), Some(stroke)) => alpha_key(fill) == alpha_key(stroke),
            _ => false,
        };
        let blend = gs.blend_mode;
        self.used_ext_gstates.insert(index);
        self.write_op(&format!("/GS{} gs\n", index + 1));
        let state = self.state_mut();
        if let Some(a) = alpha {
            let a = if a.is_finite() {
                a.clamp(0.0, 1.0)
            } else {
                1.0
            };
            state.user_alpha = a;
            // The tracker holds one alpha for both `/ca` and `/CA`; when the
            // state did not set them to the same value it no longer knows
            // what is in effect.
            state.applied_alpha = if uniform { alpha_key(a) } else { UNKNOWN_ALPHA };
        }
        if let Some(mode) = blend {
            state.user_blend = mode;
            state.applied_blend = mode;
        }
        true
    }

    /// Apply paint settings.
    fn apply_paint(&mut self, paint: &Paint) {
        let color = paint.color32();

        match paint.style() {
            Style::Fill => self.set_fill_color(color),
            Style::Stroke => {
                self.set_stroke_color(color);
                self.set_stroke_geometry(paint);
            }
            Style::StrokeAndFill => {
                self.set_fill_color(color);
                self.set_stroke_color(color);
                self.set_stroke_geometry(paint);
            }
        }

        self.sync_transparency(paint);
    }

    /// Bring the content stream's alpha / blend mode in line with `paint`.
    ///
    /// The alpha is read from the paint's colour (`rg`/`RG` carry no alpha,
    /// so it has to travel through `/ca` `/CA`).
    /// Emit the stroke geometry of `paint`: line width (`w`), line cap
    /// (`J`), line join (`j`) and miter limit (`M`).
    ///
    /// Cap, join and miter limit are only written when they differ from
    /// what is already in effect in the current graphics state (which
    /// starts at the PDF defaults: butt caps, miter joins, limit 10), so
    /// repeated strokes with the same paint do not repeat the operators.
    /// A miter limit PDF cannot express (non-finite or below 1) is left
    /// unchanged.
    fn set_stroke_geometry(&mut self, paint: &Paint) {
        self.set_line_width(paint.stroke_width());

        let cap = match paint.stroke_cap() {
            StrokeCap::Butt => 0u8,
            StrokeCap::Round => 1,
            StrokeCap::Square => 2,
        };
        if cap != self.state().line_cap {
            self.state_mut().line_cap = cap;
            self.write_op(&format!("{cap} J\n"));
        }

        let join = match paint.stroke_join() {
            StrokeJoin::Miter => 0u8,
            StrokeJoin::Round => 1,
            StrokeJoin::Bevel => 2,
        };
        if join != self.state().line_join {
            self.state_mut().line_join = join;
            self.write_op(&format!("{join} j\n"));
        }

        let miter = paint.stroke_miter();
        if miter.is_finite()
            && miter >= 1.0
            && miter.to_bits() != self.state().miter_limit.to_bits()
        {
            self.state_mut().miter_limit = miter;
            self.op(&[miter], "M");
        }
    }

    fn sync_transparency(&mut self, paint: &Paint) {
        let alpha = Scalar::from(paint.color32().alpha()) / 255.0;
        let blend = PdfBlendMode::from_skia_blend_mode(paint.blend_mode());
        self.sync_transparency_values(alpha, blend);
    }

    /// Emit a `gs` operator iff the alpha / blend mode wanted for the next
    /// drawing operator differs from what is currently in effect.
    ///
    /// The PDF graphics state keeps `/ca`, `/CA` and `/BM` until they are
    /// changed, so a translucent or blended draw must be followed by an
    /// explicit reset before an opaque one — tracking the applied values
    /// (per `q`/`Q` level) is what stops them leaking between draw calls.
    /// Blend modes with no PDF equivalent (`None`) fall back to the
    /// canvas-level mode.
    fn sync_transparency_values(&mut self, paint_alpha: Scalar, paint_blend: Option<PdfBlendMode>) {
        let state = self.state();
        let alpha = (state.user_alpha * paint_alpha).clamp(0.0, 1.0);
        let blend = match paint_blend {
            Some(mode) if mode != PdfBlendMode::Normal => mode,
            _ => state.user_blend,
        };
        let key = alpha_key(alpha);
        if key == state.applied_alpha && blend == state.applied_blend {
            return;
        }

        // Always a complete state (alpha *and* blend mode), so selecting it
        // fully replaces whatever a previous draw left behind.
        let gs = ExtGraphicsState {
            fill_alpha: Some(alpha),
            stroke_alpha: Some(alpha),
            blend_mode: Some(blend),
            ..Default::default()
        };
        let idx = self.transparency.add_ext_gstate(gs);
        self.used_ext_gstates.insert(idx);
        self.write_op(&format!("/GS{} gs\n", idx + 1));

        let state = self.state_mut();
        state.applied_alpha = key;
        state.applied_blend = blend;
    }

    /// Write stroke or fill operator.
    ///
    /// `even_odd` selects the `f*`/`B*` even-odd variants (PDF 32000-1
    /// §8.5.3) instead of the default nonzero-winding `f`/`B`. Stroke-only
    /// painting (`S`) has no fill rule and is unaffected.
    fn stroke_or_fill(&mut self, paint: &Paint, even_odd: bool) {
        match (paint.style(), even_odd) {
            (Style::Fill, false) => self.write_op("f\n"),
            (Style::Fill, true) => self.write_op("f*\n"),
            (Style::Stroke, _) => self.write_op("S\n"),
            (Style::StrokeAndFill, false) => self.write_op("B\n"),
            (Style::StrokeAndFill, true) => self.write_op("B*\n"),
        }
    }
}

/// Whether every coordinate (and conic weight) of a path element is finite.
fn element_is_finite(element: &PathElement) -> bool {
    match *element {
        PathElement::Move(p) | PathElement::Line(p) => all_finite(&[p.x, p.y]),
        PathElement::Quad(a, b) => all_finite(&[a.x, a.y, b.x, b.y]),
        PathElement::Conic(a, b, w) => all_finite(&[a.x, a.y, b.x, b.y, w]) && w > 0.0,
        PathElement::Cubic(a, b, c) => all_finite(&[a.x, a.y, b.x, b.y, c.x, c.y]),
        PathElement::Close => true,
    }
}

/// Escape special characters in a PDF literal string.
///
/// Handles `(`, `)`, `\\`, and non-printable bytes (mapped to octal
/// escapes `\ddd`). Newlines and carriage returns get their dedicated
/// escapes `\n` / `\r` so editors don't rewrap them.
#[must_use]
pub fn escape_pdf_string(s: &str) -> String {
    let mut result = String::new();
    for c in s.chars() {
        match c {
            '(' => result.push_str("\\("),
            ')' => result.push_str("\\)"),
            '\\' => result.push_str("\\\\"),
            '\n' => result.push_str("\\n"),
            '\r' => result.push_str("\\r"),
            '\t' => result.push_str("\\t"),
            '\x08' => result.push_str("\\b"),
            '\x0C' => result.push_str("\\f"),
            c if (c as u32) < 0x20 || (c as u32) == 0x7F => {
                // Non-printable: octal escape for each UTF-8 byte.
                let mut buf = [0u8; 4];
                for &byte in c.encode_utf8(&mut buf).as_bytes() {
                    let _ = write!(result, "\\{byte:03o}");
                }
            }
            c => result.push(c),
        }
    }
    result
}

/// Map a Unicode scalar to its single-byte `WinAnsiEncoding` (PDF 32000-1
/// Annex D.2, effectively CP1252) code, if representable.
///
/// Codes `0x20..=0x7E` match ASCII directly; `0xA0..=0xFF` match their
/// Unicode code point (Latin-1 supplement); `0x80..=0x9F` are a fixed
/// CP1252-specific remapping of the C1 control block, spelled out below.
/// Anything else (undefined `WinAnsi` slots, or codepoints outside Latin-1)
/// returns `None`.
#[must_use]
pub fn winansi_byte(c: char) -> Option<u8> {
    match c {
        '\u{20}'..='\u{7E}' | '\u{A0}'..='\u{FF}' => u8::try_from(u32::from(c)).ok(),
        _ => WINANSI_C1
            .iter()
            .find(|&&(_, ch)| ch == c)
            .map(|&(byte, _)| byte),
    }
}

/// Inverse of [`winansi_byte`]: the Unicode scalar a `WinAnsiEncoding` code
/// stands for, or `None` for codes the encoding leaves undefined (the C0
/// controls, `0x7F`, and `0x81`, `0x8D`, `0x8F`, `0x90`, `0x9D`).
#[must_use]
pub fn winansi_char(byte: u8) -> Option<char> {
    match byte {
        0x20..=0x7E | 0xA0..=0xFF => Some(char::from(byte)),
        _ => WINANSI_C1
            .iter()
            .find(|&&(b, _)| b == byte)
            .map(|&(_, ch)| ch),
    }
}

/// The CP1252-specific block of `WinAnsiEncoding`: codes `0x80..=0x9F` and
/// the characters they map to (everything else is identity with Latin-1).
const WINANSI_C1: [(u8, char); 27] = [
    (0x80, '\u{20AC}'), // EURO SIGN
    (0x82, '\u{201A}'), // SINGLE LOW-9 QUOTATION MARK
    (0x83, '\u{0192}'), // LATIN SMALL LETTER F WITH HOOK
    (0x84, '\u{201E}'), // DOUBLE LOW-9 QUOTATION MARK
    (0x85, '\u{2026}'), // HORIZONTAL ELLIPSIS
    (0x86, '\u{2020}'), // DAGGER
    (0x87, '\u{2021}'), // DOUBLE DAGGER
    (0x88, '\u{02C6}'), // MODIFIER LETTER CIRCUMFLEX ACCENT
    (0x89, '\u{2030}'), // PER MILLE SIGN
    (0x8A, '\u{0160}'), // LATIN CAPITAL LETTER S WITH CARON
    (0x8B, '\u{2039}'), // SINGLE LEFT-POINTING ANGLE QUOTATION MARK
    (0x8C, '\u{0152}'), // LATIN CAPITAL LIGATURE OE
    (0x8E, '\u{017D}'), // LATIN CAPITAL LETTER Z WITH CARON
    (0x91, '\u{2018}'), // LEFT SINGLE QUOTATION MARK
    (0x92, '\u{2019}'), // RIGHT SINGLE QUOTATION MARK
    (0x93, '\u{201C}'), // LEFT DOUBLE QUOTATION MARK
    (0x94, '\u{201D}'), // RIGHT DOUBLE QUOTATION MARK
    (0x95, '\u{2022}'), // BULLET
    (0x96, '\u{2013}'), // EN DASH
    (0x97, '\u{2014}'), // EM DASH
    (0x98, '\u{02DC}'), // SMALL TILDE
    (0x99, '\u{2122}'), // TRADE MARK SIGN
    (0x9A, '\u{0161}'), // LATIN SMALL LETTER S WITH CARON
    (0x9B, '\u{203A}'), // SINGLE RIGHT-POINTING ANGLE QUOTATION MARK
    (0x9C, '\u{0153}'), // LATIN SMALL LIGATURE OE
    (0x9E, '\u{017E}'), // LATIN SMALL LETTER Z WITH CARON
    (0x9F, '\u{0178}'), // LATIN CAPITAL LETTER Y WITH DIAERESIS
];

/// Escape special bytes in a PDF literal string given raw (already
/// single-byte-encoded, e.g. `WinAnsi`) bytes.
///
/// Byte-oriented counterpart to [`escape_pdf_string`] for text that is not
/// valid UTF-8 on its own (`WinAnsi` bytes `0x80..=0xFF` don't roundtrip
/// through `char`).
#[must_use]
pub fn escape_pdf_bytes(bytes: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(bytes.len());
    for &b in bytes {
        match b {
            b'(' => out.extend_from_slice(b"\\("),
            b')' => out.extend_from_slice(b"\\)"),
            b'\\' => out.extend_from_slice(b"\\\\"),
            b'\n' => out.extend_from_slice(b"\\n"),
            b'\r' => out.extend_from_slice(b"\\r"),
            b'\t' => out.extend_from_slice(b"\\t"),
            0x08 => out.extend_from_slice(b"\\b"),
            0x0C => out.extend_from_slice(b"\\f"),
            b if b < 0x20 || b == 0x7F => {
                out.extend_from_slice(format!("\\{b:03o}").as_bytes());
            }
            b => out.push(b),
        }
    }
    out
}

/// Encode a UTF-8 string as an uppercase hex UTF-16BE literal with a BOM,
/// for use inside a PDF hex-string `<FEFF...>`.
#[must_use]
pub fn utf16be_hex(s: &str) -> String {
    let mut out = String::with_capacity(4 + s.len() * 4);
    // UTF-16BE BOM
    out.push_str("FEFF");
    for unit in s.encode_utf16() {
        let _ = write!(out, "{unit:04X}");
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::font::PdfFontManager;
    use crate::image::PdfImageManager;
    use crate::transparency::TransparencyManager;

    fn mk_canvas<'a>(
        fonts: &'a mut PdfFontManager,
        images: &'a mut PdfImageManager,
        transparency: &'a mut TransparencyManager,
    ) -> PdfCanvas<'a> {
        PdfCanvas::new(612.0, 792.0, 1, fonts, images, transparency)
    }

    #[test]
    fn test_pdf_canvas_rect() {
        let mut fonts = PdfFontManager::new();
        let mut images = PdfImageManager::new();
        let mut transparency = TransparencyManager::new();
        let mut canvas = mk_canvas(&mut fonts, &mut images, &mut transparency);

        let mut paint = Paint::new();
        paint.set_color32(Color::from_rgb(255, 0, 0));

        canvas.draw_rect(&Rect::from_xywh(100.0, 100.0, 200.0, 150.0), &paint);

        let page = canvas.finish();
        let content = String::from_utf8(page.content).unwrap();
        assert!(content.contains("re"));
        assert!(content.contains('f')); // Fill operator
    }

    #[test]
    fn test_pdf_canvas_save_restore() {
        let mut fonts = PdfFontManager::new();
        let mut images = PdfImageManager::new();
        let mut transparency = TransparencyManager::new();
        let mut canvas = mk_canvas(&mut fonts, &mut images, &mut transparency);

        canvas.save();
        canvas.translate(100.0, 100.0);
        canvas.restore();

        let page = canvas.finish();
        let content = String::from_utf8(page.content).unwrap();
        assert!(content.contains('q')); // Save
        assert!(content.contains('Q')); // Restore
    }

    #[test]
    fn test_canvas_draw_text_registers_font() {
        let mut fonts = PdfFontManager::new();
        let mut images = PdfImageManager::new();
        let mut transparency = TransparencyManager::new();

        let page = {
            let mut canvas = mk_canvas(&mut fonts, &mut images, &mut transparency);
            let f = canvas.use_standard_font(StandardFont::Helvetica);
            assert_eq!(f, 0);

            let paint = Paint::new();
            canvas
                .draw_text("Hello", 72.0, 72.0, 12.0, &paint)
                .expect("draw_text should succeed");

            canvas.finish()
        };

        assert_eq!(page.used_fonts, vec![0]);
        let content = String::from_utf8(page.content).unwrap();
        assert!(content.contains("/F1 12 Tf"));
        // The text matrix must counter the page's outer y-flip CTM, per
        // upstream SkPDFDevice::GlyphPositioner, or glyphs render mirrored.
        assert!(
            content.contains("1 0 0 -1 72 72 Tm"),
            "missing compensating text matrix: {content}"
        );
        assert!(content.contains("(Hello) Tj"));
    }

    #[test]
    fn test_canvas_draw_text_non_ascii_uses_winansi_not_utf16be() {
        let mut fonts = PdfFontManager::new();
        let mut images = PdfImageManager::new();
        let mut transparency = TransparencyManager::new();

        let page = {
            let mut canvas = mk_canvas(&mut fonts, &mut images, &mut transparency);
            canvas.use_standard_font(StandardFont::Helvetica);

            let paint = Paint::new();
            canvas
                .draw_text("héllo", 72.0, 72.0, 12.0, &paint)
                .expect("draw_text should succeed");
            canvas.finish()
        };

        // A simple (Type1) font indexes a single-byte encoding, so 'é' must
        // appear as its WinAnsi byte 0xE9 inside a literal string — never
        // as a UTF-16BE hex string, which only makes sense against a
        // Type0/CID font's CMap encoding.
        let expected: &[u8] = b"(h\xE9llo) Tj";
        assert!(
            page.content.windows(expected.len()).any(|w| w == expected),
            "content missing WinAnsi-encoded literal: {:?}",
            String::from_utf8_lossy(&page.content)
        );
        assert!(
            !page.content.windows(5).any(|w| w == b"<FEFF"),
            "must never emit a UTF-16BE hex string against a simple font"
        );
    }

    #[test]
    fn test_canvas_draw_text_unrepresentable_char_falls_back_without_hex() {
        let mut fonts = PdfFontManager::new();
        let mut images = PdfImageManager::new();
        let mut transparency = TransparencyManager::new();

        let page = {
            let mut canvas = mk_canvas(&mut fonts, &mut images, &mut transparency);
            canvas.use_standard_font(StandardFont::Helvetica);
            let paint = Paint::new();
            // '中' is outside WinAnsiEncoding entirely.
            canvas
                .draw_text("a中b", 72.0, 72.0, 12.0, &paint)
                .expect("draw_text should succeed");
            canvas.finish()
        };

        assert!(
            !page.content.windows(5).any(|w| w == b"<FEFF"),
            "must never emit a UTF-16BE hex string against a simple font"
        );
        assert!(
            page.content.windows(7).any(|w| w == b"(a?b) T"),
            "expected literal fallback: {:?}",
            String::from_utf8_lossy(&page.content)
        );
    }

    #[test]
    fn test_canvas_draw_image_records_use() {
        let mut fonts = PdfFontManager::new();
        let mut images = PdfImageManager::new();
        let mut transparency = TransparencyManager::new();

        // Seed an image.
        let idx = images.add_rgb(4, 4, &[0u8; 4 * 4 * 3]);

        let page = {
            let mut canvas = mk_canvas(&mut fonts, &mut images, &mut transparency);
            canvas.draw_image(idx, 10.0, 20.0, 30.0, 40.0);
            canvas.finish()
        };

        assert_eq!(page.used_images, vec![0]);
        let content = String::from_utf8(page.content).unwrap();
        assert!(content.contains("/Im1 Do"));
        // Counter-flip: `w 0 0 -h x (y+h) cm` per SkPDFDevice's
        // setScale(1,-1)/postTranslate(0,1) unit-square correction, so the
        // raster's top row lands at the top of the destination rect.
        assert!(
            content.contains("30 0 0 -40 10 60 cm"),
            "missing counter-flip cm for image placement: {content}"
        );
    }

    #[test]
    fn test_canvas_draw_path_even_odd_uses_star_operator() {
        use skia_rs_path::{FillType, PathBuilder};

        let mut fonts = PdfFontManager::new();
        let mut images = PdfImageManager::new();
        let mut transparency = TransparencyManager::new();

        let mut builder = PathBuilder::with_fill_type(FillType::EvenOdd);
        builder.move_to(0.0, 0.0);
        builder.line_to(10.0, 0.0);
        builder.line_to(10.0, 10.0);
        builder.close();
        let path = builder.build();

        let page = {
            let mut canvas = mk_canvas(&mut fonts, &mut images, &mut transparency);
            let paint = Paint::new();
            canvas.draw_path(&path, &paint);
            canvas.finish()
        };

        let content = String::from_utf8(page.content).unwrap();
        assert!(
            content.contains("f*\n"),
            "even-odd fill must use f*: {content}"
        );
    }

    #[test]
    fn test_canvas_alpha_paint_emits_gs() {
        let mut fonts = PdfFontManager::new();
        let mut images = PdfImageManager::new();
        let mut transparency = TransparencyManager::new();

        let page = {
            let mut canvas = mk_canvas(&mut fonts, &mut images, &mut transparency);
            let mut paint = Paint::new();
            paint.set_color32(Color::from_argb(128, 255, 0, 0));
            canvas.draw_rect(&Rect::from_xywh(0.0, 0.0, 10.0, 10.0), &paint);
            canvas.finish()
        };

        assert_ne!(page.used_ext_gstates, [] as [usize; 0]);
        let content = String::from_utf8(page.content).unwrap();
        assert!(
            content.contains("/GS1 gs"),
            "content missing ExtGState reference: {content}"
        );
    }

    /// Count non-overlapping occurrences of `needle` in `haystack`.
    fn count(haystack: &str, needle: &str) -> usize {
        haystack.matches(needle).count()
    }

    #[test]
    fn alpha_does_not_leak_into_later_draws() {
        let mut fonts = PdfFontManager::new();
        let mut images = PdfImageManager::new();
        let mut transparency = TransparencyManager::new();

        let page = {
            let mut canvas = mk_canvas(&mut fonts, &mut images, &mut transparency);
            let mut translucent = Paint::new();
            translucent.set_color32(Color::from_argb(128, 255, 0, 0));
            let opaque = Paint::new();
            let rect = Rect::from_xywh(0.0, 0.0, 10.0, 10.0);
            canvas.draw_rect(&rect, &translucent);
            canvas.draw_rect(&rect, &opaque);
            // A second opaque draw needs no further state change.
            canvas.draw_rect(&rect, &opaque);
            canvas.finish()
        };

        let content = String::from_utf8(page.content).unwrap();
        // One `gs` to go translucent, one to go back to opaque.
        assert_eq!(count(&content, " gs\n"), 2, "{content}");
        let states = transparency.ext_gstates();
        assert_eq!(states.len(), 2);
        assert!(states[0].fill_alpha.is_some_and(|a| a < 1.0));
        assert_eq!(states[1].fill_alpha, Some(1.0));
        assert_eq!(states[1].stroke_alpha, Some(1.0));
        assert_eq!(states[1].blend_mode, Some(PdfBlendMode::Normal));
        // The reset is selected before the second rectangle is painted.
        let first_fill = content.find("f\n").unwrap();
        let reset = content.find("/GS2 gs").expect("opaque reset state");
        assert!(reset > first_fill, "{content}");
        assert_eq!(page.used_ext_gstates, vec![0, 1]);
    }

    #[test]
    fn blend_mode_does_not_leak_into_later_draws() {
        let mut fonts = PdfFontManager::new();
        let mut images = PdfImageManager::new();
        let mut transparency = TransparencyManager::new();
        let img = images.add_rgb(1, 1, &[0, 0, 0]);

        let page = {
            let mut canvas = mk_canvas(&mut fonts, &mut images, &mut transparency);
            let mut multiply = Paint::new();
            multiply.set_blend_mode(skia_rs_paint::BlendMode::Multiply);
            canvas.draw_rect(&Rect::from_xywh(0.0, 0.0, 10.0, 10.0), &multiply);
            // Images carry no paint and must not inherit the blend mode.
            canvas.draw_image(img, 0.0, 0.0, 5.0, 5.0);
            canvas.finish()
        };

        let content = String::from_utf8(page.content).unwrap();
        assert_eq!(count(&content, " gs\n"), 2, "{content}");
        let states = transparency.ext_gstates();
        assert_eq!(states[0].blend_mode, Some(PdfBlendMode::Multiply));
        assert_eq!(states[1].blend_mode, Some(PdfBlendMode::Normal));
        assert!(content.find("/GS2 gs").unwrap() < content.find("/Im1 Do").unwrap());
    }

    #[test]
    fn restore_resets_transparency_tracking() {
        let mut fonts = PdfFontManager::new();
        let mut images = PdfImageManager::new();
        let mut transparency = TransparencyManager::new();

        let page = {
            let mut canvas = mk_canvas(&mut fonts, &mut images, &mut transparency);
            let mut translucent = Paint::new();
            translucent.set_color32(Color::from_argb(64, 0, 0, 255));
            let rect = Rect::from_xywh(0.0, 0.0, 10.0, 10.0);
            canvas.save();
            canvas.draw_rect(&rect, &translucent);
            canvas.restore();
            // `Q` already restored the opaque state: no reset needed, and
            // none may be skipped after a further translucent draw.
            canvas.draw_rect(&rect, &Paint::new());
            canvas.draw_rect(&rect, &translucent);
            canvas.finish()
        };

        let content = String::from_utf8(page.content).unwrap();
        assert_eq!(count(&content, " gs\n"), 2, "{content}");
        assert_eq!(transparency.ext_gstates().len(), 1);
    }

    #[test]
    fn set_alpha_stays_in_force_and_multiplies_paint_alpha() {
        let mut fonts = PdfFontManager::new();
        let mut images = PdfImageManager::new();
        let mut transparency = TransparencyManager::new();

        let page = {
            let mut canvas = mk_canvas(&mut fonts, &mut images, &mut transparency);
            canvas.set_alpha(0.5);
            let rect = Rect::from_xywh(0.0, 0.0, 10.0, 10.0);
            // Opaque paint under a 0.5 canvas alpha: already in effect.
            canvas.draw_rect(&rect, &Paint::new());
            canvas.finish()
        };
        let content = String::from_utf8(page.content).unwrap();
        assert_eq!(count(&content, " gs\n"), 1, "{content}");
        assert_eq!(transparency.ext_gstates()[0].fill_alpha, Some(0.5));
    }

    #[test]
    fn draw_line_strokes_with_paint_colour_and_width() {
        let mut fonts = PdfFontManager::new();
        let mut images = PdfImageManager::new();
        let mut transparency = TransparencyManager::new();

        let page = {
            let mut canvas = mk_canvas(&mut fonts, &mut images, &mut transparency);
            // Default style is Fill; a line must still be stroked in red.
            let mut paint = Paint::new();
            paint.set_color32(Color::from_rgb(255, 0, 0));
            paint.set_stroke_width(3.0);
            canvas.draw_line(Point::new(1.0, 2.0), Point::new(3.0, 4.0), &paint);
            canvas.finish()
        };
        let content = String::from_utf8(page.content).unwrap();
        assert!(content.contains("1.000 0.000 0.000 RG\n"), "{content}");
        assert!(content.contains("3 w\n"), "{content}");
        assert!(content.contains("1 2 m\n3 4 l\nS\n"), "{content}");
    }

    #[test]
    fn non_finite_input_never_reaches_the_content_stream() {
        use skia_rs_path::PathBuilder;

        let mut fonts = PdfFontManager::new();
        let mut images = PdfImageManager::new();
        let mut transparency = TransparencyManager::new();
        let img = images.add_rgb(1, 1, &[0, 0, 0]);
        let nan = Scalar::NAN;
        let inf = Scalar::INFINITY;

        let page = {
            let mut canvas =
                PdfCanvas::new(nan, -inf, 1, &mut fonts, &mut images, &mut transparency);
            assert!(canvas.width() > 0.0 && canvas.width().is_finite());
            assert!(canvas.height() > 0.0 && canvas.height().is_finite());
            canvas.use_standard_font(StandardFont::Helvetica);
            let paint = Paint::new();

            canvas.scale(nan, 1.0);
            canvas.translate(inf, 0.0);
            canvas.rotate(nan);
            canvas.set_line_width(inf);
            canvas.set_line_width(nan);
            canvas.set_alpha(nan);
            canvas.draw_rect(&Rect::new(0.0, 0.0, nan, 10.0), &paint);
            canvas.draw_line(Point::new(0.0, inf), Point::new(1.0, 1.0), &paint);
            canvas.draw_circle(Point::new(0.0, 0.0), nan, &paint);
            canvas.draw_image(img, 0.0, nan, 1.0, 1.0);
            canvas
                .draw_text("x", nan, 0.0, 12.0, &paint)
                .expect("non-finite text position is ignored");
            canvas
                .draw_text("x", 0.0, 0.0, inf, &paint)
                .expect("non-finite font size is ignored");

            let mut builder = PathBuilder::new();
            builder.move_to(0.0, 0.0);
            builder.line_to(nan, 5.0);
            builder.line_to(5.0, inf);
            canvas.draw_path(&builder.build(), &paint);

            canvas.finish()
        };

        let content = String::from_utf8(page.content).unwrap();
        assert!(!content.contains("NaN"), "{content}");
        assert!(!content.contains("inf"), "{content}");
        for op in [" re\n", " l\n", " c\n", " Do\n", " Tj\n", " w\n"] {
            assert!(!content.contains(op), "unexpected `{op}` in {content}");
        }
        assert_eq!(page.used_images.len(), 0);
    }

    #[test]
    fn finish_balances_save_restore() {
        let mut fonts = PdfFontManager::new();
        let mut images = PdfImageManager::new();
        let mut transparency = TransparencyManager::new();

        let page = {
            let mut canvas = mk_canvas(&mut fonts, &mut images, &mut transparency);
            canvas.save();
            canvas.save();
            canvas.translate(1.0, 1.0);
            canvas.save();
            canvas.restore();
            canvas.finish()
        };
        let content = String::from_utf8(page.content).unwrap();
        assert_eq!(count(&content, "q\n"), 3, "{content}");
        assert_eq!(count(&content, "Q\n"), 3, "{content}");
        assert!(content.ends_with("Q\nQ\n"), "{content}");
    }

    #[test]
    fn draw_text_with_unknown_font_index_is_an_error() {
        let mut fonts = PdfFontManager::new();
        let mut images = PdfImageManager::new();
        let mut transparency = TransparencyManager::new();

        let page = {
            let mut canvas = mk_canvas(&mut fonts, &mut images, &mut transparency);
            let result = canvas.draw_text_with_font("x", 0.0, 0.0, 12.0, 7, &Paint::new());
            assert!(
                matches!(result, Err(PdfError::Unsupported(ref m)) if m.contains("out of range")),
                "unexpected result: {result:?}"
            );
            canvas.finish()
        };
        assert_eq!(page.used_fonts.len(), 0);
        assert!(!String::from_utf8(page.content).unwrap().contains("Tf"));
    }

    #[test]
    fn text_render_mode_follows_paint_style() {
        let mut fonts = PdfFontManager::new();
        let mut images = PdfImageManager::new();
        let mut transparency = TransparencyManager::new();

        let page = {
            let mut canvas = mk_canvas(&mut fonts, &mut images, &mut transparency);
            canvas.use_standard_font(StandardFont::Helvetica);
            let mut stroke = Paint::new();
            stroke.set_style(Style::Stroke);
            stroke.set_color32(Color::from_rgb(0, 255, 0));
            canvas.draw_text("a", 0.0, 0.0, 12.0, &stroke).unwrap();
            // The mode persists past ET, so a fill draw must reset it.
            canvas
                .draw_text("b", 0.0, 0.0, 12.0, &Paint::new())
                .unwrap();
            canvas.finish()
        };
        let content = String::from_utf8(page.content).unwrap();
        let stroke_mode = content.find("1 Tr\n").expect("stroke render mode");
        let fill_mode = content.find("0 Tr\n").expect("fill render mode");
        assert!(stroke_mode < content.find("(a) Tj").unwrap());
        assert!(fill_mode > stroke_mode && fill_mode < content.find("(b) Tj").unwrap());
        // The stroke colour, not a stale fill colour, paints the outline.
        assert!(content.contains("0.000 1.000 0.000 RG\n"), "{content}");
    }

    #[test]
    fn empty_path_emits_no_operators() {
        let mut fonts = PdfFontManager::new();
        let mut images = PdfImageManager::new();
        let mut transparency = TransparencyManager::new();

        let (with_empty, baseline) = {
            let mut canvas = mk_canvas(&mut fonts, &mut images, &mut transparency);
            canvas.draw_path(&Path::new(), &Paint::new());
            let a = canvas.finish().content;
            let canvas = mk_canvas(&mut fonts, &mut images, &mut transparency);
            (a, canvas.finish().content)
        };
        assert_eq!(with_empty, baseline);
    }

    #[test]
    fn unrepresentable_char_records_the_emitted_fallback() {
        let mut fonts = PdfFontManager::new();
        let mut images = PdfImageManager::new();
        let mut transparency = TransparencyManager::new();

        {
            let mut canvas = mk_canvas(&mut fonts, &mut images, &mut transparency);
            canvas.use_standard_font(StandardFont::Helvetica);
            canvas
                .draw_text("a中", 0.0, 0.0, 12.0, &Paint::new())
                .unwrap();
            let _ = canvas.finish();
        }
        let used: Vec<char> = fonts.get(0).unwrap().used_chars.values().copied().collect();
        assert_eq!(used, vec!['?', 'a']);
    }

    #[test]
    fn zero_sized_image_is_not_drawn() {
        let mut fonts = PdfFontManager::new();
        let mut images = PdfImageManager::new();
        let mut transparency = TransparencyManager::new();
        let idx = images.add_rgb(0, 0, &[]);

        let page = {
            let mut canvas = mk_canvas(&mut fonts, &mut images, &mut transparency);
            canvas.draw_image(idx, 0.0, 0.0, 10.0, 10.0);
            canvas.finish()
        };
        assert_eq!(page.used_images.len(), 0);
        assert!(!String::from_utf8(page.content).unwrap().contains("Do"));
    }

    #[test]
    fn use_ext_gstate_selects_registered_state() {
        let mut fonts = PdfFontManager::new();
        let mut images = PdfImageManager::new();
        let mut transparency = TransparencyManager::new();
        let idx = transparency.add_ext_gstate(ExtGraphicsState::with_alpha(0.25));

        let page = {
            let mut canvas = mk_canvas(&mut fonts, &mut images, &mut transparency);
            assert!(canvas.use_ext_gstate(idx));
            assert!(!canvas.use_ext_gstate(99));
            // The state's alpha is now the canvas alpha: no extra `gs`.
            canvas.draw_rect(&Rect::from_xywh(0.0, 0.0, 1.0, 1.0), &Paint::new());
            canvas.finish()
        };
        let content = String::from_utf8(page.content).unwrap();
        assert_eq!(count(&content, " gs\n"), 1, "{content}");
        assert_eq!(page.used_ext_gstates, vec![idx]);
    }

    #[test]
    fn winansi_char_inverts_winansi_byte() {
        for byte in 0u8..=255 {
            if let Some(c) = winansi_char(byte) {
                assert_eq!(winansi_byte(c), Some(byte), "byte {byte:#04X}");
            }
        }
        assert_eq!(winansi_char(0x80), Some('\u{20AC}'));
        assert_eq!(winansi_char(0x93), Some('\u{201C}'));
        assert_eq!(winansi_char(0xE9), Some('é'));
        assert_eq!(winansi_char(0x81), None);
        assert_eq!(winansi_char(0x0A), None);
        assert_eq!(winansi_byte('\u{20AC}'), Some(0x80));
        assert_eq!(winansi_byte('\u{80}'), None);
    }

    #[test]
    fn test_escape_pdf_string_controls() {
        assert_eq!(escape_pdf_string("a\nb"), "a\\nb");
        assert_eq!(escape_pdf_string("a\rb"), "a\\rb");
        assert_eq!(escape_pdf_string("a\tb"), "a\\tb");
        assert_eq!(escape_pdf_string("(hi)"), "\\(hi\\)");
        assert_eq!(escape_pdf_string("back\\slash"), "back\\\\slash");
    }

    #[test]
    fn test_utf16be_hex() {
        assert_eq!(utf16be_hex("A"), "FEFF0041");
        assert_eq!(utf16be_hex("é"), "FEFF00E9");
    }

    #[test]
    fn use_ext_gstate_with_one_alpha_does_not_leave_the_other_stale() {
        let mut fonts = PdfFontManager::new();
        let mut images = PdfImageManager::new();
        let mut transparency = TransparencyManager::new();
        // Sets `/ca` only: `/CA` keeps whatever it was (here: opaque).
        let mut fill_only = ExtGraphicsState::default();
        fill_only.set_fill_alpha(0.5);
        let fill_only = transparency.add_ext_gstate(fill_only);

        let content = {
            let mut canvas =
                PdfCanvas::new(100.0, 100.0, 1, &mut fonts, &mut images, &mut transparency);
            canvas.set_alpha(0.5);
            canvas.set_alpha(1.0);
            assert!(canvas.use_ext_gstate(fill_only));
            // Canvas alpha is now 0.5; the stroke must not be drawn with the
            // opaque `/CA` that is still in the graphics state.
            let mut stroke = Paint::new();
            stroke.set_style(Style::Stroke);
            canvas.draw_rect(&Rect::from_xywh(0.0, 0.0, 10.0, 10.0), &stroke);
            String::from_utf8(canvas.finish().content).unwrap()
        };

        let complete = transparency
            .ext_gstates()
            .iter()
            .position(|gs| {
                gs.fill_alpha == Some(0.5)
                    && gs.stroke_alpha == Some(0.5)
                    && gs.blend_mode == Some(PdfBlendMode::Normal)
            })
            .expect("a complete half-transparent state is registered");
        let select_fill_only = format!("/GS{} gs\n", fill_only + 1);
        let select_complete = format!("/GS{} gs\n", complete + 1);
        let partial_at = content.find(&select_fill_only).expect("fill-only state");
        let complete_at = content.rfind(&select_complete).expect("complete state");
        let stroke_at = content.find("S\n").expect("stroke operator");
        assert!(
            partial_at < complete_at && complete_at < stroke_at,
            "a complete state must be selected between the partial one and the stroke: {content}"
        );
    }
}
