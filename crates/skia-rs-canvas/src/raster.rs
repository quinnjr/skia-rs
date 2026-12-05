//! Rasterizer for drawing primitives to pixel buffers.
//!
//! This module provides software rasterization for basic shapes.
//!
//! ## Scanline Filling
//!
//! Paths are filled by a scanline algorithm over their flattened edges:
//!
//! - **Culled flattening**: curves are flattened in device space, and the
//!   parts of a curve that lie wholly beside, above or below the clip are
//!   not subdivided; edges that cannot cross a visible scanline are dropped.
//! - **Active edges**: the edges are ordered by their top, and each scanline
//!   only looks at the edges crossing it (`ActiveEdges`), evaluating each
//!   crossing in closed form.
//! - **Winding Number Calculation**: Supports both non-zero and even-odd
//!   fill rules (and their inverses).
//! - **Anti-aliasing**: four sample scanlines per pixel row with analytic
//!   horizontal coverage.
//!
//! The cost of a fill is proportional to the size of the path plus the
//! number of crossings on the visible scanlines; it does not depend on how
//! large the path's coordinates are. Non-anti-aliased path *clips* are
//! scan-converted to a region by an incremental Global/Active Edge Table
//! (`path_to_region`).
//!
//! ## Clipping
//!
//! The rasterizer supports multiple clipping modes:
//!
//! - **Rectangular clip**: Fast path for simple rectangular clips
//! - **Region-based clip**: Complex clips composed of multiple rectangles
//! - **Anti-aliased clip**: Smooth clip edges using coverage masks

#![allow(
    clippy::suboptimal_flops,
    reason = "faithful port of Skia's fma-free reference arithmetic; mul_add's fused rounding diverges from Skia"
)]

use skia_rs_core::premultiply_color;
use skia_rs_core::{Color, Color4f, IRect, Matrix, Point, Rect, Region, Scalar};
use skia_rs_paint::{BlendMode, Paint, Style};
use skia_rs_path::PathBuilder;

use crate::simd::mul_div_255_round;
use skia_rs_path::{FillType, Path, PathElement, Verb};

use std::borrow::Cow;

use crate::clip::ClipStack;

/// A pixel buffer for rasterization.
#[derive(Debug, Clone)]
pub struct PixelBuffer {
    /// Width in pixels.
    pub width: i32,
    /// Height in pixels.
    pub height: i32,
    /// RGBA pixel data (4 bytes per pixel).
    pub pixels: Vec<u8>,
    /// Row stride in bytes.
    pub stride: usize,
}

impl PixelBuffer {
    /// Create a new pixel buffer.
    ///
    /// Never panics or aborts: if the byte size overflows `usize` or the
    /// allocation fails (see [`try_new`](Self::try_new)), an empty `0 x 0`
    /// buffer is returned instead, on which every draw is a no-op.
    #[must_use]
    pub fn new(width: i32, height: i32) -> Self {
        Self::try_new(width, height).unwrap_or_else(|| Self {
            width: 0,
            height: 0,
            pixels: Vec::new(),
            stride: 0,
        })
    }

    /// Create a new pixel buffer, reporting failure instead of aborting.
    ///
    /// Returns `None` when `width * height * 4` overflows `usize` or the
    /// allocation cannot be satisfied (`SkSurface::MakeRaster` returns null
    /// in the same situations). Non-positive dimensions yield an empty
    /// buffer.
    #[must_use]
    pub fn try_new(width: i32, height: i32) -> Option<Self> {
        let stride = usize::try_from(width).unwrap_or(0).checked_mul(4)?;
        let len = stride.checked_mul(usize::try_from(height).unwrap_or(0))?;
        let mut pixels = Vec::new();
        pixels.try_reserve_exact(len).ok()?;
        pixels.resize(len, 0u8);
        Some(Self {
            width,
            height,
            pixels,
            stride,
        })
    }

    /// Clear the buffer with a color.
    ///
    /// `SkCanvas::clear` is `drawColor(color, SkBlendMode::kSrc)`; the buffer
    /// stores premultiplied pixels, so the color is premultiplied first.
    #[inline]
    pub fn clear(&mut self, color: Color) {
        let pm = premultiply_color(color);
        let r = pm.red();
        let g = pm.green();
        let b = pm.blue();
        let a = pm.alpha();

        // Optimize for common case of fully transparent or opaque clear
        if a == 0 && r == 0 && g == 0 && b == 0 {
            self.pixels.fill(0);
            return;
        }

        // Create a 4-byte pattern and fill using chunks
        let pattern = [r, g, b, a];
        for chunk in self.pixels.as_chunks_mut::<4>().0 {
            chunk.copy_from_slice(&pattern);
        }
    }

    /// Get a pixel at (x, y).
    ///
    /// `None` outside the buffer, and also when the public fields disagree
    /// (`pixels` shorter than `width`/`height`/`stride` imply).
    #[inline]
    #[must_use]
    pub fn get_pixel(&self, x: i32, y: i32) -> Option<Color> {
        if x < 0 || x >= self.width || y < 0 || y >= self.height {
            return None;
        }
        let offset = self.pixel_offset(x, y)?;
        let px = self.pixels.get(offset..offset.checked_add(4)?)?;
        Some(Color::from_argb(px[3], px[0], px[1], px[2]))
    }

    /// Byte offset of pixel (x, y), which the caller has checked against
    /// `width`/`height`. `None` if it does not fit in `usize`; the offset is
    /// not checked against `pixels` (the fields are public and may disagree),
    /// so index with `get`.
    #[inline]
    fn pixel_offset(&self, x: i32, y: i32) -> Option<usize> {
        usize::try_from(y)
            .ok()?
            .checked_mul(self.stride)?
            .checked_add(usize::try_from(x).ok()?.checked_mul(4)?)
    }

    /// Set a pixel at (x, y).
    ///
    /// Does nothing outside the buffer (or outside `pixels`, when the public
    /// fields disagree).
    #[inline]
    pub fn set_pixel(&mut self, x: i32, y: i32, color: Color) {
        if x < 0 || x >= self.width || y < 0 || y >= self.height {
            return;
        }
        let Some(px) = self
            .pixel_offset(x, y)
            .and_then(|offset| self.pixels.get_mut(offset..offset.checked_add(4)?))
        else {
            return;
        };
        px.copy_from_slice(&[color.red(), color.green(), color.blue(), color.alpha()]);
    }

    /// Blend a **premultiplied** pixel at (x, y) using the given blend mode.
    ///
    /// `src` must already be premultiplied; the buffer stores premultiplied
    /// pixels, and `blend_colors` operates on premultiplied inputs.
    #[inline]
    pub fn blend_pixel(&mut self, x: i32, y: i32, src: Color, blend_mode: BlendMode) {
        if x < 0 || x >= self.width || y < 0 || y >= self.height {
            return;
        }

        // Fast path for fully opaque source with SrcOver (most common case)
        if blend_mode == BlendMode::SrcOver && src.alpha() == 255 {
            self.set_pixel(x, y, src);
            return;
        }

        // Fast path for fully transparent source
        if src.alpha() == 0 && matches!(blend_mode, BlendMode::SrcOver | BlendMode::Src) {
            if blend_mode == BlendMode::Src {
                self.set_pixel(x, y, Color::from_argb(0, 0, 0, 0));
            }
            return;
        }

        let dst = self.get_pixel(x, y).unwrap_or(Color::from_argb(0, 0, 0, 0));
        let blended = blend_colors(src, dst, blend_mode);
        self.set_pixel(x, y, blended);
    }

    /// Blend a pixel with coverage (alpha) for anti-aliasing.
    /// Coverage is 0.0 to 1.0 representing how much of the pixel is covered.
    #[inline]
    pub fn blend_pixel_aa(
        &mut self,
        x: i32,
        y: i32,
        src: Color,
        coverage: f32,
        blend_mode: BlendMode,
    ) {
        if x < 0 || x >= self.width || y < 0 || y >= self.height {
            return;
        }

        if coverage <= 0.0 {
            return;
        }

        let cov = skia_rs_core::cast::f32_to_u8_sat(coverage.min(1.0) * 255.0);
        self.blend_pixel_coverage(x, y, src, cov, blend_mode);
    }

    /// Blend a **premultiplied** pixel at (x, y) with an 8-bit coverage.
    ///
    /// Coverage is only folded into the source for blend modes where that is
    /// equivalent (`SkBlendMode_SupportsCoverageAsAlpha`). Every other mode
    /// computes the full-coverage blend and stores
    /// `lerp(dst, blend(src, dst), coverage)`, so e.g. `Src` or `Clear`
    /// through an anti-aliased edge keeps the uncovered part of the
    /// destination.
    #[inline]
    pub fn blend_pixel_coverage(
        &mut self,
        x: i32,
        y: i32,
        src: Color,
        coverage: u8,
        blend_mode: BlendMode,
    ) {
        if coverage == 0 {
            return;
        }
        if coverage == 255 {
            self.blend_pixel(x, y, src, blend_mode);
            return;
        }
        let Some(dst) = self.get_pixel(x, y) else {
            return;
        };
        self.set_pixel(x, y, blend_with_coverage(src, dst, coverage, blend_mode));
    }
}

/// True when scaling the source by coverage before blending equals
/// `lerp(dst, blend(src, dst), coverage)`
/// (`SkBlendMode_SupportsCoverageAsAlpha`).
const fn coverage_as_alpha(mode: BlendMode) -> bool {
    matches!(
        mode,
        BlendMode::Dst
            | BlendMode::SrcOver
            | BlendMode::DstOver
            | BlendMode::DstOut
            | BlendMode::SrcATop
            | BlendMode::Xor
            | BlendMode::Plus
    )
}

/// Blend premultiplied `src` onto premultiplied `dst` through a partial
/// `coverage` (0-255): `lerp(dst, blend(src, dst), coverage)`.
fn blend_with_coverage(src: Color, dst: Color, coverage: u8, mode: BlendMode) -> Color {
    if coverage == 255 {
        return blend_colors(src, dst, mode);
    }
    if coverage_as_alpha(mode) {
        return blend_colors(apply_coverage(src, coverage), dst, mode);
    }
    let full = blend_colors(src, dst, mode);
    let cov = u32::from(coverage);
    let inv = 255 - cov;
    let mix = |blended: u8, under: u8| {
        mul_div_255_round(u32::from(blended), cov)
            .saturating_add(mul_div_255_round(u32::from(under), inv))
    };
    Color::from_argb(
        mix(full.alpha(), dst.alpha()),
        mix(full.red(), dst.red()),
        mix(full.green(), dst.green()),
        mix(full.blue(), dst.blue()),
    )
}

/// Blend two **premultiplied** colors using a blend mode, returning a
/// premultiplied result.
///
/// This is the single blend implementation for the raster pipeline. The
/// hot Porter-Duff cases (`SrcOver`, `Src`, `Dst`, `Clear`) use the exact
/// integer `SkMulDiv255Round` form so they agree bit-for-bit with the SIMD
/// span blitters. Every other mode delegates to `skia-rs-paint`'s
/// [`BlendMode::apply`], which implements the full Porter-Duff / separable /
/// non-separable set on premultiplied [`Color4f`] values (Task 3). There is
/// no second blend implementation here.
fn blend_colors(src: Color, dst: Color, mode: BlendMode) -> Color {
    match mode {
        BlendMode::SrcOver => crate::simd::src_over_premul(src, dst),
        BlendMode::Src => src,
        BlendMode::Dst => dst,
        BlendMode::Clear => Color::TRANSPARENT,
        _ => {
            // Bytes are premultiplied; Color4f::from_color yields premul
            // components in [0, 1], exactly what BlendMode::apply expects.
            let s = Color4f::from_color(src);
            let d = Color4f::from_color(dst);
            mode.apply(s, d).to_color()
        }
    }
}

/// Test-only re-export of [`blend_colors`] so the SIMD differential tests can
/// assert bit-exact agreement with the per-pixel blend path.
#[cfg(test)]
pub(crate) fn blend_colors_for_test(src: Color, dst: Color, mode: BlendMode) -> Color {
    blend_colors(src, dst, mode)
}

/// Scale a **premultiplied** color by an 8-bit coverage value.
///
/// For premultiplied storage, coverage attenuates all four channels
/// (RGB and A), not just alpha. Uses rounded `SkMulDiv255Round`.
#[inline]
fn apply_coverage(color: Color, coverage: u8) -> Color {
    if coverage == 255 {
        return color;
    }
    let c = u32::from(coverage);
    Color::from_argb(
        mul_div_255_round(u32::from(color.alpha()), c),
        mul_div_255_round(u32::from(color.red()), c),
        mul_div_255_round(u32::from(color.green()), c),
        mul_div_255_round(u32::from(color.blue()), c),
    )
}

/// Per-fill pixel source: a premultiplied solid color, or a shader sampled
/// in **local** (pre-CTM) space.
enum PixelSource<'p> {
    /// Premultiplied solid paint color.
    Solid(Color),
    /// Shader with the device→local inverse CTM and the paint's alpha
    /// (0-255) to modulate the shader output.
    Shader {
        shader: &'p dyn skia_rs_paint::Shader,
        inv: Matrix,
        alpha: u8,
        /// The paint's color filter, run on each shaded color.
        color_filter: Option<&'p dyn skia_rs_paint::ColorFilter>,
        /// Keeps the paint's color in context while the source lives, for
        /// the alpha-only image shaders anywhere in the shader tree
        /// (`SkStageRec::fPaintColor`).
        _paint_color: skia_rs_paint::shader::PaintColorGuard,
    },
}

/// Runs premultiplied `color` through color filter `filter` the way Skia's
/// pipeline does: on the unpremultiplied color, clamped, then premultiplied
/// again.
pub(crate) fn filter_premul_color(filter: &dyn skia_rs_paint::ColorFilter, color: Color) -> Color {
    let unpremul = skia_rs_core::unpremultiply_color(color);
    filter_color(filter, Color4f::from_color(unpremul))
}

/// Runs unpremultiplied `color` through `filter`; the result is clamped and
/// premultiplied.
pub(crate) fn filter_color(filter: &dyn skia_rs_paint::ColorFilter, color: Color4f) -> Color {
    let filtered = filter.filter_color(color);
    let clamp = |v: Scalar| if v.is_nan() { 0.0 } else { v.clamp(0.0, 1.0) };
    premultiply_color(
        Color4f::new(
            clamp(filtered.r),
            clamp(filtered.g),
            clamp(filtered.b),
            clamp(filtered.a),
        )
        .to_color(),
    )
}

/// Sample the source at device pixel (x, y). Returns a PREMULTIPLIED color.
///
/// Shaders are sampled at the pixel center mapped through the inverse CTM
/// (local space, per `SkShaderBase::appendRootStages` applying the inverse
/// total matrix); `Shader::sample` returns premul (Task 3 contract) which is
/// then modulated by the paint alpha.
fn source_color_at(source: &PixelSource<'_>, x: i32, y: i32) -> Color {
    match source {
        PixelSource::Solid(c) => *c,
        PixelSource::Shader {
            shader,
            inv,
            alpha,
            color_filter,
            ..
        } => {
            let local = inv.map_point(Point::new(
                skia_rs_core::cast::scalar_from_i32(x) + 0.5,
                skia_rs_core::cast::scalar_from_i32(y) + 0.5,
            ));
            let c = shader.sample(local.x, local.y).to_color();
            // Defend the premultiplied invariant (r, g, b <= a) against
            // shaders that hand back unpremultiplied colors.
            let a = c.alpha();
            let c = Color::from_argb(a, c.red().min(a), c.green().min(a), c.blue().min(a));
            let c = apply_coverage(c, *alpha);
            // SkRasterPipelineBlitter: shader, paint alpha, then the color
            // filter.
            color_filter.map_or(c, |cf| filter_premul_color(cf, c))
        }
    }
}

/// Turn the crossings of one scanline, sorted by x, into fill spans:
/// sorted, disjoint `(x0, x1)` pairs appended to `spans`.
fn spans_from_crossings(
    crossings: impl Iterator<Item = (f32, i32)>,
    fill_type: FillType,
    spans: &mut Vec<(f32, f32)>,
) {
    match fill_type {
        FillType::Winding | FillType::InverseWinding => {
            let mut winding = 0i32;
            let mut span_start = 0.0f32;
            for (x, w) in crossings {
                let was_inside = winding != 0;
                winding += w;
                let is_inside = winding != 0;
                if !was_inside && is_inside {
                    span_start = x;
                } else if was_inside && !is_inside {
                    spans.push((span_start, x));
                }
            }
        }
        FillType::EvenOdd | FillType::InverseEvenOdd => {
            let mut inside = false;
            let mut span_start = 0.0f32;
            for (x, _) in crossings {
                inside = !inside;
                if inside {
                    span_start = x;
                } else {
                    spans.push((span_start, x));
                }
            }
        }
    }
}

/// Reference implementation of [`ActiveEdges::spans_at`]: the fill spans of
/// `edges` at scanline `y`, found by testing every edge. Kept for the
/// differential tests.
#[cfg(test)]
fn spans_at_scanline(edges: &[Edge], y: f32, fill_type: FillType) -> Vec<(f32, f32)> {
    let mut xs: Vec<(f32, i32)> = edges
        .iter()
        .filter(|e| y >= e.y_min && y < e.y_max)
        .map(|e| (e.x_at(y), e.winding))
        .collect();
    xs.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal));
    let mut spans = Vec::new();
    spans_from_crossings(xs.into_iter(), fill_type, &mut spans);
    spans
}

/// The edges crossing the current scanline of a top-to-bottom walk.
///
/// Edges are activated in order of their top and retired once the walk
/// passes their bottom, so a scanline costs its own crossings rather than a
/// pass over every edge of the path. Each crossing is evaluated in closed
/// form ([`Edge::x_at`]), so the spans do not depend on which scanlines
/// were visited before.
struct ActiveEdges<'e> {
    edges: &'e [Edge],
    /// Edge indices ordered by `y_min`.
    order: Vec<usize>,
    /// How many entries of `order` have been activated.
    next: usize,
    /// Indices of the edges that may cross the current scanline.
    active: Vec<usize>,
    /// Scratch: `(x, winding, edge index)` of the current scanline.
    crossings: Vec<(f32, i32, usize)>,
}

impl<'e> ActiveEdges<'e> {
    fn new(edges: &'e [Edge]) -> Self {
        let mut order: Vec<usize> = (0..edges.len()).collect();
        order.sort_by(|&a, &b| {
            edges[a]
                .y_min
                .partial_cmp(&edges[b].y_min)
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        Self {
            edges,
            order,
            next: 0,
            active: Vec::new(),
            crossings: Vec::new(),
        }
    }

    /// Compute the fill spans at scanline `y` (typically a pixel center)
    /// into `spans`: sorted, disjoint `(x0, x1)` pairs.
    ///
    /// Successive calls must not go back up: `y` may only stay or grow.
    fn spans_at(&mut self, y: f32, fill_type: FillType, spans: &mut Vec<(f32, f32)>) {
        spans.clear();
        let edges = self.edges;
        while let Some(&index) = self.order.get(self.next) {
            if edges[index].y_min > y {
                break;
            }
            self.active.push(index);
            self.next += 1;
        }
        // An edge covers the scanlines in `[y_min, y_max)`.
        self.active.retain(|&index| y < edges[index].y_max);
        if self.active.is_empty() {
            return;
        }

        self.crossings.clear();
        self.crossings.extend(
            self.active
                .iter()
                .map(|&index| (edges[index].x_at(y), edges[index].winding, index)),
        );
        // By x, ties in path order (what a stable sort of the edges in path
        // order gives). The active list is kept in the order found, so the
        // next scanline starts from an almost sorted list, which the
        // (run-adaptive) sort finishes in close to linear time.
        self.crossings.sort_by(|a, b| {
            a.0.partial_cmp(&b.0)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then(a.2.cmp(&b.2))
        });
        for (slot, crossing) in self.active.iter_mut().zip(&self.crossings) {
            *slot = crossing.2;
        }
        spans_from_crossings(
            self.crossings.iter().map(|&(x, winding, _)| (x, winding)),
            fill_type,
            spans,
        );
    }
}

/// The fill spans of a path, optionally united with those of its stroke
/// outline (`StrokeAndFill`).
///
/// The union is taken per scanline, on the spans: the area covered is
/// exactly "inside the path (by its fill type) or inside the outline (by
/// the non-zero rule)", for the cost of scanning both edge lists, with no
/// boolean path operation. For an inverse fill type the spans are, as for
/// a plain fill, those of the *uncovered* part (the caller complements
/// them).
struct FillSpans<'e> {
    path: ActiveEdges<'e>,
    fill_type: FillType,
    outline: Option<ActiveEdges<'e>>,
    /// Scratch: the spans of the path.
    path_spans: Vec<(f32, f32)>,
    /// Scratch: the spans of the outline.
    outline_spans: Vec<(f32, f32)>,
}

impl<'e> FillSpans<'e> {
    fn new(edges: &'e [Edge], fill_type: FillType, outline: Option<&'e [Edge]>) -> Self {
        Self {
            path: ActiveEdges::new(edges),
            fill_type,
            outline: outline.map(ActiveEdges::new),
            path_spans: Vec::new(),
            outline_spans: Vec::new(),
        }
    }

    /// The sorted, disjoint spans at scanline `y`, as
    /// [`ActiveEdges::spans_at`] (and under the same top-to-bottom rule).
    fn spans_at(&mut self, y: f32, spans: &mut Vec<(f32, f32)>) {
        let Some(outline) = &mut self.outline else {
            self.path.spans_at(y, self.fill_type, spans);
            return;
        };
        self.path.spans_at(y, self.fill_type, &mut self.path_spans);
        outline.spans_at(y, FillType::Winding, &mut self.outline_spans);
        if self.fill_type.is_inverse() {
            // The fill is the complement of these spans, so the outline is
            // taken *out* of them: not (path minus outline) is "outside the
            // path, or inside the outline".
            subtract_spans(&self.path_spans, &self.outline_spans, spans);
        } else {
            unite_spans(&self.path_spans, &self.outline_spans, spans);
        }
    }
}

/// Write the parts of the sorted, disjoint `spans` that none of the sorted,
/// disjoint `cuts` covers into `out` (sorted and disjoint).
fn subtract_spans(spans: &[(f32, f32)], cuts: &[(f32, f32)], out: &mut Vec<(f32, f32)>) {
    out.clear();
    let mut first_cut = 0;
    for &(start, end) in spans {
        let mut cursor = start;
        // Cuts that end before this span starts cannot matter to it or to
        // any later span.
        while cuts.get(first_cut).is_some_and(|cut| cut.1 <= cursor) {
            first_cut += 1;
        }
        for cut in &cuts[first_cut..] {
            if cut.0 >= end {
                break;
            }
            if cut.0 > cursor {
                out.push((cursor, cut.0));
            }
            cursor = cursor.max(cut.1);
        }
        if cursor < end {
            out.push((cursor, end));
        }
    }
}

/// Write the union of two sorted, disjoint span lists into `out` (sorted
/// and disjoint again). Spans with a NaN end are dropped.
fn unite_spans(first: &[(f32, f32)], second: &[(f32, f32)], out: &mut Vec<(f32, f32)>) {
    out.clear();
    let mut first = first.iter().copied().peekable();
    let mut second = second.iter().copied().peekable();
    loop {
        // The span that starts first, from either list.
        let take_first = match (first.peek(), second.peek()) {
            (Some(left), Some(right)) => left.0 <= right.0,
            (Some(_), None) => true,
            (None, Some(_)) => false,
            (None, None) => break,
        };
        let Some(next) = (if take_first {
            first.next()
        } else {
            second.next()
        }) else {
            break;
        };
        if next.0.is_nan() || next.1.is_nan() {
            continue;
        }
        match out.last_mut() {
            Some(last) if next.0 <= last.1 => last.1 = last.1.max(next.1),
            _ => out.push(next),
        }
    }
}

/// Top and bottom of the scanlines `edges` reach (`None` without edges).
fn edges_y_range(edges: &[Edge]) -> Option<(f32, f32)> {
    if edges.is_empty() {
        return None;
    }
    let ymin = edges.iter().map(|e| e.y_min).fold(f32::INFINITY, f32::min);
    let ymax = edges
        .iter()
        .map(|e| e.y_max)
        .fold(f32::NEG_INFINITY, f32::max);
    Some((ymin, ymax))
}

/// Rasterizer for drawing to a pixel buffer.
pub struct Rasterizer<'a> {
    buffer: &'a mut PixelBuffer,
    /// Simple rectangular clip (for backward compatibility and fast path).
    clip: Rect,
    /// Advanced clip stack with region and AA support. Borrowed from the
    /// canvas for the duration of a draw (no per-draw copy of the saved
    /// masks); only cloned if the rasterizer's own clip methods mutate it.
    clip_stack: Cow<'a, ClipStack>,
    /// Whether to use the advanced clip stack.
    use_advanced_clip: bool,
    matrix: Matrix,
    /// Device origin of the buffer: buffer pixel (x, y) sits at device pixel
    /// (x + origin.0, y + origin.1). Non-zero for `save_layer` buffers whose
    /// clip stack remains in device coordinates.
    origin: (i32, i32),
}

#[allow(
    clippy::similar_names,
    reason = "clip_x0/clip_y0/clip_x1/clip_y1 (and the major-axis clip_u0/clip_u1) are the natural names for a 2D clip-rect bound tuple used by nearly every rasterization method"
)]
impl<'a> Rasterizer<'a> {
    /// Create a new rasterizer.
    #[must_use]
    pub const fn new(buffer: &'a mut PixelBuffer) -> Self {
        use skia_rs_core::cast::scalar_from_i32;
        let clip = Rect::from_xywh(
            0.0,
            0.0,
            scalar_from_i32(buffer.width),
            scalar_from_i32(buffer.height),
        );
        let clip_stack = Cow::Owned(ClipStack::new(&clip));
        Self {
            buffer,
            clip,
            clip_stack,
            use_advanced_clip: false,
            matrix: Matrix::IDENTITY,
            origin: (0, 0),
        }
    }

    /// Set the buffer's device origin (see the `origin` field). The clip
    /// stack stays in device coordinates; all clip queries add this offset.
    pub const fn set_origin(&mut self, x: i32, y: i32) {
        self.origin = (x, y);
    }

    /// The buffer's device origin.
    #[must_use]
    pub const fn origin(&self) -> (i32, i32) {
        self.origin
    }

    /// Set the current transformation matrix.
    pub const fn set_matrix(&mut self, matrix: &Matrix) {
        self.matrix = *matrix;
    }

    /// Set the clip rectangle (simple mode).
    pub const fn set_clip(&mut self, clip: Rect) {
        self.clip = clip;
        self.use_advanced_clip = false;
    }

    /// Takes the clip stack back out (leaving an empty one), for a caller
    /// that lent it with [`set_clip_stack`](Self::set_clip_stack).
    pub fn take_clip_stack(&mut self) -> ClipStack {
        std::mem::replace(
            &mut self.clip_stack,
            Cow::Owned(ClipStack::new(&Rect::EMPTY)),
        )
        .into_owned()
    }

    /// Set the clip stack (advanced mode).
    pub fn set_clip_stack(&mut self, clip_stack: ClipStack) {
        self.clip_stack = Cow::Owned(clip_stack);
        self.clip = self.clip_stack.bounds();
        self.use_advanced_clip = true;
    }

    /// Use a borrowed clip stack (advanced mode) without copying it.
    ///
    /// Equivalent to [`set_clip_stack`](Self::set_clip_stack), but the stack
    /// (and every saved mask in it) is only cloned if one of the
    /// rasterizer's own clip methods later modifies it.
    pub fn set_clip_stack_ref(&mut self, clip_stack: &'a ClipStack) {
        self.clip_stack = Cow::Borrowed(clip_stack);
        self.clip = self.clip_stack.bounds();
        self.use_advanced_clip = true;
    }

    /// The buffer's bounds in **device** coordinates (the space the clip
    /// stack lives in): the buffer rect offset by the device origin.
    const fn device_bounds(&self) -> IRect {
        IRect::new(
            self.origin.0,
            self.origin.1,
            self.origin.0.saturating_add(self.buffer.width),
            self.origin.1.saturating_add(self.buffer.height),
        )
    }

    /// Save the current clip state.
    pub fn save_clip(&mut self) {
        self.use_advanced_clip = true;
        self.clip_stack.to_mut().save();
    }

    /// Restore the previous clip state.
    pub fn restore_clip(&mut self) {
        self.clip_stack.to_mut().restore();
    }

    /// Clip to a region.
    ///
    /// This enables advanced clipping mode with support for complex
    /// multi-rectangle clip areas.
    pub fn clip_region(&mut self, region: &Region) {
        self.use_advanced_clip = true;
        self.clip_stack.to_mut().clip_region(region);
    }

    /// Clip to a **device-space** path.
    ///
    /// If `anti_alias` is true, the clip edges will be anti-aliased
    /// using a coverage mask. Like the clip stack itself, the path is in
    /// device coordinates (see [`set_origin`](Self::set_origin)).
    pub fn clip_path(&mut self, path: &Path, anti_alias: bool) {
        self.use_advanced_clip = true;
        let device_bounds = self.device_bounds();
        self.clip_stack
            .to_mut()
            .clip_path(path, &device_bounds, anti_alias);
    }

    /// Clip to a **device-space** rectangle with optional anti-aliasing.
    pub fn clip_rect_aa(&mut self, rect: &Rect, anti_alias: bool) {
        self.use_advanced_clip = true;
        if anti_alias {
            let device_bounds = self.device_bounds();
            self.clip_stack.to_mut().clip_rect_aa(rect, &device_bounds);
        } else {
            self.clip_stack.to_mut().clip_rect(rect);
        }
    }

    /// Get the clip coverage at a point in buffer coordinates (0-255).
    /// Returns 255 for simple clips if the point is inside.
    #[inline]
    fn get_clip_coverage(&self, x: i32, y: i32) -> u8 {
        use skia_rs_core::cast::scalar_from_i32;
        // Off-buffer pixels can never be written; rejecting them first also
        // keeps the origin offset below from overflowing on saturated
        // coordinates.
        if x < 0 || x >= self.buffer.width || y < 0 || y >= self.buffer.height {
            return 0;
        }
        let (dx, dy) = (
            x.saturating_add(self.origin.0),
            y.saturating_add(self.origin.1),
        );
        if self.use_advanced_clip {
            self.clip_stack.get_coverage(dx, dy)
        } else if self.clip.contains(Point::new(
            scalar_from_i32(dx) + 0.5,
            scalar_from_i32(dy) + 0.5,
        )) {
            255
        } else {
            0
        }
    }

    /// Get the current clip bounds in buffer coordinates.
    #[must_use]
    pub fn clip_bounds(&self) -> Rect {
        use skia_rs_core::cast::scalar_from_i32;
        let b = if self.use_advanced_clip {
            self.clip_stack.bounds()
        } else {
            self.clip
        };
        if self.origin == (0, 0) {
            b
        } else {
            Rect::new(
                b.left - scalar_from_i32(self.origin.0),
                b.top - scalar_from_i32(self.origin.1),
                b.right - scalar_from_i32(self.origin.0),
                b.bottom - scalar_from_i32(self.origin.1),
            )
        }
    }

    /// Check if the current clip is anti-aliased.
    #[must_use]
    pub const fn is_clip_anti_aliased(&self) -> bool {
        // (`Cow`'s `Deref` is not const.)
        let stack: &ClipStack = match &self.clip_stack {
            Cow::Borrowed(stack) => stack,
            Cow::Owned(stack) => stack,
        };
        self.use_advanced_clip && stack.is_anti_aliased()
    }

    /// Build the pixel source for `paint`: a premultiplied solid color, or
    /// the paint's shader with the inverse of (CTM x shader local matrix)
    /// for local-space sampling (`Shader::sample` expects coordinates in the
    /// shader's own space; the caller applies the local matrix).
    ///
    /// The paint's color filter is folded in as Skia's pipeline runs it on
    /// the source color: on the paint color once (`SkPaint` color filtered
    /// up front), or on every shaded color (after the paint alpha).
    fn make_source<'p>(&self, paint: &'p Paint) -> PixelSource<'p> {
        let color_filter = paint
            .color_filter()
            .map(|cf| -> &dyn skia_rs_paint::ColorFilter { cf.as_ref() });
        paint.shader().map_or_else(
            || {
                PixelSource::Solid(color_filter.map_or_else(
                    || premultiply_color(paint.color32()),
                    |cf| filter_color(cf, paint.color32().to_color4f()),
                ))
            },
            |shader| {
                let total = shader
                    .local_matrix()
                    .map_or(self.matrix, |local| self.matrix.concat(local));
                let inv = total.invert().unwrap_or(Matrix::IDENTITY);
                let alpha =
                    skia_rs_core::cast::f32_to_u8_sat(paint.alpha().clamp(0.0, 1.0) * 255.0);
                PixelSource::Shader {
                    shader: shader.as_ref(),
                    inv,
                    alpha,
                    color_filter,
                    // SkImageShader: alpha-only images in the shader tree
                    // take their RGB from the paint color.
                    _paint_color: skia_rs_paint::shader::enter_paint_color(Some(paint.color())),
                }
            },
        )
    }

    /// Integer pixel bounds of the current clip, clamped to the buffer:
    /// `(x0, y0, x1, y1)` half-open.
    fn clip_pixel_bounds(&self) -> (i32, i32, i32, i32) {
        use skia_rs_core::cast::{ceil_to_i32, floor_to_i32};
        let clip = self.clip_bounds();
        (
            floor_to_i32(clip.left).max(0),
            floor_to_i32(clip.top).max(0),
            ceil_to_i32(clip.right).min(self.buffer.width),
            ceil_to_i32(clip.bottom).min(self.buffer.height),
        )
    }

    /// The clip's pixel bounds as a rectangle (buffer coordinates), grown by
    /// `margin` pixels: geometry wholly on one side of it cannot touch a
    /// visible pixel. `None` when the clip is empty.
    fn visible_rect(&self, margin: Scalar) -> Option<Rect> {
        use skia_rs_core::cast::scalar_from_i32;
        let (x0, y0, x1, y1) = self.clip_pixel_bounds();
        if x0 >= x1 || y0 >= y1 {
            return None;
        }
        Some(Rect::new(
            scalar_from_i32(x0) - margin,
            scalar_from_i32(y0) - margin,
            scalar_from_i32(x1) + margin,
            scalar_from_i32(y1) + margin,
        ))
    }

    /// Pixel bounds a full-coverage span may touch, clamped to the buffer.
    ///
    /// Advanced clips are tested per pixel afterwards, so the conservative
    /// [`clip_pixel_bounds`](Self::clip_pixel_bounds) is used. The simple
    /// rect clip has no per-pixel test: its edges round to nearest, which is
    /// exactly the pixel-center containment rule.
    fn span_clip_bounds(&self) -> (i32, i32, i32, i32) {
        use skia_rs_core::cast::round_to_i32;
        if self.use_advanced_clip {
            return self.clip_pixel_bounds();
        }
        let clip = self.clip_bounds();
        (
            round_to_i32(clip.left).max(0),
            round_to_i32(clip.top).max(0),
            round_to_i32(clip.right).min(self.buffer.width),
            round_to_i32(clip.bottom).min(self.buffer.height),
        )
    }

    /// Blend one pixel with geometry `coverage` (0-255), combining it with
    /// the clip coverage. The source is sampled per pixel (shader) or solid.
    fn blit_pixel_cov(
        &mut self,
        x: i32,
        y: i32,
        coverage: u8,
        source: &PixelSource<'_>,
        blend_mode: BlendMode,
    ) {
        if coverage == 0 {
            return;
        }
        let clip_cov = self.get_clip_coverage(x, y);
        if clip_cov == 0 {
            return;
        }
        let combined = if clip_cov == 255 {
            coverage
        } else {
            mul_div_255_round(u32::from(coverage), u32::from(clip_cov))
        };
        let color = source_color_at(source, x, y);
        self.buffer
            .blend_pixel_coverage(x, y, color, combined, blend_mode);
    }

    /// Blends `paint`'s source (shader or color, color filter included)
    /// with its blend mode through the 8-bit coverage `mask`, `width`
    /// pixels per row, whose pixel (0, 0) sits at **device** pixel
    /// `origin`, and through the clip, like `SkBlitter::blitMask` after a
    /// mask filter has run.
    pub fn blit_mask(&mut self, mask: &[u8], width: usize, origin: (i32, i32), paint: &Paint) {
        if width == 0 {
            return;
        }
        let source = self.make_source(paint);
        let blend_mode = paint.blend_mode();
        let to_i32 = |v: usize| i32::try_from(v).unwrap_or(i32::MAX);
        for (row, line) in mask.chunks_exact(width).enumerate() {
            let y = origin
                .1
                .saturating_add(to_i32(row))
                .saturating_sub(self.origin.1);
            if y < 0 || y >= self.buffer.height {
                continue;
            }
            for (column, &coverage) in line.iter().enumerate() {
                let x = origin
                    .0
                    .saturating_add(to_i32(column))
                    .saturating_sub(self.origin.0);
                self.blit_pixel_cov(x, y, coverage, &source, blend_mode);
            }
        }
    }

    /// Blend a full-coverage horizontal span `[x0, x1)` at row `y` through
    /// the clip. Solid sources take the SIMD-accelerated hline path; shader
    /// sources sample per pixel in local space.
    fn blit_span(
        &mut self,
        x0: i32,
        x1: i32,
        y: i32,
        source: &PixelSource<'_>,
        blend_mode: BlendMode,
    ) {
        if x0 >= x1 {
            return;
        }
        match source {
            PixelSource::Solid(c) => self.draw_hline(x0, x1 - 1, y, *c, blend_mode),
            PixelSource::Shader { .. } => {
                let (cx0, cy0, cx1, cy1) = self.clip_pixel_bounds();
                if y < cy0 || y >= cy1 {
                    return;
                }
                for x in x0.max(cx0)..x1.min(cx1) {
                    self.blit_pixel_cov(x, y, 255, source, blend_mode);
                }
            }
        }
    }

    /// Reset the clip to device bounds.
    pub fn reset_clip(&mut self) {
        // The clip lives in device space: the buffer rect at its origin.
        let bounds = Rect::from(self.device_bounds());
        self.clip = bounds;
        self.clip_stack.to_mut().reset(&bounds);
        self.use_advanced_clip = false;
    }

    /// Draw a point.
    #[allow(
        clippy::similar_names,
        reason = "point/paint mirrors SkCanvas::drawPoint's (SkPoint, SkPaint) parameter names"
    )]
    pub fn draw_point(&mut self, point: Point, paint: &Paint) {
        use skia_rs_core::cast::floor_to_i32;
        // SkCanvas::drawPoint is drawPoints(kPoints, 1): a positive stroke
        // width makes the point a width-sized circle (round cap) or square
        // (butt/square cap), whatever the paint style. Width 0 is the
        // hairline point below.
        let width = paint.stroke_width();
        if width > 0.0 {
            let half = width / 2.0;
            let mut fill = paint.clone();
            fill.set_style(Style::Fill);
            let mut b = PathBuilder::new();
            if paint.stroke_cap() == skia_rs_paint::StrokeCap::Round {
                b.add_circle(point.x, point.y, half);
            } else {
                b.add_rect(&Rect::from_xywh(
                    point.x - half,
                    point.y - half,
                    width,
                    width,
                ));
            }
            self.fill_path(&b.build(), &fill);
            return;
        }
        // Under perspective, a point at or behind the w plane maps to a
        // flipped position: draw nothing, as for lines (clip_to_w_plane).
        if clip_to_w_plane(&self.matrix, point, point).is_none() {
            return;
        }
        let device = self.matrix.map_point(point);
        // Points off the device (beyond the 1-px AA square) draw nothing,
        // and must not reach the pixel indexing with saturated values.
        let (w, h) = (
            skia_rs_core::cast::scalar_from_i32(self.buffer.width),
            skia_rs_core::cast::scalar_from_i32(self.buffer.height),
        );
        if !(device.x > -2.0 && device.x < w + 2.0 && device.y > -2.0 && device.y < h + 2.0) {
            return;
        }
        let source = self.make_source(paint);
        let blend_mode = paint.blend_mode();
        if !paint.is_anti_alias() {
            // The pixel containing the point (bw_pt_hair_proc floors).
            let (x, y) = (floor_to_i32(device.x), floor_to_i32(device.y));
            self.blit_pixel_cov(x, y, 255, &source, blend_mode);
            return;
        }
        // aa_square_proc: an anti-aliased 1x1 square centered on the point,
        // covering up to four pixels by area.
        let (left, top) = (device.x - 0.5, device.y - 0.5);
        let (x0, y0) = (floor_to_i32(left), floor_to_i32(top));
        let (fx, fy) = (left - left.floor(), top - top.floor());
        for (dy, wy) in [(0, 1.0 - fy), (1, fy)] {
            for (dx, wx) in [(0, 1.0 - fx), (1, fx)] {
                let coverage = skia_rs_core::cast::f32_to_u8_sat((wx * wy * 255.0).round());
                self.blit_pixel_cov(
                    x0.saturating_add(dx),
                    y0.saturating_add(dy),
                    coverage,
                    &source,
                    blend_mode,
                );
            }
        }
    }

    /// Draw a line segment.
    ///
    /// Matches `SkCanvas::drawLine`, which is `drawPoints(kLines_PointMode)`:
    /// the segment is always stroked (the paint's style is ignored) using
    /// the paint's stroke width, cap and join. A stroke width of zero is a
    /// hairline, drawn with Bresenham's algorithm (aliased) or Wu's
    /// algorithm (anti-aliased).
    ///
    /// A hairline (width 0) ignores the stroke cap, like Skia's
    /// `drawLine`/`drawPoints`, which blit hairlines through `PtProcRec`'s
    /// `bw_line_hair_proc` / `aa_line_hair_proc` (`SkScan::HairLine`).
    /// Only hairline *paths* extend their ends for caps (`hair_path`).
    pub fn draw_line(&mut self, p0: Point, p1: Point, paint: &Paint) {
        // SkCanvas::drawPoints quick-rejects non-finite points.
        if ![p0.x, p0.y, p1.x, p1.y].iter().all(|v| v.is_finite()) {
            return;
        }
        if paint.stroke_width() > 0.0 {
            let mut b = PathBuilder::new();
            b.move_to(p0.x, p0.y).line_to(p1.x, p1.y);
            let mut stroke = paint.clone();
            stroke.set_style(Style::Stroke);
            self.draw_path(&b.build(), &stroke);
            return;
        }

        if paint.is_anti_alias() {
            self.draw_line_aa(p0, p1, paint);
        } else {
            self.draw_line_aliased(p0, p1, paint);
        }
    }

    /// Draw an aliased hairline, as Skia's `SkScan::HairLine` does.
    ///
    /// Along the major axis the span is half-open, `[round(a0), round(a1))`
    /// (`SkFDot6Round`), so joined segments do not overlap at shared
    /// vertices and a hairline shorter than a pixel draws nothing. Along the
    /// minor axis a DDA is sampled at each pixel's center and floored
    /// (`horiline` / `vertline`).
    fn draw_line_aliased(&mut self, p0: Point, p1: Point, paint: &Paint) {
        use skia_rs_core::cast::{floor_to_i32, scalar_from_i32};

        let Some((mut start, mut end)) = self.device_segment(p0, p1) else {
            return;
        };
        let source = self.make_source(paint);
        let blend_mode = paint.blend_mode();
        let horizontal = (end.x - start.x).abs() > (end.y - start.y).abs();
        if !horizontal {
            // Treat the mostly-vertical case as horizontal with x and y
            // swapped, swapping back when plotting.
            std::mem::swap(&mut start.x, &mut start.y);
            std::mem::swap(&mut end.x, &mut end.y);
        }
        if start.x > end.x {
            std::mem::swap(&mut start, &mut end);
        }
        let round = |v: Scalar| floor_to_i32(v + 0.5);
        let (first, past_last) = (round(start.x), round(end.x));
        if first >= past_last {
            return; // too short to draw
        }
        // Only walk the part of the major axis inside the device (Skia clips
        // the line before HairLineRgn), so far-off lines cost nothing.
        let extent = if horizontal {
            self.buffer.width
        } else {
            self.buffer.height
        };
        let (first, past_last) = (first.max(0), past_last.min(extent));
        if first >= past_last {
            return;
        }
        let slope = (end.y - start.y) / (end.x - start.x);
        // Minor-axis value at the center of the first pixel.
        let mut minor = slope * (scalar_from_i32(first) + 0.5 - start.x) + start.y;
        for major in first..past_last {
            let row = floor_to_i32(minor);
            let (x, y) = if horizontal {
                (major, row)
            } else {
                (row, major)
            };
            self.blit_pixel_cov(x, y, 255, &source, blend_mode);
            minor += slope;
        }
    }

    /// Draw line with anti-aliasing using Wu's algorithm.
    fn draw_line_aa(&mut self, p0: Point, p1: Point, paint: &Paint) {
        use skia_rs_core::cast::{floor_to_i32, scalar_from_i32};
        // Fractional part in [0, 1) for negative values too
        // (`f32::fract` is negative below zero, which the half-pixel
        // shift below produces near the top/left edges).
        let fpart = |v: Scalar| v - v.floor();
        // Wu's algorithm assumes pixel i is centered at i; Skia's pixel
        // centers are at i + 0.5. Shift by half a pixel so a line at
        // y = 50.5 lands entirely on row 50 (SkScan_Antihair).
        let Some((t0, t1)) = self.device_segment(p0, p1) else {
            return;
        };

        let mut x0 = t0.x - 0.5;
        let mut y0 = t0.y - 0.5;
        let mut x1 = t1.x - 0.5;
        let mut y1 = t1.y - 0.5;

        let source = self.make_source(paint);
        let blend_mode = paint.blend_mode();

        let steep = (y1 - y0).abs() > (x1 - x0).abs();

        if steep {
            std::mem::swap(&mut x0, &mut y0);
            std::mem::swap(&mut x1, &mut y1);
        }

        if x0 > x1 {
            std::mem::swap(&mut x0, &mut x1);
            std::mem::swap(&mut y0, &mut y1);
        }

        let dx = x1 - x0;
        let dy = y1 - y0;
        // dx >= 0 after the swap; a zero extent is handled by the
        // single-column branch below.
        let gradient = if dx > 0.0 { dy / dx } else { 0.0 };

        // A segment inside one column along the major axis covers it once,
        // by its length (as Skia's anti-hairline does for sub-pixel
        // segments); plotting both endpoints there would blend it twice.
        let (first_column, last_column) = (floor_to_i32(x0 + 0.5), floor_to_i32(x1 + 0.5));
        if first_column == last_column {
            let column = first_column;
            let y_mid = f32::midpoint(y0, y1);
            self.plot_wu_endpoint(steep, column, y_mid, dx.min(1.0), &source, blend_mode);
            return;
        }

        // Handle first endpoint
        // Round half up, so endpoints are translation-consistent across
        // zero (`f32::round` rounds half away from zero).
        let xend = (x0 + 0.5).floor();
        let yend = y0 + gradient * (xend - x0);
        let xgap = 1.0 - fpart(x0 + 0.5);
        let xpxl1 = floor_to_i32(xend);

        self.plot_wu_endpoint(steep, xpxl1, yend, xgap, &source, blend_mode);

        let mut intery = yend + gradient;

        // Handle second endpoint
        let xend = (x1 + 0.5).floor();
        let yend = y1 + gradient * (xend - x1);
        let xgap = fpart(x1 + 0.5);
        let xpxl2 = floor_to_i32(xend);

        self.plot_wu_endpoint(steep, xpxl2, yend, xgap, &source, blend_mode);

        // Main loop, limited to the device along the major axis.
        let extent = if steep {
            self.buffer.height
        } else {
            self.buffer.width
        };
        let (first, past_last) = (xpxl1.saturating_add(1).max(0), xpxl2.min(extent));
        // Re-base `intery` to `first` (in floating point: the integer gap
        // can exceed i32 for far-off lines).
        intery += gradient * (scalar_from_i32(first) - scalar_from_i32(xpxl1) - 1.0);
        if steep {
            for x in first..past_last {
                let y = floor_to_i32(intery);
                self.plot_aa(y, x, 1.0 - fpart(intery), &source, blend_mode);
                self.plot_aa(y.saturating_add(1), x, fpart(intery), &source, blend_mode);
                intery += gradient;
            }
        } else {
            for x in first..past_last {
                let y = floor_to_i32(intery);
                self.plot_aa(x, y, 1.0 - fpart(intery), &source, blend_mode);
                self.plot_aa(x, y.saturating_add(1), fpart(intery), &source, blend_mode);
                intery += gradient;
            }
        }
    }

    /// The buffer as a device-space rect.
    const fn device_rect(&self) -> Rect {
        use skia_rs_core::cast::scalar_from_i32;
        Rect::new(
            0.0,
            0.0,
            scalar_from_i32(self.buffer.width),
            scalar_from_i32(self.buffer.height),
        )
    }

    /// The hairline `p0`-`p1` mapped to device space and clipped to the
    /// device (outset by two pixels, so clipped ends stay off-device), as
    /// Skia clips lines before rasterizing them (`SkLineClipper`). This
    /// keeps far-off endpoints from saturating pixel indices or losing f32
    /// precision. `None` when the segment misses the device or is not
    /// finite.
    fn device_segment(&self, p0: Point, p1: Point) -> Option<(Point, Point)> {
        // Under perspective, first keep only the part in front of the w
        // plane (as PerspectiveClip does for paths): points behind it map to
        // flipped coordinates.
        let (p0, p1) = clip_to_w_plane(&self.matrix, p0, p1)?;
        let (a, b) = (self.matrix.map_point(p0), self.matrix.map_point(p1));
        let bounds = (
            -2.0,
            -2.0,
            f64::from(self.buffer.width) + 2.0,
            f64::from(self.buffer.height) + 2.0,
        );
        clip_segment(a, b, bounds)
    }

    /// Plot one Wu endpoint: the pixel pair straddling `yend` in column
    /// `major` (rows and columns swapped for steep lines), weighted by the
    /// endpoint's horizontal gap coverage `xgap`.
    fn plot_wu_endpoint(
        &mut self,
        steep: bool,
        major: i32,
        yend: Scalar,
        xgap: Scalar,
        source: &PixelSource<'_>,
        blend_mode: BlendMode,
    ) {
        use skia_rs_core::cast::floor_to_i32;
        let minor = floor_to_i32(yend);
        let frac = yend - yend.floor();
        let (near, far) = ((1.0 - frac) * xgap, frac * xgap);
        if steep {
            self.plot_aa(minor, major, near, source, blend_mode);
            self.plot_aa(minor.saturating_add(1), major, far, source, blend_mode);
        } else {
            self.plot_aa(major, minor, near, source, blend_mode);
            self.plot_aa(major, minor.saturating_add(1), far, source, blend_mode);
        }
    }

    /// Plot a pixel with fractional coverage for anti-aliasing.
    #[inline]
    fn plot_aa(
        &mut self,
        x: i32,
        y: i32,
        coverage: f32,
        source: &PixelSource<'_>,
        blend_mode: BlendMode,
    ) {
        // NaN coverage compares false and is dropped here too.
        if coverage > 0.0 {
            let cov = skia_rs_core::cast::f32_to_u8_sat(coverage.min(1.0) * 255.0);
            self.blit_pixel_cov(x, y, cov, source, blend_mode);
        }
    }

    /// Draw a horizontal line (fast path with SIMD optimization).
    ///
    /// Uses SIMD-accelerated blitting when available for:
    /// - SSE4.2 on `x86/x86_64` (4 pixels at a time)
    /// - AVX2 on `x86/x86_64` (8 pixels at a time)
    /// - NEON on ARM/AArch64 (4 pixels at a time)
    fn draw_hline(&mut self, x0: i32, x1: i32, y: i32, color: Color, blend_mode: BlendMode) {
        let (clip_x0, clip_y0, clip_x1, clip_y1) = self.span_clip_bounds();
        if y < clip_y0 || y >= clip_y1 || clip_x0 >= clip_x1 {
            return;
        }
        let (start, end) = if x0 < x1 { (x0, x1) } else { (x1, x0) };
        let start = start.max(clip_x0);
        let end = end.min(clip_x1 - 1);
        if start > end {
            return;
        }

        // For advanced clips (region-based or AA), use per-pixel with coverage
        if self.use_advanced_clip {
            // Partial clip coverage blends like every other blit path
            // (lerp toward the blend result for non-SrcOver modes).
            for x in start..=end {
                let coverage = self.get_clip_coverage(x, y);
                self.buffer
                    .blend_pixel_coverage(x, y, color, coverage, blend_mode);
            }
            return;
        }

        // `span_clip_bounds` clamps to the buffer, so the span is in range;
        // `get_mut` keeps this panic-free even if the buffer's public fields
        // were made inconsistent.
        if blend_mode == BlendMode::SrcOver {
            let row_offset = usize::try_from(y).unwrap_or(0) * self.buffer.stride;
            let start_offset = row_offset + usize::try_from(start).unwrap_or(0) * 4;
            let end_offset = row_offset + (usize::try_from(end).unwrap_or(0) + 1) * 4;
            if let Some(span) = self.buffer.pixels.get_mut(start_offset..end_offset) {
                crate::simd::fill_span_solid(span, color);
                return;
            }
        }

        // For other blend modes, use per-pixel blending
        for x in start..=end {
            self.buffer.blend_pixel(x, y, color, blend_mode);
        }
    }

    /// Returns true when the CTM maps axis-aligned rects to axis-aligned
    /// rects without rotation/skew (`map_rect` is then exact).
    fn matrix_is_axis_aligned(&self) -> bool {
        self.matrix.skew_x() == 0.0 && self.matrix.skew_y() == 0.0
    }

    /// Draw a filled rectangle.
    ///
    /// Under a non-axis-aligned CTM the rect is converted to a path and
    /// scan-converted as the mapped quad; only the axis-aligned case may use
    /// `map_rect` (which would otherwise fill the quad's bounding box).
    pub fn fill_rect(&mut self, rect: &Rect, paint: &Paint) {
        use skia_rs_core::cast::round_to_i32;
        // Perspective maps a rect to a quadrilateral, not its bounding box.
        if !self.matrix_is_axis_aligned() || self.matrix.has_perspective() || paint.is_anti_alias()
        {
            let mut b = PathBuilder::new();
            b.add_rect(rect);
            self.fill_path(&b.build(), paint);
            return;
        }

        let transformed = self.matrix.map_rect(rect);

        let x0 = round_to_i32(transformed.left);
        let x1 = round_to_i32(transformed.right);
        // Rows outside the buffer draw nothing; limiting them keeps huge or
        // far-off rects from looping over billions of empty rows.
        let y0 = round_to_i32(transformed.top).max(0);
        let y1 = round_to_i32(transformed.bottom).min(self.buffer.height);

        let blend_mode = paint.blend_mode();
        let source = self.make_source(paint);
        // Only the rows/columns inside the clip are visited, however large
        // the rectangle is.
        let (clip_x0, clip_y0, clip_x1, clip_y1) = self.clip_pixel_bounds();
        let (x0, x1) = (x0.max(clip_x0), x1.min(clip_x1));
        for y in y0.max(clip_y0)..y1.min(clip_y1) {
            self.blit_span(x0, x1, y, &source, blend_mode);
        }
    }

    /// Fill a **device-space** rectangle with `paint`, bypassing the CTM for
    /// geometry while still sampling any shader through the CTM (local
    /// space). Used by `clear`/`drawColor`/`drawPaint`, which fill the device
    /// clip regardless of the matrix (`SkDraw::drawPaint`).
    pub fn fill_device_rect(&mut self, rect: &Rect, paint: &Paint) {
        use skia_rs_core::cast::round_to_i32;
        let x0 = round_to_i32(rect.left).saturating_sub(self.origin.0);
        let x1 = round_to_i32(rect.right).saturating_sub(self.origin.0);
        let y0 = round_to_i32(rect.top).saturating_sub(self.origin.1).max(0);
        let y1 = round_to_i32(rect.bottom)
            .saturating_sub(self.origin.1)
            .min(self.buffer.height);

        let blend_mode = paint.blend_mode();
        let source = self.make_source(paint);
        // Only the rows/columns inside the clip are visited, however large
        // the rectangle is.
        let (clip_x0, clip_y0, clip_x1, clip_y1) = self.clip_pixel_bounds();
        let (x0, x1) = (x0.max(clip_x0), x1.min(clip_x1));
        for y in y0.max(clip_y0)..y1.min(clip_y1) {
            self.blit_span(x0, x1, y, &source, blend_mode);
        }
    }

    /// Draw a stroked rectangle, honoring the paint's stroke width.
    ///
    /// Width 0 is a hairline (single-pixel outline); positive widths build
    /// the stroke outline via `skia-rs-path`'s `stroke_to_fill` and fill it.
    pub fn stroke_rect(&mut self, rect: &Rect, paint: &Paint) {
        if paint.stroke_width() > 0.0 {
            let mut b = PathBuilder::new();
            b.add_rect(rect);
            self.stroke_path(&b.build(), paint);
            return;
        }

        // SkDraw::drawRect: an aliased hairline rect under a rect-preserving
        // CTM (rectStaysRect: scale/translate or a 90-degree rotation) is
        // blitted by SkScan::HairRect as a closed pixel frame. Other
        // hairline rects are four hairline segments, as in Skia:
        // SkScan::AntiHairRect is a 5-point AntiHairLine polyline (drawn
        // segment by segment, so AA corners blend twice there too), and a
        // non-rect-preserving CTM goes through hair_path's per-segment
        // HairLine.
        if !paint.is_anti_alias() && self.matrix.rect_stays_rect() {
            self.hair_rect(rect, paint);
            return;
        }

        let tl = Point::new(rect.left, rect.top);
        let tr = Point::new(rect.right, rect.top);
        let bl = Point::new(rect.left, rect.bottom);
        let br = Point::new(rect.right, rect.bottom);

        self.draw_line(tl, tr, paint);
        self.draw_line(tr, br, paint);
        self.draw_line(br, bl, paint);
        self.draw_line(bl, tl, paint);
    }

    /// `SkScan::HairRect`: blit the one-pixel frame of the device rect,
    /// spanning pixels `floor(left)..=floor(right)` and
    /// `floor(top)..=floor(bottom)` (a solid block when either side is at
    /// most two pixels).
    fn hair_rect(&mut self, rect: &Rect, paint: &Paint) {
        use skia_rs_core::cast::floor_to_i32;
        let dev = self.matrix.map_rect(rect);
        // Trim to the device outset by one (Skia intersects with the clip
        // bounds outset by 1) so the integer extents cannot overflow.
        let (w, h) = (self.buffer.width, self.buffer.height);
        if w <= 0 || h <= 0 {
            return;
        }
        let trim = |v: Scalar, hi: i32| floor_to_i32(v).clamp(-1, hi.saturating_add(1));
        let (left, top) = (trim(dev.left, w), trim(dev.top, h));
        let (right, bottom) = (trim(dev.right + 1.0, w), trim(dev.bottom + 1.0, h));
        if left >= right || top >= bottom {
            return;
        }
        let source = self.make_source(paint);
        let blend_mode = paint.blend_mode();
        if right - left <= 2 || bottom - top <= 2 {
            for y in top..bottom {
                self.blit_span(left, right, y, &source, blend_mode);
            }
            return;
        }
        self.blit_span(left, right, top, &source, blend_mode);
        for y in top + 1..bottom - 1 {
            self.blit_span(left, left + 1, y, &source, blend_mode);
            self.blit_span(right - 1, right, y, &source, blend_mode);
        }
        self.blit_span(left, right, bottom - 1, &source, blend_mode);
    }

    /// Draw a rectangle (filled or stroked based on paint style).
    pub fn draw_rect(&mut self, rect: &Rect, paint: &Paint) {
        // SkCanvas::drawRect quick-rejects rects with non-finite edges.
        if !rect.is_finite() {
            return;
        }
        match paint.style() {
            Style::Fill => self.fill_rect(rect, paint),
            Style::Stroke => self.stroke_rect(rect, paint),
            Style::StrokeAndFill => {
                let mut b = PathBuilder::new();
                b.add_rect(rect);
                self.stroke_and_fill_path(&b.build(), paint);
            }
        }
    }

    /// Draw a filled circle with disjoint per-row spans.
    ///
    /// Each row is emitted exactly once (analytic half-width per scanline),
    /// so translucent paints are blended exactly once per pixel — the old
    /// midpoint-octant loop emitted overlapping rows.
    ///
    /// Assumes a translate + uniform-scale CTM; [`draw_circle`](Self::draw_circle) routes any
    /// other matrix through the path pipeline.
    pub fn fill_circle(&mut self, center: Point, radius: Scalar, paint: &Paint) {
        use skia_rs_core::cast::{ceil_to_i32, floor_to_i32, round_to_i32, scalar_from_i32};
        let tc = self.matrix.map_point(center);
        let r = radius * self.matrix.scale_x().abs();
        if !point_is_finite(tc) || !r.is_finite() || r <= 0.0 {
            return;
        }

        let source = self.make_source(paint);
        let blend_mode = paint.blend_mode();

        let (_, clip_y0, _, clip_y1) = self.clip_pixel_bounds();
        let y0 = floor_to_i32(tc.y - r).max(clip_y0);
        let y1 = ceil_to_i32(tc.y + r).min(clip_y1);
        for y in y0..y1 {
            let dy = scalar_from_i32(y) + 0.5 - tc.y;
            if dy.abs() > r {
                continue;
            }
            let half = (r * r - dy * dy).sqrt();
            let x0 = round_to_i32(tc.x - half);
            let x1 = round_to_i32(tc.x + half);
            self.blit_span(x0, x1, y, &source, blend_mode);
        }
    }

    /// Draw a hairline (width 0) stroked circle.
    ///
    /// Every plotted pixel goes through the clip. Circles that miss the clip
    /// are rejected up front and very large ones are routed through the
    /// (clip-bounded) hairline path pipeline, so the cost never scales with
    /// an off-surface radius.
    pub fn stroke_circle(&mut self, center: Point, radius: Scalar, paint: &Paint) {
        // Skia strokes circles as conic paths (a hairline circle goes
        // through hair_path), which also honors the clip and shader.
        let mut b = PathBuilder::new();
        b.add_circle(center.x, center.y, radius);
        self.stroke_path(&b.build(), paint);
    }

    /// Draw a circle (filled or stroked based on paint style).
    ///
    /// The analytic circle fast paths are only valid for a translate +
    /// uniform-scale CTM. Any other matrix (rotation, skew, non-uniform
    /// scale) converts the circle to a conic path and maps it through the
    /// full CTM via the path pipeline (an ellipse under non-uniform scale).
    pub fn draw_circle(&mut self, center: Point, radius: Scalar, paint: &Paint) {
        let m = &self.matrix;
        let uniform = m.skew_x() == 0.0
            && m.skew_y() == 0.0
            && (m.scale_x().abs() - m.scale_y().abs()).abs() <= 1e-6;
        let needs_path = !uniform
            || m.has_perspective()
            || (paint.style() != Style::Fill && paint.stroke_width() > 0.0)
            || paint.style() == Style::StrokeAndFill;
        if needs_path {
            let mut b = PathBuilder::new();
            b.add_circle(center.x, center.y, radius);
            self.draw_path(&b.build(), paint);
            return;
        }

        if paint.is_anti_alias() {
            self.draw_circle_aa(center, radius, paint);
        } else {
            match paint.style() {
                Style::Fill => self.fill_circle(center, radius, paint),
                // Hairline stroke (width 0).
                Style::Stroke => self.stroke_circle(center, radius, paint),
                // StrokeAndFill is routed through the path pipeline above.
                Style::StrokeAndFill => unreachable!(),
            }
        }
    }

    /// Draw an anti-aliased circle.
    ///
    /// Only pixels inside the clip are visited, and the paint's shader (if
    /// any) is sampled per pixel like every other fill.
    fn draw_circle_aa(&mut self, center: Point, radius: Scalar, paint: &Paint) {
        use skia_rs_core::cast::{ceil_to_i32, f32_to_u8_sat, floor_to_i32, scalar_from_i32};
        let tc = self.matrix.map_point(center);
        let cx = tc.x;
        let cy = tc.y;
        let r = radius * self.matrix.scale_x().abs();
        if !point_is_finite(tc) || !r.is_finite() {
            return;
        }
        // An empty circle is Skia's empty oval: nothing for fills and butt
        // hairlines, but hair_path extends a degenerate contour's ends for
        // round/square caps, drawing a dot (as the aliased path does).
        if r <= 0.0 {
            if paint.style() == Style::Stroke
                && paint.stroke_cap() != skia_rs_paint::StrokeCap::Butt
            {
                let mut b = PathBuilder::new();
                b.add_circle(center.x, center.y, 0.0);
                self.stroke_path(&b.build(), paint);
            }
            return;
        }

        let source = self.make_source(paint);
        let blend_mode = paint.blend_mode();

        // Bounding box of the (stroked) circle, clamped to the clip.
        let reach = match paint.style() {
            Style::Fill => r + 1.0,
            Style::Stroke | Style::StrokeAndFill => r + paint.stroke_width().max(1.0) / 2.0 + 1.0,
        };
        let (clip_x0, clip_y0, clip_x1, clip_y1) = self.clip_pixel_bounds();
        let min_x = floor_to_i32(cx - reach).max(clip_x0);
        let max_x = ceil_to_i32(cx + reach).saturating_add(1).min(clip_x1);
        let min_y = floor_to_i32(cy - reach).max(clip_y0);
        let max_y = ceil_to_i32(cy + reach).saturating_add(1).min(clip_y1);

        // Coverage of a disc of radius `disc_r` at distance `dist` from its
        // center (1px linear ramp across the edge).
        let disc_coverage = |dist: f32, disc_r: f32| -> f32 {
            if dist <= disc_r - 0.5 {
                1.0
            } else if dist >= disc_r + 0.5 {
                0.0
            } else {
                1.0 - (dist - (disc_r - 0.5))
            }
        };

        match paint.style() {
            Style::Fill => {
                for py in min_y..max_y {
                    for px in min_x..max_x {
                        let dx = scalar_from_i32(px) + 0.5 - cx;
                        let dy = scalar_from_i32(py) + 0.5 - cy;
                        let coverage = disc_coverage(dx.hypot(dy), r);
                        if coverage > 0.0 {
                            let cov = f32_to_u8_sat(coverage * 255.0);
                            self.blit_pixel_cov(px, py, cov, &source, blend_mode);
                        }
                    }
                }
            }
            Style::Stroke => {
                let stroke_width = paint.stroke_width().max(1.0);
                let outer_r = r + stroke_width / 2.0;
                let inner_r = (r - stroke_width / 2.0).max(0.0);

                for py in min_y..max_y {
                    for px in min_x..max_x {
                        let dx = scalar_from_i32(px) + 0.5 - cx;
                        let dy = scalar_from_i32(py) + 0.5 - cy;
                        let dist = dx.hypot(dy);
                        let coverage = disc_coverage(dist, outer_r) - disc_coverage(dist, inner_r);
                        if coverage > 0.0 {
                            let cov = f32_to_u8_sat(coverage * 255.0);
                            self.blit_pixel_cov(px, py, cov, &source, blend_mode);
                        }
                    }
                }
            }
            Style::StrokeAndFill => {
                self.draw_circle_aa(center, radius, &{
                    let mut p = paint.clone();
                    p.set_style(Style::Fill);
                    p
                });
                self.draw_circle_aa(center, radius, &{
                    let mut p = paint.clone();
                    p.set_style(Style::Stroke);
                    p
                });
            }
        }
    }

    /// Draw an oval (conic-based geometry via the path crate).
    pub fn draw_oval(&mut self, rect: &Rect, paint: &Paint) {
        // SkCanvas::drawOval sorts the rect first (an inverted rect still
        // draws its oval).
        let rect = &Rect::new(
            rect.left.min(rect.right),
            rect.top.min(rect.bottom),
            rect.left.max(rect.right),
            rect.top.max(rect.bottom),
        );
        let center = Point::new(
            f32::midpoint(rect.left, rect.right),
            f32::midpoint(rect.top, rect.bottom),
        );
        let rx = rect.width() / 2.0;
        let ry = rect.height() / 2.0;

        // Only an exact circle takes the circle path: a tolerance in local
        // units can be many pixels once the matrix scales it up.
        #[allow(
            clippy::float_cmp,
            reason = "exactly equal radii are a circle; any difference is an ellipse"
        )]
        let circle = rx == ry;
        if circle {
            self.draw_circle(center, rx, paint);
        } else {
            // Conic-based oval geometry (Task 2's conic-aware add_oval).
            let mut b = PathBuilder::new();
            b.add_oval(rect);
            self.draw_path(&b.build(), paint);
        }
    }

    /// Draw a path.
    pub fn draw_path(&mut self, path: &Path, paint: &Paint) {
        match paint.style() {
            Style::Fill => self.fill_path(path, paint),
            Style::Stroke => self.stroke_path(path, paint),
            Style::StrokeAndFill => self.stroke_and_fill_path(path, paint),
        }
    }

    /// Stroke a path, honoring the paint's stroke width.
    ///
    /// Positive widths build the stroke outline in local space via
    /// `skia-rs-path`'s `stroke_to_fill` (Task 2) and fill it through the
    /// normal (matrix-aware, clipped, AA-aware) fill pipeline. Width 0
    /// remains a hairline.
    fn stroke_path(&mut self, path: &Path, paint: &Paint) {
        // Positive widths always fill the stroke outline, even sub-pixel
        // ones. Skia's SkDrawTreatAsHairline instead draws thin AA strokes
        // with its hairline blitters (modulating alpha by the width), which
        // blend each polyline pixel once; this rasterizer's hairlines draw
        // segment by segment. Filling the anti-aliased outline gives the
        // same coverage while keeping the caps and one blend per pixel.
        if paint.stroke_width() > 0.0 {
            if let Some(outline) = self.visible_stroke_outline(path, paint) {
                self.fill_path(&outline, paint);
            }
            return;
        }
        self.stroke_path_hairline(path, paint);
    }

    /// The stroke outline of `path`, built for what can be seen of it.
    ///
    /// The stroker is given the clip in local coordinates, so a curve far
    /// larger than the surface, or a path of very many contours (a dashed
    /// line that runs far off the surface), costs about what is visible:
    /// neither the stroker nor the scan converter works on the rest.
    fn visible_stroke_outline(&self, path: &Path, paint: &Paint) -> Option<Path> {
        // A matrix with a non-finite entry maps every point of the outline
        // to a non-finite one: there is nothing to scan, so nothing to
        // build either.
        if !self.matrix.values.iter().all(|v| v.is_finite()) {
            return None;
        }
        stroke_outline(
            path,
            paint,
            self.res_scale(),
            self.local_visible_rect().as_ref(),
        )
    }

    /// The clip in local coordinates, with a margin for anti-aliasing.
    /// `None` when it cannot be computed (perspective, a singular matrix, an
    /// empty clip), which means "do not cull".
    fn local_visible_rect(&self) -> Option<Rect> {
        use skia_rs_core::cast::scalar_from_i32;
        if self.matrix.has_perspective() {
            return None;
        }
        let inverse = self.matrix.invert()?;
        // Two pixels of margin for anti-aliasing and rounding. The buffer
        // rectangle and its device position are both covered, so the result
        // is conservative whichever the matrix maps to.
        let visible = self.visible_rect(2.0)?;
        let (ox, oy) = (
            scalar_from_i32(self.origin.0),
            scalar_from_i32(self.origin.1),
        );
        let device = Rect::new(
            visible.left.min(visible.left + ox),
            visible.top.min(visible.top + oy),
            visible.right.max(visible.right + ox),
            visible.bottom.max(visible.bottom + oy),
        );
        let local = inverse.map_rect(&device);
        local.is_finite().then_some(local)
    }

    /// The scale strokes are approximated for, as Skia's
    /// `SkMatrixPriv::ComputeResScaleForStroking`: the longer of the
    /// matrix's 2x2 column vectors (perspective is ignored), capped at 1e5,
    /// or 1 when that is not finite and positive. Curves, round joins and
    /// round caps are then accurate in device pixels, whatever the CTM
    /// magnifies them by.
    fn res_scale(&self) -> Scalar {
        const MAX_STROKE_SCALE: Scalar = 1e5;
        let v = &self.matrix.values;
        let sx = v[Matrix::SCALE_X].hypot(v[Matrix::SKEW_Y]);
        let sy = v[Matrix::SKEW_X].hypot(v[Matrix::SCALE_Y]);
        let scale = sx.max(sy);
        if sx.is_finite() && sy.is_finite() && scale > 0.0 {
            scale.min(MAX_STROKE_SCALE)
        } else {
            1.0
        }
    }

    /// `StrokeAndFill`: fill the union of the fill geometry and the stroke
    /// outline exactly once, so translucent paints don't double-blend the
    /// overlap (`SkStrokeRec::kStrokeAndFill_Style`).
    ///
    /// The union is taken by the scan converter, on the spans of each
    /// scanline ([`FillSpans`]), so the draw costs one scan of the path and
    /// one of its outline. (A boolean path operation here cost tens of
    /// times a plain stroke, and failed on open contours.)
    fn stroke_and_fill_path(&mut self, path: &Path, paint: &Paint) {
        if paint.stroke_width() <= 0.0 {
            // Hairline StrokeAndFill degenerates to a plain fill.
            self.fill_path(path, paint);
            return;
        }
        let Some(outline) = self.visible_stroke_outline(path, paint) else {
            self.fill_path(path, paint);
            return;
        };
        self.fill_path_with_outline(path, Some(&outline), paint);
    }

    /// Draw one hairline curve segment from `start`: `eval` gives the local
    /// point at `t`, `end` the exact end point. `points` is a reusable
    /// buffer.
    fn hairline_curve(
        &mut self,
        points: &mut Vec<Point>,
        hull: &[Point],
        eval: impl Fn(Scalar) -> Point,
        end: Point,
        paint: &Paint,
    ) {
        let start = hull[0];
        let device = self.device_rect();
        flatten_curve_culled(points, eval, end, &self.matrix, hull, Some(&device));
        let mut prev = start;
        for &p in points.iter() {
            self.draw_line(prev, p, paint);
            prev = p;
        }
    }

    /// Stroke a path as a hairline (width 0) by walking its flattened
    /// segments with the line rasterizer.
    #[allow(
        clippy::similar_names,
        reason = "t/mt (parameter and its complement) and per-segment prev_t/prev_mt are the standard Bezier-flattening parameter names"
    )]
    fn stroke_path_hairline(&mut self, path: &Path, paint: &Paint) {
        // Skia's hair_path extends segments for non-butt caps (extend_pts):
        // 0.5 device px for square caps, pi/8 for round. Extension happens
        // in device space, per segment: a segment that starts a contour
        // extends its start, one that ends a contour extends its end, and
        // closed contours only extend degenerate segments.
        let cap_outset = match paint.stroke_cap() {
            skia_rs_paint::StrokeCap::Butt => None,
            skia_rs_paint::StrokeCap::Square => Some(0.5),
            skia_rs_paint::StrokeCap::Round => Some(std::f32::consts::PI / 8.0),
        };
        let caps = cap_outset.and_then(|outset| {
            self.matrix.invert().map(|inverse| HairlineCaps {
                matrix: self.matrix,
                inverse,
                outset,
            })
        });
        // Lookahead (contour ends, closed contours) reads the verb array,
        // which lines up one-to-one with the element iterator.
        let verbs = path.verbs();

        let mut current = Point::zero();
        let mut contour_start = Point::zero();
        let mut closed = false;
        let mut prev_is_move = false;
        // Reused by every curve in the path (no per-segment allocation).
        let mut curve_points: Vec<Point> = Vec::new();

        for (index, element) in path.iter().enumerate() {
            let ends_contour =
                matches!(verbs.get(index + 1), None | Some(Verb::Move | Verb::Close));
            // Extend `pts` when this segment is capped (hair_path's
            // `!isClosed || degenerate` condition).
            let extend = |pts: &mut [Point]| {
                if let Some(caps) = &caps {
                    let degenerate = pts.iter().all(|q| *q == pts[0]);
                    if !closed || degenerate {
                        caps.extend(pts, prev_is_move, ends_contour);
                    }
                }
            };
            match element {
                PathElement::Move(p) => {
                    current = p;
                    contour_start = p;
                    closed = contour_is_closed(verbs.get(index + 1..).unwrap_or_default());
                }
                PathElement::Line(p) => {
                    let mut pts = [current, p];
                    extend(&mut pts);
                    self.draw_line(pts[0], pts[1], paint);
                    current = p;
                }
                // Every curve is flattened against a device-pixel error bound
                // (as in edge collection), so hairlines stay smooth under any
                // CTM rather than showing fixed-step facets when magnified.
                PathElement::Quad(ctrl, end) => {
                    let mut pts = [current, ctrl, end];
                    extend(&mut pts);
                    let [a, b, c] = pts;
                    self.hairline_curve(
                        &mut curve_points,
                        &pts,
                        |t| quad_point(t, 1.0 - t, a, b, c),
                        c,
                        paint,
                    );
                    current = end;
                }
                PathElement::Conic(ctrl, end, weight) => {
                    let mut pts = [current, ctrl, end];
                    extend(&mut pts);
                    let [a, b, c] = pts;
                    self.hairline_curve(
                        &mut curve_points,
                        &pts,
                        |t| conic_point(a, b, c, weight, t),
                        c,
                        paint,
                    );
                    current = end;
                }
                PathElement::Cubic(c1, c2, end) => {
                    let mut pts = [current, c1, c2, end];
                    extend(&mut pts);
                    let [a, b, c, d] = pts;
                    self.hairline_curve(
                        &mut curve_points,
                        &pts,
                        |t| cubic_point(t, 1.0 - t, a, b, c, d),
                        d,
                        paint,
                    );
                    current = end;
                }
                PathElement::Close => {
                    let mut pts = [current, contour_start];
                    // hair_path caps a moveTo/close pair (a degenerate
                    // contour) to match SVG's dot for zero-length subpaths.
                    if prev_is_move && let Some(caps) = &caps {
                        caps.extend(&mut pts, true, ends_contour);
                    }
                    if pts[0] != pts[1] {
                        self.draw_line(pts[0], pts[1], paint);
                    }
                    current = contour_start;
                    // Segments after a Close (without a Move) form a new
                    // contour from the same start: Skia injects a moveTo, so
                    // the cap state is that of a fresh contour.
                    closed = contour_is_closed(verbs.get(index + 1..).unwrap_or_default());
                }
            }
            prev_is_move = matches!(element, PathElement::Move(_) | PathElement::Close);
        }
    }

    /// Fill a path, routing anti-aliased paints through [`fill_path_aa`]
    /// (`paint.isAntiAlias()` selects the AA blitter in `SkDraw::drawPath`).
    fn fill_path(&mut self, path: &Path, paint: &Paint) {
        self.fill_path_with_outline(path, None, paint);
    }

    /// Fill `path`, united with `outline` (its stroke outline, filled by
    /// the non-zero rule) when there is one.
    fn fill_path_with_outline(&mut self, path: &Path, outline: Option<&Path>, paint: &Paint) {
        // SkPathPriv::PerspectiveClip: under perspective, geometry at or
        // behind the w = 0 plane maps to flipped or non-finite points, so the
        // path is first clipped to w > kW0PlaneDistance in local space.
        let clipped = perspective_clip(path, &self.matrix);
        let path = clipped.as_ref().unwrap_or(path);
        let clipped_outline = outline.and_then(|o| perspective_clip(o, &self.matrix));
        let outline = clipped_outline.as_ref().or(outline);

        // Nothing is visible through an empty clip (not even an inverse fill).
        let Some(visible) = self.visible_rect(0.0) else {
            return;
        };
        let edges = collect_edges(path, &self.matrix, &visible);
        let outline_edges = outline.map(|o| collect_edges(o, &self.matrix, &visible));
        let fill_type = path.fill_type();
        if edges.is_empty()
            && outline_edges.as_ref().is_none_or(Vec::is_empty)
            && !fill_type.is_inverse()
        {
            return;
        }
        // Rows either edge list reaches.
        let rows = match (
            edges_y_range(&edges),
            outline_edges.as_deref().and_then(edges_y_range),
        ) {
            (Some(a), Some(b)) => Some((a.0.min(b.0), a.1.max(b.1))),
            (a, b) => a.or(b),
        };
        let mut spans = FillSpans::new(&edges, fill_type, outline_edges.as_deref());
        if paint.is_anti_alias() {
            self.fill_spans_aa(&mut spans, rows, paint);
        } else {
            self.fill_spans_bw(&mut spans, rows, paint);
        }
    }

    /// Fill spans without anti-aliasing.
    ///
    /// Scanline algorithm sampling pixel centers; supports all four fill
    /// types (the inverse types fill the complement of the path within the
    /// clip), shaders (sampled in local space), and the full clip stack.
    /// `rows` is the vertical extent of the edges, if there are any.
    #[allow(
        clippy::similar_names,
        reason = "clip_x0/clip_y0/clip_x1/clip_y1 are the natural names for a 2D clip-rect bound tuple"
    )]
    fn fill_spans_bw(
        &mut self,
        source_spans: &mut FillSpans<'_>,
        rows: Option<(f32, f32)>,
        paint: &Paint,
    ) {
        use skia_rs_core::cast::{ceil_to_i32, floor_to_i32, round_to_i32, scalar_from_i32};
        let inverse = source_spans.fill_type.is_inverse();
        let source = self.make_source(paint);
        let blend_mode = paint.blend_mode();

        let (clip_x0, clip_y0, clip_x1, clip_y1) = self.clip_pixel_bounds();
        let mut spans: Vec<(f32, f32)> = Vec::new();

        // Row range: inverse fills cover the whole clip; regular fills only
        // the path's vertical extent (clamped to the clip).
        let (y_min, y_max) = match (inverse, rows) {
            (true, _) => (clip_y0, clip_y1),
            (false, None) => return,
            (false, Some((ymin, ymax))) => (
                floor_to_i32(ymin).max(clip_y0),
                ceil_to_i32(ymax).min(clip_y1),
            ),
        };

        for y in y_min..y_max {
            let scanline = scalar_from_i32(y) + 0.5;
            source_spans.spans_at(scanline, &mut spans);
            let mut int_spans: Vec<(i32, i32)> = spans
                .iter()
                .map(|&(a, b)| (round_to_i32(a), round_to_i32(b)))
                .filter(|&(a, b)| a < b)
                .collect();

            if inverse {
                // Complement of the spans within the clip's x range.
                let mut comp = Vec::new();
                let mut cursor = clip_x0;
                for &(a, b) in &int_spans {
                    let a = a.clamp(clip_x0, clip_x1);
                    let b = b.clamp(clip_x0, clip_x1);
                    if a > cursor {
                        comp.push((cursor, a));
                    }
                    cursor = cursor.max(b);
                }
                if cursor < clip_x1 {
                    comp.push((cursor, clip_x1));
                }
                int_spans = comp;
            }

            for (x0, x1) in int_spans {
                self.blit_span(x0, x1, y, &source, blend_mode);
            }
        }
    }

    /// Fill a path with anti-aliasing (4x vertical supersampling with
    /// analytic horizontal coverage).
    ///
    /// Edges past their `y_max` contribute nothing (spans are recomputed per
    /// sample scanline), the clip is applied per pixel, shaders sample in
    /// local space, and inverse fill types fill the complement within the
    /// clip.
    pub fn fill_path_aa(&mut self, path: &Path, paint: &Paint) {
        let Some(visible) = self.visible_rect(0.0) else {
            return;
        };
        let edges = collect_edges(path, &self.matrix, &visible);
        let mut spans = FillSpans::new(&edges, path.fill_type(), None);
        self.fill_spans_aa(&mut spans, edges_y_range(&edges), paint);
    }

    /// Fill spans with anti-aliasing; see [`Self::fill_path_aa`]. `rows` is
    /// the vertical extent of the edges, if there are any.
    #[allow(
        clippy::similar_names,
        reason = "clip_x0/clip_y0/clip_x1/clip_y1 are the natural names for a 2D clip-rect bound tuple"
    )]
    fn fill_spans_aa(
        &mut self,
        spans: &mut FillSpans<'_>,
        rows: Option<(f32, f32)>,
        paint: &Paint,
    ) {
        use skia_rs_core::cast::{ceil_to_i32, f32_to_u8_sat, floor_to_i32};

        let inverse = spans.fill_type.is_inverse();
        let source = self.make_source(paint);
        let blend_mode = paint.blend_mode();

        let (clip_x0, clip_y0, clip_x1, clip_y1) = self.clip_pixel_bounds();
        let (y_min, y_max) = match (inverse, rows) {
            (true, _) => (clip_y0, clip_y1),
            (false, None) => return,
            (false, Some((ymin, ymax))) => (
                floor_to_i32(ymin).max(clip_y0),
                ceil_to_i32(ymax).min(clip_y1),
            ),
        };

        let row_width = usize::try_from(clip_x1 - clip_x0).unwrap_or(0);
        let mut coverage = vec![0.0f32; row_width];

        for y in y_min..y_max {
            // Only the cells the row's spans touched are visited (and
            // cleared for the next row): a small shape in a wide clip costs
            // its own width per row, not the clip's. An inverse fill covers
            // the whole row.
            let touched = add_row_coverage(spans, y, clip_x0, &mut coverage);
            let visit = if inverse { 0..row_width } else { touched };
            #[cfg(test)]
            AA_ROW_CELLS_VISITED.with(|n| n.set(n.get() + visit.len()));
            for i in visit.clone() {
                let mut cov = coverage[i].min(1.0);
                if inverse {
                    cov = 1.0 - cov;
                }
                if cov > 0.0 {
                    let x = clip_x0 + i32::try_from(i).unwrap_or(i32::MAX);
                    let cov8 = f32_to_u8_sat(cov * 255.0);
                    self.blit_pixel_cov(x, y, cov8, &source, blend_mode);
                }
            }
            coverage[visit].fill(0.0);
        }
    }
}

/// Build the stroke outline for `path` from the paint's stroke parameters
/// (width, cap, join, miter limit), accurate at `res_scale` (see
/// `Rasterizer::res_scale`) and, when `visible` (local coordinates) is
/// given, complete only where it can be seen. Delegates to `skia-rs-path`'s
/// stroker.
fn stroke_outline(
    path: &Path,
    paint: &Paint,
    res_scale: Scalar,
    visible: Option<&Rect>,
) -> Option<Path> {
    use skia_rs_path::{StrokeCap, StrokeJoin, StrokeParams};

    let cap = match paint.stroke_cap() {
        skia_rs_paint::StrokeCap::Butt => StrokeCap::Butt,
        skia_rs_paint::StrokeCap::Round => StrokeCap::Round,
        skia_rs_paint::StrokeCap::Square => StrokeCap::Square,
    };
    let join = match paint.stroke_join() {
        skia_rs_paint::StrokeJoin::Miter => StrokeJoin::Miter,
        skia_rs_paint::StrokeJoin::Round => StrokeJoin::Round,
        skia_rs_paint::StrokeJoin::Bevel => StrokeJoin::Bevel,
    };
    let params = StrokeParams::new(paint.stroke_width())
        .with_cap(cap)
        .with_join(join)
        .with_miter_limit(paint.stroke_miter());
    visible
        .map_or_else(
            || skia_rs_path::stroke_to_fill_bounded(path, &params, res_scale, usize::MAX),
            |visible| {
                skia_rs_path::stroke_to_fill_culled(path, &params, res_scale, usize::MAX, visible)
            },
        )
        .ok()
}

/// Accumulate the anti-aliased coverage (0.0-1.0) of pixel row `y` into
/// `coverage`, whose first element is pixel column `x_origin`.
///
/// 4x vertical supersampling with analytic horizontal coverage; `coverage`
/// is overwritten. Shared by the AA fill and the AA clip mask so both agree
/// on edge pixels. Rows must be visited top to bottom (see
/// [`ActiveEdges::spans_at`]).
fn accumulate_row_coverage(
    source: &mut FillSpans<'_>,
    y: i32,
    x_origin: i32,
    coverage: &mut [f32],
) {
    coverage.fill(0.0);
    add_row_coverage(source, y, x_origin, coverage);
}

#[cfg(test)]
thread_local! {
    /// Row cells [`fill_spans_aa`](Rasterizer::fill_spans_aa) visited, for
    /// tests of its cost.
    static AA_ROW_CELLS_VISITED: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// [`accumulate_row_coverage`] adding to `coverage` as it is (the caller
/// clears it), returning the range of cells it may have touched (empty
/// when none).
fn add_row_coverage(
    source: &mut FillSpans<'_>,
    y: i32,
    x_origin: i32,
    coverage: &mut [f32],
) -> std::ops::Range<usize> {
    use skia_rs_core::cast::{ceil_to_i32, floor_to_i32, scalar_from_i32};
    const SAMPLE_OFFSETS: [f32; 4] = [0.125, 0.375, 0.625, 0.875];

    let (mut lo, mut hi) = (usize::MAX, 0);
    let x_end = x_origin.saturating_add(i32::try_from(coverage.len()).unwrap_or(i32::MAX));
    let (left_edge, right_edge) = (scalar_from_i32(x_origin), scalar_from_i32(x_end));

    let mut spans: Vec<(f32, f32)> = Vec::new();
    for &offset in &SAMPLE_OFFSETS {
        let scanline = scalar_from_i32(y) + offset;
        source.spans_at(scanline, &mut spans);
        for &(x0, x1) in &spans {
            // `max`/`min` also discard NaN intersections.
            let x0 = x0.max(left_edge);
            let x1 = x1.min(right_edge);
            if x0 >= x1 {
                continue;
            }
            let px_start = floor_to_i32(x0).max(x_origin);
            let px_end = ceil_to_i32(x1).min(x_end);
            if px_start < px_end {
                let index = |x: i32| usize::try_from(x - x_origin).unwrap_or(0);
                lo = lo.min(index(px_start));
                hi = hi.max(index(px_end).min(coverage.len()));
            }
            for x in px_start..px_end {
                let l = scalar_from_i32(x).max(x0);
                let r = scalar_from_i32(x + 1).min(x1);
                if let Some(cell) = usize::try_from(x - x_origin)
                    .ok()
                    .and_then(|i| coverage.get_mut(i))
                {
                    *cell = (r - l).max(0.0).mul_add(0.25, *cell);
                }
            }
        }
    }
    if lo < hi { lo..hi } else { 0..0 }
}

/// Rasterize the anti-aliased coverage of a device-space `path` into `out`,
/// a row-major `bounds.width() x bounds.height()` byte mask (0-255).
///
/// Inverse fill types produce the complement within `bounds`. Rows the path
/// does not reach are never scanned, so the cost is bounded by the mask
/// size. Does nothing if `out` is not exactly the size of `bounds`.
pub(crate) fn rasterize_path_coverage(path: &Path, bounds: &IRect, out: &mut [u8]) {
    use skia_rs_core::cast::{ceil_to_i32, f32_to_u8_sat, floor_to_i32};

    if bounds.is_empty() {
        return;
    }
    let width = usize::try_from(bounds.width()).unwrap_or(0);
    let height = usize::try_from(bounds.height()).unwrap_or(0);
    if width == 0 || width.checked_mul(height) != Some(out.len()) {
        return;
    }

    let fill_type = path.fill_type();
    let inverse = matches!(
        fill_type,
        FillType::InverseWinding | FillType::InverseEvenOdd
    );
    out.fill(if inverse { 255 } else { 0 });

    let edges = collect_edges(path, &Matrix::IDENTITY, &Rect::from(*bounds));
    if edges.is_empty() {
        return;
    }
    let mut active = FillSpans::new(&edges, fill_type, None);
    let Some((ymin, ymax)) = edges_y_range(&edges) else {
        return;
    };
    let y_start = floor_to_i32(ymin).max(bounds.top);
    let y_end = ceil_to_i32(ymax).min(bounds.bottom);

    let mut coverage = vec![0.0f32; width];
    for y in y_start..y_end {
        accumulate_row_coverage(&mut active, y, bounds.left, &mut coverage);
        let row = usize::try_from(y - bounds.top).unwrap_or(0) * width;
        let Some(dst) = out.get_mut(row..row + width) else {
            continue;
        };
        for (byte, &cov) in dst.iter_mut().zip(&coverage) {
            let cov = cov.min(1.0);
            let cov = if inverse { 1.0 - cov } else { cov };
            *byte = f32_to_u8_sat(cov * 255.0);
        }
    }
}

/// Largest number of scanlines [`path_to_region`] will walk. Far beyond any
/// raster surface; it only bounds path clips on huge *logical* devices
/// (null / recording canvases), which have no pixels to scan for.
const MAX_REGION_SCAN_ROWS: i64 = 1 << 22;

/// Scan-convert a device-space `path` into a [`Region`], clipped to
/// `clip_bounds`.
///
/// Mirrors `SkRegion::setPath`: each scanline is sampled at the pixel center,
/// span x-intersections round to nearest, and inverse fill types produce the
/// complement of the path within `clip_bounds`. Used by the clip stack so
/// non-AA path clips scan-convert the actual path rather than its bounds.
///
/// Only the scanlines inside `clip_bounds` are visited, the row spans are
/// collected (vertically identical rows merged) and the region is built
/// once, so the cost is linear in the number of rows. Returns `None` when
/// more than [`MAX_REGION_SCAN_ROWS`] scanlines would have to be walked.
pub(crate) fn path_to_region(path: &Path, clip_bounds: &IRect) -> Option<Region> {
    use skia_rs_core::cast::{ceil_to_i32, floor_to_i32, round_to_i32, scalar_from_i32};

    let fill_type = path.fill_type();
    let inverse = matches!(
        fill_type,
        FillType::InverseWinding | FillType::InverseEvenOdd
    );
    // Spans in i64: `IRect::is_empty` also reports a rect wider than
    // `i32::MAX` as empty, which here is "too large to scan", not "nothing".
    let (width, height) = crate::clip::irect_span(clip_bounds);
    if width <= 0 || height <= 0 {
        return Some(Region::new());
    }
    if width > i64::from(i32::MAX) {
        return None;
    }

    let edges = collect_edges(path, &Matrix::IDENTITY, &Rect::from(*clip_bounds));
    // Row range: the path's vertical extent, or the whole of `clip_bounds`
    // for inverse fills (rows the path does not reach are fully inside).
    let (row_start, row_end) = match (inverse, edges_y_range(&edges)) {
        (true, _) => (clip_bounds.top, clip_bounds.bottom),
        (false, None) => return Some(Region::new()),
        (false, Some((y_start, y_end))) => (
            floor_to_i32(y_start).max(clip_bounds.top),
            ceil_to_i32(y_end).min(clip_bounds.bottom),
        ),
    };
    if height > i64::from(i32::MAX)
        || i64::from(row_end) - i64::from(row_start) > MAX_REGION_SCAN_ROWS
    {
        return None;
    }

    // Finished rects, plus the index where the previous row's rects start
    // (so a row with identical spans just extends them downward).
    let mut rects: Vec<IRect> = Vec::new();
    let mut prev_row_start = 0usize;
    let mut row: Vec<(i32, i32)> = Vec::new();
    // The same scan as the non-anti-aliased fill (`fill_spans_bw`): every
    // crossing in closed form, sorted per row. So a path clip covers exactly
    // the pixels a fill of the path does, and a row costs its crossings
    // (an incrementally stepped, insertion-sorted edge list drifted on
    // long edges and was quadratic in the edges crossing a row).
    let mut active = ActiveEdges::new(&edges);
    let mut spans: Vec<(f32, f32)> = Vec::new();

    for y in row_start..row_end {
        let scanline = scalar_from_i32(y) + 0.5;
        active.spans_at(scanline, fill_type, &mut spans);

        // Sorted, disjoint, non-empty spans of this row within the clip.
        row.clear();
        for &(x0, x1) in &spans {
            let xs = round_to_i32(x0).max(clip_bounds.left);
            let xe = round_to_i32(x1).min(clip_bounds.right);
            if xs >= xe {
                continue;
            }
            match row.last_mut() {
                Some(last) if xs <= last.1 => last.1 = last.1.max(xe),
                _ => row.push((xs, xe)),
            }
        }
        if inverse {
            let mut complement = Vec::with_capacity(row.len() + 1);
            let mut cursor = clip_bounds.left;
            for &(xs, xe) in &row {
                if xs > cursor {
                    complement.push((cursor, xs));
                }
                cursor = cursor.max(xe);
            }
            if cursor < clip_bounds.right {
                complement.push((cursor, clip_bounds.right));
            }
            row = complement;
        }

        let prev = &mut rects[prev_row_start..];
        let same_as_prev = !row.is_empty()
            && prev.len() == row.len()
            && prev
                .iter()
                .zip(&row)
                .all(|(r, &(xs, xe))| r.bottom == y && r.left == xs && r.right == xe);
        if same_as_prev {
            for r in prev {
                r.bottom = y + 1;
            }
        } else {
            prev_row_start = rects.len();
            rects.extend(row.iter().map(|&(xs, xe)| IRect::new(xs, y, xe, y + 1)));
        }
    }

    Some(Region::from_rects(&rects))
}

/// An edge for scanline rasterization with winding direction.
///
/// Edges are oriented from `y_min` to `y_max`, and the winding direction
/// is used for non-zero fill rule calculation.
#[derive(Debug, Clone)]
struct Edge {
    /// Minimum y coordinate (top of edge).
    y_min: f32,
    /// Maximum y coordinate (bottom of edge).
    y_max: f32,
    /// X coordinate at `y_min`.
    x_at_y_min: f32,
    /// Inverse slope (dx/dy) for efficient x calculation.
    inv_slope: f32,
    /// Winding direction: +1 for downward edges, -1 for upward edges.
    /// Used for non-zero fill rule.
    winding: i32,
}

impl Edge {
    /// Create a new edge from two points.
    ///
    /// Returns `None` for horizontal edges (no contribution to fill).
    fn new(p0: Point, p1: Point) -> Option<Self> {
        // Non-finite geometry contributes nothing (and would otherwise
        // poison the span sort with NaN intersections).
        if !point_is_finite(p0) || !point_is_finite(p1) {
            return None;
        }
        let dy = p1.y - p0.y;
        // Only exactly horizontal edges contribute nothing. A nearly
        // horizontal edge still carries a crossing for any scanline that
        // falls inside its (tiny) y range; dropping it would unbalance the
        // winding there and lose that row's span.
        if dy == 0.0 {
            return None;
        }

        // Determine winding direction based on original edge direction
        let winding = if dy > 0.0 { 1 } else { -1 };

        // Orient edge so y_min < y_max
        let (top, bottom) = if p0.y < p1.y { (p0, p1) } else { (p1, p0) };

        let dy = bottom.y - top.y;
        let dx = bottom.x - top.x;
        let inv_slope = dx / dy;
        if !inv_slope.is_finite() {
            // dx / dy overflowed: the edge is horizontal for every purpose.
            return None;
        }

        Some(Self {
            y_min: top.y,
            y_max: bottom.y,
            x_at_y_min: top.x,
            inv_slope,
            winding,
        })
    }

    /// Calculate x intersection at a given scanline y.
    #[inline]
    fn x_at(&self, y: f32) -> f32 {
        (y - self.y_min) * self.inv_slope + self.x_at_y_min
    }

    /// Check if this edge is active at the given scanline.
    ///
    /// Note: This method is available for direct edge queries but is not used
    /// by the optimized AET algorithm which tracks edges through the GET.
    #[inline]
    #[allow(dead_code)]
    fn is_active_at(&self, y: f32) -> bool {
        y >= self.y_min && y < self.y_max
    }
}

/// True when both coordinates are finite.
#[inline]
const fn point_is_finite(p: Point) -> bool {
    p.x.is_finite() && p.y.is_finite()
}

/// Quadratic Bezier point at parameter `t` (`mt` = 1 - t):
/// `p0*mt^2 + 2*p1*mt*t + p2*t^2`.
fn quad_point(t: Scalar, mt: Scalar, p0: Point, p1: Point, p2: Point) -> Point {
    Point::new(
        mt * mt * p0.x + 2.0 * mt * t * p1.x + t * t * p2.x,
        mt * mt * p0.y + 2.0 * mt * t * p1.y + t * t * p2.y,
    )
}

/// Cubic Bezier point at parameter `t` (`mt` = 1 - t):
/// `p0*mt^3 + 3*p1*mt^2*t + 3*p2*mt*t^2 + p3*t^3`.
fn cubic_point(t: Scalar, mt: Scalar, p0: Point, p1: Point, p2: Point, p3: Point) -> Point {
    let mt2 = mt * mt;
    let t2 = t * t;
    Point::new(
        mt2 * mt * p0.x + 3.0 * mt2 * t * p1.x + 3.0 * mt * t2 * p2.x + t2 * t * p3.x,
        mt2 * mt * p0.y + 3.0 * mt2 * t * p1.y + 3.0 * mt * t2 * p2.y + t2 * t * p3.y,
    )
}

/// The point at `t` on the conic `[start, ctrl, end]` with `weight`, in its
/// exact rational form.
fn conic_point(start: Point, ctrl: Point, end: Point, weight: Scalar, t: Scalar) -> Point {
    let mt = 1.0 - t;
    let (a, b, c) = (mt * mt, 2.0 * weight * t * mt, t * t);
    let denom = a + b + c;
    Point::new(
        (start.x * a + ctrl.x * b + end.x * c) / denom,
        (start.y * a + ctrl.y * b + end.y * c) / denom,
    )
}

/// Flatten one curve segment into device-space edges, starting from the
/// already-mapped `current` point, and return the new current point.
///
/// `eval` gives the curve's local-space point at `t` in `[0, 1]` and `end`
/// is its exact local end point (see [`flatten_curve_device_error`]).
/// `hull` is the curve's local control polygon; its last point is the end.
fn push_curve_edges(
    edges: &mut Vec<Edge>,
    scratch: &mut Vec<Point>,
    mut current: Point,
    eval: impl Fn(Scalar) -> Point,
    matrix: &Matrix,
    hull: &[Point],
    device: Option<&Rect>,
) -> Point {
    let end = hull[hull.len() - 1];
    flatten_curve_culled(scratch, eval, end, matrix, hull, device);
    for &p in scratch.iter() {
        let p = matrix.map_point(p);
        if let Some(edge) = Edge::new(current, p) {
            edges.push(edge);
        }
        current = p;
    }
    current
}

/// Flatten a curve into local-space polyline points (excluding its start),
/// replacing the contents of `out` (a reusable buffer, so hot paths do not
/// allocate per segment), subdividing until every piece deviates from the
/// true curve by at most [`CONIC_FLATTEN_TOLERANCE`] *device* pixels under
/// `matrix` (checked at the quarter, half and three-quarter points of each
/// piece, so inflected cubics are subdivided too).
///
/// `eval` gives the local-space point at `t` in `[0, 1]`; `end` is the exact
/// local end point. The curve is evaluated in local space and the error is
/// measured after mapping through the full matrix, which is correct for any
/// CTM, including perspective (where mapping control points alone would draw
/// the wrong curve, and would change a conic's weight). Subdivision depth is
/// capped at 2^12 segments per curve, comparable to Skia's edge builders
/// (up to 32 quads per conic, each up to 64 lines), which keeps the bound
/// for curves with device radii up to ~1e6 px; only curves that need the
/// depth pay for it.
fn flatten_curve_device_error(
    out: &mut Vec<Point>,
    eval: impl Fn(Scalar) -> Point,
    end: Point,
    matrix: &Matrix,
) {
    const MAX_DEPTH: u32 = 12;

    out.clear();
    // Iterative depth-first subdivision over [t0, t1] intervals, in curve
    // order. Each pop pushes at most two entries one level deeper, so the
    // stack never holds more than MAX_DEPTH + 1 entries: a fixed array.
    let mut stack = [(0.0_f32, 1.0_f32, 0_u32); MAX_DEPTH as usize + 1];
    let mut len = 1;
    while len > 0 {
        len -= 1;
        let (t0, t1, depth) = stack[len];
        let tm = f32::midpoint(t0, t1);
        let d0 = matrix.map_point(eval(t0));
        let d1 = matrix.map_point(eval(t1));
        // Compare the curve with the chord at t = 1/4, 1/2 and 3/4 of the
        // interval. The midpoint alone is blind to inflections: a symmetric
        // S-shaped cubic passes exactly through its chord's midpoint while
        // bulging to both sides of it.
        let mut max_dev_sq: Scalar = 0.0;
        for f in [0.25, 0.5, 0.75] {
            let p = matrix.map_point(eval((t1 - t0) * f + t0));
            let (cx, cy) = ((d1.x - d0.x) * f + d0.x, (d1.y - d0.y) * f + d0.y);
            let (dx, dy) = (p.x - cx, p.y - cy);
            max_dev_sq = max_dev_sq.max(dx * dx + dy * dy);
        }
        let within = max_dev_sq <= CONIC_FLATTEN_TOLERANCE * CONIC_FLATTEN_TOLERANCE;
        if depth >= MAX_DEPTH || within || !max_dev_sq.is_finite() {
            out.push(if t1 >= 1.0 { end } else { eval(t1) });
        } else {
            // Push the second half first so the first half is processed
            // next, keeping the output in curve order.
            stack[len] = (tm, t1, depth + 1);
            stack[len + 1] = (t0, tm, depth + 1);
            len += 2;
        }
    }
}

/// [`flatten_curve_device_error`] for a curve with local control points
/// `hull`, except that a curve whose mapped hull lies entirely beyond one
/// side of `device` becomes a single chord. The curve stays inside its hull,
/// so every crossing it would make is on the same off-device side as the
/// chord's: the device's coverage is unchanged, and huge off-screen curves
/// cost nothing (Skia clips curves to the device before building edges).
fn flatten_curve_culled(
    out: &mut Vec<Point>,
    eval: impl Fn(Scalar) -> Point,
    end: Point,
    matrix: &Matrix,
    hull: &[Point],
    device: Option<&Rect>,
) {
    if let Some(device) = device
        && !matrix.has_perspective()
    {
        let mapped = hull.iter().map(|p| matrix.map_point(*p));
        let (mut min_x, mut min_y, mut max_x, mut max_y) = (
            Scalar::INFINITY,
            Scalar::INFINITY,
            Scalar::NEG_INFINITY,
            Scalar::NEG_INFINITY,
        );
        for q in mapped {
            min_x = min_x.min(q.x);
            min_y = min_y.min(q.y);
            max_x = max_x.max(q.x);
            max_y = max_y.max(q.y);
        }
        let off = max_x < device.left - 1.0
            || min_x > device.right + 1.0
            || max_y < device.top - 1.0
            || min_y > device.bottom + 1.0;
        if off {
            out.clear();
            out.push(end);
            return;
        }
    }
    flatten_curve_device_error(out, eval, end, matrix);
}

/// `path` with every curve flattened in local space so that, after mapping
/// through `matrix`, the polyline stays within the device-pixel flattening
/// error (the same bound fills use). Lets a path be mapped point-by-point
/// under perspective, where mapping control points would bend curves wrong.
pub(crate) fn flatten_for_matrix(path: &Path, matrix: &Matrix) -> Path {
    let mut out = PathBuilder::new();
    out.fill_type(path.fill_type());
    let mut scratch: Vec<Point> = Vec::new();
    let mut current = Point::zero();
    let mut start = Point::zero();
    let emit = |out: &mut PathBuilder, points: &[Point]| {
        for q in points {
            out.line_to(q.x, q.y);
        }
    };
    for element in path {
        match element {
            PathElement::Move(p) => {
                out.move_to(p.x, p.y);
                (current, start) = (p, p);
            }
            PathElement::Line(p) => {
                out.line_to(p.x, p.y);
                current = p;
            }
            PathElement::Quad(c1, p) => {
                let s0 = current;
                flatten_curve_device_error(
                    &mut scratch,
                    |t| quad_point(t, 1.0 - t, s0, c1, p),
                    p,
                    matrix,
                );
                emit(&mut out, &scratch);
                current = p;
            }
            PathElement::Conic(c1, p, weight) => {
                let s0 = current;
                flatten_curve_device_error(
                    &mut scratch,
                    |t| conic_point(s0, c1, p, weight, t),
                    p,
                    matrix,
                );
                emit(&mut out, &scratch);
                current = p;
            }
            PathElement::Cubic(c1, c2, p) => {
                let s0 = current;
                flatten_curve_device_error(
                    &mut scratch,
                    |t| cubic_point(t, 1.0 - t, s0, c1, c2, p),
                    p,
                    matrix,
                );
                emit(&mut out, &scratch);
                current = p;
            }
            PathElement::Close => {
                out.close();
                current = start;
            }
        }
    }
    out.build()
}

/// Skia's `SkPathPriv::kW0PlaneDistance`: perspective geometry is clipped
/// to `w > 1/16384`.
const W0_PLANE_DISTANCE: Scalar = 1.0 / 16384.0;

/// Segments a curve crossing the w plane is split into before clipping.
const PERSPECTIVE_CLIP_STEPS: u16 = 32;

/// Port of `SkPathPriv::PerspectiveClip` for fills: `None` when `matrix` has
/// no perspective or the whole path is in front of the `w = 1/16384` plane;
/// otherwise the path clipped to that half-plane in local space (empty when
/// it lies entirely behind). Every contour is treated as closed (a fill) and
/// clipped Sutherland-Hodgman style; curves wholly in front of the plane
/// are kept exactly, and curves that cross it are flattened first (Skia's
/// edge clipper chops them exactly).
pub(crate) fn perspective_clip(path: &Path, matrix: &Matrix) -> Option<Path> {
    if !matrix.has_perspective() {
        return None;
    }
    let [.., persp_x, persp_y, persp_w] = matrix.values;
    let plane_offset = persp_w - W0_PLANE_DISTANCE;
    let w = |p: Point| persp_x * p.x + persp_y * p.y + plane_offset;
    let bounds = path.bounds();
    let corners = [
        Point::new(bounds.left, bounds.top),
        Point::new(bounds.right, bounds.top),
        Point::new(bounds.left, bounds.bottom),
        Point::new(bounds.right, bounds.bottom),
    ];
    let in_front = corners.iter().filter(|p| w(**p) > 0.0).count();
    if in_front == corners.len() {
        return None;
    }
    let mut out = PathBuilder::new();
    out.fill_type(path.fill_type());
    if in_front == 0 {
        return Some(out.build());
    }

    let mut clipper = PlaneClipper {
        out: &mut out,
        w: &w,
        started: false,
        pending: None,
    };
    let (mut start, mut current) = (Point::zero(), Point::zero());
    // A path without a leading move starts at the origin (as collect_edges
    // treats it).
    clipper.begin(Point::zero());
    for element in path {
        match element {
            PathElement::Move(p) => {
                clipper.close_contour(current, start);
                (start, current) = (p, p);
                clipper.begin(p);
            }
            PathElement::Line(p) => {
                clipper.line(current, p);
                current = p;
            }
            PathElement::Quad(c1, p) => {
                let s0 = current;
                clipper.curve(
                    &[s0, c1, p],
                    |t| quad_point(t, 1.0 - t, s0, c1, p),
                    |o| {
                        o.quad_to(c1.x, c1.y, p.x, p.y);
                    },
                );
                current = p;
            }
            PathElement::Conic(c1, p, weight) => {
                let s0 = current;
                clipper.curve(
                    &[s0, c1, p],
                    |t| conic_point(s0, c1, p, weight, t),
                    |o| {
                        o.conic_to(c1.x, c1.y, p.x, p.y, weight);
                    },
                );
                current = p;
            }
            PathElement::Cubic(c1, c2, p) => {
                let s0 = current;
                clipper.curve(
                    &[s0, c1, c2, p],
                    |t| cubic_point(t, 1.0 - t, s0, c1, c2, p),
                    |o| {
                        o.cubic_to(c1.x, c1.y, c2.x, c2.y, p.x, p.y);
                    },
                );
                current = p;
            }
            PathElement::Close => {
                clipper.close_contour(current, start);
                current = start;
                clipper.begin(start);
            }
        }
    }
    clipper.close_contour(current, start);
    Some(out.build())
}

/// The part of the local segment `p0`-`p1` in front of the perspective
/// `w = 1/16384` plane (the segment itself without perspective); `None`
/// when it lies entirely behind.
fn clip_to_w_plane(matrix: &Matrix, p0: Point, p1: Point) -> Option<(Point, Point)> {
    if !matrix.has_perspective() {
        return Some((p0, p1));
    }
    let [.., persp_x, persp_y, persp_w] = matrix.values;
    let plane_offset = persp_w - W0_PLANE_DISTANCE;
    let w = |p: Point| persp_x * p.x + persp_y * p.y + plane_offset;
    let (w0, w1) = (w(p0), w(p1));
    let crossing = || {
        let t = w0 / (w0 - w1);
        Point::new(p0.x + (p1.x - p0.x) * t, p0.y + (p1.y - p0.y) * t)
    };
    match (w0 > 0.0, w1 > 0.0) {
        (true, true) => Some((p0, p1)),
        (true, false) => Some((p0, crossing())),
        (false, true) => Some((crossing(), p1)),
        (false, false) => None,
    }
}

/// Sutherland-Hodgman clipping of closed contours against `w(p) > 0`.
struct PlaneClipper<'a, W: Fn(Point) -> Scalar> {
    out: &'a mut PathBuilder,
    w: &'a W,
    /// Whether the current output contour has its `move_to` yet.
    started: bool,
    /// The contour's start point, when in front of the plane, emitted with
    /// the first segment (so a bare move, e.g. after a `Close`, adds no
    /// empty contour).
    pending: Option<Point>,
}

impl<W: Fn(Point) -> Scalar> PlaneClipper<'_, W> {
    fn begin(&mut self, p: Point) {
        self.started = false;
        self.pending = ((self.w)(p) > 0.0).then_some(p);
    }

    /// Open the output contour at the pending start point, if any.
    fn flush(&mut self) {
        if !self.started
            && let Some(start) = self.pending.take()
        {
            self.out.move_to(start.x, start.y);
            self.started = true;
        }
    }

    fn emit(&mut self, p: Point) {
        self.flush();
        if self.started {
            self.out.line_to(p.x, p.y);
        } else {
            self.out.move_to(p.x, p.y);
            self.started = true;
        }
    }

    /// The point on `a`-`b` where `w` crosses zero.
    fn crossing(&self, a: Point, b: Point) -> Point {
        let (wa, wb) = ((self.w)(a), (self.w)(b));
        let t = wa / (wa - wb);
        Point::new(a.x + (b.x - a.x) * t, a.y + (b.y - a.y) * t)
    }

    fn line(&mut self, a: Point, b: Point) {
        let (ia, ib) = ((self.w)(a) > 0.0, (self.w)(b) > 0.0);
        match (ia, ib) {
            (true, true) => self.emit(b),
            (true, false) => {
                let i = self.crossing(a, b);
                self.emit(i);
            }
            (false, true) => {
                let i = self.crossing(a, b);
                self.emit(i);
                self.emit(b);
            }
            (false, false) => {}
        }
    }

    /// A curve with control polygon `points` (first = current point): kept
    /// verbatim (via `keep`) when every control point is in front of the
    /// plane (the curve lies in their hull), else flattened and clipped.
    fn curve(
        &mut self,
        points: &[Point],
        eval: impl Fn(Scalar) -> Point,
        keep: impl FnOnce(&mut PathBuilder),
    ) {
        if points.iter().all(|p| (self.w)(*p) > 0.0) {
            self.flush();
            if self.started {
                keep(self.out);
                return;
            }
        }
        let mut prev = points[0];
        for i in 1..=PERSPECTIVE_CLIP_STEPS {
            let t = Scalar::from(i) / Scalar::from(PERSPECTIVE_CLIP_STEPS);
            let next = eval(t);
            self.line(prev, next);
            prev = next;
        }
    }

    fn close_contour(&mut self, current: Point, start: Point) {
        if current != start {
            self.line(current, start);
        }
        if self.started {
            self.out.close();
        }
        self.started = false;
        self.pending = None;
    }
}

/// Liang-Barsky clip of the segment `a`-`b` to `(left, top, right, bottom)`,
/// computed in f64 so endpoints far outside the device keep the visible
/// part precise. `None` when the segment is outside or not finite.
#[allow(
    clippy::cast_possible_truncation,
    reason = "clipped coordinates lie within the device bounds, so they fit f32"
)]
fn clip_segment(a: Point, b: Point, bounds: (f64, f64, f64, f64)) -> Option<(Point, Point)> {
    let (left, top, right, bottom) = bounds;
    let (ax, ay, bx, by) = (
        f64::from(a.x),
        f64::from(a.y),
        f64::from(b.x),
        f64::from(b.y),
    );
    if !(ax.is_finite() && ay.is_finite() && bx.is_finite() && by.is_finite()) {
        return None;
    }
    let (dx, dy) = (bx - ax, by - ay);
    let (mut t0, mut t1) = (0.0_f64, 1.0_f64);
    for (p, q) in [
        (-dx, ax - left),
        (dx, right - ax),
        (-dy, ay - top),
        (dy, bottom - ay),
    ] {
        if p == 0.0 {
            if q < 0.0 {
                return None;
            }
        } else {
            let r = q / p;
            if p < 0.0 {
                t0 = t0.max(r);
            } else {
                t1 = t1.min(r);
            }
        }
    }
    if t0 > t1 {
        return None;
    }
    let at = |t: f64| Point::new((ax + t * dx) as Scalar, (ay + t * dy) as Scalar);
    // Unclipped ends are returned exactly.
    Some((
        if t0 > 0.0 { at(t0) } else { a },
        if t1 < 1.0 { at(t1) } else { b },
    ))
}

/// Cap extension for hairline segments (Skia's `extend_pts`), applied in
/// device space and mapped back to the local space the walker draws in.
struct HairlineCaps {
    matrix: Matrix,
    inverse: Matrix,
    outset: Scalar,
}

impl HairlineCaps {
    /// Extend a segment's start (`at_start`) and/or end (`at_end`) by the cap
    /// outset along its device-space tangent. Control points that coincide
    /// with the end point move with it; a fully degenerate segment moves its
    /// end point horizontally by the outset (+x at the start, -x at the end):
    /// Skia sets the tangent to (1, 0) / (-1, 0) and then adds
    /// `tangent * capOutset`, as for any other tangent.
    fn extend(&self, pts: &mut [Point], at_start: bool, at_end: bool) {
        if !(at_start || at_end) {
            return;
        }
        let mut dev: [Point; 4] = [Point::zero(); 4];
        let n = pts.len();
        for (d, p) in dev.iter_mut().zip(pts.iter()) {
            *d = self.matrix.map_point(*p);
        }
        let dev = &mut dev[..n];
        let outset = self.outset;
        let push = |p: &mut Point, (tx, ty): (Scalar, Scalar)| {
            p.x += tx * outset;
            p.y += ty * outset;
        };
        let unit = |from: Point, to: Point| {
            let (dx, dy) = (from.x - to.x, from.y - to.y);
            let len = dx.hypot(dy);
            (dx / len, dy / len)
        };
        if at_start {
            match (1..n).find(|&k| dev[k] != dev[0]) {
                Some(k) => {
                    let tangent = unit(dev[0], dev[k]);
                    for p in &mut dev[..k] {
                        push(p, tangent);
                    }
                }
                None => push(&mut dev[0], (1.0, 0.0)),
            }
        }
        if at_end {
            let last = n - 1;
            match (0..last).rev().find(|&k| dev[k] != dev[last]) {
                Some(k) => {
                    let tangent = unit(dev[last], dev[k]);
                    for p in &mut dev[k + 1..] {
                        push(p, tangent);
                    }
                }
                None => push(&mut dev[last], (-1.0, 0.0)),
            }
        }
        for (p, d) in pts.iter_mut().zip(dev.iter()) {
            *p = self.inverse.map_point(*d);
        }
    }
}

/// Whether the contour whose verbs (after its `Move`) are `rest` ends with a
/// `Close` (Skia's `is_next_contour_closed`).
fn contour_is_closed(rest: &[Verb]) -> bool {
    rest.iter()
        .find(|v| matches!(v, Verb::Move | Verb::Close))
        .is_some_and(|v| *v == Verb::Close)
}

/// Maximum distance, in device pixels, between a conic and the polyline it is
/// flattened to (Skia's path flattening tolerance).
pub(crate) const CONIC_FLATTEN_TOLERANCE: Scalar = 0.25;

/// Collect the fill edges of a path under a perspective matrix: every
/// curve is evaluated in local space and flattened against a device-pixel
/// error bound (see [`flatten_curve_device_error`]), since mapping control
/// points is wrong under perspective.
fn collect_edges_projected(path: &Path, matrix: &Matrix, device: Option<&Rect>) -> Vec<Edge> {
    let mut edges = Vec::new();
    // A path without a leading move starts at the local origin, so the
    // device-space start is the *mapped* origin (matching the local one).
    let mut current = matrix.map_point(Point::zero());
    let mut contour_start = current;
    // Local-space counterparts, needed to flatten conics before a
    // perspective projection.
    let mut local_current = Point::zero();
    let mut local_contour_start = Point::zero();
    // Reused by every curve in the path (no per-segment allocation).
    let mut curve_scratch: Vec<Point> = Vec::new();

    for element in path {
        let local_start = local_current;
        local_current = match element {
            PathElement::Move(p) => {
                local_contour_start = p;
                p
            }
            PathElement::Line(p)
            | PathElement::Quad(_, p)
            | PathElement::Conic(_, p, _)
            | PathElement::Cubic(_, _, p) => p,
            PathElement::Close => local_contour_start,
        };
        match element {
            PathElement::Move(p) => {
                // Filling treats every open contour as closed (as Skia does):
                // add the implicit closing edge before starting a new one.
                if let Some(edge) = Edge::new(current, contour_start) {
                    edges.push(edge);
                }
                current = matrix.map_point(p);
                contour_start = current;
            }
            PathElement::Line(p) => {
                let end = matrix.map_point(p);
                if let Some(edge) = Edge::new(current, end) {
                    edges.push(edge);
                }
                current = end;
            }
            PathElement::Conic(ctrl, end, weight) => {
                current = push_curve_edges(
                    &mut edges,
                    &mut curve_scratch,
                    current,
                    |t| conic_point(local_start, ctrl, end, weight, t),
                    matrix,
                    &[local_start, ctrl, end],
                    device,
                );
            }
            // Every curve is evaluated in local space and flattened against
            // a device-pixel error bound: correct under any CTM (mapping
            // control points is wrong under perspective) and as fine as
            // the curve's on-screen size needs.
            PathElement::Quad(ctrl, end) => {
                current = push_curve_edges(
                    &mut edges,
                    &mut curve_scratch,
                    current,
                    |t| quad_point(t, 1.0 - t, local_start, ctrl, end),
                    matrix,
                    &[local_start, ctrl, end],
                    device,
                );
            }
            PathElement::Cubic(c1, c2, end) => {
                current = push_curve_edges(
                    &mut edges,
                    &mut curve_scratch,
                    current,
                    |t| cubic_point(t, 1.0 - t, local_start, c1, c2, end),
                    matrix,
                    &[local_start, c1, c2, end],
                    device,
                );
            }
            PathElement::Close => {
                if let Some(edge) = Edge::new(current, contour_start) {
                    edges.push(edge);
                }
                current = contour_start;
            }
        }
    }
    // Implicitly close the last contour (a Close already made this a
    // zero-length edge, which Edge::new rejects).
    if let Some(edge) = Edge::new(current, contour_start) {
        edges.push(edge);
    }

    edges
}

/// Walk `path` as **device-space** line segments.
///
/// Points are mapped through `matrix` and curves are flattened with the
/// adaptive flatteners from `skia-rs-path` to a quarter-pixel tolerance, so
/// segment density follows the on-screen curve size. Conics are evaluated
/// in their rational form with their weight (a conic is *not* a quadratic:
/// treating the quarter-circle conics of an oval as quads bulges the shape
/// by ~6% of its radius).
///
/// With `close_contours` every contour is implicitly closed back to its
/// start, as fills require (`SkPath` fills treat open contours as closed);
/// hairline strokes pass `false` and only close on an explicit `Close`.
///
/// With a `visible` rectangle, the parts of a curve that lie wholly on one
/// side of it (left, right, above or below) are emitted as a single chord
/// instead of being subdivided: such a part cannot touch `visible`, and its
/// chord stays on the same side with the same end points, so what is drawn
/// inside `visible` is unchanged while the work no longer depends on how
/// large the off-screen part of the curve is. `None` flattens everything.
fn for_each_device_segment(
    path: &Path,
    matrix: &Matrix,
    close_contours: bool,
    visible: Option<&Rect>,
    mut emit: impl FnMut(Point, Point),
) {
    use skia_rs_path::flatten::{
        flatten_conic_adaptive, flatten_conic_adaptive_culled, flatten_cubic_adaptive,
        flatten_cubic_adaptive_culled, flatten_quad_adaptive, flatten_quad_adaptive_culled,
    };
    /// Maximum chord deviation of the flattened polyline, in device pixels.
    const TOLERANCE: Scalar = 0.25;

    // A path without a leading move starts at the local origin, so the
    // device-space start is the *mapped* origin.
    let mut current = matrix.map_point(Point::zero());
    let mut contour_start = current;
    let mut pts: Vec<Point> = Vec::new();

    for element in path {
        pts.clear();
        match element {
            PathElement::Move(p) => {
                if close_contours && current != contour_start {
                    emit(current, contour_start);
                }
                current = matrix.map_point(p);
                contour_start = current;
            }
            PathElement::Line(p) => {
                pts.push(matrix.map_point(p));
            }
            PathElement::Quad(ctrl, end) => {
                let ctrl = matrix.map_point(ctrl);
                let end = matrix.map_point(end);
                if point_is_finite(current) && point_is_finite(ctrl) && point_is_finite(end) {
                    match visible {
                        Some(v) => {
                            flatten_quad_adaptive_culled(
                                &mut pts, current, ctrl, end, TOLERANCE, v,
                            );
                        }
                        None => flatten_quad_adaptive(&mut pts, current, ctrl, end, TOLERANCE),
                    }
                } else {
                    pts.push(end);
                }
            }
            PathElement::Conic(ctrl, end, weight) => {
                let ctrl = matrix.map_point(ctrl);
                let end = matrix.map_point(end);
                if point_is_finite(current)
                    && point_is_finite(ctrl)
                    && point_is_finite(end)
                    && weight.is_finite()
                    && weight > 0.0
                {
                    match visible {
                        Some(v) => flatten_conic_adaptive_culled(
                            &mut pts, current, ctrl, end, weight, TOLERANCE, v,
                        ),
                        None => {
                            flatten_conic_adaptive(&mut pts, current, ctrl, end, weight, TOLERANCE);
                        }
                    }
                    // Land exactly on the end point (the rational evaluation
                    // at t = 1 can be off by an ulp, which would leave a
                    // hairline gap in the contour).
                    if let Some(last) = pts.last_mut() {
                        *last = end;
                    }
                } else {
                    pts.push(end);
                }
            }
            PathElement::Cubic(c1, c2, end) => {
                let c1 = matrix.map_point(c1);
                let c2 = matrix.map_point(c2);
                let end = matrix.map_point(end);
                if point_is_finite(current)
                    && point_is_finite(c1)
                    && point_is_finite(c2)
                    && point_is_finite(end)
                {
                    match visible {
                        Some(v) => flatten_cubic_adaptive_culled(
                            &mut pts, current, c1, c2, end, TOLERANCE, v,
                        ),
                        None => flatten_cubic_adaptive(&mut pts, current, c1, c2, end, TOLERANCE),
                    }
                } else {
                    pts.push(end);
                }
            }
            PathElement::Close => {
                if current != contour_start {
                    emit(current, contour_start);
                }
                current = contour_start;
            }
        }
        for &p in &pts {
            emit(current, p);
            current = p;
        }
    }

    if close_contours && current != contour_start {
        emit(current, contour_start);
    }
}

/// Collect the fill edges of a path in device space that can matter inside
/// `visible`.
///
/// Curves are flattened with culling against `visible` (see
/// [`for_each_device_segment`]), and an edge wholly above or below it is
/// dropped: no visible scanline crosses it. Edges to the left or right of
/// `visible` are kept, since they still change the winding of the scanlines
/// they cross.
fn collect_edges(path: &Path, matrix: &Matrix, visible: &Rect) -> Vec<Edge> {
    if matrix.has_perspective() {
        // Mapping control points is wrong under perspective: evaluate the
        // curves in local space instead, then drop what no visible
        // scanline crosses.
        let mut edges = collect_edges_projected(path, matrix, Some(visible));
        edges.retain(|e| e.y_max > visible.top && e.y_min < visible.bottom);
        return edges;
    }
    let mut edges = Vec::new();
    for_each_device_segment(path, matrix, true, Some(visible), |a, b| {
        if a.y.max(b.y) <= visible.top || a.y.min(b.y) >= visible.bottom {
            return;
        }
        if let Some(edge) = Edge::new(a, b) {
            edges.push(edge);
        }
    });
    edges
}

/// Reference implementation of [`collect_edges`]: every edge of the fully
/// flattened path. Kept for the differential tests.
#[cfg(test)]
fn collect_edges_unculled(path: &Path, matrix: &Matrix) -> Vec<Edge> {
    let mut edges = Vec::new();
    for_each_device_segment(path, matrix, true, None, |a, b| {
        if let Some(edge) = Edge::new(a, b) {
            edges.push(edge);
        }
    });
    edges
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn huge_curves_stay_within_the_device_flattening_tolerance() {
        // A quarter circle of device radius 1e5: every chord's sagitta must
        // stay within CONIC_FLATTEN_TOLERANCE (256 segments gave ~0.47 px).
        let radius = 1.0e5_f32;
        let matrix = Matrix::scale(radius, radius);
        let (start, ctrl, end) = (
            Point::new(1.0, 0.0),
            Point::new(1.0, 1.0),
            Point::new(0.0, 1.0),
        );
        let weight = std::f32::consts::FRAC_1_SQRT_2;
        let mut out = Vec::new();
        flatten_curve_device_error(
            &mut out,
            |t| conic_point(start, ctrl, end, weight, t),
            end,
            &matrix,
        );
        let mut prev = matrix.map_point(start);
        let mut worst = 0.0_f64;
        for q in &out {
            let next = matrix.map_point(*q);
            let (mx, my) = (
                f64::midpoint(f64::from(prev.x), f64::from(next.x)),
                f64::midpoint(f64::from(prev.y), f64::from(next.y)),
            );
            worst = worst.max(f64::from(radius) - mx.hypot(my));
            prev = next;
        }
        assert!(
            worst <= 0.3,
            "max sagitta {worst} px over {} segments",
            out.len()
        );
    }

    #[test]
    fn perspective_clip_adds_no_empty_contours() {
        // Three closed rects straddling the w plane: every output contour
        // must have segments (no bare move+close left after each Close).
        let mut b = PathBuilder::new();
        for i in 0..3_u8 {
            let x = f32::from(i) * 60.0;
            b.add_rect(&Rect::new(x, 0.0, x + 50.0, 150.0));
        }
        let matrix = Matrix {
            values: [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, -0.01, 1.0],
        };
        let clipped = perspective_clip(&b.build(), &matrix).expect("straddles the plane");
        let verbs = clipped.verbs();
        for pair in verbs.windows(2) {
            assert!(
                !(pair[0] == Verb::Move && pair[1] == Verb::Close),
                "empty contour in {verbs:?}"
            );
        }
        let contours = verbs.iter().filter(|v| **v == Verb::Move).count();
        assert_eq!(contours, 3);
    }

    #[test]
    fn test_pixel_buffer_new() {
        let buffer = PixelBuffer::new(100, 100);
        assert_eq!(buffer.width, 100);
        assert_eq!(buffer.height, 100);
        assert_eq!(buffer.pixels.len(), 100 * 100 * 4);
    }

    #[test]
    fn test_pixel_buffer_clear() {
        let mut buffer = PixelBuffer::new(10, 10);
        buffer.clear(Color::from_argb(255, 255, 0, 0));

        let pixel = buffer.get_pixel(5, 5).unwrap();
        assert_eq!(pixel.red(), 255);
        assert_eq!(pixel.green(), 0);
        assert_eq!(pixel.blue(), 0);
        assert_eq!(pixel.alpha(), 255);
    }

    #[test]
    fn test_pixel_buffer_set_get() {
        let mut buffer = PixelBuffer::new(10, 10);
        buffer.set_pixel(5, 5, Color::from_argb(255, 0, 255, 0));

        let pixel = buffer.get_pixel(5, 5).unwrap();
        assert_eq!(pixel.green(), 255);
    }

    #[test]
    fn test_rasterizer_draw_rect() {
        let mut buffer = PixelBuffer::new(100, 100);
        buffer.clear(Color::from_argb(255, 255, 255, 255));

        let mut rasterizer = Rasterizer::new(&mut buffer);
        let mut paint = Paint::new();
        paint.set_color32(Color::from_argb(255, 255, 0, 0));
        paint.set_style(Style::Fill);

        rasterizer.fill_rect(&Rect::from_xywh(10.0, 10.0, 50.0, 50.0), &paint);

        // Check a pixel inside the rect
        let pixel = buffer.get_pixel(25, 25).unwrap();
        assert_eq!(pixel.red(), 255);
        assert_eq!(pixel.green(), 0);
    }

    #[test]
    fn test_blend_src_over() {
        // blend_colors operates on PREMULTIPLIED inputs and returns premul.
        // Premul half-red over premul opaque blue.
        let src = premultiply_color(Color::from_argb(128, 255, 0, 0));
        let dst = Color::from_argb(255, 0, 0, 255);
        let result = blend_colors(src, dst, BlendMode::SrcOver);

        // Semi-transparent red over blue: result stays opaque, red present,
        // blue attenuated by (1 - 0.5).
        assert_eq!(result.alpha(), 255);
        assert!(result.red() > 100);
        assert!(result.blue() > 100);
    }

    #[test]
    fn aa_fills_visit_only_their_own_columns() {
        // A small anti-aliased shape in a 16000 px wide clip used to clear
        // and scan all 16000 cells of every row it crossed.
        let mut buffer = PixelBuffer::new(16_000, 100);
        let mut paint = Paint::new();
        paint.set_color32(Color::from_argb(255, 255, 0, 0));
        paint.set_anti_alias(true);
        let mut b = PathBuilder::new();
        b.add_circle(8000.0, 50.0, 2.0);
        b.add_circle(8010.0, 50.0, 2.0);
        AA_ROW_CELLS_VISITED.with(|n| n.set(0));
        Rasterizer::new(&mut buffer).draw_path(&b.build(), &paint);
        let visited = AA_ROW_CELLS_VISITED.with(std::cell::Cell::get);
        assert!(visited > 0 && visited < 200, "visited {visited} cells");
        // Both shapes are drawn, and the cells between rows were cleared.
        assert_eq!(buffer.get_pixel(8000, 50).unwrap().alpha(), 255);
        assert_eq!(buffer.get_pixel(8010, 50).unwrap().alpha(), 255);
        assert_eq!(buffer.get_pixel(8005, 50).unwrap().alpha(), 0);
        assert_eq!(buffer.get_pixel(8000, 47).unwrap().alpha(), 0);
    }

    #[test]
    fn test_premul_storage_translucent_fill() {
        // A translucent SrcOver fill over a transparent buffer must store
        // PREMULTIPLIED bytes (SkSurface_Raster with AlphaType::Premul).
        // Old straight-alpha storage kept red==255; premul stores red==alpha.
        let mut buffer = PixelBuffer::new(4, 4);
        // transparent background (all zero, premul transparent)
        let mut rasterizer = Rasterizer::new(&mut buffer);
        let mut paint = Paint::new();
        paint.set_color32(Color::from_argb(128, 255, 0, 0));
        paint.set_style(Style::Fill);
        rasterizer.fill_rect(&Rect::from_xywh(0.0, 0.0, 4.0, 4.0), &paint);

        let offset = buffer.stride + 4;
        let r = buffer.pixels[offset];
        let a = buffer.pixels[offset + 3];
        assert_eq!(a, 128, "alpha stored");
        // Premultiplied red == mul_div_255_round(255,128) == 128, NOT 255.
        assert_eq!(r, 128, "red must be premultiplied");
    }

    #[test]
    fn test_blend_colors_delegates_all_modes() {
        // blend_colors must delegate non-Porter-Duff modes to paint's
        // BlendMode::apply on premultiplied values (no silent SrcOver fallback).
        let src = premultiply_color(Color::from_argb(200, 100, 150, 50));
        let dst = premultiply_color(Color::from_argb(180, 60, 90, 200));
        for mode in [
            BlendMode::Multiply,
            BlendMode::Overlay,
            BlendMode::Darken,
            BlendMode::Lighten,
            BlendMode::Difference,
            BlendMode::Exclusion,
            BlendMode::Hue,
            BlendMode::Luminosity,
        ] {
            let s = skia_rs_core::Color4f::from_color(src);
            let d = skia_rs_core::Color4f::from_color(dst);
            let expected = mode.apply(s, d).to_color();
            let got = blend_colors(src, dst, mode);
            assert_eq!(got, expected, "mode {mode:?} must match paint apply");
        }
    }

    #[test]
    fn test_porter_duff_src_atop_premul() {
        // SrcATop on premul: out = src*da + dst*(1-sa).
        let src = premultiply_color(Color::from_argb(128, 255, 0, 0));
        let dst = premultiply_color(Color::from_argb(255, 0, 0, 255));
        let got = blend_colors(src, dst, BlendMode::SrcATop);
        // alpha == dst alpha for SrcATop
        assert_eq!(got.alpha(), 255);
    }

    // ============ Active Edge Table Tests ============

    #[test]
    #[allow(
        clippy::float_cmp,
        reason = "exact test: edge endpoints are exact literals copied straight through Edge::new"
    )]
    fn test_edge_creation() {
        // Horizontal edge should return None
        let p0 = Point::new(0.0, 10.0);
        let p1 = Point::new(100.0, 10.0);
        assert!(Edge::new(p0, p1).is_none());

        // Downward edge (positive winding)
        let p0 = Point::new(0.0, 0.0);
        let p1 = Point::new(10.0, 100.0);
        let edge = Edge::new(p0, p1).unwrap();
        assert_eq!(edge.winding, 1);
        assert_eq!(edge.y_min, 0.0);
        assert_eq!(edge.y_max, 100.0);

        // Upward edge (negative winding)
        let p0 = Point::new(10.0, 100.0);
        let p1 = Point::new(0.0, 0.0);
        let edge = Edge::new(p0, p1).unwrap();
        assert_eq!(edge.winding, -1);
        assert_eq!(edge.y_min, 0.0);
        assert_eq!(edge.y_max, 100.0);
    }

    #[test]
    fn test_edge_x_at() {
        let p0 = Point::new(0.0, 0.0);
        let p1 = Point::new(100.0, 100.0);
        let edge = Edge::new(p0, p1).unwrap();

        // 45-degree line: x should equal y
        assert!((edge.x_at(0.0) - 0.0).abs() < 0.001);
        assert!((edge.x_at(50.0) - 50.0).abs() < 0.001);
        assert!((edge.x_at(100.0) - 100.0).abs() < 0.001);
    }

    #[test]
    fn test_active_edge_step() {
        let p0 = Point::new(0.0, 0.0);
        let p1 = Point::new(100.0, 100.0);
        let edge = Edge::new(p0, p1).unwrap();

        // One scanline down, x moves by the inverse slope.
        assert!((edge.x_at(1.5) - edge.x_at(0.5) - 1.0).abs() < 0.001);
    }

    #[test]
    fn test_global_edge_table_ordering() {
        let edges = vec![
            Edge::new(Point::new(0.0, 50.0), Point::new(10.0, 100.0)).unwrap(),
            Edge::new(Point::new(0.0, 0.0), Point::new(10.0, 50.0)).unwrap(),
            Edge::new(Point::new(0.0, 25.0), Point::new(10.0, 75.0)).unwrap(),
        ];

        // Edges are activated in order of their top.
        let active = ActiveEdges::new(&edges);
        assert_eq!(active.order, [1, 2, 0]);
    }

    #[test]
    fn test_active_edge_table_spans_even_odd() {
        // Simulate a square: 2 vertical edges
        let edges = [
            Edge::new(Point::new(10.0, 0.0), Point::new(10.0, 100.0)).unwrap(),
            Edge::new(Point::new(50.0, 0.0), Point::new(50.0, 100.0)).unwrap(),
        ];
        let mut active = ActiveEdges::new(&edges);
        let mut spans = Vec::new();
        active.spans_at(50.0, FillType::EvenOdd, &mut spans);
        assert_eq!(spans.len(), 1);
        assert!((spans[0].0 - 10.0).abs() < 0.001);
        assert!((spans[0].1 - 50.0).abs() < 0.001);
    }

    #[test]
    fn test_active_edge_table_spans_nonzero() {
        // A square traversed clockwise: the left edge goes down (winding
        // +1), the right edge goes up (winding -1).
        let edges = [
            Edge::new(Point::new(10.0, 0.0), Point::new(10.0, 100.0)).unwrap(),
            Edge::new(Point::new(50.0, 100.0), Point::new(50.0, 0.0)).unwrap(),
        ];
        let mut active = ActiveEdges::new(&edges);
        let mut spans = Vec::new();
        active.spans_at(50.0, FillType::Winding, &mut spans);

        // At the scanline the winding goes 0 -> +1 -> 0: one span from
        // left to right.
        assert_eq!(spans.len(), 1);
        assert!((spans[0].0 - 10.0).abs() < 0.001);
        assert!((spans[0].1 - 50.0).abs() < 0.001);
    }

    #[test]
    fn test_strokes_under_magnification_follow_the_curve_in_device_pixels() {
        // A radius-1.5 circle stroked 0.04 wide under a 50x CTM: a 2 px
        // ring of radius 75. Flattened at a local-space tolerance the ring
        // was a coarse polygon up to 5.6 px off; every painted pixel must be
        // within a pixel of the true ring and every pixel well inside the
        // ring painted.
        for anti_alias in [false, true] {
            let mut buffer = PixelBuffer::new(200, 200);
            let mut r = Rasterizer::new(&mut buffer);
            let mut m = Matrix::translate(100.0, 100.0);
            m = m.concat(&Matrix::scale(50.0, 50.0));
            r.set_matrix(&m);
            let mut paint = Paint::new();
            paint.set_color32(Color::from_argb(255, 255, 255, 255));
            paint.set_style(Style::Stroke);
            paint.set_stroke_width(0.04);
            paint.set_anti_alias(anti_alias);
            let mut b = PathBuilder::new();
            b.add_circle(0.0, 0.0, 1.5);
            r.draw_path(&b.build(), &paint);

            for y in 0..200_i16 {
                for x in 0..200_i16 {
                    let (dx, dy) = (f32::from(x) - 99.5, f32::from(y) - 99.5);
                    let off_ring = (dx.hypot(dy) - 75.0).abs();
                    let alpha = buffer
                        .get_pixel(i32::from(x), i32::from(y))
                        .unwrap()
                        .alpha();
                    if off_ring > 2.0 {
                        assert_eq!(alpha, 0, "aa={anti_alias}: stray pixel ({x}, {y})");
                    } else if off_ring < 0.25 {
                        assert_eq!(alpha, 255, "aa={anti_alias}: gap at ({x}, {y})");
                    }
                }
            }
        }
    }

    /// A closed regular `n`-gon of radius 150 around (200, 200).
    fn regular_polygon(sides: u16) -> Path {
        let mut builder = PathBuilder::new();
        for side in 0..sides {
            let angle = f32::from(side) / f32::from(sides) * std::f32::consts::TAU;
            let (x, y) = (
                150.0f32.mul_add(angle.cos(), 200.0),
                150.0f32.mul_add(angle.sin(), 200.0),
            );
            if side == 0 {
                builder.move_to(x, y);
            } else {
                builder.line_to(x, y);
            }
        }
        builder.close();
        builder.build()
    }

    #[test]
    fn test_stroke_and_fill_is_the_union_blended_once() {
        // Translucent StrokeAndFill: every pixel inside the path or its
        // stroke is blended exactly once, whatever the contours (open,
        // self-intersecting, even-odd with a hole the stroke overlaps).
        let mut open = PathBuilder::new();
        open.move_to(20.0, 20.0)
            .line_to(80.0, 30.0)
            .line_to(40.0, 80.0);
        let mut star = PathBuilder::new();
        star.move_to(50.0, 10.0)
            .line_to(74.0, 85.0)
            .line_to(12.0, 38.0)
            .line_to(88.0, 38.0)
            .line_to(26.0, 85.0)
            .close();
        let star = star.build();
        let mut even_odd_star = star.clone();
        even_odd_star.set_fill_type(FillType::EvenOdd);
        for (name, path) in [
            ("open", open.build()),
            ("star", star),
            ("even-odd star", even_odd_star),
        ] {
            for anti_alias in [false, true] {
                let mut paint = Paint::new();
                paint.set_color32(Color::from_argb(128, 255, 0, 0));
                paint.set_stroke_width(6.0);
                paint.set_anti_alias(anti_alias);
                let draw = |style: Style| {
                    let mut buffer = PixelBuffer::new(100, 100);
                    let mut p = paint.clone();
                    p.set_style(style);
                    Rasterizer::new(&mut buffer).draw_path(&path, &p);
                    buffer
                };
                let (both, fill, stroke) = (
                    draw(Style::StrokeAndFill),
                    draw(Style::Fill),
                    draw(Style::Stroke),
                );
                for y in 0..100 {
                    for x in 0..100 {
                        let alpha = |b: &PixelBuffer| b.get_pixel(x, y).unwrap().alpha();
                        let (a, f, s) = (alpha(&both), alpha(&fill), alpha(&stroke));
                        let what = format!("{name} aa={anti_alias} ({x}, {y})");
                        // Never more than one blend, at least what either
                        // part covers alone, nothing where neither is.
                        assert!(a <= 128, "{what}: double blend {a}");
                        assert!(a >= f.max(s), "{what}: {a} < max({f}, {s})");
                        assert!(a == 0 || f > 0 || s > 0, "{what}: stray {a}");
                    }
                }
            }
        }
    }

    #[test]
    fn test_stroke_and_fill_costs_a_scan_not_a_path_operation() {
        // The union used to be a boolean path operation: 25 to 60 times
        // the cost of the stroke alone. It is now a second edge list in
        // the same scan.
        let path = regular_polygon(500);
        let mut paint = Paint::new();
        paint.set_color32(Color::from_argb(128, 0, 0, 255));
        paint.set_stroke_width(4.0);
        paint.set_anti_alias(true);
        let best_of = |style: Style| {
            let mut p = paint.clone();
            p.set_style(style);
            (0..5)
                .map(|_| {
                    let mut buffer = PixelBuffer::new(400, 400);
                    let start = std::time::Instant::now();
                    Rasterizer::new(&mut buffer).draw_path(&path, &p);
                    start.elapsed()
                })
                .min()
                .unwrap()
        };
        let stroke = best_of(Style::Stroke);
        let fill = best_of(Style::Fill);
        let both = best_of(Style::StrokeAndFill);
        assert!(
            both < (stroke + fill) * 6,
            "StrokeAndFill {both:?} vs stroke {stroke:?} + fill {fill:?}"
        );
    }

    /// 400 separate strokes fanned over a 400x400 area, most of them far
    /// from the top-left corner.
    fn many_contours() -> Path {
        let mut builder = PathBuilder::new();
        for step in 0..400_u16 {
            let t = f32::from(step);
            let (x, y) = ((t * 37.0) % 400.0, (t * 91.0) % 400.0);
            builder
                .move_to(x, y)
                .line_to(x + 9.0, y + 4.0)
                .line_to(x + 2.0, y + 11.0);
        }
        builder.build()
    }

    #[test]
    fn test_only_contours_whose_stroke_is_visible_are_stroked() {
        let path = many_contours();
        // The outline built for a 48x48 view is a small part of the whole
        // one...
        let mut paint = Paint::new();
        paint.set_style(Style::Stroke);
        paint.set_stroke_width(7.0);
        let whole = stroke_outline(&path, &paint, 1.0, None).unwrap();
        let view = Rect::new(-2.0, -2.0, 50.0, 50.0);
        let seen = stroke_outline(&path, &paint, 1.0, Some(&view)).unwrap();
        assert!(seen.verb_count() > 0);
        assert!(
            seen.verb_count() * 10 < whole.verb_count(),
            "{} of {} verbs",
            seen.verb_count(),
            whole.verb_count()
        );

        // ...and culling changes no pixel: the 48x48 corner of a draw on a
        // surface that shows everything is what a 48x48 surface gets, for
        // every cap and join (wide miters and square caps reach in from
        // contours whose points are outside).
        for (cap, join) in [
            (
                skia_rs_paint::StrokeCap::Butt,
                skia_rs_paint::StrokeJoin::Miter,
            ),
            (
                skia_rs_paint::StrokeCap::Square,
                skia_rs_paint::StrokeJoin::Bevel,
            ),
            (
                skia_rs_paint::StrokeCap::Round,
                skia_rs_paint::StrokeJoin::Round,
            ),
        ] {
            for (style, anti_alias) in [
                (Style::Stroke, false),
                (Style::Stroke, true),
                (Style::StrokeAndFill, true),
            ] {
                let mut paint = Paint::new();
                paint.set_color32(Color::from_argb(160, 0, 0, 255));
                paint.set_style(style);
                paint.set_stroke_width(7.0);
                paint.set_stroke_cap(cap);
                paint.set_stroke_join(join);
                paint.set_anti_alias(anti_alias);
                let draw = |size: i32| {
                    let mut buffer = PixelBuffer::new(size, size);
                    let mut r = Rasterizer::new(&mut buffer);
                    r.set_matrix(&Matrix::translate(-3.0, -5.0));
                    r.draw_path(&path, &paint);
                    buffer
                };
                let (whole, corner) = (draw(420), draw(48));
                for y in 0..48 {
                    for x in 0..48 {
                        assert_eq!(
                            corner.get_pixel(x, y),
                            whole.get_pixel(x, y),
                            "{cap:?} {join:?} {style:?} aa={anti_alias} ({x}, {y})"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn test_unite_spans_merges_overlaps_and_keeps_order() {
        let mut out = Vec::new();
        unite_spans(
            &[(0.0, 2.0), (5.0, 6.0), (10.0, 11.0)],
            &[(1.0, 3.0), (3.0, 4.0), (8.0, 9.0), (10.5, 12.0)],
            &mut out,
        );
        assert_eq!(out, [(0.0, 4.0), (5.0, 6.0), (8.0, 9.0), (10.0, 12.0)]);
        unite_spans(&[], &[(1.0, 2.0)], &mut out);
        assert_eq!(out, [(1.0, 2.0)]);
        unite_spans(&[(f32::NAN, 2.0)], &[], &mut out);
        assert_eq!(out, Vec::new());

        subtract_spans(
            &[(0.0, 10.0), (20.0, 30.0), (40.0, 50.0)],
            &[
                (-5.0, 1.0),
                (3.0, 4.0),
                (9.0, 22.0),
                (25.0, 26.0),
                (39.0, 60.0),
            ],
            &mut out,
        );
        assert_eq!(out, [(1.0, 3.0), (4.0, 9.0), (22.0, 25.0), (26.0, 30.0)]);
        subtract_spans(&[(0.0, 1.0)], &[], &mut out);
        assert_eq!(out, [(0.0, 1.0)]);
    }

    #[test]
    fn test_stroke_and_fill_of_an_inverse_path_keeps_the_stroke_band() {
        // Inverse fill: everything outside the square, plus the stroke
        // band that reaches 3 px into it. Translucent, blended once.
        let mut b = PathBuilder::new();
        b.add_rect(&Rect::new(20.0, 20.0, 60.0, 60.0));
        let mut path = b.build();
        path.set_fill_type(FillType::InverseWinding);
        let mut paint = Paint::new();
        paint.set_color32(Color::from_argb(128, 0, 255, 0));
        paint.set_style(Style::StrokeAndFill);
        paint.set_stroke_width(6.0);
        for anti_alias in [false, true] {
            paint.set_anti_alias(anti_alias);
            let mut buffer = PixelBuffer::new(80, 80);
            Rasterizer::new(&mut buffer).draw_path(&path, &paint);
            for y in 0..80 {
                for x in 0..80 {
                    let inside = (23..57).contains(&x) && (23..57).contains(&y);
                    let expected = if inside { 0 } else { 128 };
                    assert_eq!(
                        buffer.get_pixel(x, y).unwrap().alpha(),
                        expected,
                        "aa={anti_alias} ({x}, {y})"
                    );
                }
            }
        }
    }

    #[test]
    fn test_fill_triangle_path() {
        use skia_rs_path::PathBuilder;

        let mut buffer = PixelBuffer::new(100, 100);
        buffer.clear(Color::from_argb(255, 255, 255, 255));

        let mut rasterizer = Rasterizer::new(&mut buffer);
        let mut paint = Paint::new();
        paint.set_color32(Color::from_argb(255, 255, 0, 0));
        paint.set_style(Style::Fill);

        // Create a triangle path
        let mut builder = PathBuilder::new();
        builder
            .move_to(50.0, 10.0)
            .line_to(90.0, 90.0)
            .line_to(10.0, 90.0)
            .close();
        let path = builder.build();

        rasterizer.draw_path(&path, &paint);

        // Check a pixel inside the triangle (centroid-ish)
        let pixel = buffer.get_pixel(50, 60).unwrap();
        assert_eq!(pixel.red(), 255, "Triangle should be filled at center");

        // Check a pixel outside the triangle
        let pixel = buffer.get_pixel(10, 10).unwrap();
        assert_eq!(pixel.red(), 255, "Outside should remain white (background)");
        assert_eq!(pixel.green(), 255);
    }

    #[test]
    fn test_fill_complex_polygon() {
        use skia_rs_path::PathBuilder;

        let mut buffer = PixelBuffer::new(100, 100);
        buffer.clear(Color::from_argb(255, 0, 0, 0));

        let mut rasterizer = Rasterizer::new(&mut buffer);
        let mut paint = Paint::new();
        paint.set_color32(Color::from_argb(255, 0, 255, 0));
        paint.set_style(Style::Fill);

        // Create a star-like shape (self-intersecting)
        let mut builder = PathBuilder::new();
        builder
            .move_to(50.0, 10.0)
            .line_to(61.0, 40.0)
            .line_to(90.0, 40.0)
            .line_to(68.0, 58.0)
            .line_to(79.0, 90.0)
            .line_to(50.0, 70.0)
            .line_to(21.0, 90.0)
            .line_to(32.0, 58.0)
            .line_to(10.0, 40.0)
            .line_to(39.0, 40.0)
            .close();
        let path = builder.build();

        rasterizer.draw_path(&path, &paint);

        // The path should have some filled pixels
        // Check center region
        let pixel = buffer.get_pixel(50, 50).unwrap();
        // With even-odd rule, center of star might not be filled
        // With non-zero (default), it should be filled
        assert_eq!(pixel.green(), 255, "Star center should be filled");
    }

    // ============ Conformance-audit regression tests (Task 4) ============

    #[test]
    fn test_fill_rect_rotated_ctm_scan_converts_quad() {
        // Under a rotated CTM, fill_rect must fill the mapped QUAD, not the
        // axis-aligned bounding box of the quad.
        let mut buffer = PixelBuffer::new(100, 100);
        let mut r = Rasterizer::new(&mut buffer);
        // Rotate 45 degrees about (50, 50).
        let rot = Matrix::translate(50.0, 50.0)
            .concat(&Matrix::rotate(std::f32::consts::FRAC_PI_4))
            .concat(&Matrix::translate(-50.0, -50.0));
        r.set_matrix(&rot);
        let mut paint = Paint::new();
        paint.set_color32(Color::from_argb(255, 255, 0, 0));
        r.fill_rect(&Rect::from_xywh(20.0, 20.0, 60.0, 60.0), &paint);

        // Center is inside the rotated quad.
        assert_eq!(buffer.get_pixel(50, 50).unwrap().red(), 255);
        // The AABB corner (25, 25) is OUTSIDE the rotated quad (the quad is a
        // diamond centered at 50,50 with vertices ~(50, 7.5)...).
        assert_eq!(
            buffer.get_pixel(25, 25).unwrap().alpha(),
            0,
            "AABB corner outside the rotated quad must not be filled"
        );
        // A diamond vertex region is inside.
        assert_eq!(buffer.get_pixel(50, 15).unwrap().red(), 255);
    }

    #[test]
    fn test_stroke_rect_honors_stroke_width() {
        // Stroke width 10 centered on the rect edge: a band [15, 25] around
        // the x=20 edge must be filled; the rect center must not be.
        let mut buffer = PixelBuffer::new(100, 100);
        let mut r = Rasterizer::new(&mut buffer);
        let mut paint = Paint::new();
        paint.set_color32(Color::from_argb(255, 0, 0, 255));
        paint.set_style(Style::Stroke);
        paint.set_stroke_width(10.0);
        r.draw_rect(&Rect::from_xywh(20.0, 20.0, 60.0, 60.0), &paint);

        // 3px inside the stroke band on the left edge.
        assert_eq!(buffer.get_pixel(17, 50).unwrap().blue(), 255);
        assert_eq!(buffer.get_pixel(23, 50).unwrap().blue(), 255);
        // Center: untouched.
        assert_eq!(buffer.get_pixel(50, 50).unwrap().alpha(), 0);
        // Far outside: untouched.
        assert_eq!(buffer.get_pixel(5, 50).unwrap().alpha(), 0);
    }

    #[test]
    fn test_fill_path_honors_shader_in_local_space_with_clip() {
        use skia_rs_paint::shader::{TileMode, shaders};
        use skia_rs_path::PathBuilder;

        // Horizontal gradient black -> white over local x in [0, 10].
        // CTM translates by (50, 0): device x=50 is local x=0 (black end),
        // device x=59 is local x=9 (near-white). Sampling in DEVICE space
        // would read far off the gradient end instead.
        let shader = shaders::linear_gradient(
            Point::new(0.0, 0.0),
            Point::new(10.0, 0.0),
            vec![
                skia_rs_core::Color4f::new(0.0, 0.0, 0.0, 1.0),
                skia_rs_core::Color4f::new(1.0, 1.0, 1.0, 1.0),
            ],
            None,
            TileMode::Clamp,
        );

        let mut buffer = PixelBuffer::new(100, 100);
        let mut r = Rasterizer::new(&mut buffer);
        r.set_matrix(&Matrix::translate(50.0, 0.0));
        // Clip: only y in [0, 5).
        r.clip_rect_aa(&Rect::from_xywh(0.0, 0.0, 100.0, 5.0), false);

        let mut paint = Paint::new();
        paint.set_shader(Some(shader));
        let mut b = PathBuilder::new();
        b.add_rect(&Rect::from_xywh(0.0, 0.0, 10.0, 10.0));
        let path = b.build();
        r.draw_path(&path, &paint);

        // Local x=0.5 at device x=50 -> near-black.
        let dark = buffer.get_pixel(50, 2).unwrap();
        assert!(
            dark.red() < 40,
            "local-space start should be dark: {dark:?}"
        );
        // Local x=9.5 at device x=59 -> near-white.
        let bright = buffer.get_pixel(59, 2).unwrap();
        assert!(
            bright.red() > 215,
            "local-space end should be bright: {bright:?}"
        );
        // The clip must be respected by the shader fill.
        assert_eq!(
            buffer.get_pixel(55, 8).unwrap().alpha(),
            0,
            "shader fill must respect the clip"
        );
    }

    #[test]
    fn test_fill_path_aa_routed_and_respects_clip_and_y_max() {
        use skia_rs_path::PathBuilder;

        // An AA paint must produce partial-coverage edge pixels, must not
        // paint below the path's bottom (edges past y_max), and must respect
        // the clip.
        let mut buffer = PixelBuffer::new(60, 60);
        let mut r = Rasterizer::new(&mut buffer);
        r.clip_rect_aa(&Rect::from_xywh(0.0, 0.0, 60.0, 40.0), false);

        let mut paint = Paint::new();
        paint.set_color32(Color::from_argb(255, 255, 0, 0));
        paint.set_anti_alias(true);
        // Triangle with a diagonal edge.
        let mut b = PathBuilder::new();
        b.move_to(10.0, 10.0)
            .line_to(50.0, 10.0)
            .line_to(10.0, 50.0)
            .close();
        let path = b.build();
        r.draw_path(&path, &paint);

        // Interior: fully covered.
        assert_eq!(buffer.get_pixel(15, 15).unwrap().red(), 255);
        // Diagonal edge pixel: partial coverage (alpha strictly between).
        let edge = buffer.get_pixel(30, 29).unwrap();
        assert!(
            edge.alpha() > 0 && edge.alpha() < 255,
            "diagonal edge should be anti-aliased, got alpha {}",
            edge.alpha()
        );
        // Below the clip (y >= 40): nothing, even though the path reaches y=50.
        for y in 41..50 {
            assert_eq!(
                buffer.get_pixel(11, y).unwrap().alpha(),
                0,
                "AA fill must respect the clip at y={y}"
            );
        }
        // Beyond the path bottom (y >= 50): nothing (no stale edges).
        assert_eq!(buffer.get_pixel(11, 52).unwrap().alpha(), 0);
    }

    #[test]
    fn test_inverse_fill_types_fill_complement_within_clip() {
        use skia_rs_path::PathBuilder;

        let mut buffer = PixelBuffer::new(40, 40);
        let mut r = Rasterizer::new(&mut buffer);
        r.clip_rect_aa(&Rect::from_xywh(0.0, 0.0, 30.0, 30.0), false);

        let mut paint = Paint::new();
        paint.set_color32(Color::from_argb(255, 0, 255, 0));
        let mut b = PathBuilder::new();
        b.add_rect(&Rect::from_xywh(10.0, 10.0, 10.0, 10.0));
        let mut path = b.build();
        path.set_fill_type(FillType::InverseWinding);
        r.draw_path(&path, &paint);

        // Inside the rect: NOT filled (complement).
        assert_eq!(buffer.get_pixel(15, 15).unwrap().alpha(), 0);
        // Outside the rect but inside the clip: filled.
        assert_eq!(buffer.get_pixel(5, 5).unwrap().green(), 255);
        assert_eq!(buffer.get_pixel(25, 25).unwrap().green(), 255);
        // Outside the clip: not filled.
        assert_eq!(buffer.get_pixel(35, 35).unwrap().alpha(), 0);
    }

    #[test]
    fn test_fill_circle_translucent_no_double_blend() {
        // Every pixel covered by a translucent circle fill must be blended
        // exactly once: uniform value across the interior.
        let mut buffer = PixelBuffer::new(60, 60);
        let mut r = Rasterizer::new(&mut buffer);
        let mut paint = Paint::new();
        paint.set_color32(Color::from_argb(128, 255, 0, 0));
        r.fill_circle(Point::new(30.0, 30.0), 20.0, &paint);

        // Premul 50% red over transparent = (128, 0, 0, 128) everywhere inside.
        let center = buffer.get_pixel(30, 30).unwrap();
        assert_eq!(center.alpha(), 128);
        assert_eq!(center.red(), 128);
        // Sample many interior pixels: all identical (no double-blended rows).
        for y in 15..45 {
            for x in 15..45 {
                let dx = skia_rs_core::cast::scalar_from_i32(x) - 30.0;
                let dy = skia_rs_core::cast::scalar_from_i32(y) - 30.0;
                if dx.hypot(dy) < 18.0 {
                    let p = buffer.get_pixel(x, y).unwrap();
                    assert_eq!(
                        (p.red(), p.alpha()),
                        (128, 128),
                        "double-blended pixel at ({x}, {y})"
                    );
                }
            }
        }
    }

    #[test]
    fn test_circle_under_nonuniform_scale_becomes_ellipse() {
        // scale(1, 2): a circle of radius 10 at (30, 15) maps to an ellipse
        // with vertical semi-axis 20 centered at (30, 30).
        let mut buffer = PixelBuffer::new(60, 60);
        let mut r = Rasterizer::new(&mut buffer);
        r.set_matrix(&Matrix::scale(1.0, 2.0));
        let mut paint = Paint::new();
        paint.set_color32(Color::from_argb(255, 255, 0, 0));
        r.draw_circle(Point::new(30.0, 15.0), 10.0, &paint);

        // Vertical extremes of the ellipse (y = 30 +/- ~19) are covered.
        assert_eq!(buffer.get_pixel(30, 12).unwrap().red(), 255);
        assert_eq!(buffer.get_pixel(30, 48).unwrap().red(), 255);
        // A circle of radius 10 (or 20) would NOT cover (39, 30)+(30,12)
        // simultaneously; check horizontal extent stays ~10.
        assert_eq!(buffer.get_pixel(38, 30).unwrap().red(), 255);
        assert_eq!(
            buffer.get_pixel(45, 30).unwrap().alpha(),
            0,
            "horizontal semi-axis must stay ~10"
        );
    }

    #[test]
    fn test_stroke_and_fill_translucent_no_double_blend() {
        // StrokeAndFill must not double-blend the region where fill and
        // stroke overlap: one uniform value across fill+stroke geometry.
        let mut buffer = PixelBuffer::new(60, 60);
        let mut r = Rasterizer::new(&mut buffer);
        let mut paint = Paint::new();
        paint.set_color32(Color::from_argb(128, 0, 0, 255));
        paint.set_style(Style::StrokeAndFill);
        paint.set_stroke_width(6.0);
        r.draw_rect(&Rect::from_xywh(20.0, 20.0, 20.0, 20.0), &paint);

        // Points: rect interior, on the rect edge (overlap zone), and inside
        // the outset band. All must be single-blended: (0,0,128,128) premul.
        for &(x, y) in &[(30, 30), (20, 30), (18, 30), (30, 20), (30, 42)] {
            let p = buffer.get_pixel(x, y).unwrap();
            assert_eq!(
                (p.blue(), p.alpha()),
                (128, 128),
                "double blend at ({x}, {y}): {p:?}"
            );
        }
        // Outside the outset band: untouched.
        assert_eq!(buffer.get_pixel(10, 30).unwrap().alpha(), 0);
    }

    #[test]
    fn test_winding_number_calculation() {
        // Test that the winding rule correctly handles overlapping regions
        use skia_rs_path::PathBuilder;

        let mut buffer = PixelBuffer::new(100, 100);

        // Create two overlapping squares - with non-zero winding, overlap is filled
        let mut path_builder = PathBuilder::new();

        // First square (clockwise)
        path_builder
            .move_to(20.0, 20.0)
            .line_to(60.0, 20.0)
            .line_to(60.0, 60.0)
            .line_to(20.0, 60.0)
            .close();

        // Second square (also clockwise, overlapping)
        path_builder
            .move_to(40.0, 40.0)
            .line_to(80.0, 40.0)
            .line_to(80.0, 80.0)
            .line_to(40.0, 80.0)
            .close();

        let mut path = path_builder.build();
        path.set_fill_type(FillType::Winding);

        buffer.clear(Color::from_argb(255, 255, 255, 255));
        let mut rasterizer = Rasterizer::new(&mut buffer);
        let mut paint = Paint::new();
        paint.set_color32(Color::from_argb(255, 255, 0, 0));

        rasterizer.fill_path(&path, &paint);

        // With non-zero winding, the overlap region should be filled
        let overlap_pixel = buffer.get_pixel(50, 50).unwrap();
        assert_eq!(overlap_pixel.red(), 255, "Overlap should be filled");
    }

    // ============ Full-code-review regression tests ============

    fn horizontal_gradient(width: f32) -> skia_rs_paint::ShaderRef {
        use skia_rs_paint::shader::{TileMode, shaders};
        shaders::linear_gradient(
            Point::new(0.0, 0.0),
            Point::new(width, 0.0),
            vec![
                skia_rs_core::Color4f::new(0.0, 0.0, 0.0, 1.0),
                skia_rs_core::Color4f::new(1.0, 1.0, 1.0, 1.0),
            ],
            None,
            TileMode::Clamp,
        )
    }

    #[test]
    fn test_oval_fill_uses_conic_weight() {
        // Ellipse centered (120, 70), semi-axes 100 x 50. Treating its
        // w = sqrt(2)/2 conics as plain quads bulges the 45-degree boundary
        // from 0.707 to 0.75 of the semi-axes.
        let mut buffer = PixelBuffer::new(240, 140);
        let mut r = Rasterizer::new(&mut buffer);
        let mut paint = Paint::new();
        paint.set_color32(Color::from_argb(255, 255, 0, 0));
        r.draw_oval(&Rect::new(20.0, 20.0, 220.0, 120.0), &paint);

        // Normalized radius ~0.98: inside the true ellipse.
        assert_eq!(buffer.get_pixel(189, 104).unwrap().red(), 255);
        // Normalized radius ~1.04: outside the ellipse, but inside the
        // quad-approximated bulge.
        assert_eq!(
            buffer.get_pixel(193, 106).unwrap().alpha(),
            0,
            "conic weight ignored: oval bulges at 45 degrees"
        );
        // Mirror quadrant too.
        assert_eq!(buffer.get_pixel(46, 33).unwrap().alpha(), 0);
        assert_eq!(buffer.get_pixel(50, 35).unwrap().red(), 255);
    }

    #[test]
    fn test_hairline_oval_follows_conic() {
        let mut buffer = PixelBuffer::new(240, 140);
        let mut r = Rasterizer::new(&mut buffer);
        let mut paint = Paint::new();
        paint.set_color32(Color::from_argb(255, 255, 255, 255));
        paint.set_style(Style::Stroke);
        r.draw_oval(&Rect::new(20.0, 20.0, 220.0, 120.0), &paint);

        let any_set = |cx: i32, cy: i32| {
            (-1..=1).any(|dy| {
                (-1..=1).any(|dx| buffer.get_pixel(cx + dx, cy + dy).unwrap().alpha() != 0)
            })
        };
        // The true ellipse passes through ~(190.7, 105.4).
        assert!(any_set(190, 105), "outline missing on the true ellipse");
        // The quad approximation would pass through (195, 107.5) instead.
        assert!(!any_set(195, 107), "outline drawn on the quad bulge");
    }

    #[test]
    fn test_large_conic_circle_matches_true_circle() {
        // A radius-2000 circle viewed through a 100x100 window around its
        // 45-degree point. Adaptive flattening must keep the polyline within
        // a fraction of a pixel of the true circle (fixed 8-step flattening
        // would be off by pixels; quad evaluation by ~120px).
        let mut buffer = PixelBuffer::new(100, 100);
        let mut r = Rasterizer::new(&mut buffer);
        r.set_matrix(&Matrix::translate(-1380.0, -1380.0));
        let mut paint = Paint::new();
        paint.set_color32(Color::from_argb(255, 0, 255, 0));
        let mut b = PathBuilder::new();
        b.add_circle(0.0, 0.0, 2000.0);
        r.draw_path(&b.build(), &paint);

        let (mut inside, mut outside) = (0, 0);
        for y in 0..100 {
            for x in 0..100 {
                let px = skia_rs_core::cast::scalar_from_i32(x) + 1380.5;
                let py = skia_rs_core::cast::scalar_from_i32(y) + 1380.5;
                let d = px.hypot(py);
                let alpha = buffer.get_pixel(x, y).unwrap().alpha();
                if d < 1998.5 {
                    assert_eq!(alpha, 255, "({x}, {y}) at distance {d} must be filled");
                    inside += 1;
                } else if d > 2001.5 {
                    assert_eq!(alpha, 0, "({x}, {y}) at distance {d} must be empty");
                    outside += 1;
                }
            }
        }
        assert!(
            inside > 1000 && outside > 1000,
            "window must straddle the arc"
        );
    }

    #[test]
    fn test_open_contour_fill_is_implicitly_closed() {
        // Fills treat open contours as closed (SkPath fill semantics).
        let mut buffer = PixelBuffer::new(60, 60);
        let mut r = Rasterizer::new(&mut buffer);
        let mut paint = Paint::new();
        paint.set_color32(Color::from_argb(255, 255, 0, 0));
        let mut b = PathBuilder::new();
        b.move_to(10.0, 10.0)
            .line_to(50.0, 10.0)
            .line_to(50.0, 50.0);
        r.draw_path(&b.build(), &paint);

        assert_eq!(buffer.get_pixel(40, 20).unwrap().red(), 255);
        assert_eq!(buffer.get_pixel(20, 40).unwrap().alpha(), 0);
    }

    #[test]
    fn test_huge_and_non_finite_geometry_is_bounded_by_surface() {
        // Every draw below used to loop over the saturated i32 extent of
        // the geometry (seconds to forever) or overflow; all must now cost
        // O(surface) and clip correctly.
        let start = std::time::Instant::now();
        let mut buffer = PixelBuffer::new(64, 64);
        let mut r = Rasterizer::new(&mut buffer);
        let mut paint = Paint::new();
        paint.set_color32(Color::from_argb(255, 255, 0, 0));

        // Huge rects (non-AA row loop).
        r.fill_rect(&Rect::new(-1e9, -1e9, 1e9, 1e9), &paint);
        r.fill_rect(&Rect::new(f32::MIN, f32::MIN, f32::MAX, f32::MAX), &paint);
        r.fill_rect(&Rect::new(f32::NAN, 0.0, 10.0, f32::INFINITY), &paint);

        // Huge circles: fill, AA fill, hairline, AA hairline.
        let mut green = Paint::new();
        green.set_color32(Color::from_argb(255, 0, 255, 0));
        // (f32 resolves whole pixels at 1e7: the left edge is at x = 16.)
        r.fill_circle(Point::new(10_000_016.0, 32.0), 1e7, &green);
        green.set_anti_alias(true);
        r.draw_circle(Point::new(10_000_016.0, 32.0), 1e7, &green);
        green.set_style(Style::Stroke);
        r.draw_circle(Point::new(32.0, 32.0), 3e9, &green);
        green.set_anti_alias(false);
        r.draw_circle(Point::new(32.0, 32.0), 3e9, &green);
        r.draw_circle(Point::new(f32::NAN, 32.0), 200.0, &green);
        r.draw_circle(Point::new(3e9, 3e9), 1e6, &green);

        // Huge / non-finite lines, both rasterizers.
        let mut blue = Paint::new();
        blue.set_color32(Color::from_argb(255, 0, 0, 255));
        r.draw_line(Point::new(-3e9, 0.0), Point::new(3e9, 10.0), &blue);
        r.draw_line(Point::new(40.0, -3e9), Point::new(40.0, 3e9), &blue);
        r.draw_line(Point::new(f32::NAN, 0.0), Point::new(10.0, 10.0), &blue);
        r.draw_point(Point::new(f32::INFINITY, 1.0), &blue);
        blue.set_anti_alias(true);
        r.draw_line(Point::new(-3e9, 49.5), Point::new(3e9, 49.5), &blue);
        r.draw_line(
            Point::new(f32::NEG_INFINITY, 0.0),
            Point::new(10.0, 10.0),
            &blue,
        );

        // Huge paths: fill, hairline and non-AA clip.
        let mut b = PathBuilder::new();
        b.move_to(-2e9, -2e9)
            .quad_to(0.0, 4e9, 2e9, -2e9)
            .cubic_to(3e9, 3e9, -3e9, 3e9, -2e9, 2e9)
            .line_to(f32::NAN, 5.0)
            .close();
        let wild = b.build();
        let mut hair = Paint::new();
        hair.set_style(Style::Stroke);
        r.draw_path(&wild, &hair);
        hair.set_anti_alias(true);
        r.draw_path(&wild, &hair);
        assert!(path_to_region(&wild, &IRect::new(0, 0, 64, 64)).is_some());

        assert!(
            start.elapsed() < crate::time_bound(10),
            "huge geometry must be clipped before rasterizing"
        );

        // The huge rect covered the whole surface...
        assert_eq!(buffer.get_pixel(0, 0).unwrap().alpha(), 255);
        assert_eq!(buffer.get_pixel(63, 63).unwrap().alpha(), 255);
        // ...the huge filled circle (left edge at x = 16) covers x >= 17...
        assert_eq!(buffer.get_pixel(20, 2).unwrap().green(), 255);
        assert_eq!(buffer.get_pixel(12, 2).unwrap().green(), 0);
        // ...and the huge lines cross the surface where they should: the
        // shallow one passes through y = 5 at x = 0, the vertical through
        // x = 40, the AA horizontal runs along the centers of row 49
        // (pixel centers are at .5, as in SkScan_Antihair).
        assert_eq!(buffer.get_pixel(0, 5).unwrap().blue(), 255);
        assert_eq!(buffer.get_pixel(40, 30).unwrap().blue(), 255);
        assert!(buffer.get_pixel(5, 49).unwrap().blue() > 200);
    }

    #[test]
    fn test_aliased_line_pixels_match_bresenham_set() {
        // The line must produce one pixel per major-axis step in every
        // octant. Like `SkScan::HairLine` the span is half-open along the
        // major axis, so a 20-unit line is 20 pixels (joined segments do
        // not double-blend their shared vertex).
        for &(x1, y1) in &[(20, 7), (7, 20), (-20, 7), (-7, -20), (20, 0), (0, -20)] {
            let mut buffer = PixelBuffer::new(64, 64);
            let mut r = Rasterizer::new(&mut buffer);
            let mut paint = Paint::new();
            paint.set_color32(Color::from_argb(255, 255, 255, 255));
            let f = skia_rs_core::cast::scalar_from_i32;
            r.draw_line(
                Point::new(32.0, 32.0),
                Point::new(f(32 + x1), f(32 + y1)),
                &paint,
            );
            let count = buffer
                .pixels
                .as_chunks::<4>()
                .0
                .iter()
                .filter(|p| p[3] != 0)
                .count();
            assert_eq!(
                count,
                usize::try_from(x1.abs().max(y1.abs())).unwrap(),
                "line to ({x1}, {y1})"
            );
        }
    }

    #[test]
    fn test_stroke_circle_hairline_respects_clip() {
        let mut buffer = PixelBuffer::new(60, 60);
        let mut r = Rasterizer::new(&mut buffer);
        r.clip_rect_aa(&Rect::from_xywh(0.0, 0.0, 30.0, 60.0), false);
        let mut paint = Paint::new();
        paint.set_color32(Color::from_argb(255, 255, 0, 0));
        paint.set_style(Style::Stroke);
        r.draw_circle(Point::new(30.0, 30.0), 20.0, &paint);

        // Left extreme: inside the clip, drawn.
        assert_eq!(buffer.get_pixel(10, 30).unwrap().red(), 255);
        // Right extreme and the whole right half: clipped.
        assert_eq!(buffer.get_pixel(50, 30).unwrap().alpha(), 0);
        for y in 0..60 {
            for x in 30..60 {
                assert_eq!(
                    buffer.get_pixel(x, y).unwrap().alpha(),
                    0,
                    "hairline circle escaped the clip at ({x}, {y})"
                );
            }
        }
    }

    #[test]
    fn test_aa_circle_lines_and_points_use_shader() {
        let mut buffer = PixelBuffer::new(60, 60);
        let mut r = Rasterizer::new(&mut buffer);
        let mut paint = Paint::new();
        paint.set_shader(Some(horizontal_gradient(60.0)));
        paint.set_anti_alias(true);
        r.draw_circle(Point::new(30.0, 30.0), 25.0, &paint);

        let dark = buffer.get_pixel(10, 30).unwrap();
        let bright = buffer.get_pixel(50, 30).unwrap();
        assert_eq!(dark.alpha(), 255);
        assert!(
            dark.red() < 80,
            "left of AA circle should be dark: {dark:?}"
        );
        assert!(
            bright.red() > 180,
            "AA circle must sample the shader, got {bright:?}"
        );

        // Hairlines (both rasterizers), hairline circles and points too.
        let mut buffer = PixelBuffer::new(60, 60);
        let mut r = Rasterizer::new(&mut buffer);
        paint.set_style(Style::Stroke);
        // (y = 5.5 is the center of row 5.)
        r.draw_line(Point::new(0.0, 5.5), Point::new(60.0, 5.5), &paint);
        paint.set_anti_alias(false);
        r.draw_line(Point::new(0.0, 10.0), Point::new(60.0, 10.0), &paint);
        r.draw_point(Point::new(55.0, 15.0), &paint);
        r.draw_circle(Point::new(30.0, 40.0), 15.0, &paint);
        assert!(buffer.get_pixel(50, 5).unwrap().red() > 180);
        assert!(buffer.get_pixel(50, 10).unwrap().red() > 180);
        assert!(buffer.get_pixel(5, 10).unwrap().red() < 60);
        assert_eq!(buffer.get_pixel(5, 10).unwrap().alpha(), 255);
        assert!(buffer.get_pixel(55, 15).unwrap().red() > 200);
        // (The right extreme, x = 45, lies in pixel 44.)
        assert!(buffer.get_pixel(44, 40).unwrap().red() > 170);
        assert!(buffer.get_pixel(15, 40).unwrap().red() < 90);
    }

    #[test]
    fn test_coverage_lerps_for_non_coverage_as_alpha_modes() {
        // Src through a half-covered AA clip edge over opaque blue must mix
        // red and blue at full alpha, not store half-transparent red.
        let mut buffer = PixelBuffer::new(10, 10);
        buffer.clear(Color::from_argb(255, 0, 0, 255));
        let mut r = Rasterizer::new(&mut buffer);
        r.clip_rect_aa(&Rect::new(0.5, 0.0, 10.0, 10.0), true);
        let mut paint = Paint::new();
        paint.set_color32(Color::from_argb(255, 255, 0, 0));
        paint.set_blend_mode(BlendMode::Src);
        r.fill_rect(&Rect::from_xywh(0.0, 0.0, 10.0, 10.0), &paint);

        let edge = buffer.get_pixel(0, 5).unwrap();
        assert_eq!(edge.alpha(), 255, "Src must keep uncovered dst: {edge:?}");
        assert!((120..=135).contains(&edge.red()), "{edge:?}");
        assert!((120..=135).contains(&edge.blue()), "{edge:?}");
        let inner = buffer.get_pixel(5, 5).unwrap();
        assert_eq!((inner.red(), inner.blue(), inner.alpha()), (255, 0, 255));

        // Clear through the same edge erases only the covered half.
        let mut buffer = PixelBuffer::new(10, 10);
        buffer.clear(Color::from_argb(255, 0, 0, 255));
        let mut r = Rasterizer::new(&mut buffer);
        r.clip_rect_aa(&Rect::new(0.5, 0.0, 10.0, 10.0), true);
        paint.set_blend_mode(BlendMode::Clear);
        r.fill_rect(&Rect::from_xywh(0.0, 0.0, 10.0, 10.0), &paint);
        let edge = buffer.get_pixel(0, 5).unwrap();
        assert!((120..=135).contains(&edge.alpha()), "{edge:?}");
        assert_eq!(buffer.get_pixel(5, 5).unwrap().alpha(), 0);

        // An AA shape edge with Src over an opaque background stays opaque.
        let mut buffer = PixelBuffer::new(60, 60);
        buffer.clear(Color::from_argb(255, 255, 255, 255));
        let mut r = Rasterizer::new(&mut buffer);
        paint.set_blend_mode(BlendMode::Src);
        paint.set_anti_alias(true);
        let mut b = PathBuilder::new();
        b.move_to(10.0, 10.0)
            .line_to(50.0, 10.0)
            .line_to(10.0, 50.0)
            .close();
        r.draw_path(&b.build(), &paint);
        for y in 0..60 {
            for x in 0..60 {
                assert_eq!(buffer.get_pixel(x, y).unwrap().alpha(), 255, "({x}, {y})");
            }
        }
        let edge = buffer.get_pixel(30, 29).unwrap();
        assert!(edge.green() > 0 && edge.green() < 255, "{edge:?}");
    }

    #[test]
    fn test_blend_pixel_cov_matches_scaled_source_for_src_over() {
        let src = premultiply_color(Color::from_argb(200, 100, 150, 50));
        let dst = premultiply_color(Color::from_argb(180, 60, 90, 200));
        for cov in [1u8, 64, 128, 200, 254] {
            assert_eq!(
                blend_with_coverage(src, dst, cov, BlendMode::SrcOver),
                blend_colors(apply_coverage(src, cov), dst, BlendMode::SrcOver)
            );
        }
        // Dst must be a no-op at any coverage; Src at 0-ish coverage ~ dst.
        assert_eq!(blend_with_coverage(src, dst, 77, BlendMode::Dst), dst);
        let nearly = blend_with_coverage(src, dst, 1, BlendMode::Src);
        assert!((i32::from(nearly.alpha()) - i32::from(dst.alpha())).abs() <= 1);
    }

    #[test]
    fn test_simple_fractional_clip_uses_pixel_centers() {
        // Simple (non-stack) rect clip: a pixel is inside iff its center is.
        // right/bottom = 20.6 includes pixel 20 (center 20.5); 20.4 does not.
        let mut paint = Paint::new();
        paint.set_color32(Color::from_argb(255, 255, 0, 0));
        for &(edge, expect_20) in &[(20.6_f32, true), (20.4_f32, false)] {
            let mut buffer = PixelBuffer::new(40, 40);
            let mut r = Rasterizer::new(&mut buffer);
            r.set_clip(Rect::new(0.0, 0.0, edge, edge));
            r.fill_rect(&Rect::from_xywh(0.0, 0.0, 40.0, 40.0), &paint);
            assert_eq!(buffer.get_pixel(19, 19).unwrap().alpha(), 255);
            assert_eq!(
                buffer.get_pixel(20, 5).unwrap().alpha() == 255,
                expect_20,
                "column 20 with clip edge {edge}"
            );
            assert_eq!(
                buffer.get_pixel(5, 20).unwrap().alpha() == 255,
                expect_20,
                "row 20 with clip edge {edge}"
            );
            assert_eq!(buffer.get_pixel(21, 21).unwrap().alpha(), 0);
        }
    }

    #[test]
    fn test_non_premultiplied_source_does_not_overflow() {
        // A channel above alpha violates the premul contract; blending it
        // over white must saturate instead of overflowing.
        let mut buffer = PixelBuffer::new(2, 1);
        buffer.clear(Color::from_argb(255, 255, 255, 255));
        buffer.blend_pixel(
            0,
            0,
            Color::from_argb(10, 255, 255, 255),
            BlendMode::SrcOver,
        );
        let p = buffer.get_pixel(0, 0).unwrap();
        assert_eq!(
            (p.alpha(), p.red(), p.green(), p.blue()),
            (255, 255, 255, 255)
        );
    }

    // ============ Second-pass review regression tests ============

    #[test]
    fn test_draw_line_honors_stroke_width() {
        // SkCanvas::drawLine always strokes with the paint's width, even
        // for a Fill-style paint; width 0 stays a one-pixel hairline.
        for style in [Style::Stroke, Style::Fill] {
            let mut buffer = PixelBuffer::new(100, 100);
            let mut r = Rasterizer::new(&mut buffer);
            let mut paint = Paint::new();
            paint.set_color32(Color::from_argb(255, 255, 0, 0));
            paint.set_style(style);
            paint.set_stroke_width(10.0);
            r.draw_line(Point::new(10.0, 50.0), Point::new(90.0, 50.0), &paint);
            // Rows 45..55 are covered between x = 10 and x = 90.
            for y in [45, 47, 50, 53, 54] {
                assert_eq!(buffer.get_pixel(50, y).unwrap().red(), 255, "row {y}");
            }
            assert_eq!(buffer.get_pixel(50, 44).unwrap().alpha(), 0);
            assert_eq!(buffer.get_pixel(50, 55).unwrap().alpha(), 0);
            // Butt cap: nothing past the endpoints.
            assert_eq!(buffer.get_pixel(8, 50).unwrap().alpha(), 0);
            assert_eq!(buffer.get_pixel(92, 50).unwrap().alpha(), 0);
        }

        // Round cap extends by half the width past the endpoints.
        let mut buffer = PixelBuffer::new(100, 100);
        let mut r = Rasterizer::new(&mut buffer);
        let mut paint = Paint::new();
        paint.set_color32(Color::from_argb(255, 255, 0, 0));
        paint.set_stroke_width(10.0);
        paint.set_stroke_cap(skia_rs_paint::StrokeCap::Round);
        r.draw_line(Point::new(20.0, 50.0), Point::new(80.0, 50.0), &paint);
        assert_eq!(buffer.get_pixel(17, 50).unwrap().red(), 255);
        assert_eq!(buffer.get_pixel(82, 50).unwrap().red(), 255);
        assert_eq!(buffer.get_pixel(12, 50).unwrap().alpha(), 0);

        // Width 0: exactly one row.
        let mut buffer = PixelBuffer::new(100, 100);
        let mut r = Rasterizer::new(&mut buffer);
        paint.set_stroke_width(0.0);
        r.draw_line(Point::new(10.0, 50.0), Point::new(90.0, 50.0), &paint);
        assert_eq!(buffer.get_pixel(50, 50).unwrap().red(), 255);
        assert_eq!(buffer.get_pixel(50, 49).unwrap().alpha(), 0);
        assert_eq!(buffer.get_pixel(50, 51).unwrap().alpha(), 0);
    }

    #[test]
    fn test_draw_point_honors_stroke_width_and_cap() {
        let mut paint = Paint::new();
        paint.set_color32(Color::from_argb(255, 255, 0, 0));
        paint.set_stroke_width(10.0);

        // Butt cap: a 10x10 square centered on the point, [15, 25).
        let mut buffer = PixelBuffer::new(40, 40);
        Rasterizer::new(&mut buffer).draw_point(Point::new(20.0, 20.0), &paint);
        assert_eq!(buffer.get_pixel(15, 15).unwrap().red(), 255);
        assert_eq!(buffer.get_pixel(24, 24).unwrap().red(), 255);
        assert_eq!(buffer.get_pixel(14, 20).unwrap().alpha(), 0);
        assert_eq!(buffer.get_pixel(25, 20).unwrap().alpha(), 0);
        let drawn = buffer
            .pixels
            .as_chunks::<4>()
            .0
            .iter()
            .filter(|p| p[3] != 0)
            .count();
        assert_eq!(drawn, 100);

        // Round cap: a radius-5 circle (the square's corner stays empty).
        let mut buffer = PixelBuffer::new(40, 40);
        paint.set_stroke_cap(skia_rs_paint::StrokeCap::Round);
        Rasterizer::new(&mut buffer).draw_point(Point::new(20.0, 20.0), &paint);
        assert_eq!(buffer.get_pixel(20, 20).unwrap().red(), 255);
        assert_eq!(buffer.get_pixel(24, 20).unwrap().red(), 255);
        assert_eq!(buffer.get_pixel(15, 15).unwrap().alpha(), 0);

        // Width 0: a single pixel.
        let mut buffer = PixelBuffer::new(40, 40);
        paint.set_stroke_width(0.0);
        Rasterizer::new(&mut buffer).draw_point(Point::new(20.0, 20.0), &paint);
        let drawn = buffer
            .pixels
            .as_chunks::<4>()
            .0
            .iter()
            .filter(|p| p[3] != 0)
            .count();
        assert_eq!(drawn, 1);
    }

    #[test]
    fn test_aa_line_with_endpoint_beyond_i32_is_positioned_correctly() {
        // From far off-surface to (100, 100) with a tiny slope: the visible
        // part runs along y ~= 100. Anchoring on the saturated integer
        // column of the far endpoint used to draw it near y = 71.6.
        let mut buffer = PixelBuffer::new(200, 200);
        let mut r = Rasterizer::new(&mut buffer);
        let mut paint = Paint::new();
        paint.set_color32(Color::from_argb(255, 255, 255, 255));
        paint.set_anti_alias(true);
        r.draw_line(Point::new(-3e9, 0.0), Point::new(100.0, 100.0), &paint);
        for x in [5, 50, 95] {
            let on = u32::from(buffer.get_pixel(x, 99).unwrap().alpha())
                + u32::from(buffer.get_pixel(x, 100).unwrap().alpha());
            assert!(on >= 250, "column {x}: coverage {on} at y ~= 100");
            for y in 60..90 {
                assert_eq!(buffer.get_pixel(x, y).unwrap().alpha(), 0, "({x}, {y})");
            }
        }

        // Mirrored: the far endpoint is the second one.
        let mut buffer = PixelBuffer::new(200, 200);
        let mut r = Rasterizer::new(&mut buffer);
        r.draw_line(Point::new(100.0, 100.0), Point::new(3e9, 0.0), &paint);
        let on = u32::from(buffer.get_pixel(150, 99).unwrap().alpha())
            + u32::from(buffer.get_pixel(150, 100).unwrap().alpha());
        assert!(on >= 250, "coverage {on}");
        assert_eq!(buffer.get_pixel(150, 71).unwrap().alpha(), 0);
        assert_eq!(buffer.get_pixel(150, 28).unwrap().alpha(), 0);
    }

    #[test]
    fn test_aa_line_endpoint_at_negative_coordinate_covers_row_zero() {
        // A horizontal AA line at y = 0.2 is 0.3 above the center of row 0:
        // it covers row 0 by 70% (row -1 by 30%). The endpoint columns used
        // a negative `fract()` and put no coverage on row 0.
        let mut buffer = PixelBuffer::new(60, 10);
        let mut r = Rasterizer::new(&mut buffer);
        let mut paint = Paint::new();
        paint.set_color32(Color::from_argb(255, 255, 255, 255));
        paint.set_anti_alias(true);
        r.draw_line(Point::new(10.5, 0.2), Point::new(50.5, 0.2), &paint);
        // Interior column: 70%.
        let mid = buffer.get_pixel(30, 0).unwrap().alpha();
        assert!((170..=187).contains(&mid), "interior alpha {mid}");
        // Endpoint columns are half covered along x: 35%.
        for x in [10, 50] {
            let a = buffer.get_pixel(x, 0).unwrap().alpha();
            assert!((80..=98).contains(&a), "endpoint column {x} alpha {a}");
        }
    }

    #[test]
    fn test_hairline_circle_translucent_blends_each_pixel_once() {
        // The octant mirrors coincide on the axes and the diagonals; those
        // pixels must not be blended twice.
        let mut buffer = PixelBuffer::new(60, 60);
        let mut r = Rasterizer::new(&mut buffer);
        let mut paint = Paint::new();
        paint.set_color32(Color::from_argb(128, 255, 0, 0));
        paint.set_style(Style::Stroke);
        r.draw_circle(Point::new(30.0, 30.0), 20.0, &paint);
        // (The extremes land in the pixel containing them: the hairline is
        // sampled at pixel centers and floored, as in SkScan::HairLine.)
        for &(x, y) in &[(30, 50), (30, 10), (50, 30), (10, 30)] {
            let hit = (-1..=0).any(|d| {
                buffer.get_pixel(x + d, y).is_some_and(|c| c.alpha() == 128)
                    || buffer.get_pixel(x, y + d).is_some_and(|c| c.alpha() == 128)
            });
            assert!(hit, "({x}, {y})");
        }
        for px in buffer.pixels.as_chunks::<4>().0 {
            assert!(px[3] == 0 || px[3] == 128, "double-blended alpha {}", px[3]);
        }

        // Radius 0 is Skia's empty oval: a butt-capped hairline draws
        // nothing, and nothing is ever blended twice.
        let mut buffer = PixelBuffer::new(10, 10);
        let mut r = Rasterizer::new(&mut buffer);
        r.draw_circle(Point::new(5.0, 5.0), 0.0, &paint);
        for px in buffer.pixels.as_chunks::<4>().0 {
            assert_eq!(px[3], 0);
        }
    }

    #[test]
    fn test_draw_oval_sorts_inverted_rect() {
        // SkCanvas::drawOval sorts its rect: an inverted rect draws the
        // same oval, both for the circle shortcut and the general path.
        let mut paint = Paint::new();
        paint.set_color32(Color::from_argb(255, 0, 255, 0));
        for (inverted, sorted) in [
            (
                Rect::new(40.0, 40.0, 20.0, 20.0),
                Rect::new(20.0, 20.0, 40.0, 40.0),
            ),
            (
                Rect::new(50.0, 40.0, 10.0, 20.0),
                Rect::new(10.0, 20.0, 50.0, 40.0),
            ),
        ] {
            let mut a = PixelBuffer::new(60, 60);
            Rasterizer::new(&mut a).draw_oval(&inverted, &paint);
            let mut b = PixelBuffer::new(60, 60);
            Rasterizer::new(&mut b).draw_oval(&sorted, &paint);
            assert_eq!(a.get_pixel(30, 30).unwrap().green(), 255);
            assert_eq!(a.pixels, b.pixels);
        }
    }

    #[test]
    fn test_nearly_horizontal_edge_keeps_its_crossing() {
        // Edges with a tiny but non-zero dy are real edges.
        assert!(Edge::new(Point::new(0.0, 10.4996), Point::new(100.0, 10.5004)).is_some());
        assert!(Edge::new(Point::new(0.0, 10.5), Point::new(100.0, 10.5)).is_none());

        // The top edge of this triangle straddles the y = 10.5 sample line
        // (crossing it at x = 50). Dropping it left a single crossing on
        // that scanline, so row 10 lost its span [0, 50).
        let mut buffer = PixelBuffer::new(100, 60);
        let mut r = Rasterizer::new(&mut buffer);
        let mut paint = Paint::new();
        paint.set_color32(Color::from_argb(255, 255, 0, 0));
        let mut b = PathBuilder::new();
        b.move_to(0.0, 10.4996)
            .line_to(100.0, 10.5004)
            .line_to(50.0, 50.0)
            .close();
        r.draw_path(&b.build(), &paint);
        assert_eq!(buffer.get_pixel(20, 10).unwrap().red(), 255);
        assert_eq!(buffer.get_pixel(45, 10).unwrap().red(), 255);
        assert_eq!(buffer.get_pixel(70, 10).unwrap().alpha(), 0);
        assert_eq!(buffer.get_pixel(50, 30).unwrap().red(), 255);
        assert_eq!(buffer.get_pixel(50, 9).unwrap().alpha(), 0);
    }

    #[test]
    fn test_rasterizer_clip_methods_use_device_space_with_origin() {
        // A buffer at device origin (100, 100): the clip stack is in device
        // space, so the rasterizer's own clip methods must build their
        // masks/regions over the buffer's *device* rect.
        for use_path in [false, true] {
            for anti_alias in [false, true] {
                let mut buffer = PixelBuffer::new(20, 20);
                let mut r = Rasterizer::new(&mut buffer);
                r.set_origin(100, 100);
                r.set_matrix(&Matrix::translate(-100.0, -100.0));
                r.reset_clip();
                let clip = Rect::new(105.0, 105.0, 110.0, 110.0);
                if use_path {
                    let mut b = PathBuilder::new();
                    b.add_rect(&clip);
                    r.clip_path(&b.build(), anti_alias);
                } else {
                    r.clip_rect_aa(&clip, anti_alias);
                }
                let mut paint = Paint::new();
                paint.set_color32(Color::from_argb(255, 255, 0, 0));
                r.fill_rect(&Rect::new(100.0, 100.0, 120.0, 120.0), &paint);
                let tag = format!("path={use_path} aa={anti_alias}");
                assert_eq!(buffer.get_pixel(7, 7).unwrap().red(), 255, "{tag}");
                assert_eq!(buffer.get_pixel(5, 5).unwrap().red(), 255, "{tag}");
                assert_eq!(buffer.get_pixel(9, 9).unwrap().red(), 255, "{tag}");
                assert_eq!(buffer.get_pixel(4, 7).unwrap().alpha(), 0, "{tag}");
                assert_eq!(buffer.get_pixel(10, 7).unwrap().alpha(), 0, "{tag}");
                assert_eq!(buffer.get_pixel(15, 15).unwrap().alpha(), 0, "{tag}");
            }
        }
    }

    #[test]
    fn test_path_to_region_merges_rows_and_handles_inverse() {
        let mut b = PathBuilder::new();
        b.add_rect(&Rect::new(10.0, 10.0, 30.0, 40.0));
        let mut path = b.build();
        let bounds = IRect::new(0, 0, 50, 50);
        let region = path_to_region(&path, &bounds).unwrap();
        assert_eq!(region.rect_count(), 1);
        assert!(region.contains(10, 10) && region.contains(29, 39));
        assert!(!region.contains(30, 20) && !region.contains(20, 40));

        path.set_fill_type(FillType::InverseWinding);
        let inverse = path_to_region(&path, &bounds).unwrap();
        assert!(!inverse.contains(20, 20));
        assert!(inverse.contains(0, 0) && inverse.contains(49, 49));
        assert!(inverse.contains(5, 20) && inverse.contains(35, 20));
        assert!(inverse.contains(20, 5) && inverse.contains(20, 45));
        assert!(!inverse.contains(50, 20));

        // Too many scanlines (huge logical device): refused, not walked.
        let mut b = PathBuilder::new();
        b.move_to(0.0, -1e9)
            .line_to(1e9, 0.0)
            .line_to(0.0, 1e9)
            .line_to(-1e9, 0.0)
            .close();
        let diamond = b.build();
        let huge = IRect::new(0, 0, i32::MAX, i32::MAX);
        assert!(path_to_region(&diamond, &huge).is_none());
        // A full-range device (wider than i32::MAX) is "too large", not
        // "empty": it must not yield an empty region.
        let full = IRect::new(i32::MIN, i32::MIN, i32::MAX, i32::MAX);
        assert!(path_to_region(&diamond, &full).is_none());
        let wide = IRect::new(i32::MIN, 0, i32::MAX, 10);
        assert!(path_to_region(&diamond, &wide).is_none());
        let inverted = IRect::new(10, 10, 0, 0);
        assert_eq!(path_to_region(&diamond, &inverted).unwrap().rect_count(), 0);
    }

    // ---------------------------------------------------------------------
    // Differential and scaling tests of the scanline fill
    // ---------------------------------------------------------------------

    /// Deterministic xorshift generator.
    struct XorShift(u64);

    impl XorShift {
        fn below(&mut self, bound: u32) -> u32 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            u32::try_from(self.0 % u64::from(bound)).unwrap()
        }

        /// A coordinate around a 100-pixel surface: usually near it, now and
        /// then far outside.
        fn coord(&mut self) -> Scalar {
            let spread: u16 = match self.below(10) {
                0 => 60_000,
                1 | 2 => 2_000,
                _ => 180,
            };
            let whole = u16::try_from(self.below(u32::from(spread))).unwrap();
            let quarters = u8::try_from(self.below(4)).unwrap();
            Scalar::from(whole) + Scalar::from(quarters) / 4.0 - Scalar::from(spread) / 2.0 + 50.0
        }

        fn path(&mut self) -> Path {
            let mut b = PathBuilder::new();
            b.fill_type(
                [
                    FillType::Winding,
                    FillType::EvenOdd,
                    FillType::InverseWinding,
                    FillType::InverseEvenOdd,
                ][self.below(4) as usize],
            );
            for _ in 0..=self.below(3) {
                b.move_to(self.coord(), self.coord());
                for _ in 0..=self.below(6) {
                    match self.below(4) {
                        0 => {
                            b.line_to(self.coord(), self.coord());
                        }
                        1 => {
                            b.quad_to(self.coord(), self.coord(), self.coord(), self.coord());
                        }
                        2 => {
                            let w =
                                Scalar::from(u8::try_from(self.below(40)).unwrap()) / 10.0 + 0.1;
                            b.conic_to(self.coord(), self.coord(), self.coord(), self.coord(), w);
                        }
                        _ => {
                            b.cubic_to(
                                self.coord(),
                                self.coord(),
                                self.coord(),
                                self.coord(),
                                self.coord(),
                                self.coord(),
                            );
                        }
                    }
                }
                if self.below(2) == 0 {
                    b.close();
                }
            }
            b.build()
        }
    }

    /// The fill algorithm this module used before culling and active edges:
    /// every edge of the fully flattened path, tested on every scanline.
    /// Returns the coverage (0-255) of each pixel of a `size x size` surface.
    fn reference_fill(path: &Path, matrix: &Matrix, size: i32, anti_alias: bool) -> Vec<u8> {
        use skia_rs_core::cast::{
            ceil_to_i32, f32_to_u8_sat, floor_to_i32, round_to_i32, scalar_from_i32,
        };
        let columns = usize::try_from(size).unwrap();
        let mut out = vec![0u8; columns * columns];
        let fill_type = path.fill_type();
        let inverse = fill_type.is_inverse();
        let edges = collect_edges_unculled(path, matrix);
        if edges.is_empty() && !inverse {
            return out;
        }
        let (y_min, y_max) = if inverse {
            (0, size)
        } else {
            let ymin = edges.iter().map(|e| e.y_min).fold(f32::INFINITY, f32::min);
            let ymax = edges
                .iter()
                .map(|e| e.y_max)
                .fold(f32::NEG_INFINITY, f32::max);
            (floor_to_i32(ymin).max(0), ceil_to_i32(ymax).min(size))
        };

        for y in y_min..y_max {
            let row = &mut out[usize::try_from(y).unwrap() * columns..][..columns];
            if anti_alias {
                let mut coverage = vec![0.0f32; columns];
                for offset in [0.125, 0.375, 0.625, 0.875] {
                    let scanline = scalar_from_i32(y) + offset;
                    for (x0, x1) in spans_at_scanline(&edges, scanline, fill_type) {
                        let x0 = x0.max(0.0);
                        let x1 = x1.min(scalar_from_i32(size));
                        if x0 >= x1 {
                            continue;
                        }
                        for x in floor_to_i32(x0).max(0)..ceil_to_i32(x1).min(size) {
                            let l = scalar_from_i32(x).max(x0);
                            let r = scalar_from_i32(x + 1).min(x1);
                            let cell = &mut coverage[usize::try_from(x).unwrap()];
                            *cell = (r - l).max(0.0).mul_add(0.25, *cell);
                        }
                    }
                }
                for (byte, cov) in row.iter_mut().zip(coverage) {
                    let cov = cov.min(1.0);
                    let cov = if inverse { 1.0 - cov } else { cov };
                    if cov > 0.0 {
                        *byte = f32_to_u8_sat(cov * 255.0);
                    }
                }
            } else {
                let scanline = scalar_from_i32(y) + 0.5;
                let mut spans: Vec<(i32, i32)> = spans_at_scanline(&edges, scanline, fill_type)
                    .iter()
                    .map(|&(a, b)| (round_to_i32(a), round_to_i32(b)))
                    .filter(|&(a, b)| a < b)
                    .collect();
                if inverse {
                    let mut comp = Vec::new();
                    let mut cursor = 0;
                    for &(a, b) in &spans {
                        let a = a.clamp(0, size);
                        let b = b.clamp(0, size);
                        if a > cursor {
                            comp.push((cursor, a));
                        }
                        cursor = cursor.max(b);
                    }
                    if cursor < size {
                        comp.push((cursor, size));
                    }
                    spans = comp;
                }
                for (a, b) in spans {
                    for x in a.max(0)..b.min(size) {
                        row[usize::try_from(x).unwrap()] = 255;
                    }
                }
            }
        }
        out
    }

    /// Alpha of every pixel after filling `path` in opaque black.
    fn rendered_fill(path: &Path, matrix: &Matrix, size: i32, anti_alias: bool) -> Vec<u8> {
        let mut buffer = PixelBuffer::new(size, size);
        let mut raster = Rasterizer::new(&mut buffer);
        raster.set_matrix(matrix);
        let mut paint = Paint::new();
        paint.set_color32(Color::from_argb(255, 0, 0, 0));
        paint.set_anti_alias(anti_alias);
        raster.draw_path(path, &paint);
        buffer
            .pixels
            .as_chunks::<4>()
            .0
            .iter()
            .map(|px| px[3])
            .collect()
    }

    #[test]
    fn test_fill_matches_the_reference_algorithm() {
        let mut rng = XorShift(0x0BAD_5EED_1234_5678);
        let matrices = [
            Matrix::IDENTITY,
            Matrix::translate(13.25, -7.5).concat(&Matrix::scale(1.7, 0.6)),
            Matrix::translate(50.0, 50.0)
                .concat(&Matrix::rotate(0.7))
                .concat(&Matrix::translate(-50.0, -50.0)),
            Matrix::scale(40.0, 40.0),
        ];
        for round in 0..400 {
            let path = rng.path();
            let matrix = &matrices[round % matrices.len()];
            for anti_alias in [false, true] {
                let expected = reference_fill(&path, matrix, 100, anti_alias);
                let actual = rendered_fill(&path, matrix, 100, anti_alias);
                if let Some(at) = (0..expected.len()).find(|&i| expected[i] != actual[i]) {
                    panic!(
                        "round {round} aa={anti_alias}: pixel ({}, {}) is {} but the reference \
                         gives {}; path {:?} {:?} {:?}",
                        at % 100,
                        at / 100,
                        actual[at],
                        expected[at],
                        path.fill_type(),
                        path.verbs(),
                        path.points()
                    );
                }
            }
        }
    }

    /// The AA clip mask and the non-AA clip region of a path are unchanged by
    /// culling as well.
    #[test]
    fn test_path_clips_match_the_reference_algorithm() {
        let mut rng = XorShift(0x5EED_CAFE_F00D_0001);
        let bounds = IRect::new(0, 0, 100, 100);
        for round in 0..200 {
            let path = rng.path();
            let mut mask = vec![0u8; 100 * 100];
            rasterize_path_coverage(&path, &bounds, &mut mask);
            let expected = reference_fill(&path, &Matrix::IDENTITY, 100, true);
            assert_eq!(mask, expected, "round {round}: AA mask");

            // The region scan is the non-AA fill's scan: a path clip covers
            // exactly the pixels a fill of the path does.
            let region = path_to_region(&path, &bounds).unwrap();
            let bw = reference_fill(&path, &Matrix::IDENTITY, 100, false);
            for y in 0..100_i32 {
                for x in 0..100_i32 {
                    let index = usize::try_from(y * 100 + x).unwrap();
                    assert_eq!(
                        region.contains(x, y),
                        bw[index] != 0,
                        "round {round}: pixel ({x}, {y})"
                    );
                }
            }
        }
    }

    /// 5000 cubics a million units across, of which a corner is on a 100x100
    /// surface: the fill takes time and memory for what is visible, not for
    /// flattening every curve to the depth limit (which took 21 s and 300 MB).
    #[test]
    fn test_fill_cost_does_not_scale_with_coordinates() {
        let mut b = PathBuilder::new();
        b.move_to(0.0, 0.0);
        for i in 0..5000u16 {
            let f = Scalar::from(i);
            b.cubic_to(1.0e6 + f, 0.0, 1.0e6, 1.0e6 + f, 0.0, 1.0e6);
            b.line_to(0.0, 0.0);
        }
        let path = b.build();
        let visible = Rect::new(0.0, 0.0, 100.0, 100.0);
        let edges = collect_edges(&path, &Matrix::IDENTITY, &visible);
        assert!(edges.len() < 200_000, "{} edges", edges.len());

        for anti_alias in [false, true] {
            let start = std::time::Instant::now();
            let alpha = rendered_fill(&path, &Matrix::IDENTITY, 100, anti_alias);
            let elapsed = start.elapsed();
            assert!(
                elapsed < crate::time_bound(3),
                "aa={anti_alias}: {elapsed:?}"
            );
            // Every curve bulges right of the surface's diagonal: (60, 40)
            // is inside all of them, (40, 60) as well (the wedge spans the
            // whole first quadrant near the origin).
            assert_eq!(alpha[40 * 100 + 60], 255);
        }

        // 1000 small cubics magnified ten million times.
        let mut b = PathBuilder::new();
        for i in 0..1000u16 {
            let x = Scalar::from(i % 25) * 0.01;
            let y = Scalar::from(i / 25) * 0.01;
            b.move_to(x, y)
                .cubic_to(
                    x + 0.01,
                    y - 0.004,
                    x + 0.012,
                    y + 0.01,
                    x + 0.004,
                    y + 0.008,
                )
                .cubic_to(x - 0.004, y + 0.012, x - 0.006, y + 0.002, x, y)
                .close();
        }
        let path = b.build();
        let matrix = Matrix::scale(1.0e7, 1.0e7).concat(&Matrix::translate(-0.1, -0.1));
        for anti_alias in [false, true] {
            let start = std::time::Instant::now();
            let _ = rendered_fill(&path, &matrix, 200, anti_alias);
            let elapsed = start.elapsed();
            assert!(
                elapsed < crate::time_bound(3),
                "magnified, aa={anti_alias}: {elapsed:?}"
            );
        }
    }

    #[test]
    fn test_pixel_buffer_with_inconsistent_fields_does_not_panic() {
        // The fields are public: a buffer claiming more pixels than it has
        // must read as "no pixel" and ignore writes.
        let mut buffer = PixelBuffer {
            width: 10,
            height: 10,
            pixels: vec![0u8; 40],
            stride: 40,
        };
        assert_eq!(buffer.get_pixel(3, 0), Some(Color::from_argb(0, 0, 0, 0)));
        assert_eq!(buffer.get_pixel(3, 5), None);
        buffer.set_pixel(3, 5, Color::from_argb(255, 1, 2, 3));
        buffer.blend_pixel(9, 9, Color::from_argb(128, 1, 2, 3), BlendMode::SrcOver);
        buffer.blend_pixel_coverage(9, 9, Color::from_argb(255, 1, 2, 3), 100, BlendMode::Src);
        buffer.stride = usize::MAX;
        assert_eq!(buffer.get_pixel(1, 1), None);
        buffer.set_pixel(1, 1, Color::from_argb(255, 1, 2, 3));
        assert!(buffer.pixels.iter().all(|&b| b == 0));
    }

    // ---------------------------------------------------------------------
    // Strokes against a brute-force distance reference
    // ---------------------------------------------------------------------

    /// Distance from `p` to the segment `a -> b`, and whether `p` projects
    /// onto the segment itself, at least a pixel away from both its ends
    /// (so that a butt end cannot cut through the pixel).
    fn segment_distance(p: Point, a: Point, b: Point) -> (Scalar, bool) {
        let (dx, dy) = (b.x - a.x, b.y - a.y);
        let len_sq = dx.mul_add(dx, dy * dy);
        if len_sq <= 0.0 {
            return (p.distance(&a), false);
        }
        let t = (p.x - a.x).mul_add(dx, (p.y - a.y) * dy) / len_sq;
        let clamped = t.clamp(0.0, 1.0);
        let len = len_sq.sqrt();
        (
            p.distance(&Point::new(
                clamped.mul_add(dx, a.x),
                clamped.mul_add(dy, a.y),
            )),
            t * len >= 1.0 && (1.0 - t) * len >= 1.0,
        )
    }

    /// Stroke random open and closed polylines (concave and self-crossing
    /// ones included) at widths from thinner than a pixel to several times
    /// the shape, and compare every pixel with the distance to the path.
    ///
    /// Round joins and caps: the stroke is exactly the points within half
    /// the width (checked outside a 1-pixel band around the boundary).
    /// Other joins and caps: every point within half the width of a segment
    /// and beside it is covered, and nothing farther than the longest miter
    /// or square corner is.
    #[test]
    fn test_strokes_match_the_distance_to_the_path() {
        const SIZE: i32 = 160;
        let caps = [
            skia_rs_paint::StrokeCap::Round,
            skia_rs_paint::StrokeCap::Butt,
            skia_rs_paint::StrokeCap::Square,
        ];
        let joins = [
            skia_rs_paint::StrokeJoin::Round,
            skia_rs_paint::StrokeJoin::Miter,
            skia_rs_paint::StrokeJoin::Bevel,
        ];
        let mut rng = XorShift(0xD15C_0FFE_E000_0001);
        for round in 0..150usize {
            let closed = round % 2 == 0;
            let count = 2 + round % 5;
            let pts: Vec<Point> = (0..count)
                .map(|_| {
                    Point::new(
                        Scalar::from(u8::try_from(rng.below(60)).unwrap()) + 50.25,
                        Scalar::from(u8::try_from(rng.below(60)).unwrap()) + 50.75,
                    )
                })
                .collect();
            let half_width = [0.25, 1.5, 5.0, 20.0, 75.0][round % 5];
            let (cap, join) = if round % 3 == 0 {
                (caps[0], joins[0])
            } else {
                (caps[(round / 3) % 3], joins[(round / 7) % 3])
            };
            let exact =
                cap == skia_rs_paint::StrokeCap::Round && join == skia_rs_paint::StrokeJoin::Round;

            let mut b = PathBuilder::new();
            b.add_polygon(&pts, closed);
            let path = b.build();
            let mut paint = Paint::new();
            paint.set_color32(Color::from_argb(255, 0, 0, 0));
            paint.set_style(Style::Stroke);
            paint.set_stroke_width(half_width * 2.0);
            paint.set_stroke_cap(cap);
            paint.set_stroke_join(join);
            paint.set_anti_alias(round % 4 == 1);

            let mut buffer = PixelBuffer::new(SIZE, SIZE);
            Rasterizer::new(&mut buffer).draw_path(&path, &paint);

            let segments = if closed { count } else { count - 1 };
            // Farthest a miter tip or a square cap corner reaches.
            let reach = half_width * paint.stroke_miter().max(std::f32::consts::SQRT_2);
            for y in 0..SIZE {
                for x in 0..SIZE {
                    let p = Point::new(
                        skia_rs_core::cast::scalar_from_i32(x) + 0.5,
                        skia_rs_core::cast::scalar_from_i32(y) + 0.5,
                    );
                    let mut distance = Scalar::INFINITY;
                    let mut beside = Scalar::INFINITY;
                    for i in 0..segments {
                        let (d, on) = segment_distance(p, pts[i], pts[(i + 1) % count]);
                        distance = distance.min(d);
                        if on {
                            beside = beside.min(d);
                        }
                    }
                    let alpha = buffer.get_pixel(x, y).unwrap().alpha();
                    let what = format!(
                        "round {round} ({cap:?}/{join:?}, half width {half_width}, closed \
                         {closed}) at ({x}, {y}): alpha {alpha}, distance {distance}; {pts:?}"
                    );
                    if exact {
                        if distance < half_width - 1.0 {
                            assert_eq!(alpha, 255, "{what}");
                        } else if distance > half_width + 1.0 {
                            assert_eq!(alpha, 0, "{what}");
                        }
                    } else {
                        if beside < half_width - 1.0 {
                            assert_eq!(alpha, 255, "{what}");
                        }
                        if distance > reach + 1.0 {
                            assert_eq!(alpha, 0, "{what}");
                        }
                    }
                }
            }
        }
    }

    /// Closed shapes stroked wider than themselves are solid: the stroke of
    /// a small rect or circle has no hole in the middle.
    #[test]
    fn test_wide_stroke_of_small_closed_shapes_is_solid() {
        for anti_alias in [false, true] {
            for style in [Style::Stroke, Style::StrokeAndFill] {
                let mut paint = Paint::new();
                paint.set_color32(Color::from_argb(255, 255, 0, 0));
                paint.set_style(style);
                paint.set_stroke_width(20.0);
                paint.set_anti_alias(anti_alias);
                let what = format!("aa={anti_alias} {style:?}");

                let mut buffer = PixelBuffer::new(100, 100);
                Rasterizer::new(&mut buffer).draw_rect(&Rect::new(48.0, 48.0, 52.0, 52.0), &paint);
                for (x, y) in [(50, 50), (44, 50), (40, 50), (50, 60), (39, 39), (60, 60)] {
                    assert_eq!(buffer.get_pixel(x, y).unwrap().alpha(), 255, "rect {what}");
                }
                for (x, y) in [(30, 50), (50, 64), (36, 36)] {
                    assert_eq!(buffer.get_pixel(x, y).unwrap().alpha(), 0, "rect {what}");
                }

                let mut buffer = PixelBuffer::new(100, 100);
                Rasterizer::new(&mut buffer).draw_circle(Point::new(50.0, 50.0), 5.0, &paint);
                for (x, y) in [(50, 50), (42, 50), (38, 50), (50, 63), (59, 59)] {
                    assert_eq!(
                        buffer.get_pixel(x, y).unwrap().alpha(),
                        255,
                        "circle {what}"
                    );
                }
                for (x, y) in [(33, 50), (50, 67), (38, 38)] {
                    assert_eq!(buffer.get_pixel(x, y).unwrap().alpha(), 0, "circle {what}");
                }

                // An oval and a concave polygon (an arrow head).
                let mut buffer = PixelBuffer::new(100, 100);
                Rasterizer::new(&mut buffer).draw_oval(&Rect::new(44.0, 48.0, 56.0, 52.0), &paint);
                assert_eq!(
                    buffer.get_pixel(50, 50).unwrap().alpha(),
                    255,
                    "oval {what}"
                );
                assert_eq!(
                    buffer.get_pixel(36, 50).unwrap().alpha(),
                    255,
                    "oval {what}"
                );

                let mut b = PathBuilder::new();
                b.add_polygon(
                    &[
                        Point::new(46.0, 46.0),
                        Point::new(54.0, 50.0),
                        Point::new(46.0, 54.0),
                        Point::new(49.0, 50.0),
                    ],
                    true,
                );
                let mut buffer = PixelBuffer::new(100, 100);
                Rasterizer::new(&mut buffer).draw_path(&b.build(), &paint);
                for (x, y) in [(50, 50), (47, 50), (44, 50), (56, 50)] {
                    assert_eq!(buffer.get_pixel(x, y).unwrap().alpha(), 255, "arrow {what}");
                }
            }
        }
    }

    /// A translucent stroke blends each pixel once, although the outline is
    /// built from overlapping pieces.
    #[test]
    fn test_translucent_stroke_blends_once() {
        let mut paint = Paint::new();
        paint.set_color32(Color::from_argb(128, 255, 0, 0));
        paint.set_style(Style::Stroke);
        paint.set_stroke_width(12.0);
        paint.set_stroke_join(skia_rs_paint::StrokeJoin::Round);
        paint.set_anti_alias(false);
        let mut b = PathBuilder::new();
        b.move_to(20.0, 20.0)
            .line_to(60.0, 20.0)
            .line_to(30.0, 30.0)
            .line_to(70.0, 60.0);
        let mut buffer = PixelBuffer::new(100, 100);
        Rasterizer::new(&mut buffer).draw_path(&b.build(), &paint);
        let mut covered = 0;
        for alpha in buffer.pixels.as_chunks::<4>().0.iter().map(|px| px[3]) {
            assert!(alpha == 0 || alpha == 128, "alpha {alpha}");
            covered += usize::from(alpha != 0);
        }
        assert!(covered > 500);
    }

    /// Pixel (0, 0) after filling a 2x2 rect over white with `paint`.
    fn fill_over_white(paint: &Paint) -> [u8; 4] {
        let mut buffer = PixelBuffer::new(2, 2);
        buffer.clear(Color::WHITE);
        Rasterizer::new(&mut buffer).draw_rect(&Rect::from_xywh(0.0, 0.0, 2.0, 2.0), paint);
        let p = buffer.get_pixel(0, 0).unwrap();
        [p.red(), p.green(), p.blue(), p.alpha()]
    }

    fn alpha_only_image_shader(
        color_type: skia_rs_core::ColorType,
        texel: Vec<u8>,
    ) -> std::sync::Arc<skia_rs_paint::shader::ImageShader> {
        use skia_rs_paint::shader::{ImageShader, SamplingOptions, TileMode};
        let info =
            skia_rs_core::pixel::ImageInfo::new(1, 1, color_type, skia_rs_core::AlphaType::Premul)
                .unwrap();
        std::sync::Arc::new(ImageShader::with_pixels(
            std::sync::Arc::new(texel),
            info,
            TileMode::Repeat,
            TileMode::Repeat,
            SamplingOptions::default(),
        ))
    }

    fn assert_near(actual: [u8; 4], expected: [u8; 4], what: &str) {
        let close = actual
            .iter()
            .zip(expected)
            .all(|(&a, e)| a.abs_diff(e) <= 1);
        assert!(close, "{what}: got {actual:?}, want {expected:?}");
    }

    #[test]
    fn alpha_only_image_shader_takes_the_paint_color() {
        use skia_rs_core::ColorType;
        // SkImageShader sets the RGB of an alpha-only image from the paint
        // color; the image alpha and the paint alpha scale it.
        let opaque = [
            ("Alpha8", ColorType::Alpha8, vec![255]),
            ("A16Unorm", ColorType::A16Unorm, vec![0xFF, 0xFF]),
            ("A16Float", ColorType::A16Float, vec![0x00, 0x3C]),
        ];
        for (name, color_type, texel) in opaque {
            let mut paint = Paint::new();
            paint.set_color32(Color::from_argb(255, 255, 0, 0));
            paint.set_shader(Some(alpha_only_image_shader(color_type, texel)));
            assert_eq!(fill_over_white(&paint), [255, 0, 0, 255], "{name}");
            paint.set_alpha(128.0 / 255.0);
            assert_near(
                fill_over_white(&paint),
                [255, 127, 127, 255],
                &format!("{name}, paint alpha 128"),
            );
        }
        let mut paint = Paint::new();
        paint.set_color32(Color::from_argb(255, 0, 0, 255));
        paint.set_shader(Some(alpha_only_image_shader(ColorType::Alpha8, vec![128])));
        assert_near(fill_over_white(&paint), [127, 127, 255, 255], "a=128");
    }

    #[test]
    fn alpha_only_image_shader_under_a_local_matrix_takes_the_paint_color() {
        use skia_rs_paint::Shader as _;
        let inner = alpha_only_image_shader(skia_rs_core::ColorType::Alpha8, vec![255]);
        let shader = std::sync::Arc::new(skia_rs_paint::shader::LocalMatrixShader::new(
            inner,
            Matrix::scale(2.0, 2.0),
        ));
        assert!(shader.local_matrix().is_some());
        let mut paint = Paint::new();
        paint.set_color32(Color::from_argb(255, 0, 255, 0));
        paint.set_shader(Some(shader));
        assert_eq!(fill_over_white(&paint), [0, 255, 0, 255]);
    }

    /// `ColorShader` over an opaque color.
    fn color_shader(r: f32, g: f32, b: f32) -> std::sync::Arc<dyn skia_rs_paint::Shader> {
        std::sync::Arc::new(skia_rs_paint::shader::ColorShader::new(Color4f::new(
            r, g, b, 1.0,
        )))
    }

    #[test]
    fn alpha_only_image_shader_nested_in_a_blend_takes_the_paint_color() {
        // SkBlendShader hands its children the same SkStageRec, whose paint
        // color SkImageShader uses for an alpha-only image.
        use skia_rs_paint::shader::{BlendShader, ComposeShader, LocalMatrixShader};
        let a8 = || -> std::sync::Arc<dyn skia_rs_paint::Shader> {
            alpha_only_image_shader(skia_rs_core::ColorType::Alpha8, vec![255])
        };
        let blend = || -> std::sync::Arc<dyn skia_rs_paint::Shader> {
            // SrcIn: the image (src) inside the white (dst): the image's
            // color, which is the paint's.
            std::sync::Arc::new(BlendShader::new(
                BlendMode::SrcIn,
                color_shader(1.0, 1.0, 1.0),
                a8(),
            ))
        };
        let shaders: [(&str, std::sync::Arc<dyn skia_rs_paint::Shader>); 3] = [
            ("blend", blend()),
            (
                "local matrix over blend",
                std::sync::Arc::new(LocalMatrixShader::new(blend(), Matrix::scale(2.0, 2.0))),
            ),
            (
                "compose",
                std::sync::Arc::new(ComposeShader::new(a8(), a8(), BlendMode::SrcOver)),
            ),
        ];
        for (name, shader) in shaders {
            let mut paint = Paint::new();
            paint.set_color32(Color::from_argb(255, 255, 0, 0));
            paint.set_shader(Some(shader));
            assert_eq!(fill_over_white(&paint), [255, 0, 0, 255], "{name}");
            // The paint alpha applies once.
            paint.set_alpha(128.0 / 255.0);
            assert_near(
                fill_over_white(&paint),
                [255, 127, 127, 255],
                &format!("{name}, paint alpha 128"),
            );
        }
    }

    #[test]
    fn alpha_only_image_shader_as_a_runtime_effect_child_takes_the_paint_color() {
        use skia_rs_paint::{RuntimeEffect, UniformData};
        let effect = std::sync::Arc::new(
            RuntimeEffect::make_for_shader(
                "uniform shader child; half4 main(float2 p) { return child.eval(p); }",
            )
            .unwrap(),
        );
        let child: std::sync::Arc<dyn skia_rs_paint::Shader> =
            alpha_only_image_shader(skia_rs_core::ColorType::Alpha8, vec![255]);
        let shader = effect
            .make_shader(&UniformData::from_effect(&effect), &[child])
            .unwrap();
        let mut paint = Paint::new();
        paint.set_color32(Color::from_argb(255, 0, 0, 255));
        paint.set_shader(Some(std::sync::Arc::new(shader)));
        assert_eq!(fill_over_white(&paint), [0, 0, 255, 255]);
    }

    #[test]
    fn paint_color_does_not_outlive_the_draw() {
        // The paint color is only in context while the draw samples: an
        // alpha-only image shader sampled afterwards is black with alpha.
        use skia_rs_paint::Shader as _;
        let shader = alpha_only_image_shader(skia_rs_core::ColorType::Alpha8, vec![255]);
        let mut paint = Paint::new();
        paint.set_color32(Color::from_argb(255, 255, 0, 0));
        paint.set_shader(Some(shader.clone()));
        assert_eq!(fill_over_white(&paint), [255, 0, 0, 255]);
        let c = shader.sample(0.5, 0.5);
        assert_eq!([c.r, c.g, c.b, c.a], [0.0, 0.0, 0.0, 1.0]);
        // A later draw with another paint color uses its own.
        paint.set_color32(Color::from_argb(255, 0, 255, 0));
        assert_eq!(fill_over_white(&paint), [0, 255, 0, 255]);
    }
}
