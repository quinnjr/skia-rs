//! Advanced clipping operations for the rasterizer.
//!
//! This module provides:
//! - **Anti-aliased clipping** using coverage masks
//! - **Region-based clipping** for complex clip shapes
//! - **Clip stack** for save/restore semantics
//!
//! ## Anti-Aliased Clipping
//!
//! Anti-aliased clips use a coverage mask to store per-pixel alpha values,
//! allowing smooth clip edges without jagged artifacts. The coverage is
//! computed by rasterizing the clip path with sub-pixel precision.
//!
//! ## Region-Based Clipping
//!
//! Region clips use `skia_rs_core::Region` to represent complex clip areas
//! composed of multiple rectangles. This is efficient for non-anti-aliased
//! clips with complex shapes.

use skia_rs_core::{IRect, Point, Rect, Region, RegionOp};
use skia_rs_path::Path;
use std::sync::Arc;

/// A coverage mask for anti-aliased clipping.
///
/// Stores per-pixel coverage values (0-255) where 0 is fully clipped
/// and 255 is fully visible. Intermediate values provide smooth edges.
#[derive(Debug, Clone)]
pub struct ClipMask {
    /// Width in pixels.
    width: i32,
    /// Height in pixels.
    height: i32,
    /// Coverage data (one byte per pixel).
    ///
    /// Shared: cloning a mask (every [`ClipStack::save`] clones the current
    /// clip) only bumps a reference count, and the bytes are copied the
    /// first time one of the copies is modified.
    coverage: Arc<Vec<u8>>,
    /// Bounds of the mask in device coordinates.
    bounds: IRect,
}

impl ClipMask {
    /// Create a new clip mask filled with the given coverage value.
    ///
    /// Non-positive dimensions give an empty mask. If `width * height`
    /// overflows `usize` or the allocation fails, the result is an empty
    /// `0 x 0` mask (which clips everything) instead of a panic.
    #[must_use]
    pub fn new(width: i32, height: i32, initial_coverage: u8) -> Self {
        let width = width.max(0);
        let height = height.max(0);
        let coverage = usize::try_from(width)
            .ok()
            .zip(usize::try_from(height).ok())
            .and_then(|(w, h)| w.checked_mul(h))
            .and_then(|len| {
                let mut data = Vec::new();
                data.try_reserve_exact(len).ok()?;
                data.resize(len, initial_coverage);
                Some(data)
            });
        coverage.map_or_else(
            || Self {
                width: 0,
                height: 0,
                coverage: Arc::new(Vec::new()),
                bounds: IRect::new(0, 0, 0, 0),
            },
            |coverage| Self {
                width,
                height,
                coverage: Arc::new(coverage),
                bounds: IRect::new(0, 0, width, height),
            },
        )
    }

    /// Create a zero-coverage mask spanning `device_bounds`, or an empty
    /// mask anchored at its top-left corner when the bounds are empty or the
    /// mask cannot be allocated.
    fn zeroed_over(device_bounds: &IRect) -> Self {
        let empty = || {
            let mut mask = Self::new(0, 0, 0);
            mask.bounds = IRect::new(
                device_bounds.left,
                device_bounds.top,
                device_bounds.left,
                device_bounds.top,
            );
            mask
        };
        if device_bounds.is_empty() {
            return empty();
        }
        let (width, height) = (device_bounds.width(), device_bounds.height());
        let mut mask = Self::new(width, height, 0);
        if mask.width != width || mask.height != height {
            return empty();
        }
        mask.bounds = *device_bounds;
        mask
    }

    /// Row-major index of local pixel (x, y), or `None` when out of range.
    #[inline]
    fn index(&self, x: i32, y: i32) -> Option<usize> {
        if x < 0 || x >= self.width || y < 0 || y >= self.height {
            return None;
        }
        let x = usize::try_from(x).ok()?;
        let y = usize::try_from(y).ok()?;
        let width = usize::try_from(self.width).ok()?;
        // y * width + x < width * height, which was allocated, so this
        // cannot overflow.
        Some(y * width + x)
    }

    /// Create a clip mask from a rectangle with anti-aliased edges.
    #[must_use]
    pub fn from_rect_aa(rect: &Rect, device_bounds: &IRect) -> Self {
        use skia_rs_core::cast::scalar_from_i32;

        let mut mask = Self::zeroed_over(device_bounds);

        // Rasterize the rectangle with sub-pixel coverage
        for y in 0..mask.height {
            for x in 0..mask.width {
                let px = scalar_from_i32(x + mask.bounds.left);
                let py = scalar_from_i32(y + mask.bounds.top);

                // Calculate coverage for this pixel
                let coverage =
                    compute_rect_coverage(px, py, rect.left, rect.top, rect.right, rect.bottom);
                mask.set_coverage(x, y, coverage);
            }
        }

        mask
    }

    /// Create a clip mask from a path with anti-aliased edges.
    ///
    /// The path is scan-converted with the same supersampled coverage as an
    /// anti-aliased fill, so the cost is proportional to the mask size (not
    /// to a per-sample point-in-path query).
    #[must_use]
    pub fn from_path_aa(path: &Path, device_bounds: &IRect) -> Self {
        let mut mask = Self::zeroed_over(device_bounds);
        let bounds = mask.bounds;
        crate::raster::rasterize_path_coverage(
            path,
            &bounds,
            Arc::make_mut(&mut mask.coverage).as_mut_slice(),
        );
        mask
    }

    /// Get the coverage value at (x, y) in local coordinates.
    #[inline]
    #[must_use]
    pub fn get_coverage(&self, x: i32, y: i32) -> u8 {
        self.index(x, y)
            .and_then(|i| self.coverage.get(i).copied())
            .unwrap_or(0)
    }

    /// Get the coverage value at device coordinates.
    #[inline]
    #[must_use]
    pub fn get_coverage_device(&self, x: i32, y: i32) -> u8 {
        // Subtract in i64: the device coordinate may be saturated.
        let lx = i32::try_from(i64::from(x) - i64::from(self.bounds.left));
        let ly = i32::try_from(i64::from(y) - i64::from(self.bounds.top));
        match (lx, ly) {
            (Ok(lx), Ok(ly)) => self.get_coverage(lx, ly),
            _ => 0,
        }
    }

    /// Set the coverage value at (x, y).
    #[inline]
    pub fn set_coverage(&mut self, x: i32, y: i32, coverage: u8) {
        let Some(index) = self.index(x, y) else {
            return;
        };
        // Leave a shared buffer alone when the value would not change.
        if self
            .coverage
            .get(index)
            .is_some_and(|&cell| cell != coverage)
            && let Some(cell) = Arc::make_mut(&mut self.coverage).get_mut(index)
        {
            *cell = coverage;
        }
    }

    /// Returns the bounds of this mask.
    #[inline]
    #[must_use]
    pub const fn bounds(&self) -> IRect {
        self.bounds
    }

    /// Returns the width of this mask.
    #[inline]
    #[must_use]
    pub const fn width(&self) -> i32 {
        self.width
    }

    /// Returns the height of this mask.
    #[inline]
    #[must_use]
    pub const fn height(&self) -> i32 {
        self.height
    }

    /// Intersect this mask with another mask.
    pub fn intersect(&mut self, other: &Self) {
        // Find intersection bounds
        let Some(intersection) = self.bounds.intersect(&other.bounds) else {
            // No intersection - clear the mask
            Arc::make_mut(&mut self.coverage).fill(0);
            return;
        };

        // For pixels in the intersection, multiply coverage
        for y in intersection.top..intersection.bottom {
            for x in intersection.left..intersection.right {
                let self_cov = u32::from(self.get_coverage_device(x, y));
                let other_cov = u32::from(other.get_coverage_device(x, y));
                let combined = u8::try_from((self_cov * other_cov) / 255).unwrap_or(255);

                let lx = x - self.bounds.left;
                let ly = y - self.bounds.top;
                self.set_coverage(lx, ly, combined);
            }
        }

        // Clear pixels outside the intersection
        for y in 0..self.height {
            for x in 0..self.width {
                let dx = x + self.bounds.left;
                let dy = y + self.bounds.top;
                if dx < intersection.left
                    || dx >= intersection.right
                    || dy < intersection.top
                    || dy >= intersection.bottom
                {
                    self.set_coverage(x, y, 0);
                }
            }
        }
    }

    /// The intersection of this mask with `other`, as a new mask over just
    /// the overlap of their bounds (instead of a copy of this one, which a
    /// saved clip state may still share).
    #[must_use]
    pub fn intersected(&self, other: &Self) -> Self {
        let overlap = self.bounds.intersect(&other.bounds).unwrap_or_else(|| {
            IRect::new(
                self.bounds.left,
                self.bounds.top,
                self.bounds.left,
                self.bounds.top,
            )
        });
        let mut out = Self::zeroed_over(&overlap);
        let bounds = out.bounds;
        for y in 0..out.height {
            for x in 0..out.width {
                let (dx, dy) = (x + bounds.left, y + bounds.top);
                let a = u32::from(self.get_coverage_device(dx, dy));
                let b = u32::from(other.get_coverage_device(dx, dy));
                out.set_coverage(x, y, u8::try_from((a * b) / 255).unwrap_or(255));
            }
        }
        out
    }

    /// Apply a rectangular clip to this mask.
    pub fn clip_rect(&mut self, rect: &IRect) {
        for y in 0..self.height {
            for x in 0..self.width {
                let dx = x + self.bounds.left;
                let dy = y + self.bounds.top;
                if !rect.contains(dx, dy) {
                    self.set_coverage(x, y, 0);
                }
            }
        }
    }
}

/// Compute rectangle coverage for a pixel.
#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "x_coverage/y_coverage are clamped to [0,1], so coverage*255 is provably in [0,255]; truncation (not rounding) is the intended AA coverage semantics"
)]
fn compute_rect_coverage(px: f32, py: f32, left: f32, top: f32, right: f32, bottom: f32) -> u8 {
    // Calculate how much of the pixel is inside the rectangle
    let x_coverage = (right.min(px + 1.0) - left.max(px)).clamp(0.0, 1.0);
    let y_coverage = (bottom.min(py + 1.0) - top.max(py)).clamp(0.0, 1.0);
    let coverage = x_coverage * y_coverage;
    (coverage * 255.0) as u8
}

/// Clamp `rect` to `bounds` edge by edge (the result may be inverted, i.e.
/// empty, when they do not overlap).
///
/// A rounded clip rect can span more than `i32::MAX` (e.g. a "clip to
/// everything" rect saturating at both ends), which [`IRect::is_empty`] and
/// the region operations treat as *empty*. Clamping it to the bounds of the
/// clip it is combined with first keeps the operation's result and makes
/// the span representable.
fn clamp_irect(rect: IRect, bounds: &IRect) -> IRect {
    IRect::new(
        rect.left.max(bounds.left),
        rect.top.max(bounds.top),
        rect.right.min(bounds.right),
        rect.bottom.min(bounds.bottom),
    )
}

/// Width and height of `rect` in `i64` (never wrapping; non-positive when
/// the rect is inverted or degenerate).
pub(crate) fn irect_span(rect: &IRect) -> (i64, i64) {
    (
        i64::from(rect.right) - i64::from(rect.left),
        i64::from(rect.bottom) - i64::from(rect.top),
    )
}

/// The exact region covering `rect`, also when its span exceeds `i32::MAX`.
///
/// [`IRect::is_empty`] (like `SkIRect::isEmpty`) reports such a rect as
/// empty, so `Region::from_rect` / `Region::op_rect` would silently turn a
/// "clip to everything" rect into an *empty* region. Over-wide rects are
/// tiled into pieces whose spans fit in an `i32` instead.
fn irect_region(rect: IRect) -> Region {
    let (width, height) = irect_span(&rect);
    if width <= 0 || height <= 0 {
        return Region::new();
    }
    let max = i64::from(i32::MAX);
    if width <= max && height <= max {
        return Region::from_rect(rect);
    }
    // At most three pieces per axis (the full i32 range spans 2^32 - 1).
    let pieces = |lo: i32, hi: i32| {
        let mut out = Vec::with_capacity(3);
        let mut start = lo;
        while start < hi {
            let end = i32::try_from((i64::from(start) + max).min(i64::from(hi))).unwrap_or(hi);
            out.push((start, end));
            start = end;
        }
        out
    };
    let columns = pieces(rect.left, rect.right);
    let mut rects = Vec::with_capacity(9);
    for (top, bottom) in pieces(rect.top, rect.bottom) {
        for &(left, right) in &columns {
            rects.push(IRect::new(left, top, right, bottom));
        }
    }
    Region::from_rects(&rects)
}

/// Represents a clip state that can be either rectangular, regional, or masked.
#[derive(Debug, Clone)]
pub enum ClipState {
    /// Simple rectangular clip (fast path).
    Rect(Rect),
    /// Region-based clip (multiple rectangles).
    Region(Region),
    /// Anti-aliased clip with coverage mask.
    Mask(ClipMask),
    /// Combined region and mask clip.
    RegionAndMask(Region, ClipMask),
}

impl ClipState {
    /// Create a clip state from a rectangle.
    #[must_use]
    pub const fn from_rect(rect: Rect) -> Self {
        Self::Rect(rect)
    }

    /// Create a clip state from a region.
    #[must_use]
    pub const fn from_region(region: Region) -> Self {
        Self::Region(region)
    }

    /// Create an anti-aliased clip state from a rectangle.
    #[must_use]
    pub fn from_rect_aa(rect: &Rect, device_bounds: &IRect) -> Self {
        Self::Mask(ClipMask::from_rect_aa(rect, device_bounds))
    }

    /// Create an anti-aliased clip state from a path.
    #[must_use]
    pub fn from_path_aa(path: &Path, device_bounds: &IRect) -> Self {
        Self::Mask(ClipMask::from_path_aa(path, device_bounds))
    }

    /// Get the bounding rectangle of this clip.
    #[must_use]
    pub const fn bounds(&self) -> Rect {
        use skia_rs_core::cast::scalar_from_i32;

        match self {
            Self::Rect(r) => *r,
            Self::Region(r) | Self::RegionAndMask(r, _) => {
                let b = r.bounds();
                Rect::new(
                    scalar_from_i32(b.left),
                    scalar_from_i32(b.top),
                    scalar_from_i32(b.right),
                    scalar_from_i32(b.bottom),
                )
            }
            Self::Mask(m) => {
                let b = m.bounds();
                Rect::new(
                    scalar_from_i32(b.left),
                    scalar_from_i32(b.top),
                    scalar_from_i32(b.right),
                    scalar_from_i32(b.bottom),
                )
            }
        }
    }

    /// Check if a point is inside the clip.
    ///
    /// Containment tests sample the **pixel center** (x + 0.5, y + 0.5),
    /// matching Skia's non-AA coverage rule.
    #[must_use]
    pub fn contains(&self, x: i32, y: i32) -> bool {
        use skia_rs_core::cast::scalar_from_i32;

        match self {
            Self::Rect(r) => r.contains(Point::new(
                scalar_from_i32(x) + 0.5,
                scalar_from_i32(y) + 0.5,
            )),
            Self::Region(r) => r.contains(x, y),
            Self::Mask(m) => m.get_coverage_device(x, y) > 0,
            Self::RegionAndMask(r, m) => r.contains(x, y) && m.get_coverage_device(x, y) > 0,
        }
    }

    /// Get the coverage at a point (0-255).
    #[must_use]
    pub fn get_coverage(&self, x: i32, y: i32) -> u8 {
        use skia_rs_core::cast::scalar_from_i32;

        match self {
            Self::Rect(r) => {
                if r.contains(Point::new(
                    scalar_from_i32(x) + 0.5,
                    scalar_from_i32(y) + 0.5,
                )) {
                    255
                } else {
                    0
                }
            }
            Self::Region(r) => {
                if r.contains(x, y) {
                    255
                } else {
                    0
                }
            }
            Self::Mask(m) => m.get_coverage_device(x, y),
            Self::RegionAndMask(r, m) => {
                if r.contains(x, y) {
                    m.get_coverage_device(x, y)
                } else {
                    0
                }
            }
        }
    }

    /// Check if this is an anti-aliased clip.
    #[must_use]
    pub const fn is_anti_aliased(&self) -> bool {
        matches!(self, Self::Mask(_) | Self::RegionAndMask(_, _))
    }

    /// Intersect this clip with a rectangle.
    ///
    /// Non-AA clip rects round to nearest (Skia `rect.round()`), not
    /// round-out.
    pub fn intersect_rect(&mut self, rect: &Rect) {
        match self {
            Self::Rect(r) => {
                if let Some(intersection) = r.intersect(rect) {
                    *r = intersection;
                } else {
                    *r = Rect::EMPTY;
                }
            }
            Self::Region(r) => {
                let irect = clamp_irect(rect.round(), &r.bounds());
                r.op_region(&irect_region(irect), skia_rs_core::RegionOp::Intersect);
            }
            // Mask states narrow a region beside the mask rather than
            // rewrite the mask, which saved states may share.
            Self::Mask(m) => {
                let region = irect_region(clamp_irect(rect.round(), &m.bounds()));
                let m = m.clone();
                *self = Self::RegionAndMask(region, m);
            }
            Self::RegionAndMask(r, _) => {
                let irect = rect.round();
                r.op_region(
                    &irect_region(clamp_irect(irect, &r.bounds())),
                    skia_rs_core::RegionOp::Intersect,
                );
            }
        }
    }

    /// Intersect this clip with a region.
    pub fn intersect_region(&mut self, region: &Region) {
        match self {
            Self::Rect(r) => {
                // Non-AA conversion rounds to nearest (rect.round()).
                let mut new_region = irect_region(r.round());
                new_region.op_region(region, skia_rs_core::RegionOp::Intersect);
                *self = Self::Region(new_region);
            }
            Self::Region(r) | Self::RegionAndMask(r, _) => {
                r.op_region(region, skia_rs_core::RegionOp::Intersect);
            }
            // (A region beside the mask, as in `intersect_rect`.)
            Self::Mask(m) => {
                let mut narrowed = irect_region(m.bounds());
                narrowed.op_region(region, skia_rs_core::RegionOp::Intersect);
                let m = m.clone();
                *self = Self::RegionAndMask(narrowed, m);
            }
        }
    }

    /// Subtract a rectangle from the current clip (difference operation).
    pub fn difference_rect(&mut self, rect: &Rect) {
        match self {
            Self::Rect(r) => {
                // Convert to region for difference operation
                let current = r.round();
                let mut region = irect_region(current);
                region.op_region(
                    &irect_region(clamp_irect(rect.round(), &current)),
                    skia_rs_core::RegionOp::Difference,
                );
                *self = Self::Region(region);
            }
            Self::Region(r) => {
                let irect = clamp_irect(rect.round(), &r.bounds());
                r.op_region(&irect_region(irect), skia_rs_core::RegionOp::Difference);
            }
            // (A region beside the mask, as in `intersect_rect`.)
            Self::Mask(m) => {
                let bounds = m.bounds();
                let mut region = irect_region(bounds);
                region.op_region(
                    &irect_region(clamp_irect(rect.round(), &bounds)),
                    skia_rs_core::RegionOp::Difference,
                );
                let m = m.clone();
                *self = Self::RegionAndMask(region, m);
            }
            Self::RegionAndMask(r, _) => {
                let irect = rect.round();
                r.op_region(
                    &irect_region(clamp_irect(irect, &r.bounds())),
                    skia_rs_core::RegionOp::Difference,
                );
            }
        }
    }
}

/// Largest anti-aliased coverage mask (in pixels) the clip stack will build.
///
/// A mask is one byte per pixel of the area the clip can reach. On a huge
/// *logical* device (null / recording canvases) an anti-aliased difference
/// or inverse-fill clip reaches the whole device, which cannot (or should
/// not) be allocated; such clips fall back to their non-anti-aliased form.
const MAX_MASK_PIXELS: i64 = 1 << 28;

/// Whether a coverage mask spanning `bounds` is within [`MAX_MASK_PIXELS`].
fn mask_fits(bounds: &IRect) -> bool {
    // Spans in i64: a rect wider than `i32::MAX` reports itself as empty,
    // but it is the opposite of a mask that fits.
    let (width, height) = irect_span(bounds);
    width <= 0 || height <= 0 || width.saturating_mul(height) <= MAX_MASK_PIXELS
}

/// Fewest coverage-mask pixels (bytes) the saved clip states may hold
/// between them, plus a new mask, before further anti-aliased clips are
/// applied without anti-aliasing. Each saved state keeps its own mask
/// (Skia's AA clips are run-length encoded instead), so without a
/// whole-stack bound deeply nested AA clips (nested SVG `clip-path` groups)
/// would hold one device-sized mask per level. A single mask is still
/// bounded by [`MAX_MASK_PIXELS`] alone.
///
/// The budget grows with the device (see [`STACK_MASKS_PER_DEVICE`]), so
/// one device-sized mask never starves the clips nested inside it.
const MAX_STACK_MASK_PIXELS: i64 = 1 << 26;

/// How many device-sized masks the clip stack's budget holds (up to
/// [`MAX_STACK_MASK_BUDGET`]).
const STACK_MASKS_PER_DEVICE: i64 = 8;

/// The most mask pixels the stack's budget allows on any device.
const MAX_STACK_MASK_BUDGET: i64 = 2 * MAX_MASK_PIXELS;

/// A stack of clip states for save/restore semantics.
#[derive(Debug, Clone)]
pub struct ClipStack {
    /// Stack of saved clip states.
    stack: Vec<ClipState>,
    /// The mask pixels held by the saved states up to and including each
    /// entry of `stack` (each shared mask counted once), kept as a running
    /// total so admitting a new mask does not walk the whole stack.
    retained: Vec<i64>,
    /// Current clip state.
    current: ClipState,
    /// The device the clip stack was created for (sizes the mask budget).
    device: Rect,
    /// Overrides the device-derived mask budget (lowered by tests).
    mask_budget: Option<i64>,
}

impl ClipStack {
    /// Create a new clip stack with the given device bounds.
    #[must_use]
    pub const fn new(device_bounds: &Rect) -> Self {
        Self {
            stack: Vec::new(),
            retained: Vec::new(),
            current: ClipState::Rect(*device_bounds),
            device: *device_bounds,
            mask_budget: None,
        }
    }

    /// The most mask pixels the saved states plus a new mask may hold:
    /// [`STACK_MASKS_PER_DEVICE`] device-sized masks, at least
    /// [`MAX_STACK_MASK_PIXELS`] and at most [`MAX_STACK_MASK_BUDGET`].
    fn stack_mask_budget(&self) -> i64 {
        if let Some(budget) = self.mask_budget {
            return budget;
        }
        let device = if self.device.is_finite() {
            self.device.round_out()
        } else {
            IRect::new(0, 0, 0, 0)
        };
        let (width, height) = irect_span(&device);
        width
            .max(0)
            .saturating_mul(height.max(0))
            .saturating_mul(STACK_MASKS_PER_DEVICE)
            .clamp(MAX_STACK_MASK_PIXELS, MAX_STACK_MASK_BUDGET)
    }

    /// The mask pixels the saved states hold (each shared mask once).
    fn retained_mask_pixels(&self) -> i64 {
        self.retained.last().copied().unwrap_or(0)
    }

    /// Whether an anti-aliased clip may build a mask over `bounds`: within
    /// [`MAX_MASK_PIXELS`], and with the masks the saved states hold within
    /// the stack's budget (always, when they hold none).
    fn can_add_mask(&self, bounds: &IRect) -> bool {
        if !mask_fits(bounds) {
            return false;
        }
        let retained = self.retained_mask_pixels();
        let (width, height) = irect_span(bounds);
        let pixels = width.max(0).saturating_mul(height.max(0));
        retained == 0 || retained.saturating_add(pixels) <= self.stack_mask_budget()
    }

    /// Save the current clip state.
    pub fn save(&mut self) {
        let mask_coverage = |state: &ClipState| match state {
            ClipState::Mask(m) | ClipState::RegionAndMask(_, m) => Some(Arc::clone(&m.coverage)),
            _ => None,
        };
        let below = self.retained_mask_pixels();
        // Saves share a mask with the states next to them (a state never
        // gets a mask back once it dropped it, so the states sharing one
        // mask are adjacent): count it once.
        let added = match (
            mask_coverage(&self.current),
            self.stack.last().and_then(mask_coverage),
        ) {
            (Some(m), Some(prev)) if Arc::ptr_eq(&m, &prev) => 0,
            (Some(m), _) => i64::try_from(m.len()).unwrap_or(i64::MAX),
            (None, _) => 0,
        };
        self.stack.push(self.current.clone());
        self.retained.push(below.saturating_add(added));
    }

    /// Restore the previous clip state.
    pub fn restore(&mut self) {
        if let Some(state) = self.stack.pop() {
            self.retained.pop();
            self.current = state;
        }
    }

    /// Replace the current clip with a plain rectangle (non-anti-aliased),
    /// discarding any mask. Used for a new layer, whose device starts with a
    /// wide-open clip in Skia (`SkCanvas::internalSaveLayer`); the saved
    /// state comes back on [`restore`](Self::restore).
    pub fn reset_to_rect(&mut self, rect: &Rect) {
        self.current = ClipState::Rect(*rect);
    }

    /// Get the current save count.
    #[must_use]
    pub const fn save_count(&self) -> usize {
        self.stack.len()
    }

    /// Restore to a specific save count.
    pub fn restore_to_count(&mut self, count: usize) {
        while self.stack.len() > count {
            self.restore();
        }
    }

    /// Get the current clip state.
    #[must_use]
    pub const fn current(&self) -> &ClipState {
        &self.current
    }

    /// Get the current clip bounds.
    #[must_use]
    pub const fn bounds(&self) -> Rect {
        self.current.bounds()
    }

    /// Check if a point is inside the current clip.
    #[must_use]
    pub fn contains(&self, x: i32, y: i32) -> bool {
        self.current.contains(x, y)
    }

    /// Get the coverage at a point.
    #[must_use]
    pub fn get_coverage(&self, x: i32, y: i32) -> u8 {
        self.current.get_coverage(x, y)
    }

    /// Intersect the current clip with a rectangle (non-anti-aliased).
    ///
    /// The rect is rounded to nearest integer edges first (Skia
    /// `rect.round()` for non-AA clips), so subsequent pixel-center
    /// containment tests match Skia's BW clip behavior.
    pub fn clip_rect(&mut self, rect: &Rect) {
        use skia_rs_core::cast::scalar_from_i32;

        let ir = rect.round();
        let rounded = Rect::new(
            scalar_from_i32(ir.left),
            scalar_from_i32(ir.top),
            scalar_from_i32(ir.right),
            scalar_from_i32(ir.bottom),
        );
        self.current.intersect_rect(&rounded);
    }

    /// Apply a clip operation with a rectangle.
    pub fn clip_rect_op(&mut self, rect: &Rect, op: super::ClipOp) {
        use super::ClipOp;
        match op {
            // Round like `clip_rect` (Skia `rect.round()` for BW clips) so
            // the stored clip bounds are pixel-aligned and never disagree
            // with the pixel-center containment test.
            ClipOp::Intersect => self.clip_rect(rect),
            ClipOp::Difference => self.current.difference_rect(rect),
        }
    }

    /// Bounds an anti-aliased mask needs to cover: the device, restricted to
    /// the current clip and (if given) the shape being clipped to. Empty
    /// (anchored at the device origin) when nothing is left.
    fn mask_bounds(&self, device_bounds: &IRect, shape: Option<&Rect>) -> IRect {
        let empty = IRect::new(
            device_bounds.left,
            device_bounds.top,
            device_bounds.left,
            device_bounds.top,
        );
        // Edge-wise clamping, not `IRect::intersect` / `is_empty`: the
        // device, the clip and the shape may each span more than `i32::MAX`
        // (which those report as empty), and so may their intersection.
        let mut bounds = clamp_irect(self.current.bounds().round_out(), device_bounds);
        if let Some(shape) = shape {
            bounds = clamp_irect(shape.round_out(), &bounds);
        }
        if bounds.left >= bounds.right || bounds.top >= bounds.bottom {
            return empty;
        }
        bounds
    }

    /// Intersect the current clip with a rectangle (anti-aliased).
    pub fn clip_rect_aa(&mut self, rect: &Rect, device_bounds: &IRect) {
        // Only the part of the device both the current clip and the rect
        // can reach needs a mask.
        let bounds = self.mask_bounds(device_bounds, Some(rect));
        if !self.can_add_mask(&bounds) {
            // Too large to mask (huge logical device), or the saved clips
            // hold too many masks: clip without AA.
            self.clip_rect(rect);
            return;
        }
        let mask = ClipMask::from_rect_aa(rect, &bounds);
        match &mut self.current {
            ClipState::Rect(r) => {
                let mut new_mask = mask;
                // A BW rect clip contains the pixels whose centers it
                // covers, i.e. its rounded rect. Rounding *out* here would
                // re-admit a pixel row/column the clip had excluded.
                new_mask.clip_rect(&r.round());
                self.current = ClipState::Mask(new_mask);
            }
            ClipState::Region(r) => {
                let mut new_mask = mask;
                for y in 0..new_mask.height {
                    for x in 0..new_mask.width {
                        let dx = x + new_mask.bounds.left;
                        let dy = y + new_mask.bounds.top;
                        if !r.contains(dx, dy) {
                            new_mask.set_coverage(x, y, 0);
                        }
                    }
                }
                self.current = ClipState::Mask(new_mask);
            }
            ClipState::Mask(m) => {
                *m = m.intersected(&mask);
            }
            ClipState::RegionAndMask(r, m) => {
                use skia_rs_core::cast::{ceil_to_i32, floor_to_i32};

                // Intersect both the region and the mask
                let rounded_rect = IRect::new(
                    floor_to_i32(rect.left),
                    floor_to_i32(rect.top),
                    ceil_to_i32(rect.right),
                    ceil_to_i32(rect.bottom),
                );
                r.op_region(
                    &irect_region(clamp_irect(rounded_rect, &r.bounds())),
                    RegionOp::Intersect,
                );
                *m = m.intersected(&mask);
            }
        }
    }

    /// Intersect the current clip with a region.
    pub fn clip_region(&mut self, region: &Region) {
        self.current.intersect_region(region);
    }

    /// Apply a clip operation with a rectangle, optionally anti-aliased.
    pub fn clip_rect_with_op(
        &mut self,
        rect: &Rect,
        op: super::ClipOp,
        device_bounds: &IRect,
        anti_alias: bool,
    ) {
        use super::ClipOp;
        if anti_alias {
            match op {
                ClipOp::Intersect => self.clip_rect_aa(rect, device_bounds),
                ClipOp::Difference => {
                    // Subtract ONLY the rect: the existing clip is retained
                    // and coverage inside the rect is zeroed (anti-aliased at
                    // its edges). No pre-intersection with the rect.
                    // The result needs a mask over the whole current clip;
                    // when that is too large (huge logical device), subtract
                    // without AA instead of clipping everything out.
                    if !self.can_add_mask(&self.mask_bounds(device_bounds, None)) {
                        self.current.difference_rect(rect);
                        return;
                    }
                    let bounds = self.mask_bounds(device_bounds, Some(rect));
                    let sub = ClipMask::from_rect_aa(rect, &bounds);
                    self.subtract_coverage(&sub, device_bounds);
                }
            }
        } else {
            self.clip_rect_op(rect, op);
        }
    }

    /// Subtract `sub`'s coverage from the current clip, leaving everything
    /// outside `sub` untouched: `new = current * (255 - sub) / 255` per pixel
    /// (rounded). Works uniformly for every [`ClipState`] variant; the result
    /// is a [`ClipState::Mask`] spanning `device_bounds`.
    fn subtract_coverage(&mut self, sub: &ClipMask, device_bounds: &IRect) {
        use crate::simd::mul_div_255_round;

        // The result can only be non-zero inside the current clip.
        let bounds = self.mask_bounds(device_bounds, None);
        let mut new_mask = ClipMask::zeroed_over(&bounds);
        for y in 0..new_mask.height {
            for x in 0..new_mask.width {
                let dx = x + new_mask.bounds.left;
                let dy = y + new_mask.bounds.top;
                let cur = self.current.get_coverage(dx, dy);
                if cur == 0 {
                    continue;
                }
                let s = u32::from(sub.get_coverage_device(dx, dy));
                new_mask.set_coverage(x, y, mul_div_255_round(u32::from(cur), 255 - s));
            }
        }
        self.current = ClipState::Mask(new_mask);
    }

    /// Subtract a device-space region from the current clip in every
    /// [`ClipState`] variant (non-AA difference).
    fn subtract_region(&mut self, sub: &Region) {
        use skia_rs_core::RegionOp;
        match &mut self.current {
            ClipState::Rect(r) => {
                let mut cur = irect_region(r.round());
                cur.op_region(sub, RegionOp::Difference);
                self.current = ClipState::Region(cur);
            }
            ClipState::Region(r) | ClipState::RegionAndMask(r, _) => {
                r.op_region(sub, RegionOp::Difference);
            }
            // A region beside the mask (see `ClipState::intersect_rect`).
            ClipState::Mask(m) => {
                let mut region = irect_region(m.bounds());
                region.op_region(sub, RegionOp::Difference);
                let m = m.clone();
                self.current = ClipState::RegionAndMask(region, m);
            }
        }
    }

    /// Mask bounds for an anti-aliased path clip: the path's bounds within
    /// the current clip, or the whole current clip for inverse fills (whose
    /// coverage extends beyond the path).
    fn path_mask_bounds(&self, path: &Path, device_bounds: &IRect) -> IRect {
        if path.fill_type().is_inverse() {
            self.mask_bounds(device_bounds, None)
        } else {
            self.mask_bounds(device_bounds, Some(&path.bounds()))
        }
    }

    /// Intersect the current clip with a path.
    ///
    /// Anti-aliased clips whose mask would exceed the mask budget (huge
    /// logical devices) are applied without anti-aliasing.
    pub fn clip_path(&mut self, path: &Path, device_bounds: &IRect, anti_alias: bool) {
        let mask_bounds = self.path_mask_bounds(path, device_bounds);
        if anti_alias && self.can_add_mask(&mask_bounds) {
            let mask = ClipMask::from_path_aa(path, &mask_bounds);
            match &mut self.current {
                ClipState::Rect(r) => {
                    let mut new_mask = mask;
                    // See `clip_rect_aa`: round, never round out.
                    new_mask.clip_rect(&r.round());
                    self.current = ClipState::Mask(new_mask);
                }
                ClipState::Region(r) => {
                    self.current = ClipState::RegionAndMask(r.clone(), mask);
                }
                ClipState::Mask(m) | ClipState::RegionAndMask(_, m) => {
                    *m = m.intersected(&mask);
                }
            }
            return;
        }

        // Non-AA path clip: scan-convert the actual path into a region
        // (SkRegion::setPath), not merely its bounds. Only the scanlines
        // the current clip can reach are walked.
        let scan = self.mask_bounds(device_bounds, None);
        if let Some(region) = crate::raster::path_to_region(path, &scan) {
            self.current.intersect_region(&region);
        } else if !path.fill_type().is_inverse() {
            // Too many scanlines to walk (huge logical device): clip to the
            // path's bounds, a conservative superset of the path.
            // (Clamped to the scan area so its span stays representable.)
            let bounds = clamp_irect(path.bounds().round_out(), &scan);
            self.current.intersect_rect(&Rect::from(bounds));
        }
        // (An inverse fill that cannot be scanned leaves the clip as is,
        // which is likewise a superset of the exact result.)
    }

    /// Intersect the current clip with a rounded rectangle.
    pub fn clip_round_rect(
        &mut self,
        rect: &Rect,
        rx: skia_rs_core::Scalar,
        ry: skia_rs_core::Scalar,
        device_bounds: &IRect,
        anti_alias: bool,
    ) {
        let mut builder = skia_rs_path::PathBuilder::new();
        builder.add_round_rect(rect, rx, ry);
        let path = builder.build();
        self.clip_path(&path, device_bounds, anti_alias);
    }

    /// Apply a clip operation with a path, optionally anti-aliased.
    pub fn clip_path_with_op(
        &mut self,
        path: &Path,
        device_bounds: &IRect,
        op: super::ClipOp,
        anti_alias: bool,
    ) {
        use super::ClipOp;
        match op {
            ClipOp::Intersect => self.clip_path(path, device_bounds, anti_alias),
            ClipOp::Difference => {
                // Rasterize the ACTUAL path coverage and subtract it from the
                // existing clip; works in every state combination. The AA
                // form needs a mask over the whole current clip, so it is
                // only used when that mask is within budget.
                let reach = self.mask_bounds(device_bounds, None);
                if anti_alias && self.can_add_mask(&reach) {
                    let bounds = self.path_mask_bounds(path, device_bounds);
                    let sub = ClipMask::from_path_aa(path, &bounds);
                    self.subtract_coverage(&sub, device_bounds);
                } else if let Some(sub) = crate::raster::path_to_region(path, &reach) {
                    self.subtract_region(&sub);
                }
                // (A path that cannot be scanned leaves the clip as is: a
                // conservative superset on a huge logical device.)
            }
        }
    }

    /// Check if the current clip is anti-aliased.
    #[must_use]
    pub const fn is_anti_aliased(&self) -> bool {
        self.current.is_anti_aliased()
    }

    /// Reset the clip to device bounds.
    pub fn reset(&mut self, device_bounds: &Rect) {
        self.stack.clear();
        self.retained.clear();
        self.current = ClipState::Rect(*device_bounds);
        self.device = *device_bounds;
    }

    /// Check if a rectangle is completely outside the current clip.
    #[must_use]
    pub fn quick_reject(&self, rect: &Rect) -> bool {
        let clip_bounds = self.bounds();
        !clip_bounds.intersects(rect)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_clip_mask_new() {
        let mask = ClipMask::new(100, 100, 255);
        assert_eq!(mask.width(), 100);
        assert_eq!(mask.height(), 100);
        assert_eq!(mask.get_coverage(50, 50), 255);
    }

    #[test]
    fn test_clip_mask_from_rect_aa() {
        let rect = Rect::new(10.5, 10.5, 90.5, 90.5);
        let bounds = IRect::new(0, 0, 100, 100);
        let mask = ClipMask::from_rect_aa(&rect, &bounds);

        // Fully inside should be 255
        assert_eq!(mask.get_coverage(50, 50), 255);

        // Fully outside should be 0
        assert_eq!(mask.get_coverage(0, 0), 0);
        assert_eq!(mask.get_coverage(99, 99), 0);

        // Edge pixels should have partial coverage
        let edge_coverage = mask.get_coverage(10, 50);
        assert!(edge_coverage > 0 && edge_coverage < 255);
    }

    #[test]
    fn test_clip_state_rect() {
        let state = ClipState::from_rect(Rect::new(10.0, 10.0, 90.0, 90.0));

        assert!(state.contains(50, 50));
        assert!(!state.contains(0, 0));
        assert_eq!(state.get_coverage(50, 50), 255);
        assert_eq!(state.get_coverage(0, 0), 0);
    }

    #[test]
    fn test_clip_state_region() {
        let mut region = Region::new();
        region.set_rect(IRect::new(10, 10, 50, 50));
        region.op_rect(IRect::new(50, 50, 90, 90), skia_rs_core::RegionOp::Union);

        let state = ClipState::from_region(region);

        assert!(state.contains(25, 25)); // In first rect
        assert!(state.contains(75, 75)); // In second rect
        assert!(!state.contains(25, 75)); // Not in either
    }

    #[test]
    fn test_clip_stack_save_restore() {
        let mut stack = ClipStack::new(&Rect::new(0.0, 0.0, 100.0, 100.0));

        assert_eq!(stack.save_count(), 0);

        stack.save();
        assert_eq!(stack.save_count(), 1);

        stack.clip_rect(&Rect::new(10.0, 10.0, 50.0, 50.0));
        assert!(stack.contains(25, 25));
        assert!(!stack.contains(75, 75));

        stack.restore();
        assert_eq!(stack.save_count(), 0);
        assert!(stack.contains(75, 75)); // Original clip restored
    }

    #[test]
    fn test_clip_stack_nested() {
        let mut stack = ClipStack::new(&Rect::new(0.0, 0.0, 100.0, 100.0));

        stack.save();
        stack.clip_rect(&Rect::new(0.0, 0.0, 50.0, 100.0));

        stack.save();
        stack.clip_rect(&Rect::new(0.0, 0.0, 100.0, 50.0));

        // Should be clipped to intersection: (0,0) - (50,50)
        assert!(stack.contains(25, 25));
        assert!(!stack.contains(75, 25)); // Outside horizontal clip
        assert!(!stack.contains(25, 75)); // Outside vertical clip

        stack.restore();
        // Back to horizontal clip only
        assert!(stack.contains(25, 75));

        stack.restore();
        // Back to full bounds
        assert!(stack.contains(75, 75));
    }

    #[test]
    fn test_clip_region_integration() {
        let mut stack = ClipStack::new(&Rect::new(0.0, 0.0, 100.0, 100.0));

        let mut region = Region::new();
        region.set_rect(IRect::new(0, 0, 50, 50));
        region.op_rect(IRect::new(50, 50, 100, 100), skia_rs_core::RegionOp::Union);

        stack.clip_region(&region);

        // L-shaped region
        assert!(stack.contains(25, 25)); // Top-left
        assert!(stack.contains(75, 75)); // Bottom-right
        assert!(!stack.contains(75, 25)); // Top-right (not in region)
        assert!(!stack.contains(25, 75)); // Bottom-left (not in region)
    }

    #[test]
    fn test_compute_rect_coverage() {
        // Fully inside
        assert_eq!(compute_rect_coverage(5.0, 5.0, 0.0, 0.0, 10.0, 10.0), 255);

        // Fully outside
        assert_eq!(compute_rect_coverage(15.0, 15.0, 0.0, 0.0, 10.0, 10.0), 0);

        // Partial coverage (50% horizontal)
        let coverage = compute_rect_coverage(9.0, 5.0, 0.0, 0.0, 9.5, 10.0);
        assert!(coverage > 0 && coverage < 255);
    }

    #[test]
    fn test_non_aa_clip_path_scan_converts_actual_path() {
        use skia_rs_path::PathBuilder;

        // A triangle occupying the lower-left half of [10,10]-[90,90]. The
        // non-AA path clip must scan-convert the actual triangle, not its
        // bounding box.
        let device_bounds = IRect::new(0, 0, 100, 100);
        let mut stack = ClipStack::new(&Rect::from_xywh(0.0, 0.0, 100.0, 100.0));

        let mut builder = PathBuilder::new();
        builder
            .move_to(10.0, 10.0)
            .line_to(10.0, 90.0)
            .line_to(90.0, 90.0)
            .close();
        let path = builder.build();
        stack.clip_path(&path, &device_bounds, false);

        // Inside the triangle.
        assert!(stack.contains(20, 80), "inside triangle must remain");
        // Inside the bounds but OUTSIDE the triangle (upper-right corner).
        assert!(
            !stack.contains(80, 20),
            "outside triangle (inside bounds) must be clipped"
        );
        // Outside the bounds entirely.
        assert!(!stack.contains(95, 95));
    }

    #[test]
    fn test_aa_difference_rect_keeps_clip_outside_rect() {
        use crate::ClipOp;

        // AA Difference must subtract ONLY the rect: the clip outside the
        // rect is retained (no pre-intersection with the rect).
        let device_bounds = IRect::new(0, 0, 100, 100);
        let mut stack = ClipStack::new(&Rect::from_xywh(0.0, 0.0, 100.0, 100.0));
        stack.clip_rect_with_op(
            &Rect::from_xywh(20.0, 20.0, 20.0, 20.0),
            ClipOp::Difference,
            &device_bounds,
            true,
        );

        // Inside the subtracted rect: clipped out.
        assert!(!stack.contains(30, 30));
        assert_eq!(stack.get_coverage(30, 30), 0);
        // Outside the subtracted rect: fully retained.
        assert!(stack.contains(70, 70), "clip outside difference rect kept");
        assert_eq!(stack.get_coverage(70, 70), 255);
        assert!(stack.contains(5, 5));
    }

    #[test]
    fn test_clip_path_difference_subtracts_actual_path_non_aa() {
        use crate::ClipOp;
        use skia_rs_path::PathBuilder;

        // Difference with a triangle: only the triangle is subtracted, not
        // its bounding box.
        let device_bounds = IRect::new(0, 0, 100, 100);
        let mut stack = ClipStack::new(&Rect::from_xywh(0.0, 0.0, 100.0, 100.0));

        let mut builder = PathBuilder::new();
        builder
            .move_to(10.0, 10.0)
            .line_to(10.0, 90.0)
            .line_to(90.0, 90.0)
            .close();
        let path = builder.build();
        stack.clip_path_with_op(&path, &device_bounds, ClipOp::Difference, false);

        // Inside the triangle: subtracted.
        assert!(!stack.contains(20, 80));
        // Inside the triangle's bounds but outside the triangle: retained.
        assert!(
            stack.contains(80, 20),
            "bounds-but-not-path region must remain in the clip"
        );
        // Far outside: retained.
        assert!(stack.contains(95, 5));
    }

    #[test]
    fn test_clip_path_difference_subtracts_from_mask_state() {
        use crate::ClipOp;
        use skia_rs_path::PathBuilder;

        // Difference against a Mask state (AA clip already applied) must
        // subtract the path coverage — not silently no-op.
        let device_bounds = IRect::new(0, 0, 100, 100);
        let mut stack = ClipStack::new(&Rect::from_xywh(0.0, 0.0, 100.0, 100.0));
        // Force a Mask state via an AA rect clip.
        stack.clip_rect_aa(&Rect::from_xywh(0.0, 0.0, 100.0, 100.0), &device_bounds);
        assert!(stack.is_anti_aliased());

        let mut builder = PathBuilder::new();
        builder.add_rect(&Rect::from_xywh(40.0, 40.0, 20.0, 20.0));
        let path = builder.build();
        stack.clip_path_with_op(&path, &device_bounds, ClipOp::Difference, false);

        assert!(!stack.contains(50, 50), "path area subtracted from mask");
        assert!(stack.contains(10, 10), "area outside path retained");
    }

    #[test]
    fn test_non_aa_clip_rect_rounds_to_nearest() {
        // Non-AA clip rects round to nearest (Skia rect.round()), not
        // round-out, and containment uses pixel centers.
        // (10.6, 10.6, 20.4, 20.4).round() == (11, 11, 20, 20).
        let mut stack = ClipStack::new(&Rect::from_xywh(0.0, 0.0, 100.0, 100.0));
        stack.clip_rect(&Rect::new(10.6, 10.6, 20.4, 20.4));

        assert!(!stack.contains(10, 15), "x=10 is left of rounded clip");
        assert!(stack.contains(11, 15), "x=11 is the first included column");
        assert!(stack.contains(19, 15), "x=19 is the last included column");
        assert!(!stack.contains(20, 15), "x=20 rounds out of the clip");
    }

    #[test]
    fn test_clip_rect_aa_preserves_region_on_region_and_mask() {
        use skia_rs_path::PathBuilder;

        // Create a clip stack with a RegionAndMask state and verify that
        // clip_rect_aa intersects both the region and the mask components
        let device_bounds = Rect::from_xywh(0.0, 0.0, 100.0, 100.0);
        let device_bounds_i = IRect::new(0, 0, 100, 100);
        let mut stack = ClipStack::new(&device_bounds);

        // Set up an initial rect clip
        let initial_rect = Rect::from_xywh(10.0, 10.0, 50.0, 50.0);
        stack.clip_rect(&initial_rect);

        // Apply a path clip to force RegionAndMask state
        let mut builder = PathBuilder::new();
        builder.add_rect(&Rect::from_xywh(15.0, 15.0, 40.0, 40.0));
        let path = builder.build();
        stack.clip_path(&path, &device_bounds_i, true);

        // Now apply an AA rect clip
        let aa_rect = Rect::from_xywh(20.0, 20.0, 30.0, 30.0);
        stack.clip_rect_aa(&aa_rect, &device_bounds_i);

        // Test points that should be clipped based on the region intersection
        // Point outside the AA rect but inside the mask should be clipped
        assert!(
            !stack.contains(5, 5),
            "Point outside AA rect should be clipped"
        );

        // Point inside the AA rect intersection should be included
        assert!(
            stack.contains(25, 25),
            "Point inside intersection should be included"
        );

        // Point outside the AA rect should be clipped even if mask would include it
        assert!(
            !stack.contains(55, 55),
            "Point outside AA rect should be clipped"
        );
    }

    // ============ Full-code-review regression tests ============

    #[test]
    fn test_clip_mask_huge_dimensions_fail_cleanly() {
        // width * height used to be multiplied in i32 (overflow panic, or a
        // wrapped size followed by an out-of-bounds index).
        let mask = ClipMask::new(i32::MAX, i32::MAX, 255);
        assert_eq!((mask.width(), mask.height()), (0, 0));
        assert_eq!(mask.get_coverage(0, 0), 0);
        assert_eq!(mask.get_coverage_device(i32::MIN, i32::MAX), 0);

        let huge = IRect::new(0, 0, i32::MAX, i32::MAX);
        let mask = ClipMask::from_rect_aa(&Rect::new(0.0, 0.0, 10.0, 10.0), &huge);
        assert_eq!(mask.get_coverage_device(5, 5), 0);
        assert!(mask.bounds().is_empty());

        // Negative dimensions are empty, not a positive product.
        let mask = ClipMask::new(-5, -5, 255);
        assert_eq!((mask.width(), mask.height()), (0, 0));
    }

    #[test]
    fn test_aa_clip_on_huge_device_only_masks_the_clipped_area() {
        // An AA clip on a huge logical device (Null/Recording canvases) must
        // only build a mask for the area the clip can reach.
        let huge = IRect::new(0, 0, i32::MAX, i32::MAX);
        let mut stack = ClipStack::new(&Rect::from(huge));
        stack.clip_rect_with_op(
            &Rect::new(10.5, 10.5, 50.0, 50.0),
            crate::ClipOp::Intersect,
            &huge,
            true,
        );
        assert!(stack.is_anti_aliased());
        assert_eq!(stack.bounds(), Rect::new(10.0, 10.0, 50.0, 50.0));
        assert_eq!(stack.get_coverage(30, 30), 255);
        let edge = stack.get_coverage(10, 30);
        assert!(edge > 100 && edge < 155, "edge coverage {edge}");
        assert_eq!(stack.get_coverage(5, 5), 0);
        assert_eq!(stack.get_coverage(1_000_000, 1_000_000), 0);

        // AA path clip and AA difference on the same huge device.
        let mut builder = skia_rs_path::PathBuilder::new();
        builder.add_circle(30.0, 30.0, 10.0);
        let circle = builder.build();
        stack.clip_path(&circle, &huge, true);
        assert_eq!(stack.get_coverage(30, 30), 255);
        assert_eq!(stack.get_coverage(12, 12), 0);
        stack.clip_path_with_op(&circle, &huge, crate::ClipOp::Difference, true);
        assert_eq!(stack.get_coverage(30, 30), 0);
    }

    #[test]
    fn test_aa_path_mask_coverage() {
        // The scan-converted AA mask: full inside, zero outside, partial on
        // the edge, and the true circle (not a quad-bulged one).
        let mut builder = skia_rs_path::PathBuilder::new();
        builder.add_circle(50.0, 50.0, 40.0);
        let path = builder.build();
        let mask = ClipMask::from_path_aa(&path, &IRect::new(0, 0, 100, 100));
        assert_eq!(mask.get_coverage(50, 50), 255);
        assert_eq!(mask.get_coverage(2, 2), 0);
        // 45-degree direction: pixel (76, 76) lies wholly within radius
        // 38.2, pixel (79, 79) wholly beyond radius 41.
        assert_eq!(mask.get_coverage(76, 76), 255);
        assert_eq!(mask.get_coverage(79, 79), 0);
        // Left of the circle's leftmost point (x = 10).
        assert_eq!(mask.get_coverage(9, 50), 0);
        // Pixel (21, 21) spans radii 39.6..41.0: partially covered.
        let rim = mask.get_coverage(21, 21);
        assert!(rim > 0 && rim < 255, "rim coverage {rim}");

        // Inverse fill: complement within the mask bounds.
        let mut inverse = path;
        inverse.set_fill_type(skia_rs_path::FillType::InverseWinding);
        let mask = ClipMask::from_path_aa(&inverse, &IRect::new(0, 0, 100, 100));
        assert_eq!(mask.get_coverage(50, 50), 0);
        assert_eq!(mask.get_coverage(2, 2), 255);
        assert_eq!(mask.get_coverage(99, 99), 255);
    }

    #[test]
    fn test_aa_clip_does_not_enlarge_bw_clip() {
        // A BW clip to (0, 0, 20.4, 20.4) excludes pixel column/row 20
        // (center 20.5). Intersecting with a larger AA clip afterwards must
        // not re-admit it.
        let device_bounds = IRect::new(0, 0, 100, 100);
        for use_path in [false, true] {
            let mut stack = ClipStack::new(&Rect::from_xywh(0.0, 0.0, 100.0, 100.0));
            stack.clip_rect_with_op(
                &Rect::new(0.0, 0.0, 20.4, 20.4),
                crate::ClipOp::Intersect,
                &device_bounds,
                false,
            );
            assert_eq!(stack.get_coverage(19, 5), 255);
            assert_eq!(stack.get_coverage(20, 5), 0);
            // BW clip bounds are pixel aligned.
            assert_eq!(stack.bounds(), Rect::new(0.0, 0.0, 20.0, 20.0));

            let big = Rect::from_xywh(0.0, 0.0, 100.0, 100.0);
            if use_path {
                let mut builder = skia_rs_path::PathBuilder::new();
                builder.add_rect(&big);
                stack.clip_path(&builder.build(), &device_bounds, true);
            } else {
                stack.clip_rect_aa(&big, &device_bounds);
            }
            assert_eq!(stack.get_coverage(19, 5), 255, "path={use_path}");
            assert_eq!(stack.get_coverage(20, 5), 0, "path={use_path}");
            assert_eq!(stack.get_coverage(5, 20), 0, "path={use_path}");
        }
    }

    #[test]
    fn test_bw_clip_rect_op_rounds_to_pixel_centers() {
        // clip_rect_with_op(non-AA) must behave like clip_rect: 20.6 rounds
        // to 21 (pixel 20 in), 20.4 rounds to 20 (pixel 20 out).
        let device_bounds = IRect::new(0, 0, 100, 100);
        let mut stack = ClipStack::new(&Rect::from_xywh(0.0, 0.0, 100.0, 100.0));
        stack.clip_rect_with_op(
            &Rect::new(0.0, 0.0, 20.6, 20.4),
            crate::ClipOp::Intersect,
            &device_bounds,
            false,
        );
        assert_eq!(stack.bounds(), Rect::new(0.0, 0.0, 21.0, 20.0));
        assert!(stack.contains(20, 19));
        assert!(!stack.contains(21, 19));
        assert!(!stack.contains(20, 20));
    }

    // ============ Second-pass review regression tests ============

    fn circle_path(cx: f32, cy: f32, r: f32) -> Path {
        let mut builder = skia_rs_path::PathBuilder::new();
        builder.add_circle(cx, cy, r);
        builder.build()
    }

    #[test]
    fn test_non_aa_path_clip_build_and_query_cost_is_bounded() {
        // A circular non-AA clip spanning ~3800 rows. Building the region
        // used to union one row at a time (cubic in the row count) and each
        // containment query scanned every rect.
        let start = std::time::Instant::now();
        let device_bounds = IRect::new(0, 0, 4000, 4000);
        let mut stack = ClipStack::new(&Rect::from(device_bounds));
        stack.clip_path(&circle_path(2000.0, 2000.0, 1900.0), &device_bounds, false);

        assert!(stack.contains(2000, 2000));
        assert!(stack.contains(2000, 105) && stack.contains(105, 2000));
        assert!(!stack.contains(2000, 95) && !stack.contains(95, 2000));
        assert!(
            !stack.contains(600, 600),
            "outside the circle, inside its bounds"
        );
        assert!(stack.contains(800, 800));
        assert_eq!(stack.bounds(), Rect::new(100.0, 100.0, 3900.0, 3900.0));

        // Four million per-pixel queries (a 2000 x 2000 fill).
        let mut inside = 0u32;
        for y in (0..4000).step_by(2) {
            for x in (0..4000).step_by(2) {
                inside += u32::from(stack.get_coverage(x, y) == 255);
            }
        }
        // pi * 950^2 ~= 2.835e6 sample points.
        assert!((2_820_000..2_850_000).contains(&inside), "{inside}");

        // Difference of a second large shape goes through the same path.
        stack.clip_path_with_op(
            &circle_path(2000.0, 2000.0, 1000.0),
            &device_bounds,
            crate::ClipOp::Difference,
            false,
        );
        assert!(!stack.contains(2000, 2000));
        assert!(stack.contains(2000, 500));
        assert!(
            start.elapsed() < crate::time_bound(20),
            "non-AA path clip took {:?}",
            start.elapsed()
        );
    }

    #[test]
    fn test_non_aa_path_clip_on_huge_device_scans_only_the_current_clip() {
        let start = std::time::Instant::now();
        let huge = IRect::new(0, 0, i32::MAX, i32::MAX);
        let mut diamond = skia_rs_path::PathBuilder::new();
        diamond
            .move_to(50.0, -1e9)
            .line_to(1e9, 50.0)
            .line_to(50.0, 1e9)
            .line_to(-1e9, 50.0)
            .close();
        let diamond = diamond.build();

        // With a small current clip only its 100 rows are scanned, and the
        // result is exact.
        let mut stack = ClipStack::new(&Rect::from(huge));
        stack.clip_rect(&Rect::new(0.0, 0.0, 100.0, 100.0));
        stack.clip_path(&diamond, &huge, false);
        assert!(stack.contains(50, 50) && stack.contains(0, 0) && stack.contains(99, 99));
        assert!(!stack.contains(100, 50));
        let mut triangle = skia_rs_path::PathBuilder::new();
        triangle
            .move_to(0.0, 0.0)
            .line_to(1e9, 0.0)
            .line_to(0.0, 1e9)
            .close();
        stack.clip_path_with_op(&triangle.build(), &huge, crate::ClipOp::Difference, false);
        assert!(!stack.contains(10, 10));

        // With the whole huge device as the clip the scan is refused and
        // the clip falls back to a conservative superset (the path bounds
        // for Intersect, unchanged for Difference) instead of hanging.
        let mut stack = ClipStack::new(&Rect::from(huge));
        stack.clip_path(&diamond, &huge, false);
        assert!(stack.contains(50, 50) && stack.contains(1_000_000, 1_000_000));
        stack.clip_path_with_op(&diamond, &huge, crate::ClipOp::Difference, false);
        assert!(stack.contains(1_000_000, 1_000_000));

        assert!(start.elapsed() < crate::time_bound(10));
    }

    #[test]
    fn test_aa_difference_and_inverse_clips_on_huge_device_stay_bounded() {
        let start = std::time::Instant::now();
        // i32::MAX^2 cannot be masked at all; 60_000^2 could be allocated
        // (3.6 GB) but must not be.
        for size in [i32::MAX, 60_000] {
            let device = IRect::new(0, 0, size, size);

            // AA rect difference: only the rect is removed (without AA).
            let mut stack = ClipStack::new(&Rect::from(device));
            stack.clip_rect_with_op(
                &Rect::new(10.0, 10.0, 20.0, 20.0),
                crate::ClipOp::Difference,
                &device,
                true,
            );
            assert_eq!(stack.get_coverage(15, 15), 0, "size {size}");
            assert_eq!(stack.get_coverage(5, 5), 255, "size {size}");
            assert_eq!(stack.get_coverage(50_000, 50_000), 255, "size {size}");
            assert!(!stack.quick_reject(&Rect::new(100.0, 100.0, 200.0, 200.0)));

            // AA path difference.
            let mut stack = ClipStack::new(&Rect::from(device));
            stack.clip_path_with_op(
                &circle_path(100.0, 100.0, 50.0),
                &device,
                crate::ClipOp::Difference,
                true,
            );
            assert_eq!(stack.get_coverage(100, 100), 0, "size {size}");
            assert_eq!(stack.get_coverage(100, 160), 255, "size {size}");
            assert_eq!(stack.get_coverage(50_000, 50_000), 255, "size {size}");

            // AA inverse-fill path clip: everything outside the circle
            // stays visible.
            let mut inverse = circle_path(100.0, 100.0, 50.0);
            inverse.set_fill_type(skia_rs_path::FillType::InverseWinding);
            let mut stack = ClipStack::new(&Rect::from(device));
            stack.clip_path(&inverse, &device, true);
            assert_eq!(stack.get_coverage(100, 160), 255, "size {size}");
            assert_eq!(stack.get_coverage(50_000, 50_000), 255, "size {size}");
            if size == 60_000 {
                // Scannable device: the inverse clip is exact.
                assert_eq!(stack.get_coverage(100, 100), 0);
            }
        }

        // After a small intersect the same clips are exact *and* AA.
        let huge = IRect::new(0, 0, i32::MAX, i32::MAX);
        let mut stack = ClipStack::new(&Rect::from(huge));
        stack.clip_rect(&Rect::new(0.0, 0.0, 100.0, 100.0));
        stack.clip_rect_with_op(
            &Rect::new(10.5, 10.0, 20.0, 20.0),
            crate::ClipOp::Difference,
            &huge,
            true,
        );
        assert!(stack.is_anti_aliased());
        let edge = stack.get_coverage(10, 15);
        assert!((120..=135).contains(&edge), "edge coverage {edge}");
        assert_eq!(stack.get_coverage(15, 15), 0);
        assert_eq!(stack.get_coverage(50, 50), 255);

        assert!(start.elapsed() < crate::time_bound(20));
    }

    #[test]
    fn test_clip_rects_wider_than_i32_are_not_treated_as_empty() {
        // A "clip to everything" rect saturates at both ends; its rounded
        // span exceeds i32::MAX, which region ops treat as empty. Against a
        // region clip that used to clip everything out (Intersect) or
        // subtract nothing (Difference).
        let device_bounds = IRect::new(0, 0, 100, 100);
        let everything = Rect::new(-1e10, -1e10, 1e10, 1e10);
        let hole = Rect::new(40.0, 40.0, 60.0, 60.0);

        // Region state.
        let mut stack = ClipStack::new(&Rect::from(device_bounds));
        stack.clip_rect_op(&hole, crate::ClipOp::Difference);
        stack.clip_rect(&everything);
        assert!(stack.contains(10, 10) && stack.contains(99, 99));
        assert!(!stack.contains(50, 50));
        stack.save();
        stack.clip_rect_op(&everything, crate::ClipOp::Difference);
        assert!(!stack.contains(10, 10) && !stack.contains(99, 99));
        stack.restore();

        // Rect state, difference with everything.
        let mut stack = ClipStack::new(&Rect::from(device_bounds));
        stack.clip_rect_op(&everything, crate::ClipOp::Difference);
        assert!(!stack.contains(10, 10) && !stack.contains(50, 50));

        // RegionAndMask state (region + AA path), AA and non-AA intersect.
        for anti_alias in [false, true] {
            let mut stack = ClipStack::new(&Rect::from(device_bounds));
            stack.clip_rect_op(&hole, crate::ClipOp::Difference);
            stack.clip_path(&circle_path(50.0, 50.0, 45.0), &device_bounds, true);
            stack.clip_rect_with_op(
                &everything,
                crate::ClipOp::Intersect,
                &device_bounds,
                anti_alias,
            );
            assert_eq!(stack.get_coverage(50, 20), 255, "aa={anti_alias}");
            assert_eq!(stack.get_coverage(50, 50), 0, "aa={anti_alias}");
            assert_eq!(stack.get_coverage(2, 2), 0, "aa={anti_alias}");
        }
    }

    #[test]
    fn test_huge_clip_rects_on_a_full_range_device() {
        // A clip stack over the whole i32 range (wider than i32::MAX in
        // both axes): no rect -> region conversion may collapse to empty.
        let device = IRect::new(i32::MIN, i32::MIN, i32::MAX, i32::MAX);
        let all = Rect::new(-3e9, -3e9, 3e9, 3e9);
        let huge = Rect::new(-1.2e9, -1.2e9, 1.2e9, 1.2e9);
        let hole = Rect::new(-10.0, -10.0, 10.0, 10.0);
        let far = [(-1_000_000_000, -1_000_000_000), (1_000_000_000, 5)];

        // Difference turns the full-range rect clip into a region.
        let mut stack = ClipStack::new(&all);
        stack.clip_rect_with_op(&hole, crate::ClipOp::Difference, &device, false);
        assert!(!stack.contains(0, 0));
        for &(x, y) in &far {
            assert!(stack.contains(x, y), "({x}, {y}) after the hole");
        }
        // A huge Intersect (itself wider than i32::MAX) keeps what it covers.
        stack.clip_rect_with_op(&huge, crate::ClipOp::Intersect, &device, false);
        assert!(!stack.contains(0, 0));
        for &(x, y) in &far {
            assert!(stack.contains(x, y), "({x}, {y}) after the intersect");
        }
        assert!(!stack.contains(1_500_000_000, 0));
        // AA variants take the bounded (non-AA) route and agree.
        stack.clip_rect_with_op(&huge, crate::ClipOp::Intersect, &device, true);
        assert!(stack.contains(1_000_000_000, 5) && !stack.contains(0, 0));
        // A region clip (wider than i32::MAX) intersects correctly too.
        stack.clip_region(&irect_region(huge.round()));
        assert!(stack.contains(-1_000_000_000, -1_000_000_000));
        // A huge Difference removes everything it covers.
        stack.save();
        stack.clip_rect_with_op(&huge, crate::ClipOp::Difference, &device, true);
        for &(x, y) in &far {
            assert!(!stack.contains(x, y), "({x}, {y}) after the difference");
        }
        stack.restore();
        assert!(stack.contains(1_000_000_000, 5));

        // Straight from the rect state.
        let mut stack = ClipStack::new(&all);
        stack.clip_rect_with_op(&huge, crate::ClipOp::Difference, &device, false);
        assert!(!stack.contains(0, 0) && !stack.contains(1_000_000_000, 5));
        assert!(stack.contains(1_500_000_000, 0) && stack.contains(0, -1_500_000_000));

        // Path clips: a small AA clip is exact; an unscannable non-AA one
        // falls back to a superset instead of an empty clip.
        let mut stack = ClipStack::new(&all);
        stack.clip_path(&circle_path(0.0, 0.0, 1e9), &device, false);
        assert!(stack.contains(0, 0) && stack.contains(-500_000_000, 500_000_000));
        stack.clip_path(&circle_path(0.0, 0.0, 50.0), &device, true);
        assert_eq!(stack.get_coverage(0, 0), 255);
        assert_eq!(stack.get_coverage(-30, 0), 255);
        assert_eq!(stack.get_coverage(60, 0), 0);
        stack.clip_path(&circle_path(0.0, 0.0, 20.0), &device, false);
        assert_eq!(stack.get_coverage(-10, 0), 255);
        assert_eq!(stack.get_coverage(-30, 0), 0);
    }

    #[test]
    fn nested_aa_clips_stay_within_the_stack_mask_budget() {
        // Every level of 40 nested anti-aliased circle clips held its own
        // full mask. With a budget of four masks, the levels past it clip
        // without anti-aliasing and share the masks they inherit.
        let bounds = Rect::new(0.0, 0.0, 100.0, 100.0);
        let device = IRect::new(0, 0, 100, 100);
        let mut stack = ClipStack::new(&bounds);
        stack.mask_budget = Some(4 * 100 * 100);
        for i in 0..40u8 {
            stack.save();
            let r = f32::from(i).mul_add(-0.25, 60.0);
            stack.clip_path(&circle_path(50.0, 50.0, r), &device, true);
        }
        let mut held = stack.retained_mask_pixels();
        if let ClipState::Mask(m) | ClipState::RegionAndMask(_, m) = stack.current() {
            held += i64::try_from(m.coverage.len()).unwrap();
        }
        assert!(held <= 5 * 100 * 100, "the clips hold {held} mask pixels");
        // Still the innermost circle (radius 50.25).
        assert_eq!(stack.get_coverage(50, 50), 255);
        assert_eq!(stack.get_coverage(10, 10), 0);
        assert_eq!(stack.get_coverage(2, 2), 0);
        stack.restore_to_count(0);
        assert_eq!(stack.get_coverage(2, 2), 255);
    }

    #[test]
    fn test_saved_mask_is_shared_until_modified() {
        let bounds = Rect::new(0.0, 0.0, 64.0, 64.0);
        let device = IRect::new(0, 0, 64, 64);
        let mut stack = ClipStack::new(&bounds);
        stack.clip_rect_aa(&Rect::new(4.5, 4.5, 60.5, 60.5), &device);
        let ClipState::Mask(before) = stack.current() else {
            panic!("an anti-aliased clip is a mask");
        };
        let before = Arc::clone(&before.coverage);

        // Saving shares the coverage bytes instead of copying them.
        stack.save();
        stack.save();
        let ClipState::Mask(current) = stack.current() else {
            panic!("still a mask");
        };
        assert!(Arc::ptr_eq(&before, &current.coverage));
        assert_eq!(Arc::strong_count(&before), 4);

        // Clipping further copies on write and leaves the saved clip alone.
        stack.clip_rect_aa(&Rect::new(20.5, 20.5, 40.5, 40.5), &device);
        assert_eq!(stack.get_coverage(10, 10), 0);
        assert_eq!(stack.get_coverage(30, 30), 255);
        stack.restore();
        assert_eq!(stack.get_coverage(10, 10), 255);
        let ClipState::Mask(restored) = stack.current() else {
            panic!("still a mask");
        };
        assert!(Arc::ptr_eq(&before, &restored.coverage));
    }

    #[test]
    fn one_device_sized_mask_leaves_room_for_nested_masks() {
        // A single saved device-sized mask (allowed by MAX_MASK_PIXELS) used
        // to fill the fixed 2^26-pixel stack budget, so every later AA clip
        // under the save lost its anti-aliasing, however small.
        let device_mask = 8192_i64 * 8192;
        let stack = ClipStack::new(&Rect::new(0.0, 0.0, 8192.0, 8192.0));
        assert!(stack.stack_mask_budget() >= 2 * device_mask);
        // Four nested full-size masks on a 4096 x 4096 canvas fit, too.
        let stack = ClipStack::new(&Rect::new(0.0, 0.0, 4096.0, 4096.0));
        assert!(stack.stack_mask_budget() >= 5 * 4096 * 4096);
        // Small and huge logical devices stay within the fixed bounds.
        let stack = ClipStack::new(&Rect::new(0.0, 0.0, 10.0, 10.0));
        assert_eq!(stack.stack_mask_budget(), MAX_STACK_MASK_PIXELS);
        let stack = ClipStack::new(&Rect::new(-1e9, -1e9, 1e9, 1e9));
        assert_eq!(stack.stack_mask_budget(), MAX_STACK_MASK_BUDGET);
    }

    #[test]
    fn retained_mask_pixels_are_a_running_total() {
        // The total the saved states hold is kept per level (save/restore
        // are O(1)); it must match a walk of the stack, counting masks
        // shared between adjacent levels once.
        fn walk(stack: &ClipStack) -> i64 {
            let mut total = 0;
            let mut last = None;
            for state in &stack.stack {
                let (ClipState::Mask(m) | ClipState::RegionAndMask(_, m)) = state else {
                    continue;
                };
                let bytes = Arc::as_ptr(&m.coverage);
                if last != Some(bytes) {
                    total += i64::try_from(m.coverage.len()).unwrap();
                }
                last = Some(bytes);
            }
            total
        }
        let bounds = Rect::new(0.0, 0.0, 64.0, 64.0);
        let device = IRect::new(0, 0, 64, 64);
        let mut stack = ClipStack::new(&bounds);
        for i in 0..200_u16 {
            stack.save();
            match i % 4 {
                0 => {
                    let inset = f32::from(i).mul_add(0.1, 0.5);
                    stack.clip_rect_aa(&Rect::new(inset, inset, 64.0 - inset, 60.5), &device);
                }
                1 => stack.clip_rect_op(&Rect::new(0.0, 0.0, 2.0, 2.0), crate::ClipOp::Difference),
                2 => {}
                _ => stack.reset_to_rect(&bounds),
            }
            assert_eq!(stack.retained_mask_pixels(), walk(&stack), "level {i}");
        }
        while stack.save_count() > 0 {
            stack.restore();
            assert_eq!(stack.retained_mask_pixels(), walk(&stack));
        }
        assert_eq!(stack.retained_mask_pixels(), 0);
    }
}
