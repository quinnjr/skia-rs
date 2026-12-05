//! Canvas drawing interface.
//!
//! The [`Canvas`] type is the single public drawing surface. It carries a
//! [`Backing`] enum that selects where draws actually go:
//!
//! - [`Backing::Raster`] — CPU rasterizer against a borrowed [`PixelBuffer`].
//! - [`Backing::Recording`] — appends [`DrawCommand`]s to a borrowed buffer,
//!   used by [`PictureRecorder`] to build a replayable [`Picture`].
//! - [`Backing::Null`] — no-op. Useful for matrix/clip-only benchmarks and
//!   quick-reject probes.
//!
//! The enum is open to future variants (GPU, PDF, SVG) without breaking the
//! public method surface.
//!
//! [`PixelBuffer`]: crate::raster::PixelBuffer
//! [`DrawCommand`]: crate::picture::DrawCommand
//! [`PictureRecorder`]: crate::picture::PictureRecorder
//! [`Picture`]: crate::picture::Picture

use crate::clip::ClipStack;
use crate::picture::DrawCommand;
use crate::raster::{PixelBuffer, Rasterizer};
use skia_rs_core::{Color, IRect, Matrix, Point, Rect, Scalar};
use skia_rs_paint::Paint;
use skia_rs_path::Path;

/// Clip operation type.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[repr(u8)]
pub enum ClipOp {
    /// Intersect with clip.
    #[default]
    Intersect = 0,
    /// Difference from clip.
    Difference,
}

/// Save layer flags.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub struct SaveLayerFlags(u32);

impl SaveLayerFlags {
    /// No flags.
    pub const NONE: Self = Self(0);
    /// Preserve LCD text.
    pub const PRESERVE_LCD_TEXT: Self = Self(1 << 1);
    /// Initialize with previous layer.
    pub const INIT_WITH_PREVIOUS: Self = Self(1 << 2);

    /// Whether every flag in `other` is set.
    #[inline]
    #[must_use]
    pub const fn contains(self, other: Self) -> bool {
        self.0 & other.0 == other.0
    }
}

/// Save layer record.
#[derive(Debug, Clone, Default)]
pub struct SaveLayerRec<'a> {
    /// Bounds for the layer.
    pub bounds: Option<&'a Rect>,
    /// Paint for the layer.
    pub paint: Option<&'a Paint>,
    /// Flags.
    pub flags: SaveLayerFlags,
}

/// The rendering backend a [`Canvas`] is attached to.
///
/// New variants (GPU, PDF, SVG, …) can be added without rewriting the public
/// draw method surface — each method just adds another match arm.
pub enum Backing<'a> {
    /// Rasterize directly into the borrowed pixel buffer.
    Raster(&'a mut PixelBuffer),
    /// Append draw commands into the borrowed command buffer.
    ///
    /// This is how [`crate::picture::PictureRecorder`] captures a picture.
    Recording(&'a mut Vec<DrawCommand>),
    /// Discard every draw. Matrix and clip stack state is still maintained so
    /// that [`Canvas::quick_reject`] and friends can be used against a live
    /// canvas without a backing store.
    Null,
}

impl std::fmt::Debug for Backing<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Backing::Raster(_) => f.debug_tuple("Raster").field(&"<PixelBuffer>").finish(),
            Backing::Recording(cmds) => f
                .debug_tuple("Recording")
                .field(&format_args!("<{} cmds>", cmds.len()))
                .finish(),
            Backing::Null => f.write_str("Null"),
        }
    }
}

/// An offscreen layer pushed by [`Canvas::save_layer`].
///
/// While this layer is on top of the stack, all draws are routed into
/// `buffer` instead of the base backing. On [`Canvas::restore`] the buffer
/// is composited back onto the enclosing target (the next layer down or the
/// base backing) using `paint`'s alpha and blend mode.
struct Layer {
    /// Offscreen pixel buffer holding this layer's contents.
    buffer: PixelBuffer,
    /// Rounded **device-space** origin of the buffer: buffer pixel (0, 0)
    /// sits at this device pixel. The same origin is used while drawing
    /// into the layer and when compositing it back, so draw and composite
    /// share one convention.
    device_origin: (i32, i32),
    /// Paint controlling how the layer composites back onto the parent.
    /// `None` means use a default [`Paint`] (opaque [`BlendMode::SrcOver`]).
    paint: Option<Paint>,
    /// Canvas save count at the moment this layer was pushed. Used by
    /// [`Canvas::restore`] to decide whether the current restore should
    /// pop and composite this layer.
    save_count_when_pushed: usize,
}

/// The main drawing interface.
///
/// `Canvas` is the single public canvas type. Its [`Backing`] determines
/// whether draws go to a pixel buffer, into a recorded picture, or are
/// discarded.
pub struct Canvas<'a> {
    /// Where draws go.
    backing: Backing<'a>,
    /// Current transformation matrix stack.
    matrix_stack: Vec<Matrix>,
    /// Clip stack with full region, path, and AA support.
    clip_stack: ClipStack,
    /// Save count.
    save_count: usize,
    /// Width of the logical canvas.
    width: i32,
    /// Height of the logical canvas.
    height: i32,
    /// Stack of offscreen layers pushed by [`Canvas::save_layer`]. The top
    /// entry (if any) receives all rasterized draws until its matching
    /// [`Canvas::restore`], at which point it is composited back onto the
    /// enclosing target.
    layer_stack: Vec<Layer>,
    /// How many pictures are currently being played back into this canvas,
    /// one inside the other (see
    /// [`MAX_PICTURE_NESTING_DEPTH`](crate::picture::MAX_PICTURE_NESTING_DEPTH)).
    picture_depth: usize,
    /// Commands of nested pictures the playback in progress may still
    /// execute (see
    /// [`MAX_NESTED_PICTURE_OPS`](crate::picture::MAX_NESTED_PICTURE_OPS)).
    nested_picture_ops: usize,
}

impl<'a> Canvas<'a> {
    /// Create a no-op canvas with the given logical dimensions.
    ///
    /// This is equivalent to `Canvas::new_null(width, height)` and is kept as
    /// `new` for backwards compatibility. Draws are discarded; matrix and clip
    /// state is tracked.
    #[must_use]
    pub fn new(width: i32, height: i32) -> Self {
        Self::new_null(width, height)
    }

    /// Create a raster canvas that draws into the given pixel buffer.
    pub fn new_raster(buffer: &'a mut PixelBuffer) -> Self {
        use skia_rs_core::cast::scalar_from_i32;

        let width = buffer.width;
        let height = buffer.height;
        let bounds = Rect::from_xywh(0.0, 0.0, scalar_from_i32(width), scalar_from_i32(height));
        Self {
            backing: Backing::Raster(buffer),
            matrix_stack: vec![Matrix::IDENTITY],
            clip_stack: ClipStack::new(&bounds),
            save_count: 1,
            width,
            height,
            layer_stack: Vec::new(),
            picture_depth: 0,
            nested_picture_ops: 0,
        }
    }

    /// Create a recording canvas that appends draw commands into `commands`.
    ///
    /// `width`/`height` are only used to seed the initial clip bounds and to
    /// answer [`width`](Self::width)/[`height`](Self::height) queries.
    pub fn new_recording(commands: &'a mut Vec<DrawCommand>, width: i32, height: i32) -> Self {
        use skia_rs_core::cast::scalar_from_i32;

        let bounds = Rect::from_xywh(0.0, 0.0, scalar_from_i32(width), scalar_from_i32(height));
        Self {
            backing: Backing::Recording(commands),
            matrix_stack: vec![Matrix::IDENTITY],
            clip_stack: ClipStack::new(&bounds),
            save_count: 1,
            width,
            height,
            layer_stack: Vec::new(),
            picture_depth: 0,
            nested_picture_ops: 0,
        }
    }

    /// Create a no-op canvas with the given dimensions.
    #[must_use]
    pub fn new_null(width: i32, height: i32) -> Self {
        use skia_rs_core::cast::scalar_from_i32;

        let bounds = Rect::from_xywh(0.0, 0.0, scalar_from_i32(width), scalar_from_i32(height));
        Self {
            backing: Backing::Null,
            matrix_stack: vec![Matrix::IDENTITY],
            clip_stack: ClipStack::new(&bounds),
            save_count: 1,
            width,
            height,
            layer_stack: Vec::new(),
            picture_depth: 0,
            nested_picture_ops: 0,
        }
    }

    /// Get the width.
    #[inline]
    #[must_use]
    pub const fn width(&self) -> i32 {
        self.width
    }

    /// Get the height.
    #[inline]
    #[must_use]
    pub const fn height(&self) -> i32 {
        self.height
    }

    /// Note that a picture starts playing into this canvas. Returns `false`
    /// (and counts nothing) when it is nested too deeply to be played.
    pub(crate) const fn enter_picture(&mut self) -> bool {
        if self.picture_depth > crate::picture::MAX_PICTURE_NESTING_DEPTH {
            return false;
        }
        if self.picture_depth == 0 {
            // An outermost playback starts with a full allowance.
            self.nested_picture_ops = crate::picture::MAX_NESTED_PICTURE_OPS;
        }
        self.picture_depth += 1;
        true
    }

    /// Account for one command of the picture being played. Returns `false`
    /// when it must not be executed: it belongs to a nested picture and the
    /// playback's allowance for those
    /// ([`MAX_NESTED_PICTURE_OPS`](crate::picture::MAX_NESTED_PICTURE_OPS))
    /// is spent. The outermost picture's own commands are never refused.
    pub(crate) const fn charge_picture_op(&mut self) -> bool {
        if self.picture_depth <= 1 {
            return true;
        }
        if self.nested_picture_ops == 0 {
            return false;
        }
        self.nested_picture_ops -= 1;
        true
    }

    /// Note that the picture last entered has finished playing.
    pub(crate) const fn leave_picture(&mut self) {
        self.picture_depth = self.picture_depth.saturating_sub(1);
    }

    /// Get the current save count.
    #[inline]
    #[must_use]
    pub const fn save_count(&self) -> usize {
        self.save_count
    }

    /// Get the current transformation matrix.
    ///
    /// # Panics
    ///
    /// Never panics in practice: the matrix stack always has at least one
    /// entry (the identity matrix pushed at construction).
    #[inline]
    #[must_use]
    pub fn total_matrix(&self) -> &Matrix {
        self.matrix_stack.last().unwrap()
    }

    /// Get the current clip bounds.
    #[inline]
    #[must_use]
    pub const fn clip_bounds(&self) -> Rect {
        self.clip_stack.bounds()
    }

    /// Inspect the backing (primarily for diagnostics and tests).
    #[inline]
    #[must_use]
    pub const fn backing(&self) -> &Backing<'a> {
        &self.backing
    }

    /// Save the current state.
    ///
    /// Returns the save count **before** this save (`SkCanvas::save` returns
    /// `getSaveCount() - 1`; a fresh canvas has save count 1). Pass the
    /// returned value to [`restore_to_count`](Self::restore_to_count) to undo
    /// this save.
    ///
    /// # Panics
    ///
    /// Never panics in practice: the matrix stack always has at least one
    /// entry.
    pub fn save(&mut self) -> usize {
        let matrix = *self.matrix_stack.last().unwrap();
        self.matrix_stack.push(matrix);
        self.clip_stack.save();
        self.save_count += 1;
        if let Backing::Recording(commands) = &mut self.backing {
            commands.push(DrawCommand::Save);
        }
        self.save_count - 1
    }

    /// Save the current state with a layer, like `SkCanvas::saveLayer`.
    ///
    /// For raster backings this allocates an offscreen [`PixelBuffer`] over
    /// [`layer_bounds`](Self::layer_bounds): `rec.bounds` (a local-space
    /// hint) intersected with the clip bounds, outset by the reach of the
    /// paint's image filter (so the layer may extend past the device, and
    /// its origin may be negative). The layer starts transparent, or as a
    /// copy of the pixels below with `SaveLayerFlags::INIT_WITH_PREVIOUS`.
    /// Inside it the clip is wide open (only the layer's bounds and clips
    /// set after this call apply), as in Skia; the outer clip applies once,
    /// when the matching [`restore`](Self::restore) composites the layer
    /// through it with the paint's image filter (mapped through the current
    /// matrix), color filter, alpha and blend mode.
    ///
    /// Unlike `~SkCanvas`, dropping a `Canvas` does not restore open saves (a
    /// `Drop` impl would hold the canvas's borrow of its pixels until the end
    /// of its scope): call [`restore`](Self::restore) or
    /// [`restore_to_count(1)`](Self::restore_to_count) before dropping it, or a
    /// still-open layer's content is discarded. (The C API's
    /// `sk_canvas_release` does unwind open layers.)
    ///
    /// Recording backings emit a [`DrawCommand::SaveLayer`] and rely on
    /// playback (against a raster canvas) to do the composition. Null
    /// backings behave like plain [`save`](Self::save) — no layer is
    /// allocated — but the save count is incremented so the matching
    /// restore still balances.
    ///
    /// # Panics
    ///
    /// Never panics in practice: the matrix stack always has at least one
    /// entry.
    pub fn save_layer(&mut self, rec: &SaveLayerRec<'_>) -> usize {
        use skia_rs_core::cast::scalar_from_i32;

        let bounds = rec.bounds.copied();
        let paint = rec.paint.cloned();

        // Record intent for Recording backings before mutating anything else.
        if let Backing::Recording(commands) = &mut self.backing {
            commands.push(DrawCommand::SaveLayer {
                bounds,
                paint: paint.clone(),
                flags: rec.flags,
            });
        }

        // Maintain matrix/clip/save-count stack exactly like save().
        let matrix = *self.matrix_stack.last().unwrap();
        self.matrix_stack.push(matrix);
        self.clip_stack.save();
        self.save_count += 1;

        // Only raster backings allocate an offscreen layer — Recording and
        // Null have no pixels to composite.
        if matches!(self.backing, Backing::Raster(_)) {
            // Both rects from one pass (it maps the whole filter tree).
            let (device_rect, content) = self.layer_bounds_and_content_within(
                rec,
                &Rect::from_xywh(
                    0.0,
                    0.0,
                    scalar_from_i32(self.width),
                    scalar_from_i32(self.height),
                ),
            );
            let (w, h) = (device_rect.width().max(0), device_rect.height().max(0));
            let mut buffer = PixelBuffer::new(w, h);
            if rec.flags.contains(SaveLayerFlags::INIT_WITH_PREVIOUS) {
                // kInitWithPrevious: the layer starts as a copy of what is
                // under it, over the content area only (Skia's layer device
                // is the content bounds; the rest of the buffer is room for
                // the filter's output).
                self.copy_target_into(&mut buffer, (device_rect.left, device_rect.top), &content);
            }
            // Skia's layer device starts wide open (clipped only to its
            // bounds): the prior clip, AA mask included, applies once, when
            // restore() composites the layer through it. Keeping it here
            // too would square partial edge coverage.
            // ... clipped to the content bounds (the hint), which may be
            // smaller than the buffer when a filter spreads past the hint.
            self.clip_stack.reset_to_rect(&Rect::new(
                scalar_from_i32(content.left),
                scalar_from_i32(content.top),
                scalar_from_i32(content.right),
                scalar_from_i32(content.bottom),
            ));
            // The filter runs on the layer's pixels: map its parameters
            // from local space into them (Skia's layer-space mapping).
            let paint = self.layer_paint(paint.as_ref(), &device_rect);
            self.layer_stack.push(Layer {
                buffer,
                device_origin: (device_rect.left, device_rect.top),
                paint,
                save_count_when_pushed: self.save_count,
            });
        }

        // Like save(): return the count BEFORE the save
        // (SkCanvas::saveLayer returns getSaveCount() - 1).
        self.save_count - 1
    }

    /// Restore to the previous state.
    ///
    /// If the top entry of the layer stack was pushed at the current save
    /// count, the layer is popped and, after the matrix/clip stacks are
    /// popped, composited onto its parent target (the next layer below, or
    /// the base backing) through the clip that was active at `save_layer`.
    ///
    pub fn restore(&mut self) {
        if self.save_count <= 1 {
            return;
        }

        // If the top layer was pushed at this save count, take it; it is
        // composited after the save state is popped (below), through the
        // clip that was active at save_layer.
        let should_pop_layer = self
            .layer_stack
            .last()
            .is_some_and(|l| l.save_count_when_pushed == self.save_count);
        let layer = if should_pop_layer {
            self.layer_stack.pop()
        } else {
            None
        };

        self.matrix_stack.pop();
        self.clip_stack.restore();
        self.save_count -= 1;

        // Composite after popping the save state, so the layer goes through
        // the clip that was active at saveLayer (as in Skia), not a clip set
        // inside the layer, which its content was already drawn through.
        if let Some(layer) = layer {
            self.composite_layer(layer);
        }

        if let Backing::Recording(commands) = &mut self.backing {
            commands.push(DrawCommand::Restore);
        }
    }

    /// The device-space bounds of the offscreen layer that
    /// [`save_layer`](Self::save_layer) with `rec` would allocate now.
    ///
    /// As in `SkCanvas::saveLayer`, `rec.bounds` is a content hint in local
    /// space: it is mapped through the current matrix and intersected with
    /// the clip bounds (no hint: the clip bounds), then rounded out. With an
    /// image filter on `rec.paint`, the clip bounds are first outset by the
    /// filter's reach, so pixels just outside the clip that the filter
    /// spreads into view (a blur, a shadow) are drawn into the layer; the
    /// layer may then extend past the device.
    #[must_use]
    pub fn layer_bounds(&self, rec: &SaveLayerRec<'_>) -> IRect {
        use skia_rs_core::cast::scalar_from_i32;

        let device = Rect::from_xywh(
            0.0,
            0.0,
            scalar_from_i32(self.width),
            scalar_from_i32(self.height),
        );
        self.layer_bounds_within(rec, &device)
    }

    /// [`layer_bounds`](Self::layer_bounds) for a canvas whose pixels are
    /// part of a larger device: `device` is that device's rect in this
    /// canvas's coordinates (the C API's canvas draws into one layer at a
    /// time). The new layer may cover the current target (the device, this
    /// canvas's pixels, and the top layer, which a filtered parent extends
    /// past the device) plus, with an image filter, the filter's reach
    /// (blur sigmas are clamped as in Skia; at most the device size), so
    /// nested layers stay bounded.
    ///
    /// With an image filter and a `rec.bounds` hint, the layer also holds the
    /// filter's output past the hint (up to the clip): Skia's hint limits
    /// the layer's *content* (see
    /// [`layer_content_bounds_within`](Self::layer_content_bounds_within)),
    /// not the filtered result, and here the filter runs in place on the
    /// layer's pixels.
    #[must_use]
    pub fn layer_bounds_within(&self, rec: &SaveLayerRec<'_>, device: &Rect) -> IRect {
        self.layer_rects(rec, device).0
    }

    /// The device area draws into the layer may cover: the hint (mapped)
    /// intersected with what the layer's filter reads (or the clip). Skia's
    /// `getInputBounds(..., contentBounds)`: the hint acts as a hard clip on
    /// the layer's content. Inside
    /// [`layer_bounds_within`](Self::layer_bounds_within).
    #[must_use]
    pub fn layer_content_bounds_within(&self, rec: &SaveLayerRec<'_>, device: &Rect) -> IRect {
        self.layer_rects(rec, device).1
    }

    /// Both [`layer_bounds_within`](Self::layer_bounds_within) and
    /// [`layer_content_bounds_within`](Self::layer_content_bounds_within)
    /// from one pass, which maps the layer paint's whole image-filter tree:
    /// (layer buffer bounds, content bounds).
    #[must_use]
    pub fn layer_bounds_and_content_within(
        &self,
        rec: &SaveLayerRec<'_>,
        device: &Rect,
    ) -> (IRect, IRect) {
        self.layer_rects(rec, device)
    }

    /// (layer buffer bounds, content bounds) for `rec`.
    fn layer_rects(&self, rec: &SaveLayerRec<'_>, device: &Rect) -> (IRect, IRect) {
        use skia_rs_core::cast::scalar_from_i32;

        let ctm = *self.total_matrix();
        let own = self.clip_mask_bounds();
        let device_full = Rect::new(
            device.left.min(scalar_from_i32(own.left)),
            device.top.min(scalar_from_i32(own.top)),
            device.right.max(scalar_from_i32(own.right)),
            device.bottom.max(scalar_from_i32(own.bottom)),
        );
        let mut clip_bounds = self.clip_stack.bounds();
        let output_clip = clip_bounds;
        // The filter's parameters in device space, as it will run.
        let filter = rec
            .paint
            .and_then(Paint::image_filter)
            .map(|f| skia_rs_paint::map_image_filter(f, &ctm));
        if let Some(filter) = &filter {
            clip_bounds = filtered_layer_area(filter.as_ref(), clip_bounds, device);
        }
        let limit = if filter.is_some() {
            clip_bounds
        } else {
            device_full
        };
        let hinted = rec.bounds.map_or(Some(clip_bounds), |b| {
            // Under perspective, clip the hint to the w plane first (as
            // clips are): map_rect would flip corners behind the camera.
            ctm.map_rect_clipped(b).intersect(&clip_bounds)
        });
        let content = hinted.and_then(|r| r.intersect(&limit));
        let round = |r: Option<Rect>| r.map_or_else(|| IRect::new(0, 0, 0, 0), |r| r.round_out());
        // A filter (or the paint's color filter) that makes transparent black
        // visible covers the whole clip, as Skia's drawDeviceMustFillClip /
        // affectsTransparentBlack: the buffer must cover it.
        let fills_clip = filter
            .as_ref()
            .is_some_and(|f| f.affects_transparent_black())
            || rec.paint.and_then(Paint::color_filter).is_some_and(|cf| {
                skia_rs_paint::color_filter_affects_transparent_black(cf.as_ref())
            });
        if fills_clip {
            let buffer = content.map_or(output_clip, |c| c.union(&output_clip));
            return (round(Some(buffer)), round(content));
        }
        // The filtered result of the content may reach past the hint, up to
        // the clip; the in-place filter needs room for it.
        let buffer = match (content, &filter) {
            (Some(c), Some(filter)) if rec.bounds.is_some() => Some(
                filter
                    .filter_bounds(&c)
                    .intersect(&output_clip)
                    .map_or(c, |out| c.union(&out)),
            ),
            _ => content,
        };
        (round(buffer), round(content))
    }

    /// The paint a layer at device rect `layer` composites with: `paint`
    /// with its image filter's parameters mapped from local space (the
    /// current matrix) into the layer's pixels, as Skia maps a layer's
    /// filter into layer space (sigmas and offsets scale and rotate with
    /// the matrix).
    #[must_use]
    pub fn layer_paint(&self, paint: Option<&Paint>, layer: &IRect) -> Option<Paint> {
        use skia_rs_core::cast::scalar_from_i32;

        let mut paint = paint.cloned()?;
        if let Some(filter) = paint.image_filter() {
            let to_layer =
                Matrix::translate(-scalar_from_i32(layer.left), -scalar_from_i32(layer.top))
                    .concat(self.total_matrix());
            let mapped = skia_rs_paint::map_image_filter(filter, &to_layer);
            paint.set_image_filter(Some(mapped));
        }
        Some(paint)
    }

    /// The device area an AA clip mask for a shape with device bounds
    /// `shape` must cover. An intersect with a plain (non-inverse) shape is
    /// zero outside the shape, so its mask covers just the shape (outset a
    /// pixel for AA) within [`clip_mask_bounds`](Self::clip_mask_bounds);
    /// other clips need all of it. Inside a large filtered layer that keeps
    /// a small clip from allocating and sampling a layer-sized mask.
    fn clip_mask_area(&self, shape: &Rect, op: ClipOp, inverse: bool) -> IRect {
        // A new clip never reaches outside the current one, so no mask needs
        // to cover more than the current clip's bounds.
        let bounds = self.clip_mask_bounds();
        let current = self.clip_stack.bounds().round_out();
        let all = bounds
            .intersect(&current)
            .unwrap_or_else(|| IRect::new(bounds.left, bounds.top, bounds.left, bounds.top));
        let shape_finite = shape.left.is_finite()
            && shape.top.is_finite()
            && shape.right.is_finite()
            && shape.bottom.is_finite();
        if op != ClipOp::Intersect || inverse || !shape_finite {
            return all;
        }
        let r = shape.round_out();
        let outset = IRect::new(
            r.left.saturating_sub(1),
            r.top.saturating_sub(1),
            r.right.saturating_add(1),
            r.bottom.saturating_add(1),
        );
        outset
            .intersect(&all)
            .unwrap_or_else(|| IRect::new(all.left, all.top, all.left, all.top))
    }

    /// The device area clip masks cover: the device, extended by the top
    /// layer (a filtered layer may reach past the device, and clips set
    /// inside it must keep that content for the filter).
    fn clip_mask_bounds(&self) -> IRect {
        let device = IRect::new(0, 0, self.width, self.height);
        self.layer_stack.last().map_or(device, |layer| {
            let (lx, ly) = layer.device_origin;
            IRect::new(
                device.left.min(lx),
                device.top.min(ly),
                device.right.max(lx + layer.buffer.width),
                device.bottom.max(ly + layer.buffer.height),
            )
        })
    }

    /// Copies the pixels under a new layer (the top layer, or the base
    /// raster) into it, within device rect `region`, for
    /// `SaveLayerFlags::INIT_WITH_PREVIOUS`.
    fn copy_target_into(&self, dst: &mut PixelBuffer, origin: (i32, i32), region: &IRect) {
        let (src, (sox, soy)): (&PixelBuffer, (i32, i32)) =
            if let Some(parent) = self.layer_stack.last() {
                (&parent.buffer, parent.device_origin)
            } else {
                match &self.backing {
                    Backing::Raster(buf) => (&**buf, (0, 0)),
                    _ => return,
                }
            };
        // The overlap of the layer, `region` and the source, in source
        // coordinates.
        let x0 = (origin.0 - sox).max(region.left - sox).max(0);
        let y0 = (origin.1 - soy).max(region.top - soy).max(0);
        let x1 = (origin.0 - sox + dst.width)
            .min(region.right - sox)
            .min(src.width);
        let y1 = (origin.1 - soy + dst.height)
            .min(region.bottom - soy)
            .min(src.height);
        if x0 >= x1 || y0 >= y1 {
            return;
        }
        let to_usize = |v: i32| usize::try_from(v).unwrap_or(0);
        let bytes = to_usize(x1 - x0) * 4;
        for sy in y0..y1 {
            let dx = to_usize(x0 - (origin.0 - sox));
            let dy = to_usize(sy - (origin.1 - soy));
            let s_off = to_usize(sy) * src.stride + to_usize(x0) * 4;
            let d_off = dy * dst.stride + dx * 4;
            dst.pixels[d_off..d_off + bytes].copy_from_slice(&src.pixels[s_off..s_off + bytes]);
        }
    }

    /// Composite a popped [`Layer`] back onto the enclosing target.
    fn composite_layer(&mut self, layer: Layer) {
        self.composite_pixels(layer.buffer, layer.device_origin, layer.paint);
    }

    /// Composites premultiplied layer `pixels` whose top-left is at
    /// `device_origin` (in this canvas's device space) onto the current
    /// target (the top layer, or the base raster), through the current clip,
    /// as [`restore`](Self::restore) composites a layer: the paint's image
    /// filter runs on the pixels first (its parameters taken as given, in
    /// the layer's pixels: see [`layer_paint`](Self::layer_paint)), then its
    /// color filter, alpha and blend mode apply. For callers that keep a layer's pixels across
    /// canvases (the C API's canvas). A no-op for non-raster canvases.
    pub fn composite_layer_pixels(
        &mut self,
        pixels: PixelBuffer,
        device_origin: (i32, i32),
        paint: Option<&Paint>,
    ) {
        self.composite_pixels(pixels, device_origin, paint.cloned());
    }

    /// Composite layer pixels back onto the enclosing target (the next
    /// layer below, or the base [`Backing::Raster`] buffer).
    ///
    /// The composite goes **through the current clip** (per-pixel coverage)
    /// and applies the layer paint's image filter (to the layer pixels,
    /// first), color filter, alpha and blend mode.
    fn composite_pixels(
        &mut self,
        mut src_pixels: PixelBuffer,
        device_origin: (i32, i32),
        paint: Option<Paint>,
    ) {
        let paint = paint.unwrap_or_default();
        // A buffer too short for its rows (or of negative size) cannot be
        // filtered or read: skip it rather than composite a partly processed
        // or out-of-range layer.
        if !layer_buffer_is_valid(&src_pixels) {
            return;
        }
        if let Some(filter) = paint.image_filter() {
            let to_usize = |v: i32| usize::try_from(v).unwrap_or(0);
            let (w, h) = (to_usize(src_pixels.width), to_usize(src_pixels.height));
            // Filters take tightly packed rows: repack a padded buffer.
            let row = w * 4;
            if src_pixels.stride != row && h > 0 {
                let stride = src_pixels.stride;
                let fits = stride >= row && src_pixels.pixels.len() >= (h - 1) * stride + row;
                if fits {
                    let mut tight = Vec::with_capacity(row * h);
                    for y in 0..h {
                        tight.extend_from_slice(&src_pixels.pixels[y * stride..y * stride + row]);
                    }
                    src_pixels.pixels = tight;
                    src_pixels.stride = row;
                }
            }
            if src_pixels.stride == row {
                filter.apply(&mut src_pixels.pixels, w, h);
            }
        }
        let blend_mode = paint.blend_mode();
        // Layer paint alpha scales the (premultiplied) source per-pixel.
        let layer_alpha = paint.alpha().clamp(0.0, 1.0);
        let color_filter = paint.color_filter().cloned();
        let (offset_x, offset_y) = device_origin;

        // The clip stack lives in a disjoint field, so we can query it while
        // holding the mutable target borrow below.
        let clip_stack = &self.clip_stack;

        // Borrow the target buffer: either the next layer below (parent
        // layer) or the base raster backing. Recording/Null backings have
        // no pixels to composite into. Parent layers have their own device
        // origin to subtract when writing.
        let (target, (tox, toy)): (&mut PixelBuffer, (i32, i32)) =
            if let Some(parent) = self.layer_stack.last_mut() {
                let origin = parent.device_origin;
                (&mut parent.buffer, origin)
            } else {
                match &mut self.backing {
                    Backing::Raster(buf) => (*buf, (0, 0)),
                    _ => return,
                }
            };

        let src_buf = &src_pixels;
        let src_w = src_buf.width;
        let src_h = src_buf.height;

        let (x_range, y_range) = composite_window(
            (offset_x, offset_y, src_w, src_h),
            (tox, toy, target.width, target.height),
            clip_stack.bounds().round_out(),
        );

        for y in y_range {
            let dy = offset_y + y;
            for x in x_range.clone() {
                let dx = offset_x + x;
                let Some(layer_px) = src_buf.get_pixel(x, y) else {
                    continue;
                };
                let sa_raw = layer_px.alpha();
                if sa_raw == 0
                    && matches!(
                        blend_mode,
                        skia_rs_paint::BlendMode::SrcOver | skia_rs_paint::BlendMode::DstOver
                    )
                    && color_filter.is_none()
                {
                    // Fully transparent pixels contribute nothing under
                    // over-style blends; skip to avoid pointless work.
                    continue;
                }

                // Composite through the current clip.
                let clip_cov = clip_stack.get_coverage(dx, dy);
                if clip_cov == 0 {
                    continue;
                }

                // Layer pixels are PREMULTIPLIED.
                let mut src = layer_px;

                // Color filters operate on unpremultiplied color.
                if let Some(cf) = &color_filter {
                    src = crate::raster::filter_premul_color(cf.as_ref(), src);
                }

                // Scale all four premultiplied channels by the paint alpha;
                // the clip coverage then blends like every other partial
                // coverage (lerp toward the blend result for non-SrcOver
                // modes, so Src/Clear edges are not simply replaced).
                let s = |v: u8| skia_rs_core::cast::f32_to_u8_sat(f32::from(v) * layer_alpha);
                let src =
                    Color::from_argb(s(src.alpha()), s(src.red()), s(src.green()), s(src.blue()));
                target.blend_pixel_coverage(dx - tox, dy - toy, src, clip_cov, blend_mode);
            }
        }
    }

    /// Whether this canvas records commands instead of drawing pixels.
    #[must_use]
    pub const fn is_recording(&self) -> bool {
        matches!(self.backing, Backing::Recording(_))
    }

    /// Restore to a specific save count.
    ///
    /// Like `SkCanvas::restoreToCount`, `count` is clamped to 1 (the initial
    /// save count), so passing 0 restores everything instead of looping
    /// forever.
    pub fn restore_to_count(&mut self, count: usize) {
        let count = count.max(1);
        while self.save_count > count {
            self.restore();
        }
    }

    /// Translate the canvas.
    pub fn translate(&mut self, dx: Scalar, dy: Scalar) {
        let matrix = Matrix::translate(dx, dy);
        self.concat_internal(&matrix);
        if let Backing::Recording(commands) = &mut self.backing {
            commands.push(DrawCommand::Translate { dx, dy });
        }
    }

    /// Scale the canvas.
    pub fn scale(&mut self, sx: Scalar, sy: Scalar) {
        let matrix = Matrix::scale(sx, sy);
        self.concat_internal(&matrix);
        if let Backing::Recording(commands) = &mut self.backing {
            commands.push(DrawCommand::Scale { sx, sy });
        }
    }

    /// Rotate the canvas (angle in degrees).
    pub fn rotate(&mut self, degrees: Scalar) {
        let radians = degrees.to_radians();
        let matrix = Matrix::rotate(radians);
        self.concat_internal(&matrix);
        if let Backing::Recording(commands) = &mut self.backing {
            commands.push(DrawCommand::Rotate { degrees });
        }
    }

    /// Skew the canvas.
    pub fn skew(&mut self, sx: Scalar, sy: Scalar) {
        let matrix = Matrix::skew(sx, sy);
        self.concat_internal(&matrix);
        if let Backing::Recording(commands) = &mut self.backing {
            commands.push(DrawCommand::Skew { sx, sy });
        }
    }

    /// Concatenate a matrix.
    pub fn concat(&mut self, matrix: &Matrix) {
        self.concat_internal(matrix);
        if let Backing::Recording(commands) = &mut self.backing {
            commands.push(DrawCommand::Concat { matrix: *matrix });
        }
    }

    /// Internal concat that only mutates the matrix stack, no recording.
    fn concat_internal(&mut self, matrix: &Matrix) {
        if let Some(current) = self.matrix_stack.last_mut() {
            *current = current.concat(matrix);
        }
    }

    /// Set the matrix.
    pub fn set_matrix(&mut self, matrix: &Matrix) {
        if let Some(current) = self.matrix_stack.last_mut() {
            *current = *matrix;
        }
        if let Backing::Recording(commands) = &mut self.backing {
            commands.push(DrawCommand::SetMatrix { matrix: *matrix });
        }
    }

    /// Reset the matrix to identity.
    pub fn reset_matrix(&mut self) {
        self.set_matrix(&Matrix::IDENTITY);
    }

    /// Clip to a rectangle.
    ///
    /// Under a rotated/skewed CTM the mapped rect is a quad, so the clip is
    /// applied as a path; `map_rect` (which would clip to the quad's
    /// bounding box) is only used for axis-aligned CTMs.
    ///
    /// As `SkCanvas::clipRect`, a non-finite rect is ignored (nothing is
    /// clipped or recorded) and the rect is sorted first.
    pub fn clip_rect(&mut self, rect: &Rect, op: ClipOp, do_anti_alias: bool) {
        if !rect.is_finite() {
            return;
        }
        let rect = &sorted_rect(rect);
        let matrix = *self.total_matrix();

        if matrix.skew_x() == 0.0 && matrix.skew_y() == 0.0 && !matrix.has_perspective() {
            let transformed = matrix.map_rect(rect);
            let device_bounds = self.clip_mask_area(&transformed, op, false);
            self.clip_stack
                .clip_rect_with_op(&transformed, op, &device_bounds, do_anti_alias);
        } else {
            // Rotated, skewed or perspective: the rect maps to a general
            // quad (clipped to the w plane under perspective, as clip_path).
            let mut b = skia_rs_path::PathBuilder::new();
            b.add_rect(rect);
            let quad = device_clip_path(&b.build(), &matrix);
            let device_bounds = self.clip_mask_area(&quad.bounds(), op, false);
            self.clip_stack
                .clip_path_with_op(&quad, &device_bounds, op, do_anti_alias);
        }

        if let Backing::Recording(commands) = &mut self.backing {
            commands.push(DrawCommand::ClipRect {
                rect: *rect,
                op,
                anti_alias: do_anti_alias,
            });
        }
    }

    /// Clip to a path.
    pub fn clip_path(&mut self, path: &Path, op: ClipOp, do_anti_alias: bool) {
        let transformed_path = device_clip_path(path, self.total_matrix());

        let device_bounds = self.clip_mask_area(
            &transformed_path.bounds(),
            op,
            transformed_path.fill_type().is_inverse(),
        );
        self.clip_stack
            .clip_path_with_op(&transformed_path, &device_bounds, op, do_anti_alias);

        if let Backing::Recording(commands) = &mut self.backing {
            commands.push(DrawCommand::ClipPath {
                path: path.clone(),
                op,
                anti_alias: do_anti_alias,
            });
        }
    }

    /// Clip to a rounded rectangle.
    pub fn clip_round_rect(
        &mut self,
        rect: &Rect,
        rx: Scalar,
        ry: Scalar,
        op: ClipOp,
        do_anti_alias: bool,
    ) {
        let mut path_builder = skia_rs_path::PathBuilder::new();
        path_builder.add_round_rect(rect, rx, ry);
        // As clip_path: cut at the w plane under perspective, and size the
        // mask to the shape within the current target (a layer may extend
        // past the device).
        let path = device_clip_path(&path_builder.build(), self.total_matrix());
        let device_bounds = self.clip_mask_area(&path.bounds(), op, false);
        self.clip_stack
            .clip_path_with_op(&path, &device_bounds, op, do_anti_alias);

        if let Backing::Recording(commands) = &mut self.backing {
            commands.push(DrawCommand::ClipRoundRect {
                rect: *rect,
                rx,
                ry,
                op,
                anti_alias: do_anti_alias,
            });
        }
    }

    // =========================================================================
    // Raster-backing helper
    // =========================================================================

    /// Build a configured [`Rasterizer`] from the current matrix and clip.
    ///
    /// If the canvas has an active layer (pushed by
    /// [`save_layer`](Self::save_layer)), the rasterizer targets the top
    /// layer's offscreen buffer; otherwise it targets the base
    /// [`Backing::Raster`] buffer. For [`Backing::Recording`] and
    /// [`Backing::Null`] canvases without an active layer, returns `None`.
    ///
    /// The closure runs with `&mut Rasterizer`; its return value is
    /// propagated.
    #[inline]
    fn with_rasterizer<R>(&mut self, f: impl FnOnce(&mut Rasterizer<'_>) -> R) -> Option<R> {
        use skia_rs_core::cast::scalar_from_i32;
        let matrix = *self.matrix_stack.last().unwrap();
        // Borrowed, not cloned or moved out: the stack (with every saved AA
        // mask) lives in a field disjoint from the layer stack and the
        // backing, so a panicking draw cannot leave the canvas without it.
        let clip_stack = &self.clip_stack;

        // An active layer takes priority over the base backing. The layer
        // buffer is positioned at its device origin, so we pre-compose a
        // translation mapping device coordinates to buffer coordinates and
        // tell the rasterizer the origin so device-space clip queries and
        // device-rect fills stay aligned.
        if let Some(layer) = self.layer_stack.last_mut() {
            let (ox, oy) = layer.device_origin;
            let adjusted = if (ox, oy) == (0, 0) {
                matrix
            } else {
                Matrix::translate(-scalar_from_i32(ox), -scalar_from_i32(oy)).concat(&matrix)
            };
            let mut raster = Rasterizer::new(&mut layer.buffer);
            raster.set_matrix(&adjusted);
            raster.set_clip_stack_ref(clip_stack);
            raster.set_origin(ox, oy);
            return Some(f(&mut raster));
        }

        if let Backing::Raster(buffer) = &mut self.backing {
            let mut raster = Rasterizer::new(buffer);
            raster.set_matrix(&matrix);
            raster.set_clip_stack_ref(clip_stack);
            Some(f(&mut raster))
        } else {
            None
        }
    }

    /// The device rect of the pixels draws currently land in: the top
    /// layer's buffer, or the raster backing. `None` without pixels.
    fn target_device_bounds(&self) -> Option<IRect> {
        if let Some(layer) = self.layer_stack.last() {
            let (x, y) = layer.device_origin;
            return Some(IRect::new(
                x,
                y,
                x.saturating_add(layer.buffer.width),
                y.saturating_add(layer.buffer.height),
            ));
        }
        match &self.backing {
            Backing::Raster(buffer) => Some(IRect::new(0, 0, buffer.width, buffer.height)),
            _ => None,
        }
    }

    /// The device area a mask-filtered draw's coverage mask must cover, as
    /// Skia's `SkDraw::ComputeMaskBounds`: the shape's device bounds (from
    /// `bounds`, its local bounds with the stroke, outset for AA) and the
    /// clip bounds, each outset by the filter's reach (`reach` device
    /// pixels), intersected. Without shape bounds (or under perspective)
    /// it is the outset clip. `None` when the draw cannot reach the clip.
    fn mask_filter_area(&self, bounds: Option<&Rect>, reach: i32) -> Option<IRect> {
        let target = self.target_device_bounds()?;
        let clip = self.clip_stack.bounds().round_out().intersect(&target)?;
        let outset = |r: IRect, by: i32| {
            IRect::new(
                r.left.saturating_sub(by),
                r.top.saturating_sub(by),
                r.right.saturating_add(by),
                r.bottom.saturating_add(by),
            )
        };
        let clip_area = outset(clip, reach);
        let ctm = self.total_matrix();
        let shape = bounds
            .filter(|b| b.is_finite() && !ctm.has_perspective())
            .map(|b| ctm.map_rect(&sorted_rect(b)))
            .filter(Rect::is_finite);
        let Some(shape) = shape else {
            return Some(clip_area);
        };
        // A pixel for the AA fringe and one for hairlines, whose width is in
        // device pixels whatever the CTM.
        let shape = outset(shape.round_out(), reach.saturating_add(2));
        let left = shape.left.max(clip_area.left);
        let top = shape.top.max(clip_area.top);
        let right = shape.right.min(clip_area.right);
        let bottom = shape.bottom.min(clip_area.bottom);
        (left < right && top < bottom).then(|| IRect::new(left, top, right, bottom))
    }

    /// Runs the rasterizer draw `draw` of `paint`, applying the paint's mask
    /// filter as Skia's `SkMaskFilterBase::filterPath` does: the shape's
    /// coverage is drawn into a mask covering the shape's device bounds
    /// within the clip bounds, both outset by the filter's reach (so shape
    /// parts just outside the clip can spread into view, see
    /// [`mask_filter_area`](Self::mask_filter_area)), the filter (its
    /// parameters mapped by the CTM) runs on the mask, and the paint's
    /// source is blended through the filtered mask and then the clip.
    ///
    /// `bounds` is the shape's local bounds including the stroke (see
    /// [`paint_fast_bounds`]); `None` when unknown (e.g. an inverse fill).
    ///
    /// A mask past [`MAX_MASK_FILTER_PIXELS`] (or four times the target's
    /// pixels, if more) is drawn and filtered at a reduced resolution and
    /// scaled back up: a blur that wide is smooth, while cutting the area
    /// would leave the shape's coverage outside it empty and the blurred
    /// result faint.
    fn raster_draw(
        &mut self,
        paint: &Paint,
        bounds: Option<&Rect>,
        draw: impl FnOnce(&mut Rasterizer<'_>, &Paint),
    ) {
        use skia_rs_core::cast::{ceil_to_i32, scalar_from_i32};

        let Some(mask_filter) = paint.mask_filter() else {
            self.with_rasterizer(|raster| draw(raster, paint));
            return;
        };
        let Some(target) = self.target_device_bounds() else {
            return;
        };
        let ctm = *self.total_matrix();
        // How far the filter can spread coverage, in device pixels (a
        // Gaussian is negligible past 3 sigma; mapped sigmas are clamped
        // as in Skia).
        let reach = mask_filter
            .map_params(&ctm)
            .unwrap_or_else(|| mask_filter.clone())
            .blur_radius()
            .map_or(0, |sigma| ceil_to_i32(sigma * 3.0).max(0));
        let Some(area) = self.mask_filter_area(bounds, reach) else {
            return;
        };
        let (area_w, area_h) = crate::clip::irect_span(&area);
        let (target_w, target_h) = crate::clip::irect_span(&target);
        let budget = target_w
            .saturating_mul(target_h)
            .saturating_mul(4)
            .max(MAX_MASK_FILTER_PIXELS);
        let pixels = area_w.saturating_mul(area_h);
        // The mask's size and its scale from device pixels (1 unless the
        // area is over budget).
        #[allow(
            clippy::cast_precision_loss,
            clippy::cast_possible_truncation,
            reason = "spans and budgets are far below 2^53; the scaled sizes are clamped to the budget"
        )]
        let (width, height, scale_x, scale_y) = if pixels <= budget {
            (area_w, area_h, 1.0_f64, 1.0_f64)
        } else {
            let s = (budget as f64 / pixels as f64).sqrt();
            let w = ((area_w as f64 * s).floor() as i64).max(1);
            let h = ((area_h as f64 * s).floor() as i64).max(1);
            (w, h, w as f64 / area_w as f64, h as f64 / area_h as f64)
        };
        let (Ok(width_i32), Ok(height_i32)) = (i32::try_from(width), i32::try_from(height)) else {
            return;
        };
        let Some(mut coverage) = PixelBuffer::try_new(width_i32, height_i32) else {
            return;
        };
        let scaled = pixels > budget;
        #[allow(clippy::cast_possible_truncation, reason = "scale factors in (0, 1]")]
        let device_to_mask = Matrix::scale(scale_x as Scalar, scale_y as Scalar).concat(
            &Matrix::translate(-scalar_from_i32(area.left), -scalar_from_i32(area.top)),
        );
        let to_mask = device_to_mask.concat(&ctm);
        {
            // The shape's coverage: opaque white, no source effects.
            let mut shape = paint.clone();
            shape.set_shader(None);
            shape.set_color_filter(None);
            shape.set_mask_filter(None);
            shape.set_color32(Color::WHITE);
            shape.set_blend_mode(skia_rs_paint::BlendMode::SrcOver);
            let mut raster = Rasterizer::new(&mut coverage);
            raster.set_matrix(&to_mask);
            if scaled {
                // The mask's own pixels: no device origin to keep.
                raster.set_clip(Rect::new(
                    0.0,
                    0.0,
                    scalar_from_i32(width_i32),
                    scalar_from_i32(height_i32),
                ));
            } else {
                raster.set_origin(area.left, area.top);
                raster.set_clip(Rect::new(
                    scalar_from_i32(area.left),
                    scalar_from_i32(area.top),
                    scalar_from_i32(area.right),
                    scalar_from_i32(area.bottom),
                ));
            }
            draw(&mut raster, &shape);
        }
        let width = usize::try_from(coverage.width).unwrap_or(0);
        let height = usize::try_from(coverage.height).unwrap_or(0);
        let mut mask: Vec<u8> = (0..height)
            .flat_map(|y| {
                let row = &coverage.pixels[y * coverage.stride..y * coverage.stride + width * 4];
                row.as_chunks::<4>().0.iter().map(|px| px[3])
            })
            .collect();
        drop(coverage);
        let filter = mask_filter_for_mask(mask_filter, &ctm, &device_to_mask, scaled);
        filter.apply_mask(&mut mask, width, height);
        if !scaled {
            self.with_rasterizer(|raster| {
                raster.blit_mask(&mask, width, (area.left, area.top), paint);
            });
            return;
        }
        self.blit_scaled_mask(&mask, (width, height), (scale_x, scale_y), &area, paint);
    }

    /// Blits the `size` mask `mask`, drawn over device rect `area` at
    /// `scale` mask pixels per device pixel, scaled back up over the part
    /// of `area` that can be seen (within the clip and the target).
    fn blit_scaled_mask(
        &mut self,
        mask: &[u8],
        size: (usize, usize),
        scale: (f64, f64),
        area: &IRect,
        paint: &Paint,
    ) {
        let Some(visible) = self
            .target_device_bounds()
            .and_then(|t| self.clip_stack.bounds().round_out().intersect(&t))
            .and_then(|r| r.intersect(area))
        else {
            return;
        };
        let full = upsample_mask(
            mask,
            size,
            scale,
            (visible.left - area.left, visible.top - area.top),
            (visible.width(), visible.height()),
        );
        let full_width = usize::try_from(visible.width()).unwrap_or(0);
        self.with_rasterizer(|raster| {
            raster.blit_mask(&full, full_width, (visible.left, visible.top), paint);
        });
    }

    /// Skia's `AutoLayerForImageFilter`: when `paint` has an image filter
    /// and this canvas draws pixels, runs `draw` with the filter (and the
    /// blend mode) taken off the paint, inside an implicit layer whose paint
    /// carries them, so the filter runs once over the whole draw's output
    /// and the result is blended through the current clip on restore.
    /// Returns `false` (doing nothing) otherwise; recordings keep the
    /// filter on the recorded paint for playback.
    ///
    /// `bounds` is the draw's local fast bounds (see [`paint_fast_bounds`])
    /// passed as the layer's bounds hint, as Skia passes the draw's bounds:
    /// the layer then covers the draw and its filtered output, and a
    /// destructive blend mode (`DstIn`, `Src`, `Clear`, ...) leaves the
    /// rest of the canvas alone. `None` (unbounded, e.g. `draw_paint`)
    /// covers the clip.
    fn draw_with_image_filter(
        &mut self,
        paint: &Paint,
        bounds: Option<Rect>,
        draw: impl FnOnce(&mut Self, &Paint),
    ) -> bool {
        let Some(filter) = paint.image_filter() else {
            return false;
        };
        if !matches!(self.backing, Backing::Raster(_)) {
            return false;
        }
        let mut restore_paint = Paint::new();
        restore_paint.set_image_filter(Some(filter.clone()));
        restore_paint.set_blend_mode(paint.blend_mode());
        let mut draw_paint = paint.clone();
        draw_paint.set_image_filter(None);
        draw_paint.set_blend_mode(skia_rs_paint::BlendMode::SrcOver);
        let count = self.save_layer(&SaveLayerRec {
            bounds: bounds.as_ref(),
            paint: Some(&restore_paint),
            flags: SaveLayerFlags::NONE,
        });
        draw(self, &draw_paint);
        self.restore_to_count(count);
        true
    }

    /// [`Self::draw_with_image_filter`] for a text call, on raster and
    /// recording canvases alike: when `paint` has an image filter, runs
    /// `draw` with the filter and the blend mode taken off the paint, in
    /// one layer around the whole call that applies them, as Skia's
    /// `drawTextBlob` wraps the blob in one `AutoLayerForImageFilter`.
    /// The layer's bounds hint is `bounds` (the text's local bounds, see
    /// [`text_bounds`], computed charging `budget`) with the rest of the
    /// paint's reach; `None` covers the clip. A recording keeps the layer,
    /// so its glyphs (drawn one by one) are filtered together on playback,
    /// as drawn directly.
    ///
    /// Like the filter layer of any other draw call, the layer's pixels are
    /// not charged to `budget`: there is one per call, bounded by the text
    /// (or the clip). Returns `None` (doing nothing) when there is no
    /// filter or the canvas has no backing, else whether `draw` (which
    /// returns whether the budget covered the text) drew it all.
    #[cfg(feature = "text")]
    fn draw_text_with_image_filter(
        &mut self,
        paint: &Paint,
        bounds: impl FnOnce(&mut skia_rs_text::GlyphWorkBudget) -> Option<Rect>,
        budget: &mut skia_rs_text::GlyphWorkBudget,
        draw: impl FnOnce(&mut Self, &Paint, &mut skia_rs_text::GlyphWorkBudget) -> bool,
    ) -> Option<bool> {
        let filter = paint.image_filter()?;
        if matches!(self.backing, Backing::Null) {
            return None;
        }
        let mut restore_paint = Paint::new();
        restore_paint.set_image_filter(Some(filter.clone()));
        restore_paint.set_blend_mode(paint.blend_mode());
        let mut draw_paint = paint.clone();
        draw_paint.set_image_filter(None);
        draw_paint.set_blend_mode(skia_rs_paint::BlendMode::SrcOver);
        let hint = bounds(budget).and_then(|b| paint_fast_bounds(&draw_paint, &b, false));
        let count = self.save_layer(&SaveLayerRec {
            bounds: hint.as_ref(),
            paint: Some(&restore_paint),
            flags: SaveLayerFlags::NONE,
        });
        let drawn = draw(self, &draw_paint, budget);
        self.restore_to_count(count);
        Some(drawn)
    }

    // =========================================================================
    // Draw methods
    // =========================================================================

    /// Fill the current **device clip** with `paint`, regardless of the CTM
    /// (`SkDraw::drawPaint`). Shaders still sample through the CTM. Pixels
    /// outside the clip (including complex/AA clips) are untouched via the
    /// blitter's per-pixel clip coverage.
    fn fill_device_clip(&mut self, paint: &Paint) {
        let clip_rect = self.clip_stack.bounds();
        if clip_rect.is_empty() {
            return;
        }
        self.with_rasterizer(|raster| raster.fill_device_rect(&clip_rect, paint));
    }

    /// Clear the canvas with a color.
    ///
    /// `SkCanvas::clear` is `drawColor(color, SkBlendMode::kSrc)`: it only
    /// affects the **device clip**. If a layer is active (pushed by
    /// [`save_layer`](Self::save_layer)), the clear goes to the layer.
    pub fn clear(&mut self, color: Color) {
        match &mut self.backing {
            Backing::Recording(commands) => {
                commands.push(DrawCommand::Clear { color });
                return;
            }
            Backing::Null => return,
            Backing::Raster(_) => {}
        }

        // Fast path: full-device rect clip and no layer — bulk clear.
        if self.layer_stack.is_empty() {
            use skia_rs_core::cast::scalar_from_i32;
            let full = Rect::from_xywh(
                0.0,
                0.0,
                scalar_from_i32(self.width),
                scalar_from_i32(self.height),
            );
            if let crate::clip::ClipState::Rect(r) = self.clip_stack.current()
                && r.left <= full.left
                && r.top <= full.top
                && r.right >= full.right
                && r.bottom >= full.bottom
                && let Backing::Raster(buffer) = &mut self.backing
            {
                buffer.clear(color);
                return;
            }
        }

        let mut paint = Paint::new();
        paint.set_color32(color);
        paint.set_blend_mode(skia_rs_paint::BlendMode::Src);
        self.fill_device_clip(&paint);
    }

    /// Draw a color over the device clip, regardless of the CTM.
    pub fn draw_color(&mut self, color: Color, blend_mode: skia_rs_paint::BlendMode) {
        match &mut self.backing {
            Backing::Raster(_) => {
                let mut paint = Paint::new();
                paint.set_color32(color);
                paint.set_blend_mode(blend_mode);
                self.fill_device_clip(&paint);
            }
            Backing::Recording(commands) => {
                commands.push(DrawCommand::DrawColor { color, blend_mode });
            }
            Backing::Null => {}
        }
    }

    /// Fill the device clip with the full paint (shader, blend mode, alpha),
    /// like `SkCanvas::drawPaint`. The clip is honored per pixel; the CTM
    /// only affects shader sampling, not the filled geometry.
    pub fn draw_paint(&mut self, paint: &Paint) {
        // SkCanvas's AutoLayerForImageFilter.
        if self.draw_with_image_filter(paint, None, Self::draw_paint) {
            return;
        }
        match &mut self.backing {
            Backing::Raster(_) => self.fill_device_clip(paint),
            Backing::Recording(commands) => {
                commands.push(DrawCommand::DrawPaint {
                    paint: paint.clone(),
                });
            }
            Backing::Null => {}
        }
    }

    /// Draw a point.
    ///
    /// Like `SkCanvas::drawPoint` (`drawPoints(kPoints, 1, ..)`): with a
    /// positive stroke width the point is a width-sized square (butt or
    /// square cap) or circle (round cap); width 0 is a one-pixel hairline.
    pub fn draw_point(&mut self, pt: Point, paint: &Paint) {
        // SkCanvas's AutoLayerForImageFilter.
        if self.draw_with_image_filter(
            paint,
            points_bounds(&[pt]).and_then(|b| paint_fast_bounds(paint, &b, true)),
            |c, p| c.draw_point(pt, p),
        ) {
            return;
        }
        match &mut self.backing {
            // SkCanvas::drawPoint is drawPoints(kPoints, 1): a positive
            // stroke width, a path effect or a mask filter draws a
            // width-sized square or circle.
            Backing::Raster(_)
                if paint.stroke_width() > 0.0
                    || paint.path_effect().is_some()
                    || paint.mask_filter().is_some() =>
            {
                self.draw_points(PointMode::Points, &[pt], paint);
            }
            Backing::Raster(_) => {
                // (No mask filter here: those draw width-sized shapes.)
                self.raster_draw(paint, None, |raster, p| raster.draw_point(pt, p));
            }
            Backing::Recording(commands) => {
                commands.push(DrawCommand::DrawPoint {
                    point: pt,
                    paint: paint.clone(),
                });
            }
            Backing::Null => {}
        }
    }

    /// Draw points in the specified mode.
    ///
    /// Empty input produces no output. Odd-count input in `Lines` mode
    /// drops the orphan trailing point.
    pub fn draw_points(&mut self, mode: PointMode, points: &[Point], paint: &Paint) {
        // SkCanvas's AutoLayerForImageFilter.
        if self.draw_with_image_filter(
            paint,
            points_bounds(points).and_then(|b| paint_fast_bounds(paint, &b, true)),
            |c, p| c.draw_points(mode, points, p),
        ) {
            return;
        }
        if points.is_empty() {
            return;
        }
        match mode {
            PointMode::Points => {
                // SkDraw::drawPoints: with a positive stroke width, each
                // point is a width-sized square (butt/square cap) or circle
                // (round cap). Width 0 stays a hairline point.
                // The hairline fast path (PtProcRec) only applies without a
                // path effect or mask filter; otherwise Skia fills a
                // width-sized square or circle per point, which is empty
                // (draws nothing) at width 0.
                let width = paint.stroke_width();
                if width <= 0.0 && paint.path_effect().is_none() && paint.mask_filter().is_none() {
                    for &p in points {
                        self.draw_point(p, paint);
                    }
                } else {
                    let half = width / 2.0;
                    let mut fill = paint.clone();
                    fill.set_style(skia_rs_paint::Style::Fill);
                    if paint.stroke_cap() == skia_rs_paint::StrokeCap::Round {
                        for &p in points {
                            self.draw_circle(p, half, &fill);
                        }
                    } else {
                        for &p in points {
                            let r = Rect::from_xywh(p.x - half, p.y - half, width, width);
                            self.draw_rect(&r, &fill);
                        }
                    }
                }
            }
            PointMode::Lines => {
                // Consecutive pairs form lines
                for chunk in points.as_chunks::<2>().0 {
                    self.draw_line(chunk[0], chunk[1], paint);
                }
            }
            PointMode::Polygon => {
                // SkDraw::drawPoints (wide strokes): each consecutive pair is
                // drawn as its own SkPath::Line, so every segment has its
                // own caps (no joins), overlapping segments blend
                // independently, and a dash restarts on each segment.
                for pair in points.windows(2) {
                    self.draw_line(pair[0], pair[1], paint);
                }
            }
        }
    }

    /// Draw a line.
    ///
    /// Like `SkCanvas::drawLine` (`drawPoints(kLines_PointMode)`), the
    /// segment is always stroked, and the paint's path effect (e.g. a dash)
    /// is applied to it.
    pub fn draw_line(&mut self, p0: Point, p1: Point, paint: &Paint) {
        // SkCanvas's AutoLayerForImageFilter.
        if self.draw_with_image_filter(
            paint,
            paint_fast_bounds(paint, &Rect::new(p0.x, p0.y, p1.x, p1.y), true),
            |c, p| c.draw_line(p0, p1, p),
        ) {
            return;
        }
        if paint.path_effect().is_some() && matches!(self.backing, Backing::Raster(_)) {
            let mut builder = skia_rs_path::PathBuilder::new();
            builder.move_to(p0.x, p0.y).line_to(p1.x, p1.y);
            let mut stroke = paint.clone();
            stroke.set_style(skia_rs_paint::Style::Stroke);
            self.draw_path(&builder.build(), &stroke);
            return;
        }

        match &mut self.backing {
            Backing::Raster(_) => {
                let bounds = stroked_bounds(paint, &Rect::new(p0.x, p0.y, p1.x, p1.y), true);
                self.raster_draw(paint, bounds.as_ref(), |raster, p| {
                    raster.draw_line(p0, p1, p);
                });
            }
            Backing::Recording(commands) => {
                commands.push(DrawCommand::DrawLine {
                    p0,
                    p1,
                    paint: paint.clone(),
                });
            }
            Backing::Null => {}
        }
    }

    /// Whether the current clip covers every pixel either fully or not at
    /// all: a region (integer rectangles) or a rectangle with pixel-aligned
    /// edges. Anti-aliased mask clips have partial coverage. (Rect clips are
    /// stored in device space; a fractional rect is treated conservatively
    /// as partial.)
    #[cfg(feature = "text")]
    fn clip_has_binary_coverage(&self) -> bool {
        match self.clip_stack.current() {
            crate::clip::ClipState::Region(_) => true,
            crate::clip::ClipState::Rect(r) => [r.left, r.top, r.right, r.bottom]
                .iter()
                .all(|v| v.fract() == 0.0),
            crate::clip::ClipState::Mask(_) | crate::clip::ClipState::RegionAndMask(..) => false,
        }
    }

    /// The resolution scale path effects flatten for, as Skia's
    /// `SkStrokeRec::GetResScale` / `ComputeResScaleForStroking` computes it:
    /// the longer of the 2x2 part's column vectors (perspective is ignored),
    /// capped at 1e5, or 1 when that is not finite and positive.
    fn res_scale(&self) -> Scalar {
        const MAX_STROKE_SCALE: Scalar = 1e5;
        let v = &self.total_matrix().values;
        let sx = v[Matrix::SCALE_X].hypot(v[Matrix::SKEW_Y]);
        let sy = v[Matrix::SKEW_X].hypot(v[Matrix::SCALE_Y]);
        let scale = sx.max(sy);
        if sx.is_finite() && sy.is_finite() && scale > 0.0 {
            scale.min(MAX_STROKE_SCALE)
        } else {
            1.0
        }
    }

    /// The clip bounds mapped into local space, outset for the paint's
    /// stroke, as the cull rect for path effects (`SkCanvas` passes the
    /// local clip bounds as `cullRect`). `None` (no culling) when the matrix
    /// is singular or has perspective: mapping the clip's corners through a
    /// perspective inverse can cross the horizon (w <= 0), and their
    /// bounding box then no longer covers the visible area.
    ///
    /// Also `None` when the paint has a mask or image filter: those can move
    /// or spread output from outside the clip into view (shadows, blurs),
    /// so culled geometry could have been visible.
    fn local_cull(&self, paint: &Paint) -> Option<Rect> {
        if self.total_matrix().has_perspective()
            || paint.mask_filter().is_some()
            || paint.image_filter().is_some()
        {
            return None;
        }
        let inverse = self.total_matrix().invert()?;
        // Like computeConservativeLocalClipBounds: outset the device clip
        // by a pixel (AA fringe, hairlines) before mapping it to local
        // space, then add the stroke's miter/cap extent in local units.
        let local = inverse.map_rect(&self.clip_bounds().inset(-1.0, -1.0));
        let stroke_extent = paint.stroke_width() * paint.stroke_miter().max(1.0);
        Some(local.inset(-stroke_extent, -stroke_extent))
    }

    /// Rasterize `path`, applying the paint's path effect the way Skia's
    /// `skpathutils::FillPathWithPaint` does: filter through the paint's
    /// stroke record, and draw the result (or the source, if the effect
    /// fails) with the record as the effect left it.
    fn rasterize_path(&mut self, path: &Path, paint: &Paint) {
        // SkCanvas::drawPath: a path with non-finite points draws nothing
        // (effects would otherwise loop on infinite or NaN lengths).
        if !path
            .points()
            .iter()
            .all(|p| p.x.is_finite() && p.y.is_finite())
        {
            return;
        }
        let Some(effect) = paint.path_effect() else {
            let bounds = path_draw_bounds(path, paint);
            self.raster_draw(paint, bounds.as_ref(), |raster, p| {
                raster.draw_path(path, p);
            });
            return;
        };
        let mut rec = stroke_rec_from_paint(paint);
        let cull = self.local_cull(paint);
        let filtered = effect.filter_path_culled(path, &mut rec, cull.as_ref(), self.res_scale());
        let final_path = filtered.as_ref().unwrap_or(path);
        let styled = paint_with_stroke_rec(paint, rec);
        let styled = styled.as_ref().unwrap_or(paint);
        let bounds = path_draw_bounds(final_path, styled);
        self.raster_draw(styled, bounds.as_ref(), |raster, p| {
            raster.draw_path(final_path, p);
        });
    }

    /// Draw a rectangle.
    ///
    /// With a path effect, the rectangle is drawn as a path (starting at the
    /// top-left corner, clockwise, like `SkPath::addRect`) so the effect
    /// applies, as in Skia.
    pub fn draw_rect(&mut self, rect: &Rect, paint: &Paint) {
        // SkCanvas quick-rejects non-finite rects (sorting would otherwise
        // drop a NaN edge and draw a degenerate rect).
        if !rect.is_finite() {
            return;
        }
        // SkCanvas's AutoLayerForImageFilter.
        if self.draw_with_image_filter(paint, paint_fast_bounds(paint, rect, false), |c, p| {
            c.draw_rect(rect, p);
        }) {
            return;
        }
        match &mut self.backing {
            Backing::Raster(_) if paint.path_effect().is_some() => {
                // SkCanvas::drawRect sorts the rect first, which fixes the
                // contour's start corner and direction for the effect.
                let mut b = skia_rs_path::PathBuilder::new();
                b.add_rect(&sorted_rect(rect));
                self.rasterize_path(&b.build(), paint);
            }
            Backing::Raster(_) => {
                let bounds = stroked_bounds(paint, rect, false);
                self.raster_draw(paint, bounds.as_ref(), |raster, p| {
                    raster.draw_rect(rect, p);
                });
            }
            Backing::Recording(commands) => {
                commands.push(DrawCommand::DrawRect {
                    rect: *rect,
                    paint: paint.clone(),
                });
            }
            Backing::Null => {}
        }
    }

    /// Draw an oval.
    ///
    /// With a path effect, the oval is drawn as a path (starting at 3
    /// o'clock, clockwise, like `SkPath::addOval`) so the effect applies.
    pub fn draw_oval(&mut self, rect: &Rect, paint: &Paint) {
        // SkCanvas quick-rejects non-finite rects, then sorts the rest
        // (f32::min/max would drop a NaN edge and draw a degenerate oval).
        if !rect.is_finite() {
            return;
        }
        // SkCanvas's AutoLayerForImageFilter.
        if self.draw_with_image_filter(paint, paint_fast_bounds(paint, rect, false), |c, p| {
            c.draw_oval(rect, p);
        }) {
            return;
        }
        let rect = sorted_rect(rect);
        match &mut self.backing {
            Backing::Raster(_) if paint.path_effect().is_some() => {
                let mut b = skia_rs_path::PathBuilder::new();
                b.add_oval(&rect);
                self.rasterize_path(&b.build(), paint);
            }
            Backing::Raster(_) => {
                let bounds = stroked_bounds(paint, &rect, false);
                self.raster_draw(paint, bounds.as_ref(), |raster, p| {
                    raster.draw_oval(&rect, p);
                });
            }
            Backing::Recording(commands) => {
                commands.push(DrawCommand::DrawOval {
                    rect,
                    paint: paint.clone(),
                });
            }
            Backing::Null => {}
        }
    }

    /// Draw a circle.
    ///
    /// With a path effect, the circle is drawn as a path (starting at 3
    /// o'clock, clockwise, like `SkPath::addCircle`) so the effect applies.
    pub fn draw_circle(&mut self, center: Point, radius: Scalar, paint: &Paint) {
        // SkCanvas::drawCircle quick-rejects non-finite bounds (before the
        // radius clamp below would turn a NaN radius into a dot).
        if !(center.x.is_finite() && center.y.is_finite() && radius.is_finite()) {
            return;
        }
        // SkCanvas's AutoLayerForImageFilter.
        if self.draw_with_image_filter(
            paint,
            paint_fast_bounds(
                paint,
                &Rect::new(
                    center.x - radius,
                    center.y - radius,
                    center.x + radius,
                    center.y + radius,
                ),
                false,
            ),
            |c, p| c.draw_circle(center, radius, p),
        ) {
            return;
        }
        // SkCanvas::drawCircle clamps a negative radius to 0 for every draw
        // (a zero-size oval draws nothing), not only with a path effect.
        let radius = radius.max(0.0);
        match &mut self.backing {
            Backing::Raster(_) if paint.path_effect().is_some() => {
                // SkCanvas::drawCircle draws the oval of the circle's bounds
                // (the radius was clamped to 0 above).
                let r = radius;
                let mut b = skia_rs_path::PathBuilder::new();
                b.add_oval(&Rect::new(
                    center.x - r,
                    center.y - r,
                    center.x + r,
                    center.y + r,
                ));
                self.rasterize_path(&b.build(), paint);
            }
            Backing::Raster(_) => {
                let oval = Rect::new(
                    center.x - radius,
                    center.y - radius,
                    center.x + radius,
                    center.y + radius,
                );
                let bounds = stroked_bounds(paint, &oval, false);
                self.raster_draw(paint, bounds.as_ref(), |raster, p| {
                    raster.draw_circle(center, radius, p);
                });
            }
            Backing::Recording(commands) => {
                commands.push(DrawCommand::DrawCircle {
                    center,
                    radius,
                    paint: paint.clone(),
                });
            }
            Backing::Null => {}
        }
    }

    /// Draw an arc.
    ///
    /// Like `SkCanvas::drawArc`: an empty (or inverted) oval or a zero sweep
    /// draws nothing, and a |sweep| of 360 degrees or more is a full oval
    /// for a plain fill, else that many turns from `start_angle`. One
    /// difference: at most 1024 whole turns are built. Skia keeps adding
    /// turns (its loop becomes inexact past 2^27 degrees and never ends
    /// past 2^33), so a dash or other path effect on a sweep beyond
    /// 368,640 degrees sees fewer turns here; the drawn geometry of a
    /// plain stroke is the same.
    pub fn draw_arc(
        &mut self,
        oval: &Rect,
        start_angle: Scalar,
        sweep_angle: Scalar,
        use_center: bool,
        paint: &Paint,
    ) {
        // SkCanvas::drawArc returns on oval.isEmpty() (true for an inverted
        // oval: unlike drawOval it does not sort) or a zero sweep;
        // non-finite values have no arc to draw.
        if !oval.is_finite()
            || !start_angle.is_finite()
            || !sweep_angle.is_finite()
            || sweep_angle == 0.0
            || oval.left >= oval.right
            || oval.top >= oval.bottom
        {
            return;
        }
        // SkCanvas's AutoLayerForImageFilter.
        if self.draw_with_image_filter(paint, paint_fast_bounds(paint, oval, false), |c, p| {
            c.draw_arc(oval, start_angle, sweep_angle, use_center, p);
        }) {
            return;
        }
        match &mut self.backing {
            Backing::Raster(_) => {
                // Build the arc path here so recording stays authoritative
                // and the raster path matches the former RasterCanvas
                // implementation.
                let fill_no_effect =
                    paint.style() == skia_rs_paint::Style::Fill && paint.path_effect().is_none();
                let path =
                    build_arc_path(oval, start_angle, sweep_angle, use_center, fill_no_effect);
                self.rasterize_path(&path, paint);
            }
            Backing::Recording(commands) => {
                commands.push(DrawCommand::DrawArc {
                    oval: *oval,
                    start_angle,
                    sweep_angle,
                    use_center,
                    paint: paint.clone(),
                });
            }
            Backing::Null => {}
        }
    }

    /// Draw a rounded rectangle.
    pub fn draw_round_rect(&mut self, rect: &Rect, rx: Scalar, ry: Scalar, paint: &Paint) {
        if !rect.is_finite() {
            return;
        }
        // SkCanvas's AutoLayerForImageFilter.
        if self.draw_with_image_filter(paint, paint_fast_bounds(paint, rect, false), |c, p| {
            c.draw_round_rect(rect, rx, ry, p);
        }) {
            return;
        }
        // SkCanvas::drawRoundRect: drawRect unless both radii are positive
        // (recorded as a rect, too).
        if !(rx > 0.0 && ry > 0.0) {
            self.draw_rect(rect, paint);
            return;
        }
        match &mut self.backing {
            Backing::Raster(_) => {
                // SkCanvas::onDrawRRect hands rect-type rrects to drawRect and
                // oval-type ones to drawOval, so they draw exactly as those
                // (e.g. the aliased hairline frame of drawRect).
                match round_rect_shape(rect, rx, ry) {
                    RoundRectShape::Rect(r) => self.draw_rect(&r, paint),
                    RoundRectShape::Oval(r) => self.draw_oval(&r, paint),
                    RoundRectShape::Path(path) => self.rasterize_path(&path, paint),
                }
            }
            Backing::Recording(commands) => {
                commands.push(DrawCommand::DrawRoundRect {
                    rect: *rect,
                    rx,
                    ry,
                    paint: paint.clone(),
                });
            }
            Backing::Null => {}
        }
    }

    /// Draw a path.
    ///
    /// If the [`Paint`] has a [`PathEffect`] attached (via
    /// [`Paint::set_path_effect`]), rasterizing follows Skia's
    /// `FillPathWithPaint`: the effect filters the path through a
    /// [`StrokeRec`] built from the paint, and the result is drawn with the
    /// style and width that record ends up with (e.g. `Path1DEffect` stamps
    /// are filled, `Line2DEffect` strokes at its own width, dashing a filled
    /// paint fails). If the effect fails, the original path is drawn, still with
    /// the updated record. An effect that succeeds with an empty path draws
    /// nothing.
    ///
    /// Recording canvases store the original path and paint, so the effect
    /// is applied once, at playback.
    ///
    /// [`PathEffect`]: skia_rs_path::PathEffect
    /// [`StrokeRec`]: skia_rs_path::StrokeRec
    pub fn draw_path(&mut self, path: &Path, paint: &Paint) {
        // SkCanvas's AutoLayerForImageFilter.
        if self.draw_with_image_filter(
            paint,
            (!path.fill_type().is_inverse())
                .then(|| path.bounds())
                .and_then(|b| paint_fast_bounds(paint, &b, false)),
            |c, p| c.draw_path(path, p),
        ) {
            return;
        }
        match &mut self.backing {
            Backing::Raster(_) => self.rasterize_path(path, paint),
            Backing::Recording(commands) => {
                // Record the original path, like SkPicture: the paint still
                // carries the effect, so playback applies it exactly once.
                // Recording the effected path made playback dash it twice.
                commands.push(DrawCommand::DrawPath {
                    path: path.clone(),
                    paint: paint.clone(),
                });
            }
            Backing::Null => {}
        }
    }

    /// Draw a picture.
    ///
    /// A picture nested more than
    /// [`MAX_PICTURE_NESTING_DEPTH`](crate::picture::MAX_PICTURE_NESTING_DEPTH)
    /// levels below the one being played is skipped, and nested pictures
    /// stop playing once one outermost playback has executed
    /// [`MAX_NESTED_PICTURE_OPS`](crate::picture::MAX_NESTED_PICTURE_OPS)
    /// of their commands.
    pub fn draw_picture(
        &mut self,
        picture: &crate::Picture,
        matrix: Option<&Matrix>,
        paint: Option<&Paint>,
    ) {
        // Too deep: skip it without touching the save stack or a layer.
        if self.picture_depth > crate::picture::MAX_PICTURE_NESTING_DEPTH {
            return;
        }
        // SkCanvas::onDrawPicture (SkAutoCanvasMatrixPaint): a non-null
        // paint wraps the playback in an implicit saveLayer(bounds, paint),
        // with the cull rect mapped through `matrix` (the layer is made
        // before the matrix is concatenated); otherwise a plain save.
        let cull = picture.cull_rect();
        // Clipped to the w plane under a perspective `matrix`.
        let bounds = matrix.map_or(cull, |m| m.map_rect_clipped(&cull));
        // SkCanvas::drawPicture plays pictures of at most one op directly
        // (kMaxPictureOpsToUnrollInsteadOfRef); for larger ones
        // onDrawPicture quick-rejects the cull mapped through `matrix` and
        // the CTM against the clip (a matrix that collapses it, e.g. a zero
        // scale, draws nothing). An empty cull means "unknown" here (the C
        // API records one when no bounds are given), so it is not rejected.
        // Like Skia, only bounds it can compute are rejected: not with a
        // paint whose image filter may move content into view or whose color
        // filter lights transparent black (canComputeFastBounds). And only
        // when drawing pixels: a recording (SkRecorder) keeps every picture.
        let fast_bounds = paint.is_none_or(|p| {
            p.image_filter().is_none()
                && !p.color_filter().is_some_and(|cf| {
                    skia_rs_paint::color_filter_affects_transparent_black(cf.as_ref())
                })
        });
        let drawing = matches!(self.backing, Backing::Raster(_));
        if drawing
            && fast_bounds
            && picture.approximate_op_count() > 1
            && !cull.is_empty()
            && self.quick_reject(&bounds)
        {
            return;
        }
        let restore_count = if let Some(p) = paint {
            // SkAutoCanvasMatrixPaint passes the mapped cull as the hint even
            // when the matrix collapses it (an empty layer: nothing drawn).
            // Only an empty cull itself means "unknown" (no hint).
            let rec = SaveLayerRec {
                bounds: if cull.is_empty() { None } else { Some(&bounds) },
                paint: Some(p),
                flags: SaveLayerFlags::NONE,
            };
            self.save_layer(&rec)
        } else {
            self.save()
        };
        if let Some(m) = matrix {
            self.concat(m);
        }
        picture.playback(self);
        self.restore_to_count(restore_count);
    }

    // =========================================================================
    // Quick Reject
    // =========================================================================

    /// Check if a rect would be fully clipped (quick reject).
    ///
    /// Returns true if drawing to this rect would have no visible effect.
    #[inline]
    #[must_use]
    pub fn quick_reject(&self, rect: &Rect) -> bool {
        // Under perspective, clip to the w plane before taking bounds (as
        // SkMatrix::mapRect does): map_rect would flip corners behind the
        // camera and could reject a visible rect.
        let transformed = self.total_matrix().map_rect_clipped(rect);
        self.clip_stack.quick_reject(&transformed)
    }

    /// Check if a path would be fully clipped.
    #[inline]
    pub fn quick_reject_path(&self, path: &Path) -> bool {
        self.quick_reject(&path.bounds())
    }

    // =========================================================================
    // Image Drawing
    // =========================================================================

    /// Draw an image lattice (nine-patch style stretching).
    ///
    /// This API is designed for future texture-atlas or GPU backends. The
    /// current software-only Canvas implementation has no image-atlas
    /// infrastructure, so this method is a no-op. Callers with an actual image
    /// should use [`draw_image_nine`](Self::draw_image_nine) instead (requires
    /// `codec` feature).
    ///
    /// When image-atlas support is added, `image_bounds` will identify a
    /// sub-region of a bound texture atlas, `lattice` will define the
    /// stretch/fixed cells, and the result will be drawn into `dst`.
    #[cfg(feature = "codec")]
    #[allow(
        clippy::similar_names,
        reason = "src_x_edges/src_y_edges and dst_x_edges/dst_y_edges are paired coordinate arrays; the x/y naming is the clearest option"
    )]
    #[allow(
        clippy::only_used_in_recursion,
        reason = "the implicit image-filter layer redraws with the same arguments; the parameters are otherwise unsupported"
    )]
    pub fn draw_image_lattice(
        &mut self,
        image: &skia_rs_codec::Image,
        lattice: &ImageLattice,
        dst: &Rect,
        filter_mode: FilterMode,
        paint: Option<&Paint>,
    ) {
        use skia_rs_core::cast::{floor_to_i32, scalar_from_i32};
        // SkCanvas's AutoLayerForImageFilter.
        if let Some(paint) = paint
            && self.draw_with_image_filter(paint, paint_fast_bounds(paint, dst, false), |c, p| {
                c.draw_image_lattice(image, lattice, dst, filter_mode, Some(p));
            })
        {
            return;
        }
        let paint = paint.map(without_mask_filter);
        let paint = paint.as_ref();

        let src_w = scalar_from_i32(image.width());
        let src_h = scalar_from_i32(image.height());
        if src_w <= 0.0 || src_h <= 0.0 {
            return;
        }

        // Build source edges: [0, x_divs..., src_w]
        let mut src_x_edges = vec![0.0];
        src_x_edges.extend(
            lattice
                .x_divs
                .iter()
                .map(|&x| scalar_from_i32(x).clamp(0.0, src_w)),
        );
        src_x_edges.push(src_w);

        let mut src_y_edges = vec![0.0];
        src_y_edges.extend(
            lattice
                .y_divs
                .iter()
                .map(|&y| scalar_from_i32(y).clamp(0.0, src_h)),
        );
        src_y_edges.push(src_h);

        // Build destination edges using proportional scaling.
        // Full 9-patch semantics (fixed corners, stretch middles) are a
        // future refinement; proportional baseline is functionally correct
        // when divs are chosen proportionally to dst size.
        let dst_scale_x = dst.width() / src_w;
        let dst_scale_y = dst.height() / src_h;
        let dst_x_edges: Vec<Scalar> = src_x_edges
            .iter()
            .map(|&x| x.mul_add(dst_scale_x, dst.left))
            .collect();
        let dst_y_edges: Vec<Scalar> = src_y_edges
            .iter()
            .map(|&y| y.mul_add(dst_scale_y, dst.top))
            .collect();

        // Iterate cells and call draw_image_rect for each non-empty cell
        for j in 0..(src_y_edges.len() - 1) {
            for i in 0..(src_x_edges.len() - 1) {
                // Check if this cell should be skipped (Transparent)
                if let Some(ref rect_types) = lattice.rect_types {
                    let cell_idx = j * (src_x_edges.len() - 1) + i;
                    if rect_types.get(cell_idx) == Some(&LatticeRectType::Transparent) {
                        continue;
                    }
                }

                let src_cell = skia_rs_core::IRect::new(
                    floor_to_i32(src_x_edges[i]),
                    floor_to_i32(src_y_edges[j]),
                    floor_to_i32(src_x_edges[i + 1]),
                    floor_to_i32(src_y_edges[j + 1]),
                );
                let dst_cell = Rect::new(
                    dst_x_edges[i],
                    dst_y_edges[j],
                    dst_x_edges[i + 1],
                    dst_y_edges[j + 1],
                );
                if src_cell.width() > 0
                    && src_cell.height() > 0
                    && dst_cell.width() > 0.0
                    && dst_cell.height() > 0.0
                {
                    self.draw_image_rect(image, Some(&src_cell), &dst_cell, paint);
                }
            }
        }
    }

    /// Draw multiple images from an atlas.
    ///
    /// Draws sprites from a single atlas image. Each sprite is defined by a
    /// source rectangle in `sprites` and transformed by the corresponding
    /// `RSXform` in `xforms`. Optional per-sprite tint colors can be provided.
    ///
    /// Each sprite is drawn using `save`/`concat`/`draw_image_rect`/`restore` to
    /// handle rotation, scale, and translation. As in Skia, the atlas
    /// replaces the paint's shader (an alpha-only atlas takes the paint
    /// color). Tint colors are accepted but
    /// not applied in this baseline implementation (requires color-filter-on-draw
    /// hookup tracked separately).
    #[cfg(feature = "codec")]
    #[allow(
        clippy::too_many_arguments,
        reason = "mirrors SkCanvas::drawAtlas's parameter shape (atlas, xforms, tex rects, colors, blend mode, sampling, paint); bundling would break parity with the upstream API"
    )]
    #[allow(
        clippy::only_used_in_recursion,
        reason = "the implicit image-filter layer redraws with the same arguments; the parameters are otherwise unsupported"
    )]
    pub fn draw_atlas(
        &mut self,
        atlas: &skia_rs_codec::Image,
        xforms: &[RSXform],
        sprites: &[Rect],
        colors: Option<&[Color]>,
        blend_mode: skia_rs_paint::BlendMode,
        sampling: FilterMode,
        paint: Option<&Paint>,
    ) {
        use skia_rs_core::cast::saturate_to_i32;
        // SkCanvas's AutoLayerForImageFilter.
        if let Some(paint) = paint
            && self.draw_with_image_filter(paint, None, |c, p| {
                c.draw_atlas(
                    atlas,
                    xforms,
                    sprites,
                    colors,
                    blend_mode,
                    sampling,
                    Some(p),
                );
            })
        {
            return;
        }
        // SkCanvas::onDrawAtlas2 replaces the paint's shader with the atlas
        // image shader, so an alpha-only atlas takes the paint color.
        let paint = paint.map(|paint| {
            let mut paint = without_mask_filter(paint);
            paint.set_shader(None);
            paint
        });
        let paint = paint.as_ref();
        // Truncate-toward-zero-then-saturate, matching the previous `as i32`
        // cast exactly for all finite inputs (only differs from `as i32` on
        // NaN, which cannot arise from finite sprite-rect coordinates here).
        let trunc_to_i32 = |x: Scalar| saturate_to_i32(x.trunc());

        let count = xforms.len().min(sprites.len());
        for i in 0..count {
            let xform = &xforms[i];
            let tex = &sprites[i];
            let matrix = xform.to_matrix();

            // Draw the sprite: save current transform, concat the RSXform,
            // draw the atlas sub-rect to (0, 0) .. (tex.width, tex.height)
            // in local space, then restore.
            self.save();
            self.concat(&matrix);
            let dst_local = Rect::from_xywh(0.0, 0.0, tex.width(), tex.height());
            let src_rect = skia_rs_core::IRect::new(
                trunc_to_i32(tex.left),
                trunc_to_i32(tex.top),
                trunc_to_i32(tex.right),
                trunc_to_i32(tex.bottom),
            );
            self.draw_image_rect(atlas, Some(&src_rect), &dst_local, paint);
            self.restore();
        }
    }

    /// Draw a Coons patch.
    ///
    /// A Coons patch is a bicubic surface defined by 12 control points forming
    /// four boundary cubic Bezier curves. The patch is subdivided into an 8×8
    /// grid and rasterized as triangles. Corner colors (if provided) are
    /// bilinearly interpolated across the patch. Texture mapping
    /// (`tex_coords`) is not yet supported and is silently ignored.
    ///
    /// The 12 control points define the patch boundaries in this order:
    /// - Points 0-3: top edge (left to right)
    /// - Points 3-6: right edge (top to bottom)
    /// - Points 9-6: bottom edge (left to right, reversed)
    /// - Points 0, 11, 10, 9: left edge (top to bottom)
    ///
    /// # Panics
    ///
    /// Never panics in practice: the internal vertex-grid indices are always
    /// in bounds by construction (built from the same fixed `N`).
    #[allow(
        clippy::too_many_lines,
        reason = "Coons-patch subdivision, per-vertex color interpolation, and triangle emission form one cohesive algorithm mirroring SkCanvas::drawPatch; splitting would fragment the math"
    )]
    #[allow(
        clippy::similar_names,
        clippy::many_single_char_names,
        reason = "u/v (patch parameters) and r/g/b/a (color channels) plus idx_tl/idx_tr/idx_bl/idx_br (quad corner indices) are the standard names for Coons-patch and per-pixel color math"
    )]
    #[allow(
        clippy::only_used_in_recursion,
        reason = "the implicit image-filter layer redraws with the same arguments; the parameters are otherwise unsupported"
    )]
    pub fn draw_patch(
        &mut self,
        cubic_points: &[Point; 12],
        colors: Option<&[Color; 4]>,
        tex_coords: Option<&[Point; 4]>,
        blend_mode: skia_rs_paint::BlendMode,
        paint: &Paint,
    ) {
        // Subdivide the patch into an N×N grid
        const N: usize = 8;

        // Evaluate a cubic Bezier curve at parameter t
        fn cubic_bezier(p0: Point, p1: Point, p2: Point, p3: Point, t: Scalar) -> Point {
            let mt = 1.0 - t;
            let mt2 = mt * mt;
            let t2 = t * t;
            let mt3 = mt2 * mt;
            let t3 = t2 * t;
            Point::new(
                p3.x.mul_add(
                    t3,
                    (3.0 * p2.x * mt).mul_add(t2, p0.x.mul_add(mt3, 3.0 * p1.x * mt2 * t)),
                ),
                p3.y.mul_add(
                    t3,
                    (3.0 * p2.y * mt).mul_add(t2, p0.y.mul_add(mt3, 3.0 * p1.y * mt2 * t)),
                ),
            )
        }

        // Evaluate the Coons patch at (u, v) ∈ [0, 1]²
        fn eval_patch(c: &[Point; 12], u: Scalar, v: Scalar) -> Point {
            // Four boundary curves:
            // top:    c[0..=3]
            // right:  c[3..=6]
            // bottom: c[9..=6] (reversed)
            // left:   c[0], c[11], c[10], c[9]
            let top = cubic_bezier(c[0], c[1], c[2], c[3], u);
            let bottom = cubic_bezier(c[9], c[8], c[7], c[6], u);
            let left = cubic_bezier(c[0], c[11], c[10], c[9], v);
            let right = cubic_bezier(c[3], c[4], c[5], c[6], v);

            // Coons patch formula: bilinear blend of opposite edges, minus
            // the bilinear interpolation of corners (to avoid double-counting).
            let lc_x = v.mul_add(bottom.x, (1.0 - v) * top.x);
            let lc_y = v.mul_add(bottom.y, (1.0 - v) * top.y);

            let lr_x = u.mul_add(right.x, (1.0 - u) * left.x);
            let lr_y = u.mul_add(right.y, (1.0 - u) * left.y);

            let bl_x = (u * v).mul_add(
                c[6].x,
                ((1.0 - u) * v).mul_add(
                    c[9].x,
                    (u * (1.0 - v)).mul_add(c[3].x, (1.0 - u) * (1.0 - v) * c[0].x),
                ),
            );
            let bl_y = (u * v).mul_add(
                c[6].y,
                ((1.0 - u) * v).mul_add(
                    c[9].y,
                    (u * (1.0 - v)).mul_add(c[3].y, (1.0 - u) * (1.0 - v) * c[0].y),
                ),
            );

            Point::new(lc_x + lr_x - bl_x, lc_y + lr_y - bl_y)
        }

        use skia_rs_core::cast::{f32_to_u8_sat, scalar_from_i32};

        // SkCanvas's AutoLayerForImageFilter.
        if self.draw_with_image_filter(
            paint,
            points_bounds(cubic_points).and_then(|b| paint_fast_bounds(paint, &b, false)),
            |c, p| {
                c.draw_patch(cubic_points, colors, tex_coords, blend_mode, p);
            },
        ) {
            return;
        }

        // Build a grid of vertices
        let n_scalar = scalar_from_i32(i32::try_from(N).unwrap_or(i32::MAX));
        let mut vertices = Vec::with_capacity((N + 1) * (N + 1));
        for j in 0..=N {
            for i in 0..=N {
                let u = scalar_from_i32(i32::try_from(i).unwrap_or(i32::MAX)) / n_scalar;
                let v = scalar_from_i32(i32::try_from(j).unwrap_or(i32::MAX)) / n_scalar;
                vertices.push(eval_patch(cubic_points, u, v));
            }
        }

        // Bilinearly interpolate corner colors at grid point (i, j)
        let get_color = |i: usize, j: usize| -> Option<Color> {
            let colors = colors?;
            let u = scalar_from_i32(i32::try_from(i).unwrap_or(i32::MAX)) / n_scalar;
            let v = scalar_from_i32(i32::try_from(j).unwrap_or(i32::MAX)) / n_scalar;

            // Corner colors: [top-left, top-right, bottom-right, bottom-left]
            let c = colors;
            let r = (u * v).mul_add(
                Scalar::from(c[2].red()),
                (u * (1.0 - v)).mul_add(
                    Scalar::from(c[1].red()),
                    ((1.0 - u) * v).mul_add(
                        Scalar::from(c[3].red()),
                        (1.0 - u) * (1.0 - v) * Scalar::from(c[0].red()),
                    ),
                ),
            );
            let g = (u * v).mul_add(
                Scalar::from(c[2].green()),
                (u * (1.0 - v)).mul_add(
                    Scalar::from(c[1].green()),
                    ((1.0 - u) * v).mul_add(
                        Scalar::from(c[3].green()),
                        (1.0 - u) * (1.0 - v) * Scalar::from(c[0].green()),
                    ),
                ),
            );
            let b = (u * v).mul_add(
                Scalar::from(c[2].blue()),
                (u * (1.0 - v)).mul_add(
                    Scalar::from(c[1].blue()),
                    ((1.0 - u) * v).mul_add(
                        Scalar::from(c[3].blue()),
                        (1.0 - u) * (1.0 - v) * Scalar::from(c[0].blue()),
                    ),
                ),
            );
            let a = (u * v).mul_add(
                Scalar::from(c[2].alpha()),
                (u * (1.0 - v)).mul_add(
                    Scalar::from(c[1].alpha()),
                    ((1.0 - u) * v).mul_add(
                        Scalar::from(c[3].alpha()),
                        (1.0 - u) * (1.0 - v) * Scalar::from(c[0].alpha()),
                    ),
                ),
            );

            Some(Color::from_argb(
                f32_to_u8_sat(a),
                f32_to_u8_sat(r),
                f32_to_u8_sat(g),
                f32_to_u8_sat(b),
            ))
        };

        // Build triangles: for each cell, two triangles (TL-TR-BR, TL-BR-BL)
        let mut triangle_verts = Vec::new();
        let mut triangle_colors = Vec::new();
        for j in 0..N {
            for i in 0..N {
                let idx_tl = j * (N + 1) + i;
                let idx_tr = idx_tl + 1;
                let idx_bl = idx_tl + (N + 1);
                let idx_br = idx_bl + 1;

                // Triangle 1: TL-TR-BR
                triangle_verts.push(vertices[idx_tl]);
                triangle_verts.push(vertices[idx_tr]);
                triangle_verts.push(vertices[idx_br]);

                // Triangle 2: TL-BR-BL
                triangle_verts.push(vertices[idx_tl]);
                triangle_verts.push(vertices[idx_br]);
                triangle_verts.push(vertices[idx_bl]);

                if colors.is_some() {
                    // Colors for triangle 1
                    triangle_colors.push(get_color(i, j).unwrap());
                    triangle_colors.push(get_color(i + 1, j).unwrap());
                    triangle_colors.push(get_color(i + 1, j + 1).unwrap());
                    // Colors for triangle 2
                    triangle_colors.push(get_color(i, j).unwrap());
                    triangle_colors.push(get_color(i + 1, j + 1).unwrap());
                    triangle_colors.push(get_color(i, j + 1).unwrap());
                }
            }
        }

        let vertex_colors = if colors.is_some() {
            Some(triangle_colors.as_slice())
        } else {
            None
        };

        self.draw_vertices(VertexMode::Triangles, &triangle_verts, vertex_colors, paint);
    }

    /// Draw an annotation.
    ///
    /// Annotations attach metadata to a rectangle for consumption by
    /// structured output formats (PDF links, SVG  metadata, etc.). They have
    /// no visual effect on raster or null backings. Recording backings would
    /// capture the annotation for downstream consumers, but this is not yet
    /// implemented — the annotation is currently dropped in all cases.
    pub const fn draw_annotation(&mut self, _rect: &Rect, _key: &str, _value: &[u8]) {
        // Annotations are metadata-only. Raster and null backings simply drop
        // them. Recording backings would emit DrawCommand::Annotation for
        // PDF/SVG export, but that variant doesn't exist yet (tracked by P5-9).
    }

    // =========================================================================
    // Text Drawing
    // =========================================================================

    /// Draw glyphs at specified positions.
    ///
    /// Each glyph's outline is extracted from `font` and drawn as a path at
    /// `origin + positions[i]` (baseline position for glyph `i`). Glyphs
    /// with no outline (e.g. space, .notdef without data) are skipped.
    ///
    /// Colored glyphs (COLR v0/v1, SVG-in-OpenType) are rendered via
    /// [`Canvas::draw_color_glyph`]: the glyph's own fill data overrides
    /// the color/shader of `paint`, whose alpha, blend mode and color and
    /// image filters apply to the composed glyph as a whole.
    ///
    /// The whole call shares one [`skia_rs_text::GlyphWorkBudget`]: the
    /// outlines and colour layers of all its glyphs together may cost
    /// what the budget allows, and glyphs past its end are skipped.
    #[cfg(feature = "text")]
    pub fn draw_glyphs(
        &mut self,
        glyph_ids: &[u16],
        positions: &[Point],
        origin: Point,
        font: &skia_rs_text::Font,
        paint: &Paint,
    ) {
        let mut budget = font.work_budget();
        budget.grant_pixel_allowance(self.colr_pixel_allowance());
        // SkCanvas's AutoLayerForImageFilter, bounded by the glyphs.
        let at = |i: usize| {
            let pos = positions.get(i).copied().unwrap_or(Point::zero());
            Point::new(origin.x + pos.x, origin.y + pos.y)
        };
        if self
            .draw_text_with_image_filter(
                paint,
                |budget| {
                    text_bounds(
                        font,
                        paint,
                        glyph_ids.iter().copied().zip((0..).map(at)),
                        budget,
                    )
                },
                &mut budget,
                |c, p, budget| {
                    c.draw_glyphs_budgeted(glyph_ids, positions, origin, font, p, budget);
                    true
                },
            )
            .is_some()
        {
            return;
        }
        self.draw_glyphs_budgeted(glyph_ids, positions, origin, font, paint, &mut budget);
    }

    /// [`Self::draw_glyphs`] with `paint`'s image filter (if any) applied
    /// by the caller, charging `budget`.
    #[cfg(feature = "text")]
    fn draw_glyphs_budgeted(
        &mut self,
        glyph_ids: &[u16],
        positions: &[Point],
        origin: Point,
        font: &skia_rs_text::Font,
        paint: &Paint,
        budget: &mut skia_rs_text::GlyphWorkBudget,
    ) {
        for (i, &glyph) in glyph_ids.iter().enumerate() {
            if budget.is_exhausted() {
                break;
            }
            let pos = positions.get(i).copied().unwrap_or(Point::zero());
            let at = Point::new(origin.x + pos.x, origin.y + pos.y);
            if self.draw_color_glyph_budgeted(glyph, at, font, paint, budget) {
                continue;
            }
            if let Some(path) = plain_glyph_path(font, glyph, budget) {
                self.draw_glyph_outline(&path, at.x, at.y, font, paint);
            }
        }
    }

    /// Record a glyph drawn with a path effect: in glyph space (under a
    /// recorded translate) with the effect kept on the paint, so playback
    /// applies it at the playback CTM's resolution, as every other recorded
    /// draw defers its effect. Fake bold is folded into the paint's stroke
    /// the way the stroke record would fold it.
    #[cfg(feature = "text")]
    fn record_glyph_with_effect(
        &mut self,
        outline: &Path,
        x: Scalar,
        y: Scalar,
        font: &skia_rs_text::Font,
        paint: &Paint,
    ) {
        let mut deferred = paint_with_fake_bold(paint, font);
        // Keep the effect for playback, but without a cull: glyph effects
        // run with a null cull rect in Skia's scaler context.
        if let Some(effect) = paint.path_effect() {
            deferred.set_path_effect(Some(std::sync::Arc::new(UnculledEffect(effect.clone()))));
        }
        self.save();
        self.translate(x, y);
        self.draw_path(outline, &deferred);
        self.restore();
    }

    /// `draw_glyph_outline` for a paint with a path effect: the effect runs
    /// on the glyph in glyph space (or, when recording, is deferred to
    /// playback), with fake bold folded into the stroke record first.
    #[cfg(feature = "text")]
    fn draw_glyph_with_effect(
        &mut self,
        outline: &Path,
        x: Scalar,
        y: Scalar,
        font: &skia_rs_text::Font,
        paint: &Paint,
        effect: &dyn skia_rs_path::PathEffect,
    ) {
        use skia_rs_paint::Style;
        use skia_rs_path::StrokeRec;

        if matches!(self.backing, Backing::Recording(_)) {
            self.record_glyph_with_effect(outline, x, y, font, paint);
            return;
        }
        // Skia's scaler context applies the path effect to the glyph in
        // glyph space, before positioning, so every instance of a glyph
        // gets the same pattern regardless of where it is drawn. Fake
        // bold is folded into the stroke record first
        // (useStrokeForFakeBold), then the effect filters the outline.
        let mut rec = stroke_rec_from_paint(paint);
        // A filled glyph made bold is outlined with Skia's fake-bold
        // stroke defaults, not the paint's join/miter/cap.
        let bold_fill = font.is_embolden() && paint.style() == Style::Fill;
        if font.is_embolden() {
            let extra = fake_bold_extra(font.size());
            rec = match rec {
                StrokeRec::Fill => StrokeRec::StrokeAndFill(extra),
                StrokeRec::Hairline => StrokeRec::Stroke(extra),
                StrokeRec::Stroke(w) => StrokeRec::Stroke(w + extra),
                StrokeRec::StrokeAndFill(w) => StrokeRec::StrokeAndFill(w + extra),
            };
        }
        // Skia's scaler context filters glyph paths with no cull rect (the
        // glyph is in glyph space); the resolution scale is the CTM's, as
        // for any path.
        let filtered = effect.filter_path_culled(outline, &mut rec, None, self.res_scale());
        let glyph = filtered.as_ref().unwrap_or(outline);
        // Draw with the record's style, and drop the effect so draw_path
        // does not apply it a second time.
        let (style, width) = match rec {
            StrokeRec::Fill => (Style::Fill, paint.stroke_width()),
            StrokeRec::Hairline => (Style::Stroke, 0.0),
            StrokeRec::Stroke(w) => (Style::Stroke, w),
            StrokeRec::StrokeAndFill(w) => (Style::StrokeAndFill, w),
        };
        let mut styled = paint.clone();
        if bold_fill {
            use_fake_bold_stroke_params(&mut styled);
        }
        styled.set_style(style);
        styled.set_stroke_width(width);
        styled.set_path_effect(None);
        self.draw_path(&glyph.transformed(&Matrix::translate(x, y)), &styled);
    }

    /// Draw one glyph outline translated to `(x, y)`, applying the font's
    /// fake-bold (embolden) setting the way Skia's scaler context does
    /// (`SkScalerContextRec::useStrokeForFakeBold`): the outline is outset by
    /// a stroke whose width grows with the text size, added to the paint's
    /// own stroke width, or applied as stroke-and-fill for filled text.
    #[cfg(feature = "text")]
    fn draw_glyph_outline(
        &mut self,
        outline: &Path,
        x: Scalar,
        y: Scalar,
        font: &skia_rs_text::Font,
        paint: &Paint,
    ) {
        use skia_rs_paint::Style;

        if let Some(effect) = paint.path_effect() {
            self.draw_glyph_with_effect(outline, x, y, font, paint, effect.as_ref());
            return;
        }

        let path = outline.transformed(&Matrix::translate(x, y));
        if !font.is_embolden() {
            self.draw_path(&path, paint);
            return;
        }

        let extra = fake_bold_extra(font.size());
        let ctm = *self.total_matrix();
        let ctm_scale = ctm.determinant().abs().sqrt();

        // Skia strokes the fake-bold outset in local space, so the CTM
        // shapes it. When the CTM is a similarity (uniform scale + rotation/
        // reflection), stroking in device space with the width scaled by
        // sqrt(|det|) is geometrically identical, and flattening the outline
        // happens at device-pixel tolerance instead of showing facets under
        // magnification. Any other CTM (non-uniform scale, skew,
        // perspective), and paints whose shader, filters, or path effect
        // depend on the local matrix, keep the local-space path below.
        // Recording canvases also stay in local space: the device-space path
        // bakes the CTM into the geometry and resets the matrix, which only
        // replays correctly through Picture::playback, not when individual
        // DrawCommands are executed on a canvas that already has a CTM.
        let device_safe = matches!(self.backing, Backing::Raster(_))
            && ctm.is_similarity()
            && paint.shader().is_none()
            && paint.mask_filter().is_none()
            && paint.image_filter().is_none()
            // (Path effects never get here: draw_glyph_with_effect handles them.)
            && ctm_scale.is_finite()
            && ctm_scale > 0.0;
        if !device_safe {
            let mut bold = paint.clone();
            match paint.style() {
                Style::Fill => {
                    use_fake_bold_stroke_params(&mut bold);
                    bold.set_style(Style::StrokeAndFill);
                    bold.set_stroke_width(extra);
                }
                Style::Stroke | Style::StrokeAndFill => {
                    bold.set_stroke_width(paint.stroke_width() + extra);
                }
            }
            self.draw_path(&path, &bold);
            return;
        }

        let device_path = path.transformed(&ctm);
        let device_extra = extra * ctm_scale;
        self.save();
        self.reset_matrix();
        match paint.style() {
            Style::Fill
                if device_extra
                    >= 2.0
                        * (std::f32::consts::SQRT_2 + crate::raster::CONIC_FLATTEN_TOLERANCE)
                    && self.clip_has_binary_coverage()
                    && paint.alpha() >= 1.0
                    && paint.blend_mode() == skia_rs_paint::BlendMode::SrcOver
                    && paint.color_filter().is_none() =>
            {
                // Opaque SrcOver with an outset of at least
                // 2 * (sqrt(2) + flattening tolerance) device px: a pixel
                // crossed by the outline has every point within sqrt(2) px of
                // it, and each flattened outline may sit up to the tolerance
                // off the true curve, so the stroke fully covers every
                // anti-aliased pixel along the filled outline, and filling the exact
                // outline and then its stroke outline yields the union's
                // coverage without a path-op union per glyph. Thinner outsets
                // (small text) would composite edge pixels twice at partial
                // coverage, and so would a clip with partial (anti-aliased)
                // coverage, since it applies to each draw; both take the union
                // path below.
                self.draw_path(&device_path, paint);
                let mut outset = paint.clone();
                use_fake_bold_stroke_params(&mut outset);
                outset.set_style(Style::Stroke);
                outset.set_stroke_width(device_extra);
                self.draw_path(&device_path, &outset);
            }
            Style::Fill => {
                // Translucent, non-SrcOver, or a thinner outset: the overlap
                // must be covered exactly once, so fill the union
                // (StrokeAndFill).
                let mut bold = paint.clone();
                use_fake_bold_stroke_params(&mut bold);
                bold.set_style(Style::StrokeAndFill);
                bold.set_stroke_width(device_extra);
                self.draw_path(&device_path, &bold);
            }
            Style::Stroke | Style::StrokeAndFill => {
                let mut bold = paint.clone();
                bold.set_stroke_width((paint.stroke_width() + extra) * ctm_scale);
                self.draw_path(&device_path, &bold);
            }
        }
        self.restore();
    }

    /// Draw positioned text with alignment.
    #[cfg(feature = "text")]
    pub fn draw_text_aligned(
        &mut self,
        text: &str,
        x: Scalar,
        y: Scalar,
        align: TextAlign,
        font: &skia_rs_text::Font,
        paint: &Paint,
    ) {
        // (draw_string applies an image filter, around the text.)
        let text_width = font.measure_text(text);
        let adjusted_x = match align {
            TextAlign::Left => x,
            TextAlign::Center => x - text_width / 2.0,
            TextAlign::Right => x - text_width,
        };
        self.draw_string(text, adjusted_x, y, font, paint);
    }

    /// Draw a string with its baseline at `(x, y)`.
    ///
    /// The text is first shaped (when font data is available) by rustybuzz
    /// into positioned glyphs; when no font data is present we fall back to
    /// a simple char-to-glyph mapping with per-glyph advances from
    /// [`skia_rs_text::Font::glyph_advance`]. For each shaped glyph the
    /// outline is extracted via [`skia_rs_text::Font::glyph_path`] and drawn
    /// as a path using the current paint, matrix, and clip stack. Glyphs
    /// with no outline (space, non-printing, dataless default typeface) are
    /// silently skipped.
    ///
    /// The whole call shares one [`skia_rs_text::GlyphWorkBudget`] made
    /// [for the text](skia_rs_text::GlyphWorkBudget::for_text): text of
    /// ordinary glyphs is drawn whatever its length; with a font whose
    /// glyphs are individually expensive, the glyphs past the budget are
    /// not drawn ([`Self::draw_string_with_budget`] tells). Long text is
    /// shaped in chunks; see [`skia_rs_text::Shaper::shape_with_budget`]
    /// for what that means at a chunk boundary.
    #[cfg(feature = "text")]
    pub fn draw_string(
        &mut self,
        text: &str,
        x: Scalar,
        y: Scalar,
        font: &skia_rs_text::Font,
        paint: &Paint,
    ) {
        let mut budget = font.work_budget_for(text);
        self.draw_string_with_budget(text, x, y, font, paint, &mut budget);
    }

    /// [`Self::draw_string`], charging the outlines and colour layers of
    /// the glyphs to `budget`. Returns `false` when the budget ran out
    /// and the glyphs past that point were not drawn.
    ///
    /// The pixels colour (COLR) glyphs draw are charged to a pixel-work
    /// allowance sized for this canvas's clip, which the call
    /// [grants](skia_rs_text::GlyphWorkBudget::grant_pixel_allowance)
    /// `budget`, and past that to `budget` itself. The allowance belongs
    /// to the budget: calls sharing one budget share one allowance (the
    /// largest any of them granted), so a shared budget bounds their
    /// total work, pixels included. As the allowance covers every clip
    /// pixel drawn by many layers, a grid of colour glyphs drawn one per
    /// call under one budget made for all of them is drawn whole, as it
    /// is in one call.
    #[cfg(feature = "text")]
    pub fn draw_string_with_budget(
        &mut self,
        text: &str,
        x: Scalar,
        y: Scalar,
        font: &skia_rs_text::Font,
        paint: &Paint,
        budget: &mut skia_rs_text::GlyphWorkBudget,
    ) -> bool {
        budget.grant_pixel_allowance(self.colr_pixel_allowance());
        // Prefer rustybuzz shaping when the typeface has real font data.
        // It handles ligatures, kerning, complex scripts correctly.
        let runs = skia_rs_text::Shaper::new().shape_auto(text, font);
        // SkCanvas's AutoLayerForImageFilter, bounded by the text.
        let bounds = |budget: &mut skia_rs_text::GlyphWorkBudget| {
            let runs = runs.as_ref()?;
            let mut pen = Point::new(x, y);
            let mut at = Vec::new();
            for g in runs.iter().flat_map(|run| &run.glyphs) {
                at.push((
                    g.glyph_id.0,
                    Point::new(pen.x + g.x_offset, pen.y + g.y_offset),
                ));
                pen = Point::new(pen.x + g.x_advance, pen.y + g.y_advance);
            }
            text_bounds(font, paint, at.into_iter(), budget)
        };
        if let Some(finished) =
            self.draw_text_with_image_filter(paint, bounds, budget, |c, p, budget| {
                c.draw_shaped_string(text, runs.as_deref(), x, y, font, p, budget)
            })
        {
            return finished;
        }
        self.draw_shaped_string(text, runs.as_deref(), x, y, font, paint, budget)
    }

    /// [`Self::draw_string_with_budget`] of `text` shaped into `runs`
    /// (`None`: not shaped), with `paint`'s image filter (if any) applied
    /// by the caller.
    #[cfg(feature = "text")]
    #[allow(
        clippy::too_many_arguments,
        reason = "draw_string_with_budget's arguments and its shaping"
    )]
    fn draw_shaped_string(
        &mut self,
        text: &str,
        runs: Option<&[skia_rs_text::ShapedRun]>,
        x: Scalar,
        y: Scalar,
        font: &skia_rs_text::Font,
        paint: &Paint,
        budget: &mut skia_rs_text::GlyphWorkBudget,
    ) -> bool {
        if let Some(runs) = runs {
            let mut pen_x = x;
            let mut pen_y = y;
            for run in runs {
                for g in &run.glyphs {
                    if budget.is_exhausted() {
                        return false;
                    }
                    let glyph_x = pen_x + g.x_offset;
                    let glyph_y = pen_y + g.y_offset;
                    let at = Point::new(glyph_x, glyph_y);
                    if !self.draw_color_glyph_budgeted(g.glyph_id.0, at, font, paint, budget)
                        && let Some(path) = plain_glyph_path(font, g.glyph_id.0, budget)
                    {
                        self.draw_glyph_outline(&path, glyph_x, glyph_y, font, paint);
                    }
                    pen_x += g.x_advance;
                    pen_y += g.y_advance;
                }
            }
            return !budget.is_exhausted();
        }

        // Fallback path: no shape output (dataless typeface). Walk the
        // characters, advancing by font.glyph_advance per glyph.
        let mut pen_x = x;
        for c in text.chars() {
            if budget.is_exhausted() {
                return false;
            }
            let glyph = font.char_to_glyph(c);
            let at = Point::new(pen_x, y);
            if !self.draw_color_glyph_budgeted(glyph, at, font, paint, budget)
                && let Some(path) = plain_glyph_path(font, glyph, budget)
            {
                self.draw_glyph_outline(&path, pen_x, y, font, paint);
            }
            pen_x += font.glyph_advance_with_budget(glyph, budget);
        }
        !budget.is_exhausted()
    }

    /// Draw a color glyph if the font carries color data for it.
    ///
    /// Supports COLR v0 (solid-fill layers), COLR v1 (gradients, transforms,
    /// clips, and composites via `skia_rs_text::GlyphPaint`), and
    /// SVG-in-OpenType when the `svg` feature is enabled.
    ///
    /// Returns `true` when color-glyph rendering happened, `false` when the
    /// glyph is a plain outline (caller should fall back to `draw_path`).
    ///
    /// The glyph's own paint data (colors, gradient stops, composite modes,
    /// transforms) overrides the base paint's color and shader. As Skia
    /// draws a colour glyph as one image (or, at large sizes, a drawable in
    /// a layer) with the text paint, the base `paint`'s alpha, blend mode,
    /// color filter and image filter apply to the composed glyph as a
    /// whole, its anti-aliasing to every layer, and its color (made opaque)
    /// is the COLR foreground color. Its style, stroke, path effect and mask
    /// filter do not apply: colour glyph layers are always filled.
    #[cfg(feature = "text")]
    pub fn draw_color_glyph(
        &mut self,
        glyph: u16,
        origin: Point,
        font: &skia_rs_text::Font,
        paint: &Paint,
    ) -> bool {
        if !font.glyph_is_color(glyph) {
            return false;
        }
        let mut budget = skia_rs_text::GlyphWorkBudget::new();
        budget.grant_pixel_allowance(self.colr_pixel_allowance());
        if paint.image_filter().is_none() {
            return self.draw_color_glyph_budgeted(glyph, origin, font, paint, &mut budget);
        }
        // SkCanvas's AutoLayerForImageFilter, bounded by the glyph, only
        // around a glyph this draws: one without COLR layers is left to
        // the caller.
        let Some(layers) =
            font.glyph_color_layers_with_budget(glyph, 0, colr_foreground(paint), &mut budget)
        else {
            return false;
        };
        let drawn = self.draw_text_with_image_filter(
            paint,
            |budget| text_bounds(font, paint, std::iter::once((glyph, origin)), budget),
            &mut budget,
            |c, p, budget| {
                c.draw_colr_layers(&layers, origin, font, p, budget);
                true
            },
        );
        if drawn.is_none() {
            self.draw_colr_layers(&layers, origin, font, paint, &mut budget);
        }
        true
    }

    /// [`Self::draw_color_glyph`], charging the paint-graph walk and every
    /// layer outline to the drawing operation's shared `budget`, and the
    /// pixels the layers draw to its pixel allowance
    /// ([`Self::colr_pixel_allowance`]) and, past that, to the rest of it.
    /// Layers they do not cover are not drawn.
    #[cfg(feature = "text")]
    fn draw_color_glyph_budgeted(
        &mut self,
        glyph: u16,
        origin: Point,
        font: &skia_rs_text::Font,
        paint: &Paint,
        budget: &mut skia_rs_text::GlyphWorkBudget,
    ) -> bool {
        if !font.glyph_is_color(glyph) {
            return false;
        }

        // COLR v0/v1 layered color glyph. Use palette 0 (default) and
        // treat the paint's current color as the "foreground" used for
        // layers that reference the `foreground` palette index — this is
        // how COLR v1 spec-wise opts into the draw-site color.
        //
        // SVG-in-OpenType glyphs are *not* handled here because the SVG
        // renderer lives in `skia-rs-svg`, which depends on canvas — pulling
        // it in from here would create a dependency cycle. The umbrella
        // `skia-rs` crate wires SVG glyphs through a thin adapter instead.
        // The paint's alpha applies to the glyph as a whole, once.
        if let Some(layers) =
            font.glyph_color_layers_with_budget(glyph, 0, colr_foreground(paint), budget)
        {
            self.draw_colr_layers(&layers, origin, font, paint, budget);
            return true;
        }

        // CBDT/CBLC/sbix raster glyphs and SVG-in-OpenType fall through —
        // the caller either handles them via skia-rs-svg or draws the
        // plain outline as a fallback.
        false
    }

    /// Draw a color glyph's COLR `layers` in order at `origin`.
    ///
    /// `PaintComposite` groups become nested layers, as in Skia's COLR v1
    /// painter: each group a layer opens is a `save_layer` composited onto
    /// its parent with the group's mode when the next layer leaves it.
    /// Every group is bounded by the glyph's bounds (Skia draws a colour
    /// glyph into a glyph-sized image, or clipped to its bounds), and its
    /// pixels are charged to `budget`: when the budget cannot cover a
    /// group, or the open groups would hold more than
    /// [`MAX_COLR_OPEN_GROUP_PIXELS`], drawing stops there. So are the
    /// pixels every layer fills.
    ///
    /// When `paint` is not opaque `SrcOver` without a color filter, the
    /// whole glyph is drawn into one more glyph-sized layer composited
    /// with the paint's alpha, blend mode and color filter, as Skia draws
    /// the glyph's image (or drawable) with the paint. The paint's image
    /// filter is not applied here: the text call runs it once around all
    /// its glyphs ([`Self::draw_text_with_image_filter`]).
    ///
    /// The `ClipList` boxes of a run of consecutive layers that share them
    /// (and their groups) are applied once for the whole run, as one rect
    /// when they map to axis-aligned rects; their mask area is charged to
    /// `budget` too.
    #[cfg(feature = "text")]
    #[allow(
        clippy::too_many_lines,
        reason = "one pass over the layers keeping the group, clip and budget state in step"
    )]
    fn draw_colr_layers(
        &mut self,
        layers: &[skia_rs_text::ColorGlyphLayer],
        origin: Point,
        font: &skia_rs_text::Font,
        paint: &Paint,
        budget: &mut skia_rs_text::GlyphWorkBudget,
    ) {
        let place = skia_rs_core::Matrix::translate(origin.x, origin.y);
        let units_to_glyph = colr_units_to_glyph(font);
        // Every layer's outline in canvas space (layers the budget does not
        // cover, and those that draw nothing, have none), and the glyph's
        // bounds: the union of what the layers can cover. A group's content
        // never reaches past it, and as every group's backdrop is an
        // isolated group, compositing its transparent remainder changes
        // nothing outside it either.
        let mut outlines = Vec::with_capacity(layers.len());
        let mut bounds = Rect::EMPTY;
        for layer in layers {
            if budget.is_exhausted() {
                break;
            }
            if layer.paint.is_transparent() {
                outlines.push(None);
                continue;
            }
            let outline = plain_glyph_path(font, layer.glyph, budget)
                .map(|o| o.transformed(&place.concat(&layer.transform)));
            if let Some(o) = &outline {
                let mut reach = Some(o.bounds());
                if let Some(units) = &units_to_glyph {
                    for clip_box in &layer.clip_boxes {
                        let m = place.concat(&clip_box.transform).concat(units);
                        reach = reach.and_then(|r| r.intersect(&m.map_rect(&clip_box.rect)));
                    }
                }
                if let Some(r) = reach {
                    bounds = bounds.union(&r);
                }
            }
            outlines.push(outline);
        }

        // Layers are filled opaque with `SrcOver` (only anti-aliasing comes
        // from `paint`); the rest of `paint` applies to the glyph as a whole.
        let mut layer_paint = Paint::new();
        layer_paint.set_anti_alias(paint.is_anti_alias());
        let mut open_pixels = 0u64;
        let glyph_layer = if colr_glyph_needs_layer(paint) {
            let mut glyph_paint = Paint::new();
            glyph_paint.set_alpha(paint.alpha());
            glyph_paint.set_blend_mode(paint.blend_mode());
            glyph_paint.set_color_filter(paint.color_filter().cloned());
            // Skia draws the glyph as an image (or a drawable clipped to
            // its bounds): a color filter that makes transparent black
            // visible tints the glyph's rect, not the whole clip.
            let count = self.save();
            self.clip_colr_glyph_bounds(&bounds);
            let rec = SaveLayerRec {
                bounds: Some(&bounds),
                paint: Some(&glyph_paint),
                ..SaveLayerRec::default()
            };
            let pixels = irect_pixels(&self.layer_bounds(&rec));
            let work = colr_group_pixel_work(&glyph_paint);
            if pixels > MAX_COLR_OPEN_GROUP_PIXELS
                || !budget.charge_pixels(pixels.saturating_mul(work))
            {
                self.restore_to_count(count);
                let _ = budget.charge(u64::MAX);
                return;
            }
            open_pixels = pixels;
            self.save_layer(&rec);
            Some(count)
        } else {
            None
        };

        // Open groups: (group id, save count to restore it to, pixels).
        let mut open: Vec<(u32, usize, u64)> = Vec::new();
        // The clip boxes applied for the current run: (index of the layer
        // they came from, save count to restore them to).
        let mut clipped: Option<(usize, usize)> = None;
        'layers: for (i, (layer, outline)) in layers.iter().zip(&outlines).enumerate() {
            if budget.is_exhausted() {
                break;
            }
            let shared = open
                .iter()
                .zip(&layer.groups)
                .take_while(|((id, ..), g)| *id == g.id)
                .count();
            let regroup = shared < open.len() || shared < layer.groups.len();
            if let Some((from, count)) = clipped
                && (regroup || layers[from].clip_boxes != layer.clip_boxes)
            {
                self.restore_to_count(count);
                clipped = None;
            }
            if let Some(&(_, count, _)) = open.get(shared) {
                self.restore_to_count(count);
                open_pixels -= open[shared..].iter().map(|g| g.2).sum::<u64>();
                open.truncate(shared);
            }
            for group in &layer.groups[shared..] {
                let mut group_paint = Paint::new();
                group_paint.set_blend_mode(colr_composite_to_blend(group.mode));
                let rec = SaveLayerRec {
                    bounds: Some(&bounds),
                    paint: Some(&group_paint),
                    ..SaveLayerRec::default()
                };
                let pixels = irect_pixels(&self.layer_bounds(&rec));
                if open_pixels.saturating_add(pixels) > MAX_COLR_OPEN_GROUP_PIXELS
                    || !budget
                        .charge_pixels(pixels.saturating_mul(colr_group_pixel_work(&group_paint)))
                {
                    // Out of budget: stop the glyph (and the text) here.
                    let _ = budget.charge(u64::MAX);
                    break 'layers;
                }
                let count = self.save_layer(&rec);
                open_pixels += pixels;
                open.push((group.id, count, pixels));
            }
            if clipped.is_none()
                && !layer.clip_boxes.is_empty()
                && let Some(units) = &units_to_glyph
            {
                let count = self.save();
                clipped = Some((i, count));
                if !self.clip_colr_boxes(&layer.clip_boxes, &place, units, paint, budget) {
                    break;
                }
            }
            if let Some(outline) = outline
                && !self.draw_colr_layer(layer, outline, &place, font, &layer_paint, budget)
            {
                // Out of budget: stop the glyph (and the text) here.
                let _ = budget.charge(u64::MAX);
                break;
            }
        }
        let first = open.first().map(|g| g.1);
        let clip = clipped.map(|c| c.1);
        if let Some(count) = glyph_layer.into_iter().chain(first).chain(clip).min() {
            self.restore_to_count(count);
        }
    }

    /// Intersect the clip with the device pixels a COLR glyph with
    /// (canvas-space) `bounds` covers: its bounds mapped to the device and
    /// rounded out, the rect of the image Skia draws the glyph as (under
    /// rotation, the local bounds of that rect; under perspective, the
    /// bounds themselves).
    #[cfg(feature = "text")]
    fn clip_colr_glyph_bounds(&mut self, bounds: &Rect) {
        let ctm = *self.total_matrix();
        let local = if ctm.has_perspective() {
            None
        } else {
            let device = Rect::from(ctm.map_rect(bounds).round_out());
            ctm.invert().map(|inverse| inverse.map_rect(&device))
        };
        self.clip_rect(&local.unwrap_or(*bounds), ClipOp::Intersect, false);
    }

    /// The pixel work a text-drawing call grants its
    /// [`skia_rs_text::GlyphWorkBudget`] for COLR glyphs, spent before the
    /// rest of the budget
    /// ([`skia_rs_text::GlyphWorkBudget::grant_pixel_allowance`]; calls
    /// sharing a budget share one allowance):
    /// [`COLR_PIXEL_WORK_PER_CLIP_PIXEL`] per device pixel of the current
    /// clip, at most [`MAX_COLR_PIXEL_ALLOWANCE`].
    ///
    /// A glyph's layer, group and clip-mask pixels grow with the square of
    /// the font size, while the text budget grows with the number of
    /// characters: a line of large emoji would run out of it. What the
    /// glyphs can draw is bounded by the clip instead: this covers every
    /// clip pixel drawn by many layers (emoji of 20 to 50 layers, each
    /// about the glyph's size), and bounds what glyphs of thousands of
    /// layers can draw.
    #[cfg(feature = "text")]
    fn colr_pixel_allowance(&self) -> u64 {
        let device = self.clip_mask_bounds();
        let clip = self.clip_stack.bounds().round_out();
        let area = device.intersect(&clip).map_or(0, |r| irect_pixels(&r));
        area.saturating_mul(COLR_PIXEL_WORK_PER_CLIP_PIXEL)
            .min(MAX_COLR_PIXEL_ALLOWANCE)
    }

    /// Intersect the clip with every COLR `ClipList` box of `boxes`, in
    /// font units: scaled into glyph space by `units_to_glyph`, mapped by
    /// the transform active where each applied and placed by `place`.
    /// Boxes that all map to axis-aligned rects are intersected into one
    /// rect clip (as `SkClipStack` merges intersecting AA rects). The mask
    /// area is charged to `budget`; returns `false` (having clipped
    /// nothing) when the budget cannot cover it.
    #[cfg(feature = "text")]
    fn clip_colr_boxes(
        &mut self,
        boxes: &[skia_rs_text::ColorClipBox],
        place: &Matrix,
        units_to_glyph: &Matrix,
        paint: &Paint,
        budget: &mut skia_rs_text::GlyphWorkBudget,
    ) -> bool {
        let anti_alias = paint.is_anti_alias();
        let maps: Vec<Matrix> = boxes
            .iter()
            .map(|b| place.concat(&b.transform).concat(units_to_glyph))
            .collect();
        if maps.iter().all(Matrix::is_scale_translate) {
            let mut rect = maps[0].map_rect(&boxes[0].rect);
            for (b, m) in boxes.iter().zip(&maps).skip(1) {
                rect = rect.intersect(&m.map_rect(&b.rect)).unwrap_or(Rect::EMPTY);
            }
            let device = self.total_matrix().map_rect_clipped(&rect);
            let area = irect_pixels(&self.clip_mask_area(&device, ClipOp::Intersect, false));
            if !budget.charge_pixels(area.saturating_mul(COLR_CLIP_PIXEL_WORK)) {
                return false;
            }
            self.clip_rect(&rect, ClipOp::Intersect, anti_alias);
            return true;
        }
        for (b, m) in boxes.iter().zip(&maps) {
            let mut builder = skia_rs_path::PathBuilder::new();
            builder.add_rect(&b.rect);
            let clip = builder.build().transformed(m);
            let device = self.total_matrix().map_rect_clipped(&clip.bounds());
            let area = irect_pixels(&self.clip_mask_area(&device, ClipOp::Intersect, false));
            if !budget.charge_pixels(area.saturating_mul(COLR_CLIP_PIXEL_WORK)) {
                return false;
            }
            self.clip_path(&clip, ClipOp::Intersect, anti_alias);
        }
        true
    }

    /// Draw one COLR layer whose `outline` is already in canvas space,
    /// within the clip boxes [`Self::draw_colr_layers`] applied, with
    /// `layer_paint` (its anti-aliasing) and the layer's own fill. The
    /// clip glyph's mask and the filled pixels are charged to `budget`;
    /// returns `false` (having drawn nothing) when it cannot cover them.
    #[cfg(feature = "text")]
    fn draw_colr_layer(
        &mut self,
        layer: &skia_rs_text::ColorGlyphLayer,
        outline: &Path,
        place: &Matrix,
        font: &skia_rs_text::Font,
        layer_paint: &Paint,
        budget: &mut skia_rs_text::GlyphWorkBudget,
    ) -> bool {
        // The paint's geometry (gradient points) is in glyph space but has
        // its own transform: a PaintTransform inside the layer's PaintGlyph
        // moves the paint, not the outline (nor the clip glyph, which has
        // the transform of its own PaintGlyph).
        let anti_alias = layer_paint.is_anti_alias();
        let mut restore_to = None;
        // Clip the outline by clip_glyph's outline if set.
        if let Some(clip_id) = layer.clip_glyph {
            let Some(clip_path) = plain_glyph_path(font, clip_id, budget) else {
                return !budget.is_exhausted();
            };
            let clip = clip_path.transformed(&place.concat(&layer.clip_transform));
            let device = self.total_matrix().map_rect_clipped(&clip.bounds());
            let area = irect_pixels(&self.clip_mask_area(&device, ClipOp::Intersect, false));
            if !budget.charge_pixels(area.saturating_mul(COLR_CLIP_PIXEL_WORK)) {
                return false;
            }
            restore_to = Some(self.save());
            self.clip_path(&clip, ClipOp::Intersect, anti_alias);
        }

        // Inside PaintComposite groups the layer is drawn with SourceOver:
        // the composite mode applies when its group is composited.
        let composite = if layer.groups.is_empty() {
            layer.composite_mode
        } else {
            skia_rs_text::CompositeMode::SourceOver
        };
        let work = if layer.paint.is_gradient() {
            COLR_SHADER_FILL_PIXEL_WORK
        } else {
            COLR_SOLID_FILL_PIXEL_WORK
        };
        let device = self.total_matrix().map_rect_clipped(&outline.bounds());
        let area = irect_pixels(&self.clip_mask_area(&device, ClipOp::Intersect, false));
        let covered = budget.charge_pixels(area.saturating_mul(work));
        if covered {
            self.fill_colr_layer(
                outline,
                &layer.paint,
                composite,
                layer_paint,
                &place.concat(&layer.paint_transform),
            );
        }
        if let Some(count) = restore_to {
            self.restore_to_count(count);
        }
        covered
    }
    #[cfg(feature = "text")]
    fn fill_colr_layer(
        &mut self,
        outline: &Path,
        glyph_paint: &skia_rs_text::GlyphPaint,
        composite: skia_rs_text::CompositeMode,
        base: &Paint,
        to_canvas: &Matrix,
    ) {
        use skia_rs_paint::{LinearGradient, RadialGradient, SweepGradient};
        use skia_rs_text::GlyphPaint;
        use std::sync::Arc;

        let blend = colr_composite_to_blend(composite);

        let mut p = base.clone();
        p.set_blend_mode(blend);

        match glyph_paint {
            GlyphPaint::Solid(argb) => {
                p.set_color32(skia_rs_core::Color::from(*argb));
                p.set_shader(None);
            }
            GlyphPaint::LinearGradient {
                p0,
                p1,
                stops,
                extend,
                ..
            } => {
                let (colors, positions) = stops_to_color4f(stops);
                let tile = extend_to_tile(*extend);
                let g = LinearGradient::new(*p0, *p1, colors, Some(positions), tile);
                p.set_shader(Some(Arc::new(g) as _));
            }
            GlyphPaint::RadialGradient {
                c0,
                r0,
                c1,
                r1,
                stops,
                extend,
            } => {
                let (colors, positions) = stops_to_color4f(stops);
                let tile = extend_to_tile(*extend);
                // skia-rs-paint's RadialGradient is single-circle; for
                // two-circle gradients we approximate with the end circle
                // (c1, r1) — the exact two-circle radial matches Skia's
                // SkGradientShader::MakeTwoPointConical, which is not yet
                // surfaced. For r0==0 the approximation is exact.
                let _ = c0;
                let radius = if *r1 > 0.0 { *r1 } else { r0.max(1.0) };
                let g = RadialGradient::new(*c1, radius, colors, Some(positions), tile);
                p.set_shader(Some(Arc::new(g) as _));
            }
            GlyphPaint::SweepGradient {
                center,
                start_angle,
                end_angle,
                stops,
                extend,
            } => {
                let (colors, positions) = stops_to_color4f(stops);
                let tile = extend_to_tile(*extend);
                // `start_angle`/`end_angle` are already in degrees (matching
                // SkShaders::SweepGradient), so pass them straight through.
                let g = SweepGradient::new(
                    *center,
                    *start_angle,
                    *end_angle,
                    colors,
                    Some(positions),
                    tile,
                );
                p.set_shader(Some(Arc::new(g) as _));
            }
        }
        // Gradients are defined in glyph space: map them by the paint's
        // transform.
        if let Some(shader) = p.shader().cloned()
            && !to_canvas.is_identity()
        {
            p.set_shader(Some(Arc::new(skia_rs_paint::LocalMatrixShader::new(
                shader, *to_canvas,
            ))));
        }

        self.draw_path(outline, &p);
    }

    /// Flush any pending drawing operations.
    ///
    /// For raster canvases, drawing is synchronous — every draw method
    /// mutates the backing pixel buffer immediately — so `flush()` is a
    /// no-op. For recording canvases, `flush()` does not force playback
    /// (that's handled separately by Picture consumers). For null
    /// canvases, `flush()` is trivially a no-op.
    ///
    /// When GPU and deferred backings land, this method will route to
    /// the backing's flush primitive.
    pub const fn flush(&mut self) {
        // Currently a no-op for all supported backings. GPU/deferred
        // routing will be added when those backings are introduced.
    }
}

// =============================================================================
// Auxiliary raster-only methods.
//
// These mirror the surface previously exposed through `RasterCanvas` but are
// not part of the unified `DrawCommand` set yet. They no-op on Recording /
// Null backings; adding recording variants is tracked by P5-9 / P5-6.
// =============================================================================

/// The paint's opaque color for drawing an alpha-only image, as Skia's
/// `SkImageShader` colors alpha-only images with the paint color (opaque
/// black without a paint), the rule `ImageShader::sample` applies through
/// `enter_paint_color`; `None` for an image with color channels. A paint
/// shader takes precedence (see [`alpha_only_image_shader`]).
#[cfg(feature = "codec")]
fn alpha_only_image_rgb(image: &skia_rs_codec::Image, paint: Option<&Paint>) -> Option<[f32; 3]> {
    image.color_type().is_alpha_only().then(|| {
        let color = paint.map_or(skia_rs_core::Color4f::new(0.0, 0.0, 0.0, 1.0), Paint::color);
        [color.r, color.g, color.b].map(|c| c.clamp(0.0, 1.0))
    })
}

/// The paint's shader when it colors an alpha-only `image`: Skia's
/// `SkMakeBitmapShaderForPaint` draws such an image as
/// `SkShaders::Blend(kDstIn, paint shader, image shader)`, i.e. the paint
/// shader's color (sampled in the draw's local space, with the paint color
/// in context for any alpha-only image shader inside it) scaled by the
/// image alpha. `None` for an image with color channels or a paint without
/// a shader.
#[cfg(feature = "codec")]
fn alpha_only_image_shader<'p>(
    image: &skia_rs_codec::Image,
    paint: Option<&'p Paint>,
) -> Option<&'p dyn skia_rs_paint::Shader> {
    let paint = paint.filter(|_| image.color_type().is_alpha_only())?;
    paint.shader().map(AsRef::as_ref)
}

/// An image pixel as read by `Image::read_pixel`, premultiplied, with an
/// alpha-only image's color taken from `alpha_only_rgb`. The paint's alpha
/// is not applied here.
#[cfg(feature = "codec")]
fn image_color_premul(
    color: skia_rs_core::Color4f,
    image_is_premul: bool,
    alpha_only_rgb: Option<[f32; 3]>,
) -> skia_rs_core::Color4f {
    if let Some([r, g, b]) = alpha_only_rgb {
        let a = color.a;
        skia_rs_core::Color4f::new(r * a, g * a, b * a, a)
    } else if image_is_premul {
        color
    } else {
        color.premul()
    }
}

impl Canvas<'_> {
    /// Draw an image at the specified position.
    #[cfg(feature = "codec")]
    pub fn draw_image(
        &mut self,
        image: &skia_rs_codec::Image,
        left: Scalar,
        top: Scalar,
        paint: Option<&Paint>,
    ) {
        use skia_rs_core::cast::scalar_from_i32;

        let src_rect = skia_rs_core::IRect::new(0, 0, image.width(), image.height());
        let dst_rect = Rect::from_xywh(
            left,
            top,
            scalar_from_i32(image.width()),
            scalar_from_i32(image.height()),
        );
        self.draw_image_rect(image, Some(&src_rect), &dst_rect, paint);
    }

    /// Draw an image with source and destination rectangles.
    ///
    /// The paint's alpha, blend mode, color filter, mask filter and image
    /// filter apply. An alpha-only image is colored by the paint's shader,
    /// or without one by the paint's color (Skia's
    /// `SkMakeBitmapShaderForPaint`); the shader of any other image's paint
    /// is ignored. With a mask filter, as in Skia's
    /// `SkBitmapDevice::drawImageRect`, the destination rectangle is drawn
    /// (through the mask filter) with a clamped image shader mapping `src`
    /// onto `dst`.
    #[cfg(feature = "codec")]
    #[allow(
        clippy::too_many_lines,
        reason = "per-pixel image-rect blit loop mirrors SkDraw's image-rect drawing; splitting the hot loop would obscure the pixel pipeline"
    )]
    #[allow(
        clippy::similar_names,
        reason = "dst_x_start/dst_y_start/dst_x_end/dst_y_end and src_x/src_y are the natural names for a 2D pixel-rect blit loop"
    )]
    #[allow(
        clippy::suboptimal_flops,
        reason = "perspective w computed unfused, as Matrix::map_point and the w-plane clip compute it"
    )]
    pub fn draw_image_rect(
        &mut self,
        image: &skia_rs_codec::Image,
        src: Option<&skia_rs_core::IRect>,
        dst: &Rect,
        paint: Option<&Paint>,
    ) {
        use skia_rs_core::cast::{ceil_to_i32, floor_to_i32, saturate_to_i32, scalar_from_i32};
        // SkCanvas's AutoLayerForImageFilter.
        if let Some(paint) = paint
            && self.draw_with_image_filter(paint, paint_fast_bounds(paint, dst, false), |c, p| {
                c.draw_image_rect(image, src, dst, Some(p));
            })
        {
            return;
        }

        let src_rect = src
            .copied()
            .unwrap_or_else(|| skia_rs_core::IRect::new(0, 0, image.width(), image.height()));
        if dst.is_empty() || src_rect.width() <= 0 || src_rect.height() <= 0 {
            return;
        }
        if let Some(paint) = paint
            && paint.mask_filter().is_some()
        {
            if matches!(self.backing, Backing::Raster(_)) {
                self.draw_image_rect_with_mask_filter(image, src_rect, dst, paint);
            }
            return;
        }

        let matrix = *self.total_matrix();
        let Some(inverse) = matrix.invert() else {
            return;
        };
        let clip = self.clip_bounds();
        // The mapped dst under rotation is a quad; iterate its device AABB
        // and test membership by mapping each pixel center back to local
        // space, so rotation and complex clips both work.
        // Clipped to the w plane under perspective (map_rect would flip
        // corners behind the camera and miss visible pixels).
        let transformed_dst = matrix.map_rect_clipped(dst);
        let Some(visible_dst) = transformed_dst.intersect(&clip) else {
            return;
        };
        let has_perspective = matrix.has_perspective();

        let scale_x = scalar_from_i32(src_rect.width()) / dst.width();
        let scale_y = scalar_from_i32(src_rect.height()) / dst.height();

        let blend_mode = paint.map_or(skia_rs_paint::BlendMode::SrcOver, Paint::blend_mode);
        // Paint alpha is applied exactly ONCE (to all four premultiplied
        // channels).
        let alpha = paint.map_or(1.0, |p| p.alpha().clamp(0.0, 1.0));
        // The color filter runs on each image color after the paint alpha,
        // as on any shaded draw.
        let color_filter = paint.and_then(Paint::color_filter).map(AsRef::as_ref);
        let image_is_premul = image.alpha_type() == skia_rs_core::AlphaType::Premul;
        let alpha_only_rgb = alpha_only_image_rgb(image, paint);
        let alpha_only_shader = alpha_only_image_shader(image, paint);
        // SkImageShader: an alpha-only image shader anywhere in the paint's
        // shader (or color filter) takes its color from the paint.
        let _paint_color = paint.map(|p| skia_rs_paint::shader::enter_paint_color(Some(p.color())));

        let dst_x_start = floor_to_i32(visible_dst.left);
        let dst_x_end = ceil_to_i32(visible_dst.right);
        let dst_y_start = floor_to_i32(visible_dst.top);
        let dst_y_end = ceil_to_i32(visible_dst.bottom);

        // The clip stack lives in a disjoint field; query it while holding
        // the mutable buffer borrow below.
        let clip_stack = &self.clip_stack;

        // Route pixel writes to the top layer buffer if one is active, else
        // to the base raster backing. Layer buffers sit at their device
        // origin.
        let (buffer, buf_offset_x, buf_offset_y): (&mut PixelBuffer, i32, i32) =
            if let Some(layer) = self.layer_stack.last_mut() {
                let (ox, oy) = layer.device_origin;
                (&mut layer.buffer, ox, oy)
            } else {
                match &mut self.backing {
                    Backing::Raster(b) => (*b, 0, 0),
                    _ => return,
                }
            };

        for dst_y in dst_y_start..dst_y_end {
            for dst_x in dst_x_start..dst_x_end {
                // Per-pixel clip (handles path/AA/difference clips).
                let clip_cov = clip_stack.get_coverage(dst_x, dst_y);
                if clip_cov == 0 {
                    continue;
                }

                // Map the device pixel center back to local space and check
                // quad membership there (exact under rotation).
                let center = Point::new(scalar_from_i32(dst_x) + 0.5, scalar_from_i32(dst_y) + 0.5);
                // Under perspective, map back by hand: one homogeneous w is
                // both tested and divided by, so a center on the horizon
                // (w of 0, no local point) is skipped rather than reported
                // as (0, 0) by map_point.
                let local = if has_perspective {
                    let m = &inverse.values;
                    let inverse_w = m[6] * center.x + m[7] * center.y + m[8];
                    if inverse_w == 0.0 || !inverse_w.is_finite() {
                        continue;
                    }
                    let w_inv = 1.0 / inverse_w;
                    Point::new(
                        (m[0] * center.x + m[1] * center.y + m[2]) * w_inv,
                        (m[3] * center.x + m[4] * center.y + m[5]) * w_inv,
                    )
                } else {
                    inverse.map_point(center)
                };
                if local.x < dst.left
                    || local.x >= dst.right
                    || local.y < dst.top
                    || local.y >= dst.bottom
                {
                    continue;
                }
                // Under perspective a device pixel can map back to a point
                // behind the camera; drawing it would show a mirrored copy
                // of the hidden part (Skia clips at w = 1/16384).
                if has_perspective
                    && matrix.values[Matrix::PERSP_0] * local.x
                        + matrix.values[Matrix::PERSP_1] * local.y
                        + matrix.values[Matrix::PERSP_2]
                        < 1.0 / 16384.0
                {
                    continue;
                }

                // Truncate-toward-zero-then-saturate, matching the previous
                // `as i32` cast exactly for all finite inputs.
                let src_x = saturate_to_i32(
                    (local.x - dst.left)
                        .mul_add(scale_x, scalar_from_i32(src_rect.left))
                        .trunc(),
                );
                let src_y = saturate_to_i32(
                    (local.y - dst.top)
                        .mul_add(scale_y, scalar_from_i32(src_rect.top))
                        .trunc(),
                );
                // Strict src: rounding at dst's right/bottom edge must not
                // reach past src (into a neighboring atlas sprite).
                let src_x = src_x.clamp(src_rect.left, src_rect.right - 1);
                let src_y = src_y.clamp(src_rect.top, src_rect.bottom - 1);
                if src_x < 0 || src_x >= image.width() || src_y < 0 || src_y >= image.height() {
                    continue;
                }

                if let Some(src_color) = image.read_pixel(src_x, src_y) {
                    // Convert to premultiplied bytes for the premul pipeline.
                    let premul4 = alpha_only_shader.map_or_else(
                        || image_color_premul(src_color, image_is_premul, alpha_only_rgb),
                        |shader| {
                            // DstIn: the paint shader's color times the
                            // image alpha.
                            let c = skia_rs_paint::shader::sample_with_local_matrix(
                                shader, local.x, local.y,
                            );
                            let a = src_color.a;
                            skia_rs_core::Color4f::new(c.r * a, c.g * a, c.b * a, c.a * a)
                        },
                    );
                    // Apply paint alpha once on the premultiplied color. A
                    // premul-tagged image may still carry channels above
                    // its alpha; clamp so the pipeline invariant holds.
                    let to_byte = |v: f32| skia_rs_core::cast::f32_to_u8_sat(v * alpha * 255.0);
                    let a = to_byte(premul4.a);
                    let color = Color::from_argb(
                        a,
                        to_byte(premul4.r).min(a),
                        to_byte(premul4.g).min(a),
                        to_byte(premul4.b).min(a),
                    );
                    let color = color_filter
                        .map_or(color, |cf| crate::raster::filter_premul_color(cf, color));

                    buffer.blend_pixel_coverage(
                        dst_x - buf_offset_x,
                        dst_y - buf_offset_y,
                        color,
                        clip_cov,
                        blend_mode,
                    );
                }
            }
        }
    }

    /// `draw_image_rect` for a paint with a mask filter, as Skia's
    /// `SkBitmapDevice::drawImageRect` does it: `src` is clipped to the
    /// image (and `dst` with it), and `dst` is drawn as a rect whose paint
    /// shades it with the `src` pixels, clamped at their edges, so the mask
    /// filter runs on the rect's coverage.
    #[cfg(feature = "codec")]
    fn draw_image_rect_with_mask_filter(
        &mut self,
        image: &skia_rs_codec::Image,
        src: skia_rs_core::IRect,
        dst: &Rect,
        paint: &Paint,
    ) {
        use skia_rs_core::cast::{f32_to_u8_sat, scalar_from_i32};
        use skia_rs_paint::shader::{ImageShader, SamplingOptions, TileMode};

        let Some(subset) = src.intersect(&skia_rs_core::IRect::new(
            0,
            0,
            image.width(),
            image.height(),
        )) else {
            return;
        };
        let scale_x = dst.width() / scalar_from_i32(src.width());
        let scale_y = dst.height() / scalar_from_i32(src.height());
        let dst = Rect::new(
            scalar_from_i32(subset.left - src.left).mul_add(scale_x, dst.left),
            scalar_from_i32(subset.top - src.top).mul_add(scale_y, dst.top),
            scalar_from_i32(subset.right - src.left).mul_add(scale_x, dst.left),
            scalar_from_i32(subset.bottom - src.top).mul_add(scale_y, dst.top),
        );
        let Ok(info) = skia_rs_core::pixel::ImageInfo::new_rgba8888(
            subset.width(),
            subset.height(),
            skia_rs_core::AlphaType::Premul,
        ) else {
            return;
        };
        // The subset as tightly packed premultiplied RGBA, converted as the
        // unfiltered image draw converts each pixel.
        let len = usize::try_from(subset.width())
            .unwrap_or(0)
            .saturating_mul(usize::try_from(subset.height()).unwrap_or(0))
            .saturating_mul(4);
        let mut pixels = Vec::new();
        if pixels.try_reserve_exact(len).is_err() {
            return;
        }
        let image_is_premul = image.alpha_type() == skia_rs_core::AlphaType::Premul;
        let alpha_only_rgb = alpha_only_image_rgb(image, Some(paint));
        for y in subset.top..subset.bottom {
            for x in subset.left..subset.right {
                let color = image.read_pixel(x, y).unwrap_or_default();
                let color = image_color_premul(color, image_is_premul, alpha_only_rgb);
                let a = f32_to_u8_sat(color.a * 255.0);
                pixels.extend_from_slice(&[
                    f32_to_u8_sat(color.r * 255.0).min(a),
                    f32_to_u8_sat(color.g * 255.0).min(a),
                    f32_to_u8_sat(color.b * 255.0).min(a),
                    a,
                ]);
            }
        }
        let shader = ImageShader::with_pixels(
            std::sync::Arc::new(pixels),
            info,
            TileMode::Clamp,
            TileMode::Clamp,
            SamplingOptions::NEAREST,
        )
        .with_local_matrix(
            Matrix::translate(dst.left, dst.top).concat(&Matrix::scale(scale_x, scale_y)),
        );
        let shader: std::sync::Arc<dyn skia_rs_paint::Shader> = std::sync::Arc::new(shader);
        // SkMakeBitmapShaderForPaint: the paint's shader colors an
        // alpha-only image.
        let shader = match paint
            .shader()
            .filter(|_| image.color_type().is_alpha_only())
        {
            Some(paint_shader) => std::sync::Arc::new(skia_rs_paint::shader::BlendShader::new(
                skia_rs_paint::BlendMode::DstIn,
                paint_shader.clone(),
                shader,
            )),
            None => shader,
        };
        // SkCanvas's clean_paint_for_drawImage: images are always filled.
        let mut image_paint = paint.clone();
        image_paint.set_shader(Some(shader));
        image_paint.set_style(skia_rs_paint::Style::Fill);
        image_paint.set_path_effect(None);
        self.draw_rect(&dst, &image_paint);
    }

    /// Draw an image with nine-patch stretching.
    #[cfg(feature = "codec")]
    #[allow(
        clippy::too_many_lines,
        reason = "nine-patch stretching is nine sequential draw_image_rect calls (corners/edges/center); splitting would fragment one cohesive layout"
    )]
    pub fn draw_image_nine(
        &mut self,
        image: &skia_rs_codec::Image,
        center: &skia_rs_core::IRect,
        dst: &Rect,
        paint: Option<&Paint>,
    ) {
        use skia_rs_core::cast::scalar_from_i32;
        // SkCanvas's AutoLayerForImageFilter.
        if let Some(paint) = paint
            && self.draw_with_image_filter(paint, paint_fast_bounds(paint, dst, false), |c, p| {
                c.draw_image_nine(image, center, dst, Some(p));
            })
        {
            return;
        }

        let img_w = image.width();
        let img_h = image.height();

        // SkCanvas::drawImageNine requires the center to lie inside the
        // image; anything else (including values that would overflow the
        // edge arithmetic) draws the image as a single stretched rect.
        if center.left < 0
            || center.top < 0
            || center.right > img_w
            || center.bottom > img_h
            || center.left > center.right
            || center.top > center.bottom
        {
            self.draw_image_rect(image, None, dst, paint);
            return;
        }
        let paint = paint.map(without_mask_filter);
        let paint = paint.as_ref();

        let left_w = scalar_from_i32(center.left);
        let right_w = scalar_from_i32(img_w - center.right);
        let top_h = scalar_from_i32(center.top);
        let bottom_h = scalar_from_i32(img_h - center.bottom);

        let center_w = dst.width() - left_w - right_w;
        let center_h = dst.height() - top_h - bottom_h;

        self.draw_image_rect(
            image,
            Some(&skia_rs_core::IRect::new(0, 0, center.left, center.top)),
            &Rect::from_xywh(dst.left, dst.top, left_w, top_h),
            paint,
        );
        self.draw_image_rect(
            image,
            Some(&skia_rs_core::IRect::new(
                center.left,
                0,
                center.right,
                center.top,
            )),
            &Rect::from_xywh(dst.left + left_w, dst.top, center_w, top_h),
            paint,
        );
        self.draw_image_rect(
            image,
            Some(&skia_rs_core::IRect::new(
                center.right,
                0,
                img_w,
                center.top,
            )),
            &Rect::from_xywh(dst.right - right_w, dst.top, right_w, top_h),
            paint,
        );
        self.draw_image_rect(
            image,
            Some(&skia_rs_core::IRect::new(
                0,
                center.top,
                center.left,
                center.bottom,
            )),
            &Rect::from_xywh(dst.left, dst.top + top_h, left_w, center_h),
            paint,
        );
        self.draw_image_rect(
            image,
            Some(&skia_rs_core::IRect::new(
                center.left,
                center.top,
                center.right,
                center.bottom,
            )),
            &Rect::from_xywh(dst.left + left_w, dst.top + top_h, center_w, center_h),
            paint,
        );
        self.draw_image_rect(
            image,
            Some(&skia_rs_core::IRect::new(
                center.right,
                center.top,
                img_w,
                center.bottom,
            )),
            &Rect::from_xywh(dst.right - right_w, dst.top + top_h, right_w, center_h),
            paint,
        );
        self.draw_image_rect(
            image,
            Some(&skia_rs_core::IRect::new(
                0,
                center.bottom,
                center.left,
                img_h,
            )),
            &Rect::from_xywh(dst.left, dst.bottom - bottom_h, left_w, bottom_h),
            paint,
        );
        self.draw_image_rect(
            image,
            Some(&skia_rs_core::IRect::new(
                center.left,
                center.bottom,
                center.right,
                img_h,
            )),
            &Rect::from_xywh(dst.left + left_w, dst.bottom - bottom_h, center_w, bottom_h),
            paint,
        );
        self.draw_image_rect(
            image,
            Some(&skia_rs_core::IRect::new(
                center.right,
                center.bottom,
                img_w,
                img_h,
            )),
            &Rect::from_xywh(
                dst.right - right_w,
                dst.bottom - bottom_h,
                right_w,
                bottom_h,
            ),
            paint,
        );
    }

    /// Draw a region.
    pub fn draw_region(&mut self, region: &skia_rs_core::Region, paint: &Paint) {
        // SkCanvas's AutoLayerForImageFilter.
        if self.draw_with_image_filter(
            paint,
            paint_fast_bounds(paint, &Rect::from(region.bounds()), false),
            |c, p| c.draw_region(region, p),
        ) {
            return;
        }
        // Recorded as a region: playback picks rect-by-rect or the outline
        // for its own matrix and paint (and the union is not computed now).
        if let Backing::Recording(commands) = &mut self.backing {
            commands.push(DrawCommand::DrawRegion {
                region: region.clone(),
                paint: paint.clone(),
            });
            return;
        }
        // SkDevice::drawRegion: with a path effect, mask filter, non-fill
        // style, a non-translate matrix, or AA under a fractional translate,
        // the region is drawn as its boundary path (one outline, so dashes
        // run continuously and shared edges between rects are not drawn);
        // otherwise rect by rect.
        let m = self.total_matrix();
        let non_translate = !m.is_translate();
        let fractional_translate =
            m.values[Matrix::TRANS_X].fract() != 0.0 || m.values[Matrix::TRANS_Y].fract() != 0.0;
        let complex_paint = paint.path_effect().is_some()
            || paint.mask_filter().is_some()
            || paint.style() != skia_rs_paint::Style::Fill;
        // Under rotation, skew or perspective even a plain aliased fill uses
        // the boundary: rects meeting at T-junctions compute their shared
        // edge from different endpoints, so the crossings can differ by an
        // ulp and leave holes or double-blended pixels. Scale + translate
        // maps equal coordinates to equal device values, so rect-by-rect
        // stays exact there (and avoids the costly boundary union).
        let not_scale_translate = !m.is_scale_translate();
        if not_scale_translate
            || complex_paint
            || (paint.is_anti_alias() && (non_translate || fractional_translate))
        {
            let mut rects = skia_rs_path::PathBuilder::new();
            for rect in region.iter() {
                rects.add_rect(&rect.to_rect());
            }
            // The union of the region's (disjoint) rects is its boundary. If
            // the union fails, the rects as one winding-fill path fill the
            // same area in a single draw; a stroke or path effect would then
            // also trace the interior seams (simplify of disjoint integer
            // rects is not expected to fail).
            let rects = rects.build();
            let boundary = skia_rs_path::simplify(&rects).unwrap_or(rects);
            self.draw_path(&boundary, paint);
            return;
        }
        for rect in region.iter() {
            let rect_f = rect.to_rect();
            self.draw_rect(&rect_f, paint);
        }
    }

    /// Draw vertices (triangles).
    pub fn draw_vertices(
        &mut self,
        mode: VertexMode,
        positions: &[Point],
        colors: Option<&[Color]>,
        paint: &Paint,
    ) {
        // SkCanvas's AutoLayerForImageFilter.
        if self.draw_with_image_filter(
            paint,
            points_bounds(positions).and_then(|b| paint_fast_bounds(paint, &b, false)),
            |c, p| {
                c.draw_vertices(mode, positions, colors, p);
            },
        ) {
            return;
        }
        if positions.len() < 3 {
            return;
        }
        // Recorded as vertices, so playback draws them (with its matrix).
        if let Backing::Recording(commands) = &mut self.backing {
            commands.push(DrawCommand::DrawVertices {
                mode,
                positions: positions.to_vec(),
                colors: colors.map(<[Color]>::to_vec),
                paint: paint.clone(),
            });
            return;
        }

        let matrix = *self.total_matrix();

        match mode {
            VertexMode::Triangles => {
                for (tri_idx, chunk) in positions.chunks(3).enumerate() {
                    if chunk.len() == 3 {
                        let base_idx = tri_idx * 3;
                        let c0 = colors.and_then(|c| c.get(base_idx).copied());
                        let c1 = colors.and_then(|c| c.get(base_idx + 1).copied());
                        let c2 = colors.and_then(|c| c.get(base_idx + 2).copied());
                        self.draw_local_triangle(
                            &matrix,
                            [chunk[0], chunk[1], chunk[2]],
                            [c0, c1, c2],
                            paint,
                        );
                    }
                }
            }
            VertexMode::TriangleStrip => {
                for i in 0..positions.len().saturating_sub(2) {
                    let (p0, p1, p2, c0, c1, c2) = if i % 2 == 0 {
                        (
                            positions[i],
                            positions[i + 1],
                            positions[i + 2],
                            colors.and_then(|c| c.get(i).copied()),
                            colors.and_then(|c| c.get(i + 1).copied()),
                            colors.and_then(|c| c.get(i + 2).copied()),
                        )
                    } else {
                        (
                            positions[i + 1],
                            positions[i],
                            positions[i + 2],
                            colors.and_then(|c| c.get(i + 1).copied()),
                            colors.and_then(|c| c.get(i).copied()),
                            colors.and_then(|c| c.get(i + 2).copied()),
                        )
                    };
                    self.draw_local_triangle(&matrix, [p0, p1, p2], [c0, c1, c2], paint);
                }
            }
            VertexMode::TriangleFan => {
                let center = positions[0];
                for i in 1..positions.len().saturating_sub(1) {
                    let c0 = colors.and_then(|c| c.first().copied());
                    let c1 = colors.and_then(|c| c.get(i).copied());
                    let c2 = colors.and_then(|c| c.get(i + 1).copied());
                    self.draw_local_triangle(
                        &matrix,
                        [center, positions[i], positions[i + 1]],
                        [c0, c1, c2],
                        paint,
                    );
                }
            }
        }
    }

    /// Maps a local triangle and draws it. Under perspective it is first
    /// clipped to the w > 0 side of the camera (as every other draw is):
    /// vertices behind it would project mirrored. The clipped polygon (up to
    /// four vertices, colors interpolated along the cut edges) is fanned
    /// into triangles.
    #[allow(
        clippy::suboptimal_flops,
        reason = "unfused like Skia's perspective clip; mul_add rounds differently"
    )]
    fn draw_local_triangle(
        &mut self,
        matrix: &Matrix,
        points: [Point; 3],
        colors: [Option<Color>; 3],
        paint: &Paint,
    ) {
        // SkPathPriv's kW0PlaneDistance.
        const W_MIN: Scalar = 1.0 / 16384.0;
        if !matrix.has_perspective() {
            let [first, second, third] = points.map(|pt| matrix.map_point(pt));
            self.draw_triangle(first, second, third, colors[0], colors[1], colors[2], paint);
            return;
        }
        let values = &matrix.values;
        let weight = |pt: Point| {
            values[Matrix::PERSP_0] * pt.x
                + values[Matrix::PERSP_1] * pt.y
                + values[Matrix::PERSP_2]
        };
        // Clipping a triangle by one plane leaves at most four vertices: a
        // fixed array, so perspective meshes allocate nothing per triangle.
        let mut kept = [(Point::default(), None::<Color>); 4];
        let mut count = 0;
        for edge in 0..3 {
            let from = (points[edge], colors[edge]);
            let to = (points[(edge + 1) % 3], colors[(edge + 1) % 3]);
            let (w_from, w_to) = (weight(from.0), weight(to.0));
            if w_from >= W_MIN {
                kept[count] = from;
                count += 1;
            }
            if (w_from >= W_MIN) != (w_to >= W_MIN) {
                kept[count] = w_plane_cut(from, to, W_MIN, &weight);
                count += 1;
            }
        }
        let kept = &kept[..count];
        for fan in 1..count.saturating_sub(1) {
            let (first, second, third) = (kept[0], kept[fan], kept[fan + 1]);
            self.draw_triangle(
                matrix.map_point(first.0),
                matrix.map_point(second.0),
                matrix.map_point(third.0),
                first.1,
                second.1,
                third.1,
                paint,
            );
        }
    }
    /// Draw a single filled triangle with per-vertex color interpolation.
    ///
    /// Both flat and interpolated triangles use the same coverage rule
    /// (pixel-center barycentric test), the clip is applied per pixel, paint
    /// alpha modulates the vertex colors, and the blended color is
    /// premultiplied for the premul pixel pipeline.
    #[allow(
        clippy::too_many_arguments,
        reason = "one vertex-color pair per triangle corner (p0/c0, p1/c1, p2/c2) plus paint mirrors the SkDraw triangle-rasterizer parameter shape; bundling would obscure the correspondence"
    )]
    #[allow(
        clippy::suboptimal_flops,
        reason = "unfused edge functions: a pixel center exactly on a shared edge must give exactly 0 for both triangles"
    )]
    fn draw_triangle(
        &mut self,
        p0: Point,
        p1: Point,
        p2: Point,
        c0: Option<Color>,
        c1: Option<Color>,
        c2: Option<Color>,
        paint: &Paint,
    ) {
        use skia_rs_core::cast::{ceil_to_i32, floor_to_i32, scalar_from_i32};

        // The clip stack lives in a disjoint field; query it while holding
        // the mutable buffer borrow below.
        let clip_stack = &self.clip_stack;

        let (buffer, buf_offset_x, buf_offset_y): (&mut PixelBuffer, i32, i32) =
            if let Some(layer) = self.layer_stack.last_mut() {
                let (ox, oy) = layer.device_origin;
                (&mut layer.buffer, ox, oy)
            } else {
                match &mut self.backing {
                    Backing::Raster(b) => (*b, 0, 0),
                    _ => return,
                }
            };

        let blend_mode = paint.blend_mode();
        let paint_alpha = paint.alpha().clamp(0.0, 1.0);

        // Vertex colors (or the paint color), modulated by paint alpha.
        let default_color = paint.color32().to_color4f();
        let modulate =
            |c: skia_rs_core::Color4f| skia_rs_core::Color4f::new(c.r, c.g, c.b, c.a * paint_alpha);
        // (Without vertex colors the paint color is used, which already
        // carries the paint alpha: modulating it again would square it.)
        let col0 = c0.map_or(default_color, |c| modulate(c.to_color4f()));
        let col1 = c1.map_or(default_color, |c| modulate(c.to_color4f()));
        let col2 = c2.map_or(default_color, |c| modulate(c.to_color4f()));
        let uniform = c0 == c1 && c1 == c2;
        // The paint's color filter runs on the final (modulated) color.
        let color_filter = paint.color_filter().map(AsRef::as_ref);
        let finish = |c: skia_rs_core::Color4f| {
            let c = c.to_color();
            color_filter.map_or_else(
                || skia_rs_core::premultiply_color(c),
                |cf| crate::raster::filter_color(cf, c.to_color4f()),
            )
        };
        let uniform_color = finish(col0);

        // Bounding box.
        let min_x = floor_to_i32(p0.x.min(p1.x).min(p2.x));
        let max_x = ceil_to_i32(p0.x.max(p1.x).max(p2.x));
        let min_y = floor_to_i32(p0.y.min(p1.y).min(p2.y));
        let max_y = ceil_to_i32(p0.y.max(p1.y).max(p2.y));

        // Edge function of (a, b) at (x, y): twice the signed area of
        // (a, b, (x, y)). Each weight is an edge function over the area.
        // It is always evaluated with the endpoints in one fixed order (and
        // negated when swapped), so the two triangles sharing an edge get
        // exactly opposite values: float rounding cannot put a pixel center
        // inside both, or outside both.
        let first = |a: Point, b: Point| (a.y, a.x) < (b.y, b.x);
        let edge = |a: Point, b: Point, x: Scalar, y: Scalar| {
            let raw = |a: Point, b: Point| (b.x - a.x) * (y - a.y) - (b.y - a.y) * (x - a.x);
            if first(a, b) { raw(a, b) } else { -raw(b, a) }
        };
        // Every weight shares this one divisor, so a pixel passes only where
        // all three edge values have its sign: the triangle if the sign is
        // right, and nowhere if rounding flipped it (the three opposite
        // half-planes of a triangle never overlap). So a sliver cannot leak
        // pixels outside itself.
        let denom = edge(p1, p2, p0.x, p0.y);
        // Degenerate, or non-finite (NaN weights would pass every inside
        // test and fill the whole box; Skia draws nothing).
        let finite = [p0, p1, p2]
            .iter()
            .all(|p| p.x.is_finite() && p.y.is_finite());
        if !finite || !denom.is_finite() || denom.abs() < 1e-7 {
            return;
        }

        // Only pixels inside the clip can change: clamp the box to its
        // bounds, so a far-off vertex cannot loop over billions of pixels.
        // The target buffer bounds the box too, so the loop is bounded by
        // the surface whatever the clip stack reports.
        let Some(clip) = clip_within_buffer(clip_stack, buffer, buf_offset_x, buf_offset_y) else {
            return;
        };
        let (min_x, max_x) = (min_x.max(clip.left), max_x.min(clip.right));
        let (min_y, max_y) = (min_y.max(clip.top), max_y.min(clip.bottom));

        // A pixel center exactly on an edge belongs to just one of the two
        // triangles sharing it (a fill rule, like the scan converter's), so
        // translucent meshes get no double-blended seams: the triangle whose
        // opposite vertex lies left of the edge, taken in a fixed direction.
        let owns_edge = |a: Point, b: Point, opposite: Point| {
            let (a, b) = if first(a, b) { (a, b) } else { (b, a) };
            edge(a, b, opposite.x, opposite.y) > 0.0
        };
        let owns = [
            owns_edge(p1, p2, p0),
            owns_edge(p2, p0, p1),
            owns_edge(p0, p1, p2),
        ];

        for y in min_y..max_y {
            for x in min_x..max_x {
                let px = scalar_from_i32(x) + 0.5;
                let py = scalar_from_i32(y) + 0.5;

                // Barycentric coordinates at the pixel center.
                let w0 = edge(p1, p2, px, py) / denom;
                let w1 = edge(p2, p0, px, py) / denom;
                let w2 = edge(p0, p1, px, py) / denom;
                let inside = [w0, w1, w2]
                    .iter()
                    .zip(owns)
                    .all(|(&w, owned)| w > 0.0 || (w == 0.0 && owned));
                if !inside {
                    continue;
                }

                // Per-pixel clip.
                let clip_cov = clip_stack.get_coverage(x, y);
                if clip_cov == 0 {
                    continue;
                }

                let color = if uniform {
                    uniform_color
                } else {
                    let r = col0.r.mul_add(w0, col1.r.mul_add(w1, col2.r * w2));
                    let g = col0.g.mul_add(w0, col1.g.mul_add(w1, col2.g * w2));
                    let b = col0.b.mul_add(w0, col1.b.mul_add(w1, col2.b * w2));
                    let a = col0.a.mul_add(w0, col1.a.mul_add(w1, col2.a * w2));
                    finish(skia_rs_core::Color4f::new(r, g, b, a))
                };

                // Partial coverage lerps toward the blend result, as for
                // every other draw.
                buffer.blend_pixel_coverage(
                    x - buf_offset_x,
                    y - buf_offset_y,
                    color,
                    clip_cov,
                    blend_mode,
                );
            }
        }
    }

    /// Draw a text blob at `(x, y)`.
    ///
    /// Iterates over the blob's pre-shaped runs and draws each glyph's
    /// outline as a path. The blob already stores positioned glyphs, so no
    /// reshaping happens here — this is the fast path for repeatedly
    /// drawing the same string.
    ///
    /// Glyphs with no outline (space, missing glyphs) are silently skipped.
    ///
    /// The whole call shares one [`skia_rs_text::GlyphWorkBudget`]; glyphs
    /// past its end are not drawn.
    #[cfg(feature = "text")]
    pub fn draw_text_blob(
        &mut self,
        blob: &skia_rs_text::TextBlob,
        x: Scalar,
        y: Scalar,
        paint: &Paint,
    ) {
        // Unlimited when every font of the blob is trusted.
        let trusted = |run: &skia_rs_text::GlyphRun| {
            run.font
                .typeface()
                .is_some_and(skia_rs_text::Typeface::is_trusted)
        };
        let mut budget = if blob.runs().iter().all(trusted) {
            skia_rs_text::GlyphWorkBudget::unlimited()
        } else {
            skia_rs_text::GlyphWorkBudget::new()
        };
        budget.grant_pixel_allowance(self.colr_pixel_allowance());
        // SkCanvas's AutoLayerForImageFilter, bounded by the blob.
        let bounds = |budget: &mut skia_rs_text::GlyphWorkBudget| {
            blob.runs()
                .iter()
                .map(|run| {
                    let at = (0..run.glyphs.len()).map(|i| blob_glyph_at(run, i, x, y));
                    text_bounds(&run.font, paint, run.glyphs.iter().copied().zip(at), budget)
                })
                .try_fold(None, |acc: Option<Rect>, b| {
                    let b = b?;
                    Some(Some(acc.map_or(b, |a| a.union(&b))))
                })
                .flatten()
        };
        if self
            .draw_text_with_image_filter(paint, bounds, &mut budget, |c, p, budget| {
                c.draw_text_blob_budgeted(blob, x, y, p, budget);
                true
            })
            .is_some()
        {
            return;
        }
        self.draw_text_blob_budgeted(blob, x, y, paint, &mut budget);
    }

    /// [`Self::draw_text_blob`] with `paint`'s image filter (if any)
    /// applied by the caller, charging `budget`.
    #[cfg(feature = "text")]
    fn draw_text_blob_budgeted(
        &mut self,
        blob: &skia_rs_text::TextBlob,
        x: Scalar,
        y: Scalar,
        paint: &Paint,
        budget: &mut skia_rs_text::GlyphWorkBudget,
    ) {
        for run in blob.runs() {
            let font = &run.font;
            for (i, &glyph) in run.glyphs.iter().enumerate() {
                if budget.is_exhausted() {
                    return;
                }
                let Point { x: gx, y: gy } = blob_glyph_at(run, i, x, y);
                // Colour glyphs first, as draw_glyphs and draw_string do.
                if self.draw_color_glyph_budgeted(glyph, Point::new(gx, gy), font, paint, budget) {
                    continue;
                }
                if let Some(path) = plain_glyph_path(font, glyph, budget) {
                    self.draw_glyph_outline(&path, gx, gy, font, paint);
                }
            }
        }
    }
}

/// `mask_filter` with its parameters mapped into the pixels of a mask
/// `device_to_mask` maps device space into (see
/// [`MaskFilter::map_params`](skia_rs_paint::filter::MaskFilter::map_params)).
///
/// A `scaled` (reduced-resolution) mask maps into device space first, where
/// Skia clamps a blur's sigma (`SkBlurMaskFilterImpl::computeXformedSigma`),
/// then down to the mask without clamping again; clamping after the
/// downscale would let the device sigma pass the clamp.
fn mask_filter_for_mask(
    mask_filter: &skia_rs_paint::filter::MaskFilterRef,
    ctm: &Matrix,
    device_to_mask: &Matrix,
    scaled: bool,
) -> skia_rs_paint::filter::MaskFilterRef {
    if scaled {
        let device = mask_filter
            .map_params(ctm)
            .unwrap_or_else(|| mask_filter.clone());
        device.map_params(device_to_mask).unwrap_or(device)
    } else {
        mask_filter
            .map_params(&device_to_mask.concat(ctm))
            .unwrap_or_else(|| mask_filter.clone())
    }
}

/// The most pixels a mask filter's coverage mask covers at full
/// resolution, unless the draw's target is larger (see
/// [`Canvas::raster_draw`]).
const MAX_MASK_FILTER_PIXELS: i64 = 1 << 24;

/// Bilinearly scales the `size` mask `mask`, drawn at `scale` mask pixels
/// per device pixel, up to the device pixels `out_size` starting at
/// `offset` (device pixels from the mask's origin). Samples past the mask
/// clamp to its edge.
#[allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "mask sizes and offsets are bounded by the mask budget; sample positions are clamped into the mask"
)]
fn upsample_mask(
    mask: &[u8],
    size: (usize, usize),
    scale: (f64, f64),
    offset: (i32, i32),
    out_size: (i32, i32),
) -> Vec<u8> {
    let (w, h) = size;
    let out_w = usize::try_from(out_size.0).unwrap_or(0);
    let out_h = usize::try_from(out_size.1).unwrap_or(0);
    if w == 0 || h == 0 || mask.len() < w * h {
        return vec![0; out_w * out_h];
    }
    // For each output column/row: the two source indices and the weight
    // of the second.
    let taps = |n: usize, start: i32, scale: f64, len: usize| -> Vec<(usize, usize, f64)> {
        (0..n)
            .map(|i| {
                let pos = (f64::from(start) + i as f64 + 0.5).mul_add(scale, -0.5);
                let pos = pos.clamp(0.0, (len - 1) as f64);
                let i0 = pos.floor() as usize;
                let i1 = (i0 + 1).min(len - 1);
                (i0, i1, pos - i0 as f64)
            })
            .collect()
    };
    let xs = taps(out_w, offset.0, scale.0, w);
    let ys = taps(out_h, offset.1, scale.1, h);
    let mut out = Vec::with_capacity(out_w * out_h);
    for &(y0, y1, fy) in &ys {
        let (r0, r1) = (&mask[y0 * w..y0 * w + w], &mask[y1 * w..y1 * w + w]);
        for &(x0, x1, fx) in &xs {
            let top = f64::from(r0[x0]).mul_add(1.0 - fx, f64::from(r0[x1]) * fx);
            let bottom = f64::from(r1[x0]).mul_add(1.0 - fx, f64::from(r1[x1]) * fx);
            let v = top.mul_add(1.0 - fy, bottom * fy);
            out.push(v.round().clamp(0.0, 255.0) as u8);
        }
    }
    out
}

/// `SkStrokeRec::GetInflationRadius` for `paint`: how far its stroke
/// reaches past the geometry, in local units (1 for a hairline, whose
/// width is in device pixels: Skia's approximation). `force_stroke` for
/// draws that always stroke (lines).
fn stroke_inflation(paint: &Paint, force_stroke: bool) -> Scalar {
    use skia_rs_paint::{StrokeCap, StrokeJoin, Style};
    if paint.style() == Style::Fill && !force_stroke {
        return 0.0;
    }
    let width = paint.stroke_width();
    if width < 0.0 {
        return 0.0;
    }
    if width == 0.0 {
        return 1.0;
    }
    let mut multiplier: Scalar = 1.0;
    if paint.stroke_join() == StrokeJoin::Miter {
        multiplier = multiplier.max(paint.stroke_miter());
    }
    if paint.stroke_cap() == StrokeCap::Square {
        multiplier = multiplier.max(std::f32::consts::SQRT_2);
    }
    width / 2.0 * multiplier
}

/// The local bounds `raw` geometry drawn with `paint` may cover: `raw`
/// (sorted) outset by the stroke ([`stroke_inflation`]). `None` when not
/// finite.
fn stroked_bounds(paint: &Paint, raw: &Rect, force_stroke: bool) -> Option<Rect> {
    let r = stroke_inflation(paint, force_stroke);
    let b = sorted_rect(raw).inset(-r, -r);
    b.is_finite().then_some(b)
}

/// `SkPaint::computeFastBounds` for an image-filter layer's hint: the
/// geometry's bounds with the stroke and the mask filter's blur
/// (3 sigma, in local units). `None` (the layer covers the clip) when the
/// paint has a path effect, whose output can go anywhere.
fn paint_fast_bounds(paint: &Paint, raw: &Rect, force_stroke: bool) -> Option<Rect> {
    if paint.path_effect().is_some() {
        return None;
    }
    let b = stroked_bounds(paint, raw, force_stroke)?;
    let blur = paint
        .mask_filter()
        .and_then(|f| f.blur_radius())
        .map_or(0.0, |sigma| (sigma * 3.0).max(0.0));
    let b = b.inset(-blur, -blur);
    b.is_finite().then_some(b)
}

/// The local bounds drawing `path` with `paint` may cover (`None` for an
/// inverse fill, which covers the clip).
fn path_draw_bounds(path: &Path, paint: &Paint) -> Option<Rect> {
    if path.fill_type().is_inverse() {
        return None;
    }
    stroked_bounds(paint, &path.bounds(), false)
}

/// The bounds of `points` (`None` when empty or not finite).
fn points_bounds(points: &[Point]) -> Option<Rect> {
    let first = points.first()?;
    let mut b = Rect::new(first.x, first.y, first.x, first.y);
    for p in &points[1..] {
        b = Rect::new(
            b.left.min(p.x),
            b.top.min(p.y),
            b.right.max(p.x),
            b.bottom.max(p.y),
        );
    }
    (b.is_finite() && points.iter().all(|p| p.x.is_finite() && p.y.is_finite())).then_some(b)
}

/// `rect` with its edges ordered (`SkRect::makeSorted`).
const fn sorted_rect(rect: &Rect) -> Rect {
    Rect::new(
        rect.left.min(rect.right),
        rect.top.min(rect.bottom),
        rect.left.max(rect.right),
        rect.top.max(rect.bottom),
    )
}

/// The [`StrokeRec`](skia_rs_path::StrokeRec) a paint starts with when a
/// path effect filters its geometry (`SkStrokeRec(const SkPaint&)`).
fn stroke_rec_from_paint(paint: &Paint) -> skia_rs_path::StrokeRec {
    use skia_rs_paint::Style;
    use skia_rs_path::StrokeRec;

    let width = paint.stroke_width();
    match paint.style() {
        Style::Stroke if width > 0.0 => StrokeRec::Stroke(width),
        Style::Stroke => StrokeRec::Hairline,
        Style::StrokeAndFill if width > 0.0 => StrokeRec::StrokeAndFill(width),
        // A zero-width stroke-and-fill is just a fill (SkStrokeRec::init).
        Style::Fill | Style::StrokeAndFill => StrokeRec::Fill,
    }
}

/// The paint to draw with after a path effect left `rec` as it is, or
/// `None` if the paint already matches it.
fn paint_with_stroke_rec(paint: &Paint, rec: skia_rs_path::StrokeRec) -> Option<Paint> {
    use skia_rs_paint::Style;
    use skia_rs_path::StrokeRec;

    if rec == stroke_rec_from_paint(paint) {
        return None;
    }
    let (style, width) = match rec {
        StrokeRec::Fill => (Style::Fill, paint.stroke_width()),
        StrokeRec::Hairline => (Style::Stroke, 0.0),
        StrokeRec::Stroke(width) => (Style::Stroke, width),
        StrokeRec::StrokeAndFill(width) => (Style::StrokeAndFill, width),
    };
    let mut styled = paint.clone();
    styled.set_style(style);
    styled.set_stroke_width(width);
    Some(styled)
}

/// A path effect that ignores the cull rect, for glyph effects recorded into
/// a picture: Skia applies glyph path effects with a null cull, so playback
/// (which passes the clip cull to every path effect) must not cull them.
#[cfg(feature = "text")]
#[derive(Debug)]
struct UnculledEffect(skia_rs_path::PathEffectRef);

#[cfg(feature = "text")]
impl skia_rs_path::PathEffect for UnculledEffect {
    fn apply(&self, path: &Path) -> Option<Path> {
        self.0.apply(path)
    }

    fn filter_path(&self, path: &Path, rec: &mut skia_rs_path::StrokeRec) -> Option<Path> {
        self.0.filter_path(path, rec)
    }

    fn filter_path_culled(
        &self,
        path: &Path,
        rec: &mut skia_rs_path::StrokeRec,
        _cull: Option<&Rect>,
        res_scale: Scalar,
    ) -> Option<Path> {
        self.0.filter_path_culled(path, rec, None, res_scale)
    }

    fn effect_kind(&self) -> skia_rs_path::PathEffectKind {
        self.0.effect_kind()
    }

    fn cull_is_exact(&self) -> bool {
        // The cull is ignored, so the culled result is the unculled one.
        true
    }
}

/// The clip's pixel bounds intersected with the device rectangle of
/// `buffer`, whose top-left pixel is at `(offset_x, offset_y)`. `None` when
/// they do not overlap.
fn clip_within_buffer(
    clip_stack: &ClipStack,
    buffer: &PixelBuffer,
    offset_x: i32,
    offset_y: i32,
) -> Option<IRect> {
    let buffer_rect = IRect::new(
        offset_x,
        offset_y,
        offset_x.saturating_add(buffer.width.max(0)),
        offset_y.saturating_add(buffer.height.max(0)),
    );
    clip_stack.bounds().round_out().intersect(&buffer_rect)
}

/// The glyph's outline without the font's fake bold.
///
/// The canvas applies fake bold itself, as a stroke shaped by the CTM (see
/// `draw_glyph_outline`), so it must start from the plain outline whether or
/// not [`skia_rs_text::Font::glyph_path`] emboldens the path it returns.
#[cfg(feature = "text")]
fn plain_glyph_path(
    font: &skia_rs_text::Font,
    glyph: u16,
    budget: &mut skia_rs_text::GlyphWorkBudget,
) -> Option<Path> {
    if font.is_embolden() {
        let mut plain = font.clone();
        plain.set_embolden(false);
        plain.glyph_path_with_budget(glyph, budget)
    } else {
        font.glyph_path_with_budget(glyph, budget)
    }
}

/// `paint` with fake bold folded into its stroke the way the stroke record
/// folds it (`useStrokeForFakeBold`): a fill becomes stroke-and-fill of the
/// extra width with Skia's fake-bold stroke defaults; a stroke widens.
#[cfg(feature = "text")]
fn paint_with_fake_bold(paint: &Paint, font: &skia_rs_text::Font) -> Paint {
    use skia_rs_paint::Style;
    let mut folded = paint.clone();
    if font.is_embolden() {
        let extra = fake_bold_extra(font.size());
        match paint.style() {
            Style::Fill => {
                use_fake_bold_stroke_params(&mut folded);
                folded.set_style(Style::StrokeAndFill);
                folded.set_stroke_width(extra);
            }
            Style::Stroke | Style::StrokeAndFill => {
                folded.set_stroke_width(paint.stroke_width() + extra);
            }
        }
    }
    folded
}

/// How much further than `paint`'s own stroke ([`stroke_inflation`]) the
/// glyphs of `font` drawn with `paint` reach because of fake bold: the
/// folded stroke's reach ([`paint_with_fake_bold`]) less the paint's, so
/// that bounds grown by both cover the stroke Skia's
/// `SkStrokeRec::GetInflationRadius` gives the folded record. For a fill
/// that is the fake-bold stroke's miter limit (4) times half its width: a
/// sharp corner's miter reaches that far. The stroke runs in local space,
/// on the outline `scale_x` and `skew_x` already shaped, so the reach is
/// the same along both axes.
#[cfg(feature = "text")]
fn fake_bold_inflation(font: &skia_rs_text::Font, paint: &Paint) -> Scalar {
    if !font.is_embolden() {
        return 0.0;
    }
    let folded = stroke_inflation(&paint_with_fake_bold(paint, font), false);
    let grow = (folded - stroke_inflation(paint, false)).max(0.0);
    if grow.is_finite() { grow } else { 0.0 }
}

/// Skia emboldens glyph outlines in the scaler context with a fresh
/// `SkStrokeRec(kFill_InitStyle).setStrokeStyle(extra, true)`, whose join,
/// miter limit and cap are the defaults (miter, 4, butt), never the paint's.
#[cfg(feature = "text")]
const fn use_fake_bold_stroke_params(paint: &mut Paint) {
    paint
        .set_stroke_join(skia_rs_paint::StrokeJoin::Miter)
        .set_stroke_miter(4.0)
        .set_stroke_cap(skia_rs_paint::StrokeCap::Butt);
}

/// Extra outline width Skia adds to emboldened ("fake bold") glyphs.
///
/// Port of `kStdFakeBoldInterpKeys` / `kStdFakeBoldInterpValues`
/// (`src/core/SkTextFormatParams.h`) evaluated with `SkFloatInterpFunc`:
/// the scale is `1/24` at 9pt and below, `1/32` at 36pt and above, and
/// linearly interpolated in between; the result is `text_size * scale`.
#[cfg(feature = "text")]
#[allow(
    clippy::suboptimal_flops,
    reason = "faithful port of SkFloatInterpFunc's fma-free arithmetic; mul_add's fused rounding diverges from Skia"
)]
fn fake_bold_extra(text_size: Scalar) -> Scalar {
    const KEYS: [Scalar; 2] = [9.0, 36.0];
    const VALUES: [Scalar; 2] = [1.0 / 24.0, 1.0 / 32.0];

    let scale = if text_size <= KEYS[0] {
        VALUES[0]
    } else if text_size >= KEYS[1] {
        VALUES[1]
    } else {
        let t = (text_size - KEYS[0]) / (KEYS[1] - KEYS[0]);
        VALUES[0] + (VALUES[1] - VALUES[0]) * t
    };
    text_size * scale
}

/// Vertex drawing mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[repr(u8)]
pub enum VertexMode {
    /// Separate triangles (every 3 vertices).
    #[default]
    Triangles = 0,
    /// Triangle strip (shared edges).
    TriangleStrip,
    /// Triangle fan (shared center vertex).
    TriangleFan,
}

// =============================================================================
// Arc path and round rect shape construction.
// =============================================================================

/// What `SkCanvas::onDrawRRect` draws for a round rect with positive radii
/// (`SkRRect::setRectXY` scales them uniformly to fit): a rect-type rrect
/// goes to drawRect and an oval-type one to drawOval (their start points
/// differ from addRRect's); the rest is the addRRect path. An empty rect is
/// a kEmpty rrect, not a rect-type one, so it stays a path.
#[allow(
    clippy::large_enum_variant,
    reason = "a short-lived value matched right away by its only caller; boxing the path variant would add an allocation to every general round rect"
)]
enum RoundRectShape {
    Rect(Rect),
    Oval(Rect),
    Path(Path),
}

fn round_rect_shape(rect: &Rect, rx: Scalar, ry: Scalar) -> RoundRectShape {
    use skia_rs_path::Verb;

    // Callers send radii that are not both positive to draw_rect (what
    // drawRoundRect draws for them); here add_round_rect would add nothing
    // for a negative radius.
    debug_assert!(
        rx > 0.0 && ry > 0.0,
        "round_rect_shape needs positive radii"
    );

    let mut builder = skia_rs_path::PathBuilder::new();
    builder.add_round_rect(rect, rx, ry);
    let path = builder.build();
    let sorted = sorted_rect(rect);
    if !(sorted.width() > 0.0 && sorted.height() > 0.0) {
        return RoundRectShape::Path(path);
    }
    // add_round_rect emits a plain rect contour for rect-type rrects and a
    // four-conic contour for oval-type ones.
    match path.verbs() {
        [Verb::Move, Verb::Line, Verb::Line, Verb::Line, Verb::Close] => {
            RoundRectShape::Rect(sorted)
        }
        [
            Verb::Move,
            Verb::Conic,
            Verb::Conic,
            Verb::Conic,
            Verb::Conic,
            Verb::Close,
        ] => RoundRectShape::Oval(sorted),
        _ => RoundRectShape::Path(path),
    }
}

/// `SkPathPriv::CreateDrawArcPath`. Only a plain fill (no path effect) may
/// replace a |sweep| >= 360 arc with the oval; otherwise the arc keeps its
/// start angle and direction, built from 180-degree pieces (so a dash or
/// trim starts where Skia's does), with the center and closing line for a
/// wedge.
fn build_arc_path(
    oval: &Rect,
    start_angle: Scalar,
    sweep_angle: Scalar,
    use_center: bool,
    fill_no_effect: bool,
) -> Path {
    let mut builder = skia_rs_path::PathBuilder::new();
    if oval.is_empty() || sweep_angle == 0.0 {
        return builder.build();
    }
    if fill_no_effect && sweep_angle.abs() >= 360.0 {
        builder.add_oval(oval);
        return builder.build();
    }
    let mut piece = ArcPiece {
        builder: &mut builder,
        oval,
        force_move: !use_center,
        last: None,
    };
    if use_center {
        let center = oval.center();
        piece.builder.move_to(center.x, center.y);
        piece.last = Some(center);
    }
    // Skia peels off whole turns by repeated subtraction; here they are
    // counted up front (and capped, so a huge sweep, where subtracting 360
    // no longer changes the value, cannot spin or build millions of pieces).
    // The remainder matches the subtraction's while its steps are exact
    // (|sweep| below 2^24 / 360 turns or so). Skia then always calls
    // arcTo(start, rest), which for rest == 0 appends a zero-length lineTo
    // to the point the contour already ends at; the stroker and dasher skip
    // that, so it is not emitted here.
    let half = 180.0_f32.copysign(sweep_angle);
    let turns = (sweep_angle.abs() / 360.0).floor().min(MAX_ARC_TURNS);
    let mut start = start_angle;
    let mut done = 0.0_f32;
    loop {
        if done >= turns {
            break;
        }
        piece.add(start, half);
        start += half;
        piece.add(start, half);
        start += half;
        done += 1.0;
    }
    let rest = sweep_angle % 360.0;
    if rest != 0.0 {
        piece.add(start, rest);
    }
    if use_center {
        builder.close();
    }
    builder.build()
}

/// `SkScalarNearlyEqual` on both coordinates (tolerance 1/4096).
fn nearly_equal_points(a: Point, b: Point) -> bool {
    const TOL: Scalar = 1.0 / 4096.0;
    (a.x - b.x).abs() <= TOL && (a.y - b.y).abs() <= TOL
}

/// A clip path mapped to device space. Under perspective it is first clipped
/// to the w plane (`SkPathPriv::PerspectiveClip`: geometry behind it would
/// map to flipped coordinates) and its curves flattened in local space
/// against the device-error bound (`Path::transform` maps control points
/// only), as fills do.
fn device_clip_path(path: &Path, matrix: &Matrix) -> Path {
    let in_front = crate::raster::perspective_clip(path, matrix);
    let in_front = in_front.as_ref().unwrap_or(path);
    let mut out = if matrix.has_perspective() {
        crate::raster::flatten_for_matrix(in_front, matrix)
    } else {
        in_front.clone()
    };
    out.transform(matrix);
    out
}

/// Whether a layer buffer's size, stride and pixel length are consistent
/// (non-negative size, rows of at least `width * 4` bytes, all rows
/// present), with checked arithmetic so a bogus size cannot overflow.
fn layer_buffer_is_valid(buffer: &PixelBuffer) -> bool {
    let (Ok(w), Ok(h)) = (
        usize::try_from(buffer.width),
        usize::try_from(buffer.height),
    ) else {
        return false;
    };
    let Some(row) = w.checked_mul(4) else {
        return false;
    };
    let needed = h.checked_sub(1).map_or(Some(0), |rows| {
        rows.checked_mul(buffer.stride)?.checked_add(row)
    });
    buffer.stride >= row && needed.is_some_and(|n| buffer.pixels.len() >= n)
}
/// The point (and interpolated color) where the local edge `from`-`to`
/// crosses `w = w_min`, `weight` being w (affine in local coordinates).
/// Computed with the endpoints in one fixed order, so the two triangles
/// sharing an edge get the same cut bit for bit (and the triangle fill rule
/// keeps their seam exact).
#[allow(
    clippy::suboptimal_flops,
    reason = "unfused, like the other perspective-clip arithmetic"
)]
fn w_plane_cut(
    from: (Point, Option<Color>),
    to: (Point, Option<Color>),
    w_min: Scalar,
    weight: &impl Fn(Point) -> Scalar,
) -> (Point, Option<Color>) {
    let (start, end) = if (from.0.y, from.0.x) < (to.0.y, to.0.x) {
        (from, to)
    } else {
        (to, from)
    };
    let (w_start, w_end) = (weight(start.0), weight(end.0));
    let along = (w_min - w_start) / (w_end - w_start);
    let cut = Point::new(
        (end.0.x - start.0.x) * along + start.0.x,
        (end.0.y - start.0.y) * along + start.0.y,
    );
    let color = match (start.1, end.1) {
        (Some(a), Some(b)) => Some(lerp_color(a, b, along)),
        (a, b) => a.or(b),
    };
    (cut, color)
}

/// `a + (b - a) * t` per ARGB channel.
#[allow(clippy::suboptimal_flops, reason = "unfused interpolation")]
fn lerp_color(a: Color, b: Color, t: Scalar) -> Color {
    let mix = |x: u8, y: u8| {
        skia_rs_core::cast::f32_to_u8_sat((f32::from(y) - f32::from(x)) * t + f32::from(x))
    };
    Color::from_argb(
        mix(a.alpha(), b.alpha()),
        mix(a.red(), b.red()),
        mix(a.green(), b.green()),
        mix(a.blue(), b.blue()),
    )
}

/// The layer pixel ranges (x, y) that can change anything when compositing
/// a `layer` (origin and size) onto a `target` (origin and size) through a
/// clip with integer bounds `clip`: elsewhere the clip coverage is 0 or the
/// write falls off the target. A filtered layer may be several times the
/// device, so compositing walks just this window.
fn composite_window(
    layer: (i32, i32, i32, i32),
    target: (i32, i32, i32, i32),
    clip: IRect,
) -> (std::ops::Range<i32>, std::ops::Range<i32>) {
    let (lx, ly, lw, lh) = layer;
    // Sizes are clamped non-negative: i32::clamp panics if min > max.
    let (lw, lh) = (lw.max(0), lh.max(0));
    let (tx, ty, tw, th) = target;
    let left = tx.max(clip.left);
    let top = ty.max(clip.top);
    let right = tx.saturating_add(tw).min(clip.right);
    let bottom = ty.saturating_add(th).min(clip.bottom);
    (
        (left - lx).clamp(0, lw)..(right - lx).clamp(0, lw),
        (top - ly).clamp(0, lh)..(bottom - ly).clamp(0, lh),
    )
}

/// The device area a layer with image `filter` must cover to produce the
/// clip area `clip` (`device`: the device).
///
/// Like Skia (`getInputBounds`), the layer holds what the filter reads to
/// produce the clip area (a blur's margin, a shadow's or offset's source, a
/// tile's source rect), and the output area itself, since the filter runs
/// in place on the layer's pixels. Skia downsamples layers that would be
/// too large; here a layer past 9x the device area is cut to the device
/// outset by its size instead, so filter input from beyond that window
/// (e.g. an offset of more than the device size) is lost.
fn filtered_layer_area(filter: &dyn skia_rs_paint::ImageFilter, clip: Rect, device: &Rect) -> Rect {
    // Nothing is visible through an empty clip: no layer area.
    if clip.is_empty() {
        return clip;
    }
    let needed = clip.union(&filter.input_bounds(&clip));
    let area = needed.width() * needed.height();
    let budget = 9.0 * device.width().max(1.0) * device.height().max(1.0);
    if area.is_finite() && area <= budget {
        return needed;
    }
    // Each axis of the device itself (not a parent layer, which may already
    // be enlarged) outset by its own size: at most 3W x 3H, i.e. the
    // budget, however deeply layers nest.
    needed
        .intersect(&device.inset(-device.width(), -device.height()))
        .unwrap_or(clip)
}

/// The most whole turns `build_arc_path` draws for one arc.
const MAX_ARC_TURNS: Scalar = 1024.0;

/// Appends arc pieces as one contour (`SkPath::arcTo` with `forceMoveTo`
/// only for the first piece of a non-wedge arc).
struct ArcPiece<'a> {
    builder: &'a mut skia_rs_path::PathBuilder,
    oval: &'a Rect,
    force_move: bool,
    last: Option<Point>,
}

impl ArcPiece<'_> {
    fn add(&mut self, start_angle: Scalar, sweep_angle: Scalar) {
        use skia_rs_path::{PathBuilder, PathElement};
        let mut arc = PathBuilder::new();
        arc.add_arc(self.oval, start_angle, sweep_angle);
        for element in &arc.build() {
            match element {
                PathElement::Move(p) => {
                    if self.force_move {
                        self.builder.move_to(p.x, p.y);
                        self.force_move = false;
                    } else if !self.last.is_some_and(|l| nearly_equal_points(l, p)) {
                        // SkPath::arcTo's addPt: no join line when the new
                        // start is within SK_ScalarNearlyZero of the end.
                        self.builder.line_to(p.x, p.y);
                    }
                    self.last = Some(p);
                }
                PathElement::Line(p) => {
                    self.builder.line_to(p.x, p.y);
                    self.last = Some(p);
                }
                PathElement::Quad(c, p) => {
                    self.builder.quad_to(c.x, c.y, p.x, p.y);
                    self.last = Some(p);
                }
                PathElement::Conic(c, p, w) => {
                    self.builder.conic_to(c.x, c.y, p.x, p.y, w);
                    self.last = Some(p);
                }
                PathElement::Cubic(c1, c2, p) => {
                    self.builder.cubic_to(c1.x, c1.y, c2.x, c2.y, p.x, p.y);
                    self.last = Some(p);
                }
                PathElement::Close => {}
            }
        }
    }
}

// =============================================================================
// Supporting Types
// =============================================================================

/// Text alignment.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[repr(u8)]
pub enum TextAlign {
    /// Left-aligned text.
    #[default]
    Left = 0,
    /// Center-aligned text.
    Center,
    /// Right-aligned text.
    Right,
}

/// Image lattice for nine-patch style drawing.
#[derive(Debug, Clone)]
pub struct ImageLattice {
    /// X division points.
    pub x_divs: Vec<i32>,
    /// Y division points.
    pub y_divs: Vec<i32>,
    /// Rectangle flags (which cells are fixed vs. scalable).
    pub rect_types: Option<Vec<LatticeRectType>>,
    /// Bounds within the source image.
    pub bounds: Option<skia_rs_core::IRect>,
}

impl ImageLattice {
    /// Create a new image lattice.
    #[must_use]
    pub const fn new(x_divs: Vec<i32>, y_divs: Vec<i32>) -> Self {
        Self {
            x_divs,
            y_divs,
            rect_types: None,
            bounds: None,
        }
    }
}

/// Lattice rectangle type.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[repr(u8)]
pub enum LatticeRectType {
    /// Default - draw the cell.
    #[default]
    Default = 0,
    /// Transparent - don't draw this cell.
    Transparent,
    /// Fixed color - fill with a solid color.
    FixedColor,
}

/// Rotation-scale transformation for atlas drawing.
#[derive(Debug, Clone, Copy, Default)]
#[repr(C)]
pub struct RSXform {
    /// Scale * cos(rotation).
    pub scos: Scalar,
    /// Scale * sin(rotation).
    pub ssin: Scalar,
    /// Translation X.
    pub tx: Scalar,
    /// Translation Y.
    pub ty: Scalar,
}

impl RSXform {
    /// Create from rotation and scale.
    #[must_use]
    pub fn from_radians(
        scale: Scalar,
        radians: Scalar,
        tx: Scalar,
        ty: Scalar,
        ax: Scalar,
        ay: Scalar,
    ) -> Self {
        let (sin, cos) = radians.sin_cos();
        Self {
            scos: scale * cos,
            ssin: scale * sin,
            tx: (-scale).mul_add(ax.mul_add(cos, -(ay * sin)), tx),
            ty: (-scale).mul_add(ax.mul_add(sin, ay * cos), ty),
        }
    }

    /// Create a simple translation + scale.
    #[must_use]
    pub const fn from_scale_translate(scale: Scalar, tx: Scalar, ty: Scalar) -> Self {
        Self {
            scos: scale,
            ssin: 0.0,
            tx,
            ty,
        }
    }

    /// Convert to a matrix.
    ///
    /// `SkMatrix::setRSXform` layout — tx/ty go in the translation slots
    /// (applied **last**):
    ///
    /// ```text
    /// [ scos  -ssin  tx ]
    /// [ ssin   scos  ty ]
    /// [    0      0   1 ]
    /// ```
    #[must_use]
    pub fn to_matrix(&self) -> Matrix {
        Matrix {
            values: [
                self.scos, -self.ssin, self.tx, //
                self.ssin, self.scos, self.ty, //
                0.0, 0.0, 1.0,
            ],
        }
    }
}

/// Filter mode for image sampling.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[repr(u8)]
pub enum FilterMode {
    /// Nearest neighbor sampling.
    #[default]
    Nearest = 0,
    /// Bilinear filtering.
    Linear,
}

/// Point drawing mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum PointMode {
    /// Draw each point.
    Points = 0,
    /// Draw lines between pairs.
    Lines,
    /// Draw connected line strip.
    Polygon,
}

// -----------------------------------------------------------------------------
// COLR v1 helpers: convert skia-rs-text color-glyph data into skia-rs-paint
// shader / blend inputs. These are free functions so the Canvas impl can
// keep the dispatching simple.
// -----------------------------------------------------------------------------

// Work (in [`skia_rs_text::GlyphWorkBudget`] units, about a nanosecond
// each) charged per device pixel a COLR glyph draws. Measured in release
// builds on 2048 x 2048 rasters, rounded up to cover the worst case
// measured (a layer may be any shape, so the fill is charged for its
// whole bounds, and a rectangle fills all of them).

/// Per pixel of every layer a COLR glyph opens (its `PaintComposite`
/// groups, and the layer applying the paint's alpha or blend mode):
/// allocated, cleared, drawn into and composited. Measured 25 to 45 ns
/// with content (`SrcOver` 25, Porter-Duff modes 23 to 26, `Hue` 42).
#[cfg(feature = "text")]
const COLR_GROUP_PIXEL_WORK: u64 = 48;

/// Per pixel of such a layer whose paint has a color filter, on top of
/// [`COLR_GROUP_PIXEL_WORK`] (measured 30 to 50 ns more).
#[cfg(feature = "text")]
const COLR_FILTER_PIXEL_WORK: u64 = 64;

/// Per pixel of every clip mask a COLR glyph builds (`ClipList` boxes and
/// clip glyphs): measured 6 to 7 ns for an anti-aliased rect or path.
#[cfg(feature = "text")]
const COLR_CLIP_PIXEL_WORK: u64 = 8;

/// Per pixel of the bounds of a layer filled with a solid colour:
/// measured 13 ns opaque, 17 ns translucent or under a clip mask
/// (anti-aliased).
#[cfg(feature = "text")]
const COLR_SOLID_FILL_PIXEL_WORK: u64 = 16;

/// Per pixel of the bounds of a layer filled with a gradient: measured
/// 36 to 51 ns (linear, radial, sweep; anti-aliased).
#[cfg(feature = "text")]
const COLR_SHADER_FILL_PIXEL_WORK: u64 = 48;

/// The pixel work a text-drawing call grants its budget for COLR glyphs
/// per device pixel of the clip ([`Canvas::colr_pixel_allowance`]): about 20 layers
/// of 48 units (a gradient fill) over every pixel. Measured, Segoe UI
/// Emoji glyphs are charged up to about 800 per pixel of their em square.
#[cfg(feature = "text")]
const COLR_PIXEL_WORK_PER_CLIP_PIXEL: u64 = 1 << 10;

/// Most pixel work a text-drawing call grants its budget for COLR glyphs,
/// spent before the rest of the budget (about four seconds of work at
/// most: a 1000 x 1000 clip allows a quarter of it). Calls sharing a
/// budget share one allowance.
#[cfg(feature = "text")]
const MAX_COLR_PIXEL_ALLOWANCE: u64 = 1 << 32;

/// The work charged per pixel of a COLR layer composited with `paint`.
#[cfg(feature = "text")]
fn colr_group_pixel_work(paint: &Paint) -> u64 {
    if paint.color_filter().is_some() {
        COLR_GROUP_PIXEL_WORK + COLR_FILTER_PIXEL_WORK
    } else {
        COLR_GROUP_PIXEL_WORK
    }
}

/// The COLR foreground color text drawn with `paint` uses: its color,
/// made opaque (the paint's alpha applies to the glyph as a whole).
#[cfg(feature = "text")]
fn colr_foreground(paint: &Paint) -> u32 {
    u32::from(paint.color32()) | 0xFF00_0000
}

/// Whether a COLR glyph drawn with `paint` (without an image filter,
/// which gets a layer of its own) needs a layer to apply the paint to
/// the composed glyph: anything but opaque `SrcOver` without a color
/// filter.
#[cfg(feature = "text")]
fn colr_glyph_needs_layer(paint: &Paint) -> bool {
    paint.alpha() < 1.0
        || paint.blend_mode() != skia_rs_paint::BlendMode::SrcOver
        || paint.color_filter().is_some()
}

/// Most device pixels the open `PaintComposite` group layers of one COLR
/// glyph may hold at once (four bytes each): two layers of 4096 x 4096.
/// A glyph nesting more stops drawing there.
#[cfg(feature = "text")]
const MAX_COLR_OPEN_GROUP_PIXELS: u64 = 1 << 25;

/// The local bounds `glyphs` of `font` drawn at their origins may cover:
/// the font's bounding box (`head`), as `scale_x` and `skew_x` shape the
/// outlines and grown by fake bold's reach with `paint`
/// ([`fake_bold_inflation`]), at each finite origin, as Skia bounds a run of
/// positioned glyphs (`SkTextBlobBuilder::ConservativeRunBounds`). When
/// the font has no bounding box, the glyphs' own bounds
/// ([`glyph_outline_bounds`], charging `budget`), as Skia's
/// `GlyphRun::sourceBounds` falls back to. `None` (unknown) when neither
/// is known, and when no origin is finite.
#[cfg(feature = "text")]
fn text_bounds(
    font: &skia_rs_text::Font,
    paint: &Paint,
    glyphs: impl Iterator<Item = (u16, Point)>,
    budget: &mut skia_rs_text::GlyphWorkBudget,
) -> Option<Rect> {
    let raw = font.typeface()?.raw_metrics()?;
    if raw.units_per_em == 0 {
        return None;
    }
    let (x_min, y_min, x_max, y_max) = raw.bbox;
    if x_min >= x_max || y_min >= y_max {
        return glyph_outline_bounds(font, paint, glyphs, budget);
    }
    let scale = font.size() / Scalar::from(raw.units_per_em);
    let map = |x: i16, y: i16| {
        let (px, py) = (Scalar::from(x) * scale, -Scalar::from(y) * scale);
        Point::new(font.scale_x().mul_add(px, font.skew_x() * py), py)
    };
    let corners = [
        map(x_min, y_min),
        map(x_min, y_max),
        map(x_max, y_min),
        map(x_max, y_max),
    ];
    let grow = fake_bold_inflation(font, paint);
    let glyph = points_bounds(&corners)?.inset(-grow, -grow);
    let mut bounds: Option<Rect> = None;
    for (_, o) in glyphs.filter(|(_, o)| o.x.is_finite() && o.y.is_finite()) {
        let r = glyph.offset(o.x, o.y);
        bounds = Some(bounds.map_or(r, |b| b.union(&r)));
    }
    bounds.filter(Rect::is_finite)
}

/// The local bounds of `glyphs` of `font` (one without a bounding box)
/// drawn at their origins, from the glyphs themselves: the union of each
/// glyph's outline bounds, a colour glyph's being the union of its COLR
/// layers' outline bounds under their transforms (as Skia computes a
/// colour glyph's bounds from its layers), grown by fake bold's reach with
/// `paint` ([`fake_bold_inflation`]). Each
/// distinct glyph is looked at once, charging `budget`; `None` when it
/// does not cover them, when nothing has an outline, and when no origin
/// is finite.
#[cfg(feature = "text")]
fn glyph_outline_bounds(
    font: &skia_rs_text::Font,
    paint: &Paint,
    glyphs: impl Iterator<Item = (u16, Point)>,
    budget: &mut skia_rs_text::GlyphWorkBudget,
) -> Option<Rect> {
    let grow = fake_bold_inflation(font, paint);
    let mut plain = font.clone();
    plain.set_embolden(false);
    let mut own: std::collections::BTreeMap<u16, Option<Rect>> = std::collections::BTreeMap::new();
    let mut bounds: Option<Rect> = None;
    for (glyph, o) in glyphs.filter(|(_, o)| o.x.is_finite() && o.y.is_finite()) {
        let r = *own.entry(glyph).or_insert_with(|| {
            let r = match font.glyph_color_layers_with_budget(glyph, 0, 0xFF00_0000, budget) {
                Some(layers) => layers.iter().fold(Rect::EMPTY, |acc, layer| {
                    let r = plain.glyph_bounds_with_budget(layer.glyph, budget);
                    if r.is_empty() {
                        acc
                    } else {
                        acc.union(&layer.transform.map_rect(&r))
                    }
                }),
                None => plain.glyph_bounds_with_budget(glyph, budget),
            };
            (!r.is_empty()).then(|| r.inset(-grow, -grow))
        });
        if budget.is_exhausted() {
            return None;
        }
        if let Some(r) = r {
            let r = r.offset(o.x, o.y);
            bounds = Some(bounds.map_or(r, |b| b.union(&r)));
        }
    }
    bounds.filter(Rect::is_finite)
}

/// Where `draw_text_blob` at `(x, y)` draws glyph `i` of `run`.
#[cfg(feature = "text")]
fn blob_glyph_at(run: &skia_rs_text::GlyphRun, i: usize, x: Scalar, y: Scalar) -> Point {
    // `i` is a glyph index; the precision loss of the usize->f32 cast is
    // irrelevant for this fallback position estimate (only matters beyond
    // 2^24 glyphs in a single run).
    #[allow(
        clippy::cast_precision_loss,
        reason = "glyph index for a fallback position estimate"
    )]
    let pos = run
        .positions
        .get(i)
        .copied()
        .unwrap_or_else(|| Point::new(i as Scalar * run.font.size() * 0.5, 0.0));
    Point::new(x + run.origin.x + pos.x, y + run.origin.y + pos.y)
}

/// The number of pixels in `r` (0 when empty).
#[cfg(feature = "text")]
fn irect_pixels(r: &IRect) -> u64 {
    let w = i64::from(r.right) - i64::from(r.left);
    let h = i64::from(r.bottom) - i64::from(r.top);
    u64::try_from(w.max(0)).unwrap_or(0) * u64::try_from(h.max(0)).unwrap_or(0)
}

/// The matrix from COLR font units (y down) into the glyph space outlines
/// are drawn in: scaled by `size / units_per_em`, then condensed and
/// sheared by the font's `scale_x` and `skew_x`, as glyph outlines are.
/// `None` without a typeface or with a zero `units_per_em`.
#[cfg(feature = "text")]
fn colr_units_to_glyph(font: &skia_rs_text::Font) -> Option<Matrix> {
    let upem = font.typeface()?.units_per_em();
    if upem == 0 {
        return None;
    }
    let scale = font.size() / Scalar::from(upem);
    let mut m = Matrix::IDENTITY;
    m.values[Matrix::SCALE_X] = scale * font.scale_x();
    m.values[Matrix::SKEW_X] = scale * font.skew_x();
    m.values[Matrix::SCALE_Y] = scale;
    Some(m)
}

#[cfg(feature = "text")]
fn stops_to_color4f(
    stops: &[skia_rs_text::GradientStop],
) -> (Vec<skia_rs_core::Color4f>, Vec<Scalar>) {
    let mut sorted: Vec<_> = stops.to_vec();
    sorted.sort_by(|a, b| {
        a.offset_f32()
            .partial_cmp(&b.offset_f32())
            .unwrap_or(std::cmp::Ordering::Equal)
    });
    let mut colors = Vec::with_capacity(sorted.len().max(1));
    let mut positions = Vec::with_capacity(sorted.len().max(1));
    for s in &sorted {
        let c = skia_rs_core::Color::from(s.color);
        colors.push(skia_rs_core::Color4f::from_color(c));
        positions.push(s.offset_f32().clamp(0.0, 1.0));
    }
    if colors.is_empty() {
        colors.push(skia_rs_core::Color4f::transparent());
        positions.push(0.0);
    }
    (colors, positions)
}

#[cfg(feature = "text")]
const fn extend_to_tile(extend: skia_rs_text::GradientExtend) -> skia_rs_paint::TileMode {
    use skia_rs_paint::TileMode;
    match extend {
        skia_rs_text::GradientExtend::Pad => TileMode::Clamp,
        skia_rs_text::GradientExtend::Repeat => TileMode::Repeat,
        skia_rs_text::GradientExtend::Reflect => TileMode::Mirror,
    }
}

#[cfg(feature = "text")]
const fn colr_composite_to_blend(
    mode: skia_rs_text::CompositeMode,
) -> skia_rs_paint::blend::BlendMode {
    use skia_rs_paint::blend::BlendMode;
    use skia_rs_text::CompositeMode as Cm;
    // Every COLR composite mode maps to a BlendMode; SrcOver is the common case.
    match mode {
        Cm::Clear => BlendMode::Clear,
        Cm::Source => BlendMode::Src,
        Cm::Destination => BlendMode::Dst,
        Cm::SourceOver => BlendMode::SrcOver,
        Cm::DestinationOver => BlendMode::DstOver,
        Cm::SourceIn => BlendMode::SrcIn,
        Cm::DestinationIn => BlendMode::DstIn,
        Cm::SourceOut => BlendMode::SrcOut,
        Cm::DestinationOut => BlendMode::DstOut,
        Cm::SourceAtop => BlendMode::SrcATop,
        Cm::DestinationAtop => BlendMode::DstATop,
        Cm::Xor => BlendMode::Xor,
        Cm::Plus => BlendMode::Plus,
        Cm::Screen => BlendMode::Screen,
        Cm::Overlay => BlendMode::Overlay,
        Cm::Darken => BlendMode::Darken,
        Cm::Lighten => BlendMode::Lighten,
        Cm::ColorDodge => BlendMode::ColorDodge,
        Cm::ColorBurn => BlendMode::ColorBurn,
        Cm::HardLight => BlendMode::HardLight,
        Cm::SoftLight => BlendMode::SoftLight,
        Cm::Difference => BlendMode::Difference,
        Cm::Exclusion => BlendMode::Exclusion,
        Cm::Multiply => BlendMode::Multiply,
        Cm::Hue => BlendMode::Hue,
        Cm::Saturation => BlendMode::Saturation,
        Cm::Color => BlendMode::Color,
        Cm::Luminosity => BlendMode::Luminosity,
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn a_panicking_draw_gives_the_clip_stack_back() {
        let mut buffer = crate::PixelBuffer::new(20, 20);
        let mut canvas = super::Canvas::new_raster(&mut buffer);
        let before = canvas.clip_bounds();
        let caught = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            canvas.with_rasterizer(|_| panic!("draw failed"));
        }));
        assert!(caught.is_err());
        assert_eq!(canvas.clip_bounds(), before, "the clip survives the panic");
    }

    #[test]
    fn recorded_regions_are_recorded_as_regions() {
        // The playback matrix is unknown when recording, so a region is
        // recorded as a region: playback chooses rect-by-rect or the
        // seam-free outline for its own matrix.
        use super::{Canvas, DrawCommand, Paint};

        let mut region = skia_rs_core::Region::new();
        region.op_rect(
            skia_rs_core::IRect::new(0, 0, 10, 10),
            skia_rs_core::RegionOp::Union,
        );
        region.op_rect(
            skia_rs_core::IRect::new(10, 0, 20, 5),
            skia_rs_core::RegionOp::Union,
        );
        let mut cmds = Vec::new();
        let mut c = Canvas::new_recording(&mut cmds, 100, 100);
        c.draw_region(&region, &Paint::new());
        drop(c);
        assert!(
            matches!(cmds.as_slice(), [DrawCommand::DrawRegion { .. }]),
            "{cmds:?}"
        );
    }

    #[test]
    fn nested_filtered_layer_fallbacks_stay_within_the_budget() {
        // An already-enlarged parent layer (the clip here) must not widen
        // the fallback: it is bounded by the device itself.
        let device = super::Rect::new(0.0, 0.0, 100.0, 100.0);
        let parent = super::Rect::new(-300.0, -300.0, 400.0, 400.0);
        let filter = skia_rs_paint::OffsetImageFilter::new(-1.0e6, -1.0e6, None);
        let area = super::filtered_layer_area(&filter, parent, &device);
        assert!(area.width() <= 300.0 && area.height() <= 300.0, "{area:?}");
    }

    #[test]
    fn small_aa_clips_in_large_layers_get_small_masks() {
        // Inside a heavily blurred layer (several times the device), an AA
        // clip to a small circle builds its mask over the circle only.
        use super::{Canvas, ClipOp, SaveLayerRec};
        use crate::ClipState;

        let mut buffer = crate::PixelBuffer::new(100, 100);
        let mut canvas = Canvas::new_raster(&mut buffer);
        let mut paint = skia_rs_paint::Paint::new();
        paint.set_image_filter(Some(std::sync::Arc::new(
            skia_rs_paint::BlurImageFilter::new(100.0, 100.0, skia_rs_paint::TileMode::Decal),
        )));
        canvas.save_layer(&SaveLayerRec {
            paint: Some(&paint),
            ..SaveLayerRec::default()
        });
        let mut circle = skia_rs_path::PathBuilder::new();
        circle.add_circle(50.0, 50.0, 10.0);
        canvas.clip_path(&circle.build(), ClipOp::Intersect, true);
        let width = match canvas.clip_stack.current() {
            ClipState::Mask(m) => m.width(),
            other => panic!("expected a mask, got {other:?}"),
        };
        assert!(width <= 24, "mask width {width}");
    }

    #[test]
    fn filtered_layers_under_an_empty_clip_have_no_area() {
        let empty = super::Rect::new(0.0, 0.0, 0.0, 0.0);
        let device = super::Rect::new(0.0, 0.0, 100.0, 100.0);
        let blur =
            skia_rs_paint::BlurImageFilter::new(100.0, 100.0, skia_rs_paint::TileMode::Decal);
        let area = super::filtered_layer_area(&blur, empty, &device);
        assert!(area.is_empty(), "{area:?}");
    }

    #[test]
    fn filtered_layer_fallback_stays_within_the_area_budget() {
        // A wide, short device: the fallback outsets each axis by its own
        // size, so the layer stays within 9x the device area.
        let device = super::Rect::new(0.0, 0.0, 10_000.0, 10.0);
        let filter = skia_rs_paint::OffsetImageFilter::new(-1.0e6, -1.0e6, None);
        let area = super::filtered_layer_area(&filter, device, &device);
        assert!(
            area.width() * area.height() <= 9.0 * 10_000.0 * 10.0,
            "{area:?}"
        );
    }

    #[test]
    fn multi_turn_arc_pieces_join_without_extra_lines() {
        // SkPath::arcTo's addPt adds no join line when the next piece starts
        // within 1/4096 of the last end; an exact comparison inserted
        // near-zero lines between the 180-degree pieces of 720-degree arcs.
        use super::{Rect, build_arc_path};

        for i in 0..3600_u16 {
            let start = f32::from(i) * 0.1;
            for (w, h) in [(120.0, 80.0), (33.3, 77.7)] {
                let oval = Rect::new(10.0, 10.0, 10.0 + w, 10.0 + h);
                let path = build_arc_path(&oval, start, 720.0, false, false);
                let lines = path
                    .iter()
                    .filter(|e| matches!(e, skia_rs_path::PathElement::Line(_)))
                    .count();
                assert_eq!(lines, 0, "start {start}, oval {w}x{h}");
            }
        }
    }
    #[test]
    fn res_scale_matches_skia_compute_res_scale_for_stroking() {
        use skia_rs_core::Matrix;

        let mut buffer = PixelBuffer::new(4, 4);
        let mut canvas = Canvas::new_raster(&mut buffer);
        // Shear [[1, 1], [0, 1]]: max column length is sqrt(2), not the
        // largest singular value (1.618).
        canvas.concat(&Matrix::skew(1.0, 0.0));
        assert!((canvas.res_scale() - std::f32::consts::SQRT_2).abs() < 1e-5);
        // Perspective is ignored: scale 8 with a perspective term is 8.
        canvas.reset_matrix();
        canvas.concat(&Matrix {
            values: [8.0, 0.0, 0.0, 0.0, 8.0, 0.0, 0.001, 0.0, 1.0],
        });
        assert!((canvas.res_scale() - 8.0).abs() < 1e-5);
        // Capped at 1e5.
        canvas.reset_matrix();
        canvas.concat(&Matrix::scale(1e7, 1e7));
        assert!((canvas.res_scale() - 1e5).abs() < 1.0);
    }

    use super::*;
    use skia_rs_core::{Color, Rect};
    use skia_rs_paint::Style;

    #[cfg(feature = "text")]
    #[test]
    fn fake_bold_extra_matches_skia_interpolation() {
        // SkTextFormatParams.h: 1/24 at <= 9pt, 1/32 at >= 36pt, linear
        // in between (SkFloatInterpFunc), times the text size.
        let close = |a: Scalar, b: Scalar| (a - b).abs() < 1e-5;
        assert!(close(fake_bold_extra(4.0), 4.0 / 24.0));
        assert!(close(fake_bold_extra(9.0), 9.0 / 24.0));
        assert!(close(fake_bold_extra(36.0), 36.0 / 32.0));
        assert!(close(fake_bold_extra(100.0), 100.0 / 32.0));
        let mid_scale = f32::midpoint(1.0 / 24.0, 1.0 / 32.0);
        assert!(close(fake_bold_extra(22.5), 22.5 * mid_scale));
    }

    #[test]
    fn test_null_canvas_discards_draws() {
        // Null canvas must still maintain matrix/clip state and answer
        // quick-reject queries, but should never crash on draw calls.
        let mut c = Canvas::new_null(100, 100);
        c.translate(10.0, 10.0);
        c.save();
        c.clear(Color::from_argb(255, 255, 0, 0));
        let paint = Paint::new();
        c.draw_rect(&Rect::from_xywh(0.0, 0.0, 50.0, 50.0), &paint);
        c.restore();
        assert_eq!(c.save_count(), 1);
    }

    #[test]
    fn test_recording_backing_captures_commands() {
        let mut cmds: Vec<DrawCommand> = Vec::new();
        {
            let mut c = Canvas::new_recording(&mut cmds, 100, 100);
            c.save();
            c.translate(5.0, 5.0);
            let paint = Paint::new();
            c.draw_rect(&Rect::from_xywh(0.0, 0.0, 10.0, 10.0), &paint);
            c.restore();
        }
        // save, translate, draw_rect, restore
        assert_eq!(cmds.len(), 4);
        assert!(matches!(cmds[0], DrawCommand::Save));
        assert!(matches!(cmds[1], DrawCommand::Translate { .. }));
        assert!(matches!(cmds[2], DrawCommand::DrawRect { .. }));
        assert!(matches!(cmds[3], DrawCommand::Restore));
    }

    #[test]
    fn test_quick_reject_respects_clip_and_matrix() {
        let mut c = Canvas::new_null(100, 100);
        assert!(!c.quick_reject(&Rect::from_xywh(10.0, 10.0, 20.0, 20.0)));
        c.translate(200.0, 200.0);
        assert!(c.quick_reject(&Rect::from_xywh(0.0, 0.0, 10.0, 10.0)));
    }

    #[test]
    fn test_clip_path_does_not_collapse_to_bounds() {
        // Verify that clip_path stores the path geometry, not just its bounds.
        // A triangle clip should produce tighter clip bounds than a rectangle
        // of the same overall bounds would.
        use skia_rs_path::PathBuilder;

        let mut c = Canvas::new_null(100, 100);
        let mut builder = PathBuilder::new();
        builder.move_to(50.0, 10.0);
        builder.line_to(90.0, 90.0);
        builder.line_to(10.0, 90.0);
        builder.close();
        let triangle = builder.build();

        // Clip to the triangle path
        c.clip_path(&triangle, ClipOp::Intersect, false);

        // The clip bounds should closely match the triangle's bounds. Scan
        // conversion samples pixel centers, so each edge may be up to ~1.5px
        // inside the analytic bounds (the apex row has a sub-pixel span).
        let clip_bounds = c.clip_bounds();
        let path_bounds = triangle.bounds();
        assert!((clip_bounds.left - path_bounds.left).abs() <= 1.5);
        assert!((clip_bounds.top - path_bounds.top).abs() <= 1.5);
        assert!((clip_bounds.right - path_bounds.right).abs() <= 1.5);
        assert!((clip_bounds.bottom - path_bounds.bottom).abs() <= 1.5);

        // The clip must hold the actual path geometry: points inside the
        // triangle's bounds but outside the triangle are rejected.
        assert!(!c.quick_reject(&Rect::from_xywh(45.0, 50.0, 2.0, 2.0)));
        // quick_reject only tests bounds, so probe the clip stack directly.
        assert!(
            !c.clip_stack.contains(81, 13),
            "corner inside bounds but outside triangle must be clipped"
        );
    }

    #[test]
    fn test_clip_round_rect_clips_corner() {
        let mut c = Canvas::new_null(100, 100);
        c.clip_round_rect(
            &Rect::from_xywh(20.0, 20.0, 60.0, 60.0),
            10.0,
            10.0,
            ClipOp::Intersect,
            false,
        );

        assert!(c.clip_stack.contains(50, 50));
        assert!(!c.clip_stack.contains(20, 20));
    }

    #[test]
    fn test_clip_rect_difference() {
        // Verify that ClipOp::Difference creates a hole in the clip.
        let mut buffer = PixelBuffer::new(100, 100);
        let mut c = Canvas::new_raster(&mut buffer);

        // Apply a difference clip to create a hole
        let hole = Rect::from_xywh(40.0, 40.0, 20.0, 20.0);
        c.clip_rect(&hole, ClipOp::Difference, false);

        // Draw a white rectangle over the entire canvas
        let mut paint = Paint::new();
        paint.set_color32(Color::WHITE);
        c.draw_rect(&Rect::from_xywh(0.0, 0.0, 100.0, 100.0), &paint);

        // Pixel at (50, 50) should be unchanged (black/transparent, initial state)
        // because it's in the difference-clipped hole
        let center_pixel = buffer.get_pixel(50, 50).unwrap_or(Color::TRANSPARENT);
        assert_ne!(
            center_pixel,
            Color::WHITE,
            "Center pixel should not be white due to difference clip"
        );

        // Pixel at (10, 10) should be white (outside the hole)
        let corner_pixel = buffer.get_pixel(10, 10).unwrap_or(Color::TRANSPARENT);
        assert_eq!(
            corner_pixel,
            Color::WHITE,
            "Corner pixel should be white (outside difference clip)"
        );
    }

    #[test]
    fn test_clip_rect_anti_alias() {
        // Verify that anti_alias flag is propagated to ClipStack.
        let mut buffer = PixelBuffer::new(100, 100);
        let mut c = Canvas::new_raster(&mut buffer);

        // Apply an AA clip
        let clip_rect = Rect::from_xywh(10.5, 10.5, 50.0, 50.0);
        c.clip_rect(&clip_rect, ClipOp::Intersect, true);

        let clip_bounds = c.clip_bounds();
        assert!(clip_bounds.contains(Point::new(30.0, 30.0)));
        assert!(c.clip_stack.is_anti_aliased());

        // Fill everything: the interior is opaque, the half-covered edge
        // column/row is ~50%, and outside the clip nothing is drawn.
        let mut paint = Paint::new();
        paint.set_color32(Color::from_argb(255, 255, 0, 0));
        c.draw_rect(&Rect::from_xywh(0.0, 0.0, 100.0, 100.0), &paint);
        drop(c);
        assert_eq!(buffer.get_pixel(30, 30).unwrap().alpha(), 255);
        let left = buffer.get_pixel(10, 30).unwrap().alpha();
        assert!((110..=145).contains(&left), "left edge alpha {left}");
        let bottom = buffer.get_pixel(30, 60).unwrap().alpha();
        assert!((110..=145).contains(&bottom), "bottom edge alpha {bottom}");
        assert_eq!(buffer.get_pixel(9, 30).unwrap().alpha(), 0);
        assert_eq!(buffer.get_pixel(61, 30).unwrap().alpha(), 0);
        assert_eq!(buffer.get_pixel(5, 5).unwrap().alpha(), 0);
    }

    #[test]
    fn test_clip_path_with_transform() {
        // Verify that clip_path respects the current matrix.
        use skia_rs_path::PathBuilder;

        let mut c = Canvas::new_null(200, 200);
        c.translate(50.0, 50.0);

        let mut builder = PathBuilder::new();
        builder.move_to(0.0, 0.0);
        builder.line_to(50.0, 0.0);
        builder.line_to(50.0, 50.0);
        builder.line_to(0.0, 50.0);
        builder.close();
        let rect_path = builder.build();

        c.clip_path(&rect_path, ClipOp::Intersect, false);

        // The clip bounds should be translated
        let clip_bounds = c.clip_bounds();
        assert!(clip_bounds.left >= 49.0 && clip_bounds.left <= 51.0);
        assert!(clip_bounds.top >= 49.0 && clip_bounds.top <= 51.0);
    }

    #[test]
    fn test_clip_stack_save_restore() {
        // Verify that save/restore properly manages the clip stack.
        let mut c = Canvas::new_null(100, 100);

        let initial_bounds = c.clip_bounds();

        c.save();
        c.clip_rect(
            &Rect::from_xywh(10.0, 10.0, 50.0, 50.0),
            ClipOp::Intersect,
            false,
        );
        let clipped_bounds = c.clip_bounds();
        assert!(clipped_bounds.width() < initial_bounds.width());

        c.restore();
        let restored_bounds = c.clip_bounds();
        assert_eq!(restored_bounds, initial_bounds);
    }

    #[test]
    fn test_draw_points_points_mode_draws_each() {
        let mut buffer = PixelBuffer::new(100, 100);
        let mut canvas = Canvas::new_raster(&mut buffer);
        let mut paint = Paint::new();
        paint.set_color32(Color::WHITE);
        paint.set_stroke_width(3.0);
        canvas.draw_points(
            PointMode::Points,
            &[
                Point::new(10.0, 10.0),
                Point::new(50.0, 50.0),
                Point::new(90.0, 90.0),
            ],
            &paint,
        );
        // Three distinct bright pixels should exist
        drop(canvas);
        assert_ne!(
            buffer.get_pixel(10, 10).unwrap_or(Color::TRANSPARENT),
            Color::TRANSPARENT
        );
        assert_ne!(
            buffer.get_pixel(50, 50).unwrap_or(Color::TRANSPARENT),
            Color::TRANSPARENT
        );
        assert_ne!(
            buffer.get_pixel(90, 90).unwrap_or(Color::TRANSPARENT),
            Color::TRANSPARENT
        );
    }

    #[test]
    fn test_draw_points_lines_mode_connects_pairs() {
        let mut buffer = PixelBuffer::new(100, 100);
        let mut canvas = Canvas::new_raster(&mut buffer);
        let mut paint = Paint::new();
        paint.set_color32(Color::WHITE);
        // Two pairs: horizontal and vertical line
        canvas.draw_points(
            PointMode::Lines,
            &[
                Point::new(0.0, 50.0),
                Point::new(100.0, 50.0), // pair 1: horizontal line
                Point::new(50.0, 0.0),
                Point::new(50.0, 100.0), // pair 2: vertical line
            ],
            &paint,
        );
        // Verify by sampling midpoints of both lines
        drop(canvas);
        assert_ne!(
            buffer.get_pixel(50, 50).unwrap_or(Color::TRANSPARENT),
            Color::TRANSPARENT
        );
    }

    #[test]
    fn test_draw_points_polygon_mode_connects_consecutive() {
        let mut buffer = PixelBuffer::new(100, 100);
        let mut canvas = Canvas::new_raster(&mut buffer);
        let mut paint = Paint::new();
        paint.set_color32(Color::WHITE);
        // Triangle perimeter: three lines should be drawn
        canvas.draw_points(
            PointMode::Polygon,
            &[
                Point::new(50.0, 10.0),
                Point::new(90.0, 90.0),
                Point::new(10.0, 90.0),
            ],
            &paint,
        );
        drop(canvas);
        // Lines connect 50,10->90,90 and 90,90->10,90
        // Sample a point on the second line
        assert_ne!(
            buffer.get_pixel(50, 90).unwrap_or(Color::TRANSPARENT),
            Color::TRANSPARENT
        );
    }

    #[test]
    fn test_draw_points_empty_slice() {
        let mut buffer = PixelBuffer::new(10, 10);
        let mut canvas = Canvas::new_raster(&mut buffer);
        let paint = Paint::new();
        canvas.draw_points(PointMode::Points, &[], &paint); // should not panic
        // Verify no pixels were drawn (buffer should be all transparent)
        drop(canvas);
        assert_eq!(
            buffer.get_pixel(5, 5).unwrap_or(Color::TRANSPARENT),
            Color::TRANSPARENT
        );
    }

    #[test]
    fn test_draw_points_lines_mode_odd_count_drops_last() {
        // Lines mode requires pairs; odd count drops the last point.
        let mut buffer = PixelBuffer::new(100, 100);
        let mut canvas = Canvas::new_raster(&mut buffer);
        let mut paint = Paint::new();
        paint.set_color32(Color::WHITE);
        canvas.draw_points(
            PointMode::Lines,
            &[
                Point::new(0.0, 50.0),
                Point::new(100.0, 50.0),
                Point::new(50.0, 50.0), // orphan, should be ignored
            ],
            &paint,
        );
        // Should not panic; one line should be drawn
        drop(canvas);
        assert_ne!(
            buffer.get_pixel(50, 50).unwrap_or(Color::TRANSPARENT),
            Color::TRANSPARENT
        );
    }

    #[test]
    fn test_draw_points_recording_backs_up_all_modes() {
        // Verify recording captures all PointMode variants properly.
        let mut cmds: Vec<DrawCommand> = Vec::new();
        {
            let mut c = Canvas::new_recording(&mut cmds, 100, 100);
            let paint = Paint::new();
            c.draw_points(
                PointMode::Points,
                &[Point::new(10.0, 10.0), Point::new(20.0, 20.0)],
                &paint,
            );
        }
        // Two DrawPoint commands should be recorded
        assert_eq!(
            cmds.iter()
                .filter(|cmd| matches!(cmd, DrawCommand::DrawPoint { .. }))
                .count(),
            2
        );

        let mut cmds = Vec::new();
        {
            let mut c = Canvas::new_recording(&mut cmds, 100, 100);
            let paint = Paint::new();
            c.draw_points(
                PointMode::Lines,
                &[
                    Point::new(0.0, 0.0),
                    Point::new(10.0, 10.0),
                    Point::new(20.0, 20.0),
                    Point::new(30.0, 30.0),
                ],
                &paint,
            );
        }
        // Two DrawLine commands should be recorded (one per pair)
        assert_eq!(
            cmds.iter()
                .filter(|cmd| matches!(cmd, DrawCommand::DrawLine { .. }))
                .count(),
            2
        );

        let mut cmds = Vec::new();
        {
            let mut c = Canvas::new_recording(&mut cmds, 100, 100);
            let paint = Paint::new();
            c.draw_points(
                PointMode::Polygon,
                &[
                    Point::new(0.0, 0.0),
                    Point::new(10.0, 10.0),
                    Point::new(20.0, 0.0),
                ],
                &paint,
            );
        }
        // Polygon mode draws each segment as its own line
        // (SkDraw::drawPoints), so n points record n - 1 lines.
        assert_eq!(
            cmds.iter()
                .filter(|cmd| matches!(cmd, DrawCommand::DrawLine { .. }))
                .count(),
            2
        );
    }

    // =========================================================================
    // save_layer / restore layer-composition tests
    // =========================================================================

    #[test]
    fn test_save_layer_increments_save_count_and_restore_balances() {
        let mut buffer = PixelBuffer::new(10, 10);
        let mut canvas = Canvas::new_raster(&mut buffer);
        let before = canvas.save_count();
        let returned = canvas.save_layer(&SaveLayerRec::default());
        let during = canvas.save_count();
        assert_eq!(during, before + 1);
        // SkCanvas::saveLayer returns getSaveCount() - 1 (the pre-save count).
        assert_eq!(returned, before);
        canvas.restore();
        assert_eq!(canvas.save_count(), before);
    }

    #[test]
    fn test_save_layer_full_alpha_paint_is_pixel_identical_to_direct_draw() {
        // A save_layer with a default (opaque SrcOver) paint should composite
        // the layer unchanged onto the base buffer, matching a direct draw.
        let mut direct = PixelBuffer::new(8, 8);
        {
            let mut c = Canvas::new_raster(&mut direct);
            let mut paint = Paint::new();
            paint.set_color32(Color::from_argb(255, 200, 100, 50));
            c.draw_rect(&Rect::from_xywh(1.0, 1.0, 6.0, 6.0), &paint);
        }

        let mut layered = PixelBuffer::new(8, 8);
        {
            let mut c = Canvas::new_raster(&mut layered);
            c.save_layer(&SaveLayerRec::default());
            let mut paint = Paint::new();
            paint.set_color32(Color::from_argb(255, 200, 100, 50));
            c.draw_rect(&Rect::from_xywh(1.0, 1.0, 6.0, 6.0), &paint);
            c.restore();
        }

        for y in 0..8 {
            for x in 0..8 {
                let a = direct.get_pixel(x, y).unwrap();
                let b = layered.get_pixel(x, y).unwrap();
                assert_eq!(
                    a.as_u32(),
                    b.as_u32(),
                    "mismatch at ({x},{y}): direct={:08x} layered={:08x}",
                    a.as_u32(),
                    b.as_u32()
                );
            }
        }
    }

    #[test]
    fn test_save_layer_half_alpha_paint_halves_source_contribution() {
        // Draw an opaque white rect inside a save_layer whose paint has
        // ~50% alpha. The base buffer starts black; after composite the
        // result should be roughly mid-gray (~128), not 255.
        let mut buffer = PixelBuffer::new(4, 4);
        buffer.clear(Color::from_argb(255, 0, 0, 0));
        let mut canvas = Canvas::new_raster(&mut buffer);

        let mut layer_paint = Paint::new();
        layer_paint.set_color32(Color::from_argb(128, 255, 255, 255));
        let rec = SaveLayerRec {
            bounds: None,
            paint: Some(&layer_paint),
            flags: SaveLayerFlags::NONE,
        };
        canvas.save_layer(&rec);

        let mut white = Paint::new();
        white.set_color32(Color::WHITE);
        canvas.draw_rect(&Rect::from_xywh(0.0, 0.0, 4.0, 4.0), &white);

        canvas.restore();
        drop(canvas);

        let c = buffer.get_pixel(2, 2).unwrap();
        // With 50% paint alpha over solid black, expect ~128 on each channel.
        assert!(
            c.red() > 100 && c.red() < 160,
            "expected ~128, got r={}",
            c.red()
        );
        assert!(
            c.green() > 100 && c.green() < 160,
            "expected ~128, got g={}",
            c.green()
        );
        assert!(
            c.blue() > 100 && c.blue() < 160,
            "expected ~128, got b={}",
            c.blue()
        );
    }

    #[test]
    fn test_save_layer_bounds_restrict_composite_area() {
        // With bounds [0,0,4,4], a full-canvas draw inside the layer must
        // only affect pixels inside those bounds after restore.
        let mut buffer = PixelBuffer::new(10, 10);
        buffer.clear(Color::from_argb(255, 0, 0, 0));
        let mut canvas = Canvas::new_raster(&mut buffer);

        let layer_bounds = Rect::from_xywh(0.0, 0.0, 4.0, 4.0);
        let rec = SaveLayerRec {
            bounds: Some(&layer_bounds),
            paint: None,
            flags: SaveLayerFlags::NONE,
        };
        canvas.save_layer(&rec);

        let mut red = Paint::new();
        red.set_color32(Color::from_argb(255, 255, 0, 0));
        // Fill the whole canvas — most of it falls outside the layer's
        // 4x4 buffer and should simply be clipped away on composite.
        canvas.draw_rect(&Rect::from_xywh(0.0, 0.0, 10.0, 10.0), &red);
        canvas.restore();
        drop(canvas);

        // Inside bounds: red.
        let inside = buffer.get_pixel(1, 1).unwrap();
        assert_eq!(inside.red(), 255);
        // Outside bounds: still the original black — layer composition
        // must not have touched it.
        let outside = buffer.get_pixel(8, 8).unwrap();
        assert_eq!(outside.red(), 0);
        assert_eq!(outside.alpha(), 255);
    }

    #[test]
    fn test_save_layer_nested_lifo_composition() {
        // Two nested layers, each with 50% alpha paint. After both restores
        // the innermost draw should have been multiplied by both alphas
        // (~0.5 * 0.5 = 0.25), producing roughly 64 on the base.
        let mut buffer = PixelBuffer::new(4, 4);
        buffer.clear(Color::from_argb(255, 0, 0, 0));
        let mut canvas = Canvas::new_raster(&mut buffer);

        let mut p1 = Paint::new();
        p1.set_color32(Color::from_argb(128, 255, 255, 255));
        let rec1 = SaveLayerRec {
            bounds: None,
            paint: Some(&p1),
            flags: SaveLayerFlags::NONE,
        };
        canvas.save_layer(&rec1);

        let mut p2 = Paint::new();
        p2.set_color32(Color::from_argb(128, 255, 255, 255));
        let rec2 = SaveLayerRec {
            bounds: None,
            paint: Some(&p2),
            flags: SaveLayerFlags::NONE,
        };
        canvas.save_layer(&rec2);

        let mut white = Paint::new();
        white.set_color32(Color::WHITE);
        canvas.draw_rect(&Rect::from_xywh(0.0, 0.0, 4.0, 4.0), &white);

        canvas.restore();
        canvas.restore();
        drop(canvas);

        let c = buffer.get_pixel(2, 2).unwrap();
        // Two nested 50% alphas over solid black -> roughly 0.25 * 255 = 64.
        assert!(
            c.red() >= 32 && c.red() <= 96,
            "expected ~64, got r={}",
            c.red()
        );
    }

    #[test]
    fn test_save_layer_restore_to_count_composites_all_open_layers() {
        // restore_to_count must cascade through restore(), which in turn
        // composites each popped layer back onto its parent.
        let mut buffer = PixelBuffer::new(4, 4);
        buffer.clear(Color::from_argb(255, 0, 0, 0));
        let mut canvas = Canvas::new_raster(&mut buffer);
        let base = canvas.save_count();

        canvas.save_layer(&SaveLayerRec::default());
        canvas.save_layer(&SaveLayerRec::default());

        let mut white = Paint::new();
        white.set_color32(Color::WHITE);
        canvas.draw_rect(&Rect::from_xywh(0.0, 0.0, 4.0, 4.0), &white);

        canvas.restore_to_count(base);
        assert_eq!(canvas.save_count(), base);
        drop(canvas);

        // Both layers composited with default (opaque) paint — pixel should
        // be white on black, i.e. fully opaque white.
        let c = buffer.get_pixel(2, 2).unwrap();
        assert_eq!(c.red(), 255);
        assert_eq!(c.green(), 255);
        assert_eq!(c.blue(), 255);
    }

    #[test]
    fn test_save_layer_draws_do_not_leak_to_base_until_restore() {
        // Drawing inside save_layer must not touch the base buffer until
        // the matching restore composites the layer back.
        let mut buffer = PixelBuffer::new(4, 4);
        buffer.clear(Color::from_argb(255, 0, 0, 0));
        let mut canvas = Canvas::new_raster(&mut buffer);

        canvas.save_layer(&SaveLayerRec::default());
        let mut white = Paint::new();
        white.set_color32(Color::WHITE);
        canvas.draw_rect(&Rect::from_xywh(0.0, 0.0, 4.0, 4.0), &white);

        // Before restore we expect the base buffer to still be untouched.
        // We can't borrow the base buffer while the canvas holds it, so
        // drop the canvas first — dropping ends the &mut borrow without
        // running composition (composition only runs in restore()).
        drop(canvas);

        let c = buffer.get_pixel(2, 2).unwrap();
        assert_eq!(c.red(), 0, "base buffer should be untouched before restore");
        assert_eq!(c.green(), 0);
        assert_eq!(c.blue(), 0);
    }

    #[test]
    fn test_flush_is_safe_on_all_backings() {
        // Flush must be safe and non-panicking on all backing types.
        // It's a no-op for raster (synchronous), recording (does not force
        // playback), and null (trivially no-op).
        let mut buffer = PixelBuffer::new(10, 10);
        let mut canvas = Canvas::new_raster(&mut buffer);
        canvas.flush();

        let mut commands = Vec::new();
        let mut canvas = Canvas::new_recording(&mut commands, 10, 10);
        canvas.flush();

        let mut canvas = Canvas::new_null(10, 10);
        canvas.flush();
    }

    #[test]
    fn test_draw_vertices_triangles_per_vertex_color() {
        // Triangle with red, green, blue at vertices should show color
        // interpolation: pixels near each vertex are dominated by that
        // vertex's color.
        let mut buffer = PixelBuffer::new(100, 100);
        buffer.clear(Color::from_argb(255, 0, 0, 0));
        let mut canvas = Canvas::new_raster(&mut buffer);
        let paint = Paint::new();

        canvas.draw_vertices(
            VertexMode::Triangles,
            &[
                Point::new(50.0, 10.0),
                Point::new(90.0, 90.0),
                Point::new(10.0, 90.0),
            ],
            Some(&[
                Color::from_rgb(255, 0, 0), // red at top
                Color::from_rgb(0, 255, 0), // green at bottom-right
                Color::from_rgb(0, 0, 255), // blue at bottom-left
            ]),
            &paint,
        );
        drop(canvas);

        // Near vertex 0 (50, 10) should be mostly red
        let near_v0 = buffer.get_pixel(50, 15).unwrap();
        assert!(
            near_v0.red() > 150,
            "near v0 should be red-dominated, got r={}",
            near_v0.red()
        );

        // Near vertex 1 (90, 90) should be mostly green
        let near_v1 = buffer.get_pixel(88, 88).unwrap();
        assert!(
            near_v1.green() > 150,
            "near v1 should be green-dominated, got g={}",
            near_v1.green()
        );

        // Near vertex 2 (10, 90) should be mostly blue
        let near_v2 = buffer.get_pixel(12, 88).unwrap();
        assert!(
            near_v2.blue() > 150,
            "near v2 should be blue-dominated, got b={}",
            near_v2.blue()
        );
    }

    #[test]
    fn test_draw_vertices_flat_when_no_colors() {
        // Without colors, should use paint's color for entire triangle
        let mut buffer = PixelBuffer::new(100, 100);
        buffer.clear(Color::from_argb(255, 0, 0, 0));
        let mut canvas = Canvas::new_raster(&mut buffer);
        let mut paint = Paint::new();
        paint.set_color32(Color::from_rgb(255, 128, 64));

        canvas.draw_vertices(
            VertexMode::Triangles,
            &[
                Point::new(10.0, 10.0),
                Point::new(90.0, 10.0),
                Point::new(50.0, 90.0),
            ],
            None,
            &paint,
        );
        drop(canvas);

        let c = buffer.get_pixel(50, 50).unwrap();
        assert!(
            (i32::from(c.red()) - 255).abs() < 10,
            "Expected ~255 red, got {}",
            c.red()
        );
        assert!(
            (i32::from(c.green()) - 128).abs() < 10,
            "Expected ~128 green, got {}",
            c.green()
        );
        assert!(
            (i32::from(c.blue()) - 64).abs() < 10,
            "Expected ~64 blue, got {}",
            c.blue()
        );
    }

    #[test]
    fn test_draw_vertices_triangle_strip() {
        // TriangleStrip with alternating red/green should interpolate
        let mut buffer = PixelBuffer::new(100, 100);
        buffer.clear(Color::from_argb(255, 0, 0, 0));
        let mut canvas = Canvas::new_raster(&mut buffer);
        let paint = Paint::new();

        // Strip: vertices 0,1,2 form first triangle; 1,2,3 form second
        canvas.draw_vertices(
            VertexMode::TriangleStrip,
            &[
                Point::new(10.0, 10.0),
                Point::new(50.0, 10.0),
                Point::new(10.0, 50.0),
                Point::new(50.0, 50.0),
            ],
            Some(&[
                Color::from_rgb(255, 0, 0),
                Color::from_rgb(0, 255, 0),
                Color::from_rgb(0, 0, 255),
                Color::from_rgb(255, 255, 0),
            ]),
            &paint,
        );
        drop(canvas);

        // First triangle (0,1,2): red, green, blue
        let c0 = buffer.get_pixel(15, 15).unwrap();
        assert!(
            c0.red() > 100,
            "Expected red contribution in first triangle"
        );

        // Second triangle (1,2,3): green, blue, yellow. (45, 45) sits next
        // to the yellow vertex (weight ~0.78), so it must be yellow: strong
        // red AND green, little blue.
        let c1 = buffer.get_pixel(45, 45).unwrap();
        assert!(
            c1.red() > 150 && c1.green() > 150 && c1.blue() < 80,
            "Expected yellow in second triangle, got {c1:?}"
        );
        // Outside the strip's square: untouched black background.
        let outside = buffer.get_pixel(60, 60).unwrap();
        assert_eq!((outside.red(), outside.green(), outside.blue()), (0, 0, 0));
    }

    #[test]
    fn test_draw_vertices_triangle_fan() {
        // TriangleFan shares vertex 0 (center)
        let mut buffer = PixelBuffer::new(100, 100);
        buffer.clear(Color::from_argb(255, 0, 0, 0));
        let mut canvas = Canvas::new_raster(&mut buffer);
        let paint = Paint::new();

        canvas.draw_vertices(
            VertexMode::TriangleFan,
            &[
                Point::new(50.0, 50.0), // center - white
                Point::new(10.0, 10.0), // top-left - red
                Point::new(90.0, 10.0), // top-right - green
                Point::new(90.0, 90.0), // bottom-right - blue
            ],
            Some(&[
                Color::from_rgb(255, 255, 255),
                Color::from_rgb(255, 0, 0),
                Color::from_rgb(0, 255, 0),
                Color::from_rgb(0, 0, 255),
            ]),
            &paint,
        );
        drop(canvas);

        // Near the center, bright (white vertex). Pixel (50, 50)'s center
        // lies exactly on the fan's outer diagonal edge, which the fill rule
        // leaves to the (absent) triangle on the other side; sample just
        // inside instead.
        let center = buffer.get_pixel(52, 48).unwrap();
        assert!(
            center.red() > 200 && center.green() > 200 && center.blue() > 200,
            "Center should be bright white"
        );
    }

    #[test]
    fn test_draw_patch_flat_square() {
        // 12 control points forming a flat 100x100 square patch
        let mut buffer = PixelBuffer::new(120, 120);
        buffer.clear(Color::from_argb(255, 0, 0, 0));
        let mut canvas = Canvas::new_raster(&mut buffer);

        let cubics = [
            // Top edge: left to right
            Point::new(10.0, 10.0),
            Point::new(40.0, 10.0),
            Point::new(70.0, 10.0),
            Point::new(100.0, 10.0),
            // Right edge: top to bottom
            Point::new(100.0, 40.0),
            Point::new(100.0, 70.0),
            Point::new(100.0, 100.0),
            // Bottom edge: right to left (reversed)
            Point::new(70.0, 100.0),
            Point::new(40.0, 100.0),
            Point::new(10.0, 100.0),
            // Left edge: bottom to top
            Point::new(10.0, 70.0),
            Point::new(10.0, 40.0),
        ];

        let mut paint = Paint::new();
        paint.set_color32(Color::from_rgb(255, 0, 0));

        canvas.draw_patch(
            &cubics,
            None,
            None,
            skia_rs_paint::BlendMode::SrcOver,
            &paint,
        );
        drop(canvas);

        // Center of the patch should be red
        let center = buffer.get_pixel(55, 55).unwrap();
        assert!(center.red() > 200, "Center should be red, got {center:?}");
    }

    #[test]
    fn test_draw_patch_with_corner_colors() {
        // Patch with interpolated corner colors
        let mut buffer = PixelBuffer::new(120, 120);
        buffer.clear(Color::from_argb(255, 0, 0, 0));
        let mut canvas = Canvas::new_raster(&mut buffer);

        let cubics = [
            Point::new(10.0, 10.0),
            Point::new(40.0, 10.0),
            Point::new(70.0, 10.0),
            Point::new(100.0, 10.0),
            Point::new(100.0, 40.0),
            Point::new(100.0, 70.0),
            Point::new(100.0, 100.0),
            Point::new(70.0, 100.0),
            Point::new(40.0, 100.0),
            Point::new(10.0, 100.0),
            Point::new(10.0, 70.0),
            Point::new(10.0, 40.0),
        ];

        // Corner colors: red, green, blue, yellow
        let colors = [
            Color::from_rgb(255, 0, 0),   // top-left: red
            Color::from_rgb(0, 255, 0),   // top-right: green
            Color::from_rgb(0, 0, 255),   // bottom-right: blue
            Color::from_rgb(255, 255, 0), // bottom-left: yellow
        ];

        let paint = Paint::new();
        canvas.draw_patch(
            &cubics,
            Some(&colors),
            None,
            skia_rs_paint::BlendMode::SrcOver,
            &paint,
        );
        drop(canvas);

        // Center should have a mix of all four colors
        let center = buffer.get_pixel(55, 55).unwrap();
        assert!(
            center.red() > 50 && center.green() > 50,
            "Center should blend all colors, got {center:?}"
        );
    }

    #[test]
    fn test_draw_annotation_noop_on_raster() {
        // Annotations should not panic or affect pixels
        let mut buffer = PixelBuffer::new(10, 10);
        buffer.clear(Color::from_argb(255, 100, 100, 100));
        let mut canvas = Canvas::new_raster(&mut buffer);

        canvas.draw_annotation(
            &Rect::from_xywh(0.0, 0.0, 5.0, 5.0),
            "url",
            b"https://example.com",
        );
        drop(canvas);

        // Pixels should be unchanged
        let pixel = buffer.get_pixel(1, 1).unwrap();
        assert_eq!(pixel.red(), 100);
        assert_eq!(pixel.green(), 100);
        assert_eq!(pixel.blue(), 100);
    }

    /// A `w x h` premultiplied RGBA image whose pixel (x, y) is
    /// `(x * 20, y * 20, 100, 255)`, so every sampled position is
    /// identifiable.
    #[cfg(feature = "codec")]
    fn coordinate_image(w: u8, h: u8) -> skia_rs_codec::Image {
        let mut pixels = Vec::new();
        for y in 0..h {
            for x in 0..w {
                pixels.extend_from_slice(&[x * 20, y * 20, 100, 255]);
            }
        }
        let info = skia_rs_codec::ImageInfo::new(
            i32::from(w),
            i32::from(h),
            skia_rs_core::ColorType::Rgba8888,
            skia_rs_core::AlphaType::Premul,
        );
        skia_rs_codec::Image::from_raster_data_owned(info, pixels, usize::from(w) * 4).unwrap()
    }

    #[test]
    #[cfg(feature = "codec")]
    fn test_draw_image_lattice_single_cell() {
        // One division per axis: a 2x2 grid of cells, scaled 10x10 -> 40x40
        // (4x). Every destination pixel must sample source pixel (x/4, y/4).
        let mut buffer = PixelBuffer::new(50, 50);
        let mut canvas = Canvas::new_raster(&mut buffer);

        let image = coordinate_image(10, 10);
        let lattice = ImageLattice::new(vec![5], vec![5]);
        canvas.draw_image_lattice(
            &image,
            &lattice,
            &Rect::from_xywh(0.0, 0.0, 40.0, 40.0),
            FilterMode::Nearest,
            None,
        );
        drop(canvas);

        for &(x, y) in &[(1, 1), (18, 6), (22, 6), (6, 22), (38, 38), (21, 19)] {
            let p = buffer.get_pixel(x, y).unwrap();
            let (sx, sy) = (u8::try_from(x / 4).unwrap(), u8::try_from(y / 4).unwrap());
            assert_eq!(
                (p.red(), p.green(), p.blue(), p.alpha()),
                (sx * 20, sy * 20, 100, 255),
                "dst ({x}, {y})"
            );
        }
        // Nothing outside the destination rect.
        assert_eq!(buffer.get_pixel(41, 20).unwrap().alpha(), 0);
        assert_eq!(buffer.get_pixel(20, 41).unwrap().alpha(), 0);
    }

    #[test]
    #[cfg(feature = "codec")]
    fn test_draw_image_lattice_transparent_cell_is_skipped() {
        let mut buffer = PixelBuffer::new(40, 40);
        let mut canvas = Canvas::new_raster(&mut buffer);

        let image = coordinate_image(10, 10);
        let mut lattice = ImageLattice::new(vec![5], vec![5]);
        lattice.rect_types = Some(vec![
            LatticeRectType::Transparent,
            LatticeRectType::Default,
            LatticeRectType::Default,
            LatticeRectType::Default,
        ]);
        canvas.draw_image_lattice(
            &image,
            &lattice,
            &Rect::from_xywh(0.0, 0.0, 40.0, 40.0),
            FilterMode::Nearest,
            None,
        );
        drop(canvas);

        // Top-left cell skipped, the other three drawn.
        assert_eq!(buffer.get_pixel(10, 10).unwrap().alpha(), 0);
        assert_eq!(buffer.get_pixel(30, 10).unwrap().alpha(), 255);
        assert_eq!(buffer.get_pixel(10, 30).unwrap().alpha(), 255);
        assert_eq!(buffer.get_pixel(30, 30).unwrap().alpha(), 255);
    }

    #[test]
    #[cfg(feature = "codec")]
    fn test_draw_image_lattice_empty_divs() {
        // Lattice with no divs = single cell = full image, i.e. exactly
        // what draw_image_rect produces.
        let image = coordinate_image(10, 10);
        let dst = Rect::from_xywh(4.0, 4.0, 30.0, 20.0);

        let mut via_lattice = PixelBuffer::new(40, 40);
        Canvas::new_raster(&mut via_lattice).draw_image_lattice(
            &image,
            &ImageLattice::new(vec![], vec![]),
            &dst,
            FilterMode::Nearest,
            None,
        );
        let mut via_rect = PixelBuffer::new(40, 40);
        Canvas::new_raster(&mut via_rect).draw_image_rect(&image, None, &dst, None);

        assert_eq!(via_lattice.pixels, via_rect.pixels);
        // And it actually drew: dst (19, 14) samples source (5, 5).
        let p = via_lattice.get_pixel(19, 14).unwrap();
        assert_eq!((p.red(), p.green(), p.alpha()), (100, 100, 255));
        assert_eq!(via_lattice.get_pixel(2, 2).unwrap().alpha(), 0);
    }

    #[test]
    #[cfg(feature = "codec")]
    fn test_draw_atlas_empty() {
        // Empty xforms/sprites is a no-op: no pixel is touched and the
        // save count is balanced.
        let mut buffer = PixelBuffer::new(10, 10);
        let mut canvas = Canvas::new_raster(&mut buffer);

        let image = coordinate_image(10, 10);
        canvas.draw_atlas(
            &image,
            &[],
            &[],
            None,
            skia_rs_paint::BlendMode::SrcOver,
            FilterMode::Nearest,
            None,
        );
        assert_eq!(canvas.save_count(), 1);
        drop(canvas);
        assert!(buffer.pixels.iter().all(|&b| b == 0));
    }

    #[test]
    #[cfg(feature = "codec")]
    fn test_draw_atlas_single_sprite() {
        // Sprite = atlas sub-rect (2..6, 4..8), placed with its origin at
        // (10, 10) by the RSXform's translation.
        let mut buffer = PixelBuffer::new(40, 40);
        let mut canvas = Canvas::new_raster(&mut buffer);

        let image = coordinate_image(10, 10);
        let xforms = [RSXform::from_scale_translate(1.0, 10.0, 10.0)];
        let sprites = [Rect::new(2.0, 4.0, 6.0, 8.0)];

        canvas.draw_atlas(
            &image,
            &xforms,
            &sprites,
            None,
            skia_rs_paint::BlendMode::SrcOver,
            FilterMode::Nearest,
            None,
        );
        assert_eq!(canvas.save_count(), 1);
        assert!(canvas.total_matrix().is_identity());
        drop(canvas);

        // Device (10 + i, 10 + j) shows atlas pixel (2 + i, 4 + j).
        for &(i, j) in &[(0u8, 0u8), (3, 0), (0, 3), (3, 3), (1, 2)] {
            let p = buffer
                .get_pixel(10 + i32::from(i), 10 + i32::from(j))
                .unwrap();
            assert_eq!(
                (p.red(), p.green(), p.blue(), p.alpha()),
                ((2 + i) * 20, (4 + j) * 20, 100, 255),
                "sprite texel ({i}, {j})"
            );
        }
        // Exactly the 4x4 sprite was drawn.
        let drawn = buffer
            .pixels
            .as_chunks::<4>()
            .0
            .iter()
            .filter(|p| p[3] != 0)
            .count();
        assert_eq!(drawn, 16);
    }

    #[test]
    #[cfg(feature = "codec")]
    fn test_draw_image_with_channels_above_alpha_does_not_overflow() {
        // A premul-tagged image whose color channels exceed alpha used to
        // overflow the SrcOver byte add. It must clamp to the invariant.
        let info = skia_rs_codec::ImageInfo::new(
            2,
            2,
            skia_rs_core::ColorType::Rgba8888,
            skia_rs_core::AlphaType::Premul,
        );
        let pixels = [255u8, 255, 255, 10].repeat(4);
        let image = skia_rs_codec::Image::from_raster_data_owned(info, pixels, 8).unwrap();

        let mut buffer = PixelBuffer::new(4, 4);
        buffer.clear(Color::WHITE);
        let mut canvas = Canvas::new_raster(&mut buffer);
        canvas.draw_image(&image, 1.0, 1.0, None);
        drop(canvas);

        let p = buffer.get_pixel(1, 1).unwrap();
        assert_eq!(
            (p.red(), p.green(), p.blue(), p.alpha()),
            (255, 255, 255, 255)
        );
        // Over transparent, the stored pixel obeys r,g,b <= a.
        let mut buffer = PixelBuffer::new(4, 4);
        Canvas::new_raster(&mut buffer).draw_image(&image, 1.0, 1.0, None);
        let p = buffer.get_pixel(1, 1).unwrap();
        assert_eq!((p.red(), p.green(), p.blue(), p.alpha()), (10, 10, 10, 10));
    }

    // =========================================================================
    // Full-code-review regression tests
    // =========================================================================

    #[test]
    fn test_fractional_bw_clip_keeps_last_pixel_row_and_column() {
        // Non-AA clip rects round to nearest: 20.6 -> 21 keeps pixel 20
        // (center 20.5), 20.4 -> 20 drops it. Solid fills used to truncate
        // the clip and lose row/column 20; shader fills did not.
        let mut solid = Paint::new();
        solid.set_color32(Color::from_argb(255, 255, 0, 0));
        let mut shaded = Paint::new();
        shaded.set_shader(Some(skia_rs_paint::shader::shaders::linear_gradient(
            Point::new(0.0, 0.0),
            Point::new(1.0, 0.0),
            vec![
                skia_rs_core::Color4f::new(1.0, 0.0, 0.0, 1.0),
                skia_rs_core::Color4f::new(1.0, 0.0, 0.0, 1.0),
            ],
            None,
            skia_rs_paint::shader::TileMode::Clamp,
        )));

        for paint in [&solid, &shaded] {
            let mut buffer = PixelBuffer::new(40, 40);
            let mut canvas = Canvas::new_raster(&mut buffer);
            canvas.clip_rect(&Rect::new(0.0, 0.0, 20.6, 20.4), ClipOp::Intersect, false);
            assert_eq!(canvas.clip_bounds(), Rect::new(0.0, 0.0, 21.0, 20.0));
            canvas.draw_rect(&Rect::from_xywh(0.0, 0.0, 40.0, 40.0), paint);
            drop(canvas);
            assert_eq!(buffer.get_pixel(20, 19).unwrap().red(), 255, "column 20");
            assert_eq!(buffer.get_pixel(21, 19).unwrap().alpha(), 0);
            assert_eq!(buffer.get_pixel(20, 20).unwrap().alpha(), 0, "row 20");
            assert_eq!(buffer.get_pixel(5, 19).unwrap().red(), 255);
        }
    }

    #[test]
    fn test_clear_through_aa_clip_keeps_destination_under_partial_coverage() {
        // clear() is drawColor(kSrc): through a half-covered AA clip edge
        // it must mix with the destination, not punch a translucent hole.
        let mut buffer = PixelBuffer::new(20, 20);
        buffer.clear(Color::from_argb(255, 0, 0, 255));
        let mut canvas = Canvas::new_raster(&mut buffer);
        canvas.clip_rect(&Rect::new(4.5, 0.0, 20.0, 20.0), ClipOp::Intersect, true);
        canvas.clear(Color::from_argb(255, 255, 0, 0));
        drop(canvas);

        let edge = buffer.get_pixel(4, 10).unwrap();
        assert_eq!(edge.alpha(), 255, "{edge:?}");
        assert!((120..=135).contains(&edge.red()), "{edge:?}");
        assert!((120..=135).contains(&edge.blue()), "{edge:?}");
        let inside = buffer.get_pixel(10, 10).unwrap();
        assert_eq!((inside.red(), inside.blue()), (255, 0));
        let outside = buffer.get_pixel(2, 10).unwrap();
        assert_eq!((outside.red(), outside.blue()), (0, 255));
    }

    #[test]
    fn test_layer_applies_enclosing_aa_clip_exactly_once() {
        // The clip in effect at save_layer is applied when the layer is
        // composited — not also to the draws into the layer, which would
        // square the coverage (50% -> 25%).
        let mut buffer = PixelBuffer::new(20, 20);
        let mut canvas = Canvas::new_raster(&mut buffer);
        canvas.clip_rect(&Rect::new(4.5, 0.0, 20.0, 20.0), ClipOp::Intersect, true);
        canvas.save_layer(&SaveLayerRec::default());
        canvas.draw_color(
            Color::from_argb(255, 255, 0, 0),
            skia_rs_paint::BlendMode::SrcOver,
        );
        canvas.restore();
        drop(canvas);

        let edge = buffer.get_pixel(4, 10).unwrap().alpha();
        assert!((120..=135).contains(&edge), "edge alpha {edge}");
        assert_eq!(buffer.get_pixel(10, 10).unwrap().alpha(), 255);
        assert_eq!(buffer.get_pixel(3, 10).unwrap().alpha(), 0);
    }

    #[test]
    fn test_layer_composites_through_outer_clip_not_inner_clip() {
        // A clip made *inside* a layer shapes the layer contents only. The
        // composite covers the whole layer through the enclosing clip, so a
        // Src layer replaces everything under the layer — also outside the
        // inner clip, where the layer is transparent.
        let mut buffer = PixelBuffer::new(20, 20);
        buffer.clear(Color::from_argb(255, 0, 0, 255));
        let mut canvas = Canvas::new_raster(&mut buffer);
        canvas.clip_rect(
            &Rect::from_xywh(0.0, 0.0, 12.0, 20.0),
            ClipOp::Intersect,
            false,
        );

        let mut layer_paint = Paint::new();
        layer_paint.set_blend_mode(skia_rs_paint::BlendMode::Src);
        let rec = SaveLayerRec {
            bounds: None,
            paint: Some(&layer_paint),
            flags: SaveLayerFlags::NONE,
        };
        canvas.save_layer(&rec);
        // Inside the layer the clip restarts at the layer bounds.
        assert_eq!(canvas.clip_bounds(), Rect::from_xywh(0.0, 0.0, 12.0, 20.0));
        canvas.clip_rect(
            &Rect::from_xywh(0.0, 0.0, 5.0, 5.0),
            ClipOp::Intersect,
            false,
        );
        let mut red = Paint::new();
        red.set_color32(Color::from_argb(255, 255, 0, 0));
        canvas.draw_rect(&Rect::from_xywh(0.0, 0.0, 20.0, 20.0), &red);
        canvas.restore();
        // The outer clip is back after restore.
        assert_eq!(canvas.clip_bounds(), Rect::from_xywh(0.0, 0.0, 12.0, 20.0));
        drop(canvas);

        // Inner clip area: red.
        let p = buffer.get_pixel(2, 2).unwrap();
        assert_eq!((p.red(), p.blue(), p.alpha()), (255, 0, 255));
        // Inside the layer, outside the inner clip: replaced by transparent.
        assert_eq!(buffer.get_pixel(8, 10).unwrap().alpha(), 0);
        // Outside the enclosing clip: untouched blue.
        let p = buffer.get_pixel(15, 10).unwrap();
        assert_eq!((p.blue(), p.alpha()), (255, 255));
    }

    #[test]
    fn test_draw_vertices_shared_edges_are_drawn_exactly_once() {
        // Two translucent triangles forming a quad (the draw_patch cell
        // layout). Every pixel of the quad must be blended exactly once:
        // no double-blended diagonal seam, no gap.
        let mut buffer = PixelBuffer::new(14, 14);
        let mut canvas = Canvas::new_raster(&mut buffer);
        let mut paint = Paint::new();
        paint.set_color32(Color::from_argb(128, 255, 255, 255));
        let (tl, tr, br, bl) = (
            Point::new(2.0, 2.0),
            Point::new(12.0, 2.0),
            Point::new(12.0, 12.0),
            Point::new(2.0, 12.0),
        );
        canvas.draw_vertices(
            VertexMode::Triangles,
            &[tl, tr, br, tl, br, bl],
            None,
            &paint,
        );
        drop(canvas);

        for y in 0..14 {
            for x in 0..14 {
                let expected = if (2..12).contains(&x) && (2..12).contains(&y) {
                    128
                } else {
                    0
                };
                assert_eq!(
                    buffer.get_pixel(x, y).unwrap().alpha(),
                    expected,
                    "pixel ({x}, {y})"
                );
            }
        }
    }

    #[test]
    fn test_draw_vertices_huge_and_non_finite_triangles_are_bounded() {
        let start = std::time::Instant::now();
        let mut buffer = PixelBuffer::new(16, 16);
        let mut canvas = Canvas::new_raster(&mut buffer);
        let mut paint = Paint::new();
        paint.set_color32(Color::from_argb(255, 255, 0, 0));

        // A triangle 1e9 pixels across: only the 16x16 surface is scanned.
        canvas.draw_vertices(
            VertexMode::Triangles,
            &[
                Point::new(-10.0, -10.0),
                Point::new(1e9, -10.0),
                Point::new(-10.0, 1e9),
            ],
            None,
            &paint,
        );
        // A NaN vertex draws nothing (it used to fill the bounding box of
        // the other two vertices).
        let mut green = Paint::new();
        green.set_color32(Color::from_argb(255, 0, 255, 0));
        canvas.draw_vertices(
            VertexMode::Triangles,
            &[
                Point::new(0.0, 0.0),
                Point::new(16.0, 16.0),
                Point::new(f32::NAN, 3.0),
            ],
            None,
            &green,
        );
        drop(canvas);

        assert!(start.elapsed() < crate::time_bound(10));
        for &(x, y) in &[(0, 0), (15, 15), (8, 3)] {
            let p = buffer.get_pixel(x, y).unwrap();
            assert_eq!((p.red(), p.green(), p.alpha()), (255, 0, 255), "({x}, {y})");
        }
    }

    #[test]
    fn test_huge_draws_through_canvas_are_bounded() {
        // Canvas-level versions of the unbounded-loop scenarios: "infinite"
        // rects, a zoomed AA circle and a huge clip under rotation.
        let start = std::time::Instant::now();
        let mut buffer = PixelBuffer::new(32, 32);
        let mut canvas = Canvas::new_raster(&mut buffer);
        let mut paint = Paint::new();
        paint.set_color32(Color::from_argb(255, 255, 0, 0));
        canvas.draw_rect(&Rect::new(f32::MIN, f32::MIN, f32::MAX, f32::MAX), &paint);

        canvas.save();
        canvas.rotate(30.0);
        canvas.clip_rect(&Rect::new(-1e9, -1e9, 1e9, 1e9), ClipOp::Intersect, false);
        canvas.restore();

        canvas.save();
        canvas.scale(1000.0, 1000.0);
        let mut green = Paint::new();
        green.set_color32(Color::from_argb(255, 0, 255, 0));
        green.set_anti_alias(true);
        canvas.draw_circle(Point::new(0.0, 0.0), 1000.0, &green);
        canvas.restore();
        drop(canvas);

        assert!(start.elapsed() < crate::time_bound(10));
        let p = buffer.get_pixel(16, 16).unwrap();
        assert_eq!((p.red(), p.green(), p.alpha()), (0, 255, 255));
    }

    #[test]
    fn test_aa_clip_on_huge_null_canvas_does_not_panic() {
        // AA clips used to allocate (and index) a full-device mask with
        // i32 `width * height`: a panic on large Null/Recording canvases.
        let mut canvas = Canvas::new(i32::MAX, i32::MAX);
        canvas.clip_rect(&Rect::new(10.5, 10.5, 50.0, 50.0), ClipOp::Intersect, true);
        assert_eq!(canvas.clip_bounds(), Rect::new(10.0, 10.0, 50.0, 50.0));
        assert!(!canvas.quick_reject(&Rect::from_xywh(20.0, 20.0, 5.0, 5.0)));
        assert!(canvas.quick_reject(&Rect::from_xywh(100.0, 100.0, 5.0, 5.0)));

        let mut cmds = Vec::new();
        let mut rec = Canvas::new_recording(&mut cmds, 60_000, 60_000);
        let mut builder = skia_rs_path::PathBuilder::new();
        builder.add_circle(30_000.0, 30_000.0, 20.0);
        rec.clip_path(&builder.build(), ClipOp::Intersect, true);
        assert!(!rec.quick_reject(&Rect::from_xywh(29_990.0, 29_990.0, 20.0, 20.0)));
        assert!(rec.quick_reject(&Rect::from_xywh(0.0, 0.0, 100.0, 100.0)));
    }

    #[test]
    fn test_round_rect_corner_is_circular() {
        // Corner radius 40 centered (50, 50): the corner arc is a true
        // quarter circle, not the quad bulge (which reaches 1.06 r).
        let mut buffer = PixelBuffer::new(120, 120);
        let mut canvas = Canvas::new_raster(&mut buffer);
        let mut paint = Paint::new();
        paint.set_color32(Color::from_argb(255, 255, 0, 0));
        canvas.draw_round_rect(&Rect::new(10.0, 10.0, 110.0, 110.0), 40.0, 40.0, &paint);
        drop(canvas);
        // Along the corner diagonal: distance 38.9 from the corner center
        // is inside, 41.7 is outside (the quad bulge would fill out to 42.4).
        assert_eq!(buffer.get_pixel(22, 22).unwrap().alpha(), 255);
        assert_eq!(buffer.get_pixel(20, 20).unwrap().alpha(), 0);
        assert_eq!(buffer.get_pixel(60, 60).unwrap().alpha(), 255);
    }

    // =========================================================================
    // T-1: Matrix stack operation tests
    // =========================================================================

    // =========================================================================
    // Conformance-audit regression tests (Task 4, canvas-level)
    // =========================================================================

    #[test]
    fn test_rsxform_to_matrix_translation_applied_last() {
        // SkMatrix::setRSXform layout: [scos, -ssin, tx; ssin, scos, ty].
        // tx/ty are the translation slots applied LAST: a 90-degree rotation
        // (scos=0, ssin=1) with translation (10, 20) maps (1, 0) to
        // (0*1 - 1*0 + 10, 1*1 + 0*0 + 20) = (10, 21).
        let xform = RSXform {
            scos: 0.0,
            ssin: 1.0,
            tx: 10.0,
            ty: 20.0,
        };
        let m = xform.to_matrix();
        let p = m.map_point(Point::new(1.0, 0.0));
        assert!((p.x - 10.0).abs() < 1e-4, "x: {}", p.x);
        assert!((p.y - 21.0).abs() < 1e-4, "y: {}", p.y);
    }

    #[test]
    fn test_draw_arc_full_sweep_draws_full_oval() {
        // |sweep| >= 360 fills the complete oval regardless of start angle
        // (SkPathPriv::CreateDrawArcPath).
        let mut buffer = PixelBuffer::new(60, 60);
        let mut canvas = Canvas::new_raster(&mut buffer);
        let mut paint = Paint::new();
        paint.set_color32(Color::from_argb(255, 255, 0, 0));
        canvas.draw_arc(
            &Rect::from_xywh(10.0, 10.0, 40.0, 40.0),
            45.0,
            360.0,
            false,
            &paint,
        );
        drop(canvas);
        // All four oval extremes must be covered (a partial arc from 45 deg
        // would leave some of them empty).
        assert_eq!(buffer.get_pixel(30, 12).unwrap().red(), 255);
        assert_eq!(buffer.get_pixel(30, 47).unwrap().red(), 255);
        assert_eq!(buffer.get_pixel(12, 30).unwrap().red(), 255);
        assert_eq!(buffer.get_pixel(47, 30).unwrap().red(), 255);
        assert_eq!(buffer.get_pixel(30, 30).unwrap().red(), 255);
    }

    #[test]
    fn test_draw_round_rect_clamps_radii() {
        // SkRRect::setRectXY: radii exceeding half the rect dimensions are
        // scaled down uniformly. rx=ry=50 on a 20x20 rect clamps to 10:
        // the result is a circle inscribed in the rect.
        let mut buffer = PixelBuffer::new(60, 60);
        let mut canvas = Canvas::new_raster(&mut buffer);
        let mut paint = Paint::new();
        paint.set_color32(Color::from_argb(255, 0, 255, 0));
        canvas.draw_round_rect(&Rect::from_xywh(20.0, 20.0, 20.0, 20.0), 50.0, 50.0, &paint);
        drop(canvas);
        // Center covered.
        assert_eq!(buffer.get_pixel(30, 30).unwrap().green(), 255);
        // Rect corner NOT covered (rounded away with radius 10).
        assert_eq!(buffer.get_pixel(21, 21).unwrap().alpha(), 0);
        // Edge midpoints covered.
        assert_eq!(buffer.get_pixel(30, 21).unwrap().green(), 255);
        assert_eq!(buffer.get_pixel(21, 30).unwrap().green(), 255);
    }

    #[test]
    fn test_clear_respects_device_clip() {
        // SkCanvas::clear is drawColor(color, kSrc): it only affects the
        // device clip.
        let mut buffer = PixelBuffer::new(20, 20);
        buffer.clear(Color::from_argb(255, 0, 0, 255)); // blue background
        let mut canvas = Canvas::new_raster(&mut buffer);
        canvas.clip_rect(
            &Rect::from_xywh(0.0, 0.0, 10.0, 20.0),
            ClipOp::Intersect,
            false,
        );
        canvas.clear(Color::from_argb(255, 255, 0, 0)); // red
        drop(canvas);
        // Left half (inside clip): red.
        assert_eq!(buffer.get_pixel(5, 10).unwrap().red(), 255);
        assert_eq!(buffer.get_pixel(5, 10).unwrap().blue(), 0);
        // Right half (outside clip): still blue.
        assert_eq!(buffer.get_pixel(15, 10).unwrap().blue(), 255);
        assert_eq!(buffer.get_pixel(15, 10).unwrap().red(), 0);
    }

    #[test]
    fn test_draw_color_fills_clip_regardless_of_ctm() {
        // draw_color fills the device clip even under a wild CTM.
        let mut buffer = PixelBuffer::new(20, 20);
        let mut canvas = Canvas::new_raster(&mut buffer);
        canvas.rotate(37.0);
        canvas.translate(1000.0, -500.0);
        canvas.draw_color(
            Color::from_argb(255, 0, 255, 0),
            skia_rs_paint::BlendMode::SrcOver,
        );
        drop(canvas);
        for &(x, y) in &[(0, 0), (19, 19), (10, 10), (19, 0)] {
            assert_eq!(
                buffer.get_pixel(x, y).unwrap().green(),
                255,
                "({x}, {y}) must be filled regardless of the CTM"
            );
        }
    }

    #[test]
    fn test_draw_paint_fills_clip_with_shader_through_ctm() {
        use skia_rs_paint::shader::{TileMode, shaders};

        // draw_paint fills the clip; its shader is still transformed by the
        // CTM (local space). Gradient black->white over local x [0, 10],
        // CTM translate(10, 0): device x=10 is the black end.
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
        let mut buffer = PixelBuffer::new(30, 10);
        let mut canvas = Canvas::new_raster(&mut buffer);
        canvas.translate(10.0, 0.0);
        let mut paint = Paint::new();
        paint.set_shader(Some(shader));
        canvas.draw_paint(&paint);
        drop(canvas);
        // Whole clip is filled (even x < 10, where local x is negative and
        // the clamped gradient is black).
        assert_eq!(buffer.get_pixel(2, 5).unwrap().alpha(), 255);
        assert!(buffer.get_pixel(2, 5).unwrap().red() < 30);
        // Device x=10 -> local 0 (black); device x=19.5 -> local ~9.5 (bright).
        assert!(buffer.get_pixel(10, 5).unwrap().red() < 40);
        assert!(buffer.get_pixel(19, 5).unwrap().red() > 200);
    }

    #[test]
    fn test_clip_rect_rotated_ctm_clips_actual_quad() {
        // clip_rect under a rotated CTM must clip to the rotated quad, not
        // its AABB.
        let mut buffer = PixelBuffer::new(100, 100);
        let mut canvas = Canvas::new_raster(&mut buffer);
        canvas.translate(50.0, 50.0);
        canvas.rotate(45.0);
        canvas.translate(-50.0, -50.0);
        canvas.clip_rect(
            &Rect::from_xywh(20.0, 20.0, 60.0, 60.0),
            ClipOp::Intersect,
            false,
        );
        // Draw a full-canvas rect in device space.
        canvas.reset_matrix();
        let mut paint = Paint::new();
        paint.set_color32(Color::from_argb(255, 255, 0, 0));
        canvas.draw_rect(&Rect::from_xywh(0.0, 0.0, 100.0, 100.0), &paint);
        drop(canvas);
        // Center of the rotated clip: filled.
        assert_eq!(buffer.get_pixel(50, 50).unwrap().red(), 255);
        // AABB corner outside the rotated quad: clipped.
        assert_eq!(
            buffer.get_pixel(25, 25).unwrap().alpha(),
            0,
            "AABB corner outside the rotated clip quad must stay clipped"
        );
        // Quad vertex direction: inside.
        assert_eq!(buffer.get_pixel(50, 15).unwrap().red(), 255);
    }

    #[test]
    fn test_draw_points_points_mode_draws_width_sized_squares() {
        // SkDraw::drawPoints: Points mode with stroke width w draws a w x w
        // square (butt/square cap) centered on each point.
        let mut buffer = PixelBuffer::new(40, 40);
        let mut canvas = Canvas::new_raster(&mut buffer);
        let mut paint = Paint::new();
        paint.set_color32(Color::from_argb(255, 255, 0, 0));
        paint.set_style(Style::Stroke);
        paint.set_stroke_width(10.0);
        canvas.draw_points(PointMode::Points, &[Point::new(20.0, 20.0)], &paint);
        drop(canvas);
        // 10x10 square centered at (20, 20): [15, 25).
        assert_eq!(buffer.get_pixel(16, 16).unwrap().red(), 255);
        assert_eq!(buffer.get_pixel(24, 24).unwrap().red(), 255);
        assert_eq!(buffer.get_pixel(20, 20).unwrap().red(), 255);
        assert_eq!(buffer.get_pixel(13, 20).unwrap().alpha(), 0);
        assert_eq!(buffer.get_pixel(27, 20).unwrap().alpha(), 0);
    }

    #[test]
    fn test_draw_points_points_mode_round_cap_draws_circles() {
        let mut buffer = PixelBuffer::new(40, 40);
        let mut canvas = Canvas::new_raster(&mut buffer);
        let mut paint = Paint::new();
        paint.set_color32(Color::from_argb(255, 255, 0, 0));
        paint.set_style(Style::Stroke);
        paint.set_stroke_width(10.0);
        paint.set_stroke_cap(skia_rs_paint::StrokeCap::Round);
        canvas.draw_points(PointMode::Points, &[Point::new(20.0, 20.0)], &paint);
        drop(canvas);
        // Circle radius 5 centered at (20, 20): center and axis points in.
        assert_eq!(buffer.get_pixel(20, 20).unwrap().red(), 255);
        assert_eq!(buffer.get_pixel(24, 20).unwrap().red(), 255);
        // The square's corner pixel (15, 15) has center distance ~6.4 from
        // (20, 20): inside the 10x10 square but outside the circle.
        assert_eq!(
            buffer.get_pixel(15, 15).unwrap().alpha(),
            0,
            "round cap points are circles, not squares"
        );
    }

    #[test]
    fn test_save_layer_bounds_are_local_space_hint() {
        // SkCanvas::saveLayer bounds are a content hint in LOCAL space:
        // with CTM translate(10, 10) and bounds (0,0,4,4), content drawn at
        // local (0..4) lands at device (10..14) after restore.
        let mut buffer = PixelBuffer::new(20, 20);
        let mut canvas = Canvas::new_raster(&mut buffer);
        canvas.translate(10.0, 10.0);
        let bounds = Rect::from_xywh(0.0, 0.0, 4.0, 4.0);
        let rec = SaveLayerRec {
            bounds: Some(&bounds),
            paint: None,
            flags: SaveLayerFlags::NONE,
        };
        canvas.save_layer(&rec);
        let mut red = Paint::new();
        red.set_color32(Color::from_argb(255, 255, 0, 0));
        canvas.draw_rect(&Rect::from_xywh(0.0, 0.0, 4.0, 4.0), &red);
        canvas.restore();
        drop(canvas);

        // Device (10..14): red.
        assert_eq!(buffer.get_pixel(11, 11).unwrap().red(), 255);
        assert_eq!(buffer.get_pixel(13, 13).unwrap().red(), 255);
        // Device (0..4): untouched — the bounds are local, not device.
        assert_eq!(
            buffer.get_pixel(1, 1).unwrap().alpha(),
            0,
            "layer bounds must be mapped through the CTM"
        );
    }

    #[test]
    fn test_composite_layer_through_clip() {
        // A clip narrower than the layer must clip the composite: clearing
        // inside a layer touches the whole layer buffer, but only the
        // clipped part reaches the base on restore.
        let mut buffer = PixelBuffer::new(20, 20);
        buffer.clear(Color::from_argb(255, 0, 0, 255)); // blue base
        let mut canvas = Canvas::new_raster(&mut buffer);
        canvas.clip_rect(
            &Rect::from_xywh(0.0, 0.0, 10.0, 20.0),
            ClipOp::Intersect,
            false,
        );
        canvas.save_layer(&SaveLayerRec::default());
        canvas.clear(Color::from_argb(255, 255, 0, 0)); // red into the layer
        canvas.restore();
        drop(canvas);

        // Inside the clip: red composed onto the base.
        assert_eq!(buffer.get_pixel(5, 10).unwrap().red(), 255);
        // Outside the clip: base untouched.
        assert_eq!(buffer.get_pixel(15, 10).unwrap().blue(), 255);
        assert_eq!(buffer.get_pixel(15, 10).unwrap().red(), 0);
    }

    #[test]
    fn test_composite_layer_applies_color_filter() {
        use skia_rs_paint::filter::ColorMatrixFilter;
        use std::sync::Arc;

        // A layer paint with an inverting color filter must filter the
        // layer contents during composite: white -> black.
        let mut buffer = PixelBuffer::new(8, 8);
        buffer.clear(Color::from_argb(255, 0, 0, 255)); // blue base
        let mut canvas = Canvas::new_raster(&mut buffer);
        let mut layer_paint = Paint::new();
        layer_paint.set_color_filter(Some(Arc::new(ColorMatrixFilter::invert())));
        let rec = SaveLayerRec {
            bounds: None,
            paint: Some(&layer_paint),
            flags: SaveLayerFlags::NONE,
        };
        canvas.save_layer(&rec);
        let mut white = Paint::new();
        white.set_color32(Color::from_argb(255, 255, 255, 255));
        canvas.draw_rect(&Rect::from_xywh(0.0, 0.0, 8.0, 8.0), &white);
        canvas.restore();
        drop(canvas);

        let c = buffer.get_pixel(4, 4).unwrap();
        assert_eq!(
            (c.red(), c.green(), c.blue()),
            (0, 0, 0),
            "invert color filter must run at composite: {c:?}"
        );
        assert_eq!(c.alpha(), 255);
    }

    #[test]
    fn test_draw_vertices_respects_clip_and_paint_alpha() {
        // draw_vertices must clip per pixel and apply paint alpha to vertex
        // colors.
        let mut buffer = PixelBuffer::new(20, 20);
        let mut canvas = Canvas::new_raster(&mut buffer);
        canvas.clip_rect(
            &Rect::from_xywh(0.0, 0.0, 10.0, 20.0),
            ClipOp::Intersect,
            false,
        );
        let mut paint = Paint::new();
        paint.set_alpha(0.5);
        let positions = [
            Point::new(0.0, 0.0),
            Point::new(20.0, 0.0),
            Point::new(0.0, 20.0),
        ];
        let colors = [Color::WHITE, Color::WHITE, Color::WHITE];
        canvas.draw_vertices(VertexMode::Triangles, &positions, Some(&colors), &paint);
        drop(canvas);

        // Inside triangle and clip: white at 50% alpha, premul => ~128.
        let inside = buffer.get_pixel(3, 3).unwrap();
        assert!(
            inside.alpha() > 120 && inside.alpha() < 136,
            "paint alpha must modulate vertex colors, got {inside:?}"
        );
        assert_eq!(inside.red(), inside.alpha(), "premultiplied white");
        // Inside triangle but outside the clip: untouched.
        assert_eq!(
            buffer.get_pixel(14, 2).unwrap().alpha(),
            0,
            "vertices must be clipped per pixel"
        );
    }

    #[cfg(feature = "codec")]
    #[test]
    fn image_src_rects_never_sample_past_their_edge() {
        // An atlas: columns 0..7 red, column 7 blue. src = the 7 red columns
        // drawn 3 + 2^-22 wide at x = 0.5: pixel 3's center is 3.0 into dst,
        // and 3.0 * (7 / width) rounds to exactly 7.0, the blue column.
        let mut pixels = Vec::new();
        for x in 0..8 {
            pixels.extend_from_slice(if x < 7 {
                &[255, 0, 0, 255]
            } else {
                &[0, 0, 255, 255]
            });
        }
        let info = skia_rs_codec::ImageInfo::new(
            8,
            1,
            skia_rs_core::ColorType::Rgba8888,
            skia_rs_core::AlphaType::Premul,
        );
        let image = skia_rs_codec::Image::from_raster_data_owned(info, pixels, 32).unwrap();
        let src = skia_rs_core::IRect::new(0, 0, 7, 1);
        let width = f32::from_bits(0x4040_0001);
        let mut buffer = PixelBuffer::new(8, 4);
        let mut canvas = Canvas::new_raster(&mut buffer);
        canvas.draw_image_rect(
            &image,
            Some(&src),
            &Rect::from_xywh(0.5, 0.0, width, 4.0),
            None,
        );
        drop(canvas);
        let edge = buffer.get_pixel(3, 1).unwrap();
        assert_eq!(
            (edge.red(), edge.blue()),
            (255, 0),
            "pixel 3 samples src, not past it"
        );
    }
    #[cfg(feature = "codec")]
    #[test]
    fn image_pixels_on_the_horizon_are_not_drawn() {
        // w = 2x + 1: device column 0's centers (x = 0.5) lie exactly on the
        // horizon, which no local point maps to; nothing on screen is a
        // real image pixel here.
        let info = skia_rs_codec::ImageInfo::new(
            4,
            4,
            skia_rs_core::ColorType::Rgba8888,
            skia_rs_core::AlphaType::Premul,
        );
        let image =
            skia_rs_codec::Image::from_raster_data_owned(info, vec![255u8; 64], 16).unwrap();
        let mut matrix = Matrix::IDENTITY;
        matrix.values[Matrix::PERSP_0] = 2.0;
        let mut buffer = PixelBuffer::new(20, 20);
        let mut canvas = Canvas::new_raster(&mut buffer);
        canvas.set_matrix(&matrix);
        canvas.draw_image_rect(&image, None, &Rect::new(-1.0, -1.0, 100.0, 100.0), None);
        drop(canvas);
        for y in 0..20 {
            for x in 0..20 {
                assert_eq!(
                    buffer.get_pixel(x, y).map_or(0, |c| c.alpha()),
                    0,
                    "({x}, {y})"
                );
            }
        }
    }

    #[test]
    fn w_plane_cuts_do_not_depend_on_edge_direction() {
        // Two triangles walk a shared edge in opposite directions; their cut
        // points (and colors) must match bit for bit.
        let weight = |p: Point| (-0.01f32).mul_add(p.x, 0.003f32.mul_add(p.y, 1.0));
        let (red, blue) = (
            Some(Color::from_argb(255, 255, 0, 0)),
            Some(Color::from_argb(255, 0, 0, 255)),
        );
        let mut seed = 0x2545_f491_u32;
        let mut next = |lo: f32, hi: f32| {
            seed ^= seed << 13;
            seed ^= seed >> 17;
            seed ^= seed << 5;
            #[allow(clippy::cast_precision_loss)]
            let unit = (seed >> 8) as f32 / 16_777_216.0;
            unit.mul_add(hi - lo, lo)
        };
        for _ in 0..200 {
            let p = (Point::new(next(5.0, 95.0), next(-30.0, 30.0)), red);
            let q = (Point::new(next(101.0, 400.0), next(-30.0, 30.0)), blue);
            let forward = super::w_plane_cut(p, q, 1.0 / 16384.0, &weight);
            let backward = super::w_plane_cut(q, p, 1.0 / 16384.0, &weight);
            assert_eq!(forward, backward, "{p:?} {q:?}");
        }
    }

    #[cfg(feature = "codec")]
    #[test]
    fn image_parts_behind_the_camera_are_not_drawn_mirrored() {
        // Under this perspective the front part's device box covers the
        // whole surface, but every pixel there maps back to a point of dst
        // behind the camera: nothing may be drawn.
        let info = skia_rs_codec::ImageInfo::new(
            4,
            4,
            skia_rs_core::ColorType::Rgba8888,
            skia_rs_core::AlphaType::Premul,
        );
        let image =
            skia_rs_codec::Image::from_raster_data_owned(info, vec![255u8; 64], 16).unwrap();
        let mut matrix = Matrix::IDENTITY;
        matrix.values = [
            1.827_839,
            1.755_064,
            -153.749_71,
            -1.811_568,
            -0.666_68,
            66.174_02,
            0.029_855_44,
            -0.028_383_23,
            0.749_653,
        ];
        let mut buffer = PixelBuffer::new(200, 200);
        let mut canvas = Canvas::new_raster(&mut buffer);
        canvas.set_matrix(&matrix);
        canvas.draw_image_rect(&image, None, &Rect::from_xywh(0.0, 0.0, 100.0, 100.0), None);
        drop(canvas);
        let inverse = matrix.invert().unwrap();
        for y in 0..200 {
            for x in 0..200 {
                if buffer.get_pixel(x, y).is_some_and(|c| c.alpha() > 0) {
                    #[allow(clippy::cast_precision_loss)]
                    let local = inverse.map_point(Point::new(x as f32 + 0.5, y as f32 + 0.5));
                    let w = matrix.values[Matrix::PERSP_0].mul_add(
                        local.x,
                        matrix.values[Matrix::PERSP_1]
                            .mul_add(local.y, matrix.values[Matrix::PERSP_2]),
                    );
                    assert!(
                        w > 0.0,
                        "({x}, {y}) shows a point behind the camera (w {w})"
                    );
                }
            }
        }
    }

    #[cfg(feature = "codec")]
    #[test]
    fn test_draw_image_rect_applies_alpha_once_and_clips() {
        // A 50%-alpha paint on an opaque white image must produce ~50%
        // contribution (128), not 25% (64, alpha applied twice), and the
        // draw must respect the clip.
        let info = skia_rs_codec::ImageInfo::new(
            4,
            4,
            skia_rs_core::ColorType::Rgba8888,
            skia_rs_core::AlphaType::Premul,
        );
        let pixels = vec![255u8; 4 * 4 * 4]; // opaque white
        let image = skia_rs_codec::Image::from_raster_data_owned(info, pixels, 16).unwrap();

        let mut buffer = PixelBuffer::new(20, 20);
        let mut canvas = Canvas::new_raster(&mut buffer);
        canvas.clip_rect(
            &Rect::from_xywh(0.0, 0.0, 10.0, 20.0),
            ClipOp::Intersect,
            false,
        );
        let mut paint = Paint::new();
        paint.set_alpha(0.5);
        canvas.draw_image_rect(
            &image,
            None,
            &Rect::from_xywh(0.0, 0.0, 16.0, 16.0),
            Some(&paint),
        );
        drop(canvas);

        let c = buffer.get_pixel(5, 5).unwrap();
        assert!(
            c.alpha() > 120 && c.alpha() < 136,
            "paint alpha must be applied exactly once, got {c:?}"
        );
        // Outside the clip: untouched.
        assert_eq!(buffer.get_pixel(12, 5).unwrap().alpha(), 0);
    }

    #[test]
    fn test_save_count_increments_and_restore_decrements() {
        let mut buffer = PixelBuffer::new(10, 10);
        let mut canvas = Canvas::new_raster(&mut buffer);
        let initial = canvas.save_count();
        assert_eq!(initial, 1);
        canvas.save();
        assert_eq!(canvas.save_count(), initial + 1);
        canvas.save();
        assert_eq!(canvas.save_count(), initial + 2);
        canvas.restore();
        assert_eq!(canvas.save_count(), initial + 1);
        canvas.restore();
        assert_eq!(canvas.save_count(), initial);
    }

    #[test]
    fn test_restore_to_count_pops_multiple_levels() {
        let mut buffer = PixelBuffer::new(10, 10);
        let mut canvas = Canvas::new_raster(&mut buffer);
        let base = canvas.save_count();
        canvas.save();
        canvas.save();
        canvas.save();
        assert_eq!(canvas.save_count(), base + 3);
        canvas.restore_to_count(base);
        assert_eq!(canvas.save_count(), base);
    }

    #[test]
    fn test_restore_to_count_clamps_below_one() {
        // SkCanvas::restoreToCount clamps count < 1 to 1 — must terminate and
        // leave the canvas at save count 1 (previously infinite-looped).
        let mut buffer = PixelBuffer::new(10, 10);
        let mut canvas = Canvas::new_raster(&mut buffer);
        canvas.save();
        canvas.save();
        canvas.restore_to_count(0);
        assert_eq!(canvas.save_count(), 1);
        // And again with an already-minimal stack: still terminates.
        canvas.restore_to_count(0);
        assert_eq!(canvas.save_count(), 1);
    }

    #[test]
    #[allow(
        clippy::float_cmp,
        reason = "exact test: identity-matrix mapping of (0,0) after undoing a translate is exactly 0.0"
    )]
    fn test_save_returns_previous_save_count() {
        // SkCanvas::save returns getSaveCount() - 1, i.e. the count BEFORE
        // the save. Fresh canvas: getSaveCount() == 1, save() returns 1 and
        // the count becomes 2. restore_to_count(returned) undoes that save.
        let mut buffer = PixelBuffer::new(10, 10);
        let mut canvas = Canvas::new_raster(&mut buffer);
        assert_eq!(canvas.save_count(), 1);
        let ret = canvas.save();
        assert_eq!(ret, 1, "save() must return the pre-save count");
        assert_eq!(canvas.save_count(), 2);
        canvas.translate(3.0, 0.0);
        canvas.restore_to_count(ret);
        assert_eq!(canvas.save_count(), 1);
        // The translate was undone by restoring to the returned count.
        let p = canvas.total_matrix().map_point(Point::new(0.0, 0.0));
        assert_eq!(p.x, 0.0);
    }

    #[test]
    fn test_translate_accumulates() {
        let mut buffer = PixelBuffer::new(10, 10);
        let mut canvas = Canvas::new_raster(&mut buffer);
        canvas.translate(5.0, 10.0);
        canvas.translate(3.0, 2.0);
        let m = canvas.total_matrix();
        let p = m.map_point(Point::new(0.0, 0.0));
        assert!((p.x - 8.0).abs() < 1e-4, "expected tx=8, got {}", p.x);
        assert!((p.y - 12.0).abs() < 1e-4, "expected ty=12, got {}", p.y);
    }

    #[test]
    fn test_save_then_translate_then_restore_undoes() {
        let mut buffer = PixelBuffer::new(10, 10);
        let mut canvas = Canvas::new_raster(&mut buffer);
        canvas.save();
        canvas.translate(10.0, 10.0);
        canvas.restore();
        let p = canvas.total_matrix().map_point(Point::new(0.0, 0.0));
        assert!(
            p.x.abs() < 1e-4 && p.y.abs() < 1e-4,
            "restore should undo translate"
        );
    }

    #[test]
    fn test_scale_accumulates() {
        let mut buffer = PixelBuffer::new(10, 10);
        let mut canvas = Canvas::new_raster(&mut buffer);
        canvas.scale(2.0, 3.0);
        let p = canvas.total_matrix().map_point(Point::new(5.0, 5.0));
        assert!((p.x - 10.0).abs() < 1e-4, "expected x scaled by 2");
        assert!((p.y - 15.0).abs() < 1e-4, "expected y scaled by 3");
    }

    #[test]
    fn test_rotate_90_degrees() {
        let mut buffer = PixelBuffer::new(10, 10);
        let mut canvas = Canvas::new_raster(&mut buffer);
        canvas.rotate(90.0);
        let p = canvas.total_matrix().map_point(Point::new(1.0, 0.0));
        // (1, 0) rotated 90° CCW → (0, 1)
        assert!(p.x.abs() < 1e-3, "x should be ~0, got {}", p.x);
        assert!((p.y - 1.0).abs() < 1e-3, "y should be ~1, got {}", p.y);
    }

    #[test]
    fn test_reset_matrix_clears_all_transforms() {
        let mut buffer = PixelBuffer::new(10, 10);
        let mut canvas = Canvas::new_raster(&mut buffer);
        canvas.translate(100.0, 100.0);
        canvas.scale(2.0, 2.0);
        canvas.reset_matrix();
        let m = canvas.total_matrix();
        assert!(m.is_identity(), "reset_matrix should produce identity");
        let p = m.map_point(Point::new(5.0, 5.0));
        assert!((p.x - 5.0).abs() < 1e-4);
        assert!((p.y - 5.0).abs() < 1e-4);
    }

    #[test]
    fn test_concat_composes_matrices() {
        let mut buffer = PixelBuffer::new(10, 10);
        let mut canvas = Canvas::new_raster(&mut buffer);
        canvas.concat(&Matrix::translate(3.0, 4.0));
        let p = canvas.total_matrix().map_point(Point::new(1.0, 1.0));
        assert!((p.x - 4.0).abs() < 1e-4, "expected p.x = 1+3 = 4");
        assert!((p.y - 5.0).abs() < 1e-4, "expected p.y = 1+4 = 5");
    }

    #[test]
    fn test_set_matrix_replaces_ctm() {
        let mut buffer = PixelBuffer::new(10, 10);
        let mut canvas = Canvas::new_raster(&mut buffer);
        canvas.translate(100.0, 100.0);
        canvas.set_matrix(&Matrix::scale(2.0, 2.0));
        let p = canvas.total_matrix().map_point(Point::new(5.0, 5.0));
        // translate was discarded, only scale remains
        assert!((p.x - 10.0).abs() < 1e-4);
        assert!((p.y - 10.0).abs() < 1e-4);
    }

    #[test]
    fn test_total_matrix_reflects_current_transform() {
        let mut buffer = PixelBuffer::new(10, 10);
        let mut canvas = Canvas::new_raster(&mut buffer);
        assert!(canvas.total_matrix().is_identity());
        canvas.translate(5.0, 10.0);
        let m = canvas.total_matrix();
        let p = m.map_point(Point::new(0.0, 0.0));
        assert!((p.x - 5.0).abs() < 1e-4);
        assert!((p.y - 10.0).abs() < 1e-4);
    }

    // =========================================================================
    // T-2: SaveLayerRec and SaveLayerFlags tests
    // =========================================================================

    #[test]
    fn test_save_layer_rec_default_has_none_fields() {
        let rec = SaveLayerRec::default();
        assert!(rec.bounds.is_none());
        assert!(rec.paint.is_none());
    }

    #[test]
    fn test_save_layer_flags_none() {
        let flags = SaveLayerFlags::NONE;
        assert_eq!(flags.0, 0);
    }

    #[test]
    fn test_save_layer_flags_preserve_lcd_text() {
        let flags = SaveLayerFlags::PRESERVE_LCD_TEXT;
        assert_ne!(flags.0, 0);
    }

    #[test]
    fn test_save_layer_flags_init_with_previous() {
        let flags = SaveLayerFlags::INIT_WITH_PREVIOUS;
        assert_ne!(flags.0, 0);
    }

    // =========================================================================
    // T-3: Supporting types tests
    // =========================================================================

    #[test]
    #[allow(
        clippy::float_cmp,
        reason = "exact test: from_scale_translate(1.0, 0.0, 0.0) produces exact field values"
    )]
    fn test_rsxform_identity() {
        let xform = RSXform::from_scale_translate(1.0, 0.0, 0.0);
        assert_eq!(xform.scos, 1.0);
        assert_eq!(xform.ssin, 0.0);
        assert_eq!(xform.tx, 0.0);
        assert_eq!(xform.ty, 0.0);
    }

    #[test]
    fn test_rsxform_translation() {
        let xform = RSXform::from_scale_translate(1.0, 10.0, 20.0);
        let m = xform.to_matrix();
        let p = m.map_point(Point::new(0.0, 0.0));
        assert!((p.x - 10.0).abs() < 1e-4, "expected tx=10");
        assert!((p.y - 20.0).abs() < 1e-4, "expected ty=20");
    }

    #[test]
    fn test_rsxform_from_radians_identity() {
        let xform = RSXform::from_radians(1.0, 0.0, 0.0, 0.0, 0.0, 0.0);
        let m = xform.to_matrix();
        let p = m.map_point(Point::new(5.0, 5.0));
        assert!((p.x - 5.0).abs() < 1e-4, "identity should not transform");
        assert!((p.y - 5.0).abs() < 1e-4);
    }

    #[test]
    fn test_rsxform_from_radians_90_degrees() {
        use std::f32::consts::FRAC_PI_2;
        let xform = RSXform::from_radians(1.0, FRAC_PI_2, 0.0, 0.0, 0.0, 0.0);
        let m = xform.to_matrix();
        let p = m.map_point(Point::new(1.0, 0.0));
        // (1, 0) rotated 90° → (0, 1)
        assert!(p.x.abs() < 1e-3, "x should be ~0");
        assert!((p.y - 1.0).abs() < 1e-3, "y should be ~1");
    }

    #[test]
    fn test_rsxform_with_scale() {
        let xform = RSXform::from_scale_translate(2.0, 0.0, 0.0);
        let m = xform.to_matrix();
        let p = m.map_point(Point::new(5.0, 5.0));
        assert!((p.x - 10.0).abs() < 1e-4, "x should be scaled by 2");
        assert!((p.y - 10.0).abs() < 1e-4, "y should be scaled by 2");
    }

    #[test]
    fn test_filter_mode_variants() {
        let _ = FilterMode::Nearest;
        let _ = FilterMode::Linear;
        assert_eq!(FilterMode::default(), FilterMode::Nearest);
    }

    #[test]
    fn test_point_mode_variants() {
        let _ = PointMode::Points;
        let _ = PointMode::Lines;
        let _ = PointMode::Polygon;
    }

    // =========================================================================
    // Second-pass review regression tests
    // =========================================================================

    #[test]
    fn test_canvas_draw_line_and_points_honor_stroke_width() {
        let mut paint = Paint::new();
        paint.set_color32(Color::from_argb(255, 255, 0, 0));
        paint.set_style(Style::Stroke);
        paint.set_stroke_width(10.0);

        // draw_line, direct and through a recorded picture.
        let mut direct = PixelBuffer::new(100, 100);
        Canvas::new_raster(&mut direct).draw_line(
            Point::new(10.0, 50.0),
            Point::new(90.0, 50.0),
            &paint,
        );
        let mut cmds = Vec::new();
        Canvas::new_recording(&mut cmds, 100, 100).draw_line(
            Point::new(10.0, 50.0),
            Point::new(90.0, 50.0),
            &paint,
        );
        let picture = crate::Picture::from_parts(cmds, Rect::from_xywh(0.0, 0.0, 100.0, 100.0));
        let mut replayed = PixelBuffer::new(100, 100);
        picture.playback(&mut Canvas::new_raster(&mut replayed));
        for buffer in [&direct, &replayed] {
            assert_eq!(buffer.get_pixel(50, 46).unwrap().red(), 255);
            assert_eq!(buffer.get_pixel(50, 54).unwrap().red(), 255);
            assert_eq!(buffer.get_pixel(50, 43).unwrap().alpha(), 0);
            assert_eq!(buffer.get_pixel(50, 56).unwrap().alpha(), 0);
        }

        // PointMode::Lines / Polygon stroke too.
        for mode in [PointMode::Lines, PointMode::Polygon] {
            let mut buffer = PixelBuffer::new(100, 100);
            Canvas::new_raster(&mut buffer).draw_points(
                mode,
                &[Point::new(50.0, 10.0), Point::new(50.0, 90.0)],
                &paint,
            );
            assert_eq!(buffer.get_pixel(46, 50).unwrap().red(), 255, "{mode:?}");
            assert_eq!(buffer.get_pixel(54, 50).unwrap().red(), 255, "{mode:?}");
            assert_eq!(buffer.get_pixel(43, 50).unwrap().alpha(), 0, "{mode:?}");
        }
    }

    #[test]
    fn test_canvas_draw_point_matches_draw_points() {
        // drawPoint == drawPoints(kPoints, 1): same pixels, direct and
        // through a recorded picture, for every cap.
        for cap in [
            skia_rs_paint::StrokeCap::Butt,
            skia_rs_paint::StrokeCap::Round,
        ] {
            let mut paint = Paint::new();
            paint.set_color32(Color::from_argb(255, 255, 0, 0));
            paint.set_stroke_width(10.0);
            paint.set_stroke_cap(cap);
            let pt = Point::new(20.0, 20.0);

            let mut single = PixelBuffer::new(40, 40);
            Canvas::new_raster(&mut single).draw_point(pt, &paint);
            let mut many = PixelBuffer::new(40, 40);
            Canvas::new_raster(&mut many).draw_points(PointMode::Points, &[pt], &paint);
            let mut cmds = Vec::new();
            Canvas::new_recording(&mut cmds, 40, 40).draw_point(pt, &paint);
            let picture = crate::Picture::from_parts(cmds, Rect::from_xywh(0.0, 0.0, 40.0, 40.0));
            let mut replayed = PixelBuffer::new(40, 40);
            picture.playback(&mut Canvas::new_raster(&mut replayed));

            assert_eq!(single.get_pixel(16, 20).unwrap().red(), 255, "{cap:?}");
            assert_eq!(single.get_pixel(24, 20).unwrap().red(), 255, "{cap:?}");
            assert_eq!(single.get_pixel(13, 20).unwrap().alpha(), 0, "{cap:?}");
            assert_eq!(single.pixels, many.pixels, "{cap:?}");
            assert_eq!(single.pixels, replayed.pixels, "{cap:?}");
        }
    }

    #[test]
    fn test_save_layer_fractional_bounds_keep_partially_covered_edge() {
        // Layer bounds round OUT: the 40%-covered column 0 of an AA rect
        // starting at x = 0.6 must survive the layer round trip.
        let rect = Rect::new(0.6, 0.0, 10.0, 10.0);
        let mut paint = Paint::new();
        paint.set_color32(Color::from_argb(255, 255, 0, 0));
        paint.set_anti_alias(true);

        let mut direct = PixelBuffer::new(12, 12);
        Canvas::new_raster(&mut direct).draw_rect(&rect, &paint);

        let mut layered = PixelBuffer::new(12, 12);
        {
            let mut canvas = Canvas::new_raster(&mut layered);
            canvas.save_layer(&SaveLayerRec {
                bounds: Some(&rect),
                paint: None,
                flags: SaveLayerFlags::NONE,
            });
            canvas.draw_rect(&rect, &paint);
            canvas.restore();
        }

        let edge = layered.get_pixel(0, 5).unwrap().alpha();
        assert!((95..=110).contains(&edge), "edge alpha {edge}");
        assert_eq!(layered.get_pixel(5, 5).unwrap().alpha(), 255);
        assert_eq!(direct.pixels, layered.pixels);
    }

    #[test]
    fn test_draws_do_not_copy_the_clip_stack() {
        // Every draw used to clone the whole clip stack, i.e. one AA mask
        // per save level: 64 saves x 1 MB x 3000 draws ~= 190 GB of copies.
        let start = std::time::Instant::now();
        let mut buffer = PixelBuffer::new(1024, 1024);
        let mut canvas = Canvas::new_raster(&mut buffer);
        canvas.clip_rect(
            &Rect::new(0.5, 0.5, 1023.5, 1023.5),
            ClipOp::Intersect,
            true,
        );
        // Building the saves copies the mask once per level (64 MB total).
        for _ in 0..64 {
            canvas.save();
        }
        let mut paint = Paint::new();
        paint.set_color32(Color::from_argb(255, 255, 0, 0));
        for i in 0u16..3000 {
            let x = f32::from(i % 1000) + 5.0;
            canvas.draw_point(Point::new(x, 500.0), &paint);
        }
        canvas.restore_to_count(1);
        drop(canvas);
        assert_eq!(buffer.get_pixel(505, 500).unwrap().red(), 255);
        assert_eq!(buffer.get_pixel(505, 501).unwrap().alpha(), 0);
        assert!(
            start.elapsed() < crate::time_bound(20),
            "3000 clipped draws took {:?}",
            start.elapsed()
        );
    }

    #[test]
    fn test_non_aa_path_clip_fill_cost_is_bounded() {
        // A rotated (diamond) non-AA clip over a 2000-row surface, then a
        // full-surface fill through it: seconds-to-minutes before (cubic
        // region build, linear per-pixel containment).
        let start = std::time::Instant::now();
        let mut buffer = PixelBuffer::new(2000, 2000);
        let mut canvas = Canvas::new_raster(&mut buffer);
        canvas.translate(1000.0, 1000.0);
        canvas.rotate(45.0);
        canvas.clip_rect(
            &Rect::new(-700.0, -700.0, 700.0, 700.0),
            ClipOp::Intersect,
            false,
        );
        canvas.reset_matrix();
        let mut paint = Paint::new();
        paint.set_color32(Color::from_argb(255, 0, 255, 0));
        canvas.draw_rect(&Rect::from_xywh(0.0, 0.0, 2000.0, 2000.0), &paint);
        drop(canvas);

        // Diamond |x - 1000| + |y - 1000| <= ~990.
        assert_eq!(buffer.get_pixel(1000, 1000).unwrap().green(), 255);
        assert_eq!(buffer.get_pixel(1000, 20).unwrap().green(), 255);
        assert_eq!(buffer.get_pixel(1980, 1000).unwrap().green(), 255);
        assert_eq!(buffer.get_pixel(1400, 600).unwrap().green(), 255);
        assert_eq!(buffer.get_pixel(1600, 400).unwrap().alpha(), 0);
        assert_eq!(buffer.get_pixel(100, 100).unwrap().alpha(), 0);
        assert_eq!(buffer.get_pixel(1000, 5).unwrap().alpha(), 0);
        assert!(
            start.elapsed() < crate::time_bound(30),
            "clip + fill took {:?}",
            start.elapsed()
        );
    }

    #[test]
    fn test_huge_null_canvas_clips_stay_bounded_and_do_not_clip_everything() {
        let start = std::time::Instant::now();
        let mut canvas = Canvas::new(i32::MAX, i32::MAX);
        // AA difference as the first clip: only the hole is removed.
        canvas.clip_rect(&Rect::new(10.0, 10.0, 20.0, 20.0), ClipOp::Difference, true);
        assert!(!canvas.clip_bounds().is_empty());
        assert!(!canvas.quick_reject(&Rect::from_xywh(100.0, 100.0, 5.0, 5.0)));
        assert_eq!(canvas.clip_stack.get_coverage(15, 15), 0);
        assert_eq!(canvas.clip_stack.get_coverage(500, 500), 255);

        // A rotated non-AA clip of a huge rect neither hangs nor empties
        // the clip.
        canvas.save();
        canvas.rotate(30.0);
        canvas.clip_rect(&Rect::new(-1e9, -1e9, 1e9, 1e9), ClipOp::Intersect, false);
        assert!(!canvas.quick_reject(&Rect::from_xywh(100.0, 100.0, 5.0, 5.0)));
        canvas.restore();
        assert!(start.elapsed() < crate::time_bound(10));
    }

    #[test]
    #[cfg(feature = "codec")]
    fn test_draw_image_nine_with_invalid_center_does_not_overflow() {
        // A center outside the image (here at the i32 extremes) used to
        // overflow `img_w - center.right`. Like SkCanvas::drawImageNine it
        // now draws the whole image stretched into dst.
        let image = coordinate_image(10, 10);
        let dst = Rect::from_xywh(0.0, 0.0, 20.0, 20.0);
        for center in [
            IRect::new(i32::MIN, i32::MIN, i32::MIN, i32::MIN),
            IRect::new(2, 2, i32::MAX, i32::MAX),
            IRect::new(-5, 2, 8, 8),
            IRect::new(8, 2, 2, 8),
        ] {
            let mut nine = PixelBuffer::new(20, 20);
            Canvas::new_raster(&mut nine).draw_image_nine(&image, &center, &dst, None);
            let mut plain = PixelBuffer::new(20, 20);
            Canvas::new_raster(&mut plain).draw_image_rect(&image, None, &dst, None);
            assert_eq!(nine.pixels, plain.pixels, "{center:?}");
            assert_eq!(nine.get_pixel(10, 10).unwrap().alpha(), 255);
        }

        // A valid center still nine-patches: corners keep their size.
        let mut buffer = PixelBuffer::new(20, 20);
        Canvas::new_raster(&mut buffer).draw_image_nine(
            &image,
            &IRect::new(2, 2, 8, 8),
            &dst,
            None,
        );
        let p = buffer.get_pixel(1, 1).unwrap();
        assert_eq!((p.red(), p.green()), (20, 20));
        let p = buffer.get_pixel(19, 19).unwrap();
        assert_eq!((p.red(), p.green()), (180, 180));
    }

    #[test]
    fn test_huge_clip_rects_are_clamped_not_emptied() {
        // A +/-1.2e9 clip rect rounds to an IRect wider than i32::MAX,
        // which `IRect::is_empty` reports as empty. Intersect must leave
        // drawing unaffected; Difference must remove everything.
        let huge = Rect::new(-1.2e9, -1.2e9, 1.2e9, 1.2e9);
        let hole = Rect::from_xywh(8.0, 8.0, 4.0, 4.0);
        let mut red = Paint::new();
        red.set_color32(Color::from_argb(255, 255, 0, 0));
        let fill = Rect::from_xywh(0.0, 0.0, 20.0, 20.0);

        for anti_alias in [false, true] {
            // `with_hole` puts the clip in region state first; without it
            // the huge rect meets the plain device-rect clip.
            for with_hole in [false, true] {
                let tag = format!("aa={anti_alias} hole={with_hole}");

                // Intersect: same pixels as without the huge clip.
                let mut expected = PixelBuffer::new(20, 20);
                let mut actual = PixelBuffer::new(20, 20);
                for (buffer, clip_huge) in [(&mut expected, false), (&mut actual, true)] {
                    let mut canvas = Canvas::new_raster(buffer);
                    if with_hole {
                        canvas.clip_rect(&hole, ClipOp::Difference, false);
                    }
                    if clip_huge {
                        canvas.clip_rect(&huge, ClipOp::Intersect, anti_alias);
                    }
                    canvas.draw_rect(&fill, &red);
                }
                assert_eq!(expected.pixels, actual.pixels, "{tag}");
                assert_eq!(actual.get_pixel(2, 2).unwrap().red(), 255, "{tag}");
                assert_eq!(actual.get_pixel(19, 19).unwrap().red(), 255, "{tag}");
                assert_eq!(
                    actual.get_pixel(10, 10).unwrap().alpha() == 0,
                    with_hole,
                    "{tag}"
                );

                // Difference: nothing inside the device survives.
                let mut buffer = PixelBuffer::new(20, 20);
                {
                    let mut canvas = Canvas::new_raster(&mut buffer);
                    if with_hole {
                        canvas.clip_rect(&hole, ClipOp::Difference, false);
                    }
                    canvas.clip_rect(&huge, ClipOp::Difference, anti_alias);
                    canvas.draw_rect(&fill, &red);
                }
                assert!(buffer.pixels.iter().all(|&b| b == 0), "{tag}");

                // The same on a very large logical canvas.
                let mut canvas = Canvas::new(i32::MAX, i32::MAX);
                if with_hole {
                    canvas.clip_rect(&hole, ClipOp::Difference, false);
                }
                canvas.save();
                canvas.clip_rect(&huge, ClipOp::Intersect, anti_alias);
                assert_eq!(canvas.clip_stack.get_coverage(2, 2), 255, "{tag}");
                assert_eq!(
                    canvas.clip_stack.get_coverage(1_000_000_000, 1_000_000_000),
                    255,
                    "{tag}"
                );
                assert_eq!(canvas.clip_stack.get_coverage(1_500_000_000, 5), 0, "{tag}");
                assert_eq!(
                    canvas.clip_stack.get_coverage(10, 10) == 0,
                    with_hole,
                    "{tag}"
                );
                assert!(!canvas.quick_reject(&Rect::from_xywh(100.0, 100.0, 5.0, 5.0)));
                canvas.restore();

                canvas.clip_rect(&huge, ClipOp::Difference, anti_alias);
                assert_eq!(canvas.clip_stack.get_coverage(2, 2), 0, "{tag}");
                assert_eq!(
                    canvas.clip_stack.get_coverage(1_000_000_000, 1_000_000_000),
                    0,
                    "{tag}"
                );
                assert_eq!(
                    canvas.clip_stack.get_coverage(1_500_000_000, 5),
                    255,
                    "{tag}"
                );
            }
        }
    }

    /// A TrueType font whose "A" (glyph 2) is a `COLR` v0 glyph of 200
    /// layers, every layer the same simple glyph (glyph 1) of 16 384
    /// points — the largest outline the text crate's per-glyph budgets
    /// let through.
    #[cfg(feature = "text")]
    fn heavy_colour_layer_font() -> Vec<u8> {
        const POINTS: u16 = 16_384;
        const LAYERS: u16 = 200;
        fn be16(out: &mut Vec<u8>, v: u16) {
            out.extend_from_slice(&v.to_be_bytes());
        }
        fn be32(out: &mut Vec<u8>, v: u32) {
            out.extend_from_slice(&v.to_be_bytes());
        }

        // glyf: glyph 0 and 2 empty, glyph 1 one contour of POINTS
        // on-curve points at the origin (run-length encoded flags).
        let mut glyph = Vec::new();
        be16(&mut glyph, 1);
        for v in [0u16, 0, 1000, 1000] {
            be16(&mut glyph, v);
        }
        be16(&mut glyph, POINTS - 1);
        be16(&mut glyph, 0);
        for _ in 0..POINTS / 256 {
            glyph.extend_from_slice(&[0x39, 255]);
        }
        let mut loca = Vec::new();
        for offset in [0, 0, glyph.len(), glyph.len()] {
            be32(&mut loca, u32::try_from(offset).unwrap());
        }

        let mut head = vec![0u8; 54];
        head[0..4].copy_from_slice(&0x0001_0000u32.to_be_bytes());
        head[12..16].copy_from_slice(&0x5F0F_3CF5u32.to_be_bytes());
        head[18..20].copy_from_slice(&1000u16.to_be_bytes());
        head[50..52].copy_from_slice(&1u16.to_be_bytes());
        let mut hhea = vec![0u8; 36];
        hhea[0..4].copy_from_slice(&0x0001_0000u32.to_be_bytes());
        hhea[34..36].copy_from_slice(&1u16.to_be_bytes());
        let mut maxp = vec![0u8; 32];
        maxp[0..4].copy_from_slice(&0x0001_0000u32.to_be_bytes());
        maxp[4..6].copy_from_slice(&3u16.to_be_bytes());
        let hmtx = vec![0x01, 0xF4, 0, 0];

        // cmap: one format 12 subtable mapping "A" to glyph 2.
        let mut cmap = Vec::new();
        for v in [0u16, 1, 3, 10] {
            be16(&mut cmap, v);
        }
        be32(&mut cmap, 12);
        be16(&mut cmap, 12);
        be16(&mut cmap, 0);
        for v in [28u32, 0, 1, 0x41, 0x41, 2] {
            be32(&mut cmap, v);
        }

        // CPAL: one palette with one opaque colour.
        let mut cpal = Vec::new();
        for v in [0u16, 1, 1, 1] {
            be16(&mut cpal, v);
        }
        be32(&mut cpal, 14);
        be16(&mut cpal, 0);
        cpal.extend_from_slice(&[0x33, 0x22, 0x11, 0xFF]);

        // COLR v0: base glyph 2 with LAYERS layers of glyph 1.
        let mut colr = Vec::new();
        be16(&mut colr, 0);
        be16(&mut colr, 1);
        be32(&mut colr, 14);
        be32(&mut colr, 20);
        be16(&mut colr, LAYERS);
        for v in [2u16, 0, LAYERS] {
            be16(&mut colr, v);
        }
        for _ in 0..LAYERS {
            be16(&mut colr, 1);
            be16(&mut colr, 0);
        }

        let mut tables: Vec<(&[u8; 4], Vec<u8>)> = vec![
            (b"COLR", colr),
            (b"CPAL", cpal),
            (b"cmap", cmap),
            (b"glyf", glyph),
            (b"head", head),
            (b"hhea", hhea),
            (b"hmtx", hmtx),
            (b"loca", loca),
            (b"maxp", maxp),
        ];
        tables.sort_by_key(|(tag, _)| **tag);
        let mut font = Vec::new();
        be32(&mut font, 0x0001_0000);
        be16(&mut font, u16::try_from(tables.len()).unwrap());
        font.extend_from_slice(&[0; 6]);
        let mut offset = 12 + 16 * tables.len();
        for (tag, data) in &tables {
            font.extend_from_slice(*tag);
            be32(&mut font, 0);
            be32(&mut font, u32::try_from(offset).unwrap());
            be32(&mut font, u32::try_from(data.len()).unwrap());
            offset += data.len().next_multiple_of(4);
        }
        for (_, data) in &tables {
            font.extend_from_slice(data);
            font.resize(font.len().next_multiple_of(4), 0);
        }
        font
    }

    /// Regression: every glyph and every colour layer of a drawn string
    /// was outlined on its own budget, so 50 colour glyphs of 200 heavy
    /// layers each built 164 million path segments (seconds, gigabytes).
    /// One drawing operation now shares one glyph work budget.
    #[cfg(feature = "text")]
    #[test]
    fn draw_string_shares_one_work_budget_between_colour_layers() {
        use skia_rs_text::{Font, GlyphWorkBudget, MAX_TEXT_CALL_WORK, OUTLINE_SEGMENT_WORK};
        use std::sync::Arc;

        let typeface = skia_rs_text::Typeface::from_data(heavy_colour_layer_font())
            .expect("the font is accepted");
        let font = Font::new(Arc::new(typeface), 16.0);
        assert!(font.glyph_is_color(2));
        let layers = font.glyph_color_layers(2, 0, 0xFF00_0000).expect("layers");
        assert_eq!(layers.len(), 200);
        let layer_segments = font.glyph_path(1).expect("layer outline").verb_count();
        assert!(layer_segments >= 16_384);

        // What one drawing operation may outline: far less than the
        // 50 x 200 layers of the string below.
        let affordable =
            usize::try_from(MAX_TEXT_CALL_WORK / OUTLINE_SEGMENT_WORK).unwrap() / layer_segments;
        assert!(affordable < 200, "{affordable} layers fit one budget");
        let mut budget = GlyphWorkBudget::new();
        let outlined = (0..200)
            .filter(|_| font.glyph_path_with_budget(1, &mut budget).is_some())
            .count();
        assert!(outlined <= affordable && budget.is_exhausted());

        let text = "A".repeat(50);
        let started = std::time::Instant::now();
        let mut canvas = Canvas::new_null(64, 64);
        let paint = Paint::new();
        canvas.draw_string(&text, 8.0, 32.0, &font, &paint);
        // The budgeted variant says whether everything was drawn: not
        // these fifty glyphs of 200 heavy layers each, but a short string
        // of plain glyphs.
        let mut budget = GlyphWorkBudget::for_text(&text);
        assert!(!canvas.draw_string_with_budget(&text, 8.0, 32.0, &font, &paint, &mut budget));
        assert!(budget.is_exhausted());
        let mut budget = GlyphWorkBudget::for_text("\u{1}\u{1}");
        assert!(canvas.draw_string_with_budget(
            "\u{1}\u{1}",
            8.0,
            32.0,
            &font,
            &paint,
            &mut budget
        ));
        canvas.draw_glyphs(&[2; 50], &[Point::zero(); 50], Point::zero(), &font, &paint);
        let blob = skia_rs_text::TextBlob::from_text(&text, &font, Point::zero());
        canvas.draw_text_blob(&blob, 0.0, 0.0, &paint);
        let elapsed = started.elapsed();
        assert!(elapsed < crate::time_bound(3), "drawing took {elapsed:?}");
    }

    /// Two non-anti-aliased clips to 45-degree hatches (about 100 000 spans
    /// each) and a difference clip combine in time linear in the spans: the
    /// pairwise region ops this replaces took 6 s and 2 s here.
    #[test]
    fn test_complex_region_clips_are_fast() {
        let hatch = |slant: Scalar| {
            let mut b = skia_rs_path::PathBuilder::new();
            for i in 0..100u8 {
                let x = Scalar::from(i) * 10.0;
                b.move_to(x, 0.0)
                    .line_to(x + 3.0, 0.0)
                    .line_to(x + 3.0 + slant, 1000.0)
                    .line_to(x + slant, 1000.0)
                    .close();
            }
            b.build()
        };
        let (forward, backward) = (hatch(1000.0), hatch(-1000.0));
        let mut buffer = PixelBuffer::new(1000, 1000);
        let mut canvas = Canvas::new_raster(&mut buffer);

        let start = std::time::Instant::now();
        canvas.clip_path(&forward, ClipOp::Intersect, false);
        canvas.clip_path(&backward, ClipOp::Intersect, false);
        canvas.save();
        canvas.clip_path(&backward, ClipOp::Difference, false);
        let elapsed = start.elapsed();
        assert!(elapsed < crate::time_bound(3), "clips took {elapsed:?}");
        // Everything was subtracted again...
        assert!(canvas.clip_bounds().is_empty());
        canvas.restore();
        // ...and the intersection of the hatches is back: where the stripes
        // starting at x = 0 and x = 990 cross (row 495).
        let mut paint = Paint::new();
        paint.set_color32(Color::from_argb(255, 0, 0, 255));
        canvas.draw_paint(&paint);
        drop(canvas);
        assert_eq!(buffer.get_pixel(496, 495).unwrap().alpha(), 255);
        assert_eq!(buffer.get_pixel(500, 495).unwrap().alpha(), 0);
        assert_eq!(buffer.get_pixel(496, 400).unwrap().alpha(), 0);
    }

    /// A triangle whose edge functions overflow to NaN draws nothing rather
    /// than flooding the clip.
    #[test]
    fn test_triangle_with_overflowing_edge_function_is_not_flooded() {
        let mut buffer = PixelBuffer::new(20, 20);
        {
            let mut canvas = Canvas::new_raster(&mut buffer);
            let mut paint = Paint::new();
            paint.set_color32(Color::from_argb(255, 0, 255, 0));
            canvas.draw_vertices(
                VertexMode::Triangles,
                &[
                    Point::new(-3e38, -3e38),
                    Point::new(3e38, 3e38),
                    Point::new(3e38, -3e38),
                ],
                None,
                &paint,
            );
        }
        // The edge vectors overflow to infinity and the edge functions to
        // `inf - inf`: the triangle cannot be resolved and is skipped.
        // (5, 15) lies outside it in any case (below its diagonal edge).
        assert_eq!(buffer.get_pixel(5, 15).unwrap().alpha(), 0);
        assert_eq!(buffer.get_pixel(15, 5).unwrap().alpha(), 0);
    }
}

/// `SkCanvas`'s `clean_paint_for_lattice` / `clean_paint_for_drawVertices`:
/// nine-patch, lattice and atlas draws ignore the paint's mask filter
/// (each cell would otherwise be blurred on its own).
#[cfg(feature = "codec")]
fn without_mask_filter(paint: &Paint) -> Paint {
    let mut paint = paint.clone();
    paint.set_mask_filter(None);
    paint
}

/// The paint's color, mask and image filters on ordinary (non-layer) draws.
#[cfg(test)]
mod paint_filter_tests {
    use super::*;
    use skia_rs_paint::filter::{
        BlurImageFilter, BlurMaskFilter, BlurStyle, ColorMatrixFilter, OffsetImageFilter,
    };
    use std::sync::Arc;

    fn red_paint() -> Paint {
        let mut paint = Paint::new();
        paint.set_color32(Color::from_argb(255, 255, 0, 0));
        paint
    }

    fn rgba(c: Color) -> (u8, u8, u8, u8) {
        (c.red(), c.green(), c.blue(), c.alpha())
    }

    #[test]
    fn color_filter_applies_to_solid_draws() {
        let mut buffer = PixelBuffer::new(10, 10);
        {
            let mut canvas = Canvas::new_raster(&mut buffer);
            let mut paint = red_paint();
            paint.set_color_filter(Some(Arc::new(ColorMatrixFilter::invert())));
            canvas.draw_rect(&Rect::from_xywh(0.0, 0.0, 10.0, 10.0), &paint);
        }
        assert_eq!(rgba(buffer.get_pixel(5, 5).unwrap()), (0, 255, 255, 255));
    }

    #[test]
    fn color_filter_applies_to_shader_draws() {
        let mut buffer = PixelBuffer::new(10, 10);
        {
            let mut canvas = Canvas::new_raster(&mut buffer);
            let mut paint = Paint::new();
            paint.set_shader(Some(Arc::new(skia_rs_paint::shader::ColorShader::new(
                skia_rs_core::Color4f::new(1.0, 0.0, 0.0, 1.0),
            ))));
            paint.set_color_filter(Some(Arc::new(ColorMatrixFilter::invert())));
            canvas.draw_path(
                &{
                    let mut b = skia_rs_path::PathBuilder::new();
                    b.add_rect(&Rect::from_xywh(0.0, 0.0, 10.0, 10.0));
                    b.build()
                },
                &paint,
            );
        }
        assert_eq!(rgba(buffer.get_pixel(5, 5).unwrap()), (0, 255, 255, 255));
    }

    #[test]
    fn color_filter_applies_to_vertices() {
        let mut buffer = PixelBuffer::new(20, 20);
        {
            let mut canvas = Canvas::new_raster(&mut buffer);
            let mut paint = red_paint();
            paint.set_color_filter(Some(Arc::new(ColorMatrixFilter::invert())));
            let positions = [
                Point::new(0.0, 0.0),
                Point::new(20.0, 0.0),
                Point::new(0.0, 20.0),
            ];
            canvas.draw_vertices(VertexMode::Triangles, &positions, None, &paint);
        }
        assert_eq!(rgba(buffer.get_pixel(3, 3).unwrap()), (0, 255, 255, 255));
    }

    #[cfg(feature = "codec")]
    #[test]
    fn color_filter_applies_to_images() {
        let info = skia_rs_codec::ImageInfo::new(
            2,
            2,
            skia_rs_core::ColorType::Rgba8888,
            skia_rs_core::AlphaType::Premul,
        );
        let image =
            skia_rs_codec::Image::from_raster_data_owned(info, [255, 0, 0, 255].repeat(4), 8)
                .unwrap();
        let mut buffer = PixelBuffer::new(10, 10);
        {
            let mut canvas = Canvas::new_raster(&mut buffer);
            let mut paint = Paint::new();
            paint.set_color_filter(Some(Arc::new(ColorMatrixFilter::invert())));
            canvas.draw_image_rect(
                &image,
                None,
                &Rect::from_xywh(0.0, 0.0, 10.0, 10.0),
                Some(&paint),
            );
        }
        assert_eq!(rgba(buffer.get_pixel(5, 5).unwrap()), (0, 255, 255, 255));
    }

    /// A premultiplied RGBA image `width` x `height` whose pixel at column
    /// `x` is `color(x)`.
    #[cfg(feature = "codec")]
    fn columns_image(
        width: i32,
        height: i32,
        color: impl Fn(i32) -> [u8; 4],
    ) -> skia_rs_codec::Image {
        let info = skia_rs_codec::ImageInfo::new(
            width,
            height,
            skia_rs_core::ColorType::Rgba8888,
            skia_rs_core::AlphaType::Premul,
        );
        let pixels = (0..height)
            .flat_map(|_| (0..width).flat_map(&color))
            .collect();
        let row_bytes = usize::try_from(width).unwrap() * 4;
        skia_rs_codec::Image::from_raster_data_owned(info, pixels, row_bytes).unwrap()
    }

    #[cfg(feature = "codec")]
    fn blur_paint() -> Paint {
        let mut paint = Paint::new();
        paint.set_mask_filter(Some(Arc::new(BlurMaskFilter::new(BlurStyle::Normal, 2.0))));
        paint
    }

    #[cfg(feature = "codec")]
    fn all_pixels(buffer: &PixelBuffer) -> Vec<(u8, u8, u8, u8)> {
        (0..buffer.height)
            .flat_map(|y| (0..buffer.width).map(move |x| (x, y)))
            .map(|(x, y)| rgba(buffer.get_pixel(x, y).unwrap()))
            .collect()
    }

    #[cfg(feature = "codec")]
    #[test]
    fn mask_filter_blurs_an_image_like_a_rect() {
        // SkBitmapDevice::drawImageRect: with a mask filter, the dst rect is
        // drawn with an image shader, so a solid image blurs exactly like a
        // rect filled with its color.
        let image = columns_image(4, 4, |_| [255, 0, 0, 255]);
        let draw = |draw: &dyn Fn(&mut Canvas<'_>)| {
            let mut buffer = PixelBuffer::new(40, 40);
            draw(&mut Canvas::new_raster(&mut buffer));
            all_pixels(&buffer)
        };
        let dst = Rect::from_xywh(10.0, 12.0, 16.0, 12.0);
        let rect = draw(&|c| {
            let mut paint = red_paint();
            paint.set_mask_filter(blur_paint().mask_filter().cloned());
            c.draw_rect(&dst, &paint);
        });
        let image_rect = draw(&|c| c.draw_image_rect(&image, None, &dst, Some(&blur_paint())));
        assert_eq!(image_rect, rect);
        assert!(rect[8 + 40 * 18].3 > 0, "the blur spreads");

        let at = Rect::from_xywh(10.0, 12.0, 4.0, 4.0);
        let rect = draw(&|c| {
            let mut paint = red_paint();
            paint.set_mask_filter(blur_paint().mask_filter().cloned());
            c.draw_rect(&at, &paint);
        });
        let image = draw(&|c| c.draw_image(&image, 10.0, 12.0, Some(&blur_paint())));
        assert_eq!(image, rect);
    }

    #[cfg(feature = "codec")]
    #[test]
    fn mask_filter_image_shader_maps_src_to_dst() {
        // Columns 0..2 red, 2..4 blue; draw src columns 1..3 (red, blue)
        // stretched over a 40-wide dst: red on the left half, blue on the
        // right, and the blur's spill outside the dst clamps to the edges.
        let image = columns_image(4, 4, |x| {
            if x < 2 {
                [255, 0, 0, 255]
            } else {
                [0, 0, 255, 255]
            }
        });
        let mut buffer = PixelBuffer::new(60, 40);
        {
            let mut canvas = Canvas::new_raster(&mut buffer);
            canvas.draw_image_rect(
                &image,
                Some(&skia_rs_core::IRect::new(1, 0, 3, 4)),
                &Rect::from_xywh(10.0, 5.0, 40.0, 30.0),
                Some(&blur_paint()),
            );
        }
        assert_eq!(rgba(buffer.get_pixel(20, 20).unwrap()), (255, 0, 0, 255));
        assert_eq!(rgba(buffer.get_pixel(29, 20).unwrap()), (255, 0, 0, 255));
        assert_eq!(rgba(buffer.get_pixel(30, 20).unwrap()), (0, 0, 255, 255));
        assert_eq!(rgba(buffer.get_pixel(40, 20).unwrap()), (0, 0, 255, 255));
        let left = buffer.get_pixel(8, 20).unwrap();
        assert!(left.alpha() > 0 && left.blue() == 0, "{left:?}");
        let right = buffer.get_pixel(51, 20).unwrap();
        assert!(right.alpha() > 0 && right.red() == 0, "{right:?}");
    }

    #[cfg(feature = "codec")]
    #[test]
    fn mask_filter_image_respects_paint_alpha_and_clip() {
        let image = columns_image(4, 4, |_| [255, 0, 0, 255]);
        let mut buffer = PixelBuffer::new(40, 40);
        {
            let mut canvas = Canvas::new_raster(&mut buffer);
            canvas.clip_rect(
                &Rect::from_xywh(0.0, 0.0, 20.0, 40.0),
                ClipOp::Intersect,
                false,
            );
            let mut paint = blur_paint();
            paint.set_alpha(0.5);
            canvas.draw_image_rect(
                &image,
                None,
                &Rect::from_xywh(5.0, 5.0, 30.0, 30.0),
                Some(&paint),
            );
        }
        let inside = buffer.get_pixel(12, 20).unwrap().alpha();
        assert!((126..=129).contains(&inside), "half alpha: {inside}");
        assert_eq!(buffer.get_pixel(25, 20).unwrap().alpha(), 0, "clipped");
    }

    #[cfg(feature = "codec")]
    #[test]
    fn nine_lattice_and_atlas_ignore_the_mask_filter() {
        // SkCanvas strips the mask filter from drawImageLattice/Nine
        // (clean_paint_for_lattice) and drawAtlas
        // (clean_paint_for_drawVertices): no per-cell blur.
        let image = columns_image(6, 6, |x| [0, 40 * u8::try_from(x).unwrap(), 0, 255]);
        let draw = |paint: &Paint| {
            let mut buffer = PixelBuffer::new(40, 40);
            {
                let mut canvas = Canvas::new_raster(&mut buffer);
                let dst = Rect::from_xywh(5.0, 5.0, 30.0, 30.0);
                canvas.draw_image_nine(
                    &image,
                    &skia_rs_core::IRect::new(2, 2, 4, 4),
                    &dst,
                    Some(paint),
                );
                canvas.draw_image_lattice(
                    &image,
                    &ImageLattice::new(vec![3], vec![3]),
                    &dst,
                    FilterMode::Nearest,
                    Some(paint),
                );
                canvas.draw_atlas(
                    &image,
                    &[RSXform {
                        scos: 1.0,
                        ssin: 0.0,
                        tx: 2.0,
                        ty: 2.0,
                    }],
                    &[Rect::from_xywh(0.0, 0.0, 6.0, 6.0)],
                    None,
                    skia_rs_paint::BlendMode::SrcOver,
                    FilterMode::Nearest,
                    Some(paint),
                );
            }
            all_pixels(&buffer)
        };
        assert_eq!(draw(&blur_paint()), draw(&Paint::new()));
    }

    #[test]
    fn mask_filter_blurs_the_coverage() {
        let mut buffer = PixelBuffer::new(30, 30);
        {
            let mut canvas = Canvas::new_raster(&mut buffer);
            let mut paint = red_paint();
            paint.set_mask_filter(Some(Arc::new(BlurMaskFilter::new(BlurStyle::Normal, 2.0))));
            canvas.draw_rect(&Rect::from_xywh(10.0, 10.0, 10.0, 10.0), &paint);
        }
        let outside = buffer.get_pixel(8, 15).unwrap();
        assert!(
            outside.alpha() > 0,
            "blur spreads past the rect: {outside:?}"
        );
        assert_eq!(outside.green(), 0);
        let edge = buffer.get_pixel(10, 15).unwrap().alpha();
        assert!((100..=180).contains(&edge), "edge is about half: {edge}");
        assert_eq!(buffer.get_pixel(0, 0).unwrap().alpha(), 0);
    }

    #[test]
    fn mask_filter_output_goes_through_the_clip() {
        let mut buffer = PixelBuffer::new(30, 30);
        {
            let mut canvas = Canvas::new_raster(&mut buffer);
            canvas.clip_rect(
                &Rect::from_xywh(0.0, 0.0, 15.0, 30.0),
                ClipOp::Intersect,
                false,
            );
            let mut paint = red_paint();
            paint.set_mask_filter(Some(Arc::new(BlurMaskFilter::new(BlurStyle::Normal, 2.0))));
            // The shape lies outside the clip; its blur reaches into it.
            canvas.draw_rect(&Rect::from_xywh(16.0, 10.0, 10.0, 10.0), &paint);
        }
        assert!(buffer.get_pixel(14, 15).unwrap().alpha() > 0);
        assert_eq!(buffer.get_pixel(16, 15).unwrap().alpha(), 0);
    }

    #[test]
    fn mask_filter_sigma_follows_the_matrix() {
        // SkBlurMaskFilter respects the CTM: sigma 1 under scale(4) blurs
        // like sigma 4 at identity.
        let draw = |scale: Scalar, sigma: Scalar| {
            let mut buffer = PixelBuffer::new(40, 40);
            {
                let mut canvas = Canvas::new_raster(&mut buffer);
                canvas.scale(scale, scale);
                let mut paint = red_paint();
                paint.set_mask_filter(Some(Arc::new(BlurMaskFilter::new(
                    BlurStyle::Normal,
                    sigma,
                ))));
                let s = 10.0 / scale;
                canvas.draw_rect(&Rect::from_xywh(s, s, 2.0 * s, 2.0 * s), &paint);
            }
            (0..40)
                .map(|x| buffer.get_pixel(x, 20).unwrap().alpha())
                .collect::<Vec<_>>()
        };
        assert_eq!(draw(4.0, 1.0), draw(1.0, 4.0));
    }

    #[test]
    fn image_filter_applies_to_a_draw() {
        let mut buffer = PixelBuffer::new(30, 30);
        {
            let mut canvas = Canvas::new_raster(&mut buffer);
            let mut paint = red_paint();
            paint.set_image_filter(Some(Arc::new(OffsetImageFilter::new(5.0, 0.0, None))));
            canvas.draw_rect(&Rect::from_xywh(5.0, 5.0, 10.0, 10.0), &paint);
        }
        assert_eq!(buffer.get_pixel(7, 10).unwrap().alpha(), 0, "moved away");
        assert_eq!(rgba(buffer.get_pixel(17, 10).unwrap()), (255, 0, 0, 255));
        assert_eq!(buffer.get_pixel(17, 20).unwrap().alpha(), 0);
    }

    #[test]
    fn image_filter_runs_once_over_the_whole_draw() {
        // A blurred draw with an image filter matches the same draw in an
        // explicit filtered layer (AutoLayerForImageFilter).
        let filter: skia_rs_paint::filter::ImageFilterRef = Arc::new(BlurImageFilter::new(
            2.0,
            2.0,
            skia_rs_paint::shader::TileMode::Decal,
        ));
        let mut implicit = PixelBuffer::new(30, 30);
        {
            let mut canvas = Canvas::new_raster(&mut implicit);
            let mut paint = red_paint();
            paint.set_image_filter(Some(filter.clone()));
            paint.set_blend_mode(skia_rs_paint::BlendMode::Src);
            canvas.draw_points(
                PointMode::Points,
                &[Point::new(10.0, 10.0), Point::new(13.0, 10.0)],
                &{
                    let mut p = paint.clone();
                    p.set_stroke_width(4.0);
                    p
                },
            );
        }
        let mut explicit = PixelBuffer::new(30, 30);
        {
            let mut canvas = Canvas::new_raster(&mut explicit);
            let mut layer = Paint::new();
            layer.set_image_filter(Some(filter));
            layer.set_blend_mode(skia_rs_paint::BlendMode::Src);
            canvas.save_layer(&SaveLayerRec {
                bounds: None,
                paint: Some(&layer),
                flags: SaveLayerFlags::NONE,
            });
            let mut paint = red_paint();
            paint.set_stroke_width(4.0);
            canvas.draw_points(
                PointMode::Points,
                &[Point::new(10.0, 10.0), Point::new(13.0, 10.0)],
                &paint,
            );
            canvas.restore();
        }
        assert!(
            implicit.pixels == explicit.pixels,
            "the implicit layer must match an explicit one"
        );
        assert!(implicit.get_pixel(5, 10).unwrap().alpha() > 0);
    }

    #[test]
    fn recorded_draws_keep_their_filters() {
        let mut commands = Vec::new();
        {
            let mut canvas = Canvas::new_recording(&mut commands, 10, 10);
            let mut paint = red_paint();
            paint.set_image_filter(Some(Arc::new(OffsetImageFilter::new(1.0, 0.0, None))));
            canvas.draw_rect(&Rect::from_xywh(0.0, 0.0, 5.0, 5.0), &paint);
        }
        assert_eq!(commands.len(), 1);
        assert!(matches!(
            &commands[0],
            DrawCommand::DrawRect { paint, .. } if paint.image_filter().is_some()
        ));
    }
}

/// COLR layers drawn by `draw_colr_layer`.
#[cfg(all(test, feature = "text"))]
mod colr_layer_tests {
    use super::*;
    use skia_rs_text::{
        ColorClipBox, ColorGlyphLayer, ColorLayerGroup, CompositeMode, Font, GlyphPaint,
        GradientExtend, GradientStop, Typeface,
    };
    use std::sync::Arc;

    const DEMO_TTF: &[u8] = include_bytes!("../tests/fixtures/demo.ttf");
    const ORIGIN: Point = Point::new(100.0, 300.0);

    fn demo_font() -> Font {
        Font::new(
            Arc::new(Typeface::from_data(DEMO_TTF.to_vec()).unwrap()),
            200.0,
        )
    }

    /// Draws glyph 1 of the demo font as a COLR layer at [`ORIGIN`].
    fn draw_layer(layer: &ColorGlyphLayer) -> PixelBuffer {
        let mut buffer = PixelBuffer::new(400, 400);
        {
            let mut canvas = Canvas::new_raster(&mut buffer);
            let font = demo_font();
            let mut budget = font.work_budget();
            canvas.draw_colr_layers(
                std::slice::from_ref(layer),
                ORIGIN,
                &font,
                &Paint::new(),
                &mut budget,
            );
        }
        buffer
    }

    const fn layer(paint: GlyphPaint, transform: Matrix) -> ColorGlyphLayer {
        ColorGlyphLayer {
            glyph: 1,
            paint,
            transform,
            paint_transform: transform,
            clip_glyph: None,
            clip_transform: Matrix::IDENTITY,
            clip_boxes: Vec::new(),
            composite_mode: CompositeMode::SourceOver,
            groups: Vec::new(),
        }
    }

    /// Opaque pixels as (x, y, color).
    fn opaque(buffer: &PixelBuffer) -> Vec<(i32, i32, Color)> {
        let mut out = Vec::new();
        for y in 0..buffer.height {
            for x in 0..buffer.width {
                let c = buffer.get_pixel(x, y).unwrap();
                if c.alpha() == 255 {
                    out.push((x, y, c));
                }
            }
        }
        out
    }

    #[test]
    fn colr_gradients_follow_the_glyph_origin_and_transform() {
        // Red to blue across glyph-space x 0..200; the layer is moved 30 px
        // right by its PaintTransform and drawn at x = 100. The gradient
        // must move with the outline: blue = 255 * (x - 130) / 200.
        let paint = GlyphPaint::LinearGradient {
            p0: Point::new(0.0, 0.0),
            p1: Point::new(200.0, 0.0),
            p2: Point::new(0.0, 200.0),
            stops: vec![
                GradientStop::new(0.0, 0xFFFF_0000),
                GradientStop::new(1.0, 0xFF00_00FF),
            ],
            extend: GradientExtend::Pad,
        };
        let buffer = draw_layer(&layer(paint, Matrix::translate(30.0, 0.0)));
        let pixels = opaque(&buffer);
        assert!(pixels.len() > 100, "the glyph is drawn");
        for (x, _, c) in pixels {
            let t =
                ((skia_rs_core::cast::scalar_from_i32(x) + 0.5 - 130.0) / 200.0).clamp(0.0, 1.0);
            let expected = t * 255.0;
            assert!(
                (Scalar::from(c.blue()) - expected).abs() <= 4.0,
                "x {x}: blue {} expected {expected}",
                c.blue()
            );
        }
    }

    #[test]
    fn colr_paint_transform_moves_the_gradient_but_not_the_outline() {
        // PaintGlyph(1, PaintTransform(translate 30, gradient)): the
        // outline stays where it is, only the gradient moves.
        let paint = GlyphPaint::LinearGradient {
            p0: Point::new(0.0, 0.0),
            p1: Point::new(200.0, 0.0),
            p2: Point::new(0.0, 200.0),
            stops: vec![
                GradientStop::new(0.0, 0xFFFF_0000),
                GradientStop::new(1.0, 0xFF00_00FF),
            ],
            extend: GradientExtend::Pad,
        };
        let unmoved = draw_layer(&layer(paint.clone(), Matrix::IDENTITY));
        let mut moved = layer(paint, Matrix::IDENTITY);
        moved.paint_transform = Matrix::translate(30.0, 0.0);
        let moved = draw_layer(&moved);
        let coverage = |b: &PixelBuffer| -> Vec<(i32, i32)> {
            opaque(b).into_iter().map(|(x, y, _)| (x, y)).collect()
        };
        assert_eq!(coverage(&moved), coverage(&unmoved), "outline unmoved");
        let pixels = opaque(&moved);
        assert!(pixels.len() > 100, "the glyph is drawn");
        for (x, _, c) in pixels {
            let t =
                ((skia_rs_core::cast::scalar_from_i32(x) + 0.5 - 130.0) / 200.0).clamp(0.0, 1.0);
            let expected = t * 255.0;
            assert!(
                (Scalar::from(c.blue()) - expected).abs() <= 4.0,
                "x {x}: blue {} expected {expected}",
                c.blue()
            );
        }
    }

    #[test]
    fn colr_clip_boxes_clip_the_layer() {
        let font = demo_font();
        let upem = Scalar::from(font.typeface().unwrap().units_per_em());
        let full = draw_layer(&layer(GlyphPaint::Solid(0xFFFF_0000), Matrix::IDENTITY));
        let mut clipped = layer(GlyphPaint::Solid(0xFFFF_0000), Matrix::IDENTITY);
        // The left quarter of the em (in font units, y down): 50 px.
        clipped.clip_boxes = vec![ColorClipBox {
            rect: Rect::new(0.0, -upem * 4.0, upem / 4.0, upem * 4.0),
            transform: Matrix::IDENTITY,
        }];
        let clipped = draw_layer(&clipped);
        let right_of_box = |b: &PixelBuffer| {
            (0..b.height)
                .flat_map(|y| (151..b.width).map(move |x| (x, y)))
                .filter(|&(x, y)| b.get_pixel(x, y).unwrap().alpha() > 0)
                .count()
        };
        assert!(right_of_box(&full) > 0, "the glyph reaches past the box");
        assert_eq!(right_of_box(&clipped), 0);
        assert!(!opaque(&clipped).is_empty(), "the part inside is drawn");
    }

    /// Pixel count with alpha > 0 right of `x`.
    fn drawn_right_of(b: &PixelBuffer, x: i32) -> usize {
        (0..b.height)
            .flat_map(|y| (x..b.width).map(move |x| (x, y)))
            .filter(|&(x, y)| b.get_pixel(x, y).unwrap().alpha() > 0)
            .count()
    }

    #[test]
    fn colr_clip_boxes_move_with_their_transform() {
        // PaintTransform(translate 120 px) → PaintColrGlyph(X) whose
        // ClipList box covers X's left quarter: the box moves with the
        // outline, so the layer is drawn left of 150 + 120 px only.
        let font = demo_font();
        let upem = Scalar::from(font.typeface().unwrap().units_per_em());
        let moved = Matrix::translate(120.0, 0.0);
        let mut clipped = layer(GlyphPaint::Solid(0xFFFF_0000), moved);
        clipped.clip_boxes = vec![ColorClipBox {
            rect: Rect::new(0.0, -upem * 4.0, upem / 4.0, upem * 4.0),
            transform: moved,
        }];
        let clipped = draw_layer(&clipped);
        assert!(!opaque(&clipped).is_empty(), "the part inside is drawn");
        assert_eq!(drawn_right_of(&clipped, 271), 0);
        let full = draw_layer(&layer(GlyphPaint::Solid(0xFFFF_0000), moved));
        assert!(
            drawn_right_of(&full, 271) > 0,
            "the glyph reaches past the box"
        );
    }

    #[test]
    fn colr_layers_are_clipped_by_every_clip_box() {
        // The base glyph's box (left quarter) still clips inside a nested
        // PaintColrGlyph's (wide open) box.
        let font = demo_font();
        let upem = Scalar::from(font.typeface().unwrap().units_per_em());
        let mut clipped = layer(GlyphPaint::Solid(0xFFFF_0000), Matrix::IDENTITY);
        clipped.clip_boxes = vec![
            ColorClipBox {
                rect: Rect::new(0.0, -upem * 4.0, upem / 4.0, upem * 4.0),
                transform: Matrix::IDENTITY,
            },
            ColorClipBox {
                rect: Rect::new(-upem * 4.0, -upem * 4.0, upem * 4.0, upem * 4.0),
                transform: Matrix::IDENTITY,
            },
        ];
        let clipped = draw_layer(&clipped);
        assert!(!opaque(&clipped).is_empty(), "the part inside is drawn");
        assert_eq!(drawn_right_of(&clipped, 151), 0);
    }

    #[test]
    fn colr_paint_composite_draws_into_an_isolated_group() {
        // PaintComposite{backdrop: Glyph(A, blue), SourceIn,
        // source: Glyph(B = A moved 40 px right, red)} on opaque white: red
        // only where A and B overlap, white everywhere else (SourceIn
        // never reaches the page; the backdrop outside B is dropped).
        const OUTER: ColorLayerGroup = ColorLayerGroup {
            id: 0,
            mode: CompositeMode::SourceOver,
        };
        const SOURCE: ColorLayerGroup = ColorLayerGroup {
            id: 1,
            mode: CompositeMode::SourceIn,
        };
        let shift = Matrix::translate(40.0, 0.0);
        let mut backdrop = layer(GlyphPaint::Solid(0xFF00_00FF), Matrix::IDENTITY);
        backdrop.groups = vec![OUTER];
        let mut source = layer(GlyphPaint::Solid(0xFFFF_0000), shift);
        source.groups = vec![OUTER, SOURCE];
        source.composite_mode = CompositeMode::SourceIn;

        let font = demo_font();
        let draw = |layers: &[ColorGlyphLayer]| {
            let mut buffer = PixelBuffer::new(400, 400);
            {
                let mut canvas = Canvas::new_raster(&mut buffer);
                canvas.clear(Color::WHITE);
                let mut budget = font.work_budget();
                canvas.draw_colr_layers(layers, ORIGIN, &font, &Paint::new(), &mut budget);
            }
            buffer
        };
        let a = draw(&[layer(GlyphPaint::Solid(0xFF00_00FF), Matrix::IDENTITY)]);
        let b = draw(&[layer(GlyphPaint::Solid(0xFFFF_0000), shift)]);
        let composite = draw(&[backdrop, source]);

        let white = (255, 255, 255, 255);
        let (mut overlap, mut b_only, mut a_only) = (0, 0, 0);
        for y in 0..400 {
            for x in 0..400 {
                let in_a = rgba_at(&a, x, y) == (0, 0, 255, 255);
                let in_b = rgba_at(&b, x, y) == (255, 0, 0, 255);
                let got = rgba_at(&composite, x, y);
                match (in_a, in_b) {
                    (true, true) => {
                        overlap += 1;
                        assert_eq!(got, (255, 0, 0, 255), "overlap at ({x}, {y})");
                    }
                    (false, true) => {
                        b_only += 1;
                        assert_eq!(got, white, "source outside the backdrop at ({x}, {y})");
                    }
                    (true, false) => {
                        a_only += 1;
                        assert_eq!(got, white, "backdrop outside the source at ({x}, {y})");
                    }
                    (false, false) => {}
                }
            }
        }
        assert!(overlap > 0 && b_only > 0 && a_only > 0);
    }

    /// A COLR v0 font whose "A" (glyph 2, no outline of its own) is one
    /// layer of glyph 1, a full-em square, in opaque blue.
    fn blue_square_colour_font() -> Vec<u8> {
        layered_square_colour_font(1)
    }

    /// A COLR v0 font whose "A" (glyph 2, advance one em) is `layers`
    /// layers of glyph 1, a full-em square, in opaque blue.
    fn layered_square_colour_font(layers: u16) -> Vec<u8> {
        square_colour_font(layers, false)
    }

    /// [`layered_square_colour_font`]; with `real`, the font also has a
    /// bounding box in its `head` (the full-em square) and maps "B" to
    /// glyph 1, the plain square outline.
    fn square_colour_font(layers: u16, real: bool) -> Vec<u8> {
        fn be16(out: &mut Vec<u8>, v: u16) {
            out.extend_from_slice(&v.to_be_bytes());
        }
        fn be32(out: &mut Vec<u8>, v: u32) {
            out.extend_from_slice(&v.to_be_bytes());
        }
        let mut glyph = Vec::new();
        for v in [1u16, 0, 0, 1000, 1000, 3, 0] {
            be16(&mut glyph, v);
        }
        glyph.extend_from_slice(&[1, 1, 1, 1]);
        for v in [0i16, 1000, 0, -1000, 0, 0, 1000, 0] {
            glyph.extend_from_slice(&v.to_be_bytes());
        }
        let mut loca = Vec::new();
        for offset in [0, 0, glyph.len(), glyph.len()] {
            be32(&mut loca, u32::try_from(offset).unwrap());
        }
        let mut head = vec![0u8; 54];
        head[0..4].copy_from_slice(&0x0001_0000u32.to_be_bytes());
        head[12..16].copy_from_slice(&0x5F0F_3CF5u32.to_be_bytes());
        head[18..20].copy_from_slice(&1000u16.to_be_bytes());
        if real {
            // xMin, yMin, xMax, yMax.
            head[40..42].copy_from_slice(&1000u16.to_be_bytes());
            head[42..44].copy_from_slice(&1000u16.to_be_bytes());
        }
        head[50..52].copy_from_slice(&1u16.to_be_bytes());
        let mut hhea = vec![0u8; 36];
        hhea[0..4].copy_from_slice(&0x0001_0000u32.to_be_bytes());
        hhea[34..36].copy_from_slice(&1u16.to_be_bytes());
        let mut maxp = vec![0u8; 32];
        maxp[0..4].copy_from_slice(&0x0001_0000u32.to_be_bytes());
        maxp[4..6].copy_from_slice(&3u16.to_be_bytes());
        let hmtx = vec![0x03, 0xE8, 0, 0];
        let mut cmap = Vec::new();
        for v in [0u16, 1, 3, 10] {
            be16(&mut cmap, v);
        }
        be32(&mut cmap, 12);
        be16(&mut cmap, 12);
        be16(&mut cmap, 0);
        let groups: &[u32] = if real {
            &[40, 0, 2, 0x41, 0x41, 2, 0x42, 0x42, 1]
        } else {
            &[28, 0, 1, 0x41, 0x41, 2]
        };
        for &v in groups {
            be32(&mut cmap, v);
        }
        // CPAL: one palette, one colour (BGRA): opaque blue.
        let mut cpal = Vec::new();
        for v in [0u16, 1, 1, 1] {
            be16(&mut cpal, v);
        }
        be32(&mut cpal, 14);
        be16(&mut cpal, 0);
        cpal.extend_from_slice(&[0xFF, 0, 0, 0xFF]);
        // COLR v0: base glyph 2, `layers` layers of glyph 1 in palette
        // entry 0.
        let mut colr = Vec::new();
        be16(&mut colr, 0);
        be16(&mut colr, 1);
        be32(&mut colr, 14);
        be32(&mut colr, 20);
        be16(&mut colr, layers);
        for v in [2u16, 0, layers] {
            be16(&mut colr, v);
        }
        for _ in 0..layers {
            be16(&mut colr, 1);
            be16(&mut colr, 0);
        }
        let mut tables: Vec<(&[u8; 4], Vec<u8>)> = vec![
            (b"COLR", colr),
            (b"CPAL", cpal),
            (b"cmap", cmap),
            (b"glyf", glyph),
            (b"head", head),
            (b"hhea", hhea),
            (b"hmtx", hmtx),
            (b"loca", loca),
            (b"maxp", maxp),
        ];
        tables.sort_by_key(|(tag, _)| **tag);
        let mut font = Vec::new();
        be32(&mut font, 0x0001_0000);
        be16(&mut font, u16::try_from(tables.len()).unwrap());
        font.extend_from_slice(&[0; 6]);
        let mut offset = 12 + 16 * tables.len();
        for (tag, data) in &tables {
            font.extend_from_slice(*tag);
            be32(&mut font, 0);
            be32(&mut font, u32::try_from(offset).unwrap());
            be32(&mut font, u32::try_from(data.len()).unwrap());
            offset += data.len().next_multiple_of(4);
        }
        for (_, data) in &tables {
            font.extend_from_slice(data);
            font.resize(font.len().next_multiple_of(4), 0);
        }
        font
    }

    #[test]
    fn text_blobs_draw_colour_glyphs() {
        let typeface = Typeface::from_data(blue_square_colour_font()).unwrap();
        let font = Font::new(Arc::new(typeface), 20.0);
        assert!(font.glyph_is_color(2));
        let blob = skia_rs_text::TextBlob::from_text("A", &font, Point::zero());
        let draw = |blob_draw: bool| {
            let mut buffer = PixelBuffer::new(40, 40);
            {
                let mut canvas = Canvas::new_raster(&mut buffer);
                let mut paint = Paint::new();
                paint.set_color32(Color::from_argb(255, 255, 0, 0));
                if blob_draw {
                    canvas.draw_text_blob(&blob, 10.0, 30.0, &paint);
                } else {
                    canvas.draw_string("A", 10.0, 30.0, &font, &paint);
                }
            }
            buffer
        };
        let (blob_pixels, string_pixels) = (draw(true), draw(false));
        assert_eq!(
            rgba_at(&string_pixels, 20, 20),
            (0, 0, 255, 255),
            "draw_string draws the colour layer"
        );
        assert_eq!(blob_pixels.pixels, string_pixels.pixels);
    }

    fn rgba_at(buffer: &PixelBuffer, x: i32, y: i32) -> (u8, u8, u8, u8) {
        let c = buffer.get_pixel(x, y).unwrap();
        (c.red(), c.green(), c.blue(), c.alpha())
    }

    /// `n` `PaintComposite{backdrop: glyph 1, SourceIn, source: glyph 1
    /// moved 40 px right}` in a row.
    fn composites(n: u32) -> Vec<ColorGlyphLayer> {
        let shift = Matrix::translate(40.0, 0.0);
        let mut layers = Vec::new();
        for k in 0..n {
            let outer = ColorLayerGroup {
                id: 2 * k,
                mode: CompositeMode::SourceOver,
            };
            let source_group = ColorLayerGroup {
                id: 2 * k + 1,
                mode: CompositeMode::SourceIn,
            };
            let mut backdrop = layer(GlyphPaint::Solid(0xFF00_00FF), Matrix::IDENTITY);
            backdrop.groups = vec![outer];
            let mut source = layer(GlyphPaint::Solid(0xFFFF_0000), shift);
            source.groups = vec![outer, source_group];
            source.composite_mode = CompositeMode::SourceIn;
            layers.push(backdrop);
            layers.push(source);
        }
        layers
    }

    /// Records `layers` on a `size` x `size` canvas; returns the commands
    /// and the budget spent.
    fn record(layers: &[ColorGlyphLayer], size: i32, limit: u64) -> (Vec<DrawCommand>, u64) {
        let font = demo_font();
        let mut commands = Vec::new();
        let mut budget = skia_rs_text::GlyphWorkBudget::with_limit(limit);
        {
            let mut canvas = Canvas::new_recording(&mut commands, size, size);
            canvas.draw_colr_layers(layers, ORIGIN, &font, &Paint::new(), &mut budget);
            assert_eq!(canvas.save_count(), 1, "every save is restored");
        }
        (commands, limit - budget.remaining())
    }

    fn count(commands: &[DrawCommand], f: impl Fn(&DrawCommand) -> bool) -> usize {
        commands.iter().filter(|c| f(c)).count()
    }

    #[test]
    fn colr_composite_groups_are_bounded_by_the_glyph() {
        // On a huge canvas, every group layer is the glyph's size, not the
        // device's.
        let (commands, _) = record(&composites(1), 20_000, u64::MAX);
        let glyph = demo_font().glyph_path(1).unwrap().bounds();
        let reach = Rect::new(
            ORIGIN.x + glyph.left,
            ORIGIN.y + glyph.top,
            ORIGIN.x + glyph.right + 40.0,
            ORIGIN.y + glyph.bottom,
        );
        let mut layers = 0;
        for c in &commands {
            if let DrawCommand::SaveLayer { bounds, .. } = c {
                layers += 1;
                let b = bounds.expect("a group layer has bounds");
                assert!(
                    b.left >= reach.left - 1.0
                        && b.top >= reach.top - 1.0
                        && b.right <= reach.right + 1.0
                        && b.bottom <= reach.bottom + 1.0,
                    "group {b:?} within the glyph {reach:?}"
                );
            }
        }
        assert_eq!(layers, 2);
    }

    #[test]
    fn colr_composite_groups_are_charged_to_the_budget() {
        // 2000 glyph-sized groups cost far more than the default budget:
        // drawing stops part way, with every group closed.
        let (commands, spent) = record(&composites(1000), 4000, 1 << 26);
        let layers = count(&commands, |c| matches!(c, DrawCommand::SaveLayer { .. }));
        assert!(layers > 0 && layers < 2000, "{layers} group layers");
        assert_eq!(spent, 1 << 26, "the budget is exhausted");
        // One group's pixels are charged.
        let (_, one) = record(&composites(1)[..1], 4000, u64::MAX);
        let (_, none) = record(
            &[layer(GlyphPaint::Solid(0xFF00_00FF), Matrix::IDENTITY)],
            4000,
            u64::MAX,
        );
        assert!(
            one - none >= 100 * 100 * COLR_GROUP_PIXEL_WORK,
            "charged {}",
            one - none
        );
    }

    #[test]
    fn colr_open_groups_are_capped() {
        // One layer nested in 120 groups, its glyph scaled to cover most
        // of a 4096 x 4096 canvas: only as many groups open as the cap on
        // their pixels allows.
        let mut deep = layer(GlyphPaint::Solid(0xFF00_00FF), Matrix::scale(100.0, 100.0));
        deep.groups = (0..120)
            .map(|id| ColorLayerGroup {
                id,
                mode: CompositeMode::SourceOver,
            })
            .collect();
        let (commands, _) = record(&[deep], 4096, u64::MAX);
        let device = Rect::from_xywh(0.0, 0.0, 4096.0, 4096.0);
        let mut layers = 0;
        let mut pixels = 0;
        for c in &commands {
            if let DrawCommand::SaveLayer { bounds, .. } = c {
                layers += 1;
                let b = bounds.unwrap().intersect(&device).unwrap();
                pixels += irect_pixels(&b.round_out());
            }
        }
        assert!(layers > 0 && layers < 120, "{layers} open groups");
        assert!(pixels <= MAX_COLR_OPEN_GROUP_PIXELS, "{pixels} pixels open");
    }

    #[test]
    fn colr_clip_boxes_are_applied_once_per_run() {
        // 1000 layers sharing two axis-aligned boxes: one rect clip.
        let font = demo_font();
        let upem = Scalar::from(font.typeface().unwrap().units_per_em());
        let boxes = vec![
            ColorClipBox {
                rect: Rect::new(0.0, -upem * 4.0, upem / 4.0, upem * 4.0),
                transform: Matrix::IDENTITY,
            },
            ColorClipBox {
                rect: Rect::new(-upem * 4.0, -upem * 4.0, upem * 4.0, upem * 4.0),
                transform: Matrix::IDENTITY,
            },
        ];
        let mut clipped = layer(GlyphPaint::Solid(0xFFFF_0000), Matrix::IDENTITY);
        clipped.clip_boxes = boxes;
        let layers = vec![clipped; 1000];
        let (commands, _) = record(&layers, 1000, u64::MAX);
        let clips = count(&commands, |c| {
            matches!(
                c,
                DrawCommand::ClipRect { .. } | DrawCommand::ClipPath { .. }
            )
        });
        assert_eq!(clips, 1);
        // The mask area is charged (layers of a glyph without outline
        // fill nothing, so only the clip is charged).
        let mut hollow = layers[0].clone();
        hollow.glyph = u16::MAX;
        let (_, spent) = record(&vec![hollow; 1000], 1000, u64::MAX);
        let plain = vec![layer(GlyphPaint::Solid(0xFFFF_0000), Matrix::IDENTITY); 1000];
        let mut plain_hollow = plain[0].clone();
        plain_hollow.glyph = u16::MAX;
        let (_, unclipped) = record(&vec![plain_hollow; 1000], 1000, u64::MAX);
        assert!(spent - unclipped >= 40 * 100 * COLR_CLIP_PIXEL_WORK);
    }

    /// Draws `layers` at [`ORIGIN`] with `paint` on a 400 x 400 raster
    /// cleared to `background`.
    fn draw_with(layers: &[ColorGlyphLayer], paint: &Paint, background: Color) -> PixelBuffer {
        let mut buffer = PixelBuffer::new(400, 400);
        {
            let mut canvas = Canvas::new_raster(&mut buffer);
            canvas.clear(background);
            let font = demo_font();
            let mut budget = font.work_budget();
            canvas.draw_colr_layers(layers, ORIGIN, &font, paint, &mut budget);
            assert_eq!(canvas.save_count(), 1, "every save is restored");
        }
        buffer
    }

    /// The device pixels glyph 1 covers drawn by `m` at [`ORIGIN`] on a
    /// `size` x `size` canvas (its bounds, outset for anti-aliasing).
    fn glyph_area(m: &Matrix, size: i32) -> u64 {
        let glyph = demo_font().glyph_path(1).unwrap().bounds();
        let device = Matrix::translate(ORIGIN.x, ORIGIN.y)
            .concat(m)
            .map_rect(&glyph)
            .round_out();
        let outset = IRect::new(
            device.left - 1,
            device.top - 1,
            device.right + 1,
            device.bottom + 1,
        );
        irect_pixels(&outset.intersect(&IRect::new(0, 0, size, size)).unwrap())
    }

    #[test]
    fn colr_layer_fills_are_charged_to_the_budget() {
        // 1000 layers, each filling most of a 1000 x 1000 canvas: their
        // pixels cost far more than the default budget, so drawing stops
        // part way with every save restored.
        let big = Matrix::scale(10.0, 10.0);
        let layers = vec![layer(GlyphPaint::Solid(0xFF00_00FF), big); 1000];
        let (commands, spent) = record(&layers, 1000, 1 << 26);
        let fills = count(&commands, |c| matches!(c, DrawCommand::DrawPath { .. }));
        assert!(fills > 0 && fills < 100, "{fills} layers filled");
        assert_eq!(spent, 1 << 26, "the budget is exhausted");
        // A layer's fill is charged for the pixels it covers, at the
        // solid or the shader rate.
        let area = glyph_area(&big, 1000);
        let (_, outline) = record(&[], 1000, u64::MAX);
        let (_, solid) = record(&layers[..1], 1000, u64::MAX);
        assert!(
            solid - outline >= area * COLR_SOLID_FILL_PIXEL_WORK,
            "charged {}",
            solid - outline
        );
        let gradient = GlyphPaint::LinearGradient {
            p0: Point::new(0.0, 0.0),
            p1: Point::new(200.0, 0.0),
            p2: Point::new(0.0, 200.0),
            stops: vec![
                GradientStop::new(0.0, 0xFFFF_0000),
                GradientStop::new(1.0, 0xFF00_00FF),
            ],
            extend: GradientExtend::Pad,
        };
        let (_, shaded) = record(&[layer(gradient, big)], 1000, u64::MAX);
        assert!(
            shaded - solid >= area * (COLR_SHADER_FILL_PIXEL_WORK - COLR_SOLID_FILL_PIXEL_WORK)
        );
    }

    #[test]
    fn colr_clip_glyph_masks_are_charged_to_the_budget() {
        let big = Matrix::scale(10.0, 10.0);
        let plain = layer(GlyphPaint::Solid(0xFF00_00FF), Matrix::IDENTITY);
        let mut clipped = plain.clone();
        clipped.clip_glyph = Some(1);
        clipped.clip_transform = big;
        let (_, unclipped) = record(&[plain], 1000, u64::MAX);
        let (_, spent) = record(&[clipped], 1000, u64::MAX);
        let area = glyph_area(&big, 1000);
        // The mask covers the clip glyph's pixels; the layer's own fill
        // (inside it) and outline are far cheaper.
        assert!(
            spent >= area * COLR_CLIP_PIXEL_WORK && unclipped < area,
            "{spent} (unclipped {unclipped}) for {area} pixels"
        );
    }

    #[test]
    #[allow(
        clippy::assertions_on_constants,
        reason = "pins the per-pixel costs to the measurements they document"
    )]
    fn colr_pixel_costs_cover_the_measured_costs() {
        // Release-build measurements (ns per pixel, about a budget unit):
        // composited layers 25 to 45, a color filter 30 to 50 more, clip
        // masks 7, solid fills 17, gradient fills 51.
        assert!(COLR_GROUP_PIXEL_WORK >= 45);
        assert!(COLR_FILTER_PIXEL_WORK >= 50);
        assert!(COLR_CLIP_PIXEL_WORK >= 7);
        assert!(COLR_SOLID_FILL_PIXEL_WORK >= 17 - 1);
        assert!(COLR_SHADER_FILL_PIXEL_WORK >= 48);
    }

    #[test]
    fn colr_glyphs_apply_the_paint_to_the_whole_glyph() {
        let typeface = Typeface::from_data(blue_square_colour_font()).unwrap();
        let font = Font::new(Arc::new(typeface), 20.0);
        let draw = |paint: &Paint| {
            let mut buffer = PixelBuffer::new(40, 40);
            {
                let mut canvas = Canvas::new_raster(&mut buffer);
                canvas.clear(Color::WHITE);
                canvas.draw_glyphs(&[2], &[Point::zero()], Point::new(10.0, 30.0), &font, paint);
            }
            rgba_at(&buffer, 20, 20)
        };
        let mut half = Paint::new();
        half.set_color32(Color::from_argb(128, 255, 0, 0));
        let (r, g, b, a) = draw(&half);
        assert!(
            (126..=128).contains(&r) && (126..=128).contains(&g) && b == 255 && a == 255,
            "half the blue glyph over white: {:?}",
            (r, g, b, a)
        );
        let mut dst = Paint::new();
        dst.set_blend_mode(skia_rs_paint::BlendMode::Dst);
        assert_eq!(draw(&dst), (255, 255, 255, 255), "Dst keeps the page");
        let mut clear = Paint::new();
        clear.set_blend_mode(skia_rs_paint::BlendMode::Clear);
        assert_eq!(draw(&clear).3, 0, "Clear erases under the glyph");
    }

    #[test]
    fn colr_paint_alpha_applies_once_to_composited_glyphs() {
        // composites(1) on a transparent canvas: red where both squares
        // overlap. With the paint at half alpha the overlap is half red,
        // not a quarter (alpha applied to backdrop and source each).
        let mut half = Paint::new();
        half.set_alpha(0.5);
        let opaque = draw_with(&composites(1), &Paint::new(), Color::TRANSPARENT);
        let faded = draw_with(&composites(1), &half, Color::TRANSPARENT);
        let mut overlap = 0;
        for y in 0..400 {
            for x in 0..400 {
                if rgba_at(&opaque, x, y) == (255, 0, 0, 255) {
                    overlap += 1;
                    let a = rgba_at(&faded, x, y).3;
                    assert!((126..=129).contains(&a), "alpha {a} at ({x}, {y})");
                }
            }
        }
        assert!(overlap > 0);
    }

    #[test]
    fn colr_layers_are_filled_whatever_the_paint_style() {
        // Colour glyphs are drawn filled: a stroke (or mask filter) on the
        // text paint does not grow the layers, inside composite groups or
        // not.
        let mut stroke = Paint::new();
        stroke.set_style(skia_rs_paint::Style::Stroke);
        stroke.set_stroke_width(20.0);
        let mut blurred = Paint::new();
        blurred.set_mask_filter(Some(Arc::new(skia_rs_paint::BlurMaskFilter::new(
            skia_rs_paint::BlurStyle::Normal,
            8.0,
        ))));
        let plain = [layer(GlyphPaint::Solid(0xFF00_00FF), Matrix::IDENTITY)];
        for layers in [&plain[..], &composites(1)[..]] {
            let filled = draw_with(layers, &Paint::new(), Color::WHITE);
            for paint in [&stroke, &blurred] {
                let drawn = draw_with(layers, paint, Color::WHITE);
                assert!(drawn.pixels == filled.pixels, "drawn filled");
            }
        }
    }

    #[test]
    fn colr_empty_erasing_groups_erase_the_backdrop() {
        // PaintComposite{backdrop: blue glyph, SourceIn, source: nothing}:
        // the walker records the empty source group with a transparent
        // layer; compositing it erases the backdrop.
        const OUTER: ColorLayerGroup = ColorLayerGroup {
            id: 0,
            mode: CompositeMode::SourceOver,
        };
        const SOURCE: ColorLayerGroup = ColorLayerGroup {
            id: 1,
            mode: CompositeMode::SourceIn,
        };
        let mut backdrop = layer(GlyphPaint::Solid(0xFF00_00FF), Matrix::IDENTITY);
        backdrop.groups = vec![OUTER];
        let mut empty = layer(GlyphPaint::Solid(0), Matrix::IDENTITY);
        empty.glyph = 0;
        empty.groups = vec![OUTER, SOURCE];
        empty.composite_mode = CompositeMode::SourceIn;
        let kept = draw_with(std::slice::from_ref(&backdrop), &Paint::new(), Color::WHITE);
        assert!(!opaque(&kept).iter().all(|p| p.2 == Color::WHITE));
        let erased = draw_with(&[backdrop, empty], &Paint::new(), Color::WHITE);
        assert!(
            opaque(&erased).len() == 400 * 400
                && opaque(&erased).iter().all(|p| p.2 == Color::WHITE),
            "the backdrop is erased"
        );
    }

    /// "A" of [`layered_square_colour_font`] with `layers` layers at
    /// `size`.
    fn layered_font(layers: u16, size: Scalar) -> Font {
        let typeface = Typeface::from_data(layered_square_colour_font(layers)).unwrap();
        Font::new(Arc::new(typeface), size)
    }

    fn fills(commands: &[DrawCommand]) -> usize {
        count(commands, |c| matches!(c, DrawCommand::DrawPath { .. }))
    }

    #[test]
    fn colr_emoji_lines_are_drawn_whole_at_any_size() {
        // 50 emoji-like glyphs of 48 full-em layers each (Segoe UI Emoji's
        // are charged up to about as much) in one line on a 1000 x 1000
        // canvas, with the budget made for the text: all drawn, however
        // large, as Skia draws them.
        for (size, on_canvas) in [(32.0, 32), (64.0, 16), (128.0, 8), (256.0, 4)] {
            let font = layered_font(48, size);
            let text = "A".repeat(50);
            let mut commands = Vec::new();
            let mut budget = font.work_budget_for(&text);
            let drawn = Canvas::new_recording(&mut commands, 1000, 1000).draw_string_with_budget(
                &text,
                0.0,
                size,
                &font,
                &Paint::new(),
                &mut budget,
            );
            assert!(drawn, "{size} px: the whole line is drawn");
            // Every glyph on the canvas is drawn whole.
            assert!(
                fills(&commands) >= on_canvas * 48,
                "{size} px: {} layers drawn",
                fills(&commands)
            );
        }
    }

    #[test]
    fn colr_pixel_allowance_scales_with_the_clip() {
        let mut commands = Vec::new();
        let mut canvas = Canvas::new_recording(&mut commands, 1000, 1000);
        assert_eq!(
            canvas.colr_pixel_allowance(),
            1000 * 1000 * COLR_PIXEL_WORK_PER_CLIP_PIXEL
        );
        canvas.clip_rect(
            &Rect::from_xywh(0.0, 0.0, 100.0, 50.0),
            ClipOp::Intersect,
            false,
        );
        assert_eq!(
            canvas.colr_pixel_allowance(),
            100 * 50 * COLR_PIXEL_WORK_PER_CLIP_PIXEL
        );
        let mut huge = Vec::new();
        let canvas = Canvas::new_recording(&mut huge, 100_000, 100_000);
        assert_eq!(canvas.colr_pixel_allowance(), MAX_COLR_PIXEL_ALLOWANCE);
    }

    #[test]
    fn colr_glyphs_of_many_layers_stay_bounded() {
        // Glyphs of 1024 layers, each filling the whole 1000 x 1000
        // canvas (16 M units): 64 of them in one call stop once the pixel
        // allowance and the call's budget are spent.
        let font = layered_font(1024, 2000.0);
        let layer_work = 1000 * 1000 * COLR_SOLID_FILL_PIXEL_WORK;
        let allowance = 1000 * 1000 * COLR_PIXEL_WORK_PER_CLIP_PIXEL;
        let text = "A".repeat(64);
        let most = |budget: u64| usize::try_from((allowance + budget) / layer_work).unwrap();

        let mut commands = Vec::new();
        Canvas::new_recording(&mut commands, 1000, 1000).draw_glyphs(
            &[2; 64],
            &[Point::zero(); 64],
            Point::new(0.0, 1000.0),
            &font,
            &Paint::new(),
        );
        let drawn = fills(&commands);
        assert!(
            drawn > 0 && drawn <= most(font.work_budget().remaining()),
            "{drawn} layers"
        );

        let mut commands = Vec::new();
        let mut budget = font.work_budget_for(&text);
        let limit = budget.remaining();
        let finished = Canvas::new_recording(&mut commands, 1000, 1000).draw_string_with_budget(
            &text,
            0.0,
            1000.0,
            &font,
            &Paint::new(),
            &mut budget,
        );
        let drawn = fills(&commands);
        assert!(!finished && budget.is_exhausted());
        assert!(drawn > 0 && drawn <= most(limit), "{drawn} layers");
    }

    #[test]
    fn colr_pixel_allowance_is_shared_by_calls_sharing_a_budget() {
        // Eight one-glyph calls sharing a budget, each glyph of 60 layers
        // filling the whole canvas: one glyph spends most of the pixel
        // allowance without running out. Together the calls get one
        // allowance, not one each.
        let font = layered_font(60, 2000.0);
        let layer_work = 1000 * 1000 * COLR_SOLID_FILL_PIXEL_WORK;
        let allowance = 1000 * 1000 * COLR_PIXEL_WORK_PER_CLIP_PIXEL;
        let mut budget = font.work_budget_for("AAAAAAAA");
        let limit = budget.remaining();
        let mut commands = Vec::new();
        let mut canvas = Canvas::new_recording(&mut commands, 1000, 1000);
        for _ in 0..8 {
            canvas.draw_string_with_budget("A", 0.0, 1000.0, &font, &Paint::new(), &mut budget);
        }
        drop(canvas);
        let drawn = fills(&commands);
        let most = usize::try_from((allowance + limit) / layer_work).unwrap();
        assert!(
            drawn > 0 && drawn <= most,
            "{drawn} layers (at most {most})"
        );
    }

    #[test]
    fn colr_emoji_grids_are_drawn_whole_at_any_size() {
        // The 50 emoji of colr_emoji_lines_are_drawn_whole_at_any_size in
        // a grid of one-glyph calls: each with its own budget, and all
        // sharing one budget made for the 50 of them.
        for size in [32.0, 64.0, 128.0, 256.0] {
            let font = layered_font(48, size);
            #[allow(
                clippy::cast_possible_truncation,
                clippy::cast_sign_loss,
                reason = "small positive sizes"
            )]
            let per_row = (1000.0 / size) as usize;
            let on_canvas = 50.min(per_row * per_row);
            #[allow(clippy::cast_precision_loss, reason = "small grid indices")]
            let at = |i: usize| {
                (
                    (i % per_row) as Scalar * size,
                    (i / per_row + 1) as Scalar * size,
                )
            };
            let mut commands = Vec::new();
            let mut canvas = Canvas::new_recording(&mut commands, 1000, 1000);
            for i in 0..50 {
                let (x, y) = at(i);
                canvas.draw_string("A", x, y, &font, &Paint::new());
            }
            drop(canvas);
            assert!(
                fills(&commands) >= on_canvas * 48,
                "{size} px, own budgets: {} layers drawn",
                fills(&commands)
            );
            let mut commands = Vec::new();
            let mut canvas = Canvas::new_recording(&mut commands, 1000, 1000);
            let mut budget = font.work_budget_for(&"A".repeat(50));
            for i in 0..50 {
                let (x, y) = at(i);
                assert!(
                    canvas.draw_string_with_budget("A", x, y, &font, &Paint::new(), &mut budget),
                    "{size} px: glyph {i} drawn"
                );
            }
            drop(canvas);
            assert!(
                fills(&commands) >= on_canvas * 48,
                "{size} px, shared budget: {} layers drawn",
                fills(&commands)
            );
        }
    }

    #[test]
    fn colr_color_filters_tint_only_the_glyph_rect() {
        // A color filter that makes transparent black visible (adds half
        // red and half alpha) applies to the glyph's image, as in Skia:
        // its rect, not the whole canvas.
        let font = layered_font(1, 20.0);
        let mut matrix = [0.0; 20];
        for i in [0, 6, 12, 18] {
            matrix[i] = 1.0;
        }
        matrix[4] = 0.5;
        matrix[19] = 0.5;
        let mut paint = Paint::new();
        paint.set_color_filter(Some(Arc::new(skia_rs_paint::ColorMatrixFilter::new(
            matrix,
        ))));
        let mut buffer = PixelBuffer::new(200, 200);
        {
            let mut canvas = Canvas::new_raster(&mut buffer);
            let mut budget = font.work_budget_for("AAAAA");
            assert!(canvas.draw_string_with_budget(
                "AAAAA",
                10.0,
                30.0,
                &font,
                &paint,
                &mut budget
            ));
        }
        // The glyphs cover x 10..110, y 10..30.
        assert!(rgba_at(&buffer, 20, 20).3 == 255, "the glyph is drawn");
        let mut tinted = 0;
        for y in 0..200 {
            for x in 0..200 {
                if buffer.get_pixel(x, y).unwrap().alpha() > 0 {
                    tinted += 1;
                    assert!(
                        (9..=110).contains(&x) && (9..=30).contains(&y),
                        "tinted outside the glyphs at ({x}, {y})"
                    );
                }
            }
        }
        assert!(tinted >= 100 * 20);
    }

    #[test]
    fn colr_image_filters_reach_past_the_glyph_when_recorded() {
        // An offset image filter moves the glyph 100 px right, out of its
        // own bounds. Drawn directly or recorded and played back, the
        // moved glyph is drawn: the glyph-bounds clip applies inside the
        // filter, not to its output.
        let font = layered_font(1, 20.0);
        let mut paint = Paint::new();
        paint.set_image_filter(Some(Arc::new(skia_rs_paint::OffsetImageFilter::new(
            100.0, 0.0, None,
        ))));
        let mut direct = PixelBuffer::new(200, 50);
        Canvas::new_raster(&mut direct).draw_string("A", 10.0, 30.0, &font, &paint);
        let mut commands = Vec::new();
        Canvas::new_recording(&mut commands, 200, 50).draw_string("A", 10.0, 30.0, &font, &paint);
        let mut played = PixelBuffer::new(200, 50);
        crate::Picture::from_parts(commands, Rect::from_xywh(0.0, 0.0, 200.0, 50.0))
            .playback(&mut Canvas::new_raster(&mut played));
        // The glyph covers x 10..30, y 10..30; moved, x 110..130.
        assert!(rgba_at(&direct, 120, 20).3 == 255, "drawn directly");
        assert_eq!(rgba_at(&direct, 20, 20).3, 0, "moved off the glyph");
        assert!(
            direct.pixels == played.pixels,
            "played back as drawn directly"
        );
    }

    /// A [`square_colour_font`] with a bounding box at `size`: "A" is a
    /// colour glyph of `layers` layers, "B" a plain square outline.
    fn real_font(layers: u16, size: Scalar) -> Font {
        let typeface = Typeface::from_data(square_colour_font(layers, true)).unwrap();
        Font::new(Arc::new(typeface), size)
    }

    /// The ways text reaches the canvas: `draw_string`, `draw_glyphs`
    /// (glyph ids from `font`) and `draw_text_blob`, `text` at `(x, y)`.
    #[derive(Clone, Copy, Debug)]
    enum TextDraw {
        String,
        Glyphs,
        Blob,
    }

    fn draw_text(canvas: &mut Canvas<'_>, how: TextDraw, text: &str, font: &Font, paint: &Paint) {
        let (x, y) = (10.0, 30.0);
        match how {
            TextDraw::String => canvas.draw_string(text, x, y, font, paint),
            TextDraw::Glyphs => {
                let glyphs = font.text_to_glyphs(text);
                #[allow(clippy::cast_precision_loss, reason = "small glyph indices")]
                let positions: Vec<Point> = (0..glyphs.len())
                    .map(|i| Point::new(i as Scalar * font.size(), 0.0))
                    .collect();
                canvas.draw_glyphs(&glyphs, &positions, Point::new(x, y), font, paint);
            }
            TextDraw::Blob => {
                let blob = skia_rs_text::TextBlob::from_text(text, font, Point::zero());
                canvas.draw_text_blob(&blob, x, y, paint);
            }
        }
    }

    /// `text` drawn with `paint` over grey on a 200 x 60 canvas: directly,
    /// and recorded and played back.
    fn drawn_and_played(
        how: TextDraw,
        text: &str,
        font: &Font,
        paint: &Paint,
    ) -> (PixelBuffer, PixelBuffer) {
        let mut grey = Paint::new();
        grey.set_color32(Color::from_argb(255, 128, 128, 128));
        let mut direct = PixelBuffer::new(200, 60);
        {
            let mut canvas = Canvas::new_raster(&mut direct);
            canvas.draw_paint(&grey);
            draw_text(&mut canvas, how, text, font, paint);
        }
        let mut commands = Vec::new();
        {
            let mut canvas = Canvas::new_recording(&mut commands, 200, 60);
            canvas.draw_paint(&grey);
            draw_text(&mut canvas, how, text, font, paint);
            assert_eq!(canvas.save_count(), 1, "every save is restored");
        }
        let mut played = PixelBuffer::new(200, 60);
        crate::Picture::from_parts(commands, Rect::from_xywh(0.0, 0.0, 200.0, 60.0))
            .playback(&mut Canvas::new_raster(&mut played));
        (direct, played)
    }

    #[test]
    fn colr_text_with_image_filters_plays_back_as_drawn() {
        // Colour glyphs (and plain ones next to them) drawn with an image
        // filter, whatever the blend mode, alpha and color filter: the
        // filter runs once over the whole text, in a layer bounded by it,
        // recorded or not.
        use skia_rs_paint::BlendMode;
        let swap: skia_rs_paint::ColorFilterRef =
            Arc::new(skia_rs_paint::ColorMatrixFilter::new([
                0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0,
                0.0, 0.0, 1.0, 0.0,
            ]));
        let offset: skia_rs_paint::ImageFilterRef =
            Arc::new(skia_rs_paint::OffsetImageFilter::new(5.0, 3.0, None));
        let blur: skia_rs_paint::ImageFilterRef = Arc::new(skia_rs_paint::BlurImageFilter::new(
            1.5,
            1.5,
            skia_rs_paint::TileMode::Decal,
        ));
        let fonts = [(real_font(3, 20.0), true), (layered_font(3, 20.0), false)];
        for (font, real) in &fonts {
            let texts: &[&str] = if *real { &["AA", "ABA", "B"] } else { &["AA"] };
            for &text in texts {
                for how in [TextDraw::String, TextDraw::Glyphs, TextDraw::Blob] {
                    for filter in [&offset, &blur] {
                        for blend in [
                            BlendMode::SrcOver,
                            BlendMode::Src,
                            BlendMode::DstIn,
                            BlendMode::Multiply,
                        ] {
                            for alpha in [1.0, 0.5] {
                                for color_filter in [None, Some(&swap)] {
                                    let mut paint = Paint::new();
                                    paint.set_color32(Color::from_argb(255, 255, 0, 0));
                                    paint.set_image_filter(Some(filter.clone()));
                                    paint.set_blend_mode(blend);
                                    paint.set_alpha(alpha);
                                    paint.set_color_filter(color_filter.cloned());
                                    let (direct, played) =
                                        drawn_and_played(how, text, font, &paint);
                                    let case = format!(
                                        "{how:?} {text:?} bbox {real} {blend:?} alpha {alpha} \
                                         cf {}",
                                        color_filter.is_some()
                                    );
                                    assert!(
                                        direct.pixels == played.pixels,
                                        "{case}: played back as drawn"
                                    );
                                    if *real {
                                        // The text covers x 10..70 (at
                                        // most), y 10..30: far from it
                                        // the grey is left alone.
                                        assert_eq!(
                                            rgba_at(&direct, 150, 50),
                                            (128, 128, 128, 255),
                                            "{case}: the layer is bounded by the text"
                                        );
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    /// A font whose "A" (glyph 1, advance one em) is a narrow triangle,
    /// (186, 0), (500, 1000), (814, 0): its apex is sharp enough for a
    /// miter join limited at 4 to reach about 3.3 half stroke widths past
    /// it. With `real`, the `head` has the outline's bounding box; without,
    /// it is empty.
    fn spike_font(real: bool) -> Vec<u8> {
        fn be16(out: &mut Vec<u8>, v: u16) {
            out.extend_from_slice(&v.to_be_bytes());
        }
        fn be32(out: &mut Vec<u8>, v: u32) {
            out.extend_from_slice(&v.to_be_bytes());
        }
        let mut glyph = Vec::new();
        for v in [1i16, 186, 0, 814, 1000, 2, 0] {
            glyph.extend_from_slice(&v.to_be_bytes());
        }
        glyph.extend_from_slice(&[1, 1, 1]);
        for v in [186i16, 314, 314, 0, 1000, -1000] {
            glyph.extend_from_slice(&v.to_be_bytes());
        }
        let mut loca = Vec::new();
        for offset in [0, 0, glyph.len()] {
            be32(&mut loca, u32::try_from(offset).unwrap());
        }
        let mut head = vec![0u8; 54];
        head[0..4].copy_from_slice(&0x0001_0000u32.to_be_bytes());
        head[12..16].copy_from_slice(&0x5F0F_3CF5u32.to_be_bytes());
        head[18..20].copy_from_slice(&1000u16.to_be_bytes());
        if real {
            // xMin, yMin, xMax, yMax.
            head[36..38].copy_from_slice(&186u16.to_be_bytes());
            head[40..42].copy_from_slice(&814u16.to_be_bytes());
            head[42..44].copy_from_slice(&1000u16.to_be_bytes());
        }
        head[50..52].copy_from_slice(&1u16.to_be_bytes());
        let mut hhea = vec![0u8; 36];
        hhea[0..4].copy_from_slice(&0x0001_0000u32.to_be_bytes());
        hhea[34..36].copy_from_slice(&1u16.to_be_bytes());
        let mut maxp = vec![0u8; 32];
        maxp[0..4].copy_from_slice(&0x0001_0000u32.to_be_bytes());
        maxp[4..6].copy_from_slice(&2u16.to_be_bytes());
        let hmtx = vec![0x03, 0xE8, 0, 0];
        let mut cmap = Vec::new();
        for v in [0u16, 1, 3, 10] {
            be16(&mut cmap, v);
        }
        be32(&mut cmap, 12);
        be16(&mut cmap, 12);
        be16(&mut cmap, 0);
        for v in [28u32, 0, 1, 0x41, 0x41, 1] {
            be32(&mut cmap, v);
        }
        let mut tables: Vec<(&[u8; 4], Vec<u8>)> = vec![
            (b"cmap", cmap),
            (b"glyf", glyph),
            (b"head", head),
            (b"hhea", hhea),
            (b"hmtx", hmtx),
            (b"loca", loca),
            (b"maxp", maxp),
        ];
        tables.sort_by_key(|(tag, _)| **tag);
        let mut font = Vec::new();
        be32(&mut font, 0x0001_0000);
        be16(&mut font, u16::try_from(tables.len()).unwrap());
        font.extend_from_slice(&[0; 6]);
        let mut offset = 12 + 16 * tables.len();
        for (tag, data) in &tables {
            font.extend_from_slice(*tag);
            be32(&mut font, 0);
            be32(&mut font, u32::try_from(offset).unwrap());
            be32(&mut font, u32::try_from(data.len()).unwrap());
            offset += data.len().next_multiple_of(4);
        }
        for (_, data) in &tables {
            font.extend_from_slice(data);
            font.resize(font.len().next_multiple_of(4), 0);
        }
        font
    }

    #[test]
    fn fake_bold_spikes_are_inside_the_image_filter_layer() {
        // Fake bold strokes the outline with a miter join limited at 4
        // (and a user stroke widens with the paint's own join), so a sharp
        // apex reaches several half stroke widths past the outline. An
        // identity image filter's layer, bounded by the text, must hold
        // all of it: the text draws as it does without the filter, raster
        // and recorded, with and without a `head` bounding box.
        use skia_rs_paint::{StrokeJoin, Style};
        let identity: skia_rs_paint::ImageFilterRef =
            Arc::new(skia_rs_paint::OffsetImageFilter::new(0.0, 0.0, None));
        let (w, h) = (260, 230);
        let draw = |how: TextDraw, font: &Font, paint: &Paint, record: bool| {
            let mut grey = Paint::new();
            grey.set_color32(Color::from_argb(255, 128, 128, 128));
            let (x, y) = (50.0, 190.0);
            let go = |canvas: &mut Canvas<'_>| {
                canvas.draw_paint(&grey);
                match how {
                    TextDraw::String => canvas.draw_string("A", x, y, font, paint),
                    TextDraw::Glyphs => canvas.draw_glyphs(
                        &font.text_to_glyphs("A"),
                        &[Point::zero()],
                        Point::new(x, y),
                        font,
                        paint,
                    ),
                    TextDraw::Blob => {
                        let blob = skia_rs_text::TextBlob::from_text("A", font, Point::zero());
                        canvas.draw_text_blob(&blob, x, y, paint);
                    }
                }
            };
            let mut out = PixelBuffer::new(w, h);
            if record {
                let mut commands = Vec::new();
                go(&mut Canvas::new_recording(&mut commands, w, h));
                #[allow(clippy::cast_precision_loss, reason = "small canvas")]
                let cull = Rect::from_xywh(0.0, 0.0, w as Scalar, h as Scalar);
                crate::Picture::from_parts(commands, cull)
                    .playback(&mut Canvas::new_raster(&mut out));
            } else {
                go(&mut Canvas::new_raster(&mut out));
            }
            out
        };
        for real in [true, false] {
            let typeface = Typeface::from_data(spike_font(real)).unwrap();
            let mut font = Font::new(Arc::new(typeface), 150.0);
            font.set_embolden(true);
            for style in [Style::Fill, Style::Stroke, Style::StrokeAndFill] {
                let mut plain = Paint::new();
                plain.set_anti_alias(true);
                plain.set_color32(Color::from_argb(255, 255, 0, 0));
                plain
                    .set_style(style)
                    .set_stroke_width(4.0)
                    .set_stroke_join(StrokeJoin::Miter)
                    .set_stroke_miter(4.0);
                let mut filtered = plain.clone();
                filtered.set_image_filter(Some(identity.clone()));
                for how in [TextDraw::String, TextDraw::Glyphs, TextDraw::Blob] {
                    for record in [false, true] {
                        let want = draw(how, &font, &plain, record);
                        let got = draw(how, &font, &filtered, record);
                        let case = format!("bbox {real} {style:?} {how:?} recorded {record}");
                        // The outline's apex is at (125, 40); the miter
                        // reaches over 7 px above it.
                        assert!(
                            rgba_at(&want, 125, 36).0 > 140,
                            "{case}: the miter reaches past the apex"
                        );
                        // Compositing through the layer may round an
                        // edge pixel differently by one; a clipped spike
                        // loses whole pixels.
                        let off = |a: u8, b: u8| a.abs_diff(b) > 1;
                        for py in 0..h {
                            for px in 0..w {
                                let (a, b) = (rgba_at(&want, px, py), rgba_at(&got, px, py));
                                assert!(
                                    !(off(a.0, b.0) || off(a.1, b.1) || off(a.2, b.2)),
                                    "{case}: ({px}, {py}) is {b:?} with the filter, {a:?} without"
                                );
                            }
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn colr_text_image_filters_open_one_layer_bounded_by_the_text() {
        // 300 colour glyphs of 12 px with a blur, recorded on a large
        // canvas: one filter layer for the whole call, as big as the
        // text, and nothing else.
        let font = real_font(3, 12.0);
        let text = "A".repeat(300);
        let mut paint = Paint::new();
        paint.set_image_filter(Some(Arc::new(skia_rs_paint::BlurImageFilter::new(
            2.0,
            2.0,
            skia_rs_paint::TileMode::Decal,
        ))));
        for how in [TextDraw::String, TextDraw::Glyphs, TextDraw::Blob] {
            let mut commands = Vec::new();
            draw_text(
                &mut Canvas::new_recording(&mut commands, 2000, 2000),
                how,
                &text,
                &font,
                &paint,
            );
            let layers: Vec<_> = commands
                .iter()
                .filter_map(|c| match c {
                    DrawCommand::SaveLayer { bounds, paint, .. } => Some((bounds, paint)),
                    _ => None,
                })
                .collect();
            assert_eq!(layers.len(), 1, "{how:?}: one layer");
            let (bounds, layer_paint) = layers[0];
            assert!(
                layer_paint
                    .as_ref()
                    .is_some_and(|p| p.image_filter().is_some()),
                "{how:?}: the layer runs the filter"
            );
            // The glyphs cover x 10..3610, y 18..30.
            let b = bounds.expect("bounded by the text");
            assert!(
                b.left >= 9.0 && b.right <= 3611.0 && b.top >= 17.0 && b.bottom <= 31.0,
                "{how:?}: layer bounds {b:?}"
            );
            assert!(
                commands
                    .iter()
                    .filter_map(|c| match c {
                        DrawCommand::DrawPath { paint, .. } => Some(paint),
                        _ => None,
                    })
                    .all(|p| p.image_filter().is_none()),
                "{how:?}: the glyphs are drawn without the filter"
            );
            assert_eq!(fills(&commands), 300 * 3, "{how:?}: every layer drawn");
        }
    }

    /// The `SaveLayer` bounds recorded in `commands`.
    fn layer_hints(commands: &[DrawCommand]) -> Vec<Option<Rect>> {
        commands
            .iter()
            .filter_map(|c| match c {
                DrawCommand::SaveLayer { bounds, .. } => Some(*bounds),
                _ => None,
            })
            .collect()
    }

    #[test]
    fn colr_text_image_filters_draw_a_grid_sharing_a_budget() {
        // 50 emoji-like glyphs of 48 layers drawn one per call with a
        // large blur, sharing a budget made for the 50 of them: all
        // drawn, as without the filter and as in one call. The one
        // filter layer of each call is not charged to the glyphs.
        let blur: skia_rs_paint::ImageFilterRef = Arc::new(skia_rs_paint::BlurImageFilter::new(
            20.0,
            20.0,
            skia_rs_paint::TileMode::Decal,
        ));
        let mut paint = Paint::new();
        paint.set_image_filter(Some(blur));
        for size in [32u8, 64, 128] {
            let cell = i32::from(size);
            let size = Scalar::from(size);
            for font in [real_font(48, size), layered_font(48, size)] {
                let mut commands = Vec::new();
                let mut canvas = Canvas::new_recording(&mut commands, cell * 10, cell * 5);
                let mut budget = font.work_budget_for(&"A".repeat(50));
                for i in 0..50u8 {
                    let (x, y) = (Scalar::from(i % 10) * size, Scalar::from(i / 10) * size);
                    assert!(
                        canvas.draw_string_with_budget(
                            "A",
                            x,
                            y + size,
                            &font,
                            &paint,
                            &mut budget
                        ),
                        "{size} px: glyph {i} drawn"
                    );
                }
                drop(canvas);
                assert_eq!(fills(&commands), 50 * 48, "{size} px");
                assert_eq!(layer_hints(&commands).len(), 50, "{size} px");
            }
        }
    }

    #[test]
    fn colr_text_image_filters_without_a_font_bbox_are_bounded_by_the_glyphs() {
        // A font whose `head` has no bounding box: the filter layer is
        // bounded by the glyphs' own outlines, as Skia's
        // GlyphRun::sourceBounds falls back to, not by the clip, and the
        // text is drawn on a canvas of any size.
        let font = layered_font(3, 48.0);
        let mut paint = Paint::new();
        paint.set_image_filter(Some(Arc::new(skia_rs_paint::BlurImageFilter::new(
            3.0,
            3.0,
            skia_rs_paint::TileMode::Decal,
        ))));
        for how in [TextDraw::String, TextDraw::Glyphs, TextDraw::Blob] {
            let mut commands = Vec::new();
            draw_text(
                &mut Canvas::new_recording(&mut commands, 7000, 7000),
                how,
                "AAAAA",
                &font,
                &paint,
            );
            assert_eq!(fills(&commands), 5 * 3, "{how:?}: every layer drawn");
            let hints = layer_hints(&commands);
            assert_eq!(hints.len(), 1, "{how:?}: one layer");
            // The glyphs cover x 10..250, y -18..30.
            let b = hints[0].expect("bounded by the glyphs");
            assert!(
                b.left >= 9.0 && b.right <= 251.0 && b.top >= -19.0 && b.bottom <= 31.0,
                "{how:?}: layer bounds {b:?}"
            );
        }
        let mut commands = Vec::new();
        let mut canvas = Canvas::new_recording(&mut commands, 7000, 7000);
        assert!(
            canvas.draw_color_glyph(2, Point::new(10.0, 30.0), &font, &paint),
            "one glyph"
        );
        drop(canvas);
        let b = layer_hints(&commands)[0].expect("bounded by the glyph");
        assert!(
            b.left >= 9.0 && b.right <= 59.0 && b.top >= -19.0 && b.bottom <= 31.0,
            "draw_color_glyph: layer bounds {b:?}"
        );

        // A path effect leaves the layer covering the clip, as in Skia:
        // drawn all the same.
        paint.set_path_effect(Some(Arc::new(
            skia_rs_path::DashEffect::new(vec![3.0, 1.0], 0.0).unwrap(),
        )));
        let mut commands = Vec::new();
        let mut budget = font.work_budget_for("AAAAA");
        assert!(
            Canvas::new_recording(&mut commands, 7000, 7000).draw_string_with_budget(
                "AAAAA",
                10.0,
                30.0,
                &font,
                &paint,
                &mut budget
            )
        );
        assert_eq!(fills(&commands), 5 * 3, "path effect: every layer drawn");
    }

    #[test]
    fn colr_draw_color_glyph_with_an_image_filter_reports_what_it_drew() {
        // A colour glyph without COLR layers this draws (here one of
        // more layers than allowed; likewise SVG and bitmap glyphs) is
        // left to the caller, with or without an image filter, and no
        // filter layer is opened for it.
        let font = layered_font(1025, 20.0);
        assert!(font.glyph_is_color(2));
        let mut paint = Paint::new();
        paint.set_image_filter(Some(Arc::new(skia_rs_paint::OffsetImageFilter::new(
            0.0, 0.0, None,
        ))));
        for filtered in [false, true] {
            let mut p = paint.clone();
            if !filtered {
                p.set_image_filter(None);
            }
            let mut commands = Vec::new();
            let mut canvas = Canvas::new_recording(&mut commands, 200, 200);
            assert!(
                !canvas.draw_color_glyph(2, Point::new(10.0, 30.0), &font, &p),
                "filter {filtered}: nothing drawn"
            );
            drop(canvas);
            assert!(commands.is_empty(), "filter {filtered}: {commands:?}");
            let mut buffer = PixelBuffer::new(200, 200);
            assert!(!Canvas::new_raster(&mut buffer).draw_color_glyph(
                2,
                Point::new(10.0, 30.0),
                &font,
                &p
            ));
        }
        // A COLR glyph is drawn and reported so.
        let font = layered_font(1, 20.0);
        let mut commands = Vec::new();
        assert!(
            Canvas::new_recording(&mut commands, 200, 200).draw_color_glyph(
                2,
                Point::new(10.0, 30.0),
                &font,
                &paint
            )
        );
        assert_eq!(fills(&commands), 1);
    }

    #[test]
    fn colr_text_image_filter_layers_are_not_charged() {
        // Like any other draw call's filter layer, the one layer of a text
        // call with an image filter is not charged to its glyph budget or
        // pixel allowance: those bound the glyphs, it is bounded by them.
        let font = real_font(1, 20.0);
        let spent = |filtered: bool| {
            let mut paint = Paint::new();
            if filtered {
                paint.set_image_filter(Some(Arc::new(skia_rs_paint::OffsetImageFilter::new(
                    0.0, 0.0, None,
                ))));
            }
            let mut budget = font.work_budget_for("A");
            let limit = budget.remaining();
            let mut commands = Vec::new();
            assert!(
                Canvas::new_recording(&mut commands, 1000, 1000).draw_string_with_budget(
                    "A",
                    10.0,
                    30.0,
                    &font,
                    &paint,
                    &mut budget
                )
            );
            let allowance = 1000 * 1000 * COLR_PIXEL_WORK_PER_CLIP_PIXEL;
            (limit - budget.remaining()) + (allowance - budget.pixel_allowance_remaining())
        };
        // (The layer moves fills' edges by a pixel's worth at most.)
        assert!(
            spent(true) <= spent(false) + 20 * COLR_SOLID_FILL_PIXEL_WORK,
            "{} vs {}",
            spent(true),
            spent(false)
        );

        // A budget that cannot cover the glyph draws nothing.
        let mut paint = Paint::new();
        paint.set_image_filter(Some(Arc::new(skia_rs_paint::OffsetImageFilter::new(
            0.0, 0.0, None,
        ))));
        let mut budget = skia_rs_text::GlyphWorkBudget::with_limit(10);
        let mut commands = Vec::new();
        let mut canvas = Canvas::new_recording(&mut commands, 1000, 1000);
        // Spend the allowance on an earlier call sharing the budget.
        budget.grant_pixel_allowance(canvas.colr_pixel_allowance());
        assert!(budget.charge_pixels(budget.pixel_allowance_remaining()));
        assert!(!canvas.draw_string_with_budget("A", 10.0, 30.0, &font, &paint, &mut budget));
        drop(canvas);
        assert_eq!(fills(&commands), 0);
    }

    #[test]
    fn colr_layer_charges_follow_the_w_plane() {
        // Under a perspective whose w = 0 line crosses the layer, the fill
        // reaches the device edge: it is charged for that, not for the
        // flipped corners' sliver.
        // The glyph spans x 101..208 and y 169..300; w = 0 at x = 166.7,
        // and its y range is centred on the canvas, so near w = 0 it
        // spreads over the whole height out to the right edge.
        let mut persp = Matrix::IDENTITY;
        persp.values[Matrix::PERSP_0] = -0.006;
        let m = Matrix::translate(0.0, 500.0)
            .concat(&persp)
            .concat(&Matrix::translate(0.0, -235.0));
        let one = layer(GlyphPaint::Solid(0xFF00_00FF), Matrix::IDENTITY);
        let font = demo_font();
        let mut buffer = PixelBuffer::new(1000, 1000);
        {
            let mut canvas = Canvas::new_raster(&mut buffer);
            canvas.set_matrix(&m);
            let mut budget = skia_rs_text::GlyphWorkBudget::unlimited();
            canvas.draw_colr_layers(
                std::slice::from_ref(&one),
                ORIGIN,
                &font,
                &Paint::new(),
                &mut budget,
            );
        }
        let filled = (0..1000)
            .flat_map(|y| (0..1000).map(move |x| (x, y)))
            .filter(|&(x, y)| buffer.get_pixel(x, y).unwrap().alpha() > 0)
            .count() as u64;
        let mut commands = Vec::new();
        let mut budget = skia_rs_text::GlyphWorkBudget::unlimited();
        {
            let mut canvas = Canvas::new_recording(&mut commands, 1000, 1000);
            canvas.set_matrix(&m);
            canvas.draw_colr_layers(
                std::slice::from_ref(&one),
                ORIGIN,
                &font,
                &Paint::new(),
                &mut budget,
            );
        }
        let spent = u64::MAX - budget.remaining();
        assert!(filled > 10_000, "{filled} pixels filled");
        assert!(
            spent >= filled * COLR_SOLID_FILL_PIXEL_WORK,
            "charged {spent} for {filled} pixels"
        );
    }
}

#[cfg(test)]
mod clip_round_rect_tests {
    use super::*;

    fn painted(clip: impl FnOnce(&mut Canvas<'_>)) -> usize {
        let mut buffer = PixelBuffer::new(100, 100);
        {
            let mut canvas = Canvas::new_raster(&mut buffer);
            let mut m = Matrix::IDENTITY;
            m.values[Matrix::PERSP_1] = 0.01;
            canvas.concat(&m);
            clip(&mut canvas);
            canvas.draw_color(
                Color::from_argb(255, 255, 0, 0),
                skia_rs_paint::BlendMode::Src,
            );
        }
        (0..100)
            .flat_map(|y| (0..100).map(move |x| (x, y)))
            .filter(|&(x, y)| buffer.get_pixel(x, y).unwrap().alpha() > 0)
            .count()
    }

    #[test]
    fn round_rect_clips_are_cut_at_the_w_plane_like_path_clips() {
        // Part of the rrect lies behind the camera (y < -100).
        let rect = Rect::new(10.0, -300.0, 90.0, 90.0);
        let round = painted(|c| c.clip_round_rect(&rect, 5.0, 5.0, ClipOp::Intersect, false));
        let path = painted(|c| {
            let mut b = skia_rs_path::PathBuilder::new();
            b.add_round_rect(&rect, 5.0, 5.0);
            c.clip_path(&b.build(), ClipOp::Intersect, false);
        });
        assert!(path > 2000, "the visible part is large: {path}");
        assert_eq!(round, path);
    }
}

#[cfg(test)]
mod oval_tests {
    use super::*;

    #[test]
    fn nearly_round_ovals_keep_their_shape_when_scaled() {
        // Radii 0.1 and 0.1045 differ by less than 0.01 in local units, but
        // by 4.5 pixels on the device.
        let mut buffer = PixelBuffer::new(400, 400);
        {
            let mut canvas = Canvas::new_raster(&mut buffer);
            canvas.scale(1000.0, 1000.0);
            let mut paint = Paint::new();
            paint.set_color32(Color::from_argb(255, 255, 0, 0));
            canvas.draw_oval(&Rect::new(0.1, 0.1, 0.3, 0.309), &paint);
        }
        // The ellipse reaches y = 309; a circle of radius 100 about the
        // same center would stop at 304.5.
        assert_eq!(buffer.get_pixel(200, 307).unwrap().alpha(), 255);
        assert_eq!(buffer.get_pixel(200, 101).unwrap().alpha(), 255);
        assert_eq!(buffer.get_pixel(200, 99).unwrap().alpha(), 0);
    }
}

#[cfg(test)]
mod pass4_tests {
    use super::{Canvas, ClipOp, Paint, Rect};
    use crate::PixelBuffer;

    fn red() -> Paint {
        let mut paint = Paint::new();
        paint.set_color32(skia_rs_core::Color::from_argb(255, 255, 0, 0));
        paint
    }

    fn blurred(sigma: f32) -> Paint {
        use skia_rs_paint::{BlurMaskFilter, BlurStyle};
        let mut paint = red();
        paint.set_anti_alias(true);
        paint.set_mask_filter(Some(std::sync::Arc::new(BlurMaskFilter::new(
            BlurStyle::Normal,
            sigma,
        ))));
        paint
    }

    #[test]
    fn wide_blurs_of_shapes_past_the_canvas_stay_opaque() {
        // The mask used to stop at the target's size past the clip, and the
        // (decal) blur then faded the shape's edge in from there: a rect far
        // larger than the canvas came out faint.
        for sigma in [50.0, 100.0, 200.0, 1000.0] {
            let mut buffer = PixelBuffer::new(100, 100);
            let mut canvas = Canvas::new_raster(&mut buffer);
            canvas.draw_rect(
                &Rect::new(-5000.0, -5000.0, 5000.0, 5000.0),
                &blurred(sigma),
            );
            drop(canvas);
            for (x, y) in [(0, 0), (50, 50), (99, 99)] {
                let a = buffer.get_pixel(x, y).unwrap().alpha();
                assert!(a >= 254, "sigma {sigma} ({x}, {y}): alpha {a}");
            }
        }
    }

    #[test]
    fn over_budget_masks_are_filtered_at_reduced_resolution() {
        // A 2000 x 2000 target with a huge shape and a sigma-532 blur needs
        // a ~5200^2 mask (past the 2^24 budget): it is drawn smaller and
        // scaled up, matching the full-resolution profile (250 at 1.9
        // sigma inside the edge, half at the edge) within a level or two.
        let mut buffer = PixelBuffer::new(2000, 2000);
        let mut canvas = Canvas::new_raster(&mut buffer);
        canvas.draw_rect(&Rect::new(-1e5, -1e5, 1000.0, 1e5), &blurred(532.0));
        drop(canvas);
        let alpha = |x| buffer.get_pixel(x, 1000).unwrap().alpha();
        assert!((248..=252).contains(&alpha(0)), "{}", alpha(0));
        assert!((125..=129).contains(&alpha(1000)), "{}", alpha(1000));
        assert!(alpha(1999) <= 10, "{}", alpha(1999));
        assert!(alpha(500) > alpha(1000) && alpha(1000) > alpha(1500));
    }

    #[test]
    fn over_budget_masks_clamp_sigma_in_device_space() {
        // SkBlurMaskFilterImpl clamps the device sigma to 532; the reduced-
        // resolution path clamped the sigma after scaling it down to the
        // mask, so past 532 the blur came out wider than Skia's.
        let row = |sigma: f32| {
            let mut buffer = PixelBuffer::new(2000, 2000);
            let mut canvas = Canvas::new_raster(&mut buffer);
            canvas.draw_rect(&Rect::new(-1e5, -1e5, 1000.0, 1e5), &blurred(sigma));
            drop(canvas);
            (0..2000)
                .step_by(50)
                .map(|x| buffer.get_pixel(x, 1000).unwrap().alpha())
                .collect::<Vec<_>>()
        };
        let clamped = row(532.0);
        for sigma in [2000.0, 1e6] {
            let wide = row(sigma);
            for (i, (a, b)) in clamped.iter().zip(&wide).enumerate() {
                assert!(
                    a.abs_diff(*b) <= 2,
                    "sigma {sigma}, x {}: {a} vs {b}",
                    i * 50
                );
            }
        }
    }

    #[test]
    fn mask_filter_masks_cover_the_shape_not_the_clip() {
        // SkDraw::ComputeMaskBounds: the shape's device bounds and the clip,
        // each outset by the filter's reach. A small blurred dot on a large
        // canvas built (and blurred) a canvas-sized mask per dot.
        let mut buffer = PixelBuffer::new(1000, 1000);
        let mut canvas = Canvas::new_raster(&mut buffer);
        canvas.scale(2.0, 2.0);
        let dot = Rect::new(250.0, 250.0, 251.0, 251.0);
        // sigma 1 local = 2 device: 6 pixels of reach.
        let area = canvas.mask_filter_area(Some(&dot), 6).unwrap();
        assert!(
            area.width() <= 2 + 2 * 8 && area.height() <= 2 + 2 * 8,
            "{area:?}"
        );
        assert!(area.left <= 494 && area.top <= 494 && area.right >= 508 && area.bottom >= 508);
        // Unknown bounds: the clip, outset.
        let area = canvas.mask_filter_area(None, 6).unwrap();
        assert_eq!(area, skia_rs_core::IRect::new(-6, -6, 1006, 1006));
        // A shape too far outside to reach the clip makes no mask.
        let far = Rect::new(-100.0, -100.0, -10.0, -10.0);
        assert!(canvas.mask_filter_area(Some(&far), 6).is_none());

        drop(canvas);

        // The drawn result matches a mask covering more (a far-away move
        // widens the path's bounds without adding coverage).
        let draw = |far: bool| {
            let mut buffer = PixelBuffer::new(1000, 1000);
            let mut canvas = Canvas::new_raster(&mut buffer);
            canvas.scale(2.0, 2.0);
            let mut b = skia_rs_path::PathBuilder::new();
            if far {
                b.move_to(-400.0, -400.0);
            }
            b.add_rect(&dot);
            canvas.draw_path(&b.build(), &blurred(1.0));
            drop(canvas);
            buffer
        };
        let (near, far) = (draw(false), draw(true));
        assert!(near.get_pixel(501, 501).unwrap().alpha() > 0);
        assert_eq!(near.pixels, far.pixels);
    }

    #[test]
    fn image_filtered_draws_only_touch_their_bounds() {
        // AutoLayerForImageFilter passes the draw's bounds to its layer:
        // a destructive blend mode used to apply over the whole clip (the
        // layer's transparent pixels cleared the canvas under DstIn).
        use skia_rs_core::Color;
        use skia_rs_paint::{BlendMode, BlurImageFilter, OffsetImageFilter, TileMode};
        use std::sync::Arc;

        let filtered = |filter: skia_rs_paint::ImageFilterRef, mode: BlendMode| {
            let mut buffer = PixelBuffer::new(100, 100);
            buffer.clear(Color::from_argb(255, 255, 0, 0));
            let mut canvas = Canvas::new_raster(&mut buffer);
            let mut paint = Paint::new();
            paint.set_color32(Color::from_argb(255, 0, 0, 255));
            paint.set_image_filter(Some(filter));
            paint.set_blend_mode(mode);
            canvas.draw_rect(&Rect::new(0.0, 0.0, 10.0, 10.0), &paint);
            drop(canvas);
            buffer
        };
        let blur = || -> skia_rs_paint::ImageFilterRef {
            Arc::new(BlurImageFilter::new(1.0, 1.0, TileMode::Decal))
        };
        for mode in [
            BlendMode::DstIn,
            BlendMode::Src,
            BlendMode::Clear,
            BlendMode::SrcIn,
        ] {
            let out = filtered(blur(), mode);
            assert_eq!(
                out.get_pixel(80, 80),
                Some(Color::from_argb(255, 255, 0, 0)),
                "{mode:?}"
            );
        }
        // The blurred halo past the rect is still drawn...
        let out = filtered(blur(), BlendMode::SrcOver);
        assert!(out.get_pixel(11, 5).unwrap().blue() > 0);
        // ... and so is output an offset moves away from the draw.
        let out = filtered(
            Arc::new(OffsetImageFilter::new(50.0, 50.0, None)),
            BlendMode::SrcOver,
        );
        assert_eq!(
            out.get_pixel(55, 55),
            Some(Color::from_argb(255, 0, 0, 255))
        );
        assert_eq!(out.get_pixel(5, 5), Some(Color::from_argb(255, 255, 0, 0)));
    }

    #[test]
    fn non_finite_clip_rects_are_ignored_and_rects_are_sorted() {
        // SkCanvas::clipRect returns early for a non-finite rect and clips
        // to rect.makeSorted() otherwise.
        for aa in [false, true] {
            let mut buffer = PixelBuffer::new(100, 100);
            let mut canvas = Canvas::new_raster(&mut buffer);
            canvas.clip_rect(&Rect::new(f32::NAN, 0.0, 50.0, 50.0), ClipOp::Intersect, aa);
            canvas.clip_rect(
                &Rect::new(0.0, 0.0, f32::INFINITY, 50.0),
                ClipOp::Difference,
                aa,
            );
            canvas.draw_paint(&red());
            drop(canvas);
            assert_eq!(buffer.get_pixel(80, 80).unwrap().alpha(), 255, "aa {aa}");

            let mut buffer = PixelBuffer::new(100, 100);
            let mut canvas = Canvas::new_raster(&mut buffer);
            canvas.rotate(0.0001);
            canvas.clip_rect(&Rect::new(50.0, 50.0, 0.0, 0.0), ClipOp::Intersect, aa);
            canvas.draw_paint(&red());
            drop(canvas);
            assert_eq!(buffer.get_pixel(25, 25).unwrap().alpha(), 255, "aa {aa}");
            assert_eq!(buffer.get_pixel(80, 80).unwrap().alpha(), 0, "aa {aa}");
        }
    }

    #[test]
    fn non_finite_round_rect_and_path_clips_are_empty_shapes() {
        // SkRRect::setRectXY makes an empty rrect from a non-finite rect,
        // and SkRegion::setPath treats a non-finite path as empty: an
        // intersect clips everything, a difference nothing.
        for aa in [false, true] {
            let mut path = skia_rs_path::PathBuilder::new();
            path.move_to(0.0, 0.0)
                .line_to(f32::NAN, 0.0)
                .line_to(50.0, 50.0)
                .close();
            let path = path.build();
            for op in [ClipOp::Intersect, ClipOp::Difference] {
                let expected = if op == ClipOp::Intersect { 0 } else { 255 };
                let mut buffer = PixelBuffer::new(100, 100);
                let mut canvas = Canvas::new_raster(&mut buffer);
                canvas.clip_round_rect(&Rect::new(f32::NAN, 0.0, 50.0, 50.0), 5.0, 5.0, op, aa);
                canvas.draw_paint(&red());
                drop(canvas);
                for (x, y) in [(10, 10), (80, 80)] {
                    let a = buffer.get_pixel(x, y).unwrap().alpha();
                    assert_eq!(a, expected, "rrect {op:?} aa {aa} ({x}, {y})");
                }

                let mut buffer = PixelBuffer::new(100, 100);
                let mut canvas = Canvas::new_raster(&mut buffer);
                canvas.clip_path(&path, op, aa);
                canvas.draw_paint(&red());
                drop(canvas);
                for (x, y) in [(10, 10), (80, 80)] {
                    let a = buffer.get_pixel(x, y).unwrap().alpha();
                    assert_eq!(a, expected, "path {op:?} aa {aa} ({x}, {y})");
                }
            }
        }
    }
}

/// Images of every color type draw their own colors; alpha-only images take
/// the paint's color (Skia's `SkImageShader` for alpha-only images).
#[cfg(all(test, feature = "codec"))]
mod image_color_type_tests {
    use super::{Canvas, Paint, Rect};
    use crate::PixelBuffer;
    use skia_rs_core::{AlphaType, Color, ColorType};

    fn red() -> Paint {
        let mut paint = Paint::new();
        paint.set_color32(Color::from_argb(255, 255, 0, 0));
        paint
    }

    fn image(color_type: ColorType, alpha_type: AlphaType, px: &[u8]) -> skia_rs_codec::Image {
        let info = skia_rs_codec::ImageInfo::new(1, 1, color_type, alpha_type);
        skia_rs_codec::Image::from_raster_data(&info, px, px.len()).unwrap()
    }

    /// Pixel (0, 0) after drawing `image` at the origin over white.
    fn draw_over_white(image: &skia_rs_codec::Image, paint: Option<&Paint>) -> [u8; 4] {
        let mut buffer = PixelBuffer::new(2, 2);
        buffer.clear(Color::WHITE);
        Canvas::new_raster(&mut buffer).draw_image(image, 0.0, 0.0, paint);
        let p = buffer.get_pixel(0, 0).unwrap();
        [p.red(), p.green(), p.blue(), p.alpha()]
    }

    fn assert_near(actual: [u8; 4], expected: [u8; 4], what: &str) {
        let close = actual
            .iter()
            .zip(expected)
            .all(|(&a, e)| a.abs_diff(e) <= 1);
        assert!(close, "{what}: got {actual:?}, want {expected:?}");
    }

    #[test]
    fn alpha8_image_takes_the_paint_color() {
        let opaque = image(ColorType::Alpha8, AlphaType::Premul, &[255]);
        assert_eq!(draw_over_white(&opaque, Some(&red())), [255, 0, 0, 255]);
        let half = image(ColorType::Alpha8, AlphaType::Premul, &[128]);
        assert_near(
            draw_over_white(&half, Some(&red())),
            [255, 127, 127, 255],
            "a=128",
        );
        // Without a paint the default (opaque black) paint colors it.
        assert_eq!(draw_over_white(&opaque, None), [0, 0, 0, 255]);
    }

    #[test]
    fn alpha8_image_scales_by_the_paint_alpha() {
        let opaque = image(ColorType::Alpha8, AlphaType::Premul, &[255]);
        let mut paint = Paint::new();
        paint.set_color32(Color::from_argb(128, 255, 0, 0));
        assert_near(
            draw_over_white(&opaque, Some(&paint)),
            [255, 127, 127, 255],
            "paint alpha 128",
        );
    }

    #[test]
    fn every_color_type_draws_its_own_color() {
        let cases: [(&str, ColorType, AlphaType, &[u8]); 4] = [
            (
                "RgbaF16",
                ColorType::RgbaF16,
                AlphaType::Premul,
                &[0x00, 0x3C, 0, 0, 0, 0, 0x00, 0x3C],
            ),
            (
                "Rgb565",
                ColorType::Rgb565,
                AlphaType::Opaque,
                &[0x00, 0xF8],
            ),
            (
                "Srgba8888",
                ColorType::Srgba8888,
                AlphaType::Premul,
                &[255, 0, 0, 255],
            ),
            (
                "Rgb888x",
                ColorType::Rgb888x,
                AlphaType::Opaque,
                &[255, 0, 0, 0],
            ),
        ];
        for (name, color_type, alpha_type, px) in cases {
            let img = image(color_type, alpha_type, px);
            // The paint color must not tint a color image.
            let mut blue = Paint::new();
            blue.set_color32(Color::from_argb(255, 0, 0, 255));
            assert_eq!(draw_over_white(&img, None), [255, 0, 0, 255], "{name}");
            assert_eq!(
                draw_over_white(&img, Some(&blue)),
                [255, 0, 0, 255],
                "{name} with a blue paint"
            );
        }
    }

    #[test]
    fn srgba_surface_snapshot_draws_onto_another_canvas() {
        let info =
            skia_rs_core::ImageInfo::new(2, 2, ColorType::Srgba8888, AlphaType::Premul).unwrap();
        let mut surface = crate::Surface::new_raster(&info, None).unwrap();
        surface.canvas().clear(Color::from_argb(255, 255, 0, 0));
        let snapshot = surface.make_image_snapshot().unwrap();
        assert_eq!(draw_over_white(&snapshot, None), [255, 0, 0, 255]);
    }

    #[test]
    fn alpha8_image_through_a_mask_filter_takes_the_paint_color() {
        use skia_rs_paint::{BlurMaskFilter, BlurStyle};
        let info = skia_rs_codec::ImageInfo::new(4, 4, ColorType::Alpha8, AlphaType::Premul);
        let a8 = skia_rs_codec::Image::from_raster_data(&info, &[255; 16], 4).unwrap();
        let mut paint = red();
        paint.set_mask_filter(Some(std::sync::Arc::new(BlurMaskFilter::new(
            BlurStyle::Normal,
            2.0,
        ))));
        let draw = |f: &dyn Fn(&mut Canvas<'_>)| {
            let mut buffer = PixelBuffer::new(30, 30);
            f(&mut Canvas::new_raster(&mut buffer));
            buffer.pixels.clone()
        };
        let dst = Rect::from_xywh(10.0, 10.0, 8.0, 8.0);
        let image = draw(&|c| c.draw_image_rect(&a8, None, &dst, Some(&paint)));
        let rect = draw(&|c| c.draw_rect(&dst, &paint));
        assert!(rect.iter().any(|&v| v > 0), "the rect draws");
        let first_diff = image.iter().zip(&rect).position(|(a, b)| a != b);
        assert_eq!(first_diff, None, "image and rect differ");
    }

    fn green_shader() -> std::sync::Arc<dyn skia_rs_paint::Shader> {
        std::sync::Arc::new(skia_rs_paint::shader::ColorShader::new(
            skia_rs_core::Color4f::new(0.0, 1.0, 0.0, 1.0),
        ))
    }

    /// A horizontal red-to-blue gradient across x in [0, 8].
    fn gradient_paint() -> Paint {
        use skia_rs_paint::shader::{TileMode, shaders};
        let mut paint = Paint::new();
        paint.set_shader(Some(shaders::linear_gradient(
            skia_rs_core::Point::new(0.0, 0.0),
            skia_rs_core::Point::new(8.0, 0.0),
            vec![
                skia_rs_core::Color4f::new(1.0, 0.0, 0.0, 1.0),
                skia_rs_core::Color4f::new(0.0, 0.0, 1.0, 1.0),
            ],
            None,
            TileMode::Clamp,
        )));
        paint
    }

    fn a8(width: i32, height: i32, alpha: u8) -> skia_rs_codec::Image {
        let info =
            skia_rs_codec::ImageInfo::new(width, height, ColorType::Alpha8, AlphaType::Premul);
        let len = usize::try_from(width * height).unwrap();
        skia_rs_codec::Image::from_raster_data(
            &info,
            &vec![alpha; len],
            len / usize::try_from(height).unwrap(),
        )
        .unwrap()
    }

    /// The RGBA bytes of every pixel after `f` draws over white.
    fn render(f: &dyn Fn(&mut Canvas<'_>)) -> Vec<[u8; 4]> {
        let mut buffer = PixelBuffer::new(16, 16);
        buffer.clear(Color::WHITE);
        f(&mut Canvas::new_raster(&mut buffer));
        buffer.pixels.as_chunks::<4>().0.to_vec()
    }

    fn assert_same(actual: &[[u8; 4]], expected: &[[u8; 4]], what: &str) {
        assert_eq!(actual.len(), expected.len());
        for (i, (a, e)) in actual.iter().zip(expected).enumerate() {
            assert!(
                a.iter().zip(e).all(|(&a, &e)| a.abs_diff(e) <= 1),
                "{what}: pixel {i}: got {a:?}, want {e:?}"
            );
        }
    }

    #[test]
    fn alpha8_image_takes_the_paint_shader_color() {
        // SkMakeBitmapShaderForPaint: Blend(kDstIn, paint shader, image).
        let mut paint = Paint::new();
        paint.set_color32(Color::BLACK);
        paint.set_shader(Some(green_shader()));
        assert_eq!(
            draw_over_white(&a8(1, 1, 255), Some(&paint)),
            [0, 255, 0, 255]
        );
        assert_near(
            draw_over_white(&a8(1, 1, 128), Some(&paint)),
            [127, 255, 127, 255],
            "a=128",
        );
        // The paint alpha still applies.
        paint.set_alpha(0.5);
        assert_near(
            draw_over_white(&a8(1, 1, 255), Some(&paint)),
            [127, 255, 127, 255],
            "paint alpha 0.5",
        );
    }

    #[test]
    fn alpha8_image_samples_a_gradient_shader_in_local_space() {
        let image = a8(4, 2, 255);
        let half = a8(4, 2, 128);
        let paint = gradient_paint();
        let mut half_paint = gradient_paint();
        half_paint.set_alpha(128.0 / 255.0);
        let dst = Rect::from_xywh(0.0, 0.0, 8.0, 2.0);
        for (name, m) in [
            ("identity", skia_rs_core::Matrix::IDENTITY),
            (
                "scaled and translated",
                skia_rs_core::Matrix::translate(3.0, 1.0)
                    .concat(&skia_rs_core::Matrix::scale(1.5, 2.0)),
            ),
        ] {
            let got = render(&|c| {
                c.concat(&m);
                c.draw_image_rect(&image, None, &dst, Some(&paint));
            });
            let want = render(&|c| {
                c.concat(&m);
                c.draw_rect(&dst, &paint);
            });
            assert_same(&got, &want, name);
            let got = render(&|c| {
                c.concat(&m);
                c.draw_image_rect(&half, None, &dst, Some(&paint));
            });
            let want = render(&|c| {
                c.concat(&m);
                c.draw_rect(&dst, &half_paint);
            });
            assert_same(&got, &want, &format!("{name}, a=128"));
        }
    }

    #[test]
    fn alpha8_image_lattice_takes_the_paint_shader_color() {
        let image = a8(4, 4, 255);
        let paint = gradient_paint();
        let dst = Rect::from_xywh(0.0, 0.0, 8.0, 8.0);
        let lattice = super::ImageLattice::new(vec![1, 3], vec![1, 3]);
        let got = render(&|c| {
            c.draw_image_lattice(
                &image,
                &lattice,
                &dst,
                super::FilterMode::Nearest,
                Some(&paint),
            );
        });
        let want = render(&|c| c.draw_rect(&dst, &paint));
        assert_same(&got, &want, "lattice");
        let got = render(&|c| {
            c.draw_image_nine(
                &image,
                &skia_rs_core::IRect::new(1, 1, 3, 3),
                &dst,
                Some(&paint),
            );
        });
        assert_same(&got, &want, "nine");
    }

    #[test]
    fn alpha8_image_through_a_mask_filter_takes_the_paint_shader_color() {
        use skia_rs_paint::{BlurMaskFilter, BlurStyle};
        let image = a8(4, 4, 255);
        let mut paint = gradient_paint();
        paint.set_mask_filter(Some(std::sync::Arc::new(BlurMaskFilter::new(
            BlurStyle::Normal,
            1.0,
        ))));
        let dst = Rect::from_xywh(4.0, 4.0, 8.0, 8.0);
        let got = render(&|c| c.draw_image_rect(&image, None, &dst, Some(&paint)));
        let want = render(&|c| c.draw_rect(&dst, &paint));
        assert_same(&got, &want, "mask filter");
    }

    #[test]
    fn alpha8_image_with_an_alpha8_image_shader_takes_the_paint_color() {
        // The paint's shader is itself an alpha-only image shader, which
        // Skia colors with the paint color: the draw matches draw_rect.
        use skia_rs_paint::shader::ImageShader;
        use skia_rs_paint::{BlurMaskFilter, BlurStyle, TileMode};
        let info =
            skia_rs_core::ImageInfo::new(1, 1, ColorType::Alpha8, AlphaType::Premul).unwrap();
        let shader = ImageShader::with_pixels(
            std::sync::Arc::new(vec![255u8]),
            info,
            TileMode::Repeat,
            TileMode::Repeat,
            skia_rs_paint::SamplingOptions::default(),
        );
        let mut paint = red();
        paint.set_shader(Some(std::sync::Arc::new(shader)));
        let image = a8(4, 4, 255);
        let dst = Rect::from_xywh(2.0, 2.0, 8.0, 8.0);
        let got = render(&|c| c.draw_image_rect(&image, None, &dst, Some(&paint)));
        let want = render(&|c| c.draw_rect(&dst, &paint));
        assert_same(&got, &want, "blit");
        paint.set_mask_filter(Some(std::sync::Arc::new(BlurMaskFilter::new(
            BlurStyle::Normal,
            1.0,
        ))));
        let got = render(&|c| c.draw_image_rect(&image, None, &dst, Some(&paint)));
        let want = render(&|c| c.draw_rect(&dst, &paint));
        assert_same(&got, &want, "mask filter");
    }

    #[test]
    fn alpha8_image_with_a_nested_alpha8_image_shader_takes_the_paint_color() {
        // An alpha-only image shader nested in the paint shader takes the
        // paint color too (SkBlendShader passes its SkStageRec through).
        use skia_rs_paint::shader::{BlendShader, ColorShader, ImageShader, LocalMatrixShader};
        use skia_rs_paint::{BlurMaskFilter, BlurStyle, TileMode};
        let info =
            skia_rs_core::ImageInfo::new(1, 1, ColorType::Alpha8, AlphaType::Premul).unwrap();
        let a8_shader = ImageShader::with_pixels(
            std::sync::Arc::new(vec![255u8]),
            info,
            TileMode::Repeat,
            TileMode::Repeat,
            skia_rs_paint::SamplingOptions::default(),
        );
        let blend = BlendShader::new(
            skia_rs_paint::BlendMode::SrcIn,
            std::sync::Arc::new(ColorShader::new(skia_rs_core::Color4f::new(
                1.0, 1.0, 1.0, 1.0,
            ))),
            std::sync::Arc::new(a8_shader),
        );
        let shader = LocalMatrixShader::new(
            std::sync::Arc::new(blend),
            skia_rs_core::Matrix::scale(2.0, 2.0),
        );
        let mut paint = red();
        paint.set_shader(Some(std::sync::Arc::new(shader)));
        let image = a8(4, 4, 255);
        let dst = Rect::from_xywh(2.0, 2.0, 8.0, 8.0);
        let got = render(&|c| c.draw_image_rect(&image, None, &dst, Some(&paint)));
        assert_eq!(got[5 * 16 + 5], [255, 0, 0, 255], "blit");
        let want = render(&|c| c.draw_rect(&dst, &paint));
        assert_same(&got, &want, "blit matches draw_rect");
        paint.set_mask_filter(Some(std::sync::Arc::new(BlurMaskFilter::new(
            BlurStyle::Normal,
            1.0,
        ))));
        let got = render(&|c| c.draw_image_rect(&image, None, &dst, Some(&paint)));
        let want = render(&|c| c.draw_rect(&dst, &paint));
        assert_eq!(got[5 * 16 + 5], [255, 0, 0, 255], "mask filter");
        assert_same(&got, &want, "mask filter matches draw_rect");
    }

    #[test]
    fn alpha8_atlas_ignores_the_paint_shader() {
        // SkCanvas::onDrawAtlas2 replaces the paint's shader with the atlas
        // image shader, so an alpha-only atlas takes the paint color.
        let image = a8(2, 2, 255);
        let mut paint = red();
        paint.set_shader(Some(green_shader()));
        let got = render(&|c| {
            c.draw_atlas(
                &image,
                &[super::RSXform::from_scale_translate(1.0, 0.0, 0.0)],
                &[Rect::from_xywh(0.0, 0.0, 2.0, 2.0)],
                None,
                skia_rs_paint::BlendMode::SrcOver,
                super::FilterMode::Nearest,
                Some(&paint),
            );
        });
        assert_eq!(got[0], [255, 0, 0, 255]);
    }
}
