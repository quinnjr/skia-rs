//! Picture recording and playback.
//!
//! Pictures are display lists that record drawing commands for later playback.
//! This is useful for caching complex drawings, serialization, and deferred rendering.

use crate::Canvas;
use skia_rs_core::{Color, Matrix, Point, Rect, Scalar};
use skia_rs_paint::{BlendMode, Paint};
use skia_rs_path::Path;
use std::sync::Arc;

/// How deeply pictures may be nested during playback.
///
/// A picture can draw other pictures ([`DrawCommand::DrawPicture`]), and
/// each level of nesting is played back recursively. A picture nested more
/// deeply than this below the one being played (through
/// [`Picture::playback`] or [`Canvas::draw_picture`]) is skipped, so that a
/// long chain of pictures cannot overflow the stack.
pub const MAX_PICTURE_NESTING_DEPTH: usize = 64;

/// How many commands of *nested* pictures one playback executes.
///
/// A picture that draws another picture twice, which draws a third twice,
/// and so on, executes `2^depth` commands from a handful of recorded ones.
/// So the commands of the pictures nested inside the one being played
/// (through [`Picture::playback`] or [`Canvas::draw_picture`]) share one
/// allowance for the whole playback, however they are nested: once it is
/// spent, the remaining commands of nested pictures are skipped (each
/// picture's saves are still balanced). The outermost picture's own
/// commands are not counted: their number is the size of the picture the
/// caller holds. The same limit bounds what flattening a nested picture
/// into a recording canvas can record.
pub const MAX_NESTED_PICTURE_OPS: usize = 1 << 20;

/// A recorded picture that can be played back to a canvas.
///
/// Corresponds to Skia's `SkPicture`.
///
/// Dropping a picture does not recurse through the pictures it draws, so a
/// chain of nested pictures of any depth can be dropped.
#[derive(Debug, Clone)]
pub struct Picture {
    /// The recorded drawing commands.
    commands: Vec<DrawCommand>,
    /// Bounding box of the picture.
    cull_rect: Rect,
}

impl Picture {
    /// Create a new picture from recorded commands.
    pub(crate) const fn new(commands: Vec<DrawCommand>, cull_rect: Rect) -> Self {
        Self {
            commands,
            cull_rect,
        }
    }

    /// Create a new picture from a caller-supplied command stream.
    ///
    /// Used by callers (notably the FFI layer) that compose their own
    /// recording pipeline rather than going through [`PictureRecorder`].
    /// The returned picture can be [`Self::playback`]-ed like any other.
    #[must_use]
    pub const fn from_parts(commands: Vec<DrawCommand>, cull_rect: Rect) -> Self {
        Self::new(commands, cull_rect)
    }

    /// Get the cull rect (bounding box).
    #[inline]
    #[must_use]
    pub const fn cull_rect(&self) -> Rect {
        self.cull_rect
    }

    /// Play the picture back to a canvas.
    ///
    /// The canvas's CTM at the start of playback is captured so that recorded
    /// `SetMatrix` commands compose with it (`setMatrix(initialCTM * recorded)`,
    /// per `SkCanvasPriv`/`SkPicturePlayback`) instead of clobbering it.
    ///
    /// Playback is isolated like `SkRecordDraw`'s `SkAutoCanvasRestore`: it
    /// runs inside its own save, so the canvas's matrix, clip and save count
    /// are exactly what they were once it returns. A recorded `Restore` with
    /// no matching recorded save is ignored (as `SkRecorder` drops
    /// unbalanced restores) rather than popping state (or compositing a
    /// layer) that belongs to the caller.
    ///
    /// Played into a recording canvas, the wrapper is recorded too (as
    /// `SkRecordDraw` under `SkAutoCanvasRestore` records it), so the
    /// picture's top-level transforms and clips cannot leak into the
    /// recording's later draws; a re-recorded picture grows by that pair.
    ///
    /// Pictures nested more than [`MAX_PICTURE_NESTING_DEPTH`] levels deep
    /// are not played, and nested pictures stop playing once the playback
    /// has executed [`MAX_NESTED_PICTURE_OPS`] of their commands.
    pub fn playback(&self, canvas: &mut Canvas) {
        if !canvas.enter_picture() {
            return;
        }
        self.playback_commands(canvas);
        canvas.leave_picture();
    }

    fn playback_commands(&self, canvas: &mut Canvas) {
        let initial = *canvas.total_matrix();
        let restore_count = canvas.save();
        let floor = canvas.save_count();
        for command in &self.commands {
            if !canvas.charge_picture_op() {
                break;
            }
            command.execute_with_base(canvas, &initial, floor);
        }
        canvas.restore_to_count(restore_count);
    }

    /// Get the approximate byte size of this picture.
    #[must_use]
    pub const fn approximate_bytes_used(&self) -> usize {
        std::mem::size_of::<Self>() + self.commands.len() * std::mem::size_of::<DrawCommand>()
    }

    /// Get the number of operations in this picture.
    #[must_use]
    pub const fn approximate_op_count(&self) -> usize {
        self.commands.len()
    }
}

/// Move the nested pictures out of `commands` onto `pending`.
fn take_nested_pictures(commands: &mut [DrawCommand], pending: &mut Vec<PictureRef>) {
    for command in commands {
        if matches!(command, DrawCommand::DrawPicture { .. })
            && let DrawCommand::DrawPicture { picture, .. } =
                std::mem::replace(command, DrawCommand::Save)
        {
            pending.push(picture);
        }
    }
}

impl Drop for Picture {
    /// Release nested pictures iteratively.
    ///
    /// The derived drop would recurse once per nesting level (picture ->
    /// command -> `Arc<Picture>` -> picture ...) and overflow the stack on a
    /// deep chain. Instead the nested pictures this one holds the last
    /// reference to are unlinked and emptied one by one from a work list.
    fn drop(&mut self) {
        if !self
            .commands
            .iter()
            .any(|command| matches!(command, DrawCommand::DrawPicture { .. }))
        {
            return;
        }
        let mut pending: Vec<PictureRef> = Vec::new();
        take_nested_pictures(&mut self.commands, &mut pending);
        while let Some(picture) = pending.pop() {
            // `None`: someone else still holds it, and will release it.
            if let Some(mut inner) = Arc::into_inner(picture) {
                take_nested_pictures(&mut inner.commands, &mut pending);
                // `inner` drops here with no nested pictures left.
            }
        }
    }
}

/// A picture reference (shared ownership).
pub type PictureRef = Arc<Picture>;

/// A recorded drawing command.
#[derive(Debug, Clone)]
pub enum DrawCommand {
    /// Save the canvas state.
    Save,
    /// Restore the canvas state.
    Restore,
    /// Save with a layer.
    SaveLayer {
        /// Bounds for the layer.
        bounds: Option<Rect>,
        /// Paint for the layer.
        paint: Option<Paint>,
        /// Save-layer flags (e.g. `INIT_WITH_PREVIOUS`).
        flags: crate::SaveLayerFlags,
    },
    /// Translate the canvas.
    Translate {
        /// X translation.
        dx: Scalar,
        /// Y translation.
        dy: Scalar,
    },
    /// Scale the canvas.
    Scale {
        /// X scale.
        sx: Scalar,
        /// Y scale.
        sy: Scalar,
    },
    /// Rotate the canvas.
    Rotate {
        /// Rotation in degrees.
        degrees: Scalar,
    },
    /// Skew the canvas.
    Skew {
        /// X skew.
        sx: Scalar,
        /// Y skew.
        sy: Scalar,
    },
    /// Concatenate a matrix.
    Concat {
        /// The matrix to concatenate.
        matrix: Matrix,
    },
    /// Set the matrix.
    SetMatrix {
        /// The matrix to set.
        matrix: Matrix,
    },
    /// Clip to a rectangle.
    ClipRect {
        /// The rectangle to clip to.
        rect: Rect,
        /// The clip operation (Intersect or Difference).
        op: crate::ClipOp,
        /// Whether to antialias.
        anti_alias: bool,
    },
    /// Clip to a path.
    ClipPath {
        /// The path to clip to.
        path: Path,
        /// The clip operation (Intersect or Difference).
        op: crate::ClipOp,
        /// Whether to antialias.
        anti_alias: bool,
    },
    /// Clip to a rounded rectangle.
    ClipRoundRect {
        /// The rounded rectangle bounds.
        rect: Rect,
        /// The x radius.
        rx: Scalar,
        /// The y radius.
        ry: Scalar,
        /// The clip operation.
        op: crate::ClipOp,
        /// Whether to antialias.
        anti_alias: bool,
    },
    /// Clear the canvas.
    Clear {
        /// The color to clear with.
        color: Color,
    },
    /// Draw a color.
    DrawColor {
        /// The color to draw.
        color: Color,
        /// The blend mode.
        blend_mode: BlendMode,
    },
    /// Fill the device clip with a full paint (`SkCanvas::drawPaint`).
    DrawPaint {
        /// The paint to fill with.
        paint: Paint,
    },
    /// Draw a point.
    DrawPoint {
        /// The point to draw.
        point: Point,
        /// The paint to use.
        paint: Paint,
    },
    /// Draw a line.
    DrawLine {
        /// Start point.
        p0: Point,
        /// End point.
        p1: Point,
        /// The paint to use.
        paint: Paint,
    },
    /// Draw a rectangle.
    DrawRect {
        /// The rectangle to draw.
        rect: Rect,
        /// The paint to use.
        paint: Paint,
    },
    /// Draw a region (`SkCanvas::drawRegion`). Recorded as a region so
    /// playback chooses rect-by-rect or the boundary outline for the
    /// playback matrix and paint.
    DrawRegion {
        /// The region to draw.
        region: skia_rs_core::Region,
        /// The paint to use.
        paint: Paint,
    },
    /// Draw vertices (`SkCanvas::drawVertices`).
    DrawVertices {
        /// How the positions form triangles.
        mode: crate::VertexMode,
        /// The vertex positions (local coordinates).
        positions: Vec<Point>,
        /// Optional per-vertex colors.
        colors: Option<Vec<Color>>,
        /// The paint to use.
        paint: Paint,
    },
    /// Draw an oval.
    DrawOval {
        /// The bounding rectangle of the oval.
        rect: Rect,
        /// The paint to use.
        paint: Paint,
    },
    /// Draw a circle.
    DrawCircle {
        /// Center of the circle.
        center: Point,
        /// Radius of the circle.
        radius: Scalar,
        /// The paint to use.
        paint: Paint,
    },
    /// Draw an arc.
    DrawArc {
        /// The bounding oval.
        oval: Rect,
        /// Start angle in degrees.
        start_angle: Scalar,
        /// Sweep angle in degrees.
        sweep_angle: Scalar,
        /// Whether to draw lines to center.
        use_center: bool,
        /// The paint to use.
        paint: Paint,
    },
    /// Draw a rounded rectangle.
    DrawRoundRect {
        /// The rectangle.
        rect: Rect,
        /// X radius.
        rx: Scalar,
        /// Y radius.
        ry: Scalar,
        /// The paint to use.
        paint: Paint,
    },
    /// Draw a path.
    DrawPath {
        /// The path to draw.
        path: Path,
        /// The paint to use.
        paint: Paint,
    },
    /// Draw another picture.
    DrawPicture {
        /// The picture to draw.
        picture: PictureRef,
        /// Optional matrix to apply.
        matrix: Option<Matrix>,
        /// Optional paint to apply.
        paint: Option<Paint>,
    },
}

impl DrawCommand {
    /// Execute this command on a canvas.
    ///
    /// For a single-command replay the canvas's current CTM is the playback
    /// start, so recorded `SetMatrix` composes with it. Multi-command playback
    /// ([`Picture::playback`]) captures the CTM once up front instead.
    pub fn execute(&self, canvas: &mut Canvas) {
        let base = *canvas.total_matrix();
        self.execute_with_base(canvas, &base, 1);
    }

    /// Execute this command with `base` as the CTM captured at playback
    /// start. `Restore` is ignored unless the canvas's save count is above
    /// `min_save_count`, so playback cannot pop saves it did not make.
    #[allow(
        clippy::too_many_lines,
        reason = "single exhaustive dispatch match mirroring SkPicturePlayback::draw; splitting would obscure the 1:1 command mapping"
    )]
    fn execute_with_base(&self, canvas: &mut Canvas, base: &Matrix, min_save_count: usize) {
        match self {
            Self::Save => {
                canvas.save();
            }
            Self::Restore => {
                if canvas.save_count() > min_save_count {
                    canvas.restore();
                }
            }
            Self::SaveLayer {
                bounds,
                paint,
                flags,
            } => {
                let rec = crate::SaveLayerRec {
                    bounds: bounds.as_ref(),
                    paint: paint.as_ref(),
                    flags: *flags,
                };
                canvas.save_layer(&rec);
            }
            Self::Translate { dx, dy } => {
                canvas.translate(*dx, *dy);
            }
            Self::Scale { sx, sy } => {
                canvas.scale(*sx, *sy);
            }
            Self::Rotate { degrees } => {
                canvas.rotate(*degrees);
            }
            Self::Skew { sx, sy } => {
                canvas.skew(*sx, *sy);
            }
            Self::Concat { matrix } => {
                canvas.concat(matrix);
            }
            Self::SetMatrix { matrix } => {
                // Compose with the CTM at playback start:
                // setMatrix(initialCTM * recorded).
                canvas.set_matrix(&base.concat(matrix));
            }
            Self::ClipRect {
                rect,
                op,
                anti_alias,
            } => {
                canvas.clip_rect(rect, *op, *anti_alias);
            }
            Self::ClipPath {
                path,
                op,
                anti_alias,
            } => {
                canvas.clip_path(path, *op, *anti_alias);
            }
            Self::ClipRoundRect {
                rect,
                rx,
                ry,
                op,
                anti_alias,
            } => {
                canvas.clip_round_rect(rect, *rx, *ry, *op, *anti_alias);
            }
            Self::Clear { color } => {
                canvas.clear(*color);
            }
            Self::DrawColor { color, blend_mode } => {
                canvas.draw_color(*color, *blend_mode);
            }
            Self::DrawPaint { paint } => {
                canvas.draw_paint(paint);
            }
            Self::DrawPoint { point, paint } => {
                canvas.draw_point(*point, paint);
            }
            Self::DrawLine { p0, p1, paint } => {
                canvas.draw_line(*p0, *p1, paint);
            }
            Self::DrawRect { rect, paint } => {
                canvas.draw_rect(rect, paint);
            }
            Self::DrawRegion { region, paint } => {
                canvas.draw_region(region, paint);
            }
            Self::DrawVertices {
                mode,
                positions,
                colors,
                paint,
            } => {
                canvas.draw_vertices(*mode, positions, colors.as_deref(), paint);
            }
            Self::DrawOval { rect, paint } => {
                canvas.draw_oval(rect, paint);
            }
            Self::DrawCircle {
                center,
                radius,
                paint,
            } => {
                canvas.draw_circle(*center, *radius, paint);
            }
            Self::DrawArc {
                oval,
                start_angle,
                sweep_angle,
                use_center,
                paint,
            } => {
                canvas.draw_arc(oval, *start_angle, *sweep_angle, *use_center, paint);
            }
            Self::DrawRoundRect {
                rect,
                rx,
                ry,
                paint,
            } => {
                canvas.draw_round_rect(rect, *rx, *ry, paint);
            }
            Self::DrawPath { path, paint } => {
                canvas.draw_path(path, paint);
            }
            Self::DrawPicture {
                picture,
                matrix,
                paint,
            } => {
                canvas.draw_picture(picture, matrix.as_ref(), paint.as_ref());
            }
        }
    }
}

/// A recorder that captures drawing commands into a Picture.
///
/// Corresponds to Skia's `SkPictureRecorder`.
pub struct PictureRecorder {
    commands: Vec<DrawCommand>,
    cull_rect: Rect,
    is_recording: bool,
    /// The recording's save count (starts at 1), kept as commands are
    /// recorded instead of rescanning them per save.
    save_count: usize,
}

impl Default for PictureRecorder {
    fn default() -> Self {
        Self::new()
    }
}

impl PictureRecorder {
    /// Create a new picture recorder.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            commands: Vec::new(),
            cull_rect: Rect::EMPTY,
            is_recording: false,
            save_count: 1,
        }
    }

    /// Begin recording with a cull rect.
    pub fn begin_recording(&mut self, cull_rect: Rect) -> &mut RecordingCanvas {
        self.commands.clear();
        self.cull_rect = cull_rect;
        self.is_recording = true;
        self.save_count = 1;
        // Safety: we're returning a reference that allows recording
        unsafe { &mut *std::ptr::from_mut(self).cast::<RecordingCanvas>() }
    }

    /// Finish recording and return the picture.
    #[must_use]
    pub fn finish_recording(&mut self) -> Option<PictureRef> {
        if !self.is_recording {
            return None;
        }
        self.is_recording = false;
        let commands = std::mem::take(&mut self.commands);
        Some(Arc::new(Picture::new(commands, self.cull_rect)))
    }

    /// Check if currently recording.
    #[inline]
    #[must_use]
    pub const fn is_recording(&self) -> bool {
        self.is_recording
    }
}

/// A canvas that records drawing commands.
///
/// This is actually a [`PictureRecorder`] with a canvas-like interface.
#[repr(transparent)]
pub struct RecordingCanvas {
    inner: PictureRecorder,
}

impl RecordingCanvas {
    /// Current save count implied by the recorded command stream.
    ///
    /// Mirrors `SkCanvas::getSaveCount`: starts at 1, +1 per Save/SaveLayer,
    /// -1 per Restore (never below 1).
    const fn save_count(&self) -> usize {
        self.inner.save_count
    }

    /// Record a save command.
    ///
    /// Returns the save count **before** the save, mirroring the fixed
    /// [`Canvas::save`](crate::Canvas::save) / `SkCanvas::save` semantics.
    pub fn save(&mut self) -> usize {
        let prev = self.save_count();
        self.inner.commands.push(DrawCommand::Save);
        self.inner.save_count += 1;
        prev
    }

    /// Record a restore command.
    ///
    /// Like `SkCanvas::restore`, this is a no-op when there is no matching
    /// save, so a recording can never contain an unbalanced `Restore`.
    pub fn restore(&mut self) {
        // Like SkRecorder, a restore with no save to undo is dropped.
        if self.inner.save_count > 1 {
            self.inner.commands.push(DrawCommand::Restore);
            self.inner.save_count -= 1;
        }
    }

    /// Record a save layer command.
    pub fn save_layer(&mut self, bounds: Option<Rect>, paint: Option<&Paint>) {
        self.save_layer_rec(&crate::SaveLayerRec {
            bounds: bounds.as_ref(),
            paint,
            flags: crate::SaveLayerFlags::NONE,
        });
    }

    /// Record a save layer command with flags (such as
    /// `SaveLayerFlags::INIT_WITH_PREVIOUS`), like `SkCanvas::saveLayer`
    /// with a `SaveLayerRec`.
    pub fn save_layer_rec(&mut self, rec: &crate::SaveLayerRec<'_>) {
        self.inner.commands.push(DrawCommand::SaveLayer {
            bounds: rec.bounds.copied(),
            paint: rec.paint.cloned(),
            flags: rec.flags,
        });
        self.inner.save_count += 1;
    }

    /// Record a translate command.
    pub fn translate(&mut self, dx: Scalar, dy: Scalar) {
        self.inner.commands.push(DrawCommand::Translate { dx, dy });
    }

    /// Record a scale command.
    pub fn scale(&mut self, sx: Scalar, sy: Scalar) {
        self.inner.commands.push(DrawCommand::Scale { sx, sy });
    }

    /// Record a rotate command.
    pub fn rotate(&mut self, degrees: Scalar) {
        self.inner.commands.push(DrawCommand::Rotate { degrees });
    }

    /// Record a skew command.
    pub fn skew(&mut self, sx: Scalar, sy: Scalar) {
        self.inner.commands.push(DrawCommand::Skew { sx, sy });
    }

    /// Record a concat command.
    pub fn concat(&mut self, matrix: &Matrix) {
        self.inner
            .commands
            .push(DrawCommand::Concat { matrix: *matrix });
    }

    /// Record a set matrix command.
    pub fn set_matrix(&mut self, matrix: &Matrix) {
        self.inner
            .commands
            .push(DrawCommand::SetMatrix { matrix: *matrix });
    }

    /// Record a clip rect command (Intersect).
    pub fn clip_rect(&mut self, rect: &Rect, anti_alias: bool) {
        self.clip_rect_op(rect, crate::ClipOp::Intersect, anti_alias);
    }

    /// Record a clip rect command with an explicit clip op.
    pub fn clip_rect_op(&mut self, rect: &Rect, op: crate::ClipOp, anti_alias: bool) {
        self.inner.commands.push(DrawCommand::ClipRect {
            rect: *rect,
            op,
            anti_alias,
        });
    }

    /// Record a clip path command (Intersect).
    pub fn clip_path(&mut self, path: &Path, anti_alias: bool) {
        self.clip_path_op(path, crate::ClipOp::Intersect, anti_alias);
    }

    /// Record a clip path command with an explicit clip op.
    pub fn clip_path_op(&mut self, path: &Path, op: crate::ClipOp, anti_alias: bool) {
        self.inner.commands.push(DrawCommand::ClipPath {
            path: path.clone(),
            op,
            anti_alias,
        });
    }

    /// Record a rounded rectangle clip command.
    pub fn clip_round_rect(&mut self, rect: &Rect, rx: Scalar, ry: Scalar, anti_alias: bool) {
        self.clip_round_rect_op(rect, rx, ry, crate::ClipOp::Intersect, anti_alias);
    }

    /// Record a rounded rectangle clip command with an explicit clip op.
    pub fn clip_round_rect_op(
        &mut self,
        rect: &Rect,
        rx: Scalar,
        ry: Scalar,
        op: crate::ClipOp,
        anti_alias: bool,
    ) {
        self.inner.commands.push(DrawCommand::ClipRoundRect {
            rect: *rect,
            rx,
            ry,
            op,
            anti_alias,
        });
    }

    /// Record a clear command.
    pub fn clear(&mut self, color: Color) {
        self.inner.commands.push(DrawCommand::Clear { color });
    }

    /// Record a draw color command.
    pub fn draw_color(&mut self, color: Color, blend_mode: BlendMode) {
        self.inner
            .commands
            .push(DrawCommand::DrawColor { color, blend_mode });
    }

    /// Record a draw point command.
    pub fn draw_point(&mut self, pt: Point, paint: &Paint) {
        self.inner.commands.push(DrawCommand::DrawPoint {
            point: pt,
            paint: paint.clone(),
        });
    }

    /// Record a draw line command.
    pub fn draw_line(&mut self, p0: Point, p1: Point, paint: &Paint) {
        self.inner.commands.push(DrawCommand::DrawLine {
            p0,
            p1,
            paint: paint.clone(),
        });
    }

    /// Record a draw rect command.
    pub fn draw_rect(&mut self, rect: &Rect, paint: &Paint) {
        self.inner.commands.push(DrawCommand::DrawRect {
            rect: *rect,
            paint: paint.clone(),
        });
    }

    /// Record a draw oval command.
    pub fn draw_oval(&mut self, rect: &Rect, paint: &Paint) {
        self.inner.commands.push(DrawCommand::DrawOval {
            rect: *rect,
            paint: paint.clone(),
        });
    }

    /// Record a draw circle command.
    pub fn draw_circle(&mut self, center: Point, radius: Scalar, paint: &Paint) {
        self.inner.commands.push(DrawCommand::DrawCircle {
            center,
            radius,
            paint: paint.clone(),
        });
    }

    /// Record a draw arc command.
    pub fn draw_arc(
        &mut self,
        oval: &Rect,
        start_angle: Scalar,
        sweep_angle: Scalar,
        use_center: bool,
        paint: &Paint,
    ) {
        self.inner.commands.push(DrawCommand::DrawArc {
            oval: *oval,
            start_angle,
            sweep_angle,
            use_center,
            paint: paint.clone(),
        });
    }

    /// Record a draw round rect command. Like `SkCanvas::drawRoundRect`
    /// (which `SkRecorder` inherits), radii that are not both positive
    /// record a rect. The command keeps the call's arguments, so playback
    /// draws exactly what the live call draws.
    pub fn draw_round_rect(&mut self, rect: &Rect, rx: Scalar, ry: Scalar, paint: &Paint) {
        if !(rx > 0.0 && ry > 0.0) {
            self.draw_rect(rect, paint);
            return;
        }
        self.inner.commands.push(DrawCommand::DrawRoundRect {
            rect: *rect,
            rx,
            ry,
            paint: paint.clone(),
        });
    }

    /// Record a draw path command.
    pub fn draw_path(&mut self, path: &Path, paint: &Paint) {
        self.inner.commands.push(DrawCommand::DrawPath {
            path: path.clone(),
            paint: paint.clone(),
        });
    }

    /// Record a draw picture command.
    pub fn draw_picture(
        &mut self,
        picture: &PictureRef,
        matrix: Option<&Matrix>,
        paint: Option<&Paint>,
    ) {
        self.inner.commands.push(DrawCommand::DrawPicture {
            picture: picture.clone(),
            matrix: matrix.copied(),
            paint: paint.cloned(),
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::raster::PixelBuffer;

    #[test]
    fn playback_ignores_unbalanced_restores() {
        // Extra Restores in a picture must not pop the caller's own saves.
        let picture = Picture::from_parts(
            vec![DrawCommand::Restore, DrawCommand::Restore],
            Rect::from_xywh(0.0, 0.0, 16.0, 16.0),
        );
        let mut buffer = PixelBuffer::new(16, 16);
        let mut canvas = Canvas::new_raster(&mut buffer);
        canvas.save();
        canvas.translate(10.0, 10.0);
        let matrix_before = *canvas.total_matrix();
        let saves_before = canvas.save_count();

        picture.playback(&mut canvas);

        assert_eq!(canvas.save_count(), saves_before);
        assert_eq!(*canvas.total_matrix(), matrix_before);
    }

    #[test]
    fn playback_does_not_leak_unbalanced_state() {
        // A recording that saves and translates without restoring must not
        // change the playback canvas's matrix or save count afterwards
        // (SkPicturePlayback runs under SkAutoCanvasRestore).
        let picture = Picture::from_parts(
            vec![
                DrawCommand::Save,
                DrawCommand::Translate { dx: 8.0, dy: 0.0 },
            ],
            Rect::from_xywh(0.0, 0.0, 16.0, 16.0),
        );
        let mut buffer = PixelBuffer::new(16, 16);
        let mut canvas = Canvas::new_raster(&mut buffer);
        canvas.translate(1.0, 2.0);
        let matrix_before = *canvas.total_matrix();
        let saves_before = canvas.save_count();

        picture.playback(&mut canvas);

        assert_eq!(*canvas.total_matrix(), matrix_before);
        assert_eq!(canvas.save_count(), saves_before);
    }

    #[test]
    fn test_clip_op_recorded_and_replayed() {
        // A Difference clip recorded through Canvas must replay as Difference,
        // not silently as Intersect.
        let mut commands = Vec::new();
        {
            let mut rec = Canvas::new_recording(&mut commands, 10, 10);
            rec.clip_rect(
                &Rect::from_xywh(2.0, 2.0, 6.0, 6.0),
                crate::ClipOp::Difference,
                false,
            );
            let mut paint = Paint::new();
            paint.set_color32(Color::from_argb(255, 255, 0, 0));
            rec.draw_rect(&Rect::from_xywh(0.0, 0.0, 10.0, 10.0), &paint);
        }
        let picture = Picture::new(commands, Rect::from_xywh(0.0, 0.0, 10.0, 10.0));

        let mut buffer = PixelBuffer::new(10, 10);
        {
            let mut canvas = Canvas::new_raster(&mut buffer);
            picture.playback(&mut canvas);
        }
        // Inside the difference rect: untouched (transparent).
        assert_eq!(buffer.get_pixel(5, 5).unwrap().alpha(), 0);
        // Outside the difference rect: red.
        assert_eq!(buffer.get_pixel(0, 0).unwrap().red(), 255);
    }

    #[test]
    fn test_playback_set_matrix_composes_with_initial_ctm() {
        // SkPicturePlayback: setMatrix during playback is
        // setMatrix(initialCTM * recorded), not an absolute replacement.
        let mut commands = Vec::new();
        {
            let mut rec = Canvas::new_recording(&mut commands, 20, 20);
            rec.set_matrix(&Matrix::translate(5.0, 0.0));
            let mut paint = Paint::new();
            paint.set_color32(Color::from_argb(255, 0, 255, 0));
            rec.draw_rect(&Rect::from_xywh(0.0, 0.0, 2.0, 2.0), &paint);
        }
        let picture = Picture::new(commands, Rect::from_xywh(0.0, 0.0, 20.0, 20.0));

        let mut buffer = PixelBuffer::new(20, 20);
        {
            let mut canvas = Canvas::new_raster(&mut buffer);
            canvas.translate(10.0, 0.0);
            picture.playback(&mut canvas);
        }
        // Composed: initial translate(10,0) * recorded translate(5,0) => x=15.
        assert_eq!(buffer.get_pixel(16, 1).unwrap().green(), 255);
        // Absolute set_matrix would have drawn at x=5..7 instead.
        assert_eq!(buffer.get_pixel(6, 1).unwrap().green(), 0);
    }

    #[test]
    fn test_recording_canvas_save_returns_previous_count() {
        // RecordingCanvas::save mirrors SkCanvas semantics: initial save
        // count 1, save() returns the pre-save value.
        let mut recorder = PictureRecorder::new();
        let canvas = recorder.begin_recording(Rect::from_xywh(0.0, 0.0, 10.0, 10.0));
        assert_eq!(canvas.save(), 1);
        assert_eq!(canvas.save(), 2);
        canvas.restore();
        assert_eq!(canvas.save(), 2);
    }

    #[test]
    fn round_rects_without_positive_radii_record_as_rects() {
        let mut recorder = PictureRecorder::new();
        let canvas = recorder.begin_recording(Rect::from_xywh(0.0, 0.0, 10.0, 10.0));
        let r = Rect::from_xywh(1.0, 1.0, 4.0, 4.0);
        canvas.draw_round_rect(&r, 0.0, 2.0, &Paint::new());
        canvas.draw_round_rect(&r, 2.0, 2.0, &Paint::new());
        let picture = recorder.finish_recording().unwrap();
        assert!(
            matches!(
                picture.commands.as_slice(),
                [
                    DrawCommand::DrawRect { .. },
                    DrawCommand::DrawRoundRect { .. }
                ]
            ),
            "{:?}",
            picture.commands
        );
    }

    #[test]
    fn unbalanced_restores_are_not_recorded() {
        let mut recorder = PictureRecorder::new();
        let canvas = recorder.begin_recording(Rect::from_xywh(0.0, 0.0, 10.0, 10.0));
        canvas.draw_rect(&Rect::from_xywh(1.0, 1.0, 4.0, 4.0), &Paint::new());
        canvas.restore();
        let picture = recorder.finish_recording().unwrap();
        assert_eq!(picture.approximate_op_count(), 1);
    }

    #[test]
    fn test_draw_picture_paint_applies_implicit_layer() {
        // drawPicture(picture, matrix, paint) wraps playback in an implicit
        // saveLayer(paint): a half-alpha paint halves the picture's opaque
        // white over black to ~mid-gray.
        let mut inner_cmds = Vec::new();
        {
            let mut rec = Canvas::new_recording(&mut inner_cmds, 4, 4);
            let mut white = Paint::new();
            white.set_color32(Color::from_argb(255, 255, 255, 255));
            rec.draw_rect(&Rect::from_xywh(0.0, 0.0, 4.0, 4.0), &white);
        }
        let inner = Arc::new(Picture::new(
            inner_cmds,
            Rect::from_xywh(0.0, 0.0, 4.0, 4.0),
        ));

        let mut buffer = PixelBuffer::new(4, 4);
        buffer.clear(Color::from_argb(255, 0, 0, 0));
        {
            let mut canvas = Canvas::new_raster(&mut buffer);
            let mut layer_paint = Paint::new();
            layer_paint.set_alpha(0.5);
            canvas.draw_picture(&inner, None, Some(&layer_paint));
        }
        let c = buffer.get_pixel(2, 2).unwrap();
        assert!(
            c.red() > 100 && c.red() < 160,
            "expected ~128 via implicit save_layer, got {}",
            c.red()
        );
    }

    #[test]
    fn test_picture_recorder() {
        let mut recorder = PictureRecorder::new();
        assert!(!recorder.is_recording());

        let canvas = recorder.begin_recording(Rect::from_xywh(0.0, 0.0, 100.0, 100.0));
        canvas.save();
        canvas.translate(10.0, 20.0);
        let paint = Paint::new();
        canvas.draw_rect(&Rect::from_xywh(0.0, 0.0, 50.0, 50.0), &paint);
        canvas.restore();

        let picture = recorder.finish_recording().unwrap();
        assert!(!recorder.is_recording());
        assert_eq!(picture.approximate_op_count(), 4); // save, translate, draw_rect, restore
    }

    #[test]
    fn test_recording_save_count_tracks_saves_and_restores() {
        let mut recorder = PictureRecorder::new();
        let canvas = recorder.begin_recording(Rect::from_xywh(0.0, 0.0, 10.0, 10.0));
        assert_eq!(canvas.save(), 1);
        canvas.save_layer(None, None);
        assert_eq!(canvas.save(), 3);
        canvas.restore();
        canvas.restore();
        canvas.restore();
        canvas.restore(); // unbalanced: the count stays at 1
        assert_eq!(canvas.save(), 1);
    }

    #[test]
    fn test_recorded_save_layer_keeps_its_flags() {
        let mut recorder = PictureRecorder::new();
        let canvas = recorder.begin_recording(Rect::from_xywh(0.0, 0.0, 10.0, 10.0));
        canvas.save_layer_rec(&crate::SaveLayerRec {
            flags: crate::SaveLayerFlags::INIT_WITH_PREVIOUS,
            ..crate::SaveLayerRec::default()
        });
        canvas.restore();
        let picture = recorder.finish_recording().unwrap();
        assert!(picture.commands.iter().any(|c| matches!(
            c,
            DrawCommand::SaveLayer { flags, .. } if flags.contains(crate::SaveLayerFlags::INIT_WITH_PREVIOUS)
        )));
    }

    #[test]
    fn test_playback_into_a_recording_keeps_its_state_contained() {
        // A picture's top-level translate must not leak into the recording's
        // later draws: the playback wrapper is recorded around it.
        let mut recorder = PictureRecorder::new();
        let rc = recorder.begin_recording(Rect::from_xywh(0.0, 0.0, 10.0, 10.0));
        rc.translate(50.0, 0.0);
        rc.draw_rect(&Rect::from_xywh(0.0, 0.0, 5.0, 5.0), &Paint::new());
        let picture = recorder.finish_recording().unwrap();

        let mut cmds = Vec::new();
        {
            let mut canvas = Canvas::new_recording(&mut cmds, 10, 10);
            picture.playback(&mut canvas);
            canvas.draw_rect(&Rect::from_xywh(0.0, 0.0, 5.0, 5.0), &Paint::new());
        }
        let translate = cmds
            .iter()
            .position(|c| matches!(c, DrawCommand::Translate { .. }))
            .expect("translate recorded");
        let restore = cmds
            .iter()
            .rposition(|c| matches!(c, DrawCommand::Restore))
            .expect("wrapper restore recorded");
        let last_draw = cmds
            .iter()
            .rposition(|c| matches!(c, DrawCommand::DrawRect { .. }))
            .unwrap();
        assert!(translate < restore && restore < last_draw, "{cmds:?}");
    }

    #[test]
    fn test_picture_playback() {
        // The recorded translate applies to the recorded draws during
        // playback, and the canvas state is restored afterwards (SkRecordDraw
        // runs under SkAutoCanvasRestore).
        let mut recorder = PictureRecorder::new();
        let canvas = recorder.begin_recording(Rect::from_xywh(0.0, 0.0, 100.0, 100.0));
        canvas.translate(10.0, 20.0);
        canvas.draw_rect(&Rect::from_xywh(0.0, 0.0, 5.0, 5.0), &Paint::new());
        let picture = recorder.finish_recording().unwrap();

        let mut buffer = PixelBuffer::new(100, 100);
        {
            let mut canvas = Canvas::new_raster(&mut buffer);
            picture.playback(&mut canvas);
            assert!(canvas.total_matrix().is_identity(), "state restored");
        }
        let alpha = |x, y| buffer.get_pixel(x, y).map_or(0, |c| c.alpha());
        assert!(alpha(12, 22) > 0, "rect drawn at the translated position");
        assert_eq!(alpha(2, 2), 0, "nothing drawn at the untranslated position");
    }

    #[test]
    fn test_picture_playback_does_not_leak_state() {
        // (Only state is recorded, so any pixel comes from the draw below.)
        let mut recorder = PictureRecorder::new();
        let canvas = recorder.begin_recording(Rect::from_xywh(0.0, 0.0, 100.0, 100.0));
        canvas.translate(10.0, 20.0);
        let picture = recorder.finish_recording().unwrap();

        // SkPicture::playback is wrapped in a save/restore
        // (SkAutoCanvasRestore in SkRecordDraw): the recorded translate
        // affects draws inside the picture but must not leak into the
        // caller's matrix, clip or save count.
        let mut buffer = PixelBuffer::new(100, 100);
        let mut canvas = Canvas::new_raster(&mut buffer);
        canvas.save();
        let count_before = canvas.save_count();
        picture.playback(&mut canvas);
        assert!(canvas.total_matrix().is_identity());
        assert_eq!(canvas.save_count(), count_before);

        // A draw after playback lands untranslated.
        let mut paint = Paint::new();
        paint.set_color32(Color::from_argb(255, 255, 0, 0));
        canvas.draw_rect(&Rect::from_xywh(0.0, 0.0, 5.0, 5.0), &paint);
        drop(canvas);
        assert_eq!(buffer.get_pixel(2, 2).unwrap().red(), 255);
        assert_eq!(buffer.get_pixel(12, 22).unwrap().alpha(), 0);
    }

    #[test]
    fn test_playback_isolates_state_and_ignores_unbalanced_restore() {
        // A hand-built command stream with a stray Restore, an unclosed
        // Save, a clip and a translate. Playback must (a) not pop the
        // caller's own save, (b) leave matrix/clip/save count untouched.
        let mut red = Paint::new();
        red.set_color32(Color::from_argb(255, 255, 0, 0));
        let commands = vec![
            DrawCommand::Restore,
            DrawCommand::Restore,
            DrawCommand::Save,
            DrawCommand::Translate { dx: 10.0, dy: 0.0 },
            DrawCommand::ClipRect {
                rect: Rect::from_xywh(0.0, 0.0, 4.0, 4.0),
                op: crate::ClipOp::Intersect,
                anti_alias: false,
            },
            DrawCommand::DrawRect {
                rect: Rect::from_xywh(0.0, 0.0, 20.0, 20.0),
                paint: red,
            },
        ];
        let picture = Picture::from_parts(commands, Rect::from_xywh(0.0, 0.0, 40.0, 40.0));

        let mut buffer = PixelBuffer::new(40, 40);
        {
            let mut canvas = Canvas::new_raster(&mut buffer);
            canvas.save();
            canvas.translate(0.0, 20.0); // caller state that must survive
            let count_before = canvas.save_count();
            let matrix_before = *canvas.total_matrix();
            let clip_before = canvas.clip_bounds();

            picture.playback(&mut canvas);

            assert_eq!(canvas.save_count(), count_before);
            assert_eq!(*canvas.total_matrix(), matrix_before);
            assert_eq!(canvas.clip_bounds(), clip_before);

            // The caller's translate(0, 20) is still in effect and the
            // picture's clip is gone.
            let mut blue = Paint::new();
            blue.set_color32(Color::from_argb(255, 0, 0, 255));
            canvas.draw_rect(&Rect::from_xywh(30.0, 0.0, 5.0, 5.0), &blue);
        }
        // Picture content: caller translate (0,20) + recorded (10,0),
        // clipped to 4x4.
        assert_eq!(buffer.get_pixel(11, 21).unwrap().red(), 255);
        assert_eq!(buffer.get_pixel(15, 21).unwrap().alpha(), 0);
        // Had the stray Restores popped the caller's save, the picture
        // would have drawn at y = 0..4 instead.
        assert_eq!(buffer.get_pixel(11, 1).unwrap().alpha(), 0);
        // Post-playback draw: caller translate intact, no leaked clip.
        assert_eq!(buffer.get_pixel(32, 22).unwrap().blue(), 255);
        assert_eq!(buffer.get_pixel(32, 2).unwrap().alpha(), 0);
    }

    #[test]
    fn test_recording_canvas_restore_without_save_records_nothing() {
        let mut recorder = PictureRecorder::new();
        let canvas = recorder.begin_recording(Rect::from_xywh(0.0, 0.0, 10.0, 10.0));
        canvas.restore();
        canvas.save();
        canvas.restore();
        canvas.restore();
        let picture = recorder.finish_recording().unwrap();
        // Only the balanced save/restore pair is recorded.
        assert_eq!(picture.approximate_op_count(), 2);
    }

    #[test]
    fn test_picture_playback_draws_pixels() {
        // Before the Canvas/Backing unification, Picture::playback received a
        // Canvas whose draw methods were TODO stubs, so replay produced no
        // pixels. This test pins the new end-to-end behavior: record a clear
        // + filled rect, replay to a raster surface, and verify the pixels.
        use crate::Surface;
        use skia_rs_core::Color;
        use skia_rs_paint::Style;

        let mut recorder = PictureRecorder::new();
        let rc = recorder.begin_recording(Rect::from_xywh(0.0, 0.0, 20.0, 20.0));
        rc.clear(Color::from_argb(255, 255, 255, 255));
        let mut paint = Paint::new();
        paint.set_color32(Color::from_argb(255, 0, 0, 255));
        paint.set_style(Style::Fill);
        rc.draw_rect(&Rect::from_xywh(5.0, 5.0, 10.0, 10.0), &paint);
        let picture = recorder.finish_recording().unwrap();

        let mut surface = Surface::new_raster_n32_premul(20, 20).unwrap();
        {
            let mut canvas = surface.canvas();
            picture.playback(&mut canvas);
        }

        let pixel = surface.pixel_buffer().get_pixel(10, 10).unwrap();
        assert_eq!(pixel.blue(), 255);
        assert_eq!(pixel.red(), 0);

        // A pixel outside the rect should be the clear color (white).
        let bg = surface.pixel_buffer().get_pixel(1, 1).unwrap();
        assert_eq!(bg.red(), 255);
        assert_eq!(bg.green(), 255);
        assert_eq!(bg.blue(), 255);
    }

    #[test]
    fn test_nested_pictures() {
        // Create inner picture
        let mut recorder = PictureRecorder::new();
        let canvas = recorder.begin_recording(Rect::from_xywh(0.0, 0.0, 50.0, 50.0));
        canvas.translate(5.0, 5.0);
        let inner = recorder.finish_recording().unwrap();

        // Create outer picture that contains inner
        let mut recorder2 = PictureRecorder::new();
        let canvas = recorder2.begin_recording(Rect::from_xywh(0.0, 0.0, 100.0, 100.0));
        canvas.draw_picture(&inner, None, None);
        let outer = recorder2.finish_recording().unwrap();

        assert_eq!(outer.approximate_op_count(), 1);
    }

    // =========================================================================
    // T-5: Picture playback round-trip tests for DrawCommand variants
    // =========================================================================

    #[test]
    fn test_picture_playback_circle() {
        // Record draw_circle, replay, and verify pixels match direct draw.
        use crate::Surface;
        use skia_rs_core::Color;

        let center = Point::new(50.0, 50.0);
        let radius = 20.0;
        let mut paint = Paint::new();
        paint.set_color32(Color::from_rgb(255, 0, 0));

        // Record
        let mut recorder = PictureRecorder::new();
        let rc = recorder.begin_recording(Rect::from_xywh(0.0, 0.0, 100.0, 100.0));
        rc.draw_circle(center, radius, &paint);
        let picture = recorder.finish_recording().unwrap();

        // Playback
        let mut surface_playback = Surface::new_raster_n32_premul(100, 100).unwrap();
        {
            let mut canvas = surface_playback.canvas();
            picture.playback(&mut canvas);
        }

        // Direct
        let mut surface_direct = Surface::new_raster_n32_premul(100, 100).unwrap();
        {
            let mut canvas = surface_direct.canvas();
            canvas.draw_circle(center, radius, &paint);
        }

        // Compare center pixel (should be red in both)
        let pixel_playback = surface_playback.pixel_buffer().get_pixel(50, 50).unwrap();
        let pixel_direct = surface_direct.pixel_buffer().get_pixel(50, 50).unwrap();
        assert_eq!(pixel_playback.red(), pixel_direct.red());
        assert_eq!(pixel_playback.green(), pixel_direct.green());
        assert_eq!(pixel_playback.blue(), pixel_direct.blue());
    }

    #[test]
    fn test_picture_playback_path() {
        // Record draw_path, replay, and verify output.
        use crate::Surface;
        use skia_rs_core::Color;
        use skia_rs_path::PathBuilder;

        let mut builder = PathBuilder::new();
        builder.move_to(10.0, 10.0);
        builder.line_to(90.0, 10.0);
        builder.line_to(50.0, 90.0);
        builder.close();
        let path = builder.build();

        let mut paint = Paint::new();
        paint.set_color32(Color::from_rgb(0, 255, 0));

        // Record
        let mut recorder = PictureRecorder::new();
        let rc = recorder.begin_recording(Rect::from_xywh(0.0, 0.0, 100.0, 100.0));
        rc.draw_path(&path, &paint);
        let picture = recorder.finish_recording().unwrap();

        // Playback
        let mut surface = Surface::new_raster_n32_premul(100, 100).unwrap();
        {
            let mut canvas = surface.canvas();
            picture.playback(&mut canvas);
        }

        // Verify center pixel has green contribution
        let pixel = surface.pixel_buffer().get_pixel(50, 50).unwrap();
        assert!(
            pixel.green() > 100,
            "center should have green from triangle"
        );
    }

    #[test]
    fn test_picture_playback_with_transforms() {
        // Record: save, translate, draw_rect, restore. Verify rect appears
        // at translated position.
        use crate::Surface;
        use skia_rs_core::Color;

        let mut recorder = PictureRecorder::new();
        let rc = recorder.begin_recording(Rect::from_xywh(0.0, 0.0, 100.0, 100.0));
        rc.save();
        rc.translate(25.0, 25.0);
        let mut paint = Paint::new();
        paint.set_color32(Color::from_rgb(255, 255, 0));
        rc.draw_rect(&Rect::from_xywh(0.0, 0.0, 10.0, 10.0), &paint);
        rc.restore();
        let picture = recorder.finish_recording().unwrap();

        let mut surface = Surface::new_raster_n32_premul(100, 100).unwrap();
        {
            let mut canvas = surface.canvas();
            picture.playback(&mut canvas);
        }

        // Pixel at (30, 30) should be yellow (inside translated rect)
        let pixel = surface.pixel_buffer().get_pixel(30, 30).unwrap();
        assert!(
            pixel.red() > 200 && pixel.green() > 200,
            "pixel should be yellow"
        );

        // Pixel at (5, 5) should be background (not in translated rect)
        let bg = surface.pixel_buffer().get_pixel(5, 5).unwrap();
        assert_eq!(
            bg,
            Color::TRANSPARENT,
            "pixel outside rect should be transparent"
        );
    }

    #[test]
    fn test_picture_playback_oval() {
        // Record draw_oval, verify playback draws pixels.
        use crate::Surface;
        use skia_rs_core::Color;

        let mut recorder = PictureRecorder::new();
        let rc = recorder.begin_recording(Rect::from_xywh(0.0, 0.0, 100.0, 100.0));
        let mut paint = Paint::new();
        paint.set_color32(Color::from_rgb(0, 0, 255));
        rc.draw_oval(&Rect::from_xywh(25.0, 25.0, 50.0, 50.0), &paint);
        let picture = recorder.finish_recording().unwrap();

        let mut surface = Surface::new_raster_n32_premul(100, 100).unwrap();
        {
            let mut canvas = surface.canvas();
            picture.playback(&mut canvas);
        }

        // Center of oval should be blue
        let pixel = surface.pixel_buffer().get_pixel(50, 50).unwrap();
        assert!(pixel.blue() > 200, "oval center should be blue");
    }

    #[test]
    fn test_picture_playback_arc() {
        // Record draw_arc, verify playback doesn't panic.
        use crate::Surface;
        use skia_rs_core::Color;

        let mut recorder = PictureRecorder::new();
        let rc = recorder.begin_recording(Rect::from_xywh(0.0, 0.0, 100.0, 100.0));
        let mut paint = Paint::new();
        paint.set_color32(Color::from_rgb(128, 0, 128));
        rc.draw_arc(
            &Rect::from_xywh(10.0, 10.0, 80.0, 80.0),
            0.0,
            90.0,
            true,
            &paint,
        );
        let picture = recorder.finish_recording().unwrap();

        let mut surface = Surface::new_raster_n32_premul(100, 100).unwrap();
        {
            let mut canvas = surface.canvas();
            picture.playback(&mut canvas);
        }

        assert_eq!(picture.approximate_op_count(), 1);
        // A filled 0..90 degree wedge of the circle centered (50, 50),
        // radius 40: the lower-right quadrant.
        let buffer = surface.pixel_buffer();
        let inside = buffer.get_pixel(65, 65).unwrap();
        assert_eq!(
            (inside.red(), inside.blue(), inside.alpha()),
            (128, 128, 255)
        );
        // Other quadrants are untouched.
        assert_eq!(buffer.get_pixel(35, 65).unwrap().alpha(), 0);
        assert_eq!(buffer.get_pixel(65, 35).unwrap().alpha(), 0);
        assert_eq!(buffer.get_pixel(35, 35).unwrap().alpha(), 0);
        // Inside the quadrant's bounding box but beyond the arc
        // (distance from center ~49.5 > 40).
        assert_eq!(buffer.get_pixel(85, 85).unwrap().alpha(), 0);
    }

    #[test]
    fn test_picture_playback_round_rect() {
        // Record draw_round_rect, verify playback.
        use crate::Surface;
        use skia_rs_core::Color;

        let mut recorder = PictureRecorder::new();
        let rc = recorder.begin_recording(Rect::from_xywh(0.0, 0.0, 100.0, 100.0));
        let mut paint = Paint::new();
        paint.set_color32(Color::from_rgb(255, 128, 0));
        rc.draw_round_rect(&Rect::from_xywh(20.0, 20.0, 60.0, 60.0), 10.0, 10.0, &paint);
        let picture = recorder.finish_recording().unwrap();

        let mut surface = Surface::new_raster_n32_premul(100, 100).unwrap();
        {
            let mut canvas = surface.canvas();
            picture.playback(&mut canvas);
        }

        // Center should be orange
        let pixel = surface.pixel_buffer().get_pixel(50, 50).unwrap();
        assert!(
            pixel.red() > 200 && pixel.green() > 50,
            "round rect center should be orange"
        );
    }

    #[test]
    fn test_picture_playback_line() {
        // Record draw_line, verify playback.
        use crate::Surface;
        use skia_rs_core::Color;

        let mut recorder = PictureRecorder::new();
        let rc = recorder.begin_recording(Rect::from_xywh(0.0, 0.0, 100.0, 100.0));
        let mut paint = Paint::new();
        paint.set_color32(Color::from_rgb(255, 255, 255));
        paint.set_stroke_width(2.0);
        rc.draw_line(Point::new(10.0, 10.0), Point::new(90.0, 90.0), &paint);
        let picture = recorder.finish_recording().unwrap();

        let mut surface = Surface::new_raster_n32_premul(100, 100).unwrap();
        {
            let mut canvas = surface.canvas();
            picture.playback(&mut canvas);
        }

        // Pixel near the line midpoint should be white
        let pixel = surface.pixel_buffer().get_pixel(50, 50).unwrap();
        assert!(pixel.red() > 200, "line midpoint should be white");
    }

    #[test]
    fn test_picture_playback_clip_rect() {
        // Record: clip_rect, then draw outside the clip. Verify clipping worked.
        use crate::Surface;
        use skia_rs_core::Color;

        let mut recorder = PictureRecorder::new();
        let rc = recorder.begin_recording(Rect::from_xywh(0.0, 0.0, 100.0, 100.0));
        rc.clip_rect(&Rect::from_xywh(25.0, 25.0, 50.0, 50.0), false);
        let mut paint = Paint::new();
        paint.set_color32(Color::from_rgb(200, 200, 200));
        rc.draw_rect(&Rect::from_xywh(0.0, 0.0, 100.0, 100.0), &paint);
        let picture = recorder.finish_recording().unwrap();

        let mut surface = Surface::new_raster_n32_premul(100, 100).unwrap();
        {
            let mut canvas = surface.canvas();
            picture.playback(&mut canvas);
        }

        // Pixel at (50, 50) inside clip should be gray
        let inside = surface.pixel_buffer().get_pixel(50, 50).unwrap();
        assert!(inside.red() > 150, "inside clip should be drawn");

        // Pixel at (10, 10) outside clip should be transparent
        let outside = surface.pixel_buffer().get_pixel(10, 10).unwrap();
        assert_eq!(
            outside,
            Color::TRANSPARENT,
            "outside clip should not be drawn"
        );
    }

    #[test]
    fn test_picture_playback_scale() {
        // Record: scale, draw_rect. Verify scaling is applied.
        use crate::Surface;
        use skia_rs_core::Color;

        let mut recorder = PictureRecorder::new();
        let rc = recorder.begin_recording(Rect::from_xywh(0.0, 0.0, 100.0, 100.0));
        rc.scale(2.0, 2.0);
        let mut paint = Paint::new();
        paint.set_color32(Color::from_rgb(100, 100, 255));
        rc.draw_rect(&Rect::from_xywh(10.0, 10.0, 10.0, 10.0), &paint);
        let picture = recorder.finish_recording().unwrap();

        let mut surface = Surface::new_raster_n32_premul(100, 100).unwrap();
        {
            let mut canvas = surface.canvas();
            picture.playback(&mut canvas);
        }

        // With scale(2, 2), rect at (10, 10) size 10x10 → (20, 20) size 20x20
        let pixel = surface.pixel_buffer().get_pixel(30, 30).unwrap();
        assert!(
            pixel.blue() > 200,
            "scaled rect should draw at scaled position"
        );
    }

    #[test]
    fn test_recording_canvas_save_count_is_tracked_incrementally() {
        // save()/restore() used to rescan the whole command list: this
        // recording (400k saves/restores among 1.2M commands) was quadratic.
        let start = std::time::Instant::now();
        let mut recorder = PictureRecorder::new();
        let canvas = recorder.begin_recording(Rect::from_xywh(0.0, 0.0, 10.0, 10.0));
        for _ in 0..200_000 {
            assert_eq!(canvas.save(), 1);
            canvas.translate(1.0, 0.0);
            canvas.translate(-1.0, 0.0);
            canvas.restore();
        }
        // Counts: saves and layers nest, restore never goes below 1.
        assert_eq!(canvas.save(), 1);
        canvas.save_layer(None, None);
        assert_eq!(canvas.save(), 3);
        canvas.restore();
        canvas.restore();
        canvas.restore();
        canvas.restore(); // unbalanced: not recorded
        assert_eq!(canvas.save(), 1);
        let picture = recorder.finish_recording().unwrap();
        assert_eq!(picture.approximate_op_count(), 800_000 + 7);
        assert!(start.elapsed() < crate::time_bound(10));

        // A new recording starts from save count 1 again.
        let canvas = recorder.begin_recording(Rect::from_xywh(0.0, 0.0, 10.0, 10.0));
        canvas.restore();
        assert_eq!(canvas.save(), 1);
        assert_eq!(
            recorder.finish_recording().unwrap().approximate_op_count(),
            1
        );
    }

    /// A chain of `depth` pictures, each drawing the next; the innermost
    /// one clears to red.
    fn nested_chain(depth: usize) -> PictureRef {
        let cull = Rect::new(0.0, 0.0, 8.0, 8.0);
        let mut picture = Arc::new(Picture::from_parts(
            vec![DrawCommand::Clear {
                color: Color::from_argb(255, 255, 0, 0),
            }],
            cull,
        ));
        for _ in 0..depth {
            picture = Arc::new(Picture::from_parts(
                vec![DrawCommand::DrawPicture {
                    picture,
                    matrix: None,
                    paint: None,
                }],
                cull,
            ));
        }
        picture
    }

    /// Run `f` on a thread with a small stack.
    fn on_small_stack(f: impl FnOnce() + Send + 'static) {
        std::thread::Builder::new()
            .stack_size(512 * 1024)
            .spawn(f)
            .unwrap()
            .join()
            .unwrap();
    }

    #[test]
    fn test_deeply_nested_pictures_play_and_drop_without_overflowing() {
        on_small_stack(|| {
            let chain = nested_chain(100_000);
            let mut buffer = PixelBuffer::new(8, 8);
            {
                let mut canvas = Canvas::new_raster(&mut buffer);
                chain.playback(&mut canvas);
                canvas.draw_picture(&chain, None, None);
                assert_eq!(canvas.save_count(), 1);
            }
            // Nested far beyond the limit: the innermost clear never ran.
            assert_eq!(buffer.get_pixel(4, 4).unwrap().alpha(), 0);

            // Recording such a chain flattens what is within the limit.
            let mut commands = Vec::new();
            {
                let mut canvas = Canvas::new_recording(&mut commands, 8, 8);
                canvas.draw_picture(&chain, None, None);
            }
            drop(commands);

            // A second reference keeps the chain alive; dropping both ends
            // releases all 100 000 links iteratively.
            let other = Arc::clone(&chain);
            drop(chain);
            drop(other);
        });
    }

    #[test]
    fn test_nested_picture_fan_out_shares_one_work_budget() {
        // Each level draws the level below twice: 2^40 leaf draws from 81
        // recorded commands. Playback must stop at the nested-command
        // allowance, and leave the canvas balanced and usable.
        let mut paint = Paint::new();
        paint.set_color32(Color::from_argb(255, 255, 0, 0));
        let mut recorder = PictureRecorder::new();
        let canvas = recorder.begin_recording(Rect::from_xywh(0.0, 0.0, 8.0, 8.0));
        canvas.draw_rect(&Rect::from_xywh(0.0, 0.0, 1.0, 1.0), &paint);
        let mut level = recorder.finish_recording().unwrap();
        for _ in 0..40 {
            let mut recorder = PictureRecorder::new();
            let canvas = recorder.begin_recording(Rect::from_xywh(0.0, 0.0, 8.0, 8.0));
            canvas.draw_picture(&level, None, None);
            canvas.draw_picture(&level, None, None);
            level = recorder.finish_recording().unwrap();
        }

        // Counted, not timed: a recording canvas flattens what is played
        // into it, so the commands it receives are the work done.
        let mut commands = Vec::new();
        {
            let mut canvas = Canvas::new_recording(&mut commands, 8, 8);
            let saves = canvas.save_count();
            level.playback(&mut canvas);
            assert_eq!(canvas.save_count(), saves);
        }
        let rects = commands
            .iter()
            .filter(|c| matches!(c, DrawCommand::DrawRect { .. }))
            .count();
        assert!(rects > 0);
        assert!(rects <= MAX_NESTED_PICTURE_OPS, "{rects} leaf draws");
        // Every nested command executed records at most itself and the
        // two save/restore pairs that wrap a nested picture.
        assert!(
            commands.len() <= 5 * MAX_NESTED_PICTURE_OPS + 64,
            "{} commands recorded",
            commands.len()
        );
        drop(commands);

        // The allowance is per outermost playback: a later, honest picture
        // is played in full, on the same canvas.
        let mut buffer = PixelBuffer::new(8, 8);
        {
            let mut canvas = Canvas::new_raster(&mut buffer);
            level.playback(&mut canvas);
            assert_eq!(canvas.save_count(), 1);
            let mut recorder = PictureRecorder::new();
            let rec = recorder.begin_recording(Rect::from_xywh(0.0, 0.0, 8.0, 8.0));
            rec.draw_rect(&Rect::from_xywh(4.0, 4.0, 2.0, 2.0), &paint);
            let inner = recorder.finish_recording().unwrap();
            let mut recorder = PictureRecorder::new();
            let rec = recorder.begin_recording(Rect::from_xywh(0.0, 0.0, 8.0, 8.0));
            rec.draw_picture(&inner, None, None);
            recorder.finish_recording().unwrap().playback(&mut canvas);
        }
        assert_eq!(buffer.get_pixel(0, 0).unwrap().red(), 255);
        assert_eq!(buffer.get_pixel(5, 5).unwrap().red(), 255);
    }

    #[test]
    fn test_nesting_up_to_the_limit_is_played() {
        on_small_stack(|| {
            for (depth, drawn) in [
                (0, true),
                (MAX_PICTURE_NESTING_DEPTH, true),
                (MAX_PICTURE_NESTING_DEPTH + 1, false),
            ] {
                let chain = nested_chain(depth);
                let mut buffer = PixelBuffer::new(8, 8);
                {
                    let mut canvas = Canvas::new_raster(&mut buffer);
                    chain.playback(&mut canvas);
                }
                assert_eq!(
                    buffer.get_pixel(4, 4).unwrap().alpha() == 255,
                    drawn,
                    "depth {depth}"
                );
            }
        });
    }

    #[test]
    fn test_dropping_a_shared_nested_picture_keeps_the_other_owner_intact() {
        let inner = nested_chain(3);
        let outer = Arc::new(Picture::from_parts(
            vec![
                DrawCommand::DrawPicture {
                    picture: Arc::clone(&inner),
                    matrix: None,
                    paint: None,
                },
                DrawCommand::Save,
            ],
            Rect::new(0.0, 0.0, 8.0, 8.0),
        ));
        drop(outer);
        // `inner` is still whole and still draws.
        assert_eq!(Arc::strong_count(&inner), 1);
        let mut buffer = PixelBuffer::new(8, 8);
        {
            let mut canvas = Canvas::new_raster(&mut buffer);
            inner.playback(&mut canvas);
        }
        assert_eq!(buffer.get_pixel(4, 4).unwrap().alpha(), 255);
    }
}
