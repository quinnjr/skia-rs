//! Canvas rendering for Lottie animations.
//!
//! This module provides the rendering context and methods for
//! drawing Lottie animations to a canvas.

use crate::animation::{Asset, PrecompAsset};
use crate::layers::{Layer, LayerContent};
use crate::mask;
use crate::shapes::{Shape, StrokeShape, TrimPathShape, opacity_factor};
use crate::transform::Transform;
use skia_rs_core::{Color4f, Matrix, Point, Rect, Scalar};
use skia_rs_paint::{LinearGradient, Paint, Style, TileMode, TwoPointConicalGradient};
use skia_rs_path::{Path, PathMeasure};
use std::collections::HashMap;
use std::sync::Arc;

/// Render context for drawing animations.
pub struct RenderContext<'a> {
    /// Canvas to draw on.
    canvas: &'a mut dyn Canvas,
    /// Transform stack.
    transform_stack: Vec<Matrix>,
    /// Opacity stack.
    opacity_stack: Vec<Scalar>,
    /// Current transform.
    current_transform: Matrix,
    /// Current opacity.
    current_opacity: Scalar,
    /// Frame rate (fps), used to resolve precomp `tm` time remapping
    /// (which is expressed in seconds).
    frame_rate: Scalar,
    /// Bounds of the current composition, used to resolve inverted masks.
    bounds: Rect,
    /// Current precomp nesting depth, guarding against self-referencing or
    /// cyclic `refId` chains (see [`MAX_PRECOMP_DEPTH`]).
    precomp_depth: u32,
    /// Addresses of the precomp assets currently being rendered, outermost
    /// first; re-entering one of them is a `refId` cycle.
    precomp_stack: Vec<usize>,
    /// Remaining precomp instantiations allowed in the current frame (see
    /// [`MAX_PRECOMP_INSTANCES_PER_FRAME`]).
    precomp_budget: u32,
    /// Whether an [`crate::Animation`] frame is in progress (the budget is
    /// then scoped to the whole frame rather than to one top-level layer).
    in_frame: bool,
    /// Per-composition lookup state (layer index map and memoised world
    /// matrices), keyed by the address and length of the composition's
    /// layer list. Inside an [`crate::Animation`] frame the lists are
    /// borrowed for the whole frame and the state is dropped at both frame
    /// boundaries. Between direct [`RenderContext::render_layer`] calls
    /// nothing is borrowed, so state carried from one call to the next is
    /// only reused after it has been checked against the list it is used
    /// with (see [`CompositionCache::position_of`]).
    compositions: HashMap<(usize, usize), CompositionCache>,
    /// Bumped whenever the layer lists may have changed behind the caches:
    /// at each frame boundary and at each direct top-level
    /// [`RenderContext::render_layer`] call. A cache trusts its index map
    /// and its memoised matrices only for the generation it synchronised
    /// with.
    generation: u64,
    /// Layer list (address, length) and frame of the latest direct
    /// top-level [`RenderContext::render_layer`] call. While consecutive
    /// direct calls agree on it the caches are kept, so rendering a layer
    /// list by calling `render_layer` once per layer does not rebuild the
    /// index map for every layer.
    direct_key: Option<(usize, usize, u32)>,
}

#[cfg(test)]
thread_local! {
    /// Number of index maps built on this thread (to pin down that direct
    /// `render_layer` calls reuse them).
    static INDEX_BUILDS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

/// Layer `ind` -> position of the first layer carrying it.
fn build_layer_index(siblings: &[Layer]) -> HashMap<i32, usize> {
    #[cfg(test)]
    INDEX_BUILDS.set(INDEX_BUILDS.get() + 1);
    let mut index = HashMap::with_capacity(siblings.len());
    for (position, layer) in siblings.iter().enumerate() {
        index.entry(layer.index).or_insert(position);
    }
    index
}

/// Lookup state for one composition (one layer list).
///
/// Resolving a layer's `parent` chain by searching the layer list and
/// re-multiplying every ancestor for every layer is cubic in the layer
/// count for a long chain. The index map makes each parent lookup O(1) and
/// the memoised world matrices make each layer's matrix cost one
/// multiplication, so a frame is linear in the layer count.
struct CompositionCache {
    /// Bit pattern of the frame the `world` matrices were computed for.
    frame_bits: u32,
    /// Layer `ind` -> position of the first layer carrying it.
    index: HashMap<i32, usize>,
    /// [`RenderContext::generation`] in which `index` was built from (or
    /// rebuilt against) the layer list; in any later generation its answers
    /// are verified before use.
    index_generation: u64,
    /// Memoised world (ancestor-composed) matrix per layer position, each
    /// stamped with the `epoch` it was computed in.
    world: Vec<(u64, Matrix)>,
    /// Stamp of the currently valid `world` entries. Bumping it invalidates
    /// all of them in constant time.
    epoch: u64,
    /// [`RenderContext::generation`] the current `epoch` belongs to.
    world_generation: u64,
    /// Scratch marks for the chain being resolved (cycle detection).
    visiting: Vec<bool>,
}

impl CompositionCache {
    fn new(siblings: &[Layer], frame: Scalar, generation: u64) -> Self {
        Self {
            frame_bits: frame.to_bits(),
            index: build_layer_index(siblings),
            index_generation: generation,
            // No entry carries stamp 1 yet.
            world: vec![(0, Matrix::IDENTITY); siblings.len()],
            epoch: 1,
            world_generation: generation,
            visiting: vec![false; siblings.len()],
        }
    }

    /// Make the memoised matrices valid for `frame` in `generation`,
    /// discarding them if either differs from what they were computed for.
    const fn sync(&mut self, frame: Scalar, generation: u64) {
        if self.frame_bits != frame.to_bits() || self.world_generation != generation {
            self.frame_bits = frame.to_bits();
            self.world_generation = generation;
            self.epoch += 1;
        }
    }

    /// The memoised world matrix of the layer at `position`, if current.
    fn memoised(&self, position: usize) -> Option<Matrix> {
        let (stamp, matrix) = self.world[position];
        (stamp == self.epoch).then_some(matrix)
    }

    /// Position of the layer a `parent`/`tp` index refers to: the first
    /// layer of `siblings` carrying `index`.
    ///
    /// An index map built in the current `generation` is trusted. One
    /// carried over from an earlier direct `render_layer` call may describe
    /// a list that has since been modified or replaced by another one at
    /// the same address, so its answer is confirmed against `siblings`: a
    /// hit must point at a layer that carries `index`, and a miss is
    /// re-checked with a search. On any disagreement the map is rebuilt
    /// (and is then trusted for the rest of the generation). The one case
    /// this cannot see is a changed list in which the remembered position
    /// still carries `index` but an earlier duplicate of that `ind` has
    /// appeared in front of it.
    fn position_of(&mut self, index: i32, siblings: &[Layer], generation: u64) -> Option<usize> {
        let cached = self.index.get(&index).copied();
        if self.index_generation == generation {
            return cached;
        }
        if let Some(position) = cached
            && siblings.get(position).is_some_and(|l| l.index == index)
        {
            return cached;
        }
        let actual = siblings.iter().position(|l| l.index == index);
        if actual != cached {
            self.index = build_layer_index(siblings);
            self.index_generation = generation;
        }
        actual
    }

    /// World matrix of the layer at `position`: its own transform composed
    /// with its ancestors' (`parent * ... * child`).
    ///
    /// A `parent` cycle is cut at the first layer that would be visited
    /// twice, so every transform on the chain is applied exactly once.
    fn world_matrix(
        &mut self,
        position: usize,
        frame: Scalar,
        siblings: &[Layer],
        generation: u64,
    ) -> Matrix {
        if let Some(matrix) = self.memoised(position) {
            return matrix;
        }

        // Walk up to the nearest ancestor whose matrix is already known (or
        // to a root, or to a cycle), then fill the chain in on the way
        // back down. Iterative: a hostile chain may be very long.
        let mut chain = vec![position];
        self.visiting[position] = true;
        let mut base: Option<Matrix> = None;
        let mut current = position;
        while let Some(parent) = siblings[current]
            .parent
            .and_then(|index| self.position_of(index, siblings, generation))
        {
            if let Some(matrix) = self.memoised(parent) {
                base = Some(matrix);
                break;
            }
            if self.visiting[parent] {
                break; // cycle guard
            }
            self.visiting[parent] = true;
            chain.push(parent);
            current = parent;
        }

        let mut matrix = base;
        for &member in chain.iter().rev() {
            let local = siblings[member].matrix_at(frame);
            let world = matrix.map_or(local, |outer| outer.concat(&local));
            self.world[member] = (self.epoch, world);
            self.visiting[member] = false;
            matrix = Some(world);
        }
        matrix.unwrap_or(Matrix::IDENTITY)
    }
}

/// Position of `layer` within `siblings`, when it is an element of that
/// slice (found by address, in constant time). `None` for a layer that
/// lives elsewhere, e.g. a clone.
fn layer_position(layer: &Layer, siblings: &[Layer]) -> Option<usize> {
    let offset = std::ptr::from_ref(layer)
        .addr()
        .checked_sub(siblings.as_ptr().addr())?;
    let size = std::mem::size_of::<Layer>();
    if offset % size != 0 {
        return None;
    }
    let position = offset / size;
    (position < siblings.len()).then_some(position)
}

/// Maximum precomp nesting depth. A cyclic or self-referencing `refId`
/// chain is bailed out past this cap rather than recursing until the
/// thread stack overflows (mirrors `skia-rs-svg`'s `MAX_USE_DEPTH`
/// convention for `<use>` cycles).
const MAX_PRECOMP_DEPTH: u32 = 64;

/// Maximum number of precomp instantiations rendered per frame. The depth
/// cap alone does not bound the work: a precomp that is referenced several
/// times at each of several nesting levels multiplies out exponentially
/// (ten references at each of ten levels is 10^10 instantiations from a
/// few kilobytes of JSON). Past the budget, further precomps are skipped.
const MAX_PRECOMP_INSTANCES_PER_FRAME: u32 = 10_000;

/// Maximum number of dash intervals a single stroke may be split into,
/// matching Skia's `kMaxDashCount`. Past it the stroke is drawn undashed.
const MAX_DASH_COUNT: Scalar = 1_000_000.0;

/// Canvas trait for rendering.
pub trait Canvas {
    /// Save the current state.
    fn save(&mut self);
    /// Restore the previous state.
    fn restore(&mut self);
    /// Apply a transform.
    fn concat(&mut self, matrix: &Matrix);
    /// Draw a path with a paint.
    fn draw_path(&mut self, path: &Path, paint: &Paint);
    /// Draw a rect with a paint.
    fn draw_rect(&mut self, rect: &Rect, paint: &Paint);
    /// Set clip to a path.
    fn clip_path(&mut self, path: &Path);
    /// Set clip to a rect.
    fn clip_rect(&mut self, rect: &Rect);
    /// Get the current transform.
    fn get_transform(&self) -> Matrix;
    /// Set the transform.
    fn set_transform(&mut self, matrix: &Matrix);
    /// Push an offscreen layer. All draws until the matching [`Canvas::restore`]
    /// go into this layer; on restore it composites onto its parent using
    /// `paint`'s alpha, blend mode, and color filter (`None` = opaque
    /// `SrcOver`, matching `SkCanvas::saveLayer`).
    ///
    /// Default implementation degrades to a plain [`Canvas::save`] (no
    /// offscreen buffer) so existing `Canvas` implementations keep
    /// compiling; conformant compositing (used by track mattes) requires
    /// overriding this.
    fn save_layer(&mut self, paint: Option<&Paint>) {
        let _ = paint;
        self.save();
    }
}

impl<'a> RenderContext<'a> {
    /// Create a new render context.
    pub fn new(canvas: &'a mut dyn Canvas) -> Self {
        Self {
            canvas,
            transform_stack: Vec::new(),
            opacity_stack: Vec::new(),
            current_transform: Matrix::IDENTITY,
            current_opacity: 1.0,
            frame_rate: 30.0,
            bounds: Rect::from_xywh(0.0, 0.0, 100_000.0, 100_000.0),
            precomp_depth: 0,
            precomp_stack: Vec::new(),
            precomp_budget: MAX_PRECOMP_INSTANCES_PER_FRAME,
            in_frame: false,
            compositions: HashMap::new(),
            generation: 0,
            direct_key: None,
        }
    }

    /// Start a frame: resets the per-frame precomp budget and scopes it to
    /// everything rendered until [`RenderContext::end_frame`].
    pub(crate) fn begin_frame(&mut self) {
        self.in_frame = true;
        self.precomp_budget = MAX_PRECOMP_INSTANCES_PER_FRAME;
        self.forget_compositions();
    }

    /// End the frame started by [`RenderContext::begin_frame`].
    pub(crate) fn end_frame(&mut self) {
        self.in_frame = false;
        self.forget_compositions();
    }

    /// Drop all per-composition lookup state.
    fn forget_compositions(&mut self) {
        self.compositions.clear();
        self.direct_key = None;
        self.generation += 1;
    }

    /// Lookup state for the composition whose layer list is `siblings`,
    /// with its memoised matrices valid for `frame`.
    fn composition(&mut self, siblings: &[Layer], frame: Scalar) -> &mut CompositionCache {
        let key = (siblings.as_ptr().addr(), siblings.len());
        let generation = self.generation;
        let cache = self
            .compositions
            .entry(key)
            .or_insert_with(|| CompositionCache::new(siblings, frame, generation));
        // The same precomp can be instantiated at several content frames
        // within one frame (time remap, start offsets), and matrices
        // memoised during an earlier direct call are not reused.
        cache.sync(frame, generation);
        cache
    }

    /// A layer's own transform composed with its ancestor chain (`parent`
    /// index references within `siblings`), guarded against cycles.
    fn world_matrix(&mut self, layer: &Layer, frame: Scalar, siblings: &[Layer]) -> Matrix {
        let generation = self.generation;
        let cache = self.composition(siblings, frame);
        if let Some(position) = layer_position(layer, siblings) {
            return cache.world_matrix(position, frame, siblings, generation);
        }
        // `layer` is not an element of `siblings` (e.g. a clone): compose
        // its own transform onto its parent's world matrix.
        let local = layer.matrix_at(frame);
        layer
            .parent
            .and_then(|index| cache.position_of(index, siblings, generation))
            .map_or(local, |parent| {
                cache
                    .world_matrix(parent, frame, siblings, generation)
                    .concat(&local)
            })
    }

    /// Set the frame rate (fps) used for precomp `tm` remapping.
    pub const fn set_frame_rate(&mut self, fps: Scalar) {
        self.frame_rate = fps;
    }

    /// Set the bounds of the current composition (used to resolve inverted
    /// masks to a finite region).
    pub const fn set_bounds(&mut self, bounds: Rect) {
        self.bounds = bounds;
    }

    /// Save the current state.
    pub fn save(&mut self) {
        self.transform_stack.push(self.current_transform);
        self.opacity_stack.push(self.current_opacity);
        self.canvas.save();
    }

    /// Restore the previous state.
    pub fn restore(&mut self) {
        if let Some(transform) = self.transform_stack.pop() {
            self.current_transform = transform;
        }
        if let Some(opacity) = self.opacity_stack.pop() {
            self.current_opacity = opacity;
        }
        self.canvas.restore();
    }

    /// Push an offscreen compositing layer directly on the underlying
    /// canvas, bypassing [`RenderContext`]'s own transform/opacity stack
    /// (matrix/opacity state is unaffected by a layer push in Skia's
    /// model). Pair with [`RenderContext::restore_layer`]. Used by track
    /// matte compositing.
    fn save_layer(&mut self, paint: Option<&Paint>) {
        self.canvas.save_layer(paint);
    }

    /// Pop a layer pushed via [`RenderContext::save_layer`], compositing it
    /// onto its parent.
    fn restore_layer(&mut self) {
        self.canvas.restore();
    }

    /// Concatenate a transform.
    pub fn concat(&mut self, matrix: &Matrix) {
        self.current_transform = self.current_transform.concat(matrix);
        self.canvas.concat(matrix);
    }

    /// Multiply opacity.
    pub fn multiply_opacity(&mut self, opacity: Scalar) {
        self.current_opacity *= opacity;
    }

    /// Get current opacity.
    #[must_use]
    pub const fn current_opacity(&self) -> Scalar {
        self.current_opacity
    }

    /// Draw a path.
    pub fn draw_path(&mut self, path: &Path, paint: &Paint) {
        self.canvas.draw_path(path, paint);
    }

    /// Draw a rect.
    pub fn draw_rect(&mut self, rect: &Rect, paint: &Paint) {
        self.canvas.draw_rect(rect, paint);
    }

    /// Clip to a path.
    pub fn clip_path(&mut self, path: &Path) {
        self.canvas.clip_path(path);
    }

    /// Clip to a rect.
    pub fn clip_rect(&mut self, rect: &Rect) {
        self.canvas.clip_rect(rect);
    }

    /// Render a layer within a composition (`siblings` is the layer list
    /// of the enclosing composition, needed to resolve `parent` chains).
    ///
    /// Per upstream `Layer.cpp`/`PrecompLayer.cpp`, a layer's own
    /// transform/opacity/masks evaluate at the *unadjusted* composition
    /// frame; only a precomp layer's nested content gets the `st`/`sr`/`tm`
    /// time remap (applied in the `Precomp` branch below).
    pub fn render_layer(
        &mut self,
        layer: &Layer,
        frame: Scalar,
        assets: &HashMap<String, Asset>,
        siblings: &[Layer],
    ) {
        // Called directly (outside `Animation::render_frame`) for a
        // top-level layer: that call gets a fresh precomp budget. Lookup
        // state is kept while consecutive calls render the same layer list
        // at the same frame (the usual loop over a composition's layers),
        // but the lists are not borrowed between calls, so the new
        // generation makes every cache verify its index map before relying
        // on it and recompute its matrices.
        if !self.in_frame && self.precomp_depth == 0 {
            self.precomp_budget = MAX_PRECOMP_INSTANCES_PER_FRAME;
            let key = (siblings.as_ptr().addr(), siblings.len(), frame.to_bits());
            if self.direct_key != Some(key)
                || self.compositions.len() > MAX_PRECOMP_INSTANCES_PER_FRAME as usize
            {
                self.compositions.clear();
                self.direct_key = Some(key);
            }
            self.generation += 1;
        }

        // A legacy `td`-hidden matte source layer is excluded from the main
        // render list (it still renders when pulled in as a matte input by
        // `render_matte_composite`, below).
        if !layer.is_visible_at(frame) || layer.matte_source_hidden {
            return;
        }

        if let Some(mode) = layer
            .matte_mode
            .filter(|m| *m != crate::layers::MatteMode::None)
        {
            let source = {
                let generation = self.generation;
                let cache = self.composition(siblings, frame);
                resolve_matte_source_with(layer, siblings, |index| {
                    cache.position_of(index, siblings, generation)
                })
            };
            if let Some(source) = source {
                // Always composite through the matte, even when the source
                // is not visible at this frame: per sksg::MaskEffect, an
                // empty mask layer means zero coverage — the consumer is
                // masked out entirely (or fully shown, for inverted modes)
                // rather than rendered unmasked.
                self.render_matte_composite(layer, source, mode, frame, assets, siblings);
                return;
            }
        }

        self.render_layer_content(layer, frame, assets, siblings);
    }

    /// Render a layer's own transform/opacity/masks/content, with no matte
    /// handling. Used both for normal layers and (directly, bypassing the
    /// `matte_source_hidden` gate) for matte source/consumer content inside
    /// [`RenderContext::render_matte_composite`].
    fn render_layer_content(
        &mut self,
        layer: &Layer,
        frame: Scalar,
        assets: &HashMap<String, Asset>,
        siblings: &[Layer],
    ) {
        let opacity = layer.opacity_at(frame);

        self.save();

        // Apply layer transform, composed with the parent chain (guarded
        // against cycles).
        let matrix = self.world_matrix(layer, frame, siblings);
        self.concat(&matrix);
        self.multiply_opacity(opacity);

        // Apply masks: Add unions, Subtract subtracts, Intersect
        // intersects (see `mask::build_clip`).
        if layer.has_masks() {
            // The clip is applied in the layer's local space (the layer
            // matrix is already concatenated), so the composition bounds
            // that inverted masks are resolved against must be mapped into
            // that space too.
            let local_bounds = matrix
                .invert()
                .map(|inverse| inverse.map_rect(&self.bounds))
                .filter(|r| {
                    r.left.is_finite()
                        && r.top.is_finite()
                        && r.right.is_finite()
                        && r.bottom.is_finite()
                })
                .unwrap_or(self.bounds);
            if let Some(clip) = mask::build_clip(&layer.masks, frame, local_bounds) {
                self.clip_path(&clip);
            }
        }

        // Render content
        match &layer.content {
            LayerContent::Shape(content) => {
                self.render_shapes(&content.shapes, frame);
            }
            LayerContent::Solid(content) => {
                let rect = Rect::from_xywh(0.0, 0.0, content.width, content.height);
                let mut paint = Paint::new();
                paint.set_color32(content.color);
                paint.set_style(Style::Fill);

                let color = paint.color();
                let adjusted_color =
                    Color4f::new(color.r, color.g, color.b, color.a * self.current_opacity);
                paint.set_color(adjusted_color);

                self.draw_rect(&rect, &paint);
            }
            LayerContent::Precomp(content) => {
                if let Some(Asset::Precomp(precomp)) = assets.get(&content.ref_id) {
                    let content_frame = layer.precomp_content_frame(frame, self.frame_rate);

                    // A precomp layer clips its content to its own size
                    // (the layer's `w`/`h`, falling back to the asset's),
                    // as upstream `PrecompLayer.cpp` does.
                    let usable = |v: &Scalar| *v > 0.0 && v.is_finite();
                    let width = layer.width.filter(usable).unwrap_or(precomp.width);
                    let height = layer.height.filter(usable).unwrap_or(precomp.height);
                    let outer_bounds = self.bounds;
                    if usable(&width) && usable(&height) {
                        let clip = Rect::from_xywh(0.0, 0.0, width, height);
                        self.clip_rect(&clip);
                        // Inverted masks inside the precomp resolve against
                        // the precomp's own bounds.
                        self.bounds = clip;
                    }

                    self.render_precomp(precomp, content_frame, assets);
                    self.bounds = outer_bounds;
                }
            }
            LayerContent::Image(_content) => {
                // Image rendering would require image loading support
            }
            LayerContent::Text(_content) => {
                // Text rendering would require font support
            }
            LayerContent::None => {}
        }

        self.restore();
    }

    /// Composite `layer` through a track matte sourced from `source`,
    /// matching upstream `sksg::MaskEffect::onRender`
    /// (`modules/sksg/src/SkSGMaskEffect.cpp`):
    ///
    /// 1. Push an outer layer.
    /// 2. Render the matte source's content into it (an inner layer with a
    ///    luma color filter, for luma modes, converts its composited RGB
    ///    into mask coverage stored in alpha).
    /// 3. Push an inner layer with blend mode `SrcIn` (normal) or `SrcOut`
    ///    (inverted) and render the consumer's own content into it — on
    ///    restore, this masks the content by the coverage accumulated in
    ///    the outer layer.
    /// 4. Restore the outer layer onto the real backdrop (`SrcOver`).
    #[allow(clippy::too_many_arguments)]
    fn render_matte_composite(
        &mut self,
        layer: &Layer,
        source: &Layer,
        mode: crate::layers::MatteMode,
        frame: Scalar,
        assets: &HashMap<String, Asset>,
        siblings: &[Layer],
    ) {
        use crate::layers::MatteMode;

        let inverted = matches!(mode, MatteMode::AlphaInverted | MatteMode::LumaInverted);
        let luma = matches!(mode, MatteMode::Luma | MatteMode::LumaInverted);

        self.save_layer(None); // outer: accumulates mask coverage, then masked content.

        if luma {
            let mut mask_paint = Paint::new();
            mask_paint.set_color_filter(Some(Arc::new(luma_color_filter())));
            self.save_layer(Some(&mask_paint));
        } else {
            self.save_layer(None);
        }
        // A source outside its in/out range contributes nothing — zero
        // coverage. The SrcIn/SrcOut composite below then masks the
        // consumer out entirely (or shows it fully, when inverted).
        if source.is_visible_at(frame) {
            self.render_layer_content(source, frame, assets, siblings);
        }
        self.restore_layer(); // composite mask coverage into the outer layer.

        let mut content_paint = Paint::new();
        content_paint.set_blend_mode(if inverted {
            skia_rs_paint::BlendMode::SrcOut
        } else {
            skia_rs_paint::BlendMode::SrcIn
        });
        self.save_layer(Some(&content_paint));
        self.render_layer_content(layer, frame, assets, siblings);
        self.restore_layer(); // composite masked content into the outer layer.

        self.restore_layer(); // composite the outer layer onto the real backdrop.
    }

    /// Render a shape layer's items.
    ///
    /// The item tree is first resolved into a flat list of paint
    /// operations (see [`collect_shape_draws`]) in Lottie's top-to-bottom
    /// list order, then painted bottom-up so that the first item in the
    /// JSON ends up on top.
    fn render_shapes(&mut self, shapes: &[Shape], frame: Scalar) {
        let mut draws = Vec::new();
        let scope = ShapeScope {
            frame,
            matrix: Matrix::IDENTITY,
            opacity: self.current_opacity,
            pending_trims: &[],
        };
        // The geometry returned for the (non-existent) parent is unused.
        let _ = collect_shape_draws(shapes, None, &scope, &mut draws);

        for draw in draws.iter().rev() {
            self.save();
            self.concat(&draw.matrix);
            self.draw_path(&draw.path, &draw.paint);
            self.restore();
        }
    }

    /// Render a precomposition.
    fn render_precomp(
        &mut self,
        precomp: &PrecompAsset,
        frame: Scalar,
        assets: &HashMap<String, Asset>,
    ) {
        // Guard against a self-referencing or cyclic `refId` chain: without
        // this cap, a precomp asset that (directly or transitively)
        // references itself would recurse via `render_layer` ->
        // `render_layer_content` -> `render_precomp` until the thread stack
        // overflows and aborts (uncatchable).
        if self.precomp_depth >= MAX_PRECOMP_DEPTH {
            return;
        }
        // A precomp that is already being rendered further up the stack is
        // a cycle: no finite composition contains itself.
        let identity = std::ptr::from_ref(precomp).addr();
        if self.precomp_stack.contains(&identity) {
            return;
        }
        // Bound the total work per frame as well as the depth.
        if self.precomp_budget == 0 {
            return;
        }
        self.precomp_budget -= 1;

        self.precomp_depth += 1;
        self.precomp_stack.push(identity);
        for layer in precomp.layers.iter().rev() {
            if layer.is_visible_at(frame) {
                self.render_layer(layer, frame, assets, &precomp.layers);
            }
        }
        self.precomp_stack.pop();
        self.precomp_depth -= 1;
    }
}

/// One resolved paint operation of a shape layer: `path` filled or stroked
/// with `paint` under `matrix` (relative to the layer).
struct ShapeDraw {
    /// Accumulated group transform, relative to the layer.
    matrix: Matrix,
    /// Merged (and trimmed/dashed) geometry, in the group's own space.
    path: Path,
    /// Fully resolved paint.
    paint: Paint,
}

/// State a shape group inherits from its ancestors.
struct ShapeScope<'a> {
    /// Frame being rendered.
    frame: Scalar,
    /// Accumulated transform of the enclosing groups.
    matrix: Matrix,
    /// Accumulated opacity of the layer and the enclosing groups.
    opacity: Scalar,
    /// Trim-path modifiers of enclosing groups that sit *below* this group
    /// in their own list (nearest group first). They apply to everything
    /// this group paints.
    pending_trims: &'a [&'a TrimPathShape],
}

/// Resolve a list of shape items into paint operations, appended to
/// `draws` in top-to-bottom (JSON list) order, and return the list's
/// geometry in the *parent's* coordinate space.
///
/// This mirrors upstream `ShapeBuilder::attachShape` (`ShapeLayer.cpp`):
///
/// - items are listed top to bottom; a paint (fill/stroke) applies to all
///   geometry that precedes it in its own list, *including* the geometry
///   of preceding child groups (which is why groups return their geometry);
/// - all geometry under one paint is merged into a single path, so
///   overlapping contours interact through the fill rule (holes);
/// - a trim modifier applies to the geometry accumulated before it, to
///   paints anywhere in its list, and to everything painted inside child
///   groups that precede it;
/// - a group's `tr` transform and opacity apply to everything in the group.
fn collect_shape_draws<'s>(
    shapes: &'s [Shape],
    group_transform: Option<&Transform>,
    scope: &ShapeScope<'s>,
    draws: &mut Vec<ShapeDraw>,
) -> Vec<Path> {
    let frame = scope.frame;

    let (mut local, mut local_opacity) = group_transform
        .map_or((Matrix::IDENTITY, 1.0), |transform| {
            (transform.matrix_at(frame), transform.opacity_at(frame))
        });
    for shape in shapes {
        if let Shape::Transform(st) = shape {
            local = local.concat(&st.transform.matrix_at(frame));
            local_opacity *= st.transform.opacity_at(frame);
        }
    }
    let matrix = scope.matrix.concat(&local);
    let opacity = scope.opacity * local_opacity;

    let own_trims: Vec<&TrimPathShape> = shapes
        .iter()
        .filter_map(|shape| match shape {
            Shape::TrimPath(trim) => Some(trim),
            _ => None,
        })
        .collect();
    let mut reached_trims = 0;
    let mut geometry: Vec<Path> = Vec::new();

    for shape in shapes {
        match shape {
            Shape::Rectangle(rect) => geometry.extend(rect.to_path(frame)),
            Shape::Ellipse(ellipse) => geometry.extend(ellipse.to_path(frame)),
            Shape::Path(path_shape) => geometry.extend(path_shape.to_path(frame)),
            Shape::Polystar(star) => geometry.extend(star.to_path(frame)),
            Shape::Group(group) => {
                let mut pending: Vec<&TrimPathShape> = own_trims[reached_trims..].to_vec();
                pending.extend_from_slice(scope.pending_trims);
                let child_scope = ShapeScope {
                    frame,
                    matrix,
                    opacity,
                    pending_trims: &pending,
                };
                geometry.extend(collect_shape_draws(
                    &group.shapes,
                    group.transform.as_ref(),
                    &child_scope,
                    draws,
                ));
            }
            Shape::TrimPath(trim) => {
                geometry = apply_trim(std::mem::take(&mut geometry), trim, frame);
                reached_trims += 1;
            }
            Shape::Fill(_)
            | Shape::Stroke(_)
            | Shape::GradientFill(_)
            | Shape::GradientStroke(_) => {
                let mut painted = geometry.clone();
                for trim in own_trims[reached_trims..].iter().chain(scope.pending_trims) {
                    painted = apply_trim(painted, trim, frame);
                }
                let merged = merge_paths(&painted);
                if merged.is_empty() {
                    continue;
                }
                if let Some((path, paint)) = resolve_shape_paint(shape, merged, frame, opacity) {
                    draws.push(ShapeDraw {
                        matrix,
                        path,
                        paint,
                    });
                }
            }
            _ => {}
        }
    }

    geometry
        .into_iter()
        .map(|path| path.transformed(&local))
        .collect()
}

/// Merge geometry into a single path (upstream `sksg::Merge` in `kMerge`
/// mode), so that one paint covers all of it in a single draw.
fn merge_paths(paths: &[Path]) -> Path {
    if let [single] = paths {
        return single.clone();
    }
    let mut builder = skia_rs_path::PathBuilder::new();
    for path in paths {
        builder.add_path(path);
    }
    builder.build()
}

/// Resolve a paint item (`Fill`, `Stroke`, `GradientFill`,
/// `GradientStroke`) into the final path and paint for `geometry`.
/// Returns `None` for any other shape item.
fn resolve_shape_paint(
    shape: &Shape,
    mut geometry: Path,
    frame: Scalar,
    opacity: Scalar,
) -> Option<(Path, Paint)> {
    let mut paint = Paint::new();

    match shape {
        Shape::Fill(fill) => {
            let color = fill.color_at(frame);
            paint.set_color(Color4f::new(color.r, color.g, color.b, color.a * opacity));
            paint.set_style(Style::Fill);
            geometry.set_fill_type(fill.path_fill_type());
        }
        Shape::GradientFill(gf) => {
            paint.set_style(Style::Fill);
            let alpha = opacity_factor(&gf.opacity, frame) * opacity;
            paint.set_color(Color4f::new(1.0, 1.0, 1.0, alpha));
            if let Some(shader) = build_gradient_shader(
                gf.gradient_type,
                gf.start_point
                    .value_at(frame)
                    .as_vec2()
                    .unwrap_or([0.0, 0.0]),
                gf.end_point.value_at(frame).as_vec2().unwrap_or([0.0, 0.0]),
                &gf.stops_at(frame),
                gf.highlight_length
                    .value_at(frame)
                    .as_scalar()
                    .unwrap_or(0.0),
                gf.highlight_angle
                    .value_at(frame)
                    .as_scalar()
                    .unwrap_or(0.0),
            ) {
                paint.set_shader(Some(shader));
            }
            geometry.set_fill_type(gf.path_fill_type());
        }
        Shape::Stroke(stroke) => {
            let color = stroke.color_at(frame);
            paint.set_color(Color4f::new(color.r, color.g, color.b, color.a * opacity));
            paint.set_style(Style::Stroke);
            paint.set_stroke_width(stroke.width_at(frame));
            paint.set_stroke_cap(stroke.line_cap);
            paint.set_stroke_join(stroke.line_join);
            paint.set_stroke_miter(stroke.miter_limit);
            geometry = apply_dash(&geometry, stroke, frame);
        }
        Shape::GradientStroke(gs) => {
            paint.set_style(Style::Stroke);
            paint.set_stroke_width(gs.width.value_at(frame).as_scalar().unwrap_or(1.0));
            paint.set_stroke_cap(gs.line_cap);
            paint.set_stroke_join(gs.line_join);
            let alpha = opacity_factor(&gs.opacity, frame) * opacity;
            paint.set_color(Color4f::new(1.0, 1.0, 1.0, alpha));
            if let Some(shader) = build_gradient_shader(
                gs.gradient_type,
                gs.start_point
                    .value_at(frame)
                    .as_vec2()
                    .unwrap_or([0.0, 0.0]),
                gs.end_point.value_at(frame).as_vec2().unwrap_or([0.0, 0.0]),
                &gs.stops_at(frame),
                gs.highlight_length
                    .value_at(frame)
                    .as_scalar()
                    .unwrap_or(0.0),
                gs.highlight_angle
                    .value_at(frame)
                    .as_scalar()
                    .unwrap_or(0.0),
            ) {
                paint.set_shader(Some(shader));
            }
        }
        _ => return None,
    }

    Some((geometry, paint))
}

/// Resolve a layer's track matte source, matching upstream
/// `LayerBuilder::buildRenderTree` (`Layer.cpp`): the explicit `tp` index
/// if present, otherwise the layer immediately preceding this one in the
/// layers array (`siblings`) — *not* by `ind` value, by array position,
/// matching upstream's `prev_layer_index`.
///
/// `position_of_index` maps a layer `ind` to the position of the first
/// layer carrying it.
fn resolve_matte_source_with<'s>(
    layer: &Layer,
    siblings: &'s [Layer],
    mut position_of_index: impl FnMut(i32) -> Option<usize>,
) -> Option<&'s Layer> {
    if let Some(explicit) = layer.matte_layer {
        return position_of_index(explicit).and_then(|position| siblings.get(position));
    }
    // Locate the consumer by identity first: `ind` is optional in Lottie,
    // and when layers omit it (all default to 0) an index search would
    // always land on the first layer. The index search remains as a
    // fallback for a `layer` that is a copy rather than an element of
    // `siblings`.
    let position = layer_position(layer, siblings).or_else(|| position_of_index(layer.index))?;
    position
        .checked_sub(1)
        .and_then(|previous| siblings.get(previous))
}

/// [`resolve_matte_source_with`] using a linear search of `siblings`.
#[cfg(test)]
fn resolve_matte_source<'s>(layer: &Layer, siblings: &'s [Layer]) -> Option<&'s Layer> {
    resolve_matte_source_with(layer, siblings, |index| {
        siblings.iter().position(|l| l.index == index)
    })
}

/// `SkLumaColorFilter`: converts RGB to a single alpha channel via
/// BT.709 luma weights, zeroing RGB. Applied at layer-composite time (see
/// [`RenderContext::render_matte_composite`]) so the accumulated mask
/// layer's RGB becomes mask *coverage* stored in alpha.
const fn luma_color_filter() -> skia_rs_paint::ColorMatrixFilter {
    #[rustfmt::skip]
    let m: [Scalar; 20] = [
        0.0,    0.0,    0.0,    0.0, 0.0,
        0.0,    0.0,    0.0,    0.0, 0.0,
        0.0,    0.0,    0.0,    0.0, 0.0,
        0.2126, 0.7152, 0.0722, 0.0, 0.0,
    ];
    skia_rs_paint::ColorMatrixFilter::new(m)
}

/// Apply a trim-path shape to the collected geometry, matching upstream
/// `ShapeBuilder::AttachTrimGeometryEffect` (`TrimPaths.cpp`):
///
/// - `m:1` ("Trim Multiple Shapes: Simultaneously", upstream `kParallel`,
///   the default) — each geometry is trimmed independently with the same
///   start/stop.
/// - `m:2` ("Trim Multiple Shapes: Individually", upstream `kSerial`) —
///   all geometry is merged into a single path and ONE trim is applied
///   across the combined length (`SkTrimPE` parameterizes by total length
///   across contours, which [`PathMeasure::get_segment`] matches, so the
///   trim span crosses path boundaries).
fn apply_trim(paths: Vec<Path>, trim: &TrimPathShape, frame: Scalar) -> Vec<Path> {
    let (start_t, stop_t, inverted) = trim.resolved_at(frame);

    if trim.mode == 2 && paths.len() > 1 {
        let mut builder = skia_rs_path::PathBuilder::new();
        for p in &paths {
            builder.add_path(p);
        }
        return vec![trim_path(&builder.build(), start_t, stop_t, inverted)];
    }

    paths
        .into_iter()
        .map(|p| trim_path(&p, start_t, stop_t, inverted))
        .collect()
}

/// Trim a path to the `[start, stop]` fraction of its length (both in
/// `0..=1`) using path measure, matching `SkTrimPathEffect` semantics. When
/// `inverted`, the *complement* interval (`[0,start] U [stop,1]`) is kept
/// instead (`SkTrimPathEffect::Mode::kInverted`).
fn trim_path(path: &Path, start: Scalar, stop: Scalar, inverted: bool) -> Path {
    if !inverted && start <= 0.0 && stop >= 1.0 {
        return path.clone();
    }
    if !inverted && start >= stop {
        return Path::default();
    }

    let measure = PathMeasure::new(path);
    let len = measure.length();
    if len <= 0.0 {
        return path.clone();
    }

    if inverted {
        let head = if start > 0.0 {
            measure.get_segment(0.0, start * len)
        } else {
            None
        };
        let tail = if stop < 1.0 {
            measure.get_segment(stop * len, len)
        } else {
            None
        };
        let mut builder = skia_rs_path::PathBuilder::new();
        match (tail, head) {
            // On a closed contour the kept interval wraps through the start
            // point: emit it as ONE contour (tail, then head continuing
            // from the tail's end) so a stroke has no cap/seam there, as
            // `SkTrimPathEffect` does for closed contours.
            (Some(tail), Some(head)) if path.is_closed() && path.contour_count() == 1 => {
                builder.add_path(&tail);
                for element in &head {
                    match element {
                        // The head starts where the tail ended.
                        skia_rs_path::PathElement::Move(_) | skia_rs_path::PathElement::Close => {}
                        skia_rs_path::PathElement::Line(p) => {
                            builder.line_to(p.x, p.y);
                        }
                        skia_rs_path::PathElement::Quad(c, p) => {
                            builder.quad_to(c.x, c.y, p.x, p.y);
                        }
                        skia_rs_path::PathElement::Conic(c, p, w) => {
                            builder.conic_to(c.x, c.y, p.x, p.y, w);
                        }
                        skia_rs_path::PathElement::Cubic(c1, c2, p) => {
                            builder.cubic_to(c1.x, c1.y, c2.x, c2.y, p.x, p.y);
                        }
                    }
                }
            }
            (tail, head) => {
                if let Some(head) = head {
                    builder.add_path(&head);
                }
                if let Some(tail) = tail {
                    builder.add_path(&tail);
                }
            }
        }
        builder.build()
    } else {
        measure
            .get_segment(start * len, stop * len)
            .unwrap_or_default()
    }
}

/// Apply a stroke's dash pattern (if any) to a path, splitting it into
/// dash segments via `DashEffect`.
///
/// The intervals come straight from (possibly animated, possibly hostile)
/// JSON, so they are validated first: a pattern that is not finite and
/// non-negative, or that would split the path into more than
/// [`MAX_DASH_COUNT`] pieces (e.g. a dash animating up from zero), leaves
/// the stroke undashed instead of generating unbounded geometry.
fn apply_dash(path: &Path, stroke: &StrokeShape, frame: Scalar) -> Path {
    let Some(intervals) = stroke.dash_intervals_at(frame) else {
        return path.clone();
    };
    let Some(period) = dash_period(path, &intervals) else {
        return path.clone();
    };
    // The pattern repeats every `period`, so the phase can be reduced into
    // one period; a non-finite phase reads as no offset.
    let phase = stroke.dash_offset_at(frame);
    let phase = if phase.is_finite() {
        phase.rem_euclid(period)
    } else {
        0.0
    };

    skia_rs_path::DashEffect::new(intervals, phase).map_or_else(
        || path.clone(),
        |dash| {
            use skia_rs_path::PathEffect;
            dash.apply(path).unwrap_or_else(|| path.clone())
        },
    )
}

/// Validate a dash pattern against `path` and return its period (the
/// length after which it repeats), or `None` when the pattern must not be
/// applied.
fn dash_period(path: &Path, intervals: &[Scalar]) -> Option<Scalar> {
    if intervals.iter().any(|v| !v.is_finite() || *v < 0.0) {
        return None;
    }
    let sum: Scalar = intervals.iter().sum();
    if !(sum > 0.0 && sum.is_finite()) {
        return None;
    }

    let count = Scalar::from(u16::try_from(intervals.len()).ok()?);
    let length = PathMeasure::new(path).length();
    // `length / sum` repetitions of `count` intervals each; a NaN estimate
    // is rejected along with an excessive one.
    let dash_count = length / sum * count;
    if dash_count.is_nan() || dash_count > MAX_DASH_COUNT {
        return None;
    }

    // An odd interval count repeats only after two passes (on/off roles
    // swap on the second pass).
    Some(if intervals.len().is_multiple_of(2) {
        sum
    } else {
        sum * 2.0
    })
}

/// Build a gradient shader from resolved Lottie gradient parameters.
///
/// For radial gradients, matches upstream `GradientAdapter::onSync`
/// (`Gradient.cpp`): `highlight_length`/`highlight_angle` define a focal
/// point, producing a two-point conical gradient.
#[allow(clippy::too_many_arguments)]
fn build_gradient_shader(
    gradient_type: i32,
    start: [Scalar; 2],
    end: [Scalar; 2],
    stops: &[(Scalar, Color4f)],
    highlight_length: Scalar,
    highlight_angle: Scalar,
) -> Option<Arc<dyn skia_rs_paint::Shader>> {
    if stops.is_empty() {
        return None;
    }

    let colors: Vec<Color4f> = stops.iter().map(|(_, c)| *c).collect();
    let positions: Vec<Scalar> = stops.iter().map(|(t, _)| *t).collect();

    let s = Point::new(start[0], start[1]);
    let e = Point::new(end[0], end[1]);

    if gradient_type == 2 {
        // Radial.
        let angle_rad = highlight_angle.to_radians();
        let (sin, cos) = angle_rad.sin_cos();
        // Rotate `e` around `s` by `highlight_angle` degrees.
        let ex = e.x - s.x;
        let ey = e.y - s.y;
        let rotated_e = Point::new(
            ey.mul_add(-sin, ex.mul_add(cos, s.x)),
            ey.mul_add(cos, ex.mul_add(sin, s.y)),
        );

        let eps = 1e-4;
        let h_len = (highlight_length * 0.01).clamp(-1.0 + eps, 1.0 - eps);
        let focal = Point::new(
            (rotated_e.x - s.x).mul_add(h_len, s.x),
            (rotated_e.y - s.y).mul_add(h_len, s.y),
        );
        let end_radius = (rotated_e.x - s.x).hypot(rotated_e.y - s.y);

        Some(Arc::new(TwoPointConicalGradient::new(
            focal,
            0.0,
            s,
            end_radius,
            colors,
            Some(positions),
            TileMode::Clamp,
        )))
    } else {
        Some(Arc::new(LinearGradient::new(
            s,
            e,
            colors,
            Some(positions),
            TileMode::Clamp,
        )))
    }
}

/// Simple canvas implementation using skia-rs-canvas.
pub struct SkiaCanvas<'c, 'a> {
    inner: &'c mut skia_rs_canvas::Canvas<'a>,
}

impl<'c, 'a> SkiaCanvas<'c, 'a> {
    /// Create a new Skia canvas wrapper.
    pub const fn new(canvas: &'c mut skia_rs_canvas::Canvas<'a>) -> Self {
        Self { inner: canvas }
    }
}

impl Canvas for SkiaCanvas<'_, '_> {
    fn save(&mut self) {
        self.inner.save();
    }

    fn restore(&mut self) {
        self.inner.restore();
    }

    fn concat(&mut self, matrix: &Matrix) {
        self.inner.concat(matrix);
    }

    fn draw_path(&mut self, path: &Path, paint: &Paint) {
        self.inner.draw_path(path, paint);
    }

    fn draw_rect(&mut self, rect: &Rect, paint: &Paint) {
        self.inner.draw_rect(rect, paint);
    }

    fn clip_path(&mut self, path: &Path) {
        self.inner
            .clip_path(path, skia_rs_canvas::ClipOp::Intersect, true);
    }

    fn clip_rect(&mut self, rect: &Rect) {
        self.inner
            .clip_rect(rect, skia_rs_canvas::ClipOp::Intersect, true);
    }

    fn get_transform(&self) -> Matrix {
        *self.inner.total_matrix()
    }

    fn set_transform(&mut self, matrix: &Matrix) {
        self.inner.set_matrix(matrix);
    }

    fn save_layer(&mut self, paint: Option<&Paint>) {
        let rec = skia_rs_canvas::SaveLayerRec {
            bounds: None,
            paint,
            flags: skia_rs_canvas::SaveLayerFlags::NONE,
        };
        self.inner.save_layer(&rec);
    }
}

#[cfg(test)]
#[allow(
    clippy::float_cmp,
    reason = "tests assert exact keyframe/interpolation output values, not tolerances"
)]
mod tests {
    use super::*;
    use crate::animation::Animation;
    use skia_rs_canvas::Canvas as RasterCanvas;
    use skia_rs_canvas::PixelBuffer;
    use skia_rs_path::FillType;

    /// A draw call captured by [`RecordingCanvas`].
    #[derive(Debug, Clone)]
    struct Draw {
        /// Geometry as passed to the canvas (local space).
        path: Path,
        /// Paint as passed to the canvas.
        paint: Paint,
        /// Total canvas matrix at the time of the call.
        matrix: Matrix,
    }

    impl Draw {
        fn rgb(&self) -> [Scalar; 3] {
            let c = self.paint.color();
            [c.r, c.g, c.b]
        }

        /// Where the local origin lands on the canvas.
        fn origin(&self) -> [Scalar; 2] {
            let p = self.matrix.map_point(Point::new(0.0, 0.0));
            [p.x, p.y]
        }

        fn bounds(&self) -> [Scalar; 4] {
            let b = self.path.bounds();
            [b.left, b.top, b.right, b.bottom]
        }

        fn length(&self) -> Scalar {
            PathMeasure::new(&self.path).length()
        }
    }

    /// Canvas that records what is drawn and clipped, with the matrix in
    /// effect at each call.
    #[derive(Default)]
    struct RecordingCanvas {
        matrix: Option<Matrix>,
        stack: Vec<Matrix>,
        draws: Vec<Draw>,
        rects: Vec<(Rect, Paint, Matrix)>,
        clip_paths: Vec<(Path, Matrix)>,
        clip_rects: Vec<(Rect, Matrix)>,
        concats: Vec<Matrix>,
    }

    impl RecordingCanvas {
        fn total(&self) -> Matrix {
            self.matrix.unwrap_or(Matrix::IDENTITY)
        }

        fn render(json: &str, frame: Scalar) -> Self {
            let anim = Animation::from_json(json).unwrap();
            let mut canvas = Self::default();
            let mut ctx = RenderContext::new(&mut canvas);
            anim.render_frame(&mut ctx, frame);
            canvas
        }
    }

    impl Canvas for RecordingCanvas {
        fn save(&mut self) {
            self.stack.push(self.total());
        }

        fn restore(&mut self) {
            if let Some(m) = self.stack.pop() {
                self.matrix = Some(m);
            }
        }

        fn concat(&mut self, matrix: &Matrix) {
            self.concats.push(*matrix);
            self.matrix = Some(self.total().concat(matrix));
        }

        fn draw_path(&mut self, path: &Path, paint: &Paint) {
            self.draws.push(Draw {
                path: path.clone(),
                paint: paint.clone(),
                matrix: self.total(),
            });
        }

        fn draw_rect(&mut self, rect: &Rect, paint: &Paint) {
            self.rects.push((*rect, paint.clone(), self.total()));
        }

        fn clip_path(&mut self, path: &Path) {
            self.clip_paths.push((path.clone(), self.total()));
        }

        fn clip_rect(&mut self, rect: &Rect) {
            self.clip_rects.push((*rect, self.total()));
        }

        fn get_transform(&self) -> Matrix {
            self.total()
        }

        fn set_transform(&mut self, matrix: &Matrix) {
            self.matrix = Some(*matrix);
        }
    }

    /// Render `json` at `frame` into a real raster buffer.
    fn rasterize(json: &str, frame: Scalar, width: i32, height: i32) -> PixelBuffer {
        let anim = Animation::from_json(json).unwrap();
        let mut buffer = PixelBuffer::new(width, height);
        {
            let mut raster = RasterCanvas::new_raster(&mut buffer);
            let mut canvas = SkiaCanvas::new(&mut raster);
            let mut ctx = RenderContext::new(&mut canvas);
            anim.render_frame(&mut ctx, frame);
        }
        buffer
    }

    const RED: &str = r#"{"ty":"fl","c":{"a":0,"k":[1,0,0,1]},"o":{"a":0,"k":100}}"#;
    const BLUE: &str = r#"{"ty":"fl","c":{"a":0,"k":[0,0,1,1]},"o":{"a":0,"k":100}}"#;
    const BLUE_STROKE: &str =
        r#"{"ty":"st","c":{"a":0,"k":[0,0,1,1]},"o":{"a":0,"k":100},"w":{"a":0,"k":4}}"#;
    /// Open horizontal line from (0,0) to (100,0).
    const LINE_100: &str = r#"{"ty":"sh","ks":{"a":0,"k":{
        "i":[[0,0],[0,0]],"o":[[0,0],[0,0]],"v":[[0,0],[100,0]],"c":false}}}"#;

    /// Rectangle shape item centred at (`cx`, `cy`).
    fn rc(cx: Scalar, cy: Scalar, w: Scalar, h: Scalar, extra: &str) -> String {
        format!(r#"{{"ty":"rc","p":{{"a":0,"k":[{cx},{cy}]}},"s":{{"a":0,"k":[{w},{h}]}}{extra}}}"#)
    }

    fn group(items: &[&str]) -> String {
        format!(r#"{{"ty":"gr","it":[{}]}}"#, items.join(","))
    }

    /// One shape layer (with `layer_extra` spliced into the layer object).
    fn shape_layer(shapes: &[&str], layer_extra: &str) -> String {
        format!(
            r#"{{"ty":4,"ip":0,"op":60,"shapes":[{}]{layer_extra}}}"#,
            shapes.join(",")
        )
    }

    /// A 100x100, 60-frame animation with the given layers and assets.
    fn animation(layers: &[&str], assets: &str) -> String {
        format!(
            r#"{{"v":"5.5.7","fr":30,"ip":0,"op":60,"w":100,"h":100,
                "assets":[{assets}],"layers":[{}]}}"#,
            layers.join(",")
        )
    }

    fn shapes_animation(shapes: &[&str]) -> String {
        animation(&[&shape_layer(shapes, "")], "")
    }

    #[test]
    fn test_render_context() {
        let mut canvas = RecordingCanvas::default();
        let mut ctx = RenderContext::new(&mut canvas);

        ctx.save();
        ctx.multiply_opacity(0.5);
        assert_eq!(ctx.current_opacity(), 0.5);
        ctx.restore();
        assert_eq!(ctx.current_opacity(), 1.0);
    }

    #[test]
    fn test_opacity_stack() {
        let mut canvas = RecordingCanvas::default();
        let mut ctx = RenderContext::new(&mut canvas);

        ctx.multiply_opacity(0.5);
        ctx.save();
        ctx.multiply_opacity(0.5);
        assert_eq!(ctx.current_opacity(), 0.25);
        ctx.restore();
        assert_eq!(ctx.current_opacity(), 0.5);
    }

    fn layer_at(index: i32, parent: Option<i32>, x: Scalar, y: Scalar) -> Layer {
        use crate::model::LayerModel;
        let json = format!(
            r#"{{"ty":4,"nm":"l","ind":{index},"ip":0,"op":100,
                "ks":{{"p":{{"a":0,"k":[{x},{y}]}}}} }}"#
        );
        let mut model: LayerModel = serde_json::from_str(&json).unwrap();
        model.parent = parent;
        Layer::from_lottie(&model)
    }

    #[test]
    fn test_parenting_composes_ancestor_translation() {
        let parent = layer_at(1, None, 100.0, 100.0);
        let child = layer_at(2, Some(1), 10.0, 10.0);
        let siblings = vec![parent, child.clone()];

        let mut canvas = RecordingCanvas::default();
        let mut ctx = RenderContext::new(&mut canvas);
        // Both as an element of the layer list and as a detached copy.
        for layer in [&siblings[1], &child] {
            let m = ctx.world_matrix(layer, 0.0, &siblings);
            let origin = m.map_point(skia_rs_core::Point::new(0.0, 0.0));
            assert_eq!([origin.x, origin.y], [110.0, 110.0]);
        }
    }

    #[test]
    fn test_parenting_cycle_guard_terminates() {
        // Two layers that (incorrectly) reference each other as parents.
        let a = layer_at(1, Some(2), 5.0, 0.0);
        let b = layer_at(2, Some(1), 0.0, 5.0);
        let siblings = vec![a, b];

        // Must terminate; each transform is applied exactly once.
        let mut canvas = RecordingCanvas::default();
        let mut ctx = RenderContext::new(&mut canvas);
        let m = ctx.world_matrix(&siblings[0], 0.0, &siblings);
        let origin = m.map_point(skia_rs_core::Point::new(0.0, 0.0));
        assert_eq!([origin.x, origin.y], [5.0, 5.0]);
        // The cycle was cut at `b` (the layer whose parent closes it), so
        // within this frame `b` acts as the chain's root.
        let m = ctx.world_matrix(&siblings[1], 0.0, &siblings);
        let origin = m.map_point(skia_rs_core::Point::new(0.0, 0.0));
        assert_eq!([origin.x, origin.y], [0.0, 5.0]);

        // A layer that is its own parent is just itself.
        let own = vec![layer_at(1, Some(1), 3.0, 4.0)];
        let m = ctx.world_matrix(&own[0], 0.0, &own);
        let origin = m.map_point(skia_rs_core::Point::new(0.0, 0.0));
        assert_eq!([origin.x, origin.y], [3.0, 4.0]);
    }

    /// Rendering a layer list by calling `render_layer` once per layer
    /// (outside `Animation::render_frame`) must not rebuild the list's
    /// index map for every layer — that was quadratic in the layer count.
    #[test]
    fn test_direct_render_layer_calls_reuse_the_composition_index() {
        const LAYERS: i32 = 2_000;

        // A parent chain, so every layer needs the index map.
        let mut layers = vec![layer_at(1, None, 1.0, 0.0)];
        for ind in 2..=LAYERS {
            layers.push(layer_at(ind, Some(ind - 1), 1.0, 0.0));
        }
        let assets = HashMap::new();

        let mut canvas = RecordingCanvas::default();
        let mut ctx = RenderContext::new(&mut canvas);
        let builds = || INDEX_BUILDS.get();
        let before = builds();
        for layer in layers.iter().rev() {
            ctx.render_layer(layer, 0.0, &assets, &layers);
        }
        assert_eq!(builds() - before, 1, "one index map for the whole list");
        // The deepest layer still composes its whole chain.
        let m = ctx.world_matrix(&layers[layers.len() - 1], 0.0, &layers);
        assert_eq!(m.map_point(Point::new(0.0, 0.0)).x, 2_000.0);

        // Another frame of the same list starts over, once.
        for layer in &layers {
            ctx.render_layer(layer, 1.0, &assets, &layers);
        }
        assert_eq!(builds() - before, 2);
    }

    /// State kept between direct `render_layer` calls is never trusted
    /// blindly: nothing is borrowed between the calls, so the layer list
    /// may have been modified, or replaced by another one that happens to
    /// live at the same address.
    #[test]
    fn test_direct_render_layer_calls_notice_changed_layer_lists() {
        // A solid parented to a null layer; the solid's rect records the
        // world matrix.
        let solid = |index: i32, parent: i32| -> Layer {
            let json = format!(
                r##"{{"ty":1,"ind":{index},"parent":{parent},"ip":0,"op":100,
                    "sc":"#ff0000","sw":4,"sh":4,"ks":{{"p":{{"a":0,"k":[1,2]}}}}}}"##
            );
            Layer::from_lottie(&serde_json::from_str(&json).unwrap())
        };
        let assets = HashMap::new();
        let mut canvas = RecordingCanvas::default();
        {
            let mut ctx = RenderContext::new(&mut canvas);

            let mut layers = vec![layer_at(1, None, 100.0, 0.0), solid(2, 1)];
            ctx.render_layer(&layers[1], 0.0, &assets, &layers);

            // Same list, same frame, parent moved: the matrix follows.
            layers[0] = layer_at(1, None, 200.0, 0.0);
            ctx.render_layer(&layers[1], 0.0, &assets, &layers);

            // The parent now carries another `ind` and the solid refers to
            // that one: a remembered "1 -> position 0" must not be used,
            // and "7" must be found although the old map never had it.
            layers[0] = layer_at(7, None, 300.0, 0.0);
            layers[1] = solid(2, 7);
            ctx.render_layer(&layers[1], 0.0, &assets, &layers);

            // The parent moved to another position.
            layers.swap(0, 1);
            ctx.render_layer(&layers[0], 0.0, &assets, &layers);

            // The remembered parent is gone: the layer stands alone.
            layers[1] = layer_at(9, None, 400.0, 0.0);
            ctx.render_layer(&layers[0], 0.0, &assets, &layers);
        }
        let xs: Vec<Scalar> = canvas
            .rects
            .iter()
            .map(|(_, _, m)| m.map_point(Point::new(0.0, 0.0)).x)
            .collect();
        assert_eq!(xs, vec![101.0, 201.0, 301.0, 301.0, 1.0]);
    }

    // ---- Shape z-order -------------------------------------------------

    /// Lottie lists shape items top to bottom: the FIRST group is on top,
    /// so it must be painted LAST.
    #[test]
    fn test_first_shape_group_is_painted_on_top() {
        let red_group = group(&[&rc(50.0, 50.0, 40.0, 40.0, ""), RED]);
        let blue_group = group(&[&rc(50.0, 50.0, 100.0, 100.0, ""), BLUE]);
        let json = shapes_animation(&[&red_group, &blue_group]);

        let canvas = RecordingCanvas::render(&json, 0.0);
        let order: Vec<[Scalar; 3]> = canvas.draws.iter().map(Draw::rgb).collect();
        assert_eq!(order, vec![[0.0, 0.0, 1.0], [1.0, 0.0, 0.0]]);

        // And on real pixels: the small red square shows over the blue one.
        let buffer = rasterize(&json, 0.0, 100, 100);
        let centre = buffer.get_pixel(50, 50).unwrap();
        assert!(centre.red() > 200 && centre.blue() < 50, "got {centre:?}");
        let edge = buffer.get_pixel(5, 5).unwrap();
        assert!(edge.blue() > 200 && edge.red() < 50, "got {edge:?}");
    }

    /// Paints in one group follow list order too: whichever of fill/stroke
    /// is listed first is on top (painted last).
    #[test]
    fn test_fill_and_stroke_follow_list_order() {
        let rect = rc(50.0, 50.0, 40.0, 40.0, "");

        let fill_on_top = shapes_animation(&[&group(&[&rect, RED, BLUE_STROKE])]);
        let canvas = RecordingCanvas::render(&fill_on_top, 0.0);
        let styles: Vec<Style> = canvas.draws.iter().map(|d| d.paint.style()).collect();
        assert_eq!(styles, vec![Style::Stroke, Style::Fill]);

        let stroke_on_top = shapes_animation(&[&group(&[&rect, BLUE_STROKE, RED])]);
        let canvas = RecordingCanvas::render(&stroke_on_top, 0.0);
        let styles: Vec<Style> = canvas.draws.iter().map(|d| d.paint.style()).collect();
        assert_eq!(styles, vec![Style::Fill, Style::Stroke]);
    }

    // ---- Merged geometry -----------------------------------------------

    /// Two contours under one fill are ONE draw of a merged path, so the
    /// opposite-winding inner contour cuts a hole.
    #[test]
    fn test_compound_geometry_is_merged_so_holes_survive() {
        let outer = rc(50.0, 50.0, 100.0, 100.0, "");
        let inner = rc(50.0, 50.0, 50.0, 50.0, r#","d":3"#);
        let json = shapes_animation(&[&group(&[&outer, &inner, RED])]);

        let canvas = RecordingCanvas::render(&json, 0.0);
        assert_eq!(canvas.draws.len(), 1, "one fill => one draw call");
        assert_eq!(canvas.draws[0].path.contour_count(), 2);
        assert_eq!(canvas.draws[0].path.fill_type(), FillType::Winding);

        let buffer = rasterize(&json, 0.0, 100, 100);
        let hole = buffer.get_pixel(50, 50).unwrap();
        assert_eq!(
            hole.alpha(),
            0,
            "the inner contour must cut a hole, got {hole:?}"
        );
        let ring = buffer.get_pixel(10, 10).unwrap();
        assert!(ring.alpha() > 200 && ring.red() > 200, "got {ring:?}");
    }

    /// The fill rule applies across the merged contours: even-odd cuts a
    /// hole even when both contours wind the same way.
    #[test]
    fn test_even_odd_fill_rule_applies_across_merged_contours() {
        let outer = rc(50.0, 50.0, 100.0, 100.0, "");
        let inner = rc(50.0, 50.0, 50.0, 50.0, "");
        let even_odd = r#"{"ty":"fl","r":2,"c":{"a":0,"k":[1,0,0,1]},"o":{"a":0,"k":100}}"#;
        let json = shapes_animation(&[&group(&[&outer, &inner, even_odd])]);

        let canvas = RecordingCanvas::render(&json, 0.0);
        assert_eq!(canvas.draws.len(), 1);
        assert_eq!(canvas.draws[0].path.fill_type(), FillType::EvenOdd);

        let buffer = rasterize(&json, 0.0, 100, 100);
        assert_eq!(buffer.get_pixel(50, 50).unwrap().alpha(), 0);
        assert!(buffer.get_pixel(10, 10).unwrap().alpha() > 200);

        // Same geometry with the default non-zero rule: no hole.
        let json = shapes_animation(&[&group(&[&outer, &inner, RED])]);
        let buffer = rasterize(&json, 0.0, 100, 100);
        assert!(buffer.get_pixel(50, 50).unwrap().alpha() > 200);
    }

    // ---- Paints and modifiers across group nesting ---------------------

    /// The standard AE layout: Trim Paths at the layer root, below a group
    /// that holds the path and its stroke. The trim must reach the stroke.
    #[test]
    fn test_root_trim_applies_to_strokes_in_preceding_groups() {
        let trim = r#"{"ty":"tm","s":{"a":0,"k":0},"e":{"a":0,"k":50},"o":{"a":0,"k":0}}"#;
        let stroked_line = group(&[LINE_100, BLUE_STROKE]);

        let json = shapes_animation(&[&stroked_line, trim]);
        let canvas = RecordingCanvas::render(&json, 0.0);
        assert_eq!(canvas.draws.len(), 1);
        let length = canvas.draws[0].length();
        assert!(
            (length - 50.0).abs() < 0.01,
            "expected a half line, got {length}"
        );

        // A trim only reaches geometry listed before it: a group that
        // FOLLOWS the trim is left whole.
        let json = shapes_animation(&[trim, &stroked_line]);
        let canvas = RecordingCanvas::render(&json, 0.0);
        assert_eq!(canvas.draws.len(), 1);
        let length = canvas.draws[0].length();
        assert!(
            (length - 100.0).abs() < 0.01,
            "expected the full line, got {length}"
        );
    }

    /// A trim listed after the paint in the same group still trims it.
    #[test]
    fn test_trim_listed_after_stroke_in_same_group_applies() {
        let trim = r#"{"ty":"tm","s":{"a":0,"k":0},"e":{"a":0,"k":25},"o":{"a":0,"k":0}}"#;
        let json = shapes_animation(&[&group(&[LINE_100, BLUE_STROKE, trim])]);
        let canvas = RecordingCanvas::render(&json, 0.0);
        assert_eq!(canvas.draws.len(), 1);
        assert!((canvas.draws[0].length() - 25.0).abs() < 0.01);
    }

    /// A fill at the parent level paints the geometry of preceding child
    /// groups, positioned by each child group's transform.
    #[test]
    fn test_parent_fill_paints_child_group_geometry() {
        let moved = r#"{"ty":"tr","p":{"a":0,"k":[30,40]}}"#;
        let geometry_only = group(&[&rc(0.0, 0.0, 10.0, 10.0, ""), moved]);
        let json = shapes_animation(&[&geometry_only, RED]);

        let canvas = RecordingCanvas::render(&json, 0.0);
        assert_eq!(canvas.draws.len(), 1);
        let draw = &canvas.draws[0];
        assert_eq!(draw.rgb(), [1.0, 0.0, 0.0]);
        // The fill lives at the root, so it draws untransformed; the
        // geometry carries the child group's translation.
        assert_eq!(draw.origin(), [0.0, 0.0]);
        assert_eq!(draw.bounds(), [25.0, 35.0, 35.0, 45.0]);
    }

    /// A fill inside a group draws under the group's transform and
    /// opacity.
    #[test]
    fn test_group_transform_and_opacity_apply_to_group_paints() {
        let tr = r#"{"ty":"tr","p":{"a":0,"k":[30,40]},"o":{"a":0,"k":50}}"#;
        let json = shapes_animation(&[&group(&[&rc(0.0, 0.0, 10.0, 10.0, ""), RED, tr])]);

        let canvas = RecordingCanvas::render(&json, 0.0);
        assert_eq!(canvas.draws.len(), 1);
        let draw = &canvas.draws[0];
        assert_eq!(draw.origin(), [30.0, 40.0]);
        assert_eq!(draw.bounds(), [-5.0, -5.0, 5.0, 5.0]);
        assert_eq!(draw.paint.color().a, 0.5);
    }

    /// Paints listed before any geometry have nothing to paint.
    #[test]
    fn test_paint_before_geometry_draws_nothing() {
        let json = shapes_animation(&[RED, &rc(50.0, 50.0, 10.0, 10.0, "")]);
        let canvas = RecordingCanvas::render(&json, 0.0);
        assert!(canvas.draws.is_empty());
    }

    // ---- Gradients -----------------------------------------------------

    #[test]
    fn test_gradient_fill_uses_s_and_e_points_end_to_end() {
        // Horizontal red -> blue gradient across the canvas, with the
        // start/end points under Lottie's real "s"/"e" keys.
        let gradient = r#"{"ty":"gf","t":1,
            "s":{"a":0,"k":[0,50]},"e":{"a":0,"k":[100,50]},
            "g":{"p":2,"k":{"a":0,"k":[0,1,0,0,1,0,0,1]}},
            "o":{"a":0,"k":100}}"#;
        let json = shapes_animation(&[&group(&[&rc(50.0, 50.0, 100.0, 100.0, ""), gradient])]);

        let canvas = RecordingCanvas::render(&json, 0.0);
        assert_eq!(canvas.draws.len(), 1);
        assert!(canvas.draws[0].paint.has_shader());

        let buffer = rasterize(&json, 0.0, 100, 100);
        let left = buffer.get_pixel(5, 50).unwrap();
        let right = buffer.get_pixel(95, 50).unwrap();
        assert!(left.red() > 200 && left.blue() < 60, "left {left:?}");
        assert!(right.blue() > 200 && right.red() < 60, "right {right:?}");
    }

    // ---- Dashes --------------------------------------------------------

    fn dashed_stroke(dash: &str, gap: &str) -> String {
        format!(
            r#"{{"ty":"st","c":{{"a":0,"k":[0,0,0,1]}},"w":{{"a":0,"k":2}},"d":[
                {{"n":"d","v":{{"a":0,"k":{dash}}}}},
                {{"n":"g","v":{{"a":0,"k":{gap}}}}},
                {{"n":"o","v":{{"a":0,"k":0}}}}]}}"#
        )
    }

    /// Dash intervals far below the path length (e.g. a dash animating up
    /// from zero) must not generate unbounded geometry.
    #[test]
    fn test_degenerate_dash_pattern_is_not_applied() {
        for (dash, gap) in [("1e-5", "1e-5"), ("1e-9", "1e-9"), ("-4", "2"), ("0", "0")] {
            let json = shapes_animation(&[&group(&[LINE_100, &dashed_stroke(dash, gap)])]);
            let canvas = RecordingCanvas::render(&json, 0.0);
            assert_eq!(canvas.draws.len(), 1, "dash {dash}/{gap}");
            let path = &canvas.draws[0].path;
            assert_eq!(
                path.contour_count(),
                1,
                "dash {dash}/{gap} must stay undashed"
            );
            assert!((canvas.draws[0].length() - 100.0).abs() < 0.01);
        }
    }

    #[test]
    fn test_ordinary_dash_pattern_still_dashes() {
        let json = shapes_animation(&[&group(&[LINE_100, &dashed_stroke("10", "10")])]);
        let canvas = RecordingCanvas::render(&json, 0.0);
        assert_eq!(canvas.draws.len(), 1);
        assert_eq!(canvas.draws[0].path.contour_count(), 5);
        assert!((canvas.draws[0].length() - 50.0).abs() < 0.5);
    }

    #[test]
    fn test_dash_period_rejects_excessive_dash_counts() {
        let mut b = skia_rs_path::PathBuilder::new();
        b.move_to(0.0, 0.0);
        b.line_to(1000.0, 0.0);
        let path = b.build();

        assert_eq!(dash_period(&path, &[10.0, 5.0]), Some(15.0));
        // Odd counts repeat after two passes.
        assert_eq!(dash_period(&path, &[10.0, 5.0, 5.0]), Some(40.0));
        assert_eq!(dash_period(&path, &[1e-5, 1e-5]), None);
        assert_eq!(dash_period(&path, &[Scalar::NAN, 1.0]), None);
        assert_eq!(dash_period(&path, &[Scalar::INFINITY, 1.0]), None);
        assert_eq!(dash_period(&path, &[-1.0, 2.0]), None);
        assert_eq!(dash_period(&path, &[0.0, 0.0]), None);
    }

    // ---- Precomps ------------------------------------------------------

    fn precomp_layer(ref_id: &str, extra: &str) -> String {
        format!(r#"{{"ty":0,"ip":0,"op":60,"refId":"{ref_id}"{extra}}}"#)
    }

    fn precomp_asset(id: &str, layers: &[&str], extra: &str) -> String {
        format!(r#"{{"id":"{id}","layers":[{}]{extra}}}"#, layers.join(","))
    }

    fn red_square_layer() -> String {
        shape_layer(&[&rc(50.0, 50.0, 20.0, 20.0, ""), RED], "")
    }

    /// A precomp whose only precomp layer references itself.
    #[test]
    fn test_self_referencing_precomp_renders_its_content_once() {
        let asset = precomp_asset("c", &[&red_square_layer(), &precomp_layer("c", "")], "");
        let json = animation(&[&precomp_layer("c", "")], &asset);

        let canvas = RecordingCanvas::render(&json, 0.0);
        assert_eq!(canvas.draws.len(), 1, "the cycle must be cut at re-entry");
    }

    /// A self-referencing precomp with TWO references to itself: a depth
    /// cap alone lets this fan out to 2^depth instantiations.
    #[test]
    fn test_cyclic_precomp_with_fan_out_terminates() {
        let asset = precomp_asset(
            "c",
            &[
                &red_square_layer(),
                &precomp_layer("c", ""),
                &precomp_layer("c", ""),
            ],
            "",
        );
        let json = animation(&[&precomp_layer("c", "")], &asset);

        let canvas = RecordingCanvas::render(&json, 0.0);
        assert_eq!(canvas.draws.len(), 1);
    }

    /// A mutual cycle (a -> b -> a) is cut as well.
    #[test]
    fn test_mutually_recursive_precomps_terminate() {
        let a = precomp_asset(
            "a",
            &[
                &red_square_layer(),
                &precomp_layer("b", ""),
                &precomp_layer("b", ""),
            ],
            "",
        );
        let b = precomp_asset(
            "b",
            &[
                &red_square_layer(),
                &precomp_layer("a", ""),
                &precomp_layer("a", ""),
            ],
            "",
        );
        let json = animation(&[&precomp_layer("a", "")], &format!("{a},{b}"));

        let canvas = RecordingCanvas::render(&json, 0.0);
        // a once, then b twice (each b's references back to a are cut).
        assert_eq!(canvas.draws.len(), 3);
    }

    /// Acyclic but explosive: six levels, each referencing the next ten
    /// times, is 111,111 instantiations from under 2 KB of JSON. The
    /// per-frame budget bounds it, and is reset for the next frame.
    #[test]
    fn test_precomp_fan_out_is_bounded_by_per_frame_budget() {
        let mut assets = Vec::new();
        for level in 0..5 {
            let child = precomp_layer(&format!("a{}", level + 1), "");
            let children: Vec<&str> = std::iter::repeat_n(child.as_str(), 10).collect();
            assets.push(precomp_asset(&format!("a{level}"), &children, ""));
        }
        assets.push(precomp_asset("a5", &[&red_square_layer()], ""));
        let json = animation(&[&precomp_layer("a0", "")], &assets.join(","));

        let anim = Animation::from_json(&json).unwrap();
        let mut canvas = RecordingCanvas::default();
        let budget = usize::try_from(MAX_PRECOMP_INSTANCES_PER_FRAME).unwrap();
        {
            let mut ctx = RenderContext::new(&mut canvas);
            anim.render_frame(&mut ctx, 0.0);
        }
        let first_frame = canvas.draws.len();
        assert!(first_frame > 0, "the budget must not suppress everything");
        assert!(
            first_frame <= budget,
            "{first_frame} draws exceed the budget"
        );

        // The budget is per frame: a second frame renders just as much.
        {
            let mut ctx = RenderContext::new(&mut canvas);
            anim.render_frame(&mut ctx, 0.0);
            anim.render_frame(&mut ctx, 1.0);
        }
        assert_eq!(canvas.draws.len(), first_frame * 3);
    }

    /// A precomp layer clips its content to its own `w`/`h`.
    #[test]
    fn test_precomp_layer_clips_content_to_layer_size() {
        // Content fills 100x100; the precomp layer is only 60x30.
        let content = shape_layer(&[&rc(50.0, 50.0, 100.0, 100.0, ""), RED], "");
        let asset = precomp_asset("c", &[&content], r#","w":50,"h":40"#);
        let json = animation(&[&precomp_layer("c", r#","w":60,"h":30"#)], &asset);

        // clip_rects[0] is the root composition clip.
        let canvas = RecordingCanvas::render(&json, 0.0);
        assert_eq!(canvas.clip_rects.len(), 2);
        let (clip, _) = canvas.clip_rects[1];
        assert_eq!(
            [clip.left, clip.top, clip.right, clip.bottom],
            [0.0, 0.0, 60.0, 30.0]
        );

        let buffer = rasterize(&json, 0.0, 100, 100);
        assert!(buffer.get_pixel(10, 10).unwrap().alpha() > 200);
        assert_eq!(
            buffer.get_pixel(80, 10).unwrap().alpha(),
            0,
            "right of the clip"
        );
        assert_eq!(
            buffer.get_pixel(10, 60).unwrap().alpha(),
            0,
            "below the clip"
        );

        // Without a size on the layer, the asset's size is used.
        let json = animation(&[&precomp_layer("c", "")], &asset);
        let canvas = RecordingCanvas::render(&json, 0.0);
        let (clip, _) = canvas.clip_rects[1];
        assert_eq!(
            [clip.left, clip.top, clip.right, clip.bottom],
            [0.0, 0.0, 50.0, 40.0]
        );
    }

    /// `st`/`sr` remap the time of a precomp's CONTENT only: the precomp
    /// layer's own (animated) transform is evaluated at the composition
    /// frame.
    #[test]
    fn test_precomp_remaps_content_time_but_not_its_own_transform() {
        // Content is visible for content frames [0, 10). With st=10, sr=2
        // the content frame is (frame - 10) / 2, i.e. comp frames [10, 30).
        let content = shape_layer(&[&rc(50.0, 50.0, 20.0, 20.0, ""), RED], "")
            .replace(r#""ip":0,"op":60"#, r#""ip":0,"op":10"#);
        let asset = precomp_asset("c", &[&content], "");
        let layer = precomp_layer(
            "c",
            r#","st":10,"sr":2,"w":100,"h":100,
               "ks":{"p":{"a":1,"k":[{"t":0,"s":[0,7]},{"t":60,"s":[60,7]}]}}"#,
        );
        let json = animation(&[&layer], &asset);

        assert!(RecordingCanvas::render(&json, 0.0).draws.is_empty());
        assert!(RecordingCanvas::render(&json, 9.0).draws.is_empty());
        assert!(RecordingCanvas::render(&json, 30.0).draws.is_empty());
        assert!(RecordingCanvas::render(&json, 40.0).draws.is_empty());

        for frame in [10.0, 20.0, 29.0] {
            let canvas = RecordingCanvas::render(&json, frame);
            assert_eq!(canvas.draws.len(), 1, "frame {frame}");
            // Own position is x = frame (unremapped); remapping it like the
            // content would give (frame - 10) / 2.
            assert_eq!(canvas.draws[0].origin(), [frame, 7.0], "frame {frame}");
        }
    }

    // ---- Masks ---------------------------------------------------------

    /// An inverted mask on a translated layer: "everything except the
    /// mask" must cover the whole composition, not just the composition
    /// rectangle re-interpreted in the layer's local coordinates.
    #[test]
    fn test_inverted_mask_covers_composition_on_translated_layer() {
        let mask = r#","ks":{"p":{"a":0,"k":[200,200]}},
            "masksProperties":[{"mode":"a","inv":true,"o":{"a":0,"k":100},
              "pt":{"a":0,"k":{"i":[[0,0],[0,0],[0,0],[0,0]],"o":[[0,0],[0,0],[0,0],[0,0]],
                    "v":[[-10,-10],[10,-10],[10,10],[-10,10]],"c":true}}}]"#;
        let layer = shape_layer(&[&rc(0.0, 0.0, 400.0, 400.0, ""), RED], mask);
        let json =
            format!(r#"{{"v":"5.5.7","fr":30,"ip":0,"op":60,"w":400,"h":400,"layers":[{layer}]}}"#);

        let canvas = RecordingCanvas::render(&json, 0.0);
        assert_eq!(canvas.clip_paths.len(), 1);
        let (clip, matrix) = &canvas.clip_paths[0];
        let origin = matrix.map_point(Point::new(0.0, 0.0));
        assert_eq!([origin.x, origin.y], [200.0, 200.0]);

        // Local (-150,-150) is composition (50,50): visible, outside the mask.
        assert!(clip.contains(Point::new(-150.0, -150.0)));
        assert!(clip.contains(Point::new(150.0, 150.0)));
        assert!(clip.contains(Point::new(-150.0, 150.0)));
        // Inside the (inverted) mask shape: clipped out.
        assert!(!clip.contains(Point::new(0.0, 0.0)));
    }

    // ---- Track mattes --------------------------------------------------

    #[test]
    fn test_resolve_matte_source_prefers_explicit_tp() {
        use crate::model::LayerModel;

        let mk = |ind: i32, extra: &str| -> Layer {
            let json =
                format!(r#"{{"ty":4,"nm":"l","ind":{ind},"ip":0,"op":100,"shapes":[]{extra}}}"#);
            let model: LayerModel = serde_json::from_str(&json).unwrap();
            Layer::from_lottie(&model)
        };

        let a = mk(1, "");
        let b = mk(2, "");
        let consumer = mk(3, r#","tt":1,"tp":1"#);
        let siblings = vec![a, b, consumer.clone()];

        let source = resolve_matte_source(&consumer, &siblings).unwrap();
        assert_eq!(
            source.index, 1,
            "explicit tp should win over array position"
        );
    }

    #[test]
    fn test_resolve_matte_source_falls_back_to_previous_array_element() {
        use crate::model::LayerModel;

        let mk = |ind: i32, extra: &str| -> Layer {
            let json =
                format!(r#"{{"ty":4,"nm":"l","ind":{ind},"ip":0,"op":100,"shapes":[]{extra}}}"#);
            let model: LayerModel = serde_json::from_str(&json).unwrap();
            Layer::from_lottie(&model)
        };

        let source = mk(1, r#","td":1"#);
        let consumer = mk(2, r#","tt":1"#);
        let siblings = vec![source, consumer.clone()];

        let resolved = resolve_matte_source(&consumer, &siblings).unwrap();
        assert_eq!(resolved.index, 1);
        assert!(resolved.matte_source_hidden);
    }

    /// `ind` is optional. Without it every layer has index 0, and the
    /// implicit "previous layer" matte source must still be found by
    /// position.
    #[test]
    fn test_resolve_matte_source_without_layer_indices() {
        use crate::model::LayerModel;

        let mk = |name: &str, extra: &str| -> Layer {
            let json = format!(r#"{{"ty":4,"nm":"{name}","ip":0,"op":100,"shapes":[]{extra}}}"#);
            let model: LayerModel = serde_json::from_str(&json).unwrap();
            Layer::from_lottie(&model)
        };

        let siblings = vec![
            mk("other", ""),
            mk("source", r#","td":1"#),
            mk("consumer", r#","tt":1"#),
        ];

        let resolved = resolve_matte_source(&siblings[2], &siblings).unwrap();
        assert_eq!(resolved.name, "source");
        assert!(resolve_matte_source(&siblings[0], &siblings).is_none());
    }

    /// Two-layer matte animation: `source` (a `td`:1 matte source filling
    /// `source_rect` with `source_color`) followed by a full-canvas red
    /// consumer with track matte type `tt`.
    fn matte_animation(
        source_extra: &str,
        source_rect: &str,
        source_color: &str,
        tt: i32,
        indices: bool,
    ) -> String {
        let (ind1, ind2) = if indices {
            (r#""ind":1,"#, r#""ind":2,"#)
        } else {
            ("", "")
        };
        format!(
            r#"{{
            "v":"5.5.7","fr":30,"ip":0,"op":60,"w":100,"h":100,
            "layers":[
                {{"ty":4,"nm":"source",{ind1}"ip":0,"op":60,"td":1{source_extra},
                 "shapes":[
                    {{"ty":"rc",{source_rect}}},
                    {{"ty":"fl","c":{{"a":0,"k":[{source_color}]}},"o":{{"a":0,"k":100}}}}
                 ]}},
                {{"ty":4,"nm":"consumer",{ind2}"ip":0,"op":60,"tt":{tt},
                 "shapes":[
                    {{"ty":"rc","p":{{"a":0,"k":[50,50]}},"s":{{"a":0,"k":[100,100]}}}},
                    {{"ty":"fl","c":{{"a":0,"k":[1,0,0,1]}},"o":{{"a":0,"k":100}}}}
                 ]}}
            ]
        }}"#
        )
    }

    const LEFT_HALF: &str = r#""p":{"a":0,"k":[25,50]},"s":{"a":0,"k":[50,100]}"#;
    const FULL: &str = r#""p":{"a":0,"k":[50,50]},"s":{"a":0,"k":[100,100]}"#;

    fn assert_left_half_matte(buffer: &PixelBuffer) {
        // Under the matte (left half): red, fully opaque.
        let inside = buffer.get_pixel(10, 50).unwrap();
        assert!(
            inside.alpha() > 200 && inside.red() > 200,
            "expected opaque red under the matte, got {inside:?}"
        );

        // Outside the matte (right half): fully masked out (transparent).
        let outside = buffer.get_pixel(75, 50).unwrap();
        assert_eq!(
            outside.alpha(),
            0,
            "expected transparent pixel outside the matte, got {outside:?}"
        );

        // The (`td`-hidden) source itself must not be rendered standalone
        // — no white pixels anywhere.
        let source_area = buffer.get_pixel(10, 10).unwrap();
        assert!(
            !(source_area.red() > 200 && source_area.green() > 200 && source_area.blue() > 200),
            "matte source should not render standalone, got {source_area:?}"
        );
    }

    /// End-to-end alpha track matte: a full-canvas red fill (`tt`:1) masked
    /// by a left-half-only white shape (`td`:1 as Bodymovin writes it,
    /// hidden as a standalone layer). Per upstream `AttachMatteLayer`, the
    /// matte source is the layer immediately preceding the consumer in the
    /// JSON `layers` array.
    #[test]
    fn test_alpha_track_matte_composites_end_to_end() {
        let json = matte_animation("", LEFT_HALF, "1,1,1,1", 1, true);
        assert_left_half_matte(&rasterize(&json, 0.0, 100, 100));
    }

    /// The same matte with no `ind` on either layer.
    #[test]
    fn test_alpha_track_matte_without_layer_indices() {
        let json = matte_animation("", LEFT_HALF, "1,1,1,1", 1, false);
        assert_left_half_matte(&rasterize(&json, 0.0, 100, 100));
    }

    /// A matte source that is not visible at the frame contributes ZERO
    /// coverage (per `sksg::MaskEffect`: content composited `SrcIn` against
    /// nothing) — the consumer must render nothing, not render unmasked.
    #[test]
    fn test_alpha_matte_with_invisible_source_masks_everything_out() {
        // Source is only visible on frames [30, 60); we render frame 0.
        let json = matte_animation("", FULL, "1,1,1,1", 1, true)
            .replace(r#""ind":1,"ip":0"#, r#""ind":1,"ip":30"#);
        assert!(json.contains(r#""ip":30"#));
        let buffer = rasterize(&json, 0.0, 100, 100);

        let pixel = buffer.get_pixel(50, 50).unwrap();
        assert_eq!(
            pixel.alpha(),
            0,
            "zero matte coverage must mask the consumer out entirely, got {pixel:?}"
        );
    }

    /// Inverted alpha matte (`tt`:2) with an invisible source: zero
    /// coverage inverts to FULL coverage — the consumer renders fully.
    #[test]
    fn test_inverted_alpha_matte_with_invisible_source_shows_consumer_fully() {
        let json = matte_animation("", FULL, "1,1,1,1", 2, true)
            .replace(r#""ind":1,"ip":0"#, r#""ind":1,"ip":30"#);
        assert!(json.contains(r#""ip":30"#));
        let buffer = rasterize(&json, 0.0, 100, 100);

        let pixel = buffer.get_pixel(50, 50).unwrap();
        assert!(
            pixel.alpha() > 200 && pixel.red() > 200,
            "inverted matte with zero coverage must show the consumer fully, got {pixel:?}"
        );
    }

    /// End-to-end luma track matte (`tt`:3): a 50%-gray source produces
    /// ~50% mask coverage (BT.709 luma of an equal-channel gray is that
    /// channel's value, independent of the exact weights).
    #[test]
    fn test_luma_track_matte_composites_end_to_end() {
        let json = matte_animation("", FULL, "0.5,0.5,0.5,1", 3, true);
        let buffer = rasterize(&json, 0.0, 100, 100);

        let pixel = buffer.get_pixel(50, 50).unwrap();
        // ~50% coverage -> alpha roughly in [96, 160] (127 +/- slop for
        // sRGB-vs-linear luma weighting/AA differences).
        assert!(
            (96..=160).contains(&i32::from(pixel.alpha())),
            "expected ~50% alpha from luma matte, got {pixel:?}"
        );
    }

    // ---- Parent chains -------------------------------------------------

    /// A long `parent` chain must render in linear time: resolving every
    /// layer's ancestors by searching the layer list and re-multiplying the
    /// whole chain was cubic in the layer count (minutes for this input).
    #[test]
    fn test_long_parent_chain_renders_in_linear_time() {
        const LAYERS: u16 = 20_000;

        // Layer k (ind k) is parented to layer k - 1; each moves 1px right.
        // The deepest one is a solid, so its world matrix is observable.
        let mut layers = Vec::with_capacity(usize::from(LAYERS));
        layers.push(r#"{"ty":3,"ip":0,"op":60,"ind":1,"ks":{"p":{"a":0,"k":[1,0]}}}"#.to_string());
        for ind in 2..LAYERS {
            layers.push(format!(
                r#"{{"ty":3,"ip":0,"op":60,"ind":{ind},"parent":{},"ks":{{"p":{{"a":0,"k":[1,0]}}}}}}"#,
                ind - 1
            ));
        }
        layers.push(format!(
            r##"{{"ty":1,"ip":0,"op":60,"ind":{LAYERS},"parent":{},"sc":"#ff0000","sw":4,"sh":4,
                "ks":{{"p":{{"a":0,"k":[1,2]}}}}}}"##,
            LAYERS - 1
        ));
        let refs: Vec<&str> = layers.iter().map(String::as_str).collect();
        let anim = Animation::from_json(&animation(&refs, "")).unwrap();

        let mut canvas = RecordingCanvas::default();
        let started = std::time::Instant::now();
        {
            let mut ctx = RenderContext::new(&mut canvas);
            anim.render_frame(&mut ctx, 0.0);
            anim.render_frame(&mut ctx, 1.0);
        }
        let elapsed = started.elapsed();
        assert!(
            elapsed < std::time::Duration::from_secs(20),
            "two frames of a {LAYERS}-layer parent chain took {elapsed:?}"
        );

        // Every ancestor's translation is applied exactly once.
        assert_eq!(canvas.rects.len(), 2);
        for (_, _, matrix) in &canvas.rects {
            let origin = matrix.map_point(Point::new(0.0, 0.0));
            assert_eq!([origin.x, origin.y], [Scalar::from(LAYERS), 2.0]);
        }
    }

    /// Memoised world matrices are per frame: an animated ancestor moves
    /// its descendants on the next frame, and the same precomp shown at two
    /// different content frames in one frame gets two different results.
    #[test]
    fn test_world_matrices_follow_animated_ancestors_across_frames() {
        let parent = r#"{"ty":3,"ip":0,"op":60,"ind":1,
            "ks":{"p":{"a":1,"k":[{"t":0,"s":[0,0]},{"t":10,"s":[100,0]}]}}}"#;
        let child = r##"{"ty":1,"ip":0,"op":60,"ind":2,"parent":1,
            "sc":"#00ff00","sw":4,"sh":4,"ks":{"p":{"a":0,"k":[5,7]}}}"##;

        let anim = Animation::from_json(&animation(&[parent, child], "")).unwrap();
        let mut canvas = RecordingCanvas::default();
        {
            let mut ctx = RenderContext::new(&mut canvas);
            anim.render_frame(&mut ctx, 0.0);
            anim.render_frame(&mut ctx, 5.0);
        }
        let origins: Vec<[Scalar; 2]> = canvas
            .rects
            .iter()
            .map(|(_, _, m)| {
                let p = m.map_point(Point::new(0.0, 0.0));
                [p.x, p.y]
            })
            .collect();
        assert_eq!(origins, vec![[5.0, 7.0], [55.0, 7.0]]);

        // The same precomp at content frames 0 and 5 within ONE frame.
        let asset = precomp_asset("c", &[parent, child], r#","w":200,"h":200"#);
        let json = animation(
            &[&precomp_layer("c", ""), &precomp_layer("c", r#","st":-5"#)],
            &asset,
        );
        let canvas = RecordingCanvas::render(&json, 0.0);
        let mut xs: Vec<Scalar> = canvas
            .rects
            .iter()
            .map(|(_, _, m)| m.map_point(Point::new(0.0, 0.0)).x)
            .collect();
        xs.sort_by(Scalar::total_cmp);
        assert_eq!(xs, vec![5.0, 55.0]);
    }

    // ---- Root clip -----------------------------------------------------

    /// The composition is clipped to its own bounds: content parked
    /// off-stage must not show up in the letterbox margins.
    #[test]
    fn test_root_composition_is_clipped_to_its_bounds() {
        // Red square inside the frame, blue square parked left of it.
        let inside = shape_layer(&[&rc(50.0, 50.0, 20.0, 20.0, ""), RED], "");
        let off_stage = shape_layer(&[&rc(-30.0, 50.0, 40.0, 40.0, ""), BLUE], "");
        let json = animation(&[&inside, &off_stage], "");
        let anim = Animation::from_json(&json).unwrap();
        let target = Rect::from_xywh(0.0, 0.0, 400.0, 100.0);

        let mut canvas = RecordingCanvas::default();
        {
            let mut ctx = RenderContext::new(&mut canvas);
            anim.render_to_rect(&mut ctx, &target);
        }
        assert_eq!(canvas.clip_rects.len(), 1);
        let (clip, matrix) = canvas.clip_rects[0];
        assert_eq!(
            [clip.left, clip.top, clip.right, clip.bottom],
            [0.0, 0.0, 100.0, 100.0]
        );
        // The 100x100 composition is centred in the 400x100 target.
        let origin = matrix.map_point(Point::new(0.0, 0.0));
        assert_eq!([origin.x, origin.y], [150.0, 0.0]);

        let mut buffer = PixelBuffer::new(400, 100);
        {
            let mut raster = RasterCanvas::new_raster(&mut buffer);
            let mut skia_canvas = SkiaCanvas::new(&mut raster);
            let mut ctx = RenderContext::new(&mut skia_canvas);
            anim.render_to_rect(&mut ctx, &target);
        }
        // Composition (50,50) is target (200,50).
        let centre = buffer.get_pixel(200, 50).unwrap();
        assert!(centre.red() > 200 && centre.alpha() > 200, "got {centre:?}");
        // The off-stage square spans target x = 100..140: in the margin.
        let margin = buffer.get_pixel(120, 50).unwrap();
        assert_eq!(margin.alpha(), 0, "margin must stay empty, got {margin:?}");

        // A zero-sized composition gets no (degenerate) clip.
        let zero = r#"{"fr":30,"ip":0,"op":60,"w":0,"h":0,"layers":[]}"#;
        assert_eq!(RecordingCanvas::render(zero, 0.0).clip_rects.len(), 0);
    }

    // ---- Every shape type ----------------------------------------------

    /// One item of every Lottie shape type, with the fields exporters
    /// write. Unsupported modifiers (and keys they overload with another
    /// JSON type, e.g. the offset path's animated `ml`) must load and be
    /// skipped rather than fail the file.
    #[test]
    fn test_shape_list_with_every_shape_type_loads_and_renders() {
        const GRADIENT: &str = r#""s":{"a":0,"k":[0,0]},"e":{"a":0,"k":[100,0]},
            "g":{"p":2,"k":{"a":0,"k":[0,1,0,0,1,0,0,1]}},"o":{"a":0,"k":100}"#;
        let gradient_fill = format!(r#"{{"ty":"gf","nm":"Gradient Fill","r":1,"t":1,{GRADIENT}}}"#);
        let gradient_stroke = format!(
            r#"{{"ty":"gs","nm":"Gradient Stroke","t":2,"w":{{"a":0,"k":3}},"lc":1,"lj":2,"ml":4,
                "h":{{"a":0,"k":0}},"a":{{"a":0,"k":0}},{GRADIENT}}}"#
        );
        let items = [
            r#"{"ty":"rc","nm":"Rectangle","d":1,"s":{"a":0,"k":[40,40]},
                "p":{"a":0,"k":[50,50]},"r":{"a":0,"k":4}}"#,
            r#"{"ty":"el","nm":"Ellipse","d":1,"s":{"a":0,"k":[30,20]},"p":{"a":0,"k":[20,20]}}"#,
            r#"{"ty":"sr","nm":"Star","sy":1,"d":1,"pt":{"a":0,"k":5},"p":{"a":0,"k":[70,30]},
                "r":{"a":0,"k":0},"ir":{"a":0,"k":5},"is":{"a":0,"k":0},
                "or":{"a":0,"k":10},"os":{"a":0,"k":0}}"#,
            r#"{"ty":"sh","nm":"Path","ind":0,"ks":{"a":0,"k":{
                "i":[[0,0],[0,0],[0,0]],"o":[[0,0],[0,0],[0,0]],
                "v":[[10,80],[30,60],[50,80]],"c":true}}}"#,
            r#"{"ty":"tm","nm":"Trim Paths","s":{"a":0,"k":0},"e":{"a":0,"k":100},
                "o":{"a":0,"k":0},"m":1}"#,
            r#"{"ty":"rd","nm":"Round Corners","r":{"a":0,"k":5}}"#,
            r#"{"ty":"pb","nm":"Pucker & Bloat","a":{"a":0,"k":10}}"#,
            r#"{"ty":"mm","nm":"Merge Paths","mm":1}"#,
            r#"{"ty":"tw","nm":"Twist","a":{"a":0,"k":30},"c":{"a":0,"k":[0,0]}}"#,
            r#"{"ty":"op","nm":"Offset Path","a":{"a":0,"k":4},"lj":1,"ml":{"a":0,"k":4}}"#,
            r#"{"ty":"zz","nm":"Zig Zag","r":{"a":0,"k":10},"s":{"a":0,"k":5},"pt":{"a":0,"k":1}}"#,
            r#"{"ty":"rp","nm":"Repeater","c":{"a":0,"k":3},"o":{"a":0,"k":0},"m":1,
                "tr":{"ty":"tr","p":{"a":0,"k":[10,0]},"a":{"a":0,"k":[0,0]},
                      "s":{"a":0,"k":[100,100]},"r":{"a":0,"k":0},
                      "so":{"a":0,"k":100},"eo":{"a":0,"k":100}}}"#,
            r#"{"ty":"fl","nm":"Fill","c":{"a":0,"k":[1,0,0,1]},"o":{"a":0,"k":100},"r":1,"bm":0}"#,
            r#"{"ty":"st","nm":"Stroke","c":{"a":0,"k":[0,0,1,1]},"o":{"a":0,"k":100},
                "w":{"a":0,"k":2},"lc":2,"lj":1,"ml":4,"ml2":{"a":0,"k":4},"bm":0,
                "d":[{"n":"d","nm":"dash","v":{"a":0,"k":5}},
                     {"n":"g","nm":"gap","v":{"a":0,"k":5}},
                     {"n":"o","nm":"offset","v":{"a":0,"k":0}}]}"#,
            gradient_fill.as_str(),
            gradient_stroke.as_str(),
            r#"{"ty":"no","nm":"No Style","o":{"a":0,"k":100}}"#,
            r#"{"ty":"tr","nm":"Transform","p":{"a":0,"k":[0,0]},"a":{"a":0,"k":[0,0]},
                "s":{"a":0,"k":[100,100]},"r":{"a":0,"k":0},"o":{"a":0,"k":100},
                "sk":{"a":0,"k":0},"sa":{"a":0,"k":0}}"#,
        ];
        let group = format!(
            r#"{{"ty":"gr","nm":"Group","np":{},"it":[{}]}}"#,
            items.len(),
            items.join(",")
        );
        let json = shapes_animation(&[&group]);

        let anim = Animation::from_json(&json).unwrap();
        // The group plus the twelve item types this crate models (the
        // group transform is folded into the group; `no`, `pb`, `tw`, `op`
        // and `zz` are skipped).
        assert_eq!(anim.stats().total_shapes, 13);

        // Four geometries under four paints, painted bottom-up.
        let canvas = RecordingCanvas::render(&json, 0.0);
        let styles: Vec<Style> = canvas.draws.iter().map(|d| d.paint.style()).collect();
        assert_eq!(
            styles,
            vec![Style::Stroke, Style::Fill, Style::Stroke, Style::Fill]
        );
        assert!(canvas.draws[0].paint.has_shader() && canvas.draws[1].paint.has_shader());
        assert_eq!(canvas.draws[3].rgb(), [1.0, 0.0, 0.0]);
        // Each fill covers all four merged geometries.
        assert_eq!(canvas.draws[3].path.contour_count(), 4);
        assert_eq!(canvas.draws[2].paint.stroke_width(), 2.0);
        assert_eq!(canvas.draws[0].paint.stroke_width(), 3.0);
    }

    // ---- Trim ----------------------------------------------------------

    /// An inverted (wrap-around) trim of a closed contour is ONE contour
    /// running through the start point, not two pieces with a seam there.
    #[test]
    fn test_wrapping_trim_of_closed_contour_is_one_continuous_contour() {
        let mut b = skia_rs_path::PathBuilder::new();
        b.move_to(0.0, 0.0);
        b.line_to(10.0, 0.0);
        b.line_to(10.0, 10.0);
        b.line_to(0.0, 10.0);
        b.close();
        let square = b.build();

        // Keep [0.75, 1] U [0, 0.25] of the 40-unit perimeter.
        let trimmed = trim_path(&square, 0.25, 0.75, true);
        assert_eq!(trimmed.contour_count(), 1);
        assert!((PathMeasure::new(&trimmed).length() - 20.0).abs() < 0.01);
        let points: Vec<[Scalar; 2]> = trimmed
            .iter()
            .filter_map(|e| match e {
                skia_rs_path::PathElement::Move(p) | skia_rs_path::PathElement::Line(p) => {
                    Some([p.x, p.y])
                }
                _ => None,
            })
            .collect();
        assert_eq!(points.first(), Some(&[0.0, 10.0]));
        assert_eq!(points.last(), Some(&[10.0, 0.0]));
        assert!(points.contains(&[0.0, 0.0]), "must pass through the start");

        // An open path has no wrap-around: the two pieces stay separate.
        let open = trim_path(&horizontal_line(0.0), 0.25, 0.75, true);
        assert_eq!(open.contour_count(), 2);
        assert!((PathMeasure::new(&open).length() - 50.0).abs() < 0.01);

        // End to end: a 50% trim offset by 270 degrees on an ellipse wraps
        // through its start point.
        let trim = r#"{"ty":"tm","s":{"a":0,"k":0},"e":{"a":0,"k":50},"o":{"a":0,"k":270}}"#;
        let ellipse = r#"{"ty":"el","p":{"a":0,"k":[50,50]},"s":{"a":0,"k":[40,40]}}"#;
        let json = shapes_animation(&[&group(&[ellipse, BLUE_STROKE, trim])]);
        let canvas = RecordingCanvas::render(&json, 0.0);
        assert_eq!(canvas.draws.len(), 1);
        assert_eq!(canvas.draws[0].path.contour_count(), 1);
        let full = PathMeasure::new(
            &crate::shapes::EllipseShape::from_lottie(&serde_json::from_str(ellipse).unwrap())
                .to_path(0.0)
                .unwrap(),
        )
        .length();
        assert!((canvas.draws[0].length() - full / 2.0).abs() < 0.5);
    }

    #[test]
    fn test_trim_path_extracts_partial_segment() {
        let mut builder = skia_rs_path::PathBuilder::new();
        builder.move_to(0.0, 0.0);
        builder.line_to(100.0, 0.0);
        let path = builder.build();

        let trimmed = trim_path(&path, 0.0, 0.5, false);
        let measure = PathMeasure::new(&trimmed);
        assert!((measure.length() - 50.0).abs() < 0.01);
    }

    fn trim_shape(mode: i32, start_pct: Scalar, end_pct: Scalar) -> TrimPathShape {
        use crate::keyframe::{AnimatedProperty, KeyframeValue};
        TrimPathShape {
            name: String::new(),
            start: AnimatedProperty::static_value(KeyframeValue::Scalar(start_pct)),
            end: AnimatedProperty::static_value(KeyframeValue::Scalar(end_pct)),
            offset: AnimatedProperty::static_value(KeyframeValue::Scalar(0.0)),
            mode,
        }
    }

    fn horizontal_line(y: Scalar) -> Path {
        let mut b = skia_rs_path::PathBuilder::new();
        b.move_to(0.0, y);
        b.line_to(100.0, y);
        b.build()
    }

    /// `m:2` ("Individually", upstream kSerial in TrimPaths.cpp): all
    /// geometry merges into one path and a single trim spans the combined
    /// length — end=50% of two 100-unit lines keeps the FIRST line fully
    /// and leaves the second untouched.
    #[test]
    fn test_trim_mode_individual_spans_across_path_boundaries() {
        let paths = vec![horizontal_line(0.0), horizontal_line(10.0)];
        let trimmed = apply_trim(paths, &trim_shape(2, 0.0, 50.0), 0.0);

        assert_eq!(trimmed.len(), 1, "m:2 merges geometry into a single path");
        let measure = PathMeasure::new(&trimmed[0]);
        assert!(
            (measure.length() - 100.0).abs() < 0.01,
            "expected half of the combined 200-unit length, got {}",
            measure.length()
        );
        // Only the first line (y = 0) survives; the second (y = 10) is untouched.
        let bounds = trimmed[0].bounds();
        assert!(
            bounds.bottom < 5.0,
            "expected only the first (y=0) line to remain, got bounds {bounds:?}"
        );
    }

    /// `m:1` ("Simultaneously", upstream kParallel — the default): each
    /// geometry is trimmed independently with the same start/end.
    #[test]
    fn test_trim_mode_simultaneous_trims_each_path_independently() {
        let paths = vec![horizontal_line(0.0), horizontal_line(10.0)];
        let trimmed = apply_trim(paths, &trim_shape(1, 0.0, 50.0), 0.0);

        assert_eq!(trimmed.len(), 2, "m:1 keeps geometry separate");
        for p in &trimmed {
            let measure = PathMeasure::new(p);
            assert!(
                (measure.length() - 50.0).abs() < 0.01,
                "expected each line trimmed to its own half, got {}",
                measure.length()
            );
        }
    }

    // ---- render_to_rect ------------------------------------------------

    /// A zero-sized animation or target has no finite fit scale; nothing
    /// may reach the canvas (in particular no NaN/infinite matrix).
    #[test]
    fn test_render_to_rect_with_zero_size_draws_nothing() {
        let solid = r##"{"ty":1,"ip":0,"op":60,"sc":"#ff0000","sw":10,"sh":10}"##;

        let zero_sized =
            format!(r#"{{"v":"5.5.7","fr":30,"ip":0,"op":60,"w":0,"h":0,"layers":[{solid}]}}"#);
        let anim = Animation::from_json(&zero_sized).unwrap();
        let mut canvas = RecordingCanvas::default();
        {
            let mut ctx = RenderContext::new(&mut canvas);
            anim.render_to_rect(&mut ctx, &Rect::from_xywh(0.0, 0.0, 100.0, 100.0));
        }
        assert!(canvas.rects.is_empty() && canvas.concats.is_empty());

        let anim = Animation::from_json(&animation(&[solid], "")).unwrap();
        {
            let mut ctx = RenderContext::new(&mut canvas);
            anim.render_to_rect(&mut ctx, &Rect::from_xywh(0.0, 0.0, 0.0, 50.0));
        }
        assert!(canvas.rects.is_empty() && canvas.concats.is_empty());

        // A real target still renders, scaled to fit and centred.
        {
            let mut ctx = RenderContext::new(&mut canvas);
            anim.render_to_rect(&mut ctx, &Rect::from_xywh(0.0, 0.0, 200.0, 400.0));
        }
        assert_eq!(canvas.rects.len(), 1);
        let (_, _, matrix) = &canvas.rects[0];
        let origin = matrix.map_point(Point::new(0.0, 0.0));
        let corner = matrix.map_point(Point::new(100.0, 100.0));
        assert_eq!([origin.x, origin.y], [0.0, 100.0]);
        assert_eq!([corner.x, corner.y], [200.0, 300.0]);
    }
}
