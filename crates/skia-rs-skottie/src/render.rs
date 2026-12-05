//! Canvas rendering for Lottie animations.
//!
//! This module provides the rendering context and methods for
//! drawing Lottie animations to a canvas.

use crate::animation::{Asset, PrecompAsset};
use crate::layers::{Layer, LayerContent};
use crate::mask;
use crate::shapes::{Shape, TrimPathShape, opacity_factor};
use crate::transform::Transform;
use skia_rs_core::{Color4f, Matrix, Point, Rect, Scalar};
use skia_rs_paint::{
    BlendMode, LinearGradient, Paint, StrokeJoin, Style, TileMode, TwoPointConicalGradient,
};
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
    /// Remaining path verbs shape layers may paint in the current frame
    /// (see [`MAX_SHAPE_VERBS_PER_FRAME`]).
    shape_verb_budget: usize,
    /// Remaining rendering work allowed in the current frame, in work
    /// units (see [`MAX_WORK_PER_FRAME`]).
    work_budget: u64,
    /// Whether a piece of geometry work has been refused in the current
    /// frame, after which no more geometry is resolved (see
    /// [`GeometryBudget`]).
    geometry_exhausted: bool,
    /// The frame's own rectangle (the root composition bounds when the
    /// frame started), which draw areas are measured against.
    frame_rect: Rect,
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

/// Maximum number of path verbs the paints of shape layers may cover per
/// frame. Every fill/stroke paints *all* geometry that precedes it in its
/// list, so a list of `n` shapes each followed by a paint describes
/// `n^2 / 2` painted shapes: a few hundred kilobytes of JSON would otherwise
/// ask for tens of millions of path segments per frame. Past the budget,
/// further shape paints of the frame are skipped. Ordinary animations stay
/// far below it (a paint over 1,000 fifty-verb paths costs 50,000).
const MAX_SHAPE_VERBS_PER_FRAME: usize = 4_000_000;

/// Rendering work allowed per frame, in work units.
///
/// The other per-frame caps each bound one kind of object, but not what
/// the objects cost together: ten thousand precomp instances of a few
/// hundred layers each, a few thousand full-frame solids, a thousand track
/// mattes (three offscreen layers each) or a few million stroked path
/// segments are each within their own cap and each take from tens of
/// seconds to hours to draw. Everything a frame renders is therefore also
/// charged to this one budget, in units calibrated to roughly a
/// microsecond of raster time on a 500 x 500 frame:
///
/// - every rendered layer and precomp instance, whatever its type
///   ([`LAYER_WORK`]);
/// - every offscreen layer, including the three a track matte takes
///   ([`OFFSCREEN_LAYER_WORK`]);
/// - every solid and every shape paint, by the share of the frame it
///   covers ([`FRAME_FILL_WORK`] for the whole frame) plus, for shape
///   paints, its path verbs ([`FILL_VERB_WORK`], [`STROKE_VERB_WORK`]) and
///   the pixel rows its edges cross ([`EDGE_ROWS_PER_WORK`]);
/// - every mask, as the clip or the coverage draw it renders as, by its
///   verbs, area and edge rows like a shape paint, and every boolean
///   operation combining opaque masks into one clip by its flattened
///   operands' segments and the pairs of them that touch (see
///   `mask::combined_clip`);
/// - every piece of geometry work done to resolve what is drawn, before it
///   is done: building shape and mask paths, transforming and merging them,
///   trimming, dashing and resolving gradient stops, in
///   geometry units ([`GEOMETRY_UNITS_PER_WORK`]). Once the frame cannot
///   afford a piece of geometry work it resolves no more geometry at all
///   (see [`GeometryBudget`]).
///
/// What the frame can no longer afford is not drawn: layers, solids and
/// shape paints are skipped, opacity and blend modes use their
/// layer-free fallbacks, masks fall back to an approximating chain of
/// clips (and the layer is skipped when it cannot afford even that), and
/// matted layers are skipped. That keeps
/// the worst frame to a few seconds at 500 x 500 (the time grows with the
/// frame's pixel count). Ordinary animations use a small fraction of it: a
/// frame of 200 layers, 50 offscreen layers and 300 paints over 30,000
/// verbs costs about 500,000.
const MAX_WORK_PER_FRAME: u64 = 3_000_000;

/// Work charged for rendering one layer or precomp instance, before
/// anything it draws: its transform, visibility and mask bookkeeping.
const LAYER_WORK: u64 = 15;

/// Work charged for filling the whole frame once. Draws are charged this
/// times the share of the frame they cover, and never less than
/// [`MIN_DRAW_WORK`].
const FRAME_FILL_WORK: u64 = 1_300;

/// Least work charged for one draw, however small its area.
const MIN_DRAW_WORK: u64 = 20;

/// Work charged for one offscreen layer: allocating, clearing and
/// compositing a frame-sized buffer.
const OFFSCREEN_LAYER_WORK: u64 = 5_500;

/// Work charged per path verb of a filled shape paint.
const FILL_VERB_WORK: u64 = 1;

/// Work charged per path verb of a stroked shape paint (stroking builds an
/// outline of several segments per verb before it is filled).
const STROKE_VERB_WORK: u64 = 5;

/// Pixel rows crossed by a filled path's edges per unit of work (the
/// rasterizer visits every edge on every row it crosses). Rows are counted
/// on a frame 500 rows high, whatever the frame's real height, and twice
/// for a stroke, whose outline runs along both sides of the path.
const EDGE_ROWS_PER_WORK: f64 = 16.0;

/// The frame height the work units are calibrated to.
const CALIBRATION_ROWS: f64 = 500.0;

/// Geometry units per work unit. Resolving geometry is far cheaper per
/// element than rasterizing it, so it is counted in finer units: one unit
/// is about one path vertex built, or one verb transformed or merged
/// (roughly 5 ns in an optimized build; the budget allows about three
/// times that, so geometry alone stays within about a second per frame).
const GEOMETRY_UNITS_PER_WORK: u64 = 64;

/// Geometry units for building a rectangle or an ellipse (about ten verbs).
const PRIMITIVE_UNITS: u64 = 16;

/// Geometry units per verb trimmed (the trim measures every verb, and
/// curves take several steps).
const TRIM_VERB_UNITS: u64 = 2;

/// Geometry units per verb measured to dash a path.
const MEASURE_VERB_UNITS: u64 = 4;

/// Geometry units per dash interval generated (each is extracted from the
/// measured path as a segment of its own).
const DASH_UNITS: u64 = 5;

/// Geometry units per entry of a gradient's stop table (the entries are
/// sorted and merged).
const STOP_UNITS: u64 = 2;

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
    /// Whether [`Canvas::save_layer`] really renders into an offscreen
    /// layer that is composited with the layer paint on restore.
    ///
    /// The default is `false`, matching the default `save_layer` (a plain
    /// save). The renderer then keeps to what such a canvas can express:
    /// layer and group opacity scale each paint's alpha (overlapping draws
    /// of one layer show through each other), a layer blend mode is set on
    /// each paint, and masks become clips that approximate them: partial
    /// opacity reads as opaque, expansion is ignored, an Add merges its
    /// outline into the region while that is a single outline and is
    /// otherwise ignored, like a Difference that cannot be expressed as a
    /// clip. A canvas that
    /// overrides `save_layer` conformantly should return `true` to get
    /// composited group opacity, layer blend modes and mask coverage.
    fn supports_layers(&self) -> bool {
        false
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
            shape_verb_budget: MAX_SHAPE_VERBS_PER_FRAME,
            work_budget: MAX_WORK_PER_FRAME,
            geometry_exhausted: false,
            frame_rect: Rect::from_xywh(0.0, 0.0, 100_000.0, 100_000.0),
            in_frame: false,
            compositions: HashMap::new(),
            generation: 0,
            direct_key: None,
        }
    }

    /// Start a frame: resets the per-frame budgets and scopes them to
    /// everything rendered until [`RenderContext::end_frame`].
    pub(crate) fn begin_frame(&mut self) {
        self.in_frame = true;
        self.reset_budgets();
        self.forget_compositions();
    }

    /// Give the frame that starts here its full budgets, and take the
    /// current composition bounds as the frame's rectangle.
    const fn reset_budgets(&mut self) {
        self.precomp_budget = MAX_PRECOMP_INSTANCES_PER_FRAME;
        self.shape_verb_budget = MAX_SHAPE_VERBS_PER_FRAME;
        self.work_budget = MAX_WORK_PER_FRAME;
        self.geometry_exhausted = false;
        self.frame_rect = self.bounds;
    }

    /// Charge `cost` work units to the frame. `false` when the frame cannot
    /// afford it, in which case nothing is charged and the caller must not
    /// do the work; something cheaper later in the frame may still fit.
    const fn charge(&mut self, cost: u64) -> bool {
        if self.work_budget < cost {
            return false;
        }
        self.work_budget -= cost;
        true
    }

    /// The frame's geometry budget: what is left of its work budget, in
    /// geometry units. Hand it back with
    /// [`end_geometry`](Self::end_geometry).
    const fn begin_geometry(&self) -> GeometryBudget {
        GeometryBudget {
            units: self.work_budget.saturating_mul(GEOMETRY_UNITS_PER_WORK),
            exhausted: self.geometry_exhausted,
        }
    }

    /// Take back a geometry budget from
    /// [`begin_geometry`](Self::begin_geometry): what it spent comes out of
    /// the work budget (rounded up to whole work units), and a refusal
    /// stops geometry for the rest of the frame.
    const fn end_geometry(&mut self, budget: &GeometryBudget) {
        self.work_budget = budget.units / GEOMETRY_UNITS_PER_WORK;
        self.geometry_exhausted = budget.exhausted;
    }

    /// Work units for a draw covering `rect` (in the current local space):
    /// [`FRAME_FILL_WORK`] times the share of the frame it covers, at least
    /// [`MIN_DRAW_WORK`]. An area that cannot be measured counts as the
    /// whole frame.
    fn fill_work(&self, rect: &Rect, matrix: &Matrix) -> u64 {
        let frame = self.frame_rect;
        let frame_area = f64::from(frame.width()) * f64::from(frame.height());
        let mapped = self.current_transform.concat(matrix).map_rect(rect);
        let width = f64::from(mapped.right.min(frame.right) - mapped.left.max(frame.left));
        let height = f64::from(mapped.bottom.min(frame.bottom) - mapped.top.max(frame.top));
        let share = if frame_area.is_finite() && frame_area > 0.0 {
            // NaN (unmeasurable) falls through `max`/`min` as the other
            // operand only on one side, so it is mapped explicitly.
            let share = width.max(0.0) * height.max(0.0) / frame_area;
            if share.is_nan() { 1.0 } else { share.min(1.0) }
        } else {
            1.0
        };
        #[allow(
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            clippy::cast_precision_loss,
            reason = "share is within 0..=1, so the product is within 0..=FRAME_FILL_WORK"
        )]
        let work = (share * FRAME_FILL_WORK as f64).ceil() as u64;
        work.max(MIN_DRAW_WORK)
    }

    /// Work units for painting `path` under `matrix` (relative to the
    /// current transform): the area it covers, its verbs, and the pixel
    /// rows its edges cross.
    fn path_work(&self, path: &Path, matrix: &Matrix, stroked: bool) -> u64 {
        let total = self.current_transform.concat(matrix);
        let (verb_work, sides) = if stroked {
            (STROKE_VERB_WORK, 2.0)
        } else {
            (FILL_VERB_WORK, 1.0)
        };
        let verbs = u64::try_from(path.verb_count()).unwrap_or(u64::MAX);

        // Vertical distance travelled along the path's point list, in
        // device space: the number of (edge, row) pairs the rasterizer
        // visits, give or take the curvature of curves.
        let device_y = |p: &Point| {
            f64::from(total.scale_y())
                .mul_add(f64::from(p.y), f64::from(total.skew_y()) * f64::from(p.x))
        };
        let points = path.points();
        let travel: f64 = points
            .iter()
            .zip(points.iter().skip(1))
            .map(|(a, b)| (device_y(b) - device_y(a)).abs())
            .sum();
        let frame_height = f64::from(self.frame_rect.height());
        let rows = if frame_height.is_finite() && frame_height > 0.0 {
            travel / frame_height * CALIBRATION_ROWS
        } else {
            travel
        };
        // No edge is visited on more rows than the frame has; a travel that
        // cannot be measured counts as every edge crossing the whole frame.
        #[allow(
            clippy::cast_precision_loss,
            reason = "an estimate; verb counts are far below 2^52"
        )]
        let most = verbs as f64 * CALIBRATION_ROWS;
        let rows = if rows.is_nan() { most } else { rows.min(most) };
        #[allow(
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            reason = "non-negative and bounded by `most`, far below u64::MAX"
        )]
        let edge_work = (rows * sides / EDGE_ROWS_PER_WORK).ceil() as u64;

        self.fill_work(&path.bounds(), matrix)
            .saturating_add(verbs.saturating_mul(verb_work))
            .saturating_add(edge_work)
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
            self.reset_budgets();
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
                //
                // On a canvas with real layers the three layers a matte
                // takes come out of the frame's budgets; a matted layer
                // that no longer fits is skipped, since drawing it
                // unmatted would show content the document hides.
                if !self.canvas.supports_layers() || self.take_composite_layers(3) {
                    self.render_matte_composite(layer, source, mode, frame, assets, siblings);
                }
                return;
            }
        }

        self.render_layer_content(layer, frame, assets, siblings, true);
    }

    /// Take one offscreen layer (for group or layer opacity, a blend mode,
    /// mask coverage or a track matte) out of the frame's work budget.
    /// `false` when the canvas has no real layers or the frame cannot
    /// afford one, in which case the caller must use its layer-free
    /// fallback: opacity scales each paint's alpha, blend modes are set on
    /// each paint.
    fn take_composite_layer(&mut self) -> bool {
        self.take_composite_layers(1)
    }

    /// Like [`take_composite_layer`](Self::take_composite_layer) for
    /// `count` layers at once (all or nothing).
    ///
    /// Each layer is charged [`OFFSCREEN_LAYER_WORK`]; layers the frame
    /// cannot afford are refused without spending what is left, because
    /// the fallback costs far less.
    fn take_composite_layers(&mut self, count: u32) -> bool {
        let work = u64::from(count) * OFFSCREEN_LAYER_WORK;
        if !self.canvas.supports_layers() || self.work_budget < work {
            return false;
        }
        self.work_budget -= work;
        true
    }

    /// Render a layer's own transform/opacity/masks/content, with no matte
    /// handling. Used both for normal layers and (directly, bypassing the
    /// `matte_source_hidden` gate) for matte source/consumer content inside
    /// [`RenderContext::render_matte_composite`].
    ///
    /// Opacity and blend mode apply to the layer's *composited* content
    /// (upstream `sksg::OpacityEffect` / `sksg::BlendModeEffect`): when the
    /// content is more than one draw, or a precomp, it is rendered into an
    /// offscreen layer that is then composited with the opacity and blend
    /// mode, so overlapping draws of one layer do not show through each
    /// other. A single draw takes both directly on its paint, which is
    /// equivalent and needs no layer.
    ///
    /// `apply_blend` is false when the caller composites the layer itself
    /// (track mattes), in which case the layer's blend mode is not applied
    /// here.
    fn render_layer_content(
        &mut self,
        layer: &Layer,
        frame: Scalar,
        assets: &HashMap<String, Asset>,
        siblings: &[Layer],
        apply_blend: bool,
    ) {
        // Every rendered layer costs something, whatever it draws.
        if !self.charge(LAYER_WORK) {
            return;
        }

        let opacity = layer.opacity_at(frame);

        self.save();

        // Apply layer transform, composed with the parent chain (guarded
        // against cycles).
        let matrix = self.world_matrix(layer, frame, siblings);
        self.concat(&matrix);
        self.multiply_opacity(opacity);

        let Some(coverage) = self.apply_layer_masks(layer, frame, &matrix) else {
            // The frame cannot afford to resolve the layer's masks, and
            // drawing it unmasked would show what they hide.
            self.restore();
            return;
        };

        // Resolve the content into what will be drawn.
        let content = match &layer.content {
            LayerContent::Shape(content) => {
                let (draws, groups) = self.resolve_shapes(&content.shapes, frame);
                if draws.is_empty() {
                    LayerDraws::Nothing
                } else {
                    LayerDraws::Shapes { draws, groups }
                }
            }
            LayerContent::Solid(content) => {
                let mut paint = Paint::new();
                paint.set_color32(content.color);
                paint.set_style(Style::Fill);
                LayerDraws::Solid {
                    rect: Rect::from_xywh(0.0, 0.0, content.width, content.height),
                    paint,
                }
            }
            LayerContent::Precomp(content) => match assets.get(&content.ref_id) {
                Some(Asset::Precomp(precomp)) => LayerDraws::Precomp {
                    precomp,
                    frame: layer.precomp_content_frame(frame, self.frame_rate),
                },
                _ => LayerDraws::Nothing,
            },
            // Image rendering would require image loading support, and text
            // rendering font support.
            LayerContent::Image(_) | LayerContent::Text(_) | LayerContent::None => {
                LayerDraws::Nothing
            }
        };

        let outer_bounds = self.bounds;
        if let LayerDraws::Precomp { precomp, .. } = &content {
            // A precomp layer clips its content to its own size (the
            // layer's `w`/`h`, falling back to the asset's), as upstream
            // `PrecompLayer.cpp` does.
            let usable = |v: &Scalar| *v > 0.0 && v.is_finite();
            let width = layer.width.filter(usable).unwrap_or(precomp.width);
            let height = layer.height.filter(usable).unwrap_or(precomp.height);
            if usable(&width) && usable(&height) {
                let clip = Rect::from_xywh(0.0, 0.0, width, height);
                self.clip_rect(&clip);
                // Inverted masks inside the precomp resolve against the
                // precomp's own bounds.
                self.bounds = clip;
            }
        }

        let alpha = self.current_opacity;
        let blend = if apply_blend {
            layer.blend_mode
        } else {
            BlendMode::SrcOver
        };
        let plain = alpha >= 1.0 && blend == BlendMode::SrcOver;

        if !matches!(content, LayerDraws::Nothing) {
            if !coverage.is_empty() {
                // Layers for this were budgeted above.
                self.save_layer(Some(&composite_paint(alpha, blend)));
                self.save_layer(None);
                self.render_mask_coverage(&coverage);
                self.restore_layer();
                let mut masked = Paint::new();
                masked.set_blend_mode(BlendMode::SrcIn);
                self.save_layer(Some(&masked));
                self.draw_layer_content(&content, 1.0, BlendMode::SrcOver, assets);
                self.restore_layer();
                self.restore_layer();
            } else if !plain && !content.is_single_draw() && self.take_composite_layer() {
                self.save_layer(Some(&composite_paint(alpha, blend)));
                self.draw_layer_content(&content, 1.0, BlendMode::SrcOver, assets);
                self.restore_layer();
            } else {
                self.draw_layer_content(&content, alpha, blend, assets);
            }
        }

        self.bounds = outer_bounds;
        self.restore();
    }

    /// Apply a layer's masks, in the layer's local space (`matrix`, the
    /// layer's world matrix, is already concatenated).
    ///
    /// In order of preference:
    ///
    /// - when the masks reduce exactly to a chain of clips (opaque masks
    ///   that only intersect and subtract, see `mask::clip_chain`), the
    ///   clips are applied here;
    /// - opaque masks that also add or take a difference are combined
    ///   into one clip with path boolean operations, as upstream
    ///   `AttachMask` merges them, when every operation fits in its bound
    ///   (see `mask::combined_clip`) and costs no more than the coverage
    ///   below;
    /// - otherwise they are returned as coverage steps, for the caller to
    ///   composite the content through (see
    ///   [`render_mask_coverage`](Self::render_mask_coverage)), as
    ///   upstream `sksg::MaskEffect` does with the mask stack `AttachMask`
    ///   builds;
    /// - a canvas without layers, or a frame that cannot afford the
    ///   coverage layers, gets the clip chain's approximation.
    ///
    /// Everything is charged before it is done: building the mask paths to
    /// the frame's geometry budget (see [`GeometryBudget`]), and each clip,
    /// each mask draw (its verbs, area and edge rows), each boolean
    /// operation and the offscreen layers coverage takes to its work
    /// budget. `None` when the frame cannot afford even the approximating
    /// clips, in which case nothing is applied and the layer must not be
    /// drawn: drawing it unmasked would show what the masks hide.
    fn apply_layer_masks(
        &mut self,
        layer: &Layer,
        frame: Scalar,
        matrix: &Matrix,
    ) -> Option<Vec<mask::CoverageStep>> {
        if !layer.has_masks() {
            return Some(Vec::new());
        }
        let mut budget = self.begin_geometry();
        let affordable = budget.charge(mask_units(&layer.masks, frame));
        self.end_geometry(&budget);
        if !affordable {
            return None;
        }
        let Some(chain) = mask::clip_chain(&layer.masks, frame) else {
            // No mask takes part.
            return Some(Vec::new());
        };
        // The composition bounds that inverted masks are resolved against
        // must be mapped into the layer's space too.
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

        if chain.exact {
            return self.apply_mask_clips(&chain.clips, &local_bounds);
        }

        // One layer per mask, plus the coverage layer, the content layer
        // and the layer that isolates both.
        let coverage = self.canvas.supports_layers().then(|| {
            let steps = mask::coverage_steps(&layer.masks, frame, local_bounds);
            let layers = u64::try_from(steps.len())
                .unwrap_or(u64::MAX)
                .saturating_add(3);
            let work = steps
                .iter()
                .fold(layers.saturating_mul(OFFSCREEN_LAYER_WORK), |work, step| {
                    work.saturating_add(self.mask_step_work(step))
                });
            (steps, work)
        });

        // Opaque masks combine exactly into one clip with bounded boolean
        // operations, when that costs no more than their coverage would
        // (or there is no coverage to fall back on).
        if !self.geometry_exhausted {
            let limit = match &coverage {
                Some((_, work)) if *work <= self.work_budget => *work,
                _ => self.work_budget,
            };
            let (clip, spent) = mask::combined_clip(
                &layer.masks,
                frame,
                limit.saturating_mul(GEOMETRY_UNITS_PER_WORK),
            );
            // Within `limit`, so within the budget.
            self.work_budget -= spent.div_ceil(GEOMETRY_UNITS_PER_WORK).min(limit);
            if let Some(clip) = clip {
                return self.apply_mask_clips(std::slice::from_ref(&clip), &local_bounds);
            }
        }

        if let Some((steps, work)) = coverage
            && self.charge(work)
        {
            return Some(steps);
        }

        // Without layers, or when the frame cannot afford them: the clip
        // chain's approximation (see `mask::clip_chain`).
        self.apply_mask_clips(&chain.clips, &local_bounds)
    }

    /// Charge and apply a layer's mask clips (see
    /// [`apply_layer_masks`](Self::apply_layer_masks)): each clip by its
    /// verbs, area and edge rows, plus the frame area an inverse clip
    /// keeps. `None`, with nothing applied, when the frame cannot afford
    /// them.
    fn apply_mask_clips(
        &mut self,
        clips: &[Path],
        local_bounds: &Rect,
    ) -> Option<Vec<mask::CoverageStep>> {
        let work = clips.iter().fold(0_u64, |work, clip| {
            let mut cost = self.path_work(clip, &Matrix::IDENTITY, false);
            if clip.fill_type().is_inverse() {
                cost = cost.saturating_add(self.fill_work(local_bounds, &Matrix::IDENTITY));
            }
            work.saturating_add(cost)
        });
        if !self.charge(work) {
            return None;
        }
        for clip in clips {
            self.clip_path(clip);
        }
        Some(Vec::new())
    }

    /// Work units for drawing one mask's coverage (see
    /// [`render_mask_coverage`](Self::render_mask_coverage)): its outline,
    /// stroked as well when it has an expansion, and the complementing
    /// rectangle when it is inverted.
    fn mask_step_work(&self, step: &mask::CoverageStep) -> u64 {
        let identity = Matrix::IDENTITY;
        let mut work = self.path_work(&step.path, &identity, step.expansion != 0.0);
        if step.expansion < 0.0 {
            // Filled, then a band erased by a stroke.
            work = work.saturating_add(self.path_work(&step.path, &identity, true));
        }
        if step.inverted {
            work = work.saturating_add(self.fill_work(&step.bounds, &identity));
        }
        work
    }

    /// Draw resolved layer content with `alpha` and `blend` taken on each
    /// paint (for a precomp, `alpha` becomes the opacity its layers inherit
    /// and `blend` is not applied). Callers that need the content
    /// composited as a whole wrap this in a layer and pass `1.0` /
    /// `SrcOver`.
    fn draw_layer_content(
        &mut self,
        content: &LayerDraws<'_>,
        alpha: Scalar,
        blend: BlendMode,
        assets: &HashMap<String, Asset>,
    ) {
        match content {
            LayerDraws::Nothing => {}
            LayerDraws::Shapes { draws, groups } => {
                self.paint_shape_draws(draws, groups, alpha, blend);
            }
            LayerDraws::Solid { rect, paint } => {
                let work = self.fill_work(rect, &Matrix::IDENTITY);
                if !self.charge(work) {
                    return;
                }
                let mut paint = paint.clone();
                scale_paint_alpha(&mut paint, alpha);
                paint.set_blend_mode(blend);
                self.draw_rect(rect, &paint);
            }
            LayerDraws::Precomp { precomp, frame } => {
                let inherited = self.current_opacity;
                self.current_opacity = alpha;
                self.render_precomp(precomp, *frame, assets);
                self.current_opacity = inherited;
            }
        }
    }

    /// Draw the coverage of a layer's masks (white, alpha = coverage) into
    /// the current (transparent) layer.
    ///
    /// Each mask is rendered into a layer of its own — its outline, grown
    /// or shrunk by its expansion and complemented when inverted — and
    /// that layer is composited onto the coverage accumulated so far with
    /// the mask's opacity and the blend mode of its boolean mode (upstream
    /// `AttachMask`, `Layer.cpp`): Add is source-over, Subtract is
    /// destination-out, Intersect is destination-in and Difference is xor.
    fn render_mask_coverage(&mut self, steps: &[mask::CoverageStep]) {
        for step in steps {
            self.save_layer(Some(&composite_paint(step.opacity, step.blend)));

            let mut fill = Paint::new();
            fill.set_color(Color4f::new(1.0, 1.0, 1.0, 1.0));
            if step.expansion > 0.0 {
                fill.set_style(Style::StrokeAndFill);
                fill.set_stroke_width(step.expansion * 2.0);
                fill.set_stroke_join(StrokeJoin::Round);
            } else {
                fill.set_style(Style::Fill);
            }
            self.draw_path(&step.path, &fill);

            if step.expansion < 0.0 {
                // Shrink: erase a band of the expansion's width inside the
                // outline.
                let mut erase = Paint::new();
                erase.set_color(Color4f::new(1.0, 1.0, 1.0, 1.0));
                erase.set_style(Style::Stroke);
                erase.set_stroke_width(step.expansion * -2.0);
                erase.set_stroke_join(StrokeJoin::Round);
                erase.set_blend_mode(BlendMode::DstOut);
                self.draw_path(&step.path, &erase);
            }

            if step.inverted {
                // Complement within the composition: paint wherever the
                // mask's own coverage is absent, and remove it where present.
                let mut complement = Paint::new();
                complement.set_color(Color4f::new(1.0, 1.0, 1.0, 1.0));
                complement.set_style(Style::Fill);
                complement.set_blend_mode(BlendMode::Xor);
                self.draw_rect(&step.bounds, &complement);
            }

            self.restore_layer();
        }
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

        // Outer layer: accumulates mask coverage, then the masked content.
        // The consumer's blend mode applies to the matted result as a whole.
        if layer.blend_mode == BlendMode::SrcOver {
            self.save_layer(None);
        } else {
            self.save_layer(Some(&composite_paint(1.0, layer.blend_mode)));
        }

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
            self.render_layer_content(source, frame, assets, siblings, false);
        }
        self.restore_layer(); // composite mask coverage into the outer layer.

        let mut content_paint = Paint::new();
        content_paint.set_blend_mode(if inverted {
            skia_rs_paint::BlendMode::SrcOut
        } else {
            skia_rs_paint::BlendMode::SrcIn
        });
        self.save_layer(Some(&content_paint));
        self.render_layer_content(layer, frame, assets, siblings, false);
        self.restore_layer(); // composite masked content into the outer layer.

        self.restore_layer(); // composite the outer layer onto the real backdrop.
    }

    /// Resolve a shape layer's items into paint operations.
    ///
    /// The item tree is resolved into a flat list of paint operations (see
    /// [`collect_shape_draws`]) in Lottie's top-to-bottom list order, at
    /// full layer opacity, together with the groups whose opacity must be
    /// applied to their composited draws.
    fn resolve_shapes(
        &mut self,
        shapes: &[Shape],
        frame: Scalar,
    ) -> (Vec<ShapeDraw>, Vec<OpacityGroup>) {
        let mut output = ShapeOutput {
            draws: Vec::new(),
            groups: Vec::new(),
            verb_budget: self.shape_verb_budget,
            layers: self.canvas.supports_layers(),
            budget: self.begin_geometry(),
        };
        let scope = ShapeScope {
            frame,
            matrix: Matrix::IDENTITY,
            pending_trims: &[],
        };
        // The geometry returned for the (non-existent) parent is unused.
        let _ = collect_shape_draws(shapes, None, &scope, &mut output);
        self.shape_verb_budget = output.verb_budget;
        self.end_geometry(&output.budget);
        (output.draws, output.groups)
    }

    /// Paint resolved shape draws bottom-up (so that the first item in the
    /// JSON ends up on top), opening an offscreen layer around the draws of
    /// each [`OpacityGroup`]. `alpha` and `blend` are taken on every paint.
    fn paint_shape_draws(
        &mut self,
        draws: &[ShapeDraw],
        groups: &[OpacityGroup],
        alpha: Scalar,
        blend: BlendMode,
    ) {
        // Groups are recorded innermost first; index them by the draw that
        // is painted first (`end - 1`) and last (`start`) inside them.
        let mut opens: Vec<Vec<Scalar>> = Vec::new();
        let mut closes: Vec<u32> = Vec::new();
        if !groups.is_empty() {
            opens = vec![Vec::new(); draws.len()];
            closes = vec![0; draws.len()];
            for group in groups {
                if group.start < group.end && group.end <= draws.len() {
                    opens[group.end - 1].push(group.alpha);
                    closes[group.start] += 1;
                }
            }
        }

        // Draws are charged to the frame's work budget in list order, so
        // that when the frame cannot afford them all it is the paints at
        // the top of the list (painted last, and so on top) that are kept.
        let affordable: Vec<bool> = draws
            .iter()
            .map(|draw| {
                let stroked = draw.paint.style() != Style::Fill;
                let work = self.path_work(&draw.path, &draw.matrix, stroked);
                self.charge(work)
            })
            .collect();

        for (index, draw) in draws.iter().enumerate().rev() {
            if let Some(opening) = opens.get(index) {
                // Outermost first.
                for group_alpha in opening.iter().rev() {
                    self.save_layer(Some(&composite_paint(*group_alpha, BlendMode::SrcOver)));
                }
            }

            // A draw the frame can no longer afford is skipped; the group
            // layers around it still open and close so the canvas stays
            // balanced.
            if affordable[index] {
                self.save();
                self.concat(&draw.matrix);
                if alpha >= 1.0 && blend == BlendMode::SrcOver {
                    self.draw_path(&draw.path, &draw.paint);
                } else {
                    let mut paint = draw.paint.clone();
                    scale_paint_alpha(&mut paint, alpha);
                    paint.set_blend_mode(blend);
                    self.draw_path(&draw.path, &paint);
                }
                self.restore();
            }

            for _ in 0..closes.get(index).copied().unwrap_or(0) {
                self.restore_layer();
            }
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
        if self.precomp_budget == 0 || !self.charge(LAYER_WORK) {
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

/// The draws `start..end` of a shape layer's draw list belong to one group
/// (or to the layer's own top-level transform items) whose opacity `alpha`
/// applies to them as a whole: they are painted into an offscreen layer
/// that is composited at `alpha`.
struct OpacityGroup {
    /// Index of the group's first draw (the topmost one).
    start: usize,
    /// One past the index of the group's last draw.
    end: usize,
    /// Group opacity, `0.0..1.0`.
    alpha: Scalar,
}

/// What a layer draws once its content has been resolved.
enum LayerDraws<'p> {
    /// Nothing (null/image/text layers, empty shape layers, missing assets).
    Nothing,
    /// A shape layer's paint operations.
    Shapes {
        /// Paint operations, top to bottom.
        draws: Vec<ShapeDraw>,
        /// Groups composited at their own opacity.
        groups: Vec<OpacityGroup>,
    },
    /// A solid layer's rectangle.
    Solid {
        /// The solid's rectangle in layer space.
        rect: Rect,
        /// The solid's paint, at full opacity.
        paint: Paint,
    },
    /// A precomposition instance.
    Precomp {
        /// The referenced composition.
        precomp: &'p PrecompAsset,
        /// The (time-remapped) frame of its content.
        frame: Scalar,
    },
}

impl LayerDraws<'_> {
    /// Whether the content is exactly one draw, so that opacity and blend
    /// mode can be taken on its paint instead of on an offscreen layer.
    const fn is_single_draw(&self) -> bool {
        match self {
            Self::Shapes { draws, .. } => draws.len() == 1,
            Self::Solid { .. } => true,
            Self::Nothing | Self::Precomp { .. } => false,
        }
    }
}

/// Where [`collect_shape_draws`] puts its results, and the budgets it
/// draws on.
struct ShapeOutput {
    /// Paint operations, top to bottom.
    draws: Vec<ShapeDraw>,
    /// Groups composited at their own opacity, innermost first.
    groups: Vec<OpacityGroup>,
    /// Remaining path verbs that may be painted (see
    /// [`MAX_SHAPE_VERBS_PER_FRAME`]).
    verb_budget: usize,
    /// Whether the canvas has real layers for group opacity (each paid for
    /// out of `budget`, see [`OFFSCREEN_LAYER_WORK`]).
    layers: bool,
    /// The frame's remaining work, which geometry work and group opacity
    /// layers are charged to.
    budget: GeometryBudget,
}

/// The frame's work budget while geometry is being resolved, counted in
/// geometry units ([`GEOMETRY_UNITS_PER_WORK`] per work unit).
///
/// The rule for geometry work (building shape and mask paths,
/// transforming, merging, trimming and dashing them, and resolving gradient
/// stops) is that it is charged *before* it is done, by an upper bound on
/// its size. A charge the frame cannot afford is refused without spending
/// anything, the work is not done, and the budget is *exhausted*: every
/// later charge in the frame is refused too, so no further geometry is
/// resolved. What was resolved before keeps the work left over and can
/// still be drawn.
#[derive(Debug, Clone, Copy)]
struct GeometryBudget {
    /// Remaining geometry units.
    units: u64,
    /// Whether a charge has been refused in this frame.
    exhausted: bool,
}

impl GeometryBudget {
    /// Charge `units` of geometry work about to be done. `false` (and the
    /// budget is exhausted) when the frame cannot afford it, in which case
    /// the caller must not do the work.
    const fn charge(&mut self, units: u64) -> bool {
        if self.exhausted || units > self.units {
            self.exhausted = true;
            return false;
        }
        self.units -= units;
        true
    }

    /// Pay for one offscreen layer, if the frame can afford it. A refused
    /// layer has a cheaper fallback, so it does not exhaust the budget.
    const fn take_layer(&mut self) -> bool {
        let cost = OFFSCREEN_LAYER_WORK * GEOMETRY_UNITS_PER_WORK;
        if self.units < cost {
            return false;
        }
        self.units -= cost;
        true
    }
}

/// Total verb count of `paths`, as a charge.
fn verb_total(paths: &[Path]) -> u64 {
    let verbs: usize = paths.iter().map(Path::verb_count).sum();
    u64::try_from(verbs).unwrap_or(u64::MAX)
}

/// `count` as a charge.
fn units(count: usize) -> u64 {
    u64::try_from(count).unwrap_or(u64::MAX)
}

/// The paint an offscreen layer is composited with: opacity `alpha` and
/// `blend`.
fn composite_paint(alpha: Scalar, blend: BlendMode) -> Paint {
    let mut paint = Paint::new();
    paint.set_color(Color4f::new(1.0, 1.0, 1.0, alpha));
    paint.set_blend_mode(blend);
    paint
}

/// Multiply a paint's alpha by `factor`.
fn scale_paint_alpha(paint: &mut Paint, factor: Scalar) {
    let color = paint.color();
    paint.set_color(Color4f::new(color.r, color.g, color.b, color.a * factor));
}

/// State a shape group inherits from its ancestors.
struct ShapeScope<'a> {
    /// Frame being rendered.
    frame: Scalar,
    /// Accumulated transform of the enclosing groups.
    matrix: Matrix,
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
///   The opacity applies to the group's composited draws: when the group
///   paints more than once (and a layer is available) its draws are
///   recorded as an [`OpacityGroup`]; otherwise it scales the paints' alpha.
fn collect_shape_draws<'s>(
    shapes: &'s [Shape],
    group_transform: Option<&Transform>,
    scope: &ShapeScope<'s>,
    output: &mut ShapeOutput,
) -> Vec<Path> {
    let frame = scope.frame;
    if output.budget.exhausted {
        return Vec::new();
    }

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
    let first_draw = output.draws.len();

    let own_trims: Vec<&TrimPathShape> = shapes
        .iter()
        .filter_map(|shape| match shape {
            Shape::TrimPath(trim) => Some(trim),
            _ => None,
        })
        .collect();
    let mut reached_trims = 0;
    let mut geometry: Vec<Path> = Vec::new();

    // Every piece of geometry work below is charged to the frame's budget
    // before it is done; once a charge is refused, nothing more is
    // resolved (see `GeometryBudget`).
    for shape in shapes {
        match shape {
            Shape::Rectangle(_) | Shape::Ellipse(_) | Shape::Path(_) | Shape::Polystar(_) => {
                if !output.budget.charge(item_units(shape, frame)) {
                    break;
                }
                geometry.extend(item_path(shape, frame));
            }
            Shape::Group(group) => {
                let mut pending: Vec<&TrimPathShape> = own_trims[reached_trims..].to_vec();
                pending.extend_from_slice(scope.pending_trims);
                let child_scope = ShapeScope {
                    frame,
                    matrix,
                    pending_trims: &pending,
                };
                geometry.extend(collect_shape_draws(
                    &group.shapes,
                    group.transform.as_ref(),
                    &child_scope,
                    output,
                ));
            }
            Shape::TrimPath(trim) => {
                if !output
                    .budget
                    .charge(verb_total(&geometry).saturating_mul(TRIM_VERB_UNITS))
                {
                    break;
                }
                geometry = apply_trim(std::mem::take(&mut geometry), trim, frame);
                reached_trims += 1;
            }
            Shape::Fill(_)
            | Shape::Stroke(_)
            | Shape::GradientFill(_)
            | Shape::GradientStroke(_) => {
                let later_trims = own_trims[reached_trims..]
                    .iter()
                    .chain(scope.pending_trims)
                    .copied();
                if !collect_paint(shape, &geometry, later_trims, &matrix, frame, output) {
                    break;
                }
            }
            _ => {}
        }
    }

    apply_group_opacity(output, first_draw, local_opacity);

    // Hand the geometry to the parent in its space.
    if !output.budget.charge(verb_total(&geometry)) {
        return Vec::new();
    }
    geometry
        .into_iter()
        .map(|path| path.transformed(&local))
        .collect()
}

/// Geometry units for building the path of a geometry item (rectangle,
/// ellipse, path or polystar) at `frame`.
fn item_units(shape: &Shape, frame: Scalar) -> u64 {
    match shape {
        Shape::Path(path_shape) => units(path_shape.path.resolution_bound()),
        Shape::Polystar(star) => PRIMITIVE_UNITS.saturating_add(units(star.vertex_bound_at(frame))),
        _ => PRIMITIVE_UNITS,
    }
}

/// The path of a geometry item at `frame` (`None` for other items, or
/// when the item has no geometry).
fn item_path(shape: &Shape, frame: Scalar) -> Option<Path> {
    match shape {
        Shape::Rectangle(rect) => rect.to_path(frame),
        Shape::Ellipse(ellipse) => ellipse.to_path(frame),
        Shape::Path(path_shape) => path_shape.to_path(frame),
        Shape::Polystar(star) => star.to_path(frame),
        _ => None,
    }
}

/// Resolve a paint item over `geometry` (everything before it in its
/// list), passed through `later_trims`, into a draw under `matrix`.
///
/// Every paint covers all the geometry before it, so the total is
/// quadratic in the list length: the verbs are charged to the frame's verb
/// budget (past which the paint is skipped), and each trim, the merge, and
/// the paint's own dashing and gradient stops to its geometry budget,
/// before each is done. `false` when the geometry budget refused one, so
/// nothing more is to be resolved.
fn collect_paint<'t>(
    shape: &Shape,
    geometry: &[Path],
    mut later_trims: impl Iterator<Item = &'t TrimPathShape>,
    matrix: &Matrix,
    frame: Scalar,
    output: &mut ShapeOutput,
) -> bool {
    let cost: usize = geometry.iter().map(Path::verb_count).sum();
    if cost > output.verb_budget {
        output.verb_budget = 0;
        return true;
    }
    output.verb_budget -= cost;

    let merged = match later_trims.next() {
        None => {
            if !output.budget.charge(verb_total(geometry)) {
                return false;
            }
            merge_paths(geometry)
        }
        Some(first) => {
            let mut painted = geometry.to_vec();
            for trim in std::iter::once(first).chain(later_trims) {
                let trim_units = verb_total(&painted).saturating_mul(TRIM_VERB_UNITS);
                if !output.budget.charge(trim_units) {
                    return false;
                }
                painted = apply_trim(painted, trim, frame);
            }
            if !output.budget.charge(verb_total(&painted)) {
                return false;
            }
            merge_paths(&painted)
        }
    };
    if merged.is_empty() {
        return true;
    }
    if let Some((path, paint)) = resolve_shape_paint(shape, merged, frame, 1.0, &mut output.budget)
    {
        output.draws.push(ShapeDraw {
            matrix: *matrix,
            path,
            paint,
        });
    }
    !output.budget.exhausted
}

/// Apply a group's opacity to what it painted: the draws from `first_draw`
/// on (its own paints and those of its child groups).
///
/// Several draws are composited as a whole through an [`OpacityGroup`]
/// while the layer budget lasts; a single draw (or a canvas without
/// layers) takes the opacity on its paint.
fn apply_group_opacity(output: &mut ShapeOutput, first_draw: usize, opacity: Scalar) {
    if opacity >= 1.0 {
        return;
    }
    let painted = output.draws.len() - first_draw;
    if painted > 1 && output.layers && output.budget.take_layer() {
        output.groups.push(OpacityGroup {
            start: first_draw,
            end: output.draws.len(),
            alpha: opacity,
        });
    } else {
        for draw in &mut output.draws[first_draw..] {
            scale_paint_alpha(&mut draw.paint, opacity);
        }
    }
}

/// Geometry units for resolving a layer's masks at `frame`: building each
/// mask path three times (for the clip chain, the combined clip and
/// coverage). Drawing
/// them is charged separately, by what each draw costs.
fn mask_units(masks: &[mask::Mask], frame: Scalar) -> u64 {
    masks
        .iter()
        .filter(|m| m.is_active(frame))
        .take(mask::MAX_MASKS_PER_LAYER)
        .fold(0_u64, |vertices, m| {
            vertices.saturating_add(units(m.path.resolution_bound()))
        })
        .saturating_mul(3)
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
///
/// Dashing and gradient stop resolution are charged to `budget` before
/// they are done; `None` when it refuses them.
fn resolve_shape_paint(
    shape: &Shape,
    mut geometry: Path,
    frame: Scalar,
    opacity: Scalar,
    budget: &mut GeometryBudget,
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
            if !budget.charge(units(gf.colors.resolution_bound()).saturating_mul(STOP_UNITS)) {
                return None;
            }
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
            geometry = resolve_stroke(
                &mut paint,
                &geometry,
                &StrokeParams {
                    width: stroke.width_at(frame),
                    cap: stroke.line_cap,
                    join: stroke.line_join,
                    miter_limit: stroke.miter_limit,
                    dash_intervals: stroke.dash_intervals_at(frame),
                    dash_offset: stroke.dash_offset_at(frame),
                },
                budget,
            )?;
        }
        Shape::GradientStroke(gs) => {
            geometry = resolve_stroke(
                &mut paint,
                &geometry,
                &StrokeParams {
                    width: gs.width_at(frame),
                    cap: gs.line_cap,
                    join: gs.line_join,
                    miter_limit: gs.miter_limit,
                    dash_intervals: gs.dash_intervals_at(frame),
                    dash_offset: gs.dash_offset_at(frame),
                },
                budget,
            )?;
            let alpha = opacity_factor(&gs.opacity, frame) * opacity;
            paint.set_color(Color4f::new(1.0, 1.0, 1.0, alpha));
            if !budget.charge(units(gs.colors.resolution_bound()).saturating_mul(STOP_UNITS)) {
                return None;
            }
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

/// Resolved stroke geometry parameters shared by solid (`st`) and gradient
/// (`gs`) strokes.
struct StrokeParams {
    /// Stroke width.
    width: Scalar,
    /// Line cap.
    cap: skia_rs_paint::StrokeCap,
    /// Line join.
    join: StrokeJoin,
    /// Miter limit.
    miter_limit: Scalar,
    /// Dash on/off intervals, if dashed.
    dash_intervals: Option<Vec<Scalar>>,
    /// Dash phase.
    dash_offset: Scalar,
}

/// Configure `paint` as a stroke and return the (dashed) geometry to
/// stroke, or `None` when the stroke draws nothing (or `budget` refuses
/// the dashing).
///
/// A stroke whose width is zero, negative or NaN draws nothing, as in
/// upstream `sksg::Draw::onRender` (which skips stroke paints of width
/// `<= 0`) and After Effects; handed to the rasterizer, a zero width would
/// mean a hairline.
fn resolve_stroke(
    paint: &mut Paint,
    geometry: &Path,
    params: &StrokeParams,
    budget: &mut GeometryBudget,
) -> Option<Path> {
    if params.width.is_nan() || params.width <= 0.0 {
        return None;
    }
    paint.set_style(Style::Stroke);
    paint.set_stroke_width(params.width);
    paint.set_stroke_cap(params.cap);
    paint.set_stroke_join(params.join);
    paint.set_stroke_miter(params.miter_limit);
    apply_dash(
        geometry,
        params.dash_intervals.as_deref(),
        params.dash_offset,
        budget,
    )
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
    // No effect (SkTrimPathEffect::Make returns null): the source as is.
    if (!inverted && start <= 0.0 && stop >= 1.0) || (inverted && start >= stop) {
        return path.clone();
    }
    if !inverted && start >= stop {
        return Path::default();
    }

    let measure = PathMeasure::new(path);
    let len = measure.length();
    if len <= 0.0 {
        // SkTrimPathEffect adds nothing for a zero-length source (not even a
        // capped dot), as TrimEffect does.
        return Path::default();
    }

    if inverted {
        // SkTrimPathEffect's inverted mode (tail first, closed contours kept
        // continuous), as Skottie uses it.
        use skia_rs_path::PathEffect;
        skia_rs_path::TrimEffect::new(start, stop, skia_rs_path::TrimMode::Inverted)
            .and_then(|trim| trim.apply(path))
            .unwrap_or_else(|| path.clone())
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
///
/// Measuring the path and generating the dashes are charged to `budget`
/// before they are done; `None` when it refuses them.
fn apply_dash(
    path: &Path,
    intervals: Option<&[Scalar]>,
    phase: Scalar,
    budget: &mut GeometryBudget,
) -> Option<Path> {
    let Some(intervals) = intervals else {
        return Some(path.clone());
    };
    let measure_units = units(path.verb_count()).saturating_mul(MEASURE_VERB_UNITS);
    if !budget.charge(measure_units) {
        return None;
    }
    let Some((period, dashes)) = dash_period(path, intervals) else {
        return Some(path.clone());
    };
    // The dash effect measures the path again and emits every dash.
    if !budget.charge(measure_units.saturating_add(dashes.saturating_mul(DASH_UNITS))) {
        return None;
    }
    // The pattern repeats every `period`, so the phase can be reduced into
    // one period; a non-finite phase reads as no offset.
    let phase = if phase.is_finite() {
        phase.rem_euclid(period)
    } else {
        0.0
    };

    // Lottie allows an odd dash count; Skottie repeats it to an even one
    // before SkDashPathEffect::Make, which rejects odd counts.
    let mut intervals = intervals.to_vec();
    if intervals.len() % 2 == 1 {
        intervals.extend_from_within(..);
    }
    Some(skia_rs_path::DashEffect::new(intervals, phase).map_or_else(
        || path.clone(),
        |dash| {
            use skia_rs_path::PathEffect;
            dash.apply(path).unwrap_or_else(|| path.clone())
        },
    ))
}

/// Validate a dash pattern against `path` and return its period (the
/// length after which it repeats) and an upper bound on the number of
/// dash intervals it splits the path into, or `None` when the pattern must
/// not be applied.
fn dash_period(path: &Path, intervals: &[Scalar]) -> Option<(Scalar, u64)> {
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

    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "non-negative and at most MAX_DASH_COUNT"
    )]
    let dashes = dash_count.ceil() as u64 + 1;

    // An odd interval count repeats only after two passes (on/off roles
    // swap on the second pass).
    let period = if intervals.len().is_multiple_of(2) {
        sum
    } else {
        sum * 2.0
    };
    Some((period, dashes))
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

    fn supports_layers(&self) -> bool {
        true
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
    #[test]
    fn trimming_a_zero_length_shape_draws_nothing() {
        let mut b = skia_rs_path::PathBuilder::new();
        b.move_to(5.0, 5.0).line_to(5.0, 5.0);
        let dot = b.build();
        assert!(super::trim_path(&dot, 0.25, 0.75, false).is_empty());
        assert!(super::trim_path(&dot, 0.25, 0.75, true).is_empty());
        // A no-op trim keeps it (its cap still draws a dot).
        assert!(!super::trim_path(&dot, 0.0, 1.0, false).is_empty());
        assert!(!super::trim_path(&dot, 0.75, 0.25, true).is_empty());
    }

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

        // 1000 / 15 * 2 intervals, rounded up, plus a partial one.
        assert_eq!(dash_period(&path, &[10.0, 5.0]), Some((15.0, 135)));
        // Odd counts repeat after two passes.
        assert_eq!(dash_period(&path, &[10.0, 5.0, 5.0]), Some((40.0, 151)));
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
            elapsed < crate::time_bound(20),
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

    // ---------------------------------------------------------------------
    // Compositing regressions: zero-width strokes, group/layer opacity,
    // layer blend modes, mask coverage, gradient strokes, work budgets.
    // ---------------------------------------------------------------------

    /// Premultiplied RGBA bytes of pixel (`x`, `y`).
    fn rgba(buffer: &PixelBuffer, x: usize, y: usize) -> [u8; 4] {
        let offset = y * buffer.stride + x * 4;
        [
            buffer.pixels[offset],
            buffer.pixels[offset + 1],
            buffer.pixels[offset + 2],
            buffer.pixels[offset + 3],
        ]
    }

    #[track_caller]
    fn assert_rgba(buffer: &PixelBuffer, x: usize, y: usize, want: [u8; 4], what: &str) {
        let got = rgba(buffer, x, y);
        let close = got
            .iter()
            .zip(want.iter())
            .all(|(a, b)| a.abs_diff(*b) <= 6);
        assert!(
            close,
            "{what}: pixel ({x}, {y}) is {got:?}, expected {want:?}"
        );
    }

    const CLEAR_PX: [u8; 4] = [0, 0, 0, 0];
    const RED_PX: [u8; 4] = [255, 0, 0, 255];
    const GREEN_PX: [u8; 4] = [0, 255, 0, 255];
    const BLUE_PX: [u8; 4] = [0, 0, 255, 255];
    const HALF_RED_PX: [u8; 4] = [128, 0, 0, 128];
    const GREEN: &str = r#"{"ty":"fl","c":{"a":0,"k":[0,1,0,1]},"o":{"a":0,"k":100}}"#;
    /// 100x100 ellipse centred at (100, 100).
    const ELLIPSE_100: &str = r#"{"ty":"el","s":{"a":0,"k":[100,100]},"p":{"a":0,"k":[100,100]}}"#;
    /// Open horizontal line from (20,100) to (180,100).
    const LINE_160: &str = r#"{"ty":"sh","ks":{"a":0,"k":{
        "i":[[0,0],[0,0]],"o":[[0,0],[0,0]],"v":[[20,100],[180,100]],"c":false}}}"#;
    const DASH_20_20: &str = r#""d":[{"n":"d","v":{"a":0,"k":20}},{"n":"g","v":{"a":0,"k":20}},
        {"n":"o","v":{"a":0,"k":0}}]"#;

    /// A 200x200, 60-frame composition.
    fn comp200(layers: &[&str], assets: &str) -> String {
        format!(
            r#"{{"fr":30,"ip":0,"op":60,"w":200,"h":200,"assets":[{assets}],"layers":[{}]}}"#,
            layers.join(",")
        )
    }

    /// A shape layer; `fields` are extra layer members (each ending in a
    /// comma), `ks` is the body of its transform object.
    fn shape_layer_with(fields: &str, ks: &str, shapes: &[&str]) -> String {
        format!(
            r#"{{"ty":4,{fields}"ks":{{{ks}}},"shapes":[{}],"ip":0,"op":60}}"#,
            shapes.join(",")
        )
    }

    fn render200(layers: &[&str], assets: &str) -> PixelBuffer {
        rasterize(&comp200(layers, assets), 0.0, 200, 200)
    }

    fn blue_stroke(width: Scalar) -> String {
        format!(
            r#"{{"ty":"st","c":{{"a":0,"k":[0,0,1,1]}},"o":{{"a":0,"k":100}},"w":{{"a":0,"k":{width}}}}}"#
        )
    }

    /// Blue-to-blue gradient stroke of `width` with extra members.
    fn blue_gradient_stroke(width: Scalar, extra: &str) -> String {
        format!(
            r#"{{"ty":"gs","t":1,"o":{{"a":0,"k":100}},"w":{{"a":0,"k":{width}}},
                "g":{{"p":2,"k":{{"a":0,"k":[0,0,0,1,1,0,0,1]}}}},
                "s":{{"a":0,"k":[0,0]}},"e":{{"a":0,"k":[200,0]}}{extra}}}"#
        )
    }

    #[test]
    fn test_zero_width_stroke_draws_nothing() {
        for stroke in [blue_stroke(0.0), blue_gradient_stroke(0.0, "")] {
            let layer = shape_layer_with("", "", &[ELLIPSE_100, &stroke]);
            let buffer = render200(&[&layer], "");
            for (x, y) in [(150, 100), (100, 50), (100, 150), (50, 100)] {
                assert_rgba(&buffer, x, y, CLEAR_PX, "zero-width stroke outline");
            }
            assert!(buffer.pixels.iter().all(|b| *b == 0), "nothing is drawn");
        }

        // A width animating up from zero draws nothing at zero and a stroke
        // once it is positive; a negative width draws nothing either.
        let animated = r#"{"ty":"st","c":{"a":0,"k":[0,0,1,1]},"w":{"a":1,"k":[
            {"t":0,"s":[0]},{"t":10,"s":[10]}]}}"#;
        let json = comp200(&[&shape_layer_with("", "", &[ELLIPSE_100, animated])], "");
        assert!(RecordingCanvas::render(&json, 0.0).draws.is_empty());
        let later = RecordingCanvas::render(&json, 10.0);
        assert_eq!(later.draws.len(), 1);
        assert_eq!(later.draws[0].paint.stroke_width(), 10.0);
        let negative = comp200(
            &[&shape_layer_with(
                "",
                "",
                &[ELLIPSE_100, &blue_stroke(-3.0)],
            )],
            "",
        );
        assert!(RecordingCanvas::render(&negative, 0.0).draws.is_empty());
    }

    #[test]
    fn test_layer_opacity_composites_overlapping_draws() {
        // Two overlapping red rects (x 70..110 and 90..130) at 50% layer
        // opacity: the overlap must not be more opaque than the rest.
        let left = group(&[&rc(90.0, 100.0, 40.0, 40.0, ""), RED]);
        let right = group(&[&rc(110.0, 100.0, 40.0, 40.0, ""), RED]);
        let layer = shape_layer_with("", r#""o":{"a":0,"k":50}"#, &[&left, &right]);
        let buffer = render200(&[&layer], "");
        assert_rgba(&buffer, 80, 100, HALF_RED_PX, "left rect only");
        assert_rgba(&buffer, 100, 100, HALF_RED_PX, "overlap of both rects");
        assert_rgba(&buffer, 120, 100, HALF_RED_PX, "right rect only");
        assert_rgba(&buffer, 140, 100, CLEAR_PX, "outside");

        // Stroke over a fill of the same colour: no darker band where the
        // stroke overlaps the fill.
        let both = group(&[ELLIPSE_100, &blue_stroke(20.0), BLUE]);
        let layer = shape_layer_with("", r#""o":{"a":0,"k":50}"#, &[&both]);
        let buffer = render200(&[&layer], "");
        for x in [100, 145, 155] {
            assert_rgba(&buffer, x, 100, [0, 0, 128, 128], "stroke+fill at 50%");
        }
    }

    #[test]
    fn test_group_opacity_composites_overlapping_draws() {
        let left = group(&[&rc(90.0, 100.0, 40.0, 40.0, ""), RED]);
        let right = group(&[&rc(110.0, 100.0, 40.0, 40.0, ""), RED]);
        let outer = group(&[&left, &right, r#"{"ty":"tr","o":{"a":0,"k":50}}"#]);
        let buffer = render200(&[&shape_layer_with("", "", &[&outer])], "");
        assert_rgba(&buffer, 80, 100, HALF_RED_PX, "left rect only");
        assert_rgba(&buffer, 100, 100, HALF_RED_PX, "overlap inside the group");

        // Group opacity and layer opacity multiply: 50% of 50%.
        let layer = shape_layer_with("", r#""o":{"a":0,"k":50}"#, &[&outer]);
        let buffer = render200(&[&layer], "");
        assert_rgba(&buffer, 100, 100, [64, 0, 0, 64], "group in a 50% layer");

        // A second, opaque group in the same layer is not affected.
        let opaque = group(&[&rc(100.0, 160.0, 40.0, 20.0, ""), BLUE]);
        let buffer = render200(&[&shape_layer_with("", "", &[&outer, &opaque])], "");
        assert_rgba(&buffer, 100, 160, BLUE_PX, "sibling group");
        assert_rgba(&buffer, 100, 100, HALF_RED_PX, "translucent group");
    }

    #[test]
    fn test_precomp_opacity_composites_its_layers() {
        let left = shape_layer_with("", "", &[&rc(90.0, 100.0, 40.0, 40.0, ""), RED]);
        let right = shape_layer_with("", "", &[&rc(110.0, 100.0, 40.0, 40.0, ""), RED]);
        let asset = format!(r#"{{"id":"c","w":200,"h":200,"layers":[{left},{right}]}}"#);
        let precomp =
            r#"{"ty":0,"refId":"c","ks":{"o":{"a":0,"k":50}},"w":200,"h":200,"ip":0,"op":60}"#;
        let buffer = render200(&[precomp], &asset);
        assert_rgba(&buffer, 80, 100, HALF_RED_PX, "one precomp layer");
        assert_rgba(
            &buffer,
            100,
            100,
            HALF_RED_PX,
            "overlap of two precomp layers",
        );
    }

    /// A single draw takes opacity on its paint (no layer), and a canvas
    /// without real layers keeps the per-paint behaviour throughout.
    #[test]
    fn test_opacity_shortcuts_without_layers() {
        let single = shape_layer_with(
            "",
            r#""o":{"a":0,"k":50}"#,
            &[&rc(100.0, 100.0, 40.0, 40.0, ""), RED],
        );
        let canvas = RecordingCanvas::render(&comp200(&[&single], ""), 0.0);
        assert_eq!(canvas.draws.len(), 1);
        assert!((canvas.draws[0].paint.color().a - 0.5).abs() < 1e-6);

        let left = group(&[&rc(90.0, 100.0, 40.0, 40.0, ""), RED]);
        let right = group(&[
            &rc(110.0, 100.0, 40.0, 40.0, ""),
            RED,
            r#"{"ty":"tr","o":{"a":0,"k":50}}"#,
        ]);
        let layer = shape_layer_with(r#""bm":1,"#, r#""o":{"a":0,"k":50}"#, &[&left, &right]);
        let canvas = RecordingCanvas::render(&comp200(&[&layer], ""), 0.0);
        assert_eq!(canvas.draws.len(), 2);
        // Painted bottom-up: the right (translucent) group first.
        assert!((canvas.draws[0].paint.color().a - 0.25).abs() < 1e-6);
        assert!((canvas.draws[1].paint.color().a - 0.5).abs() < 1e-6);
        for draw in &canvas.draws {
            assert_eq!(draw.paint.blend_mode(), BlendMode::Multiply);
        }
    }

    #[test]
    fn test_layer_blend_modes_are_applied() {
        let backdrop = shape_layer_with("", "", &[&rc(100.0, 100.0, 160.0, 160.0, ""), GREEN]);

        // Multiply, single draw: red x green = black.
        let top = shape_layer_with(r#""bm":1,"#, "", &[&rc(100.0, 100.0, 40.0, 40.0, ""), RED]);
        let buffer = render200(&[&top, &backdrop], "");
        assert_rgba(&buffer, 100, 100, [0, 0, 0, 255], "multiply");
        assert_rgba(&buffer, 60, 100, GREEN_PX, "backdrop");

        // Multiply, several draws (through a layer).
        let two = shape_layer_with(
            r#""bm":1,"#,
            "",
            &[
                &group(&[&rc(90.0, 100.0, 40.0, 40.0, ""), RED]),
                &group(&[&rc(110.0, 100.0, 40.0, 40.0, ""), RED]),
            ],
        );
        let buffer = render200(&[&two, &backdrop], "");
        for x in [80, 100, 120] {
            assert_rgba(&buffer, x, 100, [0, 0, 0, 255], "multiply through a layer");
        }
        assert_rgba(&buffer, 40, 100, GREEN_PX, "backdrop");

        // Screen (2): red + green = yellow. Add (16) likewise.
        for bm in [2, 16] {
            let top = shape_layer_with(
                &format!(r#""bm":{bm},"#),
                "",
                &[&rc(100.0, 100.0, 40.0, 40.0, ""), RED],
            );
            let buffer = render200(&[&top, &backdrop], "");
            assert_rgba(&buffer, 100, 100, [255, 255, 0, 255], "screen/add");
        }

        // Difference (10) on a precomp layer: red vs green = yellow.
        let inner = shape_layer_with("", "", &[&rc(100.0, 100.0, 40.0, 40.0, ""), RED]);
        let asset = format!(r#"{{"id":"c","w":200,"h":200,"layers":[{inner}]}}"#);
        let precomp = r#"{"ty":0,"bm":10,"refId":"c","ks":{},"w":200,"h":200,"ip":0,"op":60}"#;
        let buffer = render200(&[precomp, &backdrop], &asset);
        assert_rgba(
            &buffer,
            100,
            100,
            [255, 255, 0, 255],
            "difference on a precomp",
        );
        assert_rgba(&buffer, 60, 100, GREEN_PX, "backdrop");

        // A matted layer blends its matted result with the backdrop.
        let source = shape_layer_with(r#""td":1,"#, "", &[ELLIPSE_100, RED]);
        let consumer = shape_layer_with(
            r#""tt":1,"bm":1,"#,
            "",
            &[&rc(100.0, 100.0, 160.0, 160.0, ""), RED],
        );
        let buffer = render200(&[&source, &consumer, &backdrop], "");
        assert_rgba(
            &buffer,
            100,
            100,
            [0, 0, 0, 255],
            "multiplied inside the matte",
        );
        assert_rgba(&buffer, 30, 30, GREEN_PX, "outside the matte");

        // Every Lottie blend mode maps to a paint blend mode.
        let expected = [
            BlendMode::SrcOver,
            BlendMode::Multiply,
            BlendMode::Screen,
            BlendMode::Overlay,
            BlendMode::Darken,
            BlendMode::Lighten,
            BlendMode::ColorDodge,
            BlendMode::ColorBurn,
            BlendMode::HardLight,
            BlendMode::SoftLight,
            BlendMode::Difference,
            BlendMode::Exclusion,
            BlendMode::Hue,
            BlendMode::Saturation,
            BlendMode::Color,
            BlendMode::Luminosity,
            BlendMode::Plus,
        ];
        for (bm, mode) in expected.iter().enumerate() {
            let layer = shape_layer_with(
                &format!(r#""bm":{bm},"#),
                "",
                &[&rc(100.0, 100.0, 40.0, 40.0, ""), RED],
            );
            let anim = Animation::from_json(&comp200(&[&layer], "")).unwrap();
            assert_eq!(anim.layers()[0].blend_mode, *mode, "bm {bm}");
        }
    }

    /// A square mask (60..140) with the given mode, flags and opacity.
    fn square_mask(mode: &str, extra: &str, lo: Scalar, hi: Scalar, opacity: Scalar) -> String {
        format!(
            r#"{{"mode":"{mode}",{extra}"pt":{{"a":0,"k":{{"v":[[{lo},{lo}],[{hi},{lo}],[{hi},{hi}],[{lo},{hi}]],
                "i":[[0,0],[0,0],[0,0],[0,0]],"o":[[0,0],[0,0],[0,0],[0,0]],"c":true}}}},
                "o":{{"a":0,"k":{opacity}}}}}"#
        )
    }

    fn masked_red_layer(masks: &[&str]) -> String {
        shape_layer_with(
            &format!(r#""masksProperties":[{}],"#, masks.join(",")),
            "",
            &[&rc(100.0, 100.0, 180.0, 180.0, ""), RED],
        )
    }

    #[test]
    fn test_mask_opacity_is_coverage() {
        // Add at 50%: half coverage inside, none outside.
        let layer = masked_red_layer(&[&square_mask("a", "", 60.0, 140.0, 50.0)]);
        let buffer = render200(&[&layer], "");
        assert_rgba(&buffer, 100, 100, HALF_RED_PX, "inside a 50% mask");
        assert_rgba(&buffer, 30, 100, CLEAR_PX, "outside the mask");

        // Inverted at 50%: half coverage outside, none inside.
        let layer = masked_red_layer(&[&square_mask("a", r#""inv":true,"#, 60.0, 140.0, 50.0)]);
        let buffer = render200(&[&layer], "");
        assert_rgba(&buffer, 100, 100, CLEAR_PX, "inside an inverted 50% mask");
        assert_rgba(
            &buffer,
            30,
            100,
            HALF_RED_PX,
            "outside an inverted 50% mask",
        );

        // Opaque Add (20..180) then Subtract (60..140) at 50%.
        let layer = masked_red_layer(&[
            &square_mask("a", "", 20.0, 180.0, 100.0),
            &square_mask("s", "", 60.0, 140.0, 50.0),
        ]);
        let buffer = render200(&[&layer], "");
        assert_rgba(&buffer, 100, 100, HALF_RED_PX, "half subtracted");
        assert_rgba(&buffer, 40, 100, RED_PX, "not subtracted");
        assert_rgba(&buffer, 14, 100, CLEAR_PX, "outside the first mask");

        // Opaque Add (20..180) then Intersect (60..140) at 50%.
        let layer = masked_red_layer(&[
            &square_mask("a", "", 20.0, 180.0, 100.0),
            &square_mask("i", "", 60.0, 140.0, 50.0),
        ]);
        let buffer = render200(&[&layer], "");
        assert_rgba(&buffer, 100, 100, HALF_RED_PX, "intersection at 50%");
        assert_rgba(&buffer, 40, 100, CLEAR_PX, "outside the intersection");

        // Add (20..100) at 50% then Add (60..140) at 50%: 75% in the overlap.
        let layer = masked_red_layer(&[
            &square_mask("a", "", 20.0, 100.0, 50.0),
            &square_mask("a", "", 60.0, 140.0, 50.0),
        ]);
        let buffer = render200(&[&layer], "");
        assert_rgba(&buffer, 40, 40, HALF_RED_PX, "first mask only");
        assert_rgba(&buffer, 80, 80, [191, 0, 0, 191], "both masks");
        assert_rgba(&buffer, 120, 120, HALF_RED_PX, "second mask only");

        // Difference of two opaque-ish masks keeps the non-overlap.
        let layer = masked_red_layer(&[
            &square_mask("a", "", 20.0, 100.0, 100.0),
            &square_mask("f", "", 60.0, 140.0, 99.0),
        ]);
        let buffer = render200(&[&layer], "");
        assert_rgba(&buffer, 40, 40, RED_PX, "first only");
        assert_rgba(&buffer, 120, 120, [252, 0, 0, 252], "second only");
        assert!(rgba(&buffer, 80, 80)[3] < 8, "overlap is excluded");

        // The mask applies to the layer's composited content at the layer's
        // opacity: 50% mask on a 50% layer.
        let layer = shape_layer_with(
            &format!(
                r#""masksProperties":[{}],"#,
                square_mask("a", "", 60.0, 140.0, 50.0)
            ),
            r#""o":{"a":0,"k":50}"#,
            &[
                &group(&[&rc(90.0, 100.0, 40.0, 40.0, ""), RED]),
                &group(&[&rc(110.0, 100.0, 40.0, 40.0, ""), RED]),
            ],
        );
        let buffer = render200(&[&layer], "");
        assert_rgba(&buffer, 100, 100, [64, 0, 0, 64], "50% mask in a 50% layer");
    }

    #[test]
    fn test_mask_expansion_grows_and_shrinks_coverage() {
        let grown = masked_red_layer(&[&square_mask(
            "a",
            r#""x":{"a":0,"k":10},"#,
            60.0,
            140.0,
            100.0,
        )]);
        let buffer = render200(&[&grown], "");
        assert_rgba(&buffer, 100, 100, RED_PX, "inside");
        assert_rgba(&buffer, 54, 100, RED_PX, "inside the 10px expansion");
        assert_rgba(&buffer, 145, 100, RED_PX, "inside the 10px expansion");
        assert_rgba(&buffer, 44, 100, CLEAR_PX, "beyond the expansion");

        let shrunk = masked_red_layer(&[&square_mask(
            "a",
            r#""x":{"a":0,"k":-10},"#,
            60.0,
            140.0,
            100.0,
        )]);
        let buffer = render200(&[&shrunk], "");
        assert_rgba(&buffer, 100, 100, RED_PX, "inside");
        assert_rgba(&buffer, 64, 100, CLEAR_PX, "in the 10px contraction");
        assert_rgba(&buffer, 135, 100, CLEAR_PX, "in the 10px contraction");
        assert_rgba(&buffer, 75, 100, RED_PX, "inside the contraction");
    }

    /// Fully opaque masks without expansion that only intersect and
    /// subtract are a chain of clips (the outline, then the hole's
    /// complement), with no offscreen layer and no boolean operation.
    #[test]
    fn test_opaque_masks_stay_a_clip_chain() {
        let layer = masked_red_layer(&[
            &square_mask("a", "", 20.0, 180.0, 100.0),
            &square_mask("s", "", 60.0, 140.0, 100.0),
        ]);
        let json = comp200(&[&layer], "");
        let canvas = RecordingCanvas::render(&json, 0.0);
        assert_eq!(canvas.clip_paths.len(), 2);
        assert!(canvas.clip_paths[1].0.fill_type().is_inverse());
        assert_eq!(WorkCanvas::render(&json).layers, 0);
        let buffer = rasterize(&json, 0.0, 200, 200);
        assert_rgba(&buffer, 100, 100, CLEAR_PX, "subtracted");
        assert_rgba(&buffer, 40, 100, RED_PX, "kept");

        // A canvas without layers falls back to the opaque clip for a
        // partially opaque mask.
        let layer = masked_red_layer(&[&square_mask("a", "", 60.0, 140.0, 50.0)]);
        let canvas = RecordingCanvas::render(&comp200(&[&layer], ""), 0.0);
        assert_eq!(canvas.clip_paths.len(), 1);
    }

    /// Opaque masks that add or take a difference are combined exactly
    /// into one clip, on a canvas without layers too: opposite windings
    /// leave no hole in the overlap, and a later Add or Difference is not
    /// lost.
    #[test]
    fn test_opaque_mask_unions_are_one_exact_clip() {
        // Square 60..140 wound the other way from `square_mask`.
        let reversed = r#"{"mode":"a","pt":{"a":0,"k":{"v":[[60,60],[60,140],[140,140],[140,60]],
            "i":[[0,0],[0,0],[0,0],[0,0]],"o":[[0,0],[0,0],[0,0],[0,0]],"c":true}},
            "o":{"a":0,"k":100}}"#;
        let a = square_mask("a", "", 20.0, 100.0, 100.0);
        let inside = |masks: &[&str], x: Scalar, y: Scalar| {
            let json = comp200(&[&masked_red_layer(masks)], "");
            let canvas = RecordingCanvas::render(&json, 0.0);
            assert_eq!(canvas.clip_paths.len(), 1);
            canvas.clip_paths[0].0.contains(Point::new(x, y))
        };

        assert!(inside(&[&a, reversed], 80.0, 80.0), "overlap of A + B");
        assert!(inside(&[&a, reversed], 120.0, 120.0), "B");
        let hole = square_mask("s", "", 30.0, 50.0, 100.0);
        assert!(
            inside(&[&a, &hole, reversed], 120.0, 120.0),
            "B after a Subtract"
        );
        assert!(!inside(&[&a, &hole, reversed], 40.0, 40.0), "the hole");
        let difference = square_mask("f", "", 60.0, 140.0, 100.0);
        assert!(!inside(&[&a, &difference], 80.0, 80.0), "A xor B");
        assert!(inside(&[&a, &difference], 120.0, 120.0), "A xor B");

        // On a raster canvas: one clip, no offscreen layer.
        let json = comp200(&[&masked_red_layer(&[&a, reversed])], "");
        assert_eq!(WorkCanvas::render(&json).layers, 0);
        let buffer = rasterize(&json, 0.0, 200, 200);
        assert_rgba(&buffer, 80, 80, RED_PX, "overlap");
        assert_rgba(&buffer, 40, 40, RED_PX, "A");
        assert_rgba(&buffer, 120, 120, RED_PX, "B");
        assert_rgba(&buffer, 120, 40, CLEAR_PX, "neither");
    }

    /// Many layers with opaque Add masks are all drawn: their masks are
    /// cheap exact clips, not coverage layers that exhaust the frame.
    #[test]
    fn test_many_layers_with_opaque_mask_unions_are_all_drawn() {
        let layers: Vec<String> = (0..196_u16)
            .map(|i| {
                let x = Scalar::from(i % 14) * 14.0;
                let y = Scalar::from(i / 14) * 14.0;
                let mask = |dx: Scalar| {
                    format!(
                        r#"{{"mode":"a","pt":{{"a":0,"k":{{"v":[[{l},{t}],[{r},{t}],[{r},{b}],[{l},{b}]],
                        "i":[[0,0],[0,0],[0,0],[0,0]],"o":[[0,0],[0,0],[0,0],[0,0]],"c":true}}}},
                        "o":{{"a":0,"k":100}}}}"#,
                        l = x + dx,
                        r = x + dx + 8.0,
                        t = y + 1.0,
                        b = y + 9.0,
                    )
                };
                let (first, second) = (mask(1.0), mask(3.0));
                shape_layer_with(
                    &format!(r#""masksProperties":[{first},{second}],"#),
                    "",
                    &[&rc(x + 7.0, y + 7.0, 14.0, 14.0, ""), RED],
                )
            })
            .collect();
        let layers: Vec<&str> = layers.iter().map(String::as_str).collect();
        let canvas = WorkCanvas::render(&comp200(&layers, ""));
        assert_eq!(canvas.layers, 0);
        assert_eq!(canvas.fill_verbs, 196 * 5);
    }

    #[test]
    fn test_gradient_stroke_honours_dashes_and_stroke_settings() {
        // Dash 20 / gap 20 along the line from x = 20.
        let stroke = blue_gradient_stroke(10.0, &format!(",{DASH_20_20}"));
        let buffer = render200(&[&shape_layer_with("", "", &[LINE_160, &stroke])], "");
        assert_rgba(&buffer, 30, 100, BLUE_PX, "first dash");
        assert_rgba(&buffer, 50, 100, CLEAR_PX, "first gap");
        assert_rgba(&buffer, 70, 100, BLUE_PX, "second dash");
        assert_rgba(&buffer, 90, 100, CLEAR_PX, "second gap");

        // A dash offset of 20 swaps dashes and gaps, as on a solid stroke.
        let offset = blue_gradient_stroke(
            10.0,
            r#","d":[{"n":"d","v":{"a":0,"k":20}},{"n":"g","v":{"a":0,"k":20}},
                {"n":"o","v":{"a":0,"k":20}}]"#,
        );
        let buffer = render200(&[&shape_layer_with("", "", &[LINE_160, &offset])], "");
        assert_rgba(&buffer, 30, 100, CLEAR_PX, "offset gap");
        assert_rgba(&buffer, 50, 100, BLUE_PX, "offset dash");

        // Cap, join and miter limit reach the paint exactly like on "st".
        let gradient = blue_gradient_stroke(6.0, r#","lc":2,"lj":3,"ml":7.5"#);
        let solid =
            r#"{"ty":"st","c":{"a":0,"k":[0,0,1,1]},"w":{"a":0,"k":6},"lc":2,"lj":3,"ml":7.5}"#;
        let paints: Vec<Paint> = [gradient.as_str(), solid]
            .iter()
            .map(|stroke| {
                let json = comp200(&[&shape_layer_with("", "", &[LINE_160, stroke])], "");
                RecordingCanvas::render(&json, 0.0).draws[0].paint.clone()
            })
            .collect();
        for paint in &paints {
            assert_eq!(paint.style(), Style::Stroke);
            assert_eq!(paint.stroke_width(), 6.0);
            assert_eq!(paint.stroke_miter(), 7.5);
            assert_eq!(paint.stroke_cap(), skia_rs_paint::StrokeCap::Round);
            assert_eq!(paint.stroke_join(), StrokeJoin::Bevel);
        }
        assert!(paints[0].shader().is_some());
    }

    /// `n` shapes each followed by a paint describe `n^2 / 2` painted
    /// shapes; the per-frame budget bounds what is actually painted.
    #[test]
    fn test_shape_paint_work_is_bounded_per_frame() {
        let pairs: Vec<String> = (0..4000)
            .map(|i| {
                format!(
                    r#"{{"ty":"el","s":{{"a":0,"k":[9,9]}},"p":{{"a":0,"k":[{},{}]}}}},{RED}"#,
                    i % 120,
                    (i / 120) % 120
                )
            })
            .collect();
        let items: Vec<&str> = pairs.iter().map(String::as_str).collect();
        let json = comp200(&[&shape_layer_with("", "", &items)], "");
        let canvas = RecordingCanvas::render(&json, 0.0);
        let painted: usize = canvas.draws.iter().map(|d| d.path.verb_count()).sum();
        assert!(
            painted <= MAX_SHAPE_VERBS_PER_FRAME,
            "painted {painted} verbs"
        );
        // The paints at the top of the list (the cheapest) are there; the
        // frame's work budget ends the list before the verb budget does.
        assert!(canvas.draws.len() > 500, "{} draws", canvas.draws.len());
        let one = comp200(&[&shape_layer_with("", "", &items[..1])], "");
        let one_shape = RecordingCanvas::render(&one, 0.0).draws[0]
            .path
            .verb_count();
        assert_eq!(
            canvas.draws.last().unwrap().path.verb_count(),
            one_shape,
            "the topmost paint (over one shape, painted last) is kept"
        );

        // An ordinary document is far below the budget and fully painted.
        let few: Vec<&str> = items[..20].to_vec();
        let json = comp200(&[&shape_layer_with("", "", &few)], "");
        assert_eq!(RecordingCanvas::render(&json, 0.0).draws.len(), 20);
    }

    /// Offscreen opacity layers are charged to the frame's work budget;
    /// past it, opacity falls back to per-paint alpha instead of opening an
    /// unbounded number of layers.
    #[test]
    fn test_group_opacity_layers_are_bounded_per_frame() {
        struct CountingCanvas {
            layers: u32,
        }
        impl Canvas for CountingCanvas {
            fn save(&mut self) {}
            fn restore(&mut self) {}
            fn concat(&mut self, _: &Matrix) {}
            fn draw_path(&mut self, _: &Path, _: &Paint) {}
            fn draw_rect(&mut self, _: &Rect, _: &Paint) {}
            fn clip_path(&mut self, _: &Path) {}
            fn clip_rect(&mut self, _: &Rect) {}
            fn get_transform(&self) -> Matrix {
                Matrix::IDENTITY
            }
            fn set_transform(&mut self, _: &Matrix) {}
            fn save_layer(&mut self, _: Option<&Paint>) {
                self.layers += 1;
            }
            fn supports_layers(&self) -> bool {
                true
            }
        }

        let translucent = group(&[
            &rc(10.0, 10.0, 5.0, 5.0, ""),
            RED,
            BLUE,
            r#"{"ty":"tr","o":{"a":0,"k":50}}"#,
        ]);
        let groups: Vec<&str> = std::iter::repeat_n(translucent.as_str(), 3000).collect();
        let anim =
            Animation::from_json(&comp200(&[&shape_layer_with("", "", &groups)], "")).unwrap();
        let mut canvas = CountingCanvas { layers: 0 };
        let mut ctx = RenderContext::new(&mut canvas);
        anim.render_frame(&mut ctx, 0.0);
        // 3,000 groups ask for 3,000 layers; the frame's work budget pays
        // for a few hundred, and the rest take the per-paint fallback.
        let affordable = u32::try_from(MAX_WORK_PER_FRAME / OFFSCREEN_LAYER_WORK).unwrap();
        let first_frame = canvas.layers;
        assert!(first_frame <= affordable, "{first_frame} layers");
        assert!(first_frame > affordable / 2, "{first_frame} layers");

        // The budget is per frame.
        let mut canvas = CountingCanvas { layers: 0 };
        let mut ctx = RenderContext::new(&mut canvas);
        anim.render_frame(&mut ctx, 0.0);
        anim.render_frame(&mut ctx, 1.0);
        assert_eq!(canvas.layers, 2 * first_frame);
    }

    #[test]
    fn test_auto_orient_rotates_along_the_motion_path() {
        // Moving straight down: the layer's +x axis turns to point down, so
        // a rect extending 30px along +x extends downwards instead.
        let ks = r#""p":{"a":1,"k":[{"t":0,"s":[100,40,0]},{"t":60,"s":[100,160,0]}]}"#;
        let bar = [rc(15.0, 0.0, 30.0, 6.0, ""), RED.to_string()];
        let items: Vec<&str> = bar.iter().map(String::as_str).collect();
        let oriented = comp200(&[&shape_layer_with(r#""ao":1,"#, ks, &items)], "");
        let buffer = rasterize(&oriented, 30.0, 200, 200);
        assert_rgba(&buffer, 100, 120, RED_PX, "bar points down");
        assert_rgba(&buffer, 120, 100, CLEAR_PX, "bar no longer points right");

        let plain = comp200(&[&shape_layer_with("", ks, &items)], "");
        let buffer = rasterize(&plain, 30.0, 200, 200);
        assert_rgba(&buffer, 120, 100, RED_PX, "without ao the bar points right");

        // A layer that does not move is not rotated.
        let still = comp200(
            &[&shape_layer_with(
                r#""ao":1,"#,
                r#""p":{"a":0,"k":[100,100,0]}"#,
                &items,
            )],
            "",
        );
        let buffer = rasterize(&still, 30.0, 200, 200);
        assert_rgba(&buffer, 120, 100, RED_PX, "static position: no rotation");
    }

    #[test]
    fn test_duplicate_json_keys_resolve_to_the_last() {
        let json = r##"{"fr":30,"ip":0,"op":60,"w":10,"w":200,"h":200,"layers":[
            {"ty":1,"sr":1,"sr":2,"sc":"#00ff00","sc":"#ff0000","sw":200,"sh":200,
             "ks":{},"ip":0,"op":60}]}"##;
        let anim = Animation::from_json(json).unwrap();
        assert_eq!(anim.width(), 200.0);
        assert_eq!(anim.layers()[0].time_stretch, 2.0);
        assert_eq!(
            Animation::from_bytes(json.as_bytes()).unwrap().width(),
            200.0
        );
        let buffer = rasterize(json, 0.0, 200, 200);
        assert_rgba(&buffer, 100, 100, RED_PX, "last solid colour wins");
    }

    /// A canvas with real layers that only counts what it is asked to do.
    #[derive(Default)]
    struct WorkCanvas {
        layers: u64,
        rects: u64,
        fill_verbs: u64,
        stroke_verbs: u64,
    }

    impl WorkCanvas {
        fn render(json: &str) -> Self {
            let anim = Animation::from_json(json).unwrap();
            let mut canvas = Self::default();
            let mut ctx = RenderContext::new(&mut canvas);
            anim.render_frame(&mut ctx, 0.0);
            canvas
        }

        /// What the counted operations cost, by the renderer's own rates
        /// (every rect counted as a whole frame).
        const fn work(&self) -> u64 {
            self.layers * OFFSCREEN_LAYER_WORK
                + self.rects * FRAME_FILL_WORK
                + self.fill_verbs * FILL_VERB_WORK
                + self.stroke_verbs * STROKE_VERB_WORK
        }
    }

    impl Canvas for WorkCanvas {
        fn save(&mut self) {}
        fn restore(&mut self) {}
        fn concat(&mut self, _: &Matrix) {}
        fn draw_path(&mut self, path: &Path, paint: &Paint) {
            let verbs = u64::try_from(path.verb_count()).unwrap();
            if paint.style() == Style::Fill {
                self.fill_verbs += verbs;
            } else {
                self.stroke_verbs += verbs;
            }
        }
        fn draw_rect(&mut self, _: &Rect, _: &Paint) {
            self.rects += 1;
        }
        fn clip_path(&mut self, _: &Path) {}
        fn clip_rect(&mut self, _: &Rect) {}
        fn get_transform(&self) -> Matrix {
            Matrix::IDENTITY
        }
        fn set_transform(&mut self, _: &Matrix) {}
        fn save_layer(&mut self, _: Option<&Paint>) {
            self.layers += 1;
        }
        fn supports_layers(&self) -> bool {
            true
        }
    }

    /// A full-frame solid layer of the 200 x 200 test composition.
    fn solid200(extra: &str) -> String {
        format!(r##"{{"ty":1,"sc":"#ff0000","sw":200,"sh":200,"ip":0,"op":60{extra}}}"##)
    }

    /// Thousands of full-frame solids are each cheap to describe and each
    /// repaint the whole frame; the work budget stops the frame.
    #[test]
    fn test_work_budget_bounds_full_frame_solids() {
        let solid = solid200("");
        let layers: Vec<&str> = std::iter::repeat_n(solid.as_str(), 20_000).collect();
        let canvas = WorkCanvas::render(&comp200(&layers, ""));
        assert!(canvas.work() <= MAX_WORK_PER_FRAME, "{}", canvas.work());
        // The budget is spent on solids, not lost.
        assert!(canvas.rects > 1_500, "{} solids", canvas.rects);

        // An ordinary number of layers is drawn in full.
        assert_eq!(WorkCanvas::render(&comp200(&layers[..300], "")).rects, 300);
    }

    /// Each track matte takes three frame-sized layers; they come out of
    /// the work budget, and a matted layer that no longer fits is skipped
    /// rather than drawn unmatted.
    #[test]
    fn test_work_budget_bounds_track_mattes() {
        let pair = format!("{},{}", solid200(r#","td":1"#), solid200(r#","tt":1"#));
        let pairs: Vec<&str> = std::iter::repeat_n(pair.as_str(), 5_000).collect();
        let canvas = WorkCanvas::render(&comp200(&pairs, ""));
        assert!(canvas.work() <= MAX_WORK_PER_FRAME, "{}", canvas.work());
        assert!(canvas.layers >= 300, "{} layers", canvas.layers);
        assert_eq!(canvas.layers % 3, 0, "mattes take all three layers or none");
        // Source and consumer are drawn once per composited matte, and no
        // consumer is drawn without its matte.
        assert_eq!(canvas.rects, canvas.layers / 3 * 2);

        let canvas = WorkCanvas::render(&comp200(&pairs[..20], ""));
        assert_eq!((canvas.layers, canvas.rects), (60, 40));
    }

    /// Precomp instances are capped, but each can hold any number of
    /// layers: every rendered layer is charged, whatever its type.
    #[test]
    fn test_work_budget_bounds_precomp_instances_times_layers() {
        let null = r#"{"ty":3,"ip":0,"op":60}"#;
        let nulls: Vec<&str> = std::iter::repeat_n(null, 1_000).collect();
        let asset = precomp_asset("many", &nulls, "");
        let instance = precomp_layer("many", "");
        // The marker is first in the list, so it is rendered last.
        let marker = solid200("");
        let render = |instances: usize| {
            let mut layers: Vec<&str> = vec![&marker];
            layers.extend(std::iter::repeat_n(instance.as_str(), instances));
            WorkCanvas::render(&comp200(&layers, &asset))
        };
        // 1,000 x 1,000 null layers: the budget runs out and the rest of
        // the frame, marker included, is not rendered.
        assert_eq!(render(1_000).rects, 0);
        // 50 x 1,000 is affordable and leaves the marker in place.
        assert_eq!(render(50).rects, 1);
    }

    /// Stroking costs several times what filling does per verb, and the
    /// verb budget alone let a frame of stroked stars run for most of a
    /// minute.
    #[test]
    fn test_work_budget_bounds_stroked_verbs() {
        let star = r#"{"ty":"sr","sy":1,"pt":{"a":0,"k":10000},"p":{"a":0,"k":[100,100]},
            "or":{"a":0,"k":80},"ir":{"a":0,"k":40},"r":{"a":0,"k":0}},
            {"ty":"st","c":{"a":0,"k":[1,0,0,1]},"w":{"a":0,"k":3}}"#;
        let stars: Vec<&str> = std::iter::repeat_n(star, 60).collect();
        let canvas = WorkCanvas::render(&comp200(&[&shape_layer_with("", "", &stars)], ""));
        assert!(canvas.stroke_verbs > 0);
        assert!(
            canvas.stroke_verbs * STROKE_VERB_WORK <= MAX_WORK_PER_FRAME,
            "{} stroked verbs",
            canvas.stroke_verbs
        );
    }

    // ---- Geometry budget ------------------------------------------------

    /// The shape items of a one-layer animation, for `resolve_shapes`.
    fn parse_shapes(items: &[&str]) -> Vec<Shape> {
        let anim = Animation::from_json(&shapes_animation(items)).unwrap();
        match &anim.layers()[0].content {
            LayerContent::Shape(content) => content.shapes.clone(),
            _ => unreachable!("a shape layer"),
        }
    }

    /// Resolve `shapes` with `work` units left in the frame; returns the
    /// draws, the work spent and whether geometry was exhausted.
    fn resolve_with(shapes: &[Shape], work: u64) -> (Vec<ShapeDraw>, u64, bool) {
        let mut canvas = RecordingCanvas::default();
        let mut ctx = RenderContext::new(&mut canvas);
        ctx.work_budget = work;
        let (draws, _) = ctx.resolve_shapes(shapes, 0.0);
        (draws, work - ctx.work_budget, ctx.geometry_exhausted)
    }

    /// An open path through `n` vertices.
    fn polyline(n: usize) -> String {
        let v: Vec<String> = (0..n).map(|i| format!("[{},{}]", i % 97, i % 89)).collect();
        format!(
            r#"{{"ty":"sh","ks":{{"a":0,"k":{{"v":[{}],"i":[],"o":[],"c":false}}}}}}"#,
            v.join(",")
        )
    }

    /// A star of `points` points (`2 * points` vertices).
    fn star(points: u32) -> String {
        format!(
            r#"{{"ty":"sr","sy":1,"pt":{{"a":0,"k":{points}}},"p":{{"a":0,"k":[100,100]}},
                "or":{{"a":0,"k":80}},"ir":{{"a":0,"k":40}},"r":{{"a":0,"k":0}}}}"#
        )
    }

    /// Dashing is charged by the dashes it generates, before it generates
    /// them; a frame that cannot afford them does not dash.
    #[test]
    fn test_dashing_is_charged_before_it_is_done() {
        // A 1,000-unit line split into 500,000 dash intervals (250,000
        // dashes).
        let line = polyline(0).replace("\"v\":[]", "\"v\":[[0,0],[1000,0]]");
        let stroke = dashed_stroke("0.002", "0.002");
        let shapes = parse_shapes(&[&line, &stroke]);

        let (draws, spent, exhausted) = resolve_with(&shapes, MAX_WORK_PER_FRAME);
        assert_eq!(draws.len(), 1);
        assert!(draws[0].path.contour_count() > 200_000);
        assert!(!exhausted);
        assert!(
            spent >= 500_000 * DASH_UNITS / GEOMETRY_UNITS_PER_WORK,
            "spent {spent}"
        );

        // Room for the line, not for its dashes: nothing is dashed (or
        // drawn undashed), the frame resolves no more geometry, and the
        // refused charge costs nothing.
        let (draws, spent, exhausted) = resolve_with(&shapes, 1_000);
        assert!(draws.is_empty());
        assert!(exhausted);
        assert!(spent < 10, "spent {spent}");
    }

    /// Every trim a paint's geometry passes through is charged by the
    /// verbs it measures, for every paint, before it runs.
    #[test]
    fn test_trims_are_charged_per_paint_before_they_run() {
        let star = star(1000);
        let trim = r#"{"ty":"tm","s":{"a":0,"k":1},"e":{"a":0,"k":99},"o":{"a":0,"k":0}}"#;
        let items = [star.as_str(), RED, RED, RED, trim, trim, trim, trim];
        let shapes = parse_shapes(&items);

        let (draws, spent, exhausted) = resolve_with(&shapes, MAX_WORK_PER_FRAME);
        assert_eq!(draws.len(), 3);
        assert!(!exhausted);
        // 3 paints x 4 trims over 2,000 vertices (and the trimmed results
        // are not much smaller).
        let trims = 3 * 4 * 2_000 * TRIM_VERB_UNITS / GEOMETRY_UNITS_PER_WORK;
        assert!(spent >= trims, "spent {spent}, trims alone cost {trims}");

        // Enough to build the star and trim it once, not for the rest.
        let (draws, spent, exhausted) = resolve_with(&shapes, trims / 4);
        assert!(draws.is_empty());
        assert!(exhausted);
        assert!(spent < trims / 4, "spent {spent}");
    }

    /// Geometry is charged when it is built, whether or not anything
    /// paints it, and a frame that cannot afford it does not build it.
    #[test]
    fn test_unpainted_geometry_is_charged_when_built() {
        let path = polyline(100_000);
        let shapes = parse_shapes(&[&path]);

        let (draws, spent, exhausted) = resolve_with(&shapes, MAX_WORK_PER_FRAME);
        assert!(draws.is_empty());
        assert!(!exhausted);
        assert!(spent >= 100_000 / GEOMETRY_UNITS_PER_WORK, "spent {spent}");

        let (_, spent, exhausted) = resolve_with(&shapes, 1_000);
        assert!(exhausted);
        assert_eq!(spent, 0, "the refused path costs nothing");
    }

    /// Resolving a gradient's stop table is charged by its size.
    #[test]
    fn test_gradient_stops_are_charged_before_they_are_resolved() {
        let entries: Vec<String> = (0..10_000)
            .map(|i| format!("{},1,0,0", Scalar::from(u16::try_from(i).unwrap()) / 1e4))
            .collect();
        let gradient = format!(
            r#"{{"ty":"gf","t":1,"s":{{"a":0,"k":[0,0]}},"e":{{"a":0,"k":[100,0]}},
                "o":{{"a":0,"k":100}},"g":{{"p":10000,"k":{{"a":0,"k":[{}]}}}}}}"#,
            entries.join(",")
        );
        let rect = rc(50.0, 50.0, 40.0, 40.0, "");
        let shapes = parse_shapes(&[&rect, &gradient]);

        let (draws, spent, _) = resolve_with(&shapes, MAX_WORK_PER_FRAME);
        assert_eq!(draws.len(), 1);
        assert!(draws[0].paint.shader().is_some());
        assert!(
            spent >= 40_000 * STOP_UNITS / GEOMETRY_UNITS_PER_WORK,
            "spent {spent}"
        );

        let (draws, _, exhausted) = resolve_with(&shapes, 1_000);
        assert!(draws.is_empty());
        assert!(exhausted);
    }

    /// Once a piece of geometry work has been refused, the frame resolves
    /// no more geometry, however cheap: later shape layers are not
    /// resolved and masked layers are not drawn, while draws that need no
    /// geometry still use what is left.
    #[test]
    fn test_refused_geometry_stops_resolution_for_the_rest_of_the_frame() {
        let big = parse_shapes(&[&polyline(100_000), RED]);
        let small = parse_shapes(&[&rc(10.0, 10.0, 5.0, 5.0, ""), RED]);
        let masked = animation(
            &[&masked_red_layer(&[&square_mask(
                "a", "", 20.0, 80.0, 100.0,
            )])],
            "",
        );
        let masked = Animation::from_json(&masked).unwrap();
        let solid = Animation::from_json(&animation(&[&solid200("")], "")).unwrap();

        let mut canvas = RecordingCanvas::default();
        let mut ctx = RenderContext::new(&mut canvas);
        // Room for 64,000 geometry units.
        ctx.work_budget = 1_000;
        // Affordable on its own, and resolved.
        assert_eq!(ctx.resolve_shapes(&small, 0.0).0.len(), 1);
        // Not affordable: refused, and the frame is exhausted.
        assert!(ctx.resolve_shapes(&big, 0.0).0.is_empty());
        assert!(ctx.geometry_exhausted);
        let left = ctx.work_budget;
        assert!(left > 900, "the refused work was not spent ({left} left)");
        // The small shapes would still fit, but are no longer resolved.
        assert!(ctx.resolve_shapes(&small, 0.0).0.is_empty());
        assert_eq!(ctx.work_budget, left);
        // A masked layer is skipped rather than drawn unmasked.
        let assets = HashMap::new();
        let layers = masked.layers();
        ctx.render_layer_content(&layers[0], 0.0, &assets, layers, true);
        // A solid needs no geometry and is still drawn.
        let layers = solid.layers();
        ctx.render_layer_content(&layers[0], 0.0, &assets, layers, true);
        drop(ctx);
        assert!(canvas.draws.is_empty() && canvas.clip_paths.is_empty());
        assert_eq!(canvas.rects.len(), 1);

        // The budget is per frame: the next frame resolves geometry again.
        let anim =
            Animation::from_json(&shapes_animation(&[&rc(10.0, 10.0, 5.0, 5.0, ""), RED])).unwrap();
        let mut canvas = RecordingCanvas::default();
        let mut ctx = RenderContext::new(&mut canvas);
        ctx.geometry_exhausted = true;
        anim.render_frame(&mut ctx, 0.0);
        drop(ctx);
        assert_eq!(canvas.draws.len(), 1);
    }

    /// Building and combining a layer's masks is charged before it is
    /// done; masks the frame cannot afford leave the layer undrawn.
    #[test]
    fn test_masks_are_charged_before_they_are_resolved() {
        let masks = [
            square_mask("a", "", 20.0, 80.0, 100.0),
            square_mask("s", "", 40.0, 60.0, 100.0),
        ];
        let masks: Vec<&str> = masks.iter().map(String::as_str).collect();
        let anim = Animation::from_json(&animation(&[&masked_red_layer(&masks)], "")).unwrap();
        let layers = anim.layers();
        let assets = HashMap::new();
        let needed = mask_units(&layers[0].masks, 0.0).div_ceil(GEOMETRY_UNITS_PER_WORK);
        assert!(needed > 0);

        let mut canvas = RecordingCanvas::default();
        let mut ctx = RenderContext::new(&mut canvas);
        ctx.render_layer_content(&layers[0], 0.0, &assets, layers, true);
        assert!(MAX_WORK_PER_FRAME - ctx.work_budget >= needed + LAYER_WORK);
        drop(ctx);
        assert_eq!(canvas.clip_paths.len(), 2);

        let mut canvas = RecordingCanvas::default();
        let mut ctx = RenderContext::new(&mut canvas);
        ctx.work_budget = LAYER_WORK + needed - 1;
        ctx.render_layer_content(&layers[0], 0.0, &assets, layers, true);
        assert!(ctx.geometry_exhausted);
        drop(ctx);
        assert!(canvas.clip_paths.is_empty() && canvas.rects.is_empty());
        assert!(canvas.draws.is_empty());
    }

    /// A mask at 0% opacity contributes zero coverage; it is not skipped.
    #[test]
    fn test_mask_at_zero_opacity_contributes_no_coverage() {
        // The only mask is an Add at 0%: nothing of the layer shows.
        let layer = masked_red_layer(&[&square_mask("a", "", 60.0, 140.0, 0.0)]);
        let buffer = render200(&[&layer], "");
        assert_rgba(&buffer, 100, 100, CLEAR_PX, "inside an Add at 0%");
        assert_rgba(&buffer, 30, 100, CLEAR_PX, "outside an Add at 0%");

        // An opaque Add, then an Add at 0%: only the first one counts.
        let layer = masked_red_layer(&[
            &square_mask("a", "", 20.0, 100.0, 100.0),
            &square_mask("a", "", 60.0, 140.0, 0.0),
        ]);
        let buffer = render200(&[&layer], "");
        assert_rgba(&buffer, 40, 40, RED_PX, "first mask");
        assert_rgba(&buffer, 120, 120, CLEAR_PX, "the 0% mask adds nothing");

        // Subtract at 0% is a no-op, after another mask or on its own.
        let layer = masked_red_layer(&[
            &square_mask("a", "", 20.0, 180.0, 100.0),
            &square_mask("s", "", 60.0, 140.0, 0.0),
        ]);
        let buffer = render200(&[&layer], "");
        assert_rgba(&buffer, 100, 100, RED_PX, "nothing subtracted");
        assert_rgba(&buffer, 14, 100, CLEAR_PX, "outside the first mask");
        let layer = masked_red_layer(&[&square_mask("s", "", 60.0, 140.0, 0.0)]);
        let buffer = render200(&[&layer], "");
        assert_rgba(&buffer, 100, 100, RED_PX, "a lone Subtract at 0%: inside");
        assert_rgba(&buffer, 30, 100, RED_PX, "a lone Subtract at 0%: outside");

        // Intersect at 0% leaves nothing.
        let layer = masked_red_layer(&[
            &square_mask("a", "", 20.0, 180.0, 100.0),
            &square_mask("i", "", 60.0, 140.0, 0.0),
        ]);
        let buffer = render200(&[&layer], "");
        assert_rgba(&buffer, 100, 100, CLEAR_PX, "intersection with nothing");
        assert_rgba(&buffer, 40, 100, CLEAR_PX, "intersection with nothing");

        // With a partially opaque mask alongside (the coverage path), the
        // 0% masks behave the same.
        let layer = masked_red_layer(&[
            &square_mask("a", "", 20.0, 180.0, 50.0),
            &square_mask("s", "", 60.0, 140.0, 0.0),
            &square_mask("a", "", 0.0, 200.0, 0.0),
        ]);
        let buffer = render200(&[&layer], "");
        assert_rgba(&buffer, 100, 100, HALF_RED_PX, "0% masks change nothing");
        assert_rgba(&buffer, 10, 100, CLEAR_PX, "0% Add adds nothing");

        // Zero-opacity masks need no offscreen layers.
        let layer = masked_red_layer(&[&square_mask("a", "", 60.0, 140.0, 0.0)]);
        assert_eq!(WorkCanvas::render(&comp200(&[&layer], "")).layers, 0);
    }

    /// A mask opacity animated down to 0% ends at zero coverage (Add) or
    /// at no effect (Subtract), continuously.
    #[test]
    fn test_animated_mask_opacity_reaches_zero() {
        let animated = |mode: &str| {
            format!(
                r#"{{"mode":"{mode}","pt":{{"a":0,"k":{{"v":[[60,60],[140,60],[140,140],[60,140]],
                    "i":[[0,0],[0,0],[0,0],[0,0]],"o":[[0,0],[0,0],[0,0],[0,0]],"c":true}}}},
                    "o":{{"a":1,"k":[{{"t":0,"s":[100]}},{{"t":40,"s":[0]}}]}}}}"#
            )
        };
        let alpha = |mode: &str, frame: Scalar, x: usize| {
            let json = comp200(&[&masked_red_layer(&[&animated(mode)])], "");
            rgba(&rasterize(&json, frame, 200, 200), x, 100)[3]
        };

        // Add: full, about a quarter, then nothing, and still nothing after.
        assert_eq!(alpha("a", 0.0, 100), 255);
        assert!((50..=80).contains(&alpha("a", 30.0, 100)));
        assert_eq!(alpha("a", 40.0, 100), 0);
        assert_eq!(alpha("a", 50.0, 100), 0);
        assert_eq!(alpha("a", 40.0, 30), 0);

        // Subtract: the hole fills in until the layer is whole.
        assert_eq!(alpha("s", 0.0, 100), 0);
        assert_eq!(alpha("s", 0.0, 30), 255);
        assert!((175..=205).contains(&alpha("s", 30.0, 100)));
        assert_eq!(alpha("s", 30.0, 30), 255);
        assert_eq!(alpha("s", 40.0, 100), 255);
        assert_eq!(alpha("s", 40.0, 30), 255);
    }

    /// A closed star mask around (100, 100) with `points` tips (twice as
    /// many vertices), turned by `turn` radians.
    fn star_mask(points: usize, turn: f64) -> String {
        let vertices: Vec<String> = (0..points * 2)
            .map(|i| {
                #[allow(clippy::cast_precision_loss, reason = "small test counts")]
                let angle = turn + std::f64::consts::PI * i as f64 / points as f64;
                let radius: f64 = if i % 2 == 0 { 95.0 } else { 15.0 };
                format!(
                    "[{:.3},{:.3}]",
                    radius.mul_add(angle.cos(), 100.0),
                    radius.mul_add(angle.sin(), 100.0)
                )
            })
            .collect();
        let zeros = vec!["[0,0]"; points * 2].join(",");
        format!(
            r#"{{"mode":"a","pt":{{"a":0,"k":{{"v":[{}],"i":[{zeros}],"o":[{zeros}],"c":true}}}},
                "o":{{"a":0,"k":100}}}}"#,
            vertices.join(",")
        )
    }

    /// Large overlapping masks are drawn as coverage, one draw each, and
    /// charged by what each draw costs: the charge grows linearly with the
    /// number of masks, whatever their outlines cross. A frame that cannot
    /// afford them leaves the layer undrawn.
    #[test]
    fn test_star_masks_are_charged_linearly() {
        let star_layer = |count: usize| {
            let masks: Vec<String> = (0..count)
                .map(|i| {
                    #[allow(clippy::cast_precision_loss, reason = "small test counts")]
                    let turn = 0.37 * i as f64;
                    star_mask(1000, turn)
                })
                .collect();
            let masks: Vec<&str> = masks.iter().map(String::as_str).collect();
            Animation::from_json(&comp200(&[&masked_red_layer(&masks)], "")).unwrap()
        };
        let spend = |anim: &Animation, budget: u64| {
            let mut canvas = WorkCanvas::default();
            let mut ctx = RenderContext::new(&mut canvas);
            ctx.work_budget = budget;
            let layers = anim.layers();
            ctx.render_layer_content(&layers[0], 0.0, &HashMap::new(), layers, true);
            let spent = budget - ctx.work_budget;
            drop(ctx);
            (spent, canvas)
        };

        let (two, _) = spend(&star_layer(2), MAX_WORK_PER_FRAME);
        let (four, _) = spend(&star_layer(4), MAX_WORK_PER_FRAME);
        let eight_stars = star_layer(8);
        let (eight, canvas) = spend(&eight_stars, MAX_WORK_PER_FRAME);
        // One coverage layer per mask, plus the coverage, content and
        // isolating layers; every star is drawn once, in full.
        assert_eq!(canvas.layers, 8 + 3);
        assert!(canvas.fill_verbs >= 8 * 2000, "{}", canvas.fill_verbs);
        // Each further star costs the same.
        let per_star = (four - two) / 2;
        assert!(per_star > 0);
        let extra = eight - four;
        assert!(
            extra.abs_diff(4 * per_star) <= per_star / 2,
            "four more stars cost {extra}, one costs {per_star}"
        );
        assert!(eight < MAX_WORK_PER_FRAME / 4, "{eight}");

        // Not enough left for the coverage layers: the layer is drawn
        // through the clip chain's approximation, with no offscreen layer.
        let (fallback, canvas) = spend(&eight_stars, eight / 2);
        assert_eq!((canvas.layers, canvas.fill_verbs, canvas.rects), (0, 5, 0));
        assert!(fallback < eight / 2, "{fallback}");

        // Not enough for even that: nothing is drawn, and the budget is
        // not spent on a layer that does not show.
        let (refused, canvas) = spend(&eight_stars, fallback / 2);
        assert_eq!((canvas.layers, canvas.fill_verbs, canvas.rects), (0, 0, 0));
        assert!(refused < fallback / 2, "{refused}");
    }

    /// Each mask mode composited from two overlapping squares, checked
    /// against coverage worked out by hand: mask A (20..100) at opacity a,
    /// then mask B (60..140) at opacity b with the mode under test, over an
    /// opaque red layer.
    #[test]
    fn test_mask_modes_match_hand_computed_coverage() {
        // Points in A only, in both, in B only and in neither.
        let probes = [(40, 40), (80, 80), (120, 120), (170, 170)];
        // (mode of B, B flags, a, b, coverage at each probe)
        let cases: &[(&str, &str, Scalar, Scalar, [Scalar; 4])] = &[
            // Opaque: union, difference, intersection, exclusive or.
            ("a", "", 100.0, 100.0, [1.0, 1.0, 1.0, 0.0]),
            ("s", "", 100.0, 100.0, [1.0, 0.0, 0.0, 0.0]),
            ("i", "", 100.0, 100.0, [0.0, 1.0, 0.0, 0.0]),
            ("f", "", 100.0, 100.0, [1.0, 0.0, 1.0, 0.0]),
            // Opaque, B inverted (everything but B).
            ("a", r#""inv":true,"#, 100.0, 100.0, [1.0, 1.0, 0.0, 1.0]),
            ("s", r#""inv":true,"#, 100.0, 100.0, [0.0, 1.0, 0.0, 0.0]),
            ("i", r#""inv":true,"#, 100.0, 100.0, [1.0, 0.0, 0.0, 0.0]),
            ("f", r#""inv":true,"#, 100.0, 100.0, [0.0, 1.0, 0.0, 1.0]),
            // a = 0.8, b = 0.6. Add: a + b(1 - a) = 0.92 in both.
            ("a", "", 80.0, 60.0, [0.8, 0.92, 0.6, 0.0]),
            // Subtract: a(1 - b) = 0.32.
            ("s", "", 80.0, 60.0, [0.8, 0.32, 0.0, 0.0]),
            // Intersect: ab = 0.48, and nothing outside B.
            ("i", "", 80.0, 60.0, [0.0, 0.48, 0.0, 0.0]),
            // Difference: a(1 - b) + b(1 - a) = 0.44.
            ("f", "", 80.0, 60.0, [0.8, 0.44, 0.6, 0.0]),
        ];
        for (mode, flags, a, b, want) in cases {
            let layer = masked_red_layer(&[
                &square_mask("a", "", 20.0, 100.0, *a),
                &square_mask(mode, flags, 60.0, 140.0, *b),
            ]);
            let buffer = render200(&[&layer], "");
            for ((x, y), coverage) in probes.iter().zip(want) {
                #[allow(
                    clippy::cast_possible_truncation,
                    clippy::cast_sign_loss,
                    reason = "coverage is within 0..=1"
                )]
                let alpha = (coverage * 255.0).round() as u8;
                let got = rgba(&buffer, *x, *y);
                assert!(
                    got[3].abs_diff(alpha) <= 2 && got[0].abs_diff(alpha) <= 2,
                    "mode {mode} {flags} a={a} b={b} at ({x}, {y}): {got:?}, expected alpha {alpha}"
                );
            }
        }

        // A lone Subtract removes its outline from everything.
        for (opacity, inside) in [(100.0, 0.0), (80.0, 0.2)] {
            let layer = masked_red_layer(&[&square_mask("s", "", 20.0, 100.0, opacity)]);
            let buffer = render200(&[&layer], "");
            #[allow(
                clippy::cast_possible_truncation,
                clippy::cast_sign_loss,
                reason = "coverage is within 0..=1"
            )]
            let alpha = (inside * 255.0_f32).round() as u8;
            assert!(rgba(&buffer, 40, 40)[3].abs_diff(alpha) <= 2, "{opacity}");
            assert_eq!(rgba(&buffer, 170, 170)[3], 255, "{opacity}");
        }
    }
}
