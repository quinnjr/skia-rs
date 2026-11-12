//! Path effects (dash, corner, discrete, etc.).
//!
//! Path effects modify how a path is stroked or filled. They can be applied
//! to create dashed lines, rounded corners, jittery edges, and more.

use crate::{
    FillType, Path, PathBuilder, PathElement,
    flatten::{eval_conic, flatten_conic_adaptive, flatten_cubic_adaptive, flatten_quad_adaptive},
};
use skia_rs_core::cast::{ceil_to_i32, scalar_from_i32};
use skia_rs_core::{Point, Scalar};
use std::sync::Arc;

/// A path effect that modifies how a path is stroked or filled.
///
/// Corresponds to Skia's `SkPathEffect`.
pub trait PathEffect: Send + Sync + std::fmt::Debug {
    /// Apply the effect to a path.
    fn apply(&self, path: &Path) -> Option<Path>;

    /// Get the kind of path effect for debugging.
    fn effect_kind(&self) -> PathEffectKind;
}

/// Kind of path effect (for debugging/inspection).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PathEffectKind {
    /// Dash effect.
    Dash,
    /// Corner rounding effect.
    Corner,
    /// Discrete/jitter effect.
    Discrete,
    /// 1D path effect (stamps a path along another).
    Path1D,
    /// 2D path effect (tiles a path in 2D).
    Path2D,
    /// Line 2D effect.
    Line2D,
    /// Trim effect.
    Trim,
    /// Composed effect (one after another).
    Compose,
    /// Sum effect (both applied, results combined).
    Sum,
}

/// A boxed path effect.
pub type PathEffectRef = Arc<dyn PathEffect>;

// =============================================================================
// Dash Effect
// =============================================================================

/// Convert a path with curves to a path containing only lines,
/// using adaptive tolerance for curve flattening. Used by `DashEffect`
/// so dash intervals can transition mid-curve.
fn flatten_path_to_lines(path: &Path, tolerance: Scalar) -> Path {
    let mut builder = PathBuilder::new();
    let mut current = Point::new(0.0, 0.0);
    let mut contour_start = Point::new(0.0, 0.0);
    let mut points: Vec<Point> = Vec::with_capacity(16);

    for elem in path {
        match elem {
            PathElement::Move(p) => {
                builder.move_to(p.x, p.y);
                current = p;
                contour_start = p;
            }
            PathElement::Line(p) => {
                builder.line_to(p.x, p.y);
                current = p;
            }
            PathElement::Quad(c, e) => {
                points.clear();
                flatten_quad_adaptive(&mut points, current, c, e, tolerance);
                for p in &points {
                    builder.line_to(p.x, p.y);
                }
                current = e;
            }
            PathElement::Cubic(c1, c2, e) => {
                points.clear();
                flatten_cubic_adaptive(&mut points, current, c1, c2, e, tolerance);
                for p in &points {
                    builder.line_to(p.x, p.y);
                }
                current = e;
            }
            PathElement::Conic(c, e, w) => {
                points.clear();
                flatten_conic_adaptive(&mut points, current, c, e, w, tolerance);
                for p in &points {
                    builder.line_to(p.x, p.y);
                }
                current = e;
            }
            PathElement::Close => {
                builder.close();
                current = contour_start;
            }
        }
    }

    builder.build()
}

/// Dash effect that creates dashed/dotted lines.
///
/// Corresponds to Skia's `SkDashPathEffect`.
#[derive(Debug, Clone)]
pub struct DashEffect {
    /// Dash intervals (on, off, on, off, ...).
    intervals: Vec<Scalar>,
    /// Phase offset into the dash pattern.
    phase: Scalar,
    /// Sum of all intervals (cached).
    interval_sum: Scalar,
}

impl DashEffect {
    /// Create a new dash effect.
    ///
    /// `intervals` must have an even number of entries (on/off pairs).
    /// If odd, the pattern is duplicated to make it even.
    #[must_use]
    pub fn new(intervals: Vec<Scalar>, phase: Scalar) -> Option<Self> {
        if intervals.is_empty() {
            return None;
        }

        // Ensure even number of intervals
        let intervals = if intervals.len().is_multiple_of(2) {
            intervals
        } else {
            let mut doubled = intervals.clone();
            doubled.extend(intervals.iter().copied());
            doubled
        };

        // Validate intervals are non-negative and finite. NaN fails every
        // ordered comparison, so it must be rejected explicitly (upstream
        // `SkDashPathEffect::Make` requires finite phase and intervals).
        if !phase.is_finite() {
            return None;
        }
        for &interval in &intervals {
            if !interval.is_finite() || interval < 0.0 {
                return None;
            }
        }

        let interval_sum: Scalar = intervals.iter().sum();
        if !interval_sum.is_finite() || interval_sum <= 0.0 {
            return None;
        }

        Some(Self {
            intervals,
            phase,
            interval_sum,
        })
    }

    /// Create a simple dash pattern (dash length, gap length).
    #[must_use]
    pub fn simple(dash: Scalar, gap: Scalar) -> Option<Self> {
        Self::new(vec![dash, gap], 0.0)
    }

    /// Create a dotted pattern.
    #[must_use]
    pub fn dotted(dot_size: Scalar, gap: Scalar) -> Option<Self> {
        Self::new(vec![dot_size, gap], 0.0)
    }

    /// Get the intervals.
    #[must_use]
    pub fn intervals(&self) -> &[Scalar] {
        &self.intervals
    }

    /// Get the phase.
    #[must_use]
    pub const fn phase(&self) -> Scalar {
        self.phase
    }
}

/// Maximum number of dash transitions emitted by one [`DashEffect::apply`]
/// call (upstream `kMaxDashCount`). Beyond it the effect fails rather than
/// allocating without bound.
const MAX_DASH_COUNT: usize = 1_000_000;

/// Running dash-pattern state while walking a contour.
#[derive(Debug, Clone, Copy)]
struct DashState {
    /// Whether the current interval is an "on" (drawn) interval.
    is_on: bool,
    /// Index of the current interval.
    interval_idx: usize,
    /// Distance left in the current interval.
    remaining: Scalar,
    /// Number of interval transitions performed so far (across all contours).
    dash_count: usize,
}

impl DashEffect {
    /// Locate the interval containing `phase` (already reduced to
    /// `[0, interval_sum)`): returns its index and the distance left in it.
    fn initial_interval(&self, phase: Scalar) -> (usize, Scalar) {
        let mut accumulated = 0.0;
        for (idx, &len) in self.intervals.iter().enumerate() {
            if accumulated + len > phase {
                return (idx, len - (phase - accumulated));
            }
            accumulated += len;
        }
        // Only reachable through rounding at the very end of the pattern.
        (0, self.intervals[0])
    }

    /// Dash a single line segment `from -> to`, advancing the dash state
    /// across it. Used for both explicit line segments and the synthesized
    /// closing edge so the dash distance advances continuously (upstream
    /// `SkDashPath::InternalFilter`).
    ///
    /// Returns `false` when the dash count exceeds [`MAX_DASH_COUNT`].
    fn dash_line(
        &self,
        builder: &mut PathBuilder,
        from: Point,
        to: Point,
        state: &mut DashState,
    ) -> bool {
        let segment_length = from.distance(&to);
        // Written so that NaN is skipped along with zero-length segments.
        if !segment_length.is_finite() || segment_length <= 0.0 {
            return true;
        }
        // Track the distance consumed along the segment (not a normalized
        // parameter): a per-dash step of `interval / segment_length` falls
        // below f32 resolution on long segments and never advances.
        let mut consumed: Scalar = 0.0;
        loop {
            let remaining_segment = segment_length - consumed;

            if state.remaining >= remaining_segment {
                if state.is_on {
                    builder.line_to(to.x, to.y);
                }
                state.remaining -= remaining_segment;
                return true;
            }

            consumed += state.remaining.max(0.0);
            let t = consumed / segment_length;
            let mid = Point::new(
                (to.x - from.x).mul_add(t, from.x),
                (to.y - from.y).mul_add(t, from.y),
            );
            if state.is_on {
                builder.line_to(mid.x, mid.y);
            }

            state.dash_count += 1;
            if state.dash_count > MAX_DASH_COUNT {
                return false;
            }

            state.interval_idx = (state.interval_idx + 1) % self.intervals.len();
            state.is_on = state.interval_idx.is_multiple_of(2);
            state.remaining = self.intervals[state.interval_idx];
            if state.is_on {
                builder.move_to(mid.x, mid.y);
            }
        }
    }
}

impl PathEffect for DashEffect {
    fn apply(&self, path: &Path) -> Option<Path> {
        if path.is_empty() {
            return None;
        }
        // A non-finite path has no measurable length to dash.
        if !path.points().iter().all(Point::is_finite) {
            return None;
        }

        // Pre-flatten curves to lines so dash logic can transition mid-curve.
        let flattened = flatten_path_to_lines(path, 0.5);

        let mut builder = PathBuilder::new();
        let mut current_pos = Point::zero();
        let mut contour_start = Point::zero();

        // Reduce the phase into [0, interval_sum).
        let mut phase = self.phase % self.interval_sum;
        if phase < 0.0 {
            phase += self.interval_sum;
        }
        if !(0.0..self.interval_sum).contains(&phase) {
            phase = 0.0;
        }

        let (start_idx, start_remaining) = self.initial_interval(phase);
        let mut state = DashState {
            is_on: start_idx % 2 == 0,
            interval_idx: start_idx,
            remaining: start_remaining,
            dash_count: 0,
        };

        for element in &flattened {
            match element {
                PathElement::Move(p) => {
                    current_pos = p;
                    contour_start = p;
                    // Every contour restarts the dash pattern at the phase.
                    state.interval_idx = start_idx;
                    state.is_on = start_idx % 2 == 0;
                    state.remaining = start_remaining;
                    if state.is_on {
                        builder.move_to(p.x, p.y);
                    }
                }
                PathElement::Line(end) => {
                    if !self.dash_line(&mut builder, current_pos, end, &mut state) {
                        return None;
                    }
                    current_pos = end;
                }
                PathElement::Close => {
                    // Dash the closing edge continuously (advancing the dash
                    // distance across it), not solid/dropped.
                    if current_pos != contour_start
                        && !self.dash_line(&mut builder, current_pos, contour_start, &mut state)
                    {
                        return None;
                    }
                    current_pos = contour_start;
                }
                // `flatten_path_to_lines` leaves no curves behind.
                PathElement::Quad(_, end)
                | PathElement::Conic(_, end, _)
                | PathElement::Cubic(_, _, end) => {
                    current_pos = end;
                }
            }
        }

        Some(builder.build())
    }

    fn effect_kind(&self) -> PathEffectKind {
        PathEffectKind::Dash
    }
}

// =============================================================================
// Corner Effect
// =============================================================================

/// Corner path effect that rounds corners.
///
/// Corresponds to Skia's `SkCornerPathEffect`.
#[derive(Debug, Clone, Copy)]
pub struct CornerEffect {
    /// Radius for corner rounding.
    radius: Scalar,
}

impl CornerEffect {
    /// Create a new corner effect.
    #[must_use]
    pub fn new(radius: Scalar) -> Option<Self> {
        // NaN fails `radius <= 0.0`, so finiteness is checked explicitly
        // (upstream requires a finite, positive radius).
        if !radius.is_finite() || radius <= 0.0 {
            return None;
        }
        Some(Self { radius })
    }

    /// Get the radius.
    #[must_use]
    pub const fn radius(&self) -> Scalar {
        self.radius
    }
}

/// Which verb kind was last processed (for the corner-effect state machine).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CornerVerb {
    None,
    Move,
    Line,
    Curve,
    Close,
}

/// Compute the corner step vector for the segment `a -> b`.
///
/// Returns `true` if a straight middle segment should be drawn (i.e. the
/// segment is longer than `2 * radius`), matching `ComputeStep`.
fn corner_compute_step(a: Point, b: Point, radius: Scalar, step: &mut Point) -> bool {
    let dist = a.distance(&b);
    let mut s = Point::new(b.x - a.x, b.y - a.y);
    if dist <= radius * 2.0 {
        s.x *= 0.5;
        s.y *= 0.5;
        *step = s;
        false
    } else {
        let f = radius / dist;
        s.x *= f;
        s.y *= f;
        *step = s;
        true
    }
}

/// Whether the contour starting at `move_idx` is closed (contains a `Close`
/// before the next `Move`).
/// Collect the path's elements, inserting the implicit closing line before
/// each `Close` whose contour does not already end at its start point.
///
/// Upstream's `SkPath::Iter` synthesizes that line; [`crate::PathIter`] does
/// not, and without it the corner between the last edge and the closing edge
/// (and the closing edge itself) would be skipped.
fn corner_elements_with_closing_lines(path: &Path) -> Vec<PathElement> {
    let mut elements = Vec::with_capacity(path.verb_count() + 1);
    let mut current = Point::zero();
    let mut contour_start = Point::zero();
    for elem in path {
        match elem {
            PathElement::Move(p) => {
                current = p;
                contour_start = p;
            }
            PathElement::Line(p)
            | PathElement::Quad(_, p)
            | PathElement::Conic(_, p, _)
            | PathElement::Cubic(_, _, p) => {
                current = p;
            }
            PathElement::Close => {
                if current != contour_start {
                    elements.push(PathElement::Line(contour_start));
                }
                current = contour_start;
            }
        }
        elements.push(elem);
    }
    elements
}

fn corner_contour_is_closed(elements: &[PathElement], move_idx: usize) -> bool {
    for e in &elements[move_idx + 1..] {
        match e {
            PathElement::Move(_) => return false,
            PathElement::Close => return true,
            _ => {}
        }
    }
    false
}

impl PathEffect for CornerEffect {
    #[allow(
        clippy::too_many_lines,
        reason = "faithful port of SkCornerPathEffectImpl::onFilterPath's per-verb corner-rounding state machine"
    )]
    fn apply(&self, path: &Path) -> Option<Path> {
        if path.is_empty() || self.radius <= 0.0 {
            return None;
        }

        // Faithful port of SkCornerPathEffectImpl::onFilterPath: rounds every
        // corner including the joint between the last and first segments of a
        // closed contour, and starts a closed contour's output at the first
        // segment's rounded start (moveTo + step).
        let radius = self.radius;
        let mut dst = PathBuilder::new();
        let elements = corner_elements_with_closing_lines(path);

        let mut prev_verb = CornerVerb::None;
        let mut move_to = Point::zero();
        let mut last_corner = Point::zero();
        let mut first_step = Point::zero();
        let mut step = Point::zero();
        let mut prev_is_valid = true;
        let mut current = Point::zero();

        for (i, elem) in elements.iter().enumerate() {
            let cur_verb;
            match *elem {
                PathElement::Move(p) => {
                    // Close out the previous (open) contour.
                    if prev_verb == CornerVerb::Line {
                        dst.line_to(last_corner.x, last_corner.y);
                    }
                    if corner_contour_is_closed(&elements, i) {
                        move_to = p;
                        prev_is_valid = false;
                    } else {
                        dst.move_to(p.x, p.y);
                        prev_is_valid = true;
                    }
                    current = p;
                    cur_verb = CornerVerb::Move;
                }
                PathElement::Line(end) => {
                    let a = current;
                    let b = end;
                    let draw_segment = corner_compute_step(a, b, radius, &mut step);
                    if prev_is_valid {
                        dst.quad_to(a.x, a.y, a.x + step.x, a.y + step.y);
                    } else {
                        dst.move_to(move_to.x + step.x, move_to.y + step.y);
                        prev_is_valid = true;
                    }
                    if draw_segment {
                        dst.line_to(b.x - step.x, b.y - step.y);
                    }
                    last_corner = b;
                    current = end;
                    cur_verb = CornerVerb::Line;
                }
                PathElement::Quad(ctrl, end) => {
                    if !prev_is_valid {
                        dst.move_to(current.x, current.y);
                        prev_is_valid = true;
                    }
                    dst.quad_to(ctrl.x, ctrl.y, end.x, end.y);
                    last_corner = end;
                    first_step = Point::zero();
                    current = end;
                    cur_verb = CornerVerb::Curve;
                }
                PathElement::Conic(ctrl, end, w) => {
                    if !prev_is_valid {
                        dst.move_to(current.x, current.y);
                        prev_is_valid = true;
                    }
                    dst.conic_to(ctrl.x, ctrl.y, end.x, end.y, w);
                    last_corner = end;
                    first_step = Point::zero();
                    current = end;
                    cur_verb = CornerVerb::Curve;
                }
                PathElement::Cubic(c1, c2, end) => {
                    if !prev_is_valid {
                        dst.move_to(current.x, current.y);
                        prev_is_valid = true;
                    }
                    dst.cubic_to(c1.x, c1.y, c2.x, c2.y, end.x, end.y);
                    last_corner = end;
                    first_step = Point::zero();
                    current = end;
                    cur_verb = CornerVerb::Curve;
                }
                PathElement::Close => {
                    if first_step.x != 0.0 || first_step.y != 0.0 {
                        dst.quad_to(
                            last_corner.x,
                            last_corner.y,
                            last_corner.x + first_step.x,
                            last_corner.y + first_step.y,
                        );
                    }
                    dst.close();
                    prev_is_valid = false;
                    current = move_to;
                    cur_verb = CornerVerb::Close;
                }
            }

            // Capture the first segment's step so the closing joint can be
            // rounded back toward the contour start.
            if prev_verb == CornerVerb::Move {
                first_step = step;
            }
            prev_verb = cur_verb;
        }

        if prev_is_valid {
            dst.line_to(last_corner.x, last_corner.y);
        }

        Some(dst.build())
    }

    fn effect_kind(&self) -> PathEffectKind {
        PathEffectKind::Corner
    }
}

// =============================================================================
// Discrete Effect
// =============================================================================

/// Smallest accepted `seg_length` (Skia's `SK_ScalarNearlyZero`, 1/4096).
const DISCRETE_MIN_SEG_LENGTH: Scalar = 1.0 / 4096.0;

/// Maximum number of pieces a single path segment is cut into (upstream
/// `kMaxReasonableIterations`).
const DISCRETE_MAX_STEPS: i32 = 100_000;

/// Maximum number of pieces, beyond one per line and four per curve, that
/// the segments of one contour are cut into together (upstream caps each
/// contour at `kMaxReasonableIterations`). Segments past the budget are cut
/// into their minimum number of pieces.
const DISCRETE_MAX_CONTOUR_STEPS: i32 = DISCRETE_MAX_STEPS;

/// Maximum number of pieces, beyond one per line and four per curve, that
/// one [`DiscreteEffect::apply`] call produces over all contours. Beyond it
/// the effect fails rather than allocating without bound.
const DISCRETE_MAX_APPLY_STEPS: i32 = 1_000_000;

/// Step budgets of one [`DiscreteEffect::apply`] call.
struct DiscreteBudget {
    /// Extra pieces the current contour may still use.
    contour: i32,
    /// Extra pieces the whole call may still use.
    apply: i32,
}

impl DiscreteBudget {
    const fn new() -> Self {
        Self {
            contour: DISCRETE_MAX_CONTOUR_STEPS,
            apply: DISCRETE_MAX_APPLY_STEPS,
        }
    }

    /// Start a new contour.
    const fn next_contour(&mut self) {
        self.contour = DISCRETE_MAX_CONTOUR_STEPS;
    }

    /// Charge a segment that asks for `requested` pieces and needs at least
    /// `min`. Returns the number of pieces to cut it into, or `None` when
    /// the call's budget is exhausted.
    fn charge(&mut self, requested: i32, min: i32) -> Option<i32> {
        let extra = (requested - min).clamp(0, self.contour);
        if extra > self.apply {
            return None;
        }
        self.contour -= extra;
        self.apply -= extra;
        Some(min + extra)
    }
}

/// Discrete path effect that adds random displacement (jitter).
///
/// Corresponds to Skia's `SkDiscretePathEffect`.
#[derive(Debug, Clone, Copy)]
pub struct DiscreteEffect {
    /// Segment length for subdividing the path.
    seg_length: Scalar,
    /// Maximum deviation from the original path.
    deviation: Scalar,
    /// Random seed.
    seed: u32,
}

impl DiscreteEffect {
    /// Create a new discrete effect.
    #[must_use]
    pub fn new(seg_length: Scalar, deviation: Scalar, seed: u32) -> Option<Self> {
        // Upstream `SkDiscretePathEffect::Make`: finite parameters and a
        // segment length above the nearly-zero threshold.
        if !seg_length.is_finite() || !deviation.is_finite() {
            return None;
        }
        if seg_length <= DISCRETE_MIN_SEG_LENGTH {
            return None;
        }
        Some(Self {
            seg_length,
            deviation,
            seed,
        })
    }

    /// Get the segment length.
    #[must_use]
    pub const fn seg_length(&self) -> Scalar {
        self.seg_length
    }

    /// Get the deviation.
    #[must_use]
    pub const fn deviation(&self) -> Scalar {
        self.deviation
    }

    /// Number of pieces to cut a span of `length` into: at least `min`, at
    /// most [`DISCRETE_MAX_STEPS`]. A non-finite length yields `min` (it must
    /// not reach `ceil_to_i32`, which saturates NaN to `i32::MAX`).
    fn step_count(&self, length: Scalar, min: i32) -> i32 {
        if !length.is_finite() {
            return min;
        }
        ceil_to_i32(length / self.seg_length).clamp(min, DISCRETE_MAX_STEPS)
    }

    /// Simple pseudo-random number generator.
    fn random(seed: u32) -> Scalar {
        // Simple LCG
        let n = seed.wrapping_mul(1_103_515_245).wrapping_add(12345);
        let masked =
            u16::try_from((n >> 16) & 0x7FFF).expect("masked to 15 bits, always fits in u16");
        (Scalar::from(masked) / 32767.0).mul_add(2.0, -1.0)
    }
}

impl PathEffect for DiscreteEffect {
    fn apply(&self, path: &Path) -> Option<Path> {
        if path.is_empty() {
            return None;
        }

        let mut builder = PathBuilder::new();
        let mut current_pos = Point::zero();
        let mut seed = self.seed;
        let mut budget = DiscreteBudget::new();

        for element in path {
            match element {
                PathElement::Move(p) => {
                    let dx = Self::random(seed) * self.deviation;
                    seed = seed.wrapping_add(1);
                    let dy = Self::random(seed) * self.deviation;
                    seed = seed.wrapping_add(1);
                    builder.move_to(p.x + dx, p.y + dy);
                    current_pos = p;
                    budget.next_contour();
                }
                PathElement::Line(end) => {
                    let length = current_pos.distance(&end);
                    let num_segments = budget.charge(self.step_count(length, 1), 1)?;

                    for i in 1..=num_segments {
                        let t = scalar_from_i32(i) / scalar_from_i32(num_segments);
                        let x = (end.x - current_pos.x).mul_add(t, current_pos.x);
                        let y = (end.y - current_pos.y).mul_add(t, current_pos.y);

                        let dx = Self::random(seed) * self.deviation;
                        seed = seed.wrapping_add(1);
                        let dy = Self::random(seed) * self.deviation;
                        seed = seed.wrapping_add(1);

                        builder.line_to(x + dx, y + dy);
                    }
                    current_pos = end;
                }
                PathElement::Close => {
                    builder.close();
                }
                // For curves, subdivide into lines first
                PathElement::Quad(ctrl, end) => {
                    let steps = budget.charge(
                        self.step_count(quadratic_length(current_pos, ctrl, end), 4),
                        4,
                    )?;

                    for i in 1..=steps {
                        let t = scalar_from_i32(i) / scalar_from_i32(steps);
                        let p = quadratic_point(current_pos, ctrl, end, t);

                        let dx = Self::random(seed) * self.deviation;
                        seed = seed.wrapping_add(1);
                        let dy = Self::random(seed) * self.deviation;
                        seed = seed.wrapping_add(1);

                        builder.line_to(p.x + dx, p.y + dy);
                    }
                    current_pos = end;
                }
                PathElement::Conic(ctrl, end, w) => {
                    let steps = budget.charge(
                        self.step_count(quadratic_length(current_pos, ctrl, end), 4),
                        4,
                    )?;

                    for i in 1..=steps {
                        let t = scalar_from_i32(i) / scalar_from_i32(steps);
                        // The rational form: a conic is not the quadratic
                        // through the same control points unless `w == 1`.
                        let p = eval_conic(current_pos, ctrl, end, w, t);

                        let dx = Self::random(seed) * self.deviation;
                        seed = seed.wrapping_add(1);
                        let dy = Self::random(seed) * self.deviation;
                        seed = seed.wrapping_add(1);

                        builder.line_to(p.x + dx, p.y + dy);
                    }
                    current_pos = end;
                }
                PathElement::Cubic(ctrl1, ctrl2, end) => {
                    let steps = budget.charge(
                        self.step_count(cubic_length(current_pos, ctrl1, ctrl2, end), 4),
                        4,
                    )?;

                    for i in 1..=steps {
                        let t = scalar_from_i32(i) / scalar_from_i32(steps);
                        let p = cubic_point(current_pos, ctrl1, ctrl2, end, t);

                        let dx = Self::random(seed) * self.deviation;
                        seed = seed.wrapping_add(1);
                        let dy = Self::random(seed) * self.deviation;
                        seed = seed.wrapping_add(1);

                        builder.line_to(p.x + dx, p.y + dy);
                    }
                    current_pos = end;
                }
            }
        }

        Some(builder.build())
    }

    fn effect_kind(&self) -> PathEffectKind {
        PathEffectKind::Discrete
    }
}

// =============================================================================
// Trim Effect
// =============================================================================

/// Trim effect that shows only a portion of the path.
///
/// Corresponds to Skia's `SkTrimPathEffect`.
#[derive(Debug, Clone, Copy)]
pub struct TrimEffect {
    /// Start of the visible portion (0.0 - 1.0).
    start: Scalar,
    /// End of the visible portion (0.0 - 1.0).
    end: Scalar,
    /// Trim mode.
    mode: TrimMode,
}

/// Trim mode for path effects.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum TrimMode {
    /// Normal trim (from start to end).
    #[default]
    Normal,
    /// Inverted trim (everything except start to end).
    Inverted,
}

impl TrimEffect {
    /// Create a new trim effect.
    #[must_use]
    pub fn new(start: Scalar, end: Scalar, mode: TrimMode) -> Option<Self> {
        if !(0.0..=1.0).contains(&start) || !(0.0..=1.0).contains(&end) {
            return None;
        }
        Some(Self { start, end, mode })
    }

    /// Get the start position.
    #[must_use]
    pub const fn start(&self) -> Scalar {
        self.start
    }

    /// Get the end position.
    #[must_use]
    pub const fn end(&self) -> Scalar {
        self.end
    }

    /// Get the trim mode.
    #[must_use]
    pub const fn mode(&self) -> TrimMode {
        self.mode
    }
}

impl PathEffect for TrimEffect {
    fn apply(&self, path: &Path) -> Option<Path> {
        let measure = crate::measure::PathMeasure::new(path);
        let total = measure.length();
        if total <= 0.0 {
            return Some(path.clone());
        }

        let start_dist = self.start * total;
        let end_dist = self.end * total;

        match self.mode {
            TrimMode::Normal => {
                if start_dist >= end_dist {
                    return Some(Path::new());
                }
                measure.get_segment(start_dist, end_dist)
            }
            TrimMode::Inverted => {
                if start_dist >= end_dist {
                    return Some(path.clone());
                }
                let mut builder = PathBuilder::new();
                if start_dist > 0.0
                    && let Some(before) = measure.get_segment(0.0, start_dist)
                {
                    for elem in &before {
                        match elem {
                            PathElement::Move(p) => {
                                builder.move_to(p.x, p.y);
                            }
                            PathElement::Line(p) => {
                                builder.line_to(p.x, p.y);
                            }
                            PathElement::Quad(p1, p2) => {
                                builder.quad_to(p1.x, p1.y, p2.x, p2.y);
                            }
                            PathElement::Cubic(p1, p2, p3) => {
                                builder.cubic_to(p1.x, p1.y, p2.x, p2.y, p3.x, p3.y);
                            }
                            PathElement::Conic(p1, p2, w) => {
                                builder.conic_to(p1.x, p1.y, p2.x, p2.y, w);
                            }
                            PathElement::Close => {
                                builder.close();
                            }
                        }
                    }
                }
                if end_dist < total
                    && let Some(after) = measure.get_segment(end_dist, total)
                {
                    for elem in &after {
                        match elem {
                            PathElement::Move(p) => {
                                builder.move_to(p.x, p.y);
                            }
                            PathElement::Line(p) => {
                                builder.line_to(p.x, p.y);
                            }
                            PathElement::Quad(p1, p2) => {
                                builder.quad_to(p1.x, p1.y, p2.x, p2.y);
                            }
                            PathElement::Cubic(p1, p2, p3) => {
                                builder.cubic_to(p1.x, p1.y, p2.x, p2.y, p3.x, p3.y);
                            }
                            PathElement::Conic(p1, p2, w) => {
                                builder.conic_to(p1.x, p1.y, p2.x, p2.y, w);
                            }
                            PathElement::Close => {
                                builder.close();
                            }
                        }
                    }
                }
                Some(builder.build())
            }
        }
    }

    fn effect_kind(&self) -> PathEffectKind {
        PathEffectKind::Trim
    }
}

// =============================================================================
// Compose Effect
// =============================================================================

/// Compose effect that applies one effect, then another.
///
/// Corresponds to Skia's `SkPathEffect::MakeCompose`.
#[derive(Debug)]
pub struct ComposeEffect {
    outer: PathEffectRef,
    inner: PathEffectRef,
}

impl ComposeEffect {
    /// Create a composed effect: outer(inner(path)).
    pub fn new(outer: PathEffectRef, inner: PathEffectRef) -> Self {
        Self { outer, inner }
    }
}

impl PathEffect for ComposeEffect {
    fn apply(&self, path: &Path) -> Option<Path> {
        let intermediate = self.inner.apply(path)?;
        self.outer.apply(&intermediate)
    }

    fn effect_kind(&self) -> PathEffectKind {
        PathEffectKind::Compose
    }
}

// =============================================================================
// Sum Effect
// =============================================================================

/// Sum effect that applies both effects and combines the results.
///
/// Corresponds to Skia's `SkPathEffect::MakeSum`.
#[derive(Debug)]
pub struct SumEffect {
    first: PathEffectRef,
    second: PathEffectRef,
}

impl SumEffect {
    /// Create a sum effect.
    pub fn new(first: PathEffectRef, second: PathEffectRef) -> Self {
        Self { first, second }
    }
}

impl PathEffect for SumEffect {
    fn apply(&self, path: &Path) -> Option<Path> {
        let path1 = self.first.apply(path);
        let path2 = self.second.apply(path);

        match (path1, path2) {
            (Some(p1), Some(p2)) => {
                // Combine the paths
                let mut builder = PathBuilder::new();
                builder.add_path(&p1);
                builder.add_path(&p2);
                Some(builder.build())
            }
            (Some(p), None) | (None, Some(p)) => Some(p),
            (None, None) => None,
        }
    }

    fn effect_kind(&self) -> PathEffectKind {
        PathEffectKind::Sum
    }
}

// =============================================================================
// Helper Functions
// =============================================================================

fn quadratic_point(p0: Point, p1: Point, p2: Point, t: Scalar) -> Point {
    let mt = 1.0 - t;
    Point::new(
        (t * t).mul_add(p2.x, (mt * mt).mul_add(p0.x, 2.0 * mt * t * p1.x)),
        (t * t).mul_add(p2.y, (mt * mt).mul_add(p0.y, 2.0 * mt * t * p1.y)),
    )
}

fn cubic_point(p0: Point, p1: Point, p2: Point, p3: Point, t: Scalar) -> Point {
    let mt = 1.0 - t;
    let mt2 = mt * mt;
    let t2 = t * t;
    Point::new(
        (t2 * t).mul_add(
            p3.x,
            (3.0 * mt * t2).mul_add(p2.x, (mt2 * mt).mul_add(p0.x, 3.0 * mt2 * t * p1.x)),
        ),
        (t2 * t).mul_add(
            p3.y,
            (3.0 * mt * t2).mul_add(p2.y, (mt2 * mt).mul_add(p0.y, 3.0 * mt2 * t * p1.y)),
        ),
    )
}

fn quadratic_length(p0: Point, p1: Point, p2: Point) -> Scalar {
    // Approximate with chord + control polygon
    let chord = p0.distance(&p2);
    let polygon = p0.distance(&p1) + p1.distance(&p2);
    f32::midpoint(chord, polygon)
}

fn cubic_length(p0: Point, p1: Point, p2: Point, p3: Point) -> Scalar {
    // Approximate with chord + control polygon
    let chord = p0.distance(&p3);
    let polygon = p0.distance(&p1) + p1.distance(&p2) + p2.distance(&p3);
    f32::midpoint(chord, polygon)
}

// =============================================================================
// Path1D Effect
// =============================================================================

/// Maximum number of stamps emitted by one [`Path1DEffect::apply`] call
/// (upstream `MAX_REASONABLE_ITERATIONS`).
const PATH_1D_MAX_STAMPS: i32 = 100_000;

/// Maximum number of points (or verbs) one [`Path1DEffect::apply`] call
/// emits over all its stamps. The stamp count alone does not bound the
/// output: a large stamp repeated 100,000 times does not fit in memory.
/// Beyond it the effect fails rather than emitting part of the pattern.
const PATH_1D_MAX_POINTS: usize = 4_000_000;

/// Style for how the stamped path is placed along the input path.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum Path1DStyle {
    /// Translate the path shape.
    #[default]
    Translate,
    /// Rotate the path shape to follow the path direction.
    Rotate,
    /// Morph the path shape to follow the path curvature.
    Morph,
}

/// 1D path effect that stamps a path along another path.
///
/// Corresponds to Skia's `SkPath1DPathEffect`.
#[derive(Debug, Clone)]
pub struct Path1DEffect {
    /// The path to stamp.
    path: Path,
    /// Distance between stamps (advance).
    advance: Scalar,
    /// Initial phase offset.
    phase: Scalar,
    /// How to place the stamped path.
    style: Path1DStyle,
}

impl Path1DEffect {
    /// Create a new 1D path effect.
    ///
    /// - `path`: The path to stamp along the input path.
    /// - `advance`: Distance between each stamp.
    /// - `phase`: Initial offset along the path.
    /// - `style`: How to orient the stamped path.
    pub fn new(path: Path, advance: Scalar, phase: Scalar, style: Path1DStyle) -> Option<Self> {
        // Upstream `SkPath1DPathEffect::Make`: a positive advance and finite
        // advance/phase. NaN fails `advance <= 0.0`, so test finiteness too.
        if !advance.is_finite() || !phase.is_finite() {
            return None;
        }
        if advance <= 0.0 || path.is_empty() {
            return None;
        }
        Some(Self {
            path,
            advance,
            phase,
            style,
        })
    }

    /// Get the stamped path.
    pub const fn path(&self) -> &Path {
        &self.path
    }

    /// Get the advance distance.
    pub const fn advance(&self) -> Scalar {
        self.advance
    }

    /// Get the phase.
    pub const fn phase(&self) -> Scalar {
        self.phase
    }

    /// Get the style.
    pub const fn style(&self) -> Path1DStyle {
        self.style
    }

    /// Distance along the source path of the first stamp, in `[0, advance)`.
    ///
    /// Ported from the `SkPath1DPathEffectImpl` constructor: the phase is
    /// inverted so it acts as an offset along the path (the PostScript
    /// interpretation) and reduced modulo the advance.
    fn initial_offset(&self) -> Scalar {
        let advance = self.advance;
        let mut phase = self.phase;
        if phase < 0.0 {
            phase = -phase;
            if phase > advance {
                phase %= advance;
            }
        } else {
            if phase > advance {
                phase %= advance;
            }
            phase = advance - phase;
        }
        // Catch the case where phase == advance (within rounding).
        if phase >= advance {
            phase = 0.0;
        }
        phase
    }
}

impl PathEffect for Path1DEffect {
    fn apply(&self, src_path: &Path) -> Option<Path> {
        use crate::PathMeasure;

        if src_path.is_empty() {
            return None;
        }

        let mut builder = PathBuilder::new();
        let measure = PathMeasure::new(src_path);
        let length = measure.length();

        // `length <= 0.0` is false for NaN, and an infinite length would stamp
        // forever, so require a finite positive length.
        if !length.is_finite() || length <= 0.0 {
            return None;
        }

        // Each stamp's distance is derived from its index rather than
        // accumulated, so a small advance cannot stall below f32 resolution,
        // and the count is capped (upstream `MAX_REASONABLE_ITERATIONS`).
        let offset = self.initial_offset();
        let stamp_size = self.path.point_count().max(self.path.verb_count());
        let mut emitted = 0usize;
        for index in 0..PATH_1D_MAX_STAMPS {
            let distance = scalar_from_i32(index).mul_add(self.advance, offset);
            if distance >= length {
                break;
            }
            // Get position and tangent at this distance
            let pos = measure.get_point_at(distance);
            let tangent = measure.get_tangent_at(distance);

            if let (Some(pos), Some(tangent)) = (pos, tangent) {
                emitted = emitted.saturating_add(stamp_size);
                if emitted > PATH_1D_MAX_POINTS {
                    return None;
                }
                let transform = match self.style {
                    Path1DStyle::Translate => skia_rs_core::Matrix::translate(pos.x, pos.y),
                    Path1DStyle::Rotate | Path1DStyle::Morph => {
                        let angle = tangent.y.atan2(tangent.x);
                        // First rotate, then translate
                        let rotation = skia_rs_core::Matrix::rotate(angle);
                        let translation = skia_rs_core::Matrix::translate(pos.x, pos.y);
                        translation.concat(&rotation)
                    }
                };

                // Transform and add the stamped path
                let transformed = self.path.transformed(&transform);
                builder.add_path(&transformed);
            }
        }

        Some(builder.build())
    }

    fn effect_kind(&self) -> PathEffectKind {
        PathEffectKind::Path1D
    }
}

// =============================================================================
// Path2D Effect
// =============================================================================

/// Maximum number of tiles emitted by one [`Path2DEffect::apply`] call.
const PATH_2D_MAX_TILES: i64 = 100_000;

/// Maximum number of lines emitted by one [`Line2DEffect::apply`] call.
const LINE_2D_MAX_LINES: usize = 100_000;

/// Maximum number of lattice rows a 2D effect scans for one source path.
const LATTICE_MAX_ROWS: i64 = 100_000;

/// Maximum number of lattice columns a 2D effect scans for one source path.
///
/// Cell indices are converted to `f32` to map them back through the effect's
/// matrix, and `f32` only represents integers exactly up to 2^24.
const LATTICE_MAX_COLUMNS: i64 = 1 << 24;

/// Maximum number of edge/row crossings recorded while scan-converting the
/// source path of a 2D effect (one crossing per edge per lattice row it
/// spans). Checked before any crossing is stored, so the scan's time and
/// memory are bounded by this, not by `edges * rows`.
const LATTICE_MAX_CROSSINGS: i64 = 4_000_000;

/// Curve-flattening tolerance, in lattice units, used when scan-converting
/// the source path of a 2D effect.
const LATTICE_FLATTEN_TOLERANCE: Scalar = 0.05;

/// A horizontal run of lattice cells: `count` cells starting at `(x, y)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct LatticeSpan {
    x: i32,
    y: i32,
    count: i32,
}

/// Index of the first lattice cell (or row) whose centre `index + 0.5` is at
/// or beyond `v`.
///
/// The cells whose centres lie in the half-open range `[a, b)` are therefore
/// `lattice_first_cell(a)..lattice_first_cell(b)`.
fn lattice_first_cell(v: Scalar) -> i32 {
    ceil_to_i32(v - 0.5)
}

/// The edges of a flattened path as `(start, end)` pairs, with every contour
/// closed (filling treats open contours as closed). Horizontal edges cross
/// no row centre line and are left out.
fn lattice_edges(flattened: &Path) -> Vec<(Point, Point)> {
    let mut edges = Vec::new();
    let mut push = |a: Point, b: Point| {
        #[allow(
            clippy::float_cmp,
            reason = "only an exactly horizontal edge spans no rows"
        )]
        if a.y != b.y {
            edges.push((a, b));
        }
    };
    let mut current = Point::zero();
    let mut contour_start = Point::zero();
    for element in flattened {
        match element {
            PathElement::Move(p) => {
                push(current, contour_start);
                current = p;
                contour_start = p;
            }
            PathElement::Line(p) => {
                push(current, p);
                current = p;
            }
            PathElement::Close => {
                push(current, contour_start);
                current = contour_start;
            }
            // `flatten_path_to_lines` leaves no curves behind.
            PathElement::Quad(_, p) | PathElement::Conic(_, p, _) | PathElement::Cubic(_, _, p) => {
                current = p;
            }
        }
    }
    push(current, contour_start);
    edges
}

/// The inclusive range of lattice rows in `top..bottom` whose centre line
/// the y-extent `[lo_y, hi_y)` of an edge crosses (empty when `first > last`).
fn lattice_edge_rows(top: i32, bottom: i32, lo_y: Scalar, hi_y: Scalar) -> (i64, i64) {
    let first = i64::from(lattice_first_cell(lo_y)).max(i64::from(top));
    let last = (i64::from(lattice_first_cell(hi_y)) - 1).min(i64::from(bottom) - 1);
    (first, last)
}

/// Upper bound on the number of crossings `edges` record over the lattice
/// rows `top..bottom` (saturating), computed without storing anything.
fn lattice_crossing_count(edges: &[(Point, Point)], top: i32, bottom: i32) -> i64 {
    let mut total = 0i64;
    for &(a, b) in edges {
        let (first, last) = lattice_edge_rows(top, bottom, a.y.min(b.y), a.y.max(b.y));
        total = total.saturating_add((last - first + 1).max(0));
    }
    total
}

/// Record where the edge `a -> b` crosses the centre line of each lattice
/// row in `top..bottom`, as `(x, winding direction)` in that row's bucket of
/// `crossings` (bucket 0 is row `top`).
fn lattice_add_edge(
    crossings: &mut [Vec<(Scalar, i32)>],
    top: i32,
    bottom: i32,
    a: Point,
    b: Point,
) {
    let (lo, hi, dir) = if a.y < b.y { (a, b, 1) } else { (b, a, -1) };
    // Written so a horizontal (or NaN) edge is skipped.
    if lo.y.partial_cmp(&hi.y) != Some(std::cmp::Ordering::Less) {
        return;
    }
    let slope = (hi.x - lo.x) / (hi.y - lo.y);
    // Rows whose centre `row + 0.5` lies in `[lo.y, hi.y)`.
    let (first, last) = lattice_edge_rows(top, bottom, lo.y, hi.y);
    for row in first..=last {
        let Ok(bucket) = usize::try_from(row - i64::from(top)) else {
            continue;
        };
        let Some(bucket) = crossings.get_mut(bucket) else {
            break;
        };
        let Ok(row) = i32::try_from(row) else {
            break;
        };
        let centre = scalar_from_i32(row) + 0.5;
        // Guard the half-open rule against rounding in `first`/`last`.
        if lo.y <= centre && centre < hi.y {
            bucket.push(((centre - lo.y).mul_add(slope, lo.x), dir));
        }
    }
}

/// Scan-convert `path` (already mapped into lattice space) into the lattice
/// cells whose centres it fills, as row-ordered spans.
///
/// This is the `SkRegion::setPath` step of `Sk2DPathEffect::onFilterPath`: a
/// cell `(x, y)` belongs to the path when its centre `(x + 0.5, y + 0.5)` is
/// inside under the path's fill rule (an inverse fill is complemented within
/// the path's rounded bounds, the effect's clip).
///
/// The work is bounded before anything large is allocated. Returns `None`
/// for non-finite geometry, bounds that do not fit the `i32` cell grid, a
/// path spanning more than [`LATTICE_MAX_ROWS`] rows or
/// [`LATTICE_MAX_COLUMNS`] columns, or one whose edges cross more than
/// [`LATTICE_MAX_CROSSINGS`] row centre lines in total.
fn lattice_spans(path: &Path) -> Option<Vec<LatticeSpan>> {
    if !path.points().iter().all(Point::is_finite) {
        return None;
    }
    let flattened = flatten_path_to_lines(path, LATTICE_FLATTEN_TOLERANCE);
    if !flattened.points().iter().all(Point::is_finite) {
        return None;
    }
    let bounds = flattened.bounds();
    // The same half-open rule as the spans themselves, so a cell or row
    // centred exactly on the path's leading edge is not clipped away.
    let left = lattice_first_cell(bounds.left);
    let right = lattice_first_cell(bounds.right);
    let top = lattice_first_cell(bounds.top);
    let bottom = lattice_first_cell(bounds.bottom);
    // `lattice_first_cell` saturates: an edge at either `i32` limit means the path
    // reaches beyond the representable cell grid, and scanning the clamped
    // bounds would silently truncate (or overflow) its spans.
    if [left, right, top, bottom]
        .iter()
        .any(|&edge| edge == i32::MIN || edge == i32::MAX)
    {
        return None;
    }
    let rows = i64::from(bottom) - i64::from(top);
    let columns = i64::from(right) - i64::from(left);
    if rows <= 0 || columns <= 0 {
        return Some(Vec::new());
    }
    if rows > LATTICE_MAX_ROWS || columns > LATTICE_MAX_COLUMNS {
        return None;
    }

    let edges = lattice_edges(&flattened);
    if lattice_crossing_count(&edges, top, bottom) > LATTICE_MAX_CROSSINGS {
        return None;
    }
    let mut crossings: Vec<Vec<(Scalar, i32)>> = vec![Vec::new(); usize::try_from(rows).ok()?];
    for &(a, b) in &edges {
        lattice_add_edge(&mut crossings, top, bottom, a, b);
    }

    let fill = path.fill_type();
    let even_odd = matches!(fill, FillType::EvenOdd | FillType::InverseEvenOdd);
    let is_inside = |winding: i32| {
        if even_odd {
            winding & 1 != 0
        } else {
            winding != 0
        }
    };

    let mut spans = Vec::new();
    let mut push_span = |y: i32, from: i32, to: i32| {
        if to > from {
            spans.push(LatticeSpan {
                x: from,
                y,
                count: to - from,
            });
        }
    };
    for (row, y) in crossings.iter_mut().zip(top..bottom) {
        row.sort_by(|a, b| a.0.total_cmp(&b.0));
        // `cursor` is the first cell of the row not yet classified.
        let mut cursor = left;
        let mut winding = 0;
        let mut span_start = 0.0;
        for &(x, dir) in row.iter() {
            let was_inside = is_inside(winding);
            winding += dir;
            let now_inside = is_inside(winding);
            if now_inside && !was_inside {
                span_start = x;
            } else if was_inside && !now_inside {
                // Cells whose centre lies in `[span_start, x)`.
                let from = lattice_first_cell(span_start).clamp(cursor, right);
                let to = lattice_first_cell(x).clamp(from, right);
                if fill.is_inverse() {
                    push_span(y, cursor, from);
                } else {
                    push_span(y, from, to);
                }
                cursor = to;
            }
        }
        if fill.is_inverse() {
            push_span(y, cursor, right);
        }
    }
    Some(spans)
}

/// 2D path effect that tiles a path in a 2D pattern.
///
/// The matrix maps a unit lattice into the source path's space. The stamp is
/// placed (translated, not otherwise transformed) at the centre of every
/// lattice cell whose centre lies inside the source path, so the pattern
/// takes the shape of the path rather than of its bounding box.
///
/// Corresponds to Skia's `SkPath2DPathEffect`.
#[derive(Debug, Clone)]
pub struct Path2DEffect {
    /// The transformation matrix for the tile.
    matrix: skia_rs_core::Matrix,
    /// The path to tile.
    path: Path,
}

impl Path2DEffect {
    /// Create a new 2D path effect.
    ///
    /// - `matrix`: The matrix defining the tiling pattern.
    /// - `path`: The path to tile.
    pub fn new(matrix: skia_rs_core::Matrix, path: Path) -> Option<Self> {
        if path.is_empty() {
            return None;
        }
        Some(Self { matrix, path })
    }

    /// Get the matrix.
    pub const fn matrix(&self) -> &skia_rs_core::Matrix {
        &self.matrix
    }

    /// Get the tiled path.
    pub const fn path(&self) -> &Path {
        &self.path
    }
}

impl PathEffect for Path2DEffect {
    fn apply(&self, src_path: &Path) -> Option<Path> {
        if src_path.is_empty() {
            return None;
        }

        let bounds = src_path.bounds();
        if bounds.is_empty() {
            return None;
        }
        let mut builder = PathBuilder::new();

        // Map the source into lattice space and find the cells it covers
        // (`Sk2DPathEffect::onFilterPath`).
        let inverse = self.matrix.invert()?;
        let spans = lattice_spans(&src_path.transformed(&inverse))?;

        // Refuse a lattice that is too dense for the path, instead of
        // silently emitting only the first rows of tiles.
        let tiles: i64 = spans.iter().map(|span| i64::from(span.count)).sum();
        if tiles > PATH_2D_MAX_TILES {
            return None;
        }

        for span in &spans {
            let centre_y = scalar_from_i32(span.y) + 0.5;
            for x in span.x..span.x.saturating_add(span.count) {
                // `SkPath2DPathEffect::next`: translate the stamp to the
                // mapped cell centre.
                let centre = Point::new(scalar_from_i32(x) + 0.5, centre_y);
                let loc = self.matrix.map_point(centre);
                let stamp = self
                    .path
                    .transformed(&skia_rs_core::Matrix::translate(loc.x, loc.y));
                builder.add_path(&stamp);
            }
        }

        Some(builder.build())
    }

    fn effect_kind(&self) -> PathEffectKind {
        PathEffectKind::Path2D
    }
}

// =============================================================================
// Line2D Effect
// =============================================================================

/// 2D line effect that fills a path with parallel lines.
///
/// The matrix maps a unit lattice into the source path's space. Each run of
/// lattice cells whose centres lie inside the source path becomes one line
/// of the given width along the lattice row, from the centre of the run's
/// first cell to the centre of the cell after its last, so the hatching
/// takes the shape of the path rather than of its bounding box.
///
/// Corresponds to Skia's `SkLine2DPathEffect` (which strokes the lines with
/// `width`; this effect returns the stroked lines as a fill path).
#[derive(Debug, Clone, Copy)]
pub struct Line2DEffect {
    /// Line width.
    width: Scalar,
    /// The transformation matrix for the line pattern.
    matrix: skia_rs_core::Matrix,
}

impl Line2DEffect {
    /// Create a new 2D line effect.
    ///
    /// - `width`: The width of the lines.
    /// - `matrix`: The matrix defining the line pattern orientation and spacing.
    #[must_use]
    pub fn new(width: Scalar, matrix: skia_rs_core::Matrix) -> Option<Self> {
        // NaN fails `width <= 0.0`, so finiteness is checked explicitly.
        if !width.is_finite() || width <= 0.0 {
            return None;
        }
        Some(Self { width, matrix })
    }

    /// Get the line width.
    #[must_use]
    pub const fn width(&self) -> Scalar {
        self.width
    }

    /// Get the matrix.
    #[must_use]
    pub const fn matrix(&self) -> &skia_rs_core::Matrix {
        &self.matrix
    }
}

impl PathEffect for Line2DEffect {
    fn apply(&self, src_path: &Path) -> Option<Path> {
        if src_path.is_empty() {
            return None;
        }

        let bounds = src_path.bounds();
        if bounds.is_empty() {
            return None;
        }
        let mut builder = PathBuilder::new();

        // Map the source into lattice space and find the cell runs it covers
        // (`Sk2DPathEffect::onFilterPath`).
        let inverse = self.matrix.invert()?;
        let spans = lattice_spans(&src_path.transformed(&inverse))?;

        // Refuse a pattern that is too dense for the path, instead of
        // silently emitting only the first lines.
        if spans.len() > LINE_2D_MAX_LINES {
            return None;
        }

        for span in &spans {
            // `SkLine2DPathEffect::nextSpan`: from the centre of the first
            // cell to the centre of the cell after the last.
            let y_pos = scalar_from_i32(span.y) + 0.5;
            let p0 = Point::new(scalar_from_i32(span.x) + 0.5, y_pos);
            let p1 = Point::new(
                scalar_from_i32(span.x.saturating_add(span.count)) + 0.5,
                y_pos,
            );

            // Transform back to world space
            let world_p0 = self.matrix.map_point(p0);
            let world_p1 = self.matrix.map_point(p1);

            // Create a rectangle for the line (with width)
            let half_width = self.width / 2.0;
            let dx = world_p1.x - world_p0.x;
            let dy = world_p1.y - world_p0.y;
            let len = dx.hypot(dy);

            if len > 0.0 {
                let nx = -dy / len * half_width;
                let ny = dx / len * half_width;

                builder.move_to(world_p0.x + nx, world_p0.y + ny);
                builder.line_to(world_p1.x + nx, world_p1.y + ny);
                builder.line_to(world_p1.x - nx, world_p1.y - ny);
                builder.line_to(world_p0.x - nx, world_p0.y - ny);
                builder.close();
            }
        }

        Some(builder.build())
    }

    fn effect_kind(&self) -> PathEffectKind {
        PathEffectKind::Line2D
    }
}

// =============================================================================
// Convenience Functions
// =============================================================================

/// Create a dash path effect.
#[must_use]
pub fn make_dash(intervals: Vec<Scalar>, phase: Scalar) -> Option<PathEffectRef> {
    DashEffect::new(intervals, phase).map(|e| Arc::new(e) as PathEffectRef)
}

/// Create a corner path effect.
#[must_use]
pub fn make_corner(radius: Scalar) -> Option<PathEffectRef> {
    CornerEffect::new(radius).map(|e| Arc::new(e) as PathEffectRef)
}

/// Create a discrete path effect.
#[must_use]
pub fn make_discrete(seg_length: Scalar, deviation: Scalar, seed: u32) -> Option<PathEffectRef> {
    DiscreteEffect::new(seg_length, deviation, seed).map(|e| Arc::new(e) as PathEffectRef)
}

/// Create a trim path effect.
#[must_use]
pub fn make_trim(start: Scalar, end: Scalar, mode: TrimMode) -> Option<PathEffectRef> {
    TrimEffect::new(start, end, mode).map(|e| Arc::new(e) as PathEffectRef)
}

/// Compose two path effects.
pub fn make_compose(outer: PathEffectRef, inner: PathEffectRef) -> PathEffectRef {
    Arc::new(ComposeEffect::new(outer, inner))
}

/// Sum two path effects.
pub fn make_sum(first: PathEffectRef, second: PathEffectRef) -> PathEffectRef {
    Arc::new(SumEffect::new(first, second))
}

/// Create a 1D path effect.
pub fn make_path_1d(
    path: Path,
    advance: Scalar,
    phase: Scalar,
    style: Path1DStyle,
) -> Option<PathEffectRef> {
    Path1DEffect::new(path, advance, phase, style).map(|e| Arc::new(e) as PathEffectRef)
}

/// Create a 2D path effect.
pub fn make_path_2d(matrix: skia_rs_core::Matrix, path: Path) -> Option<PathEffectRef> {
    Path2DEffect::new(matrix, path).map(|e| Arc::new(e) as PathEffectRef)
}

/// Create a 2D line effect.
#[must_use]
pub fn make_line_2d(width: Scalar, matrix: skia_rs_core::Matrix) -> Option<PathEffectRef> {
    Line2DEffect::new(width, matrix).map(|e| Arc::new(e) as PathEffectRef)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_dash_effect() {
        let dash = DashEffect::new(vec![10.0, 5.0], 0.0).unwrap();
        assert_eq!(dash.intervals().len(), 2);
        #[allow(
            clippy::float_cmp,
            reason = "exact test assertion, value round-trips a literal"
        )]
        {
            assert_eq!(dash.phase(), 0.0);
        }
    }

    #[test]
    fn test_dash_odd_intervals() {
        let dash = DashEffect::new(vec![10.0, 5.0, 3.0], 0.0).unwrap();
        // Should be doubled to make even
        assert_eq!(dash.intervals().len(), 6);
    }

    #[test]
    fn test_dash_closing_segment_is_dashed_continuously() {
        use crate::PathMeasure;
        // A closed 10x10 square (perimeter 40) dashed [5 on, 5 off] must be
        // dashed continuously across the closing edge, giving 4 on-segments of
        // length 5 each => total drawn length 20.
        let mut b = PathBuilder::new();
        b.move_to(0.0, 0.0);
        b.line_to(10.0, 0.0);
        b.line_to(10.0, 10.0);
        b.line_to(0.0, 10.0);
        b.close();
        let square = b.build();

        let effect = DashEffect::new(vec![5.0, 5.0], 0.0).unwrap();
        let dashed = effect.apply(&square).unwrap();
        let drawn = PathMeasure::new(&dashed).length();
        assert!(
            (drawn - 20.0).abs() < 1.0,
            "closing edge must be dashed continuously: expected ~20 drawn units, got {drawn}"
        );
    }

    #[test]
    fn test_dash_effect_on_curve_produces_dashes_along_curve() {
        // A long quadratic curve with a 10-on/10-off dash.
        // Dash transitions should occur along the curve, not just at endpoints.
        let mut builder = PathBuilder::new();
        builder.move_to(0.0, 0.0);
        builder.quad_to(50.0, 100.0, 100.0, 0.0);
        let path = builder.build();

        let effect = DashEffect::new(vec![10.0, 10.0], 0.0).unwrap();
        let result = effect.apply(&path).unwrap();

        // Each dash starts with a Move. On a curved path with length ~140,
        // we should get multiple dashes (not just one at start and one at end).
        let moves = result
            .iter()
            .filter(|e| matches!(e, PathElement::Move(_)))
            .count();
        assert!(
            moves >= 3,
            "Expected at least 3 dashes on curved path (curve length ~140, dash period 20), got {moves}"
        );
    }

    #[test]
    fn test_corner_effect() {
        let corner = CornerEffect::new(5.0).unwrap();
        #[allow(
            clippy::float_cmp,
            reason = "exact test assertion, value round-trips a literal"
        )]
        {
            assert_eq!(corner.radius(), 5.0);
        }
    }

    #[test]
    fn test_corner_effect_rounds_closed_contour_joint() {
        // A closed square with all four corners (including the closing joint
        // between the last and first segments) must be rounded => 4 quads.
        let mut b = PathBuilder::new();
        b.move_to(0.0, 0.0);
        b.line_to(40.0, 0.0);
        b.line_to(40.0, 40.0);
        b.line_to(0.0, 40.0);
        b.line_to(0.0, 0.0);
        b.close();
        let square = b.build();

        let corner = CornerEffect::new(5.0).unwrap();
        let rounded = corner.apply(&square).unwrap();
        let quads = rounded
            .iter()
            .filter(|e| matches!(e, PathElement::Quad(_, _)))
            .count();
        assert_eq!(
            quads, 4,
            "all four corners of a closed contour must be rounded"
        );
        assert!(rounded.is_closed(), "rounded closed contour stays closed");
    }

    /// Build an open horizontal line from the origin to `(length, 0)`.
    fn hline(length: Scalar) -> Path {
        let mut b = PathBuilder::new();
        b.move_to(0.0, 0.0);
        b.line_to(length, 0.0);
        b.build()
    }

    /// Build a small closed unit square used as a stamp.
    fn unit_stamp() -> Path {
        let mut b = PathBuilder::new();
        b.add_rect(&skia_rs_core::Rect::new(0.0, 0.0, 1.0, 1.0));
        b.build()
    }

    #[test]
    fn test_dash_rejects_non_finite_parameters() {
        // These used to be accepted and then hang `apply` in the phase search.
        assert!(DashEffect::new(vec![5.0, 5.0], Scalar::NAN).is_none());
        assert!(DashEffect::new(vec![5.0, 5.0], Scalar::INFINITY).is_none());
        assert!(DashEffect::new(vec![5.0, 5.0], Scalar::NEG_INFINITY).is_none());
        assert!(DashEffect::new(vec![Scalar::NAN, 5.0], 0.0).is_none());
        assert!(DashEffect::new(vec![5.0, Scalar::INFINITY], 0.0).is_none());
        assert!(DashEffect::new(vec![Scalar::MAX, Scalar::MAX], 0.0).is_none());
        assert!(DashEffect::new(vec![-1.0, 5.0], 0.0).is_none());
        assert!(make_dash(vec![5.0, 5.0], Scalar::NAN).is_none());
    }

    #[test]
    fn test_dash_too_many_dashes_fails_instead_of_stalling() {
        // 1e8 dashes: the old normalized-parameter walk stopped advancing
        // (dt below f32 resolution) and looped forever while allocating.
        let effect = DashEffect::new(vec![0.01, 0.01], 0.0).unwrap();
        assert!(effect.apply(&hline(1.0e6)).is_none());
    }

    #[test]
    fn test_dash_long_segment_places_every_dash() {
        use crate::PathMeasure;
        // 150 000 one-unit dashes along one long segment.
        let effect = DashEffect::new(vec![1.0, 1.0], 0.0).unwrap();
        let dashed = effect.apply(&hline(300_000.0)).unwrap();
        assert_eq!(dashed.contour_count(), 150_000);
        let drawn = PathMeasure::new(&dashed).length();
        assert!(
            (drawn - 150_000.0).abs() < 150.0,
            "expected ~150000 drawn units, got {drawn}"
        );
    }

    #[test]
    fn test_dash_non_finite_path_is_rejected() {
        let effect = DashEffect::new(vec![5.0, 5.0], 0.0).unwrap();
        for bad in [Scalar::INFINITY, Scalar::NAN] {
            assert!(effect.apply(&hline(bad)).is_none());
        }
    }

    #[test]
    fn test_dash_phase_offsets_pattern() {
        // Phase 5 into [10 on, 10 off] leaves 5 units of the first dash.
        let effect = DashEffect::new(vec![10.0, 10.0], 5.0).unwrap();
        let dashed = effect.apply(&hline(40.0)).unwrap();
        let pts = dashed.points();
        assert_eq!(pts[0], Point::new(0.0, 0.0));
        assert_eq!(pts[1], Point::new(5.0, 0.0));
        assert_eq!(pts[2], Point::new(15.0, 0.0));
        assert_eq!(pts[3], Point::new(25.0, 0.0));
        // A negative phase wraps: -5 is equivalent to +15 (5 units into "off").
        let effect = DashEffect::new(vec![10.0, 10.0], -5.0).unwrap();
        let dashed = effect.apply(&hline(40.0)).unwrap();
        assert_eq!(dashed.points()[0], Point::new(5.0, 0.0));
        assert_eq!(dashed.points()[1], Point::new(15.0, 0.0));
    }

    #[test]
    fn test_corner_rejects_non_finite_radius() {
        assert!(CornerEffect::new(Scalar::NAN).is_none());
        assert!(CornerEffect::new(Scalar::INFINITY).is_none());
        assert!(CornerEffect::new(0.0).is_none());
        assert!(make_corner(Scalar::NAN).is_none());
    }

    #[test]
    fn test_corner_effect_rounds_implicitly_closed_rect() {
        // `add_rect` closes with `close()` and no explicit final line. The
        // implicit closing edge (bottom-left -> top-left) must still be drawn
        // at x = 0 and both of its corners rounded.
        let mut b = PathBuilder::new();
        b.add_rect(&skia_rs_core::Rect::new(0.0, 0.0, 100.0, 100.0));
        let rect = b.build();

        let rounded = CornerEffect::new(10.0).unwrap().apply(&rect).unwrap();
        let elements: Vec<PathElement> = rounded.iter().collect();
        let quads: Vec<(Point, Point)> = elements
            .iter()
            .filter_map(|e| match e {
                PathElement::Quad(c, end) => Some((*c, *end)),
                _ => None,
            })
            .collect();
        assert_eq!(
            quads,
            vec![
                (Point::new(100.0, 0.0), Point::new(100.0, 10.0)),
                (Point::new(100.0, 100.0), Point::new(90.0, 100.0)),
                (Point::new(0.0, 100.0), Point::new(0.0, 90.0)),
                (Point::new(0.0, 0.0), Point::new(10.0, 0.0)),
            ],
            "each corner is rounded exactly once"
        );
        assert!(
            elements.contains(&PathElement::Line(Point::new(0.0, 10.0))),
            "the closing edge runs up the left side at x = 0"
        );
        assert_eq!(elements[0], PathElement::Move(Point::new(10.0, 0.0)));
        assert!(rounded.is_closed());
    }

    #[test]
    fn test_discrete_rejects_invalid_parameters() {
        assert!(DiscreteEffect::new(Scalar::NAN, 1.0, 0).is_none());
        assert!(DiscreteEffect::new(Scalar::INFINITY, 1.0, 0).is_none());
        assert!(DiscreteEffect::new(10.0, Scalar::NAN, 0).is_none());
        assert!(DiscreteEffect::new(10.0, Scalar::INFINITY, 0).is_none());
        assert!(DiscreteEffect::new(1.0e-9, 1.0, 0).is_none());
        assert!(DiscreteEffect::new(0.0, 1.0, 0).is_none());
        assert!(make_discrete(Scalar::NAN, 1.0, 0).is_none());
    }

    #[test]
    fn test_discrete_caps_segment_count() {
        // 1e9 requested pieces are capped at 100 000 per segment.
        let effect = DiscreteEffect::new(0.001, 0.0, 1).unwrap();
        let out = effect.apply(&hline(1.0e6)).unwrap();
        assert_eq!(out.verb_count(), 1 + 100_000);
        assert_eq!(out.last_point(), Some(Point::new(1.0e6, 0.0)));

        // A non-finite segment length must not saturate to i32::MAX pieces.
        for bad in [Scalar::NAN, Scalar::INFINITY] {
            let out = effect.apply(&hline(bad)).unwrap();
            assert_eq!(out.verb_count(), 2);
        }
    }

    #[test]
    fn test_discrete_subdivides_by_segment_length() {
        let effect = DiscreteEffect::new(10.0, 0.0, 7).unwrap();
        let out = effect.apply(&hline(100.0)).unwrap();
        // Move + 10 line pieces, undisplaced because deviation is 0.
        assert_eq!(out.verb_count(), 11);
        assert_eq!(out.points()[1], Point::new(10.0, 0.0));
        assert_eq!(out.points()[10], Point::new(100.0, 0.0));
    }

    #[test]
    fn test_path_1d_rejects_non_finite_parameters() {
        let style = Path1DStyle::Translate;
        assert!(Path1DEffect::new(unit_stamp(), Scalar::NAN, 0.0, style).is_none());
        assert!(Path1DEffect::new(unit_stamp(), Scalar::INFINITY, 0.0, style).is_none());
        assert!(Path1DEffect::new(unit_stamp(), 10.0, Scalar::NAN, style).is_none());
        assert!(Path1DEffect::new(unit_stamp(), 10.0, Scalar::NEG_INFINITY, style).is_none());
        assert!(Path1DEffect::new(unit_stamp(), 0.0, 0.0, style).is_none());
        assert!(make_path_1d(unit_stamp(), Scalar::NAN, 0.0, style).is_none());
    }

    #[test]
    fn test_path_1d_stamps_once_per_advance() {
        let effect = Path1DEffect::new(unit_stamp(), 10.0, 0.0, Path1DStyle::Translate).unwrap();
        let out = effect.apply(&hline(100.0)).unwrap();
        // Stamps at 0, 10, ..., 90.
        assert_eq!(out.contour_count(), 10);
        assert_eq!(out.points()[0], Point::new(0.0, 0.0));
        assert_eq!(out.points()[4], Point::new(10.0, 0.0));
    }

    #[test]
    fn test_path_1d_phase_is_normalized() {
        // Skia inverts a positive phase into an offset: phase 3 of advance 10
        // puts the first stamp 7 units along the path.
        let effect = Path1DEffect::new(unit_stamp(), 10.0, 3.0, Path1DStyle::Translate).unwrap();
        let out = effect.apply(&hline(100.0)).unwrap();
        assert_eq!(out.contour_count(), 10);
        assert_eq!(out.points()[0], Point::new(7.0, 0.0));

        // A negative phase is a forward offset; it never stacks stamps at 0.
        let effect = Path1DEffect::new(unit_stamp(), 10.0, -50.0, Path1DStyle::Translate).unwrap();
        let out = effect.apply(&hline(100.0)).unwrap();
        assert_eq!(out.contour_count(), 10);
        assert_eq!(out.points()[0], Point::new(0.0, 0.0));
        assert_eq!(out.points()[4], Point::new(10.0, 0.0));

        // A phase so large that `phase + advance == phase` in f32 used to
        // loop forever; it now reduces modulo the advance.
        let effect = Path1DEffect::new(unit_stamp(), 1.0, -1.0e9, Path1DStyle::Translate).unwrap();
        let out = effect.apply(&hline(100.0)).unwrap();
        assert_eq!(out.contour_count(), 100);
    }

    #[test]
    fn test_path_1d_caps_stamp_count() {
        // 1e7 requested stamps are capped at 100 000.
        let mut b = PathBuilder::new();
        b.move_to(0.0, 0.0);
        b.line_to(1.0, 0.0);
        let stamp = b.build();
        let effect = Path1DEffect::new(stamp, 0.001, 0.0, Path1DStyle::Translate).unwrap();
        let out = effect.apply(&hline(10_000.0)).unwrap();
        assert_eq!(out.contour_count(), 100_000);
    }

    #[test]
    fn test_path_2d_tiles_whole_bounds() {
        // A 500x500 region on a 10-unit lattice has 50x50 cell centres inside
        // it; the old 1000-tile cap dropped most rows.
        let mut b = PathBuilder::new();
        b.add_rect(&skia_rs_core::Rect::new(0.0, 0.0, 500.0, 500.0));
        let region = b.build();
        let effect =
            Path2DEffect::new(skia_rs_core::Matrix::scale(10.0, 10.0), unit_stamp()).unwrap();
        let out = effect.apply(&region).unwrap();
        assert_eq!(out.contour_count(), 50 * 50);
        // Stamps sit at the mapped cell centres: (5, 5) ... (495, 495).
        assert_eq!(out.points()[0], Point::new(5.0, 5.0));
        assert_eq!(
            out.bounds(),
            skia_rs_core::Rect::new(5.0, 5.0, 496.0, 496.0)
        );
    }

    #[test]
    fn test_path_2d_refuses_excessive_tile_count() {
        // A near-degenerate lattice would need ~2.5e17 tiles: fail fast
        // instead of truncating (or spinning through the row range).
        let mut b = PathBuilder::new();
        b.add_rect(&skia_rs_core::Rect::new(0.0, 0.0, 500.0, 500.0));
        let region = b.build();
        let effect =
            Path2DEffect::new(skia_rs_core::Matrix::scale(1.0e-6, 1.0e-6), unit_stamp()).unwrap();
        assert!(effect.apply(&region).is_none());
    }

    #[test]
    fn test_line_2d_covers_whole_bounds() {
        // One line per unit row over a 1000-unit-tall region. The old
        // 500-line cap left the bottom half empty.
        let mut b = PathBuilder::new();
        b.add_rect(&skia_rs_core::Rect::new(0.0, 0.0, 10.0, 1000.0));
        let region = b.build();
        let effect = Line2DEffect::new(0.5, skia_rs_core::Matrix::IDENTITY).unwrap();
        let out = effect.apply(&region).unwrap();
        assert_eq!(out.contour_count(), 1000);
        // Row centres 0.5 ... 999.5, each line 0.5 wide, running from the
        // first cell centre to the centre of the cell after the last.
        assert_eq!(
            out.bounds(),
            skia_rs_core::Rect::new(0.5, 0.25, 10.5, 999.75)
        );
    }

    #[test]
    fn test_line_2d_rejects_bad_width_and_excessive_density() {
        let identity = skia_rs_core::Matrix::IDENTITY;
        assert!(Line2DEffect::new(Scalar::NAN, identity).is_none());
        assert!(Line2DEffect::new(Scalar::INFINITY, identity).is_none());
        assert!(make_line_2d(Scalar::NAN, identity).is_none());

        let mut b = PathBuilder::new();
        b.add_rect(&skia_rs_core::Rect::new(0.0, 0.0, 10.0, 1000.0));
        let region = b.build();
        let dense = Line2DEffect::new(0.5, skia_rs_core::Matrix::scale(1.0, 1.0e-4)).unwrap();
        assert!(dense.apply(&region).is_none());
    }

    /// A circle of radius 50 centred on (50, 50).
    fn circle_r50() -> Path {
        let mut b = PathBuilder::new();
        b.add_circle(50.0, 50.0, 50.0);
        b.build()
    }

    /// Cells per row of a 10x10 lattice whose centres lie inside a circle of
    /// radius 5 centred on (5, 5).
    const CIRCLE_ROW_SPANS: [(i32, i32); 10] = [
        (3, 4),
        (1, 8),
        (1, 8),
        (0, 10),
        (0, 10),
        (0, 10),
        (0, 10),
        (1, 8),
        (1, 8),
        (3, 4),
    ];

    #[test]
    fn test_lattice_spans_follow_the_path_not_its_bounds() {
        let lattice = circle_r50().transformed(&skia_rs_core::Matrix::scale(0.1, 0.1));
        let spans = lattice_spans(&lattice).unwrap();
        let expected: Vec<LatticeSpan> = CIRCLE_ROW_SPANS
            .iter()
            .zip(0..)
            .map(|(&(x, count), y)| LatticeSpan { x, y, count })
            .collect();
        assert_eq!(spans, expected);

        // Even-odd ring: outer 10x10 square with a 6x6 hole.
        let mut b = PathBuilder::with_fill_type(FillType::EvenOdd);
        b.add_rect(&skia_rs_core::Rect::new(0.0, 0.0, 10.0, 10.0));
        b.add_rect(&skia_rs_core::Rect::new(2.0, 2.0, 8.0, 8.0));
        let ring = b.build();
        let spans = lattice_spans(&ring).unwrap();
        assert_eq!(spans.len(), 2 + 6 * 2 + 2);
        assert_eq!(
            spans[0],
            LatticeSpan {
                x: 0,
                y: 0,
                count: 10
            }
        );
        assert_eq!(
            spans[2],
            LatticeSpan {
                x: 0,
                y: 2,
                count: 2
            }
        );
        assert_eq!(
            spans[3],
            LatticeSpan {
                x: 8,
                y: 2,
                count: 2
            }
        );

        // The same contours under winding fill have no hole.
        let mut solid = ring.clone();
        solid.set_fill_type(FillType::Winding);
        assert_eq!(lattice_spans(&solid).unwrap().len(), 10);

        // An inverse fill is complemented within the path's bounds.
        let mut inverse = ring;
        inverse.set_fill_type(FillType::InverseEvenOdd);
        let spans = lattice_spans(&inverse).unwrap();
        assert_eq!(spans.len(), 6);
        assert_eq!(
            spans[0],
            LatticeSpan {
                x: 2,
                y: 2,
                count: 6
            }
        );

        // Non-finite geometry and absurd row counts are refused.
        assert!(lattice_spans(&hline(Scalar::NAN)).is_none());
        let mut b = PathBuilder::new();
        b.add_rect(&skia_rs_core::Rect::new(0.0, 0.0, 1.0, 1.0e7));
        assert!(lattice_spans(&b.build()).is_none());
    }

    #[test]
    fn test_lattice_wider_than_the_cell_grid_is_refused() {
        // 5000 units wide on a 1e-6 lattice is 5e9 cells: the rounded bounds
        // saturate at the i32 limits. The span width used to overflow
        // (a debug-build panic; one bogus sliver per row otherwise).
        let mut b = PathBuilder::new();
        b.add_rect(&skia_rs_core::Rect::new(-2500.0, 0.0, 2500.0, 10.0));
        let centred = b.build();
        let mut b = PathBuilder::new();
        b.add_rect(&skia_rs_core::Rect::new(0.0, 0.0, 5000.0, 10.0));
        let from_origin = b.build();
        let matrix = skia_rs_core::Matrix::scale(1.0e-6, 1.0);
        let lines = Line2DEffect::new(0.5, matrix).unwrap();
        let tiles = Path2DEffect::new(matrix, unit_stamp()).unwrap();
        for path in [&centred, &from_origin] {
            // (Only one edge saturates for `from_origin`: its lines used to
            // be silently cut short at x = 2147.48.)
            assert!(lines.apply(path).is_none());
            assert!(tiles.apply(path).is_none());
        }

        // Saturated bounds and over-wide spans are refused directly.
        let rect = |l: Scalar, r: Scalar| {
            let mut b = PathBuilder::new();
            b.add_rect(&skia_rs_core::Rect::new(l, 0.0, r, 10.0));
            b.build()
        };
        assert!(lattice_spans(&rect(-3.0e9, 3.0e9)).is_none());
        assert!(lattice_spans(&rect(0.0, 3.0e9)).is_none());
        assert!(lattice_spans(&rect(0.0, 2.0e7)).is_none());
        // Up to the column cap a wide row is one span, counted exactly.
        let spans = lattice_spans(&rect(-8_000_000.0, 8_000_000.0)).unwrap();
        assert_eq!(spans.len(), 10);
        assert_eq!(
            spans[0],
            LatticeSpan {
                x: -8_000_000,
                y: 0,
                count: 16_000_000
            }
        );
    }

    #[test]
    fn test_lattice_crossing_budget_is_checked_before_scanning() {
        // A 2000-edge zigzag, each edge spanning all 50 000 lattice rows:
        // 1e8 crossings. They used to be stored (1.4 GB, seconds) before the
        // line budget refused the result.
        let mut b = PathBuilder::new();
        b.move_to(0.0, 0.0);
        for i in 0..2000 {
            let y = if i % 2 == 0 { 1000.0 } else { 0.0 };
            b.line_to(scalar_from_i32(i) * 0.5, y);
        }
        b.close();
        let zigzag = b.build();

        let start = std::time::Instant::now();
        let lattice = zigzag.transformed(&skia_rs_core::Matrix::scale(50.0, 50.0));
        let edges = lattice_edges(&flatten_path_to_lines(&lattice, LATTICE_FLATTEN_TOLERANCE));
        let count = lattice_crossing_count(&edges, 0, 50_000);
        assert!((99_000_000..=101_000_000).contains(&count), "{count}");
        assert!(count > LATTICE_MAX_CROSSINGS);
        assert!(lattice_spans(&lattice).is_none());

        let matrix = skia_rs_core::Matrix::scale(0.02, 0.02);
        assert!(
            Line2DEffect::new(0.5, matrix)
                .unwrap()
                .apply(&zigzag)
                .is_none()
        );
        assert!(
            Path2DEffect::new(matrix, unit_stamp())
                .unwrap()
                .apply(&zigzag)
                .is_none()
        );
        assert!(
            start.elapsed() < std::time::Duration::from_secs(2),
            "refusal took {:?}",
            start.elapsed()
        );

        // The count is exact for a simple shape, and a shape within the
        // budget still scans: 2 crossings per row of a 100-row rectangle.
        let mut b = PathBuilder::new();
        b.add_rect(&skia_rs_core::Rect::new(0.0, 0.0, 10.0, 100.0));
        let rect = b.build();
        assert_eq!(lattice_crossing_count(&lattice_edges(&rect), 0, 100), 200);
        assert_eq!(lattice_spans(&rect).unwrap().len(), 100);
    }

    #[test]
    fn test_lattice_bounds_keep_cells_centred_on_the_path_edge() {
        // The scan bounds use the same half-open rule as the spans: a cell
        // or row whose centre lies exactly on the path's leading edge is
        // inside, one on the trailing edge is outside.
        let rect = |l: Scalar, t: Scalar, r: Scalar, b: Scalar| {
            let mut builder = PathBuilder::new();
            builder.add_rect(&skia_rs_core::Rect::new(l, t, r, b));
            lattice_spans(&builder.build()).unwrap()
        };
        let span = |x, y, count| LatticeSpan { x, y, count };

        // Left edge on the centre of cell 0, right edge on the centre of 10.
        assert_eq!(
            rect(0.5, 0.0, 10.5, 2.0),
            vec![span(0, 0, 10), span(0, 1, 10)]
        );
        assert_eq!(rect(-0.5, 0.0, 9.5, 1.0), vec![span(-1, 0, 10)]);
        // A unit rect centred on a lattice corner still covers one cell.
        assert_eq!(rect(0.5, 0.5, 1.5, 1.5), vec![span(0, 0, 1)]);
        // The same rule vertically: rows 0..=3 for y in [0.5, 4.5).
        assert_eq!(
            rect(0.0, 0.5, 2.0, 4.5),
            vec![span(0, 0, 2), span(0, 1, 2), span(0, 2, 2), span(0, 3, 2)]
        );
    }

    #[test]
    fn test_lattice_span_includes_a_cell_centred_on_its_entering_edge() {
        // Cells whose centre lies in `[start, end)`: an edge exactly on a
        // cell centre includes that cell where the span starts and excludes
        // it where the span ends. (Rounding both ends to nearest dropped
        // the first and added the second.)
        let polygon = |pts: &[(Scalar, Scalar)]| {
            let mut b = PathBuilder::new();
            b.move_to(pts[0].0, pts[0].1);
            for &(x, y) in &pts[1..] {
                b.line_to(x, y);
            }
            b.close();
            lattice_spans(&b.build()).unwrap()
        };
        let span = |x, y, count| LatticeSpan { x, y, count };

        // Rows 2..4 start at x = 6.5, the centre of cell 6.
        let starts = polygon(&[
            (0.0, 0.0),
            (10.0, 0.0),
            (10.0, 4.0),
            (6.5, 4.0),
            (6.5, 2.0),
            (0.0, 2.0),
        ]);
        assert_eq!(
            starts,
            vec![span(0, 0, 10), span(0, 1, 10), span(6, 2, 4), span(6, 3, 4)]
        );

        // Rows 2..4 end at x = 2.5, the centre of cell 2.
        let ends = polygon(&[
            (0.0, 0.0),
            (10.0, 0.0),
            (10.0, 2.0),
            (2.5, 2.0),
            (2.5, 4.0),
            (0.0, 4.0),
        ]);
        assert_eq!(
            ends,
            vec![span(0, 0, 10), span(0, 1, 10), span(0, 2, 2), span(0, 3, 2)]
        );
    }

    #[test]
    fn test_path_2d_stamps_only_inside_the_path() {
        let effect =
            Path2DEffect::new(skia_rs_core::Matrix::scale(10.0, 10.0), unit_stamp()).unwrap();
        let out = effect.apply(&circle_r50()).unwrap();

        // 80 lattice centres lie inside the circle (100 inside its bounds).
        let cells: i32 = CIRCLE_ROW_SPANS.iter().map(|&(_, count)| count).sum();
        assert_eq!(cells, 80);
        assert_eq!(out.contour_count(), 80);
        // First stamp: row 0 starts at cell 3, centre (3.5, 0.5) -> (35, 5).
        assert_eq!(out.points()[0], Point::new(35.0, 5.0));
        assert_eq!(out.points()[2], Point::new(36.0, 6.0));
        // The bounding box's corner cell is outside the circle: no stamp.
        assert!(!out.contains(Point::new(5.5, 5.5)));
        assert!(!out.contains(Point::new(95.5, 95.5)));
        // A cell well inside is stamped at its centre.
        assert!(out.contains(Point::new(45.5, 45.5)));
        assert_eq!(out.bounds(), skia_rs_core::Rect::new(5.0, 5.0, 96.0, 96.0));
    }

    #[test]
    fn test_line_2d_lines_only_inside_the_path() {
        let effect = Line2DEffect::new(1.0, skia_rs_core::Matrix::scale(10.0, 10.0)).unwrap();
        let out = effect.apply(&circle_r50()).unwrap();

        // One line per lattice row, each as a 4-point rectangle.
        assert_eq!(out.contour_count(), 10);
        assert_eq!(out.point_count(), 40);
        // Row 0 covers cells 3..7: from centre (3.5, 0.5) to (7.5, 0.5),
        // i.e. (35, 5) -> (75, 5), 1 unit wide.
        assert_eq!(
            &out.points()[..4],
            &[
                Point::new(35.0, 5.5),
                Point::new(75.0, 5.5),
                Point::new(75.0, 4.5),
                Point::new(35.0, 4.5),
            ]
        );
        assert!(out.contains(Point::new(50.0, 5.0)));
        // The old bounding-box hatching ran every line across the whole
        // width (and 100 units beyond): nothing may reach the box corners.
        assert!(!out.contains(Point::new(8.0, 5.0)));
        assert!(!out.contains(Point::new(92.0, 95.0)));
        assert_eq!(out.bounds(), skia_rs_core::Rect::new(5.0, 4.5, 105.0, 95.5));
    }

    #[test]
    fn test_discrete_conic_follows_the_rational_curve() {
        // A unit quarter circle as a conic of weight sqrt(2)/2. With no
        // deviation every emitted point must lie on the circle; treating the
        // conic as a plain quadratic bulged it out to radius 1.06.
        let mut b = PathBuilder::new();
        b.move_to(100.0, 0.0);
        b.conic_to(100.0, 100.0, 0.0, 100.0, std::f32::consts::FRAC_1_SQRT_2);
        let arc = b.build();

        let effect = DiscreteEffect::new(10.0, 0.0, 3).unwrap();
        let out = effect.apply(&arc).unwrap();
        assert!(out.verb_count() > 10);
        for p in out.points() {
            let radius = p.x.hypot(p.y);
            assert!((radius - 100.0).abs() < 0.01, "{p:?} has radius {radius}");
        }
        assert_eq!(out.last_point(), Some(Point::new(0.0, 100.0)));
    }

    #[test]
    fn test_discrete_effect() {
        let discrete = DiscreteEffect::new(10.0, 5.0, 42).unwrap();
        #[allow(
            clippy::float_cmp,
            reason = "exact test assertion, values round-trip literals"
        )]
        {
            assert_eq!(discrete.seg_length(), 10.0);
            assert_eq!(discrete.deviation(), 5.0);
        }
    }

    #[test]
    fn test_make_functions() {
        assert!(make_dash(vec![10.0, 5.0], 0.0).is_some());
        assert!(make_corner(5.0).is_some());
        assert!(make_discrete(10.0, 5.0, 0).is_some());
        assert!(make_trim(0.0, 1.0, TrimMode::Normal).is_some());
    }

    #[test]
    fn test_compose_effect() {
        let dash = make_dash(vec![10.0, 5.0], 0.0).unwrap();
        let corner = make_corner(5.0).unwrap();
        let composed = make_compose(dash, corner);
        assert_eq!(composed.effect_kind(), PathEffectKind::Compose);
    }

    #[test]
    fn test_trim_effect_normal_extracts_subsegment() {
        let mut builder = PathBuilder::new();
        builder.move_to(0.0, 0.0);
        builder.line_to(100.0, 0.0);
        let path = builder.build();

        let effect = TrimEffect::new(0.25, 0.75, TrimMode::Normal).unwrap();
        let result = effect.apply(&path).unwrap();

        let bounds = result.bounds();
        assert!(
            (bounds.left - 25.0).abs() < 0.5,
            "Trimmed left should be ~25, got {}",
            bounds.left
        );
        assert!(
            (bounds.right - 75.0).abs() < 0.5,
            "Trimmed right should be ~75, got {}",
            bounds.right
        );
    }

    #[test]
    fn test_trim_effect_inverted_keeps_outside_range() {
        let mut builder = PathBuilder::new();
        builder.move_to(0.0, 0.0);
        builder.line_to(100.0, 0.0);
        let path = builder.build();

        let effect = TrimEffect::new(0.25, 0.75, TrimMode::Inverted).unwrap();
        let result = effect.apply(&path).unwrap();

        let bounds = result.bounds();
        assert!((bounds.left - 0.0).abs() < 0.5);
        assert!((bounds.right - 100.0).abs() < 0.5);
        // Should have at least 2 contours (before 25 and after 75)
        assert_eq!(
            result.contour_count(),
            2,
            "Inverted trim should produce two contours"
        );
    }

    #[test]
    fn test_discrete_budget_is_per_contour_and_per_apply() {
        let effect = DiscreteEffect::new(1.0, 0.5, 1).unwrap();

        // One contour of 300 lines, each asking for 10^6 pieces: the contour
        // shares one budget instead of every line taking 100 000 pieces.
        let mut b = PathBuilder::new();
        b.move_to(0.0, 0.0);
        for i in 0..300u16 {
            b.line_to(if i % 2 == 0 { 1.0e6 } else { 0.0 }, Scalar::from(i));
        }
        let out = effect.apply(&b.build()).unwrap();
        assert!(
            out.point_count() <= 100_000 + 301,
            "{} points",
            out.point_count()
        );

        // The same lines as 300 contours exceed the budget of the call.
        let mut b = PathBuilder::new();
        for i in 0..300u16 {
            b.move_to(0.0, Scalar::from(i));
            b.line_to(1.0e6, Scalar::from(i));
        }
        assert!(effect.apply(&b.build()).is_none());

        // A path of many short segments is not charged for its own size.
        let mut b = PathBuilder::new();
        b.move_to(0.0, 0.0);
        for i in 0..20_000u16 {
            b.line_to(Scalar::from(i % 2), Scalar::from(i) * 0.5);
        }
        let short = b.build();
        let out = DiscreteEffect::new(10.0, 0.0, 1)
            .unwrap()
            .apply(&short)
            .unwrap();
        assert_eq!(out.verb_count(), short.verb_count());
    }

    #[test]
    fn test_path_1d_caps_total_output_size() {
        // 50 000 stamps of a 1 000-point path would be 5 * 10^7 points.
        let mut b = PathBuilder::new();
        b.move_to(0.0, 0.0);
        for i in 0..1000u16 {
            b.line_to(Scalar::from(i % 7), Scalar::from(i % 5));
        }
        let effect = Path1DEffect::new(b.build(), 1.0, 0.0, Path1DStyle::Translate).unwrap();
        assert!(effect.apply(&hline(50_000.0)).is_none());
        // The same stamp a few times is fine.
        assert_eq!(effect.apply(&hline(9.5)).unwrap().contour_count(), 10);
    }
}
