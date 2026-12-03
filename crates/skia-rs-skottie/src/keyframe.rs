//! Keyframe animation and interpolation.
//!
//! This module provides keyframe-based animation with support for:
//! - Linear interpolation
//! - Bezier easing curves
//! - Hold keyframes
//! - Multi-dimensional values

use crate::model::{AnimatedValue, TangentModel};
use skia_rs_core::Scalar;

/// Easing function for keyframe interpolation.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub enum Easing {
    /// Linear interpolation.
    #[default]
    Linear,
    /// Hold (step function).
    Hold,
    /// Bezier curve easing.
    Bezier {
        /// Out X (from previous keyframe).
        out_x: Scalar,
        /// Out Y (from previous keyframe).
        out_y: Scalar,
        /// In X (to next keyframe).
        in_x: Scalar,
        /// In Y (to next keyframe).
        in_y: Scalar,
    },
}

impl Easing {
    /// Create a bezier easing from tangent models.
    #[must_use]
    pub fn from_tangents(out_tangent: &TangentModel, in_tangent: &TangentModel) -> Self {
        Self::Bezier {
            out_x: out_tangent.x.first(),
            out_y: out_tangent.y.first(),
            in_x: in_tangent.x.first(),
            in_y: in_tangent.y.first(),
        }
    }

    /// Create one bezier easing per value component from tangent models
    /// whose `x`/`y` are arrays (`"o":{"x":[0.2,0.8],"y":[0,0.3]}`), as
    /// exported for multi-dimensional properties such as scale.
    ///
    /// Returns an empty list when the tangents carry a single component or
    /// all components are identical, in which case
    /// [`from_tangents`](Self::from_tangents) describes the keyframe fully.
    #[must_use]
    pub fn per_component_from_tangents(
        out_tangent: &TangentModel,
        in_tangent: &TangentModel,
    ) -> Vec<Self> {
        let count = [
            out_tangent.x.len(),
            out_tangent.y.len(),
            in_tangent.x.len(),
            in_tangent.y.len(),
        ]
        .into_iter()
        .max()
        .unwrap_or(1)
        // A value has at most four components (colors).
        .min(4);
        if count < 2 {
            return Vec::new();
        }
        let easings: Vec<Self> = (0..count)
            .map(|i| Self::Bezier {
                out_x: out_tangent.x.component(i),
                out_y: out_tangent.y.component(i),
                in_x: in_tangent.x.component(i),
                in_y: in_tangent.y.component(i),
            })
            .collect();
        if easings.iter().all(|e| *e == easings[0]) {
            return Vec::new();
        }
        easings
    }

    /// Evaluate the easing function at time t (0..1).
    #[must_use]
    pub fn evaluate(&self, t: Scalar) -> Scalar {
        match self {
            Self::Linear => t,
            Self::Hold => 0.0,
            Self::Bezier {
                out_x,
                out_y,
                in_x,
                in_y,
            } => {
                if !(out_x.is_finite() && out_y.is_finite() && in_x.is_finite() && in_y.is_finite())
                {
                    return t;
                }
                // Cubic bezier: P0=(0,0), P1=(out_x,out_y), P2=(in_x,in_y), P3=(1,1)
                // Find t for given x, then evaluate y. The x control points
                // are pinned to [0, 1] (as CSS/AE require) so x(t) is
                // monotonic and the solver always has a unique root.
                let x_t = solve_cubic_bezier_t(out_x.clamp(0.0, 1.0), in_x.clamp(0.0, 1.0), t);
                cubic_bezier_y(*out_y, *in_y, x_t)
            }
        }
    }
}

/// Solve for t in cubic bezier given x.
///
/// `p1`/`p2` must lie in `[0, 1]` so that `x(t)` is monotonic. Newton-Raphson
/// is tried first; whenever it stalls on a flat derivative or steps outside
/// `[0, 1]` (e.g. the 100%-influence easing `(1, 0, 0, 1)` near its
/// midpoint) the solver falls back to bisection, which always converges.
fn solve_cubic_bezier_t(p1: Scalar, p2: Scalar, x: Scalar) -> Scalar {
    const TOLERANCE: Scalar = 1e-5;

    if x.is_nan() {
        return 0.0;
    }
    let x = x.clamp(0.0, 1.0);
    let mut t = x;

    for _ in 0..8 {
        let error = cubic_bezier_x(p1, p2, t) - x;
        if error.abs() < TOLERANCE {
            return t;
        }

        let dx = cubic_bezier_dx(p1, p2, t);
        if dx.abs() < 1e-4 {
            break;
        }

        let next = t - error / dx;
        if !(0.0..=1.0).contains(&next) {
            break;
        }
        t = next;
    }

    let mut lo: Scalar = 0.0;
    let mut hi: Scalar = 1.0;
    for _ in 0..32 {
        let mid = lo.midpoint(hi);
        let error = cubic_bezier_x(p1, p2, mid) - x;
        if error.abs() < TOLERANCE {
            return mid;
        }
        if error < 0.0 {
            lo = mid;
        } else {
            hi = mid;
        }
    }

    lo.midpoint(hi)
}

/// Cubic bezier x coordinate.
fn cubic_bezier_x(p1: Scalar, p2: Scalar, t: Scalar) -> Scalar {
    let t2 = t * t;
    let t3 = t2 * t;
    let mt = 1.0 - t;
    let mt2 = mt * mt;

    (3.0 * mt2 * t).mul_add(p1, 3.0 * mt * t2 * p2) + t3
}

/// Cubic bezier x derivative.
fn cubic_bezier_dx(p1: Scalar, p2: Scalar, t: Scalar) -> Scalar {
    let t2 = t * t;
    let mt = 1.0 - t;
    let mt2 = mt * mt;

    (3.0 * t2).mul_add(1.0 - p2, (3.0 * mt2).mul_add(p1, 6.0 * mt * t * (p2 - p1)))
}

/// Cubic bezier y coordinate.
fn cubic_bezier_y(p1: Scalar, p2: Scalar, t: Scalar) -> Scalar {
    let t2 = t * t;
    let t3 = t2 * t;
    let mt = 1.0 - t;
    let mt2 = mt * mt;

    (3.0 * mt2 * t).mul_add(p1, 3.0 * mt * t2 * p2) + t3
}

/// A single keyframe in an animation.
#[derive(Debug, Clone)]
pub struct Keyframe {
    /// Time of this keyframe.
    pub time: Scalar,
    /// Value at this keyframe.
    pub value: KeyframeValue,
    /// Easing to next keyframe.
    pub easing: Easing,
    /// Spatial out-tangent (`to`), relative to this keyframe's value —
    /// only meaningful for `Vec2`/`Vec3` position properties. Lottie stores
    /// both tangents of a motion path segment on the keyframe that *starts*
    /// it, so (as in upstream `Vec2KeyframeAnimator` and lottie-web's
    /// `buildBezierData(kf.s, next.s, kf.to, kf.ti)`) the segment from
    /// this keyframe to the next is
    /// `cubicTo(value + spatial_out, next.value + spatial_in, next.value)`.
    pub spatial_out: Option<[Scalar; 2]>,
    /// Spatial in-tangent (`ti`) of the segment that starts at this
    /// keyframe, relative to the *next* keyframe's value.
    pub spatial_in: Option<[Scalar; 2]>,
    /// Per-component easings to the next keyframe, for multi-dimensional
    /// values whose components ease differently (`"o":{"x":[..],"y":[..]}`
    /// with several entries). Empty when every component uses `easing`.
    /// Component `i` uses entry `i` (the last entry for any further
    /// component). A spatial (motion path) segment always uses `easing`.
    pub easing_per_component: Vec<Easing>,
}

impl Keyframe {
    /// Create a new keyframe.
    #[must_use]
    pub const fn new(time: Scalar, value: KeyframeValue) -> Self {
        Self {
            time,
            value,
            easing: Easing::Linear,
            spatial_out: None,
            spatial_in: None,
            easing_per_component: Vec::new(),
        }
    }

    /// Set the easing function.
    #[must_use]
    pub const fn with_easing(mut self, easing: Easing) -> Self {
        self.easing = easing;
        self
    }
}

/// Value type for keyframes.
#[derive(Debug, Clone)]
pub enum KeyframeValue {
    /// Scalar value.
    Scalar(Scalar),
    /// 2D point/vector.
    Vec2([Scalar; 2]),
    /// 3D point/vector.
    Vec3([Scalar; 3]),
    /// Color (RGBA).
    Color([Scalar; 4]),
    /// Path data.
    Path(PathData),
    /// Raw float array (used for gradient stop tables, which pack an
    /// arbitrary number of color/opacity records).
    FloatArray(Vec<Scalar>),
}

impl KeyframeValue {
    /// Get as scalar.
    #[must_use]
    pub const fn as_scalar(&self) -> Option<Scalar> {
        match self {
            Self::Scalar(v) => Some(*v),
            Self::Vec2(v) => Some(v[0]),
            _ => None,
        }
    }

    /// Get as vec2.
    ///
    /// Bodymovin frequently exports positions/anchors as 3-component
    /// arrays (with a z of 0 for 2D layers); accept `Vec3` by taking the
    /// first two components.
    #[must_use]
    pub const fn as_vec2(&self) -> Option<[Scalar; 2]> {
        match self {
            Self::Vec2(v) => Some(*v),
            Self::Vec3(v) => Some([v[0], v[1]]),
            Self::Scalar(v) => Some([*v, *v]),
            _ => None,
        }
    }

    /// Get as vec3.
    #[must_use]
    pub const fn as_vec3(&self) -> Option<[Scalar; 3]> {
        match self {
            Self::Vec3(v) => Some(*v),
            Self::Vec2(v) => Some([v[0], v[1], 0.0]),
            Self::Scalar(v) => Some([*v, *v, *v]),
            _ => None,
        }
    }

    /// Get as color.
    #[must_use]
    pub const fn as_color(&self) -> Option<[Scalar; 4]> {
        match self {
            Self::Color(v) => Some(*v),
            Self::Vec3(v) => Some([v[0], v[1], v[2], 1.0]),
            _ => None,
        }
    }

    /// Get as a raw float array (e.g. gradient stop tables).
    #[must_use]
    pub fn as_float_array(&self) -> Option<&[Scalar]> {
        match self {
            Self::FloatArray(v) => Some(v),
            _ => None,
        }
    }

    /// Number of elements the value holds: vertices of a path, entries of
    /// a float array, `1` for anything else.
    pub(crate) const fn element_count(&self) -> usize {
        match self {
            Self::Path(data) => data.vertices.len(),
            Self::FloatArray(values) => values.len(),
            _ => 1,
        }
    }

    /// Interpolate between two values.
    #[must_use]
    pub fn lerp(&self, other: &Self, t: Scalar) -> Self {
        match (self, other) {
            (Self::Scalar(a), Self::Scalar(b)) => Self::Scalar(a + (b - a) * t),
            (Self::Vec2(a), Self::Vec2(b)) => Self::Vec2([
                (b[0] - a[0]).mul_add(t, a[0]),
                (b[1] - a[1]).mul_add(t, a[1]),
            ]),
            (Self::Vec3(a), Self::Vec3(b)) => Self::Vec3([
                (b[0] - a[0]).mul_add(t, a[0]),
                (b[1] - a[1]).mul_add(t, a[1]),
                (b[2] - a[2]).mul_add(t, a[2]),
            ]),
            (Self::Color(a), Self::Color(b)) => Self::Color([
                (b[0] - a[0]).mul_add(t, a[0]),
                (b[1] - a[1]).mul_add(t, a[1]),
                (b[2] - a[2]).mul_add(t, a[2]),
                (b[3] - a[3]).mul_add(t, a[3]),
            ]),
            (Self::Path(a), Self::Path(b)) => Self::Path(a.lerp(b, t)),
            (Self::FloatArray(a), Self::FloatArray(b)) if a.len() == b.len() => Self::FloatArray(
                a.iter()
                    .zip(b.iter())
                    .map(|(x, y)| x + (y - x) * t)
                    .collect(),
            ),
            // Mismatched types - return first
            _ => self.clone(),
        }
    }
}

/// Path data for shape keyframes.
#[derive(Debug, Clone)]
pub struct PathData {
    /// Control points.
    pub vertices: Vec<[Scalar; 2]>,
    /// In tangents.
    pub in_tangents: Vec<[Scalar; 2]>,
    /// Out tangents.
    pub out_tangents: Vec<[Scalar; 2]>,
    /// Closed path.
    pub closed: bool,
}

impl PathData {
    /// Create an empty path.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            vertices: Vec::new(),
            in_tangents: Vec::new(),
            out_tangents: Vec::new(),
            closed: false,
        }
    }

    /// The same outline traversed in the opposite direction (Lottie's
    /// `"d": 3` on a path item). The vertex order is reversed and each
    /// vertex's in/out tangents swap roles.
    #[must_use]
    pub fn reversed(&self) -> Self {
        let tangent = |list: &[[Scalar; 2]], index: usize| -> [Scalar; 2] {
            list.get(index).copied().unwrap_or([0.0, 0.0])
        };
        let indices = (0..self.vertices.len()).rev();
        Self {
            vertices: indices.clone().map(|i| self.vertices[i]).collect(),
            in_tangents: indices
                .clone()
                .map(|i| tangent(&self.out_tangents, i))
                .collect(),
            out_tangents: indices.map(|i| tangent(&self.in_tangents, i)).collect(),
            closed: self.closed,
        }
    }

    /// Interpolate between two paths.
    #[must_use]
    pub fn lerp(&self, other: &Self, t: Scalar) -> Self {
        let len = self.vertices.len().min(other.vertices.len());

        Self {
            vertices: (0..len)
                .map(|i| {
                    [
                        (other.vertices[i][0] - self.vertices[i][0])
                            .mul_add(t, self.vertices[i][0]),
                        (other.vertices[i][1] - self.vertices[i][1])
                            .mul_add(t, self.vertices[i][1]),
                    ]
                })
                .collect(),
            in_tangents: (0..len)
                .map(|i| {
                    [
                        (other.in_tangents.get(i).map_or(0.0, |v| v[0])
                            - self.in_tangents.get(i).map_or(0.0, |v| v[0]))
                        .mul_add(t, self.in_tangents.get(i).map_or(0.0, |v| v[0])),
                        (other.in_tangents.get(i).map_or(0.0, |v| v[1])
                            - self.in_tangents.get(i).map_or(0.0, |v| v[1]))
                        .mul_add(t, self.in_tangents.get(i).map_or(0.0, |v| v[1])),
                    ]
                })
                .collect(),
            out_tangents: (0..len)
                .map(|i| {
                    [
                        (other.out_tangents.get(i).map_or(0.0, |v| v[0])
                            - self.out_tangents.get(i).map_or(0.0, |v| v[0]))
                        .mul_add(t, self.out_tangents.get(i).map_or(0.0, |v| v[0])),
                        (other.out_tangents.get(i).map_or(0.0, |v| v[1])
                            - self.out_tangents.get(i).map_or(0.0, |v| v[1]))
                        .mul_add(t, self.out_tangents.get(i).map_or(0.0, |v| v[1])),
                    ]
                })
                .collect(),
            closed: self.closed || other.closed,
        }
    }
}

impl Default for PathData {
    fn default() -> Self {
        Self::new()
    }
}

/// An animated property with keyframes.
#[derive(Debug, Clone)]
pub struct AnimatedProperty {
    /// Keyframes (sorted by time).
    pub keyframes: Vec<Keyframe>,
}

impl AnimatedProperty {
    /// Create a new animated property.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            keyframes: Vec::new(),
        }
    }

    /// Create from a static value.
    #[must_use]
    pub fn static_value(value: KeyframeValue) -> Self {
        Self {
            keyframes: vec![Keyframe::new(0.0, value)],
        }
    }

    /// Add a keyframe.
    pub fn add_keyframe(&mut self, keyframe: Keyframe) {
        self.keyframes.push(keyframe);
        self.keyframes.sort_by(|a, b| a.time.total_cmp(&b.time));
    }

    /// An upper bound on the work of resolving the property at any frame,
    /// in elements: the largest keyframe value (path vertices or array
    /// entries, see [`KeyframeValue::element_count`]), which is what
    /// [`AnimatedProperty::value_at`] copies or interpolates, plus the
    /// keyframes it scans. Callers charge this to a budget *before*
    /// resolving untrusted geometry.
    pub(crate) fn resolution_bound(&self) -> usize {
        let largest = self
            .keyframes
            .iter()
            .map(|keyframe| keyframe.value.element_count())
            .max()
            .unwrap_or(0);
        largest.saturating_add(self.keyframes.len())
    }

    /// Check if this property is animated.
    #[must_use]
    pub const fn is_animated(&self) -> bool {
        self.keyframes.len() > 1
    }

    /// The keyframes bracketing `frame`: `(prev, next)` where `next` is the
    /// first keyframe at or after `frame` and `prev` the one before it (both
    /// the same index when a keyframe lies exactly on `frame`, or at either
    /// end of the timeline).
    ///
    /// A binary search over the time-sorted keyframes, so evaluating a
    /// property costs O(log K) rather than a scan of every keyframe on
    /// every frame (a property with a million keyframes inside a precomp
    /// instanced thousands of times would otherwise take minutes a frame).
    fn surrounding_keyframes(&self, frame: Scalar) -> (usize, usize) {
        let keyframes = &self.keyframes;
        let last = keyframes.len().saturating_sub(1);
        let first_at_or_after = keyframes.partition_point(|kf| kf.time < frame);
        let first_after = keyframes.partition_point(|kf| kf.time <= frame);
        match keyframes.get(first_at_or_after) {
            // A keyframe lies exactly on `frame`.
            Some(_) if first_after > first_at_or_after => (first_at_or_after, first_at_or_after),
            Some(kf) if kf.time > frame => (first_at_or_after.saturating_sub(1), first_at_or_after),
            // Past the last keyframe: hold the final value.
            None => (last, last),
            // A NaN frame (or NaN keyframe time) compares false against
            // everything: interpolate across the whole timeline, as the
            // previous linear scan did, rather than pick an arbitrary key.
            Some(_) => (first_at_or_after.saturating_sub(1), last),
        }
    }

    /// Get the value at a specific frame.
    #[must_use]
    pub fn value_at(&self, frame: Scalar) -> KeyframeValue {
        if self.keyframes.is_empty() {
            return KeyframeValue::Scalar(0.0);
        }

        if self.keyframes.len() == 1 {
            return self.keyframes[0].value.clone();
        }

        let (prev_idx, next_idx) = self.surrounding_keyframes(frame);
        let prev = &self.keyframes[prev_idx];
        let next = &self.keyframes[next_idx];

        // Same keyframe or hold
        if prev_idx == next_idx || matches!(prev.easing, Easing::Hold) {
            return prev.value.clone();
        }

        // Calculate interpolation factor
        let duration = next.time - prev.time;
        if duration <= 0.0 {
            return prev.value.clone();
        }

        let linear_t = (frame - prev.time) / duration;
        let eased_t = prev.easing.evaluate(linear_t);

        // Components that ease independently (never combined with a
        // spatial motion path, which is walked by arc length).
        let spatial = prev.spatial_out.is_some_and(|t| t != [0.0, 0.0])
            || prev.spatial_in.is_some_and(|t| t != [0.0, 0.0]);
        if !prev.easing_per_component.is_empty()
            && !spatial
            && let Some(value) = lerp_per_component(
                &prev.value,
                &next.value,
                linear_t,
                &prev.easing_per_component,
            )
        {
            return value;
        }

        match (&prev.value, &next.value) {
            (KeyframeValue::Vec2(v0), KeyframeValue::Vec2(v1)) => {
                if let Some(pos) =
                    spatial_bezier_at(*v0, prev.spatial_out, *v1, prev.spatial_in, eased_t)
                {
                    return KeyframeValue::Vec2(pos);
                }
            }
            // Bodymovin commonly exports positions as 3-component arrays
            // (z = 0 for 2D layers): the spatial bezier applies to x/y,
            // z interpolates linearly.
            (KeyframeValue::Vec3(v0), KeyframeValue::Vec3(v1)) => {
                if let Some(pos) = spatial_bezier_at(
                    [v0[0], v0[1]],
                    prev.spatial_out,
                    [v1[0], v1[1]],
                    prev.spatial_in,
                    eased_t,
                ) {
                    let z = (v1[2] - v0[2]).mul_add(eased_t, v0[2]);
                    return KeyframeValue::Vec3([pos[0], pos[1], z]);
                }
            }
            _ => {}
        }

        prev.value.lerp(&next.value, eased_t)
    }

    /// Parse from Lottie animated value.
    #[must_use]
    pub fn from_lottie(value: &AnimatedValue) -> Self {
        match value {
            AnimatedValue::Animated { keyframes, .. } => {
                let mut prop = Self::new();
                // Legacy (pre-5.x Bodymovin) keyframes carry both a start
                // ("s") and an end ("e") value; the end value of a segment
                // is the value reached at the *next* keyframe's time.
                let mut prev_end: Option<&serde_json::Value> = None;

                for kf in keyframes {
                    let value = if let Some(ref start) = kf.start {
                        parse_json_value(start)
                    } else if let Some(end) = prev_end {
                        // A trailing `{"t":N}`-only keyframe closes the
                        // previous legacy segment at that segment's end
                        // value.
                        parse_json_value(end)
                    } else if let Some(ref end) = kf.end {
                        parse_json_value(end)
                    } else if let Some(prev) = prop.keyframes.last() {
                        // A trailing `{"t":N}`-only keyframe (no "s"/"e")
                        // just marks an end time and inherits the previous
                        // keyframe's value.
                        prev.value.clone()
                    } else {
                        KeyframeValue::Scalar(0.0)
                    };
                    prev_end = kf.end.as_ref();

                    let mut easing_per_component = Vec::new();
                    let easing = if kf.hold == Some(1) {
                        Easing::Hold
                    } else if let (Some(out_t), Some(in_t)) = (&kf.out_tangent, &kf.in_tangent) {
                        easing_per_component = Easing::per_component_from_tangents(out_t, in_t);
                        Easing::from_tangents(out_t, in_t)
                    } else {
                        Easing::Linear
                    };

                    let spatial_out = kf
                        .spatial_out_tangent
                        .as_ref()
                        .filter(|v| v.len() >= 2)
                        .map(|v| [v[0], v[1]]);
                    let spatial_in = kf
                        .spatial_in_tangent
                        .as_ref()
                        .filter(|v| v.len() >= 2)
                        .map(|v| [v[0], v[1]]);

                    prop.keyframes.push(Keyframe {
                        time: kf.time,
                        value,
                        easing,
                        spatial_out,
                        spatial_in,
                        easing_per_component,
                    });
                }

                // Sort once (stable) rather than on every insertion, which
                // made loading quadratic in the keyframe count.
                prop.keyframes.sort_by(|a, b| a.time.total_cmp(&b.time));

                prop
            }
            AnimatedValue::Static { value, .. } | AnimatedValue::Direct(value) => {
                let kf_value = parse_json_value(value);
                Self::static_value(kf_value)
            }
        }
    }
}

impl Default for AnimatedProperty {
    fn default() -> Self {
        Self::new()
    }
}

/// Interpolate two same-shaped vector values with one easing per component
/// (`easings[i]`, or the last entry for further components). `None` for
/// value kinds that have no independent components.
fn lerp_per_component(
    from: &KeyframeValue,
    to: &KeyframeValue,
    linear_t: Scalar,
    easings: &[Easing],
) -> Option<KeyframeValue> {
    let last = easings.last()?;
    let mix = |index: usize, a: Scalar, b: Scalar| -> Scalar {
        let t = easings.get(index).unwrap_or(last).evaluate(linear_t);
        (b - a).mul_add(t, a)
    };
    match (from, to) {
        (KeyframeValue::Vec2(a), KeyframeValue::Vec2(b)) => Some(KeyframeValue::Vec2([
            mix(0, a[0], b[0]),
            mix(1, a[1], b[1]),
        ])),
        (KeyframeValue::Vec3(a), KeyframeValue::Vec3(b)) => Some(KeyframeValue::Vec3([
            mix(0, a[0], b[0]),
            mix(1, a[1], b[1]),
            mix(2, a[2], b[2]),
        ])),
        (KeyframeValue::Color(a), KeyframeValue::Color(b)) => Some(KeyframeValue::Color([
            mix(0, a[0], b[0]),
            mix(1, a[1], b[1]),
            mix(2, a[2], b[2]),
            mix(3, a[3], b[3]),
        ])),
        _ => None,
    }
}

/// Interpolate a position along the spatial bezier motion path defined by
/// `ti`/`to` tangents, matching upstream `Vec2KeyframeAnimator::onSeek`:
/// build the cubic `v0 -> v0+to -> v1+ti -> v1`, then walk it by arc length
/// using `weight` (the *eased* interpolation factor) as the length
/// fraction — not as the raw bezier parameter — so easing curves control
/// speed along the path rather than the curve parametrization.
///
/// Returns `None` when neither tangent is present (caller falls back to a
/// plain linear lerp).
#[allow(
    clippy::float_cmp,
    reason = "exact zero-tangent/coincident-endpoint detection mirrors upstream SkottieJson semantics; a tolerance would change which keyframes get spatial interpolation"
)]
fn spatial_bezier_at(
    v0: [Scalar; 2],
    to: Option<[Scalar; 2]>,
    v1: [Scalar; 2],
    ti: Option<[Scalar; 2]>,
    weight: Scalar,
) -> Option<[Scalar; 2]> {
    let to = to.unwrap_or([0.0, 0.0]);
    let ti = ti.unwrap_or([0.0, 0.0]);
    if to == [0.0, 0.0] && ti == [0.0, 0.0] {
        return None;
    }
    if v0 == v1 {
        // Spatial interpolation only makes sense for noncoincident values.
        return None;
    }

    let mut builder = skia_rs_path::PathBuilder::new();
    builder.move_to(v0[0], v0[1]);
    builder.cubic_to(
        v0[0] + to[0],
        v0[1] + to[1],
        v1[0] + ti[0],
        v1[1] + ti[1],
        v1[0],
        v1[1],
    );
    let path = builder.build();
    let measure = skia_rs_path::PathMeasure::new(&path);
    let len = measure.length();
    if len <= 0.0 {
        return None;
    }

    let distance = len * weight;
    let clamped = distance.clamp(0.0, len);
    let point = measure.get_point_at(clamped)?;

    if distance < 0.0 || distance > len {
        // Extrapolate past the endpoints using the endpoint tangent, matching
        // upstream's overshoot handling for sub/super-normal easing weights.
        let tan = measure.get_tangent_at(clamped)?;
        let overshoot = distance - clamped;
        return Some([
            tan.x.mul_add(overshoot, point.x),
            tan.y.mul_add(overshoot, point.y),
        ]);
    }

    Some([point.x, point.y])
}

/// Narrow a JSON-sourced `f64` down to the crate's `f32` [`Scalar`].
///
/// Lottie/Bodymovin documents are parsed via `serde_json`, whose `Number`
/// type is always `f64`; every animation value is ultimately stored as a
/// `Scalar` (`f32`), so this narrowing is unavoidable at the JSON boundary.
#[allow(
    clippy::cast_possible_truncation,
    reason = "serde_json::Number is always f64; downcasting to the crate's f32 Scalar at the JSON boundary is unavoidable and matches Skia's f32 Scalar type"
)]
const fn scalar_from_f64(x: f64) -> Scalar {
    x as Scalar
}

fn parse_keyframe_value(values: &[Scalar]) -> KeyframeValue {
    match values.len() {
        0 => KeyframeValue::Scalar(0.0),
        1 => KeyframeValue::Scalar(values[0]),
        2 => KeyframeValue::Vec2([values[0], values[1]]),
        3 => KeyframeValue::Vec3([values[0], values[1], values[2]]),
        4 => KeyframeValue::Color([values[0], values[1], values[2], values[3]]),
        // Longer arrays (e.g. gradient stop tables, which pack an
        // arbitrary number of color/opacity records) are kept as-is.
        _ => KeyframeValue::FloatArray(values.to_vec()),
    }
}

fn parse_json_value(value: &serde_json::Value) -> KeyframeValue {
    match value {
        serde_json::Value::Number(n) => {
            KeyframeValue::Scalar(scalar_from_f64(n.as_f64().unwrap_or(0.0)))
        }
        serde_json::Value::Object(_) => {
            // Static (non-animated) bezier path value: `"k": {"i","o","v","c"}`.
            parse_path_object(value).map_or(KeyframeValue::Scalar(0.0), KeyframeValue::Path)
        }
        serde_json::Value::Array(arr) => {
            // Animated bezier path value: `"s": [{"i","o","v","c"}]`.
            if let Some(first) = arr.first()
                && first.is_object()
            {
                return parse_path_object(first)
                    .map_or(KeyframeValue::Scalar(0.0), KeyframeValue::Path);
            }
            let values: Vec<Scalar> = arr
                .iter()
                .filter_map(|v| v.as_f64().map(scalar_from_f64))
                .collect();
            parse_keyframe_value(&values)
        }
        _ => KeyframeValue::Scalar(0.0),
    }
}

/// Parse a bezier path object (`{"i":[[x,y],...],"o":[[x,y],...],"v":[[x,y],...],"c":bool}`)
/// into a [`PathData`]. `i`/`o` are tangent offsets *relative* to the
/// corresponding vertex in `v`, matching the Lottie/Bodymovin convention.
fn parse_path_object(value: &serde_json::Value) -> Option<PathData> {
    let obj = value.as_object()?;

    // Each entry stays `None` when malformed so that the three parallel
    // arrays keep their indices aligned.
    let get_points = |key: &str| -> Vec<Option<[Scalar; 2]>> {
        obj.get(key)
            .and_then(|v| v.as_array())
            .map(|arr| {
                arr.iter()
                    .map(|p| {
                        let pa = p.as_array()?;
                        let x = scalar_from_f64(pa.first()?.as_f64()?);
                        let y = scalar_from_f64(pa.get(1)?.as_f64()?);
                        Some([x, y])
                    })
                    .collect()
            })
            .unwrap_or_default()
    };

    let raw_vertices = get_points("v");
    let raw_in = get_points("i");
    let raw_out = get_points("o");

    let mut data = PathData {
        vertices: Vec::with_capacity(raw_vertices.len()),
        in_tangents: Vec::with_capacity(raw_vertices.len()),
        out_tangents: Vec::with_capacity(raw_vertices.len()),
        closed: obj
            .get("c")
            .and_then(serde_json::Value::as_bool)
            .unwrap_or(false),
    };

    // A malformed vertex is dropped together with its tangents; a malformed
    // or missing tangent reads as zero.
    for (index, vertex) in raw_vertices.iter().enumerate() {
        let Some(vertex) = vertex else {
            continue;
        };
        data.vertices.push(*vertex);
        data.in_tangents
            .push(raw_in.get(index).copied().flatten().unwrap_or([0.0, 0.0]));
        data.out_tangents
            .push(raw_out.get(index).copied().flatten().unwrap_or([0.0, 0.0]));
    }

    Some(data)
}

#[cfg(test)]
#[allow(
    clippy::float_cmp,
    reason = "tests assert exact keyframe/interpolation output values, not tolerances"
)]
mod tests {
    use super::*;

    #[test]
    fn test_linear_easing() {
        let easing = Easing::Linear;
        assert_eq!(easing.evaluate(0.0), 0.0);
        assert_eq!(easing.evaluate(0.5), 0.5);
        assert_eq!(easing.evaluate(1.0), 1.0);
    }

    #[test]
    fn test_hold_easing() {
        let easing = Easing::Hold;
        assert_eq!(easing.evaluate(0.0), 0.0);
        assert_eq!(easing.evaluate(0.5), 0.0);
        assert_eq!(easing.evaluate(1.0), 0.0);
    }

    #[test]
    fn test_add_keyframe_with_nan_time_does_not_panic() {
        let mut prop = AnimatedProperty::new();
        prop.add_keyframe(Keyframe::new(1.0, KeyframeValue::Scalar(1.0)));
        prop.add_keyframe(Keyframe::new(f32::NAN, KeyframeValue::Scalar(2.0)));
        prop.add_keyframe(Keyframe::new(0.5, KeyframeValue::Scalar(3.0)));

        // Should not panic despite the NaN keyframe time.
        assert_eq!(prop.keyframes.len(), 3);
    }

    /// The bracketing search must pick the same keyframes as a scan of
    /// every keyframe (the pre-binary-search behaviour), including on exact
    /// hits, duplicate times, both ends of the timeline and NaN frames.
    #[test]
    fn test_surrounding_keyframes_matches_linear_scan() {
        fn linear_scan(keyframes: &[Keyframe], frame: Scalar) -> (usize, usize) {
            let (mut prev, mut next) = (0, 0);
            for (i, kf) in keyframes.iter().enumerate() {
                if kf.time <= frame {
                    prev = i;
                }
                next = i;
                if kf.time >= frame {
                    break;
                }
            }
            (prev, next)
        }

        let mut prop = AnimatedProperty::new();
        for (value, time) in [0.0, 2.0, 2.0, 2.0, 5.0, 7.5, 7.5, 10.0]
            .into_iter()
            .enumerate()
        {
            let value = Scalar::from(u8::try_from(value).unwrap());
            prop.add_keyframe(Keyframe::new(time, KeyframeValue::Scalar(value)));
        }
        let frames = (-4_i16..=48).map(|q| Scalar::from(q) * 0.25).chain([
            f32::NAN,
            f32::INFINITY,
            f32::NEG_INFINITY,
        ]);
        for frame in frames {
            assert_eq!(
                prop.surrounding_keyframes(frame),
                linear_scan(&prop.keyframes, frame),
                "frame {frame}"
            );
        }
    }

    /// A property with many keyframes still evaluates by binary search:
    /// every query lands on the right segment.
    #[test]
    fn test_value_at_with_many_keyframes() {
        let mut prop = AnimatedProperty::new();
        prop.keyframes = (0..60_000_u16)
            .map(|i| {
                let time = Scalar::from(i);
                Keyframe::new(time, KeyframeValue::Scalar(time * 2.0))
            })
            .collect();
        for frame in [0.0_f32, 0.5, 12_345.5, 59_998.25, 59_999.0, 200_000.0] {
            let expected = frame.min(59_999.0) * 2.0;
            assert_eq!(prop.value_at(frame).as_scalar(), Some(expected));
        }
    }

    #[test]
    fn test_keyframe_interpolation() {
        let mut prop = AnimatedProperty::new();
        prop.add_keyframe(Keyframe::new(0.0, KeyframeValue::Scalar(0.0)));
        prop.add_keyframe(Keyframe::new(10.0, KeyframeValue::Scalar(100.0)));

        let v = prop.value_at(5.0);
        assert_eq!(v.as_scalar(), Some(50.0));
    }

    #[test]
    fn test_vec2_interpolation() {
        let a = KeyframeValue::Vec2([0.0, 0.0]);
        let b = KeyframeValue::Vec2([100.0, 200.0]);

        let result = a.lerp(&b, 0.5);
        assert_eq!(result.as_vec2(), Some([50.0, 100.0]));
    }

    #[test]
    fn test_as_vec2_accepts_vec3() {
        // Bodymovin frequently exports position/anchor as 3-component arrays.
        let v = KeyframeValue::Vec3([10.0, 20.0, 0.0]);
        assert_eq!(v.as_vec2(), Some([10.0, 20.0]));
    }

    #[test]
    fn test_static_bezier_path_value_parses_geometry() {
        use crate::model::AnimatedValue;

        let json =
            r#"{"a":0,"k":{"i":[[0,0],[0,0]],"o":[[0,0],[0,0]],"v":[[0,0],[10,10]],"c":false}}"#;
        let av: AnimatedValue = serde_json::from_str(json).unwrap();
        let prop = AnimatedProperty::from_lottie(&av);
        match prop.value_at(0.0) {
            KeyframeValue::Path(p) => {
                assert_eq!(p.vertices, vec![[0.0, 0.0], [10.0, 10.0]]);
                assert!(!p.closed);
            }
            other => panic!("expected Path, got {other:?}"),
        }
    }

    #[test]
    fn test_animated_bezier_path_keyframes_interpolate() {
        use crate::model::AnimatedValue;

        let json = r#"{"a":1,"k":[
            {"t":0,"s":[{"i":[[0,0]],"o":[[0,0]],"v":[[0,0]],"c":false}]},
            {"t":10,"s":[{"i":[[0,0]],"o":[[0,0]],"v":[[100,100]],"c":false}]}
        ]}"#;
        let av: AnimatedValue = serde_json::from_str(json).unwrap();
        let prop = AnimatedProperty::from_lottie(&av);

        match prop.value_at(5.0) {
            KeyframeValue::Path(p) => {
                assert_eq!(p.vertices[0], [50.0, 50.0]);
            }
            other => panic!("expected Path, got {other:?}"),
        }
    }

    #[test]
    fn test_spatial_bezier_ti_to_bulges_off_the_straight_line() {
        use crate::model::AnimatedValue;

        // Position keyframes with "to"/"ti" spatial tangents that bow the
        // motion path upward (negative y) away from the straight line
        // between (0,0) and (100,0). A plain linear lerp at the midpoint
        // would land on y=0; the spatial bezier should not.
        let json = r#"{"a":1,"k":[
            {"t":0,"s":[0,0],"to":[20,-40],"ti":[-20,-40]},
            {"t":10,"s":[100,0]}
        ]}"#;
        let av: AnimatedValue = serde_json::from_str(json).unwrap();
        let prop = AnimatedProperty::from_lottie(&av);

        let mid = prop.value_at(5.0).as_vec2().unwrap();
        assert!(
            mid[1] < -1.0,
            "expected the midpoint to bow away from the straight line, got {mid:?}"
        );

        // Endpoints are still exact.
        let start = prop.value_at(0.0).as_vec2().unwrap();
        let end = prop.value_at(10.0).as_vec2().unwrap();
        assert!((start[0] - 0.0).abs() < 1e-6 && (start[1] - 0.0).abs() < 1e-6);
        assert!((end[0] - 100.0).abs() < 1e-6 && (end[1] - 0.0).abs() < 1e-6);
    }

    /// Both spatial tangents of a segment live on its START keyframe: `to`
    /// relative to that keyframe's value, `ti` relative to the next one's.
    /// Tangents on the following keyframe belong to the following segment.
    #[test]
    fn test_spatial_tangents_are_read_from_the_segment_start_keyframe() {
        use crate::model::AnimatedValue;

        let parse = |json: &str| -> AnimatedProperty {
            let av: AnimatedValue = serde_json::from_str(json).unwrap();
            AnimatedProperty::from_lottie(&av)
        };

        // Symmetric arc (0,0) (0,-60) (100,-60) (100,0): by symmetry the
        // half-way point is the curve's t = 0.5, i.e. (50, -45).
        let arc = parse(
            r#"{"a":1,"k":[
                {"t":0,"s":[0,0],"to":[0,-60],"ti":[0,-60]},
                {"t":10,"s":[100,0]}]}"#,
        );
        let mid = arc.value_at(5.0).as_vec2().unwrap();
        assert!((mid[0] - 50.0).abs() < 0.5, "got {mid:?}");
        assert!((mid[1] + 45.0).abs() < 0.5, "got {mid:?}");

        // Only `ti` present on the start keyframe: still a curve.
        let in_tangent_only = parse(
            r#"{"a":1,"k":[
                {"t":0,"s":[0,0],"ti":[0,-60]},
                {"t":10,"s":[100,0]}]}"#,
        );
        let mid = in_tangent_only.value_at(5.0).as_vec2().unwrap();
        assert!(mid[1] < -10.0, "ti alone must bend the path, got {mid:?}");

        // Only `to` present.
        let out_tangent_only = parse(
            r#"{"a":1,"k":[
                {"t":0,"s":[0,0],"to":[0,-60]},
                {"t":10,"s":[100,0]}]}"#,
        );
        let mid = out_tangent_only.value_at(5.0).as_vec2().unwrap();
        assert!(mid[1] < -10.0, "to alone must bend the path, got {mid:?}");

        // Tangents on the END keyframe describe the next segment (there is
        // none here), so this segment is a straight line.
        let end_only = parse(
            r#"{"a":1,"k":[
                {"t":0,"s":[0,0]},
                {"t":10,"s":[100,0],"to":[0,-60],"ti":[0,-60]}]}"#,
        );
        assert_eq!(end_only.value_at(5.0).as_vec2(), Some([50.0, 0.0]));

        // Three keyframes: each segment uses its own start keyframe's pair.
        // The first segment is straight, the second is the arc.
        let chain = parse(
            r#"{"a":1,"k":[
                {"t":0,"s":[-100,0]},
                {"t":10,"s":[0,0],"to":[0,-60],"ti":[0,-60]},
                {"t":20,"s":[100,0]}]}"#,
        );
        assert_eq!(chain.value_at(5.0).as_vec2(), Some([-50.0, 0.0]));
        let mid = chain.value_at(15.0).as_vec2().unwrap();
        assert!((mid[0] - 50.0).abs() < 0.5, "got {mid:?}");
        assert!((mid[1] + 45.0).abs() < 0.5, "got {mid:?}");
    }

    #[test]
    fn test_spatial_bezier_applies_to_vec3_positions() {
        use crate::model::AnimatedValue;

        // Bodymovin's dominant export format uses 3-component position
        // arrays (z = 0 for 2D layers); ti/to must not be inert for them.
        // Same geometry as the Vec2 test: the motion path bows upward
        // (negative y) away from the straight line.
        let json = r#"{"a":1,"k":[
            {"t":0,"s":[0,0,0],"to":[20,-40,0],"ti":[-20,-40,0]},
            {"t":10,"s":[100,0,0]}
        ]}"#;
        let av: AnimatedValue = serde_json::from_str(json).unwrap();
        let prop = AnimatedProperty::from_lottie(&av);

        let mid = prop.value_at(5.0);
        // Value type stays Vec3 (z lerps linearly).
        let v3 = match &mid {
            KeyframeValue::Vec3(v) => *v,
            other => panic!("expected Vec3, got {other:?}"),
        };
        assert!(
            v3[1] < -1.0,
            "expected the Vec3 midpoint to bow away from the straight line, got {v3:?}"
        );
        assert!((v3[2] - 0.0).abs() < 1e-6);

        let start = prop.value_at(0.0).as_vec2().unwrap();
        let end = prop.value_at(10.0).as_vec2().unwrap();
        assert!((start[0] - 0.0).abs() < 1e-6 && (start[1] - 0.0).abs() < 1e-6);
        assert!((end[0] - 100.0).abs() < 1e-6 && (end[1] - 0.0).abs() < 1e-6);
    }

    #[test]
    fn test_no_spatial_tangents_falls_back_to_linear_lerp() {
        use crate::model::AnimatedValue;

        let json = r#"{"a":1,"k":[
            {"t":0,"s":[0,0]},
            {"t":10,"s":[100,200]}
        ]}"#;
        let av: AnimatedValue = serde_json::from_str(json).unwrap();
        let prop = AnimatedProperty::from_lottie(&av);

        let mid = prop.value_at(5.0).as_vec2().unwrap();
        assert_eq!(mid, [50.0, 100.0]);
    }

    #[test]
    fn test_trailing_time_only_keyframe_inherits_previous_value() {
        use crate::model::AnimatedValue;

        // Final keyframe has only "t" (no "s"/"e") - it should just mark an
        // end time and hold the previous keyframe's value.
        let json = r#"{"a":1,"k":[
            {"t":0,"s":[0]},
            {"t":10,"s":[100]},
            {"t":20}
        ]}"#;
        let av: AnimatedValue = serde_json::from_str(json).unwrap();
        let prop = AnimatedProperty::from_lottie(&av);

        assert_eq!(prop.value_at(15.0).as_scalar(), Some(100.0));
        assert_eq!(prop.value_at(20.0).as_scalar(), Some(100.0));
    }

    #[test]
    fn test_full_influence_easing_is_monotonic_near_midpoint() {
        // AE "100% influence" easing: cubic-bezier(1, 0, 0, 1). Plain
        // Newton iteration diverges just off the midpoint, where the x
        // derivative vanishes.
        let easing = Easing::Bezier {
            out_x: 1.0,
            out_y: 0.0,
            in_x: 0.0,
            in_y: 1.0,
        };

        // x(t) = 3t(1-t)^2 + t^3 = 0.49 at t ~= 0.3643; y(t) = 3(1-t)t^2 + t^3.
        let v = easing.evaluate(0.49);
        assert!((v - 0.3015).abs() < 0.01, "got {v}");

        let mut prev = 0.0;
        for i in 0..=200u8 {
            let x = Scalar::from(i) / 200.0;
            let y = easing.evaluate(x);
            assert!(
                y >= prev - 1e-3,
                "easing went backwards at x={x}: {y} < {prev}"
            );
            prev = y;
        }
        assert!((easing.evaluate(1.0) - 1.0).abs() < 1e-3);
    }

    #[test]
    fn test_legacy_end_values_close_the_last_segment() {
        use crate::model::AnimatedValue;

        // Legacy format: each keyframe has "s" and "e"; the final keyframe
        // has only "t" and must take the previous keyframe's END value.
        let json = r#"{"a":1,"k":[
            {"t":0,"s":[0],"e":[50]},
            {"t":10,"s":[50],"e":[100]},
            {"t":20}
        ]}"#;
        let av: AnimatedValue = serde_json::from_str(json).unwrap();
        let prop = AnimatedProperty::from_lottie(&av);

        assert_eq!(prop.value_at(5.0).as_scalar(), Some(25.0));
        assert_eq!(prop.value_at(15.0).as_scalar(), Some(75.0));
        assert_eq!(prop.value_at(20.0).as_scalar(), Some(100.0));
    }

    #[test]
    fn test_unsorted_keyframes_are_sorted_on_load() {
        use crate::model::AnimatedValue;

        let json = r#"{"a":1,"k":[
            {"t":10,"s":[100]},
            {"t":0,"s":[0]}
        ]}"#;
        let av: AnimatedValue = serde_json::from_str(json).unwrap();
        let prop = AnimatedProperty::from_lottie(&av);
        assert_eq!(prop.value_at(5.0).as_scalar(), Some(50.0));
    }

    #[test]
    fn test_malformed_path_points_keep_tangents_aligned() {
        use crate::model::AnimatedValue;

        // The first in-tangent is malformed. It must read as zero rather
        // than shifting the remaining tangents down by one index; the
        // malformed middle vertex is dropped with its own tangents.
        let json = r#"{"a":0,"k":{
            "v":[[0,0],["bad",1],[20,0]],
            "i":[[],[1,1],[3,4]],
            "o":[[5,6],[2,2],[7,8]],
            "c":false}}"#;
        let av: AnimatedValue = serde_json::from_str(json).unwrap();
        let prop = AnimatedProperty::from_lottie(&av);
        match prop.value_at(0.0) {
            KeyframeValue::Path(p) => {
                assert_eq!(p.vertices, vec![[0.0, 0.0], [20.0, 0.0]]);
                assert_eq!(p.in_tangents, vec![[0.0, 0.0], [3.0, 4.0]]);
                assert_eq!(p.out_tangents, vec![[5.0, 6.0], [7.0, 8.0]]);
            }
            other => panic!("expected Path, got {other:?}"),
        }
    }

    #[test]
    fn test_path_interpolation() {
        let a = PathData {
            vertices: vec![[0.0, 0.0], [10.0, 10.0]],
            in_tangents: vec![],
            out_tangents: vec![],
            closed: false,
        };
        let b = PathData {
            vertices: vec![[100.0, 100.0], [110.0, 110.0]],
            in_tangents: vec![],
            out_tangents: vec![],
            closed: false,
        };

        let result = a.lerp(&b, 0.5);
        assert_eq!(result.vertices[0], [50.0, 50.0]);
    }

    /// Components of a multi-dimensional value ease independently when the
    /// keyframe's tangents carry one entry per component.
    #[test]
    fn test_per_component_easing() {
        let json = r#"{"a":1,"k":[
            {"t":0,"s":[0,0,100],
             "o":{"x":[0.167,0.9,0.167],"y":[0.167,0,0.167]},
             "i":{"x":[0.833,1,0.833],"y":[0.833,0.1,0.833]}},
            {"t":10,"s":[100,100,100]}]}"#;
        let value: AnimatedValue = serde_json::from_str(json).unwrap();
        let prop = AnimatedProperty::from_lottie(&value);
        assert_eq!(prop.keyframes[0].easing_per_component.len(), 3);

        let mid = prop.value_at(5.0).as_vec3().unwrap();
        let linear = Easing::Bezier {
            out_x: 0.167,
            out_y: 0.167,
            in_x: 0.833,
            in_y: 0.833,
        };
        let late = Easing::Bezier {
            out_x: 0.9,
            out_y: 0.0,
            in_x: 1.0,
            in_y: 0.1,
        };
        let (want_x, want_y) = (100.0 * linear.evaluate(0.5), 100.0 * late.evaluate(0.5));
        assert!((mid[0] - want_x).abs() < 1e-3);
        assert!((mid[1] - want_y).abs() < 1e-3);
        assert!((mid[0] - 50.0).abs() < 1.0, "x is linear: {}", mid[0]);
        assert!(mid[1] < 10.0, "y starts late: {}", mid[1]);
        assert_eq!(mid[2], 100.0);
        // Endpoints are exact for every component.
        assert_eq!(prop.value_at(0.0).as_vec3().unwrap(), [0.0, 0.0, 100.0]);
        assert_eq!(
            prop.value_at(10.0).as_vec3().unwrap(),
            [100.0, 100.0, 100.0]
        );

        // Identical (or single) components need no per-component list.
        let same = r#"{"a":1,"k":[
            {"t":0,"s":[0,0],"o":{"x":[0.3,0.3],"y":[0,0]},"i":{"x":[0.7,0.7],"y":[1,1]}},
            {"t":10,"s":[100,100]}]}"#;
        let value: AnimatedValue = serde_json::from_str(same).unwrap();
        let prop = AnimatedProperty::from_lottie(&value);
        assert_eq!(prop.keyframes[0].easing_per_component, Vec::new());
        let mid = prop.value_at(3.0).as_vec2().unwrap();
        assert_eq!(mid[0], mid[1]);

        // A spatial motion path is walked by arc length with the first
        // component's easing; the extra components do not bend it.
        let spatial = r#"{"a":1,"k":[
            {"t":0,"s":[0,0],"to":[0,50],"ti":[0,50],
             "o":{"x":[0.167,0.9],"y":[0.167,0]},"i":{"x":[0.833,1],"y":[0.833,0.1]}},
            {"t":10,"s":[100,0]}]}"#;
        let value: AnimatedValue = serde_json::from_str(spatial).unwrap();
        let prop = AnimatedProperty::from_lottie(&value);
        let mid = prop.value_at(5.0).as_vec2().unwrap();
        assert!((mid[0] - 50.0).abs() < 1.0, "midpoint of the arc: {mid:?}");
        assert!(mid[1] > 20.0, "on the curved path: {mid:?}");
    }

    #[test]
    fn test_path_data_reversed() {
        let data = PathData {
            vertices: vec![[0.0, 0.0], [10.0, 0.0], [10.0, 10.0]],
            in_tangents: vec![[1.0, 1.0], [2.0, 2.0], [3.0, 3.0]],
            out_tangents: vec![[4.0, 4.0], [5.0, 5.0]],
            closed: true,
        };
        let reversed = data.reversed();
        assert_eq!(
            reversed.vertices,
            vec![[10.0, 10.0], [10.0, 0.0], [0.0, 0.0]]
        );
        assert_eq!(
            reversed.in_tangents,
            vec![[0.0, 0.0], [5.0, 5.0], [4.0, 4.0]]
        );
        assert_eq!(
            reversed.out_tangents,
            vec![[3.0, 3.0], [2.0, 2.0], [1.0, 1.0]]
        );
        assert!(reversed.closed);
        assert_eq!(reversed.reversed().vertices, data.vertices);
    }
}
