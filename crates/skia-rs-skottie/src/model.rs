//! Lottie JSON data model.
//!
//! This module defines the data structures that map to the Lottie/Bodymovin
//! JSON format. These are deserialized from JSON and then converted to
//! internal animation structures.

use serde::{Deserialize, Serialize};
use skia_rs_core::Scalar;

/// Deserialize a Lottie flag that exporters write either as a JSON boolean
/// (`true`/`false`) or as a `0`/`1` number (Bodymovin writes `"td": 1`).
/// `null` and any other JSON type read as `false`.
fn deserialize_flag<'de, D>(deserializer: D) -> Result<bool, D::Error>
where
    D: serde::Deserializer<'de>,
{
    Ok(match serde_json::Value::deserialize(deserializer)? {
        serde_json::Value::Bool(b) => b,
        serde_json::Value::Number(n) => n.as_f64().is_some_and(|v| v != 0.0),
        _ => false,
    })
}

/// Read a JSON value as an `i32`: integers, floats (`1.0`, rounded) and
/// booleans (`0`/`1`) are accepted; anything else, including values outside
/// the `i32` range, is `None`.
fn int_from_value(value: &serde_json::Value) -> Option<i32> {
    match value {
        serde_json::Value::Bool(b) => Some(i32::from(*b)),
        serde_json::Value::Number(n) => n.as_i64().map_or_else(
            || {
                let rounded = n.as_f64()?.round();
                let in_range = rounded >= f64::from(i32::MIN) && rounded <= f64::from(i32::MAX);
                #[allow(
                    clippy::cast_possible_truncation,
                    reason = "the value was rounded and range-checked on the line above"
                )]
                in_range.then_some(rounded as i32)
            },
            |v| i32::try_from(v).ok(),
        ),
        _ => None,
    }
}

/// Deserialize a required integer, tolerating the float (`4.0`) and boolean
/// spellings some exporters use.
fn deserialize_int<'de, D>(deserializer: D) -> Result<i32, D::Error>
where
    D: serde::Deserializer<'de>,
{
    let value = serde_json::Value::deserialize(deserializer)?;
    int_from_value(&value)
        .ok_or_else(|| serde::de::Error::custom(format!("expected an integer, found {value}")))
}

/// Deserialize an optional integer leniently: a value of the wrong JSON
/// type reads as `None` instead of failing the document.
fn lenient_int<'de, D>(deserializer: D) -> Result<Option<i32>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    Ok(int_from_value(&serde_json::Value::deserialize(
        deserializer,
    )?))
}

/// Like [`lenient_int`], for integer fields that default to `0`.
fn lenient_int_or_zero<'de, D>(deserializer: D) -> Result<i32, D::Error>
where
    D: serde::Deserializer<'de>,
{
    Ok(lenient_int(deserializer)?.unwrap_or(0))
}

/// Deserialize an optional field leniently: a value that does not have the
/// shape of `T` reads as `None` instead of failing the whole document.
///
/// Lottie overloads the same JSON key with different types depending on the
/// item's `"ty"` (e.g. `"ml"` is a number on strokes but an animated
/// property object on offset paths), and the data model is shared across
/// all item types, so a mismatch must never be fatal.
fn lenient<'de, D, T>(deserializer: D) -> Result<Option<T>, D::Error>
where
    D: serde::Deserializer<'de>,
    T: serde::de::DeserializeOwned,
{
    let value = serde_json::Value::deserialize(deserializer)?;
    Ok(T::deserialize(value).ok())
}

/// Like [`lenient`], falling back to `T::default()`.
fn lenient_or_default<'de, D, T>(deserializer: D) -> Result<T, D::Error>
where
    D: serde::Deserializer<'de>,
    T: serde::de::DeserializeOwned + Default,
{
    Ok(lenient(deserializer)?.unwrap_or_default())
}

/// Deserialize the overloaded `"d"` key of a shape item leniently.
///
/// - A number is a drawing direction (`rc`/`el`/`sh`/`sr`); exporters write
///   it as an integer or as a float (`3.0`), and both read as the integer.
/// - An array is a stroke dash pattern (`st`/`gs`). Entries that are not
///   well-formed dash elements (not an object, or without a value `"v"`)
///   are skipped, like malformed entries of a shape item list, and the
///   remaining ones are kept.
/// - Anything else reads as `None`.
fn deserialize_direction_or_dash<'de, D>(
    deserializer: D,
) -> Result<Option<DirectionOrDash>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    Ok(match serde_json::Value::deserialize(deserializer)? {
        serde_json::Value::Array(items) => Some(DirectionOrDash::Dashes(
            items
                .into_iter()
                .filter_map(|item| DashElementModel::deserialize(item).ok())
                .collect(),
        )),
        other => int_from_value(&other).map(DirectionOrDash::Direction),
    })
}

/// Deserialize a list of shape items, skipping (rather than failing on)
/// entries that are not well-formed shape items, such as an entry without a
/// string `"ty"`. A value that is not an array reads as an empty list.
///
/// The list is read element by element as it streams in (see
/// [`LenientShape`]); only each item's own fields are buffered, never its
/// child items, so a document is read in time linear in its size however
/// deeply its groups nest.
fn deserialize_shape_items<'de, D>(deserializer: D) -> Result<Vec<ShapeModel>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    deserializer.deserialize_any(ShapeItemsVisitor)
}

/// Visitor behind [`deserialize_shape_items`]: an array yields its
/// well-formed items, any other value an empty list.
struct ShapeItemsVisitor;

impl<'de> serde::de::Visitor<'de> for ShapeItemsVisitor {
    type Value = Vec<ShapeModel>;

    fn expecting(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str("a list of shape items")
    }

    fn visit_seq<A>(self, mut seq: A) -> Result<Self::Value, A::Error>
    where
        A: serde::de::SeqAccess<'de>,
    {
        let mut items = Vec::new();
        while let Some(LenientShape(item)) = seq.next_element()? {
            items.extend(item);
        }
        Ok(items)
    }

    fn visit_map<A>(self, mut map: A) -> Result<Self::Value, A::Error>
    where
        A: serde::de::MapAccess<'de>,
    {
        while map
            .next_entry::<serde::de::IgnoredAny, serde::de::IgnoredAny>()?
            .is_some()
        {}
        Ok(Vec::new())
    }

    fn visit_some<D>(self, deserializer: D) -> Result<Self::Value, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        deserializer.deserialize_any(self)
    }

    fn visit_bool<E>(self, _: bool) -> Result<Self::Value, E> {
        Ok(Vec::new())
    }

    fn visit_i64<E>(self, _: i64) -> Result<Self::Value, E> {
        Ok(Vec::new())
    }

    fn visit_u64<E>(self, _: u64) -> Result<Self::Value, E> {
        Ok(Vec::new())
    }

    fn visit_f64<E>(self, _: f64) -> Result<Self::Value, E> {
        Ok(Vec::new())
    }

    fn visit_str<E>(self, _: &str) -> Result<Self::Value, E> {
        Ok(Vec::new())
    }

    fn visit_unit<E>(self) -> Result<Self::Value, E> {
        Ok(Vec::new())
    }

    fn visit_none<E>(self) -> Result<Self::Value, E> {
        Ok(Vec::new())
    }
}

/// One element of a shape item list: the item, or `None` when the element
/// is not a well-formed shape item.
///
/// Deciding that needs the element's fields in hand (a malformed field
/// must drop the item, not fail the document), so they are buffered, but
/// its child items (`"it"`) are read straight from the stream by
/// [`deserialize_shape_items`] and attached afterwards. Buffering the whole
/// element instead would copy every nested group's subtree once per
/// enclosing group: quadratic in the nesting depth.
struct LenientShape(Option<ShapeModel>);

impl<'de> Deserialize<'de> for LenientShape {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        deserializer.deserialize_any(LenientShapeVisitor)
    }
}

/// Visitor behind [`LenientShape`].
struct LenientShapeVisitor;

impl<'de> serde::de::Visitor<'de> for LenientShapeVisitor {
    type Value = LenientShape;

    fn expecting(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str("a shape item")
    }

    fn visit_map<A>(self, mut map: A) -> Result<Self::Value, A::Error>
    where
        A: serde::de::MapAccess<'de>,
    {
        /// The child items of a group, read in place.
        struct Items(Vec<ShapeModel>);
        impl<'de> Deserialize<'de> for Items {
            fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
            where
                D: serde::Deserializer<'de>,
            {
                deserialize_shape_items(deserializer).map(Items)
            }
        }

        let mut fields = serde_json::Map::new();
        let mut items = Vec::new();
        while let Some(key) = map.next_key::<String>()? {
            if key == "it" {
                // A repeated key resolves to its last occurrence, as in a
                // generic JSON value.
                items = map.next_value::<Items>()?.0;
            } else {
                fields.insert(key, map.next_value()?);
            }
        }
        Ok(LenientShape(
            ShapeModel::deserialize(serde_json::Value::Object(fields))
                .ok()
                .map(|shape| ShapeModel { items, ..shape }),
        ))
    }

    fn visit_seq<A>(self, mut seq: A) -> Result<Self::Value, A::Error>
    where
        A: serde::de::SeqAccess<'de>,
    {
        while seq.next_element::<serde::de::IgnoredAny>()?.is_some() {}
        Ok(LenientShape(None))
    }

    fn visit_some<D>(self, deserializer: D) -> Result<Self::Value, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        deserializer.deserialize_any(self)
    }

    fn visit_bool<E>(self, _: bool) -> Result<Self::Value, E> {
        Ok(LenientShape(None))
    }

    fn visit_i64<E>(self, _: i64) -> Result<Self::Value, E> {
        Ok(LenientShape(None))
    }

    fn visit_u64<E>(self, _: u64) -> Result<Self::Value, E> {
        Ok(LenientShape(None))
    }

    fn visit_f64<E>(self, _: f64) -> Result<Self::Value, E> {
        Ok(LenientShape(None))
    }

    fn visit_str<E>(self, _: &str) -> Result<Self::Value, E> {
        Ok(LenientShape(None))
    }

    fn visit_unit<E>(self) -> Result<Self::Value, E> {
        Ok(LenientShape(None))
    }

    fn visit_none<E>(self) -> Result<Self::Value, E> {
        Ok(LenientShape(None))
    }
}

/// Root Lottie animation model.
#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct LottieModel {
    /// Lottie format version (optional in the Lottie specification; empty
    /// when absent).
    #[serde(rename = "v", default)]
    pub version: String,
    /// Animation name.
    #[serde(rename = "nm", default)]
    pub name: String,
    /// Frames per second.
    #[serde(rename = "fr")]
    pub frame_rate: Scalar,
    /// In point (first frame).
    #[serde(rename = "ip")]
    pub in_point: Scalar,
    /// Out point (last frame).
    #[serde(rename = "op")]
    pub out_point: Scalar,
    /// Composition width.
    #[serde(rename = "w")]
    pub width: Scalar,
    /// Composition height.
    #[serde(rename = "h")]
    pub height: Scalar,
    /// Layers.
    #[serde(default)]
    pub layers: Vec<LayerModel>,
    /// Assets (precomps, images).
    #[serde(default)]
    pub assets: Vec<AssetModel>,
    /// Fonts.
    #[serde(default, deserialize_with = "lenient")]
    pub fonts: Option<FontList>,
    /// Characters (for text).
    #[serde(default, deserialize_with = "lenient")]
    pub chars: Option<Vec<CharModel>>,
    /// Markers.
    #[serde(default, deserialize_with = "lenient_or_default")]
    pub markers: Vec<MarkerModel>,
}

impl LottieModel {
    /// Get the total number of frames.
    #[must_use]
    pub fn total_frames(&self) -> Scalar {
        self.out_point - self.in_point
    }

    /// Get the duration in seconds.
    #[must_use]
    pub fn duration(&self) -> Scalar {
        self.total_frames() / self.frame_rate
    }
}

/// Layer model from Lottie JSON.
#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct LayerModel {
    /// Layer name.
    #[serde(rename = "nm", default, deserialize_with = "lenient_or_default")]
    pub name: String,
    /// Layer type.
    #[serde(rename = "ty", deserialize_with = "deserialize_int")]
    pub layer_type: i32,
    /// Layer index.
    #[serde(rename = "ind", default, deserialize_with = "lenient_int_or_zero")]
    pub index: i32,
    /// Parent layer index.
    #[serde(rename = "parent", default, deserialize_with = "lenient_int")]
    pub parent: Option<i32>,
    /// In point.
    #[serde(rename = "ip")]
    pub in_point: Scalar,
    /// Out point.
    #[serde(rename = "op")]
    pub out_point: Scalar,
    /// Start time.
    #[serde(rename = "st", default)]
    pub start_time: Scalar,
    /// Transform.
    #[serde(rename = "ks", default)]
    pub transform: Option<TransformModel>,
    /// Auto-orient.
    #[serde(rename = "ao", default, deserialize_with = "lenient_int_or_zero")]
    pub auto_orient: i32,
    /// Blend mode.
    #[serde(rename = "bm", default, deserialize_with = "lenient_int_or_zero")]
    pub blend_mode: i32,
    /// 3D layer.
    #[serde(rename = "ddd", default, deserialize_with = "lenient_int_or_zero")]
    pub is_3d: i32,
    /// Hidden.
    #[serde(rename = "hd", default, deserialize_with = "deserialize_flag")]
    pub hidden: bool,
    /// Shapes (for shape layers).
    #[serde(
        rename = "shapes",
        default,
        deserialize_with = "deserialize_shape_items"
    )]
    pub shapes: Vec<ShapeModel>,
    /// Reference ID (for precomps/images).
    #[serde(rename = "refId", default, deserialize_with = "lenient")]
    pub ref_id: Option<String>,
    /// Solid color (for solid layers).
    #[serde(rename = "sc", default, deserialize_with = "lenient")]
    pub solid_color: Option<String>,
    /// Solid width.
    #[serde(rename = "sw", default, deserialize_with = "lenient")]
    pub solid_width: Option<Scalar>,
    /// Solid height.
    #[serde(rename = "sh", default, deserialize_with = "lenient")]
    pub solid_height: Option<Scalar>,
    /// Text data.
    #[serde(rename = "t", default, deserialize_with = "lenient")]
    pub text: Option<TextDataModel>,
    /// Masks.
    #[serde(rename = "masksProperties", default)]
    pub masks: Vec<MaskModel>,
    /// Track matte type (mode: 1=alpha, 2=alpha inverted, 3=luma, 4=luma
    /// inverted), set on the *consumer* layer.
    #[serde(rename = "tt", default, deserialize_with = "lenient_int")]
    pub track_matte_type: Option<i32>,
    /// Legacy "track matte source" hidden flag, set on the *source* layer
    /// (Lottie < 1.0). Per upstream `Layer.cpp::is_hidden()`, only
    /// consulted when `hd` is absent; the layer is excluded from the main
    /// render list but its content tree is still built and used as a
    /// matte input.
    #[serde(rename = "td", default, deserialize_with = "deserialize_flag")]
    pub track_matte_source_hidden: bool,
    /// Explicit track matte source layer index (`tp`). When absent, the
    /// matte source defaults to the layer immediately preceding this one
    /// in the layers array (legacy assets).
    #[serde(rename = "tp", default, deserialize_with = "lenient_int")]
    pub track_matte_parent: Option<i32>,
    /// Effects.
    #[serde(rename = "ef", default, deserialize_with = "lenient_or_default")]
    pub effects: Vec<EffectModel>,
    /// Time stretch factor (only meaningful for precomp layers; upstream
    /// `Layer.cpp`/`PrecompLayer.cpp` only reads this for precomps).
    #[serde(rename = "sr", default)]
    pub stretch: Option<Scalar>,
    /// Time remap (seconds, animated); only meaningful for precomp layers.
    #[serde(rename = "tm", default)]
    pub time_remap: Option<AnimatedValue>,
    /// Layer width (`w`); for precomp layers this is the clip width of the
    /// nested composition.
    #[serde(rename = "w", default)]
    pub width: Option<Scalar>,
    /// Layer height (`h`); for precomp layers this is the clip height of
    /// the nested composition.
    #[serde(rename = "h", default)]
    pub height: Option<Scalar>,
}

/// Transform model.
#[derive(Debug, Clone, Default, Deserialize, Serialize)]
pub struct TransformModel {
    /// Anchor point.
    #[serde(rename = "a", default)]
    pub anchor: Option<AnimatedValue>,
    /// Position.
    #[serde(rename = "p", default)]
    pub position: Option<AnimatedValue>,
    /// Scale.
    #[serde(rename = "s", default)]
    pub scale: Option<AnimatedValue>,
    /// Rotation.
    #[serde(rename = "r", default)]
    pub rotation: Option<AnimatedValue>,
    /// Z rotation (`rz`). Layers flagged 3D (`"ddd": 1`) store their
    /// in-plane rotation here instead of under `r`; it is used when `r` is
    /// absent, as upstream `TransformAdapter2D` does.
    #[serde(rename = "rz", default)]
    pub rotation_z: Option<AnimatedValue>,
    /// Opacity.
    #[serde(rename = "o", default)]
    pub opacity: Option<AnimatedValue>,
    /// Position X (separated).
    #[serde(rename = "px", default)]
    pub position_x: Option<AnimatedValue>,
    /// Position Y (separated).
    #[serde(rename = "py", default)]
    pub position_y: Option<AnimatedValue>,
    /// Skew.
    #[serde(rename = "sk", default)]
    pub skew: Option<AnimatedValue>,
    /// Skew axis.
    #[serde(rename = "sa", default)]
    pub skew_axis: Option<AnimatedValue>,
}

/// Animated value (can be static or keyframed).
#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(untagged)]
pub enum AnimatedValue {
    /// Keyframed value.
    Animated {
        /// Is animated.
        #[serde(rename = "a", default)]
        animated: i32,
        /// Keyframes.
        #[serde(rename = "k")]
        keyframes: Vec<KeyframeModel>,
    },
    /// Static value (single keyframe).
    Static {
        /// Is animated.
        #[serde(rename = "a", default)]
        animated: i32,
        /// Value.
        #[serde(rename = "k")]
        value: serde_json::Value,
    },
    /// Direct value.
    Direct(serde_json::Value),
}

impl Default for AnimatedValue {
    fn default() -> Self {
        Self::Direct(serde_json::Value::Array(vec![serde_json::Value::Number(
            0.into(),
        )]))
    }
}

/// Keyframe model.
#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct KeyframeModel {
    /// Time.
    #[serde(rename = "t")]
    pub time: Scalar,
    /// Start value. Stored as raw JSON since this can be either a plain
    /// numeric array (scalar/vec2/vec3/color) or a bezier path object
    /// (`{"i","o","v","c"}`, itself wrapped in a single-element array).
    #[serde(rename = "s", default)]
    pub start: Option<serde_json::Value>,
    /// End value (same shape as `start`).
    #[serde(rename = "e", default)]
    pub end: Option<serde_json::Value>,
    /// In tangent (bezier).
    #[serde(rename = "i", default)]
    pub in_tangent: Option<TangentModel>,
    /// Out tangent (bezier).
    #[serde(rename = "o", default)]
    pub out_tangent: Option<TangentModel>,
    /// Hold keyframe.
    #[serde(rename = "h", default, deserialize_with = "lenient_int")]
    pub hold: Option<i32>,
    /// Spatial in-tangent (position properties only) of the motion path
    /// segment that *starts* at this keyframe: the second bezier control
    /// point, relative to the *next* keyframe's value.
    #[serde(rename = "ti", default)]
    pub spatial_in_tangent: Option<Vec<Scalar>>,
    /// Spatial out-tangent (position properties only) of the motion path
    /// segment that starts at this keyframe: the first bezier control
    /// point, relative to *this* keyframe's value.
    #[serde(rename = "to", default)]
    pub spatial_out_tangent: Option<Vec<Scalar>>,
}

/// Tangent model for bezier easing.
#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct TangentModel {
    /// X values.
    pub x: TangentValue,
    /// Y values.
    pub y: TangentValue,
}

/// Tangent value (can be single or array).
#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(untagged)]
pub enum TangentValue {
    /// Single value.
    Single(Scalar),
    /// Array of values.
    Array(Vec<Scalar>),
}

impl TangentValue {
    /// Get the first value.
    #[must_use]
    pub fn first(&self) -> Scalar {
        match self {
            Self::Single(v) => *v,
            Self::Array(arr) => arr.first().copied().unwrap_or(0.0),
        }
    }

    /// Number of components: 1 for a single value, the array length
    /// otherwise.
    #[must_use]
    pub const fn len(&self) -> usize {
        match self {
            Self::Single(_) => 1,
            Self::Array(arr) => arr.len(),
        }
    }

    /// Whether this is an empty array.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// The value for component `index`: a single value applies to every
    /// component, and an array repeats its last entry (0 when empty).
    #[must_use]
    pub fn component(&self, index: usize) -> Scalar {
        match self {
            Self::Single(v) => *v,
            Self::Array(arr) => arr
                .get(index)
                .or_else(|| arr.last())
                .copied()
                .unwrap_or(0.0),
        }
    }
}

/// Shape model.
#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct ShapeModel {
    /// Shape type.
    #[serde(rename = "ty")]
    pub shape_type: String,
    /// Shape name.
    #[serde(rename = "nm", default, deserialize_with = "lenient_or_default")]
    pub name: String,
    /// Hidden.
    #[serde(rename = "hd", default, deserialize_with = "deserialize_flag")]
    pub hidden: bool,
    /// Match name.
    #[serde(rename = "mn", default, deserialize_with = "lenient")]
    pub match_name: Option<String>,
    /// Items (for groups).
    #[serde(rename = "it", default, deserialize_with = "deserialize_shape_items")]
    pub items: Vec<Self>,
    /// Path data (for paths).
    #[serde(rename = "ks", default)]
    pub path: Option<AnimatedValue>,
    /// Size (for rect/ellipse).
    #[serde(rename = "s", default)]
    pub size: Option<AnimatedValue>,
    /// Position.
    #[serde(rename = "p", default)]
    pub position: Option<AnimatedValue>,
    /// Roundness.
    #[serde(rename = "r", default)]
    pub roundness: Option<AnimatedValue>,
    /// Color.
    #[serde(rename = "c", default)]
    pub color: Option<AnimatedValue>,
    /// Opacity.
    #[serde(rename = "o", default)]
    pub opacity: Option<AnimatedValue>,
    /// Stroke width.
    #[serde(rename = "w", default)]
    pub stroke_width: Option<AnimatedValue>,
    /// Line cap.
    #[serde(rename = "lc", default, deserialize_with = "lenient_int")]
    pub line_cap: Option<i32>,
    /// Line join.
    #[serde(rename = "lj", default, deserialize_with = "lenient_int")]
    pub line_join: Option<i32>,
    /// Miter limit of a stroke (a plain number). Offset paths (`"op"`)
    /// reuse the key for an animated property object, which reads as
    /// `None` here.
    #[serde(rename = "ml", default, deserialize_with = "lenient")]
    pub miter_limit: Option<Scalar>,
    /// Gradient type.
    #[serde(rename = "t", default, deserialize_with = "lenient_int")]
    pub gradient_type: Option<i32>,
    /// Gradient start point under the non-standard `sp` key. Lottie itself
    /// stores the gradient start point under `s` (see `size`); this field
    /// is only kept as a fallback.
    #[serde(rename = "sp", default)]
    pub gradient_start: Option<AnimatedValue>,
    /// Gradient end point under the non-standard `ep` key. Lottie itself
    /// stores the gradient end point under `e` (see `trim_end`); this field
    /// is only kept as a fallback.
    #[serde(rename = "ep", default)]
    pub gradient_end: Option<AnimatedValue>,
    /// Gradient colors.
    #[serde(rename = "g", default, deserialize_with = "lenient")]
    pub gradient_colors: Option<GradientColorsModel>,
    /// Transform.
    #[serde(rename = "a", default)]
    pub transform: Option<AnimatedValue>,
    /// Points (for polystar).
    #[serde(rename = "pt", default)]
    pub points: Option<AnimatedValue>,
    /// Outer radius (for polystar).
    #[serde(rename = "or", default)]
    pub outer_radius: Option<AnimatedValue>,
    /// Inner radius (for polystar).
    #[serde(rename = "ir", default)]
    pub inner_radius: Option<AnimatedValue>,
    /// Star type (1=star, 2=polygon).
    #[serde(rename = "sy", default, deserialize_with = "lenient_int")]
    pub star_type: Option<i32>,
    /// Trim end (0-100%); trim start reuses `size` ("s"), trim offset
    /// (degrees) reuses `opacity` ("o") — Lottie overloads those keys
    /// per shape type, same as upstream `skjson` object access.
    #[serde(rename = "e", default)]
    pub trim_end: Option<AnimatedValue>,
    /// Multiple shapes mode.
    #[serde(rename = "m", default, deserialize_with = "lenient_int")]
    pub trim_mode: Option<i32>,
    /// Direction (`rc`/`el`/`sh`/`sr`) or dash array (`st`/`gs`) — same
    /// JSON key ("d") is overloaded by shape type in the Lottie format.
    #[serde(
        rename = "d",
        default,
        deserialize_with = "deserialize_direction_or_dash"
    )]
    pub direction: Option<DirectionOrDash>,
    /// Skew (degrees); only meaningful for group transform ("tr") items.
    #[serde(rename = "sk", default)]
    pub skew: Option<AnimatedValue>,
    /// Skew axis (degrees); only meaningful for group transform ("tr") items.
    #[serde(rename = "sa", default)]
    pub skew_axis: Option<AnimatedValue>,
    /// Gradient highlight length (radial gradients, "h").
    #[serde(rename = "h", default)]
    pub gradient_highlight_length: Option<AnimatedValue>,
    /// Legacy (Bodymovin 4.x) "closed" flag of a path (`sh`) item, written
    /// on the shape item itself instead of as `"c"` inside the path value.
    #[serde(rename = "closed", default, deserialize_with = "deserialize_flag")]
    pub closed: bool,
    /// Inner roundness of a star (`sr`), in percent ("is").
    #[serde(rename = "is", default)]
    pub inner_roundness: Option<AnimatedValue>,
    /// Outer roundness of a polystar (`sr`), in percent ("os").
    #[serde(rename = "os", default)]
    pub outer_roundness: Option<AnimatedValue>,
}

/// Either a shape direction (`rc`/`el`/`sh`/`sr`) or a stroke dash array
/// (`st`/`gs`) — Lottie overloads the `"d"` JSON key by shape type.
#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(untagged)]
pub enum DirectionOrDash {
    /// Dash array: N intervals followed by a trailing offset element.
    Dashes(Vec<DashElementModel>),
    /// Path direction (1 = normal/CW, 3 = reversed/CCW).
    Direction(i32),
}

impl DirectionOrDash {
    /// Get as a direction value, if this is a direction.
    #[must_use]
    pub const fn as_direction(&self) -> Option<i32> {
        match self {
            Self::Direction(d) => Some(*d),
            Self::Dashes(_) => None,
        }
    }

    /// Get as a dash array, if this is a dash array.
    #[must_use]
    pub fn as_dashes(&self) -> Option<&[DashElementModel]> {
        match self {
            Self::Dashes(d) => Some(d),
            Self::Direction(_) => None,
        }
    }
}

/// A single dash array element (`{"n","nm","v"}`).
#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct DashElementModel {
    /// Element kind (unused by us — position determines meaning).
    #[serde(rename = "n", default)]
    pub kind: String,
    /// Name.
    #[serde(rename = "nm", default)]
    pub name: String,
    /// Value.
    #[serde(rename = "v")]
    pub value: AnimatedValue,
}

/// Gradient colors model.
#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct GradientColorsModel {
    /// Number of colors.
    #[serde(rename = "p", deserialize_with = "deserialize_int")]
    pub count: i32,
    /// Color values.
    #[serde(rename = "k")]
    pub colors: AnimatedValue,
}

/// Mask model.
#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct MaskModel {
    /// Mask mode.
    #[serde(rename = "mode")]
    pub mode: String,
    /// Mask path.
    #[serde(rename = "pt")]
    pub path: AnimatedValue,
    /// Mask opacity.
    #[serde(rename = "o")]
    pub opacity: AnimatedValue,
    /// Inverted.
    #[serde(rename = "inv", default, deserialize_with = "deserialize_flag")]
    pub inverted: bool,
    /// Mask expansion.
    #[serde(rename = "x", default)]
    pub expansion: Option<AnimatedValue>,
}

/// Asset model (precomp or image).
#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct AssetModel {
    /// Asset ID.
    pub id: String,
    /// Layers (for precomps).
    #[serde(default)]
    pub layers: Vec<LayerModel>,
    /// Width (for images/precomps).
    #[serde(rename = "w", default)]
    pub width: Option<Scalar>,
    /// Height (for images/precomps).
    #[serde(rename = "h", default)]
    pub height: Option<Scalar>,
    /// Image path.
    #[serde(rename = "u", default)]
    pub path: Option<String>,
    /// Image filename.
    #[serde(rename = "p", default)]
    pub filename: Option<String>,
    /// Embedded image data (base64).
    #[serde(rename = "e", default)]
    pub embedded: Option<i32>,
}

/// Font list.
#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct FontList {
    /// Fonts.
    pub list: Vec<FontModel>,
}

/// Font model.
#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct FontModel {
    /// Font family.
    #[serde(rename = "fFamily")]
    pub family: String,
    /// Font name.
    #[serde(rename = "fName")]
    pub name: String,
    /// Font style.
    #[serde(rename = "fStyle")]
    pub style: String,
    /// Font path.
    #[serde(rename = "fPath", default)]
    pub path: Option<String>,
    /// Font weight.
    #[serde(rename = "fWeight", default)]
    pub weight: Option<String>,
}

/// Character model (for text).
#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct CharModel {
    /// Character.
    pub ch: String,
    /// Font family.
    #[serde(rename = "fFamily")]
    pub family: String,
    /// Font size.
    pub size: Scalar,
    /// Font style.
    pub style: String,
    /// Width.
    pub w: Scalar,
    /// Shape data.
    #[serde(default)]
    pub data: Option<CharDataModel>,
}

/// Character data.
#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct CharDataModel {
    /// Shapes.
    #[serde(default, deserialize_with = "deserialize_shape_items")]
    pub shapes: Vec<ShapeModel>,
}

/// Text data model.
#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct TextDataModel {
    /// Document keyframes.
    #[serde(rename = "d")]
    pub document: TextDocumentModel,
}

/// Text document.
#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct TextDocumentModel {
    /// Keyframes.
    #[serde(rename = "k")]
    pub keyframes: Vec<TextDocumentKeyframe>,
}

/// Text document keyframe.
#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct TextDocumentKeyframe {
    /// Start time.
    #[serde(rename = "s")]
    pub data: TextDocumentData,
    /// Time.
    #[serde(rename = "t", default)]
    pub time: Scalar,
}

/// Text document data.
#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct TextDocumentData {
    /// Text.
    #[serde(rename = "t")]
    pub text: String,
    /// Font size.
    #[serde(rename = "s")]
    pub size: Scalar,
    /// Font family.
    #[serde(rename = "f")]
    pub font: String,
    /// Fill color.
    #[serde(rename = "fc", default)]
    pub fill_color: Option<Vec<Scalar>>,
    /// Stroke color.
    #[serde(rename = "sc", default)]
    pub stroke_color: Option<Vec<Scalar>>,
    /// Stroke width.
    #[serde(rename = "sw", default)]
    pub stroke_width: Option<Scalar>,
    /// Justification.
    #[serde(rename = "j", default)]
    pub justify: Option<i32>,
    /// Tracking.
    #[serde(rename = "tr", default)]
    pub tracking: Option<Scalar>,
    /// Line height.
    #[serde(rename = "lh", default)]
    pub line_height: Option<Scalar>,
}

/// Marker model.
#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct MarkerModel {
    /// Comment.
    #[serde(rename = "cm")]
    pub comment: String,
    /// Time.
    #[serde(rename = "tm")]
    pub time: Scalar,
    /// Duration.
    #[serde(rename = "dr")]
    pub duration: Scalar,
}

/// Effect model.
#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct EffectModel {
    /// Effect type.
    #[serde(rename = "ty")]
    pub effect_type: i32,
    /// Effect name.
    #[serde(rename = "nm", default)]
    pub name: String,
    /// Effect values.
    #[serde(rename = "ef", default)]
    pub values: Vec<EffectValueModel>,
}

/// Effect value.
#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct EffectValueModel {
    /// Value type.
    #[serde(rename = "ty")]
    pub value_type: i32,
    /// Name.
    #[serde(rename = "nm", default)]
    pub name: String,
    /// Value.
    #[serde(rename = "v", default)]
    pub value: Option<AnimatedValue>,
}

#[cfg(test)]
#[allow(
    clippy::float_cmp,
    reason = "tests assert exact keyframe/interpolation output values, not tolerances"
)]
mod tests {
    use super::*;

    #[test]
    fn test_parse_basic_lottie() {
        let json = r#"{
            "v": "5.5.7",
            "nm": "Test",
            "fr": 30,
            "ip": 0,
            "op": 60,
            "w": 100,
            "h": 100,
            "layers": []
        }"#;

        let model: LottieModel = serde_json::from_str(json).unwrap();
        assert_eq!(model.name, "Test");
        assert_eq!(model.frame_rate, 30.0);
        assert_eq!(model.total_frames(), 60.0);
        assert_eq!(model.duration(), 2.0);
    }

    #[test]
    fn test_flags_accept_integers_and_booleans() {
        // Bodymovin writes `td` as an integer; `true` stays accepted.
        for (flag, expected) in [("1", true), ("0", false), ("true", true), ("false", false)] {
            let json = format!(r#"{{"ty":4,"ind":1,"ip":0,"op":60,"td":{flag},"hd":{flag}}}"#);
            let layer: LayerModel = serde_json::from_str(&json).unwrap();
            assert_eq!(layer.track_matte_source_hidden, expected, "td={flag}");
            assert_eq!(layer.hidden, expected, "hd={flag}");
        }

        let mask: MaskModel = serde_json::from_str(
            r#"{"mode":"a","inv":1,"pt":{"a":0,"k":{"i":[],"o":[],"v":[],"c":true}},"o":{"a":0,"k":100}}"#,
        )
        .unwrap();
        assert!(mask.inverted);
    }

    /// Keys that another shape type overloads with a different JSON type
    /// must not fail the item, let alone the file.
    #[test]
    fn test_overloaded_shape_keys_do_not_fail_the_item() {
        // Offset path: "ml" is an animated property, not a number.
        let offset: ShapeModel = serde_json::from_str(
            r#"{"ty":"op","nm":"Offset","a":{"a":0,"k":4},"lj":1,"ml":{"a":0,"k":4}}"#,
        )
        .unwrap();
        assert_eq!(offset.shape_type, "op");
        assert_eq!(offset.miter_limit, None);
        assert_eq!(offset.line_join, Some(1));

        // A stroke still reads its numeric miter limit.
        let stroke: ShapeModel = serde_json::from_str(r#"{"ty":"st","ml":7.5,"lc":2.0}"#).unwrap();
        assert_eq!(stroke.miter_limit, Some(7.5));
        assert_eq!(stroke.line_cap, Some(2));

        // Every strictly typed key at once, each with the wrong JSON type.
        let odd: ShapeModel = serde_json::from_str(
            r#"{"ty":"xx","nm":7,"mn":[],"hd":"no","lc":"round","lj":{},"ml":"4",
                "t":[1],"sy":null,"m":{"a":0,"k":1},"d":"cw","g":5,
                "it":"not a list"}"#,
        )
        .unwrap();
        assert_eq!(odd.name, "");
        assert!(!odd.hidden);
        assert_eq!(
            (
                odd.line_cap,
                odd.line_join,
                odd.gradient_type,
                odd.star_type,
                odd.trim_mode
            ),
            (None, None, None, None, None)
        );
        assert!(odd.miter_limit.is_none() && odd.direction.is_none());
        assert!(odd.gradient_colors.is_none() && odd.items.is_empty());

        // Malformed entries in an item list are skipped; their well-formed
        // neighbours survive.
        let group: ShapeModel = serde_json::from_str(
            r#"{"ty":"gr","it":[7,{"nm":"no type"},{"ty":5},{"ty":"rc"},null,{"ty":"fl"}]}"#,
        )
        .unwrap();
        let types: Vec<&str> = group.items.iter().map(|i| i.shape_type.as_str()).collect();
        assert_eq!(types, vec!["rc", "fl"]);
    }

    /// `"d"` is a direction on geometry and a dash array on strokes; both
    /// spellings are read leniently but never silently lost.
    #[test]
    fn test_direction_or_dash_key_is_lenient_but_correct() {
        let direction = |json: &str| -> Option<i32> {
            serde_json::from_str::<ShapeModel>(json)
                .unwrap()
                .direction
                .as_ref()
                .and_then(DirectionOrDash::as_direction)
        };
        assert_eq!(direction(r#"{"ty":"el","d":3}"#), Some(3));
        // Regression: a float direction read as "no direction".
        assert_eq!(direction(r#"{"ty":"el","d":3.0}"#), Some(3));
        assert_eq!(direction(r#"{"ty":"el","d":1.0}"#), Some(1));
        assert_eq!(direction(r#"{"ty":"el","d":"cw"}"#), None);
        assert_eq!(direction(r#"{"ty":"el","d":null}"#), None);
        assert_eq!(direction(r#"{"ty":"el"}"#), None);

        // Regression: one malformed dash element dropped the whole array
        // (and with it the stroke's dashing). It is skipped instead.
        let stroke: ShapeModel = serde_json::from_str(
            r#"{"ty":"st","d":[
                {"n":"d","nm":"dash","v":{"a":0,"k":5}},
                {"n":"g","nm":"gap"},
                7,
                {"n":"g","nm":"gap","v":{"a":0,"k":3}},
                {"n":"o","nm":"offset","v":{"a":0,"k":1}}]}"#,
        )
        .unwrap();
        let dashes = stroke.direction.as_ref().unwrap().as_dashes().unwrap();
        let kinds: Vec<&str> = dashes.iter().map(|d| d.kind.as_str()).collect();
        assert_eq!(kinds, vec!["d", "g", "o"]);
        assert!(stroke.direction.as_ref().unwrap().as_direction().is_none());

        // The field still round-trips through serialization.
        let json = serde_json::to_string(&stroke).unwrap();
        let again: ShapeModel = serde_json::from_str(&json).unwrap();
        assert_eq!(again.direction.unwrap().as_dashes().unwrap().len(), 3);
    }

    /// Layer-level data this crate does not render (text documents,
    /// effects, markers, fonts, glyphs) must not fail the file when it has
    /// an unexpected shape.
    #[test]
    fn test_unrendered_layer_and_root_data_is_lenient() {
        let json = r#"{"fr":30,"ip":0,"op":60,"w":100,"h":100,
            "markers":[{"cm":{"name":"m"},"tm":0}],
            "fonts":{"list":[{"fName":"A","fWeight":400}]},
            "chars":[{"ch":"a"}],
            "layers":[
              {"ty":4.0,"ind":1.0,"parent":null,"ip":0,"op":60,"ao":false,"ddd":true,"nm":3,
               "t":{"d":{"k":[{"s":{"t":"hi"}}]}},
               "ef":[{"nm":"no type"}],
               "shapes":[{"ty":"rc"},"junk"]}]}"#;
        let model: LottieModel = serde_json::from_str(json).unwrap();
        assert!(model.markers.is_empty() && model.fonts.is_none() && model.chars.is_none());
        let layer = &model.layers[0];
        assert_eq!((layer.layer_type, layer.index, layer.parent), (4, 1, None));
        assert_eq!((layer.auto_orient, layer.is_3d), (0, 1));
        assert!(layer.text.is_none() && layer.effects.is_empty());
        assert_eq!(layer.shapes.len(), 1);

        // A layer without a usable type is still an error.
        assert!(serde_json::from_str::<LayerModel>(r#"{"ty":"shape","ip":0,"op":1}"#).is_err());
    }

    /// Depth of the innermost group of `shapes` and the types along the
    /// way, following the first group at each level.
    fn group_chain(shapes: &[ShapeModel]) -> Vec<Vec<String>> {
        let mut chain = Vec::new();
        let mut level = shapes;
        loop {
            chain.push(level.iter().map(|s| s.shape_type.clone()).collect());
            match level.iter().find(|s| s.shape_type == "gr") {
                Some(group) => level = &group.items,
                None => return chain,
            }
        }
    }

    /// Nested shape items are read as they stream in, with the same
    /// leniency at every depth, and the same result as through a generic
    /// JSON value (the duplicate-key fallback path).
    #[test]
    fn test_nested_shape_items_parse_leniently_at_every_depth() {
        let mut items = r#"{"ty":"rc"},"junk",{"ty":7},{"ty":"el","ks":"not a path"}"#.to_string();
        for _ in 0..50 {
            items = format!(r#"{{"ty":"gr","it":[{items}]}},{{"ty":"fl"}},[1,2],null"#);
        }
        let json = format!(r#"{{"ty":4,"ip":0,"op":60,"shapes":[{items}]}}"#);
        let streamed: LayerModel = serde_json::from_str(&json).unwrap();
        let value: serde_json::Value = serde_json::from_str(&json).unwrap();
        let buffered: LayerModel = serde_json::from_value(value).unwrap();

        let chain = group_chain(&streamed.shapes);
        assert_eq!(chain.len(), 51);
        assert!(chain[..50].iter().all(|level| level == &["gr", "fl"]));
        // "junk" and the item whose type is not a string are skipped; the
        // ellipse with a malformed path is kept (the path reads as absent).
        assert_eq!(chain[50], ["rc", "el"]);
        assert_eq!(chain, group_chain(&buffered.shapes));
    }

    /// The child item list of a group: a non-array reads as empty, a
    /// repeated `"it"` resolves to its last occurrence, and a group whose
    /// own fields are malformed is dropped with its children.
    #[test]
    fn test_group_items_edge_cases() {
        let parse = |shapes: &str| -> Vec<Vec<String>> {
            let json = format!(r#"{{"ty":4,"ip":0,"op":60,"shapes":[{shapes}]}}"#);
            let layer: LayerModel = serde_json::from_str(&json).unwrap();
            group_chain(&layer.shapes)
        };
        assert_eq!(
            parse(r#"{"ty":"gr","it":{"ty":"rc"}}"#),
            [vec!["gr"], vec![]]
        );
        assert_eq!(parse(r#"{"ty":"gr","it":"x"}"#), [vec!["gr"], vec![]]);
        assert_eq!(
            parse(r#"{"ty":"gr","it":[{"ty":"rc"}],"it":[{"ty":"el"}]}"#),
            [vec!["gr"], vec!["el"]]
        );
        assert_eq!(
            parse(r#"{"it":[{"ty":"rc"}],"ty":"gr","nm":"g"},{"ty":"gr","ty":"rc"}"#),
            [vec!["gr", "rc"], vec!["rc"]]
        );
        assert_eq!(
            parse(r#"{"ty":{"x":1},"it":[{"ty":"rc"}]}"#),
            [Vec::<String>::new()]
        );
    }

    #[test]
    fn test_version_is_optional() {
        let json = r#"{"fr":30,"ip":0,"op":60,"w":100,"h":100,"layers":[]}"#;
        let model: LottieModel = serde_json::from_str(json).unwrap();
        assert_eq!(model.version, "");
        assert_eq!(model.total_frames(), 60.0);
    }

    #[test]
    fn test_precomp_layer_size_parses() {
        let json = r#"{"ty":0,"ind":1,"ip":0,"op":60,"refId":"c","w":120,"h":80}"#;
        let layer: LayerModel = serde_json::from_str(json).unwrap();
        assert_eq!(layer.width, Some(120.0));
        assert_eq!(layer.height, Some(80.0));
    }

    #[test]
    fn test_parse_layer() {
        let json = r#"{
            "ty": 4,
            "nm": "Shape Layer",
            "ind": 1,
            "ip": 0,
            "op": 60,
            "st": 0,
            "shapes": []
        }"#;

        let layer: LayerModel = serde_json::from_str(json).unwrap();
        assert_eq!(layer.layer_type, 4);
        assert_eq!(layer.name, "Shape Layer");
    }
}
