//! Animation playback and control.
//!
//! This module provides the main `Animation` type for loading and
//! rendering Lottie animations.

use crate::Result;
use crate::layers::{Layer, LayerContent};
use crate::model::LottieModel;
use crate::render::RenderContext;
use skia_rs_core::{Matrix, Rect, Scalar};
use std::collections::HashMap;
use std::sync::Arc;

/// A loaded Lottie animation.
#[derive(Debug, Clone)]
pub struct Animation {
    /// Animation name.
    name: String,
    /// Lottie format version.
    version: String,
    /// Width in pixels.
    width: Scalar,
    /// Height in pixels.
    height: Scalar,
    /// Frame rate (fps).
    frame_rate: Scalar,
    /// In point (first frame).
    in_point: Scalar,
    /// Out point (last frame).
    out_point: Scalar,
    /// Layers.
    layers: Vec<Layer>,
    /// Assets (precomps, images).
    assets: HashMap<String, Asset>,
    /// Current frame.
    current_frame: Scalar,
}

/// Asset types.
#[derive(Debug, Clone)]
pub enum Asset {
    /// Precomposition.
    Precomp(PrecompAsset),
    /// Image asset.
    Image(ImageAsset),
}

/// Precomposition asset.
#[derive(Debug, Clone)]
pub struct PrecompAsset {
    /// Asset ID.
    pub id: String,
    /// Width.
    pub width: Scalar,
    /// Height.
    pub height: Scalar,
    /// Layers.
    pub layers: Vec<Layer>,
}

/// Image asset.
#[derive(Debug, Clone)]
pub struct ImageAsset {
    /// Asset ID.
    pub id: String,
    /// Width.
    pub width: Scalar,
    /// Height.
    pub height: Scalar,
    /// Path.
    pub path: String,
    /// Filename.
    pub filename: String,
    /// Embedded data (base64).
    pub embedded_data: Option<String>,
}

impl Animation {
    /// Load an animation from a JSON string.
    ///
    /// # Errors
    ///
    /// Returns an error if `json` is not valid Lottie/Bodymovin JSON.
    pub fn from_json(json: &str) -> Result<Self> {
        // Parsed through a generic JSON value first: a duplicated object key
        // then resolves to its last occurrence (as in other Lottie players
        // and in JavaScript) instead of failing the whole document with a
        // "duplicate field" error.
        let value: serde_json::Value = serde_json::from_str(json)?;
        let model: LottieModel = serde_json::from_value(value)?;
        Ok(Self::from_model(model))
    }

    /// Load an animation from a JSON byte slice.
    ///
    /// # Errors
    ///
    /// Returns an error if `bytes` is not valid Lottie/Bodymovin JSON.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self> {
        // See `from_json` for why this goes through a generic value.
        let value: serde_json::Value = serde_json::from_slice(bytes)?;
        let model: LottieModel = serde_json::from_value(value)?;
        Ok(Self::from_model(model))
    }

    /// Load an animation from a file.
    ///
    /// # Errors
    ///
    /// Returns an error if `path` cannot be read or does not contain valid
    /// Lottie/Bodymovin JSON.
    pub fn from_file(path: &std::path::Path) -> Result<Self> {
        let contents = std::fs::read_to_string(path)?;
        Self::from_json(&contents)
    }

    /// Build an animation from a parsed Lottie model.
    fn from_model(model: LottieModel) -> Self {
        // Parse layers
        let layers: Vec<Layer> = model.layers.iter().map(Layer::from_lottie).collect();

        // Parse assets
        let mut assets = HashMap::new();
        for asset in &model.assets {
            if !asset.layers.is_empty() {
                // Precomp
                let precomp = PrecompAsset {
                    id: asset.id.clone(),
                    width: asset.width.unwrap_or(model.width),
                    height: asset.height.unwrap_or(model.height),
                    layers: asset.layers.iter().map(Layer::from_lottie).collect(),
                };
                assets.insert(asset.id.clone(), Asset::Precomp(precomp));
            } else if asset.filename.is_some() {
                // Image
                let image = ImageAsset {
                    id: asset.id.clone(),
                    width: asset.width.unwrap_or(0.0),
                    height: asset.height.unwrap_or(0.0),
                    path: asset.path.clone().unwrap_or_default(),
                    filename: asset.filename.clone().unwrap_or_default(),
                    embedded_data: if asset.embedded == Some(1) {
                        asset.filename.clone()
                    } else {
                        None
                    },
                };
                assets.insert(asset.id.clone(), Asset::Image(image));
            }
        }

        Self {
            name: model.name,
            version: model.version,
            width: model.width,
            height: model.height,
            frame_rate: model.frame_rate,
            in_point: model.in_point,
            out_point: model.out_point,
            layers,
            assets,
            current_frame: model.in_point,
        }
    }

    /// Get the animation name.
    #[must_use]
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Get the Lottie format version.
    #[must_use]
    pub fn version(&self) -> &str {
        &self.version
    }

    /// Get the animation width.
    #[must_use]
    pub const fn width(&self) -> Scalar {
        self.width
    }

    /// Get the animation height.
    #[must_use]
    pub const fn height(&self) -> Scalar {
        self.height
    }

    /// Get the frame rate (fps).
    #[must_use]
    pub const fn fps(&self) -> Scalar {
        self.frame_rate
    }

    /// Get the in point (first frame).
    #[must_use]
    pub const fn in_point(&self) -> Scalar {
        self.in_point
    }

    /// Get the out point (last frame).
    #[must_use]
    pub const fn out_point(&self) -> Scalar {
        self.out_point
    }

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

    /// Get the current frame.
    #[must_use]
    pub const fn current_frame(&self) -> Scalar {
        self.current_frame
    }

    /// Get the bounding rect.
    #[must_use]
    pub const fn bounds(&self) -> Rect {
        Rect::from_xywh(0.0, 0.0, self.width, self.height)
    }

    /// Get the layers.
    #[must_use]
    pub fn layers(&self) -> &[Layer] {
        &self.layers
    }

    /// Get an asset by ID.
    #[must_use]
    pub fn asset(&self, id: &str) -> Option<&Asset> {
        self.assets.get(id)
    }

    /// Seek to a specific frame.
    ///
    /// The frame is pinned to `[in_point, out_point)`. A degenerate
    /// animation (`out_point <= in_point`) or a NaN frame pins to
    /// `in_point`.
    pub fn seek_frame(&mut self, frame: Scalar) {
        // Not `f32::clamp`: that panics when the range is inverted or NaN,
        // which a hostile or zero-length animation can produce.
        self.current_frame = frame.max(self.in_point).min(self.last_frame());
    }

    /// The last seekable frame: just below `out_point` (which is
    /// exclusive), never below `in_point`.
    fn last_frame(&self) -> Scalar {
        // A fixed 0.001 margin is absorbed by rounding once `out_point`
        // exceeds 2^14 frames (the spacing of `f32` there is larger), which
        // would pin to `out_point` itself, where no layer is visible. Fall
        // back to the nearest representable frame below it.
        let margin = self.out_point - 0.001;
        let below = if margin < self.out_point {
            margin
        } else {
            next_below(self.out_point)
        };
        below.max(self.in_point)
    }

    /// Wrap `frame` into `[in_point, out_point)`. Falls back to `in_point`
    /// when the animation has no positive, finite duration.
    fn wrap_frame(&self, frame: Scalar) -> Scalar {
        let total = self.total_frames();
        if !(total > 0.0 && total.is_finite() && frame.is_finite()) {
            return self.in_point;
        }
        self.in_point + (frame - self.in_point).rem_euclid(total)
    }

    /// Seek to a normalized position (0.0 - 1.0).
    pub fn seek(&mut self, t: Scalar) {
        let frame = t
            .clamp(0.0, 1.0)
            .mul_add(self.total_frames(), self.in_point);
        self.seek_frame(frame);
    }

    /// Seek to a specific time in seconds.
    pub fn seek_time(&mut self, seconds: Scalar) {
        let frame = seconds.mul_add(self.frame_rate, self.in_point);
        self.seek_frame(frame);
    }

    /// Advance by a time delta in seconds.
    pub fn advance(&mut self, delta_seconds: Scalar) {
        let new_frame = delta_seconds.mul_add(self.frame_rate, self.current_frame);

        // Loop animation (in both directions).
        if new_frame >= self.in_point && new_frame < self.out_point {
            self.current_frame = new_frame;
        } else {
            self.current_frame = self.wrap_frame(new_frame);
        }
    }

    /// Advance by a time delta with optional looping.
    pub fn advance_with_loop(&mut self, delta_seconds: Scalar, should_loop: bool) {
        let new_frame = delta_seconds.mul_add(self.frame_rate, self.current_frame);

        if new_frame >= self.in_point && new_frame < self.out_point {
            self.current_frame = new_frame;
        } else if should_loop {
            self.current_frame = self.wrap_frame(new_frame);
        } else {
            // `seek_frame` pins to the first/last frame without panicking
            // on a degenerate range.
            self.seek_frame(new_frame);
        }
    }

    /// Render the animation at the current frame.
    pub fn render(&self, ctx: &mut RenderContext) {
        self.render_frame(ctx, self.current_frame);
    }

    /// Render a specific frame.
    pub fn render_frame(&self, ctx: &mut RenderContext, frame: Scalar) {
        ctx.set_frame_rate(self.frame_rate);
        ctx.set_bounds(Rect::from_xywh(0.0, 0.0, self.width, self.height));
        ctx.begin_frame();
        ctx.save();

        // Clip to the composition, as upstream `Animation::render` does:
        // content parked outside the frame (e.g. waiting to animate in)
        // must not spill onto a larger canvas or into the letterbox margins
        // of `render_to_rect`.
        if self.width > 0.0
            && self.height > 0.0
            && self.width.is_finite()
            && self.height.is_finite()
        {
            ctx.clip_rect(&Rect::from_xywh(0.0, 0.0, self.width, self.height));
        }

        // Render layers in reverse order (bottom to top)
        for layer in self.layers.iter().rev() {
            if layer.is_visible_at(frame) {
                ctx.render_layer(layer, frame, &self.assets, &self.layers);
            }
        }

        ctx.restore();
        ctx.end_frame();
    }

    /// Render to a target rect (scales to fit).
    ///
    /// Nothing is drawn when the animation or the target rect has no
    /// positive, finite size (the fit scale would be zero, infinite or NaN).
    pub fn render_to_rect(&self, ctx: &mut RenderContext, rect: &Rect) {
        let drawable = |v: Scalar| v > 0.0 && v.is_finite();
        if !(drawable(self.width)
            && drawable(self.height)
            && drawable(rect.width())
            && drawable(rect.height()))
        {
            return;
        }

        let scale_x = rect.width() / self.width;
        let scale_y = rect.height() / self.height;
        let scale = scale_x.min(scale_y);

        let offset_x = rect.left + self.width.mul_add(-scale, rect.width()) / 2.0;
        let offset_y = rect.top + self.height.mul_add(-scale, rect.height()) / 2.0;

        ctx.save();
        ctx.concat(&Matrix::translate(offset_x, offset_y));
        ctx.concat(&Matrix::scale(scale, scale));

        self.render(ctx);

        ctx.restore();
    }

    /// Get statistics about the animation.
    #[must_use]
    pub fn stats(&self) -> AnimationStats {
        let mut shape_layer_count = 0;
        let mut precomp_layer_count = 0;
        let mut solid_layer_count = 0;
        let mut text_layer_count = 0;
        let mut image_layer_count = 0;
        let mut null_layer_count = 0;
        let mut total_shapes = 0;
        let mut total_masks = 0;

        for layer in &self.layers {
            match &layer.content {
                LayerContent::Shape(content) => {
                    shape_layer_count += 1;
                    total_shapes += count_shapes(&content.shapes);
                }
                LayerContent::Precomp(_) => precomp_layer_count += 1,
                LayerContent::Solid(_) => solid_layer_count += 1,
                LayerContent::Text(_) => text_layer_count += 1,
                LayerContent::Image(_) => image_layer_count += 1,
                LayerContent::None => null_layer_count += 1,
            }
            total_masks += layer.masks.len();
        }

        AnimationStats {
            name: self.name.clone(),
            version: self.version.clone(),
            width: u32::try_from(skia_rs_core::cast::round_to_i32(self.width)).unwrap_or(0),
            height: u32::try_from(skia_rs_core::cast::round_to_i32(self.height)).unwrap_or(0),
            frame_rate: self.frame_rate,
            duration_seconds: self.duration(),
            total_frames: u32::try_from(skia_rs_core::cast::round_to_i32(self.total_frames()))
                .unwrap_or(0),
            layer_count: self.layers.len(),
            shape_layer_count,
            precomp_layer_count,
            solid_layer_count,
            text_layer_count,
            image_layer_count,
            null_layer_count,
            total_shapes,
            total_masks,
            asset_count: self.assets.len(),
        }
    }
}

/// The largest `f32` strictly below `value` (`f32::next_down`, which is
/// newer than this crate's MSRV). Non-finite input is returned unchanged.
fn next_below(value: Scalar) -> Scalar {
    if !value.is_finite() {
        return value;
    }
    if value == 0.0 {
        return -Scalar::from_bits(1);
    }
    let bits = value.to_bits();
    Scalar::from_bits(if value > 0.0 { bits - 1 } else { bits + 1 })
}

fn count_shapes(shapes: &[crate::shapes::Shape]) -> usize {
    let mut count = 0;
    for shape in shapes {
        count += 1;
        if let crate::shapes::Shape::Group(group) = shape {
            count += count_shapes(&group.shapes);
        }
    }
    count
}

/// Animation statistics.
#[derive(Debug, Clone)]
pub struct AnimationStats {
    /// Animation name.
    pub name: String,
    /// Lottie version.
    pub version: String,
    /// Width in pixels.
    pub width: u32,
    /// Height in pixels.
    pub height: u32,
    /// Frame rate.
    pub frame_rate: Scalar,
    /// Duration in seconds.
    pub duration_seconds: Scalar,
    /// Total frames.
    pub total_frames: u32,
    /// Number of layers.
    pub layer_count: usize,
    /// Shape layers.
    pub shape_layer_count: usize,
    /// Precomp layers.
    pub precomp_layer_count: usize,
    /// Solid layers.
    pub solid_layer_count: usize,
    /// Text layers.
    pub text_layer_count: usize,
    /// Image layers.
    pub image_layer_count: usize,
    /// Null layers.
    pub null_layer_count: usize,
    /// Total shape count.
    pub total_shapes: usize,
    /// Total mask count.
    pub total_masks: usize,
    /// Asset count.
    pub asset_count: usize,
}

/// Builder for loading animations with options.
#[derive(Debug, Clone, Default)]
pub struct AnimationBuilder {
    /// Resource provider for images.
    resource_provider: Option<Arc<dyn ResourceProvider>>,
    /// Font provider for text.
    font_provider: Option<Arc<dyn FontProvider>>,
}

impl AnimationBuilder {
    /// Create a new animation builder.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Set the resource provider for loading images.
    #[must_use]
    pub fn with_resource_provider(mut self, provider: Arc<dyn ResourceProvider>) -> Self {
        self.resource_provider = Some(provider);
        self
    }

    /// Set the font provider for loading fonts.
    #[must_use]
    pub fn with_font_provider(mut self, provider: Arc<dyn FontProvider>) -> Self {
        self.font_provider = Some(provider);
        self
    }

    /// Load an animation from JSON.
    ///
    /// # Errors
    ///
    /// Returns an error if `json` is not valid Lottie/Bodymovin JSON.
    pub fn load(self, json: &str) -> Result<Animation> {
        Animation::from_json(json)
    }

    /// Load an animation from a file.
    ///
    /// # Errors
    ///
    /// Returns an error if `path` cannot be read or does not contain valid
    /// Lottie/Bodymovin JSON.
    pub fn load_file(self, path: &std::path::Path) -> Result<Animation> {
        Animation::from_file(path)
    }
}

/// Resource provider for loading external assets.
pub trait ResourceProvider: Send + Sync + std::fmt::Debug {
    /// Load an image asset.
    fn load_image(&self, path: &str, name: &str) -> Option<Vec<u8>>;
}

/// Font provider for loading fonts.
pub trait FontProvider: Send + Sync + std::fmt::Debug {
    /// Load a font by family name.
    fn load_font(&self, family: &str, style: &str) -> Option<Vec<u8>>;
}

#[cfg(test)]
#[allow(
    clippy::float_cmp,
    reason = "tests assert exact keyframe/interpolation output values, not tolerances"
)]
mod tests {
    use super::*;

    const SIMPLE_ANIMATION: &str = r#"{
        "v": "5.5.7",
        "nm": "Test Animation",
        "fr": 30,
        "ip": 0,
        "op": 60,
        "w": 200,
        "h": 200,
        "layers": []
    }"#;

    #[test]
    fn test_load_animation() {
        let anim = Animation::from_json(SIMPLE_ANIMATION).unwrap();

        assert_eq!(anim.name(), "Test Animation");
        assert_eq!(anim.width(), 200.0);
        assert_eq!(anim.height(), 200.0);
        assert_eq!(anim.fps(), 30.0);
        assert_eq!(anim.total_frames(), 60.0);
        assert_eq!(anim.duration(), 2.0);
    }

    #[test]
    fn test_seek() {
        let mut anim = Animation::from_json(SIMPLE_ANIMATION).unwrap();

        anim.seek(0.5);
        assert_eq!(anim.current_frame(), 30.0);

        anim.seek_frame(45.0);
        assert_eq!(anim.current_frame(), 45.0);

        anim.seek_time(1.0);
        assert_eq!(anim.current_frame(), 30.0);
    }

    #[test]
    fn test_advance() {
        let mut anim = Animation::from_json(SIMPLE_ANIMATION).unwrap();

        anim.advance(0.5); // Advance 0.5 seconds = 15 frames
        assert_eq!(anim.current_frame(), 15.0);

        // Test looping
        anim.seek_frame(55.0);
        anim.advance(0.5); // Should loop
        assert!(anim.current_frame() < 20.0); // Wrapped around
    }

    const ZERO_LENGTH: &str = r#"{"v":"5.5.7","fr":30,"ip":0,"op":0,"w":1,"h":1,"layers":[]}"#;
    const INVERTED_RANGE: &str = r#"{"v":"5.5.7","fr":30,"ip":10,"op":5,"w":1,"h":1,"layers":[]}"#;

    #[test]
    fn test_seek_on_degenerate_range_does_not_panic() {
        for json in [ZERO_LENGTH, INVERTED_RANGE] {
            let mut anim = Animation::from_json(json).unwrap();
            let ip = anim.in_point();

            anim.seek_frame(3.0);
            assert_eq!(anim.current_frame(), ip);
            anim.seek(0.5);
            assert_eq!(anim.current_frame(), ip);
            anim.seek_time(1.0);
            assert_eq!(anim.current_frame(), ip);
            anim.seek_frame(Scalar::NAN);
            assert_eq!(anim.current_frame(), ip);
        }
    }

    #[test]
    fn test_advance_on_degenerate_range_stays_finite() {
        for json in [ZERO_LENGTH, INVERTED_RANGE] {
            let mut anim = Animation::from_json(json).unwrap();
            let ip = anim.in_point();

            anim.advance(1.0);
            assert_eq!(anim.current_frame(), ip);
            anim.advance_with_loop(1.0, true);
            assert_eq!(anim.current_frame(), ip);
            anim.advance_with_loop(-1.0, true);
            assert_eq!(anim.current_frame(), ip);
            anim.advance_with_loop(1.0, false);
            assert_eq!(anim.current_frame(), ip);
        }
    }

    #[test]
    fn test_advance_backwards_wraps_into_range() {
        let mut anim = Animation::from_json(SIMPLE_ANIMATION).unwrap();

        // 0 - 15 frames wraps to 45 rather than leaving the range.
        anim.advance(-0.5);
        assert_eq!(anim.current_frame(), 45.0);

        anim.seek_frame(10.0);
        anim.advance_with_loop(-0.5, true);
        assert_eq!(anim.current_frame(), 55.0);

        anim.seek_frame(10.0);
        anim.advance_with_loop(-0.5, false);
        assert_eq!(anim.current_frame(), 0.0);

        anim.seek_frame(55.0);
        anim.advance_with_loop(0.5, false);
        assert!(anim.current_frame() < 60.0 && anim.current_frame() > 59.9);
    }

    /// Above 2^14 frames a 0.001 margin is below `f32` resolution; seeking
    /// to the end must still land strictly inside `[in_point, out_point)`.
    #[test]
    fn test_seek_to_end_of_long_animation_stays_below_out_point() {
        let json = r##"{"fr":30,"ip":0,"op":100000,"w":10,"h":10,"layers":[
            {"ty":1,"ip":0,"op":100000,"sc":"#ff0000","sw":10,"sh":10}]}"##;
        let mut anim = Animation::from_json(json).unwrap();

        for seek in [
            Animation::seek as fn(&mut Animation, Scalar),
            |a, _| a.seek_frame(1.0e9),
            |a, _| a.advance_with_loop(1.0e9, false),
        ] {
            anim.seek_frame(0.0);
            seek(&mut anim, 1.0);
            assert_eq!(anim.current_frame(), 99_999.99);
            assert!(anim.current_frame() < anim.out_point());
            assert!(anim.layers()[0].is_visible_at(anim.current_frame()));
        }

        assert_eq!(next_below(1.0), 1.0 - Scalar::EPSILON / 2.0);
        assert_eq!(next_below(-1.0), -1.0 - Scalar::EPSILON);
        assert!(next_below(0.0) < 0.0);
    }

    #[test]
    fn test_stats() {
        let anim = Animation::from_json(SIMPLE_ANIMATION).unwrap();
        let stats = anim.stats();

        assert_eq!(stats.name, "Test Animation");
        assert_eq!(stats.layer_count, 0);
        assert_eq!(stats.total_frames, 60);
    }

    #[test]
    fn test_builder() {
        let anim = AnimationBuilder::new().load(SIMPLE_ANIMATION).unwrap();

        assert_eq!(anim.name(), "Test Animation");
    }
}
