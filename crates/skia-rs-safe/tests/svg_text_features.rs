//! The `svg` feature renders `<text>` with shaping and system font
//! fallback: it turns on `skia-rs-text`'s `shaping` and `system-fonts`
//! features, which `skia-rs-svg` itself leaves to the embedder.

#![cfg(feature = "svg")]

use skia_rs_text::{Font, Script, Shaper, Typeface};
use std::sync::Arc;

const DEMO_TTF: &[u8] = include_bytes!("../../skia-rs-text/tests/fixtures/demo.ttf");

#[test]
fn svg_feature_enables_text_shaping() {
    let typeface = Typeface::from_data(DEMO_TTF.to_vec()).expect("parse demo.ttf");
    let font = Font::new(Arc::new(typeface), 12.0);
    // `chunks` is `None` whatever the font when `shaping` is off.
    assert!(
        Shaper::new()
            .chunks("A", &font, Script::LATIN, None)
            .is_some(),
        "skia-rs-text was built without its `shaping` feature"
    );
}

#[test]
fn svg_feature_enables_system_font_fallback() {
    // Only compiles when skia-rs-text has its `system-fonts` feature.
    assert!(Shaper::new().font_db().is_none());
}
