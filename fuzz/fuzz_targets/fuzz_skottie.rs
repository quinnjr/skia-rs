#![no_main]

use libfuzzer_sys::fuzz_target;
use skia_rs_canvas::Surface;
use skia_rs_core::Rect;
use skia_rs_skottie::render::SkiaCanvas;
use skia_rs_skottie::{Animation, RenderContext};

/// Lottie documents larger than this are skipped.
const MAX_INPUT_LEN: usize = 64 * 1024;
/// Edge of the square raster surface frames are rendered into. Small and
/// fixed, so the composition's own width/height cannot make an iteration
/// expensive.
const SURFACE_DIM: i32 = 64;

fuzz_target!(|data: &[u8]| {
    if data.len() > MAX_INPUT_LEN {
        return;
    }

    // Loading arbitrary bytes as Lottie JSON must never panic.
    let Ok(mut animation) = Animation::from_bytes(data) else {
        return;
    };

    // Timeline queries and seeking on whatever was loaded (including NaN or
    // inverted in/out points, zero frame rates and empty layer lists) must
    // not panic.
    let _ = animation.duration();
    let _ = animation.total_frames();
    let _ = animation.bounds();
    let _ = animation.layers().len();

    for t in [0.0, 0.5, 1.0, -1.0, 2.0, f32::NAN, f32::INFINITY] {
        animation.seek(t);
        let _ = animation.current_frame();
    }
    animation.seek_frame(0.0);

    // Rendering whatever was loaded must not panic either: layer transforms,
    // shapes, masks, mattes and precomps are all driven by untrusted values.
    // Two frames are rasterized into a small surface - the first frame at
    // the composition's own size (clipped by the surface) and the midpoint
    // scaled to fit.
    if let Some(mut surface) = Surface::new_raster_n32_premul(SURFACE_DIM, SURFACE_DIM) {
        {
            let mut canvas = surface.canvas();
            let mut adapter = SkiaCanvas::new(&mut canvas);
            let mut ctx = RenderContext::new(&mut adapter);
            animation.render(&mut ctx);

            animation.seek(0.5);
            let target = Rect::from_xywh(0.0, 0.0, SURFACE_DIM as f32, SURFACE_DIM as f32);
            animation.render_to_rect(&mut ctx, &target);
        }
        assert_eq!(
            surface.pixels().len(),
            (SURFACE_DIM as usize) * (SURFACE_DIM as usize) * 4
        );
    }

    animation.seek_time(1.0);
    animation.advance(1.0 / 60.0);
    animation.advance_with_loop(1.0e6, true);
});
