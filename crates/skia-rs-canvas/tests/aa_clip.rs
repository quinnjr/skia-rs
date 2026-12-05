//! Anti-aliased path clips must cover the same pixels as filling the path.

use skia_rs_canvas::{ClipOp, Surface};
use skia_rs_core::{Color, Rect};
use skia_rs_paint::Paint;
use skia_rs_path::PathBuilder;

#[test]
fn anti_aliased_circle_clip_matches_the_filled_circle() {
    let mut builder = PathBuilder::new();
    builder.add_oval(&Rect::from_xywh(20.0, 20.0, 60.0, 60.0));
    let circle = builder.build();
    let mut paint = Paint::new();
    paint.set_color32(Color::RED);
    paint.set_anti_alias(true);

    let mut clipped = Surface::new_raster_n32_premul(100, 100).expect("surface");
    {
        let mut canvas = clipped.canvas();
        canvas.clip_path(&circle, ClipOp::Intersect, true);
        canvas.draw_rect(&Rect::from_xywh(0.0, 0.0, 100.0, 100.0), &paint);
    }
    let mut filled = Surface::new_raster_n32_premul(100, 100).expect("surface");
    filled.canvas().draw_path(&circle, &paint);

    // Sloped edges are where a clip mask sampled at the wrong height goes
    // wrong; a rect clip would pass regardless.
    let worst = clipped
        .pixels()
        .as_chunks::<4>()
        .0
        .iter()
        .zip(filled.pixels().as_chunks::<4>().0)
        .map(|(a, b)| a[3].abs_diff(b[3]))
        .max()
        .unwrap_or(0);
    assert!(worst <= 2, "clip and fill coverage differ by up to {worst}");
}
