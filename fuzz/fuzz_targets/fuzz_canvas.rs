#![no_main]

use arbitrary::Arbitrary;
use libfuzzer_sys::fuzz_target;
use skia_rs_canvas::{ClipOp, Surface};
use skia_rs_core::{Color, Point, Rect, Scalar};
use skia_rs_paint::{BlendMode, Paint, StrokeCap, StrokeJoin, Style};

/// Largest surface edge. Keeps one iteration cheap (at most 256x256 RGBA,
/// 256 KiB) while still covering multi-row/multi-span rasterization.
const MAX_DIM: i32 = 256;
/// Largest number of commands replayed per input.
const MAX_COMMANDS: usize = 64;
/// Largest coordinate magnitude. Shapes far outside the surface are still
/// reachable (and must be clipped correctly), but scan conversion stays
/// bounded.
const MAX_COORD: Scalar = 4096.0;

#[derive(Debug, Arbitrary)]
struct FuzzPaint {
    color: u32,
    style: u8,
    blend_mode: u8,
    cap: u8,
    join: u8,
    stroke_width: Scalar,
    stroke_miter: Scalar,
    anti_alias: bool,
}

#[derive(Debug, Arbitrary)]
enum CanvasCommand {
    Save,
    Restore,
    Translate {
        dx: Scalar,
        dy: Scalar,
    },
    Scale {
        sx: Scalar,
        sy: Scalar,
    },
    Rotate {
        degrees: Scalar,
    },
    Skew {
        sx: Scalar,
        sy: Scalar,
    },
    ClipRect {
        left: Scalar,
        top: Scalar,
        right: Scalar,
        bottom: Scalar,
        intersect: bool,
        anti_alias: bool,
    },
    Clear {
        color: u32,
    },
    SetPaint(FuzzPaint),
    DrawRect {
        left: Scalar,
        top: Scalar,
        right: Scalar,
        bottom: Scalar,
    },
    DrawOval {
        left: Scalar,
        top: Scalar,
        right: Scalar,
        bottom: Scalar,
    },
    DrawCircle {
        cx: Scalar,
        cy: Scalar,
        radius: Scalar,
    },
    DrawLine {
        x0: Scalar,
        y0: Scalar,
        x1: Scalar,
        y1: Scalar,
    },
    DrawRoundRect {
        left: Scalar,
        top: Scalar,
        right: Scalar,
        bottom: Scalar,
        rx: Scalar,
        ry: Scalar,
    },
    ResetMatrix,
}

#[derive(Debug, Arbitrary)]
struct CanvasInput {
    width: u8,
    height: u8,
    commands: Vec<CanvasCommand>,
}

/// Map an arbitrary float into `[-MAX_COORD, MAX_COORD]`; non-finite values
/// become 0 so that every command still does something.
fn coord(v: Scalar) -> Scalar {
    if v.is_finite() {
        v.clamp(-MAX_COORD, MAX_COORD)
    } else {
        0.0
    }
}

/// Scale/skew factors, bounded to `[-2, 2]`: even `MAX_COMMANDS` consecutive
/// scales then stay below 2^64, far from overflowing the matrix to infinity.
fn factor(v: Scalar) -> Scalar {
    if v.is_finite() {
        v.clamp(-2.0, 2.0)
    } else {
        1.0
    }
}

fn rect(left: Scalar, top: Scalar, right: Scalar, bottom: Scalar) -> Rect {
    Rect::new(coord(left), coord(top), coord(right), coord(bottom))
}

fn build_paint(input: &FuzzPaint) -> Paint {
    let mut paint = Paint::new();
    paint.set_color32(Color(input.color));
    paint.set_style(match input.style % 3 {
        0 => Style::Fill,
        1 => Style::Stroke,
        _ => Style::StrokeAndFill,
    });
    paint.set_blend_mode(match input.blend_mode % 8 {
        0 => BlendMode::SrcOver,
        1 => BlendMode::Src,
        2 => BlendMode::Clear,
        3 => BlendMode::Multiply,
        4 => BlendMode::Screen,
        5 => BlendMode::Overlay,
        6 => BlendMode::Xor,
        _ => BlendMode::Plus,
    });
    paint.set_stroke_cap(match input.cap % 3 {
        0 => StrokeCap::Butt,
        1 => StrokeCap::Round,
        _ => StrokeCap::Square,
    });
    paint.set_stroke_join(match input.join % 3 {
        0 => StrokeJoin::Miter,
        1 => StrokeJoin::Round,
        _ => StrokeJoin::Bevel,
    });
    if input.stroke_width.is_finite() {
        paint.set_stroke_width(input.stroke_width.clamp(0.0, 64.0));
    }
    if input.stroke_miter.is_finite() {
        paint.set_stroke_miter(input.stroke_miter.clamp(0.0, 16.0));
    }
    paint.set_anti_alias(input.anti_alias);
    paint
}

fuzz_target!(|input: CanvasInput| {
    let width = i32::from(input.width).clamp(1, MAX_DIM);
    let height = i32::from(input.height).clamp(1, MAX_DIM);

    // A raster surface: `Canvas::new` would give a null canvas that discards
    // every draw, and the rasterizer would never run.
    let Some(mut surface) = Surface::new_raster_n32_premul(width, height) else {
        return;
    };
    let expected_len = (width as usize) * (height as usize) * 4;

    {
        let mut canvas = surface.canvas();
        let mut paint = Paint::new();

        assert_eq!(canvas.width(), width);
        assert_eq!(canvas.height(), height);
        assert_eq!(canvas.save_count(), 1);

        let mut save_depth = 0usize;

        for cmd in input.commands.iter().take(MAX_COMMANDS) {
            match cmd {
                CanvasCommand::Save => {
                    canvas.save();
                    save_depth += 1;
                }
                CanvasCommand::Restore => {
                    if save_depth > 0 {
                        canvas.restore();
                        save_depth -= 1;
                    }
                }
                CanvasCommand::Translate { dx, dy } => {
                    canvas.translate(coord(*dx), coord(*dy));
                }
                CanvasCommand::Scale { sx, sy } => {
                    canvas.scale(factor(*sx), factor(*sy));
                }
                CanvasCommand::Rotate { degrees } => {
                    canvas.rotate(coord(*degrees));
                }
                CanvasCommand::Skew { sx, sy } => {
                    canvas.skew(factor(*sx), factor(*sy));
                }
                CanvasCommand::ClipRect {
                    left,
                    top,
                    right,
                    bottom,
                    intersect,
                    anti_alias,
                } => {
                    let op = if *intersect {
                        ClipOp::Intersect
                    } else {
                        ClipOp::Difference
                    };
                    canvas.clip_rect(&rect(*left, *top, *right, *bottom), op, *anti_alias);
                }
                CanvasCommand::Clear { color } => {
                    canvas.clear(Color(*color));
                }
                CanvasCommand::SetPaint(fuzz_paint) => {
                    paint = build_paint(fuzz_paint);
                }
                CanvasCommand::DrawRect {
                    left,
                    top,
                    right,
                    bottom,
                } => {
                    canvas.draw_rect(&rect(*left, *top, *right, *bottom), &paint);
                }
                CanvasCommand::DrawOval {
                    left,
                    top,
                    right,
                    bottom,
                } => {
                    canvas.draw_oval(&rect(*left, *top, *right, *bottom), &paint);
                }
                CanvasCommand::DrawCircle { cx, cy, radius } => {
                    canvas.draw_circle(Point::new(coord(*cx), coord(*cy)), coord(*radius), &paint);
                }
                CanvasCommand::DrawLine { x0, y0, x1, y1 } => {
                    canvas.draw_line(
                        Point::new(coord(*x0), coord(*y0)),
                        Point::new(coord(*x1), coord(*y1)),
                        &paint,
                    );
                }
                CanvasCommand::DrawRoundRect {
                    left,
                    top,
                    right,
                    bottom,
                    rx,
                    ry,
                } => {
                    canvas.draw_round_rect(
                        &rect(*left, *top, *right, *bottom),
                        coord(*rx),
                        coord(*ry),
                        &paint,
                    );
                }
                CanvasCommand::ResetMatrix => {
                    canvas.reset_matrix();
                }
            }

            // Save/restore bookkeeping must stay in step with what was issued.
            assert_eq!(canvas.save_count(), save_depth + 1);
        }

        let _ = canvas.total_matrix();
        let _ = canvas.clip_bounds();

        canvas.restore_to_count(1);
        assert_eq!(canvas.save_count(), 1);
        canvas.flush();
    }

    // Drawing must never resize or reallocate the backing store.
    assert_eq!(surface.pixels().len(), expected_len);
});
