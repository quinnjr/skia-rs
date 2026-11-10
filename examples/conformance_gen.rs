//! Conformance test image generator.
//!
//! Renders a fixed set of drawing test cases with the software (raster)
//! backend and writes each one as `<name>.png`. Raster is the only backend
//! this generator drives; it does not render through any GPU backend.
//!
//! The images are meant to be diffed between two builds (for example before
//! and after a change), e.g. with `ImageMagick`:
//!
//! ```text
//! compare -metric RMSE before/solid_rect.png after/solid_rect.png null:
//! ```
//!
//! Usage:
//!   cargo run --example `conformance_gen` -- --output-dir `conformance_output`

#![allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    reason = "demo drawing code converts small, non-negative loop indices and colour channels in 0..=255 between integer and float types; the values are far inside every type's exact range"
)]
#![allow(
    clippy::suboptimal_flops,
    reason = "demo geometry is written as plain `a + b * c` so the formulas read like the maths they illustrate; fused multiply-add precision is irrelevant here"
)]

use skia_rs_canvas::Surface;
use skia_rs_codec::{Image, ImageEncoder, ImageInfo, PngEncoder};
use skia_rs_core::{AlphaType, Color, ColorType, Point, Rect};
use skia_rs_paint::{Paint, Style};
use skia_rs_path::{FillType, PathBuilder};

use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::ExitCode;

/// Test case definition.
struct TestCase {
    name: &'static str,
    width: i32,
    height: i32,
    draw: fn(&mut Surface),
}

const USAGE: &str = "usage: conformance_gen [--output-dir <dir>]";

/// Parse the command line. Unknown arguments are errors rather than being
/// silently ignored.
fn parse_args(args: &[String]) -> Result<PathBuf, String> {
    let mut output_dir = PathBuf::from("conformance_output");

    let mut iter = args.iter();
    while let Some(arg) = iter.next() {
        match arg.as_str() {
            "--output-dir" => {
                let Some(dir) = iter.next() else {
                    return Err("--output-dir requires a value".to_string());
                };
                output_dir = PathBuf::from(dir);
            }
            "--backend" => {
                return Err(
                    "--backend is not supported: this generator only renders with the raster backend"
                        .to_string(),
                );
            }
            other => {
                return Err(format!("unknown argument '{other}'"));
            }
        }
    }

    Ok(output_dir)
}

/// Encode a surface's pixels as a PNG file at `path`.
fn write_png(surface: &Surface, path: &Path) -> Result<(), String> {
    let width = surface.width();
    let height = surface.height();
    let row_bytes = usize::try_from(width)
        .ok()
        .and_then(|w| w.checked_mul(4))
        .ok_or_else(|| format!("invalid surface width {width}"))?;

    let info = ImageInfo::new(width, height, ColorType::Rgba8888, AlphaType::Premul);
    let image = Image::from_raster_data(&info, surface.pixels(), row_bytes)
        .ok_or_else(|| "surface pixels do not match its dimensions".to_string())?;
    let png = PngEncoder::new()
        .encode_bytes(&image)
        .map_err(|e| format!("failed to encode PNG: {e}"))?;

    fs::write(path, png).map_err(|e| format!("failed to write {}: {e}", path.display()))
}

fn test_cases() -> Vec<TestCase> {
    let case = |name, draw| TestCase {
        name,
        width: 200,
        height: 200,
        draw,
    };

    vec![
        case("solid_rect", draw_solid_rect as fn(&mut Surface)),
        case("stroked_rect", draw_stroked_rect),
        case("circle_fill", draw_circle_fill),
        case("circle_stroke", draw_circle_stroke),
        case("oval", draw_oval),
        case("lines", draw_lines),
        case("path_triangle", draw_path_triangle),
        case("path_star", draw_path_star),
        case("path_bezier", draw_path_bezier),
        case("overlapping_shapes", draw_overlapping_shapes),
        case("antialiased_shapes", draw_antialiased_shapes),
        case("alpha_blending", draw_alpha_blending),
        case("stroke_widths", draw_stroke_widths),
        case("nested_paths", draw_nested_paths),
        case("rounded_rect", draw_rounded_rect),
    ]
}

fn run(output_dir: &Path) -> Result<usize, String> {
    fs::create_dir_all(output_dir)
        .map_err(|e| format!("failed to create {}: {e}", output_dir.display()))?;

    let test_cases = test_cases();

    for test in &test_cases {
        let mut surface = Surface::new_raster_n32_premul(test.width, test.height)
            .ok_or_else(|| format!("{}: failed to create surface", test.name))?;

        // Clear with white
        {
            let mut canvas = surface.canvas();
            canvas.clear(Color::WHITE);
        }

        // Run the draw function
        (test.draw)(&mut surface);

        let output_path = output_dir.join(format!("{}.png", test.name));
        write_png(&surface, &output_path).map_err(|e| format!("{}: {e}", test.name))?;

        println!("Generated {}", output_path.display());
    }

    Ok(test_cases.len())
}

fn main() -> ExitCode {
    let args: Vec<String> = env::args().skip(1).collect();

    let output_dir = match parse_args(&args) {
        Ok(dir) => dir,
        Err(message) => {
            eprintln!("error: {message}");
            eprintln!("{USAGE}");
            return ExitCode::from(2);
        }
    };

    println!("Conformance Test Generator (raster backend)");
    println!("Output: {}", output_dir.display());

    match run(&output_dir) {
        Ok(count) => {
            println!("\nGenerated {count} test images");
            ExitCode::SUCCESS
        }
        Err(message) => {
            eprintln!("error: {message}");
            ExitCode::FAILURE
        }
    }
}

// =============================================================================
// Test Case Drawing Functions
// =============================================================================

fn draw_solid_rect(surface: &mut Surface) {
    let mut canvas = surface.canvas();
    let mut paint = Paint::new();
    paint.set_color32(Color::from_rgb(255, 0, 0));
    canvas.draw_rect(&Rect::from_xywh(50.0, 50.0, 100.0, 100.0), &paint);
}

fn draw_stroked_rect(surface: &mut Surface) {
    let mut canvas = surface.canvas();
    let mut paint = Paint::new();
    paint.set_color32(Color::from_rgb(0, 0, 255));
    paint.set_style(Style::Stroke);
    paint.set_stroke_width(4.0);
    canvas.draw_rect(&Rect::from_xywh(50.0, 50.0, 100.0, 100.0), &paint);
}

fn draw_circle_fill(surface: &mut Surface) {
    let mut canvas = surface.canvas();
    let mut paint = Paint::new();
    paint.set_color32(Color::from_rgb(0, 255, 0));
    canvas.draw_circle(Point::new(100.0, 100.0), 50.0, &paint);
}

fn draw_circle_stroke(surface: &mut Surface) {
    let mut canvas = surface.canvas();
    let mut paint = Paint::new();
    paint.set_color32(Color::from_rgb(255, 0, 255));
    paint.set_style(Style::Stroke);
    paint.set_stroke_width(3.0);
    canvas.draw_circle(Point::new(100.0, 100.0), 50.0, &paint);
}

fn draw_oval(surface: &mut Surface) {
    let mut canvas = surface.canvas();
    let mut paint = Paint::new();
    paint.set_color32(Color::from_rgb(255, 128, 0));
    canvas.draw_oval(&Rect::from_xywh(30.0, 60.0, 140.0, 80.0), &paint);
}

fn draw_lines(surface: &mut Surface) {
    let mut canvas = surface.canvas();
    let mut paint = Paint::new();
    paint.set_style(Style::Stroke);
    paint.set_stroke_width(2.0);

    for i in 0..10 {
        let color = Color::from_rgb((i * 25) as u8, 0, (255 - i * 25) as u8);
        paint.set_color32(color);
        let y = 20.0 + i as f32 * 18.0;
        canvas.draw_line(Point::new(20.0, y), Point::new(180.0, y + 40.0), &paint);
    }
}

fn draw_path_triangle(surface: &mut Surface) {
    let mut canvas = surface.canvas();

    let mut builder = PathBuilder::new();
    builder.move_to(100.0, 30.0);
    builder.line_to(170.0, 170.0);
    builder.line_to(30.0, 170.0);
    builder.close();

    let path = builder.build();
    let mut paint = Paint::new();
    paint.set_color32(Color::from_rgb(100, 150, 200));
    canvas.draw_path(&path, &paint);
}

fn draw_path_star(surface: &mut Surface) {
    let mut canvas = surface.canvas();

    let mut builder = PathBuilder::new();
    let cx = 100.0;
    let cy = 100.0;
    let outer_r = 80.0;
    let inner_r = 35.0;

    for i in 0..5 {
        let angle_outer = (i as f32 * 72.0 - 90.0).to_radians();
        let angle_inner = (i as f32 * 72.0 + 36.0 - 90.0).to_radians();

        let ox = cx + outer_r * angle_outer.cos();
        let oy = cy + outer_r * angle_outer.sin();
        let ix = cx + inner_r * angle_inner.cos();
        let iy = cy + inner_r * angle_inner.sin();

        if i == 0 {
            builder.move_to(ox, oy);
        } else {
            builder.line_to(ox, oy);
        }
        builder.line_to(ix, iy);
    }
    builder.close();

    let path = builder.build();
    let mut paint = Paint::new();
    paint.set_color32(Color::from_rgb(255, 215, 0)); // Gold
    canvas.draw_path(&path, &paint);
}

fn draw_path_bezier(surface: &mut Surface) {
    let mut canvas = surface.canvas();

    let mut builder = PathBuilder::new();
    builder.move_to(20.0, 100.0);
    builder.cubic_to(80.0, 20.0, 120.0, 180.0, 180.0, 100.0);

    let path = builder.build();
    let mut paint = Paint::new();
    paint.set_style(Style::Stroke);
    paint.set_stroke_width(4.0);
    paint.set_color32(Color::from_rgb(0, 100, 200));
    canvas.draw_path(&path, &paint);
}

fn draw_overlapping_shapes(surface: &mut Surface) {
    let mut canvas = surface.canvas();

    let mut paint = Paint::new();

    // Red rectangle
    paint.set_color32(Color::from_rgb(255, 0, 0));
    canvas.draw_rect(&Rect::from_xywh(30.0, 30.0, 100.0, 100.0), &paint);

    // Green circle (overlapping)
    paint.set_color32(Color::from_rgb(0, 255, 0));
    canvas.draw_circle(Point::new(130.0, 130.0), 60.0, &paint);

    // Blue rectangle (overlapping both)
    paint.set_color32(Color::from_rgb(0, 0, 255));
    canvas.draw_rect(&Rect::from_xywh(80.0, 80.0, 100.0, 100.0), &paint);
}

fn draw_antialiased_shapes(surface: &mut Surface) {
    let mut canvas = surface.canvas();
    let mut paint = Paint::new();
    paint.set_anti_alias(true);
    paint.set_color32(Color::from_rgb(50, 100, 150));

    // Diagonal line (shows AA effect)
    paint.set_style(Style::Stroke);
    paint.set_stroke_width(1.0);
    canvas.draw_line(Point::new(10.0, 10.0), Point::new(190.0, 190.0), &paint);

    // Small circles
    paint.set_style(Style::Fill);
    for i in 0..5 {
        let x = 30.0 + i as f32 * 35.0;
        canvas.draw_circle(Point::new(x, 50.0), 10.0, &paint);
    }
}

fn draw_alpha_blending(surface: &mut Surface) {
    let mut canvas = surface.canvas();
    let mut paint = Paint::new();

    // Background rectangle
    paint.set_color32(Color::from_rgb(200, 200, 200));
    canvas.draw_rect(&Rect::from_xywh(20.0, 20.0, 160.0, 160.0), &paint);

    // Semi-transparent red
    paint.set_color32(Color::from_argb(128, 255, 0, 0));
    canvas.draw_circle(Point::new(80.0, 100.0), 50.0, &paint);

    // Semi-transparent blue
    paint.set_color32(Color::from_argb(128, 0, 0, 255));
    canvas.draw_circle(Point::new(120.0, 100.0), 50.0, &paint);
}

fn draw_stroke_widths(surface: &mut Surface) {
    let mut canvas = surface.canvas();
    let mut paint = Paint::new();
    paint.set_style(Style::Stroke);
    paint.set_color32(Color::from_rgb(0, 0, 0));

    let widths = [1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 10.0];

    for (i, &width) in widths.iter().enumerate() {
        let y = 20.0 + i as f32 * 25.0;
        paint.set_stroke_width(width);
        canvas.draw_line(Point::new(20.0, y), Point::new(180.0, y), &paint);
    }
}

fn draw_nested_paths(surface: &mut Surface) {
    let mut canvas = surface.canvas();

    // Outer rectangle with hole (using even-odd fill)
    let mut builder = PathBuilder::new();
    builder.fill_type(FillType::EvenOdd);
    builder.add_rect(&Rect::from_xywh(20.0, 20.0, 160.0, 160.0));
    builder.add_rect(&Rect::from_xywh(60.0, 60.0, 80.0, 80.0));

    let path = builder.build();
    let mut paint = Paint::new();
    paint.set_color32(Color::from_rgb(100, 200, 100));
    canvas.draw_path(&path, &paint);
}

fn draw_rounded_rect(surface: &mut Surface) {
    let mut canvas = surface.canvas();

    let mut builder = PathBuilder::new();
    builder.add_round_rect(&Rect::from_xywh(30.0, 30.0, 140.0, 140.0), 20.0, 20.0);

    let path = builder.build();

    let mut paint = Paint::new();
    paint.set_color32(Color::from_rgb(150, 100, 200));
    canvas.draw_path(&path, &paint);

    // Stroke outline
    paint.set_style(Style::Stroke);
    paint.set_stroke_width(3.0);
    paint.set_color32(Color::from_rgb(50, 0, 100));
    canvas.draw_path(&path, &paint);
}
