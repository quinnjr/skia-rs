//! Compare skia-rs performance against original Skia.
//!
//! This example times a set of skia-rs operations. No Skia numbers are built
//! in: to get a comparison, measure the same operations with the original
//! Skia library on the same machine and pass the results as a JSON file
//! mapping operation names to mean nanoseconds, for example
//! `{ "matrix_multiply": 4.8, "draw_rect": 950 }` (one entry per line).
//! Without a file, only skia-rs timings are reported.
//!
//! Usage:
//!   cargo run --example `skia_comparison` -p skia-rs-bench --release
//!   cargo run --example `skia_comparison` -p skia-rs-bench --release -- `skia_timings.json`
#![allow(
    clippy::cast_precision_loss,
    reason = "loop indices are bounded by small fixed ranges (5, 100); precision loss cannot occur in practice"
)]

use std::hint::black_box;

use skia_rs_bench::skia_comparison::{
    BenchmarkRunner, ComparisonReport, ComparisonResult,
    reference_timings::{self, ReferenceTimings},
};
use skia_rs_canvas::Surface;
use skia_rs_core::{Color, Matrix, Point, Rect};
use skia_rs_paint::Paint;
use skia_rs_path::PathBuilder;

fn run_core_benchmarks(
    report: &mut ComparisonReport,
    runner: &BenchmarkRunner,
    reference: &ReferenceTimings,
) {
    println!("Running core benchmarks...");

    // Matrix multiply
    let time = runner.run(|| {
        let a = Matrix::translate(black_box(10.0), black_box(20.0));
        let b = Matrix::rotate(black_box(0.5));
        black_box(a.concat(&b));
    });
    report.add(
        ComparisonResult::with_reference(
            "matrix_multiply",
            time,
            reference.get("matrix_multiply").copied(),
        )
        .with_notes("3x3 matrix concatenation"),
    );

    // Matrix invert
    let m = Matrix::translate(10.0, 20.0).concat(&Matrix::scale(2.0, 3.0));
    let time = runner.run(|| {
        black_box(black_box(&m).invert());
    });
    report.add(
        ComparisonResult::with_reference(
            "matrix_invert",
            time,
            reference.get("matrix_invert").copied(),
        )
        .with_notes("3x3 matrix inversion"),
    );

    // Point transform
    let m = Matrix::translate(10.0, 20.0);
    let p = Point::new(100.0, 200.0);
    let time = runner.run(|| {
        black_box(black_box(&m).map_point(black_box(p)));
    });
    report.add(
        ComparisonResult::with_reference(
            "point_transform",
            time,
            reference.get("point_transform").copied(),
        )
        .with_notes("Single point transform"),
    );
}

fn run_path_benchmarks(
    report: &mut ComparisonReport,
    runner: &BenchmarkRunner,
    reference: &ReferenceTimings,
) {
    println!("Running path benchmarks...");

    // Build a 100-line path
    let mut builder = PathBuilder::new();
    builder.move_to(0.0, 0.0);
    for i in 0..100 {
        builder.line_to(i as f32 * 10.0, (i % 2) as f32 * 50.0);
    }
    builder.close();
    let path = builder.build();

    // Path bounds
    let time = runner.run(|| {
        black_box(black_box(&path).bounds());
    });
    report.add(
        ComparisonResult::with_reference(
            "path_bounds",
            time,
            reference.get("path_bounds").copied(),
        )
        .with_notes("100-segment path bounds"),
    );

    // Path contains
    let query_point = Point::new(500.0, 25.0);
    let time = runner.run(|| {
        black_box(black_box(&path).contains(black_box(query_point)));
    });
    report.add(
        ComparisonResult::with_reference(
            "path_contains",
            time,
            reference.get("path_contains").copied(),
        )
        .with_notes("Point containment test"),
    );

    // Path construction
    let time = runner.run(|| {
        let mut b = PathBuilder::new();
        b.move_to(0.0, 0.0);
        for i in 0..100 {
            b.line_to(black_box(i as f32 * 10.0), black_box((i % 2) as f32 * 50.0));
        }
        b.close();
        black_box(b.build());
    });
    report.add(
        ComparisonResult::with_reference(
            "path_100_lines",
            time,
            reference.get("path_100_lines").copied(),
        )
        .with_notes("Build 100-line path"),
    );
}

fn run_surface_benchmarks(
    report: &mut ComparisonReport,
    runner: &BenchmarkRunner,
    reference: &ReferenceTimings,
) {
    println!("Running surface benchmarks...");

    // Surface creation - 256x256
    let time = runner.run(|| {
        black_box(Surface::new_raster_n32_premul(
            black_box(256),
            black_box(256),
        ));
    });
    report.add(
        ComparisonResult::with_reference(
            "surface_create_256",
            time,
            reference.get("surface_create_256").copied(),
        )
        .with_notes("256x256 RGBA surface"),
    );

    // Surface creation - 1080p
    let runner_slow = BenchmarkRunner::new().iterations(100).warmup(10);
    let time = runner_slow.run(|| {
        black_box(Surface::new_raster_n32_premul(
            black_box(1920),
            black_box(1080),
        ));
    });
    report.add(
        ComparisonResult::with_reference(
            "surface_create_1080p",
            time,
            reference.get("surface_create_1080p").copied(),
        )
        .with_notes("1920x1080 RGBA surface"),
    );

    // Surface clear
    let mut surface = Surface::new_raster_n32_premul(1920, 1080).unwrap();
    let time = runner_slow.run(|| {
        let mut canvas = surface.canvas();
        canvas.clear(black_box(Color::WHITE));
    });
    report.add(
        ComparisonResult::with_reference(
            "surface_clear",
            time,
            reference.get("surface_clear").copied(),
        )
        .with_notes("1080p clear"),
    );
}

fn run_drawing_benchmarks(
    report: &mut ComparisonReport,
    runner: &BenchmarkRunner,
    reference: &ReferenceTimings,
) {
    println!("Running drawing benchmarks...");

    let mut surface = Surface::new_raster_n32_premul(1000, 1000).unwrap();
    let fill_paint = Paint::new();
    let rect = Rect::from_xywh(100.0, 100.0, 200.0, 200.0);

    // Draw rect
    let time = runner.run(|| {
        let mut canvas = surface.canvas();
        canvas.draw_rect(black_box(&rect), black_box(&fill_paint));
    });
    report.add(
        ComparisonResult::with_reference("draw_rect", time, reference.get("draw_rect").copied())
            .with_notes("200x200 filled rect"),
    );

    // Draw circle
    let time = runner.run(|| {
        let mut canvas = surface.canvas();
        canvas.draw_circle(
            black_box(Point::new(500.0, 500.0)),
            black_box(100.0),
            black_box(&fill_paint),
        );
    });
    report.add(
        ComparisonResult::with_reference(
            "draw_circle",
            time,
            reference.get("draw_circle").copied(),
        )
        .with_notes("r=100 filled circle"),
    );

    // Draw star path
    let mut builder = PathBuilder::new();
    let cx = 500.0;
    let cy = 500.0;
    let outer: f32 = 100.0;
    let inner: f32 = 40.0;
    for i in 0..5 {
        let angle_o = (i as f32).mul_add(72.0, -90.0).to_radians();
        let angle_i = ((i as f32).mul_add(72.0, 36.0) - 90.0).to_radians();
        // Unfused, as Skia's own drawing of this star computes it.
        #[allow(clippy::suboptimal_flops, reason = "match Skia's unfused rounding")]
        let (ox, oy, ix, iy) = (
            cx + outer * angle_o.cos(),
            cy + outer * angle_o.sin(),
            cx + inner * angle_i.cos(),
            cy + inner * angle_i.sin(),
        );
        if i == 0 {
            builder.move_to(ox, oy);
        } else {
            builder.line_to(ox, oy);
        }
        builder.line_to(ix, iy);
    }
    builder.close();
    let star = builder.build();

    let time = runner.run(|| {
        let mut canvas = surface.canvas();
        canvas.draw_path(black_box(&star), black_box(&fill_paint));
    });
    report.add(
        ComparisonResult::with_reference(
            "draw_path_star",
            time,
            reference.get("draw_path_star").copied(),
        )
        .with_notes("10-vertex star"),
    );
}

fn load_reference() -> ReferenceTimings {
    let Some(path) = std::env::args().nth(1) else {
        println!("No Skia reference file given: reporting skia-rs timings only.\n");
        return ReferenceTimings::new();
    };

    match reference_timings::load_from_file(&path) {
        Ok(timings) => {
            println!(
                "Loaded {} Skia reference timings from {path}\n",
                timings.len()
            );
            timings
        }
        Err(e) => {
            eprintln!("Failed to read reference timings from {path}: {e}");
            std::process::exit(1);
        }
    }
}

fn main() {
    println!("skia-rs vs Skia Performance Comparison");
    println!("======================================\n");

    let reference = load_reference();
    let mut report = ComparisonReport::new();

    // Add system info
    report.set_metadata("platform", std::env::consts::OS);
    report.set_metadata("arch", std::env::consts::ARCH);
    report.set_metadata(
        "skia_reference",
        std::env::args()
            .nth(1)
            .unwrap_or_else(|| "none (skia-rs timings only)".to_string()),
    );

    let runner = BenchmarkRunner::new().iterations(1000).warmup(100);

    run_core_benchmarks(&mut report, &runner, &reference);
    run_path_benchmarks(&mut report, &runner, &reference);
    run_surface_benchmarks(&mut report, &runner, &reference);
    run_drawing_benchmarks(&mut report, &runner, &reference);

    // ==========================================================================
    // Generate Report
    // ==========================================================================
    println!("\n{}", report.format());

    // Save reports
    if let Err(e) = report.save("skia_comparison_report.md") {
        eprintln!("Failed to save markdown report: {e}");
    } else {
        println!("Saved: skia_comparison_report.md");
    }

    if let Err(e) = report.save_json("skia_comparison_report.json") {
        eprintln!("Failed to save JSON report: {e}");
    } else {
        println!("Saved: skia_comparison_report.json");
    }
}
