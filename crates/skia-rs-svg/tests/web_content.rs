//! Rendering and sizing of SVG as it is written for the web: documents with
//! a DOCTYPE, sizes left to the viewBox, masks, patterns, filters, nested
//! viewports and embedder-supplied fonts.

use skia_rs_canvas::Surface;
use skia_rs_svg::{
    SvgFontProvider, SvgFontQuery, SvgRenderOptions, parse_svg, render_svg_to_surface,
    render_svg_with_options,
};
use skia_rs_text::TypefaceRef;
use std::fmt::Write;
use std::sync::Mutex;

const NS: &str = r#"xmlns="http://www.w3.org/2000/svg""#;

/// Render `svg` onto a transparent `width`×`height` surface.
fn render(svg: &str, width: i32, height: i32) -> Surface {
    let dom = parse_svg(svg).expect("parses");
    let mut surface = Surface::new_raster_n32_premul(width, height).expect("surface");
    render_svg_to_surface(&dom, &mut surface);
    surface
}

/// The premultiplied RGBA pixel at (`x`, `y`).
fn pixel(surface: &Surface, x: usize, y: usize) -> [u8; 4] {
    let width = usize::try_from(surface.width()).expect("width");
    let offset = (y * width + x) * 4;
    surface.pixels()[offset..offset + 4]
        .try_into()
        .expect("pixel")
}

/// Render `svg` like [`render`], allowing only `max_pixel_work` pixels of work.
fn render_with_pixel_work(svg: &str, width: i32, height: i32, max_pixel_work: u64) -> Surface {
    let dom = parse_svg(svg).expect("parses");
    let mut surface = Surface::new_raster_n32_premul(width, height).expect("surface");
    render_svg_with_options(
        &dom,
        &mut surface.canvas(),
        &SvgRenderOptions {
            max_pixel_work: Some(max_pixel_work),
            ..SvgRenderOptions::default()
        },
    );
    surface
}

/// Render `svg` like [`render`], stopping at `deadline` from now.
fn render_with_deadline(
    svg: &str,
    width: i32,
    height: i32,
    deadline: std::time::Duration,
) -> Surface {
    let dom = parse_svg(svg).expect("parses");
    let mut surface = Surface::new_raster_n32_premul(width, height).expect("surface");
    render_svg_with_options(
        &dom,
        &mut surface.canvas(),
        &SvgRenderOptions {
            deadline: Some(std::time::Instant::now() + deadline),
            ..SvgRenderOptions::default()
        },
    );
    surface
}

/// Pixel work for the tests that only check rendering stops: small enough
/// to exhaust quickly in an unoptimized build.
const SMALL_PIXEL_WORK: u64 = 1 << 24;

fn natural_size(svg: &str) -> (f32, f32) {
    parse_svg(svg).expect("parses").intrinsic_size()
}

const RED: [u8; 4] = [255, 0, 0, 255];
const BLUE: [u8; 4] = [0, 0, 255, 255];
const CLEAR: [u8; 4] = [0, 0, 0, 0];

#[test]
fn document_with_doctype_parses() {
    let svg = format!(
        r#"<?xml version="1.0"?>
        <!DOCTYPE svg PUBLIC "-//W3C//DTD SVG 1.1//EN" "http://www.w3.org/Graphics/SVG/1.1/DTD/svg11.dtd">
        <svg {NS} width="10" height="10"><rect width="10" height="10" fill="red"/></svg>"#
    );
    assert_eq!(pixel(&render(&svg, 10, 10), 5, 5), RED);
}

#[test]
fn internal_entities_are_expanded() {
    let svg = format!(
        r#"<?xml version="1.0"?>
        <!DOCTYPE svg [<!ENTITY paint "blue">]>
        <svg {NS} width="10" height="10"><rect width="10" height="10" fill="&paint;"/></svg>"#
    );
    assert_eq!(pixel(&render(&svg, 10, 10), 5, 5), BLUE);
}

#[test]
fn entity_reference_loop_is_an_error() {
    let svg = format!(
        r#"<!DOCTYPE svg [<!ENTITY a "&b;"><!ENTITY b "&a;">]>
        <svg {NS}><text>&a;</text></svg>"#
    );
    assert!(parse_svg(&svg).is_err());
}

#[test]
fn natural_size_uses_absolute_width_and_height() {
    assert_eq!(
        natural_size(&format!(r#"<svg {NS} width="40" height="1in"/>"#)),
        (40.0, 96.0)
    );
}

#[test]
fn natural_size_falls_back_to_view_box() {
    assert_eq!(
        natural_size(&format!(r#"<svg {NS} viewBox="0 0 200 50"/>"#)),
        (200.0, 50.0)
    );
}

#[test]
fn natural_size_keeps_view_box_ratio_for_one_given_dimension() {
    assert_eq!(
        natural_size(&format!(r#"<svg {NS} width="100" viewBox="0 0 200 50"/>"#)),
        (100.0, 25.0)
    );
    assert_eq!(
        natural_size(&format!(r#"<svg {NS} height="100" viewBox="0 0 200 50"/>"#)),
        (400.0, 100.0)
    );
}

#[test]
fn natural_size_keeps_an_explicit_zero() {
    assert_eq!(
        natural_size(&format!(
            r#"<svg {NS} width="0" height="0" viewBox="0 0 200 50"/>"#
        )),
        (0.0, 0.0)
    );
    assert_eq!(
        natural_size(&format!(r#"<svg {NS} width="0" viewBox="0 0 200 50"/>"#)),
        (0.0, 0.0)
    );
    assert_eq!(
        natural_size(&format!(r#"<svg {NS} width="-5" height="20"/>"#)),
        (300.0, 20.0)
    );
}

#[test]
fn natural_size_defaults_to_300_by_150() {
    assert_eq!(natural_size(&format!("<svg {NS}/>")), (300.0, 150.0));
    assert_eq!(
        natural_size(&format!(r#"<svg {NS} width="20"/>"#)),
        (20.0, 150.0)
    );
}

#[test]
fn natural_size_ignores_percentages_and_junk() {
    assert_eq!(
        natural_size(&format!(
            r#"<svg {NS} width="100%" height="auto" viewBox="0 0 80 40"/>"#
        )),
        (80.0, 40.0)
    );
    assert_eq!(
        natural_size(&format!(r#"<svg {NS} width="-5" height="auto"/>"#)),
        (300.0, 150.0)
    );
}

#[test]
fn luminance_mask_hides_where_mask_is_black_or_absent() {
    // White left half shows, black middle hides, and the right quarter is
    // outside any mask content.
    let svg = format!(
        r#"<svg {NS} width="40" height="10">
            <mask id="m" maskUnits="userSpaceOnUse" x="0" y="0" width="40" height="10">
                <rect width="20" height="10" fill="white"/>
                <rect x="20" width="10" height="10" fill="black"/>
            </mask>
            <rect width="40" height="10" fill="red" mask="url(#m)"/>
        </svg>"#
    );
    let surface = render(&svg, 40, 10);
    assert_eq!(pixel(&surface, 10, 5), RED);
    assert_eq!(pixel(&surface, 25, 5), CLEAR);
    assert_eq!(pixel(&surface, 35, 5), CLEAR);
}

#[test]
fn mask_content_is_not_drawn_itself() {
    let svg = format!(
        r#"<svg {NS} width="10" height="10">
            <mask id="m"><rect width="10" height="10" fill="white"/></mask>
        </svg>"#
    );
    assert_eq!(pixel(&render(&svg, 10, 10), 5, 5), CLEAR);
}

#[test]
fn self_referencing_mask_terminates() {
    let svg = format!(
        r#"<svg {NS} width="10" height="10">
            <mask id="m"><rect width="10" height="10" fill="white" mask="url(#m)"/></mask>
            <rect width="10" height="10" fill="red" mask="url(#m)"/>
        </svg>"#
    );
    // The mask's own content is a reference cycle and draws nothing, so the
    // mask hides the rect.
    assert_eq!(pixel(&render(&svg, 10, 10), 5, 5), CLEAR);
}

#[test]
fn pattern_fill_tiles() {
    let svg = format!(
        r#"<svg {NS} width="40" height="40">
            <pattern id="p" width="20" height="20" patternUnits="userSpaceOnUse">
                <rect width="10" height="10" fill="blue"/>
            </pattern>
            <rect width="40" height="40" fill="url(#p)"/>
        </svg>"#
    );
    let surface = render(&svg, 40, 40);
    for (x, y) in [(5, 5), (25, 5), (5, 25), (25, 25)] {
        assert_eq!(pixel(&surface, x, y), BLUE, "tile at ({x}, {y})");
    }
    for (x, y) in [(15, 5), (5, 15), (35, 35)] {
        assert_eq!(pixel(&surface, x, y), CLEAR, "gap at ({x}, {y})");
    }
}

#[test]
fn pattern_tile_follows_the_canvas_scale() {
    // Drawn at 4x, the tile edge must stay sharp instead of being a scaled-up
    // 20-pixel tile.
    let svg = format!(
        r#"<svg {NS} width="20" height="20">
            <pattern id="p" width="20" height="20" patternUnits="userSpaceOnUse">
                <rect width="10" height="20" fill="blue"/>
            </pattern>
            <rect width="20" height="20" fill="url(#p)"/>
        </svg>"#
    );
    let surface = render(&svg, 80, 80);
    assert_eq!(pixel(&surface, 37, 40), BLUE);
    assert_eq!(pixel(&surface, 42, 40), CLEAR);
}

#[test]
fn pattern_with_empty_tile_paints_nothing() {
    let svg = format!(
        r#"<svg {NS} width="10" height="10">
            <pattern id="p"><rect width="10" height="10" fill="blue"/></pattern>
            <rect width="10" height="10" fill="url(#p) red"/>
        </svg>"#
    );
    assert_eq!(pixel(&render(&svg, 10, 10), 5, 5), CLEAR);
}

#[test]
fn gaussian_blur_spreads_past_the_shape() {
    let svg = format!(
        r#"<svg {NS} width="60" height="60">
            <filter id="f"><feGaussianBlur stdDeviation="4"/></filter>
            <rect x="20" y="20" width="20" height="20" fill="red" filter="url(#f)"/>
        </svg>"#
    );
    let surface = render(&svg, 60, 60);
    // (Inside the default filter region, which ends 2 units past the
    // shape: the blur is cropped there.)
    let outside = pixel(&surface, 19, 30);
    assert!(
        outside[3] > 0 && outside[3] < 255,
        "expected a partly covered pixel beside the shape, got {outside:?}"
    );
    assert!(pixel(&surface, 30, 30)[3] > 200);
    assert_eq!(pixel(&surface, 2, 2), CLEAR);
}

#[test]
fn offset_filter_moves_the_shape() {
    let svg = format!(
        r#"<svg {NS} width="40" height="20">
            <filter id="f" x="0" y="0" width="300%" height="100%"><feOffset dx="20"/></filter>
            <rect width="10" height="20" fill="red" filter="url(#f)"/>
        </svg>"#
    );
    let surface = render(&svg, 40, 20);
    assert_eq!(pixel(&surface, 5, 10), CLEAR);
    assert_eq!(pixel(&surface, 25, 10), RED);
}

#[test]
fn unsupported_filter_primitive_leaves_the_shape_unfiltered() {
    let svg = format!(
        r#"<svg {NS} width="10" height="10">
            <filter id="f"><feTurbulence baseFrequency="0.1"/></filter>
            <rect width="10" height="10" fill="red" filter="url(#f)"/>
        </svg>"#
    );
    assert_eq!(pixel(&render(&svg, 10, 10), 5, 5), RED);
}

#[test]
fn nested_svg_maps_its_view_box_into_its_viewport() {
    let svg = format!(
        r#"<svg {NS} width="40" height="40">
            <svg x="20" y="20" width="20" height="20" viewBox="0 0 10 10">
                <rect width="10" height="10" fill="red"/>
            </svg>
        </svg>"#
    );
    let surface = render(&svg, 40, 40);
    assert_eq!(pixel(&surface, 30, 30), RED);
    assert_eq!(pixel(&surface, 38, 38), RED);
    assert_eq!(pixel(&surface, 10, 10), CLEAR);
}

#[test]
fn nested_svg_clips_to_its_viewport() {
    let svg = format!(
        r#"<svg {NS} width="40" height="40">
            <svg x="10" y="10" width="10" height="10">
                <rect width="100" height="100" fill="red"/>
            </svg>
        </svg>"#
    );
    let surface = render(&svg, 40, 40);
    assert_eq!(pixel(&surface, 15, 15), RED);
    assert_eq!(pixel(&surface, 30, 30), CLEAR);
}

#[test]
fn symbol_renders_only_through_use() {
    let svg = format!(
        r##"<svg {NS} width="40" height="20">
            <symbol id="s"><rect width="10" height="10" fill="red"/></symbol>
            <use href="#s" x="20"/>
        </svg>"##
    );
    let surface = render(&svg, 40, 20);
    assert_eq!(pixel(&surface, 5, 5), CLEAR);
    assert_eq!(pixel(&surface, 25, 5), RED);
}

/// Records the queries it gets and resolves none of them.
#[derive(Default)]
struct RecordingFonts(Mutex<Vec<SvgFontQuery>>);

impl SvgFontProvider for RecordingFonts {
    fn typeface(&self, query: &SvgFontQuery) -> Option<TypefaceRef> {
        self.0.lock().expect("lock").push(query.clone());
        None
    }
}

#[test]
fn font_provider_is_asked_for_each_text_element() {
    let svg = format!(
        r#"<svg {NS} width="100" height="40">
            <text y="20" font-family="'Fira Sans', Arial, sans-serif" font-weight="bold"
                  font-style="italic">a</text>
            <text y="40">b</text>
        </svg>"#
    );
    let dom = parse_svg(&svg).expect("parses");
    let fonts = RecordingFonts::default();
    let mut surface = Surface::new_raster_n32_premul(100, 40).expect("surface");
    render_svg_with_options(
        &dom,
        &mut surface.canvas(),
        &SvgRenderOptions {
            font_provider: Some(&fonts),
            ..SvgRenderOptions::default()
        },
    );
    assert_eq!(
        *fonts.0.lock().expect("lock"),
        [
            SvgFontQuery {
                families: vec!["Fira Sans".into(), "Arial".into(), "sans-serif".into()],
                weight: 700,
                italic: true,
            },
            SvgFontQuery {
                families: vec![],
                weight: 400,
                italic: false,
            },
        ]
    );
}

/// Run `f` on a thread with a 1 MiB stack, smaller than an embedder's worker
/// thread typically has, so that deep recursion fails the test instead of
/// passing on a large main-thread stack.
fn on_small_stack<T: Send + 'static>(f: impl FnOnce() -> T + Send + 'static) -> T {
    std::thread::Builder::new()
        .stack_size(1024 * 1024)
        .spawn(f)
        .expect("spawn")
        .join()
        .expect("no panic")
}

#[test]
fn deeply_nested_document_is_rejected_instead_of_overflowing_the_stack() {
    let svg = format!(
        "<svg {NS}>{}{}</svg>",
        "<g>".repeat(100_000),
        "</g>".repeat(100_000)
    );
    assert!(on_small_stack(move || parse_svg(&svg).is_err()));
}

#[test]
fn moderately_nested_document_renders() {
    let svg = format!(
        r#"<svg {NS} width="10" height="10">{}<rect width="10" height="10" fill="red"/>{}</svg>"#,
        "<g>".repeat(120),
        "</g>".repeat(120)
    );
    let surface = on_small_stack(move || render(&svg, 10, 10));
    assert_eq!(pixel(&surface, 5, 5), RED);
}

#[test]
fn use_chain_through_deep_subtrees_does_not_overflow_the_stack() {
    // 60 levels of <use>, each reached through 100 nested groups: 6 000
    // nested elements if followed all the way down.
    let mut svg = format!(
        r#"<svg {NS} width="10" height="10"><defs><rect id="l0" width="10" height="10" fill="red"/>"#
    );
    for level in 1..=60 {
        write!(
            svg,
            r##"<g id="l{level}">{}<use href="#l{}"/>{}</g>"##,
            "<g>".repeat(100),
            level - 1,
            "</g>".repeat(100)
        )
        .expect("write to a string");
    }
    svg.push_str(r##"</defs><use href="#l60"/></svg>"##);
    let _ = on_small_stack(move || render(&svg, 10, 10));
}

#[test]
fn exponential_use_fan_out_finishes() {
    // Each level instantiates the previous one ten times: 10^30 rects.
    let mut svg =
        format!(r#"<svg {NS} width="10" height="10"><defs><rect id="l0" width="1" height="1"/>"#);
    for level in 1..=30 {
        let uses = format!(r##"<use href="#l{}"/>"##, level - 1).repeat(10);
        write!(svg, r#"<g id="l{level}">{uses}</g>"#).expect("write to a string");
    }
    svg.push_str(r##"</defs><use href="#l30"/></svg>"##);
    let _ = render(&svg, 10, 10);
}

/// Run `f` on a small stack and fail if it takes longer than `limit`.
fn finishes_within<T: Send + 'static>(
    limit: std::time::Duration,
    f: impl FnOnce() -> T + Send + 'static,
) -> T {
    let start = std::time::Instant::now();
    let result = on_small_stack(f);
    assert!(start.elapsed() < limit, "took {:?}", start.elapsed());
    result
}

/// The wall-clock bound for the "finishes" tests: 30 s, or 20 times that
/// in an instrumented build (`cargo llvm-cov` sets `cfg(coverage)`), where
/// rendering runs tens of times slower and the coverage job's own timeout
/// guards against a hang.
const SECONDS_30: std::time::Duration =
    std::time::Duration::from_secs(if cfg!(coverage) { 600 } else { 30 });

#[test]
fn long_filter_chain_is_ignored_instead_of_overflowing_the_stack() {
    let svg = format!(
        r#"<svg {NS} width="10" height="10"><filter id="f">{}</filter>
            <rect width="10" height="10" fill="red" filter="url(#f)"/></svg>"#,
        r#"<feOffset dx="0"/>"#.repeat(30_000)
    );
    let surface = finishes_within(SECONDS_30, move || render(&svg, 10, 10));
    assert_eq!(pixel(&surface, 5, 5), RED);
}

#[test]
fn self_referencing_pattern_fan_out_finishes() {
    let rects = r#"<rect width="2000" height="2000" fill="url(#p)"/>"#.repeat(4);
    let svg = format!(
        r#"<svg {NS} width="100" height="100">
            <pattern id="p" patternUnits="userSpaceOnUse" width="2000" height="2000">{rects}</pattern>
            <rect width="100" height="100" fill="url(#p)"/>
        </svg>"#
    );
    let _ = finishes_within(SECONDS_30, move || {
        render_with_pixel_work(&svg, 100, 100, SMALL_PIXEL_WORK)
    });
}

#[test]
fn chained_pattern_fan_out_finishes() {
    // Eight patterns, each filling four large rects with the next one.
    let mut patterns = String::new();
    for level in 0..8 {
        let rects = format!(
            r#"<rect width="2000" height="2000" fill="url(#p{})"/>"#,
            level + 1
        )
        .repeat(4);
        write!(
            patterns,
            r#"<pattern id="p{level}" patternUnits="userSpaceOnUse" width="2000" height="2000">{rects}</pattern>"#
        )
        .expect("write to a string");
    }
    let svg = format!(
        r#"<svg {NS} width="100" height="100">{patterns}
            <rect width="100" height="100" fill="url(#p0)"/></svg>"#
    );
    let _ = finishes_within(SECONDS_30, move || {
        render_with_pixel_work(&svg, 100, 100, SMALL_PIXEL_WORK)
    });
}

#[test]
fn self_referencing_mask_fan_out_finishes() {
    let rects = r#"<rect width="200" height="200" fill="white" mask="url(#m)"/>"#.repeat(5);
    let svg = format!(
        r#"<svg {NS} width="200" height="200">
            <mask id="m" maskUnits="userSpaceOnUse" width="200" height="200">{rects}</mask>
            <rect width="200" height="200" fill="red" mask="url(#m)"/>
        </svg>"#
    );
    let _ = finishes_within(SECONDS_30, move || {
        render_with_pixel_work(&svg, 200, 200, SMALL_PIXEL_WORK)
    });
}

#[test]
fn chained_mask_fan_out_finishes() {
    let mut masks = String::new();
    for level in 0..8 {
        let rects = format!(
            r#"<rect width="200" height="200" fill="white" mask="url(#m{})"/>"#,
            level + 1
        )
        .repeat(5);
        write!(
            masks,
            r#"<mask id="m{level}" maskUnits="userSpaceOnUse" width="200" height="200">{rects}</mask>"#
        )
        .expect("write to a string");
    }
    let svg = format!(
        r#"<svg {NS} width="200" height="200">{masks}
            <rect width="200" height="200" fill="red" mask="url(#m0)"/></svg>"#
    );
    let _ = finishes_within(SECONDS_30, move || {
        render_with_pixel_work(&svg, 200, 200, SMALL_PIXEL_WORK)
    });
}

#[test]
fn natural_size_derived_from_an_extreme_view_box_is_finite() {
    let (width, height) = natural_size(&format!(
        r#"<svg {NS} width="1e30" viewBox="0 0 1e-30 1"/>"#
    ));
    assert!(width.is_finite() && height.is_finite());
    let (width, height) = natural_size(&format!(
        r#"<svg {NS} height="1e30" viewBox="0 0 1e30 1e-30"/>"#
    ));
    assert!(width.is_finite() && height.is_finite());
}

#[test]
fn many_opacity_groups_and_masks_all_draw() {
    // Like a drawing exported from an editor: hundreds of small translucent
    // groups and masked shapes on a large canvas.
    let mut body = String::from(
        // (Its region starts at the origin: with the default x/y of -10% of
        // the viewport it would end 60 units short of the canvas edge.)
        r#"<mask id="m" maskUnits="userSpaceOnUse" x="0" y="0" width="600" height="600"><rect width="600" height="600" fill="white"/></mask>"#,
    );
    for n in 0..144 {
        let (x, y) = ((n % 12) * 50, (n / 12) * 50);
        write!(
            body,
            r#"<g opacity="0.5"><rect x="{x}" y="{y}" width="20" height="20" fill="red"/><rect x="{x}" y="{y}" width="10" height="10" fill="red"/></g>"#
        )
        .expect("write to a string");
        let y = y + 25;
        write!(
            body,
            r#"<rect x="{x}" y="{y}" width="20" height="20" fill="blue" mask="url(#m)"/>"#
        )
        .expect("write to a string");
    }
    let svg = format!(r#"<svg {NS} width="600" height="600">{body}</svg>"#);
    let surface = finishes_within(SECONDS_30, move || render(&svg, 600, 600));
    // The last group and the last masked rect are drawn.
    let (x, y) = ((143 % 12) * 50, (143 / 12) * 50);
    assert!(pixel(&surface, x + 15, y + 15)[3] > 0, "last opacity group");
    assert_eq!(pixel(&surface, x + 10, y + 35), BLUE, "last masked rect");
}

#[test]
fn many_heavily_filtered_elements_finish() {
    let blurs = r#"<feGaussianBlur stdDeviation="5"/>"#.repeat(16);
    let rects = r#"<rect width="1" height="1" filter="url(#f)"/>"#.repeat(200);
    let svg = format!(
        r#"<svg {NS} width="1000" height="1000"><filter id="f">{blurs}</filter>{rects}</svg>"#
    );
    let _ = finishes_within(SECONDS_30, move || {
        render_with_deadline(&svg, 1000, 1000, std::time::Duration::from_secs(1))
    });
}

#[test]
fn exponential_use_fan_out_of_large_shapes_finishes() {
    // Each level instantiates the previous one ten times; every rect covers
    // the whole canvas.
    let mut svg = format!(
        r#"<svg {NS} width="500" height="500"><defs><rect id="l0" width="500" height="500" fill="red"/>"#
    );
    for level in 1..=8 {
        let uses = format!(r##"<use href="#l{}"/>"##, level - 1).repeat(10);
        write!(svg, r#"<g id="l{level}">{uses}</g>"#).expect("write to a string");
    }
    svg.push_str(r##"</defs><use href="#l8"/></svg>"##);
    let _ = finishes_within(SECONDS_30, move || {
        render_with_pixel_work(&svg, 500, 500, SMALL_PIXEL_WORK)
    });
}

#[test]
fn work_that_no_longer_fits_is_skipped() {
    // Each large rect covers the 100x100 canvas: 10_000 pixels of work. The
    // small one covers 100.
    let svg = format!(
        r#"<svg {NS} width="100" height="100">
            <rect width="100" height="100" fill="red"/>
            <rect width="100" height="100" fill="blue"/>
            <rect width="10" height="10" fill="blue"/>
        </svg>"#
    );
    let surface = render_with_pixel_work(&svg, 100, 100, 15_000);
    assert_eq!(
        pixel(&surface, 50, 50),
        RED,
        "the second large rect is skipped"
    );
    assert_eq!(pixel(&surface, 5, 5), BLUE, "the small rect still fits");
    let surface = render_with_pixel_work(&svg, 100, 100, 25_000);
    assert_eq!(pixel(&surface, 50, 50), BLUE);
}

/// `<use>` fan-out to a million instances of `element`.
fn use_fan_out(element: &str, size: u32) -> String {
    let mut svg =
        format!(r#"<svg {NS} width="{size}" height="{size}"><defs><g id="l0">{element}</g>"#);
    for level in 1..=6 {
        let uses = format!(r##"<use href="#l{}"/>"##, level - 1).repeat(10);
        write!(svg, r#"<g id="l{level}">{uses}</g>"#).expect("write to a string");
    }
    svg.push_str(r##"</defs><use href="#l6"/></svg>"##);
    svg
}

#[test]
fn deadline_stops_work_that_pixel_work_does_not_count() {
    // Polygons and clip paths are not charged by their area, so a million
    // of them would take hours; the deadline ends rendering.
    let polygons = use_fan_out(
        r#"<polygon points="0,0 500,0 500,500 0,500" fill="red"/>"#,
        500,
    );
    let clipped = use_fan_out(
        r#"<clipPath id="c"><circle cx="250" cy="250" r="200"/></clipPath><rect width="1" height="1" clip-path="url(#c)"/>"#,
        500,
    );
    for svg in [polygons, clipped] {
        let surface = finishes_within(SECONDS_30, move || {
            render_with_deadline(&svg, 500, 500, std::time::Duration::from_secs(1))
        });
        drop(surface);
    }
}

#[test]
fn image_reused_through_use_is_decoded_once() {
    // A 1x1 PNG.
    const PNG: &str = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8DwHwAFBQIAX8jx0gAAAABJRU5ErkJggg==";
    let image = format!(r#"<image href="data:image/png;base64,{PNG}" width="10" height="10"/>"#);
    let mut svg = format!(r#"<svg {NS} width="10" height="10"><defs><g id="l0">{image}</g>"#);
    for level in 1..=4 {
        let uses = format!(r##"<use href="#l{}"/>"##, level - 1).repeat(10);
        write!(svg, r#"<g id="l{level}">{uses}</g>"#).expect("write to a string");
    }
    svg.push_str(r##"</defs><use href="#l4"/></svg>"##);
    let surface = finishes_within(SECONDS_30, move || render(&svg, 10, 10));
    assert!(pixel(&surface, 5, 5)[3] > 0, "the image is drawn");
}

#[test]
fn layers_are_charged_to_the_pixel_work() {
    // Fifty translucent groups, each a content-sized (here canvas-sized)
    // layer around a canvas-sized rect: 10_000 pixels of work for the rect
    // and 10_000 for the layer.
    let groups = r#"<g opacity="0.5"><rect width="100" height="100" fill="red"/></g>"#.repeat(50);
    let svg = format!(r#"<svg {NS} width="100" height="100">{groups}</svg>"#);
    let dom = parse_svg(&svg).expect("parses");
    let render = |max_pixel_work| {
        let mut surface = Surface::new_raster_n32_premul(100, 100).expect("surface");
        render_svg_with_options(
            &dom,
            &mut surface.canvas(),
            &SvgRenderOptions::default().with_max_pixel_work(max_pixel_work),
        )
        .budget_exceeded
    };
    // Enough for the rects and the layers: all of it is drawn.
    assert!(!render(50 * 20_000));
    // Enough for the rects only: the layers were drawn for free before.
    assert!(render(50 * 10_000));
}

#[test]
fn very_long_selector_is_ignored_instead_of_overflowing_the_stack() {
    let svg = format!(
        r#"<svg {NS} width="10" height="10"><style>{}rect{{fill:blue}} rect{{fill:red}}</style>
            <rect width="10" height="10"/></svg>"#,
        "g ".repeat(20_000)
    );
    let surface = finishes_within(SECONDS_30, move || render(&svg, 10, 10));
    assert_eq!(pixel(&surface, 5, 5), RED);
}

#[test]
fn large_stylesheet_on_a_large_document_finishes() {
    let rules = "x g { fill: red }".repeat(5000);
    let nested_open = "<g>".repeat(120);
    let nested_close = "</g>".repeat(120);
    let groups = "<g/>".repeat(5000);
    let svg = format!(
        r#"<svg {NS} width="10" height="10"><style>{rules}</style>{nested_open}{groups}{nested_close}</svg>"#
    );
    let _ = finishes_within(SECONDS_30, move || render(&svg, 10, 10));
}

#[test]
fn deeply_nested_layers_finish() {
    let rect = r#"<rect width="500" height="500" fill="red"/>"#;
    for attribute in [
        r#"opacity="0.9""#,
        r#"mask="url(#m)""#,
        r#"filter="url(#f)""#,
    ] {
        let open = format!("<g {attribute}>").repeat(120);
        let close = "</g>".repeat(120);
        let svg = format!(
            r#"<svg {NS} width="500" height="500">
                <mask id="m"><rect width="500" height="500" fill="white"/></mask>
                <filter id="f"><feGaussianBlur stdDeviation="2"/></filter>
                {open}{rect}{close}</svg>"#
        );
        let _ = finishes_within(SECONDS_30, move || render(&svg, 500, 500));
    }
}

#[test]
fn image_formats_without_a_reliable_size_are_not_decoded() {
    // An ICO directory entry can claim 16x16 for any embedded image.
    let svg = format!(
        r#"<svg {NS} width="10" height="10"><image href="data:image/x-icon;base64,AAABAAEAEBAAAAEAIAAoBQAAFgAAACgAAAAQAAAAIAAAAAEAIAAAAAAAAAUAAAAAAAAAAAAAAAAAAAAAAAD/AAD/" width="10" height="10"/></svg>"#
    );
    assert_eq!(pixel(&render(&svg, 10, 10), 5, 5), CLEAR);
}

#[test]
fn masks_and_translucent_groups_draw_on_a_large_canvas() {
    let svg = format!(
        r#"<svg {NS} width="5120" height="2880">
            <mask id="m"><rect width="5120" height="2880" fill="white"/></mask>
            <rect width="10" height="10" fill="red" mask="url(#m)"/>
            <g opacity="0.5"><g opacity="0.5"><g opacity="0.5">
                <rect x="20" width="10" height="10" fill="red"/>
            </g></g></g></svg>"#
    );
    let surface = render(&svg, 5120, 2880);
    assert_eq!(pixel(&surface, 5, 5), RED);
    assert_ne!(pixel(&surface, 25, 5), CLEAR);
}

#[test]
fn transparent_group_stays_hidden_under_many_translucent_groups() {
    let open = r#"<g opacity="0.99">"#.repeat(20);
    let close = "</g>".repeat(20);
    let svg = format!(
        r#"<svg {NS} width="500" height="500">{open}<g opacity="0">
            <rect width="10" height="10" fill="red"/><rect x="5" width="10" height="10" fill="red"/>
            </g>{close}</svg>"#
    );
    assert_eq!(pixel(&render(&svg, 500, 500), 2, 2), CLEAR);
}

#[test]
fn non_finite_opacity_is_ignored() {
    let svg = format!(
        r#"<svg {NS} width="10" height="10"><rect width="10" height="10" fill="red" opacity="NaN"/></svg>"#
    );
    assert_eq!(pixel(&render(&svg, 10, 10), 5, 5), RED);
}
