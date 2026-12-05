#![no_main]

use arbitrary::Arbitrary;
use libfuzzer_sys::fuzz_target;
use skia_rs_core::{Point, Rect, Scalar};

#[derive(Debug, Arbitrary)]
struct RectInput {
    left: Scalar,
    top: Scalar,
    right: Scalar,
    bottom: Scalar,
    // Second rect for operations
    left2: Scalar,
    top2: Scalar,
    right2: Scalar,
    bottom2: Scalar,
    // Point for contains test
    px: Scalar,
    py: Scalar,
    // Offsets
    dx: Scalar,
    dy: Scalar,
}

/// Coordinates are restricted to a range where sums and differences of two
/// values stay finite. With unbounded finite `f32`s, `right - left` or
/// `left + dx` legitimately overflows to infinity (e.g. `3e38 - -3e38`), and
/// the "result is finite" assertions below would fire on correct code.
fn in_range(v: Scalar) -> bool {
    v.is_finite() && v.abs() <= 1.0e6
}

fuzz_target!(|input: RectInput| {
    // Skip non-finite and out-of-range values
    if !in_range(input.left) || !in_range(input.top) ||
       !in_range(input.right) || !in_range(input.bottom) {
        return;
    }

    let rect1 = Rect::new(input.left, input.top, input.right, input.bottom);
    let rect2 = Rect::new(input.left2, input.top2, input.right2, input.bottom2);

    // Test width/height
    let width = rect1.width();
    let height = rect1.height();
    assert!(width.is_finite());
    assert!(height.is_finite());

    // Test is_empty
    let _ = rect1.is_empty();

    // Test size
    let size = rect1.size();
    assert!(size.width.is_finite());
    assert!(size.height.is_finite());

    // Test contains
    if input.px.is_finite() && input.py.is_finite() {
        let point = Point::new(input.px, input.py);
        let _ = rect1.contains(point);
    }

    // Test intersect
    if in_range(input.left2) && in_range(input.top2) &&
       in_range(input.right2) && in_range(input.bottom2) {
        let intersection = rect1.intersect(&rect2);
        if let Some(r) = intersection {
            // Intersection should be contained in both rects
            assert!(r.left >= rect1.left.min(rect2.left) - 1e-6);
            assert!(r.right <= rect1.right.max(rect2.right) + 1e-6);
        }
    }

    // Test join
    if in_range(input.left2) && in_range(input.top2) &&
       in_range(input.right2) && in_range(input.bottom2) {
        let joined = rect1.join(&rect2);
        // Join should contain both rects
        if !rect1.is_empty() && !rect2.is_empty() {
            assert!(joined.left <= rect1.left + 1e-6);
            assert!(joined.left <= rect2.left + 1e-6);
            assert!(joined.right >= rect1.right - 1e-6);
            assert!(joined.right >= rect2.right - 1e-6);
        }
    }

    // Test offset
    if in_range(input.dx) && in_range(input.dy) {
        let offset = rect1.offset(input.dx, input.dy);
        assert!(offset.left.is_finite());
        assert!(offset.top.is_finite());
        assert!(offset.right.is_finite());
        assert!(offset.bottom.is_finite());
    }

    // Test inset
    if input.dx.is_finite() && input.dy.is_finite() {
        let inset = rect1.inset(input.dx, input.dy);
        let _ = inset; // Just ensure it doesn't panic
    }

    // Test from_xywh
    let from_xywh = Rect::from_xywh(input.left, input.top, width, height);
    let _ = from_xywh;
});
