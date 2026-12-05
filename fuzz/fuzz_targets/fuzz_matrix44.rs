#![no_main]

use arbitrary::Arbitrary;
use libfuzzer_sys::fuzz_target;
use skia_rs_core::{Matrix44, Point3};

#[derive(Debug, Arbitrary)]
enum TransformOp {
    Translate(f32, f32, f32),
    Scale(f32, f32, f32),
    RotateX(f32),
    RotateY(f32),
    RotateZ(f32),
}

#[derive(Debug, Arbitrary)]
struct FuzzInput {
    operations: Vec<TransformOp>,
    test_point: (f32, f32, f32),
}

fuzz_target!(|input: FuzzInput| {
    // Limit number of operations
    if input.operations.len() > 50 {
        return;
    }

    // Skip invalid inputs
    for op in &input.operations {
        match op {
            TransformOp::Translate(x, y, z) |
            TransformOp::Scale(x, y, z) => {
                if !x.is_finite() || !y.is_finite() || !z.is_finite() {
                    return;
                }
            }
            TransformOp::RotateX(a) |
            TransformOp::RotateY(a) |
            TransformOp::RotateZ(a) => {
                if !a.is_finite() {
                    return;
                }
            }
        }
    }

    if !input.test_point.0.is_finite() || !input.test_point.1.is_finite() || !input.test_point.2.is_finite() {
        return;
    }

    // Build matrix through operations
    let mut matrix = Matrix44::identity();
    for op in input.operations {
        let transform = match op {
            TransformOp::Translate(x, y, z) => Matrix44::translate(x, y, z),
            TransformOp::Scale(x, y, z) => {
                // Avoid degenerate scales
                let sx = if x.abs() < 0.001 { 1.0 } else { x };
                let sy = if y.abs() < 0.001 { 1.0 } else { y };
                let sz = if z.abs() < 0.001 { 1.0 } else { z };
                Matrix44::scale(sx, sy, sz)
            }
            TransformOp::RotateX(a) => Matrix44::rotate_x(a),
            TransformOp::RotateY(a) => Matrix44::rotate_y(a),
            TransformOp::RotateZ(a) => Matrix44::rotate_z(a),
        };
        matrix = matrix.concat(&transform);
    }

    // Test point mapping
    let point = Point3::new(input.test_point.0, input.test_point.1, input.test_point.2);
    let _mapped = matrix.map_point3(point);

    // Test matrix properties
    let _det = matrix.determinant();
    let transposed = matrix.transpose();

    // Test inversion (may fail for singular matrices)
    if let Some(inverted) = matrix.invert() {
        let _identity_ish = matrix.concat(&inverted);
    }

    // Invariants. They are restricted to matrices whose elements are all
    // finite: a chain of large scales legitimately overflows to infinity,
    // and `0 * inf` is NaN, which would break the exact identities below.
    let all_finite = (0..4).all(|row| (0..4).all(|col| matrix.get(row, col).is_finite()));
    if all_finite {
        // Transposition only moves elements, so it is exactly involutive and
        // mirrors every element across the diagonal.
        assert_eq!(transposed.transpose(), matrix);
        for row in 0..4 {
            for col in 0..4 {
                assert_eq!(transposed.get(row, col).to_bits(), matrix.get(col, row).to_bits());
            }
        }

        // Identity is a two-sided unit: each product term is `x * 1` or a
        // finite `x * 0`, so the result is exact (compared with `==` so that
        // -0.0 and 0.0 are treated as equal).
        let identity = Matrix44::identity();
        assert_eq!(identity.concat(&matrix), matrix);
        assert_eq!(matrix.concat(&identity), matrix);
    }

    // A pure translation by moderate values maps the origin to its offset
    // exactly and is always invertible, with the negated offset as inverse.
    let (tx, ty, tz) = input.test_point;
    if tx.abs() <= 1.0e6 && ty.abs() <= 1.0e6 && tz.abs() <= 1.0e6 {
        let translation = Matrix44::translate(tx, ty, tz);
        let origin = translation.map_point3(Point3::new(0.0, 0.0, 0.0));
        assert_eq!((origin.x, origin.y, origin.z), (tx, ty, tz));

        let inverse = translation
            .invert()
            .expect("a translation matrix is always invertible");
        let back = inverse.map_point3(Point3::new(tx, ty, tz));
        // |t| <= 1e6, so the round trip is exact up to a few ulps of 1e6.
        assert!(back.x.abs() <= 1.0 && back.y.abs() <= 1.0 && back.z.abs() <= 1.0);
    }
});
