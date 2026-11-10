//! Low-level PDF syntax helpers shared by every emitter in this crate.
//!
//! Everything that writes a PDF *name* or a PDF *number* goes through this
//! module, so caller-supplied strings can never break out of a name token
//! and non-finite floats can never reach the output as `NaN` / `inf`
//! (neither of which is a PDF number).

use skia_rs_core::Scalar;
use std::fmt::Write as _;

/// Escape `name` for use as the body of a PDF name object (the part after
/// the leading `/`), per PDF 32000-1 §7.3.5.
///
/// Regular characters in `!`..=`~` are written literally; `#`, the PDF
/// delimiters (`( ) < > [ ] { } / %`), whitespace and every byte outside
/// printable ASCII are written as `#xx`. NUL bytes are dropped, since a
/// name may not contain them even in escaped form.
pub fn escape_pdf_name(name: &str) -> String {
    let mut out = String::with_capacity(name.len());
    for &b in name.as_bytes() {
        if b == 0 {
            continue;
        }
        let regular = (0x21..=0x7E).contains(&b)
            && !matches!(
                b,
                b'#' | b'(' | b')' | b'<' | b'>' | b'[' | b']' | b'{' | b'}' | b'/' | b'%'
            );
        if regular {
            out.push(char::from(b));
        } else {
            let _ = write!(out, "#{b:02X}");
        }
    }
    out
}

/// Format a scalar as a PDF number.
///
/// Rust's `Display` for `f32` never uses exponent notation, so every finite
/// value is already a valid PDF real. Non-finite values are written as `0`;
/// callers that can skip an operation entirely should check
/// [`all_finite`] first and treat this as a last line of defence.
pub fn fmt_scalar(value: Scalar) -> String {
    if value.is_finite() {
        format!("{value}")
    } else {
        "0".to_string()
    }
}

/// Return `true` when every value in `values` is finite.
pub fn all_finite(values: &[Scalar]) -> bool {
    values.iter().all(|v| v.is_finite())
}

/// Append `operands` (space separated, via [`fmt_scalar`]) followed by
/// `operator` and a newline to `out`.
pub fn push_op(out: &mut String, operands: &[Scalar], operator: &str) {
    for v in operands {
        out.push_str(&fmt_scalar(*v));
        out.push(' ');
    }
    out.push_str(operator);
    out.push('\n');
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn escape_pdf_name_escapes_delimiters_and_non_ascii() {
        assert_eq!(escape_pdf_name("Helvetica-Bold"), "Helvetica-Bold");
        assert_eq!(escape_pdf_name("ABCDEF+Demo"), "ABCDEF+Demo");
        assert_eq!(escape_pdf_name("A(B)"), "A#28B#29");
        assert_eq!(escape_pdf_name("A/B#C"), "A#2FB#23C");
        assert_eq!(escape_pdf_name("A B\n"), "A#20B#0A");
        assert_eq!(escape_pdf_name("é"), "#C3#A9");
        assert_eq!(escape_pdf_name("A\0B"), "AB");
        assert_eq!(escape_pdf_name("X >>\nendobj"), "X#20#3E#3E#0Aendobj");
    }

    #[test]
    fn fmt_scalar_never_emits_non_finite_tokens() {
        assert_eq!(fmt_scalar(1.0), "1");
        assert_eq!(fmt_scalar(-1.5), "-1.5");
        assert_eq!(fmt_scalar(Scalar::NAN), "0");
        assert_eq!(fmt_scalar(Scalar::INFINITY), "0");
        assert_eq!(fmt_scalar(Scalar::NEG_INFINITY), "0");
        // No exponent notation for very small / very large values.
        assert!(!fmt_scalar(1.0e-10).contains('e'));
        assert!(!fmt_scalar(1.0e30).contains('e'));
    }

    #[test]
    fn push_op_formats_operands() {
        let mut s = String::new();
        push_op(&mut s, &[1.0, 0.0, Scalar::NAN], "cm");
        assert_eq!(s, "1 0 0 cm\n");
    }
}
