//! PDF generation for skia-rs.
//!
//! This crate provides PDF output:
//! - PDF document creation
//! - Drawing to PDF canvas
//! - Font embedding (Type 1, TrueType)
//! - Image embedding (JPEG, PNG)
//! - Transparency (`ExtGState`, soft masks, transparency groups)
//! - PDF/A compliance (ISO 19005)

#![warn(missing_docs)]
#![warn(clippy::all)]

pub mod canvas;
pub mod document;
pub mod font;
pub mod image;
pub mod pdfa;
pub mod stream;
pub(crate) mod syntax;
pub mod transparency;

pub use canvas::*;
pub use document::*;
pub use font::{PdfFont, PdfFontManager, PdfFontType, StandardFont};
pub use image::{PdfColorSpace, PdfImage, PdfImageFilter, PdfImageManager};
pub use pdfa::{
    EmbeddedFileInfo, OutputIntent, PdfADocument, PdfAError, PdfAErrorCode, PdfAFontInfo,
    PdfALevel, PdfAValidator, XmpMetadata,
};
pub use stream::*;
pub use transparency::{
    ExtGStateKey, ExtGraphicsState, PdfBlendMode, SoftMask, SoftMaskSubtype, TransparencyGroup,
    TransparencyManager,
};

/// Test-only re-export of the TrueType subsetter. Stable under `#[cfg(test)]`
/// and integration tests; not part of the public SemVer surface. Exposes
/// the byte-level glyf/loca pruning so tests can drive it against custom
/// fixtures without going through the PDF emission pipeline.
#[doc(hidden)]
pub fn subset_truetype_for_tests(
    data: &[u8],
    glyphs: &std::collections::BTreeSet<u16>,
) -> Result<Vec<u8>, Box<dyn std::error::Error>> {
    font::subset::subset_truetype(data, glyphs)
        .map_err(|e| Box::new(e) as Box<dyn std::error::Error>)
}

/// The wall-clock bound of a test whose only observable is time: a test
/// that takes about `base_secs` at worst on an idle machine may take
/// `time_bound(base_secs)`.
///
/// The base is multiplied by 5, and by 60 in an instrumented build
/// (`cargo llvm-cov` sets `cfg(coverage)`) or when the environment
/// variable `SKIA_RS_SLOW_TESTS` is set (loaded CI machines, emulators),
/// so that these checks tell "bounded" from "hung or exponential" without
/// failing on a slow run. Prefer asserting work counters or output sizes
/// where there are any.
#[cfg(test)]
pub(crate) fn time_bound(base_secs: u64) -> std::time::Duration {
    let slow = cfg!(coverage) || std::env::var_os("SKIA_RS_SLOW_TESTS").is_some();
    let factor = if slow { 60 } else { 5 };
    std::time::Duration::from_secs(base_secs.max(1).saturating_mul(factor))
}
