//! Regression test: the committed C headers must always match what
//! `cbindgen` produces from the crate's current source.
//!
//! `include/skia-rs.h` (repo root) previously drifted so far from the
//! crate's actual exports that it referenced types that don't exist in the
//! current API (e.g. exposing `Paint`/`Path` as public opaque structs that
//! `cbindgen.toml` explicitly excludes) and was missing the vast majority
//! of `sk_*` functions added since it was last regenerated. This test
//! regenerates the header in-memory with the exact same code `build.rs`
//! uses (`header_gen.rs`) and fails if either committed copy —
//! `crates/skia-rs-ffi/include/skia_rs.h` or the repo-root
//! `include/skia-rs.h` — declares anything different from a fresh
//! generation, so drift is caught by `cargo test` instead of silently
//! accumulating.
//!
//! The comparison is order-independent across *declarations* but exact
//! within each one. cbindgen's internal item ordering is not guaranteed
//! stable across separate invocations (observed in practice — the same
//! source produced headers with e.g. `FilterMode` and `MipmapMode` swapped
//! between runs), so a byte-for-byte comparison is flaky. Instead each
//! header is split into its blank-line-separated blocks — one block per
//! declaration, i.e. a doc comment plus the complete struct / typedef /
//! `#define` / function prototype it documents — and the two sorted
//! multisets of whole blocks are compared.
//!
//! Comparing whole declarations (rather than a de-duplicated set of
//! individual lines, as this test once did) matters because cbindgen emits
//! one parameter per line: lines such as `float y,` or `uintptr_t count,`
//! occur in dozens of prototypes, so a line-set comparison cannot see a
//! parameter being removed from, added to, or reordered within a single
//! function — exactly the ABI drift this test exists to catch.
//!
//! Regenerate both committed copies with:
//! `SKIA_RS_FFI_EMIT_HEADER=1 cargo build -p skia-rs-ffi` (you may need to
//! `touch crates/skia-rs-ffi/build.rs` first to force the build script to
//! rerun if only the committed header itself changed).

use std::path::{Path, PathBuf};

include!("../header_gen.rs");

fn crate_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
}

fn workspace_root() -> PathBuf {
    crate_dir()
        .ancestors()
        .nth(2)
        .expect("crate_dir must be two levels under the workspace root")
        .to_path_buf()
}

fn fresh_header() -> String {
    let dir = crate_dir();
    let config = load_cbindgen_config(&dir).expect("cbindgen.toml must parse");
    generate_header(&dir, config).expect("cbindgen generation must succeed")
}

/// Read a text file with line endings normalised to `\n`, so a checkout
/// that converts to CRLF (Git for Windows' `core.autocrlf`) compares equal.
fn read(path: &Path) -> String {
    std::fs::read_to_string(path)
        .unwrap_or_else(|e| panic!("{} must exist: {e}", path.display()))
        .replace("\r\n", "\n")
}

/// Split a header into its declarations: maximal runs of non-blank lines,
/// each normalized (trailing whitespace stripped) and joined back with `\n`.
/// Returned sorted, **with duplicates kept**, so the result is an
/// order-independent multiset of whole declarations.
fn declarations(text: &str) -> Vec<String> {
    let mut blocks = Vec::new();
    let mut current: Vec<&str> = Vec::new();
    for line in text.lines() {
        let line = line.trim_end();
        if line.is_empty() {
            if !current.is_empty() {
                blocks.push(current.join("\n"));
                current.clear();
            }
        } else {
            current.push(line);
        }
    }
    if !current.is_empty() {
        blocks.push(current.join("\n"));
    }
    blocks.sort();
    blocks
}

/// Declarations present in `a` but not in `b`, respecting multiplicity
/// (both inputs sorted).
fn only_in<'a>(a: &'a [String], b: &[String]) -> Vec<&'a str> {
    let mut remaining: Vec<&String> = b.iter().collect();
    let mut out = Vec::new();
    for item in a {
        if let Some(pos) = remaining.iter().position(|r| *r == item) {
            remaining.swap_remove(pos);
        } else {
            out.push(item.as_str());
        }
    }
    out
}

/// `Ok(())` if both headers contain exactly the same declarations;
/// otherwise a description of the differences.
fn compare_declarations(committed: &str, fresh: &str) -> Result<(), String> {
    let committed = declarations(committed);
    let fresh = declarations(fresh);
    let missing = only_in(&fresh, &committed);
    let stale = only_in(&committed, &fresh);
    if missing.is_empty() && stale.is_empty() {
        return Ok(());
    }
    Err(format!(
        "declarations missing from (or different in) the committed header:\n{}\n\n\
         stale declarations only in the committed header:\n{}",
        missing.join("\n---\n"),
        stale.join("\n---\n"),
    ))
}

fn assert_same_declarations(committed: &str, fresh: &str, path_hint: &str) {
    if let Err(diff) = compare_declarations(committed, fresh) {
        panic!(
            "{path_hint} is stale — regenerate with \
             `SKIA_RS_FFI_EMIT_HEADER=1 cargo build -p skia-rs-ffi`\n{diff}"
        );
    }
}

#[test]
fn crate_local_header_is_up_to_date() {
    let committed = read(&crate_dir().join("include/skia_rs.h"));
    assert_same_declarations(
        &committed,
        &fresh_header(),
        "crates/skia-rs-ffi/include/skia_rs.h",
    );
}

#[test]
fn root_header_is_up_to_date() {
    let committed = read(&workspace_root().join("include/skia-rs.h"));
    assert_same_declarations(&committed, &fresh_header(), "include/skia-rs.h");
}

#[test]
fn both_committed_headers_declare_the_same_things() {
    // The root header is meant to be a copy of the crate-local one; keep
    // them from drifting apart from each other too.
    let local = read(&crate_dir().join("include/skia_rs.h"));
    let root = read(&workspace_root().join("include/skia-rs.h"));
    assert_same_declarations(&root, &local, "include/skia-rs.h vs skia_rs.h");
}

// -- The comparator itself must be able to fail ---------------------------

const SAMPLE: &str = "\
// Create a linear gradient.
sk_shader_t *sk_linear(struct sk_point_t start,
                       const float *positions,
                       uintptr_t count,
                       uint32_t tile_mode);

// Create a radial gradient.
sk_shader_t *sk_radial(struct sk_point_t center,
                       const float *positions,
                       uintptr_t count,
                       uint32_t tile_mode);
";

#[test]
fn comparator_accepts_reordered_declarations() {
    let (first, second) = SAMPLE.split_once("\n\n").unwrap();
    let swapped = format!("{second}\n\n{first}\n");
    assert!(compare_declarations(SAMPLE, &swapped).is_ok());
    // Blank-line count and trailing whitespace are not significant.
    let padded = SAMPLE.replace("\n\n", "  \n\n\n\n");
    assert!(compare_declarations(SAMPLE, &padded).is_ok());
}

#[test]
fn comparator_detects_parameter_removed_from_one_function() {
    // Every remaining line still occurs elsewhere in the header, which is
    // what made the old line-set comparison blind to this drift.
    let drifted = SAMPLE.replacen(
        "sk_shader_t *sk_radial(struct sk_point_t center,\n                       \
         const float *positions,\n                       uintptr_t count,\n",
        "sk_shader_t *sk_radial(struct sk_point_t center,\n                       \
         const float *positions,\n",
        1,
    );
    assert_ne!(drifted, SAMPLE, "test setup: the replacement must apply");
    let err = compare_declarations(SAMPLE, &drifted).unwrap_err();
    assert!(err.contains("sk_radial"), "{err}");
}

#[test]
fn comparator_detects_reordered_parameters() {
    let drifted = SAMPLE.replacen(
        "                       const float *positions,\n                       \
         uintptr_t count,\n",
        "                       uintptr_t count,\n                       \
         const float *positions,\n",
        1,
    );
    assert_ne!(drifted, SAMPLE, "test setup: the replacement must apply");
    assert!(compare_declarations(SAMPLE, &drifted).is_err());
}

#[test]
fn comparator_detects_duplicated_and_dropped_declarations() {
    let (first, _second) = SAMPLE.split_once("\n\n").unwrap();
    // One declaration dropped.
    assert!(compare_declarations(SAMPLE, first).is_err());
    // One declaration duplicated in place of the other: same *set* of
    // blocks as `first` alone, different multiset from SAMPLE.
    let duplicated = format!("{first}\n\n{first}\n");
    assert!(compare_declarations(SAMPLE, &duplicated).is_err());
    assert!(compare_declarations(&duplicated, first).is_err());
}

#[test]
fn unsigned_suffix_is_added_only_to_out_of_int_range_defines() {
    let input = "\
#define Color_WHITE 4294967295
#define Color_BLACK 4278190080
#define Color_TRANSPARENT 0
#define SK_MAX 2147483647
#define SK_NEXT 2147483648
#define COLOR_WHITE Color_WHITE
#define Matrix_SCALE_X 0
    Enumerator = 4294967295,
";
    let expected = "\
#define Color_WHITE 4294967295U
#define Color_BLACK 4278190080U
#define Color_TRANSPARENT 0
#define SK_MAX 2147483647
#define SK_NEXT 2147483648U
#define COLOR_WHITE Color_WHITE
#define Matrix_SCALE_X 0
    Enumerator = 4294967295,
";
    assert_eq!(add_unsigned_suffixes(input), expected);
    // Idempotent: an already-suffixed value is left alone.
    assert_eq!(add_unsigned_suffixes(expected), expected);
}

#[test]
fn committed_header_exports_only_the_c_api() {
    // Nothing from the dependency crates may leak into the header: every
    // `#define` is one of this crate's own `SK_*` constants (or the include
    // guard), and no bare decimal literal is too large for a C `int`.
    let header = read(&workspace_root().join("include/skia-rs.h"));
    for line in header.lines() {
        let Some(rest) = line.strip_prefix("#define ") else {
            continue;
        };
        let name = rest.split(' ').next().unwrap_or("");
        assert!(
            name.starts_with("SK_") || name == "SKIA_RS_H",
            "non-FFI constant leaked into the C header: {line}"
        );
    }
    assert_eq!(add_unsigned_suffixes(&header), header);
    assert!(header.contains("#define SK_MAX_PIXEL_BYTES 2147483647\n"));
}
