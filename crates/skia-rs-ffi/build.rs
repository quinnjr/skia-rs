//! Build script for skia-rs-ffi.
//!
//! Generates `skia_rs.h`, the C API header, via `cbindgen` (see
//! `header_gen.rs`, shared with `tests/header_up_to_date.rs`).
//!
//! The header is emitted in up to three places:
//! - `$OUT_DIR/skia_rs.h`            — always; consumed by the in-tree C
//!   example.
//! - `crates/skia-rs-ffi/include/skia_rs.h` and the repo-root
//!   `include/skia-rs.h` (the same header under two file names) — when
//!   `SKIA_RS_FFI_EMIT_HEADER=1` is set in the environment. This lets CI or
//!   a release build refresh both committed headers without forcing every
//!   `cargo build` to scribble on the repo.
//!   `crates/skia-rs-ffi/tests/header_up_to_date.rs` regenerates the header
//!   in-memory with the same code and fails if either committed copy has
//!   drifted, so `cargo test -p skia-rs-ffi` catches a stale header without
//!   needing this env var.
//!
//! Set `SKIA_RS_FFI_SKIP_CBINDGEN=1` to skip running the generator (useful
//! where header generation itself is unwanted or fails, e.g. `cargo publish`
//! verification in an isolated environment). `cbindgen` is an unconditional
//! build-dependency, so it is still compiled; the variable only stops this
//! script from invoking it, and no `$OUT_DIR/skia_rs.h` is produced.

use std::env;
use std::path::{Path, PathBuf};

include!("header_gen.rs");

/// Write `contents` to `path`, creating the parent directory if needed.
/// Failures are reported as cargo warnings naming the path.
fn write_header(path: &Path, contents: &str) {
    let written = path
        .parent()
        .map_or(Ok(()), std::fs::create_dir_all)
        .and_then(|()| std::fs::write(path, contents));
    if let Err(e) = written {
        println!("cargo:warning=cannot write {}: {e}", path.display());
    }
}

fn main() {
    println!("cargo:rerun-if-changed=src/lib.rs");
    println!("cargo:rerun-if-changed=src/abi.rs");
    println!("cargo:rerun-if-changed=cbindgen.toml");
    println!("cargo:rerun-if-changed=header_gen.rs");
    println!("cargo:rerun-if-env-changed=SKIA_RS_FFI_SKIP_CBINDGEN");
    println!("cargo:rerun-if-env-changed=SKIA_RS_FFI_EMIT_HEADER");

    if env::var_os("SKIA_RS_FFI_SKIP_CBINDGEN").is_some() {
        return;
    }

    let crate_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap());
    let out_dir = PathBuf::from(env::var("OUT_DIR").unwrap());

    // A broken or missing `cbindgen.toml` is a hard error: falling back to
    // cbindgen's default config would silently emit a differently-shaped
    // header (different names, style and exports).
    let config = match load_cbindgen_config(&crate_dir) {
        Ok(config) => config,
        Err(e) => panic!("skia-rs-ffi build script: {e}"),
    };

    let header = match generate_header(&crate_dir, config) {
        Ok(header) => header,
        Err(e) => {
            // Non-fatal — header generation is a nice-to-have, not a
            // correctness requirement for the cdylib itself. Emit a warning
            // so CI can surface it without breaking dependent crates that
            // build inside `cargo publish` sandboxes.
            println!("cargo:warning={e}");
            return;
        }
    };

    write_header(&out_dir.join("skia_rs.h"), &header);

    if env::var_os("SKIA_RS_FFI_EMIT_HEADER").is_some() {
        write_header(&crate_dir.join("include").join("skia_rs.h"), &header);

        // Also refresh the repo-root header (referenced as `skia-rs.h` from
        // top-level docs/examples) so it can never drift from the crate's
        // actual exports.
        if let Some(workspace_root) = crate_dir.ancestors().nth(2) {
            write_header(&workspace_root.join("include").join("skia-rs.h"), &header);
        }
    }
}
