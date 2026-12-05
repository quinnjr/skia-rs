//! Build script for the Python extension module.
//!
//! An extension module does not link `libpython`: the interpreter that
//! imports it provides the `Py*` symbols at load time. Linux linkers accept
//! undefined symbols in a shared object by default, but the macOS linker
//! rejects them unless it is told to resolve them dynamically. Without the
//! arguments emitted here, `cargo build -p skia-rs-python` fails on macOS
//! with `Undefined symbols for architecture arm64`.
//!
//! The arguments are emitted as `cargo:rustc-cdylib-link-arg`, so they apply
//! to the `cdylib` only (not to the crate's unit-test executable).

fn main() {
    pyo3_build_config::add_extension_module_link_args();
}
