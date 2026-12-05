// Shared C-header generation, `include!`d by both `build.rs` and
// `tests/header_up_to_date.rs` so the committed headers and the drift test
// can never disagree about how the header is produced.

/// Load `cbindgen.toml` from `crate_dir`.
///
/// A config that is missing or fails to parse is an error — it must never be
/// silently replaced by cbindgen's defaults, which would emit a header with
/// different names, style and exports than the committed one.
fn load_cbindgen_config(crate_dir: &std::path::Path) -> Result<cbindgen::Config, String> {
    let path = crate_dir.join("cbindgen.toml");
    cbindgen::Config::from_file(&path)
        .map_err(|e| format!("failed to load {}: {e}", path.display()))
}

/// Generate the full text of the C header for the crate at `crate_dir`.
fn generate_header(
    crate_dir: &std::path::Path,
    config: cbindgen::Config,
) -> Result<String, String> {
    let bindings = cbindgen::Builder::new()
        .with_crate(crate_dir)
        .with_config(config)
        .generate()
        .map_err(|e| format!("cbindgen generation failed: {e}"))?;

    let mut buf = Vec::new();
    bindings.write(&mut buf);
    let text =
        String::from_utf8(buf).map_err(|e| format!("generated header is not valid UTF-8: {e}"))?;
    Ok(add_unsigned_suffixes(&text))
}

/// Append a `U` suffix to every `#define NAME <decimal>` whose value does
/// not fit in a C `int`.
///
/// cbindgen emits `u32` constants such as `Color::WHITE` as bare decimal
/// literals (`#define Color_WHITE 4294967295`). An unsuffixed decimal
/// literal above `INT_MAX` is typed `long` / `long long` in C (and is
/// 64 bits wide on LP64), not `uint32_t`, which changes overload
/// resolution, `sizeof`, and varargs/printf behavior. cbindgen has no
/// option for this, so it is applied as a post-processing step.
fn add_unsigned_suffixes(header: &str) -> String {
    let mut out = String::with_capacity(header.len() + 64);
    for line in header.split_inclusive('\n') {
        let body = line.trim_end_matches(['\n', '\r']);
        let ending = &line[body.len()..];
        let mut parts = body.split(' ');
        let needs_suffix = match (parts.next(), parts.next(), parts.next(), parts.next()) {
            (Some("#define"), Some(_name), Some(value), None) => {
                !value.is_empty()
                    && value.bytes().all(|b| b.is_ascii_digit())
                    && value
                        .parse::<u128>()
                        .is_ok_and(|v| v > 0x7FFF_FFFF && v <= 0xFFFF_FFFF)
            }
            _ => false,
        };
        out.push_str(body);
        if needs_suffix {
            out.push('U');
        }
        out.push_str(ending);
    }
    out
}
