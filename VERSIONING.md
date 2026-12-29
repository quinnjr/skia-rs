# Versioning Strategy

This document outlines the versioning strategy for skia-rs and its relationship to the original Google Skia library.

## Version Format

skia-rs uses [Semantic Versioning 2.0.0](https://semver.org/):

```
MAJOR.MINOR.PATCH[-PRERELEASE]
```

- **MAJOR**: Incompatible API changes
- **MINOR**: New functionality in a backward-compatible manner
- **PATCH**: Backward-compatible bug fixes
- **PRERELEASE**: Optional (e.g., `-alpha.1`, `-beta.2`, `-rc.1`)

Versions carry no build metadata (`+...`). Every crate is released at the
workspace version and the release tag is exactly `v` followed by it
(`v0.5.1`, `v1.0.0-rc.1`); the release workflow rejects a tag that differs
from the workspace version in any way, and crates.io ignores build metadata
when comparing versions, so a `+skia.mNNN` suffix could neither be tagged nor
tell two releases apart.

## Relationship to Skia Releases

### Skia Version Tracking

Google Skia uses milestone-based versioning (e.g., `m128`, `m130`). The Skia
milestone a skia-rs release line targets is recorded in the
[Version Compatibility Matrix](#version-compatibility-matrix) below, not in
the version number:

| skia-rs Version | Skia Milestone | API Compatibility |
|-----------------|----------------|-------------------|
| 0.1.x | m128 | Partial |
| 0.2.x | m130 | Partial |
| 0.3.x - 0.5.x | not tracked | Partial |
| 1.0.x | m135+ (planned) | Full |

### Compatibility Tiers

1. **Full Compatibility** - All public APIs from the tracked Skia milestone are implemented
2. **Partial Compatibility** - Core APIs implemented, some advanced features pending
3. **Experimental** - API may change, not recommended for production

## Version Numbering Rules

### Pre-1.0 (Current Phase)

During the 0.x.y development phase:

- `0.1.x` - Initial release, core functionality
- `0.2.x` - GPU backend stabilization
- `0.3.x` - Advanced features (SVG, PDF, Skottie)
- `0.9.x` - Release candidates for 1.0

Breaking changes may occur in minor releases (0.x → 0.y).

### Post-1.0 (Stable)

After 1.0 release:

- **Major bumps (x.0.0)**: Breaking API changes
- **Minor bumps (0.x.0)**: New features, deprecations
- **Patch bumps (0.0.x)**: Bug fixes, performance improvements

## Crate Versioning

All crates in the workspace share the same version:

```toml
[workspace.package]
version = "0.5.1"
```

Member crates inherit it with `version.workspace = true`, and the internal
dependency versions in `[workspace.dependencies]` are bumped together with
it. The release workflow refuses a tag whose version differs from any crate's.

| Crate | Description |
|-------|-------------|
| `skia-rs-core` | Core types |
| `skia-rs-path` | Path geometry |
| `skia-rs-paint` | Paint & shaders |
| `skia-rs-canvas` | Canvas & surface |
| `skia-rs-text` | Text rendering |
| `skia-rs-gpu` | GPU backends |
| `skia-rs-codec` | Image codecs |
| `skia-rs-svg` | SVG support |
| `skia-rs-pdf` | PDF generation |
| `skia-rs-skottie` | Lottie animation |
| `skia-rs-ffi` | C FFI bindings |
| `skia-rs-safe` | High-level API |
| `skia-rs` | Facade crate re-exporting the above |

`skia-rs-bench`, `skia-rs-node` and `skia-rs-python` share the version but
are not published to crates.io.

## Deprecation Policy

1. **Deprecation Warning**: Feature marked `#[deprecated]` for at least one minor release
2. **Documentation**: Migration path documented in CHANGELOG
3. **Removal**: Deprecated features removed in next major release

```rust
#[deprecated(since = "0.2.0", note = "Use `new_method()` instead")]
pub fn old_method() { ... }
```

## Release Process

The repository follows git flow (see [CONTRIBUTING.md](CONTRIBUTING.md)):
releases are prepared on a `release/x.y.z` branch and tagged on `main`.

### Version Bump Checklist

1. Create `release/x.y.z` from `develop`
2. Update `[workspace.package] version` and the internal crate versions in
   `[workspace.dependencies]` in the root `Cargo.toml`
3. Update `CHANGELOG.md` with release notes
4. Run `cargo test --workspace` and
   `cargo clippy --workspace --all-targets -- -D warnings`
5. Open the release pull request against `main` and merge it
6. Tag the merge commit on `main`: `git tag -a vx.y.z -m "Release vx.y.z"`
7. Push the tag: `git push origin vx.y.z`. The release workflow checks that
   the tag matches the workspace version and that the tagged commit is on
   `main`, then builds the C library archives, creates the GitHub release
   and publishes the crates to crates.io
8. crates.io publishing uses Trusted Publishing (OIDC): no registry token is
   stored in the repo or in CI. Each published crate trusts this repository's
   `release.yml` in the `crates-io` environment. The job skips versions
   already on crates.io, so it can be re-run; `./scripts/publish.sh --execute`
   from the tagged commit remains as a manual fallback
9. Merge `main` back into `develop`

### Git Tags

```
v0.5.1          # Release (tagged on main)
v0.6.0-alpha.1  # Pre-release
v0.6.0-rc.1     # Release candidate
```

A tag containing `-` is published as a GitHub pre-release; it may be placed
on a `release/*` branch as well as on `main`.

## Feature Flags and Versioning

Feature flags don't affect version numbers. Adding a feature is a minor
change; removing one, or removing something from a crate's default set, is a
breaking change (as when 0.4.0 took `webp` out of the default codecs). The
flags of the top-level crates (`skia-rs-safe`, mirrored by `skia-rs`) are:

```toml
# crates/skia-rs-safe/Cargo.toml (abridged)
[features]
default = ["std", "codec", "svg"]
std = [...]            # Standard library support (the crates are not no_std)
serde = [...]          # Serialization of core, path and paint types
codec = [...]          # Image codecs: PNG, JPEG and GIF
codec-webp = [...]     # also codec-png, -jpeg, -gif, -avif, -raw, codec-all
svg = [...]            # SVG parsing and rendering
pdf = [...]            # PDF generation
text = [...]           # Fonts, shaping and text layout
skottie = [...]        # Lottie animation
gpu = [...]            # GPU support types; backends are separate features:
wgpu-backend = [...]   # also vulkan, opengl, metal
full = ["std", "serde", "codec-all", "svg", "pdf", "skottie", "gpu", "text"]
```

## Skia Milestone Sync Schedule

| skia-rs Release | Target Skia | Timeline |
|-----------------|-------------|----------|
| 0.1.0 | m128 | Q1 2026 |
| 0.2.0 | m130 | Q2 2026 |
| 0.5.0 | m133 | Q3 2026 |
| 1.0.0 | m135+ | Q4 2026 |

## API Stability Markers

Rust has no stable `#[stable]` / `#[unstable]` attributes for library crates,
so stability is expressed with what the language does provide:

```rust
/// Public API: covered by the versioning rules above.
pub fn draw_rect(/* ... */) { /* ... */ }

/// Scheduled for removal: see the Deprecation Policy.
#[deprecated(since = "0.4.0", note = "Use `new_method()` instead")]
pub fn old_method() { /* ... */ }

/// Internal API - public for technical reasons, not covered by semver.
#[doc(hidden)]
pub fn internal_helper(/* ... */) { /* ... */ }
```

APIs behind off-by-default Cargo features that are documented as
experimental (the GPU backends today) may change in any release.

## MSRV (Minimum Supported Rust Version)

- Current MSRV: **1.100**
- MSRV bumps are considered **minor** version changes
- MSRV is specified in `Cargo.toml`:

```toml
[workspace.package]
rust-version = "1.100"
```

## Version Compatibility Matrix

| skia-rs | Rust MSRV | Skia API | wgpu |
|---------|-----------|----------|------|
| 0.1.x | 1.85 | m128 | 23.x |
| 0.2.x | 1.85 | m130 | 23.x |
| 0.3.x | 1.85 | — | 23.x |
| 0.4.x | 1.88¹ | — | 23.x |
| 0.5.x | 1.94 | — | 23.x |
| 0.6.x | 1.100 | — | 23.x |
| 1.0.x | TBD | m135+ | TBD |

(MSRV and wgpu versions are those in the root `Cargo.toml` at each release
tag.)

"—": the targeted Skia milestone is not tracked for these releases.

¹ 0.4.x declared 1.85, but its dependencies (`geo` 0.33, `napi-build`
2.3) already required 1.88, so 1.88 is its real minimum.

---

*This versioning strategy ensures predictable releases while tracking upstream Skia development.*
