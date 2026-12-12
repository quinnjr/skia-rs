# Contributing to skia-rs

Thank you for your interest in contributing to skia-rs! This document provides guidelines and information for contributors.

## Code of Conduct

This project adheres to the [Rust Code of Conduct](https://www.rust-lang.org/policies/code-of-conduct). Please be respectful and constructive in all interactions.

## Getting Started

### Prerequisites

- Rust 1.100 or later (stable). CI runs rustfmt and clippy with a pinned toolchain (`LINT_TOOLCHAIN` in `.github/workflows/ci.yml`); clippy's pedantic and nursery groups change between releases, so use that version (`cargo +<version> clippy ...`) if your local clippy and CI disagree. The git hooks print both versions.
- Git with [Git LFS](https://git-lfs.com/) (`git lfs install`): test fixtures such as fonts and images are stored in LFS
- For fuzzing: Rust nightly and cargo-fuzz
- For `--all-features` builds (and the `avif` / `codec-avif` / `codec-all` / `full` features): CMake and [NASM](https://www.nasm.us/), which `libaom-sys` needs to build libaom. With CMake 4 or newer also set `CMAKE_POLICY_VERSION_MINIMUM=3.5` in the environment, or libaom's CMake project is rejected as too old. NASM 2.x works as is; with NASM 3.x the bundled libaom (3.11) stops with "Unsupported nasm: multipass optimization not supported", because it looks for `-Ox` in the output of `nasm -hf`, which NASM 3 no longer lists there — use NASM 2.x or yasm for that build until `libaom-sys` updates. The default features need none of this.
- For the binding crates (`skia-rs-python`, `skia-rs-node`, part of `cargo build --workspace`): Python 3.9+ and Node.js

### Setup

```bash
# Clone the repository
git clone https://github.com/quinnjr/skia-rs.git
cd skia-rs

# Initialize the Skia submodule (for reference)
git submodule update --init

# Build all crates
cargo build --workspace

# Run tests
cargo test --workspace

# Install the git hooks (once per clone; covers every worktree)
./scripts/install-hooks.sh
```

### Git Hooks

The hooks live in `.cargo-husky/hooks`: `commit-msg` (Conventional Commits),
`pre-commit` (rustfmt, clippy, `cargo check`) and `pre-push` (rustfmt, clippy,
tests, docs, then the Git LFS upload).

Install them with `./scripts/install-hooks.sh`, which runs
`git config core.hooksPath .cargo-husky/hooks`. Do this even though
`cargo-husky` is a dev-dependency: its build script copies the hooks into
`.git/hooks` only when `.git` is a directory, so in a `git worktree` (where
`.git` is a file) it installs nothing and commits go through unchecked.
`core.hooksPath` is stored in the repository's shared config, so one run
covers the main checkout and all worktrees. `./scripts/install-hooks.sh
--check` reports whether the hooks are active and `--uninstall` removes the
setting.

With `core.hooksPath` set, git no longer runs the hooks `git lfs install`
placed in `.git/hooks`; the hook directory carries its own `post-checkout`,
`post-commit` and `post-merge` hooks that call git-lfs, and `pre-push` runs
`git lfs pre-push` itself. Do not run `git lfs install` again afterwards
without `--skip-repo` (it would write its stock hooks into the tracked
directory).

## Development Workflow

### Branch Naming

The repository follows [git flow](https://nvie.com/posts/a-successful-git-branching-model/). `develop` is the integration branch; `main` only ever contains released code.

- `feature/description` - New features and other non-urgent work (docs, refactoring, tests, performance); branched from `develop`, merged into `develop`
- `bugfix/description` - Bug fixes for unreleased code; branched from `develop`, merged into `develop`
- `release/x.y.z` - Release preparation; branched from `develop`, merged into `main` and back into `develop`
- `hotfix/description` - Urgent fixes to released code; branched from `main`, merged into `main` and back into `develop`

Never commit directly to `develop` or `main`; changes reach them through reviewed pull requests.

### Commit Messages

We follow [Conventional Commits](https://www.conventionalcommits.org/):

```
type(scope): description

[optional body]

[optional footer]
```

Types:
- `feat` - New feature
- `fix` - Bug fix
- `docs` - Documentation
- `style` - Formatting, no code change
- `refactor` - Code restructuring
- `test` - Adding tests
- `perf` - Performance improvement
- `build` - Build system, dependencies, manifests
- `ci` - CI workflows and git hooks
- `chore` - Maintenance tasks
- `revert` - Reverting an earlier commit

A scope may list several areas (`fix(svg,pdf): ...`), and `!` before the colon
marks a breaking change (`feat(core)!: ...`). The `commit-msg` hook checks the
subject line: it must match this format and be at most 100 characters (72 or
fewer is recommended). The type is exactly one of the words above: a list of
types (`test,ci: ...`) is rejected - use the type of the main change and put
the areas in the scope (`test(ci): ...`). Subjects that git or a merge button
generates (`Merge branch '...'`, `Merge pull request #...`,
`Revert "..."`) and `fixup!`/`squash!` commits are accepted; a hand-written
subject that merely starts with "Merge" is checked like any other.

Examples:
```
feat(path): add cubic bezier intersection

fix(canvas): correct clip stack restoration

docs(readme): add gradient example

perf(rasterizer): optimize rectangle fill with SIMD
```

### Pull Request Process

1. **Fork** the repository
2. **Create** a `feature/...` or `bugfix/...` branch from `develop`
3. **Make** your changes with tests
4. **Ensure** all checks pass:
   ```bash
   cargo fmt --all -- --check
   cargo clippy --workspace --all-targets -- -D warnings
   cargo test --workspace
   ```
   CI additionally lints and tests every optional feature (GPU backends,
   WebP/AVIF/RAW codecs, `serde`, ...). If your change touches feature-gated
   code, run the same commands with `--all-features` (see Prerequisites for
   the CMake/NASM requirement of the AVIF codec):
   ```bash
   cargo clippy --workspace --all-targets --all-features -- -D warnings
   cargo test --workspace --all-features
   ```
5. **Submit** a pull request against `develop` (only `release/*` and `hotfix/*` branches target `main`)

### Code Style

- Run `cargo fmt` before committing
- Run `cargo clippy` and fix all warnings
- Follow Rust naming conventions
- Add doc comments to all public items
- Include examples in complex API documentation

## Architecture Guidelines

### Skia API Compatibility

The primary goal is API compatibility with Google's Skia. When implementing:

1. **Reference the original** - Check the `skia/` submodule
2. **Match signatures** - Function names and parameters should align
3. **Match semantics** - Behavior should be identical
4. **Document differences** - Note any deviations

### Crate Organization

```
skia-rs-core   → Foundation (no internal deps)
     ↓
skia-rs-path   → Geometry (depends: core)
     ↓
skia-rs-paint  → Styling (depends: core, path)
     ↓
skia-rs-canvas → Drawing (depends: core, path, paint)
```

Lower-level crates should not depend on higher-level ones.

### Memory & Performance

- Use `#[repr(C)]` for FFI-compatible structs
- Derive `bytemuck::{Pod, Zeroable}` for zero-copy types
- Use `SmallVec` for small collections
- Avoid allocations in hot paths
- Prefer `&self` over `&mut self`

### Error Handling

- Use `thiserror` for error types
- Prefer `Option<T>` for simple failures (matching Skia patterns)
- Never panic in library code
- Use `debug_assert!` for development checks

## Testing

### Unit Tests

Place tests in the same file:

```rust
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_feature() {
        // ...
    }
}
```

### Property Testing

Use proptest for numeric/geometric code:

```rust
use proptest::prelude::*;

proptest! {
    #[test]
    fn matrix_inverse_roundtrip(
        a in -1000.0f32..1000.0,
        b in -1000.0f32..1000.0,
    ) {
        // ...
    }
}
```

### Benchmarks

Add benchmarks for performance-critical code:

```bash
cargo bench -p skia-rs-bench
```

### Fuzzing

Run fuzz tests for robustness:

```bash
cargo +nightly fuzz run -O fuzz_path -- -max_total_time=60
```

`-O` keeps debug assertions and overflow checks on for the skia-rs crates
only; see [fuzz/README.md](fuzz/README.md).

## Documentation

### Rustdoc

All public items must have doc comments:

```rust
/// A 2D point with floating-point coordinates.
///
/// Corresponds to Skia's `SkPoint`.
///
/// # Examples
///
/// ```
/// use skia_rs_core::Point;
/// let p = Point::new(10.0, 20.0);
/// assert_eq!(p.length(), (500.0_f32).sqrt());
/// ```
#[derive(Debug, Clone, Copy)]
pub struct Point {
    pub x: Scalar,
    pub y: Scalar,
}
```

### README Updates

Update crate READMEs when adding features.

## Release Process

Releases are managed by maintainers. The process:

1. Create a `release/x.y.z` branch from `develop`
2. Update version in `Cargo.toml` (workspace) and `CHANGELOG.md`
3. Open the release PR against `main`
4. Tag the merge commit on `main` and push the tag: `git tag -a vx.y.z -m "Release vx.y.z"` (the release workflow checks that the tag matches the workspace version and that the tagged commit is on `main`)
5. The release workflow then publishes the crates to crates.io with Trusted Publishing (OIDC, no stored token), skipping any version already there. `./scripts/publish.sh --execute` remains as a manual fallback
6. Merge `main` back into `develop`

## Getting Help

- **Issues** - Bug reports and feature requests
- **Discussions** - Questions and ideas
- **Discord** - Real-time chat (coming soon)

## Recognition

Contributors are recognized in:
- Git history
- Release notes
- README acknowledgments

Thank you for contributing to skia-rs! 🦀
