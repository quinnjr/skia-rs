#!/usr/bin/env bash
#
# Build skia-rs for WebAssembly
#
# Usage:
#   ./scripts/build-wasm.sh           # Build for web
#   ./scripts/build-wasm.sh --nodejs  # Build for Node.js
#   ./scripts/build-wasm.sh --bundler # Build for bundlers
#   ./scripts/build-wasm.sh --all     # Build for all three
#

set -euo pipefail

# Colors
RED='\033[0;31m'
GREEN='\033[0;32m'
BLUE='\033[0;34m'
YELLOW='\033[1;33m'
NC='\033[0m'

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WORKSPACE_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
OUTPUT_DIR="$WORKSPACE_ROOT/pkg"
WASM_CRATE_DIR="$WORKSPACE_ROOT/crates/skia-rs-safe"
WASM_CRATE_MANIFEST="$WASM_CRATE_DIR/Cargo.toml"

usage() {
    echo "Usage: $0 [--nodejs | --bundler | --all]" >&2
}

# Parse arguments
TARGET="web"
case "${1:-}" in
    "")
        TARGET="web"
        ;;
    --web)
        TARGET="web"
        ;;
    --nodejs)
        TARGET="nodejs"
        ;;
    --bundler)
        TARGET="bundler"
        ;;
    --all)
        TARGET="all"
        ;;
    -h | --help)
        usage
        exit 0
        ;;
    *)
        echo -e "${RED}error:${NC} unknown argument '$1'" >&2
        usage
        exit 2
        ;;
esac

echo -e "${BLUE}╔════════════════════════════════════════════════════════════╗${NC}"
echo -e "${BLUE}║            skia-rs WebAssembly Build Script                ║${NC}"
echo -e "${BLUE}╚════════════════════════════════════════════════════════════╝${NC}"
echo ""

if [[ ! -f "$WASM_CRATE_MANIFEST" ]]; then
    echo -e "${RED}error:${NC} $WASM_CRATE_MANIFEST not found" >&2
    exit 1
fi

# wasm-pack refuses to build a crate that is not a cdylib. Check up front so
# the failure is explained here rather than after installing toolchains and
# wiping the previous output.
if ! grep -Eq '^[[:space:]]*crate-type[[:space:]]*=.*"cdylib"' "$WASM_CRATE_MANIFEST"; then
    echo -e "${RED}error:${NC} crates/skia-rs-safe is not built as a cdylib, so wasm-pack cannot package it." >&2
    echo "" >&2
    echo "Add the following to crates/skia-rs-safe/Cargo.toml and re-run this script:" >&2
    echo "" >&2
    echo "    [lib]" >&2
    echo "    crate-type = [\"cdylib\", \"rlib\"]" >&2
    echo "" >&2
    exit 1
fi

# Check for wasm-pack
if ! command -v wasm-pack &>/dev/null; then
    echo -e "${YELLOW}Installing wasm-pack...${NC}"
    cargo install wasm-pack --locked
fi

# Check for wasm32 target
if ! rustup target list --installed | grep -q '^wasm32-unknown-unknown$'; then
    echo -e "${YELLOW}Adding wasm32-unknown-unknown target...${NC}"
    rustup target add wasm32-unknown-unknown
fi

# Clean output
rm -rf "$OUTPUT_DIR"
mkdir -p "$OUTPUT_DIR"

# Build function. Everything after `--` is passed to `cargo build`.
build_wasm() {
    local target="$1"
    echo -e "${BLUE}Building for $target...${NC}"

    wasm-pack build "$WASM_CRATE_DIR" \
        --target "$target" \
        --out-dir "$OUTPUT_DIR/$target" \
        -- --features "std"

    echo -e "${GREEN}✓ Built for $target${NC}"
}

# Build based on target
case "$TARGET" in
    all)
        build_wasm web
        build_wasm nodejs
        build_wasm bundler
        ;;
    *)
        build_wasm "$TARGET"
        ;;
esac

echo ""
echo -e "${GREEN}╔════════════════════════════════════════════════════════════╗${NC}"
echo -e "${GREEN}║                    Build Complete!                          ║${NC}"
echo -e "${GREEN}╚════════════════════════════════════════════════════════════╝${NC}"
echo ""
echo -e "Output directory: ${BLUE}$OUTPUT_DIR${NC}"
echo ""
echo -e "${YELLOW}Usage in HTML (web target):${NC}"
echo "  <script type=\"module\">"
echo "    import init, { WasmSurface } from './pkg/web/skia_rs_safe.js';"
echo "    await init();"
echo "    const surface = new WasmSurface(800, 600);"
echo "  </script>"
echo ""
echo -e "${YELLOW}Usage in Node.js (nodejs target):${NC}"
echo "  const { WasmSurface } = require('./pkg/nodejs/skia_rs_safe');"
echo "  const surface = new WasmSurface(800, 600);"
