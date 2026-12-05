#!/usr/bin/env bash
#
# Helper functions for crate auditing.
#
# Usage (from the repository root):
#   source scripts/audit-helpers.sh
#   find_todos skia-rs-core
#
# Or run a single helper directly:
#   ./scripts/audit-helpers.sh find_todos skia-rs-core

# Strict mode only when executed; when sourced it would leak into (and
# possibly kill) the caller's interactive shell.
if [[ "${BASH_SOURCE[0]}" == "${0}" ]]; then
    set -euo pipefail
fi

_audit_require_rg() {
    if ! command -v rg >/dev/null 2>&1; then
        echo "error: ripgrep ('rg') is required but was not found on PATH" >&2
        return 1
    fi
}

_audit_crate_src() {
    local crate="${1:?usage: <helper> <crate-name>, e.g. skia-rs-core}"
    local src="crates/${crate}/src"
    if [[ ! -d "${src}" ]]; then
        echo "error: '${src}' not found (run from the repository root)" >&2
        return 1
    fi
    printf '%s\n' "${src}"
}

# Find all TODO/FIXME comments
find_todos() {
    local src
    _audit_require_rg || return 1
    src="$(_audit_crate_src "${1:-}")" || return 1
    echo "=== TODOs in ${1} ==="
    # rg exits 1 when nothing matches; that is not an error here.
    rg "TODO|FIXME|todo!|unimplemented!|panic!.*[Nn]ot implemented" "${src}/" -n --color=never || true
}

# Find placeholder returns
find_placeholders() {
    local src
    _audit_require_rg || return 1
    src="$(_audit_crate_src "${1:-}")" || return 1
    echo "=== Potential placeholders in ${1} ==="
    # Look for suspicious patterns - NOTE: May include false positives, manual review needed
    rg "return None|return false|return 0\.0|return Vec::new\(\)|Some\(self\.clone\(\)\)" \
        "${src}/" -n --color=never -A 2 -B 2 || true
}

# List all public APIs
list_public_apis() {
    local src
    _audit_require_rg || return 1
    src="$(_audit_crate_src "${1:-}")" || return 1
    echo "=== Public APIs in ${1} ==="
    rg "pub (fn|struct|enum|trait|type|const|mod|use)" "${src}/" -n --color=never || true
}

# Count functions in a file
count_functions() {
    local file="${1:?usage: count_functions <file>}"
    _audit_require_rg || return 1
    rg "^\s*(pub\s+)?fn\s+" "${file}" -c || echo 0
}

# Allow `./scripts/audit-helpers.sh <helper> <args...>`.
if [[ "${BASH_SOURCE[0]}" == "${0}" ]]; then
    if [[ $# -lt 1 ]]; then
        echo "usage: $0 {find_todos|find_placeholders|list_public_apis|count_functions} <arg>" >&2
        exit 2
    fi
    case "$1" in
        find_todos | find_placeholders | list_public_apis | count_functions)
            "$@"
            ;;
        *)
            echo "error: unknown helper '$1'" >&2
            exit 2
            ;;
    esac
fi
