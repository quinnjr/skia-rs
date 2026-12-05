#!/usr/bin/env bash
#
# Publish skia-rs crates to crates.io
#
# This script publishes crates in dependency order with:
# - Version checking to skip already-published crates
# - Exponential backoff for rate limiting
# - Automatic retry on failure
#
# Usage:
#   ./scripts/publish.sh              # Dry run (shows what would be published)
#   ./scripts/publish.sh --execute    # Actually publish to crates.io
#   ./scripts/publish.sh --check      # Only check versions, don't publish
#

set -euo pipefail

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
CYAN='\033[0;36m'
MAGENTA='\033[0;35m'
NC='\033[0m' # No Color

# Configuration
MAX_RETRIES=5
INITIAL_BACKOFF=10      # Initial wait time in seconds
MAX_BACKOFF=300         # Maximum wait time (5 minutes)
BACKOFF_MULTIPLIER=2    # Exponential backoff multiplier
INDEX_WAIT=45           # Time to wait for crates.io to index a new crate

# Crates in dependency order (must publish in this order)
# Note: skia-rs-bench is excluded (publish = false, internal benchmarks only)
# Note: skia-rs (the combined crate) MUST be published LAST as it depends on all others
CRATES=(
    # Foundation crates (no internal dependencies)
    "skia-rs-core"
    # Geometry (depends on: core)
    "skia-rs-path"
    # Styling (depends on: core, path)
    "skia-rs-paint"
    # Text (depends on: core, path, paint)
    "skia-rs-text"
    # Image codecs (depends on: core)
    "skia-rs-codec"
    # Drawing (depends on: core, path, paint)
    "skia-rs-canvas"
    # GPU backends (depends on: core, path, paint, canvas)
    "skia-rs-gpu"
    # SVG (depends on: core, path, paint, canvas)
    "skia-rs-svg"
    # PDF (depends on: core, path, paint, canvas, text)
    "skia-rs-pdf"
    # Lottie animations (depends on: core, path, paint, canvas)
    "skia-rs-skottie"
    # C FFI bindings (depends on: all above)
    "skia-rs-ffi"
    # High-level safe API (depends on: all above)
    "skia-rs-safe"
    # Combined crate - MUST BE LAST (depends on: all above)
    "skia-rs"
)

# Parse arguments
MODE="dry-run"
if [[ "${1:-}" == "--execute" ]]; then
    MODE="execute"
elif [[ "${1:-}" == "--check" ]]; then
    MODE="check"
fi

# Get the workspace root
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
WORKSPACE_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

# =============================================================================
# Utility Functions
# =============================================================================

log_info() {
    echo -e "${BLUE}ℹ${NC} $*"
}

log_success() {
    echo -e "${GREEN}✓${NC} $*"
}

log_warning() {
    echo -e "${YELLOW}⚠${NC} $*"
}

log_error() {
    echo -e "${RED}✗${NC} $*"
}

log_step() {
    echo -e "${CYAN}→${NC} $*"
}

# =============================================================================
# Version Functions
# =============================================================================

# Get local version from Cargo.toml
get_local_version() {
    local crate_name="$1"
    local crate_dir="$WORKSPACE_ROOT/crates/$crate_name"

    if [[ -f "$crate_dir/Cargo.toml" ]]; then
        # Check if version is workspace-inherited
        if grep -q 'version.workspace = true' "$crate_dir/Cargo.toml"; then
            # Get version from workspace Cargo.toml
            # `|| true`: a missing version line must yield an empty string (reported
            # by the caller), not a silent `set -e`/pipefail exit.
            { grep '^version = ' "$WORKSPACE_ROOT/Cargo.toml" || true; } | head -1 | sed 's/version = "\(.*\)"/\1/'
        else
            # Get version directly from crate Cargo.toml
            { grep '^version = ' "$crate_dir/Cargo.toml" || true; } | head -1 | sed 's/version = "\(.*\)"/\1/'
        fi
    else
        echo ""
    fi
}

# Get published version from crates.io with retry.
#
# Prints the newest published version on stdout (empty if the crate has never
# been published) and returns 0. Returns 1 - after printing a diagnostic on
# stderr - when crates.io could not be queried (network failure, rate limit,
# unexpected HTTP status), so callers can tell "not published" apart from
# "don't know". Callers MUST handle the failure explicitly: under `set -e` an
# unguarded `var=$(get_published_version ...)` would silently kill the script.
get_published_version() {
    local crate_name="$1"
    local retries=3
    local backoff=2
    local body_file
    local http_code
    local i

    body_file="$(mktemp)"

    for ((i = 1; i <= retries; i++)); do
        http_code=$(curl -s --max-time 10 -o "$body_file" -w '%{http_code}' \
            -H "User-Agent: skia-rs-publish-script/1.0" \
            "https://crates.io/api/v1/crates/$crate_name" 2>/dev/null) || http_code="000"

        case "$http_code" in
            200)
                grep -oP '"newest_version"\s*:\s*"\K[^"]+' "$body_file" | head -1 || true
                rm -f "$body_file"
                return 0
                ;;
            404)
                # Crate has never been published.
                rm -f "$body_file"
                echo ""
                return 0
                ;;
            *)
                # 429 (rate limited), 5xx, or no response at all: retry.
                if [[ $i -lt $retries ]]; then
                    sleep "$backoff"
                    backoff=$((backoff * 2))
                fi
                ;;
        esac
    done

    rm -f "$body_file"
    echo "crates.io lookup for $crate_name failed (last HTTP status: $http_code)" >&2
    return 1
}

# Check whether one exact version of a crate exists on crates.io.
#
# Returns 0 if it is published, 1 if it is not, and 2 - after printing a
# diagnostic on stderr - if crates.io could not be queried. Asking for the
# exact version (rather than comparing with the newest one) stays correct
# when a newer version already exists, e.g. while publishing a patch release
# of an older line.
version_is_published() {
    local crate_name="$1"
    local version="$2"
    local retries=3
    local backoff=2
    local http_code
    local i

    for ((i = 1; i <= retries; i++)); do
        http_code=$(curl -s --max-time 10 -o /dev/null -w '%{http_code}' \
            -H "User-Agent: skia-rs-publish-script/1.0" \
            "https://crates.io/api/v1/crates/$crate_name/$version" 2>/dev/null) || http_code="000"

        case "$http_code" in
            200)
                return 0
                ;;
            404)
                return 1
                ;;
            *)
                if [[ $i -lt $retries ]]; then
                    sleep "$backoff"
                    backoff=$((backoff * 2))
                fi
                ;;
        esac
    done

    echo "crates.io lookup for $crate_name@$version failed (last HTTP status: $http_code)" >&2
    return 2
}

# =============================================================================
# Publishing Functions
# =============================================================================

# Calculate backoff time with exponential increase
calculate_backoff() {
    local attempt="$1"
    local backoff=$INITIAL_BACKOFF

    for ((i=1; i<attempt; i++)); do
        backoff=$((backoff * BACKOFF_MULTIPLIER))
        if [[ $backoff -gt $MAX_BACKOFF ]]; then
            backoff=$MAX_BACKOFF
            break
        fi
    done

    echo $backoff
}

# Publish a single crate with retry and exponential backoff
publish_crate() {
    local crate_name="$1"
    local crate_dir="$WORKSPACE_ROOT/crates/$crate_name"
    local local_ver
    local_ver=$(get_local_version "$crate_name")

    for ((attempt=1; attempt<=MAX_RETRIES; attempt++)); do
        log_step "Publishing $crate_name@$local_ver (attempt $attempt/$MAX_RETRIES)..."

        # Try to publish
        local output
        local exit_code=0
        output=$(cd "$crate_dir" && cargo publish --no-verify 2>&1) || exit_code=$?

        if [[ $exit_code -eq 0 ]]; then
            log_success "Published $crate_name@$local_ver"
            return 0
        fi

        # crates.io says "already uploaded"; cargo's own pre-flight check says
        # "already exists on crates.io index".
        if grep -qE "already uploaded|already exists" <<< "$output"; then
            log_warning "$crate_name@$local_ver is already published (race condition)"
            return 0
        fi

        # Classify the failure for the log. Every kind is retried the same
        # way; a here-string (not `echo | grep -q`) keeps `pipefail` from
        # turning an early grep exit into a false "no match".
        local reason="Publish failed"
        if grep -qi "rate limit" <<< "$output"; then
            reason="Rate limited"
        elif grep -qi "timed out" <<< "$output"; then
            reason="Request timed out"
        elif grep -qE "(status|got|HTTP)[^0-9]{0,20}5(00|02|03|04)([^0-9]|$)" <<< "$output"; then
            # An HTTP 5xx status reported by cargo, e.g. "got 503" or
            # "status 502 Bad Gateway" - not any number containing "500".
            reason="Server error"
        elif grep -q "failed to select a version" <<< "$output"; then
            reason="Dependency not yet indexed"
        fi

        if [[ $attempt -lt $MAX_RETRIES ]]; then
            local backoff
            backoff=$(calculate_backoff "$attempt")
            log_warning "$reason. Waiting ${backoff}s before retry..."
            tail -n 5 <<< "$output"
            sleep "$backoff"
        else
            # Last attempt, whatever the reason: show cargo's full output so
            # the failure can be diagnosed.
            log_error "Failed to publish $crate_name after $MAX_RETRIES attempts (last failure: $reason)"
            printf '%s\n' "$output"
            return 1
        fi
    done

    return 1
}

# Wait for crate to be indexed on crates.io
wait_for_index() {
    local crate_name="$1"
    local expected_version="$2"
    local max_wait=300  # 5 minutes max
    local waited=0
    local check_interval=15

    log_step "Waiting for crates.io to index $crate_name@$expected_version..."

    while [[ $waited -lt $max_wait ]]; do
        sleep $check_interval
        waited=$((waited + check_interval))

        local status=0
        version_is_published "$crate_name" "$expected_version" || status=$?

        if [[ $status -eq 0 ]]; then
            log_success "$crate_name@$expected_version is now indexed"
            return 0
        fi

        if [[ $status -eq 2 ]]; then
            # Transient lookup failure: keep waiting rather than aborting a
            # half-finished publish run.
            log_warning "Could not query crates.io for $crate_name; will retry"
            continue
        fi

        echo -e "  ${YELLOW}...still waiting (${waited}s elapsed)${NC}"
    done

    log_warning "$crate_name may not be indexed yet, continuing anyway..."
    return 0
}

# =============================================================================
# Main Script
# =============================================================================

echo ""
echo -e "${MAGENTA}╔════════════════════════════════════════════════════════════════╗${NC}"
echo -e "${MAGENTA}║           skia-rs Crates.io Publishing Script                  ║${NC}"
echo -e "${MAGENTA}╠════════════════════════════════════════════════════════════════╣${NC}"
echo -e "${MAGENTA}║  Features:                                                     ║${NC}"
echo -e "${MAGENTA}║  • Version checking (skip already-published)                   ║${NC}"
echo -e "${MAGENTA}║  • Exponential backoff for rate limiting                       ║${NC}"
echo -e "${MAGENTA}║  • Automatic retry on failure (${MAX_RETRIES} attempts)                     ║${NC}"
echo -e "${MAGENTA}║  • Waits for crates.io indexing between publishes              ║${NC}"
echo -e "${MAGENTA}╚════════════════════════════════════════════════════════════════╝${NC}"
echo ""

case "$MODE" in
    "dry-run")
        echo -e "${YELLOW}🔍 DRY RUN MODE${NC} - No crates will be published"
        echo -e "   Run with ${CYAN}--execute${NC} to actually publish"
        echo -e "   Run with ${CYAN}--check${NC} to only check versions"
        ;;
    "check")
        echo -e "${BLUE}📋 CHECK MODE${NC} - Only checking versions"
        ;;
    "execute")
        echo -e "${RED}⚠️  EXECUTE MODE${NC} - Crates will be published to crates.io"
        echo ""
        echo -e "${YELLOW}Press Enter to continue or Ctrl+C to abort...${NC}"
        read -r
        ;;
esac
echo ""

# Pre-flight checks before anything is published
if [[ "$MODE" == "execute" ]]; then
    if ! command -v cargo &>/dev/null; then
        log_error "cargo is not available"
        exit 1
    fi

    # Publish only what was released: HEAD must carry the tag for the
    # workspace version (see VERSIONING.md, "Release Process"). Set
    # SKIA_RS_PUBLISH_ALLOW_UNTAGGED=1 to override deliberately.
    WORKSPACE_VERSION=$({ grep '^version = ' "$WORKSPACE_ROOT/Cargo.toml" || true; } | head -1 | sed 's/version = "\(.*\)"/\1/')
    if [[ -z "$WORKSPACE_VERSION" ]]; then
        log_error "Could not read [workspace.package] version from Cargo.toml"
        exit 1
    fi
    if [[ "${SKIA_RS_PUBLISH_ALLOW_UNTAGGED:-0}" != "1" ]]; then
        if ! grep -qx "v$WORKSPACE_VERSION" <<< "$(git -C "$WORKSPACE_ROOT" tag --points-at HEAD)"; then
            log_error "HEAD is not tagged v$WORKSPACE_VERSION; check out the release tag before publishing"
            log_info "(set SKIA_RS_PUBLISH_ALLOW_UNTAGGED=1 to publish anyway)"
            exit 1
        fi
    fi
fi

# First pass: check all versions
log_info "Checking crate versions against crates.io..."
echo ""

declare -A CRATE_STATUS
declare -A CRATE_LOCAL_VER
declare -A CRATE_PUBLISHED_VER

PUBLISHED=0
SKIPPED=0
TO_PUBLISH=0
ERRORS=0

for crate in "${CRATES[@]}"; do
    local_ver=$(get_local_version "$crate")
    CRATE_LOCAL_VER[$crate]="$local_ver"

    # Small delay to avoid rate limiting during version checks
    sleep 0.5

    if [[ -z "$local_ver" ]]; then
        log_error "$crate - Could not read local version"
        CRATE_STATUS[$crate]="error"
        ((ERRORS++)) || true
        continue
    fi

    # A failed lookup is an error, not "never published": guessing would make
    # the script try to re-publish crates that are already on crates.io.
    if ! published_ver=$(get_published_version "$crate"); then
        log_error "$crate - Could not determine the published version"
        CRATE_STATUS[$crate]="error"
        ((ERRORS++)) || true
        continue
    fi
    CRATE_PUBLISHED_VER[$crate]="$published_ver"

    # The newest version is only used for the message below; whether this
    # exact version still has to be published is asked directly.
    already_published=0
    version_is_published "$crate" "$local_ver" || already_published=$?
    if [[ $already_published -eq 2 ]]; then
        log_error "$crate - Could not determine whether $local_ver is published"
        CRATE_STATUS[$crate]="error"
        ((ERRORS++)) || true
        continue
    fi

    if [[ $already_published -eq 0 ]]; then
        echo -e "  ${GREEN}✓${NC} $crate@$local_ver - ${GREEN}Already published${NC}"
        CRATE_STATUS[$crate]="published"
        ((SKIPPED++)) || true
    else
        if [[ -z "$published_ver" ]]; then
            echo -e "  ${YELLOW}○${NC} $crate@$local_ver - ${YELLOW}New crate${NC}"
        else
            echo -e "  ${YELLOW}○${NC} $crate@$local_ver - ${YELLOW}Update (newest published: $published_ver)${NC}"
        fi
        CRATE_STATUS[$crate]="needs_publish"
        ((TO_PUBLISH++)) || true
    fi
done

echo ""
echo -e "${BLUE}┌─────────────────────────────────────┐${NC}"
echo -e "${BLUE}│          Version Summary            │${NC}"
echo -e "${BLUE}├─────────────────────────────────────┤${NC}"
echo -e "${BLUE}│${NC}  ${GREEN}Already published:${NC} $SKIPPED              ${BLUE}│${NC}"
echo -e "${BLUE}│${NC}  ${YELLOW}To publish:${NC} $TO_PUBLISH                      ${BLUE}│${NC}"
echo -e "${BLUE}│${NC}  ${RED}Errors:${NC} $ERRORS                          ${BLUE}│${NC}"
echo -e "${BLUE}└─────────────────────────────────────┘${NC}"
echo ""

if [[ $ERRORS -gt 0 ]]; then
    log_error "Could not determine local or published versions for $ERRORS crate(s); nothing was published"
    exit 1
fi

if [[ $TO_PUBLISH -eq 0 ]]; then
    log_success "All crates are already published at the current version!"
    exit 0
fi

# Handle check mode
if [[ "$MODE" == "check" ]]; then
    log_info "Check complete. Run with --execute to publish."
    exit 0
fi

# Handle dry run
if [[ "$MODE" == "dry-run" ]]; then
    echo -e "${YELLOW}Would publish the following crates in order:${NC}"
    echo ""
    idx=1
    for crate in "${CRATES[@]}"; do
        if [[ "${CRATE_STATUS[$crate]:-}" == "needs_publish" ]]; then
            local_ver="${CRATE_LOCAL_VER[$crate]}"
            echo -e "  ${CYAN}$idx.${NC} $crate@$local_ver"
            ((idx++)) || true
        fi
    done
    echo ""
    echo -e "${YELLOW}Run with --execute to publish these crates${NC}"
    exit 0
fi

# =============================================================================
# Execute Publishing
# =============================================================================

echo -e "${BLUE}Starting publish process...${NC}"
echo ""

PUBLISHED=0
FAILED=0
START_TIME=$(date +%s)

for crate in "${CRATES[@]}"; do
    if [[ "${CRATE_STATUS[$crate]:-}" != "needs_publish" ]]; then
        continue
    fi

    local_ver="${CRATE_LOCAL_VER[$crate]}"

    echo ""
    echo -e "${BLUE}━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━${NC}"
    echo -e "${BLUE}Publishing: $crate@$local_ver${NC}"
    echo -e "${BLUE}━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━${NC}"

    if publish_crate "$crate"; then
        ((PUBLISHED++)) || true

        # Wait for crates.io to index before publishing dependent crates
        # This is important to avoid "failed to select a version" errors
        wait_for_index "$crate" "$local_ver"
    else
        ((FAILED++)) || true
        log_error "Failed to publish $crate"

        echo ""
        echo -e "${RED}Continue with remaining crates? [y/N]${NC}"
        read -r response
        if [[ ! "$response" =~ ^[Yy]$ ]]; then
            log_error "Aborting publish process."
            break
        fi
    fi
done

END_TIME=$(date +%s)
DURATION=$((END_TIME - START_TIME))

echo ""
echo -e "${MAGENTA}╔════════════════════════════════════════════════════════════════╗${NC}"
echo -e "${MAGENTA}║                    Publishing Complete                         ║${NC}"
echo -e "${MAGENTA}╠════════════════════════════════════════════════════════════════╣${NC}"
echo -e "${MAGENTA}║${NC}  ${GREEN}Published:${NC} $PUBLISHED                                              ${MAGENTA}║${NC}"
echo -e "${MAGENTA}║${NC}  ${YELLOW}Skipped:${NC} $SKIPPED                                                ${MAGENTA}║${NC}"
echo -e "${MAGENTA}║${NC}  ${RED}Failed:${NC} $FAILED                                                 ${MAGENTA}║${NC}"
echo -e "${MAGENTA}║${NC}  ${BLUE}Duration:${NC} ${DURATION}s                                              ${MAGENTA}║${NC}"
echo -e "${MAGENTA}╚════════════════════════════════════════════════════════════════╝${NC}"
echo ""

if [[ $FAILED -gt 0 ]]; then
    log_error "Some crates failed to publish. Check the output above for details."
    exit 1
fi

if [[ $PUBLISHED -gt 0 ]]; then
    log_success "All crates published successfully!"
    echo ""
    echo -e "${CYAN}View your crates at:${NC}"
    for crate in "${CRATES[@]}"; do
        if [[ "${CRATE_STATUS[$crate]:-}" == "needs_publish" ]]; then
            echo -e "  ${BLUE}https://crates.io/crates/$crate${NC}"
        fi
    done
fi

exit 0
