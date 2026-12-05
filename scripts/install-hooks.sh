#!/usr/bin/env bash
#
# Install the repository's git hooks (.cargo-husky/hooks).
#
# Usage (from anywhere inside a checkout or worktree of this repository):
#   ./scripts/install-hooks.sh            # install
#   ./scripts/install-hooks.sh --check    # report whether they are installed
#   ./scripts/install-hooks.sh --uninstall
#
# Why this exists: cargo-husky (a dev-dependency of skia-rs-core) copies the
# hooks into .git/hooks from its build script, but it only understands a
# `.git` *directory*. In a `git worktree` (and in a submodule) `.git` is a
# file, so there it prints a warning and installs nothing - commits and
# pushes then go through unchecked.
#
# This script instead points git at the tracked hook directory:
#
#   git config core.hooksPath .cargo-husky/hooks
#
# The setting lives in the repository's shared config, so one run covers the
# main checkout and every worktree, and the relative path is resolved from
# the top of whichever working tree git is running in - each worktree uses
# the hooks of the branch it has checked out, and hook changes take effect
# without reinstalling.
#
# Git LFS: with `core.hooksPath` set, the hooks that `git lfs install` wrote
# to .git/hooks are no longer run. The hook directory therefore carries its
# own post-checkout, post-commit and post-merge hooks that call git-lfs, and
# pre-push runs `git lfs pre-push` after its checks. Do not run
# `git lfs install` (without `--skip-repo`) afterwards: it would try to
# write its stock hooks into the tracked directory.

set -euo pipefail

HOOKS_PATH=".cargo-husky/hooks"
EXPECTED_HOOKS=(commit-msg pre-commit pre-push post-checkout post-commit post-merge)

usage() {
    echo "Usage: $0 [--check | --uninstall]" >&2
}

MODE="install"
case "${1:-}" in
    "") ;;
    --check) MODE="check" ;;
    --uninstall) MODE="uninstall" ;;
    -h | --help)
        usage
        exit 0
        ;;
    *)
        echo "error: unknown argument '$1'" >&2
        usage
        exit 2
        ;;
esac

if ! TOPLEVEL="$(git rev-parse --show-toplevel 2>/dev/null)"; then
    echo "error: not inside a git working tree" >&2
    exit 1
fi

current="$(git -C "$TOPLEVEL" config --get core.hooksPath || true)"

if [[ "$MODE" == "uninstall" ]]; then
    if [[ "$current" == "$HOOKS_PATH" ]]; then
        git -C "$TOPLEVEL" config --unset core.hooksPath
        echo "Removed core.hooksPath; git uses .git/hooks again."
    else
        echo "core.hooksPath is '${current:-<unset>}', not '$HOOKS_PATH'; nothing changed."
    fi
    exit 0
fi

# The hooks must exist and be executable in this working tree.
missing=0
for hook in "${EXPECTED_HOOKS[@]}"; do
    if [[ ! -x "$TOPLEVEL/$HOOKS_PATH/$hook" ]]; then
        echo "error: $HOOKS_PATH/$hook is missing or not executable" >&2
        missing=1
    fi
done
if [[ $missing -ne 0 ]]; then
    exit 1
fi

if [[ "$MODE" == "check" ]]; then
    if [[ "$current" == "$HOOKS_PATH" ]]; then
        echo "Hooks are installed (core.hooksPath = $HOOKS_PATH)."
        exit 0
    fi
    echo "Hooks are NOT installed (core.hooksPath = ${current:-<unset>}); run $0" >&2
    exit 1
fi

if [[ -n "$current" && "$current" != "$HOOKS_PATH" ]]; then
    echo "error: core.hooksPath is already set to '$current'." >&2
    echo "Unset it (git config --unset core.hooksPath) and re-run, or chain these hooks from yours." >&2
    exit 1
fi

if ! command -v git-lfs >/dev/null 2>&1; then
    echo "warning: 'git-lfs' was not found on your PATH; the pre-push hook will refuse to push until it is installed." >&2
fi

git -C "$TOPLEVEL" config core.hooksPath "$HOOKS_PATH"
echo "Installed: core.hooksPath = $HOOKS_PATH (applies to this checkout and all its worktrees)."
