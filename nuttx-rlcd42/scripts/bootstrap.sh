#!/usr/bin/env bash
set -euo pipefail

fail() {
  printf 'bootstrap: %s\n' "$*" >&2
  exit 1
}

SCRIPT_DIR="$(CDPATH= cd -- "$(dirname -- "$0")" && pwd -P)"
PACKAGE_DIR="$(CDPATH= cd -- "$SCRIPT_DIR/.." && pwd -P)"
REPO_ROOT="$(CDPATH= cd -- "$PACKAGE_DIR/.." && pwd -P)"

# shellcheck disable=SC1091
. "$PACKAGE_DIR/manifest.env"

FORCE=0
if [[ "${1:-}" == "--force" ]]; then
  FORCE=1
elif [[ $# -gt 0 ]]; then
  fail "unknown argument '$1' (use --force to reset an existing NuttX workspace)"
fi

NUTTXSPACE="${NUTTXSPACE:-$REPO_ROOT/.nuttxspace}"
NUTTX_DIR="$NUTTXSPACE/nuttx"
APPS_DIR="$NUTTXSPACE/apps"

repo_is_clean() {
  local dir="$1"
  git -C "$dir" diff-index --quiet HEAD -- &&
    [[ -z "$(git -C "$dir" ls-files --others --exclude-standard)" ]]
}

prepare_repo() {
  local name="$1"
  local url="$2"
  local commit="$3"
  local dir="$4"

  if [[ ! -d "$dir/.git" ]]; then
    mkdir -p "$(dirname "$dir")"
    git clone "$url" "$dir"
  fi

  if [[ ! -d "$dir/.git" ]]; then
    fail "$dir is not a git checkout"
  fi

  git -C "$dir" fetch --quiet "$url" master

  if [[ "$FORCE" -eq 1 ]]; then
    git -C "$dir" checkout --detach --force "$commit"
    git -C "$dir" clean -fdx
  else
    if ! repo_is_clean "$dir"; then
      fail "$name checkout at $dir has local changes; use a fresh NUTTXSPACE or rerun bootstrap.sh --force"
    fi

    git -C "$dir" checkout --detach --quiet "$commit"
  fi
}

apply_tree_patch() {
  local name="$1"
  local dir="$2"
  local patch_file="$3"

  if ! git -C "$dir" apply --check --whitespace=nowarn "$patch_file"; then
    fail "$name patch does not apply cleanly to $dir"
  fi

  git -C "$dir" apply --whitespace=nowarn "$patch_file"
}

prepare_repo nuttx "$NUTTX_URL" "$NUTTX_COMMIT" "$NUTTX_DIR"
prepare_repo apps "$APPS_URL" "$APPS_COMMIT" "$APPS_DIR"

apply_tree_patch nuttx "$NUTTX_DIR" "$PACKAGE_DIR/patches/nuttx.patch"
apply_tree_patch apps "$APPS_DIR" "$PACKAGE_DIR/patches/apps.patch"

rsync -a "$PACKAGE_DIR/overlays/apps/" "$APPS_DIR/"

printf 'NuttX workspace ready:\n'
printf '  nuttx: %s at %s plus nuttx-rlcd42 patch\n' "$NUTTX_URL" "$NUTTX_COMMIT"
printf '  apps:  %s at %s plus apps patch and overlay\n' "$APPS_URL" "$APPS_COMMIT"
printf '  path:  %s\n' "$NUTTXSPACE"
printf '\nNext: %s/scripts/build.sh\n' "$PACKAGE_DIR"
