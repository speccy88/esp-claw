#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(CDPATH= cd -- "$(dirname -- "$0")" && pwd -P)"
PACKAGE_DIR="$(CDPATH= cd -- "$SCRIPT_DIR/.." && pwd -P)"
REPO_ROOT="$(CDPATH= cd -- "$PACKAGE_DIR/.." && pwd -P)"

# shellcheck disable=SC1091
. "$PACKAGE_DIR/manifest.env"

NUTTXSPACE="${NUTTXSPACE:-$REPO_ROOT/.nuttxspace}"
NUTTX_DIR="$NUTTXSPACE/nuttx"
PORT="${1:-${ESPTOOL_PORT:-$DEFAULT_SERIAL_PORT}}"

if [[ ! -d "$NUTTX_DIR" ]]; then
  printf 'flash: missing %s; run %s/scripts/build.sh first\n' "$NUTTX_DIR" "$PACKAGE_DIR" >&2
  exit 1
fi

make -C "$NUTTX_DIR" ESPTOOL_PORT="$PORT" flash
