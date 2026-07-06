#!/usr/bin/env bash
set -euo pipefail

fail() {
  printf 'build: %s\n' "$*" >&2
  exit 1
}

SCRIPT_DIR="$(CDPATH= cd -- "$(dirname -- "$0")" && pwd -P)"
PACKAGE_DIR="$(CDPATH= cd -- "$SCRIPT_DIR/.." && pwd -P)"
REPO_ROOT="$(CDPATH= cd -- "$PACKAGE_DIR/.." && pwd -P)"

# shellcheck disable=SC1091
. "$PACKAGE_DIR/manifest.env"

NUTTXSPACE="${NUTTXSPACE:-$REPO_ROOT/.nuttxspace}"
NUTTX_DIR="$NUTTXSPACE/nuttx"
APPS_DIR="$NUTTXSPACE/apps"

if [[ ! -d "$NUTTX_DIR/boards/xtensa/esp32s3/esp32s3-rlcd42" ||
      ! -f "$APPS_DIR/mlearning/tflite-micro/micword_main.cc" ]]; then
  "$SCRIPT_DIR/bootstrap.sh"
fi

if [[ ! -d "$NUTTX_DIR" || ! -d "$APPS_DIR" ]]; then
  fail "missing NuttX workspace; run $SCRIPT_DIR/bootstrap.sh first"
fi

add_path_dir() {
  local dir="$1"
  if [[ -d "$dir" ]]; then
    PATH="$dir:$PATH"
  fi
}

add_path_dir "$HOME/.local/nuttx-tools/kconfig-frontends/bin"
add_path_dir "$HOME/.local/bin"

shopt -s nullglob
for dir in "$HOME"/.espressif/tools/xtensa-esp-elf/*/xtensa-esp-elf/bin; do
  add_path_dir "$dir"
done
shopt -u nullglob

export PATH

command -v kconfig-conf >/dev/null 2>&1 ||
  fail "kconfig-frontends is not on PATH; expected kconfig-conf"
command -v xtensa-esp-elf-gcc >/dev/null 2>&1 ||
  fail "xtensa-esp-elf-gcc is not on PATH"

cd "$NUTTX_DIR"
./tools/configure.sh -E -m -a ../apps "$BOARD_PROFILE"

if command -v sysctl >/dev/null 2>&1; then
  JOBS="${JOBS:-$(sysctl -n hw.ncpu)}"
else
  JOBS="${JOBS:-$(nproc 2>/dev/null || printf '8')}"
fi

make -j"$JOBS"

printf 'Build complete:\n'
printf '  %s/nuttx.bin\n' "$NUTTX_DIR"
printf '  %s/.config\n' "$NUTTX_DIR"
