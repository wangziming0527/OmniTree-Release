#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/env.sh"

if [ "$#" -lt 2 ]; then
  echo "Usage: $0 INPUT_VIDEO_DIR OUTPUT_SCENE_DIR [extra split_scenes.py args]" >&2
  exit 1
fi

INPUT_DIR="$(abspath_from_cwd "$1")"
OUTPUT_DIR="$(abspath_from_cwd "$2")"
shift 2

cd "${TOOLKIT_ROOT}/GVHMR"
exec "$PYTHON_BIN" my_utils/split_scenes.py \
  -i "$INPUT_DIR" \
  -o "$OUTPUT_DIR" \
  --vid_stride "${VID_STRIDE:-2}" \
  --boundary_mode "${BOUNDARY_MODE:-discard}" \
  -w "${WORKERS:-8}" \
  "$@"
