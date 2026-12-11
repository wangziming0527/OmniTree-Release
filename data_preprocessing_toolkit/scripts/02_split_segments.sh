#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/env.sh"

if [ "$#" -lt 2 ]; then
  echo "Usage: $0 INPUT_SCENE_DIR OUTPUT_SEGMENT_DIR [extra split_segments.py args]" >&2
  exit 1
fi

INPUT_DIR="$(abspath_from_cwd "$1")"
OUTPUT_DIR="$(abspath_from_cwd "$2")"
shift 2

cd "${TOOLKIT_ROOT}/GVHMR"
exec "$PYTHON_BIN" split_segments.py \
  -i "$INPUT_DIR" \
  -o "$OUTPUT_DIR" \
  --gpus "${GPUS:-0}" \
  --vid_stride "${VID_STRIDE:-2}" \
  --boundary_mode "${BOUNDARY_MODE:-discard}" \
  "$@"
