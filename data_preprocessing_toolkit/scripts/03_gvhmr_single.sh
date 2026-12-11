#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/env.sh"

if [ "$#" -lt 1 ]; then
  echo "Usage: $0 VIDEO_PATH [OUTPUT_ROOT] [extra demo.py args]" >&2
  exit 1
fi

VIDEO_PATH="$(abspath_from_cwd "$1")"
shift
OUTPUT_ROOT="${1:-${TOOLKIT_ROOT}/work/gvhmr_single}"
if [ "$#" -gt 0 ]; then
  OUTPUT_ROOT="$(abspath_from_cwd "$OUTPUT_ROOT")"
  shift
else
  OUTPUT_ROOT="$(abspath_from_cwd "$OUTPUT_ROOT")"
fi

STATIC_ARGS=()
DPVO_ARGS=()
if [ "${USE_DPVO:-0}" != "0" ]; then
  DPVO_ARGS=(--use_dpvo)
elif [ "${STATIC_CAM:-1}" != "0" ]; then
  STATIC_ARGS=(--static_cam)
fi

RENDER_ARGS=()
if [ "${SKIP_RENDER:-1}" != "0" ]; then
  RENDER_ARGS=(--skip_render)
fi

cd "${TOOLKIT_ROOT}/GVHMR"
exec "$PYTHON_BIN" tools/demo/demo.py \
  --video "$VIDEO_PATH" \
  --output_root "$OUTPUT_ROOT" \
  "${STATIC_ARGS[@]}" \
  "${DPVO_ARGS[@]}" \
  "${RENDER_ARGS[@]}" \
  "$@"
