#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/env.sh"

if [ "$#" -lt 2 ]; then
  echo "Usage: $0 INPUT_SEGMENT_DIR OUTPUT_ROOT [extra demo_folder.py args]" >&2
  exit 1
fi

INPUT_DIR="$(abspath_from_cwd "$1")"
OUTPUT_ROOT="$(abspath_from_cwd "$2")"
shift 2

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

REUSE_ARGS=()
if [ "${REUSE_PREPROCESS_MODELS:-0}" != "0" ]; then
  REUSE_ARGS=(--reuse_preprocess_models)
fi

cd "${TOOLKIT_ROOT}/GVHMR"
exec "$PYTHON_BIN" tools/demo/demo_folder.py \
  -f "$INPUT_DIR" \
  -d "$OUTPUT_ROOT" \
  --gpus "${GPUS:-0}" \
  "${STATIC_ARGS[@]}" \
  "${DPVO_ARGS[@]}" \
  "${RENDER_ARGS[@]}" \
  "${REUSE_ARGS[@]}" \
  "$@"
