#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/env.sh"

if [ "$#" -lt 2 ]; then
  echo "Usage: $0 INPUT_CLIPS_DIR OUTPUT_CLIPS_DIR [extra postprocess.py args]" >&2
  exit 1
fi

INPUT_DIR="$(abspath_from_cwd "$1")"
OUTPUT_DIR="$(abspath_from_cwd "$2")"
shift 2

cd "${TOOLKIT_ROOT}/HoloMotion"
exec "$PYTHON_BIN" my_utils/postprocess.py \
  --input_dir "$INPUT_DIR" \
  --output_dir "$OUTPUT_DIR" \
  --vel_threshold "${VEL_THRESHOLD:-0.05}" \
  --foot_thickness "${FOOT_THICKNESS:-0.04}" \
  "$@"
