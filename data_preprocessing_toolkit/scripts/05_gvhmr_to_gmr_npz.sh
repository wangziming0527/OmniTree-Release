#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/env.sh"

if [ "$#" -lt 2 ]; then
  echo "Usage: $0 GVHMR_OUTPUT_DIR GMR_SMPLX_NPZ_DIR" >&2
  exit 1
fi

INPUT_DIR="$(abspath_from_cwd "$1")"
OUTPUT_DIR="$(abspath_from_cwd "$2")"

cd "${TOOLKIT_ROOT}/HoloMotion"
exec "$PYTHON_BIN" convert_batch_gvhmr_to_gmr.py \
  -i "$INPUT_DIR" \
  -o "$OUTPUT_DIR"
