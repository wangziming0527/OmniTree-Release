#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/env.sh"

if [ "$#" -lt 2 ]; then
  echo "Usage: $0 GMR_SMPLX_NPZ_DIR G1_PKL_DIR [extra smplx_to_robot_dataset.py args]" >&2
  exit 1
fi

INPUT_DIR="$(abspath_from_cwd "$1")"
OUTPUT_DIR="$(abspath_from_cwd "$2")"
shift 2

OVERRIDE_ARGS=()
if [ "${OVERRIDE:-0}" != "0" ]; then
  OVERRIDE_ARGS=(--override)
fi

cd "${TOOLKIT_ROOT}/HoloMotion"
exec "$PYTHON_BIN" thirdparties/GMR/scripts/smplx_to_robot_dataset.py \
  --src_folder "$INPUT_DIR" \
  --tgt_folder "$OUTPUT_DIR" \
  --num_cpus "${NUM_CPUS:-16}" \
  --robot unitree_g1 \
  "${OVERRIDE_ARGS[@]}" \
  "$@"
