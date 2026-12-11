#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/env.sh"

if [ "$#" -lt 2 ]; then
  echo "Usage: $0 G1_PKL_DIR HOLOMOTION_OUTPUT_ROOT [extra gmr_to_holomotion.py hydra overrides]" >&2
  exit 1
fi

INPUT_DIR="$(abspath_from_cwd "$1")"
OUTPUT_ROOT="$(abspath_from_cwd "$2")"
shift 2

cd "${TOOLKIT_ROOT}/HoloMotion"
exec "$PYTHON_BIN" holomotion/src/motion_retargeting/gmr_to_holomotion.py \
  io.robot_config=holomotion/config/robot/unitree/G1/29dof/29dof_training_isaaclab.yaml \
  "io.src_dir=${INPUT_DIR}" \
  "io.out_root=${OUTPUT_ROOT}" \
  processing.target_fps="${TARGET_FPS:-50}" \
  "preprocess.pipeline=['legacy_to_ref_keys','tagging']" \
  ray.num_workers="${RAY_WORKERS:-16}" \
  "$@"
