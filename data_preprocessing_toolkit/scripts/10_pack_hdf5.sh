#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/env.sh"

if [ "$#" -lt 2 ]; then
  echo "Usage: $0 INPUT_CLIPS_OR_DATASET_ROOT OUTPUT_HDF5_ROOT [extra pack_hdf5.py hydra overrides]" >&2
  exit 1
fi

INPUT_DIR="$(abspath_from_cwd "$1")"
OUTPUT_DIR="$(abspath_from_cwd "$2")"
shift 2

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-}"

cd "${TOOLKIT_ROOT}/HoloMotion"
exec "$PYTHON_BIN" holomotion/src/motion_retargeting/pack_hdf5.py \
  "precomputed_npz_root=${INPUT_DIR}" \
  "hdf5_root=${OUTPUT_DIR}" \
  num_jobs="${NUM_JOBS:-16}" \
  compression="${COMPRESSION:-lzf}" \
  shard_target_gb="${SHARD_TARGET_GB:-1.0}" \
  "$@"
