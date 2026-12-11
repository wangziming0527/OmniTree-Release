#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/env.sh"

check_exists() {
  if [ ! -e "$1" ]; then
    echo "Missing: $1" >&2
    exit 1
  fi
  echo "OK: $1"
}

check_exists "${TOOLKIT_ROOT}/GVHMR/hmr4d"
check_exists "${TOOLKIT_ROOT}/GVHMR/tools/demo/demo.py"
check_exists "${TOOLKIT_ROOT}/GVHMR/inputs/checkpoints"
check_exists "${TOOLKIT_ROOT}/HoloMotion/convert_batch_gvhmr_to_gmr.py"
check_exists "${TOOLKIT_ROOT}/HoloMotion/holomotion/src/motion_retargeting/gmr_to_holomotion.py"
check_exists "${TOOLKIT_ROOT}/HoloMotion/holomotion/src/motion_retargeting/pack_hdf5.py"
check_exists "${TOOLKIT_ROOT}/HoloMotion/thirdparties/GMR/general_motion_retargeting"
check_exists "${TOOLKIT_ROOT}/HoloMotion/thirdparties/GMR/assets/body_models"
check_exists "${TOOLKIT_ROOT}/HoloMotion/thirdparties/SMPLSim/smpl_sim"

"$PYTHON_BIN" - <<'PY'
import importlib
mods = [
    "hmr4d",
    "general_motion_retargeting",
    "smpl_sim",
    "holomotion.src.motion_retargeting.gmr_to_holomotion",
]
missing = []
for name in mods:
    try:
        importlib.import_module(name)
    except Exception as exc:
        missing.append((name, exc))
        print(f"IMPORT MISSING: {name}: {exc}")
    else:
        print(f"IMPORT OK: {name}")
if missing:
    raise SystemExit("Path checks passed, but the current Python environment is missing runtime dependencies.")
PY

echo "Package check passed."
