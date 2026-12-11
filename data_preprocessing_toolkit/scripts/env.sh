#!/usr/bin/env bash
set -euo pipefail

TOOLKIT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export TOOLKIT_ROOT

export PYTHONPATH="${TOOLKIT_ROOT}/GVHMR:${TOOLKIT_ROOT}/HoloMotion:${TOOLKIT_ROOT}/HoloMotion/thirdparties/GMR:${TOOLKIT_ROOT}/HoloMotion/thirdparties/GMR/third_party/poselib:${TOOLKIT_ROOT}/HoloMotion/thirdparties/SMPLSim:${PYTHONPATH:-}"

export PYOPENGL_PLATFORM="${PYOPENGL_PLATFORM:-egl}"
export EGL_DEVICE_ID="${EGL_DEVICE_ID:-0}"

if [ -n "${PYTHON:-}" ]; then
  PYTHON_BIN="$PYTHON"
elif command -v python3 >/dev/null 2>&1; then
  PYTHON_BIN="python3"
else
  PYTHON_BIN="python"
fi
export PYTHON_BIN

abspath_from_cwd() {
  case "$1" in
    /*) printf "%s\n" "$1" ;;
    *) printf "%s/%s\n" "$(pwd)" "$1" ;;
  esac
}
