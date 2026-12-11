#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${SCRIPT_DIR}/env.sh"

GVHMR_CHECKPOINTS_SRC="${GVHMR_CHECKPOINTS_SRC:-}"
GMR_BODY_MODELS_SRC="${GMR_BODY_MODELS_SRC:-}"

if [ -z "$GVHMR_CHECKPOINTS_SRC" ] || [ -z "$GMR_BODY_MODELS_SRC" ]; then
  echo "Usage: GVHMR_CHECKPOINTS_SRC=/path/to/GVHMR/inputs/checkpoints GMR_BODY_MODELS_SRC=/path/to/GMR/assets/body_models bash $0" >&2
  exit 1
fi

require_dir() {
  if [ ! -d "$1" ]; then
    echo "Missing directory: $1" >&2
    exit 1
  fi
}

safe_link() {
  local src="$1"
  local dst="$2"
  require_dir "$src"
  mkdir -p "$(dirname "$dst")"
  if [ -e "$dst" ] && [ ! -L "$dst" ]; then
    echo "Target exists and is not a symlink: $dst" >&2
    exit 1
  fi
  ln -sfn "$src" "$dst"
  echo "$dst -> $src"
}

safe_link "$GVHMR_CHECKPOINTS_SRC" "${TOOLKIT_ROOT}/GVHMR/inputs/checkpoints"
safe_link "$GMR_BODY_MODELS_SRC" "${TOOLKIT_ROOT}/HoloMotion/thirdparties/GMR/assets/body_models"

echo "Asset links are ready."
