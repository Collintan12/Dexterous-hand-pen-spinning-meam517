#!/usr/bin/env bash
# Usage: source ./env.sh
# Sets ISAAC_PY (the Python of your Isaac Lab installation) and SHARPA_ROOT (the Sharpa Wave model).
# Override either one before sourcing, e.g.  ISAAC_PY=/path/to/isaaclab/python source ./env.sh
_fp_root="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [[ -z "${ISAAC_PY:-}" ]]; then
  if [[ -x "$_fp_root/.venv/isaac/bin/python" ]]; then
    ISAAC_PY="$_fp_root/.venv/isaac/bin/python"
  else
    ISAAC_PY="$(command -v python)"
  fi
fi
export ISAAC_PY
export SHARPA_ROOT="${SHARPA_ROOT:-$_fp_root/third_party/sharpa-urdf-usd-xml}"
export OMNI_KIT_ACCEPT_EULA=YES
if [[ ! -f "$SHARPA_ROOT/wave_01/right_sharpa_wave/right_sharpa_wave.usda" ]]; then
  echo "Sharpa Wave model not found under $SHARPA_ROOT - run ./setup.sh first." >&2
fi
unset _fp_root
