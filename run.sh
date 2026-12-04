#!/usr/bin/env bash
# Run the iCEM planner once:  ./run.sh [continuous] [OUTPUT_DIRECTORY] [GPU] [PLANNER_OPTIONS...]
# The output directory must be empty (default: runs/pen-mpc-<time>). ./run.sh --help lists planner options.
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$root/env.sh"
if [[ ${1:-} == continuous || ${1:-} == mpc ]]; then shift; fi
if [[ ${1:-} == --help || ${1:-} == -h ]]; then
  exec "$ISAAC_PY" "$root/pen/mpc/mpc_pen.py" --help
fi
out="$root/runs/pen-mpc-$(date +%Y%m%d-%H%M%S-%N)"
if [[ $# -gt 0 && $1 != -* ]]; then out=$1; shift; fi
gpu=0
if [[ $# -gt 0 && $1 != -* ]]; then gpu=$1; shift; fi
exec bash "$root/pen/run_mpc.sh" "$out" "$gpu" "$@"
