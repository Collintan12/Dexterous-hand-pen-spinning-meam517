#!/usr/bin/env bash
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# Keep historical continuous-mode experiment commands working.
if [[ ${1:-} == pen ]]; then shift; fi
if [[ $# -lt 1 || ${1:-} == --help || ${1:-} == -h ]]; then
  echo 'Usage: ./run.sh mpc [OUTPUT_DIRECTORY] [GPU] [PLANNER_OPTIONS...]'
  echo 'Defaults: iCEM, continuous, 10 seconds, 4 keyframes, 128 candidates, 3 iterations.'
  echo 'Video: live Isaac Sim close/top cameras; add --no-record-video for numerical runs.'
  echo 'Example: ./run.sh mpc runs/icem-demo 0 --seconds 10 --seed 3'
  exit 0
fi
mode=$1
shift
case "$mode" in
  mpc|continuous) ;;
  *) echo 'Use mpc. See ./run.sh --help.' >&2; exit 2 ;;
esac
source "$root/env.sh" pen
if [[ ${1:-} == --help || ${1:-} == -h ]]; then
  exec "$ISAAC_PY" "$root/pen/mpc/mpc_pen.py" --help
fi
out="${1:-$root/runs/pen-mpc-$(date +%Y%m%d-%H%M%S-%N)}"
if [[ $# -gt 0 ]]; then shift; fi
exec bash "$root/pen/run_mpc.sh" "$out" "$@"
