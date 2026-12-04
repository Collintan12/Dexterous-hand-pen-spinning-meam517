#!/usr/bin/env bash
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [[ ${1:-} == pen ]]; then shift; fi
case "${1:-}" in
  -h|--help)
    cat <<'HELP'
Usage: ./run.sh [middle-yield|mpc|continuous] [OUTPUT_DIRECTORY] [GPU] [PLANNER_OPTIONS...]
./run.sh                      Run the verified 18.5-second middle-finger handoff and record both views.
./run.sh middle-yield         Same motion; trailing planner options override the preset.
./run.sh mpc                  Same motion; accepts output directory, GPU, duration and video options.
./run.sh mpc OUT 0 OPTIONS    Historical custom-planner invocation, starting from the iCEM baseline.
./run.sh continuous           Original continuous iCEM baseline.
Use ./run.sh middle-yield --help to list planner options.
HELP
    exit 0 ;;
  middle-yield|mpc|continuous) mode=$1; shift ;;
  '') mode=middle-yield ;;
  *) echo 'Unknown mode. See ./run.sh --help.' >&2; exit 2 ;;
esac
source "$root/env.sh" pen
if [[ ${1:-} == --help || ${1:-} == -h ]]; then
  exec "$ISAAC_PY" "$root/pen/mpc/mpc_pen.py" --help
fi
out="$root/runs/pen-mpc-$(date +%Y%m%d-%H%M%S-%N)"
if [[ $# -gt 0 && $1 != -* ]]; then out=$1; shift; fi
gpu=0
if [[ $# -gt 0 && $1 != -* ]]; then gpu=$1; shift; fi

# Keep explicit historical MPC experiments on their original baseline. Merely
# shortening a recording or disabling its cameras must keep the selected motion.
if [[ $mode == mpc ]]; then
  mode=middle-yield
  for arg in "$@"; do
    case "$arg" in
      --seconds|--seconds=*|--record-video|--no-record-video) ;;
      --*) mode=continuous; break ;;
    esac
  done
fi
preset=()
if [[ $mode == middle-yield ]]; then
  assets="$root/pen/mpc/presets/middle_yield"
  preset=(--seconds 18.5 --seed 3 --fast-runtime --generations 2 --knots 3
    --exec-reverse-weight 80 --exec-progress-weight 20
    --path-tilt-weight 40 --path-tilt-reference-deg 30 --path-drift-weight 200
    --feasibility-first --contact-rotation --handover-weight 20 --handover-release-proposals
    --thumb-index-at-stall --thumb-index-allow-support --thumb-index-stroke-deg 52
    --middle-yield --middle-yield-roll --middle-yield-recenter --drive-receiver
    --stroke-library "$assets/strokes.npz" --thumb-return-prefix "$assets/prefix.npz" 135)
fi
exec bash "$root/pen/run_mpc.sh" "$out" "$gpu" "${preset[@]}" "$@"
