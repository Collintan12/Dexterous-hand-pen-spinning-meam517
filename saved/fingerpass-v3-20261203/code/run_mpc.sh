#!/usr/bin/env bash
# Continuous iCEM MPC with live Isaac Sim camera recording.
#   ISAAC_PY=... PY=... pen/run_mpc.sh OUT [GPU] [PLANNER_OPTIONS...]
# ISAAC_PY: Isaac Lab python (GPU). ffmpeg encodes the camera RGB frames.
set -euo pipefail
out=$(realpath -m "$1") gpu=${2:-0}
shift
if [[ $# -gt 0 ]]; then shift; fi
# Explicit baseline defaults; trailing CLI options override individual settings.
options=(--continuous --seconds 10 --sampler icem --seed 3
  --knots 4 --population 128 --generations 3 --noise-beta 2.0
  --elite-reuse 0.3 --warm-start shift --continuous-objective uncapped
  --target-rps 1.0 --sign 1 --record-video "$@")
for index in "${!options[@]}"; do
  if [[ ( ${options[index]} == --thumb-return-prefix || ${options[index]} == --stroke-library ) && -n ${options[index+1]:-} ]]; then
    options[index+1]=$(realpath -m -- "${options[index+1]}")
  fi
done
cd "$(dirname "$0")"
for option in "$@"; do
  if [[ "$option" == --help || "$option" == -h ]]; then
    exec "$ISAAC_PY" mpc/mpc_pen.py --help
  fi
done
if [[ -d "$out" && -n "$(ls -A "$out")" ]]; then
  echo "Output directory must be empty: $out" >&2
  exit 2
fi
export CUDA_VISIBLE_DEVICES=$gpu OMNI_KIT_ACCEPT_EULA=YES OMP_NUM_THREADS=3
"$ISAAC_PY" -c 'import torch; torch.cuda.is_available() or exit("CUDA unavailable: run from a GPU-enabled session"); torch.ones(1, device="cuda").sum().item()'
mkdir -p "$out"
# The actor simulates the recorded run; the planner evaluates candidate finger targets in separate copies.
"$ISAAC_PY" mpc/mpc_pen.py --role actor --out "$out" "${options[@]}" > "$out/actor.log" 2>&1 &
actor=$!
"$ISAAC_PY" mpc/mpc_pen.py --role planner --out "$out" "${options[@]}" > "$out/planner.log" 2>&1 &
planner=$!
# Isaac can hang on shutdown and ignore SIGTERM: always follow up with SIGKILL so neither process is left spinning.
stop_all() { kill $actor $planner 2>/dev/null || true; sleep 2; kill -9 $actor $planner 2>/dev/null || true; }
trap stop_all EXIT
while [[ ! -s "$out/finished.json" ]]; do
  if [[ -s "$out/actor_failed.json" || -s "$out/planner_failed.json" ]]; then
    echo "Simulation or recording failed; see $out/*_failed.json and process logs" >&2
    tail -n 12 "$out/actor.log" "$out/planner.log" >&2
    exit 1
  fi
  if ! kill -0 "$actor" 2>/dev/null || ! kill -0 "$planner" 2>/dev/null; then
    echo "Simulation exited before completion; see $out/actor.log and $out/planner.log" >&2
    tail -n 12 "$out/actor.log" "$out/planner.log" >&2
    exit 1
  fi
  sleep 2
done
stop_all
cat "$out/report.json"; echo

# Video files are finalized by the actor before finished.json is written.
