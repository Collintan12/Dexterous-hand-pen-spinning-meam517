#!/usr/bin/env bash
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [[ $# -lt 2 ]]; then
  echo 'Usage: ./run.sh cube|pen policy|zero_shot|continuous [OUTPUT_DIRECTORY] [GPU] [PLANNER_OPTIONS...]' >&2
  exit 2
fi
task=$1 mode=$2
shift 2
case "$task:$mode" in
  cube:policy|cube:zero_shot|pen:policy|pen:zero_shot|pen:continuous) ;;
  *) echo 'Use cube|pen with policy|zero_shot, or pen continuous.' >&2; exit 2 ;;
esac
source "$root/env.sh" "$task"
out="${1:-$root/runs/$task-$mode-$(date +%Y%m%d-%H%M%S)}"
if [[ $# -gt 0 ]]; then shift; fi
exec bash "$root/$task/run_$mode.sh" "$out" "$@"
