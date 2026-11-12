#!/usr/bin/env bash
# Fixed baseline entry point; no simulation runs when --dry-run is supplied.
set -euo pipefail
test_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
project_root="$(cd -- "$test_dir/.." && pwd)"
seconds=10
seed=3
gpu=0
dry_run=false
while [[ $# -gt 0 ]]; do
  case "$1" in
    --seconds|--seed|--gpu)
      if [[ $# -lt 2 ]]; then echo "Missing value for $1" >&2; exit 2; fi
      case "$1" in
        --seconds) seconds=$2 ;;
        --seed) seed=$2 ;;
        --gpu) gpu=$2 ;;
      esac
      shift 2 ;;
    --dry-run) dry_run=true; shift ;;
    --help|-h)
      echo 'Usage: bash 测试1/run_baseline.sh [--seconds 10|30|60] [--seed 3] [--gpu 0] [--dry-run]'
      exit 0 ;;
    *) echo "Unknown option: $1" >&2; exit 2 ;;
  esac
done
case "$seconds" in 10|30|60) ;; *) echo 'seconds must be 10, 30, or 60' >&2; exit 2 ;; esac
if [[ ! "$seed" =~ ^[0-9]+$ || ! "$gpu" =~ ^[0-9]+$ ]]; then
  echo 'seed and gpu must be nonnegative integers' >&2
  exit 2
fi
out="$test_dir/results/icem-seed${seed}-${seconds}s-$(date +%Y%m%d-%H%M%S-%N)"
cmd=(bash "$project_root/run.sh" pen continuous "$out" "$gpu"
  --sampler icem --seed "$seed" --seconds "$seconds"
  --knots 4 --population 128 --generations 3
  --noise-beta 2.0 --elite-reuse 0.3 --warm-start shift
  --continuous-objective uncapped --target-rps 1.0 --sign 1
  --actor-mass-scale 1.0 --actor-friction-scale 1.0
  --model-mass-scale 1.0 --model-friction-scale 1.0)
printf 'Command: '
printf '%q ' "${cmd[@]}"
printf '\n'
if "$dry_run"; then exit 0; fi
mkdir -p "$test_dir/results"
cd -- "$project_root"
log="${out}.console.log"
printf '%q ' "${cmd[@]}" > "$log"
printf '\n' >> "$log"
set +e
"${cmd[@]}" 2>&1 | tee -a "$log"
pipeline_status=("${PIPESTATUS[@]}")
set -e
status=${pipeline_status[0]}
if [[ ${pipeline_status[1]} -ne 0 && $status -eq 0 ]]; then status=${pipeline_status[1]}; fi
printf 'Process exit: %s\nRun directory: %s\nConsole log: %s\n' "$status" "$out" "$log"
if [[ -f "$out/report.json" ]]; then
  echo 'A simulation report exists. Read passed and individual checks; process exit 0 alone is not task success.'
else
  echo 'No simulation report was produced. Inspect the logs before classifying the failure.'
fi
exit "$status"
