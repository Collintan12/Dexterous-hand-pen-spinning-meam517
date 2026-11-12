#!/usr/bin/env bash
# ./run.sh pen continuous [OUT] [GPU] [--seconds 30 --target-rps 1 ...]
set -euo pipefail
out=$1 gpu=${2:-0}
shift
if [[ $# -gt 0 ]]; then shift; fi
exec bash "$(dirname "$0")/run_zero_shot.sh" "$out" "$gpu" --seconds 30 --continuous "$@"
