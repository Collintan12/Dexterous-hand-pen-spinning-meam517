#!/usr/bin/env bash
# One-time setup after cloning: fetch the Sharpa Wave model and install the two extra Python packages.
# Isaac Sim 5.1 and Isaac Lab 2.3.2 must already be installed; point ISAAC_PY at that Python:
#   ISAAC_PY=/path/to/isaaclab/python ./setup.sh
set -euo pipefail
root="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
assets="$root/third_party/sharpa-urdf-usd-xml"
commit=0d447b6889e6d993758169dfc0aa75ee9f6ad8d7
if [[ ! -d "$assets/.git" ]]; then
  mkdir -p "$root/third_party"
  git clone https://github.com/sharpa-robotics/sharpa-urdf-usd-xml.git "$assets"
fi
git -C "$assets" checkout -q "$commit"
echo "Sharpa Wave model ready: $assets ($commit)"
source "$root/env.sh"
"$ISAAC_PY" -c "import isaaclab, isaaclab_rl" 2>/dev/null || {
  echo "Isaac Lab is not importable from ISAAC_PY=$ISAAC_PY. Install Isaac Sim 5.1 + Isaac Lab 2.3.2 and set ISAAC_PY." >&2
  exit 1
}
"$ISAAC_PY" -m pip install -q -r "$root/requirements.txt"
command -v ffmpeg >/dev/null || echo "Note: ffmpeg not found; it is only needed for --record-video."
echo "Setup complete. Next: source env.sh && cd pen && \$ISAAC_PY -m pytest -q mpc"
