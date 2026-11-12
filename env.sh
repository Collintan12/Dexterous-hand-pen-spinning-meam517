#!/usr/bin/env bash
# Usage: source ./env.sh cube|pen
_517_root="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
_517_task="${1:-cube}"
case "$_517_task" in
  cube|pen) ;;
  *) echo 'Usage: source ./env.sh cube|pen' >&2; return 2 2>/dev/null || exit 2 ;;
esac
source "$_517_root/.venv/$_517_task/bin/activate"
export PY="$_517_root/.venv/$_517_task/bin/python"
export ISAAC_PY="$_517_root/.venv/isaac/bin/python"
export SHARPA_ROOT="$_517_root/third_party/sharpa-urdf-usd-xml"
export XDG_CACHE_HOME="$_517_root/.cache"
export MUJOCO_GL=egl
export OMNI_KIT_ACCEPT_EULA=YES
unset _517_root _517_task
