#!/bin/bash
# Create .venv with kit-less Isaac Lab 3 (Newton and MuJoCo-Warp physics, no Isaac Sim, no Docker) and install SOLE into
# it. Needs an NVIDIA GPU with a CUDA 13 driver and uv (installed here if missing).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
ISAACLAB_COMMIT=46d6cc3d7b115906fad12efd372fbf69f4e3d3ed
UV="${UV:-$(command -v uv || echo "$HOME/.local/bin/uv")}"
if [ ! -x "$UV" ]; then
  curl -LsSf https://astral.sh/uv/install.sh | sh
  UV="$HOME/.local/bin/uv"
fi
cd "$ROOT"
if [ ! -d IsaacLab/.git ]; then
  git init -q IsaacLab
  git -C IsaacLab remote add origin https://github.com/isaac-sim/IsaacLab.git
  git -C IsaacLab fetch -q --depth 1 origin "$ISAACLAB_COMMIT"
  git -C IsaacLab checkout -q FETCH_HEAD
fi
test "$(git -C IsaacLab rev-parse HEAD)" = "$ISAACLAB_COMMIT"
export UV_PROJECT_ENVIRONMENT="$ROOT/.venv"
"$UV" python install 3.12
[ -x "$ROOT/.venv/bin/python" ] || "$UV" venv --seed --python 3.12 "$ROOT/.venv"
(cd IsaacLab && "$UV" sync --frozen --inexact --extra importers --extra viser)
# MuJoCo-Warp 3.15.0 with a floor on the Cholesky pivots (non-finite solves on rare contact configurations),
# as used for every released model (third_party/mujoco_warp/README.md)
"$UV" pip install --python .venv/bin/python --no-deps third_party/mujoco_warp/mujoco_warp-3.15.0+pivotfloor.hfprism-py3-none-any.whl
"$UV" pip install --python .venv/bin/python -e ".[dev]"
.venv/bin/python - <<'PY'
import importlib, torch
for m in ["isaaclab", "isaaclab_newton", "newton", "mujoco_warp", "warp", "mujoco", "viser", "sole"]:
    mod = importlib.import_module(m)
    print(f"{m:16s} {getattr(mod, '__version__', '')}")
print("torch", torch.__version__, "cuda", torch.cuda.is_available())
PY
echo "environment ready: $ROOT/.venv"
