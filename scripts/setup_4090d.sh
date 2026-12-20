#!/usr/bin/env bash
# One-command AutoDL Linux RTX 4090D setup for EdgeVLA-RL.
# Reuses the exact PyTorch / LeRobot / MuJoCo stack validated in EdgeVLA-Bench
# and keeps all caches/datasets off the system disk.
set -euo pipefail

if [ -f /etc/network_turbo ]; then
  # shellcheck disable=SC1091
  source /etc/network_turbo || true
fi

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

echo "=== [1/4] GPU & Disk Check ==="
python3 --version
python3 -c "import torch; print('PyTorch:', torch.__version__, '| CUDA:', torch.version.cuda, '| GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NONE')"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader || true
df -h / "$REPO_ROOT" || true

echo "=== [2/4] Cache Isolation & EGL Environment ==="
export CACHE_DIR="$REPO_ROOT/.cache"
mkdir -p "$CACHE_DIR"/{tmp,huggingface/hub,torch,nv_compute,numba,pip,libero}
export TMPDIR="$CACHE_DIR/tmp"
export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

# Auto-reuse sibling EdgeVLA-Bench HuggingFace cache if present on the same AutoDL server
if [ -d "$REPO_ROOT/../EdgeVLA-Bench/.cache/huggingface" ] && [ -z "${HF_HOME:-}" ]; then
  export HF_HOME="$REPO_ROOT/../EdgeVLA-Bench/.cache/huggingface"
  export HUGGINGFACE_HUB_CACHE="$HF_HOME/hub"
  echo "Reusing EdgeVLA-Bench HF cache: $HF_HOME"
else
  export HF_HOME="$CACHE_DIR/huggingface"
  export HUGGINGFACE_HUB_CACHE="$CACHE_DIR/huggingface/hub"
fi

echo "=== [3/4] Install EdgeVLA-RL (preserving pre-installed PyTorch / LeRobot) ==="
python3 - <<'PY' > /tmp/torch_pin_rl.txt
import importlib.metadata as md
for pkg in ("torch", "torchvision", "torchaudio", "triton", "lerobot"):
    try:
        print(f"{pkg}=={md.version(pkg)}")
    except md.PackageNotFoundError:
        pass
PY
cat /tmp/torch_pin_rl.txt

# Install only missing lightweight dependencies without touching pinned CUDA PyTorch / LeRobot
pip install -q -c /tmp/torch_pin_rl.txt "pyarrow>=15.0" "scipy>=1.11" "pytest>=8.0" "pyyaml>=6.0" "pillow>=10.0" "tqdm>=4.66"
pip install -q --no-deps -e .

# Verify OpenPi transformers patch required by Pi0.5
python3 - <<'PY'
from transformers.models.siglip.check import check_whether_transformers_replace_is_installed_correctly
assert check_whether_transformers_replace_is_installed_correctly(), \
    "Run EdgeVLA-Bench/scripts/setup_cloud_linux.sh first to install lerobot==0.4.4 & fix/lerobot_openpi!"
print("LeRobot Pi0.5 OpenPi transformers patch: OK")
PY

echo "=== [4/4] Run Unit Tests ==="
pytest -v tests
echo "=== EdgeVLA-RL 4090D Setup Complete! ==="
