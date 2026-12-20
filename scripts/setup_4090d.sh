#!/usr/bin/env bash
# Self-contained AutoDL Linux RTX 4090D setup for EdgeVLA-RL.
# Works on BOTH a fresh AutoDL GPU instance and a server that already has EdgeVLA-Bench installed:
#   - Preserves the server's pre-installed CUDA PyTorch / Triton stack
#   - Installs system EGL libs + MuJoCo/LIBERO + LeRobot 0.4.4 + OpenPi transformers patch
#   - Isolates all caches/checkpoints off the root disk (and reuses sibling EdgeVLA-Bench HF cache if present)
set -euo pipefail

if [ -f /etc/network_turbo ]; then
  # shellcheck disable=SC1091
  source /etc/network_turbo || true
fi

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

# Auto-activate sibling EdgeVLA-Bench .venv when present and no virtualenv is currently active
if [ -z "${VIRTUAL_ENV:-}" ] && [ -f "$REPO_ROOT/../EdgeVLA-Bench/.venv/bin/activate" ]; then
  echo "Auto-activating sibling EdgeVLA-Bench virtualenv: $REPO_ROOT/../EdgeVLA-Bench/.venv"
  # shellcheck disable=SC1091
  source "$REPO_ROOT/../EdgeVLA-Bench/.venv/bin/activate"
fi

echo "=== [1/5] Environment, GPU & Disk Check ==="
which python3
python3 --version
python3 -c "import torch; print('PyTorch:', torch.__version__, '| CUDA:', torch.version.cuda, '| GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'NONE')"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader || true
df -h / "$REPO_ROOT" || true

echo "=== [2/5] System EGL / OpenGL Headless Rendering Libraries ==="
if command -v apt-get >/dev/null 2>&1; then
  export DEBIAN_FRONTEND=noninteractive
  apt-get update -qq
  apt-get install -y -qq libegl1 libgl1 libgles2 libglew2.2 libosmesa6 libglfw3 patchelf git-lfs >/dev/null 2>&1 || true
fi

echo "=== [3/5] Cache Isolation & EGL Environment ==="
export CACHE_DIR="$REPO_ROOT/.cache"
mkdir -p "$CACHE_DIR"/{tmp,huggingface/hub,torch,nv_compute,numba,pip,libero}
export TMPDIR="$CACHE_DIR/tmp"
export PIP_CACHE_DIR="$CACHE_DIR/pip"
export TORCH_HOME="$CACHE_DIR/torch"
export CUDA_CACHE_PATH="$CACHE_DIR/nv_compute"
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

echo "=== [4/5] Install LeRobot, MuJoCo/LIBERO, OpenPi Patch & EdgeVLA-RL ==="
# Freeze server's pre-installed CUDA torch stack so pip never overwrites or downgrades it
python3 - <<'PY' > /tmp/torch_pin_rl.txt
import importlib.metadata as md
for pkg in ("torch", "torchvision", "torchaudio", "triton"):
    try:
        print(f"{pkg}=={md.version(pkg)}")
    except md.PackageNotFoundError:
        pass
PY
cat /tmp/torch_pin_rl.txt

pip install -q -c /tmp/torch_pin_rl.txt \
  "mujoco>=3.2" "robosuite==1.4.0" "bddl==1.0.1" "hf-libero==0.1.6" \
  "dm-control>=1.0.23" "gym-aloha>=0.1.5" "imageio[ffmpeg]" \
  "lerobot==0.4.4" "sentencepiece>=0.2.0" "bitsandbytes>=0.45" "torchao" \
  "pyarrow>=15.0" "scipy>=1.11" "pytest>=8.0" "pyyaml>=6.0" "pillow>=10.0" "tqdm>=4.66"

# Install LeRobot's official OpenPi transformers branch (required for Pi0.5 AdaRMSNorm & SigLIP check)
python3 - <<'PY' || pip install -q --no-deps --force-reinstall "git+https://github.com/huggingface/transformers.git@fix/lerobot_openpi"
from transformers.models.siglip.check import check_whether_transformers_replace_is_installed_correctly
assert check_whether_transformers_replace_is_installed_correctly()
print("OpenPi transformers patch already active!")
PY

python3 - <<'PY'
from transformers.models.siglip.check import check_whether_transformers_replace_is_installed_correctly
assert check_whether_transformers_replace_is_installed_correctly(), "OpenPi transformers patch installation failed!"
print("Verified OpenPi transformers patch: OK")
PY

pip install -q --no-deps --no-build-isolation -e .

echo "=== [5/5] Run Unit Tests ==="
pytest -v tests
echo "=== EdgeVLA-RL 4090D Setup Complete! ==="
