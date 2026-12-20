#!/usr/bin/env bash
# Track A Stage 1b on AutoDL RTX 4090D:
#   1) 12-thread fast download of open-source `lerobot/pi05_base` via hf-mirror
#   2) Pure-PyArrow selective export of 3 demos/task (tasks 0, 1, 2) from `HuggingFaceVLA/libero`
#   3) High-throughput BF16 LoRA+Expert cold-start SFT (micro_batch=4, grad_accum=4, TF32, 600 steps)
set -euo pipefail

source /root/autodl-tmp/EdgeVLA-Bench/.venv/bin/activate
export HF_ENDPOINT=https://hf-mirror.com
export HF_HUB_DISABLE_XET=1
export HF_HUB_ENABLE_HF_TRANSFER=0
export HF_HOME=/root/autodl-tmp/EdgeVLA-Bench/.cache/huggingface
export HUGGINGFACE_HUB_CACHE=/root/autodl-tmp/EdgeVLA-Bench/.cache/huggingface/hub
export HF_LEROBOT_HOME=/root/autodl-tmp/EdgeVLA-RL/.cache/lerobot
export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

REPO_ROOT=/root/autodl-tmp/EdgeVLA-RL
CKPT_DIR="${REPO_ROOT}/checkpoints/pi05_base"
mkdir -p "${CKPT_DIR}" "${REPO_ROOT}/runs/track_a"

echo "=== [1/2] Fast 12-thread download of lerobot/pi05_base ==="
if [ ! -f "${CKPT_DIR}/config.json" ]; then
  curl -sL "https://hf-mirror.com/lerobot/pi05_base/resolve/main/config.json" -o "${CKPT_DIR}/config.json"
fi
if [ ! -f "${CKPT_DIR}/model.safetensors" ]; then
  python -u - "${CKPT_DIR}/model.safetensors" <<'PY'
from pathlib import Path
import sys
sys.path.insert(0, "/root/autodl-tmp/EdgeVLA-Bench/scripts")
from download_hf_fast import download_chunked

dest = Path(sys.argv[1])
download_chunked(
    "https://hf-mirror.com/lerobot/pi05_base/resolve/main/model.safetensors",
    dest,
    chunk_mb=32,
    workers=12,
    max_retries=25,
)
PY
fi
ls -lh "${CKPT_DIR}"

echo "=== [2/2] Export 9 open-source LIBERO demos + run Stage 1b Cold-Start SFT ==="
cd "${REPO_ROOT}"
python -u scripts/stage1b_coldstart_sft.py \
  --hf-dataset HuggingFaceVLA/libero \
  --suite libero_10 --task-ids 0 1 2 --demos-per-task 3 \
  --model-repo "${CKPT_DIR}" \
  --demo-dir runs/track_a/open_source_demos \
  --out-dir runs/track_a/coldstart_sft \
  --micro-batch-size 4 --grad-accum-steps 4 --num-workers 4 \
  --max-steps 600 --save-every 200

echo "=== STAGE1B_COMPLETE ==="
