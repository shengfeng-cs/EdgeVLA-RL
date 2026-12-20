#!/usr/bin/env bash
# Track A (Path 1) on AutoDL RTX 4090D:
#   1) Reuse cached 13.8 GB open-source `lerobot/pi05_base`
#   2) Export 5 open-source demos/task (15 demos) for `libero_spatial` tasks 0, 1, 2 from `HuggingFaceVLA/libero`
#   3) High-throughput BF16 LoRA+Expert cold-start SFT (micro_batch=8, grad_accum=2, lr=6e-5, 1200 steps)
#   4) Automatically run Gate 1 scan (step 1200 -> 800 -> 400) right after SFT finishes (zero GPU idle gap!)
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
cd "${REPO_ROOT}"

echo "=== [1/2] Export 15 open-source libero_spatial demos + run Stage 1b SFT (1200 steps, bs=8x2, lr=6e-5) ==="
EXTRA_FLAGS=""
if [ -f "runs/track_a/open_source_demos_spatial/libero_norm_stats.pt" ]; then
  EXTRA_FLAGS="--skip-export"
fi
python -u scripts/stage1b_coldstart_sft.py \
  --hf-dataset HuggingFaceVLA/libero \
  --suite libero_spatial --task-ids 0 1 2 --demos-per-task 5 \
  --model-repo "${CKPT_DIR}" \
  --demo-dir runs/track_a/open_source_demos_spatial \
  --out-dir runs/track_a/coldstart_sft_spatial \
  --micro-batch-size 8 --grad-accum-steps 2 --num-workers 4 \
  --lr 6e-5 --max-steps 1200 --save-every 400 ${EXTRA_FLAGS}

echo "=== STAGE1B_SPATIAL_COMPLETE ==="

echo "=== [2/2] Auto-chained Gate 1 Baseline Scan (final -> step_00800 -> step_00400) ==="
export HF_HUB_OFFLINE=1
PROC_DIR="runs/track_a/coldstart_sft_spatial/processor"
for TAG in final step_00800 step_00400; do
  ADAPTER="runs/track_a/coldstart_sft_spatial/adapter_${TAG}.pt"
  OUT_JSON="runs/track_a/stage1_scan_spatial_${TAG}.json"
  if [ ! -f "${ADAPTER}" ]; then
    continue
  fi
  echo ">>> Scanning ${ADAPTER} on libero_spatial tasks 0,1,2 (30 eps)..."
  python -u scripts/stage1_scan_baseline.py \
    --model-repo "${CKPT_DIR}" \
    --adapter-ckpt "${ADAPTER}" \
    --processor-dir "${PROC_DIR}" \
    --suite libero_spatial --task-ids 0 1 2 \
    --episodes-per-task 10 --denoising-steps 3 --compile \
    --out "${OUT_JSON}"

  MEAN_SR=$(python -c "import json; d=json.load(open('${OUT_JSON}')); print(round(sum(x['success_rate'] for x in d['per_task'])/max(1,len(d['per_task'])), 4))")
  echo ">>> ${TAG} mean SR = ${MEAN_SR}"
  STOP_NOW=$(python -c "print('yes' if float('${MEAN_SR}') <= 0.65 else 'no')")
  if [ "${STOP_NOW}" = "yes" ]; then
    break
  fi
done

echo "=== STAGE1_SPATIAL_SCAN_COMPLETE ==="
