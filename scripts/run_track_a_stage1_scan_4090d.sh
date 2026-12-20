#!/usr/bin/env bash
# Track A Stage 1 (Gate 1): Smart scan of cold-start SFT checkpoints (final -> step_00400 -> step_00200)
# Scans `adapter_final.pt` first; only scans earlier checkpoints if `final` is already >65% saturated.
set -euo pipefail

source /root/autodl-tmp/EdgeVLA-Bench/.venv/bin/activate
export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl
export HF_HUB_OFFLINE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

cd /root/autodl-tmp/EdgeVLA-RL
CKPT_BASE="/root/autodl-tmp/EdgeVLA-RL/checkpoints/pi05_base"
PROC_DIR="runs/track_a/coldstart_sft/processor"

for TAG in final step_00400 step_00200; do
  ADAPTER="runs/track_a/coldstart_sft/adapter_${TAG}.pt"
  OUT_JSON="runs/track_a/stage1_scan_${TAG}.json"
  if [ ! -f "${ADAPTER}" ]; then
    continue
  fi
  echo "=== Scanning cold-start checkpoint: ${ADAPTER} (3 tasks x 10 eps = 30 eps) ==="
  python -u scripts/stage1_scan_baseline.py \
    --model-repo "${CKPT_BASE}" \
    --adapter-ckpt "${ADAPTER}" \
    --processor-dir "${PROC_DIR}" \
    --suite libero_10 --task-ids 0 1 2 \
    --episodes-per-task 10 --denoising-steps 3 --compile \
    --out "${OUT_JSON}"

  MEAN_SR=$(python -c "import json; d=json.load(open('${OUT_JSON}')); print(round(sum(x['success_rate'] for x in d['per_task'])/max(1,len(d['per_task'])), 4))")
  echo ">>> ${TAG} mean SR across tasks 0,1,2 = ${MEAN_SR}"
  STOP_NOW=$(python -c "print('yes' if float('${MEAN_SR}') <= 0.65 else 'no')")
  if [ "${STOP_NOW}" = "yes" ]; then
    echo ">>> Mean SR <= 0.65 -> stopping early scan (no need to scan weaker checkpoints)."
    break
  fi
done

echo "=== STAGE1_SCAN_COMPLETE ==="
