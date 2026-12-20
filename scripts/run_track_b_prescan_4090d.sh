#!/usr/bin/env bash
# Parallel 4090D GPU utilization task while pi05_base downloads over network:
# Scans already-cached pi05_libero (7 GB) and smolvla_libero (865 MB) under Track B OOD/K=1 stress.
set -euo pipefail

source /root/autodl-tmp/EdgeVLA-Bench/.venv/bin/activate
export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

cd /root/autodl-tmp/EdgeVLA-RL
mkdir -p runs/track_b

echo "=== [Track B Pre-Scan 1] pi05_libero geometric+visual OOD (10 tasks x 5 eps = 50 eps) ==="
python -u scripts/stage1_scan_baseline.py \
  --model-repo /root/autodl-tmp/EdgeVLA-Bench/checkpoints/pi05_libero \
  --policy-type pi05 \
  --suite libero_10 --episodes-per-task 5 \
  --denoising-steps 3 --compile \
  --init-noise 0.03 --perturbation heavy \
  --out runs/track_b/pi05_ood_prescan.json

echo "=== [Track B Pre-Scan 2] smolvla_libero K=1 cliff + heavy OOD (5 tasks x 6 eps = 30 eps) ==="
python -u scripts/stage1_scan_baseline.py \
  --model-repo /root/autodl-tmp/EdgeVLA-Bench/checkpoints/smolvla_libero \
  --policy-type smolvla \
  --suite libero_10 --task-ids 0 1 2 3 4 --episodes-per-task 6 \
  --denoising-steps 1 --perturbation heavy \
  --out runs/track_b/smolvla_k1_heavy_prescan.json

echo "=== TRACK_B_PRESCAN_COMPLETE ==="
