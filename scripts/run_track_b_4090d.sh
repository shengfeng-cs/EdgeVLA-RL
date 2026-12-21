#!/usr/bin/env bash
# Track B (B1 + B2) Edge-Degraded VLA Recovery Pipeline on AutoDL RTX 4090D:
# Directly closes EdgeVLA-Bench bottlenecks with frozen-backbone RLPD VLM-Feature DSRL v2,
# enforcing strict ODE-step matching (same K in train & eval) and mandatory x_1=0 control baselines:
#
#   B2-a: SmolVLA-450M single-step denoising cliff (K=1, libero_10 tasks 0..4, 30 eps/group)
#   B2-b: SmolVLA-450M heavy visual OOD cliff     (K=3, heavy pert, libero_10 tasks 0..4, 30 eps/group)
#   B1  : Pi0.5-3.5B heavy visual + geometric OOD (K=3, heavy + init_noise=0.03, libero_10 tasks 0,4,6,9, 32 eps/group)
#         + zero-shot transfer test under AGX Orin 160ms edge latency + async_rtc scheduler!
set -euo pipefail

source /root/autodl-tmp/EdgeVLA-Bench/.venv/bin/activate
export HF_HUB_OFFLINE=1
export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl
export MUJOCO_EGL_DEVICE_ID=0
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

REPO_ROOT=/root/autodl-tmp/EdgeVLA-RL
cd "${REPO_ROOT}"

SMOLVLA_CKPT="/root/autodl-tmp/EdgeVLA-Bench/checkpoints/smolvla_libero"
PI05_CKPT="/root/autodl-tmp/EdgeVLA-Bench/checkpoints/pi05_libero"

TB_ROOT="runs/track_b"
B2A_DSRL="${TB_ROOT}/b2a_smolvla_k1_dsrl"
B2A_EVAL="${TB_ROOT}/b2a_smolvla_k1_eval"
B2B_DSRL="${TB_ROOT}/b2b_smolvla_heavy_dsrl"
B2B_EVAL="${TB_ROOT}/b2b_smolvla_heavy_eval"
B1_DSRL="${TB_ROOT}/b1_pi05_ood_k3_dsrl"
B1_EVAL="${TB_ROOT}/b1_pi05_ood_k3_eval"
B1_LAT_EVAL="${TB_ROOT}/b1_pi05_ood_k3_orin160_eval"

echo "=================================================================="
echo "[$(date '+%F %T')] Track B (B2-a + B2-b + B1) Recovery Pipeline Started"
nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader
df -h /root/autodl-tmp
echo "=================================================================="

# =====================================================================
# B2-a: SmolVLA-450M Single-Step Denoising Cliff (K=1, libero_10 t0..4)
# =====================================================================
echo "=== [B2-a 1/2] Train Feature-DSRL v2 on SmolVLA-450M K=1 (200 eps, tasks 0..4) ==="
rm -rf "${B2A_DSRL}" "${B2A_EVAL}"
python -u scripts/stage4b_train_dsrl.py \
  --model-repo "${SMOLVLA_CKPT}" --policy-type smolvla \
  --suite libero_10 --task-ids 0 1 2 3 4 \
  --denoising-steps 1 --compile \
  --episodes 200 --warmup-episodes 15 --gamma 0.98 \
  --steer-horizon 5 --noise-clip 1.0 --prior-l2-weight 0.05 --max-alpha 0.02 \
  --out-dir "${B2A_DSRL}"

echo "=== [B2-a 2/2] Matched 30-eps/group Eval (randn vs x_1=0 vs DSRL, K=1) ==="
python -u scripts/stage5_eval_compare.py \
  --group-name b2a_smolvla_k1_randn \
  --model-repo "${SMOLVLA_CKPT}" --policy-type smolvla \
  --suite libero_10 --task-ids 0 1 2 3 4 \
  --episodes-per-task 6 --seed-start 2000 --denoising-steps 1 --compile --save-gifs \
  --out-dir "${B2A_EVAL}"

python -u scripts/stage5_eval_compare.py \
  --group-name b2a_smolvla_k1_zero \
  --model-repo "${SMOLVLA_CKPT}" --policy-type smolvla \
  --suite libero_10 --task-ids 0 1 2 3 4 \
  --episodes-per-task 6 --seed-start 2000 --denoising-steps 1 --zero-noise --compile --save-gifs \
  --out-dir "${B2A_EVAL}"

python -u scripts/stage5_eval_compare.py \
  --group-name b2a_smolvla_k1_dsrl \
  --model-repo "${SMOLVLA_CKPT}" --policy-type smolvla \
  --dsrl-ckpt "${B2A_DSRL}/dsrl_final.pt" \
  --suite libero_10 --task-ids 0 1 2 3 4 \
  --episodes-per-task 6 --seed-start 2000 --denoising-steps 1 --compile --save-gifs \
  --out-dir "${B2A_EVAL}"

edgevla-rl compare \
  --baseline b2a_smolvla_k1_randn \
  --out "${TB_ROOT}/b2a_report_vs_randn.json" \
  "${B2A_EVAL}"/*.json | tee "${B2A_EVAL}/SUMMARY_VS_RANDN.md"

edgevla-rl compare \
  --baseline b2a_smolvla_k1_zero \
  --out "${TB_ROOT}/b2a_report_vs_zero.json" \
  "${B2A_EVAL}"/*.json | tee "${B2A_EVAL}/SUMMARY_VS_ZERO.md"

# =====================================================================
# B2-b: SmolVLA-450M Heavy Visual Perturbation Cliff (K=3, libero_10 t0..4)
# =====================================================================
echo "=== [B2-b 1/2] Train Feature-DSRL v2 on SmolVLA-450M Heavy OOD K=3 (200 eps, tasks 0..4) ==="
rm -rf "${B2B_DSRL}" "${B2B_EVAL}"
python -u scripts/stage4b_train_dsrl.py \
  --model-repo "${SMOLVLA_CKPT}" --policy-type smolvla \
  --suite libero_10 --task-ids 0 1 2 3 4 \
  --perturbation heavy --denoising-steps 3 --compile \
  --episodes 200 --warmup-episodes 15 --gamma 0.98 \
  --steer-horizon 5 --noise-clip 1.0 --prior-l2-weight 0.05 --max-alpha 0.02 \
  --out-dir "${B2B_DSRL}"

echo "=== [B2-b 2/2] Matched 30-eps/group Eval (randn vs x_1=0 vs DSRL, Heavy K=3) ==="
python -u scripts/stage5_eval_compare.py \
  --group-name b2b_smolvla_heavy_randn \
  --model-repo "${SMOLVLA_CKPT}" --policy-type smolvla \
  --suite libero_10 --task-ids 0 1 2 3 4 \
  --perturbation heavy --episodes-per-task 6 --seed-start 2000 --denoising-steps 3 --compile --save-gifs \
  --out-dir "${B2B_EVAL}"

python -u scripts/stage5_eval_compare.py \
  --group-name b2b_smolvla_heavy_zero \
  --model-repo "${SMOLVLA_CKPT}" --policy-type smolvla \
  --suite libero_10 --task-ids 0 1 2 3 4 \
  --perturbation heavy --episodes-per-task 6 --seed-start 2000 --denoising-steps 3 --zero-noise --compile --save-gifs \
  --out-dir "${B2B_EVAL}"

python -u scripts/stage5_eval_compare.py \
  --group-name b2b_smolvla_heavy_dsrl \
  --model-repo "${SMOLVLA_CKPT}" --policy-type smolvla \
  --dsrl-ckpt "${B2B_DSRL}/dsrl_final.pt" \
  --suite libero_10 --task-ids 0 1 2 3 4 \
  --perturbation heavy --episodes-per-task 6 --seed-start 2000 --denoising-steps 3 --compile --save-gifs \
  --out-dir "${B2B_EVAL}"

edgevla-rl compare \
  --baseline b2b_smolvla_heavy_randn \
  --out "${TB_ROOT}/b2b_report_vs_randn.json" \
  "${B2B_EVAL}"/*.json | tee "${B2B_EVAL}/SUMMARY_VS_RANDN.md"

edgevla-rl compare \
  --baseline b2b_smolvla_heavy_zero \
  --out "${TB_ROOT}/b2b_report_vs_zero.json" \
  "${B2B_EVAL}"/*.json | tee "${B2B_EVAL}/SUMMARY_VS_ZERO.md"

# =====================================================================
# B1: Pi0.5-3.5B Heavy Visual + Geometric OOD (K=3, libero_10 t0,4,6,9)
#     + Zero-Shot Transfer under AGX Orin 160ms Edge Latency + async_rtc
# =====================================================================
echo "=== [B1 1/3] Train Feature-DSRL v2 on Pi0.5-3.5B Heavy+Geom OOD K=3 (160 eps, tasks 0,4,6,9) ==="
rm -rf "${B1_DSRL}" "${B1_EVAL}" "${B1_LAT_EVAL}"
python -u scripts/stage4b_train_dsrl.py \
  --model-repo "${PI05_CKPT}" --policy-type pi05 \
  --suite libero_10 --task-ids 0 4 6 9 \
  --perturbation heavy --init-noise 0.03 --denoising-steps 3 --compile \
  --episodes 160 --warmup-episodes 16 --gamma 0.98 \
  --steer-horizon 5 --noise-clip 1.0 --prior-l2-weight 0.05 --max-alpha 0.02 \
  --out-dir "${B1_DSRL}"

echo "=== [B1 2/3] Matched 32-eps/group Eval (randn vs x_1=0 vs DSRL, Heavy+Geom OOD K=3) ==="
python -u scripts/stage5_eval_compare.py \
  --group-name b1_pi05_ood_randn \
  --model-repo "${PI05_CKPT}" --policy-type pi05 \
  --suite libero_10 --task-ids 0 4 6 9 \
  --perturbation heavy --init-noise 0.03 \
  --episodes-per-task 8 --seed-start 2000 --denoising-steps 3 --compile --save-gifs \
  --out-dir "${B1_EVAL}"

python -u scripts/stage5_eval_compare.py \
  --group-name b1_pi05_ood_zero \
  --model-repo "${PI05_CKPT}" --policy-type pi05 \
  --suite libero_10 --task-ids 0 4 6 9 \
  --perturbation heavy --init-noise 0.03 \
  --episodes-per-task 8 --seed-start 2000 --denoising-steps 3 --zero-noise --compile --save-gifs \
  --out-dir "${B1_EVAL}"

python -u scripts/stage5_eval_compare.py \
  --group-name b1_pi05_ood_dsrl \
  --model-repo "${PI05_CKPT}" --policy-type pi05 \
  --dsrl-ckpt "${B1_DSRL}/dsrl_final.pt" \
  --suite libero_10 --task-ids 0 4 6 9 \
  --perturbation heavy --init-noise 0.03 \
  --episodes-per-task 8 --seed-start 2000 --denoising-steps 3 --compile --save-gifs \
  --out-dir "${B1_EVAL}"

edgevla-rl compare \
  --baseline b1_pi05_ood_randn \
  --out "${TB_ROOT}/b1_report_vs_randn.json" \
  "${B1_EVAL}"/*.json | tee "${B1_EVAL}/SUMMARY_VS_RANDN.md"

edgevla-rl compare \
  --baseline b1_pi05_ood_zero \
  --out "${TB_ROOT}/b1_report_vs_zero.json" \
  "${B1_EVAL}"/*.json | tee "${B1_EVAL}/SUMMARY_VS_ZERO.md"

echo "=== [B1 3/3] Bonus Zero-Shot Transfer: AGX Orin 160ms Edge Latency + async_rtc (32 eps/group) ==="
python -u scripts/stage5_eval_compare.py \
  --group-name b1_orin160_randn \
  --model-repo "${PI05_CKPT}" --policy-type pi05 \
  --suite libero_10 --task-ids 0 4 6 9 \
  --perturbation heavy --init-noise 0.03 --latency-ms 160 --scheduler-mode async_rtc \
  --episodes-per-task 8 --seed-start 2000 --denoising-steps 3 --compile --save-gifs \
  --out-dir "${B1_LAT_EVAL}"

python -u scripts/stage5_eval_compare.py \
  --group-name b1_orin160_zero \
  --model-repo "${PI05_CKPT}" --policy-type pi05 \
  --suite libero_10 --task-ids 0 4 6 9 \
  --perturbation heavy --init-noise 0.03 --latency-ms 160 --scheduler-mode async_rtc \
  --episodes-per-task 8 --seed-start 2000 --denoising-steps 3 --zero-noise --compile --save-gifs \
  --out-dir "${B1_LAT_EVAL}"

python -u scripts/stage5_eval_compare.py \
  --group-name b1_orin160_dsrl \
  --model-repo "${PI05_CKPT}" --policy-type pi05 \
  --dsrl-ckpt "${B1_DSRL}/dsrl_final.pt" \
  --suite libero_10 --task-ids 0 4 6 9 \
  --perturbation heavy --init-noise 0.03 --latency-ms 160 --scheduler-mode async_rtc \
  --episodes-per-task 8 --seed-start 2000 --denoising-steps 3 --compile --save-gifs \
  --out-dir "${B1_LAT_EVAL}"

edgevla-rl compare \
  --baseline b1_orin160_randn \
  --out "${TB_ROOT}/b1_orin160_report_vs_randn.json" \
  "${B1_LAT_EVAL}"/*.json | tee "${B1_LAT_EVAL}/SUMMARY_VS_RANDN.md"

edgevla-rl compare \
  --baseline b1_orin160_zero \
  --out "${TB_ROOT}/b1_orin160_report_vs_zero.json" \
  "${B1_LAT_EVAL}"/*.json | tee "${B1_LAT_EVAL}/SUMMARY_VS_ZERO.md"

echo "=================================================================="
echo "[$(date '+%F %T')] === TRACK_B_COMPLETE ==="
df -h /root/autodl-tmp
echo "=================================================================="
