#!/usr/bin/env bash
# Overnight 5-Pillar Frontier Suite (Track C / Final Closure) on AutoDL RTX 4090D (~5-5.5 hours):
#   Exp 1: Flow-Matching Noise-Temp Scaling Law (sigma in {0..1}) + Test-Time Critic Q-BoN (N=64)
#   Exp 2: RECAP-v2 Mild CFG Sweet-Spot Sweep (beta in {1.0, 1.25, 1.50, 2.0})
#   Exp 3: Novel Hybrid Paradigm: RECAP-v2 ("Advantage: positive.") + Feature-DSRL v2 (K=3) + Q-BoN
#   Exp 4: Track B3 Extreme Edge Compression: Native FP8 + Single-Step K=1 Pi0.5 Heavy+Geom OOD Recovery
#   Exp 5: Track B2-b Perception Breakthrough: Cross-Arch Pi0.5->SmolVLA Teacher-Interv +
#          VLM-LoRA+Expert RECAP vs Full-Weight ViT+VLM+Expert RECAP (shattering the 56.7% frozen wall!)
set -euo pipefail

source /root/autodl-tmp/EdgeVLA-Bench/.venv/bin/activate
export HF_HUB_OFFLINE=1
export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl
export MUJOCO_EGL_DEVICE_ID=0
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

REPO_ROOT=/root/autodl-tmp/EdgeVLA-RL
cd "${REPO_ROOT}"

CKPT_BASE="${REPO_ROOT}/checkpoints/pi05_base"
SFT_ADAPTER="runs/track_a/coldstart_sft_spatial/adapter_final.pt"
RECAP_V2_ADAPTER="runs/track_a/recap_v2_spatial/adapter_final.pt"
PROC_DIR="runs/track_a/coldstart_sft_spatial/processor"
PI05_CKPT="/root/autodl-tmp/EdgeVLA-Bench/checkpoints/pi05_libero"
SMOLVLA_CKPT="/root/autodl-tmp/EdgeVLA-Bench/checkpoints/smolvla_libero"

TC_ROOT="runs/track_c"
mkdir -p "${TC_ROOT}"

echo "=================================================================="
echo "[$(date '+%F %T')] Overnight 5-Pillar Frontier Suite Started"
nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader
df -h /root/autodl-tmp
echo "=================================================================="

# =====================================================================
# EXP 1 & EXP 2: Noise-Temp Scaling Law + Q-BoN (N=64) + RECAP Mild CFG
# =====================================================================
python -u scripts/run_track_c_exp1_2_quick.py || echo "[WARN] Exp 1/2 exited non-zero; continuing"

# =====================================================================
# EXP 3: Novel Hybrid Paradigm — Offline RECAP-v2 + Online Feature-DSRL (K=3)
# =====================================================================
echo "=== [Exp 3/5] Hybrid RECAP-v2 (Advantage: positive.) + Feature-DSRL v2 (210 eps, K=3) ==="
EXP3_DSRL="${TC_ROOT}/exp3_recap_plus_dsrl"
EXP3_EVAL="${TC_ROOT}/exp3_recap_plus_dsrl_eval"
rm -rf "${EXP3_DSRL}" "${EXP3_EVAL}"
mkdir -p "${EXP3_EVAL}"

if python -u scripts/stage4b_train_dsrl.py \
  --model-repo "${CKPT_BASE}" --policy-type pi05 \
  --adapter-ckpt "${RECAP_V2_ADAPTER}" --processor-dir "${PROC_DIR}" \
  --advantage-mode positive \
  --suite libero_spatial --task-ids 0 1 2 \
  --denoising-steps 3 --compile \
  --episodes 210 --warmup-episodes 15 --gamma 0.96 \
  --steer-horizon 5 --noise-clip 1.0 --prior-l2-weight 0.05 --max-alpha 0.02 \
  --out-dir "${EXP3_DSRL}"; then

  cp runs/track_a/eval_spatial_v2_verify/base_sft_zero_k3.json "${EXP3_EVAL}/"
  cp runs/track_a/eval_spatial_v2_verify/feature_dsrl_v2_k3.json "${EXP3_EVAL}/"

  python -u scripts/stage5_eval_compare.py \
    --group-name recap_v2_pos_zero_k3 \
    --model-repo "${CKPT_BASE}" --adapter-ckpt "${RECAP_V2_ADAPTER}" --processor-dir "${PROC_DIR}" \
    --advantage-mode positive --zero-noise \
    --suite libero_spatial --task-ids 0 1 2 \
    --episodes-per-task 10 --seed-start 1000 --denoising-steps 3 --compile --save-gifs \
    --out-dir "${EXP3_EVAL}"

  python -u scripts/stage5_eval_compare.py \
    --group-name recap_plus_dsrl_k3 \
    --model-repo "${CKPT_BASE}" --adapter-ckpt "${RECAP_V2_ADAPTER}" --processor-dir "${PROC_DIR}" \
    --dsrl-ckpt "${EXP3_DSRL}/dsrl_final.pt" --advantage-mode positive \
    --suite libero_spatial --task-ids 0 1 2 \
    --episodes-per-task 10 --seed-start 1000 --denoising-steps 3 --compile --save-gifs \
    --out-dir "${EXP3_EVAL}"

  python -u scripts/stage5_eval_compare.py \
    --group-name recap_plus_dsrl_qbon64_k3 \
    --model-repo "${CKPT_BASE}" --adapter-ckpt "${RECAP_V2_ADAPTER}" --processor-dir "${PROC_DIR}" \
    --dsrl-ckpt "${EXP3_DSRL}/dsrl_final.pt" --advantage-mode positive --dsrl-bon 64 \
    --suite libero_spatial --task-ids 0 1 2 \
    --episodes-per-task 10 --seed-start 1000 --denoising-steps 3 --compile --save-gifs \
    --out-dir "${EXP3_EVAL}"

  edgevla-rl compare \
    --baseline base_sft_zero_k3 \
    --out "${TC_ROOT}/exp3_hybrid_report.json" \
    "${EXP3_EVAL}"/*.json | tee "${EXP3_EVAL}/SUMMARY.md"
else
  echo "[WARN] Exp 3 Hybrid DSRL failed; continuing to Exp 4"
fi

# =====================================================================
# EXP 4: Track B3 Extreme Edge Compression — Native FP8 + Single-Step K=1 Pi0.5 OOD
# =====================================================================
echo "=== [Exp 4/5] Track B3: Native FP8 + K=1 Pi0.5 Heavy+Geom OOD DSRL Recovery (160 eps) ==="
EXP4_DSRL="${TC_ROOT}/exp4_b3_pi05_fp8_k1_dsrl"
EXP4_EVAL="${TC_ROOT}/exp4_b3_pi05_fp8_k1_eval"
rm -rf "${EXP4_DSRL}" "${EXP4_EVAL}"
mkdir -p "${EXP4_EVAL}"

if python -u scripts/stage4b_train_dsrl.py \
  --model-repo "${PI05_CKPT}" --policy-type pi05 \
  --quant-plan torchao_fp8_all --denoising-steps 1 --compile \
  --suite libero_10 --task-ids 0 4 6 9 \
  --perturbation heavy --init-noise 0.03 \
  --episodes 160 --warmup-episodes 16 --gamma 0.98 \
  --steer-horizon 5 --noise-clip 1.0 --prior-l2-weight 0.05 --max-alpha 0.02 \
  --out-dir "${EXP4_DSRL}"; then

  python -u scripts/stage5_eval_compare.py \
    --group-name b3_fp8_k1_randn \
    --model-repo "${PI05_CKPT}" --policy-type pi05 --quant-plan torchao_fp8_all \
    --suite libero_10 --task-ids 0 4 6 9 --perturbation heavy --init-noise 0.03 \
    --episodes-per-task 8 --seed-start 2000 --denoising-steps 1 --compile --save-gifs \
    --out-dir "${EXP4_EVAL}"

  python -u scripts/stage5_eval_compare.py \
    --group-name b3_fp8_k1_zero \
    --model-repo "${PI05_CKPT}" --policy-type pi05 --quant-plan torchao_fp8_all \
    --suite libero_10 --task-ids 0 4 6 9 --perturbation heavy --init-noise 0.03 \
    --episodes-per-task 8 --seed-start 2000 --denoising-steps 1 --zero-noise --compile --save-gifs \
    --out-dir "${EXP4_EVAL}"

  python -u scripts/stage5_eval_compare.py \
    --group-name b3_fp8_k1_dsrl \
    --model-repo "${PI05_CKPT}" --policy-type pi05 --quant-plan torchao_fp8_all \
    --dsrl-ckpt "${EXP4_DSRL}/dsrl_final.pt" \
    --suite libero_10 --task-ids 0 4 6 9 --perturbation heavy --init-noise 0.03 \
    --episodes-per-task 8 --seed-start 2000 --denoising-steps 1 --compile --save-gifs \
    --out-dir "${EXP4_EVAL}"

  python -u scripts/stage5_eval_compare.py \
    --group-name b3_fp8_k1_dsrl_qbon64 \
    --model-repo "${PI05_CKPT}" --policy-type pi05 --quant-plan torchao_fp8_all \
    --dsrl-ckpt "${EXP4_DSRL}/dsrl_final.pt" --dsrl-bon 64 \
    --suite libero_10 --task-ids 0 4 6 9 --perturbation heavy --init-noise 0.03 \
    --episodes-per-task 8 --seed-start 2000 --denoising-steps 1 --compile --save-gifs \
    --out-dir "${EXP4_EVAL}"

  edgevla-rl compare \
    --baseline b3_fp8_k1_zero \
    --out "${TC_ROOT}/exp4_b3_fp8_k1_report.json" \
    "${EXP4_EVAL}"/*.json | tee "${EXP4_EVAL}/SUMMARY.md"
else
  echo "[WARN] Exp 4 B3 FP8+K=1 DSRL failed; continuing to Exp 5"
fi

# =====================================================================
# EXP 5 (CROWN JEWEL): Cross-Arch Pi0.5->SmolVLA Teacher-Interv +
#        VLM-LoRA+Expert RECAP vs Full-Weight ViT+VLM+Expert RECAP on B2-b Heavy OOD
# =====================================================================
echo "=== [Exp 5/5] Cross-Arch Pi0.5->SmolVLA Teacher-Interv & Unfrozen ViT/VLM Breakthrough ==="
EXP5_DATA="${TC_ROOT}/exp5_smolvla_heavy_interv_data"
EXP5_VAL="${TC_ROOT}/exp5_smolvla_heavy_value"
EXP5_LORA="${TC_ROOT}/exp5_smolvla_vlm_lora_recap"
EXP5_FULL="${TC_ROOT}/exp5_smolvla_full_vit_recap"
EXP5_EVAL="${TC_ROOT}/exp5_smolvla_heavy_eval"
rm -rf "${EXP5_DATA}" "${EXP5_VAL}" "${EXP5_LORA}" "${EXP5_FULL}" "${EXP5_EVAL}"
mkdir -p "${EXP5_EVAL}"

# 5.1 Collect 120 heavy-OOD trajectories (24/task x 5 tasks) with Pi0.5-3.5B Teacher-as-Human rescue
python -u scripts/stage2_collect_rollouts.py \
  --model-repo "${SMOLVLA_CKPT}" --policy-type smolvla \
  --teacher-repo "${PI05_CKPT}" --teacher-policy-type pi05 --teacher-denoising-steps 3 \
  --suite libero_10 --task-ids 0 1 2 3 4 \
  --perturbation heavy --episodes-per-task 24 --num-workers 4 \
  --execution-horizon 10 --denoising-steps 3 --seed-base 300 \
  --out-dir "${EXP5_DATA}"

echo "[$(date '+%F %T')] Exp 5.1 Teacher-Interv collection complete. Disk check:"
df -h /root/autodl-tmp

# 5.2 Train 201-bin V_phi on 960-d SmolVLA features & backfill (teacher rescues forced positive!)
python -u scripts/stage3_train_value_and_label.py \
  --dataset-dir "${EXP5_DATA}" \
  --out-dir "${EXP5_VAL}" \
  --epochs 30 --batch-size 128 --lr 3e-4 \
  --lookahead-n 25 --positive-quantile 0.35 --min-threshold 0.0 \
  --force-backfill

# 5.3 Train SmolVLA VLM-LoRA + Expert RECAP (Frozen ViT, 1200 steps, bs=8x2)
python -u scripts/stage4a_train_recap.py \
  --model-repo "${SMOLVLA_CKPT}" --policy-type smolvla \
  --dataset-dir "${EXP5_DATA}" --out-dir "${EXP5_LORA}" \
  --mode recap --lora-preset vlm_lora_plus_expert \
  --advantage-dropout 0.30 --lr 5e-5 \
  --micro-batch-size 8 --grad-accum-steps 2 \
  --num-workers 4 --max-steps 1200 --save-every 0

# 5.4 Train SmolVLA Full-Weight ViT+VLM+Expert RECAP (Unfrozen ViT!, 1200 steps, bs=8x2)
python -u scripts/stage4a_train_recap.py \
  --model-repo "${SMOLVLA_CKPT}" --policy-type smolvla \
  --dataset-dir "${EXP5_DATA}" --out-dir "${EXP5_FULL}" \
  --mode recap --lora-preset full_weights \
  --advantage-dropout 0.30 --lr 2e-5 \
  --micro-batch-size 8 --grad-accum-steps 2 \
  --num-workers 4 --max-steps 1200 --save-every 0

# 5.5 Matched 30-eps/group eval (copy locked Track B2-b randn / zero / frozen DSRL baselines!)
cp runs/track_b/b2b_smolvla_heavy_eval/b2b_smolvla_heavy_randn.json "${EXP5_EVAL}/"
cp runs/track_b/b2b_smolvla_heavy_eval/b2b_smolvla_heavy_zero.json "${EXP5_EVAL}/"
cp runs/track_b/b2b_smolvla_heavy_eval/b2b_smolvla_heavy_dsrl.json "${EXP5_EVAL}/"

python -u scripts/stage5_eval_compare.py \
  --group-name smolvla_vlm_lora_recap_pos \
  --model-repo "${SMOLVLA_CKPT}" --policy-type smolvla \
  --adapter-ckpt "${EXP5_LORA}/adapter_final.pt" \
  --advantage-mode positive --zero-noise \
  --suite libero_10 --task-ids 0 1 2 3 4 --perturbation heavy \
  --episodes-per-task 6 --seed-start 2000 --denoising-steps 3 --compile --save-gifs \
  --out-dir "${EXP5_EVAL}"

python -u scripts/stage5_eval_compare.py \
  --group-name smolvla_full_vit_recap \
  --model-repo "${SMOLVLA_CKPT}" --policy-type smolvla \
  --adapter-ckpt "${EXP5_FULL}/adapter_final.pt" \
  --run-cond-flip --zero-noise \
  --suite libero_10 --task-ids 0 1 2 3 4 --perturbation heavy \
  --episodes-per-task 6 --seed-start 2000 --denoising-steps 3 --compile --save-gifs \
  --out-dir "${EXP5_EVAL}"

edgevla-rl compare \
  --baseline b2b_smolvla_heavy_zero \
  --out "${TC_ROOT}/exp5_smolvla_perception_breakthrough_report.json" \
  "${EXP5_EVAL}"/*.json | tee "${EXP5_EVAL}/SUMMARY.md"

echo "=================================================================="
echo "[$(date '+%F %T')] === TRACK_C_FRONTIER_OVERNIGHT_COMPLETE ==="
df -h /root/autodl-tmp
echo "=================================================================="
