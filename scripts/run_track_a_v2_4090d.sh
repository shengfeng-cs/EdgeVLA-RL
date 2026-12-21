#!/usr/bin/env bash
# Track A v2 Pipeline on AutoDL RTX 4090D (fixes BOTH diagnosed Round 1 root causes):
#   Reuses existing Stage 2 dataset (465 eps / 88,023 frames) & cold-start SFT / Filtered-BC checkpoints.
#   1. Eval Filtered-BC under deterministic zero-noise (x_1 = 0) for apples-to-apples comparison
#   2. Stage 3 v2: Balanced-projection V_phi + min_threshold=0.0 + force_demo_positive=True backfill
#   3. Stage 4A v2: RECAP-v2 warm-started from coldstart_sft, 50/50 pos/neg per-task balanced sampling,
#                   1500 steps (bs=8x2, lr=3e-5)
#   4. Stage 4B v2: Feature-DSRL v2 with RLPD backup_entropy=False, scaled rewards (+10/-2/-0.1),
#                   capped alpha<=0.02, centered around strong x_1=0 baseline (210 online episodes)
#   5. Stage 5 v2: Dual-regime matched 30-eps/group eval (BOTH randn AND x_1=0 zero-noise!)
#                  + Condition-Flip checks + Wilson CI / Holm reports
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
SFT_DIR="runs/track_a/coldstart_sft_spatial"
SFT_ADAPTER="${SFT_DIR}/adapter_final.pt"
PROC_DIR="${SFT_DIR}/processor"
ROLLOUT_DIR="runs/track_a/rollout_dataset_spatial"
FBC_ADAPTER="runs/track_a/filtered_bc_spatial/adapter_final.pt"

VAL_V2_DIR="runs/track_a/value_model_spatial_v2"
RECAP_V2_DIR="runs/track_a/recap_v2_spatial"
DSRL_V2_DIR="runs/track_a/feature_dsrl_v2_spatial"
EVAL_V2_DIR="runs/track_a/eval_spatial_v2"

echo "=================================================================="
echo "[$(date '+%F %T')] Track A v2 Pipeline Started on $(hostname)"
nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader
df -h /root/autodl-tmp
echo "=================================================================="

rm -rf "${EVAL_V2_DIR}"
mkdir -p "${EVAL_V2_DIR}"

# Copy locked Round 1 baselines for exact paired comparison without re-running them
cp runs/track_a/eval_spatial/base_sft.json "${EVAL_V2_DIR}/"
cp runs/track_a/eval_spatial/base_sft_zero_noise.json "${EVAL_V2_DIR}/"
cp runs/track_a/eval_spatial/filtered_bc.json "${EVAL_V2_DIR}/"

echo "=== [1/5] Evaluate Filtered-BC under Zero-Noise (x_1=0, 30 eps, K=10) ==="
python -u scripts/stage5_eval_compare.py \
  --group-name filtered_bc_zero_noise \
  --model-repo "${CKPT_BASE}" \
  --adapter-ckpt "${FBC_ADAPTER}" \
  --processor-dir "${PROC_DIR}" \
  --suite libero_spatial --task-ids 0 1 2 \
  --episodes-per-task 10 --seed-start 1000 --denoising-steps 10 \
  --zero-noise --compile --save-gifs \
  --out-dir "${EVAL_V2_DIR}"

echo "=== [2/5] Stage 3 v2: Balanced-Projection V_phi + Non-Negative Advantage Backfill ==="
rm -rf "${VAL_V2_DIR}"
python -u scripts/stage3_train_value_and_label.py \
  --dataset-dir "${ROLLOUT_DIR}" \
  --out-dir "${VAL_V2_DIR}" \
  --epochs 30 --batch-size 128 --lr 3e-4 \
  --lookahead-n 25 --positive-quantile 0.35 --min-threshold 0.0 \
  --force-backfill

echo "=== [3/5] Stage 4A v2: RECAP-v2 (warm-start from coldstart_sft, balanced pos/neg, lr=3e-5, 1500 steps) ==="
rm -rf "${RECAP_V2_DIR}"
python -u scripts/stage4a_train_recap.py \
  --model-repo "${CKPT_BASE}" \
  --init-adapter-ckpt "${SFT_ADAPTER}" \
  --processor-dir "${PROC_DIR}" \
  --dataset-dir "${ROLLOUT_DIR}" \
  --out-dir "${RECAP_V2_DIR}" \
  --mode recap --lora-preset vlm_lora_plus_expert \
  --advantage-dropout 0.30 \
  --lr 3e-5 --micro-batch-size 8 --grad-accum-steps 2 \
  --num-workers 4 --max-steps 1500 --save-every 0

echo "=== [4/5] Stage 4B v2: Feature-DSRL v2 (RLPD backup_entropy=False, +10/-2 rewards, alpha<=0.02, 210 eps) ==="
rm -rf "${DSRL_V2_DIR}"
python -u scripts/stage4b_train_dsrl.py \
  --model-repo "${CKPT_BASE}" \
  --adapter-ckpt "${SFT_ADAPTER}" \
  --processor-dir "${PROC_DIR}" \
  --suite libero_spatial --task-ids 0 1 2 \
  --denoising-steps 3 --compile \
  --episodes 210 --steer-horizon 5 --noise-clip 1.0 --prior-l2-weight 0.05 --max-alpha 0.02 \
  --out-dir "${DSRL_V2_DIR}"

echo "=== [5/5] Stage 5 v2: Dual-Regime Evaluation (randn + x_1=0) & Paired Statistical Reports ==="

# 5A. RECAP-v2 Condition-Flip under standard randn noise
python -u scripts/stage5_eval_compare.py \
  --group-name recap_v2 \
  --model-repo "${CKPT_BASE}" \
  --adapter-ckpt "${RECAP_V2_DIR}/adapter_final.pt" \
  --processor-dir "${PROC_DIR}" \
  --suite libero_spatial --task-ids 0 1 2 \
  --episodes-per-task 10 --seed-start 1000 --denoising-steps 10 \
  --run-cond-flip --compile --save-gifs \
  --out-dir "${EVAL_V2_DIR}"

# 5B. RECAP-v2 Condition-Flip under zero-noise x_1=0 (apples-to-apples with zero-noise & DSRL)
python -u scripts/stage5_eval_compare.py \
  --group-name recap_v2_zero \
  --model-repo "${CKPT_BASE}" \
  --adapter-ckpt "${RECAP_V2_DIR}/adapter_final.pt" \
  --processor-dir "${PROC_DIR}" \
  --suite libero_spatial --task-ids 0 1 2 \
  --episodes-per-task 10 --seed-start 1000 --denoising-steps 10 \
  --run-cond-flip --zero-noise --compile --save-gifs \
  --out-dir "${EVAL_V2_DIR}"

# 5C. Feature-DSRL v2 (final checkpoint)
python -u scripts/stage5_eval_compare.py \
  --group-name feature_dsrl_v2_final \
  --model-repo "${CKPT_BASE}" \
  --adapter-ckpt "${SFT_ADAPTER}" \
  --processor-dir "${PROC_DIR}" \
  --dsrl-ckpt "${DSRL_V2_DIR}/dsrl_final.pt" \
  --suite libero_spatial --task-ids 0 1 2 \
  --episodes-per-task 10 --seed-start 1000 --denoising-steps 10 \
  --compile --save-gifs \
  --out-dir "${EVAL_V2_DIR}"

# 5D. Feature-DSRL v2 (best rolling-20 checkpoint if available)
if [ -f "${DSRL_V2_DIR}/dsrl_best.pt" ]; then
  python -u scripts/stage5_eval_compare.py \
    --group-name feature_dsrl_v2_best \
    --model-repo "${CKPT_BASE}" \
    --adapter-ckpt "${SFT_ADAPTER}" \
    --processor-dir "${PROC_DIR}" \
    --dsrl-ckpt "${DSRL_V2_DIR}/dsrl_best.pt" \
    --suite libero_spatial --task-ids 0 1 2 \
    --episodes-per-task 10 --seed-start 1000 --denoising-steps 10 \
    --compile --save-gifs \
    --out-dir "${EVAL_V2_DIR}"
fi

echo "--- Report A: Standard Stochastic Prior (randn) vs base_sft ---"
edgevla-rl compare \
  --baseline base_sft \
  --out runs/track_a/track_a_v2_report_randn.json \
  "${EVAL_V2_DIR}/base_sft.json" \
  "${EVAL_V2_DIR}/filtered_bc.json" \
  "${EVAL_V2_DIR}/recap_v2_pos.json" \
  "${EVAL_V2_DIR}/recap_v2_uncond.json" \
  "${EVAL_V2_DIR}/recap_v2_neg.json" | tee "${EVAL_V2_DIR}/SUMMARY_RANDN.md"

echo "--- Report B: Deterministic Zero-Noise Prior (x_1=0) vs base_sft_zero_noise ---"
ZERO_FILES=(
  "${EVAL_V2_DIR}/base_sft_zero_noise.json"
  "${EVAL_V2_DIR}/filtered_bc_zero_noise.json"
  "${EVAL_V2_DIR}/recap_v2_zero_pos.json"
  "${EVAL_V2_DIR}/recap_v2_zero_uncond.json"
  "${EVAL_V2_DIR}/recap_v2_zero_neg.json"
  "${EVAL_V2_DIR}/feature_dsrl_v2_final.json"
)
if [ -f "${EVAL_V2_DIR}/feature_dsrl_v2_best.json" ]; then
  ZERO_FILES+=("${EVAL_V2_DIR}/feature_dsrl_v2_best.json")
fi
edgevla-rl compare \
  --baseline base_sft_zero_noise \
  --out runs/track_a/track_a_v2_report_zero_noise.json \
  "${ZERO_FILES[@]}" | tee "${EVAL_V2_DIR}/SUMMARY_ZERO_NOISE.md"

echo "=================================================================="
echo "[$(date '+%F %T')] === TRACK_A_V2_COMPLETE ==="
df -h /root/autodl-tmp
echo "=================================================================="
