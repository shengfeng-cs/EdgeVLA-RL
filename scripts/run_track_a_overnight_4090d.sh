#!/usr/bin/env bash
# Full Overnight Track A Pipeline on AutoDL RTX 4090D (unattended, disk-safe, 100% open-source):
#   Locked Gate 1 starting point: libero_spatial tasks 0,1,2 | mean SR = 50.0% (10%, 80%, 60%)
#   Stage 2  : 4-worker parallel EGL rollout collection (3 tasks x 150 eps = 450 eps) + merge 15 D_0 demos
#   Stage 3  : 201-bin HL-Gauss Distributional Value Net V_phi + Gate 3 Sanity Checks + N-step advantage backfill
#   Stage 4A : Fresh-from-base RECAP-Auto (1500 steps, bs=8x2) & Filtered-BC (1500 steps, bs=8x2)
#   Stage 4B : Online VLM-Feature DSRL (frozen Pi0.5, 250 online episodes, RLPD 50/50 + Twin-LayerNorm SAC)
#   Stage 5  : Matched 30-eps/group eval (Base SFT / Filtered-BC / RECAP Pos-Uncond-Neg Cond-Flip / Feature-DSRL)
#              + 95% Wilson CI & Holm-Bonferroni paired permutation report + comparison GIFs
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
DEMO_DIR="runs/track_a/open_source_demos_spatial"
ROLLOUT_DIR="runs/track_a/rollout_dataset_spatial"
VAL_DIR="runs/track_a/value_model_spatial"
RECAP_DIR="runs/track_a/recap_auto_spatial"
FBC_DIR="runs/track_a/filtered_bc_spatial"
DSRL_DIR="runs/track_a/feature_dsrl_spatial"
EVAL_DIR="runs/track_a/eval_spatial"
REPORT_JSON="runs/track_a/track_a_comparison_report.json"

echo "=================================================================="
echo "[$(date '+%F %T')] Overnight Track A Pipeline Started on $(hostname)"
nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader
df -h /root/autodl-tmp
echo "=================================================================="

# Free unused intermediate SFT checkpoints (+2.2 GB headroom) now that adapter_final.pt is locked
rm -f "${SFT_DIR}/adapter_step_00400.pt" "${SFT_DIR}/adapter_step_00800.pt"

echo "=== [Stage 2/5] Parallel Rollout Collection (3 tasks x 150 eps = 450 eps, 4 EGL workers) ==="
rm -rf "${ROLLOUT_DIR}"
python -u scripts/stage2_collect_rollouts.py \
  --model-repo "${CKPT_BASE}" \
  --adapter-ckpt "${SFT_ADAPTER}" \
  --processor-dir "${PROC_DIR}" \
  --include-demo-dir "${DEMO_DIR}" \
  --suite libero_spatial --task-ids 0 1 2 \
  --episodes-per-task 150 --num-workers 4 \
  --execution-horizon 10 --denoising-steps 3 \
  --seed-base 100 \
  --out-dir "${ROLLOUT_DIR}"

echo "[$(date '+%F %T')] Stage 2 complete. Disk check:"
df -h /root/autodl-tmp

echo "=== [Stage 3/5] Train 201-bin Distributional V_phi + Gate 3 Sanity Checks + Advantage Backfill ==="
rm -rf "${VAL_DIR}"
python -u scripts/stage3_train_value_and_label.py \
  --dataset-dir "${ROLLOUT_DIR}" \
  --out-dir "${VAL_DIR}" \
  --epochs 30 --batch-size 128 --lr 3e-4 \
  --lookahead-n 25 --positive-quantile 0.35 \
  --force-backfill

echo "=== [Stage 4A-1/5] Train RECAP-Auto (fresh from pi05_base, bs=8x2, lr=6e-5, 1500 steps) ==="
rm -rf "${RECAP_DIR}"
python -u scripts/stage4a_train_recap.py \
  --model-repo "${CKPT_BASE}" \
  --processor-dir "${PROC_DIR}" \
  --dataset-dir "${ROLLOUT_DIR}" \
  --out-dir "${RECAP_DIR}" \
  --mode recap --lora-preset vlm_lora_plus_expert \
  --advantage-dropout 0.30 \
  --lr 6e-5 --micro-batch-size 8 --grad-accum-steps 2 \
  --num-workers 4 --max-steps 1500 --save-every 0

echo "=== [Stage 4A-2/5] Train Filtered-BC Baseline (fresh from pi05_base, bs=8x2, lr=6e-5, 1500 steps) ==="
rm -rf "${FBC_DIR}"
python -u scripts/stage4a_train_recap.py \
  --model-repo "${CKPT_BASE}" \
  --processor-dir "${PROC_DIR}" \
  --dataset-dir "${ROLLOUT_DIR}" \
  --out-dir "${FBC_DIR}" \
  --mode filtered_bc --lora-preset vlm_lora_plus_expert \
  --lr 6e-5 --micro-batch-size 8 --grad-accum-steps 2 \
  --num-workers 4 --max-steps 1500 --save-every 0

echo "=== [Stage 4B/5] Train Online VLM-Feature DSRL (frozen Pi0.5, 250 episodes) ==="
rm -rf "${DSRL_DIR}"
python -u scripts/stage4b_train_dsrl.py \
  --model-repo "${CKPT_BASE}" \
  --adapter-ckpt "${SFT_ADAPTER}" \
  --processor-dir "${PROC_DIR}" \
  --suite libero_spatial --task-ids 0 1 2 \
  --denoising-steps 3 --compile \
  --episodes 250 --steer-horizon 5 --noise-clip 1.5 \
  --out-dir "${DSRL_DIR}" || echo "[WARN] Stage 4B DSRL exited non-zero; continuing to Stage 5 eval"

echo "=== [Stage 5/5] Matched 30-eps/group Evaluation + Condition-Flip + Wilson CI & Holm Report ==="
rm -rf "${EVAL_DIR}"
mkdir -p "${EVAL_DIR}"

# 1. Base SFT
python -u scripts/stage5_eval_compare.py \
  --group-name base_sft \
  --model-repo "${CKPT_BASE}" \
  --adapter-ckpt "${SFT_ADAPTER}" \
  --processor-dir "${PROC_DIR}" \
  --suite libero_spatial --task-ids 0 1 2 \
  --episodes-per-task 10 --seed-start 1000 --denoising-steps 10 --compile --save-gifs \
  --out-dir "${EVAL_DIR}"

# 2. Filtered-BC
python -u scripts/stage5_eval_compare.py \
  --group-name filtered_bc \
  --model-repo "${CKPT_BASE}" \
  --adapter-ckpt "${FBC_DIR}/adapter_final.pt" \
  --processor-dir "${PROC_DIR}" \
  --suite libero_spatial --task-ids 0 1 2 \
  --episodes-per-task 10 --seed-start 1000 --denoising-steps 10 --compile --save-gifs \
  --out-dir "${EVAL_DIR}"

# 3. RECAP-Auto + Condition-Flip (Pos / Uncond / Neg)
python -u scripts/stage5_eval_compare.py \
  --group-name recap_auto \
  --model-repo "${CKPT_BASE}" \
  --adapter-ckpt "${RECAP_DIR}/adapter_final.pt" \
  --processor-dir "${PROC_DIR}" \
  --suite libero_spatial --task-ids 0 1 2 \
  --episodes-per-task 10 --seed-start 1000 --denoising-steps 10 --run-cond-flip --compile --save-gifs \
  --out-dir "${EVAL_DIR}"

# 4. VLM-Feature DSRL (if checkpoint exists)
if [ -f "${DSRL_DIR}/dsrl_final.pt" ]; then
  python -u scripts/stage5_eval_compare.py \
    --group-name feature_dsrl \
    --model-repo "${CKPT_BASE}" \
    --adapter-ckpt "${SFT_ADAPTER}" \
    --processor-dir "${PROC_DIR}" \
    --dsrl-ckpt "${DSRL_DIR}/dsrl_final.pt" \
    --suite libero_spatial --task-ids 0 1 2 \
    --episodes-per-task 10 --seed-start 1000 --denoising-steps 10 --compile --save-gifs \
    --out-dir "${EVAL_DIR}"
fi

# 5. Final Statistical Comparison Table (95% Wilson CI + Holm-Bonferroni Paired Permutation)
edgevla-rl compare \
  --baseline base_sft \
  --out "${REPORT_JSON}" \
  "${EVAL_DIR}"/*.json | tee "${EVAL_DIR}/SUMMARY.md"

echo "=================================================================="
echo "[$(date '+%F %T')] === TRACK_A_OVERNIGHT_COMPLETE ==="
df -h /root/autodl-tmp
echo "=================================================================="
