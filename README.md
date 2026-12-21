# EdgeVLA-RL

**Single-GPU (RTX 4090D 24 GB) Flow-Matching VLA Post-Training & Edge-Degraded Recovery Lab**  
Built directly on top of the validated [`EdgeVLA-Bench`](https://github.com/shengfeng-cs/EdgeVLA-Bench) Linux EGL + MuJoCo + LeRobot 0.4.4 (`PI05Policy` / `SmolVLAPolicy`) runtime stack.

---

## Research Roadmap (Track A → Track B)

### Track A — Controlled Post-Training Paradigm Comparison ($\pi_{0.5}$ on LIBERO)
Under an identical non-saturated starting point (25%–60% initial SR via low-shot cold-start SFT or geometric OOD scan) and matched rollout budget on a **single RTX 4090D (24 GB)**:
1. **`Base SFT`**: Controlled baseline checkpoint.
2. **`Filtered BC`**: Drops failed rollouts and continues supervised Flow Matching fine-tuning.
3. **`RECAP-Auto` ($\pi^*_{0.6}$ faithful)**: 201-bin HL-Gauss Distributional Value Function $V_\phi$ over cached dual-view VLM prefix embeddings → boundary-exact $N$-step normalized advantages → per-task quantile binarization → advantage-conditioned Flow Matching (`Advantage: positive/negative.` + 30% dropout) using **VLM LoRA + Full Action Expert + 8-bit AdamW + Gradient Checkpointing (~15–18 GB VRAM)**.
4. **`RECAP-CondFlip` (Mandatory Sanity Check)**: Evaluates the *same* RECAP checkpoint under `Advantage: positive` vs. `uncond` vs. `Advantage: negative` to prove the VLM actively conditions on the advantage indicator.
5. **`RECAP + Teacher-Interv`**: Simulated human intervention (HG-DAgger) using a strong full-data teacher checkpoint triggered on EEF stall or $V_\phi$ drop (`is_intervention=True`, forced positive advantage) — zero hand-coded IK.
6. **`VLM-Feature DSRL`**: Bridges DSRL and PI's RL Token — freezes $\pi_{0.5}$, reuses the 2048-d pooled PaliGemma prefix representation from the KV-cache prefill **at zero extra VLM compute**, and trains a Twin-LayerNorm RLPD SAC agent over a low-dim bounded noise subspace (`5 × 7 = 35` dims instead of `50 × 32 = 1,600` dims).

### Track B — Edge-Degraded VLA Recovery (Closing `EdgeVLA-Bench` Bottlenecks)
Directly applies the validated Track A RL loop (`Feature-DSRL` and `RECAP`) to recover closed-loop success rate and trajectory smoothness lost under aggressive edge constraints discovered in `EdgeVLA-Bench`:
- **B1**: `SmolVLA-450M` under heavy visual perturbation (baseline 33.3% SR)
- **B2**: `SmolVLA-450M` at single-step denoising `K=1` (baseline 50.0% SR, Jerk cliff)
- **B3**: $\pi_{0.5}$-3.5B under INT4 / `K=1` + geometric init-state OOD + Orin-class latency (`async_rtc`)

### Extensibility Note
`BaseVLAAdapter` and the Parquet+JPEG rollout schema are paradigm-agnostic: future discrete-token VLAs (e.g., Amazon FAR `Ora` via `lerobot/ora`) can plug directly into the same rollout collector, value model, and Wilson-CI/Holm statistical suite.

---

## Quickstart on AutoDL Cloud RTX 4090D (100% Open-Source Data & Weights)

> **Zero personal / real-robot data required**: all cold-start demonstrations, quantile normalization stats, pretrained weights, and teacher checkpoints come exclusively from open-source HuggingFace resources (`HuggingFaceVLA/libero`, `lerobot/pi05_base`, `lerobot/pi05_libero_finetuned`, `lerobot/smolvla_libero`).

```bash
# 0. One-command setup (reuses EdgeVLA-Bench PyTorch/LeRobot & HF cache if present)
bash scripts/setup_4090d.sh

# 1. Stage 0: Verify multi-worker EGL concurrency (Gate 0)
python scripts/stage0_egl_smoke.py --suite libero_10 --task-id 0 --workers 1 4 --episodes 4

# 2A. [Open-Source Path 1 — Most Rigorous] Low-shot cold-start SFT from `lerobot/pi05_base`
#     Selectively downloads ONLY 3 demos/task from `HuggingFaceVLA/libero` + full LIBERO q01/q99 stats
python scripts/stage1b_coldstart_sft.py \
  --hf-dataset HuggingFaceVLA/libero --suite libero_10 --task-ids 0 1 2 \
  --demos-per-task 3 --model-repo lerobot/pi05_base \
  --demo-dir runs/track_a/open_source_demos --out-dir runs/track_a/coldstart_sft

# Verify cold-start checkpoint sits in 25%-60% Goldilocks SR zone (Gate 1)
python scripts/stage1_scan_baseline.py \
  --model-repo lerobot/pi05_base \
  --adapter-ckpt runs/track_a/coldstart_sft/adapter_final.pt \
  --processor-dir runs/track_a/coldstart_sft/processor \
  --suite libero_10 --task-ids 0 1 2 --episodes-per-task 10 --denoising-steps 3 --compile \
  --out runs/track_a/stage1_scan.json

# 2B. [Open-Source Path 2 — Zero-SFT Fast Start] Scan `lerobot/pi05_libero_finetuned` on geometric OOD
python scripts/stage1_scan_baseline.py \
  --model-repo lerobot/pi05_libero_finetuned \
  --suite libero_10 --episodes-per-task 10 --denoising-steps 3 --compile \
  --init-noise 0.03 --perturbation heavy \
  --out runs/track_a/stage1_scan_ood.json

# 3. Stage 2: Collect autonomous rollouts (+ merge open-source D_0 demos with cached VLM features) (Gate 2)
python scripts/stage2_collect_rollouts.py \
  --model-repo lerobot/pi05_base \
  --adapter-ckpt runs/track_a/coldstart_sft/adapter_final.pt \
  --processor-dir runs/track_a/coldstart_sft/processor \
  --include-demo-dir runs/track_a/open_source_demos \
  --suite libero_10 --task-ids 0 1 2 --episodes-per-task 150 \
  --num-workers 4 --denoising-steps 3 --compile \
  --out-dir runs/track_a/rollout_dataset

# 4. Stage 3: Train 201-bin V_phi, verify Gate 3 Sanity Checks (Spearman & ROC-AUC), backfill A_t / I_t
python scripts/stage3_train_value_and_label.py \
  --dataset-dir runs/track_a/rollout_dataset \
  --out-dir runs/track_a/value_model \
  --lookahead-n 30 --positive-quantile 0.35

# 5. Stage 4A: Train RECAP & Filtered-BC fresh from `lerobot/pi05_base` on 24 GB VRAM
python scripts/stage4a_train_recap.py \
  --model-repo lerobot/pi05_base --processor-dir runs/track_a/coldstart_sft/processor \
  --dataset-dir runs/track_a/rollout_dataset \
  --out-dir runs/track_a/recap_auto --mode recap --lora-preset vlm_lora_plus_expert

python scripts/stage4a_train_recap.py \
  --model-repo lerobot/pi05_base --processor-dir runs/track_a/coldstart_sft/processor \
  --dataset-dir runs/track_a/rollout_dataset \
  --out-dir runs/track_a/filtered_bc --mode filtered_bc --lora-preset vlm_lora_plus_expert

# 6. Stage 4B: Train online VLM-Feature DSRL (frozen Pi0.5, ~8.5 GB VRAM)
python scripts/stage4b_train_dsrl.py \
  --model-repo lerobot/pi05_base \
  --adapter-ckpt runs/track_a/coldstart_sft/adapter_final.pt \
  --processor-dir runs/track_a/coldstart_sft/processor \
  --suite libero_10 --task-ids 0 1 2 --episodes 250 --denoising-steps 3 --compile \
  --out-dir runs/track_a/feature_dsrl

# 7. Stage 5: Evaluate & generate 95% Wilson CI + Holm-Bonferroni paired permutation report
python scripts/stage5_eval_compare.py \
  --group-name recap_auto --model-repo lerobot/pi05_base \
  --adapter-ckpt runs/track_a/recap_auto/adapter_final.pt \
  --processor-dir runs/track_a/coldstart_sft/processor \
  --task-ids 0 1 2 --episodes-per-task 10 --run-cond-flip --save-gifs \
  --out-dir runs/track_a/eval

edgevla-rl compare --baseline base_sft runs/track_a/eval/*.json --out runs/track_a/eval/comparison_report.json
```

---

## Key Engineering Safeguards Built In

| Pitfall Addressed | Implementation in `EdgeVLA-RL` |
| :--- | :--- |
| **Normalized return vs. raw reward scale mismatch** | `edgevla_rl/data/returns.py`: $r_t = -1/T_{\max}$, terminal failure $= -1.0$, boundary-exact $N$-step $A_t$ using $G_t - V(o_t)$ when $t + N \ge T$. |
| **RECAP prompt truncation & frozen-VLM dilution** | `edgevla_rl/models/pi05_adapter.py`: injects `Advantage: positive/negative.` inside `Task: ...` before Pi0.5's discretized State suffix with hard truncation guard; default `vlm_lora_plus_expert` adapts VLM attention on 24 GB VRAM. |
| **Frame-level validation leakage in $V_\phi$** | `edgevla_rl/data/dataset.py`: stratified **episode-level** train/val split with disjointness assertion + Gate 3 Spearman & terminal ROC-AUC checks. |
| **1,600-dim DSRL action collapse & redundant VLM pass** | `edgevla_rl/algos/feature_dsrl.py`: single-pass VLM prefill feature reuse + bounded `5 × 7 = 35`-dim latent steering + Gaussian L2 prior + Twin-LayerNorm RLPD SAC. |
| **AutoDL ~90 GB data disk blowup** | `edgevla_rl/data/schema.py` & `models/lora.py`: JPEG q=92 frame storage (~13× smaller), float16 `.npz` features, and trainable-only adapter checkpoints. |
