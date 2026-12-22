# EdgeVLA-RL

**English** | [简体中文](README_zh.md)

[![Python 3.10-3.12](https://img.shields.io/badge/Python-3.10%20%7C%203.12-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch 2.8 / 2.12](https://img.shields.io/badge/PyTorch-2.8%20%7C%202.12-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![MuJoCo 3.3](https://img.shields.io/badge/MuJoCo-3.3-0F766E)](https://mujoco.org/)
[![Unit Tests](https://img.shields.io/badge/Unit%20Tests-15%2F15%20Passing-059669)](tests/)

**Single-GPU (24 GB) Post-Training, Test-Time Critic Selection (`Q-BoN`), and Edge-Degraded Recovery for Flow-Matching VLAs**

Built atop the Linux EGL + MuJoCo + LeRobot 0.4.4 stack of [`EdgeVLA-Bench`](https://github.com/shengfeng-cs/EdgeVLA-Bench), this repository studies reinforcement learning post-training (`RECAP`, `RLPD Feature-DSRL`) and inference-time latent selection (`Q-BoN`) for flow-matching Vision-Language-Action models ($\pi_{0.5}$-3.5B and SmolVLA-450M) under single-GPU memory budgets. All experiments use **100% open-source weights and datasets** (`lerobot/pi05_base`, `HuggingFaceVLA/libero`, `lerobot/pi05_libero_finetuned`, `lerobot/smolvla_libero`), totaling **3,680 closed-loop MuJoCo episodes** on a single RTX 4090D (24 GB): **54 matched evaluation groups (1,640 paired episodes)** with 95% Wilson confidence intervals and Holm-Bonferroni paired permutation tests, plus **2,040 online RL and rollout episodes**.

---

## Key Empirical Observations

All headline comparisons use paired `(task_id, seed)` closed-loop evaluations (Track A: `libero_spatial`, 3 tasks × 10 seeds = 30 eps/group; Track B / B3: `libero_10`, 4 tasks × 8 seeds = 32 eps/group; SmolVLA: `libero_10`, 5 tasks × 6 seeds = 30 eps/group):

| Topic | Quantitative Observations |
|---|---|
| **1. Zero-Noise Confounder & Initial Noise-Scale Sensitivity** | On 5-shot cold-start $\pi_{0.5}$ (`K=10`), replacing default Gaussian initial noise $x_1 \sim \mathcal{N}(0, I)$ with deterministic $x_1 = 0$ (no additional training) increases closed-loop SR from `33.3%` (10/30) to `73.3%` (22/30, ΔSR `+40.0%`, `p_Holm = 0.0258`) and reduces trajectory Jerk by `52.3%` (`0.2255 → 0.1075`). Sweeping $\sigma \in \{1.00, 0.75, 0.50, 0.25, 0.00\}$ at `K=3` yields a non-monotonic response (`46.7% → 66.7% → 56.7% → 83.3% → 63.3%`), indicating that latent-space RL benchmarks should always include $x_1 = 0$ and tuned-$\sigma$ baselines. |
| **2. 35-D Latent SAC Entropy-Backup Divergence & RLPD Stabilization** | Applying default SAC (`backup_entropy=True`) in a 35-D (`5 × 7`) latent noise space accumulates per-step entropy bonuses that push critic $Q$ to `213.1` (far above true `[0, 1]` returns), weakening early-completion incentives and netting `+0.0%` over $x_1 = 0$. Switching to RLPD (`backup_entropy=False`, scaled rewards `+10 / -2 / -0.1`, $\alpha \le 0.02$) keeps $Q \in [2.8, 8.6]$, achieving `76.7%` (23/30; `+30.0%` vs `randn`, `+13.3%` vs $x_1 = 0$) at `K=3` in ~31 min with `+9 MB` VRAM overhead. |
| **3. Test-Time Critic Selection (`Q-BoN`, `N=64`)** | Reusing the single-pass VLM embedding and KV cache (0 extra VLM passes, 0 extra ODE denoising passes, ~`+0.2 ms` batched critic scoring, `+9 MB` VRAM), `Q-BoN (N=64)` reaches `86.7%` (26/30, 95% CI `[70.3%, 94.7%]`) on Track A (`K=3`). Across all 3 independent settings (Track A `K=3`, Hybrid `RECAP+DSRL`, Track B3 `FP8+K=1`), `Q-BoN (N=64)` consistently outperforms the corresponding distilled SAC actor (`+3.2%` to `+10.0%`). |
| **4. ODE-Step Coupling in Latent Steering** | The same `Feature-DSRL v2` checkpoint reaches `76.7%` under its trained `K=3` Euler ODE map, but drops to `53.3%` (`-23.4%`) when evaluated at mismatched `K=10`. Latent noise steering policies are coupled to the discrete ODE integrator and should match $K$ across training and deployment. |
| **5. Edge Quantization, Single-Step Denoising, and Latency Injection** | On `libero_10` under combined visual + geometric OOD (`heavy` image corruption + `init_state_noise_std=0.03`):<br>· **B1 (`BF16 K=3`, `6.78 GB`)**: `Feature-DSRL v2` achieves `62.5%` (20/32, `-9.2%` success steps) vs `59.4%` for both `randn` and $x_1 = 0$.<br>· **B1-Orin160 (zero-shot `160ms` latency + `async_rtc`)**: `Feature-DSRL v2` reaches `56.2%` (18/32, Jerk `0.0269`, `-21.1%`) vs `50.0%` for both baselines.<br>· **B3 (Native Ada FP8 + `K=1`, `4.34 GB`, `-36%` VRAM)**: `DSRL + Q-BoN (N=64)` reaches `68.8%` (22/32), outperforming same-setting `randn` (`62.5%`), $x_1 = 0$ (`65.6%`), and the uncompressed `BF16 K=3` baseline (`59.4%`). |
| **6. Single-GPU RECAP Stability, CFG Sweep, and Filtered-BC Comparison** | Unbalanced RECAP degrades to `13.3%–16.7%` due to ~3× longer failure episodes and a negative Task-0 threshold (`-0.089`). Enforcing `min_threshold=0.0`, `(task, advantage)` 50/50 stratified sampling, and warm-starting (`RECAP-v2`) restores `70.0%` SR (`x_1=0`, unconditional Jerk `0.0701`), above `Filtered-BC` (`60.0%` under `x_1=0`, degraded by noisy self-rollouts). Sweeping CFG $\beta$ shows $\beta = 1.25$ passes Condition-Flip (`+6.7%`) while retaining `70.0%` SR; $\beta = 2.0$ widens the Condition-Flip margin to `+20.0%` (`14.5 GB` VRAM). |
| **7. Lightweight Model (`SmolVLA-450M`) & Frozen-Vision Boundary** | On `SmolVLA-450M` (`~901 MB` peak VRAM), $x_1 = 0$ reduces `K=1` trajectory Jerk by `56.5%` (`0.1385 → 0.0602`); under `heavy` visual perturbation, frozen-backbone DSRL plateaus at `56.7%` (matching $x_1 = 0$). In cross-architecture `Pi0.5 → SmolVLA` teacher intervention, unfreezing ViT+VLM+Expert for RECAP passes native $\beta = 1.0$ Condition-Flip (`50.0%` vs `43.3%`, `+6.7%`) and lowers Jerk by `70.5%` (`0.0431`), while spatial EEF-stall detection triggered on only `0.66%` (`322 / 48,684`) of frames—indicating that visual OOD intervention requires value-based signals ($V_\phi$ `terminal_roc_auc = 1.0000` on SmolVLA features). |

---

## Results & Visualizations

### 1. Initial Noise-Scale Sensitivity & Test-Time `Q-BoN` (Track A, `K=3`)
![Flow-Matching Noise-Temperature Sensitivity and Track A Comparison](docs/assets/fig_01_noise_temp_and_qbon.png)

![Track A Paired Replay: Base K=3 randn vs Test-Time Q-BoN N=64](docs/assets/demo_01_track_a_qbon_vs_base.gif)

### 2. RLPD Entropy-Backup Ablation & `Q-BoN (N=64)` Across Settings
![RLPD Entropy-Backup Ablation and Q-BoN Comparison across Settings](docs/assets/fig_02_rlpd_fix_and_qbon_universality.png)

### 3. Edge Compression (`FP8 + K=1`), Latency Injection (`160ms async_rtc`), and Lightweight Model Boundaries
![Track B Edge-Degraded Recovery across Pi0.5 and SmolVLA](docs/assets/fig_03_track_b_edge_recovery.png)

![Track B3 Native FP8 K=1 Heavy+Geom OOD Paired Replay](docs/assets/demo_02_track_b3_fp8_k1_qbon.gif)

### 4. RECAP-v2 CFG Guidance Sweep & Condition-Flip Checks
![RECAP-v2 CFG Guidance Sweep and Condition-Flip Sanity Checks](docs/assets/fig_04_recap_cfg_and_condflip.png)

> For full experimental setups, all 54 evaluation groups with 95% Wilson CIs, and per-task breakdowns, see the technical report: [`docs/EDGE_VLA_RL_REPORT.md`](docs/EDGE_VLA_RL_REPORT.md).

---

## Scope & Limitations

To interpret these results accurately, note the following experimental boundaries:

1. **Sample Size & Statistical Power**: Under single-GPU simulation budgets, matched evaluations use `30` episodes/group (`libero_spatial`, 3 tasks × 10 seeds) or `32` episodes/group (`libero_10`, 4 tasks × 8 seeds). Large effects (e.g., `K=10` `randn` vs. $x_1 = 0$, `+40.0%`, `p_Holm = 0.0258`) are statistically significant after multiple-testing correction, whereas moderate `+3.1%` to `+10.0%` gains have overlapping 95% Wilson intervals at `n = 30–32` and should be interpreted as directional evidence rather than conclusive proof across benchmarks.
2. **Task Subset Coverage**: Experiments target 3 low-shot cold-start tasks in `libero_spatial` and 4–5 long-horizon tasks in `libero_10`; generalization to the full 40-task LIBERO suite or other embodiments remains to be evaluated.
3. **Simulation vs. Real-World Gap**: The `160ms` edge latency, `async_rtc` scheduler, visual corruption, and geometric state noise are simulated in MuJoCo and do not capture physical camera optics, actuator nonlinearities, or hardware contact dynamics.
4. **Documented Failure Modes**: The codebase and report retain negative and boundary results, including 35-D SAC entropy-backup Q-divergence, unbalanced RECAP collapse from failure-length dilution, ODE-step coupling (`K=3→10` drop of `-23.4%`), frozen-vision ceilings under heavy visual corruption, and low spatial stall-trigger rates (`0.66%`) under visual OOD.

---

## Repository Structure

```text
edgevla_rl/
├── runtime_env.py          # Cache isolation, sibling EdgeVLA-Bench HF cache reuse, mirror env setup
├── envs/
│   ├── libero_env.py       # Cross-platform EGL/GLFW wrapper with heavy visual & geometric OOD perturbations
│   └── parallel_sampler.py # 4-worker spawn-safe MuJoCo EGL rollout collector & cross-arch teacher intervention
├── data/
│   ├── open_source_demos.py# Selective PyArrow streaming of HuggingFaceVLA/libero demos & q01/q99 stats
│   ├── returns.py          # Normalized returns, 201-bin HL-Gauss, N-step advantages & non-negative thresholding
│   ├── schema.py           # Parquet + JPEG (q=92) + float16 cached VLM feature storage contract
│   └── dataset.py          # Episode-level leakage-free splits & RECAP (task, advantage) balanced sampler
├── models/
│   ├── lora.py             # Dependency-free LoRA (vlm_lora_plus_expert, full weights, warm-start reuse)
│   ├── pi05_adapter.py     # Unified single-pass VLM feature/KV-cache adapter for Pi0.5 & SmolVLA, CFG, FP8
│   └── value_net.py        # Balanced-projection 201-bin distributional value network V_phi & Gate 3 diagnostics
├── algos/
│   ├── recap.py            # 8-bit AdamW + gradient checkpointing + balanced RECAP / Filtered-BC trainer
│   └── feature_dsrl.py     # RLPD (backup_entropy=False) 35-D SAC & test-time Twin-Critic Q-BoN selector
└── eval/
    ├── evaluator.py        # Paired fixed-seed evaluation, noise-scale σ sweeps, Q-BoN & Orin async_rtc latency
    └── stats.py            # 95% Wilson CI, exact/MC paired permutation tests, Holm correction & Condition-Flip
```

---

## Reproduction (Single RTX 4090D · Open-Source Weights & Data)

```bash
# 0. Environment setup (reuses sibling EdgeVLA-Bench venv & HF cache if present)
bash scripts/setup_4090d.sh
pytest -v tests   # 15/15 unit tests

# 1. Stage 0: Verify deadlock-free 4-worker Linux EGL parallelism
python scripts/stage0_egl_smoke.py --suite libero_spatial --task-id 0 --workers 1 4 --episodes 4

# 2. Track A 5-shot cold-start SFT (HuggingFaceVLA/libero + lerobot/pi05_base)
bash scripts/run_track_a_stage1b_4090d.sh

# 3. Track A post-training & paired evaluation (Rollouts -> V_phi -> RECAP-v2 / RLPD DSRL v2)
bash scripts/run_track_a_overnight_4090d.sh
bash scripts/run_track_a_v2_4090d.sh

# 4. Track B edge-degraded recovery (B2-a SmolVLA K=1 + B2-b SmolVLA Heavy + B1 Pi0.5 OOD + Orin 160ms)
bash scripts/run_track_b_4090d.sh

# 5. Track C ablations (noise-scale σ sweep + Q-BoN + CFG sweep + B3 FP8 K=1 + cross-arch intervention)
bash scripts/run_overnight_frontier_4090d.sh

# 6. Regenerate all 4 figures & 2 comparison GIFs from archived local JSON/JSONL logs
python scripts/generate_report_assets.py
```

---

## Related Repositories

- **[EdgeVLA-Bench](https://github.com/shengfeng-cs/EdgeVLA-Bench)**: Cross-paradigm VLA Roofline modeling, module-level mixed-precision quantization, fused-backend profiling, and 1,534-episode MuJoCo edge-deployment benchmark.
- **[RoboWindow](https://github.com/shengfeng-cs/RoboWindow)**: Multimodal training-window anomaly propagation and data quality analysis on DROID for robot imitation learning.
