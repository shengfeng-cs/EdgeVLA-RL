# EdgeVLA-RL Technical Report
**Single-GPU Flow-Matching VLA Post-Training, Test-Time Critic Scaling (`Q-BoN`), and Edge-Degraded Recovery**

> **Hardware**: Single Cloud NVIDIA RTX 4090D (24 GB VRAM) + Local Windows RTX 4060 (8 GB)  
> **Data & Weights**: **100% Open-Source Only** (`lerobot/pi05_base`, `HuggingFaceVLA/libero`, `lerobot/pi05_libero_finetuned`, `lerobot/smolvla_libero`)  
> **Runtime Stack**: LeRobot 0.4.4 · PyTorch 2.12 + CUDA 13 + Triton 3.7 · MuJoCo 3.3.7 (Linux EGL) · Built directly atop [`EdgeVLA-Bench`](https://github.com/shengfeng-cs/EdgeVLA-Bench)

---

## Executive Summary

Post-training Vision-Language-Action (VLA) models with reinforcement learning is notoriously compute-heavy: standard $\pi^*_{0.6}$ / RECAP pipelines fine-tune multi-billion parameter backbones over multi-GPU clusters, while naive latent-noise RL (DSRL) suffers from high-dimensional noise spaces ($50 \times 32 = 1{,}600$ dims), entropy-backup instabilities, and unmeasured inference-time confounders.

In **EdgeVLA-RL**, we design, diagnose, and rigorously evaluate single-GPU post-training paradigms for Flow-Matching VLAs ($\pi_{0.5}$-3.5B and SmolVLA-450M) across **3,000+ closed-loop MuJoCo episodes** spanning low-shot LIBERO-Spatial adaptation (**Track A**), edge-degraded LIBERO-Long recovery (**Track B / B3**), and frontier test-time / cross-architecture ablations (**Track C**). Every claim is evaluated on matched paired `(task_id, seed)` episodes with **95% Wilson score confidence intervals** and **Holm-Bonferroni paired permutation tests**.

### Seven Core Empirical Discoveries

1. **The Zero-Noise Confounder & Non-Monotonic Flow-Matching Temperature Law**
   - On 5-shot cold-start $\pi_{0.5}$-3.5B (`libero_spatial`, 30 eps/group), simply replacing default Gaussian initial noise $x_1 \sim \mathcal{N}(0, I)$ with deterministic $x_1 = 0$ boosts `K=10` SR from **33.3% → 73.3%** (**+40.0%, `p_Holm = 0.0258`**) and slashes trajectory Jerk by **-52.3%** (`0.2255 → 0.1075`) at **zero training cost**.
   - Sweeping initial noise temperature $\sigma \in \{0.00, 0.25, 0.50, 0.75, 1.00\}$ at `K=3` reveals a sharp **non-monotonic phase transition**: $\sigma=0.00$ (`63.3%`) suffers deterministic mode lock, $\sigma=1.00$ (`46.7%`) suffers tail variance, while **$\sigma=0.25$ hits 83.3% (25/30)** with `T2 = 10/10` and fastest completion (`92.0` steps).
   - **Methodological takeaway**: Every DSRL / latent-steering VLA study *must* include the $x_1 = 0$ and tuned-$\sigma$ baselines; otherwise, inference-time noise variance reduction can be misattributed as a +40% RL gain.

2. **RLPD Critic Entropy-Backup Fix Eliminates 35-D Continuous SAC Q-Explosion**
   - Standard SAC with `backup_entropy=True` over a 35-dim continuous latent noise subspace (`5 × 7`) injects $\approx +2.9$ entropy bonus per step, driving critic $Q$ to **`213.1`** (vs. true return $\le 1.0$), inverting early-completion incentives and yielding **`+0.0%`** over $x_1=0$.
   - Switching to **RLPD (`backup_entropy=False`, scaled terminal rewards `+10 / -2 / -0.1`, capped $\alpha \le 0.02$)** stabilizes $Q \in [2.8, 8.6]$, drives online rolling-20 SR to **85.0%**, and yields **`76.7%` (23/30)** closed-loop SR at `K=3` (**+30.0% over `randn`**, **+13.3% net RL gain above `x_1=0`**) with only **+9 MB VRAM** and **31 min** training.

3. **Test-Time Critic-Guided `Q-BoN (N=64)` Universally Beats the SAC Actor (+3.2% to +10.0%)**
   - Reusing the exact single-pass VLM prefix embedding and KV cache (`0` extra VLM passes, `0` extra denoising passes), evaluating 64 candidate latent vectors in one batched **0.2 ms** Twin-Critic MLP pass (`qbon_pure_n64`) achieves an all-time benchmark high of **`86.7%` (26/30, `[70.3%, 94.7%]`)** on Track A (`T0: 9/10, T1: 9/10, T2: 8/10`) — beating `randn` by **+40.0%**, `x_1=0` by **+23.3%**, the SAC Actor by **+10.0%**, and even optimal $\sigma=0.25$ (`83.3%`).
   - Across **3 out of 3 independent benchmarks** (Track A `K=3`, Hybrid `RECAP+DSRL`, and Track B3 `FP8+K=1`), `Q-BoN (N=64)` consistently outperforms the distilled SAC Actor by **+3.2% to +10.0%**.

4. **The ODE-Step Coupling Law in Latent Steering**
   - The exact same `Feature-DSRL v2` checkpoint achieves **`76.7%`** under its trained `K=3` Euler ODE map $\Phi_3(z, o_t)$, yet drops to **`53.3%` (-23.4%)** when mismatched to `K=10` ($\Phi_{10}$). Latent steering vectors are tightly coupled to the discrete ODE integrator and must match $K$ across training and deployment.

5. **Extreme Edge Compression Recovery (`Native FP8 + K=1 + Q-BoN` Beats Uncompressed BF16 `K=3`)**
   - On long-horizon `libero_10` under combined **Heavy Visual + Geometric OOD (`init_noise=0.03`, tasks `[0, 4, 6, 9]`, 32 eps/group)**:
     - Compressing $\pi_{0.5}$-3.5B to **Native Ada FP8 (`torchao_fp8_all`) + Single-Step `K=1`** cuts Peak VRAM by **-36%** (`6,777 → 4,341 MB`, fitting easily on 8 GB edge GPUs) with **3× fewer denoising steps**.
     - Pairing `FP8 + K=1` with `Feature-DSRL v2 + Q-BoN (N=64)` reaches **`68.8%` (22/32)** — outperforming the **uncompressed BF16 `K=3` baseline (`59.4%`) by +9.4%** and BF16 `K=3` DSRL (`62.5%`) by **+6.3%**.
   - Under **Zero-Shot Transfer to AGX Orin 160ms Edge Latency + `async_rtc`**, `Feature-DSRL v2` widens its lead from `+3.1%` to **`+6.2%`** (`56.2%` vs `50.0%` for both `randn` and `x_1=0`) while achieving the lowest Jerk (**`0.0269`, -21.1%**).

6. **RECAP Single-GPU Mechanics: Class Balancing, CFG Sweet Spot, and Filtered-BC Inversion**
   - Unbalanced RECAP suffers severe failure-length dilution (280-step timeouts vs 100-step successes = 74% failure frames) and negative Task-0 thresholds (`-0.089`), collapsing to `13.3%`.
   - Enforcing `min_threshold=0.0`, `(task, advantage)` stratified 50/50 sampling, and warm-starting (`RECAP-v2`) restores SR to **`70.0%`** (beating `Filtered-BC x_1=0` at `60.0%`, which suffers clean-mode pollution from noisy self-rollouts) and achieves the lowest overall Track A Jerk (**`0.0701`**).
   - Sweeping Classifier-Free Guidance $\beta \in \{1.0, 1.25, 1.5, 2.0\}$ locates the sweet spot at **$\beta = 1.25$** (`pos 70.0% vs neg 63.3%`, **+6.7% Condition-Flip PASS** without SR loss), while $\beta=2.0$ yields **+20.0% Condition-Flip** across all 3 tasks at double VRAM (`14.5 GB`).

7. **Cross-Capacity & Frozen-Vision Boundary (`SmolVLA-450M` & Cross-Arch Teacher Intervention)**
   - On tiny frozen `SmolVLA-450M` (`901 MB`), $x_1=0$ eliminates the `EdgeVLA-Bench` `K=1` Jerk cliff (**-56.5%**, `0.1385 → 0.0602`) and Heavy-OOD Jerk (**-36.5%**), while frozen-backbone DSRL hits the perception ceiling (`56.7%`).
   - Full-weight ViT+VLM+Expert RECAP (`403M` trainable) passes native **$\beta=1.0$ Condition-Flip (+6.7%)** and cuts Jerk by **-70.5%** (`0.0431`), while exposing a vital intervention insight: purely spatial EEF-stall triggers fired on only `322 / 48,684` frames (`0.66%`) because visually corrupted policies keep moving off-target rather than freezing — motivating **value-drop ($V_\phi$-drop) intervention triggers** (`V_phi` reached **`terminal_roc_auc = 1.0000`** on SmolVLA features!).

---

## 1. Track A — Controlled Post-Training & Test-Time Scaling ($\pi_{0.5}$-3.5B on `libero_spatial`)

### 1.1 Experimental Setup (100% Open-Source Cold-Start)
- **Base Model**: `lerobot/pi05_base` (remapped to LIBERO 8D state / 7D action / 2-cam+1-empty BF16 contract).
- **Cold-Start Data ($D_0$)**: Strictly 5 demos/task (`15` episodes, `1,693` frames) selectively streamed via PyArrow from `HuggingFaceVLA/libero` (tasks 0, 1, 2) + full 1,693-episode `q01/q99` normalization stats.
- **Stage 1b Cold-Start SFT**: `vlm_lora_plus_expert` (`72` VLM LoRA layers + `208` Action Expert tensors = `433.8M / 3.62B = 11.98%` trainable), `AdamW8bit`, gradient checkpointing, `micro_batch=8 × grad_accum=2`, `lr=6e-5`, `1,200` steps (`11.80 GB` peak VRAM, `0.32 step/s`). Locked Gate 1 scan: **50.0% mean SR** (`T0: 10%`, `T1: 80%`, `T2: 60%`).
- **Stage 2 Rollout Pool**: 4-worker spawn-safe EGL collection (`450` autonomous rollouts + `15` $D_0$ demos = **`465` episodes / `88,023` frames**, `49.9%` SR: `T0 26.7%, T1 62.7%, T2 55.3%`), storing JPEG q=92 frames + cached 2048-d float16 VLM prefix features.

### 1.2 Flow-Matching Noise-Temperature Law & Test-Time `Q-BoN` (`K=3`, 30 eps/group)

![Flow-Matching Noise Temperature Scaling Law and Full Track A Ladder](assets/fig_01_noise_temp_and_qbon.png)

| Method (`libero_spatial`, `K=3`, 30 eps/group) | Initial Noise Strategy | SR (n/N) | 95% Wilson CI | ΔSR vs `σ=0` / `σ=1` | Per-Task (T0 / T1 / T2) | Mean Steps (Succ) | Mean Jerk ↓ | Peak VRAM |
|---|---|---:|---:|---:|---|---:|---:|---:|
| `sigma_1.00_randn` | Standard $\mathcal{N}(0, I)$ | 46.7% (14/30) | [30.2%, 63.9%] | -16.7% / — | `1/10` `7/10` `6/10` | 98.7 | 0.2073 | 7,293 MB |
| `sigma_0.75` | Scaled $\mathcal{N}(0, 0.75^2 I)$ | 66.7% (20/30) | [48.8%, 80.8%] | +3.3% / +20.0% | `5/10` `9/10` `6/10` | 111.9 | 0.1921 | 7,302 MB |
| `sigma_0.50` | Scaled $\mathcal{N}(0, 0.50^2 I)$ | 56.7% (17/30) | [39.2%, 72.6%] | -6.7% / +10.0% | `5/10` `7/10` `5/10` | 100.4 | 0.1972 | 7,302 MB |
| **`sigma_0.25`** | **Scaled $\mathcal{N}(0, 0.25^2 I)$ (zero train)** | **83.3%** (25/30) | [66.4%, 92.7%] | +20.0% / +36.6% | `8/10` `7/10` **`10/10`** | **92.0** | 0.1326 | 7,302 MB |
| `sigma_0.00_zero` | Deterministic $x_1 = 0$ (zero train) | 63.3% (19/30) | [45.5%, 78.1%] | — / +16.6% | `8/10` `5/10` `6/10` | 97.8 | **0.1226** | 7,293 MB |
| `dsrl_v2_actor` | RLPD Feature-DSRL v2 Actor (31 min) | 76.7% (23/30) | [59.1%, 88.2%] | +13.3% / +30.0% | `7/10` `7/10` `9/10` | 103.6 | 0.1620 | 7,302 MB |
| `qbon_hybrid_n64` | Critic Search (actor-centered + prior) | 70.0% (21/30) | [52.1%, 83.3%] | +6.7% / +23.3% | `5/10` `7/10` `9/10` | 94.1 | 0.1647 | 7,302 MB |
| **`qbon_pure_n64`** | **Pure Twin-Critic `Best-of-64` (+0.2 ms)** | **86.7%** (26/30) | **[70.3%, 94.7%]** | **+23.3% / +40.0%** | **`9/10` `9/10` `8/10`** | 101.5 | 0.1359 | **7,302 MB** |

![Track A Paired Comparison: Base randn vs Q-BoN N=64](assets/demo_01_track_a_qbon_vs_base.gif)

### 1.3 RLPD Stabilization & Universal Critic `Q-BoN` Superiority

![RLPD Entropy-Backup Stabilization and Universal Q-BoN Gain](assets/fig_02_rlpd_fix_and_qbon_universality.png)

- **Why Vanilla SAC Failed in 35-D Latent Space (Round 1)**: With `backup_entropy=True`, `target_entropy = -17.5`, and `alpha = 0.0965`, the term $-\alpha \log \pi(z \mid s)$ added $\approx +2.9$ pseudo-reward per chunk — making a 28-chunk timeout more rewarding than a 10-chunk success (`Q` drifted to `213.1`, netting `+0.0%` over $x_1 = 0$).
- **Why RLPD Fixed It (Round 2)**: Setting `backup_entropy=False`, rescaling returns (`+10` success / `-2` timeout / `-0.1` step, $\gamma=0.96$), and capping $\alpha \le 0.02$ kept $Q \in [2.8, 8.6]$ and raised online rolling-20 SR to **85.0%**.
- **Why `Q-BoN (N=64)` Beats the Distilled Actor on 3/3 Benchmarks**: Single-mode Gaussian actors smooth over multi-modal high-value pockets in the 35-dim noise space; scoring 64 fresh candidates directly through the Twin LayerNorm Critic takes only **0.2 ms** on GPU (reusing the cached VLM prefix and executing `denoise_from_cache` only once), improving Track A (`76.7% → 86.7%`), Hybrid `RECAP+DSRL` (`56.7% → 66.7%`), and Track B3 `FP8+K=1` (`65.6% → 68.8%`).

### 1.4 RECAP-v2 Diagnosis, Filtered-BC Inversion & CFG Curve (`K=10`)

![RECAP-v2 CFG Sweep and Condition-Flip Evolution](assets/fig_04_recap_cfg_and_condflip.png)

| Group (`libero_spatial`, `K=10`, 30 eps/group) | Regime | SR (n/N) | 95% Wilson CI | Per-Task (T0 / T1 / T2) | Mean Jerk ↓ | Peak VRAM |
|---|---|---:|---:|---|---:|---:|
| `base_sft` | `randn` | 33.3% (10/30) | [19.2%, 51.2%] | `0/10` `6/10` `4/10` | 0.2255 | 7,293 MB |
| `filtered_bc` | `randn` | 53.3% (16/30) | [36.1%, 69.8%] | `4/10` `7/10` `5/10` | 0.2569 | 7,293 MB |
| `recap_auto_v1` (unbalanced, 0.27 ep) | `randn` | 13.3%–16.7% | [5.3%, 33.6%] | Collapsed (`T0` neg thresh `-0.089`) | 0.2550 | 7,293 MB |
| `base_sft_zero_noise` | `x_1=0` | **73.3%** (22/30) | [55.5%, 85.8%] | `5/10` `8/10` `9/10` | 0.1075 | 7,293 MB |
| `filtered_bc_zero_noise` | `x_1=0` | 60.0% (18/30) | [42.3%, 75.4%] | `5/10` `5/10` `8/10` | 0.1139 | 7,293 MB |
| `recap_v2_zero_uncond` ($\beta=1.0$) | `x_1=0` | 66.7% (20/30) | [48.8%, 80.8%] | `1/10` `9/10` `10/10` | **0.0701** | 7,293 MB |
| `recap_v2_zero_pos` / `neg` ($\beta=1.0$) | `x_1=0` | 70.0% / 73.3% | [52.1%, 83.3%] | Pos `T0: 8/10` (highest T0!) | 0.0969 | 7,293 MB |
| **`recap_v2_cfg1.25_pos` / `neg`** | **`x_1=0`, CFG 1.25** | **70.0% / 63.3%** | **[52.1%, 83.3%]** | **`+6.7%` Cond-Flip PASS** (`T0: 8/10`) | 0.0954 | 14,454 MB |
| `recap_v2_cfg2.00_pos` / `neg` | `x_1=0`, CFG 2.00 | 60.0% / 40.0% | [42.3%, 75.4%] | **`+20.0%` Cond-Flip PASS** (all 3 tasks!) | 0.1280 | 14,463 MB |

- **Value Network Gate 3 ($V_\phi$)**: Balanced VLM (`2048→256`) + proprio (`8→64`) projection raised held-out episode Spearman correlation from `0.589 → 0.642` with **`terminal_roc_auc = 0.9944`** (and `1.0000` on Exp 5 SmolVLA features).
- **Filtered-BC Inversion**: Self-generated noisy rollouts reduce `randn` variance (`33.3% → 53.3%`) but pollute the clean expert $x_1 = 0$ mode (`73.3% → 60.0%`). RECAP-v2 retains `70.0%` at lower Jerk (`0.070–0.097`).

---

## 2. Track B & Track B3 — Edge-Degraded VLA Recovery (`libero_10` Long-Horizon)

![Track B Edge-Degraded Recovery across Pi0.5-3.5B and SmolVLA-450M](assets/fig_03_track_b_edge_recovery.png)

### 2.1 $\pi_{0.5}$-3.5B Under Combined Heavy Visual + Geometric OOD, Orin 160ms Latency, and Native FP8 `K=1`
Locked from full 10-task prescan (`tasks [0, 4, 6, 9]`, `heavy` visual perturbation + `init_state_noise_std = 0.03`, 32 matched episodes/group):

| Scenario | Model & Edge Constraints | `Base (randn)` | `Base (x_1=0)` | `Feature-DSRL v2` | **`DSRL + Q-BoN (N=64)`** | Key Edge Win |
|---|---|---:|---:|---:|---:|---|
| **B1** | BF16 `K=3` (`6.78 GB`) | 59.4% (281.8 steps) | 59.4% (275.8 steps) | **62.5%** (**255.8 steps**) | — | **+3.1% SR, -9.2% steps** (`+9 MB`) |
| **B1-Orin160** | Zero-shot `+160ms async_rtc` (`6.78 GB`) | 50.0% (`Jerk 0.0341`) | 50.0% (`Jerk 0.0275`) | **56.2%** (**`Jerk 0.0269`**) | — | **+6.2% SR, -21.1% Jerk**, `3.0` stalls |
| **B3 (FP8+K=1)** | **Native Ada FP8 + `K=1` (`4.34 GB`, -36% VRAM)** | 62.5% (20/32) | 65.6% (`Jerk 0.0968`) | 65.6% (21/32) | **68.8%** (22/32) | **+9.4% above BF16 `K=3` Base at 4.34 GB & 3× faster!** |

![Track B3 Native FP8 K=1 Heavy+Geom OOD Comparison](assets/demo_02_track_b3_fp8_k1_qbon.gif)

### 2.2 Lightweight `SmolVLA-450M` (`901 MB` VRAM) & Cross-Arch `Pi0.5 → SmolVLA` Teacher-Interv
Evaluated on `libero_10` tasks `0..4` (30 matched episodes/group):

| Scenario | Method | SR (n/N) | 95% Wilson CI | Mean Jerk ↓ | Peak VRAM | Key Insight |
|---|---|---:|---:|---:|---:|---|
| **B2-a (`K=1`)** | `randn` / `x_1=0` / `DSRL v2` | 73.3% / 70.0% / 70.0% | [52.1%, 83.3%] | `0.1385` → **`0.0602` (-56.5%)** | 895–901 MB | $x_1=0$ cures `K=1` Jerk cliff at zero cost |
| **B2-b (`Heavy`, `K=3`)** | `randn` / `x_1=0` / `Frozen DSRL` | 53.3% / **56.7%** / **56.7%** | [39.2%, 72.6%] | `0.1459` → `0.0927` (-36.5%) | 895–901 MB | Frozen 450M vision encoder caps latent RL |
| **Exp 5 (`Heavy`, `K=3`)** | `Pi0.5 → SmolVLA` + `VLM-LoRA RECAP` | 50.0% (15/30) | [33.1%, 66.8%] | `0.0450` (-69.2%) | 905 MB | Stall-only trigger intervened on only 0.66% frames |
| **Exp 5 (`Heavy`, `K=3`)** | `Pi0.5 → SmolVLA` + `Full-ViT RECAP` | **50.0% pos** vs 43.3% neg | [33.1%, 66.8%] | **`0.0431` (-70.5%)** | 895 MB | **Native $\beta=1.0$ Cond-Flip PASS (+6.7%)**, `T3` 2× (`2/6→4/6`) |

---

## 3. Practical Single-GPU Prescription (Decision Guide)

| Deployment Bottleneck | Recommended Method | Compute & VRAM Cost | Verified Gain |
|---|---|---|---|
| **Zero-budget inference upgrade** (low-shot / `K=1` jitter) | Tune flow-matching initial noise $\sigma \in [0.0, 0.25]$ | **0 min, 0 MB** | Up to **+36.6% SR** (`46.7%→83.3%`) & **-56.5% Jerk** |
| **Single-GPU 24 GB post-training** (action-variance / OOD / edge compression) | **RLPD VLM-Feature DSRL v2 + Test-Time `Q-BoN (N=64)`** (match $K$!) | **~30–55 min, +9 MB VRAM, +0.2 ms** | **`86.7%`** Track A (`+40%` vs `randn`, `+23.3%` vs `x_1=0`); **`68.8%`** FP8 `K=1` (`4.34 GB`) |
| **Weight-updating preference / smoothness alignment** | **Balanced RECAP-v2** (`min_threshold=0.0`, $\beta=1.25$ or Full-ViT unfreeze) + **$V_\phi$-drop intervention** | **~15–80 min, 8–12 GB train VRAM** | Lowest Jerk (**`0.043–0.070`**, `-70.5%`), Condition-Flip PASS |

---

## 4. Reproducibility & Artifact Inventory

All scripts, configs, and 15/15 unit tests (`pytest -v tests`) are open-sourced at [`github.com/shengfeng-cs/EdgeVLA-RL`](https://github.com/shengfeng-cs/EdgeVLA-RL):
- Track A v1/v2 pipelines: [`scripts/run_track_a_overnight_4090d.sh`](../scripts/run_track_a_overnight_4090d.sh), [`scripts/run_track_a_v2_4090d.sh`](../scripts/run_track_a_v2_4090d.sh)
- Track B (`B2-a + B2-b + B1 + Orin160`): [`scripts/run_track_b_4090d.sh`](../scripts/run_track_b_4090d.sh)
- Track C 5-Pillar Frontier Suite (`Exp 1–5`): [`scripts/run_overnight_frontier_4090d.sh`](../scripts/run_overnight_frontier_4090d.sh)
- Asset generator (reproduces all 4 figures & 2 GIFs directly from raw JSON/JSONL logs): [`scripts/generate_report_assets.py`](../scripts/generate_report_assets.py)
