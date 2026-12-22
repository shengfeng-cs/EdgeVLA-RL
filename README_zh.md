# EdgeVLA-RL

[English](README.md) | **简体中文**

[![Python 3.10-3.12](https://img.shields.io/badge/Python-3.10%20%7C%203.12-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch 2.8 / 2.12](https://img.shields.io/badge/PyTorch-2.8%20%7C%202.12-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![MuJoCo 3.3](https://img.shields.io/badge/MuJoCo-3.3-0F766E)](https://mujoco.org/)
[![Unit Tests](https://img.shields.io/badge/Unit%20Tests-15%2F15%20Passing-059669)](tests/)

**单卡 RTX 4090D (24 GB) 条件下的流匹配 VLA 后训练（RECAP / RLPD-DSRL）、测试时 Critic 选择（`Q-BoN`）与端侧退化恢复研究代码库**  
*Single-GPU Post-Training, Test-Time Critic Selection, and Edge-Degraded Recovery for Flow-Matching VLAs*

本项目基于 [`EdgeVLA-Bench`](https://github.com/shengfeng-cs/EdgeVLA-Bench) 的 Linux EGL + MuJoCo + LeRobot 0.4.4 运行环境构建，全部实验仅使用开源权重与开源数据集（`lerobot/pi05_base`、`HuggingFaceVLA/libero`、`lerobot/pi05_libero_finetuned`、`lerobot/smolvla_libero`）。在单卡 RTX 4090D (24 GB) 上累计完成 **3,680 局 MuJoCo 闭环仿真**，其中包含 **54 组 / 1,640 局** 固定 `(task_id, seed)` 配对评测（报告 95% Wilson 置信区间与 Holm-Bonferroni 配对置换检验）以及 **2,040 局** 在线强化学习与轨迹采集。

---

## 主要实验观察

以下结论均基于固定种子配对评测得到（Track A：`libero_spatial` 3 任务 × 10 局 = 30 局/组；Track B / B3：`libero_10` 4 任务 × 8 局 = 32 局/组；SmolVLA：`libero_10` 5 任务 × 6 局 = 30 局/组）：

| 主题 | 主要观察与量化结果 |
|---|---|
| **1. 零噪声混杂因子与初始噪声尺度敏感性** | 在 5-shot 冷启动 $\pi_{0.5}$ (`K=10`) 上，仅将推理初始噪声 $x_1$ 从 $\mathcal{N}(0, I)$ 置为 $x_1 = 0$（无需任何训练），闭环成功率即由 `33.3%` (10/30) 升至 `73.3%` (22/30，ΔSR `+40.0%`，`p_Holm = 0.0258`)，轨迹 Jerk 降低 `52.3%`（`0.2255 → 0.1075`）。在 `K=3` 下扫描初始噪声标准差 $\sigma \in \{1.00, 0.75, 0.50, 0.25, 0.00\}$ 呈现非单调变化（`46.7% → 66.7% → 56.7% → 83.3% → 63.3%`），说明潜空间 RL 评测必须包含 $x_1 = 0$ 与调优 $\sigma$ 对照组。 |
| **2. 35 维潜空间 SAC 熵回传问题与 RLPD 稳定化** | 在 35 维（`5 × 7`）潜噪声空间中使用默认 `backup_entropy=True` 的 SAC 时，每步熵奖励叠加使 Critic 估值发散至 `213.1`（远高于 `[0, 1]` 真实回报），削弱早停激励，最终相对 $x_1 = 0$ 增益为 `+0.0%`。改用 RLPD 配置（`backup_entropy=False`、终局缩放回报 `+10 / -2 / -0.1`、$\alpha \le 0.02$）后，Critic 稳定在 `[2.8, 8.6]`，单卡约 31 分钟训练（额外显存约 `+9 MB`）使 `K=3` 闭环成功率达到 `76.7%`（23/30，较 `randn` `+30.0%`，较 $x_1 = 0$ `+13.3%`）。 |
| **3. 测试时 Critic 选择（`Q-BoN`, `N=64`）** | 复用单次前向得到的 VLM 特征与 KV Cache（不增加 VLM 前向与 ODE 去噪次数，单步批量打分开销约 `+0.2 ms`，显存 `+9 MB`），在 Track A (`K=3`) 上达到 `86.7%`（26/30，95% CI `[70.3%, 94.7%]`）。在全部 3 组独立设置（Track A `K=3`、Hybrid `RECAP+DSRL`、Track B3 `FP8+K=1`）中，`Q-BoN (N=64)` 均高于对应的蒸馏 SAC Actor（增幅 `+3.2% ~ +10.0%`）。 |
| **4. 潜空间策略的 ODE 步数耦合性** | 在 `K=3` 下训练得到的 `Feature-DSRL v2` 检查点在匹配步数 `K=3` 下为 `76.7%`，但直接用于 `K=10` 去噪时降至 `53.3%`（`-23.4%`）。潜空间噪声映射与离散 ODE 积分步数紧密耦合，训练与部署需保持步数一致。 |
| **5. 端侧量化、单步去噪与延迟注入场景** | 在 `libero_10` 视觉+几何组合 OOD（`heavy` 图像扰动 + `init_state_noise_std=0.03`）下：<br>· **B1 (`BF16 K=3`, `6.78 GB`)**：`Feature-DSRL v2` 达到 `62.5%`（20/32，步数 `-9.2%`），对比 `randn` 与 $x_1 = 0$ 均为 `59.4%`。<br>· **B1-Orin160（零样本叠加 `160ms` 延迟与 `async_rtc`）**：`Feature-DSRL v2` 为 `56.2%`（18/32，Jerk `0.0269`，`-21.1%`），高于两个基线的 `50.0%`。<br>· **B3（原生 Ada FP8 + 单步 `K=1`，峰值显存 `4.34 GB`，较 BF16 降 `36%`）**：`DSRL + Q-BoN (N=64)` 达到 `68.8%`（22/32），高于同条件 `randn`（`62.5%`）、$x_1 = 0$（`65.6%`）以及未压缩 `BF16 K=3` 基线（`59.4%`）。 |
| **6. 单卡 RECAP 训练稳定性、CFG 引导与 Filtered-BC 对比** | 未均衡的 RECAP 因超时失败轨迹长度约为成功轨迹的 3 倍且任务 0 阈值为负（`-0.089`），训练后退化至 `13.3%–16.7%`。引入非负阈值 `min_threshold=0.0`、`(task, advantage)` 50/50 均衡采样与热启动后，`RECAP-v2` 恢复至 `70.0%`（`x_1=0`，无条件模式 Jerk `0.0701`），高于在 `x_1=0` 下受噪声自采数据影响而下降的 `Filtered-BC`（`60.0%`）。CFG 扫描显示 $\beta = 1.25$ 可在保持 `70.0%` 成功率的同时通过 Condition-Flip 检验（`+6.7%`）；$\beta = 2.0$ 进一步放大正负条件差异至 `+20.0%`（显存约 `14.5 GB`）。 |
| **7. 轻量模型（`SmolVLA-450M`）与冻结视觉边界** | 在 `SmolVLA-450M`（峰值显存约 `901 MB`）上，$x_1 = 0$ 可将 `K=1` 轨迹 Jerk 降低 `56.5%`（`0.1385 → 0.0602`）；在 `heavy` 视觉扰动下，冻结视觉主干的 DSRL 停留在 `56.7%`（与 $x_1 = 0$ 持平）。跨架构 `Pi0.5 → SmolVLA` 接管实验中，全解冻 ViT+VLM+Expert 的 RECAP 在原生 $\beta = 1.0$ 下通过 Condition-Flip（`50.0% vs 43.3%`, `+6.7%`）并将 Jerk 降低 `70.5%`（`0.0431`），同时日志表明纯空间末端停滞规则仅触发了 `0.66%`（`322 / 48,684`）帧，说明视觉 OOD 接管更依赖价值估计信号（$V_\phi$ 在 SmolVLA 特征上的 `terminal_roc_auc = 1.0000`）。 |

---

## 实验结果与可视化

### 1. 初始噪声尺度扫描与测试时 `Q-BoN` 对比（Track A, `K=3`）
![Flow-Matching Noise-Temperature Sensitivity and Track A Comparison](docs/assets/fig_01_noise_temp_and_qbon.png)

![Track A Paired Replay: Base K=3 randn vs Test-Time Q-BoN N=64](docs/assets/demo_01_track_a_qbon_vs_base.gif)

### 2. RLPD 熵回传消融与 `Q-BoN (N=64)` 跨设置对比
![RLPD Entropy-Backup Ablation and Q-BoN Comparison across Settings](docs/assets/fig_02_rlpd_fix_and_qbon_universality.png)

### 3. 端侧压缩（`FP8 + K=1`）、延迟注入（`160ms async_rtc`）与轻量模型退化恢复
![Track B Edge-Degraded Recovery across Pi0.5 and SmolVLA](docs/assets/fig_03_track_b_edge_recovery.png)

![Track B3 Native FP8 K=1 Heavy+Geom OOD Paired Replay](docs/assets/demo_02_track_b3_fp8_k1_qbon.gif)

### 4. RECAP-v2 的 CFG 引导系数扫描与 Condition-Flip 检验
![RECAP-v2 CFG Guidance Sweep and Condition-Flip Sanity Checks](docs/assets/fig_04_recap_cfg_and_condflip.png)

> 完整实验配置、全部 54 组 95% Wilson CI 统计表与逐任务拆解见技术报告：[`docs/EDGE_VLA_RL_REPORT.md`](docs/EDGE_VLA_RL_REPORT.md)。

---

## 实验范围与局限性

为便于客观看待上述结果，以下列出当前实验的边界条件：

1. **样本规模与统计显著性**：受限于单卡仿真时长，配对评测规模为每组 `30` 局（`libero_spatial` 3 任务 × 10 种子）或 `32` 局（`libero_10` 4 任务 × 8 种子）。大幅变化（如 `K=10` 下 `randn` 与 $x_1=0$ 的 `+40.0%` 差异，`p_Holm = 0.0258`）在多重检验校正后显著；而 `+3.1% ~ +10.0%` 的中等增幅在当前样本量下 95% Wilson 置信区间存在重叠，建议作为方向性实证参考，而非跨套件普适定论。
2. **任务覆盖面**：实验集中在 `libero_spatial`（3 个 5-shot 冷启动任务）与 `libero_10`（4–5 个长时域任务），尚未在完整 LIBERO 40 任务套件或其他仿真器/具身平台上验证。
3. **仿真假设与真机差距**：160ms 延迟与 `async_rtc` 调度基于 MuJoCo 闭环仿真器实现，视觉与几何扰动均为合成退化，未包含真实相机的光学畸变、执行器非线性与物理接触延迟。
4. **已知失败与边界条件**：代码与报告保留了标准 SAC 熵回传 Q 估值发散、非均衡 RECAP 失败帧稀释、潜空间策略跨 ODE 步数不兼容、冻结视觉编码器在重度图像退化下的上限，以及纯末端停滞检测在视觉 OOD 中触发率过低（`0.66%`）等负面结果。

---

## 代码结构

```text
edgevla_rl/
├── runtime_env.py          # 缓存路径隔离、复用 sibling EdgeVLA-Bench HF 缓存及镜像环境变量配置
├── envs/
│   ├── libero_env.py       # 跨平台 EGL/GLFW 封装，支持重度视觉扰动与几何 init_state_noise_std OOD
│   └── parallel_sampler.py # 4-worker spawn 安全 MuJoCo EGL 并行采样与跨架构 Teacher 接管
├── data/
│   ├── open_source_demos.py# 基于 PyArrow 按需拉取 HuggingFaceVLA/libero 演示与 q01/q99 统计量
│   ├── returns.py          # 归一化回报、201-bin HL-Gauss、N-step 优势估计与非负阈值二值化
│   ├── schema.py           # Parquet + JPEG (q=92) + float16 VLM 缓存特征存储契约
│   └── dataset.py          # Episode 级防泄漏划分与 RECAP (task, advantage) 均衡采样数据集
├── models/
│   ├── lora.py             # 独立 LoRA 实现（支持 vlm_lora_plus_expert、全参数及热启动复用）
│   ├── pi05_adapter.py     # Pi0.5 / SmolVLA 统一单遍特征与 KV Cache 接口、CUDA Graph 安全 CFG 与 FP8
│   └── value_net.py        # 平衡投影 201-bin 分布价值网络 V_phi 与 Gate 3 (Spearman / ROC-AUC) 验证
├── algos/
│   ├── recap.py            # 8-bit AdamW + 梯度检查点 + WeightedRandomSampler 均衡 RECAP / Filtered-BC
│   └── feature_dsrl.py     # RLPD (backup_entropy=False) 35 维 SAC 与测试时 Critic Q-BoN 选择
└── eval/
    ├── evaluator.py        # 固定种子配对评测、噪声尺度 σ 扫描、Q-BoN 与 Orin 延迟 async_rtc 调度集成
    └── stats.py            # 95% Wilson CI、精确/蒙特卡洛配对置换检验、Holm 校正与 Condition-Flip 检验
```

---

## 复现流程（单卡 RTX 4090D · 开源权重与数据）

```bash
# 0. 环境初始化（默认检测并复用同级目录 EdgeVLA-Bench 的虚拟环境与 HF 缓存）
bash scripts/setup_4090d.sh
pytest -v tests   # 15/15 单元测试

# 1. Stage 0: 验证 4-worker Linux EGL 并发无死锁
python scripts/stage0_egl_smoke.py --suite libero_spatial --task-id 0 --workers 1 4 --episodes 4

# 2. Track A 5-shot 冷启动 SFT (HuggingFaceVLA/libero + lerobot/pi05_base)
bash scripts/run_track_a_stage1b_4090d.sh

# 3. Track A 后训练与配对评测 (Rollout -> V_phi -> RECAP-v2 / RLPD DSRL v2 -> 双基线评测)
bash scripts/run_track_a_overnight_4090d.sh
bash scripts/run_track_a_v2_4090d.sh

# 4. Track B 端侧退化恢复 (B2-a SmolVLA K=1 + B2-b SmolVLA Heavy + B1 Pi0.5 OOD + Orin 160ms)
bash scripts/run_track_b_4090d.sh

# 5. Track C 扩展消融 (噪声温度 σ 扫描 + Q-BoN + CFG 扫描 + B3 FP8 K=1 + 跨架构接管)
bash scripts/run_overnight_frontier_4090d.sh

# 6. 由本地实验日志 JSON/JSONL 重绘全部 4 张图表与 2 组对比 GIF
python scripts/generate_report_assets.py
```

---

## 相关项目

- **[EdgeVLA-Bench](https://github.com/shengfeng-cs/EdgeVLA-Bench)**：面向端侧硬件部署的跨范式 VLA Roofline 建模、混合量化、推理加速与 1,534 局闭环评测框架。
- **[RoboWindow](https://github.com/shengfeng-cs/RoboWindow)**：面向机器人模仿学习的 DROID 多模态训练窗口异常传播与数据质量分析工具。
