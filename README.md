# EdgeVLA-RL

[![Python 3.10-3.12](https://img.shields.io/badge/Python-3.10%20%7C%203.12-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch 2.8 / 2.12](https://img.shields.io/badge/PyTorch-2.8%20%7C%202.12-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![MuJoCo 3.3](https://img.shields.io/badge/MuJoCo-3.3-0F766E)](https://mujoco.org/)
[![Episodes 3,680](https://img.shields.io/badge/MuJoCo%20Episodes-3%2C680-4338CA)](docs/EDGE_VLA_RL_REPORT.md)
[![Peak SR 86.7%](https://img.shields.io/badge/Track%20A%20Q--BoN-86.7%25%20(+40%25)-16A34A)](docs/EDGE_VLA_RL_REPORT.md)
[![FP8 K=1 4.34 GB](https://img.shields.io/badge/FP8%20K%3D1%20Edge-4.34%20GB%20%7C%2068.8%25-DC2626)](docs/EDGE_VLA_RL_REPORT.md)
[![Tests 15/15](https://img.shields.io/badge/Unit%20Tests-15%2F15%20Passed-059669)](tests/)

**单卡 RTX 4090D (24 GB) 流匹配 VLA 后训练（RECAP / RLPD-DSRL）、测试时 Critic 搜索（`Q-BoN`）与端侧压缩退化恢复实验平台**  
*Single-GPU Flow-Matching VLA Post-Training, Test-Time Critic Scaling, and Edge-Degraded Recovery Lab*

基于 [`EdgeVLA-Bench`](https://github.com/shengfeng-cs/EdgeVLA-Bench) 的 Linux EGL + MuJoCo + LeRobot 0.4.4 运行底座构建，**100% 开源数据与开源权重**（`lerobot/pi05_base`、`HuggingFaceVLA/libero`、`lerobot/pi05_libero_finetuned`、`lerobot/smolvla_libero`），累计完成 **3,680 局物理闭环仿真**（含 **54 组 / 1,640 局** 严格配对 95% Wilson CI + Holm-Bonferroni 检验评测与 **2,040 局** 在线 RL / 采样轨迹）。

---

## 核心实证突破（7 条可复现硬核发现）

| 实证维度 | 核心实测结果（单卡 RTX 4090D 24 GB，100% 配对 30–32 eps/组） |
|---|---|
| **1. 测试时 Critic `Q-BoN (N=64)` 全场登顶** | 复用单遍 VLM KV Cache（**0 额外 VLM、0 额外去噪、仅 +0.2 ms / +9 MB 显存**），5-shot $\pi_{0.5}$ (`K=3`) 成功率从 `46.7%` 拉至 **`86.7%` (26/30, `[70.3%, 94.7%]`)**；并在全部 **3/3 独立基准**稳定击败 SAC Actor（`+3.2% ~ +10.0%`）。 |
| **2. 零噪声混杂因子与流匹配温度相变律** | 仅将初始噪声 $x_1$ 从 $\mathcal{N}(0,I)$ 置零即零训练带来 **`+40.0%` 伪增益**（`33.3% → 73.3%`, `p_Holm=0.0258`, Jerk `-52.3%`）；扫出 `K=3` 非单调温度相变曲线，**$\sigma=0.25$ 零训练即达 `83.3%` (25/30)**——确立潜空间 RL 评测的强制对照基线。 |
| **3. RLPD 修复 35 维 SAC 熵爆炸 + ODE 步数耦合律** | 定位标准 SAC 熵回传致 35 维潜空间 $Q$ 飙升至 `213` 反转终局激励；改用 **RLPD (`backup_entropy=False`, $\alpha \le 0.02$)** 将 $Q$ 稳控在 `[2.8, 8.6]`，31 分钟训出 **`76.7%` (+13.3% 超越 $x_1=0$)**；同时实证跨步数错配（`K=3→10`）掉点 **`-23.4%`**。 |
| **4. 极端端侧压缩无损反超（原生 FP8 + `K=1`）** | 将 3.5B $\pi_{0.5}$ 压至 **原生 Ada FP8 + 单步 `K=1`（显存仅 `4.34 GB`，-36% VRAM，3× 提速）** 并叠加 `Q-BoN`，在 `libero_10` Heavy 视觉+几何 OOD 下达 **`68.8%` (22/32)**，**反超未压缩 BF16 `K=3` 基线 (`59.4%`) 达 `+9.4%`**！ |
| **5. 零样本迁移 AGX Orin 160ms + `async_rtc`** | 无需重训，将 `B1 Feature-DSRL v2` 直接叠加 160ms 端侧延迟与 `async_rtc` 调度，领先幅度反而从 `+3.1%` 扩至 **`+6.2%` (`56.2%` vs `50.0%`)**，且取得全场最低 Jerk（**`0.0269`, -21.1%**）。 |
| **6. RECAP 单卡机理、CFG 曲线与 Filtered-BC 反转** | 用 `min_threshold=0.0` + `(任务, 优势)` 50/50 均衡采样治愈失败帧 3× 时长稀释崩塌（`13.3% → 70.0%`，Jerk 最低 `0.0701`）；CFG **$\beta=1.25$** 命中甜点（`+6.7%` Cond-Flip，守住 `70%` SR），$\beta=2.0$ 达 **`+20.0%`**；揭示 Filtered-BC 在 `x_1=0` 下被噪声自采污染反转（`73.3% → 60.0%`）。 |
| **7. 跨架构 `Pi0.5→SmolVLA` 接管与冻结感知边界** | `SmolVLA-450M` (`901 MB`) 上 $x_1=0$ 零成本治好 `K=1` 抖动悬崖（**Jerk `-56.5%`**）；Heavy 视觉退化下冻结 DSRL 触及感知天花板（`56.7%`），全解冻 ViT RECAP 在 **$\beta=1.0$ 即原生通过 Cond-Flip (`+6.7%`) 且 Jerk `-70.5%`**，同时定量证明视觉 OOD 需价值骤降（$V_\phi$ `ROC-AUC=1.000`）而非仅靠空间停滞触发接管。 |

---

## 核心实证图表与闭环对比回放

### 1. 流匹配噪声温度标度律、零噪声混杂因子与 `Q-BoN (86.7%)`
![Flow-Matching Noise-Temperature Law and Complete Track A Ladder](docs/assets/fig_01_noise_temp_and_qbon.png)

![Track A Paired Comparison: Base K=3 randn vs Test-Time Q-BoN N=64](docs/assets/demo_01_track_a_qbon_vs_base.gif)

### 2. RLPD Critic 熵回传修复与 `Q-BoN (N=64)` 跨 3 大基准普遍胜出
![RLPD Entropy-Backup Fix and Universal Q-BoN Gain](docs/assets/fig_02_rlpd_fix_and_qbon_universality.png)

### 3. 端侧压缩与退化恢复：4.34 GB 原生 FP8 `K=1` 反超 BF16 `K=3` & SmolVLA-450M 感知边界
![Track B Edge-Degraded Recovery across Pi0.5 and SmolVLA](docs/assets/fig_03_track_b_edge_recovery.png)

![Track B3 Native FP8 K=1 Heavy+Geom OOD Comparison](docs/assets/demo_02_track_b3_fp8_k1_qbon.gif)

### 4. RECAP-v2 CFG 引导曲线与 Condition-Flip 演进
![RECAP-v2 CFG Guidance Sweep and Condition-Flip Sanity Checks](docs/assets/fig_04_recap_cfg_and_condflip.png)

> 完整实验设计、全部 54 组 95% Wilson CI 统计表、逐任务拆解与单卡方法选型处方，请阅读技术白皮书：[**`docs/EDGE_VLA_RL_REPORT.md`**](docs/EDGE_VLA_RL_REPORT.md)。

---

## 系统架构与单卡工程特性

```text
edgevla_rl/
├── runtime_env.py          # 缓存目录隔离，自动复用 sibling EdgeVLA-Bench HF 缓存 & 禁用镜像 Xet 429
├── envs/
│   ├── libero_env.py       # 跨平台 EGL/GLFW 封装，支持 Heavy 视觉扰动与几何 init_state_noise_std OOD
│   └── parallel_sampler.py # 4-worker spawn 安全 MuJoCo EGL 并行采样 + 跨架构 Teacher-as-Human 接管
├── data/
│   ├── open_source_demos.py# 纯 PyArrow + 分片二分插值精简拉取 HuggingFaceVLA/libero & q01/q99 统计量
│   ├── returns.py          # 归一化回报、201-bin HL-Gauss、边界精确 N-step 优势 & 非负门控二值化
│   ├── schema.py           # 紧凑 Parquet + JPEG q=92 + float16 缓存 VLM 特征数据契约
│   └── dataset.py          # 严格 Episode 级防泄漏划分 + RECAP (任务, 优势) 均衡采样数据集
├── models/
│   ├── lora.py             # 零 PEFT 依赖 LoRA 预设 (vlm_lora_plus_expert / full_weights / 热启动复用)
│   ├── pi05_adapter.py     # Pi0.5 & SmolVLA 统一单遍 VLM 特征 + KV Cache + CUDA Graph 安全 CFG + FP8
│   └── value_net.py        # 平衡投影 201-bin 分布价值网络 V_phi + Gate 3 (Spearman & ROC-AUC) 体检
├── algos/
│   ├── recap.py            # 8-bit AdamW + 梯度检查点 + WeightedRandomSampler 均衡 RECAP / Filtered-BC
│   └── feature_dsrl.py     # RLPD (backup_entropy=False) 35 维低维 SAC + 0.2 ms 测试时 Critic Q-BoN
└── eval/
    ├── evaluator.py        # 固定种子配对评测、噪声温度 σ 扫描、Q-BoN、Orin 延迟 async_rtc 调度集成
    └── stats.py            # 精确 95% Wilson CI、精确/MC 配对置换检验、Holm 校正与 Condition-Flip 判定
```

---

## 快速复现（AutoDL 单卡 RTX 4090D · 100% 开源资源）

```bash
# 0. 一键配置（自动复用 sibling EdgeVLA-Bench 虚拟环境与 HF 缓存）
bash scripts/setup_4090d.sh
pytest -v tests   # 15/15 单元测试

# 1. Stage 0: 验证 4-worker Linux EGL 并发无死锁
python scripts/stage0_egl_smoke.py --suite libero_spatial --task-id 0 --workers 1 4 --episodes 4

# 2. Track A 冷启动 (100% 开源 5-shot HuggingFaceVLA/libero + lerobot/pi05_base)
bash scripts/run_track_a_stage1b_4090d.sh

# 3. Track A 全流程 (Stage 2 采样 -> Stage 3 V_phi -> RECAP-v2 -> RLPD DSRL v2 -> 双口径配对评测)
bash scripts/run_track_a_overnight_4090d.sh
bash scripts/run_track_a_v2_4090d.sh

# 4. Track B (B2-a SmolVLA K=1 + B2-b SmolVLA Heavy + B1 Pi0.5 Heavy+Geom OOD + Orin 160ms async_rtc)
bash scripts/run_track_b_4090d.sh

# 5. Track C 5 大前沿实验 (噪声温度 σ 扫描 + Test-Time Q-BoN + CFG 甜点 + B3 原生 FP8 K=1 + 跨架构接管)
bash scripts/run_overnight_frontier_4090d.sh

# 6. 从本地归档 JSON/JSONL 一键重绘全部 4 张主图与 2 组对比 GIF
python scripts/generate_report_assets.py
```

---

## 关联项目（端侧具身 VLA 全栈主线）
- **[EdgeVLA-Bench](https://github.com/shengfeng-cs/EdgeVLA-Bench)**：面向端侧芯片选型的跨范式 VLA Roofline 建模、模块级混合量化、融合算子收敛与 1,534 局跨具身闭环评测框架。
- **[RoboWindow](https://github.com/shengfeng-cs/RoboWindow)**：面向机器人模仿学习的 DROID 多模态训练窗口异常传播与质量评估研究。
