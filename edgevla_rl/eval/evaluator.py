"""Standardized closed-loop evaluator for Track A (RECAP vs DSRL) and Track B (Edge Recovery).

Supports:
  - Fixed paired `(task_id, seed)` evaluation across all ablation groups
  - RECAP Condition-Flip modes (`positive`, `uncond`, `negative`) + optional CFG beta
  - Feature-DSRL deterministic steering evaluation
  - Track B edge-degraded conditions: visual perturbations, init-state noise, K=1/3 denoising,
    quantization, and optional EdgeVLA-Bench LatencyInjector + Sync/Async/RTC scheduling
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
from PIL import Image
import torch

from edgevla_rl.algos.feature_dsrl import FeatureDSRLAgent
from edgevla_rl.envs.libero_env import EnvConditionConfig, FormattedObs, LiberoRLEnv
from edgevla_rl.models.pi05_adapter import Pi05RLAdapter


@dataclass
class EvalEpisodeResult:
    group_name: str
    suite_name: str
    task_id: int
    task_name: str
    episode_idx: int
    seed: int
    success: bool
    terminated_reason: str
    steps_completed: int
    max_steps: int
    trajectory_jerk: float
    action_tv: float
    stall_steps: int
    peak_vram_mb: float
    gif_path: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def compute_smoothness(actions: List[np.ndarray]) -> tuple[float, float]:
    """Compute mean L2 jerk (3rd diff) and L1 total variation (1st diff) on 6-DoF arm dims."""
    if len(actions) < 4:
        return 0.0, 0.0
    arr = np.asarray(actions, dtype=np.float64)
    arm = arr[:, :-1] if arr.shape[-1] == 7 else arr
    d1 = np.diff(arm, n=1, axis=0)
    d3 = np.diff(arm, n=3, axis=0)
    tv = float(np.mean(np.sum(np.abs(d1), axis=-1)))
    jerk = float(np.mean(np.linalg.norm(d3, axis=-1)))
    return round(jerk, 6), round(tv, 6)


def _try_build_edge_scheduler(
    latency_ms: float,
    scheduler_mode: str,
    execution_horizon: int,
    seed: int,
) -> Optional[Any]:
    """Optionally attach EdgeVLA-Bench's LatencyInjector + EdgeActionScheduler for Track B latency eval."""
    if latency_ms <= 0.0 and scheduler_mode == "sync":
        return None
    try:
        from edgevla_bench.sim.latency_injector import LatencyInjector, LatencyModelConfig  # type: ignore
        from edgevla_bench.sim.scheduler import EdgeActionScheduler, SchedulerConfig  # type: ignore

        lat_cfg = LatencyModelConfig.fixed(latency_ms, control_freq_hz=20.0)
        sched_cfg = SchedulerConfig(mode=scheduler_mode, execution_horizon=execution_horizon, blend_steps=4)
        return EdgeActionScheduler(sched_cfg, LatencyInjector(lat_cfg, seed=seed), action_dim=7)
    except Exception:
        return None


def evaluate_policy_condition(
    adapter: Pi05RLAdapter,
    group_name: str,
    suite_name: str,
    task_ids: List[int],
    episodes_per_task: int = 10,
    seed_start: int = 1000,
    execution_horizon: int = 10,
    advantage_mode: str = "uncond",
    cfg_scale: float = 1.0,
    denoising_steps: Optional[int] = None,
    dsrl_agent: Optional[FeatureDSRLAgent] = None,
    dsrl_bon_candidates: int = 0,
    dsrl_bon_std: float = 0.45,
    dsrl_bon_include_actor: bool = True,
    zero_noise: bool = False,
    noise_scale: Optional[float] = None,
    perturbation: str = "none",
    init_state_noise_std: float = 0.0,
    latency_ms: float = 0.0,
    scheduler_mode: str = "sync",
    save_gif_dir: Optional[Path] = None,
    gif_stride: int = 4,
) -> Dict[str, Any]:
    """Evaluate a single policy/algorithm group across matched `(task_id, seed)` episodes."""
    if save_gif_dir is not None:
        save_gif_dir.mkdir(parents=True, exist_ok=True)

    results: List[EvalEpisodeResult] = []
    for task_id in task_ids:
        env_cfg = EnvConditionConfig(
            suite_name=suite_name,
            task_id=task_id,
            perturbation=perturbation,
            init_state_noise_std=init_state_noise_std,
        )
        env = LiberoRLEnv(env_cfg)
        try:
            for ep_idx in range(episodes_per_task):
                ep_seed = seed_start + task_id * 100 + ep_idx
                if torch.cuda.is_available():
                    torch.cuda.reset_peak_memory_stats()

                obs = env.reset(episode_idx=ep_idx, seed=ep_seed)
                done = False
                success = False
                reason = "timeout"
                executed_actions: List[np.ndarray] = []
                frames: List[Image.Image] = []
                step_i = 0

                edge_sched = _try_build_edge_scheduler(latency_ms, scheduler_mode, execution_horizon, ep_seed)

                def _predict_single(o: FormattedObs) -> np.ndarray:
                    if dsrl_agent is not None:
                        raw_b = adapter.build_raw_batch([o], [advantage_mode])
                        proc_b = adapter.preprocess(raw_b) if adapter.preprocess is not None else raw_b
                        feat_t, pad_m, kv = adapter.encode_vlm_prefix_and_cache(proc_b)
                        if dsrl_bon_candidates > 1:
                            _, full_noise = dsrl_agent.select_noise_bon(
                                feat_t[0].cpu().numpy(),
                                o.state,
                                num_candidates=dsrl_bon_candidates,
                                candidate_std=dsrl_bon_std,
                                include_zero=True,
                                include_actor=dsrl_bon_include_actor,
                            )
                        else:
                            _, full_noise = dsrl_agent.select_noise(
                                feat_t[0].cpu().numpy(), o.state, deterministic=True
                            )
                        act_t = adapter.denoise_from_cache(pad_m, kv, noise=full_noise, num_steps=denoising_steps)
                        return adapter._postprocess_actions(act_t)[0]
                    eff_scale = 0.0 if zero_noise else noise_scale
                    if eff_scale is not None:
                        if eff_scale <= 0.0:
                            custom_noise = torch.zeros(
                                (1, adapter.chunk_size, adapter.max_action_dim),
                                device=adapter.device,
                                dtype=torch.float32,
                            )
                        else:
                            custom_noise = (
                                torch.randn(
                                    (1, adapter.chunk_size, adapter.max_action_dim),
                                    device=adapter.device,
                                    dtype=torch.float32,
                                )
                                * float(eff_scale)
                            )
                    else:
                        custom_noise = None
                    chunks, _ = adapter.predict_batch(
                        [o],
                        advantage_mode=advantage_mode,
                        custom_noise=custom_noise,
                        num_steps=denoising_steps,
                        return_vlm_features=False,
                        cfg_scale=cfg_scale,
                    )
                    return chunks[0]

                if edge_sched is not None:
                    while not done and step_i < env.max_steps:
                        if save_gif_dir is not None and ep_idx == 0 and (step_i % gif_stride == 0):
                            combo = np.concatenate([obs.agentview_rgb, obs.wrist_rgb], axis=1)
                            frames.append(Image.fromarray(combo))
                        act = edge_sched.step(obs, _predict_single)
                        executed_actions.append(np.asarray(act[:7], dtype=np.float32))
                        obs, _, done, info = env.step(act, invert_gripper=adapter.invert_gripper)
                        step_i += 1
                        if done:
                            success = bool(info.get("success", False))
                            reason = str(info.get("terminated_reason", "fail"))
                    stall_steps = int(edge_sched.stall_steps)
                else:
                    stall_steps = 0
                    while not done and step_i < env.max_steps:
                        chunk = _predict_single(obs)
                        for act in chunk[:execution_horizon]:
                            if save_gif_dir is not None and ep_idx == 0 and (step_i % gif_stride == 0):
                                combo = np.concatenate([obs.agentview_rgb, obs.wrist_rgb], axis=1)
                                frames.append(Image.fromarray(combo))
                            executed_actions.append(np.asarray(act[:7], dtype=np.float32))
                            obs, _, done, info = env.step(act, invert_gripper=adapter.invert_gripper)
                            step_i += 1
                            if done:
                                success = bool(info.get("success", False))
                                reason = str(info.get("terminated_reason", "fail"))
                                break

                jerk, tv = compute_smoothness(executed_actions)
                peak_vram = (
                    round(torch.cuda.max_memory_allocated() / (1024 ** 2), 2)
                    if torch.cuda.is_available()
                    else 0.0
                )

                gif_str: Optional[str] = None
                if save_gif_dir is not None and frames:
                    tag = "ok" if success else "fail"
                    gif_path = save_gif_dir / f"{group_name}_{suite_name}_t{task_id}_ep{ep_idx}_{tag}.gif"
                    frames[0].save(gif_path, save_all=True, append_images=frames[1:], duration=110, loop=0)
                    gif_str = str(gif_path)

                results.append(
                    EvalEpisodeResult(
                        group_name=group_name,
                        suite_name=suite_name,
                        task_id=task_id,
                        task_name=env.task_name,
                        episode_idx=ep_idx,
                        seed=ep_seed,
                        success=success,
                        terminated_reason=reason,
                        steps_completed=step_i,
                        max_steps=env.max_steps,
                        trajectory_jerk=jerk,
                        action_tv=tv,
                        stall_steps=stall_steps,
                        peak_vram_mb=peak_vram,
                        gif_path=gif_str,
                    )
                )
        finally:
            env.close()

    n = max(1, len(results))
    succ_list = [r for r in results if r.success]
    summary = {
        "group_name": group_name,
        "suite_name": suite_name,
        "task_ids": task_ids,
        "episodes_total": len(results),
        "success_count": len(succ_list),
        "success_rate": round(len(succ_list) / n, 4),
        "mean_steps_all": round(float(np.mean([r.steps_completed for r in results])), 1),
        "mean_steps_success": round(float(np.mean([r.steps_completed for r in succ_list])), 1) if succ_list else None,
        "mean_jerk": round(float(np.mean([r.trajectory_jerk for r in results])), 6),
        "mean_action_tv": round(float(np.mean([r.action_tv for r in results])), 6),
        "mean_stall_steps": round(float(np.mean([r.stall_steps for r in results])), 2),
        "peak_vram_mb": round(float(np.max([r.peak_vram_mb for r in results])), 2),
        "advantage_mode": advantage_mode,
        "cfg_scale": cfg_scale,
        "zero_noise": zero_noise,
        "noise_scale": 0.0 if zero_noise else noise_scale,
        "dsrl_bon_candidates": dsrl_bon_candidates,
        "perturbation": perturbation,
        "init_state_noise_std": init_state_noise_std,
        "latency_ms": latency_ms,
        "scheduler_mode": scheduler_mode,
    }
    return {
        "summary": summary,
        "episodes": [r.to_dict() for r in results],
    }
