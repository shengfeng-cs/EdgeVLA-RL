"""Spawn-safe multi-worker MuJoCo EGL rollout collector with centralized GPU inference.

Key engineering safeguards for cloud RTX 4090D (Linux EGL) & local Windows (GLFW):
  1. Worker processes NEVER import `torch.cuda` and force `OMP_NUM_THREADS=1` / `MKL_NUM_THREADS=1`.
  2. Main process batches active worker observations for GPU inference (2x-4x higher rollout throughput).
  3. Built-in Teacher-as-Human-Intervenor (`InterventionConfig`): when the student stalls or its
     predicted value drops sharply, a strong teacher checkpoint takes over for `takeover_steps` and
     marks `is_intervention=True` — implementing HG-DAgger / RECAP corrections with zero hand-coded IK.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import multiprocessing as mp
import os
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

from edgevla_rl.envs.libero_env import EnvConditionConfig, FormattedObs, LiberoRLEnv


@dataclass(frozen=True)
class InterventionConfig:
    enabled: bool = False
    stall_window: int = 20
    stall_eef_delta_thresh: float = 0.004
    value_drop_thresh: float = 0.18
    takeover_steps: int = 25
    cooldown_steps: int = 15

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class CollectedTransition:
    agentview_rgb: np.ndarray      # (H, W, 3) uint8
    wrist_rgb: np.ndarray          # (H, W, 3) uint8
    state: np.ndarray              # (8,) float32
    action: np.ndarray             # (7,) float32
    is_intervention: bool
    vlm_feature: Optional[np.ndarray] = None  # (D,) float16 optional cached VLM prefix embedding


@dataclass
class CollectedEpisode:
    suite_name: str
    task_id: int
    task_name: str
    task_description: str
    episode_idx: int
    seed: int
    success: bool
    terminated_reason: str
    max_steps: int
    transitions: List[CollectedTransition]

    @property
    def length(self) -> int:
        return len(self.transitions)


class InterventionMonitor:
    """Tracks per-episode stall / value-drop triggers for Teacher-as-Human takeover."""

    def __init__(self, cfg: InterventionConfig) -> None:
        self.cfg = cfg
        self.reset()

    def reset(self) -> None:
        self._eef_history: List[np.ndarray] = []
        self._value_history: List[float] = []
        self._remaining_takeover: int = 0
        self._cooldown: int = 0

    @property
    def is_intervening(self) -> bool:
        return self._remaining_takeover > 0

    def update_and_check(self, state: np.ndarray, value_pred: Optional[float] = None) -> bool:
        if not self.cfg.enabled:
            return False

        self._eef_history.append(np.asarray(state[:3], dtype=np.float32).copy())
        if value_pred is not None:
            self._value_history.append(float(value_pred))

        if self._remaining_takeover > 0:
            self._remaining_takeover -= 1
            if self._remaining_takeover == 0:
                self._cooldown = self.cfg.cooldown_steps
            return True

        if self._cooldown > 0:
            self._cooldown -= 1
            return False

        triggered = False
        # Trigger 1: end-effector spatial stall
        if len(self._eef_history) >= self.cfg.stall_window:
            disp = float(np.linalg.norm(self._eef_history[-1] - self._eef_history[-self.cfg.stall_window]))
            if disp < self.cfg.stall_eef_delta_thresh:
                triggered = True

        # Trigger 2: sharp drop in learned value V_phi(o_t)
        if not triggered and len(self._value_history) >= 10:
            recent_peak = max(self._value_history[-10:-1])
            if (recent_peak - self._value_history[-1]) > self.cfg.value_drop_thresh:
                triggered = True

        if triggered:
            self._remaining_takeover = max(1, self.cfg.takeover_steps - 1)
            return True
        return False


def _env_worker_loop(conn: Any, env_cfg_dict: Dict[str, Any]) -> None:
    """Isolated CPU/EGL MuJoCo worker loop. Never imports PyTorch CUDA, while keeping GPU visible to EGL."""
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    # Note: do NOT set CUDA_VISIBLE_DEVICES="" — robosuite's egl_context.py splits it with int(x)
    # and requires a valid GPU index for headless EGL rendering.
    if os.environ.get("CUDA_VISIBLE_DEVICES", None) == "":
        os.environ.pop("CUDA_VISIBLE_DEVICES", None)
    if os.name != "nt":
        os.environ.setdefault("MUJOCO_GL", "egl")
        os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
        os.environ.setdefault("MUJOCO_EGL_DEVICE_ID", "0")

    env_cfg = EnvConditionConfig(**env_cfg_dict)
    env = LiberoRLEnv(env_cfg)
    try:
        conn.send({"status": "ready", "task_name": env.task_name, "task_description": env.task_description, "max_steps": env.max_steps})
        while True:
            cmd = conn.recv()
            op = cmd.get("op")
            if op == "reset":
                obs = env.reset(episode_idx=int(cmd["episode_idx"]), seed=int(cmd["seed"]))
                conn.send({"obs": obs})
            elif op == "step_chunk":
                actions = cmd["actions"]
                invert_gripper = bool(cmd.get("invert_gripper", False))
                step_records: List[Tuple[FormattedObs, np.ndarray, float, bool, Dict[str, Any]]] = []
                done = False
                for act in actions:
                    obs_next, reward, done, info = env.step(act, invert_gripper=invert_gripper)
                    step_records.append((obs_next, np.asarray(act, dtype=np.float32), reward, done, info))
                    if done:
                        break
                conn.send({"records": step_records, "done": done})
            elif op == "close":
                break
    finally:
        env.close()
        conn.close()


class ParallelLiberoCollector:
    """Collects rollouts across `num_workers` isolated MuJoCo workers with batched GPU inference."""

    def __init__(
        self,
        env_cfg: EnvConditionConfig,
        num_workers: int = 4,
        execution_horizon: int = 10,
        intervention_cfg: Optional[InterventionConfig] = None,
    ) -> None:
        self.env_cfg = env_cfg
        self.num_workers = max(1, int(num_workers))
        self.execution_horizon = max(1, int(execution_horizon))
        self.intervention_cfg = intervention_cfg or InterventionConfig(enabled=False)

    def collect_episodes(
        self,
        num_episodes: int,
        predict_batch_fn: Callable[[List[FormattedObs]], Tuple[np.ndarray, Optional[np.ndarray]]],
        seed_base: int = 0,
        teacher_predict_fn: Optional[Callable[[List[FormattedObs]], np.ndarray]] = None,
        value_predict_fn: Optional[Callable[[np.ndarray, np.ndarray], np.ndarray]] = None,
        invert_gripper: bool = False,
    ) -> List[CollectedEpisode]:
        """Run `num_episodes` rollouts using either single-process (num_workers=1) or spawn pool."""
        if self.num_workers == 1:
            return self._collect_single_process(
                num_episodes=num_episodes,
                predict_batch_fn=predict_batch_fn,
                seed_base=seed_base,
                teacher_predict_fn=teacher_predict_fn,
                value_predict_fn=value_predict_fn,
                invert_gripper=invert_gripper,
            )
        return self._collect_multiprocess(
            num_episodes=num_episodes,
            predict_batch_fn=predict_batch_fn,
            seed_base=seed_base,
            teacher_predict_fn=teacher_predict_fn,
            value_predict_fn=value_predict_fn,
            invert_gripper=invert_gripper,
        )

    def _collect_single_process(
        self,
        num_episodes: int,
        predict_batch_fn: Callable[[List[FormattedObs]], Tuple[np.ndarray, Optional[np.ndarray]]],
        seed_base: int,
        teacher_predict_fn: Optional[Callable[[List[FormattedObs]], np.ndarray]],
        value_predict_fn: Optional[Callable[[np.ndarray, np.ndarray], np.ndarray]],
        invert_gripper: bool,
    ) -> List[CollectedEpisode]:
        env = LiberoRLEnv(self.env_cfg)
        episodes: List[CollectedEpisode] = []
        monitor = InterventionMonitor(self.intervention_cfg)
        try:
            for ep_idx in range(num_episodes):
                obs = env.reset(episode_idx=ep_idx, seed=seed_base)
                monitor.reset()
                transitions: List[CollectedTransition] = []
                success = False
                reason = "timeout"
                done = False

                while not done:
                    chunks, feats = predict_batch_fn([obs])
                    vlm_feat = feats[0].astype(np.float16) if feats is not None else None
                    v_pred = None
                    if value_predict_fn is not None and vlm_feat is not None:
                        v_pred = float(value_predict_fn(vlm_feat[None, :], obs.state[None, :])[0])

                    intervening = monitor.update_and_check(obs.state, value_pred=v_pred)
                    if intervening and teacher_predict_fn is not None:
                        chunk = teacher_predict_fn([obs])[0]
                    else:
                        chunk = chunks[0]

                    exec_chunk = chunk[: self.execution_horizon]
                    for step_j, act in enumerate(exec_chunk):
                        feat_for_step = vlm_feat if step_j == 0 else None
                        obs_next, _, done, info = env.step(act, invert_gripper=invert_gripper)
                        transitions.append(
                            CollectedTransition(
                                agentview_rgb=obs.agentview_rgb,
                                wrist_rgb=obs.wrist_rgb,
                                state=obs.state,
                                action=np.asarray(act[:7], dtype=np.float32),
                                is_intervention=bool(intervening and teacher_predict_fn is not None),
                                vlm_feature=feat_for_step,
                            )
                        )
                        obs = obs_next
                        if done:
                            success = bool(info.get("success", False))
                            reason = str(info.get("terminated_reason", "fail"))
                            break

                episodes.append(
                    CollectedEpisode(
                        suite_name=self.env_cfg.suite_name,
                        task_id=self.env_cfg.task_id,
                        task_name=env.task_name,
                        task_description=env.task_description,
                        episode_idx=ep_idx,
                        seed=seed_base + ep_idx,
                        success=success,
                        terminated_reason=reason,
                        max_steps=env.max_steps,
                        transitions=transitions,
                    )
                )
        finally:
            env.close()
        return episodes

    def _collect_multiprocess(
        self,
        num_episodes: int,
        predict_batch_fn: Callable[[List[FormattedObs]], Tuple[np.ndarray, Optional[np.ndarray]]],
        seed_base: int,
        teacher_predict_fn: Optional[Callable[[List[FormattedObs]], np.ndarray]],
        value_predict_fn: Optional[Callable[[np.ndarray, np.ndarray], np.ndarray]],
        invert_gripper: bool,
    ) -> List[CollectedEpisode]:
        ctx = mp.get_context("spawn")
        n_workers = min(self.num_workers, num_episodes)
        parents = []
        procs = []
        for _ in range(n_workers):
            parent_conn, child_conn = ctx.Pipe()
            p = ctx.Process(target=_env_worker_loop, args=(child_conn, self.env_cfg.to_dict()))
            p.daemon = True
            p.start()
            child_conn.close()
            parents.append(parent_conn)
            procs.append(p)

        episodes: List[CollectedEpisode] = []
        try:
            meta = [conn.recv() for conn in parents]
            task_name = meta[0]["task_name"]
            task_desc = meta[0]["task_description"]
            max_steps = int(meta[0]["max_steps"])

            next_ep = 0
            active: Dict[int, Dict[str, Any]] = {}
            for w in range(n_workers):
                parents[w].send({"op": "reset", "episode_idx": next_ep, "seed": seed_base})
                active[w] = {
                    "ep_idx": next_ep,
                    "obs": parents[w].recv()["obs"],
                    "transitions": [],
                    "monitor": InterventionMonitor(self.intervention_cfg),
                }
                next_ep += 1

            while active:
                worker_ids = sorted(active.keys())
                obs_batch = [active[w]["obs"] for w in worker_ids]
                chunks_batch, feats_batch = predict_batch_fn(obs_batch)

                v_preds = None
                if value_predict_fn is not None and feats_batch is not None:
                    states_np = np.stack([o.state for o in obs_batch], axis=0)
                    v_preds = value_predict_fn(feats_batch, states_np)

                interv_flags: List[bool] = []
                teacher_indices: List[int] = []
                for idx, w in enumerate(worker_ids):
                    vp = float(v_preds[idx]) if v_preds is not None else None
                    flag = active[w]["monitor"].update_and_check(obs_batch[idx].state, value_pred=vp)
                    interv_flags.append(flag)
                    if flag and teacher_predict_fn is not None:
                        teacher_indices.append(idx)

                teacher_chunks: Dict[int, np.ndarray] = {}
                if teacher_indices and teacher_predict_fn is not None:
                    t_obs = [obs_batch[i] for i in teacher_indices]
                    t_out = teacher_predict_fn(t_obs)
                    for local_j, orig_idx in enumerate(teacher_indices):
                        teacher_chunks[orig_idx] = t_out[local_j]

                # Dispatch chunks concurrently to all active workers
                for idx, w in enumerate(worker_ids):
                    chunk = teacher_chunks[idx] if idx in teacher_chunks else chunks_batch[idx]
                    parents[w].send(
                        {
                            "op": "step_chunk",
                            "actions": chunk[: self.execution_horizon],
                            "invert_gripper": invert_gripper,
                        }
                    )

                # Collect chunk execution results
                finished_workers: List[int] = []
                for idx, w in enumerate(worker_ids):
                    res = parents[w].recv()
                    cur_obs = active[w]["obs"]
                    feat_0 = feats_batch[idx].astype(np.float16) if feats_batch is not None else None
                    is_int = bool(idx in teacher_chunks)

                    last_info: Dict[str, Any] = {}
                    for step_j, (obs_next, act, _rew, _done, info) in enumerate(res["records"]):
                        active[w]["transitions"].append(
                            CollectedTransition(
                                agentview_rgb=cur_obs.agentview_rgb,
                                wrist_rgb=cur_obs.wrist_rgb,
                                state=cur_obs.state,
                                action=act[:7],
                                is_intervention=is_int,
                                vlm_feature=feat_0 if step_j == 0 else None,
                            )
                        )
                        cur_obs = obs_next
                        last_info = info

                    active[w]["obs"] = cur_obs
                    if res["done"]:
                        ep_idx = active[w]["ep_idx"]
                        episodes.append(
                            CollectedEpisode(
                                suite_name=self.env_cfg.suite_name,
                                task_id=self.env_cfg.task_id,
                                task_name=task_name,
                                task_description=task_desc,
                                episode_idx=ep_idx,
                                seed=seed_base + ep_idx,
                                success=bool(last_info.get("success", False)),
                                terminated_reason=str(last_info.get("terminated_reason", "fail")),
                                max_steps=max_steps,
                                transitions=active[w]["transitions"],
                            )
                        )
                        if next_ep < num_episodes:
                            parents[w].send({"op": "reset", "episode_idx": next_ep, "seed": seed_base})
                            active[w] = {
                                "ep_idx": next_ep,
                                "obs": parents[w].recv()["obs"],
                                "transitions": [],
                                "monitor": InterventionMonitor(self.intervention_cfg),
                            }
                            next_ep += 1
                        else:
                            finished_workers.append(w)

                for w in finished_workers:
                    del active[w]
        finally:
            for conn in parents:
                try:
                    conn.send({"op": "close"})
                except Exception:
                    pass
                conn.close()
            for p in procs:
                p.join(timeout=5)
                if p.is_alive():
                    p.terminate()

        episodes.sort(key=lambda e: e.episode_idx)
        return episodes
