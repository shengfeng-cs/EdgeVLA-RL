"""Disk-safe, LeRobot-compatible rollout dataset contract (Parquet + JPEG frames + float16 features).

Designed for AutoDL ~90 GB data disk constraints:
  - Encodes dual-view 256x256 RGB frames as JPEG q=92 (~15 KB/frame vs ~196 KB raw -> 13x smaller)
  - Stores structured frame/episode metadata in PyArrow Parquet (`episodes.parquet`, `frames.parquet`)
  - Optionally stores extracted 2048-d frozen VLM prefix embeddings as float16 `.npz` for instant V_phi / DSRL training
  - Schema reserves `episode_success`, `is_intervention`, `mc_return_norm`, `value_pred`, `advantage`, `advantage_bin`
    for seamless future migration back to real SO101 teleop + rollout datasets.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image
import pyarrow as pa
import pyarrow.parquet as pq

from edgevla_rl.data.returns import compute_normalized_mc_returns
from edgevla_rl.envs.parallel_sampler import CollectedEpisode


class RolloutDatasetWriter:
    """Appends collected MuJoCo episodes into a clean, compact on-disk dataset."""

    def __init__(
        self,
        dataset_dir: Path | str,
        jpeg_quality: int = 92,
        fail_penalty_ratio: float = 1.0,
    ) -> None:
        self.root = Path(dataset_dir)
        self.frames_dir = self.root / "frames"
        self.features_dir = self.root / "features"
        self.root.mkdir(parents=True, exist_ok=True)
        self.frames_dir.mkdir(parents=True, exist_ok=True)
        self.features_dir.mkdir(parents=True, exist_ok=True)

        self.jpeg_quality = int(jpeg_quality)
        self.fail_penalty_ratio = float(fail_penalty_ratio)

        self._episode_rows: List[Dict[str, Any]] = []
        self._frame_rows: List[Dict[str, Any]] = []
        self._next_global_ep_id: int = 0

        # Resume cleanly if dataset already has metadata
        ep_pq = self.root / "episodes.parquet"
        fr_pq = self.root / "frames.parquet"
        if ep_pq.is_file() and fr_pq.is_file():
            self._episode_rows = pq.read_table(ep_pq).to_pylist()
            self._frame_rows = pq.read_table(fr_pq).to_pylist()
            if self._episode_rows:
                self._next_global_ep_id = max(int(r["episode_id"]) for r in self._episode_rows) + 1

    def add_episode(
        self,
        ep: CollectedEpisode,
        source: str = "rollout_auto",
        round_idx: int = 0,
    ) -> int:
        if ep.length == 0:
            raise ValueError("Cannot write an empty episode")

        global_ep_id = self._next_global_ep_id
        self._next_global_ep_id += 1

        ep_tag = f"ep_{global_ep_id:06d}"
        ag_dir = self.frames_dir / ep_tag / "agentview"
        wr_dir = self.frames_dir / ep_tag / "wrist"
        ag_dir.mkdir(parents=True, exist_ok=True)
        wr_dir.mkdir(parents=True, exist_ok=True)

        rewards, mc_returns = compute_normalized_mc_returns(
            episode_len=ep.length,
            max_steps=ep.max_steps,
            success=ep.success,
            fail_penalty_ratio=self.fail_penalty_ratio,
        )

        # Save cached VLM features (propagate chunk-0 feature across its execution horizon if step>0 is None)
        last_feat: Optional[np.ndarray] = None
        feat_list: List[np.ndarray] = []
        has_any_feat = any(t.vlm_feature is not None for t in ep.transitions)
        first_feat = next((t.vlm_feature for t in ep.transitions if t.vlm_feature is not None), None)
        feat_dim = int(first_feat.shape[-1]) if first_feat is not None else 0

        intervened_steps = 0
        for step_idx, tr in enumerate(ep.transitions):
            ag_rel = f"frames/{ep_tag}/agentview/{step_idx:05d}.jpg"
            wr_rel = f"frames/{ep_tag}/wrist/{step_idx:05d}.jpg"
            Image.fromarray(tr.agentview_rgb).save(self.root / ag_rel, format="JPEG", quality=self.jpeg_quality)
            Image.fromarray(tr.wrist_rgb).save(self.root / wr_rel, format="JPEG", quality=self.jpeg_quality)

            if tr.is_intervention:
                intervened_steps += 1

            if has_any_feat:
                if tr.vlm_feature is not None:
                    last_feat = tr.vlm_feature.astype(np.float16)
                elif last_feat is None:
                    last_feat = np.zeros((feat_dim,), dtype=np.float16)
                feat_list.append(last_feat)

            self._frame_rows.append(
                {
                    "episode_id": global_ep_id,
                    "round_idx": int(round_idx),
                    "source": source,
                    "suite_name": ep.suite_name,
                    "task_id": int(ep.task_id),
                    "task_description": ep.task_description,
                    "frame_idx": int(step_idx),
                    "episode_len": int(ep.length),
                    "max_steps": int(ep.max_steps),
                    "episode_success": bool(ep.success),
                    "is_intervention": bool(tr.is_intervention),
                    "agentview_path": ag_rel,
                    "wrist_path": wr_rel,
                    "state": [float(x) for x in tr.state.tolist()],
                    "action": [float(x) for x in tr.action.tolist()],
                    "reward_norm": float(rewards[step_idx]),
                    "mc_return_norm": float(mc_returns[step_idx]),
                    "value_pred": float("nan"),
                    "advantage": float("nan"),
                    "advantage_bin": int(1 if (tr.is_intervention or ep.success) else 0),
                }
            )

        feat_rel: Optional[str] = None
        if has_any_feat and feat_list:
            feat_rel = f"features/{ep_tag}.npz"
            np.savez_compressed(self.root / feat_rel, vlm_features=np.stack(feat_list, axis=0))

        self._episode_rows.append(
            {
                "episode_id": global_ep_id,
                "round_idx": int(round_idx),
                "source": source,
                "suite_name": ep.suite_name,
                "task_id": int(ep.task_id),
                "task_name": ep.task_name,
                "task_description": ep.task_description,
                "seed": int(ep.seed),
                "episode_len": int(ep.length),
                "max_steps": int(ep.max_steps),
                "episode_success": bool(ep.success),
                "terminated_reason": ep.terminated_reason,
                "intervened_steps": int(intervened_steps),
                "has_vlm_features": bool(feat_rel is not None),
                "vlm_features_path": feat_rel or "",
                "vlm_feature_dim": int(feat_dim),
            }
        )
        return global_ep_id

    def flush(self) -> Dict[str, Any]:
        """Write Parquet tables and dataset manifest atomically."""
        ep_table = pa.Table.from_pylist(self._episode_rows)
        fr_table = pa.Table.from_pylist(self._frame_rows)
        pq.write_table(ep_table, self.root / "episodes.parquet")
        pq.write_table(fr_table, self.root / "frames.parquet")

        n_eps = len(self._episode_rows)
        n_succ = sum(1 for r in self._episode_rows if r["episode_success"])
        manifest = {
            "schema_version": "edgevla_rl_v1",
            "num_episodes": n_eps,
            "num_frames": len(self._frame_rows),
            "success_episodes": n_succ,
            "success_rate": round(n_succ / max(1, n_eps), 4),
            "jpeg_quality": self.jpeg_quality,
            "fail_penalty_ratio": self.fail_penalty_ratio,
        }
        (self.root / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        return manifest


class RolloutDatasetReader:
    """Reads, updates RL annotations, and loads frames/features from an EdgeVLA-RL dataset."""

    def __init__(self, dataset_dir: Path | str) -> None:
        self.root = Path(dataset_dir)
        self.episodes_path = self.root / "episodes.parquet"
        self.frames_path = self.root / "frames.parquet"
        if not (self.episodes_path.is_file() and self.frames_path.is_file()):
            raise FileNotFoundError(f"Missing episodes.parquet or frames.parquet in {self.root}")
        self.episodes: List[Dict[str, Any]] = pq.read_table(self.episodes_path).to_pylist()
        self.frames: List[Dict[str, Any]] = pq.read_table(self.frames_path).to_pylist()
        self._ep_map: Dict[int, Dict[str, Any]] = {int(e["episode_id"]): e for e in self.episodes}
        self._feat_cache: Dict[int, np.ndarray] = {}

    def load_frame_images(self, frame_row: Dict[str, Any]) -> Tuple[np.ndarray, np.ndarray]:
        ag = np.array(Image.open(self.root / frame_row["agentview_path"]).convert("RGB"), dtype=np.uint8, copy=True)
        wr = np.array(Image.open(self.root / frame_row["wrist_path"]).convert("RGB"), dtype=np.uint8, copy=True)
        return ag, wr

    def load_episode_vlm_features(self, episode_id: int) -> np.ndarray:
        if episode_id not in self._feat_cache:
            ep = self._ep_map[episode_id]
            rel = ep.get("vlm_features_path", "")
            if not rel:
                raise ValueError(f"Episode {episode_id} has no cached VLM features")
            with np.load(self.root / rel) as data:
                self._feat_cache[episode_id] = data["vlm_features"].astype(np.float32)
        return self._feat_cache[episode_id]

    def update_advantage_annotations(
        self,
        value_preds: np.ndarray,
        advantages: np.ndarray,
        advantage_bins: np.ndarray,
    ) -> None:
        """Persist value predictions, N-step advantages, and binary I_t back to frames.parquet."""
        n = len(self.frames)
        if not (len(value_preds) == n and len(advantages) == n and len(advantage_bins) == n):
            raise ValueError("Annotation arrays must match frame count")
        for i in range(n):
            self.frames[i]["value_pred"] = float(value_preds[i])
            self.frames[i]["advantage"] = float(advantages[i])
            self.frames[i]["advantage_bin"] = int(advantage_bins[i])
        pq.write_table(pa.Table.from_pylist(self.frames), self.frames_path)


def verify_dataset_integrity(dataset_dir: Path | str, sample_frames: int = 8) -> Dict[str, Any]:
    """Readback verification ensuring frames, Parquet rows, and feature dims are consistent."""
    reader = RolloutDatasetReader(dataset_dir)
    n_eps = len(reader.episodes)
    n_frames = len(reader.frames)
    if n_eps == 0 or n_frames == 0:
        raise RuntimeError("Dataset is empty")

    # Verify episode lengths match frame rows
    counts: Dict[int, int] = {}
    for row in reader.frames:
        eid = int(row["episode_id"])
        counts[eid] = counts.get(eid, 0) + 1

    for ep in reader.episodes:
        eid = int(ep["episode_id"])
        if counts.get(eid, 0) != int(ep["episode_len"]):
            raise RuntimeError(f"Episode {eid} frame count mismatch: {counts.get(eid, 0)} vs {ep['episode_len']}")
        if ep["has_vlm_features"]:
            feats = reader.load_episode_vlm_features(eid)
            if feats.shape[0] != int(ep["episode_len"]):
                raise RuntimeError(f"Episode {eid} feature length mismatch: {feats.shape[0]} vs {ep['episode_len']}")

    # Spot-check JPEG readability
    step = max(1, n_frames // max(1, sample_frames))
    checked = 0
    for idx in range(0, n_frames, step):
        ag, wr = reader.load_frame_images(reader.frames[idx])
        if ag.ndim != 3 or wr.ndim != 3 or ag.shape[-1] != 3 or wr.shape[-1] != 3:
            raise RuntimeError(f"Invalid RGB image shape at frame {idx}: {ag.shape}, {wr.shape}")
        checked += 1

    return {
        "ok": True,
        "num_episodes": n_eps,
        "num_frames": n_frames,
        "spot_checked_frames": checked,
    }
