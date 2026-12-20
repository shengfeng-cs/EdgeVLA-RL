"""Episode-level train/val splitting and PyTorch Datasets for V_phi and RECAP / Filtered-BC."""

from __future__ import annotations

from collections import defaultdict
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset

from edgevla_rl.data.schema import RolloutDatasetReader


def split_episodes_train_val(
    episodes: Sequence[Dict[str, Any]],
    val_fraction: float = 0.2,
    seed: int = 42,
) -> Tuple[List[int], List[int]]:
    """Stratified episode-level train/val split by (task_id, episode_success).

    Strictly prevents adjacent-frame leakage between training and validation sets.
    """
    rng = np.random.default_rng(seed)
    buckets: Dict[Tuple[int, bool], List[int]] = defaultdict(list)
    for ep in episodes:
        buckets[(int(ep["task_id"]), bool(ep["episode_success"]))].append(int(ep["episode_id"]))

    train_ids: List[int] = []
    val_ids: List[int] = []
    for key in sorted(buckets.keys()):
        ids = list(buckets[key])
        rng.shuffle(ids)
        if len(ids) == 1:
            train_ids.extend(ids)
            continue
        n_val = max(1, int(round(len(ids) * val_fraction)))
        n_val = min(n_val, len(ids) - 1)
        val_ids.extend(ids[:n_val])
        train_ids.extend(ids[n_val:])

    assert set(train_ids).isdisjoint(set(val_ids)), "Leakage detected between train and val episodes!"
    return sorted(train_ids), sorted(val_ids)


class ValueFeatureDataset(Dataset):
    """Fast in-memory dataset for 201-bin Distributional Value Function V_phi training."""

    def __init__(
        self,
        reader: RolloutDatasetReader,
        episode_ids: Sequence[int],
        task_id_to_index: Optional[Dict[int, int]] = None,
    ) -> None:
        ep_set = set(int(e) for e in episode_ids)
        rows = [r for r in reader.frames if int(r["episode_id"]) in ep_set]
        if not rows:
            raise ValueError("No frames found for requested episode_ids")

        unique_tids = sorted(set(int(r["task_id"]) for r in reader.frames))
        self.task_id_to_index = task_id_to_index or {tid: i for i, tid in enumerate(unique_tids)}

        feats_list: List[np.ndarray] = []
        states_list: List[np.ndarray] = []
        tidx_list: List[int] = []
        returns_list: List[float] = []
        ep_ids_list: List[int] = []
        frame_idxs_list: List[int] = []
        succ_list: List[int] = []

        for r in rows:
            eid = int(r["episode_id"])
            fidx = int(r["frame_idx"])
            ep_feats = reader.load_episode_vlm_features(eid)
            feats_list.append(ep_feats[fidx])
            states_list.append(np.asarray(r["state"], dtype=np.float32))
            tidx_list.append(self.task_id_to_index[int(r["task_id"])])
            returns_list.append(float(r["mc_return_norm"]))
            ep_ids_list.append(eid)
            frame_idxs_list.append(fidx)
            succ_list.append(1 if r["episode_success"] else 0)

        self.features = torch.from_numpy(np.stack(feats_list, axis=0)).float()
        self.states = torch.from_numpy(np.stack(states_list, axis=0)).float()
        self.task_indices = torch.tensor(tidx_list, dtype=torch.long)
        self.returns = torch.tensor(returns_list, dtype=torch.float32)
        self.episode_ids = np.asarray(ep_ids_list, dtype=np.int64)
        self.frame_indices = np.asarray(frame_idxs_list, dtype=np.int64)
        self.episode_success = np.asarray(succ_list, dtype=np.int8)

    @property
    def feature_dim(self) -> int:
        return int(self.features.shape[-1])

    @property
    def state_dim(self) -> int:
        return int(self.states.shape[-1])

    @property
    def num_tasks(self) -> int:
        return len(self.task_id_to_index)

    def __len__(self) -> int:
        return int(self.features.shape[0])

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        return {
            "vlm_feature": self.features[idx],
            "state": self.states[idx],
            "task_index": self.task_indices[idx],
            "target_return": self.returns[idx],
            "episode_id": int(self.episode_ids[idx]),
            "frame_idx": int(self.frame_indices[idx]),
            "episode_success": int(self.episode_success[idx]),
        }


class RecapTransitionDataset(Dataset):
    """Action-chunk dataset for RECAP (advantage-conditioned) and Filtered-BC training.

    Builds exact `chunk_size`-length action windows with terminal action-padding (repeating final
    zero-delta + gripper hold action at episode boundaries) and applies stochastic advantage
    label dropout so the trained Pi0.5 model preserves both conditional and unconditional branches.
    """

    def __init__(
        self,
        reader: RolloutDatasetReader,
        episode_ids: Sequence[int],
        chunk_size: int = 50,
        mode: str = "recap",             # "recap" | "filtered_bc" | "sft"
        advantage_dropout: float = 0.30,
        negative_loss_weight: float = 1.0,
        seed: int = 42,
    ) -> None:
        if mode not in ("recap", "filtered_bc", "sft"):
            raise ValueError(f"Unsupported mode '{mode}'")
        self.reader = reader
        self.chunk_size = int(chunk_size)
        self.mode = mode
        self.advantage_dropout = float(advantage_dropout)
        self.negative_loss_weight = float(negative_loss_weight)
        self.rng = np.random.default_rng(seed)

        ep_set = set(int(e) for e in episode_ids)
        by_ep: Dict[int, List[Dict[str, Any]]] = defaultdict(list)
        for r in reader.frames:
            eid = int(r["episode_id"])
            if eid in ep_set:
                by_ep[eid].append(r)

        self._ep_frames: Dict[int, List[Dict[str, Any]]] = {}
        self._ep_actions: Dict[int, np.ndarray] = {}
        self._samples: List[Tuple[int, int]] = []

        for eid, rows in sorted(by_ep.items()):
            rows.sort(key=lambda x: int(x["frame_idx"]))
            if mode == "filtered_bc" and not bool(rows[0]["episode_success"]):
                continue
            self._ep_frames[eid] = rows
            self._ep_actions[eid] = np.asarray([r["action"] for r in rows], dtype=np.float32)
            for t in range(len(rows)):
                self._samples.append((eid, t))

        if not self._samples:
            raise ValueError(f"No samples available for mode='{mode}' in given episodes")

    def __len__(self) -> int:
        return len(self._samples)

    def _build_action_chunk(self, eid: int, t: int) -> np.ndarray:
        acts = self._ep_actions[eid]
        T, D = acts.shape
        end = min(T, t + self.chunk_size)
        chunk = acts[t:end]
        if len(chunk) < self.chunk_size:
            pad_n = self.chunk_size - len(chunk)
            # Zero-delta arm hold + preserve terminal gripper command
            pad_act = np.zeros((1, D), dtype=np.float32)
            if D >= 7:
                pad_act[0, -1] = acts[-1, -1]
            chunk = np.concatenate([chunk, np.repeat(pad_act, pad_n, axis=0)], axis=0)
        return chunk.astype(np.float32)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        eid, t = self._samples[idx]
        row = self._ep_frames[eid][t]
        ag, wr = self.reader.load_frame_images(row)

        adv_bin = int(row.get("advantage_bin", 1))
        if self.mode == "recap":
            if self.rng.random() < self.advantage_dropout:
                adv_mode = "uncond"
                weight = 1.0
            elif adv_bin == 1:
                adv_mode = "positive"
                weight = 1.0
            else:
                adv_mode = "negative"
                weight = self.negative_loss_weight
        else:
            adv_mode = "uncond"
            weight = 1.0

        return {
            "agentview_rgb": torch.from_numpy(ag).permute(2, 0, 1).float() / 255.0,
            "wrist_rgb": torch.from_numpy(wr).permute(2, 0, 1).float() / 255.0,
            "state": torch.tensor(row["state"], dtype=torch.float32),
            "action": torch.from_numpy(self._build_action_chunk(eid, t)),
            "task": str(row["task_description"]),
            "advantage_mode": adv_mode,
            "advantage_bin": adv_bin,
            "sample_weight": float(weight),
            "episode_id": eid,
            "frame_idx": t,
        }
