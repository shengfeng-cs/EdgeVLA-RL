"""Open-source HuggingFace LeRobot LIBERO demo importer & q01/q99 quantile stats builder.

Guarantees 100% open-source bootstrapping (zero personal/real-robot data required):
  - Default open-source dataset: `HuggingFaceVLA/libero` (1,693 episodes, 40 LIBERO tasks)
  - Pulls only lightweight `meta/` first via `LeRobotDatasetMetadata` to pick `demos_per_task`
    episodes per target task, downloading ONLY those selected episodes to protect AutoDL disk space.
  - Builds/validates `q01`/`q99` quantile normalization stats required when cold-starting from
    `lerobot/pi05_base`.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import torch

from edgevla_rl.data.schema import RolloutDatasetReader, RolloutDatasetWriter, verify_dataset_integrity
from edgevla_rl.envs.parallel_sampler import CollectedEpisode, CollectedTransition


DEFAULT_OPEN_SOURCE_LIBERO_DATASET = "HuggingFaceVLA/libero"


def _extract_episode_task_text(ep_row: Dict[str, Any]) -> str:
    """Handle both LeRobot v2/v3 metadata column styles (`tasks`: list[str] | str)."""
    tasks = ep_row.get("tasks", ep_row.get("task", ""))
    if isinstance(tasks, (list, tuple)):
        return " ".join(str(x) for x in tasks)
    return str(tasks)


def _norm_text(s: str) -> str:
    import re

    return re.sub(r"[^a-z0-9]+", " ", s.lower()).strip()


def select_episode_ids_from_metadata(
    episodes_meta: Iterable[Dict[str, Any]],
    task_substrings: Sequence[str],
    demos_per_task: int = 3,
    task_id_map: Optional[Sequence[int]] = None,
) -> Tuple[List[int], Dict[int, int]]:
    """Select up to `demos_per_task` episode indices per task substring from LeRobot metadata.

    Returns:
      - `selected_ep_ids`: sorted list of source dataset `episode_index` values to download
      - `ep_to_target_task_id`: mapping from source `episode_index` -> local target `task_id`
    """
    if demos_per_task <= 0:
        raise ValueError(f"demos_per_task must be > 0, got {demos_per_task}")
    tids = list(task_id_map) if task_id_map is not None else list(range(len(task_substrings)))
    if len(tids) != len(task_substrings):
        raise ValueError("task_id_map must match length of task_substrings")

    norm_subs = [_norm_text(s) for s in task_substrings]
    counts: Dict[int, int] = {tid: 0 for tid in tids}
    selected: List[int] = []
    ep_to_tid: Dict[int, int] = {}

    for row in episodes_meta:
        if all(c >= demos_per_task for c in counts.values()):
            break
        ep_idx = int(row["episode_index"])
        text = _norm_text(_extract_episode_task_text(row))
        for sub, tid in zip(norm_subs, tids, strict=True):
            if counts[tid] < demos_per_task and sub and (sub in text or text in sub):
                selected.append(ep_idx)
                ep_to_tid[ep_idx] = tid
                counts[tid] += 1
                break

    return sorted(selected), ep_to_tid


def ensure_quantile_stats(
    raw_stats: Optional[Dict[str, Dict[str, Any]]],
    states_sample: Optional[np.ndarray] = None,
    actions_sample: Optional[np.ndarray] = None,
) -> Dict[str, Dict[str, torch.Tensor]]:
    """Ensure `observation.state` and `action` contain `q01` and `q99` tensors for PI05Policy.

    Uses the full open-source dataset stats when available; falls back to empirical quantiles on
    sampled arrays or `min`/`max` bounds if `q01`/`q99` are absent in older metadata files.
    """
    out: Dict[str, Dict[str, torch.Tensor]] = {}
    if raw_stats:
        for feat_key, feat_stats in raw_stats.items():
            out[feat_key] = {}
            for stat_name, val in feat_stats.items():
                out[feat_key][stat_name] = torch.as_tensor(val, dtype=torch.float32).clone()

    for key, arr in (("observation.state", states_sample), ("action", actions_sample)):
        if key not in out:
            out[key] = {}
        entry = out[key]
        if "q01" not in entry or "q99" not in entry:
            if arr is not None and len(arr) >= 2:
                q01 = np.quantile(arr, 0.01, axis=0).astype(np.float32)
                q99 = np.quantile(arr, 0.99, axis=0).astype(np.float32)
                entry["q01"] = torch.from_numpy(q01)
                entry["q99"] = torch.from_numpy(q99)
            elif "min" in entry and "max" in entry:
                entry["q01"] = entry["min"].float().clone()
                entry["q99"] = entry["max"].float().clone()
            else:
                raise ValueError(f"Cannot derive q01/q99 for '{key}': missing both dataset stats and sample array.")
    return out


def save_norm_stats(stats: Dict[str, Dict[str, torch.Tensor]], out_dir: Path | str) -> Path:
    """Save quantile normalization stats as both `.pt` (exact tensors) and `.json` (human audit)."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    pt_path = out / "libero_norm_stats.pt"
    torch.save(stats, pt_path)
    json_payload = {
        k: {sk: sv.detach().cpu().tolist() for sk, sv in v.items()}
        for k, v in stats.items()
    }
    (out / "libero_norm_stats.json").write_text(json.dumps(json_payload, indent=2), encoding="utf-8")
    return pt_path


def load_norm_stats(stats_path: Path | str) -> Dict[str, Dict[str, torch.Tensor]]:
    return torch.load(Path(stats_path), map_location="cpu", weights_only=False)


def _iter_episodes_meta_rows(meta_episodes: Any) -> List[Dict[str, Any]]:
    """Normalize LeRobot `meta.episodes` (HF Dataset, dict-of-dicts, or list) to list[dict]."""
    if isinstance(meta_episodes, dict):
        rows = []
        for k, v in meta_episodes.items():
            row = dict(v)
            row.setdefault("episode_index", int(k))
            rows.append(row)
        return rows
    return [dict(meta_episodes[i]) for i in range(len(meta_episodes))]


def export_open_source_lerobot_demos(
    hf_dataset_repo: str = DEFAULT_OPEN_SOURCE_LIBERO_DATASET,
    task_substrings: Sequence[str] = (),
    task_ids: Optional[Sequence[int]] = None,
    demos_per_task: int = 3,
    out_dataset_dir: Path | str = Path("runs/track_a/open_source_demos"),
    suite_name: str = "libero_10",
    max_steps: int = 520,
) -> Dict[str, Any]:
    """Selectively download low-shot open-source LIBERO demos from HuggingFace into EdgeVLA-RL format."""
    from lerobot.datasets.lerobot_dataset import LeRobotDataset, LeRobotDatasetMetadata  # type: ignore

    out_dir = Path(out_dataset_dir)
    meta = LeRobotDatasetMetadata(hf_dataset_repo)
    ep_rows = _iter_episodes_meta_rows(meta.episodes)

    if not task_substrings:
        # Fallback: take first `demos_per_task` episodes of first 3 unique tasks
        seen_tasks: List[str] = []
        for r in ep_rows:
            t = _extract_episode_task_text(r).strip()
            if t and t not in seen_tasks:
                seen_tasks.append(t)
            if len(seen_tasks) >= 3:
                break
        task_substrings = seen_tasks

    selected_ep_ids, ep_to_tid = select_episode_ids_from_metadata(
        ep_rows,
        task_substrings=task_substrings,
        demos_per_task=demos_per_task,
        task_id_map=task_ids,
    )
    if not selected_ep_ids:
        raise RuntimeError(f"No episodes in '{hf_dataset_repo}' matched task substrings: {list(task_substrings)}")

    # Selective download: ONLY pulls the selected episode files, not all 1,693 episodes!
    ds = LeRobotDataset(hf_dataset_repo, episodes=selected_ep_ids)
    writer = RolloutDatasetWriter(out_dir, jpeg_quality=92, fail_penalty_ratio=1.0)

    # Group downloaded frame indices by source episode_index
    ep_to_frames: Dict[int, List[int]] = {}
    hf_ep_col = ds.hf_dataset["episode_index"]
    for idx, eid in enumerate(hf_ep_col):
        ep_to_frames.setdefault(int(eid), []).append(idx)

    all_states: List[np.ndarray] = []
    all_actions: List[np.ndarray] = []
    per_tid_written: Dict[int, int] = {}

    for src_eid in selected_ep_ids:
        frame_idxs = ep_to_frames.get(src_eid, [])
        if not frame_idxs:
            continue
        target_tid = ep_to_tid[src_eid]
        transitions: List[CollectedTransition] = []
        task_text = ""

        for fi in frame_idxs:
            item = ds[fi]
            if not task_text:
                task_text = str(item.get("task", ""))
            vis_keys = [k for k in item.keys() if "image" in k.lower()]
            wr_key = next((k for k in vis_keys if any(w in k.lower() for w in ("wrist", "hand", "image2"))), None)
            ag_key = next((k for k in vis_keys if k != wr_key), vis_keys[0])
            wr_key = wr_key or ag_key

            def _to_uint8_hwc(val: Any) -> np.ndarray:
                if isinstance(val, torch.Tensor):
                    arr = val.detach().cpu().numpy()
                    if arr.ndim == 3 and arr.shape[0] == 3:
                        arr = np.transpose(arr, (1, 2, 0))
                    if arr.dtype != np.uint8:
                        arr = (arr * 255.0 if arr.max() <= 1.0 else arr).clip(0, 255).astype(np.uint8)
                    return np.ascontiguousarray(arr)
                arr = np.array(val, dtype=np.uint8, copy=True)
                return np.ascontiguousarray(arr)

            ag = _to_uint8_hwc(item[ag_key])
            wr = _to_uint8_hwc(item[wr_key])
            st = item["observation.state"].numpy().astype(np.float32)
            act = item["action"].numpy().astype(np.float32)[:7]

            all_states.append(st)
            all_actions.append(act)
            transitions.append(
                CollectedTransition(
                    agentview_rgb=ag,
                    wrist_rgb=wr,
                    state=st,
                    action=act,
                    is_intervention=False,
                    vlm_feature=None,
                )
            )

        local_idx = per_tid_written.get(target_tid, 0)
        ep = CollectedEpisode(
            suite_name=suite_name,
            task_id=target_tid,
            task_name=f"os_demo_task_{target_tid}",
            task_description=task_text,
            episode_idx=local_idx,
            seed=src_eid,
            success=True,
            terminated_reason="success",
            max_steps=max_steps,
            transitions=transitions,
        )
        writer.add_episode(ep, source="open_source_demo", round_idx=0)
        per_tid_written[target_tid] = local_idx + 1

    manifest = writer.flush()
    verify_dataset_integrity(out_dir)

    # Derive full LIBERO q01/q99 stats (preferring full 1,693-ep meta.stats over tiny low-shot subset)
    norm_stats = ensure_quantile_stats(
        meta.stats,
        states_sample=np.stack(all_states, axis=0) if all_states else None,
        actions_sample=np.stack(all_actions, axis=0) if all_actions else None,
    )
    stats_path = save_norm_stats(norm_stats, out_dir)
    return {
        "hf_dataset_repo": hf_dataset_repo,
        "selected_source_episodes": selected_ep_ids,
        "per_task_episodes": {str(k): v for k, v in sorted(per_tid_written.items())},
        "norm_stats_path": str(stats_path),
        "manifest": manifest,
    }


def merge_open_source_demos_into_dataset(
    demo_dir: Path | str,
    target_dir: Path | str,
    adapter: Optional[Any] = None,
    batch_size: int = 16,
) -> int:
    """Copy open-source demo episodes (D_0) into a rollout dataset and optionally extract VLM features."""
    from edgevla_rl.envs.libero_env import FormattedObs

    src = RolloutDatasetReader(demo_dir)
    writer = RolloutDatasetWriter(target_dir, jpeg_quality=92, fail_penalty_ratio=1.0)

    by_ep: Dict[int, List[Dict[str, Any]]] = {}
    for row in src.frames:
        by_ep.setdefault(int(row["episode_id"]), []).append(row)

    added = 0
    for ep_meta in src.episodes:
        eid = int(ep_meta["episode_id"])
        rows = sorted(by_ep[eid], key=lambda x: int(x["frame_idx"]))
        obs_list: List[FormattedObs] = []
        imgs_cache: List[Tuple[np.ndarray, np.ndarray]] = []
        for r in rows:
            ag, wr = src.load_frame_images(r)
            imgs_cache.append((ag, wr))
            obs_list.append(
                FormattedObs(
                    agentview_rgb=ag,
                    wrist_rgb=wr,
                    state=np.asarray(r["state"], dtype=np.float32),
                    task_description=str(r["task_description"]),
                    task_id=int(r["task_id"]),
                    suite_name=str(r["suite_name"]),
                )
            )

        feats_arr: Optional[np.ndarray] = None
        if adapter is not None:
            feat_chunks: List[np.ndarray] = []
            for start in range(0, len(obs_list), batch_size):
                sub = obs_list[start : start + batch_size]
                raw_b = adapter.build_raw_batch(sub, ["uncond"] * len(sub))
                proc_b = adapter.preprocess(raw_b) if adapter.preprocess is not None else raw_b
                pooled, _, _ = adapter.encode_vlm_prefix_and_cache(proc_b)
                feat_chunks.append(pooled.detach().cpu().numpy().astype(np.float16))
            feats_arr = np.concatenate(feat_chunks, axis=0)

        transitions = [
            CollectedTransition(
                agentview_rgb=imgs_cache[i][0],
                wrist_rgb=imgs_cache[i][1],
                state=obs_list[i].state,
                action=np.asarray(rows[i]["action"], dtype=np.float32)[:7],
                is_intervention=False,
                vlm_feature=feats_arr[i] if feats_arr is not None else None,
            )
            for i in range(len(rows))
        ]
        ep = CollectedEpisode(
            suite_name=str(ep_meta["suite_name"]),
            task_id=int(ep_meta["task_id"]),
            task_name=str(ep_meta["task_name"]),
            task_description=str(ep_meta["task_description"]),
            episode_idx=int(ep_meta["episode_id"]),
            seed=int(ep_meta["seed"]),
            success=True,
            terminated_reason="success",
            max_steps=int(ep_meta["max_steps"]),
            transitions=transitions,
        )
        writer.add_episode(ep, source="open_source_demo", round_idx=0)
        added += 1

    writer.flush()
    return added
