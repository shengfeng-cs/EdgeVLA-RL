"""Unit tests for 100% open-source HF LIBERO metadata filtering, q01/q99 stats, and D_0 merging."""

from pathlib import Path

import numpy as np
import torch

from edgevla_rl.data.open_source_demos import (
    ensure_quantile_stats,
    load_norm_stats,
    merge_open_source_demos_into_dataset,
    save_norm_stats,
    select_episode_ids_from_metadata,
)
from edgevla_rl.data.schema import RolloutDatasetReader, RolloutDatasetWriter, verify_dataset_integrity
from edgevla_rl.envs.parallel_sampler import CollectedEpisode, CollectedTransition


def test_selective_metadata_episode_picker():
    meta_rows = [
        {"episode_index": 0, "tasks": ["put both the alphabet soup and the tomato sauce in the basket"]},
        {"episode_index": 1, "tasks": ["put both the alphabet soup and the tomato sauce in the basket"]},
        {"episode_index": 2, "tasks": ["put both the alphabet soup and the tomato sauce in the basket"]},
        {"episode_index": 3, "tasks": ["put both the alphabet soup and the tomato sauce in the basket"]},
        {"episode_index": 10, "tasks": ["put both the cream cheese box and the butter in the basket"]},
        {"episode_index": 11, "tasks": ["put both the cream cheese box and the butter in the basket"]},
        {"episode_index": 20, "tasks": ["turn on the stove and put the moka pot on it"]},
    ]
    selected, ep_to_tid = select_episode_ids_from_metadata(
        meta_rows,
        task_substrings=["alphabet soup", "cream cheese"],
        demos_per_task=2,
        task_id_map=[0, 1],
    )
    assert selected == [0, 1, 10, 11]
    assert ep_to_tid == {0: 0, 1: 0, 10: 1, 11: 1}


def test_ensure_quantile_stats_and_persistence(tmp_path: Path):
    # Case 1: raw stats lack q01/q99 -> computed cleanly from sampled arrays
    raw = {"observation.state": {"min": [-1.0] * 8, "max": [1.0] * 8}}
    rng = np.random.default_rng(0)
    states = rng.uniform(-0.5, 0.5, size=(200, 8)).astype(np.float32)
    actions = rng.uniform(-1.0, 1.0, size=(200, 7)).astype(np.float32)

    stats = ensure_quantile_stats(raw, states_sample=states, actions_sample=actions)
    assert "q01" in stats["observation.state"] and "q99" in stats["observation.state"]
    assert "q01" in stats["action"] and "q99" in stats["action"]
    assert stats["observation.state"]["q01"].shape == (8,)
    assert stats["action"]["q99"].shape == (7,)

    pt_path = save_norm_stats(stats, tmp_path)
    reloaded = load_norm_stats(pt_path)
    assert torch.allclose(reloaded["action"]["q01"], stats["action"]["q01"])
    assert (tmp_path / "libero_norm_stats.json").is_file()


def test_merge_open_source_demos_into_rollout_pool(tmp_path: Path):
    demo_dir = tmp_path / "demos"
    rollout_dir = tmp_path / "rollouts"

    w = RolloutDatasetWriter(demo_dir)
    img = np.full((16, 16, 3), 120, dtype=np.uint8)
    trs = [
        CollectedTransition(
            agentview_rgb=img,
            wrist_rgb=img,
            state=np.zeros(8, dtype=np.float32),
            action=np.zeros(7, dtype=np.float32),
            is_intervention=False,
            vlm_feature=None,
        )
        for _ in range(5)
    ]
    w.add_episode(
        CollectedEpisode(
            suite_name="libero_10",
            task_id=0,
            task_name="os_demo_task_0",
            task_description="open source demo task",
            episode_idx=0,
            seed=99,
            success=True,
            terminated_reason="success",
            max_steps=520,
            transitions=trs,
        ),
        source="open_source_demo",
    )
    w.flush()

    added = merge_open_source_demos_into_dataset(demo_dir, rollout_dir, adapter=None)
    assert added == 1
    check = verify_dataset_integrity(rollout_dir)
    assert check["ok"] is True
    reader = RolloutDatasetReader(rollout_dir)
    assert reader.episodes[0]["source"] == "open_source_demo"
    assert reader.episodes[0]["episode_success"] is True
