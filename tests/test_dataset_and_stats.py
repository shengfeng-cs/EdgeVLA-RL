"""Unit tests for Parquet+JPEG dataset contract, episode-level splits, and Wilson/Holm stats."""

from pathlib import Path

import numpy as np

from edgevla_rl.data.dataset import RecapTransitionDataset, split_episodes_train_val
from edgevla_rl.data.schema import RolloutDatasetReader, RolloutDatasetWriter, verify_dataset_integrity
from edgevla_rl.envs.parallel_sampler import CollectedEpisode, CollectedTransition
from edgevla_rl.eval.stats import (
    compare_condition_groups,
    holm_bonferroni_adjust,
    paired_permutation_test,
    wilson_ci,
)


def _make_ep(ep_idx: int, task_id: int, success: bool, length: int = 8) -> CollectedEpisode:
    trs = []
    for t in range(length):
        img = np.full((16, 16, 3), (ep_idx * 17 + t) % 255, dtype=np.uint8)
        trs.append(
            CollectedTransition(
                agentview_rgb=img,
                wrist_rgb=img,
                state=np.full(8, float(t), dtype=np.float32),
                action=np.array([0.1, -0.1, 0.0, 0.0, 0.0, 0.0, -1.0], dtype=np.float32),
                is_intervention=False,
                vlm_feature=np.full(16, float(t), dtype=np.float16),
            )
        )
    return CollectedEpisode(
        suite_name="libero_10",
        task_id=task_id,
        task_name=f"t{task_id}",
        task_description=f"task {task_id}",
        episode_idx=ep_idx,
        seed=ep_idx,
        success=success,
        terminated_reason="success" if success else "timeout",
        max_steps=20,
        transitions=trs,
    )


def test_dataset_roundtrip_episode_split_and_filtered_bc(tmp_path: Path):
    ds_dir = tmp_path / "rollouts"
    w = RolloutDatasetWriter(ds_dir)
    for i in range(10):
        w.add_episode(_make_ep(i, task_id=i % 2, success=(i % 2 == 0), length=6))
    manifest = w.flush()
    assert manifest["num_episodes"] == 10
    assert manifest["num_frames"] == 60

    check = verify_dataset_integrity(ds_dir, sample_frames=5)
    assert check["ok"] is True

    reader = RolloutDatasetReader(ds_dir)
    tr_ids, va_ids = split_episodes_train_val(reader.episodes, val_fraction=0.2, seed=42)
    assert set(tr_ids).isdisjoint(set(va_ids))
    assert len(tr_ids) + len(va_ids) == 10

    # Filtered-BC keeps only successful episodes (5 episodes * 6 frames = 30)
    ds_fbc = RecapTransitionDataset(reader, list(range(10)), chunk_size=12, mode="filtered_bc")
    assert len(ds_fbc) == 30
    sample = ds_fbc[0]
    assert sample["action"].shape == (12, 7)
    assert sample["advantage_mode"] == "uncond"

    # RECAP keeps ALL episodes (60 frames) and applies stochastic advantage dropout
    ds_recap = RecapTransitionDataset(reader, list(range(10)), chunk_size=12, mode="recap", advantage_dropout=0.3)
    assert len(ds_recap) == 60
    modes = {ds_recap[i]["advantage_mode"] for i in range(len(ds_recap))}
    assert "positive" in modes and "negative" in modes and "uncond" in modes


def test_wilson_ci_paired_permutation_and_holm():
    lo, hi = wilson_ci(27, 30)
    assert 0.73 <= lo <= 0.76 and 0.96 <= hi <= 0.98

    # Strong paired gain: 10/10 vs 2/10 -> exact permutation p < 0.01
    perm = paired_permutation_test([1] * 10, [1, 1] + [0] * 8)
    assert np.isclose(perm["mean_diff"], 0.8)
    assert perm["p_value"] < 0.01

    # Holm step-down adjustment
    adj = holm_bonferroni_adjust([0.01, 0.04, 0.03])
    assert np.allclose(adj, [0.03, 0.06, 0.06])

    # Group comparison & Condition-Flip sanity check
    def _mock_group(name: str, outcomes):
        eps = [
            {"task_id": 0, "seed": 1000 + i, "success": bool(ok), "steps_completed": 100}
            for i, ok in enumerate(outcomes)
        ]
        sr = sum(outcomes) / len(outcomes)
        return {
            "summary": {
                "group_name": name,
                "success_rate": sr,
                "mean_steps_success": 100.0,
                "mean_jerk": 0.05,
                "peak_vram_mb": 5000.0,
            },
            "episodes": eps,
        }

    report = compare_condition_groups(
        {
            "base_sft": _mock_group("base_sft", [1, 1, 1, 0, 0, 0, 0, 0, 0, 0]),
            "recap_auto_pos": _mock_group("recap_auto_pos", [1, 1, 1, 1, 1, 1, 1, 1, 1, 0]),
            "recap_auto_uncond": _mock_group("recap_auto_uncond", [1, 1, 1, 1, 1, 0, 0, 0, 0, 0]),
            "recap_auto_neg": _mock_group("recap_auto_neg", [1, 0, 0, 0, 0, 0, 0, 0, 0, 0]),
        },
        baseline_name="base_sft",
    )
    assert report["condition_flip_check"]["sanity_passed"] is True
    assert report["condition_flip_check"]["pos_minus_neg"] == 0.8
    assert "| Group |" in report["markdown_table"]
