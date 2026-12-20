"""Rollout data contract, RECAP return/advantage computation, and episode-split datasets."""

from edgevla_rl.data.dataset import (
    RecapTransitionDataset,
    ValueFeatureDataset,
    split_episodes_train_val,
)
from edgevla_rl.data.open_source_demos import (
    DEFAULT_OPEN_SOURCE_LIBERO_DATASET,
    ensure_quantile_stats,
    export_open_source_lerobot_demos,
    load_norm_stats,
    merge_open_source_demos_into_dataset,
    save_norm_stats,
    select_episode_ids_from_metadata,
)
from edgevla_rl.data.returns import (
    binarize_advantages_per_task,
    bins_to_expected_value,
    compute_nstep_advantages,
    compute_normalized_mc_returns,
    hl_gauss_targets,
)
from edgevla_rl.data.schema import (
    RolloutDatasetReader,
    RolloutDatasetWriter,
    verify_dataset_integrity,
)

__all__ = [
    "RecapTransitionDataset",
    "RolloutDatasetReader",
    "RolloutDatasetWriter",
    "ValueFeatureDataset",
    "binarize_advantages_per_task",
    "bins_to_expected_value",
    "compute_nstep_advantages",
    "compute_normalized_mc_returns",
    "hl_gauss_targets",
    "split_episodes_train_val",
    "verify_dataset_integrity",
]
