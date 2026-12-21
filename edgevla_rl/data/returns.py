"""Exact RECAP (pi*0.6) normalized returns, HL-Gauss 201-bin targets, and advantage computation.

Fixes two subtle bugs common in naive reproductions:
  1. Consistent normalized return scale: per-step reward r_t = -1 / T_max, terminal success = 0,
     terminal failure = -fail_penalty_ratio (default 1.0), matching V_phi in [-1, 0].
  2. Exact terminal boundary truncation for N-step lookahead: when t + N >= T, use the true
     Monte Carlo return G_t - V(o_t) instead of bootstrapping past episode termination.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple

import numpy as np
from scipy.special import erf
import torch


def compute_normalized_mc_returns(
    episode_len: int,
    max_steps: int,
    success: bool,
    fail_penalty_ratio: float = 1.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Compute per-step normalized rewards r_t and Monte Carlo returns G_t in [-1, 0].

    Matches pi*0.6 (arXiv:2511.14759, Sec. V-C):
      - Intermediate step: r_t = -1 / T_max
      - Successful terminal step: r_{T-1} = 0
      - Failed / timeout terminal step: r_{T-1} = -fail_penalty_ratio (clamped so G_t in [-1, 0])
    """
    if episode_len <= 0:
        raise ValueError(f"episode_len must be > 0, got {episode_len}")
    if max_steps <= 0:
        raise ValueError(f"max_steps must be > 0, got {max_steps}")

    rewards = np.full((episode_len,), -1.0 / float(max_steps), dtype=np.float32)
    if success:
        rewards[-1] = 0.0
    else:
        rewards[-1] = -float(fail_penalty_ratio)

    # Reverse cumulative sum for exact Monte Carlo return-to-go
    mc_returns = np.cumsum(rewards[::-1], dtype=np.float64)[::-1]
    mc_returns = np.clip(mc_returns, -1.0, 0.0).astype(np.float32)
    return rewards, mc_returns


def hl_gauss_targets(
    values: torch.Tensor,
    num_bins: int = 201,
    vmin: float = -1.0,
    vmax: float = 0.0,
    sigma_bins: float = 1.5,
) -> torch.Tensor:
    """Construct smooth HL-Gauss (Histogram Loss) categorical targets over `num_bins` support.

    If `sigma_bins <= 0`, falls back to exact linear two-hot projection onto adjacent bins.
    """
    if num_bins < 2:
        raise ValueError("num_bins must be >= 2")
    v = torch.clamp(values.float(), vmin, vmax)
    bin_width = (vmax - vmin) / float(num_bins - 1)

    if sigma_bins <= 0.0:
        scaled = (v - vmin) / bin_width
        lo = torch.floor(scaled).long().clamp(0, num_bins - 1)
        hi = (lo + 1).clamp(0, num_bins - 1)
        w_hi = scaled - lo.float()
        probs = torch.zeros((*v.shape, num_bins), device=v.device, dtype=torch.float32)
        probs.scatter_add_(-1, lo.unsqueeze(-1), (1.0 - w_hi).unsqueeze(-1))
        probs.scatter_add_(-1, hi.unsqueeze(-1), w_hi.unsqueeze(-1))
        return probs

    # Bin edges span [vmin - bw/2, vmax + bw/2] so bin centers lie exactly on linspace(vmin, vmax, num_bins)
    edges = torch.linspace(
        vmin - 0.5 * bin_width,
        vmax + 0.5 * bin_width,
        num_bins + 1,
        device=v.device,
        dtype=torch.float32,
    )
    sigma = float(sigma_bins) * bin_width
    inv_sqrt2_sigma = 1.0 / (np.sqrt(2.0) * sigma)

    cdf = 0.5 * (1.0 + torch.erf((edges.view(*([1] * v.ndim), -1) - v.unsqueeze(-1)) * inv_sqrt2_sigma))
    probs = (cdf[..., 1:] - cdf[..., :-1]).clamp(min=0.0)
    probs = probs / probs.sum(dim=-1, keepdim=True).clamp(min=1e-12)
    return probs


def hl_gauss_targets_np(
    values: np.ndarray,
    num_bins: int = 201,
    vmin: float = -1.0,
    vmax: float = 0.0,
    sigma_bins: float = 1.5,
) -> np.ndarray:
    """NumPy version of HL-Gauss targets for offline diagnostics."""
    v = np.clip(np.asarray(values, dtype=np.float64), vmin, vmax)
    bin_width = (vmax - vmin) / float(num_bins - 1)
    edges = np.linspace(vmin - 0.5 * bin_width, vmax + 0.5 * bin_width, num_bins + 1)
    sigma = float(sigma_bins) * bin_width
    cdf = 0.5 * (1.0 + erf((edges[None, :] - v[:, None]) / (np.sqrt(2.0) * sigma)))
    probs = np.clip(cdf[:, 1:] - cdf[:, :-1], 0.0, None)
    probs /= np.clip(probs.sum(axis=-1, keepdims=True), 1e-12, None)
    return probs.astype(np.float32)


def bins_to_expected_value(
    logits: torch.Tensor,
    vmin: float = -1.0,
    vmax: float = 0.0,
) -> torch.Tensor:
    """Compute scalar expected value V = sum_b softmax(logits)_b * v_b."""
    num_bins = logits.shape[-1]
    support = torch.linspace(vmin, vmax, num_bins, device=logits.device, dtype=torch.float32)
    probs = torch.softmax(logits.float(), dim=-1)
    return torch.sum(probs * support, dim=-1)


def compute_nstep_advantages(
    rewards: np.ndarray,
    values_pred: np.ndarray,
    mc_returns: np.ndarray,
    lookahead_n: int = 30,
) -> np.ndarray:
    """Compute boundary-exact N-step advantage A_t on a single episode.

    For t + N < T:  A_t = sum_{k=0}^{N-1} r_{t+k} + V(o_{t+N}) - V(o_t)
    For t + N >= T: A_t = G_t - V(o_t)  (exact terminal return, no invalid bootstrap)
    """
    r = np.asarray(rewards, dtype=np.float64)
    v = np.asarray(values_pred, dtype=np.float64)
    g = np.asarray(mc_returns, dtype=np.float64)
    T = len(r)
    if not (len(v) == T and len(g) == T):
        raise ValueError(f"Length mismatch: rewards={len(r)}, values={len(v)}, mc_returns={len(g)}")
    if lookahead_n <= 0:
        return (g - v).astype(np.float32)

    # Prefix sums for O(T) windowed reward sums
    prefix = np.concatenate([[0.0], np.cumsum(r)])
    adv = np.empty((T,), dtype=np.float64)
    for t in range(T):
        end = t + lookahead_n
        if end < T:
            r_sum = prefix[end] - prefix[t]
            adv[t] = r_sum + v[end] - v[t]
        else:
            adv[t] = g[t] - v[t]
    return adv.astype(np.float32)


@dataclass
class TaskAdvantageStats:
    task_id: int
    total_frames: int
    threshold: float
    positive_frames: int
    intervention_forced_frames: int
    positive_fraction: float
    mean_pos_adv: float
    mean_neg_adv: float


def binarize_advantages_per_task(
    task_ids: np.ndarray,
    advantages: np.ndarray,
    is_intervention: np.ndarray | None = None,
    positive_quantile: float = 0.35,
    force_intervention_positive: bool = True,
    min_threshold: float | None = None,
) -> Tuple[np.ndarray, Dict[int, TaskAdvantageStats]]:
    """Compute per-task quantile threshold eps_l and binary indicator I_t = 1(A_t >= eps_l).

    Matches RECAP Sec. IV-B: per-task thresholding prevents easy tasks from becoming all-positive
    and hard tasks from becoming all-negative. Human/teacher intervention frames are optionally
    forced to I_t = 1.
    """
    if not (0.0 < positive_quantile < 1.0):
        raise ValueError(f"positive_quantile must be in (0, 1), got {positive_quantile}")

    tids = np.asarray(task_ids, dtype=np.int64)
    advs = np.asarray(advantages, dtype=np.float64)
    interv = (
        np.asarray(is_intervention, dtype=bool)
        if is_intervention is not None
        else np.zeros_like(tids, dtype=bool)
    )
    if not (len(tids) == len(advs) == len(interv)):
        raise ValueError("task_ids, advantages, and is_intervention must share the same length")

    bins_out = np.zeros(len(tids), dtype=np.int8)
    stats: Dict[int, TaskAdvantageStats] = {}

    for tid in sorted(set(int(x) for x in tids.tolist())):
        mask = tids == tid
        task_adv = advs[mask]
        task_int = interv[mask]
        # Compute quantile on non-intervention frames if enough exist, else all frames
        ref_adv = task_adv[~task_int] if np.sum(~task_int) >= 10 else task_adv
        eps = float(np.quantile(ref_adv, 1.0 - positive_quantile))
        if min_threshold is not None:
            eps = max(float(min_threshold), eps)

        pos = task_adv >= eps
        forced_count = 0
        if force_intervention_positive:
            forced_count = int(np.sum(task_int & (~pos)))
            pos = pos | task_int

        bins_out[mask] = pos.astype(np.int8)
        pos_vals = task_adv[pos]
        neg_vals = task_adv[~pos]
        stats[tid] = TaskAdvantageStats(
            task_id=tid,
            total_frames=int(np.sum(mask)),
            threshold=round(eps, 6),
            positive_frames=int(np.sum(pos)),
            intervention_forced_frames=forced_count,
            positive_fraction=round(float(np.mean(pos)), 4),
            mean_pos_adv=round(float(np.mean(pos_vals)), 6) if len(pos_vals) > 0 else 0.0,
            mean_neg_adv=round(float(np.mean(neg_vals)), 6) if len(neg_vals) > 0 else 0.0,
        )

    return bins_out, stats
