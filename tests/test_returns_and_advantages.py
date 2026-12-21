"""Unit tests for exact RECAP normalized returns, HL-Gauss bins, and boundary-exact N-step advantages."""

import numpy as np
import pytest
import torch

from edgevla_rl.data.returns import (
    binarize_advantages_per_task,
    bins_to_expected_value,
    compute_nstep_advantages,
    compute_normalized_mc_returns,
    hl_gauss_targets,
)


def test_normalized_mc_returns_success_and_failure():
    # Successful episode of length 100 with T_max = 500
    r_succ, g_succ = compute_normalized_mc_returns(episode_len=100, max_steps=500, success=True)
    assert r_succ.shape == (100,)
    assert np.isclose(r_succ[0], -1.0 / 500.0)
    assert np.isclose(r_succ[-1], 0.0)
    # Monotonically increasing to 0.0 at final step
    assert np.all(np.diff(g_succ) >= 0.0)
    assert np.isclose(g_succ[-1], 0.0)
    assert np.isclose(g_succ[0], -99.0 / 500.0, atol=1e-5)

    # Failed episode with fail_penalty_ratio=1.0 clamps returns to -1.0
    r_fail, g_fail = compute_normalized_mc_returns(episode_len=100, max_steps=500, success=False, fail_penalty_ratio=1.0)
    assert np.isclose(r_fail[-1], -1.0)
    assert np.allclose(g_fail, -1.0)


def test_hl_gauss_expected_value_recovery():
    vals = torch.tensor([-0.95, -0.75, -0.5, -0.25, -0.05], dtype=torch.float32)
    probs = hl_gauss_targets(vals, num_bins=201, vmin=-1.0, vmax=0.0, sigma_bins=1.5)
    assert probs.shape == (5, 201)
    assert torch.allclose(probs.sum(dim=-1), torch.ones(5), atol=1e-5)

    logits = torch.log(probs.clamp(min=1e-12))
    recovered = bins_to_expected_value(logits, vmin=-1.0, vmax=0.0)
    assert torch.allclose(recovered, vals, atol=5e-3)


def test_boundary_exact_nstep_advantages():
    # Episode T=5, T_max=10, success -> r = [-0.1, -0.1, -0.1, -0.1, 0.0], G = [-0.4, -0.3, -0.2, -0.1, 0.0]
    r, g = compute_normalized_mc_returns(episode_len=5, max_steps=10, success=True)
    v_pred = np.array([-0.5, -0.4, -0.25, -0.15, -0.02], dtype=np.float32)
    adv = compute_nstep_advantages(r, v_pred, g, lookahead_n=2)

    # Interior t=0 (end=2 < 5): r[0]+r[1] + V[2] - V[0] = -0.2 + (-0.25) - (-0.5) = +0.05
    assert np.isclose(adv[0], 0.05, atol=1e-5)
    # Interior t=2 (end=4 < 5): r[2]+r[3] + V[4] - V[2] = -0.2 + (-0.02) - (-0.25) = +0.03
    assert np.isclose(adv[2], 0.03, atol=1e-5)
    # Terminal boundary t=3 (end=5 >= 5): exact G[3] - V[3] = -0.1 - (-0.15) = +0.05
    assert np.isclose(adv[3], 0.05, atol=1e-5)
    # Terminal boundary t=4 (end=6 >= 5): exact G[4] - V[4] = 0.0 - (-0.02) = +0.02
    assert np.isclose(adv[4], 0.02, atol=1e-5)


def test_per_task_quantile_binarization_and_intervention_override():
    # Task 0 has high advantages [10..19], Task 1 has low advantages [-10..-1]
    tids = np.array([0] * 10 + [1] * 10)
    advs = np.concatenate([np.arange(10, 20, dtype=np.float32), np.arange(-10, 0, dtype=np.float32)])
    interv = np.zeros(20, dtype=bool)
    interv[10] = True  # Lowest advantage frame of Task 1 is an expert intervention

    bins, stats = binarize_advantages_per_task(
        tids, advs, is_intervention=interv, positive_quantile=0.3, force_intervention_positive=True
    )
    # Task 0 has ~30% positives; Task 1 also has its own positives (NOT all-zero despite negative values!)
    assert 2 <= stats[0].positive_frames <= 4
    assert 3 <= stats[1].positive_frames <= 5
    # Intervention frame forced to positive=1
    assert bins[10] == 1
    assert stats[1].intervention_forced_frames == 1

    # With min_threshold=0.0, strictly negative non-intervention advantages stay 0
    bins_clamped, stats_clamped = binarize_advantages_per_task(
        tids, advs, is_intervention=interv, positive_quantile=0.3, force_intervention_positive=True, min_threshold=0.0
    )
    assert stats_clamped[1].threshold == 0.0
    assert bins_clamped[10] == 1
    assert np.sum(bins_clamped[11:]) == 0
