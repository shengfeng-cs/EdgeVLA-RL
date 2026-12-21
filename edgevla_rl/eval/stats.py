"""Statistical comparison suite: 95% Wilson CI, exact/MC paired permutation tests & Holm correction.

Ensures every EdgeVLA-RL claim meets the same statistical rigor established in EdgeVLA-Bench
and RoboWindow Week 7 (reporting CIs, paired episode p-values, multiple-comparison adjusted
p-values, and Condition-Flip sanity verdicts).
"""

from __future__ import annotations

import itertools
import math
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np


def wilson_ci(successes: int, total: int, z: float = 1.959963984540054) -> Tuple[float, float]:
    """Compute exact 95% Wilson score confidence interval for a binomial proportion."""
    if total <= 0:
        return (0.0, 0.0)
    p = float(successes) / float(total)
    n = float(total)
    denom = 1.0 + (z * z) / n
    center = (p + (z * z) / (2.0 * n)) / denom
    half = (z / denom) * math.sqrt((p * (1.0 - p) / n) + (z * z) / (4.0 * n * n))
    return (round(max(0.0, center - half), 4), round(min(1.0, center + half), 4))


def paired_permutation_test(
    scores_a: Sequence[float],
    scores_b: Sequence[float],
    n_resamples: int = 10_000,
    seed: int = 42,
) -> Dict[str, float]:
    """Two-sided paired permutation test on `(scores_a - scores_b)`.

    Uses exact enumeration when `n <= 14` (at most 16,384 sign flips), else Monte Carlo sampling.
    """
    a = np.asarray(scores_a, dtype=np.float64)
    b = np.asarray(scores_b, dtype=np.float64)
    if len(a) != len(b) or len(a) == 0:
        raise ValueError("Paired permutation test requires non-empty equal-length sequences")

    diffs = a - b
    obs_diff = float(np.mean(diffs))
    if np.allclose(diffs, 0.0):
        return {"mean_diff": 0.0, "p_value": 1.0}

    n = len(diffs)
    if n <= 14:
        # Exact enumeration over all 2^n sign assignments
        extreme = 0
        total = 1 << n
        for signs in itertools.product((-1.0, 1.0), repeat=n):
            val = float(np.mean(diffs * np.asarray(signs)))
            if abs(val) >= abs(obs_diff) - 1e-12:
                extreme += 1
        p_val = extreme / float(total)
    else:
        rng = np.random.default_rng(seed)
        signs = rng.choice((-1.0, 1.0), size=(n_resamples, n))
        perm_means = np.mean(signs * diffs[None, :], axis=1)
        extreme = int(np.sum(np.abs(perm_means) >= abs(obs_diff) - 1e-12))
        p_val = (extreme + 1.0) / float(n_resamples + 1.0)

    return {"mean_diff": round(obs_diff, 5), "p_value": round(float(p_val), 6)}


def holm_bonferroni_adjust(p_values: Sequence[float]) -> List[float]:
    """Step-down Holm-Bonferroni multiple-testing correction preserving original order."""
    m = len(p_values)
    if m == 0:
        return []
    indexed = sorted(enumerate(p_values), key=lambda x: x[1])
    adjusted = [0.0] * m
    running_max = 0.0
    for rank, (orig_idx, p) in enumerate(indexed):
        val = min(1.0, float(p) * float(m - rank))
        running_max = max(running_max, val)
        adjusted[orig_idx] = round(running_max, 6)
    return adjusted


def _align_paired_episodes(
    group_a: Dict[str, Any],
    group_b: Dict[str, Any],
) -> Tuple[List[float], List[float]]:
    map_a = {(int(e["task_id"]), int(e["seed"])): (1.0 if e["success"] else 0.0) for e in group_a["episodes"]}
    map_b = {(int(e["task_id"]), int(e["seed"])): (1.0 if e["success"] else 0.0) for e in group_b["episodes"]}
    keys = sorted(set(map_a.keys()) & set(map_b.keys()))
    if not keys:
        return [], []
    return [map_a[k] for k in keys], [map_b[k] for k in keys]


def compare_condition_groups(
    results_by_group: Dict[str, Dict[str, Any]],
    baseline_name: str = "base_sft",
    seed: int = 42,
) -> Dict[str, Any]:
    """Aggregate group metrics, Wilson CIs, Holm-corrected paired tests vs baseline & Condition-Flip verdict."""
    rows: List[Dict[str, Any]] = []
    p_raw_list: List[float] = []
    tested_row_indices: List[int] = []

    base_res = results_by_group.get(baseline_name)

    for name, res in results_by_group.items():
        eps = res["episodes"]
        total = len(eps)
        succ = sum(1 for e in eps if e["success"])
        ci_lo, ci_hi = wilson_ci(succ, total)
        summ = res["summary"]

        row: Dict[str, Any] = {
            "group": name,
            "success_count": succ,
            "episodes_total": total,
            "success_rate": round(succ / max(1, total), 4),
            "wilson_ci_95": [ci_lo, ci_hi],
            "mean_steps_success": summ.get("mean_steps_success"),
            "mean_jerk": summ.get("mean_jerk"),
            "mean_stall_steps": summ.get("mean_stall_steps", 0.0),
            "peak_vram_mb": summ.get("peak_vram_mb", 0.0),
            "delta_sr_vs_base": None,
            "paired_p_raw": None,
            "paired_p_holm": None,
        }
        if base_res is not None and name != baseline_name:
            sa, sb = _align_paired_episodes(res, base_res)
            if sa:
                perm = paired_permutation_test(sa, sb, seed=seed)
                row["delta_sr_vs_base"] = perm["mean_diff"]
                row["paired_p_raw"] = perm["p_value"]
                p_raw_list.append(perm["p_value"])
                tested_row_indices.append(len(rows))
        rows.append(row)

    if p_raw_list:
        p_adj = holm_bonferroni_adjust(p_raw_list)
        for idx, adj_p in zip(tested_row_indices, p_adj, strict=True):
            rows[idx]["paired_p_holm"] = adj_p

    # Condition-Flip Sanity Check verdict if any RECAP *_pos / *_neg pair exists
    cond_flip: Dict[str, Any] = {"available": False}
    cf_prefix: str | None = None
    if "recap_auto_pos" in results_by_group and "recap_auto_neg" in results_by_group:
        cf_prefix = "recap_auto"
    else:
        for gname in sorted(results_by_group.keys()):
            if gname.endswith("_pos"):
                cand = gname[:-4]
                if f"{cand}_neg" in results_by_group:
                    cf_prefix = cand
                    break
    if cf_prefix is not None:
        sr_pos = results_by_group[f"{cf_prefix}_pos"]["summary"]["success_rate"]
        sr_neg = results_by_group[f"{cf_prefix}_neg"]["summary"]["success_rate"]
        sr_uncond = (
            results_by_group[f"{cf_prefix}_uncond"]["summary"]["success_rate"]
            if f"{cf_prefix}_uncond" in results_by_group
            else None
        )
        cond_flip = {
            "available": True,
            "prefix": cf_prefix,
            "sr_positive": sr_pos,
            "sr_uncond": sr_uncond,
            "sr_negative": sr_neg,
            "pos_minus_neg": round(sr_pos - sr_neg, 4),
            "sanity_passed": bool(sr_pos > sr_neg + 0.05),
        }

    # Build clean Markdown table
    lines = [
        "| Group | SR (n/N) | 95% Wilson CI | ΔSR vs Base | p (Holm) | Mean Steps (Succ) | Mean Jerk | Peak VRAM (MB) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        ci_str = f"[{r['wilson_ci_95'][0]*100:.1f}%, {r['wilson_ci_95'][1]*100:.1f}%]"
        delta_str = "—" if r["delta_sr_vs_base"] is None else f"{r['delta_sr_vs_base']*100:+.1f}%"
        p_str = "—" if r["paired_p_holm"] is None else f"{r['paired_p_holm']:.4f}"
        steps_str = "—" if r["mean_steps_success"] is None else f"{r['mean_steps_success']:.1f}"
        lines.append(
            f"| `{r['group']}` | **{r['success_rate']*100:.1f}%** ({r['success_count']}/{r['episodes_total']}) "
            f"| {ci_str} | {delta_str} | {p_str} | {steps_str} | {r['mean_jerk']:.4f} | {r['peak_vram_mb']:.0f} |"
        )

    return {
        "baseline": baseline_name,
        "rows": rows,
        "condition_flip_check": cond_flip,
        "markdown_table": "\n".join(lines),
    }
