"""Closed-loop evaluation and statistical comparison utilities."""

from edgevla_rl.eval.evaluator import EvalEpisodeResult, evaluate_policy_condition
from edgevla_rl.eval.stats import (
    compare_condition_groups,
    holm_bonferroni_adjust,
    paired_permutation_test,
    wilson_ci,
)

__all__ = [
    "EvalEpisodeResult",
    "compare_condition_groups",
    "evaluate_policy_condition",
    "holm_bonferroni_adjust",
    "paired_permutation_test",
    "wilson_ci",
]
