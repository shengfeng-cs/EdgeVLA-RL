"""Stage 1: Zero-training baseline scan to lock Goldilocks tasks (25%-60% initial SR).

Prevents both RL failure traps:
  - Saturated tasks (>85% SR): almost no negative advantage samples -> V_phi cannot separate good/bad
  - Zero-success tasks (<10% SR): no positive reward signal -> RL cannot bootstrap
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import List

import edgevla_rl  # noqa: F401
from edgevla_rl.eval.evaluator import evaluate_policy_condition
from edgevla_rl.eval.stats import wilson_ci
from edgevla_rl.models.pi05_adapter import Pi05RLAdapter


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 1: Diagnostic scan for 25%-60% Goldilocks tasks")
    parser.add_argument("--model-repo", type=str, default="lerobot/pi05_libero_finetuned")
    parser.add_argument("--policy-type", type=str, default="pi05")
    parser.add_argument("--adapter-ckpt", type=str, default=None)
    parser.add_argument("--processor-dir", type=str, default=None, help="Saved LIBERO processor dir when using pi05_base")
    parser.add_argument("--suite", type=str, default="libero_10")
    parser.add_argument("--task-ids", type=int, nargs="+", default=list(range(10)))
    parser.add_argument("--episodes-per-task", type=int, default=10)
    parser.add_argument("--denoising-steps", type=int, default=3)
    parser.add_argument("--quant-plan", type=str, default="bf16")
    parser.add_argument("--perturbation", type=str, default="none")
    parser.add_argument("--init-noise", type=float, default=0.0)
    parser.add_argument("--compile", action="store_true")
    parser.add_argument("--out", type=Path, default=Path("runs/stage1_scan.json"))
    args = parser.parse_args()

    adapter = Pi05RLAdapter(
        model_repo=args.model_repo,
        policy_type=args.policy_type,
        denoising_steps=args.denoising_steps,
        quant_plan=args.quant_plan,
        compile_denoise=args.compile,
        adapter_ckpt=args.adapter_ckpt,
        merge_adapter=True,
        processor_dir=args.processor_dir,
    )

    per_task: List[dict] = []
    goldilocks: List[int] = []
    for tid in args.task_ids:
        res = evaluate_policy_condition(
            adapter=adapter,
            group_name=f"scan_t{tid}",
            suite_name=args.suite,
            task_ids=[tid],
            episodes_per_task=args.episodes_per_task,
            denoising_steps=args.denoising_steps,
            perturbation=args.perturbation,
            init_state_noise_std=args.init_noise,
        )
        s = res["summary"]
        ci_lo, ci_hi = wilson_ci(s["success_count"], s["episodes_total"])
        in_zone = 0.25 <= s["success_rate"] <= 0.65
        if in_zone:
            goldilocks.append(tid)
        entry = {
            "task_id": tid,
            "success_rate": s["success_rate"],
            "success_count": s["success_count"],
            "episodes": s["episodes_total"],
            "wilson_ci_95": [ci_lo, ci_hi],
            "mean_steps_success": s["mean_steps_success"],
            "mean_jerk": s["mean_jerk"],
            "in_goldilocks_zone": in_zone,
        }
        per_task.append(entry)
        tag = "[GOLDILOCKS]" if in_zone else ("[SATURATED]" if s["success_rate"] > 0.65 else "[TOO_HARD]")
        print(f"Task {tid:2d}: SR={s['success_rate']*100:5.1f}% ({s['success_count']}/{s['episodes_total']}) {tag}")

    payload = {
        "model_repo": args.model_repo,
        "suite": args.suite,
        "perturbation": args.perturbation,
        "init_state_noise_std": args.init_noise,
        "goldilocks_task_ids": goldilocks,
        "per_task": per_task,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved scan report -> {args.out} | Goldilocks tasks: {goldilocks}")


if __name__ == "__main__":
    main()
