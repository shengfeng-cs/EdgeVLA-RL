"""Stage 5: Standardized multi-group evaluation, Condition-Flip check & Wilson CI / Holm report."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import edgevla_rl  # noqa: F401
from edgevla_rl.algos.feature_dsrl import FeatureDSRLAgent
from edgevla_rl.eval.evaluator import evaluate_policy_condition
from edgevla_rl.eval.stats import compare_condition_groups
from edgevla_rl.models.pi05_adapter import Pi05RLAdapter


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 5: Evaluate a policy group & optionally run Condition-Flip")
    parser.add_argument("--group-name", type=str, required=True)
    parser.add_argument("--model-repo", type=str, default="lerobot/pi05_libero_finetuned")
    parser.add_argument("--policy-type", type=str, default="pi05")
    parser.add_argument("--adapter-ckpt", type=str, default=None)
    parser.add_argument("--processor-dir", type=str, default=None, help="Saved LIBERO processor dir when using pi05_base")
    parser.add_argument("--dsrl-ckpt", type=str, default=None)
    parser.add_argument("--suite", type=str, default="libero_10")
    parser.add_argument("--task-ids", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--episodes-per-task", type=int, default=10)
    parser.add_argument("--seed-start", type=int, default=1000)
    parser.add_argument("--denoising-steps", type=int, default=10)
    parser.add_argument("--quant-plan", type=str, default="bf16")
    parser.add_argument("--advantage-mode", type=str, choices=["positive", "uncond", "negative"], default="uncond")
    parser.add_argument("--run-cond-flip", action="store_true", help="Evaluate positive, uncond, and negative together")
    parser.add_argument("--cfg-scale", type=float, default=1.0)
    parser.add_argument("--zero-noise", action="store_true", help="Evaluate with deterministic zero initial noise x_1=0")
    parser.add_argument("--noise-scale", type=float, default=None, help="Optional initial Gaussian noise std sigma (e.g., 0.25, 0.5, 0.75)")
    parser.add_argument("--dsrl-bon", type=int, default=0, help="Enable test-time critic Best-of-N latent search when >1")
    parser.add_argument("--dsrl-bon-std", type=float, default=0.45)
    parser.add_argument("--dsrl-bon-no-actor", action="store_true", help="Pure critic Best-of-N without actor mean candidate")
    parser.add_argument("--perturbation", type=str, default="none")
    parser.add_argument("--init-noise", type=float, default=0.0)
    parser.add_argument("--latency-ms", type=float, default=0.0)
    parser.add_argument("--scheduler-mode", type=str, default="sync")
    parser.add_argument("--compile", action="store_true")
    parser.add_argument("--save-gifs", action="store_true")
    parser.add_argument("--out-dir", type=Path, default=Path("runs/track_a/eval"))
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
    dsrl_agent = FeatureDSRLAgent.load(args.dsrl_ckpt, device=adapter.device) if args.dsrl_ckpt else None

    args.out_dir.mkdir(parents=True, exist_ok=True)
    gif_dir = (args.out_dir / "gifs") if args.save_gifs else None

    modes_to_run = (
        [(f"{args.group_name}_pos", "positive"), (f"{args.group_name}_uncond", "uncond"), (f"{args.group_name}_neg", "negative")]
        if args.run_cond_flip
        else [(args.group_name, args.advantage_mode)]
    )

    by_group = {}
    for gname, amode in modes_to_run:
        res = evaluate_policy_condition(
            adapter=adapter,
            group_name=gname,
            suite_name=args.suite,
            task_ids=args.task_ids,
            episodes_per_task=args.episodes_per_task,
            seed_start=args.seed_start,
            advantage_mode=amode,
            cfg_scale=args.cfg_scale,
            denoising_steps=args.denoising_steps,
            dsrl_agent=dsrl_agent,
            dsrl_bon_candidates=args.dsrl_bon,
            dsrl_bon_std=args.dsrl_bon_std,
            dsrl_bon_include_actor=not args.dsrl_bon_no_actor,
            zero_noise=args.zero_noise,
            noise_scale=args.noise_scale,
            perturbation=args.perturbation,
            init_state_noise_std=args.init_noise,
            latency_ms=args.latency_ms,
            scheduler_mode=args.scheduler_mode,
            save_gif_dir=gif_dir,
        )
        out_json = args.out_dir / f"{gname}.json"
        out_json.write_text(json.dumps(res, indent=2), encoding="utf-8")
        by_group[gname] = res
        print(f"Saved {gname} -> {out_json} | SR={res['summary']['success_rate']*100:.1f}%")

    if len(by_group) > 1:
        cmp_report = compare_condition_groups(by_group, baseline_name=modes_to_run[0][0])
        print("\n" + cmp_report["markdown_table"])
        print("\nCondition-Flip Check:", json.dumps(cmp_report["condition_flip_check"], indent=2))


if __name__ == "__main__":
    main()
