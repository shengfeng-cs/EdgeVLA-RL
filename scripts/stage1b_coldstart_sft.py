"""Stage 1b: 100% Open-Source Low-Shot Cold-Start SFT (zero personal/real-robot data).

Pulls ONLY the selected `demos_per_task` episodes from HuggingFace `HuggingFaceVLA/libero`
(using lightweight metadata filtering first to protect AutoDL's 90 GB disk), extracts full
1,693-episode LIBERO `q01/q99` quantile normalization stats, injects them into `lerobot/pi05_base`,
runs compact LoRA+Expert SFT on RTX 4090D, and saves both `adapter_final.pt` and `processor/`.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import List

import edgevla_rl  # noqa: F401
from edgevla_rl.algos.recap import RecapTrainConfig, train_recap_policy
from edgevla_rl.data.open_source_demos import (
    DEFAULT_OPEN_SOURCE_LIBERO_DATASET,
    export_open_source_lerobot_demos,
    load_norm_stats,
)
from edgevla_rl.envs.libero_env import SUITE_MAX_STEPS, list_suite_tasks
from edgevla_rl.models.pi05_adapter import Pi05RLAdapter


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Stage 1b: Open-source low-shot cold-start SFT from HuggingFaceVLA/libero + lerobot/pi05_base"
    )
    parser.add_argument("--hf-dataset", type=str, default=DEFAULT_OPEN_SOURCE_LIBERO_DATASET)
    parser.add_argument("--suite", type=str, default="libero_10")
    parser.add_argument("--task-ids", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument(
        "--task-match",
        type=str,
        nargs="+",
        default=None,
        help="Optional explicit language substrings; if omitted, auto-resolved from LIBERO suite task_ids",
    )
    parser.add_argument("--demos-per-task", type=int, default=3)
    parser.add_argument("--model-repo", type=str, default="lerobot/pi05_base")
    parser.add_argument("--policy-type", type=str, default="pi05")
    parser.add_argument(
        "--lora-preset",
        type=str,
        choices=["vlm_lora_plus_expert", "vlm_and_expert_lora", "expert_only"],
        default="vlm_lora_plus_expert",
    )
    parser.add_argument("--demo-dir", type=Path, default=Path("runs/track_a/open_source_demos"))
    parser.add_argument("--out-dir", type=Path, default=Path("runs/track_a/coldstart_sft"))
    parser.add_argument("--max-steps", type=int, default=600)
    parser.add_argument("--save-every", type=int, default=200)
    parser.add_argument("--micro-batch-size", type=int, default=4)
    parser.add_argument("--grad-accum-steps", type=int, default=4)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--skip-export", action="store_true", help="Reuse already exported open-source demos in --demo-dir")
    parser.add_argument("--lr", type=float, default=2.0e-5)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.skip_export and (args.demo_dir / "libero_norm_stats.pt").is_file():
        stats_path = args.demo_dir / "libero_norm_stats.pt"
        print(f"Reusing existing open-source demos & stats in {args.demo_dir}", flush=True)
    else:
        task_substrings: List[str]
        if args.task_match:
            task_substrings = list(args.task_match)
        else:
            suite_tasks = list_suite_tasks(args.suite)
            task_substrings = [suite_tasks[tid]["language"] for tid in args.task_ids]

        export_info = export_open_source_lerobot_demos(
            hf_dataset_repo=args.hf_dataset,
            task_substrings=task_substrings,
            task_ids=args.task_ids,
            demos_per_task=args.demos_per_task,
            out_dataset_dir=args.demo_dir,
            suite_name=args.suite,
            max_steps=SUITE_MAX_STEPS.get(args.suite, 520),
        )
        print("Open-source demos exported:", json.dumps(export_info, indent=2), flush=True)
        stats_path = Path(export_info["norm_stats_path"])

    norm_stats = load_norm_stats(stats_path)
    adapter = Pi05RLAdapter(
        model_repo=args.model_repo,
        policy_type=args.policy_type,
        compile_denoise=False,
        offload_lm_head=True,
        dataset_stats=norm_stats,
        libero_contract=True,
    )
    proc_dir = adapter.save_processors(args.out_dir / "processor", dataset_stats=norm_stats)
    print(f"Saved LIBERO q01/q99 processor -> {proc_dir}", flush=True)

    cfg = RecapTrainConfig(
        mode="sft",
        lora_preset=args.lora_preset,
        lr=args.lr,
        micro_batch_size=args.micro_batch_size,
        grad_accum_steps=args.grad_accum_steps,
        num_workers=args.num_workers,
        max_steps=args.max_steps,
        save_every=args.save_every,
        seed=args.seed,
    )
    summary = train_recap_policy(adapter, args.demo_dir, args.out_dir, cfg=cfg)
    summary["processor_dir"] = str(proc_dir)
    summary["open_source_dataset"] = args.hf_dataset
    (args.out_dir / "train_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
