"""Stage 2: Collect autonomous & optional Teacher-as-Human-Intervened rollouts into Parquet+JPEG."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import edgevla_rl  # noqa: F401
from edgevla_rl.data.open_source_demos import merge_open_source_demos_into_dataset
from edgevla_rl.data.schema import RolloutDatasetWriter, verify_dataset_integrity
from edgevla_rl.envs.libero_env import EnvConditionConfig
from edgevla_rl.envs.parallel_sampler import InterventionConfig, ParallelLiberoCollector
from edgevla_rl.models.pi05_adapter import Pi05RLAdapter


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 2: Multi-worker rollout & teacher intervention collector")
    parser.add_argument("--model-repo", type=str, default="lerobot/pi05_libero_finetuned")
    parser.add_argument("--policy-type", type=str, default="pi05")
    parser.add_argument("--adapter-ckpt", type=str, default=None)
    parser.add_argument("--processor-dir", type=str, default=None, help="Saved LIBERO processor dir when using pi05_base")
    parser.add_argument("--include-demo-dir", type=Path, default=None, help="Optional open-source D_0 demo dir to merge with extracted VLM features")
    parser.add_argument("--teacher-repo", type=str, default=None, help="Enable Teacher-as-Human intervention if set")
    parser.add_argument("--teacher-policy-type", type=str, default=None, help="Optional teacher policy_type (e.g., pi05 teaching smolvla)")
    parser.add_argument("--teacher-denoising-steps", type=int, default=3)
    parser.add_argument("--suite", type=str, default="libero_10")
    parser.add_argument("--task-ids", type=int, nargs="+", default=[0])
    parser.add_argument("--episodes-per-task", type=int, default=150)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--execution-horizon", type=int, default=10)
    parser.add_argument("--denoising-steps", type=int, default=3)
    parser.add_argument("--quant-plan", type=str, default="bf16")
    parser.add_argument("--perturbation", type=str, default="none")
    parser.add_argument("--init-noise", type=float, default=0.0)
    parser.add_argument("--compile", action="store_true")
    parser.add_argument("--round-idx", type=int, default=0)
    parser.add_argument("--seed-base", type=int, default=100)
    parser.add_argument("--out-dir", type=Path, default=Path("runs/track_a/rollout_dataset"))
    args = parser.parse_args()

    student = Pi05RLAdapter(
        model_repo=args.model_repo,
        policy_type=args.policy_type,
        denoising_steps=args.denoising_steps,
        quant_plan=args.quant_plan,
        compile_denoise=args.compile,
        adapter_ckpt=args.adapter_ckpt,
        merge_adapter=True,
        processor_dir=args.processor_dir,
    )

    if args.include_demo_dir is not None:
        n_merged = merge_open_source_demos_into_dataset(args.include_demo_dir, args.out_dir, adapter=student)
        print(f"Merged {n_merged} open-source D_0 demos with cached VLM features -> {args.out_dir}")

    teacher_fn = None
    interv_cfg = InterventionConfig(enabled=False)
    source = "rollout_auto"
    if args.teacher_repo:
        t_ptype = args.teacher_policy_type or args.policy_type
        teacher = Pi05RLAdapter(
            model_repo=args.teacher_repo,
            policy_type=t_ptype,
            denoising_steps=args.teacher_denoising_steps,
            compile_denoise=args.compile,
        )
        teacher_fn = lambda obs_list: teacher.predict_batch(
            obs_list, advantage_mode="uncond", num_steps=args.teacher_denoising_steps, return_vlm_features=False
        )[0]
        interv_cfg = InterventionConfig(enabled=True)
        source = "rollout_interv"

    writer = RolloutDatasetWriter(args.out_dir, jpeg_quality=92, fail_penalty_ratio=1.0)
    for tid in args.task_ids:
        env_cfg = EnvConditionConfig(
            suite_name=args.suite,
            task_id=tid,
            perturbation=args.perturbation,
            init_state_noise_std=args.init_noise,
        )
        collector = ParallelLiberoCollector(
            env_cfg=env_cfg,
            num_workers=args.num_workers,
            execution_horizon=args.execution_horizon,
            intervention_cfg=interv_cfg,
        )
        eps = collector.collect_episodes(
            num_episodes=args.episodes_per_task,
            predict_batch_fn=lambda obs_list: student.predict_batch(
                obs_list,
                advantage_mode="uncond",
                num_steps=args.denoising_steps,
                return_vlm_features=True,
            ),
            seed_base=args.seed_base + tid * 1000,
            teacher_predict_fn=teacher_fn,
            invert_gripper=student.invert_gripper,
        )
        succ = sum(1 for e in eps if e.success)
        for ep in eps:
            writer.add_episode(ep, source=source, round_idx=args.round_idx)
        print(f"Task {tid}: collected {len(eps)} episodes | SR={succ/max(1,len(eps))*100:.1f}% ({succ}/{len(eps)})")

    manifest = writer.flush()
    check = verify_dataset_integrity(args.out_dir)
    print("\nDataset manifest:", json.dumps(manifest, indent=2))
    print("Gate 2 integrity check:", json.dumps(check, indent=2))


if __name__ == "__main__":
    main()
