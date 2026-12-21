"""Stage 4B: Train online VLM-Feature DSRL against frozen Pi0.5 on single RTX 4090D."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import edgevla_rl  # noqa: F401
from edgevla_rl.algos.feature_dsrl import DSRLConfig, train_feature_dsrl
from edgevla_rl.envs.libero_env import EnvConditionConfig
from edgevla_rl.models.pi05_adapter import Pi05RLAdapter


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 4B: Online VLM-Feature DSRL against frozen Pi0.5")
    parser.add_argument("--model-repo", type=str, default="lerobot/pi05_libero_finetuned")
    parser.add_argument("--policy-type", type=str, default="pi05")
    parser.add_argument("--adapter-ckpt", type=str, default=None)
    parser.add_argument("--processor-dir", type=str, default=None, help="Saved LIBERO processor dir when using pi05_base")
    parser.add_argument("--suite", type=str, default="libero_10")
    parser.add_argument("--task-ids", type=int, nargs="+", default=[0])
    parser.add_argument("--perturbation", type=str, default="none")
    parser.add_argument("--init-noise", type=float, default=0.0)
    parser.add_argument("--denoising-steps", type=int, default=3)
    parser.add_argument("--quant-plan", type=str, default="bf16")
    parser.add_argument("--compile", action="store_true")
    parser.add_argument("--episodes", type=int, default=210)
    parser.add_argument("--warmup-episodes", type=int, default=15)
    parser.add_argument("--gamma", type=float, default=0.96)
    parser.add_argument("--steer-horizon", type=int, default=5)
    parser.add_argument("--noise-clip", type=float, default=1.0)
    parser.add_argument("--prior-l2-weight", type=float, default=0.05)
    parser.add_argument("--max-alpha", type=float, default=0.02)
    parser.add_argument("--advantage-mode", type=str, choices=["positive", "uncond", "negative"], default="uncond")
    parser.add_argument("--backup-entropy", action="store_true", help="Include entropy bonus in critic Bellman backup (disabled by default per RLPD/DSRL)")
    parser.add_argument("--out-dir", type=Path, default=Path("runs/track_a/feature_dsrl"))
    parser.add_argument("--seed", type=int, default=42)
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
    env_cfgs = [
        EnvConditionConfig(
            suite_name=args.suite,
            task_id=tid,
            perturbation=args.perturbation,
            init_state_noise_std=args.init_noise,
        )
        for tid in args.task_ids
    ]
    cfg = DSRLConfig(
        vlm_feature_dim=adapter.vlm_feature_dim,
        chunk_size=adapter.chunk_size,
        max_action_dim=adapter.max_action_dim,
        steer_horizon=args.steer_horizon,
        noise_clip=args.noise_clip,
        prior_l2_weight=args.prior_l2_weight,
        max_alpha=args.max_alpha,
        backup_entropy=args.backup_entropy,
        gamma=args.gamma,
        warmup_episodes=args.warmup_episodes,
        total_online_episodes=args.episodes,
        seed=args.seed,
    )
    summary = train_feature_dsrl(
        adapter,
        env_cfgs,
        args.out_dir,
        cfg=cfg,
        denoising_steps=args.denoising_steps,
        advantage_mode=args.advantage_mode,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
