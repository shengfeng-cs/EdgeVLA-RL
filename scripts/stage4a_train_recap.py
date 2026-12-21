"""Stage 4A: Train RECAP (Advantage-Conditioned Flow Matching) or Filtered-BC on single RTX 4090D."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import edgevla_rl  # noqa: F401
from edgevla_rl.algos.recap import RecapTrainConfig, train_recap_policy
from edgevla_rl.models.pi05_adapter import Pi05RLAdapter


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 4A: Train RECAP / Filtered-BC / Cold-Start SFT")
    parser.add_argument("--model-repo", type=str, default="lerobot/pi05_libero_finetuned")
    parser.add_argument("--policy-type", type=str, default="pi05")
    parser.add_argument("--init-adapter-ckpt", type=str, default=None, help="Optional cold-start SFT adapter for warm-starting RECAP")
    parser.add_argument("--processor-dir", type=str, default=None, help="Saved LIBERO processor dir when starting from pi05_base")
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--mode", type=str, choices=["recap", "filtered_bc", "sft"], default="recap")
    parser.add_argument(
        "--lora-preset",
        type=str,
        choices=["vlm_lora_plus_expert", "vlm_and_expert_lora", "expert_only", "full_weights"],
        default="vlm_lora_plus_expert",
    )
    parser.add_argument("--lora-rank", type=int, default=16)
    parser.add_argument("--advantage-dropout", type=float, default=0.30)
    parser.add_argument("--no-balance-advantages", action="store_true", help="Disable per-task pos/neg class-balanced sampling in RECAP")
    parser.add_argument("--lr", type=float, default=1.5e-5)
    parser.add_argument("--micro-batch-size", type=int, default=8)
    parser.add_argument("--grad-accum-steps", type=int, default=2)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--max-steps", type=int, default=1200)
    parser.add_argument("--save-every", type=int, default=0)
    parser.add_argument("--no-8bit-adam", action="store_true")
    parser.add_argument("--no-grad-ckpt", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    adapter = Pi05RLAdapter(
        model_repo=args.model_repo,
        policy_type=args.policy_type,
        compile_denoise=False,
        offload_lm_head=True,
        adapter_ckpt=args.init_adapter_ckpt,
        merge_adapter=False,
        processor_dir=args.processor_dir,
    )
    cfg = RecapTrainConfig(
        mode=args.mode,
        lora_preset=args.lora_preset,
        lora_rank=args.lora_rank,
        advantage_dropout=args.advantage_dropout,
        balance_advantage_classes=not args.no_balance_advantages,
        lr=args.lr,
        micro_batch_size=args.micro_batch_size,
        grad_accum_steps=args.grad_accum_steps,
        num_workers=args.num_workers,
        max_steps=args.max_steps,
        save_every=args.save_every,
        use_8bit_adam=not args.no_8bit_adam,
        gradient_checkpointing=not args.no_grad_ckpt,
        seed=args.seed,
    )
    summary = train_recap_policy(adapter, args.dataset_dir, args.out_dir, cfg=cfg)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
