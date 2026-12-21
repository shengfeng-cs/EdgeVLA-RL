"""Stage 3: Train 201-bin Distributional Value Net V_phi, check Gate 3, and backfill A_t / I_t."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import edgevla_rl  # noqa: F401
from edgevla_rl.models.value_net import (
    ValueTrainConfig,
    backfill_dataset_advantages,
    train_distributional_value_model,
)


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 3: Train 201-bin V_phi & backfill N-step advantages")
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, default=Path("runs/track_a/value_model"))
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=3.0e-4)
    parser.add_argument("--lookahead-n", type=int, default=30)
    parser.add_argument("--positive-quantile", type=float, default=0.35)
    parser.add_argument("--min-threshold", type=float, default=None, help="Optional floor on per-task advantage threshold (e.g., 0.0)")
    parser.add_argument("--no-force-demo-positive", action="store_true", help="Do not force open_source_demo frames positive")
    parser.add_argument("--gate-min-spearman", type=float, default=0.75)
    parser.add_argument("--gate-min-roc-auc", type=float, default=0.85)
    parser.add_argument("--force-backfill", action="store_true", help="Backfill even if Gate 3 sanity warns")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    cfg = ValueTrainConfig(
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        gate_min_spearman=args.gate_min_spearman,
        gate_min_roc_auc=args.gate_min_roc_auc,
        seed=args.seed,
    )
    _, report = train_distributional_value_model(args.dataset_dir, args.out_dir, cfg=cfg)
    sanity = report["sanity"]
    print("Gate 3 Sanity Report:")
    print(json.dumps({k: v for k, v in sanity.items() if k != "sample_curves"}, indent=2))

    if not sanity["gate3_passed"] and not args.force_backfill:
        print("\n[GATE 3 NOT PASSED] Stopping before advantage backfill. Inspect value_sanity_report.json or pass --force-backfill.")
        raise SystemExit(2)

    adv_summary = backfill_dataset_advantages(
        dataset_dir=args.dataset_dir,
        value_ckpt_path=report["checkpoint_path"],
        lookahead_n=args.lookahead_n,
        positive_quantile=args.positive_quantile,
        force_intervention_positive=True,
        force_demo_positive=not args.no_force_demo_positive,
        min_threshold=args.min_threshold,
    )
    print("\nAdvantage Backfill Summary:")
    print(json.dumps(adv_summary, indent=2))


if __name__ == "__main__":
    main()
