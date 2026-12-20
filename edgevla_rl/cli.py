"""Unified command-line interface for EdgeVLA-RL."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from edgevla_rl.data.schema import verify_dataset_integrity
from edgevla_rl.eval.stats import compare_condition_groups


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="edgevla-rl",
        description="Single-GPU (RTX 4090D) Flow-Matching VLA Post-Training & Edge Recovery CLI",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_verify = sub.add_parser("verify-dataset", help="Run readback integrity verification on a rollout dataset.")
    p_verify.add_argument("--dataset-dir", type=Path, required=True)
    p_verify.add_argument("--sample-frames", type=int, default=8)

    p_cmp = sub.add_parser("compare", help="Compare saved evaluation JSON files with Wilson CI & Holm paired tests.")
    p_cmp.add_argument("--baseline", type=str, default="base_sft")
    p_cmp.add_argument("--out", type=Path, default=None)
    p_cmp.add_argument("eval_jsons", nargs="+", type=Path, help="Evaluation JSON files produced by stage5_eval_compare.py")

    args = parser.parse_args(argv)

    if args.command == "verify-dataset":
        res = verify_dataset_integrity(args.dataset_dir, sample_frames=args.sample_frames)
        print(json.dumps(res, indent=2))
        return 0

    if args.command == "compare":
        by_group = {}
        for path in args.eval_jsons:
            data = json.loads(path.read_text(encoding="utf-8"))
            gname = data["summary"]["group_name"]
            by_group[gname] = data
        report = compare_condition_groups(by_group, baseline_name=args.baseline)
        print(report["markdown_table"])
        print()
        print("Condition-Flip Check:", json.dumps(report["condition_flip_check"], indent=2))
        if args.out is not None:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
        return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())
