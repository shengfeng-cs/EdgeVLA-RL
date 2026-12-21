"""Exp 1 & Exp 2 single-load runner: Flow-Matching Noise-Temperature Scaling Law + Test-Time Q-BoN + RECAP Mild CFG."""

from __future__ import annotations

import json
import os
from pathlib import Path

import torch

import edgevla_rl  # noqa: F401
from edgevla_rl.algos.feature_dsrl import FeatureDSRLAgent
from edgevla_rl.eval.evaluator import evaluate_policy_condition
from edgevla_rl.eval.stats import compare_condition_groups
from edgevla_rl.models.pi05_adapter import Pi05RLAdapter


def _save(out_dir: Path, name: str, res: dict) -> dict:
    p = out_dir / f"{name}.json"
    p.write_text(json.dumps(res, indent=2), encoding="utf-8")
    parts = []
    for tid in sorted({int(e["task_id"]) for e in res["episodes"]}):
        eps = [e for e in res["episodes"] if int(e["task_id"]) == tid]
        succ = sum(1 for e in eps if e["success"])
        parts.append(f"T{tid}:{succ}/{len(eps)}")
    print(
        f"[SAVED] {name:28s} | SR={res['summary']['success_rate']*100:5.1f}% | "
        f"jerk={res['summary']['mean_jerk']:.4f} | " + " ".join(parts),
        flush=True,
    )
    return res


def main() -> None:
    repo = Path("/root/autodl-tmp/EdgeVLA-RL")
    os.chdir(repo)

    ckpt_base = str(repo / "checkpoints/pi05_base")
    sft_adapter = "runs/track_a/coldstart_sft_spatial/adapter_final.pt"
    recap_adapter = "runs/track_a/recap_v2_spatial/adapter_final.pt"
    proc_dir = "runs/track_a/coldstart_sft_spatial/processor"
    dsrl_ckpt = Path("runs/track_a/feature_dsrl_v2_spatial/dsrl_final.pt")

    exp1_dir = Path("runs/track_c/exp1_noise_temp_and_qbon")
    exp2_dir = Path("runs/track_c/exp2_recap_mild_cfg")
    exp1_dir.mkdir(parents=True, exist_ok=True)
    exp2_dir.mkdir(parents=True, exist_ok=True)

    # =====================================================================
    # EXP 1: Noise-Temperature Scaling Law (sigma in {0, 0.25, 0.5, 0.75, 1.0})
    #        + Test-Time Critic-Guided Best-of-N (Q-BoN, N=64, 0.2ms overhead)
    # =====================================================================
    print("=== [Exp 1/5] Flow-Matching Noise-Temp Sweep + Test-Time Q-BoN (K=3, single load) ===", flush=True)
    adapter_sft = Pi05RLAdapter(
        model_repo=ckpt_base,
        denoising_steps=3,
        compile_denoise=True,
        adapter_ckpt=sft_adapter,
        merge_adapter=True,
        processor_dir=proc_dir,
    )
    dsrl_agent = FeatureDSRLAgent.load(dsrl_ckpt, device=adapter_sft.device)

    v2_verify = Path("runs/track_a/eval_spatial_v2_verify")
    exp1_groups = {
        "sigma_0.00_zero": json.loads((v2_verify / "base_sft_zero_k3.json").read_text()),
        "sigma_1.00_randn": json.loads((v2_verify / "base_sft_k3.json").read_text()),
        "dsrl_v2_actor": json.loads((v2_verify / "feature_dsrl_v2_k3.json").read_text()),
    }
    for k, v in exp1_groups.items():
        (exp1_dir / f"{k}.json").write_text(json.dumps(v, indent=2), encoding="utf-8")

    for sigma in (0.25, 0.50, 0.75):
        gname = f"sigma_{sigma:.2f}"
        exp1_groups[gname] = _save(
            exp1_dir,
            gname,
            evaluate_policy_condition(
                adapter=adapter_sft,
                group_name=gname,
                suite_name="libero_spatial",
                task_ids=[0, 1, 2],
                episodes_per_task=10,
                seed_start=1000,
                denoising_steps=3,
                noise_scale=sigma,
                save_gif_dir=None,
            ),
        )

    exp1_groups["qbon_pure_n64"] = _save(
        exp1_dir,
        "qbon_pure_n64",
        evaluate_policy_condition(
            adapter=adapter_sft,
            group_name="qbon_pure_n64",
            suite_name="libero_spatial",
            task_ids=[0, 1, 2],
            episodes_per_task=10,
            seed_start=1000,
            denoising_steps=3,
            dsrl_agent=dsrl_agent,
            dsrl_bon_candidates=64,
            dsrl_bon_std=0.45,
            dsrl_bon_include_actor=False,
            save_gif_dir=exp1_dir / "gifs",
        ),
    )

    exp1_groups["qbon_hybrid_n64"] = _save(
        exp1_dir,
        "qbon_hybrid_n64",
        evaluate_policy_condition(
            adapter=adapter_sft,
            group_name="qbon_hybrid_n64",
            suite_name="libero_spatial",
            task_ids=[0, 1, 2],
            episodes_per_task=10,
            seed_start=1000,
            denoising_steps=3,
            dsrl_agent=dsrl_agent,
            dsrl_bon_candidates=64,
            dsrl_bon_std=0.45,
            dsrl_bon_include_actor=True,
            save_gif_dir=exp1_dir / "gifs",
        ),
    )

    cmp1 = compare_condition_groups(exp1_groups, baseline_name="sigma_0.00_zero")
    print("\n=== Exp 1 Comparison (baseline = sigma_0.00_zero) ===", flush=True)
    print(cmp1["markdown_table"], flush=True)
    (exp1_dir / "SUMMARY.md").write_text(cmp1["markdown_table"] + "\n", encoding="utf-8")
    (exp1_dir / "report.json").write_text(json.dumps(cmp1, indent=2), encoding="utf-8")

    del adapter_sft, dsrl_agent
    torch.cuda.empty_cache()

    # =====================================================================
    # EXP 2: RECAP-v2 Mild CFG Sweet-Spot Sweep (beta in {1.25, 1.50}, K=10)
    # =====================================================================
    print("\n=== [Exp 2/5] RECAP-v2 Mild CFG Sweep (beta=1.25, 1.50, K=10, x_1=0, single load) ===", flush=True)
    adapter_recap = Pi05RLAdapter(
        model_repo=ckpt_base,
        denoising_steps=10,
        compile_denoise=True,
        adapter_ckpt=recap_adapter,
        merge_adapter=True,
        processor_dir=proc_dir,
    )

    v2_eval = Path("runs/track_a/eval_spatial_v2")
    exp2_groups = {
        "base_sft_zero": json.loads((v2_eval / "base_sft_zero_noise.json").read_text()),
        "cfg1.00_pos": json.loads((v2_eval / "recap_v2_zero_pos.json").read_text()),
        "cfg1.00_neg": json.loads((v2_eval / "recap_v2_zero_neg.json").read_text()),
        "cfg2.00_pos": json.loads((v2_verify / "recap_v2_cfg2_pos.json").read_text()),
        "cfg2.00_neg": json.loads((v2_verify / "recap_v2_cfg2_neg.json").read_text()),
    }

    for beta, tag in ((1.25, "cfg1.25"), (1.50, "cfg1.50")):
        for mode, suffix in (("positive", "pos"), ("negative", "neg")):
            gname = f"{tag}_{suffix}"
            exp2_groups[gname] = _save(
                exp2_dir,
                gname,
                evaluate_policy_condition(
                    adapter=adapter_recap,
                    group_name=gname,
                    suite_name="libero_spatial",
                    task_ids=[0, 1, 2],
                    episodes_per_task=10,
                    seed_start=1000,
                    advantage_mode=mode,
                    cfg_scale=beta,
                    denoising_steps=10,
                    zero_noise=True,
                    save_gif_dir=(exp2_dir / "gifs") if mode == "positive" else None,
                ),
            )

    cmp2 = compare_condition_groups(exp2_groups, baseline_name="base_sft_zero")
    print("\n=== Exp 2 RECAP Mild CFG Curve (baseline = base_sft_zero) ===", flush=True)
    print(cmp2["markdown_table"], flush=True)
    (exp2_dir / "SUMMARY.md").write_text(cmp2["markdown_table"] + "\n", encoding="utf-8")
    (exp2_dir / "report.json").write_text(json.dumps(cmp2, indent=2), encoding="utf-8")
    print("=== EXP1_AND_EXP2_COMPLETE ===", flush=True)


if __name__ == "__main__":
    main()
