"""RECAP (Advantage-Conditioned Flow Matching) & Filtered-BC trainer for single RTX 4090D (24 GB).

Implements pi*0.6 (arXiv:2511.14759) faithful training protocol on 24 GB VRAM:
  - Always re-finetunes fresh from base/SFT checkpoint on cumulative data to prevent drift
  - Keeps negative-advantage samples with `Advantage: negative.` (never discards them in RECAP)
  - Stochastic 30% advantage dropout preserves unconditional branch & enables Condition-Flip test
  - VLM LoRA + Full Action Expert + gradient checkpointing + 8-bit AdamW fits cleanly in ~15-18 GB
  - Saves compact trainable-only adapter checkpoints instead of 7 GB full copies
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
import time
from typing import Any, Dict, List, Optional

import torch
from torch.utils.data import DataLoader, WeightedRandomSampler

from edgevla_rl.data.dataset import RecapTransitionDataset
from edgevla_rl.data.schema import RolloutDatasetReader
from edgevla_rl.models.lora import LoRAConfig, save_trainable_adapter
from edgevla_rl.models.pi05_adapter import Pi05RLAdapter


@dataclass
class RecapTrainConfig:
    mode: str = "recap"                       # "recap" | "filtered_bc" | "sft"
    lora_preset: str = "vlm_lora_plus_expert"
    lora_rank: int = 16
    lora_alpha: float = 32.0
    lora_dropout: float = 0.05
    advantage_dropout: float = 0.30
    negative_loss_weight: float = 1.0
    balance_advantage_classes: bool = True
    lr: float = 1.5e-5
    min_lr_ratio: float = 0.1
    weight_decay: float = 0.01
    grad_clip_norm: float = 1.0
    micro_batch_size: int = 2
    grad_accum_steps: int = 8
    max_steps: int = 1500
    warmup_steps: int = 100
    log_every: int = 20
    save_every: int = 500
    use_8bit_adam: bool = True
    gradient_checkpointing: bool = True
    num_workers: int = 2
    seed: int = 42

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _build_optimizer(
    params: List[torch.nn.Parameter],
    lr: float,
    weight_decay: float,
    use_8bit_adam: bool,
) -> tuple[torch.optim.Optimizer, str]:
    if use_8bit_adam and torch.cuda.is_available():
        try:
            import bitsandbytes as bnb  # type: ignore

            opt = bnb.optim.AdamW8bit(params, lr=lr, betas=(0.9, 0.95), weight_decay=weight_decay)
            return opt, "AdamW8bit"
        except Exception as exc:
            print(f"[WARN] AdamW8bit unavailable ({exc}), falling back to torch.optim.AdamW", flush=True)
    return torch.optim.AdamW(params, lr=lr, betas=(0.9, 0.95), weight_decay=weight_decay), "AdamW"


def _cosine_lr(step: int, max_steps: int, warmup_steps: int, peak_lr: float, min_lr_ratio: float) -> float:
    if step < warmup_steps:
        return peak_lr * float(step + 1) / float(max(1, warmup_steps))
    progress = min(1.0, float(step - warmup_steps) / float(max(1, max_steps - warmup_steps)))
    cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
    return peak_lr * (min_lr_ratio + (1.0 - min_lr_ratio) * cosine)


def _collate_transitions(items: List[Dict[str, Any]]) -> Dict[str, Any]:
    return {
        "agentview_rgb": torch.stack([x["agentview_rgb"] for x in items], dim=0),
        "wrist_rgb": torch.stack([x["wrist_rgb"] for x in items], dim=0),
        "state": torch.stack([x["state"] for x in items], dim=0),
        "action": torch.stack([x["action"] for x in items], dim=0),
        "task": [x["task"] for x in items],
        "advantage_mode": [x["advantage_mode"] for x in items],
        "advantage_bin": torch.tensor([x["advantage_bin"] for x in items], dtype=torch.long),
        "sample_weight": torch.tensor([x["sample_weight"] for x in items], dtype=torch.float32),
    }


def train_recap_policy(
    adapter: Pi05RLAdapter,
    dataset_dir: Path | str,
    out_dir: Path | str,
    cfg: Optional[RecapTrainConfig] = None,
    episode_ids: Optional[List[int]] = None,
) -> Dict[str, Any]:
    """Train RECAP (advantage-conditioned) or Filtered-BC policy on a labeled EdgeVLA-RL dataset."""
    cfg = cfg or RecapTrainConfig()
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(cfg.seed)
    reader = RolloutDatasetReader(dataset_dir)
    selected_eps = episode_ids if episode_ids is not None else [int(e["episode_id"]) for e in reader.episodes]

    ds = RecapTransitionDataset(
        reader=reader,
        episode_ids=selected_eps,
        chunk_size=adapter.chunk_size,
        mode=cfg.mode,
        advantage_dropout=cfg.advantage_dropout,
        negative_loss_weight=cfg.negative_loss_weight,
        seed=cfg.seed,
    )
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    sampler = None
    if cfg.mode == "recap" and cfg.balance_advantage_classes and len(ds) > 0:
        from collections import Counter

        strata: List[tuple[int, int]] = []
        for eid, t in ds._samples:
            row = ds._ep_frames[eid][t]
            strata.append((int(row["task_id"]), int(row.get("advantage_bin", 1))))
        counts = Counter(strata)
        if len(counts) > 1:
            sample_weights = torch.tensor(
                [1.0 / float(counts[s]) for s in strata],
                dtype=torch.double,
            )
            gen = torch.Generator()
            gen.manual_seed(cfg.seed)
            sampler = WeightedRandomSampler(
                weights=sample_weights,
                num_samples=len(ds),
                replacement=True,
                generator=gen,
            )

    loader = DataLoader(
        ds,
        batch_size=cfg.micro_batch_size,
        shuffle=(sampler is None),
        sampler=sampler,
        drop_last=len(ds) >= cfg.micro_batch_size,
        num_workers=cfg.num_workers,
        pin_memory=torch.cuda.is_available(),
        persistent_workers=(cfg.num_workers > 0),
        collate_fn=_collate_transitions,
    )

    lora_cfg = LoRAConfig(
        preset=cfg.lora_preset,
        rank=cfg.lora_rank,
        alpha=cfg.lora_alpha,
        dropout=cfg.lora_dropout,
    )
    param_info = adapter.prepare_for_training(lora_cfg, gradient_checkpointing=cfg.gradient_checkpointing)
    trainable = [p for p in adapter.policy.parameters() if p.requires_grad]
    if not trainable:
        raise RuntimeError(f"No trainable parameters found for preset '{cfg.lora_preset}'")

    optimizer, opt_name = _build_optimizer(
        trainable,
        lr=cfg.lr,
        weight_decay=cfg.weight_decay,
        use_8bit_adam=cfg.use_8bit_adam,
    )

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    adapter.policy.train()
    log_file = out / "train_log.jsonl"
    log_file.write_text("", encoding="utf-8")
    data_iter = iter(loader)
    t_start = time.perf_counter()
    final_loss = 0.0

    for step in range(1, cfg.max_steps + 1):
        lr_now = _cosine_lr(step - 1, cfg.max_steps, cfg.warmup_steps, cfg.lr, cfg.min_lr_ratio)
        for pg in optimizer.param_groups:
            pg["lr"] = lr_now

        optimizer.zero_grad(set_to_none=True)
        accum_loss = 0.0
        for micro in range(cfg.grad_accum_steps):
            try:
                batch = next(data_iter)
            except StopIteration:
                data_iter = iter(loader)
                batch = next(data_iter)

            loss, _ = adapter.compute_training_loss(
                batch,
                verify_truncation=(step == 1 and micro == 0),
            )
            (loss / float(cfg.grad_accum_steps)).backward()
            accum_loss += float(loss.detach().item()) / float(cfg.grad_accum_steps)

        grad_norm = float(torch.nn.utils.clip_grad_norm_(trainable, cfg.grad_clip_norm).item())
        optimizer.step()
        final_loss = accum_loss

        if step == 1 or step % cfg.log_every == 0 or step == cfg.max_steps:
            peak_mb = (
                round(torch.cuda.max_memory_allocated() / (1024 ** 2), 2)
                if torch.cuda.is_available()
                else 0.0
            )
            entry = {
                "step": step,
                "loss": round(accum_loss, 6),
                "lr": lr_now,
                "grad_norm": round(grad_norm, 4),
                "peak_vram_mb": peak_mb,
                "elapsed_s": round(time.perf_counter() - t_start, 2),
            }
            with log_file.open("a", encoding="utf-8") as f:
                f.write(json.dumps(entry) + "\n")
            rate = step / max(1e-6, entry["elapsed_s"])
            print(
                f"[{cfg.mode} {step:4d}/{cfg.max_steps}] loss={entry['loss']:.5f} "
                f"lr={lr_now:.2e} gnorm={entry['grad_norm']:.2f} "
                f"vram={peak_mb/1024:.2f}GB ({rate:.2f} step/s)",
                flush=True,
            )

        if cfg.save_every > 0 and step % cfg.save_every == 0 and step < cfg.max_steps:
            save_trainable_adapter(
                adapter.policy,
                out / f"adapter_step_{step:05d}.pt",
                lora_cfg=lora_cfg,
                extra_meta={"mode": cfg.mode, "step": step, "loss": accum_loss},
            )

    final_ckpt = save_trainable_adapter(
        adapter.policy,
        out / "adapter_final.pt",
        lora_cfg=lora_cfg,
        extra_meta={"mode": cfg.mode, "step": cfg.max_steps, "loss": final_loss},
    )
    peak_mb = round(torch.cuda.max_memory_allocated() / (1024 ** 2), 2) if torch.cuda.is_available() else 0.0
    summary = {
        "mode": cfg.mode,
        "optimizer": opt_name,
        "dataset_samples": len(ds),
        "selected_episodes": len(selected_eps),
        "param_info": param_info,
        "final_loss": round(final_loss, 6),
        "peak_vram_mb": peak_mb,
        "elapsed_s": round(time.perf_counter() - t_start, 2),
        "adapter_checkpoint": str(final_ckpt),
        "config": cfg.to_dict(),
    }
    (out / "train_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
