"""Self-contained PyTorch LoRA module & Pi0.5/SmolVLA fine-tuning presets for 24 GB RTX 4090D.

Zero external PEFT dependency:
  - Preserves base layer weights in frozen BF16/FP32 while training low-rank adapters
  - Zero-initializes `lora_B` so initial forward output is strictly identical to base weights
  - Supports compact checkpointing (saves only trainable adapter + un-frozen expert params)
  - Supports three Pi0.5 presets specifically tailored for RECAP ablations:
      1. `vlm_lora_plus_expert` (recommended): VLM attention LoRA + full Action Expert (~15-18 GB)
      2. `vlm_and_expert_lora` (ultra-low VRAM): LoRA on both VLM & Action Expert (~12-13 GB)
      3. `expert_only` (ablation): frozen VLM + full Action Expert (~13 GB)
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from pathlib import Path
import re
from typing import Any, Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass(frozen=True)
class LoRAConfig:
    preset: str = "vlm_lora_plus_expert"
    rank: int = 16
    alpha: float = 32.0
    dropout: float = 0.05

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class LoRALinear(nn.Module):
    """Drop-in replacement for `nn.Linear` adding a frozen-base + low-rank trainable branch."""

    def __init__(
        self,
        base_layer: nn.Linear,
        rank: int = 16,
        alpha: float = 32.0,
        dropout: float = 0.05,
    ) -> None:
        super().__init__()
        if rank <= 0:
            raise ValueError(f"LoRA rank must be > 0, got {rank}")
        self.base_layer = base_layer
        self.in_features = base_layer.in_features
        self.out_features = base_layer.out_features
        self.rank = int(rank)
        self.alpha = float(alpha)
        self.scaling = self.alpha / float(self.rank)
        self.merged = False

        # Freeze base weights permanently
        for p in self.base_layer.parameters():
            p.requires_grad = False

        device = base_layer.weight.device
        # Keep LoRA params in float32 for numerical stability under BF16 base weights
        self.lora_A = nn.Parameter(torch.empty((self.rank, self.in_features), device=device, dtype=torch.float32))
        self.lora_B = nn.Parameter(torch.zeros((self.out_features, self.rank), device=device, dtype=torch.float32))
        self.dropout = nn.Dropout(p=dropout) if dropout > 0.0 else nn.Identity()

        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B)

    @property
    def weight(self) -> torch.Tensor:
        return self.base_layer.weight

    @property
    def bias(self) -> torch.Tensor | None:
        return self.base_layer.bias

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = self.base_layer(x)
        if self.merged:
            return base_out
        x_f32 = self.dropout(x).float()
        delta = F.linear(F.linear(x_f32, self.lora_A), self.lora_B) * self.scaling
        return base_out + delta.to(dtype=base_out.dtype)

    @torch.no_grad()
    def merge(self) -> None:
        if self.merged:
            return
        delta_w = (self.lora_B @ self.lora_A) * self.scaling
        self.base_layer.weight.data.add_(delta_w.to(dtype=self.base_layer.weight.dtype))
        self.merged = True

    @torch.no_grad()
    def unmerge(self) -> None:
        if not self.merged:
            return
        delta_w = (self.lora_B @ self.lora_A) * self.scaling
        self.base_layer.weight.data.sub_(delta_w.to(dtype=self.base_layer.weight.dtype))
        self.merged = False


def _set_submodule(root: nn.Module, dotted_name: str, new_module: nn.Module) -> None:
    parts = dotted_name.split(".")
    parent = root
    for p in parts[:-1]:
        parent = getattr(parent, p)
    setattr(parent, parts[-1], new_module)


def _inject_lora_by_regex(
    model: nn.Module,
    pattern: str,
    rank: int,
    alpha: float,
    dropout: float,
) -> List[str]:
    rx = re.compile(pattern)
    matched: List[Tuple[str, nn.Linear]] = []
    for name, mod in model.named_modules():
        if isinstance(mod, nn.Linear) and rx.search(name):
            matched.append((name, mod))
    injected: List[str] = []
    for name, linear_mod in matched:
        _set_submodule(model, name, LoRALinear(linear_mod, rank=rank, alpha=alpha, dropout=dropout))
        injected.append(name)
    return injected


def apply_pi05_lora_preset(
    model: nn.Module,
    cfg: LoRAConfig,
    reuse_existing_lora: bool = True,
) -> Dict[str, Any]:
    """Freeze base policy weights and apply a named LoRA / Expert fine-tuning preset.

    Works on LeRobot `PI05Policy`, `SmolVLAPolicy`, or any compatible torch module.
    When `reuse_existing_lora=True` and `LoRALinear` modules are already present (e.g., warm-starting
    RECAP from a cold-start SFT adapter loaded with `merge_adapter=False`), preserves loaded LoRA
    weights and re-enables their gradients without double-wrapping.
    """
    valid_presets = ("vlm_lora_plus_expert", "vlm_and_expert_lora", "expert_only", "all_attn_lora", "full_weights")
    if cfg.preset not in valid_presets:
        raise ValueError(f"Unknown LoRA preset '{cfg.preset}'. Choose from {valid_presets}")

    # 1. Freeze everything first
    for p in model.parameters():
        p.requires_grad = False

    existing_lora = [name for name, mod in model.named_modules() if isinstance(mod, LoRALinear)]
    injected_lora: List[str] = []
    unfrozen_modules: List[str] = []

    def _enable_existing_lora() -> List[str]:
        names: List[str] = []
        for name, mod in model.named_modules():
            if isinstance(mod, LoRALinear):
                if mod.merged:
                    mod.unmerge()
                mod.lora_A.requires_grad = True
                mod.lora_B.requires_grad = True
                names.append(name)
        return names

    if cfg.preset == "vlm_lora_plus_expert":
        # Adapt PaliGemma / VLM attention so Advantage tokens gain dedicated attention pathways
        if reuse_existing_lora and existing_lora:
            injected_lora = _enable_existing_lora()
        else:
            injected_lora = _inject_lora_by_regex(
                model,
                r"(paligemma\.model\.language_model|paligemma\.language_model|vlm_with_expert\.vlm).*self_attn\.(q|k|v|o)_proj$",
                rank=cfg.rank,
                alpha=cfg.alpha,
                dropout=cfg.dropout,
            )
        # Unfreeze full Action Expert + flow projections
        expert_rx = re.compile(
            r"(gemma_expert\.model|lm_expert|action_in_proj|action_out_proj|time_mlp_in|time_mlp_out|action_time_mlp)"
        )
        for name, param in model.named_parameters():
            if expert_rx.search(name) and "lm_head" not in name:
                param.requires_grad = True
                unfrozen_modules.append(name)

    elif cfg.preset == "vlm_and_expert_lora":
        if reuse_existing_lora and existing_lora:
            injected_lora = _enable_existing_lora()
        else:
            injected_lora = _inject_lora_by_regex(
                model,
                r"self_attn\.(q|k|v|o)_proj$",
                rank=cfg.rank,
                alpha=cfg.alpha,
                dropout=cfg.dropout,
            )
        proj_rx = re.compile(r"(action_in_proj|action_out_proj|time_mlp_in|time_mlp_out|action_time_mlp)")
        for name, param in model.named_parameters():
            if proj_rx.search(name):
                param.requires_grad = True
                unfrozen_modules.append(name)

    elif cfg.preset == "expert_only":
        expert_rx = re.compile(
            r"(gemma_expert\.model|lm_expert|action_in_proj|action_out_proj|time_mlp_in|time_mlp_out|action_time_mlp)"
        )
        for name, param in model.named_parameters():
            if expert_rx.search(name) and "lm_head" not in name:
                param.requires_grad = True
                unfrozen_modules.append(name)

    elif cfg.preset == "all_attn_lora":
        if reuse_existing_lora and existing_lora:
            injected_lora = _enable_existing_lora()
        else:
            injected_lora = _inject_lora_by_regex(
                model,
                r"(q|k|v|o)_proj$",
                rank=cfg.rank,
                alpha=cfg.alpha,
                dropout=cfg.dropout,
            )

    elif cfg.preset == "full_weights":
        # Unfreeze all parameters (e.g., ViT + VLM + Action Expert on lightweight SmolVLA-450M)
        for name, param in model.named_parameters():
            if "lm_head" not in name:
                param.requires_grad = True
                unfrozen_modules.append(name)

    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return {
        "preset": cfg.preset,
        "lora_layers_injected": len(injected_lora),
        "unfrozen_param_tensors": len(unfrozen_modules),
        "total_params": total_params,
        "trainable_params": trainable_params,
        "trainable_pct": round(100.0 * trainable_params / max(1, total_params), 3),
        "trainable_fp32_mb": round(trainable_params * 4 / (1024 ** 2), 2),
    }


def merge_lora_weights(model: nn.Module) -> int:
    """Fold all LoRALinear adapters into their base Linear weights for zero-overhead inference."""
    count = 0
    for mod in model.modules():
        if isinstance(mod, LoRALinear):
            mod.merge()
            count += 1
    return count


def save_trainable_adapter(
    model: nn.Module,
    save_path: Path | str,
    lora_cfg: LoRAConfig,
    extra_meta: Dict[str, Any] | None = None,
) -> Path:
    """Save only trainable parameters (LoRA + unfrozen expert heads) to keep disk usage tiny."""
    out = Path(save_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    state = {
        name: param.detach().cpu()
        for name, param in model.named_parameters()
        if param.requires_grad
    }
    payload = {
        "lora_config": lora_cfg.to_dict(),
        "extra_meta": extra_meta or {},
        "state_dict": state,
    }
    torch.save(payload, out)
    return out


def load_trainable_adapter(
    model: nn.Module,
    adapter_path: Path | str,
    apply_preset_if_needed: bool = True,
) -> Dict[str, Any]:
    """Load a saved trainable adapter checkpoint back into a base policy."""
    ckpt = torch.load(Path(adapter_path), map_location="cpu", weights_only=False)
    lora_cfg = LoRAConfig(**ckpt["lora_config"])
    has_lora = any(isinstance(m, LoRALinear) for m in model.modules())
    if apply_preset_if_needed and not has_lora:
        apply_pi05_lora_preset(model, lora_cfg)

    missing, unexpected = model.load_state_dict(ckpt["state_dict"], strict=False)
    # Only fail if any saved adapter key was unexpected (missing base frozen keys is expected)
    if unexpected:
        raise RuntimeError(f"Unexpected keys while loading adapter {adapter_path}: {unexpected[:5]}")
    return {
        "loaded_tensors": len(ckpt["state_dict"]),
        "lora_config": lora_cfg.to_dict(),
        "extra_meta": ckpt.get("extra_meta", {}),
    }
