"""Unit tests for RECAP prompt injection/truncation guard and self-contained Pi0.5 LoRA presets."""

from pathlib import Path

import pytest
import torch
import torch.nn as nn

from edgevla_rl.models.lora import (
    LoRAConfig,
    LoRALinear,
    apply_pi05_lora_preset,
    load_trainable_adapter,
    merge_lora_weights,
    save_trainable_adapter,
)
from edgevla_rl.models.pi05_adapter import format_recap_prompt, verify_prompt_not_truncated


class _MockAttn(nn.Module):
    def __init__(self, d: int):
        super().__init__()
        self.q_proj = nn.Linear(d, d)
        self.k_proj = nn.Linear(d, d)
        self.v_proj = nn.Linear(d, d)
        self.o_proj = nn.Linear(d, d)


class _MockLayer(nn.Module):
    def __init__(self, d: int):
        super().__init__()
        self.self_attn = _MockAttn(d)


class _MockPi05(nn.Module):
    """Lightweight structural replica of LeRobot PI05Policy module hierarchy."""

    def __init__(self, d_vlm: int = 32, d_exp: int = 16):
        super().__init__()
        self.paligemma = nn.Module()
        self.paligemma.language_model = nn.Module()
        self.paligemma.language_model.layers = nn.ModuleList([_MockLayer(d_vlm)])
        self.paligemma.lm_head = nn.Linear(d_vlm, 64)
        self.gemma_expert = nn.Module()
        self.gemma_expert.model = nn.Module()
        self.gemma_expert.model.layers = nn.ModuleList([_MockLayer(d_exp)])
        self.action_in_proj = nn.Linear(32, d_exp)
        self.action_out_proj = nn.Linear(d_exp, 32)
        self.time_mlp_in = nn.Linear(d_exp, d_exp)
        self.time_mlp_out = nn.Linear(d_exp, d_exp)


def test_recap_prompt_formatting_and_truncation_guard():
    p_pos = format_recap_prompt("put the red bowl on the plate", "positive")
    p_neg = format_recap_prompt("put the red bowl on the plate.", "negative")
    p_unc = format_recap_prompt("put the red bowl on the plate", "uncond")
    assert p_pos == "put the red bowl on the plate. Advantage: positive."
    assert p_neg == "put the red bowl on the plate. Advantage: negative."
    assert p_unc == "put the red bowl on the plate"

    # Non-truncated mask passes with headroom
    mask_ok = torch.zeros((2, 200), dtype=torch.bool)
    mask_ok[:, :95] = True
    info = verify_prompt_not_truncated(mask_ok, tokenizer_max_length=200)
    assert info["max_tokens_used"] == 95
    assert info["headroom_tokens"] == 105

    # Clipped mask (200/200 active) raises RuntimeError
    mask_clipped = torch.ones((2, 200), dtype=torch.bool)
    with pytest.raises(RuntimeError, match="tokenizer_max_length"):
        verify_prompt_not_truncated(mask_clipped, tokenizer_max_length=200)


def test_lora_zero_init_and_merge_equivalence():
    torch.manual_seed(0)
    base = nn.Linear(16, 12)
    x = torch.randn(4, 16)
    y_base = base(x).detach()

    lora = LoRALinear(base, rank=4, alpha=8.0, dropout=0.0)
    # Zero-initialized lora_B -> strictly identical to base output before training
    assert torch.allclose(lora(x), y_base, atol=1e-6)

    # Perturb lora_B -> merge -> unmerge exact equivalence
    with torch.no_grad():
        lora.lora_B.normal_(0.0, 0.1)
    y_unmerged = lora(x).detach()
    assert not torch.allclose(y_unmerged, y_base)

    lora.merge()
    y_merged = lora(x).detach()
    assert torch.allclose(y_merged, y_unmerged, atol=1e-5)

    lora.unmerge()
    assert torch.allclose(lora(x), y_unmerged, atol=1e-5)


def test_pi05_lora_presets_and_checkpoint_roundtrip(tmp_path: Path):
    # Preset 1: vlm_lora_plus_expert
    m1 = _MockPi05()
    cfg1 = LoRAConfig(preset="vlm_lora_plus_expert", rank=4, alpha=8.0, dropout=0.0)
    info1 = apply_pi05_lora_preset(m1, cfg1)
    assert info1["lora_layers_injected"] == 4
    assert m1.action_out_proj.weight.requires_grad is True
    assert m1.paligemma.lm_head.weight.requires_grad is False

    # Mutate trainable weights, save compact adapter, reload into fresh model
    with torch.no_grad():
        m1.paligemma.language_model.layers[0].self_attn.q_proj.lora_B.fill_(0.25)
        m1.action_out_proj.bias.fill_(0.5)

    ckpt_path = save_trainable_adapter(m1, tmp_path / "adapter.pt", cfg1)
    m1_copy = _MockPi05()
    loaded = load_trainable_adapter(m1_copy, ckpt_path, apply_preset_if_needed=True)
    assert loaded["loaded_tensors"] > 0
    assert torch.allclose(
        m1_copy.paligemma.language_model.layers[0].self_attn.q_proj.lora_B,
        torch.full_like(m1_copy.paligemma.language_model.layers[0].self_attn.q_proj.lora_B, 0.25),
    )
    assert torch.allclose(m1_copy.action_out_proj.bias, torch.full_like(m1_copy.action_out_proj.bias, 0.5))

    # Warm-start reuse_existing_lora=True preserves loaded LoRA weights & re-enables grads without double wrapping
    info_warm = apply_pi05_lora_preset(m1_copy, cfg1, reuse_existing_lora=True)
    assert info_warm["lora_layers_injected"] == 4
    q_lora = m1_copy.paligemma.language_model.layers[0].self_attn.q_proj
    assert isinstance(q_lora, LoRALinear) and not isinstance(q_lora.base_layer, LoRALinear)
    assert q_lora.lora_B.requires_grad is True
    assert torch.allclose(q_lora.lora_B, torch.full_like(q_lora.lora_B, 0.25))

    assert merge_lora_weights(m1_copy) == 4

    # Preset 2: expert_only (0 LoRA layers, VLM fully frozen)
    m2 = _MockPi05()
    info2 = apply_pi05_lora_preset(m2, LoRAConfig(preset="expert_only"))
    assert info2["lora_layers_injected"] == 0
    assert m2.paligemma.language_model.layers[0].self_attn.q_proj.weight.requires_grad is False
    assert m2.gemma_expert.model.layers[0].self_attn.q_proj.weight.requires_grad is True
