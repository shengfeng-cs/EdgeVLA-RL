"""Paradigm-agnostic VLA adapter and Pi0.5 RL adapter for LeRobot 0.4.4.

Provides:
  1. `BaseVLAAdapter`: clean interface ready for Flow-Matching policies (Pi0.5, SmolVLA) and
     future Discrete-Token / Speculative policies (e.g., Amazon FAR Ora via `lerobot/ora`).
  2. `format_recap_prompt` & `verify_prompt_not_truncated`: places `Advantage: positive/negative.`
     inside the exact `Task: ...` slot consumed by `Pi05PrepareStateTokenizerProcessorStep` before
     discretized state tokens, preventing silent truncation at `tokenizer_max_length=200`.
  3. `Pi05RLAdapter`:
       - Safe streaming safetensors loader (fixes weight-tied `embed_tokens` bug)
       - Safe untied `lm_head` offload (`data_ptr()` check, saves ~1.58 GB BF16 VRAM)
       - PyTorch 2.12 Inductor BF16 SDPA mask patch for `torch.compile(denoise_step)`
       - **Single-pass VLM prefix feature extraction + custom initial-noise Flow Matching sampling**:
         extracts 2048-d pooled VLM features for FREE during inference for both V_phi and VLM-Feature DSRL!
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn

from edgevla_rl.envs.libero_env import FormattedObs
from edgevla_rl.models.lora import (
    LoRAConfig,
    apply_pi05_lora_preset,
    load_trainable_adapter,
    merge_lora_weights,
)


ADVANTAGE_SUFFIXES: Dict[str, str] = {
    "positive": "Advantage: positive.",
    "negative": "Advantage: negative.",
    "uncond": "",
}


def format_recap_prompt(task_description: str, advantage_mode: str = "uncond") -> str:
    """Inject RECAP binary advantage tag into the task slot before Pi0.5's discretized State suffix.

    LeRobot's `Pi05PrepareStateTokenizerProcessorStep` formats `task` as:
        `Task: {cleaned_task}, State: {32_ints};\\nAction: `
    Placing `Advantage: positive.` at the end of `task` places it right before `, State:` well
    inside the 200-token budget (typical total length ~85-100 tokens).
    """
    if advantage_mode not in ADVANTAGE_SUFFIXES:
        raise ValueError(f"Invalid advantage_mode '{advantage_mode}'. Choose from {list(ADVANTAGE_SUFFIXES)}")
    base = task_description.strip()
    suffix = ADVANTAGE_SUFFIXES[advantage_mode]
    if not suffix:
        return base
    if not base.endswith((".", "!", "?")):
        base = base + "."
    return f"{base} {suffix}"


def verify_prompt_not_truncated(
    attention_mask: torch.Tensor,
    tokenizer_max_length: int = 200,
) -> Dict[str, Any]:
    """Assert that right-padded language tokens did not clip at `tokenizer_max_length`."""
    lengths = attention_mask.long().sum(dim=-1)
    max_used = int(lengths.max().item())
    if max_used >= tokenizer_max_length:
        raise RuntimeError(
            f"RECAP prompt hit tokenizer_max_length ({max_used}/{tokenizer_max_length})! "
            "Increase `tokenizer_max_length` or shorten prompt so Advantage tags are never truncated."
        )
    return {
        "max_tokens_used": max_used,
        "tokenizer_max_length": tokenizer_max_length,
        "headroom_tokens": tokenizer_max_length - max_used,
    }


def offload_unused_pi05_lm_heads(policy: nn.Module) -> int:
    """Safely move untied `lm_head` modules to CPU (never touching weight-tied `embed_tokens`)."""
    pwe = getattr(getattr(policy, "model", None), "paligemma_with_expert", None)
    if pwe is None:
        return 0
    offloaded = 0
    for sub in (getattr(pwe, "paligemma", None), getattr(pwe, "gemma_expert", None)):
        lm_head = getattr(sub, "lm_head", None)
        if lm_head is None:
            continue
        emb = getattr(getattr(sub, "model", None), "embed_tokens", None) or getattr(
            getattr(getattr(sub, "model", None), "language_model", None), "embed_tokens", None
        )
        lm_w = getattr(lm_head, "weight", None)
        emb_w = getattr(emb, "weight", None) if emb is not None else None
        if isinstance(lm_w, torch.Tensor) and isinstance(emb_w, torch.Tensor) and lm_w.data_ptr() == emb_w.data_ptr():
            continue
        try:
            lm_head.to("cpu")
            for p in lm_head.parameters():
                p.requires_grad = False
            offloaded += 1
        except Exception:
            pass
    if offloaded > 0 and torch.cuda.is_available():
        torch.cuda.empty_cache()
    return offloaded


def _select_image_keys(input_features: Dict[str, Any]) -> Tuple[Optional[str], Optional[str]]:
    vis_keys = [k for k in input_features.keys() if "image" in k.lower() and "empty" not in k.lower()]
    if not vis_keys:
        return None, None
    agent_key = None
    wrist_key = None
    for k in vis_keys:
        low = k.lower()
        if any(tag in low for tag in ("wrist", "hand", "image2", "camera2", "cam_wrist")):
            wrist_key = k
        elif any(tag in low for tag in ("front", "agent", "top", "exterior", "camera1", "image")):
            if agent_key is None:
                agent_key = k
    remaining = [k for k in vis_keys if k not in (agent_key, wrist_key)]
    if agent_key is None and remaining:
        agent_key = remaining.pop(0)
    if wrist_key is None and remaining:
        wrist_key = remaining.pop(0)
    return agent_key, wrist_key


def _stack_hwc_uint8_to_bchw_float(imgs: Sequence[np.ndarray], device: torch.device) -> torch.Tensor:
    arr = np.stack(imgs, axis=0).astype(np.float32)
    if arr.max() > 1.0:
        arr = arr / 255.0
    return torch.from_numpy(arr).permute(0, 3, 1, 2).contiguous().to(device=device, dtype=torch.float32)


class BaseVLAAdapter(ABC):
    """Paradigm-agnostic policy adapter (Flow Matching today; extensible to Discrete-Token Ora)."""

    @property
    @abstractmethod
    def action_dim(self) -> int:
        ...

    @property
    @abstractmethod
    def chunk_size(self) -> int:
        ...

    @property
    @abstractmethod
    def vlm_feature_dim(self) -> int:
        ...

    @abstractmethod
    def predict_batch(
        self,
        obs_list: Sequence[FormattedObs],
        advantage_mode: str = "uncond",
        custom_noise: Optional[torch.Tensor] = None,
        num_steps: Optional[int] = None,
        return_vlm_features: bool = False,
        cfg_scale: float = 1.0,
    ) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        ...


def adapt_pi05_config_for_libero(cfg: Any, device: torch.device) -> Any:
    """Remap generic `lerobot/pi05_base` config (fp32, 32-dim, 3-cam) to LIBERO's exact contract.

    Zero neural network weights change shape because PI05Pytorch internally pads to 32-dim;
    remapping `input_features`/`output_features` ensures exact 8D state / 7D action quantile
    normalization, 7-dim flow loss truncation, and BF16 weights (7 GB instead of 14 GB).
    """
    from lerobot.configs.types import FeatureType, PolicyFeature  # type: ignore

    cfg.input_features = {
        "observation.images.image": PolicyFeature(type=FeatureType.VISUAL, shape=(3, 256, 256)),
        "observation.images.image2": PolicyFeature(type=FeatureType.VISUAL, shape=(3, 256, 256)),
        "observation.state": PolicyFeature(type=FeatureType.STATE, shape=(8,)),
    }
    cfg.output_features = {
        "action": PolicyFeature(type=FeatureType.ACTION, shape=(7,)),
    }
    if hasattr(cfg, "empty_cameras"):
        cfg.empty_cameras = 1
    if hasattr(cfg, "dtype") and device.type == "cuda" and torch.cuda.is_bf16_supported():
        cfg.dtype = "bfloat16"
    cfg.device = str(device)
    return cfg


def _restore_tied_pi05_embeddings(policy: nn.Module) -> int:
    """Ensure tied `embed_tokens` matches `lm_head` after `from_pretrained` (safetensors omits tied keys)."""
    sd = policy.state_dict()
    pairs = [
        (
            "model.paligemma_with_expert.paligemma.model.language_model.embed_tokens.weight",
            "model.paligemma_with_expert.paligemma.lm_head.weight",
        ),
        (
            "model.paligemma_with_expert.gemma_expert.model.embed_tokens.weight",
            "model.paligemma_with_expert.gemma_expert.lm_head.weight",
        ),
    ]
    restored = 0
    with torch.no_grad():
        for dst_k, src_k in pairs:
            if dst_k in sd and src_k in sd and sd[dst_k].data_ptr() != sd[src_k].data_ptr():
                sd[dst_k].copy_(sd[src_k].to(dtype=sd[dst_k].dtype, device=sd[dst_k].device))
                restored += 1
    return restored


class Pi05RLAdapter(BaseVLAAdapter):
    """Unified LeRobot Pi0.5 / SmolVLA adapter supporting RECAP training, VLM feature hooks & DSRL."""

    def __init__(
        self,
        model_repo: str = "lerobot/pi05_libero_finetuned",
        policy_type: str = "pi05",
        device_str: Optional[str] = None,
        denoising_steps: Optional[int] = None,
        quant_plan: str = "bf16",
        compile_denoise: bool = False,
        offload_lm_head: bool = True,
        adapter_ckpt: Optional[str | Path] = None,
        merge_adapter: bool = False,
        processor_dir: Optional[str | Path] = None,
        dataset_stats: Optional[Dict[str, Dict[str, torch.Tensor]]] = None,
        libero_contract: bool = False,
    ) -> None:
        self.model_repo = model_repo
        self.policy_type = policy_type
        self.device = torch.device(device_str or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.compute_dtype = (
            torch.bfloat16
            if (self.device.type == "cuda" and torch.cuda.is_bf16_supported())
            else torch.float32
        )

        needs_libero_remap = bool(
            libero_contract
            or dataset_stats is not None
            or processor_dir is not None
            or ("pi05_base" in str(model_repo).lower())
        )

        # Prefer EdgeVLA-Bench's battle-tested loader for already-LIBERO-formatted checkpoints & quantization
        loaded_via_bench = False
        if not needs_libero_remap:
            try:
                from edgevla_bench.sim.policy_adapter import load_lerobot_vla  # type: ignore

                bundle = load_lerobot_vla(
                    model_key_or_repo=model_repo,
                    quant_plan_name=quant_plan,
                    policy_type=policy_type,
                    device_str=str(self.device),
                    denoising_steps=denoising_steps,
                    compile_mode=("reduce-overhead" if (compile_denoise and adapter_ckpt is None) else None),
                )
                self.policy = bundle.policy
                self.preprocess = bundle.preprocess
                self.postprocess = bundle.postprocess
                self.agent_image_key = bundle.agent_image_key
                self.wrist_image_key = bundle.wrist_image_key
                self.state_key = bundle.state_key
                self.invert_gripper = bundle.invert_gripper
                loaded_via_bench = True
            except Exception:
                pass

        if not loaded_via_bench:
            self._load_standalone(
                model_repo,
                policy_type,
                denoising_steps,
                compile_denoise and adapter_ckpt is None,
                remap_for_libero=needs_libero_remap,
                quant_plan=quant_plan,
            )

        # Override pre/post-processors with open-source LIBERO q01/q99 stats (essential for `lerobot/pi05_base`!)
        if dataset_stats is not None:
            self._rebuild_processors_from_stats(dataset_stats)
        elif processor_dir is not None:
            self._load_processors_from_dir(processor_dir)

        if offload_lm_head and self.policy_type in ("pi05", "pi0"):
            offload_unused_pi05_lm_heads(self.policy)

        if adapter_ckpt is not None:
            load_trainable_adapter(self.policy, adapter_ckpt, apply_preset_if_needed=True)
            if merge_adapter:
                merge_lora_weights(self.policy)
            self.policy.to(self.device)
            if compile_denoise and self.device.type == "cuda":
                self._try_compile_denoise()

        self.policy.eval()
        self._vlm_dim = self._infer_vlm_dim()

    def _load_standalone(
        self,
        model_repo: str,
        policy_type: str,
        denoising_steps: Optional[int],
        compile_denoise: bool,
        remap_for_libero: bool = False,
        quant_plan: str = "bf16",
    ) -> None:
        from lerobot.configs.policies import PreTrainedConfig  # type: ignore
        from lerobot.policies.factory import make_pre_post_processors  # type: ignore

        if policy_type == "pi05":
            from lerobot.policies.pi05.modeling_pi05 import PI05Policy as PolicyCls  # type: ignore
        elif policy_type == "smolvla":
            from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy as PolicyCls  # type: ignore
        else:
            raise ValueError(f"Unsupported policy_type '{policy_type}'")

        cfg = PreTrainedConfig.from_pretrained(model_repo)
        if hasattr(cfg, "load_vlm_weights"):
            cfg.load_vlm_weights = False
        if hasattr(cfg, "compile_model"):
            cfg.compile_model = False
        if denoising_steps is not None:
            if hasattr(cfg, "num_inference_steps"):
                cfg.num_inference_steps = int(denoising_steps)
            elif hasattr(cfg, "num_steps"):
                cfg.num_steps = int(denoising_steps)
        if remap_for_libero and policy_type == "pi05":
            adapt_pi05_config_for_libero(cfg, self.device)
        else:
            cfg.device = str(self.device)

        self.policy = PolicyCls.from_pretrained(model_repo, config=cfg, strict=False)
        if policy_type == "pi05":
            _restore_tied_pi05_embeddings(self.policy)
        self.policy = self.policy.to(self.device)

        if quant_plan != "bf16":
            try:
                from edgevla_bench.quant.engine import apply_quantization  # type: ignore
                from edgevla_bench.quant.schemes import PRESET_QUANT_PLANS  # type: ignore

                apply_quantization(self.policy, PRESET_QUANT_PLANS[quant_plan], compute_dtype=self.compute_dtype)
            except Exception as exc:
                print(f"[WARN] Quantization plan '{quant_plan}' skipped: {exc}", flush=True)

        self.preprocess = None
        self.postprocess = None
        if not remap_for_libero:
            try:
                self.preprocess, self.postprocess = make_pre_post_processors(
                    self.policy.config,
                    pretrained_path=model_repo,
                    preprocessor_overrides={"device_processor": {"device": str(self.device)}},
                )
            except TypeError:
                self.preprocess, self.postprocess = make_pre_post_processors(self.policy.config, pretrained_path=model_repo)

        in_feats = getattr(self.policy.config, "input_features", {}) or {}
        self.agent_image_key, self.wrist_image_key = _select_image_keys(in_feats)
        state_candidates = [k for k in in_feats.keys() if "state" in k.lower()]
        self.state_key = state_candidates[0] if state_candidates else "observation.state"
        self.invert_gripper = False

        if compile_denoise and self.device.type == "cuda":
            self._try_compile_denoise()

    def _resolve_paligemma_tokenizer_path(self) -> str:
        """Prefer local cached PaliGemma tokenizer over gated HuggingFace `google/paligemma-3b-pt-224`."""
        import os

        env_tok = os.environ.get("EDGEVLA_PALIGEMMA_TOKENIZER")
        candidates = [
            Path(env_tok) if env_tok else None,
            Path(self.model_repo) / "tokenizer",
            Path(__file__).resolve().parents[2] / "checkpoints" / "pi05_base" / "tokenizer",
            Path(__file__).resolve().parents[3] / "EdgeVLA-Bench" / "checkpoints" / "pi05_libero" / "tokenizer",
        ]
        for c in candidates:
            if c is not None and c.is_dir():
                return str(c)
        return "google/paligemma-3b-pt-224"

    def _rebuild_processors_from_stats(self, dataset_stats: Dict[str, Dict[str, torch.Tensor]]) -> None:
        """Build Pi0.5/LeRobot pre & post processors using explicit open-source dataset q01/q99 stats."""
        if self.policy_type == "pi05":
            from lerobot.policies.pi05.processor_pi05 import Pi05PrepareStateTokenizerProcessorStep  # type: ignore
            from lerobot.processor import (  # type: ignore
                AddBatchDimensionProcessorStep,
                DeviceProcessorStep,
                NormalizerProcessorStep,
                PolicyProcessorPipeline,
                RenameObservationsProcessorStep,
                TokenizerProcessorStep,
                UnnormalizerProcessorStep,
            )
            from lerobot.processor.converters import policy_action_to_transition, transition_to_policy_action  # type: ignore
            from lerobot.utils.constants import (  # type: ignore
                POLICY_POSTPROCESSOR_DEFAULT_NAME,
                POLICY_PREPROCESSOR_DEFAULT_NAME,
            )

            cfg = self.policy.config
            tok_path = self._resolve_paligemma_tokenizer_path()
            input_steps = [
                RenameObservationsProcessorStep(rename_map={}),
                AddBatchDimensionProcessorStep(),
                NormalizerProcessorStep(
                    features={**cfg.input_features, **cfg.output_features},
                    norm_map=cfg.normalization_mapping,
                    stats=dataset_stats,
                ),
                Pi05PrepareStateTokenizerProcessorStep(max_state_dim=cfg.max_state_dim),
                TokenizerProcessorStep(
                    tokenizer_name=tok_path,
                    max_length=cfg.tokenizer_max_length,
                    padding_side="right",
                    padding="max_length",
                ),
                DeviceProcessorStep(device=str(self.device)),
            ]
            output_steps = [
                UnnormalizerProcessorStep(
                    features=cfg.output_features,
                    norm_map=cfg.normalization_mapping,
                    stats=dataset_stats,
                ),
                DeviceProcessorStep(device="cpu"),
            ]
            self.preprocess = PolicyProcessorPipeline(steps=input_steps, name=POLICY_PREPROCESSOR_DEFAULT_NAME)
            self.postprocess = PolicyProcessorPipeline(
                steps=output_steps,
                name=POLICY_POSTPROCESSOR_DEFAULT_NAME,
                to_transition=policy_action_to_transition,
                to_output=transition_to_policy_action,
            )
            return

        from lerobot.policies.factory import make_pre_post_processors  # type: ignore

        try:
            self.preprocess, self.postprocess = make_pre_post_processors(
                self.policy.config,
                dataset_stats=dataset_stats,
                preprocessor_overrides={"device_processor": {"device": str(self.device)}},
            )
        except TypeError:
            self.preprocess, self.postprocess = make_pre_post_processors(
                self.policy.config,
                dataset_stats=dataset_stats,
            )

    def _load_processors_from_dir(self, processor_dir: str | Path) -> None:
        """Load saved pre/post-processors (e.g., from Stage 1b cold-start SFT) onto current device."""
        from lerobot.policies.factory import make_pre_post_processors  # type: ignore

        pdir = Path(processor_dir)
        stats_pt = pdir / "libero_norm_stats.pt"
        if stats_pt.is_file():
            stats = torch.load(stats_pt, map_location="cpu", weights_only=False)
            self._rebuild_processors_from_stats(stats)
            return
        try:
            self.preprocess, self.postprocess = make_pre_post_processors(
                self.policy.config,
                pretrained_path=str(pdir),
                preprocessor_overrides={"device_processor": {"device": str(self.device)}},
            )
        except TypeError:
            self.preprocess, self.postprocess = make_pre_post_processors(self.policy.config, pretrained_path=str(pdir))

    def save_processors(self, save_dir: Path | str, dataset_stats: Optional[Dict[str, Dict[str, torch.Tensor]]] = None) -> Path:
        """Persist pre/post-processors & norm stats alongside cold-start SFT / RECAP checkpoints."""
        out = Path(save_dir)
        out.mkdir(parents=True, exist_ok=True)
        if self.preprocess is not None and hasattr(self.preprocess, "save_pretrained"):
            self.preprocess.save_pretrained(out)
        if self.postprocess is not None and hasattr(self.postprocess, "save_pretrained"):
            self.postprocess.save_pretrained(out)
        if dataset_stats is not None:
            torch.save(dataset_stats, out / "libero_norm_stats.pt")
        return out

    def _try_compile_denoise(self) -> None:
        inner = getattr(self.policy, "model", None)
        if inner is None or not hasattr(inner, "denoise_step"):
            return
        try:
            if self.compute_dtype == torch.bfloat16 and hasattr(inner, "_prepare_attention_masks_4d"):
                _orig = inner._prepare_attention_masks_4d
                inner._prepare_attention_masks_4d = lambda att: _orig(att).to(dtype=torch.bfloat16)
            inner.denoise_step = torch.compile(inner.denoise_step, mode="reduce-overhead")
        except Exception as exc:
            print(f"[WARN] torch.compile skipped: {exc}", flush=True)

    def _infer_vlm_dim(self) -> int:
        inner = getattr(self.policy, "model", None)
        pwe = getattr(inner, "paligemma_with_expert", None)
        if pwe is not None:
            cfg = getattr(getattr(pwe, "paligemma", None), "config", None)
            text_cfg = getattr(cfg, "text_config", cfg)
            if text_cfg is not None and hasattr(text_cfg, "hidden_size"):
                return int(text_cfg.hidden_size)
        vwe = getattr(inner, "vlm_with_expert", None)
        if vwe is not None:
            for obj in (
                getattr(vwe, "config", None),
                getattr(getattr(vwe, "vlm", None), "config", None),
                getattr(vwe.get_vlm_model(), "config", None) if hasattr(vwe, "get_vlm_model") else None,
            ):
                if obj is None:
                    continue
                text_cfg = getattr(obj, "text_config", obj)
                if text_cfg is not None and hasattr(text_cfg, "hidden_size"):
                    return int(text_cfg.hidden_size)
        return 2048

    @property
    def action_dim(self) -> int:
        out_feats = getattr(self.policy.config, "output_features", {}) or {}
        if "action" in out_feats:
            return int(out_feats["action"].shape[0])
        return 7

    @property
    def max_action_dim(self) -> int:
        return int(getattr(self.policy.config, "max_action_dim", 32))

    @property
    def chunk_size(self) -> int:
        return int(getattr(self.policy.config, "chunk_size", 50))

    @property
    def vlm_feature_dim(self) -> int:
        return self._vlm_dim

    def build_raw_batch(
        self,
        obs_list: Sequence[FormattedObs],
        advantage_modes: Optional[Sequence[str]] = None,
    ) -> Dict[str, Any]:
        modes = advantage_modes or (["uncond"] * len(obs_list))
        tasks = [format_recap_prompt(o.task_description, m) for o, m in zip(obs_list, modes, strict=True)]
        states = np.stack([o.state for o in obs_list], axis=0).astype(np.float32)
        batch: Dict[str, Any] = {
            "task": tasks,
            self.state_key: torch.from_numpy(states).to(device=self.device, dtype=torch.float32),
        }
        if self.agent_image_key is not None:
            batch[self.agent_image_key] = _stack_hwc_uint8_to_bchw_float([o.agentview_rgb for o in obs_list], self.device)
        if self.wrist_image_key is not None:
            batch[self.wrist_image_key] = _stack_hwc_uint8_to_bchw_float([o.wrist_rgb for o in obs_list], self.device)
        return batch

    def _postprocess_actions(self, chunk_t: torch.Tensor) -> np.ndarray:
        if self.postprocess is not None:
            try:
                out = self.postprocess(chunk_t)
                chunk_t = out["action"] if isinstance(out, dict) and "action" in out else out
            except Exception:
                out = self.postprocess({"action": chunk_t})
                chunk_t = out["action"] if isinstance(out, dict) else out
        arr = chunk_t.detach().float().cpu().numpy()
        if arr.ndim == 2:
            arr = arr[None, :, :]
        return arr.astype(np.float32)

    @torch.no_grad()
    def encode_vlm_prefix_and_cache(
        self,
        proc_batch: Dict[str, Any],
    ) -> Tuple[torch.Tensor, torch.Tensor, Any]:
        """Single-pass Pi0.5 / SmolVLA VLM prefill returning BOTH pooled VLM features (B, D) and KV cache."""
        from lerobot.utils.constants import OBS_LANGUAGE_ATTENTION_MASK, OBS_LANGUAGE_TOKENS  # type: ignore

        inner = self.policy.model
        if self.policy_type == "smolvla":
            from lerobot.policies.smolvla.modeling_smolvla import make_att_2d_masks  # type: ignore

            proc_b = self.policy._prepare_batch(proc_batch) if hasattr(self.policy, "_prepare_batch") else proc_batch
            images, img_masks = self.policy.prepare_images(proc_b)
            state = self.policy.prepare_state(proc_b)
            tokens = proc_b[OBS_LANGUAGE_TOKENS]
            masks = proc_b[OBS_LANGUAGE_ATTENTION_MASK]

            use_autocast = self.device.type == "cuda"
            with torch.autocast(device_type=self.device.type, dtype=self.compute_dtype, enabled=use_autocast):
                prefix_embs, prefix_pad_masks, prefix_att_masks = inner.embed_prefix(
                    images, img_masks, tokens, masks, state=state
                )
                att_2d = make_att_2d_masks(prefix_pad_masks, prefix_att_masks)
                pos_ids = torch.cumsum(prefix_pad_masks, dim=1) - 1
                (prefix_out, _), past_key_values = inner.vlm_with_expert.forward(
                    attention_mask=att_2d,
                    position_ids=pos_ids,
                    past_key_values=None,
                    inputs_embeds=[prefix_embs, None],
                    use_cache=inner.config.use_cache,
                    fill_kv_cache=True,
                )
            valid = prefix_pad_masks.unsqueeze(-1).float()
            pooled = (prefix_out.float() * valid).sum(dim=1) / valid.sum(dim=1).clamp(min=1.0)
            return pooled, prefix_pad_masks, past_key_values

        from lerobot.policies.pi05.modeling_pi05 import make_att_2d_masks  # type: ignore

        images, img_masks = self.policy._preprocess_images(proc_batch)
        tokens = proc_batch[OBS_LANGUAGE_TOKENS]
        masks = proc_batch[OBS_LANGUAGE_ATTENTION_MASK]

        prefix_embs, prefix_pad_masks, prefix_att_masks = inner.embed_prefix(images, img_masks, tokens, masks)
        att_2d = make_att_2d_masks(prefix_pad_masks, prefix_att_masks)
        pos_ids = torch.cumsum(prefix_pad_masks, dim=1) - 1
        att_4d = inner._prepare_attention_masks_4d(att_2d)

        inner.paligemma_with_expert.paligemma.language_model.config._attn_implementation = "eager"
        (prefix_out, _), past_key_values = inner.paligemma_with_expert.forward(
            attention_mask=att_4d,
            position_ids=pos_ids,
            past_key_values=None,
            inputs_embeds=[prefix_embs, None],
            use_cache=True,
        )
        # Masked mean pooling across all valid visual + language prefix tokens
        valid = prefix_pad_masks.unsqueeze(-1).float()
        pooled = (prefix_out.float() * valid).sum(dim=1) / valid.sum(dim=1).clamp(min=1.0)
        return pooled, prefix_pad_masks, past_key_values

    @torch.no_grad()
    def denoise_from_cache(
        self,
        prefix_pad_masks: torch.Tensor,
        past_key_values: Any,
        noise: Optional[torch.Tensor] = None,
        num_steps: Optional[int] = None,
    ) -> torch.Tensor:
        """Run K-step Flow Matching denoising from a precomputed VLM KV cache and custom initial noise."""
        inner = self.policy.model
        bsize = prefix_pad_masks.shape[0]
        device = prefix_pad_masks.device
        default_steps = getattr(
            self.policy.config,
            "num_inference_steps",
            getattr(self.policy.config, "num_steps", 10),
        )
        steps = int(num_steps or default_steps)

        if noise is None:
            x_t = inner.sample_noise((bsize, self.chunk_size, self.max_action_dim), device)
        else:
            x_t = noise.to(device=device, dtype=torch.float32)

        dt = -1.0 / float(steps)
        use_autocast = (self.device.type == "cuda") and (self.policy_type == "smolvla")
        with torch.autocast(device_type=self.device.type, dtype=self.compute_dtype, enabled=use_autocast):
            for s in range(steps):
                t_val = 1.0 + s * dt
                t_tensor = torch.full((bsize,), t_val, dtype=torch.float32, device=device)
                v_t = inner.denoise_step(
                    prefix_pad_masks=prefix_pad_masks,
                    past_key_values=past_key_values,
                    x_t=x_t,
                    timestep=t_tensor,
                )
                x_t = x_t + dt * v_t
        return x_t[:, :, : self.action_dim]

    @torch.no_grad()
    def predict_batch(
        self,
        obs_list: Sequence[FormattedObs],
        advantage_mode: str = "uncond",
        custom_noise: Optional[torch.Tensor] = None,
        num_steps: Optional[int] = None,
        return_vlm_features: bool = False,
        cfg_scale: float = 1.0,
    ) -> Tuple[np.ndarray, Optional[np.ndarray]]:
        """Batched inference returning `(actions_np: (B, H, D), vlm_features_np: Optional[(B, D_vlm)])`."""
        self.policy.eval()
        raw_batch = self.build_raw_batch(obs_list, [advantage_mode] * len(obs_list))
        proc_batch = self.preprocess(raw_batch) if self.preprocess is not None else raw_batch

        if self.policy_type in ("pi05", "smolvla"):
            pooled, pad_masks, kv_cache = self.encode_vlm_prefix_and_cache(proc_batch)
            if cfg_scale > 1.0 and advantage_mode != "uncond":
                # Classifier-Free Guidance (RECAP Sec. IV-B): v = v_uncond + beta * (v_cond - v_uncond)
                raw_uncond = self.build_raw_batch(obs_list, ["uncond"] * len(obs_list))
                proc_uncond = self.preprocess(raw_uncond) if self.preprocess is not None else raw_uncond
                _, u_pad_masks, u_kv_cache = self.encode_vlm_prefix_and_cache(proc_uncond)
                actions_t = self._denoise_with_cfg(
                    cond_pad=pad_masks,
                    cond_kv=kv_cache,
                    uncond_pad=u_pad_masks,
                    uncond_kv=u_kv_cache,
                    cfg_scale=cfg_scale,
                    noise=custom_noise,
                    num_steps=num_steps,
                )
            else:
                actions_t = self.denoise_from_cache(
                    prefix_pad_masks=pad_masks,
                    past_key_values=kv_cache,
                    noise=custom_noise,
                    num_steps=num_steps,
                )
            feats_np = pooled.detach().cpu().numpy().astype(np.float32) if return_vlm_features else None
            return self._postprocess_actions(actions_t), feats_np

        # Generic LeRobot fallback
        use_autocast = self.device.type == "cuda"
        with torch.autocast(device_type=self.device.type, dtype=self.compute_dtype, enabled=use_autocast):
            if custom_noise is not None:
                actions_t = self.policy.predict_action_chunk(proc_batch, noise=custom_noise)
            else:
                actions_t = self.policy.predict_action_chunk(proc_batch)
        return self._postprocess_actions(actions_t), None

    @torch.no_grad()
    def _denoise_with_cfg(
        self,
        cond_pad: torch.Tensor,
        cond_kv: Any,
        uncond_pad: torch.Tensor,
        uncond_kv: Any,
        cfg_scale: float,
        noise: Optional[torch.Tensor],
        num_steps: Optional[int],
    ) -> torch.Tensor:
        inner = self.policy.model
        bsize = cond_pad.shape[0]
        device = cond_pad.device
        steps = int(num_steps or self.policy.config.num_inference_steps)
        x_t = (
            inner.sample_noise((bsize, self.chunk_size, self.max_action_dim), device)
            if noise is None
            else noise.to(device=device, dtype=torch.float32)
        )
        dt = -1.0 / float(steps)
        for s in range(steps):
            t_tensor = torch.full((bsize,), 1.0 + s * dt, dtype=torch.float32, device=device)
            v_cond = inner.denoise_step(cond_pad, cond_kv, x_t, t_tensor).clone()
            v_uncond = inner.denoise_step(uncond_pad, uncond_kv, x_t, t_tensor).clone()
            v_cfg = v_uncond + float(cfg_scale) * (v_cond - v_uncond)
            x_t = x_t + dt * v_cfg
        return x_t[:, :, : self.action_dim]

    def prepare_for_training(
        self,
        lora_cfg: LoRAConfig,
        gradient_checkpointing: bool = True,
    ) -> Dict[str, Any]:
        """Configure policy for 24 GB RTX 4090D training (gradient checkpointing + LoRA preset)."""
        if gradient_checkpointing and hasattr(self.policy.model, "gradient_checkpointing_enable"):
            self.policy.model.gradient_checkpointing_enable()
        info = apply_pi05_lora_preset(self.policy, lora_cfg)
        # For lightweight SmolVLA (450M), keep trainable params in FP32 so small LRs (2e-5) never underflow BF16 ULP
        if self.policy_type == "smolvla":
            for p in self.policy.parameters():
                if p.requires_grad and p.dtype != torch.float32:
                    p.data = p.data.float()
        self.policy.to(self.device)
        return info

    def compute_training_loss(
        self,
        batch_dict: Dict[str, Any],
        verify_truncation: bool = False,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """Preprocess a collated RecapTransitionDataset batch and compute weighted Flow Matching loss."""
        tasks = [
            format_recap_prompt(t, m)
            for t, m in zip(batch_dict["task"], batch_dict["advantage_mode"], strict=True)
        ]
        raw: Dict[str, Any] = {
            "task": tasks,
            self.state_key: batch_dict["state"].to(device=self.device, dtype=torch.float32),
            "action": batch_dict["action"].to(device=self.device, dtype=torch.float32),
        }
        if self.agent_image_key is not None:
            raw[self.agent_image_key] = batch_dict["agentview_rgb"].to(device=self.device, dtype=torch.float32)
        if self.wrist_image_key is not None:
            raw[self.wrist_image_key] = batch_dict["wrist_rgb"].to(device=self.device, dtype=torch.float32)

        proc_batch = self.preprocess(raw) if self.preprocess is not None else raw
        if verify_truncation and "observation.language.attention_mask" in proc_batch:
            verify_prompt_not_truncated(
                proc_batch["observation.language.attention_mask"],
                tokenizer_max_length=int(getattr(self.policy.config, "tokenizer_max_length", 200)),
            )

        weights = batch_dict["sample_weight"].to(device=self.device, dtype=torch.float32)
        use_autocast = (self.device.type == "cuda") and (self.policy_type == "smolvla")
        with torch.autocast(device_type=self.device.type, dtype=self.compute_dtype, enabled=use_autocast):
            per_sample_loss, loss_dict = self.policy.forward(proc_batch, reduction="none")
        weighted_loss = (per_sample_loss.float() * weights).sum() / weights.sum().clamp(min=1e-6)
        metrics = {
            "loss": float(weighted_loss.detach().item()),
            "raw_loss": float(loss_dict.get("loss", weighted_loss.detach().item())),
        }
        return weighted_loss, metrics
