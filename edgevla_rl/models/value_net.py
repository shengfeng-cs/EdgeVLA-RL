"""201-bin Distributional Value Function V_phi(o_t, l) and Gate 3 Sanity Check diagnostics.

Designed for fast, overfitting-resistant training on RTX 4090D (~2.5 GB VRAM):
  - Consumes cached 2048-d frozen VLM prefix embeddings (dual-view + task already fused by PaliGemma!)
    concatenated with 8D proprioceptive state + learned task embedding.
  - Predicts 201 categorical return bins over [-1, 0] trained with HL-Gauss cross-entropy.
  - Enforces strict episode-level validation Sanity Checks before entering RECAP policy training:
      1. Mean Spearman progress correlation on held-out successful episodes
      2. Terminal-window ROC-AUC separating held-out successes vs failures
      3. Per-episode curve export for visual inspection of value drops on grasp/slip failures
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import asdict, dataclass
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy.stats import spearmanr
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from edgevla_rl.data.dataset import ValueFeatureDataset, split_episodes_train_val
from edgevla_rl.data.returns import (
    binarize_advantages_per_task,
    bins_to_expected_value,
    compute_nstep_advantages,
    hl_gauss_targets,
)
from edgevla_rl.data.schema import RolloutDatasetReader


@dataclass
class ValueTrainConfig:
    num_bins: int = 201
    hl_gauss_sigma_bins: float = 1.5
    hidden_dim: int = 512
    num_layers: int = 3
    dropout: float = 0.1
    val_episode_fraction: float = 0.2
    batch_size: int = 128
    lr: float = 3.0e-4
    weight_decay: float = 1.0e-2
    epochs: int = 25
    seed: int = 42
    gate_min_spearman: float = 0.75
    gate_min_roc_auc: float = 0.85

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


class _ResMLPBlock(nn.Module):
    def __init__(self, dim: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.fc1 = nn.Linear(dim, dim * 2)
        self.fc2 = nn.Linear(dim * 2, dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm(x)
        h = self.drop(F.silu(self.fc1(h)))
        h = self.drop(self.fc2(h))
        return x + h


class DistributionalValueNet(nn.Module):
    """201-bin categorical value head over frozen VLM prefix features + proprioceptive state."""

    def __init__(
        self,
        vlm_feature_dim: int = 2048,
        state_dim: int = 8,
        num_tasks: int = 10,
        hidden_dim: int = 512,
        num_layers: int = 3,
        num_bins: int = 201,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.vlm_feature_dim = int(vlm_feature_dim)
        self.state_dim = int(state_dim)
        self.num_tasks = max(1, int(num_tasks))
        self.num_bins = int(num_bins)

        self.vlm_norm = nn.LayerNorm(self.vlm_feature_dim)
        self.vlm_proj = nn.Linear(self.vlm_feature_dim, 256)
        self.state_norm = nn.LayerNorm(self.state_dim)
        self.state_proj = nn.Linear(self.state_dim, 64)
        self.task_emb = nn.Embedding(self.num_tasks, 64)
        self.in_proj = nn.Linear(256 + 64 + 64, hidden_dim)
        self.blocks = nn.ModuleList([_ResMLPBlock(hidden_dim, dropout=dropout) for _ in range(num_layers)])
        self.out_norm = nn.LayerNorm(hidden_dim)
        self.head = nn.Linear(hidden_dim, self.num_bins)

    def forward(
        self,
        vlm_feature: torch.Tensor,
        state: torch.Tensor,
        task_index: torch.Tensor,
    ) -> torch.Tensor:
        vf = F.silu(self.vlm_proj(self.vlm_norm(vlm_feature.float())))
        st = F.silu(self.state_proj(self.state_norm(state.float())))
        te = self.task_emb(task_index.long().clamp(0, self.num_tasks - 1))
        h = F.silu(self.in_proj(torch.cat([vf, st, te], dim=-1)))
        for blk in self.blocks:
            h = blk(h)
        return self.head(self.out_norm(h))

    @torch.no_grad()
    def predict_value(
        self,
        vlm_feature: torch.Tensor,
        state: torch.Tensor,
        task_index: torch.Tensor,
    ) -> torch.Tensor:
        logits = self.forward(vlm_feature, state, task_index)
        return bins_to_expected_value(logits, vmin=-1.0, vmax=0.0)

    def compute_loss(
        self,
        vlm_feature: torch.Tensor,
        state: torch.Tensor,
        task_index: torch.Tensor,
        target_return: torch.Tensor,
        sigma_bins: float = 1.5,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        logits = self.forward(vlm_feature, state, task_index)
        target_probs = hl_gauss_targets(
            target_return,
            num_bins=self.num_bins,
            vmin=-1.0,
            vmax=0.0,
            sigma_bins=sigma_bins,
        )
        log_probs = F.log_softmax(logits.float(), dim=-1)
        loss = -(target_probs * log_probs).sum(dim=-1).mean()
        pred_v = bins_to_expected_value(logits, vmin=-1.0, vmax=0.0)
        mae = torch.abs(pred_v - target_return.float()).mean()
        return loss, mae


def _compute_binary_roc_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Exact rank-based ROC-AUC without requiring scikit-learn."""
    y = np.asarray(y_true, dtype=np.int64)
    s = np.asarray(y_score, dtype=np.float64)
    pos = y == 1
    neg = y == 0
    n_pos = int(np.sum(pos))
    n_neg = int(np.sum(neg))
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    # Average ranks for ties
    order = np.argsort(s)
    ranks = np.empty_like(order, dtype=np.float64)
    i = 0
    while i < len(s):
        j = i
        while j + 1 < len(s) and s[order[j + 1]] == s[order[i]]:
            j += 1
        avg_rank = 0.5 * (i + j) + 1.0
        ranks[order[i : j + 1]] = avg_rank
        i = j + 1
    sum_pos_ranks = float(np.sum(ranks[pos]))
    return float((sum_pos_ranks - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


@torch.no_grad()
def evaluate_value_sanity_checks(
    model: DistributionalValueNet,
    dataset: ValueFeatureDataset,
    device: torch.device,
    gate_min_spearman: float = 0.75,
    gate_min_roc_auc: float = 0.85,
) -> Dict[str, Any]:
    """Run Gate 3 Sanity Checks on held-out validation episodes."""
    model.eval()
    loader = DataLoader(dataset, batch_size=256, shuffle=False)
    preds: List[np.ndarray] = []
    for batch in loader:
        v = model.predict_value(
            batch["vlm_feature"].to(device),
            batch["state"].to(device),
            batch["task_index"].to(device),
        )
        preds.append(v.cpu().numpy())
    all_pred = np.concatenate(preds, axis=0)
    all_true = dataset.returns.numpy()
    mae = float(np.mean(np.abs(all_pred - all_true)))

    by_ep: Dict[int, List[Tuple[int, float, float, int]]] = defaultdict(list)
    for i in range(len(dataset)):
        by_ep[int(dataset.episode_ids[i])].append(
            (int(dataset.frame_indices[i]), float(all_pred[i]), float(all_true[i]), int(dataset.episode_success[i]))
        )

    succ_spearmans: List[float] = []
    term_labels: List[int] = []
    term_scores: List[float] = []
    succ_means: List[float] = []
    fail_means: List[float] = []
    sample_curves: Dict[str, Any] = {}

    for eid, items in sorted(by_ep.items()):
        items.sort(key=lambda x: x[0])
        idxs = np.asarray([x[0] for x in items], dtype=np.float64)
        p_arr = np.asarray([x[1] for x in items], dtype=np.float64)
        t_arr = np.asarray([x[2] for x in items], dtype=np.float64)
        is_succ = int(items[0][3])

        tail_start = max(0, int(len(p_arr) * 0.8))
        tail_score = float(np.mean(p_arr[tail_start:]))
        term_labels.append(is_succ)
        term_scores.append(tail_score)

        if is_succ == 1:
            succ_means.append(float(np.mean(p_arr)))
            if len(p_arr) >= 5 and np.std(p_arr) > 1e-8:
                rho = float(spearmanr(idxs, p_arr).statistic)
                if not np.isnan(rho):
                    succ_spearmans.append(rho)
        else:
            fail_means.append(float(np.mean(p_arr)))

        if len(sample_curves) < 10:
            sample_curves[f"ep_{eid:06d}"] = {
                "success": bool(is_succ),
                "pred_values": [round(float(x), 4) for x in p_arr.tolist()],
                "true_returns": [round(float(x), 4) for x in t_arr.tolist()],
            }

    mean_spearman = float(np.mean(succ_spearmans)) if succ_spearmans else float("nan")
    roc_auc = _compute_binary_roc_auc(np.asarray(term_labels), np.asarray(term_scores))
    val_gap = (
        float(np.mean(succ_means) - np.mean(fail_means))
        if (succ_means and fail_means)
        else float("nan")
    )

    gate_spearman_ok = (not np.isnan(mean_spearman)) and (mean_spearman >= gate_min_spearman)
    gate_auc_ok = (not np.isnan(roc_auc)) and (roc_auc >= gate_min_roc_auc)

    return {
        "val_mae": round(mae, 5),
        "val_episodes": len(by_ep),
        "mean_success_spearman": round(mean_spearman, 4) if not np.isnan(mean_spearman) else None,
        "terminal_roc_auc": round(roc_auc, 4) if not np.isnan(roc_auc) else None,
        "success_minus_fail_mean_value": round(val_gap, 4) if not np.isnan(val_gap) else None,
        "gate3_passed": bool(gate_spearman_ok and gate_auc_ok),
        "gate3_thresholds": {"min_spearman": gate_min_spearman, "min_roc_auc": gate_min_roc_auc},
        "sample_curves": sample_curves,
    }


def train_distributional_value_model(
    dataset_dir: Path | str,
    out_dir: Path | str,
    cfg: Optional[ValueTrainConfig] = None,
    device_str: Optional[str] = None,
) -> Tuple[DistributionalValueNet, Dict[str, Any]]:
    """Train 201-bin V_phi with episode-level split, checkpoint best model, and run Gate 3 checks."""
    cfg = cfg or ValueTrainConfig()
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device(device_str or ("cuda" if torch.cuda.is_available() else "cpu"))

    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)

    reader = RolloutDatasetReader(dataset_dir)
    train_ep_ids, val_ep_ids = split_episodes_train_val(
        reader.episodes,
        val_fraction=cfg.val_episode_fraction,
        seed=cfg.seed,
    )
    train_ds = ValueFeatureDataset(reader, train_ep_ids)
    val_ds = ValueFeatureDataset(reader, val_ep_ids, task_id_to_index=train_ds.task_id_to_index)

    model = DistributionalValueNet(
        vlm_feature_dim=train_ds.feature_dim,
        state_dim=train_ds.state_dim,
        num_tasks=train_ds.num_tasks,
        hidden_dim=cfg.hidden_dim,
        num_layers=cfg.num_layers,
        num_bins=cfg.num_bins,
        dropout=cfg.dropout,
    ).to(device)

    train_loader = DataLoader(train_ds, batch_size=cfg.batch_size, shuffle=True, drop_last=False)
    val_loader = DataLoader(val_ds, batch_size=cfg.batch_size, shuffle=False, drop_last=False)

    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, cfg.epochs))

    best_val_loss = float("inf")
    best_state: Optional[Dict[str, torch.Tensor]] = None
    history: List[Dict[str, float]] = []

    for epoch in range(1, cfg.epochs + 1):
        model.train()
        tr_losses, tr_maes = [], []
        for batch in train_loader:
            opt.zero_grad(set_to_none=True)
            loss, mae = model.compute_loss(
                batch["vlm_feature"].to(device),
                batch["state"].to(device),
                batch["task_index"].to(device),
                batch["target_return"].to(device),
                sigma_bins=cfg.hl_gauss_sigma_bins,
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tr_losses.append(float(loss.item()))
            tr_maes.append(float(mae.item()))
        sched.step()

        model.eval()
        va_losses, va_maes = [], []
        with torch.no_grad():
            for batch in val_loader:
                loss, mae = model.compute_loss(
                    batch["vlm_feature"].to(device),
                    batch["state"].to(device),
                    batch["task_index"].to(device),
                    batch["target_return"].to(device),
                    sigma_bins=cfg.hl_gauss_sigma_bins,
                )
                va_losses.append(float(loss.item()))
                va_maes.append(float(mae.item()))

        mean_val_loss = float(np.mean(va_losses))
        history.append(
            {
                "epoch": epoch,
                "train_loss": round(float(np.mean(tr_losses)), 5),
                "train_mae": round(float(np.mean(tr_maes)), 5),
                "val_loss": round(mean_val_loss, 5),
                "val_mae": round(float(np.mean(va_maes)), 5),
            }
        )
        if mean_val_loss < best_val_loss:
            best_val_loss = mean_val_loss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)
        model.to(device)

    sanity = evaluate_value_sanity_checks(
        model,
        val_ds,
        device=device,
        gate_min_spearman=cfg.gate_min_spearman,
        gate_min_roc_auc=cfg.gate_min_roc_auc,
    )

    ckpt_path = out / "value_net.pt"
    torch.save(
        {
            "config": cfg.to_dict(),
            "model_kwargs": {
                "vlm_feature_dim": train_ds.feature_dim,
                "state_dim": train_ds.state_dim,
                "num_tasks": train_ds.num_tasks,
                "hidden_dim": cfg.hidden_dim,
                "num_layers": cfg.num_layers,
                "num_bins": cfg.num_bins,
                "dropout": cfg.dropout,
            },
            "task_id_to_index": train_ds.task_id_to_index,
            "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        },
        ckpt_path,
    )

    report = {
        "checkpoint_path": str(ckpt_path),
        "train_episodes": len(train_ep_ids),
        "val_episodes": len(val_ep_ids),
        "best_val_loss": round(best_val_loss, 5),
        "sanity": sanity,
        "history": history,
    }
    (out / "value_sanity_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return model, report


@torch.no_grad()
def backfill_dataset_advantages(
    dataset_dir: Path | str,
    value_ckpt_path: Path | str,
    lookahead_n: int = 30,
    positive_quantile: float = 0.35,
    force_intervention_positive: bool = True,
    force_demo_positive: bool = True,
    min_threshold: Optional[float] = None,
    device_str: Optional[str] = None,
) -> Dict[str, Any]:
    """Run trained V_phi over all frames, compute boundary-exact N-step A_t, binarize per task, and persist."""
    device = torch.device(device_str or ("cuda" if torch.cuda.is_available() else "cpu"))
    ckpt = torch.load(Path(value_ckpt_path), map_location="cpu", weights_only=False)
    model = DistributionalValueNet(**ckpt["model_kwargs"]).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    task_map: Dict[int, int] = {int(k): int(v) for k, v in ckpt["task_id_to_index"].items()}

    reader = RolloutDatasetReader(dataset_dir)
    n_frames = len(reader.frames)
    all_v_pred = np.zeros((n_frames,), dtype=np.float32)
    all_adv = np.zeros((n_frames,), dtype=np.float32)
    all_tids = np.zeros((n_frames,), dtype=np.int64)
    all_interv = np.zeros((n_frames,), dtype=bool)

    by_ep_indices: Dict[int, List[int]] = defaultdict(list)
    for idx, row in enumerate(reader.frames):
        by_ep_indices[int(row["episode_id"])].append(idx)

    for eid, idxs in sorted(by_ep_indices.items()):
        idxs.sort(key=lambda i: int(reader.frames[i]["frame_idx"]))
        feats = reader.load_episode_vlm_features(eid)
        states = np.asarray([reader.frames[i]["state"] for i in idxs], dtype=np.float32)
        tidx = np.asarray([task_map.get(int(reader.frames[i]["task_id"]), 0) for i in idxs], dtype=np.int64)
        rewards = np.asarray([reader.frames[i]["reward_norm"] for i in idxs], dtype=np.float32)
        mc_rets = np.asarray([reader.frames[i]["mc_return_norm"] for i in idxs], dtype=np.float32)

        vf_t = torch.from_numpy(feats).to(device=device, dtype=torch.float32)
        st_t = torch.from_numpy(states).to(device=device, dtype=torch.float32)
        ti_t = torch.from_numpy(tidx).to(device=device, dtype=torch.long)
        v_pred = model.predict_value(vf_t, st_t, ti_t).cpu().numpy()

        adv = compute_nstep_advantages(
            rewards=rewards,
            values_pred=v_pred,
            mc_returns=mc_rets,
            lookahead_n=lookahead_n,
        )
        for local_k, global_i in enumerate(idxs):
            all_v_pred[global_i] = float(v_pred[local_k])
            all_adv[global_i] = float(adv[local_k])
            all_tids[global_i] = int(reader.frames[global_i]["task_id"])
            is_int = bool(reader.frames[global_i]["is_intervention"])
            is_demo = bool(force_demo_positive and str(reader.frames[global_i].get("source", "")) == "open_source_demo")
            all_interv[global_i] = is_int or is_demo

    adv_bins, per_task_stats = binarize_advantages_per_task(
        task_ids=all_tids,
        advantages=all_adv,
        is_intervention=all_interv,
        positive_quantile=positive_quantile,
        force_intervention_positive=force_intervention_positive,
        min_threshold=min_threshold,
    )
    reader.update_advantage_annotations(all_v_pred, all_adv, adv_bins)

    summary = {
        "num_frames": n_frames,
        "lookahead_n": lookahead_n,
        "positive_quantile": positive_quantile,
        "min_threshold": min_threshold,
        "force_demo_positive": force_demo_positive,
        "overall_positive_fraction": round(float(np.mean(adv_bins)), 4),
        "per_task": {str(tid): asdict(st) for tid, st in per_task_stats.items()},
    }
    (Path(dataset_dir) / "advantage_label_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
