"""Unit tests for 201-bin V_phi training/Gate 3 Sanity Checks, InterventionMonitor & Feature-DSRL."""

from pathlib import Path

import numpy as np
import torch

from edgevla_rl.algos.feature_dsrl import (
    ChunkReplayBuffer,
    DSRLConfig,
    FeatureDSRLAgent,
    expand_latent_noise_to_chunk,
)
from edgevla_rl.data.schema import RolloutDatasetReader, RolloutDatasetWriter
from edgevla_rl.envs.parallel_sampler import CollectedEpisode, CollectedTransition, InterventionConfig, InterventionMonitor
from edgevla_rl.models.value_net import (
    ValueTrainConfig,
    backfill_dataset_advantages,
    train_distributional_value_model,
)


def _build_synthetic_rollout_dataset(ds_dir: Path, n_eps: int = 20, feat_dim: int = 32) -> None:
    """Create synthetic episodes whose VLM features linearly encode true progress & success."""
    rng = np.random.default_rng(123)
    writer = RolloutDatasetWriter(ds_dir, jpeg_quality=85, fail_penalty_ratio=1.0)
    for ep_i in range(n_eps):
        success = (ep_i % 2) == 0
        T = 20 if success else 25
        transitions = []
        for t in range(T):
            prog = float(t) / float(max(1, T - 1))
            feat = rng.normal(0.0, 0.05, size=(feat_dim,)).astype(np.float32)
            feat[0] = prog if success else -0.5 * prog
            feat[1] = 1.0 if success else -1.0
            state = np.array([prog, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0, 1.0], dtype=np.float32)
            act = np.zeros(7, dtype=np.float32)
            img = np.full((16, 16, 3), int(prog * 200), dtype=np.uint8)
            transitions.append(
                CollectedTransition(
                    agentview_rgb=img,
                    wrist_rgb=img,
                    state=state,
                    action=act,
                    is_intervention=(ep_i == 1 and t >= 15),
                    vlm_feature=feat.astype(np.float16),
                )
            )
        ep = CollectedEpisode(
            suite_name="libero_10",
            task_id=ep_i % 2,
            task_name=f"task_{ep_i % 2}",
            task_description=f"synthetic task {ep_i % 2}",
            episode_idx=ep_i,
            seed=ep_i,
            success=success,
            terminated_reason="success" if success else "timeout",
            max_steps=30,
            transitions=transitions,
        )
        writer.add_episode(ep)
    writer.flush()


def test_value_net_gate3_and_advantage_backfill(tmp_path: Path):
    ds_dir = tmp_path / "ds"
    val_dir = tmp_path / "val_out"
    _build_synthetic_rollout_dataset(ds_dir, n_eps=20, feat_dim=32)

    cfg = ValueTrainConfig(
        num_bins=201,
        hidden_dim=64,
        num_layers=2,
        epochs=15,
        batch_size=32,
        lr=3e-3,
        gate_min_spearman=0.75,
        gate_min_roc_auc=0.85,
        seed=42,
    )
    _, report = train_distributional_value_model(ds_dir, val_dir, cfg=cfg, device_str="cpu")
    sanity = report["sanity"]
    assert sanity["gate3_passed"] is True
    assert sanity["mean_success_spearman"] >= 0.85
    assert sanity["terminal_roc_auc"] >= 0.90

    adv_summary = backfill_dataset_advantages(
        dataset_dir=ds_dir,
        value_ckpt_path=report["checkpoint_path"],
        lookahead_n=5,
        positive_quantile=0.35,
        force_intervention_positive=True,
        device_str="cpu",
    )
    assert 0.2 <= adv_summary["overall_positive_fraction"] <= 0.6
    reader = RolloutDatasetReader(ds_dir)
    assert all(not np.isnan(r["value_pred"]) for r in reader.frames)
    assert all(not np.isnan(r["advantage"]) for r in reader.frames)
    # Intervened frames must be forced positive
    assert all(r["advantage_bin"] == 1 for r in reader.frames if r["is_intervention"])


def test_feature_dsrl_noise_bounds_update_and_checkpoint(tmp_path: Path):
    cfg = DSRLConfig(
        vlm_feature_dim=64,
        state_dim=8,
        vlm_proj_dim=32,
        hidden_dim=64,
        steer_horizon=5,
        active_action_dim=7,
        chunk_size=50,
        max_action_dim=32,
        noise_clip=1.5,
        batch_size=16,
    )
    device = torch.device("cpu")
    agent = FeatureDSRLAgent(cfg, device=device)
    rng = np.random.default_rng(7)

    # Select noise stays strictly within [-noise_clip, noise_clip] and embeds cleanly into (1, 50, 32)
    z_low, full_noise = agent.select_noise(rng.normal(size=64), rng.normal(size=8), deterministic=False)
    assert z_low.shape == (35,)
    assert np.all(np.abs(z_low) <= cfg.noise_clip + 1e-5)
    assert full_noise.shape == (1, 50, 32)
    # Tail beyond steer_horizon and padding dims beyond active_action_dim are zero
    assert torch.allclose(full_noise[:, 5:, :], torch.zeros_like(full_noise[:, 5:, :]))
    assert torch.allclose(full_noise[:, :, 7:], torch.zeros_like(full_noise[:, :, 7:]))

    # Populate buffer and run multiple SAC updates (RLPD backup_entropy=False keeps Q bounded and alpha capped)
    buf = ChunkReplayBuffer(capacity=100, vlm_dim=64, state_dim=8, latent_dim=35)
    for _ in range(32):
        done = bool(rng.random() < 0.15)
        rew = 10.0 if done else -0.1
        buf.add(
            rng.normal(size=64),
            rng.normal(size=8),
            rng.uniform(-1.0, 1.0, size=35),
            rew,
            rng.normal(size=64),
            rng.normal(size=8),
            done,
        )
    for _ in range(10):
        batch = buf.sample(16, device=device, rng=rng)
        metrics = agent.update(batch)
    assert all(np.isfinite(v) for v in metrics.values())
    assert metrics["alpha"] <= cfg.max_alpha + 1e-6
    assert abs(metrics["q_mean"]) < 30.0

    # Checkpoint round-trip
    ckpt = agent.save(tmp_path / "dsrl.pt")
    loaded = FeatureDSRLAgent.load(ckpt, device=device)
    vf_test = rng.normal(size=64).astype(np.float32)
    st_test = rng.normal(size=8).astype(np.float32)
    z1, _ = agent.select_noise(vf_test, st_test, deterministic=True)
    z2, _ = loaded.select_noise(vf_test, st_test, deterministic=True)
    assert np.allclose(z1, z2, atol=1e-6)

    # Test-time Critic-Guided Best-of-N latent selection
    z_bon, fn_bon = loaded.select_noise_bon(vf_test, st_test, num_candidates=16, candidate_std=0.4)
    assert z_bon.shape == (35,)
    assert np.all(np.abs(z_bon) <= cfg.noise_clip + 1e-5)
    assert fn_bon.shape == (1, 50, 32)


def test_intervention_monitor_triggers():
    mon = InterventionMonitor(
        InterventionConfig(
            enabled=True,
            stall_window=5,
            stall_eef_delta_thresh=0.01,
            value_drop_thresh=0.2,
            takeover_steps=3,
            cooldown_steps=2,
        )
    )
    still = np.zeros(8, dtype=np.float32)
    flags = [mon.update_and_check(still, value_pred=-0.3) for _ in range(9)]
    # First 4 steps (< stall_window) False, step 5 triggers 3 takeover steps, followed by cooldown
    assert flags[:4] == [False, False, False, False]
    assert flags[4:7] == [True, True, True]
    assert flags[7:9] == [False, False]
