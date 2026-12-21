"""VLM-Feature DSRL: Frozen Flow-Matching VLA + Single-Pass Pooled VLM Features + Low-Dim SAC.

Bridges DSRL (arXiv:2506.15799) and PI's RL Token (arXiv:2604.23073) for single-GPU RTX 4090D:
  1. Zero redundant VLM passes: reuses the 2048-d pooled PaliGemma prefix embedding already computed
     during Pi0.5 KV-cache prefill (`encode_vlm_prefix_and_cache`).
  2. Eliminates the 1,600-dim (50x32) curse of dimensionality: SAC steers only the active low-dim
     subspace `(steer_horizon x active_action_dim)` (e.g., 5x7=35 dims), clipped to `[-noise_clip, noise_clip]`
     with Gaussian prior regularization `prior_l2_weight * ||z||^2`.
  3. Chunk-level MDP transitions + RLPD 50/50 offline-online sampling + Twin LayerNorm Q-Critics
     stabilize sample-efficient learning in ~150-300 episodes on ~8.5 GB VRAM.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from edgevla_rl.envs.libero_env import EnvConditionConfig, LiberoRLEnv
from edgevla_rl.models.pi05_adapter import Pi05RLAdapter


@dataclass
class DSRLConfig:
    active_action_dim: int = 7
    steer_horizon: int = 5
    chunk_size: int = 50
    max_action_dim: int = 32
    execution_horizon: int = 10
    noise_clip: float = 1.0
    prior_l2_weight: float = 0.05
    vlm_feature_dim: int = 2048
    state_dim: int = 8
    vlm_proj_dim: int = 256
    hidden_dim: int = 256
    use_layernorm_critic: bool = True
    rlpd_offline_ratio: float = 0.5
    utd_ratio: int = 2
    batch_size: int = 128
    actor_lr: float = 3.0e-4
    critic_lr: float = 3.0e-4
    alpha_lr: float = 1.0e-4
    backup_entropy: bool = False
    init_alpha: float = 0.005
    min_alpha: float = 1.0e-4
    max_alpha: float = 0.02
    init_log_std_bias: float = -1.2
    gamma: float = 0.96
    tau: float = 0.005
    step_penalty: float = -0.1
    fail_penalty: float = -2.0
    success_reward: float = 10.0
    total_online_episodes: int = 210
    warmup_episodes: int = 15
    buffer_capacity: int = 50_000
    seed: int = 42

    @property
    def latent_dim(self) -> int:
        return int(self.steer_horizon * self.active_action_dim)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def expand_latent_noise_to_chunk(
    z_low: torch.Tensor,
    chunk_size: int = 50,
    max_action_dim: int = 32,
    steer_horizon: int = 5,
    active_action_dim: int = 7,
    fill_tail_with_zero: bool = True,
) -> torch.Tensor:
    """Embed low-dim steered noise `(B, steer_horizon * active_action_dim)` into `(B, chunk_size, max_action_dim)`."""
    if z_low.ndim == 1:
        z_low = z_low.unsqueeze(0)
    bsize = z_low.shape[0]
    expected = steer_horizon * active_action_dim
    if z_low.shape[-1] != expected:
        raise ValueError(f"Expected z_low last dim {expected}, got {z_low.shape[-1]}")

    if fill_tail_with_zero:
        full = torch.zeros((bsize, chunk_size, max_action_dim), device=z_low.device, dtype=torch.float32)
    else:
        full = torch.randn((bsize, chunk_size, max_action_dim), device=z_low.device, dtype=torch.float32)

    steered = z_low.float().view(bsize, steer_horizon, active_action_dim)
    full[:, :steer_horizon, :active_action_dim] = steered
    return full


class _ObsEncoder(nn.Module):
    """Projects frozen VLM pooled features + proprio state into a compact normalized latent state."""

    def __init__(self, vlm_dim: int, state_dim: int, proj_dim: int) -> None:
        super().__init__()
        self.vlm_norm = nn.LayerNorm(vlm_dim)
        self.vlm_proj = nn.Linear(vlm_dim, proj_dim)
        self.state_norm = nn.LayerNorm(state_dim)
        self.out_dim = proj_dim + state_dim

    def forward(self, vlm_feat: torch.Tensor, state: torch.Tensor) -> torch.Tensor:
        vf = F.silu(self.vlm_proj(self.vlm_norm(vlm_feat.float())))
        st = self.state_norm(state.float())
        return torch.cat([vf, st], dim=-1)


class SquashedGaussianSteeringActor(nn.Module):
    """Outputs bounded initial noise `z_low in [-noise_clip, noise_clip]` with exact tanh log-prob."""

    LOG_STD_MIN = -5.0
    LOG_STD_MAX = 1.0

    def __init__(
        self,
        vlm_dim: int,
        state_dim: int,
        proj_dim: int,
        hidden_dim: int,
        latent_dim: int,
        noise_clip: float = 1.0,
        init_log_std_bias: float = -1.2,
    ) -> None:
        super().__init__()
        self.encoder = _ObsEncoder(vlm_dim, state_dim, proj_dim)
        self.noise_clip = float(noise_clip)
        self.net = nn.Sequential(
            nn.Linear(self.encoder.out_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
        )
        self.mean_head = nn.Linear(hidden_dim, latent_dim)
        self.log_std_head = nn.Linear(hidden_dim, latent_dim)
        # Start near zero steering with gentle initial std around the strong x_1=0 prior
        nn.init.zeros_(self.mean_head.weight)
        nn.init.zeros_(self.mean_head.bias)
        nn.init.zeros_(self.log_std_head.weight)
        nn.init.constant_(self.log_std_head.bias, float(init_log_std_bias))

    def forward(
        self,
        vlm_feat: torch.Tensor,
        state: torch.Tensor,
        deterministic: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        h = self.net(self.encoder(vlm_feat, state))
        mean = self.mean_head(h)
        log_std = self.log_std_head(h).clamp(self.LOG_STD_MIN, self.LOG_STD_MAX)
        std = torch.exp(log_std)

        if deterministic:
            raw = mean
            squashed = torch.tanh(raw)
            action = squashed * self.noise_clip
            log_prob = torch.zeros((action.shape[0], 1), device=action.device, dtype=torch.float32)
            return action, log_prob

        dist = torch.distributions.Normal(mean, std)
        raw = dist.rsample()
        squashed = torch.tanh(raw)
        action = squashed * self.noise_clip
        # Tanh + scaling Jacobian correction
        log_prob = dist.log_prob(raw) - torch.log((1.0 - squashed.pow(2)).clamp(min=1e-6)) - math.log(self.noise_clip)
        return action, log_prob.sum(dim=-1, keepdim=True)


class _QNetwork(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int, use_layernorm: bool = True) -> None:
        super().__init__()
        layers: List[nn.Module] = [nn.Linear(in_dim, hidden_dim)]
        if use_layernorm:
            layers.append(nn.LayerNorm(hidden_dim))
        layers.append(nn.SiLU())
        layers.append(nn.Linear(hidden_dim, hidden_dim))
        if use_layernorm:
            layers.append(nn.LayerNorm(hidden_dim))
        layers.append(nn.SiLU())
        layers.append(nn.Linear(hidden_dim, 1))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class TwinLayerNormCritic(nn.Module):
    """Twin Q-networks with LayerNorm (RLPD stabilization for offline+online mixing)."""

    def __init__(
        self,
        vlm_dim: int,
        state_dim: int,
        proj_dim: int,
        hidden_dim: int,
        latent_dim: int,
        use_layernorm: bool = True,
    ) -> None:
        super().__init__()
        self.encoder = _ObsEncoder(vlm_dim, state_dim, proj_dim)
        in_dim = self.encoder.out_dim + latent_dim
        self.q1 = _QNetwork(in_dim, hidden_dim, use_layernorm=use_layernorm)
        self.q2 = _QNetwork(in_dim, hidden_dim, use_layernorm=use_layernorm)

    def forward(
        self,
        vlm_feat: torch.Tensor,
        state: torch.Tensor,
        z_low: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        enc = self.encoder(vlm_feat, state)
        x = torch.cat([enc, z_low.float()], dim=-1)
        return self.q1(x), self.q2(x)


class ChunkReplayBuffer:
    """Chunk-granularity replay buffer storing pooled VLM features + low-dim latent noise."""

    def __init__(self, capacity: int, vlm_dim: int, state_dim: int, latent_dim: int) -> None:
        self.capacity = int(capacity)
        self.vlm_feat = np.zeros((capacity, vlm_dim), dtype=np.float16)
        self.next_vlm_feat = np.zeros((capacity, vlm_dim), dtype=np.float16)
        self.state = np.zeros((capacity, state_dim), dtype=np.float32)
        self.next_state = np.zeros((capacity, state_dim), dtype=np.float32)
        self.z_low = np.zeros((capacity, latent_dim), dtype=np.float32)
        self.reward = np.zeros((capacity, 1), dtype=np.float32)
        self.done = np.zeros((capacity, 1), dtype=np.float32)
        self._ptr = 0
        self._size = 0

    def __len__(self) -> int:
        return self._size

    def add(
        self,
        vlm_feat: np.ndarray,
        state: np.ndarray,
        z_low: np.ndarray,
        reward: float,
        next_vlm_feat: np.ndarray,
        next_state: np.ndarray,
        done: bool,
    ) -> None:
        i = self._ptr
        self.vlm_feat[i] = np.asarray(vlm_feat, dtype=np.float16)
        self.state[i] = np.asarray(state, dtype=np.float32)
        self.z_low[i] = np.asarray(z_low, dtype=np.float32)
        self.reward[i, 0] = float(reward)
        self.next_vlm_feat[i] = np.asarray(next_vlm_feat, dtype=np.float16)
        self.next_state[i] = np.asarray(next_state, dtype=np.float32)
        self.done[i, 0] = 1.0 if done else 0.0
        self._ptr = (self._ptr + 1) % self.capacity
        self._size = min(self.capacity, self._size + 1)

    def sample(self, batch_size: int, device: torch.device, rng: np.random.Generator) -> Dict[str, torch.Tensor]:
        idxs = rng.integers(0, self._size, size=batch_size)
        return {
            "vlm_feat": torch.from_numpy(self.vlm_feat[idxs].astype(np.float32)).to(device),
            "state": torch.from_numpy(self.state[idxs]).to(device),
            "z_low": torch.from_numpy(self.z_low[idxs]).to(device),
            "reward": torch.from_numpy(self.reward[idxs]).to(device),
            "next_vlm_feat": torch.from_numpy(self.next_vlm_feat[idxs].astype(np.float32)).to(device),
            "next_state": torch.from_numpy(self.next_state[idxs]).to(device),
            "done": torch.from_numpy(self.done[idxs]).to(device),
        }


class FeatureDSRLAgent:
    """Self-contained SAC agent steering frozen Flow-Matching VLAs via low-dim initial noise."""

    def __init__(self, cfg: DSRLConfig, device: torch.device) -> None:
        self.cfg = cfg
        self.device = device
        self.actor = SquashedGaussianSteeringActor(
            vlm_dim=cfg.vlm_feature_dim,
            state_dim=cfg.state_dim,
            proj_dim=cfg.vlm_proj_dim,
            hidden_dim=cfg.hidden_dim,
            latent_dim=cfg.latent_dim,
            noise_clip=cfg.noise_clip,
            init_log_std_bias=cfg.init_log_std_bias,
        ).to(device)
        self.critic = TwinLayerNormCritic(
            vlm_dim=cfg.vlm_feature_dim,
            state_dim=cfg.state_dim,
            proj_dim=cfg.vlm_proj_dim,
            hidden_dim=cfg.hidden_dim,
            latent_dim=cfg.latent_dim,
            use_layernorm=cfg.use_layernorm_critic,
        ).to(device)
        self.target_critic = TwinLayerNormCritic(
            vlm_dim=cfg.vlm_feature_dim,
            state_dim=cfg.state_dim,
            proj_dim=cfg.vlm_proj_dim,
            hidden_dim=cfg.hidden_dim,
            latent_dim=cfg.latent_dim,
            use_layernorm=cfg.use_layernorm_critic,
        ).to(device)
        self.target_critic.load_state_dict(self.critic.state_dict())

        self.target_entropy = -float(cfg.latent_dim) * 0.5
        init_log_alpha = math.log(max(1e-6, float(cfg.init_alpha)))
        self.log_alpha = torch.full((1,), init_log_alpha, device=device, dtype=torch.float32, requires_grad=True)

        self.actor_opt = torch.optim.Adam(self.actor.parameters(), lr=cfg.actor_lr)
        self.critic_opt = torch.optim.Adam(self.critic.parameters(), lr=cfg.critic_lr)
        self.alpha_opt = torch.optim.Adam([self.log_alpha], lr=cfg.alpha_lr)

    @property
    def alpha(self) -> torch.Tensor:
        return self.log_alpha.exp()

    @torch.no_grad()
    def select_noise(
        self,
        vlm_feat: np.ndarray,
        state: np.ndarray,
        deterministic: bool = False,
    ) -> Tuple[np.ndarray, torch.Tensor]:
        vf = torch.from_numpy(np.asarray(vlm_feat, dtype=np.float32)).to(self.device)
        st = torch.from_numpy(np.asarray(state, dtype=np.float32)).to(self.device)
        if vf.ndim == 1:
            vf = vf.unsqueeze(0)
        if st.ndim == 1:
            st = st.unsqueeze(0)
        z_low, _ = self.actor(vf, st, deterministic=deterministic)
        full_noise = expand_latent_noise_to_chunk(
            z_low,
            chunk_size=self.cfg.chunk_size,
            max_action_dim=self.cfg.max_action_dim,
            steer_horizon=self.cfg.steer_horizon,
            active_action_dim=self.cfg.active_action_dim,
        )
        return z_low.squeeze(0).cpu().numpy().astype(np.float32), full_noise

    @torch.no_grad()
    def select_noise_bon(
        self,
        vlm_feat: np.ndarray,
        state: np.ndarray,
        num_candidates: int = 64,
        candidate_std: float = 0.45,
        include_zero: bool = True,
        include_actor: bool = True,
        prior_l2_penalty: Optional[float] = None,
    ) -> Tuple[np.ndarray, torch.Tensor]:
        """Test-time critic-guided Best-of-N latent noise selection (~0.2 ms batched MLP, 1 denoise pass)."""
        n = max(2, int(num_candidates))
        vf = torch.from_numpy(np.asarray(vlm_feat, dtype=np.float32)).to(self.device)
        st = torch.from_numpy(np.asarray(state, dtype=np.float32)).to(self.device)
        if vf.ndim == 1:
            vf = vf.unsqueeze(0)
        if st.ndim == 1:
            st = st.unsqueeze(0)

        cands: List[torch.Tensor] = []
        if include_zero:
            cands.append(torch.zeros((1, self.cfg.latent_dim), device=self.device, dtype=torch.float32))
        if include_actor:
            z_act, _ = self.actor(vf, st, deterministic=True)
            cands.append(z_act)
        rem = max(0, n - len(cands))
        if rem > 0:
            if include_actor and len(cands) > 0:
                center = cands[-1]
                n_around = rem // 2
                n_prior = rem - n_around
                if n_around > 0:
                    cands.append(
                        (center + torch.randn((n_around, self.cfg.latent_dim), device=self.device) * candidate_std).clamp(
                            -self.cfg.noise_clip, self.cfg.noise_clip
                        )
                    )
                if n_prior > 0:
                    cands.append(
                        (torch.randn((n_prior, self.cfg.latent_dim), device=self.device) * candidate_std).clamp(
                            -self.cfg.noise_clip, self.cfg.noise_clip
                        )
                    )
            else:
                cands.append(
                    (torch.randn((rem, self.cfg.latent_dim), device=self.device) * candidate_std).clamp(
                        -self.cfg.noise_clip, self.cfg.noise_clip
                    )
                )

        z_all = torch.cat(cands, dim=0)
        vf_rep = vf.expand(z_all.shape[0], -1)
        st_rep = st.expand(z_all.shape[0], -1)
        q1, q2 = self.critic(vf_rep, st_rep, z_all)
        scores = torch.min(q1, q2).squeeze(-1)
        l2_w = self.cfg.prior_l2_weight if prior_l2_penalty is None else float(prior_l2_penalty)
        if l2_w > 0.0:
            scores = scores - l2_w * z_all.pow(2).mean(dim=-1)
        best_idx = int(torch.argmax(scores).item())
        best_z = z_all[best_idx : best_idx + 1]
        full_noise = expand_latent_noise_to_chunk(
            best_z,
            chunk_size=self.cfg.chunk_size,
            max_action_dim=self.cfg.max_action_dim,
            steer_horizon=self.cfg.steer_horizon,
            active_action_dim=self.cfg.active_action_dim,
        )
        return best_z.squeeze(0).cpu().numpy().astype(np.float32), full_noise

    def update(self, batch: Dict[str, torch.Tensor]) -> Dict[str, float]:
        vf = batch["vlm_feat"]
        st = batch["state"]
        z = batch["z_low"]
        r = batch["reward"]
        nvf = batch["next_vlm_feat"]
        nst = batch["next_state"]
        d = batch["done"]

        # 1. Critic update (RLPD/DSRL: backup_entropy=False keeps Q strictly aligned with task return)
        with torch.no_grad():
            next_z, next_logp = self.actor(nvf, nst, deterministic=False)
            tq1, tq2 = self.target_critic(nvf, nst, next_z)
            min_tq = torch.min(tq1, tq2)
            if self.cfg.backup_entropy:
                min_tq = min_tq - self.alpha.detach() * next_logp
            target_q = r + (1.0 - d) * self.cfg.gamma * min_tq

        q1, q2 = self.critic(vf, st, z)
        critic_loss = F.mse_loss(q1, target_q) + F.mse_loss(q2, target_q)
        self.critic_opt.zero_grad(set_to_none=True)
        critic_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.critic.parameters(), 10.0)
        self.critic_opt.step()

        # 2. Actor update with Gaussian prior L2 penalty to stay inside flow support
        pi_z, logp = self.actor(vf, st, deterministic=False)
        q1_pi, q2_pi = self.critic(vf, st, pi_z)
        min_q_pi = torch.min(q1_pi, q2_pi)
        prior_penalty = self.cfg.prior_l2_weight * pi_z.pow(2).mean()
        actor_loss = (self.alpha.detach() * logp - min_q_pi).mean() + prior_penalty
        self.actor_opt.zero_grad(set_to_none=True)
        actor_loss.backward()
        torch.nn.utils.clip_grad_norm_(self.actor.parameters(), 10.0)
        self.actor_opt.step()

        # 3. Entropy temperature alpha update (clamped to [min_alpha, max_alpha] so entropy cannot drown task reward)
        alpha_loss = -(self.log_alpha * (logp.detach() + self.target_entropy)).mean()
        self.alpha_opt.zero_grad(set_to_none=True)
        alpha_loss.backward()
        self.alpha_opt.step()
        with torch.no_grad():
            self.log_alpha.clamp_(
                math.log(max(1e-8, float(self.cfg.min_alpha))),
                math.log(max(1e-8, float(self.cfg.max_alpha))),
            )

        # 4. Soft target critic update
        with torch.no_grad():
            for p, tp in zip(self.critic.parameters(), self.target_critic.parameters(), strict=True):
                tp.data.mul_(1.0 - self.cfg.tau).add_(self.cfg.tau * p.data)

        return {
            "critic_loss": float(critic_loss.item()),
            "actor_loss": float(actor_loss.item()),
            "alpha": float(self.alpha.item()),
            "q_mean": float(min_q_pi.mean().item()),
            "z_norm": float(pi_z.norm(dim=-1).mean().item()),
        }

    def save(self, path: Path | str, extra_meta: Optional[Dict[str, Any]] = None) -> Path:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "config": self.cfg.to_dict(),
                "actor": self.actor.state_dict(),
                "critic": self.critic.state_dict(),
                "target_critic": self.target_critic.state_dict(),
                "log_alpha": self.log_alpha.detach().cpu(),
                "extra_meta": extra_meta or {},
            },
            out,
        )
        return out

    @classmethod
    def load(cls, path: Path | str, device: torch.device) -> "FeatureDSRLAgent":
        ckpt = torch.load(Path(path), map_location="cpu", weights_only=False)
        agent = cls(DSRLConfig(**ckpt["config"]), device=device)
        agent.actor.load_state_dict(ckpt["actor"])
        agent.critic.load_state_dict(ckpt["critic"])
        agent.target_critic.load_state_dict(ckpt["target_critic"])
        agent.log_alpha.data.copy_(ckpt["log_alpha"].to(device))
        return agent


def _sample_rlpd_batch(
    online_buf: ChunkReplayBuffer,
    offline_buf: Optional[ChunkReplayBuffer],
    batch_size: int,
    offline_ratio: float,
    device: torch.device,
    rng: np.random.Generator,
) -> Dict[str, torch.Tensor]:
    if offline_buf is None or len(offline_buf) == 0 or offline_ratio <= 0.0:
        return online_buf.sample(batch_size, device, rng)
    n_off = int(round(batch_size * offline_ratio))
    n_on = batch_size - n_off
    b_off = offline_buf.sample(n_off, device, rng)
    b_on = online_buf.sample(n_on, device, rng)
    return {k: torch.cat([b_off[k], b_on[k]], dim=0) for k in b_on.keys()}


def train_feature_dsrl(
    adapter: Pi05RLAdapter,
    env_configs: List[EnvConditionConfig],
    out_dir: Path | str,
    cfg: Optional[DSRLConfig] = None,
    denoising_steps: Optional[int] = 3,
    advantage_mode: str = "uncond",
) -> Dict[str, Any]:
    """Run online VLM-Feature DSRL training against frozen Pi0.5 on single RTX 4090D."""
    cfg = cfg or DSRLConfig(
        vlm_feature_dim=adapter.vlm_feature_dim,
        chunk_size=adapter.chunk_size,
        max_action_dim=adapter.max_action_dim,
    )
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)

    agent = FeatureDSRLAgent(cfg, device=adapter.device)
    online_buf = ChunkReplayBuffer(cfg.buffer_capacity, cfg.vlm_feature_dim, cfg.state_dim, cfg.latent_dim)
    # Seed offline warm buffer from successful warmup episodes (RLPD style)
    offline_buf = ChunkReplayBuffer(cfg.buffer_capacity // 2, cfg.vlm_feature_dim, cfg.state_dim, cfg.latent_dim)

    envs = [LiberoRLEnv(ec) for ec in env_configs]
    log_path = out / "dsrl_train_log.jsonl"
    log_path.write_text("", encoding="utf-8")
    recent_success: List[int] = []
    best_rolling_sr = -1.0
    best_ckpt_path: Optional[Path] = None
    t_start = time.perf_counter()

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    try:
        for ep in range(1, cfg.total_online_episodes + 1):
            env = envs[(ep - 1) % len(envs)]
            obs = env.reset(episode_idx=ep - 1, seed=cfg.seed + ep * 17)
            done = False
            ep_transitions: List[Tuple[np.ndarray, np.ndarray, np.ndarray, float, np.ndarray, np.ndarray, bool]] = []
            ep_success = False
            last_metrics: Dict[str, float] = {}

            # Precompute initial VLM prefix feature + KV cache ONCE
            raw_b = adapter.build_raw_batch([obs], [advantage_mode])
            proc_b = adapter.preprocess(raw_b) if adapter.preprocess is not None else raw_b
            cur_feat_t, cur_pad, cur_kv = adapter.encode_vlm_prefix_and_cache(proc_b)
            cur_feat = cur_feat_t[0].cpu().numpy().astype(np.float32)

            while not done:
                if ep <= cfg.warmup_episodes:
                    if ep <= len(envs):
                        # Seed offline buffer with pure x_1=0 baseline trajectories (one per task)
                        z_low = np.zeros((cfg.latent_dim,), dtype=np.float32)
                    else:
                        z_low = np.clip(
                            rng.normal(0.0, 0.30, size=(cfg.latent_dim,)),
                            -cfg.noise_clip,
                            cfg.noise_clip,
                        ).astype(np.float32)
                    full_noise = expand_latent_noise_to_chunk(
                        torch.from_numpy(z_low).to(adapter.device),
                        chunk_size=cfg.chunk_size,
                        max_action_dim=cfg.max_action_dim,
                        steer_horizon=cfg.steer_horizon,
                        active_action_dim=cfg.active_action_dim,
                    )
                else:
                    z_low, full_noise = agent.select_noise(cur_feat, obs.state, deterministic=False)

                actions_t = adapter.denoise_from_cache(
                    prefix_pad_masks=cur_pad,
                    past_key_values=cur_kv,
                    noise=full_noise,
                    num_steps=denoising_steps,
                )
                chunk = adapter._postprocess_actions(actions_t)[0]

                chunk_reward = cfg.step_penalty
                next_obs = obs
                for act in chunk[: cfg.execution_horizon]:
                    next_obs, _, done, info = env.step(act, invert_gripper=adapter.invert_gripper)
                    if done:
                        ep_success = bool(info.get("success", False))
                        if ep_success:
                            chunk_reward = cfg.success_reward
                        else:
                            chunk_reward = cfg.step_penalty + cfg.fail_penalty
                        break

                # Single-pass prefill for next_obs (reused immediately on the next chunk iteration!)
                raw_next = adapter.build_raw_batch([next_obs], [advantage_mode])
                proc_next = adapter.preprocess(raw_next) if adapter.preprocess is not None else raw_next
                next_feat_t, next_pad, next_kv = adapter.encode_vlm_prefix_and_cache(proc_next)
                next_feat = next_feat_t[0].cpu().numpy().astype(np.float32)

                tr = (cur_feat, obs.state.copy(), z_low, chunk_reward, next_feat, next_obs.state.copy(), done)
                online_buf.add(*tr)
                ep_transitions.append(tr)

                if len(online_buf) >= cfg.batch_size and ep > cfg.warmup_episodes:
                    for _ in range(cfg.utd_ratio):
                        batch = _sample_rlpd_batch(
                            online_buf,
                            offline_buf,
                            batch_size=cfg.batch_size,
                            offline_ratio=cfg.rlpd_offline_ratio,
                            device=adapter.device,
                            rng=rng,
                        )
                        last_metrics = agent.update(batch)

                obs = next_obs
                cur_feat, cur_pad, cur_kv = next_feat, next_pad, next_kv

            if ep_success:
                for tr in ep_transitions:
                    offline_buf.add(*tr)

            recent_success.append(1 if ep_success else 0)
            win_sr = float(np.mean(recent_success[-20:]))
            entry = {
                "episode": ep,
                "task_id": env.config.task_id,
                "success": ep_success,
                "rolling20_sr": round(win_sr, 4),
                "online_buffer": len(online_buf),
                "offline_buffer": len(offline_buf),
                "elapsed_s": round(time.perf_counter() - t_start, 2),
                **last_metrics,
            }
            with log_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(entry) + "\n")

            if ep == 1 or ep % 25 == 0 or ep == cfg.total_online_episodes:
                q_val = last_metrics.get("q_mean", float("nan"))
                z_val = last_metrics.get("z_norm", float("nan"))
                a_val = last_metrics.get("alpha", float("nan"))
                print(
                    f"[DSRL {ep:3d}/{cfg.total_online_episodes}] task={env.config.task_id} "
                    f"succ={int(ep_success)} roll20_sr={win_sr*100:.1f}% "
                    f"buf={len(online_buf)}/{len(offline_buf)} "
                    f"q={q_val:.3f} alpha={a_val:.4f} |z|={z_val:.2f} elapsed={entry['elapsed_s']:.1f}s",
                    flush=True,
                )

            if ep >= 40 and win_sr >= best_rolling_sr:
                best_rolling_sr = win_sr
                best_ckpt_path = agent.save(out / "dsrl_best.pt", extra_meta={"episode": ep, "rolling20_sr": win_sr})

            if ep % 50 == 0:
                agent.save(out / f"dsrl_ep_{ep:04d}.pt", extra_meta={"episode": ep, "rolling20_sr": win_sr})
    finally:
        for env in envs:
            env.close()

    final_ckpt = agent.save(out / "dsrl_final.pt", extra_meta={"episodes": cfg.total_online_episodes})
    peak_mb = round(torch.cuda.max_memory_allocated() / (1024 ** 2), 2) if torch.cuda.is_available() else 0.0
    summary = {
        "total_episodes": cfg.total_online_episodes,
        "overall_success_rate": round(float(np.mean(recent_success)), 4),
        "last20_success_rate": round(float(np.mean(recent_success[-20:])), 4),
        "best_rolling20_sr": round(float(best_rolling_sr), 4) if best_rolling_sr >= 0 else None,
        "best_checkpoint_path": str(best_ckpt_path) if best_ckpt_path is not None else None,
        "peak_vram_mb": peak_mb,
        "elapsed_s": round(time.perf_counter() - t_start, 2),
        "checkpoint_path": str(final_ckpt),
        "config": cfg.to_dict(),
    }
    (out / "dsrl_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
