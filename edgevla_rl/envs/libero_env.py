"""LIBERO MuJoCo environment wrapper bridging EdgeVLA-Bench with RL/OOD extensions.

Adds:
  - Cross-platform MuJoCo rendering setup (Linux EGL / Windows GLFW + Unicode VFS patch)
  - Visual perturbation pipeline (reuses EdgeVLA-Bench when installed, self-contained fallback otherwise)
  - Geometric initial-state OOD perturbation (`init_state_noise_std`) for non-saturated Pi0.5 stress tests
  - Unified observation & action conversion contract matching LeRobot `PI05Policy` / `SmolVLAPolicy`
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import io
import math
import os
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image, ImageEnhance, ImageFilter


SUITE_MAX_STEPS: Dict[str, int] = {
    "libero_spatial": 280,
    "libero_object": 280,
    "libero_goal": 300,
    "libero_10": 520,
    "libero_90": 400,
}


@dataclass(frozen=True)
class EnvConditionConfig:
    """Complete specification of a simulation environment condition (Track A & Track B)."""

    suite_name: str = "libero_10"
    task_id: int = 0
    camera_height: int = 256
    camera_width: int = 256
    settle_steps: int = 10
    perturbation: str = "none"          # "none" | "light" | "medium" | "heavy"
    init_state_noise_std: float = 0.0   # Gaussian noise on non-robot MuJoCo qpos for geometric OOD
    max_steps_override: Optional[int] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


@dataclass
class FormattedObs:
    """Canonical dual-view + proprio observation for LeRobot VLA policies."""

    agentview_rgb: np.ndarray           # (H, W, 3) uint8, 180-deg rotated
    wrist_rgb: np.ndarray               # (H, W, 3) uint8, 180-deg rotated
    state: np.ndarray                   # (8,) float32: [eef_pos(3), axis_angle(3), gripper_qpos(2)]
    task_description: str
    task_id: int = 0
    suite_name: str = "libero_10"
    raw_obs: Optional[Dict[str, Any]] = None


# Fallback visual perturbation presets matching EdgeVLA-Bench exactly
_FALLBACK_PERTURBATIONS: Dict[str, Dict[str, Any]] = {
    "none": {},
    "light": {
        "brightness_jitter": 0.12,
        "contrast_jitter": 0.10,
        "color_tint": 0.05,
        "gaussian_noise_std": 6.0,
        "blur_radius": 0.0,
        "jpeg_quality": None,
    },
    "medium": {
        "brightness_jitter": 0.22,
        "contrast_jitter": 0.18,
        "color_tint": 0.10,
        "gaussian_noise_std": 12.0,
        "blur_radius": 1.0,
        "jpeg_quality": 70,
    },
    "heavy": {
        "brightness_jitter": 0.32,
        "contrast_jitter": 0.25,
        "color_tint": 0.15,
        "gaussian_noise_std": 18.0,
        "blur_radius": 1.5,
        "jpeg_quality": 45,
    },
}


class VisualPerturberFallback:
    """Reproducible domain perturber matching EdgeVLA-Bench's VisualPerturber."""

    def __init__(self, preset_name: str = "none", seed: int = 0) -> None:
        if preset_name not in _FALLBACK_PERTURBATIONS:
            raise ValueError(f"Unknown perturbation '{preset_name}'. Choose from {sorted(_FALLBACK_PERTURBATIONS)}")
        self.preset_name = preset_name
        self.cfg = _FALLBACK_PERTURBATIONS[preset_name]
        self.rng = np.random.default_rng(seed)
        self._ep_brightness = 1.0
        self._ep_contrast = 1.0
        self._ep_rgb_gain = np.ones(3, dtype=np.float32)
        self.reset_episode(seed)

    def reset_episode(self, episode_seed: Optional[int] = None) -> None:
        if episode_seed is not None:
            self.rng = np.random.default_rng(episode_seed)
        if self.preset_name == "none":
            return
        bj = float(self.cfg.get("brightness_jitter", 0.0))
        cj = float(self.cfg.get("contrast_jitter", 0.0))
        ct = float(self.cfg.get("color_tint", 0.0))
        self._ep_brightness = float(1.0 + self.rng.uniform(-bj, bj))
        self._ep_contrast = float(1.0 + self.rng.uniform(-cj, cj))
        self._ep_rgb_gain = (1.0 + self.rng.uniform(-ct, ct, size=3)).astype(np.float32) if ct > 0 else np.ones(3, dtype=np.float32)

    def __call__(self, image: np.ndarray) -> np.ndarray:
        if self.preset_name == "none":
            return image
        arr = image
        if arr.dtype != np.uint8:
            arr = np.clip(arr * 255.0 if arr.max() <= 1.0 else arr, 0, 255).astype(np.uint8)
        pil_img = Image.fromarray(arr)
        if self.cfg.get("brightness_jitter", 0.0) > 0:
            pil_img = ImageEnhance.Brightness(pil_img).enhance(self._ep_brightness)
        if self.cfg.get("contrast_jitter", 0.0) > 0:
            pil_img = ImageEnhance.Contrast(pil_img).enhance(self._ep_contrast)
        blur_r = float(self.cfg.get("blur_radius", 0.0))
        if blur_r > 0:
            pil_img = pil_img.filter(ImageFilter.GaussianBlur(radius=blur_r))
        jpeg_q = self.cfg.get("jpeg_quality")
        if jpeg_q is not None:
            buf = io.BytesIO()
            pil_img.save(buf, format="JPEG", quality=int(jpeg_q))
            buf.seek(0)
            pil_img = Image.open(buf).convert("RGB")
        out = np.asarray(pil_img, dtype=np.float32)
        if self.cfg.get("color_tint", 0.0) > 0:
            out = out * self._ep_rgb_gain[None, None, :]
        noise_std = float(self.cfg.get("gaussian_noise_std", 0.0))
        if noise_std > 0:
            out = out + self.rng.normal(0.0, noise_std, size=out.shape).astype(np.float32)
        return np.clip(out, 0, 255).astype(np.uint8)


def make_visual_perturber(preset_name: str, seed: int = 0) -> Any:
    """Use EdgeVLA-Bench's VisualPerturber if importable, else self-contained equivalent."""
    try:
        from edgevla_bench.sim.perturbations import PRESET_PERTURBATIONS, VisualPerturber  # type: ignore

        return VisualPerturber(PRESET_PERTURBATIONS[preset_name], seed=seed)
    except Exception:
        return VisualPerturberFallback(preset_name=preset_name, seed=seed)


def apply_visual_perturbation(obs: FormattedObs, perturber: Any) -> FormattedObs:
    """Apply perturber to both agentview and wrist RGB frames."""
    preset = getattr(perturber, "preset_name", None)
    if preset == "none":
        return obs
    cfg = getattr(perturber, "config", None)
    if cfg is not None and getattr(cfg, "name", None) == "none":
        return obs
    return FormattedObs(
        agentview_rgb=perturber(obs.agentview_rgb),
        wrist_rgb=perturber(obs.wrist_rgb),
        state=obs.state,
        task_description=obs.task_description,
        task_id=obs.task_id,
        suite_name=obs.suite_name,
        raw_obs=obs.raw_obs,
    )


def quat2axisangle(quat: np.ndarray) -> np.ndarray:
    """Convert [x, y, z, w] quaternion (robosuite convention) to 3D axis-angle vector."""
    q = np.asarray(quat, dtype=np.float64).copy()
    if q[3] > 1.0:
        q[3] = 1.0
    elif q[3] < -1.0:
        q[3] = -1.0
    den = math.sqrt(max(0.0, 1.0 - q[3] * q[3]))
    if math.isclose(den, 0.0, abs_tol=1e-10):
        return np.zeros(3, dtype=np.float32)
    return ((q[:3] * 2.0 * math.acos(q[3])) / den).astype(np.float32)


def convert_action_to_libero(action: np.ndarray, invert_gripper: bool = False) -> np.ndarray:
    """Clip policy action to robosuite OSC_POSE [-1, 1] contract."""
    act = np.asarray(action, dtype=np.float64).copy()
    if act.shape[-1] > 7:
        act = act[:7]
    act[:7] = np.clip(act[:7], -1.0, 1.0)
    if invert_gripper:
        g = float(act[6])
        if 0.0 <= g <= 1.0:
            g = 2.0 * g - 1.0
        act[6] = -(-1.0 if g < 0.0 else 1.0)
    return act


def _prepare_libero_runtime() -> None:
    """Delegate Windows/Linux MuJoCo & LIBERO init to EdgeVLA-Bench if present, else local setup."""
    try:
        from edgevla_bench.sim.libero_compat import (  # type: ignore
            _bind_local_libero_assets,
            ensure_libero_config_yaml,
            prepare_windows_mujoco_env,
        )

        prepare_windows_mujoco_env()
        ensure_libero_config_yaml()
        _bind_local_libero_assets()
        return
    except Exception:
        pass

    if sys.platform != "win32":
        os.environ.setdefault("MUJOCO_GL", "egl")
        os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
    else:
        os.environ.setdefault("MUJOCO_GL", "glfw")


def _load_init_states_compat(task_suite: Any, task_id: int) -> Any:
    """Safely load LIBERO `.pruned_init` states under PyTorch >=2.6 (`weights_only=False`)."""
    import torch

    orig_load = torch.load

    def _patched(*args, **kwargs):
        kwargs.setdefault("weights_only", False)
        return orig_load(*args, **kwargs)

    torch.load = _patched  # type: ignore[assignment]
    try:
        return task_suite.get_task_init_states(task_id)
    finally:
        torch.load = orig_load  # type: ignore[assignment]


class LiberoRLEnv:
    """RL-oriented LIBERO MuJoCo environment wrapper supporting Track A & Track B perturbations."""

    def __init__(self, config: EnvConditionConfig) -> None:
        self.config = config
        _prepare_libero_runtime()

        from libero.libero import benchmark, get_libero_path  # type: ignore
        from libero.libero.envs import OffScreenRenderEnv  # type: ignore

        bench_dict = benchmark.get_benchmark_dict()
        if config.suite_name not in bench_dict:
            raise ValueError(f"Unknown LIBERO suite '{config.suite_name}'. Available: {sorted(bench_dict.keys())}")

        self.task_suite = bench_dict[config.suite_name]()
        self.task = self.task_suite.get_task(config.task_id)
        self.task_name: str = self.task.name
        self.task_description: str = self.task.language
        self.max_steps: int = config.max_steps_override or SUITE_MAX_STEPS.get(config.suite_name, 300)
        self.init_states = _load_init_states_compat(self.task_suite, config.task_id)

        bddl_path = os.path.join(
            get_libero_path("bddl_files"),
            self.task.problem_folder,
            self.task.bddl_file,
        )
        self._env = OffScreenRenderEnv(
            bddl_file_name=bddl_path,
            camera_heights=config.camera_height,
            camera_widths=config.camera_width,
        )
        self._perturber = make_visual_perturber(config.perturbation, seed=0)
        self._step_count = 0

    @property
    def num_init_states(self) -> int:
        return len(self.init_states)

    def _format_obs(self, raw_obs: Dict[str, Any]) -> FormattedObs:
        agentview = np.ascontiguousarray(raw_obs["agentview_image"][::-1, ::-1])
        wrist = np.ascontiguousarray(raw_obs["robot0_eye_in_hand_image"][::-1, ::-1])
        eef_pos = np.asarray(raw_obs["robot0_eef_pos"], dtype=np.float32)
        eef_aa = quat2axisangle(raw_obs["robot0_eef_quat"])
        gripper = np.asarray(raw_obs["robot0_gripper_qpos"], dtype=np.float32)
        state = np.concatenate([eef_pos, eef_aa, gripper], axis=0).astype(np.float32)
        obs = FormattedObs(
            agentview_rgb=agentview,
            wrist_rgb=wrist,
            state=state,
            task_description=self.task_description,
            task_id=self.config.task_id,
            suite_name=self.config.suite_name,
            raw_obs=None,  # Avoid carrying large unrotated arrays across IPC pipes
        )
        return apply_visual_perturbation(obs, self._perturber)

    def _perturb_init_state(self, base_state: np.ndarray, seed: int) -> np.ndarray:
        """Apply bounded XY positional jitter to movable scene objects when `init_state_noise_std > 0`."""
        std = float(self.config.init_state_noise_std)
        if std <= 0.0:
            return base_state
        rng = np.random.default_rng(seed)
        state = np.array(base_state, dtype=np.float64, copy=True)
        # In MuJoCo/robosuite flattened state: [time(1), qpos(nq), qvel(nv)].
        # Franka Panda occupies the first 9 qpos entries (7 arm + 2 gripper); free-joint objects follow in 7-DoF blocks (x,y,z,qw,qx,qy,qz).
        sim = getattr(self._env, "sim", None)
        if sim is not None:
            nq = int(sim.model.nq)
            obj_start = 1 + 9
            obj_end = 1 + nq
            pos = obj_start
            while pos + 7 <= obj_end:
                # Jitter only x and y within +/- 2.5*std so objects stay upright on the table
                dx = float(np.clip(rng.normal(0.0, std), -2.5 * std, 2.5 * std))
                dy = float(np.clip(rng.normal(0.0, std), -2.5 * std, 2.5 * std))
                state[pos] += dx
                state[pos + 1] += dy
                pos += 7
        return state

    def reset(self, episode_idx: int = 0, seed: int = 0) -> FormattedObs:
        self._step_count = 0
        ep_seed = int(seed + episode_idx)
        self._perturber.reset_episode(ep_seed)
        self._env.seed(ep_seed)
        self._env.reset()

        init_state = self.init_states[episode_idx % len(self.init_states)]
        init_state = self._perturb_init_state(init_state, seed=ep_seed)
        raw_obs = self._env.set_init_state(init_state)

        dummy_action = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0], dtype=np.float64)
        for _ in range(self.config.settle_steps):
            raw_obs, _, _, _ = self._env.step(dummy_action)
        return self._format_obs(raw_obs)

    def step(self, action: np.ndarray, invert_gripper: bool = False) -> Tuple[FormattedObs, float, bool, Dict[str, Any]]:
        act = convert_action_to_libero(action, invert_gripper=invert_gripper)
        raw_obs, reward, done, info = self._env.step(act)
        self._step_count += 1
        success = bool(self._env.check_success())
        info = dict(info or {})
        info["success"] = success
        info["step_count"] = self._step_count
        if success:
            done = True
            info["terminated_reason"] = "success"
        elif self._step_count >= self.max_steps:
            done = True
            info["terminated_reason"] = "timeout"
        elif done:
            info["terminated_reason"] = "fail"
        else:
            info["terminated_reason"] = "running"
        return self._format_obs(raw_obs), float(reward), bool(done), info

    def close(self) -> None:
        try:
            self._env.close()
        except Exception:
            pass


def list_suite_tasks(suite_name: str = "libero_10") -> List[Dict[str, Any]]:
    """Return task IDs, names, and language descriptions for a LIBERO suite."""
    _prepare_libero_runtime()
    from libero.libero import benchmark  # type: ignore

    suite = benchmark.get_benchmark_dict()[suite_name]()
    return [
        {"task_id": i, "name": suite.get_task(i).name, "language": suite.get_task(i).language}
        for i in range(suite.n_tasks)
    ]
