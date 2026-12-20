"""Runtime cache isolation and cross-platform MuJoCo rendering setup.

Mirrors EdgeVLA-Bench's `.cache/` isolation so PyTorch/CUDA/HF/LIBERO artifacts stay on
the project data disk (`/root/autodl-tmp` on AutoDL or `G:` on Windows) instead of filling
the system drive.
"""

from __future__ import annotations

import os
from pathlib import Path
import sys
import tempfile


PROJECT_ROOT = Path(__file__).resolve().parents[1]
CACHE_ROOT = PROJECT_ROOT / ".cache"


def configure_runtime_caches(cache_root: Path | None = None) -> Path:
    """Redirect ML/simulation caches into `<repo>/.cache` (or shared `EDGEVLA_CACHE_ROOT`)."""
    env_override = os.environ.get("EDGEVLA_RL_CACHE_ROOT")
    if cache_root is not None:
        root = Path(cache_root)
    elif env_override:
        root = Path(env_override)
    else:
        root = CACHE_ROOT

    subdirs = {
        "tmp": root / "tmp",
        "hf": root / "huggingface",
        "hf_hub": root / "huggingface" / "hub",
        "torch": root / "torch",
        "cuda": root / "nv_compute",
        "numba": root / "numba",
        "mpl": root / "matplotlib",
        "pip": root / "pip",
        "libero_cfg": PROJECT_ROOT / ".libero",
    }
    for d in subdirs.values():
        d.mkdir(parents=True, exist_ok=True)

    os.environ["TMP"] = str(subdirs["tmp"])
    os.environ["TEMP"] = str(subdirs["tmp"])
    os.environ["TMPDIR"] = str(subdirs["tmp"])
    tempfile.tempdir = str(subdirs["tmp"])

    # Reuse EdgeVLA-Bench HF cache automatically if present on the same machine and HF_HOME is unset
    sibling_hf = PROJECT_ROOT.parent / "EdgeVLA-Bench" / ".cache" / "huggingface"
    if "HF_HOME" not in os.environ and sibling_hf.is_dir():
        os.environ["HF_HOME"] = str(sibling_hf)
        os.environ["HUGGINGFACE_HUB_CACHE"] = str(sibling_hf / "hub")
    else:
        os.environ.setdefault("HF_HOME", str(subdirs["hf"]))
        os.environ.setdefault("HUGGINGFACE_HUB_CACHE", str(subdirs["hf_hub"]))

    os.environ.setdefault("TORCH_HOME", str(subdirs["torch"]))
    os.environ.setdefault("CUDA_CACHE_PATH", str(subdirs["cuda"]))
    os.environ.setdefault("NUMBA_CACHE_DIR", str(subdirs["numba"]))
    os.environ.setdefault("MPLCONFIGDIR", str(subdirs["mpl"]))
    os.environ.setdefault("PIP_CACHE_DIR", str(subdirs["pip"]))
    os.environ.setdefault("LIBERO_CONFIG_PATH", str(subdirs["libero_cfg"]))
    lerobot_dir = root / "lerobot"
    lerobot_dir.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("HF_LEROBOT_HOME", str(lerobot_dir))

    if sys.platform != "win32":
        os.environ.setdefault("MUJOCO_GL", "egl")
        os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
        os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    else:
        os.environ.setdefault("MUJOCO_GL", "glfw")

    if os.environ.get("HF_ENDPOINT"):
        os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
        os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "0")

    return root
