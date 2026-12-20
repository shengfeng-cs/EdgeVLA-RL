#!/usr/bin/env bash
# Track A Stage 1b on AutoDL RTX 4090D:
#   1) 16-thread resumable download of open-source `lerobot/pi05_base` (ModelScope primary + hf-mirror fallback)
#   2) Pure-PyArrow selective export of 3 demos/task (tasks 0, 1, 2) from `HuggingFaceVLA/libero`
#   3) High-throughput BF16 LoRA+Expert cold-start SFT (micro_batch=4, grad_accum=4, TF32, 600 steps)
set -euo pipefail

source /root/autodl-tmp/EdgeVLA-Bench/.venv/bin/activate
export HF_ENDPOINT=https://hf-mirror.com
export HF_HUB_DISABLE_XET=1
export HF_HUB_ENABLE_HF_TRANSFER=0
export HF_HOME=/root/autodl-tmp/EdgeVLA-Bench/.cache/huggingface
export HUGGINGFACE_HUB_CACHE=/root/autodl-tmp/EdgeVLA-Bench/.cache/huggingface/hub
export HF_LEROBOT_HOME=/root/autodl-tmp/EdgeVLA-RL/.cache/lerobot
export MUJOCO_GL=egl
export PYOPENGL_PLATFORM=egl
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

REPO_ROOT=/root/autodl-tmp/EdgeVLA-RL
CKPT_DIR="${REPO_ROOT}/checkpoints/pi05_base"
mkdir -p "${CKPT_DIR}" "${REPO_ROOT}/runs/track_a"

echo "=== [1/2] Fast 16-thread resumable download of lerobot/pi05_base (ModelScope + hf-mirror) ==="
if [ ! -f "${CKPT_DIR}/config.json" ]; then
  curl -sL "https://hf-mirror.com/lerobot/pi05_base/resolve/main/config.json" -o "${CKPT_DIR}/config.json"
fi
if [ ! -f "${CKPT_DIR}/model.safetensors" ]; then
  python -u - "${CKPT_DIR}/model.safetensors" <<'PY'
from concurrent.futures import ThreadPoolExecutor, as_completed
import math
from pathlib import Path
import sys
import time
import requests

dest = Path(sys.argv[1])
URLS = [
    "https://www.modelscope.cn/models/lerobot/pi05_base/resolve/master/model.safetensors",
    "https://hf-mirror.com/lerobot/pi05_base/resolve/main/model.safetensors",
]
chunk_mb = 32
workers = 16
max_retries = 30

# Resolve exact total size from Content-Range or HEAD
total_bytes = None
for u in URLS:
    try:
        r = requests.get(u, headers={"Range": "bytes=0-0"}, allow_redirects=True, timeout=20)
        cr = r.headers.get("Content-Range", "")
        if "/" in cr:
            total_bytes = int(cr.split("/")[-1])
            break
    except Exception:
        pass
if total_bytes is None:
    head = requests.head(URLS[1], allow_redirects=True, timeout=30)
    head.raise_for_status()
    total_bytes = int(head.headers["Content-Length"])

part_dir = dest.parent / f".{dest.name}.parts"
part_dir.mkdir(parents=True, exist_ok=True)
chunk_bytes = chunk_mb * 1024 * 1024
num_chunks = math.ceil(total_bytes / chunk_bytes)
existing = sum(1 for i in range(num_chunks) if (part_dir / f"part_{i:04d}.bin").exists())
print(
    f"Downloading {dest.name}: {total_bytes / (1024**2):.1f} MiB in {num_chunks} chunks "
    f"({existing}/{num_chunks} cached, {workers} threads, dual-mirror)",
    flush=True,
)

t0 = time.time()

def _fetch(idx: int) -> tuple[int, int, bool]:
    start = idx * chunk_bytes
    end = min(total_bytes - 1, start + chunk_bytes - 1)
    expected = end - start + 1
    pfile = part_dir / f"part_{idx:04d}.bin"
    if pfile.exists() and pfile.stat().st_size == expected:
        return idx, expected, True
    for attempt in range(1, max_retries + 1):
        # Alternate mirrors so both ModelScope and hf-mirror contribute bandwidth!
        url = URLS[(idx + attempt - 1) % len(URLS)]
        try:
            r = requests.get(
                url,
                headers={"Range": f"bytes={start}-{end}"},
                allow_redirects=True,
                stream=True,
                timeout=(15, 60),
            )
            r.raise_for_status()
            tmp = part_dir / f"part_{idx:04d}.tmp"
            written = 0
            with tmp.open("wb") as f:
                for blk in r.iter_content(chunk_size=512 * 1024):
                    if blk:
                        f.write(blk)
                        written += len(blk)
            if written == expected:
                tmp.replace(pfile)
                return idx, expected, False
        except Exception as e:
            if attempt % 5 == 0:
                print(f"  [chunk {idx}] retry {attempt}/{max_retries} ({type(e).__name__})", flush=True)
            time.sleep(min(5, 0.5 * attempt))
    raise RuntimeError(f"Chunk {idx} failed after {max_retries} attempts")

done_bytes = 0
dl_bytes = 0
with ThreadPoolExecutor(max_workers=workers) as ex:
    futs = [ex.submit(_fetch, i) for i in range(num_chunks)]
    for fut in as_completed(futs):
        idx, sz, cached = fut.result()
        done_bytes += sz
        if not cached:
            dl_bytes += sz
        if (done_bytes // chunk_bytes) % 4 == 0 or done_bytes == total_bytes:
            elapsed = max(0.1, time.time() - t0)
            mb_s = (dl_bytes / (1024**2)) / elapsed
            pct = 100.0 * done_bytes / total_bytes
            print(f"  Progress: {done_bytes / (1024**2):7.1f} / {total_bytes / (1024**2):.1f} MiB ({pct:5.1f}%) | net {mb_s:.2f} MiB/s", flush=True)

print("Assembling final safetensors...", flush=True)
with dest.open("wb") as out:
    for i in range(num_chunks):
        pfile = part_dir / f"part_{i:04d}.bin"
        out.write(pfile.read_bytes())
        pfile.unlink()
part_dir.rmdir()
assert dest.stat().st_size == total_bytes, f"Size mismatch: {dest.stat().st_size} != {total_bytes}"
print(f"DONE: {dest} ({total_bytes / (1024**2):.1f} MiB) in {time.time() - t0:.1f}s", flush=True)
PY
fi
ls -lh "${CKPT_DIR}"

# Wait briefly if a parallel GPU pre-scan is finishing so SFT gets clean 24 GB VRAM
while pgrep -f "stage1_scan_baseline.py" >/dev/null 2>&1; do
  echo "Waiting for parallel GPU Stage 1 OOD pre-scan to release GPU..."
  sleep 10
done

echo "=== [2/2] Export 9 open-source LIBERO demos + run Stage 1b Cold-Start SFT ==="
cd "${REPO_ROOT}"
EXTRA_FLAGS=""
if [ -f "runs/track_a/open_source_demos/libero_norm_stats.pt" ]; then
  EXTRA_FLAGS="--skip-export"
fi
python -u scripts/stage1b_coldstart_sft.py \
  --hf-dataset HuggingFaceVLA/libero \
  --suite libero_10 --task-ids 0 1 2 --demos-per-task 3 \
  --model-repo "${CKPT_DIR}" \
  --demo-dir runs/track_a/open_source_demos \
  --out-dir runs/track_a/coldstart_sft \
  --micro-batch-size 4 --grad-accum-steps 4 --num-workers 4 \
  --max-steps 600 --save-every 200 ${EXTRA_FLAGS}

echo "=== STAGE1B_COMPLETE ==="
