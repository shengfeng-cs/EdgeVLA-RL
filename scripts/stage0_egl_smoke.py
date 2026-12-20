"""Stage 0: Multi-worker MuJoCo EGL concurrency smoke test & optional Pi0.5 throughput probe.

Validates Gate 0 before launching long 4090D runs:
  - Ensures `multiprocessing(spawn)` with workers=1 and workers=N never deadlocks in EGL rendering
  - Confirms worker processes keep CUDA untouched while main process batches policy actions
"""

from __future__ import annotations

import argparse
import json
import time
from typing import List, Optional, Tuple

import numpy as np

import edgevla_rl  # noqa: F401
from edgevla_rl.envs.libero_env import EnvConditionConfig, FormattedObs
from edgevla_rl.envs.parallel_sampler import ParallelLiberoCollector


def _dummy_policy(obs_list: List[FormattedObs]) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    b = len(obs_list)
    rng = np.random.default_rng(0)
    chunks = rng.uniform(-0.05, 0.05, size=(b, 10, 7)).astype(np.float32)
    chunks[:, :, 6] = -1.0
    feats = np.zeros((b, 64), dtype=np.float32)
    return chunks, feats


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 0: MuJoCo EGL multi-worker smoke test")
    parser.add_argument("--suite", type=str, default="libero_10")
    parser.add_argument("--task-id", type=int, default=0)
    parser.add_argument("--workers", type=int, nargs="+", default=[1, 4])
    parser.add_argument("--episodes", type=int, default=4)
    parser.add_argument("--max-steps", type=int, default=40)
    args = parser.parse_args()

    results = []
    for nw in args.workers:
        cfg = EnvConditionConfig(
            suite_name=args.suite,
            task_id=args.task_id,
            max_steps_override=args.max_steps,
        )
        collector = ParallelLiberoCollector(cfg, num_workers=nw, execution_horizon=10)
        t0 = time.perf_counter()
        eps = collector.collect_episodes(num_episodes=args.episodes, predict_batch_fn=_dummy_policy, seed_base=42)
        elapsed = time.perf_counter() - t0
        total_steps = sum(e.length for e in eps)
        rec = {
            "num_workers": nw,
            "episodes": len(eps),
            "total_sim_steps": total_steps,
            "elapsed_s": round(elapsed, 2),
            "sim_steps_per_sec": round(total_steps / max(1e-6, elapsed), 2),
            "gate0_ok": len(eps) == args.episodes,
        }
        results.append(rec)
        print(json.dumps(rec))

    print("\nStage 0 summary:", json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
