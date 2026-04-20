"""Compute action/proprio normalization statistics over preprocessed RoboMME data.

Walks `<preprocessed_data_path>/data/*.pkl`, extracts the per-step action
(`actions[0]`, the action actually executed at that step) and proprio state,
then writes `<preprocessed_data_path>/meta/dataset_statistics.json` in the
exact shape OpenVLA's RLDS pipeline produces — keyed by "robomme".

The RoboMME dataset loader reads this at training time to normalize
actions/proprio into [-1, 1] (BOUNDS_Q99). At evaluation the HF model reads
the same JSON via `--unnorm_key robomme` to invert the transform.

Usage:
    python scripts/compute_robomme_dataset_statistics.py \
        --preprocessed_data_path /data/daiyp/openvla-oft/data/robomme_preprocessed_openvla \
        --num_workers 16
"""

import argparse
import json
import pickle
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from tqdm import tqdm


DATASET_KEY = "robomme"

# Delta-action convention (matches MME-VLA-Suite's make_bool_mask(7, -1)):
#   first 7 dims (arm joints) are delta actions: action - state
#   last dim  (gripper)        stays absolute
# The state subtracted is the state at the chunk-start step (broadcast over the
# chunk), matching MME-VLA's DeltaActions transform.
DELTA_JOINT_DIMS = 7

# Must match robomme_dataset.py and preprocessing (ACTION_CHUNK_HORIZON=20).
# Stats are computed over every (step, chunk_position) pair — the same action
# targets the model sees during training — NOT just chunk position 0.
NUM_ACTIONS_CHUNK = 20


def _load_one(path: str):
    """Read one pkl — return (delta_chunk, state, epis_idx).

    `delta_chunk` has shape (H, action_dim). Flattening over H at the main-thread
    level gives stats over the full distribution the model sees during training,
    which is how MME-VLA-Suite's compute_norm_stats.py aggregates (batch iteration
    yields the full chunk tensor).
    """
    with open(path, "rb") as f:
        d = pickle.load(f)
    raw_chunk = np.asarray(d["actions"][:NUM_ACTIONS_CHUNK], dtype=np.float32)  # (H, 8)
    s = np.asarray(d["state"], dtype=np.float32) if "state" in d and d["state"] is not None else None
    e = int(d["epis_idx"]) if "epis_idx" in d else -1

    delta_chunk = raw_chunk.copy()
    if s is not None and s.size >= DELTA_JOINT_DIMS:
        delta_chunk[:, :DELTA_JOINT_DIMS] -= s[:DELTA_JOINT_DIMS]
    return delta_chunk, s, e


def _per_dim_stats(x: np.ndarray) -> dict:
    return {
        "mean": x.mean(0).tolist(),
        "std": x.std(0).tolist(),
        "min": x.min(0).tolist(),
        "max": x.max(0).tolist(),
        "q01": np.quantile(x, 0.01, axis=0).tolist(),
        "q99": np.quantile(x, 0.99, axis=0).tolist(),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preprocessed_data_path", required=True, type=str)
    ap.add_argument("--num_workers", type=int, default=8)
    args = ap.parse_args()

    root = Path(args.preprocessed_data_path)
    data_dir = root / "data"
    meta_dir = root / "meta"
    out_path = meta_dir / "dataset_statistics.json"
    assert data_dir.exists(), f"{data_dir} does not exist — run build_openvla_memory_dataset.py first"
    meta_dir.mkdir(exist_ok=True)

    pkl_paths = sorted(str(p) for p in data_dir.glob("*.pkl"))
    assert pkl_paths, f"No .pkl files under {data_dir}"
    print(f"Scanning {len(pkl_paths)} execution samples from {data_dir}")

    t0 = time.time()
    actions, proprios, epis = [], [], set()
    with ThreadPoolExecutor(max_workers=args.num_workers) as ex:
        for a, s, e in tqdm(ex.map(_load_one, pkl_paths), total=len(pkl_paths)):
            actions.append(a)  # (H, 8)
            if s is not None and s.size > 0:
                proprios.append(s)  # (8,)
            if e >= 0:
                epis.add(e)

    # Flatten across chunk dim: every (step, chunk_pos) delta contributes to stats,
    # matching the targets the L1 head regresses against during training.
    actions_arr = np.concatenate(actions, axis=0)  # (N_steps * H, 8)
    num_transitions = len(actions)  # count of execution steps (for trajectory bookkeeping)
    print(f"  actions: {actions_arr.shape}  (flattened {num_transitions} steps × H={NUM_ACTIONS_CHUNK})")

    stats = {
        DATASET_KEY: {
            "action": _per_dim_stats(actions_arr),
            "num_transitions": int(num_transitions),
            "num_trajectories": len(epis),
        }
    }

    if proprios:
        proprios_arr = np.stack(proprios, axis=0)
        print(f"  proprio: {proprios_arr.shape}  (dtype={proprios_arr.dtype})")
        stats[DATASET_KEY]["proprio"] = _per_dim_stats(proprios_arr)

    with open(out_path, "w") as f:
        json.dump(stats, f, indent=2)

    dt = time.time() - t0
    print(f"Wrote {out_path} ({dt:.1f}s, {len(epis)} trajectories, {actions_arr.shape[0]} transitions)")

    a = stats[DATASET_KEY]["action"]
    print(f"action (first {DELTA_JOINT_DIMS} dims = delta joints, last = absolute gripper)")
    print("  q01:", [f"{v:+.3f}" for v in a["q01"]])
    print("  q99:", [f"{v:+.3f}" for v in a["q99"]])
    if "proprio" in stats[DATASET_KEY]:
        p = stats[DATASET_KEY]["proprio"]
        print("proprio (absolute state)")
        print("  q01:", [f"{v:+.3f}" for v in p["q01"]])
        print("  q99:", [f"{v:+.3f}" for v in p["q99"]])


if __name__ == "__main__":
    main()
