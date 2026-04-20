"""Decompress a RoboMME dataset bundle produced by compress_robomme_dataset.py.

Input layout (on the target machine, e.g. freshly downloaded from HuggingFace):
    <src>/
    ├── meta/...                             (plain JSON files — copied as-is)
    ├── data/data_{NN}.zip                   (each zip contains flat *.pkl entries)
    └── features/episode_*.zip               (each zip contains flat entries)

Output layout (restored to match preprocessed format):
    <dst>/
    ├── meta/...
    ├── data/*.pkl
    └── features/episode_*/{token_emb_*.npz, kept_indices.json}

Usage:
    python scripts/decompress_robomme_dataset.py \
        --src  data/robomme_openvla_data_compressed \
        --dst  data/robomme_preprocessed_openvla \
        --processes 16
"""

import argparse
import multiprocessing as mp
import shutil
import time
from pathlib import Path
from zipfile import ZipFile

from tqdm import tqdm


def _extract_flat(zip_path: Path, out_dir: Path):
    """Extract every entry of zip_path into out_dir as basename-only files."""
    out_dir.mkdir(parents=True, exist_ok=True)
    with ZipFile(zip_path, "r") as zf:
        for m in zf.infolist():
            if m.is_dir():
                continue
            dest = out_dir / Path(m.filename).name
            with zf.open(m, "r") as src, open(dest, "wb") as dst:
                shutil.copyfileobj(src, dst, length=1 << 20)


def _worker_data(task):
    zip_path, out_dir = task
    _extract_flat(zip_path, out_dir)
    return zip_path


def _worker_episode(task):
    zip_path, features_root = task
    episode_dir = features_root / zip_path.stem  # features/episode_0
    _extract_flat(zip_path, episode_dir)
    return zip_path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, type=str)
    ap.add_argument("--dst", required=True, type=str)
    ap.add_argument("--processes", type=int, default=0)
    args = ap.parse_args()

    src = Path(args.src).resolve()
    dst = Path(args.dst).resolve()
    assert src.is_dir(), f"Source does not exist: {src}"
    procs = args.processes or mp.cpu_count()

    t0 = time.time()

    # --- meta/ : copy as-is ---
    meta_src = src / "meta"
    meta_dst = dst / "meta"
    meta_dst.mkdir(parents=True, exist_ok=True)
    if meta_src.is_dir():
        for p in meta_src.iterdir():
            if p.is_file():
                shutil.copy2(p, meta_dst / p.name)
        print(f"[meta]     copied {sum(1 for _ in meta_dst.iterdir())} files → {meta_dst}")
    else:
        print(f"[meta]     WARNING: {meta_src} missing")

    # --- data/*.zip → flat into data/ ---
    data_src = src / "data"
    data_dst = dst / "data"
    data_dst.mkdir(parents=True, exist_ok=True)
    data_zips = sorted(data_src.glob("*.zip"))
    assert data_zips, f"No .zip files under {data_src}"
    data_tasks = [(z, data_dst) for z in data_zips]
    print(f"[data]     {len(data_zips)} shards → {data_dst}")

    # --- features/episode_*.zip → features/episode_*/ ---
    feat_src = src / "features"
    feat_dst = dst / "features"
    feat_dst.mkdir(parents=True, exist_ok=True)
    feat_zips = sorted(feat_src.glob("episode_*.zip"))
    assert feat_zips, f"No episode_*.zip under {feat_src}"
    feat_tasks = [(z, feat_dst) for z in feat_zips]
    print(f"[features] {len(feat_zips)} episode zips → {feat_dst}/episode_*/")

    with mp.Pool(procs) as pool:
        for _ in tqdm(pool.imap_unordered(_worker_data, data_tasks),
                      total=len(data_tasks), desc="data shards"):
            pass
        for _ in tqdm(pool.imap_unordered(_worker_episode, feat_tasks),
                      total=len(feat_tasks), desc="episodes"):
            pass

    # Quick sanity count
    n_pkl = sum(1 for _ in data_dst.glob("*.pkl"))
    n_ep = sum(1 for d in feat_dst.iterdir() if d.is_dir())
    print(f"\nDone in {time.time() - t0:.1f}s")
    print(f"  data/     : {n_pkl} pkls")
    print(f"  features/ : {n_ep} episode dirs")
    print(f"  dst       : {dst}")


if __name__ == "__main__":
    main()
