"""Compress a preprocessed RoboMME dataset for HuggingFace upload / cross-machine transfer.

Input layout (produced by build_openvla_memory_dataset.py):
    <src>/
    ├── meta/{stats.json, dataset_statistics.json}
    ├── data/*.pkl                           (per-step samples)
    └── features/episode_*/                  (precomputed visual tokens + kept_indices.json)

Output layout:
    <dst>/
    ├── meta/...                             (copied verbatim — small JSON)
    ├── data/data_{NN}.zip                   (pkls split into N chunks; root-level entries)
    └── features/episode_{i}.zip             (one zip per episode dir; root-level entries)

This layout is compatible with MME-VLA-Suite/scripts/unzip_data.py out of the box:
  - features/episode_*.zip → features_episode mode → features/episode_*/
  - data/*.zip             → flat mode             → data/
  - meta/*.json            → already plain files   → copied by rsync / tar / manual
Or use scripts/decompress_robomme_dataset.py (written alongside this file).

Usage:
    python scripts/compress_robomme_dataset.py \
        --src  data/robomme_preprocessed_openvla \
        --dst  data/robomme_openvla_data_compressed \
        --num_data_chunks 20 \
        --processes 16
"""

import argparse
import multiprocessing as mp
import shutil
import time
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZIP_STORED, ZipFile

from tqdm import tqdm


def _chunk_list(lst, n):
    """Split list into n roughly-equal chunks."""
    k, m = divmod(len(lst), n)
    return [lst[i * k + min(i, m) : (i + 1) * k + min(i + 1, m)] for i in range(n) if (k or i < m)]


def _zip_flat(out_zip: Path, files, compression: int, level: int):
    """Zip `files` as root-level entries in out_zip."""
    kw = {"compresslevel": level} if compression == ZIP_DEFLATED else {}
    with ZipFile(out_zip, "w", compression=compression, **kw) as zf:
        for f in files:
            zf.write(str(f), arcname=f.name)


def _worker_data_chunk(task):
    out_zip, files, compression, level = task
    _zip_flat(out_zip, files, compression, level)
    return out_zip, sum(f.stat().st_size for f in files), out_zip.stat().st_size


def _worker_episode(task):
    out_zip, episode_dir, compression, level = task
    files = sorted(p for p in episode_dir.iterdir() if p.is_file())
    _zip_flat(out_zip, files, compression, level)
    in_size = sum(f.stat().st_size for f in files)
    return out_zip, in_size, out_zip.stat().st_size


def _human(n: int) -> str:
    for u in ("B", "KB", "MB", "GB", "TB"):
        if n < 1024:
            return f"{n:6.1f} {u}"
        n /= 1024
    return f"{n:.1f} PB"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, type=str)
    ap.add_argument("--dst", required=True, type=str)
    ap.add_argument("--num_data_chunks", type=int, default=20,
                    help="Number of zip shards for data/*.pkl (default: 20).")
    ap.add_argument("--processes", type=int, default=0,
                    help="Worker processes (default: CPU count).")
    ap.add_argument(
        "--compression",
        choices=["store", "deflate"],
        default="deflate",
        help=(
            "store = no compression (fast; .npz/pkl already binary). "
            "deflate = standard zip compression (slower; ~10-30%% smaller on pkl)."
        ),
    )
    ap.add_argument("--level", type=int, default=6, help="DEFLATE level 1-9 (default 6).")
    args = ap.parse_args()

    src = Path(args.src).resolve()
    dst = Path(args.dst).resolve()
    assert src.is_dir(), f"Source does not exist: {src}"
    compression = ZIP_DEFLATED if args.compression == "deflate" else ZIP_STORED
    procs = args.processes or mp.cpu_count()

    t0 = time.time()

    # --- meta/ : copy as-is (tiny JSONs, not worth zipping) ---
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

    # --- data/*.pkl → data_{NN}.zip ---
    data_src = src / "data"
    data_dst = dst / "data"
    data_dst.mkdir(parents=True, exist_ok=True)
    pkls = sorted(data_src.glob("*.pkl"))
    assert pkls, f"No .pkl files under {data_src}"
    num_shards = min(args.num_data_chunks, len(pkls))
    chunks = _chunk_list(pkls, num_shards)
    pad = max(2, len(str(num_shards - 1)))
    data_tasks = [
        (data_dst / f"data_{i:0{pad}d}.zip", ck, compression, args.level)
        for i, ck in enumerate(chunks)
    ]
    print(f"[data]     {len(pkls)} pkls → {num_shards} shards (compression={args.compression})")

    # --- features/episode_* → features/episode_*.zip ---
    feat_src = src / "features"
    feat_dst = dst / "features"
    feat_dst.mkdir(parents=True, exist_ok=True)
    episode_dirs = sorted(d for d in feat_src.iterdir() if d.is_dir() and d.name.startswith("episode_"))
    assert episode_dirs, f"No episode_* dirs under {feat_src}"
    feat_tasks = [
        (feat_dst / f"{d.name}.zip", d, compression, args.level)
        for d in episode_dirs
    ]
    print(f"[features] {len(episode_dirs)} episodes → one zip each")

    # Run everything in a single pool so episodes start while data shards finish.
    in_total = 0
    out_total = 0
    with mp.Pool(procs) as pool:
        data_iter = pool.imap_unordered(_worker_data_chunk, data_tasks)
        for _, s_in, s_out in tqdm(data_iter, total=len(data_tasks), desc="data chunks"):
            in_total += s_in
            out_total += s_out
        feat_iter = pool.imap_unordered(_worker_episode, feat_tasks)
        for _, s_in, s_out in tqdm(feat_iter, total=len(feat_tasks), desc="episodes"):
            in_total += s_in
            out_total += s_out

    dt = time.time() - t0
    ratio = out_total / in_total if in_total else 0
    print(f"\nDone in {dt:.1f}s")
    print(f"  input  : {_human(in_total)}")
    print(f"  output : {_human(out_total)}  ({ratio:.1%} of input)")
    print(f"  dst    : {dst}")


if __name__ == "__main__":
    main()
