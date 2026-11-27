"""Build the selected-landmark cache for a dataset (see src/data/landmark_cache.py).

    python scripts/build_cache.py --dataset google_asl [--workers 8]
    python scripts/build_cache.py --dataset include

Writes data/cache/<dataset>/ (gitignored). Rebuild only if the landmark subset in
configs/data.yaml changes; the loader refuses a cache built for another subset.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.landmark_cache import LandmarkCache, build_cache  # noqa: E402
from src.data.preprocessing import Preprocessor  # noqa: E402
from src.utils import load_config  # noqa: E402

CACHE_ROOT = ROOT / "data" / "cache"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", required=True, choices=["google_asl", "include"])
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    cfg = load_config("data")
    indices = Preprocessor(cfg["preprocessing"]).layout.indices
    if args.dataset == "google_asl":
        dcfg = cfg["datasets"]["google_asl"]
        meta = pd.read_csv(ROOT / dcfg["index"])
        paths = [ROOT / dcfg["root"] / p for p in meta.path]
        keys = meta.path.tolist()  # = ClipRecord.video_path for this dataset
    else:
        meta = pd.read_csv(ROOT / "data/landmarks/include/metadata.csv")
        paths = [ROOT / "data/landmarks/include" / p for p in meta.landmarks_path]
        keys = meta.video_path.tolist()
    out = CACHE_ROOT / args.dataset
    build_cache(paths, keys, meta.num_frames.astype(int).tolist(), indices, out, args.workers, source=args.dataset)
    cache = LandmarkCache(out)
    size_gb = (out / "points.npy").stat().st_size / 1e9
    print(f"{cache.meta['clips']} clips, {cache.meta['frames']} frames, {len(indices)} points -> {out} ({size_gb:.2f} GB)")


if __name__ == "__main__":
    main()
