"""Extract MediaPipe Holistic landmarks for INCLUDE videos.

For every video in a subset's official splits that is on disk, this writes:
  data/landmarks/include/<Category>/<Sign>/<video>.npy   float32 [frames, 543, 3], NaN = missing
  data/landmarks/include/<Category>/<Sign>/<video>.json  per-video metadata (sidecar)
and finally merges all sidecars into data/landmarks/include/metadata.csv.

Resumable: a video whose sidecar exists is skipped. Videos not downloaded yet are counted
and skipped, so this can run while the download is still going and be rerun afterwards.
Failures go to data/landmarks/include/failed.txt and do not stop the run.

Usage:  python scripts/extract_landmarks.py include50 [--workers 6] [--limit N]
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
from pathlib import Path

import numpy as np
from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.data.datasets.include import parse_include_path  # noqa: E402
from src.utils import load_config  # noqa: E402

VIDEOS_DIR = REPO_ROOT / "data" / "raw" / "include" / "videos"
SPLITS_DIR = REPO_ROOT / "data" / "raw" / "include" / "splits"
OUT_DIR = REPO_ROOT / "data" / "landmarks" / "include"


def _key(path: str) -> str:
    return path.strip().replace("\\", "/").rsplit(".", 1)[0].lower()


def official_splits(subset: str) -> dict[str, str]:
    """{video key: 'train' | 'val' | 'test'} from one subset's official lists."""
    out: dict[str, str] = {}
    for part in ("train", "val", "test"):
        for line in (SPLITS_DIR / f"{subset}_{part}.txt").read_text(encoding="utf-8").splitlines():
            if line.strip():
                out[_key(line)] = part
    return out


def _work(video_rel: str, mp_cfg: dict, extra: dict) -> tuple[str, str | None]:
    """Worker process: extract one video and write .npy + .json atomically."""
    from src.data.landmarks import extract_video  # imported here so each process loads MediaPipe once

    try:
        t0 = time.perf_counter()
        arr, info = extract_video(VIDEOS_DIR / video_rel, mp_cfg)
        stem = OUT_DIR / video_rel.rsplit(".", 1)[0]
        stem.parent.mkdir(parents=True, exist_ok=True)
        tmp_npy = stem.with_name(stem.name + ".tmp.npy")
        np.save(tmp_npy, arr)
        os.replace(tmp_npy, stem.with_suffix(".npy"))
        meta = {
            **extra,
            "landmarks_path": stem.with_suffix(".npy").relative_to(OUT_DIR).as_posix(),
            **{k: v for k, v in asdict(info).items() if k != "detected"},
            **{f"detected_{k}": round(v, 4) for k, v in info.detected.items()},
            "seconds": round(time.perf_counter() - t0, 2),
        }
        tmp_json = stem.with_name(stem.name + ".tmp.json")
        tmp_json.write_text(json.dumps(meta), encoding="utf-8")
        os.replace(tmp_json, stem.with_suffix(".json"))  # written last: it marks "done"
        return video_rel, None
    except Exception as exc:  # noqa: BLE001 - report and continue
        return video_rel, repr(exc)


def write_metadata() -> int:
    rows = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(OUT_DIR.rglob("*.json"))]
    if rows:
        with (OUT_DIR / "metadata.csv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    return len(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("subset", choices=["include50", "include"])
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--limit", type=int, default=0, help="only the first N pending videos")
    args = parser.parse_args()

    mp_cfg = load_config("data")["mediapipe"]
    # Both split assignments are recorded for every video, so leakage between them is checkable.
    splits = {name: official_splits(name) for name in ("include50", "include")}
    subset_split = splits[args.subset]

    on_disk = {
        _key(p.relative_to(VIDEOS_DIR).as_posix()): p.relative_to(VIDEOS_DIR).as_posix()
        for p in VIDEOS_DIR.rglob("*")
        if p.suffix.lower() in {".mov", ".mp4"}
    }
    available = [on_disk[k] for k in subset_split if k in on_disk]
    pending = [v for v in available if not (OUT_DIR / v.rsplit(".", 1)[0]).with_suffix(".json").exists()]
    print(f"{args.subset}: {len(subset_split)} listed, {len(available)} downloaded, "
          f"{len(available) - len(pending)} already extracted, {len(pending)} to do")
    if args.limit:
        pending = pending[: args.limit]

    failed: list[str] = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = []
        for v in pending:
            vid = parse_include_path(v)
            extra = {
                "video_path": vid.path, "category": vid.category, "sign": vid.sign,
                "label_key": vid.label_key,
                "split_include50": splits["include50"].get(_key(v), ""),
                "split_include": splits["include"].get(_key(v), ""),
                "signer": "",  # INCLUDE does not publish signer IDs (see README)
            }
            futures.append(pool.submit(_work, v, mp_cfg, extra))
        for fut in tqdm(as_completed(futures), total=len(futures), desc="extracting"):
            video, err = fut.result()
            if err:
                failed.append(f"{video}\t{err}")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "failed.txt").write_text("\n".join(failed) + ("\n" if failed else ""), encoding="utf-8")
    n = write_metadata()
    print(f"done: {len(pending) - len(failed)} extracted, {len(failed)} failed, "
          f"metadata.csv has {n} videos")


if __name__ == "__main__":
    main()
