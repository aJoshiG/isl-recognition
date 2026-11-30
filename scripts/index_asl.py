"""Index the Kaggle ``asl-signs`` clips: one metadata row per parquet file.

Reads every file with the same reader training uses (src/data/landmark_io.py), so a file
that cannot be parsed shows up here, not halfway through pretraining. Writes
``data/landmarks/asl_signs/metadata.csv`` and logs unreadable files to ``failed.csv``.

Columns: path, participant_id, sequence_id, sign (from train.csv), num_frames, first_frame,
missing_frames (frame numbers absent inside the clip, filled with NaN), and the fraction
of frames in which each part was detected (same definition as INCLUDE's metadata.csv).

Usage:
    python scripts/index_asl.py [--workers 8] [--limit N]
"""

from __future__ import annotations

import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.datasets.google_asl import save_participant_labels  # noqa: E402
from src.data.landmark_io import PART_OFFSETS, PART_SIZES, read_parquet_landmarks  # noqa: E402


def summarize(task: tuple[str, str]) -> dict:
    root, rel = task
    try:
        arr = read_parquet_landmarks(Path(root) / rel)
        frames = pd.read_parquet(Path(root) / rel, columns=["frame"]).frame
        row: dict = {"path": rel, "num_frames": arr.shape[0], "first_frame": int(frames.min()),
                     "missing_frames": arr.shape[0] - int(frames.nunique())}
        for part, start in PART_OFFSETS.items():
            row[f"detected_{part}"] = round(float((~np.isnan(arr[:, start, 0])).mean()), 4)
        row["error"] = ""
    except Exception as exc:  # noqa: BLE001 - every failure is logged, none stops the scan
        row = {"path": rel, "error": f"{type(exc).__name__}: {exc}"}
    return row


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=None, help="index only the first N clips (testing)")
    args = ap.parse_args()

    cfg = yaml.safe_load((ROOT / "configs" / "data.yaml").read_text(encoding="utf-8"))["datasets"]["google_asl"]
    root, out = ROOT / cfg["root"], ROOT / cfg["index"]
    train = pd.read_csv(root / "train.csv")
    if args.limit:
        train = train.head(args.limit)

    tasks = [(str(root), p) for p in train.path]
    with ProcessPoolExecutor(args.workers) as pool:
        rows = list(tqdm(pool.map(summarize, tasks, chunksize=64), total=len(tasks), desc="index asl"))

    res = pd.DataFrame(rows)
    failed = res[res.error != ""]
    meta = train.merge(res[res.error == ""].drop(columns="error"), on="path", how="inner")
    meta["num_frames"] = meta.num_frames.astype(int)
    out.parent.mkdir(parents=True, exist_ok=True)
    meta.to_csv(out, index=False)
    failed[["path", "error"]].to_csv(out.parent / "failed.csv", index=False)
    # Kaggle participant ID -> neutral label (P01..). Kept here in data/ only; the repo uses the labels.
    save_participant_labels(meta, out)

    assert sum(PART_SIZES.values()) == 543
    print(f"indexed {len(meta)}/{len(train)} clips -> {out.relative_to(ROOT)}; failed: {len(failed)}")
    print(f"participants: {meta.participant_id.nunique()}, signs: {meta.sign.nunique()}, "
          f"clips with missing frame numbers: {(meta.missing_frames > 0).sum()}")
    print(meta.num_frames.describe().round(1).to_string())


if __name__ == "__main__":
    main()
