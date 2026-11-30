"""Find the idle (rest) frames that trimming removes from every INCLUDE clip.

These frames are the raw material of the open-set "no sign" class (configs/data.yaml,
``open_set``). The rule is exactly ``trim_idle``: a frame is idle when no pose wrist is
raised above the threshold, and the 2-frame margin around the active segment stays with the
sign. So no frame in an idle segment has a raised wrist.

Writes experiments/idle_segments_include.csv (small, derived: committed): per video, the active
segment and the lengths of the idle segments before and after it, plus the threshold and margin
used. src/train.py refuses the file if the preprocessing config has changed since.

Usage:  python scripts/find_idle_segments.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
from src.data.landmark_io import load_landmarks  # noqa: E402
from src.data.preprocessing import Preprocessor, idle_segments, normalize  # noqa: E402
from src.utils import load_config  # noqa: E402

LANDMARKS_DIR = REPO_ROOT / "data" / "landmarks" / "include"
OUT = REPO_ROOT / "experiments" / "idle_segments_include.csv"


def main() -> None:
    cfg = load_config("data")["preprocessing"]
    pre = Preprocessor(cfg)
    threshold, margin = float(cfg["trim_idle"]["threshold"]), int(cfg["trim_idle"]["margin_frames"])
    meta = pd.read_csv(LANDMARKS_DIR / "metadata.csv")
    rows = []
    for r in tqdm(meta.itertuples(), total=len(meta), desc="idle segments"):
        pts = normalize(pre.select(load_landmarks(LANDMARKS_DIR / r.landmarks_path)), pre.layout, int(r.width), int(r.height))
        seg = idle_segments(pts, pre.layout, threshold, margin)
        (b0, b1), (a0, a1) = seg["idle_before"], seg["idle_after"]
        rows.append({"video_path": r.video_path, "frames": len(pts), "active_start": b1, "active_end": a0,
                     "idle_before": b1 - b0, "idle_after": a1 - a0})
    df = pd.DataFrame(rows)
    df["threshold"], df["margin_frames"] = threshold, margin
    df.to_csv(OUT, index=False)
    for col in ("idle_before", "idle_after"):
        v = df[col].to_numpy()
        print(f"{col}: median {np.median(v):.0f} frames, p10 {np.percentile(v, 10):.0f}, p90 {np.percentile(v, 90):.0f}, "
              f"empty in {np.mean(v == 0):.1%} of clips")
    no_active = int(((df.active_start == 0) & (df.active_end == df.frames)).sum())
    print(f"clips with no idle frames at all (incl. clips with no active frame): {no_active}")
    print(f"idle frames: {(df.idle_before + df.idle_after).sum() / df.frames.sum():.1%} of all frames | -> {OUT}")


if __name__ == "__main__":
    main()
