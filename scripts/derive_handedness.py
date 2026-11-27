"""Derive one- vs two-handed labels per sign (majority vote over each sign's videos).

Writes:
  data/landmarks/include/handedness_videos_<subset>.csv  per-video activity fractions and vote
  experiments/handedness_<subset>.csv                   per-sign label (small, derived: committed)
and prints a sensitivity check: does any sign flip label as the threshold changes?

Usage:  python scripts/derive_handedness.py [--subset include50|include]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
from src.data.handedness import ACTIVE_FRACTION, HandActivity, hand_activity, majority_label  # noqa: E402

LANDMARKS_DIR = REPO_ROOT / "data" / "landmarks" / "include"


def sign_labels(videos: pd.DataFrame, active_fraction: float) -> pd.DataFrame:
    rows = []
    for (sign, label_key, category), g in videos.groupby(["sign", "label_key", "category"]):
        votes = [HandActivity(l, r).two_handed(active_fraction)
                 for l, r in zip(g.left_active_fraction, g.right_active_fraction)]
        label, agreement = majority_label(votes)
        rows.append({"label_key": label_key, "sign": sign, "category": category, "handedness": label,
                     "videos": len(votes), "two_handed_votes": int(np.sum(votes)),
                     "agreement": round(agreement, 3)})
    return pd.DataFrame(rows).sort_values(["handedness", "sign"]).reset_index(drop=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--subset", default="include50", choices=["include50", "include"])
    args = parser.parse_args()
    meta = pd.read_csv(LANDMARKS_DIR / "metadata.csv")
    meta = meta[meta[f"split_{args.subset}"].notna()]
    rows = []
    for r in meta.itertuples():
        act = hand_activity(np.load(LANDMARKS_DIR / r.landmarks_path), r.width, r.height)
        rows.append({"video_path": r.video_path, "label_key": r.label_key, "sign": r.sign,
                     "category": r.category,
                     "left_active_fraction": round(act.left_active_fraction, 4),
                     "right_active_fraction": round(act.right_active_fraction, 4),
                     "two_handed": act.two_handed()})
    videos = pd.DataFrame(rows)
    videos.to_csv(LANDMARKS_DIR / f"handedness_videos_{args.subset}.csv", index=False)

    signs = sign_labels(videos, ACTIVE_FRACTION)
    out = REPO_ROOT / "experiments" / f"handedness_{args.subset}.csv"
    signs.to_csv(out, index=False)

    print(f"{len(signs)} signs: {signs.handedness.value_counts().to_dict()}  (threshold {ACTIVE_FRACTION})")
    print(f"unanimous: {(signs.agreement == 1).sum()}  |  lowest agreement:")
    print(signs.nsmallest(3, "agreement")[["sign", "handedness", "two_handed_votes", "videos", "agreement"]]
          .to_string(index=False))

    print("\nsensitivity (signs whose label differs from the chosen threshold):")
    base = signs.set_index("label_key").handedness
    for t in (0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35):
        alt = sign_labels(videos, t).set_index("label_key").handedness
        flipped = sorted(alt.index[alt != base.reindex(alt.index)])
        print(f"  active_fraction {t:.2f}: {len(flipped)} flipped {flipped if flipped else ''}")

    one = videos[~videos.two_handed]
    left_dominant = (one.left_active_fraction > one.right_active_fraction).sum()
    print(f"\none-handed videos signed with the LEFT hand: {left_dominant} of {len(one)}")
    print(f"saved {out}")


if __name__ == "__main__":
    main()
