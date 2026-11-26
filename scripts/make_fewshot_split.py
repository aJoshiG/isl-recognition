"""Choose and freeze the signs held out for the few-shot (k-shot prototype) evaluation.

The few-shot model never sees these signs during training. At evaluation time it "enrols"
each held-out sign from k of its official TRAIN videos (k = 1, 3, 5) and is scored on that
sign's official TEST videos, so the official split is respected throughout.

Selection: stratified by the derived one/two-handed label so the held-out set is not, by
chance, all of the easier kind; seeded, so it is reproducible.

The headline models still train on ALL signs. This split is only for the separate few-shot model.

Usage:  python scripts/make_fewshot_split.py [--num-signs 10] [--seed 42]
Output: experiments/fewshot_holdout_include50.json (committed; refuses to overwrite)
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
OUT = REPO_ROOT / "experiments" / "fewshot_holdout_include50.json"
MIN_TRAIN_VIDEOS = 5  # needed for 5-shot enrolment


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--num-signs", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--force", action="store_true", help="overwrite an existing frozen split")
    args = parser.parse_args()
    if OUT.exists() and not args.force:
        sys.exit(f"{OUT} already exists. The holdout is frozen; use --force only if you mean to change it.")

    signs = pd.read_csv(REPO_ROOT / "experiments" / "handedness_include50.csv")
    meta = pd.read_csv(REPO_ROOT / "data" / "landmarks" / "include" / "metadata.csv")
    counts = meta.pivot_table(index="label_key", columns="split_include50", values="video_path",
                              aggfunc="count", fill_value=0)
    eligible = signs[signs.label_key.map(counts["train"]) >= MIN_TRAIN_VIDEOS]

    rng = np.random.default_rng(args.seed)
    shares = eligible.handedness.value_counts(normalize=True)
    picked: list[str] = []
    for label, share in sorted(shares.items()):
        n = round(args.num_signs * share)
        pool = sorted(eligible.label_key[eligible.handedness == label])
        picked += list(rng.choice(pool, size=n, replace=False))
    picked = sorted(picked)
    assert len(picked) == args.num_signs, "rounding changed the number of signs"

    detail = signs.set_index("label_key").loc[picked]
    result = {
        "description": "Signs held out from training for the few-shot prototype evaluation (INCLUDE-50).",
        "num_signs": args.num_signs,
        "seed": args.seed,
        "method": "stratified random by derived handedness; >= 5 official train videos per sign",
        "signs": [
            {"label_key": k, "sign": detail.at[k, "sign"], "category": detail.at[k, "category"],
             "handedness": detail.at[k, "handedness"],
             **{f"{s}_videos": int(counts.at[k, s]) for s in ("train", "val", "test")}}
            for k in picked
        ],
    }
    OUT.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(pd.DataFrame(result["signs"]).to_string(index=False))
    print(f"\n{detail.handedness.value_counts().to_dict()} | saved {OUT}")


if __name__ == "__main__":
    main()
