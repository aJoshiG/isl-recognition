"""Choose and freeze the signs held out for the few-shot (k-shot prototype) evaluation.

The few-shot model never sees these signs during training. At evaluation time it "enrols"
each held-out sign from k of its official TRAIN videos (k = 1, 3, 5) and is scored on that
sign's official TEST videos, so the official split is respected throughout.

Selection: stratified by the derived one/two-handed label so the held-out set is not, by
chance, all of the easier kind; seeded, so it is reproducible.

The headline models still train on ALL signs. This split is only for the separate few-shot model.

Usage:  python scripts/make_fewshot_split.py [--num-signs 10] [--seed 42]
        python scripts/make_fewshot_split.py --subset include --num-signs 40
Output: experiments/fewshot_holdout_<subset>.json (committed; refuses to overwrite)

Full INCLUDE (``--subset include``) uses the signer IDs instead of the official split, because
its few-shot evaluation is signer-based (same-signer vs cross-signer). A sign is eligible when
  * it can be tested on an unseen signer at all (not ``nice``/``thin``, not the empty
    ``secondnumber``), and has >= 2 signers, so cross-signer enrolment is possible;
  * some signer has >= 4 clips of it, so same-signer 3-shot (3 enrolled + 1 query) is possible.
The same held-out signs are the "unknown signs" of the open-set evaluation.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.utils import load_config  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
MIN_TRAIN_VIDEOS = 5  # INCLUDE-50: needed for 5-shot enrolment
MIN_SIGNERS = 2           # full INCLUDE: cross-signer enrolment needs another signer
MIN_CLIPS_ONE_SIGNER = 4  # full INCLUDE: same-signer 3-shot needs 3 enrolled + 1 query


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--subset", default="include50", choices=["include50", "include"])
    parser.add_argument("--num-signs", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--force", action="store_true", help="overwrite an existing frozen split")
    args = parser.parse_args()
    OUT = REPO_ROOT / "experiments" / f"fewshot_holdout_{args.subset}.json"
    if OUT.exists() and not args.force:
        sys.exit(f"{OUT} already exists. The holdout is frozen; use --force only if you mean to change it.")

    signs = pd.read_csv(REPO_ROOT / "experiments" / f"handedness_{args.subset}.csv")
    meta = pd.read_csv(REPO_ROOT / "data" / "landmarks" / "include" / "metadata.csv")
    if args.subset == "include50":
        counts = meta.pivot_table(index="label_key", columns="split_include50", values="video_path",
                                  aggfunc="count", fill_value=0)
        eligible = signs[signs.label_key.map(counts["train"]) >= MIN_TRAIN_VIDEOS]
        method = "stratified random by derived handedness; >= 5 official train videos per sign"
    else:
        folds = pd.read_csv(REPO_ROOT / "experiments" / "signer_folds_include.csv")
        per_signer = folds.groupby(["label_key", "signer"]).size()
        n_signers = per_signer.groupby("label_key").size()
        max_one = per_signer.groupby("label_key").max()
        si_excluded = set(load_config("data")["splits"]["signer_independent"]["include"]["exclude_signs"])
        ok = [k for k in signs.label_key if k not in si_excluded and n_signers.get(k, 0) >= MIN_SIGNERS
              and max_one.get(k, 0) >= MIN_CLIPS_ONE_SIGNER]
        eligible = signs[signs.label_key.isin(ok)]
        counts = pd.DataFrame({"clips": folds.groupby("label_key").size(), "signers": n_signers,
                               "max_clips_one_signer": max_one})
        method = (f"stratified random by derived handedness among signs with >= {MIN_SIGNERS} signers and "
                  f">= {MIN_CLIPS_ONE_SIGNER} clips from one signer ({len(eligible)} of {len(signs)} eligible)")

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
        "description": "Signs held out from training for the few-shot prototype evaluation "
                       f"({'INCLUDE-50' if args.subset == 'include50' else 'full INCLUDE'}).",
        "num_signs": args.num_signs,
        "seed": args.seed,
        "method": method,
        "signs": [
            {"label_key": k, "sign": detail.at[k, "sign"], "category": detail.at[k, "category"],
             "handedness": detail.at[k, "handedness"],
             **({f"{c}_videos": int(counts.at[k, c]) for c in ("train", "val", "test")} if args.subset == "include50"
                else {c: int(counts.at[k, c]) for c in counts.columns})}
            for k in picked
        ],
    }
    OUT.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(pd.DataFrame(result["signs"]).to_string(index=False))
    print(f"\n{detail.handedness.value_counts().to_dict()} | saved {OUT}")


if __name__ == "__main__":
    main()
