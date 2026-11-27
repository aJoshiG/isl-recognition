"""Make the signer-independent K-fold split for INCLUDE-50 and freeze it to a CSV.

Why: the official split puts the same signer, signing the same sign, in train and test
(185 of 192 INCLUDE-50 test clips). That measures recognition of *known* people. Here every
signer is in exactly one fold, so the test signers are never seen in training.

Units of assignment are "split groups": a signer, or several signers that might be the same
person (lookalike outfits from configs/data.yaml) kept together. Groups are assigned to folds by
a seeded random search that
  1. rejects any assignment where some sign has fewer than ``min_train_signers_per_sign``
     training signers in some fold (train = all folds except test k and val k+1), and
  2. among the rest, picks the one with the most even number of clips per fold.

Input:  data/signers/signers.csv (from scripts/cluster_signers.py apply), data/landmarks/include/metadata.csv
Output: experiments/signer_folds_include50.csv  (video_path, label_key, signer, group, fold)

Usage:  python scripts/make_signer_folds.py [--trials 20000]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.utils import REPO_ROOT, load_config  # noqa: E402

SUBSET = "include50"


def split_groups(df: pd.DataFrame, lookalikes: list[list[str]]) -> dict[str, str]:
    """Map each signer to a split group: signers linked by a lookalike outfit share one group."""
    parent = {s: s for s in df.signer.unique()}

    def find(s: str) -> str:
        while parent[s] != s:
            s = parent[s]
        return s

    outfit_signer = df.drop_duplicates("outfit").set_index("outfit").signer
    for outfits in lookalikes:
        missing = set(outfits) - set(outfit_signer.index)
        if missing:
            sys.exit(f"lookalike outfits not found: {sorted(missing)}")
        roots = [find(outfit_signer[o]) for o in outfits]
        for r in roots[1:]:
            parent[r] = roots[0]
    roots = {s: find(s) for s in parent}
    # Name groups G1, G2, ... by first appearance for readability.
    order = {r: f"G{k + 1}" for k, r in enumerate(dict.fromkeys(roots[s] for s in sorted(parent, key=lambda x: int(x[1:]))))}
    return {s: order[r] for s, r in roots.items()}


def train_signer_counts(sign_signers: dict[str, set[str]], group_fold: dict[str, int],
                        signer_group: dict[str, str], k: int) -> int:
    """Smallest number of training signers any sign has, over all folds."""
    worst = 10**9
    for test in range(k):
        held = {test, (test + 1) % k}
        for signers in sign_signers.values():
            n = sum(group_fold[signer_group[s]] not in held for s in signers)
            worst = min(worst, n)
    return worst


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--trials", type=int, default=20000)
    args = parser.parse_args()

    cfg = load_config("data")["splits"]["signer_independent"][SUBSET]
    k, min_train = cfg["num_folds"], cfg["min_train_signers_per_sign"]

    meta = pd.read_csv(REPO_ROOT / "data" / "landmarks" / "include" / "metadata.csv")
    meta = meta[meta[f"split_{SUBSET}"].notna()][["video_path", "label_key"]]
    signers = pd.read_csv(REPO_ROOT / "data" / "signers" / "signers.csv")
    df = meta.merge(signers, on="video_path", how="left")
    if df.signer.isna().any():
        sys.exit(f"{df.signer.isna().sum()} videos have no signer ID; run cluster_signers.py apply")

    signer_group = split_groups(df, cfg["lookalike_outfits"])
    df["group"] = df.signer.map(signer_group)
    group_sizes = df.group.value_counts()
    groups = sorted(group_sizes.index, key=lambda g: int(g[1:]))
    sign_signers = df.groupby("label_key").signer.apply(set).to_dict()

    rng = np.random.default_rng(cfg["seed"])
    best, best_score = None, None
    for _ in range(args.trials):
        # Greedy-ish random assignment: shuffle groups, put each into the currently smallest fold
        # (with random tie-breaks), which keeps folds balanced while exploring many partitions.
        order = rng.permutation(groups)
        sizes = np.zeros(k)
        assign: dict[str, int] = {}
        for g in order:
            candidates = np.flatnonzero(sizes == sizes.min()) if rng.random() < 0.7 else np.arange(k)
            f = int(rng.choice(candidates))
            assign[g] = f
            sizes[f] += group_sizes[g]
        if train_signer_counts(sign_signers, assign, signer_group, k) < min_train:
            continue
        score = sizes.max() - sizes.min()
        if best_score is None or score < best_score:
            best, best_score = assign, score
    if best is None:
        sys.exit("no valid assignment found; lower min_train_signers_per_sign or add trials")

    df["fold"] = df.group.map(best)
    out = REPO_ROOT / "experiments" / f"signer_folds_{SUBSET}.csv"
    df[["video_path", "label_key", "signer", "group", "fold"]].sort_values("video_path").to_csv(out, index=False)

    print(f"{df.signer.nunique()} signers in {len(groups)} split groups -> {k} folds -> {out}")
    print(f"worst-case training signers per sign: {train_signer_counts(sign_signers, best, signer_group, k)}")
    for f in range(k):
        test = df[df.fold == f]
        print(f"fold {f}: {len(test):3d} clips | {test.signer.nunique():2d} signers | {test.label_key.nunique():2d} signs")


if __name__ == "__main__":
    main()
