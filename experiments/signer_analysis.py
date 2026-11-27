"""Per-signer error analysis of the signer-independent CV (INCLUDE-50).

Why: accuracy varies from ~50% to 100% across unseen signers. Before blaming the signer, rule out
the easy explanations. For every signer this reports:
  * accuracy (mean of GRU and Transformer, each clip tested once per model)
  * sign difficulty control: accuracy on the SAME signs when performed by OTHER signers.
    gap = signer accuracy - that control. A large negative gap means the signer, not the signs,
    is hard.
  * hand-detection rates (MediaPipe), recording session (.MP4 = darker session),
    share of one-handed signs, and which hand is active in one-handed clips (pose wrists,
    same rule as src/data/handedness.py), to test the left-handed hypothesis
  * the most frequent wrong prediction, to spot systematic confusions

Usage:  python experiments/signer_analysis.py
Writes: experiments/signer_analysis_include50.csv (per signer) and
        experiments/signer_analysis_include50.json (correlations, per-sign detail for the worst signers)
Needs the fold runs from experiments/signer_cv.py.
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.data.handedness import hand_activity  # noqa: E402

SUBSET, MODELS, WORST = "include50", ("gru", "transformer"), 5
LANDMARKS = ROOT / "data" / "landmarks" / "include"


def main() -> None:
    folds = pd.read_csv(ROOT / "experiments" / f"signer_folds_{SUBSET}.csv")
    k = folds.fold.nunique()
    meta = pd.read_csv(LANDMARKS / "metadata.csv")
    d = folds.merge(meta[["video_path", "landmarks_path", "width", "height", "num_frames",
                          "detected_left_hand", "detected_right_hand"]], on="video_path")
    d["session"] = np.where(d.video_path.str.upper().str.endswith(".MP4"), "MP4", "MOV")
    hand = pd.read_csv(ROOT / "experiments" / f"handedness_{SUBSET}.csv").set_index("label_key").handedness
    d["handedness"] = d.label_key.map(hand)

    wrong: dict[str, dict[str, str]] = {m: {} for m in MODELS}
    for m in MODELS:
        for f in range(k):
            ev = json.loads((ROOT / "experiments" / f"{m}_{SUBSET}_si_f{f}" / "eval_test.json").read_text(encoding="utf-8"))
            wrong[m].update({e["video"]: e["pred"] for e in ev["errors"]})
    for m in MODELS:
        d[f"ok_{m}"] = ~d.video_path.isin(wrong[m])
    d["acc"] = d[[f"ok_{m}" for m in MODELS]].mean(axis=1)

    # Sign difficulty control: same sign, other signers.
    sums = d.groupby("label_key").acc.agg(["sum", "size"])
    own = d.groupby(["label_key", "signer"]).acc.agg(["sum", "size"])
    d["same_signs_other_signers"] = [
        (sums.loc[s, "sum"] - own.loc[(s, p), "sum"]) / (sums.loc[s, "size"] - own.loc[(s, p), "size"])
        for s, p in zip(d.label_key, d.signer)
    ]

    # Active hand in one-handed clips (left-handed signing would show up here).
    def active(r) -> str:
        a = hand_activity(np.load(LANDMARKS / r.landmarks_path), r.width, r.height)
        return "left" if a.left_active_fraction > a.right_active_fraction else "right"
    d["active_hand"] = [active(r) if r.handedness == "one" else "" for r in d.itertuples()]

    def top_confusion(g: pd.DataFrame) -> str:
        c = Counter(f"{t}->{wrong[m][v]}" for m in MODELS for v, t in zip(g.video_path, g.label_key) if v in wrong[m])
        return "; ".join(f"{p} ({n})" for p, n in c.most_common(2))

    per = d.groupby("signer").apply(lambda g: pd.Series({
        "fold": int(g.fold.iloc[0]), "clips": len(g), "signs": g.label_key.nunique(),
        "acc": g.acc.mean(), **{f"acc_{m}": g[f"ok_{m}"].mean() for m in MODELS},
        "same_signs_other_signers": g.same_signs_other_signers.mean(),
        "detect_right_hand": g.detected_right_hand.mean(), "detect_left_hand": g.detected_left_hand.mean(),
        "mp4_share": (g.session == "MP4").mean(), "one_handed_share": (g.handedness == "one").mean(),
        "left_active_one_handed": (g.active_hand == "left").sum() / max(1, (g.handedness == "one").sum()),
        "median_frames": g.num_frames.median(), "top_errors (true->pred, count over 2 models)": top_confusion(g),
    }), include_groups=False)
    per["gap"] = per.acc - per.same_signs_other_signers
    per = per.sort_values("acc")
    per.round(3).to_csv(ROOT / "experiments" / f"signer_analysis_{SUBSET}.csv")

    cols = ["detect_right_hand", "detect_left_hand", "mp4_share", "one_handed_share", "median_frames",
            "same_signs_other_signers", "gap"]
    worst = per.index[:WORST]
    detail = {s: d[d.signer == s].groupby("label_key").agg(
        clips=("acc", "size"), acc=("acc", "mean"), other_signers=("same_signs_other_signers", "first"),
        detect_right_hand=("detected_right_hand", "mean")).round(3).to_dict("index") for s in worst}
    out = {
        "spearman_with_signer_accuracy": per[cols].corrwith(per.acc, method="spearman").round(3).to_dict(),
        "one_handed_clips_by_active_hand": d[d.handedness == "one"].active_hand.value_counts().to_dict(),
        "overall": {"acc": round(d.acc.mean(), 4), "detect_right_hand": round(d.detected_right_hand.mean(), 4),
                    "median_frames": float(d.num_frames.median())},
        "sign_acc_all_signers": d.groupby("label_key").acc.mean().round(3).sort_values().head(5).to_dict(),
        "worst_signers_per_sign": detail,
    }
    (ROOT / "experiments" / f"signer_analysis_{SUBSET}.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    pd.set_option("display.width", 250)
    print(per.drop(columns=[c for c in per.columns if c.startswith("top_errors")]).round(2).head(8).to_string())
    print(json.dumps({k: out[k] for k in ("spearman_with_signer_accuracy", "one_handed_clips_by_active_hand",
                                          "overall", "sign_acc_all_signers")}, indent=2))
    for s in worst:
        print(s, per.loc[s, "top_errors (true->pred, count over 2 models)"])


if __name__ == "__main__":
    main()
