"""Does trimming idle frames help? Transformer, full-INCLUDE signer-independent 5-fold CV.

Compares the existing runs (transformer_include_si_f*) with the trimmed runs
(transformer_include_trim_si_f*, made by ``signer_cv.py --trim-idle``). Same folds, seed and
hyperparameters; the only difference is ``preprocessing.trim_idle``.

Reports:
* overall pooled top-1 and fold mean ± std for both, and the change;
* exact McNemar test on the SAME test clips (only clips that exactly one setting gets wrong count);
* per-sign change for the signs most at risk: signs made low on the body, whose
  active segment is the smallest share of the clip (skirt, dress, pant, fall).

Decision rule, fixed before the run (user's instruction): adopt trimming only if pooled
accuracy does not drop AND none of the at-risk signs gets clearly worse. "Clearly worse" =
it loses more than 2 of its test clips (each sign has ~15-20 test clips over the 5 folds, so
one or two clips is within run-to-run noise).

Usage:  python experiments/trim_ablation.py   # writes experiments/trim_ablation_include.json
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from scipy.stats import binomtest

ROOT = Path(__file__).resolve().parents[1]
AT_RISK = ["skirt", "dress", "pant", "fall"]
CLEARLY_WORSE_CLIPS = 2
K = 5


def load(tag: str) -> tuple[dict, set[str], dict[str, list[int]]]:
    """(per-fold results, wrong test videos, per-sign [correct, n]) pooled over folds."""
    folds, wrong, per_sign = [], set(), {}
    for f in range(K):
        ev = json.loads((ROOT / "experiments" / f"transformer_include{tag}_si_f{f}" / "eval_test.json")
                        .read_text(encoding="utf-8"))
        folds.append(ev["top1"])
        wrong |= {e["video"] for e in ev["errors"]}
        for sign, v in ev["per_class"].items():
            c, n = per_sign.setdefault(sign, [0, 0])
            per_sign[sign] = [c + round(v["top1"] * v["n"]), n + v["n"]]
    n = sum(v[1] for v in per_sign.values())
    c = sum(v[0] for v in per_sign.values())
    return {"fold_top1": folds, "top1_mean": float(np.mean(folds)), "top1_std": float(np.std(folds, ddof=1)),
            "pooled_top1": c / n, "clips": n}, wrong, per_sign


def main() -> None:
    base, wrong_b, sign_b = load("")
    trim, wrong_t, sign_t = load("_trim")
    if base["clips"] != trim["clips"]:
        raise RuntimeError("the two settings were evaluated on different clips")

    only_base, only_trim = len(wrong_b - wrong_t), len(wrong_t - wrong_b)
    p = binomtest(only_base, only_base + only_trim, 0.5).pvalue

    at_risk = {}
    for s in AT_RISK:
        (cb, n), (ct, _) = sign_b[s], sign_t[s]
        at_risk[s] = {"n": n, "correct_baseline": cb, "correct_trim": ct, "change_clips": ct - cb,
                      "top1_baseline": round(cb / n, 3), "top1_trim": round(ct / n, 3)}
    changes = sorted(((sign_t[s][0] - sign_b[s][0], s) for s in sign_b))

    overall_ok = trim["pooled_top1"] >= base["pooled_top1"]
    risk_ok = all(v["change_clips"] >= -CLEARLY_WORSE_CLIPS for v in at_risk.values())
    result = {
        "baseline": base, "trim": trim,
        "pooled_change": round(trim["pooled_top1"] - base["pooled_top1"], 4),
        "mcnemar": {"only_baseline_wrong": only_base, "only_trim_wrong": only_trim, "p_exact": float(f"{p:.2g}")},
        "at_risk_signs": at_risk,
        "largest_losses": [{"sign": s, "change_clips": d, "n": sign_b[s][1]} for d, s in changes[:8]],
        "largest_gains": [{"sign": s, "change_clips": d, "n": sign_b[s][1]} for d, s in changes[::-1][:8]],
        "decision": {"overall_not_lower": overall_ok, "at_risk_not_clearly_worse": risk_ok,
                     "adopt_trimming": overall_ok and risk_ok,
                     "rule": f"pooled top-1 not lower AND no at-risk sign loses > {CLEARLY_WORSE_CLIPS} clips"},
    }
    out = ROOT / "experiments" / "trim_ablation_include.json"
    out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
