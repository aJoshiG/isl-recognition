"""Signer-independent cross-validation: train + evaluate each model on every fold, then aggregate.

Usage:  python experiments/signer_cv.py --models gru transformer [--subset include50]

Each run is a normal `src.train` / `src.evaluate` call named <model>_<subset>_si_f<k>, so its
outputs land in experiments/<run>/ like any other run. Folds already evaluated are skipped
(resumable). The summary (mean and std over folds, plus pooled accuracy over all clips) goes to
experiments/signer_cv_<subset>.json.

Why report both: the folds have different signers and sizes, so the per-fold spread shows how
much accuracy depends on WHO is signing; the pooled number weights every clip equally.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
from scipy.stats import binomtest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.evaluate import wilson_ci  # noqa: E402
from src.utils import load_config  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--models", nargs="+", default=["gru", "transformer"])
    parser.add_argument("--subset", default="include50")
    parser.add_argument("--trim-idle", action="store_true",
                        help="train with idle-frame trimming; runs and summary get a _trim tag")
    args = parser.parse_args()
    k = load_config("data")["splits"]["signer_independent"][args.subset]["num_folds"]

    tag = "_trim" if args.trim_idle else ""
    summary: dict = {"subset": args.subset, "num_folds": k, "trim_idle": args.trim_idle, "models": {}}
    wrong: dict[str, set[str]] = {}
    for model in args.models:
        folds, errors = [], set()
        for f in range(k):
            run = f"{model}_{args.subset}{tag}_si_f{f}"
            result = ROOT / "experiments" / run / "eval_test.json"
            if not result.exists():
                train_cmd = ["-m", "src.train", "--model", model, "--subset", args.subset, "--fold", str(f), "--run-name", run]
                for cmd in (train_cmd + (["--trim-idle"] if args.trim_idle else []),
                            ["-m", "src.evaluate", "--run", run, "--split", "test"]):
                    subprocess.run([sys.executable, *cmd], cwd=ROOT, check=True)
            ev = json.loads(result.read_text(encoding="utf-8"))
            tr = json.loads((ROOT / "experiments" / run / "train_summary.json").read_text(encoding="utf-8"))
            errors.update(e["video"] for e in ev["errors"])
            folds.append({"fold": f, "clips": ev["clips"], "top1": ev["top1"], "top5": ev["top5"],
                          "mean_per_class_top1": ev["mean_per_class_top1"], "best_val_top1": tr["best_val"]["top1"],
                          "best_epoch": tr["best_epoch"], "by_handedness": ev["by_handedness"],
                          "correct": round(ev["top1"] * ev["clips"])})
        top1 = np.array([x["top1"] for x in folds])
        n, c = sum(x["clips"] for x in folds), sum(x["correct"] for x in folds)
        summary["models"][model] = {
            "parameters": tr["parameters"],
            "top1_mean": round(float(top1.mean()), 4), "top1_std": round(float(top1.std(ddof=1)), 4),
            "top5_mean": round(float(np.mean([x["top5"] for x in folds])), 4),
            "pooled_top1": round(c / n, 4), "pooled_top1_95ci": wilson_ci(c, n), "pooled_clips": n,
            "folds": folds,
        }
        wrong[model] = errors
        m = summary["models"][model]
        print(f"{model}: top-1 {m['top1_mean']:.3f} ± {m['top1_std']:.3f} over {k} folds | pooled {m['pooled_top1']:.3f} "
              f"({n} clips) | per fold {[round(x, 3) for x in top1]}")
    if len(wrong) == 2:
        # Paired comparison on the same clips: exact McNemar test over the clips that exactly
        # one model gets wrong (the clips both get right or both get wrong say nothing).
        (a, ea), (b, eb) = wrong.items()
        only_a, only_b = len(ea - eb), len(eb - ea)
        summary["mcnemar"] = {f"only_{a}_wrong": only_a, f"only_{b}_wrong": only_b,
                              "p_exact": round(binomtest(only_a, only_a + only_b, 0.5).pvalue, 4)}
        print(f"McNemar: only {a} wrong {only_a}, only {b} wrong {only_b}, p = {summary['mcnemar']['p_exact']}")
    out = ROOT / "experiments" / f"signer_cv_{args.subset}{tag}.json"
    out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"-> {out}")


if __name__ == "__main__":
    main()
