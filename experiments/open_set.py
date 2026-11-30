"""Open-set evaluation (roadmap step 1): "no sign" class + rejection threshold, tuned on validation.

Usage:  python experiments/open_set.py            # every finished openset_* and democv_* run

Inputs per fold k (runs from experiments/openset_runs.py):
* known signs: the classes the model was trained on. Thresholds are set on the VALIDATION
  fold's known-sign clips only (keep ``target_known_accept`` = 95% of them); the test fold's
  known-sign clips measure what that threshold does to real use.
* unknown signs (``openset_*`` runs only): the 40 frozen held-out signs, test-fold signers.
  The model has never seen these signs. A good open-set model rejects them.
* no sign: built from every test-fold clip exactly like the training samples
  (configs/data.yaml open_set.no_sign): rest-only segments, and transitions (rest + the start or
  end of a sign, or a fragment of one). The model should answer "no sign" (or reject).
  These are clip-level checks; the realistic sliding-window test is experiments/stream_eval.py.

Decision rule: predict the argmax class. If it is "no sign", answer "no sign". Otherwise answer
the sign if its rejection score is >= the threshold, else answer "unknown".

Writes experiments/open_set_results.json and assets/open_set_tradeoff.png (pooled over folds).
"""

from __future__ import annotations

import json
import sys
from dataclasses import replace
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import binomtest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.data.datasets.include import load_include, no_sign_records  # noqa: E402
from src.evaluate import load_checkpoint  # noqa: E402
from src.open_set import SCORES, auroc, calibrate, run_model, scores  # noqa: E402
from src.utils import get_device, load_config  # noqa: E402

FOLDS = range(5)
GROUPS = {"openset_scratch": "From scratch", "openset_asl": "ASL-pretrained", "democv": "Demo recipe (ASL, all signs)",
          "openset_idleonly_scratch": "From scratch, rest-only no-sign (fold 0)",
          "openset_idleonly_asl": "ASL-pretrained, rest-only no-sign (fold 0)"}
NO_SIGN_PARTS = {"test_rest": ("idle_before", "idle_after"), "test_transition": ("onset", "offset", "fragment")}
COLORS = {"openset_scratch": "#f47230", "openset_asl": "#257de0"}  # validated pair (dataviz validator)


def evaluate_run(run: str, device, cfg: dict) -> dict:
    """Per-clip arrays for one fold's model (val known, test known, test unknown, test no-sign)."""
    model, pre, ckpt = load_checkpoint(run, device)
    labels, fold = ckpt["labels"], ckpt["fold"]
    if cfg["open_set"]["no_sign"]["label"] not in labels:
        raise ValueError(f"{run} has no no-sign class")
    cal = calibrate(model, pre, ckpt, device, cfg)
    ns, sign_classes, cent = cal.no_sign, cal.sign_classes, cal.centroids
    parts = {"val_known": load_include("include", "val", labels, fold),
             "test_known": load_include("include", "test", labels, fold)}
    holdout = cfg["splits"]["fewshot_holdout"]["include"]["signs"]
    if set(holdout) <= set(ckpt["excluded_signs"]):  # trained without them: they are unknown signs
        unknown = load_include("include", "test", holdout, fold)
        parts["test_unknown"] = [replace(r, label=-1) for r in unknown]
    else:
        unknown = []
    ns_recs, ns_kinds = no_sign_records(parts["test_known"] + unknown, ns, cfg["open_set"]["no_sign"],
                                        ckpt["preprocessing"], n=None, seed=0)
    for part, kinds in NO_SIGN_PARTS.items():
        parts[part] = [r for r, k in zip(ns_recs, ns_kinds) if k in kinds]
    out = {}
    for name, recs in parts.items():
        o = run_model(model, pre, recs, device)
        out[name] = {"label": o.labels, "pred": o.logits.argmax(1), **scores(o, cent, sign_classes)}
    out["thresholds"] = cal.thresholds
    out["ns"], out["best_epoch"] = ns, ckpt["epoch"]
    return out


def pooled_metrics(runs: list[dict]) -> dict:
    """Metrics at each fold's own validation threshold, pooled over folds."""
    cat = lambda part, key: np.concatenate([r[part][key] for r in runs if part in r])  # noqa: E731
    ns_of = lambda part: np.concatenate([np.full(len(r[part]["pred"]), r["ns"]) for r in runs if part in r])  # noqa: E731
    res: dict = {}
    k_pred, k_lab, k_ns = cat("test_known", "pred"), cat("test_known", "label"), ns_of("test_known")
    res["known"] = {"n": int(len(k_lab)), "closed_set_top1": round(float((k_pred == k_lab).mean()), 4),
                    "predicted_no_sign": round(float((k_pred == k_ns).mean()), 4)}
    has_unknown = any("test_unknown" in r for r in runs)
    for s in SCORES:
        thr_k = np.concatenate([np.full(len(r["test_known"]["pred"]), r["thresholds"][s]) for r in runs])
        acc_k = (k_pred != k_ns) & (cat("test_known", s) >= thr_k)
        m = {"known_accept": float(acc_k.mean()), "known_open_accuracy": float((acc_k & (k_pred == k_lab)).mean()),
             "accuracy_of_accepted": float((k_pred == k_lab)[acc_k].mean())}
        thr_v = np.concatenate([np.full(len(r["val_known"]["pred"]), r["thresholds"][s]) for r in runs])
        v_ns = ns_of("val_known")
        m["val_known_accept"] = float(((cat("val_known", "pred") != v_ns) & (cat("val_known", s) >= thr_v)).mean())
        if has_unknown:
            u_pred, u_ns = cat("test_unknown", "pred"), ns_of("test_unknown")
            thr_u = np.concatenate([np.full(len(r["test_unknown"]["pred"]), r["thresholds"][s]) for r in runs])
            rej_u = (u_pred == u_ns) | (cat("test_unknown", s) < thr_u)
            m["unknown_reject"] = float(rej_u.mean())
            m["unknown_answered_no_sign"] = float((u_pred == u_ns).mean())
            m["auroc_known_vs_unknown"] = auroc(cat("test_known", s), cat("test_unknown", s))
            m["n_unknown"] = int(len(u_pred))
        for part, short in (("test_rest", "rest"), ("test_transition", "transition")):
            n_pred, n_ns = cat(part, "pred"), ns_of(part)
            thr_n = np.concatenate([np.full(len(r[part]["pred"]), r["thresholds"][s]) for r in runs])
            m[f"{short}_answered_no_sign"] = float((n_pred == n_ns).mean())
            m[f"{short}_answered_as_sign"] = float(((n_pred != n_ns) & (cat(part, s) >= thr_n)).mean())
            m[f"n_{short}"] = int(len(n_pred))
        m["thresholds_per_fold"] = [round(r["thresholds"][s], 4) for r in runs]
        res[s] = {k: (round(v, 4) if isinstance(v, float) else v) for k, v in m.items()}
    res["best_epochs"] = [int(r["best_epoch"]) for r in runs]
    return res


def tradeoff_curve(runs: list[dict], s: str) -> tuple[np.ndarray, np.ndarray]:
    """(known accept, unknown reject) for a shared threshold sweep over the pooled test scores."""
    k_s = np.concatenate([np.where(r["test_known"]["pred"] == r["ns"], -np.inf, r["test_known"][s]) for r in runs])
    u_s = np.concatenate([np.where(r["test_unknown"]["pred"] == r["ns"], -np.inf, r["test_unknown"][s]) for r in runs])
    grid = np.quantile(np.concatenate([k_s[np.isfinite(k_s)], u_s[np.isfinite(u_s)]]), np.linspace(0, 1, 401))
    return np.array([(k_s >= t).mean() for t in grid]), np.array([(u_s < t).mean() for t in grid])


def main() -> None:
    cfg = load_config("data")
    device = get_device()
    results: dict = {"protocol": __doc__.split("Writes")[0].strip(), "target_known_accept":
                     cfg["open_set"]["rejection"]["target_known_accept"], "groups": {}}
    per_group: dict[str, list[dict]] = {}
    for group in GROUPS:
        runs = []
        for f in FOLDS:
            run = f"{group}_f{f}"
            if (ROOT / "experiments" / run / "eval_test.json").exists():
                print(f"evaluating {run}", flush=True)
                runs.append(evaluate_run(run, device, cfg))
        if not runs:
            continue
        per_group[group] = runs
        results["groups"][group] = {"folds": len(runs), **pooled_metrics(runs)}
        g = results["groups"][group]
        print(f"{group} ({len(runs)} folds): closed-set top-1 {g['known']['closed_set_top1']:.3f}")
        for s in SCORES:
            m = g[s]
            print(f"  {s:16s} known accept {m['known_accept']:.3f} (val {m['val_known_accept']:.3f}) | "
                  f"accepted acc {m['accuracy_of_accepted']:.3f} | "
                  + (f"unknown reject {m['unknown_reject']:.3f}, AUROC {m['auroc_known_vs_unknown']:.3f} | "
                     if "unknown_reject" in m else "")
                  + f"as sign: rest {m['rest_answered_as_sign']:.3f}, transitions {m['transition_answered_as_sign']:.3f}")

    # Paired comparison of the two encoders on the same unknown clips (same folds only).
    if "openset_scratch" in per_group and "openset_asl" in per_group and \
            len(per_group["openset_scratch"]) == len(per_group["openset_asl"]):
        comp = {}
        for s in SCORES:
            rej = {}
            for g in ("openset_scratch", "openset_asl"):
                rej[g] = np.concatenate([(r["test_unknown"]["pred"] == r["ns"]) |
                                         (r["test_unknown"][s] < r["thresholds"][s]) for r in per_group[g]])
            only_s, only_a = int((rej["openset_scratch"] & ~rej["openset_asl"]).sum()), \
                int((~rej["openset_scratch"] & rej["openset_asl"]).sum())
            comp[s] = {"only_scratch_rejects": only_s, "only_asl_rejects": only_a,
                       "mcnemar_p": float(f"{binomtest(only_s, only_s + only_a, 0.5).pvalue:.3g}") if only_s + only_a else 1.0}
        results["unknown_reject_scratch_vs_asl"] = comp

    if "democv" in per_group:
        thr = {s: float(np.median([r["thresholds"][s] for r in per_group["democv"]])) for s in SCORES}
        epochs = [int(r["best_epoch"]) for r in per_group["democv"]]
        results["demo_calibration"] = {"thresholds_median_over_folds": {s: round(v, 4) for s, v in thr.items()},
                                       "best_epochs": epochs, "median_best_epoch": int(np.median(epochs)),
                                       "folds": len(epochs)}
        print("demo calibration:", results["demo_calibration"])

    out = ROOT / "experiments" / "open_set_results.json"
    out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"-> {out}")

    curves = {g: runs for g, runs in per_group.items() if g in COLORS and all("test_unknown" in r for r in runs)}
    if curves:
        fig, ax = plt.subplots(figsize=(6.4, 5))
        for g, runs in curves.items():
            for s, ls, marker in (("max_softmax", "-", "o"), ("centroid_cosine", "--", "s")):
                ka, ur = tradeoff_curve(runs, s)
                ax.plot(ka * 100, ur * 100, ls, color=COLORS[g], linewidth=2,
                        label=f"{GROUPS[g]}, {s.replace('_', ' ')}")
                m = results["groups"][g][s]
                ax.plot(m["known_accept"] * 100, m["unknown_reject"] * 100, marker, color=COLORS[g], markersize=8,
                        markeredgecolor="white", markeredgewidth=2)
        ax.set_xlabel("known signs accepted (%)")
        ax.set_ylabel("unknown signs rejected (%)")
        ax.set_xlim(50, 100)
        ax.set_ylim(0, 100)
        ax.grid(color="#e6e6e6", linewidth=0.8)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        n = len(next(iter(curves.values())))
        ax.set_title(f"Open-set trade-off: 40 unseen signs, unseen signers ({n} fold{'s' if n > 1 else ''})\n"
                     "markers = threshold chosen on validation (95% of known val clips kept)", fontsize=9, loc="left")
        ax.legend(frameon=False, fontsize=8, loc="lower left", handlelength=3.5)
        fig.tight_layout()
        fig.savefig(ROOT / "assets" / "open_set_tradeoff.png", dpi=150)
        print("-> assets/open_set_tradeoff.png")


if __name__ == "__main__":
    main()
