"""Summarise the transfer experiment (experiments/transfer.py): table, plot, breakdowns.

Usage:  python experiments/transfer_report.py

Reads every finished run's eval_test.json and writes:
  experiments/transfer_results.json   all numbers (per seed, per arm, gains, McNemar, breakdowns)
  experiments/transfer_results.md     the README table
  assets/transfer_curve.png           top-1 vs training clips per sign, both arms

How the numbers are built:
* For one (arm, k, seed), the 5 folds' test clips are pooled (every INCLUDE clip is tested
  exactly once, by a model that never saw its signer). Only complete cells (all folds) count.
* Mean ± std are over seeds. The gain is paired: ASL minus scratch with the same seed, i.e. on the
  same k-shot clips and the same test clips.
* McNemar (exact) per (k, seed): among the test clips exactly one arm gets wrong, is the split
  far from 50/50? Clips both get right or both get wrong carry no information about the difference.
* Breakdowns (one- vs two-handed sign, INCLUDE category) pool clips the same way and average
  over seeds. Handedness is the derived per-sign label (experiments/handedness_include.csv).
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import binomtest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments.transfer import run_name  # noqa: E402
from src.data.datasets.include import parse_include_path  # noqa: E402

ARMS = ("scratch", "asl")
SHOTS = ("1", "3", "5", "all")
FOLDS = range(5)
SEEDS_TRIED = range(0, 100)  # any seed that has runs; 42 is the main one
COLORS = {"scratch": "#f47230", "asl": "#257de0"}  # validated pair (dataviz validator, light surface)
NAMES = {"scratch": "From scratch", "asl": "ASL-pretrained"}


def load_cell(arm: str, k: str, seed: int) -> list[tuple[dict, dict]] | None:
    """(eval_test, train_summary) for every fold, or None if any fold is missing."""
    out = []
    for f in FOLDS:
        d = ROOT / "experiments" / run_name(arm, k, seed, f)
        if not (d / "eval_test.json").exists():
            return None
        out.append((json.loads((d / "eval_test.json").read_text(encoding="utf-8")),
                    json.loads((d / "train_summary.json").read_text(encoding="utf-8"))))
    return out


def pooled(cell: list[tuple[dict, dict]]) -> dict:
    n = sum(e["clips"] for e, _ in cell)
    c1 = sum(round(e["top1"] * e["clips"]) for e, _ in cell)
    c5 = sum(round(e["top5"] * e["clips"]) for e, _ in cell)
    signs_with_data = [t["train_clips"] for _, t in cell]
    return {"clips": n, "top1": c1 / n, "top5": c5 / n,
            "train_clips_per_sign": float(np.mean(signs_with_data)) / 260,  # 260 signs have clips
            "best_epoch_mean": float(np.mean([t["best_epoch"] for _, t in cell])),
            "train_minutes": float(sum(t["train_minutes"] for _, t in cell)),
            "folds_top1": [e["top1"] for e, _ in cell]}


def group_acc(cell: list[tuple[dict, dict]], key_of: dict[str, str]) -> dict[str, tuple[int, int]]:
    """Clip-pooled (correct, n) per group, from the per-class results."""
    acc: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    for e, _ in cell:
        for label, v in e["per_class"].items():
            g = key_of[label]
            acc[g][0] += round(v["top1"] * v["n"])
            acc[g][1] += v["n"]
    return {g: (c, n) for g, (c, n) in acc.items()}


def main() -> None:
    meta = pd.read_csv(ROOT / "data" / "landmarks" / "include" / "metadata.csv")
    category = {r.label_key: parse_include_path(r.video_path).category for r in meta.itertuples()}
    hand = pd.read_csv(ROOT / "experiments" / "handedness_include.csv").set_index("label_key").handedness.to_dict()

    cells: dict[tuple[str, str, int], list] = {}
    for arm in ARMS:
        for k in SHOTS:
            for s in SEEDS_TRIED:
                c = load_cell(arm, k, s)
                if c is not None:
                    cells[(arm, k, s)] = c
    if not cells:
        sys.exit("no complete (arm, k, seed) cell yet; run experiments/transfer.py first")

    result: dict = {"protocol": "full INCLUDE, 5 signer-independent folds pooled (test = unseen signers), "
                                "trim_idle on; mean ± std over seeds", "rows": []}
    lines = ["| Training clips per sign | From scratch | ASL-pretrained | Gain (points) | Seeds |",
             "|---|---|---|---|---|"]
    curve: dict[str, list] = {a: [] for a in ARMS}
    breakdown: dict = {"handedness": {}, "category": {}}
    for k in SHOTS:
        seeds = sorted(s for (a, kk, s) in cells if a == "scratch" and kk == k and ("asl", k, s) in cells)
        if not seeds:
            continue
        per = {a: [pooled(cells[(a, k, s)]) for s in seeds] for a in ARMS}
        row: dict = {"shots": k, "seeds": seeds}
        for a in ARMS:
            t1 = np.array([p["top1"] for p in per[a]])
            row[a] = {"top1_mean": round(float(t1.mean()), 4),
                      "top1_std": round(float(t1.std(ddof=1)), 4) if len(t1) > 1 else None,
                      "top5_mean": round(float(np.mean([p["top5"] for p in per[a]])), 4),
                      "per_seed": [{"seed": s, **{kk: (round(v, 4) if isinstance(v, float) else v)
                                                  for kk, v in p.items()}} for s, p in zip(seeds, per[a])]}
            x = float(np.mean([p["train_clips_per_sign"] for p in per[a]]))
            curve[a].append((x, t1.mean(), t1.std(ddof=1) if len(t1) > 1 else 0.0, k))
        gains = np.array([q["top1"] - p["top1"] for p, q in zip(per["scratch"], per["asl"])])
        row["gain_top1_mean"] = round(float(gains.mean()), 4)
        row["gain_top1_per_seed"] = [round(float(g), 4) for g in gains]
        row["mcnemar"] = []
        for s in seeds:
            wrong = {a: {err["video"] for e, _ in cells[(a, k, s)] for err in e["errors"]} for a in ARMS}
            only_s, only_a = len(wrong["scratch"] - wrong["asl"]), len(wrong["asl"] - wrong["scratch"])
            row["mcnemar"].append({"seed": s, "only_scratch_wrong": only_s, "only_asl_wrong": only_a,
                                   # 3 significant digits, not fixed decimals: p is often < 1e-6
                                   "p_exact": float(f"{binomtest(only_s, only_s + only_a, 0.5).pvalue:.3g}")
                                   if only_s + only_a else 1.0})
        result["rows"].append(row)

        for name, key_of in (("handedness", hand), ("category", category)):
            groups: dict[str, dict] = {}
            for a in ARMS:
                for s in seeds:
                    for g, (c, n) in group_acc(cells[(a, k, s)], key_of).items():
                        groups.setdefault(g, {"n": n, "scratch": [], "asl": []})[a].append(c / n)
            breakdown[name][k] = {g: {"n": v["n"], "scratch": round(float(np.mean(v["scratch"])), 4),
                                      "asl": round(float(np.mean(v["asl"])), 4),
                                      "gain": round(float(np.mean(v["asl"]) - np.mean(v["scratch"])), 4)}
                                  for g, v in sorted(groups.items())}

        def fmt(a: str) -> str:
            r = row[a]
            return f"{r['top1_mean']:.1%}" + (f" ± {r['top1_std']:.1%}" if r["top1_std"] is not None else "")
        x_label = "all" if k == "all" else k
        cps = np.mean([p["train_clips_per_sign"] for p in per["scratch"]])
        lines.append(f"| {x_label} ({cps:.1f}) | {fmt('scratch')} | {fmt('asl')} | "
                     f"{gains.mean() * 100:+.1f} | {len(seeds)} |")
    result["breakdown"] = breakdown

    (ROOT / "experiments" / "transfer_results.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    note = ("Top-1 on unseen signers (full INCLUDE, 261 signs, 5 signer folds pooled, 4,276 test clips). "
            "Mean ± std over seeds; gain = ASL-pretrained minus from scratch, paired by seed. "
            "In brackets: actual mean training clips per sign.\n\n")
    (ROOT / "experiments" / "transfer_results.md").write_text(note + "\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))

    fig, ax = plt.subplots(figsize=(7.5, 4.6))
    ends = {}
    for a, marker in (("scratch", "s"), ("asl", "o")):
        if not curve[a]:
            continue
        xs, ys, sd, ks = zip(*curve[a])
        ys_pct, sd_pct = np.array(ys) * 100, np.array(sd) * 100
        ax.fill_between(xs, ys_pct - sd_pct, ys_pct + sd_pct, color=COLORS[a], alpha=0.15, linewidth=0)
        ax.plot(xs, ys_pct, color=COLORS[a], linewidth=2, marker=marker, markersize=8,
                markeredgecolor="white", markeredgewidth=2, label=NAMES[a])
        ends[a] = (xs, ys_pct)
    if len(ends) == 2:
        # End labels pushed apart vertically (the two lines finish only ~2 points apart), and the
        # paired gain written above each pair of points.
        for a, dy in (("asl", 9), ("scratch", -9)):
            xs, ys_pct = ends[a]
            ax.annotate(f"{NAMES[a]} {ys_pct[-1]:.1f}%", (xs[-1], ys_pct[-1]), xytext=(12, dy),
                        textcoords="offset points", va="center", fontsize=9, color="#333333")
        pts = list(zip(ends["asl"][0], ends["scratch"][1], ends["asl"][1]))
        for i, (x, y_s, y_a) in enumerate(pts):
            last = i == len(pts) - 1  # the last gain sits left of the point, clear of the end labels
            ax.annotate(f"{y_a - y_s:+.1f}", (x, y_a), xytext=(-6 if last else 0, 11), textcoords="offset points",
                        ha="right" if last else "center", fontsize=9, color="#555555")
    ticks = [x for x, *_ in curve["scratch"]]
    ax.set_xticks(ticks, [("all\n" if k == "all" else "") + f"{x:.1f}" for x, _, _, k in curve["scratch"]])
    n_seeds = max(len(r["seeds"]) for r in result["rows"])
    ax.set_xlabel(f"training clips per sign   (numbers above points: gain in points; bands: ±1 std over {n_seeds} seeds)",
                  fontsize=9)
    ax.set_ylabel("top-1 on unseen signers (%)")
    ax.set_ylim(0, 100)
    ax.set_xlim(0.5, max(ticks) + 3.6)
    ax.grid(axis="y", color="#e6e6e6", linewidth=0.8)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color("#999999")
    ax.legend(frameon=False, loc="lower right")
    ax.set_title("Does ASL pretraining help ISL with little data? (INCLUDE, 261 signs)", fontsize=10, loc="left")
    fig.tight_layout()
    (ROOT / "assets").mkdir(exist_ok=True)
    fig.savefig(ROOT / "assets" / "transfer_curve.png", dpi=150)
    print("-> experiments/transfer_results.{json,md}, assets/transfer_curve.png")


if __name__ == "__main__":
    main()
