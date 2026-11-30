"""Figure for the README: accuracy vs camera frame rate (experiments/robustness_results.json).

Usage:  python experiments/plot_robustness.py   -> assets/robustness_fps.png
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
SERIES = [("demo", "Resampled to 25 fps (what the demo does)", "#257de0", "o"),
          ("direct", "Fed at the camera's own rate", "#f47230", "s")]


def main() -> None:
    res = json.loads((ROOT / "experiments" / "robustness_results.json").read_text(encoding="utf-8"))
    cond = res["conditions"]
    fps = [25, 20, 15, 12.5, 10, 7.5]
    fig, ax = plt.subplots(figsize=(7.2, 4.2), dpi=150)
    for key, label, color, marker in SERIES:
        ys = [100 * cond["clean"]["top1"]] + [100 * cond[f"{f:g} fps, {'demo (interpolated to 25)' if key == 'demo' else 'direct'}"]["top1"]
                                              for f in fps[1:]]
        ax.plot(fps, ys, color=color, lw=2, marker=marker, ms=7, mec="white", mew=1.5, label=label, zorder=3)
        ax.annotate(f"{ys[-1]:.1f}%", (fps[-1], ys[-1]), xytext=(9, 0), textcoords="offset points",
                    ha="left", va="center", fontsize=9, color=INK)
    ax.annotate(f"{100 * cond['clean']['top1']:.1f}% at 25 fps (INCLUDE)", (25, 100 * cond["clean"]["top1"]),
                xytext=(4, 9), textcoords="offset points", ha="left", fontsize=9, color=INK)
    ax.set_xlim(26, 5.2)  # high frame rate on the left: the line shows what happens as the camera gets slower
    ax.set_ylim(0, 100)
    ax.set_xticks(fps, [f"{f:g}" for f in fps])
    ax.set_xlabel("Camera frame rate (fps)", color=INK2)
    ax.set_ylabel("Top-1 accuracy, unseen signers (%)", color=INK2)
    ax.set_title("Lower frame rates: resampling to 25 fps keeps accuracy", loc="left", color=INK, fontsize=11)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
    ax.tick_params(colors=INK2, labelsize=9)
    ax.legend(loc="lower left", frameon=False, fontsize=9, labelcolor=INK2)
    fig.text(0.01, 0.005, f"{res['clips']:,} clips, 5 signer folds (democv). Source: experiments/robustness_results.json",
             fontsize=7.5, color=INK2)
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    out = ROOT / "assets" / "robustness_fps.png"
    fig.savefig(out, facecolor="white")
    print(f"-> {out}")


if __name__ == "__main__":
    main()
