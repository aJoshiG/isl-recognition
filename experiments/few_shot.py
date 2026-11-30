"""Few-shot evaluation (roadmap step 2): enrol NEW signs from k clips, scratch vs ASL-pretrained.

Usage:  python experiments/few_shot.py            # every fold with both openset_<arm>_f<k> runs

Protocol (src/few_shot.py has the episode rules):
* Encoders: the ``openset_*`` models (experiments/openset_runs.py), trained WITHOUT the 40 frozen
  held-out signs. The held-out signs are the "new" signs; no model has seen any of their clips.
* Query signers: for the fold-k model, only the signers of fold k, whom that model has never
  seen. So every query is an unseen sign from an unseen signer. Cross-signer enrolment clips come
  from any other signer (they too are clips of signs the model never saw).
* Episodes: 20 random draws per (query signer, k, setting), N-way over all held-out signs that
  qualify for that signer. The same draws are used for both encoders (paired comparison).
* Accuracy is pooled over all queries. 95% CIs come from a bootstrap over QUERY SIGNERS, the main
  source of variation (episodes of one signer are not independent).

Writes experiments/few_shot_results.json and assets/few_shot.png.
"""

from __future__ import annotations

import json
import sys
import zlib
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.data.datasets.include import load_include  # noqa: E402
from src.evaluate import load_checkpoint  # noqa: E402
from src.few_shot import classify, make_episodes  # noqa: E402
from src.open_set import run_model  # noqa: E402
from src.utils import get_device, load_config  # noqa: E402

ARMS = {"scratch": "From scratch", "asl": "ASL-pretrained"}
COLORS = {"scratch": "#f47230", "asl": "#257de0"}  # validated pair (dataviz validator)
SETTINGS = [("matched", 1), ("matched", 3), ("cross", 1), ("cross", 3), ("cross", 5)]
N_EPISODES = 20
N_BOOT = 2000
SEED = 42


def bootstrap(correct: dict[str, np.ndarray], rng: np.random.Generator) -> tuple[float, float]:
    """95% CI of pooled accuracy, resampling query signers. ``correct``: signer -> bool array."""
    signers = list(correct)
    sums = np.array([correct[s].sum() for s in signers], dtype=float)
    ns = np.array([len(correct[s]) for s in signers], dtype=float)
    idx = rng.integers(0, len(signers), size=(N_BOOT, len(signers)))
    acc = sums[idx].sum(1) / ns[idx].sum(1)
    return float(np.percentile(acc, 2.5)), float(np.percentile(acc, 97.5))


def main() -> None:
    cfg = load_config("data")
    device = get_device()
    holdout = cfg["splits"]["fewshot_holdout"]["include"]["signs"]
    folds_df = pd.read_csv(ROOT / "experiments" / "signer_folds_include.csv").set_index("video_path")
    records = load_include("include", "all", holdout)
    clips = pd.DataFrame({"sign": [holdout[r.label] for r in records],
                          "signer": [folds_df.at[r.video_path, "signer"] for r in records],
                          "fold": [int(folds_df.at[r.video_path, "fold"]) for r in records]})
    folds = [f for f in range(5) if all((ROOT / "checkpoints" / f"openset_{a}_f{f}" / "best.pt").exists() for a in ARMS)]
    if not folds:
        sys.exit("no fold has both openset_scratch_f<k> and openset_asl_f<k>; run experiments/openset_runs.py")
    print(f"{len(holdout)} held-out signs, {len(clips)} clips, {clips.signer.nunique()} signers; folds {folds}")

    # Embeddings of every held-out clip under every fold's two encoders.
    emb = {}
    for f in folds:
        for arm in ARMS:
            model, pre, ckpt = load_checkpoint(f"openset_{arm}_f{f}", device)
            assert set(holdout) <= set(ckpt["excluded_signs"]), "encoder saw the held-out signs"
            emb[(arm, f)] = run_model(model, pre, records, device).embedding

    # correct[(setting, k, arm, enrol)][signer] -> bool array over all that signer's queries
    correct: dict = {}
    meta: dict = {}
    for f in folds:
        for signer in sorted(clips.signer[clips.fold == f].unique()):
            for setting, k in SETTINGS:
                rng = np.random.default_rng([SEED, zlib.crc32(f"{signer}-{setting}-{k}".encode())])
                eps = make_episodes(clips[["sign", "signer"]], signer, k, setting, N_EPISODES, rng)
                if not eps:
                    continue
                m = meta.setdefault((setting, k), {"episodes": 0, "queries": 0, "ways": [], "signers": 0})
                m["episodes"] += len(eps)
                m["queries"] += sum(len(e.queries) for e in eps)
                m["ways"] += [len(ep.classes) for ep in eps]
                m["signers"] += 1
                for arm in ARMS:
                    for enrol in (["same", "cross"] if setting == "matched" else ["cross"]):
                        res = np.concatenate([classify(emb[(arm, f)], e, enrol) for e in eps])
                        correct.setdefault((setting, k, arm, enrol), {})[signer] = res

    rng = np.random.default_rng(SEED)
    rows = []
    for (setting, k), m in meta.items():
        for enrol in (["same", "cross"] if setting == "matched" else ["cross"]):
            row = {"setting": setting, "k": k, "enrol": f"{enrol}-signer", "episodes": m["episodes"],
                   "queries_per_arm": m["queries"], "query_signers": m["signers"],
                   "mean_way": round(float(np.mean(m["ways"])), 1),
                   "chance": round(float(np.mean([1 / w for w in m["ways"]])), 4)}
            per = {}
            for arm in ARMS:
                c = correct[(setting, k, arm, enrol)]
                acc = float(np.concatenate(list(c.values())).mean())
                lo, hi = bootstrap(c, rng)
                row[arm] = {"accuracy": round(acc, 4), "ci95": [round(lo, 4), round(hi, 4)]}
                per[arm] = c
            # Paired difference, bootstrapped over the same signers.
            signers = list(per["asl"])
            d_sum = np.array([per["asl"][s].sum() - per["scratch"][s].sum() for s in signers], dtype=float)
            n = np.array([len(per["asl"][s]) for s in signers], dtype=float)
            idx = rng.integers(0, len(signers), size=(N_BOOT, len(signers)))
            boot = d_sum[idx].sum(1) / n[idx].sum(1)
            row["gain"] = round(row["asl"]["accuracy"] - row["scratch"]["accuracy"], 4)
            row["gain_ci95"] = [round(float(np.percentile(boot, 2.5)), 4), round(float(np.percentile(boot, 97.5)), 4)]
            rows.append(row)
            print(f"{setting:7s} k={k} {enrol:5s}-signer | {m['signers']:2d} signers, {row['mean_way']:4.1f}-way | "
                  f"scratch {row['scratch']['accuracy']:.3f} | ASL {row['asl']['accuracy']:.3f} | "
                  f"gain {row['gain']:+.3f} [{row['gain_ci95'][0]:+.3f}, {row['gain_ci95'][1]:+.3f}]")

    out = {"protocol": __doc__.split("Writes")[0].strip(), "folds": folds, "held_out_signs": holdout,
           "episodes_per_signer_setting": N_EPISODES, "rows": rows}
    (ROOT / "experiments" / "few_shot_results.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print("-> experiments/few_shot_results.json")

    fig, ax = plt.subplots(figsize=(6.4, 4.4))
    for arm in ARMS:
        for enrol, ls, marker, setting in (("cross-signer", "-", "o", "cross"), ("same-signer", "--", "s", "matched")):
            pts = sorted((r["k"], r[arm]["accuracy"], *r[arm]["ci95"]) for r in rows
                         if r["setting"] == setting and r["enrol"] == enrol)
            if not pts:
                continue
            ks, acc, lo, hi = (np.array(v) for v in zip(*pts))
            ax.fill_between(ks, lo * 100, hi * 100, color=COLORS[arm], alpha=0.12, linewidth=0)
            ax.plot(ks, acc * 100, ls, marker=marker, color=COLORS[arm], linewidth=2, markersize=8,
                    markeredgecolor="white", markeredgewidth=2, label=f"{ARMS[arm]}, {enrol}")
    ax.set_xticks([1, 3, 5])
    ax.set_xlabel("enrolment clips per new sign (k)")
    ax.set_ylabel("accuracy on new signs, unseen signers (%)")
    ax.set_ylim(0, 100)
    ax.grid(axis="y", color="#e6e6e6", linewidth=0.8)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    way = np.mean([r["mean_way"] for r in rows if r["setting"] == "cross"])
    ax.set_title(f"Few-shot prototypes for {len(holdout)} signs never seen in training (~{way:.0f}-way; "
                 f"{len(folds)} fold{'s' if len(folds) > 1 else ''})\nbands: 95% CI, bootstrap over query signers",
                 fontsize=9, loc="left")
    ax.legend(frameon=False, fontsize=8, loc="lower right", handlelength=3.5)
    fig.tight_layout()
    fig.savefig(ROOT / "assets" / "few_shot.png", dpi=150)
    print("-> assets/few_shot.png")


if __name__ == "__main__":
    main()
