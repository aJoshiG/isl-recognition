"""Robustness of the demo recipe to mirroring, missing hands and lower frame rates (offline, INCLUDE).

Usage:  python experiments/robustness.py            # writes experiments/robustness_results.json
        python experiments/plot_robustness.py       # (figure for the README)

Models: the 5 ``democv_f<k>`` runs: exactly the demo recipe (ASL-pretrained, all signs, no-sign
class), each scored on its fold's TEST signers, who were never seen in training. Pooled over the 5
folds this is all 4,276 clips of 260 signs. Score: clip-level top-1 over all outputs (a "no sign"
answer counts as wrong), the same number as ``closed_set_top1`` in open_set_results.json (79.5%).

Every perturbation is applied to the RAW landmarks, before normalisation and idle trimming, i.e.
it imitates what MediaPipe would have produced, and the clip then goes through the unchanged
preprocessing:

* **mirror**: the clip seen in a mirror (x -> -x, left and right swapped in hands, pose and face).
  This is what a LEFT-HANDED signer looks like. The training augmentation flips clips with p = 0.5.
* **hand dropout, random frames**: each hand independently disappears in a fraction p of the frames
  where it was detected (detection flicker). p = 10%, 25%, 50%.
* **hand dropout, one gap**: each hand vanishes for one contiguous stretch of 25% / 50% of the clip
  (a hand leaving the frame or hidden behind the other).
* **one hand never detected**: the dominant hand (MediaPipe's ``right_hand`` in INCLUDE) or the
  non-dominant hand is removed from the whole clip. The pose wrist and elbow stay, as they would.
* **lower frame rate**: the 25 fps clip is re-sampled as a slower camera would see it (the
  nearest frame at each tick of the lower rate): 20, 15, 12.5, 10, 7.5 fps. Two ways to use it:
  - ``demo``: as the browser does: frames are linearly interpolated back onto the 25 fps grid
    (web/js/live.js resampleToGrid), and preprocessing runs at 25 fps;
  - ``direct``: the low-rate clip goes straight into preprocessing with its true fps (velocities
    are per second, so they stay comparable).

Random perturbations use 3 seeds; the table reports the mean and the range. Each perturbation is
compared with the clean result on the same clips with an exact McNemar test (seed 0).
Results are also split by one- vs two-handed signs (experiments/handedness_include.csv).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
import torch
from scipy.stats import binomtest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.data.augmentation import flip, flip_permutation  # noqa: E402
from src.data.datasets.include import load_include  # noqa: E402
from src.data.landmark_io import load_landmarks  # noqa: E402
from src.evaluate import load_checkpoint  # noqa: E402
from src.utils import get_device  # noqa: E402

RUNS = [f"democv_f{k}" for k in range(5)]
SEEDS = (0, 1, 2)
SOURCE_FPS = 25.0
BATCH = 512


# ---- perturbations: (selected raw points [T, L, 3], fps, rng) -> (points, fps) -------------------

def hand_slices(pre) -> dict[str, slice]:
    return {h: pre.layout.parts[h] for h in ("left_hand", "right_hand")}


def drop_random_frames(p: float):
    def f(pts, fps, rng, pre):
        out = pts.copy()
        for sl in hand_slices(pre).values():
            seen = ~np.isnan(out[:, sl.start, 0])
            drop = seen & (rng.random(len(out)) < p)
            out[drop, sl] = np.nan
        return out, fps
    return f


def drop_gap(fraction: float):
    def f(pts, fps, rng, pre):
        out = pts.copy()
        n = max(1, round(fraction * len(out)))
        for sl in hand_slices(pre).values():
            start = int(rng.integers(0, len(out) - n + 1))
            out[start:start + n, sl] = np.nan
        return out, fps
    return f


def drop_hand(name: str):
    def f(pts, fps, rng, pre):
        out = pts.copy()
        out[:, pre.layout.parts[name]] = np.nan
        return out, fps
    return f


def subsample(pts: np.ndarray, target_fps: float) -> tuple[np.ndarray, np.ndarray]:
    """Nearest source frame at each tick of the lower rate. Returns (frames, their times in s)."""
    duration = (len(pts) - 1) / SOURCE_FPS
    times = np.arange(0.0, duration + 1e-9, 1.0 / target_fps)
    idx = np.minimum(np.round(times * SOURCE_FPS).astype(int), len(pts) - 1)
    return pts[idx], idx / SOURCE_FPS


def to_grid(frames: np.ndarray, times: np.ndarray, grid_fps: float) -> np.ndarray:
    """Linear interpolation onto an even grid (Python twin of web/js/live.js resampleToGrid,
    which is unit-tested in tests/js/live.test.mjs). NaN in either neighbour stays NaN."""
    grid = np.arange(0.0, times[-1] + 1e-9, 1.0 / grid_fps)
    j = np.clip(np.searchsorted(times, grid, side="right") - 1, 0, len(times) - 1)
    k = np.minimum(j + 1, len(times) - 1)
    span = np.where(times[k] > times[j], times[k] - times[j], 1.0)
    w = np.clip((grid - times[j]) / span, 0.0, 1.0)[:, None, None].astype(np.float32)
    return frames[j] * (1 - w) + frames[k] * w


def lower_fps(target: float, mode: str):
    def f(pts, fps, rng, pre):
        frames, times = subsample(pts, target)
        if mode == "direct":
            return frames, target
        return to_grid(frames, times, SOURCE_FPS), SOURCE_FPS
    return f


CONDITIONS: dict[str, tuple[str, Callable | None, bool, bool]] = {
    # name: (group, perturbation, mirror, random)
    "clean": ("clean", None, False, False),
    "mirror (left-handed signer)": ("mirror", None, True, False),
    **{f"hand flicker {int(p * 100)}% of frames": ("hand dropout", drop_random_frames(p), False, True)
       for p in (0.10, 0.25, 0.50)},
    **{f"hand gap {int(q * 100)}% of the clip": ("hand dropout", drop_gap(q), False, True) for q in (0.25, 0.50)},
    "no dominant hand (right_hand removed)": ("one hand missing", drop_hand("right_hand"), False, False),
    "no non-dominant hand (left_hand removed)": ("one hand missing", drop_hand("left_hand"), False, False),
    **{f"{fps:g} fps, demo (interpolated to 25)": ("frame rate", lower_fps(fps, "demo"), False, False)
       for fps in (20, 15, 12.5, 10, 7.5)},
    **{f"{fps:g} fps, direct": ("frame rate", lower_fps(fps, "direct"), False, False)
       for fps in (20, 15, 12.5, 10, 7.5)},
}


@torch.no_grad()
def predict(model, pre, clips: list[dict], perturb, mirror: bool, seed: int, device) -> np.ndarray:
    rng = np.random.default_rng(seed)
    perm = flip_permutation(pre.layout)
    preds, xs, ms = [], [], []

    def flush():
        if xs:
            x = torch.from_numpy(np.stack(xs)).to(device)
            m = torch.from_numpy(np.stack(ms)).to(device)
            preds.append(model(x, m).argmax(1).cpu().numpy())
            xs.clear()
            ms.clear()

    for c in clips:
        pts, fps = c["points"], c["fps"]
        if perturb is not None:
            pts, fps = perturb(pts, fps, rng, pre)
        norm = pre.prepare_selected(pts, c["width"], c["height"])
        if mirror:
            norm = flip(norm, perm)
        x, m = pre.finalize(norm, fps)
        xs.append(x)
        ms.append(m)
        if len(xs) == BATCH:
            flush()
    flush()
    return np.concatenate(preds)


def mcnemar(clean_ok: np.ndarray, ok: np.ndarray) -> dict:
    lost, gained = int((clean_ok & ~ok).sum()), int((~clean_ok & ok).sum())
    p = binomtest(min(lost, gained), lost + gained, 0.5).pvalue if lost + gained else 1.0
    return {"lost": lost, "gained": gained, "p": float(p)}


def main() -> None:
    device = get_device()
    hand = pd.read_csv(ROOT / "experiments" / "handedness_include.csv").set_index("label_key").handedness
    correct: dict[str, dict[int, list[np.ndarray]]] = {name: {} for name in CONDITIONS}
    kinds: list[np.ndarray] = []
    for run in RUNS:
        model, pre, ckpt = load_checkpoint(run, device)
        records = load_include("include", "test", ckpt["labels"], ckpt["fold"])
        if ckpt["fold"] != int(run[-1]) or not records:
            raise ValueError(f"{run}: unexpected fold / no test clips")
        clips = [{"points": pre.select(load_landmarks(r.path)), "fps": r.fps, "width": r.width, "height": r.height}
                 for r in records]
        if any(abs(c["fps"] - SOURCE_FPS) > 1e-3 for c in clips):
            raise ValueError("expected 25 fps INCLUDE clips")
        y = np.array([r.label for r in records])
        kinds.append(np.array([hand[ckpt["labels"][r.label]] for r in records]))
        print(f"{run}: {len(records)} test clips", flush=True)
        for name, (_, perturb, mirror, rand) in CONDITIONS.items():
            for seed in SEEDS if rand else (0,):
                pred = predict(model, pre, clips, perturb, mirror, seed, device)
                correct[name].setdefault(seed, []).append(pred == y)

    kind = np.concatenate(kinds)
    clean_ok = np.concatenate(correct["clean"][0])
    results = {"protocol": __doc__.split("Usage")[0].strip(), "runs": RUNS, "clips": int(len(clean_ok)),
               "signs_by_handedness_clips": {k: int((kind == k).sum()) for k in ("one", "two")},
               "conditions": {}}
    for name, (group, _, _, rand) in CONDITIONS.items():
        per_seed = {s: np.concatenate(v) for s, v in correct[name].items()}
        accs = [float(v.mean()) for v in per_seed.values()]
        row = {"group": group, "top1": round(float(np.mean(accs)), 4),
               "change_vs_clean": round(float(np.mean(accs) - clean_ok.mean()), 4),
               **({"top1_range": [round(min(accs), 4), round(max(accs), 4)], "seeds": len(accs)} if rand else {}),
               "by_handedness": {k: round(float(np.mean([v[kind == k].mean() for v in per_seed.values()])), 4)
                                 for k in ("one", "two")}}
        if name != "clean":
            row["mcnemar_vs_clean_seed0"] = mcnemar(clean_ok, per_seed[0])
        results["conditions"][name] = row
        print(f"{name:44s} {row['top1']:.3f} ({row['change_vs_clean']:+.3f})  one {row['by_handedness']['one']:.3f}"
              f"  two {row['by_handedness']['two']:.3f}", flush=True)
    out = ROOT / "experiments" / "robustness_results.json"
    out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"-> {out}")


if __name__ == "__main__":
    main()
