"""Realistic open-set test: slide the demo window over continuous recordings (src/stream.py).

Usage:  python experiments/stream_eval.py                 # every finished run with a no-sign class
        python experiments/stream_eval.py --groups openset_asl openset_idleonly_asl
        python experiments/stream_eval.py --folds 0 --out stream_eval_fold0.json   # same folds for every group

For the fold-k model, each test-fold signer's clips (all of them: known signs, the 40 held-out
signs, everything) are joined in file order into one recording. That is the signer standing at
rest, signing, returning to rest, again and again. A 64-frame window slides over it every 4 frames.
Each window goes through exactly the live pipeline:
  1. gate: no raised wrist anywhere in the window -> no prediction (the demo skips the model);
  2. normalise over the window, trim to the active part, features (src/data/preprocessing.py);
  3. model -> "no sign", or a sign that must pass the rejection threshold, which is set on the
     run's VALIDATION known-sign clips (src/open_set.py calibrate), else nothing.
Reported for three rules: argmax only ("none": only the no-sign class can stay silent), and
the two rejection scores. Each also with smoothing (the same sign in 3 windows in a row).

Main numbers:
  * transition false-trigger rate: windows holding < 50% of any sign that still output a sign;
  * known-sign detection: share of known-sign occurrences named correctly while fully in view;
  * false fires per minute: runs of output that never match a fully visible sign of that name.

Writes experiments/stream_eval_results.json (or --out).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.data.landmark_io import load_landmarks  # noqa: E402
from src.data.preprocessing import active_segment, normalize  # noqa: E402
from src.evaluate import load_checkpoint  # noqa: E402
from src.open_set import Outputs, calibrate, decide  # noqa: E402
from src.stream import Event, label_windows, score_stream, smooth, window_starts  # noqa: E402
from src.utils import get_device, load_config  # noqa: E402

LANDMARKS_DIR = ROOT / "data" / "landmarks" / "include"
GROUPS = ["openset_scratch", "openset_asl", "openset_idleonly_scratch", "openset_idleonly_asl", "democv"]
RULES = [None, "max_softmax", "centroid_cosine"]
CHUNK = 512


def build_streams(fold: int, labels: list[str], pre, threshold: float) -> list[dict]:
    """One continuous recording per test-fold signer: selected points + sign events."""
    folds = pd.read_csv(ROOT / "experiments" / "signer_folds_include.csv")
    meta = pd.read_csv(LANDMARKS_DIR / "metadata.csv").set_index("video_path")
    index = {n: i for i, n in enumerate(labels)}
    streams = []
    for signer, g in folds[folds.fold == fold].groupby("signer"):
        pts, events, offset = [], [], 0
        sizes = set()
        for vp, lk in sorted(zip(g.video_path, g.label_key)):
            m = meta.loc[vp]
            sel = pre.select(load_landmarks(LANDMARKS_DIR / m.landmarks_path))
            sizes.add((int(m.width), int(m.height), float(m.fps)))
            seg = active_segment(normalize(sel, pre.layout, int(m.width), int(m.height)), pre.layout, threshold)
            if seg is not None:
                events.append(Event(offset + seg[0], offset + seg[1] + 1, index.get(lk, -1)))
            pts.append(sel)
            offset += len(sel)
        if len(sizes) != 1:
            raise ValueError(f"signer {signer}: clips differ in size/fps {sizes}; cannot join them")
        (w, h, fps), = sizes
        streams.append({"signer": signer, "points": np.concatenate(pts), "events": events,
                        "width": w, "height": h, "fps": fps})
    return streams


@torch.no_grad()
def run_windows(model, pre, stream: dict, starts: np.ndarray, window: int, threshold: float,
                device) -> tuple[Outputs, np.ndarray]:
    """Model outputs for every window, and which windows the no-raised-wrist gate skipped."""
    gated = np.zeros(len(starts), dtype=bool)
    logits, embs = [], []
    for c in range(0, len(starts), CHUNK):
        xs, ms = [], []
        for j, s in enumerate(starts[c:c + CHUNK]):
            w = stream["points"][s:s + window]
            norm = normalize(w, pre.layout, stream["width"], stream["height"])
            if active_segment(norm, pre.layout, threshold) is None:
                gated[c + j] = True
            x, m = pre.finalize(pre.prepare_selected(w, stream["width"], stream["height"]), stream["fps"])
            xs.append(x)
            ms.append(m)
        x = torch.from_numpy(np.stack(xs)).to(device)
        m = torch.from_numpy(np.stack(ms)).to(device)
        e = model.embed(x, m)
        logits.append(model.head(e).float().cpu())
        embs.append(torch.nn.functional.normalize(e, dim=-1).float().cpu())
    out = Outputs(torch.cat(logits).numpy(), torch.cat(embs).numpy(), np.zeros(len(starts), dtype=int))
    return out, gated


def rates(c: dict, minutes: float) -> dict:
    div = lambda a, b: round(a / b, 4) if b else None  # noqa: E731
    return {
        "transition_false_trigger": div(c["transition_triggers"], c["transition_windows"]),
        "transition_trigger_same_sign": div(c["transition_triggers_same_sign"], c["transition_windows"]),
        "rest_false_trigger": div(c["rest_triggers"], c["rest_windows"]),
        "known_full_window_correct": div(c["known_full_correct"], c["known_full_windows"]),
        "known_full_window_wrong_sign": div(c["known_full_wrong"], c["known_full_windows"]),
        "known_sign_detection": div(c["known_events_detected"], c["known_events"]),
        "unknown_sign_fired": div(c["unknown_events_fired"], c["unknown_events"]),
        "unknown_full_window_trigger": div(c["unknown_full_triggers"], c["unknown_full_windows"]),
        "false_fires_per_minute": round(c["false_fires"] / minutes, 2),
        "false_fires_between_signs_per_minute": round(c["false_fires_between_signs"] / minutes, 2),
        "counts": c,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--groups", nargs="+", default=GROUPS)
    parser.add_argument("--folds", nargs="+", type=int, default=list(range(5)))
    parser.add_argument("--out", default="stream_eval_results.json", help="file name inside experiments/")
    args = parser.parse_args()
    cfg = load_config("data")
    sc = cfg["open_set"]["stream"]
    device = get_device()
    results: dict = {"protocol": __doc__.split("Writes")[0].strip(), "stream": sc, "groups": {}}
    for group in args.groups:
        totals: dict = {}
        seconds, folds_done, gated_n, windows_n, events_total = 0.0, [], 0, 0, 0
        for f in args.folds:
            run = f"{group}_f{f}"
            if not (ROOT / "checkpoints" / run / "best.pt").exists():
                continue
            model, pre, ckpt = load_checkpoint(run, device)
            if cfg["open_set"]["no_sign"]["label"] not in ckpt["labels"]:
                continue
            thr = float(ckpt["preprocessing"]["trim_idle"]["threshold"])
            cal = calibrate(model, pre, ckpt, device, cfg)
            print(f"{run}: building streams", flush=True)
            for st in build_streams(f, ckpt["labels"], pre, thr):
                starts = window_starts(len(st["points"]), sc["window_frames"], sc["stride_frames"])
                kinds, owner = label_windows(starts, sc["window_frames"], st["events"], sc["full_coverage"],
                                             sc["transition_max_coverage"])
                out, gated = run_windows(model, pre, st, starts, sc["window_frames"], thr, device)
                seconds += len(st["points"]) / st["fps"]
                gated_n += int(gated.sum())
                windows_n += len(starts)
                events_total += len(st["events"])
                for rule in RULES:
                    raw = np.where(gated, -1, decide(out, cal, rule))
                    for mode, o in (("raw", raw), ("smoothed", smooth(raw, sc["smoothing_windows"]))):
                        key = f"{rule or 'none'}/{mode}"
                        c = score_stream(o, kinds, owner, st["events"])
                        totals[key] = {k: totals.get(key, {}).get(k, 0) + v for k, v in c.items()}
            folds_done.append(f)
        if not folds_done:
            continue
        minutes = seconds / 60.0
        results["groups"][group] = {"folds": folds_done, "minutes": round(minutes, 1), "windows": windows_n,
                                    "gated_windows": gated_n, "sign_events": events_total,
                                    "rules": {k: rates(v, minutes) for k, v in totals.items()}}
        g = results["groups"][group]
        print(f"\n{group} (folds {folds_done}, {minutes:.0f} min, {windows_n} windows, {gated_n / windows_n:.0%} gated)")
        fmt = lambda v: "-" if v is None else f"{v:.3f}"  # noqa: E731
        for key, r in g["rules"].items():
            print(f"  {key:26s} transition FT {fmt(r['transition_false_trigger'])} | rest FT {fmt(r['rest_false_trigger'])} | "
                  f"known detected {fmt(r['known_sign_detection'])} | full-window correct {fmt(r['known_full_window_correct'])} | "
                  f"unknown fired {fmt(r['unknown_sign_fired'])} | false fires/min {r['false_fires_per_minute']} "
                  f"(between signs {r['false_fires_between_signs_per_minute']})")
    out = ROOT / "experiments" / args.out
    out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"-> {out}")


if __name__ == "__main__":
    main()
