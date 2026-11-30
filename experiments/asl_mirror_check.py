"""Check the ASL per-clip mirroring rule (src/data/datasets/google_asl.mirror_decisions).

Prompted by the interrupted pretraining run: the 48 validation clips the rule mirrored scored
4.2% top-1, against 53.4% for the rest. Four questions:

1. **Does mirroring cause the low score?** Score the mirrored clips with and without mirroring,
   and a sample of normal clips with and without forced mirroring. Training flips every clip
   with probability 0.5, so a working model should barely care.
2. **Are the hand labels swapped correctly?** After mirroring, the dominant hand must sit in
   the ``right_hand`` slot on the same side of the body (normalised x < 0) as in INCLUDE.
3. **Is it clip length or detection quality?** Accuracy by clip length, mirrored vs not, and
   for unmirrored clips whose usual hand is barely detected.
4. **What does the rule mirror in training?** Clips by participant type (left-dominant /
   mixed / right-dominant) and by whether the clip agrees with its participant's majority,
   with clip length, detection rate and whether the other hand's wrist is in the frame.

Usage:  python experiments/asl_mirror_check.py --run transformer_asl_pretrain_interrupted_e33
Writes experiments/asl_mirror_check.json.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.dataset import ClipRecord, LandmarkDataset  # noqa: E402
from src.data.datasets.google_asl import asl_index, load_google_asl, participant_labels  # noqa: E402
from src.data.datasets.include import include_labels, load_include  # noqa: E402
from src.data.landmark_cache import LandmarkCache  # noqa: E402
from src.data.landmark_io import load_landmarks  # noqa: E402
from src.data.preprocessing import Preprocessor  # noqa: E402
from src.train import build_model  # noqa: E402
from src.utils import load_config  # noqa: E402

P = 489  # pose block
SEED = 0


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True, help="checkpoint directory under checkpoints/")
    args = ap.parse_args()

    ck = torch.load(ROOT / "checkpoints" / args.run / "best.pt", map_location="cuda", weights_only=False)
    pre = Preprocessor(ck["preprocessing"])
    cfg = load_config("data")["datasets"]["google_asl"]
    cache = LandmarkCache(ROOT / "data/cache/google_asl")
    model = build_model("transformer", {"transformer": ck["model_cfg"]}, pre.feature_dim, len(ck["labels"]),
                        pre.num_frames).cuda()
    model.load_state_dict(ck["state_dict"])
    model.eval()

    @torch.no_grad()
    def correct(recs: list[ClipRecord]) -> np.ndarray:
        ds = LandmarkDataset(recs, pre, cache=cache)
        x = torch.stack([ds[i][0] for i in range(len(ds))])
        m = torch.stack([ds[i][1] for i in range(len(ds))])
        pred = torch.cat([model(x[i:i + 512].cuda(), m[i:i + 512].cuda()).argmax(1).cpu()
                          for i in range(0, len(x), 512)]).numpy()
        return pred == np.array([r.label for r in recs])

    def flipped(recs: list[ClipRecord]) -> list[ClipRecord]:
        return [dataclasses.replace(r, mirror=not r.mirror) for r in recs]

    out: dict = {"checkpoint": args.run, "checkpoint_epoch": ck["epoch"]}
    rng = np.random.default_rng(SEED)
    idx = asl_index(cfg).set_index("path")

    # 1. Does mirroring cause it?
    val = load_google_asl(cfg, "val", ck["labels"])
    mir = [r for r in val if r.mirror]
    normal = [val[i] for i in rng.choice([i for i, r in enumerate(val) if not r.mirror], 300, replace=False)]
    out["q1_mirroring_effect"] = {
        "rule_mirrored_val_clips": len(mir),
        "top1_as_mirrored": round(float(correct(mir).mean()), 3),
        "top1_same_clips_not_mirrored": round(float(correct(flipped(mir)).mean()), 3),
        "normal_val_sample": len(normal),
        "top1_normal_as_is": round(float(correct(normal).mean()), 3),
        "top1_normal_force_mirrored": round(float(correct(flipped(normal)).mean()), 3)}

    # 2. Slot geometry after mirroring (normalised x of the right_hand-slot wrist; INCLUDE ~ -0.5).
    rh = pre.layout.parts["right_hand"].start

    def slot_x(recs: list[ClipRecord]) -> dict:
        ds = LandmarkDataset(recs, pre, cache=cache if recs[0].video_path in cache else None)
        xs = np.array([np.nanmedian(p[:, rh, 0]) for p in ds.points if np.isfinite(p[:, rh, 0]).any()])
        return {"clips_with_right_slot": int(len(xs)), "median_x": round(float(np.median(xs)), 3),
                "share_x_below_0": round(float((xs < 0).mean()), 3)}

    train = load_google_asl(cfg, "train", ck["labels"])
    out["q2_slot_geometry"] = {
        f"asl_train_mirror_{flag}": slot_x([train[i] for i in rng.choice(
            [i for i, r in enumerate(train) if r.mirror == flag], 200, replace=False)]) for flag in (True, False)}
    out["q2_slot_geometry"]["include_train_reference"] = slot_x(
        load_include("include", "train", include_labels("include"))[:200])

    # 3. Length / detection quality.
    ok = correct(val)
    meta = idx.loc[[r.video_path for r in val]]
    df = pd.DataFrame({"mirror": [r.mirror for r in val], "ok": ok, "frames": meta.num_frames.to_numpy(),
                       "det_right": meta.detected_right_hand.to_numpy()})
    df["length"] = pd.cut(df.frames, [0, 5, 10, 15, 25, 40, 10_000]).astype(str)
    by_len = df.groupby(["length", "mirror"]).ok.agg(["mean", "size"]).reset_index()
    out["q3_by_length"] = [{"frames": r.length, "mirrored": bool(r.mirror), "top1": round(float(r["mean"]), 3),
                            "clips": int(r["size"])} for _, r in by_len.iterrows()]
    low = df[(~df.mirror) & (df.det_right < 0.1)]
    out["q3_unmirrored_usual_hand_detected_lt_10pct"] = {"clips": len(low), "top1": round(float(low.ok.mean()), 3)}
    out["q3_median_frames"] = {"mirrored": float(df[df.mirror].frames.median()),
                               "not_mirrored": float(df[~df.mirror].frames.median())}

    # 4. What the rule mirrors across ALL clips.
    full = asl_index(cfg)
    d = full.detected_left_hand - full.detected_right_hand
    margin = float(cfg["mirror"]["margin"])
    full["vote"] = np.select([d >= margin, d <= -margin], ["L", "R"], "-")
    share = full[full.vote != "-"].groupby("participant_id").vote.apply(lambda v: (v == "L").mean())
    full["p_share"] = full.participant_id.map(share)
    full["participant"] = np.select([full.p_share >= 0.75, full.p_share <= 0.25], ["left-dominant", "right-dominant"],
                                    "mixed")
    majority = np.where(full.p_share > 0.5, "L", "R")
    full["clip"] = np.where(full.vote == "-", "undecided",
                            np.where(full.vote == majority, "with majority", "against majority"))
    full["max_detected"] = np.maximum(full.detected_left_hand, full.detected_right_hand)

    def other_wrist_in_frame(row: pd.Series) -> float:
        """Share of frames in which the wrist of the hand NOT voted for is inside the image."""
        a = load_landmarks(ROOT / cfg["root"] / row.path)
        wrist = P + 16 if row.vote == "L" else P + 15
        return float(np.mean(a[:, wrist, 1] < 1.0))

    groups = []
    for (ptype, clip), g in full.groupby(["participant", "clip"]):
        sample = g[g.vote != "-"].sample(min(40, int((g.vote != "-").sum())), random_state=SEED) \
            if (g.vote != "-").any() else g.iloc[:0]
        groups.append({"participant_type": ptype, "clip": clip, "clips": len(g),
                       "participants": int(g.participant_id.nunique()),
                       "median_frames": float(g.num_frames.median()),
                       "median_max_detection": round(float(g.max_detected.median()), 2),
                       "other_wrist_in_frame (sample of 40)":
                           round(float(np.median([other_wrist_in_frame(r) for _, r in sample.iterrows()])), 2)
                           if len(sample) else None})
    out["q4_training_breakdown"] = groups
    # The participant who switches hands clip to clip (neutral label; see google_asl.participant_labels).
    p15 = full[full.participant_id.map(participant_labels(full.participant_id)) == "P15"]
    out["q4_participant_P15"] = {v: {"clips": int((p15.vote == v).sum()),
                                     "median_frames": float(p15[p15.vote == v].num_frames.median()),
                                     "median_max_detection": round(float(p15[p15.vote == v].max_detected.median()), 2)}
                                 for v in ("L", "R", "-")}

    (ROOT / "experiments" / "asl_mirror_check.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
