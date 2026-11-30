"""Sanity check of the ASL pretraining: top-1 / top-5 per held-out participant.

Scores ``checkpoints/<run>/best.pt`` on the ASL validation split (the participants in
``configs/data.yaml: datasets.google_asl.val_participants``), with the same preprocessing and
mirroring rule as training, and reports accuracy overall and for each participant.

Usage:  python experiments/asl_pretrain_val.py --run transformer_asl_pretrain
Writes experiments/<run>/val_by_participant.json.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.dataset import LandmarkDataset  # noqa: E402
from src.data.datasets.google_asl import asl_index, load_google_asl, participant_labels  # noqa: E402
from src.data.landmark_cache import LandmarkCache  # noqa: E402
from src.data.preprocessing import Preprocessor  # noqa: E402
from src.train import build_model  # noqa: E402
from src.utils import load_config  # noqa: E402


@torch.no_grad()
def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", required=True, help="checkpoint directory under checkpoints/")
    args = ap.parse_args()

    ck = torch.load(ROOT / "checkpoints" / args.run / "best.pt", map_location="cuda", weights_only=False)
    pre = Preprocessor(ck["preprocessing"])
    cfg = load_config("data")["datasets"]["google_asl"]
    model = build_model("transformer", {"transformer": ck["model_cfg"]}, pre.feature_dim, len(ck["labels"]),
                        pre.num_frames).cuda().eval()
    model.load_state_dict(ck["state_dict"])

    val = load_google_asl(cfg, "val", ck["labels"])
    ds = LandmarkDataset(val, pre, cache=LandmarkCache(ROOT / "data/cache/google_asl"))
    top5 = []
    for i in range(0, len(ds), 512):
        items = [ds[j] for j in range(i, min(i + 512, len(ds)))]
        x = torch.stack([it[0] for it in items]).cuda()
        m = torch.stack([it[1] for it in items]).cuda()
        top5.append(model(x, m).topk(5, 1).indices.cpu())
    top5 = torch.cat(top5).numpy()
    y = np.array([r.label for r in val])
    hit1, hit5 = top5[:, 0] == y, (top5 == y[:, None]).any(1)

    index = asl_index(cfg)
    label = index.participant_id.map(participant_labels(index.participant_id))  # P01.., not Kaggle IDs
    pid = label.set_axis(index.path).loc[[r.video_path for r in val]].to_numpy()

    def acc(sel: np.ndarray) -> dict:
        return {"clips": int(sel.sum()), "top1": round(float(hit1[sel].mean()), 4),
                "top5": round(float(hit5[sel].mean()), 4)}

    out = {"run": args.run, "checkpoint_epoch": ck["epoch"], "chance_top1": round(1 / len(ck["labels"]), 4),
           "overall": acc(np.ones(len(y), bool)),
           "per_participant": {str(p): acc(pid == p) for p in sorted(set(pid.tolist()))}}
    dst = ROOT / "experiments" / args.run / "val_by_participant.json"
    dst.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
