"""Evaluate a trained checkpoint on one split (official, or the signer-independent fold it was trained on) (normally run ONCE on test, after training).

Usage:  python -m src.evaluate --run gru_include50 --split test

Writes experiments/<run>/eval_<split>.json and confusion_<split>.png:
top-1 / top-5, per-class accuracy, a confusion matrix, and breakdowns by recording session
(.MOV vs the darker .MP4 session) and by derived one- vs two-handed label.
"""

from __future__ import annotations

import argparse
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import confusion_matrix
from torch.utils.data import DataLoader

from src.data.dataset import LandmarkDataset
from src.data.datasets.include import load_include, signer_fold_split
from src.data.preprocessing import Preprocessor
from src.train import build_model
from src.utils import REPO_ROOT, get_device


def wilson_ci(correct: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% confidence interval for an accuracy (Wilson score interval).

    With ~200 test clips one error moves accuracy by 0.5 points, so a single number
    overstates how precise the result is. The Wilson interval stays sensible near 100%,
    where the simple normal approximation breaks down.
    """
    if n == 0:
        return (0.0, 0.0)
    p = correct / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return (round(float(centre - half), 4), round(float(centre + half), 4))


def load_checkpoint(run: str, device: torch.device):
    ckpt = torch.load(REPO_ROOT / "checkpoints" / run / "best.pt", map_location=device, weights_only=False)
    pre = Preprocessor(ckpt["preprocessing"])
    model = build_model(ckpt["model"], {ckpt["model"]: ckpt["model_cfg"]}, pre.feature_dim, len(ckpt["labels"]),
                        pre.num_frames)
    model.load_state_dict(ckpt["state_dict"])
    return model.to(device).eval(), pre, ckpt


@torch.no_grad()
def predict(model, ds: LandmarkDataset, device: torch.device) -> np.ndarray:
    logits = []
    for x, mask, _ in DataLoader(ds, batch_size=256):
        logits.append(model(x.to(device), mask.to(device)).float().cpu())
    return torch.cat(logits).numpy()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", required=True)
    parser.add_argument("--split", default="test", choices=["val", "test"])
    args = parser.parse_args()

    device = get_device()
    model, pre, ckpt = load_checkpoint(args.run, device)
    labels = ckpt["labels"]
    fold = ckpt.get("fold")
    records = load_include(ckpt["subset"], args.split, labels, fold)
    logits = predict(model, LandmarkDataset(records, pre), device)
    y = np.array([r.label for r in records])
    pred = logits.argmax(1)
    top5 = (np.argsort(-logits, 1)[:, :5] == y[:, None]).any(1)

    df = pd.DataFrame({"video": [r.video_path for r in records], "label": [labels[i] for i in y],
                       "pred": [labels[i] for i in pred], "correct": pred == y, "top5": top5})
    df["session"] = np.where(df.video.str.upper().str.endswith(".MP4"), "MP4", "MOV")
    hand = pd.read_csv(REPO_ROOT / "experiments" / f"handedness_{ckpt['subset']}.csv").set_index("label_key").handedness
    df["handedness"] = df.label.map(hand)

    if fold is not None:
        sig = signer_fold_split(ckpt["subset"], fold).set_index("video_path").signer
        df["signer"] = df.video.map(sig)

    def group(col: str) -> dict:
        return {k: {"n": int(len(g)), "top1": round(float(g.correct.mean()), 4)} for k, g in df.groupby(col)}

    per_class = df.groupby("label").correct.agg(["mean", "size"])
    result = {
        "run": args.run, "split": args.split, "subset": ckpt["subset"], "fold": fold, "checkpoint_epoch": ckpt["epoch"],
        "clips": int(len(df)), "classes_present": int(df.label.nunique()), "classes_total": len(labels),
        "top1": round(float(df.correct.mean()), 4),
        "top1_95ci": wilson_ci(int(df.correct.sum()), len(df)),
        "top5": round(float(df.top5.mean()), 4),
        "mean_per_class_top1": round(float(per_class["mean"].mean()), 4),
        "by_session": group("session"), "by_handedness": group("handedness"),
        **({"by_signer": group("signer")} if fold is not None else {}),
        "per_class": {k: {"n": int(v["size"]), "top1": round(float(v["mean"]), 4)} for k, v in per_class.iterrows()},
        "errors": df[~df.correct][["video", "label", "pred"]].to_dict("records"),
    }
    out_dir = REPO_ROOT / "experiments" / args.run
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"eval_{args.split}.json").write_text(json.dumps(result, indent=2), encoding="utf-8")

    present = sorted(df.label.unique(), key=labels.index)
    cm = confusion_matrix(df.label, df.pred, labels=present)
    fig, ax = plt.subplots(figsize=(11, 10))
    ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(len(present)), present, rotation=90, fontsize=7)
    ax.set_yticks(range(len(present)), present, fontsize=7)
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    ax.set_title(f"{args.run}: {args.split} top-1 {result['top1']:.1%} ({len(df)} clips)")
    fig.tight_layout()
    fig.savefig(out_dir / f"confusion_{args.split}.png", dpi=110)

    print(f"{args.run} on {args.split}: top-1 {result['top1']:.4f} (95% CI {result['top1_95ci'][0]:.3f}-{result['top1_95ci'][1]:.3f}) | top-5 {result['top5']:.4f} | "
          f"mean per-class {result['mean_per_class_top1']:.4f} | {len(df)} clips, {result['classes_present']} classes")
    print("by session:", result["by_session"])
    print("by handedness:", result["by_handedness"])


if __name__ == "__main__":
    main()
