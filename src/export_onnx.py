"""Export the demo model to ONNX for the browser, with everything the page needs next to it.

Usage:  python -m src.export_onnx [--run final_isl_demo] [--out web/model]

Writes to ``--out``:
  * ``isl_transformer.onnx``: inputs ``x [B, 64, F]`` float32 and ``mask [B, 64]`` float32
    (1 = real frame, 0 = padding); outputs ``logits [B, C]`` and ``embedding [B, D]``
    (unit length, so a dot product is a cosine similarity).
  * ``centroids.bin``: ``[C-1, D]`` float32, the mean unit embedding of each SIGN class over the
    model's own training clips (all signers), re-normalised. The live open-set rule compares a
    window's embedding with these.
  * ``model_config.json``: labels, the preprocessing config, the decision thresholds and the
    stream settings, the exact MediaPipe version, and the parity numbers measured here.

ONNX ("Open Neural Network Exchange") is a framework-neutral graph format. ONNX Runtime Web runs
it in the browser on WebAssembly (or WebGPU), so the page needs no Python and no server.

The export is checked against PyTorch on real preprocessed clips, including short clips with
padding (the mask path) and the no-sign-length windows a live stream produces.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import pandas as pd
import torch
import torch.nn.functional as F
from torch import nn

from src.data.dataset import LandmarkDataset
from src.data.datasets.include import load_include
from src.evaluate import load_checkpoint
from src.open_set import class_centroids, run_model
from src.utils import load_config

REPO_ROOT = Path(__file__).resolve().parents[1]
OPSET = 17
MEDIAPIPE_JS = {"package": "@mediapipe/tasks-vision", "version": "0.10.21",
                "model": "holistic_landmarker/float16/1/holistic_landmarker.task",
                "model_sha256": "e2dab61191e2dcd0a15f943d8e3ed1dce13c82dfa597b9dd39f562975a50c3f8"}


class ExportWrapper(nn.Module):
    """Float mask in (ONNX Runtime Web handles float tensors everywhere), logits + unit embedding out."""

    def __init__(self, model: nn.Module) -> None:
        super().__init__()
        self.model = model

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        e = self.model.embed(x, mask > 0.5)
        return self.model.head(e), F.normalize(e, dim=-1)


def export(model: nn.Module, feature_dim: int, num_frames: int, path: Path) -> None:
    wrapper = ExportWrapper(model).eval()
    x = torch.zeros(2, num_frames, feature_dim)
    mask = torch.ones(2, num_frames)
    mask[1, num_frames // 2:] = 0  # trace with padding present
    torch.onnx.export(wrapper, (x, mask), str(path), dynamo=False, opset_version=OPSET,
                      input_names=["x", "mask"], output_names=["logits", "embedding"],
                      dynamic_axes={"x": {0: "batch"}, "mask": {0: "batch"}, "logits": {0: "batch"},
                                    "embedding": {0: "batch"}})
    onnx.checker.check_model(onnx.load(str(path)))


@torch.no_grad()
def parity(model: nn.Module, onnx_path: Path, x: np.ndarray, mask: np.ndarray) -> dict:
    """Largest absolute differences between ONNX Runtime (CPU) and PyTorch (CPU, float32)."""
    model = model.cpu().eval()
    wrapper = ExportWrapper(model)
    xt, mt = torch.from_numpy(x), torch.from_numpy(mask.astype(np.float32))
    tl, te = (t.numpy() for t in wrapper(xt, mt))
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    ol, oe = sess.run(None, {"x": x, "mask": mask.astype(np.float32)})
    return {"clips": int(len(x)), "padded_clips": int((~mask.all(1)).sum()),
            "max_abs_diff_logits": float(np.abs(tl - ol).max()),
            "max_abs_diff_embedding": float(np.abs(te - oe).max()),
            "top1_agreement": float((tl.argmax(1) == ol.argmax(1)).mean())}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", default="final_isl_demo")
    parser.add_argument("--out", default="web/model")
    parser.add_argument("--parity-clips", type=int, default=512)
    args = parser.parse_args()
    out = REPO_ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)
    data_cfg = load_config("data")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, pre, ckpt = load_checkpoint(args.run, device)
    labels: list[str] = ckpt["labels"]
    ns_label = data_cfg["open_set"]["no_sign"]["label"]
    if labels[-1] != ns_label:
        raise ValueError(f"expected the no-sign class last, got {labels[-1]!r}")

    # Centroids from the model's training clips (all signers, no augmentation).
    records = load_include("include", "all", labels)
    outs = run_model(model, pre, records, device)
    cent = class_centroids(outs, len(labels))[:-1]  # sign classes only
    if np.isnan(cent).any():
        raise ValueError("a sign class has no training clips")
    cent.astype("<f4").tofile(out / "centroids.bin")
    train_top1 = float((outs.logits.argmax(1) == outs.labels).mean())

    onnx_path = out / "isl_transformer.onnx"
    model = model.cpu().eval()
    export(model, pre.feature_dim, pre.num_frames, onnx_path)

    # Parity on real clips: a random subset, half of them shortened so padding/masks are exercised.
    rng = np.random.default_rng(0)
    pick = rng.choice(len(records), min(args.parity_clips, len(records)), replace=False)
    ds = LandmarkDataset([records[i] for i in pick], pre)
    xs, ms = [], []
    for i in range(len(ds)):
        pts = ds.points[i]
        if i % 2 and len(pts) > 12:
            pts = pts[: int(rng.integers(8, len(pts)))]
        x, m = pre.finalize(pts, ds.records[i].fps)
        xs.append(x)
        ms.append(m)
    report = parity(model, onnx_path, np.stack(xs), np.stack(ms))
    print("parity:", json.dumps(report, indent=2))
    if report["max_abs_diff_logits"] > 1e-3 or report["top1_agreement"] < 1.0:
        raise SystemExit("ONNX does not match PyTorch")

    # Display names and categories, for the page (INCLUDE's own spelling, first letter capitalised).
    meta = pd.read_csv(REPO_ROOT / "data" / "landmarks" / "include" / "metadata.csv").drop_duplicates("label_key")
    meta = meta.set_index("label_key")
    display = [n if n == ns_label else (lambda v: v[:1].upper() + v[1:])(str(meta.loc[n, "sign"])) for n in labels]
    categories = [None if n == ns_label else str(meta.loc[n, "category"]).replace("_", " ") for n in labels]

    demo = json.loads((REPO_ROOT / "experiments" / args.run / "demo_config.json").read_text(encoding="utf-8"))
    config = {
        "run": args.run,
        "labels": labels,
        "display_names": display,
        "categories": categories,
        "no_sign_index": len(labels) - 1,
        "num_frames": pre.num_frames,
        "feature_dim": pre.feature_dim,
        "embedding_dim": int(cent.shape[1]),
        "preprocessing": ckpt["preprocessing"],
        "layout_indices": pre.layout.indices.tolist(),
        "rejection": {"score": "centroid_cosine", "threshold": demo["rejection_thresholds"]["centroid_cosine"]},
        "stream": data_cfg["open_set"]["stream"],
        "mediapipe": MEDIAPIPE_JS,
        "files": {"onnx": onnx_path.name, "centroids": "centroids.bin",
                  "onnx_sha256": hashlib.sha256(onnx_path.read_bytes()).hexdigest()},
        "export": {"opset": OPSET, "torch": torch.__version__, "onnxruntime": ort.__version__,
                   "parity": report, "train_clips": len(records), "train_top1_on_own_clips": round(train_top1, 4)},
    }
    (out / "model_config.json").write_text(json.dumps(config, indent=1), encoding="utf-8")
    size = onnx_path.stat().st_size / 1e6
    print(f"-> {onnx_path} ({size:.1f} MB), centroids {cent.shape}, config")


if __name__ == "__main__":
    main()
