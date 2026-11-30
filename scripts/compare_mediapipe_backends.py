"""Do the browser's landmarks match the training landmarks? Measured on the same INCLUDE videos.

Training landmarks come from MediaPipe's legacy ``mp.solutions.holistic`` graph (Python 0.10.21).
The browser demo uses the Tasks ``HolisticLandmarker`` of the same release
(@mediapipe/tasks-vision 0.10.21), whose Python twin is in the same pip package. This script
re-extracts a random sample of test-fold videos with the Tasks API and reports:

1. detection rate per part, for both backends;
2. landmark distance between the backends per part, in SHOULDER WIDTHS (after the same
   normalisation as preprocessing), on frames where both found the part;
3. a left/right check: each Tasks hand must be far closer to the legacy hand of the SAME
   side than to the other one (a swap would put every one-handed sign on the wrong hand);
4. the model's top-1 accuracy on the clips with each backend's landmarks (the ``democv_f0``
   model, whose fold-0 test signers it never trained on), with the paired disagreement counts.

Usage:  python scripts/compare_mediapipe_backends.py [--num-videos 300] [--workers 6]
Writes experiments/mediapipe_backends.json. Tasks landmarks are cached in
data/landmarks/include_tasks/ (gitignored), so a rerun only evaluates.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.data.dataset import ClipRecord, LandmarkDataset  # noqa: E402
from src.data.datasets.include import load_include  # noqa: E402
from src.data.landmark_io import load_landmarks  # noqa: E402
from src.data.preprocessing import build_layout, normalize  # noqa: E402
from src.evaluate import load_checkpoint, predict  # noqa: E402
from src.utils import get_device, load_config  # noqa: E402

VIDEOS = ROOT / "data" / "raw" / "include" / "videos"
LEGACY = ROOT / "data" / "landmarks" / "include"
TASKS = ROOT / "data" / "landmarks" / "include_tasks"
RUN = "democv_f0"


def _extract(video_path: str, landmarks_path: str, mp_cfg: dict) -> str | None:
    from src.data.landmarks import extract_video_tasks
    out = TASKS / landmarks_path
    if out.exists():
        return None
    try:
        arr, _ = extract_video_tasks(VIDEOS / video_path, mp_cfg)
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = out.with_name(out.stem + ".tmp.npy")
        np.save(tmp, arr)
        os.replace(tmp, out)
        return None
    except Exception as exc:  # noqa: BLE001
        return f"{video_path}: {exc!r}"


def part_stats(legacy: np.ndarray, tasks: np.ndarray, width: int, height: int, layout) -> dict:
    """Detection and distance per part, distances in shoulder widths (legacy normalisation)."""
    full = build_layout({"left_hand": "all", "right_hand": "all", "pose": "all",
                         "face": list(range(468))})
    # Normalise both with the LEGACY clip's centre and scale, so only the landmarks differ.
    order = full.indices
    a = legacy[:, order]
    b = tasks[:, order]
    na = normalize(a, full, width, height)
    # The same centre and scale (legacy clip median shoulders) applied to the Tasks points.
    p = a.astype(np.float32).copy()
    p[..., 0] *= width / height
    with np.errstate(invalid="ignore"):
        scale = np.nanmedian(np.linalg.norm(p[:, full.l_shoulder, :2] - p[:, full.r_shoulder, :2], axis=-1))
        centre = np.nanmedian((p[:, full.l_shoulder] + p[:, full.r_shoulder]) / 2, axis=0)
    q = b.astype(np.float32).copy()
    q[..., 0] *= width / height
    q[..., 2] *= width / height
    nb = (q - centre) / scale
    out = {}
    for part in ("face", "left_hand", "pose", "right_hand"):
        s = full.parts[part]
        da, db = ~np.isnan(na[:, s.start, 0]), ~np.isnan(nb[:, s.start, 0])
        both = da & db
        d = np.linalg.norm(na[both, s][..., :2] - nb[both, s][..., :2], axis=-1)
        out[part] = {"legacy_detected": int(da.sum()), "tasks_detected": int(db.sum()), "both": int(both.sum()),
                     "dist_sum": float(d.mean(1).sum()) if both.any() else 0.0}
    # Left/right: each Tasks hand vs legacy same-side and other-side hand (frames where all present).
    for side, other in (("left_hand", "right_hand"), ("right_hand", "left_hand")):
        s, o = full.parts[side], full.parts[other]
        ok = ~np.isnan(nb[:, s.start, 0]) & ~np.isnan(na[:, s.start, 0]) & ~np.isnan(na[:, o.start, 0])
        same = np.linalg.norm(nb[ok, s][..., :2] - na[ok, s][..., :2], axis=-1).mean(1)
        cross = np.linalg.norm(nb[ok, s][..., :2] - na[ok, o][..., :2], axis=-1).mean(1)
        out[side]["swap_frames"] = int((cross < same).sum())
        out[side]["swap_checked"] = int(ok.sum())
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--num-videos", type=int, default=300)
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    cfg = load_config("data")
    device = get_device()
    model, pre, ckpt = load_checkpoint(RUN, device)
    test = [r for r in load_include("include", "test", ckpt["labels"], ckpt["fold"])]
    rng = np.random.default_rng(args.seed)
    sample = [test[i] for i in sorted(rng.choice(len(test), min(args.num_videos, len(test)), replace=False))]
    print(f"{RUN}: {len(sample)} of {len(test)} fold-{ckpt['fold']} test videos")

    errors = []
    with ProcessPoolExecutor(args.workers) as ex:
        futs = [ex.submit(_extract, r.video_path, r.path.relative_to(LEGACY).as_posix(), cfg["mediapipe"])
                for r in sample]
        for f in tqdm(as_completed(futs), total=len(futs), desc="tasks extraction"):
            if (e := f.result()) is not None:
                errors.append(e)
    if errors:
        print("failed:", *errors, sep="\n  ")
    sample = [r for r in sample if (TASKS / r.path.relative_to(LEGACY)).exists()]

    # 1-3: landmark agreement.
    agg: dict = {}
    frames = 0
    for r in tqdm(sample, desc="compare"):
        a, b = load_landmarks(r.path), np.load(TASKS / r.path.relative_to(LEGACY))
        if a.shape != b.shape:
            raise ValueError(f"{r.video_path}: frame count differs {a.shape} vs {b.shape}")
        frames += len(a)
        for part, st in part_stats(a, b, r.width, r.height, pre.layout).items():
            for k, v in st.items():
                agg.setdefault(part, {}).setdefault(k, 0)
                agg[part][k] += v
    parts = {}
    for part, st in agg.items():
        parts[part] = {"legacy_detection_rate": round(st["legacy_detected"] / frames, 4),
                       "tasks_detection_rate": round(st["tasks_detected"] / frames, 4),
                       "mean_distance_shoulder_widths": round(st["dist_sum"] / max(1, st["both"]), 4)}
        if "swap_checked" in st:
            parts[part]["closer_to_other_hand_frames"] = f"{st['swap_frames']} / {st['swap_checked']}"

    # 4: accuracy with each backend's landmarks (identical preprocessing).
    tasks_records = [ClipRecord(TASKS / r.path.relative_to(LEGACY), r.label, r.width, r.height, r.fps, r.video_path)
                     for r in sample]
    y = np.array([r.label for r in sample])
    pl = predict(model, LandmarkDataset(sample, pre), device).argmax(1)
    pt = predict(model, LandmarkDataset(tasks_records, pre), device).argmax(1)
    cl, ct = pl == y, pt == y
    acc = {"legacy_top1": round(float(cl.mean()), 4), "tasks_top1": round(float(ct.mean()), 4),
           "same_prediction": round(float((pl == pt).mean()), 4),
           "only_legacy_correct": int((cl & ~ct).sum()), "only_tasks_correct": int((~cl & ct).sum())}

    result = {"protocol": __doc__.split("Usage")[0].strip(), "run": RUN, "videos": len(sample), "frames": frames,
              "mediapipe": "0.10.21 (legacy solutions.holistic vs tasks HolisticLandmarker, holistic_landmarker.task float16/1)",
              "parts": parts, "accuracy": acc}
    out = ROOT / "experiments" / "mediapipe_backends.json"
    out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({"parts": parts, "accuracy": acc}, indent=2))
    print(f"-> {out}")


if __name__ == "__main__":
    torch.set_grad_enabled(False)
    main()
