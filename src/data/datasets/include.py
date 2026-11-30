"""INCLUDE-specific helpers: parsing video paths into (category, sign, label key).

INCLUDE paths look like ``Adjectives/1. loud/MVI_5177.MOV``. A few signs keep extra clips
in a subfolder, e.g. ``Adjectives/5. Beautiful/Extra/MVI_9573.MOV``, so the sign is always
the folder directly under the category, never the last folder.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from src.data.dataset import ClipRecord

_NUMBER_PREFIX = re.compile(r"^\s*\d+\.\s*")
_NON_ALNUM = re.compile(r"[^a-z0-9]")


@dataclass(frozen=True)
class IncludeVideo:
    path: str      # relative path inside the dataset, e.g. "Adjectives/1. loud/MVI_5177.MOV"
    category: str  # "Adjectives"
    sign: str      # human-readable sign name, e.g. "loud"
    label_key: str  # key into the official label maps, e.g. "loud", "cellphone"


def label_key(sign_folder: str) -> str:
    """Map a sign folder name to the official label-map key.

    ``"54. Cell phone"`` -> ``"cellphone"``, ``"Second (Number)"`` -> ``"secondnumber"``.
    """
    return _NON_ALNUM.sub("", _NUMBER_PREFIX.sub("", sign_folder).lower())


def parse_include_path(path: str) -> IncludeVideo:
    parts = path.replace("\\", "/").strip("/").split("/")
    if len(parts) < 3:
        raise ValueError(f"unexpected INCLUDE path: {path}")
    category, sign_folder = parts[0], parts[1]
    return IncludeVideo(
        path="/".join(parts),
        category=category,
        sign=_NUMBER_PREFIX.sub("", sign_folder).strip(),
        label_key=label_key(sign_folder),
    )


# ---------------------------------------------------------------------------------------
# Loading INCLUDE samples for training / evaluation.
# ---------------------------------------------------------------------------------------

_ROOT = Path(__file__).resolve().parents[3]
LANDMARKS_DIR = _ROOT / "data" / "landmarks" / "include"
SPLITS_DIR = _ROOT / "data" / "raw" / "include" / "splits"


def include_labels(subset: str, exclude: list[str] | None = None) -> list[str]:
    """Class names (official label-map keys) in official index order, minus ``exclude``."""
    label_map = json.loads((SPLITS_DIR / f"label_map_{subset}.json").read_text(encoding="utf-8"))
    names = [k for k, _ in sorted(label_map.items(), key=lambda kv: kv[1])]
    exclude_set = set(exclude or [])
    unknown = exclude_set - set(names)
    if unknown:
        raise ValueError(f"excluded signs not in {subset}: {sorted(unknown)}")
    return [n for n in names if n not in exclude_set]


FOLDS_DIR = _ROOT / "experiments"


def signer_fold_split(subset: str, fold: int) -> pd.DataFrame:
    """Per-video split for signer-independent fold ``fold``: columns video_path, split.

    In fold k: test = signers of fold k, val = fold (k+1) mod K, train = all other folds.
    Folds are frozen in experiments/signer_folds_<subset>.csv (scripts/make_signer_folds.py).
    """
    folds = pd.read_csv(FOLDS_DIR / f"signer_folds_{subset}.csv")
    k = int(folds.fold.max()) + 1
    if not 0 <= fold < k:
        raise ValueError(f"fold must be in [0, {k}), got {fold}")
    split = np.where(folds.fold == fold, "test", np.where(folds.fold == (fold + 1) % k, "val", "train"))
    return pd.DataFrame({"video_path": folds.video_path, "split": split, "signer": folds.signer})


def load_include(subset: str, split: str, labels: list[str], fold: int | None = None) -> list[ClipRecord]:
    """Records for one split of ``subset`` ("include50" or "include").

    ``split="all"`` returns every clip (all signers, official parts ignored).
    ``fold=None`` uses the official split; ``fold=k`` uses signer-independent fold k (see
    :func:`signer_fold_split`). Only signs in ``labels`` are returned, so passing the labels
    without the few-shot holdout gives a model that never sees those signs. A video's official
    split comes from the list of THIS subset only (the INCLUDE-50 and INCLUDE splits are not nested).
    """
    if split not in {"train", "val", "test", "all"}:
        raise ValueError(split)
    meta = pd.read_csv(LANDMARKS_DIR / "metadata.csv")
    if split == "all":  # every clip of every signer (the final demo model)
        in_split = pd.Series(True, index=meta.index)
    elif fold is None:
        in_split = meta[f"split_{subset}"] == split
    else:
        fs = signer_fold_split(subset, fold)
        in_split = meta.video_path.isin(fs.video_path[fs.split == split])
    rows = meta[in_split & meta.label_key.isin(labels)]
    index = {name: i for i, name in enumerate(labels)}
    return [
        ClipRecord(path=LANDMARKS_DIR / r.landmarks_path, label=index[r.label_key], width=int(r.width),
                   height=int(r.height), fps=float(r.fps), video_path=r.video_path)
        for r in rows.itertuples()
    ]


IDLE_SEGMENTS_CSV = _ROOT / "experiments" / "idle_segments_include.csv"


def no_sign_records(records: list[ClipRecord], label: int, min_frames: int, preprocessing: dict) -> list[ClipRecord]:
    """Open-set "no sign" samples: the idle segments (before / after the sign) of ``records``.

    Each record contributes up to two samples, one per idle segment at least ``min_frames`` long.
    Segment boundaries come from experiments/idle_segments_include.csv
    (scripts/find_idle_segments.py); the file must have been made with the same trimming rule.
    """
    idle = pd.read_csv(IDLE_SEGMENTS_CSV).set_index("video_path")
    trim = preprocessing["trim_idle"]
    if not (np.isclose(idle.threshold.iloc[0], trim["threshold"]) and idle.margin_frames.iloc[0] == trim["margin_frames"]):
        raise ValueError("idle_segments_include.csv was made with another trim_idle rule; rerun scripts/find_idle_segments.py")
    out = []
    for r in records:
        for seg in ("idle_before", "idle_after"):
            if idle.at[r.video_path, seg] >= min_frames:
                out.append(ClipRecord(path=r.path, label=label, width=r.width, height=r.height, fps=r.fps,
                                      video_path=r.video_path, mirror=r.mirror, segment=seg))
    return out
