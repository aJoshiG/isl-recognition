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


def load_include(subset: str, split: str, labels: list[str]) -> list[ClipRecord]:
    """Records for one official split of ``subset`` ("include50" or "include").

    Only signs in ``labels`` are returned, so passing the labels without the few-shot holdout
    gives a model that never sees those signs. A video's split comes from the official list
    of THIS subset only (the INCLUDE-50 and INCLUDE splits are not nested).
    """
    if split not in {"train", "val", "test"}:
        raise ValueError(split)
    meta = pd.read_csv(LANDMARKS_DIR / "metadata.csv")
    rows = meta[(meta[f"split_{subset}"] == split) & meta.label_key.isin(labels)]
    index = {name: i for i, name in enumerate(labels)}
    return [
        ClipRecord(path=LANDMARKS_DIR / r.landmarks_path, label=index[r.label_key], width=int(r.width),
                   height=int(r.height), fps=float(r.fps), video_path=r.video_path)
        for r in rows.itertuples()
    ]
