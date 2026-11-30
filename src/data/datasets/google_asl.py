"""Google Isolated Sign Language Recognition (Kaggle ``asl-signs``): ASL, used for pretraining only.

The data already comes as MediaPipe Holistic landmarks, one parquet file per clip
(``train_landmark_files/<participant_id>/<sequence_id>.parquet``), 250 signs, 21 participants.
We read the parquet files directly (see :mod:`src.data.landmark_io`) instead of converting
them to ``.npy``. Reading is ~4 ms per file, and a converted copy would take ~23 GB of disk.

Three facts about the source videos are NOT in the files and must be supplied by config
(``datasets.google_asl`` in configs/data.yaml):

* ``frame_size``: the video width and height. Needed for the aspect correction in
  preprocessing (MediaPipe divides x by width and y by height).
* ``fps``: needed so velocities are per second, like INCLUDE's.
* ``mirror``: how to find left-dominant clips, which are mirrored (with the left/right swap)
  so the dominant hand matches INCLUDE's (``right_hand``). See :func:`mirror_decisions`.

``scripts/index_asl.py`` writes ``data/landmarks/asl_signs/metadata.csv`` (one row per clip:
frame count, detection rates). The loader reads that index rather than scanning 94k files.

Split: the competition's test set is private, so we split ``train.csv`` ourselves BY
PARTICIPANT. The validation participants (used only for early stopping during pretraining)
are frozen in config, so validation accuracy measures transfer to unseen signers, as on INCLUDE.

Participant labels: the repository never names Kaggle participant IDs. Config, results and
docs use neutral labels P01..P21, assigned in ascending order of the Kaggle ID
(:func:`participant_labels`). The mapping itself is written only next to the index, in the
gitignored data folder (``participant_labels.csv``).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.data.dataset import ClipRecord

_ROOT = Path(__file__).resolve().parents[3]


def _path(cfg: dict[str, Any], key: str) -> Path:
    return _ROOT / cfg[key]


def asl_labels(cfg: dict[str, Any]) -> list[str]:
    """The 250 sign names in the official prediction-index order."""
    label_map = json.loads((_path(cfg, "root") / "sign_to_prediction_index_map.json").read_text(encoding="utf-8"))
    return [k for k, _ in sorted(label_map.items(), key=lambda kv: kv[1])]


def asl_index(cfg: dict[str, Any]) -> pd.DataFrame:
    """The per-clip index written by scripts/index_asl.py."""
    path = _path(cfg, "index")
    if not path.exists():
        raise FileNotFoundError(f"{path} not found; run scripts/index_asl.py first")
    return pd.read_csv(path)


PARTICIPANT_LABELS_FILE = "participant_labels.csv"  # written beside the index (gitignored data/)


def participant_labels(participant_ids: Any) -> dict[int, str]:
    """Neutral labels for Kaggle participant IDs: P01, P02, ... in ascending ID order.

    Deterministic, so it needs no stored state, and the label order equals the old sorted-ID
    order (the frozen validation choice, made on sorted IDs, picks the same participants).
    """
    ids = sorted({int(p) for p in participant_ids})
    width = max(2, len(str(len(ids))))
    return {pid: f"P{i:0{width}d}" for i, pid in enumerate(ids, 1)}


def save_participant_labels(index: pd.DataFrame, index_path: Path) -> Path:
    """Write the ID -> label mapping beside the index (data/, never committed)."""
    labels = participant_labels(index.participant_id)
    out = Path(index_path).parent / PARTICIPANT_LABELS_FILE
    pd.DataFrame({"participant": list(labels.values()), "participant_id": list(labels)}).to_csv(out, index=False)
    return out


def participant_split(index: pd.DataFrame, val_participants: list[str]) -> pd.Series:
    """'train' or 'val' per clip; whole participants go to validation (given as P-labels)."""
    label = index.participant_id.map(participant_labels(index.participant_id))
    unknown = set(val_participants) - set(label)
    if unknown:
        raise ValueError(f"validation participants not in the data: {sorted(unknown)}")
    return label.isin(val_participants).map({True: "val", False: "train"})


def mirror_decisions(index: pd.DataFrame, margin: float) -> pd.Series:
    """True for clips whose dominant hand is MediaPipe's ``left_hand``; these get mirrored.

    In these phone videos the non-dominant hand usually hangs below the frame, so the
    dominant hand is the one DETECTED more often. A clip decides for itself when the two
    detection rates differ by at least ``margin``. Otherwise (both hands visible, or
    neither) it follows its participant's majority over the clips that did decide.

    Per clip rather than per participant: one participant (P15) switches hands from clip
    to clip (no sign is signed consistently with one hand), so no single per-participant
    choice is right for them. For the other participants the two rules almost coincide.
    """
    diff = index.detected_left_hand - index.detected_right_hand
    vote = pd.Series(np.select([diff >= margin, diff <= -margin], [1.0, 0.0], np.nan), index=index.index)
    majority = vote.groupby(index.participant_id).transform("mean") > 0.5
    return pd.Series(np.where(vote.isna(), majority, vote == 1.0), index=index.index)


def load_google_asl(cfg: dict[str, Any], split: str, labels: list[str] | None = None) -> list[ClipRecord]:
    """Records for ``split`` ("train", "val" or "all"); ``cfg`` is ``datasets.google_asl``.

    ``labels`` defaults to all 250 signs; clips of signs not in it are dropped.
    """
    if split not in {"train", "val", "all"}:
        raise ValueError(split)
    if cfg.get("frame_size") is None or cfg.get("fps") is None:
        raise ValueError("datasets.google_asl.frame_size and .fps must be set in configs/data.yaml "
                         "(they are measured, not known; see the ASL distribution check)")
    width, height = (int(v) for v in cfg["frame_size"])
    labels = labels if labels is not None else asl_labels(cfg)

    index = asl_index(cfg)
    index = index.assign(mirror=mirror_decisions(index, float(cfg["mirror"]["margin"])))
    if split != "all":
        index = index[participant_split(index, cfg["val_participants"]) == split]
    index = index[index.sign.isin(labels)]
    label_of = {name: i for i, name in enumerate(labels)}
    root = _path(cfg, "root")
    return [
        ClipRecord(path=root / r.path, label=label_of[r.sign], width=width, height=height,
                   fps=float(cfg["fps"]), video_path=r.path, mirror=bool(r.mirror))
        for r in index.itertuples()
    ]
