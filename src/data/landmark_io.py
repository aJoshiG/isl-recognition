"""Read a landmark clip from disk into the shared ``[T, 543, 3]`` float32 format (NaN = missing).

Two on-disk formats exist:

* ``.npy``: written by our extractor (INCLUDE, or any other video run through it). Already ``[T, 543, 3]``.
* ``.parquet``: the Kaggle ``asl-signs`` files. Long format, one row per (frame, landmark), with
  columns ``frame, type, landmark_index, x, y, z``. A part MediaPipe missed is present as
  rows with NaN coordinates.

The parquet reader does not trust the row order in the file. It places every row by its
``(type, landmark_index)`` into the slot our layout uses, so a reordered file still gives
the right array. Missing frame numbers (none were seen in a 300-clip sample, but the format
allows them) become all-NaN frames, which keeps the timing correct.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

# Same order as src/data/landmarks.PARTS and the Kaggle files: face, left hand, pose, right hand.
# Kept here as plain data so reading parquet does not import MediaPipe.
PART_OFFSETS = {"face": 0, "left_hand": 468, "pose": 489, "right_hand": 522}
PART_SIZES = {"face": 468, "left_hand": 21, "pose": 33, "right_hand": 21}
NUM_LANDMARKS = 543

_PARQUET_COLUMNS = ["frame", "type", "landmark_index", "x", "y", "z"]


def read_parquet_landmarks(path: str | Path) -> np.ndarray:
    """Kaggle ``asl-signs`` parquet -> ``[T, 543, 3]`` float32, T = last frame - first frame + 1."""
    df = pd.read_parquet(path, columns=_PARQUET_COLUMNS)
    if df.empty:
        raise ValueError(f"empty landmark file: {path}")
    unknown = set(df["type"].unique()) - PART_OFFSETS.keys()
    if unknown:
        raise ValueError(f"{path}: unknown landmark types {sorted(unknown)}")

    offset = df["type"].map(PART_OFFSETS).to_numpy()
    size = df["type"].map(PART_SIZES).to_numpy()
    idx = df["landmark_index"].to_numpy().astype(np.int64)
    if (idx < 0).any() or (idx >= size).any():
        raise ValueError(f"{path}: landmark_index out of range for its part")

    frames = df["frame"].to_numpy().astype(np.int64)
    first = frames.min()
    t = int(frames.max() - first + 1)
    out = np.full((t, NUM_LANDMARKS, 3), np.nan, dtype=np.float32)
    rows, cols = frames - first, offset + idx
    if pd.Series(rows * NUM_LANDMARKS + cols).duplicated().any():
        raise ValueError(f"{path}: duplicate (frame, landmark) rows")
    out[rows, cols] = df[["x", "y", "z"]].to_numpy(dtype=np.float32)
    return out


def load_landmarks(path: str | Path) -> np.ndarray:
    """Load any supported clip file as ``[T, 543, 3]`` float32."""
    path = Path(path)
    if path.suffix == ".npy":
        arr = np.load(path)
    elif path.suffix == ".parquet":
        arr = read_parquet_landmarks(path)
    else:
        raise ValueError(f"unsupported landmark file type: {path}")
    if arr.ndim != 3 or arr.shape[1:] != (NUM_LANDMARKS, 3):
        raise ValueError(f"{path}: expected [T, {NUM_LANDMARKS}, 3], got {arr.shape}")
    return arr.astype(np.float32, copy=False)
