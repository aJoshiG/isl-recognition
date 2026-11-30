"""Dataset-agnostic PyTorch dataset: landmark clips -> ``(x [N, F], mask [N], label)``.

Each dataset (INCLUDE, Google ASL, a future FDMSE-ISL, a self-recorded webcam set) only has
to produce a list of :class:`ClipRecord`. Everything after that (subset selection,
normalisation, augmentation, features) is shared, which keeps the pipeline dataset-agnostic.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from src.data.augmentation import Augmenter, flip, flip_permutation
from src.data.landmark_cache import LandmarkCache
from src.data.landmark_io import load_landmarks
from src.data.preprocessing import Preprocessor


@dataclass(frozen=True)
class ClipRecord:
    path: Path        # .npy or .parquet file, [T, 543, 3] MediaPipe Holistic landmarks, NaN = missing
    label: int
    width: int        # source video size, for the aspect-ratio correction
    height: int
    fps: float
    video_path: str = ""
    # Mirror the clip (negate x, swap left/right) before anything else. Used to turn a
    # left-handed signer into a right-handed one so all data shares one dominant hand.
    mirror: bool = False
    # Optional [start, end) frame range of the raw clip. The slice is cut BEFORE normalisation
    # and trimming, so it is processed exactly like a live webcam window. Used for the open-set
    # "no sign" samples (rest frames, and the start / end / a fragment of a sign).
    frames: tuple[int, int] | None = None


def few_shot_subset(records: list[ClipRecord], shots: int, seed: int) -> list[ClipRecord]:
    """Keep at most ``shots`` clips per class, chosen at random with ``seed``.

    The draws are **nested**: with the same seed, the 1-shot set is inside the 3-shot set, which
    is inside the 5-shot set, so a larger k only ever adds clips. The choice depends on the
    seed alone, so a from-scratch run and an ASL-pretrained run with the same seed see exactly
    the same clips (a paired comparison). A class with fewer than ``shots`` clips keeps them all.
    """
    if shots < 1:
        raise ValueError(f"shots must be >= 1, got {shots}")
    rng = np.random.default_rng(seed)
    by_class: dict[int, list[ClipRecord]] = {}
    for r in sorted(records, key=lambda r: r.video_path):  # file order must not matter
        by_class.setdefault(r.label, []).append(r)
    out: list[ClipRecord] = []
    for label in sorted(by_class):
        clips = by_class[label]
        out.extend(clips[i] for i in rng.permutation(len(clips))[:shots])
    return out


class LandmarkDataset(Dataset):
    """Loads every clip once (they are small) and builds features on the fly.

    Normalised landmarks are cached in memory. Augmentation (training only) and feature
    building run per ``__getitem__``, so every epoch sees a different augmented version.
    """

    def __init__(self, records: list[ClipRecord], pre: Preprocessor,
                 augmenter: Augmenter | None = None, seed: int = 0, cache: LandmarkCache | None = None,
                 store_dtype: type = np.float32) -> None:
        """``cache``: optional :class:`LandmarkCache` keyed by ``ClipRecord.video_path``. It holds
        the selected points only, so the result is identical to reading the files.
        ``store_dtype``: dtype of the cached points in memory (float16 halves memory for large
        datasets); every computation still runs in float32."""
        self.records = records
        self.pre = pre
        self.augmenter = augmenter
        self.rng = np.random.default_rng(seed)
        perm = flip_permutation(pre.layout)
        if cache is not None:
            cache.check_indices(pre.layout.indices)
        self.points = []
        for r in records:
            sel = cache.get(r.video_path) if cache is not None else pre.select(load_landmarks(r.path))
            if r.frames is not None:
                sel = sel[r.frames[0]:r.frames[1]]
                if len(sel) == 0:
                    raise ValueError(f"empty frame range {r.frames}: {r.video_path}")
            pts = pre.prepare_selected(sel, r.width, r.height)
            self.points.append((flip(pts, perm) if r.mirror else pts).astype(store_dtype))

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, i: int) -> tuple[torch.Tensor, torch.Tensor, int]:
        pts = self.points[i].astype(np.float32)
        if self.augmenter is not None:
            pts = self.augmenter(pts, self.rng)
        x, mask = self.pre.finalize(pts, self.records[i].fps)
        return torch.from_numpy(x), torch.from_numpy(mask), self.records[i].label

    @property
    def labels(self) -> np.ndarray:
        return np.array([r.label for r in self.records])
