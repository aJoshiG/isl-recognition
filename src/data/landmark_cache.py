"""A one-file cache of SELECTED landmarks, so large datasets load in seconds instead of minutes.

Reading the 94k Kaggle parquet files takes ~4-20 ms each (~10-30 min in total); selecting the
~100-point subset and normalising takes < 1 ms. So the cache stores the output of
preprocessing step 1 only (``Preprocessor.select``: raw MediaPipe coordinates of the chosen
points, NaN = missing), and every later step (aspect correction, normalisation, optional
trimming, mirroring, augmentation) still runs from the same code at load time. Changing
any of those needs no rebuild. Changing the landmark SUBSET does: the cache records its
point indices, and :class:`LandmarkCache` refuses to serve a Preprocessor with different ones.

Layout on disk (``<dir>/``):
    points.npy   [total_frames, L, 3] float32, all clips concatenated (memory-mapped on load)
    offsets.npy  [num_clips + 1] int64, clip i is points[offsets[i]:offsets[i+1]]
    keys.txt     one clip key per line (the path relative to the dataset root), same order
    meta.json    point indices, source, number of clips and frames
"""

from __future__ import annotations

import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from tqdm import tqdm

from src.data.landmark_io import load_landmarks


def _read_selected(task: tuple[str, np.ndarray]) -> np.ndarray:
    path, indices = task
    return load_landmarks(path)[:, indices]


def build_cache(paths: list[Path], keys: list[str], lengths: list[int], indices: np.ndarray, out_dir: Path,
                workers: int = 8, source: str = "") -> None:
    """Read every clip, keep ``indices``, and stream it into one memory-mapped file.

    ``lengths`` (frames per clip, from the dataset index) fixes the file size up front, so
    memory stays flat; each clip's real length is checked against it.
    """
    if not len(paths) == len(keys) == len(lengths):
        raise ValueError("paths, keys and lengths differ in length")
    out_dir.mkdir(parents=True, exist_ok=True)
    offsets = np.concatenate([[0], np.cumsum(lengths)]).astype(np.int64)
    tmp = out_dir / "points.tmp.npy"
    out = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.float32, shape=(int(offsets[-1]), len(indices), 3))
    with ProcessPoolExecutor(workers) as pool:
        tasks = [(str(p), indices) for p in paths]
        for i, arr in enumerate(tqdm(pool.map(_read_selected, tasks, chunksize=64), total=len(paths),
                                     desc=f"cache {out_dir.name}")):
            if arr.shape[0] != lengths[i]:
                raise ValueError(f"{keys[i]}: index says {lengths[i]} frames, file has {arr.shape[0]}")
            out[offsets[i] : offsets[i + 1]] = arr
    out.flush()
    del out
    tmp.replace(out_dir / "points.npy")
    np.save(out_dir / "offsets.npy", offsets)
    (out_dir / "keys.txt").write_text("\n".join(keys) + "\n", encoding="utf-8")
    (out_dir / "meta.json").write_text(json.dumps({
        "indices": [int(i) for i in indices], "clips": len(keys), "frames": int(offsets[-1]),
        "source": source}, indent=2), encoding="utf-8")


class LandmarkCache:
    """Read access to a cache written by :func:`build_cache`."""

    def __init__(self, cache_dir: Path) -> None:
        self.dir = Path(cache_dir)
        meta_path = self.dir / "meta.json"
        if not meta_path.exists():
            raise FileNotFoundError(f"no landmark cache at {self.dir}")
        self.meta = json.loads(meta_path.read_text(encoding="utf-8"))
        self.indices = np.array(self.meta["indices"])
        self.points = np.load(self.dir / "points.npy", mmap_mode="r")
        self.offsets = np.load(self.dir / "offsets.npy")
        keys = (self.dir / "keys.txt").read_text(encoding="utf-8").splitlines()
        self.row = {k: i for i, k in enumerate(keys)}
        if len(self.row) != len(keys) or len(keys) + 1 != len(self.offsets):
            raise ValueError(f"corrupt cache at {self.dir}")

    def check_indices(self, indices: np.ndarray) -> None:
        if not np.array_equal(self.indices, indices):
            raise ValueError(f"cache {self.dir} was built for a different landmark subset; rebuild it")

    def __contains__(self, key: str) -> bool:
        return key in self.row

    def get(self, key: str) -> np.ndarray:
        """Selected landmarks ``[T, L, 3]`` (a copy, safe to modify)."""
        i = self.row[key]
        return np.array(self.points[self.offsets[i] : self.offsets[i + 1]])
