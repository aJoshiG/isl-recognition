"""Google ASL (Kaggle parquet) loading: row placement, gaps, mirroring, config guards."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.data.augmentation import flip, flip_permutation
from src.data.dataset import ClipRecord, LandmarkDataset
from src.data.datasets.google_asl import load_google_asl, mirror_decisions, participant_labels, participant_split
from src.data.landmark_io import PART_OFFSETS, PART_SIZES, load_landmarks, read_parquet_landmarks
from src.data.preprocessing import Preprocessor
from src.utils import load_config

ROOT = Path(__file__).resolve().parents[1]
# Any one file of the Kaggle sample download (path not hard-coded: it would name a participant).
SAMPLE = next(iter(sorted((ROOT / "data/raw/asl_signs/sample/train_landmark_files").glob("*/*.parquet"))),
              ROOT / "missing.parquet")


def _long_df(frames: list[int], seed: int = 0) -> tuple[pd.DataFrame, dict]:
    """A Kaggle-style long table with known values; the right hand is missing in the 2nd frame."""
    rng = np.random.default_rng(seed)
    rows, truth = [], {}
    for f in frames:
        for part, n in PART_SIZES.items():
            for i in range(n):
                xyz = rng.random(3)
                if part == "right_hand" and f == frames[1]:
                    xyz = np.full(3, np.nan)
                truth[(f, PART_OFFSETS[part] + i)] = xyz
                rows.append({"frame": f, "row_id": f"{f}-{part}-{i}", "type": part,
                             "landmark_index": i, "x": xyz[0], "y": xyz[1], "z": xyz[2]})
    df = pd.DataFrame(rows).sample(frac=1.0, random_state=seed)  # shuffle: order must not matter
    return df, truth


def test_parquet_rows_land_in_the_right_slots(tmp_path: Path) -> None:
    df, truth = _long_df([5, 6, 8])
    path = tmp_path / "clip.parquet"
    df.to_parquet(path)
    arr = read_parquet_landmarks(path)
    assert arr.shape == (4, 543, 3) and arr.dtype == np.float32
    for (f, col), xyz in truth.items():
        np.testing.assert_allclose(arr[f - 5, col], xyz.astype(np.float32), equal_nan=True)
    assert np.isnan(arr[2]).all()  # frame 7 is absent from the file: a NaN frame keeps the timing
    assert np.isnan(arr[1, 522:543]).all() and not np.isnan(arr[1, :522]).any()


def test_parquet_rejects_duplicates_and_unknown_parts(tmp_path: Path) -> None:
    df, _ = _long_df([0, 1])
    dup = tmp_path / "dup.parquet"
    pd.concat([df, df.head(1)]).to_parquet(dup)
    with pytest.raises(ValueError, match="duplicate"):
        read_parquet_landmarks(dup)
    bad = tmp_path / "bad.parquet"
    df.assign(type=df["type"].replace("pose", "body")).to_parquet(bad)
    with pytest.raises(ValueError, match="unknown landmark types"):
        read_parquet_landmarks(bad)


@pytest.mark.skipif(not SAMPLE.exists(), reason="Kaggle sample file not downloaded")
def test_real_kaggle_file_matches_its_rows() -> None:
    df = pd.read_parquet(SAMPLE)
    arr = load_landmarks(SAMPLE)
    assert arr.shape == (df.frame.max() - df.frame.min() + 1, 543, 3)
    for r in df.sample(200, random_state=0).itertuples():
        got = arr[r.frame - df.frame.min(), PART_OFFSETS[r.type] + r.landmark_index]
        np.testing.assert_allclose(got, np.float32([r.x, r.y, r.z]), equal_nan=True)


def test_mirror_flag_flips_the_clip(tmp_path: Path) -> None:
    pre = Preprocessor(load_config("data")["preprocessing"])
    raw = np.random.default_rng(1).random((20, 543, 3)).astype(np.float32)
    np.save(tmp_path / "c.npy", raw)
    rec = ClipRecord(path=tmp_path / "c.npy", label=0, width=1080, height=1920, fps=30.0)
    plain = LandmarkDataset([rec], pre).points[0]
    mirrored = LandmarkDataset([ClipRecord(**{**rec.__dict__, "mirror": True})], pre).points[0]
    np.testing.assert_allclose(mirrored, flip(plain, flip_permutation(pre.layout)))


def test_split_is_by_whole_participant() -> None:
    index = pd.DataFrame({"participant_id": [30, 30, 7, 512, 512]})
    split = participant_split(index, ["P03"])  # labels follow ascending ID: 7 -> P01, 30 -> P02, 512 -> P03
    assert split.tolist() == ["train", "train", "train", "val", "val"]
    with pytest.raises(ValueError):
        participant_split(index, ["P99"])


def test_participant_labels_are_ordered_and_neutral() -> None:
    labels = participant_labels([900, 15, 120, 15])
    assert labels == {15: "P01", 120: "P02", 900: "P03"}


def test_loader_refuses_unmeasured_frame_size() -> None:
    cfg = {**load_config("data")["datasets"]["google_asl"], "frame_size": None}
    with pytest.raises(ValueError, match="frame_size"):
        load_google_asl(cfg, "train")


def test_mirror_is_decided_per_clip_with_participant_fallback() -> None:
    index = pd.DataFrame({
        "participant_id":     [1,   1,   1,   1,   2,   2],
        "detected_left_hand": [0.8, 0.7, 0.1, 0.5, 0.0, 0.4],
        "detected_right_hand": [0.0, 0.1, 0.9, 0.4, 0.9, 0.3],
    })
    # Participant 1: two left votes, one right vote, one undecided (falls back to majority: left).
    # Participant 2: one right vote, one undecided (falls back to right).
    assert mirror_decisions(index, 0.2).tolist() == [True, True, False, True, False, False]


def test_cache_gives_identical_points(tmp_path: Path) -> None:
    from src.data.landmark_cache import LandmarkCache, build_cache
    pre = Preprocessor(load_config("data")["preprocessing"])
    rng = np.random.default_rng(3)
    recs, lengths = [], []
    for i, t in enumerate([7, 1, 30]):
        raw = rng.random((t, 543, 3)).astype(np.float32)
        raw[::3, 468:489] = np.nan  # a missing hand must survive the round trip
        np.save(tmp_path / f"c{i}.npy", raw)
        recs.append(ClipRecord(path=tmp_path / f"c{i}.npy", label=i, width=1944, height=2592, fps=30.0,
                               video_path=f"clip{i}", mirror=i == 2))
        lengths.append(t)
    build_cache([r.path for r in recs], [r.video_path for r in recs], lengths, pre.layout.indices,
                tmp_path / "cache", workers=2)
    cache = LandmarkCache(tmp_path / "cache")
    direct, cached = LandmarkDataset(recs, pre), LandmarkDataset(recs, pre, cache=cache)
    for a, b in zip(direct.points, cached.points):
        np.testing.assert_array_equal(a, b)
    with pytest.raises(ValueError, match="different landmark subset"):
        cache.check_indices(pre.layout.indices[:-1])
    with pytest.raises(ValueError, match="index says"):
        build_cache([recs[0].path], ["x"], [99], pre.layout.indices, tmp_path / "bad", workers=1)
