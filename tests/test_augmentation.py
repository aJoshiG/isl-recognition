"""Augmentation correctness, above all the left/right swap in the flip."""

import numpy as np
import pytest

from src.data.augmentation import Augmenter, affine, change_speed, drop_frames, flip, flip_permutation, hand_dropout
from src.data.preprocessing import OFFSETS, Preprocessor
from src.utils import load_config


@pytest.fixture(scope="module")
def pre() -> Preprocessor:
    return Preprocessor(load_config("data")["preprocessing"])


def _points(pre: Preprocessor, t: int = 30, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.normal(0, 1, size=(t, pre.num_landmarks, 3)).astype(np.float32)


def test_flip_permutation_is_an_involution(pre: Preprocessor) -> None:
    perm = flip_permutation(pre.layout)
    assert sorted(perm.tolist()) == list(range(pre.num_landmarks))
    np.testing.assert_array_equal(perm[perm], np.arange(pre.num_landmarks))


def test_flip_twice_is_identity(pre: Preprocessor) -> None:
    perm = flip_permutation(pre.layout)
    p = _points(pre)
    np.testing.assert_allclose(flip(flip(p, perm), perm), p)


def test_flip_moves_right_hand_into_left_slot_mirrored(pre: Preprocessor) -> None:
    perm = flip_permutation(pre.layout)
    p = _points(pre)
    lh, rh = pre.layout.parts["left_hand"], pre.layout.parts["right_hand"]
    p[:, lh] = np.nan  # a one-handed (right-handed) clip
    f = flip(p, perm)
    assert np.isnan(f[:, rh]).all()
    np.testing.assert_allclose(f[:, lh, 0], -p[:, rh, 0])
    np.testing.assert_allclose(f[:, lh, 1:], p[:, rh, 1:])


def test_flip_swaps_shoulders(pre: Preprocessor) -> None:
    perm = flip_permutation(pre.layout)
    p = _points(pre)
    f = flip(p, perm)
    ls, rs = pre.layout.l_shoulder, pre.layout.r_shoulder
    np.testing.assert_allclose(f[:, ls, 0], -p[:, rs, 0])


def test_symmetric_pose_is_unchanged_by_flip(pre: Preprocessor) -> None:
    # Build a perfectly mirror-symmetric body from a real-ish layout: each point and its
    # partner at (x, y) and (-x, y). Flipping must give the same array back.
    perm = flip_permutation(pre.layout)
    rng = np.random.default_rng(1)
    p = np.zeros((1, pre.num_landmarks, 3), dtype=np.float32)
    for i in range(pre.num_landmarks):
        j = perm[i]
        if j > i:
            xy = rng.normal(size=2)
            p[0, i, :2] = xy
            p[0, j, :2] = (-xy[0], xy[1])
        elif j == i:
            p[0, i, :2] = (0.0, rng.normal())
    np.testing.assert_allclose(flip(p, perm), p, atol=1e-6)


def test_affine_keeps_nan_and_distances_scale_uniformly(pre: Preprocessor) -> None:
    p = _points(pre)
    p[3, 5] = np.nan
    rng = np.random.default_rng(0)
    a = affine(p, rng, max_rot_deg=15, scale_range=(1.1, 1.1), max_shift=0.0)
    assert np.isnan(a[3, 5]).all()
    d0 = np.linalg.norm(p[0, 0, :2] - p[0, 1, :2])
    d1 = np.linalg.norm(a[0, 0, :2] - a[0, 1, :2])
    assert d1 == pytest.approx(1.1 * d0, rel=1e-5)


def test_speed_and_frame_drop_change_length(pre: Preprocessor) -> None:
    p = _points(pre, t=60)
    assert change_speed(p, 1.25).shape[0] == 48
    assert change_speed(p, 0.8).shape[0] == 75
    d = drop_frames(p, np.random.default_rng(0), max_fraction=0.5)
    assert 30 <= d.shape[0] <= 60


def test_hand_dropout_only_blanks_one_hand(pre: Preprocessor) -> None:
    p = _points(pre)
    out = hand_dropout(p, np.random.default_rng(0), pre.layout, max_span_fraction=0.4)
    changed = np.isnan(out).any(axis=(0, 2))
    lh, rh = pre.layout.parts["left_hand"], pre.layout.parts["right_hand"]
    blanked = set(np.flatnonzero(changed).tolist())
    assert blanked in (set(range(lh.start, lh.stop)), set(range(rh.start, rh.stop)))


def test_full_pipeline_with_augmentation_gives_valid_input(pre: Preprocessor) -> None:
    aug = Augmenter(load_config("train")["augmentation"], pre.layout)
    rng = np.random.default_rng(0)
    raw = np.random.default_rng(2).uniform(0.3, 0.7, size=(70, 543, 3)).astype(np.float32)
    raw[:, OFFSETS["pose"] + 11, :2] = (0.55, 0.4)
    raw[:, OFFSETS["pose"] + 12, :2] = (0.45, 0.4)
    base = pre.prepare(raw, 1920, 1080)
    for _ in range(50):
        x, mask = pre.finalize(aug(base, rng), fps=25.0)
        assert x.shape == (pre.num_frames, pre.feature_dim) and np.isfinite(x).all() and mask.any()
