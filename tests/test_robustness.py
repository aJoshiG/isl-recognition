"""Helpers of experiments/robustness.py: frame-rate simulation and hand dropout."""

import importlib.util
from pathlib import Path

import numpy as np

from src.data.preprocessing import Preprocessor
from src.utils import load_config

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("robustness", ROOT / "experiments" / "robustness.py")
rob = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rob)


def test_subsample_takes_the_nearest_frame_at_each_tick() -> None:
    pts = np.arange(26, dtype=np.float32)[:, None, None] * np.ones((1, 2, 3), np.float32)  # 1 s at 25 fps
    frames, times = rob.subsample(pts, 12.5)
    assert frames[:, 0, 0].tolist() == list(range(0, 26, 2))
    np.testing.assert_allclose(times, np.arange(0, 26, 2) / 25)
    assert len(rob.subsample(pts, 10)[0]) == 11  # 0, 0.1, ... 1.0 s


def test_grid_interpolation_restores_25fps_and_keeps_missing_values() -> None:
    pts = np.arange(26, dtype=np.float32)[:, None, None] * np.ones((1, 2, 3), np.float32)
    frames, times = rob.subsample(pts, 12.5)
    back = rob.to_grid(frames, times, 25.0)
    # the last 12.5 fps tick is at 0.96 s, so the rebuilt 25 fps grid has 25 frames (0 .. 0.96 s)
    np.testing.assert_allclose(back[:, 0, 0], np.arange(25), atol=1e-5)  # linear motion is recovered exactly
    frames = frames.copy()
    frames[3] = np.nan
    back = rob.to_grid(frames, times, 25.0)
    # Missing tick 3 (t = 0.24 s) blanks grid frames 4-7: everything interpolated from it, including frame 4,
    # which sits on tick 2 with weight 0 on tick 3 (NaN * 0 = NaN, exactly as in web/js/live.js).
    assert np.isnan(back[4:8, 0, 0]).all() and not np.isnan(back[[3, 8], 0, 0]).any()


def test_hand_dropout_only_touches_hands() -> None:
    pre = Preprocessor(load_config("data")["preprocessing"])
    pts = np.random.default_rng(0).random((40, pre.num_landmarks, 3)).astype(np.float32)
    out, fps = rob.drop_hand("left_hand")(pts, 25.0, np.random.default_rng(0), pre)
    lh = pre.layout.parts["left_hand"]
    assert np.isnan(out[:, lh]).all() and fps == 25.0
    others = np.ones(pre.num_landmarks, bool)
    others[lh] = False
    np.testing.assert_array_equal(out[:, others], pts[:, others])
    out, _ = rob.drop_random_frames(0.5)(pts, 25.0, np.random.default_rng(0), pre)
    share = np.isnan(out[:, lh.start, 0]).mean()
    assert 0.25 < share < 0.75
    out, _ = rob.drop_gap(0.25)(pts, 25.0, np.random.default_rng(0), pre)
    gap = np.flatnonzero(np.isnan(out[:, lh.start, 0]))
    assert len(gap) == 10 and (np.diff(gap) == 1).all()
