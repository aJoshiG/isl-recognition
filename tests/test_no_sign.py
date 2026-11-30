"""Open-set "no sign" samples: rest frames and sign transitions, processed like a live window."""

from __future__ import annotations

from collections import Counter

import numpy as np
import pandas as pd
import pytest

from src.data.datasets.include import IDLE_SEGMENTS_CSV, include_labels, load_include, no_sign_records
from src.data.preprocessing import OFFSETS, Preprocessor, active_segment, idle_segments, normalize, trim_idle
from src.utils import load_config

W, H = 1920, 1080


@pytest.fixture(scope="module")
def pre() -> Preprocessor:
    cfg = load_config("data")["preprocessing"]
    cfg["trim_idle"]["enabled"] = True
    return Preprocessor(cfg)


def _clip(t: int = 40, active: tuple[int, int] = (12, 30)) -> np.ndarray:
    """Shoulders at y=0.4, one shoulder width = 0.1 image heights. Wrists hang 3 shoulder widths
    below (rest) except in ``active`` frames, where the right wrist is at shoulder height."""
    raw = np.full((t, 543, 3), 0.5, dtype=np.float32)
    raw[..., 2] = 0.0
    p = OFFSETS["pose"]
    raw[:, p + 11, :2] = (0.5 + 0.05 * H / W, 0.4)
    raw[:, p + 12, :2] = (0.5 - 0.05 * H / W, 0.4)
    raw[:, p + 15, :2] = (0.55, 0.7)
    raw[:, p + 16, :2] = (0.45, 0.7)
    raw[active[0]:active[1] + 1, p + 16, 1] = 0.4
    return raw


def test_idle_segments_are_the_complement_of_the_trimmed_clip(pre: Preprocessor) -> None:
    cfg = pre.cfg["trim_idle"]
    pts = normalize(pre.select(_clip()), pre.layout, W, H)
    seg = idle_segments(pts, pre.layout, cfg["threshold"], cfg["margin_frames"])
    kept = trim_idle(pts, pre.layout, cfg["threshold"], cfg["margin_frames"])
    (b0, b1), (a0, a1) = seg["idle_before"], seg["idle_after"]
    assert (b0, b1, a1) == (0, 12 - cfg["margin_frames"], len(pts))
    assert (b1 - b0) + len(kept) + (a1 - a0) == len(pts)


def test_rest_window_has_no_active_frame(pre: Preprocessor) -> None:
    sel = pre.select(_clip())[:10]
    pts = pre.prepare_selected(sel, W, H)
    assert len(pts) == 10  # no active frame: trimming keeps the window whole
    assert active_segment(pts, pre.layout, pre.cfg["trim_idle"]["threshold"]) is None


def test_onset_window_trims_to_the_start_of_the_sign(pre: Preprocessor) -> None:
    margin = pre.cfg["trim_idle"]["margin_frames"]
    sel = pre.select(_clip())               # active frames 12..30 (19 frames)
    onset = pre.prepare_selected(sel[:12 + 5], W, H)   # rest + the first 5 active frames
    full = pre.prepare_selected(sel, W, H)
    assert len(onset) == margin + 5         # margin of rest kept before the sign, nothing after
    assert len(onset) < 0.5 * len(full)


def test_no_sign_records_quota_ranges_and_determinism() -> None:
    cfg = load_config("data")
    ns = cfg["open_set"]["no_sign"]
    labels = include_labels("include", ["nice", "thin"])
    recs = load_include("include", "train", labels, 0)
    out, kinds = no_sign_records(recs, len(labels), ns, cfg["preprocessing"], n=200, seed=3)
    counts = Counter(kinds)
    assert counts["idle_before"] + counts["idle_after"] == 50  # idle_share 25%
    assert counts["onset"] == counts["offset"] == counts["fragment"] == 50
    idle = pd.read_csv(IDLE_SEGMENTS_CSV).set_index("video_path")
    lo, hi = ns["transition_fraction"]
    for r, k in zip(out, kinds):
        row = idle.loc[r.video_path]
        a, b = r.frames
        assert 0 <= a < b <= row.frames and b - a >= ns["min_frames"]
        length = row.active_end - row.active_start
        sign_frames = min(b, row.active_end) - max(a, row.active_start)
        if k in ("idle_before", "idle_after"):
            assert sign_frames <= 0
        else:  # a transition holds at most hi (40%) of the sign, rounded
            assert 0 < sign_frames <= round(hi * length) + 1
    again, _ = no_sign_records(recs, len(labels), ns, cfg["preprocessing"], n=200, seed=3)
    assert [r.frames for r in again] == [r.frames for r in out]
