"""Open-set "no sign" samples: exactly the frames trimming removes, never a raised wrist."""

from __future__ import annotations

import numpy as np
import pytest

from src.data.preprocessing import OFFSETS, Preprocessor, active_segment, idle_segments, normalize, trim_idle
from src.utils import load_config

W, H = 1920, 1080


@pytest.fixture(scope="module")
def pre() -> Preprocessor:
    cfg = load_config("data")["preprocessing"]
    cfg["trim_idle"]["enabled"] = True
    return Preprocessor(cfg)


def _clip(t: int = 40, active: tuple[int, int] = (12, 30)) -> np.ndarray:
    """Shoulders at y=0.4, 0.1 apart (unit = 0.1 image heights after aspect correction). Wrists hang
    far below (rest) except in ``active`` frames, where the right wrist is at shoulder height."""
    raw = np.full((t, 543, 3), 0.5, dtype=np.float32)
    raw[..., 2] = 0.0
    p = OFFSETS["pose"]
    raw[:, p + 11, :2] = (0.5 + 0.05 * H / W, 0.4)
    raw[:, p + 12, :2] = (0.5 - 0.05 * H / W, 0.4)
    raw[:, p + 15, :2] = (0.55, 0.7)  # 3 shoulder widths below the shoulders: idle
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


def test_no_sign_segment_has_no_active_frame(pre: Preprocessor) -> None:
    for segment in ("idle_before", "idle_after"):
        pts = pre.prepare(_clip(), W, H, segment)
        assert len(pts) > 0
        assert active_segment(pts, pre.layout, pre.cfg["trim_idle"]["threshold"]) is None


def test_full_segment_is_unchanged_by_the_new_argument(pre: Preprocessor) -> None:
    raw = _clip()
    np.testing.assert_array_equal(pre.prepare(raw, W, H), pre.prepare(raw, W, H, "full"))


def test_clip_without_active_frame_has_no_idle_segments(pre: Preprocessor) -> None:
    raw = _clip(active=(5, 4))  # empty range: never raised
    pts = normalize(pre.select(raw), pre.layout, W, H)
    seg = idle_segments(pts, pre.layout, -1.35, 2)
    assert all(b - a == 0 for a, b in seg.values())
