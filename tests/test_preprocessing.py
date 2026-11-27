"""Preprocessing properties the model, and later the browser port, depend on."""

import numpy as np
import pytest

from src.data.preprocessing import OFFSETS, Preprocessor
from src.utils import load_config

W, H = 1920, 1080


@pytest.fixture(scope="module")
def pre() -> Preprocessor:
    return Preprocessor(load_config("data")["preprocessing"])


def _raw(t: int = 40, seed: int = 0) -> np.ndarray:
    """A plausible clip in image coordinates: shoulders at y=0.4, everything else nearby."""
    rng = np.random.default_rng(seed)
    raw = rng.uniform(0.3, 0.7, size=(t, 543, 3)).astype(np.float32)
    raw[..., 2] = rng.normal(0, 0.05, size=(t, 543))
    raw[:, OFFSETS["pose"] + 11, :2] = (0.55, 0.4)  # left shoulder (signer's left = image right)
    raw[:, OFFSETS["pose"] + 12, :2] = (0.45, 0.4)
    return raw


def test_layout(pre: Preprocessor) -> None:
    assert pre.num_landmarks == 102  # 21 + 21 + 9 + 51
    assert pre.layout.indices[pre.layout.l_shoulder] == OFFSETS["pose"] + 11
    assert pre.layout.indices[pre.layout.r_shoulder] == OFFSETS["pose"] + 12
    assert len(set(pre.layout.indices.tolist())) == pre.num_landmarks


def test_output_shape_and_dtype(pre: Preprocessor) -> None:
    x, mask = pre(_raw(), W, H, 25.0)
    assert x.shape == (pre.num_frames, pre.feature_dim) and x.dtype == np.float32
    assert mask.shape == (pre.num_frames,) and mask.dtype == bool
    assert np.isfinite(x).all()


def test_invariant_to_position_and_distance(pre: Preprocessor) -> None:
    raw = _raw()
    moved = raw.copy()
    moved[..., :2] = (raw[..., :2] - 0.5) * 0.6 + np.array([0.42, 0.55])  # farther away, shifted
    moved[..., 2] *= 0.6
    a, _ = pre(raw, W, H, 25.0)
    b, _ = pre(moved, W, H, 25.0)
    np.testing.assert_allclose(a, b, atol=1e-4)


def test_aspect_correction_makes_axes_isotropic(pre: Preprocessor) -> None:
    # A wrist 100 px right of the left shoulder and another 100 px below it must end up at the
    # same distance from the shoulder after normalisation.
    raw = _raw()
    ls = raw[0, OFFSETS["pose"] + 11, :2]
    raw[:, OFFSETS["pose"] + 15, :2] = (ls[0] + 100 / W, ls[1])
    raw[:, OFFSETS["pose"] + 16, :2] = (ls[0], ls[1] + 100 / H)
    pts = pre.prepare(raw, W, H)
    pose = pre.layout.parts["pose"].start
    sh, l_wr, r_wr = pts[0, pose + 1, :2], pts[0, pose + 5, :2], pts[0, pose + 6, :2]
    assert np.linalg.norm(l_wr - sh) == pytest.approx(np.linalg.norm(r_wr - sh), rel=1e-4)


def test_missing_hand_is_zero_with_presence_flag(pre: Preprocessor) -> None:
    raw = _raw()
    raw[:, 468:489] = np.nan  # left hand never detected
    x, _ = pre(raw, W, H, 25.0)
    assert np.isfinite(x).all()
    assert (x[:40, -2] == 0).all() and (x[:40, -1] == 1).all()  # presence: left=0, right=1
    lh = pre.layout.parts["left_hand"]
    assert (x[:40, lh.start * 2 : lh.stop * 2] == 0).all()


def test_short_clip_is_padded_not_stretched(pre: Preprocessor) -> None:
    x, mask = pre(_raw(t=40), W, H, 25.0)
    assert mask.sum() == 40 and mask[:40].all()
    assert (x[40:] == 0).all()


def test_long_clip_is_resampled_to_full_length(pre: Preprocessor) -> None:
    x, mask = pre(_raw(t=150), W, H, 25.0)
    assert mask.all() and x.shape[0] == pre.num_frames


def _moving_wrist_clip(t: int, fps: float, speed: float) -> np.ndarray:
    """Right-hand wrist moving right at `speed` shoulder widths per second."""
    raw = _raw(t)
    sw_x = 0.1  # shoulder width in x units (shoulders at 0.45 and 0.55)
    times = np.arange(t) / fps
    raw[:, OFFSETS["right_hand"], 0] = 0.3 + speed * sw_x * times
    raw[:, OFFSETS["right_hand"], 1] = 0.6
    return raw


@pytest.mark.parametrize(("t", "fps"), [(40, 25.0), (48, 30.0), (150, 25.0), (180, 30.0)])
def test_velocity_is_in_shoulder_widths_per_second(pre: Preprocessor, t: int, fps: float) -> None:
    # Same physical motion, whether the clip is padded or resampled, at 25 or 30 fps.
    x, mask = pre(_moving_wrist_clip(t, fps, speed=2.0), W, H, fps)
    d = pre.dims * pre.num_landmarks
    rh = pre.layout.parts["right_hand"].start
    vx = x[1:, d + rh * pre.dims][mask[1:]]
    np.testing.assert_allclose(vx, 2.0, rtol=1e-3)


def test_hand_shape_ignores_where_the_hand_is(pre: Preprocessor) -> None:
    raw = _raw()
    shifted = raw.copy()
    shifted[:, 522:543, 0] += 0.1  # move only the right hand
    a, _ = pre(raw, W, H, 25.0)
    b, _ = pre(shifted, W, H, 25.0)
    d = 2 * pre.dims * pre.num_landmarks
    rh_shape = slice(d + 21 * pre.dims, d + 42 * pre.dims)
    np.testing.assert_allclose(a[:, rh_shape], b[:, rh_shape], atol=1e-4)
    assert not np.allclose(a[:, : pre.dims * pre.num_landmarks], b[:, : pre.dims * pre.num_landmarks])


# --- idle-frame trimming (step 3b) -----------------------------------------------------------

def _clip_with_raised_frames(pre, t: int, raised: range) -> np.ndarray:
    """Normalised clip: shoulders on y = 0, wrists hanging 2 shoulder widths below, except
    in ``raised`` frames, where the right wrist is at shoulder height."""
    lay = pre.layout
    p = np.zeros((t, pre.num_landmarks, 3), dtype=np.float32)
    p[:, lay.l_shoulder, 0], p[:, lay.r_shoulder, 0] = 0.5, -0.5
    p[:, [lay.l_wrist, lay.r_wrist], 1] = 2.0
    p[list(raised), lay.r_wrist, 1] = 0.0
    return p


def test_trim_keeps_active_segment_plus_margin() -> None:
    from src.data.preprocessing import active_segment, trim_idle
    pre = Preprocessor(load_config("data")["preprocessing"])
    p = _clip_with_raised_frames(pre, 40, range(10, 21))
    assert active_segment(p, pre.layout, -1.35) == (10, 20)
    out = trim_idle(p, pre.layout, -1.35, margin=2)
    assert out.shape[0] == 15
    np.testing.assert_array_equal(out, p[8:23])
    # margin never runs past the clip; a clip with no raised frame is kept whole
    assert trim_idle(_clip_with_raised_frames(pre, 12, range(0, 12)), pre.layout, -1.35, 5).shape[0] == 12
    assert trim_idle(_clip_with_raised_frames(pre, 12, range(0)), pre.layout, -1.35, 2).shape[0] == 12


def test_trim_matches_the_distribution_analysis_on_real_clips() -> None:
    """The preprocessing trim must find the same segment the analysis measured (parity)."""
    from pathlib import Path

    import pandas as pd

    from src.data.landmark_io import load_landmarks
    from src.data.preprocessing import active_segment, normalize
    root = Path(__file__).resolve().parents[1]
    act_csv = root / "experiments/asl_distribution/include_activity.csv"
    meta_csv = root / "data/landmarks/include/metadata.csv"
    if not meta_csv.exists():
        pytest.skip("INCLUDE landmarks not extracted")
    cfg = load_config("data")["preprocessing"]
    pre = Preprocessor(cfg)
    act = pd.read_csv(act_csv).merge(pd.read_csv(meta_csv), on="video_path").sample(40, random_state=0)
    for r in act.itertuples():
        pts = normalize(pre.select(load_landmarks(root / "data/landmarks/include" / r.landmarks_path)),
                        pre.layout, r.width, r.height)
        seg = active_segment(pts, pre.layout, cfg["trim_idle"]["threshold"])
        assert seg == (r.lead_idle, r.lead_idle + r.active_frames - 1), r.video_path
