"""The one- vs two-handed rule on synthetic wrist trajectories."""

import numpy as np

from src.data.handedness import L_SHOULDER, L_WRIST, R_SHOULDER, R_WRIST, hand_activity, majority_label

T, W, H = 60, 1920, 1080


def _clip(left_lift: np.ndarray, right_lift: np.ndarray) -> np.ndarray:
    """Synthetic clip: shoulders 0.2 apart in x (in width units); wrists rest at y=0.8."""
    a = np.full((T, 543, 3), np.nan, dtype=np.float32)
    a[:, L_SHOULDER, :2] = (0.6, 0.4)
    a[:, R_SHOULDER, :2] = (0.4, 0.4)
    shoulder_width = 0.2 * W / H  # in y units after aspect correction
    a[:, L_WRIST, :2] = np.stack([np.full(T, 0.62), 0.8 - left_lift * shoulder_width], axis=1)
    a[:, R_WRIST, :2] = np.stack([np.full(T, 0.38), 0.8 - right_lift * shoulder_width], axis=1)
    return a


def _raised(frames: slice, height: float = 1.2) -> np.ndarray:
    lift = np.zeros(T)
    lift[frames] = height
    return lift


def test_one_handed() -> None:
    act = hand_activity(_clip(np.zeros(T), _raised(slice(10, 50))), W, H)
    assert act.left_active_fraction == 0.0
    assert 0.6 < act.right_active_fraction < 0.7
    assert not act.two_handed()


def test_two_handed() -> None:
    act = hand_activity(_clip(_raised(slice(15, 45)), _raised(slice(10, 50))), W, H)
    assert act.two_handed()


def test_brief_glitch_is_ignored() -> None:
    # A 3-frame spike of the left wrist (like the pose glitches seen in "Brother") is not "use".
    act = hand_activity(_clip(_raised(slice(30, 33)), _raised(slice(10, 50))), W, H)
    assert not act.two_handed()


def test_small_movement_below_lift_threshold_is_ignored() -> None:
    act = hand_activity(_clip(_raised(slice(10, 50), height=0.3), _raised(slice(10, 50))), W, H)
    assert not act.two_handed()


def test_missing_wrist_frames_are_skipped() -> None:
    clip = _clip(_raised(slice(15, 45)), _raised(slice(10, 50)))
    clip[20:25, L_WRIST] = np.nan
    assert hand_activity(clip, W, H).two_handed()


def test_majority_label() -> None:
    assert majority_label([True, True, False]) == ("two", 2 / 3)
    assert majority_label([False, False, True, False]) == ("one", 0.75)
    assert majority_label([True, False])[0] == "one"  # tie -> one
