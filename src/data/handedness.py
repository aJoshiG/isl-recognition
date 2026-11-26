"""Derive a one- vs two-handed label per sign from landmarks.

INCLUDE has no official handedness labels, so we derive one. It is used only for the
transfer-learning breakdown, and it is documented as derived, not ground truth.

Why pose wrists, not hand detections: in the darker .MP4 recording session MediaPipe often
misses hands that are clearly there (e.g. resting at the sides), so "hand not detected" does
not mean "hand not used". The pose wrist points are present in ~99.9% of frames in both sessions.

Rule:
1. Per frame, a wrist's LIFT = how far it is above its own rest height, in shoulder widths.
   (Rest height = median of the first and last 3 frames, where signers stand with arms down.)
2. Per video, a hand is ACTIVE if its lift is >= ``lift_threshold`` in at least
   ``active_fraction`` of the frames. Requiring a sustained fraction (instead of the single
   highest point) ignores brief pose-tracking glitches, which we saw in some "Brother" clips.
3. A video is two-handed if BOTH hands are active.
4. A sign is two-handed if the MAJORITY of its videos are (one vote per video).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

POSE_START = 489  # pose block in the 543-point layout
L_SHOULDER, R_SHOULDER = POSE_START + 11, POSE_START + 12
L_WRIST, R_WRIST = POSE_START + 15, POSE_START + 16

LIFT_THRESHOLD = 0.6     # shoulder widths; per-video lifts show an empty gap from 0.4 to 0.8
ACTIVE_FRACTION = 0.15   # share of frames; sign labels are unchanged from 0.10 to 0.30 on INCLUDE-50


@dataclass
class HandActivity:
    left_active_fraction: float
    right_active_fraction: float

    def two_handed(self, active_fraction: float = ACTIVE_FRACTION) -> bool:
        return min(self.left_active_fraction, self.right_active_fraction) >= active_fraction


def hand_activity(landmarks: np.ndarray, width: int, height: int,
                  lift_threshold: float = LIFT_THRESHOLD, rest_frames: int = 3) -> HandActivity:
    """Measure how much each wrist is raised over a video ``[T, 543, 3]`` (NaN = missing)."""
    aspect = width / height  # x is normalised by width and y by height; make units isotropic
    ls, rs = landmarks[:, L_SHOULDER, :2], landmarks[:, R_SHOULDER, :2]
    shoulder_width = np.nanmedian(np.hypot((ls[:, 0] - rs[:, 0]) * aspect, ls[:, 1] - rs[:, 1]))
    if not np.isfinite(shoulder_width) or shoulder_width <= 0:
        raise ValueError("shoulders not detected")

    fractions = []
    for wrist in (L_WRIST, R_WRIST):
        y = landmarks[:, wrist, 1]  # image y grows DOWNWARD, so lifting the hand lowers y
        rest = np.nanmedian(np.concatenate([y[:rest_frames], y[-rest_frames:]]))
        lift = (rest - y) / shoulder_width
        valid = ~np.isnan(lift)
        fractions.append(float((lift[valid] >= lift_threshold).mean()) if valid.any() else 0.0)
    return HandActivity(*fractions)


def majority_label(votes: list[bool]) -> tuple[str, float]:
    """('two' | 'one', share of videos that agree with the label). A tie counts as 'one'."""
    share_two = float(np.mean(votes))
    label = "two" if share_two > 0.5 else "one"
    return label, max(share_two, 1 - share_two)
