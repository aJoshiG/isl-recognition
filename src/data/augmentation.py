"""Training-only augmentation on normalised landmarks ``[T, L, 3]`` (output of ``Preprocessor.prepare``).

Works in the normalised space (origin = shoulder midpoint, unit = shoulder width), so
"rotate by 10 degrees" or "shift by 0.1" mean the same thing for every clip.

* **flip**: mirror the signer. Negate x AND swap every left/right pair: hands, pose
  (shoulders, elbows, wrists, hips) and face (lip corners, eyes, brows). Without the swap,
  a mirrored right hand would still sit in the "right hand" slot, which is impossible.
  INCLUDE-50 contains no left-handed signing at all, so this is the model's only exposure
  to it. The face pairs were checked against real data: 51/51 mirror to the expected partner.
* **affine**: small rotation, scale and shift (camera angle, distance, framing).
* **speed**: resample in time (signing faster or slower).
* **frame drop**: remove random frames (dropped frames, low FPS).
* **hand dropout**: blank one hand for a contiguous stretch (motion blur, occlusion; we saw
  these gaps in real data) and occasional single points (noisy detections).
"""

from __future__ import annotations

from typing import Any

import numpy as np

from src.data.preprocessing import OFFSETS, Layout

# Left/right symmetric pairs, as indices WITHIN each part.
POSE_PAIRS = [(11, 12), (13, 14), (15, 16), (23, 24)]
FACE_PAIRS = [(61, 291), (185, 409), (40, 270), (39, 269), (37, 267), (146, 375), (91, 321),
              (181, 405), (84, 314), (78, 308), (191, 415), (80, 310), (81, 311), (82, 312),
              (95, 324), (88, 318), (178, 402), (87, 317), (33, 263), (133, 362), (70, 300),
              (105, 334), (107, 336)]  # points on the midline (0, 13, 14, 17, 1) map to themselves


def flip_permutation(layout: Layout) -> np.ndarray:
    """Index permutation over the selected subset that swaps left and right."""
    local = {}  # (part, local index within the 543 layout part) -> position in subset
    for part, sl in layout.parts.items():
        for pos in range(sl.start, sl.stop):
            local[(part, int(layout.indices[pos]) - OFFSETS[part])] = pos
    perm = np.arange(len(layout.indices))
    lh, rh = layout.parts["left_hand"], layout.parts["right_hand"]
    perm[lh] = np.arange(rh.start, rh.stop)
    perm[rh] = np.arange(lh.start, lh.stop)
    for part, pairs in (("pose", POSE_PAIRS), ("face", FACE_PAIRS)):
        for a, b in pairs:
            if (part, a) in local and (part, b) in local:
                perm[local[(part, a)]], perm[local[(part, b)]] = local[(part, b)], local[(part, a)]
            elif (part, a) in local or (part, b) in local:
                raise ValueError(f"{part}: only one of the symmetric pair ({a}, {b}) is selected")
    return perm


def flip(points: np.ndarray, perm: np.ndarray) -> np.ndarray:
    out = points[:, perm].copy()
    out[..., 0] *= -1  # the origin is the shoulder midpoint, so negating x mirrors the body
    return out


def affine(points: np.ndarray, rng: np.random.Generator, max_rot_deg: float,
           scale_range: tuple[float, float], max_shift: float) -> np.ndarray:
    theta = np.deg2rad(rng.uniform(-max_rot_deg, max_rot_deg))
    c, s = np.cos(theta), np.sin(theta)
    scale = rng.uniform(*scale_range)
    out = points.copy()
    x, y = points[..., 0], points[..., 1]
    out[..., 0] = scale * (c * x - s * y) + rng.uniform(-max_shift, max_shift)
    out[..., 1] = scale * (s * x + c * y) + rng.uniform(-max_shift, max_shift)
    out[..., 2] = scale * points[..., 2]
    return out


def change_speed(points: np.ndarray, factor: float) -> np.ndarray:
    """factor > 1 = faster signing (fewer frames). Linear interpolation; NaN stays NaN."""
    t = points.shape[0]
    new_t = max(2, int(round(t / factor)))
    pos = np.linspace(0, t - 1, new_t)
    lo = np.floor(pos).astype(int)
    hi = np.minimum(lo + 1, t - 1)
    w = (pos - lo)[:, None, None]
    return (points[lo] * (1 - w) + points[hi] * w).astype(np.float32)


def drop_frames(points: np.ndarray, rng: np.random.Generator, max_fraction: float) -> np.ndarray:
    t = points.shape[0]
    n_drop = int(rng.uniform(0, max_fraction) * t)
    if n_drop == 0 or t - n_drop < 2:
        return points
    keep = np.sort(rng.choice(t, size=t - n_drop, replace=False))
    return points[keep]


def hand_dropout(points: np.ndarray, rng: np.random.Generator, layout: Layout,
                 max_span_fraction: float) -> np.ndarray:
    out = points.copy()
    part = layout.parts["left_hand" if rng.random() < 0.5 else "right_hand"]
    t = out.shape[0]
    span = max(1, int(rng.uniform(0.1, max_span_fraction) * t))
    start = rng.integers(0, max(1, t - span + 1))
    out[start:start + span, part] = np.nan
    return out


def point_dropout(points: np.ndarray, rng: np.random.Generator, prob: float) -> np.ndarray:
    out = points.copy()
    out[rng.random(out.shape[:2]) < prob] = np.nan
    return out


class Augmenter:
    """Applies each configured augmentation with its own probability."""

    def __init__(self, cfg: dict[str, Any], layout: Layout) -> None:
        self.cfg = cfg
        self.layout = layout
        self.perm = flip_permutation(layout)

    def __call__(self, points: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        c = self.cfg
        p = points
        if rng.random() < c["flip_prob"]:
            p = flip(p, self.perm)
        if rng.random() < c["affine_prob"]:
            p = affine(p, rng, c["max_rotation_deg"], tuple(c["scale_range"]), c["max_shift"])
        if rng.random() < c["speed_prob"]:
            p = change_speed(p, rng.uniform(*c["speed_range"]))
        if rng.random() < c["frame_drop_prob"]:
            p = drop_frames(p, rng, c["max_frame_drop"])
        if rng.random() < c["hand_dropout_prob"]:
            p = hand_dropout(p, rng, self.layout, c["max_hand_dropout_span"])
        if c["point_dropout_prob"] > 0:
            p = point_dropout(p, rng, c["point_dropout_prob"])
        return p
