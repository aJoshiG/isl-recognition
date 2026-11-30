"""Turn a raw landmark clip into model input: ``x [N, F]`` features plus a ``mask [N]``.

Pipeline (training augmentation, when used, goes between steps 3 and 4):

1. **select**: keep ~100 informative points (hands, lips, eyes/brows, upper-body pose).
2. **aspect**: multiply x (and z) by width/height. MediaPipe divides x by the image width
   and y by the height, so on a 16:9 video one unit of x is 1.78x longer than one unit of
   y. After this, both axes are in "image heights" and rotations no longer distort the body.
3. **normalise**: subtract the clip's median shoulder midpoint and divide by its median
   shoulder width. Where the signer stands, and how far from the camera, no longer matter.
   (Median over the clip rather than per frame, so real torso movement is kept.)
3b. **trim idle frames** (optional, ``trim_idle``): keep only the ACTIVE SEGMENT, from the
   first to the last frame in which a wrist is raised above a height threshold (shoulder
   widths below the shoulder line), plus a small margin. INCLUDE clips start and end with
   the arms down (39% of frames); the Kaggle ASL clips are already trimmed to the sign.
   The rule needs no "rest" reference, so the browser can apply it to a live window too.
4. **resample or pad** to ``num_frames``: longer clips are linearly resampled down; shorter
   clips are padded and masked, NOT stretched, so the signing speed stays natural.
5. **features** per frame: positions; velocity per second; hand shape (hand points relative
   to the wrist, scaled by hand size, so the same handshape gives the same numbers anywhere);
   presence flags per hand.
6. **missing values**: NaN becomes 0. The presence flags and the frame mask tell the model which
   zeros are "missing" and which are real.

Everything is NumPy array arithmetic so that it can be ported to JavaScript for the browser
demo and checked against this file with a parity test.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

# Part offsets in the 543-point MediaPipe Holistic layout (see configs/data.yaml).
OFFSETS = {"face": 0, "left_hand": 468, "pose": 489, "right_hand": 522}
PART_SIZES = {"face": 468, "left_hand": 21, "pose": 33, "right_hand": 21}
POSE_L_SHOULDER, POSE_R_SHOULDER = 11, 12
POSE_L_WRIST, POSE_R_WRIST = 15, 16
HAND_WRIST, HAND_MIDDLE_MCP = 0, 9  # wrist and middle-finger base: a stable measure of hand size


@dataclass
class Layout:
    """Where each part ended up inside the selected subset."""

    indices: np.ndarray                    # [L] indices into the 543-point layout
    parts: dict[str, slice] = field(default_factory=dict)
    l_shoulder: int = -1
    r_shoulder: int = -1
    l_wrist: int = -1
    r_wrist: int = -1


def build_layout(subset_cfg: dict[str, Any]) -> Layout:
    """Resolve the config subset into absolute indices and per-part slices."""
    indices: list[int] = []
    parts: dict[str, slice] = {}
    for part in ("left_hand", "right_hand", "pose", "face"):
        spec = subset_cfg[part]
        if spec == "all":
            local = list(range(PART_SIZES[part]))
        else:  # a list, or a list of lists (grouped for readability in YAML)
            local = [i for item in spec for i in (item if isinstance(item, list) else [item])]
        if len(set(local)) != len(local) or not all(0 <= i < PART_SIZES[part] for i in local):
            raise ValueError(f"bad subset for {part}")
        parts[part] = slice(len(indices), len(indices) + len(local))
        indices += [OFFSETS[part] + i for i in local]
        if part == "pose":
            pose_local = local
    layout = Layout(np.array(indices), parts)
    layout.l_shoulder = parts["pose"].start + pose_local.index(POSE_L_SHOULDER)
    layout.r_shoulder = parts["pose"].start + pose_local.index(POSE_R_SHOULDER)
    layout.l_wrist = parts["pose"].start + pose_local.index(POSE_L_WRIST)
    layout.r_wrist = parts["pose"].start + pose_local.index(POSE_R_WRIST)
    return layout


def normalize(points: np.ndarray, layout: Layout, width: int, height: int) -> np.ndarray:
    """Steps 2-3: aspect-correct, then centre and scale by the shoulders. NaN stays NaN.

    Args:
        points: ``[T, L, 3]`` selected landmarks in MediaPipe image coordinates.
    """
    p = points.astype(np.float32).copy()
    aspect = width / height
    p[..., 0] *= aspect
    p[..., 2] *= aspect  # MediaPipe z is on the same scale as x

    ls, rs = p[:, layout.l_shoulder], p[:, layout.r_shoulder]
    if np.isnan(ls[:, 0]).all() or np.isnan(rs[:, 0]).all():
        # No shoulders anywhere in the clip (rare): fall back to all points' centre and spread.
        centre = np.nanmean(p.reshape(-1, 3), axis=0)
        scale = np.nanstd(p[..., :2]) * 2
    else:
        centre = np.nanmedian((ls + rs) / 2, axis=0)
        scale = np.nanmedian(np.linalg.norm(ls[:, :2] - rs[:, :2], axis=-1))
    if not np.isfinite(scale) or scale < 1e-6:
        scale = 1.0
    return (p - centre) / scale


def active_segment(points: np.ndarray, layout: Layout, threshold: float) -> tuple[int, int] | None:
    """(first, last) frame in which a pose wrist is above ``threshold``, or None.

    Works on NORMALISED points (unit = shoulder width, image y pointing down). Height is
    measured from each frame's own shoulder midpoint, so leaning does not count as signing.
    """
    mid_y = (points[:, layout.l_shoulder, 1] + points[:, layout.r_shoulder, 1]) / 2
    wrist_y = points[:, [layout.l_wrist, layout.r_wrist], 1]
    with np.errstate(invalid="ignore"):
        height = mid_y[:, None] - wrist_y
        active = np.nanmax(np.where(np.isnan(height), -np.inf, height), axis=1) >= threshold
    idx = np.flatnonzero(active)
    return (int(idx[0]), int(idx[-1])) if idx.size else None


def trim_idle(points: np.ndarray, layout: Layout, threshold: float, margin: int) -> np.ndarray:
    """Step 3b: cut the rest frames before and after the active segment (keeping ``margin``).
    A clip with no active frame (e.g. a sign made entirely below the threshold) is kept whole."""
    seg = active_segment(points, layout, threshold)
    if seg is None:
        return points
    return points[max(0, seg[0] - margin) : seg[1] + margin + 1]


def idle_segments(points: np.ndarray, layout: Layout, threshold: float,
                  margin: int) -> dict[str, tuple[int, int]]:
    """The frame ranges ``trim_idle`` throws away: ``{"idle_before": (start, end), "idle_after": ...}``.

    Half-open ranges on the full clip. They are exactly the frames outside
    ``[first_active - margin, last_active + margin]``, so no frame in them has a raised wrist.
    These are the raw material of the open-set "no sign" class. A clip with no active frame
    has no idle segments (``trim_idle`` keeps it whole as a sign).
    """
    seg = active_segment(points, layout, threshold)
    if seg is None:
        return {"idle_before": (0, 0), "idle_after": (len(points), len(points))}
    start, end = max(0, seg[0] - margin), min(len(points), seg[1] + margin + 1)
    return {"idle_before": (0, start), "idle_after": (end, len(points))}


def resample_or_pad(points: np.ndarray, num_frames: int) -> tuple[np.ndarray, np.ndarray, float]:
    """Step 4. Returns (points ``[N, L, 3]``, frame mask ``[N]``, time stretch factor).

    The stretch factor is (new frames per original frame). It is < 1 when a long clip was
    compressed, and is used to keep velocities in real units.
    """
    t = points.shape[0]
    if t <= num_frames:
        out = np.full((num_frames, *points.shape[1:]), np.nan, dtype=np.float32)
        out[:t] = points
        mask = np.zeros(num_frames, dtype=bool)
        mask[:t] = True
        return out, mask, 1.0
    # Linear interpolation at evenly spaced positions. NaN in either neighbour gives NaN,
    # which is right: we should not invent a hand that was missing.
    pos = np.linspace(0, t - 1, num_frames)
    lo = np.floor(pos).astype(int)
    hi = np.minimum(lo + 1, t - 1)
    w = (pos - lo)[:, None, None].astype(np.float32)
    out = points[lo] * (1 - w) + points[hi] * w
    return out.astype(np.float32), np.ones(num_frames, dtype=bool), (num_frames - 1) / (t - 1)


def hand_shape(points: np.ndarray, part: slice) -> np.ndarray:
    """Hand points relative to the wrist, divided by the clip's median hand size.

    Hand size is the wrist-to-middle-knuckle length. We use the clip MEDIAN rather than
    each frame's own length: when a hand points at the camera, that frame's length
    collapses towards 0 (foreshortening), and dividing by it would blow the values up.
    """
    hand = points[:, part]
    wrist = hand[:, HAND_WRIST : HAND_WRIST + 1]
    lengths = np.linalg.norm(hand[:, HAND_MIDDLE_MCP, :2] - hand[:, HAND_WRIST, :2], axis=-1)
    size = np.nanmedian(lengths) if np.isfinite(lengths).any() else np.nan
    if not np.isfinite(size) or size < 1e-6:
        return np.full_like(hand, np.nan)
    return (hand - wrist) / size


class Preprocessor:
    """Configured preprocessing: ``__call__`` maps a raw clip to ``(x [N, F], mask [N])``."""

    def __init__(self, cfg: dict[str, Any]) -> None:
        self.cfg = cfg
        self.layout = build_layout(cfg["subset"])
        self.num_frames = int(cfg["num_frames"])
        self.dims = 3 if cfg["use_z"] else 2
        self.feats = cfg["features"]
        self.clip_value = float(cfg.get("clip_value", 10.0))
        self.trim = cfg.get("trim_idle") or {"enabled": False}

    @property
    def num_landmarks(self) -> int:
        return len(self.layout.indices)

    @property
    def feature_dim(self) -> int:
        d = self.num_landmarks * self.dims
        n = 0
        n += d if self.feats["position"] else 0
        n += d if self.feats["velocity"] else 0
        n += 2 * 21 * self.dims if self.feats["hand_shape"] else 0
        n += 2 if self.feats["presence"] else 0
        return n

    def select(self, raw: np.ndarray) -> np.ndarray:
        """Step 1: ``[T, 543, 3]`` -> ``[T, L, 3]``."""
        return raw[:, self.layout.indices]

    def prepare(self, raw: np.ndarray, width: int, height: int, segment: str = "full") -> np.ndarray:
        """Steps 1-3b: the normalised (optionally trimmed) landmarks that augmentation operates on."""
        return self.prepare_selected(self.select(raw), width, height, segment)

    def prepare_selected(self, selected: np.ndarray, width: int, height: int, segment: str = "full") -> np.ndarray:
        """Steps 2-3b on points already selected (e.g. read from a :mod:`landmark_cache`).

        ``segment="idle_before"`` / ``"idle_after"`` returns instead the rest frames that
        trimming removes (open-set "no sign" samples). They are normalised over the whole clip,
        exactly like the sign itself, and contain no active frame, so trimming them again is a no-op.
        """
        pts = normalize(selected, self.layout, width, height)
        if segment != "full":
            start, end = idle_segments(pts, self.layout, float(self.trim["threshold"]),
                                       int(self.trim["margin_frames"]))[segment]
            return pts[start:end]
        if self.trim["enabled"]:
            pts = trim_idle(pts, self.layout, float(self.trim["threshold"]), int(self.trim["margin_frames"]))
        return pts

    def finalize(self, points: np.ndarray, fps: float) -> tuple[np.ndarray, np.ndarray]:
        """Steps 4-6: normalised ``[T, L, 3]`` -> ``(x [N, F] float32, mask [N] bool)``."""
        pts, mask, stretch = resample_or_pad(points, self.num_frames)
        pts = pts[..., : self.dims]
        n = self.num_frames
        blocks = []
        if self.feats["position"]:
            blocks.append(pts.reshape(n, -1))
        if self.feats["velocity"]:
            eff_fps = fps * stretch  # frames per second on the resampled time grid
            vel = np.zeros_like(pts)
            vel[1:] = (pts[1:] - pts[:-1]) * eff_fps
            vel[1:][~mask[1:] | ~mask[:-1]] = 0.0  # no velocity across padding
            blocks.append(vel.reshape(n, -1))
        if self.feats["hand_shape"]:
            for part in ("left_hand", "right_hand"):
                blocks.append(hand_shape(pts, self.layout.parts[part]).reshape(n, -1))
        if self.feats["presence"]:
            pres = [~np.isnan(pts[:, self.layout.parts[p].start, 0]) for p in ("left_hand", "right_hand")]
            blocks.append(np.stack(pres, axis=1).astype(np.float32) * mask[:, None])
        x = np.concatenate(blocks, axis=1)
        x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
        # Safety net: a single tracking glitch (a hand "teleporting" for one frame) must not
        # produce a value that dominates a batch. Real values stay well inside this range.
        np.clip(x, -self.clip_value, self.clip_value, out=x)
        x[~mask] = 0.0
        return x, mask

    def __call__(self, raw: np.ndarray, width: int, height: int, fps: float) -> tuple[np.ndarray, np.ndarray]:
        return self.finalize(self.prepare(raw, width, height), fps)
