"""Distribution check between INCLUDE (ISL) and Google ASL before pretraining (Phase 5, step 2).

Answers four questions, in order, because each correction changes the later statistics:

1. **Frame rate of INCLUDE**, from the container headers (scripts/probe_video_timing.py),
   not from OpenCV's nominal value.
2. **Aspect ratio of the ASL videos.** The parquet files do not store the frame size, but
   MediaPipe divides x by the width and y by the height, so the wrong ratio stretches every
   body horizontally. Two estimators:
   a. *Hand-bone rotation* (main): a palm bone has a fixed length. As the hand turns in the
      image, the bone's apparent length is constant only if x is scaled by the true ratio.
      For each candidate ratio we measure how much each bone's length varies within a clip
      and keep the ratio with the least variation. Run on INCLUDE (true ratio known, 16/9),
      it measures the method's own bias, which we divide out.
   b. *Body proportions* (check): face width/height, shoulder width/nose height,
      shoulder width/face height, matched to INCLUDE's (aspect-corrected) values. These
      depend on camera height and head pitch, so they are only a sanity check.
3. **Dominant hand.** In INCLUDE the whole body is in frame, so the hand whose pose wrist
   travels further is dominant. In ASL (phone videos) the non-dominant hand usually hangs
   below the frame, where MediaPipe still guesses a jittery wrist position, so path
   length is unreliable there. Instead, the dominant hand is the one DETECTED more often.
   Clips whose detection rates differ by less than ``DOMINANCE_MARGIN`` do not vote.
4. **Clip length and active signing.** INCLUDE clips start and end at rest (arms down).
   A frame is ACTIVE if a wrist is raised above a height threshold measured in shoulder
   widths relative to the shoulder line, so it needs no rest reference (which ASL clips do
   not have). The threshold is calibrated on INCLUDE's rest frames versus mid-clip frames
   and checked against a relative "lift above own rest" detector. The ACTIVE SEGMENT runs
   from the first to the last active frame. Comparing active-segment lengths (not raw clip
   lengths) then gives two rough fps estimates for ASL: one from segment duration and one
   from wrist speed.

Usage:
    python experiments/asl_distribution.py   # writes experiments/asl_distribution/
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data.datasets.google_asl import participant_labels  # noqa: E402
from src.data.landmark_io import load_landmarks  # noqa: E402

OUT = ROOT / "experiments" / "asl_distribution"
INC_LM = ROOT / "data/landmarks/include"
ASL_ROOT = ROOT / "data/raw/asl_signs"

P = 489  # pose block
LS, RS, LW, RW, NOSE = P + 11, P + 12, P + 15, P + 16, P + 0
LH, RH = 468, 522  # hand blocks (wrist is point 0 of each)
FACE_L, FACE_R, FACE_TOP, FACE_CHIN = 234, 454, 10, 152

INCLUDE_ASPECT = 1920 / 1080
INCLUDE_FPS = 25.0
SEED = 0
N_INCLUDE_ASPECT = 600       # INCLUDE clips for the aspect estimators
N_ASL_PER_PARTICIPANT = 150  # ASL clips per participant for aspect / activity / speed
BONES = {"wrist-index_mcp": (0, 5), "wrist-pinky_mcp": (0, 17), "wrist-middle_mcp": (0, 9),
         "middle_mcp-pip": (9, 10)}  # the knuckle line (5-17) is almost always horizontal: unconstrained
ASPECT_GRID = np.round(np.arange(0.40, 2.40, 0.005), 3)
COMMON_RATIOS = {"9:16": 9 / 16, "2:3": 2 / 3, "3:4": 3 / 4, "1:1": 1.0, "4:3": 4 / 3, "16:9": 16 / 9}
DOMINANCE_MARGIN = 0.2       # detection-rate difference needed for a clip to vote on handedness
ACTIVE_MARGIN_FRAMES = 0     # frames kept around the active segment (measurement only)


# --------------------------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------------------------

def sample_asl(meta: pd.DataFrame, n: int) -> pd.DataFrame:
    return meta.groupby("participant", group_keys=False).sample(n=n, random_state=SEED)


def shoulder_frame(arr: np.ndarray, aspect: float) -> tuple[np.ndarray, np.ndarray, float]:
    """Aspect-corrected xy, per-frame shoulder midpoint, clip-median shoulder width."""
    p = arr[..., :2].astype(np.float64).copy()
    p[..., 0] *= aspect
    mid = (p[:, LS] + p[:, RS]) / 2
    sw = float(np.nanmedian(np.linalg.norm(p[:, LS] - p[:, RS], axis=-1)))
    return p, mid, sw


def wrist_height(arr: np.ndarray, aspect: float) -> np.ndarray:
    """[T, 2] height of the (left, right) pose wrists above the shoulder line, in shoulder widths."""
    p, mid, sw = shoulder_frame(arr, aspect)
    return (mid[:, None, 1] - p[:, [LW, RW], 1]) / sw  # image y grows downward


def segment(active: np.ndarray) -> tuple[int, int] | None:
    """(first, last) active frame, or None if no frame is active."""
    idx = np.flatnonzero(active)
    return (int(idx[0]), int(idx[-1])) if idx.size else None


# --------------------------------------------------------------------------------------------
# 2. aspect ratio
# --------------------------------------------------------------------------------------------

def hands_of(arr: np.ndarray) -> list[np.ndarray]:
    out = []
    for off in (LH, RH):
        h = arr[:, off : off + 21]
        ok = ~np.isnan(h[:, 0, 0])
        if ok.sum() >= 5:
            out.append(h[ok].astype(np.float64))
    return out


def bone_cost(hands: list[np.ndarray], bone: tuple[int, int]) -> np.ndarray:
    """Sum over hands of the mean absolute deviation of log bone length, per grid ratio.

    Length uses x, y and z; z is on the x (width) scale, so it is scaled with x.
    """
    a, b = bone
    cost = np.zeros(len(ASPECT_GRID))
    g = ASPECT_GRID[:, None]
    for h in hands:
        d = h[:, b] - h[:, a]
        log_len = 0.5 * np.log((g * d[None, :, 0]) ** 2 + d[None, :, 1] ** 2 + (g * d[None, :, 2]) ** 2 + 1e-12)
        cost += np.abs(log_len - np.median(log_len, axis=1, keepdims=True)).sum(axis=1)
    return cost


def rotation_estimate(hands: list[np.ndarray]) -> dict[str, float]:
    return {name: float(ASPECT_GRID[np.argmin(bone_cost(hands, bone))]) for name, bone in BONES.items()}


def proportions(arr: np.ndarray) -> dict[str, float]:
    """Raw (uncorrected) horizontal/vertical ratios; multiply by the aspect for pixel ratios."""
    x, y = arr[..., 0], arr[..., 1]
    face_h = np.abs(y[:, FACE_TOP] - y[:, FACE_CHIN])
    shoulder_w = np.abs(x[:, LS] - x[:, RS])
    nose_h = (y[:, LS] + y[:, RS]) / 2 - y[:, NOSE]
    with np.errstate(divide="ignore", invalid="ignore"):
        return {"face_w/face_h": float(np.nanmedian(np.abs(x[:, FACE_L] - x[:, FACE_R]) / face_h)),
                "shoulder_w/nose_h": float(np.nanmedian(shoulder_w / nose_h)),
                "shoulder_w/face_h": float(np.nanmedian(shoulder_w / face_h))}


def estimate_aspect(inc_arrs: list[np.ndarray], asl_arrs: dict[int, list[np.ndarray]]) -> dict:
    inc_hands = [h for a in inc_arrs for h in hands_of(a)]
    inc_rot = rotation_estimate(inc_hands)
    bias = {k: v / INCLUDE_ASPECT for k, v in inc_rot.items()}  # >1 = method reads too wide

    all_asl_hands = [h for arrs in asl_arrs.values() for a in arrs for h in hands_of(a)]
    pooled = rotation_estimate(all_asl_hands)
    pooled_corr = {k: pooled[k] / bias[k] for k in BONES}

    inc_prop = pd.DataFrame([proportions(a) for a in inc_arrs]).median() * INCLUDE_ASPECT
    per_participant = []
    for pid, arrs in asl_arrs.items():
        rot = rotation_estimate([h for a in arrs for h in hands_of(a)])
        corr = [rot[k] / bias[k] for k in BONES]
        prop = pd.DataFrame([proportions(a) for a in arrs]).median()
        row = {"participant": pid, "rotation_corrected": float(np.median(corr))}
        row.update({f"proportion[{k}]": float(inc_prop[k] / prop[k]) for k in inc_prop.index})
        per_participant.append(row)
    pp = pd.DataFrame(per_participant)

    estimate = float(np.median(list(pooled_corr.values())))
    nearest = min(COMMON_RATIOS, key=lambda k: abs(np.log(COMMON_RATIOS[k] / estimate)))
    return {
        "include_rotation_estimate": inc_rot,
        "include_true": INCLUDE_ASPECT,
        "method_bias": bias,
        "asl_rotation_raw": pooled,
        "asl_rotation_bias_corrected": pooled_corr,
        "asl_estimate_w_over_h": estimate,
        "nearest_common_ratio": nearest,
        "nearest_ratio_value": COMMON_RATIOS[nearest],
        "relative_error_to_nearest": float(COMMON_RATIOS[nearest] / estimate - 1),
        "proportion_estimates_median_over_participants":
            {c: float(pp[c].median()) for c in pp.columns if c.startswith("proportion")},
        "per_participant_rotation_corrected": {
            "median": float(pp.rotation_corrected.median()), "min": float(pp.rotation_corrected.min()),
            "max": float(pp.rotation_corrected.max())},
    }, pp


# --------------------------------------------------------------------------------------------
# 3. dominant hand
# --------------------------------------------------------------------------------------------

def include_handedness(meta: pd.DataFrame, arrs: list[np.ndarray]) -> dict:
    """Pose-wrist path length (all of INCLUDE is in frame) plus detection rates."""
    right_more, det_right_more = [], []
    for arr in arrs:
        p, _, sw = shoulder_frame(arr, INCLUDE_ASPECT)
        path = np.nansum(np.linalg.norm(np.diff(p[:, [LW, RW]], axis=0), axis=-1), axis=0) / sw
        right_more.append(bool(path[1] > path[0]))
    det_right_more = (meta.detected_right_hand > meta.detected_left_hand).to_numpy()
    return {"clips": len(arrs),
            "share_right_wrist_travels_further": float(np.mean(right_more)),
            "share_right_hand_detected_more (all clips)": float(det_right_more.mean())}


def asl_handedness(meta: pd.DataFrame) -> pd.DataFrame:
    """Per participant, from the detection rates of ALL their clips (from the index)."""
    diff = meta.detected_left_hand - meta.detected_right_hand
    m = meta.assign(left_vote=diff >= DOMINANCE_MARGIN, right_vote=diff <= -DOMINANCE_MARGIN)
    g = m.groupby("participant").agg(clips=("path", "size"), left_votes=("left_vote", "sum"),
                                        right_votes=("right_vote", "sum"),
                                        detected_left=("detected_left_hand", "mean"),
                                        detected_right=("detected_right_hand", "mean"))
    g["left_share_of_votes"] = g.left_votes / (g.left_votes + g.right_votes)
    g["dominant"] = np.where(g.left_share_of_votes > 0.5, "left_hand", "right_hand")
    return g.reset_index()


# --------------------------------------------------------------------------------------------
# 4. clip length, active segment, fps
# --------------------------------------------------------------------------------------------

def include_activity(arrs: list[np.ndarray]) -> tuple[pd.DataFrame, dict]:
    """Calibrate the absolute height threshold on INCLUDE, then measure active segments."""
    rest, mid = [], []
    heights = []
    for arr in arrs:
        h = wrist_height(arr, INCLUDE_ASPECT)
        heights.append(h)
        hm = np.nanmax(h, axis=1)
        rest.append(np.r_[hm[:3], hm[-3:]])
        t = len(hm)
        mid.append(hm[t // 3 : 2 * t // 3])
    rest, mid = np.concatenate(rest), np.concatenate(mid)
    # The threshold that best separates rest frames from mid-clip frames (balanced error).
    grid = np.round(np.arange(-2.0, 0.0, 0.05), 2)
    err = [(np.nanmean(rest >= g) + np.nanmean(mid < g)) / 2 for g in grid]
    thr = float(grid[int(np.argmin(err))])

    rows = []
    for arr, h in zip(arrs, heights):
        hm = np.nanmax(h, axis=1)
        seg = segment(hm >= thr)
        # Relative check: lift above this clip's own rest height (first/last 3 frames), >= 0.6.
        rest_h = np.nanmedian(np.r_[h[:3], h[-3:]], axis=0)
        rel = segment(np.nanmax(h - rest_h, axis=1) >= 0.6)
        rows.append({"frames": len(hm),
                     "active_frames": seg[1] - seg[0] + 1 if seg else 0,
                     "lead_idle": seg[0] if seg else len(hm), "trail_idle": len(hm) - 1 - seg[1] if seg else 0,
                     "active_frames_relative": rel[1] - rel[0] + 1 if rel else 0})
    df = pd.DataFrame(rows)
    calib = {"threshold_shoulder_widths": thr, "balanced_error": float(min(err)),
             "rest_frames_above": float(np.nanmean(rest >= thr)), "mid_frames_below": float(np.nanmean(mid < thr)),
             "rest_height_pct_5_50_95": np.nanpercentile(rest, [5, 50, 95]).round(2).tolist(),
             "mid_height_pct_5_50_95": np.nanpercentile(mid, [5, 50, 95]).round(2).tolist()}
    return df, calib


def asl_activity(arrs: list[np.ndarray], aspect: float, thr: float) -> pd.DataFrame:
    rows = []
    for arr in arrs:
        hm = np.nanmax(wrist_height(arr, aspect), axis=1)
        seg = segment(hm >= thr)
        rows.append({"frames": len(hm), "active_frames": seg[1] - seg[0] + 1 if seg else 0,
                     "lead_idle": seg[0] if seg else len(hm), "trail_idle": len(hm) - 1 - seg[1] if seg else 0,
                     "first_frame_active": bool(hm[0] >= thr) if np.isfinite(hm[0]) else False})
    return pd.DataFrame(rows)


def dominant_speed(arr: np.ndarray, aspect: float, part_offset: int, thr: float) -> np.ndarray:
    """Per-frame speed of the dominant hand's wrist (hand landmark 0), shoulder widths/frame,
    in active frames where the hand is detected in both consecutive frames."""
    p, _, sw = shoulder_frame(arr, aspect)
    w = p[:, part_offset]
    hm = np.nanmax(wrist_height(arr, aspect), axis=1)
    v = np.linalg.norm(np.diff(w, axis=0), axis=-1) / sw
    keep = np.isfinite(v) & (hm[1:] >= thr) & (hm[:-1] >= thr)
    return v[keep]


def describe(s: pd.Series) -> dict:
    return {k: round(float(v), 2) for k, v in s.describe(percentiles=[0.1, 0.25, 0.5, 0.75, 0.9]).items()}


# --------------------------------------------------------------------------------------------

def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    summary: dict = {}

    # 1. INCLUDE timing from container headers.
    timing = pd.read_csv(ROOT / "experiments/include_video_timing.csv")
    if (timing.error.fillna("") != "").any():
        raise RuntimeError("probe_video_timing.csv has errors")
    summary["include_timing"] = {
        "videos": len(timing), "fps_values": timing.fps.round(3).value_counts().to_dict(),
        "all_constant_frame_rate": bool(timing.constant_frame_rate.all()),
        "duration_s": describe(timing.duration_s)}

    inc_meta = pd.read_csv(INC_LM / "metadata.csv")
    asl_meta = pd.read_csv(ROOT / "data/landmarks/asl_signs/metadata.csv")
    # Neutral labels (P01..) instead of Kaggle participant IDs in everything written below.
    asl_meta["participant"] = asl_meta.participant_id.map(participant_labels(asl_meta.participant_id))

    print("loading INCLUDE (all clips) ...")
    inc_arrs = [load_landmarks(INC_LM / p) for p in tqdm(inc_meta.landmarks_path, file=sys.stdout)]
    asl_s = sample_asl(asl_meta, N_ASL_PER_PARTICIPANT)
    print("loading ASL sample ...")
    asl_arrs_list = [load_landmarks(ASL_ROOT / p) for p in tqdm(asl_s.path, file=sys.stdout)]
    asl_by_pid: dict[str, list[np.ndarray]] = {}
    for pid, arr in zip(asl_s.participant, asl_arrs_list):
        asl_by_pid.setdefault(pid, []).append(arr)

    # 2. Aspect ratio.
    rng = np.random.default_rng(SEED)
    inc_aspect_idx = rng.choice(len(inc_arrs), N_INCLUDE_ASPECT, replace=False)
    aspect, pp = estimate_aspect([inc_arrs[i] for i in inc_aspect_idx], asl_by_pid)
    summary["aspect"] = aspect
    asl_aspect = aspect["nearest_ratio_value"]

    # 3. Dominant hand.
    summary["include_handedness"] = include_handedness(inc_meta, inc_arrs)
    hand = asl_handedness(asl_meta)
    summary["asl_handedness"] = {
        "dominance_margin": DOMINANCE_MARGIN,
        "left_dominant_participants": hand.loc[hand.dominant == "left_hand", "participant"].tolist(),
        "left_dominant_clips": int(hand.loc[hand.dominant == "left_hand", "clips"].sum()),
        "least_decisive_participant": hand.assign(d=(hand.left_share_of_votes - 0.5).abs())
            .sort_values("d").iloc[0][["participant", "left_share_of_votes", "left_votes", "right_votes"]]
            .to_dict()}
    pp = pp.merge(hand, on="participant")

    # 4. Activity and length.
    inc_act, calib = include_activity(inc_arrs)
    thr = calib["threshold_shoulder_widths"]
    inc_act["active_s"] = inc_act.active_frames / INCLUDE_FPS
    asl_act = asl_activity(asl_arrs_list, asl_aspect, thr)
    agree = (inc_act.active_frames - inc_act.active_frames_relative).abs()
    summary["activity"] = {
        "calibration": calib,
        "include": {"clip_frames": describe(inc_act.frames), "active_frames": describe(inc_act.active_frames),
                    "active_seconds": describe(inc_act.active_s),
                    "idle_share_of_frames": round(float(1 - inc_act.active_frames.sum() / inc_act.frames.sum()), 3),
                    "lead_idle_frames": describe(inc_act.lead_idle), "trail_idle_frames": describe(inc_act.trail_idle),
                    "no_active_frame": int((inc_act.active_frames == 0).sum()),
                    "absolute_vs_relative_detector_abs_diff_frames": describe(agree)},
        "asl": {"clip_frames_all": describe(asl_meta.num_frames), "clip_frames_sample": describe(asl_act.frames),
                "active_frames": describe(asl_act.active_frames),
                "idle_share_of_frames": round(float(1 - asl_act.active_frames.sum() / asl_act.frames.sum()), 3),
                "share_first_frame_active": round(float(asl_act.first_frame_active.mean()), 3),
                "no_active_frame": int((asl_act.active_frames == 0).sum())},
    }

    # fps estimates (rough: ASL and ISL signs differ, so equal duration/speed is an assumption).
    inc_speed = np.concatenate([dominant_speed(a, INCLUDE_ASPECT, RH, thr) for a in inc_arrs]) * INCLUDE_FPS
    dom = dict(zip(hand.participant, hand.dominant))
    asl_speed = np.concatenate([
        dominant_speed(a, asl_aspect, LH if dom[pid] == "left_hand" else RH, thr)
        for pid, a in zip(asl_s.participant, asl_arrs_list)])
    asl_active = asl_act.active_frames[asl_act.active_frames > 0]
    summary["fps_estimates"] = {
        "from_active_duration (median ASL active frames / median INCLUDE active seconds)":
            round(float(asl_active.median() / inc_act.active_s[inc_act.active_frames > 0].median()), 1),
        "from_wrist_speed (median INCLUDE speed per s / median ASL speed per frame)":
            round(float(np.median(inc_speed) / np.median(asl_speed)), 1),
        "include_dominant_wrist_speed_sw_per_s_median": round(float(np.median(inc_speed)), 3),
        "asl_dominant_wrist_speed_sw_per_frame_median": round(float(np.median(asl_speed)), 4),
    }

    pp.to_csv(OUT / "asl_participants.csv", index=False)
    inc_act.assign(video_path=inc_meta.video_path).to_csv(OUT / "include_activity.csv", index=False)
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2, default=float), encoding="utf-8")
    print(json.dumps(summary, indent=2, default=float))


if __name__ == "__main__":
    main()
