"""Run MediaPipe Holistic over a video and return a ``[frames, 543, 3]`` landmark array.

The row order per frame matches the Kaggle ``asl-signs`` parquet files exactly (checked
against a real file): face 468, left hand 21, pose 33, right hand 21. A part MediaPipe did
not detect in a frame is all-NaN. That keeps "missing" distinct from "at coordinate 0";
preprocessing later turns NaN into 0 plus a mask.

Coordinates are MediaPipe's normalised image coordinates: x / width, y / height, and z on
roughly the same scale as x. On a 16:9 video one unit of x is not the same distance as one
unit of y. We keep that raw form (as Kaggle does) and store width/height so that
preprocessing can correct for aspect ratio.

The extractor is shared by INCLUDE and by the self-recorded webcam test set, so both go
through identical code.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

os.environ.setdefault("GLOG_minloglevel", "2")  # hide MediaPipe C++ log spam

import cv2
import mediapipe as mp
import numpy as np

# (name, number of points, attribute on the MediaPipe result), in Kaggle row order.
PARTS: tuple[tuple[str, int, str], ...] = (
    ("face", 468, "face_landmarks"),
    ("left_hand", 21, "left_hand_landmarks"),
    ("pose", 33, "pose_landmarks"),
    ("right_hand", 21, "right_hand_landmarks"),
)
NUM_LANDMARKS = sum(n for _, n, _ in PARTS)  # 543


@dataclass
class VideoInfo:
    """Per-video facts saved to metadata.csv alongside the landmark array."""

    fps: float
    num_frames: int
    width: int
    height: int
    processed_width: int
    processed_height: int
    # Fraction of frames in which each part was detected (sanity check; handedness evidence).
    detected: dict[str, float]


def results_to_array(results: Any) -> np.ndarray:
    """Convert one frame's Holistic result into a ``[543, 3]`` float32 array (NaN = missing)."""
    out = np.full((NUM_LANDMARKS, 3), np.nan, dtype=np.float32)
    start = 0
    for _, n, attr in PARTS:
        lms = getattr(results, attr)
        if lms is not None:
            pts = np.array([(p.x, p.y, p.z) for p in lms.landmark], dtype=np.float32)
            if pts.shape[0] != n:
                raise ValueError(f"{attr}: expected {n} points, got {pts.shape[0]}")
            out[start : start + n] = pts
        start += n
    return out


def _resize(frame: np.ndarray, long_side: int | None) -> np.ndarray:
    h, w = frame.shape[:2]
    if not long_side or max(h, w) <= long_side:
        return frame
    scale = long_side / max(h, w)
    return cv2.resize(frame, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA)


def extract_video(path: str | Path, mp_cfg: dict[str, Any]) -> tuple[np.ndarray, VideoInfo]:
    """Run Holistic on every frame of ``path``.

    A fresh Holistic instance is created per video. Holistic tracks between frames, so
    reusing one instance would carry the previous clip's tracking state into the next.
    """
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise OSError(f"cannot open video: {path}")
    fps = float(cap.get(cv2.CAP_PROP_FPS))
    frames: list[np.ndarray] = []
    width = height = pw = ph = 0
    try:
        with mp.solutions.holistic.Holistic(
            static_image_mode=False,
            model_complexity=mp_cfg["model_complexity"],
            refine_face_landmarks=mp_cfg["refine_face_landmarks"],
            min_detection_confidence=mp_cfg["min_detection_confidence"],
            min_tracking_confidence=mp_cfg["min_tracking_confidence"],
        ) as holistic:
            while True:
                ok, bgr = cap.read()
                if not ok:
                    break
                height, width = bgr.shape[:2]
                bgr = _resize(bgr, mp_cfg.get("resize_long_side"))
                ph, pw = bgr.shape[:2]
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)  # OpenCV is BGR; MediaPipe wants RGB
                rgb.flags.writeable = False  # lets MediaPipe skip a copy
                frames.append(results_to_array(holistic.process(rgb)))
    finally:
        cap.release()
    if not frames:
        raise ValueError(f"no frames decoded: {path}")

    return _finish(frames, fps, width, height, pw, ph)


def _finish(frames: list[np.ndarray], fps: float, width: int, height: int, pw: int, ph: int
            ) -> tuple[np.ndarray, VideoInfo]:
    arr = np.stack(frames)  # [T, 543, 3]
    detected, start = {}, 0
    for name, n, _ in PARTS:
        detected[name] = float((~np.isnan(arr[:, start, 0])).mean())
        start += n
    info = VideoInfo(fps, len(frames), width, height, pw, ph, detected)
    return arr, info


# ---------------------------------------------------------------------------------------------
# The MediaPipe *Tasks* HolisticLandmarker: the API the browser demo uses (@mediapipe/tasks-vision,
# same 0.10.21 release). Training data came from the legacy ``mp.solutions.holistic`` graph above;
# scripts/compare_mediapipe_backends.py measures how far apart the two are on the same videos.
# ---------------------------------------------------------------------------------------------

TASKS_MODEL = Path(__file__).resolve().parents[2] / "data" / "mediapipe" / "holistic_landmarker.task"
# Tasks result attribute per part. Its face mesh has 478 points (468 + 10 iris); the first 468
# are the same mesh as the legacy graph, so we keep those (Kaggle layout).
TASKS_ATTRS = {"face": "face_landmarks", "left_hand": "left_hand_landmarks", "pose": "pose_landmarks",
               "right_hand": "right_hand_landmarks"}


def tasks_result_to_array(result: Any) -> np.ndarray:
    """One frame's Tasks ``HolisticLandmarkerResult`` -> ``[543, 3]`` (NaN = missing)."""
    out = np.full((NUM_LANDMARKS, 3), np.nan, dtype=np.float32)
    start = 0
    for name, n, _ in PARTS:
        lms = getattr(result, TASKS_ATTRS[name])
        if lms:  # a list of NormalizedLandmark (empty when not detected)
            pts = np.array([(p.x, p.y, p.z) for p in lms[:n]], dtype=np.float32)
            if pts.shape[0] != n:
                raise ValueError(f"{name}: expected >= {n} points, got {len(lms)}")
            out[start : start + n] = pts
        start += n
    return out


def _patch_tasks_result_builder() -> None:
    """Work around a bug in the PYTHON wrapper of HolisticLandmarker (mediapipe 0.10.21).

    When a hand (or another part) is not detected, its output packet is empty, and the wrapper
    reads it anyway: a C++ CHECK aborts the whole process ("Check failed: holder_ != nullptr
    The packet is empty"). The graph itself is fine, and the JS wrapper the browser uses checks
    for empty packets. This replacement builds the result from the four landmark lists we use
    and leaves a missing part empty, exactly as the JS API reports it.
    """
    from mediapipe.framework.formats import landmark_pb2
    from mediapipe.python import packet_getter
    from mediapipe.tasks.python.components.containers import landmark as landmark_module
    from mediapipe.tasks.python.vision import holistic_landmarker as hl

    if getattr(hl, "_isl_patched", False):
        return

    def build(output_packets: Any) -> Any:
        result = hl.HolisticLandmarkerResult([], [], [], [], [], [], [])
        for attr in TASKS_ATTRS.values():
            packet = output_packets[attr]  # stream names equal the result attribute names
            if packet.is_empty():
                continue
            lms = landmark_pb2.NormalizedLandmarkList()
            lms.MergeFrom(packet_getter.get_proto(packet))
            getattr(result, attr).extend(landmark_module.NormalizedLandmark.create_from_pb2(p)
                                         for p in lms.landmark)
        return result

    hl._build_landmarker_result = build
    hl._isl_patched = True


def extract_video_tasks(path: str | Path, mp_cfg: dict[str, Any],
                        model_path: str | Path = TASKS_MODEL) -> tuple[np.ndarray, VideoInfo]:
    """Same as :func:`extract_video`, but with the Tasks HolisticLandmarker in VIDEO mode
    (tracking between frames, as in the browser)."""
    from mediapipe.tasks.python import BaseOptions
    from mediapipe.tasks.python.vision import HolisticLandmarker, HolisticLandmarkerOptions, RunningMode

    _patch_tasks_result_builder()
    # Every threshold left at the library default (0.5), exactly as the browser demo uses it.
    options = HolisticLandmarkerOptions(base_options=BaseOptions(model_asset_path=str(model_path)),
                                        running_mode=RunningMode.VIDEO)
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise OSError(f"cannot open video: {path}")
    fps = float(cap.get(cv2.CAP_PROP_FPS)) or 25.0
    frames: list[np.ndarray] = []
    width = height = pw = ph = 0
    try:
        with HolisticLandmarker.create_from_options(options) as lm:
            i = 0
            while True:
                ok, bgr = cap.read()
                if not ok:
                    break
                height, width = bgr.shape[:2]
                bgr = _resize(bgr, mp_cfg.get("resize_long_side"))
                ph, pw = bgr.shape[:2]
                rgb = np.ascontiguousarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
                image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                frames.append(tasks_result_to_array(lm.detect_for_video(image, round(i * 1000 / fps))))
                i += 1
    finally:
        cap.release()
    if not frames:
        raise ValueError(f"no frames decoded: {path}")
    return _finish(frames, fps, width, height, pw, ph)
