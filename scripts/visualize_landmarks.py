"""Draw saved landmarks back onto the original video frames, as a sanity check.

If extraction, the part order or the coordinate convention were wrong, it shows up here
immediately: points floating off the body, or a "left" hand drawn on the right hand.

Colours: pose = blue, LEFT hand (the signer's own left) = green, RIGHT hand = red, face = grey.

Usage:  python scripts/visualize_landmarks.py "Adjectives/1. loud/MVI_5177.MOV" [--frames 6]
Output: data/vis/<video name>.jpg (gitignored)
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

os.environ.setdefault("GLOG_minloglevel", "2")

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
from mediapipe.python.solutions.hands_connections import HAND_CONNECTIONS  # noqa: E402
from mediapipe.python.solutions.pose_connections import POSE_CONNECTIONS  # noqa: E402

VIDEOS_DIR = REPO_ROOT / "data" / "raw" / "include" / "videos"
LANDMARKS_DIR = REPO_ROOT / "data" / "landmarks" / "include"
OUT_DIR = REPO_ROOT / "data" / "vis"

# [start, end) of each part in the 543-point layout, and its BGR colour.
FACE, LEFT, POSE, RIGHT = (0, 468), (468, 489), (489, 522), (522, 543)
COLOURS = {"face": (170, 170, 170), "left": (60, 200, 60), "pose": (230, 140, 40), "right": (60, 60, 230)}


def draw(frame: np.ndarray, pts: np.ndarray) -> np.ndarray:
    """Draw one frame's [543, 3] normalised landmarks onto a BGR image."""
    h, w = frame.shape[:2]
    xy = pts[:, :2] * (w, h)

    def points(span, colour, radius):
        for x, y in xy[span[0]:span[1]]:
            if not np.isnan(x):
                cv2.circle(frame, (int(x), int(y)), radius, colour, -1)

    def lines(span, connections, colour):
        part = xy[span[0]:span[1]]
        for a, b in connections:
            if not (np.isnan(part[a, 0]) or np.isnan(part[b, 0])):
                cv2.line(frame, tuple(part[a].astype(int)), tuple(part[b].astype(int)), colour, 3)

    points(FACE, COLOURS["face"], 1)
    lines(POSE, POSE_CONNECTIONS, COLOURS["pose"])
    for span, name in ((LEFT, "left"), (RIGHT, "right")):
        lines(span, HAND_CONNECTIONS, COLOURS[name])
        points(span, COLOURS[name], 4)
    return frame


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("video", help="path relative to data/raw/include/videos")
    parser.add_argument("--frames", type=int, default=6)
    args = parser.parse_args()

    lms = np.load(LANDMARKS_DIR / Path(args.video).with_suffix(".npy"))
    cap = cv2.VideoCapture(str(VIDEOS_DIR / args.video))
    wanted = set(np.linspace(0, len(lms) - 1, args.frames).round().astype(int).tolist())
    tiles, i = [], 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if i in wanted:
            tile = draw(frame, lms[i])
            cv2.putText(tile, f"frame {i}/{len(lms) - 1}", (30, 70), cv2.FONT_HERSHEY_SIMPLEX, 2, (255, 255, 255), 4)
            tiles.append(cv2.resize(tile, (640, 360)))
        i += 1
    cap.release()
    if i != len(lms):
        print(f"WARNING: video has {i} frames but landmarks have {len(lms)}")

    cols = 3
    while len(tiles) % cols:
        tiles.append(np.zeros_like(tiles[0]))
    grid = np.vstack([np.hstack(tiles[r:r + cols]) for r in range(0, len(tiles), cols)])
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / (Path(args.video).stem + ".jpg")
    cv2.imwrite(str(out), grid)
    print(f"saved {out}")


if __name__ == "__main__":
    main()
