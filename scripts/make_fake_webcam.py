"""Concatenate a few INCLUDE clips into a 960x540, 25 fps Y4M file: a fake webcam for the browser e2e test.

Chromium plays a Y4M file as the camera with --use-file-for-fake-video-capture. INCLUDE videos are
filmed with an ordinary (unmirrored) camera facing the signer, like a webcam, and 960x540 is not
INCLUDE's 1920x1080, so the page's real-frame-size path is exercised.

Usage:  python scripts/make_fake_webcam.py <out.y4m> [num_clips=6]   (prints the clip order as JSON)
The file is large (~55 MB per second of video): write it outside the repo.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
import cv2
import pandas as pd

out_path, n = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 6
m = pd.read_csv(ROOT / "data/landmarks/include/metadata.csv")
h = pd.read_csv(ROOT / "experiments/handedness_include.csv").set_index("label_key").handedness
m = m[m.video_path.str.endswith(".MP4") & (m.fps == 25)].copy()
m["hand"] = m.label_key.map(h)
pick = pd.concat([m[m.hand == "one"].sample(n // 2, random_state=3), m[m.hand == "two"].sample(n - n // 2, random_state=3)])
W, H = 960, 540
with open(out_path, "wb") as f:
    f.write(f"YUV4MPEG2 W{W} H{H} F25:1 Ip A1:1 C420jpeg\n".encode())
    order = []
    for r in pick.itertuples():
        cap = cv2.VideoCapture(str(ROOT / "data/raw/include/videos" / r.video_path))
        k = 0
        while True:
            ok, bgr = cap.read()
            if not ok:
                break
            yuv = cv2.cvtColor(cv2.resize(bgr, (W, H), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2YUV_I420)
            f.write(b"FRAME\n" + yuv.tobytes())
            k += 1
        order.append({"video": r.video_path, "label": r.label_key, "hand": r.hand, "frames": k})
print(json.dumps(order, indent=1))
