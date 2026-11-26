"""Print the environment this project runs in, and confirm the key pieces work.

Run from the repo root:  python scripts/check_env.py
Exits with a non-zero code if a required check fails.
"""

from __future__ import annotations

import os
import platform
import shutil
import sys
from pathlib import Path

# Hide MediaPipe/TFLite C++ log spam before mediapipe is imported.
os.environ.setdefault("GLOG_minloglevel", "2")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))


def section(title: str) -> None:
    print(f"\n== {title}")


def main() -> int:
    failures: list[str] = []

    section("System")
    print(f"OS:      {platform.system()} {platform.release()} ({platform.version()})")
    print(f"Python:  {sys.version.split()[0]}  ({sys.executable})")
    if sys.version_info[:2] not in {(3, 10), (3, 11)}:
        failures.append("Python must be 3.10 or 3.11")
    free_gb = shutil.disk_usage(REPO_ROOT).free / 1e9
    print(f"Disk:    {free_gb:.0f} GB free on the project drive")

    section("PyTorch")
    import torch

    print(f"torch:   {torch.__version__}  (built for CUDA {torch.version.cuda})")
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        print(f"GPU:     {props.name}, {props.total_memory / 2**30:.1f} GiB VRAM")
        x = torch.randn(1024, 1024, device="cuda")
        y = (x @ x).sum().item()  # forces the kernel to actually run
        print(f"CUDA matmul ran OK (checksum {y:.1f})")
    elif torch.backends.mps.is_available():
        print("GPU:     Apple MPS available")
    else:
        print("GPU:     none, training will use the CPU")

    section("MediaPipe Holistic")
    import cv2
    import mediapipe as mp
    import numpy as np

    print(f"mediapipe: {mp.__version__}   opencv: {cv2.__version__}   numpy: {np.__version__}")
    from src.utils import load_config

    expected = load_config("data")["mediapipe"]["version"]
    if mp.__version__ != expected:
        failures.append(f"mediapipe {mp.__version__} != pinned {expected} in configs/data.yaml")
    try:
        with mp.solutions.holistic.Holistic(static_image_mode=True) as holistic:
            result = holistic.process(np.zeros((480, 640, 3), dtype=np.uint8))
        # A blank frame contains no person, so every part should be None.
        print(f"Holistic ran on a blank frame (person found: {result.pose_landmarks is not None})")
    except Exception as exc:  # noqa: BLE001 - report any failure clearly
        failures.append(f"MediaPipe Holistic failed: {exc!r}")

    section("Other packages")
    import onnx
    import onnxruntime
    import pandas
    import pyarrow
    import sklearn

    for mod in (onnx, onnxruntime, pandas, pyarrow, sklearn):
        print(f"{mod.__name__:12s} {mod.__version__}")

    section("Result")
    if failures:
        for f in failures:
            print(f"FAIL: {f}")
        return 1
    print("All checks passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
