"""Read the true frame timing of MP4/MOV files from their container headers (no ffmpeg needed).

OpenCV's ``CAP_PROP_FPS`` is a nominal value. The container stores the real timing: the video
track's ``mdhd`` box gives a timescale (ticks per second), and its ``stts`` box lists
how many ticks each frame lasts. This script reads those boxes directly (ISO base media
file format, which both .MP4 and .MOV use) and reports, per video: frame count, duration,
mean fps, and whether the frame durations are constant (variable frame rate would matter
for velocity features).

Usage:
    python scripts/probe_video_timing.py [--limit N]   # writes experiments/include_video_timing.csv
"""

from __future__ import annotations

import argparse
import struct
import sys
from pathlib import Path
from typing import BinaryIO, Iterator

import pandas as pd
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
CONTAINERS = {b"moov", b"trak", b"mdia", b"minf", b"stbl"}


def _boxes(f: BinaryIO, start: int, end: int) -> Iterator[tuple[bytes, int, int]]:
    """Yield (type, payload start, box end) for the boxes in [start, end)."""
    pos = start
    while pos + 8 <= end:
        f.seek(pos)
        size, kind = struct.unpack(">I4s", f.read(8))
        header = 8
        if size == 1:  # 64-bit size
            size = struct.unpack(">Q", f.read(8))[0]
            header = 16
        elif size == 0:  # box runs to the end of the file
            size = end - pos
        if size < header:
            raise ValueError(f"corrupt box {kind!r} at {pos}")
        yield kind, pos + header, pos + size
        pos += size


def _find(f: BinaryIO, start: int, end: int, kind: bytes) -> list[tuple[int, int]]:
    return [(s, e) for k, s, e in _boxes(f, start, end) if k == kind]


def video_timing(path: Path) -> dict:
    with path.open("rb") as f:
        f.seek(0, 2)
        size = f.tell()
        (moov,) = _find(f, 0, size, b"moov")
        for trak in _find(f, *moov, b"trak"):
            (mdia,) = _find(f, *trak, b"mdia")
            (hdlr,) = _find(f, *mdia, b"hdlr")
            f.seek(hdlr[0] + 8)  # version/flags (4) + pre_defined (4), then handler type
            if f.read(4) != b"vide":
                continue
            (mdhd,) = _find(f, *mdia, b"mdhd")
            f.seek(mdhd[0])
            version = f.read(1)[0]
            f.seek(mdhd[0] + (20 if version == 1 else 12))
            timescale = struct.unpack(">I", f.read(4))[0]
            (minf,) = _find(f, *mdia, b"minf")
            (stbl,) = _find(f, *minf, b"stbl")
            (stts,) = _find(f, *stbl, b"stts")
            f.seek(stts[0] + 4)
            n = struct.unpack(">I", f.read(4))[0]
            entries = [struct.unpack(">II", f.read(8)) for _ in range(n)]  # (count, delta)
            frames = sum(c for c, _ in entries)
            ticks = sum(c * d for c, d in entries)
            deltas = {d for _, d in entries}
            return {"frames": frames, "duration_s": ticks / timescale, "fps": frames * timescale / ticks,
                    "constant_frame_rate": len(deltas) == 1, "timescale": timescale}
    raise ValueError(f"no video track: {path}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()
    meta = pd.read_csv(ROOT / "data/landmarks/include/metadata.csv")
    if args.limit:
        meta = meta.sample(args.limit, random_state=0)
    rows = []
    for r in tqdm(meta.itertuples(), total=len(meta), desc="probe", file=sys.stdout):
        try:
            t = video_timing(ROOT / "data/raw/include/videos" / r.video_path)
            rows.append({"video_path": r.video_path, **t, "error": ""})
        except Exception as exc:  # noqa: BLE001 - report and continue
            rows.append({"video_path": r.video_path, "error": f"{type(exc).__name__}: {exc}"})
    out = pd.DataFrame(rows)
    out.to_csv(ROOT / "experiments/include_video_timing.csv", index=False)
    ok = out[out.error == ""].merge(meta[["video_path", "fps", "num_frames"]], on="video_path",
                                    suffixes=("", "_opencv"))
    print(f"probed {len(ok)}/{len(out)}")
    print("container fps:", ok.fps.round(3).value_counts().to_dict())
    print("constant frame rate:", ok.constant_frame_rate.value_counts().to_dict())
    print("frames container - decoded:", (ok.frames - ok.num_frames).value_counts().to_dict())
    print(ok.duration_s.describe().round(2).to_string())


if __name__ == "__main__":
    main()
