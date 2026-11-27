"""Recover anonymous signer IDs for INCLUDE-50 / INCLUDE (the dataset does not publish them).

Step 1 (automatic): group videos by OUTFIT. Within a recording session a signer's clothing
is constant and differs between signers, even when two signers alternate clip by clip
(so camera file numbers alone cannot separate them). Each video is described by a colour
histogram of its torso (shoulders to hips, located with the pose landmarks), averaged over
the first and last frames, where the signer stands still. Videos are then clustered
hierarchically.

Step 2 (human): one person can wear several outfits across sessions, and telling faces
apart is a human judgement. A reviewer checks the contact sheets and fills in
data/signers/<subset>/outfit_to_person.csv, which maps each outfit to an anonymous person ID.
For full INCLUDE, `seed` pre-fills that file from the already reviewed INCLUDE-50 IDs: an
outfit whose INCLUDE-50 videos all belong to one reviewed signer inherits that signer's ID,
so only outfits with no reviewed videos (or conflicting ones) need a human decision.

Step 3: `apply` writes the final per-video signer IDs (S1, S2, ...). A person given as an
existing ID ("S5") keeps it; other persons get new IDs after the highest existing one, so
INCLUDE-50 and INCLUDE share IDs for the same people.

Usage:
  python scripts/cluster_signers.py cluster [--subset include50] [--threshold 0.35]  # outfits + sheets
  python scripts/cluster_signers.py seed --subset include --from include50           # inherit reviewed IDs
  python scripts/cluster_signers.py apply [--subset include50]                       # after the review

Everything goes to data/signers/<subset>/ (gitignored): images of people stay off GitHub.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import pdist
from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parents[1]
VIDEOS = REPO_ROOT / "data" / "raw" / "include" / "videos"
LANDMARKS = REPO_ROOT / "data" / "landmarks" / "include"
SIGNERS_ROOT = REPO_ROOT / "data" / "signers"


def out_dir(subset: str) -> Path:
    return SIGNERS_ROOT / subset

P = 489  # pose block offset
NOSE, L_SH, R_SH, L_HIP, R_HIP = P + 0, P + 11, P + 12, P + 23, P + 24
HIST_BINS = (12, 4, 4)  # hue, saturation, value


def _read_frame(path: Path, index: int) -> np.ndarray | None:
    cap = cv2.VideoCapture(str(path))
    cap.set(cv2.CAP_PROP_POS_FRAMES, index)
    ok, frame = cap.read()
    cap.release()
    return frame if ok else None


def _torso_box(lm: np.ndarray, w: int, h: int) -> tuple[int, int, int, int] | None:
    pts = lm[[L_SH, R_SH, L_HIP, R_HIP], :2]
    if np.isnan(pts).any():
        return None
    xs, ys = pts[:, 0] * w, pts[:, 1] * h
    x0, x1 = int(xs.min()), int(xs.max())
    y0, y1 = int(ys[:2].mean()), int(ys[2:].mean())
    pad = (x1 - x0) // 10  # shrink inwards slightly so the background is excluded
    return x0 + pad, y0 + pad, x1 - pad, y1


def _face_box(lm: np.ndarray, w: int, h: int) -> tuple[int, int, int, int] | None:
    nose, ls, rs = lm[NOSE, :2], lm[L_SH, :2], lm[R_SH, :2]
    if np.isnan([*nose, *ls, *rs]).any():
        return None
    half = int(abs(ls[0] - rs[0]) * w * 0.45)
    cx, cy = int(nose[0] * w), int(nose[1] * h)
    return cx - half, cy - int(half * 1.3), cx + half, cy + int(half * 0.9)


def _crop(frame: np.ndarray, box: tuple[int, int, int, int]) -> np.ndarray:
    x0, y0, x1, y1 = box
    h, w = frame.shape[:2]
    return frame[max(y0, 0):min(y1, h), max(x0, 0):min(x1, w)]


def describe(row: pd.Series) -> tuple[np.ndarray | None, np.ndarray | None]:
    """(torso colour histogram, face crop) for one video, from its first and last frames."""
    lms = np.load(LANDMARKS / row.landmarks_path)
    hists, face = [], None
    for idx in (2, len(lms) - 3):  # a couple of frames in from each end
        frame = _read_frame(VIDEOS / row.video_path, idx)
        if frame is None:
            continue
        h, w = frame.shape[:2]
        lm = np.nanmedian(lms[max(idx - 2, 0):idx + 3], axis=0)
        box = _torso_box(lm, w, h)
        if box is not None:
            hsv = cv2.cvtColor(_crop(frame, box), cv2.COLOR_BGR2HSV)
            hist = cv2.calcHist([hsv], [0, 1, 2], None, HIST_BINS, [0, 180, 0, 256, 0, 256]).ravel()
            hists.append(hist / max(hist.sum(), 1))
        fbox = _face_box(lm, w, h)
        if face is None and fbox is not None:
            face = _crop(frame, fbox)
    return (np.mean(hists, axis=0) if hists else None), face


def _tile(img: np.ndarray, size: tuple[int, int], label: str) -> np.ndarray:
    t = cv2.resize(img, size) if img is not None and img.size else np.zeros((size[1], size[0], 3), np.uint8)
    for colour, thick in (((0, 0, 0), 3), ((255, 255, 255), 1)):
        cv2.putText(t, label, (3, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.45, colour, thick)
    return t


def _grid(tiles: list[np.ndarray], cols: int) -> np.ndarray:
    blank = np.zeros_like(tiles[0])
    tiles = tiles + [blank] * (-len(tiles) % cols)
    return np.vstack([np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles), cols)])


def cmd_cluster(args: argparse.Namespace) -> None:
    OUT = out_dir(args.subset)
    meta = pd.read_csv(LANDMARKS / "metadata.csv")
    meta = meta[meta[f"split_{args.subset}"].notna()]
    feats, faces, bodies, keep = [], [], [], []
    for i, row in tqdm(list(meta.iterrows()), desc="describing videos"):
        hist, face = describe(row)
        if hist is None:
            print(f"no torso found, skipped: {row.video_path}")
            continue
        feats.append(np.sqrt(hist))  # sqrt -> Euclidean distance = Hellinger distance (up to sqrt 2)
        faces.append(face)
        keep.append(i)
    X = np.stack(feats)
    Z = linkage(pdist(X), method="average")
    for t in (0.25, 0.30, 0.35, 0.40, 0.45, 0.50):
        print(f"threshold {t:.2f}: {len(set(fcluster(Z, t, 'distance')))} outfits")
    labels = fcluster(Z, args.threshold, "distance")

    df = meta.loc[keep, ["video_path", "sign", "label_key", f"split_{args.subset}"]].copy()
    df["file_number"] = df.video_path.str.extract(r"MVI_(\d+)", expand=False).astype(int)
    df["session"] = np.where(df.video_path.str.upper().str.endswith(".MP4"), "MP4", "MOV")
    # Name outfits O1, O2, ... in order of their first file number, so the IDs are stable and readable.
    order = (df.assign(c=labels).groupby("c").file_number.min().sort_values().index)
    rename = {c: f"O{k + 1}" for k, c in enumerate(order)}
    df["outfit"] = [rename[c] for c in labels]
    face_of = dict(zip(df.index, faces))

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "outfits").mkdir(exist_ok=True)
    df.to_csv(OUT / "outfits.csv", index=False)

    # One sheet per outfit: up to 40 face+torso thumbnails, to check the outfit is one person.
    for outfit, g in df.groupby("outfit"):
        tiles = []
        for i, r in g.sort_values("file_number").head(40).iterrows():
            lms = np.load(LANDMARKS / meta.at[i, "landmarks_path"])
            frame = _read_frame(VIDEOS / r.video_path, 2)
            lm = np.nanmedian(lms[:5], axis=0)
            box = _face_box(lm, frame.shape[1], frame.shape[0])
            tb = _torso_box(lm, frame.shape[1], frame.shape[0])
            crop = _crop(frame, (box[0], box[1], box[2], tb[3])) if box and tb else frame
            tiles.append(_tile(crop, (120, 200), f"{r.session[1]}{r.file_number}"))
        cv2.imwrite(str(OUT / "outfits" / f"{outfit}.jpg"), _grid(tiles, 10))

    # Overview: one row per outfit, 4 face crops each, to decide which outfits are the same person.
    rows = []
    sizes = df.outfit.value_counts()
    for outfit in sorted(df.outfit.unique(), key=lambda o: int(o[1:])):
        g = df[df.outfit == outfit].sort_values("file_number")
        pick = g.iloc[np.linspace(0, len(g) - 1, min(4, len(g))).astype(int)]
        tiles = [_tile(face_of[i], (160, 190), f"{outfit} ({sizes[outfit]})" if k == 0 else "")
                 for k, i in enumerate(pick.index)]
        tiles += [np.zeros_like(tiles[0])] * (4 - len(tiles))
        rows.append(np.hstack(tiles))
    for k in range(0, len(rows), 10):
        cv2.imwrite(str(OUT / f"faces_overview_{k // 10 + 1}.jpg"), np.vstack(rows[k:k + 10]))

    template = OUT / "outfit_to_person.csv"
    if not template.exists():
        pd.DataFrame({"outfit": sorted(df.outfit.unique(), key=lambda o: int(o[1:])), "person": ""}) \
            .to_csv(template, index=False)
    print(f"\n{df.outfit.nunique()} outfits at threshold {args.threshold}; sheets in {OUT}")
    print(df.groupby("outfit").agg(videos=("video_path", "size"), signs=("sign", "nunique"),
                                   first=("file_number", "min"), last=("file_number", "max"),
                                   session=("session", "first"))
          .sort_values("first").to_string())


def cmd_seed(args: argparse.Namespace) -> None:
    """Pre-fill outfit_to_person.csv for ``--subset`` from the reviewed IDs of ``--from``."""
    OUT = out_dir(args.subset)
    outfits = pd.read_csv(OUT / "outfits.csv")
    ref = pd.read_csv(out_dir(args.ref) / "signers.csv")[["video_path", "signer"]]
    m = outfits.merge(ref, on="video_path", how="left")
    rows = []
    for outfit, g in m.groupby("outfit"):
        known = g.signer.dropna().value_counts()
        files = f"{g.file_number.min()}-{g.file_number.max()}"
        base = {"outfit": outfit, "videos": len(g), "file_numbers": files, "session": g.session.iloc[0]}
        if len(known) == 1:
            rows.append({**base, "person": known.index[0], "confidence": "inherited",
                         "note": f"{known.iloc[0]}/{len(g)} videos reviewed in {args.ref}"})
        elif len(known) > 1:
            rows.append({**base, "person": "", "confidence": "conflict",
                         "note": "mixes reviewed signers " + ", ".join(f"{s} ({n})" for s, n in known.items())})
        else:
            rows.append({**base, "person": "", "confidence": "new", "note": ""})
    df = pd.DataFrame(rows).sort_values("outfit", key=lambda o: o.str[1:].astype(int))
    path = OUT / "outfit_to_person.csv"
    if path.exists() and not args.force:
        sys.exit(f"{path} exists; pass --force to overwrite (it may hold review decisions)")
    df[["outfit", "person", "confidence", "note", "videos", "file_numbers", "session"]].to_csv(path, index=False)
    print(df.confidence.value_counts().to_string())
    print(f"-> {path}")


def cmd_apply(args: argparse.Namespace) -> None:
    OUT = out_dir(args.subset)
    outfits = pd.read_csv(OUT / "outfits.csv")
    mapping = pd.read_csv(OUT / "outfit_to_person.csv", dtype=str).fillna("")
    missing = mapping.outfit[mapping.person.str.strip() == ""].tolist()
    if missing:
        sys.exit(f"outfit_to_person.csv: no person given for {missing}")
    # Follow chains (e.g. O31 -> O30 -> O3) so every outfit maps to its root person.
    parent = dict(zip(mapping.outfit, mapping.person.str.strip()))
    def root(o: str) -> str:
        seen = []
        while parent.get(o, o) != o:
            if o in seen:
                sys.exit(f"outfit_to_person.csv: cycle {seen + [o]}")
            seen.append(o)
            o = parent[o]
        return o
    mapping["person"] = mapping.outfit.map(root)
    # Anonymous IDs: persons already given as "S<n>" keep their ID; the others get S1, S2, ...
    # (after the highest existing ID) in order of first appearance.
    m = outfits.merge(mapping, on="outfit", how="left")
    first = m.groupby("person").file_number.min().sort_values()
    existing = [p for p in first.index if re.fullmatch(r"S\d+", p)]
    start = max((int(p[1:]) for p in existing), default=0)
    sid = {p: p for p in existing}
    sid.update({p: f"S{start + k + 1}" for k, p in enumerate(p for p in first.index if p not in sid)})
    m["signer"] = m.person.map(sid)
    m[["video_path", "outfit", "signer"]].to_csv(OUT / "signers.csv", index=False)
    print(f"{m.signer.nunique()} signers from {m.outfit.nunique()} outfits -> {OUT / 'signers.csv'}")
    print(m.groupby("signer").agg(videos=("video_path", "size"), signs=("sign", "nunique"),
                                  outfits=("outfit", "nunique")).to_string())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(required=True)
    p = sub.add_parser("cluster")
    p.add_argument("--subset", default="include50", choices=["include50", "include"])
    p.add_argument("--threshold", type=float, default=0.35)
    p.set_defaults(func=cmd_cluster)
    p = sub.add_parser("seed")
    p.add_argument("--subset", default="include", choices=["include50", "include"])
    p.add_argument("--from", dest="ref", default="include50", choices=["include50", "include"])
    p.add_argument("--force", action="store_true")
    p.set_defaults(func=cmd_seed)
    p = sub.add_parser("apply")
    p.add_argument("--subset", default="include50", choices=["include50", "include"])
    p.set_defaults(func=cmd_apply)
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
