"""The browser's preprocessing and decision rule (web/js/preprocessing.js) must match Python exactly.

Python preprocesses a set of raw windows; Node runs the JS port on the same raw input; the
features, masks and raised-wrist gate must agree. Cases: synthetic edge cases (always), plus
real INCLUDE clips and live-style 64-frame windows when the landmark data is on disk.
The decision rule (no-sign class, centroid-cosine rejection, 3-window smoothing) is compared on
random logits and embeddings against src/open_set.decide and src/stream.smooth.
"""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from src.data.preprocessing import OFFSETS, Preprocessor, active_segment, normalize
from src.open_set import Calibration, Outputs, decide
from src.stream import smooth
from src.utils import load_config

ROOT = Path(__file__).resolve().parents[1]
NODE = shutil.which("node")
pytestmark = pytest.mark.skipif(NODE is None, reason="Node.js not installed")
TOL = 1e-4  # JS computes in float64, Python in float32


def _synthetic(pre: Preprocessor) -> list[dict]:
    rng = np.random.default_rng(0)
    L = pre.num_landmarks
    lay = pre.layout

    def clip(t: int) -> np.ndarray:
        p = rng.uniform(0.3, 0.7, size=(t, L, 3)).astype(np.float32)
        p[..., 2] = rng.normal(0, 0.05, size=(t, L))
        p[:, lay.l_shoulder, :2] = (0.55, 0.45)
        p[:, lay.r_shoulder, :2] = (0.45, 0.45)
        p[:, lay.l_wrist, 1] = 0.9   # arms down ...
        p[:, lay.r_wrist, 1] = 0.9
        return p

    cases = []
    a = clip(150)  # long: raised wrist in the middle, so trim + resample
    a[40:120, lay.r_wrist, 1] = 0.35
    cases.append(("long_resampled", a, 1920, 1080, 25.0))
    b = clip(30)   # short: padded; left hand missing in some frames
    b[5:25, lay.l_wrist, 1] = 0.3
    b[::3, lay.parts["left_hand"]] = np.nan
    cases.append(("short_padded_missing_hand", b, 640, 480, 30.0))
    c = clip(64)   # no raised wrist: gate closed, clip kept whole
    cases.append(("no_raised_wrist", c, 1280, 720, 30.0))
    d = clip(50)   # no left shoulder anywhere: fallback centre and scale
    d[:, lay.l_shoulder] = np.nan
    d[10:30, lay.r_wrist, 1] = 0.2
    cases.append(("no_shoulders", d, 1280, 720, 24.0))
    e = clip(80)   # right hand never seen: its hand shape is all missing
    e[:, lay.parts["right_hand"]] = np.nan
    e[20:60, lay.l_wrist, 1] = 0.3
    cases.append(("hand_never_seen", e, 1280, 960, 30.0))
    return [dict(name=n, frames=f, width=w, height=h, fps=fps) for n, f, w, h, fps in cases]


def _real(pre: Preprocessor, n_clips: int = 6) -> list[dict]:
    meta_path = ROOT / "data" / "landmarks" / "include" / "metadata.csv"
    if not meta_path.exists():
        return []
    import pandas as pd

    from src.data.landmark_io import load_landmarks
    meta = pd.read_csv(meta_path).sample(n_clips, random_state=0)
    out = []
    for m in meta.itertuples():
        sel = pre.select(load_landmarks(meta_path.parent / m.landmarks_path))
        size = dict(width=int(m.width), height=int(m.height), fps=float(m.fps))
        out.append(dict(name=f"real_{m.video_path}", frames=sel, **size))
        if len(sel) > 64:  # a live-style 64-frame window cut from the middle of the clip
            s = len(sel) // 3
            out.append(dict(name=f"window_{m.video_path}", frames=sel[s:s + 64], **size))
    return out


def _jsonable(a: np.ndarray) -> list:
    return [[None if np.isnan(v) else float(v) for v in f.reshape(-1)] for f in a]


@pytest.fixture(scope="module")
def run(tmp_path_factory) -> tuple[Preprocessor, list[dict], dict, dict]:
    cfg = load_config("data")
    pre = Preprocessor(cfg["preprocessing"])
    clips = _synthetic(pre) + _real(pre)

    rng = np.random.default_rng(1)
    num_signs, dim = 12, 16
    cent = rng.normal(size=(num_signs, dim))
    cent /= np.linalg.norm(cent, axis=1, keepdims=True)
    n = 200
    labels = rng.integers(0, num_signs + 1, n)
    logits = rng.normal(size=(n, num_signs + 1)) + 4 * np.eye(num_signs + 1)[labels]
    emb = rng.normal(size=(n, dim)) + 2 * np.r_[cent, np.zeros((1, dim))][labels]
    logits[60:90], emb[60:90] = logits[59], emb[59]  # a run of identical outputs, for smoothing
    emb /= np.linalg.norm(emb, axis=1, keepdims=True)
    decisions = {"logits": logits.tolist(), "embeddings": emb.tolist(), "centroids": cent.tolist(),
                 "num_signs": num_signs, "no_sign_index": num_signs, "threshold": 0.45, "m": 3}

    tmp = tmp_path_factory.mktemp("js")
    fx = {"preprocessing": cfg["preprocessing"], "layout_indices": pre.layout.indices.tolist(),
          "clips": [{**c, "frames": _jsonable(c["frames"])} for c in clips], "decisions": decisions}
    (tmp / "fx.json").write_text(json.dumps(fx), encoding="utf-8")
    subprocess.run([NODE, "tests/js/parity.mjs", str(tmp / "fx.json"), str(tmp / "out.json")], cwd=ROOT, check=True)
    js = json.loads((tmp / "out.json").read_text(encoding="utf-8"))
    return pre, clips, decisions, js


def test_feature_dim(run) -> None:
    pre, _, _, js = run
    assert js["feature_dim"] == pre.feature_dim


def test_features_and_masks_match(run) -> None:
    pre, clips, _, js = run
    assert len(js["clips"]) == len(clips) >= 5
    for c, j in zip(clips, js["clips"]):
        x, mask = pre.finalize(pre.prepare_selected(c["frames"], c["width"], c["height"]), c["fps"])
        jx = np.array(j["x"], dtype=np.float32).reshape(x.shape)
        np.testing.assert_array_equal(np.array(j["mask"], dtype=bool), mask, err_msg=c["name"])
        np.testing.assert_allclose(jx, x, atol=TOL, rtol=0, err_msg=c["name"])


def test_gate_matches(run) -> None:
    pre, clips, _, js = run
    thr = float(pre.trim["threshold"])
    for c, j in zip(clips, js["clips"]):
        py = active_segment(normalize(c["frames"], pre.layout, c["width"], c["height"]), pre.layout, thr) is not None
        assert j["gate"] == py, c["name"]
    assert not js["clips"][2]["gate"]  # the "no_raised_wrist" case really is closed


def test_decision_rule_and_smoothing_match(run) -> None:
    _, _, d, js = run
    k = d["num_signs"]
    cent = np.r_[np.array(d["centroids"]), np.full((1, len(d["centroids"][0])), np.nan)]
    cal = Calibration(no_sign=k, sign_classes=np.arange(k), centroids=cent,
                      thresholds={"centroid_cosine": d["threshold"]})
    out = Outputs(np.array(d["logits"]), np.array(d["embeddings"]), np.zeros(len(d["logits"]), dtype=int))
    raw = decide(out, cal, "centroid_cosine")
    assert js["raw"] == raw.tolist()
    assert js["smoothed"] == smooth(raw, d["m"]).tolist()
    assert (raw >= 0).any() and (raw < 0).any()           # both outcomes were exercised
    assert (smooth(raw, d["m"]) >= 0).any()


def test_left_hand_block_comes_first() -> None:
    # Landmarks 468.. are MediaPipe's LEFT hand (the signer's own left on an unmirrored frame). The
    # JS layout is built from the same index list, so it inherits this order.
    pre = Preprocessor(load_config("data")["preprocessing"])
    assert pre.layout.indices[pre.layout.parts["left_hand"].start] == OFFSETS["left_hand"]


def test_live_logic_node_unit_tests() -> None:
    """web/js/live.js: grid resampling, decision with taught signs, storage, gate + smoothing."""
    r = subprocess.run([NODE, "--test", "tests/js/live.test.mjs"], cwd=ROOT, capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
