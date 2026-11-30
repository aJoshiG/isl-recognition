"""Nothing from the datasets may ever be published: not in git, not in the deployed web/ folder.

The Google ISLR competition rules (section 7B) forbid publishing or redistributing the Competition
Data, and INCLUDE's videos and our extracted landmarks are not ours to redistribute either. Only
code, aggregate results and the trained model may be committed. These checks run on what git
TRACKS (and on everything in web/, which is what gets deployed).
"""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
GIT = shutil.which("git")
pytestmark = pytest.mark.skipif(GIT is None or not (ROOT / ".git").exists(), reason="not a git checkout")

# Raw data, landmark arrays, caches and video formats.
DATA_SUFFIXES = {".npy", ".npz", ".parquet", ".arrow", ".feather", ".h5", ".hdf5", ".pkl", ".pickle",
                 ".mov", ".mp4", ".avi", ".webm", ".mkv", ".y4m", ".zip", ".tar", ".gz", ".tfrecord"}
# What a static deployment of web/ may contain.
WEB_ALLOWED = {".html", ".css", ".js", ".mjs", ".json", ".onnx", ".bin", ".md", ".svg", ".png", ".ico", ".gif"}
WEB_MODEL_FILES = {"isl_transformer.onnx", "centroids.bin", "model_config.json", "README.md"}


def tracked() -> list[str]:
    out = subprocess.run([GIT, "ls-files"], cwd=ROOT, capture_output=True, text=True, check=True).stdout
    return [p for p in out.splitlines() if p]


def test_no_dataset_files_are_tracked() -> None:
    files = tracked()
    assert not [p for p in files if p.startswith("data/")], "files under data/ are tracked"
    assert not [p for p in files if Path(p).suffix.lower() in DATA_SUFFIXES], "data-like files are tracked"


def test_web_folder_contains_only_site_files() -> None:
    web = ROOT / "web"
    bad = [p.relative_to(ROOT).as_posix() for p in web.rglob("*")
           if p.is_file() and p.name != ".gitkeep" and p.suffix.lower() not in WEB_ALLOWED]
    assert not bad, f"unexpected files in web/: {bad}"
    model = {p.name for p in (web / "model").iterdir() if p.is_file()} if (web / "model").exists() else set()
    assert model <= WEB_MODEL_FILES, f"unexpected files in web/model/: {model - WEB_MODEL_FILES}"


def test_web_binaries_are_only_the_model() -> None:
    # A .bin or .json in web/ could hide landmarks; only the known model files may be binary/large.
    for p in (ROOT / "web").rglob("*"):
        if p.is_file() and p.stat().st_size > 1_000_000:
            assert p.name == "isl_transformer.onnx", f"large file in web/: {p}"
    cent = ROOT / "web" / "model" / "centroids.bin"
    if cent.exists():
        import json
        cfg = json.loads((ROOT / "web" / "model" / "model_config.json").read_text(encoding="utf-8"))
        assert cent.stat().st_size == 4 * (len(cfg["labels"]) - 1) * cfg["embedding_dim"]  # [signs, D] float32 only
