"""Smoke tests for the Phase 1 setup: configs, seeding, and the GPU."""

import pytest
import torch

from src.utils import get_device, load_config, set_seed


def test_configs_load() -> None:
    for name in ("data", "model", "train"):
        cfg = load_config(name)
        assert isinstance(cfg, dict) and cfg, f"configs/{name}.yaml is empty"


def test_layout_covers_543_landmarks_without_gaps() -> None:
    layout = load_config("data")["layout"]
    spans = sorted(layout["parts"].values())
    assert spans[0][0] == 0
    for (_, end), (start, _) in zip(spans, spans[1:]):
        assert end == start, "landmark parts must be contiguous"
    assert spans[-1][1] == layout["num_landmarks"] == 543


def test_set_seed_is_reproducible() -> None:
    set_seed(123)
    a = torch.randn(5)
    set_seed(123)
    b = torch.randn(5)
    assert torch.equal(a, b)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="no CUDA GPU")
def test_cuda_device_works() -> None:
    device = get_device("cuda")
    x = torch.ones(8, 8, device=device)
    assert device.type == "cuda" and (x @ x).sum().item() == 512.0


@pytest.mark.parametrize("subset", ["include50", "include"])
def test_fewshot_holdout_config_matches_frozen_file(subset: str) -> None:
    import json

    from src.utils import REPO_ROOT

    cfg = load_config("data")["splits"]["fewshot_holdout"][subset]["signs"]
    frozen = json.loads((REPO_ROOT / "experiments" / f"fewshot_holdout_{subset}.json").read_text(encoding="utf-8"))
    assert sorted(cfg) == sorted(s["label_key"] for s in frozen["signs"])
    assert len(cfg) == len(set(cfg)) == frozen["num_signs"]
