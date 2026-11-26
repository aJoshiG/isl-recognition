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
