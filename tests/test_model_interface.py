"""The SignModel contract that the few-shot, open-set and transfer features rely on."""

import torch
from torch import nn

from src.models.base import SignModel


class _MeanPoolModel(SignModel):
    """Smallest possible encoder: project each frame, then masked mean over time."""

    def __init__(self, in_features: int, embedding_dim: int, num_classes: int) -> None:
        super().__init__(embedding_dim, num_classes)
        self.proj = nn.Linear(in_features, embedding_dim)

    def embed(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        h = self.proj(x) * mask.unsqueeze(-1)
        return h.sum(1) / mask.sum(1, keepdim=True).clamp(min=1)


def _batch(b: int = 4, t: int = 16, f: int = 10) -> tuple[torch.Tensor, torch.Tensor]:
    mask = torch.ones(b, t, dtype=torch.bool)
    mask[0, 8:] = False  # first sample is padded after frame 8
    return torch.randn(b, t, f), mask


def test_shapes() -> None:
    model = _MeanPoolModel(10, 32, 5)
    x, mask = _batch()
    assert model.embed(x, mask).shape == (4, 32)
    assert model(x, mask).shape == (4, 5)


def test_normalized_embedding_is_unit_length() -> None:
    model = _MeanPoolModel(10, 32, 5)
    x, mask = _batch()
    norms = model.normalized_embedding(x, mask).norm(dim=-1)
    assert torch.allclose(norms, torch.ones_like(norms), atol=1e-5)


def test_padding_does_not_change_embedding() -> None:
    model = _MeanPoolModel(10, 32, 5)
    x, mask = _batch()
    x_garbage = x.clone()
    x_garbage[0, 8:] = 1e3  # change only the padded frames
    assert torch.allclose(model.embed(x, mask)[0], model.embed(x_garbage, mask)[0], atol=1e-5)


def test_reset_head_keeps_encoder() -> None:
    model = _MeanPoolModel(10, 32, 250)
    encoder_before = model.proj.weight.clone()
    model.reset_head(50)
    x, mask = _batch()
    assert model(x, mask).shape == (4, 50)
    assert torch.equal(model.proj.weight, encoder_before)


def test_gru_ignores_padding() -> None:
    from src.models.gru import GRUClassifier

    torch.manual_seed(0)
    model = GRUClassifier(in_features=10, num_classes=5, hidden_size=16, dropout=0.0).eval()
    x, mask = _batch()  # sample 0 is padded after frame 8
    x_garbage = x.clone()
    x_garbage[0, 8:] = 1e3
    with torch.no_grad():
        assert torch.allclose(model.embed(x, mask)[0], model.embed(x_garbage, mask)[0], atol=1e-5)
        # And a padded clip gives the same embedding as the same clip without padding.
        short = model.embed(x[:1, :8], mask[:1, :8])
    assert torch.allclose(model.embed(x, mask)[0], short[0], atol=1e-5)
