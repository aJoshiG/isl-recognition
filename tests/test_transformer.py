"""Transformer behaviour, plus a learn-something sanity check for both models."""

import pytest
import torch

from src.models.gru import GRUClassifier
from src.models.transformer import TransformerClassifier
from src.train import build_model
from src.utils import load_config

F, C, T = 12, 4, 16


def _model(**kw) -> TransformerClassifier:
    torch.manual_seed(0)
    args = dict(in_features=F, num_classes=C, max_frames=T, d_model=32, num_heads=4, num_layers=2,
                ff_dim=64, dropout=0.0)
    args.update(kw)
    return TransformerClassifier(**args).eval()


def _batch(b: int = 3) -> tuple[torch.Tensor, torch.Tensor]:
    torch.manual_seed(1)
    mask = torch.ones(b, T, dtype=torch.bool)
    mask[0, 10:] = False  # sample 0 padded after frame 10
    return torch.randn(b, T, F), mask


def test_shapes_and_embedding() -> None:
    model = _model()
    x, mask = _batch()
    assert model.embed(x, mask).shape == (3, 32)
    assert model(x, mask).shape == (3, C)


def test_padding_is_ignored() -> None:
    model = _model()
    x, mask = _batch()
    x2 = x.clone()
    x2[0, 10:] = 1e3
    with torch.no_grad():
        a, b = model.embed(x, mask), model.embed(x2, mask)
        short = model.embed(x[:1, :10], mask[:1, :10])
    assert torch.allclose(a[0], b[0], atol=1e-5)
    assert torch.allclose(a[0], short[0], atol=1e-5)  # padded == unpadded


def test_frame_order_matters() -> None:
    # Positional embedding at work: the same frames in reverse order give a different embedding.
    model = _model()
    with torch.no_grad():
        model.pos_embedding.normal_(0, 1.0)  # make the positional signal clearly visible
    x, mask = _batch()
    with torch.no_grad():
        fwd = model.embed(x[1:2], mask[1:2])
        rev = model.embed(x[1:2].flip(1), mask[1:2])
    assert not torch.allclose(fwd, rev, atol=1e-3)


def test_too_long_sequence_is_rejected() -> None:
    model = _model()
    with pytest.raises(ValueError):
        model(torch.randn(1, T + 1, F), torch.ones(1, T + 1, dtype=torch.bool))


def test_build_model_uses_config() -> None:
    cfg = load_config("model")
    model = build_model("transformer", cfg, in_features=494, num_classes=50, max_frames=64)
    assert isinstance(model, TransformerClassifier)
    assert model.embedding_dim == cfg["transformer"]["d_model"]
    assert model.pos_embedding.shape == (1, 64, cfg["transformer"]["d_model"])


@pytest.mark.parametrize("make", [
    lambda: TransformerClassifier(F, C, max_frames=T, d_model=32, num_heads=4, num_layers=2, ff_dim=64, dropout=0.0),
    lambda: GRUClassifier(F, C, hidden_size=32, dropout=0.0),
], ids=["transformer", "gru"])
def test_model_can_overfit_tiny_dataset(make) -> None:
    # 16 random clips with random labels must be memorised: proves gradients reach every layer.
    torch.manual_seed(0)
    model = make().train()
    x = torch.randn(16, T, F)
    mask = torch.ones(16, T, dtype=torch.bool)
    mask[::2, 12:] = False
    y = torch.randint(0, C, (16,))
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
    for _ in range(150):
        loss = torch.nn.functional.cross_entropy(model(x, mask), y)
        opt.zero_grad()
        loss.backward()
        opt.step()
    model.eval()
    with torch.no_grad():
        assert (model(x, mask).argmax(1) == y).float().mean() == 1.0
