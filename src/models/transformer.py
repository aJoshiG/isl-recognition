"""Main model: Transformer encoder over the frame sequence.

How it differs from the GRU:

* **Self-attention:** every frame looks at every other frame in a single step and decides how
  much each matters ("attention weights"). A GRU passes information along one frame at a
  time, so distant frames interact only through the hidden state. Attention can link the
  start and end of a sign directly, e.g. where a hand began and where it finished.
* **Positional embedding:** attention by itself treats the sequence as an unordered set,
  so we add a learned vector per frame position. Without it, a sign played backwards would
  look identical.
* **Padding mask:** padded frames are excluded as attention keys, so no real frame ever
  attends to padding, and they are excluded from pooling.
* **Pre-norm layers** (LayerNorm before attention and the feed-forward block) train more
  stably than the original post-norm design, especially on small datasets.
"""

from __future__ import annotations

import torch
from torch import nn

from src.models.base import SignModel


class TransformerClassifier(SignModel):
    def __init__(self, in_features: int, num_classes: int, max_frames: int = 64, d_model: int = 192,
                 num_heads: int = 4, num_layers: int = 4, ff_dim: int = 384, dropout: float = 0.2) -> None:
        super().__init__(embedding_dim=d_model, num_classes=num_classes)
        self.max_frames = max_frames
        self.frame_proj = nn.Sequential(nn.Linear(in_features, d_model), nn.LayerNorm(d_model))
        self.pos_embedding = nn.Parameter(torch.zeros(1, max_frames, d_model))
        nn.init.trunc_normal_(self.pos_embedding, std=0.02)
        self.input_dropout = nn.Dropout(dropout)
        layer = nn.TransformerEncoderLayer(d_model, num_heads, ff_dim, dropout=dropout, activation="gelu",
                                           batch_first=True, norm_first=True)
        # enable_nested_tensor=False keeps one plain code path (also needed for ONNX export later).
        self.encoder = nn.TransformerEncoder(layer, num_layers, enable_nested_tensor=False)
        self.final_norm = nn.LayerNorm(d_model)
        self.head_dropout = nn.Dropout(dropout)

    def embed(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        t = x.shape[1]
        if t > self.max_frames:
            raise ValueError(f"sequence of {t} frames exceeds max_frames={self.max_frames}")
        h = self.frame_proj(x) + self.pos_embedding[:, :t]
        h = self.encoder(self.input_dropout(h), src_key_padding_mask=~mask)  # True = ignore
        h = self.final_norm(h)
        m = mask.unsqueeze(-1).to(h.dtype)
        return (h * m).sum(1) / m.sum(1).clamp(min=1)  # masked mean over real frames

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        return self.head(self.head_dropout(self.embed(x, mask)))
