"""Baseline: bidirectional GRU over the frame sequence, masked mean pooling, linear head.

Why a GRU baseline: it is the classic sequence model. A recurrent network reads frames in
order and carries a hidden state, so it captures motion over time with few parameters.
The Transformer in Phase 4 has to beat it to justify its extra complexity.
"""

from __future__ import annotations

import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

from src.models.base import SignModel


class GRUClassifier(SignModel):
    def __init__(self, in_features: int, num_classes: int, hidden_size: int = 256,
                 num_layers: int = 2, bidirectional: bool = True, dropout: float = 0.3) -> None:
        directions = 2 if bidirectional else 1
        super().__init__(embedding_dim=hidden_size * directions, num_classes=num_classes)
        # Per-frame projection: mixes the ~500 raw features into a compact frame vector.
        self.frame_proj = nn.Sequential(
            nn.Linear(in_features, hidden_size), nn.LayerNorm(hidden_size), nn.GELU(), nn.Dropout(dropout),
        )
        self.gru = nn.GRU(hidden_size, hidden_size, num_layers=num_layers, batch_first=True,
                          bidirectional=bidirectional, dropout=dropout if num_layers > 1 else 0.0)
        self.head_dropout = nn.Dropout(dropout)

    def embed(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        h = self.frame_proj(x)
        lengths = mask.sum(1).clamp(min=1).cpu()
        # Packing makes the GRU stop at each clip's real length, so padding never enters the
        # hidden state, in either direction.
        packed = pack_padded_sequence(h, lengths, batch_first=True, enforce_sorted=False)
        out, _ = self.gru(packed)
        out, _ = pad_packed_sequence(out, batch_first=True, total_length=x.shape[1])
        m = mask.unsqueeze(-1).to(out.dtype)
        return (out * m).sum(1) / m.sum(1).clamp(min=1)  # masked mean over real frames

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        return self.head(self.head_dropout(self.embed(x, mask)))
