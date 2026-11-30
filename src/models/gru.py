"""Baseline: bidirectional GRU over the frame sequence, masked mean pooling, linear head.

Why a GRU baseline: it is the classic sequence model. A recurrent network reads frames in
order and carries a hidden state, so it captures motion over time with few parameters.
The Transformer (src/models/transformer.py) is compared against it; see the README results.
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
        # A stack of single-layer GRUs with our own dropout in between. This computes exactly what
        # nn.GRU(num_layers=n, dropout=p) does, but avoids cuDNN's built-in RNN dropout: with
        # torch 2.14.1+cu126 on Windows, that crashes the process at exit (0xC0000409).
        self.grus = nn.ModuleList(
            nn.GRU(hidden_size if i == 0 else hidden_size * directions, hidden_size, batch_first=True,
                   bidirectional=bidirectional)
            for i in range(num_layers)
        )
        self.layer_dropout = nn.Dropout(dropout)
        self.head_dropout = nn.Dropout(dropout)

    def _load_from_state_dict(self, state_dict, prefix, *args, **kwargs):  # type: ignore[override]
        # Checkpoints saved before the change used one multi-layer nn.GRU ("gru.weight_ih_l1"):
        # rename to the stacked layout ("grus.1.weight_ih_l0") so they still load.
        old = prefix + "gru."
        for key in [k for k in state_dict if k.startswith(old)]:
            name = key[len(old):]                     # e.g. "weight_ih_l1_reverse"
            base, layer = name.split("_l")[0], name.split("_l")[1]
            idx, _, suffix = layer.partition("_")     # "1", "reverse"
            new = f"{prefix}grus.{idx}.{base}_l0" + (f"_{suffix}" if suffix else "")
            state_dict[new] = state_dict.pop(key)
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)

    def embed(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        h = self.frame_proj(x)
        lengths = mask.sum(1).clamp(min=1).cpu()
        # Packing makes the GRU stop at each clip's real length, so padding never enters the
        # hidden state, in either direction.
        packed = pack_padded_sequence(h, lengths, batch_first=True, enforce_sorted=False)
        for i, gru in enumerate(self.grus):
            if i > 0:  # dropout between layers, applied to the packed (real-frame) values only
                packed = packed._replace(data=self.layer_dropout(packed.data))
            packed, _ = gru(packed)
        out = packed
        out, _ = pad_packed_sequence(out, batch_first=True, total_length=x.shape[1])
        m = mask.unsqueeze(-1).to(out.dtype)
        return (out * m).sum(1) / m.sum(1).clamp(min=1)  # masked mean over real frames

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        return self.head(self.head_dropout(self.embed(x, mask)))
