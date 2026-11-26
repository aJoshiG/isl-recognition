"""Common interface for every sign classifier in this project.

Every model is split into two parts:

* ``embed(x, mask)`` is an encoder that turns a landmark sequence into ONE fixed-size,
  L2-normalisable vector (the pooled embedding).
* ``head`` is a linear classifier on top of that vector.

Keeping the embedding as a public method is what makes the distinguishing features possible:

* **Few-shot custom signs:** average the embeddings of 3-5 recordings of a new sign into a
  "prototype" and classify by cosine similarity to the prototypes. No retraining is needed.
* **Open-set rejection:** an input whose embedding is far from every prototype or class can
  be rejected as "unknown".
* **Transfer learning:** swapping ``head`` for a new one is all it takes to move from 250 ASL
  classes to the INCLUDE classes.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

import torch
import torch.nn.functional as F
from torch import nn


class SignModel(nn.Module, ABC):
    """Base class: subclasses implement ``embed``; the head and helpers are shared."""

    def __init__(self, embedding_dim: int, num_classes: int) -> None:
        super().__init__()
        self.embedding_dim = embedding_dim
        self.head = nn.Linear(embedding_dim, num_classes)

    @abstractmethod
    def embed(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """Encode a batch of sequences.

        Args:
            x: landmark features, shape ``[B, T, F]``.
            mask: ``[B, T]`` bool, True where the frame is real (not padding).

        Returns:
            Pooled embedding, shape ``[B, embedding_dim]``.
        """

    def forward(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """Return class logits, shape ``[B, num_classes]``."""
        return self.head(self.embed(x, mask))

    def normalized_embedding(self, x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """Unit-length embedding, so that a dot product equals cosine similarity."""
        return F.normalize(self.embed(x, mask), dim=-1)

    def reset_head(self, num_classes: int) -> None:
        """Replace the classifier, e.g. ASL (250) -> INCLUDE classes, for fine-tuning."""
        device = self.head.weight.device
        self.head = nn.Linear(self.embedding_dim, num_classes).to(device)
