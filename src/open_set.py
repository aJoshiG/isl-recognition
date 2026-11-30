"""Open-set helpers: embeddings, class centroids, rejection scores and threshold choice.

A closed-set classifier always answers with one of its known signs, even for a sign it has
never seen or for someone just standing there. Open-set recognition adds two ways to say "none
of these":

* **"No sign" class:** an extra output trained on the rest frames that idle trimming removes.
* **Rejection:** refuse to answer when a score is below a threshold. Two scores are compared:
  - ``max_softmax``: the model's confidence in its top answer (probability of the argmax class).
  - ``centroid_cosine``: cosine similarity between the input's pooled embedding and the
    nearest known-sign centroid (the mean training embedding of each sign). Inputs far from
    every known sign score low even when the softmax happens to be confident.

The threshold is set on VALIDATION known-sign clips only, to keep a target share of them (e.g.
95%). That needs no unknown signs, so nothing about the test-time unknowns leaks into it.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader

from src.data.dataset import ClipRecord, LandmarkDataset
from src.data.preprocessing import Preprocessor
from src.models.base import SignModel

SCORES = ("max_softmax", "centroid_cosine")


@dataclass
class Outputs:
    """Model outputs for a list of clips."""

    logits: np.ndarray      # [N, C]
    embedding: np.ndarray   # [N, D], unit length
    labels: np.ndarray      # [N]

    @property
    def probs(self) -> np.ndarray:
        z = self.logits - self.logits.max(1, keepdims=True)
        e = np.exp(z)
        return e / e.sum(1, keepdims=True)


@torch.no_grad()
def run_model(model: SignModel, pre: Preprocessor, records: list[ClipRecord], device: torch.device,
              batch_size: int = 256) -> Outputs:
    """Logits and unit-length pooled embeddings, no augmentation."""
    model.eval()
    logits, embs, ys = [], [], []
    for x, mask, y in DataLoader(LandmarkDataset(records, pre), batch_size=batch_size):
        x, mask = x.to(device), mask.to(device)
        e = model.embed(x, mask)
        logits.append(model.head(e).float().cpu())
        embs.append(F.normalize(e, dim=-1).float().cpu())
        ys.append(y)
    return Outputs(torch.cat(logits).numpy(), torch.cat(embs).numpy(), torch.cat(ys).numpy())


def class_centroids(out: Outputs, num_classes: int) -> np.ndarray:
    """[C, D] unit-length mean embedding per class; NaN rows for classes without samples."""
    cent = np.full((num_classes, out.embedding.shape[1]), np.nan, dtype=np.float32)
    for c in range(num_classes):
        e = out.embedding[out.labels == c]
        if len(e):
            m = e.mean(0)
            cent[c] = m / np.linalg.norm(m)
    return cent


def scores(out: Outputs, centroids: np.ndarray, sign_classes: np.ndarray) -> dict[str, np.ndarray]:
    """Rejection scores (higher = more like a known sign)."""
    sims = out.embedding @ np.nan_to_num(centroids[sign_classes]).T
    return {"max_softmax": out.probs.max(1), "centroid_cosine": sims.max(1)}


def threshold_for_accept(known_scores: np.ndarray, target_accept: float) -> float:
    """Threshold that keeps ``target_accept`` of the given known-sign scores (score >= t accepted)."""
    return float(np.quantile(known_scores, 1.0 - target_accept, method="lower"))


def auroc(pos: np.ndarray, neg: np.ndarray) -> float:
    """Area under the ROC curve for "known" (pos) vs "unknown" (neg) by score.

    0.5 = the score cannot tell them apart, 1.0 = every known scores above every unknown.
    It summarises the whole trade-off curve, independent of any one threshold.
    """
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    y = np.r_[np.ones(len(pos)), np.zeros(len(neg))]
    return float(roc_auc_score(y, np.r_[pos, neg]))


@dataclass
class Calibration:
    """Everything the decision rule needs, fitted on training (centroids) and validation (thresholds)."""

    no_sign: int                # index of the "no sign" class
    sign_classes: np.ndarray    # every other class index
    centroids: np.ndarray       # [C, D]
    thresholds: dict[str, float]


def calibrate(model: SignModel, pre: Preprocessor, ckpt: dict, device: torch.device, cfg: dict) -> Calibration:
    """Centroids from the run's training clips; thresholds from its VALIDATION known-sign clips.

    Imported here (not at module top) to keep this module free of INCLUDE specifics otherwise.
    """
    from src.data.datasets.include import load_include

    labels, fold = ckpt["labels"], ckpt["fold"]
    ns = labels.index(cfg["open_set"]["no_sign"]["label"])
    sign_classes = np.array([i for i in range(len(labels)) if i != ns])
    cent = class_centroids(run_model(model, pre, load_include("include", "train", labels, fold), device), len(labels))
    val = run_model(model, pre, load_include("include", "val", labels, fold), device)
    target = cfg["open_set"]["rejection"]["target_known_accept"]
    thr = {s: threshold_for_accept(v, target) for s, v in scores(val, cent, sign_classes).items()}
    return Calibration(ns, sign_classes, cent, thr)


def decide(out: Outputs, cal: Calibration, score: str | None) -> np.ndarray:
    """The demo's decision rule per input: class index, or -1 for "nothing".

    Argmax "no sign" -> nothing. Otherwise the sign, unless ``score`` is given and the input's
    score is below that score's validation threshold (-> nothing, i.e. rejected).
    """
    pred = out.logits.argmax(1)
    keep = pred != cal.no_sign
    if score is not None:
        keep &= scores(out, cal.centroids, cal.sign_classes)[score] >= cal.thresholds[score]
    return np.where(keep, pred, -1)
