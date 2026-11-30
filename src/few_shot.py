"""Few-shot sign enrolment with prototypes: episode construction and nearest-prototype scoring.

The app lets a user teach a NEW sign from k recordings, with no retraining: the k pooled
embeddings are averaged into a **prototype**, and a new input gets the label of the most
similar prototype (cosine similarity). How well that works depends only on how well the
frozen encoder's embedding space separates signs it never saw during training.

Episodes (one query signer at a time, all of that signer's novel signs as classes):

* ``matched`` (k = 1, 3): classes = novel signs the query signer recorded at least k+1 times
  (and other signers at least k times). The SAME query clips are classified twice:
  - **same-signer:** prototypes from k of the query signer's other clips (as in the app);
  - **cross-signer:** prototypes from k clips of other signers.
  The gap between the two shows how much a prototype captures the person rather than the sign.
* ``cross`` (k = 1, 3, 5): classes = novel signs the query signer recorded at all and other
  signers recorded at least k times; prototypes from other signers, queries = all of the
  query signer's clips. (Same-signer 5-shot is impossible on INCLUDE: a signer has 3-4 clips of
  a sign, so there would be no query left.)
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class Episode:
    signer: str
    k: int
    setting: str                       # "matched" | "cross"
    classes: list[str]
    queries: list[tuple[int, str]]     # (clip index, true sign)
    enrol: dict[str, dict[str, list[int]]]  # enrol type ("same"/"cross") -> sign -> clip indices


def make_episodes(clips: pd.DataFrame, signer: str, k: int, setting: str, n_episodes: int,
                  rng: np.random.Generator) -> list[Episode]:
    """Episodes for one query signer. ``clips``: one row per clip, columns ``sign``, ``signer``;
    the row position is the clip index used everywhere else."""
    clips = clips.reset_index(drop=True)
    mine = clips.signer == signer
    own = {s: list(g.index) for s, g in clips[mine].groupby("sign")}
    other = {s: list(g.index) for s, g in clips[~mine].groupby("sign")}
    need_own = k + 1 if setting == "matched" else 1
    classes = sorted(s for s, idx in own.items() if len(idx) >= need_own and len(other.get(s, [])) >= k)
    if len(classes) < 2:
        return []
    episodes = []
    for _ in range(n_episodes):
        enrol: dict[str, dict[str, list[int]]] = {"cross": {}}
        queries: list[tuple[int, str]] = []
        if setting == "matched":
            enrol["same"] = {}
        for s in classes:
            enrol["cross"][s] = [int(i) for i in rng.choice(other[s], size=k, replace=False)]
            if setting == "matched":
                perm = [int(i) for i in rng.permutation(own[s])]
                enrol["same"][s], q = perm[:k], perm[k:]
            else:
                q = own[s]
            queries += [(int(i), s) for i in q]
        episodes.append(Episode(signer, k, setting, classes, queries, enrol))
    return episodes


def classify(emb: np.ndarray, episode: Episode, enrol_type: str) -> np.ndarray:
    """Correct (bool) per query: nearest prototype by cosine similarity. ``emb`` is unit length."""
    protos = np.stack([emb[episode.enrol[enrol_type][s]].mean(0) for s in episode.classes])
    protos /= np.linalg.norm(protos, axis=1, keepdims=True)
    q_idx = np.array([i for i, _ in episode.queries])
    pred = (emb[q_idx] @ protos.T).argmax(1)
    truth = np.array([episode.classes.index(s) for _, s in episode.queries])
    return pred == truth
