"""Few-shot episodes: no enrolment clip is ever a query, and the settings mean what they say."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.few_shot import classify, make_episodes


def _clips() -> pd.DataFrame:
    rows = []
    for sign, per_signer in {"a": {"A": 4, "B": 3, "C": 3}, "b": {"A": 2, "B": 3}, "c": {"A": 1, "C": 6}}.items():
        for signer, n in per_signer.items():
            rows += [{"sign": sign, "signer": signer}] * n
    return pd.DataFrame(rows)


def test_matched_episodes_enrol_and_query_disjoint() -> None:
    clips = _clips()
    eps = make_episodes(clips, "A", 1, "matched", 5, np.random.default_rng(0))
    assert eps and all(e.classes == ["a", "b"] for e in eps)  # "c": A has only 1 clip, no query left
    for e in eps:
        q = {i for i, _ in e.queries}
        same = {i for v in e.enrol["same"].values() for i in v}
        cross = {i for v in e.enrol["cross"].values() for i in v}
        assert not q & same and not q & cross
        assert all(clips.signer[i] == "A" for i in q | same)
        assert all(clips.signer[i] != "A" for i in cross)
        assert all(clips.sign[i] == s for s, v in e.enrol["same"].items() for i in v)


def test_three_shot_matched_needs_four_own_clips() -> None:
    eps = make_episodes(_clips(), "A", 3, "matched", 3, np.random.default_rng(0))
    assert eps == []  # only sign "a" has 4 clips from A: fewer than 2 classes, no episode


def test_cross_setting_uses_all_own_clips_as_queries() -> None:
    clips = _clips()
    eps = make_episodes(clips, "A", 3, "cross", 2, np.random.default_rng(1))
    assert eps and eps[0].classes == ["a", "b", "c"]
    assert sorted(i for i, _ in eps[0].queries) == list(clips.index[clips.signer == "A"])
    assert all(len(v) == 3 for v in eps[0].enrol["cross"].values())


def test_classify_nearest_prototype() -> None:
    clips = _clips()
    emb = np.zeros((len(clips), 3))
    for i, s in enumerate(clips.sign):
        emb[i, "abc".index(s)] = 1.0  # a perfect embedding: one axis per sign
    eps = make_episodes(clips, "A", 1, "cross", 1, np.random.default_rng(2))
    assert classify(emb, eps[0], "cross").all()
