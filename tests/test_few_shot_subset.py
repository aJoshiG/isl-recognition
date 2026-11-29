"""The k-shot training subsets of the transfer experiment: capped, nested, seed-determined."""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import pytest

from src.data.dataset import ClipRecord, few_shot_subset


def _records() -> list[ClipRecord]:
    # class 0: 10 clips, class 1: 2 clips, class 2: 6 clips
    sizes = {0: 10, 1: 2, 2: 6}
    return [ClipRecord(path=Path(f"{c}_{i}.npy"), label=c, width=1920, height=1080, fps=25.0,
                       video_path=f"sign{c}/clip{i:02d}.MOV")
            for c, n in sizes.items() for i in range(n)]


def test_caps_clips_per_class_and_keeps_small_classes_whole() -> None:
    counts = Counter(r.label for r in few_shot_subset(_records(), 3, seed=1))
    assert counts == {0: 3, 1: 2, 2: 3}


def test_larger_k_only_adds_clips() -> None:
    recs = _records()
    sets = [{r.video_path for r in few_shot_subset(recs, k, seed=7)} for k in (1, 3, 5)]
    assert sets[0] <= sets[1] <= sets[2]


def test_depends_on_seed_not_on_input_order() -> None:
    recs = _records()
    a = {r.video_path for r in few_shot_subset(recs, 2, seed=3)}
    b = {r.video_path for r in few_shot_subset(list(reversed(recs)), 2, seed=3)}
    assert a == b
    others = [{r.video_path for r in few_shot_subset(recs, 2, seed=s)} for s in range(4, 12)]
    assert any(o != a for o in others)


def test_rejects_zero_shots() -> None:
    with pytest.raises(ValueError):
        few_shot_subset(_records(), 0, seed=0)
