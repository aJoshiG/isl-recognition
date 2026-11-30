"""Sliding-window evaluation: window kinds, smoothing, fires and the counts built on them."""

from __future__ import annotations

import numpy as np

from src.stream import KINDS, Event, fires, label_windows, score_stream, smooth, window_starts


def test_window_kinds_follow_coverage() -> None:
    events = [Event(20, 40, 3)]  # a 20-frame sign
    starts = np.array([0, 10, 18, 25, 32, 45])
    kinds, owner = label_windows(starts, 24, events, 0.9, 0.5)
    names = [KINDS[k] for k in kinds]
    # [0,24): 4/20 = 20% -> transition; [10,34): 14/20 = 70% -> ambiguous; [18,42): 100% -> full
    # [25,49): 15/20 -> ambiguous; [32,56): 8/20 = 40% -> transition; [45,69): none -> rest
    assert names == ["transition", "ambiguous", "full", "ambiguous", "transition", "rest"]
    assert list(owner) == [0, 0, 0, 0, 0, -1]


def test_two_signs_in_one_window_are_not_scored() -> None:
    kinds, _ = label_windows(np.array([0]), 64, [Event(5, 20, 1), Event(30, 50, 2)], 0.9, 0.5)
    assert KINDS[kinds[0]] == "ambiguous"


def test_smooth_needs_m_identical_outputs() -> None:
    raw = np.array([-1, 4, 4, 4, 2, 4, 4, 4, 4])
    assert list(smooth(raw, 3)) == [-1, -1, -1, 4, -1, -1, -1, 4, 4]


def test_fires_are_maximal_runs() -> None:
    assert fires(np.array([-1, 1, 1, -1, 2, 2, 2, 1])) == [(1, 3, 1), (4, 7, 2), (7, 8, 1)]


def test_score_counts_false_triggers_and_detections() -> None:
    events = [Event(20, 40, 3), Event(100, 120, -2)]  # one known sign, one unknown sign
    starts = window_starts(150, 24, 2)
    kinds, owner = label_windows(starts, 24, events, 0.9, 0.5)
    out = np.full(len(starts), -1)
    full_known = np.flatnonzero((kinds == KINDS.index("full")) & (owner == 0))
    out[full_known] = 3                       # correct answer while the sign is fully in view
    trans = np.flatnonzero(kinds == KINDS.index("transition"))
    out[trans[0]] = 7                         # one false trigger on a transition
    c = score_stream(out, kinds, owner, events)
    assert c["known_events"] == 1 and c["known_events_detected"] == 1
    assert c["transition_triggers"] == 1 and c["false_fires"] == 1 and c["false_fires_between_signs"] == 1
    assert c["known_full_correct"] == c["known_full_windows"] == len(full_known)
    assert c["unknown_events"] == 1 and c["unknown_events_fired"] == 0
