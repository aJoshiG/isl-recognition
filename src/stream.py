"""Sliding-window ("stream") evaluation: what the live demo would do, measured on recorded clips.

A live demo does not see neat, trimmed clips. It slides a fixed window over a continuous
webcam stream and must stay silent between signs. To measure that offline, each test signer's
clips are joined into one continuous recording (every INCLUDE clip starts and ends at rest),
and a demo-sized window slides over it.

Each window gets a ground-truth kind from how much of a sign's ACTIVE segment it covers:

* ``full``: covers >= ``full_coverage`` (90%) of one sign: the system should name that sign.
* ``transition``: overlaps a sign but covers < ``transition_max_coverage`` (50%) of every sign:
  rest plus the start or end of a sign, or a fragment. Answering a sign here is a false trigger.
* ``rest``: overlaps no sign. Answering a sign is a false trigger.
* ``ambiguous``: in between (50-90%), or two signs at once. Not scored either way.

System output per window: a class index, or -1 for "nothing" (no-sign answer, rejected, or
no raised wrist at all). A **fire** is a maximal run of consecutive windows with the same
output; it is correct when one of its windows is a ``full`` window of that same sign.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

KINDS = ("full", "transition", "rest", "ambiguous")


@dataclass(frozen=True)
class Event:
    start: int   # first active frame, in stream coordinates
    end: int     # one past the last active frame
    label: int   # model class index, or a negative number for a sign the model does not know


def window_starts(num_frames: int, window: int, stride: int) -> np.ndarray:
    return np.arange(0, max(1, num_frames - window + 1), stride)


def label_windows(starts: np.ndarray, window: int, events: list[Event], full_cov: float,
                  transition_max: float) -> tuple[np.ndarray, np.ndarray]:
    """Per window: kind (index into KINDS) and the event it belongs to (-1 for rest).

    For ``full`` windows the event is the covered sign; for ``transition`` windows it is the sign
    with the largest overlap.
    """
    kinds = np.full(len(starts), KINDS.index("rest"))
    owner = np.full(len(starts), -1)
    if not events:
        return kinds, owner
    a = np.array([e.start for e in events])
    b = np.array([e.end for e in events])
    length = np.maximum(1, b - a)
    for i, s in enumerate(starts):
        overlap = np.clip(np.minimum(b, s + window) - np.maximum(a, s), 0, None)
        if not overlap.any():
            continue
        cov = overlap / length
        best = int(cov.argmax())
        owner[i] = best
        if (cov >= full_cov).sum() == 1:
            kinds[i] = KINDS.index("full")
        elif cov.max() < transition_max:
            kinds[i] = KINDS.index("transition")
        else:
            kinds[i] = KINDS.index("ambiguous")
    return kinds, owner


def smooth(outputs: np.ndarray, m: int) -> np.ndarray:
    """Output a sign only once the same sign was the raw output in the last ``m`` windows."""
    out = np.full_like(outputs, -1)
    for i in range(m - 1, len(outputs)):
        w = outputs[i - m + 1 : i + 1]
        if w[0] >= 0 and (w == w[0]).all():
            out[i] = w[0]
    return out


def fires(outputs: np.ndarray) -> list[tuple[int, int, int]]:
    """Maximal runs (first window, last window + 1, class) of the same non-negative output."""
    runs, i = [], 0
    while i < len(outputs):
        if outputs[i] < 0:
            i += 1
            continue
        j = i
        while j < len(outputs) and outputs[j] == outputs[i]:
            j += 1
        runs.append((i, j, int(outputs[i])))
        i = j
    return runs


def score_stream(outputs: np.ndarray, kinds: np.ndarray, owner: np.ndarray, events: list[Event]) -> dict:
    """Window- and event-level counts for one stream (summed over streams by the caller)."""
    full, trans, rest = (kinds == KINDS.index(k) for k in ("full", "transition", "rest"))
    ev_label = np.array([e.label for e in events] or [0])
    win_label = np.where(owner >= 0, ev_label[np.maximum(owner, 0)], -99)
    known_full = full & (win_label >= 0)
    unknown_full = full & (win_label < 0)
    said = outputs >= 0
    c = {
        "rest_windows": int(rest.sum()), "rest_triggers": int((rest & said).sum()),
        "transition_windows": int(trans.sum()), "transition_triggers": int((trans & said).sum()),
        "transition_triggers_same_sign": int((trans & said & (outputs == win_label)).sum()),
        "known_full_windows": int(known_full.sum()), "known_full_correct": int((known_full & (outputs == win_label)).sum()),
        "known_full_wrong": int((known_full & said & (outputs != win_label)).sum()),
        "unknown_full_windows": int(unknown_full.sum()), "unknown_full_triggers": int((unknown_full & said).sum()),
    }
    # Events: a known sign is detected when a fire names it during one of its full windows.
    runs = fires(outputs)
    correct_events: set[int] = set()
    false_fires = false_fires_between = 0
    for a, b, cls in runs:
        hit = [int(owner[i]) for i in range(a, b) if full[i] and win_label[i] == cls]
        if hit:
            correct_events.update(hit)
        else:
            false_fires += 1
            # "between signs": every window of the run is a transition or rest window. Otherwise the
            # false fire happens while a sign is (mostly) in view: a wrong-sign answer.
            false_fires_between += int(all(trans[i] or rest[i] for i in range(a, b)))
    known = [i for i, e in enumerate(events) if e.label >= 0 and (full & (owner == i)).any()]
    unknown = [i for i, e in enumerate(events) if e.label < 0 and (full & (owner == i)).any()]
    unknown_fired = sum(1 for i in unknown if (said & full & (owner == i)).any())
    c.update({"known_events": len(known), "known_events_detected": len(set(known) & correct_events),
              "unknown_events": len(unknown), "unknown_events_fired": unknown_fired,
              "fires": len(runs), "false_fires": false_fires, "false_fires_between_signs": false_fires_between})
    return c
