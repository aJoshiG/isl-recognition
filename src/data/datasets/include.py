"""INCLUDE-specific helpers: parsing video paths into (category, sign, label key).

INCLUDE paths look like ``Adjectives/1. loud/MVI_5177.MOV``. A few signs keep extra clips
in a subfolder, e.g. ``Adjectives/5. Beautiful/Extra/MVI_9573.MOV``, so the sign is always
the folder directly under the category, never the last folder.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

_NUMBER_PREFIX = re.compile(r"^\s*\d+\.\s*")
_NON_ALNUM = re.compile(r"[^a-z0-9]")


@dataclass(frozen=True)
class IncludeVideo:
    path: str      # relative path inside the dataset, e.g. "Adjectives/1. loud/MVI_5177.MOV"
    category: str  # "Adjectives"
    sign: str      # human-readable sign name, e.g. "loud"
    label_key: str  # key into the official label maps, e.g. "loud", "cellphone"


def label_key(sign_folder: str) -> str:
    """Map a sign folder name to the official label-map key.

    ``"54. Cell phone"`` -> ``"cellphone"``, ``"Second (Number)"`` -> ``"secondnumber"``.
    """
    return _NON_ALNUM.sub("", _NUMBER_PREFIX.sub("", sign_folder).lower())


def parse_include_path(path: str) -> IncludeVideo:
    parts = path.replace("\\", "/").strip("/").split("/")
    if len(parts) < 3:
        raise ValueError(f"unexpected INCLUDE path: {path}")
    category, sign_folder = parts[0], parts[1]
    return IncludeVideo(
        path="/".join(parts),
        category=category,
        sign=_NUMBER_PREFIX.sub("", sign_folder).strip(),
        label_key=label_key(sign_folder),
    )
