"""Landmark extraction layout and INCLUDE path parsing."""

from types import SimpleNamespace

import numpy as np
import pytest

from src.data.datasets.include import label_key, parse_include_path
from src.data.landmarks import NUM_LANDMARKS, PARTS, results_to_array
from src.utils import load_config


def _fake_part(n: int, value: float) -> SimpleNamespace:
    return SimpleNamespace(landmark=[SimpleNamespace(x=value, y=value, z=value) for _ in range(n)])


def test_parts_match_config_layout() -> None:
    layout = load_config("data")["layout"]["parts"]
    start = 0
    for name, n, _ in PARTS:
        assert layout[name] == [start, start + n]
        start += n
    assert start == NUM_LANDMARKS == 543


def test_results_to_array_order_and_nan_for_missing_parts() -> None:
    # Face=1, left hand missing, pose=3, right hand=4.
    results = SimpleNamespace(
        face_landmarks=_fake_part(468, 1.0),
        left_hand_landmarks=None,
        pose_landmarks=_fake_part(33, 3.0),
        right_hand_landmarks=_fake_part(21, 4.0),
    )
    arr = results_to_array(results)
    assert arr.shape == (543, 3) and arr.dtype == np.float32
    assert (arr[0:468] == 1.0).all()
    assert np.isnan(arr[468:489]).all()
    assert (arr[489:522] == 3.0).all()
    assert (arr[522:543] == 4.0).all()


def test_results_to_array_rejects_refined_face() -> None:
    # refine_face_landmarks=True gives 478 face points, which would break the Kaggle layout.
    results = SimpleNamespace(
        face_landmarks=_fake_part(478, 1.0), left_hand_landmarks=None,
        pose_landmarks=None, right_hand_landmarks=None,
    )
    with pytest.raises(ValueError):
        results_to_array(results)


@pytest.mark.parametrize(
    ("folder", "key"),
    [("1. loud", "loud"), ("54. Cell phone", "cellphone"), ("Second (Number)", "secondnumber"),
     ("84. small little", "smalllittle")],
)
def test_label_key(folder: str, key: str) -> None:
    assert label_key(folder) == key


def test_parse_path_uses_folder_under_category_not_extra_subfolder() -> None:
    v = parse_include_path("Adjectives/5. Beautiful/Extra/MVI_9573.MOV")
    assert (v.category, v.sign, v.label_key) == ("Adjectives", "Beautiful", "beautiful")
