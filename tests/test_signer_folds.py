"""The signer-independent folds must never put one signer (or lookalike group) on two sides."""

import pandas as pd
import pytest

from src.data.datasets.include import signer_fold_split
from src.utils import REPO_ROOT, load_config

FOLDS = REPO_ROOT / "experiments" / "signer_folds_include50.csv"
CFG = load_config("data")["splits"]["signer_independent"]["include50"]


@pytest.fixture(scope="module")
def folds() -> pd.DataFrame:
    return pd.read_csv(FOLDS)


def test_each_signer_and_group_in_one_fold(folds):
    assert (folds.groupby("signer").fold.nunique() == 1).all()
    assert (folds.groupby("group").fold.nunique() == 1).all()
    assert folds.fold.nunique() == CFG["num_folds"]
    assert folds.video_path.is_unique


@pytest.mark.parametrize("k", range(CFG["num_folds"]))
def test_fold_splits_are_signer_disjoint(k):
    s = signer_fold_split("include50", k)
    sides = {name: set(g.signer) for name, g in s.groupby("split")}
    assert sides["train"].isdisjoint(sides["test"])
    assert sides["train"].isdisjoint(sides["val"])
    assert sides["val"].isdisjoint(sides["test"])


@pytest.mark.parametrize("k", range(CFG["num_folds"]))
def test_every_sign_has_enough_training_signers(folds, k):
    s = signer_fold_split("include50", k).merge(folds[["video_path", "label_key"]], on="video_path")
    train = s[s.split == "train"].groupby("label_key").signer.nunique()
    assert len(train) == 50
    assert train.min() >= CFG["min_train_signers_per_sign"]


FULL = REPO_ROOT / "experiments" / "signer_folds_include.csv"
CFG_FULL = load_config("data")["splits"]["signer_independent"]["include"]


@pytest.mark.skipif(not FULL.exists(), reason="full-INCLUDE folds not generated")
@pytest.mark.parametrize("k", range(CFG_FULL["num_folds"]))
def test_full_include_folds(k):
    folds = pd.read_csv(FULL)
    assert (folds.groupby("signer").fold.nunique() == 1).all()
    assert (folds.groupby("group").fold.nunique() == 1).all()
    s = signer_fold_split("include", k).merge(folds[["video_path", "label_key"]], on="video_path")
    sides = {name: set(g.signer) for name, g in s.groupby("split")}
    assert sides["train"].isdisjoint(sides["test"]) and sides["train"].isdisjoint(sides["val"])
    kept = s[~s.label_key.isin(CFG_FULL["exclude_signs"])]
    train = kept[kept.split == "train"].groupby("label_key").signer.nunique()
    assert len(train) == kept.label_key.nunique()   # every evaluated sign has training data
    assert train.min() >= CFG_FULL["min_train_signers_per_sign"]
