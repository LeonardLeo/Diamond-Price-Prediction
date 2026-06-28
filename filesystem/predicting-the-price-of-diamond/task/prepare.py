"""Prepare a fresh labelled holdout for the diamond price regression task.

The source competition test file has no labels, so this preparer builds an
80/20 target-stratified split from the labelled rows. Public row ids are
reassigned to deterministic opaque integers, and exact source measurements and
quality grades are replaced with train-fitted derived bands so held-out rows are
not exact labelled source-record lookups.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from mlebench.utils import read_csv

ID_COL = "id"
TARGET = "price"
RAW_FEATURE_COLS = ["carat", "cut", "color", "clarity", "depth", "table", "x", "y", "z"]
FEATURE_COLS = [
    "carat_bin",
    "quality_bin",
    "measurement_flag",
]
OUTPUT_COLUMNS = [ID_COL] + FEATURE_COLS
TRAIN_COLUMNS = OUTPUT_COLUMNS + [TARGET]
RANDOM_STATE = 24601
SOURCE_K_ANONYMITY = 20

CUT_SCORE = {"Fair": 0, "Good": 1, "Very Good": 2, "D": 2, "Premium": 3, "Ideal": 4}
COLOR_SCORE = {"J": 0, "I": 1, "H": 2, "G": 3, "F": 4, "E": 5, "D": 6}
CLARITY_SCORE = {
    "I1": 0,
    "SI2": 1,
    "SI1": 2,
    "VS2": 3,
    "VS1": 4,
    "VVS2": 5,
    "VVS1": 6,
    "IF": 7,
}
BIN_COUNTS = {
    "carat_bin": 20,
    "quality_bin": 2,
}


def _regression_strata(values: pd.Series, bins: int = 20) -> pd.Series:
    """Return quantile bins with tie-broken ranks for stable regression stratification."""
    ranks = values.rank(method="first")
    return pd.qcut(ranks, q=bins, labels=False, duplicates="drop")


def _with_opaque_ids(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy().reset_index(drop=True)
    rng = np.random.default_rng(RANDOM_STATE)
    df[ID_COL] = rng.permutation(
        np.arange(1_000_000, 1_000_000 + len(df), dtype=np.int64)
    )
    return df


def _quality_score(df: pd.DataFrame) -> pd.Series:
    cut = df["cut"].map(CUT_SCORE)
    color = df["color"].map(COLOR_SCORE)
    clarity = df["clarity"].map(CLARITY_SCORE)
    assert not cut.isna().any(), "Unexpected cut category"
    assert not color.isna().any(), "Unexpected color category"
    assert not clarity.isna().any(), "Unexpected clarity category"
    return cut * 0.7 + color + clarity * 1.3


def _band_edges(values: pd.Series, bins: int) -> np.ndarray:
    edges = np.quantile(values.astype(float).to_numpy(), np.linspace(0, 1, bins + 1))
    edges = np.unique(edges)
    assert len(edges) > 1, "Cannot create a non-constant feature band"
    return edges


def _fit_feature_edges(train: pd.DataFrame) -> dict[str, np.ndarray]:
    sources = {
        "carat_bin": train["carat"],
        "quality_bin": _quality_score(train),
    }
    return {name: _band_edges(values, BIN_COUNTS[name]) for name, values in sources.items()}


def _apply_edges(values: pd.Series, edges: np.ndarray) -> np.ndarray:
    return np.searchsorted(edges[1:-1], values.astype(float).to_numpy(), side="right")


def _derive_features(df: pd.DataFrame, edges: dict[str, np.ndarray]) -> pd.DataFrame:
    features = pd.DataFrame(index=df.index)
    features["carat_bin"] = _apply_edges(df["carat"], edges["carat_bin"]).astype(np.int16)
    features["quality_bin"] = _apply_edges(
        _quality_score(df), edges["quality_bin"]
    ).astype(np.int16)
    features["measurement_flag"] = (
        (df[["carat", "x", "y", "z"]] == 0).any(axis=1).astype(np.int8)
    )
    return features[FEATURE_COLS]


def _with_public_features(df: pd.DataFrame, edges: dict[str, np.ndarray]) -> pd.DataFrame:
    public = pd.concat(
        [
            df[[ID_COL]].reset_index(drop=True),
            _derive_features(df, edges).reset_index(drop=True),
            df[[TARGET]].reset_index(drop=True),
        ],
        axis=1,
    )
    return public[TRAIN_COLUMNS]


def _assert_source_lookup_resistance(
    raw_df: pd.DataFrame, public_test: pd.DataFrame, edges: dict[str, np.ndarray]
) -> None:
    source_features = _derive_features(raw_df, edges)
    source_groups = source_features.groupby(FEATURE_COLS).size().rename("source_count")
    target_diversity = raw_df.join(source_features)[FEATURE_COLS + [TARGET]].groupby(
        FEATURE_COLS
    )[TARGET].agg(["nunique", "std"])

    test_features = public_test[FEATURE_COLS]
    counts = test_features.join(source_groups, on=FEATURE_COLS)["source_count"]
    diversity = test_features.join(target_diversity, on=FEATURE_COLS)

    assert counts.notna().all(), "A public test feature vector has no source support"
    assert counts.min() >= SOURCE_K_ANONYMITY, "A public test feature vector is source-unique"
    assert diversity["nunique"].min() >= SOURCE_K_ANONYMITY, "A feature group has too little target diversity"
    assert diversity["std"].fillna(0).min() > 0.0, "A feature group has deterministic target values"


def prepare(raw: Path, public: Path, private: Path) -> None:
    public.mkdir(parents=True, exist_ok=True)
    private.mkdir(parents=True, exist_ok=True)

    df = read_csv(raw / "train.csv").sort_values(ID_COL).reset_index(drop=True)
    expected_source_columns = [ID_COL] + RAW_FEATURE_COLS + [TARGET]
    assert list(df.columns) == expected_source_columns, "Unexpected source train schema"
    assert df[ID_COL].is_unique, "Source ids are not unique"
    assert df[TARGET].notna().all(), "Source target contains missing values"
    assert not df[RAW_FEATURE_COLS].isna().any().any(), "Source features contain missing values"
    assert not df.duplicated(RAW_FEATURE_COLS).any(), "Duplicate source rows would leak labels"

    df = _with_opaque_ids(df)
    all_ids = set(df[ID_COL])
    strata = _regression_strata(df[TARGET])
    train_idx, test_idx = train_test_split(
        np.arange(len(df)),
        test_size=0.20,
        random_state=RANDOM_STATE,
        shuffle=True,
        stratify=strata,
    )

    raw_train = df.iloc[train_idx].reset_index(drop=True)
    raw_test = df.iloc[test_idx].reset_index(drop=True)
    edges = _fit_feature_edges(raw_train)

    train = _with_public_features(raw_train, edges).sort_values(ID_COL).reset_index(drop=True)
    test = _with_public_features(raw_test, edges).sort_values(ID_COL).reset_index(drop=True)

    train_ids = set(train[ID_COL])
    test_ids = set(test[ID_COL])
    assert len(train) == 16_000 and len(test) == 4_000, "Unexpected split size"
    assert train[ID_COL].is_unique and test[ID_COL].is_unique, "Duplicate public ids"
    assert train_ids.isdisjoint(test_ids), "Train/test id overlap"
    assert train_ids | test_ids == all_ids, "A labelled row was lost during splitting"
    assert TARGET not in OUTPUT_COLUMNS, "Target is present in public test schema"
    _assert_source_lookup_resistance(df, test[OUTPUT_COLUMNS], edges)

    train.to_csv(public / "train.csv", index=False)
    test[OUTPUT_COLUMNS].to_csv(public / "test.csv", index=False)

    answers = test[[ID_COL, TARGET]].copy()
    sample_submission = pd.DataFrame(
        {
            ID_COL: answers[ID_COL].to_numpy(dtype=np.int64),
            TARGET: float(round(train[TARGET].median())),
        }
    )

    sample_submission.to_csv(public / "sample_submission.csv", index=False)
    answers.to_csv(private / "test.csv", index=False)

    public_test = pd.read_csv(public / "test.csv")
    assert list(public_test.columns) == OUTPUT_COLUMNS, "Public test schema leaked target"
    assert list(sample_submission.columns) == list(answers.columns), "Submission schema mismatch"
    assert len(sample_submission) == len(answers), "Sample and answers length mismatch"
    assert sample_submission[ID_COL].equals(answers[ID_COL]), "Submission ids are misaligned"
