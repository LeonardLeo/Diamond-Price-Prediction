"""Grade diamond price submissions with the coefficient of determination.

The grader enforces the two-column submission contract, aligns rows by the
opaque `id` key, validates finite numeric predictions, and returns the
sklearn-equivalent R2 score. Higher values are better.
"""

import numpy as np
import pandas as pd

from mlebench.grade_helpers import InvalidSubmissionError

ID_COL = "id"
TARGET = "price"
EXPECTED_COLUMNS = [ID_COL, TARGET]


def _require_submission_columns(df: pd.DataFrame) -> None:
    if list(df.columns) != EXPECTED_COLUMNS:
        raise InvalidSubmissionError(
            f"Submission must have exactly these columns in order: {EXPECTED_COLUMNS}"
        )


def _parse_ids(series: pd.Series, name: str) -> pd.Series:
    try:
        ids = pd.to_numeric(series, errors="raise")
    except (TypeError, ValueError) as exc:
        raise InvalidSubmissionError(f"{name} contains non-numeric ids: {exc}") from exc
    if ids.isna().any():
        raise InvalidSubmissionError(f"{name} contains missing ids")
    values = ids.to_numpy(dtype=float)
    if not np.isfinite(values).all():
        raise InvalidSubmissionError(f"{name} contains non-finite ids")
    if not np.equal(values, np.floor(values)).all():
        raise InvalidSubmissionError(f"{name} ids must be integers")
    return ids.astype(np.int64)


def _parse_answer_ids(series: pd.Series) -> pd.Series:
    try:
        ids = pd.to_numeric(series, errors="raise")
    except (TypeError, ValueError) as exc:
        raise AssertionError(f"Answers contain non-numeric ids: {exc}") from exc
    values = ids.to_numpy(dtype=float)
    assert not ids.isna().any(), "Answers contain missing ids"
    assert np.isfinite(values).all(), "Answers contain non-finite ids"
    assert np.equal(values, np.floor(values)).all(), "Answers ids must be integers"
    return ids.astype(np.int64)


def _parse_predictions(series: pd.Series) -> np.ndarray:
    try:
        predictions = pd.to_numeric(series, errors="raise").to_numpy(dtype=float)
    except (TypeError, ValueError) as exc:
        raise InvalidSubmissionError(
            f"Submission contains non-numeric predictions: {exc}"
        ) from exc
    if not np.isfinite(predictions).all():
        raise InvalidSubmissionError("Submission predictions must be finite numbers")
    return predictions


def grade(submission: pd.DataFrame, answers: pd.DataFrame) -> float:
    _require_submission_columns(submission)
    assert list(answers.columns) == EXPECTED_COLUMNS, "Answers have an unexpected schema"

    submission = submission.copy()
    answers = answers.copy()
    submission[ID_COL] = _parse_ids(submission[ID_COL], "Submission")
    answers[ID_COL] = _parse_answer_ids(answers[ID_COL])

    if submission[ID_COL].duplicated().any():
        raise InvalidSubmissionError("Submission contains duplicate ids")
    assert not answers[ID_COL].duplicated().any(), "Answers contain duplicate ids"

    if len(submission) != len(answers):
        raise InvalidSubmissionError(
            f"Submission has {len(submission)} rows but {len(answers)} were expected"
        )
    if set(submission[ID_COL]) != set(answers[ID_COL]):
        raise InvalidSubmissionError("Submission ids do not match the expected ids")

    submission = submission.sort_values(ID_COL).reset_index(drop=True)
    answers = answers.sort_values(ID_COL).reset_index(drop=True)
    assert submission[ID_COL].equals(answers[ID_COL]), "Id alignment failed after sorting"

    y_pred = _parse_predictions(submission[TARGET])
    try:
        y_true = pd.to_numeric(answers[TARGET], errors="raise").to_numpy(dtype=float)
    except (TypeError, ValueError) as exc:
        raise AssertionError(f"Answers contain non-numeric target values: {exc}") from exc
    assert np.isfinite(y_true).all(), "Answers contain non-finite target values"
    assert len(y_true) > 1, "R2 is undefined for fewer than two answers"

    denominator = float(np.sum((y_true - np.mean(y_true)) ** 2))
    assert denominator > 0.0, "R2 is undefined when all answer targets are identical"
    numerator = float(np.sum((y_true - y_pred) ** 2))
    return float(1.0 - numerator / denominator)
