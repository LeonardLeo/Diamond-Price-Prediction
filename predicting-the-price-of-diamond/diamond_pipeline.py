import random

import numpy as np
import pandas as pd

SEED = 42
ID_COL = "id"
TARGET = "price"
FEATURE_COLS = ["carat_bin", "quality_bin"]
DROPPED_FEATURES = ["measurement_flag"]


def seed_everything(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)


def make_features(frame: pd.DataFrame) -> pd.DataFrame:
    required = [ID_COL, *FEATURE_COLS, *DROPPED_FEATURES]
    missing = [column for column in required if column not in frame.columns]
    if missing:
        raise KeyError(f"Missing required columns: {missing}")

    return frame.drop(columns=[ID_COL, *DROPPED_FEATURES])[FEATURE_COLS].copy()


def build_submission(sample: pd.DataFrame, test: pd.DataFrame, prices: np.ndarray) -> pd.DataFrame:
    price_by_id = dict(zip(test[ID_COL].to_numpy(), prices))
    return pd.DataFrame(
        {
            ID_COL: sample[ID_COL].to_numpy(),
            TARGET: sample[ID_COL].map(price_by_id).to_numpy(dtype=float),
        }
    )
