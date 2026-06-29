"""Train the selected histogram gradient boosting model and write the submission."""

from pathlib import Path

import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

from diamond_pipeline import (
    SEED,
    TARGET,
    build_submission,
    make_features,
    seed_everything,
)

BEST_PARAMS = {
    "learning_rate": 0.05,
    "max_depth": 3,
    "max_iter": 200,
    "min_samples_leaf": 100,
}


def main() -> None:
    seed_everything()

    train = pd.read_csv("public/train.csv")
    test = pd.read_csv("public/test.csv")
    sample = pd.read_csv("public/sample_submission.csv")

    X_train = make_features(train)
    y_train = train[TARGET].copy()
    X_test = make_features(test)

    model = HistGradientBoostingRegressor(
        random_state=SEED,
        **BEST_PARAMS,
    )
    model.fit(X_train, y_train)

    prices = model.predict(X_test).round().astype(float)
    submission = build_submission(sample, test, prices)

    output_dir = Path("submission")
    output_dir.mkdir(exist_ok=True)
    submission.to_csv(output_dir / "submission.csv", index=False)


if __name__ == "__main__":
    main()
