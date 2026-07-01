from io import StringIO
from pathlib import Path
import time

import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb
from catboost import CatBoostRegressor
from sklearn.base import clone
from sklearn.ensemble import (
    ExtraTreesRegressor,
    GradientBoostingRegressor,
    HistGradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.linear_model import ElasticNet, LinearRegression, Ridge
from sklearn.metrics import r2_score
from sklearn.model_selection import KFold, RandomizedSearchCV

from diamond_pipeline import (
    DROPPED_FEATURES,
    FEATURE_COLS,
    ID_COL,
    SEED,
    TARGET,
    build_submission,
    make_features,
)

N_FOLDS = 5
TUNED_MODEL_LIMIT = 3
N_SEARCH_ITER = 50
PARAM_GRIDS = {
    "gradient_boosting": {
        "learning_rate": [0.01, 0.03, 0.05, 0.08, 0.1],
        "n_estimators": [100, 200, 300],
        "max_depth": [2, 3, 4],
        "min_samples_leaf": [20, 50, 100],
        "subsample": [0.7, 0.85, 1.0],
    },
    "lightgbm": {
        "num_leaves": [7, 15, 31, 63],
        "learning_rate": [0.01, 0.02, 0.03, 0.05, 0.08],
        "n_estimators": [100, 200, 300, 400],
        "min_child_samples": [20, 50, 100],
        "subsample": [0.7, 0.85, 1.0],
        "reg_lambda": [0.0, 0.1, 1.0],
    },
    "hist_gbrt": {
        "learning_rate": [0.01, 0.03, 0.05, 0.08, 0.1],
        "max_iter": [100, 200, 300, 400],
        "max_depth": [2, 3, 4, 5],
        "min_samples_leaf": [20, 50, 100, 150],
        "l2_regularization": [0.0, 0.1, 1.0],
    },
}


def save_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def save_frame(path: Path, frame: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path)


def save_series(path: Path, series: pd.Series) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    series.to_csv(path, header=True)


def persist_eda(dataset: pd.DataFrame, output_dir: Path | str) -> None:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    buffer = StringIO()
    dataset.info(buf=buffer)

    duplicate_mask = dataset.duplicated(keep=False)
    if duplicate_mask.any():
        duplicates = (
            dataset.loc[duplicate_mask]
            .sort_values(list(dataset.columns))
            .reset_index(drop=True)
        )
    else:
        duplicates = dataset.iloc[0:0].copy()

    save_text(output_dir / "info.txt", buffer.getvalue())
    save_frame(output_dir / "head.csv", dataset.head())
    save_frame(output_dir / "tail.csv", dataset.tail())
    save_series(output_dir / "mode.csv", dataset.mode().iloc[0])
    save_frame(output_dir / "describe.csv", dataset.describe())
    save_frame(output_dir / "describe_all.csv", dataset.describe(include="all"))
    save_frame(output_dir / "correlation_matrix.csv", dataset.corr(numeric_only=True))
    save_series(output_dir / "distinct_count.csv", dataset.nunique())
    save_series(output_dir / "null_count.csv", dataset.isnull().sum())
    save_text(output_dir / "total_null.txt", f"{int(dataset.isnull().sum().sum())}\n")
    save_text(output_dir / "duplicate_row_count.txt", f"{int(dataset.duplicated().sum())}\n")
    save_frame(output_dir / "duplicate_rows.csv", duplicates)
    save_frame(output_dir / "null_rows.csv", dataset[dataset.isnull().any(axis=1)])

    unique_dir = output_dir / "unique"
    unique_dir.mkdir(parents=True, exist_ok=True)
    for column in dataset.columns:
        pd.Series(dataset[column].unique(), name=column).to_csv(
            unique_dir / f"{column}.csv",
            index=False,
        )

    numeric_counts_dir = output_dir / "numeric_counts"
    numeric_counts_dir.mkdir(parents=True, exist_ok=True)
    for column in dataset.select_dtypes(exclude="object").columns:
        dataset[column].value_counts().to_csv(
            numeric_counts_dir / f"{column}.csv",
            header=True,
        )


def candidate_models() -> dict[str, object]:
    return {
        "linear_regression": LinearRegression(),
        "ridge": Ridge(alpha=1.0),
        "elasticnet": ElasticNet(alpha=0.1, random_state=SEED, max_iter=5000),
        "gradient_boosting": GradientBoostingRegressor(random_state=SEED),
        "hist_gbrt": HistGradientBoostingRegressor(random_state=SEED, max_iter=300),
        "random_forest": RandomForestRegressor(
            n_estimators=200,
            random_state=SEED,
            n_jobs=-1,
        ),
        "extra_trees": ExtraTreesRegressor(
            n_estimators=200,
            random_state=SEED,
            n_jobs=-1,
        ),
        "lightgbm": lgb.LGBMRegressor(
            objective="regression",
            random_state=SEED,
            learning_rate=0.03,
            min_child_samples=50,
            n_estimators=200,
            num_leaves=15,
            verbosity=-1,
        ),
        "catboost": CatBoostRegressor(
            loss_function="RMSE",
            iterations=300,
            learning_rate=0.05,
            depth=6,
            random_seed=SEED,
            verbose=False,
            allow_writing_files=False,
        ),
        "xgboost": xgb.XGBRegressor(
            objective="reg:squarederror",
            n_estimators=300,
            learning_rate=0.05,
            max_depth=6,
            random_state=SEED,
            verbosity=0,
            n_jobs=-1,
        ),
    }


def oof_score(model: object, X: pd.DataFrame, y: pd.Series) -> float:
    kf = KFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    oof = np.zeros(len(y), dtype=float)

    for train_idx, valid_idx in kf.split(X):
        fold_model = clone(model)
        if isinstance(fold_model, CatBoostRegressor):
            fold_model.fit(X.iloc[train_idx], y.iloc[train_idx], cat_features=FEATURE_COLS)
        else:
            fold_model.fit(X.iloc[train_idx], y.iloc[train_idx])
        oof[valid_idx] = fold_model.predict(X.iloc[valid_idx])

    return float(r2_score(y, oof))


def compare_models(
    models: dict[str, object],
    X: pd.DataFrame,
    y: pd.Series,
) -> list[tuple[str, float]]:
    scores = [(name, oof_score(model, X, y)) for name, model in models.items()]
    return sorted(scores, key=lambda item: item[1], reverse=True)


def tune_model(
    name: str,
    model: object,
    X: pd.DataFrame,
    y: pd.Series,
) -> RandomizedSearchCV:
    kf = KFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED)
    search = RandomizedSearchCV(
        model,
        PARAM_GRIDS[name],
        n_iter=N_SEARCH_ITER,
        scoring="r2",
        cv=kf,
        random_state=SEED,
        n_jobs=1,
    )
    search.fit(X, y)
    return search


def timed_candidate_fit_predict(
    model: object,
    X: pd.DataFrame,
    y: pd.Series,
    X_test: pd.DataFrame,
) -> tuple[np.ndarray, float]:
    start = time.perf_counter()
    fitted_model = clone(model)
    if isinstance(fitted_model, CatBoostRegressor):
        fitted_model.fit(X, y, cat_features=FEATURE_COLS)
    else:
        fitted_model.fit(X, y)
    predictions = fitted_model.predict(X_test).astype(float)
    return predictions, time.perf_counter() - start


def tune_ranked_candidates(
    model_scores: list[tuple[str, float]],
    models: dict[str, object],
    X: pd.DataFrame,
    y: pd.Series,
) -> list[dict]:
    tuned_results = []
    tunable_names = [name for name, _ in model_scores if name in PARAM_GRIDS]

    for name in tunable_names[:TUNED_MODEL_LIMIT]:
        search = tune_model(name, models[name], X, y)
        tuned_model = clone(models[name]).set_params(**search.best_params_)
        tuned_results.append(
            {
                "name": f"{name}_tuned",
                "base_name": name,
                "estimator": tuned_model,
                "mean_fold_r2": float(search.best_score_),
                "oof_r2": oof_score(tuned_model, X, y),
                "best_params": search.best_params_,
            }
        )

    return tuned_results


def run_experiments(
    train: pd.DataFrame,
    test: pd.DataFrame,
    sample: pd.DataFrame,
    output_dir: Path,
) -> dict:
    output_dir.mkdir(parents=True, exist_ok=True)
    persist_eda(train.drop(columns=[ID_COL]), output_dir / "eda_train")

    X = make_features(train)
    y = train[TARGET]
    X_test = make_features(test)

    save_text(
        output_dir / "feature_selection.txt",
        f"selected_features: {FEATURE_COLS}\n"
        f"dropped_features: {DROPPED_FEATURES}\n"
        "reason: measurement_flag is near-constant in train and not useful at inference\n",
    )

    models = candidate_models()
    model_scores = compare_models(models, X, y)
    cv_lines = ["metric: r2", f"cv_folds: {N_FOLDS}", "phase: model_comparison", ""]
    for rank, (name, score) in enumerate(model_scores, start=1):
        cv_lines.append(f"{rank}. {name}: {score:.6f}")
        print(f"{rank}. {name} OOF R2: {score:.6f}")
    save_text(output_dir / "model_comparison.txt", "\n".join(cv_lines) + "\n")

    tuned_results = tune_ranked_candidates(model_scores, models, X, y)
    tuning_lines = [
        "metric: r2",
        f"cv_folds: {N_FOLDS}",
        f"search: RandomizedSearchCV",
        f"search_iter: {N_SEARCH_ITER}",
        f"tuned_model_limit: {TUNED_MODEL_LIMIT}",
        f"param_grids: {PARAM_GRIDS}",
        "",
    ]
    for result in tuned_results:
        tuning_lines.append(
            f"{result['name']}: mean_fold_r2={result['mean_fold_r2']:.6f}, "
            f"oof_r2={result['oof_r2']:.6f}, best_params={result['best_params']}"
        )
        print(f"{result['name']} OOF R2: {result['oof_r2']:.6f}")
    save_text(output_dir / "tuning_results.txt", "\n".join(tuning_lines) + "\n")

    default_best_name, default_best_r2 = model_scores[0]
    best_tuned = max(tuned_results, key=lambda item: item["oof_r2"]) if tuned_results else None

    if best_tuned is not None and best_tuned["oof_r2"] >= default_best_r2:
        winner_name = best_tuned["name"]
        winner_r2 = best_tuned["oof_r2"]
        winner_source = "tuned_candidate"
        winner_estimator = best_tuned["estimator"]
        winner_params = best_tuned["best_params"]
    else:
        winner_name = default_best_name
        winner_r2 = default_best_r2
        winner_source = "model_comparison"
        winner_estimator = models[winner_name]
        winner_params = {}

    predictions, fit_predict_seconds = timed_candidate_fit_predict(
        winner_estimator,
        X,
        y,
        X_test,
    )

    submission = build_submission(sample, test, predictions)
    submission.to_csv(output_dir / "test_predictions.csv", index=False)

    save_text(
        output_dir / "winner.txt",
        f"winner: {winner_name}\n"
        f"source: {winner_source}\n"
        f"selection_r2: {winner_r2}\n"
        f"best_default_model: {default_best_name}\n"
        f"best_default_oof_r2: {default_best_r2}\n"
        f"best_params: {winner_params}\n"
        f"fit_predict_seconds: {fit_predict_seconds:.4f}\n"
        "predictions_precision: full\n"
        f"predictions: {output_dir / 'test_predictions.csv'}\n",
    )

    return {
        "best_model": winner_name,
        "best_params": winner_params,
        "selection_r2": winner_r2,
        "fit_predict_seconds": fit_predict_seconds,
        "model_scores": model_scores,
        "tuned_results": tuned_results,
    }


def main() -> None:
    train = pd.read_csv("public/train.csv")
    test = pd.read_csv("public/test.csv")
    sample = pd.read_csv("public/sample_submission.csv")

    result = run_experiments(train, test, sample, Path("assets") / "experiments")
    print(f"Winner: {result['best_model']}")
    print(f"OOF R2: {result['selection_r2']:.6f}")
    print(f"Params: {result['best_params']}")
    print("Results saved to assets/experiments/")


if __name__ == "__main__":
    main()
