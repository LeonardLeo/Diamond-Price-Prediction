# Diamond Price Prediction

A regression investigation using the released diamond dataset, where the available measurements have been reduced to ordinal carat and quality bands plus a binary measurement flag. The objective is to predict the recorded price while respecting the restricted feature set.

The [original competition-style implementation](predicting-the-price-of-diamond/README.md) compares ten regression methods and records a tuned histogram gradient boosting model. The redevelopment adds a reproducible comparison with a simpler conditional-mean estimator and assesses errors across feature bands.

## Why the additional analysis matters

Diamonds with the same released feature values can have quite different prices. More complex models cannot recover information absent from the input columns. A training-only cell mean provides a useful comparison with boosting; shrinkage reduces the influence of small cells and falls back to the carat mean when a quality combination is unseen.

## Run the validation

```bash
python -m pip install -r requirements-validation.txt
python -m unittest -v test_audit
python audit.py
```

The script uses only the supplied `predicting-the-price-of-diamond/public/` CSV files. It validates the schema, unique IDs, feature values, target placement and submission alignment. Six fixed model configurations are evaluated using the same five shuffled regression folds (KFold, seed 42). Model fitting and cell mean estimates occur within each training fold. The resulting pooled R², MAE, RMSE and individual fold metrics are recorded alongside cell counts and carat-band residual summaries.

The existing competition submission and original experiment records remain intact. The new submission is written separately in `results/` and is not represented as a leaderboard or hidden-test score.

## Outputs

- `results/metrics.json`: data provenance and model comparison.
- `results/cell_summary.csv`: counts, mean price and spread by released feature combination.
- `results/carat_band_errors.csv`: out-of-fold error slices.
- `results/model_comparison.png` and `results/carat_band_errors.png`: evaluation charts.
- `results/submission.csv`: aligned finite predictions for every released test ID.

## Scope

The training corpus has already been examined in the earlier work, so the new comparison is exploratory rather than an independent external evaluation. The source describes target price without establishing a currency; values are reported in the dataset's target units. The feature bins are intentionally coarse and the resulting model is not a professional diamond valuation service.
