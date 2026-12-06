# Diamond Price Prediction

A regression investigation using the released diamond dataset, where the available measurements have been reduced to ordinal carat and quality bands plus a binary measurement flag. The objective is to predict the recorded price while respecting the restricted feature set.

The [original competition-style implementation](predicting-the-price-of-diamond/README.md) compares ten regression methods and records a tuned histogram gradient boosting model. The redevelopment adds a reproducible comparison with a simpler conditional-mean estimator and assesses errors across feature bands.

## Why the additional analysis matters

Diamonds with the same released feature values can have quite different prices. More complex models cannot recover information absent from the input columns. A training-only cell mean provides a useful comparison with boosting; shrinkage reduces the influence of small cells and falls back to the carat mean when a quality combination is unseen.

## Run the validation

```bash
python -m pip install -r requirements-validation.txt
python -m unittest -v test_audit test_stress
python audit.py
python stress_test.py
```

The script uses only the supplied `predicting-the-price-of-diamond/public/` CSV files. It validates the schema, unique IDs, feature values, target placement and submission alignment. Six fixed model configurations are evaluated using the same five shuffled regression folds (KFold, seed 42). Model fitting and cell mean estimates occur within each training fold. The resulting pooled R², MAE, RMSE and individual fold metrics are recorded alongside cell counts and carat-band residual summaries.

The existing competition submission and original experiment records remain intact. The new submission is written separately in `results/` and is not represented as a leaderboard or hidden-test score.

## Verified results

The source contains 16,000 labelled training rows and 4,000 test rows. There are only 40 observed carat/quality combinations; every test row belongs to a combination already seen in training. The measurement flag is set for only three training records and no test records.

| Model | Pooled OOF R² | MAE | RMSE |
| --- | ---: | ---: | ---: |
| Constant training mean | −0.000142 | 3,046.48 | 4,021.85 |
| Cell mean | 0.647984 | 1,394.92 | 2,386.03 |
| Cell mean, shrinkage 10 | 0.648016 | 1,394.68 | 2,385.92 |
| Cell mean, shrinkage 50 | 0.648077 | 1,394.14 | 2,385.72 |
| Histogram gradient boosting | 0.648220 | 1,396.58 | 2,385.23 |
| Histogram gradient boosting + flag | 0.648220 | 1,396.58 | 2,385.23 |

![Out-of-fold regression comparison](docs/model-comparison.svg)

The original boosted model is retained: it has the strongest pooled R², although its margin over the shrunk cell mean is approximately 0.000144. The latter has slightly lower MAE, demonstrating how the preferred method depends on the scoring objective. Including the flag produced identical measured scores. These results support a simpler explanation of the performance plateau: the released features leave substantial price variation within the same cells.

The [recorded run](https://github.com/LeonardLeo/Diamond-Price-Prediction/actions/runs/47703020023) passed the four automated tests, evaluated every training record out of fold and produced an aligned submission for all 4,000 test IDs.

## Outputs

- `results/metrics.json`: data provenance and model comparison.
- `results/cell_summary.csv`: counts, mean price and spread by released feature combination.
- `results/carat_band_errors.csv`: out-of-fold error slices.
- `results/model_comparison.png` and `results/carat_band_errors.png`: evaluation charts.
- `results/submission.csv`: aligned finite predictions for every released test ID.

## Unseen feature combinations

The supplementary grouped stress test holds out entire carat/quality cells, rather than randomly withholding rows from those cells. This evaluates how the fixed reference models extrapolate to previously unseen combinations. It also reads the generated submission from disk and checks every ID in sample-submission order and every prediction for finiteness.

| Fixed model | Cell-disjoint out-of-fold R² | MAE |
| --- | ---: | ---: |
| Constant mean | −0.042613 | 3,133.20 |
| Shrunk cell mean | 0.618246 | 1,445.19 |
| Histogram gradient boosting | 0.635022 | 1,428.39 |

The [stress-test execution](https://github.com/LeonardLeo/Diamond-Price-Prediction/actions/runs/47708004216) passed six automated tests and confirmed all 4,000 persisted predictions are finite and follow the exact sample ID order. Boosting performs slightly better than the conditional mean when entire feature combinations are withheld.

The actual test file contains no unseen cells, so this stress experiment is not a replacement for the primary five-fold comparison.

## Scope

The training corpus has already been examined in the earlier work, so the new comparison is exploratory rather than an independent external evaluation. The source describes target price without establishing a currency; values are reported in the dataset's target units. The feature bins are intentionally coarse and the resulting model is not a professional diamond valuation service.
