# Predicting the Price of Diamond

This solution trains a histogram gradient boosting regressor on the public
diamond-bin features and writes `submission/submission.csv`.

## Data and Features

The script reads `public/train.csv`, `public/test.csv`, and
`public/sample_submission.csv`. The target is `price`; scoring uses R2.

The final feature set is:

- `carat_bin`
- `quality_bin`

`measurement_flag` is dropped during preprocessing. It is almost always zero in
the training data and does not provide useful inference signal for the test rows.
`id` is used only to align predictions back to the sample submission.

## Baseline

Model selection used 5-fold shuffled KFold with seed `42` and out-of-fold R2.
The weakest useful reference points from that sweep were:

- LinearRegression: `0.537666`
- Ridge: `0.537666`
- ElasticNet: `0.537671`

Tree and boosting models clustered near `0.648`, which is the range the final
model was chosen from.

## Validation

The experiment runner compares ten candidate regressors before tuning the
strongest configured candidates.

Default model comparison:

- GradientBoostingRegressor: `0.648143`
- LightGBM: `0.648028`
- HistGradientBoostingRegressor: `0.648013`
- RandomForestRegressor: `0.647989`
- XGBoost: `0.647984`
- ExtraTreesRegressor: `0.647984`
- CatBoost: `0.620328`
- ElasticNet: `0.537671`
- Ridge: `0.537666`
- LinearRegression: `0.537666`

Tuning was then run for the top configured candidates. The selected model was:

- `HistGradientBoostingRegressor`
- OOF R2: `0.648220`
- Params: `learning_rate=0.05`, `max_depth=3`, `max_iter=200`,
  `min_samples_leaf=100`

The tuned LightGBM and tuned GradientBoostingRegressor both reached `0.648157`,
slightly below the selected histogram gradient boosting model.

## Scores

- Validation (5-fold OOF R2 on `public/train.csv`): `0.648220`
- Final (private holdout R2): scored by Grade Golden in Studio, not computed in `train.py`

## Reproduction

Run the final submission script with:

```bash
python train.py
```

It writes only `submission/submission.csv`.

Local development used a separate `experiments.py` script and
`requirements-experiments.txt` to generate the comparison and tuning logs under
`assets/experiments/`. Those files are not part of the submission upload.

## Limitations

The public features are coarse bins, so several tree models converge to nearly
the same validation score. The chosen model is the best measured out-of-fold result from
the current experiment suite, but the margin over tuned LightGBM and tuned
GradientBoostingRegressor is small.
