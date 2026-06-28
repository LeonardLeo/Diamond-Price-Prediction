# Task Notes — predicting-the-price-of-diamond

## Identity
- Competition / task id: predicting-the-price-of-diamond
- Category: Tabular regression, CPU-only
- Kaggle URL: https://www.kaggle.com/competitions/predicting-the-price-of-diamond
- Note: synthetic data generated from the classic `diamonds` dataset. Original
  is allowed as extra training data per the Kaggle page BUT see Data rules below
  — for this project you may use ONLY public/ files, so the original is off-limits.

## Target & metric
- Target: `price` (float, sale price of a diamond)
- Metric: R2 (coefficient of determination), sklearn-equivalent. HIGHER is better.
- Threshold direction: minimum (leave max blank).
- Grader contract (from grade.py): exactly two columns `id,price` in that order;
  one row per test id; ids must be integer-valued and unique; predictions must be
  finite. R2 computed after sorting both sides by id.

## Data
- public/train.csv: 16,000 rows, columns id, carat_bin, quality_bin,
  measurement_flag, price.
- public/test.csv: 4,000 rows, same minus price.
- public/sample_submission.csv: id + constant placeholder price (train median).
- No missing values anywhere (train or test). No id overlap train/test.

### Feature behaviour (the crux of this task)
- carat_bin: ordinal 0..19, 20 quantile bands of carat. The dominant signal.
- quality_bin: ordinal 0/1 only (binary). A coarse blend of cut/color/clarity.
  Adds very little on top of carat.
- measurement_flag: binary, but = 1 in only 3 of 16,000 train rows and = 0 for
  ALL 4,000 test rows. Effectively a dead/constant feature at inference time.
- Net: only ~40 distinct (carat_bin, quality_bin) input patterns exist. Every
  model is really just estimating a price for each of these ~40 cells.

### Why prepare.py matters
- prepare.py collapses the original 9 rich diamond features down to these 3
  coarse bands on purpose, and asserts k-anonymity (>=20 source rows per test
  cell, non-zero target spread per cell). So within-cell price scatter is
  deliberately preserved and is unpredictable from the visible features.
- Consequence: there is a hard R2 ceiling set by between-cell variance. Within-cell
  variance cannot be explained. Confirmed empirically below.

## Risks / leakage
- Duplicates: ~2,537 of 16,000 train rows are exact feature+nothing duplicates;
  expected because features are coarse bins. Not leakage — just repeated cells.
- Leakage to avoid: target encoding computed across the whole train set (must be
  out-of-fold), or fitting any cell statistic on validation rows.
- id is opaque/random (assigned by rng permutation in prepare.py). Do NOT use id
  as a feature — it carries no signal and using row order/id would be leakage-style
  behaviour.
- measurement_flag is constant on test; including it is harmless but it can do
  nothing useful. Do not engineer anything that depends on it varying.

## Real competitive bar
- Stale leaderboard.csv: ignore (fresh split).
- Empirical ceiling on THIS split (re-run yourself, numbers below are what I got):
  - In-sample R2, group-mean of (carat_bin, quality_bin): ~0.6499
  - carat_bin alone: ~0.6483
  - 5-fold CV R2, out-of-fold group-mean / target encoding: ~0.648 +/- 0.009
  - 5-fold CV R2, LightGBM on raw features: ~0.648 +/- 0.009 (matches group-mean)
  - 5-fold CV R2, LightGBM on LOG target: ~0.629 (WORSE — see below)
- Takeaway: optimal R2 predictor is the per-cell conditional MEAN. LightGBM cannot
  beat it because it just relearns the cell means. Sophistication does not help.

## Plan (see BUILD_SPEC for detail)
- Validation: 5-fold KFold, shuffle, fixed seed. Plain KFold is fine (no time/group
  structure; id is random; cells are not entities to hold out).
- Approach: smoothed out-of-fold target encoding of the (carat_bin, quality_bin)
  cell mean, i.e. estimate each cell's mean price with shrinkage toward the global
  mean for low-count cells. Predict on test by the full-train smoothed cell mean.
- Why not log target: R2 is L2; the arithmetic per-cell mean minimises squared
  error. Log-transform optimises geometric mean and measurably lowers R2 here.
- Why not heavy GBDT/Optuna: it converges to the same cell means at best and risks
  overfitting rare cells; document that it was tried and matched, not beaten.
- Compute: CPU, seconds. No GPU needed.

## Defensibility check
- Every choice above is justified by the data structure (40 cells, preserved
  within-cell scatter) and the metric (L2 -> conditional mean). I can defend it
  without citing an LLM. Re-run the ceiling numbers to make them mine.
