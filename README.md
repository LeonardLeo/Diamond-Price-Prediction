# Diamond Price Prediction

Diamonds in the same carat and quality bands can have very different prices. In this dataset, 35% of the observed squared price variation occurs within those bands rather than between them. I compared regression models and examined the price distributions within each combination to understand how much information the released features actually retain.

![Diamond Price Lens showing the feature matrix, selected price distribution and within-cell variation](docs/screenshots/desktop-cells.jpg)

[Model errors](docs/screenshots/desktop-models.jpg) | [Price bands](docs/screenshots/desktop-bands.jpg)

Mobile: [Price cells](docs/screenshots/mobile-cells.jpg) | [Model errors](docs/screenshots/mobile-models.jpg) | [Price bands](docs/screenshots/mobile-bands.jpg)

## The released data

The [competition experiment](predicting-the-price-of-diamond/README.md) uses a restricted feature set. The available measurements are ordinal carat and quality bands and a binary measurement flag. The band numbers are not physical carat measurements or conventional diamond grades. Prices are reported in the dataset's target units because the currency is unspecified.

| Data characteristic | Count |
| --- | ---: |
| Labelled training records | 16,000 |
| Unlabelled test records | 4,000 |
| Observed carat/quality combinations | 40 |
| Test records in unseen combinations | 0 |
| Nonzero measurement flags in training | 3 |
| Nonzero measurement flags in test | 0 |

The analysis uses the released CSV files only. The input checks cover unique identifiers, disjoint training and test IDs, integral feature values, valid targets and the submission schema.

## Price variation within the same feature combination

The interactive grid shows median price, the width of the middle 80% of prices, training counts or test counts for each of the 40 cells. Selecting a cell reveals its 10th, 25th, 50th, 75th and 90th price percentiles and a comparison of both quality bands at the same carat band.

For carat band 19 and quality band 1, the 216 labelled records have a median price of 12,588.5. The 10th and 90th percentiles are 7,785 and 17,701, a difference of 9,916 target units. The same feature combination accounts for 50 of the unlabelled test records.

I partitioned total squared price variation into two components:

- Within-cell variation: squared differences between each price and the mean price of its own carat/quality cell.
- Between-cell variation: squared differences between cell means and the overall mean, weighted by the cell counts.

The within-cell component is 35.01% of the total. The remaining 64.99% is between cells. This describes the observed training prices and helps explain the limited advantage of more complicated models. It is not an independent test-set performance bound, and the measurement flag is excluded from this calculation.

## Regression model comparison

![Model evaluation comparing shuffled-row and cell-disjoint errors](docs/screenshots/desktop-models.jpg)

I evaluated six fixed configurations using identical five-fold shuffled splits (seed 42). Each model was fitted using the training portion of its fold, including the cell averages and shrinkage estimates. The following metrics combine all 16,000 out-of-fold predictions.

| Model | R² | MAE | RMSE |
| --- | ---: | ---: | ---: |
| Global mean | -0.000142 | 3,046.48 | 4,021.85 |
| Cell mean | 0.647984 | 1,394.92 | 2,386.03 |
| Cell mean, shrinkage 10 | 0.648016 | 1,394.68 | 2,385.92 |
| Cell mean, shrinkage 50 | 0.648077 | 1,394.14 | 2,385.72 |
| Histogram gradient boosting | 0.648220 | 1,396.58 | 2,385.23 |
| Histogram gradient boosting with flag | 0.648220 | 1,396.58 | 2,385.23 |

The cell estimator shrinks each combination's mean toward the training-only carat-band mean. If a combination is absent, it falls back to the carat mean or the overall mean. This gives a simple reference against which to judge boosting.

Boosting has the highest pooled R², but the margin over the shrinkage-50 cell estimator is about 0.00014. The simpler estimator has slightly lower mean absolute error. The choice therefore depends partly on the evaluation metric. Including the flag produced identical measured results.

### Entirely unseen combinations

In a separate five-fold grouped stress test, each carat/quality combination is assigned to just one validation fold. No combination appears in both the training and validation portions of a fold.

| Fixed model | Cell-disjoint R² | Cell-disjoint MAE |
| --- | ---: | ---: |
| Global mean | -0.042613 | 3,133.20 |
| Shrunk cell mean | 0.618246 | 1,445.19 |
| Histogram gradient boosting | 0.635022 | 1,428.39 |

Boosting has a larger advantage over the cell estimator in this setting. Its mean absolute error increases by about 32 target units relative to the shuffled-row experiment, compared with about 51 for the shrunk cell mean.

The report also allows inspection of the mean absolute error and mean signed prediction error for every observed feature combination. The actual test file has no unseen cells, so the grouped experiment is a stress test rather than an estimate of hidden-test performance.

## Empirical price bands

![Observed coverage and width of training-only empirical quantile bands](docs/screenshots/desktop-bands.jpg)

A single predicted price conceals the variation within each feature combination. I evaluated central 50%, 80% and 90% quantile bands in both validation schemes. For each held-out observation, the bounds come from training records in the corresponding cell. Where that cell is absent, the method uses its carat band or, if necessary, the overall training prices.

| Nominal central mass | Row coverage | Row mean width | Cell-disjoint coverage | Cell-disjoint mean width |
| --- | ---: | ---: | ---: | ---: |
| 50% | 49.73% | 1,802 | 49.99% | 1,978 |
| 80% | 79.63% | 3,881 | 80.96% | 4,201 |
| 90% | 89.51% | 5,905 | 90.69% | 6,293 |

The grouped bands are wider on average. Aggregate coverage also conceals variation across cells. For example, the 80% band covers just 18 of the 27 held-out observations in carat band 0, quality band 0, under the grouped split. The sample for that combination is small.

The report shows the number of observations below and above the bounds, the average width and coverage by carat band. These empirical bands are descriptive; they are not calibrated prediction intervals or a guarantee for future diamonds.

## Run locally

Use Python 3.11.

```bash
python -m pip install -r requirements-validation.txt
python -m unittest -v test_audit test_stress test_price_lens
python audit.py
python stress_test.py
python price_lens.py
```

Open `results/price_lens.html` in a browser. The report works offline and contains aggregate results only.

| File | Purpose |
| --- | --- |
| `audit.py` | Input checks, fixed regression evaluation and submission generation |
| `stress_test.py` | Cell-disjoint validation and submission alignment checks |
| `price_lens_data.py` | Feature distributions, variance partition, cell-level errors and empirical band coverage |
| `price_lens.py` | Interactive offline report |
| `results/metrics.json` | Model results and training file fingerprint |
| `results/stress_test.json` | Grouped validation results |
| `results/price_lens.json` | Aggregate report data |
| `results/submission.csv` | Predictions aligned with all 4,000 sample submission IDs |

The [automated validation](https://github.com/LeonardLeo/Diamond-Price-Prediction/actions/runs/47962962267) includes 11 Python tests, both regression experiments and desktop and mobile browser checks. The screenshots were captured in that run.

## Limitations

The labelled corpus has been examined before, so these comparisons are exploratory rather than a new independent evaluation. No hidden-test or leaderboard score is reported. The coarse features do not represent individual diamond measurements, and the results are not suitable for professional valuation.
