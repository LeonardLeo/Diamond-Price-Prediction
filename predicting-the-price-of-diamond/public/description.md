# Task
Predict the sale price of each diamond from derived measurement and quality-grade features.

# Metric
Submissions are scored by **R2 Score**, the coefficient of determination between the submitted `price` predictions and the observed prices. Higher is better; a perfect submission scores 1.0, constant mean predictions score 0.0, and worse-than-mean predictions can be negative. Submit one finite numeric `price` for each test `id`; there is no enforced numeric range or clipping, and scores are computed on full-precision submitted values.

# Submission Format
Submit a CSV file with exactly two columns in this order: `id`, `price`. Include exactly one row for every `id` in `test.csv`.

```csv
id,price
1000000,2403.0
1000004,2403.0
1000005,2403.0
1000012,2403.0
```

# Dataset
The public data are tabular CSV files. Each row is one diamond.

`train.csv`
- `id`: opaque unique integer row identifier.
- `carat_bin`: ordinal band derived from diamond weight.
- `quality_bin`: ordinal band derived from quality grades.
- `measurement_flag`: binary indicator for unusual zero-valued measurements.
- `price`: target sale price.

`test.csv`
- Same columns as `train.csv` except `price`, which you must predict.

`sample_submission.csv`
- `id`: test row identifier.
- `price`: placeholder numeric prediction.
