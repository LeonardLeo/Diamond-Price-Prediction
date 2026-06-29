# EDA & Data Pipeline Playbook

One reference for understanding any task before modeling. It has two parts: a
universal checklist that every task gets, and per-modality playbooks you drop into
when you know the task type. Scale effort to the task. A three-column tabular task
does not need distribution plots; a medical-imaging task with optional CSVs does.
The discipline is constant, the depth is not.

Golden rule for this project: the benchmarked LLM sees ONLY `public/` and
`description.md`. Your EDA uses the same. Never inspect `raw/`, `task/`, `private/`,
or `grade.py` to inform the solution (you may read `grade.py` once to learn the
submission contract, but never use it as a feature or oracle).

---

## PART 1 — Universal checklist (every task)

Answer each in TASK_NOTES.md before modeling. If you cannot answer one from the
visible files, that itself is a finding.

### A. Target & metric
- What exactly is predicted? One value per what unit (row, image, sequence)?
- What is the metric, and which direction is better? (Sets threshold direction.)
- What loss does the metric imply you should optimize? This is decisive:
  - R2 / MSE / RMSE  -> predict the conditional MEAN (L2).
  - MAE              -> predict the conditional MEDIAN (L1).
  - LogLoss / AUC    -> predict calibrated PROBABILITIES (not hard labels).
  - A log-scaled metric (RMSLE) -> model log-target; otherwise usually do NOT.
- Does the metric reward calibration, ranking, or point accuracy? They differ.

### B. Submission contract (read grade.py once)
- Exact column names and order, row count, one-row-per-what.
- ID type and matching rule (sorted? set-equal?). Are non-finite values rejected?
- Any range/clipping enforced, or is it on you to keep predictions sane?
- Build the submission shape from `public/test*` or `public/sample_submission*`,
  never from a hardcoded count or id list.

### C. Schema & shape
- Rows/cols in train vs test. Column dtypes. Which columns exist in train but not
  test (the target, and anything else — anything else is a red flag).
- Cardinality of every categorical / discrete column.
- Range, mean, spread, skew of every numeric column.

### D. Missingness
- Per-column missing rate, train vs test. Is missingness itself informative
  (correlated with target)? Is a column missing in test but not train (or vice
  versa)? That changes whether you can use it.

### E. Feature usefulness & dead features
- Does any feature have (near-)zero variance, or a value distribution in test that
  makes it useless? (Diamond's `measurement_flag`: constant 0 across all test.)
- How many DISTINCT input patterns actually exist? Few patterns => a hard ceiling;
  the task reduces to estimating a value per pattern. Check this early; it can
  collapse an apparently complex task into a simple one (and vice versa).
- Marginal signal of each feature toward the target (group-mean R2, correlation,
  simple univariate check).

### F. Distribution shift (train vs test)
- Compare each feature's distribution between train and test. New categories in
  test? Shifted numeric ranges? A feature whose test distribution differs hard
  limits how much it can help and may need robust handling.

### G. Structure that breaks naive CV (the leakage section — be strict)
- Duplicates: exact and near-duplicate rows. Expected for binned data; dangerous
  if they cross the train/val split as the SAME entity.
- Grouped entities: multiple rows per user/patient/item/group. If so, random CV
  leaks — you need GroupKFold on the entity.
- Temporal/order effects: any date/sequence/index implying time. If so, random CV
  leaks the future — use time-ordered splits.
- ID semantics: is the id random (no signal) or does it encode order/group? Using a
  meaningful id as a feature is usually leakage. Diamond's id is a random
  permutation -> never a feature.
- Target leakage: any feature computed using the target, or only knowable
  post-outcome.

### H. Ceiling & baseline (do this before building)
- Establish a naive baseline (predict global mean/median/majority) and its score.
- Establish an honest ceiling estimate with a simple conditional estimator under
  proper CV (e.g. group-mean target encoding for tabular). This tells you whether
  the task is hard (lots of headroom) or capped (simple estimator near the ceiling).
- These two numbers frame every later decision and set a defensible threshold.

### I. Auxiliary / optional files
- Are there extra CSVs, metadata, sidecar files in `public/`? Ignoring useful
  optional data is a documented quality failure. Using files NOT in `public/` is a
  rejection. Confirm what is actually present.

---

## PART 2 — Modality playbooks

Each playbook: the pipeline shape, the modality-specific EDA, the leakage traps,
the minimum competitive bar (from the project's "what good looks like"), and the
common over-engineering trap to avoid.

### Tabular

EDA focus
- Per-column type/cardinality/missingness/range. Target distribution and the loss
  it implies (mean vs median vs probability).
- Count distinct input patterns; estimate the ceiling with group-mean encoding.
- Categorical vs numeric handling; high-cardinality categoricals need target
  encoding (out-of-fold) not naive one-hot.

Pipeline
- Impute (fit on train folds only). Encode categoricals INSIDE folds. Scale only if
  the model needs it (trees do not).
- Model: gradient-boosted trees (LightGBM/XGBoost/CatBoost) as the workhorse;
  linear/regularized models as a baseline and sometimes the right answer for tiny
  feature sets.
- CV: StratifiedKFold for classification / binned target for regression; >=5 folds.
- Tuning: a focused sweep of learning rate, depth/leaves, regularization, min child
  samples. Document it.

Leakage traps
- Target/category encoding computed across all of train (must be OOF).
- Scaler/imputer fit on full data before the split.
- Duplicate rows or grouped entities leaking across folds.

Minimum bar / over-engineering trap
- Bar: GBDT or well-chosen linear, correct in-fold encoding, >=5-fold CV, one round
  of tuning.
- Trap: reaching for tuned GBDT + Optuna when the feature set is tiny and a smoothed
  conditional mean is optimal. Match the estimator to the loss; prove the fancy
  option does not beat it rather than assuming it does.

### NLP / Text

EDA focus
- Text length distribution (tokens, not just chars) -> sets max_length / truncation.
- Class balance for classification; label noise; duplicate or near-duplicate texts.
- Language(s), domain, presence of structure (HTML, code, emoji). Train/test domain
  shift.

Pipeline
- Tokenize with the model's own tokenizer; set padding and truncation to the length
  distribution (do not truncate away the signal).
- Backbone: a pretrained transformer (BERT-class or better) fine-tuned on the task.
  TF-IDF + linear is a baseline/sanity check, not a golden solution on its own.
- Train >=3 epochs with a learning-rate schedule (warmup + decay); monitor a held-out
  fold; use the metric, not just loss.

Leakage traps
- Deduplicate BEFORE splitting, or the same text lands in train and val.
- Group leakage when multiple rows share an author/source/thread -> group split.
- Fitting any vectorizer/encoder on train+test together.

Minimum bar / over-engineering trap
- Bar: fine-tuned pretrained transformer, correct tokenization/padding/truncation,
  LR schedule, >=3 epochs.
- Trap: a frozen encoder + linear head with no fine-tuning, or claiming a CPU TF-IDF
  pipeline is enough "to run anywhere" — the benchmarked LLM has GPU + pretrained
  models, so should you.

### Vision

EDA focus
- Image count, resolution distribution, aspect ratios, channel layout (RGB/gray).
- Class balance; mislabeled/corrupt images; duplicates.
- Whether resize/crop convention must match the pretrained backbone's expectation.

Pipeline
- Resize/normalize to the backbone's convention (e.g. ImageNet mean/std). Match the
  expected input size.
- Backbone: pretrained CNN/ViT (EfficientNet-B4-class or better) fine-tuned
  end-to-end. Not training from scratch on a small set.
- Augmentation pipeline on TRAIN ONLY (flips/crops/color as appropriate to the
  domain — be careful: some augmentations destroy label-relevant info, e.g. flips on
  text/medical laterality).
- Mixed precision and sensible batch size for the 24GB A10; fits the 3.5h budget.

Leakage traps
- Applying training augmentations to validation/test.
- Duplicate or same-patient/same-scene images across the split -> group split.
- Normalizing with statistics computed over train+test.

Minimum bar / over-engineering trap
- Bar: pretrained backbone fine-tuned end-to-end, correct resize/normalize,
  train-only augmentation.
- Trap: from-scratch CNN on small data; or a classic CPU feature + SVM justified by
  "accessibility." Same rebuttal as NLP.

### Time series / Forecasting

EDA focus
- The time index: frequency, gaps, ordering, multiple series (per store/item/sensor).
- Trend, seasonality (daily/weekly/yearly), level shifts, stationarity.
- Train/test split point in time; forecast horizon; whether test is strictly future.
- Target distribution and metric (often RMSE/MAE/RMSLE — set transform accordingly).

Pipeline
- Features: lags, rolling stats (mean/std/min/max), calendar features (dow, month,
  holidays), and per-series identifiers. Compute lags PER SERIES.
- CV: time-ordered only — expanding or rolling-origin (TimeSeriesSplit / purged
  folds). Never random KFold.
- Model: temporal-aware GBDT with lag features, or a sequence model (LSTM/TFT) with a
  proper look-back window. Often the GBDT-with-lags is the strong, simple answer.

Leakage traps (the worst-offending modality)
- Lags/rolling features computed across the train/test boundary or across series.
- Random CV on ordered data (leaks the future).
- Scaling/encoding fit using future rows.
- Target leakage from features that are only known after the prediction time.

Minimum bar / over-engineering trap
- Bar: temporal features, time-respecting CV, lag-based GBDT or proper sequence model.
- Trap: a heavy deep model when lag-GBDT matches it; or any random-shuffle CV, which
  is an automatic implementation failure here.

### Multimodal

EDA focus
- Inventory every modality present (text, image, tabular, audio) and confirm each is
  actually populated for most rows. Per-modality missingness.
- Alignment key: how modalities join per example. Class balance overall.
- Whether one modality dominates (a unimodal model may already be near-ceiling — test
  this; it changes how much fusion effort is justified).

Pipeline
- Process each modality with an appropriate backbone (text transformer, vision CNN/
  ViT, tabular encoder). Produce per-modality representations or scores.
- Fuse: late fusion (combine per-modality scores/embeddings) at minimum; joint
  fusion if justified. Confirm the final model actually USES every modality —
  ablate each and show it contributes.
- Per-modality preprocessing as in the single-modality playbooks above.

Leakage traps
- Any single modality leaking the target (e.g. an id-like field in the tabular part).
- Fold splits that separate modalities of the same entity inconsistently.
- Per-modality encoders fit on full data.

Minimum bar / over-engineering trap
- Bar: each modality processed by a suitable backbone, at least late fusion, every
  modality demonstrably used.
- Trap: dropping a modality, or flat-concatenating raw features with no
  modality-specific preprocessing. Also: heavy joint-fusion architecture when a
  unimodal model is already at the ceiling — prove fusion helps before shipping it.

---

## How to use this with the rest of the template
- Work PART 1 into TASK_NOTES.md for every task.
- Open the matching PART 2 playbook once you know the modality; let it shape the
  data pipeline and the leakage checks.
- The ceiling/baseline numbers from section H feed both the README and the Studio
  threshold.
- Cross-check the final solution against SELF_REVIEW_PROMPTS.md (leakage,
  competitiveness) and atd-autoQC.md (surface hygiene) before submitting.
