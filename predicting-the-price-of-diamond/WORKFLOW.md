# Workflow — claim to submit

The reference path for a single task. The current flow runs inside Studio
(mlebench_aide world). Your first/calibration task is the exception: run it
locally, and pathing is not counted against you on that one.

---

## 1. Claim (one task at a time)
- Claim only an Unclaimed task; mark it Claimed by your name.
- Never hoard. One task at a time unless an EPM/TL gave explicit permission.

## 2. Prepare the data yourself
- In Studio: click Prepare Dataset, wait for Prepared: Yes, then Download
  Filesystem and confirm the public bundle has `train.csv`, `test.csv`,
  `sample_submission.csv`, `description.md`, and task files.
- Locally: run `prepare.py` via a runner from the task package root so it writes
  `public/` and `private/`. `prepare.py` exposes `prepare(raw, public, private)`
  and imports from `mlebench`; either `pip install -e .` the MLE-bench repo or
  stub the import with a minimal `run_prepare.py`.
- If the public bundle is empty or prepare fails/disabled: do NOT invent files.
  Use "Flag Underlying Task" / "Request check if task is valid" and move on.

## 3. Read before modeling
- Read `description.md`, the metadata, and `grade.py`.
- Identify: target definition, metric + direction, submission schema, available
  files, validation behaviour.
- Treat the shipped `leaderboard.csv` as stale. Check the real Kaggle leaderboard
  for the true competitive bar.

## 4. Analyze the data (fill in TASK_NOTES.md)
- Target + metric direction.
- Train/test schema and submission schema.
- Missing values, categorical/numeric behaviour.
- Leakage risks; duplicates, grouped entities, time/order effects.
- Distribution shift between train and test.
- Optional/auxiliary files worth using.

## 5. Build correct first, then competitive
- Get a correct, reproducible pipeline that writes a valid
  `submission/submission.csv`.
- Use `grade.py` locally to catch invalid submissions and regressions.
- Then make it strong: proper CV, in-fold encoding, tuning, calibration,
  retrain-on-all-data, ensembling — whatever fits the data, metric, and compute.
  Not a checklist; use what fits.
- Iterate past your first score.

## 6. Compute tier
- Runs on a single A10 GPU (24 GB VRAM) with a 3.5-hour wall-clock limit; output
  is not streamed, so the run must finish unattended. Validate locally first.
- Early tabular tasks are CPU-friendly.
- If a GPU materially helps and CPU runtime would exceed ~10 min, rent a RunPod
  (~$0.60-$1/hr) rather than ship a pointlessly slow CPU run. Passive training
  wait is not counted as active work time.

## 7. Threshold (Studio)
- Higher-is-better (ROC AUC, accuracy, F1) → set MINIMUM, leave max blank.
- Lower-is-better (RMSE, MAE, log loss) → set MAXIMUM, leave min blank.
- At least one bound is required before eval/grading will run.
- Pick the boundary between "good" and "very good" from your own testing.

## 8. Grade Golden + Qwen eval
- Grade Golden: must complete, create the submission, and pass the threshold.
  If it fails, open Logs and check, in order: did `train.py` error? did it create
  `submission/submission.csv`? right columns/row count? threshold direction
  correct? did the script fail or just miss the threshold?
- Run Qwen 3.6 Plus (5 runs). Only completed, scored runs count. Blue failures
  (no submission / timeout / API issue) are not valid passes-or-fails.
- Ready when: Golden passes, submission is correct, and Qwen does not pass on >=3
  of 5 valid scored runs (and Golden is not beaten by Qwen).
- Calibration bounds: Qwen Plus passes at most 2/5; a frontier model passes at
  least 3/5. Qwen sitting right on the boundary means the threshold is too
  easy/unstable.

## 9. Pre-submission
- Run every item in PRE_SUBMISSION_CHECKLIST.md.
- Run the reviewer's understanding prompt on yourself (SELF_REVIEW_PROMPTS.md).
- (Recommended) Run the atd-autoQC prompt over `train.py` + `README.md`.
- Record exact active-work minutes.

## 10. Submit
- Upload as INDIVIDUAL files, not a zip: `train.py`, `requirements.txt`,
  `README.md` (now required), and any helper file required to run. A zip forces
  the reviewer to unpack and re-upload each file.
- Then Submit for Review. There is no send-back loop — submit work that does not
  need a second pass.
