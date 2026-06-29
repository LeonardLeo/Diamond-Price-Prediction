# QUICKSTART

The one-page version. Read README.md for the full detail.

## First-time setup (once)
1. Unzip `TASK_TEMPLATE.zip` somewhere you keep your work.
2. Keep this `TASK_TEMPLATE` folder as your master copy. Do not work inside it.

## Per task (every time)
1. Copy the whole `TASK_TEMPLATE` folder, rename the copy to your task name.
2. Drop the prepared data into it so `public/` (and `private/` for local grading)
   sit alongside the existing files.
3. In Cursor: File > Open Folder > select the task folder (the one containing
   `.cursor/`, not its parent). The 5 rules load automatically.
4. Confirm rules loaded: Cursor Settings > Rules should list 5 rules. Or ask in
   chat "where must train.py write its output?" — a correct answer cites
   `submission/submission.csv` only.

## The per-task loop
1. Open `TASK_NOTES.md`. Work through PART 1 of `EDA_PLAYBOOK.md` (the universal
   checklist), then the matching modality playbook in PART 2. Tell Cursor:
   "Interview me to fill TASK_NOTES from description.md and the data, one section
   at a time. Do not guess." Establish the naive baseline and ceiling before
   modeling.
2. Build `train.py` with Cursor as assistant. It will ask before modeling
   (strict mode). You make every call and must be able to defend it.
3. Write to `submission/submission.csv` only. Read from `public/` only.
4. Before submitting, run the gate in this order:
   - `@SELF_REVIEW_PROMPTS.md` prompts 1-3 (covers your 60%: leakage,
     competitiveness, does it solve the task)
   - `atd-autoQC.md` as a system prompt over your `train.py` + `README.md`
     (covers your 40%: surface hygiene). Fix every FAIL.
   - `@PRE_SUBMISSION_CHECKLIST.md` top to bottom.
5. Set the threshold in Studio (higher-better metric -> min; lower-better ->
   max). Grade Golden passes; Qwen fails 3+ of 5 valid runs.
6. Upload INDIVIDUAL files (train.py, requirements.txt, README.md, helpers) —
   not a zip. Submit for review.

## Pulling reference docs into a Cursor chat
Type `@` then the filename: `@TASK_NOTES.md`, `@EDA_PLAYBOOK.md`,
`@PRE_SUBMISSION_CHECKLIST.md`, `@DEPENDENCY_REFERENCE.md`, `@WORKFLOW.md`,
`@SELF_REVIEW_PROMPTS.md`.
The `.cursor/rules/*.mdc` files load on their own — no need to @-mention them.

## Two reminders
- autoQC passing all green does NOT mean the solution is good. It only sees
  train.py + README.md and passes anything it cannot disprove. Leakage and weak
  models are caught by the self-review prompts, not autoQC.
- When leadership posts a rule change in Slack, edit the matching `.mdc` or
  reference file so Cursor never works from a stale rule.
