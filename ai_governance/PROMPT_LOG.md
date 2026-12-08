# Prompt log

4 to 6 high-stakes interactions with an AI assistant, at least 1 per member. Each one shows how the
prompt **constrained** the AI: the data schema given, the assumptions stated, and the leakage guardrails
imposed. Copy the prompt as it was sent (shorten long pasted code with `[...]`).

> **To do before submission.** Each member writes at least one entry herself, from a prompt she really
> sent. Below, the template and a list of moments of the project where a logged prompt fits well.
> Delete this box once done.

---

## Entry template

### N. Title (notebook / step)

- **Author:**
- **Date:**
- **Goal:** what we needed from the AI.
- **Prompt (as sent):**

  ```
  ...
  ```

- **Constraints given to the AI:**
  - *Schema:* e.g. "one row = one patient-hour, columns patient_id, hospital, ICULOS, SepsisLabel, 40 variables"
  - *Assumptions:* e.g. "SepsisLabel = 1 from 6 h before onset to the end of the record"
  - *Leakage guardrails:* e.g. "split by patient only; anything learned (medians, limits, scaling) must be fitted on the training patients inside a Pipeline; features may only use hours ≤ t"
- **What we kept, what we changed:** and why. If the output contained an error, link the AI_AUDIT.md entry.

---

## Moments of the project that make good entries

| Step | Notebook | Typical guardrail to show |
|---|---|---|
| Patient-level split and leakage test | 02 | split by patient, stratified; test that recomputes the features of a truncated stay |
| Clipping / imputation inside the Pipeline | 04 | nothing computed outside the Pipeline, i.e. outside the training folds |
| Patient bootstrap and paired comparison | 05 | resample patients, not hours; paired resamples for differences |
| Rolling 6-hour features | 07 | windows over hours ≤ t only; centred window as a negative control |
| LightGBM tuning | 08 | same folds as the baseline, test sets used once |
| Conformal methods under shift | 09 | thresholds learned on calibration patients only; coverage per label because of the 2 % prevalence; weights from a domain classifier trained on training patients |
| Subgroup audit | 10 | subgroup cut points computed without labels |
