# Prompt log

4 to 6 high-stakes interactions with an AI assistant, at least 1 per member. Each one shows how the
prompt **constrained** the AI: the data schema given, the assumptions stated, and the leakage guardrails
imposed. Copy the prompt as it was sent (shorten long pasted code with `[...]`). Our prompts were written
in French: entry 4 quotes them as sent; entries 1 to 3 give an English translation.

> **To do before submission.** Entries 5 (Samia) and 6 (Imane) are still to write, each from a prompt she
> really sent. Notebooks 11 to 15 were drafted with an AI: whoever wrote the prompts that produced them must
> log them here (entry 5 or 6), with the constraints given. Delete this box once done.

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

## 1. From a bare prompt to step-by-step prompting (setup, notebook 01)

- **Author:** Meriam Boumediene
- **Date:** 23 November 2026 · Claude
- **Goal:** start Deliverable 2: environment, repository structure, data download.
- **Prompt (bare, translated):**

  ```
  Here are the guidelines and our first deliverable; we now need deliverable 2. The repo is public,
  write the code, I handle the data, give us a good hierarchy for the repo.
  [attached: project guidelines, governance brief, Lab 4, our Deliverable 1]
  ```

  The AI returned a complete pipeline in one go (about 2 300 lines: a package, 5 scripts, 25 tests,
  drafts of the governance files). We rejected it: we could not explain it line by line, as the oral
  defence requires.
- **Prompt (constrained, translated):**

  ```
  Start over, you are going too fast: first show me how to create the environment with Anaconda,
  and rebuild the folder with the minimum.
  ```

- **Constraints given to the AI:**
  - *Schema:* only the folders required by the Moodle archive (`notebooks/`, `report/`, `ai_governance/`,
    `requirements.txt`); Windows with Anaconda.
  - *Assumptions:* one step at a time; for each step the AI states the expected output in advance, and we
    move on only when our output matches.
  - *Leakage guardrails / data:* the data are never stored in git.
- **What we kept, what we changed:** the conda environment with pinned versions, the folders and the AWS
  download command (`wget` does not exist on Windows). The commands were written for PowerShell while our
  terminal was the Anaconda Prompt (cmd): some files were not created and `data/` was not excluded from git
  (AI_AUDIT 1). We then asked to keep `data/` visible on GitHub with README files only (`.gitignore` rules
  `data/**`, `!data/**/`, `!data/**/README.md`).

## 2. Data preparation, leakage prevention and exploration (notebooks 02, 03)

- **Author:** Meriam Boumediene
- **Date:** 23 November 2026 · Claude
- **Goal:** build the patient-hour table, the train / calibration / test split and the baseline features
  without leakage, then describe the data and the differences between hospitals A and B.
- **Prompt (translated):**

  ```
  Generate this complete notebook, I will put it directly in the folder; simple comments and a
  title for each part.
  [then, after running it:] Here it is executed, fill in the missing observations.
  ```

- **Constraints given to the AI (from our Deliverable 1):**
  - *Schema:* one `.psv` file per patient, one row per hour, 40 variables + `SepsisLabel`, hospitals A and B
    in two folders.
  - *Assumptions:* KS tests on one value per patient (the test assumes independent observations, the hours
    of a patient are not); variables ranked by the KS statistic D, because with about 20 000 patients every
    p-value is tiny.
  - *Leakage guardrails:* split **patients**, not rows; features at hour t use hours ≤ t only; anything
    learned from data fitted on training patients only. Checks with expected values at every step: patients
    per hospital, gaps between hours, labels never going back from 1 to 0, each patient in one set only.
- **What we kept, what we changed:** we kept the logic: 60 / 20 / 20 split stratified on "ever septic"
  (seed 42), last observed value + "never measured" indicators, and a leakage test on 50 patients cut at a
  random hour, run also on a deliberately wrong version (`bfill`) to show that the test can fail (43 / 50).
  The loading cell re-read the 40 336 files at every "Run all"; we added a cache (AI_AUDIT 2). Median
  imputation was left to the Pipeline of notebook 04.

## 3. Baseline models and a critical review against Deliverable 1 (notebook 04)

- **Author:** Meriam Boumediene
- **Date:** 24 November 2026 · Claude
- **Goal:** majority class, qSOFA-style rule and logistic regression trained on hospital A, with calibrated
  probabilities.
- **Prompt (verification, translated):**

  ```
  Summarise the baseline results. Did you follow what Deliverable 1 says, and are the results
  coherent? If not, what should change?
  [then:] Tell me the corrections to make and what I must test, explaining each time.
  ```

- **Constraints given to the AI:**
  - *Schema:* `features_baseline.pkl` (patient, hospital, label, 40 last-observed variables, 37 "never
    measured" indicators) and `patients_splits.csv`.
  - *Assumptions:* about 2 % positive hours, so the AUPRC is the tuning score; probabilities must be
    calibrated because they become alerts and conformal sets.
  - *Leakage guardrails:* fitted on A-train only; 5-fold cross-validation **grouped by patient**; clipping,
    median imputation and scaling inside the Pipeline; Platt correction on A-calib; A-test and B untouched.
- **What we kept, what we changed:** the review listed the deviations from Deliverable 1 with their reasons
  (no class weights, grouped cross-validation, clipping, Unit2 and EtCO2 removed, DeLong to be replaced
  because it assumes independent observations) and found that the calibration was measured with
  equal-width groups (AI_AUDIT 3). We measured it on 10 groups with the same number of hours and wrote the
  deviations in the notebook and in `PLAN_EVALUATION.md`. A-calib: logistic regression AUPRC 0.092, AUROC
  0.78 (majority class 0.022, qSOFA rule 0.025).

## 4. Deliverable 3: a frozen baseline, new features, and a review of the team's notebooks (notebooks 06, 07, review of 08–15)

- **Author:** Meriam Boumediene
- **Date:** 7 to 9 December 2026 · Claude
- **Goal:** apply the two corrections asked after Deliverable 2 without breaking the course rule, add the
  6-hour features, then check the notebooks 08–10 and the slides prepared by the team before the oral.
- **Prompts (as sent):**

  ```
  en fait je t'explique la prof a dit une fois la baseline fait on la modifie pas normalement la suite
  c'est ça , on a des eurreurs donc jsp comment faire : [Week 3 and Week 4 objectives of the course]
  ```

  ```
  ok on commence le 07, fais aussi une fiche qui explique chaque notebook stp
  ```

  ```
  verifie que tout est ok, juste j'ai l'impression que c'est trop complexe par rapport au lab qu'on a
  réalisé en cours tu me le confirme? est ce que c'est pcq on suit ce qui a été dit dans le deliverable 1
  ```

  ```
  est ce que tu peux rgd ce qui est push sur github https://github.com/Samiaarhab/sepsis-conformal-shift/tree/week3-lightgbm-conformal
  ```

  ```
  du coup là normalement il y a les bon notebook exécuté , verifie si c,'est ok   [executed notebooks 01–15 attached]
  ```

- **Constraints given to the AI:**
  - *Schema:* the processed files of notebooks 02, 04 and 07; the model of notebook 04 is reused, never
    retrained.
  - *Assumptions:* the hours after sepsis onset (39 % of the positive hours) are removed for evaluation only,
    not relabelled; conformal coverage must be read separately on septic hours (always answering "no
    sepsis" already gives 98 % coverage).
  - *Leakage guardrails:* the baseline is **frozen**, so the corrections become checks; new features tested
    by truncation with a deliberately wrong (centred-window) version; test sets used once; any method chosen
    after seeing a test set is reported as exploratory.
- **What we kept, what we changed:**
  - The first notebook 06 retrained the baseline: rejected and rebuilt as checks only (AI_AUDIT 4). The
    wider grid gives the same C (0.001, CV AUPRC 0.0929).
  - Notebook 07 kept; on the complexity question, the extra steps come from Deliverable 1, not from the lab.
  - The AI also drafted its own version of notebooks 08–11 and of a final report. The team kept instead the
    notebooks 08–10 and the Deliverable 3 report pushed by Imane; the parallel version was not used.
  - The review of the pushed notebooks confirmed the protocol (baseline only reloaded, same 5 folds, test
    sets used once, coverage per label) and found two claims stated too strongly: the risk-score weights
    (notebook 09) and Mondrian by number of tests (notebook 10) were chosen after seeing the external test
    results. Their observations and the README now call them exploratory. It also found that these
    governance files only held templates.
  - The executed notebooks 11–15 were received with empty observations: the AI drafted them from the outputs,
    and we checked every number against the outputs and the slides (one slide quoted B-test numbers as
    "fresh patients": to correct on the slide).

## 5. *(Samia Arhab — to write)*

Suggested moment: the patient-level split and the leakage test (notebook 02), or the KS shift analysis
(notebook 03). Use the template above.

## 6. *(Imane Bouna Moctar — to write)*

Suggested moment: the conformal methods under shift (notebook 09) or the subgroup audit (notebook 10). Use
the template above.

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
