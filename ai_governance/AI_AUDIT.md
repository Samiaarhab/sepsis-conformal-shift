# AI audit

Concrete flaws found in AI outputs during the project, and how they were fixed.
Course rules: at least 4 entries, at least 1 per member. *Claiming the AI made zero errors scores 0/5.*

> **To do before submission.** Entries 1 to 4 are complete (Meriam). Entries 5 to 12 are errors that really
> happened in the project, with the evidence that is in the repository, but they are still *DRAFT*: the
> member who caught each one puts her name, rewrites it in her own words and removes the *DRAFT* label.
> Samia and Imane need at least one entry each. Delete this box once done.

---

## Entry template

| Field | Content |
|---|---|
| **Author** | Name of the member who caught the error |
| **Date / notebook** | |
| **What we asked** | Short summary of the prompt (full text in PROMPT_LOG.md if it is one of the logged prompts) |
| **What the AI produced** | The output, or the part of it that was wrong |
| **Why it was wrong** | The methodological problem (leakage, wrong statistic, invented fact, ...) |
| **How we caught it** | The check, test or reading that revealed it |
| **Fix** | What we changed, and where it is in the repo |

---

## 1. Commands for the wrong terminal

| Field | Content |
|---|---|
| **Author** | Meriam Boumediene |
| **Date / notebook** | 23 November 2026, setup of the repository |
| **What we asked** | Create the folders and files of the repository and keep `data/` out of git (PROMPT_LOG 1). |
| **What the AI produced** | `mkdir data\raw, notebooks, ...`, `New-Item ...`, `Add-Content .gitignore "data/"`. |
| **Why it was wrong** | These are PowerShell commands; our terminal was the Anaconda Prompt (cmd), where `New-Item` and `Add-Content` do not exist. The governance files were not created and `data/` was **not** added to `.gitignore`: the next `git add -A` after the download would have sent 40 336 data files to GitHub. The AI assumed the terminal instead of checking it. |
| **How we caught it** | `git status` listed neither the new files nor a modified `.gitignore`. |
| **Fix** | cmd equivalents (`echo # Title> file`, `echo data/>> .gitignore`); checked with `git status` and on a fresh clone. |

## 2. An expensive step re-run at every execution

| Field | Content |
|---|---|
| **Author** | Meriam Boumediene |
| **Date / notebook** | 23 November 2026, notebook 02 |
| **What we asked** | Load all patients and build the hourly table (PROMPT_LOG 2). |
| **What the AI produced** | A cell that reads the 40 336 patient files and stacks them, with the saving in a separate cell. |
| **Why it was wrong** | Every "Run all" re-read all the files (about 10 minutes) for a result that never changes; interrupting it left an error in the outputs, and every member would pay the 10 minutes at each run. No caching of an expensive, deterministic step. |
| **How we caught it** | An accidental "Run all". |
| **Fix** | The cell first reads `data/processed/hourly.pkl` if it exists, otherwise reads the raw files once and saves them. Restart + Run all now takes about a minute and gives the same numbers (1 552 210 rows, 40 336 patients, same split sizes). |

## 3. Calibration measured with equal-width bins

| Field | Content |
|---|---|
| **Author** | Meriam Boumediene |
| **Date / notebook** | 24 November 2026, notebook 04 |
| **What we asked** | A critical review of the baseline results against Deliverable 1 (PROMPT_LOG 3). |
| **What the AI produced** | ECE and reliability diagram with 10 bins of equal width (0–10 %, 10–20 %, ...), the default of scikit-learn's `calibration_curve`. |
| **Why it was wrong** | 97.6 % of the predicted risks are below 10 %: almost every hour falls in the first bin, the other bins are nearly empty, and the ECE says nothing about the high-risk hours, the ones that raise alerts. |
| **How we caught it** | The number of hours per bin, shown during the review: 154 078 hours in the first bin and 17 in the last. |
| **Fix** | 10 bins with the same number of hours (`strategy="quantile"` in `calibration_bins`, `reliability_table`, `expected_calibration_error` of `sepsis_utils.py`); both views kept in notebook 04. ECE 0.0016; mean predicted risk 2.18 % for 2.17 % observed. |

## 4. The frozen baseline retrained

| Field | Content |
|---|---|
| **Author** | Meriam Boumediene |
| **Date / notebook** | 7 December 2026, notebook 06 (first version) |
| **What we asked** | Apply the two corrections asked after Deliverable 2: label 6 hours before sepsis, values 1e-4 and 1e-5 of C (PROMPT_LOG 4). |
| **What the AI produced** | A notebook 06 that **retrained** the logistic regression with these changes and overwrote `baseline_logistic.joblib`. |
| **Why it was wrong** | The baseline was delivered with Deliverable 2 and the course rule is that it is not modified afterwards. Retraining it after its test results were seen in notebook 05 would also have changed the reference that LightGBM must beat. The AI treated the corrections as changes to the model without asking how the course handles a delivered baseline. |
| **How we caught it** | Before running it, we compared it with what the teacher had said ("once the baseline is done, we do not modify it"). |
| **Fix** | Notebook 06 rebuilt as **checks only**: the wider grid of C is evaluated by cross-validation on A-train without saving anything (same choice: C = 0.001, CV AUPRC 0.0929), and the hours after sepsis onset are removed at evaluation time (`early_warning_rows`), not in the training label. Notebook 06 only reads `baseline_logistic.joblib`. |

## 5. DRAFT — A test that assumes independent hours (DeLong)

| Field | Content |
|---|---|
| **Author** | *to fill* |
| **Date / notebook** | Deliverable 1, section 7; fixed in notebook 05 |
| **What the AI produced** | An evaluation plan comparing models with the DeLong test on the AUROC. |
| **Why it was wrong** | DeLong assumes independent observations. Our rows are patient-hours: the hours of one patient are strongly correlated, so DeLong would give intervals and p-values that are too small. |
| **How we caught it** | While writing the patient-level bootstrap for the confidence intervals, we checked the assumptions of each test of the plan. |
| **Fix** | Replaced by a paired patient-level bootstrap with Holm correction (`bootstrap_p_value`, `holm` in `sepsis_utils.py`, notebook 05). Listed as a change in Deliverable 2, section 8. |

## 6. DRAFT — Notebook 02 ran out of memory at the first run

| Field | Content |
|---|---|
| **Author** | *to fill* |
| **Date / notebook** | Notebook 02 |
| **What the AI produced** | *to complete: the code that loaded the 40 336 files and what exactly used too much memory* |
| **Why it was wrong** | *to complete* |
| **How we caught it** | The kernel died at the first "Run All". |
| **Fix** | *to complete* |

## 7. DRAFT — Marginal conformal coverage is meaningless with 2 % of septic hours

| Field | Content |
|---|---|
| **Author** | *to fill* |
| **Date / notebook** | Deliverable 1, section 5; found in notebook 09 |
| **What the AI produced** | A conformal plan with a single threshold learned on all calibration hours (split conformal, marginal coverage at 0.90). |
| **Why it was wrong** | With 2 % septic hours, 90 % coverage is reached by covering the non-septic hours only: the threshold is set by them, and a septic hour almost never gets the label 1 in its set. The guarantee holds and is useless for the patients who matter. |
| **How we caught it** | Notebook 09, section 1: on A-test, coverage was 0.889 overall but **0.000** on the septic hours (a label 1 needed a risk above 0.95). |
| **Fix** | Class-conditional (Mondrian by label) conformal, with coverage reported separately for septic and non-septic hours (notebooks 09 and 10). |

## 8. DRAFT — The LightGBM notebook was killed for lack of memory

| Field | Content |
|---|---|
| **Author** | *to fill (whoever ran notebook 08 with the AI)* |
| **Date / notebook** | Notebook 08, first run |
| **What the AI produced** | A notebook that loaded `features_6h.pkl` (1.5 million rows × 112 columns) in float64 and made several copies of it. |
| **Why it was wrong** | It used more than the memory available, and the kernel was killed without a Python error. |
| **How we caught it** | The run stopped with no output; the system log showed the process killed for memory. |
| **Fix** | The float columns are converted to float32 just after loading (notebooks 08 and 09), which halves the memory; large tables are deleted as soon as they are not needed. |

## 9. DRAFT — Wrong venue in a reference

| Field | Content |
|---|---|
| **Author** | *to fill* |
| **Date / notebook** | Deliverable 1, reference [5] |
| **What the AI produced** | "Missingness-Aware Conformal Prediction Under Cross-Hospital Distribution Shift. *ICML 2026*. arXiv 2609.30781." |
| **Why it was wrong** | The paper exists (You, Ou, Shi, Dai), but it is an arXiv preprint posted in September 2026, not an ICML 2026 paper. An AI-generated reference must be checked on the source. |
| **How we caught it** | Opening the arXiv page. |
| **Fix** | Reference corrected to "You L., Ou D., Shi H., Dai S. (2026). arXiv:2609.30781 (preprint)." in the Deliverable 3 report. |

## 10. DRAFT — A domain classifier that detected the recording format, not the patients

| Field | Content |
|---|---|
| **Author** | *to fill* |
| **Date / notebook** | Notebook 09, section 2 (first version) |
| **What the AI produced** | A domain classifier (hospital A vs B) on "physiology only" inputs, including the raw age. |
| **Why it was wrong** | Hospital A records the age with decimals (99 % of the values), hospital B in whole years (0 %). The classifier reached an AUROC of 0.998 from age alone: it measured a recording artefact, not a difference between the patients, and the weights built on it were meaningless. |
| **How we caught it** | An AUROC of 0.998 with vital signs only was not plausible; checking the share of values with decimals per hospital showed the age. |
| **Fix** | Age rounded down to whole years before the domain classifier (AUROC 0.976 after the fix); the precision table is kept in notebook 09 as evidence. |

## 11. DRAFT — A selection rule that validated itself

| Field | Content |
|---|---|
| **Author** | *to fill* |
| **Date / notebook** | Notebook 15, section 2 |
| **What the AI produced** | A rule, fixed before looking at the results, to choose the final conformal method without labels of the new hospital: estimate the coverage in the new hospital by weighting the held-out calibration hours with the density ratio of the risk, and keep the method closest to 0.90. |
| **Why it was wrong** | The rule is circular: it estimates coverage with the same weights that the weighted methods use, so it cannot see their error, and it assumes that a risk means the same thing in both hospitals, which is false for B → A. It chose "weights + Mondrian" in both directions. |
| **How we caught it** | The fresh check planned in the same notebook, on the calibration patients of the new hospital: the chosen method covers only 0.875 of the non-septic hours in B and 0.756 of the septic hours in A. |
| **Fix** | The rule's choice is reported as a failure; the four candidates are all shown on the fresh patients, and the conclusion states that choosing among them after this check is a selection (notebook 15, observations). |

## 12. DRAFT — Early stopping that holds out hours, not patients

| Field | Content |
|---|---|
| **Author** | *to fill* |
| **Date / notebook** | Notebooks 11 (histogram gradient boosting) and 12 (EBM) |
| **What the AI produced** | Models with their default early stopping, which sets aside a random share of the *rows* to decide when to stop. |
| **Why it was wrong** | Our rows are patient-hours: the held-out hours of a patient sit next to his other hours used for fitting, so the stopping point is chosen on near-copies of the training rows (a leak inside the training set). |
| **How we caught it** | The gap between the AUPRC on the fitting folds and on the left-out folds (`return_train_score=True`, notebook 11): 0.69 vs 0.10 for histogram gradient boosting once its row-level early stopping is off. |
| **Fix** | EBM: bags built by patient (`patient_bags`, checked: no patient on both sides). Histogram gradient boosting: early stopping switched off and the number of trees fixed; its overfitting is reported in notebook 11 and it is not kept. |
