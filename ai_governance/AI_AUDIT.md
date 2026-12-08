# AI audit

Concrete flaws found in AI outputs during the project, and how they were fixed.
Course rules: at least 4 entries, at least 1 per member. *Claiming the AI made zero errors scores 0/5.*

> **To do before submission.** The entries marked *DRAFT* below are errors that really happened in the
> project, with the evidence that is in the repository. Each member picks the one she caught (or replaces
> it with her own), **rewrites it in her own words** and puts her name. Delete this box and every
> *DRAFT* label once done.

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

## 1. DRAFT — A test that assumes independent hours (DeLong)

| Field | Content |
|---|---|
| **Author** | *to fill* |
| **Date / notebook** | Deliverable 1, section 7; fixed in notebook 05 |
| **What the AI produced** | An evaluation plan comparing models with the DeLong test on the AUROC. |
| **Why it was wrong** | DeLong assumes independent observations. Our rows are patient-hours: the hours of one patient are strongly correlated, so DeLong would give intervals and p-values that are too small. |
| **How we caught it** | While writing the patient-level bootstrap for the confidence intervals, we checked the assumptions of each test of the plan. |
| **Fix** | Replaced by a paired patient-level bootstrap with Holm correction (`bootstrap_p_value`, `holm` in `sepsis_utils.py`, notebook 05). Listed as a change in Deliverable 2, section 8. |

## 2. DRAFT — Calibration measured with equal-width bins

| Field | Content |
|---|---|
| **Author** | *to fill* |
| **Date / notebook** | Notebook 04 |
| **What the AI produced** | ECE and reliability diagram with 10 bins of equal width (0–10 %, 10–20 %, ...). |
| **Why it was wrong** | 97.6 % of the predicted risks are below 10 %: almost every hour falls in the first bin, the other bins are nearly empty, and the ECE says almost nothing. |
| **How we caught it** | The reliability table showed 154 078 hours in the first bin and 17 in the last. |
| **Fix** | Bins with the same number of hours (`calibration_bins(strategy="quantile")` in `sepsis_utils.py`); both views kept in notebook 04 to show the difference. |

## 3. DRAFT — Notebook 02 ran out of memory at the first run

| Field | Content |
|---|---|
| **Author** | *to fill* |
| **Date / notebook** | Notebook 02 |
| **What the AI produced** | *to complete: the code that loaded the 40 336 files and what exactly used too much memory* |
| **Why it was wrong** | |
| **How we caught it** | The kernel died at the first "Run All". |
| **Fix** | |

## 4. DRAFT — Marginal conformal coverage is meaningless with 2 % of septic hours

| Field | Content |
|---|---|
| **Author** | *to fill* |
| **Date / notebook** | Deliverable 1, section 5; found in notebook 09 |
| **What the AI produced** | A conformal plan with a single threshold learned on all calibration hours (split conformal, marginal coverage at 0.90). |
| **Why it was wrong** | With 2 % septic hours, 90 % coverage is reached by covering the non-septic hours only: the threshold is set by them, and a septic hour almost never gets the label 1 in its set. The guarantee holds and is useless for the patients who matter. |
| **How we caught it** | Notebook 09, section 1: on A-test, coverage was 0.889 overall but **0.000** on the septic hours (a label 1 needed a risk above 0.95). |
| **Fix** | Class-conditional (Mondrian by label) conformal, with coverage reported separately for septic and non-septic hours (notebooks 09 and 10). |

## 5. DRAFT — The LightGBM notebook was killed for lack of memory

| Field | Content |
|---|---|
| **Author** | *to fill (whoever ran notebook 08 with the AI)* |
| **Date / notebook** | Notebook 08, first run |
| **What the AI produced** | A notebook that loaded `features_6h.pkl` (1.5 million rows × 112 columns) in float64 and made several copies of it. |
| **Why it was wrong** | It used more than the memory available, and the kernel was killed without a Python error. |
| **How we caught it** | The run stopped with no output; the system log showed the process killed for memory. |
| **Fix** | The float columns are converted to float32 just after loading (notebooks 08 and 09), which halves the memory; large tables are deleted as soon as they are not needed. |

## 6. DRAFT — Wrong venue in a reference

| Field | Content |
|---|---|
| **Author** | *to fill* |
| **Date / notebook** | Deliverable 1, reference [5] |
| **What the AI produced** | "Missingness-Aware Conformal Prediction Under Cross-Hospital Distribution Shift. *ICML 2026*. arXiv 2609.30781." |
| **Why it was wrong** | The paper exists (You, Ou, Shi, Dai), but it is an arXiv preprint posted in September 2026, not an ICML 2026 paper. An AI-generated reference must be checked on the source. |
| **How we caught it** | Opening the arXiv page. |
| **Fix** | Reference corrected to "You L., Ou D., Shi H., Dai S. (2026). arXiv:2609.30781 (preprint)." in the final report. |

## 7. DRAFT — A domain classifier that detected the recording format, not the patients

| Field | Content |
|---|---|
| **Author** | *to fill* |
| **Date / notebook** | Notebook 09, section 2 (first version) |
| **What the AI produced** | A domain classifier (hospital A vs B) on "physiology only" inputs, including the raw age. |
| **Why it was wrong** | Hospital A records the age with decimals (99 % of the values), hospital B in whole years (0 %). The classifier reached an AUROC of 0.998 from age alone: it measured a recording artefact, not a difference between the patients, and the weights built on it were meaningless. |
| **How we caught it** | An AUROC of 0.998 with vital signs only was not plausible; checking the share of values with decimals per hospital showed the age. |
| **Fix** | Age rounded down to whole years before the domain classifier (AUROC 0.976 after the fix); the precision table is kept in notebook 09 as evidence. |
