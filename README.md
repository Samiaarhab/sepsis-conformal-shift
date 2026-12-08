# sepsis-conformal-shift

**Knowing When Not to Know — Shift-Robust Early Warning of Sepsis with Conformal Guarantees Across Hospitals**

ESILV A4 Machine Learning project · Samia Arhab, Meriam Boumediene, Imane Bouna Moctar

We predict, from hourly ICU records, whether a patient will develop sepsis within the next 6 hours, and
ask whether a guarantee on the prediction ("wrong at most 1 time in 10") still holds in a hospital the
model has never seen. Data: the two hospitals (A and B) of the PhysioNet/CinC Challenge 2019.

## Data

PhysioNet/CinC Challenge 2019 v1.0.0 (open access, CC BY 4.0), not stored in git.
Download it from the project folder, with the `sepsis` environment active:

```
pip install awscli
aws s3 sync --no-sign-request s3://physionet-open/challenge-2019/1.0.0/training/ data\raw\training\
```

Expected: 20 336 files in `data/raw/training/training_setA` and 20 000 in `training_setB`.
See [`data/README.md`](data/README.md) for the processed files.

## Setup and run

```
conda create -n sepsis python=3.13
conda activate sepsis
pip install -r requirements.txt
```

Run the notebooks **in order**, each with *Restart Kernel and Run All* (the later ones read the files
written by the earlier ones):

| # | Notebook | What it does | Run time* |
|---|---|---|---|
| ✅ 01 | `01_first_look` | One patient, to understand the format | — |
| ✅ 02 | `02_data_preparation` | Loads the 40 336 files, quality checks, patient-level split, baseline features, leakage test | — |
| ✅ 03 | `03_eda` | Imbalance, missing values, outliers, correlations, shift between A and B | — |
| ✅ 04 | `04_baseline` | Majority class, qSOFA rule, tuned logistic regression + Platt | about 2 min |
| ✅ 05 | `05_evaluation` | Baseline on A-test and B, patient bootstrap, both directions | — |
| ✅ 06 | `06_baseline_checks` | Wider grid for C; hours after sepsis onset | a few minutes |
| ✅ 07 | `07_features_6h` | Features over the last 6 hours + leakage test | under 1 min |
| ✅ 08 | `08_lightgbm` | LightGBM vs baseline (O2), internal vs external (O3), both directions | about 20 min |
| ✅ 09 | `09_conformal` | Conformal prediction under shift: split, weighted, class-conditional, local (O4) | about 5 min |
| ✅ 10 | `10_fairness_audit` | Coverage per age, sex and number of tests; Mondrian fix (O5) | about 5 min |

\* on a 2-core machine with 8 GB of RAM. Shared functions are in `notebooks/sepsis_utils.py`: after
changing it, restart the kernel before running again.

## Main results so far

| | Trained on A: A-test → B | Trained on B: B-test → A |
|---|---|---|
| Logistic baseline, AUROC | 0.797 → 0.733 | 0.784 → 0.700 |
| **LightGBM**, AUROC | **0.826 → 0.810** | **0.862 → 0.771** |
| Logistic baseline, AUPRC | 0.097 → 0.059 | 0.089 → 0.057 |
| **LightGBM**, AUPRC | **0.119 → 0.076** | **0.145 → 0.083** |

- **O2 met:** LightGBM beats the baseline on A-test, AUPRC 0.119 vs 0.097 (+0.022 [0.008, 0.043], Holm p = 0.008).
- **O3:** LightGBM loses almost no ranking from A to B (ΔAUROC 0.016, not significant), but still loses from B to A (ΔAUROC 0.091).
- **O4:** plain (marginal) conformal covers 0 % of the septic hours, so coverage is checked per label.
  Class-conditional conformal holds inside each hospital, not in the other one. For A → B, weighting the
  calibration hours by the density ratio of the **risk score** brings both coverages to 0.91 without any
  label of B; for B → A, only local calibration with labelled patients of A works.
- **O5:** age and sex are fine; the number of lab tests done so far is the subgroup variable that breaks
  coverage (non-septic hours with many tests: 0.73 on A-test). Mondrian conformal by number of tests fixes it
  inside the hospital and for A → B.

Details, figures and tables: `report/` (figures in `report/figures/`, numbers in `report/tables/`).

## Repository

```
├── requirements.txt          pinned versions
├── notebooks/                01 to 10 + sepsis_utils.py (relative paths)
├── report/                   deliverable PDFs, figures/, tables/
├── ai_governance/            CONTRIBUTIONS.md, PROMPT_LOG.md, AI_AUDIT.md
├── data/                     README only in git (see data/README.md)
└── PLAN_EVALUATION.md        working notes for notebook 05 (Deliverable 2)
```

## Before pushing

- *Restart* + *Run All*, no error, same numbers.
- `git status` shows no `.pkl`, `.joblib`, `.csv` or `.psv` from `data/` (except `patients_splits.csv` and the `.xz` files).
- Open the `.md` files in VS Code, not in Notepad (it adds `\` characters).
