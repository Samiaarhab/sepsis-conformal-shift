# Contributions

> **To confirm before submission.** The ownership below is the work plan of Deliverable 1 (section 8),
> with the notebooks attached to each module. Correct it if the work was shared differently, fill in the
> oral presentation, and delete this box.

## Ownership matrix

| Module | Owner | Scope | Notebooks / files |
|---|---|---|---|
| M1 – Data pipeline | Samia Arhab | Loading, quality checks, EDA, patient-level splits, causal imputation, rolling features, leakage tests | `01_first_look`, `02_data_preparation`, `03_eda`, `07_features_6h` |
| M2 – Models & calibration | Meriam Boumediene | Logistic baseline, LightGBM, tuning with grouped CV, Platt recalibration | `04_baseline`, `06_baseline_checks`, `08_lightgbm` |
| M3 – Conformal under shift | Imane Bouna Moctar | Domain classifier, split / weighted / class-conditional / Mondrian conformal, coverage and set size | `09_conformal` |
| M4 – Statistical evaluation | Shared | Samia: shift diagnostics (KS tests, domain classifier AUROC). Meriam: patient bootstrap, paired tests + Holm. Imane: subgroup coverage audit (O5) | `05_evaluation`, `10_fairness_audit`, `sepsis_utils.py` |

## Governance files

| Member | PROMPT_LOG.md entry | AI_AUDIT.md entry |
|---|---|---|
| Samia Arhab | n° ... | n° ... |
| Meriam Boumediene | n° ... | n° ... |
| Imane Bouna Moctar | n° ... | n° ... |

## Oral presentation

| Part | Presenter |
|---|---|
| Problem, data and shift between hospitals | |
| Baseline and LightGBM (O2, O3) | |
| Conformal guarantee under shift (O4) and fairness audit (O5) | |
