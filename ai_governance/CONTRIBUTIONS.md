# Contributions

> **To confirm before submission.** The ownership below is the work plan of Deliverable 1 (section 8),
> with the notebooks attached to each module. Correct it if the work was shared differently, complete the
> work log and the workload table, and delete this box.

## Ownership matrix

Each owner must be able to explain, line by line, the notebooks of her module at the oral defence.

| Module | Owner | Scope | Notebooks / files |
|---|---|---|---|
| M1 – Data pipeline | Samia Arhab | Loading, quality checks, EDA, patient-level splits, causal imputation, rolling features, leakage tests | `01_first_look`, `02_data_preparation`, `03_eda`, `07_features_6h` |
| M2 – Models & calibration | Meriam Boumediene | Logistic baseline, LightGBM, tuning with grouped CV, Platt recalibration | `04_baseline`, `06_baseline_checks`, `08_lightgbm` |
| M3 – Conformal under shift | Imane Bouna Moctar | Domain classifier, split / weighted / class-conditional / Mondrian conformal, coverage and set size | `09_conformal` |
| M4 – Statistical evaluation | Shared | Samia: shift diagnostics (KS tests, domain classifier AUROC). Meriam: patient bootstrap, paired tests + Holm. Imane: subgroup coverage audit (O5) | `05_evaluation`, `10_fairness_audit`, `sepsis_utils.py` |
| Final deliverable | *to confirm* | Model selection, EBM, ensemble, PhysioNet benchmark, final conformal method | `11_model_selection`, `12_ebm`, `13_ensemble`, `14_benchmarks`, `15_final_conformal` |

## Work log

| Date | Who | What | AI assistance |
|---|---|---|---|
| 2026-11-23 | Meriam Boumediene | Environment and repository structure, data download, notebooks 01, 02 and 03 | Claude: step-by-step guidance, notebook 03 generated, observations drafted (PROMPT_LOG 1–2, AI_AUDIT 1–2) |
| 2026-11-24 | Meriam Boumediene | Notebook 04 (baseline): run, review against Deliverable 1, corrections; `PLAN_EVALUATION.md` for the team | Claude: notebook generated and explained cell by cell, critical review (PROMPT_LOG 3, AI_AUDIT 3) |
| 2026-11-25 | Meriam Boumediene | Notebook 05 (evaluation, local adaptations, model without hospital-specific columns), report of Deliverable 2 | Claude: notebook 05 and helper functions generated from the plan |
| 2026-11-26 | Meriam Boumediene | Processed data compressed (xz) and pushed, so the team can start from notebook 04 | Claude: compression commands |
| 2026-12-07 | Meriam Boumediene | Notebook 06 (checks of the frozen baseline), notebook 07 (6-hour features) | Claude: notebooks generated; first notebook 06 rejected (PROMPT_LOG 4, AI_AUDIT 4) |
| 2026-12-08 | Imane Bouna Moctar | Notebooks 08 (LightGBM), 09 (conformal), 10 (fairness audit), Deliverable 3 report, governance templates | *to fill* |
| 2026-12-09 | *to fill* | Notebooks 11 (model selection), 12 (EBM), 13 (ensemble), 14 (PhysioNet utility), 15 (final conformal method), run on 9 December | *to fill: who wrote the prompts, with which AI* |
| 2026-12-09 | Meriam Boumediene | Review of notebooks 08–15 before the oral: exploratory claims marked in 09, 10 and the README; observations of 11–15 written from their outputs; governance files completed; notebook 07 completed | Claude: review against the protocol, observations drafted (PROMPT_LOG 4) |
| *to fill* | Samia Arhab | *to fill* | *to fill* |

## Governance files

| Member | PROMPT_LOG.md entry | AI_AUDIT.md entries |
|---|---|---|
| Samia Arhab | n° 5 (to write) | n° 6 (draft, to confirm) |
| Meriam Boumediene | n° 1, 2, 3, 4 | n° 1, 2, 3, 4 |
| Imane Bouna Moctar | n° 6 (to write) | n° 7, 8, 10 (drafts, to confirm) |

Entries 5 (DeLong), 9 (reference with a wrong venue), 11 (selection rule, notebook 15) and 12 (early
stopping, notebooks 11–12) of AI_AUDIT.md go to whoever caught them.

## Oral presentation

| Part | Presenter |
|---|---|
| Problem, data, pipeline without leakage, conclusion | Samia Arhab |
| Baseline, LightGBM and the drop between hospitals (O2, O3) | Meriam Boumediene |
| Conformal guarantee under shift (O4) and fairness audit (O5) | Imane Bouna Moctar |

## Workload balance *(to fill at the end of the project)*

| Member | Main tasks | Approx. hours |
|---|---|---|
| Samia Arhab | | |
| Meriam Boumediene | | |
| Imane Bouna Moctar | | |
