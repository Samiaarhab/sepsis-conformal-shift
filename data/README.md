# Data

PhysioNet/CinC Challenge 2019, v1.0.0 — open access, CC BY 4.0
https://physionet.org/content/challenge-2019/1.0.0/

The raw data files are **not** stored in git (see `.gitignore`). Each team member downloads them once,
from the project folder, with the `sepsis` environment active:

```
pip install awscli
aws s3 sync --no-sign-request s3://physionet-open/challenge-2019/1.0.0/training/ data\raw\training\
```

Expected structure:

```
data/raw/training/
├── training_setA/   hospital A, 20 336 files (p000001.psv, ...)
└── training_setB/   hospital B, 20 000 files (p100001.psv, ...)
```

Each .psv file is one ICU patient: one row per hour, 41 columns separated by "|"
(8 vital signs, 26 laboratory values, 6 demographic/administrative variables, SepsisLabel).

## Processed files (`data/processed/`)

Built by the notebooks; only the split file and two compressed tables are in git.

| File | Built by | Content | In git |
|---|---|---|---|
| `hourly.pkl` | 02 | one row per patient-hour, raw values | as `hourly.pkl.xz` |
| `patients_splits.csv` | 02 | each patient and his set: train, calib or test | yes |
| `features_baseline.pkl` | 02 | last observed values + "never measured" indicators | as `features_baseline.pkl.xz` |
| `baseline_logistic.joblib` | 04 | logistic baseline + Platt correction + input columns | no |
| `features_6h.pkl` | 07 | baseline inputs + features over the last 6 hours (1.4 GB) | no |
| `lightgbm_A.joblib`, `lightgbm_B.joblib`, `baseline_logistic_B.joblib` | 08 | models trained on A and on B | no |
| `scores_lightgbm.pkl` | 08 | risk of every hour given by the two LightGBM models | no |
| `domain_classifier.pkl` | 09 | P(hospital \| inputs) of every hour, used for the weights | no |

To start from the compressed tables instead of running notebook 02: `xz -dk data/processed/*.xz`
(or 7-Zip on Windows), then run the notebooks from 04 on.
