"""Small helpers shared by the notebooks (04 to 15).

They live in a .py file, not in a notebook, so that the model saved in notebook 04
can be loaded again in notebook 05 (loading a saved model needs the code of its steps).
"""
import warnings

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin


class QuantileClipper(BaseEstimator, TransformerMixin):
    """Clip each column to its [lower, upper] percentiles.

    The limits are learned in fit(), i.e. on the training rows only (inside the Pipeline,
    so also inside each cross-validation fold). Columns that only contain 0 and 1 (the
    "never measured" indicators) are not clipped: clipping a rare indicator at its 99.5th
    percentile would turn it into a column of zeros. Missing values stay missing: the
    imputer is the next step of the Pipeline.
    """

    def __init__(self, lower=0.5, upper=99.5):
        self.lower = lower
        self.upper = upper

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)  # a column with no value at all
            self.low_ = np.nanpercentile(X, self.lower, axis=0)
            self.high_ = np.nanpercentile(X, self.upper, axis=0)
        self.binary_ = np.all(np.isnan(X) | (X == 0) | (X == 1), axis=0)
        self.n_features_in_ = X.shape[1]
        return self

    def transform(self, X):
        X = np.array(X, dtype=float)  # a copy: the input table is not modified
        clip = ~self.binary_
        X[:, clip] = np.clip(X[:, clip], self.low_[clip], self.high_[clip])
        return X


def qsofa_score(df):
    """qSOFA-style score from the last observed values: 1 point if Resp >= 22 breaths/min,
    1 point if SBP <= 100 mmHg. The third qSOFA criterion (altered mentation) is not in the
    data. A missing value counts as "criterion not met"."""
    return (df["Resp"] >= 22).astype(int) + (df["SBP"] <= 100).astype(int)


def logit(p, eps=1e-6):
    """log(p / (1 - p)), with p kept away from 0 and 1."""
    p = np.clip(np.asarray(p, dtype=float), eps, 1 - eps)
    return np.log(p / (1 - p))


def calibration_bins(p, n_bins=10, strategy="quantile"):
    """Bin number (0 to n_bins - 1) of each predicted risk.

    - "quantile" (default): equal-count bins, each holds about the same number of hours.
      Needed here because almost all predicted risks are small: with equal-width bins,
      nearly every hour falls in the first bin (0-10 %) and the other bins are almost empty.
    - "uniform": equal-width bins of predicted risk (0-10 %, 10-20 %, ...).
    """
    p = np.asarray(p, dtype=float)
    if strategy == "uniform":
        return np.minimum((p * n_bins).astype(int), n_bins - 1)
    inner_edges = np.quantile(p, np.linspace(0, 1, n_bins + 1))[1:-1]
    return np.searchsorted(inner_edges, p, side="right")


def expected_calibration_error(y, p, n_bins=10, strategy="quantile"):
    """ECE: gap between predicted risk and observed frequency in each bin, averaged over the
    bins and weighted by the share of hours in each bin. 0 = perfectly calibrated."""
    y, p = np.asarray(y, dtype=float), np.asarray(p, dtype=float)
    bins = calibration_bins(p, n_bins, strategy)
    ece = 0.0
    for b in np.unique(bins):
        in_bin = bins == b
        ece += in_bin.mean() * abs(y[in_bin].mean() - p[in_bin].mean())
    return ece


def reliability_table(y, p, n_bins=10, strategy="quantile"):
    """Per bin of predicted risk: number of hours, mean predicted risk, observed share of sepsis."""
    y, p = np.asarray(y, dtype=float), np.asarray(p, dtype=float)
    df = pd.DataFrame({"bin": calibration_bins(p, n_bins, strategy), "y": y, "p": p})
    return (df.groupby("bin")
              .agg(n_hours=("y", "size"), mean_predicted=("p", "mean"), observed=("y", "mean"))
              .reset_index())


def predict_risk(bundle, X):
    """Risk predicted by the saved baseline: raw logistic probability and Platt-recalibrated one."""
    p_raw = bundle["pipeline"].predict_proba(X[bundle["features"]])[:, 1]
    p_cal = bundle["platt"].predict_proba(logit(p_raw).reshape(-1, 1))[:, 1]
    return p_raw, p_cal


# --------------------------------------------------------------------------- evaluation (notebook 05)

class FastMetrics:
    """AUPRC, AUROC, Brier and ECE of one score vector, computed for many weight vectors.

    In a patient bootstrap, each row gets a weight = number of times its patient was drawn.
    Re-sorting 760 000 scores 1 000 times would be slow, so the sort is done once here; each
    call with new weights is then a few cumulative sums. With all weights equal to 1 the results
    equal scikit-learn's average_precision_score, roc_auc_score and brier_score_loss.
    """

    def __init__(self, y, score, is_probability=True, n_bins=10):
        self.y = np.asarray(y, dtype=float)
        self.score = np.asarray(score, dtype=float)
        self.order = np.argsort(-self.score, kind="mergesort")          # highest score first
        sorted_score = self.score[self.order]
        self.y_sorted = self.y[self.order]
        # last row of each group of tied scores (the curves only change between different scores)
        self.ends = np.r_[np.flatnonzero(np.diff(sorted_score) != 0), len(sorted_score) - 1]
        self.is_probability = is_probability
        self.n_bins = n_bins
        self.bins = calibration_bins(self.score, n_bins) if is_probability else None

    def compute(self, w=None, ranking=True, calibration=True):
        w = np.ones(len(self.y)) if w is None else np.asarray(w, dtype=float)
        out = {}
        if ranking:
            ws = w[self.order]
            tp = np.cumsum(ws * self.y_sorted)[self.ends]          # weighted true positives above each threshold
            fp = np.cumsum(ws * (1 - self.y_sorted))[self.ends]    # weighted false positives above each threshold
            recall, fpr = tp / tp[-1], fp / fp[-1]
            out["AUROC"] = np.trapezoid(np.r_[0, recall], np.r_[0, fpr])
            # precision at each threshold; 0 where no drawn row is above it (recall does not move there)
            precision = np.divide(tp, tp + fp, out=np.zeros_like(tp), where=(tp + fp) > 0)
            out["AUPRC"] = np.sum(np.diff(np.r_[0, recall]) * precision)
            out["prevalence"] = np.sum(w * self.y) / np.sum(w)
            out["AUPRC_lift"] = out["AUPRC"] / out["prevalence"]   # how many times better than random
        if calibration and self.is_probability:
            out["Brier"] = np.sum(w * (self.score - self.y) ** 2) / np.sum(w)
            n_in_bin = np.bincount(self.bins, weights=w, minlength=self.n_bins)
            sum_y = np.bincount(self.bins, weights=w * self.y, minlength=self.n_bins)
            sum_p = np.bincount(self.bins, weights=w * self.score, minlength=self.n_bins)
            out["ECE"] = np.sum(np.abs(sum_y - sum_p)) / np.sum(n_in_bin)
        return out


def alert_metrics(y, score, threshold, w=None):
    """What happens if an alert is raised for every hour with score >= threshold.
    One row = one patient-hour, so 24 rows = one patient-day."""
    y = np.asarray(y).astype(bool)
    alert = np.asarray(score) >= threshold
    w = np.ones(len(y)) if w is None else np.asarray(w, dtype=float)
    tp, fp = np.sum(w * (alert & y)), np.sum(w * (alert & ~y))
    n_pos, n = np.sum(w * y), np.sum(w)
    return {
        "alert_rate": (tp + fp) / n,
        "sensitivity": tp / n_pos,
        "PPV": tp / (tp + fp) if tp + fp > 0 else np.nan,
        "false_alarms_per_patient_day": fp / (n / 24),
    }


def patient_bootstrap(patient_ids, compute, n_boot=1000, seed=42):
    """Call compute(w) on n_boot resamples of the patients (drawn with replacement).
    All hours of a drawn patient are kept: the weight of a row = number of times its patient
    was drawn. Returns one row per resample."""
    codes, uniques = pd.factorize(np.asarray(patient_ids))
    n = len(uniques)
    rng = np.random.default_rng(seed)
    rows = []
    for _ in range(n_boot):
        counts = np.bincount(rng.integers(0, n, n), minlength=n)
        rows.append(compute(counts[codes].astype(float)))
    return pd.DataFrame(rows)


def percentile_ci(replicates, level=0.95):
    """95 % percentile interval of each column of a table of bootstrap replicates."""
    a = (1 - level) / 2
    return replicates.quantile(a), replicates.quantile(1 - a)


def bootstrap_p_value(differences):
    """Two-sided p-value for 'the difference is 0', from bootstrap replicates of a difference.
    The +1 keeps it above 0: with 1 000 replicates the smallest possible value is about 0.002."""
    d = np.asarray(differences, dtype=float)
    return min(1.0, 2 * min(np.sum(d <= 0) + 1, np.sum(d >= 0) + 1) / (len(d) + 1))


def holm(p_values):
    """Holm correction for several tests: adjusted p-values, same order as the input."""
    p = np.asarray(p_values, dtype=float)
    order = np.argsort(p)
    adjusted = np.empty(len(p))
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (len(p) - rank) * p[i])
        adjusted[i] = min(running, 1.0)
    return adjusted


# --------------------------------------------------------------------------- early-warning label (notebook 06 onwards)

def sepsis_onset(df):
    """Estimated hour of sepsis onset (ICULOS) of each septic patient.

    PhysioNet sets SepsisLabel = 1 from 6 hours before onset to the end of the record, so for most
    septic patients onset = first positive hour + 6. When a patient is already positive at his first
    hour, the start of his 6-hour window is before admission and this rule does not work: we then use
    the end of the record, which comes 2 to 3 hours after onset for the other septic patients, and take
    onset = last hour - 3 (the earlier of the two, so that no hour after onset is kept).
    """
    pos = df[df["SepsisLabel"] == 1]
    first_pos = pos.groupby("patient_id")["ICULOS"].min()
    hours = df[df["patient_id"].isin(first_pos.index)].groupby("patient_id")["ICULOS"]
    first_hour, last_hour = hours.min(), hours.max()
    from_first_hour = first_pos == first_hour.reindex(first_pos.index)
    onset = (first_pos + 6).where(~from_first_hour, last_hour.reindex(first_pos.index) - 3)
    return pd.DataFrame({"onset_iculos": onset, "positive_from_first_hour": from_first_hour})


def early_warning_rows(df):
    """True for the rows kept in the early-warning task: every hour of the non-septic patients and,
    for septic patients, the hours before sepsis onset. The hours at or after onset are removed
    (not set to 0: the patient is septic then, but an alert would no longer be early)."""
    onset = df["patient_id"].map(sepsis_onset(df)["onset_iculos"])   # NaN for non-septic patients
    return ~(df["ICULOS"] >= onset)                                  # comparison with NaN is False -> kept


# --------------------------------------------------------------------------- conformal prediction (notebooks 09 and 10)
#
# With p = predicted risk of sepsis, the non-conformity score of a label y is s(x, y) = 1 - p(y | x):
# s(x, 1) = 1 - p and s(x, 0) = p. A label is put in the prediction set when its score is at most the
# threshold q learned on calibration hours. Possible sets: {0} (no sepsis), {1} (sepsis: alert),
# {0, 1} (the model does not know: defer to the clinician) and {} (empty).

def conformal_quantile(scores, alpha):
    """Split-conformal threshold: the ceil((n + 1)(1 - alpha))-th smallest of the n calibration scores.
    Infinite (every label kept) when that rank is above n, i.e. too few calibration scores for alpha."""
    s = np.sort(np.asarray(scores, dtype=float))
    k = int(np.ceil((len(s) + 1) * (1 - alpha) - 1e-9))   # - 1e-9: (n + 1)(1 - alpha) can be 9.000000001
    return s[k - 1] if k <= len(s) else np.inf


def weighted_conformal_quantile(cal_scores, cal_weights, test_weights, alpha):
    """Weighted split conformal (Tibshirani et al., 2019): one threshold per test point.

    Calibration score i gets the weight w(X_i); the test point gets its own weight w(x), placed on a
    score of +infinity. The threshold is the (1 - alpha) quantile of this weighted distribution. With all
    weights equal to 1 it gives exactly conformal_quantile. Multiplying all weights by the same number
    changes nothing, so w(x) = c(x) / (1 - c(x)) needs no correction for the sizes of the two samples.
    """
    order = np.argsort(np.asarray(cal_scores, dtype=float), kind="mergesort")
    s = np.asarray(cal_scores, dtype=float)[order]
    cum = np.cumsum(np.asarray(cal_weights, dtype=float)[order])
    target = (1 - alpha) * (cum[-1] + np.asarray(test_weights, dtype=float)) - 1e-9 * cum[-1]
    idx = np.searchsorted(cum, target, side="left")      # first calibration score reaching the target mass
    out = np.full(len(target), np.inf)
    ok = idx < len(s)
    out[ok] = s[idx[ok]]
    return out


def prediction_sets(p, q0, q1):
    """Which labels are in the set of each hour: 0 if p <= q0, 1 if 1 - p <= q1.
    q0 and q1 are numbers or one value per hour (weighted conformal). Returns two boolean arrays."""
    p = np.asarray(p, dtype=float)
    return p <= q0, (1 - p) <= q1


def set_metrics(y, has0, has1, w=None):
    """Coverage and content of the prediction sets, optionally weighted (patient bootstrap).
    coverage = share of hours whose true label is in the set; it is also given separately for the septic
    (y = 1) and the other hours. 'uncertain' = set {0, 1}, the model defers to the clinician."""
    y = np.asarray(y).astype(bool)
    w = np.ones(len(y)) if w is None else np.asarray(w, dtype=float)
    covered = np.where(y, has1, has0)
    size = has0.astype(int) + has1.astype(int)
    n, n_pos = w.sum(), (w * y).sum()
    share = lambda m: (w * m).sum() / n
    return {
        "coverage": share(covered),
        "coverage_septic": (w * (covered & y)).sum() / n_pos,
        "coverage_non_septic": (w * (covered & ~y)).sum() / (n - n_pos),
        "mean_set_size": (w * size).sum() / n,
        "share_{0}": share(has0 & ~has1),
        "share_{1}": share(has1 & ~has0),
        "share_{0,1} (uncertain)": share(has0 & has1),
        "share_empty": share(~has0 & ~has1),
    }


def effective_sample_size(w):
    """(sum w)^2 / sum w^2: how many equally weighted points the weighted calibration set is worth."""
    w = np.asarray(w, dtype=float)
    return w.sum() ** 2 / np.sum(w ** 2)


# --------------------------------------------------------------------------- Deliverable 4 (notebooks 11 to 15)

LABS = ["BaseExcess", "HCO3", "FiO2", "pH", "PaCO2", "SaO2", "AST", "BUN", "Alkalinephos", "Calcium", "Chloride",
        "Creatinine", "Bilirubin_direct", "Glucose", "Lactate", "Magnesium", "Phosphate", "Potassium",
        "Bilirubin_total", "TroponinI", "Hct", "Hgb", "PTT", "WBC", "Fibrinogen", "Platelets"]


def n_lab_tests(features):
    """Number of the 26 lab tests done at least once up to each hour (notebook 10), from the
    "never measured" indicators. Uses no label and only hours <= t."""
    return len(LABS) - features[[f"{v}_missing" for v in LABS]].sum(axis=1)


def tests_group(n_tests, cuts):
    """Subgroup 'few / middle / many tests' of notebook 10. cuts = the two cut points, computed on the
    A-train hours (thirds), without labels."""
    return np.digitize(np.asarray(n_tests, dtype=float), cuts, right=True)   # 0: <= cuts[0], 1: <= cuts[1], 2: above


def _hours_to_sepsis(patient_ids, labels):
    """For each hour: is the patient septic, and d = t - t_sepsis (t = hour index inside the patient,
    t_sepsis = first positive hour + 6, as in the official code). d is NaN for non-septic patients."""
    pid, y = np.asarray(patient_ids), np.asarray(labels).astype(int)
    t = pd.Series(pid).groupby(pid, sort=False).cumcount().to_numpy()
    pos_t = pd.Series(np.where(y == 1, t, np.nan)).groupby(pid, sort=False).transform("min").to_numpy()
    return ~np.isnan(pos_t), t - (pos_t + 6)


def physionet_utility_rows(patient_ids, labels, alerts):
    """Utility of each hour given yes/no alerts (rules in physionet_utility_per_patient)."""
    septic, d = _hours_to_sepsis(patient_ids, labels)
    alert = np.asarray(alerts).astype(bool)
    u = np.zeros(len(alert))
    early, late = septic & (d <= -6), septic & (d > -6) & (d <= 3)
    u[early & alert] = np.maximum(d[early & alert] / 6 + 2, -0.05)
    u[late & alert] = (3 - d[late & alert]) / 9
    u[late & ~alert] = -2 * (d[late & ~alert] + 6) / 9
    u[~septic & alert] = -0.05
    return u



def physionet_utility_per_patient(patient_ids, labels, alerts):
    """Clinical utility of the PhysioNet/CinC Challenge 2019, per patient.

    Same rules as compute_prediction_utility() in the official evaluate_sepsis_score.py
    (https://github.com/physionetchallenges/evaluation-2019), written with arrays instead of a loop over hours.
    Rows must be in time order inside each patient. With t_sepsis = first positive hour + 6 and d = t - t_sepsis:
    - septic patient, alert: max(d / 6 + 2, -0.05) if d <= -6 (best at 6 h before onset), (3 - d) / 9 if -6 < d <= 3;
    - septic patient, no alert: 0 if d <= -6, -2 (d + 6) / 9 if -6 < d <= 3 (missed sepsis costs up to -2);
    - non-septic patient: -0.05 per alert (false alarm), 0 otherwise; hours with d > 3 count 0.
    Returns a table with, per patient, the utility of the alerts, of the best possible alerts (alert from
    12 h before to 3 h after onset) and of no alert at all ('inaction').
    """
    pid = np.asarray(patient_ids)
    no_alert = np.zeros(len(pid), bool)
    septic, d = _hours_to_sepsis(pid, labels)
    best = septic & (d >= -12) & (d <= 3)
    out = pd.DataFrame({"pid": pid, "observed": physionet_utility_rows(pid, labels, alerts),
                        "best": physionet_utility_rows(pid, labels, best),
                        "inaction": physionet_utility_rows(pid, labels, no_alert)})
    return out.groupby("pid", sort=False).sum()


def normalized_utility(per_patient, w=None):
    """Normalized utility of the challenge: (observed - inaction) / (best - inaction), summed over patients.
    1 = perfect alerts, 0 = never raising an alert. w = bootstrap weight of each patient (optional)."""
    w = np.ones(len(per_patient)) if w is None else np.asarray(w, dtype=float)
    s = lambda c: np.sum(w * per_patient[c].to_numpy())
    return (s("observed") - s("inaction")) / (s("best") - s("inaction"))


def evaluate_models(patient_ids, y, scores, n_boot=1000, seed=42, probabilities=()):
    """AUROC, AUPRC, AUPRC / prevalence (and Brier, ECE for the names in `probabilities`) of several score
    vectors on the same hours, with 95 % patient-bootstrap intervals (same resamples for every model).
    scores = {model name: score of each hour}. Returns (table, bootstrap replicates)."""
    fm = {m: FastMetrics(y, s, is_probability=m in probabilities) for m, s in scores.items()}

    def compute(w=None):
        return {(m, k): v for m, f in fm.items() for k, v in f.compute(w, calibration=m in probabilities).items()
                if k != "prevalence"}

    point = pd.Series(compute())
    reps = patient_bootstrap(patient_ids, compute, n_boot=n_boot, seed=seed)
    low, high = percentile_ci(reps)
    table = pd.DataFrame({"estimate": point, "ci_low": low, "ci_high": high})
    table.index.names = ["model", "metric"]
    return table, reps


def paired_comparison(patient_ids, y, score_a, score_b, n_boot=1000, seed=42):
    """Model a - model b on the same hours: difference of AUPRC and AUROC, 95 % paired patient-bootstrap
    interval and two-sided bootstrap p-value (to be corrected with holm() over the family of tests)."""
    fa, fb = FastMetrics(y, score_a, is_probability=False), FastMetrics(y, score_b, is_probability=False)

    def diff(w=None):
        ra, rb = fa.compute(w, calibration=False), fb.compute(w, calibration=False)
        return {"AUPRC": ra["AUPRC"] - rb["AUPRC"], "AUROC": ra["AUROC"] - rb["AUROC"]}

    point = diff()
    reps = patient_bootstrap(patient_ids, diff, n_boot=n_boot, seed=seed)
    return [{"metric": m, "difference": point[m], "ci_low": reps[m].quantile(0.025),
             "ci_high": reps[m].quantile(0.975), "p_value": bootstrap_p_value(reps[m])} for m in point]


def format_ci(table, digits=3):
    """'estimate [low, high]' strings from a table with columns estimate, ci_low, ci_high."""
    return table.apply(lambda r: f"{r['estimate']:.{digits}f} [{r['ci_low']:.{digits}f}, {r['ci_high']:.{digits}f}]",
                       axis=1)


def utility_gain_per_hour(patient_ids, labels):
    """For threshold search: the utility gained by raising an alert at each hour (alert minus no alert), and the
    normaliser (best - inaction) of the set. The normalised utility of any set of alerts is then
    gain[alerts].sum() / normaliser, so all thresholds can be scored with one sort."""
    ones = np.ones(len(np.asarray(labels)), bool)
    with_alert = physionet_utility_rows(patient_ids, labels, ones)
    without = physionet_utility_rows(patient_ids, labels, ~ones)
    per_patient = physionet_utility_per_patient(patient_ids, labels, ~ones)
    return with_alert - without, per_patient["best"].sum() - per_patient["inaction"].sum()


def best_utility_threshold(score, gain, normaliser):
    """Threshold on the score that maximises the normalised utility (alert = score >= threshold)."""
    order = np.argsort(-np.asarray(score, dtype=float), kind="mergesort")
    s, cum = np.asarray(score, dtype=float)[order], np.cumsum(np.asarray(gain)[order])
    last_of_tie = np.r_[np.flatnonzero(np.diff(s) != 0), len(s) - 1]      # thresholds between distinct scores
    k = last_of_tie[np.argmax(cum[last_of_tie])]
    return s[k], cum[k] / normaliser
