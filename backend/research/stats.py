"""Binary classification metrics with bootstrap confidence intervals."""

from __future__ import annotations

from typing import Callable

import numpy as np
from sklearn.metrics import brier_score_loss, confusion_matrix, roc_auc_score

N_BOOTSTRAP = 2000


def binary_metrics(y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.5) -> dict:
    y_true = np.asarray(y_true, dtype=int)
    y_prob = np.asarray(y_prob, dtype=float)
    y_pred = (y_prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()

    def ratio(a, b):
        return float(a / b) if b else float("nan")

    sens, spec = ratio(tp, tp + fn), ratio(tn, tn + fp)
    return {
        "n": int(len(y_true)),
        "auc": float(roc_auc_score(y_true, y_prob)) if len(np.unique(y_true)) == 2 else float("nan"),
        "accuracy": ratio(tp + tn, len(y_true)),
        "balanced_accuracy": (sens + spec) / 2,
        "sensitivity": sens,
        "specificity": spec,
        "ppv": ratio(tp, tp + fp),
        "npv": ratio(tn, tn + fn),
        "f1": ratio(2 * tp, 2 * tp + fp + fn),
        "brier": float(brier_score_loss(y_true, y_prob)),
        "tp": int(tp), "tn": int(tn), "fp": int(fp), "fn": int(fn),
    }


def _bootstrap_indices(y_true: np.ndarray, n_boot: int, seed: int):
    """Stratified resampling so every replicate contains both classes."""
    rng = np.random.default_rng(seed)
    pos, neg = np.flatnonzero(y_true == 1), np.flatnonzero(y_true == 0)
    for _ in range(n_boot):
        yield np.concatenate([rng.choice(pos, len(pos)), rng.choice(neg, len(neg))])


def bootstrap_ci(
    y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.5,
    n_boot: int = N_BOOTSTRAP, seed: int = 0, alpha: float = 0.05,
) -> dict:
    """Percentile CIs for every metric in binary_metrics."""
    y_true = np.asarray(y_true, dtype=int)
    y_prob = np.asarray(y_prob, dtype=float)
    reps = [binary_metrics(y_true[i], y_prob[i], threshold) for i in _bootstrap_indices(y_true, n_boot, seed)]
    out = {}
    for key in ("auc", "accuracy", "balanced_accuracy", "sensitivity", "specificity", "ppv", "npv", "f1", "brier"):
        vals = np.array([r[key] for r in reps], dtype=float)
        vals = vals[~np.isnan(vals)]
        if not len(vals):  # undefined in every resample (e.g. PPV when no positive predictions)
            out[key] = [float("nan"), float("nan")]
            continue
        out[key] = [float(np.quantile(vals, alpha / 2)), float(np.quantile(vals, 1 - alpha / 2))]
    return out


def paired_bootstrap_difference(
    y_true: np.ndarray, prob_a: np.ndarray, prob_b: np.ndarray,
    metric: Callable[[np.ndarray, np.ndarray], float] = roc_auc_score,
    n_boot: int = N_BOOTSTRAP, seed: int = 0, alpha: float = 0.05,
) -> dict:
    """Difference metric(a) - metric(b) on the same cases, with CI and two-sided bootstrap p-value."""
    y_true = np.asarray(y_true, dtype=int)
    prob_a, prob_b = np.asarray(prob_a, dtype=float), np.asarray(prob_b, dtype=float)
    diffs = np.array([
        metric(y_true[i], prob_a[i]) - metric(y_true[i], prob_b[i])
        for i in _bootstrap_indices(y_true, n_boot, seed)
    ])
    observed = metric(y_true, prob_a) - metric(y_true, prob_b)
    p = 2 * min((diffs <= 0).mean(), (diffs >= 0).mean())
    return {
        "difference": float(observed),
        "ci": [float(np.quantile(diffs, alpha / 2)), float(np.quantile(diffs, 1 - alpha / 2))],
        "p_value": float(min(1.0, p)),
    }


def _logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def incremental_value_over(y_true: np.ndarray, base: np.ndarray, image_prob: np.ndarray) -> dict:
    """Does the image score add information beyond a baseline covariate (e.g. age)?

    Likelihood-ratio test of logistic models  y ~ base  vs  y ~ base + logit(image_prob),
    fitted on out-of-fold image predictions (so the image score is never in-sample).
    """
    from scipy.stats import chi2
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import log_loss

    y_true = np.asarray(y_true, dtype=int)
    x0 = (np.asarray(base, dtype=float) - np.mean(base)) / (np.std(base) or 1.0)
    x1 = _logit(image_prob)
    X0, X1 = x0[:, None], np.column_stack([x0, x1])
    m0 = LogisticRegression(penalty=None, max_iter=1000).fit(X0, y_true)
    m1 = LogisticRegression(penalty=None, max_iter=1000).fit(X1, y_true)
    n = len(y_true)
    ll0 = -log_loss(y_true, m0.predict_proba(X0)[:, 1], normalize=False)
    ll1 = -log_loss(y_true, m1.predict_proba(X1)[:, 1], normalize=False)
    stat = max(0.0, 2 * (ll1 - ll0))
    return {
        "n": n,
        "lr_statistic": float(stat),
        "df": 1,
        "p_value": float(chi2.sf(stat, 1)),
        "image_coefficient": float(m1.coef_[0][1]),
        "auc_base_in_sample": float(roc_auc_score(y_true, m0.predict_proba(X0)[:, 1])),
        "auc_base_plus_image_in_sample": float(roc_auc_score(y_true, m1.predict_proba(X1)[:, 1])),
    }


def calibration_bins(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 5) -> dict:
    """Quantile-binned reliability data plus calibration intercept/slope (logistic recalibration)."""
    from sklearn.linear_model import LogisticRegression

    y_true = np.asarray(y_true, dtype=int)
    y_prob = np.asarray(y_prob, dtype=float)
    edges = np.unique(np.quantile(y_prob, np.linspace(0, 1, n_bins + 1)))
    idx = np.clip(np.searchsorted(edges, y_prob, side="right") - 1, 0, len(edges) - 2)
    bins = [
        {"mean_predicted": float(y_prob[idx == b].mean()), "observed": float(y_true[idx == b].mean()), "n": int((idx == b).sum())}
        for b in range(len(edges) - 1) if (idx == b).any()
    ]
    lp = _logit(y_prob)[:, None]
    slope_model = LogisticRegression(penalty=None, max_iter=1000).fit(lp, y_true)
    return {
        "bins": bins,
        "calibration_slope": float(slope_model.coef_[0][0]),
        "calibration_intercept": float(slope_model.intercept_[0]),
    }


def agreement(measured: np.ndarray, estimated: np.ndarray) -> dict:
    """Agreement between a measured continuous value and an estimate (MAE, bias, Bland-Altman, Spearman)."""
    from scipy.stats import spearmanr

    measured, estimated = np.asarray(measured, dtype=float), np.asarray(estimated, dtype=float)
    diff = estimated - measured
    rho, p = spearmanr(measured, estimated)
    return {
        "n": int(len(measured)),
        "mae": float(np.abs(diff).mean()),
        "bias": float(diff.mean()),
        "limits_of_agreement": [float(diff.mean() - 1.96 * diff.std(ddof=1)), float(diff.mean() + 1.96 * diff.std(ddof=1))],
        "spearman_rho": float(rho),
        "spearman_p": float(p),
    }
