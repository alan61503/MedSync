"""Single source of truth for osteoporosis risk thresholds and score <-> T-score mapping.

Every layer (X-ray service, LLM verification, patient summary) must
classify risk through this module so that the same score never gets two labels.
"""

from __future__ import annotations

# Osteoporosis probability thresholds used by the X-ray pipeline.
HIGH_RISK_THRESHOLD = 0.65
MODERATE_RISK_THRESHOLD = 0.35

# WHO T-score criteria.
T_SCORE_OSTEOPOROSIS = -2.5
T_SCORE_OSTEOPENIA = -1.0

RISK_HIGH = ("High Risk (Osteoporosis)", "red")
RISK_MODERATE = ("Moderate Risk (Osteopenia)", "amber")
RISK_LOW = ("Low Risk (Normal BMD)", "green")


def risk_from_score(score: float) -> tuple[str, str]:
    """Return (risk_level, risk_color) for an osteoporosis probability in [0, 1]."""
    if score >= HIGH_RISK_THRESHOLD:
        return RISK_HIGH
    if score >= MODERATE_RISK_THRESHOLD:
        return RISK_MODERATE
    return RISK_LOW


def risk_from_t_score(t_score: float) -> tuple[str, str]:
    """Return (risk_level, risk_color) for a T-score using WHO criteria."""
    if t_score <= T_SCORE_OSTEOPOROSIS:
        return RISK_HIGH
    if t_score <= T_SCORE_OSTEOPENIA:
        return RISK_MODERATE
    return RISK_LOW


def summary_label(score: float | None) -> str:
    """Short label used by the patient directory filters."""
    if score is None:
        return "Pending Scan"
    return risk_from_score(score)[0].split(" (")[0]


def estimate_t_score(score: float) -> float:
    """Heuristic DEXA T-score estimate from an osteoporosis probability."""
    return -1.0 - score * 2.2


def score_from_t_score(t_score: float) -> float:
    """Inverse of estimate_t_score, clamped to [0, 1]."""
    return max(0.0, min(1.0, (-1.0 - t_score) / 2.2))
