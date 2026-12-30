"""From a ledger to a decision. The rule was fixed for all outcomes together: it says where the violence itself is the lever, and where the
circumstances are. It is about programmes and places, and never about a single woman."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

WORTH_IT = 0.01  # one woman in a hundred: smaller effects don't carry a programme of their own
VIOLENCE, CIRCUMSTANCES, NO_GAP, OPEN = "the violence itself", "the circumstances", "no clear gap", "open"


def holm(p: np.ndarray) -> np.ndarray:
    """Eight questions were asked, so eight chances to be fooled."""
    order = np.argsort(p)
    out = np.empty(len(p))
    out[order] = np.minimum(np.maximum.accumulate((len(p) - np.arange(len(p))) * np.asarray(p)[order]), 1)
    return out


def verdict(row: pd.Series) -> str:
    """The violence: the whole 95% interval lies beyond one point, also after counting that eight questions were asked.
    No clear gap: the two groups of women don't differ clearly, neither before the ledger nor after it.
    The circumstances: they close more than half of a clear gap, and what is left can't be told from nothing."""
    left, before = abs(row.effect) > 1.96 * row.se, abs(row.raw) > 1.96 * row.raw_se
    if row.effect - 1.96 * row.se > WORTH_IT and row.p_holm < 0.05:
        return VIOLENCE
    if not before and not left:
        return NO_GAP
    if abs(row.closed / row.closed_se) > 1.96 and not left and row.closed * row.raw < 0 and abs(row.closed) > 0.5 * abs(row.raw):
        return CIRCUMSTANCES
    return OPEN


def asking(hurt: np.ndarray, symptom: np.ndarray, w: np.ndarray) -> dict:
    """A doctor who asks in private only when a woman comes with such a complaint: how often is it needed there, against a question to everybody?"""
    with_it, without = np.average(hurt[symptom == 1], weights=w[symptom == 1]), np.average(hurt[symptom == 0], weights=w[symptom == 0])
    return {"hurt_among_complaints": float(with_it), "hurt_among_others": float(without), "hurt_among_all": float(np.average(hurt, weights=w))}


def trial(base: float, change: float, similar: float, per_clinic: int, power: float = 0.8, level: float = 0.05) -> dict:
    """Clinics for a randomised trial of the private question and the referral (never randomising the violence, of course).
    similar: how alike two women of the same place are (intraclass correlation)."""
    p, q = base, base - change
    each = (stats.norm.isf(level / 2) + stats.norm.isf(1 - power)) ** 2 * (p * (1 - p) + q * (1 - q)) / change**2
    grown = each * (1 + (per_clinic - 1) * similar)
    return {"base": base, "change": change, "similar": similar, "women_each": int(np.ceil(grown)), "clinics_each": int(np.ceil(grown / per_clinic)), "per_clinic": per_clinic}


def alikeness(y: np.ndarray, cluster: np.ndarray) -> float:
    """Intraclass correlation, by analysis of variance."""
    code = np.unique(cluster, return_inverse=True)[1]
    size, total = np.bincount(code), np.bincount(code, y)
    n, k = len(y), len(size)
    between = (size * (total / size - y.mean()) ** 2).sum() / (k - 1)
    inside = ((y - (total / size)[code]) ** 2).sum() / (n - k)
    usual = (n - (size**2).sum() / n) / (k - 1)
    return float(max((between - inside) / (between + (usual - 1) * inside), 0))
