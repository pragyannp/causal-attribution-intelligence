"""When a new wave of the survey (or a new month of any business table) comes in: is the ledger still the same, and can the table be trusted at all?

Every alarm here would have stopped my own first version."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

from .ledger import Ledger, shapley_weights


def same_ledger(a: Ledger, b: Ledger) -> dict:
    """Two waves of different people. The rows of the ledger and the effect are compared together (Wald test) and one by one."""
    w = np.vstack([shapley_weights(a.players), np.eye(2**a.players)[-1]])
    gap = w @ (a.tau - b.tau)
    cov = w @ (a.cov + b.cov) @ w.T
    chi = float(gap @ np.linalg.pinv(cov, rcond=1e-10) @ gap)
    return {"chi2": chi, "p": float(stats.chi2.sf(chi, len(gap))), "z": gap / np.sqrt(np.diag(cov))}


def alarms(book: Ledger, placebo: Ledger | None = None, columns: dict[str, np.ndarray] | None = None, treatment: np.ndarray | None = None) -> pd.DataFrame:
    """The table's own health. columns: every control, to look for one that gives the treatment away."""
    rows = [("The controls know the treatment too well", 1 - float(book.left_of_d[-1]), 0.5, "a control is part of the treatment, or follows from it")]
    if columns is not None and treatment is not None:
        best = max(columns, key=lambda k: _known_alone(columns[k], treatment))
        rows.append((f"One column gives the treatment away ({best})", _known_alone(columns[best], treatment), 0.4, "a question that only the treated were asked"))
    if placebo is not None:
        value, se = placebo.effect
        rows.append(("The placebo outcome moves (in standard errors)", abs(value / se), 2.58, "something that differs between the two groups is missing among the controls"))
    out = pd.DataFrame(rows, columns=["what", "value", "limit", "meaning"])
    out["alarm"] = out.value > out.limit
    return out


def _known_alone(x: np.ndarray, d: np.ndarray) -> float:
    """The share of the treatment's variance that the groups of one column explain, gaps being a group."""
    code = pd.factorize(pd.Series(x).fillna(-999), use_na_sentinel=False)[0]
    if code.max() > 60:
        code = pd.qcut(pd.Series(x), 20, duplicates="drop").cat.codes.to_numpy() + 1
    size = np.maximum(np.bincount(code), 1)
    mean = np.bincount(code, d) / size
    return float(((mean[code] - d.mean()) ** 2).sum() / ((d - d.mean()) ** 2).sum())
