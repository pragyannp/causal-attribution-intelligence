"""From answers to columns. One table for each player, so that a player always comes in or stays out as a whole."""

from __future__ import annotations

import numpy as np
import pandas as pd

ASSETS = ["electricity", "radio", "television", "fridge", "bicycle", "scooter", "car"]


def bends(x: pd.Series, knots: int = 5) -> np.ndarray:
    """A smooth curve: x itself and its bends at the quantiles (a natural cubic spline). Gaps get the middle and a mark of their own."""
    gap = x.isna().to_numpy()
    v = x.fillna(x.median()).to_numpy(float)
    k = np.unique(np.quantile(v, np.linspace(0.05, 0.95, knots)))
    columns = [v]
    if len(k) >= 3:
        cube = lambda a: np.maximum(v - a, 0) ** 3
        bend = lambda a: (cube(a) - cube(k[-1])) / (k[-1] - a)
        columns += [bend(a) - bend(k[-2]) for a in k[:-2]]
    if gap.any():
        columns.append(gap.astype(float))
    return np.column_stack(columns)


def groups(x: pd.Series, least: int = 100) -> np.ndarray:
    """A column for each answer. Answers of fewer than 100 women are put together, so that no column can point at somebody."""
    x = x.fillna(-1).astype(int)
    size = x.map(x.value_counts())
    return pd.get_dummies(x.where(size >= least, -2)).to_numpy(float)


def times(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return (a[:, :, None] * b[:, None, :]).reshape(len(a), -1)


def players(w: pd.DataFrame) -> dict[str, np.ndarray]:
    state, village = groups(w.state), w.village.to_numpy(float)[:, None]
    return {
        "childhood": groups(w.father_beat_mother),
        "caste": np.column_stack([groups(w.religion), groups(w.caste), times(groups(w.religion), groups(w.caste))]),
        "schooling": np.column_stack([bends(w.school_years), groups(w.school_years.clip(upper=16))]),
        "marriage": np.column_stack([bends(w.age), bends(w.age_married), bends(w.years_married), w.married_before]),
        "husband": np.column_stack([bends(w.his_school_years), groups(w.his_school_years.clip(upper=16)), groups(w.his_work)]),
        "drinking": groups(w.his_drinking),
        "wealth": np.column_stack([bends(w.wealth, 6), *[groups(w[k]) for k in ["water", "toilet", "floor", "fuel", *ASSETS]]]),
        "place": np.column_stack([state, village, times(state, village), bends(w.month, 4)]),
    }


def first_version(w: pd.DataFrame) -> np.ndarray:
    """What must not be a control: the controlling husband, emotional violence, fear, and whether she was asked about help (only women who had been hurt were)."""
    return np.column_stack([w.controlling.fillna(0), w.emotional.fillna(0), groups(w.afraid), w.asked_about_help, w.sought_help])
