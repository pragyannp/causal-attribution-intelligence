"""Two public examples, before the survey: one where an experiment knows the answer, and one from the world of savings and pay."""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import settings as s
from .features import bends
from .ledger import Ledger, build

NAMES = ["treated", "age", "schooling", "black", "hispanic", "married", "no_degree", "earned_1974", "earned_1975", "earned_1978"]


def _workers(name: str) -> pd.DataFrame:
    return pd.read_csv(s.RAW / f"{name}.txt", sep=r"\s+", names=NAMES)


def training() -> tuple[pd.DataFrame, pd.DataFrame]:
    """The National Supported Work programme (LaLonde 1986, the sample of Dehejia and Wahba 1999): the experiment itself, and its
    trainees next to ordinary Americans of the Current Population Survey, who earned far more anyway."""
    treated, control, others = _workers("nswre74_treated"), _workers("nswre74_control"), _workers("cps_controls")
    return pd.concat([treated, control], ignore_index=True), pd.concat([treated, others], ignore_index=True)


def training_players(w: pd.DataFrame) -> dict[str, np.ndarray]:
    earned = [f(w[k]) for k in ("earned_1974", "earned_1975") for f in (lambda x: bends(x, 6), lambda x: (x == 0).to_numpy(float)[:, None])]
    never = ((w.earned_1974 == 0) & (w.earned_1975 == 0)).to_numpy(float)
    return {
        "Age": bends(w.age),
        "Schooling": np.column_stack([bends(w.schooling), w.no_degree]),
        "Origin": w[["black", "hispanic"]].to_numpy(float),
        "Marriage": w[["married"]].to_numpy(float),
        "Earlier earnings": np.column_stack([*earned, never]),
    }


def alike(w: pd.DataFrame, low: float = 0.02) -> pd.DataFrame:
    """Only people who could have been in the programme: those whose chance of it, learned from other people, isn't close to nothing."""
    from .ledger import folds_by_cluster
    from .second_opinion import _boost

    x, d = np.column_stack(list(training_players(w).values())), w.treated.to_numpy(float)
    chance = np.mean([_out_of_fold(x, d, folds_by_cluster(np.arange(len(w)), 5, seed), _boost) for seed in range(5)], axis=0)
    return w[chance > low].reset_index(drop=True)


def _out_of_fold(x, d, fold, boost) -> np.ndarray:
    out = np.empty(len(d))
    for f in range(5):
        out[fold == f] = boost(x[fold != f], d[fold != f, None], np.ones((fold != f).sum()), x[fold == f], rounds=60, choice=True)[:, 0]
    return out


def training_ledger(w: pd.DataFrame, seed: int = 0, penalty: float = 1e-3) -> Ledger:
    return build(training_players(w), w.treated.to_numpy(float), {"y": w.earned_1978.to_numpy(float)}, seed=seed, penalty=penalty)["y"]


def savings() -> pd.DataFrame:
    """9,915 households of the Survey of Income and Program Participation, 1991 (Chernozhukov and Hansen 2004)."""
    return pd.read_stata(s.RAW / "sipp1991.dta")


def savings_ledger(w: pd.DataFrame, seed: int = 0) -> Ledger:
    """Does it help a household to save when the employer offers a 401(k) plan? Those who are offered one also earn more."""
    flag = lambda *k: w[list(k)].to_numpy(float)
    blocks = {
        "Income": bends(w.inc, 8),
        "Age": bends(w.age),
        "Schooling": bends(w.educ),
        "Family": np.column_stack([bends(w.fsize, 4), flag("marr", "twoearn")]),
        "Other savings": flag("db", "pira", "hown"),
    }
    return build(blocks, w.e401.to_numpy(float), {"y": w.net_tfa.to_numpy(float)}, seed=seed, penalty=1e-3)["y"]
