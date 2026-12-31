"""The causal graph of the women's lives: eighteen features, the order in which a life brings them, and the arrows between them."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from scipy import stats

from . import shapley_graph as sg
from . import survey
from .features import bends, groups


@dataclass(frozen=True)
class Node:
    column: str
    label: str
    stage: int
    unit: str
    short: str  # as it stands in the drawing
    spot: tuple[float, float]  # where it stands, from the left and from the top


STAGES = ["Before she was grown", "Her youth", "The wedding", "The household", "The marriage", "Her health"]
NODES = {
    "childhood": Node("father_beat_mother", "Violence in her childhood home", 0, "yes or no", "Violence in her\nchildhood home", (0.075, 0.17)),
    "age": Node("age", "Her age", 0, "years", "Her age", (0.075, 0.86)),
    "schooling": Node("school_years", "Her schooling", 1, "years", "Her schooling", (0.225, 0.56)),
    "marriage": Node("age_married", "Her age at marriage", 2, "years", "Age at marriage", (0.375, 0.38)),
    "husband": Node("his_school_years", "Her husband's schooling", 2, "years", "Husband's\nschooling", (0.375, 0.7)),
    "drinking": Node("his_drinking", "His drinking", 3, "0 never to 3 often drunk", "His drinking", (0.53, 0.215)),
    "wealth": Node("wealth", "Wealth of the household", 3, "index of the survey", "Wealth", (0.53, 0.57)),
    "media": Node("media", "Newspaper, radio, television, internet", 3, "0 to 4 of them", "Media", (0.53, 0.89)),
    "control": Node("controlling", "His controlling behaviour", 4, "0 to 6 forms of it", "His control", (0.69, 0.15)),
    "violence": Node("exposed", "His violence", 4, "yes or no", "Violence", (0.765, 0.36)),
    "accepts": Node("accepts", "Beating seems justified to her", 4, "0 to 5 occasions", "Beating seems\njustified to her", (0.695, 0.52)),
    "say": Node("say", "Her say in decisions", 4, "0 to 4 decisions", "Say in decisions", (0.775, 0.67)),
    "children": Node("children", "Number of children", 4, "children", "Children", (0.775, 0.93)),
    "tobacco": Node("tobacco", "Her use of tobacco", 4, "yes or no", "Tobacco", (0.69, 0.8)),
    "obstacles": Node("obstacles", "Obstacles to medical care", 5, "0 to 6 big problems", "Obstacles\nto care", (0.935, 0.5)),
    "infection": Node("sti", "Infection, sore or discharge", 5, "yes or no", "Infection", (0.935, 0.22)),
    "haemoglobin": Node("haemoglobin", "Haemoglobin", 5, "grams in a decilitre", "Haemoglobin", (0.935, 0.71)),
    "bmi": Node("bmi", "Body mass index", 5, "kg per square metre", "Body mass index", (0.935, 0.9)),
}
NAMES = list(NODES)
TIER = [NODES[k].stage for k in NAMES]
STEP = {"drinking", "media", "control", "accepts", "say", "children", "obstacles"}  # few values, so each value gets a column of its own
SMOOTH = {"age", "schooling", "marriage", "husband", "wealth", "children", "haemoglobin", "bmi"}


def people() -> pd.DataFrame:
    """Women who live with their husband and whose eighteen answers are all there, with the violence dated a year before the interview."""
    w = survey.dated(survey.women(), "sti")
    whole = w[[NODES[k].column for k in NAMES]].notna().all(axis=1)
    return w[whole].reset_index(drop=True)


def table(w: pd.DataFrame) -> pd.DataFrame:
    t = pd.DataFrame({k: w[NODES[k].column].astype(float) for k in NAMES})
    t["childhood"] = (t.childhood == 1).astype(float)
    return t


def background(w: pd.DataFrame) -> np.ndarray:
    """What is held the same for every pair of features: the state, town or village, religion and caste, the season, and a present pregnancy."""
    return np.column_stack([groups(w.state * 10 + w.village), groups(w.religion * 10 + w.caste), w.father_beat_mother == 2, w.pregnant, bends(w.month, 4)])


def features(w: pd.DataFrame, weighted: bool = False) -> sg.Features:
    t = table(w)
    block = {}
    for k in NAMES:
        parts = ([bends(t[k])] if k in SMOOTH else []) + ([groups(t[k])[:, 1:]] if k in STEP else [])
        if parts:
            block[k] = np.column_stack(parts)
    return sg.prepare(t, block, background(w), w.cluster.to_numpy(), w.weight.to_numpy() if weighted else None)


def trees(w: pd.DataFrame, f: sg.Features, folds: int = 3, threads: int = 4) -> sg.Judge:
    """A second opinion on a line. Double Machine Learning with boosted trees, learned in other villages. Trees see interactions that the first
    look may have missed. The bend with which one feature moves the other is learned in the other villages too. A line has to pass both looks."""
    from lightgbm import LGBMRegressor

    from .ledger import folds_by_cluster

    x, back = f.score, w[["state", "village", "religion", "caste", "pregnant", "month"]].astype(float).to_numpy()
    fold = folds_by_cluster(w.cluster.to_numpy(), folds, 11)

    def rest(y: np.ndarray, columns: np.ndarray, learn: np.ndarray, test: np.ndarray) -> np.ndarray:
        model = LGBMRegressor(n_estimators=150, learning_rate=0.08, num_leaves=15, min_child_samples=100, subsample=0.8, subsample_freq=1, n_jobs=threads, verbose=-1, random_state=1)
        return y[test] - model.fit(columns[learn], y[learn], categorical_feature=[0]).predict(columns[test])

    def judge(i: int, j: int, coalition: int) -> float:
        if sg.gain_test(f, j, i, coalition) < sg.gain_test(f, i, j, coalition):  # the direction in which the gain is seen best
            i, j = j, i
        columns = np.column_stack([back, x[:, [m for m in range(f.p) if coalition >> m & 1]]])
        block = np.arange(f.start[i], f.start[i + 1])
        r = sg.rests(f, coalition, [*block, f.start[j]])
        a, b = np.empty(f.n), np.empty(f.n)
        for k in range(folds):
            learn, test = fold != k, fold == k
            bend = np.linalg.lstsq(r[learn, :-1], r[learn, -1], rcond=None)[0]
            a[test] = rest(f.column[:, block] @ bend, columns, learn, test)
            b[test] = rest(f.column[:, f.start[j]], columns, learn, test)
        z = sg.z_of(a, b, f.cluster)  # a gain can only be positive, so one side counts, and twice because the direction was chosen
        return min(1.0, 2 * float(stats.norm.sf(z)))

    return judge


def crowding(f: sg.Features, i: int, j: int) -> float:
    """Neighbours resemble each other. By how much does that widen the spread of a product of rests, against people drawn one by one?"""
    out = 1.0
    everybody = (1 << f.p) - 1
    for s in (0, everybody & ~(1 << i | 1 << j)):
        a, b = sg.rests(f, s, f.firsts[[i, j]]).T
        alone = abs((a @ b) / np.sqrt(np.sum(a**2) * np.sum(b**2) / f.n))
        together = abs(sg.z_of(a, b, f.cluster))
        out = max(out, (alone / together) ** 2 if together > 0.5 else 1.0)
    return out
