"""Does the Shapley graph find graphs that are known? Invented worlds with a drawn graph, and the methods that others use for the same task."""

from __future__ import annotations

import warnings
from itertools import combinations

import numpy as np
import pandas as pd
from scipy import stats

from . import shapley_graph as sg
from .features import bends


def world(g: np.random.Generator, n: int, p: int = 8, degree: float = 2.5, curved: bool = False) -> tuple[pd.DataFrame, set[tuple[int, int]]]:
    """A random graph and people who live in it. Every feature is moved by its parents, in straight lines or in curves, and by its own luck."""
    order = g.permutation(p)
    arrows = {(int(order[a]), int(order[b])) for a, b in combinations(range(p), 2) if g.random() < degree / (p - 1)}
    x = np.zeros((n, p))
    for k in order:
        x[:, k] = g.standard_normal(n)
        for a, b in sorted(arrows):
            if b == k:
                strength, v = g.uniform(0.3, 0.8) * g.choice([-1, 1]), x[:, a]
                if curved:
                    v = [np.tanh(1.5 * v) * 1.3, 0.6 * (v**2 - 1), 1.2 * np.sin(1.5 * v), v][g.integers(4)]
                x[:, k] += strength * v
        x[:, k] = (x[:, k] - x[:, k].mean()) / x[:, k].std()
    return pd.DataFrame(x, columns=[f"x{k + 1}" for k in range(p)]), arrows


def pattern(p: int, arrows: set[tuple[int, int]]) -> tuple[set, set]:
    """What data alone can ever tell of a graph: its lines, its colliders and what follows from them (Verma and Pearl, 1990)."""
    lines = {frozenset(a) for a in arrows}
    apart = {}
    for a, b in combinations(range(p), 2):
        if frozenset((a, b)) not in lines:
            apart[frozenset((a, b))] = sum(1 << k for k in range(p) if not ((a, k) in arrows and (b, k) in arrows))
    return sg.orient(p, lines, apart)


def judge(p: int, found: tuple[set, set], truth: tuple[set, set]) -> dict:
    lines, real = ({frozenset(a) for a in g[0]} | set(g[1]) for g in (found, truth))
    right = len(lines & real)
    marks = sum(1 for a, b in combinations(range(p), 2) if _mark(found, a, b) != _mark(truth, a, b))
    return {"false_line": float(len(lines - real) > 0), "precision": right / len(lines) if lines else 1.0, "recall": right / len(real) if real else 1.0, "distance": marks}


def _mark(g: tuple[set, set], a: int, b: int) -> int:
    return 1 if (a, b) in g[0] else 2 if (b, a) in g[0] else 3 if frozenset((a, b)) in g[1] else 0


def pc(t: pd.DataFrame, alpha: float) -> tuple[set, set]:
    """The algorithm of Peter Spirtes and Clark Glymour, as causal-learn has it."""
    from causallearn.search.ConstraintBased.PC import pc as run

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return read(run(t.to_numpy(), alpha, "fisherz", show_progress=False).G.graph)


def ges(t: pd.DataFrame) -> tuple[set, set]:
    from causallearn.search.ScoreBased.GES import ges as run

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return read(run(t.to_numpy())["G"].graph)


def read(a: np.ndarray) -> tuple[set, set]:
    arrows, free = set(), set()
    for i, j in combinations(range(len(a)), 2):
        if a[i, j] == -1 and a[j, i] == 1:
            arrows.add((i, j))
        elif a[i, j] == 1 and a[j, i] == -1:
            arrows.add((j, i))
        elif a[i, j] != 0 or a[j, i] != 0:
            free.add(frozenset((i, j)))
    return arrows, free


def features(t: pd.DataFrame, curved: bool) -> sg.Features:
    return sg.prepare(t, {k: bends(t[k]) for k in t} if curved else None)


def shapley_alone(f: sg.Features, g: sg.Lattice, alpha: float = 0.05) -> set[frozenset]:
    """What one gets if every relevant Shapley value were taken for a line, without the second step."""
    phi, rows = sg.shapley(g), []
    for i, j in g.pairs:
        p = [sg.mixture_tail(f.n * phi[a, b], sg.useless(f, a, b, most=64)) for a, b in ((i, j), (j, i))]
        rows.append(min(1, 2 * min(p)))
    return {frozenset(pair) for pair, p in zip(g.pairs, sg.holm(np.array(rows)), strict=True) if p < alpha}


def one(seed: int, n: int, curved: bool, with_ges: bool = False) -> list[dict]:
    g = np.random.default_rng([seed, n, int(curved)])
    t, arrows = world(g, n, curved=curved)
    p, truth = t.shape[1], pattern(t.shape[1], arrows)
    f = features(t, curved)
    book = sg.lattice(f)
    mine = sg.discover(f, book)
    out = {"Shapley graph": (mine.arrows, mine.open), "Shapley value alone": (set(), shapley_alone(f, book)), "PC, 5%": pc(t, 0.05), "PC, 1%": pc(t, 0.01)}
    if with_ges:
        out["GES"] = ges(t)
    real = {frozenset(a) for a in arrows}
    phi, least = sg.shapley(book), sg.direct(book)
    rows = [{"method": k, "n": n, "curved": curved, "seed": seed, **judge(p, v, truth)} for k, v in out.items()]
    if 0 < len(real) < len(book.pairs):  # which number ranks the true lines first, the whole Shapley value or its direct part?
        is_line = np.array([frozenset(q) in real for q in book.pairs])
        for name, m in (("whole", phi), ("direct part", least)):
            s = np.array([m[i, j] + m[j, i] for i, j in book.pairs])
            rows.append({"method": f"rank by {name}", "n": n, "curved": curved, "seed": seed, "auc": float(stats.mannwhitneyu(s[is_line], s[~is_line]).statistic / is_line.sum() / (~is_line).sum())})
    return rows
