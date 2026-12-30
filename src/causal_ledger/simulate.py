"""Invented people whose truth is known. Everything the method promises is examined here before it touches a real person.

Four players: "a" and "b" are real confounders, "cancel" pushes the estimate up in some coalitions and down in others, "noise" does nothing."""

from __future__ import annotations

import numpy as np
import pandas as pd

from .ledger import Ledger, build, shapley_weights

NAMES = ["a", "b", "cancel", "noise"]


def people(n: int, seed: int, effect: float = 0.3, confounding: float = 1.0) -> tuple[dict, np.ndarray, np.ndarray]:
    """Linear and Gaussian, so that every tau(S) has a formula (see truth)."""
    g = np.random.default_rng(seed)
    a, b, noise = g.standard_normal((3, n))
    d = confounding * (0.6 * a + 0.5 * b) + g.standard_normal(n)
    y = effect * d + confounding * (0.7 * a + 0.4 * b) + g.standard_normal(n)
    return {"a": a, "b": b, "noise": noise}, d, y


def slopes(cov: np.ndarray, d: int, y: int, players: list[int]) -> np.ndarray:
    """tau(S) for all S out of a covariance matrix: the slope of y on d, given the players in S."""
    out = []
    for s in range(2 ** len(players)):
        inside = [players[j] for j in range(len(players)) if s >> j & 1]
        two = cov[np.ix_([d, y], [d, y])]
        if inside:
            two = two - cov[np.ix_([d, y], inside)] @ np.linalg.solve(cov[np.ix_(inside, inside)], cov[np.ix_(inside, [d, y])])
        out.append(two[0, 1] / two[0, 0])
    return np.array(out)


def covariance(equations: np.ndarray, noise: np.ndarray) -> np.ndarray:
    """Covariance of v = equations @ v + noise."""
    back = np.linalg.inv(np.eye(len(noise)) - equations)
    return back @ np.diag(noise) @ back.T


def truth(effect: float = 0.3, confounding: float = 1.0) -> np.ndarray:
    e = np.zeros((5, 5))  # a, b, noise, d, y
    e[3, :2] = confounding * np.array([0.6, 0.5])
    e[4, [0, 1, 3]] = [confounding * 0.7, confounding * 0.4, effect]
    return slopes(covariance(e, np.ones(5)), 3, 4, [0, 1, 2])


def as_if_independent(book: Ledger) -> np.ndarray:
    """The standard errors of my first draft, which took all coalitions for independent."""
    return np.sqrt(shapley_weights(book.players) ** 2 @ np.diag(book.cov))


def coverage(seeds: range, n: int = 1500) -> pd.DataFrame:
    """How often do the 95% intervals hold the truth?"""
    right, w = truth(), shapley_weights(3)
    phi, rows = w @ right, []
    for seed in seeds:
        blocks, d, y = people(n, seed)
        book = build(blocks, d, {"y": y}, seed=seed)["y"]
        value, se = book.shapley()
        old = as_if_independent(book)
        rows.append({"what": "effect", "seed": seed, "miss": book.effect[0] - right[-1], "se": book.effect[1], "se_independent": np.nan})
        rows += [{"what": k, "seed": seed, "miss": value[j] - phi[j], "se": se[j], "se_independent": old[j]} for j, k in enumerate(blocks)]
    return pd.DataFrame(rows)


def cancelling() -> dict[str, np.ndarray]:
    """A player whose Shapley value is exactly nothing, although it moves the estimate in every coalition: up without the other, down with it.
    The size of the second push is solved for, so that both have the same weight."""

    def values(k: float) -> np.ndarray:
        e = np.zeros((4, 4))  # u, m, d, y
        e[1, 0] = 0.9  # m is a rough copy of u
        e[2, :2] = [1.0, -0.8]
        e[3, :3] = [0.8, k, 0.3]
        return slopes(covariance(e, np.ones(4)), 2, 3, [0, 1])

    low, high = -3.0, 3.0
    phi = lambda k: float((shapley_weights(2) @ values(k))[1])
    sign = np.sign(phi(low))
    assert sign != np.sign(phi(high))
    for _ in range(80):
        middle = (low + high) / 2
        low, high = (middle, high) if np.sign(phi(middle)) == sign else (low, middle)
    return {"k": np.array(low), "tau": values(low), "phi": shapley_weights(2) @ values(low)}


def cancelling_people(n: int, seed: int) -> tuple[dict, np.ndarray, np.ndarray]:
    g, k = np.random.default_rng(seed), float(cancelling()["k"])
    u = g.standard_normal(n)
    m = 0.9 * u + g.standard_normal(n)
    d = u - 0.8 * m + g.standard_normal(n)
    y = 0.8 * u + k * m + 0.3 * d + g.standard_normal(n)
    return {"other": u, "cancel": m}, d, y


def bad_control(n: int, seed: int, effect: float = 0.3) -> pd.DataFrame:
    """What happens to a true effect when one "control" is a consequence of the treatment (or of both), as in my first version."""
    g = np.random.default_rng(seed)
    a = g.standard_normal(n)
    d = (0.7 * a + g.standard_normal(n) > 0.6).astype(float)
    y = effect * d + 0.6 * a + g.standard_normal(n)
    symptom = d + 0.25 * g.standard_normal(n)  # only people who were treated have it
    sum_of_both = d + y + 0.5 * g.standard_normal(n)
    rows = []
    for name, extra in {"the confounder only": None, "and a consequence of the treatment": symptom, "and a consequence of both": sum_of_both}.items():
        blocks = {"a": a} | ({} if extra is None else {"extra": extra})
        book = build(blocks, d, {"y": y}, seed=seed)["y"]
        rows.append({"controls": name, "truth": effect, "effect": book.effect[0], "se": book.effect[1], "left_of_treatment": book.left_of_d[-1]})
    return pd.DataFrame(rows)
