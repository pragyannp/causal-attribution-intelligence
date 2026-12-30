"""How strong would something that nobody asked about have to be, to explain the effect away?

With R_y the share of the outcome's remaining variance that a hidden confounder would explain, and R_d the share of the treatment's,
the bias is at most  sqrt(R_y * R_d / (1 - R_d)) * sd(rest of Y) / sd(rest of D)  (Cinelli and Hazlett 2020, Chernozhukov and others 2022)."""

from __future__ import annotations

import numpy as np

from .ledger import Ledger


def bias(book: Ledger, r_y: float, r_d: float) -> float:
    y, d, w = book.residuals
    y = y - book.tau[-1] * d
    return float(np.sqrt(r_y * r_d / (1 - r_d) * (w @ y**2) / (w @ d**2)))


def robustness(book: Ledger, sure: bool = False) -> float:
    """The share that a hidden confounder would have to explain of both, to take the effect to zero (sure: only its 95% interval)."""
    value, se = book.effect
    left = max(abs(value) - (1.96 * se if sure else 0), 0)
    y, d, w = book.residuals
    y = y - book.tau[-1] * d
    f = left / np.sqrt((w @ y**2) / (w @ d**2))
    return float((np.sqrt(f**4 + 4 * f**2) - f**2) / 2)


def as_strong_as(blocks: dict, treatment: np.ndarray, outcome: np.ndarray, book: Ledger, weight: np.ndarray, cluster: np.ndarray, **more) -> list[dict]:
    """The yardstick: take one known player out, and see how much of both it explains beyond all others. A hidden one of that size would shift the effect by so much."""
    from .ledger import build

    p, out = len(blocks), []
    y, d, w = book.residuals
    whole_y, whole_d = w @ (y - book.tau[-1] * d) ** 2, w @ d**2
    for i, name in enumerate(blocks):
        less = {k: v for k, v in blocks.items() if k != name}
        short = build(less, treatment, {"y": outcome}, weight, cluster, only=[2 ** (p - 1) - 1], **more)["y"]
        a, b, _ = short.residuals
        r_y = max(0.0, 1 - whole_y / (w @ (a - short.tau[-1] * b) ** 2))
        r_d = max(0.0, 1 - whole_d / (w @ b**2))
        times = 1
        while times < 200 and bias(book, min(times * r_y, 0.99), min(times * r_d, 0.99)) < abs(book.tau[-1]):
            times += 1
        out.append({"player": name, "explains_outcome": r_y, "explains_violence": r_d, "would_shift": bias(book, r_y, r_d), "times_as_strong_to_erase": times, "place": i})
    return out
