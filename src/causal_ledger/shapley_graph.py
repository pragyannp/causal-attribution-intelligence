"""The centre. How the features arrange themselves in a causal graph, found with Shapley values and tested.

Every feature takes its turn as the one that has to be explained, and all the others are the players. The worth of a coalition S is the share
of the variance of X_j that X_S foresees,

    v_j(S) = 1 - E[(X_j - E[X_j|X_S])^2] / Var(X_j),

and the Shapley value phi(i -> j) is the average of what i adds, over all orders in which the players can enter. Three steps lead to the graph.

1  The Shapley test. A gain v_j(S with i) - v_j(S) can't be negative, so the gains can't cancel, and phi(i -> j) is zero exactly when i adds
   nothing in any coalition. Its critical value has a closed form, a weighted sum of chi-squared variables (see `useless`).
2  The combinatorial placebo test. A line i - j is drawn if a gain is left in every one of the 2^(p-2) coalitions of the others. The weakest
   coalition decides, and no correction for the number of coalitions is needed. Holm's correction covers the number of pairs.
3  The direction. The order of a life comes first, then colliders, then the rules of Meek.

All 2^p coalitions are worked out exactly, by halving the problem feature by feature, so 18 features take seconds and not days."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from itertools import combinations
from math import factorial

import numpy as np
import pandas as pd
from scipy import linalg, stats


@dataclass
class Features:
    """Each feature is one number for a person (its score) and a few columns that let it bend when it is conditioned on (its block)."""

    names: list[str]
    column: np.ndarray  # (n, K) all blocks side by side, background taken out, orthonormal inside a block, the score first
    start: np.ndarray  # where each block begins, with K at the end
    cluster: np.ndarray
    scale: np.ndarray  # standard deviation of each score after the background, in its own unit
    score: np.ndarray  # (n, p) as they are, for learners that want the raw numbers
    background: np.ndarray

    @property
    def n(self) -> int:
        return len(self.column)

    @property
    def p(self) -> int:
        return len(self.names)

    @property
    def firsts(self) -> np.ndarray:
        return self.start[:-1]

    def columns(self, mask: int) -> np.ndarray:
        parts = [np.arange(self.start[k], self.start[k + 1]) for k in range(self.p) if mask >> k & 1]
        return np.concatenate(parts) if parts else np.arange(0)

    @property
    def cov(self) -> np.ndarray:
        if not hasattr(self, "_cov"):
            self._cov = self.column.T @ self.column / self.n
        return self._cov


def prepare(score: pd.DataFrame, block: dict[str, np.ndarray] | None = None, background: np.ndarray | None = None, cluster: np.ndarray | None = None, weight: np.ndarray | None = None) -> Features:
    """Takes the background out of everything (the theorem of Frisch, Waugh and Lovell) and brings each block into an orthonormal shape.
    With weights, every row is multiplied by the root of its weight, and all sums become weighted ones."""
    names, n = list(score), len(score)
    x = score.to_numpy(float)
    root = np.ones((n, 1)) if weight is None else np.sqrt(np.asarray(weight, float) / np.mean(weight))[:, None]
    back = root if background is None else np.column_stack([np.ones(n), background]).astype(float) * root
    q, r = np.linalg.qr(back)
    q = q[:, np.abs(np.diag(r)) > 1e-8 * np.abs(np.diag(r)).max()]
    parts, start, scale = [], [0], []
    for k, name in enumerate(names):
        raw = x[:, k : k + 1] if block is None or name not in block else np.column_stack([x[:, k], block[name]])
        raw = (raw - raw.mean(0)) / np.where(raw.std(0) > 1e-9, raw.std(0), 1) * root
        raw = raw - q @ (q.T @ raw)
        kept: list[np.ndarray] = []
        for c in raw.T:  # Gram and Schmidt, twice for the digits
            size = np.linalg.norm(c)
            for _ in range(2):
                for b in kept:
                    c = c - b * (b @ c)
            if np.linalg.norm(c) > 1e-3 * np.sqrt(n) and np.linalg.norm(c) > 1e-2 * size:
                kept.append(c / np.linalg.norm(c))
        if not kept:
            raise ValueError(f"The feature {name!r} never changes, or the background already says all of it")
        parts.append(np.column_stack(kept) * np.sqrt(n))
        start.append(start[-1] + len(kept))
        scale.append(x[:, k].std() * np.linalg.norm(raw[:, 0]) / np.sqrt(n))
    who = np.arange(n) if cluster is None else np.unique(np.asarray(cluster), return_inverse=True)[1]
    return Features(names, np.column_stack(parts), np.array(start), who, np.array(scale), x, back[:, 1:])


def halves(cov: np.ndarray, start: np.ndarray, wide: int = 10) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """All coalitions at once. Feature after feature the set of coalitions is split into those without it (its bends are dropped) and those
    with it (what it explains is taken out). At the end every coalition S holds the covariance of the scores that X_S leaves over.
    Yields (coalitions, their p by p tables) in portions, so that the tables fit into the memory."""
    p, sizes = len(start) - 1, np.diff(start)
    order = np.argsort(-sizes, kind="stable")  # wide blocks first, while there are few coalitions
    index = np.concatenate([np.arange(start[k], start[k + 1]) for k in order])
    back = np.argsort(order)

    def split(masks: np.ndarray, table: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
        q, size = sizes[order[k]], table.shape[1]
        inside = np.arange(k, k + q)
        keep = np.concatenate([np.arange(k + 1), np.arange(k + q, size)])
        without = table[:, keep[:, None], keep]
        cross = table[:, inside][:, :, keep]
        block = table[:, inside[:, None], inside] + 1e-10 * np.eye(q)
        taken = np.swapaxes(cross, 1, 2) @ (cross / block if q == 1 else np.linalg.solve(block, cross))
        return np.concatenate([masks, masks | 1 << int(order[k])]), np.concatenate([without, without - taken])

    def walk(masks: np.ndarray, table: np.ndarray, k: int) -> Iterator[tuple[np.ndarray, np.ndarray]]:
        while k < p and len(masks) < 2**wide:
            masks, table = split(masks, table, k)
            k += 1
        if k == p:
            yield masks, table[:, back[:, None], back]
            return
        for a, b in zip(np.array_split(masks, 2), np.array_split(table, 2), strict=True):
            yield from walk(a, b, k)

    yield from walk(np.zeros(1, np.int64), cov[np.ix_(index, index)][None], 0)


@dataclass
class Lattice:
    left: np.ndarray  # (2^p, p) share of the variance of j that coalition S can't foresee
    pairs: list[tuple[int, int]]

    @property
    def p(self) -> int:
        return self.left.shape[1]


def lattice(f: Features) -> Lattice:
    p = f.p
    left, whole = np.empty((2**p, p), np.float64), np.diag(f.cov)[f.firsts]
    for masks, table in halves(f.cov, f.start):
        inside = (masks[:, None] >> np.arange(p) & 1).astype(bool)
        left[masks] = np.where(inside, 0, np.einsum("mjj->mj", table) / whole)
    return Lattice(left, list(combinations(range(p), 2)))


def size_weights(players: int) -> np.ndarray:
    """In how many of all orders does a player come right after a given coalition of this size?"""
    return np.array([factorial(k) * factorial(players - 1 - k) / factorial(players) for k in range(players)])


def gains(g: Lattice, i: int, j: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """What i adds to the foresight of j, in every coalition S of the others. Returns (S, gain, Shapley's weight)."""
    s = np.arange(2**g.p)
    s = s[(s >> i & 1 | s >> j & 1) == 0]
    size = np.bitwise_count(s)
    return s, g.left[s, j] - g.left[s | 1 << i, j], size_weights(g.p - 1)[size]


def shapley(g: Lattice) -> np.ndarray:
    """(p, p): phi[i, j] is the Shapley value of i for the foresight of j. A column adds up to what all the others together foresee."""
    out = np.zeros((g.p, g.p))
    for i in range(g.p):
        for j in range(g.p):
            if i != j:
                _, gain, w = gains(g, i, j)
                out[i, j] = w @ gain
    return out


def direct(g: Lattice) -> np.ndarray:
    """(p, p): the smallest gain over all coalitions. It is the part of phi[i, j] that nobody else can stand in for."""
    out = np.zeros((g.p, g.p))
    for i in range(g.p):
        for j in range(g.p):
            if i != j:
                out[i, j] = gains(g, i, j)[1].min()
    return out


def useless(f: Features, i: int, j: int, most: int = 1500, seed: int = 0) -> np.ndarray:
    """The law of the Shapley value of a useless player, in closed form.

    Give feature i to the people in a random order. Then n times phi(i -> j) is a weighted sum of independent chi-squared variables with one
    degree of freedom. The weights are the eigenvalues of  sum over S of w(S) r_S r_S' / Var(X_j),  where r_S is what S leaves over of X_j,
    each of them counted once for every column of the block of i. Returns the weights. With more than `most` coalitions they are averaged
    over coalitions drawn with Shapley's own chances."""
    p, cov = f.p, f.cov
    others = [k for k in range(p) if k not in (i, j)]
    if 2 ** len(others) <= most:
        sets = [sum(1 << others[b] for b in range(len(others)) if s >> b & 1) for s in range(2 ** len(others))]
        w = size_weights(p - 1)[np.bitwise_count(np.array(sets, np.int64))]
    else:
        g = np.random.default_rng(seed)
        sets = [sum(1 << int(k) for k in g.permutation(others)[: g.integers(len(others) + 1)]) for _ in range(most)]
        w = np.full(most, 1 / most)
    first = f.start[j]
    beta = np.zeros((len(sets), len(cov)))
    beta[:, first] = 1
    for row, s in enumerate(sets):
        c = f.columns(s)
        if len(c):
            beta[row, c] = -linalg.solve(cov[np.ix_(c, c)] + 1e-10 * np.eye(len(c)), cov[c, first], assume_a="pos", check_finite=False)
    root, vec = np.linalg.eigh(cov)
    half = beta @ vec * np.sqrt(np.maximum(root, 0))
    found = np.linalg.eigvalsh((half * w[:, None]).T @ half) / cov[first, first]
    return np.repeat(found[found > 1e-9], f.start[i + 1] - f.start[i])


def mixture_tail(t: float, weights: np.ndarray) -> float:
    """P(sum of weights times chi-squared(1) > t), with four matched moments (Liu, Tang and Zhang, 2009)."""
    c1, c2, c3, c4 = (np.sum(weights**k) for k in (1, 2, 3, 4))
    s1, s2 = c3 / c2**1.5, c4 / c2**2
    if s1**2 > s2:
        a = 1 / (s1 - np.sqrt(s1**2 - s2))
        shift = s1 * a**3 - a**2
        free = a**2 - 2 * shift
    else:
        a, shift = 1 / s1, 0.0
        free = c2**3 / c3**2
    x = (t - c1) / np.sqrt(2 * c2) * np.sqrt(2) * a + free + shift
    return float(stats.ncx2.sf(x, free, shift) if shift > 0 else stats.chi2.sf(x, free))


def relevance_threshold(weights: np.ndarray, n: int, alpha: float = 0.05) -> float:
    """The Shapley relevance threshold: how large the Shapley value of a useless feature becomes in only alpha of all samples."""
    low, high = 0.0, float(weights.sum() * 50 + 50 * weights.max())
    for _ in range(60):
        mid = (low + high) / 2
        low, high = (mid, high) if mixture_tail(mid, weights) > alpha else (low, mid)
    return high / n


def holm(p: np.ndarray) -> np.ndarray:
    order = np.argsort(p)
    out = np.empty(len(p))
    out[order] = np.minimum(1, np.maximum.accumulate(p[order] * np.arange(len(p), 0, -1)))
    return out


def rests(f: Features, mask: int, which: list[int]) -> np.ndarray:
    """What the features in the coalition leave over of the columns named in `which`, usually the scores `f.firsts`."""
    y = f.column[:, which]
    c = f.columns(mask)
    if not len(c):
        return y
    beta = linalg.solve(f.cov[np.ix_(c, c)] + 1e-10 * np.eye(len(c)), f.cov[np.ix_(c, which)], assume_a="pos", check_finite=False)
    return y - f.column[:, c] @ beta


def z_of(a: np.ndarray, b: np.ndarray, cluster: np.ndarray) -> float:
    """Are two rests related? Their products, summed inside each village, against the spread of these sums. This is the orthogonal score of
    Double Machine Learning with the effect set to zero, and at the same time the test of Shah and Peters (2020)."""
    psi = a * b
    total, count = np.bincount(cluster, psi), np.bincount(cluster)
    spread = np.sqrt(np.sum((total - count * psi.mean()) ** 2))
    return float(psi.sum() / spread) if spread > 0 else 0.0


def gain_test(f: Features, i: int, j: int, mask: int) -> float:
    """Is the gain of i for j in this coalition more than luck? The rests of the whole block of i, bends included, against the rest of j, with
    errors by village. Returns the p value of Hotelling's test."""
    block = np.arange(f.start[i], f.start[i + 1])
    r = rests(f, mask, [*block, f.start[j]])
    psi = r[:, :-1] * r[:, -1:]
    if len(psi) > f.cluster.max() + 1:
        psi = np.stack([np.bincount(f.cluster, c) for c in psi.T], axis=1)
    m, q = psi.shape
    middle = psi.mean(0)
    spread = (psi - middle).T @ (psi - middle) / (m - 1)
    t2 = m * middle @ np.linalg.solve(spread + 1e-12 * np.trace(spread) * np.eye(q), middle)
    return float(stats.f.sf(t2 * (m - q) / (q * (m - 1)), q, m - q))


def both_ways(f: Features, i: int, j: int, mask: int) -> float:
    """i may help to foresee j, or j may help to foresee i. If neither block bends, both questions are the same one."""
    if f.start[i + 1] - f.start[i] == f.start[j + 1] - f.start[j] == 1:
        return gain_test(f, i, j, mask)
    return min(1.0, 2 * min(gain_test(f, i, j, mask), gain_test(f, j, i, mask)))


def weakest(f: Features, g: Lattice, k: int, look: int = 16) -> tuple[float, int]:
    """The coalition in which pair k gains least, and the p value there. All coalitions are ranked by their plain gains, and the weakest ones
    are tested with errors by village."""
    i, j = g.pairs[k]
    size, strength = np.diff(f.start), 0.0
    for a, b in ((i, j), (j, i)):  # the gain as a chi-squared variable, brought to the scale of a normal one (Wilson and Hilferty, 1931)
        s, gain, _ = gains(g, a, b)
        q = size[a]
        strength = np.maximum(strength, (np.cbrt(np.maximum(f.n * gain / g.left[s, b], 0) / q) - (1 - 2 / (9 * q))) / np.sqrt(2 / (9 * q)))
    near = np.argpartition(strength, min(look, len(s) - 1))[:look]
    p, best = -1.0, 0
    for m in s[near[np.argsort(strength[near])]]:
        now = both_ways(f, i, j, int(m))
        if now > p:
            p, best = now, int(m)
        if p > 0.5:  # nothing is left of this pair, and a still smaller gain wouldn't change that
            break
    return p, best


Judge = Callable[[int, int, int], float]  # (i, j, coalition) -> p value, a second opinion on a line


@dataclass
class Graph:
    names: list[str]
    lines: pd.DataFrame  # one row for each pair, with the weakest coalition and the corrected p value
    arrows: set[tuple[int, int]]
    open: set[frozenset]  # lines without a direction

    def parents(self, j: int) -> list[int]:
        return sorted(a for a, b in self.arrows if b == j)


def separating(lines: pd.DataFrame) -> dict[frozenset, int]:
    return {frozenset((r.i, r.j)): r.coalition for r in lines.itertuples() if not r.line}


def orient(p: int, lines: set[frozenset], apart: dict[frozenset, int], tier: list[int] | None = None) -> tuple[set, set]:
    """From lines to arrows. The earlier feature points to the later one. Where the order of a life is silent, two features that aren't related
    once a coalition without k is known, but both touch k, must both point to k (a collider). The rest follows from Meek's rules."""
    free, arrows = set(lines), set()

    def leads(a: int, b: int) -> bool:
        seen, now = set(), [a]
        while now:
            k = now.pop()
            if k == b:
                return True
            if k not in seen:
                seen.add(k)
                now += [d for c, d in arrows if c == k]
        return False

    def point(a: int, b: int) -> None:
        if frozenset((a, b)) in free and not leads(b, a):  # an arrow never closes a circle
            free.discard(frozenset((a, b)))
            arrows.add((a, b))

    if tier is not None:
        for line in lines:
            a, b = sorted(line, key=lambda k: tier[k])
            if tier[a] != tier[b]:
                point(a, b)
    votes: dict[tuple[int, int], int] = {}
    for k in range(p):
        near = [a for a in range(p) if frozenset((a, k)) in lines]
        for a, b in combinations(near, 2):
            pair = frozenset((a, b))
            if pair not in lines and not apart[pair] >> k & 1:
                votes[(a, k)] = votes.get((a, k), 0) + 1
                votes[(b, k)] = votes.get((b, k), 0) + 1
    for (a, k), many in sorted(votes.items(), key=lambda v: -v[1]):
        if many > votes.get((k, a), 0):
            point(a, k)
    while True:
        before = len(arrows)
        for line in list(free):
            for a, b in (tuple(line), tuple(line)[::-1]):
                into_a = [c for c, d in arrows if d == a]
                first = any(frozenset((c, b)) not in lines for c in into_a)
                second = any((a, c) in arrows and (c, b) in arrows for c in range(p))
                middle = [c for c in range(p) if frozenset((a, c)) in free and (c, b) in arrows]
                third = any(frozenset(two) not in lines for two in combinations(middle, 2))
                if first or second or third:
                    point(a, b)
                    break
        if len(arrows) == before:
            return arrows, free


def discover(f: Features, g: Lattice | None = None, tier: list[int] | None = None, alpha: float = 0.05, judge: Judge | None = None, look: int = 16, threads: int = 1) -> Graph:
    """The whole way from the lattice to the graph. The chance of one or more false lines is at most alpha, without assuming faithfulness."""
    g = lattice(f) if g is None else g
    rows = []
    with ThreadPoolExecutor(threads) as pool:
        found = list(pool.map(lambda k: weakest(f, g, k, look), range(len(g.pairs))))
    for (i, j), (p, s) in zip(g.pairs, found, strict=True):
        rows.append({"i": i, "j": j, "first": f.names[i], "second": f.names[j], "coalition": s, "p_weakest": p, "p": p})
    lines = pd.DataFrame(rows)
    if judge is not None:  # only lines that are still alive are looked at again, and the worse of the two answers counts
        alive = holm(lines.p.to_numpy()) < alpha
        with ThreadPoolExecutor(threads) as pool:
            lines["p_judge"] = list(pool.map(lambda q: judge(q[0].i, q[0].j, q[0].coalition) if q[1] else np.nan, zip(lines.itertuples(), alive, strict=True)))
        lines["p"] = np.fmax(lines.p, lines.p_judge)
    lines["p_holm"] = holm(lines.p.to_numpy())
    lines["line"] = lines.p_holm < alpha
    kept = {frozenset((r.i, r.j)) for r in lines.itertuples() if r.line}
    arrows, free = orient(f.p, kept, separating(lines), tier)
    return Graph(f.names, lines, arrows, free)


def effect(f: Features, i: int, j: int, held: list[int]) -> tuple[float, float]:
    """How far j moves with one unit of i while the features in `held` stay the same, by Double Machine Learning on the rests."""
    a, b = rests(f, sum(1 << k for k in held), f.firsts[[i, j]]).T
    slope = a @ b / (a @ a)
    spread = np.sqrt(np.sum(np.bincount(f.cluster, a * (b - slope * a)) ** 2)) / (a @ a)
    unit = f.scale[j] / f.scale[i]
    return slope * unit, spread * unit


def shares(f: Features, j: int, parents: list[int]) -> pd.DataFrame:
    """The account of one feature. Its causes in the graph share out what they foresee of it together, with standard errors from the joint
    influence functions of all coalitions of the causes. This is the number that is written on an arrow."""
    m, n = len(parents), f.n
    if not m:
        return pd.DataFrame(columns=["share", "se", "effect", "effect_se"])
    w = np.zeros((m, 2**m))
    each = size_weights(m)
    for s in range(2**m):
        for i in range(m):
            if not s >> i & 1:
                w[i, s | 1 << i] += each[s.bit_count()]
                w[i, s] -= each[s.bit_count()]
    x = f.column[:, f.start[j]]
    value, influence = np.empty(2**m), np.zeros((n, m))
    for s in range(2**m):
        r = rests(f, sum(1 << parents[b] for b in range(m) if s >> b & 1), [f.start[j]])[:, 0]
        left = np.mean(r**2)
        value[s] = 1 - left
        influence += np.outer(left * x**2 - r**2, w[:, s])
    out = pd.DataFrame({"share": w @ value}, index=parents)
    grouped = np.stack([np.bincount(f.cluster, c) for c in influence.T])
    out["se"] = np.sqrt((grouped**2).sum(1)) / n
    out[["effect", "effect_se"]] = [effect(f, i, j, [k for k in parents if k != i]) for i in parents]
    return out
