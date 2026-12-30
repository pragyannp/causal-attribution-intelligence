"""The centre. A treatment D, an outcome Y and p groups of controls, the "players".

For every coalition S of players, Double ML gives an estimate of the effect that uses the controls in S and nothing else:

    tau(S) = E[(Y - E[Y|X_S]) (D - E[D|X_S])] / E[(D - E[D|X_S])^2]

tau(nobody) is the raw difference, tau(everybody) the adjusted effect. The Shapley value of a player is its average push on the
estimate over all orders of entry, and the pushes add up to exactly tau(everybody) - tau(nobody). That is the ledger.

All 2^p estimates come from the same people, so they are correlated. Their influence functions are therefore kept side by side, and every
standard error comes out of their joint covariance. Nowhere are two coalitions treated as independent."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from itertools import pairwise
from math import factorial

import numpy as np
from scipy import linalg, stats

RIDGE = 1e-3  # penalty on standardised columns, as a share of the number of people


def members(mask: int, players: int) -> list[int]:
    return [j for j in range(players) if mask >> j & 1]


def shapley_weights(players: int) -> np.ndarray:
    """(players, 2^players): a row times the 2^p coalition values is the Shapley value of that player."""
    out = np.zeros((players, 2**players))
    for s in range(2**players):
        size = s.bit_count()
        for i in range(players):
            if not s >> i & 1:
                share = factorial(size) * factorial(players - size - 1) / factorial(players)
                out[i, s | 1 << i] += share
                out[i, s] -= share
    return out


def contrasts(i: int, players: int) -> np.ndarray:
    """(2^(p-1), 2^p): every row is tau(S with i) - tau(S) for one coalition S without player i."""
    without = [s for s in range(2**players) if not s >> i & 1]
    out = np.zeros((len(without), 2**players))
    for row, s in enumerate(without):
        out[row, s | 1 << i], out[row, s] = 1, -1
    return out


def folds_by_cluster(cluster: np.ndarray, folds: int, seed: int) -> np.ndarray:
    """Neighbours stay together: a whole cluster is either learned from or predicted."""
    names, code = np.unique(cluster, return_inverse=True)
    return np.random.default_rng(seed).permutation(np.arange(len(names)) % folds)[code]


def standardise(block: np.ndarray, weight: np.ndarray) -> np.ndarray:
    block = np.asarray(block, float).reshape(len(weight), -1)
    middle = weight @ block / weight.sum()
    spread = np.sqrt(weight @ (block - middle) ** 2 / weight.sum())
    return (block - middle)[:, spread > 1e-9] / spread[spread > 1e-9]


def solve_ridge(gram: np.ndarray, right: np.ndarray, penalty: float) -> np.ndarray:
    a = gram.copy()
    a[np.diag_indices_from(a)] += penalty
    a[0, 0] -= penalty  # the intercept is free
    return linalg.solve(a, right, assume_a="pos", check_finite=False)


@dataclass
class Ledger:
    names: list[str]
    tau: np.ndarray  # the 2^p estimates, coalition s at place s (bit j = player j is in)
    cov: np.ndarray  # their joint covariance, already divided by n
    left_of_d: np.ndarray  # share of the treatment's variance that a coalition can't predict
    n: int
    clusters: int
    residuals: tuple = field(default=(), repr=False)  # of outcome and treatment with everybody in, for the sensitivity analysis

    @property
    def players(self) -> int:
        return len(self.names)

    def linear(self, row: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        value = row @ self.tau
        variance = np.einsum("...i,ij,...j->...", row, self.cov, row)
        return value, np.sqrt(np.maximum(variance, 0))

    @property
    def raw(self) -> tuple[float, float]:
        return float(self.tau[0]), float(np.sqrt(self.cov[0, 0]))

    @property
    def effect(self) -> tuple[float, float]:
        return float(self.tau[-1]), float(np.sqrt(self.cov[-1, -1]))

    def shapley(self) -> tuple[np.ndarray, np.ndarray]:
        return self.linear(shapley_weights(self.players))

    def steps(self, i: int) -> tuple[np.ndarray, np.ndarray]:
        return self.linear(contrasts(i, self.players))

    def agreement(self, i: int) -> float:
        """|phi| over the weighted sum of |steps|. 1: the player always pushes in one direction. Near 0: its pushes cancel."""
        step, share = self.steps(i)[0], self.step_weights()
        total = share @ np.abs(step)
        return float(abs(share @ step) / total) if total > 0 else 1.0

    def step_weights(self) -> np.ndarray:
        p = self.players
        sizes = [s.bit_count() for s in range(2 ** (p - 1))]
        return np.array([factorial(k) * factorial(p - k - 1) / factorial(p) for k in sizes])

    def kappa(self, i: int) -> float:
        """How much bigger z of the Shapley value has to be than an ordinary critical value to certify one rejecting coalition."""
        se = self.shapley()[1][i]
        return float(self.step_weights() @ self.steps(i)[1] / se) if se > 0 else np.inf

    def placebo_test(self, i: int, draws: int = 4000, seed: int = 0) -> dict:
        """Does player i move the estimate in any coalition at all? The largest |z| over all 2^(p-1) steps, against its joint distribution."""
        c = contrasts(i, self.players)
        value, se = self.linear(c)
        good = se > 1e-3 * se.max()
        cov = c[good] @ self.cov @ c[good].T
        corr = cov / np.outer(se[good], se[good])
        root, vec = np.linalg.eigh(corr)
        keep = root > 1e-10 * root.max()
        noise = np.random.default_rng(seed).standard_normal((draws, keep.sum())) * np.sqrt(root[keep]) @ vec[:, keep].T
        top = np.abs(noise).max(1)
        z = np.abs(value[good] / se[good]).max()
        return {
            "max_z": float(z),
            "critical": float(np.quantile(top, 0.95)),
            "p": float((1 + (top >= z).sum()) / (1 + draws)),
            "bonferroni": float(stats.norm.isf(0.025 / good.sum())),
        }


def products(columns: np.ndarray, weight: np.ndarray, fold: np.ndarray, folds: int) -> np.ndarray:
    """(folds, k, k): weighted cross products of all columns, one table for each fold. Everything else can be worked out from these."""
    out = np.empty((folds, columns.shape[1], columns.shape[1]))
    for f in range(folds):
        a = columns[fold == f]
        out[f] = a.T @ (a * weight[fold == f][:, None])
    return out


def build(
    blocks: dict[str, np.ndarray],
    treatment: np.ndarray,
    outcomes: dict[str, np.ndarray],
    weight: np.ndarray | None = None,
    cluster: np.ndarray | None = None,
    folds: int = 5,
    seed: int = 0,
    penalty: float = RIDGE,
    learner: Callable | None = None,
    only: list[int] | None = None,
) -> dict[str, Ledger]:
    """One ledger for each outcome. Outcomes may not have gaps: women without an answer have to be left out before.

    learner(train_X, train_targets, train_weight, test_X) -> predictions replaces the ridge regression, for example by boosted trees.
    only: the coalitions to work out (for a quick look). The others stay empty."""
    names, n = list(blocks), len(treatment)
    p = len(names)
    weight = np.ones(n) if weight is None else np.asarray(weight, float) / np.mean(weight)
    cluster = np.arange(n) if cluster is None else np.asarray(cluster)
    fold = folds_by_cluster(cluster, folds, seed)
    x = [standardise(blocks[k], weight) for k in names]
    where, begin = [], 1
    for b in x:
        where.append(np.arange(begin, begin + b.shape[1]))
        begin += b.shape[1]
    design = np.column_stack([np.ones(n), *x])
    target = np.column_stack([treatment, *outcomes.values()]).astype(float)
    code = np.unique(cluster, return_inverse=True)[1]
    groups = code.max() + 1
    order = list(range(2**p) if only is None else only)
    inside = {s: np.concatenate([[0], *[where[j] for j in members(s, p)]]).astype(int) for s in order}
    tau, left_of_d = np.full((2**p, len(outcomes)), np.nan), np.full(2**p, np.nan)
    influence = np.zeros((len(outcomes), 2**p, groups), np.float32)
    spread_d = np.average((treatment - np.average(treatment, weights=weight)) ** 2, weights=weight)
    if learner is None:
        table = products(np.column_stack([design, target]), weight, fold, folds)
        wide, everything = design.shape[1], table.sum(0)
        beta = np.zeros((folds, wide, len(order), target.shape[1]))
        for f in range(folds):
            learn = everything - table[f]
            for k, s in enumerate(order):
                i = inside[s]
                beta[f][i, k] = solve_ridge(learn[np.ix_(i, i)], learn[i, wide:], penalty * learn[0, 0])
    last = ()
    for begin in range(0, len(order), 64):  # 64 coalitions at a time, so that the predictions fit into the memory
        some = order[begin : begin + 64]
        guess = np.empty((n, len(some), target.shape[1]))
        for f in range(folds):
            test, learn = fold == f, fold != f
            if learner is None:
                guess[test] = (design[test] @ beta[f][:, begin : begin + 64].reshape(wide, -1)).reshape(test.sum(), len(some), -1)
                continue
            for k, s in enumerate(some):
                i = inside[s][1:]
                empty = np.average(target[learn], axis=0, weights=weight[learn])
                guess[test, k] = learner(design[np.ix_(learn, i)], target[learn], weight[learn], design[np.ix_(test, i)]) if len(i) else empty
        for k, s in enumerate(some):
            rest = target - guess[:, k]
            d = rest[:, 0]
            bottom = weight @ d**2
            left_of_d[s] = bottom / n / spread_d
            for o in range(len(outcomes)):
                y = rest[:, o + 1]
                tau[s, o] = weight @ (y * d) / bottom
                influence[o, s] = np.bincount(code, weight * (y - tau[s, o] * d) * d / bottom, groups)
            if s == 2**p - 1:
                last = (rest, weight)
    correction = groups / (groups - 1)
    out = {}
    for k, name in enumerate(outcomes):
        a = influence[k].astype(float)
        out[name] = Ledger(names, tau[:, k], correction * a @ a.T, left_of_d, n, groups, (last[0][:, k + 1], last[0][:, 0], last[1]) if last else ())
    return out


def noise_floor(
    blocks: dict[str, np.ndarray], treatment: np.ndarray, outcomes: dict[str, np.ndarray], player: str, shuffles: int = 100,
    weight: np.ndarray | None = None, cluster: np.ndarray | None = None, folds: int = 5, seed: int = 0, penalty: float = RIDGE,
) -> np.ndarray:  # fmt: skip
    """The combinatorial placebo: shuffle one player among the people, so that it can't mean anything any more, and run the whole ledger again.
    Returns the Shapley values that pure noise of the same shape gets: (shuffles, outcomes).

    It is needed, because for a useless player the influence functions of tau(S with i) and tau(S) are the same. Their difference has no
    first-order variance, and an ordinary z-test of the step has no right critical value."""
    names, n = list(blocks), len(treatment)
    p, i = len(names), names.index(player)
    weight = np.ones(n) if weight is None else np.asarray(weight, float) / np.mean(weight)
    fold = folds_by_cluster(np.arange(n) if cluster is None else np.asarray(cluster), folds, seed)
    x = [standardise(blocks[k], weight) for k in names]
    ends = np.cumsum([1, *[b.shape[1] for b in x]])
    where = [np.arange(a, b) for a, b in pairwise(ends)]
    whole = np.column_stack([np.ones(n), *x, treatment, *outcomes.values()]).astype(float)
    targets = np.arange(ends[-1], whole.shape[1])
    table = products(whole, weight, fold, folds)
    everything = table.sum(0)
    without = [s for s in range(2**p) if not s >> i & 1]
    inside = [np.concatenate([[0], *[where[j] for j in members(s, p)]]).astype(int) for s in without]
    share = np.array([factorial(s.bit_count()) * factorial(p - s.bit_count() - 1) / factorial(p) for s in without])
    mine, wide, many = where[i], ends[-1], len(targets)
    # The systems of the coalitions without the player stay the same in every shuffle, so they are solved once. The shuffled player only adds a small block.
    fixed, first = [], np.zeros((folds, wide, len(without), many))
    for f in range(folds):
        learn = everything - table[f]
        for k, a in enumerate(inside):
            system = learn[np.ix_(a, a)]
            system[np.diag_indices_from(system)] += penalty * learn[0, 0]
            system[0, 0] -= penalty * learn[0, 0]
            back = linalg.inv(system, check_finite=False)
            fixed.append(back)
            first[f][a, k] = back @ learn[np.ix_(a, targets)]

    def values(beta: np.ndarray, tables: np.ndarray) -> np.ndarray:
        top, low = np.zeros((len(without), many - 1)), np.zeros(len(without))
        for f in range(folds):
            b, test = beta[f], tables[f]
            cross, square = test[:wide, targets], (test[:wide, :wide] @ b.reshape(wide, -1)).reshape(b.shape)
            bd = b[:, :, 0]
            low += test[targets[0], targets[0]] - 2 * bd.T @ cross[:, 0] + (bd * square[:, :, 0]).sum(0)
            for o in range(1, many):
                by = b[:, :, o]
                top[:, o - 1] += test[targets[0], targets[o]] - bd.T @ cross[:, o] - by.T @ cross[:, 0] + (bd * square[:, :, o]).sum(0)
        return top / low[:, None]

    base = values(first, table)
    draw, out = np.random.default_rng(seed + 1000 * (i + 1)), np.empty((shuffles, len(outcomes)))
    for r in range(shuffles):
        whole[:, mine] = x[i][draw.permutation(n)]
        for f in range(folds):
            here = fold == f
            cross = (whole[np.ix_(here, mine)] * weight[here][:, None]).T @ whole[here]
            table[f][mine] = cross
            table[f][:, mine] = cross.T
        rows, beta = table[:, mine].sum(0), first.copy()
        for f in range(folds):
            learn = rows - table[f][mine]
            size = everything[0, 0] - table[f][0, 0]
            for k, a in enumerate(inside):
                side = learn[:, a].T
                through = fixed[f * len(without) + k] @ side
                block = learn[:, mine] - side.T @ through
                block[np.diag_indices_from(block)] += penalty * size
                own = linalg.solve(block, learn[:, targets] - side.T @ first[f][a, k], assume_a="pos", check_finite=False)
                beta[f][mine, k] = own
                beta[f][a, k] -= through @ own
        out[r] = share @ (values(beta, table) - base)
    return out
