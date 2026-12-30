"""The same question asked in other ways. If only one method found the effect, it would belong to the method."""

from __future__ import annotations

from functools import partial

import numpy as np

from .ledger import build, folds_by_cluster


def _boost(x, t, w, z, leaves=8, rounds=80, rate=0.1, jobs=3, choice=False):
    import lightgbm as lgb

    q = {"num_leaves": leaves, "learning_rate": rate, "min_child_samples": 100, "bagging_fraction": 0.7, "bagging_freq": 1, "feature_fraction": 0.4, "lambda_l2": 5,
         "max_bin": 63, "num_threads": jobs, "verbose": -1, "seed": 0, "objective": "binary" if choice else "l2"}  # fmt: skip
    columns = lgb.Dataset(x, free_raw_data=False, params=q).construct()
    out = []
    for j in range(t.shape[1]):
        columns.set_label(t[:, j]).set_weight(w)
        out.append(lgb.train(q, columns, rounds).predict(z))
    return np.column_stack(out)


def trees(**settings):
    """Boosted trees as the learner of the background, in place of the ridge regression."""
    return partial(_boost, **settings)


def forest(x, t, w, z):
    from sklearn.ensemble import ExtraTreesRegressor

    return ExtraTreesRegressor(100, min_samples_leaf=20, max_features=0.3, n_jobs=3, random_state=0).fit(x, t, sample_weight=w).predict(z)


def doubly_robust(x: np.ndarray, d: np.ndarray, y: np.ndarray, w: np.ndarray, cluster: np.ndarray, seed: int = 0, cut: float = 0.02) -> dict:
    """AIPW: the average effect for everybody and for those who were hurt, without the assumption that it is the same for all.
    It weighs every woman by her own chance of having been hurt. These chances are never written down anywhere."""
    w = w / w.mean()
    fold, n = folds_by_cluster(cluster, 5, seed), len(d)
    chance, one, zero = np.empty(n), np.empty(n), np.empty(n)
    for f in range(5):
        t, k = fold != f, fold == f
        chance[k] = _boost(x[t], d[t, None], w[t], x[k], choice=True)[:, 0]
        for arm, into in ((1, one), (0, zero)):
            a = t & (d == arm)
            into[k] = _boost(x[a], y[a, None], w[a], x[k], rounds=60)[:, 0]
    inside = (chance > cut) & (chance < 1 - cut)
    chance = chance.clip(cut, 1 - cut)
    code = np.unique(cluster, return_inverse=True)[1]
    out = {"outside_overlap": float(1 - np.average(inside, weights=w))}
    everybody = one - zero + d * (y - one) / chance - (1 - d) * (y - zero) / (1 - chance)
    hurt = d * (y - zero) - (1 - d) * chance / (1 - chance) * (y - zero)
    for name, score, base in (("everybody", everybody, np.ones(n)), ("hurt", hurt, d)):
        value = w @ score / (w @ base)
        by = np.bincount(code, w * (score - value * base)) / (w @ base)
        out[name], out[name + "_se"] = float(value), float(np.sqrt(by @ by))
    edges = np.quantile(chance, np.linspace(0, 1, 11))
    ten = np.clip(np.searchsorted(edges, chance, "right") - 1, 0, 9)
    out["promised"] = [float(np.average(chance[ten == j], weights=w[ten == j])) for j in range(10)]
    out["seen"] = [float(np.average(d[ten == j], weights=w[ten == j])) for j in range(10)]
    return out


def within(groups: np.ndarray, *columns: np.ndarray, w: np.ndarray) -> list[np.ndarray]:
    """Takes the group's own mean off every column: only people of the same group are compared with each other."""
    code = np.unique(groups, return_inverse=True)[1]
    size = np.bincount(code, w)
    out = []
    for c in columns:
        c = np.asarray(c, float)
        wide = c.reshape(len(c), -1)
        mean = np.column_stack([np.bincount(code, w * wide[:, j]) / size for j in range(wide.shape[1])])
        out.append((wide - mean[code]).reshape(c.shape))
    return out


def same_group(x: np.ndarray, d: np.ndarray, y: np.ndarray, w: np.ndarray, groups: np.ndarray, penalty: float) -> tuple[float, float]:
    """The adjusted effect between people of the same group, for example women who spoke to the same interviewer. Controls, treatment and
    outcome all lose the group's mean, and the error counts the groups as clusters."""
    x, d, y = within(groups, x, d, y, w=w)
    return build({"all": x}, d, {"y": y}, w, groups, penalty=penalty)["y"].effect
