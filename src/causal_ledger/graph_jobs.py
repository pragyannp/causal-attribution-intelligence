"""The steps around the causal graph. Known worlds first, then real proteins whose graph is known, then the women."""

from __future__ import annotations

import re
from itertools import combinations

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy import stats

from . import graph_trials as gt
from . import life_graph as lg
from . import settings as s
from . import shapley_graph as sg
from .features import bends
from .jobs import save, waves

# ---------------------------------------------------------------- known truth


def _useless(seeds: range, n: int) -> pd.DataFrame:
    """Two families of features that never meet. How often is the Shapley value of a stranger called relevant, by the closed form and by the
    ordinary rule of a Wald test, which divides the value by its standard error?"""
    rows = []
    for seed in seeds:
        g = np.random.default_rng([seed, n])
        x = g.standard_normal((n, 6))
        x[:, 1] += 0.8 * x[:, 0]
        x[:, 2] += 0.7 * x[:, 1]
        x[:, 3] += 0.5 * x[:, 2] + 0.4 * x[:, 0]
        x[:, 5] += 0.9 * x[:, 4]
        for kind in ("in a random order", "of another family"):
            t = pd.DataFrame(x, columns=list("abcdef"))
            if kind == "in a random order":
                t["f"] = g.permutation(t.f.to_numpy())
            f = sg.prepare(t)
            _, gain, w = sg.gains(sg.lattice(f), 5, 3)
            law, account = sg.useless(f, 5, 3), sg.shares(f, 3, [0, 1, 2, 4, 5])
            rows.append({"n": n, "seed": seed, "kind": kind, "phi_n": n * (w @ gain), "threshold_n": n * sg.relevance_threshold(law, n), "p": sg.mixture_tail(n * (w @ gain), law), "wald": account.share[5] / account.se[5]})
    return pd.DataFrame(rows)


def run_critical_value() -> None:
    parts = Parallel(n_jobs=s.WORKERS)(delayed(_useless)(range(a, a + 125), n) for n in (300, 3000) for a in range(0, 2000, 125))
    t = pd.concat(parts)
    save(t[t.kind == "in a random order"][["n", "seed", "phi_n", "threshold_n"]], "graph_useless", 4)
    g = t.assign(called=t.p < 0.05, wald_called=t.wald.abs() > 1.96).groupby(["kind", "n"], sort=False)
    save(pd.DataFrame({"runs": g.size(), "called_relevant": g.called.mean(), "wald_calls": g.wald_called.mean(), "seen_95": g.phi_n.quantile(0.95), "threshold": g.threshold_n.mean()}).reset_index(), "graph_critical_value", 4)


def run_known_graphs(seeds: int = 200) -> None:
    jobs = [(seed, n, curved) for curved in (False, True) for n in (500, 2000, 8000) for seed in range(seeds)]
    parts = Parallel(n_jobs=s.WORKERS, batch_size=5)(delayed(gt.one)(*j) for j in jobs)
    t = pd.DataFrame([r for part in parts for r in part])
    t = t[~t.method.str.startswith("rank")]
    save(t.groupby(["curved", "n", "method"], sort=False)[["false_line", "precision", "recall", "distance"]].mean().reset_index().assign(graphs=seeds), "graph_known", 4)


def run_proteins() -> None:
    """7,466 cells of the human immune system, eleven proteins measured in each, and twenty connections that biologists know (Sachs and others, 2005)."""
    d = pd.read_csv(s.RAW / "sachs.2005.logxplus10.jittered.eperimental.continuous.txt", sep="\t")
    names = list(d.columns[:11])
    truth = {(names.index(a), names.index(b)) for a, b in re.findall(r"\d+\. (\w+) --> (\w+)", (s.RAW / "sachs.2005.ground.truth.graph.txt").read_text())}
    t = d[names]
    condition = pd.get_dummies(d[d.columns[11:]].round().astype(int).astype(str).agg("".join, axis=1)).to_numpy(float)[:, 1:]  # which of nine drugs the cells got
    f = sg.prepare(t, {k: bends(t[k]) for k in t}, condition)
    g = sg.lattice(f)
    mine = sg.discover(f, g)
    q = np.linalg.qr(np.column_stack([np.ones(len(t)), condition]))[0]
    rest = t - q @ (q.T @ t.to_numpy())
    known, rows = {frozenset(a) for a in truth}, []
    found = {"Shapley graph": {frozenset(a) for a in mine.arrows} | mine.open, "Shapley value alone": gt.shapley_alone(f, g)}
    for name, alpha in (("PC, 5%", 0.05), ("PC, 1%", 0.01)):
        arrows, free = gt.pc(rest, alpha)
        found[name] = {frozenset(a) for a in arrows} | free
    for name, lines in found.items():
        rows.append({"method": name, "lines": len(lines), "known": len(lines & known), "not_known": len(lines - known), "missed": len(known - lines)})
    save(pd.DataFrame(rows), "graph_proteins")
    phi = sg.shapley(g)
    save(pd.DataFrame([{"first": names[i], "second": names[j], "found": frozenset((i, j)) in found["Shapley graph"], "known": frozenset((i, j)) in known, "phi": phi[i, j], "phi_back": phi[j, i]} for i, j in g.pairs]), "graph_proteins_lines", 5)


# ---------------------------------------------------------------- the women


def _half(seed: int) -> dict:
    w = lg.people()
    villages = w.cluster.unique()
    some = np.random.default_rng(100 + seed).choice(villages, len(villages) // 2, replace=False)
    f = lg.features(w[w.cluster.isin(some)].reset_index(drop=True))
    g = sg.discover(f, None, lg.TIER, look=6, threads=2)
    return {"lines": {frozenset(a) for a in g.arrows} | g.open, "arrows": g.arrows}


def run_graph_halves(rounds: int = 40) -> None:
    """Does the graph come back in random halves of the villages? Lines, and the directions that the survey itself decides."""
    out = Parallel(n_jobs=3)(delayed(_half)(k) for k in range(rounds))
    rows = []
    for i, j in combinations(range(len(lg.NAMES)), 2):
        rows.append({"first": lg.NAMES[i], "second": lg.NAMES[j], "line": np.mean([frozenset((i, j)) in r["lines"] for r in out]),
                     "forward": np.mean([(i, j) in r["arrows"] for r in out]), "back": np.mean([(j, i) in r["arrows"] for r in out])})  # fmt: skip
    save(pd.DataFrame(rows).assign(halves=rounds), "graph_halves", 4)


def _variant(name: str) -> dict:
    w = lg.people()
    if name.endswith("wave"):
        w = w[waves(w) == (name == "second wave")].reset_index(drop=True)
    f = lg.features(w, weighted=name == "survey weights")
    g = sg.discover(f, None, lg.TIER, look=6, threads=2)
    return {"variant": name, "women": len(w), "lines": {frozenset(a) for a in g.arrows} | g.open}


def run_graph_variants() -> None:
    out = Parallel(n_jobs=2)(delayed(_variant)(k) for k in ("survey weights", "first wave", "second wave"))
    rows = []
    for r in out:
        for i, j in combinations(range(len(lg.NAMES)), 2):
            rows.append({"variant": r["variant"], "women": r["women"], "first": lg.NAMES[i], "second": lg.NAMES[j], "line": frozenset((i, j)) in r["lines"]})
    save(pd.DataFrame(rows), "graph_variants")


def run_graph() -> None:
    """The graph itself. Every number on the picture and on the website comes from the tables written here."""
    w = lg.people()
    f = lg.features(w)
    g = sg.lattice(f)
    phi, least = sg.shapley(g), sg.direct(g)
    found = sg.discover(f, g, lg.TIER, judge=lg.trees(w, f, threads=3), threads=4)
    lines, p = found.lines, f.p
    # step 1, the Shapley test for each ordered pair
    wide = {pair: lg.crowding(f, *pair) for pair in g.pairs}
    rows = []
    for i in range(p):
        for j in range(p):
            if i == j:
                continue
            law = sg.useless(f, i, j, most=600) * wide[tuple(sorted((i, j)))]
            rows.append({"from": f.names[i], "to": f.names[j], "phi": phi[i, j], "direct": max(least[i, j], 0), "threshold": sg.relevance_threshold(law, f.n), "p": sg.mixture_tail(f.n * phi[i, j], law)})
    pairs = pd.DataFrame(rows)
    pairs["p_holm"] = sg.holm(pairs.p.to_numpy())
    save(pairs, "graph_shapley", 7)
    # step 3, the order of a life gives the arrows. Inside one stage a line stays open, because the colliders of this survey don't pass their
    # own exam below: where the order is known, they find it hardly better than a coin
    halves = pd.read_csv(s.REPORTS / "graph_halves.csv").set_index(["first", "second"])
    kept = {frozenset((r.i, r.j)) for r in lines.itertuples() if r.line}
    arrows = {(a, b) if lg.TIER[a] < lg.TIER[b] else (b, a) for a, b in map(sorted, kept) if lg.TIER[a] != lg.TIER[b]}
    into = {frozenset(a): a for a in arrows}
    others = lambda c: "; ".join(f.names[k] for k in range(p) if c >> k & 1)
    z = lambda v: float(stats.norm.isf(np.maximum(v, 1e-300) / 2)) if v == v else np.nan  # a p value on the scale of standard errors
    out = []
    for r in lines.itertuples():
        a = into.get(frozenset((r.i, r.j)))
        h = halves.loc[(r.first, r.second)]
        there = [sg.gains(g, a_, b_) for a_, b_ in ((r.i, r.j), (r.j, r.i))]
        gain, back = (float(v[1][np.searchsorted(v[0], r.coalition)]) for v in there)
        out.append({"first": r.first, "second": r.second, "gain_weakest": gain, "gain_back": back, "z_weakest": z(r.p_weakest), "others_in": others(r.coalition), "z_trees": z(r.p_judge), "p_holm": r.p_holm, "line": r.line,
                    "from": f.names[a[0]] if a else "", "to": f.names[a[1]] if a else "", "in_halves": h.line, "direction_in_halves": max(h.forward, h.back)})  # fmt: skip
    save(pd.DataFrame(out), "graph_lines")
    # the account of each feature
    rows, nodes = [], []
    for j, name in enumerate(f.names):
        causes = sorted(a for a, b in arrows if b == j)
        t = sg.shares(f, j, causes)
        rows += [{"from": f.names[i], "to": name, **t.loc[i].to_dict()} for i in causes]
        node = lg.NODES[name]
        nodes.append({"feature": name, "label": node.label, "stage": lg.STAGES[node.stage], "unit": node.unit, "mean": f.score[:, j].mean(), "spread": f.score[:, j].std(), "causes": len(causes), "foreseen_by_causes": t.share.sum(), "foreseen_by_all": 1 - float(g.left[(1 << p) - 1 & ~(1 << j), j])})
    save(pd.DataFrame(rows), "graph_arrows")
    save(pd.DataFrame(nodes).assign(women=f.n), "graph_nodes", 5)
    # does the survey know the order of a life, if nobody tells it?
    blind, _ = sg.orient(p, kept, sg.separating(lines), None)
    rows = [{"from": f.names[a], "to": f.names[b], "stage_from": lg.TIER[a], "stage_to": lg.TIER[b]} for a, b in sorted(blind) if lg.TIER[a] != lg.TIER[b]]
    save(pd.DataFrame(rows).assign(right=lambda t: t.stage_from < t.stage_to), "graph_blind_order")
    # the whole lattice of a few pairs, one that stays and others that go
    rows, edge = [], np.geomspace(1e-7, 0.2, 121)
    for a, b in (("violence", "infection"), ("childhood", "violence"), ("drinking", "violence"), ("schooling", "violence"), ("wealth", "violence")):
        gain = sg.gains(g, f.names.index(a), f.names.index(b))[1]
        height = np.histogram(np.maximum(gain, 1e-7), bins=edge)[0]
        rows += [{"from": a, "to": b, "gain_from": edge[m], "gain_to": edge[m + 1], "coalitions": int(height[m])} for m in range(120) if height[m]]
    save(pd.DataFrame(rows), "graph_coalitions", 9)


def run_graph_controls() -> None:
    """The graph says what has to be held fixed for an effect of the violence, namely its direct causes. How far does that lead, compared with
    holding everything that came earlier, and with holding his control as well, which belongs to the same marriage as the violence?"""
    w = lg.people()
    f = lg.features(w)
    d = lg.NAMES.index("violence")
    causes = pd.read_csv(s.REPORTS / "graph_arrows.csv").query("to == 'violence'")["from"].tolist()
    earlier = [k for k in lg.NAMES if lg.NODES[k].stage < lg.NODES["violence"].stage]
    rows = []
    for y in ("infection", "bmi", "haemoglobin"):
        for held, names in (("the place and the background", []), ("the causes that the graph names", causes), ("everything earlier", earlier), ("everything earlier and his control", [*earlier, "control"])):
            effect, se = sg.effect(f, d, lg.NAMES.index(y), [lg.NAMES.index(k) for k in names])
            rows.append({"outcome": y, "held_fixed": held, "features": "; ".join(names), "effect": effect, "se": se, "women": f.n})
    save(pd.DataFrame(rows), "graph_controls", 5)
