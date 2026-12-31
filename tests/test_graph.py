"""The Shapley graph, on small worlds whose graph is known."""

from itertools import combinations

import numpy as np
import pandas as pd
import pytest

from causal_ledger import graph_trials as gt
from causal_ledger import life_graph as lg
from causal_ledger import shapley_graph as sg
from causal_ledger.features import bends


def small_world(n=4000, seed=1) -> pd.DataFrame:
    """a leads to b, b leads to c, and both c and the stranger d lead to e."""
    g = np.random.default_rng(seed)
    a, d = g.standard_normal((2, n))
    b = 0.8 * a + g.standard_normal(n)
    c = 0.7 * b + g.standard_normal(n)
    e = 0.6 * c + 0.6 * d + g.standard_normal(n)
    return pd.DataFrame({"a": a, "b": b, "c": c, "d": d, "e": e})


@pytest.fixture(scope="module")
def book():
    f = sg.prepare(small_world())
    return f, sg.lattice(f)


def test_the_lattice_is_what_ordinary_regressions_say(book):
    f, g = book
    t = small_world().to_numpy()
    for j in range(5):
        others = [k for k in range(5) if k != j]
        for size in range(5):
            for s in combinations(others, size):
                x = np.column_stack([np.ones(len(t)), t[:, s]])
                left = t[:, j] - x @ np.linalg.lstsq(x, t[:, j], rcond=None)[0]
                assert g.left[sum(1 << k for k in s), j] == pytest.approx(left.var() / t[:, j].var(), abs=1e-5)


def test_blocks_of_columns_are_left_out_and_taken_in_together():
    g = np.random.default_rng(2)
    t = pd.DataFrame(g.standard_normal((800, 4)), columns=list("abcd"))
    t["d"] += t.a**2 + t.b
    f = sg.prepare(t, {k: t[[k]].to_numpy() ** 2 for k in "abc"})
    left = sg.lattice(f).left
    x = np.column_stack([np.ones(800), t.a, t.a**2, t.b, t.b**2])
    rest = t.d - x @ np.linalg.lstsq(x, t.d, rcond=None)[0]
    assert left[0b0011, 3] == pytest.approx(rest.var(ddof=0) / t.d.var(ddof=0), abs=1e-5)


def test_the_values_of_a_feature_add_up_to_all_that_is_explained(book):
    _, g = book
    phi = sg.shapley(g)
    for j in range(5):
        assert phi[:, j].sum() == pytest.approx(1 - g.left[31 & ~(1 << j), j], abs=1e-5)


def test_gains_cannot_cancel_and_the_value_says_connected_and_the_smallest_gain_directly_connected(book):
    f, g = book
    assert min(sg.gains(g, i, j)[1].min() for i in range(5) for j in range(5) if i != j) > -1e-6
    phi, least = sg.shapley(g), sg.direct(g)
    a, b, c, d = range(4)
    assert phi[a, c] > 0.02 and least[a, c] < 1e-3  # connected by way of b
    assert phi[b, c] > 0.02 and least[b, c] > 0.02  # connected directly
    s, gain, _ = sg.gains(g, a, d)
    assert phi[a, d] > 1e-3 and gain[s == 0][0] < 1e-3 < gain[s == 0b10000][0]  # strangers, until their common consequence is known


def test_the_critical_value_is_the_one_that_shuffling_finds():
    g = np.random.default_rng(3)
    t = small_world(600)
    f = sg.prepare(t)
    law = sg.useless(f, 3, 2)
    seen = []
    for _ in range(300):
        t["d"] = g.permutation(t.d.to_numpy())
        _, gain, w = sg.gains(sg.lattice(sg.prepare(t[["a", "b", "c", "d"]])), 3, 2)
        seen.append(600 * (w @ gain))
    law4 = sg.useless(sg.prepare(t[["a", "b", "c", "d"]]), 3, 2)
    assert np.mean(seen) == pytest.approx(law4.sum(), rel=0.25)
    assert 0.02 < np.mean([sg.mixture_tail(v, law4) < 0.05 for v in seen]) < 0.09
    assert sg.mixture_tail(600 * sg.relevance_threshold(law, 600), law) == pytest.approx(0.05, abs=1e-3)


def test_the_tail_of_a_weighted_sum():
    g = np.random.default_rng(4)
    w = np.array([0.7, 0.2, 0.05, 0.05])
    drawn = g.chisquare(1, (400_000, 4)) @ w
    for t, near in ((1.0, 0.015), (2.5, 0.004), (5.0, 0.002)):  # it has to be right where a decision is taken, out in the tail
        assert sg.mixture_tail(t, w) == pytest.approx((drawn > t).mean(), abs=near)
    assert sg.mixture_tail(3.841, np.ones(1)) == pytest.approx(0.05, abs=1e-3)


def test_the_graph_of_the_small_world_is_found(book):
    f, g = book
    found = sg.discover(f, g)
    assert {frozenset(a) for a in found.arrows} | found.open == {frozenset(k) for k in ((0, 1), (1, 2), (2, 4), (3, 4))}
    assert {(2, 4), (3, 4)} <= found.arrows  # a collider gives its direction away
    assert found.open == {frozenset((0, 1)), frozenset((1, 2))}  # a chain does not
    told = sg.discover(f, g, tier=[0, 1, 2, 2, 3])
    assert told.arrows == {(0, 1), (1, 2), (2, 4), (3, 4)} and told.parents(4) == [2, 3]


def test_a_bent_relation_is_a_line_too():
    g = np.random.default_rng(8)
    a, c = g.standard_normal((2, 3000))
    t = pd.DataFrame({"a": a, "b": a**2 + g.standard_normal(3000), "c": c})
    f = sg.prepare(t, {k: bends(t[k]) for k in t})
    a_, b_ = sg.rests(f, 0, f.firsts[[0, 1]]).T
    assert abs(sg.z_of(a_, b_, f.cluster)) < 3  # a straight look sees nothing
    found = sg.discover(f)
    assert {frozenset(k) for k in found.arrows} | found.open == {frozenset((0, 1))}


def test_false_lines_are_rare():
    false = 0
    for seed in range(40):
        t, arrows = gt.world(np.random.default_rng(seed), 800, p=6)
        found = sg.discover(sg.prepare(t))
        false += bool(({frozenset(a) for a in found.arrows} | found.open) - {frozenset(a) for a in arrows})
    assert false <= 5  # two are expected if the promise of 5 in 100 is used up


def test_arrows_never_close_a_circle():
    g = np.random.default_rng(5)
    for _ in range(200):
        lines = {frozenset(k) for k in combinations(range(6), 2) if g.random() < 0.6}
        apart = {frozenset(k): int(g.integers(64)) & ~(1 << k[0] | 1 << k[1]) for k in combinations(range(6), 2) if frozenset(k) not in lines}
        arrows, free = sg.orient(6, lines, apart, list(g.integers(0, 4, 6)))
        assert {frozenset(a) for a in arrows} | free == lines
        reach = np.zeros((6, 6), int)
        for a, b in arrows:
            reach[a, b] = 1
        assert np.trace(np.linalg.matrix_power(np.eye(6, dtype=int) + reach, 6)) == 6


def test_causes_share_out_what_they_explain_and_effects_come_in_natural_units():
    t = small_world(20_000).assign(e=lambda t: 10 * t.e)
    f = sg.prepare(t)
    account = sg.shares(f, 4, [2, 3])
    assert account.share.sum() == pytest.approx(1 - sg.lattice(f).left[0b01100, 4], abs=1e-5)
    np.testing.assert_allclose(account.effect, [6, 6], atol=0.3)
    assert (abs(account.effect - 6) < 4 * account.effect_se).all()


def test_neighbours_widen_the_errors():
    g = np.random.default_rng(6)
    place = np.repeat(np.arange(200), 10)
    a, b = g.standard_normal((2, 200))
    a, b = a[place] + 0.1 * g.standard_normal(2000), b[place] + 0.1 * g.standard_normal(2000)
    alone = sg.z_of(a, b, np.arange(2000))
    assert abs(sg.z_of(a, b, place)) < abs(alone) / 2


def test_the_known_part_of_a_drawn_graph():
    arrows, free = gt.pattern(3, {(0, 2), (1, 2)})
    assert arrows == {(0, 2), (1, 2)} and not free
    arrows, free = gt.pattern(3, {(0, 1), (1, 2)})
    assert not arrows and len(free) == 2


def test_the_graph_of_a_life(women, monkeypatch):
    monkeypatch.setattr(lg.survey, "women", lambda: women)
    w = lg.people()
    assert len(w) > 200 and list(lg.table(w)) == lg.NAMES
    f = lg.features(w)
    assert f.n == len(w) and f.p == 18 and f.score[:, lg.NAMES.index("violence")].max() == 1
    assert np.abs(f.column.mean(0)).max() < 1e-8  # the background, and with it the mean, is taken out
    assert sorted(lg.TIER) == lg.TIER
    assert lg.NODES["schooling"].stage < lg.NODES["marriage"].stage < lg.NODES["violence"].stage < lg.NODES["infection"].stage


def test_a_feature_that_never_changes_is_refused():
    with pytest.raises(ValueError, match="never changes"):
        sg.prepare(pd.DataFrame({"a": np.arange(50.0), "b": np.ones(50)}))


def test_the_service_draws_a_graph():
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient

    from causal_ledger.api import app

    client, t = TestClient(app), small_world(1500)
    table = {"features": {k: t[k].tolist() for k in t}, "order": {"a": 0, "b": 1, "c": 2, "d": 2, "e": 3}}
    answer = client.post("/graph", json=table).json()
    assert {(r["from"], r["to"]) for r in answer["arrows"]} == {("a", "b"), ("b", "c"), ("c", "e"), ("d", "e")} and not answer["open_lines"]
    test = {(r["from"], r["to"]): r for r in answer["shapley_test"]}
    assert test["a", "c"]["shapley_value"] > test["a", "c"]["critical_value"]  # relevant, and still no line of its own
    assert client.post("/graph", json={"features": {"a": t.a.tolist(), "b": t.a.tolist()}}).status_code == 422
