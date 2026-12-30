import numpy as np
import pytest

from causal_ledger import second_opinion as so
from causal_ledger.ledger import build
from causal_ledger.sensitivity import as_strong_as, bias, robustness


def test_same_group_removes_what_a_group_has_in_common():
    g = np.random.default_rng(3)
    who = np.repeat(np.arange(200), 20)
    habit = g.standard_normal(200)[who]  # an interviewer who hears more of everything
    x = g.standard_normal((4000, 2)) + habit[:, None]
    d = habit + x[:, 0] + g.standard_normal(4000)
    y = 0.4 * d + 2 * habit + x[:, 1] + g.standard_normal(4000)
    w = np.ones(4000)
    value, se = so.same_group(x, d, y, w, who, 1e-3)
    assert abs(value - 0.4) < 4 * se
    assert build({"x": x}, d, {"y": y}, w, who)["y"].effect[0] > 0.6


def test_within_gives_every_group_the_mean_zero():
    g = np.random.default_rng(0)
    who, w = g.integers(0, 9, 300), g.uniform(0.5, 2, 300)
    (a, b) = so.within(who, g.standard_normal((300, 3)), g.standard_normal(300), w=w)
    for k in range(9):
        np.testing.assert_allclose(w[who == k] @ a[who == k], 0, atol=1e-9)
        assert w[who == k] @ b[who == k] == pytest.approx(0, abs=1e-9)


def test_doubly_robust_finds_an_effect_for_a_binary_treatment():
    g = np.random.default_rng(5)
    x = g.standard_normal((5000, 3))
    d = (g.uniform(size=5000) < 1 / (1 + np.exp(-x[:, 0]))).astype(float)
    y = 0.5 * d + x[:, 0] + g.standard_normal(5000)
    out = so.doubly_robust(x, d, y, np.ones(5000), np.arange(5000))
    assert abs(out["everybody"] - 0.5) < 0.15
    assert abs(out["hurt"] - 0.5) < 0.15
    np.testing.assert_allclose(out["promised"], out["seen"], atol=0.12)


def test_a_hidden_confounder_of_the_named_strength_takes_the_effect_to_zero():
    g = np.random.default_rng(1)
    a, b = g.standard_normal((2, 4000))
    d = a + b + g.standard_normal(4000)
    y = 0.2 * d + a + b + g.standard_normal(4000)
    blocks = {"a": a, "b": b}
    book = build(blocks, d, {"y": y})["y"]
    r = robustness(book)
    assert bias(book, r, r) == pytest.approx(abs(book.effect[0]), rel=1e-6)
    assert robustness(book, sure=True) < r
    rows = as_strong_as(blocks, d, y, book, np.ones(4000), np.arange(4000))
    assert [r["player"] for r in rows] == ["a", "b"]
    assert all(r["explains_violence"] > 0.2 for r in rows)
