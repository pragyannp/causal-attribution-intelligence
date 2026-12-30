import numpy as np
import pandas as pd
import pytest

from causal_ledger import decide, features, graph, jobs, simulate
from causal_ledger import settings as s
from causal_ledger.ledger import build


def test_the_formula_of_the_truth_fits_many_invented_people():
    blocks, d, y = simulate.people(60_000, 1)
    np.testing.assert_allclose(build(blocks, d, {"y": y})["y"].tau, simulate.truth(), atol=0.02)


def test_a_cancelling_control_has_no_shapley_value_and_is_noticed_all_the_same():
    known = simulate.cancelling()
    assert known["phi"][1] == pytest.approx(0, abs=1e-9)
    assert abs(known["tau"][2] - known["tau"][0]) > 0.05
    blocks, d, y = simulate.cancelling_people(4000, 1)
    book = build(blocks, d, {"y": y})["y"]
    assert book.placebo_test(1)["p"] < 0.01
    assert book.agreement(1) < 0.4


def test_a_consequence_of_the_treatment_ruins_the_effect():
    t = simulate.bad_control(8000, 2).set_index("controls")
    assert abs(t.effect.iloc[0] - 0.3) < 4 * t.se.iloc[0]
    assert t.effect.iloc[2] < 0
    a, b, v = 1.0, 1.0, 0.25
    assert t.effect.iloc[2] == pytest.approx(0.3 - b * (a + b * 0.3) / (b**2 + v), abs=0.06)  # the formula in the paper
    assert t.left_of_treatment.iloc[1] < 0.4


def test_first_draft_took_too_wide_errors():
    blocks, d, y = simulate.people(1500, 4)
    book = build(blocks, d, {"y": y})["y"]
    assert simulate.as_if_independent(book)[2] > 10 * book.shapley()[1][2]


def test_holm_and_the_rule():
    np.testing.assert_allclose(decide.holm(np.array([0.01, 0.04, 0.03])), [0.03, 0.06, 0.06])
    row = lambda **k: pd.Series({"raw": 0.13, "raw_se": 0.02, "effect": 0.02, "se": 0.016, "closed": -0.11, "closed_se": 0.01, "p_holm": 0.8} | k)
    assert decide.verdict(row()) == decide.CIRCUMSTANCES
    assert decide.verdict(row(effect=0.06, se=0.006, closed=-0.01, p_holm=0.0)) == decide.VIOLENCE
    assert decide.verdict(row(raw=0.01, effect=0.0)) == decide.NO_GAP
    assert decide.verdict(row(effect=0.05, se=0.02)) == decide.OPEN


def test_likeness_inside_a_place():
    g = np.random.default_rng(0)
    place = np.repeat(np.arange(400), 10)
    y = g.standard_normal(400)[place] * 0.5 + g.standard_normal(4000)
    assert decide.alikeness(y, place) == pytest.approx(0.2, abs=0.05)
    small, large = decide.trial(0.16, 0.04, 0.01, 30), decide.trial(0.16, 0.04, 0.2, 30)
    assert large["clinics_each"] > 3 * small["clinics_each"]


def test_splines_are_straight_at_the_ends_and_mark_gaps():
    x = pd.Series([*np.linspace(0, 10, 200), np.nan])
    b = features.bends(x)
    assert b.shape == (201, 5) and b[-1, -1] == 1
    end = b[195:200, 1:-1]
    np.testing.assert_allclose(np.diff(end, 2, axis=0), 0, atol=1e-6)


def test_graph_keeps_the_order_of_a_life():
    pytest.importorskip("causallearn")
    g = np.random.default_rng(1)
    n = 3000
    t = pd.DataFrame({k: g.standard_normal(n) for group in graph.TIERS for k in group})
    t["Violence"] += t["His drinking"]
    t["Infection or symptoms"] += t["Violence"]
    found = graph.search(t[[k for group in graph.TIERS for k in group]])
    assert ("Violence", "Infection or symptoms", True) in found
    assert ("His drinking", "Violence", True) in found
    assert not any(a == "Violence" and b in ("His drinking", "Wealth") for a, b, _ in found)


def test_the_service():
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient

    from causal_ledger.api import app

    blocks, d, y = simulate.people(600, 3)
    client = TestClient(app)
    table = {"treatment": d.tolist(), "outcome": y.tolist(), "players": {k: [v.tolist()] for k, v in blocks.items()}}
    answer = client.post("/ledger", json=table).json()
    assert sum(r["push"] for r in answer["ledger"]) == pytest.approx(answer["effect"] - answer["raw"])
    assert not answer["warnings"]
    table["players"]["asked only the treated"] = [(d + 0.1 * np.random.default_rng(0).standard_normal(600)).tolist()]
    assert client.post("/ledger", json=table).json()["warnings"]
    assert client.post("/ledger", json=table | {"outcome": [0.0]}).status_code == 422
    assert client.get("/health").json() == {"status": "ok"}


def test_settings_fit_together():
    from causal_ledger import survey

    assert set(survey.LANDMARKS) == set(s.OUTCOMES | s.PLACEBO | s.TELLING)
    assert s.PENALTY in s.PENALTIES


def test_a_real_row_far_from_its_shuffled_copies_stands_out_and_others_dont():
    noise = np.random.default_rng(0).normal(0, 0.001, 59)
    shuffles = pd.concat([pd.DataFrame({"outcome": "a", "player": p, "phi": noise}) for p in ("strong", "nothing")])
    real = pd.DataFrame({"outcome": ["a", "a", "never shuffled"], "player": ["strong", "nothing", "strong"], "phi": [0.02, 0.0001, 0.5]})
    out = jobs.placebo_table(shuffles, real).set_index("player")
    assert len(out) == 2
    assert out.p_shuffled["strong"] == pytest.approx(1 / 60)
    assert out.p_shuffled["nothing"] > 0.5
