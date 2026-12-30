import numpy as np
import pandas as pd

from causal_ledger import features, monitor, survey
from causal_ledger import settings as s
from causal_ledger.ledger import build


def test_codes_become_gaps_and_never_a_category(raw, women):
    assert len(women) == len(raw)
    assert women.anaemia.isin([0, 1]).all()
    assert (women.anaemia.to_numpy() == (raw.v457 <= 2).to_numpy()).all()  # mild isn't moderate, whatever the alphabet says
    assert women.height.dropna().between(100, 220).all() and women.height.isna().sum() == (raw.v438 > 9000).sum()
    assert women.his_school_years.isna().sum() == (raw.v715 == 98).sum()
    assert women.care.isna().sum() == (raw.m14_1 == 98).sum()
    assert women.loss.notna().all()


def test_the_order_of_drinking_is_the_order_of_drinking(raw, women):
    assert (women.his_drinking.to_numpy()[(raw.d113 == 1) & (raw.d114 == 1)] == 3).all()  # the survey's 1 means often
    assert (women.his_drinking.to_numpy()[(raw.d113 == 1) & (raw.d114 == 2)] == 2).all()
    assert (women.his_drinking.to_numpy()[raw.d113 == 0] == 0).all()


def test_women_who_never_married_are_left_out(raw):
    more = pd.concat([raw, raw.head(5).assign(v501=0.0)], ignore_index=True)
    assert len(survey.clean(more)) == len(raw)


def test_the_violence_comes_before_the_outcome(women):
    for outcome in s.OUTCOMES | s.PLACEBO:
        d = survey.dated(women, outcome)
        day = survey.landmark(d, outcome)
        first = d[d.exposed == 1]
        assert (first.began + 11 < day[first.index]).all()
        assert (d.married < day).all()
        late = d[(d.exposed == 0) & (d.violence == 1)]
        assert (late.began >= day[late.index]).all()
        assert d[outcome].notna().all()
    forgotten = women[(women.violence == 1) & (women.first_after == 98)]
    assert not set(forgotten.index) & set(survey.dated(women, "sti").index)


def test_the_cleaning_log_counts(raw, women):
    log = survey.log(raw, women).set_index("what").women
    assert log["Husband's schooling: code 97, 98 or a gap"] == (raw.v715 == 98).sum()
    assert log["Hurt, but she doesn't remember when it began"] == ((raw.d106 == 1) & (raw.d109 == 98)).sum()


def test_players_have_no_gaps_and_no_column_that_points_at_somebody(women):
    blocks = features.players(women)
    assert list(blocks) == list(s.PLAYERS)
    for b in blocks.values():
        assert np.isfinite(b).all() and len(b) == len(women)
    marks = features.groups(pd.Series([1] * 500 + [2] * 300 + [3] * 7))
    assert marks.shape[1] == 3 and marks.sum(0).min() == 7  # seven people are only found as "something rare"


def test_the_watch_sees_a_question_that_only_the_hurt_were_asked(women):
    d = survey.dated(women, "sti")
    blocks = features.players(d)
    t, y = d.exposed.to_numpy(), d.sti.to_numpy(float) + np.random.default_rng(0).standard_normal(len(d))
    book = build(blocks, t, {"y": y})["y"]
    quiet = monitor.alarms(book, None, {"schooling": d.school_years.to_numpy(float)}, t)
    loud = monitor.alarms(book, None, {"asked_about_help": d.asked_about_help.to_numpy(float)}, t)
    assert not quiet.alarm.any()
    assert loud.alarm.iloc[1]
    same = monitor.same_ledger(book, book)
    assert same["chi2"] < 1e-12 and same["p"] > 0.99
