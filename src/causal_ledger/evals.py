"""Evals: what has to be true before anybody follows this ledger. GitHub reads this list after every change.

All limits were written down after the first results were known, so they guard against a later change that breaks something.
They are no proof that the first version was good. That is what the simulations, the experiment and the placebo are for."""

from __future__ import annotations

import pandas as pd

from . import settings as s


def check() -> pd.DataFrame:
    read = lambda name, key=None: pd.read_csv(s.REPORTS / f"{name}.csv", index_col=key)
    held, noise, cancel = read("simulation_coverage").held, read("simulation_noise"), read("simulation_cancelling")
    b, rows_b = read("benchmarks", "example"), read("benchmarks_ledger", "example")
    o, w, first = read("outcomes", "outcome"), read("waves", ["outcome", "wave"]), read("prevalence", "who")
    job, chance, tries = b.loc["Trainees against the population survey"], read("chances"), read("tries", ["outcome", "learner"])
    z = lambda k: abs(o.effect[k] / o.se[k])
    gap = abs(w.effect["sti", 1] - w.effect["sti", 2]) / (w.se["sti", 1] ** 2 + w.se["sti", 2] ** 2) ** 0.5
    rows = [
        ("Known truth", "Worst of the 95% intervals: how often it holds the truth", held.min(), ">=", 0.93),
        ("Known truth", "A shuffled, useless control is called useful this often (should be 5%)", (noise.p_shuffled <= 0.0501).mean(), "<=", 0.07),
        ("Known truth", "A control whose pushes cancel is still noticed this often", (cancel.p_placebo_test < 0.05).mean(), ">=", 0.95),
        ("The experiment", "Miss of the ledger against the real experiment, in standard errors of the experiment", abs(job.effect - job.truth) / job.truth_se, "<=", 1),
        ("The experiment", "Largest row when nothing has to be explained, in standard errors", rows_b.loc["The experiment itself"].z.abs().max(), "<=", 2.58),
        ("The survey", "Share of women hurt, against the official 29.3% (points)", 100 * abs(first.share_hurt["18 to 49, as in the official report"] - 0.293), "<=", 0.5),
        ("The placebos", "Effect on her height, in standard errors", z("height"), "<=", 1.96),
        ("The placebos", "Effect on thyroid disorder as she tells it, in standard errors", z("thyroid"), "<=", 1.96),
        ("The controls", "Smallest share of the violence that the controls don't already know", o.left_of_violence.min(), ">=", 0.5),
        ("The controls", "Largest gap between promised and seen shares of violence", (chance.promised - chance.seen).abs().max(), "<=", 0.06),
        ("Infections", "Lower end of the 95% interval, in points", 100 * (o.effect["sti"] - 1.96 * o.se["sti"]), ">=", 1),
        ("Infections", "Lower end between women with the same interviewer, in points", 100 * (o.same_interviewer["sti"] - 1.96 * o.same_interviewer_se["sti"]), ">=", 1),
        ("Infections", "First against second wave of states, in standard errors", gap, "<=", 1.96),
        ("Infections", "Boosted trees against ridge regression, in points", 100 * abs(tries.effect["sti", "boosted trees"] - o.effect["sti"]), "<=", 1),
    ]  # fmt: skip
    table = pd.DataFrame(rows, columns=["topic", "what", "value", "sign", "limit"])
    table["passed"] = [bool(v <= m if k == "<=" else v >= m) for v, k, m in zip(table.value, table.sign, table.limit)]
    return table
