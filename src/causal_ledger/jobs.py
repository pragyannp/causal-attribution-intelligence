"""Every step of the project. Each one writes its results into reports/, and all texts and pictures take their numbers from there."""

from __future__ import annotations

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from . import benchmarks, decide, features, graph, monitor, sensitivity, simulate, survey
from . import second_opinion as so
from . import settings as s
from .ledger import build, noise_floor

MAIN = {**s.OUTCOMES, **s.PLACEBO}
TWO_SIDED = lambda z: 2 * decide.stats.norm.sf(np.abs(z))


def save(table: pd.DataFrame, name: str, digits: int = 6) -> pd.DataFrame:
    s.REPORTS.mkdir(parents=True, exist_ok=True)
    table.round(digits).to_csv(s.REPORTS / f"{name}.csv", index=False)
    return table


def ready(outcome: str, frame: pd.DataFrame | None = None, how=survey.dated) -> tuple:
    d = how(survey.women(), outcome) if frame is None else frame
    w = d.weight.to_numpy(float)
    return d, features.players(d), d.exposed.to_numpy(float), d[outcome].to_numpy(float), w / w.mean(), d.cluster.to_numpy()


def _all(work, names, jobs: int | None = None) -> list:
    return Parallel(n_jobs=jobs or s.WORKERS)(delayed(work)(k) for k in names)


# ---------------------------------------------------------------- known truth


def run_simulations() -> None:
    parts = Parallel(n_jobs=s.WORKERS)(delayed(simulate.coverage)(range(a, a + 250)) for a in range(0, 2000, 250))
    t = pd.concat(parts)
    t["held"], t["held_independent"] = t.miss.abs() < 1.96 * t.se, (t.miss.abs() < 1.96 * t.se_independent).where(t.se_independent.notna())
    g = t.groupby("what", sort=False)
    save(pd.DataFrame({"runs": g.size(), "bias": g.miss.mean(), "real_error": g.miss.std(), "promised_error": g.se.mean(), "promised_if_independent": g.se_independent.mean(),
                       "held": g.held.mean(), "held_if_independent": g.held_independent.mean()}).reset_index(), "simulation_coverage")  # fmt: skip
    known = simulate.cancelling()
    names = ["nobody", "other", "cancel", "both"]
    save(pd.DataFrame({"coalition": names, "tau": known["tau"]}), "simulation_cancelling_truth")
    save(pd.concat(Parallel(n_jobs=s.WORKERS)(delayed(_cancel)(range(a, a + 100)) for a in range(0, 400, 100))), "simulation_cancelling")
    save(simulate.bad_control(20_000, 1), "simulation_bad_control")
    save(pd.concat(Parallel(n_jobs=s.WORKERS)(delayed(_size)(range(a, a + 125)) for a in range(0, 1000, 125))), "simulation_noise")


def _cancel(seeds: range) -> pd.DataFrame:
    rows = []
    for seed in seeds:
        blocks, d, y = simulate.cancelling_people(2000, seed)
        book = build(blocks, d, {"y": y}, seed=seed)["y"]
        phi, se = book.shapley()
        test = book.placebo_test(1, draws=1000, seed=seed)
        rows.append(
            {"seed": seed, "phi": phi[1], "z_phi": phi[1] / se[1], "max_z": test["max_z"], "p_placebo_test": test["p"], "agreement": book.agreement(1), "kappa": book.kappa(1)}
        )
    return pd.DataFrame(rows)


def _size(seeds: range) -> pd.DataFrame:
    """The useless player: how often does an ordinary z-test cry wolf, and how often the shuffled placebo? Both should do it in 5 of 100 cases."""
    rows = []
    for seed in seeds:
        blocks, d, y = simulate.people(600, seed)
        blocks["noise"] = np.random.default_rng(seed + 9000).standard_normal((600, 12))  # a wide player of pure noise
        book = build(blocks, d, {"y": y}, seed=seed)["y"]
        phi, se = book.shapley()
        floor = noise_floor(blocks, d, {"y": y}, "noise", shuffles=59, seed=seed)[:, 0]
        centre = np.median(floor)
        rows.append(
            {
                "seed": seed,
                "phi": phi[2],
                "se": se[2],
                "p_wald": TWO_SIDED(phi[2] / se[2]),
                "p_shuffled": (1 + (np.abs(floor - centre) >= abs(phi[2] - centre)).sum()) / 60,
                "floor": np.quantile(np.abs(floor), 0.95),
            }
        )
    return pd.DataFrame(rows)


def run_benchmarks() -> None:
    trial, mixed = benchmarks.training()
    y = trial.groupby("treated").earned_1978
    truth, error = float(y.mean().diff().iloc[-1]), float(np.sqrt((y.var() / y.size()).sum()))
    books = {"The experiment itself": benchmarks.training_ledger(trial, penalty=1e-2), "Trainees against the population survey": benchmarks.training_ledger(mixed)}
    for low in (0.01, 0.02, 0.05):
        books[f"The same, only people with a chance above {low:.0%}"] = benchmarks.training_ledger(benchmarks.alike(mixed, low), penalty=1e-2)
    books["401(k) plan and savings"] = benchmarks.savings_ledger(benchmarks.savings())
    rows, tall = [], []
    for name, b in books.items():
        phi, se = b.shapley()
        rows.append(
            {
                "example": name,
                "people": b.n,
                "raw": b.raw[0],
                "raw_se": b.raw[1],
                "effect": b.effect[0],
                "se": b.effect[1],
                "truth": np.nan if "401" in name else truth,
                "truth_se": np.nan if "401" in name else error,
            }
        )
        tall += [
            {"example": name, "player": k, "phi": p, "se": e, "agreement": b.agreement(i), "kappa": b.kappa(i), "z": p / e} for i, (k, p, e) in enumerate(zip(b.names, phi, se))
        ]
    save(pd.DataFrame(rows), "benchmarks", 2)
    save(pd.DataFrame(tall), "benchmarks_ledger", 4)


# ---------------------------------------------------------------- the survey


def run_explore() -> None:
    w = survey.women()
    q, hurt = w.weight, w.violence
    share = lambda m: survey.share(hurt[m], q[m])
    rows = [("All ever-married women of the module, 15 to 49", len(w), share(hurt.notna())), ("18 to 49, as in the official report", int((w.age >= 18).sum()), share(w.age >= 18))]
    rows += [("In towns and cities", int((w.village == 0).sum()), share(w.village == 0)), ("In villages", int((w.village == 1).sum()), share(w.village == 1))]
    save(pd.DataFrame(rows, columns=["who", "women", "share_hurt"]), "prevalence")
    five = pd.qcut(w.wealth.rank(method="first"), 5, labels=["poorest fifth", "second", "middle", "fourth", "richest fifth"])
    cuts = {
        "Her schooling": pd.cut(w.school_years, [-1, 0, 5, 9, 11, 30], labels=["none", "1 to 5 years", "6 to 9", "10 or 11", "12 and more"]),
        "The household's wealth": five,
        "Her childhood home": w.father_beat_mother.map({0: "father didn't beat her mother", 1: "father beat her mother", 2: "doesn't know"}),
        "His drinking": w.his_drinking.map({0: "doesn't drink", 1: "drinks, never drunk", 2: "sometimes drunk", 3: "often drunk"}),
        "Age at marriage": pd.cut(w.age_married, [0, 14, 17, 20, 24, 60], labels=["under 15", "15 to 17", "18 to 20", "21 to 24", "25 and more"]),
    }
    rows = []
    for what, groups in cuts.items():
        for name in pd.Series(groups).astype("category").cat.categories:
            m = (groups == name).to_numpy()
            rows.append({"what": what, "group": name, "women": int(m.sum()), "share_hurt": share(m), "share_symptoms": survey.share(w.sti[m & w.sti.notna()], q[m & w.sti.notna()]),
                         "height": survey.share(w.height[m & w.height.notna()], q[m & w.height.notna()])})  # fmt: skip
    save(pd.DataFrame(rows), "explore_groups")
    first = w[(w.violence == 1) & w.first_after.notna()]
    when = first.first_after.map(
        lambda a: (
            "before the marriage"
            if a == 95
            else "she doesn't remember"
            if a == 98
            else "first year"
            if a == 0
            else "second year"
            if a == 1
            else "third year"
            if a == 2
            else "4th to 5th year"
            if a < 5
            else "6th to 10th year"
            if a < 10
            else "later"
        )
    )
    order = ["before the marriage", "first year", "second year", "third year", "4th to 5th year", "6th to 10th year", "later", "she doesn't remember"]
    save(pd.DataFrame([{"when": k, "women": int((when == k).sum()), "share": survey.share(when == k, first.weight)} for k in order]), "explore_first_time")
    save(pd.DataFrame([{"outcome": o, "label": {**MAIN, **s.TELLING}[o], "answers": int(w[o].notna().sum()), "dated": len(d := survey.dated(w, o)), "dated_hurt": int(d.exposed.sum()), "moment": survey.LANDMARKS[o]} for o in [*MAIN, *s.TELLING]]), "explore_outcomes")  # fmt: skip


def _tries(o: str) -> pd.DataFrame:
    d, b, t, y, w, c = ready(o)
    spread = np.average((y - np.average(y, weights=w)) ** 2, weights=w)
    tries = {f"ridge, penalty {p:g}": {"penalty": p} for p in s.PENALTIES} | {"boosted trees": {"learner": so.trees()}, "random forest": {"learner": so.forest}}
    rows = []
    for name, more in tries.items():
        book = build(b, t, {o: y}, w, c, only=[255], **more)[o]
        ry, rd, _ = book.residuals
        rows.append(
            {
                "outcome": o,
                "learner": name,
                "r2_violence": 1 - book.left_of_d[-1],
                "r2_outcome": 1 - np.average(ry**2, weights=w) / spread,
                "effect": book.effect[0],
                "se": book.effect[1],
            }
        )
    return pd.DataFrame(rows)


def run_tries() -> None:
    t = save(pd.concat(_all(_tries, MAIN, 3)), "tries")
    ridge = t[t.learner.str.startswith("ridge")]
    best = ridge.assign(both=ridge.r2_violence + ridge.r2_outcome).groupby("learner").both.mean().idxmax()
    assert best == f"ridge, penalty {s.PENALTY:g}", f"{best} predicts best, so settings.PENALTY has to change"


def _ledger(o: str) -> tuple:
    d, b, t, y, w, c = ready(o)
    book = build(b, t, {o: y}, w, c, penalty=s.PENALTY)[o]
    phi, se = book.shapley()
    closed, closed_se = book.linear(np.eye(256)[-1] - np.eye(256)[0])
    plain = build(b, t, {o: y}, None, c, only=[0, 255], penalty=s.PENALTY)[o]
    e = ready(o, how=survey.ever)
    ever = build(e[1], e[2], {o: e[3]}, e[4], e[5], only=[0, 255], penalty=s.PENALTY)[o]
    other = so.doubly_robust(np.column_stack(list(b.values())), t, y, w, c)
    same = so.same_group(np.column_stack(list(b.values())), t, y, w, d.interviewer.to_numpy(), s.PENALTY)
    row = {"outcome": o, "label": {**MAIN, **s.TELLING}[o], "women": len(d), "hurt": int(t.sum()), "base": np.average(y[t == 0], weights=w[t == 0]), "with_violence": np.average(y[t == 1], weights=w[t == 1]),
           "raw": book.raw[0], "raw_se": book.raw[1], "effect": book.effect[0], "se": book.effect[1], "closed": closed, "closed_se": closed_se, "left_of_violence": book.left_of_d[-1],
           "unweighted_raw": plain.raw[0], "unweighted": plain.effect[0], "unweighted_se": plain.effect[1], "ever_raw": ever.raw[0], "ever": ever.effect[0], "ever_se": ever.effect[1],
           "same_interviewer": same[0], "same_interviewer_se": same[1], "everybody": other["everybody"], "everybody_se": other["everybody_se"], "those_hurt": other["hurt"], "those_hurt_se": other["hurt_se"],
           "outside_overlap": other["outside_overlap"], "robustness": sensitivity.robustness(book), "robustness_sure": sensitivity.robustness(book, True)}  # fmt: skip
    lines = []
    for i, k in enumerate(book.names):
        test = book.placebo_test(i)
        lines.append(
            {
                "outcome": o,
                "player": k,
                "phi": phi[i],
                "se": se[i],
                "agreement": book.agreement(i),
                "kappa": book.kappa(i),
                **test,
                "certified": abs(phi[i] / se[i]) > book.kappa(i) * test["bonferroni"],
            }
        )
    coalitions = pd.DataFrame({"outcome": o, "coalition": range(256), "tau": book.tau, "se": np.sqrt(np.diag(book.cov)), "left_of_violence": book.left_of_d})
    strong = pd.DataFrame(sensitivity.as_strong_as(b, t, y, book, w, c, penalty=s.PENALTY)).assign(outcome=o)
    chance = pd.DataFrame({"outcome": o, "tenth": range(1, 11), "promised": other["promised"], "seen": other["seen"]})
    return row, pd.DataFrame(lines), coalitions, strong, chance


def run_ledger() -> None:
    out = _all(_ledger, [*MAIN, *s.TELLING], 3)
    table = pd.DataFrame([r[0] for r in out])
    asked = table.outcome.isin(s.OUTCOMES)
    table["p"] = TWO_SIDED(table.effect / table.se)
    table.loc[asked, "p_holm"] = decide.holm(table.p[asked].to_numpy())
    table.loc[asked, "verdict"] = table[asked].apply(decide.verdict, axis=1)
    save(table, "outcomes")
    for k, name in enumerate(["ledger", "coalitions", "as_strong_as", "chances"], 1):
        save(pd.concat([r[k] for r in out]), name)


def _floor(job: tuple) -> pd.DataFrame:
    o, player, shuffles = job
    d, b, t, y, w, c = ready(o)
    f = noise_floor(b, t, {o: y}, player, shuffles, w, c, penalty=s.PENALTY)[:, 0]
    return pd.DataFrame({"outcome": o, "player": player, "shuffle": range(shuffles), "phi": f})


def run_placebo() -> None:
    """Each of the eight players shuffled among the women, for every outcome."""
    parts = _all(_floor, [(o, k, 60) for o in MAIN for k in s.PLAYERS])
    save(placebo_table(save(pd.concat(parts), "placebo_shuffles", 7), pd.read_csv(s.REPORTS / "ledger.csv")), "placebo")


def placebo_table(shuffles: pd.DataFrame, ledger: pd.DataFrame) -> pd.DataFrame:
    """Each real row of the ledger beside its shuffled copies. Outcomes that weren't shuffled are left out."""
    real = ledger.set_index(["outcome", "player"]).phi
    rows = []
    for key, x in shuffles.groupby(["outcome", "player"], sort=False).phi:
        middle = x.median()
        as_far = ((x - middle).abs() >= abs(real[key] - middle)).sum()
        rows.append({"outcome": key[0], "player": key[1], "middle": middle, "floor": x.abs().quantile(0.95), "phi": real[key], "p_shuffled": (1 + as_far) / (1 + len(x))})
    return pd.DataFrame(rows)


def _old(o: str) -> list[dict]:
    """What my first version called controls, added one after the other to the right ones."""
    d, b, t, y, w, c = ready(o)
    steps = {
        "The eight circumstances": None,
        "and how controlling he is": d.controlling.fillna(0).to_numpy(),
        "and emotional violence": d.emotional.fillna(0).to_numpy(),
        "and whether she is afraid of him": features.groups(d.afraid),
        "and whether she was asked about help": np.column_stack([d.asked_about_help, d.sought_help]),
    }
    rows, extra = [], []
    for name, x in steps.items():
        if x is not None:
            extra.append(np.asarray(x, float).reshape(len(d), -1))
        more = b | ({"old": np.column_stack(extra)} if extra else {})
        book = build(more, t, {o: y}, w, c, only=[2 ** len(more) - 1], penalty=s.PENALTY)[o]
        rows.append({"outcome": o, "controls": name, "effect": book.effect[0], "se": book.effect[1], "left_of_violence": book.left_of_d[-1]})
    return rows


def run_first_version() -> None:
    save(pd.DataFrame([r for part in _all(_old, ["sti", "care", "height"], 3) for r in part]), "first_version")


def _trees(o: str) -> pd.DataFrame:
    d, b, t, y, w, c = ready(o)
    book = build(b, t, {o: y}, w, c, learner=so.trees(jobs=4))[o]
    phi, se = book.shapley()
    return pd.DataFrame({"outcome": o, "player": [*book.names, "raw", "effect"], "phi": [*phi, book.raw[0], book.effect[0]], "se": [*se, book.raw[1], book.effect[1]]})


def run_trees() -> None:
    """The whole ledger once more with boosted trees. It takes about an hour, so it isn't part of 'all'."""
    save(pd.concat(_all(_trees, ["sti", "care"], 2)), "ledger_with_trees")


def run_graph() -> None:
    t = graph.table(survey.dated(survey.women(), "sti"))
    save(graph.steady(t), "graph")


def _for_whom(job: tuple) -> dict:
    name, group, mask = job
    d = survey.dated(survey.women(), "sti")
    d, b, t, y, w, c = ready("sti", d[mask(d)])
    book = build(b, t, {"sti": y}, w, c, only=[0, 255], penalty=s.PENALTY)["sti"]
    return {
        "what": name,
        "group": group,
        "women": len(d),
        "hurt": int(t.sum()),
        "base": np.average(y[t == 0], weights=w[t == 0]),
        "raw": book.raw[0],
        "effect": book.effect[0],
        "se": book.effect[1],
    }


def run_for_whom() -> None:
    jobs = [("Where she lives", "town or city", lambda d: d.village == 0), ("Where she lives", "village", lambda d: d.village == 1),
            ("Her age", "15 to 29", lambda d: d.age < 30), ("Her age", "30 to 39", lambda d: d.age.between(30, 39)), ("Her age", "40 to 49", lambda d: d.age >= 40),
            ("Wealth", "poorer half", lambda d: d.wealth < d.wealth.median()), ("Wealth", "richer half", lambda d: d.wealth >= d.wealth.median()),
            ("Her schooling", "none", lambda d: d.school_years == 0), ("Her schooling", "1 to 9 years", lambda d: d.school_years.between(1, 9)), ("Her schooling", "10 years and more", lambda d: d.school_years >= 10)]  # fmt: skip
    save(pd.DataFrame([_for_whom(j) for j in jobs]), "for_whom")


def waves(d: pd.DataFrame) -> pd.Series:
    """The survey went through India in two waves: 17 states and 5 territories until January 2020, the others from then until spring 2021."""
    return (d.interviewed.groupby(d.state).transform("max") > 1441).astype(int)


def _wave(o: str) -> tuple:
    d = survey.dated(survey.women(), o)
    second = waves(d)
    books = []
    for k in (0, 1):
        _, b, t, y, w, c = ready(o, d[second == k])
        books.append(build(b, t, {o: y}, w, c, penalty=s.PENALTY)[o])
    test = monitor.same_ledger(*books)
    rows = [{"outcome": o, "wave": k + 1, "women": x.n, "raw": x.raw[0], "effect": x.effect[0], "se": x.effect[1]} for k, x in enumerate(books)]
    both = [{"outcome": o, "row": n, "first": a, "first_se": ea, "second": b2, "second_se": eb, "z": z} for n, a, ea, b2, eb, z in
            zip([*books[0].names, "effect"], [*books[0].shapley()[0], books[0].effect[0]], [*books[0].shapley()[1], books[0].effect[1]], [*books[1].shapley()[0], books[1].effect[0]], [*books[1].shapley()[1], books[1].effect[1]], test["z"])]  # fmt: skip
    return rows, both, {"outcome": o, "chi2": test["chi2"], "p": test["p"]}


def run_waves() -> None:
    """The unseen part: the second wave are other states, asked a year later. And the watch, tried on faults that were put in on purpose."""
    out = _all(_wave, MAIN, 3)
    save(pd.DataFrame([r for o in out for r in o[0]]), "waves")
    save(pd.DataFrame([r for o in out for r in o[1]]), "waves_ledger")
    save(pd.DataFrame([o[2] for o in out]), "waves_test")
    d, b, t, y, w, c = ready("sti")
    h = ready("height")
    fits = lambda blocks, k: build(blocks, k[2], {"x": k[3]}, k[4], k[5], only=[0, 2 ** len(blocks) - 1], penalty=s.PENALTY)["x"]
    good = fits(b, (d, b, t, y, w, c))
    placebo = fits(h[1], h)
    singles = {k: d[k].to_numpy(float) for k in ["father_beat_mother", "his_drinking", "school_years", "wealth", "age", "state"]}
    old = b | {"old": features.first_version(d)}
    broken = fits(old, (d, old, t, y, w, c))
    thin = {"his work alone": features.groups(h[0].his_work)}
    cases = {
        "As it is": monitor.alarms(good, placebo, singles, t),
        "With the controls of my first version": monitor.alarms(broken, placebo, singles | {"asked_about_help": d.asked_about_help.to_numpy(float)}, t),
        "With almost no controls": monitor.alarms(good, fits(thin, h), singles, t),
    }
    save(pd.concat([v.assign(case=k) for k, v in cases.items()]), "alarms")


def run_decide() -> None:
    d, b, t, y, w, c = ready("sti")
    table = pd.read_csv(s.REPORTS / "outcomes.csv", index_col="outcome")
    effect = table.loc["sti"]
    out = decide.asking(t, y, w) | {
        "more_in_1000_hurt": 1000 * effect.effect, "more_in_1000_hurt_low": 1000 * (effect.effect - 1.96 * effect.se), "more_in_1000_hurt_high": 1000 * (effect.effect + 1.96 * effect.se),
        "share_of_their_symptoms": effect.effect / effect.with_violence, "share_of_all_symptoms": float(np.average(t, weights=w)) * effect.effect / float(np.average(y, weights=w)),
    }  # fmt: skip
    save(pd.DataFrame([out]), "asking")
    hurt = d[d.exposed == 1]
    alike = decide.alikeness(hurt.sti.to_numpy(float), hurt.cluster.to_numpy())
    save(pd.DataFrame([decide.trial(effect.with_violence, change, max(alike, 0.01), m) for change in (0.02, 0.03, 0.04) for m in (30, 60)]), "trial")


def run_evals() -> None:
    from .evals import check

    table = check()
    save(table, "evals", 4)
    print(table.to_string(index=False))
    if not table.passed.all():
        raise SystemExit("Not every check is passed")
