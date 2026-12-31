"""python scripts/check_the_texts.py [projects.json of the website] : works out the numbers of the README, the model card, the memo and the web page
from reports/, and looks whether they really stand there. After a new run it says which sentences have to change."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

HOME = Path(__file__).resolve().parent.parent
WORDS = {3: "three", 7: "seven", 8: "eight", 11: "eleven", 14: "14"}


def read(name: str, key=None) -> pd.DataFrame:
    return pd.read_csv(HOME / "reports" / f"{name}.csv", index_col=key)


def signed(v: float, digits: int = 1) -> str:
    text = f"{abs(v):,.{digits}f}"
    return ("−" if v < 0 else "+") + text


def facts() -> list[tuple[str, str]]:
    """Which texts (r README, c model card, m memo, w web page), and what has to stand in them."""
    out = []
    o, book, who = read("outcomes", "outcome"), read("ledger").set_index(["outcome", "player"]), read("prevalence", "who")
    sti, care, home, height = (o.loc[k] for k in ("sti", "care", "home", "height"))
    wide = lambda r, unit=100, digits=1: f"±{1.96 * unit * r.se:.{digits}f}"

    # the women
    all_women, official = who.iloc[0], who.loc["18 to 49, as in the official report"]
    out += [("rcmw", f"{all_women.women:,.0f}"), ("r", f"{100 * all_women.share_hurt:.1f}%"), ("rc", f"{sti.women:,.0f}")]
    assert round(10 * all_women.share_hurt) == 3 and abs(official.share_hurt - 0.293) < 0.005, "'three in ten' has to change"

    # the causal graph
    lines, test, arrows, known, blind = read("graph_lines"), read("graph_shapley"), read("graph_arrows"), read("graph_known"), read("graph_blind_order")
    pair = test.assign(pair=[" ".join(sorted(x)) for x in zip(test["from"], test.to, strict=True)]).groupby("pair").p_holm.min()
    stand, held = lines[lines.line], read("graph_controls").query("outcome == 'infection'").set_index("held_fixed").effect
    causes = arrows[arrows.to == "violence"].set_index("from")
    assert set(causes.index) == {"childhood", "drinking", "age", "marriage"}, "the direct causes of the violence have changed"
    assert arrows[arrows["from"] == "violence"].to.tolist() == ["infection"], "what the violence leads to has changed"
    loose = lines[lines.line & lines["from"].isna() & ((lines["first"] == "violence") | (lines.second == "violence"))]
    assert set(loose["first"]) | set(loose.second) == {"violence", "control", "accepts", "say"}, "the open lines of the violence have changed"
    ours, usual = known[known.method == "Shapley graph"], known[known.method == "PC, 5%"]
    share = lambda k: f"{100 * causes.share[k]:.1f}%"
    out += [
        ("rcw", f"{read('graph_nodes').women[0]:,}"), ("rw", f"{(pair < 0.05).sum()} of {len(lines)} pairs"), ("rw", f"{len(stand)} lines"), ("r", f"{stand['from'].notna().sum()} of the {len(stand)} lines"),
        ("rcw", f"{blind.right.sum()} of {len(blind)}"), ("r", f"{(stand.in_halves >= 0.9).sum()} of the {len(stand)} lines"), ("rw", share("childhood")), ("rw", share("drinking")), ("r", share("age")), ("r", share("marriage")),
        ("rcw", f"{100 * ours.false_line.max():.1f}%"), ("rcw", f"{100 * usual.false_line.min():.1f} to {100 * usual.false_line.max():.1f}%"), ("rc", f"{100 * ours[ours.curved].recall.min():.0f} to {100 * ours[ours.curved].recall.max():.1f}%"),
        ("r", f"**{100 * held['the causes that the graph names']:.1f}**"), ("w", f"{100 * held['the causes that the graph names']:.1f} points"), ("r", f"| {100 * held['everything earlier']:.1f} |"),
    ]  # fmt: skip

    # eight outcomes, before and after
    for k, r in o.iterrows():
        if isinstance(r.verdict, str):
            raw, after = signed(100 * r.raw), signed(100 * r.effect)
            out.append(("r", f"| {raw} | **{after}** ({wide(r)})" if k == "sti" else f"| {raw} | {after} ({wide(r)}) | {r.verdict}"))
    assert sti.verdict == "the violence itself" and care.verdict == home.verdict == "the circumstances" and o.verdict["unplanned"] == "open"
    out += [
        ("r", f"{signed(100 * care.raw)} points | **{signed(100 * care.effect)}** ({wide(care)})"),
        ("r", f"{signed(100 * sti.raw)} points | **{signed(100 * sti.effect)}** ({wide(sti)})"),
        ("r", f"{signed(height.raw, 2)} cm | **{signed(height.effect, 2)}** ({wide(height, 1, 2)})"),
        ("c", f"**{signed(height.effect, 2)} cm** ({wide(height, 1, 2)}) | {signed(height.raw, 2)} cm"),
        ("w", f"{-height.raw:.2f} cm smaller"),
        ("w", f"with all eight circumstances it’s {-height.effect:.2f}"),
        ("w", f"{100 * care.raw:.0f} → {100 * care.effect:.0f}"),
        ("w", f"Of {100 * home.raw:.1f} points nothing is left"),
        ("r", f"it's {100 * sti.same_interviewer:.1f} (±{196 * sti.same_interviewer_se:.1f})"),
        ("w", f"it’s {100 * sti.same_interviewer:.1f}."),
        ("rmw", f"{100 * sti.base:.0f}"),
        ("rmw", f"{100 * sti.with_violence:.0f}"),
        ("m", f"by {100 * care.raw:.0f} points"),
        ("m", f"account for {-100 * care.closed:.0f} of them"),
        ("w", f"take {-100 * care.closed:.0f} of them away"),
    ]
    assert round(100 * home.effect) == 0 and round(100 * sti.same_interviewer) == 4 and round(100 * sti.effect) == 6, "'4 to 6' has to change"

    ways = {k: 100 * care[k] for k in ("same_interviewer", "unweighted", "ever", "everybody")}
    out += [("r", f"leave between {min(ways.values()):.1f} and {max(ways.values()):.1f} points"), ("r", f"({ways['unweighted']:.1f})"), ("r", f"({ways['ever']:.1f})"), ("r", f"({ways['everybody']:.1f})")]
    sure = [k for k in ways if ways[k] > 196 * care[f"{k}_se"]]
    assert sure == ["unweighted", "ever", "everybody"] and round(min(ways.values())) == 1 and round(max(ways.values())) == 5, "'other ways of asking say 1 to 5' has to change"
    assert max(care.everybody / care.raw, care.unweighted / care.unweighted_raw, care.ever / care.ever_raw) < 0.4, "'more than 60% of the gap' has to change"

    # the lines of the ledger
    care_row, high = (lambda p: 100 * abs(book.phi["care", p])), (lambda p: abs(book.phi["height", p]))
    out += [
        ("r", f"the place {care_row('place'):.1f}, wealth {care_row('wealth'):.1f}, her schooling {care_row('schooling'):.1f}, age and marriage {care_row('marriage'):.1f}, the husband's work {care_row('husband'):.1f}"),
        ("r", f"her childhood home {-100 * book.phi['sti', 'childhood']:.1f}, his drinking {-100 * book.phi['sti', 'drinking']:.1f}"),
        ("r", f"wealth {high('wealth'):.2f}, the place {high('place'):.2f}, the husband's work {high('husband'):.2f}"),
    ]
    tau = 100 * read("coalitions").query("outcome == 'care'").set_index("coalition").tau
    out.append(("w", f"Her schooling alone takes {tau[0] - tau[1 << 2]:.1f} points"))
    assert abs(tau[255] - tau[255 - (1 << 2)]) < 0.1, "'as the last of the eight it takes nothing' has to change"

    hidden = book.loc[("height", "marriage")]
    out += [("rw", f"{hidden.phi:.2f} cm")]
    assert round(hidden.max_z) == 7, "'one of its steps is 7 standard errors long' has to change"

    # the placebos
    thyroid, asthma = o.loc["thyroid"], o.loc["asthma"]
    out += [("r", f"{signed(100 * thyroid.effect)} points ({wide(thyroid)})"), ("rc", f"{signed(100 * asthma.effect)} points ({wide(asthma)})")]
    assert abs(thyroid.effect / thyroid.se) < 1.96 < abs(asthma.effect / asthma.se), "which placebo passes has to change"
    quiet = read("placebo").query("outcome == 'care' and p_shuffled > 0.05").player.tolist()
    assert quiet == ["drinking"], "'seven real lines, and his drinking' has to change"

    # known truths
    held, cancel, b = read("simulation_coverage"), read("simulation_cancelling"), read("benchmarks", "example")
    assert held.held.round(2).between(0.94, 0.96).all()
    noise = held.set_index("what").loc["noise"]
    assert 18 < noise.promised_if_independent / noise.real_error < 23, "'twenty times' has to change"
    caught, by_value = int((cancel.p_placebo_test < 0.05).sum()), (cancel.z_phi.abs() > 1.96).mean()
    out += [("r", f"{caught} of {len(cancel)} runs, the Shapley value alone in {100 * by_value:.0f} of 100"), ("rcw", f"{held.runs[0]:,}")]
    job, plan = b.loc["Trainees against the population survey"], b.loc["401(k) plan and savings"]
    rows = read("benchmarks_ledger").set_index(["example", "player"]).phi
    out += [
        ("rcw", f"{job.effect:,.0f}"), ("rcw", f"{job.truth:,.0f}"), ("rcw", f"{-job.raw:,.0f}"), ("rc", f"(±{1.96 * job.se:,.0f})"),
        ("rw", f"{plan.raw:,.0f}"), ("rw", f"{plan.effect:,.0f}"), ("r", f"(±{1.96 * plan.se:,.0f})"), ("r", f"{-rows['401(k) plan and savings', 'Income']:,.0f}"),
        ("w", f"{rows['Trainees against the population survey', 'Earlier earnings']:,.0f} dollars of the gap"),
    ]  # fmt: skip
    assert 0.25 < abs(job.effect - job.truth) / job.truth_se < 0.4, "'a third of a standard error' has to change"

    # other states, other learners, hidden causes, the first version
    w, tries, strong = read("waves", ["outcome", "wave"]), read("tries", ["outcome", "learner"]), read("as_strong_as").query("outcome == 'sti'").set_index("player")
    one, two, second = 100 * w.effect["sti", 1], 100 * w.effect["sti", 2], w.loc[("care", 2)]
    out += [("rc", f"{one:.1f} and {two:.1f}"), ("w", f"{two:.1f} points, after {one:.1f} in the first"), ("r", f"{100 * second.effect:.1f} of {100 * second.raw:.1f} points stay ({wide(second)})"), ("r", f"First against second wave | {one:.1f} and {two:.1f} points")]
    assert round(100 * second.effect) == 4 and round(100 * second.raw) == 10 and 0.5 < 1 - second.effect / second.raw < 0.6, "'in the second wave 4 of 10 points stay, a little more than half goes back' has to change"
    out += [("r", f"Boosted trees | {100 * tries.effect['sti', 'boosted trees']:.1f} points"), ("c", f"**{100 * tries.effect['sti', 'boosted trees']:.1f} points**")]
    out += [("rcw", f"{WORDS[int(strong.times_as_strong_to_erase['childhood'])]} times as strong as her childhood home")]
    first = read("first_version").query("outcome == 'sti'")
    out += [("rw", f"{100 * first.left_of_violence.iloc[-1]:.0f}% of")]
    assert round(100 * first.effect.iloc[-1]) == -2, "'plus 6 into minus 2' has to change"

    # where to ask, and the trial
    a, trial, groups = read("asking").iloc[0], read("trial").set_index(["change", "per_clinic"]), read("explore_groups", "group").share_hurt
    share, others = 100 * a.hurt_among_complaints, 100 * a.hurt_among_others
    out += [("rmw", f"{share:.0f} "), ("rw", f"{others:.0f} "), ("m", f"{100 - share:.0f} haven't"), ("r", f"{a.more_in_1000_hurt:.0f} of 1,000 hurt women"), ("r", f"({a.more_in_1000_hurt_low:.0f} to {a.more_in_1000_hurt_high:.0f})")]
    assert trial.clinics_each[0.04, 30] == 299 and round(trial.similar.iloc[0], 2) == 0.23, "'nearly 300 clinics' has to change"
    beaten, peaceful = 100 * groups["father beat her mother"], 100 * groups["father didn't beat her mother"]
    out += [("w", f"{beaten:.0f}% of the daughters"), ("w", f"elsewhere {peaceful:.0f}%")]
    chance = read("chances").query("outcome == 'sti'")
    assert (chance.promised - chance.seen).abs().max() < 0.025, "'right to within about 2 points' has to change"
    begin = read("explore_first_time").set_index("when").share
    assert begin[["before the marriage", "first year", "second year", "third year"]].sum() > 0.5, "'most of it begins in the first three years' has to change"

    # the machinery
    evals, rules = read("evals"), read("cleaning_log")
    assert evals.passed.all(), "an eval has failed"
    out += [("rw", f"{len(evals)} "), ("r", f"{WORDS[len(rules)].capitalize()} decisions"), ("w", f"{WORDS[len(rules)]} decisions")]
    return out


def web_text(path: str) -> str:
    page = next(p for p in json.loads(Path(path).read_text(encoding="utf-8")) if p["slug"] == "reproductive-health")
    return json.dumps(page, ensure_ascii=False)


def main() -> None:
    texts = {k: (HOME / f).read_text(encoding="utf-8") for k, f in {"r": "README.md", "c": "MODEL_CARD.md", "m": "reports/memo.md"}.items()}
    if len(sys.argv) > 1:
        texts["w"] = web_text(sys.argv[1])
    wrong, checked = [], 0
    for where, what in facts():
        for k in where:
            if k in texts:
                checked += 1
                if what not in texts[k]:
                    wrong.append(f"{k}: {what}")
    print(f"{checked} numbers looked up, {len(wrong)} missing", *wrong, sep="\n   ")
    sys.exit(bool(wrong))


if __name__ == "__main__":
    main()
