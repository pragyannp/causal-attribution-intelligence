"""python scripts/stages_for_website.py <engine/minis.js> : puts the project's numbers into the line `const VIOLENCE = ...` of the website's small drawings."""

import json
import re
import sys
from pathlib import Path

import pandas as pd

HOME = Path(__file__).resolve().parent.parent


def main() -> None:
    read = lambda name, key=None: pd.read_csv(HOME / "reports" / f"{name}.csv", index_col=key)
    o, w, t, a = read("outcomes", "outcome"), read("waves", ["outcome", "wave"]), read("tries", ["outcome", "learner"]), read("alarms")
    points = lambda v: round(100 * float(v), 1)
    sti = o.loc["sti"]
    again = [["The ledger", sti.effect, sti.se], ["First wave", *w.loc[("sti", 1), ["effect", "se"]]], ["Second wave", *w.loc[("sti", 2), ["effect", "se"]]],
             ["Boosted trees", *t.loc[("sti", "boosted trees"), ["effect", "se"]]], ["Same interviewer", sti.same_interviewer, sti.same_interviewer_se]]  # fmt: skip
    kinds = {"controls": "The controls know", "column": "One column gives", "placebo": "The placebo outcome"}
    alarm = lambda k, case: float(a[a["what"].str.startswith(kinds[k]) & (a.case == case)].value.iloc[0])
    limit = {k: float(a[a["what"].str.startswith(v)].limit.iloc[0]) for k, v in kinds.items()}
    old = {"controls": "With the controls of my first version", "column": "With the controls of my first version", "placebo": "With almost no controls"}
    violence = {
        "gaps": [["check-ups", points(o.raw["care"]), points(o.effect["care"])], ["infections", points(sti.raw), points(sti.effect)]],
        "placebos": [[name, round(float(o.raw[k] / o.raw_se[k]), 1), round(float(o.effect[k] / o.se[k]), 1)] for k, name in (("height", "Her height"), ("thyroid", "Thyroid"), ("asthma", "Asthma"))],
        "again": [[n, points(v), round(1.96 * 100 * float(e), 1)] for n, v, e in again],
        "alarms": [[k, round(alarm(k, "As it is") / limit[k], 2), round(alarm(k, old[k]) / limit[k], 2)] for k in kinds],
    }
    path = Path(sys.argv[1])
    new, n = re.subn(r"^const VIOLENCE = .*;$", lambda _: f"const VIOLENCE = {json.dumps(violence)};", path.read_text(encoding="utf-8"), flags=re.M)
    assert n == 1, "the line `const VIOLENCE = ...` isn't there"
    path.write_text(new, encoding="utf-8", newline="")
    print(json.dumps(violence))


if __name__ == "__main__":
    main()
