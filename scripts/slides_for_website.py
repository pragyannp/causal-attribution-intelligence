"""python scripts/slides_for_website.py <folder engine/figures> [names] : draws the moving pictures of the project's page from reports/, so that no number is typed by hand."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
B, R, G, K, SOFT, GREY, OCHRE, SUN = "#6474e5", "#e06a50", "#2b9b88", "#24244a", "#56567a", "#9b9cb8", "#d99a1e", "#ffd57e"
REDDISH = "#a8432e"  # for words
END, MID, BOLD = 'text-anchor="end"', 'text-anchor="middle"', 'class="strong"'
SHORT = {
    "childhood": "Her childhood home", "caste": "Caste and religion", "schooling": "Her schooling", "marriage": "Age and marriage",
    "husband": "Husband’s school, work", "drinking": "His drinking", "wealth": "Wealth", "place": "The place",
}  # fmt: skip
PICTURES = {}


def read(name: str) -> pd.DataFrame:
    return pd.read_csv(ROOT / "reports" / f"{name}.csv")


def signed(v: float, digits: int = 1) -> str:
    text = f"{abs(v):,.{digits}f}"
    return text if float(text.replace(",", "")) == 0 else ("−" if v < 0 else "+") + text


def t(x, y, s, more="") -> str:
    return f'<text x="{x:.1f}" y="{y:.1f}" {more}>{s}</text>'


def shown(i, body) -> str:
    return f'<g class="light" style="--i:{i:g}">{body}</g>'


def bar(x, y, w, h, fill, i, cls="stretch", more="") -> str:
    return f'<rect class="{cls}" style="--i:{i:g}" x="{x:.1f}" y="{y:.1f}" width="{max(w, 0.8):.1f}" height="{max(h, 0.5):.1f}" fill="{fill}" {more}/>'


def dot(x, y, r, fill, more="") -> str:
    return f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r:g}" fill="{fill}" {more}/>'


def line(x0, y0, x1, y1, color=K, w=1.6, more="") -> str:
    return f'<path d="M{x0:.1f} {y0:.1f}L{x1:.1f} {y1:.1f}" stroke="{color}" stroke-width="{w}" fill="none" {more}/>'


def drawn(points, color, w, i=0.0, more="") -> str:
    """A curve that is drawn from its beginning to its end."""
    d = "M" + "L".join(f"{x:.1f} {y:.1f}" for x, y in points)
    return f'<path class="fl-draw" pathLength="1" style="--i:{i:g}" d="{d}" stroke="{color}" stroke-width="{w}" stroke-linecap="round" stroke-linejoin="round" fill="none" {more}/>'


def picture(function):
    PICTURES[function.__name__] = function
    return function


def save(folder: Path, name: str, title: str, label: str, body: str, height: int = 400) -> None:
    (folder / f"slide-{name}.html").write_text(f'<h3>{title}</h3>\n<svg viewBox="0 0 560 {height}" role="img" aria-label="{label}">{body}</svg>\n', encoding="utf-8", newline="\n")


def outcomes() -> pd.DataFrame:
    return read("outcomes").set_index("outcome")


@picture
def ledger(folder: Path) -> None:
    """The same eight circumstances for two outcomes, as two waterfalls."""
    o, book = outcomes(), read("ledger").set_index(["outcome", "player"]).phi
    order = ["place", "wealth", "schooling", "marriage", "husband", "caste", "drinking", "childhood"]
    s, step, top = "", 33, 46
    for k, p in enumerate(order):
        s += t(0, top + (k + 1) * step + 17, SHORT[p])
    s += t(0, top + 17, "Before", BOLD) + t(0, top + 9 * step + 17, "After", BOLD)
    for side, (name, title) in enumerate({"care": "Missed check-ups", "sti": "Infections"}.items()):
        x0 = 172 + side * 206
        X = lambda v, x0=x0: x0 + v * 11.2
        now, begin = 100 * o.raw[name], 5.2 * side
        s += t(x0, 20, title, BOLD) + line(x0, top - 6, x0, top + 10 * step - 4, K, 1.4, 'stroke-opacity=".5"')
        s += bar(X(0), top, X(now) - X(0), 23, GREY, begin) + shown(begin, t(X(now) + 5, top + 17, signed(now), 'font-weight="700"'))
        for k, p in enumerate(order):
            v, y = 100 * book[name, p], top + (k + 1) * step
            left, right = sorted((X(now), X(now + v)))
            s += line(X(now), y - 10, X(now), y + 23, K, 1, 'stroke-opacity=".28"') + bar(left, y, max(right - left, 1.4), 23, B if v < 0 else OCHRE, begin + 0.9 + 0.42 * k, "light")
            s += shown(begin + 0.9 + 0.42 * k, t(right + 5, y + 17, signed(v), "" if abs(v) >= 0.05 else 'fill-opacity=".6"'))
            now += v
        y, e = top + 9 * step, o.loc[name]
        s += line(X(now), y - 10, X(now), y, K, 1, 'stroke-opacity=".28"') + bar(X(0), y, X(100 * e.effect) - X(0), 23, R, begin + 5)
        s += shown(begin + 5, t(X(100 * e.effect) + 5, y + 17, signed(100 * e.effect), f'font-weight="700" fill="{REDDISH}"'))
    a, b = o.loc["care"], o.loc["sti"]
    save(
        folder, "ledger", "Two ledgers, the same eight circumstances",
        f"Two waterfalls in percentage points. Missed check-ups begin at {100 * a.raw:.1f} and end at {100 * a.effect:.1f}, because the place, wealth, schooling, marriage and the husband’s work take most of it away. "
        f"Infections begin at {100 * b.raw:.1f} and end at {100 * b.effect:.1f}, and the circumstances take hardly anything.",
        s, top + 10 * step + 6,
    )  # fmt: skip


@picture
def allorders(folder: Path) -> None:
    """256 estimates for the check-ups, by how many circumstances are in, and the ways of a few orders through them."""
    tau = 100 * read("coalitions").query("outcome == 'care'").set_index("coalition").tau
    r = np.random.default_rng(4)
    X, Y = lambda k: 62 + k * 57.5, lambda v: 336 - (v - 0) * 21.5
    size = {s: s.bit_count() for s in range(256)}
    place = {s: X(size[s]) + (0 if size[s] in (0, 8) else r.uniform(-15, 15)) for s in range(256)}
    s = "".join(line(48, Y(v), 540, Y(v), K, 1, f'stroke-opacity="{0.6 if v == 0 else 0.15}"') + t(40, Y(v) + 5, signed(v, 0), END) for v in (0, 5, 10))
    s += "".join(shown(0.25 * k, "".join(dot(place[m], Y(tau[m]), 3.6, GREY, 'fill-opacity=".75"') for m in range(256) if size[m] == k)) for k in range(9))
    orders = [[7, 6, 2, 3, 4, 1, 5, 0], [0, 1, 5, 2, 3, 4, 6, 7], [2, 0, 6, 5, 7, 4, 3, 1], [5, 3, 4, 7, 0, 1, 2, 6]]
    for i, (order, color) in enumerate(zip(orders, (B, OCHRE, G, "#9a7fd1"))):
        now, points = 0, [(place[0], Y(tau[0]))]
        for j in order:
            now |= 1 << j
            points.append((place[now], Y(tau[now])))
        s += drawn(points, color, 3, 3 + 1.1 * i, 'stroke-opacity=".9"')
    s += dot(place[0], Y(tau[0]), 7, K) + dot(place[255], Y(tau[255]), 7, R)
    s += t(X(0) - 8, Y(tau[0]) - 14, signed(tau[0]), BOLD) + t(X(8) + 14, Y(tau[255]) + 25, signed(tau[255]), f'{END} class="strong" fill="{REDDISH}"')
    s += "".join(t(X(k), 364, str(k), MID) for k in range(9)) + t(X(4), 388, "circumstances in the books", MID)
    s += t(540, 20, "points more missed check-ups", END + ' font-weight="700"')
    save(
        folder, "allorders", "256 answers, and four ways through them",
        f"256 dots, one for every combination of circumstances, by how many are in. With none the gap in check-ups is {tau[0]:.1f} points, with all eight {tau[255]:.1f}. Four coloured lines take four different orders and end at the same place.",
        s, 396,
    )  # fmt: skip


@picture
def cancels(folder: Path) -> None:
    """An invented control whose pushes cancel, and which of the two tests notices it."""
    v, runs = read("simulation_cancelling_truth").set_index("coalition").tau, read("simulation_cancelling")
    alone, last = v["cancel"] - v["nobody"], v["both"] - v["other"]
    seen = [("Its Shapley value alone", (runs.z_phi.abs() > 1.96).mean(), GREY), ("The test over all steps", (runs.p_placebo_test < 0.05).mean(), B)]
    X = lambda x: 200 + (x - 0.25) * 900
    s = t(0, 18, "One control, two steps", BOLD)
    for k, (name, a, b, color, step) in enumerate([("when it comes first", v["nobody"], v["cancel"], OCHRE, alone), ("when it comes second", v["other"], v["both"], B, last)]):
        y = 62 + 58 * k
        s += t(0, y + 5, name) + line(200, y, 540, y, K, 1, 'stroke-opacity=".2"') + shown(1.6 * k, dot(X(a), y, 7, "#fff", f'stroke="{K}" stroke-width="2"'))
        s += drawn([(X(a) + (9 if b > a else -9), y), (X(b), y)], color, 6, 0.6 + 1.4 * k) + shown(1.6 + 1.6 * k, dot(X(b), y, 7, color) + t((X(a) + X(b)) / 2, y - 14, signed(step, 3), MID + ' font-weight="700"'))
    s += shown(5, t(0, 180, "the average of the two") + t(370, 181, "0.000", MID + ' class="big"')) + line(0, 202, 540, 202, K, 1, 'stroke-opacity=".25"')
    s += t(0, 236, "Noticed, in 100 samples of 2,000 people", BOLD)
    for k, (name, share, color) in enumerate(seen):
        y = 256 + 50 * k
        s += t(0, y + 21, name) + bar(200, y, 290 * share, 30, color, 7 + 1.6 * k) + shown(8 + 1.6 * k, t(206 + 290 * share, y + 21, f"{100 * share:.0f}", 'class="big"'))
    save(
        folder, "cancels", "A row of zero that isn’t nothing",
        f"An invented control moves the estimate by {alone:+.3f} when it comes first and by {last:+.3f} when it comes second. The average is zero. The Shapley value notices it in {100 * seen[0][1]:.0f} of 100 samples, the test over all steps in {100 * seen[1][1]:.0f}.",
        s, 356,
    )  # fmt: skip


@picture
def shuffled(folder: Path) -> None:
    """Every circumstance of the check-ups, beside sixty shuffled copies of itself."""
    copies, real = read("placebo_shuffles").query("outcome == 'care'"), read("placebo").query("outcome == 'care'").set_index("player")
    X, step = lambda v: 470 + v * 58, 40
    s = "".join(line(X(v), 34, X(v), 40 + 8 * step, K, 1, f'stroke-opacity="{0.55 if v == 0 else 0.15}"') + t(X(v), 62 + 8 * step, signed(v, 0), MID) for v in range(-5, 2))
    for k, p in enumerate(real.phi.sort_values().index):
        y, v = 58 + k * step, 100 * real.phi[p]
        noise = abs(real.phi[p]) <= real.floor[p]
        s += t(0, y + 5, SHORT[p])
        s += shown(0.22 * k, "".join(dot(X(100 * c), y + ((j * 7) % 11 - 5) * 1.5, 2.6, GREY, 'fill-opacity=".6"') for j, c in enumerate(copies[copies.player == p].phi)))
        if not noise:
            s += drawn([(X(0), y), (X(v), y)], B if v < 0 else OCHRE, 3, 2.6 + 0.4 * k)
        side = -1 if v < 0 else 1
        word = "" if noise else t(X(v) + 14 * side, y + 5, signed(v), (END if v < 0 else "") + ' font-weight="700"')
        s += shown(3.8 + 0.5 * k, dot(X(v), y, 8, "#fff" if noise else B if v < 0 else OCHRE, f'stroke="{K if noise else "#fff"}" stroke-width="2"') + word)
    s += t(0, 18, "points of the gap in check-ups", BOLD)
    quiet = [SHORT[p] for p in real.index if abs(real.phi[p]) <= real.floor[p]]
    save(
        folder, "shuffled", "Each circumstance and sixty shuffled copies",
        f"Eight circumstances. The shuffled copies lie close to zero, the real ones far away, up to {100 * real.phi.min():.1f} points for the place. Only {' and '.join(quiet)} stays among its copies.",
        s, 74 + 8 * step,
    )  # fmt: skip


@picture
def knowntruth(folder: Path) -> None:
    """The job training experiment, and the same trainees compared with ordinary earners."""
    b = read("benchmarks").set_index("example")
    e = b.loc["Trainees against the population survey"]
    rows = read("benchmarks_ledger").query("example == 'Trainees against the population survey'").set_index("player").phi.sort_values(ascending=False)
    X, step, top = lambda v: 160 + (v + 8900) / 12000 * 380, 40, 40
    s = bar(X(e.truth - 1.96 * e.truth_se), top - 14, X(e.truth + 1.96 * e.truth_se) - X(e.truth - 1.96 * e.truth_se), 7 * step + 18, SUN, 0, "light", 'fill-opacity=".45"')
    s += line(X(0), top - 14, X(0), top + 7 * step + 4, K, 1.4, 'stroke-opacity=".5"') + line(X(e.truth), top - 14, X(e.truth), top + 7 * step + 4, OCHRE, 2.4)
    s += t(X(0), top + 7 * step + 24, "0", MID) + t(X(-8000), top + 7 * step + 24, "−8,000 dollars", MID)
    s += t(X(e.truth) + 4, top - 20, f"the experiment: {signed(e.truth, 0)}", END + ' font-weight="700"')
    s += t(0, top + 17, "Compared as they are", 'font-weight="700"') + bar(X(e.raw), top, X(0) - X(e.raw), 24, GREY, 0.6, "light") + shown(0.8, t(X(e.raw) + 8, top + 17, signed(e.raw, 0), 'font-weight="700" fill="#fff"'))
    now = e.raw
    for k, (name, v) in enumerate(rows.items()):
        y, wide = top + (k + 1) * step, X(now + v) - X(now)
        s += line(X(now), y - 16, X(now), y + 24, K, 1, 'stroke-opacity=".28"') + t(0, y + 17, name) + bar(X(now), y, wide, 24, B, 2 + 0.9 * k)
        s += shown(2.4 + 0.9 * k, t(X(now) + wide / 2, y + 17, signed(v, 0), MID + ' font-weight="700" fill="#fff"') if wide > 60 else t(X(now) - 6, y + 17, signed(v, 0), END + ' stroke="#fff" stroke-width="4" paint-order="stroke"'))
        now += v
    y = top + 6 * step
    s += t(0, y + 17, "After the ledger", BOLD) + bar(X(0), y, X(e.effect) - X(0), 24, R, 7) + shown(7.4, t(X(0) - 6, y + 17, signed(e.effect, 0), END + f' class="strong" fill="{REDDISH}"'))
    save(
        folder, "knowntruth", "Job training, with a known answer",
        f"Compared with ordinary earners the trainees seem to lose {-e.raw:,.0f} dollars a year. The ledger adds {', '.join(f'{v:,.0f} for {n.lower()}' for n, v in rows.items())}, and arrives at {e.effect:,.0f}. The experiment says {e.truth:,.0f}.",
        s, top + 7 * step + 32,
    )  # fmt: skip


@picture
def badcontrol(folder: Path) -> None:
    """The first version: what each 'control' that belongs to the violence does to the effect, and what is left to compare."""
    f = read("first_version").query("outcome == 'sti'").reset_index(drop=True)
    names = [("eight", "circumstances"), ("+ how", "controlling he is"), ("+ emotional", "violence"), ("+ whether", "she’s afraid"), ("+ asked", "about help")]
    X, Y = lambda k: 92 + k * 104, lambda v: 150 - v * 15.5
    s = "".join(line(44, Y(v), 548, Y(v), K, 1, f'stroke-opacity="{0.6 if v == 0 else 0.15}"') + t(36, Y(v) + 5, signed(v, 0), END) for v in (-4, 0, 4, 8))
    s += t(44, 16, "Effect on infections, in points", BOLD) + drawn([(X(k), Y(100 * v)) for k, v in enumerate(f.effect)], R, 3, 1)
    for k, r in f.iterrows():
        v, se = 100 * r.effect, 100 * r.se
        color = R if k == 0 else GREY
        whisker = line(X(k), Y(v - 1.96 * se), X(k), Y(v + 1.96 * se), color, 4, 'stroke-opacity=".45"')
        s += shown(0.9 * k, whisker + dot(X(k), Y(v), 8, color, 'stroke="#fff" stroke-width="2"') + t(X(k) + 13, Y(v) - 8, signed(v), 'font-weight="700"'))
        high = 74 * r.left_of_violence
        s += bar(X(k) - 26, 344 - high, 52, high, B, 0.9 * k, "rise-up") + shown(0.9 * k + 0.5, t(X(k), 338 - high, f"{100 * r.left_of_violence:.0f}%", MID + ' font-weight="700"'))
        s += t(X(k), 364, names[k][0], MID) + t(X(k), 381, names[k][1], MID)
    s += t(44, 246, "Violence that is left to compare", BOLD) + line(44, 344, 548, 344, K, 1.6)
    save(
        folder, "badcontrol", "What wrong controls do to a true effect",
        f"The effect on infections is {100 * f.effect[0]:.1f} points with the eight circumstances. With each control that belongs to the violence itself it falls, to {100 * f.effect[4]:.1f} at the end, when only {100 * f.left_of_violence[4]:.0f} percent of the violence is left to compare.",
        s, 388,
    )  # fmt: skip


@picture
def eightanswers(folder: Path) -> None:
    """All eight outcomes, before and after, by verdict."""
    o = outcomes()
    names = {
        "sti": "Infection, sore, discharge", "unplanned": "Pregnancy not wanted then", "care": "Fewer than 4 check-ups", "home": "Birth outside a facility",
        "small": "Child small at birth", "anaemia": "Anaemia", "loss": "Loss of a pregnancy", "unmet": "Contraception missing",
    }  # fmt: skip
    X, step = lambda v: 232 + v * 22, 38
    s = "".join(line(X(v), 34, X(v), 38 + 8 * step, K, 1, f'stroke-opacity="{0.6 if v == 0 else 0.15}"') + t(X(v), 58 + 8 * step, signed(v, 0), MID) for v in (0, 5, 10))
    s += t(0, 18, "percentage points", BOLD)
    for k, (key, name) in enumerate(names.items()):
        r, y = o.loc[key], 54 + k * step
        color = {"the violence itself": R, "open": OCHRE}.get(r.verdict, B)
        a, b, se = 100 * r.raw, 100 * r.effect, 100 * r.se
        s += t(0, y + 5, name, 'font-weight="700"' if color == R else "")
        s += shown(0.2 * k, dot(X(a), y, 6.5, "#fff", f'stroke="{K}" stroke-width="2"')) + drawn([(X(a), y - 0.01), (X(b), y)], color, 2, 1.8 + 0.5 * k, 'stroke-opacity=".6"')
        s += shown(3.4 + 0.6 * k, line(X(b - 1.96 * se), y, X(b + 1.96 * se), y, color, 6, 'stroke-opacity=".32" stroke-linecap="round"') + dot(X(b), y, 7.5, color, 'stroke="#fff" stroke-width="2"'))
    s += dot(X(6.4), 13, 6, "#fff", f'stroke="{K}" stroke-width="2"') + t(X(6.4) + 12, 18, "before") + dot(X(10.2), 13, 7, R) + t(X(10.2) + 12, 18, "after")
    e = o.loc["sti"]
    save(
        folder, "eightanswers", "Eight outcomes, before and after",
        f"For eight outcomes a ring shows the raw difference and a filled dot what is left after the ledger. Infections stay at {100 * e.effect:.1f} points. Missed check-ups go from {100 * o.raw['care']:.1f} to {100 * o.effect['care']:.1f}, births outside a facility from {100 * o.raw['home']:.1f} to none.",
        s, 66 + 8 * step,
    )  # fmt: skip


@picture
def askher(folder: Path) -> None:
    """Of 100 women with such a complaint, and of 100 without: how many have been hurt."""
    a = read("asking").iloc[0]
    s = ""
    for side, (title, share) in enumerate([("100 women with a complaint", a.hurt_among_complaints), ("100 women without one", a.hurt_among_others)]):
        x0, n = 8 + side * 296, round(100 * share)
        s += t(x0 - 8, 20, title, BOLD)
        for row in range(10):
            s += shown(3.2 * side + 0.22 * row, "".join(dot(x0 + 4 + c * 26, 48 + row * 26, 9.4, R if row * 10 + c < n else "#fff", "" if row * 10 + c < n else f'stroke="{GREY}" stroke-width="1.8"') for c in range(10)))
        s += shown(3.2 * side + 2.4, t(x0 - 8, 334, f"{n} have been hurt", f'class="big" fill="{REDDISH}"'))
    save(
        folder, "askher", "Who comes with an infection, sore or discharge",
        f"Two squares of a hundred dots. Of 100 women with such a complaint {100 * a.hurt_among_complaints:.0f} have been hurt by their husband, of 100 without one {100 * a.hurt_among_others:.0f}.",
        s, 346,
    )  # fmt: skip


if __name__ == "__main__":
    target, wanted = Path(sys.argv[1]), sys.argv[2:] or list(PICTURES)
    for name in wanted:
        PICTURES[name](target)
        print(name)
