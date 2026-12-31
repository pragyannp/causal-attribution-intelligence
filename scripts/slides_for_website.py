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
    "husband": "His school, work", "drinking": "His drinking", "wealth": "Wealth", "place": "The place",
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


FEATURE = {  # the features in few words
    "childhood": "Violence in childhood", "age": "Age", "schooling": "Schooling", "marriage": "Age at marriage", "husband": "His schooling", "drinking": "His drinking", "wealth": "Wealth",
    "media": "News, radio, TV", "control": "His control", "violence": "Violence", "accepts": "Accepts beating", "say": "Say in decisions", "children": "Children", "tobacco": "Tobacco",
    "obstacles": "Obstacles to care", "infection": "Infection", "haemoglobin": "Haemoglobin", "bmi": "Body mass index",
}  # fmt: skip


def percent(v: float) -> str:
    return f"{100 * v:.2f}%" if v < 0.00995 else f"{100 * v:.1f}%"


@picture
def everypair(folder: Path) -> None:
    """All 153 pairs as a staircase of cells. First the Shapley value colours nearly all of them, then the weakest coalition takes most of the colour away."""
    lines, test = read("graph_lines"), read("graph_shapley").set_index(["from", "to"])
    names, cell, x0, y0 = list(FEATURE), 21.4, 164, 14
    first, last, relevant, stand = "", "", 0, 0
    for r in lines.itertuples():
        a, b = sorted((names.index(r.first), names.index(r.second)))
        some = min(test.loc[(r.first, r.second)].p_holm, test.loc[(r.second, r.first)].p_holm) < 0.05
        relevant, stand = relevant + some, stand + bool(r.line)
        x, y = x0 + a * cell, y0 + (b - 1) * cell
        first += shown(0.16 * b, f'<rect x="{x:.1f}" y="{y:.1f}" width="{cell - 2.4:.1f}" height="{cell - 2.4:.1f}" fill="{"#aab4f2" if some else "#fff"}" fill-opacity="{0.95 if some else 0.6}"/>')
        if r.line:
            last += shown(5 + 0.16 * b, f'<rect x="{x:.1f}" y="{y:.1f}" width="{cell - 2.4:.1f}" height="{cell - 2.4:.1f}" fill="{R if "violence" in (r.first, r.second) else K}"/>')
    s = "".join(t(x0 - 9, y0 + (k - 1) * cell + 14.5, n, END + (' class="strong"' if names[k] == "violence" else "")) for k, n in enumerate(FEATURE.values()) if k)
    s += "".join(f'<text transform="translate({x0 + k * cell + 5:.1f} {y0 + (k - 1) * cell + 11 if k else y0 - 4:.1f}) rotate(-38)" font-size="12">{n}</text>' for k, n in enumerate(FEATURE.values()) if k < 0)
    right = 552
    s += first + last + shown(3.2, t(right, 40, f"{relevant}", f'{END} class="big"') + t(right, 62, "pairs are connected", END) + t(right, 80, "somehow", END))
    s += shown(8.2, t(right, 124, f"{stand}", f'{END} class="big"') + t(right, 146, "keep a line in every", END) + t(right, 164, "coalition", END))
    save(
        folder, "everypair", f"All {len(lines)} pairs of the eighteen features",
        f"A staircase of {len(lines)} cells, one for each pair of features. {relevant} of them have a relevant Shapley value. {stand} are still related in every coalition of the others, and these are the lines of the graph. The lines of the violence are red.",
        s, 396,
    )  # fmt: skip


@picture
def relevance(folder: Path) -> None:
    """On the left what a useless feature reaches by chance, on the right the features of a life against their critical values."""
    u, v = read("graph_useless").query("n == 3000"), read("graph_shapley").query("to == 'violence'").sort_values("phi", ascending=False)
    lines = read("graph_lines")
    kept = {r.first if r.second == "violence" else r.second for r in lines.itertuples() if r.line and "violence" in (r.first, r.second)}
    height, edge = np.histogram(u.phi_n, np.linspace(0, 5, 34))
    X, top = lambda n: 4 + n * 35, height.max()
    s, base = t(0, 20, "A feature without meaning", BOLD), 318
    for k, h in enumerate(height):
        s += bar(X(edge[k]), base - 262 * h / top, X(edge[1]) - X(0) - 1.4, 262 * h / top, "#aab4f2", 0.06 * k, "rise-up")
    c = u.threshold_n.mean()
    s += line(0, base, 178, base, K, 1.6) + shown(2.6, line(X(c), 78, X(c), base, R, 2.6) + t(X(c) + 8, 92, "critical", f'fill="{REDDISH}" font-weight="700"') + t(X(c) + 8, 110, "value", f'fill="{REDDISH}" font-weight="700"'))
    s += t(0, base + 24, "sample size times") + t(0, base + 42, "Shapley value") + shown(3.2, t(X(c) + 8, 134, f"{100 * (u.phi_n > u.threshold_n).mean():.0f} in 100") + t(X(c) + 8, 152, "beyond it"))
    x0, x1, step = 352, 552, 18.4
    Y, Z = lambda k: 46 + k * step, lambda q: x0 + (np.log10(q) + 4.1) / 3.0 * (x1 - x0)
    s += t(552, 20, "What explains the violence", END + ' font-weight="700"')
    for tick, name in ((1e-4, "0.01%"), (1e-3, "0.1%"), (1e-2, "1%")):
        s += line(Z(tick), 32, Z(tick), 344, K, 1, 'stroke-opacity=".16"') + t(Z(tick), 362, name, MID)
    for k, r in enumerate(v.itertuples()):
        own = r[v.columns.get_loc("from") + 1]
        s += t(x0 - 10, Y(k) + 5, FEATURE[own], END + (' class="strong"' if own in kept else ""))
        s += shown(4 + 0.18 * k, line(Z(r.threshold), Y(k), Z(r.phi), Y(k), K, 1.2, 'stroke-opacity=".4"') + line(Z(r.threshold), Y(k) - 6, Z(r.threshold), Y(k) + 6, R, 2.6) + dot(Z(r.phi), Y(k), 6, B if own in kept else "#fff", f'stroke="{B}" stroke-width="2"'))
    s += t(552, 384, "red line, the critical value", END)
    save(
        folder, "relevance", "The Shapley value and its critical value",
        f"On the left the Shapley values of a feature without meaning in {len(u):,} samples, of which {100 * (u.phi_n > u.threshold_n).mean():.0f} in 100 lie beyond the critical value. On the right the Shapley values of seventeen features for the violence. "
        f"{(v.p_holm < 0.05).sum()} are relevant, the largest being {', '.join(FEATURE[k].lower() for k in v['from'][:3])}. Filled dots keep a line in the graph.",
        s, 394,
    )  # fmt: skip


@picture
def everycoalition(folder: Path) -> None:
    """The lattice of three pairs. The Shapley value is its average, and its left end decides about the line."""
    c, lines, value = read("graph_coalitions"), read("graph_lines").set_index(["first", "second"]), read("graph_shapley").set_index(["from", "to"])
    s, X = "", lambda g: 10 + (np.log10(max(g, 1e-7)) + 7) / 6 * 540
    pairs = [("childhood", "violence", "Violence in her childhood home"), ("schooling", "violence", "Her schooling"), ("wealth", "violence", "The wealth of the household")]
    for k, (a, b, name) in enumerate(pairs):
        d, stands, base, start = c[(c["from"] == a) & (c.to == b)], bool(lines.loc[(a, b)].line), 116 + 124 * k, 2.6 * k
        top, colour = d.coalitions.max(), B if stands else OCHRE
        s += t(10, base - 84, name, BOLD) + line(6, base, 554, base, K, 1.4)
        s += "".join(bar(X(r.gain_from), base - 74 * r.coalitions / top, max(X(r.gain_to) - X(r.gain_from) - 0.8, 1), 74 * r.coalitions / top, colour, start + 0.012 * m, "rise-up") for m, r in enumerate(d.itertuples()))
        phi, least = value.loc[(a, b)].phi, d.gain_from.min()
        s += shown(start + 1.2, line(X(phi), base - 78, X(phi), base + 5, K, 2.2, 'stroke-dasharray="5 4"') + t(X(phi) + (7 if phi < 0.02 else -7), base - 68, percent(phi), ("" if phi < 0.02 else END) + ' font-weight="700"'))
        s += shown(start + 1.7, dot(X(least), base, 7, R, 'stroke="#fff" stroke-width="2"') + t(554, base - 84, "the line stands" if stands else "the line falls", f'{END} class="strong" fill="{"#414ebb" if stands else REDDISH}"'))
    s += "".join(t(X(g), 392, n, MID if g > 1e-7 else "") for g, n in ((1e-7, "0"), (1e-5, "0.001%"), (1e-4, "0.01%"), (1e-3, "0.1%"), (1e-2, "1%")))
    says = "; ".join(f"{n}, Shapley value {percent(value.loc[(a, b)].phi)}, {'the line stands' if lines.loc[(a, b)].line else 'the line falls'}" for a, b, n in pairs).replace(";", ".")
    save(
        folder, "everycoalition", "What each of 65,536 coalitions gains",
        f"Three heaps, each of 65,536 gains in the explained variance of the violence, on a logarithmic scale. A dashed line marks the average, which is the Shapley value, and a red dot the weakest coalition. {says}",
        s, 398,
    )  # fmt: skip


@picture
def whichway(folder: Path) -> None:
    """Two sources of a direction, the order of a life and a collider, and how often the survey finds the order when nobody tells it."""
    blind = read("graph_blind_order")
    tip = lambda x, y, dx, dy, c: f'<path d="M{x:.1f} {y:.1f}L{x - 11 * dx - 5 * dy:.1f} {y - 11 * dy + 5 * dx:.1f}L{x - 11 * dx + 5 * dy:.1f} {y - 11 * dy - 5 * dx:.1f}Z" fill="{c}"/>'
    box = lambda x, y, n, w, c="#fff", ink=K: f'<rect x="{x - w / 2:.1f}" y="{y - 17}" width="{w}" height="34" fill="{c}"/>' + t(x, y + 5.5, n, f'{MID} font-weight="700" fill="{ink}"')
    s = t(0, 20, "The order of a life", BOLD)
    stages = [("Childhood", 48), ("Schooling", 152), ("Marriage", 256), ("The home", 358), ("Within a", 464)]
    s += line(6, 74, 548, 74, K, 1.6, 'stroke-opacity=".35"') + tip(552, 74, 1, 0, SOFT)
    for k, (n, x) in enumerate(stages):
        s += shown(0.7 * k, dot(x, 74, 8, R if k == 4 else B) + t(x, 106, n, MID) + (t(x, 124, "marriage", MID) if k == 4 else t(x, 124, "of the pair", MID) if k == 3 else ""))
    s += t(0, 172, "A collider", BOLD) + box(84, 208, "one feature", 128) + box(84, 288, "another one", 128) + box(262, 248, "their result", 128, SUN)
    s += drawn([(150, 214), (194, 238)], K, 2.6, 4.2) + shown(4.9, tip(197, 240, 0.878, 0.479, K)) + drawn([(150, 282), (194, 258)], K, 2.6, 4.2) + shown(4.9, tip(197, 256, 0.878, -0.479, K))
    s += shown(5.6, t(352, 214, "The two are unrelated,") + t(352, 234, "and become related") + t(352, 254, "once their result is") + t(352, 274, "held fixed."))
    n, right = len(blind), int(blind.right.sum())
    s += t(0, 338, f"Without the order, {right} of {n} arrows point the right way", BOLD)
    s += "".join(shown(6.6 + 0.05 * k, dot(8 + k * min(15, 545 / n), 364, min(5.6, 265 / n - 1), B if k < right else "#fff", f'stroke="{B if k < right else GREY}" stroke-width="1.6"')) for k in range(n))
    save(
        folder, "whichway", "Where a direction comes from",
        f"Above, five parts of a life in their order, from childhood to the marriage. Below, a collider, two unrelated features that both point to their common result. When the order is not given, {right} of {n} arrows between two parts of life point the right way.",
        s, 382,
    )  # fmt: skip


@picture
def knowngraphs(folder: Path) -> None:
    """Graphs whose truth is known. How often a false line appears, and how many true lines are found."""
    g = read("graph_known")
    look, s = {"Shapley graph": B, "PC, 5%": R, "PC, 1%": OCHRE}, ""
    rows = [("Straight relations", False), ("Curved relations", True)]
    for side, (col, title) in enumerate([("false_line", "Graphs with a false line"), ("recall", "True lines found")]):
        x0 = 66 + side * 286
        s += t(x0 - 6, 20, title, BOLD)
        for r, (name, curved) in enumerate(rows):
            base = 172 + r * 164
            Y = lambda v, base=base: base - 112 * v
            s += "".join(line(x0 - 6, Y(v), x0 + 196, Y(v), K, 1, f'stroke-opacity="{0.6 if v == 0 else 0.16}"') + t(x0 - 14, Y(v) + 5, f"{100 * v:.0f}%", END) for v in (0, 0.5, 1))
            s += t(x0 + 196, base - 122, name, END)
            for m, (method, colour) in enumerate(look.items()):
                v = g[(g.method == method) & (g.curved == curved)].sort_values("n")[col].to_numpy()
                points = [(x0 + 12 + 86 * k, Y(q)) for k, q in enumerate(v)]
                s += drawn(points, colour, 3.4 if m == 0 else 2.4, 1.2 * (2 - m) + 0.5 * side) + shown(1.2 * (2 - m) + 0.9 + 0.5 * side, "".join(dot(*q, 5.6 if m == 0 else 4.6, colour) for q in points))
    s += "".join(t(66 + side * 286 + 12 + 86 * k, 356, n, MID) for side in (0, 1) for k, n in enumerate(("500", "2,000", "8,000"))) + t(280, 378, "people in the sample", MID)
    s += "".join(dot(x, 401, 6, c) + t(x + 12, 406, n) for x, c, n in ((66, B, "Shapley graph"), (222, R, "PC algorithm, 5%"), (396, OCHRE, "PC algorithm, 1%")))
    ours, pc = g[g.method == "Shapley graph"], g[g.method == "PC, 5%"]
    save(
        folder, "knowngraphs", f"{int(ours.graphs.sum()):,} graphs whose truth is known",
        f"Four small charts for samples of 500, 2,000 and 8,000 people. The Shapley graph has a false line in {100 * ours.false_line.min():.1f} to {100 * ours.false_line.max():.1f} of 100 graphs, the PC algorithm at the same level in {100 * pc.false_line.min():.0f} to {100 * pc.false_line.max():.0f}. "
        f"With curved relations it finds {100 * ours[ours.curved].recall.min():.0f} to {100 * ours[ours.curved].recall.max():.0f} percent of the true lines, the PC algorithm {100 * pc[pc.curved].recall.min():.0f} to {100 * pc[pc.curved].recall.max():.0f}.",
        s, 414,
    )  # fmt: skip


@picture
def causesofit(folder: Path) -> None:
    """The neighbourhood of the violence, with the direct effect on each arrow, its Shapley share and how often it comes back."""
    arrows, lines = read("graph_arrows"), read("graph_lines").set_index(["first", "second"])
    into, out = arrows[arrows.to == "violence"].set_index("from").sort_values("share", ascending=False), arrows[arrows["from"] == "violence"].set_index("to")
    words = {"childhood": "Violence in childhood", "drinking": "His drinking", "age": "Her age", "marriage": "Age at marriage"}
    unit = {"childhood": " points", "drinking": " a step", "age": " a year", "marriage": " a year"}
    box = lambda x, y, w, h, fill: f'<rect x="{x:.1f}" y="{y:.1f}" width="{w}" height="{h}" fill="{fill}"/>'
    s, left, right, middle = "", 342, 458, 178

    def arrow(x0, y0, x1, y1, color, w, i):
        far = np.hypot(x1 - x0, y1 - y0)
        c, d, head = (x1 - x0) / far, (y1 - y0) / far, 8 + 1.3 * w
        tip = f'<path d="M{x1:.1f} {y1:.1f}L{x1 - head * c - 0.55 * head * d:.1f} {y1 - head * d + 0.55 * head * c:.1f}L{x1 - head * c + 0.55 * head * d:.1f} {y1 - head * d - 0.55 * head * c:.1f}Z" fill="{color}"/>'
        return drawn([(x0, y0), (x1 - 0.8 * head * c, y1 - 0.8 * head * d)], color, round(w, 1), i) + shown(1.2 * i + 1.4, tip)

    for k, (name, r) in enumerate(into.iterrows()):
        y, i = 42 + 92 * k, 0.9 * k
        s += box(0, y - 29, 206, 58, "#fff") + t(12, y - 5, words[name], 'font-weight="700"')
        s += t(12, y + 17, f"{signed(100 * r.effect, 0 if abs(r.effect) > 0.02 else 1)}{unit[name]}, share {100 * r.share:.1f}%")
        s += arrow(209, y, left - 3, middle - 18 + 12 * k, B, 1.6 + 26 * np.sqrt(r.share), i)
    e = out.loc["infection"]
    s += box(left, middle - 32, right - left, 64, R) + t((left + right) / 2, middle + 6, "Violence", f'{MID} font-weight="700" fill="#fff"')
    s += box(416, 13, 144, 58, "#fff") + t(488, 37, "Infection", f'{MID} font-weight="700"') + t(488, 59, f"{signed(100 * e.effect)} points", MID)
    s += arrow(426, middle - 35, 470, 75, R, 1.6 + 26 * np.sqrt(e.share), 4.6)
    for k, label in enumerate(("His control", "Her view of beating", "Her say in decisions")):
        y = 262 + 34 * k
        s += shown(7.4 + 0.5 * k, f'<path d="M362 {middle + 35 if k == 0 else y - 39}V{y - 5}H392" stroke="{R}" stroke-width="2.2" stroke-dasharray="6 5" fill="none"/>' + t(400, y, label))
    s += shown(9, t(400, 366, "without a direction", 'fill-opacity=".75"'))
    again = lines.in_halves
    save(
        folder, "causesofit", "What leads to the violence, and what it leads to",
        "Four arrows lead to the violence. " + ". ".join(f"{words[k]} {signed(100 * r.effect)}{unit[k]} with a Shapley share of {100 * r.share:.1f} percent" for k, r in into.iterrows())
        + f". One arrow leads from the violence to infections, {signed(100 * e.effect)} points. His control, her view of beating and her say in decisions are joined without a direction. The arrow from her age at marriage returns in {100 * again[('marriage', 'violence')]:.0f} of 100 random halves of the villages.",
        s, 384,
    )  # fmt: skip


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
    names = [("the eight", "of before"), ("+ his", "control"), ("+ emotional", "violence"), ("+ whether", "she’s afraid"), ("+ asked", "about help")]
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
