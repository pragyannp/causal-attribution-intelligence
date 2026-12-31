"""One plain look for every chart: white ground, one typeface, thin lines, and colour only where it means something."""

from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager

from . import settings

INK, SOFT, FAINT, GRID = "#24244a", "#56567a", "#a3a3b9", "#e9e9f0"
BLUE, RED, GREEN, GOLD = "#6474e5", "#e06a50", "#2b9b88", "#b98a1f"  # checked for colour-blind readers, in this order
PALE = {BLUE: "#d5ddff", RED: "#ffd9c7", GREEN: "#d8efe4", GOLD: "#fff0c8", FAINT: "#ececf2"}
FIGURES = settings.REPORTS / "figures"


def use() -> None:
    for font in (Path(__file__).parent / "assets").glob("*.ttf"):
        font_manager.fontManager.addfont(font)
    mpl.rcParams.update(
        {
            "font.family": "Archivo",
            "font.size": 11,
            "mathtext.fontset": "cm",
            "text.color": INK,
            "axes.labelcolor": SOFT,
            "axes.edgecolor": FAINT,
            "xtick.color": SOFT,
            "ytick.color": SOFT,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.8,
            "axes.grid": True,
            "axes.axisbelow": True,
            "grid.color": GRID,
            "grid.linewidth": 0.8,
            "xtick.major.size": 0,
            "ytick.major.size": 0,
            "xtick.major.pad": 6,
            "ytick.major.pad": 6,
            "axes.titlesize": 11.5,
            "axes.titleweight": 600,
            "axes.titlelocation": "left",
            "axes.titlepad": 10,
            "lines.linewidth": 2,
            "lines.solid_capstyle": "round",
            "lines.markersize": 6,
            "legend.frameon": False,
            "legend.fontsize": 10.5,
            "legend.labelcolor": INK,
            "axes.prop_cycle": mpl.cycler(color=[BLUE, RED, GREEN, GOLD]),
            "figure.dpi": 110,
            "figure.facecolor": "white",
            "savefig.facecolor": "white",
            "savefig.dpi": 200,
            "figure.constrained_layout.use": False,
        }
    )


def figure(
    title: str,
    subtitle: str = "",
    size: tuple[float, float] = (9.5, 5.2),
    rows: int = 1,
    cols: int = 1,
    panel_titles: bool = False,
    **options,
):
    """A figure whose title says what it shows. Returns the figure and its axes."""
    fig, axes = plt.subplots(rows, cols, figsize=size, **options)
    lines = 1 + title.count("\n")
    height = size[1]
    top = height - 0.12
    fig.text(0.0, top / height, title, fontsize=16, fontweight=600, va="top", ha="left", linespacing=1.15)
    used = 0.12 + 0.29 * lines
    if subtitle:
        fig.text(
            0.0,
            (height - used - 0.06) / height,
            subtitle,
            fontsize=11,
            color=SOFT,
            va="top",
            ha="left",
            linespacing=1.35,
        )
        used += 0.06 + 0.23 * (1 + subtitle.count("\n"))
    fig.subplots_adjust(
        left=0.075,
        right=0.985,
        top=(height - used - (0.52 if panel_titles else 0.28)) / height,
        bottom=0.62 / height,
        wspace=0.28,
        hspace=0.45,
    )
    return fig, axes


HERE = {"show": False}


def show_here() -> None:
    """In a notebook: the charts appear on the page and no file is written."""
    use()
    HERE["show"] = True


def keep(fig, name: str) -> None:
    """Save the chart for the README and the website."""
    if HERE["show"]:
        plt.show()
        return
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES / f"{name}.png", bbox_inches="tight", pad_inches=0.18)


def bare(ax, x: bool = False, y: bool = False) -> None:
    """Take away the axis lines and grids that aren't needed."""
    ax.grid(False)
    ax.grid(True, axis="x" if x else "y") if x != y else None
    ax.spines[["left", "bottom"]].set_visible(False)


def bars(ax, names, values, colours=BLUE, labels=None, height: float = 0.56) -> None:
    """Horizontal bars with the number at the tip."""
    place = np.arange(len(names))[::-1]
    ax.barh(place, values, height=height, color=colours)
    ax.set_yticks(place, names)
    for p, v, text in zip(place, values, labels or [f"{v:,.0f}" for v in values], strict=True):
        ax.annotate(text, (v, p), xytext=(6, 0), textcoords="offset points", va="center", fontsize=11, fontweight=600)
    bare(ax)
    ax.set_xticks([])
    ax.tick_params(axis="y", labelsize=11, labelcolor=INK)


def read(name: str) -> pd.DataFrame:
    return pd.read_csv(settings.REPORTS / f"{name}.csv")


PLAYER = settings.PLAYERS


def signed(v: float, digits: int = 1) -> str:
    text = f"{v:+.{digits}f}"
    return text[1:] if float(text) == 0 else text.replace("-", "−")


def POINTS(v: float) -> str:
    return signed(100 * v)


def waterfall(ax, names: list[str], start: float, pushes: np.ndarray, end: float, show, first: str, last: str, gap: str = "") -> None:
    """From the raw difference to the adjusted effect, one row for each player."""
    at, place = start, np.arange(len(names) + 2)[::-1]
    ax.barh(place[0], start, height=0.62, color=FAINT)
    # a bar to the left carries its number inside
    ax.annotate(show(start), (start, place[0]), xytext=(6, 0), textcoords="offset points", va="center", fontweight=600)
    for p, push in zip(place[1:-1], pushes):
        ax.barh(p, push, left=at, height=0.5, color=BLUE if push < 0 else GOLD)
        ax.plot([at, at], [p + 0.25, p + 0.75], color=FAINT, lw=0.8)
        ax.annotate(show(push), (max(at, at + push), p), xytext=(6, 0), textcoords="offset points", va="center", color=SOFT)
        at += push
    ax.plot([at, at], [place[-1] + 0.31, place[-1] + 0.75], color=FAINT, lw=0.8)
    ax.barh(place[-1], end, height=0.62, color=RED)
    ax.annotate(show(end) + gap, (max(end, 0), place[-1]), xytext=(6, 0), textcoords="offset points", va="center", fontweight=600)
    ax.axvline(0, color=INK, lw=0.8)
    ax.set_yticks(place, [first, *names, last])
    bare(ax)
    ax.set_xticks([])
    ax.tick_params(axis="y", labelsize=10.5, labelcolor=INK)


def _ledger_of(outcome: str) -> tuple:
    rows, table = read("ledger"), read("outcomes").set_index("outcome")
    return rows[rows.outcome == outcome].set_index("player").phi, table.loc[outcome]


def draw_ledger() -> None:
    fig, axes = figure("The circumstances explain missed check-ups, but not the infections", "Difference between women who had been hurt by their husband before and those who hadn't. Percentage points, and centimetres for the placebo",
                       size=(13.5, 5.6), cols=3, panel_titles=True)  # fmt: skip
    for ax, (o, title) in zip(axes, {"care": "Fewer than 4 check-ups in pregnancy", "sti": "Infection, sore or discharge", "height": "Her height in cm, a placebo"}.items()):
        phi, row = _ledger_of(o)
        show = POINTS if o != "height" else lambda v: signed(v, 2)
        waterfall(
            ax,
            list(PLAYER.values()) if ax is axes[0] else [""] * 8,
            row.raw,
            phi[list(PLAYER)].to_numpy(),
            row.effect,
            show,
            "Raw difference" if ax is axes[0] else "",
            "What is left" if ax is axes[0] else "",
        )
        ax.set_title(title)
        low, high = ax.get_xlim()
        ax.set_xlim(low - 0.02 * (high - low), high + 0.22 * (high - low))
    fig.subplots_adjust(left=0.16, wspace=0.08)
    keep(fig, "ledger")


def draw_outcomes() -> None:
    t = read("outcomes").set_index("outcome").loc[list(settings.OUTCOMES)]
    t = t.sort_values("effect", ascending=False)
    fig, ax = figure(
        "One of eight differences survives the ledger clearly",
        "Percentage points more among women who had been hurt. Grey is raw, red is after the eight circumstances, with the 95% interval",
        size=(10.5, 5.6),
    )
    place = np.arange(len(t))[::-1]
    ax.axvline(0, color=INK, lw=0.8)
    ax.hlines(place, 100 * (t.effect - 1.96 * t.se), 100 * (t.effect + 1.96 * t.se), color=RED, lw=2.4)
    ax.scatter(100 * t.raw, place, s=70, color=FAINT, edgecolor="white", lw=1.5, zorder=3, label="Raw difference")
    ax.scatter(100 * t.effect, place, s=80, color=RED, edgecolor="white", lw=1.5, zorder=4, label="After the ledger")
    ax.set_yticks(place, t.label)
    bare(ax, x=True)
    ax.tick_params(axis="y", labelsize=11, labelcolor=INK)
    ax.set_xlabel("percentage points")
    ax.legend(loc="lower right")
    fig.subplots_adjust(left=0.40)
    keep(fig, "outcomes")


def draw_first_version() -> None:
    t = read("first_version")
    t = t[t.outcome == "sti"]
    names = ["The eight circumstances", "+ how controlling he is", "+ emotional violence", "+ whether she is afraid of him", "+ whether she was asked about help"]
    fig, axes = figure(
        "Inadmissible controls in my first version",
        "Consequences and parts of the violence, added to the controls one after the other. The outcome is an infection, sore or discharge",
        size=(11.5, 4.5),
        cols=2,
        panel_titles=True,
    )
    place = np.arange(5)[::-1]
    axes[0].barh(place, 100 * t.effect, height=0.56, color=[RED, *[FAINT] * 4])
    axes[0].hlines(place, 100 * (t.effect - 1.96 * t.se), 100 * (t.effect + 1.96 * t.se), color=INK, lw=1.2)
    axes[0].axvline(0, color=INK, lw=0.8)
    axes[0].set_title("Effect in percentage points")
    axes[0].set_yticks(place, names)
    axes[1].barh(place, 100 * t.left_of_violence, height=0.56, color=BLUE)
    for p, v in zip(place, t.left_of_violence):
        axes[1].annotate(f"{v:.0%}", (100 * v, p), xytext=(6, 0), textcoords="offset points", va="center", fontweight=600)
    axes[1].set_title("Share of the violence that the controls don't already know")
    axes[1].set_yticks([])
    axes[1].set_xlim(0, 100)
    bare(axes[0], x=True)
    bare(axes[1])
    axes[1].set_xticks([])
    axes[0].tick_params(axis="y", labelsize=11, labelcolor=INK)
    fig.subplots_adjust(left=0.27, wspace=0.12)
    keep(fig, "first_version")


def draw_benchmarks() -> None:
    t, l = read("benchmarks").set_index("example"), read("benchmarks_ledger")
    job, save = "Trainees against the population survey", "401(k) plan and savings"
    fig, axes = figure("Where the answer is known, the ledger finds it", "On the left a job training programme of the 1970s, next to ordinary earners, where the experiment itself is the answer. On the right a savings plan offered by the employer",
                       size=(13, 5), cols=2, panel_titles=True)  # fmt: skip
    dollars = lambda v: ("+" if v > 0 else "\u2212") + f"${abs(v):,.0f}"
    for ax, name, title in ((axes[0], job, "Earnings in 1978, dollars a year"), (axes[1], save, "Financial savings, dollars")):
        rows = l[l.example == name]
        waterfall(ax, rows.player.tolist(), t.raw[name], rows.phi.to_numpy(), t.effect[name], dollars, "Raw difference", "What is left")
        ax.set_title(title)
        low, high = ax.get_xlim()
        ax.set_xlim(low - 0.02 * (high - low), high + 0.24 * (high - low))
    axes[0].axvline(t.truth[job], color=GREEN, lw=2, ls=(0, (4, 3)))
    axes[0].annotate(f"the experiment {dollars(t.truth[job])}", (t.truth[job], 4), xytext=(-8, 0), textcoords="offset points", ha="right", va="center")
    fig.subplots_adjust(left=0.11, wspace=0.32)
    keep(fig, "benchmarks")


def draw_simulation() -> None:
    t = read("simulation_coverage").set_index("what").loc[["a", "b", "noise"]]
    c = read("simulation_cancelling")
    fig, axes = figure(
        "Two properties of the method, examined on invented people",
        "On the left 2,000 runs, standard errors of the Shapley values. On the right 400 runs with a control whose two pushes cancel exactly",
        size=(12.5, 4.6),
        cols=2,
        panel_titles=True,
    )
    place, h = np.arange(3)[::-1], 0.24
    for k, (col, name, colour) in enumerate(
        [("real_error", "What the error really is", INK), ("promised_error", "Joint influence functions", BLUE), ("promised_if_independent", "My first draft, as if independent", RED)]
    ):
        axes[0].barh(place + (1 - k) * h, t[col], height=h - 0.03, color=colour, label=name)
        for p, v in zip(place + (1 - k) * h, t[col]):
            axes[0].annotate(f"{v:.4f}", (v, p), xytext=(5, 0), textcoords="offset points", va="center", fontsize=9.5, color=SOFT)
    axes[0].set_yticks(place, ["Confounder a", "Confounder b", "Pure noise"])
    axes[0].set_xlim(0, 0.041)
    axes[0].set_xticks([])
    axes[0].legend(loc="center right", bbox_to_anchor=(1.03, 0.58))
    axes[0].set_title("Standard error")
    bare(axes[0])
    bins = np.linspace(0, 16, 49)
    axes[1].hist(c.z_phi.abs(), bins, color=FAINT, label="Shapley value")
    axes[1].hist(c.max_z, bins, color=BLUE, label="Largest step of all coalitions")
    axes[1].axvline(1.96, color=INK, lw=0.8)
    axes[1].set_title("Size of the test statistic, only one test sees the control")
    axes[1].set_xlabel("|z|")
    axes[1].set_yticks([])
    bare(axes[1])
    axes[1].legend(loc="upper right")
    keep(fig, "simulation")


def draw_placebo() -> None:
    t = read("placebo")
    names = {**settings.OUTCOMES}
    fig, ax = figure(
        "Rows that are larger than chance",
        "Shapley value of each circumstance in percentage points. Pale means not larger than what a shuffled, meaningless copy gets in 95 of 100 cases",
        size=(13, 5.4),
    )
    grid = t.pivot(index="outcome", columns="player", values="phi").loc[list(names), list(PLAYER)] * 100
    floor = t.pivot(index="outcome", columns="player", values="floor").loc[list(names), list(PLAYER)] * 100
    top = 3.0
    for i, o in enumerate(grid.index):
        for j, p in enumerate(grid.columns):
            v, real = grid.loc[o, p], abs(grid.loc[o, p]) > floor.loc[o, p]
            tone = mpl.colors.to_rgb(BLUE if v < 0 else GOLD)
            deep = 0.18 + 0.72 * min(abs(v) / top, 1) if real else 0
            ax.add_patch(plt.Rectangle((j + 0.02, len(grid) - 1 - i + 0.04), 0.96, 0.92, color=tuple(1 - deep * (1 - c) for c in tone) if real else "#f6f6f9", lw=0))
            ax.text(
                j + 0.5,
                len(grid) - 0.5 - i,
                signed(v),
                ha="center",
                va="center",
                color=("white" if deep > 0.7 else INK) if real else FAINT,
                fontweight=600 if real else 400,
            )
    ax.set_xlim(0, 8)
    ax.set_ylim(0, len(grid))
    ax.set_xticks(
        np.arange(8) + 0.5,
        [n.replace(" and ", "\nand ").replace("household's ", "household's\n").replace("childhood ", "childhood\n").replace(", ", ",\n") for n in PLAYER.values()],
    )
    ax.xaxis.tick_top()
    ax.set_yticks(np.arange(len(grid))[::-1] + 0.5, [names[o] for o in grid.index])
    ax.tick_params(labelcolor=INK)
    bare(ax)
    ax.grid(False)
    fig.subplots_adjust(left=0.31, top=0.74, bottom=0.04)
    keep(fig, "placebo")


def edges() -> pd.DataFrame:
    """The lines of the women's graph with what is known about each of them."""
    t = read("graph_lines")
    t = t[t.line].copy()
    t["open"] = t["from"].isna()
    t["from"], t["to"] = t["from"].fillna(t["first"]), t["to"].fillna(t["second"])
    return t.merge(read("graph_arrows"), on=["from", "to"], how="left")


def halves_of_boxes() -> dict[str, tuple[float, float]]:
    """Half the width and height of each box in the drawing, as shares of its width and height."""
    from .life_graph import NODES

    return {k: (0.0036 * max(map(len, n.short.split("\n"))) + 0.0075, 0.0225 + 0.0115 * n.short.count("\n")) for k, n in NODES.items()}


def routes(pairs: list[tuple[str, str]]) -> dict[tuple[str, str], tuple]:
    """A soft curve for every line, bent just enough to pass by the boxes of the other features."""
    from .life_graph import NODES

    half, s, out = halves_of_boxes(), np.linspace(0, 1, 80)[:, None], {}
    for a, b in pairs:
        best = None
        for bend in sorted(np.arange(-0.36, 0.361, 0.02), key=abs):
            p, q, e = (np.array(v) for v in way(NODES[a].spot, NODES[b].spot, half[a], half[b], bend))
            line = (1 - s) ** 2 * p + 2 * s * (1 - s) * q + s**2 * e
            hit = sum((np.all(np.abs(line - NODES[k].spot) < np.array(half[k]) * 1.18, axis=1)).mean() for k in NODES if k not in (a, b))
            outside = np.maximum(line[:, 1] - 0.985, 0).max() + np.maximum(0.055 - line[:, 1], 0).max()
            cost = 9 * hit + 6 * outside + abs(bend)
            if best is None or cost < best[0] - 1e-9:
                best = (cost, (tuple(p), tuple(q), tuple(e)))
        out[a, b] = best[1]
    return out


def way(a: tuple, b: tuple, half_a: tuple, half_b: tuple, bend: float = 0.0) -> tuple:
    """A soft curve from the border of one box to the border of the other. Returns its beginning, its handle and its end."""
    (x0, y0), (x1, y1) = a, b
    handle = ((x0 + x1) / 2, (y0 + y1) / 2 + bend) if abs(x1 - x0) > 0.1 else ((x0 + x1) / 2 + bend, (y0 + y1) / 2)

    def border(c: tuple, half: tuple) -> tuple:
        dx, dy = handle[0] - c[0], handle[1] - c[1]
        part = min(half[0] / abs(dx) if dx else 9, half[1] / abs(dy) if dy else 9)
        return c[0] + part * dx, c[1] + part * dy

    return border(a, half_a), handle, border(b, half_b)


SAID = {  # the direct effect in the unit of the feature, for the arrows around the violence
    ("childhood", "violence"): lambda e: f"{100 * e:+.0f} points",
    ("drinking", "violence"): lambda e: f"{100 * e:+.0f} points a step",
    ("marriage", "violence"): lambda e: f"{100 * e:+.1f} points a year".replace("-", "−"),
    ("age", "violence"): lambda e: f"{100 * e:+.1f} points a year",
    ("violence", "infection"): lambda e: f"{100 * e:+.1f} points",
}


def draw_causal_graph() -> None:
    """The centre. Eighteen features of a woman's life, and the lines that survive every coalition."""
    from .life_graph import NODES, STAGES

    t = edges()
    fig, ax = plt.subplots(figsize=(14.6, 8.2))
    fig.subplots_adjust(0, 0, 1, 1)
    path = routes(list(zip(t["from"], t.to)))
    ax.text(0.004, -0.085, "How eighteen features of a woman's life arrange themselves", fontsize=20, fontweight=600, va="center")
    ax.text(0.004, -0.035, f"{read('graph_nodes').women[0]:,} women who live with their husband. A line stands only if the two features stay related in all 65,536 coalitions of the others", fontsize=12.5, color=SOFT, va="center")
    middle = [0.075, 0.225, 0.375, 0.53, 0.735, 0.935]
    for k, (x, name) in enumerate(zip(middle, STAGES, strict=True)):
        ax.text(x, 0.028, name, fontsize=12, fontweight=600, color=SOFT, ha="center", va="center")
        if k:
            ax.axvline((x + middle[k - 1]) / 2 if k != 4 else 0.61, 0.0, 0.875, color=GRID, lw=1.2, zorder=0)
    for r in t.itertuples():
        a, b = r[t.columns.get_loc("from") + 1], r.to
        ours, theirs = a == "violence" or (r.open and b == "violence"), b == "violence" and not r.open
        colour = RED if ours else BLUE if theirs else "#c3c4d6"
        width = (1.1 + 9 * np.sqrt(r.share) if not r.open else 2.0) if ours or theirs else (0.8 + 4 * np.sqrt(r.share) if not r.open else 1.1)
        p, q, e = (np.array(v) for v in path[a, b])
        s_ = np.linspace(0, 1, 60)[:, None]
        line = (1 - s_) ** 2 * p + 2 * s_ * (1 - s_) * q + s_**2 * e
        z = 3 if ours or theirs else 1
        ax.plot(*line.T, color=colour, lw=width, ls=(0, (4, 3)) if r.open else "-", zorder=z, solid_capstyle="butt")
        if not r.open:
            ax.annotate("", line[-1], line[-4], arrowprops={"arrowstyle": "-|>", "color": colour, "lw": 0.1, "mutation_scale": 15 + 1.6 * width, "shrinkA": 0, "shrinkB": 0}, zorder=z)
        if (a, b) in SAID:
            at = line[30]
            ax.text(*at, SAID[a, b](r.effect), fontsize=11.5, fontweight=600, color="#a8432e" if ours else "#3b4bc0", ha="center", va="center", zorder=6, bbox={"boxstyle": "round,pad=0.22", "fc": "white", "ec": "none", "alpha": 0.93})
    for k, n in NODES.items():
        main = k == "violence"
        ax.text(*n.spot, n.short, ha="center", va="center", fontsize=12.5, fontweight=600, color="white" if main else INK, zorder=5, linespacing=1.15,
                bbox={"boxstyle": "round,pad=0.42", "fc": RED if main else "#eef0ff", "ec": "white", "lw": 2})  # fmt: skip
    ax.set(xlim=(0, 1), ylim=(1.06, -0.11))
    ax.text(0.004, 1.035, "Blue arrows lead to the violence, red ones come from it. Dashed lines have no direction, because the survey can't tell it. The thicker the arrow, the larger its Shapley share.", fontsize=12, color=SOFT, va="center")
    ax.axis("off")
    keep(fig, "causal_graph")


def draw_shapley_test() -> None:
    """The Shapley value as a statistic. Left what luck alone gives, right the real values for the violence."""
    from .life_graph import NODES

    u, t = read("graph_useless").query("n == 3000"), read("graph_shapley").query("to == 'violence'").sort_values("phi", ascending=False)
    lines = edges()
    kept = set(lines[lines.to == "violence"]["from"]) | set(lines[lines["from"] == "violence"].to)
    fig, axes = figure("The Shapley value as a statistical test", "How large does the Shapley value of a useless feature become, and which features of the women's lives lie beyond that", size=(13.5, 6.6), cols=2, panel_titles=True)
    ax = axes[0]
    ax.hist(u.phi_n, np.linspace(0, 6, 49), color=PALE[BLUE], ec="white", lw=1)
    c = u.threshold_n.mean()
    ax.axvline(c, color=RED, lw=2)
    ax.annotate(f"Critical value in closed form, {c:.2f}\n{100 * (u.phi_n > u.threshold_n).mean():.1f} of 100 useless features lie beyond it", (c, 0.62), xycoords=("data", "axes fraction"), xytext=(10, 0), textcoords="offset points", fontsize=11, va="center", linespacing=1.4)
    ax.set_title("2,000 samples with a feature that means nothing")
    ax.set_xlabel("sample size times Shapley value")
    ax.set_yticks([])
    bare(ax)
    ax = axes[1]
    place = np.arange(len(t))[::-1]
    direct_ = t["from"].isin(kept)
    ax.hlines(place, t.threshold, t.phi, color=GRID, lw=2, zorder=1)
    ax.scatter(t.threshold, place, marker="|", s=150, color=RED, lw=2.2, zorder=3, label="Its critical value")
    ax.scatter(t.phi[direct_], place[direct_], s=75, color=BLUE, zorder=4, label="Shapley value, the line stands")
    ax.scatter(t.phi[~direct_], place[~direct_], s=75, fc="white", ec=BLUE, lw=1.8, zorder=4, label="Shapley value, the line falls in another coalition")
    ax.set_xscale("log")
    ax.set_xticks([1e-4, 1e-3, 1e-2, 5e-2], ["0.01%", "0.1%", "1%", "5%"])
    ax.minorticks_off()
    ax.set_yticks(place, [NODES[k].short.replace("\n", " ") for k in t["from"]])
    ax.tick_params(axis="y", labelcolor=INK)
    ax.set_title("What each feature explains of the violence")
    ax.set_xlabel("Shapley value, share of the variance of the violence (logarithmic)")
    bare(ax, x=True)
    fig.subplots_adjust(wspace=0.42, bottom=0.2)
    ax.legend(loc="upper center", bbox_to_anchor=(0.36, -0.13), ncols=3, columnspacing=1.2, handletextpad=0.3)
    keep(fig, "shapley_test")


def draw_every_coalition() -> None:
    """The lattice of four pairs. Its average is the Shapley value, its left end decides about the line."""
    from .life_graph import NODES

    t, lines, value = read("graph_coalitions"), read("graph_lines").set_index(["first", "second"]), read("graph_shapley").set_index(["from", "to"])
    pairs = [("childhood", "violence"), ("violence", "infection"), ("schooling", "violence"), ("wealth", "violence")]
    fig, axes = figure("Every coalition has to agree before a line is drawn", "How much of the variance a feature adds in each of the 65,536 coalitions of the other sixteen. The scale is logarithmic", size=(13.5, 6.8), rows=2, cols=2, panel_titles=True)
    for ax, (a, b) in zip(axes.flat, pairs, strict=True):
        d, r, v = t[(t["from"] == a) & (t.to == b)], lines.loc[(a, b)], value.loc[(a, b)]
        colour = BLUE if r.line else GOLD
        ax.bar(np.sqrt(d.gain_from * d.gain_to), d.coalitions, width=(d.gain_to - d.gain_from) * 0.9, color=colour, zorder=3)
        ax.axvline(v.phi, color=INK, lw=1.4, ls=(0, (4, 3)), zorder=4)
        top = d.coalitions.max()
        ax.annotate("Shapley value", (v.phi, 1.12 * top), xytext=(-6, 0), textcoords="offset points", fontsize=11, va="center", ha="right")
        least = max(d.gain_from.min(), 1.15e-7)
        ax.scatter([least], [0], s=70, color=RED, ec="white", lw=1.4, zorder=6, clip_on=False)
        ax.annotate(f"weakest coalition,\n{'the line stands' if r.line else 'the line falls'}", (least, 0.04 * top), xytext=(least / 2.2, 0.42 * top), ha="right", fontsize=11, fontweight=600, linespacing=1.35, arrowprops={"arrowstyle": "-", "color": INK, "lw": 0.9, "relpos": (1, 0)})
        ax.set(xscale="log", xlim=(8e-8, 0.12), ylim=(0, 1.22 * top), yticks=[])
        ax.set_xticks([1e-7, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1], ["0", "0.0001%", "0.001%", "0.01%", "0.1%", "1%", "10%"])
        ax.minorticks_off()
        ax.set_title(f"{NODES[a].label} and {'his violence' if b == 'violence' else 'infections'}")
        bare(ax)
    fig.subplots_adjust(hspace=0.6, wspace=0.08, left=0.01)
    keep(fig, "every_coalition")


def draw_known_graphs() -> None:
    t = read("graph_known")
    look = {"Shapley graph": BLUE, "PC, 5%": RED, "PC, 1%": GOLD}
    fig, axes = figure("The Shapley graph against graphs that are known", f"{t.graphs[0] * t.groupby(['curved', 'n']).ngroups:,} invented worlds with eight features. PC uses the usual test for straight lines", size=(13.5, 5.4), cols=3, panel_titles=True)
    names = [f"{'curved' if c else 'straight'}, {n:,}" for c in (False, True) for n in (500, 2000, 8000)]
    for ax, (col, title, k) in zip(axes, [("false_line", "Graphs with at least one false line, in 100", 100), ("recall", "True lines that were found, in 100", 100), ("distance", "Marks that differ from the true graph", 1)], strict=True):
        for m, colour in look.items():
            v = k * t[t.method == m][col].to_numpy()
            ax.plot(range(3), v[:3], color=colour, marker="o", ms=7, label=m)
            ax.plot(range(3, 6), v[3:], color=colour, marker="o", ms=7)
        ax.set_xticks(range(6), names, rotation=28, ha="right")
        ax.set_title(title)
        ax.set_ylim(0)
        bare(ax, y=True)
    axes[0].axhline(5, color=INK, lw=1, ls=(0, (3, 3)))
    axes[0].annotate("5 are allowed", (5.2, 5), xytext=(0, 5), textcoords="offset points", fontsize=10, color=SOFT, ha="right")
    axes[1].set_ylim(0, 102)
    axes[0].legend(loc="upper left")
    fig.subplots_adjust(bottom=0.2, wspace=0.16)
    keep(fig, "known_graphs")


def draw_waves() -> None:
    t, w = read("outcomes").set_index("outcome"), read("waves").set_index(["outcome", "wave"])
    rows = [("All of India, 60,705 women", t.effect["sti"], t.se["sti"], RED)]
    rows += [
        ("First wave of states, 2019 to January 2020", *w.loc[("sti", 1), ["effect", "se"]], BLUE),
        ("Second wave of states, 2020 to 2021", *w.loc[("sti", 2), ["effect", "se"]], BLUE),
    ]
    r = t.loc["sti"]
    rows += [("Without survey weights", r.unweighted, r.unweighted_se, FAINT), ("Violence at any time, not dated", r.ever, r.ever_se, FAINT), ("Doubly robust, average woman", r.everybody, r.everybody_se, FAINT),
             ("Doubly robust, women who were hurt", r.those_hurt, r.those_hurt_se, FAINT), ("Only between women with the same interviewer", r.same_interviewer, r.same_interviewer_se, GOLD)]  # fmt: skip
    fig, ax = figure(
        "The effect on infections, asked in eight ways",
        "Percentage points with the 95% interval. The strictest comparison gives the smallest answer, and it is still far from zero",
        size=(10.5, 4.9),
    )
    for p, (_, v, se, colour) in zip(range(len(rows))[::-1], rows):
        ax.hlines(p, 100 * (v - 1.96 * se), 100 * (v + 1.96 * se), color=colour, lw=2.6)
        ax.scatter(100 * v, p, s=80, color=colour, edgecolor="white", lw=1.5, zorder=3)
        ax.annotate(f"{100 * v:.1f}", (100 * (v + 1.96 * se), p), xytext=(8, 0), textcoords="offset points", va="center", fontweight=600)
    ax.axvline(0, color=INK, lw=0.8)
    ax.set_yticks(range(len(rows))[::-1], [r[0] for r in rows])
    ax.set_xlim(-0.2, 9.2)
    bare(ax, x=True)
    ax.set_xlabel("percentage points")
    ax.tick_params(axis="y", labelsize=11, labelcolor=INK)
    fig.subplots_adjust(left=0.36)
    keep(fig, "waves")


def draw_explore() -> None:
    t, first = read("explore_groups"), read("explore_first_time")
    fig, axes = figure(
        "Violence isn't spread evenly, and it begins early",
        "Share of ever-married women who were ever hurt by their husband, physically or sexually, and when it began",
        size=(13, 6.4),
        cols=2,
        panel_titles=True,
    )
    order = {"Her childhood home": ["father didn't beat her mother", "father beat her mother"], "His drinking": ["doesn't drink", "often drunk"], "The household's wealth": ["richest fifth", "poorest fifth"],
             "Her schooling": ["12 and more", "none"], "Age at marriage": ["25 and more", "under 15"]}  # fmt: skip
    names, values, colours = [], [], []
    for what, groups in order.items():
        for k, g in enumerate(groups):
            names.append(f"{what}, {g}")
            values.append(100 * t[(t.what == what) & (t.group == g)].share_hurt.iloc[0])
            colours.append(BLUE if k else FAINT)
    bars(axes[0], names, values, colours, [f"{v:.0f}%" for v in values])
    axes[0].set_title("The least and the most exposed groups")
    bars(axes[1], [w[0].upper() + w[1:] for w in first.when], 100 * first.share, BLUE, [f"{100 * v:.0f}%" for v in first.share])
    axes[1].set_title("When it began after the wedding, among the women who were hurt")
    fig.subplots_adjust(left=0.27, wspace=0.55)
    keep(fig, "explore")


def draw_asking() -> None:
    t = read("asking").iloc[0]
    fig, ax = figure("Where a private question is needed most", "Share of women who had been hurt by their husband at least a year before", size=(9, 3.4))
    bars(ax, ["Women with infection, sore or discharge", "All women", "Women without such a complaint"], [100 * t.hurt_among_complaints, 100 * t.hurt_among_all, 100 * t.hurt_among_others], [RED, FAINT, FAINT],
         [f"{100 * v:.0f}%" for v in (t.hurt_among_complaints, t.hurt_among_all, t.hurt_among_others)])  # fmt: skip
    ax.set_xlim(0, 46)
    fig.subplots_adjust(left=0.40, bottom=0.05)
    keep(fig, "asking")


def draw_sensitivity() -> None:
    t, o = read("as_strong_as"), read("outcomes").set_index("outcome")
    t = t[t.outcome == "sti"].sort_values("would_shift", ascending=False)
    fig, ax = figure(
        "What a hidden cause would have to be",
        "How far a hidden confounder as strong as each known circumstance could move the effect on infections, in percentage points",
        size=(10, 4.8),
    )
    bars(ax, [PLAYER[p] for p in t.player], 100 * t.would_shift, BLUE, [f"{100 * v:.1f}" for v in t.would_shift])
    ax.axvline(100 * o.effect["sti"], color=RED, lw=2, ls=(0, (4, 3)))
    ax.annotate(f"the whole effect {100 * o.effect['sti']:.1f}", (100 * o.effect["sti"], 0.1), xytext=(-8, 0), textcoords="offset points", ha="right", va="center")
    ax.set_xlim(0, 100 * o.effect["sti"] * 1.12)
    fig.subplots_adjust(left=0.27)
    keep(fig, "sensitivity")


def draw_all() -> None:
    use()
    for draw in (
        draw_causal_graph,
        draw_shapley_test,
        draw_every_coalition,
        draw_known_graphs,
        draw_ledger,
        draw_outcomes,
        draw_first_version,
        draw_benchmarks,
        draw_simulation,
        draw_placebo,
        draw_waves,
        draw_explore,
        draw_asking,
        draw_sensitivity,
    ):
        draw()
        plt.close("all")
