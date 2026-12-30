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


def draw_centre() -> None:
    fig, axes = figure("The circumstances explain missed check-ups, but not the infections", "Difference between women who had been hurt by their husband before and those who hadn't. Percentage points, and centimetres for the placebo",
                       size=(13.5, 5.6), cols=3, panel_titles=True)  # fmt: skip
    for ax, (o, title) in zip(axes, {"care": "Fewer than 4 check-ups in pregnancy", "sti": "Infection, sore or discharge", "height": "Placebo: her height in cm"}.items()):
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
    keep(fig, "centre")


def draw_outcomes() -> None:
    t = read("outcomes").set_index("outcome").loc[list(settings.OUTCOMES)]
    t = t.sort_values("effect", ascending=False)
    fig, ax = figure(
        "One of eight differences survives the ledger clearly",
        "Percentage points more among women who had been hurt. Grey: raw. Red: after the eight circumstances, with the 95% interval",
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
        "How my first version erased a real effect",
        "Consequences and parts of the violence, added to the controls one after the other. Outcome: infection, sore or discharge",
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
    fig, axes = figure("Where the answer is known, the ledger finds it", "Left: a job training programme of the 1970s, next to ordinary earners. The experiment itself is the answer. Right: a savings plan offered by the employer",
                       size=(13, 5), cols=2, panel_titles=True)  # fmt: skip
    dollars = lambda v: ("+" if v > 0 else "\u2212") + f"${abs(v):,.0f}"
    for ax, name, title in ((axes[0], job, "Earnings in 1978, dollars a year"), (axes[1], save, "Financial savings, dollars")):
        rows = l[l.example == name]
        waterfall(ax, rows.player.tolist(), t.raw[name], rows.phi.to_numpy(), t.effect[name], dollars, "Raw difference", "What is left")
        ax.set_title(title)
        low, high = ax.get_xlim()
        ax.set_xlim(low - 0.02 * (high - low), high + 0.24 * (high - low))
    axes[0].axvline(t.truth[job], color=GREEN, lw=2, ls=(0, (4, 3)))
    axes[0].annotate(f"the experiment: {dollars(t.truth[job])}", (t.truth[job], 4), xytext=(-8, 0), textcoords="offset points", ha="right", va="center")
    fig.subplots_adjust(left=0.11, wspace=0.32)
    keep(fig, "benchmarks")


def draw_simulation() -> None:
    t = read("simulation_coverage").set_index("what").loc[["a", "b", "noise"]]
    c = read("simulation_cancelling")
    fig, axes = figure(
        "Two promises of the method, tried on invented people",
        "Left: 2,000 runs, standard errors of the Shapley values. Right: 400 runs with a control whose two pushes cancel exactly",
        size=(12.5, 4.6),
        cols=2,
        panel_titles=True,
    )
    place, h = np.arange(3)[::-1], 0.24
    for k, (col, name, colour) in enumerate(
        [("real_error", "What the error really is", INK), ("promised_error", "Joint influence functions", BLUE), ("promised_if_independent", "My first draft: independent", RED)]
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
    axes[1].set_title("Size of the test statistic: only one test sees the control")
    axes[1].set_xlabel("|z|")
    axes[1].set_yticks([])
    bare(axes[1])
    axes[1].legend(loc="upper right")
    keep(fig, "simulation")


def draw_placebo() -> None:
    t = read("placebo")
    names = {**settings.OUTCOMES}
    fig, ax = figure(
        "Which rows are larger than noise?",
        "Shapley value of each circumstance in percentage points. Pale: not larger than what a shuffled, meaningless copy gets in 95 of 100 cases",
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


SPOTS = {
    "Violence in her childhood": (0.09, 0.80), "Her age": (0.09, 0.34), "Her schooling": (0.27, 0.60), "Age at marriage": (0.44, 0.22), "Husband's schooling": (0.44, 0.92),
    "His drinking": (0.60, 0.72), "Wealth": (0.60, 0.40), "Violence": (0.76, 0.56), "Infection or symptoms": (0.93, 0.80), "Anaemia": (0.93, 0.48), "Height (placebo)": (0.93, 0.16),
}  # fmt: skip


def draw_graph() -> None:
    t = read("graph")
    t = t[t.in_all_women & (t.share_of_halves >= 0.75)]
    fig, ax = figure(
        "What could cause what",
        "Arrows that the PC algorithm finds in all women and in at least 3 of 4 random halves of them. Nothing later may cause something earlier",
        size=(12, 6),
    )
    half = {k: (0.0036 * len(k) + 0.013, 0.036) for k in SPOTS}  # half the width and height of each box

    def border(inner: str, other: str) -> tuple:
        """Where the straight line from one box to the other leaves the first one."""
        (x, y), (u, v), (w, h) = SPOTS[inner], SPOTS[other], half[inner]
        part = min(w / abs(u - x) if u != x else 9, h / abs(v - y) if v != y else 9)
        return x + part * (u - x), y + part * (v - y)

    for name, (x, y) in SPOTS.items():
        colour = RED if name == "Violence" else "#fff0c8" if "placebo" in name else "#eef0ff"
        ax.text(
            x,
            y,
            name,
            ha="center",
            va="center",
            fontsize=11,
            fontweight=600,
            color="white" if name == "Violence" else INK,
            zorder=5,
            bbox={"boxstyle": "round,pad=0.45", "fc": colour, "ec": "white", "lw": 1.5},
        )
    for r in t.itertuples():
        main, ours = "Violence" in (r[1], r.to), r[1] == "Violence"
        look = {"color": RED if ours else INK if main else "#b9b9cb", "lw": 2.6 if ours else 1.3 if main else 0.9}
        ends = {"arrowstyle": "-|>", "mutation_scale": 13, "connectionstyle": "arc3,rad=0.05", "shrinkA": 0, "shrinkB": 1}
        ax.annotate("", border(r.to, r[1]), border(r[1], r.to), arrowprops=ends | look, zorder=3 if main else 1)
    ax.set_xlim(0, 1.02)
    ax.set_ylim(0.05, 1)
    ax.axis("off")
    fig.subplots_adjust(left=0.0, right=1, bottom=0.0)
    keep(fig, "graph")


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
            names.append(f"{what}: {g}")
            values.append(100 * t[(t.what == what) & (t.group == g)].share_hurt.iloc[0])
            colours.append(BLUE if k else FAINT)
    bars(axes[0], names, values, colours, [f"{v:.0f}%" for v in values])
    axes[0].set_title("The least and the most exposed groups")
    bars(axes[1], [w[0].upper() + w[1:] for w in first.when], 100 * first.share, BLUE, [f"{100 * v:.0f}%" for v in first.share])
    axes[1].set_title("Of the women who were hurt: when it began after the wedding")
    fig.subplots_adjust(left=0.27, wspace=0.55)
    keep(fig, "explore")


def draw_asking() -> None:
    t = read("asking").iloc[0]
    fig, ax = figure("Where a quiet question is needed most", "Share of women who had been hurt by their husband at least a year before", size=(9, 3.4))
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
        "Infections: how far a hidden confounder as strong as each known circumstance could move the effect, in percentage points",
        size=(10, 4.8),
    )
    bars(ax, [PLAYER[p] for p in t.player], 100 * t.would_shift, BLUE, [f"{100 * v:.1f}" for v in t.would_shift])
    ax.axvline(100 * o.effect["sti"], color=RED, lw=2, ls=(0, (4, 3)))
    ax.annotate(f"the whole effect: {100 * o.effect['sti']:.1f}", (100 * o.effect["sti"], 0.1), xytext=(-8, 0), textcoords="offset points", ha="right", va="center")
    ax.set_xlim(0, 100 * o.effect["sti"] * 1.12)
    fig.subplots_adjust(left=0.27)
    keep(fig, "sensitivity")


def draw_all() -> None:
    use()
    for draw in (
        draw_centre,
        draw_outcomes,
        draw_first_version,
        draw_benchmarks,
        draw_simulation,
        draw_placebo,
        draw_graph,
        draw_waves,
        draw_explore,
        draw_asking,
        draw_sensitivity,
    ):
        draw()
        plt.close("all")
