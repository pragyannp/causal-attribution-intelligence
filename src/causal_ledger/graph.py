"""What could cause what. The ledger says how much a circumstance moves the estimate. It can't say whether that circumstance came before the
violence or after it. For this there is a drawing with arrows, and the calendar."""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd

TIERS = [  # nothing later can cause something earlier
    ["Violence in her childhood", "Her age"],
    ["Her schooling"],
    ["Age at marriage", "Husband's schooling"],
    ["His drinking", "Wealth"],
    ["Violence"],
    ["Infection or symptoms", "Anaemia", "Height (placebo)"],
]


def table(w: pd.DataFrame) -> pd.DataFrame:
    """One number for each circumstance, compared inside the same state and the same kind of place."""
    t = pd.DataFrame({
        "Violence in her childhood": (w.father_beat_mother == 1).astype(float), "Her age": w.age, "Her schooling": w.school_years, "Age at marriage": w.age_married,
        "Husband's schooling": w.his_school_years, "His drinking": w.his_drinking, "Wealth": w.wealth, "Violence": w.exposed,
        "Infection or symptoms": w.sti, "Anaemia": w.anaemia, "Height (placebo)": w.height,
    })  # fmt: skip
    place = w.state * 10 + w.village
    keep = t.notna().all(axis=1)
    t, place = t[keep].astype(float), place[keep]
    return (t - t.groupby(place).transform("mean")).reset_index(drop=True)


def search(t: pd.DataFrame, alpha: float = 0.01) -> set[tuple[str, str, bool]]:
    """The PC algorithm (Spirtes and Glymour) with the order of a life as background knowledge. Returns (from, to, has a direction)."""
    from causallearn.graph.GraphNode import GraphNode
    from causallearn.search.ConstraintBased.PC import pc
    from causallearn.utils.PCUtils.BackgroundKnowledge import BackgroundKnowledge

    names = list(t.columns)
    known = BackgroundKnowledge()
    for level, group in enumerate(TIERS):
        for name in group:
            known.add_node_to_tier(GraphNode(f"X{names.index(name) + 1}"), level)
    for a in TIERS[-1]:  # the outcomes don't cause each other here
        for b in TIERS[-1]:
            if a != b:
                known.add_forbidden_by_node(GraphNode(f"X{names.index(a) + 1}"), GraphNode(f"X{names.index(b) + 1}"))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        g = pc(t.to_numpy(), alpha, "fisherz", True, 0, -1, background_knowledge=known, show_progress=False).G.graph
    out, tier = set(), {n: i for i, group in enumerate(TIERS) for n in group}
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            if g[i, j] == 0 and g[j, i] == 0:
                continue
            a, b = names[i], names[j]
            if tier[a] != tier[b]:
                out.add((a, b, True) if tier[a] < tier[b] else (b, a, True))
            elif g[i, j] == -1 and g[j, i] == 1:
                out.add((a, b, True))
            elif g[i, j] == 1 and g[j, i] == -1:
                out.add((b, a, True))
            else:
                out.add((*sorted((a, b)), False))
    return out


def steady(t: pd.DataFrame, rounds: int = 40, seed: int = 0) -> pd.DataFrame:
    """In how many of 40 random halves of the women does an arrow come back?"""
    g, count = np.random.default_rng(seed), {}
    for _ in range(rounds):
        for edge in search(t.iloc[g.choice(len(t), len(t) // 2, replace=False)]):
            count[edge] = count.get(edge, 0) + 1
    whole = search(t)
    rows = [{"from": a, "to": b, "directed": c, "in_all_women": (a, b, c) in whole, "share_of_halves": n / rounds} for (a, b, c), n in count.items()]
    return pd.DataFrame(rows).sort_values(["share_of_halves", "from", "to"], ascending=[False, True, True])
