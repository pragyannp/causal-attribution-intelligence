"""A small web service. Send a table, and get the causal graph of its features or the ledger of one effect. It knows nothing about the survey,
keeps nothing, and gives no number about a single person.

The graph is meant for the question of how the features of a business arrange themselves, and the ledger for the question of how much of a
difference is the offer, and how much is who got it."""

from __future__ import annotations

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from . import shapley_graph as sg
from .features import bends
from .ledger import build, standardise

app = FastAPI(title="Causal attribution", version="2.0.0")


class Table(BaseModel):
    treatment: list[float] = Field(min_length=200, max_length=200_000, description="0 or 1, or an amount")
    outcome: list[float]
    players: dict[str, list[list[float]]] = Field(min_length=1, max_length=8, description="For each group of controls its columns. Only what was settled before the treatment")
    cluster: list[int] | None = Field(None, description="Who belongs together, for example the same shop or village")


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


class Life(BaseModel):
    features: dict[str, list[float]] = Field(min_length=2, max_length=12, description="One list of numbers for each feature")
    order: dict[str, int] | None = Field(None, description="Which feature comes first in time. Equal numbers leave the direction to the data")
    cluster: list[int] | None = Field(None, description="Who belongs together, for example the same shop or village")
    alpha: float = Field(0.05, gt=0, lt=0.5, description="The chance of one or more false lines that you accept")


@app.post("/graph")
def graph(t: Life) -> dict:
    names, n = list(t.features), len(next(iter(t.features.values())))
    if any(len(v) != n for v in t.features.values()) or (t.cluster is not None and len(t.cluster) != n):
        raise HTTPException(422, "All columns need the same length")
    if not 200 <= n <= 200_000:
        raise HTTPException(422, "Between 200 and 200,000 rows are needed")
    if t.order is not None and set(t.order) != set(names):
        raise HTTPException(422, "The order has to name every feature once")
    d = pd.DataFrame(t.features)
    if not np.isfinite(d.to_numpy()).all() or (d.std() == 0).any():
        raise HTTPException(422, "Every feature has to differ between people, and gaps have to be filled before")
    if (d.corr().abs().to_numpy() - np.eye(len(names)) > 0.999).any():
        raise HTTPException(422, "Two features say the same")
    f = sg.prepare(d, {k: bends(d[k]) for k in names if d[k].nunique() > 6}, cluster=None if t.cluster is None else np.array(t.cluster))
    g = sg.lattice(f)
    found = sg.discover(f, g, None if t.order is None else [t.order[k] for k in names], t.alpha)
    phi, test = sg.shapley(g), []
    for i in range(f.p):
        for j in range(f.p):
            if i != j:
                law = sg.useless(f, i, j, most=256)
                test.append({"from": names[i], "to": names[j], "shapley_value": float(phi[i, j]), "critical_value": sg.relevance_threshold(law, n, t.alpha), "p": sg.mixture_tail(n * phi[i, j], law)})
    arrows = []
    for j in range(f.p):
        causes = found.parents(j)
        for i, r in sg.shares(f, j, causes).iterrows():
            arrows.append({"from": names[i], "to": names[j], "share_explained": float(r.share), "share_error": float(r.se), "effect": float(r.effect), "effect_error": float(r.effect_se)})
    return {
        "shapley_test": test, "arrows": arrows, "open_lines": [sorted(names[k] for k in line) for line in found.open],
        "note": "An arrow is a cause only if no hidden feature moves both of its ends. The chance of one or more false lines is at most alpha",
    }  # fmt: skip


@app.post("/ledger")
def ledger(t: Table) -> dict:
    n = len(t.treatment)
    d, y = np.array(t.treatment), np.array(t.outcome)
    if len(y) != n or any(len(c) != n for columns in t.players.values() for c in columns) or (t.cluster is not None and len(t.cluster) != n):
        raise HTTPException(422, "All columns need the same length")
    blocks = {k: np.column_stack(v) for k, v in t.players.items()}
    if not all(np.isfinite(a).all() for a in (d, y, *blocks.values())):
        raise HTTPException(422, "Gaps have to be filled or marked before")
    if d.std() == 0 or any(standardise(b, np.ones(n)).shape[1] == 0 for b in blocks.values()):
        raise HTTPException(422, "The treatment and every group of controls have to differ between people")
    book = build(blocks, d, {"y": y}, cluster=None if t.cluster is None else np.array(t.cluster))["y"]
    phi, se = book.shapley()
    warnings = []
    if book.left_of_d[-1] < 0.5:
        warnings.append("The controls know most of the treatment already. One of them may be a part or a consequence of it")
    rows = []
    for i, name in enumerate(book.names):
        rows.append({"player": name, "push": float(phi[i]), "error": float(se[i]), "agreement": book.agreement(i), "moves_the_estimate_p": book.placebo_test(i)["p"]})
    return {
        "raw": book.raw[0], "raw_error": book.raw[1], "effect": book.effect[0], "effect_error": book.effect[1], "ledger": rows, "warnings": warnings,
        "note": "An effect in the causal sense only if every confounder is among the controls and none of them is a consequence of the treatment",
    }  # fmt: skip


__all__ = ["app"]
