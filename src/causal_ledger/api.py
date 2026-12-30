"""A small web service: send a table, get its ledger. It knows nothing about the survey, keeps nothing, and gives no number about a single person.

It is meant for any question of the kind "how much of this difference is the offer, and how much is who got it?"."""

from __future__ import annotations

import numpy as np
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from .ledger import build, standardise

app = FastAPI(title="The causal ledger", version="1.0.0")


class Table(BaseModel):
    treatment: list[float] = Field(min_length=200, max_length=200_000, description="0 or 1, or an amount")
    outcome: list[float]
    players: dict[str, list[list[float]]] = Field(min_length=1, max_length=8, description="For each group of controls its columns. Only what was settled before the treatment")
    cluster: list[int] | None = Field(None, description="Who belongs together, for example the same shop or village")


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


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
