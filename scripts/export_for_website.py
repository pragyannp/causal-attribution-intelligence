"""python scripts/export_for_website.py <folder assets/js> : writes the causal graph with its tests, and the 256 estimates of four outcomes, for the
figures on my website. Totals only, no woman's answer goes with it."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

from causal_ledger.life_graph import NODES, STAGES

ROOT = Path(__file__).resolve().parent.parent
SHOWN = {"sti": 100, "care": 100, "home": 100, "height": 1}  # outcome, and what turns its unit into points or centimetres
PLAYERS = {
    "childhood": "Her childhood home", "caste": "Caste and religion", "schooling": "Her schooling", "marriage": "Age and marriage",
    "husband": "Husband’s school and work", "drinking": "His drinking", "wealth": "Wealth", "place": "The place",
}  # fmt: skip


NAMES = {  # how a feature is called inside of a sentence, and whether that name is a plural
    "childhood": ("violence in her childhood home", 0), "age": ("her age", 0), "schooling": ("her schooling", 0), "marriage": ("her age at marriage", 0), "husband": ("her husband’s schooling", 0),
    "drinking": ("his drinking", 0), "wealth": ("the wealth of the household", 0), "media": ("newspapers, radio and television", 1), "control": ("his controlling behaviour", 0), "violence": ("his violence", 0),
    "accepts": ("her view that beating is justified", 0), "say": ("her say in decisions", 0), "children": ("the number of her children", 0), "tobacco": ("her use of tobacco", 0),
    "obstacles": ("obstacles to medical care", 1), "infection": ("infections", 1), "haemoglobin": ("her haemoglobin", 0), "bmi": ("her body mass index", 0),
}  # fmt: skip
PHONE = {  # the same graph from the top to the bottom, for a narrow screen
    "childhood": (0.24, 0.055), "age": (0.80, 0.055), "schooling": (0.52, 0.165), "marriage": (0.22, 0.275), "husband": (0.76, 0.275), "drinking": (0.17, 0.40), "wealth": (0.52, 0.40), "media": (0.86, 0.40),
    "control": (0.15, 0.525), "violence": (0.40, 0.60), "accepts": (0.76, 0.545), "say": (0.76, 0.66), "tobacco": (0.14, 0.70), "children": (0.48, 0.74),
    "infection": (0.16, 0.86), "obstacles": (0.78, 0.86), "haemoglobin": (0.28, 0.96), "bmi": (0.74, 0.96),
}  # fmt: skip


def life_graph(folder: Path) -> None:
    """Nodes, pairs and arrows. A pair holds the Shapley value and the critical value in both directions, and what is left in its weakest coalition."""
    read = lambda name: pd.read_csv(ROOT / "reports" / f"{name}.csv")
    nodes, lines, arrows = read("graph_nodes"), read("graph_lines"), read("graph_arrows")
    test = read("graph_shapley").set_index(["from", "to"])
    names = list(NODES)
    short = lambda v: float(f"{v:.3g}")
    pairs = []
    for r in lines.itertuples():
        a, b = r.first, r.second
        there, back = test.loc[(a, b)], test.loc[(b, a)]
        way = 0 if not r.line else 3 if isinstance(r[lines.columns.get_loc("from") + 1], float) else 1 if r[lines.columns.get_loc("from") + 1] == a else 2
        pairs.append([names.index(a), names.index(b), short(there.phi), short(there.threshold), short(back.phi), short(back.threshold), int(min(there.p_holm, back.p_holm) < 0.05), max(short(r.gain_weakest), 0), max(short(r.gain_back), 0), way, round(float(r.in_halves), 3)])
    out = {
        "women": int(nodes.women[0]), "stages": STAGES,
        "nodes": [{"id": k, "short": n.short.replace("'", "’").split("\n"), "say": NAMES[k][0], "many": NAMES[k][1], "stage": n.stage, "spot": n.spot, "phone": PHONE[k], "explained": round(float(nodes.set_index("feature").foreseen_by_causes[k]), 4)} for k, n in NODES.items()],
        "pairs": pairs,
        "arrows": [[names.index(r[1]), names.index(r.to), short(r.share), short(r.se), short(r.effect), short(r.effect_se)] for r in arrows.itertuples()],
    }  # fmt: skip
    text = "/* lifegraph-data.js: the causal graph of the women's lives, written by scripts/export_for_website.py of the project. A pair is [i, j, value i to j, critical, value j to i, critical, relevant, least gain i to j, least gain j to i, 0 no line 1 i to j 2 j to i 3 open, share of the halves] */\n"
    (folder / "lifegraph-data.js").write_text(text + f"window.PNP_LIFEGRAPH = {json.dumps(out, ensure_ascii=False, separators=(',', ':'))};\n", encoding="utf-8", newline="\n")


def main() -> None:
    life_graph(Path(sys.argv[1]))
    read = lambda name: pd.read_csv(ROOT / "reports" / f"{name}.csv")
    table, book, waves = read("coalitions"), read("ledger"), read("waves").set_index(["outcome", "wave"])
    totals = read("outcomes").set_index("outcome")
    out = {"players": list(PLAYERS.items()), "outcomes": {}}
    for o, unit in SHOWN.items():
        t = table[table.outcome == o].sort_values("coalition")
        assert t.coalition.tolist() == list(range(256))
        rows = book[book.outcome == o].set_index("player").loc[list(PLAYERS)]
        out["outcomes"][o] = {
            "women": int(totals.women[o]),
            "tau": [round(float(v * unit), 3) for v in t.tau],
            "se": [round(float(v * unit), 3) for v in t.se],
            "row": [round(float(v * unit), 3) for v in rows.phi],
            "error": [round(float(v * unit), 3) for v in rows.se],
            "waves": [round(float(waves.effect[o, k] * unit), 1) for k in (1, 2)],
            "same": [round(float(totals[c][o] * unit), 2) for c in ("same_interviewer", "same_interviewer_se")],
        }
    text = "/* ledger-data.js: the 256 estimates of four outcomes, written by scripts/export_for_website.py of the project. Bit j of a number says whether circumstance j is in the books */\n"
    (Path(sys.argv[1]) / "ledger-data.js").write_text(text + f"window.PNP_LEDGERDATA = {json.dumps(out, ensure_ascii=False, separators=(',', ':'))};\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
