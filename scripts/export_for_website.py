"""python scripts/export_for_website.py <folder assets/js> : writes the 256 estimates of four outcomes for the figure on my website. Totals only, no woman's answer goes with it."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
SHOWN = {"sti": 100, "care": 100, "home": 100, "height": 1}  # outcome, and what turns its unit into points or centimetres
PLAYERS = {
    "childhood": "Her childhood home", "caste": "Caste and religion", "schooling": "Her schooling", "marriage": "Age and marriage",
    "husband": "Husband’s school and work", "drinking": "His drinking", "wealth": "Wealth", "place": "The place",
}  # fmt: skip


def main() -> None:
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
