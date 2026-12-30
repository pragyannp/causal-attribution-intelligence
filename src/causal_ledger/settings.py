"""All settings that are used in more than one place, with where they come from."""

from __future__ import annotations

import os
from pathlib import Path

HOME = Path(os.environ.get("LEDGER_HOME", Path(__file__).resolve().parents[2]))
RAW = Path(os.environ.get("LEDGER_DATA", HOME / "data" / "raw"))
SURVEY = Path(os.environ.get("LEDGER_SURVEY", RAW / "IAIR7EFL.DTA"))  # the women's file of NFHS-5, see data/README.md
REPORTS = Path(os.environ.get("LEDGER_REPORTS", HOME / "reports"))
ARTIFACTS = Path(os.environ.get("LEDGER_ARTIFACTS", HOME / "artifacts"))  # single answers live here and never leave this folder
SQL = Path(__file__).resolve().parents[2] / "sql"
SEED = 7
WORKERS = int(os.environ.get("LEDGER_WORKERS", 4))
FOLDS = 5
SHUFFLES = 200  # of the combinatorial placebo, for each player

# The players: circumstances that were settled before the violence, or that violence can hardly change. In the order of a life.
PLAYERS = {
    "childhood": "Her childhood home",
    "caste": "Caste and religion",
    "schooling": "Her schooling",
    "marriage": "Age and marriage",
    "husband": "Husband's schooling and work",
    "drinking": "His drinking",
    "wealth": "The household's wealth",
    "place": "State, town or village",
}

# Written down before any adjusted effect was looked at. Every outcome is a share of women, and more is always worse.
OUTCOMES = {
    "sti": "Infection, sore or discharge in the last 12 months",
    "loss": "Miscarriage or stillbirth in the last 5 years",
    "anaemia": "Moderate or severe anaemia",
    "unmet": "Unmet need for contraception",
    "unplanned": "Last pregnancy not wanted at that time",
    "care": "Fewer than 4 check-ups in the last pregnancy",
    "home": "Last birth outside a health facility",
    "small": "Last child small at birth",
}
PLACEBO = {"height": "Her height in cm"}  # no husband can change it, so an effect on it would be hidden confounding
TELLING = {"thyroid": "Thyroid disorder, as she says", "asthma": "Asthma or another chronic lung disease, as she says"}  # would rise too if hurt women only told more
PENALTIES = [1e-4, 1e-3, 1e-2, 3e-2, 1e-1, 3e-1, 1]  # tried for the ridge regressions, see reports/tries.csv
PENALTY = 3e-1  # the best average prediction over all outcomes
