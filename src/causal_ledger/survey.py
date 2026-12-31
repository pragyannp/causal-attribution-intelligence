"""NFHS-5, the National Family Health Survey of India (2019-21): reading, cleaning, and putting cause before effect."""

from __future__ import annotations

import duckdb
import numpy as np
import pandas as pd

from . import settings as s

COLUMNS = """v008 v012 v021 v024 v025 v028 v044 v113 v116 v119 v120 v121 v122 v123 v124 v125 v127 v130 v133 v161 v191 v231 v438 v457 v501 v503 v509
v511 v626a v705 v715 v763a v763b v763c b3_01 m10_1 m14_1 m15_1 m18_1 s116 s234 s728c s728d d005 d102 d104 d106 d107 d108 d109 d113 d114 d119y d121 d129
v157 v158 v159 v171a v201 v213 v445 v456 v463a v463b v463c v463d v463f v463g v463j v463k v463l v463x v467b v467c v467d v467e v467f v467g
v743a v743b v743d v743f v744a v744b v744c v744d v744e""".split()
LANDMARKS = {  # the moment before which the violence must have begun, for each outcome
    "sti": "a year before the interview", "loss": "five years before the interview", "anaemia": "a year before the interview", "unmet": "a year before the interview",
    "unplanned": "the last conception", "care": "the last conception", "home": "the last conception", "small": "the last conception", "height": "a year before the interview",
    "thyroid": "a year before the interview", "asthma": "a year before the interview",
}  # fmt: skip


def _part(path: str, first: int, rows: int) -> pd.DataFrame:
    import pyreadstat

    frame, _ = pyreadstat.read_dta(path, usecols=COLUMNS, row_offset=first, row_limit=rows)
    return frame[(frame.v044 == 1) & (frame.v501 != 0)]


def read() -> pd.DataFrame:
    """The file has 724,115 women and 5,972 columns. Only the needed columns are read, in slices, side by side."""
    import pyreadstat
    from joblib import Parallel, delayed

    _, meta = pyreadstat.read_dta(str(s.SURVEY), metadataonly=True)
    step = 60_000
    parts = Parallel(n_jobs=s.WORKERS)(delayed(_part)(str(s.SURVEY), a, min(step, meta.number_rows - a)) for a in range(0, meta.number_rows, step))
    return pd.concat(parts, ignore_index=True)


def clean(raw: pd.DataFrame) -> pd.DataFrame:
    with duckdb.connect() as db:
        db.register("raw", raw)
        db.execute((s.SQL / "women.sql").read_text(encoding="utf-8"))
        return db.table("women").df()


def log(raw: pd.DataFrame, women: pd.DataFrame) -> pd.DataFrame:
    """The cleaning log: what was changed, for how many women, and why."""
    hurt = women.violence == 1
    rows = [
        ("Women who never married", None, "left out", "The questions about a husband weren't put to them. My first version called them 'not selected' and filled the gaps with a category"),
        ("Husband's schooling: code 97, 98 or a gap", women.his_school_years.isna().sum(), "gap, with a mark", "She doesn't know. 98 years at school is no number"),
        ("Her schooling: a gap", women.school_years.isna().sum(), "gap, with a mark", "Not answered"),
        ("Whether her father beat her mother: 'don't know'", (women.father_beat_mother == 2).sum(), "a group of its own", "It is an answer, and often not a neutral one"),
        ("Anaemia: no measurement", women.anaemia.isna().sum(), "left out of this outcome only", "Blood wasn't taken or the value was impossible. My first version gave them a place between 'moderate' and 'not anaemic'"),
        ("Height: refused, absent, or outside 100 to 220 cm", women.height.isna().sum(), "left out of this outcome only", "9994 to 9996 are codes"),
        ("Check-ups in the last pregnancy: 'don't know'", (raw.m14_1 >= 98).sum(), "left out of this outcome only", "98 visits is a code"),
        ("Size of the last child: 'don't know'", (raw.m18_1 > 5).sum(), "left out of this outcome only", "8 is a code"),
        ("Infection, sore or discharge: 'don't know' to all that isn't a yes", ((women.sti == 0) & (raw[["v763a", "v763b", "v763c"]] == 8).any(axis=1).to_numpy()).sum(), "counted as no", "As the survey does in its own report"),
        ("Hurt, but she doesn't remember when it began", (hurt & women.began.isna()).sum(), "left out of the dated analysis", "Without a date nobody can say what came first"),
        ("Husband's age", None, "not used", "Only asked of women who still live in the marriage, so a gap would give away a separation, which can be a consequence of the violence"),
    ]  # fmt: skip
    return pd.DataFrame(rows, columns=["what", "women", "decision", "reason"])


def landmark(women: pd.DataFrame, outcome: str) -> pd.Series:
    when = LANDMARKS[outcome]
    if when == "the last conception":
        return women.last_birth - 9
    return women.interviewed - (60 if "five" in when else 12)


def dated(women: pd.DataFrame, outcome: str) -> pd.DataFrame:
    """Everybody is looked at on one day, before the outcome could happen. Who had been hurt until then counts as exposed, and who wasn't,
    or not yet, doesn't. The survey gives the beginning in whole years after the wedding, so when the day lies inside that year, nobody knows, and she is left out."""
    day = landmark(women, outcome)
    known = women[outcome].notna() & day.notna() & (women.married < day) & ((women.violence == 0) | women.began.notna())
    before = (women.violence == 1) & (women.began + 11 < day)
    after = (women.violence == 0) | (women.began >= day)
    out = women[known & (before | after)].copy()
    out["exposed"] = before[out.index].astype(float)
    return out


def ever(women: pd.DataFrame, outcome: str) -> pd.DataFrame:
    """The looser version: any violence so far, whatever came first."""
    out = women[women[outcome].notna()].copy()
    out["exposed"] = out.violence.astype(float)
    return out


def share(values: pd.Series, weight: pd.Series) -> float:
    return float(np.average(values, weights=weight))


def build() -> None:
    s.ARTIFACTS.mkdir(parents=True, exist_ok=True)
    s.REPORTS.mkdir(parents=True, exist_ok=True)
    raw = read()
    women = clean(raw)
    women.to_parquet(s.ARTIFACTS / "women.parquet")
    log(raw, women).to_csv(s.REPORTS / "cleaning_log.csv", index=False)


def women() -> pd.DataFrame:
    return pd.read_parquet(s.ARTIFACTS / "women.parquet")
