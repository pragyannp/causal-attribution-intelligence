"""Women who don't exist, in the codes of the survey. No real answer is in this repository."""

import numpy as np
import pandas as pd
import pytest

from causal_ledger import survey


def invented_answers(n=900, seed=0) -> pd.DataFrame:
    g = np.random.default_rng(seed)
    pick = lambda *k, p=None: g.choice(k, n, p=p).astype(float)
    age = g.integers(18, 50, n).astype(float)
    married = np.minimum(g.integers(14, 28, n), age - 2)
    now = g.integers(1434, 1457, n).astype(float)
    wed = now - 12 * (age - married)
    hurt = g.uniform(size=n) < 0.3
    raw = pd.DataFrame({k: np.zeros(n) for k in survey.COLUMNS})
    raw = raw.assign(
        v008=now, v012=age, v021=g.integers(1, 200, n).astype(float), v024=pick(1, 2, 3), v025=pick(1, 2), v028=g.integers(1, 40, n).astype(float), v044=1.0, v501=pick(1, 1, 1, 3), v503=1.0,
        v509=wed, v511=married, v133=g.integers(0, 16, n).astype(float), v191=g.standard_normal(n) * 1e5, v130=pick(1, 2, 3, 4, 96), s116=pick(1, 2, 3, 4), d121=pick(0, 1, 8),
        v715=pick(0, 5, 10, 98), v705=pick(1, 6, 7), v457=pick(1, 2, 3, 4), v626a=pick(1, 2, 3, 7), v438=pick(1500, 1550, 9994), d005=g.uniform(0.2, 3, n) * 1e6, v231=np.nan, s234=np.nan,
        d106=hurt.astype(float), d109=np.where(hurt, g.choice([0, 1, 3, 95, 98], n), np.nan), d113=pick(0, 1), b3_01=np.maximum(wed + 10, now - g.integers(3, 50, n)), m10_1=pick(1, 2, 3), m14_1=pick(0, 3, 6, 98),
        m15_1=pick(11, 21), m18_1=pick(1, 3, 5, 8), d119y=np.where(hurt, 1.0, np.nan), d129=np.where(hurt, 1.0, 0.0),
    )  # fmt: skip
    few = {"v157": 4, "v158": 4, "v159": 4, "v171a": 2, "v743a": 5, "v743b": 5, "v743d": 5, "v743f": 5, "v213": 2, "v463a": 2, "v763b": 2, "d102": 7} | {f"v744{k}": 2 for k in "abcde"} | {f"v467{k}": 3 for k in "bcdefg"}
    for k, values in few.items():
        raw[k] = g.integers(0, values, n).astype(float)
    raw["v201"], raw["v456"], raw["v445"] = g.integers(0, 6, n).astype(float), g.integers(70, 150, n).astype(float), g.integers(1500, 3500, n).astype(float)
    raw["d114"] = np.where(raw.d113 == 1, g.choice([0.0, 1.0, 2.0], n), np.nan)
    return raw


@pytest.fixture(scope="session")
def raw():
    return invented_answers()


@pytest.fixture(scope="session")
def women(raw):
    return survey.clean(raw)
