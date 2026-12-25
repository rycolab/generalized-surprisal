"""Collect the pinned study predictions in a local temporary CSV."""

import numpy as np
import pandas as pd
from data import DATA, KEY
from replica.studies.giulianelli2024generalized import estimators

d = pd.read_csv(DATA / "psyling/aligned_with_estimates_v2.csv", usecols=KEY)
fixed = estimators.with_lags(d)
for lag, v in fixed.items():
    assert len(v) == 1487 and np.isfinite(v).all()
    d["L" + lag] = v
d.to_csv("replica-store.csv", index=False)
