"""Replace v2 sequence entropy before constructing *both* reading-time lags."""

from pathlib import Path

import numpy as np
import pandas as pd
from data import KEY, MODELS, column, stimuli

ROOT = Path(__file__).resolve().parent


def corrected_stimuli():
    d = stimuli()
    h = pd.read_csv(ROOT / "sequence_entropy.csv")
    assert d[KEY].equals(h[KEY]) and not h.duplicated(KEY).any()
    for lm in MODELS:
        for length in (5, 10, 15):
            for n in (4, 8, 16, 32, 64, 128, 256, 512):
                key = column("L", lm, n, length)
                if key not in h:
                    if length == 5:
                        raise ValueError(key)
                    d[key] = np.nan
                    continue
                assert np.isfinite(h[key]).all()
                d[key] = h[key]
        k = column("L", lm)
        lookup = h.set_index(KEY)[k]
        for lag in (1, 2):
            idx = pd.MultiIndex.from_arrays([d.sent_id, d.context_length - lag])
            d[k + "_prev" * lag] = lookup.reindex(idx).to_numpy()
    return d
