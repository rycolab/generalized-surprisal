"""Direct tests of the original comparison across ERP components."""

from itertools import combinations

import numpy as np
import pandas as pd
from data import ERP, MODELS
from fit import holm


def compare_components(work, reps, inference):
    with np.load(work / "erp_obs.npz") as z:
        original, names = z["original"], list(z["models"])
        r, s = int(z["readers"]), int(z["sentences"])
    draws = np.concatenate(
        [
            np.load(work / f"erp_{i}_{min(i + 10, reps)}.npy")
            for i in range(0, reps, 10)
        ],
        axis=1,
    )
    rows = []
    for lm in MODELS:
        for left, right in combinations("SPI", 2):
            a, b = [names.index("full:" + lm + ":" + k) for k in (left, right)]
            diff = original[:, a] - original[:, b]
            boot = draws[:, :, :, a] - draws[:, :, :, b]
            for i, j in combinations(range(len(ERP)), 2):
                stats = inference(
                    diff[:, i] - diff[:, j],
                    boot[:, :, :, i] - boot[:, :, :, j],
                    r,
                    s,
                    min(r, s) - 1,
                )
                rows.append(
                    dict(
                        lm=lm,
                        model=left,
                        reference=right,
                        first=ERP[i],
                        second=ERP[j],
                        first_delta=diff[:, i].mean(),
                        second_delta=diff[:, j].mean(),
                        draws=reps,
                        readers=r,
                        sentences=s,
                        **stats,
                    )
                )
    d = pd.DataFrame(rows)
    assert len(d) == 90
    d["holm"] = holm(d.p.fillna(1))
    return d
