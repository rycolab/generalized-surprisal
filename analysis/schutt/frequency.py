"""Does removing frequency change the gain from adding surprisal for reading times and ERPs?"""

import numpy as np
import pandas as pd

from data import MODELS
from fit import GROUPS, OUT, holm, inference


def read_scores(folder, group):
    with np.load(folder / (group + ".npz")) as z:
        meta = {k: z[k].tolist() for k in z.files if k not in ("original", "draws")}
        score, draws = z["original"], z["draws"]
    # Subtract within each fit before comparing the two specifications.
    b = meta["models"].index("B")
    s = [meta["models"].index(m + ":S") for m in MODELS]
    return (
        meta,
        score[:, s] - score[:, b : b + 1],
        draws[..., s, :] - draws[..., b : b + 1, :],
    )


def compare():
    rows = []
    for group in ("eye", "spr", "erp"):
        meta, full, full_boot = read_scores(OUT, group)
        reduced_meta, reduced, reduced_boot = read_scores(OUT / "no_frequency", group)
        assert meta == reduced_meta
        assert full.shape == reduced.shape and full_boot.shape == reduced_boot.shape
        r, s = meta["readers"], meta["sentences"]
        for j, y in enumerate(GROUPS[group]):
            for i, lm in enumerate(MODELS):
                delta = (reduced[:, i, j] - full[:, i, j]).mean()
                paired = reduced_boot[..., i, j] - full_boot[..., i, j]
                rows.append(
                    {
                        "task": "erp" if group == "erp" else "reading",
                        "outcome": y,
                        "lm": lm,
                        "with_frequency": full[:, i, j].mean(),
                        "without_frequency": reduced[:, i, j].mean(),
                        **inference(delta, paired, r, s, min(r, s) - 1),
                    }
                )
    d = pd.DataFrame(rows)
    assert np.isfinite(d.select_dtypes("number")).all().all()
    d["holm_task"] = d.groupby("task").p.transform(holm)
    d["holm_all"] = holm(d.p)
    d.to_csv(OUT / "no_frequency/surprisal_gains.csv", index=False)


if __name__ == "__main__":
    compare()
