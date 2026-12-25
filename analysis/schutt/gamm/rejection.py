"""Observed-cycle ERP sensitivity to the source study's second rejection flag."""

from zipfile import ZipFile

import numpy as np
import pandas as pd
from data import DATA, ERP, MODELS
from fit import contrasts
from predictors import corrected_stimuli
from scipy.io import loadmat

from mixed import ROOT, cycle, prepare, sample


def run():
    original = prepare("erp")
    x, z, mask, types, sent, f, a, names, readers, resp, keep, y, count = original
    with ZipFile(DATA / "frank/erp.zip") as archive:
        m = loadmat(archive.open("stimuli_erp.mat"), squeeze_me=True)
    lookup = {
        " ".join(words): flags for words, flags in zip(m["sentences"], m["reject"])
    }
    items = corrected_stimuli()[keep]
    reject = np.stack(
        [lookup[v.sentence][v.context_length] for v in items.itertuples()]
    ).T.astype(bool)
    assert np.array_equal(types, np.arange(len(mask)))
    ok = mask * (~reject)
    n = int(ok.sum())
    alt = resp * ok[:, :, None]
    revised = (
        x,
        z,
        ok,
        types,
        sent,
        f,
        a,
        names,
        readers,
        alt,
        keep,
        alt.transpose(1, 0, 2),
        n,
    )
    print(
        "ERP including and excluding additional flagged responses", count, n, flush=True
    )
    rng = sample("erp", 0, 0)
    score = np.stack(
        [cycle("erp", next(rng), prepared=revised) for i in range(32)]
    ).mean(0)
    with np.load(ROOT / "work/erp_obs.npz") as saved:
        base = saved["original"].mean(0)
        assert names == list(saved["models"])
    rows = []
    for j, outcome in enumerate(ERP):
        for lm in MODELS:
            for left, right in contrasts(outcome):
                l, r = [
                    names.index("full:" + ("B" if k == "B" else lm + ":" + k))
                    for k in [left, right]
                ]
                rows.append(
                    dict(
                        outcome=outcome,
                        lm=lm,
                        model=left,
                        reference=right,
                        n=count,
                        n_filtered=n,
                        delta=base[l, j] - base[r, j],
                        delta_filtered=score[l, j] - score[r, j],
                    )
                )
    table = pd.DataFrame(rows)
    print("largest absolute change", (table.delta - table.delta_filtered).abs().max())
    table.to_csv(ROOT / "results/erp_rejection.csv", index=False)


if __name__ == "__main__":
    run()
