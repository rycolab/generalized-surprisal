"""Recalculate the same tests on disjoint blocks to diagnose Monte Carlo error."""

from pathlib import Path

import numpy as np
import pandas as pd
from fit import GROUPS, holm

from report import PRIMARY, inference

ROOT = Path(__file__).resolve().parent
WORK = ROOT / "work"
OUT = ROOT / "results"
KEY = ["outcome", "lm", "model", "reference"]


def batches():
    primary = pd.read_csv(OUT / "contrasts.csv").assign(frequency=True)
    freq = pd.read_csv(OUT / "frequency_families.csv")
    changes = pd.read_csv(OUT / "surprisal_gains.csv").assign(
        model="S", reference="B", frequency=False
    )
    targets = pd.concat(
        [
            d.assign(analysis=name)
            for d, name in [
                (primary, "primary"),
                (freq, "frequency"),
                (changes, "change"),
            ]
        ],
        ignore_index=True,
    )
    for g in PRIMARY:
        with np.load(WORK / (g + "_obs.npz")) as z:
            orig, names = z["original"], list(z["models"])
            r, s = int(z["readers"]), int(z["sentences"])
        scores = np.concatenate(
            [np.load(WORK / f"{g}_{i}_{i + 10}.npy") for i in range(0, 1000, 10)],
            axis=1,
        )
        for row in targets[targets.outcome.isin(GROUPS[g])].itertuples():
            j = GROUPS[g].index(row.outcome)

            def pair(full, row=row, j=j, names=names, orig=orig, scores=scores):
                family = "full:" if full else "reduced:"
                a, b = [
                    names.index(family + ("B" if k == "B" else row.lm + ":" + k))
                    for k in (row.model, row.reference)
                ]
                return orig[:, a, j] - orig[:, b, j], scores[..., a, j] - scores[
                    ..., b, j
                ]

            observed, samples = pair(row.frequency)
            if row.analysis == "change":
                other, other_samples = pair(True)
                observed -= other
                samples -= other_samples
            assert np.isclose(observed.mean(), row.delta, atol=1e-12, rtol=0)
            for n in (250, 500, 1000):
                for start in range(0, 1000, n):
                    stats = inference(
                        observed, samples[:, start : start + n], r, s, min(r, s) - 1
                    )
                    if n == 1000:
                        np.testing.assert_allclose(stats["p"], row.p, atol=1e-12)
                    yield dict(
                        analysis=row.analysis,
                        outcome=row.outcome,
                        lm=row.lm,
                        model=row.model,
                        reference=row.reference,
                        frequency=row.frequency,
                        task=row.task,
                        draws=n,
                        start=start,
                        available=stats["available"],
                        p=stats["p"],
                        variance=stats["variance"],
                    )


def check():
    data = pd.DataFrame(batches())
    keys = ["analysis", "draws", "start"]
    for k, group in data.groupby("analysis"):
        adjust_by = ["task"] if k == "change" else ["outcome"]
        col = "holm_60" if k == "frequency" else "holm"
        data.loc[group.index, "adjusted"] = group.groupby(keys + adjust_by).p.transform(
            lambda p: holm(p.fillna(1))
        )
        published = pd.read_csv(
            OUT
            / (
                {
                    "frequency": "frequency_families",
                    "change": "surprisal_gains",
                    "primary": "contrasts",
                }[k]
                + ".csv"
            )
        )
        match = (
            KEY + ["frequency"]
            if k == "frequency"
            else KEY[:2]
            if k == "change"
            else KEY
        )
        reference = data.loc[(data.analysis == k) & (data.draws == 1000)].merge(
            published[match + [col]], on=match, validate="one_to_one"
        )
        assert len(reference) == len(published)
        np.testing.assert_allclose(reference.adjusted, reference[col], atol=1e-12)
    data.to_csv(OUT / "stability.csv", index=False)
    print(
        data.assign(significant=data.adjusted < 0.05)
        .groupby(keys)
        .agg(
            count=("p", "size"),
            available=("available", "sum"),
            significant=("significant", "sum"),
        )
    )


if __name__ == "__main__":
    check()
