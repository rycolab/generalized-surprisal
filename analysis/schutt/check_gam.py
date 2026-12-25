"""Independently score saved Gaussian GAM cycles via QR and augmented SVD."""

import argparse

import numpy as np
import pandas as pd
from scipy.stats import t

from fit import GROUPS, SEED, holm, partition
from gam import DIRECTORY, GRID, GROUP_NAMES, prepare


def refit(z, y, w, pen):
    # Orthogonal reduction of actual trial rows preserves residual norms.
    n, p = w.sum(), z.shape[1]
    r = np.linalg.qr(np.sqrt(w[:, None]) * np.column_stack([z, y]), mode="r")
    x, target = r[:, :p], r[:, p:]
    out, scores = [], []
    for lam in GRID:
        u, s, vt = np.linalg.svd(
            np.vstack([x, np.diag(np.sqrt(n * lam * pen))]), full_matrices=False
        )
        top = u[: len(x)]
        edf = np.square(top).sum()
        beta = vt.T @ ((top.T @ target) / s[:, None])
        scores.append(np.square(target - x @ beta).sum(axis=0) / (n - edf) ** 2)
        out.append(beta)
    choice = np.argmin(scores, axis=0)
    return np.column_stack([out[k][:, j] for j, k in enumerate(choice)])


@np.errstate(invalid="ignore", divide="ignore", over="ignore")
def check_cycle(group, joint):
    x, penalty, ids, sent, stats, count, strata = prepare(group)
    rng = np.random.default_rng([SEED, list(GROUPS).index(group), 3 if joint else 0, 0])
    rr, ss = len(stats), sent.max() + 1
    rw = rng.multinomial(rr, np.full(rr, 1 / rr)) if joint else np.ones(rr, int)
    sw = rng.multinomial(ss, np.full(ss, 1 / ss)) if joint else np.ones(ss, int)
    people, words = np.nonzero(stats[:, :, 0])
    assert len(words) == count
    y = stats[people, words, 1 : 1 + len(GROUPS[group])]
    w = rw[people] * sw[sent[words]]
    r = partition(rw, strata, rng)[:, people]
    q = partition(sw, [np.arange(ss)], rng)[:, sent[words]]
    tss = (w[:, None] * np.square(y - np.average(y, axis=0, weights=w))).sum(axis=0)
    chosen = [
        (True, "B"),
        (True, "gpt2_small:S"),
        (True, "neo_125m:P"),
        (False, "B"),
        (False, "neo_125m:S"),
        (False, "gpt2_small:I"),
    ]
    rss = np.zeros((len(chosen), y.shape[1]))
    seen = np.zeros(len(w))
    for a in r:
        for b in q:
            tr = (w > 0) & (a == 0) & (b == 0)
            te = (a * b) > 0
            assert not np.intersect1d(people[tr], people[te]).size
            assert not np.intersect1d(sent[words[tr]], sent[words[te]]).size
            seen[te] += 1
            for k, key in enumerate(chosen):
                use = ids[key]
                z = x[:, use]
                beta = refit(z[words[tr]], y[tr], w[tr], penalty[use])
                rss[k] += (w[te, None] * np.square(y[te] - z[words[te]] @ beta)).sum(
                    axis=0
                )
    assert np.array_equal(seen, w > 0)
    with np.load(DIRECTORY / (group + ".npz")) as z:
        scores = z["draws"][2, 0, 0] if joint else z["original"][0]
    want = scores[[list(ids).index(k) for k in chosen]]
    np.testing.assert_allclose(1 - rss / tss, want, atol=1e-9, rtol=0)
    print(
        group,
        "joint" if joint else "original",
        "direct trial predictions verified",
        flush=True,
    )


def check_tables():
    d = pd.read_csv(DIRECTORY / "contrasts.csv")
    c = pd.read_csv(DIRECTORY / "surprisal_gains.csv")
    assert (
        len(d) == 600
        and d.draws.eq(np.where(d.group == "erp", 5000, 1000)).all()
        and len(c) == 20
    )
    assert not d.duplicated(["frequency", "lm", "outcome", "model", "reference"]).any()
    np.testing.assert_allclose(d.delta, d.r2 - d.ref_r2, atol=1e-14)
    np.testing.assert_allclose(
        c.delta, c.without_frequency - c.with_frequency, atol=1e-14
    )
    for table in [d, c]:
        assert np.isfinite(table.select_dtypes("number")).all().all()
        se = np.sqrt(table.variance)
        h = t.ppf(0.975, table.df) * se
        np.testing.assert_allclose(table.lo, table.delta - h, atol=1e-13)
        np.testing.assert_allclose(table.hi, table.delta + h, atol=1e-13)
        np.testing.assert_allclose(
            table.p, 2 * t.sf(abs(table.delta) / se, table.df), atol=1e-12
        )
        np.testing.assert_allclose(table.holm_all, holm(table.p), atol=1e-12)
    for _, g in d.groupby("outcome"):
        assert len(g) == 60
        np.testing.assert_allclose(g.holm_both, holm(g.p), atol=1e-12)
    for _, g in d.groupby(["frequency", "outcome"]):
        assert len(g) == 30
        np.testing.assert_allclose(g.holm, holm(g.p), atol=1e-12)
        for _, a in g.groupby("lm"):
            b = a[a.reference == "B"].set_index("model")
            v = a[a.reference == "S"].set_index("model")
            np.testing.assert_allclose(
                v.delta, b.loc[v.index, "delta"] - b.at["S", "delta"], atol=1e-13
            )
    for _, g in c.groupby("task"):
        np.testing.assert_allclose(g.holm_task, holm(g.p), atol=1e-12)
    print("All GAM comparisons verified")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--tables-only", action="store_true")
    if not parser.parse_args().tables_only:
        for name in GROUP_NAMES:
            for joint in (False, True):
                check_cycle(name, joint)
    check_tables()
