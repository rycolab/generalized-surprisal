"""Independent checks of data, fitting, contrasts, and adjusted inference."""

import argparse

import numpy as np
import pandas as pd
from data import DATA, METRICS, MODELS, column, stimuli
from fit import (
    GROUPS,
    OUT,
    SEED,
    cloze_stats,
    holm,
    inputs,
    panel_weights,
    partition,
)
from scipy.stats import t


def direct(group, draw):
    """Rebuild a saved cycle using explicit trial rows and direct least squares."""
    x, models, keep, sent, y, stats, count, strata = inputs(group)
    save = np.load(OUT / (group + ".npz"))
    r = int(save["readers"])
    s = int(save["sentences"])
    rng = np.random.default_rng([SEED, list(GROUPS).index(group), 3 if draw else 0, 0])
    rw, sw = np.ones(r, int), np.ones(s, int)
    if draw:
        for ids in strata:
            rw[ids] = rng.multinomial(len(ids), np.full(len(ids), 1 / len(ids)))
        sw = rng.multinomial(s, np.full(s, 1 / s))
    if group == "panels":
        halves = panel_weights(rw, strata, rng)
        words = np.tile(np.arange(len(x)), 2)
        yy = np.vstack([cloze_stats(y, w)[keep] for w in halves])
        readers = np.repeat([0, 1], len(x))
        p = np.eye(2)[:, readers]
    elif group == "cloze":
        yy = cloze_stats(y, rw)[keep]
        words = np.arange(len(x))
        p = np.ones((1, len(x)))
    else:
        readers, words = np.nonzero(stats[..., 0])
        yy = y[words, readers]
        p = partition(rw, strata, rng)[:, readers]
    q = partition(sw, [np.arange(s)], rng)[:, sent[words]]
    weight = p.sum(0) * q.sum(0)
    if not draw:
        assert weight.sum() == count
    tss = (weight[:, None] * (yy - np.average(yy, axis=0, weights=weight)) ** 2).sum(0)
    scored = np.zeros(len(weight))
    chosen = ["B", "gpt2_small:S", "gpt2_small:SH", "neo_125m:SV"]
    rss = np.zeros((len(chosen), yy.shape[1]))
    for people in p:
        for items in q:
            tr = (items == 0) & (weight > 0)
            if len(p) > 1:
                tr &= people == 0
            te = (people * items) > 0
            scored[te] += 1
            assert not np.intersect1d(sent[words[tr]], sent[words[te]]).size
            if len(p) > 1:
                assert not np.intersect1d(readers[tr], readers[te]).size
            w = np.sqrt(weight[tr, None])
            for j, name in enumerate(chosen):
                z = x[:, models[name]]
                beta = np.linalg.lstsq(w * z[words[tr]], w * yy[tr], rcond=None)[0]
                pred = np.einsum("ij,jk->ik", z[words[te]], beta)
                rss[j] += (weight[te, None] * (yy[te] - pred) ** 2).sum(0)
    assert (scored == (weight > 0)).all()
    got = save["draws"][2, 0, 0] if draw else save["original"][0]
    np.testing.assert_allclose(
        1 - rss / tss, got[[list(models).index(n) for n in chosen]], atol=1e-10, rtol=0
    )
    print(group, "joint resample" if draw else "original", "verified")


def tables():
    for table, n in [
        ("contrasts", 442),
        ("including_skips", 120),
        ("cloze_panels", 30),
    ]:
        d = pd.read_csv(OUT / (table + ".csv"))
        assert (
            len(d) == n
            and not d.duplicated(["outcome", "lm", "model", "reference"]).any()
        )
        assert np.isfinite(d.select_dtypes("number")).all().all()
        np.testing.assert_allclose(d.r2 - d.ref_r2, d.delta, atol=1e-14)
        np.testing.assert_allclose((d.lo + d.hi) / 2, d.delta, atol=1e-14)
        np.testing.assert_allclose(
            t.sf(abs(d.delta) / np.sqrt(d.variance), d.df) * 2, d.p, atol=1e-12
        )
        gp = d.readers / (d.readers - 1)
        gs = d.sentences / (d.sentences - 1)
        raw = gp * (1 + gs) * d.vp + gs * (1 + gp) * d.vs - gp * gs * d.vps
        low = np.maximum(gp * d.vp, gs * d.vs)
        np.testing.assert_allclose(d.raw, raw, atol=1e-14)
        np.testing.assert_allclose(
            d.variance, np.minimum(d.vps, np.maximum(low, raw)), atol=1e-14
        )
        np.testing.assert_allclose(
            d.hi - d.delta, t.ppf(0.975, d.df) * np.sqrt(d.variance), atol=1e-12
        )
        np.testing.assert_array_equal(d.holm < 0.05, d.holm_floor < 0.05)
        np.testing.assert_allclose(d.holm_all, holm(d.p), atol=1e-12)
        for _, g in d.groupby("outcome"):
            p = g.sort_values("p")
            running = 0
            for i, row in enumerate(p.itertuples()):
                running = min(1, max(running, (len(p) - i) * row.p))
                assert abs(running - row.holm) < 1e-11
    np.testing.assert_allclose(
        holm([0.04, 0.002, 0.021, 0.04]), [0.08, 0.008, 0.063, 0.08]
    )
    print("All tables verified")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--tables-only", action="store_true")
    if parser.parse_args().tables_only:
        tables()
        raise SystemExit
    d = stimuli()
    old = pd.read_csv(DATA / "psyling/aligned_with_estimates_v2.csv")
    bad = d.context_length == 1
    assert (
        bad.sum() == 196
        and d.loc[bad, column("P", MODELS[0]) + "_prev_prev"].isna().all()
    )
    for lm in MODELS:
        for k in METRICS:
            c = column(k, lm)
            for lag in [1, 2]:
                key = c + "_prev" * lag
                ok = d[key].notna()
                np.testing.assert_allclose(d.loc[ok, key], old.loc[ok, key])
    for name in GROUPS:
        for boot in (False, True):
            direct(name, boot)
    tables()
