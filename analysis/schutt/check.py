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
    design,
    holm,
    inputs,
    panel_weights,
    partition,
)
from scipy.stats import t


def direct(group, draw, frequency=True):
    """Rebuild a saved cycle using explicit trial rows and direct least squares."""
    x, models, keep, sent, y, stats, count, strata = inputs(group, frequency)
    folder = OUT if frequency else OUT / "no_frequency"
    save = np.load(folder / (group + ".npz"))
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
    chosen = [
        "B",
        "gpt2_small:S",
        "gpt2_small:D",
        "neo_125m:S",
        "gpt2_small:SH",
        "neo_125m:SV",
    ]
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
    print(
        group,
        "full" if frequency else "no frequency",
        "joint resample" if draw else "original",
        "verified",
    )


def check_substitutions(folder):
    """Check direction, matched fits, and the expanded family without double-counting."""
    primary = pd.read_csv(folder / "contrasts.csv")
    direct = pd.read_csv(folder / "vs_surprisal.csv")
    assert len(direct) == 182 and direct.reference.eq("S").all()
    assert set(direct.model) == set(METRICS) - {"S"}
    assert direct.groupby(["outcome", "lm"]).size().eq(7).all()
    assert direct.draws.eq(5000).all()
    index = ["outcome", "lm", "model"]
    assert not direct.duplicated(index).any()
    # A previously reported S - X contrast must be exactly reversed, including CI.
    old = primary[(primary.model == "S") & primary.reference.isin(["I", "P"])]
    old = old.drop(columns="model").rename(columns={"reference": "model"})
    paired = direct[direct.in_primary].merge(old, on=index, validate="one_to_one")
    assert len(old) == len(paired) == direct.in_primary.sum() == 48
    np.testing.assert_allclose(paired.delta_x, -paired.delta_y, atol=1e-14)
    np.testing.assert_allclose(paired.lo_x, -paired.hi_y, atol=1e-14)
    np.testing.assert_allclose(paired.hi_x, -paired.lo_y, atol=1e-14)
    # Infer the sign independently from the original gains over the same baseline.
    base = primary[primary.reference == "B"].set_index(index)
    for row in direct.itertuples():
        k = row.outcome, row.lm, row.model
        ref = row.outcome, row.lm, "S"
        if k in base.index and ref in base.index:
            np.testing.assert_allclose(
                row.delta, base.at[k, "delta"] - base.at[ref, "delta"], atol=1e-14
            )
    # Keep direct rows in their own orientation. Remove the reversed primary rows.
    extra = primary.drop(index=old.index)
    union = pd.concat([direct, extra], ignore_index=True)
    assert len(union) == 576
    for _, g in union.groupby("outcome"):
        prev = 0
        for i, row in enumerate(g.sort_values("p").itertuples()):
            prev = min(1, max(prev, (len(g) - i) * row.p))
            if row.Index < len(direct):
                assert abs(prev - row.holm_expanded) < 1e-11
    np.testing.assert_allclose(
        holm(union.p)[: len(direct)], direct.holm_expanded_all, atol=1e-11
    )


def tables():
    check_substitutions(OUT)
    check_substitutions(OUT / "no_frequency")
    change = pd.read_csv(OUT / "no_frequency/surprisal_gains.csv").set_index(
        ["outcome", "lm"]
    )
    assert change.index.is_unique and change.task.value_counts().to_dict() == {
        "reading": 8,
        "erp": 12,
    }
    np.testing.assert_allclose(
        change.without_frequency - change.with_frequency, change.delta, atol=1e-14
    )
    np.testing.assert_allclose(
        t.sf(abs(change.delta) / np.sqrt(change.variance), change.df) * 2,
        change.p,
        atol=1e-12,
    )
    np.testing.assert_allclose(holm(change.p), change.holm_all, atol=1e-12)
    halfwidth = t.ppf(0.975, change.df) * np.sqrt(change.variance)
    np.testing.assert_allclose(change.lo, change.delta - halfwidth, atol=1e-13)
    np.testing.assert_allclose(change.hi, change.delta + halfwidth, atol=1e-13)
    for _, g in change.groupby("task"):
        np.testing.assert_allclose(holm(g.p), g.holm_task, atol=1e-12)
    for folder, name in [
        (OUT, "with_frequency"),
        (OUT / "no_frequency", "without_frequency"),
    ]:
        x = pd.read_csv(folder / "contrasts.csv")
        gains = x[(x.reference == "B") & (x.model == "S")].set_index(["outcome", "lm"])
        np.testing.assert_allclose(
            change[name], gains.loc[change.index, "delta"], atol=1e-14
        )
    for table, n in [
        ("no_frequency/contrasts", 442),
        ("no_frequency/vs_surprisal", 182),
        ("contrasts", 442),
        ("vs_surprisal", 182),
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
        if table.endswith("vs_surprisal"):
            continue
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
    for rt in (False, True):
        x, models, keep = design(d, rt)
        x0, models0, keep0 = design(d, rt, frequency=False)
        np.testing.assert_array_equal(keep, keep0)
        np.testing.assert_array_equal(x, x0)
        omit = {3, 5, 7} if rt else {3}
        for model, cols in models.items():
            assert models0[model] == [c for c in cols if c not in omit]
    for name in GROUPS:
        for boot in (False, True):
            direct(name, boot)
            if name not in ("panels", "skips"):
                direct(name, boot, frequency=False)
    tables()
