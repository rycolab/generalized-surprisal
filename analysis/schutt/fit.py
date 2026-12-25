"""Paired, crossed bootstrap for held-out OLS. Run from the repository root."""

import argparse
import os
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from data import (
    CLOZE,
    ERP,
    EYE,
    METRICS,
    MODELS,
    ROOT,
    SPR,
    cloze_stats,
    column,
    erp,
    norms,
    reading,
    stimuli,
)
from scipy.stats import t

GROUPS = dict(
    erp=ERP,
    eye=EYE,
    spr=[SPR],
    rating=["rating_mean"],
    cloze=CLOZE,
    skips=EYE,
    panels=CLOZE,
)
OUT = ROOT / "results"
SEED = 46103
K = 4
ORIG = 32


def design(d, rt, frequency=True):
    """Use the same design rows and same folds for both LMs and all models."""
    lags = ["", "_prev", "_prev_prev"] if rt else [""]
    cols = ["context_length"] + [
        k + lag for lag in lags for k in ("length", "Subtlex_log10")
    ]
    # Define the analysis sample with the full set of columns in both runs.
    # The sensitivity fit drops frequency (including both lags) from every model.
    baseline = [0] + [
        i
        for i, k in enumerate(cols, 1)
        if frequency or not k.startswith("Subtlex_log10")
    ]
    models = {"B": baseline}
    for lm in MODELS:
        idx = {}
        for key in METRICS:
            idx[key] = list(range(1 + len(cols), 1 + len(cols) + len(lags)))
            cols.extend(column(key, lm) + lag for lag in lags)
        for term in list(METRICS) + ["S" + k for k in "HQDLV"]:
            models[lm + ":" + term] = baseline + sum([idx[k] for k in term], [])
    keep = d[cols].notna().all(axis=1).to_numpy()
    x = d.loc[keep, cols].to_numpy()
    # Fixed invertible column rescaling improves conditioning. OLS fitted
    # values with an intercept are invariant to this choice of coordinates.
    x = np.column_stack([np.ones(len(x)), (x - x.mean(0)) / x.std(0)])
    assert np.isfinite(x).all()
    return x, models, keep


def contrasts(outcome):
    if outcome in ("rating_mean", CLOZE[0]):
        return [(k, "B") for k in "SPI"] + list(combinations("SPI", 2))
    if outcome == CLOZE[1]:
        return [(k, "B") for k in "HQDLV"] + [(k, "H") for k in "QDLV"]
    return (
        [(k, "B") for k in METRICS]
        + list(combinations("SPI", 2))
        + [("S" + k, "SH") for k in "QDLV"]
        + [("S" + k, "S") for k in "HQDLV"]
    )


def partition(weights, strata, rng):
    # Duplicate copies of a sampled ID stay together. No train/test overlap.
    groups = np.zeros((K, len(weights)))
    for idx in strata:
        ids = rng.permutation(idx[weights[idx] > 0])
        groups[np.arange(len(ids)) % K, ids] = weights[ids]
    assert np.all(groups.sum(1) > 0)
    assert ((groups > 0).sum(0) <= 1).all() and np.array_equal(groups.sum(0), weights)
    return groups


def panel_weights(rw, readers, rng):
    panels = np.zeros((2, len(rw)), int)
    for idx in readers:
        ids = rng.permutation(idx[rw[idx] > 0])
        cut = np.argmin(abs(np.cumsum(rw[ids]) - len(idx) / 2)) + 1
        panels[0, ids[:cut]] = rw[ids[:cut]]
        panels[1, ids[cut:]] = rw[ids[cut:]]
        assert (panels[:, idx].sum(1) > 0).all()
    assert not (panels[0] * panels[1]).any() and np.array_equal(panels.sum(0), rw)
    return panels


def cv(x, models, split, y_stats):
    """Batched OLS from sufficient statistics. y_stats[p,i] is the
    count, sums and sums of squares for reader group p and word i.
    split[s,i] is the multiplicity of that word's sentence in fold s."""
    ny = (y_stats.shape[-1] - 1) // 2
    # One Gram matrix per test cell for [X, y]. No response cross-products needed.
    n = x.shape[1]
    cell = np.zeros((len(y_stats), len(split), n + ny, n + ny))
    for s in range(len(split)):
        idx = split[s].nonzero()[0]
        xs = x[idx]
        z = y_stats[:, idx] * split[s, idx][None, :, None]
        cell[:, s, :n, :n] = (xs.T * z[:, None, :, 0]) @ xs
        cell[:, s, :n, n:] = xs.T @ z[:, :, 1 : 1 + ny]
        cell[:, s, n:, :n] = cell[:, s, :n, n:].transpose(0, 2, 1)
        diag = np.arange(n, n + ny)
        cell[:, s, diag, diag] = z[:, :, 1 + ny :].sum(1)
    total = cell.sum((0, 1))
    if len(y_stats) == 1:  # full-list cloze summaries
        tr = total - cell
    else:
        tr = total - cell.sum(0, keepdims=True) - cell.sum(1, keepdims=True) + cell
    test = cell.reshape(-1, n + ny, n + ny)
    train = tr.reshape(test.shape)
    yy = np.diag(total)[n:]
    tss = yy - total[0, n:] ** 2 / total[0, 0]
    assert (tss > 0).all()
    scores = []
    for indices in models.values():
        j = np.asarray(indices)
        ix = np.ix_(j, j)
        beta = np.linalg.solve(train[:, ix[0], ix[1]], train[:, j, n:])
        rss = yy + (beta * (test[:, ix[0], ix[1]] @ beta - 2 * test[:, j, n:])).sum(
            (0, 1)
        )
        scores.append(1 - rss / tss)
    return np.asarray(scores)


def inputs(group, frequency=True):
    """Each dense summary has shape (readers, words, 1 + 2 * outcomes)."""
    d = stimuli()
    rt = group in ("eye", "spr", "skips")
    x, models, keep = design(d, rt, frequency)
    sent = pd.factorize(d.sent_id[keep], sort=True)[0]
    strata = None
    if group in ("cloze", "panels"):
        y, strata = norms(d, True)
        stats = None
        count = int(keep.sum()) * (2 if group == "panels" else 1)
    else:
        if group == "rating":
            y, strata = norms(d, False)
        elif group == "erp":
            y = erp(d)
        else:
            y = reading(d, group != "spr")
        y = y[keep]
        if group == "eye":
            y[y == 0] = np.nan
        valid = np.isfinite(y[:, :, 0])
        assert (np.isfinite(y) == valid[..., None]).all()
        assert valid.any(0).all()
        count = int(valid.sum())
        if strata is None:
            strata = np.zeros(y.shape[1], int)
        y = np.nan_to_num(y)
        stats = (
            np.concatenate([valid[..., None], y, y * y], axis=2)
            .transpose(1, 0, 2)
            .copy()
        )
    readers = [np.where(strata == j)[0] for j in np.unique(strata)]
    return x, models, keep, sent, y, stats, count, readers


# Accelerate can set floating point flags on finite matrix products.
# Verify the actual scores of every cycle before writing any results.
@np.errstate(invalid="ignore", over="ignore", divide="ignore")
def run(job):
    group, B, folder, frequency = job
    x, models, keep, sent, y, stats, count, readers = inputs(group, frequency)
    R, S = sum(map(len, readers)), sent.max() + 1
    sentences = [np.arange(S)]
    print(group, len(x), count, R, S, flush=True)

    def sample(kind, i, cycles):
        # 0 = original, 1 = participants, 2 = sentences, 3 = joint.
        rng = np.random.default_rng([SEED, list(GROUPS).index(group), kind, i])
        rw, sw = np.ones(R, int), np.ones(S, int)
        if kind in (1, 3):
            for idx in readers:
                rw[idx] = rng.multinomial(len(idx), np.full(len(idx), 1 / len(idx)))
        if kind in (2, 3):
            sw = rng.multinomial(S, np.full(S, 1 / S))
        if group == "cloze":
            agg = cloze_stats(y, rw)[keep]
            summary = np.column_stack([np.ones(len(x)), agg, agg**2])[None, :, :]
        result = []
        for _ in range(cycles):
            if group == "panels":
                # Keep duplicate IDs together, balancing totals within each list.
                panels = panel_weights(rw, readers, rng)
                agg = np.stack([cloze_stats(y, w)[keep] for w in panels])
                summary = np.concatenate(
                    [np.ones((*agg.shape[:2], 1)), agg, agg**2], axis=2
                )
            elif group != "cloze":
                p = partition(rw, readers, rng)
                summary = (p @ stats.reshape(R, -1)).reshape(K, len(x), -1)
            s = partition(sw, sentences, rng)[:, sent]
            result.append(cv(x, models, s, summary))
        return np.stack(result)

    orig = sample(0, 0, ORIG)
    samples = np.stack([[sample(kind, i, 2) for i in range(B)] for kind in (1, 2, 3)])
    assert np.isfinite(samples).all() and np.isfinite(orig).all()
    tmp = folder / (group + ".tmp.npz")
    np.savez_compressed(
        tmp,
        original=orig,
        draws=samples,
        models=list(models),
        readers=R,
        sentences=S,
        words=len(x),
        observations=count,
        strata=[len(i) for i in readers],
    )
    tmp.replace(folder / (group + ".npz"))
    print("finished", group, flush=True)


def inference(delta, draws, r, s, df):
    # Schütt et al., Eqs. 8 and 15. Estimate covariance on *paired differences*.
    vp, vs, vps = [np.cov(d.T, ddof=1)[0, 1] for d in draws]
    a, b = r / (r - 1), s / (s - 1)
    raw = a * vp + b * vs + a * b * (vp + vs - vps)
    lower = max(a * vp, b * vs)
    v = min(vps, max(lower, raw))
    rule = (
        "conflict"
        if lower > vps
        else "lower"
        if raw < lower
        else "upper"
        if raw > vps
        else "interior"
    )
    if v <= 0:
        rule, v = "unavailable", np.nan
    se = np.sqrt(v)
    h = t.ppf(0.975, df) * se
    p = 2 * t.sf(abs(delta) / se, df)
    return dict(
        delta=delta,
        lo=delta - h,
        hi=delta + h,
        p=p,
        df=df,
        vp=vp,
        vs=vs,
        vps=vps,
        raw=raw,
        floor=lower,
        variance=v,
        rule=rule,
    )


def holm(p):
    a = np.asarray(p)
    order = a.argsort()
    return np.minimum(1, np.maximum.accumulate(a[order] * np.arange(len(a), 0, -1)))[
        order.argsort()
    ]


def substitutions(folder, primary, direct):
    """Compare B + X to B + S. Keep the primary analysis intact."""

    # Count X vs S and S vs X once when expanding the Holm families.
    def keys(d):
        return [
            (y, lm, *sorted((left, right)))
            for y, lm, left, right in zip(d.outcome, d.lm, d.model, d.reference)
        ]

    all_tests = pd.concat([primary, direct], ignore_index=True)
    all_tests["key"] = keys(all_tests)
    union = all_tests.drop_duplicates("key").copy()
    assert len(direct) == 182 and len(union) == 576
    union["adjusted"] = union.groupby("outcome").p.transform(holm)
    union["global"] = holm(union.p)
    by_key = union.set_index("key")
    direct = direct.copy()
    direct["holm_expanded"] = [by_key.at[k, "adjusted"] for k in keys(direct)]
    direct["holm_expanded_all"] = [by_key.at[k, "global"] for k in keys(direct)]
    direct["in_primary"] = pd.Series(keys(direct)).isin(keys(primary)).to_numpy()
    assert direct.in_primary.sum() == 48
    direct.to_csv(folder / "vs_surprisal.csv", index=False)


def report(folder, groups=GROUPS):
    rows, direct = [], []
    for group in groups:
        labels = GROUPS[group]
        z = np.load(folder / (group + ".npz"))
        r, s = int(z["readers"]), int(z["sentences"])
        # Conservative df for the stratified norming tasks.
        df = min(s, min(z["strata"])) - 1
        orig, draws, names = z["original"], z["draws"], list(z["models"])
        words, observations = int(z["words"]), int(z["observations"])
        z.close()
        for col, label in enumerate(labels):
            for lm in MODELS:
                # All single-measure regressions were fit on identical observations.
                pairs = [(rows, x, y) for x, y in contrasts(label)]
                if group not in ("panels", "skips"):
                    pairs.extend((direct, x, "S") for x in METRICS if x != "S")
                for dest, left, right in pairs:
                    a, b = [
                        names.index("B" if k == "B" else lm + ":" + k)
                        for k in (left, right)
                    ]
                    dif = draws[..., a, col] - draws[..., b, col]
                    diff = orig[:, a, col] - orig[:, b, col]
                    dest.append(
                        dict(
                            group=group,
                            outcome=label,
                            lm=lm,
                            model=left,
                            reference=right,
                            readers=r,
                            sentences=s,
                            words=words,
                            observations=observations,
                            draws=dif.shape[1],
                            r2=orig[:, a, col].mean(),
                            ref_r2=orig[:, b, col].mean(),
                            **inference(diff.mean(), dif, r, s, df),
                        )
                    )
    table = pd.DataFrame(rows)
    table["holm"] = table.groupby(["group", "outcome"]).p.transform(holm)
    families = table.group.map(
        {"skips": "including_skips", "panels": "cloze_panels"}
    ).fillna("contrasts")
    for name, sub in table.groupby(families):
        if name == "contrasts":
            substitutions(folder, sub, pd.DataFrame(direct))
        sub = sub.copy()
        sub["holm_all"] = holm(sub.p)
        # Sensitivity when the joint cap and single-factor floor cross.
        sub["p_floor"] = 2 * t.sf(
            abs(sub.delta) / np.sqrt(np.maximum(sub.variance, sub.floor)), sub.df
        )
        sub["holm_floor"] = sub.groupby("outcome").p_floor.transform(holm)
        sub.to_csv(folder / (name + ".csv"), index=False)
        print(
            sub.rule.value_counts(),
            "Holm < .05:",
            sum(sub.holm < 0.05),
            "global:",
            sum(sub.holm_all < 0.05),
        )


if __name__ == "__main__":
    # Limit BLAS threads in spawned workers.
    for var in (
        "VECLIB_MAXIMUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "OMP_NUM_THREADS",
    ):
        os.environ[var] = "1"
    parser = argparse.ArgumentParser()
    parser.add_argument("--draws", type=int, default=5000)
    parser.add_argument("--jobs", type=int, default=6)
    parser.add_argument("--folder", type=Path, default=OUT)
    parser.add_argument(
        "--no-frequency",
        action="store_true",
        help="Remove all frequency terms on matched primary trials.",
    )
    args = parser.parse_args()
    if args.draws < 2 or args.jobs < 1:
        parser.error("use at least two draws and one worker")
    if args.draws != 5000 and args.folder.resolve() == OUT:
        parser.error("use --folder for experiments with a different draw count")
    groups = list(GROUPS)
    if args.no_frequency:
        groups = [g for g in groups if g not in ("panels", "skips")]
        args.folder = args.folder / "no_frequency"
    args.folder.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        list(
            pool.map(
                run,
                [(g, args.draws, args.folder, not args.no_frequency) for g in groups],
            )
        )
    report(args.folder, groups)
