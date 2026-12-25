"""Gaussian additive models on the same subject and sentence splits as fit.py."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.interpolate import CubicSpline
from scipy.linalg import eigh

from data import METRICS, MODELS
from fit import GROUPS, ORIG, OUT, SEED, holm, inference, inputs, partition

GROUP_NAMES = ("eye", "spr", "erp")
GRID = np.array([1.0e-5, 1.0e-3, 0.1, 10.0, 1000.0])
DIRECTORY = OUT / "gam"
ALTERNATIVES = [m for m in METRICS if m != "S"]


@np.errstate(invalid="ignore", over="ignore", divide="ignore")
def smooth(x):
    """Natural cubic regression spline and exact integrated curvature penalty."""
    knots = np.quantile(np.unique(x), np.linspace(0, 1, 6))
    spline = CubicSpline(knots, np.eye(len(knots))[:, 1:], bc_type="natural")
    values = spline(x)
    values -= values.mean(0)
    # Integrate products of linear second derivatives by two-point Gauss quadrature.
    h = np.diff(knots)
    pts = knots[:-1, None] + h[:, None] * (0.5 + np.array([-1, 1]) / np.sqrt(12))
    curvature = spline(pts.ravel(), 2)
    penalty = (curvature.T * np.repeat(h / 2, 2)) @ curvature
    scale = values.T @ values / len(x)
    rho, vectors = eigh(penalty, scale)
    assert rho[1] > 0
    rho[0] = 0.0  # one unpenalized linear direction
    # Match penalty scales at the least penalized nonlinear direction.
    return values @ vectors, rho / rho[1]


@lru_cache(maxsize=None)
def prepare(group):
    x, models, _, sent, _, stats, count, readers = inputs(group)
    terms = [smooth(col) for col in x[:, 1:].T]
    basis = np.column_stack([x[:, 0]] + [v for v, _ in terms])
    penalty = np.concatenate([[0.0], *[r for _, r in terms]])
    freq = {3} if group == "erp" else {3, 5, 7}
    ids = {}
    for with_freq in [True, False]:
        for name, cols in models.items():
            if name != "B" and len(name.split(":")[1]) > 1:
                continue
            indices = [0]
            for j in cols[1:]:
                if with_freq or j not in freq:
                    indices.extend(range(1 + (j - 1) * 5, 1 + j * 5))
            ids[with_freq, name] = np.array(indices)
    return basis, penalty, ids, sent, stats, count, readers


def estimate(train, test, pen, n, yy):
    """Choose smoothing by training GCV for each fold and response."""
    ny = len(yy)
    score = np.empty((len(train), ny))
    best = np.full_like(score, np.inf)
    # The loss uses raw sums of squares and the penalty is scaled by training n.
    z = train[:, :n, n:]
    g = train[:, :n, :n].copy(order="C")
    k = np.arange(n)
    diag = g[:, k, k].copy()
    size = g[:, 0, 0].copy()
    ss = train[:, n:, n:].diagonal(axis1=1, axis2=2)
    for lam in GRID:
        p = size[:, None] * lam * pen
        g[:, k, k] = diag + p
        inv = np.linalg.inv(g)
        beta = inv @ z
        df = n - (inv[:, k, k] * p).sum(axis=1)
        rss = ss - (beta * (z + p[:, :, None] * beta)).sum(axis=1)
        gcv = rss * size[:, None] / (size[:, None] - df[:, None]) ** 2
        ok = gcv < best
        if ok.any():
            loss = (beta * (test[:, :n, :n] @ beta - 2 * test[:, :n, n:])).sum(axis=1)
            score[ok] = loss[ok]
            best[ok] = gcv[ok]
    assert np.isfinite(best).all()
    return yy + score.sum(axis=0)


def cv(x, penalty, ids, split, summary):
    n = x.shape[1]
    ny = (summary.shape[-1] - 1) // 2
    # Products for all cells are shared by all predictor substitutions.
    cells = np.zeros((len(summary), len(split), n + ny, n + ny))
    yi = np.arange(n, n + ny)
    for i, s in enumerate(split):
        ix = np.flatnonzero(s)
        xx = x[ix]
        z = summary[:, ix] * s[ix][None, :, None]
        cells[:, i, :n, :n] = (xx.T * z[:, None, :, 0]) @ xx
        cells[:, i, :n, n:] = xx.T @ z[:, :, 1 : 1 + ny]
        cells[:, i, yi, yi] = z[:, :, 1 + ny :].sum(axis=1)
    total = cells.sum((0, 1))
    tr = total - cells.sum(0, keepdims=True) - cells.sum(1, keepdims=True) + cells
    test = cells.reshape(-1, n + ny, n + ny)
    train = tr.reshape(test.shape)
    yy = total[yi, yi]
    tss = yy - total[0, yi] ** 2 / total[0, 0]
    scores = []
    for j in ids.values():
        a = np.concatenate([j, yi])
        ix = np.ix_(a, a)
        rss = estimate(
            train[:, ix[0], ix[1]], test[:, ix[0], ix[1]], penalty[j], len(j), yy
        )
        scores.append(1 - rss / tss)
    return np.array(scores)


@np.errstate(invalid="ignore", over="ignore", divide="ignore")
def cycles(group, kind, i, repeat):
    x, penalty, ids, sent, stats, count, readers = prepare(group)
    r, s = len(stats), sent.max() + 1
    rng = np.random.default_rng([SEED, list(GROUPS).index(group), kind, i])
    rw, sw = np.ones(r, int), np.ones(s, int)
    if kind in (1, 3):
        rw = rng.multinomial(r, np.full(r, 1 / r))
    if kind in (2, 3):
        sw = rng.multinomial(s, np.full(s, 1 / s))
    result = []
    for _ in range(repeat):
        p = partition(rw, readers, rng)
        q = partition(sw, [np.arange(s)], rng)[:, sent]
        z = (p @ stats.reshape(r, -1)).reshape(len(p), x.shape[0], -1)
        result.append(cv(x, penalty, ids, q, z))
    assert np.isfinite(result).all()
    return np.array(result)


def chunk(job):
    group, start, stop = job
    return np.array(
        [[cycles(group, kind, b, 2) for b in range(start, stop)] for kind in (1, 2, 3)]
    )


def fit(folder, draws, erp_draws, jobs):
    folder.mkdir(exist_ok=True, parents=True)
    with ProcessPoolExecutor(max_workers=jobs) as pool:
        for group in GROUP_NAMES:
            _, _, ids, sent, _, count, readers = prepare(group)
            original = cycles(group, 0, 0, ORIG)
            print(group, "32 original cycles complete", flush=True)
            size = erp_draws if group == "erp" else draws
            tasks = [(group, i, min(i + 10, size)) for i in range(0, size, 10)]
            output = []
            for i, batch in enumerate(pool.map(chunk, tasks)):
                output.append(batch)
                if (i + 1) % 20 == 0:
                    print(group, (i + 1) * 10, "draws per scheme", flush=True)
            np.savez_compressed(
                folder / (group + ".npz"),
                original=original,
                draws=np.concatenate(output, axis=1),
                models=[("full:" if f else "reduced:") + m for f, m in ids],
                readers=sum(map(len, readers)),
                sentences=sent.max() + 1,
                observations=count,
            )


def report(folder):
    rows, changes = [], []
    for group in GROUP_NAMES:
        with np.load(folder / (group + ".npz")) as z:
            original, draws, names = z["original"], z["draws"], list(z["models"])
            r, s, n = int(z["readers"]), int(z["sentences"]), int(z["observations"])
        for j, y in enumerate(GROUPS[group]):
            for lm in MODELS:
                gains = []
                for spec in ("full", "reduced"):
                    base = names.index(spec + ":B")
                    terms = {k: names.index(f"{spec}:{lm}:{k}") for k in METRICS}
                    pairs = [(k, "B") for k in METRICS] + [
                        (k, "S") for k in ALTERNATIVES
                    ]
                    for left, right in pairs:
                        a, b = terms[left], base if right == "B" else terms[right]
                        diff = original[:, a, j] - original[:, b, j]
                        samples = draws[..., a, j] - draws[..., b, j]
                        if (left, right) == ("S", "B"):
                            gains.append((diff, samples))
                        rows.append(
                            dict(
                                group=group,
                                outcome=y,
                                lm=lm,
                                frequency=(spec == "full"),
                                model=left,
                                reference=right,
                                readers=r,
                                sentences=s,
                                observations=n,
                                draws=samples.shape[1],
                                r2=original[:, a, j].mean(),
                                ref_r2=original[:, b, j].mean(),
                                **inference(diff.mean(), samples, r, s, min(r, s) - 1),
                            )
                        )
                (x, xb), (u, ub) = gains
                changes.append(
                    dict(
                        task="erp" if group == "erp" else "reading",
                        outcome=y,
                        lm=lm,
                        with_frequency=x.mean(),
                        without_frequency=u.mean(),
                        **inference((u - x).mean(), ub - xb, r, s, min(r, s) - 1),
                    )
                )
    d = pd.DataFrame(rows)
    c = pd.DataFrame(changes)
    assert len(d) == 600 and len(c) == 20
    for t in (d, c):
        assert np.isfinite(t.select_dtypes("number")).all().all()
        t["holm_all"] = holm(t.p)
    d["holm"] = d.groupby(["frequency", "outcome"]).p.transform(holm)
    d["holm_both"] = d.groupby("outcome").p.transform(holm)
    c["holm_task"] = c.groupby("task").p.transform(holm)
    d.to_csv(folder / "contrasts.csv", index=False)
    c.to_csv(folder / "surprisal_gains.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--jobs", type=int, default=6)
    parser.add_argument("--draws", type=int, default=1000)
    parser.add_argument("--erp-draws", type=int, default=5000)
    parser.add_argument("--folder", type=Path, default=DIRECTORY)
    parser.add_argument("--report-only", action="store_true")
    args = parser.parse_args()
    if args.jobs < 1 or min(args.draws, args.erp_draws) < 2:
        parser.error("use at least one worker and two resamples")
    if (
        args.draws != 1000 or args.erp_draws != 5000
    ) and args.folder.resolve() == DIRECTORY:
        parser.error("use --folder to keep experiments separate")
    if not args.report_only:
        fit(args.folder, args.draws, args.erp_draws, args.jobs)
    report(args.folder)
