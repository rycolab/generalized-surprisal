"""Additive mixed models. Use with the data and fit modules in analysis/schutt."""

import ctypes as ct
from functools import lru_cache
from pathlib import Path
from time import monotonic

import numpy as np
from fit import GROUPS, SEED, design, inputs, panel_weights, partition
from predictors import corrected_stimuli
from scipy.interpolate import CubicSpline

ROOT = Path(__file__).resolve().parent
lib = ct.CDLL(str(ROOT / "moment.so"))
lib.train.argtypes = [ct.c_int] * 7 + [ct.c_void_p] * 14
lib.train.restype = ct.c_int
DF = 4


def smooth(col):
    knots = np.quantile(np.unique(col), np.linspace(0, 1, DF + 1))
    curves = CubicSpline(knots, np.eye(DF + 1)[:, 1:-1], bc_type="natural")(col)
    q, r = np.linalg.qr(np.column_stack([np.ones_like(col), col, curves]))
    assert np.abs(r.diagonal()).min() > 1e-9
    return np.column_stack([col, q[:, 2:] * np.sqrt(len(col))])


@lru_cache(None)
def prepare(group):
    _, models, keep, sent, y, stats, count, readers = inputs(group)
    raw, matched, selected = design(
        corrected_stimuli(), group in ("eye", "spr", "skips")
    )
    assert models == matched and np.array_equal(selected, keep)
    x = np.column_stack([raw[:, 0]] + [smooth(c) for c in raw[:, 1:].T])
    rt = group in ("eye", "spr", "skips")
    ctl = 7 if rt else 3
    freq = [3, 5, 7] if rt else [3]
    focal = [0] + list(range(ctl + 1, raw.shape[1], 3 if rt else 1))
    z = raw[:, focal].copy()
    names = []
    fids = []
    zids = []
    for full in [True] if group == "skips" else [True, False]:
        for name, cols in models.items():
            term = name.split(":")[-1]
            if len(term) > 1 and (not full or group in ("rating", "cloze", "panels")):
                continue
            idx = [0]
            slopes = [0]
            for c in cols[1:]:
                if not full and c in freq:
                    continue
                if c in focal:
                    slopes.append(focal.index(c))
                idx.extend(range(1 + DF * (c - 1), 1 + DF * c))
            fids.append(idx)
            zids.append(slopes)
            names.append(("full:" if full else "reduced:") + name)
    f = np.full((len(names), x.shape[1]), -1, np.int32)
    a = np.full((len(names) + 1, len(focal)), -1, np.int32)
    for i, (fi, zi) in enumerate(zip(fids, zids)):
        f[i, : len(fi)] = fi
        a[i, : len(zi)] = zi
    a[-1] = [0] + [1 + DF * (c - 1) for c in focal[1:]]
    r = sum(map(len, readers))
    if group in ("rating", "cloze", "panels"):
        types = np.repeat(np.arange(len(readers)), list(map(len, readers)))
    else:
        types = np.arange(r)
    if group in ("cloze", "panels"):
        mask = np.zeros((len(readers), len(keep)))
        for i, (loc, _, _) in enumerate(y):
            mask[i, loc] = 1
        mask = mask[:, keep]
        resp = None
    else:
        resp = np.ascontiguousarray(y.transpose(1, 0, 2))
        mask = stats[np.unique(types, return_index=True)[1], :, 0]
        assert np.array_equal(mask[types], stats[:, :, 0])
    return x, z, mask, types, sent, f, a, names, readers, resp, keep, y, count


def contributions(blocks, rw, keep):
    # Each respondent's observed term plus an equal share of all pseudocounts.
    arr = np.zeros((len(rw), len(keep), 2))
    start = 0
    for loc, (codes, target), n in blocks:
        w = rw[start : start + n]
        size = w.sum()
        counts = np.bincount(
            (codes + n * np.arange(len(loc))[:, None]).ravel(),
            np.tile(w, len(loc)),
            minlength=len(loc) * n,
        ).reshape(len(loc), n)
        denom = size + 1 + (counts > 0).sum(1)
        logs = np.log1p(counts)
        prob = (size * (codes == target[:, None]) + 1) / denom[:, None]
        entr = (
            np.log(denom)[:, None]
            - (
                size * np.take_along_axis(logs, codes, axis=1)
                + logs.sum(axis=1)[:, None]
            )
            / denom[:, None]
        )
        arr[start : start + n, loc, 0] = prob.T
        arr[start : start + n, loc, 1] = entr.T
        start += n
    return np.ascontiguousarray(arr[:, keep])


def sample(group, scheme, j, k=4):
    x, z, mask, types, sent, f, a, names, readers, resp, keep, y, count = prepare(group)
    r = len(types)
    s = sent.max() + 1
    rng = np.random.default_rng([SEED, list(GROUPS).index(group), scheme, j])
    rw = np.ones(r, int)
    sw = np.ones(s, int)
    if scheme in (1, 3):
        for idx in readers:
            rw[idx] = rng.multinomial(len(idx), np.full(len(idx), 1 / len(idx)))
    if scheme in (2, 3):
        sw = rng.multinomial(s, np.full(s, 1 / s))
    while True:
        if group == "cloze":
            panels = rw[None, :]
            pairs = [(rw, rw)]
        elif group == "panels":
            panels = panel_weights(rw, readers, rng)
            pairs = [(rw - u, u) for u in panels]
        else:
            panels = split(rw, readers, rng, k)
            pairs = [(rw - u, u) for u in panels]
        folds = split(sw, [np.arange(s)], rng, k)
        if resp is None:
            if group == "panels":
                responses = [contributions(y, v, keep) for v in panels]
            else:
                responses = [contributions(y, rw, keep)]
        else:
            responses = [resp]
        yield pairs, folds, responses


def split(w, strata, rng, k):
    if k == 4:
        return partition(w, strata, rng).astype(int)
    folds = np.zeros((k, len(w)), int)
    for idx in strata:
        a = rng.permutation(idx[w[idx] > 0])
        folds[np.arange(len(a)) % k, a] = w[a]
    return folds


def solve(x, z, b, sid, rw, sw, y, yy, ry, norm, f, a):
    m = len(f)
    h = y.shape[1]
    beta = np.zeros((m, h, x.shape[1]))
    vc = np.zeros((m, h, 7))
    arr = [
        np.asfortranarray(v, dtype=np.float64)
        if i != 3
        else np.ascontiguousarray(v, np.int32)
        for i, v in enumerate((x, z, b, sid, rw, sw, y, yy, ry, norm))
    ]
    # Check the native boundary before passing any raw pointers.
    f = np.ascontiguousarray(f, np.int32)
    a = np.ascontiguousarray(a, np.int32)
    n, nx = x.shape
    r, s, nz = len(rw), len(sw), z.shape[1]
    if [v.shape for v in arr] != [
        (n, nx),
        (n, nz),
        (r, n),
        (n,),
        (r,),
        (s,),
        (n, h),
        (h,),
        (r * nz, h),
        (nz, h),
    ]:
        raise ValueError("Incompatible mixed-model matrices")
    if (
        f.shape != (m, nx)
        or a.shape != (m + 1, nz)
        or sid.min() < 0
        or sid.max() >= s
        or f.max() >= nx
        or a[:-1].max() >= nz
        or a[-1].max() >= nx
    ):
        raise ValueError("Bad design indices")
    code = lib.train(
        len(x),
        len(rw),
        len(sw),
        h,
        x.shape[1],
        z.shape[1],
        m,
        *(v.ctypes.data for v in arr + [f, a, beta, vc]),
    )
    if code:
        raise ValueError("Mixed model solver error " + str(code))
    return beta, vc


def trial_sums(y, rw):
    # Group sums preserve raw squared errors on the original trial scale.
    return (rw @ y.reshape(len(y), -1)).reshape(y.shape[1:])


def group_counts(w, types):
    return np.bincount(types, weights=w, minlength=types.max() + 1)


@np.errstate(over="ignore", invalid="ignore", divide="ignore")
def cycle(group, plan, diagnostics=False, prepared=None):
    x, z, mask, types, sent, f, a, names, readers, resp, keep, raw, count = (
        prepared if prepared is not None else prepare(group)
    )
    pairs, folds, responses = plan
    h = len(GROUPS[group])
    m = len(f)
    scores = np.zeros((m, h))
    totals = np.zeros((3, h))
    sw = folds.sum(0)
    coefs = []
    components = []
    for ip, (tr, te) in enumerate(pairs):
        yt = responses[ip % len(responses)]
        y = responses[(ip + 1) % len(responses)]
        rw = group_counts(tr, types)
        rmask = rw > 0
        ysum = trial_sums(y, tr)
        ss = trial_sums(y * y, tr)
        count_te = group_counts(te, types) @ mask
        sum_te = trial_sums(yt, te)
        if resp is None:
            # One observation per held-out word, on the panel scale.
            sum_te /= count_te[:, None]
            count_te = np.ones_like(count_te)
            ss_te = sum_te**2
        else:
            ss_te = trial_sums(yt * yt, te)
        for fs in folds:
            train = sw - fs
            select = train[sent] > 0
            ix = np.flatnonzero(select)
            sid = (np.cumsum(train > 0) - 1)[sent[ix]]
            weights = train[sent]
            yr = y.transpose(0, 2, 1).reshape(-1, len(x)) @ (z * weights[:, None])
            yr = yr.reshape(len(types), h, -1).transpose(0, 2, 1)
            norm = (tr @ (yr**2).reshape(len(tr), -1)).reshape(z.shape[1], h)
            if len(rw) == len(tr):
                ry = yr[rmask] * tr[rmask, None, None]
            else:
                ry = np.array(
                    [np.tensordot(tr[idx], yr[idx], axes=1) for idx in readers]
                )
            beta, vc = solve(
                x[ix],
                z[ix],
                mask[rmask][:, ix],
                sid,
                rw[rmask],
                train[train > 0],
                (ysum * weights[:, None])[ix],
                weights @ ss,
                ry.reshape(-1, h),
                norm,
                f,
                a,
            )
            if diagnostics:
                coefs.append(beta)
                components.append(vc)
            test = fs[sent]
            idx = np.flatnonzero(test)
            yhat = (beta.reshape(m * h, -1) @ x[idx].T).reshape(m, h, -1)
            wt = test[idx]
            scores += ((count_te[idx] * yhat - 2 * sum_te[idx].T) * yhat) @ wt
            totals[0] += wt @ count_te[idx]
            totals[1] += wt @ sum_te[idx]
            totals[2] += wt @ ss_te[idx]
    n, sy, yy = totals
    result = 1 - (scores + yy) / (yy - sy**2 / n)
    assert np.isfinite(result).all()
    if diagnostics:
        return result, np.stack(coefs), np.stack(components)
    return result


if __name__ == "__main__":
    import sys

    for g in sys.argv[1:]:
        prepare(g)
        for kind in (0, 3):
            start = monotonic()
            a, b, c = cycle(g, next(sample(g, kind, 0)), True)
            print(g, kind, round(monotonic() - start, 3), a[:3], c.shape, flush=True)
