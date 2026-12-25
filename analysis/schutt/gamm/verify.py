"""Independent tests using uncompressed rows and a dense Henderson solve."""

import numpy as np
import scipy.linalg as la
from data import cloze_stats
from scipy.sparse import csr_matrix

from mixed import ROOT, cycle, prepare, sample


def expand_repeats(w):
    return np.repeat(np.arange(len(w)), w.astype(int))


def raw_rows(plan, types, sent, mask):
    # Treat copies of a sampled ID as distinct levels in the reference fit.
    rr, ss = plan
    people = expand_repeats(rr)
    sent_ix = expand_repeats(ss)
    words = np.concatenate([np.flatnonzero(sent == s) for s in sent_ix])
    which = np.repeat(np.arange(len(sent_ix)), np.bincount(sent)[sent_ix])
    rdr, col = np.nonzero(mask[types[people, None], words[None, :]])
    return people[rdr], words[col], rdr, which[col]


def direct(x, z, y, reader, passage):
    # Fit the same model from full design matrices without the fast solver.
    n, p = x.shape
    k = z.shape[1]
    nr, ns = reader.max() + 1, passage.max() + 1
    columns = np.column_stack(
        [
            *(reader + i * nr for i in range(k)),
            *(nr * k + passage + i * ns for i in range(k)),
        ]
    )
    w = csr_matrix(
        (
            np.tile(z, (1, 2)).ravel(),
            columns.ravel(),
            np.arange(0, (n + 1) * 2 * k, 2 * k),
        ),
        shape=(n, (nr + ns) * k),
    )
    xx = x.T @ x
    wx = w.T @ x
    ww = (w.T @ w).toarray()
    xy = x.T @ y
    wy = w.T @ y
    # Project off the entire spline basis by QR.
    q = la.qr(x, mode="economic")[0]
    u = w.T @ q
    a = ww - u @ u.T
    r = y - q @ (q.T @ y)
    wr = w.T @ r
    cuts = np.cumsum([0] + [nr] * k + [ns] * k)
    terms = [slice(i, j) for i, j in zip(cuts, cuts[1:])]
    b = np.zeros((2 * k + 1, 2 * k + 1))
    b[0, 0] = n - p
    v = [(r * r).sum(0)]
    for i, l in enumerate(terms, 1):
        b[0, i] = b[i, 0] = a[l, l].trace()
        v.append((wr[l] ** 2).sum(0))
        for j, t in enumerate(terms, 1):
            b[i, j] = (a[l, t] ** 2).sum()
    vc = np.maximum(0, la.solve(b, np.stack(v)))
    coeff = []
    for j, var in enumerate(vc.T):
        # Direct solution on the original scale, with zero components removed.
        pen = np.repeat(var[1:], [nr] * k + [ns] * k)
        use = pen > 0
        lhs = np.block(
            [
                [xx, wx[use].T],
                [wx[use], ww[np.ix_(use, use)] + np.diag(var[0] / pen[use])],
            ]
        )
        rhs = np.r_[xy[:, j], wy[use, j]]
        coeff.append(la.solve(lhs, rhs, assume_a="pos")[:p])
    return np.stack(coeff), vc.T


@np.errstate(invalid="ignore", over="ignore", divide="ignore")
def check(group, kind):
    x, z, mask, types, sent, f, a, names, readers, resp, keep, raw, count = prepare(
        group
    )
    plan = next(sample(group, kind, 0))
    pairs, folds, responses = plan
    scores, beta, vc = cycle(group, plan, True)
    if resp is None:
        for (_, te), yt in zip(pairs, responses):
            denom = np.bincount(types, weights=te) @ mask
            ref = cloze_stats(raw, te)[keep]
            np.testing.assert_allclose(
                np.einsum("r,rij->ij", te, yt) / denom[:, None],
                ref,
                atol=1e-12,
                rtol=1e-12,
            )
    tr, te = pairs[0]
    ws = folds[1:].sum(0)
    p, w, r, s = raw_rows((tr, ws), types, sent, mask)
    y = responses[1 % len(responses)][p, w]
    terms = [
        "full:B",
        "full:gpt2_small:S",
        "full:neo_125m:L",
        ("full:" if group == "skips" else "reduced:") + "neo_125m:I",
    ]
    if "full:gpt2_small:SH" in names:
        terms += ["full:gpt2_small:SH", "full:gpt2_small:SL"]
    for name in terms:
        index = names.index(name)
        xx = f[index]
        xx = xx[xx >= 0]
        zz = a[index]
        zz = zz[zz >= 0]
        coeff, vars = direct(x[w][:, xx], z[w][:, zz], y, r, s)
        np.testing.assert_allclose(
            vars, vc[0, index, :, : vars.shape[1]], atol=2e-7, rtol=5e-7
        )
        np.testing.assert_allclose(coeff, beta[0, index][:, xx], atol=2e-6, rtol=2e-6)
    # Check every score on the raw held-out observations or panel summaries.
    ys = []
    preds = []
    for i, (train, test) in enumerate(pairs):
        if group != "cloze":
            assert not (train * test).any()
        if resp is None:
            truth = cloze_stats(raw, test)[keep]
        for j, fold in enumerate(folds):
            assert not ((folds.sum(0) - fold) * fold).any()
            if resp is None:
                w = expand_repeats(fold[sent])
                ys.append(truth[w])
            else:
                p, w, _, _ = raw_rows((test, fold), types, sent, mask)
                ys.append(resp[p, w])
            coef = beta[i * len(folds) + j]
            preds.append((coef @ x[w].T).transpose(0, 2, 1))
    sy = np.vstack(ys)
    rss = sum(((y1[None, :, :] - yh) ** 2).sum(axis=1) for y1, yh in zip(ys, preds))
    np.testing.assert_allclose(
        1 - rss / ((sy - sy.mean(0)) ** 2).sum(0), scores, atol=1e-10, rtol=1e-9
    )
    if kind == 0:
        assert len(sy) == count
    print(group, kind, "verified", len(sy), "held-out observations", flush=True)


def replay(g):
    """Verify the saved output for all specifications against fresh refits."""
    with np.load(ROOT / "work" / (g + "_obs.npz")) as z:
        assert list(z["models"]) == prepare(g)[7]
        scores, _, components = cycle(g, next(sample(g, 0, 0)), True)
        np.testing.assert_allclose(scores, z["original"][0], rtol=1e-9, atol=1e-10)
        np.testing.assert_allclose(components, z["components"][0], rtol=1e-7, atol=1e-8)
    draws = np.load(ROOT / "work" / (g + "_0_10.npy"))
    for scheme in (1, 2, 3):
        rng = sample(g, scheme, 0)
        for c in (0, 1):
            np.testing.assert_allclose(
                cycle(g, next(rng)), draws[scheme - 1, 0, c], rtol=1e-9, atol=1e-10
            )
    print(g, "paired draws match", flush=True)


if __name__ == "__main__":
    for g in ["cloze", "panels", "rating", "erp", "eye", "spr", "skips"]:
        for kind in (0, 3):
            check(g, kind)
        replay(g)
