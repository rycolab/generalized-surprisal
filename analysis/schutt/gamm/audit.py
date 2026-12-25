"""Check the published tables without participant data, model weights or fitting."""

from pathlib import Path

import numpy as np
import pandas as pd
from data import KEY, MODELS, column
from scipy.stats import t
from statsmodels.stats.multitest import multipletests

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "results"


def assert_close(a, b):
    np.testing.assert_allclose(a, b, atol=2e-11, rtol=1e-8)


def adjust(p):
    return multipletests(p.fillna(1), method="holm")[1]


def check():
    h = pd.read_csv(ROOT / "sequence_entropy.csv")
    assert len(h) == 1487 and not h.duplicated(KEY).any()
    for lm in MODELS:
        for n in [4, 8, 16, 32, 64, 128, 256, 512]:
            for l in (5, 10, 15):
                x = h[column("L", lm, n, l)]
                assert np.isfinite(x).all() and (x > 0).all()
    frames = {}
    for stem, count in {
        "contrasts": 442,
        "no_frequency": 390,
        "vs_surprisal": 182,
        "surprisal_gains": 26,
        "including_skips": 120,
        "cloze_panels": 30,
        "erp_interactions": 90,
    }.items():
        a = pd.read_csv(OUT / (stem + ".csv"), float_precision="round_trip")
        frames[stem] = a
        assert len(a) == count and a.available.all() and (a.draws == 1000).all()
        if "r2" in a:
            assert_close(a.r2 - a.ref_r2, a.delta)
            assert not a.duplicated(["lm", "outcome", "model", "reference"]).any()
        if "readers" in a:
            r = a.readers / (a.readers - 1)
            s = a.sentences / (a.sentences - 1)
            assert_close(a.raw, r * a.vp + s * a.vs + r * s * (a.vp + a.vs - a.vps))
            assert_close(a.floor, np.maximum(0, np.maximum(r * a.vp, s * a.vs)))
            assert_close(a.ceiling, np.maximum(r, s) * a.vps)
            assert_close(a.df, np.minimum(a.readers, a.sentences) - 1)
        assert_close(
            a.variance, a.partition + np.maximum(a.floor, np.minimum(a.ceiling, a.raw))
        )
        se = np.sqrt(a.variance)
        assert_close(a.p, 2 * t.sf(abs(a.delta) / se, a.df))
        width = t.ppf(0.975, a.df) * se
        assert_close(a.hi, a.delta + width)
        assert_close(a.lo, a.delta - width)
        if stem == "erp_interactions":
            assert_close(a.first_delta - a.second_delta, a.delta)
            assert_close(a.holm, adjust(a.p))
        elif stem != "vs_surprisal":
            assert_close(
                a.holm,
                a.groupby("task" if "task" in a else "outcome").p.transform(adjust),
            )
            assert_close(a.holm_all, adjust(a.p))
    d = frames["contrasts"]
    assert d.outcome.nunique() == 13
    bins = pd.read_csv(OUT / "prediction_plot.csv")
    assert len(bins) == 160
    assert np.isfinite(bins[["predictor", "observed", "predicted"]]).all().all()
    for lm in MODELS:
        for term in ("S", "P"):
            for outcome in ("rating_mean", "cloze_p_smoothed"):
                panel = bins.query(
                    "lm == @lm and model == @term and outcome == @outcome"
                )
                np.testing.assert_array_equal(panel.bin, np.arange(20))
                assert panel.predictor.is_monotonic_increasing
                assert panel["items"].isin([73, 74]).all()
                row = d.query(
                    "lm == @lm and model == @term and outcome == @outcome and reference == 'B'"
                )
                assert panel["items"].sum() == row.words.item()
    direct = frames["vs_surprisal"]
    union = pd.concat([d, direct], ignore_index=True)
    union["pair"] = [
        "|".join(sorted(pair)) for pair in zip(union.model, union.reference)
    ]
    key = ["lm", "outcome", "pair"]
    u = union.drop_duplicates(key).copy()
    assert len(u) == 576
    u["expanded"] = u.groupby("outcome").p.transform(adjust)
    matched = union.tail(len(direct)).merge(
        u, on=key, validate="one_to_one", suffixes=("", "_ref")
    )
    assert_close(matched.holm_expanded, matched.expanded)
    assert_close(matched.p, matched.p_ref)
    b = frames["surprisal_gains"]
    assert_close(b.without_frequency - b.with_frequency, b.delta)
    f = pd.read_csv(OUT / "frequency_families.csv", float_precision="round_trip")
    assert len(f) == 600
    assert_close(f.holm_30, f.groupby(["outcome", "frequency"]).p.transform(adjust))
    assert_close(f.holm_60, f.groupby("outcome").p.transform(adjust))
    assert_close(f.holm_600, adjust(f.p))
    old = pd.read_csv(OUT / "original_highlights.csv")
    assert len(old) == 262 and old.original_highlight.sum() == 159
    print("Verified primary and sensitivity contrasts, intervals and Holm families.")
    print(
        d.assign(pass_holm=d.holm < 0.05)
        .groupby("outcome")
        .pass_holm.agg(["size", "sum"])
    )


if __name__ == "__main__":
    check()
