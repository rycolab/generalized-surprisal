"""Make paired GAMM tables from aggregate checkpoints."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from data import METRICS, MODELS
from fit import GROUPS, OUT, contrasts, holm, substitutions
from replica.analysis.inference.crossed_statistics import METHOD, SERIES, _summarize
from scipy.stats import t

from interactions import compare_components

ROOT = Path(__file__).resolve().parent
PRIMARY = ("rating", "cloze", "erp", "eye", "spr")
GROUPS_TO_READ = PRIMARY + ("panels", "skips")


def inference(original, draws, r, s, min_df):
    """Run REPLICA on the paired differences, including partition variance."""
    res = _summarize(original, dict(zip(SERIES, draws, strict=True)), (r, s), 0.95)
    v = res.variance_components
    assert res.metadata["method"] == METHOD
    # Retain unavailable tests in the family denominator, with p=1 for
    # adjustment only. Never infer from a nonpositive variance.
    low, high = res.confidence_interval if res.available else (np.nan, np.nan)
    df = min(r, s) - 1
    rule = (
        "unavailable"
        if not res.available
        else "conflict"
        if v["bounds_conflict"]
        else "lower"
        if v["raw"] < v["lower"]
        else "upper"
        if v["raw"] > v["upper"]
        else "interior"
    )
    return dict(
        delta=res.gain,
        lo=low,
        hi=high,
        p=res.pvalue if res.available else np.nan,
        df=df,
        available=res.available,
        method=METHOD,
        rule=rule,
        vp=v["axis_0"],
        vs=v["axis_1"],
        vps=v["joint"],
        raw=v["raw"],
        floor=v["lower"],
        ceiling=v["upper"],
        bounded=v["bounded"],
        partition=v["original_partition_variance"],
        variance=v["variance"],
        prior_variance=v["prior_variance"],
        min_df=min_df,
        p_min_df=2 * t.sf(abs(res.gain) / res.standard_error, min_df)
        if res.available
        else np.nan,
        joint_cycle_mean_var=float(np.var(draws[2].mean(axis=1), ddof=1)),
    )


def table_rows(g, work, reps):
    with np.load(work / (g + "_obs.npz")) as z:
        orig = z["original"]
        names = list(z["models"])
        r, s, n, words = [
            int(z[k]) for k in ("readers", "sentences", "observations", "words")
        ]
        df = int(min(s, min(z["strata"]))) - 1
        components = z["components"]
    chunks = [
        np.load(work / f"{g}_{i}_{min(reps, i + 10)}.npy") for i in range(0, reps, 10)
    ]
    draws = np.concatenate(chunks, axis=1)
    assert draws.shape == (3, reps, 2, len(names), len(GROUPS[g]))
    assert orig.shape == (32, len(names), len(GROUPS[g]))
    assert np.isfinite(orig).all() and np.isfinite(draws).all()
    meta = dict(
        group=g, readers=r, sentences=s, words=words, observations=n, draws=reps
    )
    for j, outcome in enumerate(GROUPS[g]):
        for i, model in enumerate(names):
            spec, name = model.split(":", 1)
            if name == "B":
                label = ["intercept"]
            else:
                label = ["intercept"] + list(name.split(":")[-1])
            terms = ["residual"] + [
                factor + "_" + slope
                for factor in ["reader", "sentence"]
                for slope in label
            ]
            for ix, term in enumerate(terms):
                value = components[:, :, i, j, ix]
                yield (
                    "components",
                    dict(
                        group=g,
                        outcome=outcome,
                        frequency=spec == "full",
                        fit=name,
                        term=term,
                        folds=value.size,
                        zero_folds=(value == 0).sum(),
                        median=np.median(value),
                        mean=value.mean(),
                        maximum=value.max(),
                    ),
                )
        for lm in MODELS:

            def compare(spec, left, right, *, lm=lm, j=j, outcome=outcome):
                a, b = [
                    names.index(spec + ":" + ("B" if k == "B" else lm + ":" + k))
                    for k in (left, right)
                ]
                d = orig[:, a, j] - orig[:, b, j]
                boot = draws[..., a, j] - draws[..., b, j]
                return (
                    dict(
                        **meta,
                        outcome=outcome,
                        lm=lm,
                        model=left,
                        reference=right,
                        r2=orig[:, a, j].mean(),
                        ref_r2=orig[:, b, j].mean(),
                        **inference(d, boot, r, s, df),
                    ),
                    boot,
                    d,
                )

            for left, right in contrasts(outcome):
                yield (
                    {"panels": "cloze_panels", "skips": "including_skips"}.get(
                        g, "contrasts"
                    ),
                    compare("full", left, right)[0],
                )
            if g not in PRIMARY:
                continue
            for key in METRICS:
                if key != "S":
                    yield "direct", compare("full", key, "S")[0]
            for key in METRICS:
                yield "no_frequency", compare("reduced", key, "B")[0]
                if key != "S":
                    yield "no_frequency", compare("reduced", key, "S")[0]
            full, fb, fo = compare("full", "S", "B")
            red, rb, ro = compare("reduced", "S", "B")
            yield (
                "surprisal_gains",
                dict(
                    **meta,
                    task={"erp": "erp", "rating": "norms", "cloze": "norms"}.get(
                        g, "reading"
                    ),
                    outcome=outcome,
                    lm=lm,
                    with_frequency=full["delta"],
                    without_frequency=red["delta"],
                    **inference(ro - fo, rb - fb, r, s, df),
                ),
            )


def render(folder, work, reps):
    folder.mkdir(exist_ok=True, parents=True)
    compare_components(work, reps, inference).to_csv(
        folder / "erp_interactions.csv", index=False
    )
    data = {}
    for g in GROUPS_TO_READ:
        for name, row in table_rows(g, work, reps):
            data.setdefault(name, []).append(row)
    frames = {name: pd.DataFrame(rows) for name, rows in data.items()}
    d = frames["contrasts"]
    assert len(d) == 442 and len(frames["no_frequency"]) == 390
    direct = frames.pop("direct")
    if not d.available.all() or not direct.available.all():
        raise ValueError(
            "Inspect unavailable primary or replacement tests before publishing"
        )
    substitutions(folder, d, direct)
    for name, df in frames.items():
        if name == "components":
            df.to_csv(folder / "components.csv", index=False)
            continue
        if not np.isfinite(df.loc[df.available].select_dtypes("number")).all().all():
            raise ValueError(str(df[df.isna().any(axis=1)].iloc[:, :8]))
        change = name == "surprisal_gains"
        by = "task" if change else "outcome"
        df["holm"] = df.groupby(by).p.transform(lambda p: holm(p.fillna(1)))
        df["holm_all"] = holm(df.p.fillna(1))
        df["holm_min_df"] = df.groupby(by).p_min_df.transform(
            lambda p: holm(p.fillna(1))
        )
        df["joint_p"] = 2 * t.sf(
            abs(df.delta) / np.sqrt(df.joint_cycle_mean_var), df.df
        )
        df["holm_joint"] = df.groupby(by).joint_p.transform(holm)
        df.to_csv(folder / (name + ".csv"), index=False)
        print(
            name,
            len(df),
            "significant",
            sum(df.holm < 0.05),
            "global",
            sum(df.holm_all < 0.05),
            "bound conflicts",
            sum(df.rule == "conflict"),
            "changed",
            sum((df.holm < 0.05) != (df.holm_min_df < 0.05)),
        )
    # A separate sensitivity check for models present in both specifications.
    both = []
    for g in PRIMARY:
        aa = frames["contrasts"].query("group==@g")
        dd = pd.read_csv(folder / "vs_surprisal.csv").query("group==@g")
        no = frames["no_frequency"].query("group==@g")
        # Attach a uniform 30-test adjustment for all eight single measures
        # and all seven direct comparisons, per outcome and specification.
        aa = aa[aa.reference == "B"]
        if len(aa) != sum(no.reference == "B"):
            continue
        both.extend(
            [pd.concat([aa, dd]).assign(frequency=True), no.assign(frequency=False)]
        )
    paired = pd.concat(both, ignore_index=True)
    assert len(paired) == 600
    paired["holm_30"] = paired.groupby(["outcome", "frequency"]).p.transform(
        lambda p: holm(p.fillna(1))
    )
    paired["holm_60"] = paired.groupby("outcome").p.transform(
        lambda p: holm(p.fillna(1))
    )
    paired["holm_600"] = holm(paired.p.fillna(1))
    paired[
        [
            "outcome",
            "lm",
            "frequency",
            "model",
            "reference",
            "delta",
            "p",
            "holm_30",
            "holm_60",
            "holm_600",
        ]
    ].to_csv(folder / "frequency_families.csv", index=False)
    key = ["lm", "outcome", "model", "reference"]
    old = pd.read_csv(OUT / "original_highlights.csv")
    audit = old.merge(d, on=key, validate="one_to_one")
    assert len(audit) == len(old) == 262
    audit.to_csv(folder / "original_highlights.csv", index=False)
    print(
        audit[audit.original_highlight]
        .groupby("group")
        .agg(
            n=("p", "size"),
            positive=("delta", lambda v: (v > 0).sum()),
            raw=("p", lambda v: (v < 0.05).sum()),
            adjusted=("holm", lambda v: (v < 0.05).sum()),
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--folder", type=Path, default=ROOT / "results")
    p.add_argument("--work", type=Path, default=ROOT / "work")
    p.add_argument("--draws", type=int, default=1000)
    a = p.parse_args()
    if a.draws != 1000 and a.folder.resolve() == ROOT / "results":
        p.error("choose a separate output folder for a short run")
    render(a.folder, a.work, a.draws)
