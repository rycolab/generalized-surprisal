"""The original analysis.ipynb layouts, with paired intervals and Holm p-values."""

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from data import CLOZE, DATA, ERP, EYE, METRICS, MODELS, SPR, column
from fit import design
from matplotlib.font_manager import findfont
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

RT = EYE + [SPR]
OUTCOMES = ERP + RT
TITLES = dict(
    zip(
        OUTCOMES + CLOZE + ["rating_mean"],
        ERP
        + [
            "First-fixation RT",
            "First-pass RT",
            "Right-bounded RT",
            "Self-paced RT",
            "Cloze probability",
            "Cloze entropy",
            "Predictability",
        ],
    )
)
LABELS = dict(
    S="Surprisal",
    P="Probability",
    I="Information Value",
    H="Expected Next-symbol Surprisal",
    Q="Expected Next-symbol Probability",
    D="Expected Next-symbol Information Value",
    V="Expected Information Value",
    L="Entropy",
)
LM_NAMES = ["GPT-2 Small", "GPT-Neo 125M"]
DELTA = r"$\Delta R^2$"
# RGB values in the original EPSs (seaborn "light:b" under the deep palette).
BLUES = [
    (0.298, 0.447, 0.690),
    (0.513, 0.613, 0.776),
    (0.727, 0.778, 0.863),
    (0.941, 0.944, 0.949),
]
NORM_COLOR = (0.347, 0.459, 0.641)


def theme(scale=1.15, context="paper", palette="deep"):
    sns.set_theme(style="ticks", context=context, font_scale=scale, palette=palette)
    sns.set_style("ticks", {"font.family": "Times New Roman"})
    # Fail loudly if the original font is missing.
    findfont("Times New Roman", fallback_to_default=False)
    mpl.rcParams.update({"pdf.fonttype": 42, "mathtext.fontset": "stix"})


def save(fig, dest, name):
    # All bar and error-bar coordinates must lie on the visible x axis,
    # including panels whose axes are shared with a different outcome.
    for ax in fig.axes:
        for x in getattr(ax, "_intervals", []):
            lo, hi = ax.get_xlim()
            assert lo <= x <= hi, (name, ax.get_title(), lo, x, hi)
    fig.tight_layout()
    fig.savefig(
        dest / (name + ".pdf"), bbox_inches="tight", metadata={"CreationDate": None}
    )
    plt.close(fig)


def shade(p):
    assert 0 <= p <= 1
    return BLUES[int(np.searchsorted([0.001, 0.01, 0.05], p, side="right"))]


def legend(fig):
    lines = [Line2D([0], [0], color="red", ls="--", lw=1)] + [
        Line2D([0], [0], color=c, lw=8) for c in BLUES
    ]
    fig.legend(
        lines,
        ["Baseline", "p < 0.001", "p < 0.01", "p < 0.05", "p ≥ 0.05"],
        loc="lower center",
        ncol=5,
        bbox_to_anchor=(0.56, -0.08),
        fontsize=10,
        markerscale=1.5,
        frameon=True,
        fancybox=True,
        shadow=True,
    )


def bars(ax, rows, labels, title, show_y, *, solid=False, pcol="holm", capsize=0.1):
    for i, row in enumerate(rows):
        assert np.isfinite([row.delta, row.lo, row.hi]).all()
        assert row.lo <= row.delta <= row.hi
        ax._intervals = getattr(ax, "_intervals", []) + [row.lo, row.hi]
        color = NORM_COLOR if solid else shade(getattr(row, pcol))
        ax.barh(i, row.delta, height=0.8, color=color, linewidth=0)
        # Pass the crossed interval directly. Seaborn must never bootstrap folds.
        x = [row.lo, row.lo, np.nan, row.lo, row.hi, np.nan, row.hi, row.hi]
        y = [
            i - capsize / 2,
            i + capsize / 2,
            np.nan,
            i,
            i,
            np.nan,
            i - capsize / 2,
            i + capsize / 2,
        ]
        ax.plot(x, y, color="black", lw=0.6)
        # Keep near-zero estimates visible against the pale bars and reference line.
        ax.plot(
            row.delta, i, "o", ms=3.2, color="#162a49", mec="white", mew=0.28, zorder=4
        )
    ax.axvline(0, color="red", ls="--", lw=0.5)
    ax.set_ylim(len(labels) - 0.5, -0.5)
    ax.set_yticks(range(len(labels)), labels)
    if not show_y:
        ax.set_yticks([])
    ax.set_title(title)


def limits(data):
    left = min(0, data.lo.min())
    right = max(0, data.hi.max())
    gap = (right - left) * 0.055
    return left - gap, right + gap


def rows_for(d, y, lm, terms, ref):
    a = d[(d.lm == lm) & (d.outcome == y) & (d.reference == ref)]
    rows = []
    for k in terms:
        (row,) = a[a.model == k].itertuples()
        rows.append(row)
    return rows


def primary(d, dest, lm, suffix):
    for name, keys, ref, height in [
        ("responsive", "SPI", "B", 3),
        ("anticipatory", "HQDVL", "B", 4),
        ("replace", "QDVL", "SH", 3),
        ("add", "HQDVL", "S", 4),
    ]:
        theme()
        terms = [k if ref == "B" else "S" + k for k in keys]
        a = d[d.outcome.isin(OUTCOMES) & d.model.isin(terms) & (d.reference == ref)]
        # Identical limits across models for a given comparison.
        lo, hi = limits(a)
        fig, axes = plt.subplots(2, 5, figsize=(10, height), sharex=True)
        for i, (ax, y) in enumerate(zip(axes.flat, OUTCOMES)):
            bars(
                ax,
                rows_for(a, y, lm, terms, ref),
                [LABELS[k] for k in keys],
                TITLES[y],
                i % 5 == 0,
            )
            ax.set_xlim(lo, hi)
            ax.xaxis.set_major_locator(MaxNLocator(nbins=3, steps=[1, 2, 5, 10]))
            if i == 7:
                ax.set_xlabel(DELTA)
        if name == "replace":
            legend(fig)
        save(fig, dest, name + suffix)

    theme()
    fig, axes = plt.subplots(1, 2, figsize=(5, 2), sharex=True)
    for i, (ax, y) in enumerate(zip(axes, [CLOZE[0], "rating_mean"])):
        rows = rows_for(d, y, lm, "SPI", "B")
        bars(
            ax,
            rows,
            [LABELS[k] for k in "SPI"],
            TITLES[y],
            i == 0,
            solid=True,
            capsize=0.05,
        )
        ax.set_xlim(
            -0.05,
            max(
                0.55,
                d[
                    (d.outcome.isin([CLOZE[0], "rating_mean"])) & (d.reference == "B")
                ].hi.max()
                + 0.01,
            ),
        )
        ax.set_xlabel(DELTA)
    save(fig, dest, "judgements" + suffix)
    theme(1.10)
    fig, ax = plt.subplots(1, 1, figsize=(6, 2))
    rows = rows_for(d, CLOZE[1], lm, "HQDVL", "B")
    bars(
        ax,
        rows,
        [LABELS[k] for k in "HQDVL"],
        TITLES[CLOZE[1]],
        True,
        solid=True,
        capsize=0.05,
    )
    ax.set_xlim(
        min(-0.03, min(v.lo for v in rows) - 0.01),
        max(0.33, max(v.hi for v in rows) + 0.01),
    )
    ax.xaxis.set_major_locator(MaxNLocator(nbins=4, steps=[1, 2, 5, 10]))
    ax.set_xlabel(DELTA)
    save(fig, dest, "cloze_entropy" + suffix)


def extensions(a, red, direct, shifts, panels, dest):
    # New comparisons inherit the paper's bar geometry and palette.
    theme(1.1)
    for name, ys, ncols in [
        ("reading", RT, 4),
        ("erp", ERP, 3),
        ("judgements", [CLOZE[0], "rating_mean", CLOZE[1]], 3),
    ]:
        for reduced, table in [(False, direct), (True, red)]:
            if reduced and name == "judgements":
                continue
            use = table[(table.reference == "S") & table.outcome.isin(ys)]
            keys = "PIHQDVL"
            nr = len(ys) // ncols
            fig, axs = plt.subplots(
                nr * 2, ncols, figsize=(10, nr * 4.5), squeeze=False
            )
            for m, lm in enumerate(MODELS):
                for j, y in enumerate(ys):
                    ax = axs[nr * m + j // ncols, j % ncols]
                    rows = rows_for(use, y, lm, keys, "S")
                    bars(
                        ax,
                        rows,
                        [LABELS[k] for k in keys],
                        TITLES[y],
                        j % ncols == 0,
                        pcol="holm" if reduced else "holm_expanded",
                    )
                    ax.set_xlim(
                        *limits(use if name != "judgements" else use[use.outcome == y])
                    )
                    ax.xaxis.set_major_locator(
                        MaxNLocator(nbins=3, steps=[1, 2, 5, 10])
                    )
                    if j == len(ys) - ncols + ncols // 2:
                        ax.set_xlabel(DELTA + "   " + LM_NAMES[m])
            legend(fig)
            save(fig, dest, "vs_" + name + ("_no_frequency" if reduced else ""))
    for fname, ys in [("frequency", RT), ("frequency_erp", ERP)]:
        keys = ["With frequency", "Without frequency", "Difference"]
        fig, axs = plt.subplots(2, len(ys), figsize=(11, 3.4), sharex=True)
        for m, lm in enumerate(MODELS):
            for j, y in enumerate(ys):
                ax = axs[m, j]
                (diff,) = shifts[(shifts.lm == lm) & (shifts.outcome == y)].itertuples()
                rows = (
                    rows_for(a, y, lm, "S", "B")
                    + rows_for(red, y, lm, "S", "B")
                    + [diff]
                )
                bars(ax, rows, keys, TITLES[y], j == 0)
                ax.xaxis.set_major_locator(MaxNLocator(nbins=3, steps=[1, 2, 5, 10]))
                if j == len(ys) // 2:
                    ax.set_xlabel(DELTA + "   " + LM_NAMES[m])
        save(fig, dest, fname)

    fig, axes = plt.subplots(1, 2, figsize=(8, 2.8), sharex=True)
    for i, (ax, lm) in enumerate(zip(axes, MODELS)):
        rows = [
            rows_for(t, y, lm, k, ref)[0]
            for t, y, k, ref in [
                (a, CLOZE[0], "S", "P"),
                (panels, CLOZE[0], "S", "P"),
                (a, "rating_mean", "S", "P"),
                (a, CLOZE[1], "Q", "H"),
                (panels, CLOZE[1], "Q", "H"),
            ]
        ]
        bars(
            ax,
            rows,
            [
                "Cloze probability",
                "Cloze probability (split)",
                "Predictability",
                "Cloze entropy",
                "Cloze entropy (split)",
            ],
            LM_NAMES[i],
            i == 0,
        )
        ax.set_xlabel(DELTA)
    save(fig, dest, "norm_comparisons")


def scatter(d, lm, dest, suffix, summary):
    """Show the original axes and the held-out GAMM predictions by predictor bin."""
    _, _, keep = design(d, rt=False)
    d = d.loc[keep]
    theme()
    fig, axes = plt.subplots(2, 2, figsize=(5, 5))
    for i, k in enumerate("SP"):
        y = d[column(k, lm)].to_numpy()
        for j, measure in enumerate([CLOZE[0], "rating_mean"]):
            ax = axes[i, j]
            x = d[measure].to_numpy()
            assert (x > 0).all() and (y > 0).all()
            sns.scatterplot(
                x=x, y=y, ax=ax, color=BLUES[0], alpha=0.48, s=13, linewidth=0
            )
            if i:
                ax.set_xlabel(
                    "Predictability rating" if j else TITLES[measure], labelpad=5
                )
            else:
                ax.set_xticks([])
            if j:
                ax.set_yticks([])
            else:
                ax.set_ylabel(LABELS[k], labelpad=3 if i else 5)
            ax.set_xlim((1, 5) if j else (0, 1))
            # Leave enough room for the bin markers on the zero boundary.
            ax.set_ylim((-0.022, 1.022) if i else (-0.5, max(25, y.max() + 0.5)))
            if i:
                ax.set_yticks(np.linspace(0, 1, 6) if j == 0 else [])
            elif not j:
                ax.set_yticks(np.arange(0, ax.get_ylim()[1] + 0.01, 5))
            ax.text(
                0.05 if i else 0.68,
                0.95,
                f"r = {np.corrcoef(x, y)[0, 1]:.2f}",
                va="top",
                ha="left",
                transform=ax.transAxes,
                fontsize=10,
            )
            bins = summary[
                (summary.lm == lm) & (summary.model == k) & (summary.outcome == measure)
            ].sort_values("bin")
            order = np.argsort(y, kind="stable")
            groups = np.array_split(order, 20)
            np.testing.assert_array_equal(bins.bin, np.arange(20))
            np.testing.assert_array_equal(bins["items"], list(map(len, groups)))
            np.testing.assert_allclose(bins.predictor, [y[ix].mean() for ix in groups])
            np.testing.assert_allclose(bins.observed, [x[ix].mean() for ix in groups])
            lo, hi = ax.get_xlim()
            assert bins.predicted.between(lo, hi).all()
            (obs,) = ax.plot(
                bins.observed,
                bins.predictor,
                "o-",
                color="#163c6a",
                markersize=3,
                lw=1.1,
                label="Observed",
            )
            (pred,) = ax.plot(
                bins.predicted,
                bins.predictor,
                "s--",
                color="#bc471b",
                markersize=3,
                lw=1.3,
                label="Held-out GAMM",
            )
    fig.legend(
        handles=[obs, pred],
        loc="upper center",
        ncol=2,
        bbox_to_anchor=(0.54, 1.06),
        fontsize=10,
        frameon=True,
        fancybox=True,
        shadow=True,
    )
    save(fig, dest, "scatter" + suffix)


def correlations(d, out, dest):
    theme(1.3)
    rows = []
    for lm, suffix in zip(MODELS, ["", "_neo"]):
        a = pd.DataFrame({m: d[column(m, lm)] for m in METRICS})
        b = d.loc[d.single]
        prob = b[f"when_first_token_{lm}_512_5_1_0"]
        for k, x in [("P", prob), ("S", -np.log2(prob + 0.0001))]:
            exact = b[column(k, lm)]
            rows.append(
                [
                    lm,
                    k,
                    len(x),
                    sum(prob == 0),
                    x.corr(exact),
                    x.corr(exact, "spearman"),
                ]
            )
            # Missing on multi-token words. Pairwise complete correlations.
            a["MC " + LABELS[k]] = x
        a = a[
            ["S", "MC Surprisal", "P", "MC Probability", "I", "H", "Q", "D", "L", "V"]
        ]
        labels = {
            k: v.replace("symbol ", "symbol\n").replace(
                "Expected Information", "Expected\nInformation"
            )
            for k, v in LABELS.items()
        }
        for method in ["pearson", "spearman"]:
            c = a.corr(method)
            c.to_csv(out / (lm + "_" + method + ".csv"))
            c = c.rename(index=labels, columns=labels)
            fig, ax = plt.subplots(1, 1, figsize=(10, 7))
            sns.heatmap(
                c,
                annot=True,
                cmap=sns.diverging_palette(230, 20, as_cmap=True),
                vmin=-1,
                vmax=1,
                mask=np.triu(np.ones_like(c, dtype=bool), 1),
                ax=ax,
                cbar=False,
            )
            ax.set_xticklabels(ax.get_xticklabels(), rotation=45, ha="right")
            save(
                fig,
                dest,
                ("correlations" if method == "pearson" else "spearman") + suffix,
            )
    pd.DataFrame(rows, columns=["lm", "metric", "n", "zeros", "r", "rho"]).to_csv(
        out / "sampling_check.csv", index=False
    )


def stability(d, out, dest):
    rows = []
    for lm in MODELS:
        for k in "IDVL":
            for length in [5, 10, 15] if k in "LV" else [5]:
                y = d[column(k, lm, 512, length)]
                for n in (4, 8, 16, 32, 64, 128, 256):
                    x = d[column(k, lm, n, length)]
                    assert np.isfinite(x).all() and np.isfinite(y).all()
                    rows.append(
                        [
                            lm,
                            k,
                            length,
                            n,
                            x.corr(y),
                            np.sqrt(np.mean((x - y) ** 2)) / y.std(),
                        ]
                    )
    a = pd.DataFrame(rows, columns=["lm", "metric", "length", "n", "r", "nrmse"])
    a.to_csv(out / "agreement.csv", index=False)
    timing = pd.read_csv(
        DATA.parent / "analysis/emnlp2024/runtime_results/runtime-means.csv"
    )
    timing = timing[timing.metric.isin([METRICS[k] for k in "IDLV"])].copy()
    timing.metric = timing.metric.map({v: k for k, v in METRICS.items()})
    timing.to_csv(out / "timing.csv", index=False)
    titles = [
        "Information Value",
        "Expected Next-symbol\nInformation Value",
        "Expected\nInformation Value",
        "Entropy",
    ]
    for lm, suffix in zip(MODELS, ["", "_neo"]):
        theme(1, "notebook", "pastel")
        fig, axes = plt.subplots(3, 4, figsize=(10, 4.5), sharex=True)
        for j, k in enumerate("IDVL"):
            for i, ax in enumerate(axes[:, j]):
                if i == 2:
                    data = timing[timing.metric == k].rename(
                        columns=dict(n_samples="n", max_tokens="length")
                    )
                    if k in "ID":
                        data = data[data.length == 5]
                else:
                    data = a[(a.metric == k) & (a.lm == lm)]
                sns.lineplot(
                    data=data,
                    x="n",
                    y=["nrmse", "r", "runtime"][i],
                    hue="length",
                    palette=["#a1c9f4"] if k in "ID" else None,
                    marker="o",
                    ax=ax,
                    errorbar=None,
                    legend=i == 0,
                )
                ax.set_xlabel("")
                ax.set_ylabel("")
                ax.set_xscale("log", base=2)
                ax.set_xticks([4, 8, 16, 32, 64, 128, 256, 512])
                if i == 0:
                    ax.set_title(titles[j], pad=15, va="center", fontsize=12)
                    handles, labels = ax.get_legend_handles_labels()
                    labels = ["1 token" if k in "ID" else l + " tokens" for l in labels]
                    ax.legend(
                        handles, labels, loc="upper right", frameon=False, fontsize=9
                    )
                    ax.set_ylim(-0.03, 1.15 * a.nrmse.max())
                    ax.yaxis.set_major_locator(MaxNLocator(4))
                elif i == 1:
                    ax.set_ylim(min(0.5, a.r.min() - 0.03), 1.03)
                    ax.yaxis.set_major_locator(MaxNLocator(5))
                else:
                    ax.set_ylim(-0.03, max(0.80, timing.runtime.max() + 0.01))
                    ax.set_yticks(np.arange(0, 0.801, 0.2))
                if j == 0:
                    ax.set_ylabel(
                        [
                            "Normalized\nRMSE",
                            "Correlation with\nreference",
                            "Runtime\n(seconds) ",
                        ][i],
                        fontsize=11,
                        labelpad=[15, 19, 21][i],
                        va="center",
                    )
        fig.suptitle(
            "Sample Size $N$", ha="center", va="bottom", fontsize=11, x=0.54, y=-0.01
        )
        save(fig, dest, "sampling" + suffix)


def render(out, dest, d, stimuli, diagnostics=True):
    dest.mkdir(exist_ok=True, parents=True)
    summary = pd.read_csv(out / "prediction_plot.csv")
    for lm, suffix in zip(MODELS, ["", "_neo"]):
        primary(d, dest, lm, suffix)
        scatter(stimuli, lm, dest, suffix, summary)
    extensions(
        d,
        *(
            pd.read_csv(out / (k + ".csv"))
            for k in ["no_frequency", "vs_surprisal", "surprisal_gains", "cloze_panels"]
        ),
        dest,
    )
    correlations(stimuli, out, dest)
    if diagnostics:
        stability(stimuli, out, dest)
