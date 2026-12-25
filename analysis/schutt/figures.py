"""Regenerate manuscript figures and numerical source tables."""

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from data import CLOZE, DATA, ERP, EYE, METRICS, MODELS, ROOT, SPR, column, stimuli
from fit import OUT
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

DEST = ROOT / "figures"
DEST.mkdir(parents=True, exist_ok=True)
INK = "#172D41"
COLORS = ["#145E91", "#B84D23", "#008071", "#855890", "#8B6B04"]
MARKS = ["o", "s", "^", "D", "v"]
MODEL_LABELS = ["GPT-2 Small", "GPT-Neo 125M"]
RT = EYE + [SPR]
RT_LABELS = ["First fixation", "First pass", "Right-bounded", "Self-paced"]
NAMES = {
    "S": "Surprisal",
    "P": "Probability",
    "I": "Information value",
    "H": "Next-token entropy",
    "Q": "Expected next-token probability",
    "D": "Expected next-token IV",
    "L": "Sequence entropy",
    "V": "Expected sequence IV",
}
mpl.rcParams.update(
    {
        # Use the Times-style faces bundled with Matplotlib on every platform.
        "font.size": 10,
        "font.family": "STIXGeneral",
        "mathtext.fontset": "stix",
        "mathtext.fallback": None,
        "axes.labelsize": 10.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.spines.bottom": False,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.titlecolor": INK,
        "axes.labelcolor": INK,
        "text.color": INK,
        "xtick.color": INK,
        "ytick.color": INK,
        "xtick.major.size": 0,
        "ytick.major.size": 0,
        "legend.frameon": False,
        "pdf.fonttype": 42,
        "axes.unicode_minus": True,
        "axes.axisbelow": True,
        "grid.color": "#D5DDE2",
        "grid.linewidth": 0.5,
    }
)


def finish(fig, name):
    fig.savefig(
        DEST / (name + ".pdf"),
        bbox_inches="tight",
        pad_inches=0.045,
        dpi=360,
        metadata={"CreationDate": None},
    )
    plt.close(fig)


def interval(ax, row, y, i, scale=1):
    assert np.isfinite([row.lo, row.delta, row.hi]).all()
    assert row.lo <= row.delta <= row.hi
    ax.plot([row.lo * scale, row.hi * scale], [y, y], color=COLORS[i], lw=1.1)
    ax.plot(
        row.delta * scale, y, MARKS[i], color=COLORS[i], ms=4.2, mec="white", mew=0.4
    )


def legend(fig, labels, cols, start=0):
    handles = [
        Line2D([], [], color=COLORS[i], marker=MARKS[i], ms=4, lw=1)
        for i in range(start, start + len(labels))
    ]
    fig.legend(
        handles,
        labels,
        ncol=cols,
        loc="lower center",
        bbox_to_anchor=(0.5, 0),
        borderaxespad=0,
        handletextpad=0.5,
        columnspacing=1.3,
        handlelength=1.45,
        fontsize=10,
    )


def forest(d, kind):
    keys, ref = {
        "responsive": ("SPI", "B"),
        "replace": ("QDLV", "SH"),
        "anticipatory": ("HQDLV", "B"),
        "add": ("HQDLV", "S"),
    }[kind]
    xlabel = {
        "B": "Gain over controls",
        "S": "Gain over controls and surprisal",
        "SH": "Change after replacing next-token entropy alongside surprisal",
    }[ref]
    # Match the markers for the same anticipatory measure across all three plots.
    start = int(kind == "replace")
    height = 4.8 if len(keys) == 3 else 5.95
    fig, axs = plt.subplots(2, 2, figsize=(8.25, height), height_ratios=[6, 4])
    fig.subplots_adjust(
        wspace=0.44, hspace=0.27, bottom=0.185 if len(keys) > 3 else 0.16
    )
    for c, lm in enumerate(MODELS):
        for r, ys in enumerate([ERP, RT]):
            ax = axs[r, c]
            terms = list(keys) if ref == "B" else ["S" + k for k in keys]
            a = d[d.outcome.isin(ys) & (d.reference == ref) & d.model.isin(terms)]
            limits = np.array([min(0, a.lo.min()), max(0, a.hi.max())]) * 1000
            ax.set_xlim(limits + np.array([-0.055, 0.055]) * np.ptp(limits))
            ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
            ax.grid(axis="x")
            ax.axvline(0, c=INK, lw=0.8)
            for j, y in enumerate(ys):
                if j % 2 == 0:
                    ax.axhspan(j - 0.5, j + 0.5, fc="#F2F5F7", zorder=-5)
                for i, term in enumerate(terms):
                    (row,) = a[
                        (a.outcome == y) & (a.lm == lm) & (a.model == term)
                    ].itertuples()
                    interval(
                        ax,
                        row,
                        j + (i - (len(keys) - 1) / 2) * 0.82 / len(keys),
                        i + start,
                        1000,
                    )
            ax.set_ylim(len(ys) - 0.5, -0.5)
            ax.set_yticks(range(len(ys)), ERP if r == 0 else RT_LABELS)
            if r == 0:
                ax.set_title(MODEL_LABELS[c], pad=7)
    fig.text(
        0.5,
        0.086 if len(keys) > 3 else 0.054,
        xlabel + r"  ($10^3\,\Delta R^2$)",
        ha="center",
        fontsize=11,
    )
    legend(
        fig,
        [NAMES[k] for k in keys],
        2 if len(keys) == 4 else 3,
        start=start,
    )
    finish(fig, kind)


def judgement(d):
    fig, axs = plt.subplots(1, 3, figsize=(8.6, 2.55))
    fig.subplots_adjust(wspace=0.26, bottom=0.34)
    for ax, outcome, title, keys in zip(
        axs,
        [CLOZE[0], "rating_mean", CLOZE[1]],
        ["Cloze probability", "Predictability rating", "Cloze entropy"],
        ["SPI", "SPI", "HQDLV"],
    ):
        ax.set_title(title, pad=8)
        ax.grid(axis="x")
        ax.axvline(0, c=INK, lw=0.85)
        a = d[(d.outcome == outcome) & (d.reference == "B")]
        ax.set_xlim(-0.025 * a.hi.max(), 1.06 * a.hi.max())
        ax.xaxis.set_major_locator(MaxNLocator(nbins=4))
        for j, k in enumerate(keys):
            for i, lm in enumerate(MODELS):
                (row,) = a[(a.lm == lm) & (a.model == k)].itertuples()
                interval(ax, row, j + (i - 0.5) * 0.32, i)
        ax.set_yticks(range(len(keys)), list(keys))
        ax.set_ylim(len(keys) - 0.5, -0.5)
    fig.text(
        0.5, 0.114, r"Gain over controls  ($\Delta R^2$)", ha="center", fontsize=11
    )
    legend(fig, MODEL_LABELS, 2)
    finish(fig, "judgements")


def versus_surprisal(d, name, outcomes, titles, ncols, scale):
    """Show replacements, with the same model colors as the cloze plot."""
    keys = [k for k in METRICS if k != "S"]
    nrows = len(outcomes) // ncols
    fig, axs = plt.subplots(
        nrows, ncols, figsize=(8.65, 2.75 * nrows + 0.75), sharey=True, squeeze=False
    )
    fig.subplots_adjust(
        left=0.235,
        right=0.985,
        wspace=0.18,
        hspace=0.3,
        top=1 - 0.32 / fig.get_figheight(),
        bottom=0.86 / fig.get_figheight(),
    )
    for ax, y, title in zip(axs.flat, outcomes, titles):
        a = d[d.outcome == y].set_index(["model", "lm"])
        assert len(a) == len(keys) * len(MODELS) and a.reference.eq("S").all()
        limits = np.array([min(0, a.lo.min()), max(0, a.hi.max())]) * scale
        ax.set_xlim(limits + np.array([-0.06, 0.06]) * np.ptp(limits))
        ax.set_title(title, pad=6)
        ax.xaxis.set_major_locator(
            MaxNLocator(
                nbins=3 if ncols == 4 else 4,
                min_n_ticks=3,
                steps=[1, 1.5, 2, 2.5, 3, 4, 5, 10],
            )
        )
        ax.grid(axis="x")
        ax.axvline(0, c=INK, lw=0.9)
        ax.set_yticks(range(len(keys)), [NAMES[k] for k in keys])
        ax.set_ylim(len(keys) - 0.5, -0.5)
        for j, k in enumerate(keys):
            if j % 2 == 0:
                ax.axhspan(j - 0.5, j + 0.5, fc="#F2F5F7", zorder=-5)
            for i, lm in enumerate(MODELS):
                interval(ax, a.loc[k, lm], j + (i - 0.5) * 0.32, i, scale)
    qualifier = " without frequency" if name.endswith("_no_frequency") else ""
    if name.startswith("gam_"):
        qualifier = " in GAMs" + qualifier
    units = r"$10^3\,\Delta R^2$" if scale == 1000 else r"$\Delta R^2$"
    fig.text(
        0.5,
        0.265 / fig.get_figheight(),
        f"Alternative minus surprisal{qualifier}  ({units})",
        ha="center",
        fontsize=11,
    )
    legend(fig, MODEL_LABELS, 2)
    finish(fig, name)


def frequency(d, erp=False, gam=False):
    """The gain from adding S in each analysis, then the paired change in gain."""
    if gam:
        reduced, d = d[~d.frequency], d[d.frequency]
        changes = pd.read_csv(OUT / "gam/surprisal_gains.csv")
    else:
        reduced = pd.read_csv(OUT / "no_frequency/contrasts.csv")
        changes = pd.read_csv(OUT / "no_frequency/surprisal_gains.csv")
    gains = [a[(a.model == "S") & (a.reference == "B")] for a in (d, reduced)]
    outcomes, labels = (ERP, ERP) if erp else (RT, RT_LABELS)
    fig, axs = plt.subplots(1, 3, figsize=(8.6, 3.4 if erp else 2.55), sharey=True)
    fig.subplots_adjust(
        left=0.14, right=0.985, wspace=0.18, bottom=0.86 / fig.get_figheight()
    )
    for i, (ax, data, label) in enumerate(
        zip(
            axs,
            [*gains, changes],
            ["With frequency", "Without frequency", "Change in gain"],
        )
    ):
        ax.set_title(label, pad=6)
        if erp:
            ax.set_xlim((-1.5, 7.4) if i < 2 else (-1.65, 4.55))
            ax.set_xticks([0, 2, 4, 6] if i < 2 else [-1, 0, 1, 2, 3, 4])
        elif gam:
            ax.set_xlim((-2.8, 17) if i < 2 else (-2.85, 6.5))
            ax.set_xticks([0, 5, 10, 15] if i < 2 else [-2, 0, 2, 4, 6])
        else:
            ax.set_xlim((-0.85, 15.7) if i < 2 else (-0.8, 5.7))
            ax.set_xticks([0, 5, 10, 15] if i < 2 else [0, 2, 4])
        ax.grid(axis="x")
        ax.axvline(0, c=INK, lw=0.9)
        ax.set_yticks(range(len(outcomes)), labels)
        ax.set_ylim(len(outcomes) - 0.5, -0.5)
        a = data.set_index(["outcome", "lm"])
        for j, y in enumerate(outcomes):
            if j % 2 == 0:
                ax.axhspan(j - 0.5, j + 0.5, fc="#F2F5F7", zorder=-5)
            for m, lm in enumerate(MODELS):
                row = a.loc[y, lm]
                assert (
                    ax.get_xlim()[0]
                    <= 1000 * row.lo
                    <= 1000 * row.hi
                    <= ax.get_xlim()[1]
                )
                interval(ax, row, j + (m - 0.5) * 0.32, m, 1000)
    fig.text(
        0.5,
        0.285 / fig.get_figheight(),
        r"Thousandths of held-out $R^2$",
        ha="center",
        fontsize=11,
    )
    legend(fig, MODEL_LABELS, 2)
    finish(fig, ("gam_" if gam else "") + ("frequency_erp" if erp else "frequency"))


def scatter(d):
    fig, axs = plt.subplots(2, 4, figsize=(8.1, 3.65))
    fig.subplots_adjust(wspace=0.30, hspace=0.30)
    rows = []
    for i, lm in enumerate(MODELS):
        for j, k in enumerate("PS"):
            x = d[column(k, lm)]
            for r, outcome in enumerate([CLOZE[0], "rating_mean"]):
                y = d[outcome]
                ax = axs[r, 2 * i + j]
                b, a = np.polyfit(x, y, 1)
                ax.scatter(x, y, s=3, alpha=0.25, lw=0, color=COLORS[i])
                xs = np.array([x.min(), x.max()])
                ax.plot(xs, b * xs + a, c=INK, lw=1.25)
                ax.set_ylim((-0.03, 1.03) if not r else (0.85, 5.2))
                ax.set_xlim((-0.04, 1.04) if not j else (-1, 28))
                ax.grid(axis="y")
                ax.set_title(
                    f"$r={x.corr(y):.2f}$", weight="normal", pad=3, fontsize=10
                )
                if not r and j == 0:
                    # Center each language model's heading over its pair of predictors.
                    left, right = axs[0, 2 * i], axs[0, 2 * i + 1]
                    center = (left.get_position().x0 + right.get_position().x1) / 2
                    fig.text(
                        center,
                        0.964,
                        MODEL_LABELS[i],
                        ha="center",
                        weight="bold",
                        fontsize=11,
                    )
                if i + j == 0:
                    ax.set_ylabel("Mean rating" if r else "Cloze probability")
                if r:
                    ax.set_xlabel(NAMES[k] + (" (bits)" if j else ""))
                rows.append([lm, k, outcome, x.corr(y), a, b])
    pd.DataFrame(
        rows, columns=["lm", "metric", "outcome", "r", "intercept", "slope"]
    ).to_csv(OUT / "scatter.csv", index=False)
    finish(fig, "scatter")


def correlations(d):
    fig, axs = plt.subplots(1, 2, figsize=(8.3, 3.7))
    palette = LinearSegmentedColormap.from_list(
        "cor", ["#9E390B", "#F7F7F4", "#145E91"]
    )
    rows = []
    for i, lm in enumerate(MODELS):
        ax = axs[i]
        a = pd.DataFrame({m: d[column(m, lm)] for m in METRICS})
        p, s = a.corr(), a.corr("spearman")
        p.to_csv(OUT / (lm + "_pearson.csv"))
        s.to_csv(OUT / (lm + "_spearman.csv"))
        mat = np.tril(p, -1) + np.triu(s, 1)
        ax.imshow(mat, cmap=palette, vmin=-1, vmax=1)
        for r, c in np.ndindex(mat.shape):
            v = mat[r, c]
            label = f"{v:.2f}".replace("0.", ".").replace("-", "−") if r != c else "–"
            ax.text(
                c,
                r,
                label,
                va="center",
                ha="center",
                fontsize=9.5,
                color="white" if abs(v) > 0.64 else INK,
            )
        ax.set_xticks(range(8), list(a))
        ax.set_yticks(range(8), list(a))
        ax.set_title(MODEL_LABELS[i], pad=8)
        ax.axvline(2.5, c="white")
        ax.axhline(2.5, c="white")
        # Released multi-token match scores are sums, not word probabilities.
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
    pd.DataFrame(rows, columns=["lm", "metric", "n", "zeros", "r", "rho"]).to_csv(
        OUT / "sampling_check.csv", index=False
    )
    finish(fig, "correlations")


def stability(d):
    rows = []
    for lm in MODELS:
        for k in "IDLV":
            for length in [5, 10, 15] if k in "LV" else [5]:
                y = d[column(k, lm, 512, length)]
                for n in [4, 8, 16, 32, 64, 128, 256]:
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
    a.to_csv(OUT / "agreement.csv", index=False)
    timing = pd.read_csv(
        DATA.parent / "analysis/emnlp2024/runtime_results/runtime-means.csv"
    )
    timing = timing[timing.metric.isin([METRICS[k] for k in "IDLV"])].copy()
    timing.metric = timing.metric.map({v: k for k, v in METRICS.items()})
    timing.to_csv(OUT / "timing.csv", index=False)
    fig, axs = plt.subplots(3, 4, figsize=(8.65, 4.75))
    fig.subplots_adjust(hspace=0.45, wspace=0.26, bottom=0.18)
    for j, k in enumerate("IDLV"):
        for i, ax in enumerate(axs[:, j]):
            ax.grid(axis="y")
            ax.set_xscale("log", base=2)
            ax.set_xticks(
                [4, 16, 64, 512] if i == 2 else [4, 16, 64, 256],
                [4, 16, 64, 512] if i == 2 else [4, 16, 64, 256],
            )
            ax.tick_params(labelsize=9.5)
            ax.set_yticks([0, 0.25, 0.50] if i == 2 else [0.25, 0.5, 0.75, 1])
            ax.set_ylim((-0.025, 0.56) if i == 2 else (0.20, 1.04))
            if not i:
                ax.set_title(NAMES[k], fontsize=10.25, pad=7)
            if j:
                ax.tick_params(labelleft=False)
            else:
                ax.set_ylabel(
                    ["GPT-2  $r$", "GPT-Neo  $r$", "Time (s)"][i], fontsize=10
                )
            for t, length in enumerate([5, 10, 15]):
                if i == 2:
                    b = timing[(timing.metric == k) & (timing.max_tokens == length)]
                    x, y = b.n_samples, b.runtime
                else:
                    b = a[(a.metric == k) & (a.length == length) & (a.lm == MODELS[i])]
                    x, y = b.n, b.r
                if len(x):
                    order = np.argsort(x.to_numpy())
                    ax.plot(
                        x.iloc[order],
                        y.iloc[order],
                        lw=1.15,
                        marker=MARKS[t],
                        ms=3.4,
                        c=COLORS[t],
                    )
    fig.text(
        0.5, 0.065, "Number of sampled continuations ($N$)", ha="center", fontsize=11
    )
    legend(fig, ["5 tokens", "10 tokens", "15 tokens"], 3)
    finish(fig, "sampling")


if __name__ == "__main__":
    a = pd.read_csv(OUT / "contrasts.csv")
    for kind in ["responsive", "replace", "anticipatory", "add"]:
        forest(a, kind)
    judgement(a)
    frequency(a)
    frequency(a, erp=True)
    reduced = pd.read_csv(OUT / "no_frequency/vs_surprisal.csv")
    versus_surprisal(reduced, "vs_erp_no_frequency", ERP, ERP, 3, 1000)
    vs = pd.read_csv(OUT / "vs_surprisal.csv")
    versus_surprisal(vs, "vs_reading", RT, RT_LABELS, 4, 1000)
    versus_surprisal(vs, "vs_erp", ERP, ERP, 3, 1000)
    versus_surprisal(
        vs,
        "vs_judgements",
        [CLOZE[0], "rating_mean", CLOZE[1]],
        ["Cloze probability", "Predictability rating", "Cloze entropy"],
        3,
        1,
    )
    gam = pd.read_csv(OUT / "gam/contrasts.csv")
    frequency(gam, gam=True)
    frequency(gam, erp=True, gam=True)
    for with_freq in (True, False):
        suffix = "" if with_freq else "_no_frequency"
        sub = gam[(gam.reference == "S") & (gam.frequency == with_freq)]
        versus_surprisal(sub, "gam_vs_reading" + suffix, RT, RT_LABELS, 4, 1000)
        versus_surprisal(sub, "gam_vs_erp" + suffix, ERP, ERP, 3, 1000)
    d = stimuli()
    scatter(d)
    correlations(d)
    stability(d)
