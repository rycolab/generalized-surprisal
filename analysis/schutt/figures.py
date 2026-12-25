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
    "Q": "Expected probability",
    "D": "Expected token IV",
    "L": "Sequence entropy",
    "V": "Expected sequence IV",
}
mpl.rcParams.update(
    {
        "font.size": 9,
        "font.family": "DejaVu Sans",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.spines.left": False,
        "axes.spines.bottom": False,
        "axes.titlesize": 10,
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
        pad_inches=0.035,
        metadata={"CreationDate": None},
    )
    plt.close(fig)


def interval(ax, row, y, i, scale=1):
    ax.plot([row.lo * scale, row.hi * scale], [y, y], color=COLORS[i], lw=1.15)
    ax.plot(
        row.delta * scale, y, MARKS[i], color=COLORS[i], ms=4.2, mec="white", mew=0.4
    )


def legend(fig, labels, cols):
    handles = [
        Line2D([], [], color=COLORS[i], marker=MARKS[i], ms=4, lw=1)
        for i in range(len(labels))
    ]
    fig.legend(
        handles,
        labels,
        ncol=cols,
        loc="lower center",
        bbox_to_anchor=(0.5, -0.015),
        handletextpad=0.5,
        columnspacing=1.3,
        handlelength=1.45,
        fontsize=8.5,
    )


def forest(d, kind):
    keys, ref = {
        "responsive": ("SPI", "B"),
        "replace": ("QDLV", "SH"),
        "anticipatory": ("HQDLV", "B"),
        "add": ("HQDLV", "S"),
    }[kind]
    height = 4.65 if len(keys) == 3 else 5.75
    fig, axs = plt.subplots(2, 2, figsize=(8.25, height))
    fig.subplots_adjust(
        wspace=0.46, hspace=0.36, bottom=0.135 if len(keys) > 3 else 0.115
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
                        i,
                        1000,
                    )
            ax.set_ylim(len(ys) - 0.5, -0.5)
            ax.set_yticks(range(len(ys)), ERP if r == 0 else RT_LABELS)
            if r == 0:
                ax.set_title(MODEL_LABELS[c], pad=7)
            else:
                ax.set_xlabel(r"$10^3[4,16,64,512]\Delta R^2$", labelpad=2)
    legend(
        fig,
        [NAMES[k] for k in keys],
        3 if len(keys) == 3 else (2 if len(keys) == 4 else 3),
    )
    finish(fig, kind)


def judgement(d):
    fig, axs = plt.subplots(1, 3, figsize=(9.3, 2.35))
    fig.subplots_adjust(wspace=0.22, bottom=0.26)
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
    legend(fig, MODEL_LABELS, 2)
    finish(fig, "judgements")


def scatter(d):
    fig, axs = plt.subplots(2, 4, figsize=(8.1, 3.65))
    fig.subplots_adjust(wspace=0.27, hspace=0.37)
    rows = []
    for i, lm in enumerate(MODELS):
        for j, k in enumerate("PS"):
            x = d[column(k, lm)]
            for r, outcome in enumerate([CLOZE[0], "rating_mean"]):
                y = d[outcome]
                ax = axs[r, 2 * i + j]
                b, a = np.polyfit(x, y, 1)
                ax.scatter(
                    x, y, s=3, alpha=0.25, lw=0, color=COLORS[i], rasterized=True
                )
                xs = np.array([x.min(), x.max()])
                ax.plot(xs, b * xs + a, c=INK, lw=1.25)
                ax.set_ylim((-0.03, 1) if not r else (0.85, 5.2))
                ax.grid(axis="y")
                ax.set_title(f"$r={x.corr(y):.2f}$", weight="normal", pad=3, fontsize=9)
                if not r:
                    ax.text(
                        0.5,
                        1.24,
                        MODEL_LABELS[i],
                        transform=ax.transAxes,
                        ha="center",
                        weight="bold",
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
                fontsize=8,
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
    fig, axs = plt.subplots(3, 4, figsize=(8.65, 4.55))
    fig.subplots_adjust(hspace=0.42, wspace=0.24, bottom=0.20)
    for j, k in enumerate("IDLV"):
        for i, ax in enumerate(axs[:, j]):
            ax.grid(axis="y")
            ax.set_xscale("log", base=2)
            ax.set_xticks(
                [4, 16, 64, 512] if i == 2 else [4, 16, 64, 256],
                [4, 16, 64, 512] if i == 2 else [4, 16, 64, 256],
            )
            ax.tick_params(labelsize=8)
            ax.set_ylim((-0.02, 0.65) if i == 2 else (0.2, 1.025))
            if not i:
                ax.set_title(NAMES[k], fontsize=9, pad=7)
            if j:
                ax.tick_params(labelleft=False)
            else:
                ax.set_ylabel(["GPT-2  $r$", "GPT-Neo  $r$", "Time (s)"][i], fontsize=9)
            for t, length in enumerate([5, 10, 15]):
                if i == 2:
                    b = timing[(timing.metric == k) & (timing.max_tokens == length)]
                    x, y = b.n_samples, b.runtime
                else:
                    b = a[(a.metric == k) & (a.length == length) & (a.lm == MODELS[i])]
                    x, y = b.n, b.r
                ax.plot(x, y, lw=1.15, marker=MARKS[t], ms=3, c=COLORS[t])
    fig.text(0.5, 0.093, "Number of sampled continuations", ha="center")
    legend(fig, ["5 tokens", "10 tokens", "15 tokens"], 3)
    finish(fig, "sampling")


if __name__ == "__main__":
    a = pd.read_csv(OUT / "contrasts.csv")
    for kind in ["responsive", "replace", "anticipatory", "add"]:
        forest(a, kind)
    judgement(a)
    d = stimuli()
    scatter(d)
    correlations(d)
    stability(d)
