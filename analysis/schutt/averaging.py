"""Compare two scoring targets on the same predictions from the original CV cycles."""

import numpy as np
import pandas as pd
from fit import GROUPS, ORIG, OUT, SEED, inputs, partition


def compare(group, checkpoint=None):
    """Average within a held-out participant group at each word, weighting by trial count."""
    _, models, _, sent, _, stats, count, readers = inputs(group)
    r, s = stats.shape[0], sent.max() + 1
    rng = np.random.default_rng([SEED, list(GROUPS).index(group), 0, 0])
    with np.load(checkpoint or OUT / (group + ".npz")) as z:
        trial = z["original"]
        if checkpoint is not None:
            names = list(z["models"])
            models = {m: cols for m, cols in models.items() if "full:" + m in names}
            trial = trial[:, [names.index("full:" + m) for m in models]]
        else:
            assert list(z["models"]) == list(models)
        assert len(trial) == ORIG
    labels = GROUPS[group]
    n = len(labels)
    total = stats.sum((0, 1))
    tss = total[1 + n :] - total[1 : 1 + n] ** 2 / count
    components = []
    cell_counts = []
    for _ in range(ORIG):
        p = partition(np.ones(r, int), readers, rng)
        # Advance through the same sentence split as fit.py. All responses
        # to a given word share its sentence fold, so no finer split is needed.
        partition(np.ones(s, int), [np.arange(s)], rng)
        summary = np.einsum("kr,rwj->kwj", p, stats)
        sizes = summary[:, :, 0]
        sums = summary[:, :, 1 : n + 1][sizes > 0]
        weights = sizes[sizes > 0]
        means = sums / weights[:, None]
        assert weights.sum() == count
        cell_counts.append(len(weights))
        between = (weights[:, None] * (means - total[1 : 1 + n] / count) ** 2).sum(0)
        within = summary[:, :, n + 1 :].sum((0, 1)) - (sums * means).sum(0)
        np.testing.assert_allclose(between + within, tss)
        components.append((between, within))
    # Within-cell variation is identical for every regression because the
    # prediction is constant within each participant-group x word cell.
    between, within = np.stack(components, axis=1)
    trial_rss = (1 - trial) * tss
    mean_rss = trial_rss - within[:, None, :]
    means = 1 - mean_rss / between[:, None, :]
    np.testing.assert_allclose(means, trial * (tss / between)[:, None, :], atol=1e-12)
    for j, outcome in enumerate(labels):
        for i, model in enumerate(models):
            if model == "B":
                continue
            lm, term = model.split(":")
            yield {
                "outcome": outcome,
                "lm": lm,
                "model": term,
                "trials": count,
                "mean_group_size": count / np.mean(cell_counts),
                "trial_delta": (trial[:, i, j] - trial[:, 0, j]).mean(),
                "mean_delta": (means[:, i, j] - means[:, 0, j]).mean(),
                "trial_r2": trial[:, i, j].mean(),
                "mean_r2": means[:, i, j].mean(),
                "mean_tss_fraction": (between[:, j] / tss[j]).mean(),
            }


if __name__ == "__main__":
    d = pd.DataFrame(
        row for group in ["rating", "erp", "eye", "spr"] for row in compare(group)
    )
    published = pd.read_csv(OUT / "contrasts.csv")
    primary = published[(published.reference == "B") & (published.group != "cloze")]
    matched = primary.merge(d, on=["lm", "outcome", "model"], validate="one_to_one")
    assert len(matched) == len(primary)
    np.testing.assert_allclose(matched.delta, matched.trial_delta, atol=1e-14)
    d.to_csv(OUT / "averaging.csv", index=False)
