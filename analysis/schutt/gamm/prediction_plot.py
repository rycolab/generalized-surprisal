"""Compute the scatterplot overlays from out-of-fold population predictions."""

from pathlib import Path

import numpy as np
import pandas as pd
from data import CLOZE, MODELS, column

from mixed import cycle, prepare, sample
from predictors import corrected_stimuli

OUT = Path(__file__).resolve().parent / "results"


def item_predictions(group, scores):
    """Replay the fitted folds. Verify R² on the original analysis unit before averaging."""
    x, _, mask, types, sent, _, _, names, _, _, keep, _, _ = prepare(group)
    outcome = CLOZE[0] if group == "cloze" else "rating_mean"
    keys = [(lm, term) for lm in MODELS for term in ("S", "P")]
    which = [names.index(f"full:{lm}:{term}") for lm, term in keys]
    plans = sample(group, 0, 0)
    predictions = []
    scores_by_cycle = []
    for _ in range(32):
        plan = next(plans)
        pairs, folds, responses = plan
        score, beta, _ = cycle(group, plan, diagnostics=True)
        observed = responses[0][:, :, 0]
        # All readers of the same word in the same test fold get the same prediction.
        total = np.zeros((len(keys), len(sent)))
        count = np.zeros(len(sent))
        loss = np.zeros(len(keys))
        for i, (_, test) in enumerate(pairs):
            valid = mask[types].astype(bool) & (test[:, None] > 0)
            for j, fold in enumerate(folds):
                words = fold[sent] > 0
                pred = np.einsum(
                    "mp,wp->mw", beta[i * len(folds) + j, which, 0], x[words]
                )
                assert np.isfinite(pred).all()
                weight = valid[:, words].sum(axis=0)
                total[:, words] += pred * weight
                count[words] += weight
                if group == "rating":
                    readers, positions = np.nonzero(valid[:, words])
                    target = observed[:, words][readers, positions]
                    loss += ((pred[:, positions] - target) ** 2).sum(axis=1)
        np.testing.assert_array_equal(count, mask[types].sum(axis=0))
        predictions.append(total / count)
        if group == "cloze":
            target = observed.sum(axis=0) / count
            loss = ((predictions[-1] - target) ** 2).sum(axis=1)
        else:
            target = observed[mask[types].astype(bool)]
        r2 = 1 - loss / ((target - target.mean()) ** 2).sum()
        np.testing.assert_allclose(r2, score[which, 0], rtol=0, atol=1e-10)
        scores_by_cycle.append(r2)

    stimuli = corrected_stimuli().loc[keep]
    mean_pred = np.mean(predictions, axis=0)
    mean_score = np.mean(scores_by_cycle, axis=0)
    np.testing.assert_allclose(
        observed.sum(axis=0) / count, stimuli[outcome], atol=1e-7
    )
    for i, (lm, term) in enumerate(keys):
        row = scores.loc[(lm, outcome, term, "B")]
        np.testing.assert_allclose(mean_score[i], row.r2, rtol=0, atol=1e-10)
        assert len(stimuli) == row.words
        predictor = stimuli[column(term, lm)].to_numpy()
        # Binning is for display only. Each position contributes once per panel.
        order = np.argsort(predictor, kind="stable")
        for b, ix in enumerate(np.array_split(order, 20)):
            yield {
                "lm": lm,
                "model": term,
                "outcome": outcome,
                "bin": b,
                "items": len(ix),
                "predictor": predictor[ix].mean(),
                "observed": stimuli[outcome].iloc[ix].mean(),
                "predicted": mean_pred[i, ix].mean(),
            }


if __name__ == "__main__":
    scores = pd.read_csv(OUT / "contrasts.csv").set_index(
        ["lm", "outcome", "model", "reference"]
    )
    table = pd.DataFrame(
        row for group in ("cloze", "rating") for row in item_predictions(group, scores)
    )
    table.to_csv(OUT / "prediction_plot.csv", index=False)
