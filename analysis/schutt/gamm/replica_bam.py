"""Independent mgcv check of held-out population prediction on one split."""

import argparse
from pathlib import Path
from time import monotonic

import numpy as np
import pandas as pd
from data import cloze_stats
from fit import GROUPS
from replica.analysis.models.additive.gam import RGamModel

from mixed import ROOT, prepare, sample


def check(g, folder):
    x, z, mask, types, sent, f, a, names, readers, resp, keep, y, count = prepare(g)
    pairs, folds, responses = next(sample(g, 0, 0))
    # Use the first crossed test cell. Predict once per distinct held-out word.
    tr, te = pairs[0]
    fs = folds[0]
    train = tr[:, None] * (1 - fs[sent])[None, :] * mask[types]
    test = te[:, None] * fs[sent][None, :] * mask[types]
    person, w = np.nonzero(train)
    subject, word = np.nonzero(test)
    if resp is None:
        truth = cloze_stats(y, te)[keep]
        word = np.flatnonzero(fs[sent])
        actual = truth[word]
    else:
        actual = resp[subject, word]
    tx, inv = np.unique(word, return_inverse=True)
    rows = []
    for j, outcome in enumerate(GROUPS[g]):
        target = responses[0][person, w, j]
        terms = ["B", "S", "L"]
        if outcome == "entropy":
            terms = ["B", "H", "Q", "L"]
        elif g in ("cloze", "rating"):
            terms = ["B", "S", "P", "I"]
        elif outcome in ["N400", "LAN"]:
            terms += ["P", "I"]
        for term in terms:
            tick = monotonic()
            name = "full:" + ("B" if term == "B" else "gpt2_small:" + term)
            index = names.index(name)
            # Take one raw standardized covariate for each 4-column spline.
            col = f[index][f[index] > 0][::4]
            focal = [list(col).index(a[-1, k]) for k in a[index] if k > 0]
            train_x = np.column_stack([x[w][:, col], person, sent[w]])
            test_x = np.column_stack(
                [x[tx][:, col], np.full(len(tx), len(types)), sent[tx]]
            )
            model = RGamModel(
                use_bam=True,
                discrete=True,
                method="fREML",
                smooth_all=True,
                smooth_k=5,
                re_subject_intercept=True,
                re_subject_slope_cols=focal,
                re_item_intercept=True,
                re_item_slope_cols=focal,
                re_predict="exclude",
            )
            pred, sigma = model.fit_predict_with_sigma(target, train_x, test_x)
            assert np.isfinite(pred).all() and np.isfinite(sigma)
            rss = np.sum((actual[:, j] - pred[inv]) ** 2)
            score = 1 - rss / np.sum((actual[:, j] - actual[:, j].mean()) ** 2)
            rows.append(
                dict(
                    group=g,
                    outcome=outcome,
                    spec=name,
                    train=len(w),
                    test=len(word),
                    r2=score,
                    sigma=sigma,
                )
            )
            print(
                g,
                outcome,
                name,
                round(score, 6),
                round(monotonic() - tick, 1),
                flush=True,
            )
    folder.mkdir(exist_ok=True, parents=True)
    pd.DataFrame(rows).to_csv(folder / (g + ".csv"), index=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("groups", nargs="+")
    p.add_argument("--folder", type=Path, default=ROOT / "work" / "bam")
    a = p.parse_args()
    for g in a.groups:
        check(g, a.folder)
