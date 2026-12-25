"""Produce manuscript figures, comparison tables and the averaging diagnostic."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import plots
import tables
from averaging import compare
from predictors import corrected_stimuli

ROOT = Path(__file__).resolve().parent


def average(out):
    rows = pd.DataFrame(
        row
        for group in ("rating", "eye", "spr", "erp")
        for row in compare(group, ROOT / "work" / (group + "_obs.npz"))
    )
    a = pd.read_csv(out / "contrasts.csv")
    cols = ["lm", "outcome", "model"]
    primary = a[(a.reference == "B") & (a.group != "cloze")]
    match = primary.merge(rows, on=cols, validate="one_to_one")
    assert len(match) == len(primary)
    np.testing.assert_allclose(match.delta, match.trial_delta, atol=1e-13)
    rows.to_csv(out / "averaging.csv", index=False)


def export(out, dest):
    d = pd.read_csv(out / "contrasts.csv")
    assert len(d) == 442
    plots.render(out, dest / "figures", d, corrected_stimuli())
    text = "\n".join(tables.render(d)) + "\n"
    text = text.replace(
        "analysis/schutt/tables.py", "analysis/schutt/gamm/export.py"
    ).replace("analysis/schutt/results/", "analysis/schutt/gamm/results/")
    (dest / "comparisons.tex").write_text(text)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--folder", type=Path, default=ROOT / "results")
    p.add_argument("--destination", type=Path, default=ROOT)
    p.add_argument("--averages", action="store_true")
    args = p.parse_args()
    if args.averages:
        average(args.folder)
    export(args.folder, args.destination)
