"""Match the original paper's highlighted comparisons to the revised tests.

Supply the original manuscript's figures/emnlp2024 folder to regenerate.
No old p-values are inferred from bar widths. Shading codes the decisions.
"""

import argparse
from pathlib import Path

import pandas as pd
from data import CLOZE, ERP, EYE, MODELS, SPR

RESULTS = Path(__file__).resolve().parent / "results"
FILLS = {
    "0.298 0.447 0.69": "dark blue",
    "0.513 0.613 0.776": "medium blue",
    "0.727 0.778 0.863": "light blue",
    "0.941 0.944 0.949": "gray",
}
PANELS = [
    ("responsive_against_baseline", "SPI", "B"),
    ("anticipatory_against_baseline", "HQDVL", "B"),
    ("against_entropy", "QDVL", "SH"),
]


def bar_colors(path):
    """Read the filled bar rectangles in plotting order, excluding legend swatches."""
    lines = path.read_text().splitlines()
    color = None
    for i, line in enumerate(lines):
        if line.endswith("setrgbcolor"):
            color = FILLS.get(line.split(" setrgbcolor")[0])
        elif line.endswith("setgray"):
            color = None
        elif (
            color
            and line.endswith("rectclip")
            and lines[i + 5 : i + 8] == ["cl", "gsave", "fill"]
        ):
            yield color


def highlights(folder):
    outcomes = ERP + EYE + [SPR]
    for lm in MODELS:
        tag = lm.replace("_", "-")
        for panel, keys, ref in PANELS:
            f = f"ols_{panel}_erp_rt_512samples_5tokens_{tag}.eps"
            shades = list(bar_colors(folder / f))
            assert len(shades) == len(outcomes) * len(keys), f
            for i, c in enumerate(shades):
                outcome = outcomes[i // len(keys)]
                model = ("S" if ref == "SH" else "") + keys[i % len(keys)]
                yield lm, outcome, model, ref, f, c, c != "gray"
        # Both original caption pairs explicitly report every bar as significant.
        for y in ["rating_mean"] + CLOZE:
            entropy = y == CLOZE[1]
            stem = "anticipatory_entropy" if entropy else "prob_pred"
            f = f"{stem}_512samples_5tokens_{tag}.eps"
            assert (folder / f).is_file()
            for key in "HQDLV" if entropy else "SPI":
                yield lm, y, key, "B", f, "caption", True


def audit(d):
    keys = ["lm", "outcome", "model", "reference"]
    primary = pd.read_csv(RESULTS / "contrasts.csv")
    a = d.merge(primary, on=keys, validate="one_to_one")
    assert len(d) == len(a) == 262
    a = a[a.original_highlight]
    print(
        a.groupby("group").agg(
            highlighted=("delta", "size"),
            positive=("delta", lambda x: (x > 0).sum()),
            raw=("p", lambda x: (x < 0.05).sum()),
            adjusted=("holm", lambda x: (x < 0.05).sum()),
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--original-figures", type=Path)
    folder = parser.parse_args().original_figures
    dest = RESULTS / "original_highlights.csv"
    if folder:
        d = pd.DataFrame(
            highlights(folder),
            columns=[
                "lm",
                "outcome",
                "model",
                "reference",
                "source",
                "mark",
                "original_highlight",
            ],
        )
        audit(d)
        d.to_csv(dest, index=False)
    else:
        audit(pd.read_csv(dest))
