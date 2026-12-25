"""Recover trial matrices from the releases. Never export participant IDs."""

import os
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd
from scipy.io import loadmat

ROOT = Path(__file__).resolve().parent
DATA = ROOT.parents[1] / "data"
NORM = Path(
    os.environ.get("PREDICTION_RESOURCE", DATA.parent.parent / "prediction-resource")
)
ERP = ["ELAN", "LAN", "N400", "EPNP", "P600", "PNP"]
EYE = ["RTfirstfix", "RTfirstpass", "RTrightbound"]
SPR = "self_paced_reading_time"
CLOZE = ["cloze_p_smoothed", "entropy"]
KEY = ["sent_id", "context_length"]
MODELS = ["gpt2_small", "neo_125m"]
METRICS = dict(
    S="surprisal",
    P="prob",
    I="decontextualised",
    H="entropy",
    Q="expected_prob",
    D="expected_decontextualised",
    L="sequence_entropy",
    V="expected_seq_decontextualised",
)


def column(name, lm, n=512, length=5):
    suffix = "" if name in "SPHQ" else f"_{n}_{length}_1_0"
    return f"{METRICS[name]}_{lm}{suffix}"


def stimuli():
    """Read the v2 estimates and rebuild spillover columns using sentence positions."""
    a = pd.read_csv(DATA / "psyling/aligned.csv", keep_default_na=False)
    d = pd.read_csv(
        DATA / "psyling/aligned_with_estimates_v2.csv",
        keep_default_na=False,
        na_values=[""],
    )
    text = pd.read_csv(DATA / "texts/devarda/aligned_texts.csv").set_index("id").text
    a = a[~a.word.str.contains("[.,']")].reset_index(drop=True)
    assert len(a) == len(d) == 1487 and not a.duplicated(KEY).any()
    assert a[KEY + ["sentence", "word"]].equals(d[KEY + ["sentence", "word"]])
    assert all(
        text[r.sent_id].split()[r.context_length] == r.word for r in d.itertuples()
    )
    d["item_id"] = a.item_id
    d["single"] = (a.is_multitoken_GPT2 == 0) & (a.is_multitoken_GPTNeo_125M == 0)
    assert (d.length == d.word.str.len()).all()
    for lm in MODELS:
        assert np.allclose(-np.log2(d[column("P", lm)]), d[column("S", lm)], atol=1e-4)
    # Only score RTs with two true, usable predecessors. In the original
    # second-word rows, index -1 refers to the final word in the file.
    lookup = d.set_index(KEY)
    for lag in (1, 2):
        idx = pd.MultiIndex.from_arrays([d.sent_id, d.context_length - lag])
        prev = lookup.reindex(idx)
        for k in ["Subtlex_log10", "length"] + [
            column(m, lm) for lm in MODELS for m in METRICS
        ]:
            d[k + "_prev" * lag] = prev[k].to_numpy()
    return d


def check(d, cols, trials):
    """Require exact item alignment and agreement with the published aggregates."""
    assert trials.shape[0] == len(d) and trials.shape[2] == len(cols)
    np.testing.assert_allclose(
        np.nanmean(trials, axis=1), d[cols], atol=1e-8, rtol=1e-8
    )
    return trials


def erp(d):
    with ZipFile(DATA / "frank/erp.zip") as z:
        m = loadmat(z.open("stimuli_erp.mat"), squeeze_me=True)
    eeg = {}
    for words, amps, bad in zip(m["sentences"], m["ERP"], m["artefact"]):
        amps[bad.astype(bool)] = np.nan
        eeg[" ".join(words)] = amps
    return check(
        d, ERP, np.stack([eeg[r.sentence][r.context_length] for r in d.itertuples()])
    )


def reading(d, eye):
    name, cols = ("eyetracking", EYE) if eye else ("selfpacedreading", [SPR])
    with ZipFile(DATA / "frank/ucl.zip") as z:

        def read(name):
            return pd.read_csv(
                z.open(name + ".txt"),
                sep="\t",
                encoding="cp1252",
                keep_default_na=False,
                na_values=["NaN"],
                quoting=3,
            )

        s = read("stimuli").set_index("sent_nr").sentence.str.strip()
        a = read(name + ".RT").rename(columns={"RT": SPR})
    a["sentence"] = a.sent_nr.map(s)
    a["context_length"] = a.word_pos - 1
    a.word = a.word.str.strip()
    keys = ["sentence", "context_length", "word"]
    a = a.merge(d[keys].assign(i=np.arange(len(d))), on=keys, validate="many_to_one")
    assert not a.duplicated(["i", "subj_nr"]).any()
    p = pd.factorize(a.subj_nr, sort=True)[0]
    y = np.full((len(d), p.max() + 1, len(cols)), np.nan)
    y[a.i, p] = a[cols]
    assert np.nanmin(y) >= 0
    return check(d, cols, y)


# Comprehension key, exclusion and spelling logs from de Varda et al.
ANSWERS = [
    "get off the ground suddenly",
    "will not wait happily",
    "child that is determined to do what it wants",
    "small dogs with long ears",
    "stuck through with a sharp instrument",
    "an integrated human-machine system",
    "at its peak of success",
    "the faint color of her skin",
    "sliding box",
    "worried and puzzled",
]


def norms(d, cloze):
    items = pd.read_csv(NORM / "item-set.csv", keep_default_na=False)
    blocks = []
    for num in range(1, 9):
        task = f"cp/list{num}.xls" if cloze else f"ratings/list{num}.xlsx"
        sheet = pd.read_excel(NORM / task)
        g = items[items["list"] == num]
        assert (
            sheet.iloc[0, 28:].str.split(" - ", n=1).str[0].str.strip().to_numpy()
            == g.sentence.str.strip().to_numpy()
        ).all()
        bad = sheet.iloc[1:, 18:28].eq(ANSWERS).sum(axis=1) < 8
        rows = sheet.iloc[1:].loc[~bad]
        resp = rows.iloc[:, 28:].copy()
        if cloze:
            resp = resp.map(
                lambda w: (
                    w.split(" ")[0].lower().replace("’", "'")
                    if isinstance(w, str)
                    else w
                )
            )
            for e in pd.read_csv(
                NORM / f"logs/logs{num}.csv", keep_default_na=False
            ).itertuples():
                assert resp.at[e.idx, e.Q_num] == e.word
                resp.at[e.idx, e.Q_num] = e.corrected
        else:
            resp = resp.replace("2 - Very much", "5") if num == 5 else resp
            resp = resp.astype(str).apply(lambda x: x.str[0].astype(int))
        loc = d.item_id.isin(g.item_id).to_numpy().nonzero()[0]
        take = pd.Index(g.item_id).get_indexer(d.item_id.iloc[loc])
        vals = resp.to_numpy().T[take]
        if cloze:
            # Encode each item's alternatives as contiguous integers.
            codes = np.empty(vals.shape, int)
            target = np.empty(len(loc), int)
            for i, (row, w) in enumerate(zip(vals, d.word.iloc[loc])):
                labels, types = pd.factorize(row, use_na_sentinel=False)
                codes[i] = labels
                target[i] = list(types).index(w) if w in types else -1
            vals = (codes, target)
        blocks.append((loc, vals, len(rows)))
    strata = np.repeat(np.arange(8), [n for _, _, n in blocks])
    if cloze:
        y = cloze_stats(blocks, np.ones(len(strata), int))
        check(d, CLOZE, y[:, None, :])
        return blocks, strata
    y = np.full((len(d), len(strata), 1), np.nan)
    for j, (loc, vals, _) in enumerate(blocks):
        y[np.ix_(loc, np.where(strata == j)[0], [0])] = vals[..., None]
    return check(d, ["rating_mean"], y), strata


def cloze_stats(blocks, weights):
    """Recompute add-one probability and entropy, including one unknown type."""
    y = np.empty((sum(len(loc) for loc, _, _ in blocks), 2))
    start = 0
    for loc, (codes, target), n in blocks:
        w = weights[start : start + n]
        start += n
        offsets = np.arange(len(loc))[:, None] * n
        counts = np.bincount(
            (offsets + codes).ravel(), np.tile(w, len(loc)), minlength=n * len(loc)
        ).reshape(len(loc), n)
        total = w.sum() + 1 + (counts > 0).sum(axis=1)
        y[loc, 0] = (1 + ((codes == target[:, None]) * w).sum(axis=1)) / total
        y[loc, 1] = (
            np.log(total) - ((counts + 1) * np.log1p(counts)).sum(axis=1) / total
        )
    return y


if __name__ == "__main__":
    d = stimuli()
    print("targets", len(d), "single-token", d.single.sum())
    for name, get in [
        ("ERP", erp),
        ("eye", lambda d: reading(d, True)),
        ("SPR", lambda d: reading(d, False)),
        ("rating", lambda d: norms(d, False)[0]),
        ("cloze", lambda d: norms(d, True)[1]),
    ]:
        y = get(d)
        print(name, y.shape, np.isfinite(y).sum(), flush=True)
