"""Independently recover the ERP and UCL item means with the REPLICA study."""

from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZipFile

import pandas as pd
from data import DATA, ERP, KEY
from fit import design
from predictors import corrected_stimuli
from replica.studies.giulianelli2024generalized.reanalysis.data import (
    SOURCES,
    recover_erp,
    recover_observations,
)


def check():
    aligned = corrected_stimuli()
    checks = []
    usable = aligned.loc[design(aligned, False)[2], KEY]

    with ZipFile(DATA / "frank/ucl.zip") as z:

        def read(filename):
            return pd.read_csv(
                z.open(filename),
                sep="\t",
                encoding="cp1252",
                keep_default_na=False,
                na_values=["NaN"],
                quoting=3,
            )

        sentences = read("stimuli.txt")
        sentences.sentence = sentences.sentence.str.strip()
        for response, (_, filename, _) in SOURCES.items():
            raw = read(filename)
            raw.word = raw.word.str.strip()
            frame, receipt = recover_observations(aligned, sentences, raw, response, [])
            print(response, receipt, flush=True)
            checks.append(receipt)
    with TemporaryDirectory() as temp, ZipFile(DATA / "frank/erp.zip") as z:
        mat = Path(z.extract("stimuli_erp.mat", temp))
        for response in ERP:
            # Preserve exactly the artifacts excluded in the Aligned data.
            frame, receipt = recover_erp(aligned, mat, response, [], apply_reject=False)
            used = frame.merge(usable, on=KEY, how="inner", validate="many_to_one")
            receipt["usable_responses"] = int(used.response.notna().sum())
            assert receipt["usable_responses"] == 31591, receipt
            print(response, receipt, flush=True)
            checks.append(receipt)
    pd.DataFrame(checks).to_csv(
        Path(__file__).parent / "results/replica_inputs.csv", index=False
    )


if __name__ == "__main__":
    check()
