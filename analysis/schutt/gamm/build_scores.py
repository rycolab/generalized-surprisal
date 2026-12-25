"""Convert full-vocabulary rollouts to REPLICA entropy estimates by context."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from data import DATA, KEY, MODELS, column
from replica.feature.entropy.utils import _renyi_entropy_bits_from_log_p_nats
from replica.studies.giulianelli2024generalized import estimator_agreement as agreement

ROOT = Path(__file__).resolve().parent


def build(directory, dest, store):
    def read(name):
        return pd.read_csv(
            DATA / ("psyling/aligned_with_estimates" + name + ".csv"),
            keep_default_na=False,
        )

    d = read("_v2")
    old = read("").set_index(KEY).loc[pd.MultiIndex.from_frame(d[KEY])]
    out = d[KEY].copy()
    assert len(out) == 1487 and not out.duplicated().any()
    ref = pd.read_csv(store)
    assert ref[KEY].equals(out)
    audit = []
    for lm in MODELS:
        files = sorted(directory.glob(lm + "_[0-9][0-9][0-9][0-9].npz"))
        arrays = []
        for file in files:
            with np.load(file) as z:
                arrays.append((z["items"], z["scores"], z["counts"]))
        items, scores, counts = map(np.concatenate, zip(*arrays))
        np.testing.assert_array_equal(items[:, :2], d[KEY])
        np.testing.assert_allclose(items[:, 2], d[column("H", lm)], rtol=0, atol=0.001)
        assert scores.shape[:2] == (1487, 512) and scores.shape[2] in [5, 15]
        assert np.isfinite(scores).all() and (np.diff(scores, axis=2) >= 0).all()
        for length in range(5, scores.shape[2] + 1, 5):
            # Natural-log path probabilities, one row per target.
            logp = -scores[:, :, length - 1].astype(np.float64) * np.log(2)
            for n in (4, 8, 16, 32, 64, 128, 256, 512):
                k = column("L", lm, n, length)
                out[k] = [
                    _renyi_entropy_bits_from_log_p_nats(row[:n], 1.0) for row in logp
                ]
                np.testing.assert_allclose(
                    out[k],
                    scores[:, :n, length - 1].mean(1, dtype=np.float64),
                    atol=1e-10,
                )
            fixed = out[k].to_numpy()
            scores_by_version = {
                agreement.RELEASED: old[k].to_numpy(dtype=float),
                agreement.AUTHORS_20260826: d[k].to_numpy(dtype=float),
                "fixed_length": fixed,
            }
            if lm == "gpt2_small" and length == 5:
                scores_by_version[agreement.REPLICA_CORRECTED] = ref.L.to_numpy()
                assert (
                    fixed.shape == ref.L.shape
                    and np.corrcoef(fixed, ref.L)[0, 1] > 0.97
                )
                out[k] = ref.L
                for lag in [1, 2]:
                    idx = pd.MultiIndex.from_arrays(
                        [out.sent_id, out.context_length - lag]
                    )
                    prev = out.set_index(KEY)[k].reindex(idx).to_numpy()
                    valid = np.isfinite(prev)
                    np.testing.assert_allclose(
                        prev[valid], ref["L" + "_prev" * lag][valid]
                    )
            table = agreement.agreement_table(scores_by_version)
            print(lm, length, table.tail(1).to_string(index=False), flush=True)
            audit.append(table.assign(lm=lm, length=length))
    out.to_csv(dest, index=False)
    pd.concat(audit, ignore_index=True).to_csv(
        dest.with_name("estimator_agreement.csv"), index=False
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    parser.add_argument("--dest", type=Path, default=ROOT / "sequence_entropy.csv")
    parser.add_argument("--store", type=Path, default=Path("replica-store.csv"))
    args = parser.parse_args()
    build(args.directory, args.dest, args.store)
