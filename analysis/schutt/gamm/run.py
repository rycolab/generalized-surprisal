"""Fit all models, saving only fold-level aggregate scores and variance summaries."""

import argparse
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from time import monotonic

import numpy as np

from mixed import ROOT, cycle, prepare, sample

GROUPS = ("cloze", "rating", "panels", "erp", "eye", "spr", "skips")


def chunk(job):
    g, lo, hi, out = job
    x, z, mask, types, sent, f, a, names, readers, resp, keep, raw, count = prepare(g)
    if lo == -1:
        rng = sample(g, 0, 0)
        fits = [cycle(g, next(rng), True) for _ in range(32)]
        o = np.stack([v[0] for v in fits])
        vc = np.stack([v[2] for v in fits])
        np.savez_compressed(
            out / (g + "_obs.npz"),
            original=o,
            components=vc,
            models=names,
            readers=len(types),
            sentences=int(sent.max() + 1),
            observations=count,
            words=len(x),
            strata=list(map(len, readers)),
        )
    else:
        result = []
        for scheme in [1, 2, 3]:
            block = []
            for i in range(lo, hi):
                rng = sample(g, scheme, i)
                try:
                    block.append([cycle(g, next(rng)) for j in range(2)])
                except Exception as err:
                    raise RuntimeError((g, scheme, i)) from err
            result.append(block)
        dest = out / f"{g}_{lo}_{hi}.npy"
        temp = dest.with_suffix(".tmp.npy")
        np.save(temp, result)
        temp.replace(dest)
    return g, lo, hi


def fit(args):
    t = monotonic()
    out = args.folder
    out.mkdir(exist_ok=True, parents=True)
    # A completed chunk can be reused only for the same model and input.
    files = [
        ROOT / k
        for k in (
            "run.py",
            "mixed.py",
            "moment.cpp",
            "predictors.py",
            "sequence_entropy.csv",
        )
    ]
    from data import ROOT as shared

    files += [shared / k for k in ("fit.py", "data.py")]
    fingerprint = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    manifest = out / "manifest.json"
    if manifest.exists():
        if json.loads(manifest.read_text()) != fingerprint:
            raise ValueError("Checkpoint inputs changed. Choose a new --folder.")
    elif any(out.glob("*.np*")):
        raise ValueError("Unidentified checkpoints. Choose a new --folder.")
    else:
        manifest.write_text(json.dumps(fingerprint, indent=2, sort_keys=True))
    sizes = {g: 0 for g in args.groups}
    tasks = []
    for g in args.groups:
        if not (out / (g + "_obs.npz")).exists():
            tasks.append((g, -1, 0, out))
    for lo in range(0, args.draws, 10):
        hi = min(lo + 10, args.draws)
        for g in args.groups:
            if not (out / f"{g}_{lo}_{hi}.npy").exists():
                tasks.append((g, lo, hi, out))
            else:
                sizes[g] += hi - lo
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        fs = [pool.submit(chunk, j) for j in tasks]
        for fut in as_completed(fs):
            g, lo, hi = fut.result()
            if lo >= 0:
                sizes[g] += hi - lo
            if lo == -1 or sizes[g] % 50 == 0:
                print(round(monotonic() - t), g, lo, sizes, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--draws", type=int, default=1000)
    p.add_argument("--jobs", type=int, default=12)
    p.add_argument("--groups", nargs="+", choices=GROUPS, default=GROUPS)
    p.add_argument("--folder", type=Path, default=ROOT / "work")
    fit(p.parse_args())
