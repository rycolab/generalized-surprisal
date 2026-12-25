"""Sample full-vocabulary, fixed-length paths for REPLICA continuation entropy for two small causal transformers on Apple silicon."""

import argparse
import csv
import math
import time
from pathlib import Path

import mlx.core as mx
import numpy as np
from tokenizers import Tokenizer

EOS = 50256
N = 512


class SmallLM:
    """Inference only. Context plus completion always fits the Neo local window."""

    def __init__(self, folder, neo, fp32=False):
        self.neo = neo
        self.tok = Tokenizer.from_file(str(folder / "tokenizer.json"))
        self.dtype = mx.float32 if fp32 else mx.float16
        loaded = mx.load(str(folder / "model.safetensors"))
        self.weights = {
            k.removeprefix("transformer."): v.astype(self.dtype)
            for k, v in loaded.items()
            if v.ndim in (1, 2)
        }
        self.scale = 1.0 if neo else 1 / math.sqrt(64)
        self.wte = self.weights["wte.weight"]
        self.wpe = self.weights["wpe.weight"]
        assert self.wte.shape == (50257, 768)
        self.layers = []
        for i in range(12):
            w = {
                key.split(".", 2)[2]: val
                for key, val in self.weights.items()
                if key.startswith(f"h.{i}.")
            }
            if neo:
                w["attn.c_attn.weight"] = mx.concatenate(
                    [w["attn.attention." + key + "_proj.weight"].T for key in "qkv"], 1
                )
                w["attn.c_attn.bias"] = mx.zeros((2304,), dtype=self.dtype)
                w["attn.c_proj.weight"] = w["attn.attention.out_proj.weight"].T
                w["attn.c_proj.bias"] = w["attn.attention.out_proj.bias"]
                for key in ["mlp.c_fc.weight", "mlp.c_proj.weight"]:
                    w[key] = w[key].T
            self.layers.append(w)
        mx.eval(self.layers, self.wte, self.wpe)

    def forward(self, ids, cache=None):
        b, t = ids.shape
        p = cache[0][0].shape[2] if cache else 0
        assert p + t < 256 and (not p or t == 1)
        v = self.wte[ids] + self.wpe[p : p + t]
        new = []
        for i, w in enumerate(self.layers):

            def norm(h, key, w=w):
                return mx.fast.layer_norm(h, w[key + ".weight"], w[key + ".bias"], 1e-5)

            def linear(h, key, w=w):
                return mx.addmm(w[key + ".bias"], h, w[key + ".weight"])

            qkv = linear(norm(v, "ln_1"), "attn.c_attn")
            q, k, u = mx.split(
                qkv.reshape(b, t, 36, 64).transpose(0, 2, 1, 3), 3, axis=1
            )
            if cache:

                def add(prefix, suffix):
                    return mx.concatenate(
                        [mx.broadcast_to(prefix, (b, 12, p, 64)), suffix], axis=2
                    )

                k = add(cache[i][0], k)
                u = add(cache[i][1], u)
            new.append((k, u))
            y = mx.fast.scaled_dot_product_attention(
                q, k, u, scale=self.scale, mask=None if t == 1 else "causal"
            )
            v = v + linear(y.transpose(0, 2, 1, 3).reshape(b, t, 768), "attn.c_proj")
            h = linear(norm(v, "ln_2"), "mlp.c_fc")
            h = (
                0.5
                * h
                * (1 + mx.tanh(math.sqrt(2 / math.pi) * (h + 0.044715 * h * h * h)))
            )
            v = v + linear(h, "mlp.c_proj")
        h = mx.fast.layer_norm(
            v[:, -1], self.weights["ln_f.weight"], self.weights["ln_f.bias"], 1e-5
        )
        return (h @ self.wte.T).astype(mx.float32), new

    def sample(self, context, seed, length):
        keys = mx.random.split(mx.random.key(seed), num=15)[:length]
        logits, cache = self.forward(mx.array([context], dtype=mx.int32))
        stopped = mx.zeros([N], dtype=mx.bool_)
        tokens = None
        scores = []
        eos_counts = []
        for i in range(length):
            if i:
                logits, cache = self.forward(tokens[:, None], cache)
            tokens = mx.random.categorical(logits, shape=(N,), key=keys[i])
            logp = mx.take_along_axis(logits, tokens[:, None], axis=1).squeeze(
                -1
            ) - mx.logsumexp(logits, axis=1)
            if i == 0:
                lp = logits - mx.logsumexp(logits, axis=1, keepdims=True)
                entropy = -(mx.exp(lp) * lp).sum()
            scores.append(-logp / math.log(2))
            stopped = stopped | (tokens == EOS)
            eos_counts.append(stopped.sum())
            mx.async_eval(cache, tokens, scores[-1])
        partial = mx.cumsum(mx.stack(scores, 1), axis=1)
        mx.eval(partial, entropy, eos_counts)
        return (
            np.array(partial),
            entropy.item(),
            np.array([e.item() for e in eos_counts]),
        )


def items(root):
    with open(root / "data/texts/devarda/aligned_texts.csv") as f:
        texts = {int(a["id"]): a["text"] for a in csv.DictReader(f)}
    with open(root / "data/psyling/aligned_with_estimates_v2.csv") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 1487
    return [
        (
            int(a["sent_id"]),
            int(a["context_length"]),
            " ".join(texts[int(a["sent_id"])].split()[: int(a["context_length"])]),
            a,
        )
        for a in rows
    ]


def run(args):
    now = time.monotonic()
    pairs = items(args.repo)
    print(mx.default_device(), flush=True)
    args.output.mkdir(exist_ok=True, parents=True)
    for lm, folder in [("gpt2_small", args.gpt2), ("neo_125m", args.neo)]:
        if not folder:
            continue
        model = SmallLM(folder, lm == "neo_125m", args.fp32)
        start = time.monotonic()
        buf = []
        for i, (sent, word, context, row) in enumerate(pairs[: args.limit]):
            if (
                args.output
                / f"{lm}_{min((i // 50 + 1) * 50, args.limit, len(pairs)):04}.npz"
            ).exists():
                continue
            ids = [EOS] + model.tok.encode(context).ids
            seed = int(lm == "neo_125m") * 1000000 + sent * 100 + word
            est, h, counts = model.sample(ids, seed, args.length)
            actual = float(row["entropy_" + lm])
            assert abs(h - actual) < 0.001, (i, sent, word, h, actual)
            assert np.isfinite(est).all()
            buf.append((sent, word, h, actual, est, counts))
            if (i + 1) % 50 == 0 or i + 1 == min(args.limit, len(pairs)):
                tmp = args.output / f"{lm}_{i + 1:04}.tmp.npz"
                np.savez_compressed(
                    tmp,
                    items=np.array([v[:4] for v in buf]),
                    scores=np.stack([v[4] for v in buf]),
                    counts=np.stack([v[5] for v in buf]),
                )
                tmp.replace(args.output / f"{lm}_{i + 1:04}.npz")
                buf = []
            if i < 3 or (i + 1) % 50 == 0:
                print(
                    lm,
                    i + 1,
                    round(h - actual, 5),
                    round(est[:, -1].mean(), 4),
                    counts[-1],
                    round(time.monotonic() - start, 2),
                    flush=True,
                )
    print("Done", round(time.monotonic() - now, 2), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--repo", type=Path, required=True)
    p.add_argument("--gpt2", type=Path)
    p.add_argument("--neo", type=Path)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--length", type=int, default=15, choices=[5, 10, 15])
    p.add_argument("--limit", type=int, default=1487)
    p.add_argument("--fp32", action="store_true")
    run(p.parse_args())
