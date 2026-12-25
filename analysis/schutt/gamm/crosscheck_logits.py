"""Compare cached MLX decoding against uncached PyTorch at every step."""

import argparse
from pathlib import Path

import mlx.core as mx
import numpy as np
import torch
from safetensors.torch import load_file
from transformers import GPT2Config, GPT2LMHeadModel, GPTNeoConfig, GPTNeoForCausalLM

from entropy_mlx import EOS, SmallLM


def verify(path, neo):
    a = SmallLM(path, neo, True)
    torch.set_num_threads(1)
    cfg, model = (
        (GPTNeoConfig, GPTNeoForCausalLM) if neo else (GPT2Config, GPT2LMHeadModel)
    )
    net = model(cfg.from_json_file(str(path / "config.json"))).eval()
    state = load_file(str(path / "model.safetensors"))
    state = {(key if neo else "transformer." + key): v for key, v in state.items()}
    state["lm_head.weight"] = state["transformer.wte.weight"]
    diff = net.load_state_dict(state, strict=False)
    assert not diff.missing_keys
    assert all(
        k.endswith(("attn.bias", "attention.masked_bias", "attention.bias"))
        for k in diff.unexpected_keys
    )
    for ctx in [
        "Arthur placed",
        "Finally Maria sat down with a",
        "He smiled again and felt like a man",
    ]:
        ids = [EOS] + a.tok.encode(ctx).ids
        tokens = mx.array([ids])
        cache = None
        for i in range(5):
            logits, cache = a.forward(tokens, cache)
            with torch.no_grad():
                ref = net(torch.tensor([ids])).logits[0, -1].log_softmax(-1).numpy()
            actual = np.array(logits[0] - mx.logsumexp(logits[0]))
            err = np.abs(actual - ref).max()
            assert err < 0.003, err
            val = int(np.argmax(ref))
            ids.append(val)
            tokens = mx.array([[val]])
        print(path, ctx, "5 decoding steps verified", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--gpt2", type=Path, required=True)
    p.add_argument("--neo", type=Path, required=True)
    args = p.parse_args()
    verify(args.gpt2, False)
    verify(args.neo, True)
