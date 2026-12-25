"""Checks for the sampling fixes in measures.py. Run: python src/test_measures.py"""
import numpy as np
import torch
from scipy import spatial

from measures import SamplingScorer, fixed_path_logprobs, stopped_logprobs


def test_logits_transpose():
    """torch.stack(outputs.logits) is (steps, samples, vocab); we need (samples, steps, vocab)."""
    n_samples, max_new_tokens, vocab = 3, 4, 5
    # marker[step][sample] is unique, so a wrong permutation is detectable
    stacked = torch.stack([
        torch.stack([torch.full((vocab,), float(step * 10 + sample)) for sample in range(n_samples)])
        for step in range(max_new_tokens)
    ])
    assert stacked.shape == (max_new_tokens, n_samples, vocab)

    transposed = stacked.transpose(0, 1).contiguous()
    assert transposed.shape == (n_samples, max_new_tokens, vocab)
    for sample in range(n_samples):
        for step in range(max_new_tokens):
            assert transposed[sample, step, 0].item() == step * 10 + sample

    # the old code used reshape, which reinterprets the buffer instead of permuting it
    reshaped = torch.reshape(stacked, (n_samples, max_new_tokens, vocab))
    assert not torch.equal(reshaped, transposed), 'reshape must differ from transpose when steps > 1'

    # ...but is accidentally correct at max_new_tokens == 1, which bounds the blast radius
    single = stacked[:1]
    assert torch.equal(torch.reshape(single, (n_samples, 1, vocab)), single.transpose(0, 1))


class _RecordingModel:
    """Stands in for the HF model so we can assert on generate() kwargs without loading weights."""

    def __init__(self):
        self.kwargs = None

    def generate(self, *args, **kwargs):
        self.kwargs = kwargs
        raise _StopEarly


class _StopEarly(Exception):
    pass


class _StubTokenizer:
    eos_token_id = 0
    bos_token_id = 0

    def __call__(self, text, **kwargs):
        return {'input_ids': [1, 2], 'offset_mapping': [(0, 1), (1, 2)]}


def _generate_kwargs(**score_kwargs):
    scorer = object.__new__(SamplingScorer)  # skip __init__ so no model is downloaded
    scorer.model = _RecordingModel()
    scorer.tokenizer = _StubTokenizer()
    scorer.device = 'cpu'
    scorer.seed = 0
    scorer.max_seq_len = 1024
    try:
        scorer._score(input='ab', n_samples=2, self_contextualisation_layer=-1,
                      contextualisation_layer=-1, **score_kwargs)
    except _StopEarly:
        pass
    return scorer.model.kwargs


def test_top_k_is_explicit():
    """HF generate defaults to top_k=50; sampling must be untruncated unless asked otherwise."""
    assert _generate_kwargs()['top_k'] == 0
    assert _generate_kwargs(top_k=50)['top_k'] == 50


def test_all_eos_samples_are_dropped():
    """An all-EOS continuation masks to all zeros -> mean_pooling divides by 0 -> NaN.

    That NaN poisons its whole row and column in the cosine matrix, so the row mean the
    bootstrap consumes is NaN. Zeroing the embedding instead does not help: cosine
    distance against a zero vector is also undefined.
    """
    hidden = torch.randn(3, 4, 8)
    masks = torch.ones(3, 4, dtype=torch.long)
    masks[1] = 0  # sample 1 is entirely EOS padding
    embeds = SamplingScorer.mean_pooling(None, hidden, masks)
    assert bool(torch.isnan(embeds[1]).all()), 'expected 0/0 -> NaN for an all-EOS sample'

    # a zero vector is no better than NaN, so clamping the denominator is not a fix
    zeroed = embeds.clone()
    zeroed[1] = 0.0
    d_zero = spatial.distance.cdist(zeroed, zeroed, metric='cosine')
    assert np.isnan(d_zero[1]).all(), 'cosine against a zero vector is still undefined'

    # the fix: drop the degenerate rows before measuring distances
    valid = ~torch.isnan(embeds).any(dim=1)
    assert valid.tolist() == [True, False, True]
    kept = embeds[valid]
    distances = spatial.distance.cdist(kept, kept, metric='cosine')
    np.fill_diagonal(distances, np.nan)
    row_means = np.nanmean(distances, axis=1)
    assert np.isfinite(row_means).all(), 'no NaN should survive into the bootstrap input'
    assert np.isfinite(SamplingScorer.bootstrap(None, row_means)[:2]).all()


def test_eos_suppressed_at_first_step():
    """Forbidding EOS as token 0 is what guarantees a full set of usable continuations."""
    eos = _StubTokenizer.eos_token_id
    assert _generate_kwargs()['begin_suppress_tokens'] == [eos]
    assert _generate_kwargs(suppress_eos=False)['begin_suppress_tokens'] is None

    # why it works: generate pads with EOS, so an EOS at step 0 makes the whole
    # continuation EOS and its mask all-zero. Any other first token leaves the
    # mask with a nonzero entry, so mean_pooling cannot divide by zero.
    for first in (eos, 7):
        continuation = torch.tensor([first, eos, eos, eos, eos])
        mask = torch.ones_like(continuation)
        mask[continuation == eos] = 0
        assert (mask.sum() == 0) == (first == eos)


def test_stopped_paths():
    # Includes early termination, padding, a full path and a one-step batch.
    scores = torch.tensor([[[.1, .9], [.2, .8], [.3, .7]],
                           [[.4, .6], [.5, .5], [.6, .4]],
                           [[.7, .3], [.8, .2], [.9, .1]]])
    tokens = torch.tensor([[1, 0, 0], [1, 1, 1], [0, 0, 0]])
    p = stopped_logprobs(scores.log(), tokens, 0)
    torch.testing.assert_close(p.sum(1).exp(), torch.tensor([.9*.2, .6*.5*.4, .7]))
    one = stopped_logprobs(scores[:,:1].log(), torch.zeros(3,1,dtype=torch.long), 0)
    torch.testing.assert_close(one.exp(), scores[:,:1,0])


def test_fixed_length_paths():
    from types import SimpleNamespace
    from unittest.mock import patch

    class TinyModel:
        def __call__(self, x, past_key_values, use_cache):
            assert use_cache
            if past_key_values is None:
                probs = torch.tensor([[.75, .25]], dtype=torch.float64).repeat(len(x), 1)
            else:
                # Even token zero (EOS) must be followed by a real second draw.
                probs = torch.tensor([[.6, .4], [.1, .9]], dtype=torch.float64)[x[:, -1]]
            return SimpleNamespace(logits=probs.log()[:,None,:], past_key_values=True)

    draws = [torch.tensor([[0],[1]]), torch.tensor([[1],[0]]),
             torch.tensor([[0]]), torch.tensor([[0]])]
    def draw(p, n, generator):
        assert n == 1
        torch.testing.assert_close(p.sum(1), torch.ones(len(p), dtype=p.dtype))
        return draws.pop(0)
    with patch("torch.multinomial", side_effect=draw):
        actual = fixed_path_logprobs(TinyModel(), torch.tensor([0]), 3, 2, torch.Generator(), 2)
    assert not draws
    np.testing.assert_allclose(actual.numpy(), np.log([.75*.4, .25*.1, .75*.6]))


if __name__ == '__main__':
    test_logits_transpose()
    test_top_k_is_explicit()
    test_all_eos_samples_are_dropped()
    test_eos_suppressed_at_first_step()
    test_stopped_paths()
    test_fixed_length_paths()
    print('ok')
