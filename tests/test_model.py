"""What the model must be: the right size, the right scan, and bidirectional."""

import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from model import BiMamba2, ModelArgs, Mamba2, count_parameters, ssd  # noqa: E402

CONFIGS = os.path.join(os.path.dirname(__file__), "..", "configs")


def test_sizes_are_the_ones_the_configs_name():
    # The parameter counts are what the configs are for: 2.1B and 3.2B.
    two = count_parameters(ModelArgs.load(os.path.join(CONFIGS, "2b.json")))
    three = count_parameters(ModelArgs.load(os.path.join(CONFIGS, "3b.json")))
    assert 2.05e9 < two < 2.15e9, two
    assert 3.1e9 < three < 3.25e9, three


def test_scan_matches_the_recurrence():
    torch.manual_seed(0)
    batch, length, heads, head_dim, state = 2, 128, 3, 4, 5
    x = torch.randn(batch, length, heads, head_dim, dtype=torch.float64)
    a = -torch.rand(batch, length, heads, dtype=torch.float64)
    b = torch.randn(batch, length, heads, state, dtype=torch.float64)
    c = torch.randn(batch, length, heads, state, dtype=torch.float64)
    h = torch.zeros(batch, heads, head_dim, state, dtype=torch.float64)
    ys = []
    for t in range(length):
        h = torch.exp(a[:, t])[..., None, None] * h + x[:, t][..., None] * b[:, t][:, :, None]
        ys.append(torch.einsum("bhpn,bhn->bhp", h, c[:, t]))
    expected = torch.stack(ys, dim=1)
    assert torch.allclose(ssd(x, a, b, c, chunk=32), expected, atol=1e-9)


def test_a_mixer_looks_only_backwards():
    args = ModelArgs.load(os.path.join(CONFIGS, "tiny.json"), max_seq_len=128)
    torch.manual_seed(0)
    mixer = Mamba2(args)
    mixer.reset_parameters()
    u = torch.randn(1, 128, args.dim)
    changed = u.clone()
    changed[:, 100:] += 1.0
    assert torch.allclose(mixer(u)[:, :100], mixer(changed)[:, :100], atol=1e-5)


def test_a_block_looks_both_ways():
    args = ModelArgs.load(os.path.join(CONFIGS, "tiny.json"), max_seq_len=128)
    torch.manual_seed(0)
    model = BiMamba2(args)
    model.reset_parameters()
    tokens = torch.randint(3, 7, (1, 128))
    changed = tokens.clone()
    changed[:, 100:] = 7
    assert not torch.allclose(model(tokens)[:, :50], model(changed)[:, :50], atol=1e-4)
    assert model(tokens).shape == (1, 128, args.vocab_size)
