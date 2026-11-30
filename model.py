"""A bidirectional Mamba-2 masked language model, written for systems tests.

Each block runs two Mamba-2 mixers over the same normalised input, one on the
sequence and one on its reverse, each with its own weights, and adds both to
the residual. That is how a "BiMamba2" encoder is usually built, and it is what
makes the parameter count of a given ``dim`` and ``n_layers`` come out right:
two mixers of about ``14.6M`` parameters at ``dim`` 1536, 72 blocks, is 2.1B.

The mixer is Mamba-2 (Dao and Gu, 2024, https://arxiv.org/abs/2405.21060) in
plain PyTorch: ``ssd`` below is the chunked state-space-duality algorithm of
the paper's "minimal" listing, the same one ``state-spaces/mamba`` ships as
``ssd_minimal.py`` (Apache-2.0). It needs no compiled kernel, so it runs on a
CPU and on any GPU, and it is slower than the fused kernels: this repository
measures what a checkpoint costs and whether a resume is exact, not speed.

The tokens are single nucleotides: ``A C G T N`` plus ``<pad> <cls> <mask>``.
The weights are random and the data synthetic (``train.py``).
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint

PAD, CLS, MASK, A, C, G, T, N = range(8)
VOCAB = 8


@dataclass
class ModelArgs:
    dim: int = 1536
    n_layers: int = 72
    d_state: int = 128
    head_dim: int = 64
    expand: int = 2
    conv_kernel: int = 4
    # Tokens per chunk of the scan; a sequence length is a multiple of it.
    chunk: int = 64
    max_seq_len: int = 1024
    vocab_size: int = VOCAB

    @classmethod
    def load(cls, path: str, max_seq_len: int | None = None) -> "ModelArgs":
        with open(path) as f:
            args = cls(**json.load(f))
        if max_seq_len is not None:
            args.max_seq_len = max_seq_len
        if args.max_seq_len % args.chunk:
            raise ValueError("the sequence length %d is not a multiple of the chunk, %d" % (args.max_seq_len, args.chunk))
        return args


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor, gate: torch.Tensor | None = None) -> torch.Tensor:
        if gate is not None:
            x = x * F.silu(gate)
        x32 = x.float()
        out = x32 * torch.rsqrt(x32.pow(2).mean(-1, keepdim=True) + self.eps)
        return (out * self.weight.float()).to(x.dtype)


def segsum(x: torch.Tensor) -> torch.Tensor:
    """``out[..., i, j]`` is ``x[j+1] + ... + x[i]`` for ``j <= i``, minus infinity above."""
    t = x.size(-1)
    x = x[..., None].expand(*x.shape, t)
    below = torch.tril(torch.ones(t, t, dtype=torch.bool, device=x.device), -1)
    out = x.masked_fill(~below, 0).cumsum(-2)
    kept = torch.tril(torch.ones(t, t, dtype=torch.bool, device=x.device), 0)
    return out.masked_fill(~kept, -torch.inf)


def ssd(x: torch.Tensor, a: torch.Tensor, b: torch.Tensor, c: torch.Tensor, chunk: int) -> torch.Tensor:
    """The state-space scan ``h_t = exp(a_t) h_{t-1} + b_t x_t``, ``y_t = c_t . h_t``.

    ``x`` is ``(batch, length, heads, head_dim)`` already scaled by the step
    size, ``a`` is ``(batch, length, heads)``, ``b`` and ``c`` are
    ``(batch, length, heads, d_state)``. Within a chunk the scan is a masked
    matrix product; between chunks a short recurrence carries the state.
    """
    batch, length, heads, head_dim = x.shape
    n = length // chunk
    x = x.reshape(batch, n, chunk, heads, head_dim)
    b = b.reshape(batch, n, chunk, heads, -1)
    c = c.reshape(batch, n, chunk, heads, -1)
    a = a.reshape(batch, n, chunk, heads).permute(0, 3, 1, 2)
    a_cum = a.cumsum(-1)

    within = torch.einsum("bclhn,bcshn,bhcls,bcshp->bclhp", c, b, torch.exp(segsum(a)), x)

    to_end = torch.exp(a_cum[..., -1:] - a_cum)
    states = torch.einsum("bclhn,bhcl,bclhp->bchpn", b, to_end, x)
    states = torch.cat([torch.zeros_like(states[:, :1]), states], dim=1)
    between = torch.exp(segsum(F.pad(a_cum[..., -1], (1, 0))))
    states = torch.einsum("bhzc,bchpn->bzhpn", between, states)[:, :-1]

    across = torch.einsum("bclhn,bchpn,bhcl->bclhp", c, states, torch.exp(a_cum))
    return (within + across).reshape(batch, length, heads, head_dim)


class Mamba2(nn.Module):
    """One Mamba-2 mixer, one group of ``B`` and ``C`` shared by every head."""

    def __init__(self, args: ModelArgs):
        super().__init__()
        self.d_inner = args.expand * args.dim
        self.d_state = args.d_state
        self.head_dim = args.head_dim
        self.heads = self.d_inner // args.head_dim
        self.chunk = args.chunk
        conv_dim = self.d_inner + 2 * args.d_state
        self.in_proj = nn.Linear(args.dim, 2 * self.d_inner + 2 * args.d_state + self.heads, bias=False)
        self.conv = nn.Conv1d(conv_dim, conv_dim, args.conv_kernel, groups=conv_dim, padding=args.conv_kernel - 1)
        self.dt_bias = nn.Parameter(torch.zeros(self.heads))
        self.A_log = nn.Parameter(torch.zeros(self.heads))
        self.D = nn.Parameter(torch.ones(self.heads))
        self.norm = RMSNorm(self.d_inner)
        self.out_proj = nn.Linear(self.d_inner, args.dim, bias=False)

    def reset_parameters(self) -> None:
        # dt starts between 1e-3 and 1e-1 and A between -1 and -16, the ranges
        # the paper trains from; without them the scan is not stable at depth.
        dt = torch.exp(torch.rand(self.heads) * (math.log(0.1) - math.log(0.001)) + math.log(0.001))
        self.dt_bias.data.copy_(dt + torch.log(-torch.expm1(-dt)))
        self.A_log.data.copy_(torch.log(torch.empty(self.heads).uniform_(1, 16)))

    def forward(self, u: torch.Tensor) -> torch.Tensor:
        batch, length, _ = u.shape
        z, xbc, dt = self.in_proj(u).split([self.d_inner, self.d_inner + 2 * self.d_state, self.heads], dim=-1)
        xbc = F.silu(self.conv(xbc.transpose(1, 2))[..., :length].transpose(1, 2))
        x, b, c = xbc.split([self.d_inner, self.d_state, self.d_state], dim=-1)
        # The scan runs in fp32: its decays are exponentials of cumulative sums.
        with torch.autocast(device_type=u.device.type, enabled=False):
            dt = F.softplus(dt.float() + self.dt_bias.float())
            x = x.float().reshape(batch, length, self.heads, self.head_dim)
            b = b.float()[:, :, None].expand(-1, -1, self.heads, -1)
            c = c.float()[:, :, None].expand(-1, -1, self.heads, -1)
            y = ssd(x * dt[..., None], dt * -torch.exp(self.A_log.float()), b, c, self.chunk)
            y = y + x * self.D.float()[:, None]
        return self.out_proj(self.norm(y.reshape(batch, length, self.d_inner).to(u.dtype), z))


class Block(nn.Module):
    def __init__(self, args: ModelArgs):
        super().__init__()
        self.norm = RMSNorm(args.dim)
        self.forward_mixer = Mamba2(args)
        self.backward_mixer = Mamba2(args)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm(x)
        return x + self.forward_mixer(h) + self.backward_mixer(h.flip(1)).flip(1)


class BiMamba2(nn.Module):
    """Token ids in, a logit per nucleotide and position out."""

    def __init__(self, args: ModelArgs):
        super().__init__()
        self.args = args
        self.embed = nn.Embedding(args.vocab_size, args.dim)
        self.layers = nn.ModuleList(Block(args) for _ in range(args.n_layers))
        self.norm = RMSNorm(args.dim)
        self.head = nn.Linear(args.dim, args.vocab_size, bias=False)

    def reset_parameters(self) -> None:
        """Initialise on whatever device the weights are on, after a meta-device build."""
        for module in self.modules():
            if isinstance(module, (nn.Linear, nn.Embedding)):
                nn.init.normal_(module.weight, std=0.02)
            elif isinstance(module, nn.Conv1d):
                nn.init.kaiming_uniform_(module.weight, a=math.sqrt(5))
                nn.init.zeros_(module.bias)
            elif isinstance(module, RMSNorm):
                nn.init.ones_(module.weight)
            elif isinstance(module, Mamba2):
                module.reset_parameters()
                nn.init.ones_(module.D)
        # Residual projections start small so a deep stack starts near the identity.
        scale = 1 / math.sqrt(2 * self.args.n_layers)
        for block in self.layers:
            for mixer in (block.forward_mixer, block.backward_mixer):
                mixer.out_proj.weight.data.mul_(scale)

    def forward(self, tokens: torch.Tensor, checkpoint_blocks: bool = False) -> torch.Tensor:
        x = self.embed(tokens)
        for block in self.layers:
            if checkpoint_blocks and self.training:
                x = torch.utils.checkpoint.checkpoint(block, x, use_reentrant=False)
            else:
                x = block(x)
        return self.head(self.norm(x))


def count_parameters(args: ModelArgs) -> int:
    """The parameter count, from a model that never allocates."""
    with torch.device("meta"):
        model = BiMamba2(args)
    return sum(p.numel() for p in model.parameters())


if __name__ == "__main__":
    import sys

    print("%.3fB parameters" % (count_parameters(ModelArgs.load(sys.argv[1])) / 1e9))
