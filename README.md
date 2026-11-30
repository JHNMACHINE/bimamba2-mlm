# bimamba2-mlm

A bidirectional Mamba-2 masked language model over nucleotides, at 2.1B and
3.2B parameters, with random weights and synthetic data, trained under
[Ravex](https://github.com/gpuzero-dev/ravex). It exists to answer systems
questions about long runs of models of this shape: what a checkpoint costs when
the state is tens of gigabytes and sharded over eight GPUs, and whether a run
killed at a random step and started again ends on the same losses as one never
stopped. It does not claim to be useful for biology: nothing here was trained
on a real genome.

| | `configs/tiny.json` | `configs/2b.json` | `configs/3b.json` |
|---|---|---|---|
| Parameters | 0.001B | 2.109B | 3.176B |
| Width, blocks | 128, 4 | 1536, 72 | 1792, 80 |
| Mixer | 2 Mamba-2 per block, one on the reversed sequence | same | same |
| `d_state`, head size, expand | 32, 32, 2 | 128, 64, 2 | 128, 64, 2 |
| Tokens | `A C G T N <pad> <cls> <mask>`, one per nucleotide | same | same |

The scan is plain PyTorch (the chunked algorithm of
[the Mamba-2 paper](https://arxiv.org/abs/2405.21060)), so it needs no compiled
kernel and runs anywhere, at a fraction of the fused kernels' speed. The
tests check it against the plain recurrence, check that one mixer looks only
backwards and a block looks both ways, and check the two sizes.

## Try it on a CPU

```bash
pip install -r requirements.txt pytest
python -m pytest tests -q          # sizes, scan, direction, and a stop-and-resume
RAVEX_STORAGE_PATH=runs/tiny python train.py --config configs/tiny.json --seq 128 \
  --batch 8 --accum 1 --steps 600 --warmup 30 --lr 2e-3
```

The loss starts at `ln 4`, 1.386, and falls as the model learns to read a
masked base off the repeat around it. Stop it with Ctrl-C and run the same
command: it continues at the step it stopped at.

## On GPUs

```bash
torchrun --nproc_per_node=8 train.py --config configs/2b.json --checkpoint-blocks
RAVEX_SHARDED_CHECKPOINTS=per_rank torchrun --nproc_per_node=8 train.py --config configs/2b.json
```

Under `torchrun` the model is sharded with FSDP2, bf16 compute on fp32
weights. Ravex has two ways to turn that into a checkpoint:
`gather` (the default) collects the whole state on rank 0, and `per_rank`
has every rank write its own shard. What they cost at this size is what this
repository is for; the numbers go in the issue tracker or a release note once
measured, not here.

## The data

A window is a random unit of 8 to 32 bases repeated along the sequence, with 2%
point mutations, and 15% of the bases are masked. A window is a function of its
index, so no dataset has to be fetched, and a resumed run sees what the run it
continues would have.

## GPU Zero

`gpuzero.toml` declares the script, so the [GPU Zero](https://gpuzero.dev)
console can start it on a node and show its checkpoints and metrics. The
repository does not need it.

## License

MIT, in `LICENSE`. The scan follows the Apache-2.0 reference listing of the
Mamba-2 authors, named there.
