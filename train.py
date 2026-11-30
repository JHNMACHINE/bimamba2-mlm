"""Train the BiMamba2 masked language model on synthetic nucleotides, under Ravex.

    python train.py --config configs/tiny.json --steps 300             # a CPU, in a minute
    torchrun --nproc_per_node=8 train.py --config configs/2b.json      # eight GPUs, FSDP2

The data is made up, on purpose: a window is a random short unit repeated along
the sequence with a few point mutations, so a masked base can be read off its
neighbours and the loss falls, and no dataset has to be downloaded, prepared or
licensed before a checkpoint can be measured. A window is a function of its
index, so a resume sees the same data as the run it continues.

The run's store, name and metrics endpoint come from the ``RAVEX_*``
environment, so the same script runs on a laptop or on a node an agent started
it on. Nothing here knows about resuming: Ravex puts back the weights, the
optimizer, the schedule, the random state and the position in the data. Under
``torchrun`` the model is sharded with FSDP2 and each rank reads its own part
of the windows; ``RAVEX_SHARDED_CHECKPOINTS=per_rank`` has every rank write its
own shard, which at this size is about ten times faster than gathering the
state on rank 0.
"""

from __future__ import annotations

import argparse
import math
import os
import time

import torch
import torch.distributed as dist
import torch.nn.functional as F

import ravex
from model import A, CLS, MASK, T, BiMamba2, ModelArgs, count_parameters

HERE = os.path.dirname(os.path.abspath(__file__))
MASK_RATE = 0.15


class Windows(torch.utils.data.Dataset):
    """``count`` windows of ``seq`` tokens, each a function of its index."""

    def __init__(self, seq: int, count: int, seed: int):
        self.seq, self.count, self.seed = seq, count, seed

    def __len__(self):
        return self.count

    def __getitem__(self, index):
        g = torch.Generator().manual_seed(self.seed * 1_000_003 + index)
        unit = torch.randint(A, T + 1, (int(torch.randint(8, 33, (1,), generator=g)),), generator=g)
        bases = unit.repeat(self.seq // len(unit) + 1)[: self.seq - 1]
        point = torch.rand(bases.shape, generator=g) < 0.02
        bases = torch.where(point, torch.randint(A, T + 1, bases.shape, generator=g), bases)
        return torch.cat([torch.tensor([CLS]), bases])


def mask_tokens(tokens: torch.Tensor):
    """Replace 15% of the bases with ``<mask>``; the ``<cls>`` at position 0 stays."""
    chosen = torch.rand(tokens.shape, device=tokens.device) < MASK_RATE
    chosen[:, 0] = False
    return tokens.masked_fill(chosen, MASK), chosen


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", default="configs/tiny.json")
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--batch", type=int, default=1, help="windows per rank per micro-batch")
    parser.add_argument("--accum", type=int, default=4, help="micro-batches per step")
    parser.add_argument("--seq", type=int, default=None, help="sequence length; the config's by default")
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--warmup", type=int, default=100)
    parser.add_argument("--min-lr-ratio", type=float, default=0.1)
    parser.add_argument("--weight-decay", type=float, default=0.1)
    parser.add_argument("--eval-every", type=int, default=100)
    parser.add_argument("--eval-batches", type=int, default=4)
    parser.add_argument("--checkpoint-every", type=int, default=50, help="optimizer steps between Ravex checkpoints")
    parser.add_argument("--checkpoint-blocks", action="store_true", help="recompute each block in the backward pass")
    parser.add_argument("--seed", type=int, default=1337)
    parser.add_argument("--log-every", type=int, default=10)
    parser.add_argument("--trace", default=None, help="append every step's loss, exactly, to this file (rank 0)")
    args = parser.parse_args()

    config = args.config if os.path.isabs(args.config) else os.path.join(HERE, args.config)
    model_args = ModelArgs.load(config, max_seq_len=args.seq)
    seq = model_args.max_seq_len

    def lr_at(step: int) -> float:
        if step < args.warmup:
            return args.lr * (step + 1) / args.warmup
        progress = min(1.0, (step - args.warmup) / max(1, args.steps - args.warmup))
        floor = args.lr * args.min_lr_ratio
        return floor + (args.lr - floor) * 0.5 * (1 + math.cos(math.pi * progress))

    @ravex.train_loop(backend="moonclip", checkpoint_every=args.checkpoint_every, keep_last=3, metrics_every=10)
    def run():
        sharded = int(os.environ.get("WORLD_SIZE", "1")) > 1
        cuda = torch.cuda.is_available()
        if sharded:
            dist.init_process_group("nccl" if cuda else "gloo")
            if cuda:
                torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
        rank, world = (dist.get_rank(), dist.get_world_size()) if sharded else (0, 1)
        device = torch.device("cuda", torch.cuda.current_device()) if cuda else torch.device("cpu")
        torch.manual_seed(args.seed)

        model = BiMamba2(model_args)
        model.reset_parameters()
        model.to(device)
        if sharded:
            from torch.distributed.device_mesh import init_device_mesh
            from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard

            mesh = init_device_mesh(device.type, (world,))
            policy = MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32) if cuda else None
            for block in model.layers:
                fully_shard(block, mesh=mesh, mp_policy=policy)
            fully_shard(model, mesh=mesh, mp_policy=policy)
        autocast = torch.autocast("cuda", dtype=torch.bfloat16) if cuda and not sharded else torch.autocast(device.type, enabled=False)

        decay = [p for p in model.parameters() if p.dim() >= 2]
        plain = [p for p in model.parameters() if p.dim() < 2]
        optimizer = torch.optim.AdamW(
            [{"params": decay, "weight_decay": args.weight_decay}, {"params": plain, "weight_decay": 0.0}],
            lr=args.lr, betas=(0.9, 0.95), eps=1e-8,
        )
        schedule = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda s: lr_at(s) / args.lr)

        per_step = args.batch * args.accum
        windows = Windows(seq, args.steps * per_step * world, args.seed)
        sampler = torch.utils.data.distributed.DistributedSampler(windows, num_replicas=world, rank=rank, shuffle=True, seed=args.seed)
        loader = torch.utils.data.DataLoader(windows, batch_size=per_step, sampler=sampler, drop_last=True)
        data = iter(loader)
        valid = Windows(seq, args.eval_batches * args.batch, args.seed + 1)

        def loss_of(tokens: torch.Tensor) -> torch.Tensor:
            tokens = tokens.to(device)
            inputs, chosen = mask_tokens(tokens)
            with autocast:
                logits = model(inputs, checkpoint_blocks=args.checkpoint_blocks)
            return F.cross_entropy(logits[chosen].float(), tokens[chosen])

        if rank == 0:
            print("%.3fB parameters; %d tokens a step on %d rank(s), %s"
                  % (count_parameters(model_args) / 1e9, per_step * seq * world, world, device), flush=True)
        last = time.monotonic()
        while ravex.step() < args.steps:
            model.train()
            total = 0.0
            try:
                batch = next(data)
            except StopIteration:
                break  # RAVEX_MAX_STEPS ended the data, which is how Ravex stops a run
            for micro in batch.chunk(args.accum):
                loss = loss_of(micro) / args.accum
                loss.backward()
                total += loss.item()
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            schedule.step()

            now = time.monotonic()
            tokens_per_s = per_step * seq * world / max(now - last, 1e-9)
            done = ravex.step()
            if rank == 0 and done % args.log_every == 0:
                print("step %d  loss %.3f  %.2f s  %.0f tokens/s  gpu %.1f GiB" % (
                    done, total, now - last, tokens_per_s,
                    torch.cuda.max_memory_allocated() / 2**30 if cuda else 0.0), flush=True)
            if args.trace and rank == 0:
                with open(args.trace, "a") as trace:
                    trace.write("%d %r\n" % (done, total))
            ravex.log_metrics({
                "train/loss": total, "train/grad_norm": grad_norm,
                "train/lr": schedule.get_last_lr()[0], "perf/tokens_per_s": tokens_per_s,
            })
            last = now
            if done % args.eval_every == 0 or done == args.steps:
                model.eval()
                with torch.no_grad():
                    losses = [loss_of(valid[i].unsqueeze(0)).item() for i in range(len(valid))]
                vloss = sum(losses) / len(losses)
                ravex.log_metrics({"eval/loss": vloss, "eval/perplexity": math.exp(min(vloss, 20))})
                if rank == 0:
                    print("step %d  train %.3f  eval %.3f" % (done, total, vloss), flush=True)
                last = time.monotonic()

        if sharded:
            dist.destroy_process_group()

    run()


if __name__ == "__main__":
    main()
