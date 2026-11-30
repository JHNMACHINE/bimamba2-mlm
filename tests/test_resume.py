"""A run stopped and started again ends on the same losses as one never stopped.

Two processes train the tiny model for 24 steps. The first goes straight
through; the second stops at step 10 (``RAVEX_MAX_STEPS``) and is started again
with the same command. Every step's loss, written with ``repr``, must be equal.
"""

import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
TRAIN = os.path.join(HERE, "..", "train.py")
FLAGS = ["--config", "configs/tiny.json", "--seq", "128", "--batch", "2", "--accum", "1",
         "--steps", "24", "--warmup", "5", "--lr", "2e-3", "--eval-every", "1000",
         "--checkpoint-every", "2", "--log-every", "1000"]


def run(tmp_path, name, trace, max_steps=None):
    env = dict(os.environ, RAVEX_STORAGE_PATH=str(tmp_path / name))
    env.pop("RAVEX_MAX_STEPS", None)
    if max_steps:
        env["RAVEX_MAX_STEPS"] = str(max_steps)
    subprocess.run([sys.executable, TRAIN, *FLAGS, "--trace", str(trace)], env=env,
                   cwd=os.path.join(HERE, ".."), check=True, capture_output=True)


def losses(trace):
    return dict(line.split() for line in open(trace).read().splitlines())


def test_a_resumed_run_has_the_same_losses(tmp_path):
    reference, resumed = tmp_path / "reference.txt", tmp_path / "resumed.txt"
    run(tmp_path, "reference", reference)
    run(tmp_path, "resumed", resumed, max_steps=10)
    run(tmp_path, "resumed", resumed)
    expected, got = losses(reference), losses(resumed)
    assert set(expected) == {str(i) for i in range(1, 25)}
    assert {step: got[step] for step in expected} == expected
