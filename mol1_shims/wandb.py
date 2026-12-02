"""A stand-in for the `wandb` module that forwards Mol-1's training metrics to Tamarind.

Mol-1's trainer (mol/runner/train.py, molence/Mol-1) has an optional Weights & Biases path: with `--use_wandb true` it does
`import wandb; wandb.init(...)` once and `wandb.log(metrics, step=step)` every `log_interval` optimizer steps. train.py
puts this directory first on PYTHONPATH for the trainer subprocess, so `import wandb` finds this file and the trainer
needs no patch. Only `init` and `log` are used upstream (verified by grep at the pinned commit).

`metrics` is the trainer's own dict: `train/<loss>.avg` for every loss (the mean of the last `log_interval` steps),
and a separate `train/lr` call. They are reported unchanged, under their native names.
"""

import sys

import tm_track


def init(*args, **kwargs):
    print("[tamarind] metrics go to the run's metrics file (wandb shim)", file=sys.stderr, flush=True)


def log(metrics, step=None, **kwargs):
    tm_track.log(metrics, step=step)


def finish(*args, **kwargs):
    return None
