"""A stand-in for the `mol` package of molence/Mol-1, for CI machines without the 2.2 GB weights or a GPU.

Only what this repo's code touches: `python -m mol.runner.train` (a trainer that logs through `wandb` as upstream's does
when --use_wandb is true, and writes the final EMA checkpoint) and mol.utils.file_io.load_gzip_pickle.
"""
