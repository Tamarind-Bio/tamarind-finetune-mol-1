"""Fake `python -m mol.runner.train`: same flags, same metrics call, same checkpoint names as molence/Mol-1."""

import argparse
import os
import sys

import torch


def main(argv):
    parser = argparse.ArgumentParser()
    for flag in ("--base_dir", "--run_name", "--max_steps", "--log_interval", "--use_wandb", "--lr", "--warmup_steps",
                 "--triangle_attention", "--load_checkpoint_path", "--train_crop_size", "--diffusion_batch_size"):
        parser.add_argument(flag)
    args, _ = parser.parse_known_args(argv)
    if os.environ.get("FAKE_MOL_FAIL_KERNELS") and args.triangle_attention == "cuequivariance":
        print("RuntimeError: cuequivariance kernel failed: no kernel image is available", file=sys.stderr)
        return 1
    max_steps, interval = int(args.max_steps), int(args.log_interval)
    wandb = None
    if args.use_wandb == "true":
        import wandb as shim  # upstream: imported only when --use_wandb is true

        wandb = shim
        wandb.init(project="Mol-1", name=args.run_name, config={})
    for step in range(max_steps):
        if (step + 1) % interval == 0 or step + 1 == max_steps:
            loss = 10.0 / (step + 1)
            metrics = {"train/loss.avg": loss, "train/mse_loss.avg": loss / 2, "train/smooth_lddt_loss.avg": loss / 3}
            print(f"Step {step} train metrics: {metrics}")
            if wandb is not None:
                wandb.log({"train/lr": float(args.lr)}, step=step)
                wandb.log(metrics, step=step)
    ckpt_dir = os.path.join(args.base_dir, args.run_name, "checkpoints")
    os.makedirs(ckpt_dir, exist_ok=True)
    for name in (f"{max_steps}.pt", f"{max_steps}_ema_0.999.pt"):
        torch.save({"model": {"w": torch.arange(4.0)}, "optimizer": {"m": torch.zeros(8)}, "step": max_steps},
                   os.path.join(ckpt_dir, name))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
