"""Mol-1 finetuning on your own mmCIF structures, as a Tamarind training tool.

A port of the built-in `mol-1-finetune` tool (tamarind-utils 902329d6fde8543587ff656785029af3b68cfbf8,
tool_scripts/run-mol-1-finetune.sh with run_scripts/mol_1_finetune.py and mol_1_prepare_training_data.py), around upstream's
trainer (molence/Mol-1, `python -m mol.runner.train`). Steps, as in the built-in tool:

  1. unzip the structures, run upstream's data preparation (assembly 1 and the AlphaFold 3 training filters unless
     `keepAsGiven`), check something survived;
  2. optionally index the user's a3m alignments by protein sequence (a sequence without one trains single-sequence);
  3. train from the baked mol-1-base weights; the trainer's per-step losses reach Tamarind through a `wandb` stand-in
     (mol1_shims/wandb.py), so upstream's code is not patched;
  4. register the final EMA weights (model.pt) as the one checkpoint.

There is NO held-out validation (the built-in tool passes `--data.test_sets ""`): the objective is the training loss.

This file declares the finetune block in config.json instead of `@tm` decorators: the predictor writes structure files
and a decorator cannot declare those. `tm.hyperparameters()` then returns only what the platform's file carries, so the
declared defaults live here (DEFAULTS) and a test keeps them equal to config.json.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import tamarind as tm
from tamarind.finetune.runtime import metrics_file

import mol1_stage
import tm_track

APP = Path(__file__).resolve().parent
TOOL = "mol-1-finetune"
OBJECTIVE = ("train/loss.avg", "min")

# Same names and defaults as config.json finetune.hyperparameters (and the built-in form).
DEFAULTS = {
    "maxSteps": 200,
    "learningRate": 0.001,
    "warmupSteps": 20,
    "cropSize": 384,
    "diffusionSamples": 16,
    "keepAsGiven": False,
}

# The reference data and weights are baked here at build time; a job setting cannot repoint them.
MOL_ROOT_DIR = "/opt/mol_data"
TRAIN_SET = "weightedPDB_before210930_v20260101"
LOG_INTERVAL = 10
OOM_RE = re.compile(
    r"out of memory|OutOfMemoryError|RESOURCE_EXHAUSTED|OOM when allocating tensor|CUBLAS_STATUS_ALLOC_FAILED|"
    r"CUBLAS_STATUS_NOT_INITIALIZED|CUDNN_STATUS_ALLOC_FAILED", re.IGNORECASE)
KERNEL_RE = re.compile(r"cuequivariance|triton|ptxas|no kernel image|nvrtc|undefined symbol", re.IGNORECASE)


def main() -> None:
    from tamarind.finetune import predict

    if predict.is_predicting():  # no @tm.training_run wrapper here, so the switch is explicit (the SDK does the same)
        predict.run_from_environment()
        return
    hp = hyperparameters()
    try:
        run(hp)
    except SystemExit as exc:  # mol1_stage reports input mistakes as SystemExit("TamarindInputError: ...")
        if isinstance(exc.code, str):
            print(exc.code, file=sys.stderr, flush=True)
            raise SystemExit(2) from None
        raise


def hyperparameters() -> dict:
    """The declared defaults, then the platform's typed file (tm.hyperparameters() reads it), else the environment
    variable of the same name (the SDK's order for decorated tools; with no decorators it only returns the file)."""
    values = dict(DEFAULTS)
    if os.environ.get("TAMARIND_HYPERPARAMETERS"):
        values.update({k: v for k, v in tm.hyperparameters().items() if k in DEFAULTS})
        return values
    for name, default in DEFAULTS.items():
        raw = os.environ.get(name)
        if raw is None or raw == "":
            continue
        if isinstance(default, bool):
            values[name] = raw.strip().lower() in ("1", "true", "yes", "on")
        elif isinstance(default, int):
            values[name] = int(float(raw))
        else:
            values[name] = float(raw)
    return values


def _env(name: str) -> str:
    return str(os.environ.get(name) or "").strip()


def _stage(*args: str) -> None:
    mol1_stage.main([*args])


# The baked reference data, and what reads each one. Checked for READABILITY before the run touches it: the
# image's data belongs to root, the job runs as uid 1000, and upstream's data prep swallows a PermissionError
# on components.cif and writes an empty index -- which the run then blames on the user's structures.
REFERENCE_DATA = {
    f"{MOL_ROOT_DIR}/common/components.cif": "the chemical component dictionary (upstream's data prep)",
    f"{MOL_ROOT_DIR}/common/clusters-by-entity-40.txt": "the entity clusters (data prep, -c)",
    f"{MOL_ROOT_DIR}/checkpoint/mol-1-base.pt": "the mol-1-base weights (trainer, --load_checkpoint_path)",
}


def require_reference_data() -> None:
    """Fail with the real cause if the image's own data is present but REFUSED to the uid this run has.

    Only a refusal is an error here. A path that is absent entirely means this is not the image (the CPU
    smoke tests run train.py directly), and the build-time check already proves the image has all three.
    An unsearchable parent directory refuses with EACCES too, so it is caught as well.
    """
    unreadable = []
    for path, what in REFERENCE_DATA.items():
        try:
            with open(path, "rb") as handle:
                handle.read(1)
        except PermissionError:
            unreadable.append(f"{path} -- {what}")
        except OSError:
            pass  # absent, or not a regular file: not this check's business
    if unreadable:
        raise RuntimeError(
            f"Mol-1 finetune: this image's baked reference data is not readable as uid {os.getuid()}:\n  "
            + "\n  ".join(unreadable)
            + "\nThis is a defect in the image, not in the uploaded structures."
        )


def train_command(work: Path, hp: dict, msa_args: list[str], kernels: list[str]) -> list[str]:
    steps, warmup = int(hp["maxSteps"]), int(hp["warmupSteps"])
    if warmup > steps:
        print(f"Mol-1 finetune: warmupSteps {warmup} is past maxSteps {steps}, so it is lowered to {steps}.", flush=True)
        warmup = steps
    return [
        sys.executable, "-m", os.environ.get("MOL1_TRAIN_MODULE", "mol.runner.train"),
        "--model_name", "mol-1-base", "--run_name", "mol_finetune", "--seed", "42", "--base_dir", str(work / "run"),
        "--dtype", "bf16", "--project", "Mol-1", "--use_wandb", "true",
        "--diffusion_batch_size", str(int(hp["diffusionSamples"])), "--log_interval", str(LOG_INTERVAL),
        "--checkpoint_interval", str(steps + 1),
        "--ema_decay", "0.999", "--train_crop_size", str(int(hp["cropSize"])), "--max_steps", str(steps),
        "--warmup_steps", str(warmup), "--lr", repr(float(hp["learningRate"])),
        "--model.N_cycle", "4", "--sample_diffusion.N_step", "20",
        "--load_checkpoint_path", f"{MOL_ROOT_DIR}/checkpoint/mol-1-base.pt",
        "--load_params_only", "true", "--load_strict", "true",
        "--data.train_sets", TRAIN_SET,
        f"--data.{TRAIN_SET}.base_info.bioassembly_dict_dir", str(work / "data" / "bioassembly"),
        f"--data.{TRAIN_SET}.base_info.indices_fpath", str(work / "data" / "indices.csv"),
        *msa_args,
        "--data.msa.enable_rna_msa", "false", "--data.template.enable_prot_template", "false",
        "--data.test_sets", "", "--eval_interval", "-1",
        *kernels,
    ]


def run_train(cmd: list[str], log: Path) -> int:
    env = {**os.environ, "MOL_ROOT_DIR": MOL_ROOT_DIR,
           "PYTHONPATH": os.pathsep.join(filter(None, [str(APP / "mol1_shims"), str(APP), os.environ.get("PYTHONPATH", "")]))}
    with open(log, "w", encoding="utf-8", errors="replace") as handle:
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=env, text=True,
                                errors="replace", bufsize=1)
        assert proc.stdout is not None
        for line in proc.stdout:
            handle.write(line)
            sys.stdout.write(line)
            sys.stdout.flush()
        return proc.wait()


def last_objective_record() -> tuple[int | None, dict[str, float]]:
    """(step, every metric logged at that step) of the newest metrics line carrying the objective."""
    path = metrics_file()
    found: dict | None = None
    if path.exists():
        for line in path.read_text().splitlines():
            try:
                record = json.loads(line)
            except ValueError:
                continue
            if isinstance(record, dict) and record.get("step") is not None and record.get(OBJECTIVE[0]) is not None:
                found = record
    if found is None:
        return None, {}
    step = int(found["step"])
    metrics = {k: v for k, v in found.items() if k not in ("time", "step") and isinstance(v, (int, float))}
    return step, metrics


def run(hp: dict) -> None:
    work = Path(os.environ.get("MOL1_WORK_DIR", "/tmp/mol1_ft_work"))
    inputs = work / "inputs"
    shutil.rmtree(work, ignore_errors=True)  # a reused worker must not train on a previous job's data
    for directory in (inputs, work / "data"):
        directory.mkdir(parents=True)

    training_zip = _env("trainingDataFile")
    if not training_zip or not Path(training_zip).is_file() or Path(training_zip).stat().st_size == 0:
        raise SystemExit("TamarindInputError: no training data was uploaded. Upload a zip of mmCIF (.cif or .cif.gz) files.")
    keep = bool(hp["keepAsGiven"])
    require_reference_data()

    # 1. Structures: unzip flat, then upstream's data prep (assembly 1, AlphaFold 3 training filters unless -d).
    _stage("stage", "--structures-zip", training_zip, "--out", str(work / "structures"))
    n_struct = sum(1 for p in (work / "structures").iterdir() if p.is_file())
    nproc = min(os.cpu_count() or 2, 8)
    prep_cmd = [sys.executable, os.environ.get("MOL1_PREPARE_SCRIPT", str(APP / "prepare_training_data.py")), "-i", str(work / "structures"),
                "-b", str(work / "data" / "bioassembly"), "-o", str(work / "data" / "indices.csv"),
                "-c", f"{MOL_ROOT_DIR}/common/clusters-by-entity-40.txt", "-n", str(nproc)]
    if keep:
        prep_cmd.append("-d")
    prep_log = work / "prepare.log"
    with open(prep_log, "w") as handle:
        rc = subprocess.run(prep_cmd, stdout=handle, stderr=subprocess.STDOUT, check=False).returncode
    if rc != 0:
        print("".join(prep_log.read_text(errors="replace").splitlines(keepends=True)[-20:]), file=sys.stderr)
        # Upstream's prep does not name the file it choked on: find it, and mark it an input error only when one is found.
        _stage("diagnose-prep", "--structures-dir", str(work / "structures"), *(["--keep-as-given"] if keep else []))
        raise RuntimeError(f"Mol-1 finetune: preparing the structures failed (rc={rc}).")
    print("".join(prep_log.read_text(errors="replace").splitlines(keepends=True)[-3:]), end="", flush=True)
    # Prep can exit 0 having indexed nothing, with the reason only in its log (it swallows per-structure
    # exceptions). The tail above is 3 lines, so echo the WHOLE log before check-prepared reports that the
    # structures failed the filters -- otherwise the real cause never reaches the job's output.
    indices = work / "data" / "indices.csv"
    if not indices.exists() or len(indices.read_text(errors="replace").splitlines()) <= 1:
        print(f"--- {prep_log.name} (nothing was indexed) ---\n"
              + prep_log.read_text(errors="replace").rstrip() + "\n--- end ---", file=sys.stderr, flush=True)
    _stage("check-prepared", "--indices-csv", str(indices))

    # 2. Optional MSAs: only the sequences the user supplied an alignment for; the rest train single-sequence.
    msa_args = ["--data.msa.enable_prot_msa", "false"]
    n_msa = 0
    msa_zip = _env("msaFile")
    if msa_zip and Path(msa_zip).is_file() and Path(msa_zip).stat().st_size > 0:
        _stage("msa-index", "--msa-zip", msa_zip, "--bioassembly-dir", str(work / "data" / "bioassembly"),
               "--work", str(work), "--out", str(work / "data" / "msa"))
        index = work / "data" / "msa" / "seq_to_msa_dir.json"
        if index.exists() and index.stat().st_size > 0:
            n_msa = len(json.loads(index.read_text()))
            msa_args = ["--data.msa.enable_prot_msa", "true", "--data.msa.prot_seq_or_filename_to_msadir_jsons", str(index),
                        "--data.msa.prot_msadir_raw_paths", str(work / "data" / "msa")]

    # 3. Train. The final step always writes N.pt and N_ema_0.999.pt; no step before it saves.
    print(f"Mol-1 finetune: {n_struct} structure file(s), {n_msa} sequence(s) with an MSA, {hp['maxSteps']} steps, "
          f"crop {hp['cropSize']}, {hp['diffusionSamples']} diffusion samples, lr {hp['learningRate']}.", flush=True)
    tm.base_model("mol-1-base")  # the only weights in the image (train_command: --model_name, --load_checkpoint_path)
    kernels = ["--triangle_attention", "cuequivariance", "--triangle_multiplicative", "cuequivariance"]
    log = work / "train.log"
    rc = run_train(train_command(work, hp, msa_args, kernels), log)
    text = log.read_text(errors="replace")
    # The cuequivariance kernels can fail on an unseen GPU or driver: retry once on the PyTorch kernels.
    if rc != 0 and not OOM_RE.search(text) and KERNEL_RE.search(text):
        print(f"MOL1_TORCH_KERNEL_RETRY: training failed on the default kernels (rc={rc}); retrying once on the PyTorch "
              "triangle kernels", file=sys.stderr, flush=True)
        shutil.rmtree(work / "run", ignore_errors=True)
        log = work / "train_torch_kernels.log"
        rc = run_train(train_command(work, hp, msa_args, ["--triangle_attention", "torch", "--triangle_multiplicative", "torch"]),
                       log)
        text = log.read_text(errors="replace")
    if rc != 0:
        if OOM_RE.search(text):
            raise RuntimeError(f"CUDA out of memory: Mol-1 training ran out of GPU memory (rc={rc}). Lower the crop size or "
                               "the diffusion samples.")
        raise RuntimeError(f"Mol-1 training failed (rc={rc}); see the log above.")

    # 4. Register the newest EMA weights as the model: ONE checkpoint, written at the last logged step so the model
    # carries the training loss of the weights it holds.
    step, metrics = last_objective_record()
    if step is None:
        raise RuntimeError("the trainer reported no train/loss.avg (no `train metrics` line), so there is no objective")
    meta = {"baseModel": "mol-1", "maxSteps": int(hp["maxSteps"]), "learningRate": float(hp["learningRate"]),
            "warmupSteps": min(int(hp["warmupSteps"]), int(hp["maxSteps"])), "cropSize": int(hp["cropSize"]),
            "diffusionSamples": int(hp["diffusionSamples"]), "keepStructuresAsGiven": keep, "numStructures": n_struct,
            "msaSequences": n_msa}

    def save(path: Path) -> None:
        mol1_stage.finalize(str(work / "run"), str(path), meta)

    tm_track.save_checkpoint(step, metrics, save, sidecar={"tool": TOOL, "format": 1, **meta})
    tm_track.log_final({OBJECTIVE[0]: metrics.get(OBJECTIVE[0])}, best_step=step)
    tail = "\n".join(text.splitlines()[-200:])
    (Path(tm.run_dir()) / "train.log").write_text(tail + "\n")
    shutil.rmtree(work / "run", ignore_errors=True)
    print(f"Mol-1 finetune: registered the weights at step {step} ({OBJECTIVE[0]} {metrics.get(OBJECTIVE[0])}).", flush=True)


if __name__ == "__main__":
    main()
