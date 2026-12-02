"""Predict a complex with a model this tool trained: the built-in `mol-1` tool, finetuned weights only.

Ported from tamarind-utils 902329d6fde8543587ff656785029af3b68cfbf8: tool_scripts/run-mol-1.sh (the `mol pred` call, the
weights safety check, the kernel retry, flattening and the cif to pdb conversion) and Outputs.process_mol_1 in
process_outputs.py (the NaN gate, the sample numbering and the scores table). The input translation is mol1_input.py.

One call = one complex: `numSeeds` x `numSamples` structures. The structure files and the confidence JSON are written
into the run directory (/app/out) and declared in config.json (`finetune.predictor.producedOutputs`); the scores are the
rows of predictions.csv, which the SDK writes from what predict() returns.

Base-weights runs, the constraint model and ipSAE/pDockQ columns are not here: they stay on the built-in `mol-1` tool.
This class is plain (no @tm decorator): config.json declares the block by hand because a decorator cannot declare files.
"""

from __future__ import annotations

import json
import math
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import tamarind as tm

import mol1_input

MODEL_FILENAME = "model.pt"
SIDECAR_NAME = "tamarind_sidecar.json"
OOM_RE = re.compile(
    r"out of memory|OutOfMemoryError|RESOURCE_EXHAUSTED|OOM when allocating tensor|OOM for query_id|CUBLAS_STATUS_ALLOC_FAILED|"
    r"CUBLAS_STATUS_NOT_INITIALIZED|CUDNN_STATUS_ALLOC_FAILED", re.IGNORECASE)
KERNEL_RE = re.compile(r"cuequivariance|triton|ptxas|no kernel image|CUDA error|nvrtc|illegal memory|undefined symbol", re.IGNORECASE)
ATOM_SITE_NUMERIC = ("_atom_site.Cartn_x", "_atom_site.Cartn_y", "_atom_site.Cartn_z", "_atom_site.occupancy",
                     "_atom_site.B_iso_or_equiv")
METRICS = ("ptm", "iptm", "plddt", "gpde", "has_clash", "ranking_score")
PLATFORM_MSA_DIR = "/app/inputs/msas"  # the platform's per-chain alignments: 1.a3m, 2.a3m, ... (usesMsa)


class Mol1Predictor:
    def load(self, artifact_dir) -> None:
        directory = Path(artifact_dir)
        self.model_path = directory / MODEL_FILENAME
        if not self.model_path.is_file():
            raise FileNotFoundError(f"{self.model_path} is missing: this directory was not written by tamarind-finetune-mol-1")
        sidecar = directory / SIDECAR_NAME
        self.sidecar = json.loads(sidecar.read_text()) if sidecar.is_file() else {}

    def predict(self, inputs: dict) -> list[dict]:
        sequence = _input(inputs, "sequence", "")
        use_msa = _truthy(_input(inputs, "useMSA", True), default=True)
        num_samples = _count(_input(inputs, "numSamples", 5), "numSamples")
        num_cycles = _count(_input(inputs, "numRecycles", 10), "numRecycles")
        diffusion_steps = _count(_input(inputs, "diffusionSteps", 200), "diffusionSteps")
        output_type = str(_input(inputs, "outputType", "pdb") or "pdb").strip().lower()
        ext = "pdb" if output_type == "pdb" else "cif"
        seeds = mol1_input.resolve_seeds(_input(inputs, "seed", None), _input(inputs, "numSeeds", 1))

        work = Path(os.environ.get("MOL1_WORK_DIR", "/tmp/mol1_pred_work"))
        shutil.rmtree(work, ignore_errors=True)
        work.mkdir(parents=True)
        out = Path(tm.run_dir())
        for stale in [*out.glob("result_*"), out / "nonfinite_samples_note.txt"]:
            if stale.is_file():
                stale.unlink()

        msa_paths = self._stage_msas(sequence, work) if use_msa else {}
        job, _ = mol1_input.build_job(
            sequence=sequence, dna=_input(inputs, "dna", ""), rna=_input(inputs, "rna", ""),
            ligands=_input(inputs, "ligands", ""), modifications=_input(inputs, "modifications", ""),
            bonds=_input(inputs, "bonds", ""), cyclic_peptide=_truthy(_input(inputs, "cyclicPeptide", False)),
            msa_paths=msa_paths, seeds=seeds)
        (work / "result.json").write_text(json.dumps([job], indent=2))
        print(f"Wrote Mol-1 input JSON result.json ({len(job['sequences'])} entities, seeds {seeds})", flush=True)

        self._check_weights()
        base = [self._mol(), "pred", "-i", "result.json", "-o", "out_tmp", "--use_seeds_in_json", "true",
                "-e", str(num_samples), "-c", str(num_cycles), "-p", str(diffusion_steps), "--dtype", "bf16",
                "--enable_tf32", "false", "--use_msa", "true" if use_msa else "false", "--use_template", "false",
                "--need_atom_confidence", "true", "--device", "auto", "--load_checkpoint_path", str(self.model_path)]
        print("Mol-1: running the finetuned model.", flush=True)
        rc, log = _run(base, work, "predict.log")
        n_cif = len(list((work / "out_tmp").glob("**/*_sample_*.cif")))
        # No structure and not an OOM: the cuequivariance kernels can fail on an unseen GPU or driver, retry once on torch.
        if n_cif == 0 and not OOM_RE.search(log) and KERNEL_RE.search(log):
            print(f"MOL1_TORCH_KERNEL_RETRY: no structures from the default kernels (rc={rc}); retrying once on the "
                  "PyTorch triangle kernels", file=sys.stderr, flush=True)
            shutil.rmtree(work / "out_tmp", ignore_errors=True)
            rc, log = _run([*base, "--trimul_kernel", "torch", "--triatt_kernel", "torch"], work, "predict_torch_kernels.log")
            n_cif = len(list((work / "out_tmp").glob("**/*_sample_*.cif")))
        if n_cif == 0:
            if OOM_RE.search(log):
                raise RuntimeError(f"CUDA out of memory: mol pred produced no output (rc={rc}). Likely OOM on this GPU.")
            raise RuntimeError(f"mol pred produced no structures (rc={rc}); see the mol error above.")
        if rc != 0:
            raise RuntimeError(f"mol pred exited rc={rc} despite producing {n_cif} sample cif(s); refusing this run.")

        tags = flatten(work / "out_tmp", work / "flat")
        return process(tags, work / "flat", out, ext)

    # -- helpers ---------------------------------------------------------------------------------------------

    def _mol(self) -> str:
        return shutil.which("mol") or str(Path(sys.executable).with_name("mol"))

    def _check_weights(self) -> None:
        """`mol pred` loads a checkpoint with weights_only=False (a pickle that can run code), so only run a file that
        also loads as plain tensors, which is all a model this tool saved holds."""
        check = subprocess.run(
            [sys.executable, "-c", "import sys, torch; torch.load(sys.argv[1], map_location='cpu', weights_only=True)",
             str(self.model_path)], capture_output=True, text=True, check=False)
        if check.returncode != 0:
            print(check.stderr[-600:], file=sys.stderr)
            raise mol1_input.TamarindInputError("the selected model is not a Mol-1 model file (it holds more than weights).")

    def _stage_msas(self, sequence, work: Path) -> dict[int, str]:
        """Per protein chain, the platform's alignment for it staged where `mol pred` and its template search look
        (`msa_stage/<n>/non_pairing.a3m`, absolute path). With the MSA on, every protein chain needs one: otherwise
        `mol pred` would call the ColabFold server, which the run cannot reach (run-mol-1.sh)."""
        msa_dir = Path(os.environ.get("TAMARIND_MSA_DIR") or PLATFORM_MSA_DIR)
        parts = str(sequence or "").split(":")
        paths: dict[int, str] = {}
        missing: list[str] = []
        staged: dict[str, str] = {}
        protein_index = 0
        for raw_index, part in enumerate(parts):
            if not part.strip():
                continue
            src = msa_dir / f"{raw_index + 1}.a3m"
            if not src.is_file() or src.stat().st_size == 0:
                missing.append(part.strip()[:24])
            else:
                key = str(src.resolve())
                if key not in staged:
                    dst_dir = work / "msa_stage" / str(len(staged))
                    dst_dir.mkdir(parents=True, exist_ok=True)
                    dst = dst_dir / "non_pairing.a3m"
                    shutil.copyfile(src, dst)
                    staged[key] = str(dst.resolve())
                paths[protein_index] = staged[key]
            protein_index += 1
        if missing:
            raise mol1_input.TamarindInputError(
                "Mol-1 needs an alignment for every protein chain while Use MSA is on, and these chains have none: "
                f"{missing}. Turn Use MSA off, or retry (the platform computes the alignments before the run).")
        return paths


def _input(inputs: dict, name: str, default):
    """A declared input: the inputs.json value, else the environment variable of the same name (non-file inputs can
    arrive only in the environment, tamarind-cli #56), else the default."""
    value = inputs.get(name)
    if value is None or (isinstance(value, str) and not value.strip()):
        value = os.environ.get(name)
    return default if value is None or (isinstance(value, str) and not value.strip()) else value


def _truthy(value, default: bool = False) -> bool:
    if isinstance(value, bool):
        return value
    token = str(value).strip().lower()
    if token in ("true", "1", "yes"):
        return True
    if token in ("false", "0", "no", "none", "null"):
        return False
    return default


def _count(value, name: str) -> int:
    try:
        number = int(float(value))
    except (TypeError, ValueError):
        raise mol1_input.TamarindInputError(f"{name} must be a non-negative integer, got: {value}") from None
    if number < 1:
        raise mol1_input.TamarindInputError("numSamples, numRecycles and diffusionSteps must be at least 1.")
    return number


def _run(cmd: list[str], cwd: Path, log_name: str) -> tuple[int, str]:
    env = {**os.environ, "NO_PROXY": "127.0.0.1,localhost"}
    with open(cwd / log_name, "w", encoding="utf-8", errors="replace") as handle:
        proc = subprocess.Popen(cmd, cwd=cwd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                                errors="replace", bufsize=1)
        assert proc.stdout is not None
        for line in proc.stdout:
            handle.write(line)
            sys.stdout.write(line)
            sys.stdout.flush()
        rc = proc.wait()
    return rc, (cwd / log_name).read_text(errors="replace")


# ------------------------------------------------------------------------------------------------ outputs


def flatten(out_tmp: Path, flat: Path) -> list[str]:
    """out_tmp/<name>/seed_<s>/predictions/<name>_{,summary_confidence_,full_data_}sample_<r> to
    flat/result_seed-<s>_sample-<r>{.cif,_summary_confidence.json,_full_data.json}; returns the `seed-<s>_sample-<r>` tags."""
    flat.mkdir(parents=True, exist_ok=True)
    tags = []
    for seed_dir in sorted(out_tmp.glob("*/seed_*")):
        if not seed_dir.is_dir():
            continue
        seed = seed_dir.name[len("seed_"):]
        for cif in sorted((seed_dir / "predictions").glob("*_sample_*.cif")):
            match = re.search(r"^(.*)_sample_(\d+)\.cif$", cif.name)
            if not match:
                continue
            stem, rank = match.group(1), match.group(2)
            tag = f"seed-{seed}_sample-{rank}"
            shutil.copyfile(cif, flat / f"result_{tag}.cif")
            for kind, suffix in (("summary_confidence", "_summary_confidence"), ("full_data", "_full_data")):
                source = cif.parent / f"{stem}_{kind}_sample_{rank}.json"
                if source.is_file():
                    shutil.copyfile(source, flat / f"result_{tag}{suffix}.json")
            tags.append(tag)
    return tags


def _is_nonfinite_number(token: str) -> bool:
    try:
        return not math.isfinite(float(token))
    except ValueError:
        return False


def structure_has_nonfinite(path: Path) -> bool:
    """True when an ATOM/HETATM record has a NaN or infinite coordinate, occupancy or B-factor (process_outputs
    `_structure_has_nonfinite`; reads the numeric columns only)."""
    cif_cols: list[str] = []
    with open(path, errors="replace") as handle:
        for line in handle:
            if line.startswith("_atom_site."):
                cif_cols.append(line.split()[0])
                continue
            if not line.startswith(("ATOM", "HETATM")):
                continue
            if cif_cols:
                parts = line.split()
                idx = [cif_cols.index(c) for c in ATOM_SITE_NUMERIC if c in cif_cols]
                if any(i < len(parts) and _is_nonfinite_number(parts[i]) for i in idx):
                    return True
            elif any(_is_nonfinite_number(line[a:b].strip()) for a, b in ((30, 38), (38, 46), (46, 54), (54, 60), (60, 66))):
                return True
    return False


def json_has_nonfinite(node) -> bool:
    if isinstance(node, float):
        return not math.isfinite(node)
    if isinstance(node, dict):
        return any(json_has_nonfinite(v) for v in node.values())
    if isinstance(node, list):
        return any(json_has_nonfinite(v) for v in node)
    return False


def process(tags: list[str], flat: Path, out: Path, ext: str) -> list[dict]:
    """Number the samples 0..N-1 (sorted by seed, then sample), write them as out/result_<i>.<ext> with their JSON, and
    return the scores rows. A sample that is NaN (a bf16 failure still writes every file and exits 0) is flagged: all
    NaN fails the run, some NaN are listed in nonfinite_samples_note.txt."""
    if not tags:
        raise RuntimeError("no Mol-1 structures were produced")
    order = sorted(tags, key=lambda t: [int(x) for x in re.findall(r"\d+", t)])
    if ext == "pdb":
        from cif_to_pdb import convert_cif_to_pdb_biopython  # lazy: imports Biopython

        for tag in order:
            convert_cif_to_pdb_biopython(str(flat / f"result_{tag}.cif"), str(flat / f"result_{tag}.pdb"))
    out.mkdir(parents=True, exist_ok=True)
    bad, rows = [], []
    for i, tag in enumerate(order):
        structure = flat / f"result_{tag}.{ext}"
        summary = flat / f"result_{tag}_summary_confidence.json"
        full = flat / f"result_{tag}_full_data.json"
        metrics = dict.fromkeys(METRICS)
        broken = structure_has_nonfinite(structure)
        if summary.is_file():
            try:
                data = json.loads(summary.read_text())
                broken = broken or json_has_nonfinite(data)
                for key in METRICS:
                    metrics[key] = data.get(key)
            except ValueError as exc:
                print(f"Error reading {summary.name}: {exc}", flush=True)
        if broken:
            bad.append(i)
        shutil.copyfile(structure, out / f"result_{i}.{ext}")
        if summary.is_file():
            shutil.copyfile(summary, out / f"result_{i}_summary_confidence.json")
        if full.is_file():
            shutil.copyfile(full, out / f"result_{i}_full_data.json")
        rows.append({"model": i, **metrics, "filename": f"result_{i}.{ext}"})
    if len(bad) == len(order):
        raise RuntimeError(
            f"Mol-1 finished, but all {len(order)} predicted samples contain invalid (NaN) values, so there are no usable "
            "structures. This is a numerical failure in the model run, not a problem with your input. Please rerun the "
            "job; the failure is intermittent. If it repeats, contact support.")
    if bad:
        note = (f"{len(bad)} of {len(rows)} samples contain invalid (NaN) values and should be disregarded: "
                + ", ".join(f"result_{i}" for i in bad) + ". The other samples are unaffected.")
        (out / "nonfinite_samples_note.txt").write_text(note + "\n")
        print(f"Mol-1 NaN samples: {note}", flush=True)
    return rows
