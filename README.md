# Mol-1 Finetuning

Finetune [Mol-1](https://github.com/molence/Mol-1), an AlphaFold 3-class all-atom co-folding model, on your own mmCIF
structures on Tamarind, watch the training loss live, and predict complexes with the finetuned weights. Open source; fork
it to change the training.

## What it trains

Upstream's recipe (`python -m mol.runner.train`) starting from the Mol-1 base weights, on a zip of mmCIF structures
(`.cif` or `.cif.gz`; protein, DNA, RNA and ligand chains). The tool runs upstream's data preparation first (assembly 1,
water and clash removal, AlphaFold 3 training filters, large assemblies cropped around one interface), unless
`keepAsGiven` is on for predicted or designed structures. Optional alignments (a zip of `.a3m`, one per protein sequence,
first record = a sequence from your structures) are indexed by sequence; a sequence without one trains single-sequence.
Every structure needs a unique `_entry.id`.

| Input | Meaning |
|---|---|
| `trainingDataFile` | Zip of mmCIF files (required). |
| `msaFile` | Optional zip of `.a3m` alignments. |

## Settings

| Setting | Type | Default | Range | Meaning |
|---|---|---|---|---|
| `maxSteps` | int | 200 | 1 to 2000 | Optimizer steps. Upstream's full recipe runs 100,000. A run is stopped at 24 hours. |
| `learningRate` | float | 0.001 | 1e-6 to 1e-2 | Peak learning rate after warm-up. |
| `warmupSteps` | int | 20 | 0 to 2000 | Lowered to `maxSteps` when larger. |
| `cropSize` | int | 384 | 64 to 512 | Tokens per training sample. |
| `diffusionSamples` | int | 16 | 1 to 32 | Diffusion samples per structure per step (upstream's recipe: 48). |
| `keepAsGiven` | bool | false | | Skip the assembly expansion and PDB training filters. |

Fixed, as in the built-in tool: seed 42, bf16, EMA 0.999, `N_cycle` 4, 20 diffusion steps, log interval 10, MSA only for
sequences you supplied, templates and RNA MSAs off.

## What it reports

**No held-out validation: ranked on the training signal.** The built-in tool trains with `--data.test_sets ""` and so does
this one; nothing here invents a split. Live: `train/<loss>.avg` for every loss the trainer reports (`train/loss.avg` is the
objective, minimised; each value is the mean over the last 10 steps) and `train/lr`, every 10 steps, reported through a
`wandb` stand-in (`mol1_shims/wandb.py`) that upstream's own `--use_wandb true` path imports, so upstream's code is not
patched. A low `train/loss.avg` measures fit to your structures and says nothing about generalisation.

Checkpoint: one, at the last logged step. Upstream saves only at the final step (each save also holds the optimizer state,
several times the weights), so the registered model is the final EMA weights, `model.pt` (`{"model", "step"}` only), with
`tamarind_sidecar.json` (the run's settings and counts). The final loss is logged at that step with `log_final`.

## Serving the model

A plain `Mol1Predictor` class (config.json declares the block by hand because the structure files it writes cannot be
declared by a decorator). It predicts **one complex** per call with the finetuned weights; base-model runs and the
constraint model stay on the built-in `mol-1` tool (a finetuned model cannot be combined with the constraint model).

Inputs: `sequence` (protein chains separated by `:`), `dna`, `rna`, `ligands`, `modifications`, `bonds`, `cyclicPeptide`,
`useMSA`, `numSamples` (5), `numSeeds` (1), `seed`, `numRecycles` (10), `diffusionSteps` (200), `outputType` (`pdb` or
`mmcif`). Chains are lettered A, B, C ... in the order protein chains, DNA, RNA, ligands.

* `sequence`, `dna`, `rna`: every letter must be one Mol-1's featurizer maps, otherwise the run is refused at the start naming the
  letter (upstream stops on it with a bare `KeyError`): protein, the 20 amino acids and `X`; DNA, `A C G T` plus `N` or `X` (unknown base)
  and `I` (inosine); RNA, `A C G U` plus `N`, `X`, `I`. Letters must be uppercase: the featurizer's tables have no lowercase entries, so `acgt`
  is refused rather than forwarded to fail inside `mol pred`. As in the built-in tool, `U` in DNA and `T` in RNA are refused with their own message.
* `ligands`: CCD codes (up to 3 characters) or SMILES, one per line or separated by `:`; write a 4 or 5 character CCD code
  as `CCD:XXXXX`. As in the built-in tool, a token of up to 3 characters that looks like a CCD code is read as one.
* `modifications`: one `CHAIN:POSITION:CCD` per line, for example `A:12:SEP`; the code is 1 to 5 letters or digits (any case), checked for form
  only, so a well-formed code that is not in the Chemical Component Dictionary the image ships is still stopped by Mol-1 itself with its own
  message once the model has loaded. `bonds`: one
  `CHAIN:INDEX:ATOM CHAIN:INDEX:ATOM` per line, for example `A:12:SG B:1:C1` (not to a SMILES ligand; chain, index and atom name must all be given). Positions count from 1 and must
  name a residue of that chain (a ligand has one position, 1): `A:0:SEP` or a position past the end is refused at the start. The built-in tool
  passed them on, and upstream then applied position 0 to the last residue (modifications) or stopped after loading the model (bonds).
* `useMSA` (default on): the platform aligns each protein chain before the run (the `sequence` input is flagged
  `usesMsa`) and delivers `msas/<n>.a3m`; each protein chain must have one, as in the built-in tool. Off: single-sequence.

Outputs: `predictions.csv` with `model, ptm, iptm, plddt, gpde, has_clash, ranking_score, filename` (one row per
structure, `numSeeds` x `numSamples` rows), the structures `result_<i>.pdb` or `.cif`, `result_<i>_summary_confidence.json`
and `result_<i>_full_data.json`. A sample with NaN values (a bf16 failure still writes every file) is listed in
`nonfinite_samples_note.txt`; if all are NaN the run fails.

## Differences from the built-in Tamarind tool

* **Memory 48Gi** (the built-in tool used 40Gi, which custom tools cannot declare). GPU L40S, 4 CPUs, 24 h timeout
  (`maxSteps` is capped at 2000 as in the built-in form).
* One checkpoint at the end carries the model so its metrics are on the model card; the built-in tool saved the same file.
* Training metrics are reported through the `wandb` stand-in (`--use_wandb true`); the built-in tool passed `--use_wandb false`.
* The training steps run in Python (`train.py`) instead of a bash wrapper; the data preparation, MSA indexing and packaging
  helpers are the built-in tool's, unchanged (`mol1_stage.py`, `prepare_training_data.py`).
* The predictor drops what needs the platform's own plumbing: the per-chain-pair ipSAE / pDockQ columns (`runIpsae`), the
  `result.csv` (its scores are the rows of `predictions.csv`), templates (the run has no network) and the OOM GPU ladder
  (the predictor runs on one L40S). The website form's `molecules` list, uploaded chain pairs and restraint inputs are
  replaced by the flat `sequence` / `dna` / `rna` / `ligands` inputs above.
* Removed from the image: the ptxas replacement that only matters for the RTX PRO 6000 (not an SDK GPU), and the template
  search database.

## Upstream and licences

Upstream: [molence/Mol-1](https://github.com/molence/Mol-1) @ `e6e64866ee89640a91cef7ee777a85f1d8be03bb`, Apache-2.0 (code).
Weights and reference data: `mol-1-base.pt` (2.2 GB) and `common.tar.gz`, downloaded at image build from the release host
upstream's README links (`mol-1-release.oss-cn-shanghai.aliyuncs.com`), pinned by size and CRC-64 read from the objects on
2026-12-01. **Nobody has stated a licence for the weights**: upstream's README and the Tamarind mirror both say the
checkpoint's terms are not stated separately. Do not publish an image or repo that redistributes them before that is read.

## Develop locally (CPU, no Docker, no GPU)

```bash
uv run --python 3.12 --with pytest --with biopython --with rdkit --with pyyaml --with torch \
  --extra-index-url https://download.pytorch.org/whl/cpu --index-strategy unsafe-best-match \
  --with https://github.com/Tamarind-Bio/tamarind-cli/archive/23aa8b33d5e0af24c53518a4eb9739329696eecf.tar.gz \
  pytest tests -q
```

The tests run the real `train.py` and `predictor.py` against stand-ins for the trainer, upstream's data-prep script and
`mol pred` (the real model needs the 2.2 GB checkpoint and a GPU). `tm_track.py` and `dev/check_conformance.py` are shared
across the Tamarind finetuning repos and identical in each.
