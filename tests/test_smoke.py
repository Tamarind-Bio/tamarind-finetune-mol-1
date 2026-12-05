"""CPU smoke of the REAL train.py and predictor.py against a stand-in for Mol-1 (tests/fake_mol, tests/fake_prepare.py,
tests/fake_mol_cli.py). The real model needs a 2.2 GB checkpoint and a GPU, so what is stubbed is exactly: the trainer
(`python -m mol.runner.train`), upstream's data-prep script, and the `mol pred` CLI. Everything else runs for real: the zip
staging and entry-id checks, the MSA index, the wandb stand-in that forwards metrics, the checkpoint, the conformance
checker, the input translation, MSA staging, flattening, the NaN gate and the pdb conversion. Fixtures are built here.
"""

import csv
import gzip
import json
import os
import stat
import subprocess
import sys
import zipfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
TESTS = ROOT / "tests"


def _run(cmd, **kwargs) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, check=False, capture_output=True, text=True, cwd=ROOT, **kwargs)


@pytest.fixture
def env(tmp_path):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    exe = bin_dir / "mol"
    exe.write_text(f'#!/bin/sh\nexec "{sys.executable}" "{TESTS / "fake_mol_cli.py"}" "$@"\n')
    exe.chmod(exe.stat().st_mode | stat.S_IEXEC)
    return {
        **os.environ,
        "PATH": f"{bin_dir}{os.pathsep}{os.environ['PATH']}",
        "PYTHONPATH": str(TESTS / "fake_mol"),
        "MOL1_PREPARE_SCRIPT": str(TESTS / "fake_prepare.py"),
        "MOL1_WORK_DIR": str(tmp_path / "work"),
        "TAMARIND_HYPERPARAMETERS": "",
        "FAKE_MOL_RECORD": str(tmp_path / "record.json"),
    }


def make_zip(path: Path, members: dict[str, str]) -> Path:
    with zipfile.ZipFile(path, "w") as archive:
        for name, text in members.items():
            archive.writestr(name, text)
    return path


def cif_with_entry(entry: str) -> str:
    return f"data_{entry}\n_entry.id {entry}\n#\n"


def train(tmp_path: Path, env: dict, members: dict[str, str] | None = None, msa: dict[str, str] | None = None, **settings):
    members = members if members is not None else {"a1.cif": cif_with_entry("a1"), "b2.cif": cif_with_entry("b2")}
    run_env = {**env, "TAMARIND_RUN_DIR": str(tmp_path / "run"),
               "trainingDataFile": str(make_zip(tmp_path / "train.zip", members)),
               "maxSteps": "30", "warmupSteps": "5", **{k: str(v) for k, v in settings.items()}}
    if msa is not None:
        run_env["msaFile"] = str(make_zip(tmp_path / "msa.zip", msa))
    return _run([sys.executable, "train.py"], env=run_env)


def registered_dir(run_dir: Path) -> Path:
    records = [json.loads(line) for line in (run_dir / "checkpoints.jsonl").read_text().splitlines() if line.strip()]
    live = [r for r in records if (run_dir / r["path"]).is_dir() and any((run_dir / r["path"]).iterdir())]
    return run_dir / min(live, key=lambda r: r["metrics"].get("train/loss.avg", 0))["path"]


def test_config_defaults_match_the_declared_defaults():
    import train as train_module

    hyperparameters = json.loads((ROOT / "config.json").read_text())["finetune"]["hyperparameters"]
    assert {k: v["default"] for k, v in hyperparameters.items()} == train_module.DEFAULTS


def test_training_reports_registers_one_checkpoint_and_the_predictor_serves_it(tmp_path, env):
    msa = {"one.a3m": ">q\nACDEFGHIK\n>h\nACDEFGHIK\n", "stray.a3m": ">q\nWWWWWW\n"}
    done = train(tmp_path, env, msa=msa)
    assert done.returncode == 0, done.stdout[-3000:] + done.stderr[-3000:]
    assert "1 protein sequence(s) have an MSA; 1 a3m file(s) matched none" in done.stdout
    assert "1 sequence(s) with an MSA" in done.stdout
    run_dir = tmp_path / "run"

    check = _run([sys.executable, "dev/check_conformance.py", str(run_dir), "--objective", "train/loss.avg:min",
                  "--require-file", "tamarind_sidecar.json", "--require-file", "model.pt"])
    assert check.returncode == 0, check.stdout + check.stderr

    metrics = [json.loads(line) for line in (run_dir / "metrics.jsonl").read_text().splitlines() if line.strip()]
    names = {key for record in metrics for key in record}
    assert {"train/loss.avg", "train/lr"} <= names, "the wandb stand-in did not forward the trainer's metrics"
    stepped = [r["step"] for r in metrics if "train/loss.avg" in r and "step" in r]
    # every 10th step, and the last one twice (log_final repeats the objective at the registered step)
    assert stepped == [9, 19, 29, 29]

    weights = registered_dir(run_dir)
    sidecar = json.loads((weights / "tamarind_sidecar.json").read_text())
    assert sidecar["baseModel"] == "mol-1" and sidecar["numStructures"] == 2 and sidecar["msaSequences"] == 1
    import torch

    saved = torch.load(weights / "model.pt", map_location="cpu", weights_only=True)
    assert set(saved) == {"model", "step"}, "only the EMA weights ship, not the optimizer state"
    assert not (tmp_path / "work" / "run").exists(), "the large run directory is removed"

    # predictor: two chains with MSAs, a CCD ligand, a SMILES ligand, 2 seeds x 3 samples
    msa_dir = tmp_path / "msas"
    msa_dir.mkdir()
    (msa_dir / "1.a3m").write_text(">q\nACDEFGHIK\n")
    (msa_dir / "2.a3m").write_text(">q\nLMNPQRS\n")
    out = tmp_path / "preds.csv"
    pred_env = {**env, "TAMARIND_RUN_DIR": str(tmp_path / "predrun"), "TAMARIND_MSA_DIR": str(msa_dir),
                "MOL1_WORK_DIR": str(tmp_path / "predwork")}
    served = _run([sys.executable, "-m", "tamarind.finetune", "predict", "--predictor", "predictor.py:Mol1Predictor",
                   "--weights", str(weights), "--out", str(out), "--input", "sequence=ACDEFGHIK:LMNPQRS",
                   "--input", "ligands=ATP:CC(=O)O", "--input", "numSeeds=2", "--input", "numSamples=3", "--input", "seed=7",
                   "--input", "outputType=mmcif"], env=pred_env)
    assert served.returncode == 0, served.stdout[-2000:] + served.stderr[-3000:]
    with open(out) as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 6 and rows[0]["filename"] == "result_0.cif"
    assert {"model", "ptm", "iptm", "plddt", "gpde", "has_clash", "ranking_score", "filename"} <= set(rows[0])
    files = {p.name for p in (tmp_path / "predrun").iterdir()}
    assert {"result_0.cif", "result_5.cif", "result_0_summary_confidence.json", "result_0_full_data.json"} <= files
    record = json.loads(Path(env["FAKE_MOL_RECORD"]).read_text())
    assert record["job"]["modelSeeds"] == [7, 8]
    assert "--load_checkpoint_path" in record["argv"] and "--use_template" in record["argv"]
    entities = record["job"]["sequences"]
    assert [next(iter(e)) for e in entities] == ["proteinChain", "proteinChain", "ligand", "ligand"]
    assert entities[2]["ligand"]["ligand"] == "CCD_ATP" and entities[3]["ligand"]["ligand"] == "CC(=O)O"
    assert entities[0]["proteinChain"]["unpairedMsaPath"].endswith("non_pairing.a3m")
    verdict = _run([sys.executable, "dev/check_conformance.py", str(run_dir), "--predictions", str(out), "--columns",
                    "model,ptm,iptm,plddt,gpde,has_clash,ranking_score,filename"])
    assert verdict.returncode == 0, verdict.stdout


def test_prediction_without_msa_and_with_pdb_output(tmp_path, env):
    pytest.importorskip("Bio")
    done = train(tmp_path, env)
    assert done.returncode == 0, done.stdout[-3000:] + done.stderr[-3000:]
    weights = registered_dir(tmp_path / "run")
    pred_env = {**env, "TAMARIND_RUN_DIR": str(tmp_path / "predrun"), "MOL1_WORK_DIR": str(tmp_path / "predwork")}
    served = _run([sys.executable, "-m", "tamarind.finetune", "predict", "--predictor", "predictor.py:Mol1Predictor",
                   "--weights", str(weights), "--out", str(tmp_path / "p.csv"), "--input", "sequence=ACDEFGHIK",
                   "--input", "useMSA=false", "--input", "numSamples=2", "--input", "outputType=pdb"], env=pred_env)
    assert served.returncode == 0, served.stdout[-2000:] + served.stderr[-3000:]
    assert (tmp_path / "predrun" / "result_1.pdb").is_file() and not (tmp_path / "predrun" / "result_1.cif").exists()
    argv = json.loads(Path(env["FAKE_MOL_RECORD"]).read_text())["argv"]
    assert argv[argv.index("--use_msa") + 1] == "false"


@pytest.mark.parametrize(("nan", "ok"), [("one", True), ("all", False)])
def test_nan_samples_are_flagged_or_fail_the_run(tmp_path, env, nan, ok):
    done = train(tmp_path, env)
    assert done.returncode == 0, done.stderr[-2000:]
    pred_env = {**env, "TAMARIND_RUN_DIR": str(tmp_path / "predrun"), "MOL1_WORK_DIR": str(tmp_path / "predwork"),
                "FAKE_MOL_NAN": nan}
    served = _run([sys.executable, "-m", "tamarind.finetune", "predict", "--predictor", "predictor.py:Mol1Predictor",
                   "--weights", str(registered_dir(tmp_path / "run")), "--out", str(tmp_path / "p.csv"),
                   "--input", "sequence=ACDEFGHIK", "--input", "useMSA=false", "--input", "numSamples=3",
                   "--input", "outputType=mmcif"], env=pred_env)
    if ok:
        assert served.returncode == 0, served.stderr[-2000:]
        assert "result_1" in (tmp_path / "predrun" / "nonfinite_samples_note.txt").read_text()
    else:
        assert served.returncode != 0 and "invalid (NaN) values" in served.stderr


def test_the_torch_kernel_retry_runs_once_for_training_and_prediction(tmp_path, env):
    env = {**env, "FAKE_MOL_FAIL_KERNELS": "1"}
    done = train(tmp_path, env)
    assert done.returncode == 0, done.stdout[-2000:] + done.stderr[-2000:]
    assert "MOL1_TORCH_KERNEL_RETRY" in done.stderr
    served = _run([sys.executable, "-m", "tamarind.finetune", "predict", "--predictor", "predictor.py:Mol1Predictor",
                   "--weights", str(registered_dir(tmp_path / "run")), "--out", str(tmp_path / "p.csv"),
                   "--input", "sequence=ACDEFGHIK", "--input", "useMSA=false", "--input", "numSamples=1"],
                  env={**env, "TAMARIND_RUN_DIR": str(tmp_path / "predrun"), "MOL1_WORK_DIR": str(tmp_path / "predwork")})
    assert served.returncode == 0, served.stderr[-2000:]
    assert "MOL1_TORCH_KERNEL_RETRY" in served.stderr


def test_duplicate_entry_ids_are_an_input_error(tmp_path, env):
    done = train(tmp_path, env, members={"a.cif": cif_with_entry("same"), "b.cif": cif_with_entry("same")})
    assert done.returncode == 2 and "share the entry id" in done.stderr


def test_missing_training_data_is_an_input_error(tmp_path, env):
    done = _run([sys.executable, "train.py"], env={**env, "TAMARIND_RUN_DIR": str(tmp_path / "run")})
    assert done.returncode == 2 and "no training data was uploaded" in done.stderr


def test_a_prepared_set_of_nothing_is_an_input_error(tmp_path, env):
    # upstream's filters can drop every structure: indices.csv then holds only the header
    empty = tmp_path / "prep_empty.py"
    empty.write_text(
        "import sys\nopen(sys.argv[sys.argv.index('-o') + 1], 'w').write('pdb_id\\n')\n")
    done = train(tmp_path, {**env, "MOL1_PREPARE_SCRIPT": str(empty)})
    assert done.returncode == 2 and "none of the structures passed" in done.stderr


def test_an_empty_index_echoes_the_whole_prepare_log(tmp_path, env):
    # Prep exits 0 having indexed nothing and keeps the reason in its log. The 3-line tail printed on the happy
    # path loses it, so the whole log has to reach the job's output -- otherwise the only message the user sees
    # is "none of the structures passed Mol-1's training filters", which is not why it failed.
    noisy = tmp_path / "prep_noisy.py"
    noisy.write_text(
        "import sys\n"
        "print('\\n'.join(f'line {i}' for i in range(10)))\n"
        "print('PermissionError: [Errno 13] Permission denied: components.cif')\n"
        "print('\\n'.join(f'tail {i}' for i in range(3)))\n"
        "open(sys.argv[sys.argv.index('-o') + 1], 'w').write('pdb_id\\n')\n")
    done = train(tmp_path, {**env, "MOL1_PREPARE_SCRIPT": str(noisy)})
    assert done.returncode == 2
    assert "Permission denied: components.cif" in done.stderr  # 11 lines from the end: the old tail missed it
    assert "line 0" in done.stderr and "nothing was indexed" in done.stderr


@pytest.mark.skipif(os.getuid() == 0, reason="root reads a mode-000 file, so there is nothing to detect")
def test_unreadable_reference_data_is_reported_as_an_image_defect(tmp_path, monkeypatch):
    # The job runs as uid 1000 and the image's data belongs to root. Upstream's prep swallows the
    # PermissionError, so this has to be caught before the run blames the uploaded structures.
    sys.path.insert(0, str(ROOT))
    import train as train_module

    unreadable = tmp_path / "components.cif"
    unreadable.write_text("data_\n")
    unreadable.chmod(0o000)
    monkeypatch.setattr(train_module, "REFERENCE_DATA", {str(unreadable): "the chemical component dictionary"})
    with pytest.raises(RuntimeError) as caught:
        train_module.require_reference_data()
    assert "not readable" in str(caught.value) and "defect in the image" in str(caught.value)

    unreadable.chmod(0o644)
    train_module.require_reference_data()  # readable again: no complaint

    # An unsearchable PARENT refuses with EACCES too, so it is the same finding.
    shut = tmp_path / "shut"
    shut.mkdir()
    (shut / "components.cif").write_text("data_\n")
    shut.chmod(0o000)
    monkeypatch.setattr(train_module, "REFERENCE_DATA", {str(shut / "components.cif"): "the dictionary"})
    try:
        with pytest.raises(RuntimeError):
            train_module.require_reference_data()
    finally:
        shut.chmod(0o755)

    # A path that is ABSENT is not this check's business: outside the image there is no /opt/mol_data, and
    # the CPU smoke tests run train.py directly. The build-time check is what proves the image has them.
    monkeypatch.setattr(train_module, "REFERENCE_DATA", {str(tmp_path / "nothing-here.cif"): "absent"})
    train_module.require_reference_data()


# ---- the input translation (mol1_input.py), table-driven ------------------------------------------------------

sys.path.insert(0, str(ROOT))
import mol1_input as mi


def job(**kw):
    return mi.build_job(seeds=[1], **kw)[0]


def test_chains_are_lettered_in_order_and_entities_are_separate():
    j = job(sequence="AAAA:CCCC", dna="ACGT", rna="ACGU", ligands="ATP\nCC(=O)O")
    kinds = [next(iter(e)) for e in j["sequences"]]
    assert kinds == ["proteinChain", "proteinChain", "dnaSequence", "rnaSequence", "ligand", "ligand"]
    ids = [next(iter(e.values()))["id"] for e in j["sequences"]]
    assert ids == [["A"], ["B"], ["C"], ["D"], ["E"], ["F"]]


def test_modification_bond_and_cyclic_peptide_become_json():
    j = job(sequence="ACDEFGHIK:KKKK", ligands="NAG", modifications="A:3:SEP", bonds="A:3:OG C:1:C1",
            cyclic_peptide=True)
    assert j["sequences"][0]["proteinChain"]["modifications"] == [{"ptmType": "CCD_SEP", "ptmPosition": 3}]
    bonds = j["covalent_bonds"]
    assert bonds[0] == {"entity1": "1", "copy1": 1, "position1": "3", "atom1": "OG",
                        "entity2": "3", "copy2": 1, "position2": "1", "atom2": "C1"}
    assert bonds[1] == {"entity1": "2", "copy1": 1, "position1": "1", "atom1": "N",
                        "entity2": "2", "copy2": 1, "position2": "4", "atom2": "C"}, "shortest chain closes head to tail"


@pytest.mark.parametrize(("kwargs", "message"), [
    ({"sequence": "ACDZ"}, "amino-acid code"),
    ({"dna": "ACGU"}, "contains U"),
    ({"rna": "ACGT"}, "contains T"),
    ({"dna": "ACG1T"}, r"DNA sequence contains '1'"),
    ({"dna": "ACGRT"}, r"DNA sequence contains 'R'"),
    ({"dna": "AC GT"}, r"DNA sequence contains ' '"),
    ({"rna": "ACG-U"}, r"RNA sequence contains '-'"),
    ({"rna": "ACGYU"}, r"RNA sequence contains 'Y'"),
    ({"dna": "ACGT*"}, r"DNA sequence contains '\*'"),
    ({"sequence": "AAAA:CC*C"}, r"protein sequence contains '\*'"),
    ({"sequence": "AAAA1"}, r"protein sequence contains '1'"),
    ({"sequence": "AAAA", "ligands": "not a smiles ((("}, "not parseable by RDKit"),
    ({"sequence": "AAAA", "ligands": "NAG12"}, "CCD:NAG12"),
    ({"sequence": "AAAA", "modifications": "Z:3:SEP"}, None),
    ({"sequence": "AAAA", "ligands": "CC(=O)O", "bonds": "A:1:N B:1:C"}, "SMILES ligand"),
    ({"sequence": "AAAA", "bonds": "A:1:N Q:1:C"}, "chain not present"),
    ({"sequence": "AAAA", "bonds": "garbage"}, "CHAIN:INDEX:ATOM"),
    ({"sequence": "AA", "cyclic_peptide": True}, "at least 3 residues"),
    ({}, "at least one molecule"),
    # the featurizer's residue maps are uppercase-only and the sequence is forwarded as written: a lowercase letter is a KeyError in `mol pred`
    ({"dna": "acgt"}, r"DNA sequence contains 'a', 'c', 'g', 't'.*Write residue letters in uppercase"),
    ({"rna": "acgu"}, r"RNA sequence contains 'a', 'c', 'g', 'u'.*Write residue letters in uppercase"),
    ({"sequence": "AAAa"}, r"protein sequence contains 'a'.*Write residue letters in uppercase"),
    ({"sequence": "AAAA:CCcC"}, r"protein sequence contains 'c'"),
    ({"dna": "ACgT"}, r"DNA sequence contains 'g'"),
    # a position is 1-based: 0 would index the LAST residue upstream (a silent wrong result), one past the end is an IndexError
    ({"sequence": "AAAA", "modifications": "A:0:SEP"}, "modification A:0:SEP has position 0, but chain A has 4 residues"),
    ({"sequence": "AAAA", "modifications": "A:5:SEP"}, "modification A:5:SEP has position 5, but chain A has 4 residues"),
    ({"dna": "ACGT", "modifications": "A:0:5CM"}, "modification A:0:5CM has position 0, but chain A has 4 residues"),
    ({"rna": "ACGU", "modifications": "A:5:PSU"}, "modification A:5:PSU has position 5, but chain A has 4 residues"),
    ({"sequence": "AAAA", "modifications": "A:\u00b2:SEP"}, "CHAIN:POSITION:CCD"),
    ({"sequence": "A", "modifications": "A:2:SEP"}, "has position 2, but chain A has 1 residue, numbered"),
    # a bond end names a residue the same way: upstream finds no atom there and stops with an assertion after the model has loaded
    ({"sequence": "AAAA", "ligands": "NAG", "bonds": "A:0:N B:1:C1"}, "bond end A:0:N has position 0, but chain A has 4 residues"),
    ({"sequence": "AAAA", "ligands": "NAG", "bonds": "A:5:N B:1:C1"}, "bond end A:5:N has position 5, but chain A has 4 residues"),
    ({"sequence": "AAAA", "ligands": "NAG", "bonds": "A:1:N B:2:C1"}, "bond end B:2:C1 has position 2, but chain B has one position, 1"),
    ({"sequence": "AAAA", "dna": "ACG", "bonds": "A:1:N B:4:P"}, "bond end B:4:P has position 4, but chain B has 3 residues"),
    # a modification's code is a CCD id like a ligand's: upstream looks it up by exact id and stops on an unknown one after the model has loaded
    ({"sequence": "AAAA", "modifications": "A:1:!!!"}, "CCD code '!!!' in the modification 'A:1:!!!' is not a valid Chemical Component Dictionary"),
    ({"sequence": "AAAA", "modifications": "A:1:TOOLONG"}, "CCD code 'TOOLONG' in the modification"),
    ({"dna": "ACGT", "modifications": "A:1:5 CM"}, "CCD code '5 CM' in the modification"),
    ({"rna": "ACGU", "modifications": "A:2:PS-U"}, "CCD code 'PS-U' in the modification"),
    ({"sequence": "AAAA", "modifications": "Z:3:TOOLONG"}, "CCD code 'TOOLONG' in the modification"),  # checked before a missing chain is skipped
    # every field of a bond end is needed: an empty atom name still has three colon-separated fields
    ({"sequence": "AAAA", "ligands": "NAG", "bonds": "A:1: B:1:C1"}, "CHAIN:INDEX:ATOM"),
    ({"sequence": "AAAA", "ligands": "NAG", "bonds": "A:1:N B:1:"}, "CHAIN:INDEX:ATOM"),
    ({"sequence": "AAAA", "ligands": "NAG", "bonds": ":1:N B:1:C1"}, "CHAIN:INDEX:ATOM"),
    ({"sequence": "AAAA", "ligands": "NAG", "bonds": "A::N B:1:C1"}, "CHAIN:INDEX:ATOM"),
])
def test_bad_inputs_are_refused_with_a_message(kwargs, message):
    if message is None:  # a modification on a chain that does not exist is skipped with a warning, as built in
        job(**kwargs)
        return
    with pytest.raises(mi.TamarindInputError, match=message):
        job(**kwargs)


@pytest.mark.parametrize(("kwargs", "entity", "sequence"), [
    ({"dna": "ACGTNXI"}, "dnaSequence", "ACGTNXI"),   # N / X: the documented unknown nucleotide; I: inosine
    ({"rna": "ACGUNXI"}, "rnaSequence", "ACGUNXI"),
    ({"dna": "ACGX"}, "dnaSequence", "ACGX"),
    ({"rna": "ACGN"}, "rnaSequence", "ACGN"),
    ({"sequence": "ACDEFGHIKLMNPQRSTVWYX"}, "proteinChain", "ACDEFGHIKLMNPQRSTVWYX"),
])
def test_every_letter_the_featurizer_maps_is_still_accepted(kwargs, entity, sequence):
    assert job(**kwargs)["sequences"][0][entity]["sequence"] == sequence


def test_positions_at_both_ends_of_a_chain_are_accepted():
    j = job(sequence="AAAA", dna="ACG", rna="ACGU", ligands="NAG", modifications="A:1:SEP;A:4:TPO;B:1:5CM;B:3:6OG;C:4:PSU",
            bonds="A:4:OG D:1:C1;B:3:P D:1:O1")
    protein, dna, rna = (j["sequences"][i][k] for i, k in enumerate(("proteinChain", "dnaSequence", "rnaSequence")))
    assert [m["ptmPosition"] for m in protein["modifications"]] == [1, 4]
    assert [m["basePosition"] for m in dna["modifications"]] == [1, 3] and rna["modifications"][0]["basePosition"] == 4
    assert [(b["position1"], b["position2"]) for b in j["covalent_bonds"]] == [("4", "1"), ("3", "1")]


def test_ccd_prefix_reads_a_long_code_and_seeds_are_bounded():
    assert job(sequence="AAAA", ligands="CCD:abc12")["sequences"][1]["ligand"]["ligand"] == "CCD_ABC12"
    # a modification's code is read the same way: 1 to 5 letters or digits, any case
    mods = job(sequence="AAAAA", modifications="A:2:sep;A:3:5cm;A:4:abc12;A:5:X")["sequences"][0]["proteinChain"]["modifications"]
    assert [m["ptmType"] for m in mods] == ["CCD_SEP", "CCD_5CM", "CCD_ABC12", "CCD_X"]
    assert mi.resolve_seeds(5, 3) == [5, 6, 7]
    with pytest.raises(mi.TamarindInputError, match="largest usable seed"):
        mi.resolve_seeds(2**32 - 1, 2)


def test_missing_alignment_with_use_msa_names_the_chains(tmp_path, env):
    done = train(tmp_path, env)
    assert done.returncode == 0
    empty = tmp_path / "emptymsas"
    empty.mkdir()
    served = _run([sys.executable, "-m", "tamarind.finetune", "predict", "--predictor", "predictor.py:Mol1Predictor",
                   "--weights", str(registered_dir(tmp_path / "run")), "--out", str(tmp_path / "p.csv"),
                   "--input", "sequence=ACDEFGHIK"],
                  env={**env, "TAMARIND_RUN_DIR": str(tmp_path / "predrun"), "TAMARIND_MSA_DIR": str(empty),
                       "MOL1_WORK_DIR": str(tmp_path / "w")})
    assert served.returncode != 0 and "needs an alignment for every protein chain" in served.stderr


def test_gzip_cif_member_is_staged(tmp_path, env):
    archive = tmp_path / "gz.zip"
    with zipfile.ZipFile(archive, "w") as handle:
        handle.writestr("a1.cif.gz", gzip.compress(cif_with_entry("a1").encode()))
    done = _run([sys.executable, "train.py"], env={**env, "TAMARIND_RUN_DIR": str(tmp_path / "run"),
                                                    "trainingDataFile": str(archive), "maxSteps": "10"})
    assert done.returncode == 0, done.stdout[-2000:] + done.stderr[-2000:]
