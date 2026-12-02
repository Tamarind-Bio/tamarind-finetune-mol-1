# Vendored from tamarind-utils 902329d6fde8543587ff656785029af3b68cfbf8, run_scripts/mol_1_finetune.py (Tamarind code, kept as it was:
# staging, MSA index and packaging helpers of the built-in mol-1-finetune tool). Only this header comment is new.
"""Staging and packaging steps for tool_scripts/run-mol-1-finetune.sh.

stage      unzip the training structures into one flat folder (zip-slip, size and duplicate-id guards)
diagnose-prep  after a failed prep run, name the structures upstream's parser cannot read
msa-index  match optional user a3m files to the prepared structures' protein sequences and write
           seq_to_msa_dir.json, the index Mol-1 training reads (a sequence with no entry trains single-sequence)
finalize   slim the newest EMA checkpoint to out/model.pt (the weights `mol pred --load_checkpoint_path` reads)
           and write out/finetune_meta.json

Input mistakes exit 1 with a "TamarindInputError:" line, the same convention as run-mol-1.sh.
"""
import argparse
import glob
import gzip
import json
import os
import re
import shutil
import sys
import zipfile
import zlib

MAX_MEMBERS = 20000
MAX_TOTAL_BYTES = 10 * 1024**3
STRUCTURE_SUFFIXES = (".cif", ".cif.gz")
INDEX_NAME = "seq_to_msa_dir.json"
SCAN_BYTES = 32 * 1024**2  # how much of an uploaded file the header scanners read
# Raised by a zip member that is encrypted, uses an unsupported method, or is truncated or corrupt.
_BAD_MEMBER = (zipfile.BadZipFile, zlib.error, EOFError, RuntimeError, NotImplementedError)


def fail(message):
    sys.exit(f"TamarindInputError: {message}")


def _skip(name):
    base = os.path.basename(name)
    return name.endswith("/") or "__MACOSX/" in name or base.startswith("._") or base.startswith(".")


def safe_extract(zip_path, dest, suffixes, label):
    """Extract the members of `zip_path` ending in one of `suffixes` into `dest`, flat, by basename.

    Returns the extracted paths. A member that would land outside `dest`, a name that two members share,
    and an archive past MAX_MEMBERS or MAX_TOTAL_BYTES are refused. Members with other suffixes are ignored.
    """
    os.makedirs(dest, exist_ok=True)
    dest_abs = os.path.abspath(dest)
    out, seen, total = [], set(), 0
    try:
        archive = zipfile.ZipFile(zip_path)
    except (zipfile.BadZipFile, FileNotFoundError, OSError) as e:
        fail(f"the {label} file is not a readable zip ({type(e).__name__}).")
    with archive:
        members = [m for m in archive.infolist() if not _skip(m.filename)]
        if len(members) > MAX_MEMBERS:
            fail(f"the {label} zip holds {len(members)} files; the limit is {MAX_MEMBERS}.")
        for m in members:
            name = m.filename
            if name.startswith(("/", "\\")) or ":" in name.split("/", 1)[0] or ".." in name.replace("\\", "/").split("/"):
                fail(f"the {label} zip has an unsafe path: {name!r}.")
            if not name.lower().endswith(suffixes):
                continue
            total += m.file_size
            if total > MAX_TOTAL_BYTES:
                fail(f"the {label} zip expands past {MAX_TOTAL_BYTES // 1024**3} GB.")
            base = os.path.basename(name)
            # Upstream's prep globs *.cif and *.cif.gz case-sensitively, so write the extension lower-case.
            for suffix in suffixes:
                if base.lower().endswith(suffix):
                    base = base[: -len(suffix)] + suffix
                    break
            if base in seen:
                fail(f"the {label} zip has two files named {base!r}; rename one.")
            seen.add(base)
            target = os.path.join(dest_abs, base)
            if os.path.dirname(os.path.abspath(target)) != dest_abs:
                fail(f"the {label} zip has an unsafe path: {name!r}.")
            try:
                src = archive.open(m)
            except _BAD_MEMBER as e:
                fail(f"{base!r} in the {label} zip could not be read ({type(e).__name__}); re-create the zip.")
            with src, open(target, "wb") as dst:
                while True:
                    try:
                        chunk = src.read(1 << 20)
                    except _BAD_MEMBER as e:
                        fail(f"{base!r} in the {label} zip is damaged ({type(e).__name__}); re-create the zip.")
                    if not chunk:
                        break
                    dst.write(chunk)
            out.append(target)
    return out


def _first_cif_value(text):
    """The first mmCIF value in `text`: a quoted string (quote closed only before whitespace) or one bare token."""
    text = text.strip()
    if not text:
        return None
    if text[0] in "'\"":
        for i in range(1, len(text)):
            if text[i] == text[0] and (i + 1 == len(text) or text[i + 1].isspace()):
                return text[1:i]
        return text[1:]
    return text.split()[0]


def entry_id(path):
    """The lower-cased `_entry.id` of an mmCIF (plain or .gz), '' when it has none: what upstream's prep names the
    pickle by. A multi-line text value comes back as a marker that fails the safe-name check."""
    opener = gzip.open if path.endswith(".gz") else open
    with opener(path, "rt", errors="replace") as fh:
        pending = False
        # `_entry.id` sits at the top of an mmCIF; a bounded read keeps one enormous line from filling memory.
        for line in fh.read(SCAN_BYTES).splitlines():
            line = line.strip()
            if pending:
                if line.startswith(";"):
                    return "<text field>"
                if line and not line.startswith(("_", "#", "loop_")):
                    return (_first_cif_value(line) or "").lower()
                pending = False
            if line.startswith("_entry.id") and (len(line) == 9 or line[9].isspace()):
                rest = line[len("_entry.id"):]
                value = _first_cif_value(rest)
                if value is not None:
                    return value.lower()
                pending = True
    return ""


SAFE_ENTRY_ID = re.compile(r"[a-z0-9][a-z0-9_.-]{0,99}")


def check_unique_entry_ids(files):
    """Upstream's prep writes bioassembly/<_entry.id>.pkl.gz, so the id must be one safe file name, present, and unique
    (a path in it would write outside the folder; a missing or repeated one overwrites or breaks the index)."""
    seen = {}
    for f in files:
        eid = entry_id(f)
        name = os.path.basename(f)
        if not eid:
            fail(f"{name} has no _entry.id. Add one (for example `_entry.id my_design_1`); it names the structure during "
                 "preparation.")
        if not SAFE_ENTRY_ID.fullmatch(eid) or ".." in eid:
            fail(f"{name} has the _entry.id {eid[:40]!r}; use only letters, digits, '_', '-' and '.' "
                 "(up to 100 characters, starting with a letter or digit).")
        seen.setdefault(eid, []).append(name)
    for eid, names in seen.items():
        if len(names) > 1:
            fail(f"{', '.join(sorted(names)[:5])} share the entry id {eid!r}, so they would overwrite each other during "
                 "preparation. Give every structure a unique _entry.id (the file name and the data_ block name are not used).")


def query_sequence(a3m_path):
    """The first record of an a3m, gaps and lower-case insertions removed ('' when it has none)."""
    lines = []
    with open(a3m_path, errors="replace") as fh:
        for line in fh.read(SCAN_BYTES).splitlines():
            line = line.replace("\x00", "").strip()
            if line.startswith("#"):
                continue
            if line.startswith(">"):
                if lines:
                    break
                continue
            if line:
                lines.append(line)
    letters = re.sub(r"[^A-Za-z]", "", "".join(lines))
    # In A3M, lowercase letters are insertions and are not part of the query; a record with no uppercase at all is a
    # plain lower-case sequence, which is taken as written.
    return (re.sub(r"[a-z]", "", letters) if re.search(r"[A-Z]", letters) else letters).upper()


def build_msa_index(sequences, a3m_files, out_dir):
    """Write out_dir/<n>/non_pairing.a3m for each a3m whose query is one of `sequences`, plus INDEX_NAME.

    Returns (matched, unmatched): the number of sequences with an alignment and the a3m file names that matched
    no sequence. Two files for one sequence: the first (sorted by name) wins and the second counts as unmatched.
    """
    wanted = set(sequences)
    os.makedirs(out_dir, exist_ok=True)
    index, unmatched = {}, []
    for path in sorted(a3m_files):
        seq = query_sequence(path)
        if not seq or seq not in wanted or seq in index:
            unmatched.append(os.path.basename(path))
            continue
        sub = f"{len(index):05d}"
        os.makedirs(os.path.join(out_dir, sub), exist_ok=True)
        shutil.copyfile(path, os.path.join(out_dir, sub, "non_pairing.a3m"))
        index[seq] = sub
    # No index file when nothing matched: its presence is what turns protein MSAs on in training.
    if index:
        with open(os.path.join(out_dir, INDEX_NAME), "w") as fh:
            json.dump(index, fh, indent=1)
    return len(index), unmatched


def bioassembly_protein_sequences(bioassembly_dir):
    """Unique protein sequences of the prepared structures (the keys Mol-1 training looks MSAs up by)."""
    from mol.utils.file_io import load_gzip_pickle

    sequences = set()
    for path in sorted(glob.glob(os.path.join(bioassembly_dir, "*.pkl.gz"))):
        bio = load_gzip_pickle(path)
        for entity_id, poly_type in bio["entity_poly_type"].items():
            if poly_type == "polypeptide(L)" and entity_id in bio["sequences"]:
                sequences.add(bio["sequences"][entity_id])
    return sequences


def newest_ema_checkpoint(run_dir):
    """The EMA checkpoint with the highest step under run_dir/*/checkpoints/ ('' when there is none)."""
    best, best_step = "", -1
    for path in glob.glob(os.path.join(run_dir, "**", "checkpoints", "*_ema_*.pt"), recursive=True):
        m = re.match(r"(\d+)_ema_", os.path.basename(path))
        if m and int(m.group(1)) > best_step:
            best, best_step = path, int(m.group(1))
    return best


def finalize(run_dir, out_dir, meta):
    ckpt_path = newest_ema_checkpoint(run_dir)
    if not ckpt_path:
        sys.exit("Mol-1 finetune: training wrote no EMA checkpoint, so there is no model to save.")
    import torch

    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    if "model" not in ckpt:
        sys.exit(f"Mol-1 finetune: {os.path.basename(ckpt_path)} has no 'model' entry.")
    os.makedirs(out_dir, exist_ok=True)
    # mol pred reads checkpoint["model"] only; the optimizer and scheduler state is about twice the weights again.
    # Saved beside out/ and renamed, so a save killed midway never leaves a short model.pt that out/ would upload.
    partial = os.path.join(os.path.dirname(os.path.abspath(out_dir)), ".model.pt.partial")
    try:
        torch.save({"model": ckpt["model"], "step": ckpt.get("step")}, partial)
        os.replace(partial, os.path.join(out_dir, "model.pt"))
    finally:
        if os.path.exists(partial):
            os.remove(partial)
    meta = dict(meta, checkpointStep=ckpt.get("step"), sourceCheckpoint=os.path.basename(ckpt_path))
    with open(os.path.join(out_dir, "finetune_meta.json"), "w") as fh:
        json.dump(meta, fh, indent=1)
    print(f"Mol-1 finetune: saved {os.path.basename(ckpt_path)} as out/model.pt (step {ckpt.get('step')}).")


def diagnose_prep(structures_dir, keep_as_given):
    """After a failed prep run, find the structures upstream's parser cannot read (the prep script does not name them).
    Exits 1 with the input-error marker when it can name at least one; otherwise returns and the caller reports a
    plain failure, since a prep crash with every file readable is not the user's input."""
    from pathlib import Path

    from mol.data.pipeline.data_pipeline import DataPipeline

    dataset = "Distillation" if keep_as_given else "WeightedPDB"
    bad = []
    for f in sorted(glob.glob(os.path.join(structures_dir, "*.cif")) + glob.glob(os.path.join(structures_dir, "*.cif.gz"))):
        try:
            DataPipeline.get_data_from_mmcif(Path(f), None, dataset)
        except Exception as e:  # any parser failure is this file's
            bad.append(f"{os.path.basename(f)} ({type(e).__name__}: {str(e)[:120]})")
            if len(bad) >= 5:
                break
    if bad:
        fail("these structures could not be read as mmCIF training data: " + "; ".join(bad) + ".")


def sort_indices(indices_csv):
    """Upstream's prep shuffles its input and collects results in completion order, so identical uploads give a
    differently ordered indices.csv, and the trainer's fixed seed then picks different samples. Sort the data lines."""
    with open(indices_csv, newline="") as fh:
        lines = [ln if ln.endswith("\n") else ln + "\n" for ln in fh.read().splitlines(keepends=True)]
    if len(lines) > 2:
        lines[1:] = sorted(lines[1:])
        with open(indices_csv, "w", newline="") as fh:
            fh.writelines(lines)


def _count_indexed(indices_csv):
    with open(indices_csv, errors="replace") as fh:
        return max(0, sum(1 for _ in fh) - 1)


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("stage")
    p.add_argument("--structures-zip", required=True)
    p.add_argument("--out", required=True)
    p = sub.add_parser("msa-index")
    p.add_argument("--msa-zip", required=True)
    p.add_argument("--bioassembly-dir", required=True)
    p.add_argument("--work", required=True)
    p.add_argument("--out", required=True)
    p = sub.add_parser("diagnose-prep")
    p.add_argument("--structures-dir", required=True)
    p.add_argument("--keep-as-given", action="store_true")
    p = sub.add_parser("check-prepared")
    p.add_argument("--indices-csv", required=True)
    p = sub.add_parser("finalize")
    p.add_argument("--run-dir", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--meta-json", default="{}")
    args = ap.parse_args(argv)

    if args.cmd == "stage":
        files = safe_extract(args.structures_zip, args.out, STRUCTURE_SUFFIXES, "training data")
        if not files:
            fail("the training zip holds no .cif or .cif.gz files. Mol-1 trains on mmCIF structures; "
                 "convert PDB files to mmCIF first.")
        # Stream every gzip to its end: proves it is intact and bounds what the parser will later inflate.
        # Plain files count at their size, so one budget covers a zip that mixes .cif and .cif.gz.
        inflated = sum(os.path.getsize(f) for f in files if not f.endswith(".gz"))
        for f in files:
            if f.endswith(".gz"):
                try:
                    with gzip.open(f, "rb") as fh:
                        while True:
                            chunk = fh.read(1 << 20)
                            if not chunk:
                                break
                            inflated += len(chunk)
                            if inflated > MAX_TOTAL_BYTES:
                                fail(f"the structure files expand past {MAX_TOTAL_BYTES // 1024**3} GB.")
                except (OSError, EOFError, zlib.error):
                    fail(f"{os.path.basename(f)} is not a valid gzip file.")
        check_unique_entry_ids(files)
        print(f"Mol-1 finetune: staged {len(files)} structure file(s).")
    elif args.cmd == "msa-index":
        a3m = safe_extract(args.msa_zip, os.path.join(args.work, "a3m_in"), (".a3m",), "MSA")
        if not a3m:
            print("Mol-1 finetune: the MSA zip holds no .a3m files; training without MSAs.")
            return
        matched, unmatched = build_msa_index(bioassembly_protein_sequences(args.bioassembly_dir), a3m, args.out)
        print(f"Mol-1 finetune: {matched} protein sequence(s) have an MSA; {len(unmatched)} a3m file(s) matched none.")
        if unmatched:
            print("Mol-1 finetune: unmatched a3m (the first record must equal a protein sequence in the structures): "
                  + ", ".join(unmatched[:10]) + (" ..." if len(unmatched) > 10 else ""))
    elif args.cmd == "diagnose-prep":
        diagnose_prep(args.structures_dir, args.keep_as_given)
    elif args.cmd == "check-prepared":
        n = _count_indexed(args.indices_csv) if os.path.exists(args.indices_csv) else 0
        if n == 0:
            fail("none of the structures passed Mol-1's training filters, so there is nothing to train on. "
                 "Structures that are predicted or designed models need 'Keep structures as given' turned on.")
        sort_indices(args.indices_csv)
        print(f"Mol-1 finetune: {n} chain/interface sample(s) prepared.")
    elif args.cmd == "finalize":
        finalize(args.run_dir, args.out, json.loads(args.meta_json))


if __name__ == "__main__":
    main()
