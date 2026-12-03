"""Translate the predictor's inputs into the Protenix-format JSON that `mol pred` reads.

Ported from tamarind-utils 902329d6fde8543587ff656785029af3b68cfbf8 for the built-in `mol-1` tool:
  get_inputs.py Inputs.mol_1 (22404-22454) and the part of Inputs.boltz (22795-23327) that Mol-1 uses,
  Inputs._boltz_yaml_to_opendde_json (3876-4136; the Boltz YAML is skipped, the entities are built directly),
  ligand_validation.py (CCD / SMILES rules) and tool_scripts/run-mol-1.sh (MSA staging).
What is NOT carried: custom CCD definitions and SMILES-defined residues (the built-in tool refuses them for Mol-1 too),
contact and pocket restraints (it refuses those as well), templates (the run has no network), and every input shape of
the website form except the flat API one (`sequence`, `dna`, `rna`, `ligands`, `modifications`, `bonds`).

Chains are lettered A, B, C ... in the order protein chains, DNA, RNA, ligands (the built-in flat API order for a
submission with `sequence` plus nucleic acids and ligands differs by branch; this one is fixed and documented in the README).
`modifications` and `bonds` refer to those letters.
"""

from __future__ import annotations

import random
import re
import string
from typing import Any

_CHAIN_ID_CHARS = string.ascii_uppercase + string.ascii_lowercase + string.digits
CCD_CODE_RE = re.compile(r"^[A-Z0-9]{1,5}$")
_UNMAPPED_AA = set("BJOUZ")  # no entry in Protenix's PROTEIN_1to3 (get_inputs._OPENDDE_UNMAPPED_AA)
# The letters Mol-1's featurizer maps (molence/Mol-1 e6e64866ee, mol/data/inference/json_parser.py:40-82, PROTEIN_1to3 / DNA_1to3 /
# RNA_1to3): any other character is a bare KeyError in build_polymer, deep inside `mol pred`. N and X are the documented unknown
# nucleotide (docs/infer_json_format.md:114,142) and X the unknown residue, so they stay valid; I is inosine. Upstream's DNA map also
# holds U, but the built-in refuses U in DNA (and T in RNA) with its own message, kept in _check_nucleic.
_RESIDUE_LETTERS = {
    "protein": set("ACDEFGHIKLMNPQRSTVWYX"),
    "dna": set("ACGTNXI"),
    "rna": set("ACGUNXI"),
}
MAX_SEED = 2**32 - 1  # Mol-1 seeds numpy, which only accepts 0..2**32-1


class TamarindInputError(ValueError):
    """A user input the tool cannot run with. The message is shown to the user as is."""


def chain_id_for_index(i: int) -> str:
    """A-Z, a-z, 0-9, then AA..ZZ (get_inputs._chain_id_for_index): the letters `modifications` and `bonds` use."""
    if i < len(_CHAIN_ID_CHARS):
        return _CHAIN_ID_CHARS[i]
    n = i - len(_CHAIN_ID_CHARS)
    return string.ascii_uppercase[n // 26] + string.ascii_uppercase[n % 26]


def _entity_id(n: int) -> str:
    """The 1-based n-th OpenDDE/Protenix chain id: A..Z, AA, AB ... (get_inputs._one_id)."""
    cid = ""
    while n > 0:
        n, rem = divmod(n - 1, 26)
        cid = string.ascii_uppercase[rem] + cid
    return cid


def _strip_label(value: Any) -> str:
    """Drop a UI display-label suffix ("ATP | Adenosine") and whitespace (ligand_validation._strip_display_suffix)."""
    return re.sub(r"\|.*", "", value).strip() if isinstance(value, str) else ""


def is_valid_ccd_code(code: Any) -> bool:
    return isinstance(code, str) and CCD_CODE_RE.match(code.strip().upper()) is not None


def _rdkit_parses(smiles: str) -> bool | None:
    """True / False when RDKit decides, None when RDKit is not installed (then a SMILES passes unchecked)."""
    try:
        from rdkit import Chem
    except ImportError:
        return None
    return Chem.MolFromSmiles(smiles.strip()) is not None


def flat_ligand_is_ccd(token: str) -> bool:
    """The flat `ligands` field is "CCD or SMILES": length alone read the 3-character SMILES C#N as a CCD code."""
    return len(token) <= 3 and is_valid_ccd_code(token)


def split_list(text: Any, separator: str = ":") -> list[str]:
    """A flat list input: one entry per line when the value has line breaks, else split on `separator`."""
    if text is None:
        return []
    if isinstance(text, (list, tuple)):
        items = [str(t) for t in text]
    else:
        raw = re.sub(r"(?i)\bCCD:", "CCD_", str(text))  # CCD:XYZ12 is one token, not "CCD" and "XYZ12"
        items = raw.splitlines() if "\n" in raw else raw.split(separator)
    return [t.strip() for t in items if t.strip()]


_ALLOWED_TEXT = {
    "protein": ("protein", "the 20 standard amino acids, or X for an unknown residue"),
    "dna": ("DNA", "A, C, G and T, with N or X for an unknown base and I for inosine"),
    "rna": ("RNA", "A, C, G and U, with N or X for an unknown base and I for inosine"),
}


def _check_letters(seq: str, kind: str, label: str) -> None:
    """Refuse a character the featurizer has no entry for. Case counts. The sequence is forwarded as written and the featurizer indexes its
    uppercase-only maps with each character (json_parser.py:364,379), so `acgt` is a bare KeyError there. The built-in tool forwarded
    lowercase letters too: it upper-cased only for its own BJOUZ and U/T checks (get_inputs.py:3956-3957, 3968, 4030-4042)."""
    stray = sorted(set(seq) - _RESIDUE_LETTERS[kind])
    if stray:
        name, allowed = _ALLOWED_TEXT[kind]
        hint = " Write residue letters in uppercase." if any(c.upper() in _RESIDUE_LETTERS[kind] for c in stray) else ""
        raise TamarindInputError(
            f"{label} {name} sequence contains {', '.join(repr(c) for c in stray)}, which {label} cannot read as a residue. "
            f"Use {allowed}.{hint}")


def _check_protein(seq: str, label: str) -> str:
    seq = seq.strip().strip(":")
    bad = sorted(set(seq.upper()) & _UNMAPPED_AA)
    if bad:
        raise TamarindInputError(
            f"{label} does not support the amino-acid code(s): {', '.join(bad)}. 'Z' (Glx) and 'B' (Asx) are ambiguous, "
            "replace with a specific residue (E/Q for Z, D/N for B); 'U'/'O' are selenocysteine/pyrrolysine and 'J' is "
            "Leu/Ile. Use the 20 standard amino acids (or 'X' for a genuinely unknown residue) and resubmit.")
    _check_letters(seq, "protein", label)
    return seq


def _check_nucleic(seq: str, kind: str, label: str) -> str:
    seq = seq.strip().strip(":")
    cross = "T" if kind == "rna" else "U"
    if cross in seq.upper():
        hint = ("A DNA sequence (with T) was likely placed in an RNA field: submit it as DNA, or replace T with U."
                if kind == "rna" else
                "An RNA sequence (with U) was likely placed in a DNA field: submit it as RNA, or replace U with T.")
        raise TamarindInputError(
            f"{label} {kind.upper()} sequence contains {cross}, which is not a {kind.upper()} base "
            f"({kind.upper()} uses {'/'.join(sorted('ACGU' if kind == 'rna' else 'ACGT'))}). {hint}")
    _check_letters(seq, kind, label)
    return seq


def parse_ligand(token: str, chain: str) -> tuple[str, str]:
    """('ccd', CODE) or ('smiles', SMILES) for one flat ligand token, validated as ligand_validation.validate_ligand does.
    A token written `CCD:XYZ12` is a CCD code whatever its length (the built-in rule would read a 4 or 5 character
    code as a SMILES)."""
    value = _strip_label(token)
    suffix = f" on chain {chain}"
    if not value:
        raise TamarindInputError(f"No ligand specified{suffix}.")
    explicit = re.match(r"^CCD[:_](.+)$", value, re.IGNORECASE)
    if explicit or flat_ligand_is_ccd(value):
        code = (explicit.group(1) if explicit else value).strip()
        if not is_valid_ccd_code(code):
            raise TamarindInputError(
                f"CCD code {code!r} is not a valid Chemical Component Dictionary identifier{suffix}. CCD codes are 1-5 "
                "uppercase alphanumeric characters (e.g. ATP, HEM, FE2).")
        return "ccd", code.upper()
    parsed = _rdkit_parses(value)
    if parsed is False:
        if is_valid_ccd_code(value):
            raise TamarindInputError(
                f"Looks like a CCD code ({token!r}) was pasted as a SMILES{suffix}. Write a 4 or 5 character CCD code as "
                f"CCD:{value.upper()}.")
        raise TamarindInputError(f"SMILES string {token!r} is not parseable by RDKit{suffix}. Check the SMILES syntax.")
    return "smiles", value


def parse_modifications(text: Any) -> list[dict[str, Any]]:
    """Lines or ';'-separated `CHAIN:POSITION:CCD`, e.g. `A:12:SEP` (the built-in chain/ptmPosition/ptmResidue list)."""
    out = []
    for item in re.split(r"[\n;]", str(text or "")):
        item = item.strip()
        if not item:
            continue
        parts = [p.strip() for p in item.split(":")]
        if len(parts) != 3 or not re.fullmatch(r"[0-9]+", parts[1]) or not parts[2]:
            raise TamarindInputError(f"A modification is written CHAIN:POSITION:CCD (for example A:12:SEP), got {item!r}.")
        if not is_valid_ccd_code(parts[2]):
            raise TamarindInputError(
                f"CCD code {parts[2]!r} in the modification {item!r} is not a valid Chemical Component Dictionary identifier. "
                "CCD codes are 1-5 uppercase alphanumeric characters (e.g. SEP, TPO, 5CM).")
        out.append({"chain": parts[0], "position": int(parts[1]), "ccd": parts[2].upper()})
    return out


def _check_position(position: int, comp: dict[str, Any], letter: str, what: str) -> None:
    """A 1-based residue position must name a residue of the chain it refers to: 1..len(sequence) for a polymer, 1 for a ligand (one CCD code
    or one SMILES; docs/infer_json_format.md:231-234). Upstream subtracts one from a modification position to index the sequence
    (json_parser.py:367,382), so 0 silently modified the LAST residue and a position past the end was a bare IndexError. It matches a bond
    position against each residue's number (json_to_feature.py:202), so 0 or one past the end stops with an assertion (:270-271) after the
    model has loaded. The built-in tool forwarded both unchecked (get_inputs.py:3979, 4047, 4083)."""
    length = 1 if comp["type"] == "ligand" else len(comp["sequence"])
    if not 1 <= position <= length:
        have = "has one position, 1" if comp["type"] == "ligand" else f"has {length} residue{'s' if length != 1 else ''}, numbered from 1"
        raise TamarindInputError(f"{what} has position {position}, but chain {letter} {have}.")


def parse_bonds(text: Any) -> list[dict[str, Any]]:
    """Lines or ';'-separated `CHAIN:INDEX:ATOM CHAIN:INDEX:ATOM`, e.g. `A:12:SG B:1:C1` (atom1/atom2 of the built-in)."""
    out = []
    for item in re.split(r"[\n;]", str(text or "")):
        item = item.strip()
        if not item:
            continue
        halves = item.split()
        # all three fields of each end are needed: `A:1: B:1:C1` has three colon-separated fields on its first end and an empty atom name,
        # which upstream cannot resolve (json_to_feature.py:270-271) once the model has loaded
        if len(halves) != 2 or any(len(h.split(":")) != 3 or not all(h.split(":")) for h in halves):
            raise TamarindInputError(
                f"A covalent bond is written CHAIN:INDEX:ATOM CHAIN:INDEX:ATOM (for example A:12:SG B:1:C1), got {item!r}.")
        out.append([h.split(":") for h in halves])
    return out


def resolve_seeds(seed: Any, num_seeds: Any) -> list[int]:
    """The seed list `mol pred` runs in ONE process (get_inputs.mol_1): base seed (random when unset or negative)
    expanded by numSeeds."""
    try:
        base = int(float(seed))
    except (TypeError, ValueError):
        base = -1
    if base < 0:
        base = random.randint(1, 1000000)
    try:
        count = int(float(num_seeds or 1))
    except (TypeError, ValueError):
        count = 1
    count = max(1, count)
    if base + count - 1 > MAX_SEED:
        raise TamarindInputError(
            f"Seed {base} with {count} seeds runs past the largest usable seed ({MAX_SEED}). Use a smaller seed.")
    return [base + i for i in range(count)]


def build_job(
    *,
    sequence: Any = None,
    dna: Any = None,
    rna: Any = None,
    ligands: Any = None,
    modifications: Any = None,
    bonds: Any = None,
    cyclic_peptide: bool = False,
    msa_paths: dict[int, str] | None = None,
    seeds: list[int],
    name: str = "result",
    label: str = "Mol-1",
) -> tuple[dict[str, Any], dict[str, str]]:
    """The one-job Protenix-format document and the map from source chain letter to the chain id used in it.

    `msa_paths` maps the 0-based index of a protein chain (in the order of `sequence`) to an a3m file; chains without an
    entry get no alignment field. Each chain is its own entity (count 1), as the built-in tool builds them.
    """
    components: list[dict[str, Any]] = []
    for s in split_list(sequence):
        components.append({"type": "protein", "sequence": _check_protein(s, label)})
    for s in split_list(dna):
        components.append({"type": "dna", "sequence": _check_nucleic(s, "dna", label)})
    for s in split_list(rna):
        components.append({"type": "rna", "sequence": _check_nucleic(s, "rna", label)})
    for index, token in enumerate(split_list(ligands)):
        components.append({"type": "ligand", "token": token, "index": index})
    if not components:
        raise TamarindInputError("Give at least one molecule: protein chains in 'sequence', 'dna', 'rna' or 'ligands'.")

    letters = [chain_id_for_index(i) for i in range(len(components))]
    by_letter = {letter: comp for letter, comp in zip(letters, components, strict=True)}

    for mod in parse_modifications(modifications):
        comp = by_letter.get(mod["chain"])
        if comp is None:
            print(f"Warning: Chain '{mod['chain']}' not found in molecules, skipping modification", flush=True)
            continue
        if comp["type"] == "ligand":
            raise TamarindInputError(f"Chain {mod['chain']} is a ligand; a residue modification needs a polymer chain.")
        _check_position(mod["position"], comp, mod["chain"], f"The modification {mod['chain']}:{mod['position']}:{mod['ccd']}")
        comp.setdefault("modifications", []).append({"position": mod["position"], "ccd": mod["ccd"]})

    if cyclic_peptide:
        proteins = [c for c in components if c["type"] == "protein" and c.get("sequence")]
        if proteins:
            shortest = min(proteins, key=lambda c: len(c["sequence"]))
            if len(shortest["sequence"]) < 3:
                raise TamarindInputError(
                    f"Cyclic peptides for {label} need at least 3 residues (a shorter ring can't be encoded as a token bond).")
            shortest["cyclic"] = True
            print(f"cyclicPeptide enabled: Setting shortest protein chain (length {len(shortest['sequence'])}) to cyclic",
                  flush=True)

    sequences: list[dict[str, Any]] = []
    chain_to_entity: dict[str, tuple[int, int]] = {}
    chain_to_new_id: dict[str, str] = {}
    smiles_ligands: set[str] = set()
    cyclic: list[tuple[int, int]] = []
    protein_index = 0
    for n, (letter, comp) in enumerate(zip(letters, components, strict=True), start=1):
        new_id = _entity_id(n)
        kind = comp["type"]
        if kind == "protein":
            ent: dict[str, Any] = {"sequence": comp["sequence"], "count": 1, "id": [new_id]}
            path = (msa_paths or {}).get(protein_index)
            protein_index += 1
            if path:
                ent["unpairedMsaPath"] = path
                ent["pairedMsa"] = ""
            mods = [{"ptmType": "CCD_" + m["ccd"], "ptmPosition": m["position"]} for m in comp.get("modifications", [])]
            if mods:
                ent["modifications"] = mods
            sequences.append({"proteinChain": ent})
            if comp.get("cyclic"):
                cyclic.append((n, len(comp["sequence"])))
        elif kind == "ligand":
            how, value = parse_ligand(comp["token"], letter)
            if how == "smiles":
                smiles_ligands.add(letter)
                ligand_str = value
            else:
                ligand_str = "CCD_" + value
            sequences.append({"ligand": {"ligand": ligand_str, "count": 1, "id": [new_id]}})
        else:
            ent = {"sequence": comp["sequence"], "count": 1, "id": [new_id]}
            mods = [{"modificationType": "CCD_" + m["ccd"], "basePosition": m["position"]}
                    for m in comp.get("modifications", [])]
            if mods:
                ent["modifications"] = mods
            sequences.append({("rnaSequence" if kind == "rna" else "dnaSequence"): ent})
        chain_to_entity[letter] = (n, 1)
        chain_to_new_id[letter] = new_id

    covalent_bonds: list[dict[str, Any]] = []
    for a1, a2 in parse_bonds(bonds):
        e1, e2 = chain_to_entity.get(a1[0]), chain_to_entity.get(a2[0])
        if e1 is None or e2 is None:
            raise TamarindInputError(
                f"Covalent bond references a chain not present in the complex: {a1[0]!r} / {a2[0]!r}.")
        if a1[0] in smiles_ligands or a2[0] in smiles_ligands:
            raise TamarindInputError(
                f"{label} can't form a covalent bond to a SMILES ligand (SMILES atoms have no CCD atom names). "
                "Provide the ligand as a CCD code.")
        try:
            r1, r2 = int(a1[1]), int(a2[1])
        except ValueError:
            raise TamarindInputError(f"Covalent bond residue index must be an integer, got {a1[1]!r} / {a2[1]!r}.") from None
        for end, residue in ((a1, r1), (a2, r2)):
            _check_position(residue, by_letter[end[0]], end[0], f"The covalent bond end {':'.join(end)}")
        covalent_bonds.append({
            "entity1": str(e1[0]), "copy1": e1[1], "position1": str(r1), "atom1": a1[2],
            "entity2": str(e2[0]), "copy2": e2[1], "position2": str(r2), "atom2": a2[2],
        })
    # A cyclic peptide is a synthesized head-to-tail bond (C of the last residue to N of the first).
    for entity, n_res in cyclic:
        covalent_bonds.append({
            "entity1": str(entity), "copy1": 1, "position1": "1", "atom1": "N",
            "entity2": str(entity), "copy2": 1, "position2": str(n_res), "atom2": "C",
        })

    job: dict[str, Any] = {"name": name, "modelSeeds": [int(s) for s in seeds], "sequences": sequences}
    if covalent_bonds:
        job["covalent_bonds"] = covalent_bonds
    return job, chain_to_new_id
