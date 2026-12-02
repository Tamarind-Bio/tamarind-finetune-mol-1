# Vendored from tamarind-utils 902329d6fde8543587ff656785029af3b68cfbf8, cif_to_pdb.py (unchanged). Used to write outputType=pdb.
import os
import argparse

# Try pymol first, fall back to biopython
PYMOL_AVAILABLE = False
BIOPYTHON_AVAILABLE = False

try:
    import pymol2
    PYMOL_AVAILABLE = True
except ImportError:
    pass

if not PYMOL_AVAILABLE:
    try:
        from Bio.PDB import MMCIFParser, PDBIO
        BIOPYTHON_AVAILABLE = True
    except ImportError:
        pass

if not PYMOL_AVAILABLE and not BIOPYTHON_AVAILABLE:
    raise ImportError("Neither pymol2 nor biopython available for CIF to PDB conversion")


def convert_cif_to_pdb_pymol(infile, outfile):
    """Convert CIF to PDB using PyMOL."""
    with pymol2.PyMOL() as pymol:
        pymol.cmd.load(infile, 'myprotein')
        pymol.cmd.save(outfile, selection='myprotein')


def _ensure_occupancy_column(cif_text: str) -> str:
    """Inject `_atom_site.occupancy 1.00` column when missing.

    Public esm.models.esmfold2 MolecularComplex.to_mmcif() (used by
    run_esmc._run_structure_prediction for esmfold2 outputs)
    omits the occupancy column. Biopython's MMCIFParser raises
    `KeyError: '_atom_site.occupancy'` on such CIFs. Inject the column
    at the end of the _atom_site header block + append "1.00" to every
    data row so Biopython can parse normally.

    Default value 1.00 mirrors what PDB ATOM records use for fully-occupied
    sites (the model has no notion of partial occupancy).
    """
    if "_atom_site.occupancy" in cif_text:
        return cif_text
    out = []
    state = "outside"  # outside | atom_header | atom_data
    for line in cif_text.split("\n"):
        s = line.strip()
        if state == "outside":
            out.append(line)
            if s.startswith("_atom_site."):
                state = "atom_header"
        elif state == "atom_header":
            if s.startswith("_atom_site."):
                out.append(line)
            else:
                # End of header block — inject the new column header
                out.append("_atom_site.occupancy ")
                state = "atom_data"
                if s and not s.startswith(("#", "loop_", "_", "data_")):
                    out.append(line.rstrip() + " 1.00")
                else:
                    out.append(line)
                    state = "outside"
        elif state == "atom_data":
            if not s or s.startswith(("#", "loop_", "_", "data_")):
                state = "outside"
                out.append(line)
            else:
                out.append(line.rstrip() + " 1.00")
    return "\n".join(out)


def convert_cif_to_pdb_biopython(infile, outfile):
    """Convert CIF to PDB using BioPython."""
    import string
    import tempfile
    # Biopython's MMCIFParser strictly requires _atom_site.occupancy. The
    # public esm.models.esmfold2 MolecularComplex emits CIFs without it,
    # so transparently inject a default 1.00 occupancy when missing.
    with open(infile) as f:
        cif_text = f.read()
    patched = _ensure_occupancy_column(cif_text)
    if patched is not cif_text:
        with tempfile.NamedTemporaryFile(mode="w", suffix=".cif", delete=False) as tf:
            tf.write(patched)
            parse_path = tf.name
    else:
        parse_path = infile
    parser = MMCIFParser(QUIET=True)
    try:
        structure = parser.get_structure('structure', parse_path)
    finally:
        if parse_path != infile:
            os.unlink(parse_path)

    # PDB format only supports single-character chain IDs, so multi-character chains
    # must be renamed. RESERVE the single-char IDs already present in the structure first,
    # otherwise a multi-char chain could be renamed onto an existing one (e.g. a CIF with
    # both "A" and "HEAVY" would map "HEAVY"->"A" and silently MERGE the two chains). Fail
    # loudly if no unique single-char IDs remain rather than corrupt the structure.
    single_char_ids = list(string.ascii_uppercase + string.ascii_lowercase + string.digits)
    used = {chain.id for model in structure for chain in model if len(chain.id) == 1}
    available = (cid for cid in single_char_ids if cid not in used)
    # `remap` is the FULL {original_chain_id -> delivered_chain_id} map for EVERY chain, incl.
    # unchanged (A -> A) — matching the sign endpoint's `chainRemap` contract, so a caller can
    # follow the CIF→PDB rename uniformly whether the file was rendered service-side or converted
    # here locally. `chain_mapping` (renamed-only) drives the actual biopython id reassignment.
    remap = {}
    chain_mapping = {}
    for model in structure:
        for chain in model:
            old_id = chain.id
            if len(old_id) > 1:
                if old_id not in chain_mapping:
                    next_id = next(available, None)
                    if next_id is None:
                        raise ValueError(
                            f"cannot convert to PDB: no unique single-character chain ID left for "
                            f"chain {old_id!r} (structure has too many chains for PDB format)"
                        )
                    chain_mapping[old_id] = next_id
                chain.id = chain_mapping[old_id]
            remap.setdefault(old_id, chain.id)

    if chain_mapping:
        print(f"  Renamed chains for PDB format: {chain_mapping}")

    # PDB's resName field is 3 chars (cols 18-20), so a longer name overflows into col 21
    # and shifts chainID/coords/element right by one. Viewers then read the element column
    # at the wrong offset and mis-assign atoms (a boltz "LIG1" ligand's BR parses as B),
    # which corrupts distance-based bond perception. Truncating matches what gemmi writes.
    # Iterate get_unpacked_list(), NOT get_residues(): alternate residue identities at one
    # position (a point mutation, altloc A=SER / B=A1BCD) become a DisorderedResidue, and
    # get_residues() yields only that wrapper — assigning .resname to it does not reach the
    # children. PDBIO writes via chain.get_unpacked_list(), which expands them, so an
    # unselected 5-char child would still ship an 82-column record.
    residue_mapping = {}
    for chain in structure.get_chains():
        for residue in chain.get_unpacked_list():
            if len(residue.resname) > 3:
                residue_mapping[residue.resname] = residue.resname[:3]
                residue.resname = residue.resname[:3]

    if residue_mapping:
        print(f"  Truncated residue names for PDB format: {residue_mapping}")

    io = PDBIO()
    io.set_structure(structure)
    io.save(outfile)
    return remap


def convert_cif_to_pdb(input_directory, val=None):
    """
    Convert .cif files to .pdb in the specified directory.
    Optionally, process only files ending with 'val.cif'.

    :param input_directory: Directory containing .cif files
    :param val: Optional string; process only files ending with 'val.cif'
    """
    # Find all .cif files in the directory, optionally filtering by `val`
    if val:
        cif_files = [
            os.path.join(root, f)
            for root, _, files in os.walk(input_directory)
            for f in files
            if f.endswith(val + '.cif')
        ]
    else:
        cif_files = [
            os.path.join(input_directory, f)
            for f in os.listdir(input_directory)
            if f.endswith('.cif')
        ]

    # Select conversion function
    if PYMOL_AVAILABLE:
        convert_fn = convert_cif_to_pdb_pymol
        print("Using PyMOL for CIF to PDB conversion")
    else:
        convert_fn = convert_cif_to_pdb_biopython
        print("Using BioPython for CIF to PDB conversion")

    # Process each .cif file
    for infile in cif_files:
        print(f"Processing: {infile}")
        outfile = infile.replace('.cif', '.pdb')
        if val:
            outfile = "out/best.pdb"
        convert_fn(infile, outfile)
        print(f"Saved: {outfile}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Convert .cif files to .pdb.")
    parser.add_argument("--val", help="Optional string to filter files ending with 'val.cif'", default=None)
    parser.add_argument("--infile", help="Single CIF path to convert (sibling .pdb unless --outfile given)", default=None)
    parser.add_argument("--outfile", help="Output PDB path when --infile is set", default=None)

    args = parser.parse_args()

    if args.infile:
        if args.outfile:
            outfile = args.outfile
        elif args.infile.endswith('.cif'):
            outfile = args.infile[:-4] + '.pdb'
        else:
            outfile = args.infile + '.pdb'
        convert_fn = convert_cif_to_pdb_pymol if PYMOL_AVAILABLE else convert_cif_to_pdb_biopython
        print(f"Processing: {args.infile}")
        convert_fn(args.infile, outfile)
        print(f"Saved: {outfile}")
    else:
        convert_cif_to_pdb('out', args.val)
