"""Fake `mol pred`: reads result.json and writes samples where the real CLI writes them
(out_tmp/<name>/seed_<s>/predictions/<name>_{,summary_confidence_,full_data_}sample_<r>.*)."""

import json
import os
import sys
from pathlib import Path

CIF = """data_x
loop_
_atom_site.group_PDB
_atom_site.id
_atom_site.type_symbol
_atom_site.label_atom_id
_atom_site.label_alt_id
_atom_site.label_comp_id
_atom_site.label_asym_id
_atom_site.label_entity_id
_atom_site.label_seq_id
_atom_site.pdbx_PDB_ins_code
_atom_site.Cartn_x
_atom_site.Cartn_y
_atom_site.Cartn_z
_atom_site.occupancy
_atom_site.B_iso_or_equiv
_atom_site.auth_seq_id
_atom_site.auth_asym_id
_atom_site.pdbx_PDB_model_num
ATOM 1 N N . ALA A 1 1 ? {x} 0.000 0.000 1.00 10.00 1 A 1
ATOM 2 C CA . ALA A 1 1 ? 1.500 0.000 0.000 1.00 10.00 1 A 1
ATOM 3 C C . ALA A 1 1 ? 2.000 1.400 0.000 1.00 10.00 1 A 1
"""


def main(argv):
    if argv[0] != "pred":
        return 2
    args = {argv[i]: argv[i + 1] for i in range(1, len(argv) - 1, 2) if argv[i].startswith("-")}
    job = json.loads(Path(args["-i"]).read_text())[0]
    for seq in job["sequences"]:
        entity = seq.get("proteinChain")
        if entity and entity.get("unpairedMsaPath") and not Path(entity["unpairedMsaPath"]).is_file():
            print("missing MSA", file=sys.stderr)
            return 1
    if os.environ.get("FAKE_MOL_FAIL_KERNELS") and "--trimul_kernel" not in argv:
        print("RuntimeError: ptxas failed: no kernel image is available", file=sys.stderr)
        return 1
    Path(os.environ.get("FAKE_MOL_RECORD", os.devnull)).write_text(json.dumps({"argv": argv, "job": job}))
    for seed in job["modelSeeds"]:
        pred = Path(args["-o"]) / job["name"] / f"seed_{seed}" / "predictions"
        pred.mkdir(parents=True)
        for rank in range(int(args["-e"])):
            nan = os.environ.get("FAKE_MOL_NAN") == "all" or (os.environ.get("FAKE_MOL_NAN") == "one" and rank == 1)
            (pred / f"{job['name']}_sample_{rank}.cif").write_text(CIF.format(x="nan" if nan else "0.000"))
            summary = {"ptm": 0.9 - 0.01 * rank, "iptm": 0.8, "plddt": 85.0, "gpde": 0.1, "has_clash": 0.0,
                       "ranking_score": 0.9 - 0.1 * rank, "chain_pair_iptm": [[0.8]]}
            (pred / f"{job['name']}_summary_confidence_sample_{rank}.json").write_text(json.dumps(summary))
            (pred / f"{job['name']}_full_data_sample_{rank}.json").write_text(json.dumps({"token_pair_pae": [[0.0]]}))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
