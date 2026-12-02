"""Fake scripts/prepare_training_data.py: one bioassembly pickle per input mmCIF and an indices.csv."""

import argparse
import csv
import gzip
import pickle
from pathlib import Path

parser = argparse.ArgumentParser()
parser.add_argument("-i")
parser.add_argument("-b")
parser.add_argument("-o")
parser.add_argument("-c")
parser.add_argument("-n")
parser.add_argument("-d", action="store_true")
args = parser.parse_args()

Path(args.b).mkdir(parents=True, exist_ok=True)
rows = []
for path in sorted([*Path(args.i).glob("*.cif"), *Path(args.i).glob("*.cif.gz")]):
    entry = path.name.split(".")[0]
    with gzip.open(Path(args.b) / f"{entry}.pkl.gz", "wb") as handle:
        pickle.dump({"entity_poly_type": {"1": "polypeptide(L)"}, "sequences": {"1": "ACDEFGHIK"}}, handle)
    rows.append([entry, "1", "A"])
with open(args.o, "w", newline="") as handle:
    writer = csv.writer(handle)
    writer.writerow(["pdb_id", "assembly", "chain"])
    writer.writerows(rows)
print(f"prepared {len(rows)} structures")
