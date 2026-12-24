import json
from pathlib import Path

from Bio.PDB import MMCIFParser
from Bio.PDB.Polypeptide import is_aa


ROOT = Path(__file__).resolve().parents[1]

INPUT = ROOT / "data" / "input"
OUTPUT = ROOT / "results" / "target_analysis"


def inspect_structure(pdb_id):

    path = INPUT / f"{pdb_id}.cif"

    if not path.exists():
        raise FileNotFoundError(path)

    parser = MMCIFParser(QUIET=True)

    structure = parser.get_structure(
        pdb_id,
        str(path)
    )

    model = structure[0]

    report = {
        "pdb_id": pdb_id,
        "chains": []
    }

    for chain in model:

        residues = [
            residue
            for residue in chain
            if is_aa(residue, standard=True)
        ]

        report["chains"].append({
            "chain_id": chain.id,
            "observed_residues": len(residues),
            "ca_atoms": sum(
                1 for residue in residues
                if "CA" in residue
            ),
            "residue_ids": [
                residue.id[1]
                for residue in residues
            ]
        })

    OUTPUT.mkdir(parents=True, exist_ok=True)

    destination = OUTPUT / f"{pdb_id}_inspection.json"

    with open(destination, "w", encoding="utf-8") as file:
        json.dump(report, file, indent=2)

    return report


if __name__ == "__main__":

    for pdb_id in ["3DI3", "3UP1"]:

        report = inspect_structure(pdb_id)

        print(json.dumps(report, indent=2))
