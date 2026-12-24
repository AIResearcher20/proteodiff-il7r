import json
from pathlib import Path

from Bio.PDB import MMCIFParser
from Bio.PDB.Polypeptide import is_aa
from Bio.PDB import NeighborSearch


ROOT = Path(__file__).resolve().parents[1]

INPUT_DIR = ROOT / "data" / "input"
OUTPUT_DIR = ROOT / "results" / "interface_analysis"

CUTOFFS = [4.0, 5.0, 8.0]

ANALYSIS_PAIRS = [
    {
        "pdb_id": "3DI3",
        "target_chain": "B",
        "partner_chain": "A",
        "partner_role": "IL-7 ligand",
        "analysis_type": "receptor_ligand_interface"
    },
    {
        "pdb_id": "3UP1",
        "target_chain": "A",
        "partner_chain": "B",
        "partner_role": "IL7Ralpha second chain",
        "analysis_type": "receptor_receptor_interface"
    }
]


def get_protein_atoms(chain):

    atoms = []

    for residue in chain:

        if not is_aa(residue, standard=True):
            continue

        for atom in residue:

            element = atom.element.strip().upper()

            if element in {"H", "D"}:
                continue

            atoms.append(atom)

    return atoms


def residue_label(residue):

    return {
        "residue_number": residue.id[1],
        "insertion_code": residue.id[2].strip(),
        "amino_acid": residue.resname
    }


def analyze_interface(
    pdb_id,
    target_chain_id,
    partner_chain_id,
    partner_role,
    analysis_type
):

    cif_path = INPUT_DIR / f"{pdb_id}.cif"

    if not cif_path.exists():
        raise FileNotFoundError(cif_path)

    parser = MMCIFParser(QUIET=True)

    structure = parser.get_structure(
        pdb_id,
        str(cif_path)
    )

    model = structure[0]

    if target_chain_id not in model:
        raise ValueError(
            f"Target chain {target_chain_id} missing in {pdb_id}"
        )

    if partner_chain_id not in model:
        raise ValueError(
            f"Partner chain {partner_chain_id} missing in {pdb_id}"
        )

    target_chain = model[target_chain_id]
    partner_chain = model[partner_chain_id]

    target_atoms = get_protein_atoms(target_chain)
    partner_atoms = get_protein_atoms(partner_chain)

    if not target_atoms or not partner_atoms:
        raise ValueError(
            f"No protein atoms found for interface analysis: {pdb_id}"
        )

    neighbor_search = NeighborSearch(partner_atoms)

    pair_min_distances = {}

    for target_atom in target_atoms:

        target_residue = target_atom.get_parent()

        nearby_atoms = neighbor_search.search(
            target_atom.coord,
            max(CUTOFFS)
        )

        for partner_atom in nearby_atoms:

            partner_residue = partner_atom.get_parent()

            distance = float(
                target_atom - partner_atom
            )

            pair_key = (
                target_residue.id,
                partner_residue.id
            )

            if (
                pair_key not in pair_min_distances
                or distance < pair_min_distances[pair_key]["min_distance"]
            ):

                pair_min_distances[pair_key] = {
                    "target_residue": target_residue,
                    "partner_residue": partner_residue,
                    "min_distance": distance
                }

    threshold_results = {}

    for cutoff in CUTOFFS:

        contacting_pairs = [
            pair
            for pair in pair_min_distances.values()
            if pair["min_distance"] <= cutoff
        ]

        target_residues = {}
        partner_residues = {}

        for pair in contacting_pairs:

            target_residue = pair["target_residue"]
            partner_residue = pair["partner_residue"]

            target_residues[target_residue.id] = target_residue
            partner_residues[partner_residue.id] = partner_residue

        threshold_results[str(cutoff)] = {
            "cutoff_angstrom": cutoff,
            "residue_pair_count": len(contacting_pairs),
            "target_interface_residue_count": len(target_residues),
            "partner_interface_residue_count": len(partner_residues),

            "target_interface_residues": [
                residue_label(residue)
                for residue in sorted(
                    target_residues.values(),
                    key=lambda r: (r.id[1], r.id[2])
                )
            ],

            "partner_interface_residues": [
                residue_label(residue)
                for residue in sorted(
                    partner_residues.values(),
                    key=lambda r: (r.id[1], r.id[2])
                )
            ],

            "residue_pairs": [
                {
                    "target": residue_label(
                        pair["target_residue"]
                    ),
                    "partner": residue_label(
                        pair["partner_residue"]
                    ),
                    "minimum_distance_angstrom": round(
                        pair["min_distance"], 3
                    )
                }
                for pair in contacting_pairs
            ]
        }

    report = {
        "pdb_id": pdb_id,
        "analysis_type": analysis_type,
        "target_chain": target_chain_id,
        "partner_chain": partner_chain_id,
        "partner_role": partner_role,
        "target_atom_count": len(target_atoms),
        "partner_atom_count": len(partner_atoms),
        "cutoff_analysis": threshold_results
    }

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    output_path = (
        OUTPUT_DIR /
        f"{pdb_id}_interface_analysis.json"
    )

    with open(
        output_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            report,
            file,
            indent=2,
            ensure_ascii=False
        )

    print("=" * 55)
    print(f"PDB: {pdb_id}")
    print(f"Target chain: {target_chain_id}")
    print(f"Partner chain: {partner_chain_id}")
    print(f"Partner role: {partner_role}")

    for cutoff, result in threshold_results.items():

        print(
            f"{cutoff} Å: "
            f"{result['residue_pair_count']} residue pairs; "
            f"{result['target_interface_residue_count']} "
            "target interface residues"
        )

    print(f"Output: {output_path}")
    print("Status: SUCCESS")
    print("=" * 55)

    return report


def main():

    for item in ANALYSIS_PAIRS:

        analyze_interface(
            pdb_id=item["pdb_id"],
            target_chain_id=item["target_chain"],
            partner_chain_id=item["partner_chain"],
            partner_role=item["partner_role"],
            analysis_type=item["analysis_type"]
        )


if __name__ == "__main__":
    main()
