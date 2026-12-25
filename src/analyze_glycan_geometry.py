
import json
import logging
from pathlib import Path

import gemmi
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = ROOT / "configs" / "targets.json"
INPUT_DIR = ROOT / "data" / "input"
OUTPUT_DIR = ROOT / "results" / "glycan_analysis"

GLYCAN_NAMES = {
    "NAG", "NGA", "FUC", "MAN",
    "BMA", "GAL", "GLC", "NDG"
}

WATER_NAMES = {"HOH", "WAT"}

logging.basicConfig(
    level=logging.INFO,
    format="%(levelname)s: %(message)s"
)


def load_config():
    with CONFIG_PATH.open(encoding="utf-8") as handle:
        return json.load(handle)


def read_structure(pdb_id):
    path = INPUT_DIR / f"{pdb_id}.cif"

    if not path.exists():
        raise FileNotFoundError(
            f"Structure file not found: {path}"
        )

    structure = gemmi.read_structure(str(path))

    if len(structure) == 0:
        raise ValueError(f"No model found in {pdb_id}")

    return structure


def is_heavy_atom(atom):
    return atom.element.name.upper() not in {"H", "D"}


def selected_atoms(residue):
    """
    Return heavy atoms, excluding zero-occupancy atoms.
    For alternate conformations, retain the highest-occupancy
    atom for each atom name.
    """

    candidates = {}

    for atom in residue:
        if not is_heavy_atom(atom):
            continue

        if atom.occ <= 0:
            continue

        name = atom.name.strip()

        if (
            name not in candidates
            or atom.occ > candidates[name].occ
        ):
            candidates[name] = atom

    return list(candidates.values())


def atom_coordinates(atoms):
    return np.asarray(
        [
            [atom.pos.x, atom.pos.y, atom.pos.z]
            for atom in atoms
        ],
        dtype=float
    )


def calculate_distance_matrix(atoms_a, atoms_b):
    coordinates_a = atom_coordinates(atoms_a)
    coordinates_b = atom_coordinates(atoms_b)

    difference = (
        coordinates_a[:, None, :]
        - coordinates_b[None, :, :]
    )

    return np.linalg.norm(difference, axis=2)


def residue_identifier(residue):
    return {
        "residue_name": residue.name,
        "residue_number": residue.seqid.num,
        "insertion_code": residue.seqid.icode.strip(),
    }


def collect_atom_pair_records(
    pdb_id,
    model,
    target_chain_id
):
    records = []

    target_chain = model.find_chain(target_chain_id)

    if target_chain is None:
        raise ValueError(
            f"Target chain {target_chain_id} "
            f"not found in {pdb_id}"
        )

    target_residues = [
        residue
        for residue in target_chain
        if residue.name not in GLYCAN_NAMES
        and residue.name not in WATER_NAMES
        and selected_atoms(residue)
    ]

    for glycan_chain in model:
        for glycan in glycan_chain:

            if glycan.name not in GLYCAN_NAMES:
                continue

            glycan_atoms = selected_atoms(glycan)

            if not glycan_atoms:
                continue

            for target in target_residues:

                target_atoms = selected_atoms(target)

                if not target_atoms:
                    continue

                distances = calculate_distance_matrix(
                    glycan_atoms,
                    target_atoms
                )

                for i, glycan_atom in enumerate(glycan_atoms):
                    for j, target_atom in enumerate(target_atoms):

                        records.append({
                            "pdb_id": pdb_id,
                            "glycan_chain": glycan_chain.name,
                            "glycan_name": glycan.name,
                            "glycan_pdb_residue": glycan.seqid.num,
                            "glycan_insertion_code": (
                                glycan.seqid.icode.strip()
                            ),
                            "glycan_atom": glycan_atom.name,
                            "target_chain": target_chain_id,
                            "target_pdb_residue": target.seqid.num,
                            "target_insertion_code": (
                                target.seqid.icode.strip()
                            ),
                            "target_residue_name": target.name,
                            "target_atom": target_atom.name,
                            "distance_A": float(distances[i, j]),
                        })

    return records


def summarize_atom_pairs(records):
    if not records:
        return {
            "atom_pair_count": 0,
            "minimum_distance_A": None,
            "closest_atom_pair": None,
        }

    df = pd.DataFrame(records)

    closest = df.loc[df["distance_A"].idxmin()]

    return {
        "atom_pair_count": int(len(df)),
        "minimum_distance_A": float(
            closest["distance_A"]
        ),
        "closest_atom_pair": {
            "glycan_chain": str(closest["glycan_chain"]),
            "glycan_name": str(closest["glycan_name"]),
            "glycan_pdb_residue": str(
                closest["glycan_pdb_residue"]
            ),
            "glycan_atom": str(closest["glycan_atom"]),
            "target_chain": str(closest["target_chain"]),
            "target_pdb_residue": str(
                closest["target_pdb_residue"]
            ),
            "target_residue_name": str(
                closest["target_residue_name"]
            ),
            "target_atom": str(closest["target_atom"]),
        },
    }


def summarize_residue_geometry(records):
    if not records:
        return []

    df = pd.DataFrame(records)

    group_columns = [
        "glycan_chain",
        "glycan_name",
        "glycan_pdb_residue",
        "target_chain",
        "target_pdb_residue",
        "target_residue_name",
    ]

    ordered = df.sort_values("distance_A")

    closest = (
        ordered
        .drop_duplicates(subset=group_columns)
        .copy()
    )

    return [
        {
            **{
                key: (
                    int(row[key])
                    if key in {
                        "glycan_pdb_residue",
                        "target_pdb_residue"
                    }
                    else str(row[key])
                )
                for key in group_columns
            },
            "closest_glycan_atom": str(row["glycan_atom"]),
            "closest_target_atom": str(row["target_atom"]),
            "minimum_distance_A": float(row["distance_A"]),
        }
        for _, row in closest.iterrows()
    ]


def analyze_structure(structure_config):
    pdb_id = structure_config["pdb_id"].upper()
    target_chain_id = structure_config["chain_id"]

    structure = read_structure(pdb_id)
    model = structure[0]

    records = collect_atom_pair_records(
        pdb_id,
        model,
        target_chain_id
    )

    atom_pairs_path = (
        OUTPUT_DIR / f"{pdb_id}_atom_pairs.csv"
    )

    pd.DataFrame(records).to_csv(
        atom_pairs_path,
        index=False
    )

    summary = {
        "pdb_id": pdb_id,
        "target_chain": target_chain_id,
        "method": (
            "Pairwise Euclidean distances between selected "
            "heavy atoms in glycan residues and target-chain "
            "protein residues."
        ),
        "alternate_location_policy": (
            "For each atom name, retain the positive-occupancy "
            "conformer with the highest occupancy."
        ),
        "distance_summary": summarize_atom_pairs(records),
        "residue_level_geometry": summarize_residue_geometry(
            records
        ),
        "atom_pairs_file": atom_pairs_path.name,
        "interpretation_note": (
            "Spatial proximity does not independently establish "
            "covalent attachment, glycosylation status, or "
            "biological interaction."
        ),
    }

    output_path = (
        OUTPUT_DIR / f"{pdb_id}_glycan_geometry.json"
    )

    with output_path.open(
        "w",
        encoding="utf-8"
    ) as handle:
        json.dump(
            summary,
            handle,
            indent=2,
            ensure_ascii=False
        )

    logging.info(
        "%s: generated %d atom-pair records",
        pdb_id,
        len(records)
    )


def main():
    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    config = load_config()

    for structure_config in config["structures"]:
        analyze_structure(structure_config)


if __name__ == "__main__":
    main()
